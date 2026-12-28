//! Header-admitted packed target weight arena and host-resident Engram tables
//! with earliest-possible look-ahead and background pinned staging for Hy4-flash.
use super::fitq2::dense::DenseSource;
use super::native::{dequant_kv_b_trellis_absorbed, load_native_core, Hy4NativeCore};
pub(super) use crate::families::hy4_common::weights::{
    inv_freq_bytes, kv_b_absorbed_ptrs, pack_kv_b_absorbed, read_tensor_bytes,
};
use crate::shared::mapped_table::wait_rows;
use crate::shared::memory::{
    budget::admit_host_memory,
    device::{Allocation, Device},
    receipts::Inventory,
    weight_arena::DeviceWeightArena,
    Tag,
};
use crate::shared::experts::rtx::dense::{DenseLoad, Job, Operand, Rect, Step};
use crate::shared::target_head::TargetHead;
use crate::shared::token_io::{EmbedPlacement, EmbedSource, TokenEmbedding};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::memory_layout::{ArenaTag, MemoryKind};
use cuteafd_core::DType;
use cuteafd_ffi::programs::{Programs, VocabularyHead};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary, PinnedBytes};
use cuteafd_loader_hy4::{
    families::hy4_flash::engram::{
        read_lookup_table, Hy4EngramHasher, Hy4EngramHistory, Hy4EngramLookahead, Hy4EngramShape,
        Hy4EngramTable, ENGRAM_DECODED_TOKEN_BYTES, ENGRAM_HEADS,
    },
    families::hy4_flash::HY4_ENGRAM_DECODE_LANES,
};
use cuteafd_loader_io::formats::mapped_warm::TableWarm;
use crate::shared::remote_arena_session::SparkEngramServingSession;
use cuteafd_transport::remote_arena::{NativeRemoteArenaBackend, RemoteArenaBackend};
use cuteafd_loader_hy4::{families::hy4_flash::weight_layout::core_split, families::hy4_flash::weight_layout::target_arenas, families::hy4_flash::weight_layout::CoordinatorWeights, families::hy4_flash::weight_layout::ROPE_INV_FREQ_DSA, families::hy4_flash::weight_layout::ROPE_INV_FREQ_SWA};
use cuteafd_loader_hy4::families::hy4_flash::fitq2::{dense::DensePrograms, EMBEDDING};
use cuteafd_loader_hy4::families::hy4_flash::Hy4FlashConfig;
use cuteafd_loader_hy4::families::hy4_flash::engram::engram_placement;
use cuteafd_loader_io::{formats::mapped_table::lookahead::LookaheadHandle, formats::mapped_table::lookahead::UnitPlan};
use cuteafd_loader_io::formats::mapped_table::ReadPriority;
use cuteafd_loader_hy4::placement::families::hy4_flash as hy4_placement;
use cuteafd_loader_placement::placement::AttentionPlacement;
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use cuteafd_loader_hy4::plan::families::hy4_flash as hy4_plan;
use cuteafd_loader_io::{shared::token_table::AdmissionTimedOut, shared::token_table::TablePipeline};
use cuteafd_loader_io::{GatherLease, GatherTicket, TableStatsSnapshot};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

const HEAD_WS_BYTES: usize = cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE;
const ENGRAM_GATHER_WAIT: Duration = Duration::from_secs(120);
/// Background page-cache warm reader threads for `ENGRAM_WARM=on` on local Hy4-flash placement.
pub const ENGRAM_WARM_READERS: usize = 8;

pub struct Hy4EngramSlot {
    pub bytes: PinnedBytes,
}

#[derive(Clone)]
pub struct Hy4EngramJob {
    layer_idx: usize,
    row_ids: Vec<u64>,
    masked: Vec<u8>,
    priority: ReadPriority,
}

type EngramPipeline = TablePipeline<Hy4EngramSlot, Hy4EngramJob>;
type EngramTicket = GatherTicket<Hy4EngramSlot, Hy4EngramJob, anyhow::Error>;
pub type EngramLease = GatherLease<Hy4EngramSlot, Hy4EngramJob>;

enum LayerGather {
    Pending(Hy4EngramJob),
    Queued(EngramTicket),
    Consumed,
}

fn engram_gather_timeout(cause: anyhow::Error) -> anyhow::Error {
    anyhow::Error::new(crate::shared::experts::rtx::pair::RecoverableStepError::new(
        crate::shared::experts::rtx::pair::Recovery::HostGather,
        format!("hy4_engram token-table: {cause:#}"),
    ))
}

/// Request-owned early Engram I/O wave spanning all Engram layers in one unit.
/// Background gather (and FP8->BF16 decode) runs overlapped with GPU layers; dropping
/// the wave cancels any unconsumed tickets and returns their pinned staging slots.
pub struct Hy4EngramWave {
    tables: Arc<Vec<Arc<Hy4EngramTable>>>,
    pipeline: Arc<EngramPipeline>,
    layers: BTreeMap<usize, (usize, LayerGather)>,
    rows: usize,
    decode: bool,
}

impl Hy4EngramWave {
    fn admit_pending(&mut self) -> Result<()> {
        self.pipeline.reclaim_copies()?;
        for (layer_idx, state) in self.layers.values_mut() {
            if let LayerGather::Pending(job) = state {
                if let Some(ticket) = self.pipeline.try_submit(job.clone(), *layer_idx == 0)? {
                    *state = LayerGather::Queued(ticket);
                }
            }
        }
        Ok(())
    }

    /// Wait for `layer`'s decoded BF16 + mask pinned staging buffer right before launching
    /// that layer's GPU Engram kernels. Returns `(lease, raw_bytes, masked_bytes)`.
    pub fn take_layer(&mut self, layer: usize) -> Result<(EngramLease, usize, usize)> {
        let (layer_idx, state) = self
            .layers
            .get_mut(&layer)
            .with_context(|| format!("Hy4 Engram wave has no entry for layer {layer}"))?;
        let layer_idx = *layer_idx;
        let current = std::mem::replace(state, LayerGather::Consumed);
        let started = Instant::now();
        let mut ticket = match current {
            LayerGather::Queued(ticket) => ticket,
            LayerGather::Pending(job) => {
                self.pipeline.reclaim_copies()?;
                match self.pipeline.submit_timeout(job, layer_idx == 0, ENGRAM_GATHER_WAIT) {
                    Ok(ticket) => ticket,
                    Err(error) if error.is::<AdmissionTimedOut>() => return Err(engram_gather_timeout(error)),
                    Err(error) => return Err(error),
                }
            }
            LayerGather::Consumed => bail!("Hy4 Engram layer {layer} already consumed"),
        };
        let lease = wait_rows("hy4_engram", &mut ticket, ENGRAM_GATHER_WAIT)?;
        let elapsed = started.elapsed();
        let stats = self.tables[layer_idx].mapped().stats();
        stats.record_stall(elapsed);
        if self.decode {
            stats.record_decode_stall(elapsed);
        }
        if elapsed >= Duration::from_micros(100) {
            stats.record_consumer_stall(self.decode, elapsed);
        }
        let _ = self.admit_pending();
        Ok((lease, self.rows * ENGRAM_DECODED_TOKEN_BYTES, self.rows))
    }

    pub fn retain_copy(&self, lease: EngramLease) {
        self.pipeline.retain_copy(lease);
    }
}

/// Host-resident (or Spark RemoteArena-backed) Engram state across all 4 Hy4-flash Engram
/// layers (`[1, 11, 21, 31]`): shared `TokenTable` row caches, multi-layer `Hy4EngramLookahead`,
/// pinned prefill/decode background gather pipelines, and optional local `TableWarm`.
pub struct Hy4EngramHost {
    shape: Hy4EngramShape,
    layer_ids: Vec<usize>,
    hashers: Vec<Arc<Hy4EngramHasher>>,
    tables: Arc<Vec<Arc<Hy4EngramTable>>>,
    lookahead: Hy4EngramLookahead,
    prefill: Arc<EngramPipeline>,
    decode: Arc<EngramPipeline>,
    logged: Vec<Cell<TableStatsSnapshot>>,
    warm: Option<TableWarm>,
    engram_scratch_bytes: u64,
}

impl Drop for Hy4EngramHost {
    fn drop(&mut self) {
        self.warm.take();
        for table in self.tables.iter() {
            table.fail_and_drain_spark_reader("Hy4EngramHost drop");
        }
    }
}

impl Hy4EngramHost {
    pub fn is_spark_backed(&self) -> bool {
        !self.tables.is_empty() && self.tables.iter().all(|t| t.is_spark_backed())
    }

    pub fn has_warm(&self) -> bool {
        self.warm.is_some()
    }

    pub fn engram_scratch_bytes(&self) -> u64 {
        self.engram_scratch_bytes
    }

    pub fn tables(&self) -> &[Arc<Hy4EngramTable>] {
        &self.tables
    }

    /// Starts the background page-cache warm (`ENGRAM_WARM=on`) once `ready` holds.
    /// Fails closed if any table is Spark-backed or warm has already started.
    pub fn start_warm_with_ready(
        &mut self,
        ready: impl Fn() -> bool + Send + 'static,
    ) -> Result<()> {
        ensure!(
            !self.tables.iter().any(|t| t.is_spark_backed()),
            "ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on"
        );
        ensure!(self.warm.is_none(), "Hy4 Engram warm already started");
        self.warm = Some(TableWarm::start(
            "hy4-engram",
            Arc::clone(&self.tables),
            |ts| ts.iter().map(|t| t.mapped()).collect(),
            ENGRAM_WARM_READERS,
            ready,
        )?);
        Ok(())
    }

    /// Open all 4 host-mapped Engram tables (FP8 or BF16 rows, as the config says),
    /// admit host row-cache and pinned staging memory, and start the shared look-ahead
    /// and background gather pipelines (local placement, warm off).
    ///
    /// # Safety
    /// Checkpoint shard files must remain immutable for the lifetime of this struct.
    pub unsafe fn open(
        library: &NativeLibrary,
        checkpoint: &Checkpoint,
        cfg: &Hy4FlashConfig,
        max_rows: usize,
        prefill_waves: usize,
        decode_rows: usize,
    ) -> Result<Self> {
        // SAFETY: forwarded from caller.
        unsafe {
            Self::open_with_options::<NativeRemoteArenaBackend>(
                library,
                checkpoint,
                cfg,
                max_rows,
                prefill_waves,
                decode_rows,
                None,
                false,
            )
        }
    }

    /// Open all 4 Engram tables with optional Spark RemoteArena serving session (4
    /// independently 2 MiB THP-rounded `RowCache`s + 4 independent `RegisteredScratchPool`s +
    /// 1,024-row per-column spot-check across all 64 columns) OR optional local `ENGRAM_WARM=on`
    /// background page-cache warming.
    ///
    /// # Safety
    /// Checkpoint shard files must remain immutable for the lifetime of this struct.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn open_with_options<B: RemoteArenaBackend + 'static>(
        library: &NativeLibrary,
        checkpoint: &Checkpoint,
        cfg: &Hy4FlashConfig,
        max_rows: usize,
        prefill_waves: usize,
        decode_rows: usize,
        spark_session: Option<SparkEngramServingSession<B>>,
        engram_warm: bool,
    ) -> Result<Self> {
        let spark_backed = spark_session.is_some();
        ensure!(
            !(spark_backed && engram_warm),
            "ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on"
        );
        let placement = engram_placement(checkpoint, cfg)?;
        let shape = Hy4EngramShape::new(
            max_rows,
            prefill_waves.max(1),
            decode_rows,
            cfg.engram_layers.len(),
            cfg.engram_table_rows(),
        )?;
        let row_cache_bytes = shape.cache_bytes_for_placement(spark_backed) as u64;
        let engram_scratch_bytes =
            shape.scratch_bytes_for_placement(HY4_ENGRAM_DECODE_LANES, spark_backed)? as u64;
        let _scope = cuteafd_ffi::memory_ledger::scope("hy4-engram");
        if spark_backed {
            if cuteafd_ffi::memory_ledger::load_diagnostic::active() {
                cuteafd_ffi::memory_ledger::load_diagnostic::reserve_untracked_host_envelope(
                    usize::try_from(engram_scratch_bytes)?,
                    Tag::new(MemoryKind::Transport, "remote-arena/engram-scratch"),
                )?;
            }
            admit_host_memory(
                0,
                &[
                    ("hy4_flash/engram-staging", shape.staging_bytes() as u64),
                    ("hy4_flash/engram-row-cache", row_cache_bytes),
                    ("remote-arena/engram-scratch", engram_scratch_bytes),
                ],
                0,
                0,
            )?;
        } else {
            admit_host_memory(
                0,
                &[
                    ("hy4_flash/engram-staging", shape.staging_bytes() as u64),
                    ("hy4_flash/engram-row-cache", row_cache_bytes),
                ],
                0,
                0,
            )?;
        }

        let shares = shape.cache_shares();
        let thp_tag = spark_backed.then(|| Tag::staging("mapped-table/row-cache"));
        let mut layer_ids = Vec::with_capacity(cfg.engram_layers.len());
        let mut hashers = Vec::with_capacity(cfg.engram_layers.len());
        let mut tables = Vec::with_capacity(cfg.engram_layers.len());
        let mut token_tables = Vec::with_capacity(cfg.engram_layers.len());
        let mut logged = Vec::with_capacity(cfg.engram_layers.len());

        for &layer in &cfg.engram_layers {
            let lookup = read_lookup_table(checkpoint, layer, cfg.engram_lookup_table_size)?;
            let hasher = Arc::new(Hy4EngramHasher::new(cfg, layer, lookup)?);
            // SAFETY: forwarded from caller.
            let table = Arc::new(unsafe {
                Hy4EngramTable::open_with_thp(checkpoint, cfg, layer, shares, thp_tag.clone())?
            });
            tracing::info!(
                layer,
                rows = table.rows(),
                row_bytes = table.row_bytes(),
                prefill_cache_rows = shares[0],
                decode_cache_rows = shares[1],
                spark = spark_backed,
                engram_warm,
                "Hy4-flash Engram host table ready"
            );
            logged.push(Cell::new(table.mapped().stats().snapshot()));
            token_tables.push(Arc::clone(table.token_table()));
            layer_ids.push(layer);
            hashers.push(hasher);
            tables.push(table);
        }

        // Attach all 4 Spark RemoteArena readers (including mandatory 1,024-row per-column
        // spot-check + `drop_cached` + 4 independent `RegisteredScratchPool`s + retained
        // `RemoteArenaTelemetryGuard`) BEFORE constructing `Hy4EngramLookahead` so look-ahead
        // observes `Placement::Spark` on every layer.
        //
        // Rollback discipline:
        // - If any check fails BEFORE or INSIDE `factory(&spot_tables)` (`attach_tables`),
        //   `SparkEngramServingSession` itself releases every committed Spark arena once.
        // - Once `factory(&spot_tables)` succeeds, `post_attach_guard` stays armed until
        //   `Hy4EngramHost::load` finishes completely, draining any attached layer readers
        //   and releasing all committed Spark arenas if any later attach/lookahead/pipeline
        //   step fails.
        let mut post_attach_guard: Option<crate::shared::remote_arena_session::SparkEngramCommitRollbackGuard> = None;
        if let Some(session) = spark_session {
            let (scratch_lanes, scratch_slot_bytes) =
                shape.spark_scratch_geometry(HY4_ENGRAM_DECODE_LANES)?;
            let expected_scratch = tables
                .len()
                .checked_mul(scratch_lanes)
                .and_then(|n| n.checked_mul(scratch_slot_bytes))
                .context("Hy4 Engram Spark scratch extent overflow")?;
            ensure!(
                expected_scratch as u64 == engram_scratch_bytes,
                "Hy4 Engram Spark scratch extent ({expected_scratch} B) disagrees with admitted {engram_scratch_bytes} B"
            );
            let rollback_peers = session.control_peers().to_vec();
            let rollback_timeout = session.rollback_timeout();
            let factory = session.into_table_reader_factory(scratch_lanes, scratch_slot_bytes);
            let spot_tables: Vec<&dyn cuteafd_loader_io::SpotCheckTable> = tables
                .iter()
                .map(|t| t.token_table().as_ref() as &dyn cuteafd_loader_io::SpotCheckTable)
                .collect();
            let readers = factory(&spot_tables)?;
            let mut guard = crate::shared::remote_arena_session::SparkEngramCommitRollbackGuard::new(
                rollback_peers,
                rollback_timeout,
                "Hy4 Engram post-attach startup failed after Spark commit",
            );
            if let Err(err) = (|| -> Result<()> {
                ensure!(
                    readers.len() == tables.len(),
                    "expected {} Hy4 Engram Spark readers, got {}",
                    tables.len(),
                    readers.len()
                );
                for (table, reader) in tables.iter().zip(readers) {
                    table.attach_spark_reader(reader)?;
                }
                Ok(())
            })() {
                for table in &tables {
                    table.fail_and_drain_spark_reader("Hy4 Engram post-attach startup failed");
                }
                drop(tables);
                guard.release_now(&format!("Hy4 Engram post-attach startup failed: {err:#}"));
                return Err(err);
            }
            post_attach_guard = Some(guard);
        }

        let build_host = (|| -> Result<Self> {
            let lookahead = Hy4EngramLookahead::new(token_tables, hashers.clone())?;
            let tables = Arc::new(tables);

            let make_pipeline = |name: &str, slots: usize, slot_bytes: usize| -> Result<Arc<EngramPipeline>> {
                let worker_tables = Arc::clone(&tables);
                let storage = (0..slots)
                    .map(|_| {
                        Ok(Hy4EngramSlot {
                            bytes: library.pinned_bytes(slot_bytes, Tag::staging("hy4_flash/engram-staging"))?,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(Arc::new(TablePipeline::new(
                    name,
                    storage,
                    move |slot: &mut Hy4EngramSlot, job: &Hy4EngramJob| {
                        let rows = job.masked.len();
                        let raw_bytes = rows * ENGRAM_DECODED_TOKEN_BYTES;
                        let total = raw_bytes + rows;
                        let dst = slot.bytes.bytes_mut();
                        ensure!(total <= dst.len(), "Hy4 Engram staging slot overflow ({total} > {})", dst.len());
                        worker_tables[job.layer_idx].gather_decoded_bf16_into(
                            &job.row_ids,
                            job.priority,
                            job.layer_idx == 0,
                            &mut dst[..raw_bytes],
                        )?;
                        dst[raw_bytes..total].copy_from_slice(&job.masked);
                        Ok(())
                    },
                    |slot| Ok(slot.bytes.copy_ready()?),
                )?))
            };

            let prefill = make_pipeline("hy4-engram-prefill", shape.prefill_slots(), shape.prefill_slot_bytes())?;
            let decode = make_pipeline("hy4-engram-decode", shape.decode_slots(), shape.decode_slot_bytes())?;

            cuteafd_bench::context::set_mapped_placement(placement);

            let mut host = Self {
                shape,
                layer_ids,
                hashers,
                tables,
                lookahead,
                prefill,
                decode,
                logged,
                warm: None,
                engram_scratch_bytes,
            };
            if engram_warm {
                host.start_warm_with_ready(|| cuteafd_bench::context::readiness_s().is_some())?;
            }
            Ok(host)
        })();
        match build_host {
            Ok(host) => {
                if let Some(mut guard) = post_attach_guard {
                    guard.disarm();
                }
                Ok(host)
            }
            Err(err) => {
                if let Some(mut guard) = post_attach_guard {
                    guard.release_now(&format!("Hy4 Engram host init failed after Spark attach: {err:#}"));
                }
                Err(err)
            }
        }
    }

    /// Start earliest-possible prompt look-ahead across all 4 Engram layers from admission.
    pub fn start_lookahead(
        &self,
        tag: u64,
        start: u64,
        initial_tail: [u32; 2],
        tokens: Vec<u32>,
        units: UnitPlan,
    ) -> LookaheadHandle {
        self.lookahead.start(tag, start, initial_tail, tokens, units)
    }

    pub fn decode_hint_tokens(&self) -> usize { self.lookahead.decode_hint_tokens() }

    /// Non-blocking decode/verify prefetch across all 4 Engram layers as soon as candidate tokens exist.
    pub fn prefetch_decode(&self, members: &[([u32; 2], &[u32])]) -> Result<()> {
        self.lookahead.decode(members)
    }

    /// Hash all Engram layers in `layer_span` from forked rolling histories (never mutating
    /// committed tails) and submit background gather (and FP8->BF16 decode) into pinned staging
    /// immediately so execution overlaps with GPU layers.
    pub fn begin_wave(
        &self,
        layer_span: &Range<usize>,
        members: &[([u32; 2], &[u32])],
        priority: ReadPriority,
    ) -> Result<Hy4EngramWave> {
        let total_rows: usize = members.iter().map(|(_, t)| t.len()).sum();
        let decode = priority == ReadPriority::Decode && total_rows <= self.shape.decode_rows;
        let pipeline = Arc::clone(if decode { &self.decode } else { &self.prefill });
        pipeline.reclaim_copies()?;

        let mut masked = Vec::with_capacity(total_rows);
        if let Some(first_hasher) = self.hashers.first() {
            for &(_, tokens) in members {
                masked.extend(tokens.iter().map(|&t| u8::from(first_hasher.is_masked(t))));
            }
        }

        let mut layers = BTreeMap::new();
        for (layer_idx, &layer) in self.layer_ids.iter().enumerate() {
            if !layer_span.contains(&layer) {
                continue;
            }
            let hasher = &self.hashers[layer_idx];
            let mut row_ids = Vec::with_capacity(total_rows * ENGRAM_HEADS);
            for &(tail, tokens) in members {
                let mut hist = Hy4EngramHistory(tail.to_vec());
                hasher.hash(&mut hist, tokens, &mut row_ids)?;
            }
            let job = Hy4EngramJob {
                layer_idx,
                row_ids,
                masked: masked.clone(),
                priority,
            };
            let state = match pipeline.try_submit(job.clone(), layer_idx == 0)? {
                Some(ticket) => LayerGather::Queued(ticket),
                None => LayerGather::Pending(job),
            };
            layers.insert(layer, (layer_idx, state));
        }

        Ok(Hy4EngramWave {
            tables: Arc::clone(&self.tables),
            pipeline,
            layers,
            rows: total_rows,
            decode,
        })
    }

    /// Reclaim completed H2D copies across both staging pipelines after stream drain.
    pub fn drain(&self) -> Result<()> {
        self.prefill.reclaim_copies()?;
        self.decode.reclaim_copies()
    }

    /// Log interval Engram row-cache, look-ahead, and blocking-wait telemetry per layer.
    pub fn log_stats(&self, event: &str) {
        for (idx, table) in self.tables.iter().enumerate() {
            let now = table.mapped().stats().snapshot();
            let d = now.since(&self.logged[idx].replace(now));
            if d.cache_hit_rows
                + d.distinct_rows
                + d.cache_wait_rows
                + d.lookahead_rows
                + d.stall_prefill_fallback_rows
                + d.stall_decode_fallback_rows
                == 0
            {
                continue;
            }
            tracing::info!(
                table = %table.stats_name(),
                layer = self.layer_ids[idx],
                event,
                cache_hit_rows = d.cache_hit_rows,
                cache_wait_rows = d.cache_wait_rows,
                distinct_rows = d.distinct_rows,
                demand_rows = d.demand_rows,
                demand_hit_rows = d.demand_hit_rows,
                lookahead_rows = d.lookahead_rows,
                prefill_fallback_rows = d.stall_prefill_fallback_rows,
                prefill_pending_rows = d.stall_prefill_pending_rows,
                decode_fallback_rows = d.stall_decode_fallback_rows,
                decode_pending_rows = d.stall_decode_pending_rows,
                device_rows = d.page_misses,
                device_ms = d.miss_ns as f64 / 1e6,
                consumer_steps = d.consumer_steps,
                decode_steps = d.decode_steps,
                stall_ms = d.stall_ns as f64 / 1e6,
                decode_stall_ms = d.decode_stall_ns as f64 / 1e6,
                stall_prefill_events = d.stall_prefill_events,
                stall_prefill_ms = d.stall_prefill_ns as f64 / 1e6,
                stall_decode_events = d.stall_decode_events,
                stall_decode_ms = d.stall_decode_ns as f64 / 1e6,
                "mapped table"
            );
        }
    }
}

/// One coordinator rank's packed target weights, RoPE tables, embedding and vocabulary head.
pub struct Hy4RankWeights<'a> {
    pub device: Device<'a>,
    pub rank: usize,
    pub gpus: usize,
    pub layout: CoordinatorWeights,
    /// Single packed backing for all target weights & globals on this GPU.
    pub arena: DeviceWeightArena<'a>,
    /// Named BF16/F32 views inside `arena` (zero separate per-tensor `cudaMalloc`).
    pub views: BTreeMap<String, Allocation<'a>>,
    /// Compact-core native linears (`k8-compact`, `k6-compact`, `fp8-compact`) backed by `arena`.
    pub native: Hy4NativeCore<'a>,
    pub embedding: Option<TokenEmbedding<'a>>,
    pub inv_freq_dsa: Allocation<'a>,
    pub inv_freq_swa: Allocation<'a>,
    pub head_ws: Option<Allocation<'a>>,
    pub head: Option<VocabularyHead<'a>>,
    pub local_vocab: usize,
}

/// The tensors a packed Engram view holds, in order. `None` for any other view.
fn packed_engram_tensors(cfg: &Hy4FlashConfig, name: &str) -> Option<Vec<String>> {
    [
        (".lookup_per_head_norms.packed", ".lookup_per_head_norms", cfg.engram_total_heads(), ".weight"),
        (".key_projs.packed.weight", ".key_projs", cfg.hc_mult, ".weight"),
        (".key_projs.packed.bias", ".key_projs", cfg.hc_mult, ".bias"),
        (".norm_key.packed", ".norm_key", cfg.hc_mult, ".weight"),
        (".norm_query.packed", ".norm_query", cfg.hc_mult, ".weight"),
        (".unified_per_hc_scales.packed", ".unified_per_hc_scales", cfg.hc_mult, ""),
    ].into_iter().find_map(|(packed, source, count, suffix)| {
        let prefix = name.strip_suffix(packed)?;
        Some((0..count).map(|i| format!("{prefix}{source}.{i}{suffix}")).collect())
    })
}

fn packed_engram_rect(checkpoint: &Checkpoint, tensor: &str) -> Result<Rect> {
    ensure!(checkpoint.header(tensor).is_some_and(|h| h.dtype == DType::Bf16),
        "Hy4-flash Engram tensor {tensor} must be BF16");
    Rect::tensor(checkpoint, tensor, None, None)
}

fn dense_rect(checkpoint: &Checkpoint, name: &str, rank: usize, gpus: usize) -> Result<Rect> {
    crate::families::hy4_common::weights::dense_rect(checkpoint, name, rank, gpus, core_split)
}

/// Pack column-major `W^T [kv_lora, local_heads * (nope + v_dim)]` BF16 (as returned by
/// `Projection::local(I_kv_lora)` on EXL3 `kv_b_proj`) into `[w_uk, w_uv]` identical to `pack_kv_b_absorbed`.
#[cfg(test)]
fn pack_kv_b_absorbed_from_transposed(
    transposed: &[u8],
    local_heads: usize,
    nope: usize,
    v_dim: usize,
    kv_lora: usize,
) -> Result<Vec<u8>> {
    let head_rows = nope + v_dim;
    let total_cols = local_heads * head_rows;
    ensure!(
        transposed.len() == kv_lora * total_cols * 2,
        "kv_b_proj transposed length {} != expected {}",
        transposed.len(),
        kv_lora * total_cols * 2
    );
    let uk_bytes = local_heads * kv_lora * nope * 2;
    let uv_bytes = local_heads * v_dim * kv_lora * 2;
    let mut out = vec![0u8; uk_bytes + uv_bytes];
    for h in 0..local_heads {
        let h_col0 = h * head_rows;
        // w_uk [h, c, d] = transposed[c, h_col0 + d] (contiguous in d).
        for c in 0..kv_lora {
            let src = (c * total_cols + h_col0) * 2;
            let dst = (h * kv_lora + c) * nope * 2;
            out[dst..dst + nope * 2].copy_from_slice(&transposed[src..src + nope * 2]);
        }
        // w_uv [h, v, c] = transposed[c, h_col0 + nope + v].
        let dst_uv_h = uk_bytes + h * v_dim * kv_lora * 2;
        for c in 0..kv_lora {
            let src_base = (c * total_cols + h_col0 + nope) * 2;
            for v in 0..v_dim {
                let s = src_base + v * 2;
                let t = dst_uv_h + (v * kv_lora + c) * 2;
                out[t] = transposed[s];
                out[t + 1] = transposed[s + 1];
            }
        }
    }
    Ok(out)
}

// Whole-layer owners read the complete source, including on physical rank 1.
fn source_rank(rank: usize, parts: usize) -> usize {
    if parts == 1 { 0 } else { rank }
}

/// The plain tensors that fill the view `name` of `bytes`, with their offsets, and whether [`DenseSource::finish`]
/// decodes the rest of it.
pub(super) fn plain_parts(checkpoint: &Checkpoint, cfg: &Hy4FlashConfig, name: &str, rank: usize, gpus: usize, bytes: usize,
    fitq2: Option<&DenseSource<'_>>) -> Result<(Vec<(Rect, usize)>, bool)> {
    let packed = packed_engram_tensors(cfg, name);
    let (mut end, mut lands, mut decoded) = (0, Vec::new(), false);
    for tensor in packed.as_deref().unwrap_or(&[name.to_owned()]) {
        if let Some(part) = fitq2.and_then(|source| source.decoded(rank, tensor)) {
            ensure!(part.start == end, "{tensor}: decoded to byte {} of {name}, not {end}", part.start);
            end = part.end;
            decoded = true;
            continue;
        }
        let rect = if packed.is_some() { packed_engram_rect(checkpoint, tensor)? } else {
            dense_rect(checkpoint, name, rank, gpus)?
        };
        let start = end;
        end += rect.bytes();
        lands.push((rect, start));
    }
    ensure!(end == bytes, "Hy4-flash {name}: source and arena sizes differ");
    Ok((lands, decoded))
}

impl<'a> Hy4RankWeights<'a> {
    pub fn load_all(
        devices: &[Device<'a>],
        programs: &'a Programs<'a>,
        checkpoint: &Checkpoint,
        cfg: &Hy4FlashConfig,
        placement: AttentionPlacement,
        max_rows: usize,
        decode_rows: usize,
        max_head_rows: usize,
        fitq2: Option<&DensePrograms>,
        media: crate::shared::vision::push::Contribution,
        pushed: Option<Vec<DeviceWeightArena<'a>>>,
    ) -> Result<Vec<Self>> {
        let gpus = devices.len();
        ensure!(matches!(gpus, 1 | 2), "Hy4-flash supports 1 or 2 coordinator GPUs, not {gpus}");
        let parts = hy4_placement::target_parts(gpus, placement);
        ensure!(parts == gpus || fitq2.is_none(),
            "Hy4 Flash Layers needs owner-local FITQ2 dense programs, not TP2 column shards");
        let fitq2 = DenseSource::of(checkpoint, cfg, fitq2, gpus, max_rows, decode_rows)?;
        let core = match &fitq2 {
            Some(source) => source.dense.core.clone(),
            None => hy4_plan::Model::open(checkpoint)?.core,
        };
        let modes = hy4_placement::layer_modes(cfg, gpus, placement);
        let layouts = target_arenas(checkpoint, cfg, &core, &modes, gpus)?;
        ensure!(layouts.len() == gpus, "target_arenas rank count mismatch");

        let delivered = pushed.is_some();
        let mut pushed = pushed.map(Vec::into_iter);
        let library = devices[0].library;
        let dense = DenseLoad::mount(library);
        let mount = cuteafd_loader_hy4::families::hy4_flash::weight_layout::target_mount_load(checkpoint, parts)?;
        // At most a serial native conversion reader and the shared dense
        // reader can coexist on a mounted snapshot.
        let mount_owners = [("hy4_flash/dense-mount-source", 2 * mount.pinned_source),
            ("hy4_flash/dense-mount-rows", 2 * mount.full_row_cache),
            ("hy4_flash/dense-mount-tables", 2 * mount.pinned_tables)];
        admit_host_memory(0, &mount_owners, 0, 0)?;
        dense.admit_mount(mount)?;
        let mut ranks = crate::shared::experts::rtx::push::load_alone_with_media(&checkpoint.snapshot, devices, media, || {
            let mut ranks = Vec::with_capacity(gpus);
            for (rank, layout) in layouts.into_iter().enumerate() {
                let device = devices[rank];
                let source = source_rank(rank, parts);
                let arena = if let Some(owners) = &mut pushed {
                    let owner = owners.next().context("missing pushed Hy4 target")?;
                    ensure!(owner.layout() == &layout.arena && owner.allocation().device.id == device.id,
                        "pushed Hy4 target differs from the admitted rank");
                    owner
                } else {
                    DeviceWeightArena::new(device, layout.arena.clone(), ArenaTag::weights("hy4_flash/target"))?
                };

                // Load compact-core EXL3/FP8 projections directly into their preplanned arena views.
                // A FITQ 2.0 package is staged once the recorded load has landed ([`DenseSource::finish`]).
                let native = match &fitq2 {
                    Some(_) => Hy4NativeCore::default(),
                    None => load_native_core(device, programs, checkpoint, &layout, max_rows, decode_rows, &arena)?,
                };
                let claimed_by_native = |name: &str| -> bool {
                    for suffix in [".trellis", ".suh", ".svh"] {
                        if let Some(stem) = name.strip_suffix(suffix) {
                            if layout.core.contains_key(stem) {
                                return true;
                            }
                        }
                    }
                    for suffix in [".payload", ".scales"] {
                        if let Some(stem) = name.strip_suffix(suffix) {
                            if layout.fp8.contains_key(stem) {
                                return true;
                            }
                        }
                    }
                    false
                };

                let mut views = BTreeMap::new();
                let mut embedding = None;
                let mut inv_freq_dsa = None;
                let mut inv_freq_swa = None;

                for (name, view_meta) in layout.arena.views() {
                    if claimed_by_native(name) {
                        continue;
                    }
                    if name == ROPE_INV_FREQ_DSA || name == ROPE_INV_FREQ_SWA {
                        let (dim, theta, view) = if name == ROPE_INV_FREQ_DSA {
                            (cfg.qk_rope_dim, cfg.sparse_rope_theta, &mut inv_freq_dsa)
                        } else {
                            (cfg.swa_qk_rope_dim, cfg.swa_rope_theta, &mut inv_freq_swa)
                        };
                        let bytes = inv_freq_bytes(dim, theta);
                        let alloc = arena.view(name, bytes.len())?;
                        device.run(|| device.library.copy_h2d(alloc.buffer, &bytes))?;
                        *view = Some(alloc);
                        continue;
                    }
                    if fitq2.as_ref().is_some_and(|source| source.dense.host_rows.contains(name)) {
                        if name != EMBEDDING {
                            views.insert(name.clone(), arena.view(name, view_meta.bytes())?);
                        }
                        continue;
                    }
                    if name == EMBEDDING {
                        let entry = checkpoint
                            .tensors
                            .iter()
                            .find(|t| t.meta.name == *name)
                            .context("Hy4-flash missing model.embed_tokens.weight")?;
                        let source = EmbedSource::new(
                            &checkpoint.snapshot,
                            &entry.shard,
                            &entry.meta,
                            cfg.hidden,
                        )?;
                        let (emb, ()) = device.run(|| {
                            TokenEmbedding::load_with(
                                device.library,
                                source,
                                EmbedPlacement::Gpu,
                                || Ok(()),
                                |_, bytes| arena.view(EMBEDDING, bytes),
                            )
                        })?;
                        embedding = Some(emb);
                        continue;
                    }

                    let alloc = arena.view(name, view_meta.bytes())?;
                    let stem = name.strip_suffix(".weight").unwrap_or(name);
                    if stem.ends_with(".self_attn.kv_b_proj") {
                        let decoded = fitq2.as_ref().and_then(|source| source.decoded(rank, name));
                        if let Some(part) = decoded {
                            ensure!(part == (0..alloc.buffer.bytes), "{name}: the decoded matrix does not fill its view");
                        } else if !core.contains_key(stem) {
                            let header = checkpoint.header(name).context("Hy4 BF16 KV-B header missing")?;
                            ensure!(header.dtype == DType::Bf16 && header.shape.len() == 2,
                                "bad BF16 KV-B shape for {name}");
                            let nope = cfg.qk_nope_dim;
                            let v = cfg.v_head_dim;
                            let lat = cfg.kv_lora_rank;
                            let rect = dense_rect(checkpoint, name, source, parts)?;
                            let heads = rect.rows.len() / (nope + v);
                            let uk_bytes = heads * lat * nope * 2;
                            let uv_bytes = heads * v * lat * 2;
                            ensure!(rect.rows.len() == heads * (nope + v) && rect.width() == lat * 2
                                && rect.bytes() == uk_bytes + uv_bytes && alloc.buffer.bytes == uk_bytes + uv_bytes,
                                "Hy4 KV-B source or destination extent differs for {name}");
                            dense.step(Step { device: device.id, rects: vec![rect], jobs: vec![Job::Absorb {
                                heads, nope, v, lat,
                                uk: CuteafdDeviceBuffer { bytes: uk_bytes, ..alloc.buffer },
                                uv: CuteafdDeviceBuffer { ptr: alloc.buffer.ptr.wrapping_byte_add(uk_bytes), bytes: uv_bytes, ..alloc.buffer },
                            }] }, std::ptr::null_mut())?;
                        }
                    } else {
                        let (lands, decoded) = plain_parts(checkpoint, cfg, name, source, parts, alloc.buffer.bytes, fitq2.as_ref())?;
                        if !decoded {
                            dense.operand(Operand { device: device.id, buffer: alloc.buffer, lands, bytes: alloc.buffer.bytes })?;
                        } else {
                            // Plain tensors beside decoded ones: an operand covers its whole buffer.
                            for (rect, start) in lands {
                                let bytes = rect.bytes();
                                let buffer = crate::shared::prefix::view(alloc.buffer, start, bytes)?;
                                dense.operand(Operand { device: device.id, buffer, lands: vec![(rect, 0)], bytes })?;
                            }
                        }
                    }
                    views.insert(name.clone(), alloc);
                }

                let inv_freq_dsa = inv_freq_dsa.context("Hy4-flash target arena missing inv_freq_dsa view")?;
                let inv_freq_swa = inv_freq_swa.context("Hy4-flash target arena missing inv_freq_swa view")?;

                let local_vocab = layout.local_vocab(cfg, parts);
                let (head_ws, head) = if views.contains_key("lm_head.weight") {
                    let ws = Allocation::new(device, HEAD_WS_BYTES, Tag::workspace("hy4_flash/head-cublas-ws"))?;
                    let h = device.run(|| {
                        // SAFETY: `ws` stays alive in `Hy4RankWeights` for the full lifetime of `head`.
                        unsafe {
                            device.library.vocabulary_head_rows(
                                ws.buffer.ptr,
                                cfg.hidden as u32,
                                max_head_rows.min(64) as u32,
                                local_vocab as u32,
                                TargetHead::configured().native_mode(),
                            )
                        }
                    })?;
                    (Some(ws), Some(h))
                } else {
                    (None, None)
                };

                ranks.push(Self {
                    device,
                    rank,
                    gpus,
                    layout,
                    arena,
                    views,
                    native,
                    embedding,
                    inv_freq_dsa,
                    inv_freq_swa,
                    head_ws,
                    head,
                    local_vocab,
                });
            }
            Ok(ranks)
        })?;
        dense.release();
        if let Some(source) = &fitq2 {
            let view = checkpoint.view.as_ref().filter(|_| delivered);
            let mut records = view.map(|view| source.push(view, devices)).transpose()?.map(Vec::into_iter);
            for rank in &mut ranks {
                let loaded = rank.embedding.take();
                let pushed = records.as_mut().map(|cards| cards.next().context("missing pushed Hy4 records")).transpose()?;
                (rank.native, rank.embedding) = source.finish(rank.device, rank.rank, &rank.arena, programs, loaded, pushed)?;
            }
            return Ok(ranks);
        }
        // Keep at most one quantized KV-B conversion live. The push group
        // publishes regular weights first; a failed conversion never exposes
        // the uninitialized absorbed view to execution. Only target arena
        // views are eligible: the compact inventory includes the drafter.
        for r in &ranks {
            for (name, dst) in &r.views {
                let Some(stem) = name.strip_suffix(".weight").filter(|stem| stem.ends_with(".self_attn.kv_b_proj")) else {
                    continue;
                };
                let Some(proj) = core.get(stem) else { continue };
                let local_heads = proj.shape[0] / parts / (cfg.qk_nope_dim + cfg.v_head_dim);
                dequant_kv_b_trellis_absorbed(r.device, programs, checkpoint, proj, source_rank(r.rank, parts), parts, local_heads,
                    cfg.qk_nope_dim, cfg.v_head_dim, cfg.kv_lora_rank, dst.buffer)?;
            }
        }
        Ok(ranks)
    }

    pub fn buf(&self, name: &str) -> Result<CuteafdDeviceBuffer> {
        self.views
            .get(name)
            .map(|a| a.buffer)
            .with_context(|| format!("Hy4-flash rank {} missing weight view {name}", self.rank))
    }

    pub fn weight(&self, stem: &str) -> Result<CuteafdDeviceBuffer> {
        self.buf(&format!("{stem}.weight"))
    }

    /// Return `(w_uk [local_heads, 512, 192], w_uv [local_heads, 256, 512])` pointers inside `kv_b_proj`.
    pub fn kv_b_absorbed(&self, layer: usize, local_heads: usize) -> Result<(*mut std::ffi::c_void, *mut std::ffi::c_void)> {
        let buf = self.weight(&format!("model.layers.{layer}.self_attn.kv_b_proj"))?;
        kv_b_absorbed_ptrs(buf, local_heads, 192, 256, 512)
    }

    /// Per-layer decode L2 prefetch ranges for this rank's resident weights
    /// (native compact core or original BF16), prioritizing `q_b_proj`,
    /// `linear_gate`, `o_proj`, and after the final layer `hc_head` + `lm_head`.
    pub fn decode_read_order(&self, layers: usize) -> Vec<Vec<crate::shared::l2_prefetch::Range>> {
        crate::families::hy4_common::weights::decode_prefetch_order(
            layers,
            &[
                "self_attn.compressed_indexer.query_projection",
                "self_attn.compressed_indexer.token_key_projection",
                "self_attn.compressed_indexer.head_weight_projection",
                "mlp.routed_expert_down_proj",
                "mlp.routed_expert_up_proj",
            ],
            |stem| {
                if let Some(ranges) = self.native.ranges(stem) {
                    return ranges;
                }
                self.views
                    .get(stem)
                    .or_else(|| self.views.get(&format!("{stem}.weight")))
                    .map(|a| vec![(a.buffer.ptr.cast_const(), a.buffer.bytes)])
                    .unwrap_or_default()
            },
        )
    }

    /// Record the packed target weight arena (one physical backing + all named views)
    /// and optional BF16 head workspace into `inventory`.
    pub fn inventory(&self, weights_inv: &mut Inventory<'_>, retained_inv: &mut Inventory<'_>) -> Result<()> {
        let rank = self.rank;
        for (name, alloc) in &self.views {
            alloc.inventory(weights_inv, &format!("rank{rank}.{name}"))?;
        }
        self.inv_freq_dsa
            .inventory(weights_inv, &format!("rank{rank}.{ROPE_INV_FREQ_DSA}"))?;
        self.inv_freq_swa
            .inventory(weights_inv, &format!("rank{rank}.{ROPE_INV_FREQ_SWA}"))?;
        if let Some(emb) = &self.embedding {
            emb.inventory(weights_inv, &format!("rank{rank}.embed_tokens"), weights_inv.lifetime())?;
        }
        self.native.inventory(weights_inv, rank)?;
        if let Some(ws) = &self.head_ws {
            ws.inventory(retained_inv, &format!("hy4_flash.head.{rank}.workspace"))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};

    #[test]
    fn head_workspace_matches_shared_vocabulary_head_contract() {
        assert_eq!(HEAD_WS_BYTES, cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE);
    }

    #[test]
    fn pack_kv_b_absorbed_from_transposed_matches_row_major_pack() -> Result<()> {
        let (heads, nope, v_dim, kv_lora) = (2usize, 4usize, 6usize, 8usize);
        let head_rows = nope + v_dim;
        let total_rows = heads * head_rows;
        let mut row_major = vec![0u8; total_rows * kv_lora * 2];
        let mut col_major = vec![0u8; kv_lora * total_rows * 2];
        for r in 0..total_rows {
            for c in 0..kv_lora {
                let val = ((r * 31 + c * 7 + 1) as u16).to_le_bytes();
                let rm = (r * kv_lora + c) * 2;
                let cm = (c * total_rows + r) * 2;
                row_major[rm..rm + 2].copy_from_slice(&val);
                col_major[cm..cm + 2].copy_from_slice(&val);
            }
        }
        let a = pack_kv_b_absorbed(&row_major, heads, nope, v_dim, kv_lora)?;
        let b = pack_kv_b_absorbed_from_transposed(&col_major, heads, nope, v_dim, kv_lora)?;
        assert_eq!(a, b);
        Ok(())
    }

    /// The rows on the card, read back, against the F32 reference's lookup: in one wave with prefill priority and
    /// in four waves with decode priority.
    #[test]
    #[ignore = "requires a card, CUTEAFD_NATIVE_LIB and the vendor's Hy4.1-flash as CUTEAFD_SNAPSHOT"]
    fn bf16_rows_reach_the_card_bit_for_bit() -> Result<()> {
        use crate::shared::{memory::device::Stream, token_table::{enqueue as enqueue_table_h2d, CopyPlane}};
        use cuteafd_loader_hy4::families::hy4_flash::second_source::test_fixture::{f32_digest, reference_tokens, REFERENCE_ROWS};
        use std::env;
        const WAVE: usize = 256;
        let checkpoint = Checkpoint::open_view(&CheckpointView::select(env::var("CUTEAFD_SNAPSHOT")?.as_ref(), CoreView::Original)?)?;
        let cfg = Hy4FlashConfig::from_hf(&checkpoint.config)?;
        ensure!(!cfg.engram_fp8_embedding, "not a model with BF16 rows");
        // SAFETY: operator-supplied linked build for this family.
        let library = unsafe { NativeLibrary::load_for_experts(env::var("CUTEAFD_NATIVE_LIB")?, cuteafd_core::ExpertGeometry::HY4_FLASH)? };
        library.cuda_set_device(0)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        // SAFETY: the vendor's files are not written while the test runs.
        let host = unsafe { Hy4EngramHost::open(&library, &checkpoint, &cfg, WAVE, 1, WAVE / 4)? };
        let raw = Allocation::new(device, WAVE * ENGRAM_DECODED_TOKEN_BYTES, Tag::workspace("test/hy4f-engram"))?;
        // Every layer's rows for `tokens` in waves of `step`, as the engine copies them.
        let on_card = |tokens: &[u32], step: usize, priority: ReadPriority| -> Result<BTreeMap<usize, Vec<u8>>> {
            let mut out: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
            let mut tail = [cfg.engram_pad_id; 2];
            for part in tokens.chunks(step) {
                let mut wave = host.begin_wave(&(0..cfg.layers), &[(tail, part)], priority)?;
                for &layer in &cfg.engram_layers {
                    let (mut lease, bytes, _) = wave.take_layer(layer)?;
                    ensure!(bytes == part.len() * ENGRAM_DECODED_TOKEN_BYTES);
                    let pinned = lease.slot_mut().context("empty lease")?;
                    // SAFETY: the lease is retained until its copy is done, and the stream is drained before the plane is read.
                    unsafe {
                        enqueue_table_h2d(&library, pinned.bytes.buffer(),
                            &[CopyPlane { destination: raw.buffer, offset: 0, bytes }], stream.raw)?;
                        pinned.bytes.copied_on(stream.raw)?;
                    }
                    wave.retain_copy(lease);
                    stream.drain()?;
                    let mut read = vec![0; bytes];
                    library.copy_d2h_quiescent(&mut read, raw.buffer)?;
                    out.entry(layer).or_default().extend(read);
                }
                tail = [part[part.len() - 2], part[part.len() - 1]];
            }
            host.drain()?;
            Ok(out)
        };
        let tokens = reference_tokens();
        for (case, step, priority) in [
            ("one wave, prefill priority", WAVE, ReadPriority::Prefill),
            ("four waves, decode priority", WAVE / 4, ReadPriority::Decode),
        ] {
            let rows = on_card(&tokens, step, priority)?;
            let mut changed = tokens.clone();
            changed[WAVE - 1] ^= 1;
            let other = on_card(&changed, step, priority)?;
            for (layer, reference) in REFERENCE_ROWS {
                assert_eq!(f32_digest(&rows[&layer]), reference, "{case}, layer {layer}");
                assert_ne!(f32_digest(&other[&layer]), reference, "{case}, layer {layer}: another last token");
                println!("{case}, layer {layer}: {} bytes on the card equal the reference", rows[&layer].len());
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "manual archive check, install retired Hy4-flash-EXL3-K4-MC@cc72179113 in ~/.cache/huggingface"]
    fn installed_flash_owner_cache_and_scratch() -> Result<()> {
        use cuteafd_loader_hy4::families::hy4_flash::{
            draft::verify_key_bytes,
            execution::{CacheLayers, CacheLayout, SharedScratchLayout, WaveScratchLayout},
        };
        use cuteafd_core::MlaKvLayout::I8;
        use AttentionPlacement::{Context, Heads, Layers};

        let snap = std::path::PathBuf::from(std::env::var("HOME")?).join(
            ".cache/huggingface/hub/models--wrldsuksgo2mars--Hy4-flash-EXL3-K4-MC/snapshots/cc72179113573d751ed3245e3e58d3640694378d",
        );
        let cfg = Hy4FlashConfig::read(&snap)?;
        let checkpoint = Checkpoint::open_view(&CheckpointView::select(&snap, CoreView::K8Compact)?)?;
        let model = hy4_plan::Model::open(&checkpoint)?;
        let full = CacheLayout::for_unit(&cfg, I8, I8, 2, 12, 30, 128)?;
        for (gpus, placement) in [(1, Heads), (2, Heads), (2, Context), (2, Layers)] {
            let modes = hy4_placement::layer_modes(&cfg, gpus, placement);
            let parts = hy4_placement::target_parts(gpus, placement);
            let targets = target_arenas(&checkpoint, &cfg, &model.core, &modes, gpus)?;
            let copies = if placement == Layers { 1 } else { gpus };
            let mut residual_rank = 0;
            let mut moves = Vec::new();
            for (layer, &mode) in modes.iter().enumerate() {
                let active = super::super::execution::target_ranks(mode);
                assert_eq!(active.len(), parts);
                for target in &targets {
                    assert_eq!(active.contains(&target.rank), target.layers.contains(&layer));
                }
                if !active.contains(&residual_rank) {
                    moves.push((layer, residual_rank, active.start));
                    residual_rank = active.start;
                }
            }
            if placement == Layers {
                assert_eq!(moves, [(21, 0, 1)]);
            } else {
                assert!(moves.is_empty());
            }
            let mut marks = 0;
            let mut verify = 0;
            for target in targets {
                let rank = target.rank;
                let local = CacheLayers::new(&cfg, &target.layers)?;
                let (dsa, swa) = (local.dsa.len(), local.swa.len());
                assert_eq!((dsa, swa), if placement == Layers { (6, 15) } else { (12, 30) });
                for layer in 0..cfg.layers {
                    let owned = placement != Layers || layer / 21 == rank;
                    let index = if cfg.sparse_layer[layer] { local.dsa_index(layer) } else { local.swa_index(layer) };
                    assert_eq!(index.is_ok(), owned);
                    if owned {
                        let layers = if cfg.sparse_layer[layer] { &local.dsa } else { &local.swa };
                        assert_eq!(layers[index?], layer);
                    }
                }
                let cache = CacheLayout::for_unit(&cfg, I8, I8, 2, dsa, swa, 128)?;
                assert_eq!(cache.active_swa_ring_bytes * gpus, full.active_swa_ring_bytes * copies);
                assert_eq!(cache.active_indexer_pending_bytes * gpus, full.active_indexer_pending_bytes * copies);
                marks += cache.mark_bytes_per_slot;
                verify += verify_key_bytes(&cfg, 64, dsa);
                let terminal = target.arena.view("model.norm.weight").is_some();
                assert_eq!(terminal, rank == usize::from(placement == Layers));
                let vocab = target.local_vocab(&cfg, parts);
                assert_eq!(vocab, if placement == Layers && rank == 0 { 0 } else { cfg.vocab_size / parts });
                let shared = SharedScratchLayout::for_target(
                    &cfg, rank, parts, 128, 64, 32, 2, vocab, placement == Context, terminal,
                )?;
                let wave = WaveScratchLayout::new_with_context(
                    &cfg, rank, 0, parts, 128, 32, 2, placement == Context,
                )?;
                assert_eq!(shared.arena.view("head_logits_f32").is_some(), terminal);
                assert_eq!(shared.arena.view("gate").unwrap().bytes(), 128 * 64 * cfg.v_head_dim * 2 / parts);
                assert_eq!(shared.arena.view("ffn_gate").unwrap().bytes(), 128 * cfg.intermediate * 2 / parts);
                assert_eq!(wave.arena.view("shared_f32").unwrap().bytes(),
                    if parts == 1 { 256 } else { 128 * cfg.hidden * 4 });
            }
            assert_eq!(marks, copies * full.mark_bytes_per_slot);
            assert_eq!(verify, copies * 12 * 64 * cfg.indexer_head_dim * 2);
        }
        Ok(())
    }

    #[test]
    #[ignore = "manual archive check, install retired Hy4-flash-EXL3-K4-MC@cc72179113 in ~/.cache/huggingface"]
    fn installed_hy4_target_arena_views_match_checkpoint_headers() -> Result<()> {
        let snap = std::path::PathBuf::from(std::env::var("HOME")?).join(
            ".cache/huggingface/hub/models--wrldsuksgo2mars--Hy4-flash-EXL3-K4-MC/snapshots/cc72179113573d751ed3245e3e58d3640694378d",
        );
        let cfg = Hy4FlashConfig::read(&snap)?;
        // The pinned snapshot publishes original, K8 and K6 only.
        for view in [CoreView::Original, CoreView::K8Compact, CoreView::K6Compact] {
            let selected = CheckpointView::select(&snap, view)?;
            let checkpoint = Checkpoint::open_view(&selected)?;
            let model = hy4_plan::Model::open(&checkpoint)?;
            for (gpus, placement) in [
                (1usize, AttentionPlacement::Heads),
                (2, AttentionPlacement::Heads),
                (2, AttentionPlacement::Context),
                (2, AttentionPlacement::Layers),
            ] {
                let modes = hy4_placement::layer_modes(&cfg, gpus, placement);
                let parts = hy4_placement::target_parts(gpus, placement);
                let layouts = target_arenas(&checkpoint, &cfg, &model.core, &modes, gpus)?;
                assert_eq!(layouts.len(), gpus);
                for (rank, layout) in layouts.iter().enumerate() {
                    let source = source_rank(rank, parts);
                    if placement == AttentionPlacement::Layers {
                        assert_eq!((source, parts), (0, 1));
                        assert_eq!(layout.layers, (rank * 21..(rank + 1) * 21).collect::<Vec<_>>());
                        for name in layout.arena.views().keys() {
                            if let Some(rest) = name.strip_prefix("model.layers.") {
                                let layer = rest.split_once('.').unwrap().0.parse::<usize>()?;
                                assert!(layout.layers.contains(&layer), "rank {rank} allocated {name}");
                            }
                        }
                    }
                    if matches!(view, CoreView::K8Compact | CoreView::K6Compact) {
                        assert!(!layout.core.is_empty(), "view={view} must populate native EXL3 core");
                        assert!(layout.fp8.is_empty());
                    } else {
                        assert!(layout.core.is_empty() && layout.fp8.is_empty());
                    }
                    for (name, view_meta) in layout.arena.views() {
                        if name == ROPE_INV_FREQ_DSA {
                            assert_eq!(view_meta.bytes(), (cfg.qk_rope_dim / 2) * 4);
                            continue;
                        }
                        if name == ROPE_INV_FREQ_SWA {
                            assert_eq!(view_meta.bytes(), (cfg.swa_qk_rope_dim / 2) * 4);
                            continue;
                        }
                        if name == "model.embed_tokens.weight" {
                            assert!(checkpoint.contains_tensor(name));
                            continue;
                        }
                        if name.ends_with(".trellis") || name.ends_with(".suh") || name.ends_with(".svh") {
                            let stem = name.rsplit_once('.').unwrap().0;
                            assert!(layout.core.contains_key(stem), "view={view} unexpected trellis view {name}");
                            continue;
                        }
                        if name.ends_with(".payload") || name.ends_with(".scales") {
                            let stem = name.rsplit_once('.').unwrap().0;
                            assert!(layout.fp8.contains_key(stem), "view={view} unexpected fp8 view {name}");
                            continue;
                        }
                        if name.ends_with(".packed") || name.ends_with(".packed.weight") || name.ends_with(".packed.bias") {
                            let (packed, decoded) = plain_parts(&checkpoint, &cfg, name, source, parts, view_meta.bytes(), None)?;
                            assert!(!decoded && packed.len() > 1, "missing packed handler for {name}");
                            assert_eq!(packed.iter().map(|(rect, _)| rect.bytes()).sum::<usize>(), view_meta.bytes(), "view={view} rank {rank}/{gpus} {name}");
                            continue;
                        }
                        let stem = name.strip_suffix(".weight").unwrap_or(name);
                        if stem.ends_with(".self_attn.kv_b_proj") && model.core.contains_key(stem) {
                            let proj = &model.core[stem];
                            let expected = (proj.shape[0] / parts) * proj.shape[1] * 2;
                            assert_eq!(expected, view_meta.bytes(), "view={view} rank {rank}/{gpus} {name}");
                            continue;
                        }
                        let expected = dense_rect(&checkpoint, name, source, parts)?.bytes();
                        assert_eq!(expected, view_meta.bytes(), "view={view} rank {rank}/{gpus} {name}");
                    }
                }
            }
        }
        Ok(())
    }
}
