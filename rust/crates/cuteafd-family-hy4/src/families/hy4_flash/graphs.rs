//! Persistent rank-local decode sections on the shared bounded device graph cache (#2591 C2).
//!
//! Host joins (Engram staging H2D/P2P, DSA indexer pending D2D + score/topk,
//! TP2 peer reductions, Spark expert exchange, and TP2 head gather) stay eager
//! outside capture so every captured section is strictly rank-local and depends
//! only on `(layer, rows, section)`.
//!
//! Under `--decode-graph-buckets on` (#648) the target sections key at
//! `hy4_common::live::graph_rows` (the bucket rung) and launch their live twins
//! with the wave's step header, so one capture replays for every live count in
//! its rung; `LocalExperts`, `Tail`, `FfnFinish` and the DFly2 sections keep
//! exact-row keys.
use crate::shared::{
    decode_graph::{
        device::{self, Basis, Cycle, Preference, Site},
        GraphBank, GraphOwner,
    },
    memory::device::Stream,
};
use anyhow::Result;
use std::{
    cell::{Cell, RefCell},
    collections::HashSet,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Section {
    DraftFusion,
    DraftLayer,
    DraftCorrection,
    /// TP1 local SWA layer: optional prev-FFN finish + optional Engram compute + MLA SWA + post-attn + Dense/MoE+EXL3+post-FFN.
    SwaLocal,
    /// TP1 Spark-routed SWA layer: optional prev-FFN finish + optional Engram compute + MLA SWA + post-attn + router.
    SwaSpark,
    /// SWA attention section (TP2 before peer reduce).
    SwaAttn,
    /// DSA pre-indexer (short context <=2048, or TP1 local / TP2): optional prev-FFN finish + optional Engram compute + MLA Q/KV/absorb + indexer_wk + rms_norm_128.
    DsaPre,
    /// TP1 Spark-routed DSA pre-indexer at >2048 context: `DsaPre` + `dsa_index_q` (eliminates separate `DsaIndexQ` launch).
    DsaPreScored,
    /// TP1 local DSA post-indexer: `mla_dsa_decode` + sink/UV + o_proj + post-attn + MoE+EXL3+post-FFN.
    DsaLocalPost,
    /// TP1 Spark-routed DSA post-indexer: `mla_dsa_decode` + sink/UV + o_proj + post-attn + router.
    DsaSparkPost,
    /// Post-attn iHC + Dense/MoE frontend (TP2 local/dense; includes TP2 local EXL3 when onboarded).
    FfnFrontend,
    /// Spark-routed post-attention + router on rank 0, or post-attention + shared FFN on rank 1 (TP2).
    SparkRouter,
    /// Post-FFN combine + norm + iHC post (non-deferred fallback).
    FfnFinish,
    /// Rank-0 final layer post-FFN combine + norm + iHC post + terminal `hc_head`.
    Tail,
    /// A bucketed step's local EXL3 experts (+ narrow, expert usage), which have no live
    /// kernel: keyed and captured at the exact live rows right after the bucketed section
    /// that routes them. Exact-row steps keep them fused in `SwaLocal` / `DsaLocalPost` /
    /// `FfnFrontend`.
    LocalExperts,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub layer: usize,
    pub rows: usize,
    pub section: Section,
    /// True when the preceding layer's deferred FFN finish is fused into this section's start.
    pub prev_ffn: bool,
}

impl Key {
    pub const fn new(layer: usize, rows: usize, section: Section) -> Self {
        Self { layer, rows, section, prev_ffn: false }
    }

    pub const fn with_prev_ffn(layer: usize, rows: usize, section: Section, prev_ffn: bool) -> Self {
        Self { layer, rows, section, prev_ffn }
    }
}

/// Short-context token boundary (`CANDIDATE_TOPK = 2048`) warmed at startup for TP1 Spark
/// DSA layers (`DsaPre`). Hy4-flash carries no `pt_stride`/`table_width` in [`Key`]
/// (`swa_pt_stride = max_seq_pages` is constant and DSA indexer top-k runs eagerly outside
/// capture), so the only context-length split in its graph key space is `DsaPre`
/// (`max_seq_end <= 2048`) vs `DsaPreScored` (`max_seq_end > 2048`) on TP1 Spark DSA layers.
/// Startup prewarm warms short-context `DsaPre` (matching the `#441` full-card census);
/// long-context `DsaPreScored` captures lazily on first >2,048-token use while all SWA,
/// `DsaSparkPost`, local/TP2, Tail, and DFly2 keys stay prewarmed at every context length.
pub const PREWARM_SHORT_CONTEXT_TOKENS: usize = 2048;

/// Reachable target decode/verify row limit `1..=limit` for startup prewarm.
pub fn prewarm_target_row_limit(
    decode_rows: usize,
    max_sequences: usize,
    draft_depth: usize,
) -> usize {
    decode_rows.min(max_sequences.saturating_mul(draft_depth.saturating_add(1)))
}

/// Reachable DFly2 draft member count limit `1..=limit` for startup prewarm.
pub fn prewarm_draft_count_limit(max_sequences: usize, draft_batch_capacity: usize) -> usize {
    max_sequences.min(draft_batch_capacity)
}

/// Per-layer graph sections emitted on GPU 0 for a TP1 Spark-routed decode layer.
///
/// The previous layer's `FfnFinish` fuses into the start of the first section
/// (`prev_ffn: true` for every layer after a Spark-routed predecessor), `SparkRouter`
/// fuses into the end of the last section, and `shared_ffn` runs eagerly between
/// `waves.send` and `waves.land` in the Spark RDMA shadow (matching GLM 5.3).
pub fn tp1_spark_layer_sections(
    is_sparse: bool,
    _all_single_row: bool,
    need_score: bool,
) -> &'static [Section] {
    if !is_sparse {
        &[Section::SwaSpark]
    } else if need_score {
        &[Section::DsaPreScored, Section::DsaSparkPost]
    } else {
        &[Section::DsaPre, Section::DsaSparkPost]
    }
}

/// Result of attempting a capture-only startup prewarm for one graph key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrewarmOutcome {
    /// Recorded and committed a new executable into the bank.
    Captured,
    /// Key needed no new capture (already cached, permanently eager / `< min_nodes`,
    /// or bank unattached).
    AlreadyCached,
    /// Per-key capture failure (`begin_capture`, non-OOM `end_capture`/`instantiate`,
    /// or capture-specific/invalidated recording error). Leaves the key untouched
    /// (`touched` NOT inserted) so normal eager 1st-touch handles it lazily without
    /// aborting remaining keys or ranks.
    KeyDeclined,
    /// Confirmed bank/reserve capacity refusal (`cache_ticket` returned `None`,
    /// `GraphCacheEager`, or `CUTEAFD_STATUS_ALLOCATION_FAILED`). Stops further
    /// prewarm captures on this rank's bank only.
    ReserveExhausted,
}

/// Per-rank counters accumulated during a startup prewarm phase (draft or target).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrewarmPhaseSummary {
    pub captured: usize,
    pub already_cached: usize,
    pub key_declined: usize,
    pub reserve_exhausted: bool,
}

impl PrewarmPhaseSummary {
    pub fn record(&mut self, outcome: PrewarmOutcome) {
        match outcome {
            PrewarmOutcome::Captured => self.captured += 1,
            PrewarmOutcome::AlreadyCached => self.already_cached += 1,
            PrewarmOutcome::KeyDeclined => self.key_declined += 1,
            PrewarmOutcome::ReserveExhausted => self.reserve_exhausted = true,
        }
    }

    pub fn merge(&mut self, other: Self) {
        self.captured += other.captured;
        self.already_cached += other.already_cached;
        self.key_declined += other.key_declined;
        self.reserve_exhausted |= other.reserve_exhausted;
    }
}

/// Orchestrates startup prewarm over independent draft (rank 0) and target (all ranks)
/// phases with per-rank reserve-exhaustion tracking.
///
/// - A draft `KeyDeclined` leaves that draft key lazy and never suppresses remaining
///   draft sections or target prewarm.
/// - Reserve exhaustion is tracked per rank: if rank 0 exhausts its reserve during
///   draft or target prewarm, rank 0 stops further captures while unaffected ranks
///   (e.g. rank 1 on TP2) continue capturing until every rank is exhausted or all
///   target widths finish.
#[allow(clippy::too_many_arguments)]
pub fn run_prewarm_phases<C>(
    ctx: &mut C,
    rank_count: usize,
    draft_limit: usize,
    target_limit: usize,
    mut rank_exhausted: impl FnMut(&C, usize) -> bool,
    mut take_rank_summary: impl FnMut(&C, usize) -> PrewarmPhaseSummary,
    mut prewarm_draft_count: impl FnMut(&mut C, usize) -> Result<PrewarmPhaseSummary>,
    mut prewarm_target_row: impl FnMut(&mut C, usize) -> Result<()>,
) -> Result<(PrewarmPhaseSummary, Vec<PrewarmPhaseSummary>)> {
    let mut draft_summary = PrewarmPhaseSummary::default();
    if draft_limit > 0 && rank_count > 0 {
        for count in 1..=draft_limit {
            if rank_exhausted(ctx, 0) {
                draft_summary.reserve_exhausted = true;
                break;
            }
            let step_summary = prewarm_draft_count(ctx, count)?;
            draft_summary.merge(step_summary);
            if step_summary.reserve_exhausted || rank_exhausted(ctx, 0) {
                draft_summary.reserve_exhausted = true;
                break;
            }
        }
        // Reset rank 0's phase accumulator so target counts track independently of draft.
        let _ = take_rank_summary(ctx, 0);
    }
    if rank_count > 0 && !(0..rank_count).all(|rank| rank_exhausted(ctx, rank)) {
        for rows in 1..=target_limit {
            if (0..rank_count).all(|rank| rank_exhausted(ctx, rank)) {
                break;
            }
            prewarm_target_row(ctx, rows)?;
        }
    }
    let target_summaries = (0..rank_count)
        .map(|rank| {
            let mut summary = take_rank_summary(ctx, rank);
            summary.reserve_exhausted |= rank_exhausted(ctx, rank);
            summary
        })
        .collect();
    Ok((draft_summary, target_summaries))
}

pub struct Hy4Graphs<'a> {
    bank: RefCell<GraphBank<Key, GraphOwner<'a, ()>>>,
    // A section found to contain fewer than two native nodes always stays eager.
    eager: RefCell<HashSet<Key>>,
    touched: RefCell<HashSet<Key>>,
    device: i32,
    first_touch_pending: Cell<bool>,
    prewarm_capture_only: Cell<bool>,
    prewarm_reserve_exhausted: Cell<bool>,
    prewarm_summary: Cell<PrewarmPhaseSummary>,
    last_prewarm_outcome: Cell<Option<PrewarmOutcome>>,
}

impl<'a> Hy4Graphs<'a> {
    pub fn new() -> Self {
        Self {
            bank: RefCell::new(GraphBank::with_family("hy4_flash")),
            eager: RefCell::new(HashSet::new()),
            touched: RefCell::new(HashSet::new()),
            device: -1,
            first_touch_pending: Cell::new(false),
            prewarm_capture_only: Cell::new(false),
            prewarm_reserve_exhausted: Cell::new(false),
            prewarm_summary: Cell::new(PrewarmPhaseSummary::default()),
            last_prewarm_outcome: Cell::new(None),
        }
    }

    pub fn attach(
        &mut self,
        library: &'a cuteafd_ffi::NativeLibrary,
        device: i32,
        policy: cuteafd_loader_placement::placement::graph_reserve::Resolved,
    ) -> Result<()> {
        self.bank.get_mut().attach_device(
            library,
            device,
            policy.bytes,
            Site {
                name: "hy4_flash.section",
                cycle: Cycle::Other,
                preference: Preference::Adaptive,
                bootstrap: 2 << 20,
                basis: Basis::Bytes,
                spans_devices: super::graph_sites::spans("hy4_flash.section", false),
            },
        )?;
        device::set_reserve_policy(device, policy)?;
        self.device = device;
        Ok(())
    }

    pub fn attached(&self) -> bool {
        self.bank.borrow().cache_attached()
    }

    pub fn cycle(&self, cycle: Cycle) {
        self.bank
            .borrow_mut()
            .cache_cycle(cycle);
    }

    pub fn clear_drained(&self) {
        self.bank.borrow_mut().cache_clear_drained();
    }

    pub(super) fn retained_draft_rows(&self, rows: usize) -> usize {
        self.bank.borrow().count(|key| {
            key.rows == rows
                && matches!(
                    key.section,
                    Section::DraftFusion | Section::DraftLayer | Section::DraftCorrection
                )
        })
    }

    pub fn retained_rows(&self, rows: usize) -> usize {
        self.bank.borrow().count(|key| key.rows == rows)
    }

    pub fn retained_count(&self) -> usize {
        self.bank.borrow().len()
    }

    pub fn set_prewarm_capture_only(&self, enabled: bool) {
        if enabled {
            self.prewarm_reserve_exhausted.set(false);
            self.prewarm_summary.set(PrewarmPhaseSummary::default());
            self.last_prewarm_outcome.set(None);
        }
        self.prewarm_capture_only.set(enabled);
    }

    pub fn prewarm_reserve_exhausted(&self) -> bool {
        self.prewarm_reserve_exhausted.get()
    }

    pub fn clear_last_prewarm_outcome(&self) {
        self.last_prewarm_outcome.set(None);
    }

    pub fn last_prewarm_outcome(&self) -> Option<PrewarmOutcome> {
        self.last_prewarm_outcome.get()
    }

    pub fn take_prewarm_phase_summary(&self) -> PrewarmPhaseSummary {
        self.prewarm_summary.replace(PrewarmPhaseSummary::default())
    }

    fn record_prewarm_outcome(&self, outcome: PrewarmOutcome) -> PrewarmOutcome {
        self.last_prewarm_outcome.set(Some(outcome));
        if outcome == PrewarmOutcome::ReserveExhausted {
            self.prewarm_reserve_exhausted.set(true);
        }
        let mut summary = self.prewarm_summary.get();
        summary.record(outcome);
        self.prewarm_summary.set(summary);
        outcome
    }

    pub fn first_touch_pending(&self) -> bool { self.first_touch_pending.get() }

    pub fn observed(&self) {
        self.first_touch_pending.set(false);
    }

    pub fn tick(&self) {
        self.bank.borrow_mut().cache_tick();
    }

    pub fn visit(&self, visit: &mut device::GraphVisitor<'_>) -> Result<()> {
        visit(self.device, "hy4_flash.section", false, &mut *self.bank.borrow_mut())
    }

    pub(super) fn draft(
        &self, rows: usize, stage: usize, section: Section, stream: &Stream<'a>,
        work: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        self.run(Key::new(stage, rows, section), stream, work)
    }

    pub fn run(
        &self,
        key: Key,
        stream: &Stream<'a>,
        mut work: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        if self.prewarm_capture_only.get() {
            let _ = self.prewarm_capture(key, stream, work)?;
            return Ok(());
        }
        if !self.attached() || self.eager.borrow().contains(&key) {
            return work();
        }
        // First use initializes modules/workspaces eagerly; the outer step drains
        // before a later use can reserve capture growth for this geometry.
        if self.touched.borrow_mut().insert(key) {
            self.first_touch_pending.set(true);
            return work();
        }
        let cached = self.bank.borrow_mut().cached_launch(&key).map(|graph| graph.raw);
        if let Some(raw) = cached {
            return stream.device.run(|| {
                // SAFETY: containing Hy4Engine retains weights, cache, scratch, and EXL3 owners;
                // all rank streams drain before terminal clear or storage drop.
                unsafe { crate::shared::decode_graph::launch(&stream.device.library, raw, stream.raw, self.bank.borrow().launch_tally()) }
            });
        }
        let Some(mut ticket) = self
            .bank
            .borrow_mut()
            .cache_ticket(&key, false, None)
        else {
            return work();
        };
        stream.device.run(|| {
            let library = stream.device.library;
            // SAFETY: sections contain only ordered rank-local launches on this stream over persistent storage.
            if let Err(error) = unsafe { crate::shared::decode_graph::begin_capture(&library, stream.raw, &ticket) } {
                if self.bank.borrow_mut().cache_ticket_failed(ticket, &error) {
                    tracing::warn!(%error, ?key, "Hy4-flash capture unavailable; running eagerly");
                }
                return work();
            }
            let result = work();
            // SAFETY: always end this stream's capture, including a failed section.
            let captured = unsafe { crate::shared::decode_graph::end_capture(&library, stream.raw, &mut ticket) };
            if let Err(error) = result {
                self.bank
                    .borrow_mut()
                    .cache_ticket_failed(ticket, captured.as_ref().err().unwrap_or(&error));
                if let Ok((raw, ..)) = captured {
                    // SAFETY: failed capture has never launched.
                    unsafe {
                        let _ = library.cuda_graph_exec_destroy(raw);
                    }
                }
                return Err(error);
            }
            let (raw, nodes, width, spans_devices, inspection_error) = match captured {
                Ok(topology) => topology,
                Err(error) => {
                    if self.bank.borrow_mut().cache_ticket_failed(ticket, &error) {
                        tracing::warn!(%error, ?key, "Hy4-flash instantiate unavailable; running eagerly");
                    }
                    return work();
                }
            };
            // SAFETY: exclusive executable ownership; all captured allocations belong to Hy4Engine,
            // not the cache entry, and terminate() drains + clears banks before dropping storage.
            let graph = unsafe { GraphOwner::new(library, stream.device.id, raw, ())? };
            if !retain(nodes, inspection_error.is_none()) {
                self.eager.borrow_mut().insert(key);
                drop(graph);
                drop(ticket);
                return work();
            }
            self.bank
                .borrow_mut()
                .cache_commit(key, graph, ticket, nodes as u64, width, spans_devices);
            // SAFETY: committed executable retains the same persistent pointer contract.
            unsafe { crate::shared::decode_graph::launch(&library, raw, stream.raw, self.bank.borrow().launch_tally()) }
        })
    }

    /// Record and commit `work` for `key` without launching it, for startup prewarm.
    fn prewarm_capture(
        &self,
        key: Key,
        stream: &Stream<'a>,
        work: impl FnMut() -> Result<()>,
    ) -> Result<PrewarmOutcome> {
        self.prewarm_capture_with_min_nodes(key, stream, 2, work)
    }

    fn prewarm_capture_with_min_nodes(
        &self,
        key: Key,
        stream: &Stream<'a>,
        min_nodes: usize,
        mut work: impl FnMut() -> Result<()>,
    ) -> Result<PrewarmOutcome> {
        if !self.attached() || self.eager.borrow().contains(&key) {
            return Ok(self.record_prewarm_outcome(PrewarmOutcome::AlreadyCached));
        }
        if self.bank.borrow().contains(&key) {
            self.touched.borrow_mut().insert(key);
            return Ok(self.record_prewarm_outcome(PrewarmOutcome::AlreadyCached));
        }
        if self.prewarm_reserve_exhausted.get() {
            return Ok(self.record_prewarm_outcome(PrewarmOutcome::ReserveExhausted));
        }
        let Some(mut ticket) = self.bank.borrow_mut().cache_ticket(&key, false, None) else {
            return Ok(self.record_prewarm_outcome(PrewarmOutcome::ReserveExhausted));
        };
        stream.device.run(|| {
            let library = stream.device.library;
            // SAFETY: sections contain only ordered rank-local launches on this stream over persistent storage.
            if let Err(error) =
                unsafe { crate::shared::decode_graph::begin_capture(&library, stream.raw, &ticket) }
            {
                if self.bank.borrow_mut().cache_ticket_failed(ticket, &error) {
                    tracing::warn!(%error, ?key, "Hy4-flash prewarm capture unavailable; leaving lazy");
                }
                let outcome = if is_reserve_exhaustion_error(&error) {
                    PrewarmOutcome::ReserveExhausted
                } else {
                    PrewarmOutcome::KeyDeclined
                };
                return Ok(self.record_prewarm_outcome(outcome));
            }
            let result = work();
            // SAFETY: always end this stream's capture without instantiating a failed recording.
            let source = unsafe { library.cuda_graph_capture_source(stream.raw) };
            if let Err(error) = result {
                let (capture_invalidated, capture_specific, reserve_oom, should_warn) = {
                    let source_err = source.as_ref().err();
                    let capture_invalidated = source_err.is_some_and(is_capture_invalidated_error);
                    let capture_specific =
                        is_capture_specific_recording_error(&error) || capture_invalidated;
                    let reserve_oom = is_reserve_exhaustion_error(&error)
                        || source_err.is_some_and(is_reserve_exhaustion_error);
                    let ticket_err = if is_reserve_exhaustion_error(&error) {
                        &error
                    } else {
                        source_err
                            .filter(|e| !is_small_graph_capture(e))
                            .unwrap_or(&error)
                    };
                    let should_warn = self
                        .bank
                        .borrow_mut()
                        .cache_ticket_failed(ticket, ticket_err);
                    (capture_invalidated, capture_specific, reserve_oom, should_warn)
                };
                drop(source);
                if capture_specific {
                    if should_warn {
                        tracing::warn!(
                            %error,
                            ?key,
                            capture_invalidated,
                            "Hy4-flash prewarm recording hit capture-specific failure; leaving lazy"
                        );
                    }
                    let outcome = if reserve_oom {
                        PrewarmOutcome::ReserveExhausted
                    } else {
                        PrewarmOutcome::KeyDeclined
                    };
                    return Ok(self.record_prewarm_outcome(outcome));
                }
                return Err(error);
            }
            let captured =
                source.and_then(|source| ticket.complete_source(&library, source, stream.raw));
            let (raw, nodes, width, spans_devices, inspection_error) = match captured {
                Ok(topology) => topology,
                Err(error) => {
                    if is_small_graph_capture(&error) {
                        self.bank.borrow_mut().cache_ticket_failed(ticket, &error);
                        self.eager.borrow_mut().insert(key);
                        self.touched.borrow_mut().insert(key);
                        return Ok(self.record_prewarm_outcome(PrewarmOutcome::AlreadyCached));
                    }
                    if self.bank.borrow_mut().cache_ticket_failed(ticket, &error) {
                        tracing::warn!(%error, ?key, "Hy4-flash prewarm instantiate unavailable; leaving lazy");
                    }
                    let outcome = if is_reserve_exhaustion_error(&error) {
                        PrewarmOutcome::ReserveExhausted
                    } else {
                        PrewarmOutcome::KeyDeclined
                    };
                    return Ok(self.record_prewarm_outcome(outcome));
                }
            };
            // SAFETY: exclusive executable ownership; terminate() drains + clears banks before drop.
            let graph = unsafe { GraphOwner::new(library, stream.device.id, raw, ())? };
            if !(inspection_error.is_none() && nodes >= min_nodes) {
                self.eager.borrow_mut().insert(key);
                self.touched.borrow_mut().insert(key);
                drop(graph);
                drop(ticket);
                return Ok(self.record_prewarm_outcome(PrewarmOutcome::AlreadyCached));
            }
            self.touched.borrow_mut().insert(key);
            self.bank
                .borrow_mut()
                .cache_commit(key, graph, ticket, nodes as u64, width, spans_devices);
            Ok(self.record_prewarm_outcome(PrewarmOutcome::Captured))
        })
    }
}

fn retain(nodes: usize, inspected: bool) -> bool {
    inspected && nodes >= 2
}

fn is_small_graph_capture(error: &anyhow::Error) -> bool {
    error
        .chain()
        .any(|cause| cause.is::<cuteafd_ffi::SmallGraphCapture>())
}

fn is_reserve_exhaustion_error(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause.is::<cuteafd_ffi::GraphCacheEager>()
            || cause
                .downcast_ref::<cuteafd_ffi::NativeStatusError>()
                .is_some_and(|native| native.status == cuteafd_ffi::CUTEAFD_STATUS_ALLOCATION_FAILED)
    })
}

fn is_capture_invalidated_error(error: &anyhow::Error) -> bool {
    if is_small_graph_capture(error) {
        return false;
    }
    error.chain().any(|cause| {
        let Some(native) = cause.downcast_ref::<cuteafd_ffi::NativeStatusError>() else {
            return false;
        };
        if native.context != "cuda_graph_capture_source" {
            return false;
        }
        let detail = native.detail.as_str();
        if detail.contains("source graph nodes") {
            return false;
        }
        native.status == cuteafd_ffi::CUTEAFD_STATUS_CAPTURE_REQUIRES_PREPARE
            || detail.contains("cudaStreamEndCapture")
            || detail.contains("null captured source")
            || has_cuda_capture_error_text(detail)
    })
}

fn is_capture_specific_recording_error(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        if let Some(native) = cause.downcast_ref::<cuteafd_ffi::NativeStatusError>() {
            if native.status == cuteafd_ffi::CUTEAFD_STATUS_CAPTURE_REQUIRES_PREPARE {
                return true;
            }
            if has_cuda_capture_error_text(&native.detail) {
                return true;
            }
        }
        has_cuda_capture_error_text(&cause.to_string())
    })
}

fn has_cuda_capture_error_text(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("operation not permitted when stream is capturing")
        || lower.contains("operation failed due to a previous error during capture")
        || lower.contains("stream capture")
        || lower.contains("capturing stream")
        || lower.contains("cuda_error_stream_capture")
        || lower.contains("cudaerrorstreamcapture")
        || lower.contains("capture_requires_prepare")
        || has_cuda_capture_status_code(&lower)
}

fn has_cuda_capture_status_code(lower: &str) -> bool {
    // CUDA runtime/driver capture error codes 900..=908
    // (STREAM_CAPTURE_{UNSUPPORTED,INVALIDATED,MERGE,UNMATCHED,UNJOINED,ISOLATION,IMPLICIT,CAPTURED_EVENT,WRONG_THREAD}).
    (900..=908).any(|code| {
        let cuda_status = format!("cuda status {code}");
        let launch_status = format!("launch failed with status {code}");
        contains_status_token(lower, &cuda_status) || contains_status_token(lower, &launch_status)
    })
}

fn contains_status_token(haystack: &str, needle: &str) -> bool {
    haystack.match_indices(needle).any(|(idx, _)| {
        let after = idx + needle.len();
        !haystack[after..]
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_digit)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sections_never_retain_single_node_or_unknown_topology() {
        assert!(!retain(0, true));
        assert!(!retain(1, true));
        assert!(!retain(10, false));
        assert!(retain(2, true));
    }

    #[test]
    fn untraced_zero_reserve_runs_every_section_eagerly_without_capture() {
        let policy = cuteafd_loader_placement::placement::graph_reserve::resolve(None, 0, false, 0, 0).unwrap();
        assert_eq!(policy.bytes, 0);
        let mut bank: GraphBank<Key, ()> = GraphBank::with_family("hy4_flash");
        bank.attach_device_for_test(
            -2591,
            policy.bytes,
            Site {
                name: "hy4_flash.section",
                cycle: Cycle::Decode,
                preference: Preference::Adaptive,
                bootstrap: 2 << 20,
                basis: Basis::Bytes,
                spans_devices: false,
            },
        )
        .unwrap();
        for cycle in [Cycle::Decode, Cycle::Verify, Cycle::Prefill] {
            bank.cache_cycle(cycle);
            for layer in 0..42 {
                for section in [
                    Section::SwaLocal,
                    Section::SwaSpark,
                    Section::SwaAttn,
                    Section::DsaPre,
                    Section::DsaPreScored,
                    Section::DsaLocalPost,
                    Section::DsaSparkPost,
                    Section::FfnFrontend,
                    Section::SparkRouter,
                    Section::FfnFinish,
                    Section::Tail,
                    Section::LocalExperts,
                ] {
                    for rows in [1, 4, 16, 64] {
                        assert!(bank
                            .cache_ticket(&Key::new(layer, rows, section), false, None)
                            .is_none());
                    }
                }
            }
            bank.cache_tick();
            assert!(!bank.cache_needs_boundary());
        }
        assert!(bank
            .cached_launch(&Key::new(0, 1, Section::SwaLocal))
            .is_none());
    }

    #[test]
    fn bucketed_keys_share_one_rung_and_split_across_rungs() {
        use crate::families::hy4_common::live::graph_rows;
        let key = |rows, prev| Key::with_prev_ffn(3, graph_rows(Some(64), rows), Section::DsaPre, prev);
        for (a, b) in [(2, 4), (3, 4), (5, 8), (9, 16), (17, 32), (33, 48), (49, 64)] {
            assert_eq!(key(a, true), key(b, true), "{a} and {b} share a rung");
        }
        for (a, b) in [(1, 2), (4, 5), (8, 9), (32, 33), (48, 49)] {
            assert_ne!(key(a, true), key(b, true), "{a} and {b} sit on different rungs");
        }
        assert_ne!(key(3, true), key(3, false), "the fused previous-FFN finish stays in the key");
        // Exact-row graphs (off / unqualified auto) keep one key per width.
        let exact = |rows| Key::new(3, graph_rows(None, rows), Section::DsaSparkPost);
        assert_ne!(exact(2), exact(3));
        // Local experts run at the live rows inside a bucketed step.
        assert_ne!(Key::new(3, 2, Section::LocalExperts), Key::new(3, 3, Section::LocalExperts));
        assert_ne!(Key::new(3, 4, Section::LocalExperts), Key::new(3, 4, Section::FfnFrontend));
    }

    #[test]
    fn keys_are_geometry_only() {
        let key = Key::with_prev_ffn(8, 16, Section::SwaLocal, false);
        assert_eq!(key, Key::with_prev_ffn(8, 16, Section::SwaLocal, false));
        assert_ne!(key, Key { rows: 4, ..key });
        assert_ne!(key, Key { section: Section::DsaPre, ..key });
        assert_ne!(key, Key { prev_ffn: true, ..key });
    }

    #[test]
    fn tp1_spark_layer_section_sequence_is_minimal() {
        // Both single-row and multi-row verify SWA Spark layers run in 1 segment.
        assert_eq!(tp1_spark_layer_sections(false, true, false), &[Section::SwaSpark]);
        assert_eq!(tp1_spark_layer_sections(false, true, true), &[Section::SwaSpark]);
        assert_eq!(tp1_spark_layer_sections(false, false, false), &[Section::SwaSpark]);
        // Short-context (<=2048) DSA Spark layer: 2 segments around eager pending D2D + topk.
        assert_eq!(
            tp1_spark_layer_sections(true, true, false),
            &[Section::DsaPre, Section::DsaSparkPost]
        );
        // Long-context (>2048) DSA Spark layer: 2 segments (dsa_index_q folded into DsaPreScored).
        assert_eq!(
            tp1_spark_layer_sections(true, true, true),
            &[Section::DsaPreScored, Section::DsaSparkPost]
        );
    }

    #[test]
    fn decode_graphs_off_resolves_zero_reserve_and_selects_eager_route() {
        use cuteafd_loader_placement::placement::graph_reserve::disabled;
        use cuteafd_loader_hy4::{serving_capacity::hy4_graphs::reserve_policy_for, serving_capacity::hy4_graphs::Hy4GraphLayout};
        for (gpus, sparks, tp2_dfly2) in [(1, 0, false), (2, 0, false), (2, 0, true), (1, 1, false), (1, 4, false)] {
            let layout = Hy4GraphLayout::resolve(gpus, sparks);
            let policies: Vec<_> = (0..gpus)
                .map(|rank| reserve_policy_for(layout, gpus, rank, tp2_dfly2, false).unwrap())
                .collect();
            assert!(policies.iter().enumerate().all(|(rank, p)| *p == disabled(rank)));
            assert!(!policies.iter().any(|p| p.bytes > 0), "configure_graphs disables graphs_enabled and EventCycles");
            for (rank, policy) in policies.iter().enumerate() {
                let mut bank: GraphBank<Key, ()> = GraphBank::with_family("hy4_flash");
                let device = -2610 - (gpus as i32) * 20 - (sparks as i32) * 2 - (tp2_dfly2 as i32) - rank as i32;
                bank.attach_device_for_test(device, policy.bytes, Site {
                    name: "hy4_flash.section",
                    cycle: Cycle::Decode,
                    preference: Preference::Adaptive,
                    bootstrap: 2 << 20,
                    basis: Basis::Bytes,
                    spans_devices: false,
                }).unwrap();
                for cycle in [Cycle::Decode, Cycle::Verify] {
                    bank.cache_cycle(cycle);
                    for section in [Section::SwaLocal, Section::SwaSpark, Section::SwaAttn,
                        Section::DsaPre, Section::DsaSparkPost, Section::FfnFrontend, Section::Tail] {
                        assert!(bank.cache_ticket(&Key::new(0, 1, section), false, None).is_none());
                    }
                    bank.cache_tick();
                    assert!(!bank.cache_needs_boundary());
                }
            }
        }
    }

    #[test]
    fn prewarm_limits_cover_c16_target_and_dfly2_shapes() {
        assert_eq!(prewarm_target_row_limit(64, 16, 6), 64);
        assert_eq!(prewarm_draft_count_limit(16, 16), 16);
        assert_eq!(prewarm_target_row_limit(64, 1, 6), 7);
        assert_eq!(prewarm_draft_count_limit(1, 16), 1);
        assert_eq!(prewarm_target_row_limit(64, 8, 2), 24);
        assert_eq!(prewarm_target_row_limit(64, 16, 0), 16);
        assert_eq!(prewarm_draft_count_limit(32, 16), 16);
    }

    #[test]
    fn prewarm_capture_commits_without_launch_and_first_live_call_replays_zero_captures() -> Result<()> {
        use crate::shared::memory::device::Device;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let stream = Stream::new(Device { library: &library, id: 0 })?;
        let mut graphs = Hy4Graphs::new();
        graphs.bank.get_mut().attach_device_for_test(
            -2681,
            64 << 20,
            Site {
                name: "hy4_flash.section",
                cycle: Cycle::Other,
                preference: Preference::Adaptive,
                bootstrap: 2 << 20,
                basis: Basis::Bytes,
                spans_devices: false,
            },
        )?;
        graphs.device = -2681;

        // Prewarm SWA widths 1..=64 (member-count invariant) + DFly2 DraftCorrection step 5.
        let mut keys = Vec::with_capacity(65);
        for rows in 1..=64 {
            keys.push(Key::with_prev_ffn(1, rows, Section::SwaSpark, true));
        }
        keys.push(Key::new(5, 16 * 7, Section::DraftCorrection));

        graphs.cycle(Cycle::Other);
        graphs.set_prewarm_capture_only(true);
        let mut recorded = 0usize;
        for &key in &keys {
            graphs.prewarm_capture_with_min_nodes(key, &stream, 1, || {
                recorded += 1;
                Ok(())
            })?;
            // Mirror `settle_prewarm_cycle`: boundary observation replaces the
            // 2 MiB unmeasured bootstrap estimate with measured per-graph cost.
            graphs.bank.borrow_mut().cache_measured(256 << 10);
        }
        graphs.set_prewarm_capture_only(false);

        assert_eq!(recorded, keys.len());
        assert_eq!(graphs.retained_count(), keys.len());
        assert!(!graphs.prewarm_reserve_exhausted());
        let summary = graphs.take_prewarm_phase_summary();
        assert_eq!(
            summary,
            PrewarmPhaseSummary {
                captured: keys.len(),
                already_cached: 0,
                key_declined: 0,
                reserve_exhausted: false,
            }
        );
        let events_after_prewarm = fixture.events()?;
        assert_eq!(events_after_prewarm.matches('G').count(), keys.len());
        assert_eq!(events_after_prewarm.matches('L').count(), 0);

        graphs.cycle(Cycle::Verify);
        for &key in &keys {
            graphs.run(key, &stream, || {
                panic!("prewarmed Hy4-flash key {key:?} must replay on first live use");
            })?;
        }
        let events_after_live = fixture.events()?;
        assert_eq!(events_after_live.matches('G').count(), keys.len());
        assert_eq!(events_after_live.matches('L').count(), keys.len());
        graphs.clear_drained();
        Ok(())
    }

    #[test]
    fn prewarm_single_node_marks_eager_and_zero_reserve_declines_without_running_work() -> Result<()> {
        use crate::shared::memory::device::Device;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let stream = Stream::new(Device { library: &library, id: 0 })?;

        let mut graphs = Hy4Graphs::new();
        graphs.bank.get_mut().attach_device_for_test(
            -2682,
            64 << 20,
            Site {
                name: "hy4_flash.section",
                cycle: Cycle::Other,
                preference: Preference::Adaptive,
                bootstrap: 2 << 20,
                basis: Basis::Bytes,
                spans_devices: false,
            },
        )?;
        graphs.device = -2682;
        let key = Key::with_prev_ffn(0, 1, Section::SwaLocal, false);
        graphs.set_prewarm_capture_only(true);
        graphs.run(key, &stream, || Ok(()))?;
        graphs.set_prewarm_capture_only(false);
        assert!(graphs.eager.borrow().contains(&key));
        assert!(graphs.touched.borrow().contains(&key));
        assert_eq!(graphs.last_prewarm_outcome(), Some(PrewarmOutcome::AlreadyCached));
        assert!(!graphs.prewarm_reserve_exhausted());
        assert_eq!(graphs.retained_count(), 0);
        assert_eq!(fixture.events()?.matches('L').count(), 0);

        let mut tight = Hy4Graphs::new();
        tight.bank.get_mut().attach_device_for_test(
            -2683,
            0,
            Site {
                name: "hy4_flash.section",
                cycle: Cycle::Other,
                preference: Preference::Adaptive,
                bootstrap: 2 << 20,
                basis: Basis::Bytes,
                spans_devices: false,
            },
        )?;
        tight.device = -2683;
        let mut calls = 0usize;
        tight.set_prewarm_capture_only(true);
        tight.run(key, &stream, || {
            calls += 1;
            Ok(())
        })?;
        tight.set_prewarm_capture_only(false);
        assert_eq!(tight.last_prewarm_outcome(), Some(PrewarmOutcome::ReserveExhausted));
        assert!(tight.prewarm_reserve_exhausted());
        assert!(!tight.touched.borrow().contains(&key));
        assert_eq!(calls, 0);
        Ok(())
    }

    #[test]
    fn short_context_dsa_prewarm_boundary_and_lazy_scored_fallback() -> Result<()> {
        use crate::shared::memory::device::Device;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;

        // Hy4-flash carries no pt_stride/table_width in Key; TP1 Spark DSA prewarm covers
        // short-context DsaPre (<= 2048 tokens) and leaves long-context DsaPreScored (> 2048) lazy.
        assert_eq!(PREWARM_SHORT_CONTEXT_TOKENS, 2048);
        assert_eq!(
            tp1_spark_layer_sections(true, true, false),
            &[Section::DsaPre, Section::DsaSparkPost]
        );
        assert_eq!(
            tp1_spark_layer_sections(true, true, true),
            &[Section::DsaPreScored, Section::DsaSparkPost]
        );

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let stream = Stream::new(Device { library: &library, id: 0 })?;
        let mut graphs = Hy4Graphs::new();
        graphs.bank.get_mut().attach_device_for_test(
            -2684,
            64 << 20,
            Site {
                name: "hy4_flash.section",
                cycle: Cycle::Other,
                preference: Preference::Adaptive,
                bootstrap: 2 << 20,
                basis: Basis::Bytes,
                spans_devices: false,
            },
        )?;
        graphs.device = -2684;

        let short_dsa = Key::with_prev_ffn(3, 16, Section::DsaPre, true);
        let post_dsa = Key::new(3, 16, Section::DsaSparkPost);
        let long_dsa = Key::with_prev_ffn(3, 16, Section::DsaPreScored, true);

        graphs.cycle(Cycle::Other);
        graphs.set_prewarm_capture_only(true);
        assert_eq!(
            graphs.prewarm_capture_with_min_nodes(short_dsa, &stream, 1, || Ok(()))?,
            PrewarmOutcome::Captured
        );
        graphs.bank.borrow_mut().cache_measured(256 << 10);
        assert_eq!(
            graphs.prewarm_capture_with_min_nodes(post_dsa, &stream, 1, || Ok(()))?,
            PrewarmOutcome::Captured
        );
        graphs.bank.borrow_mut().cache_measured(256 << 10);
        graphs.set_prewarm_capture_only(false);

        graphs.cycle(Cycle::Verify);
        graphs.run(short_dsa, &stream, || panic!("short-context DsaPre must replay"))?;
        graphs.run(post_dsa, &stream, || panic!("DsaSparkPost must replay at any context"))?;
        let mut long_eager = 0usize;
        graphs.run(long_dsa, &stream, || {
            long_eager += 1;
            Ok(())
        })?;
        assert_eq!(long_eager, 1, "first >2048-token DsaPreScored falls back cleanly to 1st-touch eager");
        assert!(graphs.first_touch_pending());
        graphs.observed();
        // Prewarmed DsaPre and DsaSparkPost stay resident and replay capture-free.
        graphs.run(short_dsa, &stream, || panic!("short-context DsaPre must remain resident"))?;
        graphs.run(post_dsa, &stream, || panic!("DsaSparkPost must remain resident"))?;
        assert_eq!(fixture.events()?.matches('G').count(), 2);
        assert_eq!(fixture.events()?.matches('L').count(), 4);
        graphs.clear_drained();
        Ok(())
    }

    #[test]
    fn prewarm_distinguishes_key_decline_from_reserve_exhaustion_and_small_graph() -> Result<()> {
        use crate::shared::memory::device::Device;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let stream = Stream::new(Device { library: &library, id: 0 })?;

        let mut graphs = Hy4Graphs::new();
        graphs.bank.get_mut().attach_device_for_test(
            -2685,
            64 << 20,
            Site {
                name: "hy4_flash.section",
                cycle: Cycle::Other,
                preference: Preference::Adaptive,
                bootstrap: 2 << 20,
                basis: Basis::Bytes,
                spans_devices: false,
            },
        )?;
        graphs.device = -2685;

        let k_declined = Key::new(0, 7, Section::DraftFusion);
        let k_small = Key::new(1, 7, Section::DraftCorrection);
        let k_ok = Key::with_prev_ffn(1, 8, Section::SwaSpark, true);
        let k_oom = Key::with_prev_ffn(2, 8, Section::SwaSpark, true);
        let k_after_oom = Key::with_prev_ffn(3, 8, Section::SwaSpark, true);

        graphs.cycle(Cycle::Other);
        graphs.set_prewarm_capture_only(true);

        fixture.configure_capture(&library, 5)?;
        let out = graphs.prewarm_capture_with_min_nodes(k_declined, &stream, 1, || Ok(()))?;
        fixture.configure_capture(&library, 0)?;
        assert_eq!(out, PrewarmOutcome::KeyDeclined);
        assert!(!graphs.prewarm_reserve_exhausted());
        assert!(!graphs.touched.borrow().contains(&k_declined));
        assert!(!graphs.eager.borrow().contains(&k_declined));

        fixture.configure_capture(&library, cuteafd_ffi::CUTEAFD_STATUS_GRAPH_TOO_SMALL)?;
        let out = graphs.prewarm_capture_with_min_nodes(k_small, &stream, 1, || Ok(()))?;
        fixture.configure_capture(&library, 0)?;
        assert_eq!(out, PrewarmOutcome::AlreadyCached);
        assert!(!graphs.prewarm_reserve_exhausted());
        assert!(graphs.eager.borrow().contains(&k_small));
        assert!(graphs.touched.borrow().contains(&k_small));

        let out = graphs.prewarm_capture_with_min_nodes(k_ok, &stream, 1, || Ok(()))?;
        graphs.bank.borrow_mut().cache_measured(256 << 10);
        assert_eq!(out, PrewarmOutcome::Captured);
        assert!(!graphs.prewarm_reserve_exhausted());

        fixture.configure_capture(&library, cuteafd_ffi::CUTEAFD_STATUS_ALLOCATION_FAILED)?;
        let out = graphs.prewarm_capture_with_min_nodes(k_oom, &stream, 1, || Ok(()))?;
        fixture.configure_capture(&library, 0)?;
        assert_eq!(out, PrewarmOutcome::ReserveExhausted);
        assert!(graphs.prewarm_reserve_exhausted());
        assert!(!graphs.touched.borrow().contains(&k_oom));

        let mut after_oom_calls = 0usize;
        let out = graphs.prewarm_capture_with_min_nodes(k_after_oom, &stream, 1, || {
            after_oom_calls += 1;
            Ok(())
        })?;
        assert_eq!(out, PrewarmOutcome::ReserveExhausted);
        assert_eq!(after_oom_calls, 0);
        graphs.set_prewarm_capture_only(false);

        graphs.cycle(Cycle::Verify);
        let mut live_eager = 0usize;
        graphs.run(k_declined, &stream, || {
            live_eager += 1;
            Ok(())
        })?;
        assert_eq!(live_eager, 1);
        assert!(graphs.first_touch_pending());
        graphs.run(k_ok, &stream, || panic!("captured key must replay"))?;
        graphs.clear_drained();
        Ok(())
    }

    #[test]
    fn prewarm_recording_capture_invalidation_declines_lazily_while_logic_error_propagates() -> Result<()> {
        use crate::shared::memory::device::Device;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let stream = Stream::new(Device { library: &library, id: 0 })?;

        let prod_invalidated = anyhow::Error::new(cuteafd_ffi::NativeStatusError {
            context: "cuda_graph_capture_source".into(),
            status: 6,
            detail: "cudaStreamEndCapture failed: operation failed due to a previous error during capture".into(),
        });
        assert!(is_capture_invalidated_error(&prod_invalidated));
        let post_capture_nodes = anyhow::Error::new(cuteafd_ffi::NativeStatusError {
            context: "cuda_graph_capture_source".into(),
            status: 6,
            detail: "source graph nodes: invalid argument".into(),
        });
        assert!(!is_capture_invalidated_error(&post_capture_nodes));
        assert!(!is_capture_invalidated_error(&anyhow::Error::new(
            cuteafd_ffi::SmallGraphCapture { nodes: 1 }
        )));
        assert!(is_capture_specific_recording_error(&anyhow::Error::new(
            cuteafd_ffi::NativeStatusError {
                context: "linear".into(),
                status: cuteafd_ffi::CUTEAFD_STATUS_CAPTURE_REQUIRES_PREPARE,
                detail: "call prepare_cublas_handle before capture".into(),
            }
        )));
        assert!(is_capture_specific_recording_error(&anyhow::anyhow!(
            "loading foo failed with CUDA status 900"
        )));
        assert!(is_capture_specific_recording_error(&anyhow::anyhow!(
            "foo launch failed with status 901"
        )));
        for (context, detail) in [
            ("EXL3 core launch", "EXL3 core failed with CUDA status 900"),
            ("EXL3 sum launch", "EXL3 sum failed with CUDA status 900"),
            ("EXL3 route launch", "EXL3 route build failed with CUDA status 900"),
        ] {
            assert!(is_capture_specific_recording_error(&anyhow::Error::new(
                cuteafd_ffi::NativeStatusError {
                    context: context.into(),
                    status: 900,
                    detail: detail.into(),
                }
            )));
        }
        assert!(!is_capture_specific_recording_error(&anyhow::Error::new(
            cuteafd_ffi::NativeStatusError {
                context: "EXL3 core launch".into(),
                status: 700,
                detail: "EXL3 core failed with CUDA status 700".into(),
            }
        )));
        assert!(!is_capture_specific_recording_error(&anyhow::anyhow!(
            "loading foo failed with CUDA status 201"
        )));
        assert!(!is_capture_specific_recording_error(&anyhow::anyhow!(
            "loading foo failed with CUDA status 9000"
        )));
        assert!(!is_capture_specific_recording_error(&anyhow::anyhow!(
            "missing weight model.layers.0.weight"
        )));

        let mut graphs = Hy4Graphs::new();
        graphs.bank.get_mut().attach_device_for_test(
            -2686,
            64 << 20,
            Site {
                name: "hy4_flash.section",
                cycle: Cycle::Other,
                preference: Preference::Adaptive,
                bootstrap: 2 << 20,
                basis: Basis::Bytes,
                spans_devices: false,
            },
        )?;
        graphs.device = -2686;

        let k_invalidated = Key::with_prev_ffn(0, 1, Section::SwaLocal, false);
        let k_prepare = Key::with_prev_ffn(1, 1, Section::SwaLocal, false);
        let k_logic_err = Key::with_prev_ffn(2, 1, Section::SwaLocal, false);
        let k_logic_small = Key::with_prev_ffn(3, 1, Section::SwaLocal, false);

        graphs.cycle(Cycle::Other);
        graphs.set_prewarm_capture_only(true);

        // (a) Generic recording error + capture-invalidated end_capture -> Ok(KeyDeclined),
        //     does NOT abort startup, leaves key uncached and untouched for eager 1st-touch init.
        let out = graphs.prewarm_capture_with_min_nodes(k_invalidated, &stream, 1, || {
            fixture.configure_capture(&library, cuteafd_ffi::CUTEAFD_STATUS_CAPTURE_REQUIRES_PREPARE)?;
            anyhow::bail!("kernel hit uninitialized lazy workspace")
        })?;
        fixture.configure_capture(&library, 0)?;
        assert_eq!(out, PrewarmOutcome::KeyDeclined);
        assert!(!graphs.prewarm_reserve_exhausted());
        assert!(!graphs.touched.borrow().contains(&k_invalidated));
        assert!(!graphs.eager.borrow().contains(&k_invalidated));
        assert!(!graphs.first_touch_pending());
        assert_eq!(graphs.retained_count(), 0);

        // (b) Explicit capture-specific recording error (`CAPTURE_REQUIRES_PREPARE`) with
        //     clean end_capture -> Ok(KeyDeclined) without instantiating or launching.
        let out = graphs.prewarm_capture_with_min_nodes(k_prepare, &stream, 1, || {
            Err(anyhow::Error::new(cuteafd_ffi::NativeStatusError {
                context: "linear".into(),
                status: cuteafd_ffi::CUTEAFD_STATUS_CAPTURE_REQUIRES_PREPARE,
                detail: "call prepare_cublas_handle before capture".into(),
            }))
        })?;
        assert_eq!(out, PrewarmOutcome::KeyDeclined);
        assert!(!graphs.touched.borrow().contains(&k_prepare));
        assert_eq!(fixture.events()?.matches('G').count(), 0);
        assert_eq!(fixture.events()?.matches('L').count(), 0);

        // (c) Genuine non-capture section logic error with clean end_capture -> propagates Err!
        let err = graphs
            .prewarm_capture_with_min_nodes(k_logic_err, &stream, 1, || {
                anyhow::bail!("missing weight tensor model.layers.2.weight")
            })
            .expect_err("genuine non-capture recording error must abort startup");
        assert!(err.to_string().contains("missing weight tensor"), "{err:#}");
        assert!(!graphs.touched.borrow().contains(&k_logic_err));
        assert!(!graphs.eager.borrow().contains(&k_logic_err));
        assert_eq!(fixture.events()?.matches('G').count(), 0);

        // (d) Genuine non-capture error when end_capture sees SmallGraphCapture -> still propagates
        //     Err and must NOT falsely mark key permanently eager!
        let err = graphs
            .prewarm_capture_with_min_nodes(k_logic_small, &stream, 1, || {
                fixture.configure_capture(&library, cuteafd_ffi::CUTEAFD_STATUS_GRAPH_TOO_SMALL)?;
                anyhow::bail!("bad tensor shape")
            })
            .expect_err("non-capture error must still propagate even if 0..2 nodes were recorded");
        fixture.configure_capture(&library, 0)?;
        assert!(err.to_string().contains("bad tensor shape"), "{err:#}");
        assert!(!graphs.eager.borrow().contains(&k_logic_small));
        assert!(!graphs.touched.borrow().contains(&k_logic_small));
        graphs.set_prewarm_capture_only(false);

        // First live use of k_invalidated runs eagerly and sets first_touch_pending for settlement.
        graphs.cycle(Cycle::Decode);
        let mut live_calls = 0usize;
        graphs.run(k_invalidated, &stream, || {
            live_calls += 1;
            Ok(())
        })?;
        assert_eq!(live_calls, 1);
        assert!(graphs.first_touch_pending());
        graphs.clear_drained();
        Ok(())
    }

    #[test]
    fn prewarm_phases_separate_draft_and_target_and_track_per_rank_exhaustion() -> Result<()> {
        use crate::shared::memory::device::Device;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let stream0 = Stream::new(Device { library: &library, id: 0 })?;
        let stream1 = Stream::new(Device { library: &library, id: 1 })?;

        let make_rank = |dev: i32, reserve: u64| -> Result<Hy4Graphs<'_>> {
            let mut g = Hy4Graphs::new();
            g.bank.get_mut().attach_device_for_test(
                dev,
                reserve,
                Site {
                    name: "hy4_flash.section",
                    cycle: Cycle::Other,
                    preference: Preference::Adaptive,
                    bootstrap: 2 << 20,
                    basis: Basis::Bytes,
                    spans_devices: false,
                },
            )?;
            g.device = dev;
            g.cycle(Cycle::Other);
            g.set_prewarm_capture_only(true);
            Ok(g)
        };

        // Scenario 1: Draft KeyDeclined on count 1 must NOT suppress draft count 2 or target prewarm.
        let mut ranks = [make_rank(-2687, 64 << 20)?];
        let (draft_summary, target_summaries) = run_prewarm_phases(
            &mut ranks,
            1,
            2,
            4,
            |r, rank| r[rank].prewarm_reserve_exhausted(),
            |r, rank| r[rank].take_prewarm_phase_summary(),
            |r, count| {
                let mut s = PrewarmPhaseSummary::default();
                let key = Key::new(0, count * 7, Section::DraftCorrection);
                if count == 1 {
                    fixture.configure_capture(&library, 5)?;
                }
                let out = r[0].prewarm_capture_with_min_nodes(key, &stream0, 1, || Ok(()))?;
                fixture.configure_capture(&library, 0)?;
                if out == PrewarmOutcome::Captured {
                    r[0].bank.borrow_mut().cache_measured(256 << 10);
                }
                s.record(out);
                Ok(s)
            },
            |r, rows| {
                let key = Key::with_prev_ffn(1, rows, Section::SwaSpark, true);
                let out = r[0].prewarm_capture_with_min_nodes(key, &stream0, 1, || Ok(()))?;
                if out == PrewarmOutcome::Captured {
                    r[0].bank.borrow_mut().cache_measured(256 << 10);
                }
                Ok(())
            },
        )?;
        assert_eq!(draft_summary.key_declined, 1);
        assert_eq!(draft_summary.captured, 1);
        assert!(!draft_summary.reserve_exhausted);
        assert_eq!(target_summaries.len(), 1);
        assert_eq!(target_summaries[0].captured, 4);
        assert_eq!(target_summaries[0].key_declined, 0);
        assert!(!target_summaries[0].reserve_exhausted);
        assert_eq!(ranks[0].retained_count(), 5);
        ranks[0].clear_drained();

        // Scenario 2 (TP2): Rank 0 hits ReserveExhausted during draft (0 reserve),
        // while Rank 1 still has headroom (64 MiB) -> target prewarm STILL captures all widths on Rank 1!
        let mut tp2 = [make_rank(-2688, 0)?, make_rank(-2689, 64 << 20)?];
        let (draft_summary, target_summaries) = run_prewarm_phases(
            &mut tp2,
            2,
            2,
            4,
            |r, rank| r[rank].prewarm_reserve_exhausted(),
            |r, rank| r[rank].take_prewarm_phase_summary(),
            |r, count| {
                let mut s = PrewarmPhaseSummary::default();
                let key = Key::new(0, count * 7, Section::DraftFusion);
                let out = r[0].prewarm_capture_with_min_nodes(key, &stream0, 1, || Ok(()))?;
                s.record(out);
                Ok(s)
            },
            |r, rows| {
                let key = Key::with_prev_ffn(0, rows, Section::SwaAttn, false);
                let _ = r[0].prewarm_capture_with_min_nodes(key, &stream0, 1, || Ok(()))?;
                let out1 = r[1].prewarm_capture_with_min_nodes(key, &stream1, 1, || Ok(()))?;
                if out1 == PrewarmOutcome::Captured {
                    r[1].bank.borrow_mut().cache_measured(256 << 10);
                }
                Ok(())
            },
        )?;
        assert!(draft_summary.reserve_exhausted);
        assert_eq!(draft_summary.captured, 0);
        assert!(target_summaries[0].reserve_exhausted);
        assert_eq!(target_summaries[0].captured, 0);
        assert!(!target_summaries[1].reserve_exhausted);
        assert_eq!(target_summaries[1].captured, 4);
        assert_eq!(tp2[0].retained_count(), 0);
        assert_eq!(tp2[1].retained_count(), 4);
        tp2[0].clear_drained();
        tp2[1].clear_drained();

        // Scenario 3 (TP2 mid-target exhaustion): Rank 0 exhausts via OOM on width 2 while Rank 1
        // has headroom -> Rank 0 keeps width 1 and stops, Rank 1 captures all 4 widths cleanly!
        let mut tp2_mid = [make_rank(-2690, 64 << 20)?, make_rank(-2691, 64 << 20)?];
        let (_, target_summaries) = run_prewarm_phases(
            &mut tp2_mid,
            2,
            0,
            4,
            |r, rank| r[rank].prewarm_reserve_exhausted(),
            |r, rank| r[rank].take_prewarm_phase_summary(),
            |_, _| unreachable!(),
            |r, rows| {
                let key = Key::with_prev_ffn(0, rows, Section::SwaAttn, false);
                if rows == 2 {
                    fixture.configure_capture(&library, cuteafd_ffi::CUTEAFD_STATUS_ALLOCATION_FAILED)?;
                }
                let out0 = r[0].prewarm_capture_with_min_nodes(key, &stream0, 1, || Ok(()))?;
                fixture.configure_capture(&library, 0)?;
                if out0 == PrewarmOutcome::Captured {
                    r[0].bank.borrow_mut().cache_measured(256 << 10);
                }
                let out1 = r[1].prewarm_capture_with_min_nodes(key, &stream1, 1, || Ok(()))?;
                if out1 == PrewarmOutcome::Captured {
                    r[1].bank.borrow_mut().cache_measured(256 << 10);
                }
                Ok(())
            },
        )?;
        assert_eq!(target_summaries[0].captured, 1);
        assert!(target_summaries[0].reserve_exhausted);
        assert_eq!(target_summaries[1].captured, 4);
        assert!(!target_summaries[1].reserve_exhausted);
        assert_eq!(tp2_mid[0].retained_count(), 1);
        assert_eq!(tp2_mid[1].retained_count(), 4);
        tp2_mid[0].clear_drained();
        tp2_mid[1].clear_drained();
        Ok(())
    }
}
