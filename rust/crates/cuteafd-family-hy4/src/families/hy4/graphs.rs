//! Persistent rank-local decode sections on the shared bounded device graph cache (#2550).
//!
//! Host joins (DSA index top-k, TP2 peer/context exchanges, Spark expert exchange,
//! and TP2 head handoff) stay eager outside capture so every captured section is
//! strictly rank-local and depends only on `(layer, rows, section)`.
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
    /// Full IndexCache layer pre-topk (TP1 local / TP2): optional prev-FFN iHC + MLA Q/KV/absorb + indexer projections & index_post.
    DsaFullPre,
    /// Shared IndexCache layer pre-attention (TP2): optional prev-FFN iHC + MLA Q/KV/absorb (zero indexer compute).
    DsaSharedPre,
    /// TP1 Spark-routed layer (Full and Shared IndexCache): optional prev-FFN iHC + MLA Q/KV/absorb
    /// + optional full-indexer `index_post` & `index_topk_decode` + `mla_dsa_decode` + sink/UV + o_proj
    /// + post-attn iHC + router.
    DsaSpark,
    /// TP1 local DSA post-indexer: `mla_dsa_decode` + sink/UV + o_proj + post-attn + Dense/MoE+EXL3+post-FFN.
    DsaLocalPost,
    /// DSA attention output only (TP2 before peer reduce).
    DsaAttnOut,
    /// Post-attn iHC + Dense/MoE frontend (TP2 local/dense; includes TP2 local EXL3 when onboarded).
    FfnFrontend,
    /// Spark-routed post-attention + router on rank 0, or post-attention + shared FFN on rank 1 (TP2).
    SparkRouter,
    /// Post-FFN combine + iHC post (non-deferred fallback).
    FfnFinish,
    /// Rank-0 final layer post-FFN combine + iHC post + terminal `hc_head`.
    Tail,
    /// Zero-waste bucketed decode only (#648): the onboarded RTX EXL3 experts (no live kernel),
    /// their F32 -> BF16 narrow and usage tally at the batch's exact rows, split out of the
    /// bucketed `DsaLocalPost` / `FfnFrontend` that routed them. Exact-row batches keep them fused.
    LocalExperts,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub layer: usize,
    pub rows: usize,
    pub section: Section,
    /// Bucketed decode page-table width/stride (`decode_page_stride`) when this
    /// section captures `index_topk_decode`, or `0` when it does not read the page table.
    pub table_width: usize,
    /// True when the preceding layer's deferred FFN finish is fused into this section's start.
    pub prev_ffn: bool,
}

impl Key {
    pub const fn new(layer: usize, rows: usize, section: Section) -> Self {
        Self { layer, rows, section, table_width: 0, prev_ffn: false }
    }

    pub const fn with_prev_ffn(layer: usize, rows: usize, section: Section, prev_ffn: bool) -> Self {
        Self { layer, rows, section, table_width: 0, prev_ffn }
    }

    pub const fn with_table(
        layer: usize,
        rows: usize,
        section: Section,
        table_width: usize,
        prev_ffn: bool,
    ) -> Self {
        Self { layer, rows, section, table_width, prev_ffn }
    }
}

/// Per-layer graph sections emitted on GPU 0 for a TP1 Spark-routed decode layer.
///
/// Both Full IndexCache layers (with bucketed `pt_stride` captured inside `index_topk_decode`)
/// and Shared IndexCache layers (with `table_width = 0`) execute as a single `DsaSpark`
/// segment from the previous layer's deferred FFN finish through this layer's router.
/// `shared_ffn` runs eagerly between `waves.send` and `waves.land` in the Spark RDMA shadow.
pub fn tp1_spark_layer_sections(can_capture_topk: bool, is_full_indexer: bool) -> &'static [Section] {
    if !is_full_indexer || can_capture_topk {
        &[Section::DsaSpark]
    } else {
        &[Section::DsaFullPre, Section::DsaAttnOut, Section::SparkRouter]
    }
}

/// Base short-context decode page-table bucket (64 pages = 4,096 tokens).
pub const PREWARM_SHORT_CONTEXT_PAGES: usize =
    crate::shared::decode_graph::MIN_PAGE_STRIDE;

/// Reachable target decode/verify row limit `1..=limit` for startup prewarm.
///
/// With a drafter of effective depth `draft_depth > 0`, up to `max_sequences` requests
/// verify `sum(1 + draft_i)` rows clipped to `decode_rows`. Without a drafter, each
/// sequence contributes one decode row (`1..=min(decode_rows, max_sequences)`).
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

/// The row keys the bucketed target sections capture at during startup prewarm of target
/// widths `1..=limit` (#648): each width's rung once, by the first width reaching it (the bank
/// skips the rest). Exact-row `LocalExperts` and `Tail` capture at every width; without
/// buckets every width is its own key.
pub fn prewarm_bucket_rungs(bucketed: Option<usize>, limit: usize) -> Vec<usize> {
    let mut rungs: Vec<usize> =
        (1..=limit).map(|rows| crate::families::hy4_common::live::graph_rows(bucketed, rows)).collect();
    rungs.dedup();
    rungs
}

/// Base short-context `table_width` bucket warmed at startup for TP1 Spark full-indexer
/// `DsaSpark` sections (`decode_page_stride(1, max_pages, max_seq_pages)`, i.e. up to 64 pages
/// / 4,096 tokens on standard pools, or `1` when TP2 `context_split` is active and keys carry
/// `table_width = 0`).
///
/// Startup prewarm intentionally warms ONLY this base short-context bucket: on `Layout::SingleSpark`
/// (`hy4-exl3-min`, 1 RTX + 4 Sparks), the `#441` full-card census measures `W1 = 966 MiB` for all
/// 5,312 base short-context graphs (64 widths × 80 target sections + 16 × 12 DFly2 sections,
/// ~186 KiB/graph) with soft/hard caps `1,160 / 1,164 MiB` (194 MiB headroom below soft cap).
/// Each larger `pt_stride` bucket (`128, 256, ...`) adds 20 full-indexer Spark layers × 64 widths
/// = 1,280 `DsaSpark` executables (~238+ MiB/bucket), which would exceed both the soft and hard
/// caps and evict/rekey the base short-context graphs via cold donors during prewarm. Contexts
/// crossing `base_table_width * 64` tokens fall back cleanly to lazy capture / cold-donor reuse
/// on first use, while shared-indexer layers (`table_width = 0`), local/dense layers, TP2
/// ContextSplit layers, Tail, and DFly2 remain prewarmed at every context length.
pub fn prewarm_base_table_width(
    context_split: bool,
    max_pages: usize,
    max_seq_pages: usize,
) -> usize {
    if context_split {
        1
    } else {
        debug_assert_eq!(
            PREWARM_SHORT_CONTEXT_PAGES,
            crate::shared::decode_graph::MIN_PAGE_STRIDE
        );
        crate::shared::decode_graph::decode_page_stride(1, max_pages, max_seq_pages)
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
    eager: RefCell<HashSet<Key>>,
    touched: RefCell<HashSet<Key>>,
    device: i32,
    prewarm_capture_only: Cell<bool>,
    prewarm_reserve_exhausted: Cell<bool>,
    prewarm_summary: Cell<PrewarmPhaseSummary>,
    last_prewarm_outcome: Cell<Option<PrewarmOutcome>>,
}

impl<'a> Hy4Graphs<'a> {
    pub fn new() -> Self {
        Self {
            bank: RefCell::new(GraphBank::with_family("hy4")),
            eager: RefCell::new(HashSet::new()),
            touched: RefCell::new(HashSet::new()),
            device: -1,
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
                name: "hy4.section",
                cycle: Cycle::Other,
                preference: Preference::Adaptive,
                bootstrap: 2 << 20,
                basis: Basis::Bytes,
                spans_devices: super::graph_sites::spans("hy4.section", false),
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
        self.bank.borrow_mut().cache_cycle(cycle);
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

    pub(super) fn draft(
        &self,
        rows: usize,
        stage: usize,
        section: Section,
        stream: &Stream<'a>,
        work: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        self.run(Key::new(stage, rows, section), stream, work)
    }

    pub fn tick(&self) {
        self.bank.borrow_mut().cache_tick();
    }

    pub fn visit(&self, visit: &mut device::GraphVisitor<'_>) -> Result<()> {
        visit(
            self.device,
            "hy4.section",
            false,
            &mut *self.bank.borrow_mut(),
        )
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
        if self.touched.borrow_mut().insert(key) {
            return work();
        }
        let cached = self
            .bank
            .borrow_mut()
            .cached_launch(&key)
            .map(|graph| graph.raw);
        if let Some(raw) = cached {
            return stream.device.run(|| {
                // SAFETY: containing Hy4Engine retains weights, cache, scratch, and EXL3 owners;
                // all rank streams drain before terminal clear or storage drop.
                unsafe { crate::shared::decode_graph::launch(&stream.device.library, raw, stream.raw, self.bank.borrow().launch_tally()) }
            });
        }
        let Some(mut ticket) = self.bank.borrow_mut().cache_ticket(&key, false, None) else {
            return work();
        };
        stream.device.run(|| {
            let library = stream.device.library;
            // SAFETY: sections contain only ordered rank-local launches on this stream over persistent storage.
            if let Err(error) =
                unsafe { crate::shared::decode_graph::begin_capture(&library, stream.raw, &ticket) }
            {
                if self.bank.borrow_mut().cache_ticket_failed(ticket, &error) {
                    tracing::warn!(%error, ?key, "Hy4 capture unavailable; running eagerly");
                }
                return work();
            }
            let result = work();
            // SAFETY: always end this stream's capture, including a failed section.
            let captured =
                unsafe { crate::shared::decode_graph::end_capture(&library, stream.raw, &mut ticket) };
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
                        tracing::warn!(%error, ?key, "Hy4 instantiate unavailable; running eagerly");
                    }
                    return work();
                }
            };
            // SAFETY: exclusive executable ownership; terminate() drains + clears banks before drop.
            let graph = unsafe { GraphOwner::new(library, stream.device.id, raw, ())? };
            if !retain(nodes, inspection_error.is_none()) {
                self.eager.borrow_mut().insert(key);
                drop(graph);
                drop(ticket);
                return work();
            }
            self.bank.borrow_mut().cache_commit(
                key,
                graph,
                ticket,
                nodes as u64,
                width,
                spans_devices,
            );
            // SAFETY: committed executable retains the same persistent pointer contract.
            unsafe { crate::shared::decode_graph::launch(&library, raw, stream.raw, self.bank.borrow().launch_tally()) }
        })
    }

    /// Record and commit `work` for `key` without launching it, for startup prewarm.
    /// Zero kernels execute during prewarm, so scratch, KV, Spark, and expert-usage
    /// counters remain untouched while every captured executable is ready for first-use replay.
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
                    tracing::warn!(%error, ?key, "Hy4 prewarm capture unavailable; leaving lazy");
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
                            "Hy4 prewarm recording hit capture-specific failure; leaving lazy"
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
                        tracing::warn!(%error, ?key, "Hy4 prewarm instantiate unavailable; leaving lazy");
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
            self.bank.borrow_mut().cache_commit(
                key,
                graph,
                ticket,
                nodes as u64,
                width,
                spans_devices,
            );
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
        let policy =
            cuteafd_loader_placement::placement::graph_reserve::resolve(None, 0, false, 0, 0).unwrap();
        assert_eq!(policy.bytes, 0);
        let mut bank: GraphBank<Key, ()> = GraphBank::with_family("hy4");
        bank.attach_device_for_test(
            -2550,
            policy.bytes,
            Site {
                name: "hy4.section",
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
            for layer in 0..78 {
                for section in [
                    Section::DsaFullPre,
                    Section::DsaSharedPre,
                    Section::DsaSpark,
                    Section::DsaLocalPost,
                    Section::DsaAttnOut,
                    Section::FfnFrontend,
                    Section::SparkRouter,
                    Section::FfnFinish,
                    Section::Tail,
                ] {
                    assert!(bank
                        .cache_ticket(&Key::new(layer, 1, section), false, None)
                        .is_none());
                }
            }
            bank.cache_tick();
            assert!(!bank.cache_needs_boundary());
        }
    }

    #[test]
    fn bucketed_prewarm_captures_each_rung_once_and_exact_widths_otherwise() {
        use crate::families::hy4_common::live::{graph_rows, ladder};
        // C1 DFly2 depth 6: widths 1..=7 key the target sections at rungs 1, 4 and 8.
        assert_eq!(prewarm_bucket_rungs(Some(64), 7), [1, 4, 8]);
        assert_eq!(prewarm_bucket_rungs(Some(64), 64), ladder(64));
        assert_eq!(prewarm_bucket_rungs(Some(40), 40), ladder(40));
        assert_eq!(prewarm_bucket_rungs(None, 5), [1, 2, 3, 4, 5]);
        assert!(prewarm_bucket_rungs(Some(64), 0).is_empty());
        // Every width replays the rung its prewarm captured, never wider than the decode width.
        for rows in 1..=64 {
            let rung = graph_rows(Some(64), rows);
            assert!(rows <= rung && rung <= 64 && prewarm_bucket_rungs(Some(64), rows).contains(&rung));
        }
    }

    #[test]
    fn bucketed_keys_match_within_a_rung_and_differ_across_rungs_table_and_prev_ffn() {
        use crate::families::hy4_common::live::graph_rows;
        let key = |rows, table, prev| {
            Key::with_table(5, graph_rows(Some(64), rows), Section::DsaSpark, table, prev)
        };
        // One rung: rows 5..=8 replay the graph rows 5 captured.
        for rows in 5..=8 {
            assert_eq!(key(rows, 64, true), key(5, 64, true));
        }
        // Across rungs, page-table widths and the fused previous FFN they differ.
        assert_ne!(key(4, 64, true), key(5, 64, true));
        assert_ne!(key(9, 64, true), key(8, 64, true));
        assert_ne!(key(5, 64, true), key(5, 128, true));
        assert_ne!(key(5, 64, true), key(5, 64, false));
        // Exact-row sections keep the live count.
        assert_ne!(Key::new(5, 5, Section::LocalExperts), Key::new(5, 8, Section::LocalExperts));
        assert_eq!(graph_rows(None, 5), 5);
    }

    #[test]
    fn tp1_spark_layer_section_sequence_is_one_segment_per_layer() {
        // Both Full IndexCache and Shared IndexCache Spark-routed layers execute in 1 graph segment.
        assert_eq!(tp1_spark_layer_sections(true, true), &[Section::DsaSpark]);
        assert_eq!(tp1_spark_layer_sections(true, false), &[Section::DsaSpark]);
        assert_eq!(tp1_spark_layer_sections(false, false), &[Section::DsaSpark]);
        // Keys normalize table_width=0 for shared-indexer layers and distinguish prev_ffn/table_width.
        let shared = Key::with_table(2, 1, Section::DsaSpark, 0, true);
        let full_4k = Key::with_table(1, 1, Section::DsaSpark, 64, false);
        let full_8k = Key::with_table(1, 1, Section::DsaSpark, 128, false);
        assert_ne!(full_4k, full_8k);
        assert_ne!(shared, Key { prev_ffn: false, ..shared });
    }

    #[test]
    fn decode_graphs_off_resolves_zero_reserve_and_selects_eager_route() {
        use cuteafd_loader_hy4::{families::hy4::graph_reserve::reserve_policy, families::hy4::graph_reserve::Layout};
        use cuteafd_loader_placement::{placement::graph_reserve::disabled, placement::AttentionPlacement};
        for (gpus, sparks, attention) in [(1, 4, AttentionPlacement::Heads), (2, 6, AttentionPlacement::Context)] {
            let layout = Layout::resolve(gpus, sparks, attention);
            let policies: Vec<_> = (0..gpus)
                .map(|rank| reserve_policy(layout, gpus, rank, false).unwrap())
                .collect();
            assert!(policies.iter().enumerate().all(|(rank, p)| *p == disabled(rank)));
            assert!(!policies.iter().any(|p| p.bytes > 0), "configure_graphs disables graphs_enabled and EventCycles");
            for (rank, policy) in policies.iter().enumerate() {
                let mut bank: GraphBank<Key, ()> = GraphBank::with_family("hy4");
                // Synthetic ordinals share one process-wide registry with parallel tests: keep
                // clear of the fixed -2540..=-2589 ordinals the other Hy4 graph tests attach.
                let device = -2500 - (gpus as i32) * 10 - rank as i32;
                bank.attach_device_for_test(device, policy.bytes, Site {
                    name: "hy4.section",
                    cycle: Cycle::Decode,
                    preference: Preference::Adaptive,
                    bootstrap: 2 << 20,
                    basis: Basis::Bytes,
                    spans_devices: false,
                }).unwrap();
                for cycle in [Cycle::Decode, Cycle::Verify] {
                    bank.cache_cycle(cycle);
                    for section in [Section::DsaFullPre, Section::DsaSharedPre, Section::DsaSpark,
                        Section::DsaLocalPost, Section::DsaAttnOut,
                        Section::FfnFrontend, Section::SparkRouter, Section::FfnFinish, Section::Tail] {
                        assert!(bank.cache_ticket(&Key::new(0, 1, section), false, None).is_none());
                    }
                    bank.cache_tick();
                    assert!(!bank.cache_needs_boundary());
                }
            }
        }
    }

    #[test]
    fn prewarm_limits_cover_c16_target_and_dfly2_shapes_and_match_479_accounting() {
        // C16 with DFly2 (depth=6): all 64 verify/decode widths + all 16 draft counts.
        assert_eq!(prewarm_target_row_limit(64, 16, 6), 64);
        assert_eq!(prewarm_draft_count_limit(16, 16), 16);
        // C1 with DFly2 (depth=6): widths 1..=7, draft count 1.
        assert_eq!(prewarm_target_row_limit(64, 1, 6), 7);
        assert_eq!(prewarm_draft_count_limit(1, 16), 1);
        // Reduced draft depth or speculator off.
        assert_eq!(prewarm_target_row_limit(64, 8, 2), 24);
        assert_eq!(prewarm_target_row_limit(64, 16, 0), 16);
        assert_eq!(prewarm_draft_count_limit(32, 16), 16);

        // Exact #479 capture accounting:
        // hy4-exl3-min (1 RTX + 4 Sparks, 0 onboarded, 78 layers):
        //   1 unseen target width = 2 (layer 0 DsaFullPre + DsaLocalPost) + 77 (DsaSpark) + 1 (Tail) = 80
        //   + 1 unseen DraftCorrection (step=5, rows=count*7) = 81.
        let min_target_per_width = 2 + 77 + 1;
        assert_eq!(min_target_per_width, 80);
        assert_eq!(min_target_per_width + 1, 81);
        // hy4-exl3-max (2 RTX + 6 Sparks, ContextSplit, 7 onboarded, 78 layers):
        //   1 unseen target width = (78 pre + 8 FfnFrontend + 70 SparkRouter + 1 Tail) on rank 0
        //                         + (78 pre + 8 FfnFrontend + 70 SparkRouter) on rank 1 = 157 + 156 = 313.
        let max_rank0_per_width = 78 + 8 + 70 + 1;
        let max_rank1_per_width = 78 + 8 + 70;
        assert_eq!(max_rank0_per_width, 157);
        assert_eq!(max_rank1_per_width, 156);
        assert_eq!(max_rank0_per_width + max_rank1_per_width, 313);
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
            -2581,
            64 << 20,
            Site {
                name: "hy4.section",
                cycle: Cycle::Other,
                preference: Preference::Adaptive,
                bootstrap: 2 << 20,
                basis: Basis::Bytes,
                spans_devices: false,
            },
        )?;
        graphs.device = -2581;

        // Prewarm C16 target widths 1..=64 plus DFly2 DraftCorrection step 5 (the exact #479 keys).
        let mut keys = Vec::with_capacity(65);
        for rows in 1..=64 {
            keys.push(Key::with_table(1, rows, Section::DsaSpark, 64, true));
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
        assert_eq!(
            events_after_prewarm.matches('L').count(),
            0,
            "capture-only prewarm must never launch executables"
        );

        // First live Verify/Decode call for every prewarmed key must hit cache directly:
        // 0 misses, 0 new captures, 0 eager body executions.
        graphs.cycle(Cycle::Verify);
        for &key in &keys {
            graphs.run(key, &stream, || {
                panic!("prewarmed key {key:?} must replay on first live use without eager fallback or recapture");
            })?;
        }
        let events_after_live = fixture.events()?;
        assert_eq!(
            events_after_live.matches('G').count(),
            keys.len(),
            "zero steady-state captures after prewarm"
        );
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

        // 1. Single-node section (CPU fixture reports nodes=1 < 2): marked eager + touched,
        //    0 launches, returns AlreadyCached, and does NOT trip reserve exhaustion.
        let mut graphs = Hy4Graphs::new();
        graphs.bank.get_mut().attach_device_for_test(
            -2582,
            64 << 20,
            Site {
                name: "hy4.section",
                cycle: Cycle::Other,
                preference: Preference::Adaptive,
                bootstrap: 2 << 20,
                basis: Basis::Bytes,
                spans_devices: false,
            },
        )?;
        graphs.device = -2582;
        let key = Key::new(0, 1, Section::DsaFullPre);
        graphs.set_prewarm_capture_only(true);
        graphs.run(key, &stream, || Ok(()))?;
        graphs.set_prewarm_capture_only(false);
        assert!(graphs.eager.borrow().contains(&key));
        assert!(graphs.touched.borrow().contains(&key));
        assert_eq!(graphs.last_prewarm_outcome(), Some(PrewarmOutcome::AlreadyCached));
        assert!(!graphs.prewarm_reserve_exhausted());
        assert_eq!(graphs.retained_count(), 0);
        assert_eq!(fixture.events()?.matches('L').count(), 0);

        // 2. Zero reserve: cache_ticket returns None -> ReserveExhausted WITHOUT running work().
        let mut tight = Hy4Graphs::new();
        tight.bank.get_mut().attach_device_for_test(
            -2583,
            0,
            Site {
                name: "hy4.section",
                cycle: Cycle::Other,
                preference: Preference::Adaptive,
                bootstrap: 2 << 20,
                basis: Basis::Bytes,
                spans_devices: false,
            },
        )?;
        tight.device = -2583;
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
        assert_eq!(calls, 0, "reserve-exhausted prewarm must not execute body eagerly");
        Ok(())
    }

    #[test]
    fn short_context_base_table_width_boundary_and_lazy_long_context_fallback() -> Result<()> {
        use crate::shared::decode_graph::decode_page_stride;
        use crate::shared::memory::device::Device;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_hy4::{families::hy4::graph_reserve::reserve_policy, families::hy4::graph_reserve::Layout};

        // Exact boundary math for TP1 Spark full-indexer DsaSpark prewarm scope:
        // base bucket is MIN_PAGE_STRIDE = 64 pages (4,096 tokens) on standard pools,
        // clamped cleanly on tiny pools, and unused (1) on TP2 ContextSplit.
        assert_eq!(PREWARM_SHORT_CONTEXT_PAGES, 64);
        assert_eq!(prewarm_base_table_width(false, 8192, 4096), 64);
        assert_eq!(prewarm_base_table_width(false, 32, 4096), 32);
        assert_eq!(prewarm_base_table_width(false, 8192, 16), 16);
        assert_eq!(prewarm_base_table_width(true, 8192, 4096), 1);

        let base = prewarm_base_table_width(false, 8192, 4096);
        for needed_pages in 1..=64 {
            assert_eq!(
                decode_page_stride(needed_pages, 8192, 4096),
                base,
                "contexts <= 4,096 tokens ({needed_pages} pages) stay in prewarmed base bucket"
            );
        }
        assert_eq!(decode_page_stride(65, 8192, 4096), 128);
        assert_ne!(decode_page_stride(65, 8192, 4096), base);

        // #441 reserve accounting: SingleSpark has W1=966 MiB, soft=1,160 MiB (194 MiB headroom),
        // hard=1,164 MiB. Each extra pt_stride bucket adds 20 Spark full-indexer layers * 64 widths
        // = 1,280 graphs (~238+ MiB at ~186+ KiB/graph), exceeding the 194 MiB headroom below soft cap.
        let single_spark = reserve_policy(Some(Layout::SingleSpark), 1, 0, true)?;
        assert_eq!(single_spark.base_bytes, 1160 << 20);
        assert_eq!(single_spark.bytes, 1164 << 20);
        let extra_bucket_graphs = 20usize * 64;
        assert_eq!(extra_bucket_graphs, 1280);

        // Fixture-backed behavioral boundary test:
        // Prewarm full-indexer DsaSpark at base table_width=64 and shared-indexer at table_width=0.
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let stream = Stream::new(Device { library: &library, id: 0 })?;
        let mut graphs = Hy4Graphs::new();
        graphs.bank.get_mut().attach_device_for_test(
            -2584,
            64 << 20,
            Site {
                name: "hy4.section",
                cycle: Cycle::Other,
                preference: Preference::Adaptive,
                bootstrap: 2 << 20,
                basis: Basis::Bytes,
                spans_devices: false,
            },
        )?;
        graphs.device = -2584;

        let full_4k = Key::with_table(1, 16, Section::DsaSpark, base, true);
        let shared = Key::with_table(2, 16, Section::DsaSpark, 0, true);
        let full_8k = Key::with_table(1, 16, Section::DsaSpark, decode_page_stride(65, 8192, 4096), true);

        graphs.cycle(Cycle::Other);
        graphs.set_prewarm_capture_only(true);
        assert_eq!(
            graphs.prewarm_capture_with_min_nodes(full_4k, &stream, 1, || Ok(()))?,
            PrewarmOutcome::Captured
        );
        graphs.bank.borrow_mut().cache_measured(256 << 10);
        assert_eq!(
            graphs.prewarm_capture_with_min_nodes(shared, &stream, 1, || Ok(()))?,
            PrewarmOutcome::Captured
        );
        graphs.bank.borrow_mut().cache_measured(256 << 10);
        graphs.set_prewarm_capture_only(false);

        // Short context (<= 64 pages): both full-indexer and shared-indexer replay with 0 captures.
        graphs.cycle(Cycle::Verify);
        graphs.run(full_4k, &stream, || panic!("short-context full_4k must replay without capture"))?;
        graphs.run(shared, &stream, || panic!("shared-indexer must replay without capture"))?;
        assert_eq!(fixture.events()?.matches('G').count(), 2);
        assert_eq!(fixture.events()?.matches('L').count(), 2);

        // Crossing 64 pages (table_width=128): falls back cleanly to lazy 1st-touch eager,
        // without evicting prewarmed full_4k or shared keys.
        let mut eager_8k = 0usize;
        graphs.run(full_8k, &stream, || {
            eager_8k += 1;
            Ok(())
        })?;
        assert_eq!(eager_8k, 1, "first >64-page use runs eagerly via normal 1st-touch path");
        assert!(graphs.touched.borrow().contains(&full_8k));
        // Base 4K full-indexer and shared-indexer keys remain resident and replay capture-free.
        graphs.run(full_4k, &stream, || panic!("base full_4k must remain resident after >64-page call"))?;
        graphs.run(shared, &stream, || panic!("shared-indexer must remain resident at >64 pages"))?;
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
            -2585,
            64 << 20,
            Site {
                name: "hy4.section",
                cycle: Cycle::Other,
                preference: Preference::Adaptive,
                bootstrap: 2 << 20,
                basis: Basis::Bytes,
                spans_devices: false,
            },
        )?;
        graphs.device = -2585;

        let k_declined = Key::new(0, 7, Section::DraftFusion);
        let k_small = Key::new(1, 7, Section::DraftCorrection);
        let k_ok = Key::with_table(1, 8, Section::DsaSpark, 64, true);
        let k_oom = Key::with_table(2, 8, Section::DsaSpark, 64, true);
        let k_after_oom = Key::with_table(3, 8, Section::DsaSpark, 64, true);

        graphs.cycle(Cycle::Other);
        graphs.set_prewarm_capture_only(true);

        // 1. Non-OOM instantiate/end_capture failure -> KeyDeclined, NOT ReserveExhausted,
        //    key left untouched (`touched` NOT inserted) so live 1st-touch handles it lazily.
        fixture.configure_capture(&library, 5)?;
        let out = graphs.prewarm_capture_with_min_nodes(k_declined, &stream, 1, || Ok(()))?;
        fixture.configure_capture(&library, 0)?;
        assert_eq!(out, PrewarmOutcome::KeyDeclined);
        assert!(!graphs.prewarm_reserve_exhausted());
        assert!(!graphs.touched.borrow().contains(&k_declined));
        assert!(!graphs.eager.borrow().contains(&k_declined));

        // 2. SmallGraphCapture (<= 2 nodes, status 10) -> AlreadyCached (marks eager + touched),
        //    neither KeyDeclined nor ReserveExhausted.
        fixture.configure_capture(&library, cuteafd_ffi::CUTEAFD_STATUS_GRAPH_TOO_SMALL)?;
        let out = graphs.prewarm_capture_with_min_nodes(k_small, &stream, 1, || Ok(()))?;
        fixture.configure_capture(&library, 0)?;
        assert_eq!(out, PrewarmOutcome::AlreadyCached);
        assert!(!graphs.prewarm_reserve_exhausted());
        assert!(graphs.eager.borrow().contains(&k_small));
        assert!(graphs.touched.borrow().contains(&k_small));

        // 3. Subsequent unrelated key captures cleanly because KeyDeclined did NOT stop prewarm.
        let out = graphs.prewarm_capture_with_min_nodes(k_ok, &stream, 1, || Ok(()))?;
        graphs.bank.borrow_mut().cache_measured(256 << 10);
        assert_eq!(out, PrewarmOutcome::Captured);
        assert!(!graphs.prewarm_reserve_exhausted());

        // 4. Allocation failure (OOM) -> ReserveExhausted; latches bank exhaustion so further
        //    prewarm attempts on this rank short-circuit without calling work().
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
        assert_eq!(after_oom_calls, 0, "exhausted rank must short-circuit without executing body");
        graphs.set_prewarm_capture_only(false);

        // Live 1st touch on the KeyDeclined draft key runs eagerly (was left untouched).
        graphs.cycle(Cycle::Verify);
        let mut live_eager = 0usize;
        graphs.run(k_declined, &stream, || {
            live_eager += 1;
            Ok(())
        })?;
        assert_eq!(live_eager, 1);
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

        // Direct predicate checks for production CUDA error strings and negative cases.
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
            -2586,
            64 << 20,
            Site {
                name: "hy4.section",
                cycle: Cycle::Other,
                preference: Preference::Adaptive,
                bootstrap: 2 << 20,
                basis: Basis::Bytes,
                spans_devices: false,
            },
        )?;
        graphs.device = -2586;

        let k_invalidated = Key::new(0, 1, Section::DsaFullPre);
        let k_prepare = Key::new(1, 1, Section::DsaFullPre);
        let k_logic_err = Key::new(2, 1, Section::DsaFullPre);
        let k_logic_small = Key::new(3, 1, Section::DsaFullPre);

        graphs.cycle(Cycle::Other);
        graphs.set_prewarm_capture_only(true);

        // (a) Generic recording error + capture-invalidated end_capture -> Ok(KeyDeclined),
        //     does NOT abort startup, leaves key uncached and untouched for live eager fallback.
        let out = graphs.prewarm_capture_with_min_nodes(k_invalidated, &stream, 1, || {
            fixture.configure_capture(&library, cuteafd_ffi::CUTEAFD_STATUS_CAPTURE_REQUIRES_PREPARE)?;
            anyhow::bail!("kernel hit uninitialized lazy workspace")
        })?;
        fixture.configure_capture(&library, 0)?;
        assert_eq!(out, PrewarmOutcome::KeyDeclined);
        assert!(!graphs.prewarm_reserve_exhausted());
        assert!(!graphs.touched.borrow().contains(&k_invalidated));
        assert!(!graphs.eager.borrow().contains(&k_invalidated));
        assert_eq!(graphs.retained_count(), 0);

        // (b) Explicit capture-specific recording error (`CAPTURE_REQUIRES_PREPARE`) even with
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

        // First live use of k_invalidated runs eagerly (normal 1st-touch initialization).
        graphs.cycle(Cycle::Decode);
        let mut live_calls = 0usize;
        graphs.run(k_invalidated, &stream, || {
            live_calls += 1;
            Ok(())
        })?;
        assert_eq!(live_calls, 1);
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
                    name: "hy4.section",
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
        let mut ranks = [make_rank(-2587, 64 << 20)?];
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
                let key = Key::with_table(1, rows, Section::DsaSpark, 64, true);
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
        let mut tp2 = [make_rank(-2588, 0)?, make_rank(-2589, 64 << 20)?];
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
                let key = Key::with_prev_ffn(0, rows, Section::DsaFullPre, false);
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
        let mut tp2_mid = [make_rank(-2540, 64 << 20)?, make_rank(-2541, 64 << 20)?];
        let (_, target_summaries) = run_prewarm_phases(
            &mut tp2_mid,
            2,
            0,
            4,
            |r, rank| r[rank].prewarm_reserve_exhausted(),
            |r, rank| r[rank].take_prewarm_phase_summary(),
            |_, _| unreachable!(),
            |r, rows| {
                let key = Key::with_prev_ffn(0, rows, Section::DsaFullPre, false);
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
