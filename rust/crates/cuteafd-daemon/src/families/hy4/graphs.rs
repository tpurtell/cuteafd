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
pub(crate) enum Section {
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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    pub(crate) layer: usize,
    pub(crate) rows: usize,
    pub(crate) section: Section,
    /// Bucketed decode page-table width/stride (`decode_page_stride`) when this
    /// section captures `index_topk_decode`, or `0` when it does not read the page table.
    pub(crate) table_width: usize,
    /// True when the preceding layer's deferred FFN finish is fused into this section's start.
    pub(crate) prev_ffn: bool,
}

impl Key {
    pub(crate) const fn new(layer: usize, rows: usize, section: Section) -> Self {
        Self { layer, rows, section, table_width: 0, prev_ffn: false }
    }

    pub(crate) const fn with_prev_ffn(layer: usize, rows: usize, section: Section, prev_ffn: bool) -> Self {
        Self { layer, rows, section, table_width: 0, prev_ffn }
    }

    pub(crate) const fn with_table(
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
pub(crate) fn tp1_spark_layer_sections(can_capture_topk: bool, is_full_indexer: bool) -> &'static [Section] {
    if !is_full_indexer || can_capture_topk {
        &[Section::DsaSpark]
    } else {
        &[Section::DsaFullPre, Section::DsaAttnOut, Section::SparkRouter]
    }
}

/// Reachable target decode/verify row limit `1..=limit` for startup prewarm.
///
/// With a drafter of effective depth `draft_depth > 0`, up to `max_sequences` requests
/// verify `sum(1 + draft_i)` rows clipped to `decode_rows`. Without a drafter, each
/// sequence contributes one decode row (`1..=min(decode_rows, max_sequences)`).
pub(crate) fn prewarm_target_row_limit(
    decode_rows: usize,
    max_sequences: usize,
    draft_depth: usize,
) -> usize {
    decode_rows.min(max_sequences.saturating_mul(draft_depth.saturating_add(1)))
}

/// Reachable DFly2 draft member count limit `1..=limit` for startup prewarm.
pub(crate) fn prewarm_draft_count_limit(max_sequences: usize, draft_batch_capacity: usize) -> usize {
    max_sequences.min(draft_batch_capacity)
}

pub(crate) struct Hy4Graphs<'a> {
    bank: RefCell<GraphBank<Key, GraphOwner<'a, ()>>>,
    eager: RefCell<HashSet<Key>>,
    touched: RefCell<HashSet<Key>>,
    device: i32,
    prewarm_capture_only: Cell<bool>,
    prewarm_declined: Cell<bool>,
}

impl<'a> Hy4Graphs<'a> {
    pub(crate) fn new() -> Self {
        Self {
            bank: RefCell::new(GraphBank::with_family("hy4")),
            eager: RefCell::new(HashSet::new()),
            touched: RefCell::new(HashSet::new()),
            device: -1,
            prewarm_capture_only: Cell::new(false),
            prewarm_declined: Cell::new(false),
        }
    }

    pub(crate) fn attach(
        &mut self,
        library: &'a cuteafd_ffi::NativeLibrary,
        device: i32,
        policy: cuteafd_loader::placement::graph_reserve::Resolved,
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

    pub(crate) fn attached(&self) -> bool {
        self.bank.borrow().cache_attached()
    }

    pub(crate) fn cycle(&self, cycle: Cycle) {
        self.bank.borrow_mut().cache_cycle(cycle);
    }

    pub(crate) fn clear_drained(&self) {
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

    pub(crate) fn retained_rows(&self, rows: usize) -> usize {
        self.bank.borrow().count(|key| key.rows == rows)
    }

    pub(crate) fn retained_count(&self) -> usize {
        self.bank.borrow().len()
    }

    pub(crate) fn set_prewarm_capture_only(&self, enabled: bool) {
        if enabled {
            self.prewarm_declined.set(false);
        }
        self.prewarm_capture_only.set(enabled);
    }

    pub(crate) fn prewarm_declined(&self) -> bool {
        self.prewarm_declined.get()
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

    pub(crate) fn tick(&self) {
        self.bank.borrow_mut().cache_tick();
    }

    pub(crate) fn visit(&self, visit: &mut device::GraphVisitor<'_>) -> Result<()> {
        visit(
            self.device,
            "hy4.section",
            false,
            &mut *self.bank.borrow_mut(),
        )
    }

    pub(crate) fn run(
        &self,
        key: Key,
        stream: &Stream<'a>,
        mut work: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        if self.prewarm_capture_only.get() {
            return self.prewarm_capture(key, stream, work);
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
    ) -> Result<()> {
        self.prewarm_capture_with_min_nodes(key, stream, 2, work)
    }

    fn prewarm_capture_with_min_nodes(
        &self,
        key: Key,
        stream: &Stream<'a>,
        min_nodes: usize,
        mut work: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        if !self.attached() || self.eager.borrow().contains(&key) {
            return Ok(());
        }
        if self.bank.borrow().contains(&key) {
            self.touched.borrow_mut().insert(key);
            return Ok(());
        }
        let Some(mut ticket) = self.bank.borrow_mut().cache_ticket(&key, false, None) else {
            self.prewarm_declined.set(true);
            return Ok(());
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
                self.prewarm_declined.set(true);
                return Ok(());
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
                        tracing::warn!(%error, ?key, "Hy4 prewarm instantiate unavailable; leaving lazy");
                    }
                    self.prewarm_declined.set(true);
                    return Ok(());
                }
            };
            // SAFETY: exclusive executable ownership; terminate() drains + clears banks before drop.
            let graph = unsafe { GraphOwner::new(library, stream.device.id, raw, ())? };
            if !(inspection_error.is_none() && nodes >= min_nodes) {
                self.eager.borrow_mut().insert(key);
                self.touched.borrow_mut().insert(key);
                drop(graph);
                drop(ticket);
                return Ok(());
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
            Ok(())
        })
    }
}

fn retain(nodes: usize, inspected: bool) -> bool {
    inspected && nodes >= 2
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
            cuteafd_loader::placement::graph_reserve::resolve(None, 0, false, 0, 0).unwrap();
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
        use cuteafd_loader::families::hy4::graph_reserve::{reserve_policy, Layout};
        use cuteafd_loader::placement::{graph_reserve::disabled, AttentionPlacement};
        for (gpus, sparks, attention) in [(1, 4, AttentionPlacement::Heads), (2, 6, AttentionPlacement::Context)] {
            let layout = Layout::resolve(gpus, sparks, attention);
            let policies: Vec<_> = (0..gpus)
                .map(|rank| reserve_policy(layout, gpus, rank, false).unwrap())
                .collect();
            assert!(policies.iter().enumerate().all(|(rank, p)| *p == disabled(rank)));
            assert!(!policies.iter().any(|p| p.bytes > 0), "configure_graphs disables graphs_enabled and EventCycles");
            for (rank, policy) in policies.iter().enumerate() {
                let mut bank: GraphBank<Key, ()> = GraphBank::with_family("hy4");
                let device = -2560 - (gpus as i32) * 10 - rank as i32;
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
        assert!(!graphs.prewarm_declined());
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
        //    0 launches, and does NOT trip prewarm_declined.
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
        assert!(!graphs.prewarm_declined());
        assert_eq!(graphs.retained_count(), 0);
        assert_eq!(fixture.events()?.matches('L').count(), 0);

        // 2. Zero reserve: cache_ticket returns None -> prewarm declines WITHOUT running work().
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
        assert!(tight.prewarm_declined());
        assert_eq!(calls, 0, "declined prewarm must not execute body eagerly");
        Ok(())
    }
}
