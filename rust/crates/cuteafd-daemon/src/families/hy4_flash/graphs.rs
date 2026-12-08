//! Persistent rank-local decode sections on the shared bounded device graph cache (#2591 C2).
//!
//! Host joins (Engram staging H2D/P2P, DSA indexer pending D2D + score/topk,
//! TP2 peer reductions, Spark expert exchange, and TP2 head gather) stay eager
//! outside capture so every captured section is strictly rank-local and depends
//! only on `(layer, rows, section)`.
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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    pub(crate) layer: usize,
    pub(crate) rows: usize,
    pub(crate) section: Section,
    /// True when the preceding layer's deferred FFN finish is fused into this section's start.
    pub(crate) prev_ffn: bool,
}

impl Key {
    pub(crate) const fn new(layer: usize, rows: usize, section: Section) -> Self {
        Self { layer, rows, section, prev_ffn: false }
    }

    pub(crate) const fn with_prev_ffn(layer: usize, rows: usize, section: Section, prev_ffn: bool) -> Self {
        Self { layer, rows, section, prev_ffn }
    }
}

/// Reachable target decode/verify row limit `1..=limit` for startup prewarm.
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

/// Per-layer graph sections emitted on GPU 0 for a TP1 Spark-routed decode layer.
///
/// The previous layer's `FfnFinish` fuses into the start of the first section
/// (`prev_ffn: true` for every layer after a Spark-routed predecessor), `SparkRouter`
/// fuses into the end of the last section, and `shared_ffn` runs eagerly between
/// `waves.send` and `waves.land` in the Spark RDMA shadow (matching GLM 5.3).
pub(crate) fn tp1_spark_layer_sections(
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

pub(crate) struct Hy4Graphs<'a> {
    bank: RefCell<GraphBank<Key, GraphOwner<'a, ()>>>,
    // A section found to contain fewer than two native nodes always stays eager.
    eager: RefCell<HashSet<Key>>,
    touched: RefCell<HashSet<Key>>,
    device: i32,
    first_touch_pending: Cell<bool>,
    prewarm_capture_only: Cell<bool>,
    prewarm_declined: Cell<bool>,
}

impl<'a> Hy4Graphs<'a> {
    pub(crate) fn new() -> Self {
        Self {
            bank: RefCell::new(GraphBank::with_family("hy4_flash")),
            eager: RefCell::new(HashSet::new()),
            touched: RefCell::new(HashSet::new()),
            device: -1,
            first_touch_pending: Cell::new(false),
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

    pub(crate) fn attached(&self) -> bool {
        self.bank.borrow().cache_attached()
    }

    pub(crate) fn cycle(&self, cycle: Cycle) {
        self.bank
            .borrow_mut()
            .cache_cycle(cycle);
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

    pub(crate) fn first_touch_pending(&self) -> bool { self.first_touch_pending.get() }

    pub(crate) fn observed(&self) {
        self.first_touch_pending.set(false);
    }

    pub(crate) fn tick(&self) {
        self.bank.borrow_mut().cache_tick();
    }

    pub(crate) fn visit(&self, visit: &mut device::GraphVisitor<'_>) -> Result<()> {
        visit(self.device, "hy4_flash.section", false, &mut *self.bank.borrow_mut())
    }

    pub(super) fn draft(
        &self, rows: usize, stage: usize, section: Section, stream: &Stream<'a>,
        work: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        self.run(Key::new(stage, rows, section), stream, work)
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
            if let Err(error) = unsafe { crate::shared::decode_graph::begin_capture(&library, stream.raw, &ticket) } {
                if self.bank.borrow_mut().cache_ticket_failed(ticket, &error) {
                    tracing::warn!(%error, ?key, "Hy4-flash prewarm capture unavailable; leaving lazy");
                }
                self.prewarm_declined.set(true);
                return Ok(());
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
                        tracing::warn!(%error, ?key, "Hy4-flash prewarm instantiate unavailable; leaving lazy");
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
            self.bank
                .borrow_mut()
                .cache_commit(key, graph, ticket, nodes as u64, width, spans_devices);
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
        let policy = cuteafd_loader::placement::graph_reserve::resolve(None, 0, false, 0, 0).unwrap();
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
        use cuteafd_loader::placement::graph_reserve::disabled;
        use cuteafd_loader::serving_capacity::hy4_graphs::{reserve_policy_for, Hy4GraphLayout};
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
        assert!(!graphs.prewarm_declined());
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
        assert!(!graphs.prewarm_declined());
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
        assert!(tight.prewarm_declined());
        assert_eq!(calls, 0);
        Ok(())
    }
}
