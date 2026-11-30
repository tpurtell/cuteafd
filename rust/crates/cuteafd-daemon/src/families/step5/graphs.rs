//! Persistent rank-local layer sections; transactional KV writes, RDMA-shadow
//! shared experts, and host/peer joins stay eager.
use crate::shared::{decode_graph::{device::{self, Basis, Cycle, Preference, Site}, GraphBank,
    GraphOwner}, memory::device::Stream};
use anyhow::Result;
use std::{cell::{Cell, RefCell}, collections::HashSet};
use cuteafd_loader::serving_capacity::step5_graphs::{self, Step5GraphLayout};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Section { Projection, Attention, Dense, Frontend }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Key {
    pub layer: usize,
    pub rows: usize,
    pub section: Section,
    /// True when the preceding routed layer's deferred FFN finish and residual
    /// copy are fused into the start of this projection section.
    pub prev_finish: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct WarmKey {
    layer: usize,
    section: Section,
    prev_finish: bool,
    regime: usize,
}

pub(super) struct Graphs<'a> {
    bank: RefCell<GraphBank<Key, GraphOwner<'a, ()>>>,
    // A section found to contain fewer than two nodes always stays eager.
    eager: RefCell<HashSet<Key>>,
    // Regimes whose eager first-touch pass has already drained and been observed.
    warmed: RefCell<HashSet<WarmKey>>,
    // Regimes that have completed a full drained first-touch step (O(1) lookup).
    warmed_regimes: RefCell<HashSet<usize>>,
    // Regimes executed eagerly in the current step; promoted on `observed()`.
    pending_warm: RefCell<HashSet<WarmKey>>,
    // Sorted unique row edges where compiled decode kernels switch variants.
    row_thresholds: Vec<usize>,
    device: i32,
    pins: HashSet<usize>,
    warming: Cell<bool>,
    first_touch_pending: Cell<bool>,
}

impl<'a> Graphs<'a> {
    pub(super) fn new() -> Self {
        Self { bank: RefCell::new(GraphBank::with_family("step5")),
            eager: RefCell::new(HashSet::new()),
            warmed: RefCell::new(HashSet::new()),
            warmed_regimes: RefCell::new(HashSet::new()),
            pending_warm: RefCell::new(HashSet::new()),
            row_thresholds: Vec::new(),
            device: -1,
            pins: HashSet::new(), warming: Cell::new(false), first_touch_pending: Cell::new(false) }
    }

    pub(super) fn attach(&mut self, library: &'a cuteafd_ffi::NativeLibrary, device: i32,
        rank: usize, ranks: usize, layout: Option<Step5GraphLayout>, max_rows: usize,
        row_thresholds: &[usize]) -> Result<()> {
        let policy = step5_graphs::policy(layout, ranks, rank)?;
        self.pins = step5_graphs::selected_rows(layout, max_rows)?.into_iter()
            .filter_map(|(rows, pin)| pin.then_some(rows)).collect();
        self.row_thresholds = row_thresholds.iter().copied().filter(|&edge| edge > 0 && edge < max_rows).collect();
        self.row_thresholds.sort_unstable();
        self.row_thresholds.dedup();
        self.bank.get_mut().attach_device(library, device, policy.bytes, Site {
            name: "step5.section", cycle: Cycle::Other, preference: Preference::Adaptive,
            bootstrap: 2 << 20, basis: Basis::Bytes, spans_devices: super::graph_sites::spans("step5.section", false),
        })?;
        device::set_reserve_policy(device, policy)?;
        self.device = device;
        if step5_graphs::prewarm(layout).is_none() {
            tracing::info!(?layout, rank, reserve = policy.bytes, source = policy.source,
                row_thresholds = ?self.row_thresholds,
                "Step-5 graph layout has no trace inventory: lazy capture within the family × ranks envelope");
        }
        Ok(())
    }

    pub(super) fn warming(&self, enabled: bool) { self.warming.set(enabled); }
    pub(super) fn cycle(&self, cycle: Cycle) {
        self.bank.borrow_mut().cache_cycle(if self.warming.get() { Cycle::Other } else { cycle });
    }
    pub(super) fn clear_drained(&self) { self.bank.borrow_mut().cache_clear_drained(); }
    pub(super) fn retained_rows(&self, rows: usize) -> usize {
        self.bank.borrow().count(|key| key.rows == rows)
    }
    pub(super) fn row_regime(&self, rows: usize) -> usize {
        regime_for(&self.row_thresholds, rows)
    }
    /// True once a complete step in `rows`'s regime has finished its eager
    /// first-touch pass, drained, and been promoted by `observed()`.
    pub(super) fn regime_warmed(&self, rows: usize) -> bool {
        self.warmed_regimes.borrow().contains(&self.row_regime(rows))
    }
    pub(super) fn first_touch_pending(&self) -> bool { self.first_touch_pending.get() }
    pub(super) fn is_warming(&self) -> bool { self.warming.get() }
    pub(super) fn observed(&self) {
        self.first_touch_pending.set(false);
        let mut pending = self.pending_warm.borrow_mut();
        if !pending.is_empty() {
            let mut warmed = self.warmed.borrow_mut();
            let mut regimes = self.warmed_regimes.borrow_mut();
            for key in pending.drain() {
                regimes.insert(key.regime);
                warmed.insert(key);
            }
        }
    }
    pub(super) fn tick(&self) { self.bank.borrow_mut().cache_tick(); }
    pub(super) fn visit(&self, visit: &mut device::GraphVisitor<'_>) -> Result<()> {
        visit(self.device, "step5.section", false, &mut *self.bank.borrow_mut())
    }

    pub(super) fn run(&self, key: Key, stream: &Stream<'a>, work: impl Fn() -> Result<()>) -> Result<()> {
        if self.eager.borrow().contains(&key) { return work(); }
        let warm_key = WarmKey {
            layer: key.layer,
            section: key.section,
            prev_finish: key.prev_finish,
            regime: self.row_regime(key.rows),
        };
        // First use of a (layer, section, prev_finish, row_regime) initializes modules
        // and workspaces eagerly; the outer step drains and observes the baseline before
        // promoting `pending_warm` into `warmed` so later row counts in the same regime
        // capture immediately without a redundant eager pass or boundary drain.
        if !self.warmed.borrow().contains(&warm_key) {
            work()?;
            self.pending_warm.borrow_mut().insert(warm_key);
            self.first_touch_pending.set(true);
            return Ok(());
        }
        let cached = self.bank.borrow_mut().cached_launch(&key).map(|graph| graph.raw);
        if let Some(raw) = cached {
            return stream.device.run(|| {
                // SAFETY: containing execution and staging owners retain every captured buffer;
                // all rank streams drain before retirement or scratch reuse by another step.
                unsafe { crate::shared::decode_graph::launch(&stream.device.library, raw, stream.raw, self.bank.borrow().launch_tally()) }
            });
        }
        let Some(mut ticket) = self.bank.borrow_mut().cache_ticket(&key, self.pins.contains(&key.rows), None) else { return work() };
        stream.device.run(|| {
            let library = stream.device.library;
            // SAFETY: sections contain only ordered launches on this stream, with persistent storage.
            if let Err(error) = unsafe { crate::shared::decode_graph::begin_capture(&library, stream.raw, &ticket) } {
                if self.bank.borrow_mut().cache_ticket_failed(ticket, &error) {
                    tracing::warn!(%error, ?key, "Step-5 capture unavailable; running eagerly");
                }
                return work();
            }
            let result = work();
            // SAFETY: always end this stream's capture, including a failed section.
            let captured = unsafe { crate::shared::decode_graph::end_capture(&library, stream.raw, &mut ticket) };
            if let Err(error) = result {
                self.bank.borrow_mut().cache_ticket_failed(ticket, captured.as_ref().err().unwrap_or(&error));
                if let Ok((raw, ..)) = captured {
                    // SAFETY: failed capture has never launched.
                    unsafe { library.cuda_graph_exec_destroy(raw)?; }
                }
                return Err(error);
            }
            let (raw, nodes, width, spans_devices, inspection_error) = match captured {
                Ok(topology) => topology,
                Err(error) => {
                    if self.bank.borrow_mut().cache_ticket_failed(ticket, &error) {
                        tracing::warn!(%error, ?key, "Step-5 instantiate unavailable; running eagerly");
                    }
                    return work();
                }
            };
            // SAFETY: exclusive executable ownership; all captured allocations belong to the
            // containing execution or its borrowed staging/cache owners, never to this pin.
            let graph = unsafe { GraphOwner::new(library, stream.device.id, raw, ())? };
            if !retain(nodes, inspection_error.is_none()) {
                self.eager.borrow_mut().insert(key);
                drop(graph);
                drop(ticket);
                return work();
            }
            self.bank.borrow_mut().cache_commit(key, graph, ticket, nodes as u64, width, spans_devices);
            // SAFETY: the committed executable retains the same persistent pointer contract.
            unsafe { crate::shared::decode_graph::launch(&library, raw, stream.raw, self.bank.borrow().launch_tally()) }
        })
    }
}

fn regime_for(thresholds: &[usize], rows: usize) -> usize {
    thresholds.partition_point(|&threshold| rows > threshold)
}

fn retain(nodes: usize, inspected: bool) -> bool { inspected && nodes >= 2 }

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
        let mut bank: GraphBank<Key, ()> = GraphBank::with_family("step5");
        bank.attach_device_for_test(-1639, policy.bytes, Site {
            name: "step5.section", cycle: Cycle::Decode, preference: Preference::Adaptive,
            bootstrap: 2 << 20, basis: Basis::Bytes, spans_devices: false,
        }).unwrap();
        for cycle in [Cycle::Decode, Cycle::Verify, Cycle::Prefill] {
            bank.cache_cycle(cycle);
            for layer in 0..92 {
                for section in [Section::Projection, Section::Attention, Section::Dense, Section::Frontend] {
                    for rows in [1, 4, 16, 64] {
                        assert!(bank.cache_ticket(&Key { layer, rows, section, prev_finish: false }, false, None).is_none());
                    }
                }
            }
            bank.cache_tick();
            assert!(!bank.cache_needs_boundary());
        }
        assert!(bank.cached_launch(&Key { layer: 0, rows: 1, section: Section::Projection, prev_finish: false }).is_none());
    }

    #[test]
    fn keys_are_geometry_only() {
        let key = Key { layer: 8, rows: 16, section: Section::Attention, prev_finish: false };
        assert_eq!(key, Key { layer: 8, rows: 16, section: Section::Attention, prev_finish: false });
        assert_ne!(key, Key { rows: 8, ..key });
        assert_ne!(key, Key { section: Section::Projection, ..key });
        assert_ne!(key, Key { prev_finish: true, ..key });
    }

    #[test]
    fn row_regime_maps_single_and_thresholded_dispatch_bands() {
        // K8 fused / BF16 / FP8: zero thresholds -> single regime across all decode rows.
        for rows in 1..=64 {
            assert_eq!(regime_for(&[], rows), 0);
        }
        // K6 unfused: [8, 16, 32, 48] -> five bands across 1..=64.
        let edges = [8, 16, 32, 48];
        for (rows, expected) in [(1, 0), (8, 0), (9, 1), (16, 1), (17, 2), (32, 2), (33, 3), (48, 3), (49, 4), (64, 4)] {
            assert_eq!(regime_for(&edges, rows), expected, "rows={rows}");
        }
    }

    #[test]
    fn regime_warming_promotes_only_after_observed_and_shares_across_rows() {
        let mut graphs = Graphs::new();
        graphs.row_thresholds = vec![8, 16, 32, 48];
        let warm_key = |rows| WarmKey {
            layer: 4, section: Section::Projection, prev_finish: true, regime: graphs.row_regime(rows),
        };
        assert!(!graphs.regime_warmed(1));
        assert!(!graphs.first_touch_pending());
        // Simulated first touch at rows=4 stays pending until observed() runs after drain.
        graphs.pending_warm.borrow_mut().insert(warm_key(4));
        graphs.first_touch_pending.set(true);
        assert!(graphs.first_touch_pending());
        assert!(!graphs.regime_warmed(1));
        assert!(!graphs.warmed.borrow().contains(&warm_key(4)));
        // After outer step drains and calls observed(), all rows in 1..=8 share the warmed regime.
        graphs.observed();
        assert!(!graphs.first_touch_pending());
        assert!(graphs.regime_warmed(1));
        assert!(graphs.warmed.borrow().contains(&warm_key(1)));
        assert!(graphs.warmed.borrow().contains(&warm_key(8)));
        // Crossing threshold 8 enters regime 1 (not yet warmed).
        assert!(!graphs.regime_warmed(9));
        assert!(!graphs.warmed.borrow().contains(&warm_key(9)));
        // Different prev_finish remains independently tracked.
        let other = WarmKey { prev_finish: false, ..warm_key(4) };
        assert!(!graphs.warmed.borrow().contains(&other));
    }
}
