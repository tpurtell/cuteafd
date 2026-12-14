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
    // Row counts that have already completed at least one full step; prevents
    // one-shot staggered tail shapes from paying graph instantiation cost.
    observed_rows: RefCell<HashSet<usize>>,
    // Row counts seen eagerly in the current step; promoted at step end (`tick()`).
    pending_rows: RefCell<HashSet<usize>>,
    // Sorted unique row edges where compiled decode kernels switch variants.
    row_thresholds: Vec<usize>,
    device: i32,
    pins: HashSet<usize>,
    warming: Cell<bool>,
    first_touch_pending: Cell<bool>,
    /// Decode width when zero-waste buckets are active (`live_rows::graph_rows`).
    bucketed: Option<usize>,
    /// This rank's owner-backed 16-byte `DecodeStepHeader` device reference, uploaded per
    /// step on the lane stream before any section replays; `None` unless bucketed.
    live_rows: Option<cuteafd_ffi::DecodeStepHeaderDeviceRef>,
}

impl<'a> Graphs<'a> {
    pub(super) fn new() -> Self {
        Self { bank: RefCell::new(GraphBank::with_family("step5")),
            eager: RefCell::new(HashSet::new()),
            warmed: RefCell::new(HashSet::new()),
            warmed_regimes: RefCell::new(HashSet::new()),
            pending_warm: RefCell::new(HashSet::new()),
            observed_rows: RefCell::new(HashSet::new()),
            pending_rows: RefCell::new(HashSet::new()),
            row_thresholds: Vec::new(),
            device: -1,
            pins: HashSet::new(), warming: Cell::new(false), first_touch_pending: Cell::new(false),
            bucketed: None, live_rows: None }
    }

    /// `bucketed` carries the decode width and this rank's live header when
    /// zero-waste buckets resolved active.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attach(&mut self, library: &'a cuteafd_ffi::NativeLibrary, device: i32,
        rank: usize, ranks: usize, layout: Option<Step5GraphLayout>, max_rows: usize,
        row_thresholds: &[usize], bucketed: Option<(usize, cuteafd_ffi::DecodeStepHeaderDeviceRef)>) -> Result<()> {
        if let Some((width, live_rows)) = bucketed {
            anyhow::ensure!(width > 0 && width <= max_rows && live_rows.device_id() == device,
                "Step-5 bucketed graphs need a decode width within {max_rows} rows and a matching-device 16-byte live header");
        }
        self.bucketed = bucketed.map(|(width, _)| width);
        self.live_rows = bucketed.map(|(_, live_rows)| live_rows);
        let policy = step5_graphs::policy(layout, ranks, rank)?;
        self.pins = step5_graphs::selected_rows(layout, max_rows)?.into_iter()
            .filter_map(|(rows, pin)| pin.then_some(self.graph_rows(rows))).collect();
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

    /// The one key function for lookup, capture, pins and warm gating: the
    /// bucket rung of `rows` when buckets are active, else `rows`.
    pub(super) fn graph_rows(&self, rows: usize) -> usize { super::live_rows::graph_rows(self.bucketed, rows) }
    fn graph_key(&self, key: Key) -> Key { Key { rows: self.graph_rows(key.rows), ..key } }
    pub(super) fn bucketed(&self) -> Option<usize> { self.bucketed }
    /// Whether `rows` replays a bucketed graph (captured with the live header).
    fn bucketing(&self, rows: usize) -> bool { self.bucketed.is_some_and(|width| rows > 0 && rows <= width) }

    pub(super) fn warming(&self, enabled: bool) { self.warming.set(enabled); }
    pub(super) fn cycle(&self, cycle: Cycle) {
        self.bank.borrow_mut().cache_cycle(if self.warming.get() { Cycle::Other } else { cycle });
    }
    pub(super) fn clear_drained(&self) { self.bank.borrow_mut().cache_clear_drained(); }
    pub(super) fn retained_rows(&self, rows: usize) -> usize {
        let rows = self.graph_rows(rows);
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
    /// True when the next step at `rows` is eligible to capture immediately
    /// (regime is warmed AND `rows` is pinned, explicitly warming, or already
    /// observed on an earlier step so one-shot tail shapes stay eager).
    pub(super) fn capture_ready(&self, rows: usize) -> bool {
        let rows = self.graph_rows(rows);
        self.regime_warmed(rows)
            && (self.pins.contains(&rows)
                || self.warming.get()
                || self.observed_rows.borrow().contains(&rows))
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
        self.promote_observed_rows();
    }
    pub(super) fn tick(&self) {
        self.promote_observed_rows();
        self.bank.borrow_mut().cache_tick();
    }
    fn promote_observed_rows(&self) {
        let mut pending_rows = self.pending_rows.borrow_mut();
        if !pending_rows.is_empty() {
            let mut observed = self.observed_rows.borrow_mut();
            observed.extend(pending_rows.drain());
        }
    }
    pub(super) fn visit(&self, visit: &mut device::GraphVisitor<'_>) -> Result<()> {
        visit(self.device, "step5.section", false, &mut *self.bank.borrow_mut())
    }

    /// Runs one section of `key.rows` live rows. `work(rows)` enqueues the
    /// section at `rows`: the live count on every eager path, the graph key
    /// when recording a capture. Lookup and capture use the same derived key
    /// ([`Self::graph_rows`]), so a bucket captured at its rung replays for
    /// every live count in it; the step header carries the live count.
    pub(super) fn run(&self, key: Key, stream: &Stream<'a>, work: impl Fn(usize) -> Result<()>) -> Result<()> {
        let live = key.rows;
        let key = self.graph_key(key);
        if self.eager.borrow().contains(&key) { return work(live); }
        let warm_key = WarmKey {
            layer: key.layer,
            section: key.section,
            prev_finish: key.prev_finish,
            regime: self.row_regime(key.rows),
        };
        // First use of a (layer, section, prev_finish, row_regime) initializes modules
        // and workspaces eagerly; the outer step drains and observes the baseline before
        // promoting `pending_warm` into `warmed`.
        if !self.warmed.borrow().contains(&warm_key) {
            work(live)?;
            self.pending_warm.borrow_mut().insert(warm_key);
            self.pending_rows.borrow_mut().insert(key.rows);
            self.first_touch_pending.set(true);
            return Ok(());
        }
        // In an already-warmed regime, require a non-pinned row shape to appear on at
        // least two steps before capturing so one-shot staggered tail batch sizes stay
        // eager without paying graph instantiation or an extra stream drain.
        if !self.pins.contains(&key.rows)
            && !self.warming.get()
            && !self.observed_rows.borrow().contains(&key.rows)
        {
            work(live)?;
            self.pending_rows.borrow_mut().insert(key.rows);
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
        let Some(mut ticket) = self.bank.borrow_mut().cache_ticket(&key, self.pins.contains(&key.rows), None) else { return work(live) };
        let bucketing = self.bucketing(live);
        stream.device.run(|| {
            let library = stream.device.library;
            // SAFETY: sections contain only ordered launches on this stream, with persistent storage.
            if let Err(error) = unsafe { crate::shared::decode_graph::begin_capture(&library, stream.raw, &ticket) } {
                if self.bank.borrow_mut().cache_ticket_failed(ticket, &error) {
                    tracing::warn!(%error, ?key, "Step-5 capture unavailable; running eagerly");
                }
                return work(live);
            }
            // A bucketed capture records every launch at the rung, bounded by the
            // lane's live header; an exact-row capture records the live count.
            let result = if bucketing {
                let _live = super::live_rows::scope(self.live_rows);
                work(key.rows)
            } else { work(live) };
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
                    return work(live);
                }
            };
            // SAFETY: exclusive executable ownership; all captured allocations belong to the
            // containing execution or its borrowed staging/cache owners, never to this pin.
            let graph = unsafe { GraphOwner::new(library, stream.device.id, raw, ())? };
            if !retain(nodes, inspection_error.is_none()) {
                self.eager.borrow_mut().insert(key);
                drop(graph);
                drop(ticket);
                return work(live);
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

    fn bucketed_graphs(header: &cuteafd_ffi::DecodeStepHeader) -> Graphs<'static> {
        let mut graphs = Graphs::new();
        graphs.bucketed = Some(64);
        graphs.live_rows = Some(
            cuteafd_ffi::DecodeStepHeaderDeviceRef::from_buffer(cuteafd_ffi::CuteafdDeviceBuffer {
                ptr: (header as *const cuteafd_ffi::DecodeStepHeader).cast_mut().cast(),
                bytes: std::mem::size_of::<cuteafd_ffi::DecodeStepHeader>(),
                device_id: 0,
                flags: 0,
            })
            .unwrap(),
        );
        graphs
    }

    #[test]
    fn bucketed_capture_and_lookup_derive_one_key() {
        use crate::shared::decode_graph::device::snapshots;
        let header = cuteafd_ffi::DecodeStepHeader::default();
        let graphs = bucketed_graphs(&header);
        let at = |rows| Key { layer: 7, rows, section: Section::Attention, prev_finish: false };
        // Live counts 2..=4 share rung 4: capture at 3, look up at 2 and 4.
        let captured = graphs.graph_key(at(3));
        assert_eq!(captured.rows, 4);
        for rows in [2, 4] { assert_eq!(graphs.graph_key(at(rows)), captured, "rows={rows}"); }
        assert!(graphs.bucketing(3) && !graphs.bucketing(65));
        assert_eq!(graphs.graph_key(at(65)).rows, 65, "wider steps keep exact keys");
        let device = -319_401;
        let mut bank: GraphBank<Key, ()> = GraphBank::with_family("step5");
        bank.attach_device_for_test(device, 64 << 20, Site { name: "step5.section", cycle: Cycle::Decode,
            preference: Preference::Capture, bootstrap: 10, basis: Basis::Bytes, spans_devices: false }).unwrap();
        bank.cache_cycle(Cycle::Decode);
        let ticket = bank.cache_ticket(&captured, false, None).expect("the rung captures");
        bank.cache_commit(captured, (), ticket, 3, 1, false);
        bank.cache_measured(10);
        bank.cache_tick();
        for rows in [1, 2, 3, 4] {
            let hit = bank.cached_launch(&graphs.graph_key(at(rows))).is_some();
            assert_eq!(hit, rows > 1, "rows={rows}: rung 1 is its own graph");
        }
        // The V4.1 TP2 gather failure: a lookup keyed by raw rows misses the rung graph.
        assert!(bank.cached_launch(&at(3)).is_none());
        bank.cache_tick();
        let snapshot = snapshots().into_iter().find(|row| row.device == device).unwrap();
        assert_eq!(snapshot.cycles[&Cycle::Decode].captures, 1, "one capture serves the whole rung");
    }

    #[test]
    fn run_derives_its_key_once_for_lookup_capture_and_gating() {
        let source = include_str!("graphs.rs");
        let start = source.find("pub(super) fn run(").unwrap();
        let body = &source[start..source[start..].find("\nfn regime_for(").unwrap() + start];
        assert_eq!(body.matches("let key = self.graph_key(key);").count(), 1);
        assert_eq!(body.matches("graph_key(").count(), 1, "no second key derivation");
        for call in ["cached_launch(&key)", "cache_ticket(&key,", "cache_commit(key,", "eager.borrow().contains(&key)"] {
            assert_eq!(body.matches(call).count(), 1, "{call}");
        }
        assert!(!body.contains(" Key {") && !body.contains("rows: live"), "run never rebuilds a key from live rows");
        // Eager paths use the live count; only a bucketed capture records the rung.
        assert_eq!(body.matches("work(key.rows)").count(), 1);
        let scoped = &body[body.find("if bucketing {").unwrap()..];
        assert!(scoped.find("live_rows::scope(self.live_rows)").unwrap() < scoped.find("work(key.rows)").unwrap());
        assert_eq!(body.matches("work(").count(), body.matches("work(live)").count() + 1);
    }

    #[test]
    fn startup_warm_widths_capture_the_rung_lookup_uses() {
        let header = cuteafd_ffi::DecodeStepHeader::default();
        let graphs = bucketed_graphs(&header);
        // Trace rows 3 and 17/20 under a cap of 20: warm at admitted widths, never at 4 or 32.
        let warm = super::super::live_rows::startup_rows(|rows| graphs.graph_rows(rows),
            &[(3, true), (17, false), (20, false)]);
        assert_eq!(warm, [(3, true), (20, false)]);
        for (width, _) in warm {
            let capture = graphs.graph_key(Key { layer: 0, rows: width, section: Section::Dense, prev_finish: false });
            assert!(capture.rows > width, "rung {} above warm width {width}", capture.rows);
            for live in (1..=capture.rows).filter(|&live| graphs.graph_rows(live) == capture.rows) {
                assert_eq!(graphs.graph_key(Key { rows: live, ..capture }), capture, "lookup at {live}");
            }
        }
        // Startup dedupes with the banks' own key, not a second rounding rule.
        let backend = include_str!("backend.rs");
        assert!(backend.contains("startup_rows(|rows| self.execution.graph_rows(rows),"));
        let execution = include_str!("execution.rs");
        assert!(execution.contains("|bank| bank.graph_rows(rows))"));
    }

    #[test]
    fn bucketed_pins_and_warm_gating_use_the_rung() {
        let header = cuteafd_ffi::DecodeStepHeader::new(1, 1, false).unwrap();
        let mut graphs = bucketed_graphs(&header);
        graphs.pins = [46].map(|rows| graphs.graph_rows(rows)).into_iter().collect();
        assert!(graphs.pins.contains(&48));
        graphs.pending_warm.borrow_mut().insert(WarmKey { layer: 0, section: Section::Dense, prev_finish: false,
            regime: graphs.row_regime(1) });
        graphs.observed();
        // 33..=48 share the pinned rung 48; 49 keys 64, which no step observed yet.
        assert!(graphs.capture_ready(33) && graphs.capture_ready(47));
        assert!(!graphs.capture_ready(49));
        graphs.pending_rows.borrow_mut().insert(graphs.graph_rows(50));
        graphs.tick();
        assert!(graphs.capture_ready(63), "a step at 50 observes rung 64 for 63");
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

    #[test]
    fn tail_shape_capture_gate_skips_one_shot_rows_and_promotes_on_second_step() {
        let mut graphs = Graphs::new();
        // Single-regime K8 fused (no row thresholds).
        let warm_key = WarmKey {
            layer: 4, section: Section::Projection, prev_finish: true, regime: graphs.row_regime(1),
        };
        // Cold first touch at rows=1 warms regime and observes rows=1 after drain.
        graphs.pending_warm.borrow_mut().insert(warm_key);
        graphs.pending_rows.borrow_mut().insert(1);
        graphs.first_touch_pending.set(true);
        assert!(!graphs.capture_ready(1));
        graphs.observed();
        assert!(graphs.regime_warmed(1));
        assert!(graphs.capture_ready(1));
        assert!(!graphs.first_touch_pending());

        // New staggered tail shape (rows=60) in warmed regime: NOT capture-ready on 1st visit,
        // and recording it in pending_rows does NOT arm first_touch_pending (zero extra drain).
        assert!(graphs.regime_warmed(60));
        assert!(!graphs.capture_ready(60));
        graphs.pending_rows.borrow_mut().insert(60);
        assert!(!graphs.first_touch_pending());

        // Step-end tick promotes rows=60 so a recurring 2nd visit captures immediately.
        graphs.tick();
        assert!(graphs.capture_ready(60));

        // Pinned shapes and explicit warming bypass the 1-shot tail gate once regime is warmed.
        graphs.pins.insert(16);
        assert!(graphs.capture_ready(16));
        assert!(!graphs.capture_ready(48));
        graphs.warming(true);
        assert!(graphs.capture_ready(48));
        graphs.warming(false);
        assert!(!graphs.capture_ready(48));
    }
}
