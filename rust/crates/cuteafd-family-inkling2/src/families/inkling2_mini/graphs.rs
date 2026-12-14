//! Monolithic 48-visit exact-row decode/verify graphs on the shared #2697 soft-cap device graph bank.
//!
//! All 48 loop visits (draft taps, attention, routing, local NVFP4/MXFP8 experts via
//! `DeviceRowCopy`, and residual/conv join) capture into one kernel-only graph per
//! `(rows, mode, taps)`, keeping metadata H2D uploads and head projection outside.
use crate::shared::{
    decode_graph::{
        self,
        device::{self, Basis, Cycle, Preference, Site},
        GraphBank, GraphOwner,
    },
    memory::device::Stream,
};
use anyhow::Result;
use cuteafd_loader::placement::graph_reserve::Resolved;
use std::collections::HashSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Mode {
    Decode,
    Verify,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Key {
    rows: usize,
    mode: Mode,
    taps: bool,
}

impl Key {
    /// Export capacity (`64` for `rows <= 64`, `128` for `rows > 64`) is a pure
    /// deterministic function of `self.rows` across both `Decode` and `Verify`,
    /// so no `(rows, mode, taps)` graph key can alias two different kernel capacities.
    #[cfg(test)]
    fn export_capacity(self) -> usize {
        super::layers::select_decode_capacity(self.rows)
    }
}

pub(super) struct DecodeGraphs<'a> {
    bank: GraphBank<Key, GraphOwner<'a, ()>>,
    first_touched: HashSet<Key>,
    first_touch_pending: bool,
    unsupported: HashSet<Key>,
    captures: usize,
    last_launched_exec: Option<usize>,
    device: i32,
    /// The decode capacity when steps key on zero-waste buckets (#650); `None` keys exact rows.
    buckets: Option<usize>,
}

impl<'a> DecodeGraphs<'a> {
    pub(super) fn new(stream: &Stream<'a>, policy: Resolved) -> Result<Option<Self>> {
        if policy.bytes == 0 {
            return Ok(None);
        }
        let mut bank = GraphBank::with_family("inkling2_mini");
        let device = stream.device.id;
        bank.attach_device(
            stream.device.library,
            device,
            policy.bytes,
            Site {
                name: "inkling2_mini.step",
                cycle: Cycle::Decode,
                preference: Preference::Adaptive,
                bootstrap: 2 << 20,
                basis: Basis::Bytes,
                spans_devices: super::graph_sites::spans("inkling2_mini.step", false),
            },
        )?;
        device::set_reserve_policy(device, policy)?;
        Ok(Some(Self {
            bank,
            first_touched: HashSet::new(),
            first_touch_pending: false,
            unsupported: HashSet::new(),
            captures: 0,
            last_launched_exec: None,
            device,
            buckets: None,
        }))
    }

    #[cfg(test)]
    pub(super) fn new_for_test(stream: &Stream<'a>, synthetic_cache_device: i32, policy: Resolved) -> Result<Self> {
        let mut bank = GraphBank::with_family("inkling2_mini");
        bank.attach_device_for_test(
            synthetic_cache_device,
            policy.bytes,
            Site {
                name: "inkling2_mini.step",
                cycle: Cycle::Decode,
                preference: Preference::Adaptive,
                bootstrap: 2 << 20,
                basis: Basis::Bytes,
                spans_devices: super::graph_sites::spans("inkling2_mini.step", false),
            },
        )?;
        Ok(Self {
            bank,
            first_touched: HashSet::new(),
            first_touch_pending: false,
            unsupported: HashSet::new(),
            captures: 0,
            last_launched_exec: None,
            device: stream.device.id,
            buckets: None,
        })
    }

    /// Key every later step on the zero-waste ladder up to `decode_rows`; called once, before
    /// the first capture or step, after the twins are bound.
    pub(super) fn bucket_on(&mut self, decode_rows: usize) -> Result<()> {
        anyhow::ensure!(self.bank.count(|_| true) == 0 && self.first_touched.is_empty() && self.captures == 0,
            "Inkling 2 Mini graph buckets must be chosen before the first step");
        anyhow::ensure!((1..=64).contains(&decode_rows), "Inkling 2 Mini buckets cover DECODE_ROWS <= 64");
        self.buckets = Some(decode_rows);
        Ok(())
    }

    /// The bucket a step of `live` rows records and replays at, when steps are bucketed.
    pub(super) fn bucket(&self, live: usize) -> Option<usize> {
        self.buckets.map(|decode_rows| decode_graph::zero_waste_row_bucket(live, decode_rows))
    }

    /// Whether steps key on zero-waste buckets.
    pub(super) fn bucketed(&self) -> bool {
        self.buckets.is_some()
    }

    pub(super) fn capture_count(&self) -> usize {
        self.captures
    }
    pub(super) fn last_launched_exec(&self) -> Option<usize> {
        self.last_launched_exec
    }

    pub(super) fn cycle(&mut self, cycle: Cycle) {
        self.bank.cache_cycle(cycle);
    }
    pub(super) fn first_touch_pending(&self) -> bool { self.first_touch_pending }
    #[cfg(test)]
    pub(super) fn needs_boundary(&self) -> bool {
        self.first_touch_pending || self.bank.cache_needs_boundary()
    }
    pub(super) fn observed(&mut self) {
        self.first_touch_pending = false;
    }
    pub(super) fn tick(&mut self) {
        self.bank.cache_tick();
    }
    pub(super) fn visit(&mut self, visit: &mut device::GraphVisitor<'_>) -> Result<()> {
        visit(self.device, "inkling2_mini.step", false, &mut self.bank)
    }
    pub(super) fn clear_drained(&mut self) {
        self.bank.cache_clear_drained();
    }

    pub(super) fn prewarm_capture(
        &mut self,
        key: Key,
        stream: &Stream<'a>,
        mut work: impl FnMut() -> Result<()>,
    ) -> Result<bool> {
        if self.unsupported.contains(&key) {
            return Ok(false);
        }
        self.first_touched.insert(key);
        if self.bank.cached_launch(&key).is_some() {
            return Ok(false);
        }
        let library = stream.device.library;
        let Some(mut ticket) = self.bank.cache_ticket(&key, false, None) else {
            return Ok(false);
        };
        stream.device.run(|| {
            // SAFETY: rank-local stream operations on persistent admitted owners.
            if let Err(error) = unsafe { decode_graph::begin_capture(library, stream.raw, &ticket) } {
                if self.bank.cache_ticket_failed(ticket, &error) {
                    tracing::warn!(%error, ?key, "Inkling 2 Mini prewarm capture unavailable");
                }
                return Ok(false);
            }
            let result = work();
            // SAFETY: always close capture we opened.
            let source = unsafe { library.cuda_graph_capture_source(stream.raw) };
            if let Err(error) = result {
                self.bank.cache_ticket_failed(ticket, source.as_ref().err().unwrap_or(&error));
                return Err(error);
            }
            let captured = source.and_then(|source| {
                if source.spans_devices || source.inspection_error.is_some() {
                    self.unsupported.insert(key);
                    anyhow::bail!("Inkling 2 Mini graph must have inspected rank-local topology");
                }
                ticket.complete_source(library, source, stream.raw)
            });
            let (raw, nodes, width, spans, _) = match captured {
                Ok(topology) => topology,
                Err(error) => {
                    let warn = self.bank.cache_ticket_failed(ticket, &error);
                    if warn && !cuteafd_ffi::is_small_graph(&error) {
                        tracing::warn!(%error, ?key, "Inkling 2 Mini prewarm graph unavailable");
                    }
                    return Ok(false);
                }
            };
            // SAFETY: execution owns all captured persistent storage and drains before drop.
            let graph = unsafe { GraphOwner::new(library, self.device, raw, ())? };
            self.bank.census_capture_key("step", 0, None, &key, raw);
            self.bank.cache_commit(key, graph, ticket, nodes as u64, width, spans);
            self.captures += 1;
            Ok(true)
        })
    }

    fn run(
        &mut self,
        key: Key,
        slots: usize,
        stream: &Stream<'a>,
        mut work: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        let verify_rows = if key.mode == Mode::Verify { key.rows } else { 0 };
        if self.unsupported.contains(&key) {
            return work();
        }
        if self.first_touched.insert(key) {
            if decode_graph::census::enabled() {
                tracing::info!(
                    target: "cuteafd::graph_capture",
                    site = "inkling2_mini.step",
                    outcome = "first_touch",
                    rows = key.rows,
                    verify_rows,
                    slots,
                    ?key,
                    "graph census miss"
                );
            }
            self.first_touch_pending = true;
            return work();
        }
        self.last_launched_exec = None;
        let library = stream.device.library;
        if let Some(raw) = self.bank.cached_launch(&key).map(|owner| owner.raw) {
            self.last_launched_exec = Some(raw as usize);
            // SAFETY: retained TP1 stream, geometry, and persistent owners outlive replay.
            return stream
                .device
                .run(|| unsafe { decode_graph::launch(library, raw, stream.raw, self.bank.launch_tally()) });
        }
        let Some(mut ticket) = self.bank.cache_ticket(&key, false, None) else {
            if decode_graph::census::enabled() {
                tracing::info!(
                    target: "cuteafd::graph_capture",
                    site = "inkling2_mini.step",
                    outcome = "eager_miss",
                    rows = key.rows,
                    verify_rows,
                    slots,
                    ?key,
                    "graph census miss"
                );
            }
            return work();
        };
        if decode_graph::census::enabled() {
            tracing::info!(
                target: "cuteafd::graph_capture",
                site = "inkling2_mini.step",
                outcome = "capture_miss",
                rows = key.rows,
                verify_rows,
                slots,
                ?key,
                "graph census miss"
            );
        }
        stream.device.run(|| {
            // SAFETY: rank-local stream operations on persistent admitted owners.
            if let Err(error) = unsafe { decode_graph::begin_capture(library, stream.raw, &ticket) } {
                if self.bank.cache_ticket_failed(ticket, &error) {
                    tracing::warn!(%error, ?key, "Inkling 2 Mini graph capture unavailable; running eagerly");
                }
                return work();
            }
            let result = work();
            // SAFETY: always close capture we opened.
            let source = unsafe { library.cuda_graph_capture_source(stream.raw) };
            if let Err(error) = result {
                self.bank.cache_ticket_failed(ticket, source.as_ref().err().unwrap_or(&error));
                return Err(error);
            }
            let captured = source.and_then(|source| {
                if source.spans_devices || source.inspection_error.is_some() {
                    self.unsupported.insert(key);
                    anyhow::bail!("Inkling 2 Mini graph must have inspected rank-local topology");
                }
                ticket.complete_source(library, source, stream.raw)
            });
            let (raw, nodes, width, spans, _) = match captured {
                Ok(topology) => topology,
                Err(error) => {
                    let warn = self.bank.cache_ticket_failed(ticket, &error);
                    if warn && !cuteafd_ffi::is_small_graph(&error) {
                        tracing::warn!(%error, ?key, "Inkling 2 Mini graph unavailable; running eagerly");
                    }
                    return work();
                }
            };
            // SAFETY: execution owns all captured persistent storage and drains before drop.
            let graph = unsafe { GraphOwner::new(library, self.device, raw, ())? };
            self.bank.census_capture_key("step", 0, None, &key, raw);
            self.bank.cache_commit(key, graph, ticket, nodes as u64, width, spans);
            self.captures += 1;
            self.last_launched_exec = Some(raw as usize);
            // SAFETY: bank owns executable through this ordered launch.
            unsafe { decode_graph::launch(library, raw, stream.raw, self.bank.launch_tally()) }
        })
    }
}

pub(super) fn step<'a>(
    graphs: Option<&mut DecodeGraphs<'a>>,
    stream: &Stream<'a>,
    rows: usize,
    slots: usize,
    mode: Mode,
    taps: bool,
    mut work: impl FnMut() -> Result<()>,
) -> Result<()> {
    let Some(graphs) = graphs else {
        return work();
    };
    graphs.run(Key { rows, mode, taps }, slots, stream, work)
}

/// Shipping startup pre-capture key list (`(rows, mode)`), covering the full
/// producible key space (`Decode 1..=min(max_sequences, decode_rows)` +
/// `Verify 1..=decode_rows` when `has_draft` is true), matching
/// `inkling2_mini_graphs::KeySpace`.
pub(super) fn shipping_prewarm_keys(max_sequences: usize, decode_rows: usize, has_draft: bool) -> Vec<(usize, Mode)> {
    let space = cuteafd_loader::serving_capacity::inkling2_mini_graphs::KeySpace::for_config(
        max_sequences as u64,
        decode_rows,
        has_draft,
    );
    let mut keys = Vec::with_capacity(space.total_keys());
    for rows in 1..=space.decode_keys {
        keys.push((rows, Mode::Decode));
    }
    for rows in 1..=space.verify_keys {
        keys.push((rows, Mode::Verify));
    }
    keys
}

/// The prewarm keys a bucketed bank captures: each exact key's bucket, deduplicated in
/// order (a bucket key is captured once, at `live = bucket`).
pub(super) fn bucket_prewarm_keys(keys: &[(usize, Mode)], decode_rows: usize) -> Vec<(usize, Mode)> {
    let mut seen = HashSet::new();
    keys.iter().map(|&(rows, mode)| (decode_graph::zero_waste_row_bucket(rows, decode_rows), mode))
        .filter(|key| seen.insert(*key)).collect()
}

pub(super) fn prewarm_step<'a>(
    graphs: &mut DecodeGraphs<'a>,
    stream: &Stream<'a>,
    rows: usize,
    mode: Mode,
    taps: bool,
    work: impl FnMut() -> Result<()>,
) -> Result<bool> {
    graphs.prewarm_capture(Key { rows, mode, taps }, stream, work)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mini_monolithic_graph_key_distinguishes_rows_verify_and_taps() {
        let base = Key {
            rows: 4,
            mode: Mode::Decode,
            taps: false,
        };
        assert_eq!(
            HashSet::from([
                base,
                Key { rows: 8, ..base },
                Key { mode: Mode::Verify, ..base },
                Key { taps: true, ..base },
                Key {
                    mode: Mode::Verify,
                    taps: true,
                    ..base
                },
            ])
            .len(),
            5
        );
    }

    /// #650: a bucketed bank pre-captures one key per ladder rung and mode, covering every
    /// exact key's bucket.
    #[test]
    fn bucketed_prewarm_captures_each_rung_once() {
        let keys = shipping_prewarm_keys(64, 64, true);
        let buckets = bucket_prewarm_keys(&keys, 64);
        let rungs = decode_graph::zero_waste_row_buckets(64);
        assert_eq!(buckets.len(), 2 * rungs.len());
        for &(rows, mode) in &keys {
            assert!(buckets.contains(&(decode_graph::zero_waste_row_bucket(rows, 64), mode)));
        }
        assert!(buckets.iter().all(|(rows, _)| rungs.contains(rows)));
        let few = bucket_prewarm_keys(&shipping_prewarm_keys(5, 40, false), 40);
        assert_eq!(few, [(1, Mode::Decode), (4, Mode::Decode), (8, Mode::Decode)]);
        assert_eq!(bucket_prewarm_keys(&shipping_prewarm_keys(64, 40, false), 40).last(), Some(&(40, Mode::Decode)));
    }

    #[test]
    fn shipping_prewarm_covers_all_dspark_verify_rows_and_decode_bands() {
        use cuteafd_loader::serving_capacity::inkling2_mini_graphs::KeySpace;
        for decode_rows in [64usize, 128] {
            for max_seq in [1, 16, 32, 48, 64] {
                for has_draft in [false, true] {
                    let keys = shipping_prewarm_keys(max_seq, decode_rows, has_draft);
                    let space = KeySpace::for_config(max_seq as u64, decode_rows, has_draft);
                    assert_eq!(keys.len(), space.total_keys());
                    for rows in 1..=max_seq {
                        assert!(keys.contains(&(rows, Mode::Decode)));
                    }
                    if has_draft {
                        for rows in 1..=decode_rows {
                            assert!(keys.contains(&(rows, Mode::Verify)));
                        }
                    } else {
                        assert!(keys.iter().all(|&(_, mode)| mode == Mode::Decode));
                    }
                }
            }
        }
        // Explicit 192-key C64/128-row draft space and 64+0-key drafts-off space.
        assert_eq!(shipping_prewarm_keys(64, 128, true).len(), 192);
        let off128 = shipping_prewarm_keys(64, 128, false);
        assert_eq!(off128.len(), 64);
        assert!(off128.iter().all(|&(_, mode)| mode == Mode::Decode));

        // Graph key capacity is a deterministic function of rows across both modes:
        // <= 64 selects m64 and > 64 selects m128 (never aliases).
        for mode in [Mode::Decode, Mode::Verify] {
            for taps in [false, true] {
                assert_eq!(Key { rows: 1, mode, taps }.export_capacity(), 64);
                assert_eq!(Key { rows: 8, mode, taps }.export_capacity(), 64);
                assert_eq!(Key { rows: 64, mode, taps }.export_capacity(), 64);
                assert_eq!(Key { rows: 65, mode, taps }.export_capacity(), 128);
                assert_eq!(Key { rows: 80, mode, taps }.export_capacity(), 128);
                assert_eq!(Key { rows: 128, mode, taps }.export_capacity(), 128);
            }
        }
    }
}
