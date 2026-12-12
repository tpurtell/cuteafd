//! Decode-only graph segments: exact-row keys, or bucket-rung keys for the
//! bucketed sections of a rank whose zero-waste buckets resolved active
//! (`live_rows`, #649). Host metadata uploads and every Spark/TP2 exchange
//! remain outside capture; all recorded pointers belong to the backend's
//! persistent rank resources.
use crate::shared::{decode_graph::{self, device::{Basis, Cycle, Preference, Site}, GraphBank, GraphOwner},
    memory::device::Device};
use anyhow::Result;
use std::{cell::RefCell, collections::HashSet, ffi::c_void};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Section { Attention, Frontend, LocalExperts, Residual, Head }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    pub layer: usize,
    pub rows: usize,
    pub stride: usize,
    pub section: Section,
    /// `rows` is a bucket rung (a bucketed section, #649), not the exact live width:
    /// each key carries its own row policy (the head and onboarded sections stay exact).
    pub bucketed: bool,
}

pub(crate) struct Graphs<'a> {
    device: Device<'a>,
    bank: RefCell<GraphBank<Key, GraphOwner<'a, ()>>>,
    singleton: RefCell<HashSet<Key>>,
    pins: RefCell<HashSet<usize>>,
    /// The decode width and this rank's step header when buckets resolved active.
    bucketed: Option<(usize, cuteafd_ffi::DecodeStepHeaderDeviceRef)>,
    /// Startup first touch of a bucketed bank: sections run eagerly at their
    /// graph keys (rung rows, live twins), capturing nothing.
    touch: std::cell::Cell<bool>,
}

impl<'a> Graphs<'a> {
    /// `charged_buckets`: the census admission charged (`muse_graphs::buckets`);
    /// `bucketed`: the decode width and this rank's step header when the engine's
    /// resolver found buckets active.
    pub(crate) fn new(device: Device<'a>, rank: usize, ranks: usize, onboard_layers: usize, charged_buckets: bool,
        bucketed: Option<(usize, cuteafd_ffi::DecodeStepHeaderDeviceRef)>) -> Result<Self> {
        if let Some((width, header)) = bucketed {
            anyhow::ensure!((1..=super::live_rows::MAX_ROWS).contains(&width) && header.device_id() == device.id,
                "Muse bucketed graphs need a decode width within {} rows and a same-device step header",
                super::live_rows::MAX_ROWS);
        }
        let reserve = cuteafd_loader::serving_capacity::muse_graphs::policy(ranks, onboard_layers, rank, true,
            charged_buckets)?;
        let mut bank = GraphBank::new();
        bank.attach_device(device.library, device.id, reserve.bytes, Site {
            name: "muse_spark.segment", cycle: Cycle::Decode, preference: Preference::Adaptive,
            bootstrap: 2 << 20, basis: Basis::Bytes, spans_devices: super::graph_sites::spans("muse_spark.segment", false),
        })?;
        decode_graph::device::set_reserve_policy(device.id, reserve)?;
        Ok(Self { device, bank: RefCell::new(bank), singleton: RefCell::new(HashSet::new()), pins: RefCell::new(HashSet::new()),
            bucketed, touch: std::cell::Cell::new(false) })
    }

    /// Runs every section eagerly at its graph key until reset, so a bucketed
    /// bank's live twins initialize their lazy native state before capture.
    pub(crate) fn set_touch(&self, touch: bool) { self.touch.set(touch); }

    /// The bucket rung `rows` live rows replay at and the header its sections read,
    /// or `None` when buckets are off or the step is wider than the decode width.
    pub(crate) fn bucket(&self, rows: usize) -> Option<(usize, cuteafd_ffi::DecodeStepHeaderDeviceRef)> {
        let (width, header) = self.bucketed?;
        (rows > 0 && rows <= width).then(|| (super::live_rows::graph_rows(Some(width), rows), header))
    }

    /// The row key the bucketed sections of `rows` live rows use (exact when not bucketed).
    pub(crate) fn graph_rows(&self, rows: usize) -> usize {
        super::live_rows::graph_rows(self.bucketed.map(|(width, _)| width), rows)
    }

    /// The decode width when buckets are active.
    pub(crate) fn bucketed(&self) -> Option<usize> { self.bucketed.map(|(width, _)| width) }

    pub(crate) fn pin_rows(&self, rows: usize) { self.pins.borrow_mut().insert(rows); }

    pub(crate) fn cycle(&self, cycle: Cycle) { self.bank.borrow_mut().cache_cycle(cycle); }

    pub(crate) fn run(&self, key: Key, stream: *mut c_void, mut segment: impl FnMut() -> Result<()>) -> Result<()> {
        if self.touch.get() { return segment(); }
        let cached = self.bank.borrow_mut().cached_launch(&key).map(|graph| graph.raw);
        if let Some(raw) = cached {
            // SAFETY: the backend retains rank storage and drains before dropping the banks.
            return unsafe { crate::shared::decode_graph::launch(&self.device.library, raw, stream, self.bank.borrow().launch_tally()) };
        }
        if self.singleton.borrow().contains(&key) { return segment(); }
        let Some(mut ticket) = self.bank.borrow_mut().cache_ticket(&key, self.pins.borrow().contains(&key.rows), None) else { return segment() };
        // SAFETY: callers submit only device work on this stream, using persistent storage.
        if let Err(error) = unsafe { crate::shared::decode_graph::begin_capture(&self.device.library, stream, &ticket) } {
            if self.bank.borrow_mut().cache_ticket_failed(ticket, &error) {
                tracing::warn!(%error, "Muse graph capture unavailable; running eagerly");
            }
            return segment();
        }
        let captured = segment();
        // Always end capture, including a failed launch, before unwinding the ticket.
        // SAFETY: this is the stream whose capture began above.
        let executable = unsafe { crate::shared::decode_graph::end_capture(&self.device.library, stream, &mut ticket) };
        if let Err(error) = captured {
            self.bank.borrow_mut().cache_ticket_failed(ticket, executable.as_ref().err().unwrap_or(&error));
            if let Ok((raw, ..)) = executable {
                // SAFETY: this executable has never been launched.
                unsafe { self.device.library.cuda_graph_exec_destroy(raw)?; }
            }
            return Err(error);
        }
        let (raw, nodes, width, spans_devices, inspection_error) = match executable {
            Ok(info) => info,
            Err(error) => {
                if self.bank.borrow_mut().cache_ticket_failed(ticket, &error) {
                    tracing::warn!(%error, "Muse graph instantiation unavailable; running eagerly");
                }
                return segment();
            }
        };
        if nodes < 2 || inspection_error.is_some() {
            // SAFETY: capture did not execute the segment; discard and enqueue it eagerly.
            unsafe { self.device.library.cuda_graph_exec_destroy(raw)?; }
            drop(ticket);
            self.singleton.borrow_mut().insert(key);
            return segment();
        }
        decode_graph::census::capture_device_key("muse_spark", "segment", self as *const Self as usize,
            self.device.id, None, &key, raw);
        // SAFETY: pins are empty; the enclosing backend borrows every rank owner,
        // and its terminal drain precedes bank/local/drafter storage destruction.
        let graph = unsafe { GraphOwner::new(self.device.library, self.device.id, raw, ())? };
        self.bank.borrow_mut().cache_commit(key, graph, ticket, nodes as u64, width, spans_devices);
        // SAFETY: newly captured executable, with the same persistent operands.
        unsafe { crate::shared::decode_graph::launch(&self.device.library, raw, stream, self.bank.borrow().launch_tally()) }
    }

    pub(crate) fn retains_rows(&self, rows: usize) -> bool {
        retains(self.bank.borrow().keys().iter(), self.bucketed(), rows)
    }

    pub(crate) fn tick(&self) { self.bank.borrow_mut().cache_tick(); }
    pub(crate) fn visit(&self, visitor: &mut decode_graph::device::GraphVisitor<'_>) -> Result<()> {
        visitor(self.device.id, "muse_spark.segment", false, &mut *self.bank.borrow_mut())
    }
}

/// Whether a graph for `rows` live rows is among `keys`, each checked against its own
/// row policy: a bucketed key at the rung `rows` replays at, an exact key at `rows`.
fn retains<'k>(keys: impl IntoIterator<Item = &'k Key>, bucketed: Option<usize>, rows: usize) -> bool {
    let rung = super::live_rows::graph_rows(bucketed, rows);
    keys.into_iter().any(|key| key.rows == if key.bucketed { rung } else { rows })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reconciliation_uses_final_admission_and_shared_joined_publish() {
        let serve = include_str!("serve.rs");
        let provenance = serve.find("memory_reconciliation_provenance").unwrap();
        assert!(serve.find("let placement = &built.placement").unwrap() < provenance);
        assert!(provenance < serve.find("Ready::load").unwrap());
        let scheduler = include_str!("../../shared/qwen/scheduler.rs");
        assert!(scheduler.contains("static FIRST: std::sync::Once"));
        assert!(scheduler.contains("reconcile::capture(\"first_request\")"));
        assert!(!include_str!("backend.rs").contains("graph_capture_stats"));
    }

    #[test]
    fn keys_distinguish_captured_geometry_without_pointer_or_slot_phases() {
        let key = Key { layer: 3, rows: 7, stride: 65, section: Section::Attention, bucketed: false };
        let keys = HashSet::from([key, Key { rows: 8, ..key }, Key { stride: 66, ..key },
            Key { layer: 4, ..key }, Key { section: Section::Frontend, ..key }]);
        assert_eq!(keys.len(), 5);
    }

    /// The graph oracle checks each retained key against its own row policy (#649 R3).
    #[test]
    fn retained_rows_follow_each_keys_row_policy() {
        let exact = |layer, rows, section| Key { layer, rows, stride: 0, section, bucketed: false };
        // Only exact-row graphs (an onboarded one-rank layer, the head) exist for width 56.
        let only_exact = [exact(0, 56, Section::Attention), exact(62, 56, Section::Head)];
        assert!(retains(&only_exact, Some(64), 56) && !retains(&only_exact, Some(64), 57));
        // A bucketed key at rung 64 retains every width it replays for, never an exact width beyond it.
        let rung = Key { layer: 5, rows: 64, stride: 0, section: Section::Residual, bucketed: true };
        assert!((49..=64).all(|rows| retains([&rung], Some(64), rows)));
        assert!(!retains([&rung], Some(64), 48) && !retains([&rung], Some(64), 65));
        // An exact key whose width equals a rung does not stand in for the bucketed rows below it.
        let exact64 = exact(5, 64, Section::Residual);
        assert!(retains([&exact64], Some(64), 64) && !retains([&exact64], Some(64), 50));
        // Exact-row banks key every section at the live width.
        assert!(retains(&only_exact, None, 56) && !retains([&rung], None, 50));
    }
}
