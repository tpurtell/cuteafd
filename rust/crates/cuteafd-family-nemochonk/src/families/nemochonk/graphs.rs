//! Rank-local decode/verify/MTP CUDA graph cache over `shared::decode_graph`.
//!
//! Every captured section holds one rank's local GPU kernel launches over fixed
//! persistent operands (weights, decode/MTP workspaces, KV/state banks, TP2 receive
//! buffers) on that rank's lane stream. H2D table/token uploads, TP2 `PeerExchange`
//! push/signal/wait joins, Spark RDMA dispatch/land joins, prefill, and scoring
//! stay strictly outside capture.
//!
//! Keys ([`Key`]) bake only static section identity, launch row count, speculative
//! route (on GDP-containing sections only), and power-of-two page-table stride
//! (on DSA-containing sections only). Routing never depends on which requests share
//! a step, preserving bitwise `graph == eager` and `spec == decode`.
use crate::shared::{
    decode_graph::{
        self,
        census::{Launch, LaunchCoverage},
        device::{Basis, Cycle, EventCycles, Preference, Site},
        GraphBank, GraphGeometry, GraphOwner,
    },
    memory::device::Device,
};
use anyhow::{ensure, Result};
use cuteafd_loader_placement::placement::graph_reserve::Resolved;
use std::{
    cell::{Cell, RefCell},
    collections::HashSet,
    ffi::c_void,
    rc::Rc,
};

pub const SITE: &str = "nemochonk.segment";

pub(super) const SITES: &decode_graph::sites::Table = &[(
    SITE,
    decode_graph::sites::Scope::Local,
    "execution.rs + mtp.rs: rank-local decode/verify sections of plan::LocalOp launches \
     (wide residual read/write, GDP, DSA+indexer, dense/shared FFN, onboarded MXFP4 \
     Whole/Fp8MoeTp2 experts, TP2 reductions, readout_final + lm_head) and head-rank \
     MTP draft records/steps (incl. MtpExperts and device greedy argmax) captured on \
     each rank's own lane stream; prefill, scoring, H2D uploads, TP2 PeerExchange \
     push/signal/wait, and Spark RDMA dispatch/land stay outside capture",
)];

pub(super) fn spans() -> bool {
    decode_graph::sites::spans(SITES, SITE, false)
}

pub fn capture_cycle(cycle: Cycle) -> bool {
    matches!(cycle, Cycle::Decode | Cycle::Verify)
}

/// Only GDP sections distinguish target decode and verify. DSA, FFN, Head, and MTP
/// sections share one executable across those cycles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Route {
    Shared,
    Decode,
    Verify,
    Head,
    DraftRecords,
    DraftStep,
}

impl Route {
    fn segment(self, cycle: Cycle) -> &'static str {
        match self {
            Self::DraftRecords => "draft_records",
            Self::DraftStep => "draft_step",
            Self::Head => "target_head",
            _ if cycle == Cycle::Verify => "target_verify",
            _ => "target_decode",
        }
    }
}

/// Fixed section IDs for head-rank MTP segments (disjoint from trunk `StepPlan` section IDs).
pub const MTP_RECORDS_SECTION: usize = usize::MAX - 1;
pub const MTP_DRAFT_STEP_SECTION: usize = usize::MAX;

/// One captured section: everything its launches bake and nothing else.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Key {
    /// Static section index within `StepPlan` (or `MTP_*_SECTION`).
    pub section: usize,
    /// Exact launch row count.
    pub rows: usize,
    pub route: Route,
    /// Power-of-two DSA page-table stride on DSA-reading sections; `unused()` otherwise.
    pub geometry: GraphGeometry,
}

#[derive(Debug, thiserror::Error)]
#[error("NemoChonk graph section runs eagerly: {0}")]
struct Declined(&'static str);

struct RankGraphs<'a> {
    rank: usize,
    mode: &'static str,
    device: Device<'a>,
    bank: RefCell<GraphBank<Key, GraphOwner<'a, ()>>>,
    eager: RefCell<HashSet<Key>>,
    warming: Cell<bool>,
    progress: Cell<u64>,
    replayed: Cell<u64>,
    cycle: Cell<Cycle>,
    coverage: Rc<LaunchCoverage>,
}

impl<'a> RankGraphs<'a> {
    fn new(
        rank: usize,
        ranks: usize,
        device: Device<'a>,
        reserve: Resolved,
        coverage: Rc<LaunchCoverage>,
    ) -> Result<Self> {
        let mut bank = GraphBank::with_family("nemochonk");
        bank.attach_device(
            device.library,
            device.id,
            reserve.bytes,
            Site {
                name: "nemochonk.segment",
                cycle: Cycle::Other,
                preference: Preference::Adaptive,
                bootstrap: 2 << 20,
                basis: Basis::Bytes,
                spans_devices: spans(),
            },
        )?;
        decode_graph::device::set_reserve_policy(device.id, reserve)?;
        Ok(Self {
            rank,
            mode: if ranks == 2 { "tp2" } else { "tp1" },
            device,
            bank: RefCell::new(bank),
            eager: RefCell::new(HashSet::new()),
            warming: Cell::new(false),
            progress: Cell::new(0),
            replayed: Cell::new(0),
            cycle: Cell::new(Cycle::Other),
            coverage,
        })
    }

    fn note(&self, key: Key, launch: Launch, reason: &'static str) {
        if launch == Launch::Replay {
            self.replayed.set(self.replayed.get() + 1);
        }
        self.coverage.record(
            self.mode,
            key.route.segment(self.cycle.get()),
            self.rank,
            0,
            key.rows,
            launch,
            reason,
        );
    }

    fn cycle(&self, cycle: Cycle) {
        self.cycle.set(cycle);
        self.bank.borrow_mut().cache_cycle(cycle);
    }

    /// Record `segment` into a new executable, or decline. Always ends stream capture.
    ///
    /// # Safety
    /// The caller's [`JoinedGraphs::run`] contract.
    unsafe fn record<S: ?Sized>(
        &self,
        key: Key,
        stream: *mut c_void,
        state: &mut S,
        segment: &mut dyn FnMut(&mut S) -> Result<()>,
    ) -> Result<*mut c_void> {
        let Some(mut ticket) = self.bank.borrow_mut().cache_ticket(&key, false, None) else {
            return Err(Declined("ticket-declined").into());
        };
        // SAFETY: rank-local persistent operands are upheld by the caller.
        if let Err(error) = unsafe { decode_graph::begin_capture(self.device.library, stream, &ticket) }
        {
            if self.bank.borrow_mut().cache_ticket_failed(ticket, &error) {
                tracing::warn!(%error, "NemoChonk graph capture declined");
            }
            return Err(Declined("capture-declined").into());
        }
        let recorded = segment(state);
        // SAFETY: always close stream capture, including on recording failure.
        let executable = unsafe { decode_graph::end_capture(self.device.library, stream, &mut ticket) };
        if let Err(error) = recorded {
            self.bank
                .borrow_mut()
                .cache_ticket_failed(ticket, executable.as_ref().err().unwrap_or(&error));
            if let Ok((raw, ..)) = executable {
                // SAFETY: unaccepted executable was never launched.
                unsafe {
                    self.device.library.cuda_graph_exec_destroy(raw)?;
                }
            }
            return Err(error);
        }
        let (raw, nodes, width, spans_dev, inspection) = match executable {
            Ok(info) => info,
            Err(error) => {
                if error.is::<cuteafd_ffi::SmallGraphCapture>() {
                    self.eager.borrow_mut().insert(key);
                }
                if self.bank.borrow_mut().cache_ticket_failed(ticket, &error) {
                    tracing::warn!(%error, "NemoChonk graph instantiation declined");
                }
                return Err(Declined("instantiate-declined").into());
            }
        };
        // Never install a graph with <= 2 nodes or uninspected/spanning scope; fail closed on peer span.
        if spans_dev || nodes <= 2 || inspection.is_some() {
            // SAFETY: unaccepted executable was never launched.
            unsafe {
                self.device.library.cuda_graph_exec_destroy(raw)?;
            }
            drop(ticket);
            ensure!(
                !spans_dev,
                "NemoChonk rank-local capture unexpectedly spans devices"
            );
            self.eager.borrow_mut().insert(key);
            return Err(Declined("small-or-uninspected").into());
        }
        decode_graph::census::capture_device_key(
            "nemochonk",
            key.route.segment(self.cycle.get()),
            self as *const Self as usize,
            self.device.id,
            None,
            &key,
            raw,
        );
        // SAFETY: captured operands live on rank owners that drain and drop after `JoinedGraphs`.
        let graph = unsafe { GraphOwner::new(self.device.library, self.device.id, raw, ())? };
        self.bank
            .borrow_mut()
            .cache_commit(key, graph, ticket, nodes as u64, width, false);
        self.progress.set(self.progress.get() + 1);
        Ok(raw)
    }

    /// # Safety
    /// The caller's [`JoinedGraphs::run`] contract.
    unsafe fn run<S: ?Sized, C>(
        &self,
        key: Key,
        stream: *mut c_void,
        state: &mut S,
        checkpoint: impl FnOnce(&S) -> C,
        mut segment: impl FnMut(&mut S) -> Result<()>,
        rollback: impl FnOnce(&mut S, C),
    ) -> Result<()> {
        if self.warming.get() {
            if self.eager.borrow().contains(&key)
                || !self.bank.borrow().cache_attached()
                || self.bank.borrow().contains(&key)
                || self.bank.borrow().cache_hard_stopped()
            {
                return Ok(());
            }
            let saved = checkpoint(state);
            // SAFETY: startup recording only; restore host state unconditionally since no launch runs.
            let result = unsafe { self.record(key, stream, state, &mut segment) };
            rollback(state, saved);
            return match result {
                Ok(_) => Ok(()),
                Err(error) if error.is::<Declined>() => Ok(()),
                Err(error) => Err(error),
            };
        }
        let library = self.device.library;
        {
            let mut bank = self.bank.borrow_mut();
            if !capture_cycle(self.cycle.get()) || !bank.cache_attached() {
                drop(bank);
                self.note(key, Launch::Eager, "inactive");
                return segment(state);
            }
            if let Some(raw) = bank.cached_launch(&key).map(|g| g.raw) {
                let tally = bank.launch_tally();
                self.note(key, Launch::Replay, "hit");
                // SAFETY: cached executable operates on pinned rank storage.
                return unsafe { decode_graph::launch(library, raw, stream, tally) };
            }
        }
        if !self.eager.borrow().is_empty() && self.eager.borrow().contains(&key) {
            self.note(key, Launch::Eager, "eager-segment");
            return segment(state);
        }
        let saved = checkpoint(state);
        // SAFETY: capture executes no device work; rollback restores host state on failure/decline.
        let recorded = decode_graph::capture_transaction(
            state,
            saved,
            |state| unsafe { self.record(key, stream, state, &mut segment) },
            rollback,
        );
        match recorded {
            Ok(raw) => {
                self.note(key, Launch::CaptureLaunch, "first-miss");
                // SAFETY: launch the newly committed executable on `stream`.
                unsafe {
                    decode_graph::launch(library, raw, stream, self.bank.borrow().launch_tally())
                }
            }
            Err(error) => match error.downcast_ref::<Declined>() {
                Some(declined) => {
                    self.note(key, Launch::Eager, declined.0);
                    segment(state)
                }
                None => Err(error),
            },
        }
    }
}

/// One rank-local graph bank per coordinator GPU plus one joined cycle event owner.
pub struct JoinedGraphs<'a> {
    ranks: Vec<RankGraphs<'a>>,
    cycles: EventCycles<'a>,
    coverage: Rc<LaunchCoverage>,
}

impl<'a> JoinedGraphs<'a> {
    pub fn new(
        devices: &[Device<'a>],
        streams: &[*mut c_void],
        policies: Vec<Resolved>,
    ) -> Result<Self> {
        ensure!(
            (1..=2).contains(&devices.len())
                && streams.len() == devices.len()
                && policies.len() == devices.len(),
            "NemoChonk graph rank/stream/policy count mismatch"
        );
        let coverage = Rc::new(LaunchCoverage::new());
        let ranks = devices
            .iter()
            .copied()
            .zip(policies)
            .enumerate()
            .map(|(rank, (device, policy))| {
                device.run(|| RankGraphs::new(rank, devices.len(), device, policy, Rc::clone(&coverage)))
            })
            .collect::<Result<Vec<_>>>()?;
        let owners = devices
            .iter()
            .zip(streams)
            .map(|(device, &stream)| (device.id, stream))
            .collect::<Vec<_>>();
        let cycles = EventCycles::new(devices[0].library, &owners)?;
        Ok(Self {
            ranks,
            cycles,
            coverage,
        })
    }

    pub fn attached(&self) -> bool {
        self.ranks.iter().any(|r| r.bank.borrow().cache_attached())
    }

    pub fn coverage(&self) -> Rc<LaunchCoverage> {
        Rc::clone(&self.coverage)
    }

    pub fn progress(&self) -> u64 {
        self.ranks.iter().map(|r| r.progress.get()).sum()
    }

    pub fn replayed(&self) -> u64 {
        self.ranks.iter().map(|r| r.replayed.get()).sum()
    }

    pub fn warming(&self) -> bool {
        self.ranks[0].warming.get()
    }

    /// # Safety
    /// As for [`Self::begin`]. No host joins or eager launches may run during startup warming.
    pub unsafe fn begin_warm(&mut self, cycle: Cycle) -> Result<()> {
        // SAFETY: forwarded persistent-storage contract.
        unsafe {
            self.begin(cycle)?;
        }
        for rank in &self.ranks {
            rank.warming.set(true);
        }
        Ok(())
    }

    pub fn needs_boundary(&self) -> bool {
        self.ranks
            .iter()
            .any(|r| r.bank.borrow().cache_needs_boundary())
    }

    pub fn poll(&mut self) -> Result<()> {
        self.cycles.poll()
    }

    pub fn record_drain(&mut self, waited: std::time::Duration) {
        self.cycles.record_drain(waited);
    }

    /// # Safety
    /// Every bank captures only persistent rank storage on its own local lane stream.
    pub unsafe fn begin(&mut self, cycle: Cycle) -> Result<()> {
        for rank in &self.ranks {
            rank.cycle(cycle);
        }
        let ranks = &self.ranks;
        // SAFETY: forwarded persistent-storage contract.
        unsafe {
            self.cycles.begin_persistent(|visitor| {
                for rank in ranks {
                    visitor(
                        rank.device.id,
                        SITE,
                        spans(),
                        &mut *rank.bank.borrow_mut(),
                    )?;
                }
                Ok(())
            })
        }
    }

    /// Replay, capture, or eagerly execute one rank-local section on `rank`.
    ///
    /// # Safety
    /// `segment` enqueues only `rank`'s local GPU launches on `stream` over persistent
    /// operands whose addresses and scalars are functions of `key` alone.
    pub unsafe fn run<S: ?Sized, C>(
        &self,
        rank: usize,
        key: Key,
        stream: *mut c_void,
        state: &mut S,
        checkpoint: impl FnOnce(&S) -> C,
        segment: impl FnMut(&mut S) -> Result<()>,
        rollback: impl FnOnce(&mut S, C),
    ) -> Result<()> {
        let owner = self
            .ranks
            .get(rank)
            .ok_or_else(|| anyhow::anyhow!("NemoChonk graph rank {rank} outside owners"))?;
        // SAFETY: forwarded contract.
        owner
            .device
            .run(|| unsafe { owner.run(key, stream, state, checkpoint, segment, rollback) })
    }

    /// # Safety
    /// Every rank submission of this completed round (including accept/cancel) is queued.
    pub unsafe fn complete(&mut self) -> Result<()> {
        for rank in &self.ranks {
            rank.warming.set(false);
            rank.cycle(Cycle::Other);
            rank.bank.borrow_mut().cache_tick();
        }
        // SAFETY: forwarded contract.
        unsafe { self.cycles.complete() }
    }

    pub fn abandon(&mut self) {
        for rank in &self.ranks {
            rank.warming.set(false);
            rank.cycle(Cycle::Other);
        }
        self.cycles.abandon();
    }

    /// # Safety
    /// Every consumer stream has drained; terminal teardown calls this before releasing owners.
    pub unsafe fn clear_drained(&mut self) -> Result<()> {
        for rank in &self.ranks {
            rank.device.run(|| {
                rank.warming.set(false);
                rank.cycle(Cycle::Other);
                rank.bank.borrow_mut().cache_clear_drained();
                Ok(())
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_site_is_classified_rank_local_and_respects_prewarm_off() {
        decode_graph::sites::testing::assert_classified("nemochonk", SITES);
        assert!(!decode_graph::sites::testing::assert_off_transitions(
            SITES, SITE, false
        ));
        assert!(capture_cycle(Cycle::Decode) && capture_cycle(Cycle::Verify));
        assert!(
            !capture_cycle(Cycle::Other)
                && !capture_cycle(Cycle::Prefill)
                && !capture_cycle(Cycle::Wave)
        );
    }

    #[test]
    fn draft_and_target_census_labels_do_not_alias() {
        assert_eq!(Route::Shared.segment(Cycle::Verify), "target_verify");
        assert_eq!(Route::Shared.segment(Cycle::Decode), "target_decode");
        let labels: HashSet<_> = [
            Route::DraftRecords,
            Route::DraftStep,
            Route::Head,
            Route::Decode,
        ]
        .map(|route| route.segment(Cycle::Decode))
        .into_iter()
        .collect();
        assert_eq!(labels.len(), 4);
    }

    #[test]
    fn keys_separate_only_baked_launch_facts() {
        let key = Key {
            section: 3,
            rows: 16,
            route: Route::Decode,
            geometry: GraphGeometry::paged(64, 64, true),
        };
        let mut seen = HashSet::from([key]);
        for other in [
            Key { section: 4, ..key },
            Key { rows: 32, ..key },
            Key { route: Route::Verify, ..key },
            Key { geometry: GraphGeometry::paged(128, 128, true), ..key },
        ] {
            assert!(seen.insert(other), "{other:?}");
        }
        // Non-DSA sections share one graph across all context lengths.
        assert_eq!(
            GraphGeometry::paged(64, 64, false),
            GraphGeometry::paged(4096, 4096, false)
        );
    }

    #[test]
    fn sections_prewarm_replay_and_roll_back() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        let device = Device { library: &library, id: 0 };
        let stream = crate::shared::memory::device::Stream::new(device)?;
        let reserve =
            cuteafd_loader_placement::placement::graph_reserve::resolve_envelope(None, None, None, 0, 64 << 20)?;
        let mut graphs = JoinedGraphs::new(&[device], &[stream.raw], vec![reserve])?;
        let key = Key {
            section: 0,
            rows: 4,
            route: Route::Decode,
            geometry: GraphGeometry::unused(),
        };
        let mut runs = 0u32;
        fixture.configure_capture_nodes(&library, 4)?;
        // Startup warm records without launching or running eager fallback.
        unsafe {
            graphs.begin_warm(Cycle::Decode)?;
            for _ in 0..2 {
                graphs.run(
                    0,
                    key,
                    stream.raw,
                    &mut runs,
                    |n| *n,
                    |n| {
                        *n += 1;
                        Ok(())
                    },
                    |n, saved| *n = saved,
                )?;
            }
            graphs.complete()?;
        }
        stream.drain()?;
        graphs.poll()?;
        assert_eq!((runs, graphs.progress(), graphs.replayed()), (0, 1, 0));

        // Serving hit replays without running host closure.
        unsafe {
            graphs.begin(Cycle::Decode)?;
            graphs.run(
                0,
                key,
                stream.raw,
                &mut runs,
                |n| *n,
                |n| {
                    *n += 1;
                    Ok(())
                },
                |n, saved| *n = saved,
            )?;
            graphs.complete()?;
        }
        assert_eq!((runs, graphs.progress(), graphs.replayed()), (0, 1, 1));

        // Prewarm off captures lazily on first miss and remembers small-graph declines.
        let _off = decode_graph::testing::prewarm_off_on_this_thread();
        assert!(decode_graph::sites::startup(spans()).is_none());
        fixture.configure_capture_nodes(&library, 2)?;
        let small = Key { rows: 8, ..key };
        let mut count = 0u32;
        for expected in [1, 2, 3] {
            unsafe {
                graphs.begin(Cycle::Decode)?;
                graphs.run(
                    0,
                    small,
                    stream.raw,
                    &mut count,
                    |c| *c,
                    |c| {
                        *c += 1;
                        Ok(())
                    },
                    |c, saved| *c = saved,
                )?;
                graphs.complete()?;
            }
            assert_eq!(count, expected);
        }

        // Failed recording closes capture and rolls back host state.
        fixture.configure_capture_nodes(&library, 4)?;
        let failing = Key { rows: 16, ..key };
        let mut state = 7u32;
        let res = unsafe {
            graphs.begin(Cycle::Decode)?;
            let r = graphs.run(
                0,
                failing,
                stream.raw,
                &mut state,
                |s| *s,
                |s| {
                    *s += 1;
                    anyhow::bail!("recording failed")
                },
                |s, saved| *s = saved,
            );
            graphs.complete()?;
            r
        };
        assert!(res.is_err());
        assert_eq!(state, 7);

        stream.drain()?;
        unsafe { graphs.clear_drained() }
    }
}
