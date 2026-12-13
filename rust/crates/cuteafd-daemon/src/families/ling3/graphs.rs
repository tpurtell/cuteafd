//! Rank-local decode/verify graph sections over the shared graph cache
//! (`shared::decode_graph`), Ergo's joined-rank shape.
//!
//! A section is the run of rank-local launches between two host joins of the
//! step plan (`plan::Op`): a Spark send or landing, the RTX expert owner, a
//! TP2 peer push, wait or residual hop. None of those is ever captured, so a
//! section holds one rank's persistent operands and its own stream only.
//!
//! Keys ([`Key`]) carry what a capture bakes and nothing else: the plan
//! position of the section's first launch, the launch rows, whether the step
//! is a speculative verify (the KDA core's scalar) and, for a section that
//! reads the MLA page table, its power-of-two stride. Rows are the exact live
//! count, or the zero-waste rung once `live_rows::resolve` turns bucketing on;
//! either way the key is a function of the step's rows and per-row context
//! only, never of which requests share the step.
//!
//! Capture is one [`decode_graph::capture_transaction`]: recording runs the
//! section's host code without executing device work, so a declined or failed
//! capture restores the section's host checkpoint before the eager retry.
//! Startup records without launching or applying an eager fallback.
use crate::shared::{
    decode_graph::{
        self, census::{Launch, LaunchCoverage}, device::{Basis, Cycle, EventCycles, Preference, Site},
        GraphBank, GraphGeometry, GraphOwner,
    },
    memory::device::Device,
};
use anyhow::{ensure, Result};
use cuteafd_loader::placement::graph_reserve::Resolved;
use std::{cell::{Cell, RefCell}, collections::HashSet, ffi::c_void, rc::Rc};

pub(crate) const SITE: &str = "ling3.segment";

pub(super) const SITES: &decode_graph::sites::Table = &[(
    SITE,
    decode_graph::sites::Scope::Local,
    "execution.rs: rank-local decode/verify sections of plan::Local launches (norms, KDA, MLA, \
     residuals, dense and shared FFN, router, TP2 reduce and adopt copies) captured on each rank's \
     own stream, including the exact-row head; prefill, scoring, token and table H2D uploads, TP2 PeerExchange \
     push/wait, HopLink send/land, Spark waves send/land/reduce and the RTX expert owner stay \
     outside capture",
)];

pub(super) fn spans() -> bool { decode_graph::sites::spans(SITES, SITE, false) }

pub(crate) fn capture_cycle(cycle: Cycle) -> bool { matches!(cycle, Cycle::Decode | Cycle::Verify) }

/// Only KDA sections distinguish target decode and verify. The other target
/// sections (including the head) share one executable across those cycles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Route { Shared, Decode, Verify, Head, DraftRecords, DraftBlock, DraftTail }

impl Route {
    fn segment(self, cycle: Cycle) -> &'static str {
        match self {
            Self::DraftRecords => "draft_records",
            Self::DraftBlock => "draft_block",
            Self::DraftTail => "draft_tail",
            Self::Head => "target_head",
            _ if cycle == Cycle::Verify => "target_verify",
            _ => "target_decode",
        }
    }
}

/// One captured section: everything its launches bake.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    /// Layer and plan position of the section's first launch.
    pub layer: usize,
    pub op: usize,
    /// Launch rows: the exact live count, or the zero-waste rung.
    pub rows: usize,
    pub route: Route,
    /// The MLA page-table stride, on sections that read it.
    pub geometry: GraphGeometry,
}

/// A capture the cache or the driver declined: the section runs eagerly.
#[derive(Debug, thiserror::Error)]
#[error("Ling graph section runs eagerly: {0}")]
struct Declined(&'static str);

struct RankGraphs<'a> {
    rank: usize,
    mode: &'static str,
    device: Device<'a>,
    bank: RefCell<GraphBank<Key, GraphOwner<'a, ()>>>,
    /// Exact geometries whose capture proved too small to install.
    eager: RefCell<HashSet<Key>>,
    warming: Cell<bool>,
    progress: Cell<u64>,
    replayed: Cell<u64>,
    cycle: Cell<Cycle>,
    coverage: Rc<LaunchCoverage>,
}

impl<'a> RankGraphs<'a> {
    fn new(rank: usize, ranks: usize, device: Device<'a>, reserve: Resolved, coverage: Rc<LaunchCoverage>)
        -> Result<Self> {
        let mut bank = GraphBank::with_family("ling3");
        bank.attach_device(device.library, device.id, reserve.bytes, Site { name: "ling3.segment",
            cycle: Cycle::Other, preference: Preference::Adaptive, bootstrap: 2 << 20, basis: Basis::Bytes,
            spans_devices: spans() })?;
        decode_graph::device::set_reserve_policy(device.id, reserve)?;
        Ok(Self { rank, mode: if ranks == 2 { "tp2" } else { "tp1" }, device, bank: RefCell::new(bank),
            eager: RefCell::new(HashSet::new()), warming: Cell::new(false), progress: Cell::new(0),
            replayed: Cell::new(0), cycle: Cell::new(Cycle::Other), coverage })
    }

    fn note(&self, key: Key, launch: Launch, reason: &'static str) {
        if launch == Launch::Replay { self.replayed.set(self.replayed.get() + 1); }
        self.coverage.record(self.mode, key.route.segment(self.cycle.get()), self.rank, 0, key.rows, launch, reason);
    }

    fn cycle(&self, cycle: Cycle) {
        self.cycle.set(cycle);
        self.bank.borrow_mut().cache_cycle(cycle);
    }

    /// Record `segment` into a new executable, or decline. Always ends the stream's capture.
    ///
    /// # Safety
    /// The caller's [`JoinedGraphs::run`] contract.
    unsafe fn record<S: ?Sized>(&self, key: Key, stream: *mut c_void, state: &mut S,
        segment: &mut dyn FnMut(&mut S) -> Result<()>) -> Result<*mut c_void> {
        let Some(mut ticket) = self.bank.borrow_mut().cache_ticket(&key, false, None) else {
            return Err(Declined("ticket-declined").into());
        };
        // SAFETY: exact rank-local persistent operands are the caller's contract.
        if let Err(error) = unsafe { decode_graph::begin_capture(self.device.library, stream, &ticket) } {
            if self.bank.borrow_mut().cache_ticket_failed(ticket, &error) {
                tracing::warn!(%error, "Ling graph capture declined");
            }
            return Err(Declined("capture-declined").into());
        }
        let recorded = segment(state);
        // SAFETY: always end the stream's capture, including a failed recording.
        let executable = unsafe { decode_graph::end_capture(self.device.library, stream, &mut ticket) };
        if let Err(error) = recorded {
            self.bank.borrow_mut().cache_ticket_failed(ticket, executable.as_ref().err().unwrap_or(&error));
            if let Ok((raw, ..)) = executable {
                // SAFETY: the unaccepted executable was never launched.
                unsafe { self.device.library.cuda_graph_exec_destroy(raw)?; }
            }
            return Err(error);
        }
        let (raw, nodes, width, spans, inspection) = match executable {
            Ok(info) => info,
            Err(error) => {
                if error.is::<cuteafd_ffi::SmallGraphCapture>() {
                    self.eager.borrow_mut().insert(key);
                }
                if self.bank.borrow_mut().cache_ticket_failed(ticket, &error) {
                    tracing::warn!(%error, "Ling graph instantiation declined");
                }
                return Err(Declined("instantiate-declined").into());
            }
        };
        // Never install a graph with fewer than three nodes or one whose physical scope is unknown. A second
        // device means the plan broke the rank-local contract: fail closed.
        if spans || nodes <= 2 || inspection.is_some() {
            // SAFETY: the unaccepted executable was never launched.
            unsafe { self.device.library.cuda_graph_exec_destroy(raw)?; }
            drop(ticket);
            ensure!(!spans, "Ling rank-local capture includes a peer dependency");
            self.eager.borrow_mut().insert(key);
            return Err(Declined("small-or-uninspected").into());
        }
        decode_graph::census::capture_device_key("ling3", key.route.segment(self.cycle.get()), self as *const Self as usize, self.device.id,
            None, &key, raw);
        // SAFETY: storage pinned by the containing rank owners; drained teardown required.
        let graph = unsafe { GraphOwner::new(self.device.library, self.device.id, raw, ())? };
        self.bank.borrow_mut().cache_commit(key, graph, ticket, nodes as u64, width, false);
        self.progress.set(self.progress.get() + 1);
        Ok(raw)
    }

    /// # Safety
    /// The caller's [`JoinedGraphs::run`] contract.
    unsafe fn run<S: ?Sized, C>(&self, key: Key, stream: *mut c_void, state: &mut S, checkpoint: impl FnOnce(&S) -> C,
        mut segment: impl FnMut(&mut S) -> Result<()>, rollback: impl FnOnce(&mut S, C)) -> Result<()> {
        if self.warming.get() {
            // Recording never executes the launches. In particular, a declined
            // capture must not run eagerly over unpopulated decode tables.
            if self.eager.borrow().contains(&key) || !self.bank.borrow().cache_attached()
                || self.bank.borrow().contains(&key) || self.bank.borrow().cache_hard_stopped() {
                return Ok(());
            }
            let saved = checkpoint(state);
            // SAFETY: same persistent operands as serving. Restore even on success
            // since no launch took place.
            let result = unsafe { self.record(key, stream, state, &mut segment) };
            rollback(state, saved);
            return match result {
                Ok(_) => Ok(()),
                Err(error) if error.is::<Declined>() => Ok(()),
                Err(error) => Err(error),
            };
        }
        if !capture_cycle(self.cycle.get()) || !self.bank.borrow().cache_attached() {
            self.note(key, Launch::Eager, "inactive");
            return segment(state);
        }
        if self.eager.borrow().contains(&key) {
            self.note(key, Launch::Eager, "eager-segment");
            return segment(state);
        }
        let library = self.device.library;
        let cached = self.bank.borrow_mut().cached_launch(&key).map(|graph| graph.raw);
        if let Some(raw) = cached {
            self.note(key, Launch::Replay, "hit");
            // SAFETY: the executable's operands are the caller's pinned rank storage.
            return unsafe { decode_graph::launch(library, raw, stream, self.bank.borrow().launch_tally()) };
        }
        let saved = checkpoint(state);
        // SAFETY: forwarded contract; recording executes no device work.
        let recorded = decode_graph::capture_transaction(state, saved,
            |state| unsafe { self.record(key, stream, state, &mut segment) }, rollback);
        match recorded {
            Ok(raw) => {
                self.note(key, Launch::CaptureLaunch, "first-miss");
                // SAFETY: the committed executable replays the section just recorded.
                unsafe { decode_graph::launch(library, raw, stream, self.bank.borrow().launch_tally()) }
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

/// One bank per coordinator rank and one joined cycle event owner.
pub(crate) struct JoinedGraphs<'a> {
    ranks: Vec<RankGraphs<'a>>,
    cycles: EventCycles<'a>,
    /// The zero-waste rungs (`live_rows::ladder`); empty: exact-row keys.
    ladder: Vec<usize>,
    coverage: Rc<LaunchCoverage>,
}

impl<'a> JoinedGraphs<'a> {
    /// `policies`: the graph reserve admission resolved for each rank, unchanged.
    pub(crate) fn new(devices: &[Device<'a>], streams: &[*mut c_void], policies: Vec<Resolved>) -> Result<Self> {
        ensure!((1..=2).contains(&devices.len()) && streams.len() == devices.len() && policies.len() == devices.len(),
            "Ling graph rank/stream admission differs");
        let coverage = Rc::new(LaunchCoverage::new());
        let ranks = devices.iter().copied().zip(policies).enumerate()
            .map(|(rank, (device, policy))| device.run(|| RankGraphs::new(rank, devices.len(), device, policy,
                Rc::clone(&coverage))))
            .collect::<Result<Vec<_>>>()?;
        let owners = devices.iter().zip(streams).map(|(device, &stream)| (device.id, stream)).collect::<Vec<_>>();
        let cycles = EventCycles::new(devices[0].library, &owners)?;
        Ok(Self { ranks, cycles, ladder: Vec::new(), coverage })
    }

    /// Startup only, before any section ran: key rows by the zero-waste `rungs`.
    pub(crate) fn use_live_ladder(&mut self, rungs: Vec<usize>) -> Result<()> {
        ensure!(self.ladder.is_empty() && self.progress() == 0, "Ling graph buckets must resolve before any section runs");
        ensure!(!rungs.is_empty() && rungs.windows(2).all(|pair| pair[0] < pair[1]),
            "Ling live ladder must be strictly increasing");
        self.ladder = rungs;
        Ok(())
    }

    /// Whether sections launch `*_live` twins at a rung.
    pub(crate) fn live(&self) -> bool { !self.ladder.is_empty() }

    /// Whether any rank's bank captures (a rank with a zero reserve runs its sections eagerly).
    pub(crate) fn attached(&self) -> bool {
        self.ranks.iter().any(|rank| rank.bank.borrow().cache_attached())
    }

    /// The launch rows of a `rows`-row step: its rung when bucketing is live, else `rows`.
    pub(crate) fn bucket_rows(&self, rows: usize) -> usize {
        if self.attached() { bucket_rows(rows, &self.ladder) } else { rows }
    }

    pub(crate) fn coverage(&self) -> Rc<LaunchCoverage> { Rc::clone(&self.coverage) }

    /// Committed captures across ranks so far.
    pub(crate) fn progress(&self) -> u64 { self.ranks.iter().map(|rank| rank.progress.get()).sum() }

    /// Sections replayed from an earlier capture across ranks so far.
    pub(crate) fn replayed(&self) -> u64 { self.ranks.iter().map(|rank| rank.replayed.get()).sum() }

    pub(crate) fn warming(&self) -> bool { self.ranks[0].warming.get() }

    /// # Safety
    /// As for begin. No joins or eager work may be submitted during startup.
    pub(crate) unsafe fn begin_warm(&mut self, cycle: Cycle) -> Result<()> {
        // SAFETY: forwarded persistent-storage contract.
        unsafe { self.begin(cycle)?; }
        for rank in &self.ranks { rank.warming.set(true); }
        Ok(())
    }

    pub(crate) fn needs_boundary(&self) -> bool {
        self.ranks.iter().any(|rank| rank.bank.borrow().cache_needs_boundary())
    }

    pub(crate) fn poll(&mut self) -> Result<()> { self.cycles.poll() }

    pub(crate) fn record_drain(&mut self, waited: std::time::Duration) { self.cycles.record_drain(waited); }

    /// # Safety
    /// Every bank captures only persistent rank storage and its local stream.
    pub(crate) unsafe fn begin(&mut self, cycle: Cycle) -> Result<()> {
        for rank in &self.ranks { rank.cycle(cycle); }
        let ranks = &self.ranks;
        // SAFETY: forwarded persistent-storage contract.
        unsafe {
            self.cycles.begin_persistent(|visitor| {
                for rank in ranks {
                    visitor(rank.device.id, "ling3.segment", spans(), &mut *rank.bank.borrow_mut())?;
                }
                Ok(())
            })
        }
    }

    /// Run one section on `rank`: replay it, capture it, or run it eagerly. `checkpoint` and
    /// `rollback` save and restore the section's host state around a recording that fails.
    ///
    /// # Safety
    /// `segment` queues only `rank`'s own launches on `stream` over persistent operands whose
    /// pointers and scalars are functions of `key`: no peer wait or copy, no host upload.
    pub(crate) unsafe fn run<S: ?Sized, C>(&self, rank: usize, key: Key, stream: *mut c_void, state: &mut S,
        checkpoint: impl FnOnce(&S) -> C, segment: impl FnMut(&mut S) -> Result<()>,
        rollback: impl FnOnce(&mut S, C)) -> Result<()> {
        let owner = self.ranks.get(rank).ok_or_else(|| anyhow::anyhow!("Ling graph rank outside owners"))?;
        // SAFETY: forwarded contract.
        owner.device.run(|| unsafe { owner.run(key, stream, state, checkpoint, segment, rollback) })
    }

    /// # Safety
    /// Every rank submission of this completed round (accept or cancel and the exchange
    /// consumers included) is queued. Events are recorded once.
    pub(crate) unsafe fn complete(&mut self) -> Result<()> {
        for rank in &self.ranks {
            rank.warming.set(false);
            rank.cycle(Cycle::Other);
            rank.bank.borrow_mut().cache_tick();
        }
        // SAFETY: forwarded contract.
        unsafe { self.cycles.complete() }
    }

    pub(crate) fn abandon(&mut self) {
        for rank in &self.ranks { rank.warming.set(false); rank.cycle(Cycle::Other); }
        self.cycles.abandon();
    }

    /// # Safety
    /// Every consumer stream has drained; terminal teardown calls this before any persistent
    /// operand owner is released.
    pub(crate) unsafe fn clear_drained(&mut self) -> Result<()> {
        for rank in &self.ranks {
            rank.device.run(|| {
                rank.warming.set(false); rank.cycle(Cycle::Other);
                rank.bank.borrow_mut().cache_clear_drained();
                Ok(())
            })?;
        }
        Ok(())
    }
}

/// The one row-key function: `rows` on exact-row keys (an empty ladder), else its rung.
pub(crate) fn bucket_rows(rows: usize, ladder: &[usize]) -> usize {
    ladder.iter().copied().find(|&rung| rung >= rows).unwrap_or(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_site_is_classified_rank_local_and_respects_prewarm_off() {
        decode_graph::sites::testing::assert_classified("ling3", SITES);
        assert!(!decode_graph::sites::testing::assert_off_transitions(SITES, SITE, false));
        assert!(capture_cycle(Cycle::Decode) && capture_cycle(Cycle::Verify));
        assert!(!capture_cycle(Cycle::Other) && !capture_cycle(Cycle::Prefill) && !capture_cycle(Cycle::Wave));
    }

    #[test]
    fn draft_and_target_census_do_not_alias() {
        assert_eq!(Route::Shared.segment(Cycle::Verify), "target_verify");
        assert_eq!(Route::Shared.segment(Cycle::Decode), "target_decode");
        let labels: HashSet<_> = [Route::DraftRecords, Route::DraftBlock, Route::DraftTail, Route::Head,
            Route::Decode].map(|route| route.segment(Cycle::Decode)).into_iter().collect();
        assert_eq!(labels.len(), 5);
    }

    /// Exact-row keys by default; a rung covers every live count up to it; neither depends
    /// on anything but the step's rows.
    #[test]
    fn rows_key_exactly_or_by_rung() {
        for rows in 1..=128 { assert_eq!(bucket_rows(rows, &[]), rows); }
        let ladder = super::super::live_rows::ladder(64);
        assert_eq!(ladder, [1, 4, 8, 16, 32, 48, 64]);
        for (rows, rung) in [(1, 1), (2, 4), (4, 4), (5, 8), (9, 16), (17, 32), (33, 48), (49, 64), (64, 64)] {
            assert_eq!(bucket_rows(rows, &ladder), rung);
        }
        let wide = super::super::live_rows::ladder(128);
        assert_eq!((bucket_rows(65, &wide), bucket_rows(97, &wide), bucket_rows(128, &wide)), (96, 128, 128));
    }

    /// A key separates exactly what a capture bakes: plan position, rows, verify, table stride.
    #[test]
    fn keys_separate_only_baked_launch_facts() {
        let key = Key { layer: 7, op: 0, rows: 16, route: Route::Decode, geometry: GraphGeometry::paged(64, 64, true) };
        let mut seen = HashSet::from([key]);
        for other in [Key { layer: 8, ..key }, Key { op: 3, ..key }, Key { rows: 32, ..key }, Key { route: Route::Verify, ..key },
            Key { geometry: GraphGeometry::paged(128, 128, true), ..key }] {
            assert!(seen.insert(other), "{other:?}");
        }
        // A section that reads no page table shares one graph across context lengths.
        assert_eq!(GraphGeometry::paged(64, 64, false), GraphGeometry::paged(4096, 4096, false));
    }

    /// The capture path on the CPU fixture library: record once without a launch,
    /// then replay; a declined capture restores the section's host state before the
    /// eager retry, and a failed recording restores it and returns the error.
    #[test]
    fn sections_prewarm_replay_and_roll_back() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        let device = Device { library: &library, id: 0 };
        let stream = crate::shared::memory::device::Stream::new(device)?;
        let reserve = cuteafd_loader::placement::graph_reserve::resolve_envelope(None, None, None, 0, 64 << 20)?;
        let mut graphs = JoinedGraphs::new(&[device], &[stream.raw], vec![reserve])?;
        let key = Key { layer: 0, op: 0, rows: 4, route: Route::Decode, geometry: GraphGeometry::unused() };
        let mut runs = 0u32;
        let step = |graphs: &mut JoinedGraphs<'_>, runs: &mut u32| -> Result<()> {
            // SAFETY: the section queues nothing; the fixture stream is this test's.
            unsafe {
                graphs.begin(Cycle::Decode)?;
                graphs.run(0, key, stream.raw, runs, |runs| *runs, |runs| { *runs += 1; Ok(()) },
                    |runs, saved| *runs = saved)?;
                graphs.complete()
            }
        };
        fixture.configure_capture_nodes(&library, 3)?;
        // SAFETY: the fixture records no real work. A duplicate startup
        // visit must neither launch the graph nor run the closure again.
        unsafe {
            graphs.begin_warm(Cycle::Decode)?;
            for _ in 0..2 {
                graphs.run(0, key, stream.raw, &mut runs, |n| *n, |n| { *n += 1; Ok(()) }, |n, saved| *n = saved)?;
            }
            graphs.complete()?;
        }
        stream.drain()?;
        graphs.poll()?;
        let launches = || decode_graph::device::snapshots().iter()
            .flat_map(|snapshot| snapshot.cycles.values()).map(|cycle| cycle.segments_launched).sum::<u64>();
        assert_eq!((runs, graphs.progress(), launches()), (0, 1, 0));
        step(&mut graphs, &mut runs)?;
        assert_eq!((graphs.progress(), launches()), (1, 1));
        assert_eq!(runs, 0, "a hit replays without running host code");
        // A declined two-node capture must never execute an eager fallback at startup.
        fixture.configure_capture_nodes(&library, 2)?;
        // SAFETY: the fixture records no real work.
        unsafe {
            graphs.begin_warm(Cycle::Verify)?;
            let verify = Key { route: Route::Verify, ..key };
            graphs.run(0, verify, stream.raw, &mut runs, |n| *n, |n| { *n += 1; Ok(()) }, |n, saved| *n = saved)?;
            graphs.complete()?;
        }
        assert_eq!((runs, graphs.progress()), (0, 1));
        // With prewarm off, serving captures on a miss and retries a decline eagerly once.
        let _off = decode_graph::testing::prewarm_off_on_this_thread();
        assert!(decode_graph::sites::startup(spans()).is_none());
        let small = Key { rows: 8, ..key };
        let mut count = 0u32;
        for expected in [1, 2, 3] {
            // SAFETY: as above.
            unsafe {
                graphs.begin(Cycle::Decode)?;
                graphs.run(0, small, stream.raw, &mut count, |count| *count, |count| { *count += 1; Ok(()) },
                    |count, saved| *count = saved)?;
                graphs.complete()?;
            }
            assert_eq!(count, expected);
        }
        fixture.configure_capture_nodes(&library, 3)?;
        // SAFETY: the fixture records no real work. Lazy misses under off
        // must capture and launch immediately, without a first-touch pass.
        unsafe {
            graphs.begin(Cycle::Verify)?;
            let verify = Key { rows: 12, route: Route::Verify, ..key };
            graphs.run(0, verify, stream.raw, &mut runs, |n| *n, |n| { *n += 1; Ok(()) }, |n, saved| *n = saved)?;
            graphs.complete()?;
        }
        assert_eq!((runs, graphs.progress(), launches()), (1, 2, 2));
        // A recording that fails ends the capture, restores the checkpoint and is terminal.
        let failing = Key { rows: 16, ..key };
        let mut state = 7u32;
        {
            // SAFETY: as above.
            let result = unsafe {
                graphs.begin(Cycle::Decode)?;
                let result = graphs.run(0, failing, stream.raw, &mut state, |state| *state, |state| {
                    *state += 1;
                    anyhow::bail!("recording failed")
                }, |state, saved| *state = saved);
                graphs.complete()?;
                result
            };
            assert!(result.is_err());
        }
        assert_eq!(state, 7, "the failed recording's host effect was rolled back");
        stream.drain()?;
        // SAFETY: the stream drained above.
        unsafe { graphs.clear_drained() }
    }
}
