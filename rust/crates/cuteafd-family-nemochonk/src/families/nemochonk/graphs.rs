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
//!
//! Under `GRAPH_PREWARM=on`, startup prewarm captures the admitted working set
//! (`warm_widths`, `<= 8,192` tokens / strides `64` and `128` on full pools) and
//! seals the bank via [`JoinedGraphs::seal_prewarmed`]: any unwarmed shape at
//! serving time (such as contexts `> 8,192` tokens / stride `>= 256` or non-power-of-two
//! caps above `128` pages) executes eagerly with zero steady-state captures and zero
//! capture growth while non-DSA sections keep replaying from cache. Under
//! `GRAPH_PREWARM=off`, the bank stays unsealed and captures lazily on first miss.
use crate::shared::{
    decode_graph::{
        self,
        census::{Launch, LaunchCoverage},
        device::{Basis, Cycle, EventCycles, Preference, Site},
        GraphBank, GraphGeometry, GraphOwner,
    },
    memory::device::Device,
};
use super::split_head::HeadInput;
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
/// Fixed section IDs of a split vocabulary head's halves.
const SPLIT_HEAD_SECTION: usize = usize::MAX - 4;

/// One card's half of a split head pass. Card 0 always reads the same exchange slot, so target and drafter share
/// its graphs; the head card reads the target's or the drafter's hidden plane.
pub fn split_head_key(card: usize, source: HeadInput, rows: usize) -> Key {
    let (section, route) = match (card, source) {
        (0, _) => (SPLIT_HEAD_SECTION, Route::Head),
        (_, HeadInput::Target) => (SPLIT_HEAD_SECTION + 1, Route::Head),
        (_, HeadInput::Draft) => (SPLIT_HEAD_SECTION + 2, Route::DraftStep),
    };
    Key { section, rows, route, geometry: GraphGeometry::unused() }
}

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
    /// Set by `JoinedGraphs::seal_prewarmed` after `GRAPH_PREWARM=on` startup completes:
    /// unwarmed keys execute eagerly instead of triggering steady-state captures.
    prewarm_sealed: Cell<bool>,
    unwarmed_eager: Cell<u64>,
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
            prewarm_sealed: Cell::new(false),
            unwarmed_eager: Cell::new(0),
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
        if self.prewarm_sealed.get() {
            self.unwarmed_eager.set(self.unwarmed_eager.get() + 1);
            self.note(key, Launch::Eager, "unwarmed");
            return segment(state);
        }
        let saved = checkpoint(state);
        let recorded = decode_graph::capture_transaction(
            state,
            saved,
            |state| {
                // SAFETY: capture executes no device work; rollback restores host state on
                // failure or decline, and caller upholds the `JoinedGraphs::run` contract.
                unsafe { self.record(key, stream, state, &mut segment) }
            },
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

    /// Seal every rank's bank after `GRAPH_PREWARM=on` startup completes so any unwarmed
    /// serving key (e.g. DSA/MTP stride `> 128` at token `8193+`) runs eagerly with zero
    /// steady-state captures and zero reserve growth. Never called under `GRAPH_PREWARM=off`.
    pub fn seal_prewarmed(&self) {
        for rank in &self.ranks {
            rank.prewarm_sealed.set(true);
        }
    }

    pub fn prewarm_sealed(&self) -> bool {
        self.ranks.iter().all(|r| r.prewarm_sealed.get())
    }

    pub fn unwarmed_eager(&self) -> u64 {
        self.ranks.iter().map(|r| r.unwarmed_eager.get()).sum()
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
        owner.device.run(|| {
            // SAFETY: caller upholds the `JoinedGraphs::run` persistent-storage contract for `rank`.
            unsafe { owner.run(key, stream, state, checkpoint, segment, rollback) }
        })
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
                rank.prewarm_sealed.set(false);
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
        // A split head's other card serves target and drafter from one graph; the head card can't.
        let [target, draft] = [HeadInput::Target, HeadInput::Draft].map(|s| [0, 1].map(|card| split_head_key(card, s, 4)));
        assert_eq!(target[0], draft[0]);
        assert_ne!(target[1], draft[1]);
        for other in [target[0], target[1], draft[1]] {
            assert!(seen.insert(other), "{other:?}");
            assert!(![MTP_RECORDS_SECTION, MTP_DRAFT_STEP_SECTION].contains(&other.section));
        }
        // Non-DSA sections share one graph across all context lengths.
        assert_eq!(
            GraphGeometry::paged(64, 64, false),
            GraphGeometry::paged(4096, 4096, false)
        );
    }

    /// `shared::decode_graph::device` stores one process-global `DeviceCache` per physical GPU ID.
    /// Serialize fixture tests that attach to device `0` so parallel `cargo test` threads cannot
    /// interleave their `EventCycles` / `clear_drained` boundaries.
    static DEVICE0_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn sections_prewarm_replay_and_roll_back() -> Result<()> {
        let _guard = DEVICE0_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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
        // SAFETY: fixture device 0 and `stream` are live; closure only touches local test state.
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
        // SAFETY: fixture device 0 and `stream` are live; captured key uses persistent test fixture.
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
            // SAFETY: fixture device 0 and `stream` are live; closure only touches local test counter.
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
        // SAFETY: fixture device 0 and `stream` are live; error path closes capture and rolls back `state`.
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
        // SAFETY: `stream` drained immediately above before clearing test graph state.
        unsafe { graphs.clear_drained() }
    }

    fn section_keys(width: usize, rows: usize) -> [Key; 4] {
        use super::super::plan::Section;
        let dsa_sec = Section {
            id: 0,
            rank: 0,
            ops: Vec::new(),
            has_gdp: false,
            has_dsa: true,
            has_head: false,
            dsa_indexer: None,
            capturable: true,
        };
        let non_dsa_sec = Section {
            id: 1,
            rank: 0,
            ops: Vec::new(),
            has_gdp: true,
            has_dsa: false,
            has_head: false,
            dsa_indexer: None,
            capturable: true,
        };
        [
            dsa_sec.key(rows, width, false),
            non_dsa_sec.key(rows, width, false),
            Key {
                section: MTP_DRAFT_STEP_SECTION,
                rows,
                route: Route::DraftStep,
                geometry: GraphGeometry::paged(width, width, true),
            },
            Key {
                section: MTP_RECORDS_SECTION,
                rows,
                route: Route::DraftRecords,
                geometry: GraphGeometry::unused(),
            },
        ]
    }

    fn decode_and_mtp_widths(pos: usize, pool: usize, table: usize) -> Result<(usize, usize)> {
        use super::super::{execution::Tables, mtp::MtpTables};
        use crate::shared::speculation::nextn::{Hidden, Row};
        const PAGE: usize = 64;
        let used = (pos + 1).div_ceil(PAGE);
        let pages_u32: Vec<u32> = (0..used as u32).collect();
        let pages_i32: Vec<i32> = (0..used as i32).collect();
        let decode_t = Tables::decode(&[(0, pos, &pages_u32, 1)], pool, table)?;
        let mtp_row = Row {
            slot: 0,
            position: pos,
            token: 7,
            hidden: Hidden::Feedback,
            destination: pos as i64,
        };
        let mtp_t = MtpTables::build(&[(mtp_row, &pages_i32)], pool, table)?;
        Ok((decode_t.table_width, mtp_t.width))
    }

    #[test]
    fn crossing_8192_runs_eagerly_with_zero_steady_state_captures_when_prewarm_on_and_lazy_when_off()
        -> Result<()>
    {
        let _guard = DEVICE0_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use super::super::execution::warm_widths;

        let (pool, table) = (4096usize, 16384usize);
        let widths = warm_widths(pool, table);
        assert_eq!(widths, vec![64, 128]);
        // Token 8192 (`pos = 8191`, 128 pages) -> stride 128; token 8193 (`pos = 8192`, 129 pages) -> stride 256.
        assert_eq!(decode_and_mtp_widths(8191, pool, table)?, (128, 128));
        assert_eq!(decode_and_mtp_widths(8192, pool, table)?, (256, 256));

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.configure_capture_nodes(&library, 4)?;
        let device = Device { library: &library, id: 0 };
        let stream = crate::shared::memory::device::Stream::new(device)?;
        let reserve =
            cuteafd_loader_placement::placement::graph_reserve::resolve_envelope(None, None, None, 0, 64 << 20)?;

        // 1. GRAPH_PREWARM=on: prewarm `[64, 128]` and seal; token 8192 replays, crossing to 8193
        //    (stride 256) executes DSA & DraftStep eagerly with ZERO steady-state captures across
        //    repeated passes while non-DSA & DraftRecords keep replaying.
        let mut graphs = JoinedGraphs::new(&[device], &[stream.raw], vec![reserve])?;
        let mut eager_runs = 0u32;
        for &w in &widths {
            // SAFETY: fixture device 0 and `stream` are live; startup warm captures test keys only.
            unsafe {
                graphs.begin_warm(Cycle::Decode)?;
                for key in section_keys(w, 1) {
                    graphs.run(
                        0,
                        key,
                        stream.raw,
                        &mut eager_runs,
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
        }
        graphs.seal_prewarmed();
        assert!(graphs.prewarm_sealed());
        // 2 widths × (DSA + DraftStep) + 1 × (non-DSA + DraftRecords) = 6 executables.
        let prewarm_captures = graphs.progress();
        assert_eq!((prewarm_captures, eager_runs, graphs.replayed()), (6, 0, 0));

        // Token 8192 (stride 128): all 4 sections replay, 0 eager runs, 0 new captures.
        let (w_8192, mtp_w_8192) = decode_and_mtp_widths(8191, pool, table)?;
        assert_eq!((w_8192, mtp_w_8192), (128, 128));
        // SAFETY: fixture device 0 and `stream` are live; warmed keys replay on persistent fixture.
        unsafe {
            graphs.begin(Cycle::Decode)?;
            for key in section_keys(w_8192, 1) {
                graphs.run(
                    0,
                    key,
                    stream.raw,
                    &mut eager_runs,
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
        assert_eq!((graphs.progress(), eager_runs, graphs.replayed()), (prewarm_captures, 0, 4));

        // Token 8193 (stride 256) repeated 3×: DSA + DraftStep run eagerly (2/pass), non-DSA +
        // DraftRecords replay (2/pass), and steady-state captures stay strictly 0!
        let (w_8193, mtp_w_8193) = decode_and_mtp_widths(8192, pool, table)?;
        assert_eq!((w_8193, mtp_w_8193), (256, 256));
        for pass in 1..=3u32 {
            // SAFETY: fixture device 0 and `stream` are live; sealed bank replays/runs eagerly without capture.
            unsafe {
                graphs.begin(Cycle::Decode)?;
                for key in section_keys(w_8193, 1) {
                    graphs.run(
                        0,
                        key,
                        stream.raw,
                        &mut eager_runs,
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
            assert_eq!(
                graphs.progress(),
                prewarm_captures,
                "pass {pass} at token 8193 must trigger 0 steady-state captures"
            );
            assert_eq!(eager_runs, 2 * pass);
            assert_eq!(graphs.unwarmed_eager(), 2 * u64::from(pass));
            assert_eq!(graphs.replayed(), 4 + 2 * u64::from(pass));
        }
        stream.drain()?;
        // SAFETY: `stream` drained immediately above before clearing test graph state.
        unsafe { graphs.clear_drained()? };

        // 2. GRAPH_PREWARM=off: unsealed; crossing 8192 -> 8193 captures lazily on first miss and
        //    replays on repeated passes.
        let _off = decode_graph::testing::prewarm_off_on_this_thread();
        assert!(decode_graph::sites::startup(spans()).is_none());
        let mut lazy = JoinedGraphs::new(&[device], &[stream.raw], vec![reserve])?;
        assert!(!lazy.prewarm_sealed());
        let mut lazy_runs = 0u32;
        for (pos, expected_cap, expected_rep) in [
            (8191usize, 4u64, 0u64), // first touch at 8192 (width 128): captures all 4
            (8191usize, 4u64, 4u64), // repeat at 8192: replays all 4
            (8192usize, 6u64, 6u64), // first touch at 8193 (width 256): captures DSA+DraftStep, replays 2
            (8192usize, 6u64, 10u64), // repeat 1 at 8193: replays all 4
            (8192usize, 6u64, 14u64), // repeat 2 at 8193: replays all 4
        ] {
            let (w, _) = decode_and_mtp_widths(pos, pool, table)?;
            // SAFETY: fixture device 0 and `stream` are live; lazy capture uses persistent test fixture.
            unsafe {
                lazy.begin(Cycle::Decode)?;
                for key in section_keys(w, 1) {
                    lazy.run(
                        0,
                        key,
                        stream.raw,
                        &mut lazy_runs,
                        |n| *n,
                        |n| {
                            *n += 1;
                            Ok(())
                        },
                        |n, saved| *n = saved,
                    )?;
                }
                lazy.complete()?;
            }
            assert_eq!(
                (lazy.progress(), lazy.replayed()),
                (expected_cap, expected_rep),
                "pos {pos} width {w}"
            );
        }
        stream.drain()?;
        // SAFETY: `stream` drained immediately above before clearing test graph state.
        unsafe { lazy.clear_drained() }
    }

    #[test]
    fn non_power_of_two_capacity_caps_stay_capture_free_under_prewarm_on_and_lazy_under_off()
        -> Result<()>
    {
        let _guard = DEVICE0_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use super::super::execution::warm_widths;

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.configure_capture_nodes(&library, 4)?;
        let device = Device { library: &library, id: 0 };
        let stream = crate::shared::memory::device::Stream::new(device)?;
        let reserve =
            cuteafd_loader_placement::placement::graph_reserve::resolve_envelope(None, None, None, 0, 64 << 20)?;

        // Case A: non-power-of-two cap < 64 (`pool=48`) and between 64..128 (`pool=100`):
        // every reachable stride is warmed, so repeated passes replay with 0 eager runs & 0 captures.
        for (pool, table, expected_widths, test_positions) in [
            (48usize, 4096usize, vec![48usize], vec![0usize, 48 * 64 - 1]),
            (100usize, 4096usize, vec![64usize, 100usize], vec![4095usize, 100 * 64 - 1]),
        ] {
            let widths = warm_widths(pool, table);
            assert_eq!(widths, expected_widths);
            let mut graphs = JoinedGraphs::new(&[device], &[stream.raw], vec![reserve])?;
            let mut runs = 0u32;
            for &w in &widths {
                // SAFETY: fixture device 0 and `stream` are live; startup warm captures test keys only.
                unsafe {
                    graphs.begin_warm(Cycle::Decode)?;
                    for key in section_keys(w, 1) {
                        graphs.run(0, key, stream.raw, &mut runs, |n| *n, |n| { *n += 1; Ok(()) }, |n, s| *n = s)?;
                    }
                    graphs.complete()?;
                }
                stream.drain()?;
                graphs.poll()?;
            }
            graphs.seal_prewarmed();
            let prewarm_cap = graphs.progress();
            assert_eq!(runs, 0);
            for pass in 0..3 {
                for &pos in &test_positions {
                    let (w, mtp_w) = decode_and_mtp_widths(pos, pool, table)?;
                    assert_eq!(w, mtp_w);
                    assert!(widths.contains(&w), "pool={pool} pos={pos} width={w} not in {widths:?}");
                    // SAFETY: fixture device 0 and `stream` are live; warmed keys replay on persistent fixture.
                    unsafe {
                        graphs.begin(Cycle::Decode)?;
                        for key in section_keys(w, 1) {
                            graphs.run(0, key, stream.raw, &mut runs, |n| *n, |n| { *n += 1; Ok(()) }, |n, s| *n = s)?;
                        }
                        graphs.complete()?;
                    }
                }
                assert_eq!((graphs.progress(), runs), (prewarm_cap, 0), "pool={pool} pass={pass}");
            }
            stream.drain()?;
            // SAFETY: `stream` drained immediately above before clearing test graph state.
            unsafe { graphs.clear_drained()? };
        }

        // Case B: non-power-of-two cap > 128 (`pool=150, table=4096` -> widths=[64, 128]; token
        // 8193 selects non-power-of-two stride 150!).
        let (pool, table) = (150usize, 4096usize);
        let widths = warm_widths(pool, table);
        assert_eq!(widths, vec![64, 128]);
        assert_eq!(decode_and_mtp_widths(8191, pool, table)?, (128, 128));
        assert_eq!(decode_and_mtp_widths(8192, pool, table)?, (150, 150));

        // B1. GRAPH_PREWARM=on: prewarm `[64, 128]` + seal -> stride 150 runs DSA/DraftStep eagerly
        //     with 0 steady-state captures across 3 repeated passes.
        let mut graphs = JoinedGraphs::new(&[device], &[stream.raw], vec![reserve])?;
        let mut eager_runs = 0u32;
        for &w in &widths {
            // SAFETY: fixture device 0 and `stream` are live; startup warm captures test keys only.
            unsafe {
                graphs.begin_warm(Cycle::Decode)?;
                for key in section_keys(w, 1) {
                    graphs.run(0, key, stream.raw, &mut eager_runs, |n| *n, |n| { *n += 1; Ok(()) }, |n, s| *n = s)?;
                }
                graphs.complete()?;
            }
            stream.drain()?;
            graphs.poll()?;
        }
        graphs.seal_prewarmed();
        let prewarm_cap = graphs.progress();
        assert_eq!((prewarm_cap, eager_runs), (6, 0));
        for pass in 1..=3u32 {
            let (w, _) = decode_and_mtp_widths(8192, pool, table)?;
            assert_eq!(w, 150);
            // SAFETY: fixture device 0 and `stream` are live; sealed bank replays/runs eagerly without capture.
            unsafe {
                graphs.begin(Cycle::Decode)?;
                for key in section_keys(w, 1) {
                    graphs.run(0, key, stream.raw, &mut eager_runs, |n| *n, |n| { *n += 1; Ok(()) }, |n, s| *n = s)?;
                }
                graphs.complete()?;
            }
            assert_eq!(graphs.progress(), prewarm_cap, "non-pow2 stride 150 pass {pass} captured");
            assert_eq!(eager_runs, 2 * pass);
            assert_eq!(graphs.replayed(), 2 * u64::from(pass));
        }
        stream.drain()?;
        // SAFETY: `stream` drained immediately above before clearing test graph state.
        unsafe { graphs.clear_drained()? };

        // B2. GRAPH_PREWARM=off: unsealed -> stride 150 captures lazily on pass 1 and replays on passes 2 & 3.
        let _off = decode_graph::testing::prewarm_off_on_this_thread();
        let mut lazy = JoinedGraphs::new(&[device], &[stream.raw], vec![reserve])?;
        let mut lazy_runs = 0u32;
        for (pass, expected_cap, expected_rep) in [(1, 4u64, 0u64), (2, 4u64, 4u64), (3, 4u64, 8u64)] {
            let (w, _) = decode_and_mtp_widths(8192, pool, table)?;
            assert_eq!(w, 150);
            // SAFETY: fixture device 0 and `stream` are live; lazy capture uses persistent test fixture.
            unsafe {
                lazy.begin(Cycle::Decode)?;
                for key in section_keys(w, 1) {
                    lazy.run(0, key, stream.raw, &mut lazy_runs, |n| *n, |n| { *n += 1; Ok(()) }, |n, s| *n = s)?;
                }
                lazy.complete()?;
            }
            assert_eq!((lazy.progress(), lazy.replayed()), (expected_cap, expected_rep), "off pass {pass}");
        }
        stream.drain()?;
        // SAFETY: `stream` drained immediately above before clearing test graph state.
        unsafe { lazy.clear_drained() }
    }
}
