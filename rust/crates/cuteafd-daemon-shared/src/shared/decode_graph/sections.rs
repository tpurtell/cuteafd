//! Decode steps as graphs of sections: what one GPU launches on its own stream between two points at which the host, the
//! Sparks or the other GPU take part. A family cuts its launch list into sections and names what a recording fixes in a key;
//! the operands lie at the same addresses in every step. What runs without a graph are the same launches.
use super::{census, device::{Cycle, EventCycles, Site}, GraphBank, GraphOwner};
use crate::shared::memory::device::Stream;
use anyhow::{ensure, Context, Result};
use cuteafd_loader_placement::placement::graph_reserve::Resolved;
use std::{cell::{Cell, RefCell}, collections::HashSet, ffi::c_void, fmt::Debug, hash::Hash};

/// What a family's graphs are called in the cache and in its logs.
#[derive(Clone, Copy)]
pub struct Names {
    /// As the cache knows the family, `glm54`.
    pub family: &'static str,
    /// As messages name it, `GLM-5.4`.
    pub title: &'static str,
    /// The family's one site, which it has classified as local to a GPU.
    pub site: Site,
}

struct Bank<'a, K> {
    device: i32,
    graphs: RefCell<GraphBank<K, GraphOwner<'a, ()>>>,
    /// The native side could not look into these.
    refused: RefCell<HashSet<K>>,
}

impl<'a, K: Hash + Eq + Copy + Debug> Bank<'a, K> {
    fn new(names: Names, stream: &Stream<'a>, reserve: Resolved, lane: usize) -> Result<Self> {
        let device = stream.device;
        let mut graphs = GraphBank::with_family(names.family);
        graphs.attach_device(device.library, device.id, reserve.bytes, names.site)?;
        if lane != 0 { graphs.cache_lane_owner(lane); }
        super::device::set_reserve_policy(device.id, reserve)?;
        Ok(Self { device: device.id, graphs: RefCell::new(graphs), refused: RefCell::default() })
    }

    /// Records `launches` as the graph of `key`. None: nothing has run, and there is no graph for now.
    fn record(&self, names: Names, stream: &Stream<'a>, key: K, launches: impl FnMut() -> Result<()>) -> Result<Option<*mut c_void>> {
        if self.refused.borrow().contains(&key) { return Ok(None); }
        let library = stream.device.library;
        let mut graphs = self.graphs.borrow_mut();
        let Some(mut ticket) = graphs.cache_ticket(&key, false, None) else { return Ok(None) };
        // SAFETY: the section launches on this stream alone, and its operands live as long as the engine. Recording it changes
        // nothing on the host.
        let Some((raw, nodes, width, spans, inspection)) = (unsafe { super::capture(library, stream.raw, &mut ticket, launches)? })
            else { return Ok(None) };
        // SAFETY: this is the graph's only owner.
        let graph = unsafe { GraphOwner::new(library, stream.device.id, raw, ())? };
        ensure!(!spans, "the graph of {}'s {key:?} reaches the other GPU", names.title);
        if let Some(reason) = inspection {
            tracing::warn!("{}'s {key:?} runs without a graph: {reason}", names.title);
            self.refused.borrow_mut().insert(key);
            return Ok(None);
        }
        census::capture_device_key(names.family, names.site.name, std::ptr::from_ref(self) as usize, stream.device.id, None, &key, raw);
        graphs.cache_commit(key, graph, ticket, nodes as u64, width, false);
        Ok(Some(raw))
    }
}

/// The graphs of a deployment, by GPU. They hold addresses of the engine, which drains its streams before anything is freed.
pub struct SectionGraphs<'a, K> {
    names: Names,
    banks: Vec<Bank<'a, K>>,
    cycles: RefCell<EventCycles<'a>>,
    /// Sections that ran as a graph from before, as one recorded for them, and without one.
    pub ran: Cell<[usize; 3]>,
    /// Decode steps run without graphs for now, so that the golden check can compare both.
    pub paused: Cell<bool>,
}

impl<'a, K: Hash + Eq + Copy + Debug> SectionGraphs<'a, K> {
    /// `streams` and `reserves` by GPU.
    pub fn new<'s>(names: Names, streams: impl Iterator<Item = &'s Stream<'a>> + Clone, reserves: &[Resolved]) -> Result<Self> where 'a: 's {
        Self::on_lane(names, streams, reserves, 0)
    }

    /// A separate serial producer needs its own clock, even on a shared GPU.
    /// Each participating device has exactly one owner for this lane.
    pub fn on_lane<'s>(names: Names, streams: impl Iterator<Item = &'s Stream<'a>> + Clone, reserves: &[Resolved], lane: usize) -> Result<Self> where 'a: 's {
        ensure!(lane < 2 && streams.clone().count() == reserves.len(), "invalid graph lane or stream count");
        let banks = streams.clone().zip(reserves).map(|(stream, &reserve)| stream.device.run(|| Bank::new(names, stream, reserve, lane))).collect::<Result<Vec<_>>>()?;
        let owners = streams.clone().map(|stream| (stream.device.id, stream.raw)).collect::<Vec<_>>();
        let library = streams.clone().next().context("graphs without a GPU")?.device.library;
        Ok(Self { names, banks, cycles: RefCell::new(EventCycles::on_lane(library, &owners, lane)?), ran: Default::default(), paused: Default::default() })
    }

    /// Counts what is recorded or run from now on as `cycle`. Costs nothing while the cycle stays the same.
    pub fn count_as(&self, cycle: Cycle) {
        for bank in &self.banks { bank.graphs.borrow_mut().cache_cycle(cycle); }
    }

    /// Counts what `work` records or runs as the start's, not as a request's, and what follows as decode steps.
    pub fn prewarm<T>(&self, work: impl FnOnce() -> Result<T>) -> Result<T> {
        struct Restore<'s, 'a, K: Hash + Eq + Copy + Debug>(&'s SectionGraphs<'a, K>);
        impl<K: Hash + Eq + Copy + Debug> Drop for Restore<'_, '_, K> {
            fn drop(&mut self) { self.0.count_as(Cycle::Decode); }
        }
        self.count_as(Cycle::Other);
        let _restore = Restore(self);
        work()
    }

    /// Fill the bank in priority order. Later startup shapes can use remaining
    /// capacity but cannot displace earlier captures. Serving stays adaptive.
    pub fn prewarm_in_order<T>(&self, work: impl FnOnce() -> Result<T>) -> Result<T> {
        let _guards: Vec<_> = self.banks.iter().filter_map(|bank| bank.graphs.borrow().retain_during_prewarm()).collect();
        self.prewarm(work)
    }

    /// Settle a sibling's outstanding events even when it has no more work.
    pub fn poll(&self) -> Result<()> {
        self.cycles.borrow_mut().poll()?;
        for bank in &self.banks {
            // SAFETY: the graphs hold only buffers that live as long as the engine.
            unsafe { bank.graphs.borrow_mut().cache_evict_persistent(); }
        }
        Ok(())
    }

    /// One startup geometry, including the last one before serving begins.
    pub fn warm_cycle(&self, step: impl FnOnce() -> Result<()>) -> Result<()> {
        self.cycle(step)?;
        self.cycles.borrow_mut().settle_startup()
    }

    /// One decode step, whose launches `step` queues. Graphs that the cache gives up are freed in front of it, once the steps
    /// that ran them have ended.
    pub fn cycle(&self, step: impl FnOnce() -> Result<()>) -> Result<()> {
        struct Active<'s, 'a> { cycles: &'s mut EventCycles<'a>, armed: bool }
        impl Drop for Active<'_, '_> {
            fn drop(&mut self) { if self.armed { self.cycles.abandon(); } }
        }
        self.poll()?;
        let mut cycles = self.cycles.borrow_mut();
        let mut active = Active { cycles: &mut cycles, armed: true };
        active.cycles.begin();
        step()?;
        for bank in &self.banks { bank.graphs.borrow_mut().cache_tick(); }
        // SAFETY: all owner streams live, and everything of this step is queued.
        let result = unsafe { active.cycles.complete() };
        active.armed = false;
        result
    }

    /// Queues `launches`, a section on GPU `n`, as the graph of `key` or, if the cache takes none for it now, as they are.
    pub fn run(&self, n: usize, stream: &Stream<'a>, key: K, mut launches: impl FnMut() -> Result<()>) -> Result<()> {
        self.run_with_bound(n, stream, key, |_| launches())
    }

    /// The capture uses the key's upper bound. An eager fallback can keep the
    /// exact work bound computed from this call's live inputs.
    pub(crate) fn run_with_bound(&self, n: usize, stream: &Stream<'a>, key: K, mut launches: impl FnMut(bool) -> Result<()>) -> Result<()> {
        let bank = &self.banks[n];
        stream.device.run(|| {
            let found = bank.graphs.borrow_mut().cached_launch(&key).map(|graph| graph.raw);
            let old = found.is_some();
            let made = found.map_or_else(|| bank.record(self.names, stream, key, || launches(true)), |raw| Ok(Some(raw)))?;
            let mut ran = self.ran.get();
            ran[if old { 0 } else if made.is_some() { 1 } else { 2 }] += 1;
            self.ran.set(ran);
            let Some(raw) = made else { return launches(false) };
            // SAFETY: as for the recording; the bank or the driver keeps the graph until its launch has passed.
            unsafe { super::launch(stream.device.library, raw, stream.raw, bank.graphs.borrow().launch_tally()) }
        })
    }

    /// Makes the graph of `key` without launching it. Returns false only for a deferral that may clear after the other
    /// startup shapes settle.
    pub fn warm(&self, n: usize, stream: &Stream<'a>, key: K, launches: impl FnMut() -> Result<()>) -> Result<bool> {
        let bank = &self.banks[n];
        if bank.graphs.borrow().contains(&key) { return Ok(true); }
        let captured = stream.device.run(|| bank.record(self.names, stream, key, launches))?;
        Ok(captured.is_some() || bank.refused.borrow().contains(&key))
    }

    /// Graphs by GPU.
    pub fn held(&self) -> Vec<usize> { self.banks.iter().map(|bank| bank.graphs.borrow().len()).collect() }

    /// After the last drain.
    pub fn clear(&self) { for bank in &self.banks { bank.graphs.borrow_mut().cache_clear_drained(); } }
}

/// A cold graph can exceed the projected capacity before the cache measures its first allocations. Warms every shape of
/// `plan`, then once more those that were deferred, under the same admission; `incomplete` hears at once of every shape
/// that is still not whole, so that a later error hides none.
pub fn warm_with_retry<S: Copy>(plan: Vec<S>, mut warm: impl FnMut(S) -> Result<bool>, mut incomplete: impl FnMut(S)) -> Result<()> {
    let mut deferred = Vec::new();
    for shape in plan {
        if !warm(shape)? { deferred.push(shape); }
    }
    for shape in deferred {
        if !warm(shape)? { incomplete(shape); }
    }
    Ok(())
}

/// For the tests on the CPU fixture that compare what a step launches with graphs and without.
#[cfg(all(target_os = "linux", any(test, feature = "test-support")))]
pub mod testing {
    use anyhow::{ensure, Context, Result};
    use cuteafd_ffi::{native_library_lifetime_fixture::{Fixture, RecordedProgramLaunch}, NativeLibrary};
    use std::collections::BTreeMap;

    /// The memory of graphs is counted by GPU number for the whole process, so only one test at a time has any.
    pub static GRAPHS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Launches by GPU, and how many graphs were recorded.
    pub type Launched = ([Vec<RecordedProgramLaunch>; 2], usize);

    /// The program launches of a run, with each graph as what was recorded for it.
    pub struct Trace<'f, 'a> {
        pub fixture: &'f Fixture,
        pub library: &'a NativeLibrary,
        graphs: BTreeMap<i32, Vec<RecordedProgramLaunch>>,
    }

    impl<'f, 'a> Trace<'f, 'a> {
        pub fn new(fixture: &'f Fixture, library: &'a NativeLibrary) -> Self { Self { fixture, library, graphs: BTreeMap::new() } }

        /// What `run` launches on each GPU, and how many graphs it records.
        pub fn of(&mut self, run: impl FnOnce() -> Result<()>) -> Result<Launched> {
            let (events, replays) = (self.fixture.events()?.len(), self.fixture.graph_launches(self.library)?.len());
            self.fixture.record_program_launches(self.library)?;
            run()?;
            let mut launches = self.fixture.program_launches(self.library)?.into_iter();
            let mut replays = self.fixture.graph_launches(self.library)?.split_off(replays).into_iter();
            let (mut out, mut open, mut recorded) = ([Vec::new(), Vec::new()], None, 0);
            for event in self.fixture.events()?[events..].chars() {
                match event {
                    '[' => open = Some(Vec::new()),
                    ']' => {
                        recorded += 1;
                        self.graphs.insert(self.graphs.len() as i32 + 1, open.take().context("a graph ends without a start")?);
                    }
                    'k' => {
                        let launch = launches.next().context("more events than launches")?;
                        match &mut open { Some(graph) => graph.push(launch), None => out[launch.device as usize].push(launch) }
                    }
                    '!' => for launch in &self.graphs[&replays.next().context("more events than graphs")?] { out[launch.device as usize].push(launch.clone()); },
                    _ => {}
                }
            }
            ensure!(launches.next().is_none() && replays.next().is_none(), "launches without an event");
            Ok((out, recorded))
        }
    }
}
