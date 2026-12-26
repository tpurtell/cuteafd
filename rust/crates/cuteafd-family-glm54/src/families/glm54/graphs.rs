//! Decode steps as CUDA graphs. The launch list says where one can begin and end: a section holds what a GPU does between two
//! points at which the host, the Sparks or the other GPU take part. Its operands lie at the same addresses in every step, and
//! how many rows of the bucket count is read from the card, so a section has one graph for each bucket and width of the page
//! table. What runs without a graph are the same launches with the same programs.
use super::schedule::{Schedule, Shape};
use crate::shared::{decode_graph::{self, device::{Basis, Cycle, EventCycles, Preference, Site}, sites::{Scope, Table}, GraphBank, GraphOwner},
    memory::device::Stream};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_placement::placement::graph_reserve::Resolved;
use std::{cell::{Cell, RefCell}, collections::HashSet, ffi::c_void, ops::Range};

const SITE: &str = "glm54.decode";

pub(super) const SITES: &Table = &[(SITE, Scope::Local,
    "schedule.rs:583 `Schedule::sections`: the launches of one GPU on its own stream between two joins with the host, the Sparks or the other \
     GPU. Pushes, waits and sums of halves are outside, and at the start of a section every wait has its push queued.")];

/// Launches of one GPU that a graph can hold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Section {
    pub ops: Range<usize>,
    /// Launches on GPU 0 and on GPU 1.
    launches: [usize; 2],
    /// Then the width of the page table is part of the graph.
    pub reads_table: bool,
}

/// The sections of a decode list, in order. The native side makes no graph of one or two launches.
pub fn sections(list: &Schedule) -> Vec<Section> {
    list.sections().into_iter().map(|ops| {
        let held = &list.ops[ops.clone()];
        Section { launches: [held.len(), held.iter().filter(|op| !op.lead_only()).count()], reads_table: held.iter().any(|op| op.reads_table()), ops }
    }).filter(|section| section.launches[0] > 2).collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Key {
    /// The section's first launch.
    pub first: usize,
    pub rows: usize,
    /// Columns of the page table, or 0 if the section does not read it.
    pub columns: usize,
}

struct Bank<'a> {
    device: i32,
    graphs: RefCell<GraphBank<Key, GraphOwner<'a, ()>>>,
    /// The native side could not look into these.
    refused: RefCell<HashSet<Key>>,
}

impl<'a> Bank<'a> {
    fn new(stream: &Stream<'a>, reserve: Resolved) -> Result<Self> {
        let device = stream.device;
        let mut graphs = GraphBank::with_family("glm54");
        graphs.attach_device(device.library, device.id, reserve.bytes, Site { name: "glm54.decode", cycle: Cycle::Decode, preference: Preference::Adaptive,
            bootstrap: 2 << 20, basis: Basis::Bytes, spans_devices: decode_graph::sites::spans(SITES, SITE, false) })?;
        decode_graph::device::set_reserve_policy(device.id, reserve)?;
        Ok(Self { device: device.id, graphs: RefCell::new(graphs), refused: RefCell::default() })
    }

    /// Records `launches` as the graph of `key`. None: nothing has run, and there is no graph for now.
    fn record(&self, stream: &Stream<'a>, key: Key, launches: impl FnMut() -> Result<()>) -> Result<Option<*mut c_void>> {
        if self.refused.borrow().contains(&key) { return Ok(None); }
        let library = stream.device.library;
        let mut graphs = self.graphs.borrow_mut();
        let Some(mut ticket) = graphs.cache_ticket(&key, false, None) else { return Ok(None) };
        // SAFETY: the section launches on this stream alone, and its operands live as long as the engine. Recording it changes
        // nothing on the host.
        let Some((raw, nodes, width, spans, inspection)) = (unsafe { decode_graph::capture(library, stream.raw, &mut ticket, launches)? })
            else { return Ok(None) };
        // SAFETY: this is the graph's only owner.
        let graph = unsafe { GraphOwner::new(library, stream.device.id, raw, ())? };
        ensure!(!spans, "the graph of GLM-5.4's {key:?} reaches the other GPU");
        if let Some(reason) = inspection {
            tracing::warn!("GLM-5.4's {key:?} runs without a graph: {reason}");
            self.refused.borrow_mut().insert(key);
            return Ok(None);
        }
        decode_graph::census::capture_device_key("glm54", SITE, std::ptr::from_ref(self) as usize, stream.device.id, None, &key, raw);
        graphs.cache_commit(key, graph, ticket, nodes as u64, width, false);
        Ok(Some(raw))
    }
}

/// The graphs of a deployment. They hold addresses of the engine, which drains its streams before anything is freed.
pub struct Graphs<'a> {
    pub sections: Vec<Section>,
    banks: Vec<Bank<'a>>,
    cycles: RefCell<EventCycles<'a>>,
    /// Sections that ran as a graph from before, as one recorded for them, and without one.
    pub ran: Cell<[usize; 3]>,
    /// Decode steps run without graphs for now, so that the golden check can compare both.
    pub paused: Cell<bool>,
    /// The mistake of a graph that outlives the width of its page table: every step takes that of a table with so many columns.
    #[cfg(test)]
    pub narrow: Cell<Option<usize>>,
}

impl<'a> Graphs<'a> {
    /// `streams` and `reserves` by GPU; `list` is what a decode step runs.
    pub fn new<'s>(streams: impl Iterator<Item = &'s Stream<'a>> + Clone, reserves: &[Resolved], list: &Schedule) -> Result<Self> where 'a: 's {
        let banks = streams.clone().zip(reserves).map(|(stream, &reserve)| stream.device.run(|| Bank::new(stream, reserve))).collect::<Result<Vec<_>>>()?;
        let owners = streams.clone().map(|stream| (stream.device.id, stream.raw)).collect::<Vec<_>>();
        let library = streams.clone().next().context("graphs without a GPU")?.device.library;
        Ok(Self { sections: sections(list), banks, cycles: RefCell::new(EventCycles::new(library, &owners)?),
            ran: Default::default(),
            paused: Default::default(),
            #[cfg(test)]
            narrow: Default::default() })
    }

    /// Keep startup capture misses out of request telemetry.
    pub fn prewarm(&self, record: impl FnOnce() -> Result<()>) -> Result<()> {
        for bank in &self.banks { bank.graphs.borrow_mut().cache_cycle(Cycle::Other); }
        let result = record();
        for bank in &self.banks { bank.graphs.borrow_mut().cache_cycle(Cycle::Decode); }
        result
    }

    /// One decode step, whose launches `step` queues. Graphs that the cache gives up are freed in front of it, once the steps
    /// that ran them have ended.
    pub fn cycle(&self, step: impl FnOnce() -> Result<()>) -> Result<()> {
        let mut cycles = self.cycles.borrow_mut();
        let spans = decode_graph::sites::spans(SITES, SITE, false);
        // SAFETY: the graphs hold only buffers that live as long as the engine.
        unsafe { cycles.begin_persistent(|visit| self.banks.iter().try_for_each(|bank| visit(bank.device, SITE, spans, &mut *bank.graphs.borrow_mut())))?; }
        if let Err(error) = step() {
            cycles.abandon();
            return Err(error);
        }
        for bank in &self.banks { bank.graphs.borrow_mut().cache_tick(); }
        // SAFETY: both streams live, and everything of this step is queued.
        unsafe { cycles.complete() }
    }

    fn key(section: &Section, shape: &Shape) -> Key {
        Key { first: section.ops.start, rows: shape.rows, columns: if section.reads_table { shape.history.stride } else { 0 } }
    }

    /// Queues `launches`, which are `section` on GPU `n`, as a graph or, if the cache takes none for it now, as they are.
    pub fn run(&self, n: usize, stream: &Stream<'a>, section: &Section, shape: &Shape, mut launches: impl FnMut() -> Result<()>) -> Result<()> {
        if section.launches[n] <= 2 { return launches(); }
        let (bank, key) = (&self.banks[n], Self::key(section, shape));
        #[cfg(test)]
        let key = Key { columns: key.columns.min(self.narrow.get().unwrap_or(usize::MAX)), ..key };
        stream.device.run(|| {
            let found = bank.graphs.borrow_mut().cached_launch(&key).map(|graph| graph.raw);
            let old = found.is_some();
            let made = found.map_or_else(|| bank.record(stream, key, &mut launches), |raw| Ok(Some(raw)))?;
            let mut ran = self.ran.get();
            ran[if old { 0 } else if made.is_some() { 1 } else { 2 }] += 1;
            self.ran.set(ran);
            let Some(raw) = made else { return launches() };
            // SAFETY: as for the recording; the bank or the driver keeps the graph until its launch has passed.
            unsafe { decode_graph::launch(stream.device.library, raw, stream.raw, bank.graphs.borrow().launch_tally()) }
        })
    }

    /// Makes the graph without launching it. Return false only for a deferral
    /// that may clear after the other startup shapes settle.
    pub fn warm(&self, n: usize, stream: &Stream<'a>, section: &Section, shape: &Shape, launches: impl FnMut() -> Result<()>) -> Result<bool> {
        let (bank, key) = (&self.banks[n], Self::key(section, shape));
        if section.launches[n] <= 2 || bank.graphs.borrow().contains(&key) { return Ok(true); }
        let captured = stream.device.run(|| bank.record(stream, key, launches))?;
        Ok(captured.is_some() || bank.refused.borrow().contains(&key))
    }

    /// Graphs by GPU.
    pub fn held(&self) -> Vec<usize> { self.banks.iter().map(|bank| bank.graphs.borrow().len()).collect() }

    /// After the last drain.
    pub fn clear(&self) { for bank in &self.banks { bank.graphs.borrow_mut().cache_clear_drained(); } }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_site_is_classified() {
        decode_graph::sites::testing::assert_classified("glm54", SITES);
        assert!(!decode_graph::sites::spans(SITES, SITE, false));
        assert!(!decode_graph::sites::testing::assert_off_transitions(SITES, SITE, false));
    }
}
