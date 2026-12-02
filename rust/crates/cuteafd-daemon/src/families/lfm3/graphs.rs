//! One attached rank-local bank per RTX. Host page uploads and peer exchanges stay outside captures.
use super::rank::Rank;
use crate::shared::{
    decode_graph::{
        self,
        device::{self, Basis, Cycle, EventCycles, Preference, Site},
        sites::{self, Scope},
        GraphBank, GraphOwner,
    },
    memory::device::Stream,
};
use anyhow::{ensure, Result};
use cuteafd_loader::placement::graph_reserve::{Resolved, GRAPH_CHUNK};
use std::cell::{Cell, RefCell};
use std::ops::Range;

const SITE: &str = "lfm3.target";
const SITES: &sites::Table = &[(
    SITE,
    Scope::Local,
    "TP1 captures a local forward. TP2 captures the rank-local operator or MLP between peer exchanges.",
)];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Part {
    Target,
    Operator(usize),
    Ffn(usize),
}

/// Full attention binds offsets, per-run row bounds, and split scalars. State
/// addresses, prompt contents and positions themselves come from stable tables.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Key {
    pub part: Part,
    pub rows: usize,
    pub table_stride: usize,
    pub runs: Vec<(Range<usize>, i32)>,
}

pub(super) fn reserve(ranks: usize) -> Result<Vec<Resolved>> {
    Ok((0..ranks)
        .map(|index| cuteafd_loader::placement::graph_reserve::current(index, false, 0, 0))
        .collect::<std::result::Result<_, _>>()?)
}

pub struct Graphs<'a> {
    banks: Vec<RefCell<GraphBank<Key, GraphOwner<'a, ()>>>>,
    cycles: RefCell<EventCycles<'a>>,
    touched: Cell<bool>,
}
impl<'a> Graphs<'a> {
    pub fn new(ranks: &[Rank<'a>], policy: &[Resolved]) -> Result<Option<Self>> {
        ensure!(
            ranks.len() == policy.len(),
            "LFM3 graph policy/rank mismatch"
        );
        if policy.iter().all(|p| p.bytes == 0) {
            return Ok(None);
        }
        let lib = ranks[0].stream.device.library;
        let mut banks = Vec::new();
        let mut streams = Vec::new();
        for (r, p) in ranks.iter().zip(policy) {
            let gpu = r.stream.device.id;
            let mut bank = GraphBank::with_family("lfm3");
            bank.attach_device(
                lib,
                gpu,
                p.bytes,
                Site {
                    name: SITE,
                    cycle: Cycle::Other,
                    preference: Preference::Adaptive,
                    // The first ticket needs one native heap chunk. Subsequent tickets use observed class growth.
                    bootstrap: GRAPH_CHUNK,
                    basis: Basis::Bytes,
                    spans_devices: sites::spans(SITES, SITE, false),
                },
            )?;
            device::set_reserve_policy(gpu, *p)?;
            bank.cache_lane_owner(0);
            banks.push(RefCell::new(bank));
            streams.push((gpu, r.stream.raw));
        }
        Ok(Some(Self {
            banks,
            touched: Cell::new(false),
            cycles: RefCell::new(EventCycles::new(lib, &streams)?),
        }))
    }
    pub fn cycle<T>(
        &self,
        ranks: &[Rank<'_>],
        cycle: Cycle,
        body: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        for b in &self.banks {
            b.borrow_mut().cache_cycle(cycle);
        }
        let mut events = self.cycles.borrow_mut();
        // SAFETY: every executable borrows persistent rank arenas. The event pool observes all issuer streams.
        unsafe {
            events.begin_persistent(|visit| {
                for (r, b) in ranks.iter().zip(&self.banks) {
                    visit(r.stream.device.id, SITE, false, &mut *b.borrow_mut())?;
                }
                Ok(())
            })?;
        }
        match body() {
            Ok(value) => {
                for b in &self.banks {
                    b.borrow_mut().cache_tick();
                }
                // SAFETY: all rank submissions for this step have returned.
                unsafe {
                    events.complete()?;
                }
                self.touched.set(true);
                Ok(value)
            }
            Err(e) => {
                events.abandon();
                Err(e)
            }
        }
    }
    pub fn run(
        &self,
        rank: usize,
        stream: &Stream<'a>,
        key: Key,
        body: impl Fn() -> Result<()>,
    ) -> Result<()> {
        if !self.touched.get() {
            return body();
        }
        let mut bank = self.banks[rank].borrow_mut();
        let lib = stream.device.library;
        let _device = stream.device.enter()?;
        if let Some(raw) = bank.cached_launch(&key).map(|e| e.raw) {
            // SAFETY: key binds every host-dependent launch scalar. The bank and operand arenas survive queued work.
            return unsafe { decode_graph::launch(lib, raw, stream.raw, bank.launch_tally()) };
        }
        let Some(mut ticket) = bank.cache_ticket(&key, false, None) else {
            return body();
        };
        // SAFETY: the scheduler owns the rank stream exclusively. No upload, peer operation or host-state change is recorded.
        if let Err(error) = unsafe { decode_graph::begin_capture(lib, stream.raw, &ticket) } {
            bank.cache_ticket_failed(ticket, &error);
            return body();
        }
        let captured = body();
        // SAFETY: always ends capture on the originating stream, including launch failure.
        let ended = unsafe { decode_graph::end_capture(lib, stream.raw, &mut ticket) };
        if let Err(error) = captured {
            bank.cache_ticket_failed(ticket, ended.as_ref().err().unwrap_or(&error));
            if let Ok((raw, ..)) = ended {
                // SAFETY: failed recording never launched or transferred this executable.
                unsafe {
                    lib.cuda_graph_exec_destroy(raw)?;
                }
            }
            return Err(error);
        }
        let (raw, nodes, width, spans, inspection) = match ended {
            Ok(record) => record,
            Err(error) => {
                bank.cache_ticket_failed(ticket, &error);
                return body();
            }
        };
        // SAFETY: engine teardown drains the rank streams before retiring the banks or their borrowed operands.
        let owner = unsafe { GraphOwner::new(lib, stream.device.id, raw, ())? };
        if nodes < 2 || spans || inspection.is_some() {
            drop(owner);
            drop(ticket);
            return body();
        }
        bank.census_capture_device_key(SITE, stream.device.id, &key, raw);
        bank.cache_commit(key, owner, ticket, nodes as u64, width, spans);
        // SAFETY: the committed executable is retained by the bank and borrows live rank backing.
        unsafe { decode_graph::launch(lib, raw, stream.raw, bank.launch_tally()) }
    }
}
