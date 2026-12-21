//! One bank per rank and lane. Persistent operands and fixed decode width
//! make the same graph valid for ordinary decode and speculative verify.
use crate::shared::{
    decode_graph::{
        self,
        device::{Basis, Cycle, Preference, Site},
        GraphBank, GraphOwner,
    },
    memory::device::Stream,
};
use anyhow::Result;
use std::cell::RefCell;

pub const SITE: &str = "muse_glimmer.text";

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum Key {
    Whole,
    Attention(usize),
    FeedForward(usize),
    Head,
}

pub struct Graphs<'a>(pub RefCell<GraphBank<Key, GraphOwner<'a, ()>>>);

impl<'a> Graphs<'a> {
    pub fn new(stream: &Stream<'a>, reserve: u64) -> Result<Self> {
        let mut bank = GraphBank::with_family("muse_glimmer");
        bank.attach_device(
            stream.device.library,
            stream.device.id,
            reserve,
            Site {
                name: SITE,
                cycle: Cycle::Other,
                preference: Preference::Adaptive,
                bootstrap: 2 << 20,
                basis: Basis::Bytes,
                spans_devices: false,
            },
        )?;
        Ok(Self(RefCell::new(bank)))
    }

    pub fn run(
        &self,
        stream: &Stream<'a>,
        cycle: Cycle,
        capture: bool,
        key: Key,
        mut body: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        let mut bank = self.0.borrow_mut();
        bank.cache_cycle(cycle);
        if !capture {
            return body();
        }
        let lib = stream.device.library;
        let raw = if let Some(g) = bank.cached_launch(&key) {
            g.raw
        } else {
            let Some(mut ticket) = bank.cache_ticket(&key, false, None) else {
                return body();
            };
            // SAFETY: only rank-local launches, on this stream with fixed operands.
            let Some((raw, nodes, width, spans, inspection)) =
                (unsafe { decode_graph::capture(lib, stream.raw, &mut ticket, &mut body)? })
            else {
                return body();
            };
            // SAFETY: Rank owns all operands and its stream drains before this bank drops.
            let graph = unsafe { GraphOwner::new(lib, stream.device.id, raw, ())? };
            if nodes < 2 || spans || inspection.is_some() {
                return body();
            }
            bank.census_capture_device_key(SITE, stream.device.id, &key, raw);
            bank.cache_commit(key, graph, ticket, nodes as u64, width, spans);
            raw
        };
        // SAFETY: every replay uses the same stream and the same live operands.
        unsafe { decode_graph::launch(lib, raw, stream.raw, bank.launch_tally()) }
    }
}
