//! Rank-local decode segments. No peer waits, network dispatch, host table
//! uploads may run inside these captures. Local EXL3 uses device-grouped
//! routes; no host grouping is part of a captured segment.
//! The outer joined cycle observes both ranks through the shared event cache.
use crate::shared::{
    decode_graph::{
        self, GraphBank, GraphOwner,
        device::{Basis, Cycle, EventCycles, Preference, Site},
    },
    memory::device::Device,
};
use anyhow::{Result, ensure};
use cuteafd_loader::placement::graph_reserve::Resolved;
use std::{cell::RefCell, collections::HashSet, ffi::c_void};

const SITE: &str = "ergo.segment";
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Section {
    Attention,
    AttentionResidual,
    Frontend,
    Route,
    LocalExperts,
    Residual,
    Head,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    pub layer: usize,
    pub rows: usize,
    pub table_stride: usize,
    pub section: Section,
}

struct RankGraphs<'a> {
    device: Device<'a>,
    bank: RefCell<GraphBank<Key, GraphOwner<'a, ()>>>,
    // Exact geometries whose native segments proved too small to capture.
    eager: RefCell<HashSet<Key>>,
}
impl<'a> RankGraphs<'a> {
    fn new(device: Device<'a>, reserve: Resolved) -> Result<Self> {
        let mut bank = GraphBank::with_family("ergo");
        bank.attach_device(
            device.library,
            device.id,
            reserve.bytes,
            Site {
                name: SITE,
                cycle: Cycle::Decode,
                preference: Preference::Adaptive,
                bootstrap: 2 << 20,
                basis: Basis::Bytes,
                spans_devices: false,
            },
        )?;
        decode_graph::device::set_reserve_policy(device.id, reserve)?;
        Ok(Self {
            device,
            bank: RefCell::new(bank),
            eager: RefCell::new(HashSet::new()),
        })
    }
    /// # Safety
    /// Only rank-local GPU work, exact persistent captured storage and ordered
    /// metadata. The caller owns the rank workspaces through complete drain.
    unsafe fn run(
        &self,
        key: Key,
        stream: *mut c_void,
        mut segment: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        let raw = self.bank.borrow_mut().cached_launch(&key).map(|g| g.raw);
        if let Some(raw) = raw {
            return unsafe {
                decode_graph::launch(
                    self.device.library,
                    raw,
                    stream,
                    self.bank.borrow().launch_tally(),
                )
            };
        }
        if self.eager.borrow().contains(&key) {
            return segment();
        }
        let Some(mut ticket) = self.bank.borrow_mut().cache_ticket(&key, false, None) else {
            return segment();
        };
        // SAFETY: exact rank-local persistent operands are the caller's contract.
        if let Err(error) =
            unsafe { decode_graph::begin_capture(self.device.library, stream, &ticket) }
        {
            if self.bank.borrow_mut().cache_ticket_failed(ticket, &error) {
                tracing::warn!(%error,"Ergo graph capture declined");
            }
            return segment();
        }
        let captured = segment();
        // SAFETY: always end the stream's capture, including record failure.
        let executable =
            unsafe { decode_graph::end_capture(self.device.library, stream, &mut ticket) };
        if let Err(error) = captured {
            self.bank
                .borrow_mut()
                .cache_ticket_failed(ticket, executable.as_ref().err().unwrap_or(&error));
            if let Ok((raw, ..)) = executable {
                unsafe {
                    self.device.library.cuda_graph_exec_destroy(raw)?;
                }
            }
            return Err(error);
        }
        let (raw, nodes, width, spans, inspection) = match executable {
            Ok(info) => info,
            Err(error) => {
                if self.bank.borrow_mut().cache_ticket_failed(ticket, &error) {
                    tracing::warn!(%error,"Ergo graph instantiation declined");
                }
                return segment();
            }
        };
        // Never install a one-node graph or one whose physical scope could
        // not be established. A second device means the caller violated the
        // rank-local contract; fail closed rather than replay out of order.
        if spans || nodes < 2 || inspection.is_some() {
            unsafe {
                self.device.library.cuda_graph_exec_destroy(raw)?;
            }
            drop(ticket);
            ensure!(!spans, "Ergo rank-local capture includes a peer dependency");
            self.eager.borrow_mut().insert(key);
            return segment();
        }
        decode_graph::census::capture_device_key(
            "ergo",
            "segment",
            self as *const Self as usize,
            self.device.id,
            None,
            &key,
            raw,
        );
        // SAFETY: storage pinned by containing rank owner; drained teardown required.
        let graph = unsafe { GraphOwner::new(self.device.library, self.device.id, raw, ())? };
        self.bank
            .borrow_mut()
            .cache_commit(key, graph, ticket, nodes as u64, width, false);
        unsafe {
            decode_graph::launch(
                self.device.library,
                raw,
                stream,
                self.bank.borrow().launch_tally(),
            )
        }
    }
}

/// Owns one bank per actual rank with one joined cycle event owner. The
/// constructor uses the same resolved graph charges passed by admission; no
/// extra per-family margin, no prewarm trace borrowed from another family.
pub(crate) struct JoinedGraphs<'a> {
    ranks: Vec<RankGraphs<'a>>,
    cycles: EventCycles<'a>,
}
impl<'a> JoinedGraphs<'a> {
    pub(crate) fn new(
        devices: &[Device<'a>],
        streams: &[*mut c_void],
        policies: Vec<Resolved>,
    ) -> Result<Self> {
        ensure!(
            (1..=2).contains(&devices.len())
                && streams.len() == devices.len()
                && policies.len() == devices.len(),
            "Ergo graph rank/stream admission differs"
        );
        let ranks = devices
            .iter()
            .copied()
            .zip(policies)
            .map(|(d, p)| d.run(|| RankGraphs::new(d, p)))
            .collect::<Result<Vec<_>>>()?;
        let owners = devices
            .iter()
            .zip(streams)
            .map(|(d, &s)| (d.id, s))
            .collect::<Vec<_>>();
        let cycles = EventCycles::new(devices[0].library, &owners)?;
        Ok(Self { ranks, cycles })
    }
    /// # Safety
    /// Every bank captures only persistent rank storage and its local stream.
    pub(crate) unsafe fn begin(&mut self, cycle: Cycle) -> Result<()> {
        for rank in &self.ranks {
            rank.bank.borrow_mut().cache_cycle(cycle);
        }
        let ranks = &self.ranks;
        unsafe {
            self.cycles.begin_persistent(|visitor| {
                for rank in ranks {
                    visitor(rank.device.id, SITE, false, &mut *rank.bank.borrow_mut())?;
                }
                Ok(())
            })
        }
    }
    /// # Safety
    /// `segment` has no peer waits/copies, host metadata or varying captured
    /// pointers. Local EXL3 expert sections use native device grouping, not
    /// host-side route scheduling; peer exchange remains outside capture.
    pub(crate) unsafe fn run(
        &self,
        rank: usize,
        key: Key,
        stream: *mut c_void,
        segment: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        let owner = self
            .ranks
            .get(rank)
            .ok_or_else(|| anyhow::anyhow!("Ergo graph rank outside owners"))?;
        owner
            .device
            .run(|| unsafe { owner.run(key, stream, segment) })
    }
    /// # Safety
    /// All rank submissions (including accept/rollback and exchange consumers)
    /// have been queued for this completed round. Events are recorded once.
    pub(crate) unsafe fn complete(&mut self) -> Result<()> {
        for rank in &self.ranks {
            rank.bank.borrow_mut().cache_tick();
        }
        unsafe { self.cycles.complete() }
    }
    pub(crate) fn abandon(&mut self) {
        self.cycles.abandon();
    }
    /// # Safety
    /// Every consumer stream has completed; this is called by terminal pair
    /// teardown before any persistent operand owner is released.
    pub(crate) unsafe fn clear_drained(&mut self) -> Result<()> {
        for rank in &self.ranks {
            rank.device.run(|| {
                rank.bank.borrow_mut().cache_clear_drained();
                Ok(())
            })?;
        }
        Ok(())
    }
}
