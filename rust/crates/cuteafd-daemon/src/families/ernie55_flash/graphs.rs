//! Rank-local target decode sections on the shared bounded ARC controller.
//! Only persistent, already-uploaded operands may be captured; Spark and P2P
//! collectives, CPU metadata staging and prefix publication remain outside.
use crate::shared::{decode_graph::{self, device::{self, Basis, Cycle, Preference, Site},
    GraphBank, GraphOwner}, memory::device::Stream};
use anyhow::{ensure, Result};
use std::{cell::RefCell, collections::HashSet, rc::Rc};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Section {
    HcaProjected,
    MlaProjected,
    MhcPre,
    MhcPost,
    Router,
    Head,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    pub layer: usize,
    pub rows: usize,
    pub section: Section,
    /// HCA and MLA launch with a fixed table stride. Other sections use zero.
    pub table_stride: usize,
    /// Fixed covering selector width for MLA captures, zero otherwise.
    pub scan_width: usize,
}

pub(crate) struct TargetGraphs<'a> {
    bank: RefCell<GraphBank<Key, GraphOwner<'a, ()>>>,
    stream: Rc<Stream<'a>>,
    touched: RefCell<HashSet<Key>>,
    eager: RefCell<HashSet<Key>>,
}

impl<'a> TargetGraphs<'a> {
    pub fn new(stream: Rc<Stream<'a>>) -> Self {
        Self { bank: RefCell::new(GraphBank::with_family("ernie55_flash")),
            stream, touched: RefCell::new(HashSet::new()), eager: RefCell::new(HashSet::new()) }
    }

    pub fn attach(&self, policy: cuteafd_loader::placement::graph_reserve::Resolved) -> Result<()> {
        let d = self.stream.device;
        self.bank.borrow_mut().attach_device(d.library, d.id, policy.bytes, Site {
            name: "ernie55_flash.target_section", cycle: Cycle::Other,
            preference: Preference::Adaptive, bootstrap: 2 << 20, basis: Basis::Bytes,
            spans_devices: false,
        })?;
        device::set_reserve_policy(d.id, policy)
    }

    pub fn cycle(&self, cycle: Cycle) { self.bank.borrow_mut().cache_cycle(cycle); }

    /// Enqueue one section against the admitted ARC controller. First touch
    /// is eager (modules and cuBLAS workspace are initialized before capture).
    ///
    /// # Safety
    /// The enclosing target owner pins all captured buffers until its graph
    /// owner drains and drops. Work enqueues only rank-local operations on the
    /// same stream, with identical pointer identity and scalar geometry for
    /// a given key. No host state or externally visible commit during capture.
    pub unsafe fn run(&self, key: Key, mut work: impl FnMut() -> Result<()>) -> Result<()> {
        ensure!(key.rows > 0 && key.rows <= 64 && key.layer <= 43 &&
            (key.table_stride > 0) == matches!(key.section, Section::HcaProjected | Section::MlaProjected)
            && (key.scan_width > 0) == (key.section == Section::MlaProjected),
            "ERNIE graph section geometry");
        let stream = &self.stream;
        if !self.bank.borrow().cache_attached() || self.eager.borrow().contains(&key)
            || self.touched.borrow_mut().insert(key) {
            return work();
        }
        let cached = self.bank.borrow_mut().cached_launch(&key).map(|g| g.raw);
        if let Some(raw) = cached {
            // SAFETY: caller retains persistent operand identity and stream.
            return stream.device.run(|| unsafe {
                decode_graph::launch(stream.device.library, raw, stream.raw, self.bank.borrow().launch_tally())
            });
        }
        let Some(mut ticket) = self.bank.borrow_mut().cache_ticket(&key, false, None) else {
            return work();
        };
        stream.device.run(|| {
            let lib = stream.device.library;
            // SAFETY: the caller guarantees a rank-local ordered section.
            if let Err(error) = unsafe { decode_graph::begin_capture(lib, stream.raw, &ticket) } {
                self.bank.borrow_mut().cache_ticket_failed(ticket, &error);
                return work();
            }
            let result = work();
            // SAFETY: always end the capture, including a failed launch.
            let captured = unsafe { decode_graph::end_capture(lib, stream.raw, &mut ticket) };
            if let Err(error) = result {
                self.bank.borrow_mut().cache_ticket_failed(ticket, captured.as_ref().err().unwrap_or(&error));
                if let Ok((raw, ..)) = captured {
                    // SAFETY: never launched and exclusively owned.
                    unsafe { lib.cuda_graph_exec_destroy(raw)?; }
                }
                return Err(error);
            }
            let (raw, nodes, width, spans, inspection_error) = match captured {
                Ok(topology) => topology,
                Err(error) => {
                    self.bank.borrow_mut().cache_ticket_failed(ticket, &error);
                    return work();
                }
            };
            // SAFETY: containing target keeps captured allocations alive.
            let graph = unsafe { GraphOwner::new(lib, stream.device.id, raw, ())? };
            if nodes < 2 || spans || inspection_error.is_some() {
                self.eager.borrow_mut().insert(key);
                drop(graph);
                drop(ticket);
                return work();
            }
            self.bank.borrow_mut().cache_commit(key, graph, ticket, nodes as u64, width, spans);
            // SAFETY: the graph was admitted and retained with its live operands.
            unsafe { decode_graph::launch(lib, raw, stream.raw, self.bank.borrow().launch_tally()) }
        })
    }

    pub fn drain(&self) -> Result<()> {
        self.stream.drain()?;
        self.bank.borrow_mut().cache_clear_drained();
        Ok(())
    }
}

impl Drop for TargetGraphs<'_> {
    fn drop(&mut self) {
        decode_graph::fatal_drain(self.drain(), "ERNIE target graph owner teardown");
    }
}
