//! Private RTX target execution over packed units with one shared two-rank exchange.
use super::{
    batch::{attention_runs, Tables},
    graphs::{Graphs, Key, Part},
    prefix::Prefix,
    programs::RankPrograms,
    rank::Rank,
    storage::{Cache, CacheLayout},
    weights::Weights,
    workspace::Workspace,
};
use crate::shared::prefill_pipeline::{self, FfnRoute, PrefillHooks, Unit, UnitSegment};
use crate::shared::{
    memory::device::{Allocation, Device, Stream},
    peer_split::{PeerExchange, RankDevice, DIRECT},
    prefix::view,
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::memory_layout::Tag;
use cuteafd_ffi::{peer_exchange::PeerPlane, programs::Programs, CuteafdDeviceBuffer as B};
use cuteafd_loader::{
    families::lfm3::{cache::KvFormats, Config},
    plan::Checkpoint,
};
use std::{cell::Cell, ops::Range, rc::Rc};

pub struct Capacity {
    pub pages: usize,
    pub sequences: usize,
    pub marks: usize,
    pub rows: usize,
    pub head_rows: usize,
    pub context: usize,
}

pub struct Engine<'a> {
    // Exchange shutdown precedes retirement of streams and buffers referenced by its queues.
    failed: Cell<bool>,
    graphs: Option<Graphs<'a>>,
    exchange: Option<PeerExchange<'a>>,
    gathered: Option<Allocation<'a>>,
    logits: Allocation<'a>,
    pub ranks: Vec<Rank<'a>>,
}
impl<'a> Engine<'a> {
    pub fn open(
        programs: &Programs<'a>,
        checkpoint: &Checkpoint,
        devices: &[i32],
        formats: KvFormats,
        cap: &Capacity,
    ) -> Result<Self> {
        let world = devices.len();
        ensure!(
            matches!(world, 1 | 2) && (world == 1 || devices[0] != devices[1]),
            "LFM3 requires one or two distinct RTX devices"
        );
        let library = programs.library();
        let cfg = Config::parse(checkpoint)?;
        ensure!(
            cap.context <= cfg.max_position_embeddings
                && cap.rows > 0
                && cap.sequences > 0
                && cap.sequences <= i32::MAX as usize,
            "invalid LFM3 admitted capacities"
        );
        for &id in devices {
            let gpu = library.cuda_device_info(id)?;
            ensure!(
                gpu.cuda_available != 0
                    && gpu.integrated == 0
                    && (gpu.compute_capability_major, gpu.compute_capability_minor) == (12, 0),
                "LFM3 requires discrete SM120 RTX on every rank"
            );
        }
        if world == 2 {
            ensure!(
                crate::shared::peer_split::probed_device(library, devices[0], Some(devices[1]))?
                    == Some(devices[1]),
                "LFM3 balanced TP2 requires native P2P"
            );
        }
        let mut ranks = Vec::with_capacity(world);
        for (index, &id) in devices.iter().enumerate() {
            let device = Device { library, id };
            let (kernels, scratch) = device
                .run(|| RankPrograms::load(programs, world, formats, cap.rows, cap.context))?;
            let layout =
                CacheLayout::new(&cfg, formats, world, cap.rows, cap.pages, cap.sequences)?;
            let stream = Rc::new(Stream::new(device)?);
            let cache = Rc::new(Cache::new(device, layout, cap.marks)?);
            let weights = Weights::load(device, checkpoint, index, world, &stream)?.target(&cfg)?;
            let work = Workspace::new(
                &stream,
                0,
                world,
                cap.rows,
                cap.context,
                cap.head_rows,
                formats,
                scratch,
            )?;
            let rank = Rank {
                stream,
                cache,
                work,
                weights,
                programs: kernels,
                index,
            };
            rank.initialize_rope(&cfg)?;
            ranks.push(rank);
        }
        let device = ranks[0].stream.device;
        let exchange = if world == 2 {
            let rank = |i: usize| RankDevice {
                device: devices[i],
                stream: ranks[i].stream.raw,
            };
            Some(device.run(|| {
                PeerExchange::new_abortable_sized(
                    library,
                    [rank(0), rank(1)],
                    &[cap.rows * 4096],
                    4096,
                )
            })?)
        } else {
            None
        };
        let bytes = cap
            .head_rows
            .checked_mul(128000)
            .context("LFM3 logit capacity overflow")?;
        let gathered = (world == 2)
            .then(|| Allocation::new(device, bytes * 2, Tag::workspace("lfm3/gathered-logits")))
            .transpose()?;
        let logits = Allocation::new(device, bytes * 4, Tag::workspace("lfm3/f32-logits"))?;
        Ok(Self {
            failed: Cell::new(false),
            graphs: None,
            exchange,
            gathered,
            logits,
            ranks,
        })
    }

    pub fn prefix(&self) -> Result<Prefix<'a>> {
        Prefix::new(
            self.ranks.iter().map(|r| Rc::clone(&r.cache)).collect(),
            self.ranks
                .iter()
                .map(|r| vec![Rc::clone(&r.stream)])
                .collect(),
        )
    }

    fn reduce(&self, rows: usize, embedding: bool) -> Result<()> {
        let Some(x) = self.exchange.as_ref() else {
            return Ok(());
        };
        let elements = rows * 2048;
        for rank in &self.ranks {
            x.push(rank.index, 0, rank.work.delta.ptr, elements * 2)?
        }
        for rank in &self.ranks {
            x.wait(rank.index, 0)?;
            let out = if embedding {
                rank.work.hidden
            } else {
                rank.work.norm
            };
            x.add(
                rank.index,
                rank.work.delta.ptr,
                x.recv(rank.index, 0)?,
                out.ptr,
                elements,
            )?;
            x.signal(rank.index, DIRECT)?;
        }
        // A receive slot may be overwritten only after its remote consumer has finished reading.
        for rank in &self.ranks {
            x.wait(rank.index, DIRECT)?
        }
        Ok(())
    }

    pub fn require_live(&self) -> Result<()> {
        ensure!(!self.failed.get(), "LFM3 execution has terminated");
        if let Some(x) = &self.exchange {
            x.require_live()?;
        }
        Ok(())
    }

    fn execute<T>(&self, work: impl FnOnce() -> Result<T>) -> Result<T> {
        ensure!(!self.failed.get(), "LFM3 execution has already terminated");
        let result = work();
        if result.is_err() {
            self.failed.set(true);
            if let Some(x) = &self.exchange {
                x.publish_abort()?;
            }
            self.drain()?;
        }
        result
    }

    pub fn forward(&self, tables: &Tables, tokens: &[u32], segments: &[UnitSegment]) -> Result<()> {
        self.forward_mode(tables, tokens, segments, None)
    }
    pub fn enable_graphs(
        &mut self,
        policy: &[cuteafd_loader::placement::graph_reserve::Resolved],
    ) -> Result<()> {
        self.graphs = Graphs::new(&self.ranks, policy)?;
        Ok(())
    }
    pub fn forward_mode(
        &self,
        tables: &Tables,
        tokens: &[u32],
        segments: &[UnitSegment],
        cycle: Option<crate::shared::decode_graph::device::Cycle>,
    ) -> Result<()> {
        let unit = Unit {
            index: 0,
            sequence: 0,
            segments: segments.to_vec(),
            rows: 0..tokens.len(),
            layers: 0..self.ranks[0].weights.blocks.len(),
            slot: 0,
            barrier: false,
        };
        self.execute(|| {
            for r in &self.ranks {
                r.work.upload(&r.stream, tables, tokens)?;
            }
            let pipeline = |graphs| {
                let mut step = Step {
                    engine: self,
                    tables,
                    graphs,
                };
                prefill_pipeline::run_prefill_units(&mut step, std::slice::from_ref(&unit), 1)
            };
            let Some((bank, cycle)) = self.graphs.as_ref().zip(cycle) else {
                return pipeline(None);
            };
            bank.cycle(&self.ranks, cycle, || {
                if self.ranks.len() == 1 {
                    let rank = &self.ranks[0];
                    let runs = attention_runs(&tables.positions, rank.work.capacity.max(32))?;
                    let key = Key {
                        part: Part::Target,
                        rows: tokens.len(),
                        table_stride: tables.table_stride,
                        runs,
                    };
                    bank.run(0, &rank.stream, key, || pipeline(None))
                } else {
                    pipeline(Some(bank))
                }
            })
        })
    }

    /// Run the same first-layer W4A4 program and TP reduction as the full target on reference activations.
    pub(super) fn first_ffn(&self, input: &[u8]) -> Result<Vec<u8>> {
        let lead = &self.ranks[0];
        let rows = input.len() / 4096;
        ensure!(
            rows > 0 && rows <= lead.work.capacity && input.len() == rows * 4096,
            "invalid LFM3 qualification input"
        );
        self.execute(|| {
            // The qualification input uses the existing loader's blocking staging window. Complete
            // queued consumers on both ranks before replacing these shared work views.
            self.drain()?;
            for r in &self.ranks {
                r.stream
                    .device
                    .run(|| r.stream.device.library.copy_h2d(r.work.norm, input))?;
            }
            for r in &self.ranks {
                r.ffn(&r.weights.blocks[0], rows)?;
            }
            self.reduce(rows, false)?;
            let sum = if self.exchange.is_some() {
                lead.work.norm
            } else {
                lead.work.delta
            };
            let src = view(sum, 0, input.len())?;
            let mut out = vec![0; input.len()];
            // SAFETY: the lead stream joins the partial sums before this bounded, blocking read.
            lead.stream.device.run(|| unsafe {
                lead.stream
                    .device
                    .library
                    .copy_d2h(&mut out, src, lead.stream.raw)
            })?;
            Ok(out)
        })
    }

    pub fn head(&self, rows: Range<usize>, live: usize) -> Result<B> {
        self.execute(|| self.head_inner(rows, live))
    }

    fn head_inner(&self, rows: Range<usize>, live: usize) -> Result<B> {
        let lead = &self.ranks[0];
        let count = rows.len();
        let source = lead.logits(rows.clone(), live)?;
        let library = lead.stream.device.library;
        let stream = lead.stream.raw;
        let bf16 = if let Some(x) = &self.exchange {
            let peer = self.ranks[1].logits(rows, live)?;
            let gathered = view(
                self.gathered
                    .as_ref()
                    .context("LFM3 lacks gathered logits")?
                    .buffer,
                0,
                count * 128000 * 2,
            )?;
            let stripe = 64000 * 2;
            let plane = |b: B, offset: usize| PeerPlane {
                source: b.ptr,
                destination: gathered.ptr.wrapping_byte_add(offset),
                rows: count as u64,
                row_bytes: stripe as u64,
                source_pitch: stripe as u64,
                destination_pitch: 2 * stripe as u64,
            };
            // SAFETY: each rank writes a disjoint vocabulary stripe of the lead's retained logit arena.
            lead.stream.device.run(|| unsafe {
                library.peer_push_planes(&[plane(source, 0)], None, 0, stream)
            })?;
            x.push_planes(1, DIRECT, &[plane(peer, stripe)])?;
            x.wait(0, DIRECT)?;
            gathered
        } else {
            source
        };
        let out = view(self.logits.buffer, 0, count * 128000 * 4)?;
        // SAFETY: the vocabulary head writes exactly this many BF16 elements; both views
        // reside on the lead and the joined stream orders every producer before the widening.
        lead.stream.device.run(|| unsafe {
            library.load_widen_bf16_f32(bf16.ptr, out.ptr, count * 128000, stream)
        })?;
        // In TP2 the next remote head must not replace its stripe before the widening is complete.
        if let Some(x) = &self.exchange {
            x.signal(0, DIRECT)?;
            x.wait(1, DIRECT)?
        }
        Ok(out)
    }
    pub fn drain(&self) -> Result<()> {
        for r in &self.ranks {
            r.stream.drain()?
        }
        Ok(())
    }
}

/// The target has one local dense lane. Every packed member retains its own
/// page table and state slot throughout the shared unit's layer walk.
struct Step<'e, 'a> {
    engine: &'e Engine<'a>,
    tables: &'e Tables,
    graphs: Option<&'e Graphs<'a>>,
}
impl PrefillHooks for Step<'_, '_> {
    type Ticket = std::convert::Infallible;
    fn route(&self, _: usize) -> FfnRoute {
        FfnRoute::Local
    }
    fn begin_unit(&mut self, unit: &Unit) -> Result<()> {
        let e = self.engine;
        let rows = unit.rows.len();
        for rank in &e.ranks {
            rank.embed(
                rows,
                if e.exchange.is_some() {
                    rank.work.delta
                } else {
                    rank.work.hidden
                },
            )?;
        }
        e.reduce(rows, true)
    }
    fn attention(&mut self, layer: usize, unit: &Unit) -> Result<()> {
        for rank in &self.engine.ranks {
            let work = || rank.operator_partial(layer, self.tables);
            if let Some(bank) = self.graphs {
                let full = matches!(
                    rank.weights.blocks[layer].operator,
                    super::weights::Operator::Gqa { sliding: false, .. }
                );
                let (stride, runs) = if full {
                    (
                        self.tables.table_stride,
                        attention_runs(&self.tables.positions, rank.work.capacity.max(32))?,
                    )
                } else {
                    (0, Vec::new())
                };
                bank.run(
                    rank.index,
                    &rank.stream,
                    Key {
                        part: Part::Operator(layer),
                        rows: unit.rows.len(),
                        table_stride: stride,
                        runs,
                    },
                    work,
                )?;
            } else {
                work()?;
            }
        }
        self.engine.reduce(unit.rows.len(), false)
    }
    fn local_ffn(&mut self, layer: usize, unit: &Unit) -> Result<()> {
        let e = self.engine;
        let rows = unit.rows.len();
        let sum = |r: &Rank<'_>| {
            if e.exchange.is_some() {
                r.work.norm
            } else {
                r.work.delta
            }
        };
        for r in &e.ranks {
            let work = || r.ffn_partial(layer, rows, sum(r));
            if let Some(bank) = self.graphs {
                bank.run(
                    r.index,
                    &r.stream,
                    Key {
                        part: Part::Ffn(layer),
                        rows,
                        table_stride: 0,
                        runs: Vec::new(),
                    },
                    work,
                )?;
            } else {
                work()?;
            }
        }
        e.reduce(rows, false)?;
        for r in &e.ranks {
            r.finish_block(layer, rows, sum(r))?;
        }
        Ok(())
    }
    fn send_experts(&mut self, _: usize, _: &Unit) -> Result<Self::Ticket> {
        bail!("LFM3 uses only its resident RTX FFN")
    }
    fn land_experts(&mut self, _: usize, _: &Unit, ticket: Self::Ticket) -> Result<()> {
        match ticket {}
    }
    fn end_unit(&mut self, _: &Unit) -> Result<()> {
        Ok(())
    }
    fn commit_unit(&mut self, _: &Unit) -> Result<()> {
        Ok(())
    }
}

impl Drop for Engine<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            if let Some(x) = &self.exchange {
                let _ = x.publish_abort();
            }
        }
        crate::shared::decode_graph::fatal_drain(self.drain(), "LFM3 RTX engine");
    }
}
