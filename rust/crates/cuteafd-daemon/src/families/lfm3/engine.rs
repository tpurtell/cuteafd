//! Private RTX target execution over packed units with one alternating two-slot exchange.
use super::{
    batch::Tables,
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
    decode_graph::{
        self,
        census::LaunchCoverage,
        decode_page_stride,
        device::Cycle,
        ROW_BUCKETS,
    },
    memory::{
        device::{Allocation, Device, Stream},
        receipts::{Census, Inventory},
    },
    peer_split::{PeerExchange, RankDevice, DIRECT},
    prefix::view,
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::memory_layout::{Category, Tag};
use cuteafd_ffi::{peer_exchange::PeerPlane, programs::Programs, CuteafdDeviceBuffer as B};
use cuteafd_loader::{
    families::lfm3::{cache::KvFormats, Config},
    placement::planner::{CoordinatorDevices, Lifetime, PhaseOrder},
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

/// TP2 partial-sum receive slots, alternating per reduction. Before a rank
/// pushes into the peer's slot S again, it has waited for the peer's push of
/// slot 1 - S, which the peer queued after its add read slot S. No reverse
/// DIRECT barrier is needed between consecutive reductions.
#[derive(Default)]
struct ReduceSlots(Cell<usize>);

impl ReduceSlots {
    fn next(&self) -> usize {
        let slot = self.0.get();
        self.0.set((slot + 1) % cuteafd_loader::families::lfm3::REDUCE_SLOTS);
        slot
    }
}

pub struct Engine<'a> {
    // Exchange shutdown precedes retirement of streams and buffers referenced by its queues.
    failed: Cell<bool>,
    graphs: Option<Graphs<'a>>,
    exchange: Option<PeerExchange<'a>>,
    reduce_slots: ReduceSlots,
    gathered: Option<Allocation<'a>>,
    logits: Allocation<'a>,
    pub(crate) graph_coverage: LaunchCoverage,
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
                // Alternating two-slot exchange removes the per-reduce DIRECT reverse barrier.
                PeerExchange::new_abortable_sized(
                    library,
                    [rank(0), rank(1)],
                    &cuteafd_loader::families::lfm3::reduce_receive_sizes(cap.rows),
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
            reduce_slots: ReduceSlots::default(),
            gathered,
            logits,
            graph_coverage: LaunchCoverage::new(),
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

    pub(crate) fn mode_label(&self) -> &'static str {
        if self.exchange.is_some() {
            "heads"
        } else {
            "single"
        }
    }

    /// Record every retained weight, workspace, KV, peer-exchange, and logit owner.
    pub(crate) fn inventory(&self, device_ids: &[i32]) -> Result<Census> {
        let devices = CoordinatorDevices::new(device_ids)?;
        let mut weights = Inventory::new(
            devices,
            "lfm3.weights",
            Lifetime::RESIDENT,
            Category::Weights,
            "LFM3 target weights",
        );
        let mut retained = Inventory::new(
            devices,
            "lfm3.retained",
            Lifetime::RESIDENT,
            Category::Workspace,
            "LFM3 retained owners",
        );
        for rank in &self.ranks {
            rank.weights.inventory(&mut weights, rank.index)?;
            rank.work.inventory(&mut retained, rank.index)?;
            rank.cache.inventory(&mut retained, rank.index)?;
        }
        self.logits.inventory(&mut retained, "lfm3.r0.f32-logits")?;
        if let Some(gathered) = &self.gathered {
            gathered.inventory(&mut retained, "lfm3.r0.gathered-logits")?;
        }
        if let Some(x) = &self.exchange {
            for (rank, name, buf) in x.allocation_buffers() {
                retained.device(&format!("lfm3.r{rank}.{name}"), buf)?;
            }
        }
        let mut census = Census::default();
        census.owners(weights.receipts);
        census.owners(retained.receipts);
        census.normalize(PhaseOrder::TARGET_THEN_DRAFT)?;
        Ok(census)
    }

    fn reduce(&self, rows: usize, embedding: bool) -> Result<()> {
        let Some(x) = self.exchange.as_ref() else {
            return Ok(());
        };
        let slot = self.reduce_slots.next();
        let elements = rows * 2048;
        for rank in &self.ranks {
            x.push(rank.index, slot, rank.work.delta.ptr, elements * 2)?;
        }
        for rank in &self.ranks {
            x.wait(rank.index, slot)?;
            let out = if embedding {
                rank.work.hidden
            } else {
                rank.work.norm
            };
            x.add(
                rank.index,
                rank.work.delta.ptr,
                x.recv(rank.index, slot)?,
                out.ptr,
                elements,
            )?;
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

    pub fn enable_graphs(
        &mut self,
        policy: &[cuteafd_loader::placement::graph_reserve::Resolved],
    ) -> Result<()> {
        self.graphs = Graphs::new(&self.ranks, policy)?;
        Ok(())
    }

    /// Capture canonical bucketed decode/verify graphs at startup when `GRAPH_PREWARM=on`.
    /// Under `GRAPH_PREWARM=off`, `sites::startup(false)` returns `None`, skipping startup capture
    /// cleanly so first-touch lazy runtime capture handles live traffic.
    pub fn prewarm_graphs(&self, decode_rows: usize) -> Result<()> {
        if self.graphs.is_none() || decode_rows == 0 {
            return Ok(());
        }
        let Some(_startup) = decode_graph::sites::startup(false) else {
            return Ok(());
        };
        let lead = &self.ranks[0];
        let mut buckets: Vec<usize> = ROW_BUCKETS
            .into_iter()
            .filter(|&b| b <= decode_rows)
            .collect();
        if !buckets.contains(&decode_rows) {
            buckets.push(decode_rows);
            buckets.sort_unstable();
        }
        let make_tables = |bucket: usize, stride: usize| Tables {
            decode: true,
            positions: vec![-1; bucket],
            full_slots: vec![-1; bucket],
            ring_slots: vec![-1; bucket],
            state_slots: vec![-1; bucket],
            first: (0..bucket as i32).collect(),
            step_slots: vec![-1; bucket],
            pages: vec![0; if stride == 0 { 1 } else { bucket * stride }],
            table_stride: stride,
        };
        // Pass 0 runs once eagerly so modules and cuBLAS workspaces settle before capture.
        let warm_tables = make_tables(1, 0);
        let _ = self.verify_and_head_with(
            &warm_tables,
            &[0],
            &[],
            None,
            false,
            0..1,
            1,
            "decode",
            1,
            1,
        )?;
        self.drain()?;

        let min_stride = decode_page_stride(
            1,
            lead.cache.layout.pages,
            lead.work.context.div_ceil(64),
        );
        for &bucket in &buckets {
            let t0 = make_tables(bucket, 0);
            let zeros = vec![0u32; bucket];
            let _ = self.verify_and_head_with(
                &t0,
                &zeros,
                &[],
                Some(Cycle::Decode),
                true,
                0..bucket,
                bucket,
                "decode",
                1,
                bucket,
            )?;
            if bucket > 1 || buckets.len() == 1 {
                let ts = make_tables(bucket, min_stride);
                let _ = self.verify_and_head_with(
                    &ts,
                    &zeros,
                    &[],
                    Some(Cycle::Decode),
                    true,
                    0..bucket,
                    bucket,
                    "decode",
                    1,
                    bucket,
                )?;
            }
        }
        self.drain()?;
        Ok(())
    }

    pub fn forward_mode(
        &self,
        tables: &Tables,
        tokens: &[u32],
        segments: &[UnitSegment],
        cycle: Option<Cycle>,
    ) -> Result<()> {
        let mode = self.mode_label();
        let phase = match cycle {
            Some(Cycle::Verify) => "verify",
            Some(Cycle::Decode) => "decode",
            _ => "prefill",
        };
        let _step = self
            .graph_coverage
            .step(phase, segments.len().max(1), tokens.len());
        self.execute(|| self.forward_inner(tables, tokens, segments, cycle, false, false, mode))
    }

    /// Execute forward and terminal vocabulary head together inside one graph cycle so
    /// the final post-FFN residual (`finish_block(last_layer)`) folds into `Part::Head`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_and_head(
        &self,
        tables: &Tables,
        tokens: &[u32],
        segments: &[UnitSegment],
        head_rows: Range<usize>,
        head_live: usize,
        cycle: Option<Cycle>,
        phase: &'static str,
        requests: usize,
        live_tokens: usize,
    ) -> Result<B> {
        let _step = self.graph_coverage.step(phase, requests, live_tokens);
        self.verify_and_head_with(
            tables,
            tokens,
            segments,
            cycle,
            false,
            head_rows,
            head_live,
            phase,
            requests,
            live_tokens,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_and_head_with(
        &self,
        tables: &Tables,
        tokens: &[u32],
        segments: &[UnitSegment],
        cycle: Option<Cycle>,
        prewarm: bool,
        head_rows: Range<usize>,
        head_live: usize,
        _phase: &'static str,
        _requests: usize,
        _live_tokens: usize,
    ) -> Result<B> {
        let mode = self.mode_label();
        let layers = self.ranks[0].weights.blocks.len();
        ensure!(layers > 0, "LFM3 model has no blocks");
        self.execute(|| {
            if let Some((bank, cycle)) = self.graphs.as_ref().zip(cycle) {
                for r in &self.ranks {
                    r.work.upload(&r.stream, tables, tokens)?;
                }
                let unit = Unit {
                    index: 0,
                    sequence: 0,
                    segments: segments.to_vec(),
                    rows: 0..tokens.len(),
                    layers: 0..layers,
                    slot: 0,
                    barrier: false,
                };
                bank.cycle(&self.ranks, cycle, || {
                    self.run_single_unit(tables, tokens, &unit, Some(bank), true, prewarm, mode)?;
                    self.head_inner(
                        head_rows,
                        head_live,
                        Some(layers - 1),
                        Some(bank),
                        prewarm,
                        mode,
                    )
                })
            } else {
                self.forward_inner(tables, tokens, segments, None, false, false, mode)?;
                self.head_inner(head_rows, head_live, None, None, false, mode)
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_inner(
        &self,
        tables: &Tables,
        tokens: &[u32],
        segments: &[UnitSegment],
        cycle: Option<Cycle>,
        defer_last_finish: bool,
        prewarm: bool,
        mode: &'static str,
    ) -> Result<()> {
        let layers = self.ranks[0].weights.blocks.len();
        let unit_rows = self.ranks[0].work.capacity;
        ensure!(
            tokens.len() == tables.positions.len() && !tokens.is_empty(),
            "LFM3 token/table length mismatch"
        );
        if tokens.len() > unit_rows {
            ensure!(
                cycle.is_none() && segments.len() <= 1,
                "LFM3 multi-unit prefill requires ungraphed single-sequence input"
            );
            let units = prefill_pipeline::sequence_units(tokens.len(), unit_rows, 1, layers)?;
            let mut step = Step {
                engine: self,
                tables,
                unit_tables: None,
                tokens,
                upload_each_unit: true,
                defer_last_finish,
                prewarm,
                graphs: None,
                mode,
            };
            return prefill_pipeline::run_prefill_units(&mut step, &units, 1);
        }
        for r in &self.ranks {
            r.work.upload(&r.stream, tables, tokens)?;
        }
        let unit = Unit {
            index: 0,
            sequence: 0,
            segments: segments.to_vec(),
            rows: 0..tokens.len(),
            layers: 0..layers,
            slot: 0,
            barrier: false,
        };
        if let Some((bank, cycle)) = self.graphs.as_ref().zip(cycle) {
            bank.cycle(&self.ranks, cycle, || {
                self.run_single_unit(tables, tokens, &unit, Some(bank), defer_last_finish, prewarm, mode)
            })
        } else {
            self.run_single_unit(tables, tokens, &unit, None, defer_last_finish, false, mode)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_single_unit(
        &self,
        tables: &Tables,
        tokens: &[u32],
        unit: &Unit,
        graphs: Option<&Graphs<'a>>,
        defer_last_finish: bool,
        prewarm: bool,
        mode: &'static str,
    ) -> Result<()> {
        let run = |bank| {
            let mut step = Step {
                engine: self,
                tables,
                unit_tables: None,
                tokens,
                upload_each_unit: false,
                defer_last_finish,
                prewarm,
                graphs: bank,
                mode,
            };
            prefill_pipeline::run_prefill_units(&mut step, std::slice::from_ref(unit), 1)
        };
        if let Some(bank) = graphs.filter(|_| self.ranks.len() == 1) {
            let rank = &self.ranks[0];
            let key = Key {
                part: Part::Target,
                rows: tokens.len(),
                table_stride: tables.table_stride,
                prev_ffn: defer_last_finish,
            };
            bank.run(
                0,
                &rank.stream,
                key,
                prewarm,
                (&self.graph_coverage, mode, "target"),
                || run(None),
            )
        } else {
            run(graphs)
        }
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
        self.execute(|| self.head_inner(rows, live, None, None, false, self.mode_label()))
    }

    fn head_inner(
        &self,
        rows: Range<usize>,
        live: usize,
        finish_layer: Option<usize>,
        graphs: Option<&Graphs<'a>>,
        prewarm: bool,
        mode: &'static str,
    ) -> Result<B> {
        let lead = &self.ranks[0];
        let count = rows.len();
        let can_graph = rows.start == 0 && live == count;
        let out = view(self.logits.buffer, 0, count * 128000 * 4)?;
        let finish_sum = |rank: &Rank<'a>| {
            if self.exchange.is_some() {
                rank.work.norm
            } else {
                rank.work.delta
            }
        };
        let rank_head = |rank: &Rank<'a>, widen_to_f32: Option<B>| -> Result<()> {
            let logits = match finish_layer {
                Some(last) if can_graph => {
                    rank.finish_block_and_logits(last, count, finish_sum(rank))?
                }
                Some(last) => {
                    rank.finish_block(last, live, finish_sum(rank))?;
                    rank.logits(rows.clone(), live)?
                }
                None => rank.logits(rows.clone(), live)?,
            };
            if let Some(f32_out) = widen_to_f32 {
                // SAFETY: logits writes count * 128000 BF16 values on lead before widening on the same stream.
                rank.stream.device.run(|| unsafe {
                    rank.stream.device.library.load_widen_bf16_f32(
                        logits.ptr,
                        f32_out.ptr,
                        count * 128000,
                        rank.stream.raw,
                    )
                })?;
            }
            Ok(())
        };

        if let Some(x) = &self.exchange {
            for rank in &self.ranks {
                let work = || rank_head(rank, None);
                if let Some(bank) = graphs.filter(|_| can_graph) {
                    let key = Key {
                        part: Part::Head,
                        rows: count,
                        table_stride: 0,
                        prev_ffn: finish_layer.is_some(),
                    };
                    bank.run(
                        rank.index,
                        &rank.stream,
                        key,
                        prewarm,
                        (&self.graph_coverage, mode, "head"),
                        work,
                    )?;
                } else {
                    work()?;
                }
            }
            let stripe = 64000 * 2;
            let source = view(lead.work.logits, 0, count * stripe)?;
            let peer = view(self.ranks[1].work.logits, 0, count * stripe)?;
            let library = lead.stream.device.library;
            let stream = lead.stream.raw;
            let gathered = view(
                self.gathered
                    .as_ref()
                    .context("LFM3 lacks gathered logits")?
                    .buffer,
                0,
                count * 128000 * 2,
            )?;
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
            // SAFETY: the gathered stripes completed before widening on the lead stream.
            lead.stream.device.run(|| unsafe {
                library.load_widen_bf16_f32(gathered.ptr, out.ptr, count * 128000, stream)
            })?;
            // In TP2 the next remote head must not replace its stripe before the widening is complete.
            x.signal(0, DIRECT)?;
            x.wait(1, DIRECT)?;
            Ok(out)
        } else {
            let work = || rank_head(lead, Some(out));
            if let Some(bank) = graphs.filter(|_| can_graph) {
                let key = Key {
                    part: Part::Head,
                    rows: count,
                    table_stride: 0,
                    prev_ffn: finish_layer.is_some(),
                };
                bank.run(
                    0,
                    &lead.stream,
                    key,
                    prewarm,
                    (&self.graph_coverage, mode, "head"),
                    work,
                )?;
            } else {
                work()?;
            }
            Ok(out)
        }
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
    unit_tables: Option<Tables>,
    tokens: &'e [u32],
    upload_each_unit: bool,
    defer_last_finish: bool,
    prewarm: bool,
    graphs: Option<&'e Graphs<'a>>,
    mode: &'static str,
}

impl Step<'_, '_> {
    fn active_tables(&self) -> &Tables {
        self.unit_tables.as_ref().unwrap_or(self.tables)
    }
}

impl PrefillHooks for Step<'_, '_> {
    type Ticket = std::convert::Infallible;
    fn route(&self, _: usize) -> FfnRoute {
        FfnRoute::Local
    }
    fn begin_unit(&mut self, unit: &Unit) -> Result<()> {
        if self.upload_each_unit {
            let sliced = self.tables.slice(unit.rows.clone())?;
            let unit_tokens = &self.tokens[unit.rows.clone()];
            for rank in &self.engine.ranks {
                rank.work.upload(&rank.stream, &sliced, unit_tokens)?;
            }
            self.unit_tables = Some(sliced);
        }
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
        let e = self.engine;
        let rows = unit.rows.len();
        let prev_ffn = layer > unit.layers.start;
        let tables = self.active_tables();
        for rank in &e.ranks {
            let sum = if e.exchange.is_some() {
                rank.work.norm
            } else {
                rank.work.delta
            };
            let work = || rank.operator_partial(layer, tables, prev_ffn.then_some(sum));
            if let Some(bank) = self.graphs {
                let full = matches!(
                    rank.weights.blocks[layer].operator,
                    super::weights::Operator::Gqa { sliding: false, .. }
                );
                let stride = if full { tables.table_stride } else { 0 };
                bank.run(
                    rank.index,
                    &rank.stream,
                    Key {
                        part: Part::Operator(layer),
                        rows,
                        table_stride: stride,
                        prev_ffn,
                    },
                    self.prewarm,
                    (&e.graph_coverage, self.mode, "operator"),
                    work,
                )?;
            } else {
                work()?;
            }
        }
        e.reduce(rows, false)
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
                        prev_ffn: false,
                    },
                    self.prewarm,
                    (&e.graph_coverage, self.mode, "ffn"),
                    work,
                )?;
            } else {
                work()?;
            }
        }
        e.reduce(rows, false)
    }
    fn send_experts(&mut self, _: usize, _: &Unit) -> Result<Self::Ticket> {
        bail!("LFM3 uses only its resident RTX FFN")
    }
    fn land_experts(&mut self, _: usize, _: &Unit, ticket: Self::Ticket) -> Result<()> {
        match ticket {}
    }
    fn end_unit(&mut self, unit: &Unit) -> Result<()> {
        if self.defer_last_finish || unit.layers.is_empty() {
            return Ok(());
        }
        let e = self.engine;
        let rows = unit.rows.len();
        let last = unit.layers.end - 1;
        let sum = |r: &Rank<'_>| {
            if e.exchange.is_some() {
                r.work.norm
            } else {
                r.work.delta
            }
        };
        for r in &e.ranks {
            r.finish_block(last, rows, sum(r))?;
        }
        Ok(())
    }
    fn commit_unit(&mut self, _: &Unit) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::ReduceSlots;

    /// One queued operation of `Engine::reduce` on a rank's stream.
    #[derive(Clone, Copy)]
    enum Op {
        /// Copy this rank's partial into the peer's receive slot.
        Push(usize),
        /// Block until the peer's next push into this rank's slot lands.
        Wait(usize),
        /// `add` reads this rank's receive slot.
        Read(usize),
    }

    /// The queue order of `count` reductions as `Engine::reduce` issues them:
    /// both pushes, then each rank's wait and add.
    fn reductions(count: usize, mut slot: impl FnMut() -> usize) -> [Vec<Op>; 2] {
        let mut streams = [Vec::new(), Vec::new()];
        for _ in 0..count {
            let slot = slot();
            for stream in &mut streams {
                stream.push(Op::Push(slot));
            }
            for stream in &mut streams {
                stream.extend([Op::Wait(slot), Op::Read(slot)]);
            }
        }
        streams
    }

    /// Every push into a receive slot must happen after the receiver's reads
    /// of the earlier publications in that slot. Happens-before is in-order
    /// streams plus each wait joining its matching push (vector clocks).
    /// Returns the first push that may overwrite a slot the peer still reads.
    fn overwrite(streams: &[Vec<Op>; 2]) -> Option<String> {
        type Clock = [usize; 2];
        let mut at = [0usize; 2];
        let mut clock: [Clock; 2] = [[0; 2]; 2];
        // Per (destination rank, slot): every push clock in publication order.
        let mut pushes: [[Vec<Clock>; 2]; 2] = Default::default();
        let mut waited = [[0usize; 2]; 2];
        // Per (rank, slot): (publication index, clock) of every read.
        let mut reads: [[Vec<(usize, Clock)>; 2]; 2] = Default::default();
        loop {
            let mut progressed = false;
            for rank in 0..2 {
                let Some(&op) = streams[rank].get(at[rank]) else { continue };
                let mut now = clock[rank];
                now[rank] += 1;
                match op {
                    Op::Push(slot) => pushes[1 - rank][slot].push(now),
                    Op::Wait(slot) => {
                        let Some(push) = pushes[rank][slot].get(waited[rank][slot]) else { continue };
                        now = [now[0].max(push[0]), now[1].max(push[1])];
                        waited[rank][slot] += 1;
                    }
                    Op::Read(slot) => {
                        assert!(waited[rank][slot] > 0, "read before any wait");
                        reads[rank][slot].push((waited[rank][slot] - 1, now));
                    }
                }
                clock[rank] = now;
                at[rank] += 1;
                progressed = true;
            }
            if !progressed {
                break;
            }
        }
        assert!(at.iter().zip(streams).all(|(&i, s)| i == s.len()), "reductions deadlock");
        for reader in 0..2 {
            for slot in 0..2 {
                for (index, push) in pushes[reader][slot].iter().enumerate() {
                    if let Some((read, _)) = reads[reader][slot]
                        .iter()
                        .find(|(read, clock)| *read < index && clock[reader] > push[reader])
                    {
                        return Some(format!(
                            "push {index} into rank {reader} slot {slot} races its read of publication {read}"
                        ));
                    }
                }
            }
        }
        None
    }

    #[test]
    fn alternating_reduce_slots_never_overwrite_a_slot_the_peer_still_reads() {
        // Embedding plus operator and FFN reductions of 24 layers, over three steps.
        let count = 3 * (1 + 2 * 24);
        let slots = ReduceSlots::default();
        let streams = reductions(count, || slots.next());
        assert_eq!(overwrite(&streams), None);
        // A single reused slot without the reverse barrier races the peer's add.
        assert!(overwrite(&reductions(count, || 0)).is_some());
    }
}
