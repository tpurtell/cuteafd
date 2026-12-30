//! Runs the launch list, on one GPU or on two. What needs the host, the experts or the drafter goes through [`StepHost`].
use super::{
    bms,
    graphs::Graphs,
    layers::{Buf, Join, Op, Schedule, Shape},
    memory::{self, offset, place, Arena, Extent, Space, UPLOADED},
    owners::Owner,
    pools::{IndexTable, UNIT_PAGES},
    programs::{check_plan, Bound, Commit, CommitGrid, Rank, Route},
    projections::{matrix_shape, Live, Projections},
    tables::{self, Kept, Layout, Span, StepTables},
    weights::Weights,
};
use crate::shared::{
    bms_mla::open_pages::{CardPages, OpenPages},
    bms_seal::{BmsSeal, PrefillSealer},
    decode_graph::sections::warm_with_retry,
    launch_grid::Fp8QuantizeGrid,
    memory::{device::{Allocation, Device, Stream}, weight_arena::DeviceArena, Tag},
    peer_split::{terminal_sequence, PeerExchange, RankDevice, TerminalOwner, DIRECT},
    prefix::view,
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::memory_layout::{arena_class, ArenaTag};
use cuteafd_ffi::{programs::Programs, projected_kda::StateDtype, CuteafdDeviceBuffer as Buffer, DecodeStepHeader, DecodeStepHeaderDeviceRef};
use cuteafd_loader_ling33::families::ling33::{
    cache::{CacheLayout, KdaState, StateLayout, CSA_TAIL_BYTES},
    dense::{DenseCard, DensePrecision},
    launch::Launch,
    programs::StepPrograms,
    step::{pinned_tables, StepLayout},
    Ling33Config,
};
use cuteafd_loader_placement::{placement::{graph_reserve::Resolved, planner::SM120_ALLOCATION_GRANULARITY_BYTES},
    serving_capacity::decode_graph_buckets::{effective_zero_waste_row_buckets, zero_waste_row_bucket}};
use std::{cell::Cell, collections::BTreeSet, ffi::c_void, ops::Range, rc::Rc, time::Instant};

pub use crate::shared::experts::host::Fp8Call as ExpertCall;

/// The parts of a step outside the launch list. All work is ordered on `stream`, that of the GPU.
pub trait StepHost {
    /// Fills `rows` BF16 rows of `hidden`: tokens, and image rows in their places. `wave` is the step's arena.
    fn embed(&mut self, hidden: Buffer, rows: usize, wave: usize, stream: *mut c_void) -> Result<()>;
    fn send(&mut self, call: ExpertCall, stream: *mut c_void) -> Result<()>;
    fn land(&mut self, call: ExpertCall, stream: *mut c_void) -> Result<()>;
    /// Whether both ranks compute routed contributions for this physical layer.
    fn on_card(&self, layer: usize) -> bool;
    /// `hidden` is the complete stream before layer `boundary`. After the last layer `normed` has its rows after the
    /// final norm as well, whose logits the head makes next.
    fn tap(&mut self, boundary: usize, hidden: Buffer, normed: Option<Buffer>, rows: usize, stream: *mut c_void) -> Result<()>;
    /// `input` are the rows after the final norm.
    fn head(&mut self, input: Buffer, rows: usize, stream: *mut c_void) -> Result<()>;
}

/// Records and index keys of the MLA layers that one GPU has, shared with the prefix cache.
#[derive(Clone)]
pub struct Cache<'a> {
    pub layout: CacheLayout,
    records: Rc<Allocation<'a>>,
    keys: Rc<Allocation<'a>>,
    /// For every index page its place in its sequence ([`IndexTable`]).
    logical: Rc<Allocation<'a>>,
    /// BMS records: the rows of the pages that are still open.
    pub open: Option<OpenPages<'a>>,
}

impl<'a> Cache<'a> {
    pub fn new(device: Device<'a>, layout: CacheLayout) -> Result<Self> {
        Self::new_with_dmabuf(device, layout, false)
    }

    /// Allocates MLA KV records, CSA index keys, and logical page map. When `dmabuf` is `true`
    /// (strictly under `KV_TIER=spark|spark-ddr5`), allocates `records` and `keys` with
    /// `Allocation::dmabuf_exportable_exact_raw` (`rounded(logical + DMABUF_AFFINE_OVERALLOC_BYTES)`)
    /// so both pools are 4 KiB-aligned for GPUDirect RDMA while reconciling byte-for-byte with
    /// `Ling33Inputs::dmabuf_kv == true` (`other_bytes == 0`).
    pub fn new_with_dmabuf(device: Device<'a>, layout: CacheLayout, dmabuf: bool) -> Result<Self> {
        // Whole units of the driver, which the plan counts.
        let rounded = |bytes: usize| bytes.next_multiple_of(SM120_ALLOCATION_GRANULARITY_BYTES as usize);
        let logical = (layout.index_history_pages + 1) * 4;
        let (records, keys) = if dmabuf {
            let pad = cuteafd_core::remote_arena::DMABUF_AFFINE_OVERALLOC_BYTES;
            let rec_logical = layout.bytes()?;
            let idx_logical = layout.index_bytes()?;
            let rec_raw = rounded(rec_logical.checked_add(pad).context("Ling-3.3 KV dmabuf raw overflow")?);
            let idx_raw = rounded(idx_logical.checked_add(pad).context("Ling-3.3 CSA index dmabuf raw overflow")?);
            (
                Rc::new(Allocation::dmabuf_exportable_exact_raw(device, rec_logical, rec_raw, Tag::kv("ling33/records"))?),
                Rc::new(Allocation::dmabuf_exportable_exact_raw(device, idx_logical, idx_raw, Tag::kv("ling33/index-keys"))?),
            )
        } else {
            (
                Rc::new(Allocation::new(device, rounded(layout.bytes()?), Tag::kv("ling33/records"))?),
                Rc::new(Allocation::new(device, rounded(layout.index_bytes()?), Tag::kv("ling33/index-keys"))?),
            )
        };
        Ok(Self {
            records,
            keys,
            logical: Rc::new(Allocation::new(device, logical, Tag::kv("ling33/index-pages"))?),
            layout,
            open: None,
        })
    }

    pub fn records(&self) -> Buffer { self.records.buffer }
    pub fn keys(&self) -> Buffer { self.keys.buffer }
    pub fn owners(&self) -> Vec<Rc<Allocation<'a>>> { vec![self.records.clone(), self.keys.clone()] }

    fn local(&self, n: usize) -> Result<usize> {
        self.layout.local_bank(n).with_context(|| format!("GPU {} has no records of Ling-3.3's MLA layer {n}", self.layout.gpu))
    }

    /// The records of the `n`-th MLA layer: history pages and the padding page.
    pub fn bank(&self, n: usize) -> Result<Buffer> {
        let range = self.layout.bank(self.local(n)?);
        view(self.records.buffer, range.start, range.len())
    }

    pub fn index_bank(&self, n: usize) -> Result<Buffer> {
        let range = self.layout.index_bank(self.local(n)?);
        view(self.keys.buffer, range.start, range.len())
    }
}

/// What one GPU keeps of every sequence between steps, and of a step whose rows may still be rejected.
pub struct States<'a> {
    pub layout: StateLayout,
    /// These three are what a sequence goes on from, shared with the prefix cache.
    recurrent: Rc<Allocation<'a>>,
    conv: Rc<Allocation<'a>>,
    tails: Rc<Allocation<'a>>,
    replay: Allocation<'a>,
    index_replay: Allocation<'a>,
}

impl<'a> States<'a> {
    fn new(device: Device<'a>, layout: StateLayout) -> Result<Self> {
        let owner = |bytes: usize, name| Allocation::new(device, bytes.max(16), Tag::kv(name));
        let shared = |bytes: usize, name| owner(bytes, name).map(Rc::new);
        Ok(Self { recurrent: shared(layout.kda_state_bytes()?, "ling33/kda-state")?, conv: shared(layout.kda_conv_bytes()?, "ling33/kda-conv")?,
            tails: shared(layout.tails_bytes()?, "ling33/open-blocks")?, replay: owner(layout.kda_replay_bytes()?, "ling33/kda-replay")?,
            index_replay: owner(layout.index_replay_bytes()?, "ling33/index-replay")?, layout })
    }

    /// The `n`-th of all MLA layers among those of this GPU.
    fn local(&self, cfg: &Ling33Config, n: usize) -> Result<usize> {
        let layer = *cfg.mla_layers().get(n).with_context(|| format!("Ling-3.3 has no MLA layer {n}"))?;
        self.layout.owned_mla_layers.iter().position(|&owned| owned == layer)
            .with_context(|| format!("GPU {} has no open blocks of Ling-3.3's layer {layer}", self.layout.gpu))
    }

    fn part(owner: &Allocation<'a>, range: Range<usize>) -> Result<Buffer> { view(owner.buffer, range.start, range.len()) }

    /// The open blocks of all sequences in one MLA layer.
    fn tails_of(&self, local: usize) -> Result<Buffer> {
        let slots = self.layout.slots;
        Self::part(&self.tails, self.layout.tail(local, 0).start..self.layout.tail(local, slots - 1).end)
    }

    /// All that one sequence goes on from: its recurrent and its convolution state in every KDA layer, and its open block
    /// in every MLA layer of this GPU.
    fn slot(&self, slot: usize) -> Result<Vec<Buffer>> {
        let states = (0..self.layout.kda.layers).flat_map(|layer| [Self::part(&self.recurrent, self.layout.slot(layer, slot)),
            Self::part(&self.conv, self.layout.conv_slot(layer, slot))]);
        states.chain((0..self.layout.mla_layers).map(|local| Self::part(&self.tails, self.layout.tail(local, slot)))).collect()
    }

    /// Recurrent states, convolution tails and open blocks of all sequences, as [`StateLayout`] places them.
    pub fn saved(&self) -> [Rc<Allocation<'a>>; 3] { [self.recurrent.clone(), self.conv.clone(), self.tails.clone()] }

    fn owners(&self, gpu: usize) -> Vec<Owner> {
        [("kda.state", &*self.recurrent), ("kda.conv", &*self.conv), ("csa.tails", &*self.tails), ("kda.replay", &self.replay),
            ("csa.replay", &self.index_replay)].map(|(name, owner)| Owner::device(format!("ling33.r{gpu}.{name}"), owner.raw_buffer())).into()
    }
}

/// A decode step (wave 0) or a prefill unit (wave 1 + its slot), with its tables uploaded. Both GPUs have the same ones.
pub struct Frame {
    wave: usize,
    route: Route,
    pub tables: StepTables,
    /// BMS records: what a prefill unit seals.
    seals: Option<PrefillSealer>,
}

impl Frame {
    pub fn wave(&self) -> usize { self.wave }
}

/// Which receive buffer a join uses. Units overlap, so it is not the layer that decides: between two uses of a buffer lies
/// the join in the other one, which the peer sends only after it has read this one.
#[derive(Debug, Default)]
struct Turns(Cell<usize>);

impl Turns {
    fn next(&self) -> usize { self.0.replace(1 - self.0.get()) }
}

/// Everything on one GPU.
pub struct Gpu<'a> {
    rank: Rank,
    /// BMS records: open pages, and the seals of the full ones.
    pub(super) bms: Option<CardPages<'a>>,
    pub cache: Cache<'a>,
    pub states: States<'a>,
    pub weights: Weights<'a>,
    pub(super) projections: Projections<'a>,
    decode: Bound<'a>,
    prefill: Bound<'a>,
    commit: Commit<'a>,
    step: DeviceArena<'a, arena_class::ReadWrite>,
    waves: Vec<DeviceArena<'a, arena_class::ReadWrite>>,
    scratch: Allocation<'a>,
    turns: Turns,
    /// How many rows of the decode step count.
    live: Live,
    /// The uploaded tables, by the names that the plan gives their pinned copies.
    uploaded: Vec<(String, Buffer)>,
    /// Last: everything above is freed only after its work.
    pub stream: Rc<Stream<'a>>,
}

pub struct Engine<'a> {
    pub cfg: Ling33Config,
    /// Decode steps and prefill units run the same launches.
    pub list: Schedule,
    pub layout: Layout,
    /// Rows of the largest prefill unit.
    pub prefill_rows: usize,
    decode_route: Route,
    /// Two GPUs: what they send each other.
    pub halves: Option<PeerExchange<'a>>,
    /// For every slot the rows that its states, convolution tails and open blocks have taken in. A snapshot of a sequence is
    /// right only where its length is this number.
    state_rows: Rc<[Cell<usize>]>,
    /// The decode steps as CUDA graphs, if the launch runs them so ([`Self::record_graphs`]).
    pub graphs: Option<Graphs<'a>>,
    /// Decode steps since [`Self::take_issued`], and the seconds the host took to queue their tables and launches.
    issued: Cell<(u64, f64)>,
    pub gpus: Vec<Gpu<'a>>,
}

impl Drop for Engine<'_> {
    fn drop(&mut self) {
        // Queued launches still use the buffers.
        if let Err(error) = self.stop(&[], || Ok(())) {
            tracing::error!("Ling-3.3 stream did not drain: {error:#}");
            std::process::abort();
        }
        if let Some(graphs) = &self.graphs { graphs.clear(); }
    }
}

/// What a deployment fixes before the engine starts, all of it from the memory plan.
pub struct Plan<'p> {
    pub precision: DensePrecision,
    pub programs: &'p StepPrograms,
    pub kda_state: KdaState,
    pub decode_rows: usize,
    pub prefill_rows: usize,
    /// Rows whose logits a step or unit keeps.
    pub logit_rows: usize,
    /// Tokens a sequence may have.
    pub context: usize,
}

/// One GPU of the plan, with its weights.
pub struct Part<'a, 'p> {
    pub device: Device<'a>,
    pub weights: Weights<'a>,
    pub card: &'p DenseCard,
    pub step: StepLayout,
    pub cache: CacheLayout,
    pub states: StateLayout,
}

pub(super) fn state_dtype(state: KdaState) -> StateDtype {
    match state { KdaState::F32 => StateDtype::Float32, KdaState::Bf16 => StateDtype::BFloat16 }
}

impl<'a> Engine<'a> {
    /// The engine of `launch`, with `pages` record pages of every MLA layer and `slots` sequences. `load` gives the dense
    /// weights of each GPU, mounted or pushed. `marks` only sizes the plan's states; the prefix cache holds them.
    pub fn open(programs: &'a Programs<'a>, devices: &[Device<'a>], launch: &Launch, pages: usize, slots: usize, marks: usize, taps: &[usize],
        load: impl FnMut(usize, Device<'a>, &DenseCard) -> Result<Weights<'a>>) -> Result<Self> {
        Self::open_with_dmabuf(programs, devices, launch, pages, slots, marks, taps, false, load)
    }

    /// As [`Self::open`], allocating 4 KiB-aligned dma-buf exportable MLA KV + CSA index pools when
    /// `dmabuf_kv` is `true` (strictly under `KV_TIER=spark|spark-ddr5`).
    #[allow(clippy::too_many_arguments)]
    pub fn open_with_dmabuf(programs: &'a Programs<'a>, devices: &[Device<'a>], launch: &Launch, pages: usize, slots: usize, marks: usize, taps: &[usize],
        dmabuf_kv: bool, mut load: impl FnMut(usize, Device<'a>, &DenseCard) -> Result<Weights<'a>>) -> Result<Self> {
        let (cfg, shape, gpus) = (&launch.catalog.cfg, &launch.shape, launch.shape.gpus);
        ensure!(devices.len() == gpus, "Ling-3.3 was planned for {gpus} GPUs, not {}", devices.len());
        // `programs` has the variants for one kind of card.
        let sms = devices.iter().map(|device| device.run(|| device.library.sm_count())).collect::<Result<Vec<_>>>()?;
        ensure!(sms.iter().all(|&sm| sm == sms[0]), "Ling-3.3 runs on two GPUs of the same kind, not with {sms:?} SMs");
        let parts = devices.iter().zip(&launch.dense.cards).enumerate().map(|(gpu, (&device, card))| {
            Ok(Part { device, weights: load(gpu, device, card)?, card, step: launch.step_layout(gpu)?,
                cache: CacheLayout::new(cfg, gpus, shape.owners, gpu, launch.kv_cache, pages, slots)?, states: launch.state_layout(gpu, slots, marks)? })
        }).collect::<Result<_>>()?;
        let plan = Plan { precision: launch.precision, programs: &launch.steps, kda_state: launch.kda_state, decode_rows: shape.decode_rows,
            prefill_rows: shape.prefill_rows, logit_rows: shape.logit_rows(), context: shape.context };
        Self::new_with_dmabuf(programs, cfg.clone(), parts, plan, taps, dmabuf_kv)
    }

    pub fn new(programs: &'a Programs<'a>, cfg: Ling33Config, parts: Vec<Part<'a, '_>>, plan: Plan<'_>, taps: &[usize]) -> Result<Self> {
        Self::new_with_dmabuf(programs, cfg, parts, plan, taps, false)
    }

    pub fn new_with_dmabuf(programs: &'a Programs<'a>, cfg: Ling33Config, parts: Vec<Part<'a, '_>>, plan: Plan<'_>, taps: &[usize], dmabuf_kv: bool) -> Result<Self> {
        let gpus = parts.len();
        ensure!(matches!(gpus, 1 | 2), "Ling-3.3 on {gpus} GPUs");
        let decode_route = Route::decode(plan.decode_rows)?;
        let list = Schedule::over(&cfg, gpus, parts[0].cache.owners, taps, parts[0].cache.kv_cache);
        let rows = plan.decode_rows.max(plan.prefill_rows);
        let cache = &parts[0].cache;
        let state_rows = (0..parts[0].states.slots).map(|_| Cell::new(0)).collect();
        ensure!(parts.iter().all(|part| (part.cache.history_pages, part.cache.index_history_pages) == (cache.history_pages, cache.index_history_pages)),
            "Ling-3.3's GPUs have different numbers of pages");
        ensure!(parts.iter().all(|part| (part.cache.owners, part.states.owners) == (cache.owners, cache.owners)),
            "Ling-3.3's GPUs do not agree on who has which MLA layer");
        // A unit of the prefix cache is four record pages and the index page with its number.
        ensure!(cache.history_pages % UNIT_PAGES == 0 && cache.history_pages / UNIT_PAGES <= cache.index_history_pages,
            "Ling-3.3's {} record pages and {} index pages are no whole units", cache.history_pages, cache.index_history_pages);
        let layout = Layout { history_pages: cache.history_pages, index_pages: cache.index_history_pages, context: plan.context,
            decode_rows: plan.decode_rows };
        let gpus = parts.into_iter().enumerate().map(|(gpu, part)| {
            let rank = Rank { gpus, gpu, kv: part.cache.kv_cache, state: state_dtype(plan.kda_state) };
            Gpu::new(programs, &cfg, &list, rank, decode_route, part, &plan, rows, dmabuf_kv)
        }).collect::<Result<Vec<_>>>()?;
        let halves = (gpus.len() == 2).then(|| {
            let library = gpus[0].stream.device.library;
            // The halves go over in BF16, those of FP8 matrices in FP32.
            let row = cfg.hidden * if gpus.iter().any(|gpu| gpu.weights.has_fp8_halves()) { 4 } else { 2 };
            PeerExchange::new_abortable(library, [gpus[0].rank_device(), gpus[1].rank_device()], 2, rows * row, plan.decode_rows * row)
        }).transpose()?;
        Ok(Self { cfg, list, layout, prefill_rows: plan.prefill_rows, decode_route, halves, state_rows, graphs: None, issued: Default::default(), gpus })
    }

    /// Everything allocated for it.
    pub fn owners(&self) -> Result<Vec<Owner>> {
        let mut out = Vec::new();
        for gpu in &self.gpus {
            let n = gpu.rank.gpu;
            out.extend(std::iter::once(&gpu.step).chain(&gpu.waves).map(|arena| Owner::device(arena.layout().id(), arena.allocation().raw_buffer())));
            out.extend([("kv", &*gpu.cache.records), ("index", &*gpu.cache.keys), ("index_pages", &*gpu.cache.logical)]
                .map(|(name, owner)| Owner::device(format!("ling33.cache.{n}.{name}"), owner.raw_buffer())));
            out.extend(gpu.states.owners(n));
            out.push(Owner::device(format!("ling33.scratch.{n}"), gpu.scratch.raw_buffer()));
            let backing = gpu.weights.backing()?;
            out.push(Owner::device(backing.id, backing.buffer));
            out.extend(gpu.projections.owners(n));
            let pinned = |id: String, table: Buffer| {
                let copy = gpu.stream.device.library.ordered_h2d_staging_buffer(table, gpu.stream.raw)?.with_context(|| format!("no pinned copy {id}"))?;
                Ok(Owner { id, card: None, address: copy.ptr as u64, bytes: copy.bytes as u64 })
            };
            for (id, table) in &gpu.uploaded { out.push(pinned(id.clone(), *table)?); }
            if let Some(bms) = &gpu.bms { out.extend(bms.owners(n, pinned)?); }
        }
        if let Some(halves) = &self.halves {
            out.extend(halves.allocation_buffers().into_iter().map(|(n, name, buffer)|
                Owner::device(format!("ling33.peer.{n}.{}", name.trim_start_matches("peer.")), buffer)));
        }
        Ok(out)
    }

    /// GPU 0, which has the embedding and the head.
    pub fn lead(&self) -> &Gpu<'a> { &self.gpus[0] }

    /// The table of index pages that fits this engine's caches.
    pub fn index_table(&self) -> Result<IndexTable> { IndexTable::new(self.layout.units(), self.layout.index_pages + 1) }

    /// The engine's count of the rows in every slot's states, shared with the prefix cache, which sets it with a restore.
    pub fn state_rows(&self) -> Rc<[Cell<usize>]> { self.state_rows.clone() }

    /// Prefill units that may be in flight.
    pub fn waves(&self) -> usize { self.lead().waves.len() - 1 }

    pub fn drain(&self) -> Result<()> { self.gpus.iter().try_for_each(Gpu::drain) }

    /// Waits for all work, for good. On two GPUs one may wait for what the other never got to send, here or in one of
    /// `others`; this releases it, and nothing can be exchanged afterwards. `quiesce` does the same for the Sparks.
    pub fn stop(&self, others: &[&dyn TerminalOwner], quiesce: impl FnOnce() -> Result<()>) -> Result<()> {
        self.lead().stream.device.run(|| {
            let halves = self.halves.iter().map(|halves| halves as &dyn TerminalOwner);
            let owners = halves.chain(others.iter().copied()).collect::<Vec<_>>();
            terminal_sequence(&owners, quiesce, || self.drain())
        })
    }

    /// FP32 rows over the vocabulary.
    pub fn logits(&self) -> Result<Buffer> { named(&self.lead().step, "logits") }

    /// The rows that a decode step of `rows` rows launches.
    pub fn bucket(&self, rows: usize) -> usize {
        // The programs that write and read BMS records do not know of rows that do not count.
        if self.lead().rank.kv.is_bms() { rows } else { zero_waste_row_bucket(rows, self.layout.decode_rows) }
    }

    /// Runs decode steps as graphs from now on, with `reserves` of the plan by GPU; the layers `on_cards` have their experts
    /// there. Unless that is turned off, every graph of every bucket is made now, so that no request waits for one. Rows that may
    /// be rejected come with a drafter, whose backend makes their graphs right after these ([`Self::warm_buckets`], #1396).
    pub fn record_graphs(&mut self, reserves: &[Resolved], on_cards: &BTreeSet<usize>) -> Result<()> {
        ensure!(!self.lead().rank.kv.is_bms(), "Ling-3.3 decodes without graphs with {} KV: DECODE_GRAPHS=off", self.lead().rank.kv);
        ensure!(self.graphs.is_none() && reserves.len() == self.gpus.len(), "graphs for {} GPUs, or twice", reserves.len());
        self.graphs = Some(Graphs::new(self.gpus.iter().map(|gpu| &*gpu.stream), reserves, &self.list, on_cards)?);
        if crate::shared::decode_graph::prewarm_enabled() { self.warm_buckets(false)?; }
        Ok(())
    }

    /// Makes the graphs of every bucket, for steps whose rows are final or, with `spec`, may be rejected. A bucket that the
    /// reserve has no room for is named in the log, and its sections run as single launches.
    pub fn warm_buckets(&self, spec: bool) -> Result<()> {
        let graphs = self.graphs.as_ref().context("Ling-3.3 records no graphs")?;
        let buckets = effective_zero_waste_row_buckets(self.layout.decode_rows);
        graphs.prewarm(|| warm_with_retry(buckets, |rows| self.warm(graphs, rows, spec), |rows| {
            tracing::warn!(rows, spec, held = ?graphs.held(), "Ling-3.3's graph reserve has no room for every graph of this bucket: its \
                other sections run as single launches, at the same results. GPU_GRAPH_RESERVE sets a larger reserve, DECODE_GRAPHS=off runs \
                every step without graphs");
        }))
    }

    /// Logs what the graphs are and how many the reserve holds, by GPU: the count that a card's measured reserve is read
    /// against. `spec`: the graphs of rows that may be rejected were asked for too.
    pub fn log_graphs(&self, spec: bool) -> Result<()> {
        let graphs = self.graphs.as_ref().context("Ling-3.3 records no graphs")?;
        let (buckets, held) = (effective_zero_waste_row_buckets(self.layout.decode_rows).len(), graphs.held());
        for gpu in &self.gpus {
            let census = super::graphs::census(&graphs.sections, gpu.rank.gpu);
            tracing::info!(gpu = gpu.rank.gpu, buckets, graphs = census.graphs, launches = census.launches, spec_graphs = census.spec_graphs,
                spec_launches = census.spec_launches, spec, held = held[gpu.rank.gpu], "Ling-3.3's decode graphs of one bucket, and all that are held");
        }
        Ok(())
    }

    /// Makes the graphs of the bucket `rows`, without running anything. False: some were deferred.
    fn warm(&self, graphs: &Graphs<'a>, rows: usize, spec: bool) -> Result<bool> {
        // The card says how many rows count, as before a step: all of the bucket. The next step says it anew.
        self.count_rows(rows, rows)?;
        // No graph holds a launch that takes the widths of the tables.
        let frame = Frame { wave: 0, route: self.decode_route, tables: StepTables::extents(rows, self.layout.strides(1), spec), seals: None };
        let mut complete = true;
        graphs.cycle(|| {
            for section in &graphs.sections {
                for gpu in &self.gpus {
                    complete &= graphs.warm(gpu.rank.gpu, &gpu.stream, section, &frame.tables.whole(), || self.section(gpu, &frame, &section.ops))?;
                }
            }
            Ok(())
        })?;
        Ok(complete)
    }

    /// Runs `start`, the steps before the first request, without counting them as a request's.
    pub fn at_start<T>(&self, start: impl FnOnce() -> Result<T>) -> Result<T> {
        let done = match &self.graphs {
            None => start(),
            Some(graphs) => {
                graphs.starting.set(true);
                let done = graphs.prewarm(start);
                graphs.starting.set(false);
                done
            }
        };
        self.issued.take();
        done
    }

    /// Decode steps since the last call, and the seconds the host took to queue them: tables, launches and graphs, not the wait
    /// for the cards. Against the time of the steps it says how much of a step the cards wait for the host.
    pub fn take_issued(&self) -> (u64, f64) { self.issued.take() }

    fn issue<T>(&self, steps: u64, work: impl FnOnce() -> Result<T>) -> Result<T> {
        let start = Instant::now();
        let done = work();
        let (count, seconds) = self.issued.get();
        self.issued.set((count + steps, seconds + start.elapsed().as_secs_f64()));
        done
    }

    /// Tells every GPU that `live` rows of the next step's `bucket` count.
    fn count_rows(&self, live: usize, bucket: usize) -> Result<()> {
        // Of all rows, then of those from the 64th on, as a step of its own.
        let whole = DecodeStepHeader::new(live, bucket, false)?;
        let rest = DecodeStepHeader { live_rows: whole.stripe2_live_rows, bucket_rows: whole.bucket_rows, ..Default::default() };
        let headers = [*whole.as_bytes(), *rest.as_bytes()].concat();
        self.gpus.iter().try_for_each(|gpu| gpu.upload(gpu.live.all.buffer(), &headers))
    }

    /// Uploads the tables of a decode step. `spec`: its rows may be rejected, and [`Self::commit`] says which are not.
    pub fn begin_decode(&self, pool: &IndexTable, spans: &[Span<'_>], spec: bool) -> Result<Frame> {
        let live = spans.iter().map(|span| span.rows).sum::<usize>();
        ensure!((1..=self.layout.decode_rows).contains(&live), "Ling-3.3 decode step of {live} rows, planned for {}", self.layout.decode_rows);
        let bucket = self.bucket(live);
        self.issue(0, || {
            self.count_rows(live, bucket)?;
            self.open_slots(true, || bms::step(spans))?;
            // Rows that may be rejected change no state before `commit`.
            self.begin(pool, Frame { wave: 0, route: self.decode_route, tables: StepTables::decode(&self.layout, spans, bucket, spec)?, seals: None }, spans, !spec)
        })
    }

    /// With BMS records, tells every GPU in whose open page each row of the next step goes.
    fn open_slots(&self, decode: bool, slots: impl FnOnce() -> Result<Vec<i32>>) -> Result<()> {
        // Both GPUs have the open pages of the same requests.
        if self.lead().bms.is_none() { return Ok(()); }
        let slots = slots()?;
        self.gpus.iter().try_for_each(|gpu| gpu.upload(gpu.bms()?.slots(decode)?, bytes(&slots)))
    }

    /// Uploads the tables of the prefill unit in flight slot `slot`. `ends`: where the call ends for each of `spans`.
    pub fn begin_prefill(&self, slot: usize, pool: &IndexTable, spans: &[Span<'_>], ends: &[usize]) -> Result<Frame> {
        ensure!(spans.iter().map(|span| span.rows).sum::<usize>() <= self.prefill_rows, "Ling-3.3 prefill unit of more than {} rows", self.prefill_rows);
        let seals = self.lead().bms.as_ref().map(|_| {
            let (slots, seals) = bms::unit(spans, ends)?;
            self.open_slots(false, || Ok(slots))?;
            Ok::<_, anyhow::Error>(seals)
        }).transpose()?;
        self.begin(pool, Frame { wave: 1 + slot, route: Route::Prefill, tables: StepTables::prefill(&self.layout, spans)?, seals }, spans, true)
    }

    /// `last`: the rows of `spans` are final, and the states have them once the step has run.
    fn begin(&self, pool: &IndexTable, frame: Frame, spans: &[Span<'_>], last: bool) -> Result<Frame> {
        let tables = &frame.tables;
        ensure!(tables.sequences.len() <= self.lead().states.layout.slots, "Ling-3.3 step of {} sequences", tables.sequences.len());
        for gpu in &self.gpus {
            for buf in UPLOADED {
                gpu.write(frame.wave, buf, match buf {
                    Buf::Positions3d => bytes(&tables.positions_3d),
                    Buf::SeqPositions => bytes(&tables.seq_positions),
                    Buf::KvSlots => bytes(&tables.kv_slots),
                    Buf::PoolSlots => bytes(&tables.pool_slots),
                    Buf::KdaSlots => bytes(&tables.kda_slots),
                    Buf::SeqFirst => bytes(&tables.seq_first),
                    Buf::PageTable => bytes(&tables.page_table),
                    Buf::PoolTable => bytes(&tables.pool_table),
                    Buf::PoolLengths => bytes(&tables.pool_lengths),
                    other => bail!("{other:?} is no table of a step"),
                })?;
            }
            if let Some(logical) = pool.changed() { gpu.upload(gpu.cache.logical.buffer, bytes(logical))?; }
            for &slot in &tables.fresh { gpu.zero(&gpu.states.slot(slot)?)?; }
        }
        pool.uploaded();
        for &slot in &tables.fresh { self.state_rows[slot].set(0); }
        if last {
            for span in spans { self.state_rows[span.slot].set(self.state_rows[span.slot].get() + span.rows); }
        }
        Ok(frame)
    }

    /// Makes the accepted rows of the last decode step final, whose `rows` rows could be rejected: recurrent states,
    /// convolution states and open blocks of every sequence that goes on.
    pub fn commit(&self, kept: &[Kept], rows: usize) -> Result<()> {
        let table = tables::commit(kept, rows)?;
        let sequences = table.len() / 3;
        if sequences == 0 { return Ok(()); }
        for gpu in &self.gpus {
            let on_card = gpu.wave_buffer(0, "tables")?;
            ensure!(table.len() * 4 <= on_card.bytes, "Ling-3.3 commit of {sequences} sequences, planned for {}", on_card.bytes / 12);
            gpu.upload(on_card, bytes(&table))?;
            let states = &gpu.states;
            let grid = CommitGrid { sequences, kda_layers: states.layout.kda.layers, slots: states.layout.slots, mla_layers: states.layout.mla_layers };
            let pointers = [states.recurrent.buffer, states.conv.buffer, states.replay.buffer, on_card, states.tails.buffer, states.index_replay.buffer]
                .map(|buffer| buffer.ptr);
            // SAFETY: the states of this GPU for `grid`, which live until `Drop` has drained the stream; the step is queued.
            gpu.stream.device.run(|| unsafe { gpu.commit.launch(pointers, grid, gpu.stream.raw) })
                .with_context(|| format!("Ling-3.3 commit on GPU {}", gpu.rank.gpu))?;
        }
        for (seq, rows) in kept.iter().filter_map(|seq| Some((seq, seq.kept?))) {
            self.state_rows[seq.slot].set(self.state_rows[seq.slot].get() + rows);
        }
        Ok(())
    }

    /// Whether the records are BMS pages, which are sealed when they are full.
    pub fn bms_pages(&self) -> bool { self.lead().bms.is_some() }

    /// Seals the pages that accepted rows have completed, in all MLA layers of every GPU.
    pub fn seal_committed(&self, seals: &[BmsSeal]) -> Result<()> { self.gpus.iter().try_for_each(|gpu| gpu.bms()?.seal_committed(0, seals)) }

    /// Queues the launches `ops` of a step or unit, on both GPUs. A whole decode step runs as graphs, if there are any.
    pub fn run(&self, frame: &Frame, ops: Range<usize>, host: &mut dyn StepHost) -> Result<()> {
        let step = frame.route != Route::Prefill && ops == (0..self.list.ops.len());
        let Some(graphs) = self.graphs.as_ref().filter(|graphs| step && !graphs.paused.get())
            else { return self.issue(u64::from(step), || self.eager(frame, ops, host)) };
        ensure!(graphs.cut_from == self.list.ops.len(), "Ling-3.3's launch list changed after its graphs were cut; a dump of every layer runs \
            with DECODE_GRAPHS=off");
        let shape = frame.tables.whole();
        graphs.count_as(shape.spec);
        self.issue(1, || graphs.cycle(|| {
            let mut at = ops.start;
            for section in &graphs.sections {
                self.eager(frame, at..section.ops.start, host)?;
                for gpu in &self.gpus {
                    graphs.run(gpu.rank.gpu, &gpu.stream, section, &shape, || self.section(gpu, frame, &section.ops))
                        .with_context(|| format!("Ling-3.3 launches {:?} on GPU {}", section.ops, gpu.rank.gpu))?;
                }
                at = section.ops.end;
            }
            self.eager(frame, at..ops.end, host)
        }))
    }

    /// The launches `ops` on one GPU, none of which needs anyone else. A send in between is of experts on the cards, which
    /// launches nothing.
    fn section(&self, gpu: &Gpu<'a>, frame: &Frame, ops: &Range<usize>) -> Result<()> {
        gpu.stream.device.run(|| ops.clone().filter(|&at| self.list.runs_on(at, gpu.rank.gpu) && !self.list.ops[at].joins())
            .try_for_each(|at| self.local(gpu, frame, &self.list.ops[at])))
    }

    fn eager(&self, frame: &Frame, ops: Range<usize>, host: &mut dyn StepHost) -> Result<()> {
        for at in ops {
            let op = &self.list.ops[at];
            for gpu in self.gpus.iter().filter(|gpu| self.list.runs_on(at, gpu.rank.gpu)) {
                gpu.stream.device.run(|| self.launch(gpu, frame, op, host))
                    .with_context(|| format!("Ling-3.3 launch {at} on GPU {}: {op:?}", gpu.rank.gpu))?;
            }
        }
        Ok(())
    }

    fn launch(&self, gpu: &Gpu<'a>, frame: &Frame, op: &Op, host: &mut dyn StepHost) -> Result<()> {
        let (n, stream) = (gpu.rank.gpu, gpu.stream.raw);
        // The host has nothing to do with the padding of a bucket.
        let rows = frame.tables.live;
        let buffer = |buf| self.buffer(n, frame.wave, buf);
        match *op {
            Op::SendExperts { layer } => host.send(self.call(gpu, frame, layer)?, stream),
            Op::LandExperts { layer } => host.land(self.call(gpu, frame, layer)?, stream),
            Op::Embed => host.embed(buffer(Buf::Hidden)?, rows, frame.wave, stream),
            Op::Tap { boundary } => {
                let normed = (boundary == self.cfg.layers).then(|| buffer(Buf::Input)).transpose()?;
                host.tap(boundary, buffer(Buf::Hidden)?, normed, rows, stream)
            }
            Op::Head => host.head(buffer(Buf::Input)?, rows, stream),
            Op::Join { join, output } => {
                let halves = self.halves.as_ref().context("Ling-3.3 exchanges nothing on one GPU")?;
                let turn = gpu.turns.next();
                // On a Spark layer GPU 1's part is already final in this wave's Shared.
                // Its stream orders both the push and local add before the wave can be reused.
                // The experts' parts are BF16. A matrix's are too, or FP32 in the reduction buffer for an FP8 core.
                let (own, value) = match join {
                    Join::Experts { layer } if n == 1 && !host.on_card(layer) => (buffer(Buf::Shared)?, 2),
                    Join::Experts { .. } => (buffer(Buf::Half)?, 2),
                    Join::Matrix { layer, matrix } => gpu.projections.half_of(&gpu.weights, layer, matrix, named(&gpu.step, "reduction")?, buffer(Buf::Half)?)?,
                };
                let values = rows * self.cfg.hidden;
                let own = view(own, 0, values * value)?;
                halves.push(n, turn, own.ptr, own.bytes)?;
                halves.wait(n, turn)?;
                let received = halves.recv_buffer(n, turn)?;
                let parts = if n == 0 { [own, received] } else { [received, own] };
                match join {
                    Join::Experts { .. } => halves.add(n, parts[0].ptr, parts[1].ptr, view(buffer(output)?, 0, values * 2)?.ptr, values),
                    Join::Matrix { layer, matrix } => {
                        let sum = named(&gpu.step, "reduction")?;
                        let shape = matrix_shape(&self.cfg, layer, matrix, self.gpus.len());
                        // SAFETY: the stream wait orders the peer rows, and both buffers live until drain.
                        unsafe { gpu.projections.join(&gpu.weights, shape, layer, matrix, rows, parts, sum, buffer(output)?, stream) }
                    }
                }
            }
            _ => self.local(gpu, frame, op),
        }
    }

    /// What only the GPUs do.
    fn local(&self, gpu: &Gpu<'a>, frame: &Frame, op: &Op) -> Result<()> {
        let (n, gpus) = (gpu.rank.gpu, self.gpus.len());
        let tables = &frame.tables;
        // The GPUs exchange the rows that count; the launches take those of the bucket and the count.
        let (rows, count, stream) = (tables.rows, tables.live, gpu.stream.raw);
        let live = (frame.route != Route::Prefill).then_some(gpu.live);
        let library = gpu.stream.device.library;
        let bound = if frame.route == Route::Prefill { &gpu.prefill } else { &gpu.decode };
        let buffer = |buf| self.buffer(n, frame.wave, buf);
        let shape_of = |layer, matrix| matrix_shape(&self.cfg, layer, matrix, gpus);
        let sum = || if gpus == 2 { named(&gpu.step, "reduction").map(Some) } else { Ok(None) };
        let hidden = count * self.cfg.hidden * 2;
        match *op {
            Op::Program { .. } => {
                let launch = |shape: &Shape| {
                    let address = |buf| Ok(view(buffer(buf)?, offset(&self.cfg, buf, shape, gpus), 1)?.ptr);
                    // SAFETY: the buffers hold the rows of the largest step on this device, and `Drop` drains first.
                    unsafe { bound.launch(op, shape, address, live.map(|live| live.all.live_rows_ptr()), stream) }
                };
                if op.per_sequence() { tables.sequences.iter().try_for_each(launch) } else { launch(&tables.whole()) }
            }
            Op::Project { layer, matrix, input, output } => {
                // SAFETY: as above; the list never gives a matrix the same buffer for both.
                unsafe { gpu.projections.launch(&gpu.weights, shape_of(layer, matrix), layer, matrix, live, rows, buffer(input)?, sum()?,
                    buffer(output)?, stream) }
            }
            Op::ProjectStack { layer, ref matrices, input, ref outputs } => {
                let outputs = outputs.iter().map(|&output| buffer(output)).collect::<Result<Vec<_>>>()?;
                // SAFETY: as above.
                unsafe { gpu.projections.launch_stack(&gpu.weights, shape_of(layer, matrices[0]), layer, matrices, live, rows, buffer(input)?,
                    &outputs, stream) }
            }
            Op::ProjectHalf { layer, matrix, input, output } => {
                let sum = sum()?.context("a half on one GPU")?;
                // SAFETY: as above.
                unsafe { gpu.projections.half(&gpu.weights, shape_of(layer, matrix), layer, matrix, live, rows, buffer(input)?, sum,
                    buffer(output)?, stream) }
            }
            Op::SelectRoutes { layer } => {
                let bias = gpu.weights.weight(super::layers::Weight::RouterBias(layer))?;
                let cfg = &self.cfg;
                // SAFETY: logits and routes hold `rows` rows of this step.
                unsafe {
                    let (logits, ids, weights) = (buffer(Buf::RouterLogits)?.ptr, buffer(Buf::RouteIds)?.ptr, buffer(Buf::RouteWeights)?.ptr);
                    let scale = cfg.routed_scaling as f32;
                    match live {
                        Some(live) => library.router_select_grouped_live(logits, bias.ptr, ids, weights, rows, cfg.experts, cfg.topk, cfg.n_group,
                            cfg.topk_group, scale, true, live.all.live_rows_ptr(), stream),
                        None => library.router_select_grouped(logits, bias.ptr, ids, weights, rows, cfg.experts, cfg.topk, cfg.n_group,
                            cfg.topk_group, scale, true, stream),
                    }
                }
            }
            // The rows of a decode step are sealed once they are accepted ([`Self::seal_committed`]).
            Op::Seal { n: layer, after } => frame.seals.as_ref().map_or(Ok(()), |seals| gpu.bms()?.seal(0, gpu.cache.local(layer)?, seals, after)),
            Op::SendExperts { .. } | Op::LandExperts { .. } | Op::Join { .. } | Op::Embed | Op::Tap { .. } | Op::Head => bail!("{op:?} needs the host"),
            Op::Share => self.send_rows(n, 0, frame.wave, Buf::Hidden, hidden),
            Op::Hand { owner } => self.send_rows(n, owner, frame.wave, Buf::Delta, hidden),
        }
    }

    /// `bytes` of `buf` go from GPU `from` to the same place on the other one. Queued on GPU `n`, which is either of them.
    fn send_rows(&self, n: usize, from: usize, wave: usize, buf: Buf, bytes: usize) -> Result<()> {
        let halves = self.halves.as_ref().context("Ling-3.3 exchanges nothing on one GPU")?;
        if n == from {
            // A copy is ordered on the sender's stream only: the other GPU says when it has done with the rows that are there.
            halves.wait(n, DIRECT)?;
            let to = self.buffer(1 - from, wave, buf)?;
            halves.push_to(from, DIRECT, self.buffer(from, wave, buf)?.ptr, view(to, 0, bytes)?.ptr, bytes)
        } else {
            halves.signal(n, DIRECT)?;
            halves.wait(n, DIRECT)
        }
    }

    /// The whole buffer behind an operand on GPU `n`.
    pub fn buffer(&self, n: usize, wave: usize, buf: Buf) -> Result<Buffer> {
        let gpu = &self.gpus[n];
        gpu.buffer(&self.cfg, wave, buf)
    }

    fn call(&self, gpu: &Gpu<'a>, frame: &Frame, layer: usize) -> Result<ExpertCall> {
        let n = gpu.rank.gpu;
        let buffer = |buf| self.buffer(n, frame.wave, buf);
        Ok(ExpertCall { gpu: n, wave: frame.wave, layer, rows: frame.tables.live, input: buffer(Buf::Wire)?, bf16: Some(buffer(Buf::Input)?),
            route_ids: buffer(Buf::RouteIds)?, route_weights: buffer(Buf::RouteWeights)?, scratch: buffer(Buf::RouterLogits)?,
            shared: buffer(Buf::Shared)?, out: buffer(if self.gpus.len() == 2 { Buf::Half } else { Buf::Delta })? })
    }
}

impl<'a> Gpu<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(programs: &'a Programs<'a>, cfg: &Ling33Config, list: &Schedule, rank: Rank, decode_route: Route, part: Part<'a, '_>, plan: &Plan<'_>,
        rows: usize, dmabuf_kv: bool) -> Result<Self> {
        let Part { device, weights, card, step, cache, states } = part;
        let projections = Projections::load(device, programs, cfg, list, &weights, [rank.gpu, rank.gpus], card, plan.precision, rows,
            &effective_zero_waste_row_buckets(plan.decode_rows))?;
        let quantize = Fp8QuantizeGrid::new(device.run(|| device.library.sm_count())?, None)?;
        let bind = |route| device.run(|| Bound::new(programs, cfg, list, route, rank, quantize));
        let (decode, prefill) = (bind(decode_route)?, bind(Route::Prefill)?);
        let commit = device.run(|| Commit::bind(programs, decode_route, rank))?;
        let scratch = check_plan(&decode, &prefill, &commit, plan.programs.scratch, states.kda.replay_layer_bytes(states.decode_capacity)?,
            states.decode_capacity)?;
        ensure!(cfg.mla_layers().len() * CSA_TAIL_BYTES > 0 && cuteafd_ffi::ling33::TAIL_BYTES == CSA_TAIL_BYTES,
            "Ling-3.3's open blocks have {CSA_TAIL_BYTES} bytes in the plan");
        let extent = Extent { decode_rows: plan.decode_rows, prefill_rows: plan.prefill_rows, logit_rows: plan.logit_rows,
            sequences: states.slots, context: plan.context };
        let bufs = operands(list, rank.gpu, rank.gpus);
        for (space, planned) in std::iter::once((Space::Step, &step.step))
            .chain(step.waves.iter().enumerate().map(|(wave, (_, planned))| (if wave == 0 { Space::Decode } else { Space::Unit }, planned))) {
            memory::check(planned, &memory::wanted(cfg, &bufs, rank.gpus, rank.gpu, &extent, space)?)?;
        }
        let arena = |layout| DeviceArena::new(device, layout, ArenaTag::workspace("ling33/step"));
        let waves = step.waves.into_iter().map(|(_, layout)| arena(layout)).collect::<Result<Vec<_>>>()?;
        let header = named(waves.first().context("Ling-3.3 has no wave")?, "step_header")?;
        let live = Live { all: DecodeStepHeaderDeviceRef::from_buffer(header)?, rest: DecodeStepHeaderDeviceRef::from_buffer(view(header, 16, 16)?)? };
        let mut out = Self {
            step: arena(step.step)?,
            waves, live,
            scratch: Allocation::new(device, scratch.max(16), Tag::workspace("ling33/scratch"))?,
            cache: Cache::new_with_dmabuf(device, cache, dmabuf_kv)?,
            states: States::new(device, states)?,
            stream: Rc::new(Stream::new(device)?),
            turns: Turns::default(),
            rank, weights, projections, decode, prefill, commit, uploaded: Vec::new(), bms: None,
        };
        if rank.kv.is_bms() {
            let layout = &out.cache.layout;
            let banks = (0..layout.banks).map(|bank| { let range = layout.bank(bank); view(out.cache.records(), range.start, range.len()) }).collect::<Result<_>>()?;
            let extent = bms::Rows { sequences: extent.sequences, decode: plan.decode_rows, unit: plan.prefill_rows };
            // SAFETY: the banks are those of this GPU's cache, which only its own stream writes; `Drop` drains it first.
            let bms = unsafe { bms::card(device, out.stream.raw, programs, layout, banks, &extent)? };
            out.cache.open = Some(bms.open.clone());
            out.bms = Some(bms);
        }
        // Pinned memory for every table, before one GPU can wait for the other.
        for (wave, (_, uploads)) in step.uploads.iter().enumerate() {
            for (id, name, part) in pinned_tables(uploads) { out.uploaded.push((id, view(out.wave_buffer(wave, name)?, part.start, part.len())?)); }
        }
        out.uploaded.push((format!("ling33.cache.{}.index_pages.upload", rank.gpu), out.cache.logical.buffer));
        for &(_, table) in &out.uploaded { out.reserve(table)?; }
        Ok(out)
    }

    pub fn drain(&self) -> Result<()> {
        // SAFETY: the engine's own live stream.
        self.stream.device.run(|| unsafe { self.stream.device.library.cuda_stream_synchronize(self.stream.raw) })
    }

    fn reserve(&self, buffer: Buffer) -> Result<()> {
        // SAFETY: a live buffer of this device, which only this stream uses.
        self.stream.device.run(|| unsafe { self.stream.device.library.reserve_h2d_ordered(buffer, self.stream.raw) })
    }

    fn bms(&self) -> Result<&CardPages<'a>> { self.bms.as_ref().context("Ling-3.3 has no BMS records") }

    pub fn rank_device(&self) -> RankDevice { RankDevice { device: self.stream.device.id, stream: self.stream.raw } }

    /// Prefill wave arenas on this GPU, in flight-slot order (`0..engine.waves()`).
    pub fn prefill_waves(&self) -> &[DeviceArena<'a, arena_class::ReadWrite>] { &self.waves[1..] }

    /// A buffer of a step's own arena.
    pub fn wave_buffer(&self, wave: usize, name: &str) -> Result<Buffer> {
        named(self.waves.get(wave).with_context(|| format!("Ling-3.3 has no wave {wave}"))?, name)
    }

    fn buffer(&self, cfg: &Ling33Config, wave: usize, buf: Buf) -> Result<Buffer> {
        match place(buf) {
            Some((Arena::Wave, name)) => return self.wave_buffer(wave, name),
            Some((Arena::Step, name)) => return named(&self.step, name),
            None => {}
        }
        let states = &self.states;
        match buf {
            Buf::Records(n) => self.cache.bank(n),
            Buf::IndexKeys(n) => self.cache.index_bank(n),
            Buf::PoolLogical => Ok(self.cache.logical.buffer),
            Buf::OpenRows(n) => self.bms()?.open.bank(self.cache.local(n)?),
            Buf::OpenSlots => self.bms()?.slots(wave == 0),
            Buf::LaunchRows => Ok(self.bms()?.launch_rows.buffer),
            Buf::KdaState(n) => States::part(&states.recurrent, states.layout.layer_state(n)),
            Buf::KdaConv(n) => States::part(&states.conv, states.layout.conv_layer(n)),
            Buf::KdaReplay(n) => States::part(&states.replay, states.layout.kda_replay_layer(n)),
            Buf::Tails(n) => states.tails_of(states.local(cfg, n)?),
            Buf::IndexReplay(n) => States::part(&states.index_replay, states.layout.index_replay_layer(states.local(cfg, n)?)),
            Buf::Weight(weight) => self.weights.weight(weight),
            Buf::Scratch | Buf::TopkScratch => Ok(self.scratch.buffer),
            other => bail!("{other:?} has no place"),
        }
    }

    /// Writes a table behind the work already queued, which may still read the last one.
    fn write(&self, wave: usize, buf: Buf, data: &[u8]) -> Result<()> {
        let (_, name) = place(buf).with_context(|| format!("{buf:?} is no table"))?;
        self.upload(self.wave_buffer(wave, name)?, data)
    }

    /// `buffer` is the whole table, for which the pinned copy has room from the start.
    fn upload(&self, buffer: Buffer, data: &[u8]) -> Result<()> {
        // SAFETY: a live buffer of this device; the call stages `data` before it returns.
        self.stream.device.run(|| unsafe { self.stream.device.library.copy_h2d_ordered(buffer, data, self.stream.raw) })
    }

    /// Zeroes `buffers` behind the work already queued.
    fn zero(&self, buffers: &[Buffer]) -> Result<()> {
        let library = self.stream.device.library;
        // SAFETY: live buffers of this device, ordered on its stream.
        self.stream.device.run(|| buffers.iter().try_for_each(|&buffer| unsafe { library.cuda_zero_bytes_async(buffer, buffer.bytes, self.stream.raw) }))
    }
}

/// The step buffers that the launches on GPU `gpu` of `gpus` read or write: what [`Engine::launch`] and the host ask for.
pub fn operands(list: &Schedule, gpu: usize, gpus: usize) -> BTreeSet<Buf> {
    let mut bufs = BTreeSet::new();
    for (_, op) in list.ops.iter().enumerate().filter(|&(at, _)| list.runs_on(at, gpu)) {
        match op {
            Op::Program { pointers, .. } => bufs.extend(pointers.iter().map(|&(_, buf)| buf)),
            &(Op::Project { input, output, .. } | Op::ProjectHalf { input, output, .. }) => bufs.extend([input, output]),
            Op::ProjectStack { input, outputs, .. } => bufs.extend(outputs.iter().copied().chain([*input])),
            &Op::Join { output, .. } => bufs.extend([Buf::Half, output]),
            Op::SelectRoutes { .. } => bufs.extend([Buf::RouterLogits, Buf::RouteIds, Buf::RouteWeights]),
            // The rows of images land in the place of the first layer's FFN output.
            Op::Embed => bufs.extend([Buf::Hidden, Buf::Delta]),
            Op::Head => { bufs.insert(Buf::Input); }
            Op::Tap { .. } => bufs.extend([Buf::Hidden, Buf::Input]),
            Op::Share => { bufs.insert(Buf::Hidden); }
            Op::Hand { .. } => { bufs.insert(Buf::Delta); }
            // Only what lies outside of the step's arenas.
            Op::Seal { .. } => {}
            Op::SendExperts { .. } | Op::LandExperts { .. } => bufs.extend([Buf::Wire, Buf::RouteIds, Buf::RouteWeights, Buf::RouterLogits,
                Buf::Shared, if gpus == 2 { Buf::Half } else { Buf::Delta }]),
        }
    }
    bufs
}

fn named(arena: &DeviceArena<'_, arena_class::ReadWrite>, name: &str) -> Result<Buffer> {
    let place = arena.layout().view(name).with_context(|| format!("{} has no buffer {name}", arena.layout().id()))?;
    view(arena.allocation().buffer, place.offset(), place.bytes())
}

fn bytes<T: Copy>(values: &[T]) -> &[u8] {
    // SAFETY: only called with integers, which have no padding.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

#[cfg(test)]
#[path = "engine_tests.rs"]
mod tests;
