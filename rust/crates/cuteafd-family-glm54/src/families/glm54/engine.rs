//! Runs the launch list, on one GPU or on two. What needs the host, the experts or the drafter goes through [`StepHost`].
use super::{
    bms::{self, Bms, OpenPages, UnitSeals},
    graphs::Graphs,
    memory::{field, inner, offset, Arena},
    owners::Owner,
    programs::{Bound, Rank, Route},
    projections::{Live, Projections},
    schedule::{Buf, Heads, Join, Matrix, Op, Phase, Schedule, Shape, Swap, Turns},
    selection::{self, Selections},
    tables::{Gathered, Layout, Span, StepTables},
    weights::{matrix_shape, router_bias, Weights},
    window::WindowPool,
};
use crate::shared::{
    dense_trellis::{projections::Loaded, CoreWeights},
    launch_grid::Fp8QuantizeGrid,
    memory::{device::{Allocation, Device, Stream}, weight_arena::{DeviceArena, DeviceWeightArena}, Tag},
    peer_split::{context::ContextExchange, terminal_sequence, PeerExchange, RankDevice, TerminalOwner, DIRECT},
    prefix::view,
    selection_dump::{self, SelectionDump},
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::{coordinator_programs::scored_decode, memory_layout::{arena_class, ArenaTag}};
use cuteafd_ffi::{programs::Programs, CuteafdDeviceBuffer as Buffer, DecodeStepHeader, DecodeStepHeaderDeviceRef};
use cuteafd_loader_glm54::families::glm54::{
    dense::{DenseCard, DensePrecision}, step::pinned_tables, window::PAGE_ROWS, CacheLayout, ContextLayout, GlmLoopConfig, Launch, LayerPlan, StepLayout, StepPrograms, WindowPages,
};
use cuteafd_loader_io::media::rope::mrope_axes;
use cuteafd_loader_placement::{placement::{graph_reserve::Resolved, planner::SM120_ALLOCATION_GRANULARITY_BYTES},
    serving_capacity::decode_graph_buckets::{effective_zero_waste_row_buckets, zero_waste_row_bucket}};
use std::{cell::RefCell, ffi::c_void, ops::Range, rc::Rc, sync::Arc};

/// One call of a layer's experts. `input` are the rows after the post-attention norm in FP8. A looped layer's experts are
/// called once per cycle: weights go by `physical`, everything that belongs to the call by `logical`.
#[derive(Debug, Clone, Copy)]
pub struct ExpertCall {
    /// The GPU it is on. Two GPUs both make every call, with the same rows and routes.
    pub gpu: usize,
    /// The arena of the step or unit, 0 for decode.
    pub wave: usize,
    pub logical: usize,
    pub physical: usize,
    pub rows: usize,
    pub input: Buffer,
    pub route_ids: Buffer,
    pub route_weights: Buffer,
    /// The router's rows, which nobody needs any more.
    pub scratch: Buffer,
    /// The shared expert's output, there when the call lands. On two GPUs this GPU's part.
    pub shared: Buffer,
    /// Takes routed experts + `shared` when the call lands. Unused on GPU 1 when the Sparks answer GPU 0.
    pub out: Buffer,
}

/// The parts of a step outside the launch list. All work is ordered on `stream`, that of the GPU.
pub trait StepHost {
    /// Fills `rows` BF16 rows of `hidden`: tokens, and image rows in their places. `wave` is the step's arena.
    fn embed(&mut self, hidden: Buffer, rows: usize, wave: usize, stream: *mut c_void) -> Result<()>;
    fn send(&mut self, call: ExpertCall, stream: *mut c_void) -> Result<()>;
    fn land(&mut self, call: ExpertCall, stream: *mut c_void) -> Result<()>;
    /// Whether both ranks compute routed contributions for this physical layer.
    fn on_card(&self, physical: usize) -> bool;
    /// `hidden` is the complete stream before logical layer `boundary`.
    fn tap(&mut self, boundary: usize, hidden: Buffer, rows: usize, stream: *mut c_void) -> Result<()>;
    /// `input` are the rows after the final norm.
    fn head(&mut self, input: Buffer, rows: usize, stream: *mut c_void) -> Result<()>;
}

/// Keys and values of all requests on one GPU, shared with the prefix cache.
#[derive(Clone)]
pub struct Cache<'a> {
    pub layout: CacheLayout,
    records: Rc<Allocation<'a>>,
    keys: Rc<Allocation<'a>>,
    /// BMS records: the rows of the pages that are still open.
    pub open: Option<OpenPages<'a>>,
    pub(super) miss: Option<Rc<super::record_scratch::MissScratch<'a>>>,
}

impl<'a> Cache<'a> {
    pub fn new(device: Device<'a>, layout: CacheLayout) -> Result<Self> {
        Self::new_with_dmabuf(device, layout, false)
    }

    /// Allocates GPU history/window KV records and indexer keys. When `dmabuf == true`
    /// (`KV_TIER=spark|spark-ddr5`), uses 4 KiB dma-buf exportable backing (`other_bytes == 0`
    /// matching `Glm54Inputs::pool_owners` with `+DMABUF_AFFINE_OVERALLOC_BYTES` before 2 MiB
    /// granularity rounding).
    pub fn new_with_dmabuf(device: Device<'a>, layout: CacheLayout, dmabuf: bool) -> Result<Self> {
        // Whole units of the driver, which the plan counts.
        let rounded = |bytes: usize| bytes.next_multiple_of(SM120_ALLOCATION_GRANULARITY_BYTES as usize);
        let alloc = |logical: usize, tag| -> Result<Rc<Allocation<'a>>> {
            if dmabuf {
                let padded = logical
                    .checked_add(cuteafd_core::remote_arena::DMABUF_AFFINE_OVERALLOC_BYTES)
                    .context("GLM-5.4 dma-buf KV allocation overflow")?;
                Ok(Rc::new(Allocation::dmabuf_exportable_exact_raw(device, logical, rounded(padded), tag)?))
            } else {
                Ok(Rc::new(Allocation::new(device, rounded(logical), tag)?))
            }
        };
        Ok(Self {
            records: alloc(layout.bytes()?, Tag::kv("glm54/records"))?,
            keys: alloc(layout.index_bytes()?, Tag::kv("glm54/index-keys"))?,
            layout,
            open: None,
            miss: None,
        })
    }

    pub fn records(&self) -> Buffer { self.records.buffer }
    pub fn keys(&self) -> Buffer { self.keys.buffer }
    pub fn owners(&self) -> Vec<Rc<Allocation<'a>>> { vec![self.records.clone(), self.keys.clone()] }

    /// The records of a physical layer: history pages, padding page, and in a looped layer the window pages.
    pub fn bank(&self, bank: usize) -> Result<Buffer> {
        let range = self.layout.bank(bank);
        view(self.records.buffer, range.start, range.len())
    }

    pub fn index_bank(&self, bank: usize) -> Result<Buffer> {
        let range = self.layout.index_bank(bank);
        view(self.keys.buffer, range.start, range.len())
    }
}

/// A decode step (wave 0) or a prefill unit (wave 1 + its slot), with its tables uploaded.
pub struct Frame {
    wave: usize,
    route: Route,
    /// By GPU.
    tables: Vec<StepTables>,
    /// Two GPUs: the pages of a prefill unit, and by GPU how many blocks it stores of each plane.
    gathered: Option<(Gathered, [[usize; 4]; 2])>,
    /// BMS records: what a prefill unit seals.
    seals: Option<UnitSeals>,
}

/// The launch lists of a deployment. On one GPU both are the same but for the seals of BMS records.
pub struct Lists {
    pub decode: Schedule,
    pub prefill: Schedule,
}

/// Two GPUs: the buffers of one of them that a single GPU does not have.
struct Half<'a> {
    context: DeviceArena<'a, arena_class::ReadWrite>,
    staging: DeviceArena<'a, arena_class::ReadWrite>,
    staging_pages: usize,
    turns: Turns,
    /// The history pages in the `gather` table, by owner.
    gathered: RefCell<[Vec<i32>; 2]>,
}

/// Everything on one GPU.
pub struct Gpu<'a> {
    rank: Rank,
    pub cache: Cache<'a>,
    pub weights: Weights<'a>,
    pub(super) projections: Projections<'a>,
    decode: Bound<'a>,
    prefill: Bound<'a>,
    step: DeviceArena<'a, arena_class::ReadWrite>,
    waves: Vec<DeviceArena<'a, arena_class::ReadWrite>>,
    scratch: Allocation<'a>,
    half: Option<Half<'a>>,
    pub(super) bms: Option<Rc<Bms<'a>>>,
    /// How many rows of the decode step count.
    live: Live,
    /// The uploaded tables, by the names that the plan gives their pinned copies.
    uploaded: Vec<(String, Buffer)>,
    /// Last: everything above is freed only after its work.
    pub stream: Rc<Stream<'a>>,
}

/// What two GPUs send each other. The queries, candidates and parts of the attention look at the abort words of the
/// halves, so they go first.
pub struct Exchange<'a> {
    attention: ContextExchange<'a>,
    add_o: Option<cuteafd_ffi::F32Add<'a>>,
    pub halves: PeerExchange<'a>,
}

pub mod mtp;

pub struct Engine<'a> {
    /// First: it holds addresses of everything below.
    pub graphs: Option<Graphs<'a>>,
    /// Writes the lists of selected tokens to files. None: nothing is read back.
    pub(super) selections: Option<Selections>,
    pub cfg: GlmLoopConfig,
    pub lists: Lists,
    pub layout: Layout,
    /// Rows of the largest prefill unit.
    pub prefill_rows: usize,
    decode_route: Route,
    pub exchange: Option<Exchange<'a>>,
    // The draft BMS sealer borrows the target's list and stream.
    mtp: Option<mtp::Native<'a>>,
    pub gpus: Vec<Gpu<'a>>,
}

impl Drop for Engine<'_> {
    fn drop(&mut self) {
        // Queued launches still use the buffers.
        if let Err(error) = self.stop(&[], || Ok(())) {
            tracing::error!("GLM-5.4 stream did not drain: {error:#}");
            std::process::abort();
        }
        if let Some(graphs) = &self.graphs { graphs.clear(); }
    }
}

/// What a deployment fixes before the engine starts, all of it from the memory plan.
pub struct Plan<'p> {
    pub precision: DensePrecision,
    /// The same on every GPU.
    pub cache: CacheLayout,
    pub programs: &'p StepPrograms,
    pub decode_rows: usize,
    pub prefill_rows: usize,
    /// Tokens a sequence may have.
    pub context: usize,
    /// Most of them at a time.
    pub sequences: usize,
}

/// One GPU of the plan, with its weights.
pub struct Part<'a, 'p> {
    pub device: Device<'a>,
    pub weights: Weights<'a>,
    pub card: &'p DenseCard,
    pub step: StepLayout,
    /// On two GPUs.
    pub pair: Option<ContextLayout>,
}

impl<'a> Engine<'a> {
    /// The engine of `launch`, with `pages` pages of every bank on each GPU. Loads the dense weights.
    pub fn open(programs: &'a Programs<'a>, devices: &[Device<'a>], launch: &Launch, pages: usize, taps: &[usize]) -> Result<Self> {
        Self::open_with_dmabuf(programs, devices, launch, pages, taps, false)
    }

    pub fn open_with_dmabuf(programs: &'a Programs<'a>, devices: &[Device<'a>], launch: &Launch, pages: usize, taps: &[usize], dmabuf_kv: bool) -> Result<Self> {
        Self::open_with_loader(programs, devices, launch, pages, taps, dmabuf_kv, |gpu, device, card| {
            let arena = DeviceWeightArena::new(device, card.arena.clone(), ArenaTag::weights("glm54/weights"))?;
            Weights::load(device, &launch.catalog, &launch.view, card, &arena, gpu, launch.shape.gpus, launch.shape.context)
        })
    }

    pub(super) fn open_with(programs: &'a Programs<'a>, devices: &[Device<'a>], launch: &Launch, pages: usize, taps: &[usize],
        load: impl FnMut(usize, Device<'a>, &DenseCard) -> Result<Weights<'a>>) -> Result<Self> {
        Self::open_with_loader(programs, devices, launch, pages, taps, false, load)
    }

    pub(super) fn open_with_loader(programs: &'a Programs<'a>, devices: &[Device<'a>], launch: &Launch, pages: usize, taps: &[usize],
        dmabuf_kv: bool, mut load: impl FnMut(usize, Device<'a>, &DenseCard) -> Result<Weights<'a>>) -> Result<Self> {
        let (cfg, shape, gpus) = (&launch.catalog.cfg, &launch.shape, launch.shape.gpus);
        bms::check(cfg, gpus, shape.waves, shape.decode_rows)?;
        ensure!(devices.len() == gpus, "GLM-5.4 was planned for {gpus} GPUs, not {}", devices.len());
        // `programs` has the variants for one kind of card.
        let sms = devices.iter().map(|device| device.run(|| device.library.sm_count())).collect::<Result<Vec<_>>>()?;
        ensure!(sms.iter().all(|&sm| sm == sms[0]), "GLM-5.4 runs on two GPUs of the same kind, not with {sms:?} SMs");
        let parts = devices.iter().zip(&launch.dense.cards).enumerate().map(|(gpu, (&device, card))| {
            Ok(Part { device, weights: load(gpu, device, card)?, card,
                step: launch.step_layout(gpu)?, pair: launch.context_layout(gpu)? })
        }).collect::<Result<_>>()?;
        let plan = Plan { precision: launch.precision, cache: CacheLayout::new(cfg, gpus, pages, shape.sequences, shape.most_rows())?,
            programs: &launch.steps, decode_rows: shape.decode_rows, prefill_rows: shape.prefill_rows, context: shape.context, sequences: shape.sequences };
        Self::new_with_dmabuf(programs, cfg.clone(), parts, plan, taps, dmabuf_kv)
    }

    pub fn new(programs: &'a Programs<'a>, cfg: GlmLoopConfig, parts: Vec<Part<'a, '_>>, plan: Plan<'_>, taps: &[usize]) -> Result<Self> {
        Self::new_with_dmabuf(programs, cfg, parts, plan, taps, false)
    }

    pub fn new_with_dmabuf(programs: &'a Programs<'a>, cfg: GlmLoopConfig, parts: Vec<Part<'a, '_>>, plan: Plan<'_>, taps: &[usize], dmabuf_kv: bool) -> Result<Self> {
        let gpus = parts.len();
        bms::check(&cfg, gpus, parts.iter().map(|part| part.step.waves.len() - 1).max().unwrap_or(0), plan.decode_rows)?;
        ensure!(matches!(gpus, 1 | 2) && parts.iter().all(|part| part.pair.is_some() == (gpus == 2)), "GLM-5.4 on {gpus} GPUs");
        let decode_route = Route::decode(plan.decode_rows)?;
        let layers = LayerPlan::new(&cfg);
        let encoded_index_k: std::collections::BTreeSet<usize> = (0..cfg.layers)
            .filter(|&layer| cfg.indexer[layer] && parts[0].weights.is_encoded_index_k(layer))
            .collect();
        for (gpu, part) in parts.iter().enumerate().skip(1) {
            let other: std::collections::BTreeSet<usize> = (0..cfg.layers)
                .filter(|&layer| cfg.indexer[layer] && part.weights.is_encoded_index_k(layer))
                .collect();
            ensure!(other == encoded_index_k, "GLM-5.4 GPU {gpu} encoded indexer.wk set differs from GPU 0");
        }
        let list = |phase| match (gpus, phase) {
            (1, Phase::Decode) => Schedule::new_with_encoded_index_k(&cfg, &layers, taps, &encoded_index_k),
            (1, Phase::Prefill) => Schedule::prefill_with_encoded_index_k(&cfg, &layers, taps, &encoded_index_k),
            _ => Schedule::pair_with_encoded_index_k(&cfg, &layers, taps, phase, &encoded_index_k),
        };
        let lists = Lists { decode: list(Phase::Decode), prefill: list(Phase::Prefill) };
        let rows = plan.decode_rows.max(plan.prefill_rows);
        let layout = Layout { history_pages: plan.cache.history_pages, context: plan.context, topk: cfg.index_topk, decode_rows: plan.decode_rows };
        ensure!(layout.first_window_page() == plan.cache.window_ids().start, "GLM-5.4's window pages do not follow the padding page");
        let partial_bytes = parts[0].card.partial_bytes();
        ensure!(parts.iter().all(|part| part.card.partial_bytes() == partial_bytes), "inconsistent TP2 partial widths");
        let exchange = parts.first().and_then(|part| part.pair.as_ref()).map(|pair| pair.exchange);
        let gpus = parts.into_iter().enumerate().map(|(gpu, part)| {
            let rank = Rank { gpus, gpu, splits: if gpus == 2 { plan.programs.splits.context("GLM-5.4's partial attention has no split plan")? } else { 0 },
                admitted_pages: usize::try_from(scored_decode::admitted_pages(plan.context as u64, PAGE_ROWS as u64))? };
            Gpu::new(programs, &cfg, &lists, rank, decode_route, part, &plan, rows, dmabuf_kv)
        }).collect::<Result<Vec<_>>>()?;
        let exchange = exchange.map(|buffers| {
            let library = gpus[0].stream.device.library;
            let ranks = [gpus[0].rank_device(), gpus[1].rank_device()];
            let add_o = (partial_bytes == 4).then(|| library.f32_add()).transpose()?;
            let row_bytes = cfg.hidden * partial_bytes;
            let halves = PeerExchange::new_abortable(library, ranks, 2, rows * row_bytes, plan.decode_rows * row_bytes)?;
            let words = match (halves.abort_word(0)?, halves.abort_word(1)?) { (Some(a), Some(b)) => [a, b], _ => bail!("no abort words") };
            Ok(Exchange { add_o, attention: ContextExchange::new(library, ranks, &buffers, Some(words))?, halves })
        }).transpose()?;
        Ok(Self { graphs: None, selections: None, mtp: None, cfg, lists, layout, prefill_rows: plan.prefill_rows, decode_route, exchange, gpus })
    }

    /// Everything allocated for it.
    pub fn owners(&self) -> Result<Vec<Owner>> {
        let mut out = Vec::new();
        if let Some(native) = &self.mtp { native.owners(&mut out)?; }
        for gpu in &self.gpus {
            let n = gpu.rank.gpu;
            let half = gpu.half.iter().flat_map(|half| [&half.context, &half.staging]);
            out.extend(std::iter::once(&gpu.step).chain(&gpu.waves).chain(half)
                .map(|arena| Owner::device(arena.layout().id(), arena.allocation().raw_buffer())));
            out.extend([("kv", &*gpu.cache.records), ("index", &*gpu.cache.keys)]
                .map(|(name, owner)| Owner::device(format!("glm54.cache.{n}.{name}"), owner.raw_buffer())));
            if let Some(miss) = &gpu.cache.miss { out.push(miss.owner(n)); }
            out.push(Owner::device(format!("glm54.scratch.{n}"), gpu.scratch.raw_buffer()));
            out.push(gpu.weights.owner()?);
            out.extend(gpu.projections.owners(n));
            let pinned = |id: String, table: Buffer| {
                let copy = gpu.stream.device.library.ordered_h2d_staging_buffer(table, gpu.stream.raw)?.with_context(|| format!("no pinned copy {id}"))?;
                Ok(Owner { id, card: None, address: copy.ptr as u64, bytes: copy.bytes as u64 })
            };
            for (id, table) in &gpu.uploaded { out.push(pinned(id.clone(), *table)?); }
            if let Some(bms) = &gpu.bms { out.extend(bms.pages.owners(n, pinned)?); }
        }
        if let Some(Exchange { attention, halves, .. }) = &self.exchange {
            out.extend(attention.allocation_buffers().into_iter().enumerate().map(|(n, buffer)| Owner::device(format!("glm54.context_exchange.{n}"), buffer)));
            out.extend(halves.allocation_buffers().into_iter().map(|(n, name, buffer)|
                Owner::device(format!("glm54.peer.{n}.{}", name.trim_start_matches("peer.")), buffer)));
        }
        Ok(out)
    }

    /// GPU 0, which has the embedding and the head.
    pub fn lead(&self) -> &Gpu<'a> { &self.gpus[0] }

    /// The pool of window pages that fits this engine's cache.
    pub fn window_pool(&self, slots: usize) -> Result<WindowPool> {
        WindowPool::new(WindowPages::new(&self.cfg, self.gpus.len()), slots, self.layout.first_window_page(), self.lead().cache.layout.window_pages)
    }

    /// Prefill units that may be in flight.
    pub fn waves(&self) -> usize { self.lead().waves.len() - 1 }

    pub fn drain(&self) -> Result<()> { self.gpus.iter().try_for_each(Gpu::drain) }

    /// Waits for all work, for good. On two GPUs one may wait for what the other never got to send, here or in one of
    /// `others`; this releases it, and nothing can be exchanged afterwards. `quiesce` does the same for the Sparks.
    pub fn stop(&self, others: &[&dyn TerminalOwner], quiesce: impl FnOnce() -> Result<()>) -> Result<()> {
        self.lead().stream.device.run(|| {
            let halves = self.exchange.iter().map(|exchange| &exchange.halves as &dyn TerminalOwner);
            let owners = halves.chain(others.iter().copied()).collect::<Vec<_>>();
            terminal_sequence(&owners, quiesce, || self.drain())
        })
    }

    /// FP32 rows over the vocabulary.
    pub fn logits(&self) -> Result<Buffer> { named(&self.lead().step, "logits") }

    /// The rows that a decode step of `rows` rows launches.
    pub fn bucket(&self, rows: usize) -> usize {
        // The programs that write and read BMS records do not know of rows that do not count.
        if self.cfg.kv_cache.is_bms() { rows } else { zero_waste_row_bucket(rows, self.layout.decode_rows) }
    }

    /// Runs decode steps as graphs from now on, with `reserves` of the plan by GPU. Unless that is turned off, warm the traced geometries
    /// for this placement (Spark ranks, onboard layers). Standalone fixtures have no placement.
    pub fn record_graphs(&mut self, reserves: &[Resolved], placement: Option<(usize, usize)>) -> Result<()> {
        ensure!(!self.cfg.kv_cache.is_bms(), "GLM-5.4 decodes without graphs with {} KV: DECODE_GRAPHS=off", self.cfg.kv_cache);
        ensure!(self.graphs.is_none() && reserves.len() == self.gpus.len(), "graphs for {} GPUs, or twice", reserves.len());
        if self.selections.is_some() { return Err(selection::no_graphs()); }
        self.graphs = Some(Graphs::new(self.gpus.iter().map(|gpu| &*gpu.stream), reserves, &self.lists.decode)?);
        if crate::shared::decode_graph::prewarm_enabled() {
            let graphs = self.graphs.as_ref().context("GLM-5.4 records no graphs")?;
            let (plan, mtp_entries, bootstrap) = super::prewarm::plan(&self.layout, self.gpus.len(), placement, self.mtp.is_some())?;
            let warm = || {
                let target = |rows, columns| self.warm(graphs, rows, columns);
                match &self.mtp {
                    Some(native) => native.warm(self, graphs, plan, mtp_entries, bootstrap, target),
                    None => super::prewarm::record(plan, target),
                }
            };
            if bootstrap { graphs.prewarm_in_order(warm)?; } else { graphs.prewarm(warm)?; }
        }
        Ok(())
    }

    /// Records from now on which tokens the attention of every step and unit reads.
    pub fn attach_selection_dump(&mut self, dump: Arc<SelectionDump>) -> Result<()> {
        if self.graphs.is_some() { return Err(selection::no_graphs()); }
        self.selections = Some(Selections::new(dump, &LayerPlan::new(&self.cfg), &self.lists)?);
        Ok(())
    }

    /// Reads back the list that launch `at` has just used, if it is one to record. Both GPUs have queued that launch, and with it
    /// everything that either waits for.
    fn record_selection(&self, selections: &Selections, frame: &Frame, at: usize) -> Result<()> {
        let prefill = frame.route == Route::Prefill;
        let Some(point) = (if prefill { &selections.prefill } else { &selections.decode }).get(&at) else { return Ok(()) };
        let width = super::memory::row_bytes(&self.cfg, point.indices, self.gpus.len()).context("lists without a row")? / 4;
        // A prefill unit on two GPUs reads its pages from the staging buffer, at the same places on both.
        let first_window = match &self.lead().half { Some(half) if prefill => half.staging_pages, _ => self.layout.first_window_page() };
        let slots = selection::Slots { width, first_window, window: self.cfg.loops.window, shared: self.gpus.len() == 2 && !prefill };
        let live = frame.tables[0].live;
        let positions = frame.tables[0].positions[..live].iter().map(|&position| position as u64).collect::<Vec<_>>();
        selection_dump::record(Some(&selections.dump), point.logical, point.layout(width), &positions, || {
            self.drain()?;
            let read = self.gpus.iter().map(|gpu| {
                let read = |buf, values: usize| {
                    let mut out = vec![0; values * 4];
                    gpu.stream.copy_d2h(&mut out, view(self.buffer(gpu.rank.gpu, frame.wave, buf)?, 0, values * 4)?)?;
                    Ok::<_, anyhow::Error>(selection_dump::i32s(&out))
                };
                Ok(selection::Read { indices: read(point.indices, live * width)?, lengths: read(point.lengths, live)? })
            }).collect::<Result<Vec<_>>>()?;
            selection::rows(&frame.tables, &read, slots, point.second, |position| selections.dump.wants([position]))
        }).with_context(|| format!("the selection of GLM-5.4's logical layer {}", point.logical))
    }

    fn warm_frame(&self, rows: usize, columns: usize) -> Frame {
        let ranks = self.gpus.len();
        let tables = StepTables::extents(&self.layout, &WindowPages::new(&self.cfg, ranks), rows, columns);
        Frame { wave: 0, route: self.decode_route, tables: vec![tables; ranks], gathered: None, seals: None }
    }

    /// Makes the graphs of `rows` rows with a page table of `columns` per GPU, without running anything.
    fn warm(&self, graphs: &Graphs<'a>, rows: usize, columns: usize) -> Result<bool> {
        let frame = self.warm_frame(rows, columns);
        let mut complete = true;
        graphs.warm_cycle(|| {
            for section in &graphs.sections {
                for gpu in &self.gpus { complete &= graphs.warm(gpu.rank.gpu, &gpu.stream, section, &frame.tables[0].whole(), || self.section(gpu, &frame, &section.ops))?; }
            }
            Ok(())
        })?;
        Ok(complete)
    }

    /// Tells every GPU that `live` rows of the next step's `bucket` count.
    fn count_rows(&self, live: usize, bucket: usize) -> Result<()> {
        // Of all rows, then of those from the 64th on, as a step of its own.
        let whole = DecodeStepHeader::new(live, bucket, false)?;
        let rest = DecodeStepHeader { live_rows: whole.stripe2_live_rows, bucket_rows: whole.bucket_rows, ..Default::default() };
        let headers = [*whole.as_bytes(), *rest.as_bytes()].concat();
        self.gpus.iter().try_for_each(|gpu| gpu.upload(gpu.live.all.buffer(), &headers))
    }

    /// Uploads the tables of a decode step.
    pub fn begin_decode(&self, window: &WindowPool, spans: &[Span<'_>]) -> Result<Frame> {
        let live = spans.iter().map(|span| span.rows).sum::<usize>();
        ensure!((1..=self.layout.decode_rows).contains(&live), "GLM-5.4 decode step of {live} rows, planned for {}", self.layout.decode_rows);
        let bucket = self.bucket(live);
        self.count_rows(live, bucket)?;
        let tables = (0..self.gpus.len()).map(|gpu| StepTables::decode(&self.layout, window, spans, bucket, gpu)).collect::<Result<_>>()?;
        if let Some(bms) = &self.lead().bms {
            for span in spans { ensure!(span.start % PAGE_ROWS + span.rows <= PAGE_ROWS, "GLM-5.4 decodes {} rows from {} on, past the end of a page", span.rows, span.start); }
            let slots = spans.iter().flat_map(|span| std::iter::repeat_n(span.slot as i32, span.rows)).collect::<Vec<_>>();
            self.lead().upload(bms.pages.slots(true)?, bytes(&slots))?;
        }
        self.begin(Frame { wave: 0, route: self.decode_route, tables, gathered: None, seals: None })
    }

    /// Uploads the tables of the prefill unit in flight slot `slot`. `ends` is where the call ends for each of `spans`.
    pub fn begin_prefill(&self, slot: usize, window: &WindowPool, spans: &[Span<'_>], ends: &[usize]) -> Result<Frame> {
        let (wave, route) = (1 + slot, Route::Prefill);
        if self.gpus.len() == 1 {
            let seals = self.lead().bms.as_ref().map(|bms| {
                ensure!(spans.len() == ends.len(), "{} ends of {} sequences", ends.len(), spans.len());
                let parts = spans.iter().zip(ends).map(|(span, &end)| bms::Part { slot: span.slot, pages: span.pages, rows: span.start..span.start + span.rows, end })
                    .collect::<Vec<_>>();
                let (slots, seals) = bms::unit(&parts, window)?;
                self.lead().upload(bms.pages.slots(false)?, bytes(&slots))?;
                Ok::<_, anyhow::Error>(seals)
            }).transpose()?;
            return self.begin(Frame { wave, route, tables: vec![StepTables::prefill(&self.layout, window, spans)?], gathered: None, seals });
        }
        let half = self.lead().half.as_ref().context("the staging buffer")?;
        // Both cards use the same page indices. Bound them by the actual KV views, excluding arena padding.
        let mut end = usize::MAX;
        for gpu in &self.gpus {
            let peer = gpu.half()?;
            ensure!(peer.staging_pages == half.staging_pages, "GLM-5.4 staging history lengths disagree");
            end = end.min(named(&peer.staging, "kv")?.bytes / gpu.cache.layout.page_bytes);
        }
        let unit = Gathered::new(&self.layout, window, spans, half.staging_pages..end)?;
        let mut counts = [[0; 4]; 2];
        for (gpu, counts) in self.gpus.iter().zip(&mut counts) { *counts = gpu.upload_gathered(slot, &unit)?; }
        self.begin(Frame { wave, route, tables: vec![unit.tables.clone(); 2], gathered: Some((unit, counts)), seals: None })
    }

    fn begin(&self, frame: Frame) -> Result<Frame> { self.upload_frame(frame, false) }

    fn upload_frame(&self, frame: Frame, reuse: bool) -> Result<Frame> {
        for (gpu, tables) in self.gpus.iter().zip(&frame.tables) {
            for (buf, data) in [
                (Buf::Positions, bytes(&tables.positions)), (Buf::RopePositions, bytes(&tables.rope_positions)),
                (Buf::HistorySlots, bytes(&tables.history_slots)), (Buf::WindowSlots, bytes(&tables.window_slots)),
                (Buf::CacheLengths, bytes(&tables.cache_lengths)), (Buf::TopkLengths, bytes(&tables.topk_lengths)),
                (Buf::PageTable, bytes(&tables.page_table)), (Buf::WindowTable, bytes(&tables.window_table)),
            ] { if !reuse || buf != Buf::TopkLengths { gpu.write(frame.wave, buf, data)?; } }
        }
        Ok(frame)
    }

    #[cfg(test)]
    pub(super) fn tables<'f>(&self, frame: &'f Frame, gpu: usize) -> &'f StepTables { &frame.tables[gpu] }
    #[cfg(test)]
    pub(super) fn wave(&self, frame: &Frame) -> usize { frame.wave }

    /// The list of a frame.
    pub fn list(&self, frame: &Frame) -> &Schedule { if frame.route == Route::Prefill { &self.lists.prefill } else { &self.lists.decode } }

    /// Queues the launches `ops` of a step or unit, on both GPUs. A whole decode step runs as graphs, if there are any.
    pub fn run(&self, frame: &Frame, ops: Range<usize>, host: &mut dyn StepHost) -> Result<()> {
        let Some(graphs) = self.graphs.as_ref().filter(|graphs| !graphs.paused.get() && frame.route != Route::Prefill && ops == (0..self.lists.decode.ops.len()))
            else { return self.eager(frame, ops, host) };
        graphs.cycle(|| {
            let mut at = ops.start;
            for section in &graphs.sections {
                self.eager(frame, at..section.ops.start, host)?;
                for gpu in &self.gpus {
                    graphs.run(gpu.rank.gpu, &gpu.stream, section, &frame.tables[gpu.rank.gpu].whole(), || self.section(gpu, frame, &section.ops))
                        .with_context(|| format!("GLM-5.4 launches {:?} on GPU {}", section.ops, gpu.rank.gpu))?;
                }
                at = section.ops.end;
            }
            self.eager(frame, at..ops.end, host)
        })
    }

    /// The launches `ops` on one GPU, none of which needs anyone else.
    fn section(&self, gpu: &Gpu<'a>, frame: &Frame, ops: &Range<usize>) -> Result<()> {
        gpu.stream.device.run(|| self.list(frame).ops[ops.clone()].iter().filter(|op| gpu.rank.gpu == 0 || !op.lead_only())
            .try_for_each(|op| self.local(gpu, frame, op)))
    }

    fn eager(&self, frame: &Frame, ops: Range<usize>, host: &mut dyn StepHost) -> Result<()> {
        for at in ops {
            let op = &self.list(frame).ops[at];
            for gpu in &self.gpus {
                if gpu.rank.gpu > 0 && op.lead_only() { continue; }
                gpu.stream.device.run(|| self.launch(gpu, frame, op, host))
                    .with_context(|| format!("GLM-5.4 launch {at} on GPU {}: {op:?}", gpu.rank.gpu))?;
            }
            if let Some(selections) = &self.selections { self.record_selection(selections, frame, at)?; }
        }
        Ok(())
    }

    fn launch(&self, gpu: &Gpu<'a>, frame: &Frame, op: &Op, host: &mut dyn StepHost) -> Result<()> {
        let (n, stream) = (gpu.rank.gpu, gpu.stream.raw);
        // The host has nothing to do with the padding of a bucket.
        let rows = frame.tables[n].live;
        let buffer = |buf| self.buffer(n, frame.wave, buf);
        match *op {
            Op::SendExperts { logical, physical } => host.send(self.call(gpu, frame, logical, physical)?, stream),
            Op::LandExperts { logical, physical } => host.land(self.call(gpu, frame, logical, physical)?, stream),
            Op::Embed => host.embed(buffer(Buf::Hidden)?, rows, frame.wave, stream),
            Op::Tap { boundary } => host.tap(boundary, buffer(Buf::Hidden)?, rows, stream),
            Op::Head => host.head(buffer(Buf::Input)?, rows, stream),
            Op::Join { join, output } => self.join(gpu, frame, join, output, &gpu.weights, |layer| host.on_card(layer)),
            _ => self.local(gpu, frame, op),
        }
    }

    /// Target and native passes use the same ordered peer exchange. The resident
    /// projection decides whether each rank sends FP32 or BF16 partials.
    fn join(&self, gpu: &Gpu<'a>, frame: &Frame, join: Join, output: Buf, weights: &Weights<'a>,
        on_card: impl Fn(usize) -> bool) -> Result<()> {
        let (n, stream) = (gpu.rank.gpu, gpu.stream.raw);
        let rows = frame.tables[n].live;
        let buffer = |buf| self.buffer(n, frame.wave, buf);
        let exchange = self.exchange.as_ref().context("GLM-5.4 exchanges nothing on one GPU")?;
        let halves = &exchange.halves;
        let encoded = match join {
            Join::Matrix { layer, matrix } => Gpu::encoded_o(weights, layer, matrix)?,
            Join::Experts { .. } => None,
        };
        let turn = gpu.half()?.turns.next();
        // On a Spark layer GPU 1's part is already final in this wave's Shared.
        // Its stream orders both the push and local add before the wave can be reused.
        let own = match join {
            Join::Experts { physical } if n == 1 && !on_card(physical) => buffer(Buf::Shared)?,
            _ if encoded.is_some() => named(&gpu.step, "reduction")?,
            _ => buffer(Buf::Half)?,
        };
        let values = rows * self.cfg.hidden;
        let own = view(own, 0, values * if encoded.is_some() { 4 } else { 2 })?;
        halves.push(n, turn, own.ptr, own.bytes)?;
        halves.wait(n, turn)?;
        let received = halves.recv_buffer(n, turn)?;
        let parts = if n == 0 { [own, received] } else { [received, own] };
        match join {
            Join::Experts { .. } => halves.add(n, parts[0].ptr, parts[1].ptr, view(buffer(output)?, 0, values * 2)?.ptr, values),
            Join::Matrix { layer, matrix } => {
                let shape = matrix_shape(&self.cfg, layer, matrix, self.gpus.len());
                if let Some(weight) = encoded {
                    let add = exchange.add_o.as_ref().context("missing FP32 O exchange")?;
                    // Values consumed Attention before ProjectHalf. Join immediately follows on the same
                    // stream, before any other layer or wave can reuse this step arena.
                    let workspace = named(&gpu.step, "attention")?;
                    // SAFETY: peer wait orders the receive slot. Attention is disjoint from reduction and Delta.
                    return unsafe { gpu.projections.join_encoded_partials(add, weight, shape, rows, parts, workspace,
                        buffer(output)?, stream) };
                }
                let sum = named(&gpu.step, "reduction")?;
                // SAFETY: the stream wait orders the peer rows, and both buffers live until drain.
                unsafe { gpu.projections.join(weights, shape, layer, matrix, rows, parts, sum, buffer(output)?, stream) }
            }
        }
    }

    /// What only the GPUs do.
    fn local(&self, gpu: &Gpu<'a>, frame: &Frame, op: &Op) -> Result<()> {
        self.local_with(gpu, frame, op, &gpu.weights, |buf| self.buffer(gpu.rank.gpu, frame.wave, buf))
    }

    fn local_with(&self, gpu: &Gpu<'a>, frame: &Frame, op: &Op, weights: &Weights<'a>,
        buffer: impl Fn(Buf) -> Result<Buffer>) -> Result<()> {
        let (n, gpus) = (gpu.rank.gpu, self.gpus.len());
        let tables = &frame.tables[n];
        // The GPUs exchange the rows that count; the launches take those of the bucket and the count.
        let (rows, count, stream) = (tables.rows, tables.live, gpu.stream.raw);
        let live = (frame.route != Route::Prefill).then_some(gpu.live);
        let library = gpu.stream.device.library;
        let bound = if frame.route == Route::Prefill { &gpu.prefill } else { &gpu.decode };
        let exchange = || self.exchange.as_ref().context("GLM-5.4 exchanges nothing on one GPU");
        let shape_of = |layer, matrix| matrix_shape(&self.cfg, layer, matrix, gpus);
        let sum = || if gpus == 2 { named(&gpu.step, "reduction").map(Some) } else { Ok(None) };
        match *op {
            Op::Program { .. } => {
                let launch = |shape: &Shape| {
                    let address = |buf| {
                        let buffer = buffer(buf)?;
                        Ok(view(buffer, offset(&self.cfg, buf, shape, gpus), 1)?.ptr)
                    };
                    // SAFETY: the buffers hold the rows of the largest step on this device, and `Drop` drains first.
                    unsafe { bound.launch(op, shape, address, live.map(|live| live.all.live_rows_ptr()), stream) }
                };
                if op.per_sequence() { tables.sequences.iter().try_for_each(launch) } else { launch(&tables.whole()) }
            }
            Op::Project { layer, matrix, input, output } => {
                // SAFETY: as above; the list never gives a matrix the same buffer for both.
                unsafe { gpu.projections.launch(weights, shape_of(layer, matrix), layer, matrix, live, rows, buffer(input)?, sum()?,
                    buffer(output)?, stream) }
            }
            Op::ProjectPair { layer, matrices, input, outputs } => {
                // SAFETY: as above.
                unsafe { gpu.projections.launch_stack(weights, shape_of(layer, matrices[0]), layer, &matrices, live, rows, buffer(input)?,
                    &[buffer(outputs[0])?, buffer(outputs[1])?], stream) }
            }
            Op::ProjectHalf { layer, matrix, input, output } => {
                let sum = sum()?.context("a half on one GPU")?;
                if let Some(weight) = Gpu::encoded_o(weights, layer, matrix)? {
                    // SAFETY: Join reads reduction next, with stable addresses through capture and replay.
                    return unsafe { gpu.projections.encoded_partial(weight, shape_of(layer, matrix), live, rows, buffer(input)?, sum, stream) };
                }
                // SAFETY: as above.
                unsafe { gpu.projections.half(weights, shape_of(layer, matrix), layer, matrix, live, rows, buffer(input)?, sum,
                    buffer(output)?, stream) }
            }
            Op::PackRows { target, ref columns } => {
                let pitch = super::memory::row_bytes(&self.cfg, target, gpus).expect("a row plane");
                let width = columns.len() * 2;
                let target = view(buffer(target)?, columns.start * 2, (rows - 1) * pitch + width)?;
                let source = view(buffer(Buf::Stage)?, 0, rows * width)?;
                // SAFETY: two buffers of one arena, ordered on the stream that wrote the source.
                unsafe { library.copy_device_rows_async(target, source, width, rows, pitch, width, stream) }
            }
            Op::SelectRoutes { layer } => {
                let bias = weights.buffer(&router_bias(&self.cfg, layer))?;
                // SAFETY: logits and routes hold `rows` rows of this step.
                unsafe {
                    let (logits, ids, weights) = (buffer(Buf::RouterLogits)?.ptr, buffer(Buf::RouteIds)?.ptr, buffer(Buf::RouteWeights)?.ptr);
                    let (none, scale) = (std::ptr::null(), self.cfg.routed_scale as f32);
                    match live {
                        Some(live) => library.router_select_live(logits, bias.ptr, none, none, ids, weights, rows, self.cfg.experts, self.cfg.topk,
                            scale, true, live.all.live_rows_ptr(), stream),
                        None => library.router_select(logits, bias.ptr, none, none, ids, weights, rows, self.cfg.experts, self.cfg.topk, scale, true, stream),
                    }
                }
            }
            Op::SendExperts { .. } | Op::LandExperts { .. } | Op::Join { .. } | Op::Embed | Op::Tap { .. } | Op::Head => bail!("{op:?} needs the host"),
            Op::Seal { bank, second, after } => {
                let (bms, seals) = (gpu.bms()?, frame.seals.as_ref().context("a seal outside of prefill")?);
                bms.seal(&gpu.cache.layout, seals, bank, second, after)
            }
            Op::Share => {
                let halves = &exchange()?.halves;
                if n == 0 {
                    let to = self.buffer(1, frame.wave, Buf::Hidden)?;
                    halves.push_to(0, DIRECT, buffer(Buf::Hidden)?.ptr, view(to, 0, count * self.cfg.hidden * 2)?.ptr, count * self.cfg.hidden * 2)?;
                } else {
                    halves.signal(1, DIRECT)?;
                }
                halves.wait(n, DIRECT)
            }
            Op::Push { swap, slot } => {
                let attention = &exchange()?.attention;
                match swap {
                    // The rows of all heads; this GPU's half of them is in its own buffer already.
                    Swap::Queries => {
                        let row = super::memory::row_bytes(&self.cfg, Buf::Queries { slot }, gpus).expect("a row plane");
                        attention.push_query(n, slot, buffer(Buf::OwnQueries { slot })?.ptr, row, count)
                    }
                    Swap::Candidates => attention.push_candidates(n, slot, buffer(Buf::Scores)?.ptr, buffer(Buf::Picks)?.ptr, count),
                    Swap::Heads => attention.push_partial(n, slot, buffer(Buf::HeadPart(Heads::Peer))?.ptr, buffer(Buf::HeadMass(Heads::Peer))?.ptr, count),
                }
            }
            Op::Wait { swap, slot } => {
                let attention = &exchange()?.attention;
                match swap {
                    Swap::Queries => attention.wait_query(n, slot).map(drop),
                    Swap::Candidates => attention.wait_candidates(n, slot).map(drop),
                    Swap::Heads => attention.wait_partial(n, slot).map(drop),
                }
            }
            Op::Gather { bank, keys, second } => {
                let (unit, _) = frame.gathered.as_ref().context("a gather outside of prefill")?;
                let half = gpu.half()?;
                let table = named(&half.context, "gather")?;
                let windows = named(&half.context, &format!("gather_windows.{}", frame.wave - 1))?;
                for (owner, other) in self.gpus.iter().enumerate() {
                    let of = |table: Buffer| view(table, owner * table.bytes / 2, table.bytes / 2);
                    let copy = |keys: bool, pool: Buffer, table: Buffer, pages: usize, first: usize, base: usize| {
                        if pages == 0 { return Ok(()); }
                        ensure!(pages * 4 <= table.bytes, "GLM-5.4 gathers {pages} pages with a list of {} bytes", table.bytes);
                        let staging = named(&half.staging, if keys { "index" } else { "kv" })?;
                        let staging = view(staging, base, staging.bytes - base)?;
                        // SAFETY: both pools and the staging buffer have these pages. What wrote the other GPU's was queued there
                        // before a push that this stream has waited for.
                        unsafe { bound.gather(keys, pool.ptr, table.ptr, staging.ptr, pages, first, stream) }
                    };
                    copy(false, other.cache.bank(bank)?, of(table)?, unit.pages(owner, second), owner, 0)?;
                    if let Some(keys) = keys { copy(true, other.cache.index_bank(keys)?, of(table)?, unit.pages(owner, second), owner, 0)?; }
                    if second {
                        copy(false, other.cache.bank(bank)?, of(windows)?, unit.window[owner].len(), unit.window_place(owner) - half.staging_pages,
                            half.staging_pages * gpu.cache.layout.page_bytes)?;
                    }
                }
                // Copy only each member’s partial prefix. Its owner may already be storing the new rows.
                let parts = if second { 3..4 } else if keys.is_some() { 0..3 } else { 0..1 };
                for (plane, owner, block) in parts.flat_map(|plane| unit.tails(plane, &gpu.cache.layout).map(move |(owner, block)| (plane, owner, block))) {
                    let other = &self.gpus[owner].cache;
                    let (pool, staging) = if let (1 | 2, Some(keys)) = (plane, keys) { (other.index_bank(keys)?, "index") } else { (other.bank(bank)?, "kv") };
                    let (from, to) = (view(pool, block.from, block.bytes)?, view(named(&half.staging, staging)?, block.to, block.bytes)?);
                    // SAFETY: as for the whole pages. No other launch writes these rows of the page.
                    unsafe { library.copy_d2d_2d_async(to, block.bytes, from, block.bytes, block.bytes, 1, stream)?; }
                }
                Ok(())
            }
            Op::Store { bank, keys, second } => {
                let (_, counts) = frame.gathered.as_ref().context("a store outside of prefill")?;
                let half = gpu.half()?;
                let table = named(&half.context, &format!("commit.{}", frame.wave - 1))?;
                let list = table.bytes / 12;
                let copy = |plane: usize, staging: &str, pool: Buffer| {
                    if counts[n][plane] == 0 { return Ok(()); }
                    let part = |part| view(table, (3 * plane + part) * list, counts[n][plane] * 8).map(|buffer| buffer.ptr.cast_const());
                    // SAFETY: the lists name blocks inside both buffers, and stay until this unit has ended.
                    unsafe { library.cuda_kv_cache_write_blocks_async(named(&half.staging, staging)?.ptr, pool.ptr, part(0)?, part(1)?, part(2)?,
                        counts[n][plane], stream) }
                };
                if second { return copy(3, "kv", gpu.cache.bank(bank)?); }
                copy(0, "kv", gpu.cache.bank(bank)?)?;
                if let Some(keys) = keys { for plane in [1, 2] { copy(plane, "index", gpu.cache.index_bank(keys)?)?; } }
                Ok(())
            }
        }
    }

    /// Fills the caches, the rows of all steps and the scratch with `value`: what a launch or a copy leaves out is then not
    /// there from an earlier run, whose engine may have had the same memory.
    #[cfg(test)]
    pub(super) fn poison(&self, value: u8) -> Result<()> {
        self.drain()?;
        for gpu in &self.gpus {
            // The engine writes these two only when it is made.
            let kept = [Buf::Axes, Buf::RowIndex].into_iter().map(|buf| {
                let buffer = gpu.buffer(0, buf)?;
                let mut data = vec![0; buffer.bytes];
                gpu.stream.copy_d2h(&mut data, buffer)?;
                Ok((buffer, data))
            }).collect::<Result<Vec<_>>>()?;
            let staging = gpu.half.iter().map(|half| &half.staging);
            let arenas = std::iter::once(&gpu.step).chain(&gpu.waves).chain(staging).map(|arena| arena.allocation().buffer);
            for buffer in arenas.chain([gpu.scratch.buffer, gpu.cache.records(), gpu.cache.keys()]) { poison(gpu.stream.device, buffer, value)?; }
            for buffer in gpu.bms.iter().flat_map(|bms| bms.pages.buffers()) { poison(gpu.stream.device, buffer, value)?; }
            gpu.projections.poison(gpu.stream.device, value)?;
            for (buffer, data) in kept { gpu.stream.device.run(|| gpu.stream.device.library.copy_h2d(buffer, &data))?; }
        }
        Ok(())
    }

    /// One matrix alone, on GPU 0, with `value` in all that the launch before has left between its steps.
    #[cfg(test)]
    pub(super) fn project(&self, layer: usize, matrix: super::schedule::Matrix, prefill: bool, rows: usize, input: Buffer, output: Buffer, value: u8) -> Result<()> {
        let gpu = self.lead();
        self.drain()?;
        gpu.projections.poison(gpu.stream.device, value)?;
        if !prefill { self.count_rows(rows, rows)?; }
        // SAFETY: the caller drains the stream before it frees or reads them.
        gpu.stream.device.run(|| unsafe { gpu.projections.launch(&gpu.weights, matrix_shape(&self.cfg, layer, matrix, 1), layer, matrix,
            (!prefill).then_some(gpu.live), rows, input, None, output, gpu.stream.raw) })
    }

    /// The whole buffer behind an operand on GPU `n`.
    pub fn buffer(&self, n: usize, wave: usize, buf: Buf) -> Result<Buffer> {
        let gpu = &self.gpus[n];
        let received = |slot| self.exchange.as_ref().context("GLM-5.4 exchanges nothing on one GPU")?.attention.buffers(n, slot);
        let rows = |buf, ptr| {
            let row = super::memory::row_bytes(&self.cfg, buf, self.gpus.len()).expect("a row plane");
            Buffer { ptr, bytes: self.layout.decode_rows * row, device_id: gpu.stream.device.id, flags: 0 }
        };
        Ok(match buf {
            Buf::Queries { slot } => rows(buf, received(slot)?.query),
            Buf::OwnQueries { slot } => {
                let all = rows(buf, received(slot)?.query);
                let own = n * all.bytes / self.layout.decode_rows / 2;
                view(all, own, all.bytes - own)?
            }
            Buf::AllScores { slot } => rows(buf, received(slot)?.scores),
            Buf::AllPicks { slot } => rows(buf, received(slot)?.indices),
            Buf::PartOf { gpu, .. } if gpu == n => return self.buffer(n, wave, Buf::HeadPart(Heads::Own)),
            Buf::MassOf { gpu, .. } if gpu == n => return self.buffer(n, wave, Buf::HeadMass(Heads::Own)),
            Buf::PartOf { slot, .. } => rows(buf, received(slot)?.partial),
            Buf::MassOf { slot, .. } => rows(buf, received(slot)?.lse),
            _ => {
                let whole = gpu.buffer(wave, buf)?;
                let start = inner(&self.cfg, buf, self.layout.decode_rows);
                view(whole, start, whole.bytes - start)?
            }
        })
    }

    fn call(&self, gpu: &Gpu<'a>, frame: &Frame, logical: usize, physical: usize) -> Result<ExpertCall> {
        let n = gpu.rank.gpu;
        let buffer = |buf| self.buffer(n, frame.wave, buf);
        Ok(ExpertCall { gpu: n, wave: frame.wave, logical, physical, rows: frame.tables[n].live, input: buffer(Buf::Wire)?,
            route_ids: buffer(Buf::RouteIds)?, route_weights: buffer(Buf::RouteWeights)?, scratch: buffer(Buf::RouterLogits)?,
            shared: buffer(Buf::Shared)?, out: buffer(if self.gpus.len() == 2 { Buf::Half } else { Buf::Delta })? })
    }
}

impl<'a> Gpu<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(programs: &'a Programs<'a>, cfg: &GlmLoopConfig, lists: &Lists, rank: Rank, decode_route: Route, part: Part<'a, '_>, plan: &Plan<'_>,
        rows: usize, dmabuf_kv: bool) -> Result<Self> {
        let Part { device, weights, card, step, pair } = part;
        // Both lists have the same matrices.
        let projections = Projections::load(device, programs, cfg, &lists.decode, &weights, rank.gpus, card, plan.precision, rows,
            &effective_zero_waste_row_buckets(plan.decode_rows))?;
        let quantize = Fp8QuantizeGrid::new(device.run(|| device.library.sm_count())?, None)?;
        let bind = |list, route| device.run(|| Bound::new(programs, cfg, list, route, rank, quantize));
        let (decode, prefill) = (bind(&lists.decode, decode_route)?, bind(&lists.prefill, Route::Prefill)?);
        let scratch = decode.scratch_bytes().max(prefill.scratch_bytes()) as usize;
        ensure!(scratch <= plan.programs.scratch, "GLM-5.4's programs take {scratch} bytes of scratch, the plan has {}", plan.programs.scratch);
        let arena = |layout| DeviceArena::new(device, layout, ArenaTag::workspace("glm54/step"));
        let uploads = pair.as_ref().map(|pair| pair.uploads.clone());
        let half = pair.map(|pair| {
            let half = Half { context: arena(pair.workspace)?, staging: DeviceArena::new(device, pair.staging, ArenaTag::workspace("glm54/staging"))?,
                staging_pages: pair.staging_pages, turns: Turns::default(), gathered: RefCell::default() };
            Ok::<_, anyhow::Error>(half)
        }).transpose()?;
        let waves = step.waves.into_iter().map(|(_, layout)| arena(layout)).collect::<Result<Vec<_>>>()?;
        let header = named(waves.first().context("GLM-5.4 has no wave")?, "step_header")?;
        let live = Live { all: DecodeStepHeaderDeviceRef::from_buffer(header)?, rest: DecodeStepHeaderDeviceRef::from_buffer(view(header, 16, 16)?)? };
        let mut out = Self {
            step: arena(step.step)?,
            waves, live,
            scratch: Allocation::new(device, scratch.max(16), Tag::workspace("glm54/scratch"))?,
            cache: Cache::new_with_dmabuf(device, plan.cache.clone(), dmabuf_kv)?,
            stream: Rc::new(Stream::new(device)?),
            rank, weights, projections, decode, prefill, half, bms: None, uploaded: Vec::new(),
        };
        if cfg.kv_cache.is_bms() {
            let cache = &mut out.cache;
            let bms = Bms::new(device, out.stream.raw, programs, cfg, &cache.layout, |bank| cache.bank(bank), plan.sequences, plan.decode_rows, plan.prefill_rows)?;
            cache.open = Some(bms.pages.open.clone());
            out.bms = Some(Rc::new(bms));
        }
        // Pinned memory for every table, before one GPU can wait for the other.
        for (wave, (_, uploads)) in step.uploads.iter().enumerate() {
            for (id, name, part) in pinned_tables(uploads) { out.uploaded.push((id, view(out.wave_buffer(wave, name)?, part.start, part.len())?)); }
        }
        if let (Some(uploads), Some(half)) = (uploads, &out.half) {
            for (id, name, part) in pinned_tables(&uploads) { out.uploaded.push((id, view(named(&half.context, name)?, part.start, part.len())?)); }
        }
        for &(_, table) in &out.uploaded { out.reserve(table)?; }
        let axes = mrope_axes(cfg.mrope_section).into_iter().map(i32::from).collect::<Vec<_>>();
        let index = (0..rows as i64).collect::<Vec<_>>();
        for (buf, data) in [(Buf::Axes, bytes(&axes)), (Buf::RowIndex, bytes(&index))] {
            let buffer = out.buffer(0, buf)?;
            device.run(|| device.library.copy_h2d(buffer, data))?;
        }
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

    pub fn rank_device(&self) -> RankDevice { RankDevice { device: self.stream.device.id, stream: self.stream.raw } }

    /// Prefill wave arenas on this GPU, in flight-slot order (`0..engine.waves()`).
    pub fn prefill_waves(&self) -> &[DeviceArena<'a, arena_class::ReadWrite>] { &self.waves[1..] }

    fn bms(&self) -> Result<&Bms<'a>> { self.bms.as_deref().context("GLM-5.4 has no BMS records") }

    fn half(&self) -> Result<&Half<'a>> { self.half.as_ref().context("GLM-5.4 on one GPU has no such buffers") }

    /// Both ProjectHalf and Join choose the wire format solely from the resident matrix.
    fn encoded_o<'w>(weights: &'w Weights<'a>, layer: usize, matrix: Matrix) -> Result<Option<&'w CoreWeights<'a>>> {
        if matrix == Matrix::O {
            if let Loaded::Encoded(weight) = weights.matrix(layer, matrix)? { return Ok(Some(weight)); }
        }
        Ok(None)
    }

    /// A buffer of a step's own arena.
    pub fn wave_buffer(&self, wave: usize, name: &str) -> Result<Buffer> {
        named(self.waves.get(wave).with_context(|| format!("GLM-5.4 has no wave {wave}"))?, name)
    }

    fn buffer(&self, wave: usize, buf: Buf) -> Result<Buffer> {
        match field(buf) {
            Some((Arena::Wave, name)) => return self.wave_buffer(wave, &name),
            Some((Arena::Step, name)) => return named(&self.step, &name),
            Some((Arena::Context, name)) => return named(&self.half()?.context, &name),
            Some((Arena::Staging, name)) => return named(&self.half()?.staging, &name),
            None => {}
        }
        match buf {
            Buf::Records(bank) => self.cache.bank(bank),
            Buf::IndexKeys(bank) => self.cache.index_bank(bank),
            Buf::OpenRows(bank) => self.bms()?.pages.open.bank(bank),
            Buf::OpenSlots => self.bms()?.pages.slots(wave == 0),
            Buf::LaunchRows => Ok(self.bms()?.pages.launch_rows.buffer),
            Buf::Weight(weight) => self.weights.weight(weight),
            Buf::CosSin => self.weights.buffer("cos_sin"),
            Buf::Scratch | Buf::TopkScratch => Ok(self.scratch.buffer),
            other => bail!("{other:?} has no place"),
        }
    }

    /// Writes a table behind the work already queued, which may still read the last one.
    pub(super) fn write(&self, wave: usize, buf: Buf, data: &[u8]) -> Result<()> { self.upload(self.buffer(wave, buf)?, data) }

    /// `buffer` is the whole table, for which the pinned copy has room from the start.
    fn upload(&self, buffer: Buffer, data: &[u8]) -> Result<()> {
        // SAFETY: a live buffer of this device; the call stages `data` before it returns.
        self.stream.device.run(|| unsafe { self.stream.device.library.copy_h2d_ordered(buffer, data, self.stream.raw) })
    }

    /// Uploads what the gathers and stores of a prefill unit copy, and gives the numbers of blocks to store.
    fn upload_gathered(&self, slot: usize, unit: &Gathered) -> Result<[usize; 4]> {
        let half = self.half()?;
        let context = &half.context;
        let list = |name: &str, owner: usize, pages: &[i32]| {
            let table = named(context, name)?;
            self.upload(view(table, owner * table.bytes / 2, table.bytes / 2)?, bytes(pages))
        };
        for owner in 0..2 {
            list(&format!("gather_windows.{slot}"), owner, &unit.window[owner])?;
            // The units of a call share this one. Uploading it again would wait for the unit in front.
            let last = &mut half.gathered.borrow_mut()[owner];
            if *last != unit.history[owner] {
                list("gather", owner, &unit.history[owner])?;
                last.clone_from(&unit.history[owner]);
            }
        }
        let table = named(context, &format!("commit.{slot}"))?;
        let (lists, counts) = unit.store_table(self.rank.gpu, &self.cache.layout, table.bytes / 12 / 8)?;
        self.upload(table, bytes(&lists))?;
        Ok(counts)
    }
}

/// Nothing may be queued that uses `buffer`.
#[cfg(test)]
pub(super) fn poison(device: Device<'_>, buffer: Buffer, value: u8) -> Result<()> {
    let part = vec![value; buffer.bytes.min(16 << 20)];
    device.run(|| (0..buffer.bytes).step_by(part.len()).try_for_each(|at| {
        let bytes = part.len().min(buffer.bytes - at);
        device.library.copy_h2d(view(buffer, at, bytes)?, &part[..bytes])
    }))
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
mod tests {
    use super::*;
    use crate::families::glm54::memory::row_bytes;
    use cuteafd_core::MlaKvLayout as Kv;
    use cuteafd_loader_glm54::families::glm54::{testing, StepShape};

    /// The planner's buffers are as long as the rows and tables that the engine puts into them.
    #[test]
    fn the_planned_buffers_hold_what_the_launches_use() {
        let cfg = GlmLoopConfig::from_hf(&testing::config()).unwrap();
        for (gpus, gpu) in [(1, 0), (2, 0), (2, 1)] {
            let shape = StepShape { gpus, gpu, decode_rows: 128, prefill_rows: 2752, waves: 3, context: 1 << 20, sequences: 16 };
            let layout = shape.layout(&cfg).unwrap();
            let pair = (gpus == 2).then(|| ContextLayout::new(&cfg, &shape).unwrap());
            let plan = LayerPlan::new(&cfg);
            for phase in [Phase::Decode, Phase::Prefill] {
                let schedule = if gpus == 1 { Schedule::new(&cfg, &plan, &[]) } else { Schedule::pair(&cfg, &plan, &[], phase) };
                if gpus == 2 {
                    use super::super::schedule::Kernel;
                    let mut attention_live = false;
                    for (at, op) in schedule.ops.iter().enumerate() {
                        match op {
                            Op::Program { kernel, pointers, .. } => {
                                for &(name, buf) in pointers {
                                    if buf != Buf::Attention { continue; }
                                    if name == "out" {
                                        assert!(matches!(kernel, Kernel::Combine | Kernel::Attention | Kernel::LoopAttention));
                                        attention_live = true;
                                    } else {
                                        assert!(attention_live, "read of clobbered Attention at {at}");
                                    }
                                }
                            }
                            Op::ProjectHalf { layer, matrix: Matrix::O, input: Buf::Values, .. } => {
                                assert!(matches!(schedule.ops[..at].last(), Some(Op::Program { kernel: Kernel::Values, pointers, .. })
                                    if pointers.contains(&("a", Buf::Attention)) && pointers.contains(&("out", Buf::Values))));
                                assert!(matches!(schedule.ops.get(at + 1),
                                    Some(Op::Join { join: Join::Matrix { layer: next, matrix: Matrix::O }, output: Buf::Delta }) if next == layer));
                                attention_live = false;
                            }
                            Op::ProjectHalf { matrix: Matrix::O, .. } => panic!("O must read Values"),
                            Op::Project { input, .. } | Op::ProjectHalf { input, .. } | Op::ProjectPair { input, .. } =>
                                assert!(attention_live || *input != Buf::Attention, "read of clobbered Attention at {at}"),
                            _ => {}
                        }
                    }
                }
                let mut bufs = std::collections::BTreeSet::new();
                for op in schedule.ops.iter().filter(|op| gpu == 0 || !op.lead_only()) {
                    match op {
                        Op::Program { pointers, .. } => bufs.extend(pointers.iter().map(|&(_, buf)| buf)),
                        &(Op::Project { input, output, .. } | Op::ProjectHalf { input, output, .. }) => bufs.extend([input, output]),
                        &Op::ProjectPair { input, outputs, .. } => bufs.extend([input, outputs[0], outputs[1]]),
                        &Op::Join { output, .. } => bufs.extend([Buf::Half, output]),
                        Op::PackRows { .. } => bufs.extend([Buf::RankRows, Buf::Stage]),
                        Op::SelectRoutes { .. } => bufs.extend([Buf::RouterLogits, Buf::RouteIds, Buf::RouteWeights]),
                        Op::Embed | Op::Head | Op::Tap { .. } | Op::Share => bufs.extend([Buf::Hidden, Buf::Input]),
                        Op::SendExperts { .. } | Op::LandExperts { .. } => bufs.extend([Buf::Wire, Buf::Shared, Buf::Delta]),
                        Op::Push { .. } | Op::Wait { .. } | Op::Gather { .. } | Op::Store { .. } | Op::Seal { .. } => {}
                    }
                }
                let decode = phase == Phase::Decode;
                for (n, (_, wave)) in layout.waves.iter().enumerate().filter(|&(n, _)| gpus == 1 || decode == (n == 0)) {
                    let rows = if n == 0 { 128 } else { 2752 };
                    // Two operands may share a buffer: one ends it.
                    let mut ends = std::collections::BTreeMap::<String, (usize, usize)>::new();
                    for &buf in &bufs {
                        let Some((arena, name)) = field(buf) else { continue };
                        let (found, rows) = match arena {
                            Arena::Wave => (wave.view(&name), rows),
                            Arena::Step => (layout.step.view(&name), 2752),
                            Arena::Context => (pair.as_ref().unwrap().workspace.view(&name), 128),
                            Arena::Staging => (pair.as_ref().unwrap().staging.view(&name), 0),
                        };
                        let found = found.unwrap_or_else(|| panic!("the plan has no {name} on GPU {gpu} of {gpus}")).bytes();
                        let Some(row) = row_bytes(&cfg, buf, gpus) else { continue };
                        let needed = inner(&cfg, buf, 128) + rows * row;
                        let end = ends.entry(name).or_default();
                        *end = (found, end.1.max(needed));
                    }
                    for (name, (found, needed)) in ends { assert_eq!(found, needed, "{name} on GPU {gpu} of {gpus}"); }
                    // One table per row in decode; per sequence in prefill, at most 16 of them.
                    let columns = WindowPages::new(&cfg, gpus).table_width(128);
                    let pages = 16384 / if decode { gpus } else { 1 };
                    let tables = if n == 0 { (128 * pages * 4, 128 * columns * 4) } else { (16 * pages * 4, 0) };
                    assert!(wave.view("page_table").unwrap().bytes() >= tables.0, "{gpus} GPUs");
                    assert!(wave.view("window_table").unwrap().bytes() >= tables.1);
                }
            }
            let Some(pair) = pair else { continue };
            // Engines address the received rows with these widths.
            let row = |buf| row_bytes(&cfg, buf, 2).unwrap() as u64;
            assert_eq!(row(Buf::Queries { slot: 0 }), 2 * pair.exchange.query_row_bytes);
            assert_eq!(row(Buf::AllScores { slot: 0 }) + row(Buf::AllPicks { slot: 0 }), 2 * pair.exchange.candidate_row_bytes);
            assert_eq!(row(Buf::PartOf { gpu: 0, slot: 0 }) + row(Buf::MassOf { gpu: 0, slot: 0 }), pair.exchange.partial_row_bytes);
            assert!(layout.step.view("reduction").unwrap().bytes() >= 2752 * cfg.hidden * 4);
        }
    }

    /// Wherever a unit begins and ends, its copy lists fit into the planned tables.
    #[test]
    fn the_copies_of_a_unit_fit_into_their_tables() {
        let cfg = GlmLoopConfig::from_hf(&testing::config()).unwrap();
        let shape = StepShape { gpus: 2, gpu: 0, decode_rows: 64, prefill_rows: 2752, waves: 2, context: 1 << 13, sequences: 2 };
        let pair = ContextLayout::new(&cfg, &shape).unwrap();
        let cache = CacheLayout::new(&cfg, 2, 128, 2, 2752).unwrap();
        let layout = Layout { history_pages: 128, context: 1 << 13, topk: cfg.index_topk, decode_rows: 64 };
        let bytes = |name: &str| pair.workspace.view(name).unwrap().bytes();
        for start in [0, 1, 63, 64, 65, 127, 128, 1000, (1 << 13) - 2752] {
            for rows in [1, 63, 64, 65, 2751, 2752] {
                let mut pool = WindowPool::new(WindowPages::new(&cfg, 2), 2, layout.first_window_page(), cache.window_pages).unwrap();
                for at in (0..start).step_by(2752) { pool.reserve(0, at, 2752.min(start - at)).unwrap(); }
                pool.reserve(0, start, rows).unwrap();
                let pages = (0..128).collect::<Vec<_>>();
                let rope = Default::default();
                let unit = Gathered::new(&layout, &pool, &[Span { slot: 0, pages: &pages, start, rows, rope: &rope }],
                    pair.staging_pages..pair.staging.view("kv").unwrap().bytes() / cache.page_bytes).unwrap();
                for gpu in 0..2 {
                    assert!(unit.history[gpu].len() * 4 <= bytes("gather") / 2 && unit.window[gpu].len() * 4 <= bytes("gather_windows.1") / 2);
                    let (table, counts) = unit.store_table(gpu, &cache, bytes("commit.1") / 96).unwrap();
                    assert_eq!(table.len() * 8, bytes("commit.1"));
                    // Every block stays in its page, and all together are the rows of this GPU.
                    let limit = table.len() / 12;
                    let sum = |plane: usize| table[(3 * plane + 2) * limit..][..counts[plane]].iter().sum::<u64>() as usize;
                    let own = (start..start + rows).filter(|row| row / 64 % 2 == gpu).count();
                    assert_eq!([0, 1, 2].map(sum), [656, 128, 4].map(|row| own * row));
                    // Of the window, the pages that the next row still reads.
                    let live = (start.max((start + rows).saturating_sub(127) / 64 * 64)..start + rows).filter(|row| row / 64 % 2 == gpu).count();
                    assert_eq!(sum(3), live * 656, "rows {start}..{}", start + rows);
                    let staged = pair.staging.view("kv").unwrap().bytes() as u64;
                    assert!((0..counts[3]).all(|n| table[9 * limit + n] + table[11 * limit + n] <= staged
                        && table[10 * limit + n] >= (layout.first_window_page() * cache.page_bytes) as u64));
                }
            }
        }
    }

    /// The other GPU may still be gathering when the owner of a page stores the unit's rows into it. So no byte is in both, in
    /// any format, and all bytes of the rows in front of the unit are gathered.
    #[test]
    fn what_a_layer_gathers_is_not_what_it_stores() {
        let hf = GlmLoopConfig::from_hf(&testing::config()).unwrap();
        for kv_cache in [Kv::Fp8, Kv::Bf16, Kv::I8, Kv::I8RopeI8, Kv::I4, Kv::I4RopeI8] {
            let cfg = GlmLoopConfig { kv_cache, ..hf.clone() };
            let cache = CacheLayout::new(&cfg, 2, 32, 1, 256).unwrap();
            let layout = Layout { history_pages: 32, context: 1 << 12, topk: cfg.index_topk, decode_rows: 64 };
            let (page, keys) = (cache.page_bytes, cache.index_page_bytes);
            for start in [1, 63, 64, 65, 127, 200, 250, 1000] {
                for rows in [1, 3, 64, 190] {
                    let mut pool = WindowPool::new(WindowPages::new(&cfg, 2), 1, layout.first_window_page(), cache.window_pages).unwrap();
                    for at in (0..start).step_by(256) { pool.reserve(0, at, 256.min(start - at)).unwrap(); }
                    pool.reserve(0, start, rows).unwrap();
                    let (pages, rope) = ((0..64).collect::<Vec<_>>(), Default::default());
                    let unit = Gathered::new(&layout, &pool, &[Span { slot: 0, pages: &pages, start, rows, rope: &rope }],
                        64..64 + 2 * cache.window_pages).unwrap();
                    for owner in 0..2 {
                        let (table, counts) = unit.store_table(owner, &cache, 4).unwrap();
                        let stored = |planes: &[usize]| planes.iter().flat_map(|plane| (0..counts[*plane]).map(|n| {
                            let part = |part| table[(3 * plane + part) * 4 + n] as usize;
                            part(1)..part(1) + part(2)
                        }).collect::<Vec<_>>()).collect::<Vec<_>>();
                        let gathered = |list: &[i32], bytes: usize, planes: &[usize]| list.iter().map(|&id| id as usize * bytes..(id as usize + 1) * bytes)
                            .chain(planes.iter().flat_map(|&plane| unit.tails(plane, &cache)).filter(|&(of, _)| of == owner)
                                .map(|(_, block)| block.from..block.from + block.bytes)).collect::<Vec<_>>();
                        let history = &unit.history[owner][..unit.pages(owner, false)];
                        let front = |from: usize| (from..start).filter(|row| row / 64 % 2 == owner).count();
                        // The window's pages begin with the one that row `start - 127` is on.
                        let window = start.saturating_sub(127) / 64 * 64;
                        for (gathered, stored, bytes) in [(gathered(history, page, &[0]), stored(&[0]), front(0) * page / 64),
                            (gathered(history, keys, &[1, 2]), stored(&[1, 2]), front(0) * keys / 64),
                            (gathered(&unit.window[owner], page, &[3]), stored(&[3]), front(window) * page / 64)] {
                            assert_eq!(gathered.iter().map(Range::len).sum::<usize>(), bytes, "{kv_cache:?}, rows {start}..{}, GPU {owner}", start + rows);
                            for g in &gathered { for s in &stored { assert!(g.end <= s.start || s.end <= g.start, "{kv_cache:?}, rows {start}..: {g:?} and {s:?}"); } }
                        }
                    }
                }
            }
        }
    }

    /// However a unit's rows are shared out among its sequences, their window tables fit into the planned buffer.
    #[test]
    fn packed_window_tables_fit() {
        let cfg = GlmLoopConfig::from_hf(&testing::config()).unwrap();
        let shape = StepShape { gpus: 1, gpu: 0, decode_rows: 64, prefill_rows: 2752, waves: 1, context: 1 << 16, sequences: 16 };
        let planned = shape.layout(&cfg).unwrap().waves[1].1.view("window_table").unwrap().bytes() / 4;
        let pages = WindowPages::new(&cfg, 1);
        for parts in 1..=16usize {
            // One long part and short ones: every short one adds the most columns a row can.
            for short in [1usize, 2, 63, 64, 65, 66, 130] {
                let Some(long) = 2752usize.checked_sub((parts - 1) * short).filter(|&rows| rows > 0) else { continue };
                assert!((parts - 1) * pages.table_width(short) + pages.table_width(long) <= planned, "{parts} parts of {short}");
            }
        }
    }
}
