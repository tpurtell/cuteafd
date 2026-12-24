//! Runs the launch list on one GPU. What needs the host, the experts or the drafter goes through [`StepHost`].
use super::{
    memory::{field, offset, Arena},
    programs::{Bound, Route},
    projections::Projections,
    schedule::{Buf, Op, Schedule, Shape},
    tables::{Layout, StepTables},
    weights::{matrix_shape, router_bias, Weights},
    window::WindowPool,
};
use crate::shared::{launch_grid::Fp8QuantizeGrid, memory::{device::{Allocation, Device, Stream}, weight_arena::DeviceArena, Tag}, prefix::view};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{arena_class, ArenaTag};
use cuteafd_ffi::{programs::Programs, CuteafdDeviceBuffer as Buffer};
use cuteafd_loader_glm54::families::glm54::{
    dense::{DenseCard, DensePrecision}, CacheLayout, GlmLoopConfig, LayerPlan, StepLayout, StepPrograms, WindowPages,
};
use cuteafd_loader_io::media::rope::mrope_axes;
use std::{ffi::c_void, ops::Range, rc::Rc};

/// One call of a layer's experts. `input` are the rows after the post-attention norm in FP8. A looped layer's experts are
/// called once per cycle: weights go by `physical`, everything that belongs to the call by `logical`.
#[derive(Debug, Clone, Copy)]
pub struct ExpertCall {
    pub logical: usize,
    pub physical: usize,
    pub rows: usize,
    pub input: Buffer,
    pub route_ids: Buffer,
    pub route_weights: Buffer,
    /// The shared expert's output, there when the call lands.
    pub shared: Buffer,
    /// Takes routed experts + `shared` when the call lands.
    pub delta: Buffer,
}

/// The parts of a step outside the launch list. All work is ordered on `stream`.
pub trait StepHost {
    /// Fills `rows` BF16 rows of `hidden`: tokens, and image rows in their places. `wave` is the step's arena.
    fn embed(&mut self, hidden: Buffer, rows: usize, wave: usize, stream: *mut c_void) -> Result<()>;
    fn send(&mut self, call: ExpertCall, stream: *mut c_void) -> Result<()>;
    fn land(&mut self, call: ExpertCall, stream: *mut c_void) -> Result<()>;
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
}

impl<'a> Cache<'a> {
    pub fn new(device: Device<'a>, layout: CacheLayout) -> Result<Self> {
        Ok(Self { records: Rc::new(Allocation::new(device, layout.bytes()?, Tag::kv("glm54/records"))?),
            keys: Rc::new(Allocation::new(device, layout.index_bytes()?, Tag::kv("glm54/index-keys"))?), layout })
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
    tables: StepTables,
}

impl Frame {
    pub fn tables(&self) -> &StepTables { &self.tables }
}

pub struct Engine<'a> {
    pub cfg: GlmLoopConfig,
    pub schedule: Schedule,
    pub layout: Layout,
    pub cache: Cache<'a>,
    pub weights: Weights<'a>,
    decode_route: Route,
    projections: Projections<'a>,
    decode: Bound<'a>,
    prefill: Bound<'a>,
    step: DeviceArena<'a, arena_class::ReadWrite>,
    waves: Vec<DeviceArena<'a, arena_class::ReadWrite>>,
    scratch: Allocation<'a>,
    /// Last: everything above is freed only after its work.
    pub stream: Rc<Stream<'a>>,
}

impl Drop for Engine<'_> {
    fn drop(&mut self) {
        // Queued launches still use the buffers.
        if let Err(error) = self.drain() {
            tracing::error!("GLM-5.4 stream did not drain: {error:#}");
            std::process::abort();
        }
    }
}

/// What a deployment fixes before the engine starts, all of it from the memory plan.
pub struct Plan<'p> {
    pub card: &'p DenseCard,
    pub precision: DensePrecision,
    pub cache: CacheLayout,
    pub step: StepLayout,
    pub programs: &'p StepPrograms,
    pub decode_rows: usize,
    pub prefill_rows: usize,
    /// Tokens a sequence may have.
    pub context: usize,
}

impl<'a> Engine<'a> {
    pub fn new(device: Device<'a>, programs: &'a Programs<'a>, cfg: GlmLoopConfig, weights: Weights<'a>, plan: Plan<'_>,
        taps: &[usize]) -> Result<Self> {
        ensure!(!cfg.kv_cache.is_bms(), "GLM-5.4 does not run {} KV yet", cfg.kv_cache);
        let decode_route = Route::decode(plan.decode_rows)?;
        let schedule = Schedule::new(&cfg, &LayerPlan::new(&cfg), taps);
        let rows = plan.decode_rows.max(plan.prefill_rows);
        let layout = Layout { history_pages: plan.cache.history_pages, context: plan.context, topk: cfg.index_topk, decode_rows: plan.decode_rows };
        ensure!(layout.first_window_page() == plan.cache.window_ids().start, "GLM-5.4's window pages do not follow the padding page");
        let projections = Projections::load(device, programs, &cfg, &schedule, &weights, plan.card, plan.precision, rows)?;
        let quantize = Fp8QuantizeGrid::new(device.run(|| device.library.sm_count())?, None)?;
        let bind = |route| device.run(|| Bound::new(programs, &cfg, &schedule, route, quantize));
        let (decode, prefill) = (bind(decode_route)?, bind(Route::Prefill)?);
        let scratch = decode.scratch_bytes().max(prefill.scratch_bytes()) as usize;
        ensure!(scratch <= plan.programs.scratch, "GLM-5.4's programs take {scratch} bytes of scratch, the plan has {}", plan.programs.scratch);
        let arena = |layout| DeviceArena::new(device, layout, ArenaTag::workspace("glm54/step"));
        let engine = Self {
            step: arena(plan.step.step)?,
            waves: plan.step.waves.into_iter().map(|(_, layout)| arena(layout)).collect::<Result<_>>()?,
            scratch: Allocation::new(device, scratch.max(16), Tag::workspace("glm54/scratch"))?,
            cache: Cache::new(device, plan.cache)?,
            stream: Rc::new(Stream::new(device)?),
            cfg, schedule, layout, weights, decode_route, projections, decode, prefill,
        };
        let axes = mrope_axes(engine.cfg.mrope_section).into_iter().map(i32::from).collect::<Vec<_>>();
        let index = (0..rows as i64).collect::<Vec<_>>();
        engine.write(0, Buf::Axes, bytes(&axes))?;
        engine.write(0, Buf::RowIndex, bytes(&index))?;
        Ok(engine)
    }

    /// The pool of window pages that fits this engine's cache.
    pub fn window_pool(&self, slots: usize) -> Result<WindowPool> {
        WindowPool::new(WindowPages::new(&self.cfg, 1), slots, self.layout.first_window_page(), self.cache.layout.window_pages)
    }

    pub fn drain(&self) -> Result<()> {
        // SAFETY: the engine's own live stream.
        self.stream.device.run(|| unsafe { self.stream.device.library.cuda_stream_synchronize(self.stream.raw) })
    }

    /// A buffer of a step's own arena.
    pub fn wave_buffer(&self, wave: usize, name: &str) -> Result<Buffer> {
        named(self.waves.get(wave).with_context(|| format!("GLM-5.4 has no wave {wave}"))?, name)
    }

    /// FP32 rows over the vocabulary.
    pub fn logits(&self) -> Result<Buffer> { named(&self.step, "logits") }

    /// The whole buffer behind an operand.
    pub fn buffer(&self, wave: usize, buf: Buf) -> Result<Buffer> {
        match field(buf) {
            Some((Arena::Wave, name)) => return self.wave_buffer(wave, &name),
            Some((Arena::Step, name)) => return named(&self.step, &name),
            None => {}
        }
        match buf {
            Buf::Records(bank) => self.cache.bank(bank),
            Buf::IndexKeys(bank) => self.cache.index_bank(bank),
            Buf::Weight(weight) => self.weights.weight(weight),
            Buf::CosSin => self.weights.buffer("cos_sin"),
            Buf::Scratch | Buf::TopkScratch => Ok(self.scratch.buffer),
            other => anyhow::bail!("{other:?} has no place"),
        }
    }

    /// Writes a table behind the work already queued, which may still read the last one.
    pub(super) fn write(&self, wave: usize, buf: Buf, data: &[u8]) -> Result<()> {
        if data.is_empty() { return Ok(()); }
        let buffer = view(self.buffer(wave, buf)?, 0, data.len())?;
        // SAFETY: a live buffer of this device; the call stages `data` before it returns.
        self.stream.device.run(|| unsafe { self.stream.device.library.copy_h2d_ordered(buffer, data, self.stream.raw) })
    }

    /// Uploads the tables of a decode step.
    pub fn begin_decode(&self, tables: StepTables) -> Result<Frame> { self.begin(0, self.decode_route, tables) }

    /// Uploads the tables of the prefill unit in flight slot `slot`.
    pub fn begin_prefill(&self, slot: usize, tables: StepTables) -> Result<Frame> { self.begin(1 + slot, Route::Prefill, tables) }

    fn begin(&self, wave: usize, route: Route, tables: StepTables) -> Result<Frame> {
        for (buf, data) in [
            (Buf::Positions, bytes(&tables.positions)), (Buf::RopePositions, bytes(&tables.rope_positions)),
            (Buf::HistorySlots, bytes(&tables.history_slots)), (Buf::WindowSlots, bytes(&tables.window_slots)),
            (Buf::CacheLengths, bytes(&tables.cache_lengths)), (Buf::TopkLengths, bytes(&tables.topk_lengths)),
            (Buf::PageTable, bytes(&tables.page_table)), (Buf::WindowTable, bytes(&tables.window_table)),
        ] { self.write(wave, buf, data)?; }
        Ok(Frame { wave, route, tables })
    }

    /// Queues the launches `ops` of a step or unit.
    pub fn run(&self, frame: &Frame, ops: Range<usize>, host: &mut dyn StepHost) -> Result<()> {
        self.stream.device.run(|| {
            for at in ops {
                let op = &self.schedule.ops[at];
                self.launch(frame, op, host).with_context(|| format!("GLM-5.4 launch {at}: {op:?}"))?;
            }
            Ok(())
        })
    }

    fn launch(&self, frame: &Frame, op: &Op, host: &mut dyn StepHost) -> Result<()> {
        let (rows, stream) = (frame.tables.rows, self.stream.raw);
        let buffer = |buf| self.buffer(frame.wave, buf);
        match *op {
            Op::Program { .. } => {
                let bound = if frame.route == Route::Prefill { &self.prefill } else { &self.decode };
                let launch = |shape: &Shape| {
                    let address = |buf| {
                        let buffer = buffer(buf)?;
                        Ok(view(buffer, offset(&self.cfg, buf, shape), 1)?.ptr)
                    };
                    // SAFETY: the buffers hold the rows of the largest step on this device, and `Drop` drains first.
                    unsafe { bound.launch(op, shape, address, stream) }
                };
                if op.per_sequence() { frame.tables.sequences.iter().try_for_each(launch) } else { launch(&frame.tables.whole()) }
            }
            Op::Project { layer, matrix, input, output } => {
                let shape = matrix_shape(&self.cfg, layer, matrix, 1);
                // SAFETY: as above; the list never gives a matrix the same buffer for both.
                unsafe { self.projections.launch(&self.weights, shape, layer, matrix, frame.route, rows, buffer(input)?, buffer(output)?, stream) }
            }
            Op::ProjectPair { layer, matrices, input, outputs } => {
                for (matrix, output) in matrices.into_iter().zip(outputs) {
                    let shape = matrix_shape(&self.cfg, layer, matrix, 1);
                    // SAFETY: as above.
                    unsafe { self.projections.launch(&self.weights, shape, layer, matrix, frame.route, rows, buffer(input)?, buffer(output)?, stream)?; }
                }
                Ok(())
            }
            Op::PackRows { ref columns } => {
                let pitch = super::memory::row_bytes(&self.cfg, Buf::RankRows).expect("a row plane");
                let width = columns.len() * 2;
                let target = view(buffer(Buf::RankRows)?, columns.start * 2, (rows - 1) * pitch + width)?;
                let source = view(buffer(Buf::Stage)?, 0, rows * width)?;
                // SAFETY: two buffers of one arena, ordered on the stream that wrote the source.
                unsafe { self.stream.device.library.copy_device_rows_async(target, source, width, rows, pitch, width, stream) }
            }
            Op::SelectRoutes { layer } => {
                let bias = self.weights.buffer(&router_bias(&self.cfg, layer))?;
                // SAFETY: logits and routes hold `rows` rows of this step.
                unsafe {
                    self.stream.device.library.router_select(buffer(Buf::RouterLogits)?.ptr, bias.ptr, std::ptr::null(), std::ptr::null(),
                        buffer(Buf::RouteIds)?.ptr, buffer(Buf::RouteWeights)?.ptr, rows, self.cfg.experts, self.cfg.topk,
                        self.cfg.routed_scale as f32, true, stream)
                }
            }
            Op::SendExperts { logical, physical } => host.send(self.call(frame, logical, physical)?, stream),
            Op::LandExperts { logical, physical } => host.land(self.call(frame, logical, physical)?, stream),
            Op::Embed => host.embed(buffer(Buf::Hidden)?, rows, frame.wave, stream),
            Op::Tap { boundary } => host.tap(boundary, buffer(Buf::Hidden)?, rows, stream),
            Op::Head => host.head(buffer(Buf::Input)?, rows, stream),
        }
    }

    fn call(&self, frame: &Frame, logical: usize, physical: usize) -> Result<ExpertCall> {
        let buffer = |buf| self.buffer(frame.wave, buf);
        Ok(ExpertCall { logical, physical, rows: frame.tables.rows, input: buffer(Buf::Wire)?, route_ids: buffer(Buf::RouteIds)?,
            route_weights: buffer(Buf::RouteWeights)?, shared: buffer(Buf::Shared)?, delta: buffer(Buf::Delta)? })
    }
}

fn named(arena: &DeviceArena<'_, arena_class::ReadWrite>, name: &str) -> Result<Buffer> {
    let place = arena.layout().view(name).with_context(|| format!("{} has no buffer {name}", arena.layout().id()))?;
    view(arena.allocation().buffer, place.offset(), place.bytes())
}

fn bytes<T: Copy>(values: &[T]) -> &[u8] {
    // SAFETY: only called with i32 and i64, which have no padding.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::glm54::memory::row_bytes;
    use cuteafd_loader_glm54::families::glm54::{testing, StepShape};

    /// The planner's buffers are as long as the rows and tables that the engine puts into them.
    #[test]
    fn the_planned_buffers_hold_what_the_launches_use() {
        let cfg = GlmLoopConfig::from_hf(&testing::config()).unwrap();
        let shape = StepShape { gpus: 1, gpu: 0, decode_rows: 128, prefill_rows: 2752, waves: 3, context: 1 << 20, sequences: 16 };
        let layout = shape.layout(&cfg).unwrap();
        let schedule = Schedule::new(&cfg, &LayerPlan::new(&cfg), &[]);
        let mut bufs = std::collections::BTreeSet::new();
        for op in &schedule.ops {
            match op {
                Op::Program { pointers, .. } => bufs.extend(pointers.iter().map(|&(_, buf)| buf)),
                &Op::Project { input, output, .. } => bufs.extend([input, output]),
                &Op::ProjectPair { input, outputs, .. } => bufs.extend([input, outputs[0], outputs[1]]),
                Op::PackRows { .. } => bufs.extend([Buf::RankRows, Buf::Stage]),
                Op::SelectRoutes { .. } => bufs.extend([Buf::RouterLogits, Buf::RouteIds, Buf::RouteWeights]),
                Op::Embed | Op::Head | Op::Tap { .. } | Op::SendExperts { .. } | Op::LandExperts { .. } =>
                    bufs.extend([Buf::Hidden, Buf::Input, Buf::Shared, Buf::Delta]),
            }
        }
        for (n, (_, wave)) in layout.waves.iter().enumerate() {
            let rows = if n == 0 { 128 } else { 2752 };
            for &buf in &bufs {
                let Some((arena, name)) = field(buf) else { continue };
                let (found, rows) = match arena { Arena::Wave => (wave.view(&name), rows), Arena::Step => (layout.step.view(&name), 2752) };
                let found = found.unwrap_or_else(|| panic!("the plan has no {name}")).bytes();
                if let Some(row) = row_bytes(&cfg, buf) { assert_eq!(found, rows * row, "{name}"); }
            }
            // One table per row in decode; per sequence in prefill, at most 16 of them.
            let columns = WindowPages::new(&cfg, 1).table_width(128);
            let tables = if n == 0 { (128 * 16384 * 4, 128 * columns * 4) } else { (16 * 16384 * 4, 0) };
            assert_eq!(wave.view("page_table").unwrap().bytes(), tables.0);
            assert!(wave.view("window_table").unwrap().bytes() >= tables.1);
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
