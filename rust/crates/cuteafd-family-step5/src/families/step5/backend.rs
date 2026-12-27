//! Shared scheduler adapter; a native Step is the only pending verify evidence.
use super::{cache::CacheRank, execution::Execution, prefix::{Frontier, Placement, Step5Prefix},
    transaction::{Pending, SequenceRows, Step}};
use crate::shared::{memory::{device::{Allocation, Device}, Tag},
    prefix::{HostCopyEngine, PrefixArgs, Toggle}, qwen::scheduler::{self, Backend},
    token_io::{DeviceLogits, TokenEmbedding}};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::NativeRequest;
use cuteafd_engine::{media::{EncodeJob, EmbeddingCache, RequestMedia},
    prefix::{PrefixCache, PrefixConfig, PrefixFamily, RefPagePool}};
use cuteafd_ffi::NativeLibrary;
use std::{cell::{Cell, RefCell}, path::Path};

fn verify_kind(speculative: bool) -> cuteafd_transport::ExpertV2SourceKind {
    if speculative { cuteafd_transport::ExpertV2SourceKind::MtpVerify }
    else { cuteafd_transport::ExpertV2SourceKind::Decode }
}


const H: usize = 4096;
const V: usize = 128896;
type Evidence<'e, 'a> = Step<'e, 'a, HostCopyEngine<'a>>;

#[derive(Debug)]
struct ImmediateSequence {
    sequence: u64,
    pages: Vec<u32>,
    start: usize,
    tokens: Vec<u32>,
}

/// Cold/scoring callers publish without accept; diagnostic decode may accept
/// that exact already-published wave, never an unrelated matching length.
#[derive(Default)]
struct ImmediateWave(RefCell<Option<Vec<ImmediateSequence>>>);
impl ImmediateWave {
    fn retire(&self) { self.0.borrow_mut().take(); }

    fn record(sequences: &[(&mut Placement, &[u32])]) -> Vec<ImmediateSequence> {
        sequences.iter().map(|(placement, tokens)| ImmediateSequence {
            sequence: placement.sequence, pages: placement.pages.clone(),
            start: placement.committed, tokens: tokens.to_vec(),
        }).collect()
    }

    fn accept(&self, verified: &[scheduler::Verified<'_, Placement, NoDraft, ()>]) -> Result<()> {
        let wave = self.0.borrow_mut().take().context("Step-5 accept has no submitted wave")?;
        ensure!(wave.len() == verified.len(), "Step-5 immediate accept inventory");
        for (submitted, actual) in wave.iter().zip(verified) {
            ensure!(submitted.sequence == actual.placement.sequence
                && submitted.pages == actual.placement.pages && submitted.start == actual.start
                && submitted.tokens == actual.rows,
                "Step-5 immediate accept differs from submitted wave");
            let end = submitted.start + submitted.tokens.len();
            let retained = actual.kept.is_some_and(|(rows, _)| rows == submitted.tokens.len())
                && actual.placement.committed == end;
            let released = actual.finished && actual.kept.is_none()
                && (submitted.start..=end).contains(&actual.placement.committed);
            ensure!(retained || released,
                "Step-5 immediate accept cannot retain a partial frontier");
        }
        Ok(())
    }
}

/// Request-local state shared by every backend entry, without native-owner mocks.
struct BackendState<T> {
    pending: Pending<T>,
    immediate: ImmediateWave,
    fail_verify_once: Cell<bool>,
}
impl<T> BackendState<T> {
    fn new(fail_verify_once: bool) -> Self {
        Self { pending: Pending::default(), immediate: ImmediateWave::default(),
            fail_verify_once: Cell::new(fail_verify_once) }
    }

    fn retire(&self) { self.pending.retire(); self.immediate.retire(); }
    fn take_pending(&self) -> Option<T> { self.pending.take() }
    fn submit<O>(&self, work: impl FnOnce() -> Result<O>) -> Result<O> {
        self.retire();
        let result = work();
        if result.is_err() { self.retire(); }
        result
    }

    fn post_execution<O>(&self, completed: O) -> Result<O> {
        // Real target work succeeded. Dropping its Step drains before either
        // eager publication or pending evidence can advance the frontier.
        if self.fail_verify_once.replace(false) {
            tracing::warn!( "Step-5 injected post-execution verify failure");
            anyhow::bail!("Step-5 injected post-execution verify failure");
        }
        Ok(completed)
    }

    fn verify<O>(&self, work: impl FnOnce() -> Result<(T, O)>) -> Result<O> {
        self.submit(|| self.pending.verify(|| self.post_execution(work()?)))
    }
}
impl<T> Drop for BackendState<T> {
    fn drop(&mut self) { self.retire(); }
}

/// Input storage is admitted and retained outside the backend, like native lanes.
pub(super) struct Inputs<'a> {
    ids: Allocation<'a>,
    bf16: Allocation<'a>,
    residual: Allocation<'a>,
    rows: usize,
}
impl<'a> Inputs<'a> {
    pub(super) fn bytes(rows: usize) -> Result<u64> {
        cuteafd_loader_step5::plan::families::step5::admission::input_bytes(rows)
    }

    pub(super) fn allocate(device: Device<'a>, rows: usize, available: u64) -> Result<Self> {
        ensure!(Self::bytes(rows)? <= available, "Step-5 input storage exceeds admission");
        Ok(Self { ids: Allocation::new(device, rows * 4, Tag::workspace("step5/inputs"))?,
            bf16: Allocation::new(device, rows * H * 2, Tag::workspace("step5/inputs"))?,
            residual: Allocation::new(device, rows * H * 4, Tag::workspace("step5/inputs"))?, rows })
    }
}

type NoDraft = super::mtp::DraftState;

pub(super) struct Step5Backend<'e, 'a> {
    // Retire the Step before any borrowed native or input owner can disappear.
    state: BackendState<Evidence<'e, 'a>>,
    execution: &'e Execution<'e, 'a>,
    ranks: Vec<&'e RefCell<CacheRank<'a>>>,
    embedding: &'e TokenEmbedding<'a>,
    inputs: &'e Inputs<'a>,
    profile: RefCell<[f64; 2]>,
    rows: usize,
    // The boot scheduler's exact row limit and the compiled envelope are
    // distinct. Public startup passes the exact budget already priced by
    // admission. Wide activation requires separate qualified owners.
    decode: cuteafd_loader_step5::plan::families::step5::decode::DecodeShape,
    context: usize,
    sequences: usize,
    library: &'a NativeLibrary,
    mtp: Option<&'e super::mtp::Runtime<'a>>,
    /// Prefill unit rows and units in flight (PLAN "Prefill contract").
    /// Prefill units: the unit and the waves in flight.
    prefill: (usize, usize),
    depth: Option<crate::shared::prefill_depth::PrefillDepth>,
    packed_row_cap: Option<usize>,
    admitted_host: Option<(u64, cuteafd_core::prefix::HostCacheGeometry)>,
    vision: Option<crate::shared::vision::perception::Binding>,
    /// BMS CSA pages (RFC #402): the seal launch over every rank's BMS planes.
    bms: Option<&'e super::bms::PreparedSealer<'e, 'a>>,
}

/// What a target step is to its BMS CSA pages (RFC #402 C4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Call {
    /// A prefill call: it seals its pages around each CSA layer's attention.
    Prefill,
    /// Decode, verify and teacher-forced rows: every row stages; the shared scheduler seals
    /// the pages the host commit completes.
    Append,
}

impl<'e, 'a> Step5Backend<'e, 'a> {
    pub(super) fn new(execution: &'e Execution<'e, 'a>, ranks: Vec<&'e RefCell<CacheRank<'a>>>,
        embedding: &'e TokenEmbedding<'a>, inputs: &'e Inputs<'a>,
        decode: cuteafd_loader_step5::plan::families::step5::decode::DecodeShape) -> Result<Self> {
        execution.require_live()?;
        ensure!(ranks.len() == execution.ownership().ranks(), "Step-5 backend owner inventory");
        let first = ranks.first().context("Step-5 backend missing cache")?.borrow();
        let context = usize::try_from(first.layout().context)?;
        let sequences = usize::try_from(first.sequences())?;
        let library = first.stream.device.library;
        drop(first);
        ensure!(sequences <= i32::MAX as usize && embedding.vocab() == V && embedding.hidden() == H,
            "Step-5 scheduler slots or embedding geometry differ from admission");
        let rows = inputs.rows;
        decode.validate_public_extent(sequences, rows)?;
        let entry = execution.ownership().execution().spec().entry_gpu as usize;
        let entry_device = ranks[entry].borrow().stream.device;
        ensure!(embedding.placement() == crate::shared::token_io::EmbedPlacement::Gpu
            && embedding.owner().id == entry_device.id
            && std::ptr::eq(embedding.owner().library, entry_device.library),
            "Step-5 embedding must be GPU-resident on the admitted entry device/library");
        let stages = execution.stages();
        ensure!(inputs.residual.device.id == stages[entry].stream.device.id
            && std::ptr::eq(inputs.residual.device.library, library), "Step-5 input owner differs from execution");
        execution.validate_caches(&ranks, rows)?;
        let fail_verify_once = match std::env::var("CUTEAFD_DIAG_STEP5_FAIL_VERIFY_ONCE") {
            Err(std::env::VarError::NotPresent) => false,
            Ok(value) if value == "1" => true,
            _ => anyhow::bail!("CUTEAFD_DIAG_STEP5_FAIL_VERIFY_ONCE must be unset or 1"),
        };
        Ok(Self { state: BackendState::new(fail_verify_once), execution, ranks, embedding, inputs,
            profile: RefCell::new([0.0; 2]), rows, decode, context, sequences, library, mtp: None,
            prefill: (rows, 1), depth: None, packed_row_cap: None, admitted_host: None, vision: None, bms: None })
    }

    /// The BMS seal of BMS CSA pages; every rank's cache must hold its BMS storage. BMS pages
    /// prefill every request alone: a packed member resuming mid-page would run past its page.
    pub(super) fn with_bms_sealer(mut self, sealer: Option<&'e super::bms::PreparedSealer<'e, 'a>>) -> Result<Self> {
        let bms = self.ranks.iter().any(|rank| rank.borrow().layout().full_format.bms_layout().is_some());
        ensure!(bms == sealer.is_some(), "Step-5 BMS seal differs from the CSA page format");
        self.bms = sealer;
        Ok(self)
    }

    pub(super) fn with_vision(mut self, binding: crate::shared::vision::perception::Binding) -> Self {
        self.vision = Some(binding); self
    }

    pub(super) fn with_served_context(mut self, context: usize) -> Result<Self> {
        ensure!(context > 0 && context <= self.context, "served context exceeds compiled Step-5 cache extent");
        self.context = context;
        Ok(self)
    }

    pub(super) fn with_admitted_host(mut self, bytes: u64,
        geometry: cuteafd_core::prefix::HostCacheGeometry) -> Self {
        self.admitted_host = Some((bytes, geometry));
        self
    }

    /// Prefill units: `depth`'s waves of its unit, cut from the step's rows.
    pub(super) fn with_prefill_depth(mut self, depth: crate::shared::prefill_depth::PrefillDepth) -> Result<Self> {
        let (unit, slots) = (depth.unit_rows, depth.waves);
        ensure!(slots > 0 && (slots == 1 || unit % 64 == 0) && depth.reserve_rows() == self.rows,
            "Step-5 prefill units differ from the admitted span");
        self.prefill = (unit, slots);
        self.depth = Some(depth);
        Ok(self)
    }



    pub(super) fn configure_packing(mut self, mode: crate::shared::prefill_packing::PackingMode,
        coordinator_cap: usize) -> Result<Self> {
        use crate::shared::prefill_packing::{log_mode, PackingMode};
        if mode == PackingMode::Exact {
            let cap = self.execution.packed_row_cap(self.prefill.0)?.min(coordinator_cap);
            self.packed_row_cap = Some(cap);
            log_mode(mode, cap);
        }
        Ok(self)
    }

    fn packing_limits(&self) -> crate::shared::prefill_packing::Limits {
        crate::shared::prefill_packing::Limits {
            rows: self.packed_row_cap.unwrap_or(self.prefill.0), chunk_rows: self.prefill.0,
            max_context: self.context,
            // Native MTP target history is request-owned, not a shared tap ring.
            taps: None,
        }
    }

    pub(super) fn with_mtp(mut self, mtp: &'e super::mtp::Runtime<'a>) -> Self {
        self.mtp = Some(mtp);
        self
    }

    /// Startup owns slot zero and disposable pages before the scheduler exists.
    /// Run the real joins, but never publish a scratch proposal or prefix mark.
    pub(super) fn warm_decode_graphs(&self,
        layout: Option<cuteafd_loader_step5::serving_capacity::step5_graphs::Step5GraphLayout>) -> Result<()> {
        // Bucketed sections warm each rung once at an admitted width; the banks'
        // `graph_key` captures the rung (never cap-then-round in two places).
        let selected = super::live_rows::startup_rows(|rows| self.execution.graph_rows(rows),
            &cuteafd_loader_step5::serving_capacity::step5_graphs::selected_rows(
                layout, self.prefill.0.min(self.rows).min(self.context))?);
        if selected.is_empty() { return Ok(()); }
        // Every Step-5 section is rank-local: `GRAPH_PREWARM=off` leaves them to
        // first-use capture (#2303).
        let Some(_startup) = crate::shared::decode_graph::sites::startup(
            super::graph_sites::spans("step5.section", false)) else { return Ok(()) };
        self.state.retire();
        let page_count = usize::try_from(self.ranks[0].borrow().page_count())?;
        let mut pool = RefPagePool::new(page_count, 64);
        let reset = || -> Result<()> {
            for rank in &self.ranks { rank.borrow().reset_sequence(0)?; }
            Ok(())
        };
        let result = self.execution.warming_graphs(|| -> Result<()> {
            for &(rows, _) in &selected {
                let pages = pool.alloc(rows.div_ceil(64)).context("Step-5 graph prewarm scratch pages")?;
                let mut placement = Placement { media: None, pages, sequence: 0, committed: 0 };
                let tokens = vec![0u32; rows];
                // First-touch eagerly, seed after lazy module/workspace setup,
                // then capture the same persistent geometry on the next pass.
                let warmed = (|| -> Result<()> {
                    for pass in 0..2 {
                        reset()?;
                        let (step, _) = self.execute_inner(&[(&mut placement, &tokens)], &pool,
                            cuteafd_transport::ExpertV2SourceKind::MtpVerify, Call::Append, Some(0))?;
                        drop(step);
                        if pass == 0 { self.execution.observe_graph_startup()?; }
                    }
                    Ok(())
                })();
                pool.release(&placement.pages);
                reset()?;
                warmed?;
            }
            Ok(())
        });
        let cleaned = reset();
        result?;
        cleaned?;
        tracing::info!(?layout, rows = ?selected, "Step-5 graph prewarm completed on scratch state");
        Ok(())
    }

    /// Score retained packed target rows before another target pass replaces them.
    #[cfg(test)]
    pub(super) fn diagnostic_packed_logits(&self, rows: &[usize]) -> Result<Vec<Vec<f32>>> {
        let rank = self.execution.ownership().execution().spec().head_gpu as usize;
        let stages = self.execution.stages();
        let stream = &stages[rank].stream;
        let head = self.execution.head()?;
        rows.iter().map(|&row| {
            let source = super::mtp::slice(self.inputs.residual.buffer, row * H * 4, H * 4)?;
            let logits = head.device_logits_on(source, 1, stream)?;
            stream.drain()?;
            logits.row_host(self.library, 0)
        }).collect()
    }

    #[cfg(test)]
    pub(super) fn diagnostic_state(&self, placement: &Placement) -> Result<Vec<Vec<u8>>> {
        self.state.retire();
        let mut state = Vec::new();
        for owner in &self.ranks {
            let mut cache = owner.borrow_mut();
            let slot = cache.slots().checked_sub(1).context("Step-5 diagnostic mark slot absent")?;
            cache.capture(placement.sequence, slot, placement.committed as u64)?;
            let device = cache.stream.device;
            let read = |buffer: cuteafd_ffi::CuteafdDeviceBuffer| -> Result<Vec<u8>> {
                let mut bytes = vec![0; buffer.bytes];
                device.run(|| device.library.copy_d2h_quiescent(&mut bytes, buffer))?;
                Ok(bytes)
            };
            state.push(read(cache.mark_view(slot as u32)?)?);
            for (logical, &physical) in placement.pages.iter().take(placement.committed.div_ceil(64)).enumerate() {
                let rows = (placement.committed - logical * 64).min(64);
                for (plane, visible) in cache.page_parts(physical, rows as u64)? {
                    let mut bytes = read(plane)?;
                    bytes.truncate(visible);
                    state.push(bytes);
                }
            }
        }
        Ok(state)
    }

    #[cfg(test)]
    pub(super) fn diagnostic_abort_once(&self) { self.state.fail_verify_once.set(true); }

    /// `logit_rows` projects only the wave's last rows through the head (prefill
    /// needs its last row); None projects every row (decode and verify).
    fn execute(&self, sequences: &[(&mut Placement, &[u32])], pool: &RefPagePool,
        kind: cuteafd_transport::ExpertV2SourceKind, call: Call, logit_rows: Option<usize>) -> Result<(Evidence<'e, 'a>, DeviceLogits)> {
        let (step, logits) = self.execute_inner(sequences, pool, kind, call, logit_rows)?;
        Ok((step, logits.context("Step-5 target omitted requested logits")?))
    }

    fn execute_inner(&self, sequences: &[(&mut Placement, &[u32])], pool: &RefPagePool,
        kind: cuteafd_transport::ExpertV2SourceKind, call: Call, logit_rows: Option<usize>)
        -> Result<(Evidence<'e, 'a>, Option<DeviceLogits>)> {
        self.execution.require_live()?;
        let input = self.inputs;
        let mut first_row = 0usize;
        let descriptors = sequences.iter().map(|(placement, tokens)| {
            let descriptor = SequenceRows { sequence: placement.sequence, start: first_row,
                rows: tokens.len(), base: placement.committed, pages: &placement.pages };
            first_row = first_row.checked_add(tokens.len()).context("Step-5 wave rows overflow")?;
            Ok(descriptor)
        }).collect::<Result<Vec<_>>>()?;
        ensure!(first_row <= input.rows, "Step-5 wave exceeds admitted input rows");
        // Validate every rank's COW inventory and BMS issue extent before
        // begin_wave acquires its staging owners or uploads row metadata.
        let stages = self.execution.stages();
        let (unit, _) = self.prefill;
        let bms_units = if self.bms.is_some() && call == Call::Prefill {
            let [only] = descriptors.as_slice() else { anyhow::bail!("Step-5 BMS prefill must be singleton") };
            let depth = self.depth.as_ref().context("Step-5 BMS prefill depth")?;
            ensure!(first_row <= depth.call_rows(), "Step-5 BMS prefill exceeds admitted call span");
            only.base.checked_add(first_row).context("Step-5 BMS prefill frontier overflow")?;
            Some(super::bms::call_units(only.base, first_row, depth.unit_rows, depth.waves)?)
        } else { None };
        let bms_plan = if let Some(sealer) = self.bms {
            for (owner, stage) in self.ranks.iter().zip(&stages) {
                let cache = owner.borrow();
                stage.validate_cache(&cache)?;
                super::transaction::validate_wave(&descriptors, pool, usize::try_from(cache.sequences())?,
                    input.rows, usize::try_from(cache.layout().context)?, usize::try_from(cache.page_count())?)?;
            }
            if let Some(units) = &bms_units {
                let only = &descriptors[0];
                ensure!(units.iter().all(|range| !range.is_empty() && range.len() <= unit),
                    "Step-5 BMS unit exceeds launch rows");
                let end = only.base.checked_add(only.rows).context("Step-5 BMS prefill frontier")?;
                let plans = units.iter().map(|range| super::bms::unit_seals(&[super::bms::Member {
                    slot: only.sequence, pages: only.pages, unit: only.base + range.start..only.base + range.end,
                    end, first_row: 0,
                }])).collect::<Result<Vec<_>>>()?;
                Some(sealer.plan_prefill(first_row, &plans)?)
            } else {
                ensure!(descriptors.iter().all(|d| d.rows <= 64 - d.base % 64),
                    "Step-5 BMS append crosses a seal page");
                None
            }
        } else { None };
        let mut step = Step::begin_wave(self.ranks.clone(), stages.clone(), &descriptors, pool)?;
        if let Some(sealer) = self.bms {
            step.with_bms(sealer, call == Call::Prefill, bms_plan)?;
        }
        let tokens = sequences.iter().flat_map(|(_, tokens)| tokens.iter().copied()).collect::<Vec<_>>();
        let entry = self.execution.ownership().execution().spec().entry_gpu as usize;
        step.compose(entry, input, |input, meta| meta.stream.device.run(|| {
            self.embedding.embed(&tokens, input.ids.buffer, 1, input.bf16.buffer, meta.stream.raw)?;
            let mut chunk = cuteafd_engine::media::MediaChunk::default();
            let mut offset = 0usize;
            for (placement, tokens) in sequences.iter() {
                if let Some(media) = &placement.media {
                    let mut member = cuteafd_engine::media::MediaChunk::default();
                    media.write_chunk(placement.committed, placement.committed + tokens.len(), &mut member)?;
                    chunk.indices.extend(member.indices.into_iter().map(|row| row + offset as u32));
                    chunk.features.extend(member.features);
                }
                offset += tokens.len();
            }
            crate::shared::vision::still::inject(meta.stream, &chunk, input.residual.buffer,
                input.ids.buffer, input.bf16.buffer, meta.rows, H)?;
            // SAFETY: all three admitted input owners are retained by the backend;
            // the Step drains this stream before reuse, including on submission errors.
            unsafe {
                self.library.cuda_zero_bytes_async(input.residual.buffer, meta.rows * H * 4, meta.stream.raw)?;
                self.library.cuda_accumulate_bf16_to_f32_async(input.bf16.buffer,
                    input.residual.buffer, meta.rows * H, meta.stream.raw)
            }
        }))?;
        // One sequence's prefill longer than a unit runs as row units with
        // waves in flight; every other step runs whole (at most one unit).
        let bms_units = bms_units.filter(|units| units.len() > 1);
        if bms_units.is_some() || (kind == cuteafd_transport::ExpertV2SourceKind::Prefill && descriptors.len() == 1
            && first_row > unit && self.depth.as_ref().is_some_and(|depth| depth.waves > 1)) {
            let next = *self.depth.as_ref().context("Step-5 prefill depth")?;
            let units = bms_units.map_or_else(|| crate::shared::prefill_pipeline::prefill_units(first_row, next.unit_rows, next.waves, 64),
                Ok)?
                .into_iter().enumerate().map(|(index, rows)| crate::shared::prefill_pipeline::Unit { index,
                    sequence: 0, segments: Vec::new(), rows, layers: 0..92, slot: index % next.waves, barrier: false }).collect::<Vec<_>>();
            self.execution.enqueue_units(&mut step, &input.residual, kind, &units, next.waves)?;
        } else {
            // Each return slot and hop lane holds one unit.
            ensure!(first_row <= unit, "Step-5 {first_row}-row step exceeds one prefill unit of {unit}");
            self.execution.enqueue(&mut step, &input.residual, kind)?;
        }
        let (device, output) = self.execution.terminal_output()?;
        let head_rank = self.execution.ownership().execution().spec().head_gpu as usize;
        let head = self.execution.head()?;
        let logits = step.compose(head_rank, head, |head, meta| {
            ensure!(device.id == meta.stream.device.id, "Step-5 final output/head device mismatch");
            let cache = self.ranks[head_rank].borrow();
            if let Some(history) = cache.layout().ranks[head_rank].mtp_hidden {
                let ring = cache.layout().mtp_history.context("Step-5 MTP hidden history ring")?;
                for sequence in &descriptors {
                    let target = cache.request_component(history, sequence.sequence)?;
                    for run in ring.proposal(sequence.base as u64, sequence.rows as u64)
                        .context("Step-5 target hidden proposal extent")? {
                        let source = super::mtp::slice(output,
                            (sequence.start + run.offset as usize) * H * 4, run.rows as usize * H * 4)?;
                        let destination = super::mtp::slice(target,
                            run.slot as usize * H * 2, run.rows as usize * H * 2)?;
                        meta.stream.device.run(|| {
                            // SAFETY: the Step retains target output and cache storage;
                            // append-only slots stay invisible until target publication.
                            unsafe { self.library.cuda_f32_to_bf16_async(source, destination,
                                run.rows as usize * H, meta.stream.raw) }
                        })?;
                    }
                }
            }
            let rows = logit_rows.unwrap_or(meta.rows);
            #[cfg(test)]
            if rows != 0 && kind == cuteafd_transport::ExpertV2SourceKind::Prefill {
                // Singleton controls use the same retained rows and one-row head as packed diagnostics.
                meta.stream.device.run(|| {
                    // SAFETY: Step retains both admitted owners through stream drainage.
                    unsafe { crate::shared::memory::device::copy_device_ordered(self.library,
                        input.residual.buffer, output, meta.rows * H * 4, meta.stream.raw) }
                })?;
            }
            if rows == 0 {
                // Heads/MTP reuse native scratch. Preserve every member's terminal
                // residual in the independent input owner before the first head.
                ensure!(input.residual.buffer.device_id == device.id,
                    "Step-5 packed residual must land on the entry/head device");
                meta.stream.device.run(|| {
                    // SAFETY: Step retains both admitted owners through stream drainage.
                    unsafe { crate::shared::memory::device::copy_device_ordered(self.library,
                        input.residual.buffer, output, meta.rows * H * 4, meta.stream.raw) }
                })?;
                return Ok(None);
            }
            ensure!((1..=meta.rows).contains(&rows), "Step-5 head rows outside the wave");
            let skip = (meta.rows - rows) * H * 4;
            let input = cuteafd_ffi::CuteafdDeviceBuffer { ptr: output.ptr.wrapping_byte_add(skip),
                bytes: output.bytes.checked_sub(skip).context("Step-5 head input extent")?, ..output };
            head.device_logits_on(input, rows, meta.stream).map(Some)
        })?;
        Ok((step, logits))
    }

    fn immediate(&self, sequences: &mut [(&mut Placement, &[u32])], pool: &RefPagePool,
        kind: cuteafd_transport::ExpertV2SourceKind, call: Call, logit_rows: Option<usize>) -> Result<DeviceLogits> {
        self.state.submit(|| {
            let submitted = ImmediateWave::record(sequences);
            let (step, logits) = self.state.post_execution(self.execute(sequences, pool, kind, call, logit_rows)?)?;
            let mut accepted = sequences.iter_mut().map(|(placement, tokens)| (&mut **placement, tokens.len()))
                .collect::<Vec<_>>();
            step.publish_wave(&mut accepted)?;
            *self.state.immediate.0.borrow_mut() = Some(submitted);
            Ok(logits)
        })
    }
}

impl Drop for Step5Backend<'_, '_> {
    fn drop(&mut self) { self.state.retire(); }
}

impl<'e, 'a> Backend<'a> for Step5Backend<'e, 'a> {
    type Placement = Placement;
    type Draft = NoDraft;
    type History = ();
    type Coordinates = ();
    type Encoder = crate::shared::qwen::Encoder;
    type Meta = Frontier;
    type Prefix = Step5Prefix<'e, 'a, Evidence<'e, 'a>>;

    fn geometry(&self) -> scheduler::Geometry {
        scheduler::Geometry { family: "step5", vocab_size: V, max_context: self.context,
            slots: self.sequences,
            // A call is the slots' units.
            prefill_rows: self.depth.as_ref().map_or(self.rows, |depth| depth.call_rows().min(self.rows)),
            decode_rows: self.decode.rows(),
             }
    }
    fn message_starts(&self) -> &[&str] { &["<|im_start|>"] }
    fn user_header(&self) -> Option<(&str, &str)> { Some(crate::shared::prefix::CHATML_USER) }
    fn shared_start_by_default(&self) -> bool { true }
    fn library(&self) -> &'a NativeLibrary { self.library }
    fn profile(&self) -> &RefCell<[f64; 2]> { &self.profile }
    fn prefix_cache(&self, args: &PrefixArgs, lanes: usize)
        -> Result<(Self::Prefix, PrefixCache<HostCopyEngine<'a>, Frontier>)> {
        ensure!(args.prefix_partial == Toggle::Off, "Step-5 supports exact prefix frontiers only");
        let family = Step5Prefix::with_pending(self.ranks.clone(), self.state.pending.clone())?;
        let shape = self.geometry();
        // Streamed prefill scoring uses the full native head extent even
        // when the live scheduler has a smaller explicit verify budget.
        let scoring_rows = super::live_rows::decode_rows(self.rows);
        let args = args.with_scoring(scoring_rows, scoring_rows, V)?;
        let layout = family.layout();
        let config = match self.admitted_host {
            Some((0, _)) => None,
            Some((bytes, geometry)) => {
                ensure!(geometry.unit_rows == layout.page_rows as u64
                    && geometry.page_bytes == layout.page_bytes as u64
                    && geometry.mark_bytes == layout.mark_bytes as u64
                    && geometry.draft_bytes == layout.draft_bytes as u64,
                    "Step-5 live prefix geometry differs from admitted host owner");
                let mut fixed = args.clone();
                fixed.host_cache_bytes = crate::shared::prefix::budget::HostBudget::Bytes(bytes);
                fixed.resolve_host_config(layout, shape.max_context, lanes)?
            }
            None => args.host_config(layout, shape.max_context, lanes)?,
        };
        let host = config.map(|config|
            HostCopyEngine::registered_owned(self.library, family.snapshot_owners()).map(|copy| (config, copy))).transpose()?;
        let host_bytes = host.as_ref().map_or(0, |(config, _)| config.bytes);
        let config = PrefixConfig { entries: args.prefix_cache_entries, mark_slots: family.slots(),
            keep_logits: true, min_tokens: args.prefix_cache_min_tokens };
        let cache = PrefixCache::new(layout, config, host)?;
        cuteafd_bench::context::set_kv((layout.pages * layout.page_rows) as u64, Some((layout.pages * layout.page_rows) as u64), layout.pages as u64,
            &family.record_format().to_string(), host_bytes);
        Ok((family, cache))
    }
    fn prepare(&self, job: NativeRequest, tokens: Vec<u32>) -> Result<(scheduler::Prompt, RequestMedia, Vec<EncodeJob>)> {
        if self.vision.is_none() {
            ensure!(job.media.is_empty() && job.image_groups.is_empty(), "vision is disabled");
            ensure!(job.audio.is_empty(), "no bundled audio execution owner");
            let keys = cuteafd_engine::media::MediaKeys::new(&tokens, V as u32, &[])?;
            let media = RequestMedia::new(vec![], H, tokens.len())?;
            return Ok((scheduler::Prompt { job, tokens, keys }, media, vec![]));
        }
        self.vision.as_ref().context("Step-5 media binding absent")?.prepare(job, tokens, V as u32, H, self.context)
    }
    fn probe_features(&self, _: &scheduler::Prompt, _: &mut RequestMedia, _: &mut EmbeddingCache, _: &Path) -> Result<()> { Ok(()) }
    fn coordinates(&self, _: &[u32], _: &NativeRequest, _: &RequestMedia) -> Result<()> { Ok(()) }
    fn placement(&self, pages: Vec<u32>, slot: i32) -> Placement {
        Placement { media: None, pages, sequence: slot as u64, committed: 0 }
    }
    fn bind_request(&self, placement: &mut Placement, _: (), media: RequestMedia,
        tokens: &[u32], resume: usize) -> Result<()> {
        self.state.retire();
        placement.media = (!media.spans().is_empty()).then_some(media);
        if let Some(mtp) = self.mtp { mtp.bind(placement.sequence, tokens, resume); }
        Ok(())
    }
    fn needs_snapshot_filter(&self, neural: bool) -> bool { neural && self.mtp.is_some() }
    fn snapshot_compatible(&self, saved: &Self::Meta, frontier: usize, neural: bool) -> bool {
        !neural || saved.supports_predictors(frontier, self.ranks.iter().map(|rank| {
            let rank = rank.borrow();
            rank.layout().ranks[rank.rank()].mtp_lengths.len()
        }).sum())
    }
    fn history(&self, _placement: &Placement) {}
    fn require_live(&self) -> Result<()> {
        self.state.retire(); self.execution.require_live()
    }
    fn log_table_stats(&self, _phase: &str) {}
    fn prefill_device(&self, placement: &mut Placement, tokens: &[u32], logit_rows: usize,
        pool: &RefPagePool) -> Result<Option<DeviceLogits>> {
        self.state.retire();
        ensure!(logit_rows <= tokens.len(), "Step-5 prefill logits extent");
        ensure!(logit_rows <= 1, "Step-5 multirow prefill logits require the bounded consumer");
        // The head projects only the rows serving needs, never the whole chunk.
        let logits = self.immediate(&mut [(placement, tokens)], pool,
            cuteafd_transport::ExpertV2SourceKind::Prefill, Call::Prefill, Some(logit_rows.max(1)))?;
        if logit_rows == 0 { return Ok(None); }
        Ok(Some(logits))
    }
    fn streamed_prefill_scoring(&self) -> bool { true }
    fn prefill_scoring(&self, placement: &mut Placement, tokens: &[u32], logit_rows: usize,
        position: usize, probe: &crate::shared::probe::ProbeRef, pool: &RefPagePool)
        -> Result<Option<crate::shared::probe::ScoreLogits>> {
        if logit_rows <= 1 {
            return Ok(self.prefill_device(placement, tokens, logit_rows, pool)?
                .map(crate::shared::probe::ScoreLogits::Device));
        }
        ensure!(logit_rows <= tokens.len(), "Step-5 scoring logits extent");
        self.state.submit(|| {
            let (mut step, _) = self.state.post_execution(self.execute_inner(&[(&mut *placement, tokens)], pool,
                cuteafd_transport::ExpertV2SourceKind::Prefill, Call::Prefill, Some(0))?)?;
            let rank = self.execution.ownership().execution().spec().head_gpu as usize;
            let head = self.execution.head()?;
            let scoring = crate::shared::probe::ScoringRows { consumer: probe, position };
            // The complete transformer call stays intact. Its terminal residual
            // was retained in the independent input owner before head scratch reuse.
            step.compose(rank, head, |head, meta| {
                for span in crate::shared::probe::head_spans(logit_rows, self.rows.min(64))? {
                    let source = super::mtp::slice(self.inputs.residual.buffer,
                        (tokens.len() - logit_rows + span.start) * H * 4, span.len() * H * 4)?;
                    let logits = head.device_logits_on(source, span.len(), meta.stream)?;
                    scoring.record(self.library, span.start, &logits)?;
                }
                Ok(())
            })?;
            step.publish_wave(&mut [(placement, tokens.len())])?;
            Ok(Some(crate::shared::probe::ScoreLogits::Recorded))
        })
    }
    fn packed_limits(&self) -> Option<crate::shared::prefill_packing::Limits> {
        // BMS pages prefill every request alone ([`Self::with_bms_sealer`]).
        self.bms.is_none().then(|| self.packing_limits())
    }
    fn prefill_packed(&self, sequences: &mut [scheduler::PrefillSeq<'_, Placement, NoDraft>], pool: &RefPagePool,
        on_logits: &mut dyn FnMut(usize, DeviceLogits) -> crate::shared::prefill_packing::MemberOutcome)
        -> Result<Vec<Result<()>>> {
        ensure!(sequences.iter().all(|s| s.start == s.placement.committed),
            "Step-5 packed member frontier differs from placement");
        let segments = crate::shared::prefill_packing::plan(&sequences.iter()
            .map(|s| (s.start, s.tokens.len())).collect::<Vec<_>>(), &self.packing_limits())?;
        self.state.submit(|| {
            let mut target = sequences.iter_mut().map(|s| (&mut *s.placement, s.tokens)).collect::<Vec<_>>();
            let (step, _) = self.state.post_execution(self.execute_inner(&target, pool,
                cuteafd_transport::ExpertV2SourceKind::Prefill, Call::Prefill, Some(0))?)?;
            let mut accepted = target.iter_mut().map(|(placement, tokens)| (&mut **placement, tokens.len()))
                .collect::<Vec<_>>();
            step.publish_wave(&mut accepted)?;
            drop(accepted);
            drop(target);
            let rank = self.execution.ownership().execution().spec().head_gpu as usize;
            let stages = self.execution.stages();
            let stream = &stages[rank].stream;
            let head = self.execution.head()?;
            let mut guard = stream.cancellation_guard("Step-5 packed member head");
            let outcomes = crate::shared::prefill_packing::finish_members(segments.len(), |i| {
                let sequence = &mut sequences[i];
                if sequence.neural {
                    self.prefill_draft(sequence.placement, sequence.start, sequence.tokens,
                        sequence.next, sequence.draft)?;
                }
                let source = super::mtp::slice(self.inputs.residual.buffer,
                    (segments[i].end_row() - 1) * H * 4, H * 4)?;
                // Downloads and selection wait on the producing stream. If the
                // member needs neither, the next head or target reuses scratch
                // on this same stream without a host fence.
                head.device_logits_on(source, 1, stream)
            }, on_logits)?;
            guard.complete = true;
            Ok(outcomes)
        })
    }

    fn verify_device(&self, sequences: &mut [(&mut Placement, &[u32])], speculative: bool,
        pool: &RefPagePool) -> Result<Option<DeviceLogits>> {
        let rows = sequences.iter().try_fold(0usize, |sum, (_, tokens)| sum.checked_add(tokens.len()))
            .context("Step-5 verify row count overflow")?;
        ensure!(rows > 0 && rows <= self.decode.rows(), "Step-5 verify rows exceed admitted budget");
        self.state.verify(|| self.execute(sequences, pool, verify_kind(speculative), Call::Append, None)).map(Some)
    }
    /// Teacher-forced rows take the wire of a plain live step (#838), with graphs off.
    fn score_device(&self, sequences: &mut [(&mut Placement, &[u32])], pool: &RefPagePool)
        -> Result<Option<DeviceLogits>> {
        self.state.retire();
        self.execution.without_graphs(|| self.immediate(sequences, pool,
            verify_kind(false), Call::Append, None).map(Some))
    }
    fn verify_bucket_rows(&self, rows: usize, _speculative: bool) -> usize { rows }
    fn verify_attention_trace(&self, contexts: &[Vec<usize>], rows: usize) -> crate::shared::speculation_trace::Deferred {
        let contexts = contexts.to_vec();
        crate::shared::speculation_trace::Deferred::new(move || serde_json::json!({"kind":"step5_swa512_csa64", "rows":rows, "contexts":contexts,
            "attention":"eager_per_sequence", "arithmetic":"eager"}))
    }
    fn prefill_draft(&self, placement: &Placement, start: usize, chunk: &[u32], _next: Option<u32>,
        draft: &mut NoDraft) -> Result<()> {
        let mtp = self.mtp.context("Step-5 MTP runtime is not admitted")?;
        mtp.prefill(&self.ranks[mtp.rank()].borrow(), placement, start, chunk, draft, self.embedding)
    }
    fn draft(&self, sequences: &mut [scheduler::DraftSeq<'_, Placement, NoDraft>],
        timing: &mut scheduler::DraftTiming, _selector: &mut crate::shared::token_io::TokenSelector<'_>) -> Result<Vec<Vec<u32>>> {
        let mtp = self.mtp.context("Step-5 MTP runtime is not admitted")?;
        let started = std::time::Instant::now();
        let cache = self.ranks[mtp.rank()].borrow();
        let requests = sequences.iter().map(|sequence| super::mtp::DraftRequest {
            sequence: sequence.placement.sequence,
            frontier: sequence.placement.committed,
            state: sequence.seq,
            depth: sequence.depth,
        }).collect::<Vec<_>>();
        let output = mtp.draft_wave(&cache, &requests, self.embedding);
        timing.seconds += started.elapsed().as_secs_f64();
        timing.steps += sequences.iter().map(|s| s.depth).sum::<usize>();
        output
    }
    /// The shared scheduler seals the pages a host commit completes and clamps verify windows to
    /// the anchor's page through this (RFC #402 C4, C5); `None` leaves every other format as is.
    fn bms_sealer(&self) -> Option<&dyn crate::shared::bms_seal::BmsPageSealer> {
        self.bms.map(|sealer| sealer as &dyn crate::shared::bms_seal::BmsPageSealer)
    }
    fn accept(&self, verified: &mut [scheduler::Verified<'_, Placement, NoDraft, ()>],
        speculative: bool) -> Result<()> {
        let pending = self.state.take_pending();
        ensure!(!verified.iter().any(|v| v.neural) || self.mtp.is_some(), "Step-5 MTP runtime is not admitted");
        if let Some(step) = pending {
            let mut accepted = Vec::with_capacity(verified.len());
            for sequence in verified.iter_mut() {
                let rows = sequence.kept.map_or(0, |(rows, _)| rows);
                ensure!(rows <= sequence.rows.len(), "Step-5 accepted rows exceed proposal");
                // A failed emission may advance the scheduler's logical length;
                // no accepted evidence means that sequence's native frontier stays put.
                if rows == 0 { sequence.placement.committed = sequence.start; }
                accepted.push((&mut *sequence.placement, rows));
            }
            step.publish_wave(&mut accepted)?;
        } else {
            ensure!(!speculative, "Step-5 speculative accept requires pending Step evidence");
            self.state.immediate.accept(verified)?;
        }
        if verified.iter().any(|v| v.neural) {
            let mtp = self.mtp.context("Step-5 MTP runtime is not admitted")?;
            let cache = self.ranks[mtp.rank()].borrow();
            // Finished turns can still publish prefix marks; catch up their
            // accepted predictor state before the shared scheduler snapshots it.
            let mut accepted = Vec::new();
            for sequence in verified.iter_mut().filter(|v| v.neural) {
                if let Some((kept, after)) = sequence.neural_kept() {
                    accepted.push(super::mtp::AcceptRequest {
                        sequence: sequence.placement.sequence,
                        start: sequence.start,
                        tokens: &sequence.rows[..kept],
                        after,
                        state: sequence.seq,
                    });
                }
            }
            if !accepted.is_empty() {
                mtp.accept_wave(&cache, &mut accepted, self.embedding)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scoring_consumes_bounded_heads_before_transaction_publication() {
        let source = include_str!("backend.rs");
        let scoring = source.split("fn prefill_scoring(").nth(1).unwrap()
            .split("fn packed_limits(").next().unwrap();
        assert!(source.contains("fn streamed_prefill_scoring(&self) -> bool { true }"));
        assert!(scoring.contains("ExpertV2SourceKind::Prefill, Call::Prefill, Some(0)"));
        assert!(scoring.contains("head_spans(logit_rows, self.rows.min(64))"));
        assert!(scoring.contains("self.inputs.residual.buffer"));
        assert!(scoring.find("step.compose(").unwrap() < scoring.find("scoring.record(").unwrap());
        assert!(scoring.find("scoring.record(").unwrap() < scoring.find("step.publish_wave(").unwrap());
        assert!(scoring.contains("ScoreLogits::Recorded"));
        assert!(!scoring.contains("Allocation::new"));
        let execute = source.split("fn execute_inner(").nth(1).unwrap()
            .split("fn immediate(").next().unwrap();
        assert!(execute.contains("if rows == 0"));
        assert!(execute.contains("input.residual.buffer, output, meta.rows * H * 4"));
    }

    #[test]
    fn scoring_head_spans_cover_suffix_without_changing_transformer_rows() {
        for total in [2, 63, 64, 65, 2048, 8192, 12345] {
            for wanted in [2, total] {
                if wanted > total { continue; }
                let mut seen = Vec::new();
                for span in crate::shared::probe::head_spans(wanted, 64).unwrap() {
                    assert!(span.len() <= 64);
                    seen.extend(total - wanted + span.start..total - wanted + span.end);
                }
                assert_eq!(seen, (total - wanted..total).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn packed_check_cancellation_is_member_local_and_heads_finish_before_scratch_reuse() {
        use crate::shared::prefill_packing::{finish_members, member_outcomes};
        let scratch = Cell::new(usize::MAX);
        let consumed = RefCell::new(Vec::new());
        let outcomes = finish_members(3, |i| { scratch.set(i); Ok(i) }, &mut |i, row| {
            assert_eq!(scratch.get(), row);
            consumed.borrow_mut().push(i);
            Ok(if i == 1 { Err(anyhow::anyhow!("client cancelled")) } else { Ok(()) })
        });
        let outcomes = member_outcomes(3, outcomes);
        assert_eq!(*consumed.borrow(), [0, 1, 2]);
        assert!(outcomes[0].is_ok() && outcomes[1].is_err() && outcomes[2].is_ok());
        let failed = finish_members(3, |i| { ensure!(i != 1, "device failure"); Ok(i) },
            &mut |_, _| Ok(Ok(())));
        assert!(member_outcomes(3, failed).iter().all(Result::is_err));
    }

    #[test]
    fn packed_check_exact_mode_honours_loaded_routes_and_unknown_metadata_runs_alone() -> Result<()> {
        use cuteafd_transport::worker_selection::{ExpertGroupingSelector, InstalledExpertGrouping,
            InstalledExpertVariant, WorkerIdentity, WorkerSelection};
        use crate::shared::prefill_packing::{groups, plan, Limits};
        let identity: WorkerIdentity = serde_json::from_value(serde_json::json!({
            "checkpoint": "0".repeat(64), "manifest": null, "geometry": [4096, 352, 8, 1536, 91],
            "world": 4 }))?;
        let variant = |cut| InstalledExpertVariant::from_queries(256, |_| Ok(64))?
            .with_arithmetic_routes(|rows| Ok(Some(if rows <= cut { (1, cut) } else { (2, 256) })));
        let report = InstalledExpertGrouping::new(WorkerSelection::new(identity.clone(), &[3, 4])?,
            0, 256, ExpertGroupingSelector::Fp8Nearest, vec![variant(80)?])?
            .with_bf16_variants(vec![variant(32)?])?;
        let cap = |reports: &[InstalledExpertGrouping], inputs: &[(usize, bool)]|
            super::super::execution::packed_route_cap(256, reports, inputs);
        assert_eq!(cap(&[report.clone()], &[(3, false), (4, false)]), 80);
        assert_eq!(cap(&[report.clone()], &[(3, true), (4, true)]), 32);
        assert_eq!(cap(&[report.clone()], &[(3, false), (5, false)]), 0);
        assert_eq!(cap(&[], &[(3, false)]), 0);
        let limits = Limits { rows: cap(&[report], &[(3, true)]), chunk_rows: 256,
            max_context: 4096, taps: None };
        let chunks = [(0, 7), (65, 17), (0, 9), (511, 64), (0, 1)];
        assert_eq!(groups(chunks.len(), |range| plan(&chunks[range], &limits).is_ok()),
            [0..2, 2..3, 3..4, 4..5]);
        let unknown = InstalledExpertGrouping::new(WorkerSelection::new(identity, &[3])?,
            0, 256, ExpertGroupingSelector::Fp8Nearest,
            vec![InstalledExpertVariant::from_queries(256, |_| Ok(64))?])?;
        assert_eq!(cap(&[unknown], &[(3, false)]), 0);
        Ok(())
    }

    #[test]
    fn scored_decode_steps_take_the_decode_wave_and_speculation_its_own() {
        use cuteafd_transport::ExpertV2SourceKind::{Decode, MtpVerify};
        assert_eq!(verify_kind(false), Decode);
        assert_eq!(verify_kind(true), MtpVerify);
        let source = include_str!("backend.rs");
        let scoring = source.split_once("    fn score_device(").unwrap().1
            .split_once("    fn verify_bucket_rows(").unwrap().0;
        assert!(scoring.contains("verify_kind(false), Call::Append, None") && !scoring.contains("Prefill"));
        assert!(scoring.contains("without_graphs("));
    }

    #[test]
    fn immediate_accept_matches_consumes_and_retires_exact_wave() -> Result<()> {
        for fault in 0..8 {
            let wave = ImmediateWave::default();
            let mut placement = Placement { media: None, pages: vec![3], sequence: 2, committed: 7 };
            let tokens = [11, 13];
            *wave.0.borrow_mut() = Some(ImmediateWave::record(&[(&mut placement, &tokens)]));
            placement.committed = 9;
            let mut draft = NoDraft::default();
            let mut actual = scheduler::Verified { placement: &mut placement, seq: &mut draft,
                start: 7, history: (), rows: &tokens, first_row: 0, kept: Some((2, 17)), finished: false, neural: false };
            match fault {
                1 => actual.placement.sequence = 1,
                2 => actual.placement.pages[0] = 4,
                3 => actual.start = 6,
                4 => actual.rows = &[11, 14],
                5 => actual.placement.committed = 8,
                6 => actual.kept = Some((1, 17)),
                7 => actual.kept = None,
                _ => (),
            }
            let accepted = wave.accept(&[actual]);
            assert_eq!(accepted.is_ok(), fault == 0, "fault {fault}");
            assert!(wave.accept(&[]).is_err(), "accept always consumes its wave");
        }
        // A terminal emission/grammar failure needs no retained frontier. Its
        // already-published state is released, never rolled back approximately.
        for committed in 6..=10 {
            let wave = ImmediateWave::default();
            let mut placement = Placement { media: None, pages: vec![3], sequence: 2, committed: 7 };
            *wave.0.borrow_mut() = Some(ImmediateWave::record(&[(&mut placement, &[11, 13])]));
            placement.committed = committed;
            let mut draft = NoDraft::default();
            let result = wave.accept(&[scheduler::Verified { placement: &mut placement, seq: &mut draft,
                start: 7, history: (), rows: &[11, 13], first_row: 0, kept: None, finished: true, neural: false }]);
            assert_eq!(result.is_ok(), (7..=9).contains(&committed));
            assert!(wave.accept(&[]).is_err());
            *wave.0.borrow_mut() = Some(ImmediateWave::record(&[(&mut placement, &[17])]));
            wave.retire();
            assert!(wave.accept(&[]).is_err());
        }
        Ok(())
    }

    #[test]
    fn backend_failure_drains_before_reuse_and_frontier_publication() -> Result<()> {
        use std::rc::Rc;
        struct Evidence(Rc<Cell<usize>>);
        impl Drop for Evidence { fn drop(&mut self) { self.0.set(self.0.get() + 1); } }
        let drains = Rc::new(Cell::new(0));
        let state = BackendState::new(true);
        assert!(state.verify(|| Ok((Evidence(drains.clone()), 7))).is_err());
        assert_eq!(drains.get(), 1);
        assert!(state.take_pending().is_none());
        assert_eq!(state.verify(|| Ok((Evidence(drains.clone()), 8)))?, 8);
        assert_eq!(drains.get(), 1);
        drop(state.take_pending());
        assert_eq!(drains.get(), 2);
        let frontier = Cell::new(0);
        state.fail_verify_once.set(true);
        assert!(state.submit(|| {
            let evidence = state.post_execution(Evidence(drains.clone()))?;
            frontier.set(1);
            drop(evidence);
            Ok(())
        }).is_err());
        assert_eq!(frontier.get(), 0);
        assert_eq!(drains.get(), 3);
        state.submit(|| { frontier.set(1); Ok(()) })?;
        assert_eq!(frontier.get(), 1);
        Ok(())
    }
    #[test]
    fn failed_execution_does_not_consume_post_execution_injection() -> Result<()> {
        let state = BackendState::<()>::new(true);
        let failed: Result<()> = state.submit(|| anyhow::bail!("execution failed"));
        assert!(failed.is_err());
        assert!(state.fail_verify_once.get());
        assert!(state.verify(|| Ok(((), ()))).is_err());
        assert!(!state.fail_verify_once.get());
        state.verify(|| Ok(((), ())))?;
        Ok(())
    }

    #[test]
    fn input_admission_checks_row_bounds_and_complete_bridge_storage() -> Result<()> {
        let limit = cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillLimits::default().max_span_rows as usize;
        for rows in [1, 16, 4096, 8192, limit] { assert_eq!(Inputs::bytes(rows)?, (rows * (4 + H * 6)) as u64); }
        for rows in [0, limit + 1, usize::MAX] { assert!(Inputs::bytes(rows).is_err()); }
        Ok(())
    }

    #[test]
    fn probe_records_step5_prefill_units_for_multi_unit_seed_and_short_continuation() -> Result<()> {
        use crate::shared::prefill_pipeline::{FfnRoute, PrefillHooks, Unit, prefill_units, run_prefill_units};
        use crate::shared::qwen::scheduler::observe_prefill;
        use cuteafd_api::openai::probe::{Probe, ProbeSpec};

        struct NoopHooks;
        impl PrefillHooks for NoopHooks {
            type Ticket = ();
            fn route(&self, _: usize) -> FfnRoute { FfnRoute::Spark }
            fn begin_unit(&mut self, _: &Unit) -> Result<()> { Ok(()) }
            fn attention(&mut self, _: usize, _: &Unit) -> Result<()> { Ok(()) }
            fn local_ffn(&mut self, _: usize, _: &Unit) -> Result<()> { Ok(()) }
            fn send_experts(&mut self, _: usize, _: &Unit) -> Result<()> { Ok(()) }
            fn land_experts(&mut self, _: usize, _: &Unit, _: ()) -> Result<()> { Ok(()) }
            fn end_unit(&mut self, _: &Unit) -> Result<()> { Ok(()) }
            fn commit_unit(&mut self, _: &Unit) -> Result<()> { Ok(()) }
        }

        // Seed prompt (> unit_rows, waves > 1) runs `enqueue_units` -> `run_prefill_units`.
        let seed = Some(Probe::new(ProbeSpec { record_rows: 1, ..ProbeSpec::default() }));
        let ((), seed_units) = observe_prefill(|| {
            let units = prefill_units(3 * 2048, 2048, 4, 64)?
                .into_iter().enumerate().map(|(index, rows)| Unit {
                    index, sequence: 0, segments: Vec::new(), rows, layers: 0..2, slot: index % 4, barrier: false,
                }).collect::<Vec<_>>();
            run_prefill_units(&mut NoopHooks, &units, 4)
        })?;
        crate::shared::probe::prefill_units(&seed, seed_units);
        assert_eq!(seed.as_ref().unwrap().record().last_prefill_units, Some(3));

        // 64-token continuation (<= unit_rows) runs Step-5's single-unit `enqueue` without `run_prefill_units`.
        let warm = Some(Probe::new(ProbeSpec { record_rows: 1, ..ProbeSpec::default() }));
        let ((), warm_units) = observe_prefill(|| Ok(()))?;
        crate::shared::probe::prefill_units(&warm, warm_units);
        assert_eq!(warm.as_ref().unwrap().record().last_prefill_units, Some(1));
        Ok(())
    }
}
