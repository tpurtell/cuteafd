//! Predictor input and independent cache coordinates; no scheduler frontier advances here.
use crate::shared::memory::weight_arena::DeviceWeightArena;
use super::{weights::load_operand, scratch::{Arena, CompactKv, Plane}};
use cuteafd_loader::plan::families::step5::native;
use crate::shared::memory::{device::{Allocation, Device, Event, Stream}, Tag};
use anyhow::{ensure, Context, Result};
use cuteafd_core::DType;
use cuteafd_core::GqaPlaneKvLayout;
use cuteafd_ffi::{programs::{Program, ProgramSpec, Programs, Scalar}, CuteafdDeviceBuffer};
use cuteafd_loader::plan::{checkpoint::Checkpoint,
    families::step5::{Config, coordinator::{RankWeightLayout, WeightOperand}}};
use std::rc::Rc;
use cuteafd_core::memory_layout::ArenaTag;

const H: usize = 4096;
const NORM_POINTERS: &[&str] = &["x", "weight", "bias", "cos", "sin", "positions", "out"];
const EH_POINTERS: &[&str] = &["x", "w", "out"];

fn planes(rows: usize) -> Result<[usize; 6]> {
    native::mtp_input_planes(rows)
}

fn validate_programs(norm: &ProgramSpec, eh: &ProgramSpec, rows: usize) -> Result<()> {
    planes(rows)?;
    let g = &norm.geometry;
    ensure!(norm.pointers == NORM_POINTERS && norm.scalar_kinds == b"if"
        && norm.capacity_rows as usize >= rows && norm.scratch.is_empty()
        && g["width"] == H && g["heads"] == 1 && g["zero_centered"] == true
        && g["subtract_mean"] == false && g["bias"] == false && g["rotary"] == 0
        && g["epsilon"] == "runtime_float32", "Step-5 predictor input norm ABI/geometry");
    let g = &eh.geometry;
    ensure!(eh.pointers == EH_POINTERS && eh.scalar_kinds == b"i"
        && eh.capacity_rows as usize >= rows && eh.scratch.is_empty()
        && g["width"] == 2 * H && g["outputs"] == H
        && g["output_dtype"] == "torch.bfloat16" && g["skinny_rows"] == 0,
        "Step-5 predictor EH ABI/geometry");
    Ok(())
}

pub(super) struct InputPlan {
    layout: RankWeightLayout,
    weights: Vec<WeightOperand>,
    /// The stage's native K4 eh_proj `.weight` name (EXL3 checkpoints).
    native: Option<String>,
    rows: usize,
    epsilon: f32,
    bytes: u64,
}
impl InputPlan {
    pub(super) fn prepare(programs: &Programs<'_>, checkpoint: &Checkpoint,
        stage: usize, rows: usize, contract: &cuteafd_loader::plan::families::step5::coordinator::CoordinatorContract) -> Result<Self> {
        let layout = RankWeightLayout::mtp_stage_from_contract(checkpoint, contract, stage)?;
        let cfg = Config::parse(checkpoint)?;
        let prefix = format!("model.layers.{}.", cfg.layers + stage);
        let eh_name = format!("{prefix}eh_proj.weight");
        let native=layout.native_projection(&eh_name).then(||->Result<_> {
            ensure!(layout.projection_shape(&eh_name)==Some([H,2*H]),"Step-5 nativeEHshape");
            Ok(eh_name.clone())
        }).transpose()?;
        let bf16_eh: &[(&str, DType, Vec<usize>)] = &[("eh_proj.weight", DType::Bf16, vec![H, 2 * H])];
        let weights = [("enorm.weight", DType::F32, vec![H]),
            ("hnorm.weight", DType::F32, vec![H])].into_iter()
            .chain(if native.is_some() { &[][..] } else { bf16_eh }.iter().cloned())
            .map(|(suffix, dtype, shape)| {
                let name = format!("{prefix}{suffix}");
                let weight = layout.operands.iter().find(|w| w.name == name)
                    .context("Step-5 predictor input operand missing")?;
                ensure!(weight.dtype == dtype && weight.shape == shape,
                    "Step-5 predictor input operand shape/dtype: {name}");
                Ok(weight.clone())
            }).collect::<Result<Vec<_>>>()?;
        validate_programs(programs.spec("step5_final_norm")?,
            programs.spec("step5_mtp_eh")?, rows)?;
        let native_bytes = match &native {
            Some(name)=>layout.projection_bytes(name).unwrap().checked_add(
                if layout.native_operand(name).is_some_and(|owner|owner.fp8()) {256}
                else {cuteafd_loader::formats::trellis_core::ProjectionScratchLayout::new(2*H,H,rows)?.packed_bytes()? as u64})
                .context("Step-5 nativeEHoverflow")?,
            None => 0,
        };
        let bytes = weights.iter().map(|w| w.allocation_bytes)
            .chain(planes(rows)?.into_iter().map(|n| n as u64)).chain([native_bytes])
            .try_fold(0u64, u64::checked_add).context("Step-5 predictor input byte overflow")?;
        Ok(Self { layout, weights, native, rows, epsilon: cfg.norm_eps, bytes })
    }

    pub(super) fn bytes(&self) -> u64 { self.bytes }
}

struct InputWeights<'a> {
    norm: Program<'a>,
    eh: Program<'a>,
    weights: Vec<Allocation<'a>>,
    epsilon: f32,
    native: Option<(super::native::NativeLinear<'a>, super::native::NativeScratch<'a>)>,
}

pub(super) struct InputOwner<'a> {
    // This lane stream drains before any borrowed programs or storage retire.
    stream: Rc<Stream<'a>>,
    immutable: Rc<InputWeights<'a>>,
    planes: Vec<Plane<'a>>,
    rows: usize,
}
impl<'a> InputOwner<'a> {
    fn inventory(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>, prefix: &str) -> Result<()> {
        let weights = &self.immutable;
        let native = weights.native.iter().map(|(linear, _)| linear).collect::<Vec<_>>();
        super::native::inventory_owner(inventory, prefix, weights.weights.iter().map(Some), &native)
    }

    pub(super) fn load(device: Device<'a>, programs: &'a Programs<'a>,
        checkpoint: &'a Checkpoint, plan: InputPlan, stream: Rc<Stream<'a>>,
        available: u64, reservations: &[u64], arena: &Arena<'a>, weight_arena: &DeviceWeightArena<'a>) -> Result<Self> {
        let bytes = reservations.iter().try_fold(plan.bytes, |n, v| n.checked_add(*v))
            .context("Step-5 predictor input reservation overflow")?;
        ensure!(bytes <= available && stream.device.id == device.id
            && std::ptr::eq(stream.device.library, device.library),
            "Step-5 predictor input admission/device mismatch");
        let immutable = device.run(|| {
            let norm = programs.program("step5_final_norm", NORM_POINTERS)?;
            let eh = programs.program("step5_mtp_eh", EH_POINTERS)?;
            let weights = plan.weights.iter()
                .map(|w| load_operand(device, checkpoint, &plan.layout, w, Some(weight_arena)))
                .collect::<Result<Vec<_>>>()?;
            let native = plan.native.as_ref().map(|name| -> Result<_> {
                let mut layer = super::native::NativeLayer::load(device, programs, checkpoint, &plan.layout,
                    plan.rows, |n| n == name, Some(weight_arena))?;
                let layout = layer.scratch_layout(plan.rows)?.context("native eh scratch")?;
                let linear = Rc::try_unwrap(layer.linears.remove(name).context("native eh")?)
                    .map_err(|_| anyhow::anyhow!("native eh aliased"))?;
                Ok((linear, super::native::NativeScratch::allocate(device, &layout, crate::shared::memory::Tag::drafter_workspace("step5/mtp-projection"))?))
            }).transpose()?;
            Ok(Rc::new(InputWeights { norm, eh, weights, epsilon: plan.epsilon, native }))
        })?;
        Self::workspace(stream, immutable, plan.rows, arena)
    }

    fn workspace(stream: Rc<Stream<'a>>, immutable: Rc<InputWeights<'a>>,
        rows: usize, arena: &Arena<'a>) -> Result<Self> {
        let planes = arena.planes(stream.device, &planes(rows)?,
            usize::try_from(native::mtp_input_offset(rows)?)?)?;
        Ok(Self { stream, immutable, planes, rows })
    }

    /// Embedding BF16 and the previous predictor's own F32 residual are retained
    /// by the enclosing transaction through this stream's drain. Stage zero uses
    /// target hidden, not a different predictor's cache or normalized head input.
    pub(super) fn enqueue(&self, embedding: CuteafdDeviceBuffer,
        previous_hidden: CuteafdDeviceBuffer, rows: usize) -> Result<CuteafdDeviceBuffer> {
        ensure!((1..=self.rows).contains(&rows), "Step-5 predictor input active rows");
        for (buffer, element) in [(embedding, 2), (previous_hidden, 4)] {
            ensure!(!buffer.ptr.is_null() && buffer.bytes >= rows * H * element
                && buffer.device_id == self.stream.device.id,
                "Step-5 predictor input buffer extent/device");
        }
        let mut guard = self.stream.cancellation_guard("Step-5 predictor input borrow");
        self.stream.device.run(|| {
            let library = self.stream.device.library;
            let p = |n: usize| self.planes[n].buffer.ptr;
            let w = |n: usize| self.immutable.weights[n].buffer.ptr;
            let scalars = [Scalar::I32(rows as i32), Scalar::F32(self.immutable.epsilon)];
            // SAFETY: checked external inputs and all private, disjoint planes
            // stay live until this stream drains. Norm's unused operands are ignored.
            unsafe {
                library.cuda_f32_to_bf16_async(previous_hidden, self.planes[0].buffer,
                    rows * H, self.stream.raw)?;
                self.immutable.norm.launch(&[embedding.ptr, w(0), w(0), w(0), w(0), w(0), p(1)],
                    &scalars, self.stream.raw)?;
                self.immutable.norm.launch(&[p(0), w(1), w(1), w(1), w(1), w(1), p(2)],
                    &scalars, self.stream.raw)?;
                library.glm_dflash_tap(p(1), p(3), rows, H, 2 * H, 0, self.stream.raw)?;
                library.glm_dflash_tap(p(2), p(3), rows, H, 2 * H, H, self.stream.raw)?;
                if let Some((linear, scratch)) = &self.immutable.native {
                    let view = |n: usize, width: usize| CuteafdDeviceBuffer { bytes: rows * width * 2,
                        ..self.planes[n].buffer };
                    linear.launch(rows, view(3, 2 * H), view(4, H), &scratch.scratch, self.stream.raw)?;
                } else {
                    self.immutable.eh.launch(&[p(3), w(2), p(4)],
                        &[Scalar::I32(rows as i32)], self.stream.raw)?;
                }
                library.cuda_zero_bytes_async(self.planes[5].buffer, rows * H * 4, self.stream.raw)?;
                library.cuda_accumulate_bf16_to_f32_async(self.planes[4].buffer,
                    self.planes[5].buffer, rows * H, self.stream.raw)?;
            }
            Ok(())
        })?;
        guard.complete = true;
        Ok(self.planes[5].buffer)
    }
}
impl Drop for InputOwner<'_> {
    fn drop(&mut self) { self.stream.drain_or_abort("Step-5 predictor input owner"); }
}

/// Teacher stage s starts at global s+1. KV rows are local to that stage;
/// page-aligned rebasing bounds table storage without changing RoPE or key order.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Coordinates {
    global: Vec<i64>,
    local: Vec<i64>,
    table: Vec<i32>,
    base: u64,
    end: u64,
}
impl Coordinates {
    fn new(stage: usize, base: u64, rows: usize, context: u64,
        ring: cuteafd_core::prefix::AppendRing) -> Result<Self> {
        ensure!(stage < 3 && (1..=4096).contains(&rows)
            && ring.window == 512 && ring.rows > 0 && ring.rows % 64 == 0
            && ring.step > 0 && ring.rows >= ring.window.saturating_add(ring.step),
            "Step-5 predictor coordinate geometry");
        let end = base.checked_add(rows as u64).context("Step-5 predictor frontier overflow")?;
        let origin = stage as u64 + 1;
        ensure!(rows as u64 <= ring.step && end.checked_add(origin).is_some_and(|n|
            n <= context && n <= i64::MAX as u64), "Step-5 predictor context/step extent");
        let shift = base.saturating_sub(ring.window) / 64 * 64;
        let width = (end - shift).div_ceil(64);
        let pages = ring.rows / 64;
        let table = (0..width).map(|p| ((shift / 64 + p) % pages) as i32).collect();
        Ok(Self { global: (base..end).map(|p| (p + origin) as i64).collect(),
            local: (base..end).map(|p| (p - shift) as i64).collect(), table, base, end })
    }
}

fn align8(bytes: usize) -> Result<usize> {
    bytes
        .checked_add(7)
        .map(|n| n & !7)
        .context("Step-5 predictor upload alignment overflow")
}

/// Pure double-buffered ring state over `[0, 2 * half_bytes)`.
///
/// Invariants:
/// - `pending[active]` is always `false`: `[cursor..half_bytes)` of `active`
///   has no in-flight H2D reads on the stage stream.
/// - When `pending[1 - active]` is `true`, its CUDA event was recorded on the
///   stage stream after the last H2D read from that half.
#[derive(Debug, Clone, PartialEq, Eq)]
struct UploadRingState {
    half_bytes: usize,
    active: usize,
    cursor: usize,
    pending: [bool; 2],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct UploadPlan {
    sync_half: Option<usize>,
    record_half: Option<usize>,
    half: usize,
    offset: usize,
    aligned: usize,
}

impl UploadRingState {
    fn new(half_bytes: usize) -> Result<Self> {
        ensure!(half_bytes > 0 && half_bytes % 8 == 0, "Step-5 predictor upload half geometry");
        Ok(Self { half_bytes, active: 0, cursor: 0, pending: [false, false] })
    }

    fn plan(&self, len: usize) -> Result<UploadPlan> {
        ensure!(len <= self.half_bytes, "Step-5 retained upload extent");
        let aligned = align8(len)?;
        if self.cursor.checked_add(aligned).is_some_and(|end| end <= self.half_bytes) {
            Ok(UploadPlan {
                sync_half: None,
                record_half: None,
                half: self.active,
                offset: self.active * self.half_bytes + self.cursor,
                aligned,
            })
        } else {
            let next = 1 - self.active;
            Ok(UploadPlan {
                sync_half: self.pending[next].then_some(next),
                record_half: (self.cursor > 0).then_some(self.active),
                half: next,
                offset: next * self.half_bytes,
                aligned,
            })
        }
    }

    fn mark_synced(&mut self, half: usize) {
        self.pending[half] = false;
    }

    fn switch_after_record(&mut self, recorded_half: Option<usize>, next_half: usize) {
        if let Some(half) = recorded_half {
            self.pending[half] = true;
        }
        self.active = next_half;
        self.cursor = 0;
        debug_assert!(!self.pending[self.active]);
    }

    fn commit(&mut self, aligned: usize) {
        self.cursor += aligned;
        debug_assert!(self.cursor <= self.half_bytes);
    }

    fn mark_drained(&mut self) {
        self.active = 0;
        self.cursor = 0;
        self.pending = [false, false];
    }
}

struct UploadRing<'a> {
    storage: crate::shared::memory::HostAllocation<'a>,
    state: UploadRingState,
    done: [Event<'a>; 2],
}
impl<'a> UploadRing<'a> {
    fn new(device: Device<'a>, half_bytes: usize) -> Result<Self> {
        let state = UploadRingState::new(half_bytes)?;
        let total = half_bytes.checked_mul(2).context("Step-5 predictor upload ring overflow")?;
        let storage = crate::shared::memory::HostAllocation::new(
            device.library,
            total,
            Tag::staging("step5/mtp-uploads"),
        )?;
        let done = [Event::new(device)?, Event::new(device)?];
        Ok(Self { storage, state, done })
    }

    fn upload(&mut self, stream: &Stream<'a>, target: CuteafdDeviceBuffer, bytes: &[u8]) -> Result<()> {
        ensure!(bytes.len() <= target.bytes, "Step-5 retained upload extent");
        if bytes.is_empty() {
            return Ok(());
        }
        let plan = self.state.plan(bytes.len())?;
        if let Some(half) = plan.sync_half {
            stream.device.run(|| {
                // SAFETY: this event marks the last H2D read of this pinned half;
                // no later stream operation reads its host bytes before reuse.
                unsafe { stream.device.library.cuda_event_synchronize(self.done[half].raw) }
            })?;
            self.state.mark_synced(half);
        }
        if plan.half != self.state.active {
            if let Some(half) = plan.record_half {
                self.done[half].record(stream)?;
            }
            self.state.switch_after_record(plan.record_half, plan.half);
        }
        let range = plan.offset..plan.offset + bytes.len();
        self.storage.bytes_mut()[range.clone()].copy_from_slice(bytes);
        stream.device.run(|| {
            // SAFETY: private pinned sources and device destinations survive
            // the chain; every destination reader/writer uses this stream.
            unsafe {
                stream.device.library.copy_h2d_async(target, &self.storage.bytes()[range], stream.raw)
            }
        })?;
        self.state.commit(plan.aligned);
        Ok(())
    }

    fn mark_drained(&mut self) {
        self.state.mark_drained();
    }
}

/// Predictor weights and cache identity are private. Per-step scratch, including
/// compact K/V producers, reuses the target's Workspace sequential-scratch arena
/// on the admitted main stream, after retained outputs have been copied out.
pub(super) struct StageOwner<'a> {
    stream: Rc<Stream<'a>>,
    input: InputOwner<'a>,
    attention: super::swa::SwaLayer<'a>,
    head: super::head::TargetHeadOwner<'a>,
    metadata: Vec<Plane<'a>>,
    uploads: UploadRing<'a>,
    compact: Option<CompactKv<'a>>,
    kv_format: GqaPlaneKvLayout,
    stage: usize,
    rows: usize,
    cache_owner: std::cell::Cell<Option<usize>>,
}
impl<'a> StageOwner<'a> {
    fn inventory(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>, prefix: &str) -> Result<()> {
        self.input.inventory(inventory, &format!("{prefix}.input"))?;
        self.attention.inventory(inventory, &format!("{prefix}.layer"))?;
        self.head.inventory(inventory, &format!("{prefix}.head"))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn load(device: Device<'a>, programs: &'a Programs<'a>,
        checkpoint: &'a Checkpoint, stage: usize, rows: usize, sequences: usize,
        rope: Rc<super::rope::TargetTables<'a>>, available: u64, reservations: &[u64],
        arena: &Arena<'a>, stream: Rc<Stream<'a>>, kv_format: GqaPlaneKvLayout,
        contract: &cuteafd_loader::plan::families::step5::coordinator::CoordinatorContract,
        weight_arena: &DeviceWeightArena<'a>) -> Result<Self> {
        let capacities = native::mtp_rows(rows)?;
        let rows = capacities.layer;
        let input = InputPlan::prepare(programs, checkpoint, stage, rows, contract)?;
        let head = super::head::HeadPlan::for_mtp_stage(programs, checkpoint, stage,
            capacities.head, contract)?;
        let immutable = RankWeightLayout::mtp_stage_from_contract(checkpoint, contract, stage)?.resident_bytes;
        let total = reservations.iter().try_fold(immutable, |n, bytes| n.checked_add(*bytes))
            .context("Step-5 predictor owner admission overflow")?;
        ensure!(total <= available && stream.device.id == device.id,
            "Step-5 predictor owner and reservations exceed admission");
        let input = InputOwner::load(device, programs, checkpoint, input, stream.clone(), available, &[], arena, weight_arena)?;
        let attention = super::swa::SwaLayer::for_mtp_stage(device, programs, checkpoint,
            stage, rows, rope, available, &[], arena, kv_format, contract, weight_arena)?;
        let head = super::head::TargetHeadOwner::load_in(device, programs, checkpoint,
            head, available, &[], Some((arena, 0)), Some(weight_arena))?;
        let sizes = native::mtp_metadata_planes(rows)?;
        // Shared device scratch aliases between stages; pinned upload halves
        // stay private and allow a whole decode wave without mid-wave event syncs.
        let uploads = UploadRing::new(device, native::mtp_stage_upload_half_bytes(rows, sequences)?)?;
        let mut metadata = arena.planes(device, &sizes[..4],
            usize::try_from(native::mtp_metadata_offset(rows)?)?)?;
        // Tokens selected by earlier stages must survive reuse of shared scratch.
        metadata.extend(arena.planes(device, &sizes[4..],
            usize::try_from(native::mtp_scratch_core(rows, kv_format)?)? + stage * 256)?);
        let compact = if (match kv_format { GqaPlaneKvLayout::Fp8 => true, GqaPlaneKvLayout::Bf16 => false }) {
            // The stage planes are views of the rank's sequential scratch arena, so
            // the tag must describe that backing, not the predictor.
            Some(CompactKv::new(device, programs, rows, &[64],
                native::mtp_compact_planes(rows, kv_format)?,
                Some((arena, usize::try_from(native::mtp_compact_offset(rows)?)?)),
                Tag::workspace("step5/sequential-scratch"))?)
        } else { None };
        Ok(Self { stream, input, attention, head, metadata, uploads, compact, kv_format, stage, rows,
            cache_owner: std::cell::Cell::new(None) })
    }

    /// The H2D copy is the pinned source's last consumer. Double-buffered halves
    /// only synchronize when wrapping onto a half with an unretired H2D copy.
    fn upload(&mut self, target: CuteafdDeviceBuffer, bytes: &[u8]) -> Result<()> {
        self.uploads.upload(&self.stream, target, bytes)
    }

    /// Register once before any prefix capture or reset can observe this lane.
    pub(super) fn bind_cache(&self, cache: &super::cache::CacheRank<'a>) -> Result<()> {
        ensure!(self.cache_owner.get().is_none(), "Step-5 predictor lane already bound");
        self.cache_components(cache, 0)?;
        cache.register_lane(&self.stream)?;
        self.cache_owner.set(Some(cache.identity()));
        Ok(())
    }

    fn cache_components(&self, cache: &super::cache::CacheRank<'a>, sequence: u64)
        -> Result<[CuteafdDeviceBuffer; 4]> {
        ensure!(cache.stream.device.id == self.stream.device.id
            && std::ptr::eq(cache.stream.device.library, self.stream.device.library),
            "Step-5 predictor cache device mismatch");
        let state = &cache.layout().ranks[cache.rank()];
        let sliding = state.sliding.iter().find(|s| s.mtp && s.layer == 92 + self.stage)
            .context("Step-5 predictor cache layer missing")?;
        ensure!(cache.layout().kv_format == self.kv_format && sliding.query_heads == 64
            && sliding.key.bytes == cache.layout().mtp_ring.rows * self.kv_format.plane_record_bytes(4, 192) as u64
            && sliding.value.bytes == sliding.key.bytes,
            "Step-5 predictor cache KV geometry");
        let length = *state.mtp_lengths.get(self.stage).context("Step-5 predictor length missing")?;
        let history = *state.mtp_stage_hidden.get(self.stage).context("Step-5 predictor history missing")?;
        ensure!(length.bytes == 8 && history.bytes == cache.layout().mtp_hidden_rows * H as u64 * 4,
            "Step-5 predictor cache history geometry");
        [sliding.key, sliding.value, length, history].map(|span|
            cache.request_component(span, sequence)).into_iter().collect::<Result<Vec<_>>>()?
            .try_into().map_err(|_| anyhow::anyhow!("Step-5 predictor component inventory"))
    }

    /// Qualification path only: verify the restored frontier at this boundary.
    /// Serving must retain stage cursor evidence rather than download lengths.
    pub(super) fn forward<'e>(&'e mut self, cache: &'e super::cache::CacheRank<'a>,
        sequence: u64, base: u64, embedding: &'e Allocation<'a>,
        previous_hidden: &'e Allocation<'a>, rows: usize) -> Result<StageStep<'e, 'a>> {
        ensure!(rows <= self.rows && self.cache_owner.get() == Some(cache.identity()),
            "Step-5 predictor lane row capacity/cache binding");
        cache.validate_reset(sequence)?;
        let coordinates = Coordinates::new(self.stage, base, rows,
            cache.layout().context, cache.layout().mtp_ring)?;
        let components = self.cache_components(cache, sequence)?;
        cache.drain()?;
        let mut encoded = [0; 8];
        cache.stream.copy_d2h(&mut encoded, components[2])?;
        ensure!(u64::from_le_bytes(encoded) == base, "Step-5 predictor frontier differs from committed cache");
        for (buffer, bytes) in [(embedding.buffer, rows * H * 2),
            (previous_hidden.buffer, rows * H * 4)] {
            ensure!(!buffer.ptr.is_null() && buffer.bytes >= bytes && buffer.device_id == self.stream.device.id,
                "Step-5 predictor input allocation extent/device");
        }
        // Borrow all producers/consumers through the proposal's Drop drain.
        cache.busy[sequence as usize].set(true);
        let mut step = StageStep { owner: self, cache, sequence, coordinates,
            components, inputs: [embedding.buffer, previous_hidden.buffer], complete: false, enqueued: false };
        step.enqueue()?;
        Ok(step)
    }

    fn live_forward<'e>(&'e mut self, cache: &'e super::cache::CacheRank<'a>,
        sequence: u64, base: u64, rows: usize) -> Result<StageStep<'e, 'a>> {
        ensure!(rows <= self.rows && self.cache_owner.get() == Some(cache.identity()),
            "Step-5 live predictor capacity/cache binding");
        cache.validate_reset(sequence)?;
        ensure!(cache.predictor_frontier(sequence, self.stage)? == base,
            "Step-5 live predictor submission evidence differs from its frontier");
        let coordinates = Coordinates::new(self.stage, base, rows,
            cache.layout().context, cache.layout().mtp_ring)?;
        let components = self.cache_components(cache, sequence)?;
        let inputs = [self.input.planes[4].buffer, self.input.planes[5].buffer];
        cache.busy[sequence as usize].set(true);
        let mut step = StageStep { owner: self, cache, sequence, coordinates,
            components, inputs, complete: false, enqueued: false };
        step.enqueue()?;
        Ok(step)
    }

    /// Gather the preceding stage's own F32 residual (BF16 target for stage zero).
    /// The caller retains the cache and this lane through completion.
    fn gather_history(&self, cache: &super::cache::CacheRank<'a>, sequence: u64,
        base: u64, rows: usize) -> Result<()> {
        let state = &cache.layout().ranks[cache.rank()];
        let span = if self.stage == 0 { state.mtp_hidden.context("Step-5 target history absent")? }
            else { state.mtp_stage_hidden[self.stage - 1] };
        let source = cache.request_component(span, sequence)?;
        let element = if self.stage == 0 { 2 } else { 4 };
        let target = self.input.planes[5].buffer;
        let ring = cache.layout().mtp_history.context("Step-5 MTP hidden history ring")?;
        self.stream.device.run(|| {
            for run in ring.runs(base, rows as u64).context("Step-5 predictor source history extent")? {
                let input = slice(source, run.slot as usize * H * element, run.rows as usize * H * element)?;
                let output = slice(target, run.offset as usize * H * 4, run.rows as usize * H * 4)?;
                // SAFETY: all views belong to retained cache/lane allocations;
                // the lane drains before either producer can be reused.
                unsafe {
                    if element == 2 {
                        self.stream.device.library.cuda_zero_bytes_async(output, output.bytes, self.stream.raw)?;
                        self.stream.device.library.cuda_accumulate_bf16_to_f32_async(input,
                            output, run.rows as usize * H, self.stream.raw)?;
                    } else {
                        self.stream.device.library.copy_d2d_async(output, input, output.bytes, self.stream.raw)?;
                    }
                }
            }
            Ok(())
        })
    }

    fn propose(&mut self, cache: &super::cache::CacheRank<'a>, sequence: u64,
        base: u64, anchor: u32, earlier: &[CuteafdDeviceBuffer],
        embedding: &crate::shared::token_io::TokenEmbedding<'a>) -> Result<CuteafdDeviceBuffer> {
        let rows = earlier.len() + 1;
        ensure!(rows == self.stage + 1, "Step-5 triangular predictor proposal depth");
        let stream = self.stream.clone();
        let mut guard = stream.cancellation_guard("Step-5 chained predictor borrow");
        self.gather_history(cache, sequence, base, rows)?;
        let ids = self.metadata[2].buffer;
        self.upload(ids, &anchor.to_le_bytes())?;
        self.stream.device.run(|| {
            for (row, source) in earlier.iter().enumerate() {
                // SAFETY: previous stages precede these reads on the same stream;
                // their token planes survive until the runtime's final wait.
                unsafe { self.stream.device.library.copy_d2d_async(
                    slice(ids, (row + 1) * 4, 4)?, slice(*source, 0, 4)?, 4, self.stream.raw)?; }
            }
            // SAFETY: admitted ids and embedding output remain live through
            // the retained chain; every id is ordered on this stream.
            unsafe { embedding.embed_device_ids(ids, None, rows, 1, None,
                self.input.planes[4].buffer, self.stream.raw) }
        })?;
        let step = self.live_forward(cache, sequence, base, rows)?;
        let logits = step.logits()?;
        let selected = step.owner.metadata[4].buffer;
        stream.device.run(|| {
            // SAFETY: the final active head row and disjoint id/status words
            // are retained through the chain's wait. No host token hop.
            unsafe { stream.device.library.cuda_logits_greedy_f32_async(
                logits.ptr.wrapping_byte_add((rows - 1) * logits.stride * 4), 1,
                128896, logits.stride, selected.ptr, std::ptr::null_mut(),
                selected.ptr.wrapping_byte_add(4), stream.raw) }
        })?;
        step.retire();
        guard.complete = true;
        Ok(selected)
    }

    fn teacher(&mut self, cache: &super::cache::CacheRank<'a>, sequence: u64,
        base: u64, tokens: &[u32], embedding: &crate::shared::token_io::TokenEmbedding<'a>) -> Result<()> {
        let stream = self.stream.clone();
        let mut guard = stream.cancellation_guard("Step-5 teacher history borrow");
        self.gather_history(cache, sequence, base, tokens.len())?;
        embedding.check(tokens)?;
        let ids = self.metadata[2].buffer;
        let bytes = tokens.iter().flat_map(|token| token.to_le_bytes()).collect::<Vec<_>>();
        self.upload(ids, &bytes)?;
        self.stream.device.run(|| {
            // SAFETY: private pinned token ids and scratch output survive the
            // retained chain; the id upload precedes this identical gather.
            unsafe { embedding.embed_device_ids(ids, None, tokens.len(), 1, None,
                self.input.planes[4].buffer, self.stream.raw) }
        })?;
        self.live_forward(cache, sequence, base, tokens.len())?.publish_queued(tokens.len())?;
        guard.complete = true;
        Ok(())
    }
}
impl Drop for StageOwner<'_> {
    fn drop(&mut self) { self.stream.drain_or_abort("Step-5 predictor stage owner"); }
}

pub(super) fn slice(buffer: CuteafdDeviceBuffer, offset: usize, bytes: usize) -> Result<CuteafdDeviceBuffer> {
    ensure!(offset.checked_add(bytes).is_some_and(|n| n <= buffer.bytes),
        "Step-5 predictor slice extent");
    Ok(CuteafdDeviceBuffer { ptr: buffer.ptr.wrapping_byte_add(offset), bytes, ..buffer })
}

/// Appends to speculative slack; only accepted teacher rows publish a frontier.
/// The runtime retains queued work until its chain wait or cancellation drain.
pub(super) struct StageStep<'e, 'a> {
    owner: &'e mut StageOwner<'a>,
    cache: &'e super::cache::CacheRank<'a>,
    sequence: u64,
    coordinates: Coordinates,
    components: [CuteafdDeviceBuffer; 4],
    inputs: [CuteafdDeviceBuffer; 2],
    complete: bool,
    enqueued: bool,
}
impl<'e, 'a> StageStep<'e, 'a> {
    fn enqueue(&mut self) -> Result<()> {
        let stream = self.owner.stream.clone();
        let rows = self.coordinates.global.len();
        let mut guard = stream.cancellation_guard("Step-5 predictor stage proposal");
        for (plane, bytes) in [(0, self.coordinates.global.iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<_>>()),
            (1, self.coordinates.local.iter().flat_map(|n| n.to_le_bytes()).collect()),
            (2, vec![0; rows * 4]),
            (3, self.coordinates.table.iter().flat_map(|n| n.to_le_bytes()).collect())] {
            self.owner.upload(self.owner.metadata[plane].buffer, &bytes)?;
        }
        let stream = &*stream;
        let owner = &*self.owner;
        let hidden = owner.input.enqueue(self.inputs[0], self.inputs[1], rows)?;
        stream.device.run(|| {
            // SAFETY: disjoint admitted EH and SWA input planes survive the proposal.
            unsafe { stream.device.library.copy_d2d_async(owner.attention.input(), hidden, rows * H * 4, stream.raw) }
        })?;
        owner.attention.project_on(rows, owner.metadata[0].buffer, stream)?;
        let projected = owner.attention.predictor_projection()?;
        let projected = if let Some(compact) = &owner.compact {
            compact.enqueue(stream, projected, rows, 64)?
        } else { projected };
        let row_bytes = owner.kv_format.plane_record_bytes(4, 192);
        for run in self.cache.layout().mtp_ring.proposal(self.coordinates.base, rows as u64)
            .context("Step-5 predictor proposal ring")? {
            for (target, source) in self.components[..2].iter().copied().zip(projected) {
                let source = slice(source, run.offset as usize * row_bytes, run.rows as usize * row_bytes)?;
                let target = slice(target, run.slot as usize * row_bytes, source.bytes)?;
                stream.device.run(|| {
                    // SAFETY: append-only proposal slots do not overlap committed
                    // visible KV rows; all source and destination owners are retained.
                    unsafe { stream.device.library.copy_d2d_async(target, source, source.bytes, stream.raw) }
                })?;
            }
        }
        owner.attention.predictor_finish_on(super::transaction::AttentionRead {
            inputs: super::transaction::StepInputs { stream, positions: owner.metadata[1].buffer,
                requests: owner.metadata[2].buffer, rows, base: self.coordinates.base as usize,
                extent: (self.coordinates.end + owner.stage as u64 + 1) as usize, heads: 64, kv_format: owner.kv_format },
            start: 0, key: self.components[0], value: self.components[1], summaries: None,
            table: owner.metadata[3].buffer, table_width: self.coordinates.table.len(), table_batch: 1,
            pages: self.cache.layout().mtp_ring.rows as usize / 64,
        })?;
        let history_ring = self.cache.layout().mtp_history.context("Step-5 MTP hidden history ring")?;
        for run in history_ring.proposal(self.coordinates.base, rows as u64)
            .context("Step-5 predictor own history ring")? {
            let source = slice(owner.attention.output(), run.offset as usize * H * 4, run.rows as usize * H * 4)?;
            let target = slice(self.components[3], run.slot as usize * H * 4, source.bytes)?;
            stream.device.run(|| {
                // SAFETY: append-safe F32 own-stage history and output are
                // disjoint and retained until this proposal's stream drains.
                unsafe { stream.device.library.copy_d2d_async(target, source, source.bytes, stream.raw) }
            })?;
        }
        self.enqueued = true;
        guard.complete = true;
        Ok(())
    }

    pub(super) fn hidden(&self) -> CuteafdDeviceBuffer { self.owner.attention.output() }

    pub(super) fn logits(&self) -> Result<crate::shared::token_io::DeviceLogits> {
        ensure!(self.enqueued && !self.complete, "Step-5 predictor proposal unavailable");
        self.owner.head.device_logits_on(self.hidden(), self.coordinates.global.len(), &self.owner.stream)
    }

    #[cfg(test)]
    pub(super) fn publish(self, accepted: usize) -> Result<()> {
        let stream = self.owner.stream.clone();
        self.publish_queued(accepted)?;
        stream.drain()
    }

    fn publish_queued(self, accepted: usize) -> Result<()> {
        ensure!(self.enqueued && accepted <= self.coordinates.global.len(),
            "Step-5 predictor accepted row extent");
        if accepted > 0 {
            let length = self.coordinates.base + accepted as u64;
            self.owner.upload(self.components[2], &length.to_le_bytes())
                .inspect_err(|_| self.cache.poisoned.set(true))?;
            self.cache.record_predictor_frontier(self.sequence, self.owner.stage, length)?;
        }
        self.retire();
        Ok(())
    }

    /// Success transfers queued work to the retained runtime. An aborted step
    /// still drains before releasing its borrowed inputs or cache busy flag.
    fn retire(mut self) {
        self.complete = true;
    }
}
impl Drop for StageStep<'_, '_> {
    fn drop(&mut self) {
        if !self.complete {
            self.owner.stream.drain_or_abort("Step-5 predictor proposal retirement");
        }
        self.cache.busy[self.sequence as usize].set(false);
    }
}

#[derive(Default)]
pub(super) struct DraftState {
    anchor: Option<u32>,
    open: bool,
}
impl crate::shared::qwen::scheduler::DraftState for DraftState {
    fn pending_rows(&self) -> usize { usize::from(self.open || self.anchor.is_some()) }
    fn restored(&mut self, frontier: usize) { self.open = frontier > 0; }
    fn close(&mut self, token: u32) {
        if self.open { self.anchor = Some(token); self.open = false; }
    }
}

fn teacher_tokens(stage: usize, base: usize, start: usize, end: usize,
    capacity: usize, known: &[(usize, u32)]) -> Result<Vec<u32>> {
    ensure!(stage < 3 && start <= end && base == start.saturating_sub(stage + 1),
        "Step-5 teacher requires the exact preceding canonical frontier");
    let frontier = end.saturating_sub(stage + 1);
    ensure!(frontier - base <= capacity, "Step-5 teacher rows exceed admitted workspace");
    (base + stage + 1..end).map(|position| known.iter().find(|&&(p, _)| p == position)
        .map(|&(_, token)| token).context("Step-5 teacher token missing from retained suffix"))
        .collect()
}

#[derive(Clone, Copy)]
pub(super) struct DraftRequest<'s> {
    pub(super) sequence: u64,
    pub(super) frontier: usize,
    pub(super) state: &'s DraftState,
    pub(super) depth: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PlannedDraft {
    request_index: usize,
    sequence: u64,
    frontier: usize,
    anchor: u32,
    depth: usize,
    landing_offset: usize,
}

fn plan_draft_wave(
    requests: &[DraftRequest<'_>],
    max_depth: usize,
    landing_bytes: usize,
) -> Result<Vec<PlannedDraft>> {
    let mut planned = Vec::with_capacity(requests.len());
    let mut offset = 0usize;
    for (request_index, request) in requests.iter().enumerate() {
        let Some(anchor) = request.state.anchor else {
            ensure!(request.depth == 0, "Step-5 draft anchor is open");
            continue;
        };
        ensure!(request.depth <= max_depth, "Step-5 draft depth exceeds admission");
        let depth = request.depth.min(request.frontier);
        if depth == 0 {
            continue;
        }
        let bytes = depth.checked_mul(8).context("Step-5 draft landing extent overflow")?;
        let next_offset = offset.checked_add(bytes).context("Step-5 draft landing offset overflow")?;
        ensure!(
            next_offset <= landing_bytes,
            "Step-5 draft wave exceeds admitted pinned landing capacity"
        );
        planned.push(PlannedDraft {
            request_index,
            sequence: request.sequence,
            frontier: request.frontier,
            anchor,
            depth,
            landing_offset: offset,
        });
        offset = next_offset;
    }
    Ok(planned)
}

fn decode_draft_wave(
    request_count: usize,
    planned: &[PlannedDraft],
    landing: &[u8],
) -> Result<Vec<Vec<u32>>> {
    let mut results = vec![Vec::new(); request_count];
    for entry in planned {
        let slice = landing
            .get(entry.landing_offset..entry.landing_offset + entry.depth * 8)
            .context("Step-5 draft landing slice out of bounds")?;
        let mut tokens = Vec::with_capacity(entry.depth);
        for bytes in slice.chunks_exact(8) {
            ensure!(
                u32::from_le_bytes(bytes[4..].try_into()?) == 0,
                "Step-5 predictor logits contain a non-finite value"
            );
            tokens.push(u32::from_le_bytes(bytes[..4].try_into()?));
        }
        results[entry.request_index] = tokens;
    }
    Ok(results)
}

/// The shared scheduler owns acceptance. This runtime only catches up canonical
/// teacher rows and leaves the triangular draft tail uncommitted.
pub(super) struct Runtime<'a> {
    stages: std::cell::RefCell<Vec<StageOwner<'a>>>,
    tokens: std::cell::RefCell<Vec<Vec<(usize, u32)>>>,
    selected: std::cell::RefCell<crate::shared::memory::HostAllocation<'a>>,
    rank: usize,
}
impl<'a> Runtime<'a> {
    /// Every predictor stage's retained weights; all are views of one MTP arena.
    pub(super) fn inventory(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>) -> Result<()> {
        for (stage, owner) in self.stages.borrow().iter().enumerate() {
            owner.inventory(inventory, &format!("gpu.{}.mtp.{stage}", self.rank))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn load(contract: &cuteafd_loader::plan::families::step5::coordinator::CoordinatorContract,
        rope: Rc<super::rope::TargetTables<'a>>, arena: &Arena<'a>, stream: Rc<Stream<'a>>,
        programs: &'a Programs<'a>, checkpoint: &'a Checkpoint,
        cache: &super::cache::CacheRank<'a>, depth: usize, rows: usize,
        available: u64, reservations: &[u64]) -> Result<Self> {
        ensure!((1..=3).contains(&depth) && rows > depth,
            "Step-5 predictor runtime depth/row capacity");
        let sequences = usize::try_from(cache.sequences())?;
        // One independently retired predictor arena, plus its single backing tail.
        let packed = RankWeightLayout::mtp_from_contract(checkpoint, contract, depth)?
            .mtp_arena(cache.stream.device.id)?;
        let immutable = RankWeightLayout::mtp_weight_charge(checkpoint, contract, depth)?;
        let bytes = packed.bytes() as u64;
        let tail = cuteafd_loader::placement::planner::allocation_granularity_forecast(&[bytes])?;
        ensure!(immutable == bytes.checked_add(tail).context("Step-5 predictor backing overflow")?,
            "Step-5 predictor arena differs from its admitted charge");
        let total = reservations.iter().try_fold(immutable, |n, bytes| n.checked_add(*bytes))
            .context("Step-5 predictor runtime reservation overflow")?;
        ensure!(total <= available && cache.layout().ranks[cache.rank()].mtp_lengths.len() == depth,
            "Step-5 predictor runtime exceeds admitted owners/cache");
        let weight_arena = DeviceWeightArena::new(cache.stream.device, packed, ArenaTag::drafter_weights("step5/mtp"))?;
        let mut stages = Vec::with_capacity(depth);
        for stage in 0..depth {
            let owner = StageOwner::load(cache.stream.device, programs, checkpoint, stage,
                rows, sequences, rope.clone(), available, &[], arena, stream.clone(), cache.layout().kv_format, contract, &weight_arena)?;
            owner.bind_cache(cache)?;
            stages.push(owner);
        }
        let selected = crate::shared::memory::HostAllocation::new(
            cache.stream.device.library,
            native::mtp_selected_bytes(depth, sequences)?,
            Tag::staging("step5/mtp-selected"),
        )?;
        Ok(Self { stages: std::cell::RefCell::new(stages),
            tokens: std::cell::RefCell::new(vec![Vec::new(); sequences]),
            selected: std::cell::RefCell::new(selected), rank: cache.rank() })
    }

    pub(super) fn rank(&self) -> usize { self.rank }

    pub(super) fn bind(&self, sequence: u64, tokens: &[u32], resume: usize) {
        let mut retained = self.tokens.borrow_mut();
        retained[sequence as usize] = tokens[..resume].iter().copied().enumerate()
            .skip(resume.saturating_sub(4)).collect();
    }

    fn catch_up(&self, cache: &super::cache::CacheRank<'a>, sequence: u64,
        start: usize, tokens: &[u32], embedding: &crate::shared::token_io::TokenEmbedding<'a>) -> Result<()> {
        let mut stages = self.stages.borrow_mut();
        let capacity = stages.iter().map(|owner| owner.rows).min()
            .context("Step-5 teacher has no predictor stages")?;
        let stream = stages[0].stream.clone();
        ensure!(stages.iter().all(|owner| Rc::ptr_eq(&owner.stream, &stream)),
            "Step-5 predictor stages must share their retained stream");
        let mut guard = stream.cancellation_guard("Step-5 teacher chain");
        cache.fence()?;
        // A target span may contain several units. Each upload fences only
        // its pinned source's last copy, not the whole predictor unit.
        for (index, chunk) in tokens.chunks(capacity).enumerate() {
            let start = start.checked_add(index * capacity).context("Step-5 teacher chunk extent")?;
            let end = start.checked_add(chunk.len()).context("Step-5 teacher token extent")?;
            let mut retained = self.tokens.borrow_mut();
            let known = &mut retained[sequence as usize];
            known.retain(|&(position, _)| position < start);
            known.extend(chunk.iter().copied().enumerate().map(|(i, token)| (start + i, token)));
            for (stage, owner) in stages.iter_mut().enumerate() {
                let base = cache.predictor_frontier(sequence, stage)? as usize;
                let selected = teacher_tokens(stage, base, start, end, owner.rows, known)?;
                if !selected.is_empty() { owner.teacher(cache, sequence, base as u64, &selected, embedding)?; }
            }
            known.retain(|&(position, _)| position >= end.saturating_sub(4));
        }
        guard.complete = true;
        Ok(())
    }

    pub(super) fn prefill(&self, cache: &super::cache::CacheRank<'a>, placement: &super::prefix::Placement,
        start: usize, tokens: &[u32], state: &mut DraftState,
        embedding: &crate::shared::token_io::TokenEmbedding<'a>) -> Result<()> {
        self.catch_up(cache, placement.sequence, start, tokens, embedding)?;
        state.anchor = None;
        state.open = true;
        Ok(())
    }

    pub(super) fn accept(&self, cache: &super::cache::CacheRank<'a>, sequence: u64,
        start: usize, tokens: &[u32], after: u32, state: &mut DraftState,
        embedding: &crate::shared::token_io::TokenEmbedding<'a>) -> Result<()> {
        self.catch_up(cache, sequence, start, tokens, embedding)?;
        state.anchor = Some(after);
        state.open = false;
        Ok(())
    }

    pub(super) fn draft_wave(
        &self,
        cache: &super::cache::CacheRank<'a>,
        requests: &[DraftRequest<'_>],
        embedding: &crate::shared::token_io::TokenEmbedding<'a>,
    ) -> Result<Vec<Vec<u32>>> {
        let mut stages = self.stages.borrow_mut();
        let mut landing = self.selected.borrow_mut();
        let planned = plan_draft_wave(requests, stages.len(), landing.buffer.bytes)?;
        if planned.is_empty() {
            return Ok(vec![Vec::new(); requests.len()]);
        }
        let stream = stages[0].stream.clone();
        ensure!(
            stages.iter().all(|owner| Rc::ptr_eq(&owner.stream, &stream)),
            "Step-5 predictor stages must share their retained stream"
        );
        // Validate every sequence's cache/frontier state before queueing GPU work.
        for entry in &planned {
            cache.validate_reset(entry.sequence)?;
            for stage in 0..entry.depth {
                let base = entry
                    .frontier
                    .checked_sub(stage + 1)
                    .context("Step-5 draft prefix too short")?;
                ensure!(
                    cache.predictor_frontier(entry.sequence, stage)? == base as u64,
                    "Step-5 live predictor submission evidence differs from its frontier"
                );
            }
        }
        // Declare the cancellation guard after `stages` and `landing` so any
        // error drains the stream before releasing pinned landing or stage borrows.
        let mut guard = stream.cancellation_guard("Step-5 draft wave");
        cache.fence()?;
        let mut selected = Vec::with_capacity(stages.len());
        for entry in &planned {
            selected.clear();
            for (stage, owner) in stages.iter_mut().take(entry.depth).enumerate() {
                let base = entry
                    .frontier
                    .checked_sub(stage + 1)
                    .context("Step-5 draft prefix too short")?;
                selected.push(owner.propose(
                    cache,
                    entry.sequence,
                    base as u64,
                    entry.anchor,
                    &selected,
                    embedding,
                )?);
            }
            let dst = &mut landing.bytes_mut()[entry.landing_offset..entry.landing_offset + entry.depth * 8];
            for (bytes, &buffer) in dst.chunks_exact_mut(8).zip(&selected) {
                stream.device.run(|| {
                    // SAFETY: runtime-owned pinned landing slots are disjoint across
                    // sequences/stages, and stage token planes stay valid until the
                    // next sequence runs on this stream; the wave drains (or
                    // cancellation-drains on error) before host reads or reuse.
                    unsafe {
                        stream.device.library.copy_d2h_async(bytes, slice(buffer, 0, 8)?, stream.raw)
                    }
                })?;
            }
        }
        stream.drain()?;
        for owner in stages.iter_mut() {
            owner.uploads.mark_drained();
        }
        guard.complete = true;
        decode_draft_wave(requests.len(), &planned, landing.bytes())
    }

    #[cfg(test)]
    pub(super) fn draft(&self, cache: &super::cache::CacheRank<'a>, sequence: u64,
        frontier: usize, state: &DraftState, depth: usize,
        embedding: &crate::shared::token_io::TokenEmbedding<'a>) -> Result<Vec<u32>> {
        let mut results = self.draft_wave(
            cache,
            &[DraftRequest { sequence, frontier, state, depth }],
            embedding,
        )?;
        Ok(results.pop().unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_target_only_probe_does_not_enter_teacher_catchup() -> Result<()> {
        for start in [1usize, 2, 3, 63, 64, 65, 255, 256, 257, 511, 512, 513, 1492] {
            let mut hit = [0usize; 3];
            let mut cold = [0usize; 3];
            let mut probe = [0usize; 3];
            for stage in 0..3 { hit[stage] = start.saturating_sub(stage + 1); cold[stage] = hit[stage]; }
            for position in start..start + 3 {
                let rows = [11];
                let known: Vec<_> = (position.saturating_sub(4)..position + 1).map(|p| (p, 11)).collect();
                for (index, frontiers) in [&mut hit, &mut probe, &mut cold].into_iter().enumerate() {
                    let mut placement = ();
                    let mut state = DraftState::default();
                    let v = crate::shared::qwen::scheduler::Verified { placement: &mut placement, seq: &mut state,
                        start: position, history: (), rows: &rows, first_row: index, kept: Some((1, 17)),
                        finished: false, neural: index != 1 };
                    if let Some((kept, _)) = v.neural_kept() {
                        for (stage, base) in frontiers.iter_mut().enumerate() {
                            let selected = teacher_tokens(stage, *base, position, position + kept, 256, &known)?;
                            *base += selected.len();
                        }
                    }
                }
                assert_eq!(hit, cold);
                assert_eq!(probe, [0; 3]);
            }
            let mut restored = DraftState::default();
            use crate::shared::qwen::scheduler::DraftState as _;
            restored.restored(start);
            restored.close(17);
            assert_eq!(restored.anchor, Some(17));
        }
        Ok(())
    }

    #[test]
    fn teacher_suffix_is_canonical_across_small_prefixes_and_full_chunks() -> Result<()> {
        for stage in 0..3 {
            for start in [0usize, 1, 2, 3, 63, 64, 511, 575, 576] {
                for rows in [0, 1, 3, 64, 256] {
                    let end = start + rows;
                    let known = (start.saturating_sub(4)..end).map(|p| (p, p as u32)).collect::<Vec<_>>();
                    let base = start.saturating_sub(stage + 1);
                    let selected = teacher_tokens(stage, base, start, end, 256, &known)?;
                    assert_eq!(selected.len(), end.saturating_sub(stage + 1) - base);
                    assert_eq!(selected, (base + stage + 1..end).map(|p| p as u32).collect::<Vec<_>>());
                    if base > 0 { assert!(teacher_tokens(stage, base - 1, start, end, 256, &known).is_err()); }
                }
            }
        }
        assert!(teacher_tokens(0, 7, 8, 10, 1, &[(8, 1), (9, 2)]).is_err());
        assert!(teacher_tokens(1, 6, 8, 10, 4, &[(9, 2)]).is_err());
        Ok(())
    }

    #[test]
    fn adaptive_span_teacher_chunks_preserve_exact_canonical_tokens() -> Result<()> {
        for (unit, waves) in [(4096, 2), (2752, 3), (2048, 4)] {
            for start in [0usize, 1, 3, 511, 8256] {
                for stage in 0..3 {
                    let end = start + unit * waves;
                    let known = (start..end).map(|p| (p, p as u32)).collect::<Vec<_>>();
                    let mut base = start.saturating_sub(stage + 1);
                    let mut tokens = Vec::new();
                    for offset in (0..unit * waves).step_by(unit) {
                        let first = start + offset;
                        let selected = teacher_tokens(stage, base, first, first + unit, unit, &known)?;
                        base += selected.len();
                        tokens.extend(selected);
                    }
                    assert_eq!(base, end.saturating_sub(stage + 1));
                    assert_eq!(tokens, (start.max(stage + 1)..end).map(|p| p as u32).collect::<Vec<_>>());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn draft_anchor_opens_only_at_prompt_end_or_accepted_target() {
        use crate::shared::qwen::scheduler::DraftState as _;
        let mut state = DraftState::default();
        assert_eq!(state.pending_rows(), 0);
        state.close(13);
        assert_eq!(state.anchor, None);
        state.open = true;
        assert_eq!(state.pending_rows(), 1);
        state.close(17);
        assert_eq!(state.anchor, Some(17));
        assert!(!state.open);
        state.close(19);
        assert_eq!(state.anchor, Some(17));
    }

    #[test]
    #[ignore = "requires sealed SM120 exports, real Step-5 weights and pinned MTP fixtures"]
    fn retained_predictor_chain_matches_per_stage_drains_byte_exact() -> Result<()> {
        use super::super::{cache::CacheRank, rope::TargetTables};
        use crate::shared::token_io::{EmbedPlacement, EmbedSource, TokenEmbedding};
        use cuteafd_loader::plan::families::step5::coordinator::CoordinatorContract;
        // SAFETY: this explicit GPU test selects the sealed slot's native ABI.
        let library = unsafe { cuteafd_ffi::NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let device = crate::shared::memory::device::cache_test_device(&library)?;
        let programs = library.programs()?.with_manifest(std::path::Path::new(&std::env::var("CUTEAFD_PROGRAM_MANIFEST")?))?;
        let checkpoint = Checkpoint::open(std::path::Path::new(&std::env::var("CUTEAFD_SNAPSHOT")?))?;
        let cfg = Config::parse(&checkpoint)?;
        let kv_format: GqaPlaneKvLayout = std::env::var("CUTEAFD_STEP5_KV_CACHE")
            .unwrap_or_else(|_| "bf16".into()).parse()?;
        let layout = cuteafd_loader::serving_capacity::step5::Step5CacheLayout::new(&cfg, 1, 1024, 3, 64, 64, kv_format)?;
        let mut cache = CacheRank::new(device, layout.clone(), 0, 1, 2, 1, usize::MAX)?;
        let contract = CoordinatorContract::from_checkpoint(&checkpoint)?;
        let rope = Rc::new(TargetTables::load(device, &programs, &contract, "step5_", u64::MAX, &[])?);
        let arena = Arena::new(device, usize::try_from(native::mtp_forecast_workspace(64, 3, kv_format)?)?, crate::shared::memory::TEST)?;
        let stream = Rc::new(Stream::new(device)?);
        let (runtime, records) = crate::shared::experts::rtx::dense::recording(||
            Runtime::load(&contract, rope.clone(), &arena, stream.clone(), &programs, &checkpoint,
                &cache, 3, 64, u64::MAX, &[]))?;
        assert!(!records.operands.is_empty() || !records.steps.is_empty(), "predictor weights must join the target group");
        crate::shared::experts::rtx::dense::fill_records_by_mount(&library, &records, |_| stream.raw)?;
        let source = checkpoint.tensors.iter().find(|t| t.meta.name == "model.embed_tokens.weight")
            .context("Step-5 embedding fixture source")?;
        let source = EmbedSource::new(&checkpoint.snapshot, &source.shard, &source.meta, H)?;
        let (embedding, ()) = device.run(|| TokenEmbedding::load(&library, source, EmbedPlacement::Gpu, || Ok(())))?;
        let hidden = std::fs::read(std::path::Path::new(&std::env::var("CUTEAFD_STEP5_MTP_FIXTURE_DIR")?)
            .join("target_hidden.bin"))?;
        // Three teacher chunks exercise pinned source reuse without a unit drain.
        let tokens: Vec<u32> = (11..142).collect();
        let frontier = tokens.len();
        ensure!(hidden.len() >= frontier * H * 2, "Step-5 chain fixture history too short");
        let mut reference = None;
        for queued in [false, true] {
            cache.reset_sequence(0)?;
            device.run(|| library.copy_h2d(cache.length(0, false)?, &(frontier as u64).to_le_bytes()))?;
            let history = cache.request_component(layout.ranks[0].mtp_hidden.context("target hidden history")?, 0)?;
            device.run(|| library.copy_h2d(slice(history, 0, frontier * H * 2)?, &hidden[..frontier * H * 2]))?;
            if queued {
                runtime.catch_up(&cache, 0, 0, &tokens, &embedding)?;
            } else {
                let known: Vec<_> = tokens.iter().copied().enumerate().collect();
                for (index, chunk) in tokens.chunks(64).enumerate() {
                    let start = index * 64;
                    for (stage, owner) in runtime.stages.borrow_mut().iter_mut().enumerate() {
                        let base = cache.predictor_frontier(0, stage)? as usize;
                        let selected = teacher_tokens(stage, base, start, start + chunk.len(), owner.rows, &known)?;
                        if !selected.is_empty() {
                            cache.drain()?;
                            owner.teacher(&cache, 0, base as u64, &selected, &embedding)?;
                            stream.drain()?;
                        }
                    }
                }
            }
            let draft = if queued {
                runtime.draft(&cache, 0, frontier, &DraftState { anchor: Some(19), open: false }, 3, &embedding)?
            } else {
                let mut selected = Vec::new();
                let mut tokens = Vec::new();
                for (stage, owner) in runtime.stages.borrow_mut().iter_mut().enumerate() {
                    cache.drain()?;
                    let buffer = owner.propose(&cache, 0, (frontier - stage - 1) as u64, 19, &selected, &embedding)?;
                    stream.drain()?;
                    let mut bytes = [0; 8];
                    device.run(|| library.copy_d2h_quiescent(&mut bytes, slice(buffer, 0, 8)?))?;
                    ensure!(bytes[4..] == [0; 4], "non-finite drained predictor logits");
                    tokens.push(u32::from_le_bytes(bytes[..4].try_into()?));
                    selected.push(buffer);
                }
                tokens
            };
            cache.capture(0, usize::from(queued) as u64, frontier as u64)?;
            cache.drain()?;
            let mut bytes = vec![0; layout.ranks[0].mark_bytes as usize];
            device.run(|| library.copy_d2h_quiescent(&mut bytes, cache.mark_view(u32::from(queued))?))?;
            if let Some((expected_tokens, expected_bytes)) = &reference {
                ensure!(draft == *expected_tokens && bytes == *expected_bytes,
                    "queued predictor chain changed tokens or canonical cache bytes");
            } else { reference = Some((draft, bytes)); }
        }
        eprintln!("Step-5 retained predictor chain: queued/drained tokens and cache byte-exact ({kv_format})");
        Ok(())
    }

    #[test]
    #[ignore = "requires sealed SM120 exports, real Step-5 weights and pinned MTP fixtures"]
    fn native_predictors_match_reference_replay_and_fresh_prefix() -> Result<()> {
        use sha2::{Digest, Sha256};
        use super::super::{cache::CacheRank, rope::TargetTables};
        use cuteafd_loader::plan::families::step5::coordinator::CoordinatorContract;
        let root = std::path::PathBuf::from(std::env::var("CUTEAFD_STEP5_MTP_FIXTURE_DIR")?);
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(root.join("manifest.json"))?)?;
        ensure!(manifest["schema"] == 1 && manifest["seed"] == 274
            && manifest["row_capacity"] == 64
            && manifest["source"]["vllm_commit"] == "dde9aca41cd3ccceb1ffa902933b6678a09c83ce"
            && manifest["source"]["head_dtype"] == "float32", "MTP fixture provenance");
        // SAFETY: this explicit GPU qualification selects a sealed matching native ABI.
        let library = unsafe { cuteafd_ffi::NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let device = crate::shared::memory::device::cache_test_device(&library)?;
        let programs = library.programs()?.with_manifest(std::path::Path::new(&std::env::var("CUTEAFD_PROGRAM_MANIFEST")?))?;
        let checkpoint = Checkpoint::open(std::path::Path::new(&std::env::var("CUTEAFD_SNAPSHOT")?))?;
        ensure!(checkpoint.snapshot.file_name().and_then(|s| s.to_str()) == manifest["snapshot"].as_str(),
            "MTP fixture checkpoint identity");
        let cfg = Config::parse(&checkpoint)?;
        let kv_format: GqaPlaneKvLayout = std::env::var("CUTEAFD_STEP5_KV_CACHE")
            .unwrap_or_else(|_| "bf16".into()).parse()?;
        let layout = cuteafd_loader::serving_capacity::step5::Step5CacheLayout::new(&cfg, 1, 1024, 3, 64, 64, kv_format)?;
        let mut cache = CacheRank::new(device, layout.clone(), 0, 1, 2, 1, usize::MAX)?;
        let contract = CoordinatorContract::from_checkpoint(&checkpoint)?;
        let rope = Rc::new(TargetTables::load(device, &programs, &contract, "step5_", u64::MAX, &[])?);
        let cases = manifest["cases"].as_array().context("MTP cases")?;
        ensure!(cases.len() == 3, "MTP must qualify all three stages");
        let target_end = cases[0]["rows"].as_u64().context("MTP rows")? + 1;
        let target_hidden = std::fs::read(root.join("target_hidden.bin"))?;
        ensure!(manifest["target_rows"] == target_end && target_hidden.len() == target_end as usize * H * 2
            && manifest["target_hidden_sha256"].as_str()
                == Some(format!("{:x}", Sha256::digest(&target_hidden)).as_str()), "MTP target history fixture");
        let read = |buffer: CuteafdDeviceBuffer, bytes: usize| -> Result<Vec<u8>> {
            let mut data = vec![0; bytes];
            device.run(|| library.copy_d2h_quiescent(&mut data, slice(buffer, 0, bytes)?))?;
            Ok(data)
        };
        let same_input = match std::env::var("CUTEAFD_STEP5_MTP_INPUT_MODE").as_deref() {
            Ok("reference") => true,
            Ok("chained") | Err(_) => false,
            _ => anyhow::bail!("MTP input mode must be reference or chained"),
        };
        let dump = std::env::var_os("CUTEAFD_STEP5_MTP_TRACE_DIR").map(std::path::PathBuf::from);
        let mut agreement = true;
        eprintln!("MTP kv_cache={kv_format} mode={}", if same_input { "reference" } else { "chained" });
        // Compact storage changes numerics: external-reference model fidelity
        // and lossless verification gate FP8; this fixture gates exact replay.
        for pass in 0..2 {
            cache.reset_sequence(0)?;
            device.run(|| library.copy_h2d(cache.length(0, false)?, &target_end.to_le_bytes()))?;
            let history = cache.request_component(layout.ranks[0].mtp_hidden.context("MTP target history")?, 0)?;
            for position in 0..target_end as usize {
                let row = slice(history, position % layout.mtp_hidden_rows as usize * H * 2, H * 2)?;
                device.run(|| library.copy_h2d(row, &target_hidden[position*H*2..(position+1)*H*2]))?;
            }
            let mut preceding_native: Option<Vec<u8>> = None;
            for (stage, case) in cases.iter().enumerate() {
                let rows = case["rows"].as_u64().context("MTP fixture rows")? as usize;
                ensure!(case["stage"] == stage && case["origin"] == stage + 1 && rows >= 600,
                    "MTP stage fixture geometry");
                let load = |name: &str, bytes: usize| -> Result<Vec<u8>> {
                    let data = std::fs::read(root.join(format!("stage{stage}/{name}")))?;
                    ensure!(data.len() == bytes && case["sha256"][name].as_str()
                        == Some(format!("{:x}", Sha256::digest(&data)).as_str()), "MTP fixture extent/hash: {name}");
                    Ok(data)
                };
                let inputs = load("embedding.bin", rows * H * 2)?;
                let reference_previous = load("previous.bin", rows * H * 4)?;
                let previous = if let Some(previous) = preceding_native.as_ref().filter(|_| !same_input) {
                    ensure!(previous.len() == (rows + 1) * H * 4, "MTP preceding native history extent");
                    &previous[..rows * H * 4]
                } else { &reference_previous };
                let expected = load("hidden.bin", rows * H * 4)?;
                let probes = case["probes"].as_array().context("MTP probes")?.iter()
                    .map(|p| p.as_u64().context("MTP probe").map(|p| p as usize)).collect::<Result<Vec<_>>>()?;
                let expected_logits = load("logits.bin", probes.len() * 128896 * 4)?;
                let embedding = Allocation::new(device, 64 * H * 2, crate::shared::memory::TEST)?;
                let hidden = Allocation::new(device, 64 * H * 4, crate::shared::memory::TEST)?;
                let arena = Arena::new(device, usize::try_from(native::mtp_forecast_workspace(64, 3, kv_format)?)?, crate::shared::memory::TEST)?;
                let weight_arena = DeviceWeightArena::new(device,
                    RankWeightLayout::mtp_stage_from_contract(&checkpoint, &contract, stage)?
                        .arena_layout(format!("step5/mtp/gpu{}", device.id), |_| true)?, crate::shared::memory::TEST_ARENA)?;
                let mut owner = StageOwner::load(device, &programs, &checkpoint, stage, 64,
                    usize::try_from(cache.sequences())?, rope.clone(), u64::MAX, &[], &arena,
                    Rc::new(Stream::new(device)?), kv_format, &contract, &weight_arena)?;
                owner.bind_cache(&cache)?;
                let mut boundaries: Vec<(&str, usize, Vec<u8>)> = [
                    ("enorm", H), ("hnorm", H), ("concat", 2 * H), ("eh", H),
                    ("input_norm", H), ("qraw", 64*192), ("kraw", 4*192),
                    ("value", 4*192), ("query", 64*192), ("key", 4*192),
                    ("attention", 64*192), ("gated", 64*192), ("attention_delta", H)]
                    .into_iter().map(|(name, width)| (name, width, Vec::new())).collect();
                let mut base = 0;
                let mut actual = Vec::with_capacity(expected.len());
                let mut logits = vec![Vec::new(); probes.len()];
                while base < rows {
                    let boundary = [64, 512, 576, 600, rows].into_iter()
                        .filter(|&end| end > base).min().context("MTP next boundary")?;
                    let count = (boundary - base).min(64);
                    let accepted = if base == 0 { 32 } else { count };
                    if base == 576 && pass == 0 {
                        cache.capture(0, 1, target_end)?;
                        cache.reset_sequence(0)?;
                        cache.restore(0, 1, target_end)?;
                    }
                    device.run(|| library.copy_h2d(embedding.buffer, &inputs[base*H*2..(base+count)*H*2]))?;
                    device.run(|| library.copy_h2d(hidden.buffer, &previous[base*H*4..(base+count)*H*4]))?;
                    let first = owner.forward(&cache, 0, base as u64, &embedding, &hidden, count)?;
                    first.owner.stream.drain()?;
                    let replay = read(first.hidden(), count * H * 4)?;
                    drop(first); // Aborted wave must not advance any committed frontier.
                    let step = owner.forward(&cache, 0, base as u64, &embedding, &hidden, count)?;
                    step.owner.stream.drain()?;
                    let values = read(step.hidden(), count * H * 4)?;
                    ensure!(values == replay, "MTP same-shape abort/replay differs, stage {stage} base {base}");
                    actual.extend_from_slice(&values[..accepted * H * 4]);
                    if pass == 0 && dump.is_some() {
                        let input = &step.owner.input.planes;
                        let planes = [("enorm", input[1].buffer, H), ("hnorm", input[2].buffer, H),
                            ("concat", input[3].buffer, 2*H), ("eh", input[4].buffer, H)]
                            .into_iter().chain(step.owner.attention.predictor_trace());
                        for (name, buffer, width) in planes {
                            let bytes = read(buffer, accepted * width * 2)?;
                            boundaries.iter_mut().find(|(key, _, _)| *key == name).unwrap().2.extend(bytes);
                        }
                    }
                    if probes.iter().any(|&p| (base..base+accepted).contains(&p)) {
                        let result = step.logits()?;
                        for (i, &p) in probes.iter().enumerate().filter(|(_, p)| (base..base+accepted).contains(p)) {
                            logits[i] = result.row_host(&library, p-base)?.into_iter().flat_map(f32::to_le_bytes).collect();
                        }
                    }
                    step.publish(accepted)?;
                    base += accepted;
                }
                if pass == 0 {
                    if let Some(directory) = &dump {
                        let directory = directory.join(format!("stage{stage}"));
                        std::fs::create_dir_all(&directory)?;
                        std::fs::write(directory.join("hidden.bin"), &actual)?;
                        for (name, width, bytes) in boundaries {
                            let reference = load(&format!("{name}.bf16"), rows * width * 2)?;
                            std::fs::write(directory.join(format!("{name}.bf16")), &bytes)?;
                            let decode = |bytes: &[u8]| bytes.chunks_exact(2).map(|v|
                                f32::from_bits((u16::from_le_bytes(v.try_into().unwrap()) as u32) << 16) as f64)
                                .collect::<Vec<_>>();
                            let (a,b) = (decode(&bytes), decode(&reference));
                            let e = a.iter().zip(&b).map(|(a,b)| (a-b).powi(2)).sum::<f64>();
                            let n = b.iter().map(|v| v*v).sum::<f64>().max(f64::MIN_POSITIVE);
                            let different = bytes.chunks_exact(2).zip(reference.chunks_exact(2))
                                .filter(|(a,b)| a != b).count();
                            eprintln!("MTP boundary stage={stage} name={name} rel_l2={:.9e} different={different}/{}",
                                (e/n).sqrt(), rows*width);
                        }
                    }
                }
                preceding_native = Some(actual.clone());
                for (name, a, b) in [("hidden", actual, expected),
                    ("logits", logits.into_iter().flatten().collect(), expected_logits)] {
                    let a: Vec<_> = a.chunks_exact(4).map(|v| f32::from_le_bytes(v.try_into().unwrap()) as f64).collect();
                    let b: Vec<_> = b.chunks_exact(4).map(|v| f32::from_le_bytes(v.try_into().unwrap()) as f64).collect();
                    ensure!(a.len() == b.len() && a.iter().chain(&b).all(|v| v.is_finite()), "MTP nonfinite/shape");
                    let error = a.iter().zip(&b).map(|(a,b)| (a-b).powi(2)).sum::<f64>();
                    let norm = b.iter().map(|b| b*b).sum::<f64>().max(f64::MIN_POSITIVE);
                    let relative = (error/norm).sqrt();
                    let maximum = a.iter().zip(&b).map(|(a,b)| (a-b).abs()).fold(0f64, f64::max);
                    let width = if name == "hidden" { H } else { 128896 };
                    let worst = a.chunks_exact(width).zip(b.chunks_exact(width)).map(|(a,b)| {
                        let e = a.iter().zip(b).map(|(a,b)| (a-b).powi(2)).sum::<f64>();
                        let n = b.iter().map(|v| v*v).sum::<f64>().max(f64::MIN_POSITIVE);
                        (e/n).sqrt()
                    }).fold(0f64, f64::max);
                    eprintln!("MTP pass={pass} stage={stage} {name} rel_l2={relative:.9e} max_abs={maximum:.9e} worst_row_rel_l2={worst:.9e}");
                    if same_input && (match kv_format { GqaPlaneKvLayout::Bf16 => true, GqaPlaneKvLayout::Fp8 => false }) {
                        agreement &= relative <= 0.01 && worst <= 0.01;
                    }
                }
                if pass == 0 {
                    // Deliberately dirty rejected slack after the committed end.
                    let proposal = owner.forward(&cache, 0, rows as u64, &embedding, &hidden, 1)?;
                    drop(proposal);
                }
            }
            cache.capture(0, pass, target_end)?;
            if pass == 0 {
                cache.restore(0, 0, target_end)?;
                cache.capture(0, 1, target_end)?;
                ensure!(read(cache.mark_view(0)?, layout.ranks[0].mark_bytes as usize)?
                    == read(cache.mark_view(1)?, layout.ranks[0].mark_bytes as usize)?, "MTP restore canonical bytes");
            }
        }
        ensure!(read(cache.mark_view(0)?, layout.ranks[0].mark_bytes as usize)?
            == read(cache.mark_view(1)?, layout.ranks[0].mark_bytes as usize)?,
            "MTP restored prefix differs byte-for-byte from fresh prefill");
        eprintln!("MTP exactness passed: abort/replay, canonical restore, restored/fresh prefix");
        // The target verifier gates output; chained draft error is informational.
        ensure!(agreement, "MTP same-input reference agreement exceeds unchanged 1% bar");
        Ok(())
    }

    fn specs() -> (ProgramSpec, ProgramSpec) {
        let spec = |name: &str, pointers: &[&str], scalars: &[u8], geometry| ProgramSpec {
            name: name.into(), pointers: pointers.iter().map(|s| (*s).into()).collect(),
            scalar_kinds: scalars.to_vec(), scratch: Default::default(),
            capacity_rows: 4096, geometry,
        };
        (spec("step5_final_norm", NORM_POINTERS, b"if", serde_json::json!({
            "width": H, "heads": 1, "zero_centered": true, "subtract_mean": false,
            "bias": false, "rotary": 0, "epsilon": "runtime_float32"})),
        spec("step5_mtp_eh", EH_POINTERS, b"i", serde_json::json!({
            "width": 2 * H, "outputs": H, "output_dtype": "torch.bfloat16", "skinny_rows": 0})))
    }

    #[test]
    fn predictor_coordinates_preserve_global_rope_and_exact_causal_keys() -> Result<()> {
        for rows in [1, 16, 64, 256, 513, 4096] {
            let ring = cuteafd_core::prefix::AppendRing::new(512, rows as u64, 64).unwrap();
            for stage in 0..3 {
                for base in [0, 1, 63, 64, 511, 512, 513, 575, 576, 767,
                    ring.rows - 1, ring.rows, ring.rows + 1, 1_000_000] {
                    let c = Coordinates::new(stage, base, rows, 1_048_576, ring)?;
                    assert_eq!(c.global[0], (base + stage as u64 + 1) as i64);
                    assert_eq!(c.end, base + rows as u64);
                    assert!(c.table.len() * 4 <=
                        cuteafd_loader::plan::families::step5::native::mtp_metadata_planes(rows)?[3]);
                    let shift = base - c.local[0] as u64;
                    for row in [0, rows / 2, rows - 1] {
                        let query = base + row as u64;
                        let mut actual = Vec::new();
                        for selected in c.local[row] - 511..=c.local[row] {
                            if selected < 0 { continue; }
                            let selected = selected as u64;
                            let logical = selected + shift;
                            let physical = c.table[(selected / 64) as usize] as u64 * 64 + selected % 64;
                            assert_eq!(physical, logical % ring.rows);
                            actual.push(logical);
                        }
                        assert_eq!(actual, (query.saturating_sub(511)..=query).collect::<Vec<_>>());
                    }
                    let mut slots = vec![false; ring.rows as usize];
                    for run in ring.visible(base) {
                        slots[run.slot as usize..(run.slot + run.rows) as usize].fill(true);
                    }
                    for run in ring.proposal(base, rows as u64).unwrap() {
                        assert!(slots[run.slot as usize..(run.slot + run.rows) as usize]
                            .iter().all(|old| !old));
                    }
                }
            }
        }
        let ring = cuteafd_core::prefix::AppendRing::new(512, 256, 64).unwrap();
        for (stage, base, rows, context) in [(3, 0, 1, 1024), (0, 0, 0, 1024),
            (0, 0, 257, 1024), (0, 1023, 1, 1024), (0, u64::MAX, 1, u64::MAX)] {
            assert!(Coordinates::new(stage, base, rows, context, ring).is_err());
        }
        Ok(())
    }

    #[test]
    fn predictor_scratch_is_max_shared_and_only_tokens_survive_stage_reuse() -> Result<()> {
        for (rows, kv_format) in [1, 16, 64, 256, 4096].into_iter().flat_map(|rows|
            [GqaPlaneKvLayout::Bf16, GqaPlaneKvLayout::Fp8].into_iter().map(move |format| (rows, format))) {
            let metadata = native::mtp_metadata_planes(rows)?;
            assert!(metadata.iter().all(|n| *n >= 256));
            let input = native::plane_bytes(&planes(rows)?)?;
            let layer = native::layer_workspace(rows, rows, false, 64)?;
            let head = native::plane_bytes(&native::head_planes(native::head_rows(rows))?)?;
            let core = native::mtp_scratch_core(rows, kv_format)?;
            assert_eq!(native::mtp_input_offset(rows)?, layer);
            assert_eq!(native::mtp_metadata_offset(rows)?, layer + input);
            let compact = native::plane_bytes(&native::mtp_compact_planes(rows, kv_format)?)?;
            assert_eq!(native::mtp_compact_offset(rows)?, layer + input + native::plane_bytes(&metadata[..4])?);
            assert_eq!(core, (native::mtp_compact_offset(rows)? + compact).max(head));
            assert_eq!(native::mtp_forecast_workspace(rows, 0, kv_format)?, 0);
            for depth in 1..=3 {
                assert_eq!(native::mtp_forecast_workspace(rows, depth, kv_format)?, core + depth as u64 * 256);
                assert!(core + (depth as u64 - 1) * 256 >= head);
            }
        }
        assert_eq!(native::mtp_metadata_planes(256)?.into_iter().sum::<usize>(), 5632);
        for rows in [0, 4097, usize::MAX] { assert!(planes(rows).is_err()); }
        Ok(())
    }

    #[test]
    fn native_input_programs_require_bf16_eh_and_whole_concatenation() -> Result<()> {
        let (norm, eh) = specs();
        validate_programs(&norm, &eh, 256)?;
        let mut bad = eh.clone();
        bad.geometry["width"] = H.into();
        assert!(validate_programs(&norm, &bad, 256).is_err());
        bad = eh.clone();
        bad.geometry["output_dtype"] = "torch.float32".into();
        assert!(validate_programs(&norm, &bad, 256).is_err());
        bad = eh.clone();
        bad.capacity_rows = 255;
        assert!(validate_programs(&norm, &bad, 256).is_err());
        bad = eh.clone();
        bad.scratch.insert("undeclared".into(), 256);
        assert!(validate_programs(&norm, &bad, 256).is_err());
        let mut bad_norm = norm.clone();
        bad_norm.geometry["zero_centered"] = false.into();
        assert!(validate_programs(&bad_norm, &eh, 256).is_err());
        bad_norm = norm.clone();
        bad_norm.scalar_kinds.pop();
        assert!(validate_programs(&bad_norm, &eh, 256).is_err());
        Ok(())
    }

    #[test]
    fn upload_ring_batches_full_decode_accept_and_draft_waves_without_mid_wave_syncs() -> Result<()> {
        for (unit_rows, sequences) in [(1, 1), (64, 16), (256, 16), (2752, 16), (4096, 64)] {
            let half = native::mtp_stage_upload_half_bytes(unit_rows, sequences)?;
            let mut ring = UploadRingState::new(half)?;
            let mut used = Vec::new();
            // Simulate one complete decode accept wave (kept=4 -> 144 B/seq)
            // followed by one complete draft wave (depth=3 -> 112 B/seq).
            let accept_sizes = [16usize, 32, 32, 16, 40, 8];
            let draft_sizes = [4usize, 24, 24, 12, 40];
            for sizes in [&accept_sizes[..], &draft_sizes[..]] {
                for _ in 0..sequences {
                    for &len in sizes {
                        let plan = ring.plan(len)?;
                        assert_eq!(plan.sync_half, None, "decode wave must not mid-wave sync");
                        assert_eq!(plan.record_half, None, "decode wave must stay inside active half");
                        assert_eq!(plan.offset % 8, 0);
                        assert!(plan.offset + len <= half);
                        for &(start, end) in &used {
                            assert!(plan.offset + len <= start || plan.offset >= end,
                                "upload slices must never overlap before retirement");
                        }
                        used.push((plan.offset, plan.offset + len));
                        ring.commit(plan.aligned);
                    }
                }
            }
            ring.mark_drained();
            assert_eq!(ring.active, 0);
            assert_eq!(ring.cursor, 0);
            assert_eq!(ring.pending, [false, false]);
        }
        Ok(())
    }

    #[test]
    fn upload_ring_wraps_halves_with_exact_event_record_and_sync_order() -> Result<()> {
        let mut ring = UploadRingState::new(64)?;
        assert!(ring.plan(65).is_err());
        // Fill half 0 (24 + 24 = 48 B), leaving 16 B.
        let p0 = ring.plan(20)?;
        assert_eq!((p0.sync_half, p0.record_half, p0.half, p0.offset, p0.aligned), (None, None, 0, 0, 24));
        ring.commit(p0.aligned);
        let p1 = ring.plan(24)?;
        assert_eq!((p1.sync_half, p1.record_half, p1.half, p1.offset, p1.aligned), (None, None, 0, 24, 24));
        ring.commit(p1.aligned);
        // Next 24 B overflows half 0: record half 0, switch to idle half 1 with no sync.
        let p2 = ring.plan(24)?;
        assert_eq!((p2.sync_half, p2.record_half, p2.half, p2.offset, p2.aligned), (None, Some(0), 1, 64, 24));
        ring.switch_after_record(p2.record_half, p2.half);
        ring.commit(p2.aligned);
        assert_eq!(ring.pending, [true, false]);
        // Fill rest of half 1 (40 B -> cursor 64).
        let p3 = ring.plan(40)?;
        assert_eq!((p3.sync_half, p3.record_half, p3.half, p3.offset, p3.aligned), (None, None, 1, 88, 40));
        ring.commit(p3.aligned);
        // Next upload overflows half 1: must sync pending half 0 before recording half 1 and switching back.
        let p4 = ring.plan(8)?;
        assert_eq!((p4.sync_half, p4.record_half, p4.half, p4.offset, p4.aligned), (Some(0), Some(1), 0, 0, 8));
        // Simulate partial failure after sync but before record: invariant stays intact.
        ring.mark_synced(0);
        assert_eq!(ring.pending, [false, false]);
        assert_eq!(ring.active, 1);
        // Retry plan sees no redundant sync needed, records half 1, switches to half 0.
        let retry = ring.plan(8)?;
        assert_eq!((retry.sync_half, retry.record_half, retry.half, retry.offset, retry.aligned), (None, Some(1), 0, 0, 8));
        ring.switch_after_record(retry.record_half, retry.half);
        // Simulate failure on copy_h2d_async before commit: active is 0, cursor is 0, pending is [false, true].
        assert_eq!((ring.active, ring.cursor, ring.pending), (0, 0, [false, true]));
        ring.commit(retry.aligned);
        assert_eq!((ring.active, ring.cursor, ring.pending), (0, 8, [false, true]));
        ring.mark_drained();
        assert_eq!((ring.active, ring.cursor, ring.pending), (0, 0, [false, false]));
        Ok(())
    }

    #[test]
    fn draft_wave_plans_disjoint_pinned_slots_and_decodes_mixed_depths() -> Result<()> {
        let open = DraftState { anchor: None, open: true };
        let closed = |anchor| DraftState { anchor: Some(anchor), open: false };
        let states = [
            closed(101), // depth 3, frontier 50 -> 3 stages
            open,        // open anchor, depth 0 -> skipped
            closed(202), // depth 3, frontier 2 -> clamped to 2 stages
            closed(303), // depth 0, frontier 50 -> skipped
            closed(404), // depth 3, frontier 0 -> clamped to 0 stages
            closed(505), // depth 1, frontier 10 -> 1 stage
            closed(606), // depth 3, frontier 64 -> 3 stages
        ];
        let requests = [
            DraftRequest { sequence: 0, frontier: 50, state: &states[0], depth: 3 },
            DraftRequest { sequence: 1, frontier: 50, state: &states[1], depth: 0 },
            DraftRequest { sequence: 2, frontier: 2, state: &states[2], depth: 3 },
            DraftRequest { sequence: 3, frontier: 50, state: &states[3], depth: 0 },
            DraftRequest { sequence: 4, frontier: 0, state: &states[4], depth: 3 },
            DraftRequest { sequence: 5, frontier: 10, state: &states[5], depth: 1 },
            DraftRequest { sequence: 6, frontier: 64, state: &states[6], depth: 3 },
        ];
        let landing_bytes = native::mtp_selected_bytes(3, 16)?;
        let planned = plan_draft_wave(&requests, 3, landing_bytes)?;
        assert_eq!(planned.len(), 4);
        assert_eq!(planned.iter().map(|p| (p.request_index, p.sequence, p.depth, p.landing_offset)).collect::<Vec<_>>(),
            vec![(0, 0, 3, 0), (2, 2, 2, 24), (5, 5, 1, 40), (6, 6, 3, 48)]);
        // Verify all landing ranges are strictly disjoint and within admitted bytes.
        let mut landing = vec![0u8; landing_bytes];
        let expected_tokens: [&[u32]; 7] = [&[11, 12, 13], &[], &[21, 22], &[], &[], &[51], &[61, 62, 63]];
        for entry in &planned {
            for (stage, &tok) in expected_tokens[entry.request_index].iter().enumerate() {
                let at = entry.landing_offset + stage * 8;
                landing[at..at + 4].copy_from_slice(&tok.to_le_bytes());
                landing[at + 4..at + 8].copy_from_slice(&0u32.to_le_bytes());
            }
        }
        let decoded = decode_draft_wave(requests.len(), &planned, &landing)?;
        for (got, &want) in decoded.iter().zip(&expected_tokens) {
            assert_eq!(got.as_slice(), want);
        }
        // Any non-finite status word in any sequence/stage fails closed.
        let mut bad = landing.clone();
        bad[48 + 8 + 4..48 + 8 + 8].copy_from_slice(&1u32.to_le_bytes());
        assert!(decode_draft_wave(requests.len(), &planned, &bad).is_err());
        // Empty and all-inactive waves produce empty plans without GPU work.
        assert!(plan_draft_wave(&[], 3, landing_bytes)?.is_empty());
        assert!(plan_draft_wave(&[requests[1], requests[3], requests[4]], 3, landing_bytes)?.is_empty());
        // Open anchor with depth > 0, depth > max_depth, and overflowed landing capacity fail closed.
        assert!(plan_draft_wave(&[DraftRequest { sequence: 0, frontier: 10, state: &states[1], depth: 1 }], 3, landing_bytes).is_err());
        assert!(plan_draft_wave(&[DraftRequest { sequence: 0, frontier: 10, state: &states[0], depth: 4 }], 3, landing_bytes).is_err());
        assert!(plan_draft_wave(&requests, 3, 64).is_err());
        Ok(())
    }

    #[test]
    fn draft_wave_enforces_single_fence_single_drain_and_cancellation_drop_order() {
        let source = include_str!("mtp.rs").split("#[cfg(test)]\nmod tests").next().unwrap();
        let wave = source
            .split("pub(super) fn draft_wave(")
            .nth(1)
            .unwrap()
            .split("pub(super) fn draft(")
            .next()
            .unwrap();
        assert_eq!(wave.matches("cache.fence()?").count(), 1);
        assert_eq!(wave.matches("stream.drain()?").count(), 1);
        // Validate all sequences before fencing/enqueueing, and declare the
        // cancellation guard after `landing` so drop drains before pinned reuse.
        assert!(wave.find("cache.validate_reset(").unwrap()
            < wave.find("let mut guard = stream.cancellation_guard(").unwrap());
        assert!(wave.find("let mut landing = self.selected.borrow_mut();").unwrap()
            < wave.find("let mut guard = stream.cancellation_guard(").unwrap());
        assert!(wave.find("cache.fence()?").unwrap() < wave.find("owner.propose(").unwrap());
        assert!(wave.find("copy_d2h_async(").unwrap() < wave.find("stream.drain()?").unwrap());
        assert!(wave.find("stream.drain()?").unwrap() < wave.find("owner.uploads.mark_drained()").unwrap());
        assert!(wave.find("owner.uploads.mark_drained()").unwrap() < wave.find("guard.complete = true").unwrap());
    }

    #[test]
    #[ignore = "requires sealed SM120 exports, real Step-5 weights and pinned MTP fixtures"]
    fn multi_sequence_draft_wave_matches_serial_drains_byte_exact() -> Result<()> {
        use super::super::{cache::CacheRank, rope::TargetTables};
        use crate::shared::token_io::{EmbedPlacement, EmbedSource, TokenEmbedding};
        use cuteafd_loader::plan::families::step5::coordinator::CoordinatorContract;
        // SAFETY: this explicit GPU test selects the sealed slot's native ABI.
        let library = unsafe { cuteafd_ffi::NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let device = crate::shared::memory::device::cache_test_device(&library)?;
        let programs = library.programs()?.with_manifest(std::path::Path::new(&std::env::var("CUTEAFD_PROGRAM_MANIFEST")?))?;
        let checkpoint = Checkpoint::open(std::path::Path::new(&std::env::var("CUTEAFD_SNAPSHOT")?))?;
        let cfg = Config::parse(&checkpoint)?;
        let contract = CoordinatorContract::from_checkpoint(&checkpoint)?;
        let rope = Rc::new(TargetTables::load(device, &programs, &contract, "step5_", u64::MAX, &[])?);
        let source = checkpoint.tensors.iter().find(|t| t.meta.name == "model.embed_tokens.weight")
            .context("Step-5 embedding fixture source")?;
        let source = EmbedSource::new(&checkpoint.snapshot, &source.shard, &source.meta, H)?;
        let (embedding, ()) = device.run(|| TokenEmbedding::load(&library, source, EmbedPlacement::Gpu, || Ok(())))?;
        let hidden = std::fs::read(std::path::Path::new(&std::env::var("CUTEAFD_STEP5_MTP_FIXTURE_DIR")?)
            .join("target_hidden.bin"))?;
        let formats: Vec<GqaPlaneKvLayout> = match std::env::var("CUTEAFD_STEP5_KV_CACHE") {
            Ok(value) => vec![value.parse()?],
            Err(std::env::VarError::NotPresent) => vec![GqaPlaneKvLayout::Bf16, GqaPlaneKvLayout::Fp8],
            Err(error) => return Err(error.into()),
        };
        let cases: [(usize, Option<u32>, usize); 5] = [
            (32, Some(19), 3), // full depth 3
            (2, Some(23), 3),  // frontier-clamped depth 2
            (48, None, 0),     // open anchor, inactive
            (40, Some(29), 0), // closed anchor, depth 0
            (64, Some(31), 3), // trailing depth 3 after inactive/partial entries
        ];
        let count = cases.len();
        let max_frontier = cases.iter().map(|&(f, _, _)| f).max().unwrap_or(0);
        ensure!(hidden.len() >= max_frontier * H * 2, "Step-5 wave fixture history too short");

        let read_bytes = |buffer: CuteafdDeviceBuffer| -> Result<Vec<u8>> {
            let mut data = vec![0u8; buffer.bytes];
            device.run(|| library.copy_d2h_quiescent(&mut data, buffer))?;
            Ok(data)
        };

        for kv_format in formats {
            let layout = cuteafd_loader::serving_capacity::step5::Step5CacheLayout::new(
                &cfg, 1, 1024, 3, 64, 64, kv_format,
            )?;
            // Two disjoint sequence slot groups: [0..count) for the hand-drained
            // serial reference arm, [count..2*count) for the batched draft_wave arm.
            let mut cache = CacheRank::new(device, layout.clone(), 0, (count * 2) as u64, 2, 1, usize::MAX)?;
            let arena = Arena::new(
                device,
                usize::try_from(native::mtp_forecast_workspace(64, 3, kv_format)?)?,
                crate::shared::memory::TEST,
            )?;
            let stream = Rc::new(Stream::new(device)?);
            let (runtime, records) = crate::shared::experts::rtx::dense::recording(|| {
                Runtime::load(
                    &contract, rope.clone(), &arena, stream.clone(), &programs, &checkpoint,
                    &cache, 3, 64, u64::MAX, &[],
                )
            })?;
            crate::shared::experts::rtx::dense::fill_records_by_mount(&library, &records, |_| stream.raw)?;

            let kv_row_bytes = kv_format.plane_record_bytes(4, 192);
            let history_ring = layout.mtp_history.context("Step-5 MTP hidden history ring")?;
            let state = &layout.ranks[0];

            // Initialize both disjoint slot groups with identical canonical history
            // and distinct non-zero poison bytes in every speculative proposal slot.
            for (arm, poison) in [(0usize, 0xA5u8), (1usize, 0x5Au8)] {
                for (i, &(frontier, _, _)) in cases.iter().enumerate() {
                    let seq = (arm * count + i) as u64;
                    let tokens: Vec<u32> = (11..11 + frontier as u32).map(|t| t + i as u32 * 7).collect();
                    cache.reset_sequence(seq)?;
                    device.run(|| library.copy_h2d(cache.length(seq, false)?, &(frontier as u64).to_le_bytes()))?;
                    let target_hist = cache.request_component(state.mtp_hidden.context("target hidden history")?, seq)?;
                    device.run(|| library.copy_h2d(slice(target_hist, 0, frontier * H * 2)?, &hidden[..frontier * H * 2]))?;
                    runtime.catch_up(&cache, seq, 0, &tokens, &embedding)?;
                }
                cache.drain()?;
                for (i, &(frontier, _, _)) in cases.iter().enumerate() {
                    let seq = (arm * count + i) as u64;
                    for stage in 0..3 {
                        let base = frontier.saturating_sub(stage + 1) as u64;
                        let rows = (stage + 1) as u64;
                        let sliding = state.sliding.iter().find(|s| s.mtp && s.layer == 92 + stage)
                            .context("Step-5 predictor KV layer missing")?;
                        for span in [sliding.key, sliding.value] {
                            let plane = cache.request_component(span, seq)?;
                            for run in layout.mtp_ring.proposal(base, rows).context("poison KV proposal")? {
                                let dst = slice(plane, run.slot as usize * kv_row_bytes, run.rows as usize * kv_row_bytes)?;
                                let fill = vec![poison; dst.bytes];
                                device.run(|| library.copy_h2d(dst, &fill))?;
                            }
                        }
                        let hist = cache.request_component(state.mtp_stage_hidden[stage], seq)?;
                        for run in history_ring.proposal(base, rows).context("poison history proposal")? {
                            let dst = slice(hist, run.slot as usize * H * 4, run.rows as usize * H * 4)?;
                            let fill = vec![poison; dst.bytes];
                            device.run(|| library.copy_h2d(dst, &fill))?;
                        }
                    }
                }
            }

            // Arm 1: explicit hand-drained serial reference on slots [0..count),
            // completely independent of `draft_wave` and `Runtime::selected`.
            let mut serial_words: Vec<Vec<[u8; 8]>> = Vec::with_capacity(count);
            let mut serial_tokens: Vec<Vec<u32>> = Vec::with_capacity(count);
            for (i, &(frontier, anchor, depth)) in cases.iter().enumerate() {
                let seq = i as u64;
                let effective = anchor.map_or(0, |_| depth.min(frontier));
                let mut words = Vec::with_capacity(effective);
                let mut tokens = Vec::with_capacity(effective);
                if let Some(anchor) = anchor.filter(|_| effective > 0) {
                    let mut stages = runtime.stages.borrow_mut();
                    cache.fence()?;
                    let mut selected = Vec::with_capacity(effective);
                    for (stage, owner) in stages.iter_mut().take(effective).enumerate() {
                        let base = (frontier - stage - 1) as u64;
                        let buf = owner.propose(&cache, seq, base, anchor, &selected, &embedding)?;
                        stream.drain()?;
                        let mut raw = [0u8; 8];
                        device.run(|| library.copy_d2h_quiescent(&mut raw, slice(buf, 0, 8)?))?;
                        ensure!(raw[4..] == [0; 4], "serial hand-drained predictor produced non-finite status");
                        tokens.push(u32::from_le_bytes(raw[..4].try_into()?));
                        words.push(raw);
                        selected.push(buf);
                    }
                    for owner in stages.iter_mut() {
                        owner.uploads.mark_drained();
                    }
                }
                serial_words.push(words);
                serial_tokens.push(tokens);
            }

            // Arm 2: batched `draft_wave` on independent slots [count..2*count)
            // with pre-poisoned pinned landing storage so uncopied bytes fail closed.
            runtime.selected.borrow_mut().bytes_mut().fill(0xCC);
            let states: Vec<DraftState> = cases.iter().map(|&(_, anchor, _)| DraftState {
                anchor,
                open: anchor.is_none(),
            }).collect();
            let wave_requests: Vec<DraftRequest<'_>> = cases.iter().enumerate().map(|(i, &(frontier, _, depth))| {
                DraftRequest {
                    sequence: (count + i) as u64,
                    frontier,
                    state: &states[i],
                    depth,
                }
            }).collect();
            let batched_tokens = runtime.draft_wave(&cache, &wave_requests, &embedding)?;
            ensure!(
                batched_tokens == serial_tokens,
                "batched MTP draft_wave tokens differed from hand-drained serial reference ({kv_format}): {batched_tokens:?} != {serial_tokens:?}"
            );

            // Verify raw 8-byte (token, nonfinite-status) words in Runtime::selected.
            {
                let landing = runtime.selected.borrow();
                let planned = plan_draft_wave(&wave_requests, 3, landing.buffer.bytes)?;
                for entry in &planned {
                    let expected = &serial_words[entry.request_index];
                    let actual_slice = &landing.bytes()[entry.landing_offset..entry.landing_offset + entry.depth * 8];
                    let actual: Vec<[u8; 8]> = actual_slice
                        .chunks_exact(8)
                        .map(|c| c.try_into().unwrap())
                        .collect();
                    ensure!(
                        actual == *expected,
                        "batched MTP landing (token, status) bytes differed for request {} ({kv_format})",
                        entry.request_index
                    );
                }
            }

            // Compare proposal KV/history bytes for active stages, verify inactive
            // stages kept their arm-specific poison untouched, and verify canonical marks.
            cache.drain()?;
            for (i, &(frontier, anchor, depth)) in cases.iter().enumerate() {
                let serial_seq = i as u64;
                let batched_seq = (count + i) as u64;
                let effective = anchor.map_or(0, |_| depth.min(frontier));
                for stage in 0..3 {
                    let base = frontier.saturating_sub(stage + 1) as u64;
                    let rows = (stage + 1) as u64;
                    let sliding = state.sliding.iter().find(|s| s.mtp && s.layer == 92 + stage)
                        .context("Step-5 predictor KV layer missing")?;
                    for (plane_name, span) in [("key", sliding.key), ("value", sliding.value)] {
                        let serial_plane = cache.request_component(span, serial_seq)?;
                        let batched_plane = cache.request_component(span, batched_seq)?;
                        for run in layout.mtp_ring.proposal(base, rows).context("compare KV proposal")? {
                            let off = run.slot as usize * kv_row_bytes;
                            let len = run.rows as usize * kv_row_bytes;
                            let a = read_bytes(slice(serial_plane, off, len)?)?;
                            let b = read_bytes(slice(batched_plane, off, len)?)?;
                            if stage < effective {
                                ensure!(a == b, "proposal KV {plane_name} mismatch seq={i} stage={stage} ({kv_format})");
                                ensure!(b.iter().any(|&v| v != 0x5A), "batched KV {plane_name} still poisoned seq={i} stage={stage}");
                            } else {
                                ensure!(a.iter().all(|&v| v == 0xA5) && b.iter().all(|&v| v == 0x5A),
                                    "inactive stage KV {plane_name} mutated seq={i} stage={stage} ({kv_format})");
                            }
                        }
                    }
                    let serial_hist = cache.request_component(state.mtp_stage_hidden[stage], serial_seq)?;
                    let batched_hist = cache.request_component(state.mtp_stage_hidden[stage], batched_seq)?;
                    for run in history_ring.proposal(base, rows).context("compare history proposal")? {
                        let off = run.slot as usize * H * 4;
                        let len = run.rows as usize * H * 4;
                        let a = read_bytes(slice(serial_hist, off, len)?)?;
                        let b = read_bytes(slice(batched_hist, off, len)?)?;
                        if stage < effective {
                            ensure!(a == b, "proposal own-history mismatch seq={i} stage={stage} ({kv_format})");
                            ensure!(b.iter().any(|&v| v != 0x5A), "batched own-history still poisoned seq={i} stage={stage}");
                        } else {
                            ensure!(a.iter().all(|&v| v == 0xA5) && b.iter().all(|&v| v == 0x5A),
                                "inactive stage own-history mutated seq={i} stage={stage} ({kv_format})");
                        }
                    }
                }
                cache.capture(serial_seq, 0, frontier as u64)?;
                cache.capture(batched_seq, 1, frontier as u64)?;
                cache.drain()?;
                let mark_serial = read_bytes(cache.mark_view(0)?)?;
                let mark_batched = read_bytes(cache.mark_view(1)?)?;
                ensure!(
                    mark_serial == mark_batched,
                    "canonical cache mark differed between serial and batched wave seq={i} ({kv_format})"
                );
            }
            eprintln!("Step-5 multi-sequence MTP draft_wave matched hand-drained serial reference byte-exact (tokens, status, proposal KV/history, canonical marks; {kv_format})");
        }
        Ok(())
    }
}
