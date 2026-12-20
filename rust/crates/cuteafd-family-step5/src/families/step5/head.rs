//! Admitted final BF16 narrowing, zero-centered norm and shared vocabulary head.
use crate::shared::memory::weight_arena::DeviceWeightArena;
use super::scratch::{self, Arena, Plane};
use super::weights::load_operand;
use crate::shared::{
    memory::device::{Allocation, Device, Stream},
    target_head::{self, TargetHead},
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::DType;
use cuteafd_ffi::{
    programs::{Program, Programs, Scalar, VocabularyHead},
    CuteafdDeviceBuffer,
};
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use cuteafd_loader_step5::{plan::families::step5::Config, plan::families::step5::coordinator::RankWeightLayout, plan::families::step5::coordinator::WeightOperand};

const H: usize = 4096;
const V: usize = 128896;
const POINTERS: &[&str] = &["x", "weight", "bias", "cos", "sin", "positions", "out"];

pub(super) struct HeadPlan {
    layout: RankWeightLayout,
    weights: Vec<WeightOperand>,
    /// The native vocabulary head's `.weight` name (EXL3 checkpoints).
    native: Option<String>,
    fp8: bool,
    planes: [usize; 4],
    rows: usize,
    epsilon: f32,
    bytes: u64,
    predictor: bool,
    kernel_rows: usize,
}

impl HeadPlan {
    fn plane_bytes(rows: usize) -> Result<[usize; 4]> {
        cuteafd_loader_step5::plan::families::step5::native::head_planes(rows)
    }

    pub fn prepare(programs: &Programs<'_>, checkpoint: &Checkpoint, rows: usize) -> Result<Self> {
        Self::prepare_layout(programs, checkpoint, rows, RankWeightLayout::from_checkpoint(checkpoint, 0, 1)?, None, rows.min(4096))
    }

    pub fn for_execution(programs: &Programs<'_>, checkpoint: &Checkpoint, rows: usize,
        ownership: &cuteafd_loader_step5::plan::families::step5::ownership::ExecutionOwnership,
        layout: &RankWeightLayout) -> Result<Self> {
        Self::prepare_layout(programs, checkpoint, rows, layout.clone(), None, ownership.execution().spec().rows as usize)
    }

    pub(super) fn for_mtp_stage(programs: &Programs<'_>, checkpoint: &Checkpoint,
        stage: usize, rows: usize, contract: &cuteafd_loader_step5::plan::families::step5::coordinator::CoordinatorContract) -> Result<Self> {
        Self::prepare_layout(programs, checkpoint, rows,
            RankWeightLayout::mtp_stage_from_contract(checkpoint, contract, stage)?, Some(stage), rows)
    }

    fn prepare_layout(programs: &Programs<'_>, checkpoint: &Checkpoint, rows: usize,
        layout: RankWeightLayout, stage: Option<usize>, kernel_rows: usize) -> Result<Self> {
        ensure!((1..=4096).contains(&kernel_rows), "Step-5 head kernel row capacity");
        let planes = Self::plane_bytes(rows)?;
        let cfg = Config::parse(checkpoint)?;
        let names = if let Some(stage) = stage {
            let layer = cfg.layers + stage;
            [format!("model.layers.{layer}.transformer.shared_head.norm.weight"),
                format!("model.layers.{layer}.transformer.shared_head.output.weight")]
        } else { ["model.norm.weight".into(), "lm_head.weight".into()] };
        let native = layout.core.get(&names[1]).map(|core| {
            ensure!(core.shape == [V, H] && core.ranks == 1, "Step-5 native head geometry");
            Ok(names[1].clone())
        }).transpose()?;
        let fp8 = layout.operands.iter().any(|owner| owner.name == names[1] && owner.dtype == DType::F8E4M3);
        let head_dtype = if fp8 { DType::F8E4M3 } else { DType::Bf16 };
        let bf16: &[(&str, DType, Vec<usize>)] = &[(names[1].as_str(), head_dtype, vec![V, H])];
        let weights = [(names[0].as_str(), DType::F32, vec![H])].into_iter()
            .chain(if native.is_some() { &[][..] } else { bf16 }.iter().cloned())
            .map(|(name, dtype, shape)| {
                let weight = layout.operands.iter().find(|w| w.name == name)
                    .context("Step-5 final operand missing")?;
                ensure!(weight.dtype == dtype && weight.shape == shape,
                    "Step-5 final operand shape/dtype mismatch: {name}");
                Ok(weight.clone())
            }).collect::<Result<Vec<_>>>()?;
        let spec = programs.spec("step5_final_norm")?;
        let g = &spec.geometry;
        ensure!(spec.pointers == POINTERS && spec.scalar_kinds == b"if"
            && spec.capacity_rows as usize >= kernel_rows && spec.scratch.is_empty()
            && g["width"] == H && g["heads"] == 1 && g["zero_centered"] == true
            && g["subtract_mean"] == false && g["bias"] == false && g["rotary"] == 0
            && g["epsilon"] == "runtime_float32", "Step-5 final norm ABI/geometry mismatch");
        let mut bytes = Self::owner_bytes(&weights, native.as_ref().map(|name| &layout.core[name]),
            &planes, kernel_rows)?;
        if fp8 {
            let executor = target_head::BlockFp8Head::load(programs,[V,H])?;
            ensure!(executor.scratch_bytes()? == cuteafd_loader_step5::plan::families::step5::native::FP8_HEAD_SCRATCH_BYTES,
                "Step-5 FP8 head program scratch differs from canonical owner");
            bytes = bytes.checked_add(executor.scratch_bytes()? as u64).context("Step-5 FP8 head scratch overflow")?;
        }
        Ok(Self { layout, weights, native, fp8, planes, rows, epsilon: cfg.norm_eps, bytes,
            predictor: stage.is_some(), kernel_rows })
    }

    fn owner_bytes(weights: &[WeightOperand], native: Option<&cuteafd_loader_placement::formats::trellis_core::CoreWeightLayout>,
        planes: &[usize; 4], kernel_rows: usize) -> Result<u64> {
        let native_bytes = native.map(|core| -> Result<u64> {
            (core.bytes as u64).checked_add(
                cuteafd_loader_placement::formats::head::native_private_scratch_for_weight(core, kernel_rows)?.packed_bytes()? as u64)
                .context("Step-5 native head overflow")
        }).transpose()?.unwrap_or(0);
        weights.iter().map(|w| w.allocation_bytes)
            .chain(planes.iter().map(|&n| n as u64)).chain([native_bytes])
            .try_fold(0u64, |n, v| n.checked_add(v)).context("Step-5 head byte overflow")
    }

    pub fn bytes(&self) -> u64 { self.bytes }

    /// Cold golden packs head weights into the chain's one target arena.
    /// Only independent head workspace backings remain to be charged here.
    pub(super) fn cold_workspace_bytes(&self) -> Result<u64> {
        let mut requests = self.planes.iter().map(|&bytes| bytes as u64).collect::<Vec<_>>();
        let native = self.private_scratch_bytes()?;
        if native > 0 { requests.push(native); }
        super::chain::physical_bytes(&requests)
    }


    pub(super) fn workspace_bytes(&self) -> u64 {
        self.planes.iter().map(|&n| n as u64).sum()
    }

    pub(super) fn immutable_bytes(&self) -> u64 {
        self.bytes - self.workspace_bytes()
    }

    pub(super) fn private_scratch_bytes(&self) -> Result<u64> {
        if self.fp8 { return Ok(cuteafd_loader_step5::plan::families::step5::native::FP8_HEAD_SCRATCH_BYTES as u64); }
        self.native.as_ref().map(|name| -> Result<u64> {
            Ok(cuteafd_loader_placement::formats::head::native_private_scratch_for_weight(
                &self.layout.core[name], self.kernel_rows)?.packed_bytes()? as u64)
        }).transpose().map(|bytes| bytes.unwrap_or(0))
    }
}

struct HeadWeights<'a> {
    norm: Program<'a>,
    weights: Vec<Allocation<'a>>,
    /// Native vocabulary projection (F32 logits) and its admitted scratch.
    native: Option<(super::native::NativeLinear<'a>, super::native::NativeScratch<'a>)>,
    fp8: Option<(target_head::BlockFp8Head<'a>, Allocation<'a>, cuteafd_ffi::CuteafdDeviceBuffer)>,
    epsilon: f32,
    predictor: bool,
    kernel_rows: usize,
}

pub(super) struct TargetHeadOwner<'a> {
    // Drain before programs, library handles, weights and workspace retire.
    stream: std::rc::Rc<crate::shared::memory::StandaloneStream<'a>>,
    head: Option<VocabularyHead<'a>>,
    planes: Vec<Plane<'a>>,
    rows: usize,
    immutable: std::rc::Rc<HeadWeights<'a>>,
}

impl<'a> TargetHeadOwner<'a> {
    pub(super) fn inventory(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        prefix: &str) -> Result<()> {
        let weights = &self.immutable;
        let native = weights.native.iter().map(|(linear, _)| linear).collect::<Vec<_>>();
        super::native::inventory_owner(inventory, prefix, weights.weights.iter().map(Some), &native)?;
        if let Some((_,scratch,_)) = &weights.fp8 { scratch.inventory(inventory,&format!("{prefix}.fp8-scratch"))?; }
        Ok(())
    }

    pub(super) fn device(&self) -> Device<'a> { self.stream.device }
    pub(super) fn workspace_bytes(&self) -> u64 { HeadPlan::plane_bytes(self.rows).expect("admitted rows").iter().sum::<usize>() as u64 }

    pub fn load(device: Device<'a>, programs: &'a Programs<'a>, checkpoint: &'a Checkpoint,
        plan: HeadPlan, available: u64, reservations: &[u64]) -> Result<Self> {
        Self::load_in(device, programs, checkpoint, plan, available, reservations, None, None)
    }

    pub(super) fn load_in(device: Device<'a>, programs: &'a Programs<'a>, checkpoint: &'a Checkpoint,
        plan: HeadPlan, available: u64, reservations: &[u64], arena: Option<(&Arena<'a>, usize)>, weights_arena: Option<&DeviceWeightArena<'a>>) -> Result<Self> {
        let total = reservations.iter().try_fold(plan.bytes, |n, v| n.checked_add(*v))
            .context("Step-5 final head reservation overflow")?;
        ensure!(total <= available, "Step-5 final head and reservations exceed admission");
        device.run(|| {
            let norm = programs.program("step5_final_norm", POINTERS)?;
            let weights = plan.weights.iter().map(|w| load_operand(device, checkpoint, &plan.layout, w, weights_arena))
                .collect::<Result<Vec<_>>>()?;
            let native = plan.native.as_ref().map(|name| -> Result<_> {
                let mut layer = super::native::NativeLayer::load(device, programs, checkpoint, &plan.layout,
                    plan.kernel_rows, |n| n == name, weights_arena)?;
                let layout = cuteafd_loader_placement::formats::head::native_private_scratch_for_weight(
                    &plan.layout.core[name], plan.kernel_rows)?;
                let linear = std::rc::Rc::try_unwrap(layer.linears.remove(name).context("native head")?)
                    .map_err(|_| anyhow::anyhow!("native head aliased"))?;
                Ok((linear, super::native::NativeScratch::allocate(device, &layout, if plan.predictor { crate::shared::memory::Tag::drafter_workspace("step5/mtp-head-projection") } else { crate::shared::memory::Tag::workspace("step5/head-projection") })?))
            }).transpose()?;
            let fp8 = if plan.fp8 {
                let executor = target_head::BlockFp8Head::load(programs,[V,H])?;
                let scratch = Allocation::new(device,executor.scratch_bytes()?,if plan.predictor {
                    crate::shared::memory::Tag::drafter_workspace("step5/mtp-head-projection")
                } else { crate::shared::memory::Tag::workspace("step5/head-projection") })?;
                Some((executor,scratch,weights[1].buffer))
            } else { None };
            Self::workspace(device, plan.rows, std::rc::Rc::new(HeadWeights {
                norm, weights, native, fp8, epsilon: plan.epsilon, predictor: plan.predictor, kernel_rows: plan.kernel_rows,
            }), arena)
        })
    }

    /// Every lane has its own stream, planes and, only for BF16, BLAS handle.
    pub(super) fn new_lane(&self) -> Result<Self> {
        Self::workspace(self.stream.device, self.rows, self.immutable.clone(), None)
    }

    fn workspace(device: Device<'a>, rows: usize,
        immutable: std::rc::Rc<HeadWeights<'a>>, arena: Option<(&Arena<'a>, usize)>) -> Result<Self> {
        device.run(|| {
            let planes = scratch::planes(device, &HeadPlan::plane_bytes(rows)?, arena,
                crate::shared::memory::Tag::workspace("step5/target-scratch"))?;
            let label = if immutable.predictor { "mtp" } else { "target" };
            crate::shared::inventory::startup_probe(device.library, &[device.id],
                &format!("step5/{label}-head-before-cublas-handle"), Default::default())?;
            let head = if immutable.native.is_none() && immutable.fp8.is_none() {
                // SAFETY: private workspace survives the private handle on this device.
                Some(unsafe { device.library.vocabulary_head_rows(planes[3].buffer.ptr,
                    H as u32, rows as u32, V as u32,
                    if immutable.predictor { cuteafd_ffi::programs::HeadMode::Gemm }
                    else { crate::shared::target_head::TargetHead::configured().native_mode() })? })
            } else { None };
            crate::shared::inventory::startup_probe(device.library, &[device.id],
                &format!("step5/{label}-head-after-cublas-handle"), Default::default())?;
            let stream = scratch::standalone(device, arena);
            Ok(Self { stream, head, planes, rows, immutable })
        })
    }

    /// Inspect the already-drained norm plane without introducing another target launch.
    pub fn normalized(&self) -> Result<Vec<f32>> {
        let mut bytes = vec![0; self.rows * H * 2];
        self.stream.get()?.copy_d2h(&mut bytes, self.planes[1].buffer)?;
        Ok(bytes.chunks_exact(2).map(|b|
            f32::from_bits(u32::from(u16::from_le_bytes(b.try_into().unwrap())) << 16)).collect())
    }

    /// The transaction retains this owner and input through the lane stream's drain.
    pub(super) fn device_logits_on(&self, input: CuteafdDeviceBuffer, rows: usize,
        stream: &Stream<'a>) -> Result<crate::shared::token_io::DeviceLogits> {
        self.device_logits_at(input, rows, 0, stream)
    }

    fn normalize_on(&self, input: CuteafdDeviceBuffer, rows: usize, stream: &Stream<'a>) -> Result<()> {
        ensure!(rows > 0 && rows <= self.rows, "Step-5 norm exceeds admitted rows");
        ensure!(!input.ptr.is_null() && input.bytes >= rows * H * 4
            && input.device_id == self.stream.device.id && stream.device.id == input.device_id
            && std::ptr::eq(stream.device.library, self.stream.device.library),
            "Step-5 final hidden extent/device/stream");
        let mut guard = stream.cancellation_guard("Step-5 final norm input borrow");
        stream.device.run(|| {
            let library = stream.device.library;
            // Narrow the entire retained residual before the aliased vocabulary plane is written.
            // SAFETY: admitted planes, input and stream remain live through the drain guard.
            unsafe {
                library.cuda_f32_to_bf16_async(input, self.planes[0].buffer, rows * H, stream.raw)?;
                let weight = self.immutable.weights[0].buffer.ptr;
                for start in (0..rows).step_by(self.immutable.kernel_rows) {
                    let count = (rows - start).min(self.immutable.kernel_rows);
                    let input = self.planes[0].buffer.ptr.wrapping_byte_add(start * H * 2);
                    let output = self.planes[1].buffer.ptr.wrapping_byte_add(start * H * 2);
                    self.immutable.norm.launch(&[input, weight, weight, weight, weight, weight, output],
                        &[Scalar::I32(count as i32), Scalar::F32(self.immutable.epsilon)], stream.raw)?;
                }
            }
            Ok(())
        })?;
        guard.complete = true;
        Ok(())
    }

    fn device_logits_at(&self, input: CuteafdDeviceBuffer, rows: usize, first: usize,
        stream: &Stream<'a>) -> Result<crate::shared::token_io::DeviceLogits> {
        ensure!(first == 0 && rows <= 64, "Step-5 direct head exceeds bounded rows");
        self.normalize_on(input, rows, stream)?;
        self.project_normalized_at(rows, first, stream)
    }

    fn project_normalized_at(&self, rows: usize, first: usize,
        stream: &Stream<'a>) -> Result<crate::shared::token_io::DeviceLogits> {
        ensure!(rows > 0 && rows <= 64 && first.checked_add(rows).is_some_and(|end| end <= self.rows),
            "Step-5 head tile exceeds admitted rows");
        let mut guard = stream.cancellation_guard("Step-5 final head norm borrow");
        stream.device.run(|| {
            // SAFETY: normalized rows and bounded output/scratch survive the stream's drain.
            unsafe {
                for start in (0..rows).step_by(self.immutable.kernel_rows) {
                    let count = (rows - start).min(self.immutable.kernel_rows);
                    let input = self.planes[1].buffer.ptr.wrapping_byte_add((first + start) * H * 2);
                    let output: *mut f32 = self.planes[2].buffer.ptr.wrapping_byte_add(start * V * 4).cast();
                    if let Some((linear, scratch)) = &self.immutable.native {
                        let buffer = |ptr: *mut std::ffi::c_void, bytes| CuteafdDeviceBuffer { ptr, bytes,
                            device_id: stream.device.id, flags: 0 };
                        linear.launch(count, buffer(input, count * H * 2), buffer(output.cast(), count * V * 4),
                            &scratch.scratch, stream.raw)?;
                    } else if let Some((executor,scratch,weight)) = &self.immutable.fp8 {
                        let (values,scales) = super::weights::fp8_buffers(*weight,&[V,H])?;
                        let buffer = |ptr,bytes| CuteafdDeviceBuffer {ptr,bytes,device_id:stream.device.id,flags:0};
                        executor.launch_buffers(count,buffer(input,count*H*2),values,scales,
                            buffer(output.cast(),count*V*4),scratch.buffer,stream.raw)?;
                    } else if self.immutable.predictor {
                        crate::shared::draft::launch_bf16_head(self.head.as_ref().context("Step-5 BF16 predictor head missing")?, input.cast(),
                            self.immutable.weights[1].buffer.ptr.cast(), output, count, stream.raw)?;
                    } else {
                        target_head::launch(TargetHead::configured(), self.head.as_ref().context("Step-5 BF16 target head missing")?, input,
                            self.immutable.weights[1].buffer.ptr, output, count, stream.raw)?;
                    }
                }
            }
            guard.complete = true;
            Ok(crate::shared::token_io::DeviceLogits { ptr: self.planes[2].buffer.ptr.cast_const(), rows, vocab: V,
                stride: V, stream: stream.raw, greedy: None })
        })
    }

    /// Caller drains the target chain first; consume bounded host tiles before reuse.
    pub fn logits_consumer(&self, input: CuteafdDeviceBuffer, scoring: crate::shared::probe::ScoringRows<'_>) -> Result<()> {
        let mut guard = self.stream.get()?.cancellation_guard("Step-5 diagnostic head input borrow");
        normalized_tiles(self.rows,
            || self.normalize_on(input, self.rows, self.stream.get()?),
            |span| {
                let logits = self.project_normalized_at(span.len(), span.start, self.stream.get()?)?;
                self.stream.device.run(|| scoring.record(self.stream.device.library, span.start, &logits))
            })?;
        guard.complete = true;
        Ok(())
    }
}

// The full residual may alias vocabulary output, so normalization is a phase barrier.
fn normalized_tiles(rows: usize, normalize: impl FnOnce() -> Result<()>,
    mut tile: impl FnMut(std::ops::Range<usize>) -> Result<()>) -> Result<()> {
    normalize()?;
    for span in crate::shared::probe::head_spans(rows, 64)? { tile(span)?; }
    Ok(())
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    pub(in super::super) fn admission_plan(rows: usize) -> HeadPlan {
        let planes = HeadPlan::plane_bytes(rows).unwrap();
        HeadPlan {
            layout: RankWeightLayout { rank: 0, ranks: 1, operands: vec![], core: Default::default(), resident_bytes: 0 },
            weights: vec![], native: None, fp8: false, planes, rows, epsilon: 1e-5, predictor: false, kernel_rows: rows.min(4096),
            bytes: ((H * 4 + V * H * 2) as u64) + planes.iter().map(|&n| n as u64).sum::<u64>(),
        }
    }

    #[test]
    #[ignore = "requires sealed native library, pinned Step-5 snapshot and CUDA"]
    fn native_lane_shares_weights_and_isolates_workspace() -> Result<()> {
        // SAFETY: the operator supplies the matching sealed native library.
        let library = unsafe { cuteafd_ffi::NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let device = crate::shared::memory::device::cache_test_device(&library)?;
        let programs = library.programs()?.with_manifest(std::path::Path::new(
            &std::env::var("CUTEAFD_PROGRAM_MANIFEST")?))?;
        let checkpoint = Checkpoint::open(std::path::Path::new(&std::env::var("CUTEAFD_SNAPSHOT")?))?;
        let plan = HeadPlan::prepare(&programs, &checkpoint, 1)?;
        let owner = TargetHeadOwner::load(device, &programs, &checkpoint, plan, u64::MAX, &[])?;
        let lane = owner.new_lane()?;
        assert_eq!(owner.head.is_some(), owner.immutable.native.is_none() && owner.immutable.fp8.is_none());
        assert_eq!(lane.head.is_some(), lane.immutable.native.is_none() && lane.immutable.fp8.is_none());
        ensure!(std::rc::Rc::ptr_eq(&owner.immutable, &lane.immutable)
            && owner.stream.get()?.raw != lane.stream.get()?.raw
            && owner.planes.iter().zip(&lane.planes).all(|(a, b)|
                a.buffer.ptr != b.buffer.ptr && a.buffer.bytes == b.buffer.bytes),
            "Step-5 lane immutable/private storage identities");
        let immutable = lane.immutable.clone();
        drop(owner);
        ensure!(std::rc::Rc::strong_count(&immutable) == 2,
            "Step-5 weights must survive the original lane");
        lane.stream.drain()?;
        drop(lane);
        ensure!(std::rc::Rc::strong_count(&immutable) == 1,
            "Step-5 lane must release its immutable reference after drainage");
        Ok(())
    }

    #[test]
    fn normalized_phase_preserves_logits_when_tiles_overlap_the_residual() -> Result<()> {
        use std::cell::RefCell;
        const ROWS: usize = 129;
        const WIDTH: usize = 8;
        const VOCAB: usize = 17;
        let hidden = (0..ROWS * WIDTH).map(|i| ((i * 37 % 251) as f32 - 125.0) / 31.0).collect::<Vec<_>>();
        let weights = (0..VOCAB * WIDTH).map(|i| ((i * 13 % 43) as f32 - 21.0) / 17.0).collect::<Vec<_>>();
        let run = |aliased: bool| -> Result<Vec<u32>> {
            let output = if aliased { 0 } else { hidden.len() };
            let arena = RefCell::new(vec![0f32; hidden.len() + 64 * VOCAB]);
            arena.borrow_mut()[..hidden.len()].copy_from_slice(&hidden);
            let normalized = RefCell::new(vec![0f32; hidden.len()]);
            let mut result = Vec::new();
            normalized_tiles(ROWS, || {
                let arena = arena.borrow();
                let mut norm = normalized.borrow_mut();
                for row in 0..ROWS {
                    // Model the native BF16 boundary before the row-wise RMS norm.
                    let narrow = (0..WIDTH).map(|col| f32::from_bits(arena[row * WIDTH + col].to_bits() & 0xffff0000))
                        .collect::<Vec<_>>();
                    let scale = (narrow.iter().map(|v| v * v).sum::<f32>() / WIDTH as f32 + 1e-5).sqrt().recip();
                    for col in 0..WIDTH {
                        norm[row * WIDTH + col] = f32::from_bits((narrow[col] * scale).to_bits() & 0xffff0000);
                    }
                }
                Ok(())
            }, |span| {
                let norm = normalized.borrow();
                let mut arena = arena.borrow_mut();
                for (local, row) in span.enumerate() {
                    for vocab in 0..VOCAB {
                        arena[output + local * VOCAB + vocab] = (0..WIDTH)
                            .map(|col| norm[row * WIDTH + col] * weights[vocab * WIDTH + col]).sum();
                    }
                }
                let count = result.len() / VOCAB;
                let rows = (ROWS - count).min(64);
                result.extend(arena[output..output + rows * VOCAB].iter().map(|v| v.to_bits()));
                Ok(())
            })?;
            if aliased { assert_ne!(&arena.borrow()[..hidden.len()], &hidden); }
            Ok(result)
        };
        let baseline = run(false)?;
        assert_eq!(baseline.len(), ROWS * VOCAB);
        assert_eq!(run(true)?, baseline);
        let source = include_str!("head.rs");
        let consumer = source.split_once("pub fn logits_consumer(").unwrap().1.split_once("\n    }").unwrap().0;
        assert!(consumer.contains("normalized_tiles(self.rows,"));
        assert!(consumer.find("self.normalize_on(").unwrap() < consumer.find("self.project_normalized_at(").unwrap());
        assert!(consumer.contains("span.len(), span.start"));
        Ok(())
    }

    #[test]
    fn native_k6_head_plan_matches_private_owner_and_reusable_planes() -> Result<()> {
        use cuteafd_loader_io::{formats::dense_trellis::TrellisSide, formats::exl3_storage::Exl3Codebook};
        use cuteafd_loader_placement::formats::trellis_core::CoreWeightLayout;
        use cuteafd_loader_step5::plan::families::step5::coordinator::WeightSlice;
        let core_bytes = V * H * 6 / 8 + 2 * (V + H);
        let native = CoreWeightLayout { stem: "lm_head".into(), side: TrellisSide::Output,
            rank: 0, ranks: 1, shape: [V, H], bytes: core_bytes, bits: 6,
            codebook: Exl3Codebook::Mcg };
        let norm = WeightOperand { name: "model.norm.weight".into(), sources: vec![], dtype: DType::F32,
            shape: vec![H], slice: WeightSlice::Replicated, allocation_bytes: (H * 4) as u64 };
        for (unit, logits, private_scratch) in [(64, 64, 165511432), (256, 64, 400128264),
            (256, 256, 400128264)] {
            let planes = HeadPlan::plane_bytes(logits)?;
            let weights = vec![norm.clone()];
            let bytes = HeadPlan::owner_bytes(&weights, Some(&native), &planes, unit)?;
            let plan = HeadPlan { layout: RankWeightLayout { rank: 0, ranks: 1, operands: vec![],
                core: [("lm_head.weight".into(), native.clone())].into(), resident_bytes: 0 },
                weights, native: Some("lm_head.weight".into()), fp8: false, planes, rows: logits,
                epsilon: 1e-5, bytes, predictor: false, kernel_rows: unit };
            let owner_layout = cuteafd_loader_placement::formats::head::native_private_scratch(native.shape, unit)?;
            assert_eq!(owner_layout.rows, unit);
            let private_scratch = private_scratch + cuteafd_loader_placement::formats::trellis_core::ROTATED_ALIGN as u64;
            assert_eq!(owner_layout.packed_bytes()? as u64, private_scratch);
            assert_eq!(plan.immutable_bytes(), (H * 4 + core_bytes) as u64 + private_scratch);
            assert_eq!(plan.workspace_bytes(), (logits * H * 4 + logits.min(64) * V * 4 + (4 << 20)) as u64);
            assert_eq!(plan.bytes(), plan.immutable_bytes() + plan.workspace_bytes());
            // The private owner survives while only the logit planes alias this larger arena.
            let arena = plan.workspace_bytes() + 1024;
            let admitted = super::super::execution::RankAdmission { immutable: 1000, workspace: arena }
                .with_head(&plan, 0)?;
            assert_eq!(admitted.immutable, 1000 + private_scratch);
            assert_eq!(admitted.workspace, arena);
            assert_eq!(admitted.bytes()?, 1000 + private_scratch + arena);
            assert!(super::super::execution::RankAdmission { immutable: u64::MAX, workspace: 0 }
                .with_head(&plan, 0).is_err());
        }
        Ok(())
    }

    #[test]
    fn final_planes_charge_both_bf16_boundaries_logits_and_head_workspace() {
        for rows in [1, 64, 640, 4096, 8192, 8256] {
            let planes = HeadPlan::plane_bytes(rows).unwrap();
            assert_eq!(planes, [rows * H * 2, rows * H * 2, rows.min(64) * V * 4, 4 << 20]);
        }
        for rows in [0, 8257, usize::MAX] { assert!(HeadPlan::plane_bytes(rows).is_err()); }
    }
}

impl Drop for TargetHeadOwner<'_> {
    fn drop(&mut self) {
        // The arena retains the lazy stream beyond this owner's planes; drain first.
        crate::shared::decode_graph::fatal_drain(self.stream.drain(), "Step-5 head standalone");
    }
}
