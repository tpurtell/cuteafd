//! Native compact-core projections shared by `hy4` and `hy4_flash`
//! (`k8-compact`, `k6-compact`, `fp8-compact`).
//!
//! Each replaces one BF16 `(x, w, out)` projection launch with the shared
//! `dense_trellis` MUL1 (K6/K8) or block-128 `Fp8Projections` program, backed
//! directly by views inside the rank's packed `DeviceWeightArena`.
use super::StepPhase;
use crate::shared::dense_trellis::{
    a8_pairs::{self, Stacks},
    codebook,
    mul1_prefill::{matrix, Mul1Prefill, Mul1PrefillScratch},
    mul1::{Mul1DecodeScratch, Mul1FusedDecode},
    CoreWeightLayout, CoreWeights, Projection, ProjectionLayout, ProjectionScratch,
};
use crate::shared::experts::rtx::dense::DenseLoad;
use crate::shared::fp8_linear::Fp8Scales;
use crate::shared::memory::device::{Allocation, Device, Stream};
use crate::shared::memory::receipts::Inventory;
use crate::shared::memory::weight_arena::{weight_allocation, DeviceWeightArena};
use crate::shared::memory::Tag;
use crate::shared::native_attention::{attention_records, AttentionRecord};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::memory_layout::ArenaTag;
use cuteafd_ffi::dense_trellis::{DispatchStep, InputStep, TrellisDType, TrellisRoute, FITQ_A8_DECODE_MAX_ROWS};
use cuteafd_ffi::draft_projection::ProjectionOutput;
use cuteafd_ffi::mul1_dense::{programs_has_mul1_decode, Mul1Output};
use cuteafd_ffi::native_attention::Fp8Projections;
use cuteafd_ffi::programs::Programs;
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, DecodeStepHeaderDeviceRef, NativeLibrary};
use cuteafd_loader_hy4::families::hy4_common::HEAD_STEM;
use cuteafd_loader_io::formats::{dense_trellis::TrellisSide, exl3_storage::Exl3Codebook};
use cuteafd_loader_placement::formats::mul1_routes::Mul1DenseMatrix;
use cuteafd_loader_placement::formats::mul1_prefill::{Output, Precision};
use cuteafd_loader_placement::{formats::native_attention::Fp8Role, formats::native_attention::NativeLayout};
use cuteafd_loader_placement::{formats::trellis_core::CoreProjection, formats::trellis_core::CoreSplit, formats::trellis_core::CoreWeightLayout as SharedCoreWeightLayout, formats::trellis_core::ProjectionScratchLayout};
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use std::collections::BTreeMap;
use std::ffi::c_void;

/// Family-specific allocation/inventory tags for shared native compact-core owners.
#[derive(Clone, Copy)]
pub struct Hy4NativeTags {
    pub family: &'static str,
    pub target_arena: &'static str,
    pub core_scratch: &'static str,
    pub head_scratch: &'static str,
    pub transient_kv_b: &'static str,
    pub transient_eye: &'static str,
    pub transient_kv_b_out: &'static str,
}

pub const HY4_FLASH_NATIVE_TAGS: Hy4NativeTags = Hy4NativeTags {
    family: "hy4_flash",
    target_arena: "hy4_flash/target",
    core_scratch: "hy4_flash/native-core-scratch",
    head_scratch: "hy4_flash/native-head-scratch",
    transient_kv_b: "hy4_flash/transient-kv-b",
    transient_eye: "hy4_flash/transient-eye",
    transient_kv_b_out: "hy4_flash/transient-kv-b-out",
};

pub const HY4_NATIVE_TAGS: Hy4NativeTags = Hy4NativeTags {
    family: "hy4",
    target_arena: "hy4/target",
    core_scratch: "hy4/native-core-scratch",
    head_scratch: "hy4/native-head-scratch",
    transient_kv_b: "hy4/transient-kv-b",
    transient_eye: "hy4/transient-eye",
    transient_kv_b_out: "hy4/transient-kv-b-out",
};

/// One resident compact-core projection (EXL3 K6/K8 MUL1 or block-128 FP8) and its resolved program.
pub enum Hy4NativeLinear<'a> {
    Trellis {
        weights: CoreWeights<'a>,
        projection: Projection<'a>,
    },
    /// SM120 ABI v16 fused MUL1 dense decode for `lm_head` (`bf16_f32`, F32 logits).
    Mul1Fused {
        weights: CoreWeights<'a>,
        program: Mul1FusedDecode<'a>,
    },
    Fp8 {
        payload: Allocation<'a>,
        scales: Allocation<'a>,
        layout: NativeLayout,
        projection: Fp8Projections<'a>,
        decode_projection: Option<Fp8Projections<'a>>,
        library: &'a NativeLibrary,
    },
}

impl<'a> Hy4NativeLinear<'a> {
    pub fn shape(&self) -> [usize; 2] {
        match self {
            Self::Trellis { weights, .. } | Self::Mul1Fused { weights, .. } => weights.shape,
            Self::Fp8 { layout, .. } => layout.shape,
        }
    }

    pub fn side(&self) -> TrellisSide {
        match self {
            Self::Trellis { weights, .. } | Self::Mul1Fused { weights, .. } => weights.side,
            Self::Fp8 { layout, .. } => {
                if layout.ranks > 1 && layout.split == CoreSplit::Input {
                    TrellisSide::Input
                } else {
                    TrellisSide::Output
                }
            }
        }
    }

    /// Resident device ranges in read order for decode-exchange L2 prefetch.
    pub fn ranges(&self) -> Vec<crate::shared::l2_prefetch::Range> {
        match self {
            Self::Trellis { weights, .. } | Self::Mul1Fused { weights, .. } => {
                [weights.suh.buffer, weights.payload.buffer, weights.svh.buffer]
                    .map(|b| (b.ptr.cast_const(), b.bytes))
                    .to_vec()
            }
            Self::Fp8 { payload, scales, .. } => [payload.buffer, scales.buffer]
                .map(|b| (b.ptr.cast_const(), b.bytes))
                .to_vec(),
        }
    }

    fn fp8_launch(
        &self,
        rows: usize,
        phase: StepPhase,
        input: Buffer,
        output: Buffer,
        scratch: &ProjectionScratch<'_>,
        stream: *mut c_void,
    ) -> Result<()> {
        let Self::Fp8 {
            payload,
            scales,
            layout,
            projection,
            decode_projection,
            ..
        } = self
        else {
            bail!("not a Hy4 native FP8 linear");
        };
        let [n, k] = layout.shape;
        let fp8_ws = *scratch
            .buffers
            .get("fp8")
            .context("Hy4 FP8 native scratch missing 'fp8' plane")?;
        let active = match phase {
            StepPhase::Decode => decode_projection.as_ref().unwrap_or(projection),
            StepPhase::Prefill => projection,
        };
        // SAFETY: caller retains admitted input/output buffers, arena weights, and lane scratch through drain.
        unsafe {
            active.launch(input.ptr, payload.buffer.ptr, scales.buffer.ptr, output, fp8_ws, rows, k, n, stream)?;
        }
        Ok(())
    }

    /// Launch a whole or output-split (`side == Output`) native projection (BF16 or F32 for `lm_head`).
    pub fn launch(
        &self,
        rows: usize,
        phase: StepPhase,
        input: Buffer,
        output: Buffer,
        scratch: &ProjectionScratch<'_>,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            self.side() == TrellisSide::Output,
            "K-split Hy4 native projection requires partial + TP2 reduction + egress"
        );
        let dispatch = match phase {
            StepPhase::Decode => DispatchStep::Decode,
            StepPhase::Prefill => DispatchStep::Prefill,
        };
        match self {
            // Bound for INT8 prefill, every prefill launch runs it, however few rows it has.
            Self::Trellis { weights, projection } if phase == StepPhase::Prefill && projection.has_a8() => {
                projection.local_a8(rows, input, weights, scratch, output, stream)
            }
            Self::Trellis { weights, projection } if phase == StepPhase::Decode && projection.has_a8_decode() => {
                projection.local_a8_decode(rows, input, weights, scratch, output, stream)
            }
            Self::Trellis { weights, projection } => {
                projection.local_from(rows, input, weights, scratch, InputStep::Rotate, dispatch, output, None, stream)
            }
            Self::Mul1Fused { .. } => bail!("Hy4 fused MUL1 lm_head must launch via launch_head"),
            Self::Fp8 { .. } => self.fp8_launch(rows, phase, input, output, scratch, stream),
        }
    }

    /// Launch the rank's `lm_head` over its typed head scratch (legacy trellis/FP8 or SM120 fused MUL1).
    pub fn launch_head(
        &self,
        rows: usize,
        input: Buffer,
        output: Buffer,
        scratch: &Hy4HeadScratch<'_>,
        stream: *mut c_void,
    ) -> Result<()> {
        match (self, scratch) {
            (Self::Mul1Fused { weights, program }, Hy4HeadScratch::Mul1(mul1)) => {
                program.launch(rows, input, weights, mul1, output, stream)
            }
            (Self::Trellis { .. } | Self::Fp8 { .. }, Hy4HeadScratch::Legacy(legacy)) => {
                self.launch(rows, StepPhase::Decode, input, output, legacy, stream)
            }
            _ => bail!("Hy4 native lm_head binding and head_scratch variant mismatch"),
        }
    }

    /// Launch the F32 partial core of a K-split TP2 projection before peer reduction.
    pub fn partial(
        &self,
        rows: usize,
        phase: StepPhase,
        input: Buffer,
        output_f32: Buffer,
        scratch: &ProjectionScratch<'_>,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            self.side() == TrellisSide::Input && output_f32.bytes >= rows * self.shape()[0] * 4,
            "Hy4 K-split native partial geometry mismatch"
        );
        match self {
            Self::Trellis { weights, projection } if phase == StepPhase::Prefill && projection.has_a8() => {
                projection.core_a8_into(rows, input, weights, scratch, output_f32, stream)
            }
            Self::Trellis { weights, projection } if phase == StepPhase::Decode && projection.has_a8_decode() => {
                projection.core_a8_decode_into(rows, input, weights, scratch, output_f32, stream)
            }
            Self::Trellis { weights, projection } => {
                projection.core_into(rows, input, weights, scratch, output_f32, stream)
            }
            Self::Mul1Fused { .. } => bail!("Hy4 fused MUL1 lm_head is side-1 only"),
            Self::Fp8 { .. } => self.fp8_launch(rows, phase, input, output_f32, scratch, stream),
        }
    }

    /// Apply `svh` + narrow F32 -> BF16 (Trellis) or narrow F32 -> BF16 (FP8) after TP2 F32 sum.
    pub fn egress(
        &self,
        rows: usize,
        sum_f32: Buffer,
        output_bf16: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        match self {
            Self::Trellis { weights, projection } => {
                projection.program.output(rows, sum_f32, weights.svh.buffer, output_bf16, stream)?;
                Ok(())
            }
            Self::Mul1Fused { .. } => bail!("Hy4 fused MUL1 lm_head has fused egress"),
            Self::Fp8 { library, .. } => {
                // SAFETY: caller orders TP2 reduction before narrowing disjoint admitted buffers.
                unsafe { library.cuda_f32_to_bf16_async(sum_f32, output_bf16, rows * self.shape()[0], stream) }
            }
        }
    }

    fn fp8_active(&self, phase: StepPhase) -> Option<&Fp8Projections<'a>> {
        match self {
            Self::Fp8 { projection, decode_projection, .. } => Some(match phase {
                StepPhase::Decode => decode_projection.as_ref().unwrap_or(projection),
                StepPhase::Prefill => projection,
            }),
            Self::Trellis { .. } | Self::Mul1Fused { .. } => None,
        }
    }

    fn fp8_launch_live(
        &self,
        rows: usize,
        input: Buffer,
        output: Buffer,
        scratch: &ProjectionScratch<'_>,
        header: DecodeStepHeaderDeviceRef,
        stream: *mut c_void,
    ) -> Result<()> {
        let Self::Fp8 { payload, scales, layout, .. } = self else {
            bail!("not a Hy4 native FP8 linear");
        };
        let active = self.fp8_active(StepPhase::Decode).context("Hy4 native FP8 projection")?;
        let [n, k] = layout.shape;
        let fp8_ws = *scratch.buffers.get("fp8").context("Hy4 FP8 native scratch missing 'fp8' plane")?;
        // SAFETY: as `fp8_launch`, plus the wave arena keeps the step header alive through every replay.
        unsafe {
            active.launch_live(input.ptr, payload.buffer.ptr, scales.buffer.ptr, output, fp8_ws, rows, k, n,
                header.live_rows_ptr(), stream)?;
        }
        Ok(())
    }

    /// Zero-waste [`Self::launch`] inside a bucketed decode capture: `rows` is the bucket and
    /// `header` bounds the rows computed and stored. `None` is [`Self::launch`] at decode phase.
    pub fn launch_live(
        &self,
        rows: usize,
        input: Buffer,
        output: Buffer,
        scratch: &ProjectionScratch<'_>,
        header: Option<DecodeStepHeaderDeviceRef>,
        stream: *mut c_void,
    ) -> Result<()> {
        let Some(header) = header else {
            return self.launch(rows, StepPhase::Decode, input, output, scratch, stream);
        };
        ensure!(
            self.side() == TrellisSide::Output,
            "K-split Hy4 native projection requires partial + TP2 reduction + egress"
        );
        match self {
            Self::Trellis { projection, .. } if projection.has_a8_decode() => bail!("Hy4 {EXACT_ROWS}"),
            Self::Trellis { weights, projection } => {
                projection.local_live(rows, input, weights, scratch, output, Some(header), stream)
            }
            Self::Mul1Fused { .. } => bail!("Hy4 fused MUL1 lm_head runs outside bucketed target sections"),
            Self::Fp8 { .. } => self.fp8_launch_live(rows, input, output, scratch, header, stream),
        }
    }

    /// Zero-waste [`Self::partial`] inside a bucketed decode capture.
    pub fn partial_live(
        &self,
        rows: usize,
        input: Buffer,
        output_f32: Buffer,
        scratch: &ProjectionScratch<'_>,
        header: Option<DecodeStepHeaderDeviceRef>,
        stream: *mut c_void,
    ) -> Result<()> {
        let Some(header) = header else {
            return self.partial(rows, StepPhase::Decode, input, output_f32, scratch, stream);
        };
        ensure!(
            self.side() == TrellisSide::Input && output_f32.bytes >= rows * self.shape()[0] * 4,
            "Hy4 K-split native partial geometry mismatch"
        );
        match self {
            Self::Trellis { projection, .. } if projection.has_a8_decode() => bail!("Hy4 {EXACT_ROWS}"),
            Self::Trellis { weights, projection } => {
                projection.core_into_live(rows, input, weights, scratch, output_f32, Some(header), stream)
            }
            Self::Mul1Fused { .. } => bail!("Hy4 fused MUL1 lm_head is side-1 only"),
            Self::Fp8 { .. } => self.fp8_launch_live(rows, input, output_f32, scratch, header, stream),
        }
    }

    /// Zero-waste [`Self::egress`] inside a bucketed decode capture: the trellis H128/svh
    /// egress twin, or the live F32 -> BF16 narrow for FP8 (`narrow`, the rank's bound one).
    pub fn egress_live(
        &self,
        rows: usize,
        sum_f32: Buffer,
        output_bf16: Buffer,
        header: Option<DecodeStepHeaderDeviceRef>,
        narrow: &cuteafd_ffi::F32Bf16Narrow<'_>,
        stream: *mut c_void,
    ) -> Result<()> {
        let Some(header) = header else {
            return self.egress(rows, sum_f32, output_bf16, stream);
        };
        match self {
            Self::Trellis { weights, projection } => {
                projection.program.output_live(rows, sum_f32, weights.svh.buffer, output_bf16, Some(header), stream)?;
                Ok(())
            }
            Self::Mul1Fused { .. } => bail!("Hy4 fused MUL1 lm_head has fused egress"),
            Self::Fp8 { .. } => {
                ensure!(
                    sum_f32.bytes >= rows * self.shape()[0] * 4 && output_bf16.bytes >= rows * self.shape()[0] * 2,
                    "Hy4 FP8 live egress extent"
                );
                // SAFETY: caller orders the TP2 reduction before narrowing disjoint admitted buffers.
                unsafe {
                    narrow.launch_live(sum_f32.ptr, output_bf16.ptr, rows, self.shape()[0], header.live_rows_ptr(), stream)
                }
            }
        }
    }

    /// The trellis route a bucketed decode section launches: the local (whole/output-split)
    /// route or the K-split F32 core, and its live egress.
    fn live_route(&self) -> TrellisRoute {
        if self.side() == TrellisSide::Input { TrellisRoute::Core } else { TrellisRoute::Local }
    }

    fn scratch_layout(&self, rows: usize) -> Result<ProjectionScratchLayout> {
        match self {
            Self::Trellis { weights, projection } => ProjectionScratchLayout::new_with_fused(
                weights.shape[1], weights.shape[0], rows, projection.program.has_fused(),
            ),
            Self::Mul1Fused { program, .. } => program.matrix().fused_decode_head_layout(rows),
            Self::Fp8 { .. } => Ok(ProjectionScratchLayout {
                rows,
                extents: BTreeMap::from([("fp8", 256)]),
            }),
        }
    }
}

/// All compact-core projections owned by one coordinator rank, keyed by checkpoint stem (no `.weight`).
#[derive(Default)]
pub struct Hy4NativeCore<'a> {
    pub(crate) linears: BTreeMap<String, Hy4NativeLinear<'a>>,
    /// The scratch a FITQ 2.0 core was resolved with. Every other core derives its own from the row count.
    pub(crate) fitq2_scratch: Option<ProjectionScratchLayout>,
    /// Set where the matrices decode in INT8.
    pub(crate) int8_decode: Option<Int8Decode<'a>>,
}

/// Why no bucketed graph may contain an INT8 decode launch.
pub(crate) const EXACT_ROWS: &str = "INT8 decode has no live-row programs; its graphs run exact rows";

/// How the matrices of an INT8 decode core that read the same rows share their work.
pub(crate) struct Int8Decode<'a> {
    pub(crate) pairs: Stacks<'a>,
    /// The matrices that can take the INT8 rows which the matrix launched right before them left in the scratch.
    pub(crate) shares: std::collections::BTreeSet<String>,
}

impl<'a> Hy4NativeCore<'a> {
    pub fn get(&self, stem: &str) -> Option<&Hy4NativeLinear<'a>> {
        self.linears.get(stem)
    }

    /// INT8 decode of two matrices on one input: in one launch where they have a pair program, else back to back.
    /// `held`: the launch before on `scratch` converted these rows for another matrix ([`Int8Decode::shares`]).
    /// `Ok(false)`: at least one doesn't decode in INT8, and nothing was launched.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_int8_pair(
        &self,
        matrices: [(&str, Buffer); 2],
        rows: usize,
        input: Buffer,
        held: bool,
        scratch: &ProjectionScratch<'_>,
        stream: *mut c_void,
    ) -> Result<bool> {
        let Some(int8) = &self.int8_decode else { return Ok(false) };
        let one = |stem: &str| match self.linears.get(stem) {
            Some(Hy4NativeLinear::Trellis { weights, projection }) if projection.has_a8_decode() => Some((weights, projection)),
            _ => None,
        };
        let [Some(first), Some(second)] = matrices.map(|(stem, _)| one(stem)) else { return Ok(false) };
        // A launch above one stripe leaves the rows of its last stripe only.
        let step = |stem: &str, before: bool, reuses: bool| {
            if before && reuses && rows <= FITQ_A8_DECODE_MAX_ROWS && int8.shares.contains(stem) { InputStep::Reuse } else { InputStep::Rotate }
        };
        let [(gate, gate_out), (up, up_out)] = matrices;
        if let Some(pair) = int8.pairs.get([first.0, second.0]) {
            // The matrix before has the row capacity of `gate`'s own program ([`Int8Decode::shares`]); the pair may differ.
            let reuses = pair.reuses_rows_of(first.1.program.a8_decode_max_rows());
            a8_pairs::launch_from(pair, &[(first.0, gate_out), (second.0, up_out)], rows, input,
                step(gate, held, reuses), scratch, stream)?;
            return Ok(true);
        }
        for ((weights, projection), stem, output, before) in [(first, gate, gate_out, held), (second, up, up_out, true)] {
            let step = step(stem, before, projection.program.reuses_input(DispatchStep::Decode));
            projection.local_a8_decode_from_live(rows, input, weights, scratch, step, output, None, stream)?;
        }
        Ok(true)
    }

    pub fn ranges(&self, stem: &str) -> Option<Vec<crate::shared::l2_prefetch::Range>> {
        self.linears.get(stem).map(Hy4NativeLinear::ranges)
    }

    pub fn is_empty(&self) -> bool {
        self.linears.is_empty()
    }

    /// Projections launched inside bucketed target sections; the head and the drafter run
    /// at exact rows outside them.
    fn live_target_linears(&self) -> impl Iterator<Item = (&String, &Hy4NativeLinear<'a>)> {
        self.linears.iter().filter(|(stem, _)| stem.as_str() != HEAD_STEM && !stem.contains("draft"))
    }

    /// Binds the FP8 projections' `*_live` twins on the current device and returns every
    /// twin a bucketed target section launching these projections at `buckets` lacks: a
    /// trellis projection keeps its exact route class (fused K8 or the non-fused chain, and
    /// the live egress of a K-split core); FP8 needs its shape's twin.
    pub fn bind_live_target(&mut self, programs: &'a Programs<'a>, buckets: &[usize]) -> Vec<String> {
        let mut missing = Vec::new();
        for (stem, linear) in self.linears.iter_mut() {
            if stem.as_str() == HEAD_STEM || stem.contains("draft") {
                continue;
            }
            match linear {
                Hy4NativeLinear::Trellis { projection, weights } => {
                    let route = if weights.side == TrellisSide::Input { TrellisRoute::Core } else { TrellisRoute::Local };
                    // A K-split core is followed by its live egress after the TP2 reduce.
                    missing.extend(projection.bind_live(programs, route, buckets, route == TrellisRoute::Core)
                        .into_iter().map(|name| format!("{name} ({stem})")));
                }
                Hy4NativeLinear::Mul1Fused { .. } => {}
                Hy4NativeLinear::Fp8 { projection, decode_projection, .. } => {
                    let active = decode_projection.as_mut().unwrap_or(projection);
                    missing.extend(active.bind_live(programs).into_iter().map(|name| format!("{name} ({stem})")));
                }
            }
        }
        missing.sort();
        missing.dedup();
        missing
    }

    /// Route edges of the bucketed target projections below `max_rows`.
    pub fn live_thresholds(&self, max_rows: usize) -> Result<Vec<usize>> {
        let mut edges = Vec::new();
        for (stem, linear) in self.live_target_linears() {
            if let Hy4NativeLinear::Trellis { projection, .. } = linear {
                edges.extend(projection.program.decode_route_thresholds(linear.live_route(), max_rows)
                    .with_context(|| format!("{stem} route thresholds"))?);
            }
        }
        edges.sort_unstable();
        edges.dedup();
        Ok(edges)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_with(
        device: Device<'a>,
        programs: &'a Programs<'a>,
        checkpoint: &Checkpoint,
        core_map: &BTreeMap<String, SharedCoreWeightLayout>,
        fp8_map: &BTreeMap<String, NativeLayout>,
        fp8_role: fn(&str) -> Fp8Role,
        tags: Hy4NativeTags,
        rows: usize,
        decode_rows: usize,
        arena: &DeviceWeightArena<'a>,
    ) -> Result<Self> {
        let mut linears = BTreeMap::new();
        let dense = DenseLoad::mount(device.library);

        for (stem, core) in core_map {
            let core_layout = CoreWeightLayout::from_shared(core.clone());
            let weights = device.run(|| {
                core_layout.load_recorded_with(device, checkpoint, &dense, std::ptr::null_mut(), |name, bytes| {
                    weight_allocation(device, Some(arena), name, bytes, ArenaTag::weights(tags.target_arena))
                })
            })?;
            let side = if core_layout.side == TrellisSide::Input { 2 } else { 1 };
            let output = if stem == HEAD_STEM {
                TrellisDType::F32
            } else {
                TrellisDType::Bf16
            };
            let proj_rows = if stem == HEAD_STEM { rows.min(64) } else { rows };
            if stem == HEAD_STEM
                && side == 1
                && core_layout.codebook == Exl3Codebook::Mul1
                && programs_has_mul1_decode(
                    programs,
                    core_layout.shape[1],
                    core_layout.shape[0],
                    core_layout.width(),
                    1,
                    Mul1Output::F32,
                )?
                .is_some()
            {
                let matrix = Mul1DenseMatrix {
                    k: core_layout.shape[1],
                    n: core_layout.shape[0],
                    bits: core_layout.width(),
                    side: 1,
                    output: Mul1Output::F32,
                };
                let program = device.run(|| Mul1FusedDecode::load(programs, matrix))?;
                linears.insert(stem.clone(), Hy4NativeLinear::Mul1Fused { weights, program });
                continue;
            }
            let projection = device.run(|| {
                Projection::load_geometry_bits(
                    programs,
                    core_layout.shape[1],
                    core_layout.shape[0],
                    side,
                    core_layout.bits,
                    codebook(&weights),
                    proj_rows,
                    output,
                )
            })?;
            linears.insert(stem.clone(), Hy4NativeLinear::Trellis { weights, projection });
        }

        for (stem, native) in fp8_map {
            let [stored_n, stored_k] = native.shape;
            let output = if stem == HEAD_STEM || (native.ranks > 1 && native.split == CoreSplit::Input) {
                ProjectionOutput::F32
            } else {
                ProjectionOutput::Bf16
            };
            let proj_rows = if stem == HEAD_STEM { rows.min(64) } else { rows };
            let projection = device.run(|| {
                Ok(Fp8Projections::load(programs, &[(stored_k, stored_n)], proj_rows, output)?)
            })?;
            ensure!(
                projection.scratch_bytes(stored_k, stored_n)? <= 256,
                "{} FP8 scratch for {stem} exceeds 256 B admission",
                tags.family
            );
            let decode_projection = if stem != HEAD_STEM && decode_rows > 64 {
                let dec = device.run(|| {
                    Ok(Fp8Projections::load_decode_base_only(programs, &[(stored_k, stored_n)], decode_rows, output)?)
                })?;
                ensure!(
                    dec.scratch_bytes(stored_k, stored_n)? <= 256,
                    "{} FP8 m128 decode scratch for {stem} exceeds 256 B admission",
                    tags.family
                );
                Some(dec)
            } else {
                None
            };
            let payload_bytes = stored_n * stored_k;
            let scales_bytes = ((stored_n / 128) * (stored_k / 128) * 4).max(256);
            let payload = arena.view(&format!("{stem}.payload"), payload_bytes)?;
            let scales = arena.view(&format!("{stem}.scales"), scales_bytes)?;
            let selected = checkpoint.projection(stem)?;
            let records = attention_records(
                &checkpoint.snapshot,
                &selected,
                checkpoint.projection_view(stem),
                native,
                fp8_role(&format!("{stem}.weight")),
                Fp8Scales::Amax,
                payload.buffer,
                Some(scales.buffer),
            )?;
            let fp8_dense = DenseLoad::mount(device.library);
            fp8_dense.admit_mount(cuteafd_loader_placement::shared::dense_read::MountLoad::from_headers(
                selected.tensors.iter().map(|t| &t.meta),
                native.ranks,
            )?)?;
            for record in records {
                device.run(|| match record {
                    AttentionRecord::Operand(op) => fp8_dense.operand(op),
                    AttentionRecord::Step(step) => fp8_dense.step(step, std::ptr::null_mut()),
                })?;
            }
            linears.insert(
                stem.clone(),
                Hy4NativeLinear::Fp8 {
                    payload,
                    scales,
                    layout: native.clone(),
                    projection,
                    decode_projection,
                    library: device.library,
                },
            );
        }

        Ok(Self { linears, fitq2_scratch: None, int8_decode: None })
    }

    pub fn scratch_layout(&self, rows: usize) -> Result<Option<ProjectionScratchLayout>> {
        if let Some(layout) = &self.fitq2_scratch {
            ensure!(layout.rows == rows, "the FITQ 2.0 core was resolved for {} rows, not {rows}", layout.rows);
            return Ok(Some(layout.clone()));
        }
        let mut merged: Option<ProjectionScratchLayout> = None;
        for (stem, linear) in &self.linears {
            if stem == HEAD_STEM {
                continue;
            }
            let next = linear.scratch_layout(rows)?;
            match &mut merged {
                Some(acc) => acc.merge(&next)?,
                None => merged = Some(next),
            }
        }
        Ok(merged)
    }

    pub fn head_scratch_layout(&self, head_rows: usize) -> Result<Option<ProjectionScratchLayout>> {
        self.linears
            .get(HEAD_STEM)
            .map(|linear| linear.scratch_layout(head_rows))
            .transpose()
    }

    pub fn head_scratch_spec(&self, head_rows: usize) -> Result<Option<Hy4HeadScratchSpec>> {
        match self.linears.get(HEAD_STEM) {
            None => Ok(None),
            Some(Hy4NativeLinear::Mul1Fused { program, .. }) => Ok(Some(Hy4HeadScratchSpec::Mul1 {
                matrix: program.matrix(),
                rows: head_rows,
            })),
            Some(other) => Ok(Some(Hy4HeadScratchSpec::Legacy(other.scratch_layout(head_rows)?))),
        }
    }

    pub fn inventory(&self, inventory: &mut Inventory<'_>, rank: usize) -> Result<()> {
        for (stem, linear) in &self.linears {
            match linear {
                Hy4NativeLinear::Trellis { weights, .. } | Hy4NativeLinear::Mul1Fused { weights, .. } => {
                    weights.payload.inventory(inventory, &format!("rank{rank}.{stem}.trellis"))?;
                    weights.suh.inventory(inventory, &format!("rank{rank}.{stem}.suh"))?;
                    weights.svh.inventory(inventory, &format!("rank{rank}.{stem}.svh"))?;
                }
                Hy4NativeLinear::Fp8 { payload, scales, .. } => {
                    payload.inventory(inventory, &format!("rank{rank}.{stem}.payload"))?;
                    scales.inventory(inventory, &format!("rank{rank}.{stem}.scales"))?;
                }
            }
        }
        Ok(())
    }
}

/// Typed allocation spec for a rank's `lm_head` scratch (legacy packed trellis/FP8 or SM120 fused MUL1).
#[derive(Debug, Clone)]
pub enum Hy4HeadScratchSpec {
    Legacy(ProjectionScratchLayout),
    Mul1 {
        matrix: Mul1DenseMatrix,
        rows: usize,
    },
}

/// Allocated per-rank `lm_head` scratch matching [`Hy4HeadScratchSpec`].
pub enum Hy4HeadScratch<'a> {
    Legacy(ProjectionScratch<'a>),
    Mul1(Mul1DecodeScratch<'a>),
}

/// Per-rank serialized scratch shared by all compact-core native projections (and tiled `lm_head`).
pub struct Hy4NativeScratch<'a> {
    pub tags: Hy4NativeTags,
    pub scratch: Option<ProjectionScratch<'a>>,
    prefill: Option<Mul1Prefill<'a>>,
    pub head_scratch: Option<Hy4HeadScratch<'a>>,
}

impl<'a> Hy4NativeScratch<'a> {
    pub fn allocate_with(
        device: Device<'a>,
        tags: Hy4NativeTags,
        core_layout: Option<&ProjectionScratchLayout>,
        head_spec: Option<&Hy4HeadScratchSpec>,
    ) -> Result<Self> {
        let alloc = |layout: &ProjectionScratchLayout, tag: &'static str| -> Result<ProjectionScratch<'a>> {
            let owned = ProjectionLayout {
                extents: layout.extents.clone(),
                rows: layout.rows,
            };
            owned.allocate_packed(device, Tag::workspace(tag))
        };
        let head_scratch = head_spec
            .map(|spec| -> Result<Hy4HeadScratch<'a>> {
                match spec {
                    Hy4HeadScratchSpec::Legacy(layout) => Ok(Hy4HeadScratch::Legacy(alloc(layout, tags.head_scratch)?)),
                    Hy4HeadScratchSpec::Mul1 { matrix, rows } => Ok(Hy4HeadScratch::Mul1(
                        Mul1DecodeScratch::allocate(device, *matrix, *rows, Tag::workspace(tags.head_scratch))?,
                    )),
                }
            })
            .transpose()?;
        Ok(Self {
            tags,
            prefill: None,
            scratch: core_layout.map(|l| alloc(l, tags.core_scratch)).transpose()?,
            head_scratch,
        })
    }

    /// Bind once before any launch. A8 admits only decode rows on the legacy
    /// chain, so no target matrix may silently fall back for a prefill unit.
    pub fn bind_prefill(
        &mut self,
        device: Device<'a>,
        programs: &'a Programs<'a>,
        core: &Hy4NativeCore<'a>,
        plan: &cuteafd_loader_hy4::families::hy4_common::prefill::TargetPrefill,
    ) -> Result<()> {
        ensure!(device.run(|| device.library.sm_count())? == plan.owner().sms,
            "Hy4 target prefill SM count differs from the admitted device");
        let mut matrices = Vec::new();
        for (stem, linear) in &core.linears {
            if stem == HEAD_STEM { continue; }
            let Hy4NativeLinear::Trellis { weights, .. } = linear else {
                bail!("{stem}: Hy4 MUL1 prefill requires trellis weights");
            };
            let kind = match weights.side {
                TrellisSide::Input => Output::CallerRawF32,
                TrellisSide::Output => Output::Bf16,
            };
            matrices.push(matrix(weights, kind).context("Hy4 target requires MUL1 H128")?);
        }
        matrices.sort();
        matrices.dedup();
        ensure!(matrices == plan.owner().matrices, "Hy4 bound MUL1 target differs from admission");
        // Decode and live graphs retain the rank's separate packed chain.
        let scratch = Mul1PrefillScratch::allocate(device, plan.owner(), None, Tag::workspace(self.tags.core_scratch))?;
        self.prefill = Some(Mul1Prefill::new(programs, scratch)?);
        Ok(())
    }

    /// Exact-row target projections only. Live decode, the head, and DFly2
    /// never enter the prefill owner, even at identical row counts.
    pub fn launch_target(
        &self, linear: &Hy4NativeLinear<'a>, rows: usize, phase: StepPhase,
        input: Buffer, output: Buffer, stream: *mut c_void,
    ) -> Result<()> {
        if self.try_prefill(linear, rows, phase, input, output, Output::Bf16, stream)? {
            return Ok(());
        }
        let scratch = self.scratch.as_ref().context("Hy4 native core missing scratch")?;
        linear.launch(rows, phase, input, output, scratch, stream)
    }

    /// Input splits write to delta_f32 for attention and dense FFN, and to
    /// each wave's shared_f32 for deferred shared experts. The exchange,
    /// ordered F32 sum and single output transform still consume those planes.
    pub fn launch_target_partial(
        &self, linear: &Hy4NativeLinear<'a>, rows: usize, phase: StepPhase,
        input: Buffer, output: Buffer, stream: *mut c_void,
    ) -> Result<()> {
        if self.try_prefill(linear, rows, phase, input, output, Output::CallerRawF32, stream)? {
            return Ok(());
        }
        let scratch = self.scratch.as_ref().context("Hy4 native core missing scratch")?;
        linear.partial(rows, phase, input, output, scratch, stream)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_prefill(
        &self, linear: &Hy4NativeLinear<'a>, rows: usize, phase: StepPhase,
        input: Buffer, output: Buffer, kind: Output, stream: *mut c_void,
    ) -> Result<bool> {
        if let (StepPhase::Prefill, Some(owner)) = (phase, &self.prefill) {
            let Hy4NativeLinear::Trellis { weights, .. } = linear else {
                bail!("Hy4 prefill projection is not a trellis matrix");
            };
            let dense = matrix(weights, kind).context("Hy4 prefill requires a matching MUL1 H128 projection")?;
            ensure!(rows <= owner.layout().capacity, "Hy4 prefill exceeds the admitted rows");
            if owner.runs(dense, rows) {
                // SAFETY: each rank serializes target launches on its stream. Its
                // weight arena and distinct input, output and owner buffers live
                // until the stream drains, including across wave handoffs.
                unsafe { owner.launch(dense, rows, input, weights, output, stream)? };
                return Ok(true);
            }
            ensure!(owner.precision() == Precision::A16, "Hy4 A8 prefill cannot fall back to the chain");
        }
        Ok(false)
    }

    pub fn inventory(&self, inventory: &mut Inventory<'_>, gpu: usize) -> Result<()> {
        let family = self.tags.family;
        if let Some(owner) = &self.prefill {
            owner.scratch().inventory(inventory, &format!("{family}.target.{gpu}.native_scratch"))?;
        }
        if let Some(scratch) = &self.scratch {
            scratch.allocation_receipts(inventory, &format!("{family}.target.{gpu}.native_scratch"))?;
        }
        match &self.head_scratch {
            Some(Hy4HeadScratch::Legacy(head_scratch)) => {
                head_scratch.allocation_receipts(inventory, &format!("{family}.target.{gpu}.native_head_scratch"))?;
            }
            Some(Hy4HeadScratch::Mul1(head_scratch)) => {
                head_scratch.inventory(inventory, &format!("{family}.target.{gpu}.native_head_scratch"))?;
            }
            None => {}
        }
        Ok(())
    }
}

/// Dequantize an EXL3 `kv_b_proj` (`[local_heads * (nope + v_dim), kv_lora]`) via transient GPU
/// storage into the final absorbed BF16 `[w_uk, w_uv]` views of the target arena.
#[allow(clippy::too_many_arguments)]
pub fn dequant_kv_b_trellis_absorbed_with(
    device: Device<'_>,
    programs: &Programs<'_>,
    checkpoint: &Checkpoint,
    proj: &CoreProjection,
    rank: usize,
    gpus: usize,
    local_heads: usize,
    nope: usize,
    v_dim: usize,
    kv_lora: usize,
    tags: Hy4NativeTags,
    destination: Buffer,
) -> Result<()> {
    let core_layout = CoreWeightLayout::new(proj, TrellisSide::Output, rank, gpus)?;
    let [local_n, local_k] = core_layout.shape;
    ensure!(
        local_k == kv_lora && local_n == local_heads * (nope + v_dim),
        "{}: EXL3 kv_b_proj shard [{local_n}, {local_k}] != expected [{}, {kv_lora}]",
        proj.stem,
        local_heads * (nope + v_dim)
    );
    let dense = DenseLoad::mount(device.library);
    let weights = device.run(|| {
        core_layout.load_recorded_with(device, checkpoint, &dense, std::ptr::null_mut(), |name, bytes| {
            weight_allocation(device, None, name, bytes, ArenaTag::weights(tags.transient_kv_b))
        })
    })?;
    let scratch = ProjectionScratchLayout::new(local_k, local_n, local_k)?;
    decode_to_bf16(device, programs, &weights, &scratch, DecodedOrder::Absorbed { nope, v_dim }, tags, destination)
        .with_context(|| proj.stem.clone())
}

/// How [`decode_to_bf16`] lays out the matrix it decodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodedOrder {
    /// `kv_b_proj` as attention reads it: W_UK of every head, then W_UV of every head.
    Absorbed { nope: usize, v_dim: usize },
    /// Row by row, as a checkpoint stores a matrix.
    Rows,
}

impl DecodedOrder {
    /// Heads, W_UK rows and W_UV rows of a head, for `n` rows. A row-major matrix is one head: W_UK takes its first
    /// row, and W_UV the rest, right behind it.
    fn heads(self, n: usize) -> Result<[usize; 3]> {
        match self {
            Self::Absorbed { nope, v_dim } => {
                let rows = nope + v_dim;
                ensure!(nope > 0 && v_dim > 0 && n >= rows && n % rows == 0, "{n} kv_b rows are not whole heads of {rows}");
                Ok([n / rows, nope, v_dim])
            }
            Self::Rows => {
                ensure!(n > 1, "a matrix of {n} rows");
                Ok([1, 1, n - 1])
            }
        }
    }
}

/// Decode an encoded matrix to BF16 once, on the card: its programs multiply an identity matrix, which gives the
/// transposed matrix, and `order` says how that goes into `destination`. `weights` hold whole rows (no split inputs).
/// Everything but `destination` is free again on return.
pub fn decode_to_bf16(
    device: Device<'_>,
    programs: &Programs<'_>,
    weights: &CoreWeights<'_>,
    scratch: &ProjectionScratchLayout,
    order: DecodedOrder,
    tags: Hy4NativeTags,
    destination: Buffer,
) -> Result<()> {
    let [n, k] = weights.shape;
    let [heads, nope, v_dim] = order.heads(n)?;
    ensure!(weights.side == TrellisSide::Output, "a matrix with split inputs cannot be decoded alone");
    ensure!(
        destination.device_id == device.id && destination.bytes == k * n * 2,
        "a decoded [{n}, {k}] BF16 matrix does not fill {} bytes on device {}",
        destination.bytes,
        destination.device_id
    );
    let projection = device.run(|| {
        Projection::load_geometry_bits(programs, k, n, 1, weights.width(), codebook(weights), k, TrellisDType::Bf16)
    })?;
    let scratch = Hy4NativeScratch::allocate_with(device, tags, Some(scratch), None)?;

    // Upload [k, k] BF16 identity matrix I; local(I) produces Y = I @ W^T = W^T [k, n].
    let one_bf16: u16 = 0x3F80;
    let mut eye_bytes = vec![0u8; k * k * 2];
    for i in 0..k {
        let off = (i * k + i) * 2;
        eye_bytes[off..off + 2].copy_from_slice(&one_bf16.to_le_bytes());
    }
    let eye = Allocation::new(device, eye_bytes.len(), Tag::workspace(tags.transient_eye))?;
    let out = Allocation::new(device, k * n * 2, Tag::workspace(tags.transient_kv_b_out))?;
    let stream = Stream::new(device)?;
    let submitted = device.run(|| {
        device.library.copy_h2d(eye.buffer, &eye_bytes)?;
        projection.local_prefill(k, eye.buffer, weights, scratch.scratch.as_ref().unwrap(), out.buffer, stream.raw)?;
        // SAFETY: W^T is produced on this stream; the disjoint UK/UV views
        // exhaust the validated destination and the stream drains before return.
        unsafe {
            device.library.load_kvb_absorb_transposed(
                out.buffer.ptr,
                destination.ptr,
                destination.ptr.wrapping_byte_add(heads * k * nope * 2),
                heads,
                nope,
                v_dim,
                k,
                stream.raw,
            )
        }
    });
    stream.drain_or_abort("Hy4 load-time BF16 decode");
    submitted
}
