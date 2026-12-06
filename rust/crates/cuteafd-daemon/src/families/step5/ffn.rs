//! Admitted post-attention dense FFN owner used by target and MTP serving blocks.
use crate::shared::memory::weight_arena::DeviceWeightArena;
use super::scratch::{self, Arena, Plane};
use super::weights::load_operand;
use crate::shared::memory::device::{Allocation, Device, Stream};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{DType, FfnActivation};
use super::live_rows::LiveProgram;
use cuteafd_ffi::programs::{Programs, Scalar};
use cuteafd_loader::plan::{
    checkpoint::Checkpoint,
    families::step5::{Config, coordinator::{LayerContract, RankWeightLayout, WeightOperand}},
};

const HIDDEN: usize = 4096;
const DENSE: usize = 13824;

fn native_stage_pointers(
    stage: usize,
    planes: &[*mut std::ffi::c_void],
    weights: &[*mut std::ffi::c_void],
    gate: *mut std::ffi::c_void,
    up: *mut std::ffi::c_void,
) -> Vec<*mut std::ffi::c_void> {
    // Native gate/up/down live outside the legacy weight list, which holds only norm.
    match stage {
        0 => vec![planes[0], weights[0], weights[0], weights[0], weights[0], weights[0], planes[1]],
        1 | 3 => Vec::new(),
        2 => vec![gate, up, planes[3]],
        4 => vec![planes[0], planes[4], planes[5]],
        _ => unreachable!("validated dense stage"),
    }
}

#[derive(Debug, Clone)]
struct Admission {
    rows: usize,
    /// Rows of every in-flight unit held by the live planes (`span >= rows`).
    span: usize,
    planes: [usize; 6],
    bytes: u64,
}

impl Admission {
    fn new(
        rows: usize,
        weights: &[&WeightOperand],
        available: u64,
        reservations: &[u64],
    ) -> Result<Self> {
        ensure!(
            rows > 0 && rows <= 4096,
            "Step-5 dense row capacity must be 1..=4096"
        );
        let planes = cuteafd_loader::plan::families::step5::native::dense_planes(rows)?;
        let mut bytes = planes.iter().try_fold(0u64, |n, &v| n.checked_add(v as u64))
            .context("dense workspace overflow")?;
        for weight in weights {
            bytes = bytes
                .checked_add(weight.allocation_bytes)
                .context("dense weight admission overflow")?;
        }
        let total = reservations
            .iter()
            .try_fold(bytes, |n, v| n.checked_add(*v))
            .context("dense reservation overflow")?;
        ensure!(
            total <= available,
            "Step-5 dense chain and reservations need {total} bytes, available {available}"
        );
        Ok(Self {
            rows,
            span: rows,
            planes,
            bytes,
        })
    }
}

struct DenseWeights<'a> {
    weights: Vec<Allocation<'a>>,
    programs: Vec<LiveProgram<'a>>,
    epsilon: f32,
    /// EXL3 gate, up, down; programs are then [norm, split activation, residual].
    native: Option<[super::native::NativeLinear<'a>; 3]>,
}

pub(super) struct DenseFfn<'a> {
    // Fields drop in declaration order: drain before storage or programs retire.
    stream: std::rc::Rc<crate::shared::memory::StandaloneStream<'a>>,
    planes: Vec<Plane<'a>>,
    /// The rank's serialized native projection scratch (native FFNs only).
    native_scratch: Option<std::rc::Rc<super::native::NativeScratch<'a>>>,
    admission: Admission,
    immutable: std::rc::Rc<DenseWeights<'a>>,
    /// Row offset of the selected prefill unit inside the live planes.
    unit: std::cell::Cell<usize>,
}

pub(super) struct DensePlan {
    layout: RankWeightLayout,
    weights: Vec<WeightOperand>,
    admission: Admission,
    activation: String,
    epsilon: f32,
    /// Native gate/up/down `.weight` names when the checkpoint stores them EXL3.
    native: Option<[String; 3]>,
    layer: usize,
}

impl DensePlan {
    pub fn bytes(&self) -> u64 {
        self.admission.bytes
    }

    pub fn workspace_bytes(&self) -> u64 {
        cuteafd_loader::plan::families::step5::native::plane_bytes(&self.admission.planes).expect("admitted planes")
    }

    /// Live planes hold `span` rows (every in-flight unit); scratch holds one.
    pub(super) fn with_span(mut self, span: usize) -> Result<Self> {
        ensure!(span >= self.admission.rows, "Step-5 dense span smaller than unit capacity");
        let live = cuteafd_loader::plan::families::step5::native::dense_planes(span)?;
        for plane in 0..6 {
            if cuteafd_loader::plan::families::step5::native::dense_live(plane) {
                self.admission.planes[plane] = live[plane];
            }
        }
        self.admission.span = span;
        Ok(self)
    }

    pub fn prepare(
        programs: &Programs<'_>,
        checkpoint: &Checkpoint,
        layer: usize,
        rows: usize,
        available: u64,
        reservations: &[u64],
    ) -> Result<Self> {
        Self::prepare_layout(programs, checkpoint, layer, rows, available, reservations,
            RankWeightLayout::from_checkpoint(checkpoint, 0, 1)?)
    }

    pub fn for_execution(
        programs: &Programs<'_>,
        checkpoint: &Checkpoint,
        layer: usize,
        rows: usize,
        available: u64,
        reservations: &[u64],
        rank: usize,
        ownership: &cuteafd_loader::plan::families::step5::ownership::ExecutionOwnership,
        _contract: &cuteafd_loader::plan::families::step5::coordinator::CoordinatorContract, layout: &RankWeightLayout,
    ) -> Result<Self> {
        ensure!(ownership.layer(layer, rank)?.ffn, "Step-5 dense FFN is not owned by rank {rank}");
        Self::prepare_layout(programs, checkpoint, layer, rows, available, reservations,
            layout.clone())
    }

    pub(super) fn for_mtp_stage(
        programs: &Programs<'_>, checkpoint: &Checkpoint, stage: usize, rows: usize,
        available: u64, reservations: &[u64], contract: &cuteafd_loader::plan::families::step5::coordinator::CoordinatorContract,
    ) -> Result<Self> {
        let layout = RankWeightLayout::mtp_stage_from_contract(checkpoint, contract, stage)?;
        let cfg = Config::parse(checkpoint)?;
        Self::prepare_layout(programs, checkpoint, cfg.layers + stage, rows, available,
            reservations, layout)
    }

    fn prepare_layout(
        programs: &Programs<'_>,
        checkpoint: &Checkpoint,
        layer: usize,
        rows: usize,
        available: u64,
        reservations: &[u64],
        layout: RankWeightLayout,
    ) -> Result<Self> {
        let cfg = Config::parse(checkpoint)?;
        let layer_contract = LayerContract::from_config(&cfg, layer)?;
        let Some(FfnActivation::SiluPostClampFp32Product { limit }) =
            layer_contract.dense_activation
        else {
            anyhow::bail!("Step-5 dense chain requires a dense layer");
        };
        ensure!(
            limit == 7.0 || limit == 10.0,
            "unsupported Step-5 dense clamp {limit}"
        );
        let native_names = ["gate", "up", "down"].map(|p| format!("model.layers.{layer}.mlp.{p}_proj.weight"));
        let native = native_names.iter().all(|name| layout.native_projection(name));
        ensure!(native || native_names.iter().all(|name| !layout.native_projection(name)),
            "Step-5 layer {layer} dense FFN mixes native and BF16 operands");
        if native {
            return Self::prepare_native(programs, checkpoint, layer, rows, available, reservations, layout,
                limit, native_names, cfg.norm_eps);
        }
        // Each admitted owner executes a whole native FFN; no collective is implied.
        let names = [
            format!("model.layers.{layer}.post_attention_layernorm.weight"),
            format!("model.layers.{layer}.mlp.gate_up_proj.weight"),
            format!("model.layers.{layer}.mlp.down_proj.weight"),
        ];
        let weights = names
            .iter()
            .map(|name| {
                layout
                    .operands
                    .iter()
                    .find(|w| &w.name == name)
                    .context("dense operand missing")
            })
            .collect::<Result<Vec<_>>>()?;
        for (weight, (dtype, shape)) in weights.iter().zip([
            (DType::F32, vec![HIDDEN]),
            (DType::Bf16, vec![2 * DENSE, HIDDEN]),
            (DType::Bf16, vec![HIDDEN, DENSE]),
        ]) {
            ensure!(
                weight.dtype == dtype && weight.shape == shape,
                "Step-5 dense operand shape/dtype mismatch"
            );
        }
        let admission = Admission::new(rows, &weights, available, reservations)?;
        let activation = format!("step5_post_silu_w13824_c{}", limit as u32);
        let definitions: [(&str, &[&str], &[u8]); 5] = [
            (
                "step5_hidden_norm",
                &["x", "weight", "bias", "cos", "sin", "positions", "out"],
                b"if",
            ),
            ("step5_dense_gate_up", &["x", "w", "out"], b"i"),
            (&activation, &["gate_up", "out"], b"i"),
            ("step5_dense_down", &["x", "w", "out"], b"i"),
            ("step5_residual_bf16", &["residual", "delta", "out"], b"i"),
        ];
        // Validate the complete ABI before loading any module or allocating any plane.
        for (name, pointers, scalars) in definitions {
            let spec = programs.spec(name)?;
            ensure!(
                spec.pointers == pointers
                    && spec.scalar_kinds == scalars
                    && spec.capacity_rows as usize >= rows
                    && spec.scratch.is_empty(),
                "{name}: dense ABI/capacity mismatch"
            );
        }
        let norm = &programs.spec("step5_hidden_norm")?.geometry;
        ensure!(
            norm["width"] == HIDDEN
                && norm["heads"] == 1
                && norm["zero_centered"] == true
                && norm["bias"] == false
                && norm["subtract_mean"] == false
                && norm["rotary"] == 0
                && norm["epsilon"] == "runtime_float32",
            "dense norm geometry mismatch"
        );
        for (name, width, outputs) in [
            ("step5_dense_gate_up", HIDDEN, 2 * DENSE),
            ("step5_dense_down", DENSE, HIDDEN),
        ] {
            let spec = &programs.spec(name)?.geometry;
            ensure!(
                spec["width"] == width
                    && spec["outputs"] == outputs
                    && spec["output_dtype"] == "torch.bfloat16"
                    && spec["skinny_rows"] == 0,
                "{name}: dense projection geometry mismatch"
            );
        }
        let post = &programs.spec(&activation)?.geometry;
        ensure!(
            post["width"] == DENSE
                && post["limit"].as_f64() == Some(limit as f64)
                && programs.spec("step5_residual_bf16")?.geometry["width"] == HIDDEN,
            "dense pointwise geometry mismatch"
        );
        let weights = weights.into_iter().cloned().collect();
        Ok(Self {
            layout,
            weights,
            admission,
            activation,
            epsilon: cfg.norm_eps,
            native: None,
            layer,
        })
    }

    /// EXL3 gate/up/down: the same planes, one compressed projection per
    /// stage and the split post-SiLU clamp over separately stored gate/up rows.
    #[allow(clippy::too_many_arguments)]
    fn prepare_native(programs: &Programs<'_>, checkpoint: &Checkpoint, layer: usize, rows: usize,
        available: u64, reservations: &[u64], layout: RankWeightLayout, limit: f32,
        names: [String; 3], epsilon: f32) -> Result<Self> {
        let _ = checkpoint;
        let norm = layout.operands.iter().find(|w| w.name == format!("model.layers.{layer}.post_attention_layernorm.weight"))
            .context("dense norm operand missing")?.clone();
        ensure!(norm.dtype == DType::F32 && norm.shape == [HIDDEN], "Step-5 dense norm shape/dtype");
        for (name, shape) in names.iter().zip([[DENSE, HIDDEN], [DENSE, HIDDEN], [HIDDEN, DENSE]]) {
            let actual=layout.projection_shape(name).context("native dense shape")?;
            ensure!(actual == shape, "{name}: native dense FFN must be whole [N,K]={shape:?}");
        }
        let mut admission = Admission::new(rows, &[&norm], available, reservations)?;
        // Native weights are compressed; count their exact resident bytes.
        admission.bytes = names.iter().try_fold(admission.bytes, |n, name| n.checked_add(layout.projection_bytes(name).unwrap()))
            .context("dense native admission overflow")?;
        let activation = format!("step5_post_silu_split_w13824_c{}", limit as u32);
        let spec = programs.spec(&activation)?;
        ensure!(spec.pointers == ["gate", "up", "out"] && spec.scalar_kinds == b"i"
            && spec.capacity_rows as usize >= rows && spec.scratch.is_empty()
            && spec.geometry["width"] == DENSE && spec.geometry["limit"].as_f64() == Some(limit as f64),
            "{activation}: split post-SiLU ABI/geometry");
        for name in ["step5_hidden_norm", "step5_residual_bf16"] {
            ensure!(programs.spec(name)?.capacity_rows as usize >= rows, "{name}: dense capacity");
        }
        Ok(Self { layout, weights: vec![norm], admission, activation, epsilon,
            native: Some(names), layer })
    }
}

impl<'a> DenseFfn<'a> {
    pub(super) fn workspace_bytes(&self) -> u64 {
        cuteafd_loader::plan::families::step5::native::plane_bytes(&self.admission.planes).expect("admitted planes")
    }


    pub fn load(
        device: Device<'a>,
        programs: &'a Programs<'a>,
        checkpoint: &'a Checkpoint,
        layer: usize,
        rows: usize,
        available: u64,
        reservations: &[u64],
    ) -> Result<Self> {
        Self::load_plan(
            device,
            programs,
            checkpoint,
            DensePlan::prepare(programs, checkpoint, layer, rows, available, reservations)?,
        )
    }

    pub(super) fn inventory(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        prefix: &str) -> Result<()> {
        let weights = &self.immutable;
        let native = weights.native.iter().flatten().collect::<Vec<_>>();
        super::native::inventory_owner(inventory, prefix, weights.weights.iter().map(Some), &native)
    }

    pub fn load_plan(
        device: Device<'a>,
        programs: &'a Programs<'a>,
        checkpoint: &'a Checkpoint,
        plan: DensePlan,
    ) -> Result<Self> {
        Self::load_plan_in(device, programs, checkpoint, plan, None)
    }

    pub(super) fn load_plan_in(
        device: Device<'a>,
        programs: &'a Programs<'a>,
        checkpoint: &'a Checkpoint,
        plan: DensePlan,
        arena: Option<(&Arena<'a>, usize)>,
    ) -> Result<Self> {
        Self::load_plan_shared(device, programs, checkpoint, plan, arena, None, None)
    }

    /// `native_scratch` is the rank's shared projection scratch; a native FFN
    /// without one (standalone diagnostics) allocates its own at admitted rows.
    pub(super) fn load_plan_shared(
        device: Device<'a>,
        programs: &'a Programs<'a>,
        checkpoint: &'a Checkpoint,
        plan: DensePlan,
        arena: Option<(&Arena<'a>, usize)>,
        native_scratch: Option<std::rc::Rc<super::native::NativeScratch<'a>>>,
        weights_arena: Option<&DeviceWeightArena<'a>>,
    ) -> Result<Self> {
        let DensePlan {
            layout,
            weights,
            admission,
            activation,
            epsilon,
            native,
            layer,
        } = plan;
        if let Some(names) = native {
            let definitions: [(&str, &[&str], &[u8]); 3] = [
                ("step5_hidden_norm", &["x", "weight", "bias", "cos", "sin", "positions", "out"], b"if"),
                (&activation, &["gate", "up", "out"], b"i"),
                ("step5_residual_bf16", &["residual", "delta", "out"], b"i"),
            ];
            let resolved = definitions.iter()
                .map(|(name, pointers, _)| device.run(|| LiveProgram::load(programs, name, pointers)))
                .collect::<Result<Vec<_>>>()?;
            let mut core = super::native::NativeLayer::load(device, programs, checkpoint, &layout, admission.rows,
                |name| names.iter().any(|n| n == name), weights_arena)?;
            let scratch = match native_scratch {
                Some(scratch) => scratch,
                None => std::rc::Rc::new(super::native::NativeScratch::allocate(device,
                    &core.scratch_layout(admission.rows)?.context("native dense scratch")?, if layer >= Config::parse(checkpoint)?.layers { crate::shared::memory::Tag::drafter_workspace("step5/mtp-dense-projection") } else { crate::shared::memory::Tag::workspace("step5/dense-projection") })?),
            };
            ensure!(scratch.scratch.rows >= admission.rows, "Step-5 native dense scratch rows");
            let take = |core: &mut super::native::NativeLayer<'a>, name: &str| -> Result<super::native::NativeLinear<'a>> {
                std::rc::Rc::try_unwrap(core.linears.remove(name).context("native dense operand")?)
                    .map_err(|_| anyhow::anyhow!("native dense operand shared"))
            };
            let linears = [take(&mut core, &names[0])?, take(&mut core, &names[1])?, take(&mut core, &names[2])?];
            let loaded = weights.into_iter().map(|w| load_operand(device, checkpoint, &layout, &w, weights_arena))
                .collect::<Result<Vec<_>>>()?;
            let mut owner = Self::workspace(device, admission, std::rc::Rc::new(DenseWeights {
                weights: loaded, programs: resolved, epsilon, native: Some(linears),
            }), arena)?;
            owner.native_scratch = Some(scratch);
            return Ok(owner);
        }
        let definitions: [(&str, &[&str], &[u8]); 5] = [
            (
                "step5_hidden_norm",
                &["x", "weight", "bias", "cos", "sin", "positions", "out"],
                b"if",
            ),
            ("step5_dense_gate_up", &["x", "w", "out"], b"i"),
            (&activation, &["gate_up", "out"], b"i"),
            ("step5_dense_down", &["x", "w", "out"], b"i"),
            ("step5_residual_bf16", &["residual", "delta", "out"], b"i"),
        ];
        let resolved = definitions
            .iter()
            .map(|(name, pointers, _)| device.run(|| LiveProgram::load(programs, name, pointers)))
            .collect::<Result<Vec<_>>>()?;
        let loaded = weights
            .into_iter()
            .map(|w| load_operand(device, checkpoint, &layout, &w, weights_arena))
            .collect::<Result<Vec<_>>>()?;
        Self::workspace(device, admission, std::rc::Rc::new(DenseWeights {
            weights: loaded, programs: resolved, epsilon, native: None,
        }), arena)
    }

    pub(super) fn share_standalone(&mut self, stream: std::rc::Rc<crate::shared::memory::StandaloneStream<'a>>) {
        self.stream = stream;
    }

    /// The caller admits all lanes together before creating any workspace.
    pub(super) fn new_lane(&self) -> Result<Self> {
        let mut lane = Self::workspace(self.stream.device, self.admission.clone(), self.immutable.clone(), None)?;
        // A private lane owns private native scratch: lanes may run concurrently.
        if let Some(shared) = &self.native_scratch {
            lane.native_scratch = Some(shared.sibling(self.stream.device)?);
        }
        Ok(lane)
    }

    fn workspace(device: Device<'a>, admission: Admission,
        immutable: std::rc::Rc<DenseWeights<'a>>, arena: Option<(&Arena<'a>, usize)>) -> Result<Self> {
        let _scope = cuteafd_ffi::memory_ledger::scope("workspace/step5-dense");
        let spans = cuteafd_loader::plan::families::step5::native::dense_layout(admission.rows, admission.span)?;
        ensure!(spans.iter().zip(&admission.planes).all(|(span, &bytes)| span.1 == bytes),
            "Step-5 dense region layout differs from admission");
        let planes = scratch::region_planes(device, &spans, arena,
            crate::shared::memory::Tag::workspace("step5/dense-scratch"))?;
        let stream = scratch::standalone(device, arena);
        Ok(Self { stream, planes, native_scratch: None, admission, immutable, unit: std::cell::Cell::new(0) })
    }

    pub fn enqueue(&mut self, rows: usize) -> Result<()> {
        ensure!(
            rows > 0 && rows <= self.admission.rows,
            "dense live rows exceed admitted capacity"
        );
        for stage in 0..5 {
            self.enqueue_stage(stage, rows)?;
        }
        Ok(())
    }

    pub fn validate_live_weights(&self, device: Device<'_>) -> Result<()> {
        super::weights::validate_live_weights(device.id, &self.immutable.weights)
    }

    /// Twins a bucketed dense section up to `rows` lacks, and its programs' route edges.
    pub(super) fn live_audit(&self, rows: usize, missing: &mut Vec<String>, edges: &mut Vec<usize>) {
        super::live_rows::audit(&self.immutable.programs, rows, missing, edges);
        for linear in self.immutable.native.iter().flatten() {
            missing.extend(linear.missing_live(rows));
        }
    }

    pub(super) fn decode_route_thresholds(&self, max_rows: usize) -> Result<Vec<usize>> {
        let Some(native) = &self.immutable.native else { return Ok(Vec::new()); };
        let mut edges = Vec::new();
        for linear in native {
            edges.extend(linear.decode_route_thresholds(max_rows)?);
        }
        edges.sort_unstable();
        edges.dedup();
        Ok(edges)
    }

    /// Live planes (INPUT, OUTPUT) are viewed at the selected unit's rows.
    fn plane(&self, index: usize) -> cuteafd_ffi::CuteafdDeviceBuffer {
        let buffer = self.planes[index].buffer;
        if !cuteafd_loader::plan::families::step5::native::dense_live(index) { return buffer; }
        let offset = self.unit.get() * (buffer.bytes / self.admission.span);
        cuteafd_ffi::CuteafdDeviceBuffer { ptr: buffer.ptr.wrapping_byte_add(offset), bytes: buffer.bytes - offset, ..buffer }
    }

    /// Selects a prefill unit's rows of the live planes; whole steps use row 0.
    pub(super) fn select_unit(&self, start: usize, rows: usize) -> Result<()> {
        ensure!(start.checked_add(rows).is_some_and(|end| end <= self.admission.span) && rows <= self.admission.rows,
            "Step-5 dense unit rows outside admitted span");
        self.unit.set(start);
        Ok(())
    }

    pub fn input(&self) -> cuteafd_ffi::CuteafdDeviceBuffer {
        self.plane(0)
    }
    pub fn output(&self) -> cuteafd_ffi::CuteafdDeviceBuffer {
        self.plane(5)
    }

    pub(super) fn diagnostic_planes(&self) -> [(cuteafd_ffi::CuteafdDeviceBuffer, bool); 4] {
        [0, 1, 4, 5].map(|i| (self.planes[i].buffer, matches!(i, 1 | 4)))
    }

    // The containing layer owns this stream ahead of the FFN fields and drains
    // it before releasing us. Standalone callers keep using the owned stream.
    pub fn enqueue_on(&self, rows: usize, stream: &Stream<'a>) -> Result<()> {
        self.enqueue_range_on(0, rows, stream)
    }

    pub fn enqueue_range_on(&self, start: usize, rows: usize, stream: &Stream<'a>) -> Result<()> {
        ensure!(
            stream.device.id == self.stream.device.id,
            "dense stream device mismatch"
        );
        for stage in 0..5 {
            self.stage_range_on(stage, start, rows, stream)?;
        }
        Ok(())
    }

    fn enqueue_stage(&self, stage: usize, rows: usize) -> Result<()> {
        self.stage_on(stage, rows, self.stream.get()?)
    }

    fn stage_on(&self, stage: usize, rows: usize, stream: &Stream<'a>) -> Result<()> {
        self.stage_range_on(stage, 0, rows, stream)
    }

    fn stage_range_on(
        &self,
        stage: usize,
        start: usize,
        rows: usize,
        stream: &Stream<'a>,
    ) -> Result<()> {
        ensure!(
            stage < 5
                && rows > 0
                && start
                    .checked_add(rows)
                    .is_some_and(|end| end <= self.admission.rows),
            "dense stage/capacity mismatch"
        );
        let p = (0..6).map(|index| self.plane(index))
            .zip([
                HIDDEN * 4,
                HIDDEN * 2,
                2 * DENSE * 2,
                DENSE * 2,
                HIDDEN * 2,
                HIDDEN * 4,
            ])
            .map(|(a, stride)| a.ptr.wrapping_byte_add(start * stride))
            .collect::<Vec<_>>();
        let w = self
            .immutable
            .weights
            .iter()
            .map(|a| a.buffer.ptr)
            .collect::<Vec<_>>();
        if let Some(native) = &self.immutable.native {
            // Stages: norm, gate|up (native, two row blocks of GATE_UP), split
            // activation, down (native), residual. Planes and strides are unchanged.
            let scratch = &self.native_scratch.as_ref().context("native dense scratch")?.scratch;
            let plane = |index: usize, width: usize| -> cuteafd_ffi::CuteafdDeviceBuffer {
                let base = self.plane(index);
                cuteafd_ffi::CuteafdDeviceBuffer { ptr: base.ptr.wrapping_byte_add(start * width),
                    bytes: rows * width, ..base }
            };
            let gate = plane(2, 2 * DENSE * 2);
            let up = cuteafd_ffi::CuteafdDeviceBuffer { ptr: gate.ptr.wrapping_byte_add(rows * DENSE * 2),
                bytes: rows * DENSE * 2, ..gate };
            let gate = cuteafd_ffi::CuteafdDeviceBuffer { bytes: rows * DENSE * 2, ..gate };
            let pointers = native_stage_pointers(stage, &p, &w, gate.ptr, up.ptr);
            return self.stream.device.run(|| {
                let scalars = [Scalar::I32(rows as i32)];
                match stage {
                    0 => unsafe {
                        // SAFETY: admitted same-device planes retained beyond the drain.
                        self.immutable.programs[0].launch(&pointers, &[scalars[0], Scalar::F32(self.immutable.epsilon)], stream.raw)
                    },
                    1 => {
                        native[0].launch(rows, plane(1, HIDDEN * 2), gate, scratch, stream.raw)?;
                        native[1].launch(rows, plane(1, HIDDEN * 2), up, scratch, stream.raw)
                    }
                    // SAFETY: as above; gate/up are disjoint row blocks of the GATE_UP plane.
                    2 => unsafe { self.immutable.programs[1].launch(&pointers, &scalars, stream.raw) },
                    3 => native[2].launch(rows, plane(3, DENSE * 2), plane(4, HIDDEN * 2), scratch, stream.raw),
                    // SAFETY: as above.
                    _ => unsafe { self.immutable.programs[2].launch(&pointers, &scalars, stream.raw) },
                }
            });
        }
        let pointers = [
            vec![p[0], w[0], w[0], w[0], w[0], w[0], p[1]],
            vec![p[1], w[1], p[2]],
            vec![p[2], p[3]],
            vec![p[3], w[2], p[4]],
            vec![p[0], p[4], p[5]],
        ];
        self.stream.device.run(|| {
            let mut scalars = vec![Scalar::I32(rows as i32)];
            if stage == 0 {
                scalars.push(Scalar::F32(self.immutable.epsilon));
            }
            // SAFETY: all buffers are admitted, owned on this device, and retained
            // beyond the stream drain. Ignored nonrotary norm operands are never read.
            unsafe {
                self.immutable.programs[stage].launch(&pointers[stage], &scalars, stream.raw)?;
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_dense_stage_selection_needs_only_norm_weight() {
        let mut storage = [0u8; 9];
        let p = (0..6).map(|i| storage.as_mut_ptr().wrapping_add(i).cast())
            .collect::<Vec<_>>();
        let norm = storage.as_mut_ptr().wrapping_add(6).cast();
        let gate = storage.as_mut_ptr().wrapping_add(7).cast();
        let up = storage.as_mut_ptr().wrapping_add(8).cast();
        // EXL3 keeps norm here; gate/up/down are owned by NativeLinear instead.
        let weights = [norm];
        let expected = [
            vec![p[0], norm, norm, norm, norm, norm, p[1]],
            vec![],
            vec![gate, up, p[3]],
            vec![],
            vec![p[0], p[4], p[5]],
        ];
        for (stage, expected) in expected.iter().enumerate() {
            assert_eq!(&native_stage_pointers(stage, &p, &weights, gate, up), expected);
        }
    }

    #[test]
    fn dense_admission_charges_capacity_and_allocator_floors() -> Result<()> {
        let plan = Admission::new(1, &[], u64::MAX, &[])?;
        assert_eq!(plan.bytes, (HIDDEN * 12 + DENSE * 6) as u64);
        assert!(Admission::new(0, &[], u64::MAX, &[]).is_err());
        assert!(Admission::new(4097, &[], u64::MAX, &[]).is_err());
        assert!(Admission::new(1, &[], plan.bytes - 1, &[]).is_err());
        assert!(Admission::new(1, &[], plan.bytes, &[1]).is_err());
        assert!(Admission::new(1, &[], u64::MAX, &[u64::MAX]).is_err());
        Ok(())
    }

    fn fixture(root: &std::path::Path, manifest: &serde_json::Value, key: &str) -> Result<Vec<u8>> {
        use sha2::{Digest, Sha256};
        let entry = &manifest["files"][key];
        let bytes = std::fs::read(root.join(format!("{key}.bin")))?;
        ensure!(
            entry["bytes"].as_u64() == Some(bytes.len() as u64)
                && entry["sha256"].as_str()
                    == Some(format!("{:x}", Sha256::digest(&bytes)).as_str()),
            "fixture identity mismatch: {key}"
        );
        Ok(bytes)
    }

    fn values(bytes: &[u8], f32: bool) -> Result<Vec<f64>> {
        ensure!(
            bytes.len() % if f32 { 4 } else { 2 } == 0,
            "incomplete fixture value"
        );
        let values = if f32 {
            bytes
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap()) as f64)
                .collect::<Vec<_>>()
        } else {
            bytes
                .chunks_exact(2)
                .map(|v| {
                    f32::from_bits(u32::from(u16::from_le_bytes(v.try_into().unwrap())) << 16)
                        as f64
                })
                .collect::<Vec<_>>()
        };
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "nonfinite native/fixture output"
        );
        Ok(values)
    }

    #[test]
    #[ignore = "requires sealed native library, pinned real-weight component fixtures and CUDA"]
    fn native_dense_ffn_official_boundaries_and_graph_replay() -> Result<()> {
        native_dense_components(&[0])
    }

    #[test]
    #[ignore = "requires pinned dense layer-1/2 fixtures, sealed native library and CUDA"]
    fn native_dense_layers1_2_boundaries_and_graph_replay() -> Result<()> {
        native_dense_components(&[1, 2])
    }

    impl DenseFfn<'_> {
        pub(crate) fn qualify_saved_boundaries(
            &self,
            root: &std::path::Path,
            manifest: &serde_json::Value,
            rows: usize,
        ) -> Result<()> {
            let load = |name: &str| fixture(root, manifest, &format!("r{rows}_{name}"));
            let read = |plane: usize, bytes: usize| -> Result<Vec<u8>> {
                let mut output = vec![0; bytes];
                self.stream.device.run(|| {
                    self.stream
                        .device
                        .library
                        .copy_d2h_quiescent(&mut output, self.planes[plane].buffer)
                })?;
                Ok(output)
            };
            for (plane, name, width, size) in [
                (1, "ffn_norm", HIDDEN, 2),
                (2, "gate_up", 2 * DENSE, 2),
                (3, "activation", DENSE, 2),
                (4, "down", HIDDEN, 2),
                (5, "output", HIDDEN, 4),
            ] {
                let actual = read(plane, rows * width * size)?;
                let expected = load(name)?;
                let a = values(&actual, size == 4)?;
                let b = values(&expected, size == 4)?;
                let rel = (a.iter().zip(&b).map(|(a, b)| (a - b).powi(2)).sum::<f64>()
                    / b.iter().map(|v| v * v).sum::<f64>())
                .sqrt();
                eprintln!("layer91 chained boundary={name} rel_l2={rel:.12e}");
                ensure!(rel < 0.03, "layer91 chained boundary {name}");
            }
            self.stream.device.run(|| {
                self.stream
                    .device
                    .library
                    .copy_h2d(self.input(), &load("post")?)
            })?;
            for (stage, input, name, plane) in [
                (0, "post", "ffn_norm", 0),
                (1, "ffn_norm", "gate_up", 1),
                (2, "gate_up", "activation", 2),
                (3, "activation", "down", 3),
                (4, "down", "output", 4),
            ] {
                self.stream.device.run(|| {
                    self.stream
                        .device
                        .library
                        .copy_h2d(self.planes[plane].buffer, &load(input)?)
                })?;
                self.enqueue_stage(stage, rows)?;
                self.stream.drain()?;
                let official = load(name)?;
                let actual = read(stage + 1, official.len())?;
                if stage == 0 {
                    super::super::norm_accuracy::check(
                        &actual,
                        &official,
                        &load("ffn_norm_fp64")?,
                        HIDDEN,
                    )?;
                } else if matches!(stage, 2 | 4) {
                    ensure!(actual == official, "layer91 isolated pointwise {name}");
                } else {
                    let reference = load(&format!("{name}_fp64"))?;
                    let reference = reference
                        .chunks_exact(8)
                        .map(|v| f64::from_le_bytes(v.try_into().unwrap()))
                        .collect::<Vec<_>>();
                    let error = |bytes: &[u8]| -> Result<f64> {
                        Ok(values(bytes, false)?
                            .iter()
                            .zip(&reference)
                            .map(|(a, b)| (a - b).powi(2))
                            .sum::<f64>())
                    };
                    let native = error(&actual)?;
                    let baseline = error(&official)?;
                    eprintln!(
                        "layer91 isolated projection={name} FP64_error_ratio={}",
                        (native / baseline).sqrt()
                    );
                    ensure!(
                        native <= baseline * 1.01f64.powi(2),
                        "layer91 projection FP64 bar {name}"
                    );
                    let width = if stage == 1 { 2 * DENSE } else { HIDDEN };
                    let actual = values(&actual, false)?;
                    let official = values(&official, false)?;
                    for (row, ((a, b), r)) in actual.chunks_exact(width)
                        .zip(official.chunks_exact(width)).zip(reference.chunks_exact(width)).enumerate() {
                        let error = |v: &[f64]| v.iter().zip(r).map(|(v, r)| (v-r).powi(2)).sum::<f64>();
                        ensure!(error(a) <= error(b) * 1.01f64.powi(2),
                            "layer91 projection per-row FP64 bar {name}, row {row}");
                    }
                }
            }
            Ok(())
        }
    }

    fn native_dense_components(layers: &[usize]) -> Result<()> {
        // SAFETY: this explicit GPU qualification supplies a sealed native library.
        let library =
            unsafe { cuteafd_ffi::NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let device = crate::shared::memory::device::cache_test_device(&library)?;
        let programs = library
            .programs()?
            .with_manifest(std::path::Path::new(&std::env::var(
                "CUTEAFD_PROGRAM_MANIFEST",
            )?))?;
        let checkpoint =
            Checkpoint::open(std::path::Path::new(&std::env::var("CUTEAFD_SNAPSHOT")?))?;
        let planes = cuteafd_loader::plan::families::step5::native::dense_planes(128)?;
        let bytes = cuteafd_loader::plan::families::step5::native::plane_bytes(&planes)?;
        let arena = Arena::new(device, usize::try_from(bytes)?, crate::shared::memory::TEST)?;
        for &layer in layers {
            native_dense_component(device, &programs, &checkpoint, &arena, layer)?;
        }
        Ok(())
    }

    fn native_dense_component<'a>(device: Device<'a>, programs: &'a Programs<'a>,
        checkpoint: &'a Checkpoint, arena: &Arena<'a>, layer: usize) -> Result<()> {
        let library = device.library;
        let mut root = std::path::PathBuf::from(std::env::var("CUTEAFD_STEP5_FFN_FIXTURE_DIR")?);
        if layer > 0 {
            root.push(format!("layer{layer}"));
        }
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("manifest.json"))?)?;
        ensure!(
            manifest["schema"] == 1
                && manifest["seed"] == 274
                && manifest["layer"] == layer
                && manifest["checkpoint"] == "stepfun-ai/Step-5-Preview-BF16"
                && manifest["revision"] == "7734b7ffac118d70d8398bfa3eb0fab007eb45b1"
                && manifest["rows"] == serde_json::json!([1, 7, 128]),
            "unsupported dense fixture identity"
        );
        ensure!(
            checkpoint.snapshot.file_name().and_then(|v| v.to_str())
                == manifest["revision"].as_str(),
            "native checkpoint revision differs from fixture"
        );
        let plan = DensePlan::prepare(programs, checkpoint, layer, 128, u64::MAX, &[])?;
        let mut chain = DenseFfn::load_plan_in(device, programs, checkpoint, plan, Some((arena, 0)))?;
        assert!(std::rc::Rc::ptr_eq(&chain.stream, &arena.standalone()));
        ensure!(
            manifest["epsilon"].as_f64().map(|v| v as f32) == Some(chain.immutable.epsilon),
            "fixture epsilon differs"
        );
        let lane = chain.new_lane()?;
        ensure!(std::rc::Rc::ptr_eq(&chain.immutable, &lane.immutable)
            && chain.stream.get()?.raw != lane.stream.get()?.raw
            && chain.planes.iter().zip(&lane.planes).all(|(a, b)|
                a.buffer.ptr != b.buffer.ptr && a.buffer.bytes == b.buffer.bytes),
            "Step-5 lane must share immutable storage and isolate every stream/plane");
        drop(lane);
        let bytes = chain.admission.bytes;
        assert!(
            DenseFfn::load(device, &programs, &checkpoint, layer, 128, bytes - 1, &[]).is_err()
        );
        assert!(DenseFfn::load(device, &programs, &checkpoint, layer, 128, bytes, &[1]).is_err());
        assert!(chain.enqueue(129).is_err());
        let mut elementwise_exact = true;
        let mut gemms_accurate = true;
        for rows in [1, 7, 128] {
            let residual = fixture(
                &root,
                &manifest,
                &format!("official_native_r{rows}_residual"),
            )?;
            device.run(|| library.copy_h2d(chain.planes[0].buffer, &residual))?;
            chain.enqueue(rows)?;
            chain.stream.drain()?;
            let mut eager = Vec::new();
            for (index, name) in ["norm", "gate_up", "activation", "down", "output"]
                .iter()
                .enumerate()
            {
                let f32 = *name == "output";
                let width = match *name {
                    "gate_up" => 2 * DENSE,
                    "activation" => DENSE,
                    _ => HIDDEN,
                };
                let mut actual = vec![0; rows * width * if f32 { 4 } else { 2 }];
                device.run(|| library.copy_d2h_quiescent(&mut actual, chain.planes[index + 1].buffer))?;
                let a = values(&actual, f32)?;
                let mut exact = false;
                for oracle in ["official_native", "official_f32"] {
                    let expected = fixture(&root, &manifest, &format!("{oracle}_r{rows}_{name}"))?;
                    let b = values(&expected, f32 || oracle == "official_f32")?;
                    ensure!(a.len() == b.len(), "fixture shape mismatch");
                    let rel_l2 = (a.iter().zip(&b).map(|(a, b)| (a - b).powi(2)).sum::<f64>()
                        / b.iter().map(|v| v * v).sum::<f64>().max(f64::MIN_POSITIVE))
                    .sqrt();
                    let equal = a
                        .iter()
                        .zip(&b)
                        .filter(|(a, b)| a.to_bits() == b.to_bits())
                        .count();
                    eprintln!("dense rows={rows} boundary={name} oracle={oracle} equal={equal}/{} rel_l2={rel_l2:.9e}", a.len());
                    if oracle == "official_native" {
                        exact = actual == expected;
                        if *name == "norm" {
                            super::super::norm_accuracy::check(
                                &actual,
                                &expected,
                                &fixture(&root, &manifest, &format!("fp64_r{rows}_norm"))?,
                                HIDDEN,
                            )?;
                        }
                    }
                }
                eprintln!("dense rows={rows} boundary={name} chained_byte_exact={exact}");
                eager.push(actual);
            }
            // Capture contains only pre-resolved launches and stable admitted pointers.
            device.run(|| {
                // SAFETY: the stream is idle, and all chain resources outlive capture/replay.
                unsafe { library.cuda_graph_begin_capture(chain.stream.get()?.raw) }
            })?;
            let enqueue = chain.enqueue(rows);
            let graph = device.run(|| {
                // SAFETY: capture was begun on this stream above, even if enqueue failed.
                unsafe { library.cuda_graph_end_capture_for_test(chain.stream.get()?.raw) }
            })?;
            // SAFETY: the mutable borrow pins the entire chain until this graph is dropped.
            let graph = unsafe {
                crate::shared::decode_graph::GraphOwner::new(
                    &library, device.id, graph, &mut chain,
                )?
            };
            enqueue?;
            let mut drain = graph
                .pins
                .stream
                .get()?
                .cancellation_guard("interrupted dense graph replay");
            device.run(|| {
                // SAFETY: graph pins the same device/stream/storage until replay drains.
                unsafe { library.cuda_graph_launch(graph.raw, graph.pins.stream.get()?.raw) }
            })?;
            graph.pins.stream.drain()?;
            drain.complete = true;
            drop(drain);
            for (index, expected) in eager.iter().enumerate() {
                let mut actual = vec![0; expected.len()];
                device
                    .run(|| library.copy_d2h_quiescent(&mut actual, graph.pins.planes[index + 1].buffer))?;
                ensure!(
                    actual == *expected,
                    "dense graph replay differs at boundary {index}"
                );
            }
            drop(graph);
            // Isolate each consumer with its official native-dtype producer output.
            for (stage, input, output, plane) in [
                (1, "norm", "gate_up", 1),
                (2, "gate_up", "activation", 2),
                (3, "activation", "down", 3),
                (4, "down", "output", 4),
            ] {
                let input = fixture(
                    &root,
                    &manifest,
                    &format!("official_native_r{rows}_{input}"),
                )?;
                device.run(|| library.copy_h2d(chain.planes[plane].buffer, &input))?;
                chain.enqueue_stage(stage, rows)?;
                chain.stream.drain()?;
                let expected = fixture(
                    &root,
                    &manifest,
                    &format!("official_native_r{rows}_{output}"),
                )?;
                let mut actual = vec![0; expected.len()];
                device.run(|| library.copy_d2h_quiescent(&mut actual, chain.planes[stage + 1].buffer))?;
                if matches!(stage, 2 | 4) {
                    eprintln!(
                        "isolated rows={rows} op={output} byte_exact={}",
                        actual == expected
                    );
                    elementwise_exact &= actual == expected;
                } else {
                    let fp64 = fixture(&root, &manifest, &format!("fp64_r{rows}_{output}"))?;
                    ensure!(
                        fp64.len() == expected.len() * 4,
                        "FP64 fixture shape mismatch"
                    );
                    let reference = fp64
                        .chunks_exact(8)
                        .map(|v| f64::from_le_bytes(v.try_into().unwrap()))
                        .collect::<Vec<_>>();
                    ensure!(
                        reference.iter().all(|v| v.is_finite()),
                        "nonfinite FP64 oracle"
                    );
                    let norm = reference.iter().map(|v| v * v).sum::<f64>();
                    let error = |bytes: &[u8]| -> Result<f64> {
                        Ok((values(bytes, false)?
                            .iter()
                            .zip(&reference)
                            .map(|(a, b)| (a - b).powi(2))
                            .sum::<f64>()
                            / norm)
                            .sqrt())
                    };
                    let native = error(&actual)?;
                    let official = error(&expected)?;
                    // Canonical MMA and cuBLAS accumulate in different orders.
                    // Measured native/official errors were 1.4820e-3..1.8017e-3,
                    // differing by at most 0.00208% relative; the explicit gate is 1%.
                    let equivalent = native <= official * 1.01;
                    eprintln!("isolated rows={rows} op={output} native_fp64_rel_l2={native:.12e} official_fp64_rel_l2={official:.12e} error_ratio={:.9} within_one_percent={equivalent}", native / official);
                    gemms_accurate &= equivalent;
                }
            }
        }
        ensure!(
            elementwise_exact,
            "isolated pointwise boundary differs from official native dtype"
        );
        ensure!(
            gemms_accurate,
            "native GEMM FP64 error exceeds 1.01 times official same-operand cuBLAS error"
        );
        Ok(())
    }
}

impl Drop for DenseFfn<'_> {
    fn drop(&mut self) {
        // The arena retains the lazy stream beyond this owner's planes; drain first.
        crate::shared::decode_graph::fatal_drain(self.stream.drain(), "Step-5 ffn standalone");
    }
}
