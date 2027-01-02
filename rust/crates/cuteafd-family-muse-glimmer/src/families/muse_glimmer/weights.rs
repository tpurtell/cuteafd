//! Stage the loader's admitted rank views into a single immutable GPU arena.
//! The only temporary host buffer is a bounded window of complete source rows.
use crate::shared::{
    dense_trellis::{self, CoreWeights, Projection, ProjectionLayout, ProjectionScratch},
    fitq2_staging::{self, DeviceWeightArenaSink, Fitq2ArenaSink, Fitq2SourceReader},
    memory::{
        device::{Allocation, Device},
        weight_arena::DeviceWeightArena,
        Tag,
    },
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{
    dense_trellis::{A8Stack, A8StackBuffers, A8StackKey, TrellisDType, TrellisRoute},
    draft_projection::{DraftProjections, ProjectionOutput, ProjectionSchedule},
    programs::Programs,
    CuteafdDeviceBuffer as Buffer, DecodeStepHeaderDeviceRef,
};
use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
use cuteafd_loader_muse_glimmer::{
    families::muse_glimmer::{Checkpoint, WeightLayout},
    plan::admission::{self, FITQ_A8_DECODE_COMPILED_ROWS},
};
use cuteafd_loader_placement::{
    formats::{fitq2::PhysicalPart, trellis_core::ProjectionScratchLayout},
    plan::{fitq_decode, fitq_prefill},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::c_void,
};

/// Exact text weights use one ordered-K16 reduction for every lane. FITQ2
/// omits the body from the exact slices but still has the same BF16 head.
pub(super) struct ExactProjections<'a> {
    bf16: DraftProjections<'a>,
    f32: DraftProjections<'a>,
}

fn projection_shapes(layout: &WeightLayout) -> [BTreeSet<(usize, usize)>; 2] {
    let mut bf16 = BTreeSet::new();
    let mut f32 = BTreeSet::new();
    for (name, slice) in &layout.slices {
        let shape = (slice.columns.len() / 2, slice.rows.len());
        if name == "lm_head.weight" {
            f32.insert(shape);
        } else if name.ends_with("_proj.weight") {
            // A column slice is an input split. Do not narrow before TP reduction.
            if slice.columns.len() < slice.stride {
                f32.insert(shape);
            } else {
                bf16.insert(shape);
            }
        }
    }
    [bf16, f32]
}

impl<'a> ExactProjections<'a> {
    pub(super) fn load(
        package: &'a Programs<'a>,
        layout: &WeightLayout,
        rows: usize,
        prefill: usize,
    ) -> Result<Self> {
        let [bf16, f32] = projection_shapes(layout);
        // Only the vocabulary head gathers terminal rows (and chunks by its compiled
        // static capacity, e.g. 128 rows for `lm_head`). TP input shards also produce
        // F32, and must cover the entire prefill/decode unit.
        let head = layout
            .slices
            .get("lm_head.weight")
            .context("missing Glimmer head")?;
        let head_shape = (head.columns.len() / 2, head.rows.len());
        let schedule = ProjectionSchedule::Static;
        let non_head_rows = rows.max(prefill);
        for &(k, n) in &f32 {
            if (k, n) != head_shape {
                let output = ProjectionOutput::F32;
                let spec = package.spec(&schedule.name(output, k, n))?;
                cuteafd_ffi::draft_projection::validate_scheduled_spec(
                    spec,
                    k,
                    n,
                    non_head_rows,
                    output,
                    schedule,
                )?;
            }
        }
        let load = |shapes: BTreeSet<_>, output, rows| {
            DraftProjections::load_scheduled_base_only(
                package,
                &Vec::from_iter(shapes),
                rows,
                output,
                ProjectionSchedule::Static,
            )
        };
        Ok(Self {
            bf16: load(bf16, ProjectionOutput::Bf16, rows.max(prefill))?,
            // `lm_head` launches chunk by `f32_capacity(h, local_vocab)` (128 rows);
            // non-head F32 shapes were already validated against `rows.max(prefill)` above.
            f32: load(f32, ProjectionOutput::F32, rows.min(128).max(1))?,
        })
    }

    pub(super) fn decode_route_thresholds(&self, max_rows: usize) -> Vec<usize> {
        let mut edges = self.bf16.decode_route_thresholds(max_rows);
        edges.extend(self.f32.decode_route_thresholds(max_rows));
        edges.sort_unstable();
        edges.dedup();
        edges
    }
}

pub struct Weights<'a> {
    projections: ExactProjections<'a>,
    exact: BTreeMap<String, Allocation<'a>>,
    dense: BTreeMap<String, CoreWeights<'a>>,
    programs: BTreeMap<(usize, usize, usize, usize), Projection<'a>>,
    scratch: Option<ProjectionScratch<'a>>,
    attention_stack: Option<A8Stack<'a>>,
    fitq_prefill: fitq_prefill::Policy,
    fitq_decode: fitq_decode::Policy,
    missing_live: Vec<String>,
    decode_width: usize,
    device: Device<'a>,
}

fn geometry(w: &CoreWeights<'_>) -> (usize, usize, usize, usize) {
    (
        w.shape[1],
        w.shape[0],
        if w.side == TrellisSide::Input { 2 } else { 1 },
        w.bits,
    )
}

pub fn stage(
    checkpoint: &Checkpoint,
    layout: &WeightLayout,
    sink: &mut impl Fitq2ArenaSink,
) -> Result<()> {
    let source = &checkpoint.source;
    let mut reader = Fitq2SourceReader::new(&source.snapshot);
    let mut window = Vec::with_capacity(layout.staging_window_bytes());
    for (name, slice) in &layout.slices {
        let part = if let Some(view) = source.view.as_ref().and_then(|v| v.fitq2()) {
            let record = view
                .records
                .get(name)
                .with_context(|| format!("missing Glimmer FITQ2 record {name}"))?;
            PhysicalPart::from_record(record, "data")?
        } else {
            let header = source
                .header(&slice.tensor_name)
                .context("missing BF16 tensor")?;
            PhysicalPart {
                tensor_name: slice.tensor_name.clone(),
                shard: source.weight_map[&slice.tensor_name].clone(),
                byte_offset: header.byte_offset,
                byte_length: header.byte_length,
            }
        };
        let width = slice.columns.len();
        ensure!(
            width > 0 && slice.columns.end <= slice.stride,
            "invalid rank slice {name}"
        );
        let chunk = slice.chunk_rows();
        for start in slice.rows.clone().step_by(chunk) {
            let rows = chunk.min(slice.rows.end - start);
            window.resize(rows * slice.stride, 0);
            reader.read_exact_at(&part, (start * slice.stride) as u64, &mut window)?;
            if width != slice.stride {
                for r in 0..rows {
                    let at = r * slice.stride + slice.columns.start;
                    window.copy_within(at..at + width, r * width);
                }
            }
            sink.write_view(
                name,
                (start - slice.rows.start) * width,
                &window[..rows * width],
            )?;
        }
    }
    drop(window);
    if !layout.dense.is_empty() {
        fitq2_staging::stage_dense_projections(&source.snapshot, &layout.dense, sink)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn bind_dense_projections<'a>(
    device: Device<'a>,
    package: &'a Programs<'a>,
    dense: &BTreeMap<String, CoreWeights<'a>>,
    decode_width: usize,
    rows: usize,
    prefill: fitq_prefill::Policy,
    decode: fitq_decode::Policy,
    live_buckets: Option<&[usize]>,
    admitted_scratch: Option<&ProjectionScratchLayout>,
) -> Result<(
    BTreeMap<(usize, usize, usize, usize), Projection<'a>>,
    Option<ProjectionScratch<'a>>,
    Vec<String>,
)> {
    ensure!(
        dense.is_empty() || ((1..=rows).contains(&decode_width) && rows <= 4096),
        "invalid Glimmer FITQ scratch row geometry (decode_width={decode_width}, capacity={rows})"
    );
    if !dense.is_empty() && decode.is_int8() {
        ensure!(
            decode_width <= cuteafd_ffi::dense_trellis::FITQ_A8_DECODE_STRIPED_MAX_ROWS,
            "Glimmer EXL3_DECODE=int8 requires decode_width <= {}, got {decode_width}",
            cuteafd_ffi::dense_trellis::FITQ_A8_DECODE_STRIPED_MAX_ROWS
        );
    }
    let mut programs = BTreeMap::new();
    let mut workspace: Option<ProjectionScratchLayout> = None;
    let mut missing_live = Vec::new();
    for w in dense.values() {
        let key = geometry(w);
        if programs.contains_key(&key) {
            continue;
        }
        let (k, n, side, _) = key;
        let book = dense_trellis::codebook(w);
        let output_dtype = if side == 2 {
            TrellisDType::F32
        } else {
            TrellisDType::Bf16
        };
        let mut p = device.run(|| {
            Projection::load_geometry_bits_base_only(
                package,
                k,
                n,
                side,
                w.width(),
                book,
                rows,
                output_dtype,
            )
        })?;
        if prefill.dense() && w.codebook.is_fitq() {
            device.run(|| {
                p.program.bind_a8(package).with_context(|| {
                    format!(
                        "Glimmer int8 prefill for {} ({book} K{k} N{n} side {side}); \
                         set EXL3_PREFILL=exact to keep A16 prefill",
                        p.program.policy().shape
                    )
                })
            })?;
        }
        if decode.is_int8() && w.codebook.is_fitq() {
            device.run(|| {
                p.bind_a8_decode(package).with_context(|| {
                    format!(
                        "Glimmer int8 decode for {} ({book} K{k} N{n} side {side}); \
                         set EXL3_DECODE=exact to keep A16 decode",
                        p.program.policy().shape
                    )
                })
            })?;
        }
        if let Some(buckets) = live_buckets {
            let route = if side == 2 {
                TrellisRoute::Core
            } else {
                TrellisRoute::Local
            };
            let require_output_live = side == 2;
            let issues = device.run(|| -> Result<Vec<String>> {
                Ok(if decode.is_int8() && w.codebook.is_fitq() {
                    p.bind_a8_decode_live(package, route, buckets, require_output_live)
                } else {
                    p.bind_live(package, route, buckets, require_output_live)
                })
            })?;
            missing_live.extend(issues);
        }
        let next = match (
            p.program.a8_scratch_bytes(),
            p.program.a8_decode_scratch_bytes(),
        ) {
            (Some(a8), Some(a8d)) => ProjectionScratchLayout::for_a8_prefill_a8_decode(
                k,
                n,
                decode_width,
                rows,
                p.program.has_fused(),
                &p.program.policy().codebook,
                w.width(),
                a8,
                a8d,
            )?,
            (Some(a8), None) => ProjectionScratchLayout::for_a8_prefill_exact_decode(
                k,
                n,
                decode_width,
                rows,
                p.program.has_fused(),
                &p.program.policy().codebook,
                w.width(),
                a8,
            )?,
            (None, Some(a8d)) => ProjectionScratchLayout::for_exact_core(
                k,
                n,
                rows,
                p.program.has_fused(),
                &p.program.policy().codebook,
                w.width(),
            )?
            .with_a8_decode(a8d)?,
            (None, None) => ProjectionScratchLayout::for_exact_core(
                k,
                n,
                rows,
                p.program.has_fused(),
                &p.program.policy().codebook,
                w.width(),
            )?,
        };
        if let Some(s) = &mut workspace {
            s.merge(&next)?;
        } else {
            workspace = Some(next);
        }
        programs.insert(key, p);
    }
    if let Some(expected) = admitted_scratch {
        ensure!(
            workspace.as_ref() == Some(expected),
            "Glimmer FITQ projection scratch differs from admission"
        );
    } else {
        ensure!(
            workspace.is_none(),
            "Glimmer FITQ projection scratch was not admitted"
        );
    }
    let scratch = workspace
        .map(|layout| {
            ProjectionLayout {
                extents: layout.extents,
                rows: layout.rows,
            }
            .allocate(device, Tag::workspace("glimmer/fitq"))
        })
        .transpose()?;
    missing_live.sort();
    missing_live.dedup();
    Ok((programs, scratch, missing_live))
}

impl<'a> Weights<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mount(
        device: Device<'a>,
        checkpoint: &Checkpoint,
        layout: &WeightLayout,
        arena: &'a DeviceWeightArena<'a>,
        package: &'a Programs<'a>,
        projections: ExactProjections<'a>,
        decode_width: usize,
        rows: usize,
        prefill: fitq_prefill::Policy,
        decode: fitq_decode::Policy,
        live_buckets: Option<&[usize]>,
        admitted_scratch: Option<&ProjectionScratchLayout>,
    ) -> Result<Self> {
        ensure!(
            arena.layout() == &layout.arena,
            "Glimmer arena differs from plan"
        );
        let mut sink = DeviceWeightArenaSink::new(device, arena)?;
        stage(checkpoint, layout, &mut sink)?;
        let mut exact = sink.into_allocations()?;
        let dense = fitq2_staging::take_dense_weights(&layout.dense, &mut exact)?;
        let (programs, scratch, missing_live) = bind_dense_projections(
            device,
            package,
            &dense,
            decode_width,
            rows,
            prefill,
            decode,
            live_buckets,
            admitted_scratch,
        )?;
        let mut attention_stack = None;
        if decode.is_int8() {
            if let Some(key) = admission::attention_stack(&layout.dense) {
                if A8Stack::listed(package, &key)? {
                    let stripe = decode_width.min(FITQ_A8_DECODE_COMPILED_ROWS);
                    let stack = device.run(|| -> Result<_> {
                        let mut stack = A8Stack::load(package, key, stripe)?;
                        if live_buckets.is_some() {
                            let missing = stack.bind_live(package, &[stripe]);
                            ensure!(missing.is_empty(), "Glimmer attention stack missing live programs: {missing:?}");
                        }
                        Ok(stack)
                    })?;
                    attention_stack = Some(stack);
                } else {
                    tracing::debug!(?key, "Glimmer attention stack absent from package, using individual projections");
                }
            } else {
                tracing::debug!("Glimmer attention projections lack compatible FQ6 geometry or shared signs, using individual projections");
            }
        }
        let weights = Self {
            device,
            attention_stack,
            projections,
            exact,
            dense,
            programs,
            scratch,
            fitq_prefill: prefill,
            fitq_decode: decode,
            missing_live,
            decode_width,
        };
        if let Some(stack) = &weights.attention_stack {
            // Immutable once mounted. Check every physical projection, including
            // those sharing a program by geometry, before publishing the stack.
            for layer in 0..checkpoint.config.num_hidden_layers {
                weights.validate_attention_layer(&format!("model.language_model.layers.{layer}"), stack.key())?;
            }
        }
        Ok(weights)
    }

    pub(super) fn missing_live_programs(&self) -> &[String] {
        &self.missing_live
    }

    pub(super) fn buffer(&self, name: &str, values: usize) -> Result<Buffer> {
        let b = self
            .exact
            .get(name)
            .with_context(|| format!("missing {name}"))?
            .buffer;
        ensure!(
            b.bytes == values * 2,
            "Glimmer tensor size mismatch for {name}"
        );
        Ok(b)
    }

    pub(super) fn tensor(&self, name: &str, values: usize) -> Result<*mut c_void> {
        Ok(self.buffer(name, values)?.ptr)
    }

    /// Exported per-launch row capacity of an exact F32 projection (e.g. `lm_head`).
    pub(super) fn f32_capacity(&self, k: usize, n: usize) -> Result<usize> {
        Ok(self.projections.f32.capacity_rows(k, n)?)
    }

    /// Declared decode-route row thresholds below `max_rows` across loaded exact
    /// BF16 projections and FITQ2 dense trellis projections on this rank.
    pub(super) fn route_thresholds(&self, max_rows: usize) -> Result<(Vec<usize>, Vec<usize>)> {
        let bf16 = self.projections.decode_route_thresholds(max_rows);
        let mut dense = Vec::new();
        for (&(_, _, side, _), projection) in &self.programs {
            if self.fitq_decode.is_int8() {
                dense.extend(projection.program.a8_decode_route_thresholds(max_rows)?);
            } else {
                let route = if side == 2 {
                    TrellisRoute::Core
                } else {
                    TrellisRoute::Local
                };
                dense.extend(projection.program.decode_route_thresholds(route, max_rows)?);
            }
        }
        dense.sort_unstable();
        dense.dedup();
        Ok((bf16, dense))
    }

    fn local_projection(
        &self,
        stem: &str,
        w: &CoreWeights<'_>,
        k: usize,
        n: usize,
        decode: bool,
    ) -> Result<&Projection<'a>> {
        ensure!(w.shape == [n, k], "Glimmer {stem} FITQ shape");
        ensure!(
            w.side == TrellisSide::Output,
            "Glimmer K-split projection {stem} must use partial/reduce"
        );
        let p = self.programs.get(&geometry(w))
            .with_context(|| format!("missing Glimmer FITQ program for {stem}"))?;
        let policy = p.program.policy();
        ensure!(
            policy.bits == w.width() && policy.codebook == dense_trellis::codebook(w),
            "Glimmer {stem} FITQ code disagrees with bound program"
        );
        if decode {
            ensure!(
                self.fitq_decode.is_int8() == p.has_a8_decode(),
                "Glimmer FITQ decode policy {} disagrees with bound A8 decode state ({}) for {stem}",
                self.fitq_decode,
                p.has_a8_decode()
            );
        }
        Ok(p)
    }

    fn validate_attention_layer(&self, prefix: &str, key: &A8StackKey) -> Result<()> {
        ensure!(self.fitq_decode.is_int8(), "Glimmer attention stack requires INT8 decode");
        let names = ["q", "k", "v", "gate"];
        ensure!(key.widths().len() == names.len(), "Glimmer attention stack projection count");
        for (name, &n) in names.into_iter().zip(key.widths()) {
            let stem = format!("{prefix}.self_attn.{name}_proj");
            let w = self.dense.get(&stem).with_context(|| format!("missing Glimmer projection {stem}"))?;
            self.local_projection(&stem, w, key.input(), n, true)?;
            ensure!(
                w.width() == key.bits() && dense_trellis::codebook(w) == key.codebook(),
                "Glimmer {stem} FITQ code disagrees with attention stack"
            );
        }
        Ok(())
    }

    pub(super) fn project_attention_stack(
        &self,
        prefix: &str,
        rows: usize,
        input: Buffer,
        outputs: [Buffer; 4],
        header: Option<DecodeStepHeaderDeviceRef>,
        stream: *mut c_void,
    ) -> Result<bool> {
        let Some(stack) = &self.attention_stack else { return Ok(false) };
        ensure!(rows <= self.decode_width, "Glimmer attention stack row capacity");
        let scratch = &self.scratch.as_ref().context("missing FITQ scratch")?.buffers;
        let projection = |name: &str| self.dense.get(&format!("{prefix}.self_attn.{name}_proj"))
            .context("missing Glimmer attention stack projection");
        let weights = [projection("q")?, projection("k")?, projection("v")?, projection("gate")?];
        let payloads = weights.map(|w| w.payload.buffer);
        let svhs = weights.map(|w| w.svh.buffer);
        stack.launch_planar(rows, A8StackBuffers {
            input, suh: weights[0].suh.buffer, payloads: &payloads, svhs: &svhs,
            scratch: *scratch.get("a8_decode").context("missing INT8 scratch")?,
            accumulator: *scratch.get("accumulator").context("missing INT8 accumulator")?,
            output: &outputs,
        }, header, stream)?;
        Ok(true)
    }

    // Keep each input-split partial in FP32. FITQ reduces the raw core,
    // before applying the one shared H128 transform and output signs.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn partial(
        &self,
        stem: &str,
        rows: usize,
        input: Buffer,
        out: Buffer,
        k: usize,
        n: usize,
        prefill: bool,
        step_header: Option<DecodeStepHeaderDeviceRef>,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            input.bytes >= rows * k * 2 && out.bytes >= rows * n * 4,
            "Glimmer split projection workspace"
        );
        if let Some(w) = self.dense.get(stem) {
            ensure!(
                w.side == TrellisSide::Input && w.shape == [n, k],
                "invalid Glimmer input split"
            );
            let p = &self.programs[&geometry(w)];
            let scratch = self.scratch.as_ref().context("missing FITQ scratch")?;
            if prefill {
                ensure!(
                    step_header.is_none(),
                    "Glimmer FITQ prefill does not take a decode step header for {stem}"
                );
                ensure!(
                    self.fitq_prefill.dense() == p.has_a8(),
                    "Glimmer FITQ prefill policy {} disagrees with bound A8 state ({}) for {stem}",
                    self.fitq_prefill,
                    p.has_a8()
                );
                if self.fitq_prefill.dense() {
                    p.core_a8_into(rows, input, w, scratch, out, stream)
                } else {
                    p.core_into(rows, input, w, scratch, out, stream)
                }
            } else {
                ensure!(
                    rows <= self.decode_width,
                    "Glimmer decode row count {rows} exceeds admitted decode width {} for {stem}",
                    self.decode_width
                );
                ensure!(
                    self.fitq_decode.is_int8() == p.has_a8_decode(),
                    "Glimmer FITQ decode policy {} disagrees with bound A8 decode state ({}) for {stem}",
                    self.fitq_decode,
                    p.has_a8_decode()
                );
                if self.fitq_decode.is_int8() {
                    p.core_a8_decode_into_live(rows, input, w, scratch, out, step_header, stream)
                } else {
                    p.core_into_live(rows, input, w, scratch, out, step_header, stream)
                }
            }
        } else {
            let w = self.tensor(&format!("{stem}.weight"), n * k)?;
            // SAFETY: shape and input/output extents checked above, producers ordered.
            unsafe {
                self.projections
                    .f32
                    .launch_checked(input.ptr, w, out, rows, k, n, stream)?;
            }
            Ok(())
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn reduce(
        &self,
        stem: &str,
        rows: usize,
        hidden: usize,
        inputs: [Buffer; 2],
        sum: Buffer,
        out: Buffer,
        step_header: Option<DecodeStepHeaderDeviceRef>,
        stream: *mut c_void,
    ) -> Result<()> {
        let lib = self.device.library;
        let add = lib.f32_add()?;
        let count = rows * hidden;
        ensure!(
            out.bytes >= count * 2 && sum.bytes >= count * 4,
            "Glimmer reduction output extent"
        );
        if let Some(w) = self.dense.get(stem) {
            let p = &self.programs[&geometry(w)];
            let scratch = self.scratch.as_ref().context("missing FITQ scratch")?;
            let egress = scratch
                .buffers
                .get("accumulator")
                .copied()
                .context("missing FITQ F32 egress accumulator")?;
            ensure!(
                egress.bytes >= count * 4,
                "Glimmer FITQ F32 egress accumulator extent"
            );
            if let Some(header) = step_header {
                p.reduced_f32_live(
                    &add,
                    rows,
                    inputs[0],
                    inputs[1],
                    sum,
                    w,
                    egress,
                    Some(header),
                    stream,
                )?;
                // SAFETY: distinct admitted F32 egress, BF16 out, and validated 16-byte header on lane stream.
                unsafe {
                    dense_trellis::retain_partial_live(
                        &lib.f32_bf16_narrow()?,
                        egress,
                        out,
                        rows,
                        hidden,
                        header.live_rows_ptr(),
                        stream,
                    )
                }
            } else {
                p.reduced_f32(&add, rows, inputs[0], inputs[1], sum, w, egress, stream)?;
                // SAFETY: distinct admitted F32 egress and BF16 output planes on the lane stream.
                unsafe {
                    lib.f32_bf16_narrow()?
                        .launch(egress.ptr, out.ptr, count, stream)
                }
            }
        } else if let Some(header) = step_header {
            // SAFETY: distinct rank-local planes and validated step header stay live through ordered sum/narrow.
            unsafe {
                add.launch_live(
                    inputs[0],
                    inputs[1],
                    sum,
                    rows,
                    hidden,
                    header.live_rows_ptr(),
                    stream,
                )?;
                lib.f32_bf16_narrow()?.launch_live(
                    sum.ptr.cast_const(),
                    out.ptr,
                    rows,
                    hidden,
                    header.live_rows_ptr(),
                    stream,
                )
            }
        } else {
            // SAFETY: distinct rank-local planes stay live through the ordered sum and narrow.
            unsafe {
                add.launch(inputs[0], inputs[1], sum, count, stream)?;
                lib.f32_bf16_narrow()?
                    .launch(sum.ptr, out.ptr, count, stream)
            }
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project(
        &self,
        stem: &str,
        rows: usize,
        input: Buffer,
        out: Buffer,
        k: usize,
        n: usize,
        prefill: bool,
        step_header: Option<DecodeStepHeaderDeviceRef>,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            input.bytes >= rows * k * 2 && out.bytes >= rows * n * 2,
            "Glimmer {stem} workspace"
        );
        if let Some(w) = self.dense.get(stem) {
            let p = self.local_projection(stem, w, k, n, !prefill)?;
            let scratch = self.scratch.as_ref().context("missing FITQ scratch")?;
            if prefill {
                ensure!(
                    step_header.is_none(),
                    "Glimmer FITQ prefill does not take a decode step header for {stem}"
                );
                ensure!(
                    self.fitq_prefill.dense() == p.has_a8(),
                    "Glimmer FITQ prefill policy {} disagrees with bound A8 state ({}) for {stem}",
                    self.fitq_prefill,
                    p.has_a8()
                );
                if self.fitq_prefill.dense() {
                    p.local_a8(rows, input, w, scratch, out, stream)
                } else {
                    p.local_prefill(rows, input, w, scratch, out, stream)
                }
            } else {
                ensure!(
                    rows <= self.decode_width,
                    "Glimmer decode row count {rows} exceeds admitted decode width {} for {stem}",
                    self.decode_width
                );
                if self.fitq_decode.is_int8() {
                    p.local_a8_decode_live(rows, input, w, scratch, out, step_header, stream)
                } else {
                    p.local_live(rows, input, w, scratch, out, step_header, stream)
                }
            }
        } else {
            let w = self.tensor(&format!("{stem}.weight"), n * k)?;
            // SAFETY: operands are sized above, nonoverlapping and held through the lane drain.
            unsafe {
                self.projections
                    .bf16
                    .launch_checked(input.ptr, w, out, rows, k, n, stream)?;
            }
            Ok(())
        }
    }
}

#[cfg(test)]
#[path = "weights_dev_tests.rs"]
mod weights_dev_tests;

#[cfg(test)]
mod fitq_a8_tests {
    use super::*;
    use cuteafd_ffi::{native_library_lifetime_fixture::Fixture, DecodeStepHeader};
    use cuteafd_loader_io::formats::exl3_storage::{trellis_bytes, Exl3Codebook, FITQ_Q4K6};
    use serde_json::json;

    fn build_manifest(
        shapes: &[(&str, usize, usize, usize, &str)],
        with_a8: bool,
        with_a8_decode: bool,
        with_live: bool,
        fitq2_input: bool,
    ) -> (serde_json::Value, Vec<serde_json::Value>, Vec<u8>) {
        let mut policies = Vec::new();
        let mut entries = Vec::new();
        let mut tags = Vec::new();
        let mut seen_in = BTreeMap::<usize, usize>::new();
        let mut seen_out = BTreeMap::<(usize, &str), usize>::new();
        let push_live = |entries: &mut Vec<serde_json::Value>,
                         tags: &mut Vec<u8>,
                         spec: &serde_json::Value,
                         live_tag: u8| {
            let mut live = spec.clone();
            let base = spec["name"].as_str().unwrap();
            live["name"] = json!(cuteafd_ffi::live_program_name(base));
            live["pointers"]
                .as_array_mut()
                .unwrap()
                .push(json!({"name": cuteafd_ffi::LIVE_ROWS_POINTER}));
            live["geometry"]["live_rows"] = json!(true);
            entries.push(live);
            tags.push(live_tag);
        };
        for &(shape, k, n, side, out_dtype) in shapes {
            let native = format!("trellis_{shape}_fitq_q4k6");
            let input = if fitq2_input {
                format!("trellis_input_k{k}_bf16_fitq2")
            } else {
                format!("trellis_input_k{k}_bf16")
            };
            let output = format!("trellis_output_n{n}_{out_dtype}");
            let mut policy = json!({
                "shape": shape,
                "input_features": k,
                "output_features": n,
                "sharded_side": side,
                "codebook": "fitq_q4k6",
                "native_program": native,
                "native_input": input,
                "output_program": output,
            });
            if !seen_in.contains_key(&k) {
                seen_in.insert(k, entries.len());
                let mut in_geom = json!({
                    "features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096
                });
                if fitq2_input {
                    in_geom["k_order"] = json!("fitq2");
                }
                let spec = json!({
                    "name": format!("dense_trellis_k6_{input}"),
                    "capacity_rows": 4096,
                    "pointers": [
                        {"name": "input"}, {"name": "suh"},
                        {"name": "rotated"}, {"name": "input_block_scales"}
                    ],
                    "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {},
                    "geometry": in_geom
                });
                if with_live {
                    push_live(&mut entries, &mut tags, &spec, b'i');
                }
                entries.push(spec);
                tags.push(b'I');
            }
            let core_spec = json!({
                "name": format!("dense_trellis_k6_{native}"),
                "capacity_rows": 4096,
                "pointers": [
                    {"name": "rotated_inputs"}, {"name": "payload"},
                    {"name": "input_block_scales"}, {"name": "partial"}, {"name": "output"}
                ],
                "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {"partial": 4096 * k.div_ceil(1024) * n * 4},
                "geometry": {
                    "abi_version": 1, "input_features": k, "output_features": n, "bits": 6,
                    "codebook": "fitq_q4k6", "sharded_side": side, "rotation_count": 1,
                    "max_rows": 4096, "split_k_blocks": 8, "splits": k.div_ceil(1024),
                    "input_dtype": "bf16", "ctas_per_sm": 4, "fitq_abi": 1
                }
            });
            if with_live {
                let mut core_live = core_spec.clone();
                core_live["capacity_rows"] = json!(64);
                core_live["geometry"]["max_rows"] = json!(64);
                core_live["scratch_bytes_at_capacity"] =
                    json!({"partial": 64 * k.div_ceil(1024) * n * 4});
                push_live(&mut entries, &mut tags, &core_live, b'c');
            }
            entries.push(core_spec);
            tags.push(b'C');
            if !seen_out.contains_key(&(n, out_dtype)) {
                seen_out.insert((n, out_dtype), entries.len());
                let out_spec = json!({
                    "name": format!("dense_trellis_k6_{output}"),
                    "capacity_rows": 4096,
                    "pointers": [{"name": "input"}, {"name": "svh"}, {"name": "output"}],
                    "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {},
                    "geometry": {"features": n, "output_dtype": out_dtype, "max_rows": 4096}
                });
                if with_live {
                    push_live(&mut entries, &mut tags, &out_spec, b'o');
                }
                entries.push(out_spec);
                tags.push(b'O');
            }
            if with_a8 {
                let a8 = format!("{native}_a8");
                policy["a8_program"] = json!(a8);
                let scratch = cuteafd_ffi::dense_trellis::fitq_a8_scratch_bytes(4096, k).unwrap();
                entries.push(json!({
                    "name": format!("dense_trellis_k6_{a8}"),
                    "capacity_rows": 4096,
                    "pointers": [
                        {"name": "x"}, {"name": "suh"}, {"name": "payload"},
                        {"name": "scratch"}, {"name": "output"}
                    ],
                    "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {"scratch": scratch},
                    "geometry": {
                        "abi_version": 1, "input_features": k, "output_features": n, "bits": 6,
                        "codebook": "fitq_q4k6", "sharded_side": side, "rotation_count": 1,
                        "activation_precision": "int8_k128", "fused_h128_ingress": true,
                        "max_rows": 4096, "exact_row_cap": 4096,
                        "input_dtype": "bf16", "ctas_per_sm": 4, "fitq_abi": 1
                    }
                }));
                tags.push(b'A');
            }
            if with_a8_decode {
                let owner = shapes
                    .iter()
                    .filter(|&&(_, sk, _, _, _)| sk == k)
                    .map(|&(_, _, sn, _, _)| sn)
                    .max()
                    .unwrap_or(n);
                let a8d_in = format!("trellis_input_k{k}_fitq_q4k6_a8_decode");
                let a8d = format!("{native}_a8_decode");
                let counter_owner = n == owner;
                policy["a8_decode_input"] = json!(a8d_in);
                policy["a8_decode_program"] = json!(a8d);
                let a8d_in_name = format!("dense_trellis_k6_{a8d_in}");
                if !entries.iter().any(|e| e["name"].as_str() == Some(a8d_in_name.as_str())) {
                    let in_scratch =
                        cuteafd_ffi::dense_trellis::fitq_a8_decode_scratch_bytes(64, k, owner)
                            .unwrap();
                    let in_spec = json!({
                        "name": a8d_in_name,
                        "capacity_rows": 64,
                        "pointers": [{"name": "x"}, {"name": "suh"}, {"name": "scratch"}],
                        "scalars": [{"type": "int32"}, {"type": "int32"}],
                        "scratch_bytes_at_capacity": {"scratch": in_scratch},
                        "geometry": {
                            "input_features": k, "output_features": owner, "codebook": "fitq_q4k6",
                            "max_rows": 64, "exact_row_cap": 64, "activation_precision": "int8_k128"
                        }
                    });
                    if with_live {
                        push_live(&mut entries, &mut tags, &in_spec, b'q');
                    }
                    entries.push(in_spec);
                    tags.push(b'Q');
                }
                let core_scratch = cuteafd_ffi::dense_trellis::fitq_a8_decode_core_scratch_bytes(
                    64,
                    k,
                    n,
                    counter_owner,
                )
                .unwrap();
                let a8d_spec = json!({
                    "name": format!("dense_trellis_k6_{a8d}"),
                    "capacity_rows": 64,
                    "pointers": [{"name": "payload"}, {"name": "scratch"}, {"name": "output"}],
                    "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {"scratch": core_scratch},
                    "geometry": {
                        "abi_version": 1, "input_features": k, "output_features": n, "bits": 6,
                        "codebook": "fitq_q4k6", "sharded_side": side, "rotation_count": 1,
                        "activation_precision": "int8_k128", "prequant_input": true,
                        "counter_owner": counter_owner,
                        "max_rows": 64, "exact_row_cap": 64,
                        "decode_route_thresholds": [],
                        "input_dtype": "bf16", "fitq_abi": 1
                    }
                });
                if with_live {
                    push_live(&mut entries, &mut tags, &a8d_spec, b'd');
                }
                entries.push(a8d_spec);
                tags.push(b'D');
            }
            policies.push(policy);
        }
        let manifest = json!({
            "families": {
                "dense_trellis_k6": {
                    "abi_version": 1,
                    "fitq_abi": 1,
                    "row_policies": policies,
                }
            },
            "programs": entries,
        });
        (manifest, entries, tags)
    }

    fn alloc_dense<'a>(
        device: Device<'a>,
        specs: &[(&str, usize, usize, TrellisSide)],
    ) -> Result<BTreeMap<String, CoreWeights<'a>>> {
        alloc_dense_code(device, specs, FITQ_Q4K6)
    }

    fn alloc_dense_code<'a>(
        device: Device<'a>,
        specs: &[(&str, usize, usize, TrellisSide)],
        bits: usize,
    ) -> Result<BTreeMap<String, CoreWeights<'a>>> {
        let mut dense = BTreeMap::new();
        for &(stem, k, n, side) in specs {
            let payload_bytes = trellis_bytes(k, n, bits) + Exl3Codebook::FitqF32.row_scale_bytes(n);
            let mut payload = Allocation::new(device, payload_bytes, Tag::weights("test/fitq"))?;
            let mut suh = Allocation::new(device, k * 2, Tag::weights("test/fitq"))?;
            let mut svh = Allocation::new(device, n * 2, Tag::weights("test/fitq"))?;
            device.run(|| device.library.copy_h2d(payload.buffer, &7u32.to_ne_bytes()))?;
            payload.buffer.flags = 0;
            suh.buffer.flags = 0;
            svh.buffer.flags = 0;
            dense.insert(
                stem.to_owned(),
                CoreWeights {
                    payload,
                    suh,
                    svh,
                    shape: [n, k],
                    side,
                    bits,
                    codebook: Exl3Codebook::FitqF32,
                },
            );
        }
        Ok(dense)
    }

    #[test]
    fn exact_and_int8_dispatch_full_prefill_and_decode_for_tp1_and_tp2_including_128_row_stripes_and_live(
    ) -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 2 << 30)?;
        fixture.immediate_copies(&library)?;
        fixture.enable_f32_add_event(&library)?;
        let device = Device { library: &library, id: 0 };
        let clear = |b: Buffer| Buffer { flags: 0, ..b };

        let shapes: &[(&str, usize, usize, usize, &str)] = &[
            ("glimmer_q_test", 256, 128, 1, "bf16"),
            ("glimmer_o_tp2_test", 128, 256, 2, "f32"),
        ];
        let (manifest, entries, tags) = build_manifest(shapes, true, true, true, true);
        fixture.register_programs(&library, &entries)?;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("PROGRAMS.json");
        std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
        let package = library.programs()?.with_manifest(&path)?;

        let dense = alloc_dense(
            device,
            &[
                ("layer0.self_attn.q_proj", 256, 128, TrellisSide::Output),
                ("layer0.self_attn.o_proj", 128, 256, TrellisSide::Input),
            ],
        )?;
        let decode_width = 128usize;
        let capacity = 4096usize;
        let a8_max_k = cuteafd_ffi::dense_trellis::fitq_a8_scratch_bytes(4096, 256)?;
        let a8d_q = cuteafd_ffi::dense_trellis::fitq_a8_decode_scratch_bytes(64, 256, 128)?;
        let a8d_o = cuteafd_ffi::dense_trellis::fitq_a8_decode_scratch_bytes(64, 128, 256)?;
        let a8d_max = a8d_q.max(a8d_o);
        let buckets = [1usize, 4, 8, 16, 32, 48, 64, 96, 128];

        let mut exact_admitted =
            ProjectionScratchLayout::for_exact_core(256, 128, capacity, false, "fitq_q4k6", 6)?;
        exact_admitted.merge(&ProjectionScratchLayout::for_exact_core(
            128, 256, capacity, false, "fitq_q4k6", 6,
        )?)?;
        let mut i8_pre_exact_dec = ProjectionScratchLayout::for_a8_prefill_exact_decode(
            256, 128, decode_width, capacity, false, "fitq_q4k6", 6, a8_max_k,
        )?;
        i8_pre_exact_dec.merge(&ProjectionScratchLayout::for_a8_prefill_exact_decode(
            128, 256, decode_width, capacity, false, "fitq_q4k6", 6,
            cuteafd_ffi::dense_trellis::fitq_a8_scratch_bytes(4096, 128)?,
        )?)?;
        let mut i8_both = ProjectionScratchLayout::for_a8_prefill_a8_decode(
            256, 128, decode_width, capacity, false, "fitq_q4k6", 6, a8_max_k, a8d_q,
        )?;
        i8_both.merge(&ProjectionScratchLayout::for_a8_prefill_a8_decode(
            128, 256, decode_width, capacity, false, "fitq_q4k6", 6,
            cuteafd_ffi::dense_trellis::fitq_a8_scratch_bytes(4096, 128)?, a8d_o,
        )?)?;
        assert_eq!(i8_both.extents["rotated"], 64 * 256 * 2);
        assert_eq!(i8_both.extents["a8_decode"], a8d_max);
        assert_eq!(i8_both.extents["accumulator"], capacity * 256 * 4);
        assert_eq!(i8_both.extents["a8"], a8_max_k);

        // Mismatched admission scratch must fail closed before allocation.
        assert!(bind_dense_projections(
            device,
            &package,
            &dense,
            decode_width,
            capacity,
            fitq_prefill::Policy::Int8,
            fitq_decode::Policy::Int8,
            Some(&buckets),
            Some(&exact_admitted),
        )
        .is_err());
        assert!(bind_dense_projections(
            device,
            &package,
            &dense,
            decode_width,
            capacity,
            fitq_prefill::Policy::Exact,
            fitq_decode::Policy::Exact,
            None,
            None,
        )
        .is_err());

        let x_bf16 = Allocation::new(device, capacity * 256 * 2, Tag::workspace("test/in"))?;
        for off in [0usize, 64 * 128 * 2, 64 * 256 * 2] {
            let slice = Buffer {
                ptr: x_bf16.buffer.ptr.wrapping_byte_add(off),
                bytes: x_bf16.buffer.bytes - off,
                ..x_bf16.buffer
            };
            device.run(|| library.copy_h2d(slice, &7u32.to_ne_bytes()))?;
        }
        let y_bf16 = Allocation::new(device, capacity * 256 * 2, Tag::workspace("test/out"))?;
        let y_f32 = Allocation::new(device, capacity * 256 * 4, Tag::workspace("test/f32"))?;
        let peer_f32 = Allocation::new(device, capacity * 256 * 4, Tag::workspace("test/peer"))?;
        let sum_f32 = Allocation::new(device, capacity * 256 * 4, Tag::workspace("test/sum"))?;
        device.run(|| library.copy_h2d(sum_f32.buffer, &7u32.to_ne_bytes()))?;
        let step_header_alloc = Allocation::new(device, 16, Tag::workspace("test/hdr"))?;
        let hdr = DecodeStepHeader::new(96, 128, false)?;
        device.run(|| library.copy_h2d(step_header_alloc.buffer, hdr.as_bytes()))?;
        let step_header = DecodeStepHeaderDeviceRef::from_buffer(clear(step_header_alloc.buffer))?;

        for (pre_policy, dec_policy, admitted) in [
            (fitq_prefill::Policy::Exact, fitq_decode::Policy::Exact, &exact_admitted),
            (fitq_prefill::Policy::Int8, fitq_decode::Policy::Exact, &i8_pre_exact_dec),
            (fitq_prefill::Policy::Int8, fitq_decode::Policy::Int8, &i8_both),
        ] {
            let (programs, mut scratch, missing_live) = bind_dense_projections(
                device,
                &package,
                &dense,
                decode_width,
                capacity,
                pre_policy,
                dec_policy,
                Some(&buckets),
                Some(admitted),
            )?;
            assert!(missing_live.is_empty(), "pre={pre_policy} dec={dec_policy}: {missing_live:?}");
            let scratch_ref = scratch.as_mut().unwrap();
            assert_eq!(scratch_ref.buffers.contains_key("a8"), pre_policy.dense());
            assert_eq!(scratch_ref.buffers.contains_key("a8_decode"), dec_policy.is_int8());
            assert!(programs.values().all(|p| p.has_a8() == pre_policy.dense()));
            assert!(programs.values().all(|p| p.has_a8_decode() == dec_policy.is_int8()));
            assert!(programs.values().all(|p| p.has_a8_decode_live() == dec_policy.is_int8()));
            device.run(|| library.copy_h2d(scratch_ref.buffers["accumulator"], &7u32.to_ne_bytes()))?;
            let table_word = (scratch_ref.buffers["rotated"].ptr as usize as u32).max(1);
            for (idx, &tag) in tags.iter().enumerate() {
                let ready = if matches!(tag, b'C' | b'c') {
                    table_word
                } else {
                    7
                };
                fixture.register_reply(&library, idx as u32, ready, tag)?;
            }
            for buf in scratch_ref.buffers.values_mut() {
                buf.flags = 0;
            }
            let empty_proj = ExactProjections {
                bf16: DraftProjections::load_scheduled_base_only(
                    &package,
                    &[],
                    capacity,
                    ProjectionOutput::Bf16,
                    ProjectionSchedule::Static,
                )?,
                f32: DraftProjections::load_scheduled_base_only(
                    &package,
                    &[],
                    decode_width,
                    ProjectionOutput::F32,
                    ProjectionSchedule::Static,
                )?,
            };
            let mut weights = Weights {
                attention_stack: None,
                projections: empty_proj,
                exact: BTreeMap::new(),
                dense: alloc_dense(
                    device,
                    &[
                        ("layer0.self_attn.q_proj", 256, 128, TrellisSide::Output),
                        ("layer0.self_attn.k_proj", 256, 128, TrellisSide::Output),
                        ("layer0.self_attn.v_proj", 256, 128, TrellisSide::Output),
                        ("layer0.self_attn.gate_proj", 256, 128, TrellisSide::Output),
                        ("layer0.self_attn.o_proj", 128, 256, TrellisSide::Input),
                    ],
                )?,
                programs,
                scratch,
                fitq_prefill: pre_policy,
                fitq_decode: dec_policy,
                missing_live,
                decode_width,
                device,
            };

            // All four projections share a program. The last one's actual
            // weights must still match the admitted stack before any enqueue.
            let key = A8StackKey::new(256, vec![128; 4], 6, "fitq_q4k6").unwrap().planar();
            if dec_policy.is_int8() {
                weights.validate_attention_layer("layer0", &key)?;
                let other = A8StackKey::new(256, vec![128; 4], 4, "fitq_t4").unwrap().planar();
                assert!(weights.validate_attention_layer("layer0", &other).is_err());
                let gate = "layer0.self_attn.gate_proj";
                for (n, side, bits, book) in [
                    (256, TrellisSide::Output, FITQ_Q4K6, Exl3Codebook::FitqF32),
                    (128, TrellisSide::Input, FITQ_Q4K6, Exl3Codebook::FitqF32),
                    (128, TrellisSide::Output, 4, Exl3Codebook::FitqF32),
                    (128, TrellisSide::Output, FITQ_Q4K6, Exl3Codebook::Mcg),
                ] {
                    let w = weights.dense.get_mut(gate).unwrap();
                    (w.shape[0], w.side, w.bits, w.codebook) = (n, side, bits, book);
                    assert!(weights.validate_attention_layer("layer0", &key).is_err());
                }
                weights.dense.get_mut(gate).unwrap().codebook = Exl3Codebook::FitqF32;
                weights.validate_attention_layer("layer0", &key)?;
            } else {
                assert!(weights.validate_attention_layer("layer0", &key).is_err());
                weights.fitq_decode = fitq_decode::Policy::Int8;
                let error = weights.validate_attention_layer("layer0", &key).unwrap_err();
                assert!(error.to_string().contains("bound A8 decode state"));
                weights.fitq_decode = dec_policy;
            }

            let events_for = |call: &mut dyn FnMut() -> Result<()>| -> Result<String> {
                let before = fixture.events()?.len();
                call()?;
                Ok(fixture.events()?[before..]
                    .chars()
                    .filter(|c| matches!(c, 'I' | 'i' | 'C' | 'c' | 'Q' | 'q' | 'D' | 'd' | 'O' | 'o' | 'A' | '+'))
                    .collect())
            };

            // Side 1 decode: exact (None) and live (Some(step_header)) across 64 rows (1-stripe)
            // and 128 rows (2-stripe for #1111/#1147 A8 decode and live A16; 1-shot for exact A16).
            let dec_s1_64 = events_for(&mut || {
                weights.project(
                    "layer0.self_attn.q_proj",
                    64,
                    clear(x_bf16.buffer),
                    clear(y_bf16.buffer),
                    256,
                    128,
                    false,
                    None,
                    std::ptr::null_mut(),
                )
            })?;
            assert_eq!(
                dec_s1_64,
                if dec_policy.is_int8() { "QDO" } else { "ICO" },
                "decode side=1 rows=64 pre={pre_policy} dec={dec_policy}"
            );

            let dec_s1_128 = events_for(&mut || {
                weights.project(
                    "layer0.self_attn.q_proj",
                    128,
                    clear(x_bf16.buffer),
                    clear(y_bf16.buffer),
                    256,
                    128,
                    false,
                    None,
                    std::ptr::null_mut(),
                )
            })?;
            assert_eq!(
                dec_s1_128,
                if dec_policy.is_int8() { "QDQDO" } else { "ICO" },
                "decode side=1 rows=128 pre={pre_policy} dec={dec_policy}"
            );

            let dec_s1_live_64 = events_for(&mut || {
                weights.project(
                    "layer0.self_attn.q_proj",
                    64,
                    clear(x_bf16.buffer),
                    clear(y_bf16.buffer),
                    256,
                    128,
                    false,
                    Some(step_header),
                    std::ptr::null_mut(),
                )
            })?;
            assert_eq!(
                dec_s1_live_64,
                if dec_policy.is_int8() { "qdo" } else { "ico" },
                "decode live side=1 rows=64 dec={dec_policy}"
            );

            let dec_s1_live_128 = events_for(&mut || {
                weights.project(
                    "layer0.self_attn.q_proj",
                    128,
                    clear(x_bf16.buffer),
                    clear(y_bf16.buffer),
                    256,
                    128,
                    false,
                    Some(step_header),
                    std::ptr::null_mut(),
                )
            })?;
            assert_eq!(
                dec_s1_live_128,
                if dec_policy.is_int8() { "qdqdo" } else { "icico" },
                "decode live side=1 rows=128 dec={dec_policy}"
            );

            // Decode beyond decode_width fails closed.
            assert!(weights
                .project(
                    "layer0.self_attn.q_proj",
                    decode_width + 1,
                    clear(x_bf16.buffer),
                    clear(y_bf16.buffer),
                    256,
                    128,
                    false,
                    None,
                    std::ptr::null_mut(),
                )
                .is_err());

            // Side 1 prefill (64 and 4096 rows): "AO" under Int8, "ICO" under Exact.
            for rows in [64usize, capacity] {
                let pre_s1 = events_for(&mut || {
                    weights.project(
                        "layer0.self_attn.q_proj",
                        rows,
                        clear(x_bf16.buffer),
                        clear(y_bf16.buffer),
                        256,
                        128,
                        true,
                        None,
                        std::ptr::null_mut(),
                    )
                })?;
                assert_eq!(
                    pre_s1,
                    if pre_policy.dense() { "AO" } else { "ICO" },
                    "prefill side=1 rows={rows} pre={pre_policy}"
                );
            }

            // Side 2 TP2 decode partial: exact and live across 64 rows (1-stripe) and 128 rows
            // (2-stripe for #1111/#1147 A8 decode and live A16; 1-shot for exact A16).
            let dec_s2_64 = events_for(&mut || {
                weights.partial(
                    "layer0.self_attn.o_proj",
                    64,
                    clear(x_bf16.buffer),
                    clear(y_f32.buffer),
                    128,
                    256,
                    false,
                    None,
                    std::ptr::null_mut(),
                )
            })?;
            assert_eq!(
                dec_s2_64,
                if dec_policy.is_int8() { "QD" } else { "IC" },
                "decode side=2 rows=64 dec={dec_policy}"
            );

            let dec_s2_128 = events_for(&mut || {
                weights.partial(
                    "layer0.self_attn.o_proj",
                    128,
                    clear(x_bf16.buffer),
                    clear(y_f32.buffer),
                    128,
                    256,
                    false,
                    None,
                    std::ptr::null_mut(),
                )
            })?;
            assert_eq!(
                dec_s2_128,
                if dec_policy.is_int8() { "QDQD" } else { "IC" },
                "decode side=2 rows=128 dec={dec_policy}"
            );

            let dec_s2_live_64 = events_for(&mut || {
                weights.partial(
                    "layer0.self_attn.o_proj",
                    64,
                    clear(x_bf16.buffer),
                    clear(y_f32.buffer),
                    128,
                    256,
                    false,
                    Some(step_header),
                    std::ptr::null_mut(),
                )
            })?;
            assert_eq!(
                dec_s2_live_64,
                if dec_policy.is_int8() { "qd" } else { "ic" },
                "decode live side=2 rows=64 dec={dec_policy}"
            );

            let dec_s2_live_128 = events_for(&mut || {
                weights.partial(
                    "layer0.self_attn.o_proj",
                    128,
                    clear(x_bf16.buffer),
                    clear(y_f32.buffer),
                    128,
                    256,
                    false,
                    Some(step_header),
                    std::ptr::null_mut(),
                )
            })?;
            assert_eq!(
                dec_s2_live_128,
                if dec_policy.is_int8() { "qdqd" } else { "icic" },
                "decode live side=2 rows=128 dec={dec_policy}"
            );

            // Side 2 decode beyond decode_width fails closed.
            assert!(weights
                .partial(
                    "layer0.self_attn.o_proj",
                    decode_width + 1,
                    clear(x_bf16.buffer),
                    clear(y_f32.buffer),
                    128,
                    256,
                    false,
                    None,
                    std::ptr::null_mut(),
                )
                .is_err());

            // Side 2 TP2 prefill partial (64 and 4096 rows): "A" under Int8, "IC" under Exact.
            for rows in [64usize, capacity] {
                let pre_s2 = events_for(&mut || {
                    weights.partial(
                        "layer0.self_attn.o_proj",
                        rows,
                        clear(x_bf16.buffer),
                        clear(y_f32.buffer),
                        128,
                        256,
                        true,
                        None,
                        std::ptr::null_mut(),
                    )
                })?;
                assert_eq!(
                    pre_s2,
                    if pre_policy.dense() { "A" } else { "IC" },
                    "prefill side=2 rows={rows} pre={pre_policy}"
                );
            }

            // Side 2 TP2 reduce (exact): f32_add ('+'), F32 egress ('O'), f32_bf16_narrow.
            let sentinel_f32: f32 = 3.5;
            let expected_bf16: u16 = 0x4060;
            for rows in [64usize, capacity] {
                let count = rows * 256;
                let egress = weights.scratch.as_ref().unwrap().buffers["accumulator"];
                let f32_bytes: Vec<u8> = std::iter::repeat_n(sentinel_f32.to_ne_bytes(), count)
                    .flatten()
                    .collect();
                let zero_bf16 = vec![0u8; count * 2];
                device.run(|| library.copy_h2d(egress, &f32_bytes))?;
                device.run(|| library.copy_h2d(y_bf16.buffer, &zero_bf16))?;
                let red_events = events_for(&mut || {
                    weights.reduce(
                        "layer0.self_attn.o_proj",
                        rows,
                        256,
                        [clear(y_f32.buffer), clear(peer_f32.buffer)],
                        clear(sum_f32.buffer),
                        clear(y_bf16.buffer),
                        None,
                        std::ptr::null_mut(),
                    )
                })?;
                assert_eq!(red_events, "+O");
                let mut narrowed = vec![0u8; count * 2];
                device.run(|| library.copy_d2h_quiescent(&mut narrowed, y_bf16.buffer))?;
                assert!(narrowed
                    .chunks_exact(2)
                    .all(|b| u16::from_ne_bytes([b[0], b[1]]) == expected_bf16));
            }

            // Undersized egress accumulator must fail closed inside `Weights::reduce` before launch.
            let orig_acc = weights.scratch.as_mut().unwrap().buffers["accumulator"];
            weights
                .scratch
                .as_mut()
                .unwrap()
                .buffers
                .get_mut("accumulator")
                .unwrap()
                .bytes = 64 * 256 * 4 - 4;
            let before_err = fixture.events()?.len();
            let err = weights
                .reduce(
                    "layer0.self_attn.o_proj",
                    64,
                    256,
                    [clear(y_f32.buffer), clear(peer_f32.buffer)],
                    clear(sum_f32.buffer),
                    clear(y_bf16.buffer),
                    None,
                    std::ptr::null_mut(),
                )
                .unwrap_err()
                .to_string();
            assert!(err.contains("egress accumulator extent"), "{err}");
            assert_eq!(fixture.events()?.len(), before_err);
            weights
                .scratch
                .as_mut()
                .unwrap()
                .buffers
                .insert("accumulator", orig_acc);

            // Prefill AND decode policy/bound-state mismatches MUST fail loudly (zero silent fallback).
            let flipped_pre = if pre_policy.dense() {
                fitq_prefill::Policy::Exact
            } else {
                fitq_prefill::Policy::Int8
            };
            weights.fitq_prefill = flipped_pre;
            let proj_err = weights
                .project(
                    "layer0.self_attn.q_proj",
                    64,
                    clear(x_bf16.buffer),
                    clear(y_bf16.buffer),
                    256,
                    128,
                    true,
                    None,
                    std::ptr::null_mut(),
                )
                .unwrap_err()
                .to_string();
            assert!(proj_err.contains("disagrees with bound A8 state"), "{proj_err}");
            weights.fitq_prefill = pre_policy;

            let flipped_dec = if dec_policy.is_int8() {
                fitq_decode::Policy::Exact
            } else {
                fitq_decode::Policy::Int8
            };
            weights.fitq_decode = flipped_dec;
            let dec_err = weights
                .project(
                    "layer0.self_attn.q_proj",
                    64,
                    clear(x_bf16.buffer),
                    clear(y_bf16.buffer),
                    256,
                    128,
                    false,
                    None,
                    std::ptr::null_mut(),
                )
                .unwrap_err()
                .to_string();
            assert!(dec_err.contains("disagrees with bound A8 decode state"), "{dec_err}");
            let dec_part_err = weights
                .partial(
                    "layer0.self_attn.o_proj",
                    64,
                    clear(x_bf16.buffer),
                    clear(y_f32.buffer),
                    128,
                    256,
                    false,
                    None,
                    std::ptr::null_mut(),
                )
                .unwrap_err()
                .to_string();
            assert!(dec_part_err.contains("disagrees with bound A8 decode state"), "{dec_part_err}");
            weights.fitq_decode = dec_policy;
        }
        Ok(())
    }

    #[test]
    fn admission_and_mount_scratch_layouts_match_byte_for_byte_for_real_glimmer_tp1_and_tp2(
    ) -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.extent_only(&library)?;
        fixture.configure_memory(&library, 0, 16 << 30)?;
        let device = Device { library: &library, id: 0 };

        let (manifest, entries, _) = build_manifest(
            cuteafd_loader_muse_glimmer::families::muse_glimmer::testing::GLIMMER_EXPORT_SHAPES,
            true,
            true,
            true,
            true,
        );
        fixture.register_programs(&library, &entries)?;
        let dir = tempfile::tempdir()?;
        cuteafd_loader_muse_glimmer::families::muse_glimmer::testing::fixture(dir.path())?;
        let manifest_path = dir.path().join("PROGRAMS.json");
        std::fs::write(&manifest_path, serde_json::to_vec(&manifest)?)?;
        let package = library.programs()?.with_manifest(&manifest_path)?;
        let ck = Checkpoint::open(dir.path())?;

        for world in [1usize, 2] {
            let layout = ck.weights(0, world)?;
            let specs: Vec<(String, usize, usize, TrellisSide)> = layout
                .dense
                .iter()
                .map(|d| (d.stem.clone(), d.local_shape[1], d.local_shape[0], d.side))
                .collect();
            let spec_refs: Vec<(&str, usize, usize, TrellisSide)> = specs
                .iter()
                .map(|(s, k, n, side)| (s.as_str(), *k, *n, *side))
                .collect();
            let dense = alloc_dense(device, &spec_refs)?;
            for (decode_width, pre_policy, dec_policy) in [
                (64usize, fitq_prefill::Policy::Exact, fitq_decode::Policy::Exact),
                (64, fitq_prefill::Policy::Exact, fitq_decode::Policy::Int8),
                (64, fitq_prefill::Policy::Int8, fitq_decode::Policy::Exact),
                (64, fitq_prefill::Policy::Int8, fitq_decode::Policy::Int8),
                (128, fitq_prefill::Policy::Int8, fitq_decode::Policy::Exact),
                (128, fitq_prefill::Policy::Int8, fitq_decode::Policy::Int8),
                (32, fitq_prefill::Policy::Int8, fitq_decode::Policy::Int8),
            ] {
                let admitted = cuteafd_loader_muse_glimmer::plan::admission::dense_scratch_layout(
                    &layout.dense,
                    decode_width,
                    4096,
                    pre_policy,
                    dec_policy,
                    Some(&manifest),
                )?
                .expect("admitted Glimmer FITQ scratch");
                let rungs = cuteafd_loader_muse_glimmer::plan::admission::decode_graph_rungs(
                    decode_width,
                    true,
                );
                let (_programs, scratch, missing_live) = bind_dense_projections(
                    device,
                    &package,
                    &dense,
                    decode_width,
                    4096,
                    pre_policy,
                    dec_policy,
                    Some(rungs.as_slice()),
                    Some(&admitted),
                )?;
                assert!(
                    missing_live.is_empty(),
                    "world={world} d={decode_width} pre={pre_policy} dec={dec_policy}: {missing_live:?}"
                );
                let scratch = scratch.expect("mounted Glimmer FITQ scratch");
                for (&name, &expected) in &admitted.extents {
                    assert_eq!(
                        scratch.buffers[name].bytes, expected,
                        "world={world} decode_width={decode_width} pre={pre_policy} dec={dec_policy} extent={name}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn int8_bind_fails_closed_when_a8_or_a8_decode_programs_are_absent() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 512 << 20)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };

        let shapes: &[(&str, usize, usize, usize, &str)] = &[("glimmer_q_test", 256, 128, 1, "bf16")];
        let (manifest, entries, _) = build_manifest(shapes, false, false, false, true);
        fixture.register_programs(&library, &entries)?;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("PROGRAMS.json");
        std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
        let package = library.programs()?.with_manifest(&path)?;

        let dense = alloc_dense(
            device,
            &[("layer0.self_attn.q_proj", 256, 128, TrellisSide::Output)],
        )?;
        let exact_admitted =
            ProjectionScratchLayout::for_exact_core(256, 128, 4096, false, "fitq_q4k6", 6)?;

        // Exact policy succeeds without a8/a8_decode, and reports missing *_live twins when probed.
        let (_, _, missing) = bind_dense_projections(
            device,
            &package,
            &dense,
            64,
            4096,
            fitq_prefill::Policy::Exact,
            fitq_decode::Policy::Exact,
            Some(&[1, 64]),
            Some(&exact_admitted),
        )?;
        assert!(!missing.is_empty(), "exact-only manifest must report missing *_live twins");

        // A second layer with the same shape but a missing fq4 program cannot reuse fq6.
        let mut mixed = alloc_dense(
            device,
            &[("layer0.self_attn.q_proj", 256, 128, TrellisSide::Output)],
        )?;
        mixed.extend(alloc_dense_code(
            device,
            &[("layer1.self_attn.q_proj", 256, 128, TrellisSide::Output)],
            4,
        )?);
        assert!(bind_dense_projections(
            device,
            &package,
            &mixed,
            64,
            4096,
            fitq_prefill::Policy::Exact,
            fitq_decode::Policy::Exact,
            None,
            Some(&exact_admitted),
        ).is_err());

        // Int8 prefill fails closed naming EXL3_PREFILL=exact.
        let err = bind_dense_projections(
            device,
            &package,
            &dense,
            64,
            4096,
            fitq_prefill::Policy::Int8,
            fitq_decode::Policy::Exact,
            None,
            None,
        )
        .err()
        .context("expected fail-closed refusal when a8_program is absent")?;
        let msg = format!("{err:#}");
        assert!(msg.contains("EXL3_PREFILL=exact") && msg.contains("glimmer_q_test"), "{msg}");

        // Int8 decode fails closed naming EXL3_DECODE=exact.
        let err_dec = bind_dense_projections(
            device,
            &package,
            &dense,
            64,
            4096,
            fitq_prefill::Policy::Exact,
            fitq_decode::Policy::Int8,
            None,
            None,
        )
        .err()
        .context("expected fail-closed refusal when a8_decode_program is absent")?;
        let msg_dec = format!("{err_dec:#}");
        assert!(msg_dec.contains("EXL3_DECODE=exact") && msg_dec.contains("glimmer_q_test"), "{msg_dec}");

        // Exact a8_decode WITHOUT *_live twins reports missing *_a8_decode_live twins and stays unbound.
        let (a8_exact_m, a8_exact_entries, _) = build_manifest(shapes, false, true, false, true);
        fixture.register_programs(&library, &a8_exact_entries)?;
        let a8_exact_path = dir.path().join("A8_EXACT_PROGRAMS.json");
        std::fs::write(&a8_exact_path, serde_json::to_vec(&a8_exact_m)?)?;
        let a8_exact_pkg = library.programs()?.with_manifest(&a8_exact_path)?;
        let a8d_bytes = cuteafd_ffi::dense_trellis::fitq_a8_decode_scratch_bytes(64, 256, 128)?;
        let a8d_admitted = exact_admitted.with_a8_decode(a8d_bytes)?;
        let (a8_progs, _, a8_missing) = bind_dense_projections(
            device,
            &a8_exact_pkg,
            &dense,
            64,
            4096,
            fitq_prefill::Policy::Exact,
            fitq_decode::Policy::Int8,
            Some(&[1, 64]),
            Some(&a8d_admitted),
        )?;
        assert!(
            a8_missing.iter().any(|m| m.ends_with("_a8_decode_live")),
            "exact-only a8_decode manifest must report missing *_a8_decode_live twins: {a8_missing:?}"
        );
        assert!(a8_progs.values().all(|p| p.has_a8_decode() && !p.has_a8_decode_live()));
        Ok(())
    }

    #[test]
    fn fitq2_bind_fails_closed_when_input_lacks_fitq2_k_order() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 512 << 20)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };

        let shapes: &[(&str, usize, usize, usize, &str)] = &[("glimmer_q_test", 256, 128, 1, "bf16")];
        // Natural-order trellis_input without geometry.k_order == "fitq2" must be refused (#1158).
        let (manifest, entries, _) = build_manifest(shapes, true, true, true, false);
        fixture.register_programs(&library, &entries)?;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("PROGRAMS.json");
        std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
        let package = library.programs()?.with_manifest(&path)?;

        let dense = alloc_dense(
            device,
            &[("layer0.self_attn.q_proj", 256, 128, TrellisSide::Output)],
        )?;
        for (pre_policy, dec_policy) in [
            (fitq_prefill::Policy::Exact, fitq_decode::Policy::Exact),
            (fitq_prefill::Policy::Int8, fitq_decode::Policy::Int8),
        ] {
            let err = bind_dense_projections(
                device,
                &package,
                &dense,
                64,
                4096,
                pre_policy,
                dec_policy,
                None,
                None,
            )
            .err()
            .context("expected k_order fail-closed refusal")?;
            let msg = format!("{err:#}");
            assert!(msg.contains("k_order"), "pre={pre_policy} dec={dec_policy}: {msg}");
        }
        Ok(())
    }
}
