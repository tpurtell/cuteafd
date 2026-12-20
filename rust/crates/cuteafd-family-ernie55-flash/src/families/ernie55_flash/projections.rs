//! Rank-local target or independently retired draft projection owner. No model registration: all
//! selected program geometries must resolve before the static arena is loaded.
use super::StepPhase;
use crate::shared::{
    dense_trellis::{
        CoreWeightLayout, CoreWeights, Projection, ProjectionLayout, ProjectionScratch as ChainScratch, codebook,
        mul1_prefill::{self, Mul1Prefill, Mul1PrefillScratch},
    },
    experts::rtx::dense::{DenseLoad, Job, Operand, Rect, Step},
    fp8_linear::Fp8Scales,
    memory::{
        Tag,
        device::{Allocation, Device, Stream},
        weight_arena::DeviceWeightArena,
    },
    native_attention::{AttentionRecord, attention_records_named},
};
use anyhow::{Context, Result, ensure};
use cuteafd_core::memory_layout::ArenaTag;
use cuteafd_ffi::{
    CuteafdDeviceBuffer as Buffer,
    dense_trellis::TrellisDType,
    draft_projection::{DraftProjections, ProjectionOutput},
    native_attention::Fp8Projections,
    programs::Programs,
};
use cuteafd_loader_ernie55_flash::{families::ernie55_flash::projections::Linear, families::ernie55_flash::projections::LinearStorage, families::ernie55_flash::projections::NativeTensor, families::ernie55_flash::projections::WeightPlan, families::ernie55_flash::weights::fp8_role};
use cuteafd_loader_placement::{plan::checkpoint::Checkpoint, plan::checkpoint::CoreView, plan::checkpoint::ProjectionStorage, plan::checkpoint::SelectedProjection};
use std::collections::BTreeMap;

struct LinearProgram<'a> {
    layout: Linear,
    trellis: Option<Projection<'a>>,
}

enum Resident<'a> {
    Bf16(Allocation<'a>),
    Fp8(Allocation<'a>, Allocation<'a>),
    Trellis(CoreWeights<'a>),
}

use cuteafd_loader_ernie55_flash::families::ernie55_flash::projections::{PrefillLayout, TargetPrefill};

/// The chain and prefill owner are private to one serialized executor lane.
pub struct ProjectionScratch<'a> {
    chain: ChainScratch<'a>,
    prefill: Option<Mul1Prefill<'a>>,
}

pub struct RankProjections<'a> {
    pub(super) prefill: Option<PrefillLayout>,
    package: &'a Programs<'a>,
    device: Device<'a>,
    rows: usize,
    step_header: std::cell::Cell<Option<cuteafd_ffi::DecodeStepHeaderDeviceRef>>,
    narrow: Option<cuteafd_ffi::F32Bf16Narrow<'a>>,
    decode_rows: usize,
    programs: BTreeMap<String, LinearProgram<'a>>,
    resident: BTreeMap<String, Resident<'a>>,
    tensors: BTreeMap<String, Allocation<'a>>,
    bf16: [DraftProjections<'a>; 2],
    fp8: [Fp8Projections<'a>; 2],
    fp8_decode: Option<[Fp8Projections<'a>; 2]>,
    pub scratch_layout: ProjectionLayout,
    pub(super) arena: DeviceWeightArena<'a>,
}

impl<'a> RankProjections<'a> {
    pub fn load(
        device: Device<'a>,
        programs: &'a Programs<'a>,
        checkpoint: &Checkpoint,
        plan: &WeightPlan,
        rows: usize,
        decode_rows: usize,
        admitted_arena: usize,
        target_prefill: Option<TargetPrefill>,
    ) -> Result<Self> {
        ensure!(
            plan.arena.bytes() == admitted_arena && rows > 0 && decode_rows > 0,
            "ERNIE target arena/capacity differs from admission"
        );
        let prefill = target_prefill.map(|config| plan.prefill_layout(config, rows)).transpose()?;
        let chain_rows = prefill.as_ref().map_or(rows, |layout| layout.chain_rows(decode_rows));
        let draft = plan.markov_lookup_source.is_some();
        let shapes = |fp8: bool, partial: bool| {
            plan.linears
                .values()
                .filter(|p| {
                    p.partial == partial
                        && if fp8 {
                            matches!(p.storage, LinearStorage::Fp8 { .. })
                        } else {
                            matches!(p.storage, LinearStorage::Bf16(_))
                        }
                })
                .map(|p| (p.shape[1], p.shape[0]))
                .collect::<Vec<_>>()
        };
        device.run(|| {
            if let Some(layout) = &prefill {
                ensure!(layout.owner().sms == device.library.sm_count()?,
                    "ERNIE MUL1 prefill SM count differs from admission");
            }
            let bf16 = [
                DraftProjections::load_with_output(
                    programs,
                    &shapes(false, false),
                    rows,
                    ProjectionOutput::Bf16,
                )?,
                DraftProjections::load_with_output(
                    programs,
                    &shapes(false, true),
                    rows,
                    ProjectionOutput::F32,
                )?,
            ];
            let fp8_bf16_shapes = shapes(true, false);
            let fp8_f32_shapes = shapes(true, true);
            let fp8 = [
                Fp8Projections::load(programs, &fp8_bf16_shapes, rows, ProjectionOutput::Bf16)?,
                Fp8Projections::load(programs, &fp8_f32_shapes, rows, ProjectionOutput::F32)?,
            ];
            let fp8_decode = if !draft
                && decode_rows > 64
                && (!fp8_bf16_shapes.is_empty() || !fp8_f32_shapes.is_empty())
            {
                Some([
                    Fp8Projections::load_decode_base_only(
                        programs,
                        &fp8_bf16_shapes,
                        decode_rows,
                        ProjectionOutput::Bf16,
                    )?,
                    Fp8Projections::load_decode_base_only(
                        programs,
                        &fp8_f32_shapes,
                        decode_rows,
                        ProjectionOutput::F32,
                    )?,
                ])
            } else {
                None
            };
            let mut bound = BTreeMap::new();
            let mut scratch_layout = ProjectionLayout {
                rows: chain_rows,
                extents: BTreeMap::new(),
            };
            for (stem, layout) in &plan.linears {
                let trellis = if let LinearStorage::Trellis(w) = &layout.storage {
                    let book = match w.codebook {
                        cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mul1 => "mul1",
                        _ => anyhow::bail!("{stem}: ERNIE target expects MUL1"),
                    };
                    let p = Projection::load_geometry_bits(
                        programs,
                        w.shape[1],
                        w.shape[0],
                        if layout.partial { 2 } else { 1 },
                        w.bits,
                        book,
                        chain_rows,
                        TrellisDType::Bf16,
                    )?;
                    let l = ProjectionLayout::new(&p.program, chain_rows)?;
                    scratch_layout.merge(&l)?;
                    Some(p)
                } else {
                    None
                };
                if matches!(layout.storage, LinearStorage::Fp8 { .. }) {
                    let bytes = fp8[usize::from(layout.partial)]
                        .scratch_bytes(layout.shape[1], layout.shape[0])?;
                    ensure!(
                        bytes == 256,
                        "ERNIE FP8 scratch differs from shared admitted geometry"
                    );
                    let ext = scratch_layout.extents.entry("fp8").or_default();
                    *ext = (*ext).max(bytes);
                }
                bound.insert(
                    stem.clone(),
                    LinearProgram {
                        layout: layout.clone(),
                        trellis,
                    },
                );
            }
            let expected = plan.projection_scratch(chain_rows)?;
            ensure!(expected.as_ref().map(|layout| &layout.extents)
                == (!scratch_layout.extents.is_empty()).then_some(&scratch_layout.extents),
                "ERNIE bound projection scratch differs from checkpoint admission");
            let arena = DeviceWeightArena::new(
                device,
                plan.arena.clone(),
                if draft { ArenaTag::drafter_weights("ernie55_flash/dspark") }
                else { ArenaTag::weights("ernie55_flash/target") },
            )?;
            let dense = DenseLoad::mount(device.library);
            dense.admit_mount(cuteafd_loader_placement::shared::dense_read::MountLoad::from_headers(
                checkpoint
                    .tensors
                    .iter()
                    .filter(|t| {
                        !t.meta.name.contains(".experts.") && t.meta.name.starts_with("model.mtp.") == draft
                    })
                    .map(|t| &t.meta),
                plan.ranks,
            )?)?;
            let raw = |name: &str, tensor: &NativeTensor| -> Result<Allocation<'a>> {
                let dest = arena.view(name, tensor.bytes())?;
                let rect = Rect::tensor(
                    checkpoint,
                    &tensor.source,
                    Some(tensor.rows.clone()),
                    Some(tensor.cols.clone()),
                )?;
                ensure!(
                    rect.bytes() == dest.buffer.bytes,
                    "{name}: source/arena extent mismatch"
                );
                dense.operand(Operand {
                    device: device.id,
                    buffer: dest.buffer,
                    lands: vec![(rect, 0)],
                    bytes: dest.buffer.bytes,
                })?;
                Ok(dest)
            };
            let mut tensors = BTreeMap::new();
            if let Some(source) = &plan.markov_lookup_source {
                let dest = arena.view("model.mtp.markov_head.lookup", source.bytes())?;
                let rect = Rect::tensor(checkpoint, &source.source, Some(source.rows.clone()), Some(source.cols.clone()))?;
                for step in markov_steps(rect, dest.buffer)? {
                    dense.step(step, std::ptr::null_mut())?;
                }
                tensors.insert("model.mtp.markov_head.lookup".into(), dest);
            }
            for (name, tensor) in &plan.tensors {
                if !plan.context_sinks.contains(name) {
                    tensors.insert(name.clone(), raw(name, tensor)?);
                    continue;
                }
                let bytes = tensor.bytes();
                let wide_name = format!("{name}.f32");
                let bf16 = arena.view(name, bytes)?;
                let f32 = arena.view(&wide_name, bytes * 2)?;
                let rect = Rect::tensor(checkpoint, &tensor.source, Some(tensor.rows.clone()), Some(tensor.cols.clone()))?;
                dense.step(Step { device: device.id, rects: vec![rect], jobs: vec![
                    Job::Upload { at: 0, bytes, dst: bf16.buffer },
                    Job::Widen { at: 0, bytes, dst: f32.buffer },
                ] }, std::ptr::null_mut())?;
                tensors.insert(name.clone(), bf16);
                tensors.insert(wide_name, f32);
            }
            for (name, scales) in &plan.mhc_scales {
                let dest = arena.view(name, 12)?;
                let lands = scales
                    .iter()
                    .enumerate()
                    .map(|(i, t)| {
                        Ok((
                            Rect::tensor(
                                checkpoint,
                                &t.source,
                                Some(t.rows.clone()),
                                Some(t.cols.clone()),
                            )?,
                            i * 4,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?;
                dense.operand(Operand {
                    device: device.id,
                    buffer: dest.buffer,
                    lands,
                    bytes: 12,
                })?;
                tensors.insert(name.clone(), dest);
            }
            for (stem, source) in &plan.absorbed {
                let uk_name = format!("{stem}.uk");
                let uv_name = format!("{stem}.uv");
                let uk = arena.view(&uk_name, 64 * 512 * 192 * 2)?;
                let uv = arena.view(&uv_name, 64 * 256 * 512 * 2)?;
                let rect = Rect::tensor(
                    checkpoint,
                    &source.source,
                    Some(source.rows.clone()),
                    Some(source.cols.clone()),
                )?;
                // Whole native BF16 matrix -> same number of BF16 bytes, no quantization.
                dense.step(
                    Step {
                        device: device.id,
                        rects: vec![rect],
                        jobs: vec![Job::Absorb {
                            heads: 64,
                            nope: 192,
                            v: 256,
                            lat: 512,
                            uk: uk.buffer,
                            uv: uv.buffer,
                        }],
                    },
                    std::ptr::null_mut(),
                )?;
                tensors.insert(uk_name, uk);
                tensors.insert(uv_name, uv);
            }
            let mut resident = BTreeMap::new();
            for (stem, layout) in &plan.linears {
                let value = match &layout.storage {
                    LinearStorage::Bf16(tensor) => {
                        Resident::Bf16(raw(&format!("{stem}.weight"), tensor)?)
                    }
                    LinearStorage::Trellis(w) => Resident::Trellis(
                        CoreWeightLayout::from_shared(w.clone()).load_recorded_with(
                            device,
                            checkpoint,
                            &dense,
                            std::ptr::null_mut(),
                            |name, bytes| arena.view(name, bytes),
                        )?,
                    ),
                    LinearStorage::Fp8 { source, layout } => {
                        let ext = layout.allocation_extents()?;
                        let payload = arena.view(&format!("{stem}.payload"), ext[0] as usize)?;
                        let scales = arena.view(&format!("{stem}.scales"), ext[1] as usize)?;
                        let tensor = checkpoint
                            .tensors
                            .iter()
                            .find(|t| t.meta.name == *source)
                            .context("selected FP8 source missing")?
                            .clone();
                        let selected = SelectedProjection {
                            storage: ProjectionStorage::Native {
                                dtype: tensor.meta.dtype.clone(),
                                shape: tensor.meta.shape.clone(),
                            },
                            source_bytes: tensor.meta.byte_length,
                            tensors: vec![tensor],
                        };
                        for record in attention_records_named(
                            &checkpoint.snapshot,
                            &selected,
                            CoreView::Fp8Compact,
                            layout,
                            fp8_role(source),
                            Fp8Scales::Amax,
                            payload.buffer,
                            Some(scales.buffer),
                            source,
                        )? {
                            match record {
                                AttentionRecord::Operand(op) => dense.operand(op)?,
                                AttentionRecord::Step(step) => {
                                    dense.step(step, std::ptr::null_mut())?
                                }
                            }
                        }
                        Resident::Fp8(payload, scales)
                    }
                };
                resident.insert(stem.clone(), value);
            }
            dense.release();
            Ok(Self {
                device,
                rows,
                step_header: std::cell::Cell::new(None),
                narrow: device.library.f32_bf16_narrow().ok(),
                decode_rows,
                programs: bound,
                resident,
                tensors,
                bf16,
                fp8,
                fp8_decode,
                scratch_layout,
                prefill,
                package: programs,
                arena,
            })
        })
    }

    pub fn tensor(&self, name: &str) -> Result<Buffer> {
        Ok(self
            .tensors
            .get(name)
            .with_context(|| format!("ERNIE target rank lacks {name}"))?
            .buffer)
    }
    pub fn layout(&self, stem: &str) -> Result<&Linear> {
        Ok(&self
            .programs
            .get(stem)
            .with_context(|| format!("ERNIE target rank lacks {stem}"))?
            .layout)
    }
    pub fn scratch_bytes(&self) -> Result<usize> {
        if self.scratch_layout.extents.is_empty() { return Ok(0); }
        cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout {
            extents: self.scratch_layout.extents.clone(), rows: self.scratch_layout.rows,
        }.packed_bytes()
    }

    /// Sorted unique decode row thresholds below `max_rows` across all bound dense projections.
    pub fn decode_route_thresholds(&self, max_rows: usize) -> Result<Vec<usize>> {
        let mut edges = Vec::new();
        for group in &self.bf16 {
            edges.extend(group.decode_route_thresholds(max_rows));
        }
        for linear in self.programs.values() {
            if let Some(trellis) = &linear.trellis {
                let route = if linear.layout.partial {
                    cuteafd_ffi::dense_trellis::TrellisRoute::Core
                } else {
                    cuteafd_ffi::dense_trellis::TrellisRoute::Local
                };
                edges.extend(trellis.program.decode_route_thresholds(route, max_rows)?);
            }
        }
        edges.sort_unstable();
        edges.dedup();
        Ok(edges)
    }
    /// Exact API from shared #309. Each selected bucket needs coverage of
    /// its already-admitted projection route; no alternate route is chosen.
    pub(super) fn missing_live_projections(&self, buckets: &[usize]) -> Vec<String> {
        let mut missing = Vec::new();
        if self.narrow.is_none() {
            missing.push("ERNIE F32Bf16Narrow binding".into());
        }
        for bf16 in &self.bf16 {
            missing.extend(bf16.missing_live());
        }
        for fp8 in &self.fp8 {
            missing.extend(fp8.missing_live());
        }
        for p in self.programs.values() {
            if let Some(trellis) = &p.trellis {
                let route = if p.layout.partial {
                    cuteafd_ffi::dense_trellis::TrellisRoute::Core
                } else {
                    cuteafd_ffi::dense_trellis::TrellisRoute::Local
                };
                // Shared #309 probes the exact route in each bucket (including
                // fused K8, never a non-fused substitute). The caller-owned
                // F32 rank meet independently requires the live output twin
                // covering every bucket row count.
                for &rows in buckets {
                    if p.layout.partial {
                        missing.extend(trellis.program.missing_output_live_for(rows));
                    }
                    missing.extend(trellis.missing_live(route, rows));
                }
            }
        }
        missing.sort();
        missing.dedup();
        missing
    }

    fn live_rows_ptr(&self) -> *const u32 {
        self.step_header.get().map_or(std::ptr::null(), cuteafd_ffi::DecodeStepHeaderDeviceRef::live_rows_ptr)
    }

    /// # Safety
    /// The selected shared projection set has been fully admitted and the
    /// header remains owned through the capture/replay lifetime.
    pub(super) unsafe fn with_live<T>(&self, header: cuteafd_ffi::DecodeStepHeaderDeviceRef,
        work: impl FnOnce() -> Result<T>) -> Result<T> {
        ensure!(header.device_id() == self.device.id
            && self.step_header.get().is_none(), "ERNIE projection live scope");
        struct Reset<'b>(&'b std::cell::Cell<Option<cuteafd_ffi::DecodeStepHeaderDeviceRef>>);
        impl Drop for Reset<'_> {
            fn drop(&mut self) { self.0.set(None); }
        }
        self.step_header.set(Some(header));
        let _reset = Reset(&self.step_header);
        work()
    }

    pub fn scratch(&self) -> Result<Option<ProjectionScratch<'a>>> {
        if self.scratch_layout.extents.is_empty() {
            return Ok(None);
        }
        let chain = self.scratch_layout.allocate_packed(
            self.device,
            if self.arena.tag().kind == cuteafd_core::memory_layout::MemoryKind::DrafterWeights {
                Tag::drafter_workspace("ernie55_flash/dspark-projection")
            } else { Tag::workspace("ernie55_flash/projection") },
        )?;
        let prefill = self.prefill.as_ref().map(|layout| {
            // The executor owns its packed chain separately for decode and A16 fallback.
            let owner = Mul1PrefillScratch::allocate(self.device, layout.owner(), None, Tag::workspace("ernie55_flash/mul1-prefill"))?;
            Mul1Prefill::new(self.package, owner)
        }).transpose()?;
        Ok(Some(ProjectionScratch { chain, prefill }))
    }

    /// # Safety
    /// All operands, lane scratch and the resident arena survive queued work.
    /// Input-split output is F32 (in transformed coordinates for EXL3).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn project(
        &self,
        stem: &str,
        rows: usize,
        phase: StepPhase,
        input: Buffer,
        output: Buffer,
        scratch: Option<&ProjectionScratch<'_>>,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let p = self
            .programs
            .get(stem)
            .context("ERNIE projection not owned")?;
        let [n, k] = p.layout.shape;
        let partial = usize::from(p.layout.partial);
        ensure!(
            rows > 0
                && rows <= self.rows
                && stream.device.id == self.device.id
                && input.device_id == self.device.id
                && output.device_id == self.device.id
                && input.bytes >= rows * k * 2
                && output.bytes >= rows * n * (2 + 2 * partial),
            "{stem}: projection extent"
        );
        self.device.run(|| {
            match &self.resident[stem] {
                Resident::Bf16(w) => unsafe {
                    self.bf16[partial].launch_live(
                        input.ptr, w.buffer.ptr, output, rows, k, n,
                        self.live_rows_ptr(), stream.raw,
                    )?
                },
                Resident::Fp8(w, s) => unsafe {
                    let group = match (phase, &self.fp8_decode) {
                        (StepPhase::Decode, Some(wide)) => {
                            ensure!(rows <= self.decode_rows, "{stem}: decode FP8 rows {rows} > {}", self.decode_rows);
                            &wide[partial]
                        }
                        _ => &self.fp8[partial],
                    };
                    group.launch_live(
                        input.ptr,
                        w.buffer.ptr,
                        s.buffer.ptr,
                        output,
                        *scratch
                            .context("FP8 projection scratch owner")?
                            .chain.buffers
                            .get("fp8")
                            .context("FP8 projection scratch")?,
                        rows,
                        k,
                        n,
                        self.live_rows_ptr(),
                        stream.raw,
                    )?
                },
                Resident::Trellis(w) => {
                    let program = p.trellis.as_ref().context("trellis program")?;
                    ensure!(codebook(w) == "mul1", "ERNIE target MUL1");
                    let step_header = self.step_header.get();
                    let scratch = scratch.context("EXL3 projection scratch")?;
                    if let (StepPhase::Prefill, Some(owner)) = (phase, &scratch.prefill) {
                        use cuteafd_loader_placement::formats::mul1_prefill::{Output, Precision};
                        ensure!(step_header.is_none() && !p.layout.partial, "ERNIE target prefill requires exact TP1 rows");
                        let dense = mul1_prefill::matrix(w, Output::Bf16).context("ERNIE MUL1 target geometry")?;
                        if owner.runs(dense, rows) {
                            // SAFETY: the caller retains this lane's disjoint operands and
                            // scratch until the serialized target stream drains.
                            return unsafe { owner.launch(dense, rows, input, w, output, stream.raw) };
                        }
                        ensure!(owner.precision() == Precision::A16, "ERNIE A8 prefill cannot fall back to the chain");
                    }
                    ensure!(rows <= self.scratch_layout.rows, "ERNIE projection exceeds chain capacity");
                    if step_header.is_some() {
                        let route = if p.layout.partial {
                            cuteafd_ffi::dense_trellis::TrellisRoute::Core
                        } else {
                            cuteafd_ffi::dense_trellis::TrellisRoute::Local
                        };
                        ensure!(program.missing_live(route, rows).is_empty(),
                            "ERNIE live projection must retain its exact route");
                    }
                    if p.layout.partial {
                        program.core_into_live(
                            rows,
                            input,
                            w,
                            &scratch.chain,
                            output,
                            step_header,
                            stream.raw,
                        )?;
                    } else {
                        program.local_live(
                            rows,
                            input,
                            w,
                            &scratch.chain,
                            output,
                            step_header,
                            stream.raw,
                        )?;
                    }
                }
            }
            Ok(())
        })
    }

    /// # Safety
    /// `sum` is the full rank-ordered F32 result, not a local partial.
    pub unsafe fn egress(
        &self,
        stem: &str,
        rows: usize,
        sum: Buffer,
        output: Buffer,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let p = self.programs.get(stem).context("ERNIE egress projection")?;
        let n = p.layout.shape[0];
        ensure!(
            p.layout.partial
                && rows > 0
                && rows <= self.rows
                && sum.bytes >= rows * n * 4
                && output.bytes >= rows * n * 2
                && [sum.device_id, output.device_id, stream.device.id]
                    .iter()
                    .all(|&id| id == self.device.id),
            "ERNIE complete projection sum extent"
        );
        self.device.run(|| match &self.resident[stem] {
            Resident::Trellis(w) => {
                let program = &p.trellis.as_ref().context("trellis egress")?.program;
                let step_header = self.step_header.get();
                if step_header.is_none() {
                    program.output(rows, sum, w.svh.buffer, output, stream.raw)?;
                } else {
                    // Shared #309 output_live on the caller-owned complete F32 sum.
                    program.output_live(rows, sum, w.svh.buffer, output, step_header, stream.raw)?;
                }
                Ok(())
            }
            _ => unsafe {
                let live_ptr = self.live_rows_ptr();
                if live_ptr.is_null() {
                    self.device.library.cuda_f32_to_bf16_async(sum, output, rows * n, stream.raw)
                } else {
                    self.narrow.as_ref().context("ERNIE live narrowing ABI")?.launch_live(
                        sum.ptr, output.ptr, rows, n, live_ptr, stream.raw)
                }
            },
        })
    }
}

fn markov_steps(rect: Rect, dst: Buffer) -> Result<Vec<Step>> {
    ensure!(rect.rows == (0..256) && rect.cols == (0..201216 * 2) && rect.width() == rect.row_bytes
        && rect.bytes() == dst.bytes, "ERNIE Markov W1 checkpoint/arena extent");
    let rows_per_step = crate::shared::experts::rtx::dense::STEP_BYTES / rect.row_bytes;
    ensure!(rows_per_step > 0, "ERNIE Markov row exceeds load window");
    Ok((0..256).step_by(rows_per_step).map(|first| {
        let rows = rows_per_step.min(256 - first);
        Step { device: dst.device_id, rects: vec![Rect { rows: first..first + rows, ..rect.clone() }],
            jobs: vec![Job::ErnieMarkov { first, rows, dst }] }
    }).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::{shared::dense_read::MountLoad, shared::dense_read::STEP_BYTES};

    #[test]
    #[ignore = "reads the selected ERNIE checkpoint headers"]
    fn installed_draft_markov_windows_cover_each_checkpoint_word_once() -> Result<()> {
        let snapshot = std::path::PathBuf::from(std::env::var("CUTEAFD_ERNIE55_SNAPSHOT")?);
        for view in [CoreView::Original, CoreView::K8Compact, CoreView::K6Compact, CoreView::Fp8Compact] {
            let selected = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(&snapshot, view)?;
            let checkpoint = Checkpoint::open_view(&selected)?;
            let name = "model.mtp.markov_head.markov_w1.weight";
            let rect = Rect::tensor(&checkpoint, name, None, None)?;
            let header = &checkpoint.tensors.iter().find(|t| t.meta.name == name).context("Markov W1")?.meta;
            let receipt = MountLoad::from_headers([header], 1)?;
            let dst = Buffer { bytes: rect.bytes(), device_id: 1, ..Default::default() };
            let mut next = 0;
            for step in markov_steps(rect.clone(), dst)? {
                receipt.validate(step.mount_load()?)?;
                let [Job::ErnieMarkov { first, rows, dst: to }] = step.jobs.as_slice() else { anyhow::bail!("wrong transform") };
                assert_eq!((*first, to.bytes, to.device_id), (next, 256 * 201216 * 2, 1));
                next += rows;
                assert_eq!(step.rects[0].rows, *first..next);
                assert_eq!(step.rects[0].cols, 0..201216 * 2);
                assert!(step.bytes() <= STEP_BYTES);
            }
            assert_eq!(next, 256);
            assert!(markov_steps(Rect { rows: 0..255, ..rect }, dst).is_err());
        }
        Ok(())
    }
}
