//! Rank-local ordinary target projection owner. No model registration: all
//! selected program geometries must resolve before the static arena is loaded.
use crate::shared::{
    dense_trellis::{
        CoreWeightLayout, CoreWeights, Projection, ProjectionLayout, ProjectionScratch, codebook,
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
use cuteafd_loader::{
    families::ernie55_flash::{
        projections::{Linear, LinearStorage, NativeTensor, TargetWeightPlan},
        weights::fp8_role,
    },
    plan::checkpoint::{Checkpoint, CoreView, ProjectionStorage, SelectedProjection},
};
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

pub(crate) struct TargetProjections<'a> {
    device: Device<'a>,
    rows: usize,
    programs: BTreeMap<String, LinearProgram<'a>>,
    resident: BTreeMap<String, Resident<'a>>,
    tensors: BTreeMap<String, Allocation<'a>>,
    bf16: [DraftProjections<'a>; 2],
    fp8: [Fp8Projections<'a>; 2],
    pub scratch_layout: ProjectionLayout,
    _arena: DeviceWeightArena<'a>,
}

impl<'a> TargetProjections<'a> {
    pub fn load(
        device: Device<'a>,
        programs: &'a Programs<'a>,
        checkpoint: &Checkpoint,
        plan: &TargetWeightPlan,
        rows: usize,
        admitted_arena: usize,
    ) -> Result<Self> {
        ensure!(
            plan.arena.bytes() == admitted_arena && rows > 0,
            "ERNIE target arena/capacity differs from admission"
        );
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
            let fp8 = [
                Fp8Projections::load(programs, &shapes(true, false), rows, ProjectionOutput::Bf16)?,
                Fp8Projections::load(programs, &shapes(true, true), rows, ProjectionOutput::F32)?,
            ];
            let mut bound = BTreeMap::new();
            let mut scratch_layout = ProjectionLayout {
                rows,
                extents: BTreeMap::new(),
            };
            for (stem, layout) in &plan.linears {
                let trellis = if let LinearStorage::Trellis(w) = &layout.storage {
                    let book = match w.codebook {
                        cuteafd_loader::formats::exl3_storage::Exl3Codebook::Mul1 => "mul1",
                        _ => anyhow::bail!("{stem}: ERNIE target expects MUL1"),
                    };
                    let p = Projection::load_geometry_bits(
                        programs,
                        w.shape[1],
                        w.shape[0],
                        if layout.partial { 2 } else { 1 },
                        w.bits,
                        book,
                        rows,
                        TrellisDType::Bf16,
                    )?;
                    let l = ProjectionLayout::new(&p.program, rows)?;
                    scratch_layout.merge(&l)?;
                    Some(p)
                } else {
                    None
                };
                if matches!(layout.storage, LinearStorage::Fp8 { .. }) {
                    let bytes = fp8[usize::from(layout.partial)]
                        .scratch_bytes(layout.shape[1], layout.shape[0])?;
                    ensure!(
                        bytes <= 256,
                        "ERNIE FP8 scratch exceeds shared admitted geometry"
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
            let arena = DeviceWeightArena::new(
                device,
                plan.arena.clone(),
                ArenaTag::weights("ernie55_flash/target"),
            )?;
            let dense = DenseLoad::mount(device.library);
            dense.admit_mount(cuteafd_loader::shared::dense_read::MountLoad::from_headers(
                checkpoint
                    .tensors
                    .iter()
                    .filter(|t| {
                        !t.meta.name.contains(".experts.") && !t.meta.name.starts_with("model.mtp.")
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
            for (name, tensor) in &plan.tensors {
                tensors.insert(name.clone(), raw(name, tensor)?);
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
                programs: bound,
                resident,
                tensors,
                bf16,
                fp8,
                scratch_layout,
                _arena: arena,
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
        cuteafd_loader::formats::trellis_core::ProjectionScratchLayout {
            extents: self.scratch_layout.extents.clone(), rows: self.scratch_layout.rows,
        }.packed_bytes()
    }
    pub fn scratch(&self) -> Result<Option<ProjectionScratch<'a>>> {
        if self.scratch_layout.extents.is_empty() {
            return Ok(None);
        }
        Ok(Some(self.scratch_layout.allocate_packed(
            self.device,
            Tag::workspace("ernie55_flash/projection"),
        )?))
    }

    /// # Safety
    /// All operands, lane scratch and the resident arena survive queued work.
    /// Input-split output is F32 (in transformed coordinates for EXL3).
    pub unsafe fn project(
        &self,
        stem: &str,
        rows: usize,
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
                    self.bf16[partial].launch_checked(
                        input.ptr,
                        w.buffer.ptr,
                        output,
                        rows,
                        k,
                        n,
                        stream.raw,
                    )?
                },
                Resident::Fp8(w, s) => unsafe {
                    self.fp8[partial].launch(
                        input.ptr,
                        w.buffer.ptr,
                        s.buffer.ptr,
                        output,
                        *scratch
                            .context("FP8 projection scratch owner")?
                            .buffers
                            .get("fp8")
                            .context("FP8 projection scratch")?,
                        rows,
                        k,
                        n,
                        stream.raw,
                    )?
                },
                Resident::Trellis(w) => {
                    let program = p.trellis.as_ref().context("trellis program")?;
                    ensure!(codebook(w) == "mul1", "ERNIE target MUL1");
                    if p.layout.partial {
                        program.core_into(
                            rows,
                            input,
                            w,
                            scratch.context("EXL3 projection scratch")?,
                            output,
                            stream.raw,
                        )?;
                    } else {
                        program.local(
                            rows,
                            input,
                            w,
                            scratch.context("EXL3 projection scratch")?,
                            output,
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
                p.trellis
                    .as_ref()
                    .context("trellis egress")?
                    .program
                    .output(rows, sum, w.svh.buffer, output, stream.raw)?;
                Ok(())
            }
            _ => unsafe {
                self.device
                    .library
                    .cuda_f32_to_bf16_async(sum, output, rows * n, stream.raw)
            },
        })
    }
}
