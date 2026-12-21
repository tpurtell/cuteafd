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
use cuteafd_ffi::{dense_trellis::TrellisDType, programs::Programs, CuteafdDeviceBuffer as Buffer};
use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
use cuteafd_loader_muse_glimmer::families::muse_glimmer::{Checkpoint, WeightLayout};
use cuteafd_loader_placement::formats::fitq2::PhysicalPart;
use std::{collections::BTreeMap, ffi::c_void};

pub struct Weights<'a> {
    exact: BTreeMap<String, Allocation<'a>>,
    dense: BTreeMap<String, CoreWeights<'a>>,
    programs: BTreeMap<(usize, usize, usize), Projection<'a>>,
    scratch: Option<ProjectionScratch<'a>>,
    device: Device<'a>,
}

fn geometry(w: &CoreWeights<'_>) -> (usize, usize, usize) {
    (
        w.shape[1],
        w.shape[0],
        if w.side == TrellisSide::Input { 2 } else { 1 },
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

impl<'a> Weights<'a> {
    pub fn mount(
        device: Device<'a>,
        checkpoint: &Checkpoint,
        layout: &WeightLayout,
        arena: &'a DeviceWeightArena<'a>,
        package: Option<&'a Programs<'a>>,
        rows: usize,
    ) -> Result<Self> {
        ensure!(
            arena.layout() == &layout.arena,
            "Glimmer arena differs from plan"
        );
        let mut sink = DeviceWeightArenaSink::new(device, arena)?;
        stage(checkpoint, layout, &mut sink)?;
        let mut exact = sink.into_allocations()?;
        let dense = fitq2_staging::take_dense_weights(&layout.dense, &mut exact)?;
        let mut programs = BTreeMap::new();
        let mut workspace: Option<ProjectionLayout> = None;
        for w in dense.values() {
            let key = geometry(w);
            if programs.contains_key(&key) {
                continue;
            }
            let (k, n, side) = key;
            let p = device.run(|| {
                Projection::load_geometry_bits_base_only(
                    package.context("Glimmer FITQ2 needs the dense fq6 package")?,
                    k,
                    n,
                    side,
                    w.width(),
                    dense_trellis::codebook(w),
                    rows,
                    TrellisDType::Bf16,
                )
            })?;
            let plan = ProjectionLayout::new(&p.program, rows)?;
            if let Some(s) = &mut workspace {
                s.merge(&plan)?
            } else {
                workspace = Some(plan)
            }
            programs.insert(key, p);
        }
        let scratch = workspace
            .map(|p| p.allocate(device, Tag::workspace("glimmer/fq6")))
            .transpose()?;
        Ok(Self {
            device,
            exact,
            dense,
            programs,
            scratch,
        })
    }

    pub(super) fn tensor(&self, name: &str, values: usize) -> Result<*mut c_void> {
        let b = self
            .exact
            .get(name)
            .with_context(|| format!("missing {name}"))?
            .buffer;
        ensure!(
            b.bytes == values * 2,
            "Glimmer tensor size mismatch for {name}"
        );
        Ok(b.ptr)
    }

    // Keep each input-split partial in FP32. FITQ reduces the raw core,
    // before applying the one shared H128 transform and output signs.
    pub(super) fn partial(
        &self,
        stem: &str,
        rows: usize,
        input: Buffer,
        out: Buffer,
        k: usize,
        n: usize,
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
            self.programs[&geometry(w)].core_into(
                rows,
                input,
                w,
                self.scratch.as_ref().context("missing FITQ scratch")?,
                out,
                stream,
            )
        } else {
            let w = self.tensor(&format!("{stem}.weight"), n * k)?;
            // SAFETY: shape and input/output extents checked above, producers ordered.
            unsafe {
                self.device
                    .library
                    .glimmer_linear_f32(input.ptr, w, out.ptr, rows, k, n, stream)
            }
        }
    }
    pub(super) fn reduce(
        &self,
        stem: &str,
        rows: usize,
        inputs: [Buffer; 2],
        sum: Buffer,
        out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let lib = self.device.library;
        let add = lib.f32_add()?;
        let count = rows * super::engine::H;
        ensure!(
            out.bytes >= count * 2 && sum.bytes >= count * 4,
            "Glimmer reduction output extent"
        );
        if let Some(w) = self.dense.get(stem) {
            self.programs[&geometry(w)]
                .reduced_f32(&add, rows, inputs[0], inputs[1], sum, w, out, stream)
        } else {
            // SAFETY: distinct rank-local planes stay live through the ordered sum and narrow.
            unsafe {
                add.launch(inputs[0], inputs[1], sum, count, stream)?;
                lib.f32_bf16_narrow()?
                    .launch(sum.ptr, out.ptr, count, stream)
            }
        }
    }
    pub(super) fn project(
        &self,
        stem: &str,
        rows: usize,
        input: Buffer,
        out: Buffer,
        k: usize,
        n: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            input.bytes >= rows * k * 2 && out.bytes >= rows * n * 2,
            "Glimmer {stem} workspace"
        );
        if let Some(w) = self.dense.get(stem) {
            ensure!(w.shape == [n, k], "Glimmer {stem} FITQ shape");
            let p = &self.programs[&geometry(w)];
            let scratch = self.scratch.as_ref().context("missing FITQ scratch")?;
            if w.side == TrellisSide::Input {
                p.local_partial(rows, input, w, scratch, out, stream)
            } else {
                p.local(rows, input, w, scratch, out, stream)
            }
        } else {
            let w = self.tensor(&format!("{stem}.weight"), n * k)?;
            // SAFETY: operands are sized above, nonoverlapping and held through the lane drain.
            unsafe {
                self.device
                    .library
                    .linear_bf16(input.ptr, w, out.ptr, rows, k, n, stream)
            }
        }
    }
}

#[cfg(test)]
#[path = "weights_dev_tests.rs"]
mod weights_dev_tests;
