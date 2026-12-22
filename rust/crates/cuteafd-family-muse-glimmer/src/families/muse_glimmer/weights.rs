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
    dense_trellis::TrellisDType,
    draft_projection::{DraftProjections, ProjectionOutput, ProjectionSchedule},
    programs::Programs,
    CuteafdDeviceBuffer as Buffer,
};
use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
use cuteafd_loader_muse_glimmer::families::muse_glimmer::{Checkpoint, WeightLayout};
use cuteafd_loader_placement::{
    formats::{fitq2::PhysicalPart, trellis_core::ProjectionScratchLayout},
    plan::fitq_prefill,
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
        // Only the vocabulary head gathers terminal rows. TP input shards
        // also produce F32, but must cover the entire prefill unit.
        if prefill > rows {
            let head = layout
                .slices
                .get("lm_head.weight")
                .context("missing Glimmer head")?;
            let head_shape = (head.columns.len() / 2, head.rows.len());
            let schedule = ProjectionSchedule::Static;
            for &(k, n) in &f32 {
                if (k, n) != head_shape {
                    let output = ProjectionOutput::F32;
                    let spec = package.spec(&schedule.name(output, k, n))?;
                    cuteafd_ffi::draft_projection::validate_scheduled_spec(
                        spec, k, n, prefill, output, schedule,
                    )?;
                }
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
            f32: load(f32, ProjectionOutput::F32, rows)?,
        })
    }
}

pub struct Weights<'a> {
    projections: ExactProjections<'a>,
    exact: BTreeMap<String, Allocation<'a>>,
    dense: BTreeMap<String, CoreWeights<'a>>,
    programs: BTreeMap<(usize, usize, usize), Projection<'a>>,
    scratch: Option<ProjectionScratch<'a>>,
    fitq_prefill: fitq_prefill::Policy,
    decode_width: usize,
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

#[allow(clippy::too_many_arguments)]
pub(super) fn bind_dense_projections<'a>(
    device: Device<'a>,
    package: &'a Programs<'a>,
    dense: &BTreeMap<String, CoreWeights<'a>>,
    decode_width: usize,
    rows: usize,
    prefill: fitq_prefill::Policy,
    admitted_scratch: Option<&ProjectionScratchLayout>,
) -> Result<(
    BTreeMap<(usize, usize, usize), Projection<'a>>,
    Option<ProjectionScratch<'a>>,
)> {
    ensure!(
        dense.is_empty() || ((1..=rows).contains(&decode_width) && rows <= 4096),
        "invalid Glimmer FITQ scratch row geometry (decode_width={decode_width}, capacity={rows})"
    );
    let mut programs = BTreeMap::new();
    let mut workspace: Option<ProjectionScratchLayout> = None;
    for w in dense.values() {
        let key = geometry(w);
        if programs.contains_key(&key) {
            continue;
        }
        let (k, n, side) = key;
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
                dense_trellis::codebook(w),
                rows,
                output_dtype,
            )
        })?;
        if prefill.dense() && w.codebook.is_fitq() {
            device.run(|| {
                p.program.bind_a8(package).with_context(|| {
                    format!(
                        "Glimmer int8 prefill for {} (fitq_q4k6 K{k} N{n} side {side}); \
                         set EXL3_PREFILL=exact to keep A16 prefill",
                        p.program.policy().shape
                    )
                })
            })?;
        }
        let next = match p.program.a8_scratch_bytes() {
            Some(bytes) => ProjectionScratchLayout::for_a8_prefill_exact_decode(
                k,
                n,
                decode_width,
                rows,
                p.program.has_fused(),
                &p.program.policy().codebook,
                w.width(),
                bytes,
            )?,
            None => ProjectionScratchLayout::for_exact_core(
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
            .allocate(device, Tag::workspace("glimmer/fq6"))
        })
        .transpose()?;
    Ok((programs, scratch))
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
        let (programs, scratch) = bind_dense_projections(
            device,
            package,
            &dense,
            decode_width,
            rows,
            prefill,
            admitted_scratch,
        )?;
        Ok(Self {
            device,
            projections,
            exact,
            dense,
            programs,
            scratch,
            fitq_prefill: prefill,
            decode_width,
        })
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
                p.core_into(rows, input, w, scratch, out, stream)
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
            p.reduced_f32(&add, rows, inputs[0], inputs[1], sum, w, egress, stream)?;
            // SAFETY: distinct admitted F32 egress and BF16 output planes on the lane stream.
            unsafe {
                lib.f32_bf16_narrow()?
                    .launch(egress.ptr, out.ptr, count, stream)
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
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            input.bytes >= rows * k * 2 && out.bytes >= rows * n * 2,
            "Glimmer {stem} workspace"
        );
        if let Some(w) = self.dense.get(stem) {
            ensure!(w.shape == [n, k], "Glimmer {stem} FITQ shape");
            ensure!(
                w.side == TrellisSide::Output,
                "Glimmer K-split projection {stem} must use partial/reduce"
            );
            let p = &self.programs[&geometry(w)];
            let scratch = self.scratch.as_ref().context("missing FITQ scratch")?;
            if prefill {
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
                p.local(rows, input, w, scratch, out, stream)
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
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_loader_io::formats::exl3_storage::{trellis_bytes, Exl3Codebook, FITQ_Q4K6};
    use serde_json::json;

    fn build_manifest(
        shapes: &[(&str, usize, usize, usize, &str)],
        with_a8: bool,
        fitq2_input: bool,
    ) -> (serde_json::Value, Vec<serde_json::Value>, Vec<u8>) {
        let mut policies = Vec::new();
        let mut entries = Vec::new();
        let mut tags = Vec::new();
        let mut seen_in = BTreeMap::<usize, usize>::new();
        let mut seen_out = BTreeMap::<(usize, &str), usize>::new();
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
                entries.push(json!({
                    "name": format!("dense_trellis_k6_{input}"),
                    "capacity_rows": 4096,
                    "pointers": [
                        {"name": "input"}, {"name": "suh"},
                        {"name": "rotated"}, {"name": "input_block_scales"}
                    ],
                    "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {},
                    "geometry": in_geom
                }));
                tags.push(b'I');
            }
            entries.push(json!({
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
                    "input_dtype": "bf16", "ctas_per_sm": 4, "fitq_srow_bytes": 4
                }
            }));
            tags.push(b'C');
            if !seen_out.contains_key(&(n, out_dtype)) {
                seen_out.insert((n, out_dtype), entries.len());
                entries.push(json!({
                    "name": format!("dense_trellis_k6_{output}"),
                    "capacity_rows": 4096,
                    "pointers": [{"name": "input"}, {"name": "svh"}, {"name": "output"}],
                    "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {},
                    "geometry": {"features": n, "output_dtype": out_dtype, "max_rows": 4096}
                }));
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
                        "input_dtype": "bf16", "ctas_per_sm": 4, "fitq_srow_bytes": 4
                    }
                }));
                tags.push(b'A');
            }
            policies.push(policy);
        }
        let manifest = json!({
            "families": {
                "dense_trellis_k6": {
                    "abi_version": 1,
                    "fitq_srow_bytes": 4,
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
        let mut dense = BTreeMap::new();
        for &(stem, k, n, side) in specs {
            let payload_bytes = trellis_bytes(k, n, FITQ_Q4K6) + Exl3Codebook::FitqF32.row_scale_bytes(n);
            let mut payload = Allocation::new(device, payload_bytes, Tag::weights("test/fq6"))?;
            let mut suh = Allocation::new(device, k * 2, Tag::weights("test/fq6"))?;
            let mut svh = Allocation::new(device, n * 2, Tag::weights("test/fq6"))?;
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
                    bits: FITQ_Q4K6,
                    codebook: Exl3Codebook::FitqF32,
                },
            );
        }
        Ok(dense)
    }

    #[test]
    fn exact_and_int8_dispatch_full_prefill_and_exact_decode_for_tp1_and_tp2() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 2 << 30)?;
        fixture.immediate_copies(&library)?;
        fixture.enable_f32_add_event(&library)?;
        let device = Device { library: &library, id: 0 };
        let clear = |b: Buffer| Buffer { flags: 0, ..b };

        // Compact H128-aligned TP1 (side=1 bf16) and TP2 (side=1 bf16 + side=2 f32) shapes
        // tested across the full 4096-row prefill unit and 64-row decode width.
        let shapes: &[(&str, usize, usize, usize, &str)] = &[
            ("glimmer_q_test", 256, 128, 1, "bf16"),
            ("glimmer_o_tp2_test", 128, 256, 2, "f32"),
        ];
        let (manifest, entries, tags) = build_manifest(shapes, true, true);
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
        let decode_width = 64usize;
        let capacity = 4096usize;
        let a8_max_k = cuteafd_ffi::dense_trellis::fitq_a8_scratch_bytes(4096, 256)?;

        let mut exact_admitted =
            ProjectionScratchLayout::for_exact_core(256, 128, capacity, false, "fitq_q4k6", 6)?;
        exact_admitted.merge(&ProjectionScratchLayout::for_exact_core(
            128, 256, capacity, false, "fitq_q4k6", 6,
        )?)?;
        let mut int8_admitted = ProjectionScratchLayout::for_a8_prefill_exact_decode(
            256,
            128,
            decode_width,
            capacity,
            false,
            "fitq_q4k6",
            6,
            a8_max_k,
        )?;
        int8_admitted.merge(&ProjectionScratchLayout::for_a8_prefill_exact_decode(
            128,
            256,
            decode_width,
            capacity,
            false,
            "fitq_q4k6",
            6,
            cuteafd_ffi::dense_trellis::fitq_a8_scratch_bytes(4096, 128)?,
        )?)?;
        assert_eq!(int8_admitted.extents["rotated"], decode_width * 256 * 2);
        assert_eq!(
            int8_admitted.extents["partial"],
            decode_width * 128usize.div_ceil(1024) * 256 * 4
        );
        assert_eq!(int8_admitted.extents["accumulator"], capacity * 256 * 4);
        assert_eq!(int8_admitted.extents["a8"], a8_max_k);

        // Mismatched admission scratch must fail closed before allocation.
        assert!(bind_dense_projections(
            device,
            &package,
            &dense,
            decode_width,
            capacity,
            fitq_prefill::Policy::Int8,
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
            None,
        )
        .is_err());

        let x_bf16 = Allocation::new(device, capacity * 256 * 2, Tag::workspace("test/in"))?;
        device.run(|| library.copy_h2d(x_bf16.buffer, &7u32.to_ne_bytes()))?;
        let y_bf16 = Allocation::new(device, capacity * 256 * 2, Tag::workspace("test/out"))?;
        let y_f32 = Allocation::new(device, capacity * 256 * 4, Tag::workspace("test/f32"))?;
        let peer_f32 = Allocation::new(device, capacity * 256 * 4, Tag::workspace("test/peer"))?;
        let sum_f32 = Allocation::new(device, capacity * 256 * 4, Tag::workspace("test/sum"))?;
        device.run(|| library.copy_h2d(sum_f32.buffer, &7u32.to_ne_bytes()))?;

        for (policy, admitted) in [
            (fitq_prefill::Policy::Exact, &exact_admitted),
            (fitq_prefill::Policy::Int8, &int8_admitted),
        ] {
            let (programs, mut scratch) = bind_dense_projections(
                device,
                &package,
                &dense,
                decode_width,
                capacity,
                policy,
                Some(admitted),
            )?;
            let scratch_ref = scratch.as_mut().unwrap();
            assert_eq!(scratch_ref.buffers.contains_key("a8"), policy.dense());
            assert!(programs.values().all(|p| p.has_a8() == policy.dense()));
            if policy.dense() {
                assert_eq!(scratch_ref.buffers["rotated"].bytes, decode_width * 256 * 2);
                assert_eq!(
                    scratch_ref.buffers["partial"].bytes,
                    decode_width * 128usize.div_ceil(1024) * 256 * 4
                );
                assert_eq!(scratch_ref.buffers["accumulator"].bytes, capacity * 256 * 4);
                assert_eq!(scratch_ref.buffers["a8"].bytes, a8_max_k);
            }
            device.run(|| library.copy_h2d(scratch_ref.buffers["accumulator"], &7u32.to_ne_bytes()))?;
            let table_word = (scratch_ref.buffers["rotated"].ptr as usize as u32).max(1);
            for (idx, &tag) in tags.iter().enumerate() {
                let ready = if tag == b'C' { table_word } else { 7 };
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
                projections: empty_proj,
                exact: BTreeMap::new(),
                dense: alloc_dense(
                    device,
                    &[
                        ("layer0.self_attn.q_proj", 256, 128, TrellisSide::Output),
                        ("layer0.self_attn.o_proj", 128, 256, TrellisSide::Input),
                    ],
                )?,
                programs,
                scratch,
                fitq_prefill: policy,
                decode_width,
                device,
            };

            let events_for = |call: &mut dyn FnMut() -> Result<()>| -> Result<String> {
                let before = fixture.events()?.len();
                call()?;
                Ok(fixture.events()?[before..]
                    .chars()
                    .filter(|c| matches!(c, 'I' | 'C' | 'O' | 'A' | '+'))
                    .collect())
            };

            // Side 1 decode (64 rows): ALWAYS exact A16 ("ICO"), even under Policy::Int8!
            let dec_s1 = events_for(&mut || {
                weights.project(
                    "layer0.self_attn.q_proj",
                    decode_width,
                    clear(x_bf16.buffer),
                    clear(y_bf16.buffer),
                    256,
                    128,
                    false,
                    std::ptr::null_mut(),
                )
            })?;
            assert_eq!(dec_s1, "ICO", "decode side=1 policy={policy}");

            // Decode beyond decode_width fails closed (no silent over-read of decode-sized scratch).
            assert!(weights
                .project(
                    "layer0.self_attn.q_proj",
                    decode_width + 1,
                    clear(x_bf16.buffer),
                    clear(y_bf16.buffer),
                    256,
                    128,
                    false,
                    std::ptr::null_mut(),
                )
                .is_err());

            // Side 1 prefill (64 and full 4096 rows): "AO" under Int8, "ICO" under Exact.
            for rows in [decode_width, capacity] {
                let pre_s1 = events_for(&mut || {
                    weights.project(
                        "layer0.self_attn.q_proj",
                        rows,
                        clear(x_bf16.buffer),
                        clear(y_bf16.buffer),
                        256,
                        128,
                        true,
                        std::ptr::null_mut(),
                    )
                })?;
                assert_eq!(
                    pre_s1,
                    if policy.dense() { "AO" } else { "ICO" },
                    "prefill side=1 rows={rows} policy={policy}"
                );
            }

            // Side 2 TP2 decode partial (64 rows): ALWAYS exact A16 ("IC")!
            let dec_s2 = events_for(&mut || {
                weights.partial(
                    "layer0.self_attn.o_proj",
                    decode_width,
                    clear(x_bf16.buffer),
                    clear(y_f32.buffer),
                    128,
                    256,
                    false,
                    std::ptr::null_mut(),
                )
            })?;
            assert_eq!(dec_s2, "IC", "decode side=2 policy={policy}");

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
                    std::ptr::null_mut(),
                )
                .is_err());

            // Side 2 TP2 prefill partial (64 and 4096 rows): "A" under Int8, "IC" under Exact.
            for rows in [decode_width, capacity] {
                let pre_s2 = events_for(&mut || {
                    weights.partial(
                        "layer0.self_attn.o_proj",
                        rows,
                        clear(x_bf16.buffer),
                        clear(y_f32.buffer),
                        128,
                        256,
                        true,
                        std::ptr::null_mut(),
                    )
                })?;
                assert_eq!(
                    pre_s2,
                    if policy.dense() { "A" } else { "IC" },
                    "prefill side=2 rows={rows} policy={policy}"
                );
            }

            // Side 2 TP2 reduce: exercise `Weights::reduce` directly through f32_add ('+'),
            // F32 trellis_output_n256_f32 egress into accumulator ('O'), and f32_bf16_narrow
            // across both decode (64 rows) and full prefill (4096 rows).
            let sentinel_f32: f32 = 3.5; // exact BF16 representation: 0x4060
            let expected_bf16: u16 = 0x4060;
            for rows in [decode_width, capacity] {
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
                        std::ptr::null_mut(),
                    )
                })?;
                assert_eq!(
                    red_events, "+O",
                    "reduce side=2 rows={rows} policy={policy} must invoke f32_add then F32 egress"
                );
                let mut narrowed = vec![0u8; count * 2];
                device.run(|| library.copy_d2h_quiescent(&mut narrowed, y_bf16.buffer))?;
                assert!(
                    narrowed
                        .chunks_exact(2)
                        .all(|b| u16::from_ne_bytes([b[0], b[1]]) == expected_bf16),
                    "reduce side=2 rows={rows} policy={policy} must narrow F32 egress to BF16"
                );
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
                .bytes = decode_width * 256 * 4 - 4;
            let before_err = fixture.events()?.len();
            let err = weights
                .reduce(
                    "layer0.self_attn.o_proj",
                    decode_width,
                    256,
                    [clear(y_f32.buffer), clear(peer_f32.buffer)],
                    clear(sum_f32.buffer),
                    clear(y_bf16.buffer),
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

            // Policy/A8 state mismatch must fail loudly rather than silently falling back!
            let flipped = if policy.dense() {
                fitq_prefill::Policy::Exact
            } else {
                fitq_prefill::Policy::Int8
            };
            weights.fitq_prefill = flipped;
            let proj_err = weights
                .project(
                    "layer0.self_attn.q_proj",
                    decode_width,
                    clear(x_bf16.buffer),
                    clear(y_bf16.buffer),
                    256,
                    128,
                    true,
                    std::ptr::null_mut(),
                )
                .unwrap_err()
                .to_string();
            assert!(proj_err.contains("disagrees with bound A8 state"), "{proj_err}");
            let part_err = weights
                .partial(
                    "layer0.self_attn.o_proj",
                    decode_width,
                    clear(x_bf16.buffer),
                    clear(y_f32.buffer),
                    128,
                    256,
                    true,
                    std::ptr::null_mut(),
                )
                .unwrap_err()
                .to_string();
            assert!(part_err.contains("disagrees with bound A8 state"), "{part_err}");
            weights.fitq_prefill = policy;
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
            for (decode_width, policy) in [
                (64usize, fitq_prefill::Policy::Exact),
                (64, fitq_prefill::Policy::Int8),
                (32, fitq_prefill::Policy::Int8),
            ] {
                let admitted = cuteafd_loader_muse_glimmer::plan::admission::dense_scratch_layout(
                    &layout.dense,
                    decode_width,
                    4096,
                    policy,
                    Some(&manifest),
                )?
                .expect("admitted Glimmer FITQ scratch");
                let (_programs, scratch) = bind_dense_projections(
                    device,
                    &package,
                    &dense,
                    decode_width,
                    4096,
                    policy,
                    Some(&admitted),
                )?;
                let scratch = scratch.expect("mounted Glimmer FITQ scratch");
                for (&name, &expected) in &admitted.extents {
                    assert_eq!(
                        scratch.buffers[name].bytes, expected,
                        "world={world} decode_width={decode_width} policy={policy} extent={name}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn int8_bind_fails_closed_when_a8_programs_are_absent() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 512 << 20)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };

        let shapes: &[(&str, usize, usize, usize, &str)] = &[("glimmer_q_test", 256, 128, 1, "bf16")];
        let (manifest, entries, _) = build_manifest(shapes, false, true);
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

        // Exact policy succeeds without a8_program (now that fitq2_input carries k_order="fitq2").
        bind_dense_projections(
            device,
            &package,
            &dense,
            64,
            4096,
            fitq_prefill::Policy::Exact,
            Some(&exact_admitted),
        )?;

        // Int8 policy fails closed naming EXL3_PREFILL=exact.
        let err = bind_dense_projections(
            device,
            &package,
            &dense,
            64,
            4096,
            fitq_prefill::Policy::Int8,
            None,
        )
        .err()
        .context("expected fail-closed refusal when a8_program is absent")?;
        let msg = format!("{err:#}");
        assert!(msg.contains("EXL3_PREFILL=exact") && msg.contains("glimmer_q_test"), "{msg}");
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
        let (manifest, entries, _) = build_manifest(shapes, true, false);
        fixture.register_programs(&library, &entries)?;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("PROGRAMS.json");
        std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
        let package = library.programs()?.with_manifest(&path)?;

        let dense = alloc_dense(
            device,
            &[("layer0.self_attn.q_proj", 256, 128, TrellisSide::Output)],
        )?;
        for policy in [fitq_prefill::Policy::Exact, fitq_prefill::Policy::Int8] {
            let err = bind_dense_projections(
                device,
                &package,
                &dense,
                64,
                4096,
                policy,
                None,
            )
            .err()
            .context("expected k_order fail-closed refusal")?;
            let msg = format!("{err:#}");
            assert!(msg.contains("k_order"), "policy={policy}: {msg}");
        }
        Ok(())
    }
}
