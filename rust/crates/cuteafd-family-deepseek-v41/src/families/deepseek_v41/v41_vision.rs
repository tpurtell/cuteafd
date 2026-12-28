//! Serialized native ViT/aligner owner. No request KV or text execution state.
use crate::shared::memory::device::{Allocation, Device};
use crate::shared::memory::weight_arena::weight_allocation;
use crate::shared::memory::Tag;
use crate::shared::memory::{DeviceAllocation, LoadStream};
use crate::families::deepseek_v41::v41_tensors::NativeRtxTensors;
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::fitq2_vision::{Fitq2Fq6VisionProgram, Fitq2Fq6VisionSpec};
use cuteafd_ffi::programs::Programs;
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, NativeLibrary, V41VisionOps};
use cuteafd_loader_io::{V41Image, V41ImageGrid};
use cuteafd_loader_placement::OfficialV41Catalog;
use cuteafd_core::memory_layout::ArenaTag;
use std::collections::BTreeMap;

struct Fitq2VisionWeight<'a> {
    payload: Allocation<'a>,
    suh: Allocation<'a>,
    shape: [usize; 2],
}

struct Fitq2VisionBackend<'a> {
    weights: BTreeMap<String, Fitq2VisionWeight<'a>>,
    programs: BTreeMap<(usize, usize, bool), Fitq2Fq6VisionProgram<'a>>,
    scratch: DeviceAllocation<'a>,
}

#[derive(Clone, Copy)]
#[repr(usize)]
enum Slot {
    Patches,
    Hidden,
    Norm,
    Qkv,
    Q,
    K,
    V,
    Attention,
    Gates,
    Activated,
    Linear,
    Scores,
    ValueOrProbability,
    Merged,
    AlignedA,
    AlignedB,
    Span,
    Frequencies,
}
pub struct VisionRuntime<'a> {
    // Drain the stream before dropping the BLAS handle and any buffer/weights.
    stream: LoadStream<'a>,
    ops: V41VisionOps<'a>,
    _workspace: DeviceAllocation<'a>,
    weights: NativeRtxTensors<'a>,
    fitq2: Option<Fitq2VisionBackend<'a>>,
    buffers: Vec<DeviceAllocation<'a>>,
    capacity: usize,
    fp32_attention: bool,
    ready: Option<V41ImageGrid>,
}
impl<'a> VisionRuntime<'a> {
    pub(super) fn names() -> Vec<String> {
        cuteafd_loader_deepseek::placement::families::deepseek_v41::weight_layout::vision_names()
    }
    fn buffer_sizes(capacity: usize) -> Result<Vec<usize>> {
        ensure!(
            (1..=V41VisionOps::MAX_PATCHES).contains(&capacity),
            "invalid vision patch capacity"
        );
        Ok(vec![
            capacity * 588 * 2,
            capacity * 2048,
            capacity * 2048,
            capacity * 6144,
            capacity * 2048,
            capacity * 2048,
            capacity * 2048,
            capacity * 2048,
            capacity * 5632 * 2,
            capacity * 2816 * 2,
            (capacity * 3072).max(1024 * 5120) * 4,
            capacity * 16 * 128 * 4,
            capacity * 16 * 128 * 2,
            1024 * 9216 * 2,
            1024 * 5120 * 2,
            1024 * 5120 * 2,
            1024 * 5120 * 2,
            16 * 4,
        ])
    }
    pub fn weight_bytes(catalog: &OfficialV41Catalog) -> Result<usize> {
        let names = Self::names();
        let fitq2 = catalog.fitq2();
        for name in &names {
            if let Some(stem) = name.strip_suffix(".weight") {
                if fitq2.is_some_and(|f| f.vision_fq6.contains_key(stem)) {
                    continue;
                }
            }
            ensure!(
                catalog.tensor(name)?.metadata.dtype == cuteafd_core::DType::Bf16,
                "vision tensor must retain BF16: {name}"
            );
        }
        Ok(Self::weight_layout(catalog)?.bytes())
    }
    fn weight_layout(catalog: &OfficialV41Catalog) -> Result<cuteafd_loader_placement::serving_capacity::WeightArenaLayout> {
        // One catalog recipe for the tower's arena and for admission (BF16 or native #1405 fq6).
        cuteafd_loader_deepseek::placement::families::deepseek_v41::weight_layout::vision_layout_from_catalog(catalog)
    }
    pub fn device_bytes(catalog: &OfficialV41Catalog, capacity: usize) -> Result<usize> {
        let fitq2_scratch = if catalog.fitq2().is_some_and(|f| !f.vision_fq6.is_empty()) {
            cuteafd_loader_deepseek::placement::families::deepseek_v41::resident::vision_fq6_scratch_bytes(
                capacity,
                true,
            )? as usize
        } else {
            0
        };
        Ok(Self::weight_bytes(catalog)?
            + Self::buffer_sizes(capacity)?.iter().sum::<usize>()
            + V41VisionOps::WORKSPACE_BYTES
            + fitq2_scratch)
    }
    pub fn new(
        lib: &'a NativeLibrary,
        catalog: &OfficialV41Catalog,
        capacity: usize,
        budget: usize,
    ) -> Result<Self> {
        Self::new_with_programs(lib, catalog, capacity, budget, None)
    }
    pub fn new_with_programs(
        lib: &'a NativeLibrary,
        catalog: &OfficialV41Catalog,
        capacity: usize,
        budget: usize,
        programs: Option<&'a Programs<'a>>,
    ) -> Result<Self> {
        ensure!(
            Self::device_bytes(catalog, capacity)? <= budget,
            "vision owner exceeds device budget"
        );
        let names = Self::names();
        let layout = Self::weight_layout(catalog)?;
        let device = Device { library: lib, id: lib.cuda_get_device()? };
        // VisionRuntime is constructed inside its owning encoder thread/device.
        let arena = crate::shared::memory::weight_arena::DeviceWeightArena::new(
            device, layout, ArenaTag::weights("v41/vision"))?;
        let (weights, fitq2) = if let Some(fitq2_cat) = catalog.fitq2().filter(|f| !f.vision_fq6.is_empty()) {
            use crate::shared::experts::rtx::dense::{DenseLoad, Job, Operand, Rect, Step as DenseStep, TRANSFORM_BYTES};
            use cuteafd_loader_io::formats::fitq2::FITQ2_FQ6_TILE_BYTES;

            let programs = programs
                .context("V4.1 FITQ 2.0 native #1405 fq6 vision requires PROGRAMS.json")?;
            let exact_names: Vec<String> = names
                .iter()
                .filter(|name| {
                    !name
                        .strip_suffix(".weight")
                        .is_some_and(|stem| fitq2_cat.vision_fq6.contains_key(stem))
                })
                .cloned()
                .collect();
            let weights = NativeRtxTensors::load_in(
                lib, catalog, &exact_names, NativeRtxTensors::plan(catalog, &exact_names)?, 16 << 20, Some(&arena),
            )?;
            let dense = DenseLoad::mount(lib);
            let load_stream = LoadStream {
                library: lib,
                raw: lib.cuda_stream_create()?,
            };
            let mut fq6_weights = BTreeMap::new();
            let staged = (|| -> Result<()> {
                for (stem, matrix) in &fitq2_cat.vision_fq6 {
                    let payload = weight_allocation(
                        device,
                        Some(&arena),
                        &format!("{stem}.payload"),
                        matrix.payload_bytes,
                        ArenaTag::weights("v41/vision"),
                    )?;
                    let suh = weight_allocation(
                        device,
                        Some(&arena),
                        &format!("{stem}.suh"),
                        matrix.suh_bytes,
                        ArenaTag::weights("v41/vision"),
                    )?;
                    let [n, k] = matrix.shape;
                    let k16 = k / 16;
                    let row_bytes = (n / 16) * FITQ2_FQ6_TILE_BYTES;
                    let per_k16 = (TRANSFORM_BYTES / row_bytes).max(1);
                    for kr in (0..k16).step_by(per_k16) {
                        let rows = per_k16.min(k16 - kr);
                        let rect = Rect::from_fitq2_part(
                            catalog.snapshot(),
                            &matrix.streams_part,
                            row_bytes,
                            kr..kr + rows,
                            0..row_bytes,
                        )?;
                        let dst = crate::shared::prefix::view(
                            payload.buffer,
                            kr * row_bytes,
                            rows * row_bytes,
                        )?;
                        dense.step(
                            DenseStep {
                                device: device.id,
                                rects: vec![rect],
                                jobs: vec![Job::Fitq2VisionFq6Tiles { dst }],
                            },
                            load_stream.raw,
                        )?;
                    }
                    let s_row_bytes = n * 4;
                    let s_row_rect = Rect::from_fitq2_part(
                        catalog.snapshot(),
                        &matrix.s_row_part,
                        s_row_bytes,
                        0..1,
                        0..s_row_bytes,
                    )?;
                    let s_row_dst = crate::shared::prefix::view(
                        payload.buffer,
                        matrix.tiles_bytes,
                        s_row_bytes,
                    )?;
                    dense.operand(Operand {
                        device: device.id,
                        buffer: s_row_dst,
                        lands: vec![(s_row_rect, 0)],
                        bytes: s_row_bytes,
                    })?;
                    let in_len = usize::try_from(matrix.in_signs_part.byte_length)?;
                    let in_rect = Rect::from_fitq2_part(
                        catalog.snapshot(),
                        &matrix.in_signs_part,
                        in_len,
                        0..1,
                        0..in_len,
                    )?;
                    dense.step(
                        DenseStep {
                            device: device.id,
                            rects: vec![in_rect],
                            jobs: vec![Job::Fitq2SignsF16 {
                                range: 0..k,
                                total: k,
                                dst: suh.buffer,
                            }],
                        },
                        load_stream.raw,
                    )?;
                    fq6_weights.insert(
                        stem.clone(),
                        Fitq2VisionWeight {
                            payload,
                            suh,
                            shape: [n, k],
                        },
                    );
                }
                Ok(())
            })();
            // SAFETY: local load stream drained before dropping on both success and failure.
            let sync = unsafe { lib.cuda_stream_synchronize(load_stream.raw) };
            staged.and(sync)?;
            let scratch_bytes = cuteafd_loader_deepseek::placement::families::deepseek_v41::resident::vision_fq6_scratch_bytes(
                capacity,
                true,
            )? as usize;
            let scratch = DeviceAllocation::new(lib, scratch_bytes, Tag::workspace("v41/vision"))?;
            let aligner_rows = capacity.div_ceil(9);
            let mut bound = BTreeMap::new();
            for (k, n, aligner, has_bias) in [
                (1024, 3072, false, true),
                (1024, 1024, false, true),
                (1024, 5632, false, false),
                (2816, 1024, false, false),
                (9216, 5120, true, true),
                (5120, 5120, true, true),
            ] {
                let min_rows = if aligner { aligner_rows } else { capacity };
                let prog = Fitq2Fq6VisionProgram::load(
                    programs,
                    Fitq2Fq6VisionSpec {
                        k,
                        n,
                        rot_in: 128,
                        min_rows,
                        precision: "a8",
                        has_bias,
                    },
                )?;
                ensure!(
                    prog.scratch_bytes() <= scratch.buffer.bytes,
                    "native #1405 fq6 vision program ({k}x{n}) needs {} B scratch, admitted {} B",
                    prog.scratch_bytes(),
                    scratch.buffer.bytes
                );
                bound.insert((k, n, has_bias), prog);
            }
            (
                weights,
                Some(Fitq2VisionBackend {
                    weights: fq6_weights,
                    programs: bound,
                    scratch,
                }),
            )
        } else {
            let weights = NativeRtxTensors::load_in(
                lib, catalog, &names, NativeRtxTensors::plan(catalog, &names)?, 16 << 20, Some(&arena),
            )?;
            (weights, None)
        };
        super::weight_layout::probe_weights(lib, &[device.id], "v41/vision-weights-loaded", |inventory| {
            weights.inventory(inventory)?;
            if let Some(fitq2) = &fitq2 {
                for (stem, weight) in &fitq2.weights {
                    weight.payload.inventory(inventory, &format!("{stem}.payload"))?;
                    weight.suh.inventory(inventory, &format!("{stem}.suh"))?;
                }
            }
            Ok(())
        })?;
        let workspace = DeviceAllocation::new(lib, V41VisionOps::WORKSPACE_BYTES, Tag::workspace("v41/vision"))?;
        let ops = unsafe { lib.v41_vision_ops(workspace.buffer)? };
        let buffers = Self::buffer_sizes(capacity)?
            .into_iter()
            .map(|n| DeviceAllocation::new(lib, n, Tag::workspace("v41/vision")))
            .collect::<Result<Vec<_>>>()?;
        let stream = LoadStream {
            library: lib,
            raw: lib.cuda_stream_create()?,
        };
        let value = Self {
            stream,
            ops,
            _workspace: workspace,
            weights,
            fitq2,
            buffers,
            capacity,
            fp32_attention: false,
            ready: None,
        };
        let frequencies: Vec<u8> = (0..16)
            .flat_map(|i| (1.0f32 / 10000.0f32.powf(i as f32 / 16.0)).to_le_bytes())
            .collect();
        lib.copy_h2d(value.buffer(Slot::Frequencies), &frequencies)?;
        Ok(value)
    }
    fn buffer(&self, slot: Slot) -> Buffer {
        self.buffers[slot as usize].buffer
    }
    fn linear(
        &self,
        input: Slot,
        name: &str,
        bias: bool,
        output: Slot,
        rows: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        if let Some(fitq2) = &self.fitq2 {
            if let Some(weight) = fitq2.weights.get(name) {
                ensure!(
                    weight.shape == [n, k],
                    "{name}: native fq6 vision weight shape {:?} != [{n}, {k}]",
                    weight.shape
                );
                let program = fitq2
                    .programs
                    .get(&(k, n, bias))
                    .with_context(|| format!("{name}: missing bound #1405 fq6 vision program ({k}x{n}, bias={bias})"))?;
                let bias_buf = if bias {
                    Some(self.weights.get(&format!("{name}.bias"))?)
                } else {
                    None
                };
                let x = crate::shared::prefix::view(self.buffer(input), 0, rows * k * 2)?;
                let y = crate::shared::prefix::view(self.buffer(output), 0, rows * n * 2)?;
                // SAFETY: all input, weight, bias, scratch, and output buffers live on the current
                // device and stay valid until `self.stream` drains at the end of `encode_patches`.
                return unsafe {
                    program.launch(
                        x,
                        weight.suh.buffer,
                        weight.payload.buffer,
                        bias_buf,
                        fitq2.scratch.buffer,
                        y,
                        rows,
                        self.stream.raw,
                    )
                };
            }
        }
        unsafe {
            self.ops.linear(
                self.buffer(input),
                self.weights.get(&format!("{name}.weight"))?,
                if bias {
                    Some(self.weights.get(&format!("{name}.bias"))?)
                } else {
                    None
                },
                self.buffer(Slot::Linear),
                self.buffer(output),
                rows,
                k,
                n,
                self.stream.raw,
            )
        }
    }
    fn norm(&self, input: Slot, name: &str, output: Slot, rows: usize) -> Result<()> {
        unsafe {
            self.ops.norm(
                self.buffer(input),
                self.weights.get(name)?,
                self.buffer(output),
                rows,
                self.stream.raw,
            )
        }
    }
    fn element(
        &self,
        input: Slot,
        other: Option<Slot>,
        output: Slot,
        rows: usize,
        mode: i32,
    ) -> Result<()> {
        unsafe {
            self.ops.element(
                self.buffer(input),
                other.map(|s| self.buffer(s)),
                self.buffer(output),
                rows,
                mode,
                self.stream.raw,
            )
        }
    }
    fn synchronize(&self) -> Result<()> {
        unsafe { self.stream.library.cuda_stream_synchronize(self.stream.raw) }
    }
    /// Returns a completed span borrowed from this owner's reusable device storage.
    /// Copy or consume it before encoding another image or dropping this owner.
    pub fn encode(&mut self, image: &V41Image) -> Result<Buffer> {
        self.encode_patches(image.patches(), image.grid(), None)
    }
    pub(super) fn stream(&self) -> &LoadStream<'a> {
        &self.stream
    }

    // Optional observer is only for numerical qualification, and sees completed
    // outputs. Normal execution queues the entire image before one final drain.
    pub(super) fn encode_patches(
        &mut self,
        patches: &[u8],
        grid: V41ImageGrid,
        mut observer: Option<&mut dyn FnMut(&str, Buffer) -> Result<()>>,
    ) -> Result<Buffer> {
        self.ready = None;
        let rows = grid
            .vit_height
            .checked_mul(grid.vit_width)
            .ok_or_else(|| anyhow::anyhow!("vision grid overflow"))?;
        ensure!(
            grid.vit_height > 0
                && grid.vit_width > 0
                && rows <= self.capacity
                && grid.llm_height == grid.vit_height.div_ceil(3)
                && grid.llm_width == grid.vit_width.div_ceil(3)
                && grid.tokens() <= 1024
                && patches.len() == rows * 588 * 2,
            "invalid vision patches or grid"
        );
        let mut destination = self.buffer(Slot::Patches);
        destination.bytes = patches.len();
        self.stream.library.copy_h2d(destination, patches)?;
        let run = (|| -> Result<()> {
            let observe = |name: &str,
                           slot: Slot,
                           count: usize,
                           observer: &mut Option<&mut dyn FnMut(&str, Buffer) -> Result<()>>|
             -> Result<()> {
                if let Some(observer) = observer.as_deref_mut() {
                    self.synchronize()?;
                    let mut buffer = self.buffer(slot);
                    buffer.bytes = count;
                    observer(name, buffer)?;
                }
                Ok(())
            };
            self.linear(
                Slot::Patches,
                "vision.patch_embed.proj",
                true,
                Slot::Hidden,
                rows,
                588,
                1024,
            )?;
            observe("patch", Slot::Hidden, rows * 2048, &mut observer)?;
            for layer in 0..32 {
                let prefix = format!("vision.blocks.{layer}");
                self.norm(
                    Slot::Hidden,
                    &format!("{prefix}.norm1.weight"),
                    Slot::Norm,
                    rows,
                )?;
                self.linear(
                    Slot::Norm,
                    &format!("{prefix}.attn.wqkv"),
                    true,
                    Slot::Qkv,
                    rows,
                    1024,
                    3072,
                )?;
                unsafe {
                    self.ops.rope(
                        self.buffer(Slot::Qkv),
                        self.buffer(Slot::Frequencies),
                        self.buffer(Slot::Q),
                        self.buffer(Slot::K),
                        self.buffer(Slot::V),
                        grid.vit_height,
                        grid.vit_width,
                        self.stream.raw,
                    )?;
                }
                unsafe {
                    self.ops.attention(
                        self.buffer(Slot::Q),
                        self.buffer(Slot::K),
                        self.buffer(Slot::V),
                        self.buffer(Slot::Scores),
                        self.buffer(Slot::ValueOrProbability),
                        self.buffer(Slot::Linear),
                        self.buffer(Slot::Attention),
                        rows,
                        self.fp32_attention,
                        self.stream.raw,
                    )?;
                }
                self.linear(
                    Slot::Attention,
                    &format!("{prefix}.attn.wo"),
                    true,
                    Slot::Norm,
                    rows,
                    1024,
                    1024,
                )?;
                self.element(Slot::Hidden, Some(Slot::Norm), Slot::Hidden, rows, 0)?;
                self.norm(
                    Slot::Hidden,
                    &format!("{prefix}.norm2.weight"),
                    Slot::Norm,
                    rows,
                )?;
                self.linear(
                    Slot::Norm,
                    &format!("{prefix}.mlp.w1"),
                    false,
                    Slot::Gates,
                    rows,
                    1024,
                    5632,
                )?;
                self.element(Slot::Gates, None, Slot::Activated, rows, 1)?;
                self.linear(
                    Slot::Activated,
                    &format!("{prefix}.mlp.w2"),
                    false,
                    Slot::Norm,
                    rows,
                    2816,
                    1024,
                )?;
                self.element(Slot::Hidden, Some(Slot::Norm), Slot::Hidden, rows, 0)?;
                observe(
                    &format!("block-{layer}"),
                    Slot::Hidden,
                    rows * 2048,
                    &mut observer,
                )?;
            }
            self.norm(Slot::Hidden, "vision.norm.weight", Slot::Norm, rows)?;
            observe("norm", Slot::Norm, rows * 2048, &mut observer)?;
            let aligned = grid.llm_height * grid.llm_width;
            unsafe {
                self.ops.merge(
                    self.buffer(Slot::Norm),
                    self.buffer(Slot::Merged),
                    grid.vit_height,
                    grid.vit_width,
                    self.stream.raw,
                )?;
            }
            observe("merged", Slot::Merged, aligned * 18432, &mut observer)?;
            self.linear(
                Slot::Merged,
                "aligner.w1",
                true,
                Slot::AlignedA,
                aligned,
                9216,
                5120,
            )?;
            self.element(Slot::AlignedA, None, Slot::AlignedA, aligned, 2)?;
            self.linear(
                Slot::AlignedA,
                "aligner.w2",
                true,
                Slot::AlignedB,
                aligned,
                5120,
                5120,
            )?;
            observe("aligned", Slot::AlignedB, aligned * 10240, &mut observer)?;
            unsafe {
                self.ops.span(
                    self.buffer(Slot::AlignedB),
                    self.weights.get("image_start")?,
                    self.weights.get("image_newline")?,
                    self.weights.get("image_end")?,
                    self.buffer(Slot::Span),
                    grid.llm_height,
                    grid.llm_width,
                    self.stream.raw,
                )?;
            }
            Ok(())
        })();
        // Drain even on a failed launch before allowing buffers to be reused.
        run.and(self.synchronize())?;
        self.ready = Some(grid);
        let mut output = self.buffer(Slot::Span);
        output.bytes = grid.tokens() * 10240;
        Ok(output)
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod push_tests {
    use super::*;
    use anyhow::Context;

    /// The coordinator-local tower's serving constructor recorded (as its owner
    /// thread does under push) and replayed through one committed coordinator
    /// rank must land byte-identical owners to the mount, without a payload read.
    #[test]
    #[ignore = "requires CUTEAFD_PUSH_V41 (SparkNest V4.1 snapshot), CUTEAFD_NATIVE_LIB and an RTX GPU"]
    fn installed_vision_tower_push_matches_mount_byte_for_byte() -> Result<()> {
        use crate::shared::{experts::rtx::dense, memory::device::Device};
        let Some(snapshot) = std::env::var_os("CUTEAFD_PUSH_V41").map(std::path::PathBuf::from) else { return Ok(()) };
        // SAFETY: the slot's native library, loaded once for this test process.
        let lib = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        lib.cuda_set_device(0)?;
        let names: std::collections::HashSet<String> = VisionRuntime::names().into_iter().collect();
        let catalog = cuteafd_loader_placement::read_official_v41_role_catalog(&snapshot, "vision", |name| names.contains(name))?;
        let (root, _) = cuteafd_loader_placement::push_load::namespace(&snapshot).context("V4.1 outside SparkNest")?;
        let capacity = 1024;
        let bytes = VisionRuntime::device_bytes(&catalog, capacity)?;
        let mounted = VisionRuntime::new(&lib, &catalog, capacity, bytes)?;
        let (pushed, records) = dense::recording(|| VisionRuntime::new(&lib, &catalog, capacity, bytes))?;
        anyhow::ensure!(records.steps.is_empty() && records.finishes.is_empty() && !records.operands.is_empty(),
            "the tower records only direct BF16 operands");
        let staging = dense::RankLayout::new(records.operands.clone(), Vec::new(), 0)?.host_staging;
        anyhow::ensure!(staging.bytes()? == 0, "the tower adds no dense pinned staging");
        // Through the same address-only hand-off the owner thread uses.
        let sent = crate::shared::vision::push::Contribution::send_records(records.clone())?;
        let (contribution, _owner) = crate::shared::vision::push::Contribution::recorded(sent, std::sync::mpsc::channel().0,
            std::sync::mpsc::sync_channel(1).1, std::thread::spawn(|| ()))?;
        let replayed = contribution.records();
        anyhow::ensure!(replayed.operands.len() == records.operands.len(), "hand-off lost operands");
        drop(contribution);
        let sockets = tempfile::tempdir()?;
        crate::shared::experts::rtx::push::tests::receive_pushed(Device { library: &lib, id: 0 }, None, &root,
            sockets.path(), &replayed, None, 0, 0)?;
        let digest = |runtime: &VisionRuntime<'_>| -> Result<Vec<(String, Vec<u8>)>> {
            let mut out = Vec::new();
            let mut error = None;
            runtime.weights.visit("", &mut |name, buffer| {
                let mut bytes = vec![0u8; buffer.bytes];
                match lib.copy_d2h_quiescent(&mut bytes, buffer) { Ok(()) => out.push((name, bytes)), Err(e) => error = Some(e) }
            });
            error.map_or(Ok(out), Err)
        };
        let (expected, actual) = (digest(&mounted)?, digest(&pushed)?);
        anyhow::ensure!(expected.len() == actual.len() && expected.len() == names.len(), "tower owner inventories differ");
        let mut identical = 0usize;
        for ((name, mount), (other, push)) in expected.iter().zip(&actual) {
            anyhow::ensure!(name == other && mount == push, "pushed {name} differs from the mount");
            identical += mount.len();
        }
        eprintln!("V4.1 vision: {} operands, {} owners, {identical} B byte-identical; dense staging 0 B",
            records.operands.len(), expected.len());
        Ok(())
    }
}
