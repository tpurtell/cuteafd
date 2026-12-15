//! Native EXL3 dense projections for Step-5 (K6 target core, K4 MTP): each
//! replaces one BF16 `(x, w, out)` projection launch with the shared trellis
//! input/core/output programs. Weights stay compressed; scratch is one admitted
//! serialized owner per device and lane.
use crate::shared::dense_trellis::{CoreWeightLayout, CoreWeights, Projection, ProjectionLayout, ProjectionScratch};
use crate::shared::memory::device::Device;
use crate::shared::memory::{receipts::Inventory, weight_arena::{DeviceWeightArena, weight_allocation}};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{dense_trellis::TrellisDType, programs::Programs, CuteafdDeviceBuffer as Buffer};
use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
use cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout;
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use cuteafd_loader_step5::plan::families::step5::coordinator::RankWeightLayout;
use std::{collections::BTreeMap, ffi::c_void, rc::Rc};
use cuteafd_core::memory_layout::ArenaTag;

/// One resident native projection and its resolved programs.
pub(super) enum NativeLinear<'a> {
    Trellis {weights:CoreWeights<'a>,projection:Projection<'a>},
    Fp8 {weights:crate::shared::memory::device::Allocation<'a>,
        layout:cuteafd_loader_placement::formats::native_attention::NativeLayout,
        projection:cuteafd_ffi::native_attention::Fp8Projections<'a>,library:&'a cuteafd_ffi::NativeLibrary},
}
impl<'a> NativeLinear<'a> {
    pub(super) fn shape(&self)->[usize;2] {match self {Self::Trellis {weights,..}=>weights.shape,Self::Fp8 {layout,..}=>layout.shape}}
    pub(super) fn side(&self)->TrellisSide {match self {Self::Trellis {weights,..}=>weights.side,
        Self::Fp8 {layout,..}=>if layout.ranks>1 && layout.split==cuteafd_loader_placement::formats::trellis_core::CoreSplit::Input {
            TrellisSide::Input } else {TrellisSide::Output}}}
    pub(super) fn inventory(&self,inventory:&mut Inventory<'_>,name:&str)->Result<()> {
        match self {
            Self::Trellis {weights,..}=>for (part,owner) in [("trellis",&weights.payload),("suh",&weights.suh),("svh",&weights.svh)] {
                owner.inventory(inventory,&format!("{name}.{part}"))?;
            },
            Self::Fp8 {weights,..}=>weights.inventory(inventory,&format!("{name}.fp8"))?,
        }
        Ok(())
    }
    // Every route reads the bucketed capture's live header, if any
    // (`live_rows::current`): the #309 live wrappers fall back to the exact
    // route on null and refuse to without their twin on non-null.
    fn fp8_launch(&self,rows:usize,input:Buffer,output:Buffer,scratch:&ProjectionScratch<'_>,stream:*mut c_void)->Result<()> {
        let Self::Fp8 {weights,layout,projection,..}=self else {anyhow::bail!("not a nativeFP8linear")};
        let [n,k]=layout.shape;
        let (values,scales)=super::weights::fp8_buffers(weights.buffer,&[n,k])?;
        // SAFETY: caller retains typed buffers, final arena weights and lane-private scratch through drain;
        // a live header outlives every replay of the capture that records it.
        unsafe {projection.launch_live(input.ptr,values.ptr,scales.ptr,output,scratch.buffers["fp8"],rows,k,n,
            super::live_rows::current(),stream)?;}
        Ok(())
    }
    pub(super) fn launch(&self,rows:usize,input:Buffer,output:Buffer,scratch:&ProjectionScratch<'_>,stream:*mut c_void)->Result<()> {
        ensure!(self.side()==TrellisSide::Output,"K-split native projection requires peer reduction");
        match self {Self::Trellis {weights,projection}=>match super::live_rows::current_header() {
                None=>projection.local(rows,input,weights,scratch,output,stream),
                Some(header)=>projection.local_live(rows,input,weights,scratch,output,Some(header),stream)},
            Self::Fp8 {..}=>self.fp8_launch(rows,input,output,scratch,stream)}
    }
    pub(super) fn partial(&self,rows:usize,input:Buffer,output:Buffer,scratch:&ProjectionScratch<'_>,stream:*mut c_void)->Result<()> {
        ensure!(self.side()==TrellisSide::Input && output.bytes>=rows*self.shape()[0]*4,"native split output geometry");
        match self {Self::Trellis {weights,projection}=>match super::live_rows::current_header() {
                None=>projection.core_into(rows,input,weights,scratch,output,stream),
                Some(header)=>projection.core_into_live(rows,input,weights,scratch,output,Some(header),stream)},
            Self::Fp8 {..}=>self.fp8_launch(rows,input,output,scratch,stream)}
    }
    pub(super) fn egress(&self,rows:usize,sum:Buffer,output:Buffer,stream:*mut c_void)->Result<()> {
        match self {Self::Trellis {weights,projection}=>{projection.program.output_live(rows,sum,weights.svh.buffer,output,
                super::live_rows::current_header(),stream)?;Ok(())},
            Self::Fp8 {library,..}=>{
                ensure!(super::live_rows::current().is_null(),"Step-5 FP8 split egress has no live route");
                // SAFETY: caller orders reduction before narrowing disjoint retained row views.
                unsafe {library.cuda_f32_to_bf16_async(sum,output,rows*self.shape()[0],stream)}
            }}
    }
    /// Live programs a bucketed section launching this projection up to `rows` lacks.
    pub(super) fn missing_live(&self,rows:usize)->Vec<String> {
        match self {
            Self::Trellis {weights,projection}=>{
                let route = match weights.side {
                    TrellisSide::Output=>cuteafd_ffi::dense_trellis::TrellisRoute::Local,
                    TrellisSide::Input=>cuteafd_ffi::dense_trellis::TrellisRoute::Core,
                };
                let mut missing = projection.missing_live(route, rows);
                if weights.side == TrellisSide::Input {
                    missing.extend(projection.program.missing_output_live_for(rows));
                }
                missing
            }
            Self::Fp8 {projection,..}=>projection.missing_live(),
        }
    }
    fn scratch_layout(&self,rows:usize)->Result<ProjectionScratchLayout> {
        match self {Self::Trellis {weights,projection}=>ProjectionScratchLayout::new_with_fused(weights.shape[1],weights.shape[0],rows,projection.program.has_fused()),
            Self::Fp8 {..}=>Ok(ProjectionScratchLayout {rows,extents:BTreeMap::from([("fp8",256)])})}
    }
    pub(super) fn decode_route_thresholds(&self, max_rows: usize) -> Result<Vec<usize>> {
        match self {
            Self::Trellis { weights, projection } => {
                let route = match weights.side {
                    TrellisSide::Output => cuteafd_ffi::dense_trellis::TrellisRoute::Local,
                    TrellisSide::Input => cuteafd_ffi::dense_trellis::TrellisRoute::Core,
                };
                Ok(projection.program.decode_route_thresholds(route, max_rows)?)
            }
            Self::Fp8 { .. } => Ok(Vec::new()),
        }
    }
}

/// A layer's native operands by checkpoint `.weight` name.
#[derive(Default)]
pub(super) struct NativeLayer<'a> {
    pub(super) linears: BTreeMap<String, Rc<NativeLinear<'a>>>,
}

impl<'a> NativeLayer<'a> {
    pub(super) fn get(&self, name: &str) -> Option<&NativeLinear<'a>> {
        self.linears.get(name).map(Rc::as_ref)
    }
    pub(super) fn is_empty(&self) -> bool { self.linears.is_empty() }

    /// Loads exactly the layout's native owners whose names match `select`.
    pub(super) fn load(device: Device<'a>, programs: &'a Programs<'a>, checkpoint: &Checkpoint,
        layout: &RankWeightLayout, rows: usize, select: impl Fn(&str) -> bool, arena: Option<&DeviceWeightArena<'a>>) -> Result<Self> {
        let mut linears = BTreeMap::new();
        for (name, core) in layout.core.iter().filter(|(name, _)| select(name)) {
            let core = CoreWeightLayout::from_shared(core.clone());
            let weights = read_core(device, checkpoint, &core, arena)?;
            let side = if core.side == TrellisSide::Input { 2 } else { 1 };
            let output = if core.shape[0] == 128896 { TrellisDType::F32 } else { TrellisDType::Bf16 };
            let projection = device.run(|| Projection::load_geometry_bits(programs, core.shape[1], core.shape[0],
                side, core.bits, crate::shared::dense_trellis::codebook(&weights), rows, output))?;
            linears.insert(name.clone(), Rc::new(NativeLinear::Trellis {weights,projection}));
        }
        for operand in layout.operands.iter().filter(|operand|operand.fp8() && select(&operand.name)) {
            let native=operand.native_layout(layout.rank,layout.ranks)?;
            let output=if native.ranks>1 && native.split==cuteafd_loader_placement::formats::trellis_core::CoreSplit::Input {
                cuteafd_ffi::draft_projection::ProjectionOutput::F32
            } else {cuteafd_ffi::draft_projection::ProjectionOutput::Bf16};
            let projection=device.run(||Ok(cuteafd_ffi::native_attention::Fp8Projections::load(programs,
                &[(native.shape[1],native.shape[0])],rows,output)?))?;
            ensure!(projection.scratch_bytes(native.shape[1],native.shape[0])?==256,"StepFP8scratch differs from admission");
            let weights=super::weights::load_operand(device,checkpoint,layout,operand,arena)?;
            linears.insert(operand.name.clone(),Rc::new(NativeLinear::Fp8 {weights,layout:native,projection,library:device.library}));
        }
        Ok(Self { linears })
    }

    /// The serialized scratch these projections need at `rows` live rows.
    pub(super) fn scratch_layout(&self, rows: usize) -> Result<Option<ProjectionScratchLayout>> {
        let mut merged: Option<ProjectionScratchLayout> = None;
        for linear in self.linears.values() {
            let next=linear.scratch_layout(rows)?;
            match &mut merged { Some(layout) => layout.merge(&next)?, None => merged = Some(next) }
        }
        Ok(merged)
    }
}

fn read_core<'a>(device: Device<'a>, checkpoint: &Checkpoint, layout: &CoreWeightLayout, arena: Option<&DeviceWeightArena<'a>>) -> Result<CoreWeights<'a>> {
    let dense = crate::shared::experts::rtx::dense::DenseLoad::mount(device.library);
    device.run(|| layout.load_recorded_with(device, checkpoint, &dense, std::ptr::null_mut(),
        |name, bytes| weight_allocation(device, arena, name, bytes, ArenaTag::weights("step5/target"))))
}

/// Per-device lane scratch shared by every native projection on that lane.
pub(super) struct NativeScratch<'a> {
    pub(super) scratch: ProjectionScratch<'a>,
    pub(super) layout: ProjectionScratchLayout,
    tag: crate::shared::memory::Tag,
}
impl<'a> NativeScratch<'a> {
    pub(super) fn allocate(device: Device<'a>, layout: &ProjectionScratchLayout, tag: crate::shared::memory::Tag) -> Result<Self> {
        let owned = ProjectionLayout { extents: layout.extents.clone(), rows: layout.rows };
        Ok(Self { scratch: owned.allocate_packed(device, tag)?, layout: layout.clone(), tag })
    }
    /// A private copy for another concurrently running lane.
    pub(super) fn sibling(&self, device: Device<'a>) -> Result<std::rc::Rc<Self>> {
        Ok(std::rc::Rc::new(Self::allocate(device, &self.layout, self.tag)?))
    }
}

/// Native q/k/v/o for one attention owner; `o` is input-split on head-split ranks.
pub(super) struct NativeAttention<'a> {
    pub(super) qkv: Option<[NativeLinear<'a>; 3]>,
    pub(super) o: Option<NativeLinear<'a>>,
}

/// Operand slots (input norm, q, k, v, q_norm, k_norm, g, o) the native core replaces.
pub(super) const ATTENTION_SLOTS: [usize; 4] = [1, 2, 3, 7];

/// Retained operand slots and native linears of one owner, in load order.
pub(super) fn inventory_owner<'w, 'a: 'w>(inventory: &mut Inventory<'_>, prefix: &str,
    weights: impl IntoIterator<Item = Option<&'w crate::shared::memory::device::Allocation<'a>>>,
    native: &[&NativeLinear<'_>]) -> Result<()> {
    for (slot, weight) in weights.into_iter().enumerate() {
        if let Some(weight) = weight { weight.inventory(inventory, &format!("{prefix}.operand{slot}"))?; }
    }
    for (index, linear) in native.iter().enumerate() {
        linear.inventory(inventory, &format!("{prefix}.native{index}"))?;
    }
    Ok(())
}

impl<'a> NativeAttention<'a> {
    pub(super) fn inventory(&self, inventory: &mut Inventory<'_>, prefix: &str) -> Result<()> {
        for (linear, p) in self.qkv.iter().flatten().zip(["q", "k", "v"]) {
            linear.inventory(inventory, &format!("{prefix}.{p}_proj"))?;
        }
        if let Some(o) = &self.o { o.inventory(inventory, &format!("{prefix}.o_proj"))?; }
        Ok(())
    }

    /// Q/K/V share one route; the output projection may retain native BF16.
    pub(super) fn load(device: Device<'a>, programs: &'a Programs<'a>, checkpoint: &Checkpoint,
        layout: &RankWeightLayout, layer: usize, rows: usize, q: usize, kv: usize, hidden: usize, arena: Option<&DeviceWeightArena<'a>>)
        -> Result<Option<Self>> {
        let names = ["q", "k", "v", "o"].map(|p| format!("model.layers.{layer}.self_attn.{p}_proj.weight"));
        let present = names.iter().filter(|name| layout.native_projection(name)).count();
        if present == 0 { return Ok(None); }
        let qkv = names[..3].iter().filter(|name| layout.native_projection(name)).count();
        ensure!(matches!(qkv, 0 | 3), "Step-5 layer {layer} attention requires complete EXL3 q/k/v");
        let mut core = NativeLayer::load(device, programs, checkpoint, layout, rows, |name| names.iter().any(|n| n == name), arena)?;
        let mut take = |name: &str| -> Result<NativeLinear<'a>> {
            Rc::try_unwrap(core.linears.remove(name).context("native attention operand")?)
                .map_err(|_| anyhow::anyhow!("native attention operand aliased"))
        };
        let has_o = layout.native_projection(&names[3]);
        let attention = Self { qkv: if qkv == 3 { Some([take(&names[0])?, take(&names[1])?, take(&names[2])?]) } else { None },
            o: if has_o { Some(take(&names[3])?) } else { None } };
        let split = attention.o.as_ref().is_some_and(|o| o.side() == TrellisSide::Input);
        ensure!(attention.qkv.as_ref().is_none_or(|linears| linears.iter().zip([q, kv, kv])
                .all(|(linear, n)| linear.shape() == [n, hidden] && linear.side() == TrellisSide::Output))
            && attention.o.as_ref().is_none_or(|o| o.shape() == [hidden, q]),
            "Step-5 layer {layer} native attention geometry (split o={split})");
        Ok(Some(attention))
    }

    pub(super) fn scratch_layout(&self, rows: usize) -> Result<ProjectionScratchLayout> {
        let mut merged = None::<ProjectionScratchLayout>;
        for linear in self.qkv.iter().flatten().chain(self.o.iter()) {
            let next=linear.scratch_layout(rows)?;
            match &mut merged { Some(layout) => layout.merge(&next)?, None => merged = Some(next) }
        }
        merged.context("native attention scratch")
    }

    pub(super) fn decode_route_thresholds(&self, max_rows: usize) -> Result<Vec<usize>> {
        let mut edges = Vec::new();
        for linear in self.qkv.iter().flatten().chain(self.o.iter()) {
            edges.extend(linear.decode_route_thresholds(max_rows)?);
        }
        edges.sort_unstable();
        edges.dedup();
        Ok(edges)
    }

    pub(super) fn missing_live(&self, rows: usize) -> Vec<String> {
        self.qkv.iter().flatten().chain(self.o.iter()).flat_map(|linear| linear.missing_live(rows)).collect()
    }
}

/// Mixed-attention O keeps the selected storage and typed output together.
pub(super) enum OutputProjection<'a> {
    Bf16(cuteafd_ffi::draft_projection::DraftProjections<'a>),
    Fp8 { program: cuteafd_ffi::native_attention::Fp8Projections<'a>,
        output: cuteafd_ffi::draft_projection::ProjectionOutput },
}
impl<'a> OutputProjection<'a> {
    pub(super) fn load(programs: &'a Programs<'a>, layout: &RankWeightLayout, layer: usize,
        rows: usize, k: usize, n: usize, output: cuteafd_ffi::draft_projection::ProjectionOutput,
        scratch_bytes: usize) -> Result<Self> {
        let name = format!("model.layers.{layer}.self_attn.o_proj.weight");
        let operand = layout.operands.iter().find(|w| w.name == name).context("selected native O")?;
        if operand.dtype != cuteafd_core::DType::F8E4M3 {
            return Ok(Self::Bf16(cuteafd_ffi::draft_projection::DraftProjections::load_with_output(
                programs, &[(k, n)], rows, output)?));
        }
        let program = cuteafd_ffi::native_attention::Fp8Projections::load(programs, &[(k,n)], rows, output)?;
        ensure!(program.scratch_bytes(k,n)? <= scratch_bytes, "FP8 O manifest scratch exceeds named output scratch plane");
        Ok(Self::Fp8 { program, output })
    }

    pub(super) fn output(&self) -> cuteafd_ffi::draft_projection::ProjectionOutput {
        match self { Self::Bf16(program) => program.output(), Self::Fp8 { output, .. } => *output }
    }

    pub(super) fn missing_live(&self) -> Vec<String> {
        match self { Self::Bf16(program) => program.missing_live(), Self::Fp8 { program, .. } => program.missing_live() }
    }

    /// Row-tiled breakpoints of the BF16 route below `max_rows` (FP8 decodes one route to 64 rows).
    pub(super) fn decode_route_thresholds(&self, max_rows: usize) -> Vec<usize> {
        match self { Self::Bf16(program) => program.decode_route_thresholds(max_rows), Self::Fp8 { .. } => Vec::new() }
    }

    pub(super) fn launch(&self, input: *const c_void, weight: Buffer, out: Buffer,
        scratch: Buffer, rows: usize, k: usize, n: usize, stream: *mut c_void) -> Result<()> {
        match self {
            Self::Bf16(program) => {
                // SAFETY: caller retains admitted BF16 input, weight and typed output until stream drain;
                // a bucketed capture's live header outlives its replays.
                unsafe { program.launch_live(input, weight.ptr, out, rows, k, n, super::live_rows::current(), stream)?; }
            }
            Self::Fp8 { program, .. } => {
                let (values, scales) = super::weights::fp8_buffers(weight, &[n,k])?;
                // Dedicated lane-local scratch stays disjoint from every attention plane.
                // SAFETY: disjoint admitted input/output/final weights and lane-local scratch,
                // retained by the lane through stream drainage; no hot-path allocation.
                unsafe { program.launch_live(input, values.ptr, scales.ptr, out, scratch, rows, k, n,
                    super::live_rows::current(), stream)?; }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod push_tests {
    use super::*;
    use crate::shared::{checkpoint_read, experts::rtx::{dense,
        push::tests::receive_pushed}};
    use cuteafd_loader::plan::testing;
    use cuteafd_loader_io::formats::exl3_storage::Exl3Codebook;
    use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
    use std::{fs::File, os::unix::fs::FileExt};

    #[test]
    fn native_core_push_is_current_mount_exact_without_receiver_reads() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        // Deep Cargo target paths exceed sockaddr_un's 107-byte path limit.
        let builds = cuteafd_core::paths::builds_root().context("CuteAFD builds root unavailable")?;
        cuteafd_core::paths::assert_safe_build_filesystem(&builds).map_err(anyhow::Error::msg)?;
        std::fs::create_dir_all(&builds)?;
        let sockets = tempfile::tempdir_in(builds)?;
        for bits in [6, 8] {
            let root = tempfile::tempdir_in(fixture.directory())?;
            let stem = "model.layers.0.self_attn.q_proj";
            let tensors = testing::exl3(stem, 256, 256, bits);
            let (config, _) = testing::step5_fixture("bf16");
            testing::write_snapshot(root.path(), &config, &tensors, None);
            let checkpoint = Checkpoint::open(root.path())?;
            for tensor in &checkpoint.tensors {
                let bytes = if tensor.meta.name.ends_with(".mcg") {
                    Exl3Codebook::Mcg.multiplier().to_le_bytes().to_vec()
                } else {
                    (0..tensor.meta.byte_length).map(|i| (i.wrapping_mul(37) >> 3) as u8 ^ 0x5a).collect()
                };
                File::options().write(true).open(root.path().join(&tensor.shard))?
                    .write_all_at(&bytes, tensor.meta.byte_offset)?;
            }
            for (side, ranks) in [(TrellisSide::Output, 1), (TrellisSide::Output, 2), (TrellisSide::Input, 2)] {
                for rank in 0..ranks {
                    let shape = match side { TrellisSide::Output => [256 / ranks, 256],
                        TrellisSide::Input => [256, 256 / ranks] };
                    let layout = CoreWeightLayout { rotation: 128, stem: stem.into(), side, rank, ranks, shape,
                        bytes: shape[0] * shape[1] * bits / 8 + 2 * (shape[0] + shape[1]),
                        bits, codebook: Exl3Codebook::Mcg };
                    // Independent legacy host packing, not the recorded recipe.
                    let expected = layout.read(|name| checkpoint_read::read_tensor(&checkpoint, name))?;
                    let arena = DeviceWeightArena::new(device,
                        WeightArenaLayout::new("step5/core-test", layout.shared_layout().arena_tensors(stem)?)?,
                        ArenaTag::weights("step5/target"))?;
                    let (actual, records) = dense::recording(|| read_core(device, &checkpoint, &layout, Some(&arena)))?;
                    assert!(!records.steps.is_empty(), "native payload bypassed recording");
                    assert_eq!(records.operands.len(), 2, "both H128 vectors must be recorded");
                    let timing = cuteafd_ffi::load_timing::Split::start();
                    receive_pushed(device, None, root.path(), sockets.path(), &records, None, 0, 0)?;
                    assert_eq!(timing.read_bytes(), 0, "receiver read the checkpoint mount");
                    assert!(timing.push_bytes() > 0, "no bytes arrived through push");
                    drop(timing);
                    for (name, allocation, expected) in [("trellis", &actual.payload, &expected.shard.payload),
                        ("suh", &actual.suh, &expected.shard.suh), ("svh", &actual.svh, &expected.shard.svh)] {
                        let mut got = vec![0; allocation.buffer.bytes];
                        device.run(|| library.copy_d2h_quiescent(&mut got, allocation.buffer))?;
                        assert_eq!(&got, expected, "K{bits} {side:?} rank {rank}/{ranks} {name}");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn k_split_trellis_missing_live_requires_output_live_twin() -> Result<()> {
        use crate::shared::memory::device::Allocation;
        use serde_json::json;

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };

        let (k, n, fused_cap) = (128usize, 256usize, 64usize);
        let fused_scratch = cuteafd_ffi::dense_trellis::fused_scratch_bytes(fused_cap, k, n)?;
        let ptrs = |names: &[&str]| names.iter().map(|p| json!({"name": p})).collect::<Vec<_>>();
        let make_programs = |with_output_live: bool| -> Result<Programs<'_>> {
            let mut entries = vec![
                json!({
                    "name": "dense_trellis_k6_in", "capacity_rows": 4096,
                    "geometry": {"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096},
                    "pointers": ptrs(&["input", "suh", "rotated", "input_block_scales"]),
                    "scalars": [{"type": "int32"}, {"type": "int32"}], "scratch_bytes_at_capacity": {},
                }),
                json!({
                    "name": "dense_trellis_k6_core", "capacity_rows": 4096,
                    "geometry": {
                        "abi_version": 1, "input_features": k, "output_features": n, "bits": 8,
                        "codebook": "mul1", "sharded_side": 2, "rotation_count": 1, "max_rows": 4096,
                        "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16", "ctas_per_sm": 4,
                    },
                    "pointers": ptrs(&["rotated_inputs", "payload", "input_block_scales", "partial", "output"]),
                    "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {"partial": 4096 * n * 4},
                }),
                json!({
                    "name": "dense_trellis_k6_out", "capacity_rows": 4096,
                    "geometry": {"features": n, "output_dtype": "bf16", "max_rows": 4096},
                    "pointers": ptrs(&["input", "svh", "output"]),
                    "scalars": [{"type": "int32"}, {"type": "int32"}], "scratch_bytes_at_capacity": {},
                }),
                json!({
                    "name": "dense_trellis_k6_fused", "capacity_rows": fused_cap,
                    "geometry": {
                        "abi_version": 1, "fused_transform": true,
                        "input_features": k, "output_features": n, "bits": 8, "codebook": "mul1",
                        "sharded_side": 2, "max_rows": fused_cap, "split_k_blocks": 8, "splits": 1,
                        "input_dtype": "bf16", "output_dtype": "raw_f32", "ctas_per_sm": 4,
                        "exact_row_cap": fused_cap, "decode_route_thresholds": [],
                    },
                    "pointers": ptrs(&["x", "payload", "suh", "scratch", "output"]),
                    "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {"scratch": fused_scratch},
                }),
                json!({
                    "name": "dense_trellis_k6_fused_live", "capacity_rows": fused_cap,
                    "geometry": {
                        "abi_version": 1, "fused_transform": true, "live_rows": true,
                        "input_features": k, "output_features": n, "bits": 8, "codebook": "mul1",
                        "sharded_side": 2, "max_rows": fused_cap, "split_k_blocks": 8, "splits": 1,
                        "input_dtype": "bf16", "output_dtype": "raw_f32", "ctas_per_sm": 4,
                        "exact_row_cap": fused_cap, "decode_route_thresholds": [],
                    },
                    "pointers": ptrs(&["x", "payload", "suh", "scratch", "output", "live_rows_ptr"]),
                    "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {"scratch": fused_scratch},
                }),
            ];
            if with_output_live {
                entries.push(json!({
                    "name": "dense_trellis_k6_out_live", "capacity_rows": 4096,
                    "geometry": {"features": n, "output_dtype": "bf16", "max_rows": 4096, "live_rows": true},
                    "pointers": ptrs(&["input", "svh", "output", "live_rows_ptr"]),
                    "scalars": [{"type": "int32"}, {"type": "int32"}], "scratch_bytes_at_capacity": {},
                }));
            }
            fixture.register_programs(&library, &entries)?;
            library.programs()?.with_manifest_value(json!({
                "families": {"dense_trellis_k6": {"abi_version": 1, "row_policies": [{
                    "shape": "step5_o_tp2", "input_features": k, "output_features": n,
                    "sharded_side": 2, "bits": 8, "codebook": "mul1",
                    "native_input": "in", "native_program": "core", "output_program": "out",
                    "fused_program": "fused",
                }]}},
                "programs": entries,
            }))
        };
        let make_weights = || -> Result<CoreWeights<'_>> {
            Ok(CoreWeights {
                rotation: 128,
                payload: Allocation::new(device, n * k, crate::shared::memory::TEST)?,
                suh: Allocation::new(device, k * 2, crate::shared::memory::TEST)?,
                svh: Allocation::new(device, n * 2, crate::shared::memory::TEST)?,
                shape: [n, k], side: TrellisSide::Input, bits: 8, codebook: Exl3Codebook::Mul1,
            })
        };

        let progs_missing = make_programs(false)?;
        let linear_missing = NativeLinear::Trellis {
            weights: make_weights()?,
            projection: Projection::load_geometry_bits(&progs_missing, k, n, 2, 8, "mul1", 64, TrellisDType::Bf16)?,
        };
        assert_eq!(linear_missing.missing_live(64), vec!["dense_trellis_k6_out_live".to_string()]);

        let progs_full = make_programs(true)?;
        let linear_full = NativeLinear::Trellis {
            weights: make_weights()?,
            projection: Projection::load_geometry_bits(&progs_full, k, n, 2, 8, "mul1", 64, TrellisDType::Bf16)?,
        };
        assert!(linear_full.missing_live(64).is_empty());
        Ok(())
    }
}


/// The exported selected-GQA program's physical record selector. CSA permits
/// asymmetric K/V planes and BMS pages (RFC #402: one selected reader serves prefill,
/// decode and verify, so every route takes the same block-mean realization). SWA remains a
/// windowed ring and may use neither i4 nor BMS; the RHT-128 values have no 192-dim export.
pub(super) fn selected_gqa_name(heads: usize, swa: bool,
    format: cuteafd_core::GqaPlaneServingLayout) -> Option<String> {
    use cuteafd_core::GqaPlaneServingLayout::*;
    let prefix = match (heads, swa) { (64, _) => "step5", (32, true) => "step52", _ => return None };
    let suffix = match format {
        Bf16 => "", Fp8 => "_fp8", I8 => "_kv_i8",
        I8I4 if !swa => "_kv_i8_i4", I4 if !swa => "_kv_i4",
        I8I4m | I4m if !swa => format.bms_layout()?.program_suffix(),
        _ => return None,
    };
    Some(format!("{prefix}_{}{}",
        if swa { "swa_attention" } else { "csa_attention" }, suffix))
}

/// The same selected attention pointer ABI serves each storage format.
/// Validate both K and V physical strides (integer strides address bytes,
/// BF16 addresses elements, and integer head axis is encoded in its record).
pub(super) fn validate_selected_gqa_geometry(g: &serde_json::Value, heads: usize,
    swa: bool, format: cuteafd_core::GqaPlaneServingLayout) -> anyhow::Result<()> {
    use cuteafd_core::GqaPlaneServingLayout;
    ensure!(selected_gqa_name(heads, swa, format).is_some(), "Step-5 selected GQA format/heads");
    let groups = heads / 16;
    let [key, value] = format.plane_record_bytes(groups, 192);
    let integer = format.integer().is_some();
    let stride = |bytes| if format == GqaPlaneServingLayout::Bf16 { bytes / 2 } else { bytes };
    let head_stride = if integer { 0 } else { 192 };
    let k = stride(key);
    let v = stride(value);
    // A page is 64 records, then a BMS plane's block-mean headers (RFC #402 C3).
    let [key_page, value_page] = format.plane_page_bytes(groups, 192, 64).map(stride);
    let bms = format.bms_layout().is_some();
    ensure!(g["query_heads"] == heads && g["kv_heads"] == groups
        && g["page_rows"] == 64 && g["head_dim"] == 192
        && g["selection_width"] == if swa { 512 } else { 4104 }
        && g["selection_groups"] == if swa { 1 } else { groups }
        && g["kv_format"] == format.label() && g["record_bytes"] == key
        && (!integer || g["value_record_bytes"] == value)
        && (!bms || g["kv_bms_page_version"] == cuteafd_core::KV_BMS_PAGE_VERSION)
        && g["key_strides"] == serde_json::json!([key_page, k, head_stride])
        && g["value_strides"] == serde_json::json!([value_page, v, head_stride]),
        "Step-5 selected GQA physical geometry differs from retained layout");
    Ok(())
}

#[cfg(test)]
mod kv_program_tests {
    use super::*;
    use cuteafd_core::GqaPlaneServingLayout::*;

    #[test]
    fn exact_selected_gqa_names_keep_legacy_and_native_records_distinct() {
        for (format, suffix) in [(Bf16, ""), (Fp8, "_fp8"), (I8, "_kv_i8"),
            (I8I4, "_kv_i8_i4"), (I4, "_kv_i4")] {
            assert_eq!(selected_gqa_name(64, false, format).unwrap(),
                format!("step5_csa_attention{suffix}"));
            for (heads, prefix) in [(32, "step52"), (64, "step5")] {
                let swa = selected_gqa_name(heads, true, format);
                if matches!(format, I4 | I8I4) { assert!(swa.is_none()); }
                else { assert_eq!(swa.unwrap(), format!("{prefix}_swa_attention{suffix}")); }
            }
        }
    }

    #[test]
    fn bms_csa_has_one_selected_reader_for_every_route_and_no_windowed_or_rotated_export() {
        // The selected reader is the only CSA attention program: prefill, decode and verify
        // launch the same export, so spec == decode holds by construction (no route picks a
        // widen-FMA tile the raw decode route would not). SWA rings never take BMS pages.
        for (format, suffix) in [(I8I4m, "_kv_i8_i4m"), (I4m, "_kv_i4m")] {
            assert_eq!(selected_gqa_name(64, false, format).unwrap(), format!("step5_csa_attention{suffix}"));
            for heads in [32, 64] { assert!(selected_gqa_name(heads, true, format).is_none()); }
            assert!(selected_gqa_name(32, false, format).is_none());
        }
        for rotated in [I8I4mr, I4mr] {
            assert!(selected_gqa_name(64, false, rotated).is_none() && selected_gqa_name(64, true, rotated).is_none());
        }
    }

    #[test]
    fn bms_selected_reader_requires_header_page_strides_and_the_page_version() {
        // i4m planes of 4 KV heads x 192: 400-B records, 400-B sealkv_i4 headers (4 x 96 codes
        // + 4 FP16 scales, 16-B aligned), so a 64-row page is 64 x 400 + 4 x 400 = 27,200 B.
        let [key, value] = I4m.plane_record_bytes(4, 192);
        let [key_page, value_page] = I4m.plane_page_bytes(4, 192, 64);
        assert_eq!((key, key_page), (key, 64 * key + 4 * 400));
        let mut geometry = serde_json::json!({
            "query_heads":64,"kv_heads":4,"head_dim":192,"page_rows":64,
            "selection_width":4104,"selection_groups":4,"kv_format":"i4m",
            "record_bytes":key,"value_record_bytes":value,"kv_bms_page_version":cuteafd_core::KV_BMS_PAGE_VERSION,
            "key_strides":[key_page,key,0],"value_strides":[value_page,value,0]
        });
        validate_selected_gqa_geometry(&geometry, 64, false, I4m).unwrap();
        for (field, bad) in [("key_strides", serde_json::json!([64 * key, key, 0])),
            ("kv_bms_page_version", serde_json::json!(2)), ("kv_format", serde_json::json!("i4"))] {
            let saved = geometry[field].clone();
            geometry[field] = bad;
            assert!(validate_selected_gqa_geometry(&geometry, 64, false, I4m).is_err(), "{field}");
            geometry[field] = saved;
        }
        // i8:i4m: the i8 K plane pages carry no header; the V plane's do.
        let [key, value] = I8I4m.plane_record_bytes(4, 192);
        let [key_page, value_page] = I8I4m.plane_page_bytes(4, 192, 64);
        assert_eq!(key_page, 64 * key);
        assert!(value_page > 64 * value);
    }

    #[test]
    fn mixed_selected_reader_requires_v_stride_and_record_bytes() {
        // These fields are the exported selected_paged_gqa geometry, with
        // independently evaluated physical record sizes (not model outputs).
        let [key, value] = I8I4.plane_record_bytes(4, 192);
        let mut geometry = serde_json::json!({
            "query_heads":64,"kv_heads":4,"head_dim":192,"page_rows":64,
            "selection_width":4104,"selection_groups":4,"kv_format":"i8:i4",
            "record_bytes":key,"value_record_bytes":value,
            "key_strides":[64*key,key,0],"value_strides":[64*value,value,0]
        });
        validate_selected_gqa_geometry(&geometry, 64, false, I8I4).unwrap();
        geometry["value_strides"] = geometry["key_strides"].clone();
        assert!(validate_selected_gqa_geometry(&geometry, 64, false, I8I4).is_err());
    }
}
