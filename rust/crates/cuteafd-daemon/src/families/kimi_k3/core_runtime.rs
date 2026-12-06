//! Admitted compact projection owners and projected attention/FFN seams.
use crate::shared::dense_trellis::{CoreWeightLayout, CoreWeights, Projection, ProjectionLayout, ProjectionScratch};
use anyhow::{ensure,Context,Result};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer,programs::Programs,
    dense_trellis::{TrellisDType,
        GroupedMember,GroupedPolicy,GroupedTrellis},
    pmul_k2::SharedK2Programs,
    KimiKdaCore,KimiKdaCoreBatch,KimiKdaCoreWeights,KimiMlaSplit,KimiSitu,Bf16F32Add,F32Add,F32Bf16Narrow,V41PeerCopy};
use std::collections::BTreeMap;
use std::ffi::c_void;

pub(crate) struct Projected<'a,'b> {pub projection:&'b Projection<'a>,pub weights:&'b CoreWeights<'a>,pub scratch:&'b ProjectionScratch<'a>}
impl Projected<'_,'_> {
    fn run(&self,rows:usize,input:Buffer,output:Buffer,stream:*mut c_void)->Result<()> {
        self.projection.local(rows,input,self.weights,self.scratch,output,stream)
    }
    fn run_live(&self,rows:usize,input:Buffer,output:Buffer,live_rows_ptr:*const u32,stream:*mut c_void)->Result<()> {
        if live_rows_ptr.is_null() {
            return self.run(rows,input,output,stream);
        }
        self.projection.local_live(rows,input,self.weights,self.scratch,output,live_rows_ptr,stream)
    }
}

/// q/k/v/g are independent calibrations: four rotations, four projections.
/// They share one grouped native launch per H128 stage at every row count,
/// bitwise-equal to the four standalone launches. The existing recurrence
/// owns convolution, state, replay and normalization.
pub(crate) fn kda_projected(core:&KimiKdaCore<'_>,projections:[Projected<'_,'_>;4],grouped:Option<&GroupedTrellis<'_>>,
    weights:KimiKdaCoreWeights,batch:KimiKdaCoreBatch,stream:*mut c_void)->Result<()> {
    let outputs=[batch.q,batch.k,batch.v,batch.gate];
    match grouped {
        Some(grouped) if projections.iter().all(|p| p.weights.bits==grouped.bits()
            && p.weights.codebook==projections[0].weights.codebook)=> {
            let scratch=projections[0].scratch;
            ensure!(projections.iter().all(|p|std::ptr::eq(p.scratch,scratch)
                && (p.weights.shape[1],p.weights.shape[0])==grouped.geometry()
                && p.weights.bits==grouped.bits()
                && p.projection.program.policy().bits==grouped.bits()),
                "K6 grouped KDA members differ in scratch or geometry");
            ensure!(batch.rows<=scratch.rows,"K6 scratch live-row ceiling");
            let get=|name|scratch.buffers[name];
            let members=std::array::from_fn(|i|GroupedMember{payload:projections[i].weights.payload.buffer,
                suh:projections[i].weights.suh.buffer,svh:projections[i].weights.svh.buffer,output:outputs[i]});
            grouped.launch(batch.rows,batch.input,members,get("rotated"),get("table"),get("scales"),
                get("partial"),get("accumulator"),stream)?;
        }
        _=>for (projection,output) in projections.iter().zip(outputs) {
            projection.run(batch.rows,batch.input,output,stream)?;
        },
    }
    core.launch(weights,batch,stream)?;Ok(())
}

/// Zero-waste `*live_rows_ptr` variant of [`kda_projected`].
/// Grouped trellis has no `live_rows` kernel in SparkInfer; when `live_rows_ptr` is non-null,
/// falls through to the four standalone `local_live` projections (bitwise-equal per above)
/// followed by `core.launch_live`.
///
/// # Safety
/// When `live_rows_ptr` is non-null, it must point to an initialized, readable 4-byte aligned
/// device `u32` on the operands' CUDA device (disjoint from writable buffers) whose allocation
/// remains valid through async completion and every CUDA graph replay. The producer write of
/// this step's live row count must be ordered before the consuming launch or graph replay (as
/// the lane-stream `DECODE_STEP_HEADER` upload does) and must not be overwritten until all reads
/// from that launch or replay complete.
pub(crate) unsafe fn live_kda_projected(core:&KimiKdaCore<'_>,projections:[Projected<'_,'_>;4],grouped:Option<&GroupedTrellis<'_>>,
    weights:KimiKdaCoreWeights,batch:KimiKdaCoreBatch,live_rows_ptr:*const u32,stream:*mut c_void)->Result<()> {
    if live_rows_ptr.is_null() {
        return kda_projected(core,projections,grouped,weights,batch,stream);
    }
    let outputs=[batch.q,batch.k,batch.v,batch.gate];
    for (projection,output) in projections.iter().zip(outputs) {
        projection.run_live(batch.rows,batch.input,output,live_rows_ptr,stream)?;
    }
    // SAFETY: caller upholds device, alignment, non-aliasing, and replay lifetime for `live_rows_ptr`.
    unsafe { core.launch_live(weights,batch,live_rows_ptr,stream)?; }
    Ok(())
}
/// Stored kv_a N640 is transformed in full; the split norm consumes its N576 prefix.
#[cfg(test)]
pub(crate) fn mla_rank_projected(core:&KimiMlaSplit<'_>,qa:Projected<'_,'_>,kv:Projected<'_,'_>,input:Buffer,
    batch:cuteafd_ffi::KimiMlaRankBatch,stream:*mut c_void)->Result<()> {
    qa.run(batch.rows,input,batch.q_a,stream)?;kv.run(batch.rows,input,batch.kv_a,stream)?;
    core.rank_norm(batch,stream)?;Ok(())
}
#[cfg(test)]
pub(crate) fn mla_query_projected(core:&KimiMlaSplit<'_>,qb:Projected<'_,'_>,rows:usize,q_residual:Buffer,
    q_b:Buffer,uk:Buffer,query:Buffer,stream:*mut c_void)->Result<()> {
    qb.run(rows,q_residual,q_b,stream)?;core.query(rows,q_b,uk,query,stream)?;Ok(())
}
#[cfg(test)]
pub(crate) fn mla_gate_projected(core:&KimiMlaSplit<'_>,gate:Projected<'_,'_>,rows:usize,input:Buffer,
    attention:Buffer,uv:Buffer,gates:Buffer,normalized:Buffer,stream:*mut c_void)->Result<()> {
    gate.run(rows,input,gates,stream)?;core.gate_output(rows,attention,uv,gates,normalized,stream)?;Ok(())
}
/// Separate gate/up outputs are interleaved by row for the unchanged Situ op;
/// down returns F32 scratch; the caller independently narrows its retained
/// partial to BF16 before publishing it for the rank-ordered F32 meet.
pub(crate) fn ffn_projected(gate:Projected<'_,'_>,up:Projected<'_,'_>,down:Projected<'_,'_>,situ:&KimiSitu<'_>,
    copy:&V41PeerCopy<'_>,rows:usize,input:Buffer,gate_output:Buffer,up_output:Buffer,gate_up:Buffer,
    activated:Buffer,stream:*mut c_void)->Result<Buffer> {
    let width=gate.projection.program.policy().output;
    ensure!(width==up.projection.program.policy().output && width==down.projection.program.policy().input,
        "K6 FFN intermediate widths differ");
    gate.run(rows,input,gate_output,stream)?;up.run(rows,input,up_output,stream)?;
    copy.interleave_bf16(gate_up,gate_output,up_output,rows,width,stream)?;
    situ.launch(rows,gate_up,activated,stream)?;
    down.projection.core(rows,activated,down.weights,down.scratch,stream)
}

/// Zero-waste `*live_rows_ptr` variant of [`ffn_projected`] for K-split TP2 (`side == 2`).
///
/// # Safety
/// When `live_rows_ptr` is non-null, it must point to an initialized, readable 4-byte aligned
/// device `u32` on the operands' CUDA device (disjoint from writable buffers) whose allocation
/// remains valid through async completion and every CUDA graph replay. The producer write of
/// this step's live row count must be ordered before the consuming launch or graph replay (as
/// the lane-stream `DECODE_STEP_HEADER` upload does) and must not be overwritten until all reads
/// from that launch or replay complete.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn live_ffn_projected(gate:Projected<'_,'_>,up:Projected<'_,'_>,down:Projected<'_,'_>,situ:&KimiSitu<'_>,
    copy:&V41PeerCopy<'_>,rows:usize,input:Buffer,gate_output:Buffer,up_output:Buffer,gate_up:Buffer,
    activated:Buffer,live_rows_ptr:*const u32,stream:*mut c_void)->Result<Buffer> {
    if live_rows_ptr.is_null() {
        return ffn_projected(gate,up,down,situ,copy,rows,input,gate_output,up_output,gate_up,activated,stream);
    }
    let width=gate.projection.program.policy().output;
    ensure!(width==up.projection.program.policy().output && width==down.projection.program.policy().input,
        "K6 FFN intermediate widths differ");
    gate.run_live(rows,input,gate_output,live_rows_ptr,stream)?;
    up.run_live(rows,input,up_output,live_rows_ptr,stream)?;
    // SAFETY: caller upholds device, alignment, non-aliasing, and replay lifetime for `live_rows_ptr`;
    // gate/up/gate_up/activated are admitted lane operands retained through stream drain / replay.
    unsafe {
        copy.interleave_bf16_live(gate_up,gate_output,up_output,rows,width,live_rows_ptr,stream)?;
        situ.launch_live(rows,gate_up,activated,live_rows_ptr,stream)?;
    }
    down.projection.core_live(rows,activated,down.weights,down.scratch,live_rows_ptr,stream)
}

/// Whole-FFN (`side == 1`, 1-RTX) projection.
///
/// Unfused K8 `shared_down_owned` (`(bits=8, N=7168, K=6144)`, `side == 1`) has decode route
/// edges at `8 / 32 / 48` rows in SparkInfer (`third_party/sparkinfer/b12x/gemm/trellis_linear/_native.py`
/// `DECODE_ROWS_BY_SHAPE` / `decode_route_thresholds`), whereas `FusedK8TrellisDecode`
/// (`fused_local` / `fused_local_live`, `third_party/sparkinfer/b12x/gemm/trellis_linear/_fused_k8.py`)
/// runs a single row-invariant reduction across `1..=129` rows (`decode_route_thresholds == []`)
/// and is also the sole K8 live route (`live_programs/_shared.py` intentionally omits non-fused
/// K8 live cores whenever a `fused_program` exists, so `live_covers(TrellisRoute::Core, _) == false`).
///
/// [`whole_ffn_down_live`] therefore routes `down` uniformly through `Projection::local` on null
/// `live_rows_ptr` (`DECODE_GRAPH_BUCKETS=off`, `auto`, and eager/null fallback) and
/// `Projection::local_live` on non-null `live_rows_ptr` (`DECODE_GRAPH_BUCKETS=on`):
/// - K8 (`bits == 8`, `rows <= 129`): BOTH `off` (`local` -> `fused_local`) and `on`
///   (`local_live` -> `fused_local_live`) take the fused K8 local program (falling back to
///   unfused `core + output` only above `max_rows = 129`), guaranteeing row-invariant
///   `spec == decode` across `1..=64`, exact `on == off` cross-arm parity, and zero arithmetic
///   drift on eager/null fallback (physically verified on `#6856` 22/22 Stage 1A + `#6918`
///   `k31-k8-min-c1/c5` Stage 1B baseline fidelity & 10/10 lossless).
/// - K6 (`bits == 6`, no fused program): BOTH `off` (`input + core + output`) and `on`
///   (`unfused_core_live + output_live` for `rows <= 64`, unfused exact above `64`) stay on the
///   matching unfused 3-stage chain.
///
/// # Safety
/// When `live_rows_ptr` is non-null, it must point to an initialized, readable 4-byte aligned
/// device `u32` on the operands' CUDA device (disjoint from writable buffers) whose allocation
/// remains valid through async completion and every CUDA graph replay. The producer write of
/// this step's live row count must be ordered before the consuming launch or graph replay (as
/// the lane-stream `DECODE_STEP_HEADER` upload does) and must not be overwritten until all reads
/// from that launch or replay complete.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn live_ffn_projected_local(gate:Projected<'_,'_>,up:Projected<'_,'_>,down:Projected<'_,'_>,situ:&KimiSitu<'_>,
    copy:&V41PeerCopy<'_>,rows:usize,input:Buffer,gate_output:Buffer,up_output:Buffer,gate_up:Buffer,
    activated:Buffer,output:Buffer,live_rows_ptr:*const u32,stream:*mut c_void)->Result<()> {
    let width=gate.projection.program.policy().output;
    ensure!(width==up.projection.program.policy().output && width==down.projection.program.policy().input,
        "K6 FFN intermediate widths differ");
    ensure!(down.projection.program.policy().side == 1, "whole Kimi FFN must have native local egress");
    if live_rows_ptr.is_null() {
        gate.run(rows,input,gate_output,stream)?;
        up.run(rows,input,up_output,stream)?;
        copy.interleave_bf16(gate_up,gate_output,up_output,rows,width,stream)?;
        situ.launch(rows,gate_up,activated,stream)?;
        return whole_ffn_down_live(&down,rows,activated,output,std::ptr::null(),stream);
    }
    gate.run_live(rows,input,gate_output,live_rows_ptr,stream)?;
    up.run_live(rows,input,up_output,live_rows_ptr,stream)?;
    // SAFETY: caller upholds device, alignment, non-aliasing, and replay lifetime for `live_rows_ptr`;
    // gate/up/gate_up/activated are admitted lane operands retained through stream drain / replay.
    unsafe {
        copy.interleave_bf16_live(gate_up,gate_output,up_output,rows,width,live_rows_ptr,stream)?;
        situ.launch_live(rows,gate_up,activated,live_rows_ptr,stream)?;
    }
    whole_ffn_down_live(&down,rows,activated,output,live_rows_ptr,stream)
}

/// Dispatches 1-RTX whole-FFN `down` (`side == 1`) uniformly through `Projection::local` on null
/// `live_rows_ptr` and `Projection::local_live` on non-null `live_rows_ptr`, keeping K8 (`<= 129`
/// rows) on row-invariant fused local (`fused_local` / `fused_local_live`, avoiding unfused K8
/// `shared_down_owned` `8/32/48` decode route edges) and K6/prefill on the matching unfused chain.
fn whole_ffn_down_live(down:&Projected<'_,'_>,rows:usize,activated:Buffer,output:Buffer,
    live_rows_ptr:*const u32,stream:*mut c_void)->Result<()> {
    ensure!(down.projection.program.policy().side == 1, "whole Kimi FFN must have native local egress");
    if live_rows_ptr.is_null() {
        return down.projection.local(rows,activated,down.weights,down.scratch,output,stream);
    }
    down.projection.local_live(rows,activated,down.weights,down.scratch,output,live_rows_ptr,stream)
}

/// Resolve both possible MLA ownership geometries before placement samples CUDA.
/// Serialized projections reuse one lane-private scratch set, never one set per
/// layer. Their BF16 outputs remain distinct until the downstream core consumes them.
pub(crate) struct CorePrograms<'a> {
    projections:BTreeMap<(usize,usize,usize,String,usize),Projection<'a>>,
    grouped:BTreeMap<(usize,usize,usize,String,usize),GroupedTrellis<'a>>,
    /// Diagnostic only: false forces the four standalone launches (bitwise A/B).
    grouped_enabled:std::cell::Cell<bool>,
    pub layouts:Vec<Option<ProjectionLayout>>,
    pub native_inventory:cuteafd_loader::families::kimi_k3::core::CoreInventory,
    native_bf16:[cuteafd_ffi::draft_projection::DraftProjections<'a>;2],
    native_fp8:[cuteafd_ffi::native_attention::Fp8Projections<'a>;2],
    pub native_scratch:usize,
    pub fp8_head: Option<crate::shared::target_head::BlockFp8Head<'a>>,
    pub dense_situ: Option<KimiSitu<'a>>,
    pub kda:[KimiKdaCore<'a>;2],
    pub mla:BTreeMap<(usize,usize,usize),KimiMlaSplit<'a>>,
    pub norm:cuteafd_ffi::KimiRmsNorm<'a>,pub situ:KimiSitu<'a>,pub copy:V41PeerCopy<'a>,
    pub core_add:Bf16F32Add<'a>,
    pub narrow:F32Bf16Narrow<'a>,
}
impl<'a> CorePrograms<'a> {
    pub(crate) fn load(programs:&'a Programs<'a>,cfg:&cuteafd_loader::families::kimi_k3::config::KimiK3Config,
        inventory:&cuteafd_loader::families::kimi_k3::core::CoreInventory,rows:usize,
        cache_format:cuteafd_core::MlaKvLayout)->Result<Option<Self>> {
        Self::load_for_ranks(programs, cfg, inventory, rows, cache_format, 2)
    }

    pub(crate) fn load_for_ranks(programs:&'a Programs<'a>,cfg:&cuteafd_loader::families::kimi_k3::config::KimiK3Config,
        inventory:&cuteafd_loader::families::kimi_k3::core::CoreInventory,rows:usize,
        cache_format:cuteafd_core::MlaKvLayout,ranks:usize)->Result<Option<Self>> {
        Self::load_for_ranks_rows(programs, cfg, inventory, rows, cache_format, ranks, 64)
    }

    pub(crate) fn load_for_ranks_rows(programs:&'a Programs<'a>,cfg:&cuteafd_loader::families::kimi_k3::config::KimiK3Config,
        inventory:&cuteafd_loader::families::kimi_k3::core::CoreInventory,rows:usize,
        cache_format:cuteafd_core::MlaKvLayout,ranks:usize,decode_rows:usize)->Result<Option<Self>> {
        use cuteafd_loader::placement::{LayerMode,FfnMode};
        ensure!(matches!(ranks,1|2),"Kimi K6 physical rank count");
        let decode_cap = cuteafd_loader::families::kimi_k3::decode_capacity(decode_rows);
        inventory.validate_runtime_groups(cfg)?;
        if !inventory.has_split_core() {return Ok(None);}
        let mut projections=BTreeMap::new();
        let mut grouped=BTreeMap::new();
        let mut layout:Option<ProjectionLayout>=None;
        for layer in 0..cfg.layers {
            let modes=if ranks==1 {vec![LayerMode::Whole{gpu:0,ffn:FfnMode::Owner}]}
            else if cfg.attention[layer]==cuteafd_loader::families::kimi_k3::config::KimiAttention::Mla {
                vec![LayerMode::HeadSplit,LayerMode::Whole{gpu:0,ffn:FfnMode::Split}]
            } else {vec![LayerMode::HeadSplit]};
            for mode in modes {
                for rank in super::weights::LayerLayout::ranks_with_core(cfg,layer,mode,inventory,ranks)? {
                    for weight in rank.core_layouts() {
                        let key=projection_key(weight.shape,weight.side,weight.codebook,weight.bits);
                        if projections.contains_key(&key) {continue;}
                        let projection=Projection::load_geometry_bits(programs,key.0,key.1,key.2,key.4,&key.3,rows,TrellisDType::Bf16)?;
                        ensure!(weight.bits==projection.program.policy().bits,
                            "Kimi {}: loaded K{} projection resolved to K{} program",weight.stem,weight.bits,projection.program.policy().bits);
                        let mut required=ProjectionLayout::new(&projection.program,rows)?;
                        if let Some(policy)=GroupedPolicy::from_package_geometry_bits(programs,key.0,key.1,key.2,key.4,&key.3)? {
                            let program=GroupedTrellis::load(programs,projection.program.policy(),&policy)?;
                            required.merge(&ProjectionLayout{rows,extents:cuteafd_loader::families::kimi_k3::core::
                                ProjectionScratchLayout::grouped(key.0,key.1,rows,policy.groups)?.extents})?;
                            grouped.insert(key.clone(),program);
                        }
                        if let Some(layout)=&mut layout {layout.merge(&required)?;} else {layout=Some(required);}
                        projections.insert(key,projection);
                    }
                }
            }
        }
        let mut layouts=vec![layout;ranks];
        let head_rank=ranks-1;
        if let Some(head)=inventory.get_weight("language_model.lm_head") {
            let weight=CoreWeightLayout::new(head,
                cuteafd_loader::formats::dense_trellis::TrellisSide::Output,0,1)?;
            let key=projection_key(weight.shape,weight.side,weight.codebook,weight.bits);
            let projection=Projection::load_geometry_bits(programs,key.0,key.1,key.2,key.4,&key.3,rows.min(64),TrellisDType::F32)?;
            ensure!(weight.bits==projection.program.policy().bits,
                "Kimi head: loaded K{} projection resolved to K{} program",weight.bits,projection.program.policy().bits);
            let mut required=ProjectionLayout::new(&projection.program,rows.min(64))?;
            if let Some(layout)=&mut layouts[head_rank] {
                // Only a body owner also serves full-capacity layer projections.
                required.rows=layout.rows;
                layout.merge(&required)?;
            }else{layouts[head_rank]=Some(required);}
            projections.insert(key,projection);
        }
        let planned = if inventory.projections.is_empty() { vec![None; ranks] }
            else { cuteafd_loader::families::kimi_k3::core::projection_scratch_for_ranks(cfg, inventory, rows,
                programs.family_metadata("dense_trellis_k6")?, ranks)? };
        for rank in 0..ranks {
            ensure!(layouts[rank].as_ref().map(|p|(&p.extents,p.rows))
                ==planned[rank].as_ref().map(|p|(&p.extents,p.rows)),
                "K6 runtime/planner rank {rank} scratch differs");
        }
        use cuteafd_ffi::draft_projection::{DraftProjections, ProjectionOutput};
        let geometries = inventory.native_geometries(ranks)?;
        let shapes = |fp8, partial| geometries.iter().filter(|g| g.2 == fp8 && g.3 == partial)
            .map(|g| (g.0, g.1)).collect::<Vec<_>>();
        let native_bf16 = [DraftProjections::load_with_output(programs, &shapes(false, false), rows.max(64), ProjectionOutput::Bf16)?,
            DraftProjections::load_with_output(programs, &shapes(false, true), rows.max(64), ProjectionOutput::F32)?];
        let native_fp8 = [cuteafd_ffi::native_attention::Fp8Projections::load(programs, &shapes(true, false), rows.max(64), ProjectionOutput::Bf16)?,
            cuteafd_ffi::native_attention::Fp8Projections::load(programs, &shapes(true, true), rows.max(64), ProjectionOutput::F32)?];
        let mut native_scratch = 0;
        for (k, n, fp8, partial) in geometries {
            if fp8 { native_scratch = native_scratch.max(native_fp8[usize::from(partial)].scratch_bytes(k, n)?); }
        }
        let fp8_head = inventory.fp8_head()?.map(|head| crate::shared::target_head::BlockFp8Head::load(programs, head.shape)).transpose()?;
        if let Some(head) = &fp8_head { native_scratch = native_scratch.max(head.scratch_bytes()?); }
        let dense_situ = inventory.has_dense_fp8_ffn().then(|| KimiSitu::load(programs, cfg.dense_intermediate / ranks)).transpose()?;
        let heads=cfg.kda_heads/ranks;
        let kda=[KimiKdaCore::load(programs,&KimiKdaCore::program_name(heads,decode_cap),decode_cap,true)?,
            KimiKdaCore::load(programs,&KimiKdaCore::program_name(heads,4096),4096,false)?];
        let mut mla=BTreeMap::new();
        let k31 = cfg.dsa.is_some();
        for heads in [48,96] {for stride in [576,640] {for capacity in [decode_cap,4096] {
            let names=[KimiMlaSplit::rank_program_name(k31,stride,cache_format),
                KimiMlaSplit::query_program_name(k31,heads,capacity),
                KimiMlaSplit::gate_output_program_name(k31,heads,capacity)];
            let load = if k31 { KimiMlaSplit::load_k31 } else { KimiMlaSplit::load };
            mla.insert((heads,stride,capacity),load(programs,
                [&names[0],&names[1],&names[2]],heads,capacity,stride,cache_format)?);
        }}}
        Ok(Some(Self{projections,grouped,grouped_enabled:std::cell::Cell::new(true),layouts,native_inventory:inventory.clone(),native_bf16,native_fp8,native_scratch,fp8_head,dense_situ,kda,mla,norm:cuteafd_ffi::KimiRmsNorm::load(programs,3584)?,situ:KimiSitu::load(programs,6144/ranks)?,
            copy:programs.library().v41_peer_copy()?,narrow:programs.library().f32_bf16_narrow()?,
            core_add:programs.library().bf16_f32_add()?}))
    }
    pub(crate) fn native_projection(&self, weight:&crate::shared::native_attention::NativeAttentionWeights<'_>,
        rows:usize, input:Buffer, output:Buffer, scratch:Option<Buffer>, stream:*mut c_void)->Result<()> {
        use cuteafd_loader::families::kimi_k3::core::CoreSplit;
        let layout = &weight.layout;
        let [n,k] = layout.shape;
        let partial = layout.ranks == 2 && layout.split == CoreSplit::Input;
        ensure!(input.device_id == weight.values.buffer.device_id && output.device_id == input.device_id
            && input.bytes >= rows*k*2, "Kimi native projection input/device differs from retained owner");
        // SAFETY: admitted lane and weight owners survive queued work and graph replay;
        // the selected registry checks output precision, capacity and alignment.
        unsafe {
            if layout.fp8 {
                self.native_fp8[usize::from(partial)].launch(input.ptr, weight.values.buffer.ptr,
                    weight.scales.as_ref().context("Kimi native FP8 scales absent")?.buffer.ptr, output,
                    scratch.context("Kimi native FP8 scratch not admitted")?, rows,k,n,stream)?;
            } else {
                self.native_bf16[usize::from(partial)].launch_checked(input.ptr, weight.values.buffer.ptr,
                    output,rows,k,n,stream)?;
            }
        }
        Ok(())
    }

    /// # Safety
    /// When `live_rows_ptr` is non-null, it must point to an initialized, readable 4-byte aligned
    /// device `u32` on the operands' CUDA device (disjoint from writable output/scratch buffers)
    /// whose allocation remains valid through async completion and every CUDA graph replay. The
    /// producer write of this step's live row count must be ordered before the consuming launch or
    /// graph replay (as the lane-stream `DECODE_STEP_HEADER` upload does) and must not be
    /// overwritten until all reads from that launch or replay complete.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn native_projection_live(&self, weight:&crate::shared::native_attention::NativeAttentionWeights<'_>,
        rows:usize, input:Buffer, output:Buffer, scratch:Option<Buffer>, live_rows_ptr:*const u32,
        stream:*mut c_void)->Result<()> {
        if live_rows_ptr.is_null() {
            return self.native_projection(weight, rows, input, output, scratch, stream);
        }
        use cuteafd_loader::families::kimi_k3::core::CoreSplit;
        let layout = &weight.layout;
        let [n,k] = layout.shape;
        let partial = layout.ranks == 2 && layout.split == CoreSplit::Input;
        ensure!(input.device_id == weight.values.buffer.device_id && output.device_id == input.device_id
            && input.bytes >= rows*k*2, "Kimi native projection input/device differs from retained owner");
        // SAFETY: admitted lane and weight owners survive queued work and graph replay;
        // the selected registry checks output precision, capacity, alignment, and live_rows_ptr.
        unsafe {
            if layout.fp8 {
                self.native_fp8[usize::from(partial)].launch_live(input.ptr, weight.values.buffer.ptr,
                    weight.scales.as_ref().context("Kimi native FP8 scales absent")?.buffer.ptr, output,
                    scratch.context("Kimi native FP8 scratch not admitted")?, rows, k, n, live_rows_ptr, stream)?;
            } else {
                self.native_bf16[usize::from(partial)].launch_live(input.ptr, weight.values.buffer.ptr,
                    output, rows, k, n, live_rows_ptr, stream)?;
            }
        }
        Ok(())
    }

    pub(crate) fn projection(&self,weights:&CoreWeights<'_>)->Result<&Projection<'a>> {
        self.projections.get(&projection_key(weights.shape,weights.side,weights.codebook,weights.bits))
            .ok_or_else(||anyhow::anyhow!("Kimi K6 weight geometry not resolved before admission"))
    }
    /// The grouped KDA launch for these member weights, when the package has one.
    pub(crate) fn grouped(&self,weights:&CoreWeights<'_>)->Option<&GroupedTrellis<'a>> {
        self.grouped.get(&projection_key(weights.shape,weights.side,weights.codebook,weights.bits)).filter(|_|self.grouped_enabled.get())
    }
    pub(crate) fn set_grouped(&self,enabled:bool) { self.grouped_enabled.set(enabled); }
    pub(crate) fn projected<'b>(&'b self,weights:&'b CoreWeights<'a>,scratch:&'b ProjectionScratch<'a>)->Result<Projected<'a,'b>> {
        Ok(Projected{projection:self.projection(weights)?,weights,scratch})
    }

    /// Probes zero-waste `*d_live_rows` readiness for Kimi's split/compact core.
    ///
    /// Returns `(ineligible_reasons, missing_programs, required_native_live_abi)`.
    /// Covers fused K8, non-fused K6/K8 trellis (up to `TRELLIS_LIVE_MAX_ROWS`),
    /// 1-RTX whole trellis FFN, and native BF16/FP8 body projections via `#309`.
    pub(crate) fn live_decode_requirements(&self, ranks: usize, decode_rows: usize, max_bucket_rows: usize)
        -> (Vec<String>, Vec<String>, cuteafd_ffi::LiveDecodeAbiRequirements) {
        use cuteafd_ffi::dense_trellis::TrellisRoute;
        let mut ineligible = Vec::new();
        let mut missing = Vec::new();
        let decode_cap = cuteafd_loader::families::kimi_k3::decode_capacity(decode_rows);

        for registry in &self.native_bf16 {
            missing.extend(registry.missing_live());
        }
        for registry in &self.native_fp8 {
            missing.extend(registry.missing_live());
        }

        let mut has_split_body_trellis = false;
        for (key, projection) in &self.projections {
            // `lm_head` runs eager outside the bucketed decode graph (BucketedTailCapturePolicy::ExactRowOutsideGraph).
            if key.1 == 163_840 {
                continue;
            }
            if key.2 == 2 {
                has_split_body_trellis = true;
            }
            let route = if key.2 == 2 { TrellisRoute::Core } else { TrellisRoute::Local };
            probe_trellis_live_buckets(projection, route, max_bucket_rows, &mut ineligible, &mut missing);
        }

        missing.extend(self.kda[0].missing_live());
        for (&(_, _, capacity), split) in &self.mla {
            if capacity == decode_cap {
                missing.extend(split.missing_live());
            }
        }
        if !self.situ.has_live() {
            missing.push(self.situ.live_name().to_owned());
        }
        if let Some(dense_situ) = &self.dense_situ {
            if !dense_situ.has_live() {
                missing.push(dense_situ.live_name().to_owned());
            }
        }
        let needs_interleave_abi = self.native_inventory.projections.keys()
            .chain(self.native_inventory.native.keys())
            .any(|stem| stem.ends_with(".mlp.down_proj") || stem.ends_with(".shared_experts.down_proj"));
        let abi = cuteafd_ffi::LiveDecodeAbiRequirements {
            load_narrow_f32_bf16: ranks == 2 && has_split_body_trellis,
            peer_copy_rows: needs_interleave_abi,
            ..Default::default()
        };
        (ineligible, missing, abi)
    }

    /// Collects arithmetic decode route crossover thresholds for all body trellis and native FP8
    /// projections so [`crate::shared::decode_graph::check_bucket_thresholds`] proves zero bucket
    /// straddling. Native BF16 (`DraftProjections`) enforces `reduction == "ordered_k16"` at load
    /// time, so its `tiles_by_rows` breakpoints (e.g. `rows = 2` on `k1536_n9216`) are bitwise-equal
    /// tile retiles rather than arithmetic route changes.
    pub(crate) fn projection_thresholds(&self, max_rows: usize)
        -> Result<Vec<crate::shared::decode_graph::ProjectionThreshold>> {
        use cuteafd_ffi::dense_trellis::TrellisRoute;
        let mut thresholds = Vec::new();
        for (key, projection) in &self.projections {
            if key.1 == 163_840 {
                continue;
            }
            let route = if key.2 == 2 { TrellisRoute::Core } else { TrellisRoute::Local };
            for edge in projection.program.decode_route_thresholds(route, max_rows)? {
                thresholds.push(crate::shared::decode_graph::ProjectionThreshold {
                    name: "kimi.trellis",
                    skinny_rows: edge,
                });
            }
        }
        if max_rows > 64 && self.native_fp8.iter().any(|registry| registry.program_names().next().is_some()) {
            thresholds.push(crate::shared::decode_graph::ProjectionThreshold {
                name: "kimi.native_fp8",
                skinny_rows: 64,
            });
        }
        Ok(thresholds)
    }
}

/// Native EXLR8 v4 K2 shared-expert executor bound 1:1 to `#395`'s `pmul_k2_contract.py`.
///
/// Enforces quantized persistent weight storage (packed K2 U8 units + F16 scales + I8 signs)
/// and the critical TP2 reduction order: sum `partial[M, 7168] f32` across rank 0 and rank 1
/// in rank order **before** calling `down_tp2_egress(summed f32, sv_block f16, signs_out i8, y f32)`.
pub(crate) struct SharedPmulK2Executor<'a> {
    pub(crate) programs: SharedK2Programs<'a>,
    pub(crate) situ: KimiSitu<'a>,
    pub(crate) copy: V41PeerCopy<'a>,
    pub(crate) f32_add: F32Add<'a>,
    pub(crate) narrow: F32Bf16Narrow<'a>,
}

impl<'a> SharedPmulK2Executor<'a> {
    pub(crate) fn load(programs: &'a Programs<'a>, ranks: usize) -> Result<Self> {
        let shared = SharedK2Programs::load(programs, ranks)?;
        Ok(Self {
            situ: KimiSitu::load(programs, shared.width())?,
            copy: programs.library().v41_peer_copy()?,
            f32_add: programs.library().f32_add()?,
            narrow: programs.library().f32_bf16_narrow()?,
            programs: shared,
        })
    }

    fn subview(buffer: Buffer, bytes: usize) -> Result<Buffer> {
        ensure!(bytes <= buffer.bytes, "SharedK2 scratch subview ({bytes} B) exceeds buffer ({} B)", buffer.bytes);
        Ok(Buffer { bytes, ..buffer })
    }

    /// Execute `gate_up` (`gu_ingress` once -> `gate` core+egress -> `up` core+egress -> interleave -> Situ)
    /// followed by `down_ingress` -> `down_core`, writing `partial_down[rows, 7168] f32` into `partial`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ffn_partial(
        &self,
        rows: usize,
        normalized: Buffer,
        weights: &super::weights::SharedPmulK2Weights<'a>,
        rot: Buffer,
        gate_out: Buffer,
        up_out: Buffer,
        gate_up: Buffer,
        activated: Buffer,
        partial: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let width = self.programs.width();
        ensure!(weights.layout.ranks == self.programs.tp() && weights.layout.width == width,
            "SharedK2 weight TP geometry differs from bound programs");
        let rot_gu = Self::subview(rot, rows * cuteafd_ffi::pmul_k2::HIDDEN * 2)?;
        let rot_down = Self::subview(rot, rows * width * 2)?;
        let partial_gu = Self::subview(partial, rows * width * 4)?;
        let partial_down = Self::subview(partial, rows * cuteafd_ffi::pmul_k2::HIDDEN * 4)?;
        let gate_slice = Self::subview(gate_out, rows * width * 2)?;
        let up_slice = Self::subview(up_out, rows * width * 2)?;
        // SAFETY: all admitted lane and weight buffers live on this device through `stream`;
        // inputs and outputs of each stage are disjoint and ordered on `stream`.
        unsafe {
            self.programs.gu_ingress(rows, normalized, weights.signs_in.buffer, rot_gu, stream)?;
            self.programs.gu_core(rows, rot_gu, weights.gate_packed.buffer, weights.gate_su_block.buffer, partial_gu, stream)?;
            self.programs.gu_egress(rows, partial_gu, weights.gate_svh.buffer, gate_slice, stream)?;
            self.programs.gu_core(rows, rot_gu, weights.up_packed.buffer, weights.up_su_block.buffer, partial_gu, stream)?;
            self.programs.gu_egress(rows, partial_gu, weights.up_svh.buffer, up_slice, stream)?;
        }
        self.copy.interleave_bf16(gate_up, gate_slice, up_slice, rows, width, stream)?;
        self.situ.launch(rows, gate_up, activated, stream)?;
        // SAFETY: `activated` completed on `stream`; `rot_down` and `partial_down` are disjoint.
        unsafe {
            self.programs.down_ingress(rows, activated, weights.down_suh.buffer, rot_down, stream)?;
            self.programs.down_core(rows, rot_down, weights.down_packed.buffer, partial_down, stream)?;
        }
        Ok(())
    }

    /// Device-live (`capacity 1..=64`, `d_live_rows I32[1]`) variant for CUDA graph capture.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn ffn_partial_live(
        &self,
        capacity: usize,
        d_live_rows: Buffer,
        normalized: Buffer,
        weights: &super::weights::SharedPmulK2Weights<'a>,
        rot: Buffer,
        gate_out: Buffer,
        up_out: Buffer,
        gate_up: Buffer,
        activated: Buffer,
        partial: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let width = self.programs.width();
        ensure!(weights.layout.ranks == self.programs.tp() && weights.layout.width == width,
            "SharedK2 live weight TP geometry differs from bound programs");
        let rot_gu = Self::subview(rot, capacity * cuteafd_ffi::pmul_k2::HIDDEN * 2)?;
        let rot_down = Self::subview(rot, capacity * width * 2)?;
        let partial_gu = Self::subview(partial, capacity * width * 4)?;
        let partial_down = Self::subview(partial, capacity * cuteafd_ffi::pmul_k2::HIDDEN * 4)?;
        let gate_slice = Self::subview(gate_out, capacity * width * 2)?;
        let up_slice = Self::subview(up_out, capacity * width * 2)?;
        // SAFETY: validated device buffers and `d_live_rows` stay live through graph replay.
        unsafe {
            self.programs.gu_ingress_live(capacity, normalized, weights.signs_in.buffer, rot_gu, d_live_rows, stream)?;
            self.programs.gu_core_live(capacity, rot_gu, weights.gate_packed.buffer, weights.gate_su_block.buffer, partial_gu, d_live_rows, stream)?;
            self.programs.gu_egress_live(capacity, partial_gu, weights.gate_svh.buffer, gate_slice, d_live_rows, stream)?;
            self.programs.gu_core_live(capacity, rot_gu, weights.up_packed.buffer, weights.up_su_block.buffer, partial_gu, d_live_rows, stream)?;
            self.programs.gu_egress_live(capacity, partial_gu, weights.up_svh.buffer, up_slice, d_live_rows, stream)?;
        }
        self.copy.interleave_bf16(gate_up, gate_slice, up_slice, capacity, width, stream)?;
        self.situ.launch(capacity, gate_up, activated, stream)?;
        // SAFETY: `activated` completed on `stream`; `rot_down` and `partial_down` are disjoint.
        unsafe {
            self.programs.down_ingress_live(capacity, activated, weights.down_suh.buffer, rot_down, d_live_rows, stream)?;
            self.programs.down_core_live(capacity, rot_down, weights.down_packed.buffer, partial_down, d_live_rows, stream)?;
        }
        Ok(())
    }

    /// TP1 completion: `down_full_egress(partial f32 -> egress f32)` followed by single RNE narrow to BF16.
    pub(crate) fn finish_tp1(
        &self,
        rows: usize,
        partial: Buffer,
        weights: &super::weights::SharedPmulK2Weights<'a>,
        egress: Buffer,
        output_bf16: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(self.programs.tp() == 1, "SharedK2 finish_tp1 requires TP1 programs");
        let elements = rows * cuteafd_ffi::pmul_k2::HIDDEN;
        let partial = Self::subview(partial, elements * 4)?;
        let egress = Self::subview(egress, elements * 4)?;
        // SAFETY: disjoint admitted device buffers ordered on `stream`.
        unsafe {
            self.programs.down_egress(rows, partial, weights.down_sv_block.buffer, weights.signs_out.buffer, egress, stream)?;
            self.narrow.launch(egress.ptr, output_bf16.ptr, elements, stream)
        }
    }

    /// TP2 completion (**CRITICAL ORDER**): rank-ordered `F32Add(rank0_partial, rank1_partial -> summed_f32)`
    /// **before** `down_tp2_egress(summed_f32, sv_block, signs_out -> egress_f32)`, then RNE narrow to BF16.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn reduce_tp2(
        &self,
        rank: usize,
        rows: usize,
        local_f32: Buffer,
        peer_f32: Buffer,
        weights: &super::weights::SharedPmulK2Weights<'a>,
        summed_f32: Buffer,
        egress_f32: Buffer,
        output_bf16: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(self.programs.tp() == 2 && rank < 2, "SharedK2 reduce_tp2 requires TP2 rank 0 or 1");
        let elements = rows * cuteafd_ffi::pmul_k2::HIDDEN;
        let bytes = elements * 4;
        let local_f32 = Self::subview(local_f32, bytes)?;
        let peer_f32 = Self::subview(peer_f32, bytes)?;
        let summed_f32 = Self::subview(summed_f32, bytes)?;
        let egress_f32 = Self::subview(egress_f32, bytes)?;
        let (rank0, rank1) = if rank == 0 { (local_f32, peer_f32) } else { (peer_f32, local_f32) };
        // SAFETY: peer wait ordered `peer_f32`; `summed_f32`, `egress_f32`, and `output_bf16` are disjoint on `stream`.
        unsafe {
            self.f32_add.launch(rank0, rank1, summed_f32, elements, stream)?;
            self.programs.down_egress(rows, summed_f32, weights.down_sv_block.buffer, weights.signs_out.buffer, egress_f32, stream)?;
            self.narrow.launch(egress_f32.ptr, output_bf16.ptr, elements, stream)
        }
    }
}

fn probe_trellis_live_buckets(
    projection: &Projection<'_>,
    route: cuteafd_ffi::dense_trellis::TrellisRoute,
    max_bucket_rows: usize,
    ineligible: &mut Vec<String>,
    missing: &mut Vec<String>,
) {
    use cuteafd_ffi::dense_trellis::TRELLIS_LIVE_MAX_ROWS;
    for bucket in crate::shared::decode_graph::effective_zero_waste_row_buckets(max_bucket_rows) {
        if !projection.live_covers(route, bucket) {
            if bucket > TRELLIS_LIVE_MAX_ROWS
                && projection.live_covers(route, TRELLIS_LIVE_MAX_ROWS)
            {
                ineligible.push(format!(
                    "Kimi non-fused trellis live decode supports at most {TRELLIS_LIVE_MAX_ROWS} rows (requested {max_bucket_rows})"
                ));
            } else {
                missing.extend(projection.missing_live(route, bucket));
            }
        }
    }
}

fn projection_key(shape:[usize;2],side:cuteafd_loader::formats::dense_trellis::TrellisSide,
    book:cuteafd_loader::formats::exl3_storage::Exl3Codebook,bits:usize)->(usize,usize,usize,String,usize) {
    (shape[1],shape[0],match side {cuteafd_loader::formats::dense_trellis::TrellisSide::Output=>1,
        cuteafd_loader::formats::dense_trellis::TrellisSide::Input=>2},
        match book {cuteafd_loader::formats::exl3_storage::Exl3Codebook::Mcg=>"mcg",
            cuteafd_loader::formats::exl3_storage::Exl3Codebook::Mul1=>"mul1"}.into(),bits)
}

#[cfg(test)]
mod runtime_layout_tests {
    use super::*;
    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIFETIME_FIXTURE_DIR; CPU-only fake DSO"]
    fn route_views_share_one_owner_and_admission_matches_allocated_bytes()->Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader::families::kimi_k3::core::ProjectionScratchLayout;
        let fixture=Fixture::build()?;
        let library=fixture.load()?;
        fixture.immediate_copies(&library)?;
        let device=crate::shared::memory::device::Device{library:&library,id:0};
        for rows in [1,16,63,64,4096] {
            let planned=ProjectionScratchLayout::new(128,256,rows)?;
            let layout=ProjectionLayout{extents:planned.extents.clone(),rows};
            let scratch=layout.allocate(device, crate::shared::memory::Tag::workspace("kimi/native-projection"))?;
            assert_eq!(layout.demand(0,"Kimi K6 projection scratch")?.bytes as usize,
                scratch._owners.values().map(|owner|owner.buffer.bytes).sum::<usize>());
            assert_eq!(layout.bytes()?,planned.bytes()?);
            let arena=scratch._owners["route arena"].buffer;
            assert_eq!(scratch.buffers["partial"].ptr,arena.ptr);
            assert_eq!(scratch.buffers["partial"].bytes,rows.min(129)*256*4);
            drop(scratch);
        }
        let events=fixture.events()?;
        assert_eq!(events.matches('D').count(),25);
        assert_eq!(events.matches('d').count(),25);
        Ok(())
    }
    #[test]
    fn planner_and_runtime_native_core_bytes_agree_on_and_off()->Result<()> {
        use cuteafd_loader::{families::kimi_k3::{config::{KimiK3Config,KimiAttention},core::{self,CoreCharges,CoreInventory}},
            plan::{testing,Checkpoint},placement::{LayerMode,FfnMode}};
        use cuteafd_ffi::dense_trellis::{DenseTrellisGeometry,TrellisDType};
        use super::super::weights::LayerLayout;
        use cuteafd_loader::formats::dense_trellis::TrellisSide;
        let dir=tempfile::tempdir()?;
        testing::write_kimi_core_snapshot(dir.path(),false);
        let checkpoint=Checkpoint::open(dir.path())?;
        let cfg=KimiK3Config::from_hf(&checkpoint.config)?;
        let inventory=cuteafd_loader::plan::families::kimi::core_inventory(&checkpoint)?;
        for ranks in [1, 2] {
        let mut geometries=BTreeMap::new();
        for layer in 0..cfg.layers {
            let modes = if ranks == 1 { vec![LayerMode::Whole{gpu:0,ffn:FfnMode::Owner}] }
                else { vec![LayerMode::HeadSplit,LayerMode::Whole{gpu:0,ffn:FfnMode::Split}] };
            for mode in modes {
                if ranks == 2 && cfg.attention[layer]==KimiAttention::Kda && mode!=LayerMode::HeadSplit {continue;}
                for rank in LayerLayout::ranks_with_core(&cfg,layer,mode,&inventory,ranks)? {
                    for weight in rank.core_layouts() {
                        let projection=&inventory.projections[&weight.stem];
                        // Local native allocations contain only compressed payload and vectors.
                        assert_eq!(weight.bytes as u64,projection.resident_bytes(weight.ranks)?);
                        geometries.insert(projection_key(weight.shape,weight.side,weight.codebook,weight.bits),());
                    }
                }
            }
        }
        let head=CoreWeightLayout::new(inventory.get_weight("language_model.lm_head").unwrap(),TrellisSide::Output,0,1)?;
        geometries.insert(projection_key(head.shape,head.side,head.codebook,head.bits),());
        let policies=geometries.keys().map(|(k,n,side,book,bits)|{
            serde_json::json!({"input_features":k,"output_features":n,"sharded_side":side,"codebook":book,"bits":bits})
        }).collect::<Vec<_>>();
        let mut programs=Vec::new();
        let mut program=|name:String,bytes:usize| programs.push(serde_json::json!({"name":name,
            "scratch_bytes_at_capacity":{"scratch":bytes}}));
        for capacity in [64,4096] {
            program(format!("kimik3_kda_m{capacity}"),1024);
            program(format!("kda_fused_h96_m{capacity}"),1536);
            program(format!("kda_core_h48_m{capacity}"),2048);
            program(format!("kda_core_h96_m{capacity}"),3072);
            for heads in [48,96] {
                let suffix=if heads==48 {""}else{"_h96"};
                program(format!("kimik3_mla_stock_query_h{heads}_m{capacity}"),4096);
                program(format!("kimik3_mla_output{suffix}_m{capacity}"),4096);
                for mode in if capacity == 64 { &["decode", "verify"][..] } else { &["extend"][..] } {
                    program(format!("kimik3_dense_mla_{mode}{suffix}_m{capacity}"),4096);
                }
            }
        }
        for stride in [576,640] {for cache in ["","_fp8"] {
            program(format!("mla_rank_norm_kv{stride}{cache}_m4096"),2048);
        }}
        let metadata=serde_json::json!({"abi_version":1,"row_policies":policies});
        let manifest=serde_json::json!({"programs":programs,"families":{"dense_trellis_k6":metadata}});
        // `rows` lane rows of `unit`-row units: one-unit lanes and the 4096 x 2 lane.
        for (rows,unit) in [(1,1),(16,16),(63,63),(64,64),(4096,4096),(8192,4096),(8256,2752),(8192,2048)] {
            for on in [false,true] {
                let empty=CoreInventory::default();
                let core=if on {&inventory}else{&empty};
                let charged=CoreCharges::from_package_for_ranks(&cfg,core,rows,unit,&manifest,ranks)?;
                let expected_stages=if on {core::lane_extents_for_ranks(rows,unit,if ranks==1 {1536}else{1024},4096,if ranks==1 {3072}else{2048},2048,ranks)?}else{BTreeMap::new()};
                for rank in 0..ranks {
                    let mut runtime:Option<ProjectionLayout>=None;
                    if on {
                        for ((k,n,side,_,bits),()) in &geometries {
                            if *n==cfg.vocab_size && rank!=ranks-1 {continue;}
                            let live=if *n==cfg.vocab_size {unit.min(64)}else{unit};
                            let w=DenseTrellisGeometry{input:*k,output:*n,bits:*bits,side:*side,rows:live,
                                input_dtype:TrellisDType::Bf16,output_dtype:TrellisDType::Bf16}.workspace()?;
                            let extents=BTreeMap::from([("rotated",w.rotated),("table",w.pointer_table),
                                ("scales",w.block_scales),("partial",w.partial),("accumulator",w.accumulator)]);
                            let layout=ProjectionLayout{extents,rows:unit};
                            if let Some(runtime)=&mut runtime {runtime.merge(&layout)?;}else{runtime=Some(layout);}
                        }
                    }
                    assert_eq!(charged.projection[rank].as_ref().map(|p|&p.extents),runtime.as_ref().map(|p|&p.extents));
                    let receive = if ranks == 2 {core::exchange_recv_bytes(unit)?}else{0};
                    assert_eq!(charged.receive, receive);
                    assert!(charged.demands()?.iter().all(|d| usize::from(d.gpu)<ranks));
                    assert_eq!(charged.projection.len(), ranks);
                    assert_eq!(charged.stages,expected_stages);
                    let sum=charged.demands()?.iter().filter(|d|usize::from(d.gpu)==rank).map(|d|d.bytes).sum::<u64>();
                    assert_eq!(sum,runtime.as_ref().map_or(Ok(0),|p|p.bytes())? as u64
                        +charged.stage_bytes as u64+charged.receive as u64);
                }
                if on {
                    let base = cuteafd_loader::families::kimi_k3::allocation::NativeLaneLayout::for_ranks(&cfg, rows, unit,
                        1_048_576, cuteafd_loader::families::kimi_k3::allocation::NativeScratch::from_manifest_for_ranks(&manifest,ranks)?,ranks)?;
                    assert_eq!(charged.stage_bytes, base.clone().with_core_stages(expected_stages)?.bytes()? - base.bytes()?);
                }
            }
        }
        // A duplicate exact geometry is ambiguous, never selected by table order.
        let mut duplicate=manifest.clone();
        let first=duplicate["families"]["dense_trellis_k6"]["row_policies"][0].clone();
        duplicate["families"]["dense_trellis_k6"]["row_policies"].as_array_mut().unwrap().push(first);
        assert!(CoreCharges::from_package_for_ranks(&cfg,&inventory,64,64,&duplicate,ranks).is_err());
        }
        Ok(())
    }

    #[test]
    fn serialized_projections_charge_memberwise_high_water_not_per_layer_sum()->Result<()> {
        let mut shared=ProjectionLayout{rows:64,extents:BTreeMap::from([("rotated",256),("partial",4096),
            ("table",8),("accumulator",512)])};
        let other=ProjectionLayout{rows:64,extents:BTreeMap::from([("rotated",512),("partial",2048),
            ("table",8),("accumulator",1024)])};
        shared.merge(&other)?;
        assert_eq!(shared.bytes()?,512+8+1024+4096);
        let once=shared.clone();shared.merge(&other)?;assert_eq!(shared,once);
        assert!(shared.merge(&ProjectionLayout{rows:63,..other}).is_err());
        Ok(())
    }

    #[test]
    fn trellis_live_probe_checks_every_reachable_bucket_not_only_max_rows() -> Result<()> {
        use cuteafd_ffi::dense_trellis::{fused_scratch_bytes, TrellisDType, TrellisRoute};
        use serde_json::json;

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let (k, n, side, fused_cap) = (128usize, 256usize, 1usize, 32usize);
        let ptrs = |names: &[&str], live: bool| names.iter().copied()
            .chain(live.then_some("live_rows_ptr"))
            .map(|p| json!({"name": p})).collect::<Vec<_>>();
        let geom = |mut g: serde_json::Value, live: bool| {
            if live { g["live_rows"] = json!(true); }
            g
        };

        let input = |live: bool| json!({
            "name": if live { "dense_trellis_k6_trellis_input_k128_bf16_live" } else { "dense_trellis_k6_trellis_input_k128_bf16" },
            "capacity_rows": 4096,
            "pointers": ptrs(&["input", "suh", "rotated", "input_block_scales"], live),
            "scalars": [{"type": "int32"}, {"type": "int32"}],
            "scratch_bytes_at_capacity": {},
            "geometry": geom(json!({"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096}), live),
        });
        let core = |live: bool| {
            let rows = if live { 64 } else { 4096 };
            json!({
                "name": if live { "dense_trellis_k6_trellis_fixture_mul1_k8_live" } else { "dense_trellis_k6_trellis_fixture_mul1_k8" },
                "capacity_rows": rows,
                "pointers": ptrs(&["rotated_inputs", "payload", "input_block_scales", "partial", "output"], live),
                "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {"partial": rows * n * 4},
                "geometry": geom(json!({
                    "abi_version": 1, "input_features": k, "output_features": n, "bits": 8,
                    "codebook": "mul1", "sharded_side": side, "rotation_count": 1, "max_rows": rows,
                    "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16", "ctas_per_sm": 4,
                }), live),
            })
        };
        let output = |live: bool| json!({
            "name": if live { "dense_trellis_k6_trellis_output_n256_bf16_live" } else { "dense_trellis_k6_trellis_output_n256_bf16" },
            "capacity_rows": 4096,
            "pointers": ptrs(&["input", "svh", "output"], live),
            "scalars": [{"type": "int32"}, {"type": "int32"}],
            "scratch_bytes_at_capacity": {},
            "geometry": geom(json!({"features": n, "output_dtype": "bf16", "max_rows": 4096}), live),
        });
        let fused_scratch = fused_scratch_bytes(fused_cap, k, n)?;
        let fused = |live: bool| json!({
            "name": if live { "dense_trellis_k6_trellis_fixture_mul1_k8_fused_live" } else { "dense_trellis_k6_trellis_fixture_mul1_k8_fused" },
            "capacity_rows": fused_cap,
            "pointers": ptrs(&["x", "payload", "suh", "svh", "scratch", "output"], live),
            "scalars": [{"type": "int32"}, {"type": "int32"}],
            "scratch_bytes_at_capacity": {"scratch": fused_scratch},
            "geometry": geom(json!({
                "abi_version": 1, "fused_transform": true, "input_features": k, "output_features": n,
                "bits": 8, "codebook": "mul1", "sharded_side": side, "max_rows": fused_cap,
                "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16", "output_dtype": "bf16",
                "ctas_per_sm": 4, "exact_row_cap": fused_cap, "decode_route_thresholds": [],
            }), live),
        });
        let family = json!({
            "dense_trellis_k6": {
                "abi_version": 1,
                "row_policies": [{
                    "shape": "fixture",
                    "input_features": k,
                    "output_features": n,
                    "sharded_side": side,
                    "bits": 8,
                    "codebook": "mul1",
                    "native_program": "trellis_fixture_mul1_k8",
                    "native_input": "trellis_input_k128_bf16",
                    "output_program": "trellis_output_n256_bf16",
                    "fused_program": "trellis_fixture_mul1_k8_fused",
                }],
            }
        });

        // Largest bucket (64) uses the bound unfused live twin, while smaller buckets (<= 32)
        // select the fused route whose `_live` twin is missing: probing the effective ladder MUST catch it!
        let mut missing_fused = vec![
            input(false), core(false), output(false), fused(false),
            input(true), core(true), output(true),
        ];
        fixture.register_programs(&library, &missing_fused)?;
        let programs = library.programs()?.with_manifest_value(json!({"families": family, "programs": missing_fused}))?;
        let projection = Projection::load_geometry_bits(&programs, k, n, side, 8, "mul1", 64, TrellisDType::Bf16)?;
        assert!(projection.live_covers(TrellisRoute::Local, 64), "largest bucket unfused twin exists");
        assert!(!projection.live_covers(TrellisRoute::Local, 32), "smaller bucket fused twin is missing");
        let (mut ineligible, mut missing) = (Vec::new(), Vec::new());
        probe_trellis_live_buckets(&projection, TrellisRoute::Local, 64, &mut ineligible, &mut missing);
        missing.sort();
        missing.dedup();
        assert!(ineligible.is_empty(), "{ineligible:?}");
        assert_eq!(missing, vec!["dense_trellis_k6_trellis_fixture_mul1_k8_fused_live".to_string()]);

        // Adding the fused `_live` twin covers every bucket in the 64-row ladder cleanly.
        missing_fused.push(fused(true));
        fixture.register_programs(&library, &missing_fused)?;
        let programs = library.programs()?.with_manifest_value(json!({"families": family, "programs": missing_fused}))?;
        let projection = Projection::load_geometry_bits(&programs, k, n, side, 8, "mul1", 64, TrellisDType::Bf16)?;
        let (mut ineligible, mut missing) = (Vec::new(), Vec::new());
        probe_trellis_live_buckets(&projection, TrellisRoute::Local, 64, &mut ineligible, &mut missing);
        assert!(ineligible.is_empty() && missing.is_empty(), "{ineligible:?} {missing:?}");
        Ok(())
    }

    #[test]
    fn whole_ffn_down_routes_both_arms_through_fused_local_on_k8_and_unfused_on_k6() -> Result<()> {
        use crate::shared::memory::device::{Allocation, Device};
        use cuteafd_ffi::dense_trellis::{fused_scratch_bytes, TrellisDType, TrellisRoute};
        use cuteafd_loader::formats::{dense_trellis::TrellisSide, exl3_storage::Exl3Codebook};
        use serde_json::json;

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        fixture.strict_device_free(&library, true)?;

        let device = Device { library: &library, id: 0 };
        let (k, n, live_cap, fused_cap) = (128usize, 256usize, 160usize, 129usize);
        let activated = Allocation::new(device, live_cap * k * 2, crate::shared::memory::TEST)?;
        device.run(|| library.copy_h2d(activated.buffer, &7u32.to_ne_bytes()))?;
        let output = Allocation::new(device, live_cap * n * 2, crate::shared::memory::TEST)?;
        let live_header = Allocation::new(device, 256, crate::shared::memory::TEST)?;
        let live_ptr = live_header.buffer.ptr.cast::<u32>();
        let clear = |b: Buffer| Buffer { flags: 0, ..b };

        let ptrs = |names: &[&str], live: bool| names.iter().copied()
            .chain(live.then_some("live_rows_ptr"))
            .map(|p| json!({"name": p})).collect::<Vec<_>>();
        let geom = |mut g: serde_json::Value, live: bool| {
            if live { g["live_rows"] = json!(true); }
            g
        };

        // Case 1: K8 whole FFN (`shared_down_owned`, side=1, bits=8) as exported by
        // `kimik3_fused_k8_live_programs` + `_shared.py`: unfused core carries `8/32/48`
        // decode route edges (`_native.py:172,243`), has `fused` + `fused_live` (`max_rows=129`,
        // `decode_route_thresholds=[]`), and intentionally omits non-fused K8 core `_live`.
        // BOTH null (`off`/eager) AND non-null (`on`/bucketed) MUST route `rows <= 129` through
        // fused local (`F` / `L`) and fall back to unfused `ICO` only above `fused_cap` (`> 129`).
        //
        // Case 2: K6 whole FFN (`shared_down_owned`, side=1, bits=6): no fused program,
        // has unfused `input_live + core_live + output_live` up to 64 rows. Null runs `ICO` at
        // every width; non-null runs `ico` for `rows <= 64` and falls back to `ICO` above 64.
        for (bits, has_fused) in [(8usize, true), (6usize, false)] {
            let suffix = if bits == 8 { "_k8" } else { "" };
            let core_stem = format!("trellis_shared_down_owned_mul1{suffix}");
            let fused_stem = "trellis_shared_down_owned_mul1_k8_fused";
            let mk_input = |live: bool| json!({
                "name": format!("dense_trellis_k6_trellis_input_k{k}_bf16{}", if live { "_live" } else { "" }),
                "capacity_rows": 4096,
                "pointers": ptrs(&["input", "suh", "rotated", "input_block_scales"], live),
                "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {},
                "geometry": geom(json!({"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096}), live),
            });
            let mk_core = |live: bool| {
                let rows = if live { 64 } else { 4096 };
                json!({
                    "name": format!("dense_trellis_k6_{core_stem}{}", if live { "_live" } else { "" }),
                    "capacity_rows": rows,
                    "pointers": ptrs(&["rotated_inputs", "payload", "input_block_scales", "partial", "output"], live),
                    "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {"partial": rows * n * 4},
                    "geometry": geom(json!({
                        "abi_version": 1, "input_features": k, "output_features": n, "bits": bits,
                        "codebook": "mul1", "sharded_side": 1, "rotation_count": 1, "max_rows": rows,
                        "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16", "ctas_per_sm": 4,
                        "decode_route_thresholds": [8, 32, 48],
                    }), live),
                })
            };
            let mk_output = |live: bool| json!({
                "name": format!("dense_trellis_k6_trellis_output_n{n}_bf16{}", if live { "_live" } else { "" }),
                "capacity_rows": 4096,
                "pointers": ptrs(&["input", "svh", "output"], live),
                "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {},
                "geometry": geom(json!({"features": n, "output_dtype": "bf16", "max_rows": 4096}), live),
            });
            let mk_fused = |live: bool| json!({
                "name": format!("dense_trellis_k6_{fused_stem}{}", if live { "_live" } else { "" }),
                "capacity_rows": fused_cap,
                "pointers": ptrs(&["x", "payload", "suh", "svh", "scratch", "output"], live),
                "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {"scratch": fused_scratch_bytes(fused_cap, k, n).unwrap()},
                "geometry": geom(json!({
                    "abi_version": 1, "fused_transform": true, "input_features": k, "output_features": n,
                    "bits": 8, "codebook": "mul1", "sharded_side": 1, "max_rows": fused_cap,
                    "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16", "output_dtype": "bf16",
                    "ctas_per_sm": 4, "exact_row_cap": fused_cap, "decode_route_thresholds": [],
                }), live),
            });

            let mut entries = vec![mk_input(false), mk_core(false), mk_output(false), mk_output(true)];
            let mut tags = vec![b'I', b'C', b'O', b'o'];
            let mut policy = json!({
                "shape": "shared_down_owned", "input_features": k, "output_features": n,
                "sharded_side": 1, "bits": bits, "codebook": "mul1",
                "native_input": format!("trellis_input_k{k}_bf16"),
                "native_program": core_stem,
                "output_program": format!("trellis_output_n{n}_bf16"),
            });
            if has_fused {
                policy["fused_program"] = json!(fused_stem);
                entries.push(mk_fused(false));
                tags.push(b'F');
                entries.push(mk_fused(true));
                tags.push(b'L');
            } else {
                entries.push(mk_input(true));
                tags.push(b'i');
                entries.push(mk_core(true));
                tags.push(b'c');
            }

            fixture.register_programs(&library, &entries)?;
            let programs = library.programs()?.with_manifest_value(json!({
                "families": {"dense_trellis_k6": {"abi_version": 1, "row_policies": [policy]}},
                "programs": entries,
            }))?;
            let projection = Projection::load_geometry_bits(&programs, k, n, 1, bits, "mul1", live_cap, TrellisDType::Bf16)?;
            assert_eq!(projection.program.has_fused(), has_fused);
            assert!(projection.live_covers(TrellisRoute::Local, 64));
            assert_eq!(projection.program.decode_route_thresholds(TrellisRoute::Core, 64)?, vec![8, 32, 48]);
            if has_fused {
                assert!(projection.program.decode_route_thresholds(TrellisRoute::Local, 64)?.is_empty(),
                    "fused K8 local route avoids unfused 8/32/48 decode thresholds");
                assert!(!projection.live_covers(TrellisRoute::Core, 64),
                    "K8 side=1 has no unfused or raw_f32 live core; only Local fused_local_live covers it");
            } else {
                assert_eq!(projection.program.decode_route_thresholds(TrellisRoute::Local, 64)?, vec![8, 32, 48]);
            }

            let mut scratch = ProjectionLayout::new(&projection.program, live_cap)?
                .allocate_packed(device, crate::shared::memory::TEST)?;
            device.run(|| library.copy_h2d(scratch.buffers["accumulator"], &7u32.to_ne_bytes()))?;
            let table_word = (scratch.buffers["rotated"].ptr as usize as u32).max(1);
            for (idx, &tag) in tags.iter().enumerate() {
                let ready = if matches!(tag, b'C' | b'c') { table_word } else { 7 };
                fixture.register_reply(&library, idx as u32, ready, tag)?;
            }
            for buf in scratch.buffers.values_mut() { buf.flags = 0; }

            let mut weights = CoreWeights {
                payload: Allocation::new(device, k * n * bits / 8, crate::shared::memory::TEST)?,
                suh: Allocation::new(device, k * 2, crate::shared::memory::TEST)?,
                svh: Allocation::new(device, n * 2, crate::shared::memory::TEST)?,
                shape: [n, k],
                side: TrellisSide::Output,
                bits,
                codebook: Exl3Codebook::Mul1,
            };
            let saved_flags = (weights.payload.buffer.flags, weights.suh.buffer.flags, weights.svh.buffer.flags);
            weights.payload.buffer.flags = 0;
            weights.suh.buffer.flags = 0;
            weights.svh.buffer.flags = 0;

            let down = Projected { projection: &projection, weights: &weights, scratch: &scratch };
            for rows in [1usize, 8, 16, 32, 48, 64, 129, 130, 160] {
                let expected_null = if has_fused && rows <= fused_cap { "F" } else { "ICO" };
                let before = fixture.events()?.len();
                whole_ffn_down_live(&down, rows, clear(activated.buffer), clear(output.buffer),
                    std::ptr::null(), std::ptr::null_mut())?;
                let got: String = fixture.events()?[before..].chars()
                    .filter(|c| matches!(c, 'I'|'C'|'O'|'F'|'L'|'i'|'c'|'o')).collect();
                assert_eq!(got, expected_null,
                    "bits={bits} rows={rows} null live_rows_ptr must route via Projection::local");

                let expected_live = if has_fused {
                    if rows <= fused_cap { "L" } else { "ICO" }
                } else if rows <= 64 {
                    "ico"
                } else {
                    "ICO"
                };
                let before = fixture.events()?.len();
                whole_ffn_down_live(&down, rows, clear(activated.buffer), clear(output.buffer),
                    live_ptr, std::ptr::null_mut())?;
                let got: String = fixture.events()?[before..].chars()
                    .filter(|c| matches!(c, 'I'|'C'|'O'|'F'|'L'|'i'|'c'|'o')).collect();
                assert_eq!(got, expected_live,
                    "bits={bits} rows={rows} non-null live_rows_ptr must route via Projection::local_live");
            }
            (weights.payload.buffer.flags, weights.suh.buffer.flags, weights.svh.buffer.flags) = saved_flags;
        }

        // Case 3: K-split (`side == 2`) must fail closed on both null and non-null paths without launching.
        let side2_entries = vec![
            json!({"name": format!("dense_trellis_k6_trellis_input_k{k}_bf16"), "capacity_rows": 4096,
                "pointers": ptrs(&["input", "suh", "rotated", "input_block_scales"], false),
                "scalars": [{"type": "int32"}, {"type": "int32"}], "scratch_bytes_at_capacity": {},
                "geometry": {"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096}}),
            json!({"name": "dense_trellis_k6_trellis_shared_down_tp2_mul1", "capacity_rows": 4096,
                "pointers": ptrs(&["rotated_inputs", "payload", "input_block_scales", "partial", "output"], false),
                "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {"partial": 4096 * n * 4},
                "geometry": {"abi_version": 1, "input_features": k, "output_features": n, "bits": 6,
                    "codebook": "mul1", "sharded_side": 2, "rotation_count": 1, "max_rows": 4096,
                    "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16", "ctas_per_sm": 4}}),
            json!({"name": format!("dense_trellis_k6_trellis_output_n{n}_bf16"), "capacity_rows": 4096,
                "pointers": ptrs(&["input", "svh", "output"], false),
                "scalars": [{"type": "int32"}, {"type": "int32"}], "scratch_bytes_at_capacity": {},
                "geometry": {"features": n, "output_dtype": "bf16", "max_rows": 4096}}),
        ];
        fixture.register_programs(&library, &side2_entries)?;
        let side2_programs = library.programs()?.with_manifest_value(json!({
            "families": {"dense_trellis_k6": {"abi_version": 1, "row_policies": [{
                "shape": "shared_down_tp2", "input_features": k, "output_features": n,
                "sharded_side": 2, "bits": 6, "codebook": "mul1",
                "native_input": format!("trellis_input_k{k}_bf16"),
                "native_program": "trellis_shared_down_tp2_mul1",
                "output_program": format!("trellis_output_n{n}_bf16"),
            }]}},
            "programs": side2_entries,
        }))?;
        let side2_proj = Projection::load_geometry_bits(&side2_programs, k, n, 2, 6, "mul1", 64, TrellisDType::Bf16)?;
        let side2_scratch = ProjectionLayout::new(&side2_proj.program, 64)?
            .allocate_packed(device, crate::shared::memory::TEST)?;
        let side2_weights = CoreWeights {
            payload: Allocation::new(device, k * n * 6 / 8, crate::shared::memory::TEST)?,
            suh: Allocation::new(device, k * 2, crate::shared::memory::TEST)?,
            svh: Allocation::new(device, n * 2, crate::shared::memory::TEST)?,
            shape: [n, k],
            side: TrellisSide::Input,
            bits: 6,
            codebook: Exl3Codebook::Mul1,
        };
        let side2_down = Projected { projection: &side2_proj, weights: &side2_weights, scratch: &side2_scratch };
        for ptr in [std::ptr::null(), live_ptr] {
            let err = whole_ffn_down_live(&side2_down, 8, clear(activated.buffer), clear(output.buffer),
                ptr, std::ptr::null_mut()).unwrap_err().to_string();
            assert!(err.contains("whole Kimi FFN must have native local egress"), "{err}");
        }
        Ok(())
    }
}
