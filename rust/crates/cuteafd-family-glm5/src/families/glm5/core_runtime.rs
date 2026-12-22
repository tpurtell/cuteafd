//! GLM's native K6 projection seams over shared compressed-weight owners.
use crate::shared::{dense_trellis::{CoreWeights, Projection, ProjectionLayout, ProjectionScratch},
    memory::{device::{Allocation, Device}, Tag}};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, dense_trellis::TrellisDType, programs::Programs,
    Bf16F32Add, F32Bf16Narrow, V41PeerCopy};
use std::{collections::BTreeMap, ffi::c_void};

/// Every actual header-selected geometry is resolved before capture. Projection
/// scratch is serialized; the caller retains split output cores in row slots.
pub struct CorePrograms<'a> {
    projections: BTreeMap<(usize, usize, usize, &'static str, usize), Projection<'a>>,
    layouts: [Option<ProjectionLayout>; 2],
    stages: [cuteafd_loader_glm5::families::glm5::core::CoreStageLayout; 2],
    native_bf16: [cuteafd_ffi::draft_projection::DraftProjections<'a>; 2],
    native_fp8: [[cuteafd_ffi::native_attention::Fp8Projections<'a>; 2]; 2],
    native_scratch: [usize; 2],
    native_programs: Vec<String>,
    pub add: Bf16F32Add<'a>,
    pub narrow: F32Bf16Narrow<'a>,
    pub copy: V41PeerCopy<'a>,
}
impl<'a> CorePrograms<'a> {
    pub fn new(programs: &'a Programs<'a>, cfg: &cuteafd_loader_glm5::families::glm5::GlmDsaConfig,
        layers: &[super::weights::GlmLayer<'_>], decode_rows: usize, unit: usize, ranks: usize,
        admitted: Option<&cuteafd_loader_glm5::families::glm5::core::CoreRankLayout>) -> Result<Option<Self>> {
        let decode_cap = cuteafd_loader_glm5::placement::families::glm5::decode_program_rows(decode_rows as u64) as usize;
        let rows = unit.max(decode_rows);
        let mut projections = BTreeMap::new();
        let mut layouts: [Option<ProjectionLayout>; 2] = [None, None];
        for weights in layers.iter().flat_map(|layer| layer.core.values()) {
            let key = projection_key(weights);
            if projections.contains_key(&key) { continue; }
            let projection = Projection::load_geometry_bits_base_only(programs, key.0, key.1, key.2, key.4, key.3,
                rows, TrellisDType::Bf16)?;
            ProjectionLayout::new(&projection.program, rows)?;
            let fused = projection.program.has_fused();
            for (layout, rows) in layouts.iter_mut().zip([decode_rows, unit]) {
                let required = cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout::new_with_fused(
                    key.0, key.1, rows, fused)?;
                let required = ProjectionLayout { rows, extents: required.extents };
                if let Some(layout) = layout { layout.merge(&required)?; } else { *layout = Some(required); }
            }
            projections.insert(key, projection);
        }
        if projections.is_empty() && layers.iter().all(|layer| layer.attention_native.is_empty()) {
            ensure!(admitted.is_none_or(|a| a.body.is_empty()), "GLM K6 admitted body has no loaded owners");
            return Ok(None);
        }
        let admitted = admitted.context("GLM K6 body has no admitted native layout")?;
        let layouts = [layouts[0].take(), layouts[1].take()];
        for (actual, expected) in layouts.iter().zip([admitted.decode.as_ref(), admitted.prefill.as_ref()]) {
            ensure!(actual.as_ref().map(|layout| (layout.rows, &layout.extents))
                == expected.map(|layout| (layout.rows, &layout.extents)),
                "GLM K6 loaded body scratch differs from admission");
        }
        use cuteafd_ffi::draft_projection::{DraftProjections, ProjectionOutput};
        use cuteafd_ffi::native_attention::Fp8Projections;
        use cuteafd_loader_glm5::families::glm5::core::native_output;
        use cuteafd_loader_placement::{placement::planner::native_attention::NativeProgram, placement::planner::native_attention::NativePrograms};
        let native_layouts = layers.iter().flat_map(|layer| layer.attention_native.values())
            .map(|weight| &weight.layout).collect::<Vec<_>>();
        let requests = native_layouts.iter().map(|&layout| NativeProgram { layout,
            output: native_output(layout) }).collect::<Vec<_>>();
        let mut native_programs = std::collections::BTreeSet::new();
        for selected in [
            NativePrograms::resolve_decode(&requests, decode_cap, None)?,
            NativePrograms::resolve(&requests, unit, None)?,
        ] {
            for name in &selected.programs {
                ensure!(programs.contains(name), "GLM native projection export {name} missing before capture");
            }
            native_programs.extend(selected.programs);
        }
        let native_programs = native_programs.into_iter().collect();
        let shapes = |fp8, f32| native_layouts.iter()
            .filter(|layout| layout.fp8 == fp8 && (native_output(layout) == ProjectionOutput::F32) == f32)
            .map(|layout| (layout.shape[1], layout.shape[0])).collect::<Vec<_>>();
        let native_bf16 = [
            DraftProjections::load_with_output_base_only(programs, &shapes(false, false), rows, ProjectionOutput::Bf16)?,
            DraftProjections::load_with_output_base_only(programs, &shapes(false, true), rows, ProjectionOutput::F32)?,
        ];
        let native_fp8 = [
            [
                Fp8Projections::load_decode_base_only(programs, &shapes(true, false), decode_cap, ProjectionOutput::Bf16)?,
                Fp8Projections::load_decode_base_only(programs, &shapes(true, true), decode_cap, ProjectionOutput::F32)?,
            ],
            [
                Fp8Projections::load_base_only(programs, &shapes(true, false), unit, ProjectionOutput::Bf16)?,
                Fp8Projections::load_base_only(programs, &shapes(true, true), unit, ProjectionOutput::F32)?,
            ],
        ];
        let mut native_scratch = [0usize; 2];
        for (index, group) in native_fp8.iter().enumerate() {
            for (output, registry) in group.iter().enumerate() {
                for (k, n) in shapes(true, output == 1) {
                    native_scratch[index] = native_scratch[index].max(registry.scratch_bytes(k, n)?);
                }
            }
        }
        ensure!(native_scratch == admitted.native_scratch, "GLM native scratch differs from admission");
        let mut actual = layers.iter().flat_map(|layer| layer.attention_native.values())
            .map(|weight| weight.layout.clone()).collect::<Vec<_>>();
        let mut expected = admitted.native.clone();
        actual.sort_by(|a,b| a.stem.cmp(&b.stem)); expected.sort_by(|a,b| a.stem.cmp(&b.stem));
        ensure!(actual == expected, "GLM native projection owners differ from admission");
        // Neutral projection and GLM stage namespaces are distinct; both must
        // resolve on this rank before an unmatched peer wait or graph capture.
        let wide_decode = decode_cap > super::engine::DECODE_ROWS;
        programs.load_matching(|name| stage_program(name, ranks) && (wide_decode || !super::engine::is_wide_decode_program(name)))?;
        let owned = layers.iter().any(|layer| layer.attention_owner.is_some());
        for inter in [cfg.dense_intermediate / ranks, cfg.moe_intermediate * cfg.shared_experts / ranks] {
            let name = if cfg.variant.is_glm() {
                format!("{}_stage_swiglu_i{inter}", if ranks == 2 { "glm2" } else { "glm" })
            } else { format!("{}_swiglu_i{inter}", cfg.program_family()) };
            programs.program(&name, &["gate", "up", "hidden"])?;
        }
        let stages = [cuteafd_loader_glm5::families::glm5::core::CoreStageLayout::new(cfg, decode_rows, ranks, owned)?,
            cuteafd_loader_glm5::families::glm5::core::CoreStageLayout::new(cfg, unit, ranks, owned)?];
        ensure!(admitted.stages.as_ref() == Some(&stages), "GLM K6 loaded BF16 stages differ from admission");
        Ok(Some(Self { projections, layouts, stages, native_bf16, native_fp8, native_scratch, native_programs,
            add: programs.library().bf16_f32_add()?, narrow: programs.library().f32_bf16_narrow()?, copy: programs.library().v41_peer_copy()? }))
    }
    /// Include native input/core/output policy entries, including split-K's
    /// row transition. Missing exporter metadata disables exact packing.
    pub fn packed_programs(&self) -> impl Iterator<Item = &str> {
        self.projections.values().flat_map(|projection| {
            let p = projection.program.policy();
            [p.native_input.as_str(), p.native.as_str(), p.output_program.as_str()]
        }).chain(self.native_programs.iter().map(String::as_str))
    }

    pub fn projection(&self, weights: &CoreWeights<'_>) -> Result<&Projection<'a>> {
        self.projections.get(&projection_key(weights)).context("GLM K6 geometry not bound before capture")
    }

    pub fn projections_thresholds(&self, max_rows: usize)
        -> Result<Vec<crate::shared::decode_graph::ProjectionThreshold>> {
        core_projections_thresholds(&self.projections, &self.native_bf16, max_rows)
    }

    /// Validate and load this rank's typed `*_live` decode twins (Trellis, decode-stage FP8,
    /// and BF16) on the caller's current CUDA device during bucket admission.
    pub fn bind_live_decode(
        &mut self,
        programs: &'a Programs<'a>,
        rank: usize,
        decode_rows: usize,
    ) -> crate::shared::decode_graph::LiveDecodeRequirements {
        bind_core_live_decode(&mut self.projections, &mut self.native_fp8[0], &mut self.native_bf16, programs, rank, decode_rows)
    }

    #[cfg(test)]
    pub fn for_live_bind_test(
        programs: &'a Programs<'a>,
        fp8_shapes: &[(usize, usize)],
        bf16_shapes: &[(usize, usize)],
    ) -> Result<Self> {
        use cuteafd_ffi::draft_projection::{DraftProjections, ProjectionOutput};
        use cuteafd_ffi::native_attention::Fp8Projections;
        let stage = || cuteafd_loader_glm5::families::glm5::core::CoreStageLayout { extents: BTreeMap::new() };
        Ok(Self {
            projections: BTreeMap::new(),
            layouts: [None, None],
            stages: [stage(), stage()],
            native_bf16: [
                DraftProjections::load_with_output_base_only(programs, bf16_shapes, super::engine::DECODE_ROWS, ProjectionOutput::Bf16)?,
                DraftProjections::load_with_output_base_only(programs, &[], super::engine::DECODE_ROWS, ProjectionOutput::F32)?,
            ],
            native_fp8: [
                [
                    Fp8Projections::load_base_only(programs, fp8_shapes, super::engine::DECODE_ROWS, ProjectionOutput::Bf16)?,
                    Fp8Projections::load_base_only(programs, &[], super::engine::DECODE_ROWS, ProjectionOutput::F32)?,
                ],
                [
                    Fp8Projections::load_base_only(programs, &[], super::engine::DECODE_ROWS, ProjectionOutput::Bf16)?,
                    Fp8Projections::load_base_only(programs, &[], super::engine::DECODE_ROWS, ProjectionOutput::F32)?,
                ],
            ],
            native_scratch: [0, 0],
            native_programs: Vec::new(),
            add: programs.library().bf16_f32_add()?,
            narrow: programs.library().f32_bf16_narrow()?,
            copy: programs.library().v41_peer_copy()?,
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub fn native(&self, weights: &crate::shared::native_attention::NativeAttentionWeights<'_>,
        scratch: &CoreScratch<'_>, input: Buffer, output: Buffer, rows: usize, stream: *mut c_void) -> Result<()> {
        let [n, k] = weights.layout.shape;
        let f32 = usize::from(cuteafd_loader_glm5::families::glm5::core::native_output(&weights.layout)
            == cuteafd_ffi::draft_projection::ProjectionOutput::F32);
        // SAFETY: rank-local admitted owners and scratch outlive the ordered stream;
        // typed projection wrappers validate output extents before launch.
        unsafe {
            if weights.layout.fp8 {
                self.native_fp8[usize::from(scratch.prefill)][f32].launch(input.ptr,
                    weights.values.buffer.ptr, weights.scales.as_ref().context("GLM native scales")?.buffer.ptr,
                    output, scratch.native.as_ref().context("GLM native FP8 scratch")?.buffer, rows, k, n, stream)?;
            } else {
                self.native_bf16[f32].launch_checked(input.ptr, weights.values.buffer.ptr, output, rows, k, n, stream)?;
            }
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn native_live(&self, weights: &crate::shared::native_attention::NativeAttentionWeights<'_>,
        scratch: &CoreScratch<'_>, input: Buffer, output: Buffer, rows: usize,
        live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        if live_rows_ptr.is_null() {
            return self.native(weights, scratch, input, output, rows, stream);
        }
        ensure!(!scratch.prefill, "GLM live native projection requires decode scratch");
        let [n, k] = weights.layout.shape;
        let f32 = usize::from(cuteafd_loader_glm5::families::glm5::core::native_output(&weights.layout)
            == cuteafd_ffi::draft_projection::ProjectionOutput::F32);
        // SAFETY: rank-local admitted owners and scratch outlive the ordered stream;
        // `live_rows_ptr` points to this rank's persistent `DecodeStepHeader.live_rows`;
        // typed projection wrappers validate output extents and alignment before launch.
        unsafe {
            if weights.layout.fp8 {
                self.native_fp8[0][f32].launch_live(input.ptr,
                    weights.values.buffer.ptr, weights.scales.as_ref().context("GLM native scales")?.buffer.ptr,
                    output, scratch.native.as_ref().context("GLM native FP8 scratch")?.buffer,
                    rows, k, n, live_rows_ptr, stream)?;
            } else {
                self.native_bf16[f32].launch_live(input.ptr, weights.values.buffer.ptr,
                    output, rows, k, n, live_rows_ptr, stream)?;
            }
        }
        Ok(())
    }
    pub fn allocate(&self, device: Device<'a>, rows: usize, decode: bool) -> Result<CoreScratch<'a>> {
        let index = usize::from(!decode);
        let layout = &self.layouts[index];
        let projection = layout.as_ref().map(|layout| {
            ensure!(rows == layout.rows, "GLM K6 scratch differs from admitted row capacity");
            layout.allocate(device, crate::shared::memory::Tag::workspace("glm/native-projection"))
        }).transpose()?;
        let stages = self.stages[index].extents.iter().map(|(&name, &bytes)|
            Ok((name, Allocation::new(device, bytes, Tag::workspace("glm/core-scratch"))?))).collect::<Result<_>>()?;
        let native = (self.native_scratch[index] > 0)
            .then(|| Allocation::new(device, self.native_scratch[index], Tag::workspace("glm/core-scratch"))).transpose()?;
        Ok(CoreScratch { projection, stages, native, prefill: !decode })
    }
}

fn core_projections_thresholds(
    projections: &BTreeMap<(usize, usize, usize, &'static str, usize), Projection<'_>>,
    native_bf16: &[cuteafd_ffi::draft_projection::DraftProjections<'_>],
    max_rows: usize,
) -> Result<Vec<crate::shared::decode_graph::ProjectionThreshold>> {
    use cuteafd_ffi::dense_trellis::TrellisRoute;
    let mut out = Vec::new();
    for (&(_, _, side, _, _), projection) in projections {
        let route = if side == 2 { TrellisRoute::Core } else { TrellisRoute::Local };
        for edge in projection.program.decode_route_thresholds(route, max_rows)? {
            out.push(crate::shared::decode_graph::ProjectionThreshold {
                name: "dense_trellis",
                skinny_rows: edge,
            });
        }
    }
    for registry in native_bf16 {
        for edge in registry.decode_route_thresholds(max_rows) {
            out.push(crate::shared::decode_graph::ProjectionThreshold {
                name: "draft_bf16",
                skinny_rows: edge,
            });
        }
    }
    Ok(out)
}

fn format_rank_live_issue(issue: String, rank: usize) -> String {
    if let Some((name, detail)) = issue.split_once(" (") {
        format!("{name} (rank {rank}: {detail}")
    } else {
        format!("{issue} (rank {rank})")
    }
}

fn bind_core_live_decode<'a>(
    projections: &mut BTreeMap<(usize, usize, usize, &'static str, usize), Projection<'a>>,
    native_fp8: &mut [cuteafd_ffi::native_attention::Fp8Projections<'a>],
    native_bf16: &mut [cuteafd_ffi::draft_projection::DraftProjections<'a>],
    programs: &'a Programs<'a>,
    rank: usize,
    decode_rows: usize,
) -> crate::shared::decode_graph::LiveDecodeRequirements {
    use cuteafd_ffi::dense_trellis::TrellisRoute;
    let buckets = crate::shared::decode_graph::zero_waste_row_buckets(decode_rows);
    let mut missing = std::collections::BTreeSet::new();
    for (&(_, _, side, _, _), projection) in projections.iter_mut() {
        let route = if side == 2 { TrellisRoute::Core } else { TrellisRoute::Local };
        // K-split egress (`reduced_live` and `local_partial_live`) needs the live output twin
        // on both non-fused K6 and fused K8 cores so padded bucket rows do zero wasted work.
        let require_output_live = side == 2;
        for issue in projection.bind_live(programs, route, buckets, require_output_live) {
            missing.insert(format_rank_live_issue(issue, rank));
        }
    }
    for registry in native_fp8.iter_mut() {
        for issue in registry.bind_live(programs) {
            missing.insert(format_rank_live_issue(issue, rank));
        }
    }
    for registry in native_bf16.iter_mut() {
        for issue in registry.bind_live(programs) {
            missing.insert(format_rank_live_issue(issue, rank));
        }
    }
    crate::shared::decode_graph::LiveDecodeRequirements::checked(
        Vec::new(),
        missing.into_iter().collect(),
    )
}

/// Static conservative baseline of GLM 5.3 / Mistral Large 4 projection and trellis
/// decode skinny-row thresholds merged with the manifest-derived thresholds from
/// [`core_projections_thresholds`] inside `set_decode_graph_buckets` before calling
/// `check_bucket_thresholds`.
pub(super) fn glm_projection_thresholds() -> Vec<crate::shared::decode_graph::ProjectionThreshold> {
    use crate::shared::decode_graph::ProjectionThreshold;
    vec![
        ProjectionThreshold { name: "trellis.m8", skinny_rows: 8 },
        ProjectionThreshold { name: "trellis.m16", skinny_rows: 16 },
        ProjectionThreshold { name: "trellis.m32", skinny_rows: 32 },
        ProjectionThreshold { name: "trellis.m48", skinny_rows: 48 },
        ProjectionThreshold { name: "bf16.decode_gemv", skinny_rows: 8 },
        ProjectionThreshold { name: "fp8.decode_gemv", skinny_rows: 16 },
    ]
}

pub struct CoreScratch<'a> {
    pub projection: Option<ProjectionScratch<'a>>,
    stages: BTreeMap<&'static str, Allocation<'a>>,
    pub native: Option<Allocation<'a>>,
    prefill: bool,
}
impl CoreScratch<'_> {
    pub fn allocation_stages(&self) -> impl Iterator<Item = (&'static str, Buffer)> + '_ {
        self.stages.iter().map(|(&name, owner)| (name, owner.buffer))
    }

    pub fn stage(&self, name: &str) -> Result<Buffer> {
        Ok(self.stages.get(name).with_context(|| format!("GLM K6 missing stage {name}"))?.buffer)
    }
}
fn stage_program(name: &str, ranks: usize) -> bool {
    !name.ends_with("_live")
        && cuteafd_loader_glm5::families::glm5::DensePrograms::Trellis.stage(name, ranks == 2)
}
fn projection_key(weights: &CoreWeights<'_>) -> (usize, usize, usize, &'static str, usize) {
    use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
    (weights.shape[1], weights.shape[0], if weights.side == TrellisSide::Input { 2 } else { 1 }, book(weights), weights.bits)
}

pub use crate::shared::dense_trellis::head_launch;

/// GLM retains its own target/drafter scratch, while the FP8 launch is shared
/// with Muse and Step. Both formats enforce same-stream FIFO before reuse.
pub enum CoreHead<'a> {
    Trellis(crate::shared::dense_trellis::CoreHead<'a>),
    Fp8 { executor: crate::shared::target_head::BlockFp8Head<'a>, scratch: Allocation<'a>,
        device:Device<'a>,stream:*mut c_void },
}
impl<'a> CoreHead<'a> {
    pub fn new(programs:&'a Programs<'a>,weights:&super::weights::GlmHead<'a>,rows:usize,
        device:Device<'a>,stream:*mut c_void,admitted:&cuteafd_loader_glm5::families::glm5::core::CoreRankLayout,
        draft:bool,tag:Tag) -> Result<Self> {
        match weights {
            super::weights::GlmHead::K6(weights) => {
                let layout = if draft { &admitted.draft_head } else { &admitted.target_head }
                    .as_ref().context("GLM trellis head scratch not admitted")?;
                Ok(Self::Trellis(crate::shared::dense_trellis::CoreHead::new(programs,weights,rows,
                    device,stream,layout,tag)?))
            }
            super::weights::GlmHead::BlockFp8(weights) => {
                let executor = device.run(|| crate::shared::target_head::BlockFp8Head::load(programs,weights.layout.shape))?;
                let bytes = if draft { admitted.fp8_draft_head_scratch } else { admitted.fp8_head_scratch }
                    .context("GLM FP8 head scratch not admitted")?;
                ensure!(bytes == executor.scratch_bytes()?,"GLM FP8 head scratch differs from admission");
                Ok(Self::Fp8 { executor,scratch:Allocation::new(device,bytes,tag)?,device,stream })
            }
            _ => anyhow::bail!("GLM native head binding received BF16/row-FP8 head"),
        }
    }
    pub fn launch(&self,weights:&super::weights::GlmHead<'_>,input:Buffer,output:Buffer,
        rows:usize,stream:*mut c_void) -> Result<()> {
        match (self,weights) {
            (Self::Trellis(head),super::weights::GlmHead::K6(weights)) => head.launch(weights,input,output,rows,stream),
            (Self::Fp8 { executor,scratch,device,stream:bound },super::weights::GlmHead::BlockFp8(weights)) => {
                ensure!(stream == *bound,"GLM shared FP8 head scratch borrowed on foreign stream");
                device.run(|| executor.launch(rows,input,weights,output,scratch.buffer,stream))
            }
            _ => anyhow::bail!("GLM native head binding/storage differs"),
        }
    }
    pub fn target<'s>(&'s self,weights:&'s super::weights::GlmHead<'_>)
        -> crate::shared::speculation::dflash::TargetHead<'s> {
        crate::shared::speculation::dflash::TargetHead::Launch(Box::new(move |input,logits,rows,stream| {
            let (device,k,n) = match (self,weights) {
                (Self::Trellis(_),super::weights::GlmHead::K6(weights)) =>
                    (weights.payload.buffer.device_id,weights.shape[1],weights.shape[0]),
                (Self::Fp8 { device,.. },super::weights::GlmHead::BlockFp8(weights)) =>
                    (device.id,weights.layout.shape[1],weights.layout.shape[0]),
                _ => anyhow::bail!("GLM borrowed native head storage differs"),
            };
            let buffer = |ptr,bytes| Buffer { ptr,bytes,device_id:device,flags:0 };
            self.launch(weights,buffer(input.cast_mut(),rows*k*2),buffer(logits.cast(),rows*n*4),rows,stream)
        }))
    }
    pub fn allocation_scratch(&self) -> Option<&ProjectionScratch<'a>> {
        match self { Self::Trellis(head) => head.allocation_scratch(), Self::Fp8 {..} => None }
    }
    pub fn fp8_scratch(&self) -> Option<Buffer> {
        match self { Self::Fp8 { scratch,..} => Some(scratch.buffer),_=>None }
    }
}


/// Copy only logical columns after the complete stored-N transform has run.
pub fn pack_layout(rows: usize, stored: usize, logical: usize, pitch: usize, column: usize)
    -> Result<(usize, usize, usize, usize)> {
    ensure!(rows > 0 && stored >= logical && logical > 0
        && column.checked_add(logical).is_some_and(|end| end <= pitch),
        "GLM K6 logical crop/pack geometry");
    let bytes = |n: usize| n.checked_mul(2).ok_or_else(|| anyhow::anyhow!("GLM K6 pack byte overflow"));
    let source = rows.checked_mul(stored).ok_or_else(|| anyhow::anyhow!("GLM K6 source extent overflow"))?;
    let target = rows.checked_mul(pitch).ok_or_else(|| anyhow::anyhow!("GLM K6 target extent overflow"))?;
    bytes(source)?; bytes(target)?;
    Ok((bytes(stored)?, bytes(pitch)?, bytes(logical)?, bytes(column)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_target_head_rejects_concurrent_foreign_stream_before_scratch_use() -> Result<()> {
        let bound = std::ptr::without_provenance_mut::<c_void>(1);
        let peer = std::ptr::without_provenance_mut::<c_void>(2);
        let unit = std::ptr::without_provenance_mut::<c_void>(3);
        // Pending GPU users do not finish between these host hooks. On the
        // bound stream their execution is FIFO; a foreign stream could race.
        let mut pending = Vec::new();
        for (path, rows, stream) in [("decode", 1, bound), ("prefill", 64, bound),
            ("prefill-peer", 32, peer), ("decode-unit", 1, unit), ("decode", 20, bound)] {
            let result = head_launch(64, bound, rows, stream, || {
                pending.push((path, stream));
                Ok(())
            });
            assert_eq!(result.is_ok(), stream == bound);
        }
        assert_eq!(pending.iter().map(|(path, _)| *path).collect::<Vec<_>>(), ["decode", "prefill", "decode"]);
        assert!(pending.iter().all(|(_, stream)| *stream == bound));
        for rows in [0, 65] {
            assert!(head_launch(64, bound, rows, bound, || -> Result<()> {
                panic!("invalid rows reached scratch")
            }).is_err());
        }
        Ok(())
    }

    #[test]
    fn eager_stages_stay_in_the_admitted_rank_namespaces() {
        let manifest = serde_json::json!({"programs": [
            {"name": "glm_stage_rank_pack_m64"},
            {"name": "glm_stage_swiglu_i2048"},
            {"name": "glm2_stage_rank_pack_m64"},
            {"name": "glm2_stage_swiglu_i1024"},
            {"name": "dense_trellis_k6_input_k6144"},
            {"name": "kimi_stage_rank_pack_m64"}
        ]});
        for ranks in [1, 2] {
            let admitted = cuteafd_loader_placement::placement::ProgramSet::from_manifest(&manifest,
                if ranks == 2 { &["glm", "glm2", "glm_stage", "glm2_stage"] } else { &["glm", "glm_stage"] });
            let loaded = manifest["programs"].as_array().unwrap().iter()
                .filter_map(|p| p["name"].as_str()).filter(|name| stage_program(name, ranks)).collect::<Vec<_>>();
            assert_eq!(loaded.len(), ranks * 2);
            assert!(loaded.iter().all(|name| admitted.names.iter().any(|p| p == name)));
        }
        assert!(!stage_program("glm2_stage_swiglu_i1024", 1));
        assert!(stage_program("glm2_stage_swiglu_i1024", 2));
        // Optional `*_live` stage twins are deferred to bucket admission, never eagerly loaded.
        assert!(!stage_program("glm_stage_rank_pack_m64_live", 1));
        assert!(!stage_program("glm_stage_swiglu_i2048_live", 1));
        assert!(!stage_program("glm2_stage_rank_pack_m64_live", 2));
        assert!(!stage_program("glm2_stage_swiglu_i1024_live", 2));
    }

    #[test]
    fn moe_shared_down_skips_pre_egress_core_exchange_and_improves_fp32_parity() {
        let narrow = |x: f32| {
            let bits = x.to_bits();
            f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff0000)
        };
        let h128 = |mut x: Vec<f32>| {
            for width in [1, 2, 4, 8, 16, 32, 64] {
                for block in (0..128).step_by(width * 2) {
                    for offset in 0..width {
                        let (a, b) = (x[block + offset], x[block + offset + width]);
                        x[block + offset] = a + b;
                        x[block + offset + width] = a - b;
                    }
                }
            }
            x
        };
        let mut old_sq_err = 0.0f64;
        let mut new_sq_err = 0.0f64;
        for row in 0..8 {
            let c0 = (0..128).map(|n| (((n * 37 + row * 13) % 257) as f32 - 128.0) / 29.0).collect::<Vec<_>>();
            let c1 = (0..128).map(|n| (((n * 61 + row * 17) % 251) as f32 - 125.0) / 31.0).collect::<Vec<_>>();
            let scales = (0..128).map(|n| (n % 7 + 1) as f32 / 16.0).collect::<Vec<_>>();
            let r0 = (0..128).map(|n| (((n * 19 + row * 7) % 101) as f32 - 50.0) / 11.0).collect::<Vec<_>>();
            let r1 = (0..128).map(|n| (((n * 23 + row * 11) % 97) as f32 - 48.0) / 11.0).collect::<Vec<_>>();
            // Exact FP32 reference: r0 + r1 + H128(c0 + c1) * svh.
            let s_fp32 = h128(c0.iter().zip(&c1).map(|(a, b)| a + b).collect())
                .into_iter().zip(&scales).map(|(x, s)| x * s).collect::<Vec<_>>();
            // Old path narrowed c0/c1 to BF16 before H128, then exchanged and zeroed rank 1.
            let s_old = h128(c0.iter().map(|&v| narrow(v)).zip(c1.iter().map(|&v| narrow(v)))
                .map(|(a, b)| a + b).collect())
                .into_iter().zip(&scales).map(|(x, s)| narrow(x * s)).collect::<Vec<_>>();
            // New path runs H128/svh per rank in F32 before narrowing to BF16 once.
            let s0_new = h128(c0).into_iter().zip(&scales).map(|(x, s)| narrow(x * s)).collect::<Vec<_>>();
            let s1_new = h128(c1).into_iter().zip(&scales).map(|(x, s)| narrow(x * s)).collect::<Vec<_>>();
            for n in 0..128 {
                let ref_val = r0[n] + r1[n] + s_fp32[n];
                let old_val = narrow(narrow(r0[n] + s_old[n]) + narrow(r1[n]));
                let new_val = narrow(narrow(r0[n] + s0_new[n]) + narrow(r1[n] + s1_new[n]));
                old_sq_err += f64::from(old_val - ref_val).powi(2);
                new_sq_err += f64::from(new_val - ref_val).powi(2);
            }
        }
        assert!(new_sq_err <= old_sq_err, "per-rank F32 H128/svh egress must not worsen RMS error");
        let source = include_str!("engine/native_dense.rs");
        let split = source.split("fn core_split(").nth(1).unwrap()
            .split("fn core_received(").next().unwrap();
        assert!(split.contains("if !layer.dense && key == \"down\""),
            "MoE shared_experts.down must never trigger pre-FFN core exchange");
        assert!(!source.contains("fn meet_shared_core(") && !source.contains("fn core_zero_shared("),
            "redundant MoE shared-core meet and rank-1 zeroing must be removed");
        let reduce = source.split("fn reduce_projection(").nth(1).unwrap()
            .split("/// The caller").next().unwrap();
        assert!(reduce.contains("if rank == 0 { (local, peer) } else { (peer, local) }"));
        assert!(reduce.contains(".reduced(&programs.add"));
        let producer = source.split("fn core_linear(").nth(1).unwrap()
            .split("pub(super) fn core_producer").next().unwrap();
        assert!(producer.contains("if Self::core_split(layer, key)"));
        assert!(producer.contains("projection.local_partial("));
        assert!(producer.contains("dense_trellis::retain_partial(&programs.narrow, core, retained,"));
        assert!(!producer.contains("copy_d2d_async"));
    }

    #[test]
    fn retained_row_views_keep_native_f32_k6_bf16_and_sum_distinct() {
        let source = include_str!("engine.rs");
        let view = source.split("impl<'a> StepRows<'a>").nth(1).unwrap()
            .split("pub struct GlmPeer").next().unwrap();
        // A common two-byte pitch would silently truncate the F32 sum view.
        assert!(view.contains("let width = arenas[plane].buffer.bytes / self.rows;"));
        assert!(view.contains("Ok([view(0)?, view(1)?, view(2)?])"));
        assert!(source.contains(".ranks[rank].attention_partial_bytes)?"));
        assert!(source.contains(".ranks[rank].down_partial_bytes)?, allocate(4)?])"));
        let native = include_str!("engine/native_dense.rs");
        let receive = native.split("fn core_received(").nth(1).unwrap()
            .split("pub(super) fn publish_projection").next().unwrap();
        assert!(receive.contains("let bytes = rows * self.cfg.hidden * element_bytes;"));
        let publish = native.split("pub(super) fn publish_projection").nth(1).unwrap()
            .split("fn reduce_projection(").next().unwrap();
        assert!(publish.contains("self.exchange()?.push_partial_to_live(rank, at, core.buffer, w.delta.buffer, dst.ptr,"));
        assert!(publish.contains("self.exchange()?.push_partial_to(rank, at, core.buffer, w.delta.buffer, dst.ptr, rows * self.cfg.hidden)"));
        let reduction = native.split("fn reduce_projection(").nth(1).unwrap()
            .split("pub(super) fn projection_norm").next().unwrap();
        assert!(reduction.contains("self.exchange()?.reduce_partial_narrow_on("));
        assert!(reduction.contains("if rank == 0 { (local, peer) } else { (peer, local) }"));
    }

    #[test]
    fn full_padded_transform_is_cropped_only_when_packing_qkv_rows() -> Result<()> {
        for rows in [1, 8, 64, 4096] {
            let (src_pitch, dst_pitch, width, offset) = pack_layout(rows, 640, 576, 2624, 2048)?;
            assert_eq!((src_pitch, dst_pitch, width, offset), (1280, 5248, 1152, 4096));
            let full = (0..rows * 640).map(|i| (i ^ (i >> 8)) as u16).collect::<Vec<_>>();
            let mut packed = vec![0xDEADu16; rows * 2624];
            for r in 0..rows {
                packed[r * 2624 + 2048..][..576].copy_from_slice(&full[r * 640..][..576]);
            }
            for r in 0..rows {
                assert_eq!(&packed[r * 2624 + 2048..][..576], &full[r * 640..][..576]);
                assert!(packed[r * 2624..][..2048].iter().all(|&v| v == 0xDEAD));
            }
        }
        assert_eq!(pack_layout(1, 2048, 2048, 2624, 0)?, (4096, 5248, 4096, 0));
        for args in [(0, 640, 576, 2624, 2048), (1, 576, 640, 2624, 0),
            (1, 640, 576, 2624, 2049), (usize::MAX, 640, 576, 2624, 2048)] {
            assert!(pack_layout(args.0, args.1, args.2, args.3, args.4).is_err());
        }
        Ok(())
    }

    #[test]
    fn core_programs_live_requirements_cover_k6_fused_k8_output_egress_fp8_and_bf16() -> Result<()> {
        use cuteafd_ffi::dense_trellis::{DenseTrellisGeometry, fused_scratch_bytes};
        use cuteafd_ffi::draft_projection::{DraftProjections, ProjectionOutput};
        use cuteafd_ffi::native_attention::Fp8Projections;
        use serde_json::json;

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let (k, n) = (128usize, 256usize);
        let mk_input = |name: &str, live: bool| {
            let mut ptrs = vec!["input", "suh", "rotated", "input_block_scales"];
            if live { ptrs.push("live_rows_ptr"); }
            let mut geom = json!({"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096});
            if live { geom["live_rows"] = json!(true); }
            json!({"name": name, "capacity_rows": 4096,
                "pointers": ptrs.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}, {"type": "int32"}], "scratch_bytes_at_capacity": {},
                "geometry": geom})
        };
        let mk_core = |name: &str, side: usize, bits: usize, live: bool| {
            let mut ptrs = vec!["rotated_inputs", "payload", "input_block_scales", "partial", "output"];
            if live { ptrs.push("live_rows_ptr"); }
            let cap = if live { 64 } else { 4096 };
            let mut geom = json!({"abi_version": 1, "input_features": k, "output_features": n,
                "bits": bits, "codebook": "mcg", "sharded_side": side, "rotation_count": 1,
                "max_rows": cap, "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16",
                "ctas_per_sm": 4, "decode_route_thresholds": [8, 16, 32]});
            if live { geom["live_rows"] = json!(true); }
            json!({"name": name, "capacity_rows": cap,
                "pointers": ptrs.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {"partial": cap * n * 4},
                "geometry": geom})
        };
        let mk_output = |name: &str, live: bool| {
            let mut ptrs = vec!["input", "svh", "output"];
            if live { ptrs.push("live_rows_ptr"); }
            let mut geom = json!({"features": n, "output_dtype": "bf16", "max_rows": 4096});
            if live { geom["live_rows"] = json!(true); }
            json!({"name": name, "capacity_rows": 4096,
                "pointers": ptrs.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}, {"type": "int32"}], "scratch_bytes_at_capacity": {},
                "geometry": geom})
        };
        let mk_fused = |name: &str, side: usize, live: bool| {
            let mut ptrs: Vec<&str> = if side == 2 {
                vec!["x", "payload", "suh", "scratch", "output"]
            } else {
                vec!["x", "payload", "suh", "svh", "scratch", "output"]
            };
            if live { ptrs.push("live_rows_ptr"); }
            let cap = 64usize;
            let mut geom = json!({"abi_version": 1, "fused_transform": true,
                "input_features": k, "output_features": n, "bits": 8, "codebook": "mcg",
                "sharded_side": side, "max_rows": cap, "split_k_blocks": 8, "splits": 1,
                "input_dtype": "bf16", "output_dtype": if side == 2 { "raw_f32" } else { "bf16" },
                "ctas_per_sm": 4, "exact_row_cap": cap, "decode_route_thresholds": [8, 16, 32]});
            if live { geom["live_rows"] = json!(true); }
            json!({"name": name, "capacity_rows": cap,
                "pointers": ptrs.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {"scratch": fused_scratch_bytes(cap, k, n).unwrap()},
                "geometry": geom})
        };
        let mk_fp8 = |output: ProjectionOutput, live: bool| {
            let base = format!("native_attention_n{n}_k{k}_m64{}",
                if output == ProjectionOutput::F32 { "_f32" } else { "" });
            let name = if live { format!("{base}_live") } else { base };
            let mut ptrs = vec!["x", "weight", "scales", "out", "scratch"];
            if live { ptrs.push("live_rows_ptr"); }
            let mut geom = json!({"input_features": k, "output_features": n,
                "output_dtype": output.torch_dtype(), "max_rows": 64, "decode_rows": 64,
                "scale_block": 128, "storage": "row_major_e4m3",
                "reduction": "canonical_fp8_gemv64_w8a16"});
            if live { geom["live_rows"] = json!(true); }
            json!({"name": name, "capacity_rows": 64,
                "pointers": ptrs.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}], "scratch_bytes_at_capacity": {"scratch": 256},
                "geometry": geom})
        };
        let mk_bf16 = |output: ProjectionOutput, live: bool| {
            let base = output.program_name(k, n);
            let name = if live { format!("{base}_live") } else { base };
            let mut ptrs = vec!["x", "w", "out"];
            if live { ptrs.push("live_rows_ptr"); }
            let mut geom = json!({"width": k, "outputs": n, "output_dtype": output.torch_dtype(),
                "reduction": "ordered_k16", "tiles_by_rows": [[16, 1, 4, 16, 64, 6]]});
            if live { geom["live_rows"] = json!(true); }
            json!({"name": name, "capacity_rows": 4096,
                "pointers": ptrs.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}], "scratch_bytes_at_capacity": {},
                "geometry": geom})
        };

        let run = |with_k6_live: bool, with_k8_live: bool, with_output_live: bool,
                   with_fp8_live: bool, with_bf16_live: bool| -> Result<(crate::shared::decode_graph::LiveDecodeRequirements, Vec<usize>)> {
            let mut entries = vec![
                mk_input("dense_trellis_k6_in", false),
                mk_core("dense_trellis_k6_k6_local", 1, 6, false),
                mk_core("dense_trellis_k6_k6_split", 2, 6, false),
                mk_core("dense_trellis_k6_k8_split", 2, 8, false),
                mk_fused("dense_trellis_k6_k8_split_fused", 2, false),
                mk_output("dense_trellis_k6_out", false),
                mk_fp8(ProjectionOutput::Bf16, false),
                mk_fp8(ProjectionOutput::F32, false),
                mk_bf16(ProjectionOutput::Bf16, false),
                mk_bf16(ProjectionOutput::F32, false),
            ];
            if with_k6_live {
                entries.push(mk_input("dense_trellis_k6_in_live", true));
                entries.push(mk_core("dense_trellis_k6_k6_local_live", 1, 6, true));
                entries.push(mk_core("dense_trellis_k6_k6_split_live", 2, 6, true));
            }
            if with_k8_live {
                entries.push(mk_fused("dense_trellis_k6_k8_split_fused_live", 2, true));
            }
            if with_output_live {
                entries.push(mk_output("dense_trellis_k6_out_live", true));
            }
            if with_fp8_live {
                entries.push(mk_fp8(ProjectionOutput::Bf16, true));
                entries.push(mk_fp8(ProjectionOutput::F32, true));
            }
            if with_bf16_live {
                entries.push(mk_bf16(ProjectionOutput::Bf16, true));
                entries.push(mk_bf16(ProjectionOutput::F32, true));
            }
            let manifest = json!({
                "families": {"dense_trellis_k6": {"abi_version": 1, "row_policies": [
                    {"shape": "k6_local", "input_features": k, "output_features": n, "sharded_side": 1,
                     "codebook": "mcg", "native_input": "in", "native_program": "k6_local", "output_program": "out"},
                    {"shape": "k6_split", "input_features": k, "output_features": n, "sharded_side": 2,
                     "codebook": "mcg", "native_input": "in", "native_program": "k6_split", "output_program": "out"},
                    {"shape": "k8_split", "input_features": k, "output_features": n, "sharded_side": 2,
                     "bits": 8, "codebook": "mcg", "native_input": "in", "native_program": "k8_split",
                     "output_program": "out", "fused_program": "k8_split_fused"},
                ]}},
                "programs": entries,
            });
            fixture.register_programs(&library, &entries)?;
            let programs = library.programs()?.with_manifest_value(manifest)?;
            fixture.record_program_loads(&library)?;
            let mut projections = BTreeMap::new();
            for (side, bits) in [(1usize, 6usize), (2, 6), (2, 8)] {
                let _ = DenseTrellisGeometry { input: k, output: n, bits, side, rows: 64,
                    input_dtype: TrellisDType::Bf16, output_dtype: TrellisDType::Bf16 }.workspace()?;
                projections.insert((k, n, side, "mcg", bits),
                    Projection::load_geometry_bits_base_only(&programs, k, n, side, bits, "mcg", 64, TrellisDType::Bf16)?);
            }
            let mut native_bf16 = [
                DraftProjections::load_with_output_base_only(&programs, &[(k, n)], 64, ProjectionOutput::Bf16)?,
                DraftProjections::load_with_output_base_only(&programs, &[(k, n)], 64, ProjectionOutput::F32)?,
            ];
            let mut native_fp8 = [
                Fp8Projections::load_base_only(&programs, &[(k, n)], 64, ProjectionOutput::Bf16)?,
                Fp8Projections::load_base_only(&programs, &[(k, n)], 64, ProjectionOutput::F32)?,
            ];
            let loaded_at_startup = fixture.loaded_programs(&library, &entries)?;
            assert!(loaded_at_startup.iter().all(|name| !name.ends_with("_live")),
                "base-only startup loaded live twins: {loaded_at_startup:?}");
            let req = bind_core_live_decode(&mut projections, &mut native_fp8, &mut native_bf16, &programs, 0, 64);
            let thresholds = core_projections_thresholds(&projections, &native_bf16, 64)?
                .into_iter().map(|t| t.skinny_rows).collect();
            Ok((req, thresholds))
        };

        // All live twins present -> ready (zero ineligible, zero missing) and thresholds stay in ladder.
        let (all_ok, thresholds) = run(true, true, true, true, true)?;
        assert!(all_ok.ineligible.is_empty() && all_ok.missing.is_empty(), "{all_ok:?}");
        assert!(thresholds.contains(&8) && thresholds.contains(&16) && thresholds.contains(&32), "{thresholds:?}");

        // Missing output twin alone must surface even when fused K8 live is present (side == 2 egress).
        let (no_out, _) = run(true, true, false, true, true)?;
        assert!(no_out.ineligible.is_empty());
        assert_eq!(no_out.missing, vec!["dense_trellis_k6_out_live (rank 0)".to_string()]);

        // Missing K6 live twins surface non-fused input + core twins (never ineligible).
        let (no_k6, _) = run(false, true, true, true, true)?;
        assert!(no_k6.ineligible.is_empty());
        assert_eq!(no_k6.missing, vec![
            "dense_trellis_k6_in_live (rank 0)".to_string(),
            "dense_trellis_k6_k6_local_live (rank 0)".to_string(),
            "dense_trellis_k6_k6_split_live (rank 0)".to_string(),
        ]);

        // Missing fused K8 live twin surfaces fused live program (never non-fused K8).
        let (no_k8, _) = run(true, false, true, true, true)?;
        assert!(no_k8.ineligible.is_empty());
        assert_eq!(no_k8.missing, vec!["dense_trellis_k6_k8_split_fused_live (rank 0)".to_string()]);

        // Missing native FP8 / BF16 live twins surface exact missing twin names.
        let (no_fp8, _) = run(true, true, true, false, true)?;
        assert!(no_fp8.ineligible.is_empty());
        assert_eq!(no_fp8.missing, vec![
            format!("native_attention_n{n}_k{k}_m64_f32_live (rank 0)"),
            format!("native_attention_n{n}_k{k}_m64_live (rank 0)"),
        ]);
        let (no_bf16, _) = run(true, true, true, true, false)?;
        assert!(no_bf16.ineligible.is_empty());
        assert_eq!(no_bf16.missing, vec![
            format!("draft_bf16_k{k}_n{n}_f32_live (rank 0)"),
            format!("draft_bf16_k{k}_n{n}_live (rank 0)"),
        ]);
        Ok(())
    }

    #[test]
    fn bare_missing_live_twins_preserve_distinct_rank_labels_across_two_ranks() -> Result<()> {
        use crate::shared::decode_graph::{
            check_bucket_thresholds, resolve_decode_graph_buckets, zero_waste_row_buckets,
            DecodeGraphBuckets, LiveDecodeRequirements,
        };
        use cuteafd_ffi::draft_projection::{DraftProjections, ProjectionOutput};
        use cuteafd_ffi::native_attention::Fp8Projections;
        use serde_json::json;

        assert_eq!(
            format_rank_live_issue("dense_trellis_k6_out_live".to_string(), 0),
            "dense_trellis_k6_out_live (rank 0)"
        );
        assert_eq!(
            format_rank_live_issue("dense_trellis_k6_out_live".to_string(), 1),
            "dense_trellis_k6_out_live (rank 1)"
        );
        assert_eq!(
            format_rank_live_issue("dense_trellis_k6_out_live (ABI mismatch)".to_string(), 1),
            "dense_trellis_k6_out_live (rank 1: ABI mismatch)"
        );

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let (k, n) = (128usize, 256usize);
        let entries = vec![
            json!({"name": "dense_trellis_k6_in", "capacity_rows": 4096,
                "pointers": [{"name": "input"}, {"name": "suh"}, {"name": "rotated"}, {"name": "input_block_scales"}],
                "scalars": [{"type": "int32"}, {"type": "int32"}], "scratch_bytes_at_capacity": {},
                "geometry": {"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096}}),
            json!({"name": "dense_trellis_k6_in_live", "capacity_rows": 4096,
                "pointers": [{"name": "input"}, {"name": "suh"}, {"name": "rotated"}, {"name": "input_block_scales"}, {"name": "live_rows_ptr"}],
                "scalars": [{"type": "int32"}, {"type": "int32"}], "scratch_bytes_at_capacity": {},
                "geometry": {"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096, "live_rows": true}}),
            json!({"name": "dense_trellis_k6_k6_split", "capacity_rows": 4096,
                "pointers": [{"name": "rotated_inputs"}, {"name": "payload"}, {"name": "input_block_scales"}, {"name": "partial"}, {"name": "output"}],
                "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {"partial": 4096 * n * 4},
                "geometry": {"abi_version": 1, "input_features": k, "output_features": n,
                    "bits": 6, "codebook": "mcg", "sharded_side": 2, "rotation_count": 1,
                    "max_rows": 4096, "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16",
                    "ctas_per_sm": 4, "decode_route_thresholds": [8, 16, 32]}}),
            json!({"name": "dense_trellis_k6_k6_split_live", "capacity_rows": 64,
                "pointers": [{"name": "rotated_inputs"}, {"name": "payload"}, {"name": "input_block_scales"}, {"name": "partial"}, {"name": "output"}, {"name": "live_rows_ptr"}],
                "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {"partial": 64 * n * 4},
                "geometry": {"abi_version": 1, "input_features": k, "output_features": n,
                    "bits": 6, "codebook": "mcg", "sharded_side": 2, "rotation_count": 1,
                    "max_rows": 64, "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16",
                    "ctas_per_sm": 4, "decode_route_thresholds": [8, 16, 32], "live_rows": true}}),
            json!({"name": "dense_trellis_k6_out", "capacity_rows": 4096,
                "pointers": [{"name": "input"}, {"name": "svh"}, {"name": "output"}],
                "scalars": [{"type": "int32"}, {"type": "int32"}], "scratch_bytes_at_capacity": {},
                "geometry": {"features": n, "output_dtype": "bf16", "max_rows": 4096}}),
        ];
        let manifest = json!({
            "families": {"dense_trellis_k6": {"abi_version": 1, "row_policies": [
                {"shape": "k6_split", "input_features": k, "output_features": n, "sharded_side": 2,
                 "codebook": "mcg", "native_input": "in", "native_program": "k6_split", "output_program": "out"},
            ]}},
            "programs": entries,
        });
        fixture.register_programs(&library, &entries)?;
        let programs = library.programs()?.with_manifest_value(manifest)?;
        let mut merged = std::collections::BTreeSet::new();
        for rank in 0..2 {
            let mut projections = BTreeMap::from([(
                (k, n, 2, "mcg", 6),
                Projection::load_geometry_bits_base_only(&programs, k, n, 2, 6, "mcg", 64, TrellisDType::Bf16)?,
            )]);
            let mut native_fp8 = [
                Fp8Projections::load_base_only(&programs, &[], 64, ProjectionOutput::Bf16)?,
            ];
            let mut native_bf16 = [
                DraftProjections::load_with_output_base_only(&programs, &[], 64, ProjectionOutput::Bf16)?,
            ];
            let req = bind_core_live_decode(&mut projections, &mut native_fp8, &mut native_bf16, &programs, rank, 64);
            assert_eq!(req.missing, vec![format!("dense_trellis_k6_out_live (rank {rank})")]);
            merged.extend(req.missing);
        }
        assert_eq!(
            merged.iter().cloned().collect::<Vec<_>>(),
            vec![
                "dense_trellis_k6_out_live (rank 0)".to_string(),
                "dense_trellis_k6_out_live (rank 1)".to_string(),
            ]
        );
        let buckets = zero_waste_row_buckets(super::super::engine::DECODE_ROWS);
        let err = resolve_decode_graph_buckets(
            "glm5",
            DecodeGraphBuckets::On,
            true,
            buckets,
            || LiveDecodeRequirements::checked(Vec::new(), merged.iter().cloned().collect()),
            |b| check_bucket_thresholds(b, &glm_projection_thresholds()),
        ).unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("dense_trellis_k6_out_live (rank 0)")
                && msg.contains("dense_trellis_k6_out_live (rank 1)"),
            "On diagnostic must keep both ranks distinct: {msg}"
        );
        Ok(())
    }

    #[test]
    fn deferred_core_typed_live_twins_never_abort_startup_and_fall_back_on_abi_or_load_error() -> Result<()> {
        use crate::shared::decode_graph::{
            check_bucket_thresholds, resolve_decode_graph_buckets, zero_waste_row_buckets, DecodeGraphBuckets,
        };
        use cuteafd_ffi::dense_trellis::fused_scratch_bytes;
        use cuteafd_ffi::draft_projection::{DraftProjections, ProjectionOutput};
        use cuteafd_ffi::native_attention::Fp8Projections;
        use serde_json::json;

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let buckets = zero_waste_row_buckets(super::super::engine::DECODE_ROWS);
        let aligned = |b: &[usize]| check_bucket_thresholds(b, &glm_projection_thresholds());
        let (k, n) = (128usize, 256usize);

        let mk_input = |name: &str, live: bool| {
            let mut ptrs = vec!["input", "suh", "rotated", "input_block_scales"];
            if live { ptrs.push("live_rows_ptr"); }
            let mut geom = json!({"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096});
            if live { geom["live_rows"] = json!(true); }
            json!({"name": name, "capacity_rows": 4096,
                "pointers": ptrs.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}, {"type": "int32"}], "scratch_bytes_at_capacity": {},
                "geometry": geom})
        };
        let mk_core = |name: &str, side: usize, bits: usize, live: bool| {
            let mut ptrs = vec!["rotated_inputs", "payload", "input_block_scales", "partial", "output"];
            if live { ptrs.push("live_rows_ptr"); }
            let cap = if live { 64 } else { 4096 };
            let mut geom = json!({"abi_version": 1, "input_features": k, "output_features": n,
                "bits": bits, "codebook": "mcg", "sharded_side": side, "rotation_count": 1,
                "max_rows": cap, "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16",
                "ctas_per_sm": 4, "decode_route_thresholds": [8, 16, 32]});
            if live { geom["live_rows"] = json!(true); }
            json!({"name": name, "capacity_rows": cap,
                "pointers": ptrs.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {"partial": cap * n * 4},
                "geometry": geom})
        };
        let mk_output = |name: &str, live: bool| {
            let mut ptrs = vec!["input", "svh", "output"];
            if live { ptrs.push("live_rows_ptr"); }
            let mut geom = json!({"features": n, "output_dtype": "bf16", "max_rows": 4096});
            if live { geom["live_rows"] = json!(true); }
            json!({"name": name, "capacity_rows": 4096,
                "pointers": ptrs.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}, {"type": "int32"}], "scratch_bytes_at_capacity": {},
                "geometry": geom})
        };
        let mk_fused = |name: &str, live: bool| {
            let mut ptrs = vec!["x", "payload", "suh", "scratch", "output"];
            if live { ptrs.push("live_rows_ptr"); }
            let mut geom = json!({"abi_version": 1, "fused_transform": true,
                "input_features": k, "output_features": n, "bits": 8, "codebook": "mcg",
                "sharded_side": 2, "max_rows": 64, "split_k_blocks": 8, "splits": 1,
                "input_dtype": "bf16", "output_dtype": "raw_f32",
                "ctas_per_sm": 4, "exact_row_cap": 64, "decode_route_thresholds": [8, 16, 32]});
            if live { geom["live_rows"] = json!(true); }
            json!({"name": name, "capacity_rows": 64,
                "pointers": ptrs.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {"scratch": fused_scratch_bytes(64, k, n).unwrap()},
                "geometry": geom})
        };
        let mk_fp8 = |output: ProjectionOutput, live: bool| {
            let base = format!("native_attention_n{n}_k{k}_m64{}",
                if output == ProjectionOutput::F32 { "_f32" } else { "" });
            let name = if live { format!("{base}_live") } else { base };
            let mut ptrs = vec!["x", "weight", "scales", "out", "scratch"];
            if live { ptrs.push("live_rows_ptr"); }
            let mut geom = json!({"input_features": k, "output_features": n,
                "output_dtype": output.torch_dtype(), "max_rows": 64, "decode_rows": 64,
                "scale_block": 128, "storage": "row_major_e4m3",
                "reduction": "canonical_fp8_gemv64_w8a16"});
            if live { geom["live_rows"] = json!(true); }
            json!({"name": name, "capacity_rows": 64,
                "pointers": ptrs.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}], "scratch_bytes_at_capacity": {"scratch": 256},
                "geometry": geom})
        };
        let mk_bf16 = |output: ProjectionOutput, live: bool| {
            let base = output.program_name(k, n);
            let name = if live { format!("{base}_live") } else { base };
            let mut ptrs = vec!["x", "w", "out"];
            if live { ptrs.push("live_rows_ptr"); }
            let mut geom = json!({"width": k, "outputs": n, "output_dtype": output.torch_dtype(),
                "reduction": "ordered_k16", "tiles_by_rows": [[16, 1, 4, 16, 64, 6]]});
            if live { geom["live_rows"] = json!(true); }
            json!({"name": name, "capacity_rows": 4096,
                "pointers": ptrs.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}], "scratch_bytes_at_capacity": {},
                "geometry": geom})
        };

        let full_entries = || vec![
            mk_input("dense_trellis_k6_in", false),
            mk_core("dense_trellis_k6_k6_local", 1, 6, false),
            mk_core("dense_trellis_k6_k8_split", 2, 8, false),
            mk_fused("dense_trellis_k6_k8_split_fused", false),
            mk_output("dense_trellis_k6_out", false),
            mk_fp8(ProjectionOutput::Bf16, false),
            mk_bf16(ProjectionOutput::Bf16, false),
            mk_input("dense_trellis_k6_in_live", true),
            mk_core("dense_trellis_k6_k6_local_live", 1, 6, true),
            mk_fused("dense_trellis_k6_k8_split_fused_live", true),
            mk_output("dense_trellis_k6_out_live", true),
            mk_fp8(ProjectionOutput::Bf16, true),
            mk_bf16(ProjectionOutput::Bf16, true),
        ];
        let manifest_for = |entries: &[serde_json::Value]| json!({
            "families": {"dense_trellis_k6": {"abi_version": 1, "row_policies": [
                {"shape": "k6_local", "input_features": k, "output_features": n, "sharded_side": 1,
                 "codebook": "mcg", "native_input": "in", "native_program": "k6_local", "output_program": "out"},
                {"shape": "k8_split", "input_features": k, "output_features": n, "sharded_side": 2,
                 "bits": 8, "codebook": "mcg", "native_input": "in", "native_program": "k8_split",
                 "output_program": "out", "fused_program": "k8_split_fused"},
            ]}},
            "programs": entries,
        });

        let check_failure_case = |entries: Vec<serde_json::Value>, fail_load: Option<&str>, rank: usize,
                                  expected_name: &str, expected_detail: &str| -> Result<()> {
            fixture.register_programs(&library, &entries)?;
            if let Some(target) = fail_load {
                fixture.fail_program_load(&library, &entries, target, None, 209)?;
            }
            let programs = library.programs()?.with_manifest_value(manifest_for(&entries))?;
            // 1. Base-only startup always succeeds and never touches any `*_live` twin.
            fixture.record_program_loads(&library)?;
            let mut projections = BTreeMap::new();
            projections.insert((k, n, 1, "mcg", 6),
                Projection::load_geometry_bits_base_only(&programs, k, n, 1, 6, "mcg", 64, TrellisDType::Bf16)?);
            projections.insert((k, n, 2, "mcg", 8),
                Projection::load_geometry_bits_base_only(&programs, k, n, 2, 8, "mcg", 64, TrellisDType::Bf16)?);
            let mut native_bf16 = [
                DraftProjections::load_with_output_base_only(&programs, &[(k, n)], 64, ProjectionOutput::Bf16)?,
            ];
            let mut native_fp8 = [
                Fp8Projections::load_base_only(&programs, &[(k, n)], 64, ProjectionOutput::Bf16)?,
            ];
            let loaded = fixture.loaded_programs(&library, &entries)?;
            assert!(loaded.iter().all(|name| !name.ends_with("_live")), "startup loaded live twin: {loaded:?}");

            // 2. `Off` succeeds without touching any `*_live` twin.
            fixture.record_program_loads(&library)?;
            let off_active = resolve_decode_graph_buckets(
                "glm5", DecodeGraphBuckets::Off, true, buckets,
                || panic!("Off must never probe or bind typed *_live twins"),
                aligned,
            )?;
            assert!(!off_active);
            assert!(fixture.loaded_programs(&library, &entries)?.is_empty());

            // 3. `Auto` falls back cleanly and `On` fails closed with per-rank diagnostic.
            let auto_active = resolve_decode_graph_buckets(
                "glm5", DecodeGraphBuckets::Auto, true, buckets,
                || bind_core_live_decode(&mut projections, &mut native_fp8, &mut native_bf16, &programs, rank, 64),
                aligned,
            )?;
            assert!(!auto_active, "{expected_name}: Auto must fall back");
            let err = resolve_decode_graph_buckets(
                "glm5", DecodeGraphBuckets::On, true, buckets,
                || bind_core_live_decode(&mut projections, &mut native_fp8, &mut native_bf16, &programs, rank, 64),
                aligned,
            ).unwrap_err();
            let msg = format!("{err:#}");
            assert!(
                msg.contains(expected_name) && msg.contains(&format!("rank {rank}:")) && msg.contains(expected_detail),
                "unexpected On diagnostic for {expected_name}: {msg}"
            );
            Ok(())
        };

        // Malformed FP8 live twin ABI
        {
            let mut entries = full_entries();
            let name = format!("native_attention_n{n}_k{k}_m64_live");
            entries.iter_mut().find(|e| e["name"] == name).unwrap()["geometry"]["reduction"] = json!("w8a8");
            check_failure_case(entries, None, 0, &name, "ABI mismatch")?;
        }
        // Malformed BF16 live twin ABI
        {
            let mut entries = full_entries();
            let name = format!("draft_bf16_k{k}_n{n}_live");
            entries.iter_mut().find(|e| e["name"] == name).unwrap()["geometry"]["tiles_by_rows"] = json!([[32, 1, 4, 16, 64, 6]]);
            check_failure_case(entries, None, 1, &name, "ABI mismatch")?;
        }
        // Malformed Trellis fused K8 live twin ABI
        {
            let mut entries = full_entries();
            let name = "dense_trellis_k6_k8_split_fused_live";
            entries.iter_mut().find(|e| e["name"] == name).unwrap()["pointers"].as_array_mut().unwrap().pop();
            check_failure_case(entries, None, 1, name, "ABI mismatch")?;
        }
        // Malformed Trellis unfused K6 core live twin ABI (capacity > TRELLIS_LIVE_MAX_ROWS)
        {
            let mut entries = full_entries();
            let name = "dense_trellis_k6_k6_local_live";
            let entry = entries.iter_mut().find(|e| e["name"] == name).unwrap();
            entry["capacity_rows"] = json!(128);
            entry["geometry"]["max_rows"] = json!(128);
            check_failure_case(entries, None, 0, name, "ABI mismatch")?;
        }
        // CUDA module-load failure (status 209) on FP8, BF16, and Trellis output live twins
        for target in [
            format!("native_attention_n{n}_k{k}_m64_live"),
            format!("draft_bf16_k{k}_n{n}_live"),
            "dense_trellis_k6_out_live".to_string(),
        ] {
            check_failure_case(full_entries(), Some(&target), 1, &target, "CUDA status 209")?;
        }

        // Structural guard: CorePrograms::new uses base-only typed projection loaders.
        let core_rt = include_str!("core_runtime.rs");
        let new_body = core_rt.split("pub fn new(").nth(1).unwrap()
            .split("pub fn packed_programs(").next().unwrap();
        assert!(new_body.contains("Projection::load_geometry_bits_base_only("));
        assert!(new_body.contains("DraftProjections::load_with_output_base_only("));
        assert!(new_body.contains("Fp8Projections::load_base_only("));
        assert!(!new_body.contains("Projection::load_geometry_bits("));
        assert!(!new_body.contains("DraftProjections::load_with_output("));
        assert!(!new_body.contains("Fp8Projections::load("));
        Ok(())
    }

    #[test]
    fn glm5_live_paths_use_shared_309_apis_without_placeholder_blockers() {
        let native_dense = include_str!("engine/native_dense.rs");
        let tp2 = include_str!("engine/tp2.rs");
        let core_rt = include_str!("core_runtime.rs");
        let engine = include_str!("engine.rs");
        assert!(tp2.contains("pair.combine.sum_live("));
        assert!(native_dense.contains("self.exchange()?.push_partial_to_live("));
        assert!(native_dense.contains("self.exchange()?.reduce_partial_narrow_on_live("));
        assert!(native_dense.contains("self.core_programs(rank)?.native_live("));
        assert!(native_dense.contains("dense_trellis::retain_partial_live("));
        assert!(native_dense.contains("projection.local_partial_live("));
        assert!(core_rt.contains("self.native_fp8[0][f32].launch_live("));
        assert!(core_rt.contains("self.native_bf16[f32].launch_live("));
        assert!(!engine.contains("rtx_combine:"));
        for (name, src) in [
            ("native_dense.rs", native_dense),
            ("tp2.rs", tp2),
            ("core_runtime.rs", core_rt),
            ("engine.rs", engine),
        ] {
            let body = src.split("#[cfg(test)]").next().unwrap_or(src);
            assert!(!body.contains("awaits #309"), "{name} still has a #309 placeholder blocker");
        }
    }

    #[test]
    fn glm_projection_thresholds_cover_manifest_and_catch_unaligned_manifest_edges() -> Result<()> {
        let buckets = crate::shared::decode_graph::zero_waste_row_buckets(super::super::engine::DECODE_ROWS);
        let baseline = glm_projection_thresholds();
        // Every baseline threshold must align with the canonical bucket ladder.
        crate::shared::decode_graph::check_bucket_thresholds(buckets, &baseline)?;
        // Every canonical trellis edge (8, 16, 32, 48) and draft BF16 / FP8 edge is present.
        for (name, rows) in [
            ("trellis.m8", 8), ("trellis.m16", 16), ("trellis.m32", 32), ("trellis.m48", 48),
            ("bf16.decode_gemv", 8), ("fp8.decode_gemv", 16),
        ] {
            assert!(baseline.iter().any(|t| t.name == name && t.skinny_rows == rows),
                "missing baseline threshold ({name}, {rows})");
        }
        // Runtime startup merges manifest-derived `core_projections_thresholds` on top of the
        // baseline: a manifest declaring a non-bucket edge (e.g. 24) must fail closed.
        let mut drifted = baseline;
        drifted.push(crate::shared::decode_graph::ProjectionThreshold { name: "dense_trellis", skinny_rows: 24 });
        assert!(crate::shared::decode_graph::check_bucket_thresholds(buckets, &drifted).is_err());
        Ok(())
    }

    #[test]
    fn wide_128_non_fused_k6_and_fitq_core_admits_on_and_fails_closed_on_narrow_or_malformed_twins() -> Result<()> {
        use crate::shared::decode_graph::{
            check_bucket_thresholds, resolve_decode_graph_buckets, zero_waste_row_buckets, DecodeGraphBuckets,
        };
        use cuteafd_ffi::draft_projection::{DraftProjections, ProjectionOutput};
        use cuteafd_ffi::native_attention::Fp8Projections;
        use serde_json::json;

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let wide_rows = super::super::engine::WIDE_DECODE_ROWS;
        let buckets = zero_waste_row_buckets(wide_rows);
        assert_eq!(buckets, &[1, 4, 8, 16, 32, 48, 64, 96, 128]);
        let (k, n) = (256usize, 256usize);
        let splits = k.div_ceil(1024);

        let mk_input = |live: bool, fitq: bool| {
            let mut ptrs = vec!["input", "suh", "rotated", "input_block_scales"];
            if live { ptrs.push("live_rows_ptr"); }
            let mut geom = json!({"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096});
            if fitq { geom["k_order"] = json!("fitq2"); }
            if live { geom["live_rows"] = json!(true); }
            json!({"name": if live { "dense_trellis_k6_in_live" } else { "dense_trellis_k6_in" },
                "capacity_rows": 4096,
                "pointers": ptrs.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}, {"type": "int32"}], "scratch_bytes_at_capacity": {},
                "geometry": geom})
        };
        let mk_core = |stem: &str, side: usize, bits: usize, codebook: &str, live: bool, cap: usize| {
            let mut ptrs = vec!["rotated_inputs", "payload", "input_block_scales", "partial", "output"];
            if live { ptrs.push("live_rows_ptr"); }
            let mut geom = json!({"abi_version": 1, "input_features": k, "output_features": n,
                "bits": bits, "codebook": codebook, "sharded_side": side, "rotation_count": 1,
                "max_rows": cap, "split_k_blocks": 8, "splits": splits, "input_dtype": "bf16",
                "ctas_per_sm": 4, "decode_route_thresholds": [8, 16, 32, 48]});
            if codebook.starts_with("fitq_") { geom["fitq_abi"] = json!(1); }
            if live { geom["live_rows"] = json!(true); }
            json!({"name": format!("dense_trellis_k6_{stem}{}", if live { "_live" } else { "" }),
                "capacity_rows": cap,
                "pointers": ptrs.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {"partial": cap * splits * n * 4},
                "geometry": geom})
        };
        let mk_output = |live: bool| {
            let mut ptrs = vec!["input", "svh", "output"];
            if live { ptrs.push("live_rows_ptr"); }
            let mut geom = json!({"features": n, "output_dtype": "bf16", "max_rows": 4096});
            if live { geom["live_rows"] = json!(true); }
            json!({"name": if live { "dense_trellis_k6_out_live" } else { "dense_trellis_k6_out" },
                "capacity_rows": 4096,
                "pointers": ptrs.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}, {"type": "int32"}], "scratch_bytes_at_capacity": {},
                "geometry": geom})
        };

        for (codebook, bits, side) in [("mcg", 6usize, 1usize), ("mul1", 6, 2), ("fitq_q4k6", 6, 1), ("fitq_q4k6", 6, 2)] {
            let fitq = codebook.starts_with("fitq_");
            let stem = format!("wide_{codebook}_s{side}");
            let policy = json!({
                "shape": stem, "input_features": k, "output_features": n, "sharded_side": side,
                "bits": bits, "codebook": codebook, "native_input": "in", "native_program": stem,
                "output_program": "out",
            });
            let full_entries = vec![
                mk_input(false, fitq), mk_core(&stem, side, bits, codebook, false, 4096), mk_output(false),
                mk_input(true, fitq), mk_core(&stem, side, bits, codebook, true, 64), mk_output(true),
            ];
            fixture.register_programs(&library, &full_entries)?;
            let programs = library.programs()?.with_manifest_value(json!({
                "families": {"dense_trellis_k6": {"abi_version": 1, "row_policies": [policy.clone()]}},
                "programs": full_entries,
            }))?;

            let mut projections = BTreeMap::from([(
                (k, n, side, codebook, bits),
                Projection::load_geometry_bits_base_only(&programs, k, n, side, bits, codebook, wide_rows, TrellisDType::Bf16)?,
            )]);
            // Exact planner/runtime scratch parity at wide 128 rows (zero unexplained bytes).
            let loaded_layout = ProjectionLayout::new(&projections.values().next().unwrap().program, wide_rows)?;
            let planned_layout = cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout::for_exact_core(
                k, n, wide_rows, false, codebook, bits,
            )?;
            assert_eq!(loaded_layout.extents, planned_layout.extents);
            assert_eq!(loaded_layout.bytes()?, planned_layout.bytes()?);

            let mut native_fp8 = [Fp8Projections::load_base_only(&programs, &[], wide_rows, ProjectionOutput::Bf16)?];
            let mut native_bf16 = [DraftProjections::load_with_output_base_only(&programs, &[], wide_rows, ProjectionOutput::Bf16)?];
            let thresholds = core_projections_thresholds(&projections, &native_bf16, wide_rows)?;
            assert!(
                thresholds.iter().any(|t| t.name == "dense_trellis" && t.skinny_rows == 64),
                "{codebook} s{side}: wide 128 thresholds must emit 64, got {thresholds:?}"
            );
            // Wide ladder without 64 fails closed; canonical WIDE_ZERO_WASTE_ROW_BUCKETS passes.
            assert!(check_bucket_thresholds(&[1, 4, 8, 16, 32, 48, 96, 128], &thresholds).is_err());

            let active = resolve_decode_graph_buckets(
                "glm5",
                DecodeGraphBuckets::On,
                true,
                buckets,
                || bind_core_live_decode(&mut projections, &mut native_fp8, &mut native_bf16, &programs, 0, wide_rows),
                |b| {
                    let mut all = glm_projection_thresholds();
                    all.extend(thresholds.clone());
                    check_bucket_thresholds(b, &all)
                },
            )?;
            assert!(active, "{codebook} s{side}: DECODE_ROWS=128 + DECODE_GRAPH_BUCKETS=on must admit cleanly");

            // Fail closed on narrow 32-row twin, malformed 128-row twin, and missing core_live / out_live.
            for (label, bad_entries, needle) in [
                ("narrow_32", vec![
                    mk_input(false, fitq), mk_core(&stem, side, bits, codebook, false, 4096), mk_output(false),
                    mk_input(true, fitq), mk_core(&stem, side, bits, codebook, true, 32), mk_output(true),
                ], "32 below required bucket 128"),
                ("malformed_128", vec![
                    mk_input(false, fitq), mk_core(&stem, side, bits, codebook, false, 4096), mk_output(false),
                    mk_input(true, fitq), mk_core(&stem, side, bits, codebook, true, 128), mk_output(true),
                ], "ABI mismatch"),
                ("missing_core_live", vec![
                    mk_input(false, fitq), mk_core(&stem, side, bits, codebook, false, 4096), mk_output(false),
                    mk_input(true, fitq), mk_output(true),
                ], &format!("dense_trellis_k6_{stem}_live")),
                ("missing_out_live", vec![
                    mk_input(false, fitq), mk_core(&stem, side, bits, codebook, false, 4096), mk_output(false),
                    mk_input(true, fitq), mk_core(&stem, side, bits, codebook, true, 64),
                ], "dense_trellis_k6_out_live"),
            ] {
                fixture.register_programs(&library, &bad_entries)?;
                let bad_progs = library.programs()?.with_manifest_value(json!({
                    "families": {"dense_trellis_k6": {"abi_version": 1, "row_policies": [policy.clone()]}},
                    "programs": bad_entries,
                }))?;
                let mut bad_proj = BTreeMap::from([(
                    (k, n, side, codebook, bits),
                    Projection::load_geometry_bits_base_only(&bad_progs, k, n, side, bits, codebook, wide_rows, TrellisDType::Bf16)?,
                )]);
                let mut bad_fp8 = [Fp8Projections::load_base_only(&bad_progs, &[], wide_rows, ProjectionOutput::Bf16)?];
                let mut bad_bf16 = [DraftProjections::load_with_output_base_only(&bad_progs, &[], wide_rows, ProjectionOutput::Bf16)?];
                let err = resolve_decode_graph_buckets(
                    "glm5",
                    DecodeGraphBuckets::On,
                    true,
                    buckets,
                    || bind_core_live_decode(&mut bad_proj, &mut bad_fp8, &mut bad_bf16, &bad_progs, 0, wide_rows),
                    |b| {
                        let mut all = glm_projection_thresholds();
                        all.extend(thresholds.clone());
                        check_bucket_thresholds(b, &all)
                    },
                ).unwrap_err();
                let msg = format!("{err:#}");
                assert!(msg.contains(needle), "{codebook} s{side} {label}: expected {needle:?} in {msg}");
            }
        }
        Ok(())
    }
}

pub fn book(weights: &CoreWeights<'_>) -> &'static str {
    weights.codebook.marker()
}
