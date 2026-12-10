//! Exact native allocation shapes shared by offline admission and device owners.
use super::{
    coordinator::{CoordinatorContract, RankWeightLayout},
    ownership::ExecutionOwnership,
    Config,
};
use crate::plan::checkpoint::Checkpoint;
use cuteafd_core::GqaPlaneServingLayout;
use anyhow::{ensure, Context, Result};
const H: usize = 4096;
const Q: usize = 64 * 192;
const KV: usize = 4 * 192;
const TILE: usize = 64;
const CAPACITY: usize = 131072;
const SELECT: usize = 4 * 4104;

/// Native output ABI scratch, a dedicated plane in each attention workspace.
pub const OUTPUT_SCRATCH_BYTES: usize = 256;
/// Canonical m64 F32 head programs have one exact serialized scratch owner.
pub const FP8_HEAD_SCRATCH_BYTES: usize = 256;
pub const SWA_OUTPUT_SCRATCH: usize = 16;
pub const CSA_OUTPUT_SCRATCH: usize = 32;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankAdmission {
    pub resident_weights: crate::placement::ResidentWeights,
    /// Independently retired backings and their logical weight-budget payloads.
    pub weight_arenas: Vec<(crate::serving_capacity::WeightArenaLayout, crate::placement::ResidentWeights, cuteafd_core::memory_layout::MemoryKind)>,
    /// Private scratch only; immutable weight storage is charged by `weight_arenas`.
    pub immutable: u64,
    /// One request per independently retained private projection scratch.
    pub private_requests: Vec<u64>,
    pub drafter_requests: Vec<u64>,
    /// Only BF16 vocabulary heads retain a cuBLAS/cuBLASLt handle pair.
    pub vocabulary_heads: Vec<String>,
    /// The layer scratch is separate from the reusable compute arena.
    pub projection_bytes: u64,
    pub workspace: u64,
}

/// Native projection storage remains allocated while the reusable arena runs
/// the head or predictors. Only the arena's phase-local bytes may overlap.
pub fn with_arena_phase(workspace: u64, projection_bytes: u64, phase_bytes: u64) -> Result<u64> {
    let arena = workspace.checked_sub(projection_bytes)
        .context("Step-5 projection scratch exceeds workspace")?;
    projection_bytes.checked_add(arena.max(phase_bytes))
        .context("Step-5 phase workspace overflow")
}

pub fn program_prefixes(split: bool) -> &'static [&'static str] {
    if split { &["step5", "step52"] } else { &["step5"] }
}

/// Concrete mixed-attention requirements survive export resolution and placement.
#[derive(Debug, Clone)]
pub struct NativeRequirement {
    pub layout: crate::formats::native_attention::NativeLayout,
    pub output: cuteafd_ffi::draft_projection::ProjectionOutput,
}

#[derive(Debug, Clone)]
pub struct NativeSelection {
    pub requirements: Vec<NativeRequirement>,
    pub rows: usize,
    pub resolved: crate::placement::planner::native_attention::NativePrograms,
}

/// Private m128 phase selection. Weight requirements are shared with the
/// prefill selection; only executable identity changes (and never with the
/// active row count). Not reachable from public serve/planner until wide
/// workspace, transport and parity qualification is complete.
#[derive(Debug, Clone)]
pub struct WideNativeSelection {
    pub prefill: NativeSelection,
    pub decode: crate::placement::planner::native_attention::NativePrograms,
}

impl WideNativeSelection {
    pub const DECODE_ROWS: usize = super::decode::DecodeCapacity::M128.rows();

    /// No drafter or bucketed graph inheritance at this stage. The decode
    /// envelope includes the full vocabulary head: the ordinary prefill/scoring
    /// head still uses its independent m64 tile.
    pub fn resolve(contract: &CoordinatorContract, cfg: &Config, ranks: usize,
        prefill_rows: usize, manifest: &crate::placement::inventory::ProgramsManifest) -> Result<Self> {
        let prefill = NativeSelection::resolve(contract, cfg, ranks, 0, prefill_rows, Some(manifest))?;
        ensure!(prefill.requirements.iter().any(|request| request.layout.fp8),
            "Step-5 private wide projection inventory requires an FP8 target");
        let requests = prefill.requirements.iter().map(|request|
            crate::placement::planner::native_attention::NativeProgram {
                layout: &request.layout, output: request.output
            }).collect::<Vec<_>>();
        let decode = crate::placement::planner::native_attention::NativePrograms::resolve_decode(
            &requests, Self::DECODE_ROWS, Some(manifest))?;
        ensure!(decode.fp8_scratch_bytes <= FP8_HEAD_SCRATCH_BYTES as u64,
            "Step-5 wide native scratch owner differs from canonical scratch");
        Ok(Self { prefill, decode })
    }

    pub fn augment_programs(&self, programs: &mut crate::placement::inventory::ProgramSet) {
        self.prefill.augment_programs(programs);
        programs.names.extend(self.decode.programs.iter().cloned());
        programs.names.sort();
        programs.names.dedup();
    }

    /// Validate a single shared rank weight layout for both phases. No
    /// materialization or per-phase duplicate arena is implied.
    pub fn validate_layout(&self, layout: &RankWeightLayout) -> Result<()> {
        self.prefill.validate_layout(layout, self.prefill.rows)
    }
}

#[derive(Debug, thiserror::Error)]
#[error("Step-5 native owner {operand} differs from preweight selection: {detail}")]
pub struct NativeOwnerMismatch {
    pub operand: String,
    pub detail: String,
}

impl NativeSelection {
    pub fn resolve(contract: &CoordinatorContract, cfg: &Config, ranks: usize, depth: usize,
        rows: usize, manifest: Option<&crate::placement::inventory::ProgramsManifest>) -> Result<Self> {
        use crate::{formats::{native_attention::NativeLayout, trellis_core::CoreSplit},
            placement::planner::native_attention::{NativeProgram, NativePrograms}};
        use cuteafd_ffi::draft_projection::ProjectionOutput;
        ensure!(matches!(ranks, 1 | 2) && depth <= cfg.mtp && (1..=4096).contains(&rows),
            "Step-5 native program geometry");
        let mut requirements = Vec::new();
        for layer in 0..cfg.layers + depth {
            let stem = format!("model.layers.{layer}.self_attn.o_proj");
            let qkv_compressed = ["q", "k", "v"].iter().all(|leaf| contract.core.projections
                .contains_key(&format!("model.layers.{layer}.self_attn.{leaf}_proj")));
            let name = format!("{stem}.weight");
            let fp8 = contract.fp8_tensors.contains(&name);
            if (!qkv_compressed && !fp8) || contract.core.projections.contains_key(&stem) { continue; }
            let declared = if layer < cfg.layers {
                contract.weights.tensors.iter().any(|tensor| tensor.meta.name == name
                    && tensor.meta.dtype == cuteafd_core::DType::Bf16
                    && tensor.meta.shape == [cfg.hidden, cfg.heads * cfg.dim])
            } else {
                contract.mtp_declarations.iter().any(|(key, shape, dtype)| key == &name
                    && *dtype == cuteafd_core::DType::Bf16 && *shape == [cfg.hidden, cfg.heads * cfg.dim])
            };
            ensure!(declared, NativeOwnerMismatch { operand: name.clone(),
                detail: "mixed attention lacks its declared BF16 output matrix".into() });
            let split = layer < cfg.layers && !cfg.full[layer] && ranks == 2;
            requirements.push(NativeRequirement { layout: NativeLayout {
                stem, shape: [cfg.hidden, cfg.heads * cfg.dim / if split { 2 } else { 1 }],
                fp8, rank: 0, ranks: if split { 2 } else { 1 },
                split: if split { CoreSplit::Input } else { CoreSplit::Whole },
            }, output: if split { ProjectionOutput::F32 } else { ProjectionOutput::Bf16 } });
        }
        for name in contract.fp8_tensors.iter().filter(|name| !name.ends_with(".self_attn.o_proj.weight")
            && !super::coordinator::is_vocabulary_head(name)) {
            let layer=name.strip_prefix("model.layers.").and_then(|rest|rest.split('.').next())
                .and_then(|layer|layer.parse::<usize>().ok()).context("Step FP8 selected layer missing")?;
            if layer>=cfg.layers+depth {continue;}
            let shape=super::exl3::expected(cfg).get(name).cloned().context("Step selected core shape missing")?;
            let split=layer<cfg.layers && !cfg.full[layer] && ranks==2 && ["q","k","v"].iter()
                .any(|leaf|name.ends_with(&format!(".self_attn.{leaf}_proj.weight")));
            requirements.push(NativeRequirement {layout:NativeLayout {stem:name.strip_suffix(".weight").unwrap().into(),
                shape:[shape[0]/if split {2}else{1},shape[1]],fp8:true,rank:0,ranks:if split {2}else{1},
                split:if split {CoreSplit::Output}else{CoreSplit::Whole}},output:ProjectionOutput::Bf16});
        }
        let heads = std::iter::once("lm_head.weight".to_owned()).chain((0..depth)
            .map(|stage| format!("model.layers.{}.transformer.shared_head.output.weight",cfg.layers+stage)))
            .filter(|name| contract.fp8_tensors.contains(name)).map(|name| NativeRequirement {
                layout: NativeLayout { stem:name.strip_suffix(".weight").unwrap().into(),
                    shape:[cfg.vocab,cfg.hidden],fp8:true,rank:0,ranks:1,split:CoreSplit::Whole },
                output:ProjectionOutput::F32 }).collect::<Vec<_>>();
        let requests = requirements.iter().map(|request| NativeProgram {
            layout: &request.layout, output: request.output }).collect::<Vec<_>>();
        let mut resolved = NativePrograms::resolve(&requests, rows, manifest)?;
        let head_requests = heads.iter().map(|head| NativeProgram {layout:&head.layout,output:head.output}).collect::<Vec<_>>();
        let head_programs = NativePrograms::resolve(&head_requests,64,manifest)?;
        ensure!(heads.is_empty() || head_programs.fp8_scratch_bytes == FP8_HEAD_SCRATCH_BYTES as u64,
            "Step-5 FP8 head scratch differs from canonical admitted owner");
        resolved.programs.extend(head_programs.programs);
        resolved.programs.sort();resolved.programs.dedup();
        resolved.fp8_scratch_bytes=resolved.fp8_scratch_bytes.max(head_programs.fp8_scratch_bytes);
        requirements.extend(heads);
        Ok(Self { requirements, rows, resolved })
    }

    pub fn augment_programs(&self, programs: &mut crate::placement::inventory::ProgramSet) {
        if self.resolved.programs.is_empty() { return; }
        programs.names.extend(self.resolved.programs.iter().cloned());
        programs.names.sort();
        programs.names.dedup();
    }

    /// Compare actual storage and launch ABI with the retained requests, never re-resolve.
    pub fn validate_layout(&self, layout: &RankWeightLayout, rows: usize) -> Result<()> {
        use cuteafd_ffi::draft_projection::ProjectionOutput;
        let mismatch = |operand: &str, detail: &str| NativeOwnerMismatch {
            operand: operand.into(), detail: detail.into() };
        ensure!(rows > 0 && rows <= self.rows, mismatch("rows", "row ceiling exceeded"));
        for operand in &layout.operands {
            let Some(stem) = operand.name.strip_suffix(".weight") else { continue; };
            let mixed = stem.strip_suffix(".o_proj").is_some_and(|prefix| ["q", "k", "v"].iter()
                .all(|leaf| layout.core.contains_key(&format!("{prefix}.{leaf}_proj.weight"))));
            if !mixed && operand.dtype != cuteafd_core::DType::F8E4M3 { continue; }
            let output = if super::coordinator::is_vocabulary_head(&operand.name)
                || operand.slice == super::coordinator::WeightSlice::Cols && layout.ranks == 2 {
                ProjectionOutput::F32
            } else { ProjectionOutput::Bf16 };
            let request = self.requirements.iter().find(|request| request.layout.stem == stem)
                .ok_or_else(|| mismatch(&operand.name, "owner was not selected before inventory"))?;
            ensure!(operand.dtype == if request.layout.fp8 { cuteafd_core::DType::F8E4M3 } else { cuteafd_core::DType::Bf16 }
                && operand.shape == request.layout.shape && output == request.output
                && operand.allocation_bytes == request.layout.bytes()?,
                mismatch(&operand.name, "shape, storage, output precision or capacity changed"));
            if request.layout.fp8 {
                ensure!(self.resolved.fp8_scratch_bytes <= OUTPUT_SCRATCH_BYTES as u64,
                    mismatch(&operand.name, "manifest FP8 scratch exceeds named output scratch plane"));
            }
        }
        for request in &self.requirements {
            let Some(prefix) = request.layout.stem.strip_suffix("o_proj") else { continue };
            if !layout.core.contains_key(&format!("{prefix}q_proj.weight")) { continue; }
            ensure!(layout.operands.iter().any(|operand| operand.name == format!("{}.weight", request.layout.stem)),
                mismatch(&request.layout.stem, "owned QKV lacks its selected native output"));
        }
        Ok(())
    }
}

pub fn validate_span_rows(rows: usize) -> Result<()> {
    let limit = crate::serving_capacity::prefill_waves::PrefillLimits::default().max_span_rows;
    ensure!(rows > 0 && rows as u64 <= limit, "Step-5 allocation span must be 1..={limit} rows");
    Ok(())
}

pub fn swa_planes(rows: usize, heads: usize) -> Result<[usize; 17]> {
    ensure!(
        (1..=4096).contains(&rows) && matches!(heads, 32 | 64),
        "Step-5 SWA allocation geometry"
    );
    let q = heads * 192;
    let kv = heads / 16 * 192;
    let pages = rows.div_ceil(64);
    Ok([
        rows * H * 4,
        rows * H * 2,
        rows * q * 2,
        rows * kv * 2,
        pages * 64 * kv * 2,
        rows * q * 2,
        pages * 64 * kv * 2,
        rows * heads * 2,
        rows * q * 2,
        rows * q * 2,
        rows * H * if heads == 32 { 4 } else { 2 },
        rows * 8,
        rows * 4,
        pages * 4,
        rows * 512 * 4,
        rows * H * 4,
        OUTPUT_SCRATCH_BYTES,
    ]
    .map(|n| n.max(256)))
}

pub fn csa_planes(rows: usize) -> Result<[usize; 33]> {
    ensure!((1..=8192).contains(&rows), "Step-5 CSA allocation rows");
    let pages = rows.div_ceil(64);
    let regions = rows.div_ceil(8);
    Ok([
        rows * H * 4,
        rows * H * 2,
        rows * Q * 2,
        rows * KV * 2,
        pages * 64 * KV * 2,
        rows * Q * 2,
        pages * 64 * KV * 2,
        rows * 64 * 2,
        rows * Q * 2,
        rows * Q * 2,
        rows * H * 2,
        rows * H * 4,
        rows * 8,
        rows * 4,
        pages * 4,
        rows * H * 2,
        rows * 256 * 2,
        rows * 256 * 2,
        rows * H * 2,
        rows * 256 * 2,
        rows * 16 * 4,
        rows * 16 * 2,
        regions * 4,
        regions * 4,
        CAPACITY * 256,
        regions * 256 * 4,
        TILE * 4 * CAPACITY * 4,
        TILE * SELECT * 4,
        TILE * 4 * CAPACITY * 4,
        TILE * 4 * 4,
        TILE * 4 * 512 * 4,
        TILE * 4 * 512 * 4,
        OUTPUT_SCRATCH_BYTES,
    ]
    .map(|n| n.max(256)))
}

pub fn routed_planes(rows: usize) -> Result<[usize; 15]> {
    validate_span_rows(rows)?;
    const E: usize = 352;
    const K: usize = 8;
    const I: usize = 1536;
    Ok([
        (H, 4),
        (H, 2),
        (E, 4),
        (E, 4),
        (K, 4),
        (K, 4),
        (2 * I, 2),
        (I, 2),
        (H, 2),
        (H, 2),
        (H, 4),
        (H, 4),
        (H, 4),
        (H, 4),
        (H + H / 32, 1),
    ]
    .map(|(width, element)| (rows * width * element).max(256)))
}

pub fn dense_planes(rows: usize) -> Result<[usize; 6]> {
    validate_span_rows(rows)?;
    Ok([(H, 4), (H, 2), (2 * 13824, 2), (13824, 2), (H, 2), (H, 4)]
        .map(|(width, elem)| (rows * width * elem).max(256)))
}

/// Planes live from an FFN's begin to its finish (or to the next attention),
/// in FFN-region order: OUTPUT, INPUT, SHARED, then two ROUTED reply planes.
/// Every FFN kind keeps them at these offsets, so one kind's scratch never
/// overwrites another kind's pending rows, and attention never touches the
/// FFN region. Head-split (SWA) and whole-owned (CSA) layers receive the
/// peer's replicated reply in different planes: two replications with no head
/// exchange between them never share storage (`validate_routed_replications`).
const ROUTED_LIVE: [usize; 4] = [13, 0, 8, 9];
const DENSE_LIVE: [usize; 2] = [5, 0];

fn region(sizes: &[usize], order: &[usize], start: usize) -> Result<(Vec<(usize, usize)>, usize)> {
    let mut layout = vec![(0, 0); sizes.len()];
    let mut next = start;
    for &plane in order {
        layout[plane] = (next, sizes[plane]);
        next = next.checked_add(sizes[plane]).and_then(|n| n.checked_add(15))
            .context("Step-5 FFN region overflow")? / 16 * 16;
    }
    Ok((layout, next))
}

/// Live planes hold every in-flight unit's rows (`span` rows, each unit at its
/// own row offset); FFN scratch is hook-local and holds one unit.
fn routed_sizes(unit: usize, span: usize) -> Result<[usize; 15]> {
    ensure!((1..=4096).contains(&unit) && unit <= span, "Step-5 FFN unit rows exceed kernel capacity or span");
    let (local, live) = (routed_planes(unit)?, routed_planes(span)?);
    Ok(std::array::from_fn(|plane| if ROUTED_LIVE.contains(&plane) { live[plane] } else { local[plane] }))
}

fn dense_sizes(unit: usize, span: usize) -> Result<[usize; 6]> {
    ensure!((1..=4096).contains(&unit) && unit <= span, "Step-5 FFN unit rows exceed kernel capacity or span");
    let (local, live) = (dense_planes(unit)?, dense_planes(span)?);
    Ok(std::array::from_fn(|plane| if DENSE_LIVE.contains(&plane) { live[plane] } else { local[plane] }))
}

/// End of the live prefix: OUTPUT, INPUT, SHARED and both reply planes.
fn live_prefix(unit: usize, span: usize) -> Result<usize> {
    let routed = routed_sizes(unit, span)?;
    let (_, end) = region(&routed, &ROUTED_LIVE, 0)?;
    end.checked_add(routed[9]).and_then(|n| n.checked_add(15)).map(|n| n / 16 * 16)
        .context("Step-5 FFN region overflow")
}

/// (offset, bytes) per routed plane, in the routed owner's plane-index order,
/// relative to the rank's FFN region. `full` (CSA) layers use the second reply plane.
pub fn routed_layout(unit: usize, span: usize, full: bool) -> Result<[(usize, usize); 15]> {
    let sizes = routed_sizes(unit, span)?;
    let (mut layout, swa_end) = region(&sizes, &ROUTED_LIVE, 0)?;
    if full { layout[9].0 = swa_end; }
    let local = (0..15).filter(|plane| !ROUTED_LIVE.contains(plane)).collect::<Vec<_>>();
    let (tail, _) = region(&sizes, &local, live_prefix(unit, span)?)?;
    for &plane in &local { layout[plane] = tail[plane]; }
    Ok(layout.try_into().expect("routed plane count"))
}

/// Dense OUTPUT and INPUT share the routed offsets; its scratch follows the
/// whole live prefix, including the routed-only SHARED and reply planes.
pub fn dense_layout(unit: usize, span: usize) -> Result<[(usize, usize); 6]> {
    let sizes = dense_sizes(unit, span)?;
    let (mut layout, _) = region(&sizes, &DENSE_LIVE, 0)?;
    let local = [1, 2, 3, 4];
    let (tail, _) = region(&sizes, &local, live_prefix(unit, span)?)?;
    for plane in local { layout[plane] = tail[plane]; }
    Ok(layout.try_into().expect("dense plane count"))
}

/// Whether a routed (or dense) plane holds rows of every in-flight unit.
pub fn routed_live(plane: usize) -> bool { ROUTED_LIVE.contains(&plane) }
pub fn dense_live(plane: usize) -> bool { DENSE_LIVE.contains(&plane) }

/// One FFN region per rank, after that rank's largest attention region.
pub fn ffn_region_bytes(unit: usize, span: usize) -> Result<u64> {
    let end = |layout: &[(usize, usize)]| layout.iter().map(|&(offset, bytes)| offset + bytes)
        .max().unwrap_or(0);
    let bytes = end(&routed_layout(unit, span, false)?).max(end(&routed_layout(unit, span, true)?))
        .max(end(&dense_layout(unit, span)?));
    Ok(u64::try_from(bytes.div_ceil(16) * 16)?)
}

pub fn attention_bytes(rows: usize, full: bool, heads: usize) -> Result<u64> {
    if full { plane_bytes(&csa_planes(rows)?) } else { plane_bytes(&swa_planes(rows, heads)?) }
}

/// The FFN region's offset in this rank's arena: its largest attention region.
pub fn rank_attention_bytes(cfg: &Config, ownership: &ExecutionOwnership, rank: usize, rows: usize)
    -> Result<u64> {
    let mut largest = 0;
    for layer in 0..cfg.layers {
        let local = ownership.layer(layer, rank)?;
        if local.query_heads == 0 { continue; }
        largest = largest.max(attention_bytes(rows, cfg.full[layer], local.query_heads)?);
    }
    Ok(largest)
}

/// Bounded decode/verify head scratch, reused by streamed prefill scoring.
pub fn head_rows(rows: usize) -> usize {
    super::decode::DecodeCapacity::M64.owner_rows(rows)
}

pub fn head_planes(rows: usize) -> Result<[usize; 4]> {
    head_planes_for_capacity(rows, super::decode::DecodeCapacity::M64)
}

/// Head rows are rounded only by the boot envelope, never the scheduler's
/// requested count. Wide decode retains its entire canonical logits plane.
pub fn head_planes_for_capacity(rows: usize, capacity: super::decode::DecodeCapacity) -> Result<[usize; 4]> {
    validate_span_rows(rows)?;
    let owner = capacity.workspace_rows(rows);
    Ok([owner * H * 2, owner * H * 2, capacity.owner_rows(rows) * 128896 * 4, 4 << 20])
}

/// Global RoPE positions, rebased KV positions, request ids, a bounded page
/// table and publication scratch. All planes have the native 256-byte floor.
pub fn mtp_metadata_planes(rows: usize) -> Result<[usize; 5]> {
    ensure!((1..=4096).contains(&rows), "Step-5 predictor metadata rows");
    let pages = (512 + 63 + rows).div_ceil(64);
    Ok([rows * 8, rows * 8, rows * 4, pages * 4, 8].map(|n| n.max(256)))
}

/// 8-byte aligned pinned upload half for one predictor stage.
///
/// One half holds either one full prefill unit's metadata + token ids + length
/// uploads or a complete decode accept + draft wave across all admitted
/// sequences (`<= 144 + 112 = 256` bytes per sequence) without wrapping.
pub fn mtp_stage_upload_half_bytes(rows: usize, sequences: usize) -> Result<usize> {
    ensure!(sequences > 0, "Step-5 predictor sequences must be positive");
    let planes = mtp_metadata_planes(rows)?;
    let align8 = |bytes: usize| bytes.checked_add(7).map(|n| n & !7);
    let unit = [planes[0], planes[1], planes[2], planes[3], planes[2], 8]
        .into_iter()
        .try_fold(0usize, |sum, bytes| sum.checked_add(align8(bytes)?))
        .context("Step-5 predictor stage upload byte overflow")?;
    let decode_wave = sequences
        .checked_mul(256)
        .context("Step-5 predictor decode upload wave overflow")?;
    Ok(unit.max(decode_wave))
}

/// Double-buffered pinned upload ring backing for one predictor stage.
pub fn mtp_stage_upload_bytes(rows: usize, sequences: usize) -> Result<usize> {
    mtp_stage_upload_half_bytes(rows, sequences)?
        .checked_mul(2)
        .context("Step-5 predictor upload ring byte overflow")
}

/// Pinned D2H landing bytes for one full wave of predictor greedy token/status
/// words (`8` bytes per stage per admitted sequence).
pub fn mtp_selected_bytes(depth: usize, sequences: usize) -> Result<usize> {
    ensure!(depth <= 3, "Step-5 predictor depth must be 0..=3");
    ensure!(sequences > 0, "Step-5 predictor sequences must be positive");
    if depth == 0 {
        return Ok(0);
    }
    depth
        .checked_mul(sequences)
        .and_then(|slots| slots.checked_mul(8))
        .context("Step-5 predictor selected landing byte overflow")
}

/// Total pinned host staging for Step-5 MTP uploads and wave result landing.
pub fn mtp_host_staging_bytes(rows: usize, depth: usize, sequences: usize) -> Result<u64> {
    ensure!(depth <= 3, "Step-5 predictor depth must be 0..=3");
    ensure!(sequences > 0, "Step-5 predictor sequences must be positive");
    if depth == 0 {
        return Ok(0);
    }
    let uploads = (mtp_stage_upload_bytes(rows, sequences)? as u64)
        .checked_mul(depth as u64)
        .context("Step-5 predictor host upload staging overflow")?;
    let selected = mtp_selected_bytes(depth, sequences)? as u64;
    uploads
        .checked_add(selected)
        .context("Step-5 predictor host staging overflow")
}

/// Predictor extent within the one Workspace sequential-scratch backing.
/// Target and MTP reuse it in stream order; charge their maximum, not their sum.
/// Only greedy token/status words survive across stages within a draft chain.
pub fn mtp_forecast_workspace(rows: usize, depth: usize, kv_format: impl Into<GqaPlaneServingLayout>) -> Result<u64> {
    ensure!(depth <= 3, "Step-5 predictor depth must be 0..=3");
    if depth == 0 { return Ok(0); }
    mtp_scratch_core(rows, kv_format)?.checked_add((depth * 256) as u64)
        .context("Step-5 MTP workspace overflow")
}

pub fn mtp_input_planes(rows: usize) -> Result<[usize; 6]> {
    ensure!((1..=4096).contains(&rows), "Step-5 predictor input rows");
    Ok([2, 2, 2, 4, 2, 4].map(|element| rows * H * element))
}

pub fn mtp_input_offset(rows: usize) -> Result<u64> {
    layer_workspace(rows, rows, false, 64)
}

pub fn mtp_metadata_offset(rows: usize) -> Result<u64> {
    mtp_input_offset(rows)?.checked_add(plane_bytes(&mtp_input_planes(rows)?)?)
        .context("Step-5 predictor input offset overflow")
}

pub fn mtp_compact_offset(rows: usize) -> Result<u64> {
    mtp_metadata_offset(rows)?.checked_add(plane_bytes(&mtp_metadata_planes(rows)?[..4])?)
        .context("Step-5 predictor metadata offset overflow")
}

pub fn mtp_compact_planes(rows: usize, kv_format: impl Into<GqaPlaneServingLayout>) -> Result<[usize; 2]> {
    ensure!((1..=4096).contains(&rows), "Step-5 predictor compact rows");
    let format = kv_format.into();
    ensure!(!matches!(format, GqaPlaneServingLayout::I4 | GqaPlaneServingLayout::I8I4),
        "Step-5 predictor window may not contain i4");
    Ok(if format == GqaPlaneServingLayout::Bf16 { [0; 2] }
        else { format.plane_record_bytes(4, 192).map(|stride| rows * stride) })

}

pub fn mtp_scratch_core(rows: usize, kv_format: impl Into<GqaPlaneServingLayout>) -> Result<u64> {
    Ok(mtp_compact_offset(rows)?.checked_add(plane_bytes(&mtp_compact_planes(rows, kv_format)?)?)
        .context("Step-5 predictor compact staging overflow")?
        .max(plane_bytes(&head_planes(head_rows(rows))?)?))
}

/// `unit` rows run through attention and FFN scratch per hook; `span` rows
/// (unit x waves in flight) are held by the live FFN planes.
pub fn rank_admission(
    checkpoint: &Checkpoint,
    ownership: &ExecutionOwnership,
    rank: usize,
    unit: usize,
    span: usize,
    logits: usize,
) -> Result<RankAdmission> {
    let cfg = Config::parse(checkpoint)?;
    let contract = CoordinatorContract::from_checkpoint(checkpoint)?;
    rank_admission_from_contract(&contract, &cfg, ownership, rank, unit, span, logits)
}

pub(super) fn rank_admission_from_contract(
    contract: &CoordinatorContract, cfg: &Config, ownership: &ExecutionOwnership,
    rank: usize, unit: usize, span: usize, logits: usize,
) -> Result<RankAdmission> {
    ensure!(
        unit > 0 && unit <= span && unit as u64 <= ownership.execution().spec().rows
            && (1..=span).contains(&logits),
        "Step-5 native row admission"
    );
    let layout = RankWeightLayout::from_contract(contract, cfg, rank, ownership.ranks(), Some(ownership))?;
    rank_admission_for_layout(contract, cfg, &layout, ownership, rank, unit, span, logits)
}

pub fn rank_admission_for_layout(contract: &CoordinatorContract, cfg: &Config, layout: &RankWeightLayout,
    ownership: &ExecutionOwnership, rank: usize, unit: usize, span: usize, logits: usize,
) -> Result<RankAdmission> {
    let weights = layout
        .operands
        .iter()
        .filter(|w| w.name != "model.embed_tokens.weight")
        .try_fold(0u64, |n, w| {
            n.checked_add(w.allocation_bytes)
        })
        .context("Step-5 native rank immutable overflow")?;
    let weights = layout.core.values().try_fold(weights, |n, core| n.checked_add(core.bytes as u64))
        .context("Step-5 native core weights overflow")?;
    let entry = rank == usize::from(ownership.execution().spec().entry_gpu);
    let arena = layout.target_arena(Some(&contract.rope_tables), rank as i32, cfg.layers, entry)?;
    let embedding = if entry { layout.operands.iter().find(|w| w.name == "model.embed_tokens.weight")
        .map_or(0, |w| w.allocation_bytes) } else { 0 };
    let logical = weights.checked_add(embedding).context("Step-5 target logical weights overflow")?;
    let mut immutable = 0u64;
    let mut private_requests = Vec::new();
    let projection_bytes = native_scratch_bytes(layout, unit)?;
    let owns = (0..cfg.layers).any(|layer| ownership.layer(layer, rank).is_ok_and(|l| l.query_heads > 0));
    let mut workspace = if owns {
        rank_attention_bytes(&cfg, ownership, rank, unit)?.checked_add(ffn_region_bytes(unit, span)?)
            .and_then(|n| n.checked_add(native_scratch_bytes(&layout, unit).ok()?))
            .context("Step-5 rank workspace overflow")?
    } else { 0 };
    if rank == ownership.execution().spec().head_gpu as usize {
        // Only logit planes reuse the arena; native scratch lives with the head's private owners.
        let head_scratch = if layout.operands.iter().any(|owner| owner.name == "lm_head.weight" && owner.dtype == cuteafd_core::DType::F8E4M3) {
            FP8_HEAD_SCRATCH_BYTES as u64
        } else { layout.core.get("lm_head.weight").map(|core|
            crate::formats::head::native_private_scratch_for_weight(core, unit)?.packed_bytes())
            .transpose()?.unwrap_or(0) as u64 };
        if head_scratch > 0 { private_requests.push(head_scratch); }
        immutable = immutable.checked_add(head_scratch).context("Step-5 private head scratch overflow")?;
        workspace = with_arena_phase(workspace, projection_bytes, plane_bytes(&head_planes(logits)?)?)?;
    }
    Ok(RankAdmission {
        resident_weights: crate::placement::ResidentWeights(weights),
        weight_arenas: vec![(arena, crate::placement::ResidentWeights(logical), cuteafd_core::memory_layout::MemoryKind::Weights)],
        immutable,
        private_requests,
        drafter_requests: Vec::new(),
        vocabulary_heads: if rank == usize::from(ownership.execution().spec().head_gpu)
            && !layout.core.contains_key("lm_head.weight")
            && !layout.operands.iter().any(|owner| owner.name == "lm_head.weight" && owner.dtype == cuteafd_core::DType::F8E4M3)
            { vec!["target".into()] } else { vec![] },
        projection_bytes,
        workspace,
    })
}

/// The one serialized native projection scratch a rank's layers share, placed
/// after its FFN region; zero when the rank owns no native operand.
pub fn projection_scratch_layout(layout:&RankWeightLayout,rows:usize,
    select:impl Fn(&str)->bool)->Result<Option<crate::formats::trellis_core::ProjectionScratchLayout>> {
    use crate::formats::trellis_core::ProjectionScratchLayout;
    let mut merged:Option<ProjectionScratchLayout>=None;
    for (name,core) in layout.core.iter().filter(|(name,_)|select(name)) {
        let _=name;
        let next=ProjectionScratchLayout::for_weight(core,rows)?;
        match &mut merged {Some(layout)=>layout.merge(&next)?,None=>merged=Some(next)}
    }
    if layout.operands.iter().any(|owner|owner.fp8() && select(&owner.name)) {
        let next=ProjectionScratchLayout {rows,extents:std::collections::BTreeMap::from([("fp8",256)])};
        match &mut merged {Some(layout)=>layout.merge(&next)?,None=>merged=Some(next)}
    }
    Ok(merged)
}

pub fn native_scratch_bytes(layout:&RankWeightLayout,unit:usize)->Result<u64> {
    Ok(projection_scratch_layout(layout,unit,|name|!super::coordinator::is_vocabulary_head(name))?
        .map(|layout|layout.packed_bytes()).transpose()?.unwrap_or(0) as u64)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtpRows {
    pub layer: usize,
    pub head: usize,
}

/// Predictor input, attention and dense owners use one prefill unit; the
/// vocabulary head retains only its decode/verify width, never the wave span.
pub fn mtp_rows(unit: usize) -> Result<MtpRows> {
    ensure!((1..=4096).contains(&unit), "Step-5 MTP allocation unit must be 1..=4096 rows");
    Ok(MtpRows { layer: unit, head: head_rows(unit) })
}

/// Each predictor stage's native owners hold private projection scratch at
/// exactly the row capacities used by StageOwner::load.
pub fn mtp_native_scratch_bytes(checkpoint: &Checkpoint, depth: usize, unit: usize) -> Result<u64> {
    let contract = CoordinatorContract::from_checkpoint(checkpoint)?;
    mtp_native_scratch_from_contract(checkpoint, &contract, depth, unit)
}

pub fn mtp_native_scratch_from_contract(checkpoint: &Checkpoint, contract: &CoordinatorContract,
    depth: usize, unit: usize) -> Result<u64> {
    mtp_native_scratch_requests(checkpoint, contract, depth, unit)?.into_iter()
        .try_fold(0u64, |total, bytes| total.checked_add(bytes))
        .context("Step-5 MTP native scratch overflow")
}

pub fn mtp_native_scratch_requests(checkpoint: &Checkpoint, contract: &CoordinatorContract,
    depth: usize, unit: usize) -> Result<Vec<u64>> {
    let rows = mtp_rows(unit)?;
    use crate::formats::trellis_core::ProjectionScratchLayout;
    let mut requests = Vec::new();
    for stage in 0..depth {
        let layout = RankWeightLayout::mtp_stage_from_contract(checkpoint, contract, stage)?;
        let mut owners = std::collections::BTreeMap::<&str, ProjectionScratchLayout>::new();
        for (name, core) in &layout.core {
            let owner = if name.contains(".self_attn.") { "attention" } else if name.contains(".mlp.") { "dense" }
                else if name.ends_with(".eh_proj.weight") { "eh" } else { "head" };
            let next = ProjectionScratchLayout::for_weight(core, if owner == "head" { rows.head } else { rows.layer })?;
            match owners.get_mut(owner) { Some(layout) => layout.merge(&next)?, None => { owners.insert(owner, next); } }
        }
        let groups=layout.operands.iter().filter(|owner|owner.fp8()).map(|owner|
            if super::coordinator::is_vocabulary_head(&owner.name) {"head"}
            else if owner.name.contains(".self_attn.") {"attention"}
            else if owner.name.contains(".mlp.") {"dense"} else {"eh"})
            .collect::<std::collections::BTreeSet<_>>();
        for group in groups {
            let next=ProjectionScratchLayout {rows:if group=="head" {rows.head}else{rows.layer},
                extents:std::collections::BTreeMap::from([("fp8",256)])};
            match owners.get_mut(group) {Some(layout)=>layout.merge(&next)?,None=>{owners.insert(group,next);}}
        }
        for layout in owners.values() {requests.push(layout.packed_bytes()? as u64);}

    }
    Ok(requests)
}

pub fn plane_bytes(planes: &[usize]) -> Result<u64> {
    planes.iter().try_fold(0u64, |sum, &bytes| {
        let aligned = bytes.checked_add(15).context("Step-5 scratch alignment overflow")? / 16 * 16;
        sum.checked_add(aligned as u64).context("Step-5 scratch size overflow")
    })
}

/// One layer kind's attention region plus the shared FFN region.
pub fn layer_workspace(unit: usize, span: usize, full: bool, heads: usize) -> Result<u64> {
    layer_workspace_for_capacity(unit, span, full, heads, super::decode::DecodeCapacity::M64)
}

/// Local body owner prep; separate from transport, cache, and graph reserve.
/// A narrow prefill unit cannot under-size a future M128 decode owner.
pub fn layer_workspace_for_capacity(unit: usize, span: usize, full: bool, heads: usize,
    capacity: super::decode::DecodeCapacity) -> Result<u64> {
    ensure!(unit > 0 && unit <= span, "Step-5 local workspace unit/span geometry");
    let unit = capacity.workspace_rows(unit);
    let span = capacity.workspace_rows(span);
    attention_bytes(unit, full, heads)?.checked_add(ffn_region_bytes(unit, span)?)
        .context("Step-5 layer scratch overflow")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arena_phase_preserves_separate_projection_charge() -> Result<()> {
        for projection in [0, 257_851_656] {
            for layer in [0, 1_522_825_664] {
                for phase in [0, 1024, 4_396_122_112] {
                    assert_eq!(with_arena_phase(layer + projection, projection, phase)?,
                        projection + layer.max(phase));
                }
            }
        }
        assert!(with_arena_phase(1, 2, 0).is_err());
        assert!(with_arena_phase(u64::MAX, 1, u64::MAX).is_err());
        Ok(())
    }

    fn end(layout: &[(usize, usize)]) -> usize {
        layout.iter().map(|&(offset, bytes)| offset + bytes).max().unwrap()
    }

    #[test]
    fn live_and_offline_code_allowances_select_the_same_programs() {
        use crate::placement::{inventory, ArchContext, ProgramSet};
        let names = ["step5_hidden_norm", "step5_swa_attention", "step52_hidden_norm",
            "step52_swa_attention", "glm_hidden_norm"];
        let manifest = serde_json::json!({"programs": names.iter()
            .map(|name| serde_json::json!({"name": name})).collect::<Vec<_>>()});
        let arch = ArchContext::for_device("sm_120", 96 << 30);
        for split in [false, true] {
            let prefixes = program_prefixes(split);
            let offline = ProgramSet::from_manifest(&manifest, prefixes);
            let live = ProgramSet::from_names(prefixes, names);
            assert_eq!(live.names, offline.names);
            assert_eq!(live.names.len(), if split { 4 } else { 2 });
            let loaded = cuteafd_core::coordinator_programs::CoordinatorPrograms {
                family: "step5", split_family: split.then_some("step52") };
            assert_eq!(live.names, names.iter().filter(|name| loaded.contains(name))
                .map(|name| name.to_string()).collect::<Vec<_>>());
            for rank in 0..if split { 2 } else { 1 } {
                let planned = inventory::loaded_code_allowance("step5", "exl3-step5-k46",
                    split, rank, arch, Some(&offline));
                let runtime = inventory::loaded_code_allowance("step5", "exl3-step5-k46",
                    split, rank, arch, Some(&live));
                assert_eq!(runtime.bytes, planned.bytes);
                let sampled = arch.context_bytes + 4 * 1024 * 1024;
                assert_eq!(sampled + runtime.pending(sampled, arch.context_bytes),
                    arch.context_bytes + planned.bytes);
            }
        }
    }

    #[test]
    fn mtp_private_scratch_matches_runtime_owner_rows() -> Result<()> {
        use crate::formats::trellis_core::ProjectionScratchLayout;
        let fixture = super::super::tests::exl3_snapshot();
        let checkpoint = Checkpoint::open(fixture.path())?;
        let contract = CoordinatorContract::from_checkpoint(&checkpoint)?;
        let layouts = (0..3).map(|stage| RankWeightLayout::mtp_stage_from_contract(&checkpoint, &contract, stage))
            .collect::<Result<Vec<_>>>()?;
        for unit in [16, 64, 2752, 4096] {
            let rows = mtp_rows(unit)?;
            assert_eq!(rows.layer, unit);
            assert_eq!(rows.head, unit.min(64));
            let mut expected = 0u64;
            for layout in &layouts {
                let mut layer_owners = std::collections::BTreeMap::<&str, ProjectionScratchLayout>::new();
                for (name, core) in &layout.core {
                    if name.contains(".transformer.shared_head.") {
                        expected += crate::formats::head::native_private_scratch_for_weight(core, rows.head)?.packed_bytes()? as u64;
                        continue;
                    }
                    let owner = if name.contains(".self_attn.") { "attention" }
                        else if name.contains(".mlp.") { "dense" } else { "eh" };
                    let scratch = ProjectionScratchLayout::for_weight(core, rows.layer)?;
                    match layer_owners.get_mut(owner) {
                        Some(layout) => layout.merge(&scratch)?,
                        None => { layer_owners.insert(owner, scratch); }
                    }
                }
                for layout in layer_owners.values() { expected += layout.packed_bytes()? as u64; }
            }
            let actual = if unit == 16 { mtp_native_scratch_bytes(&checkpoint, 3, unit)? }
                else { mtp_native_scratch_from_contract(&checkpoint, &contract, 3, unit)? };
            assert_eq!(actual, expected);
            let requests = mtp_native_scratch_requests(&checkpoint, &contract, 3, unit)?;
            assert_eq!(requests.len(), 12, "four independent backings per MTP stage");
            assert_eq!(requests.iter().sum::<u64>(), expected);
        }
        assert!(mtp_rows(0).is_err());
        assert!(mtp_rows(8256).is_err(), "a multi-wave span is not an allocation unit");
        Ok(())
    }

    #[test]
    fn native_k6_head_private_owner_is_not_reusable_plane_workspace() -> Result<()> {
        use crate::placement::{FfnMode, LayerMode};
        use super::super::ownership;
        let fixture = super::super::tests::exl3_snapshot();
        let checkpoint = Checkpoint::open(fixture.path())?;
        let cfg = Config::parse(&checkpoint)?;
        let modes = vec![LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner }; cfg.layers];
        let ownership = ExecutionOwnership::new(&cfg, 1, ownership::plan(&modes, 0, 0))?;
        let contract = CoordinatorContract::from_checkpoint(&checkpoint)?;
        let layout = RankWeightLayout::from_contract(&contract, &cfg, 0, 1, Some(&ownership))?;
        assert_eq!(layout.core["lm_head.weight"].bits, 6);
        let weights = layout.operands.iter().filter(|w| w.name != "model.embed_tokens.weight")
            .map(|w| w.allocation_bytes).sum::<u64>()
            + layout.core.values().map(|core| core.bytes as u64).sum::<u64>();
        let arena = layout.target_arena(Some(&contract.rope_tables),
            0, cfg.layers, true)?;
        assert!(arena.padding_bytes() > 0);
        for logits in [16, 64] {
            let admitted = rank_admission_from_contract(&contract, &cfg, &ownership, 0, 64, 64, logits)?;
            assert_eq!(admitted.immutable, 165511432);
            assert_eq!(admitted.resident_weights.0, weights);
            assert_eq!(admitted.weight_arenas[0].0, arena);
            let reusable = rank_attention_bytes(&cfg, &ownership, 0, 64)?
                + ffn_region_bytes(64, 64)? + native_scratch_bytes(&layout, 64)?;
            assert_eq!(admitted.workspace, reusable.max(plane_bytes(&head_planes(logits)?)?));
        }
        Ok(())
    }

    #[test]
    fn ffn_region_keeps_live_planes_at_common_offsets_for_every_kind() -> Result<()> {
        for rows in [1, 16, 64, 256, 512, 1024, 2048, 4096] {
            let routed = routed_layout(rows, rows, false)?;
            let csa = routed_layout(rows, rows, true)?;
            let dense = dense_layout(rows, rows)?;
            // Head-split and whole-owned replies never share storage; every
            // other plane is identical between the two routed kinds.
            assert!(routed[9].0 + routed[9].1 <= csa[9].0);
            assert!((0..15).filter(|&p| p != 9).all(|p| routed[p] == csa[p]));
            let region = usize::try_from(ffn_region_bytes(rows, rows)?)?;
            // OUTPUT first, then INPUT, in both kinds.
            assert_eq!((routed[13].0, dense[5].0), (0, 0));
            assert_eq!(routed[0].0, dense[0].0);
            assert_eq!((routed[13].1, routed[0].1), (dense[5].1, dense[0].1));
            // Every plane of every kind is 16-byte aligned, disjoint inside
            // its kind, and inside the one region.
            for layout in [&routed[..], &csa[..], &dense[..]] {
                assert!(end(layout) <= region);
                for (i, a) in layout.iter().enumerate() {
                    assert_eq!(a.0 % 16, 0);
                    assert!(layout[i + 1..].iter().all(|b| a.0 + a.1 <= b.0 || b.0 + b.1 <= a.0));
                }
            }
            // Dense scratch never touches a pending routed wave's live planes
            // (OUTPUT, INPUT, SHARED, ROUTED), nor routed scratch dense's.
            let live = ROUTED_LIVE.map(|plane| routed[plane]).into_iter().chain([csa[9]]).collect::<Vec<_>>();
            for plane in [1, 2, 3, 4] {
                assert!(live.iter().all(|b| dense[plane].0 >= b.0 + b.1));
            }
            for kind in [&routed, &csa] {
                for plane in (0..15).filter(|plane| !ROUTED_LIVE.contains(plane)) {
                    assert!(live.iter().all(|b| kind[plane].0 >= b.0 + b.1));
                }
            }
            assert_eq!(region % 16, 0);
            assert!(region < usize::try_from(plane_bytes(&routed_planes(rows)?)? + plane_bytes(&dense_planes(rows)?)?)?);
        }
        // Units: live planes span every in-flight unit's rows, scratch holds one unit.
        for (unit, span) in [(256, 512), (512, 1024), (2048, 4096), (4096, 8192), (2752, 8256), (2048, 8192)] {
            let routed = routed_layout(unit, span, true)?;
            let dense = dense_layout(unit, span)?;
            for plane in 0..15 {
                let expected = if routed_live(plane) { routed_planes(span)?[plane] } else { routed_planes(unit)?[plane] };
                assert_eq!(routed[plane].1, expected);
            }
            for plane in 0..6 {
                let expected = if dense_live(plane) { dense_planes(span)?[plane] } else { dense_planes(unit)?[plane] };
                assert_eq!(dense[plane].1, expected);
            }
            if span <= 4096 { assert!(ffn_region_bytes(unit, span)? < ffn_region_bytes(span, span)?); }
        }
        let limit = crate::serving_capacity::prefill_waves::PrefillLimits::default().max_span_rows as usize;
        for span in [0, limit + 1, usize::MAX] {
            assert!(routed_planes(span).is_err());
            assert!(dense_planes(span).is_err());
            assert!(head_planes(span).is_err());
            assert!(routed_layout(512, span, false).is_err());
            assert!(dense_layout(512, span).is_err());
        }
        assert!(routed_planes(limit).is_ok());
        assert!(dense_planes(limit).is_ok());
        assert!(head_planes(limit).is_ok());
        assert!(routed_layout(512, 256, false).is_err());
        Ok(())
    }

    #[test]
    fn layer_scratch_is_attention_plus_one_shared_ffn_region() -> Result<()> {
        for rows in [1, 256, 2048, 4096] {
            let region = ffn_region_bytes(rows, rows)?;
            for (full, heads) in [(false, 32), (false, 64), (true, 64)] {
                assert_eq!(layer_workspace(rows, rows, full, heads)?, attention_bytes(rows, full, heads)? + region);
            }
            assert!(layer_workspace(rows, rows, true, 64)? >= layer_workspace(rows, rows, false, 64)?);
            assert!(layer_workspace(rows, rows, true, 64)? > plane_bytes(&head_planes(head_rows(rows))?)?);
        }
        assert_eq!(head_rows(4096), 64);
        assert_eq!(head_rows(16), 16);
        assert_eq!(head_rows(8256), 64);
        Ok(())
    }
}
