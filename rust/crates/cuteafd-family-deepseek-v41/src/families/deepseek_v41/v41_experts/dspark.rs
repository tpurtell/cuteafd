//! RTX-only ownership for every native dSpark tensor and independent stage experts.
mod chain;
pub use chain::{DsparkChain, DistributedDsparkChain, DraftFailure, is_device_failure, prefer_device, settle};
mod stage;
pub use stage::DsparkStage;
mod main_context;
pub use main_context::{DsparkMainContext, MainProposal, prepare_commit_rows};
mod attention_wave;
pub use attention_wave::DsparkAttentionWave;
mod attention_output;
pub use attention_output::DsparkAttentionOutput;
mod confidence;
mod dense;
#[cfg(test)]
mod dense_tests;
use cuteafd_loader_deepseek::serving_capacity::v41_routes::Rows;
use crate::families::deepseek_v41::v41_core_matrix::{owner_rows, Step};
use dense::{DenseLayouts, HeadLayouts};
mod projection;
pub use projection::{DsparkProjection, ProjectionKind};
mod ffn;
pub use ffn::DsparkFfn;
mod hc;
pub use hc::HcSublayer;
mod markov;
mod router;
mod shared;
pub use shared::DsparkSharedFfn;
mod terminal;
pub use confidence::DsparkConfidence;
pub use markov::DsparkMarkov;
pub use router::DsparkRouter;
pub use terminal::{DsparkTerminal, DistributedDsparkTerminal};

use super::{ExpertLayer, ExpertWeights};
use crate::families::deepseek_v41::v41_dspark_cache::DsparkWindow;
use crate::families::deepseek_v41::v41_tensors::NativeRtxTensors;
use crate::families::deepseek_v41::v41_trellis_core::DsparkDenseTrellisWeights;
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{programs::Programs, CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_placement::OfficialV41Catalog;
use std::{path::{Path, PathBuf}, rc::Rc};
use cuteafd_core::memory_layout::ArenaTag;
mod expert_backend;
mod tp2;
use expert_backend::DraftExperts;

#[derive(Debug, Clone, Copy)]
#[cfg_attr(test, derive(Default))]
pub struct DsparkBudget {
    pub expert_resident_bytes: usize,
    pub auxiliary_resident_bytes: usize,
    pub shared_packed_scale_bytes: usize,
    pub projection_packed_scale_bytes: usize,
    pub grouped_output_resident_bytes: usize,
    pub projection_bytes_per_wave: usize,
    pub main_context_additional_bytes_per_wave: usize,
    pub draft_token_bytes_per_wave: usize,
    pub attention_output_additional_bytes_per_wave: usize,
    pub attention_wave_additional_bytes_per_wave: usize,
    pub shared_execution_bytes_per_wave: usize,
    pub load_staging_bytes: usize,
    pub window_cache_bytes: usize,
    pub execution_bytes_per_wave: usize,
    pub hc_bytes_per_wave: usize,
    pub router_bytes_per_wave: usize,
    pub confidence_bytes_per_wave: usize,
    pub markov_bytes_per_wave: usize,
    pub terminal_additional_bytes_per_wave: usize,
}
impl DsparkBudget {
    pub fn resident_bytes(self) -> Result<usize> {
        self.expert_resident_bytes
            .checked_add(self.auxiliary_resident_bytes)
            .and_then(|bytes| bytes.checked_add(self.shared_packed_scale_bytes))
            .and_then(|bytes| bytes.checked_add(self.projection_packed_scale_bytes))
            .and_then(|bytes| bytes.checked_add(self.grouped_output_resident_bytes))
            .context("dSpark residency overflow")
    }
    /// Exactly what `load_with_experts` allocates on the drafter's GPU: experts
    /// load serially (each with transient device staging), then auxiliary
    /// tensors (host-pinned staging, no device staging) and packed scales.
    /// Waves, windows and main contexts belong to the draft runtime, which
    /// allocates them later from their own exact budgets.
    pub fn load_bound(self) -> Result<usize> {
        let loading = self.expert_resident_bytes.checked_add(self.load_staging_bytes)
            .context("dSpark load peak overflow")?;
        Ok(loading.max(self.resident_bytes()?))
    }
}

enum ExpertStages<'a> {
    Tp2([Rc<tp2::Weights<'a>>;2]),
    Full([ExpertWeights<'a>; 3]),
    Exl3(tp2::Exl3Experts<'a>),
}
/// Which routed-expert backend a dSpark drafter executes, without its weights.
#[derive(Clone, Copy)]
pub enum DraftExpertKind<'p> {
    /// Native BF16 experts, whole on the drafter's GPU.
    Full,
    /// `--tp2-dspark-experts`: native halves on both RTX.
    Tp2,
    /// EXL3 experts run by `package`: whole on the drafter's GPU, or halves on both RTX.
    Exl3 { package: &'p Path, cards: usize },
}
impl<'p> DraftExpertKind<'p> {
    /// The backend this checkpoint drafts with; `package` is [`draft_package`]'s answer for it.
    fn select(package: &'p Option<PathBuf>, tp2_experts: bool) -> Self {
        match package {
            Some(package) => Self::Exl3 { package, cards: 1 + usize::from(tp2_experts) },
            None if tp2_experts => Self::Tp2,
            None => Self::Full,
        }
    }
}
/// The EXL3 package drafting this checkpoint, or `None` for native experts.
fn draft_package(library: &NativeLibrary, catalog: &OfficialV41Catalog, tp2_experts: bool) -> Result<Option<PathBuf>> {
    catalog.exl3().map(|_| super::exl3_draft_package(library.artifact_root(), catalog, 1 + usize::from(tp2_experts)))
        .transpose()
}

/// The main context of each draft lane: all commit decode steps, and the first also takes every prefill unit.
pub fn main_context_rows(capacity: u32, decode_rows: u32, lanes: usize) -> Vec<Rows> {
    (0..lanes).map(|lane| Rows { prefill: if lane == 0 { capacity as usize } else { 0 }, ..owner_rows(decode_rows as usize, Step::Decode) }).collect()
}

/// Weight-free sizing of every dSpark owner. Loaded weights size through the
/// same functions (`DsparkWeights::shape`), so pre-load admission and the
/// allocations made after loading are the same numbers by construction.
#[derive(Clone, Copy)]
pub struct DsparkShape<'library> {
    pub library: &'library NativeLibrary,
    pub width: usize,
    pub experts: DraftExpertKind<'library>,
    /// The dense matrices, when they are EXL3; native FP8 otherwise.
    dense: Option<&'library DenseLayouts>,
    /// The vocabulary, when it is EXL3.
    head: Option<&'library HeadLayouts>,
}

impl DsparkShape<'_> {
    pub fn expert_bytes(&self, capacity: u32) -> Result<usize> {
        match self.experts {
            DraftExpertKind::Tp2 => Ok(tp2::RoutedWave::device_bytes(self.library, capacity)?[1]),
            DraftExpertKind::Full => ExpertWeights::plan_execution(ExpertLayer::Dspark { stage: 0 },
                self.library, capacity, capacity, false)?.total(),
            DraftExpertKind::Exl3 { package, cards } => Ok(tp2::RoutedWave::exl3_device_bytes(package, capacity, cards)?[1]),
        }
    }
    pub fn shared_ffn_bytes(&self, capacity: u32) -> Result<usize> {
        match self.dense { Some(dense) => dense.shared_ffn_bytes(capacity), None => DsparkSharedFfn::device_bytes(self.library, capacity) }
    }
    pub fn attention_wave_bytes(&self, requests: u32) -> Result<usize> {
        match self.dense {
            Some(dense) => dense.attention_wave_bytes(requests, self.width),
            None => DsparkAttentionWave::device_bytes_with_width(self.library, requests, self.width),
        }
    }
    pub fn projection_bytes(&self, kind: ProjectionKind, capacity: u32) -> Result<usize> {
        match self.dense { Some(dense) => dense.projection_bytes(kind, capacity, false), None => DsparkProjection::device_bytes(self.library, kind, capacity) }
    }
    /// [`Self::projection_bytes`] of a projection that reads its producer's buffer.
    pub fn external_projection_bytes(&self, kind: ProjectionKind, capacity: u32) -> Result<usize> {
        match self.dense {
            Some(dense) => dense.projection_bytes(kind, capacity, true),
            None => DsparkProjection::external_input_bytes(self.library, kind, capacity),
        }
    }
    pub fn attention_output_bytes(&self, capacity: u32) -> Result<usize> {
        match self.dense { Some(dense) => dense.attention_output_bytes(capacity), None => DsparkAttentionOutput::device_bytes(self.library, capacity) }
    }
    /// The scratch all EXL3 matrices of a lane's three stages share; FP8 kernels own theirs.
    fn chain_scratch_bytes(&self, capacity: u32) -> Result<usize> {
        self.dense.map_or(Ok(0), |dense| dense.chain_scratch_bytes(self.library, capacity))
    }
    pub fn main_context_bytes(&self, rows: Rows) -> Result<usize> {
        match self.dense { Some(dense) => dense.main_context_bytes(self.library, rows),
            None => DsparkMainContext::device_bytes(self.library, rows.decode.max(rows.prefill) as u32) }
    }
    /// The scratch each vocabulary half binds for a distributed lane's `rows`.
    pub fn head_scratch_bytes(&self, rows: usize, split: usize) -> Result<[usize; 2]> {
        let Some(head) = self.head else { return DistributedDsparkTerminal::head_scratch_bytes(self.library, rows, split) };
        ensure!(split == 64640, "EXL3 vocabulary splits into equal halves");
        head.half_scratch(self.library, rows)
    }
    pub fn ffn_bytes(&self, capacity: u32) -> Result<usize> {
        [HcSublayer::device_bytes(capacity as usize)?, DsparkRouter::device_bytes(capacity as usize)?,
            self.shared_ffn_bytes(capacity)?].into_iter()
            .try_fold(self.expert_bytes(capacity)?, |bytes, next| bytes.checked_add(next)
                .context("dSpark FFN combined budget overflow"))
    }
    pub fn stage_bytes(&self, requests: u32) -> Result<usize> {
        let capacity = DsparkAttentionWave::projection_capacity_with_width(requests, self.width)?;
        let attention = self.attention_wave_bytes(requests)?;
        self.ffn_bytes(capacity)?
            .checked_add(HcSublayer::device_bytes(capacity as usize)?)
            .and_then(|v| v.checked_add(attention))
            .context("dSpark combined stage budget overflow")
    }
    pub fn chain_bytes(&self, requests: u32) -> Result<usize> {
        let capacity = DsparkAttentionWave::projection_capacity_with_width(requests, self.width)?;
        let shared = self.chain_scratch_bytes(capacity)?;
        self.stage_bytes(requests)?.checked_mul(3)
            .and_then(|bytes| bytes.checked_add(requests as usize * 4))
            .and_then(|bytes| bytes.checked_add(shared))
            .context("dSpark chain budget overflow")
    }
    pub fn peer_chain_bytes(&self, requests: u32) -> Result<usize> {
        if let DraftExpertKind::Full | DraftExpertKind::Exl3 { cards: 1, .. } = self.experts { return Ok(0); }
        let capacity = DsparkAttentionWave::projection_capacity_with_width(requests, self.width)?;
        let peer = match self.experts {
            DraftExpertKind::Full => 0,
            DraftExpertKind::Tp2 => tp2::RoutedWave::device_bytes(self.library, capacity)?[0],
            DraftExpertKind::Exl3 { package, cards } => tp2::RoutedWave::exl3_device_bytes(package, capacity, cards)?[0],
        };
        peer.checked_mul(3).context("draft TP2 peer chain overflow")
    }
}

pub struct DsparkWeights<'library> {
    library: &'library NativeLibrary,
    standalone: std::rc::Rc<crate::shared::memory::StandaloneStream<'library>>,
    draft_width: usize,
    experts: ExpertStages<'library>,
    auxiliary: NativeRtxTensors<'library>,
    budget: DsparkBudget,
    /// Packed FP8 scales; empty when the dense matrices are EXL3 (`trellis`).
    shared_scales: Vec<crate::shared::memory::DeviceAllocation<'library>>,
    grouped_output_scales: Vec<crate::shared::memory::DeviceAllocation<'library>>,
    projection_scales: Vec<crate::shared::memory::DeviceAllocation<'library>>,
    trellis: Option<DsparkDenseTrellisWeights<'library>>,
    dense: Option<DenseLayouts>,
    head: Option<HeadLayouts>,
}
pub struct PreparedDspark<'a> {
    library: &'a NativeLibrary,
    draft_width: usize,
    auxiliary: NativeRtxTensors<'a>,
    budget: DsparkBudget,
    shared_scales: Vec<crate::shared::memory::DeviceAllocation<'a>>,
    grouped_output_scales: Vec<crate::shared::memory::DeviceAllocation<'a>>,
    projection_scales: Vec<crate::shared::memory::DeviceAllocation<'a>>,
    trellis: Option<DsparkDenseTrellisWeights<'a>>,
    dense: Option<DenseLayouts>,
    head: Option<HeadLayouts>,
}

/// The draft lanes a request limit runs on and each lane's member limit: the
/// resolved decode lanes (`lanes`), one lane at a single request. Every V4.1
/// draft owner (inventory, loader, runtime) sizes its chains with this.
pub fn draft_lanes(requests: u32, lanes: u8) -> Result<(u32, u32)> {
    ensure!((1..=cuteafd_core::V41_MAX_REQUESTS as u32).contains(&requests), "invalid draft request limit");
    ensure!(matches!(lanes, 1 | 2), "V4.1 drafts on one or two decode lanes");
    let lanes = if requests == 1 { 1 } else { u32::from(lanes) };
    let members = cuteafd_core::v41_draft_members(requests.div_ceil(lanes) as usize, cuteafd_core::MAX_DSPARK_PROPOSALS) as u32;
    Ok((lanes, members))
}

impl<'a> PreparedDspark<'a> {
    fn finish(self, experts: ExpertStages<'a>) -> DsparkWeights<'a> {
        DsparkWeights { standalone: std::rc::Rc::new(crate::shared::memory::StandaloneStream::new(
            crate::shared::memory::device::Device { library: self.library, id: self.auxiliary.get("mtp.0.main_norm.weight").expect("validated draft main norm").device_id })),
            library: self.library, draft_width: self.draft_width, auxiliary: self.auxiliary,
            budget: self.budget, shared_scales: self.shared_scales, grouped_output_scales: self.grouped_output_scales,
            projection_scales: self.projection_scales, trellis: self.trellis, dense: self.dense, head: self.head, experts }
    }
    pub fn expert_resident_bytes(&self) -> usize { self.budget.expert_resident_bytes }
    pub fn install(self, stages: [Vec<ExpertWeights<'a>>; 2]) -> Result<DsparkWeights<'a>> {
        let devices = [crate::shared::memory::device::Device { library: self.library, id: 0 },
            crate::shared::memory::device::Device { library: self.library, id: 1 }];
        let pair = tp2::Weights::from_push(devices, stages, [self.budget.expert_resident_bytes; 2], tp2::LAYOUT)?;
        Ok(self.finish(ExpertStages::Tp2(pair)))
    }
}

impl<'library> DsparkWeights<'library> {
    fn full_expert(&self, stage: usize) -> Option<&ExpertWeights<'library>> {
        match &self.experts { ExpertStages::Full(weights) => weights.get(stage), ExpertStages::Tp2(_) | ExpertStages::Exl3(_) => None }
    }
    /// The weight-free sizing view of these loaded weights.
    pub fn shape(&self) -> DsparkShape<'_> {
        DsparkShape { library: self.library, width: self.draft_width, experts: match &self.experts {
            ExpertStages::Tp2(_) => DraftExpertKind::Tp2,
            ExpertStages::Full(_) => DraftExpertKind::Full,
            ExpertStages::Exl3(experts) => DraftExpertKind::Exl3 { package: experts.package(), cards: experts.cards() },
        }, dense: self.dense.as_ref(), head: self.head.as_ref() }
    }
    fn expert_bytes(&self, capacity: u32) -> Result<usize> { self.shape().expert_bytes(capacity) }
    fn expert_wave(&self, stage: usize, capacity: u32) -> Result<DraftExperts<'_, 'library>> {
        ensure!(stage < 3, "invalid dSpark expert stage");
        match &self.experts {
            ExpertStages::Tp2(weights) => Ok(DraftExperts::Routed(tp2::RoutedWave::new(self,weights.clone(),stage,capacity)?)),
            ExpertStages::Full(weights) => Ok(DraftExperts::Full(weights[stage].execution_external(capacity, capacity, self.expert_bytes(capacity)?)?)),
            ExpertStages::Exl3(experts) => Ok(DraftExperts::Routed(tp2::RoutedWave::new_exl3(self,experts,stage,capacity)?)),
        }
    }
    pub fn peer_chain_bytes(&self,requests:u32)->Result<usize> { self.shape().peer_chain_bytes(requests) }
    pub fn draft_width(&self) -> usize { self.draft_width }
    fn auxiliary_names(catalog: &OfficialV41Catalog) -> Vec<String> {
        catalog
            .tensors()
            .iter()
            .map(|tensor| &tensor.metadata.name)
            .filter(|name| name.starts_with("mtp.") && !name.contains(".ffn.experts.")
                && !catalog.exl3_core().contains_key(cuteafd_loader_placement::plan::format::split_stem(name).0))
            .cloned()
            .collect()
    }
    pub fn plan(
        library: &NativeLibrary,
        catalog: &OfficialV41Catalog,
        capacity: u32,
    ) -> Result<DsparkBudget> {
        Self::plan_with_width(library, catalog, capacity, 5, false)
    }
    /// The drafter GPU's owners. Native plans always size whole experts here and
    /// `tp2_experts` callers replace them; EXL3 plans size this GPU's own shard.
    fn plan_with_width(library: &NativeLibrary, catalog: &OfficialV41Catalog,
        capacity: u32, width: usize, tp2_experts: bool) -> Result<DsparkBudget> {
        ensure!(matches!(width, 5 | 7), "draft width must be five or seven");
        let package = draft_package(library, catalog, tp2_experts)?;
        let experts = DraftExpertKind::select(&package, package.is_some() && tp2_experts);
        let (mut expert_resident_bytes, mut load_staging_bytes) = (0usize, 0usize);
        if let DraftExpertKind::Exl3 { cards, .. } = experts {
            (expert_resident_bytes, load_staging_bytes) =
                tp2::Exl3Experts::residency(catalog, library.cuda_get_device()?, cards, cards - 1)?;
        } else {
            for stage in 0..3 {
                let budget = ExpertWeights::plan(library, catalog, ExpertLayer::Dspark { stage })?;
                expert_resident_bytes = expert_resident_bytes
                    .checked_add(budget.resident_bytes)
                    .context("dSpark expert residency overflow")?;
                load_staging_bytes = load_staging_bytes.max(budget.device_staging_bytes);
            }
        }
        let padding = cuteafd_loader_deepseek::placement::families::deepseek_v41::weight_layout::draft_layout(catalog)?.padding_bytes();
        let auxiliary_resident_bytes = NativeRtxTensors::plan(catalog, &Self::auxiliary_names(catalog))?
            .checked_add(padding).context("dSpark arena padding overflow")?;
        let dense = DenseLayouts::of(catalog)?;
        let shape = DsparkShape { library, width, experts, dense: dense.as_ref(), head: None };
        let execution_bytes_per_wave = shape.expert_bytes(capacity)?
            .checked_mul(3)
            .context("dSpark stage workspace overflow")?;
        // EXL3 matrices live in the dense arena unpacked: no FP8 scales beside them.
        let (dense_resident, scale_bytes, projection_bytes_per_wave, main_context_additional_bytes_per_wave,
            attention_output_additional_bytes_per_wave) = match &dense {
            Some(dense) => (dense.resident_bytes, [0; 3], dense.projection_wave_bytes(library, capacity)?,
                dense.main_context_bytes(library, owner_rows(capacity as usize, Step::Decode))? - dense.projection_bytes(ProjectionKind::Main, capacity, false)?,
                3 * (dense.attention_output_bytes(capacity)? - dense.projection_bytes(ProjectionKind::OutputB(0), capacity, false)?)),
            None => (0, [shared::packed_scale_bytes(library)?, projection::packed_bytes(library)?, 3 * 1048576],
                projection::wave_bytes(library, capacity)?, DsparkMainContext::additional_bytes(library, capacity)?,
                DsparkAttentionOutput::additional_bytes(library, capacity)? * 3),
        };
        let auxiliary_resident_bytes = auxiliary_resident_bytes.checked_add(dense_resident)
            .context("dSpark EXL3 residency overflow")?;
        Ok(DsparkBudget {
            expert_resident_bytes,
            auxiliary_resident_bytes,
            shared_packed_scale_bytes: scale_bytes[0],
            projection_packed_scale_bytes: scale_bytes[1],
            grouped_output_resident_bytes: scale_bytes[2],
            projection_bytes_per_wave,
            draft_token_bytes_per_wave: cuteafd_core::V41_MAX_DRAFT_MEMBERS * 4,
            main_context_additional_bytes_per_wave,
            attention_output_additional_bytes_per_wave,
            attention_wave_additional_bytes_per_wave: DsparkAttentionWave::additional_bytes(capacity)? * 3,
            shared_execution_bytes_per_wave: shape.shared_ffn_bytes(capacity)? * 3,
            load_staging_bytes,
            window_cache_bytes: DsparkWindow::device_bytes(cuteafd_core::V41_MAX_REQUESTS, 4096)? * 3,
            execution_bytes_per_wave,
            router_bytes_per_wave: DsparkRouter::device_bytes(capacity as usize)? * 3,
            hc_bytes_per_wave: HcSublayer::device_bytes(capacity as usize)?
                .checked_mul(6)
                .context("mHC wave budget overflow")?,
            confidence_bytes_per_wave: DsparkConfidence::device_bytes((capacity as usize).max(cuteafd_core::V41_MAX_DRAFT_MEMBERS * width))?,
            markov_bytes_per_wave: DsparkMarkov::device_bytes(cuteafd_core::V41_MAX_DRAFT_MEMBERS)?,
            terminal_additional_bytes_per_wave: DsparkTerminal::additional_bytes_with_width(cuteafd_core::V41_MAX_DRAFT_MEMBERS, width)?,
        })
    }
    /// Single-RTX `serving_bytes` as a drafter inventory: weights, the
    /// request lanes, main contexts and windows as one exact named owner, and
    /// the loader's load phase. Marks are 0; the caller fills `marks`.
    /// The EXL3 stages share one weight arena; native ones each load their own.
    fn expert_arenas(catalog: &OfficialV41Catalog) -> u64 { if catalog.exl3().is_some() { 1 } else { 3 } }
    pub fn single_inventory(library: &NativeLibrary, catalog: &OfficialV41Catalog,
        context_capacity: u32, decode_rows: u32, requests: u32, lanes: u8, width: usize)
        -> Result<cuteafd_loader_deepseek::placement::families::deepseek_v41::DraftInventory> {
        use cuteafd_core::memory_layout::{Basis, Category};
        let (resident, runtime, staging) = Self::serving_bytes(library, catalog, context_capacity, decode_rows, requests, lanes, width)?;
        // `load_serving_with_width` plans at the full request batch; its check is weights-only.
        let capacity = DsparkAttentionWave::projection_capacity_with_width(draft_lanes(requests, lanes)?.1, width)?;
        let budget = Self::plan_with_width(library, catalog, capacity, width, false)?;
        let peak = budget.load_bound()?;
        Ok(cuteafd_loader_deepseek::placement::families::deepseek_v41::DraftInventory {
            resident: resident as u64,
            runtime: vec![cuteafd_loader_placement::placement::Demand::new(0, Category::Drafter, "dSpark lanes/windows",
                runtime as u64, Basis::Exact)],
            expert_arenas: Self::expert_arenas(catalog), marks: 0, peer_half: 0, staging: [staging as u64, 0],
            loading_experts: [budget.expert_resident_bytes as u64, 0], loader_peak: [peak as u64, 0],
            dense: Some(cuteafd_loader_deepseek::placement::families::deepseek_v41::weight_layout::draft_layout(catalog)?) })
    }

    /// Every owner the distributed (two-RTX) drafter retains, before any
    /// payload is read: weights, the GPU0 TP2 expert half, lane chains and
    /// terminals, main contexts, windows and prefix draft marks. These are
    /// exactly what `load_serving*` and `DraftRuntime::with_distributed_requests`
    /// later allocate; the admission solver places them as one drafter Movable.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn distributed_inventory(library: &NativeLibrary, catalog: &OfficialV41Catalog,
        context_capacity: u32, decode_rows: u32, requests: u32, lanes: u8, width: usize, tp2_experts: bool,
        split: usize, mark_bytes: usize)
        -> Result<cuteafd_loader_deepseek::placement::families::deepseek_v41::DraftInventory> {
        use cuteafd_core::memory_layout::{Basis, Category};
        use cuteafd_loader_placement::placement::Demand;
        let (lanes, lane_requests) = draft_lanes(requests, lanes)?;
        let capacity = DsparkAttentionWave::projection_capacity_with_width(lane_requests, width)?;
        let package = draft_package(library, catalog, tp2_experts)?;
        let experts = DraftExpertKind::select(&package, tp2_experts);
        let (dense, head) = (DenseLayouts::of(catalog)?, HeadLayouts::of(catalog)?);
        let shape = DsparkShape { library, width, experts, dense: dense.as_ref(), head: head.as_ref() };
        let budget = Self::plan_with_width(library, catalog, capacity, width, tp2_experts)?;
        // Weights on GPU1 (auxiliary, packed scales, grouped outputs, experts or
        // their GPU1 half) and, under TP2, the GPU0 half.
        // The loaders' exact weights-only load bound (`DsparkBudget::load_bound`).
        let (resident, peer_half, staging, loading_experts, loader_peak) = if tp2_experts {
            let (half, stage) = Self::expert_halves(library, catalog)?;
            let mut root = budget;
            root.expert_resident_bytes = half[1];
            root.load_staging_bytes = root.load_staging_bytes.max(stage[1]);
            let peer = half[0].checked_add(stage[0]).context("draft TP2 peer budget overflow")?;
            let resident = budget.resident_bytes()? - budget.expert_resident_bytes + half[1];
            (resident, half[0], [root.load_staging_bytes, stage[0]], [half[1], half[0]],
                [root.load_bound()?, peer])
        } else {
            (budget.resident_bytes()?, 0, [budget.load_staging_bytes, 0], [budget.expert_resident_bytes, 0],
                [budget.load_bound()?, 0])
        };
        // Lane chains and terminals per GPU, as DistributedDsparkChain::device_bytes.
        let mut lane = DistributedDsparkTerminal::device_bytes_with_width(lane_requests as usize, split, width)?;
        // The terminal binds each vocabulary shard's head-copy scratch after construction.
        for (bytes, scratch) in lane.iter_mut().zip(shape.head_scratch_bytes(lane_requests as usize * width, split)?) {
            *bytes = bytes.checked_add(scratch).context("draft head scratch overflow")?;
        }
        lane[0] = lane[0].checked_add(shape.peer_chain_bytes(lane_requests)?).context("draft peer lane overflow")?;
        lane[1] = lane[1].checked_add(shape.chain_bytes(lane_requests)?).context("draft lane overflow")?;
        let main = main_context_rows(context_capacity, decode_rows, lanes as usize).into_iter().try_fold(0usize, |sum, rows|
            sum.checked_add(shape.main_context_bytes(rows)?).context("draft main overflow"))?;
        let windows = DsparkWindow::device_bytes(requests as usize, context_capacity)?.checked_mul(3)
            .context("draft windows overflow")?;
        let demand = |gpu, group, bytes: usize| Demand::new(gpu, Category::Drafter, group, bytes as u64, Basis::Exact);
        let runtime = vec![demand(0, "dSpark request lanes", lane[0] * lanes as usize),
            demand(1, "dSpark request lanes", lane[1] * lanes as usize),
            demand(1, "dSpark main context", main), demand(1, "dSpark windows", windows)];
        Ok(cuteafd_loader_deepseek::placement::families::deepseek_v41::DraftInventory {
            resident: resident as u64, runtime: runtime.into_iter().filter(|d| d.bytes > 0).collect(),
            expert_arenas: Self::expert_arenas(catalog), marks: mark_bytes as u64, peer_half: peer_half as u64, staging: staging.map(|b| b as u64),
            loading_experts: loading_experts.map(|b| b as u64), loader_peak: loader_peak.map(|b| b as u64),
            dense: Some(cuteafd_loader_deepseek::placement::families::deepseek_v41::weight_layout::draft_layout(catalog)?) })
    }

    /// Exact single-coordinator serving owners, before reading any payload.
    pub fn serving_bytes(library: &NativeLibrary, catalog: &OfficialV41Catalog,
        context_capacity: u32, decode_rows: u32, requests: u32, lanes: u8, width: usize) -> Result<(usize, usize, usize)> {
        let (lanes, members) = draft_lanes(requests, lanes)?;
        let capacity = DsparkAttentionWave::projection_capacity_with_width(members, width)?;
        let budget = Self::plan_with_width(library, catalog, capacity, width, false)?;
        let (dense, head) = (DenseLayouts::of(catalog)?, HeadLayouts::of(catalog)?);
        let package = draft_package(library, catalog, false)?;
        let shape = DsparkShape { library, width, experts: DraftExpertKind::select(&package, false), dense: dense.as_ref(),
            head: head.as_ref() };
        let chain = [budget.execution_bytes_per_wave, budget.shared_execution_bytes_per_wave,
            budget.router_bytes_per_wave, budget.hc_bytes_per_wave,
            shape.attention_wave_bytes(members)?.checked_mul(3).context("draft attention overflow")?,
            shape.chain_scratch_bytes(capacity)?, members as usize * 4, DsparkTerminal::device_bytes_with_width(members as usize, width)?]
            .into_iter().try_fold(0usize, |n, b| n.checked_add(b).context("draft chain overflow"))?;
        let head_scratch = if let Some(head) = &head { head.whole_scratch(library, members as usize * width)? }
            else { match crate::families::deepseek_v41::v41_tensors::fp8_head() {
            crate::families::deepseek_v41::v41_tensors::Fp8Head::Off => 0,
            crate::families::deepseek_v41::v41_tensors::Fp8Head::Packed =>
                library.packed_head_workspace(members as usize * width, 5120, 129280)?.max(256),
            _ => library.fp8_w8a16_workspace(members as usize * width, 5120, 129280)?.max(256),
        } };
        let mut runtime = chain.checked_add(head_scratch).and_then(|n| n.checked_mul(lanes as usize)).context("draft lanes overflow")?;
        for rows in main_context_rows(context_capacity, decode_rows, lanes as usize) {
            runtime = runtime.checked_add(shape.main_context_bytes(rows)?).context("draft main overflow")?;
        }
        runtime = runtime.checked_add(DsparkWindow::device_bytes(requests as usize, context_capacity)? * 3)
            .context("draft windows overflow")?;
        Ok((budget.resident_bytes()?, runtime, budget.load_staging_bytes))
    }

    /// Serving retains a large target-context projection buffer, but expert
    /// execution only needs the bounded speculative request batch. Reserve the
    /// full context owner in addition to the conservative draft-wave plan before
    /// loading weights; never size expert scratch from prefill capacity.
    pub fn load_serving(
        library: &'library NativeLibrary,
        catalog: &OfficialV41Catalog,
        context_capacity: u32,
        requests: u32,
        device_budget: usize,
        pinned_staging_bytes: usize,
    ) -> Result<Self> {
        Self::load_serving_with_width(library, catalog, context_capacity, requests, 2,
            device_budget, pinned_staging_bytes, 5)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn load_serving_with_width(library: &'library NativeLibrary, catalog: &OfficialV41Catalog,
        context_capacity: u32, requests: u32, lanes: u8, device_budget: usize,
        pinned_staging_bytes: usize, width: usize) -> Result<Self> {
        Self::load_serving_with_programs(library, catalog, context_capacity, requests, lanes, device_budget,
            pinned_staging_bytes, width, None)
    }
    /// [`Self::load_serving_with_width`] of any checkpoint: `programs` runs the dense matrices
    /// of one that stores them as EXL3.
    #[allow(clippy::too_many_arguments)]
    pub fn load_serving_with_programs(library: &'library NativeLibrary, catalog: &OfficialV41Catalog,
        context_capacity: u32, requests: u32, lanes: u8, device_budget: usize, pinned_staging_bytes: usize,
        width: usize, programs: Option<&'library Programs<'library>>) -> Result<Self> {
        // The main context is a draft-runtime owner, allocated later from its own budget.
        let _ = context_capacity;
        let draft_capacity = DsparkAttentionWave::projection_capacity_with_width(draft_lanes(requests, lanes)?.1, width)?;
        Self::load_with_experts(library, catalog, draft_capacity, 1, device_budget, pinned_staging_bytes, width, None, programs)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_serving_tp2(library:&'library NativeLibrary,catalog:&OfficialV41Catalog,
        context_capacity:u32,requests:u32,lanes:u8,budgets:[usize;2],pinned_staging_bytes:usize,width:usize)->Result<Self> {
        Self::load_serving_tp2_with_programs(library,catalog,context_capacity,requests,lanes,budgets,pinned_staging_bytes,width,None)
    }
    /// [`Self::load_serving_tp2`] of any checkpoint, as [`Self::load_serving_with_programs`].
    #[allow(clippy::too_many_arguments)]
    pub fn load_serving_tp2_with_programs(library:&'library NativeLibrary,catalog:&OfficialV41Catalog,
        context_capacity:u32,requests:u32,lanes:u8,budgets:[usize;2],pinned_staging_bytes:usize,width:usize,
        programs:Option<&'library Programs<'library>>)->Result<Self> {
        let _ = context_capacity;
        let capacity=DsparkAttentionWave::projection_capacity_with_width(draft_lanes(requests, lanes)?.1,width)?;
        Self::load_tp2(library,catalog,capacity,2,budgets,pinned_staging_bytes,width,programs)
    }

    /// Native routed-expert TP2; attention/shared/projections stay on RTX1.
    /// Both ranks are admitted before loading any checkpoint payload.
    pub fn load_tp2_with_width(library:&'library NativeLibrary,catalog:&OfficialV41Catalog,
        capacity:u32,waves:usize,budgets:[usize;2],pinned_staging_bytes:usize,width:usize)->Result<Self> {
        Self::load_tp2(library,catalog,capacity,waves,budgets,pinned_staging_bytes,width,None)
    }
    #[allow(clippy::too_many_arguments)]
    fn load_tp2(library:&'library NativeLibrary,catalog:&OfficialV41Catalog,capacity:u32,waves:usize,budgets:[usize;2],
        pinned_staging_bytes:usize,width:usize,programs:Option<&'library Programs<'library>>)->Result<Self> {
        let (budget, _) = Self::tp2_budget(library, catalog, capacity, budgets, width)?;
        let devices = [crate::shared::memory::device::Device { library, id: 0 },
            crate::shared::memory::device::Device { library, id: 1 }];
        let experts = match draft_package(library, catalog, true)? {
            Some(package) => ExpertStages::Exl3(tp2::Exl3Experts::load(&devices, catalog, &package, capacity)?),
            None => ExpertStages::Tp2(tp2::Weights::load_pair(devices,catalog,budgets,tp2::LAYOUT)?),
        };
        Self::load_with_experts(library,catalog,capacity,waves,budgets[1],pinned_staging_bytes,width,Some((experts,budget)),programs)
    }

    /// Resident bytes and largest transient staging of each GPU's expert half.
    fn expert_halves(library: &NativeLibrary, catalog: &OfficialV41Catalog) -> Result<([usize; 2], [usize; 2])> {
        let (mut resident, mut staging) = ([0usize; 2], [0usize; 2]);
        for rank in 0..2 {
            let device = crate::shared::memory::device::Device { library, id: rank as i32 };
            if catalog.exl3().is_some() {
                (resident[rank], staging[rank]) = tp2::Exl3Experts::residency(catalog, device.id, 2, rank)?;
                continue;
            }
            for stage in 0..3 {
                let plan = device.run(|| ExpertWeights::plan(library, catalog, ExpertLayer::DsparkTp2 { stage, rank }))?;
                resident[rank] = resident[rank].checked_add(plan.resident_bytes).context("draft TP2 residency overflow")?;
                staging[rank] = staging[rank].max(plan.device_staging_bytes);
            }
        }
        Ok((resident, staging))
    }

    fn tp2_budget(library: &NativeLibrary, catalog: &OfficialV41Catalog, capacity: u32,
        budgets: [usize; 2], width: usize) -> Result<(DsparkBudget, [usize; 2])> {
        ensure!(library.cuda_get_device()?==1,"TP2 dSpark transformer belongs on RTX1");
        let mut budget=Self::plan_with_width(library,catalog,capacity,width,true)?;
        let (resident,staging)=Self::expert_halves(library,catalog)?;
        budget.expert_resident_bytes=resident[1];
        budget.load_staging_bytes=budget.load_staging_bytes.max(staging[1]);
        if catalog.exl3().is_none() {
            budget.execution_bytes_per_wave=tp2::RoutedWave::device_bytes(library,capacity)?[1]
                .checked_mul(3).context("draft TP2 workspace overflow")?;
        }

        let root_peak=budget.load_bound()?;
        let peer_peak=resident[0].checked_add(staging[0]).context("draft TP2 peer budget overflow")?;
        ensure!(peer_peak<=budgets[0] && root_peak<=budgets[1],
            "draft TP2 needs GPU0/GPU1 bytes {peer_peak}/{root_peak}, budgets are {}/{}",budgets[0],budgets[1]);
        Ok((budget, resident))
    }

    /// Record only auxiliary tensors before push. Expert views are installed
    /// from the committed mixed backbone/draft arena, never recorded as dense.
    pub fn prepare_serving_tp2(library: &'library NativeLibrary, catalog: &OfficialV41Catalog,
        requests: u32, lanes: u8, budgets: [usize; 2], pinned_staging_bytes: usize, width: usize)
        -> Result<PreparedDspark<'library>> {
        ensure!(catalog.exl3().is_none(), "pushed draft halves are native MXFP4; EXL3 drafters load from the checkpoint");
        let capacity = DsparkAttentionWave::projection_capacity_with_width(draft_lanes(requests, lanes)?.1, width)?;
        let (budget, resident) = Self::tp2_budget(library, catalog, capacity, budgets, width)?;
        Self::prepare_auxiliary(library, catalog, budgets[1], pinned_staging_bytes, width, budget, resident[1], None)
    }

    /// Admit all three stages and the requested expert wave workspaces before
    /// reading payloads; this does not allocate the wave workspaces themselves.
    pub fn load(
        library: &'library NativeLibrary,
        catalog: &OfficialV41Catalog,
        capacity: u32,
        waves: usize,
        device_budget: usize,
        pinned_staging_bytes: usize,
    ) -> Result<Self> {
        Self::load_with_width(library, catalog, capacity, waves, device_budget, pinned_staging_bytes, 5)
    }
    fn load_with_width(library: &'library NativeLibrary, catalog: &OfficialV41Catalog,
        capacity: u32, waves: usize, device_budget: usize, pinned_staging_bytes: usize,
        width: usize) -> Result<Self> {
        Self::load_with_experts(library,catalog,capacity,waves,device_budget,pinned_staging_bytes,width,None,None)
    }
    #[allow(clippy::too_many_arguments)]
    fn load_with_experts(library: &'library NativeLibrary, catalog: &OfficialV41Catalog,
        capacity:u32,waves:usize,device_budget:usize,pinned_staging_bytes:usize,width:usize,
        loaded:Option<(ExpertStages<'library>,DsparkBudget)>,programs:Option<&'library Programs<'library>>)->Result<Self> {
        ensure!(programs.is_some() || !DsparkDenseTrellisWeights::is_exl3(catalog),
            "the drafter's EXL3 dense matrices need the installed dense-trellis programs");
        let budget = if let Some((_,budget))=&loaded {*budget} else {Self::plan_with_width(library, catalog, capacity, width, false)?};
        let _ = waves;
        ensure!(
            budget.load_bound()? <= device_budget,
            "dSpark weights need {} device bytes while loading, budget is {device_budget}", budget.load_bound()?
        );
        ensure!(
            (1..=64 * 1024 * 1024).contains(&pinned_staging_bytes),
            "dSpark auxiliary pinned staging must be 1 byte through 64 MiB"
        );
        let mut resident = 0usize;
        let experts = if let Some((experts,_))=loaded {
            resident=match &experts { ExpertStages::Tp2(weights) => weights[1].resident_bytes(), _ => budget.expert_resident_bytes };
            experts
        } else if let Some(package) = draft_package(library, catalog, false)? {
            resident=budget.expert_resident_bytes;
            let device = crate::shared::memory::device::Device { library, id: library.cuda_get_device()? };
            ExpertStages::Exl3(tp2::Exl3Experts::load(&[device], catalog, &package, capacity)?)
        } else {
            let mut weights = Vec::with_capacity(3);
            for stage in 0..3 {
                let weight = ExpertWeights::load(library, catalog, ExpertLayer::Dspark { stage },
                    device_budget.checked_sub(resident).context("dSpark remaining budget underflow")?)?;
                resident = resident.checked_add(weight.budget().resident_bytes).context("dSpark residency overflow")?;
                weights.push(weight);
            }
            ExpertStages::Full(weights.try_into().ok().context("dSpark requires three stages")?)
        };
        Self::prepare_auxiliary(library, catalog, device_budget, pinned_staging_bytes, width, budget, resident, programs)
            .map(|prepared| prepared.finish(experts))
    }
    #[allow(clippy::too_many_arguments)]
    fn prepare_auxiliary(library: &'library NativeLibrary, catalog: &OfficialV41Catalog,
        device_budget: usize, pinned_staging_bytes: usize, width: usize, budget: DsparkBudget,
        resident: usize, programs: Option<&'library Programs<'library>>) -> Result<PreparedDspark<'library>> {
        ensure!(budget.load_bound()? <= device_budget, "dSpark auxiliary preparation exceeds load admission");
        ensure!((1..=64 * 1024 * 1024).contains(&pinned_staging_bytes), "invalid dSpark auxiliary staging");
        let layout = cuteafd_loader_deepseek::placement::families::deepseek_v41::weight_layout::draft_layout(catalog)?;
        ensure!(layout.bytes() <= device_budget.checked_sub(resident).context("dSpark auxiliary budget underflow")?,
            "dSpark dense arena exceeds remaining admission");
        let arena = crate::shared::memory::weight_arena::DeviceWeightArena::new(
            crate::shared::memory::device::Device { library, id: library.cuda_get_device()? }, layout, ArenaTag::drafter_weights("v41/dspark"))?;
        let auxiliary = NativeRtxTensors::load_in(
            library, catalog, &Self::auxiliary_names(catalog),
            budget.auxiliary_resident_bytes, pinned_staging_bytes, Some(&arena),
        )?;
        let (dense, head) = (DenseLayouts::of(catalog)?, HeadLayouts::of(catalog)?);
        let (mut shared_scales, mut projection_scales, mut grouped_output_scales) = (Vec::new(), Vec::new(), Vec::new());
        let trellis = if dense.is_some() {
            let device = crate::shared::memory::device::Device { library, id: library.cuda_get_device()? };
            Some(DsparkDenseTrellisWeights::load_in(device, programs.context("EXL3 dSpark programs")?, catalog, Some(&arena))?)
        } else {
            shared_scales.extend(shared::pack_scales(library, &auxiliary, &arena)?);
            projection_scales.extend(projection::pack_scales(library, &auxiliary, &arena)?);
            grouped_output_scales.extend(attention_output::pack_grouped_scales(library, &auxiliary, &arena)?);
            None
        };
        crate::families::deepseek_v41::weight_layout::probe_weights(library,
            &[library.cuda_get_device()?], "v41/dspark-dense-loaded", |inventory| {
                auxiliary.inventory(inventory)?;
                if let Some(trellis) = &trellis { trellis.inventory(inventory)?; }
                for (index, scales) in shared_scales.iter().enumerate() {
                    scales.inventory(inventory, &format!("dspark.shared_scales.{index}"))?;
                }
                for (index, scales) in projection_scales.iter().enumerate() {
                    scales.inventory(inventory, &format!("dspark.projection_scales.{index}"))?;
                }
                for (index, scales) in grouped_output_scales.iter().enumerate() {
                    scales.inventory(inventory, &format!("dspark.grouped_scales.{index}"))?;
                }
                Ok(())
            })?;
        Ok(PreparedDspark {
            library,
            draft_width: width,
            grouped_output_scales,
            shared_scales,
            projection_scales,
            trellis, dense, head,
            auxiliary,
            budget,
        })
    }
    /// Three independent committed windows, shared across alternating waves.
    /// Each admits the global request ceiling and a total of 4096 source KV rows per batch.
    pub fn windows(&self, budget: usize) -> Result<[DsparkWindow<'library>; 3]> {
        let per_stage = DsparkWindow::device_bytes(cuteafd_core::V41_MAX_REQUESTS, 4096)?;
        ensure!(
            per_stage * 3 <= budget,
            "dSpark windows exceed device budget"
        );
        let library = self.library;
        Ok([
            DsparkWindow::new(library, cuteafd_core::V41_MAX_REQUESTS, 4096, per_stage)?,
            DsparkWindow::new(library, cuteafd_core::V41_MAX_REQUESTS, 4096, per_stage)?,
            DsparkWindow::new(library, cuteafd_core::V41_MAX_REQUESTS, 4096, per_stage)?,
        ])
    }
    pub fn budget(&self) -> DsparkBudget {
        self.budget
    }

    /// Includes stage-zero target projection, all attention/shared FFN/router/mHC
    /// tensors and the final Markov/confidence heads in native representations.
    pub fn tensor(&self, name: &str) -> Result<CuteafdDeviceBuffer> {
        self.auxiliary.get(name)
    }

}

impl DsparkWeights<'_> {
    /// Frees the experts' raw scale images kept for recorded plane packs.
    pub fn release_raw_scales(&self) {
        if let ExpertStages::Full(stages) = &self.experts {
            for stage in stages { stage.release_raw_scales(); }
        }
    }
}

#[cfg(test)]
impl<'a> DsparkWeights<'a> {
    /// Without the routed experts, for tests that draft by other means: what reads the target's rows is all there.
    pub fn load_without_experts(library: &'a NativeLibrary, catalog: &OfficialV41Catalog, staging: usize) -> Result<Self> {
        let padding = cuteafd_loader_deepseek::placement::families::deepseek_v41::weight_layout::draft_layout(catalog)?.padding_bytes();
        let budget = DsparkBudget {
            auxiliary_resident_bytes: NativeRtxTensors::plan(catalog, &Self::auxiliary_names(catalog))? + padding, ..Default::default() };
        Ok(Self::prepare_auxiliary(library, catalog, 32 << 30, staging, 5, budget, 0, None)?.finish(ExpertStages::Exl3(tp2::Exl3Experts::none())))
    }
}
#[cfg(test)]
impl DsparkWeights<'_> {
    pub fn visit(&self, f: &mut dyn FnMut(String, cuteafd_ffi::CuteafdDeviceBuffer)) {
        self.auxiliary.visit("dspark.", f);
        for (i, s) in self.shared_scales.iter().enumerate() { f(format!("dspark.shared_scale{i}"), s.buffer); }
        for (i, s) in self.grouped_output_scales.iter().enumerate() { f(format!("dspark.grouped_scale{i}"), s.buffer); }
        for (i, s) in self.projection_scales.iter().enumerate() { f(format!("dspark.projection_scale{i}"), s.buffer); }
        if let ExpertStages::Full(stages) = &self.experts {
            for (stage, w) in stages.iter().enumerate() {
                for (plane, b) in w.buffers.iter().enumerate() { f(format!("dspark.experts{stage}.plane{plane}"), b.buffer); }
            }
        }
    }
}
