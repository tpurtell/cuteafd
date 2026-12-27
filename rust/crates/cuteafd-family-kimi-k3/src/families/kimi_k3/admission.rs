//! Native coordinator inventory passed to the shared startup solver, before
//! weights, recurrent state or cache owners allocate. This is not the header
//! lower bound exposed by `plan` and does not admit Spark workers by itself.
use cuteafd_loader_kimi_k3::families::kimi_k3::core::{FP8_DRAFT_HEAD_GROUP, K6_DRAFT_HEAD_GROUP};
use cuteafd_loader_kimi_k3::placement::families;
use cuteafd_loader_plan::placement::draft;
use super::{device::{IoLayout, TokenIo, Lane, LaneLayout, LocalLane, NativePrograms}, mla::{CacheBank, CacheLayout}, state::{KdaBank, KdaLayout}, weights::{GlobalLayout, GlobalWeights, LayerLayout, LayerWeights}};
use crate::shared::memory::device::{Device, DeviceOwner, Stream};
use crate::shared::speculation::dflash::DflashDrafter;
use cuteafd_loader_kimi_k3::families::kimi_k3::draft::DraftLayout;
use std::rc::{Rc, Weak};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{Basis, Behaviour, Category, MemoryKind};
use cuteafd_ffi::{MLA_PAGE_ROWS, MLA_RECORD_BYTES};
use cuteafd_loader_kimi_k3::{families::kimi_k3::config::KimiAttention, families::kimi_k3::config::KimiK3Config};
use cuteafd_loader_placement::placement::*;
use cuteafd_core::memory_layout::ArenaTag;

const EXECUTOR: ExecutorModes = cuteafd_loader_placement::placement::executor_modes::KIMI_K3;
const MODES: &[LayerMode] = EXECUTOR.modes;
const WHOLE: LayerMode = LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner };
const SINGLE: ExecutorModes = ExecutorModes { family: "kimi_k3", modes: &[WHOLE],
    draft_experts: &[], hops: false, attention: AttentionPlacement::Layers };
const DRAFT_MARKS: &str = "Kimi exact draft windows";
fn reconcile_arena(rank: usize, layout: &cuteafd_loader_placement::serving_capacity::WeightArenaLayout,
    kind: MemoryKind, facts: &planner::Facts) -> Result<()> {
    use planner::{GranularityBacking, Lifetime, Location};
    ensure!(kind.behaviour() == Behaviour::Immutable, "Kimi arena kind must be immutable");
    let roots = facts.allocations.iter().filter(|owner| owner.id == layout.id()).collect::<Vec<_>>();
    ensure!(roots.len() == 1, "Kimi rank {rank} arena root count differs");
    let root = roots[0];
    ensure!(root.location == Location::coordinator(rank as u8) && root.view.is_none()
        && root.bytes == layout.bytes() as u64 && root.category == kind.category()
        && root.group == "weight arena" && root.lifetime == Lifetime::RESIDENT,
        "Kimi rank {rank} arena differs from admitted backing");
    let weights = facts.resident_weights.iter().filter(|owner| owner.id == layout.id()).collect::<Vec<_>>();
    ensure!(weights.len() == 1 && weights[0].location == root.location && weights[0].weights.0 == root.bytes,
        "Kimi rank {rank} arena resident-weight claim differs");
    let tail_id = format!("{}.tail", layout.id());
    let tails = facts.allocation_granularity.iter().filter(|owner| owner.id == tail_id).collect::<Vec<_>>();
    ensure!(tails.len() == 1 && tails[0].location == root.location && tails[0].lifetime == root.lifetime
        && tails[0].backings == [GranularityBacking { backing: root.id.clone(), requests: vec![root.bytes] }],
        "Kimi rank {rank} arena tail differs from its single request");
    Ok(())
}

fn push_resident_budgets(peaks: [usize; 2], workspace: usize) -> Result<[usize; 2]> {
    Ok([peaks[0].checked_sub(workspace).context("Kimi rank 0 workspace exceeds expert peak")?,
        peaks[1].checked_sub(workspace).context("Kimi rank 1 workspace exceeds expert peak")?])
}

/// Diagnostic inventories retain checkpoint numerics and select only a prefix.
pub(super) fn prefix(cfg: &KimiK3Config, layers: usize) -> Result<KimiK3Config> {
    ensure!((1..=cfg.layers).contains(&layers), "Kimi prefix layer count outside checkpoint");
    let mut selected = cfg.clone();
    selected.layers = layers;
    selected.attention.truncate(layers);
    selected.dense.truncate(layers);
    Ok(selected)
}

pub(super) fn check_prefix(full: &KimiK3Config, selected: &KimiK3Config) -> Result<()> {
    ensure!(prefix(full, selected.layers)? == *selected,
        "Kimi startup inventory differs from exact checkpoint prefix");
    Ok(())
}

/// All demands are still future to the two post-module CUDA samples. The
/// engine supplies its native programs' lane extents, exchange, graphs and
/// page tables; global weights, token IO and state banks add their own demands.
#[cfg_attr(test, derive(Clone))]
pub struct Inputs<'a, const RANKS: usize = 2> {
    pub vision: Option<(cuteafd_loader_placement::media::still_tower::StillTowerInventory,cuteafd_loader_plan::plan::MediaMode,usize,u64)>,
    pub skip_routed_experts: bool,
    pub device_sampling: bool,
    pub expert_usage: bool,
    pub cfg: &'a KimiK3Config,
    pub resident_weight_limit: ResidentWeights,
    pub cache_format: cuteafd_core::MlaKvLayout,
    pub core: cuteafd_loader_kimi_k3::families::kimi_k3::core::CoreInventory,
    pub gpus: [GpuBudget; RANKS],
    pub devices: [i32; RANKS],
    pub peer_access: bool,
    pub spark_ranks: usize,
    pub attention: Option<AttentionPlacement>,
    pub context: Option<cuteafd_loader_kimi_k3::families::kimi_k3::context::ContextLayout>,
    pub serving_context: cuteafd_loader_placement::placement::planner::Context,
    pub requested_pool: Option<u64>,
    pub state_slots: usize,
    pub prefix_marks: usize,
    pub rows: usize,
    pub lanes: usize,
    /// Prefill units in flight on the lane: `rows` holds `waves` units, and
    /// the Spark transport admits that many waves (one return slot each).
    pub waves: usize,
    /// Explicit unit rows (else `rows / waves`).
    pub unit_rows: Option<usize>,
    pub lane_layouts: Vec<[LaneLayout; RANKS]>,
    pub fixed: Vec<Demand>,
    pub startup: Vec<Demand>,
    pub pool_bounded: Vec<BoundedDemand>,
    pub rtx: Option<RtxInventory>,
    pub spark_budget: Option<SparkBudgetInventory>,
    pub pmul_host: Vec<cuteafd_loader_placement::placement::SparkLoadOwners>,
    pub draft: Option<DraftLayout>,
    /// Exact speculative verify widths with startup graphs: the drafter's block, else 0.
    pub verify_rows: usize,
    pub prefix: Option<&'a crate::shared::prefix::PrefixArgs>,
}

/// CPU-planned native residency; no backend owner allocates before solve.
#[cfg_attr(test, derive(Clone))]
pub struct RtxInventory {
    pub pmul: Option<cuteafd_loader_kimi_k3::families::kimi_k3::pmul::RtxBuffers>,
    pub package: std::path::PathBuf,
    pub costs: Vec<Vec<Bytes2>>,
    pub workspace: usize,
    pub layers: Onboard,
}

pub fn plan_rtx(cfg: &KimiK3Config, catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    package: std::path::PathBuf, rows: usize, layers: usize) -> Result<RtxInventory> {
    plan_rtx_for_ranks(cfg, catalog, package, rows, layers, 2)
}

pub fn plan_rtx_for_ranks(cfg: &KimiK3Config, catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    package: std::path::PathBuf, rows: usize, layers: usize, ranks: usize) -> Result<RtxInventory> {
    use crate::shared::experts::{exl3::Exl3Weights, layer::ExpertLayer};
    ensure!(matches!(ranks, 1 | 2) && layers > 0 && layers <= cfg.dense.iter().filter(|dense| !**dense).count(),
        "Kimi expert count or physical owners outside routed inventory");
    let workspace = usize::try_from(cuteafd_loader_kimi_k3::families::kimi_k3::allocation::expert_workspace_for_ranks(
        &package, rows, ranks)?)?;
    let costs = cfg.dense.iter().enumerate().map(|(layer, dense)| {
        (0..ranks).map(|rank| {
            if *dense { return Ok(Bytes2::default()); }
            let selection = if ranks == 1 { ExpertLayer::BackboneFull { layer } }
                else { ExpertLayer::BackboneTp2 { layer, rank } };
            let plan = Exl3Weights::plan(catalog, selection)?;
            Ok(Bytes2 { resident: plan.resident_bytes as u64, staging: plan.device_staging_bytes as u64 })
        }).collect::<Result<Vec<_>>>()
    }).collect::<Result<Vec<_>>>()?;
    Ok(RtxInventory { pmul: None, package, costs, workspace, layers: Onboard::Layers(layers) })
}

use cuteafd_loader_kimi_k3::families::kimi_k3::bms::KimiBmsOwners;

pub(super) struct BmsPrefill<'a> {
    pub bindings: [super::bms::ParityBinding<'a>; 2],
    pub owners: [KimiBmsOwners; 2],
}

pub struct Admission<'a> {
    pub(super) bms_prefill: Option<BmsPrefill<'a>>,
    pub vision: Option<cuteafd_loader_plan::plan::encoder::EncoderPlacement>,
    pub media_cache_bytes: u64,
    pub skip_routed_experts: bool,
    pub expert_usage: Option<cuteafd_core::expert_usage::Geometry>,
    pub placement: Placement,
    pub host_prefix: Option<cuteafd_hostcache::config::Config>,
    pub mark_selection: MarkSelection,
    pub graph_set: Option<cuteafd_loader_placement::placement::inventory::StartupGraphs<super::graphs::Key>>,
    receipt: cuteafd_loader_placement::placement::planner::ResolvedPlan,
    cfg: KimiK3Config,
    core: cuteafd_loader_kimi_k3::families::kimi_k3::core::CoreInventory,
    rtx: Option<RtxInventory>,
    rtx_loaded: bool,
    draft: Option<DraftLayout>,
    draft_allocated: bool,
    draft_marks_allocated: bool,
    context: Option<cuteafd_loader_kimi_k3::families::kimi_k3::context::ContextLayout>,
    context_allocated: bool,
    layouts: Vec<Vec<LayerLayout>>,
    layer_owners: Vec<Vec<Weak<LayerWeights<'a>>>>,
    layer_uploaded: Vec<Vec<bool>>,
    local_bound: Vec<Vec<bool>>,
    devices: Vec<i32>,
    lanes: u64,
    spark_ranks: usize,
    waves: usize,
    unit_rows: usize,
    lane_layouts: Vec<Vec<LaneLayout>>,
    lane_allocated: Vec<Vec<bool>>,
    lane_readers: Vec<Vec<Weak<Stream<'a>>>>,
    kda_layout: KdaLayout,
    kda_allocated: Vec<bool>,
    kda_owners: Vec<Weak<KdaBank<'a>>>,
    mla_layouts: Vec<CacheLayout>,
    mla_allocated: Vec<bool>,
    mla_owners: Vec<Weak<CacheBank<'a>>>,
    global_layouts: Vec<GlobalLayout>,
    global_uploaded: Vec<bool>,
    global_owners: Vec<Weak<GlobalWeights<'a>>>,
    io_layouts: Vec<IoLayout>,
    io_allocated: Vec<Vec<bool>>,
    spark_connected: Vec<bool>,
    spark_links: Vec<cuteafd_loader_placement::placement::PreparedSparkLink>,
}

/// Startup retains these until persistent local lanes acquire the same owners.
pub struct LoadedWeights<'a> {
    pub global: Vec<Rc<GlobalWeights<'a>>>,
    pub layers: Vec<Vec<Rc<LayerWeights<'a>>>>,
}

/// Resident RTX weights shared by all execution lanes on this physical rank.
pub(super) enum ResidentExperts<'a> {
    Exl3(crate::shared::experts::rtx::exl3::Exl3Tp2Weights<'a>),
    Pmul1x { weights: Vec<Rc<crate::shared::experts::pmul1x::weights::PmulWeights<'a>>>,
        world: usize, rank: usize, budget: usize },
}

impl<'a> ResidentExperts<'a> {
    pub(super) fn execution(&self, programs: &NativePrograms<'a>, rows: usize,
        modules: Option<Vec<crate::shared::experts::exl3::execution::Exl3Modules<'a>>>)
        -> Result<super::layers::LocalExpert<'a>> {
        match self {
            Self::Exl3(owner) => Ok(Box::new(owner.execution_with_modules(modules)?)),
            Self::Pmul1x { weights, world, rank, budget } => {
                ensure!(modules.is_none(), "Kimi PMUL1x cannot bind EXL3 modules");
                Ok(Box::new(crate::shared::experts::rtx::pmul1x::PmulRank::new(programs.device,
                    programs.source_programs, weights, *world, *rank, programs.decode_rows(), rows, *budget)?))
            }
        }
    }
}

impl<'a> Admission<'a> {
    pub fn context_layout(&self) -> Option<&cuteafd_loader_kimi_k3::families::kimi_k3::context::ContextLayout> {
        self.context.as_ref()
    }

    pub fn allocate_context(&mut self, library: &'a cuteafd_ffi::NativeLibrary,
        streams: [Rc<Stream<'a>>; 2], abort: [*const u32; 2]) -> Result<Rc<super::context::ContextOwner<'a>>> {
        let layout = self.context.as_ref().context("Kimi context storage was not admitted")?;
        ensure!(!self.context_allocated && self.devices.len() == 2 && self.lanes == 1,
            "Kimi context allocation differs from admitted ranks/lanes or was already attempted");
        for rank in 0..2 {
            let reader = self.lane_readers[0][rank].upgrade().context("Kimi context lane stream expired")?;
            ensure!(Rc::ptr_eq(&reader, &streams[rank]) && self.devices[rank] == streams[rank].device.id,
                "Kimi context allocation differs from admitted compute stream");
        }
        for demand in layout.buffers().demands()? {
            let charges = self.placement.items[demand.gpu as usize].iter()
                .filter(|item| item.group == demand.group).collect::<Vec<_>>();
            ensure!(charges.len() == 1 && charges[0].bytes == demand.bytes
                && charges[0].category == demand.category && charges[0].basis == Basis::Exact,
                "Kimi context allocation differs from accepted {} charge", demand.group);
        }
        let caches = [0, 1].map(|rank| self.mla_owners[rank].upgrade()
            .context("Kimi context requires both admitted cache owners"))
            .into_iter().collect::<Result<Vec<_>>>()?;
        self.context_allocated = true;
        let mut owner = super::context::ContextOwner::new(library, layout, streams, Some(abort))?;
        owner.retain_caches([caches[0].clone(), caches[1].clone()])?;
        Ok(Rc::new(owner))
    }

    /// Construct the final shared owner once, inside its admitted device scope.
    /// Failed construction frees partial storage and never retries allocation.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn allocate_draft(&mut self, device: Device<'a>,
        programs: &'a cuteafd_ffi::programs::Programs<'a>, snapshot: &std::path::Path,
        stream: *mut std::ffi::c_void,
        representation: cuteafd_loader_plan::draft_representation::GlmDraftRepresentation,
        scales: crate::shared::fp8_linear::Fp8Scales, rows: crate::shared::fp8_linear::Fp8Rows,
        exchange: Option<([Rc<Stream<'a>>; 2], Rc<crate::shared::peer_split::PeerExchange<'a>>)>)
        -> Result<DeviceOwner<'a, DflashDrafter<'a>>> {
        let rank = usize::from(draft::home(&self.placement).context("Kimi draft home missing")?);
        let target_projection = crate::shared::speculation::dflash::TargetProjection::from_bf16(
            !self.core.projections.contains_key("language_model.lm_head"));
        self.allocate_draft_with(device.id, |layout| device.own(|| {
            let DraftLayout::Mla(layout) = layout else { anyhow::bail!("MLA allocator requires MLA layout") };
            let split = if layout.context_split() {
                let (streams, peer) = exchange.context("Kimi Context draft requires target exchange")?;
                Some(crate::shared::speculation::dflash::context_split::ContextOwner::allocate(
                    programs, &layout, streams, peer, stream)?)
            } else { None };
            let requests = if layout.complete_fp8_body() {
                cuteafd_loader_plan::draft_physical::mla_complete_fp8_arena_requests(
                    &cuteafd_loader_plan::formats::dflash::MlaDflashConfig::read(snapshot)?)?
            } else { DflashDrafter::mla_arena_requests(snapshot, representation, device.id)?[&device.id].clone() };
            let arena_layout = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(
                format!("kimi/draft/{rank}"), requests)?;
            let admitted = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(
                format!("kimi/draft/{rank}"), layout.weight_arena_requests())?;
            ensure!(arena_layout.bytes() == admitted.bytes() && arena_layout.views() == admitted.views(),
                "Kimi draft binder differs from admitted immutable arena");
            let arena = crate::shared::memory::weight_arena::DeviceWeightArena::new(device, arena_layout, ArenaTag::drafter_weights("kimi/draft"))?;
            let namespace=if layout.kind()==cuteafd_core::coordinator_programs::MlaDraftKind::CausalDflash2 { "kimik31" } else { "kimik3" };
            DflashDrafter::load_mla_with(device.library, programs,
                target_projection, namespace, snapshot, stream, layout,
                representation, scales, rows, split, |physical, name, bytes| {
                    ensure!(physical == device.id, "Kimi draft arena physical owner changed");
                    arena.view(name, bytes)
                })
        }))
    }

    pub fn allocate_block_draft(&mut self,device:Device<'a>,
        programs:&'a cuteafd_ffi::programs::Programs<'a>,snapshot:&std::path::Path,stream:*mut std::ffi::c_void)
        ->Result<DeviceOwner<'a,super::draft_common::CommonDraft<'a>>> {
        use crate::shared::{speculation::block_dspark::DsparkDrafter,fp8_linear::{Fp8Scales,Fp8Rows},
            memory::weight_arena::DeviceWeightArena};
        use cuteafd_loader_plan::draft_representation::GlmDraftRepresentation;
        let target_projection=crate::shared::speculation::dflash::TargetProjection::from_bf16(
            !self.core.projections.contains_key("language_model.lm_head"));
        self.allocate_draft_with(device.id,|layout|device.own(|| {
            let DraftLayout::Block(layout)=layout else { anyhow::bail!("block allocator requires block layout") };
            let arena=DeviceWeightArena::new(device,layout.weights.clone(),ArenaTag::drafter_weights("kimi/draft"))?;
            let tensors=if crate::shared::experts::rtx::dense::is_recording() { Default::default() }
                else { crate::shared::speculation::block_dspark::prefetch(snapshot).join()
                    .map_err(|_|anyhow::anyhow!("block draft reader panicked"))?? };
            let draft=DsparkDrafter::load_window_paged_with(device.library,programs,target_projection,snapshot,tensors,stream,
                layout.capacity.context_slots,layout.capacity.max_batch_sequences,vec![0;layout.config.hidden*2],
                layout.representation,Fp8Scales::Amax,Fp8Rows::W8a16,layout.context_capacity,layout.target_tokens,layout.kv_cache,
                layout.config.window.unwrap_or(0),
                |physical,name,bytes| { ensure!(physical==device.id,"block draft physical arena changed"); arena.view(name,bytes) })?;
            draft.prepare_workspace()?;
            Ok(super::draft_common::CommonDraft::Block { draft,
                frontiers:std::cell::RefCell::new(vec![(0,0);layout.capacity.context_slots]) })
        }))
    }

    pub fn allocate_block_tp2(&mut self,device:Device<'a>,
        programs:&'a cuteafd_ffi::programs::Programs<'a>,snapshot:&std::path::Path,
        stream:*mut std::ffi::c_void)
        ->Result<DeviceOwner<'a,super::draft_common::CommonDraft<'a>>> {
        use crate::shared::{speculation::block_dspark::DsparkDrafter,memory::weight_arena::DeviceWeightArena};
        let physical=self.devices.clone();
        let projection=crate::shared::speculation::dflash::TargetProjection::from_bf16(
            !self.core.projections.contains_key("language_model.lm_head"));
        self.allocate_draft_with(device.id,|layout|device.own(|| {
            let DraftLayout::BlockTp2 { ranks,lead }=layout else { anyhow::bail!("paired block layout absent") };
            let arenas=ranks.iter().enumerate().map(|(rank,local)| {
                let owner=Device { library:device.library,id:physical[rank] };
                Ok((owner.id,DeviceWeightArena::new(owner,local.weights.clone(),ArenaTag::drafter_weights("kimi/draft"))?))
            }).collect::<Result<std::collections::BTreeMap<_,_>>>()?;
            let capacity=ranks[lead].capacity;
            let draft=DsparkDrafter::load_tp2_with(device.library,programs,projection,snapshot,
                capacity.context_slots,capacity.max_batch_sequences,ranks[lead].kv_cache,ranks[lead].representation,
                [physical[0],physical[1]],stream,lead,
                |physical,name,bytes|arenas.get(&physical).context("paired block arena owner absent")?.view(name,bytes))?;
            Ok(super::draft_common::CommonDraft::Block { draft,
                frontiers:std::cell::RefCell::new(vec![(0,0);capacity.context_slots]) })
        }))
    }

    fn check_draft(&self, device: i32) -> Result<&DraftLayout> {
        let head = usize::from(draft::home(&self.placement).context("Kimi draft home missing")?);
        ensure!(device == self.devices[head] && !self.draft_allocated,
            "Kimi draft allocation differs from admitted rank or was already attempted");
        ensure!(!self.rtx_loaded && !self.global_uploaded.iter().any(|uploaded| *uploaded)
            && !self.layer_uploaded.iter().flatten().any(|uploaded| *uploaded)
            && !self.lane_allocated.iter().flatten().any(|allocated| *allocated)
            && !self.io_allocated.iter().flatten().any(|allocated| *allocated)
            && !self.kda_allocated.iter().any(|allocated| *allocated)
            && !self.mla_allocated.iter().any(|allocated| *allocated),
            "Kimi drafter startup peak requires allocation before target residency");
        let layout = self.draft.as_ref().context("Kimi drafter was not admitted")?;
        ensure!(head < self.devices.len(), "Kimi drafter selected owner absent");
        if let DraftLayout::BlockTp2 { ranks,.. }=layout {
            for (rank,local) in ranks.iter().enumerate() {
                reconcile_arena(rank,&local.weights,MemoryKind::DrafterWeights,&self.receipt.facts)?;
            }
        } else {
            let arena = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(
                format!("kimi/draft/{head}"), layout.weight_arena_requests())?;
            reconcile_arena(head, &arena, MemoryKind::DrafterWeights, &self.receipt.facts)?;
        }
        let (demand, _) = layout.demands(head as u8)?;
        for demand in demand.owned.into_iter().filter(|owner| !matches!(owner.group.as_str(),"MLA DFlash owned weights"|"block dSpark owned weights")) {
            let rank = usize::from(demand.gpu);
            ensure!(rank < self.devices.len(), "Kimi draft physical owner absent");
            let charges = self.placement.items[rank].iter().filter(|item| item.group == demand.group).collect::<Vec<_>>();
            ensure!(charges.len() == 1 && charges[0].category == demand.category
                && charges[0].basis == Basis::Exact && charges[0].bytes == demand.bytes,
                "Kimi draft allocation differs from accepted {} charge", demand.group);
        }
        Ok(layout)
    }

    fn allocate_draft_with<T>(&mut self, device: i32,
        allocate: impl FnOnce(DraftLayout) -> Result<T>) -> Result<T> {
        let layout = self.check_draft(device)?.clone();
        // A partial native allocation must never become an uncharged retry.
        self.draft_allocated = true;
        allocate(layout)
    }
    fn draft_mark_bytes(&self, device: i32) -> Result<usize> {
        let head = usize::from(draft::home(&self.placement).context("Kimi draft home missing")?);
        ensure!(device == self.devices[head] && !self.draft_marks_allocated, "Kimi draft mark allocation owner");
        let layout = self.draft.as_ref().context("Kimi draft marks without admitted draft")?;
        let bytes = layout.window_mark_bytes()?.checked_mul(usize::try_from(self.mark_selection.slots)?)
            .context("Kimi draft mark arena overflow")?;
        ensure!(self.placement.items[head].iter().filter(|item| item.group == DRAFT_MARKS)
            .map(|item| item.bytes).collect::<Vec<_>>() == if bytes == 0 { vec![] } else { vec![bytes as u64] },
            "Kimi draft mark charge differs from arena");
        Ok(bytes)
    }

    pub fn allocate_draft_marks(&mut self, device: Device<'a>) -> Result<Option<Rc<crate::shared::memory::device::Allocation<'a>>>> {
        let bytes = self.draft_mark_bytes(device.id)?;
        self.draft_marks_allocated = true;
        (bytes > 0).then(|| crate::shared::memory::device::Allocation::new(device, bytes,
            crate::shared::memory::Tag::prefix("kimi/draft-marks")).map(Rc::new)).transpose()
    }
    pub fn allocate_block_marks(&mut self,devices:&[Device<'a>])->Result<Vec<Rc<crate::shared::memory::device::Allocation<'a>>>> {
        ensure!(!self.draft_marks_allocated && devices.len()==self.devices.len(),"block marks already allocated or rank inventory differs");
        let layout=self.draft.as_ref().context("block marks have no admitted layout")?;
        let demands=layout.window_mark_demands((devices.len()-1) as u8)?;
        let marks=usize::try_from(self.mark_selection.slots)?;
        for demand in &demands {
            let rank=demand.gpu as usize;
            let bytes=demand.bytes.checked_mul(marks as u64).context("block mark allocation overflow")?;
            ensure!(devices[rank].id==self.devices[rank] && self.placement.items[rank].iter()
                .filter(|i|i.group==DRAFT_MARKS).map(|i|i.bytes).collect::<Vec<_>>()
                ==if bytes==0 { vec![] } else { vec![bytes] },"block mark backing differs from rank charge");
        }
        self.draft_marks_allocated=true;
        if marks==0 { return Ok(Vec::new()); }
        demands.iter().map(|d|crate::shared::memory::device::Allocation::new(devices[d.gpu as usize],
            usize::try_from(d.bytes)?.checked_mul(marks).context("block mark extent overflow")?,
            crate::shared::memory::Tag::prefix("kimi/draft-marks")).map(Rc::new)).collect()
    }
    pub fn allocate_draft_head(&self, device: Device<'a>) -> Result<Option<super::draft::HeadReplica<'a>>> {
        if self.devices.len() != 2 || draft::home(&self.placement) != Some(0) { return Ok(None) }
        self.check_draft(device.id)?;
        let layout = cuteafd_loader_kimi_k3::placement::families::kimi::draft_head_replica(
            &self.core, self.cfg.hidden, self.cfg.vocab_size)?;
        reconcile_arena(0, &layout, MemoryKind::DrafterWeights, &self.receipt.facts)?;
        super::draft::HeadReplica::allocate(device, layout, &self.core).map(Some)
    }

    pub fn drafter_report(&self) -> Result<crate::shared::draft::report::DrafterLayout> {
        use crate::shared::draft::report::DrafterLayout;
        let Some(layout) = &self.draft else { return Ok(DrafterLayout::NONE); };
        let home = draft::home(&self.placement).context("Kimi admitted draft home absent")?;
        draft_layout_report(layout, home, &self.devices, &self.receipt)
    }

    pub fn draft_layout(&self) -> Option<&DraftLayout> { self.draft.as_ref() }

    /// Hops, the peer exchange and Spark waves serve one prefill unit.
    pub fn execution_plan(&self) -> Result<LayerExecutionPlan> {
        Ok(LayerExecutionPlan::new(&self.placement, hop_spec_for_ranks(self.cfg.hidden,
            self.unit_rows, self.lanes as usize, self.devices.len()))?)
    }

    pub fn working_set(&self) -> SparkWorkingSet {
        SparkWorkingSet { rtx_layers: self.placement.layers.iter().enumerate()
            .filter_map(|(layer, assignment)| matches!(assignment.experts, ExpertHome::RtxTp2 | ExpertHome::RtxWhole { .. }).then_some(layer)).collect(), spark_layers: self.placement.layers.iter().enumerate()
            .filter_map(|(layer, assignment)| (assignment.experts == ExpertHome::Spark).then_some(layer)).collect(),
            spark_ranks: self.spark_ranks, prefill_lanes: self.lanes }
    }

    /// The caller completes shared SparkAdmission reconciliation first. Keep
    /// one transport/intake owner per admitted lane; expired owners cannot be
    /// replaced by an uncharged second allocation.
    pub fn waves(&self) -> usize { self.waves }
    pub fn unit_rows(&self) -> usize { self.unit_rows }
    /// Rows of one prefill call: the lane's row planes (`waves` units).
    pub fn lane_rows(&self) -> usize { self.lane_layouts[0][0].rows() }

    pub fn connect_spark(&mut self, library: &'a std::sync::Arc<cuteafd_ffi::NativeLibrary>,
        local: &LocalLane<'a>,
        world: cuteafd_transport::expert::SparkWorld, peers: Vec<std::net::SocketAddr>,
        config: cuteafd_transport::TcpTransportConfig, decode_handoff: usize) -> Result<super::spark::RoutedLane<'a>> {
        let lane = local.lane_index();
        let expected = self.check_spark(lane)?;
        ensure!(Rc::ptr_eq(&expected, local.stream()), "Kimi Spark lane differs from admitted GPU1 intake owner");
        let routed = super::spark::RoutedLane::connect(library, local, &self.placement, world, peers, config,
            self.waves, self.unit_rows, decode_handoff, self.spark_links.get(lane).context("Kimi missing admitted Spark link")?.clone())?;
        self.spark_connected[lane] = true;
        Ok(routed)
    }

    fn check_spark(&self, lane: usize) -> Result<Rc<Stream<'a>>> {
        ensure!(lane < self.spark_connected.len() && !self.spark_connected[lane],
            "Kimi Spark lane already connected or outside admission");
        self.lane_readers[lane][self.devices.len() - 1].upgrade().context("Kimi Spark requires admitted GPU1 intake stream")
    }

    /// Starts the Spark admission and loads every coordinator weight inside it:
    /// the dense operands, drafter and admitted expert slices join the same
    /// Spark push group, planned from headers before membership. Required
    /// push planning/delivery errors never fall back to the mount.
    /// Returns the pending admission with the loaded owners.
    pub fn start_and_load<const RANKS: usize>(&mut self, spark: crate::shared::placement::SparkAdmission,
        peers: &[std::net::SocketAddr], devices: [Device<'a>; RANKS], checkpoint: &cuteafd_loader_placement::plan::Checkpoint,
        catalog: &cuteafd_loader_placement::OfficialV41Catalog, programs: [&'a cuteafd_ffi::programs::Programs<'a>; RANKS],
        streams: [*mut std::ffi::c_void; RANKS],
        draft_records: crate::shared::experts::rtx::dense::Records,
        memory: &mut crate::shared::inventory::StartupMemoryPhases<'_>)
        -> Result<(crate::shared::placement::PendingSparkAdmission,
            Vec<Option<ResidentExperts<'a>>>, LoadedWeights<'a>)> {
        use crate::shared::experts::rtx::{dense::{self, DenseLoad}, push::{CoordinatorExperts, CoordinatorPush}};
        ensure!(RANKS == self.devices.len(), "Kimi load physical rank inventory differs");
        check_prefix(&KimiK3Config::from_hf(&checkpoint.config)?, &self.cfg)?;
        for rank in 0..RANKS {
            ensure!(devices[rank].id == self.devices[rank], "Kimi load device differs from admission");
            self.check_global(rank, devices[rank].id)?;
            for layer in 0..self.cfg.layers { self.check_layer(rank, layer, devices[rank].id)?; }
        }
        let streams = devices.iter().zip(streams).map(|(device, stream)| (device.id, stream)).collect::<Vec<_>>();
        let rtx = self.rtx_plan(&devices)?;
        if let (Some(_), Some((layers, budgets, _))) = (catalog.pmul1x(), &rtx) {
            use cuteafd_ffi::pmul1x::Role;
            use cuteafd_loader_placement::plan::exlr8::residency::pmul1x::PmulRankData;
            let workspace = self.rtx.as_ref().context("Kimi PMUL1x inventory missing")?.workspace;
            let seal = programs[0].pmul1x_role(Role::Rtx)?.seal();
            for rank in 0..RANKS {
                ensure!(programs[rank].pmul1x_role(Role::Rtx)?.seal() == seal,
                    "Kimi PMUL1x RTX rank program set differs");
                let peak = layers.iter().try_fold(workspace, |total, &layer| {
                    let layout = PmulRankData::layout(layer, RANKS, rank)?;
                    total.checked_add(layout.resident_bytes()).context("Kimi PMUL1x rank size overflow")
                })?;
                ensure!(peak <= budgets[rank], "Kimi PMUL1x rank {rank} needs {peak} bytes, admitted {}", budgets[rank]);
            }
        }
        let load = DenseLoad::push(devices[0].library).with_dense_checksums(checkpoint)?;
        // Dense owners and records, planned before membership.
        let policy = crate::shared::experts::rtx::push::PushPolicy::for_snapshot(&checkpoint.snapshot)?;
        let planned = policy.plan(|| -> Result<_> {
            ensure!(spark.coordinator_pushes(), "Kimi Spark admission did not select required push");
            let owners = self.record(&devices, checkpoint, &load, &streams, memory)?;
            let mut records = draft_records;
            records.extend(load.sink.as_ref().context("push sink")?.take_all());
            let (landed, operands, staged, steps, largest, finishes) = records.summary();
            tracing::info!(landed, operands, staged, steps, largest_step_bytes = largest, finishes,
                "Kimi coordinator dense records planned");
            let split_steps = load
                .dense_checksums()
                .map(|_| std::sync::Arc::new(dense::SplitPushCollector::default()));
            let dense = dense::plan_records_with_checksums(
                &checkpoint.snapshot,
                records.clone(),
                &devices,
                peers.len(),
                load.dense_checksums(),
                split_steps.clone(),
            )?;
            let experts = rtx.as_ref().map(|(layers, budgets, _)| -> Result<_> {
                let workspace = self.rtx.as_ref().context("Kimi missing TP2 inventory")?.workspace;
                let budgets = budgets.iter().map(|budget| budget.checked_sub(workspace)
                    .context("Kimi pushed expert payload cannot spend workspace")).collect::<Result<Vec<_>>>()?;
                Ok(if catalog.pmul1x().is_some() {
                    let role = programs[0].pmul1x_role(cuteafd_ffi::pmul1x::Role::Rtx)?;
                    CoordinatorExperts::Pmul1x { layers: layers.clone(), budgets, programs: role.clone() }
                } else if RANKS == 1 {
                    CoordinatorExperts::Whole { owners: vec![crate::shared::experts::rtx::push::WholeOwner {
                        rank: 0, selections: layers.iter().map(|&layer|
                            crate::shared::experts::layer::ExpertLayer::BackboneFull { layer }).collect(),
                        budget: budgets[0] }] }
                } else { CoordinatorExperts::Tp2 { layers: layers.clone(), budgets } })
            }).transpose()?;
            let mut prepared = CoordinatorPush::prepare_view(checkpoint.view.as_ref()
                .context("Kimi push requires the immutable selected checkpoint view")?, Some(catalog), RANKS,
                experts)?;
            if catalog.pmul1x().is_some() {
                use cuteafd_ffi::push_ring::{DEFAULT_SLOT_BYTES, DEFAULT_SLOTS};
                let rank_layers = rtx.as_ref().map_or(&[][..], |(layers, _, _)| layers.as_slice());
                let headroom = self.receipt.budgets.iter().find(|b| b.id == "host")
                    .context("PMUL1x coordinator host budget")?.headroom;
                let mut future = headroom;
                for (rank, plan) in dense.0.iter().enumerate() {
                    let ring = DEFAULT_SLOT_BYTES.checked_mul(DEFAULT_SLOTS).context("PMUL1x host ring extent")?;
                    let relocation = rank_layers.iter().try_fold(0usize, |peak, &layer| {
                        let layout = cuteafd_loader_placement::plan::exlr8::residency::pmul1x::PmulRankData::layout(layer, RANKS, rank)?;
                        Ok::<_,anyhow::Error>(peak.max(layout.descriptor_host_bytes()?.checked_add(layout.pointers().len())
                            .context("PMUL1x rank relocation overflow")?))
                    })?;
                    let coverage = cuteafd_loader_placement::push_load::builder::pmul_coverage_bytes(rank_layers.len())?;
                    let rank_peak = ring.max(relocation).checked_add(plan.host_staging.bytes()?)
                        .and_then(|bytes| bytes.checked_add(coverage)).context("PMUL1x rank upload peak overflow")?;
                    future = future.checked_add(u64::try_from(rank_peak)?).context("PMUL1x coordinator upload overflow")?;
                }
                prepared.2.pmul_future_host_bytes = Some(future);
            }
            Ok((prepared, owners, records, dense, split_steps))
        })?;
        let (planned, ranks) = match planned {
            Some(((push, streams, ranks), owners, records, dense, split_steps)) => {
                (Some((push, owners, records, dense, split_steps)), Some((streams, ranks)))
            }
            None => (None, None),
        };
        memory.sample("coordinator-push-planned")?;
        let pending = spark.start_with(peers, ranks)?;
        let started = std::time::Instant::now();
        let (weights, pushed) = match planned {
            Some((push, owners, records, dense, split_steps)) => {
                let (pushed, ()) = push.receive_with(devices.to_vec(), Some(catalog), peers.len(), Some(Ok(dense)), || ());
                let pushed = policy.committed(pushed)?;
                if pushed.is_some() {
                    if let Some(checksums) = load.dense_checksums() {
                        dense::verify_split_pushed_dense_blocks(
                            &devices,
                            &records,
                            &checksums,
                            split_steps.as_deref(),
                        )?;
                    }
                }
                tracing::info!(pushed = pushed.is_some(), operands = records.operands.len(), steps = records.steps.len(),
                    elapsed_ms = started.elapsed().as_millis() as u64, "Kimi coordinator dense operands landed");
                (owners, pushed)
            }
            None => {
                let mount = DenseLoad::mount(devices[0].library).with_dense_checksums(checkpoint)?;
                let owners = self.record(&devices, checkpoint, &mount, &streams, memory)?;
                mount.release();
                tracing::info!(elapsed_ms = started.elapsed().as_millis() as u64, "Kimi coordinator dense operands mounted");
                (owners, None)
            }
        };
        memory.sample("dense-and-pushed-experts-delivered")?;
        let experts = self.finish_rtx(&devices, &programs, catalog, rtx, pushed)?;
        memory.sample("rtx-onboarding-finished")?;
        Ok((pending, experts, self.register(&devices, weights)?))
    }

    /// Binder peaks retain one lane workspace; other lanes allocate only execution scratch.
    #[allow(clippy::type_complexity)]
    fn rtx_plan(&self, devices: &[Device<'a>]) -> Result<Option<(Vec<usize>, Vec<usize>, std::path::PathBuf)>> {
        let Some(inventory) = &self.rtx else { return Ok(None) };
        let layers = self.working_set().rtx_layers;
        if layers.is_empty() { return Ok(None); }
        ensure!(devices.len() == self.devices.len(), "Kimi expert physical inventory differs");
        let mut budgets = Vec::new();
        for (rank, device) in devices.iter().enumerate() {
            ensure!(device.id == self.devices[rank], "Kimi expert device differs from admission");
            let charged = if devices.len() == 1 {
                self.placement.expert_ranges[rank].peak_bytes
            } else { self.placement.tp2.as_ref().context("Kimi missing admitted TP2 arena")?.peak_bytes[rank] };
            let other_lanes = inventory.workspace.checked_mul(self.lanes as usize - 1)
                .context("Kimi expert lane workspace overflow")?;
            budgets.push(usize::try_from(charged)?.checked_sub(other_lanes)
                .context("Kimi expert workspace exceeds charge")?);
        }
        Ok(Some((layers, budgets, inventory.package.clone())))
    }

    /// Publish committed payloads or mount the identical actual-owner slices.
    #[allow(clippy::type_complexity)]
    fn finish_rtx(&mut self, devices: &[Device<'a>], programs: &[&'a cuteafd_ffi::programs::Programs<'a>],
        catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        rtx: Option<(Vec<usize>, Vec<usize>, std::path::PathBuf)>,
        pushed: Option<Vec<crate::shared::experts::rtx::push::PushedExperts<'a>>>)
        -> Result<Vec<Option<ResidentExperts<'a>>>> {
        use crate::shared::experts::rtx::{exl3::Exl3Tp2, RtxSelectionPolicy};
        ensure!(!self.rtx_loaded && devices.len() == self.devices.len(), "Kimi experts already loaded or wrong owners");
        self.rtx_loaded = true;
        let Some((layers, budgets, package)) = rtx else { return Ok(devices.iter().map(|_| None).collect()) };
        if let Some(pmul) = catalog.pmul1x() {
            use crate::shared::experts::pmul1x::weights::PmulWeights;
            use cuteafd_ffi::pmul1x::Role;
            let world = devices.len();
            ensure!(programs.len() == world && budgets.len() == world, "PMUL1x rank owner count differs");
            let owners = match pushed {
                Some(ranks) => {
                    ensure!(ranks.len() == world, "Kimi PMUL1x pushed rank count differs");
                    ranks.into_iter().map(|r| r.pmul1x()).collect::<Result<Vec<_>>>()?
                }
                None => devices.iter().enumerate().map(|(rank, device)| {
                    PmulWeights::mount(device.library, device.id, pmul, &layers, world, rank,
                        programs[rank].pmul1x_role(Role::Rtx)?)
                }).collect::<Result<Vec<_>>>()?,
            };
            return owners.into_iter().enumerate().map(|(rank, weights)| {
                ensure!(weights.iter().map(|w| w.layer()).eq(layers.iter().copied()),
                    "Kimi PMUL1x resident layers differ from admission");
                Ok(Some(ResidentExperts::Pmul1x { weights, world, rank, budget: budgets[rank] }))
            }).collect();
        }
        let rows = self.unit_rows;
        let selection = RtxSelectionPolicy::CanonicalDecode;
        let geometry = cuteafd_core::ExpertGeometry::KIMI_K3;
        let pushed = pushed.map(|ranks| ranks.into_iter().map(|r| r.exl3()).collect::<Result<Vec<_>>>()).transpose()?;
        if devices.len() == 1 {
            let weights = match pushed {
                Some(mut ranks) => {
                    ensure!(ranks.len() == 1, "Kimi whole pushed physical rank count");
                    Exl3Tp2::pushed_whole_weights(devices[0], catalog, &package, layers, rows, budgets[0], selection,
                        ranks.pop().unwrap())?
                }
                None => Exl3Tp2::load_whole_weights(devices[0], catalog, &package, layers, rows, budgets[0], selection)?,
            };
            return Ok(vec![Some(ResidentExperts::Exl3(weights))]);
        }
        let pair = [devices[0], devices[1]];
        let budgets = [budgets[0], budgets[1]];
        let weights = match pushed {
            Some(ranks) => {
                let pushed = ranks.try_into().map_err(|_| anyhow::anyhow!("Kimi pushed pair rank count"))?;
                Exl3Tp2::pushed_pair_weights(pair, catalog, geometry, [&package, &package], layers, rows, budgets, selection,
                    crate::shared::experts::exl3::execution::Exl3Prefill::A16, pushed)?
            }
            None => Exl3Tp2::load_pair_weights(pair, catalog, geometry, [&package, &package], layers, rows, budgets, selection,
                crate::shared::experts::exl3::execution::Exl3Prefill::A16)?,
        };
        Ok(weights.into_iter().map(|w| Some(ResidentExperts::Exl3(w))).collect())
    }

    pub fn load_skipped_routed<const RANKS: usize>(&mut self,
        devices: [Device<'a>; RANKS], checkpoint: &cuteafd_loader_placement::plan::Checkpoint,
        streams: [*mut std::ffi::c_void; RANKS],
        memory: &mut crate::shared::inventory::StartupMemoryPhases<'_>) -> Result<LoadedWeights<'a>> {
        ensure!(self.skip_routed_experts && self.spark_ranks == 0 && self.rtx.is_none() && self.expert_usage.is_none()
            && self.placement.layers.iter().all(|layer| layer.experts == ExpertHome::Dense),
            "Kimi skipped-routed mount cannot contain admitted expert owners");
        check_prefix(&KimiK3Config::from_hf(&checkpoint.config)?, &self.cfg)?;
        let streams = devices.iter().zip(streams).map(|(device, stream)| (device.id, stream)).collect::<Vec<_>>();
        let mount = crate::shared::experts::rtx::dense::DenseLoad::mount(devices[0].library)
            .with_dense_checksums(checkpoint)?;
        let owners = self.record(&devices, checkpoint, &mount, &streams, memory)?;
        mount.release();
        self.register(&devices, owners)
    }

    /// Every global and layer owner through the shared records on `load`.
    #[allow(clippy::type_complexity)]
    fn record(&mut self, devices: &[Device<'a>], checkpoint: &cuteafd_loader_placement::plan::Checkpoint,
        load: &crate::shared::experts::rtx::dense::DenseLoad<'a>, streams: &[(i32, *mut std::ffi::c_void)],
        memory: &mut crate::shared::inventory::StartupMemoryPhases<'_>)
        -> Result<(Vec<GlobalWeights<'a>>, Vec<Vec<LayerWeights<'a>>>)> {
        ensure!(devices.len() == self.devices.len() && streams.len() == devices.len(),
            "Kimi dense records physical inventory differs from admission");
        let mut records = super::weights::records::KimiRecords::new(checkpoint, &self.cfg, &self.core,
            load, streams.to_vec());
        // Reconcile every rank before the first physical allocation.
        let layouts = devices.iter().enumerate().map(|(rank, _)| {
            let global = self.global_layouts[rank].shared_layout();
            let layers = self.layouts.iter().map(|layouts| layouts[rank].shared_layout()).collect::<Vec<_>>();
            let layout = cuteafd_loader_kimi_k3::families::kimi_k3::weight_layout::coordinator_arena(
                rank, &global, &layers.iter().collect::<Vec<_>>())?;
            reconcile_arena(rank, &layout, MemoryKind::Weights, &self.receipt.facts)?;
            Ok(layout)
        }).collect::<Result<Vec<_>>>()?;
        records.arenas = Rc::new(devices.iter().zip(layouts).map(|(&device, layout)|
            Ok((device.id, crate::shared::memory::weight_arena::DeviceWeightArena::new(device, layout, ArenaTag::weights("kimi/coordinator"))?)))
            .collect::<Result<std::collections::BTreeMap<_, _>>>()?);
        memory.sample("weights-coordinator-arenas-allocated")?;
        let global = devices.iter().zip(&self.global_layouts).map(|(&device, layout)| records.global(device, layout))
            .collect::<Result<Vec<_>>>()?;
        memory.sample("weights-global-upload-staging-recorded")?;
        let mut layers = Vec::with_capacity(self.cfg.layers);
        for layer in 0..self.cfg.layers {
            layers.push(records.layer_ranks(devices, layer, &self.layouts[layer])?);
            memory.sample_layer(layer, self.cfg.layers)?;
        }
        memory.sample("weights-core-layers-upload-staging-recorded")?;
        Ok((global, layers))
    }

    /// Validate every owner before publishing any weak registry entry.
    #[allow(clippy::type_complexity)]
    fn register(&mut self, devices: &[Device<'a>], (global, layers): (Vec<GlobalWeights<'a>>, Vec<Vec<LayerWeights<'a>>>))
        -> Result<LoadedWeights<'a>> {
        let ranks = self.devices.len();
        ensure!(devices.len() == ranks && global.len() == ranks && layers.len() == self.cfg.layers
            && layers.iter().all(|owners| owners.len() == ranks), "Kimi registered physical owner inventory differs");
        for rank in 0..ranks {
            self.check_global(rank, devices[rank].id)?;
            global[rank].check_device(devices[rank])?;
            for (layer, owners) in layers.iter().enumerate() {
                self.check_layer(rank, layer, devices[rank].id)?;
                owners[rank].check_device(devices[rank])?;
            }
        }
        let global = global.into_iter().map(Rc::new).collect::<Vec<_>>();
        let layers = layers.into_iter().map(|owners| owners.into_iter().map(Rc::new).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        for rank in 0..ranks {
            self.global_owners[rank] = Rc::downgrade(&global[rank]);
            self.global_uploaded[rank] = true;
            for (layer, owners) in layers.iter().enumerate() {
                self.layer_owners[layer][rank] = Rc::downgrade(&owners[rank]);
                self.layer_uploaded[layer][rank] = true;
            }
        }
        Ok(LoadedWeights { global, layers })
    }

    fn check_layer(&self, rank: usize, layer: usize, device: i32) -> Result<&LayerLayout> {
        ensure!(rank < self.devices.len() && device == self.devices[rank], "Kimi upload device differs from admitted rank");
        let layout = &self.layouts.get(layer).context("Kimi upload layer outside admission")?[rank];
        ensure!(!self.layer_uploaded[layer][rank], "Kimi layer weights already uploaded");
        Ok(layout)
    }

    /// Bind once for the engine lifetime. No layer/step method drains this lane.
    pub fn bind_local(&mut self, rank: usize, lane: usize, allocated: Lane<'a>,
        programs: Rc<NativePrograms<'a>>) -> Result<LocalLane<'a>> {
        ensure!(rank < self.devices.len() && lane < self.lanes as usize && !self.local_bound[lane][rank],
            "Kimi local lane already bound or outside admission");
        programs.check_inventory(&self.cfg)?;
        let expected = self.lane_readers[lane][rank].upgrade().context("Kimi local binding requires admitted lane")?;
        ensure!(Rc::ptr_eq(&expected, &allocated.stream) && allocated.stream.device.id == self.devices[rank],
            "Kimi local binding differs from allocated lane owner");
        let layers = self.layer_owners.iter().map(|pair| pair[rank].upgrade()
            .context("Kimi local binding requires every admitted layer weight owner")).collect::<Result<Vec<_>>>()?;
        let global = self.global_owners[rank].upgrade().context("Kimi local binding requires admitted global weights")?;
        let kda = self.kda_owners[rank].upgrade().context("Kimi local binding requires admitted KDA bank")?;
        let mla = self.mla_owners[rank].upgrade().context("Kimi local binding requires admitted MLA bank")?;
        let binding = LocalLane::new(allocated, programs, self.cfg.clone(), layers, global, lane, rank, kda, mla)?;
        self.local_bound[lane][rank] = true;
        Ok(binding)
    }

    pub fn allocate_io(&mut self, device: Device<'a>, rank: usize, lane: usize) -> Result<TokenIo<'a>> {
        let (layout, group) = self.check_io(rank, lane, device.id)?;
        let weights = self.global_owners[rank].upgrade().context("Kimi IO requires live admitted global weights")?;
        let stream = self.lane_readers[lane][rank].upgrade().context("Kimi IO requires a live admitted lane stream")?;
        let _owner = cuteafd_ffi::memory_ledger::owner(&group);
        let io = layout.allocate(device, stream, weights)?;
        self.io_allocated[lane][rank] = true;
        Ok(io)
    }

    fn check_io(&self, rank: usize, lane: usize, device: i32) -> Result<(&IoLayout, String)> {
        ensure!(rank < self.devices.len() && device == self.devices[rank] && lane < self.lanes as usize,
            "Kimi IO allocation differs from admitted rank/device/lane");
        ensure!(!self.io_allocated[lane][rank], "Kimi token IO already allocated");
        let layout = &self.io_layouts[rank];
        let demand = layout.demand(lane)?;
        let charges = self.placement.items[rank].iter().filter(|item| item.group == demand.group).collect::<Vec<_>>();
        ensure!(charges.len() == 1 && charges[0].category == demand.category
            && charges[0].basis == Basis::Exact && charges[0].bytes == demand.bytes,
            "Kimi token IO allocation differs from accepted native charge");
        Ok((layout, demand.group))
    }

    pub fn global_layout(&self, rank: usize) -> Result<&GlobalLayout> {
        self.global_layouts.get(rank).context("Kimi global rank outside TP2")
    }

    fn check_global(&self, rank: usize, device: i32) -> Result<&GlobalLayout> {
        ensure!(rank < self.devices.len() && device == self.devices[rank], "Kimi global upload differs from admitted device");
        ensure!(!self.global_uploaded[rank], "Kimi global weights already uploaded");
        let layout = &self.global_layouts[rank];
        let global = layout.shared_layout();
        let layers = self.layouts.iter().map(|pair| pair[rank].shared_layout()).collect::<Vec<_>>();
        let arena = cuteafd_loader_kimi_k3::families::kimi_k3::weight_layout::coordinator_arena(
            rank, &global, &layers.iter().collect::<Vec<_>>())?;
        reconcile_arena(rank, &arena, MemoryKind::Weights, &self.receipt.facts)?;
        Ok(layout)
    }

    pub fn allocate_lane(&mut self, device: Device<'a>, rank: usize, lane: usize) -> Result<Lane<'a>> {
        let (layout, group) = self.check_lane(rank, lane, device.id)?;
        let _owner = cuteafd_ffi::memory_ledger::owner(&group);
        let allocated = layout.allocate(device)?;
        self.lane_readers[lane][rank] = Rc::downgrade(&allocated.stream);
        self.lane_allocated[lane][rank] = true;
        Ok(allocated)
    }

    pub fn allocate_lane_on(&mut self, device: Device<'a>, rank: usize, lane: usize,
        stream: Rc<Stream<'a>>) -> Result<Lane<'a>> {
        let (layout, group) = self.check_lane(rank, lane, device.id)?;
        let _owner = cuteafd_ffi::memory_ledger::owner(&group);
        let allocated = layout.allocate_on(device, stream)?;
        self.lane_readers[lane][rank] = Rc::downgrade(&allocated.stream);
        self.lane_allocated[lane][rank] = true;
        Ok(allocated)
    }

    pub fn allocate_kda(&mut self, device: Device<'a>, rank: usize) -> Result<Rc<KdaBank<'a>>> {
        self.check_kda(rank, device.id)?;
        let readers = self.lane_readers.iter().map(|pair| pair[rank].upgrade()
            .context("Kimi KDA requires live admitted lane streams")).collect::<Result<Vec<_>>>()?;
        let bank = Rc::new(self.kda_layout.allocate(device, readers)?);
        self.kda_owners[rank] = Rc::downgrade(&bank);
        self.kda_allocated[rank] = true;
        Ok(bank)
    }

    pub fn allocate_mla(&mut self, device: Device<'a>, rank: usize) -> Result<Rc<CacheBank<'a>>> {
        let layout = self.check_mla(rank, device.id)?;
        let readers = self.lane_readers.iter().map(|pair| pair[rank].upgrade()
            .context("Kimi MLA requires live admitted lane streams")).collect::<Result<Vec<_>>>()?;
        let bank = Rc::new(match &self.bms_prefill {
            Some(pair) => layout.allocate_planned(device, readers, Some(&pair.owners[rank]))?,
            None => layout.allocate(device, readers)?,
        });
        self.mla_owners[rank] = Rc::downgrade(&bank);
        self.mla_allocated[rank] = true;
        Ok(bank)
    }

    fn check_mla(&self, rank: usize, device: i32) -> Result<&CacheLayout> {
        ensure!(rank < self.devices.len() && device == self.devices[rank], "Kimi MLA allocation differs from admitted device");
        ensure!(!self.mla_allocated[rank], "Kimi MLA bank already allocated");
        let layout = &self.mla_layouts[rank];
        for (group, expected) in [("records", layout.mla_reserved_bytes()),
            ("index records", layout.index_reserved_bytes())] {
            let charges = self.placement.items[rank].iter().filter(|item| item.group == group).collect::<Vec<_>>();
            ensure!(if expected == 0 { charges.is_empty() } else {
                charges.len() == 1 && charges[0].category == Category::Kv
                    && charges[0].basis == Basis::Exact && charges[0].bytes == expected
            }, "Kimi MLA allocation differs from accepted {group} charge");
        }
        Ok(layout)
    }

    fn check_kda(&self, rank: usize, device: i32) -> Result<()> {
        ensure!(rank < self.devices.len() && device == self.devices[rank], "Kimi KDA allocation differs from admitted device");
        ensure!(!self.kda_allocated[rank], "Kimi KDA bank already allocated");
        for demand in self.kda_layout.demands(rank as u8)? {
            let charges = self.placement.items[rank].iter().filter(|item| item.group == demand.group).collect::<Vec<_>>();
            ensure!(if demand.bytes == 0 { charges.is_empty() } else {
                charges.len() == 1 && charges[0].category == demand.category
                    && charges[0].basis == Basis::Exact && charges[0].bytes == demand.bytes
            }, "Kimi KDA allocation differs from accepted native pool charge");
        }
        Ok(())
    }

    fn check_lane(&self, rank: usize, lane: usize, device: i32) -> Result<(&LaneLayout, String)> {
        ensure!(rank < self.devices.len() && device == self.devices[rank] && lane < self.lanes as usize,
            "Kimi lane allocation differs from admitted rank/device/index");
        ensure!(!self.lane_allocated[lane][rank], "Kimi admitted lane already allocated");
        let layout = &self.lane_layouts[lane][rank];
        let demand = layout.demand(rank as u8, lane)?;
        let charges = self.placement.items[rank].iter().filter(|item| item.group == demand.group).collect::<Vec<_>>();
        ensure!(charges.len() == 1 && charges[0].category == demand.category
            && charges[0].basis == Basis::Exact && charges[0].bytes == demand.bytes,
            "Kimi lane allocation differs from accepted operand charge");
        Ok((layout, demand.group))
    }
}

/// The serving family layout of the shared host geometry (`KimiPrefix::layout`): parity-owned
/// units under Context attention.
fn host_prefix_layout(host: cuteafd_core::prefix::HostCacheGeometry, context: bool,
    open_page: cuteafd_core::prefix::OpenPageRows)
    -> Result<cuteafd_engine::prefix::FamilyLayout> {
    ensure!(host.unit_rows == MLA_PAGE_ROWS as u64, "Kimi host prefix unit rows");
    Ok(cuteafd_engine::prefix::FamilyLayout { open_page, page_rows: MLA_PAGE_ROWS, pages: 0,
        page_bytes: usize::try_from(host.page_bytes)?, mark_bytes: usize::try_from(host.mark_bytes)?,
        draft_bytes: 0, rule: super::mla::PREFIX_REUSE, mark_store: cuteafd_engine::prefix::MarkStore::Arena,
        page_owners: if context { cuteafd_engine::prefix::PageOwners::Parity } else { Default::default() },
        draft_page_bytes: usize::try_from(host.draft_page_bytes)? })
}

/// The host-tier geometry admission charges for `modes` over `ranks` physical owners: target
/// MLA units from `cache_format`'s records (parity-owned halves under Context), KDA plus
/// drafter window marks and the drafter's full-context pages; `KimiPrefix` rebuilds the same
/// from its live banks.
pub(super) fn host_geometry(cfg: &KimiK3Config, modes: &[LayerMode], ranks: usize, cache_format: cuteafd_core::MlaKvLayout,
    context: bool, draft: Option<&DraftLayout>) -> Result<cuteafd_core::prefix::HostCacheGeometry> {
    cuteafd_loader_kimi_k3::placement::families::kimi::host_prefix_geometry_for_modes(
        cfg, modes, ranks, cache_format, context, draft)
}

pub fn admit<'a, const RANKS: usize>(inputs: Inputs<'_, RANKS>) -> Result<Admission<'a>> {
    admit_with_prefill_and_host_memory(inputs, None, None)
}

pub(super) fn admit_with_prefill<'a, const RANKS: usize>(inputs: Inputs<'_, RANKS>,
    bindings: Option<[super::bms::ParityBinding<'a>; 2]>) -> Result<Admission<'a>> {
    admit_with_prefill_and_host_memory(inputs, bindings, None)
}

fn admit_with_prefill_and_host_memory<'a, const RANKS: usize>(mut inputs: Inputs<'_, RANKS>,
    bindings: Option<[super::bms::ParityBinding<'a>; 2]>,
    host_memory: Option<(u64, u64)>) -> Result<Admission<'a>> {
    ensure!(matches!(RANKS, 1 | 2), "Kimi admission physical rank count");
    let device_sampling = inputs.device_sampling;
    let cfg = inputs.cfg;
    let cache_format = inputs.cache_format;
    inputs.core.validate_runtime_groups(cfg)?;
    let core = inputs.core.clone();
    let devices = inputs.devices;
    let lanes = inputs.lanes as u64;
    let inputs_waves = inputs.waves;
    let spark_ranks = inputs.spark_ranks;
    let skip_routed_experts = inputs.skip_routed_experts;
    let unit_rows = cuteafd_loader_kimi_k3::families::kimi_k3::allocation::prefill_shape_with(inputs.rows, inputs.waves,
        inputs.unit_rows)?.unit_rows as usize;
    let mut lane_layouts = inputs.lane_layouts.iter().map(|pair| pair.to_vec()).collect::<Vec<_>>();
    let decode_rows = lane_layouts.first().and_then(|pair| pair.first()).map_or(64, |layout| layout.decode_rows);
    let mut shaped = lane_layouts.iter().enumerate().flat_map(|(lane, pair)| pair.iter().enumerate()
        .map(move |(rank, layout)| layout.shaped_owner(rank as u8, lane))).collect::<Result<Vec<_>>>()?;
    let state_slots = inputs.state_slots;
    let legacy_marks = inputs.prefix_marks;
    let final_tap = inputs.draft.as_ref().is_some_and(|draft| draft.needs_final_attn_res(cfg.layers));
    let global_layouts = GlobalLayout::ranks_with_core(cfg, &core, devices.len())?.into_iter()
        .map(|layout| layout.with_final_attn_res(cfg, final_tap)).collect::<Result<Vec<_>>>()?;
    let io_layouts = (0..devices.len()).map(|rank| IoLayout::for_ranks_rows(cfg, rank, inputs.rows, &core, devices.len(), decode_rows))
        .collect::<Result<Vec<_>>>()?;
    let rtx = inputs.rtx.take();
    let spark_budget = inputs.spark_budget.take();
    let pmul_host = std::mem::take(&mut inputs.pmul_host);
    let draft = inputs.draft.clone();
    let graph_reserve = inputs.startup.iter().any(|d| d.group == super::graphs::RESERVE);
    let graph_rows = unit_rows;
    let graph_slots = inputs.state_slots;
    let graph_verify = inputs.verify_rows;
    let context = inputs.context.clone();
    let prefix_args = inputs.prefix;
    let expert_usage = inputs.expert_usage;
    let vision=inputs.vision.take();
    let mut request = request(inputs)?;
    if let Some(layout) = &draft {
        for demand in layout.window_mark_demands((RANKS-1) as u8)? {
            if legacy_marks>0 {
                let mut total=demand;
                total.bytes=total.bytes.checked_mul(legacy_marks as u64).context("Kimi draft window marks overflow")?;
                request.fixed.push(total);
            }
        }
    }
    if let Some(inventory) = &rtx {
        ensure!(inventory.costs.len() == cfg.layers && inventory.costs.iter().all(|cost| cost.len() == RANKS),
            "Kimi expert inventory physical extent");
        for (layer, cost) in request.layers.iter_mut().zip(&inventory.costs) {
            if let Some(experts) = &mut layer.experts {
                if RANKS == 1 { experts.whole = cost[0]; }
                else { experts.half = [cost[0], cost[1]]; experts.tp2 = true; }
            }
        }
        let workspace = (inventory.workspace as u64).checked_mul(lanes).context("Kimi TP2 workspace overflow")?;
        if RANKS == 1 { request.expert_workspace = workspace; }
        else { request.tp2_workspace = [workspace; 2]; }
        request.onboard = inventory.layers;
        request.expert_gpus = RANKS;
        request.policy.expert_ownership = ExpertOwnership::Contiguous;
    }
    if let Some(budget) = &spark_budget { budget.constrain(&mut request)?; }
    use cuteafd_loader_kimi_k3::{placement::families::kimi, placement::families::kimi::ExpertProfile, placement::families::kimi::FixedOwner, placement::families::kimi::KimiRecipe, placement::families::kimi::SparkOwner};
    use cuteafd_loader_placement::placement::planner as contract;
    let placement_mode = request.attention_placement.unwrap_or(AttentionPlacement::Heads);
    let attention = request.layers.iter().map(|layer| {
        if RANKS == 1 { WHOLE }
        else if layer.kind != AttentionClass::Mla { LayerMode::HeadSplit }
        else { match placement_mode {
            AttentionPlacement::Heads => LayerMode::HeadSplit,
            AttentionPlacement::Context => LayerMode::ContextSplit,
            AttentionPlacement::Layers => LayerMode::Whole { gpu: 0, ffn: FfnMode::Split },
        } }
    }).collect::<Vec<_>>();
    let page_rows = if placement_mode == AttentionPlacement::Context { 128 } else { 64 };
    let maximum_pages = request.pool.maximum_tokens().div_ceil(page_rows);
    let routed = request.layers.iter().enumerate().filter_map(|(layer, demand)| demand.experts.is_some().then_some(layer)).collect::<Vec<_>>();
    let counts = match request.onboard {
        Onboard::Auto => (0..=routed.len()).collect::<Vec<_>>(),
        Onboard::Layers(count) => vec![count],
    };
    let arenas = if RANKS == 2 {
        let halves = routed.iter().map(|&layer| request.layers[layer].experts.as_ref().unwrap().half).collect::<Vec<_>>();
        kimi::tp2_arenas(&counts, request.tp2_workspace, &halves)?
    } else {
        let parts = routed.iter().map(|&layer| request.layers[layer].experts.as_ref().unwrap().whole).collect::<Vec<_>>();
        kimi::whole_arenas(&counts, request.expert_workspace, &parts)?
    };
    let mut records = vec![0; RANKS];
    let mut records_by_layer = vec![[0u64; 2]; cfg.layers];
    if RANKS == 2 && placement_mode == AttentionPlacement::Layers && cfg.mla_layers() > 0 {
        records.fill(cache_format.page_bytes(64, MLA_PAGE_ROWS) as u64);
    } else {
        for (index, (layer, mode)) in request.layers.iter().zip(&attention).enumerate() {
            for rank in 0..RANKS {
                let unit = if layer.kind != AttentionClass::Mla
                    || matches!(mode, LayerMode::Whole { gpu, .. } if usize::from(*gpu) != rank) {
                    0
                } else { cache_format.page_bytes(64, MLA_PAGE_ROWS) as u64 };
                records_by_layer[index][rank] = unit;
                records[rank] += unit;
            }
        }
    }
    let mut spark = Vec::new();
    let runtime = cuteafd_core::memory_layout::spark_runtime_reserve_bytes(0)
        .context("Spark reserve overflow")?;
    if let Some(budget) = &spark_budget {
        for rank in 0..budget.resident.len() {
            let owners = budget.overhead[rank].checked_sub(runtime)
                .context("Spark overhead excludes startup reserve")?;
            for &count in &counts {
                let active = count < budget.layers.len();
                spark.push(SparkOwner { load: budget.load_at(rank, count)?, count, rank,
                    experts: budget.resident_at(rank, count)?,
                    runtime: if active { runtime } else { 0 },
                    overhead: if active { owners } else { 0 } });
            }
        }
    }
    let mut fixed = request.fixed.iter().filter(|d| !(0..lanes).any(|lane|
        d.group == format!("Kimi lane {lane} native operands"))).map(FixedOwner::ready).collect::<Vec<_>>();
    if let Some(layout) = &context {
        shaped.push(kimi::ShapedOwner::Context { layout: layout.clone() });
    }
    // The post-module sample is declared once as an existing physical owner;
    // budgets are full capacities, not a second free-memory subtraction.
    for rank in 0..RANKS {
        let Baseline::Measured { free_bytes } = request.inventory.gpus[rank].baseline else { unreachable!() };
        fixed.push(FixedOwner { rank: rank as u8, category: Category::Runtime,
            group: cuteafd_loader_kimi_k3::families::kimi_k3::allocation::CONTEXT_MEASURED.into(),
            bytes: request.inventory.gpus[rank].capacity_bytes.saturating_sub(free_bytes), weights: 0,
            lifetime: contract::Lifetime::RESIDENT, basis: Basis::Exact });
    }
    let mut recipe = KimiRecipe { pmul_host, pmul_rtx: rtx.as_ref().and_then(|inventory| inventory.pmul), pool: request.pool, vision: None, expert_usage: kimi::usage_geometry(cfg, expert_usage), context: request.pool.compiled_context(), gpus: RANKS,
        placement: placement_mode, attention,
        prefill: contract::PrefillShape { rows: unit_rows as u64, waves: inputs_waves as u64 },
        lanes, spark_links: spark_ranks > 0, hop_spec: request.hops.clone(),
        peer_row_bytes: request.context_buffers.query_row_bytes + request.context_buffers.partial_row_bytes,
        maximum_pages, records_per_page: records, records_by_layer,
        index_bytes_per_page: cfg.dsa.map_or(0, |index| (MLA_PAGE_ROWS * (index.head_dim + 4)) as u64),
        layer_attention: request.layers.iter().map(|layer| layer.weights).collect(),
        first_moe: routed.first().copied().unwrap_or(cfg.layers),
        kinds: request.layers.iter().map(|layer| layer.kind).fold(Vec::new(), |mut kinds, kind| {
            if !kinds.contains(&kind) { kinds.push(kind); } kinds
        }),
        experts: (!routed.is_empty()).then_some(ExpertProfile { layers: routed, destination: (0..RANKS as u8).collect(), counts,
            rank_sets: vec![(0..spark_ranks as u8).collect()] }),
        arenas, spark,
        links: kimi::production_links((RANKS - 1) as u8, spark_ranks, lanes,
            contract::PrefillShape { rows: unit_rows as u64, waves: inputs_waves as u64 },
            crate::shared::placement::spark_rings(cuteafd_transport::TcpTransportConfig::default().max_frame_bytes)?,
            cuteafd_core::spark_reply::requested())?,
        draft: draft.as_ref().map(|layout| kimi::draft_layout_facts(layout, page_rows, maximum_pages, (RANKS - 1) as u8)).transpose()?,
        fixed, shaped, owners: Vec::new(),
    };
    recipe.arena_padding(cfg, &core)?;
    if let Some(layout) = &draft { recipe.draft_homes(layout, &core)?; }
    recipe.blas_owners(crate::shared::target_head::TargetHead::configured().blas_head(
        core.get_weight("language_model.lm_head").is_none()))?;
    let modes = recipe.resolved_attention();
    let bms_prefill = bindings.map(|bindings| -> Result<_> {
        ensure!(RANKS == 2 && lanes == 1 && cache_format.is_bms() && context.is_some()
            && placement_mode == AttentionPlacement::Context && !graph_reserve
            && draft.is_none() && decode_rows == 64 && legacy_marks > 0
            && lane_layouts[0].iter().all(|lane| lane.metadata_banks() == lane.rows.div_ceil(unit_rows) + 1),
            "Kimi BMS private admission requires singleton eager TP2 Context prefill");
        let layers = modes.iter().enumerate().filter_map(|(i, mode)|
            (*mode == LayerMode::ContextSplit).then_some(i)).collect::<Vec<_>>();
        let owner = |rank: usize| KimiBmsOwners::new(cache_format, rank, layers.clone(),
            state_slots, legacy_marks, decode_rows, unit_rows, lane_layouts[0][rank].metadata_banks(), true)?
            .context("Kimi BMS resident owners");
        let owners = [owner(0)?, owner(1)?];
        for plan in &owners {
            for allocation in plan.allocations()? {
                let bytes = planner::ByteCurve::fixed(allocation.bytes, maximum_pages);
                recipe.owners.push(planner::Component::allocation(allocation, bytes, false, maximum_pages));
            }
        }
        Ok(BmsPrefill { bindings, owners })
    }).transpose()?;
    let prepared_graph_set = (graph_reserve && (RANKS != 2 || placement_mode != AttentionPlacement::Layers)).then(|| super::graphs::inventory_with_context(cfg, lanes as usize, graph_rows,
        graph_slots, graph_verify, RANKS,
        |rank, layer| !matches!(modes[layer], LayerMode::Whole { gpu, .. } if usize::from(gpu) != rank),
        |layer| modes[layer] == LayerMode::ContextSplit,
        context.as_ref().map(|layout| layout.decode()))).transpose()?;
    ensure!(request.pool_bounded.is_empty(), "Kimi has no pool-bounded native owners");
    let cards = request.inventory.gpus.iter().map(|gpu| (gpu.capacity_bytes,
        cuteafd_ffi::coordinator_gpu_budget().map_or(gpu.capacity_bytes, |limit| limit.0.min(gpu.capacity_bytes))))
        .collect::<Vec<_>>();
    let sparks = spark_budget.as_ref().map_or_else(Vec::new, |budget| (0..budget.resident.len()).map(|rank| budget.rank_budget(rank)).collect());
    let mut budgets = kimi::budgets(&cards, request.inventory.gpus[0].reserve_bytes, &vec![0; RANKS], &sparks)?;
    let (host_total, host_available) = match host_memory {
        Some(memory) => memory,
        None => cuteafd_loader_io::formats::mapped_preload::host_memory()?,
    };
    let host = host_geometry(cfg, &modes, RANKS, cache_format, placement_mode == AttentionPlacement::Context, draft.as_ref())?;
    let host_layout = host_prefix_layout(host,
        placement_mode == AttentionPlacement::Context,
        cuteafd_core::prefix::OpenPageRows::of(cache_format.is_bms(), legacy_marks > 0))?;
    let resolved_host = match prefix_args {
        Some(args) => {
            args.reject_spark_placement("local-only retained-prefix host tier")?;
            let explicit = match args.host_cache_bytes {
                crate::shared::prefix::HostBudget::Auto => None,
                crate::shared::prefix::HostBudget::Bytes(bytes) => Some(bytes),
            };
            let resolved = kimi::resolve_host_prefix(host, kimi::HostPrefixRequest {
                explicit,
                prefix_entries: args.prefix_cache_entries as u64,
                context: request.pool.context(),
                concurrency: graph_slots as u64,
                host_total,
            })?;
            if explicit.is_none() && args.prefix_cache_entries > 0 {
                let chunk = host.chunk_bytes();
                let required = host.required_bytes(request.pool.context().configured(), graph_slots as u64, chunk)
                    .context("invalid geometry or overflow for automatic host prefix budget")?;
                if resolved.quota_bytes == 0 {
                    let min_bytes = host.min_bytes(chunk).unwrap_or(0);
                    tracing::warn!(
                        required_bytes = required,
                        available_bytes = host_available,
                        total_bytes = host_total,
                        min_bytes,
                        "automatic retained-prefix host cap is below minimum usable size; disabling host tier and retaining prefixes on device"
                    );
                } else {
                    tracing::info!(
                        required_bytes = required,
                        resolved_bytes = resolved.quota_bytes,
                        available_bytes = host_available,
                        total_bytes = host_total,
                        headroom_bytes = args.host_cache_headroom_bytes,
                        "automatic retained-prefix host budget (does not add active KV capacity)"
                    );
                }
            }
            Some((args, resolved))
        }
        None => None,
    };
    recipe.owners.push(kimi::host_prefix_owner(
        resolved_host.map_or(0, |(_, resolved)| resolved.quota_bytes),
        maximum_pages,
    ));
    let rows = lane_layouts[0][0].rows();
    let scoring_bytes = kimi::host_scoring_bytes(rows.min(decode_rows), rows, cfg.vocab_size)?;
    recipe.add_selector(rows.min(decode_rows), cfg.vocab_size, device_sampling)?;
    recipe.owners.push(kimi::host_scoring_owner(scoring_bytes, maximum_pages));
    recipe.owners.push(kimi::host_upload_owner(maximum_pages));
    recipe.owners.extend(kimi::stream_slab_owners_with_block(RANKS,maximum_pages,
        matches!(draft,Some(DraftLayout::BlockTp2 { .. })))?);
    recipe.owners.extend(kimi::native_load_owners(&core, RANKS, maximum_pages)?);
    let mut host_budget = kimi::host_budget(host_total, host_available);
    host_budget.headroom = host_budget.headroom.max(prefix_args.map_or(0, |args| args.host_cache_headroom_bytes));
    budgets.push(host_budget);
    if let Some((inventory,mode,copies,cache))=&vision {
        let hardware=cuteafd_loader_plan::plan::encoder::EncoderHardware {v41:false,
            gpus:cards.iter().map(|(_,bytes)|cuteafd_loader_plan::plan::encoder::EncoderGpuBudget {free_bytes:*bytes,kv_target_bytes:0}).collect(),
            sparks:sparks.iter().enumerate().map(|(rank,&bytes)|cuteafd_loader_plan::plan::encoder::EncoderSparkBudget {
                rank,host:format!("spark{rank}"),idle:false,expert_bytes:0,free_bytes:bytes}).collect()};
        recipe.vision=Some(cuteafd_loader_plan::placement::still_encoder::StillEncoder::new(inventory.clone(),*mode,*copies,&hardware,*cache)?);
    }
    let admitted = recipe.admit(kimi::request(request.pool.context(), request.pool.requested(), request.onboard,
        recipe.prefill, contract::Operation::Serving, request.resident_weight_limit.unwrap_or(ResidentWeights::DEFAULT_LIMIT),
        cuteafd_core::spark_reply::requested()), budgets)?;
    tracing::info!(phases = ?admitted.solved.phases, "Kimi admitted per-phase physical ledger");
    cuteafd_loader_placement::placement::reserve::log_plan(&admitted.solved, "kimi_k3");
    let placement = admitted.placement;
    cuteafd_bench::context::ResolvedSettings::placement(&placement).publish();
    cuteafd_bench::context::set_resolved("decode-rows", &decode_rows.to_string());
    let mark_selection = MarkSelection { legacy_slots: legacy_marks as u64, slots: legacy_marks as u64, reduction_reason: None };
    let pool_tokens = usize::try_from(placement.pool_tokens)?;
    let served = usize::try_from(admitted.solved.served_context())?;
    let host_prefix = match resolved_host {
        Some((args, resolved)) if resolved.quota_bytes > 0 => {
            let config = args.host_config_for(host_layout, served, resolved.quota_bytes)?;
            let conversations_max_context = host.conversations(resolved.quota_bytes, served as u64, config.chunk_bytes);
            let conversations_50k = host.conversations(resolved.quota_bytes, 50_000, config.chunk_bytes);
            tracing::info!(mark_bytes = host_layout.mark_bytes, host_bytes = resolved.quota_bytes,
                conversations_max_context, conversations_50k,
                "retained-prefix conversation capacity (two marks per conversation)");
            if conversations_50k < graph_slots as u64 + 4 {
                tracing::warn!(conversations_50k, desired = graph_slots + 4,
                    "host prefix quota holds fewer 50K conversations than concurrency plus four");
            }
            Some(config)
        }
        _ => None,
    };
    let context = context.map(|layout| layout.with_served_context(served)).transpose()?;
    for layout in lane_layouts.iter_mut().flatten() { layout.resolve_context(served)?; }
    let draft = draft.map(|layout| layout.with_pool_tokens(pool_tokens)).transpose()?;
    let graph_set = if graph_reserve && RANKS == 2 && placement_mode == AttentionPlacement::Layers {
        Some(super::graphs::inventory_with_context(cfg, lanes as usize, graph_rows, graph_slots,
            graph_verify, RANKS,
            |rank, layer| !matches!(placement.layers[layer].mode, LayerMode::Whole { gpu, .. } if usize::from(gpu) != rank),
            |_| false, None)?)
    } else { prepared_graph_set };
    if let Some(graphs) = &graph_set { super::graphs::check_placement_for_ranks(cfg, &placement, &graphs.keys, RANKS)?; }
    if let Some(budget) = &spark_budget {
        for rank in 0..budget.resident.len() {
            let bytes = budget.rank_bytes(rank, placement.onboard_layers)?;
            ensure!(bytes <= budget.rank_budget(rank), "Kimi selected Spark working set exceeds estimated budget");
            tracing::info!(rank, retained_bytes = bytes, budget_bytes = budget.rank_budget(rank),
                reserve = "estimated; pending load/steady census", "Kimi Spark budget selection");
        }
    }
    let kda_layout = KdaLayout::for_ranks_rows(cfg, state_slots, usize::try_from(mark_selection.slots)?, lanes as usize, RANKS, decode_rows)?;
    tracing::info!(selection = %mark_selection.summary(), "Kimi retained mark admission");
    if RANKS == 1 { SINGLE.check(&placement)?; } else { EXECUTOR.check(&placement)?; }
    let layouts = placement.layers.iter().enumerate().map(|(layer, assignment)|
        LayerLayout::ranks_with_core(cfg, layer, assignment.mode, &core, devices.len())).collect::<Result<Vec<_>>>()?;
    for rank in 0..RANKS {
        let global = global_layouts[rank].shared_layout();
        let rank_layers = layouts.iter().map(|pair| pair[rank].shared_layout()).collect::<Vec<_>>();
        let arena = cuteafd_loader_kimi_k3::families::kimi_k3::weight_layout::coordinator_arena(
            rank, &global, &rank_layers.iter().collect::<Vec<_>>())?;
        reconcile_arena(rank, &arena, MemoryKind::Weights, &admitted.solved.facts)?;
    }
    let layer_owners = vec![vec![Weak::new(); devices.len()]; layouts.len()];
    let layer_uploaded = vec![vec![false; devices.len()]; layouts.len()];
    let local_bound = vec![vec![false; devices.len()]; lane_layouts.len()];
    let lane_allocated = vec![vec![false; devices.len()]; lane_layouts.len()];
    let io_allocated = vec![vec![false; devices.len()]; lane_layouts.len()];
    let lane_readers = vec![vec![Weak::new(); devices.len()]; lane_layouts.len()];
    let mla_layouts = (0..devices.len()).map(|rank| CacheLayout::for_ranks(cfg, &placement, rank, cache_format, devices.len()))
        .collect::<Result<Vec<_>>>()?;
    let vision=recipe.vision.as_ref().and_then(|v|v.admitted(&admitted.solved));
    let media_cache_bytes=recipe.vision.as_ref().map_or(0,|v|v.media_cache);
    if let Some(pair) = &bms_prefill {
        for (rank, owner) in pair.owners.iter().enumerate() {
            ensure!(mla_layouts[rank].bms_owners(state_slots, legacy_marks, decode_rows, unit_rows,
                lane_layouts[0][rank].metadata_banks())?.as_ref() == Some(owner),
                "Kimi BMS resolved cache geometry differs from owner plan");
            for expected in owner.allocations()? {
                let mut found = admitted.solved.facts.allocations.iter().filter(|a| a.id == expected.id);
                ensure!(found.next() == Some(&expected) && found.next().is_none(),
                    "Kimi BMS owner absent, duplicated or changed by solver: {}", expected.id);
            }
        }
    }
    let admission = Admission { bms_prefill, vision,media_cache_bytes,receipt: admitted.solved, expert_usage: recipe.expert_usage.clone(), placement, host_prefix, mark_selection, graph_set, rtx, rtx_loaded: false, draft, draft_allocated: false, draft_marks_allocated: false, context, context_allocated: false, cfg: cfg.clone(), core, layouts, layer_owners, layer_uploaded, local_bound,
        skip_routed_experts, devices: devices.to_vec(), lanes, spark_ranks, waves: inputs_waves, unit_rows, lane_layouts, lane_allocated, lane_readers,
        kda_layout, kda_allocated: vec![false; devices.len()], kda_owners: vec![Weak::new(); devices.len()],
        mla_layouts, mla_allocated: vec![false; devices.len()], mla_owners: vec![Weak::new(); devices.len()],
        global_layouts, global_uploaded: vec![false; devices.len()], global_owners: vec![Weak::new(); devices.len()],
        io_layouts, io_allocated, spark_connected: vec![false; lanes as usize], spark_links: recipe.links.clone() };
    for rank in 0..RANKS {
        admission.check_kda(rank, devices[rank])?;
        admission.check_mla(rank, devices[rank])?;
        admission.check_global(rank, devices[rank])?;
        for lane in 0..lanes as usize { admission.check_io(rank, lane, devices[rank])?; }
    }
    if let Some(home) = draft::home(&admission.placement) { admission.check_draft(devices[usize::from(home)])?; }
    Ok(admission)
}

fn hop_spec(hidden: usize, rows: usize, lanes: usize) -> HopSpec {
    hop_spec_for_ranks(hidden, rows, lanes, 2)
}

fn hop_spec_for_ranks(hidden: usize, rows: usize, lanes: usize, ranks: usize) -> HopSpec {
    HopSpec { storage: HopStorage::ReceiveSlots, row_bytes: (hidden * 2) as u64,
        rows: rows as u64, lanes: lanes as u64, entry_gpu: 0, head_gpu: (ranks - 1) as u8,
        terminal: if ranks == 1 { TerminalHome::AttentionOwner } else { TerminalHome::Replicated } }
}

fn request<const RANKS: usize>(mut i: Inputs<'_, RANKS>) -> Result<PlacementRequest> {
    ensure!(matches!(RANKS, 1 | 2), "Kimi request physical rank count");
    if RANKS == 2 { i.attention = Some(cuteafd_loader_kimi_k3::families::kimi_k3::resolve_attention(i.attention, RANKS)); }
    let cfg = i.cfg;
    ensure!(cfg.layers > 0 && cfg.layers == cfg.attention.len() && cfg.layers == cfg.dense.len(),
        "Kimi admission layer inventory differs from checkpoint");
    ensure!((RANKS == 1 || i.peer_access) && if i.skip_routed_experts {
        i.spark_ranks == 0 && i.rtx.is_none() && i.spark_budget.is_none() && !i.expert_usage && i.draft.is_none()
    } else { (1..=8).contains(&i.spark_ranks) },
        "Kimi admission requires real experts, or an explicit peer-free skipped-routed golden without expert owners/drafter");
    ensure!(i.devices.iter().all(|device| *device >= 0) && (RANKS == 1 || i.devices[0] != i.devices[1]),
        "Kimi admitted devices must be distinct CUDA ordinals");
    ensure!(i.context.is_some() == (i.attention == Some(AttentionPlacement::Context)),
        "Kimi context requires its validated native layout, and other placements must not allocate it");
    ensure!((1..=cuteafd_core::concurrency::state_slots(cuteafd_core::concurrency::MAX_CONCURRENCY) as usize).contains(&i.state_slots)
        && (1..=cuteafd_loader_kimi_k3::families::kimi_k3::allocation::LANE_ROWS_MAX).contains(&i.rows)
        && (1..=2).contains(&i.lanes), "Kimi native admission slot/prefix/row/lane geometry");
    let unit = cuteafd_loader_kimi_k3::families::kimi_k3::allocation::prefill_shape_with(i.rows, i.waves, i.unit_rows)?
        .unit_rows as usize;
    ensure!(cfg.kda_heads == 96 && cfg.kda_head_dim == 128 && cfg.kda_conv == 4
        && cfg.mla_record_values() * 2 == MLA_RECORD_BYTES, "Kimi native state/cache geometry");
    ensure!(i.gpus.iter().all(|gpu| matches!(gpu.baseline, Baseline::Measured { .. })),
        "Kimi runtime admission needs post-module CUDA samples");
    // Only selected-program code and startup graphs may be explicitly Estimated.
    // Neither exception permits guessed weight/workspace payloads.
    ensure!(i.fixed.iter().all(|d| (d.gpu as usize) < RANKS && (d.basis != Basis::Estimated
            || (d.group == cuteafd_loader_kimi_k3::families::kimi_k3::allocation::CODE_OWNER
                && d.category == Category::Runtime
                && d.lifetime == cuteafd_core::memory_layout::ItemLifetime::ReadyResident)))
        && i.startup.iter().all(|d| (d.gpu as usize) < RANKS && (d.basis != Basis::Estimated
            || (d.group == super::graphs::RESERVE && d.category == Category::Runtime
                && d.lifetime == cuteafd_core::memory_layout::ItemLifetime::ReadyResident)))
        && i.pool_bounded.iter().all(|d| (d.gpu as usize) < RANKS && d.basis != Basis::Estimated),
        "Kimi runtime admission allows estimates only for selected-program code and startup graphs");
    ensure!(i.lane_layouts.len() == i.lanes && i.lane_layouts.iter().flatten()
        .all(|layout| layout.rows() == i.rows && layout.unit == unit),
        "Kimi lane operand layouts differ from executor geometry");
    let decode_rows = i.lane_layouts[0][0].decode_rows;
    ensure!(i.lane_layouts.iter().flatten().all(|layout| layout.decode_rows == decode_rows),
        "Kimi lanes must share the decode row capacity");
    let context = i.lane_layouts[0][0].max_context();
    if let Some(layout) = &i.context {
        ensure!(RANKS == 2 && i.lanes == 1 && cfg.mla_layers() > 0,
            "Kimi context requires two physical ranks, one retained lane and MLA layers");
        let expected = layout.buffers();
        ensure!(expected.compiled_extent == context as u64
            && expected.staging_unit_bytes == i.cache_format.page_bytes(64, MLA_PAGE_ROWS) as u64
            && expected.lanes == i.lanes as u64,
            "Kimi context layout differs from admitted cache extent/format/lanes");
        for name in layout.metadata_names() {
            let (_, bytes) = layout.metadata_extent(name, i.lane_layouts[0][0].metadata_banks() - 1)?;
            ensure!(bytes > 0, "Kimi context metadata bank is empty");
        }
    }
    ensure!(i.lane_layouts.iter().flatten().all(|layout| layout.max_context() == context),
        "Kimi lanes must share the compiled context extent");
    if let Some(layout) = &i.draft {
        layout.validate_capacity(i.state_slots,i.rows,context,i.cache_format)?;
        ensure!(layout.target_hidden() == cfg.hidden && layout.target_vocab() == cfg.vocab_size
            && layout.target_taps().iter().all(|&layer| layer < cfg.layers),
            "Kimi drafter taps, embedding or vocabulary differ from target inventory");
    }
    let mut fixed = i.fixed;
    // Solver startup phases are transient peaks. Captured executables survive
    // readiness, so retain their validated reserve beside the live KV pool.
    let (graphs, mut startup): (Vec<_>, Vec<_>) = i.startup.iter().cloned()
        .partition(|d| d.group == super::graphs::RESERVE);
    for graph in graphs {
        ensure!(!fixed.iter().any(|d| d.gpu == graph.gpu && d.group == graph.group),
            "Kimi startup graph reserve supplied twice");
        fixed.push(graph);
    }
    for layout in GlobalLayout::ranks_with_core(cfg, &i.core, RANKS)? {
        let layout = layout.with_final_attn_res(cfg, i.draft.as_ref().is_some_and(|draft| draft.needs_final_attn_res(cfg.layers)))?;
        let demand = layout.demand()?;
        ensure!(!fixed.iter().chain(&i.startup).any(|item| item.gpu == demand.gpu && item.group == demand.group),
            "Kimi global weight charge supplied twice");
        fixed.push(demand);
    }
    for (lane, pair) in i.lane_layouts.iter().enumerate() {
        for (rank, layout) in pair.iter().enumerate() {
            let demand = layout.demand(rank as u8, lane)?;
            ensure!(!fixed.iter().chain(&i.startup).any(|item| item.gpu == demand.gpu && item.group == demand.group),
                "Kimi lane operand charge supplied twice");
            fixed.push(demand);
        }
    }
    for lane in 0..if i.skip_routed_experts { 0 } else { i.lanes } {
        let demand = super::spark::admitted_demand_on(i.waves, unit, lane, i.spark_ranks, RANKS - 1,
            cuteafd_core::SparkReplyFormat::resolve(cuteafd_core::spark_reply::requested().prefill, false))?;
        ensure!(!fixed.iter().chain(&i.startup).any(|item| item.gpu == demand.gpu && item.group == demand.group),
            "Kimi Spark intake charge supplied twice");
        fixed.push(demand);
    }
    for rank in 0..RANKS {
        let layout = IoLayout::for_ranks_rows(cfg, rank, i.rows, &i.core, RANKS, decode_rows)?;
        for lane in 0..i.lanes {
            let demand = layout.demand(lane)?;
            ensure!(!fixed.iter().chain(&i.startup).any(|item| item.gpu == demand.gpu && item.group == demand.group),
                "Kimi token IO charge supplied twice");
            fixed.push(demand);
        }
    }
    let kda = KdaLayout::for_ranks_rows(cfg, i.state_slots, i.prefix_marks, i.lanes, RANKS, decode_rows)?;
    for rank in 0..RANKS {
        for demand in kda.demands(rank as u8)? {
            ensure!(!fixed.iter().chain(&i.startup).any(|item| item.gpu == demand.gpu && item.group == demand.group),
                "Kimi KDA pool charge supplied twice");
            fixed.push(demand);
        }
    }
    let mut movables = Vec::new();
    if let Some(layout) = &i.draft {
        let (demand, peak) = layout.demands((RANKS - 1) as u8)?;
        ensure!(demand.owned.iter().chain(std::iter::once(&peak)).all(|draft|
            !fixed.iter().chain(&startup).any(|item| item.group == draft.group)),
            "Kimi drafter charge supplied twice");
        movables.push(demand.movable(RANKS)?);
        startup.push(peak);
    }
    let mut layers = Vec::with_capacity(cfg.layers);
    for layer in 0..cfg.layers {
        let mla = cfg.attention[layer] == KimiAttention::Mla;
        let (whole, split_attention) = if RANKS == 1 {
            let layouts = LayerLayout::ranks_with_core(cfg, layer, WHOLE, &i.core, 1)?;
            (layouts[0].bytes()? as u64, [0; 2])
        } else {
            let split = LayerLayout::pair_with_core(cfg, layer, LayerMode::HeadSplit, &i.core)?;
            let mut attention = [0; 2];
            for rank in 0..2 {
                attention[rank] = split[rank].attention_bytes()? as u64;
                let weights = split[rank].bytes()? as u64 - attention[rank];
                fixed.push(Demand::new(rank as u8, Category::Weights,
                    format!("Kimi layer {layer} TP2 FFN/residual/router/latent"),
                    weights, Basis::Exact).with_resident_weights(ResidentWeights(weights)));
            }
            let whole = if mla {
                LayerLayout::pair_with_core(cfg, layer,
                    LayerMode::Whole { gpu: 0, ffn: FfnMode::Split }, &i.core)?[0].attention_bytes()? as u64
            } else { 0 };
            (whole, attention)
        };
        let record = if mla { i.cache_format.page_bytes(64, MLA_PAGE_ROWS) as u64 } else { 0 };
        let index = if mla { cfg.dsa.map_or(0, |index| (MLA_PAGE_ROWS * (index.head_dim + 4)) as u64) } else { 0 };
        let unit = record + index;
        layers.push(LayerDemand { kind: if mla { AttentionClass::Mla } else { AttentionClass::Kda },
            weights: ModeBytes { whole, split: split_attention },
            kv_unit: KvDemand { unit_bytes_whole: unit, unit_bytes_split: [unit; 2],
                unit_bytes_context: (mla && i.context.is_some()).then_some([record / 2 + index; 2]) },
            fixed_bytes: ModeBytes::default(), extra: vec![], context_indexer: false, colocate: None,
            // admit() installs the checkpoint's TP2 rank-slice costs before solve.
            experts: (!i.skip_routed_experts && !cfg.dense[layer]).then_some(ExpertCost { whole: Bytes2::default(),
                half: [Bytes2::default(); 2], tp2: false, whole_supported: true, spark_ok: true }),
            modes: if RANKS == 1 { vec![WHOLE] } else if mla { MODES.to_vec() } else { vec![LayerMode::HeadSplit] } });
    }
    let cards = i.gpus.map(|gpu| gpu.capacity_bytes);
    let mut facts = cuteafd_loader_placement::placement::PoolFacts::new(i.serving_context, i.requested_pool, MLA_PAGE_ROWS as u64);
    facts.memory = vec![cuteafd_loader_placement::placement::PoolMemory {
        available_bytes: cards.iter().sum(),
        bytes_per_unit: cfg.mla_layers() as u64 * i.cache_format.page_bytes(64, MLA_PAGE_ROWS) as u64,
    }];
    let pool = cuteafd_loader_placement::placement::prepare_pool(facts)?;
    Ok(PlacementRequest {
        resident_weight_limit: Some(i.resident_weight_limit), inventory: Inventory { gpus: i.gpus.to_vec(), spark_ranks: i.spark_ranks, peer_access: i.peer_access },
        attention_placement: i.attention, context_buffers: i.context.as_ref().map_or_else(ContextBuffers::default, |layout| layout.buffers()), layers_first_gpu: 0,
        pool, layers, pool_overhead: vec![0; RANKS], pool_bounded: i.pool_bounded, fixed, startup, movables,
        expert_workspace: 0, tp2_workspace: [0; 2], onboard: Onboard::Layers(0), expert_gpus: 0, minimum_expert_layers: 0,
        policy: LayerPolicy { default: if RANKS == 1 { vec![WHOLE] } else { vec![LayerMode::HeadSplit] }, ownership: LayerOwnership::Ranges,
            attention: [(KimiAttention::Mla, AttentionClass::Mla, AttentionPlacement::Layers),
                (KimiAttention::Kda, AttentionClass::Kda, if RANKS == 1 { AttentionPlacement::Layers } else { AttentionPlacement::Heads })].into_iter()
                .filter(|(kind, _, _)| cfg.attention.contains(kind))
                .map(|(_, class, placement)| (class, placement)).collect(),
            ..Default::default() },
        hops: hop_spec_for_ranks(cfg.hidden, unit, i.lanes, RANKS), executor: if RANKS == 1 { SINGLE } else { EXECUTOR } })
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// The decode rows run on one reduction recipe (#951), and the runtime asks for exactly the
    /// workspace the planner charged (`plan_rtx_for_ranks`), at every unit size.
    #[test]
    fn canonical_decode_keeps_the_planned_expert_workspace_and_refuses_another_recipe() -> Result<()> {
        use crate::shared::experts::{exl3::execution::Exl3Prefill, rtx::{exl3::Exl3Tp2, RtxSelectionPolicy}};
        use cuteafd_core::{ExpertGeometry, Exl3RowPolicy};
        let root = tempfile::tempdir()?;
        let policy = Exl3RowPolicy::for_geometry(ExpertGeometry::KIMI_K3);
        for ranks in [1usize, 2] {
            let package = root.path().join(format!("exl3/exl3-kimik3-k23/rtx-tp{ranks}"));
            let write = |capacity: u32, tile: [u32; 4]| -> Result<()> {
                let directory = package.join(format!("m{capacity}"));
                std::fs::create_dir_all(&directory)?;
                let decode = capacity <= 128;
                let mut manifest = serde_json::json!({"hidden": 3584, "intermediate": 3072 / ranks, "experts": 896,
                    "top_k": 16, "capacity": capacity, "output_dtype": "fp32", "activation": "situ", "bits": [2, 3],
                    "input_format": "e4m3_k32", "tile": tile, "decode_capacity": decode,
                    "trellis_lut": {"bytes": 32}, "buffers": {
                        "scratch": {"allocation": "scratch", "bytes": u64::from(capacity) * 64 * ranks as u64,
                            "dtype": "f32", "zero_on_create": false},
                        "state": {"allocation": "state", "bytes": 16, "dtype": "i32", "zero_on_create": true}}});
                if !decode { manifest["route_block"] = 64.into(); }
                Ok(std::fs::write(directory.join("v41_exl3.json"), serde_json::to_vec(&manifest)?)?)
            };
            for capacity in policy.capacities(4096)? { write(capacity, [64, 256, 64, 256])?; }
            let runtime = |rows: usize, selection: RtxSelectionPolicy| Exl3Tp2::allocation_sizes_for_selection(
                &package, 3584, rows, policy, selection, Exl3Tp2::input_format_for(ExpertGeometry::KIMI_K3), Exl3Prefill::A16);
            for rows in [1, 2, 16, 17, 64, 80, 81, 128, 129, 256, 1024, 2048, 2752, 4096] {
                let canonical = runtime(rows, RtxSelectionPolicy::CanonicalDecode)?;
                assert_eq!(canonical, runtime(rows, RtxSelectionPolicy::FirstCapacity)?, "{rows} rows, {ranks} ranks");
                assert_eq!(canonical.iter().sum::<usize>() as u64,
                    cuteafd_loader_kimi_k3::families::kimi_k3::allocation::expert_workspace_for_ranks(&package, rows, ranks)?,
                    "{rows} rows, {ranks} ranks");
            }
            // FirstCapacity would launch these without a word.
            for capacity in [80, 128] { write(capacity, [128, 128, 64, 256])?; }
            assert!(runtime(128, RtxSelectionPolicy::FirstCapacity).is_ok());
            assert!(runtime(128, RtxSelectionPolicy::CanonicalDecode).is_err());
        }
        Ok(())
    }

    /// G9 candidate geometry only. The real checkpoint and immutable prompt
    /// boundaries drive the all-layer ContextSplit plan. The existing host
    /// slab allocator receives no payloads or physical pinned memory.
    /// This does not call BMS serving admission or emulate a restored state.
    #[test]
    #[ignore = "requires authentic Kimi capture packet; CPU-only geometry/slab preflight"]
    fn real_bms_g9_host_layout_preflight() -> Result<()> {
        use crate::shared::prefix::{PrefixArgs, budget::HostMemory};
        use clap::Parser;
        use cuteafd_core::MlaKvLayout;
        use cuteafd_engine::prefix::PageOwners;
        use cuteafd_hostcache::pool::{Class, SlabPool, testing::FakePinned};
        use cuteafd_loader_kimi_k3::{families::kimi_k3::kda::cache_geometry_for_ranks, families::kimi_k3::records::DraftKv, families::kimi_k3::records::KvFormats};
        use std::{fs, path::PathBuf};

        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            prefix: PrefixArgs,
        }
        let args = Cli::try_parse_from(["test", "--prefix-cache-entries", "8", "--host-cache-bytes", "auto",
            "--host-cache-placement", "local", "--host-cache-evict-tokens", "65",
            "--host-cache-min-tokens", "1"])?.prefix;
        let path = PathBuf::from(std::env::var("CUTEAFD_KIMI_BMS_CAPTURE_PACKET")?);
        let (packet, _, _) = super::super::bms::capture::packet(&path, 129)?;
        let view = super::super::bms::capture::check_view(&packet)?;
        let cfg_path = PathBuf::from(packet["snapshot"].as_str().context("checkpoint")?).join(view.config_name());
        let cfg = KimiK3Config::from_hf(&serde_json::from_slice(&fs::read(cfg_path)?)?)?;
        cfg.release_geometry()?;
        assert_eq!(cfg.dsa.is_some(), packet["family"] == "kimik31");

        let modes = cfg.attention.iter().map(|kind| if *kind == KimiAttention::Mla {
            LayerMode::ContextSplit
        } else { LayerMode::HeadSplit }).collect::<Vec<_>>();
        let first_mla = cfg.attention.iter().position(|kind| *kind == KimiAttention::Mla).unwrap();
        let layers = cfg.mla_layers();
        // CacheLayout reads only these explicit page and layer owners.
        // This is not a solver receipt or a proposed weight/expert admission.
        let mut layout_placement = Placement {
            pool_tokens: 8192, pool_limits: PoolLimits(vec![]),
            attention_placement: AttentionPlacement::Context, attention_by_kind: vec![],
            peer_row_bytes: 0, onboard_layers: 0, max_pool_tokens_no_onboard: None,
            layers: modes.iter().zip(&cfg.dense).map(|(&mode, &dense)| LayerAssignment {
                mode, experts: if dense { ExpertHome::Dense } else { ExpertHome::Spark },
            }).collect(), movables: vec![], expert_ranges: vec![], residual: vec![],
            hops: vec![], tp2: None, draft_experts: None, items: vec![],
        };
        let fp8 = host_geometry(&cfg, &modes, 2, MlaKvLayout::Fp8, true, None)?;
        let index_page = if cfg.dsa.is_some() { 8192 + 256 } else { 0 };
        for (format, stride, record) in [(MlaKvLayout::I4m, 27_712, 416), (MlaKvLayout::I4mRopeI8, 23_616, 352)] {
            assert!(KvFormats::new(format, DraftKv::Absent).is_err(), "public BMS must remain refused");
            let geometry = cache_geometry_for_ranks(&cfg, &[layers, layers], format, true)?;
            let host = host_geometry(&cfg, &modes, 2, format, true, None)?;
            let mut layout = host_prefix_layout(host, true, cuteafd_core::prefix::OpenPageRows::of(format.is_bms(), true))?;
            layout.pages = (layout_placement.pool_tokens / 64) as usize;
            let page = format.bms_page(64, 64).context("BMS page")?;
            assert_eq!((page.record, page.header, page.stride()), (record, 272, stride));
            assert_eq!(stride, 64 * record + 4 * 272);
            assert_eq!(layout.page_owners, PageOwners::Parity);
            assert_eq!(layout.host_geometry(), host);
            assert_eq!(host.page_bytes, (layers * (stride + index_page)) as u64);
            assert_eq!(host.mark_bytes, fp8.mark_bytes + (2 * layers * 65_536) as u64);
            assert_eq!(layout.host_layout().page, host.page_bytes as usize);
            assert_eq!(layout.host_layout().tail, host.mark_bytes as usize);

            let marks = args.mark_rule(1).slots(layout.mark_bytes);
            assert_eq!(marks, cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS as usize);
            let kda = KdaLayout::new(&cfg, 1, marks, 1)?;
            for rank in 0..2 {
                let bank = CacheLayout::new(&cfg, &layout_placement, rank, format)?;
                let owners = bank.bms_owners(1, marks, 64, 4096, 2)?.context("BMS rank owners")?;
                let segment = owners.mark_segment();
                let segment_bytes = segment.checked_bytes().context("mark segment")?;
                assert_eq!(segment_bytes, layers * 65_536);
                let (offset, combined) = segment.extend(kda.mark_bytes()).context("rank mark layout")?;
                assert_eq!(offset, kda.mark_bytes());
                assert_eq!(combined as u64, geometry.ranks[rank].retained_mark_bytes);
                assert_eq!(geometry.ranks[rank].active_state_per_sequence_bytes, combined as u64);
                assert_eq!(owners.mark_bytes()?, (segment_bytes * marks) as u64);
                let extents = owners.allocations()?;
                let mark_owner = extents.iter().filter(|a| a.id == format!("kimi_k3.cache.{rank}.bms_marks")).collect::<Vec<_>>();
                assert_eq!(mark_owner.len(), 1);
                assert_eq!(mark_owner[0].bytes, owners.mark_bytes()?);
                assert_eq!(bank.bytes() as u64, geometry.ranks[rank].persistent_unit_bytes * layout.pages as u64);

                // Host stores every complete logical target page on exactly its
                // parity owner, with header bytes and K3.1 index bytes accounted.
                for id in [rank, rank + 2, layout.pages - 2 + rank] {
                    assert_eq!(bank.page_range(first_mla, id, 64)?, (id / 2 * stride, stride));
                    assert!(bank.page_range(first_mla, id ^ 1, 64).is_err());
                    assert!(bank.page_range(first_mla, id, 63).is_err(), "partial BMS COW requires separate records and headers");
                }
                for len in [1, 63, 64, 65, 128, 129, 4096] {
                    // Re-check the authentic sealed token prefix used for this
                    // frontier (only its length determines stale mark extents).
                    let (_, tokens, _) = super::super::bms::capture::packet(&path, len)?;
                    assert_eq!(tokens.len(), len);
                    let live_len = super::super::bms::rank_mark_live_len(len, rank, true);
                    let live = if len / 64 % 2 == rank { len % 64 } else { 0 };
                    assert_eq!(live_len % 64, live);
                    let stale = segment.stale(live_len).collect::<Vec<_>>();
                    assert_eq!(stale.len(), layers);
                    for (layer, range) in stale.iter().enumerate() {
                        assert_eq!(*range, layer * 65_536 + live * 1024 .. (layer + 1) * 65_536);
                    }
                }
            }
            assert_eq!(2 * geometry.ranks[0].retained_mark_bytes, host.mark_bytes);
            assert_eq!(2 * geometry.ranks[0].persistent_unit_bytes, host.page_bytes);

            // The real host budget/config and slab allocator share the exact
            // page+mark size classes; count handles only, not pinned contents.
            let memory = HostMemory { total: 128 << 30, available: 128 << 30 };
            let config = args.resolve_host_config_with(layout, 4096, 1, || Ok(memory))?.context("host config")?;
            let chunk = config.chunk_bytes;
            assert_eq!(chunk, (256u64 << 20).max(host.mark_bytes).max(host.page_bytes));
            let pages = 5 * 4096u64.div_ceil(64);
            let tails = 10u64;
            let expected_chunks = pages.div_ceil(chunk / host.page_bytes) + tails.div_ceil(chunk / host.mark_bytes);
            assert_eq!(config.bytes, expected_chunks * chunk);
            assert_eq!(config.eviction_headroom, Class::ALL.map(|class| match class {
                Class::Page => 2 * host.page_bytes, Class::Tail => host.mark_bytes, _ => 0,
            }));
            let mut memory = FakePinned::new(expected_chunks as usize);
            let mut slabs = SlabPool::new(config.bytes, chunk as usize, layout.host_layout(), &mut memory)?;
            let mut held = Vec::new();
            for (class, count, bytes) in [(Class::Page, pages, host.page_bytes), (Class::Tail, tails, host.mark_bytes)] {
                for _ in 0..count {
                    let slab = slabs.take(class)?;
                    assert_eq!(slabs.location(slab).bytes as u64, bytes);
                    held.push(slab);
                }
            }
            assert!(slabs.take(Class::Tail).is_err());
            assert_eq!(memory.live_bytes() as u64, config.bytes);
            for slab in held { slabs.give_back(slab); }
            slabs.release_all(&mut memory)?;
            assert_eq!(memory.live_chunks(), 0);
            // A stale FP8-sized one-mark budget can no longer hold the BMS
            // mark; host config refuses before any pinned chunk is attempted,
            // and SlabPool independently refuses an undersized mark slab.
            let cfg_error = args.host_config_for(layout, 4096, fp8.mark_bytes)
                .err().context("undersized BMS host quota must refuse")?;
            assert!(cfg_error.to_string().contains("HOST_CACHE_BYTES to at least"), "{cfg_error:#}");
            let mut no_memory = FakePinned::new(0);
            let error = SlabPool::new(fp8.mark_bytes, fp8.mark_bytes as usize, layout.host_layout(), &mut no_memory)
                .err().context("undersized mark slab must refuse")?;
            assert!(error.to_string().contains("Tail slab size"), "{error:#}");
            assert_eq!(no_memory.allocations(), 0);
            println!("G9 geometry only {} {format}: MLA layers={layers}, page={} mark={} chunk={} bytes={} staging/mark/rank={}",
                packet["family"], host.page_bytes, host.mark_bytes, chunk, config.bytes, layers * 65_536);
        }
        // The plan requires equal parity banks, never an odd total page count.
        layout_placement.pool_tokens -= 64;
        assert!(CacheLayout::new(&cfg, &layout_placement, 0, MlaKvLayout::I4m).is_err());
        Ok(())
    }
    fn arena_facts(layout: &cuteafd_loader_placement::serving_capacity::WeightArenaLayout, rank: u8) -> Result<planner::Facts> {
        use planner::{Contract, Facts, Lifetime, Location, PhaseOrder};
        let facts = Facts { phase_order: PhaseOrder::DRAFT_THEN_TARGET, resident_weights: vec![],
            allocations: vec![], deferred: vec![], sequential: vec![], reservations: vec![], allowances: vec![],
            driver_page_tables: vec![], allocation_granularity: vec![] };
        let mut contract = Contract::fixed(64, 1, usize::from(rank) + 1, facts);
        contract.components = planner::weight_arena_components(layout, Location::coordinator(rank), Lifetime::RESIDENT, 1, cuteafd_core::memory_layout::MemoryKind::Weights)?;
        contract.variables = vec![planner::Variable::Prefill(vec![planner::PrefillShape { rows: 64, waves: 1 }]),
            planner::Variable::Lanes(vec![1])];
        contract.facts(&[0, 0], 1).map_err(Into::into)
    }

    #[test]
    fn arena_backing_and_tail_refuse_when_only_payload_fits() -> Result<()> {
        use planner::{Baseline, Budget};
        let layout = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new("kimi/coordinator/0",
            [("a_log".into(), 384), ("next".into(), 256)])?;
        assert_eq!((layout.payload_bytes(), layout.padding_bytes(), layout.bytes()), (640, 128, 768));
        let facts = arena_facts(&layout, 0)?;
        let budget = |bytes| Budget { id: "gpu".into(), locations: vec![planner::Location::coordinator(0)],
            physical_bytes: bytes, logical_bytes: bytes, baseline: Baseline::Forecast {
                occupied: 0, source: "exact test capacity".into(), assumed: false }, headroom: 0 };
        assert!(matches!(planner::evaluate(&facts, &[budget(768)]), Err(planner::Refusal::Capacity { .. })));
        let phases = planner::evaluate(&facts, &[budget(2 << 20)])?;
        assert!(phases.iter().all(|phase| phase.owned == 768 && phase.opaque == (2 << 20) - 768));
        Ok(())
    }

    #[test]
    fn arena_reconciliation_requires_one_exact_backing_and_tail() -> Result<()> {
        let layout = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new("kimi/coordinator/0",
            [("a_log".into(), 384), ("next".into(), 256)])?;
        let correct = arena_facts(&layout, 0)?;
        reconcile_arena(0, &layout, MemoryKind::Weights, &correct)?;
        for case in 0..8 {
            let mut stale = correct.clone();
            match case {
                0 => stale.allocations.clear(),
                1 => stale.allocations[0].bytes -= 1,
                2 => stale.allocations.push(stale.allocations[0].clone()),
                3 => stale.allocations[0].location = planner::Location::coordinator(1),
                4 => stale.resident_weights[0].weights.0 -= 1,
                5 => stale.allocation_granularity.clear(),
                6 => stale.allocation_granularity[0].backings[0].requests = vec![384, 384],
                _ => stale.allocation_granularity.push(stale.allocation_granularity[0].clone()),
            }
            assert!(reconcile_arena(0, &layout, MemoryKind::Weights, &stale).is_err(), "case {case}");
        }
        Ok(())
    }

    #[test]
    fn draft_arena_reconciliation_keeps_kind_and_physical_remapping_exact() -> Result<()> {
        use planner::{Contract, CoordinatorDevices, Lifetime, Location, Variable};
        let layout = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new("kimi/draft/0",
            [("draft.weight".into(), 384), ("draft.norm".into(), 256)])?;
        let mut contract = Contract::fixed(64, 1, 1, arena_facts(&layout, 0)?);
        contract.components = planner::weight_arena_components(&layout, Location::coordinator(0),
            Lifetime::RESIDENT, 1, MemoryKind::DrafterWeights)?;
        contract.variables = vec![Variable::Prefill(vec![planner::PrefillShape { rows: 64, waves: 1 }]),
            Variable::Lanes(vec![1])];
        let facts = contract.facts(&[0, 0], 1)?;
        reconcile_arena(0, &layout, MemoryKind::DrafterWeights, &facts)?;
        assert!(reconcile_arena(0, &layout, MemoryKind::Weights, &facts).is_err());
        assert!(reconcile_arena(0, &layout, MemoryKind::DrafterKv, &facts).is_err());
        assert!(reconcile_arena(0, &layout, MemoryKind::DrafterWorkspace, &facts).is_err());
        let mapped = CoordinatorDevices::new(&[1])?.remap_weight_arenas(&facts.allocations)?;
        assert_eq!(mapped.len(), 1);
        assert_eq!(mapped[0].id, "kimi/draft/1");
        assert_eq!(mapped[0].category, MemoryKind::DrafterWeights.category());
        assert_eq!(mapped[0].bytes, layout.bytes() as u64);
        assert_eq!(mapped[0].location, Location::coordinator(0));
        Ok(())
    }

    #[test]
    fn arena_components_activate_only_the_selected_attention_profile() -> Result<()> {
        use planner::{Activation, Contract, Lifetime, Location, Variable};
        let mut contract = Contract::fixed(64, 1, 2, arena_facts(
            &cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new("unused", [("x".into(), 256)])?, 0)?);
        contract.components.clear();
        contract.variables = vec![Variable::AttentionProfiles { layers: vec![0], values: vec![vec![WHOLE], vec![LayerMode::HeadSplit]] },
            Variable::Prefill(vec![planner::PrefillShape { rows: 64, waves: 1 }]), Variable::Lanes(vec![1])];
        for (option, bytes) in [384, 320].into_iter().enumerate() {
            for rank in 0..2 {
                let layout = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(format!("kimi/coordinator/{rank}"),
                    [("a_log".into(), bytes), ("next".into(), 256)])?;
                let mut components = planner::weight_arena_components(&layout, Location::coordinator(rank), Lifetime::RESIDENT, 1, cuteafd_core::memory_layout::MemoryKind::Weights)?;
                for component in &mut components { component.activation = Activation::choice(0, option); }
                contract.components.extend(components);
            }
        }
        for option in 0..2 {
            let facts = contract.facts(&[option, 0, 0], 1)?;
            assert_eq!(facts.allocations.len(), 2);
            assert_eq!(facts.allocation_granularity.len(), 2);
            for rank in 0..2 {
                let layout = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(format!("kimi/coordinator/{rank}"),
                    [("a_log".into(), [384, 320][option]), ("next".into(), 256)])?;
                reconcile_arena(rank, &layout, MemoryKind::Weights, &facts)?;
            }
        }
        Ok(())
    }

    #[test]
    fn push_payload_cannot_spend_the_binders_execution_workspace() -> Result<()> {
        let peaks = [4096, 8192];
        let resident = push_resident_budgets(peaks, 1024)?;
        assert_eq!(resident, [3072, 7168]);
        for rank in 0..2 { assert_eq!(resident[rank] + 1024, peaks[rank]); }
        assert_eq!(push_resident_budgets([1024; 2], 1024)?, [0; 2]);
        assert!(push_resident_budgets([1023, 8192], 1024).is_err());
        assert!(push_resident_budgets([4096, 1023], 1024).is_err());
        Ok(())
    }

    /// The unit admission derives for these test inputs.
    pub(in crate::families::kimi_k3) fn test_unit(rows: usize, waves: usize, unit: Option<usize>) -> usize {
        cuteafd_loader_kimi_k3::families::kimi_k3::allocation::prefill_shape_with(rows, waves, unit).unwrap().unit_rows as usize
    }

    #[test]
    #[ignore = "CPU-only receipt replay; requires CUTEAFD_KIMI_MODEL, CUTEAFD_KIMI_DRAFT and CUTEAFD_KIMI_EXL3_PACKAGE"]
    fn recorded_runtime_owner_capacity() -> Result<()> {
        use super::super::{device::NativeScratch, startup, graphs};
        use std::path::PathBuf;
        cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::KIMI_K3)
            .map_err(|_| anyhow::anyhow!("run receipt replay in an isolated process"))?;
        let path = |key| std::env::var_os(key).map(PathBuf::from).context(key);
        let cfg = KimiK3Config::read(&path("CUTEAFD_KIMI_MODEL")?)?;
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(&path("CUTEAFD_KIMI_MODEL")?, cuteafd_loader_kimi_k3::FAMILIES)?;
        let package = path("CUTEAFD_KIMI_EXL3_PACKAGE")?;
        let working = SparkWorkingSet { rtx_layers: vec![], spark_layers: cfg.dense.iter().enumerate()
            .filter_map(|(layer, dense)| (!dense).then_some(layer)).collect(), spark_ranks: 6, prefill_lanes: 1 };
        let spark = SparkBudgetInventory::exl3(&catalog, &working,
            &[cuteafd_core::SparkEndpoint { ring_depth: None, capacity: 4096, ingress: cuteafd_core::SparkIngress::Fp8K32, partial_reply_bytes: None }],
            crate::shared::placement::spark_rings(cuteafd_transport::TcpTransportConfig::default().max_frame_bytes)?,
            cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes().into_iter().max().unwrap_or(0),
            cuteafd_loader_kimi_k3::families::kimi_k3::spark::reserve_bytes(6, 2, 4096)?)?;
        println!("spark minimum_onboard={} max_four_expert_bytes={}", spark.minimum_rtx_layers()?,
            (0..6).map(|rank| spark.rank_bytes(rank, 4)).collect::<Result<Vec<_>>>()?.into_iter().max().unwrap());
        let context = std::env::var("CUTEAFD_KIMI_REPLAY_CONTEXT").ok().map(|v| v.parse::<usize>()).transpose()?.unwrap_or(1 << 20);
        let draft = super::super::draft::Options { snapshot: path("CUTEAFD_KIMI_DRAFT")?, fp8: true, tp2_dflash: false, cache_format: cuteafd_core::MlaKvLayout::Bf16, context_window: 0, draft_kv_cache: cuteafd_core::KvPrecision::Fp8 }.layout(8, context, 188,1)?;
        // Sealed program manifests and the failed card's post-module CUDA samples.
        // These are CPU arithmetic inputs, not a new hardware measurement.
        let scratch = NativeScratch { kda: 629_464_064, mla: [168_296_448, 101_056_512, 201_326_592] };
        let free = [101_298_995_200, 101_287_460_864];
        let total = [101_973_491_712, 101_970_345_984];
        for enabled in [false, true] {
            let make_inputs = || -> Result<Inputs<'_>> {
                let mut i = inputs(&cfg);
                i.gpus = std::array::from_fn(|rank| GpuBudget { capacity_bytes: total[rank],
                    reserve_bytes: 2 << 30, baseline: Baseline::Measured { free_bytes: free[rank] } });
                i.state_slots = 8; i.prefix_marks = 1; i.lanes = 1; i.requested_pool = Some(1 << 20);
                i.lane_layouts = vec![std::array::from_fn(|_| LaneLayout::new(&cfg, 4096, 4096, context, scratch).unwrap())];
                i.fixed = startup::exchange_demands(&Default::default(), 4096, false)?;
                for rank in 0..2 { i.fixed.push(startup::code_demand(rank, 71_303_168)?); }
                if enabled {
                    i.fixed.extend(super::super::draft::bridge_demands(&draft, i.rows)?);
                    i.draft = Some(draft.with_pool_tokens(1 << 20)?);
                }
                Ok(i)
            };
            let mut automatic = make_inputs()?;
            automatic.requested_pool = None; automatic.prefix_marks = 2;
            automatic.spark_budget = Some(spark.clone());
            automatic.rtx = Some(plan_rtx(&cfg, &catalog, package.clone(), 4096, 5)?);
            automatic.startup = cuteafd_loader_kimi_k3::families::kimi_k3::allocation::graph_reserve_demands(cuteafd_loader_kimi_k3::serving_capacity::kimi_prewarm::KimiCoreFormat::Bf16, 2, true)?;
            match admit(automatic) {
                Ok(admitted) => println!("automatic context={context} draft={enabled} pool={} owners={}/{} marks={}",
                    admitted.placement.pool_tokens,
                    admitted.placement.layers.iter().filter(|l| matches!(l.mode, LayerMode::Whole { gpu: 0, .. })).count(),
                    admitted.placement.layers.iter().filter(|l| matches!(l.mode, LayerMode::Whole { gpu: 1, .. })).count(),
                    admitted.mark_selection.slots),
                Err(error) => println!("automatic context={context} draft={enabled} refusal={error}"),
            }
            let rtx = plan_rtx(&cfg, &catalog, package.clone(), 4096, 5)?;
            let mut req = request(make_inputs()?)?;
            if enabled { req.fixed.push(Demand::new(1, Category::Prefix, DRAFT_MARKS,
                draft.window_mark_bytes()? as u64, Basis::Exact)); }
            for (layer, cost) in req.layers.iter_mut().zip(&rtx.costs) {
                if let Some(experts) = &mut layer.experts {
                    experts.half = [cost[0], cost[1]];
                    experts.tp2 = true;
                }
            }
            req.tp2_workspace = [rtx.workspace as u64; 2]; req.onboard = rtx.layers; req.expert_gpus = 2;
            req.policy.expert_ownership = ExpertOwnership::Contiguous;
            let groups = req.layers.iter().map(|l| (l.kind == AttentionClass::Mla, l.colocate)).collect::<Vec<_>>();
            for (scenario, onboard, pool_cap, drop_windows, drop_workspace) in if enabled {
                vec![("normal", 5, None, false, false), ("four_experts", 4, None, false, false),
                    ("half_draft_pool", 5, Some(524_288), false, false),
                    ("minimal_draft_pool", 5, Some(64), false, false),
                    ("no_window_marks", 5, None, true, false),
                    ("no_draft_workspace", 5, None, false, true)]
            } else { vec![("normal", 5, None, false, false)] } {
                for boundary in attention::owner_boundaries(&groups, false) {
                    let mut candidate = req.clone();
                    candidate.onboard = Onboard::Layers(onboard);
                    if drop_windows { candidate.fixed.retain(|d| d.group != DRAFT_MARKS); }
                    for (index, layer) in candidate.layers.iter_mut().enumerate() {
                        if groups[index].0 { layer.modes = vec![LayerMode::Whole { gpu: u8::from(index >= boundary), ffn: FfnMode::Split }]; }
                    }
                    let set = graphs::inventory(&cfg, 1, 4096, 8, 0,
                        |rank, layer| !groups[layer].0 || usize::from(layer >= boundary) == rank)?;
                    candidate.fixed.extend((0..2).map(|rank| graphs::demand(&set.inventory, rank)));
                    let rank0 = groups[..boundary].iter().filter(|g| g.0).count();
                    let strict = solve(&candidate);
                    if enabled && rank0 == 0 && scenario == "normal" && context == 1 << 20 {
                        let Err(PlacementError::PoolDoesNotFit { limits, .. }) = &strict else { panic!("{strict:?}") };
                        // The old early refusal was pre-expert. Restore its exact bytes
                        // to verify the recorded 937,792-token hardware receipt.
                        let peak = rtx.workspace as u64 + rtx.costs.iter().filter(|pair| pair[1].resident > 0)
                            .take(5).map(|pair| pair[1].resident).sum::<u64>()
                            + rtx.costs.iter().filter(|pair| pair[1].resident > 0).take(5)
                                .map(|pair| pair[1].staging).max().unwrap_or(0);
                        assert_eq!(limits.0[1].available_bytes + peak, 25_928_157_276);
                        assert_eq!((limits.0[1].available_bytes + peak) / 1_769_472 * 64, 937_792);
                    }
                    println!("strict scenario={scenario} draft={enabled} owners={rank0}/{} result={}", 24-rank0,
                        strict.as_ref().map(|p| p.pool_tokens.to_string()).unwrap_or_else(|e| e.to_string()));
                    // Find physical capacity with the selected compiled lane extents kept.
                    // Relax only the diagnostic pool floor, never production admission.
                    let mut low = 0; let mut high = (2 << 20) / 64;
                    let mut best = None;
                    while low < high {
                        let units = (low + high + 1) / 2;
                        let tokens = units * 64;
                        let mut trial = candidate.clone();
                        trial.pool = cuteafd_loader_placement::placement::prepare_pool(cuteafd_loader_placement::placement::PoolFacts::new(0, Some(tokens), 64)).unwrap();
                        if enabled {
                            let layout = draft.with_pool_tokens(pool_cap.map_or(tokens as usize, |cap| cap.min(tokens as usize)))?;
                            let (mut demand, peak) = layout.demands(1)?;
                            if drop_workspace { demand.owned.retain(|d| d.group == "MLA DFlash owned weights"
                                || d.group.starts_with("MLA DFlash layer.")); }
                            trial.movables = vec![demand.movable(2)?]; trial.startup = vec![peak];
                        }
                        match solve(&trial) {
                            Ok(placed) => { low = units; best = Some(placed); }
                            Err(_) => high = units - 1,
                        }
                    }
                    println!("capacity scenario={scenario} draft={enabled} owners={rank0}/{} tokens={}", 24-rank0, low*64);
                    if let Some(placed) = best {
                        println!("items scenario={scenario} draft={enabled} owners={rank0}/{} {}", 24-rank0, serde_json::to_string(&placed.items)?);
                    }
                }
            }
        }
        Ok(())
    }

    fn cfg() -> KimiK3Config {
        let mut cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config()).unwrap();
        cfg.layers = 5;
        cfg.attention = vec![KimiAttention::Kda, KimiAttention::Mla, KimiAttention::Kda, KimiAttention::Mla, KimiAttention::Kda];
        cfg.dense.truncate(5);
        cfg
    }

    pub(in crate::families::kimi_k3) fn inputs(cfg: &KimiK3Config) -> Inputs<'_> {
        inputs_for_ranks::<2>(cfg)
    }

    fn inputs_for_ranks<const RANKS: usize>(cfg: &KimiK3Config) -> Inputs<'_, RANKS> {
        Inputs { device_sampling: true, vision: None, skip_routed_experts: false, expert_usage: false, cfg, resident_weight_limit: ResidentWeights::DEFAULT_LIMIT, core: Default::default(), cache_format: cuteafd_core::MlaKvLayout::Bf16, gpus: [GpuBudget { capacity_bytes: 96 << 30, reserve_bytes: 2 << 30,
            baseline: Baseline::Measured { free_bytes: 96 << 30 } }; RANKS], devices: std::array::from_fn(|rank| rank as i32), peer_access: RANKS == 2, spark_ranks: 6,
            attention: (RANKS == 2).then_some(AttentionPlacement::Layers), context: None, serving_context: cuteafd_loader_placement::placement::planner::Context::pinned(1 << 20), requested_pool: None, state_slots: 2, prefix_marks: 2, rows: 4096, lanes: 2, waves: 2, unit_rows: None,
            lane_layouts: vec![std::array::from_fn(|_| LaneLayout::for_ranks(
                &KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config()).unwrap(), 4096, 2048, 1_048_576,
                super::super::device::NativeScratch { kda: 1024, mla: [512, 0, 1024] }, RANKS).unwrap()); 2],
            fixed: (0..RANKS).map(|rank| Demand::new(rank as u8, Category::Workspace, "native engine buffers", 1 << 20, Basis::Exact)).collect(),
            startup: vec![], pool_bounded: vec![], rtx: None,
            pmul_host: Vec::new(), spark_budget: Some(SparkBudgetInventory {
                load_owners: Vec::new(), rank_budgets: Vec::new(), layers: cfg.dense.iter().enumerate().filter_map(|(layer, dense)| (!dense).then_some(layer)).collect(),
                resident: vec![vec![0; cfg.dense.iter().filter(|dense| !**dense).count()]; 6],
                overhead: vec![cuteafd_core::memory_layout::spark_runtime_reserve_bytes(0).unwrap(); 6],
                budget: 112 << 30,
            }), draft: None, verify_rows: 0, prefix: None }
    }

    #[test]
    fn explicit_host_headroom_changes_admitted_host_budget() -> Result<()> {
        use clap::Parser;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            serve: super::super::serve::ServeArgs,
        }
        let cfg = cfg();
        let mut args = Cli::try_parse_from(["serve", "--snapshot", "/fixture", "--native-lib", "/native",
            "--peers", "127.0.0.1:19000,127.0.0.1:19001,127.0.0.1:19002,127.0.0.1:19003,127.0.0.1:19004,127.0.0.1:19005",
            "--prefill-rows", "4096", "--prefill-waves", "2", "--host-cache-bytes", "0"])?.serve;
        crate::commands::bench::assert_resolved_family_seam("kimi_k3", &["max-context-tokens"], || {
            args.prefix.resolve_entries(args.max_sequences as usize);
            let shape = args.prefill()?;
            let mut i = inputs(&cfg);
            assert_eq!((shape.unit_rows as usize, shape.waves as usize), (i.rows, i.waves));
            i.prefix = Some(&args.prefix);
            admit(i)
        })?;
        let mut prefix = args.prefix;
        prefix.host_cache_headroom_bytes = u64::MAX;
        let mut i = inputs(&cfg);
        i.prefix = Some(&prefix);
        let error = admit(i).err().context("explicit host reserve must refuse")?;
        assert!(matches!(error.downcast_ref::<cuteafd_loader_placement::placement::planner::Refusal>(),
            Some(cuteafd_loader_placement::placement::planner::Refusal::Capacity { budget, .. }) if budget == "host"), "{error:#}");
        Ok(())
    }

    pub(in crate::families::kimi_k3) fn context_layout(format: cuteafd_core::MlaKvLayout)
        -> Result<cuteafd_loader_kimi_k3::families::kimi_k3::context::ContextLayout> {
        context_layout_for_unit(format, 2048, 2)
    }

    fn context_layout_for_unit(format: cuteafd_core::MlaKvLayout, unit: usize, waves: usize)
        -> Result<cuteafd_loader_kimi_k3::families::kimi_k3::context::ContextLayout> {
        let scratch = (64usize * 48 * 16 * 512 * 2).next_multiple_of(1024) + 64 * 48 * 16 * 4;
        let programs = cuteafd_loader_kimi_k3::families::kimi_k3::context::program_names(format).into_iter()
            .map(|name| {
                if name.contains("paged_staging_gather") {
                    return serde_json::json!({"name":name,"geometry":{
                        "row_bytes":format.record_bytes(),"page_rows":64,"page_bytes":64 * format.record_bytes()}});
                }
                let tile = if name.contains("_t8_") { 8 } else { 16 };
                let mut entry = serde_json::json!({"name": name, "scratch_bytes_at_capacity": {"scratch": scratch},
                    "geometry": {"num_splits":16,"runtime_splits":true,"device_splits":true,
                        "fixed_split_grid":16,"lse_base":2,"heads_per_tile":tile,
                        "context_heads_per_tile": vec![8; 64]}});
                if !format.is_bms() { entry["geometry"]["per_row_splits"] = true.into(); }
                entry
            })
            .collect::<Vec<_>>();
        cuteafd_loader_kimi_k3::families::kimi_k3::context::ContextLayout::from_manifest(
            &serde_json::json!({"programs": programs}), format, 1_048_576, unit, waves)
    }

    #[test]
    fn peer_exchange_pools_live_lane_and_context_requests_at_the_solved_extent() -> Result<()> {
        use cuteafd_loader_placement::placement::planner::{assert_pooled_small_rounding, Location};
        let cfg = cfg();
        // Match inputs_for_ranks: the shortened stack still uses release lane geometry.
        let release = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        for (unit, waves, pool) in [(64, 1, 262_144), (2752, 3, 1_048_576)] {
            let mut i = inputs(&cfg);
            i.rows = unit * waves;
            i.unit_rows = Some(unit);
            i.waves = waves;
            i.lanes = 1;
            i.cache_format = cuteafd_core::MlaKvLayout::Fp8;
            i.attention = Some(AttentionPlacement::Context);
            i.context = Some(context_layout_for_unit(i.cache_format, unit, waves)?);
            i.serving_context = cuteafd_loader_placement::placement::planner::Context::automatic(1_048_576);
            i.requested_pool = Some(pool);
            let lane = LaneLayout::new(&release, i.rows, unit, 1_048_576,
                super::super::device::NativeScratch { kda: 1024, mla: [512, 0, 1024] })?;
            i.lane_layouts = vec![[lane.clone(), lane]];
            i.fixed = super::super::startup::exchange_demands(&i.core, unit,
                cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics())?;
            let admitted = admit(i)?;
            for rank in 0..2 {
                let location = Location::coordinator(rank);
                for group in ["Kimi lane 0 native operands", "context workspace"] {
                    assert!(admitted.receipt.facts.allocation_granularity.iter().any(|tail|
                        tail.location == location && tail.id == format!("{group}.{rank}.tail")
                        && tail.requests().iter().any(|&bytes| bytes <= 1 << 20)));
                }
                let small = assert_pooled_small_rounding(&admitted.receipt, location);
                assert!(small > 2 << 20);
            }
        }
        Ok(())
    }

    #[test]
    fn explicit_context_charges_one_parity_pool_and_whole_step_graphs() -> Result<()> {
        let cfg = cfg();
        for format in [cuteafd_core::MlaKvLayout::Bf16, cuteafd_core::MlaKvLayout::Fp8] {
            let layout = context_layout(format)?;
            let mut i = inputs(&cfg);
            i.lanes = 1;
            i.lane_layouts.truncate(1);
            i.cache_format = format;
            i.attention = Some(AttentionPlacement::Context);
            i.context = Some(layout.clone());
            i.requested_pool = Some(1_048_576);
            let initial = super::super::graphs::owned_inventory(&cfg, 1, 2048, i.state_slots, 0)?;
            i.startup = (0..2).map(|rank| super::super::graphs::demand(&initial.inventory, rank)).collect();
            let admitted = admit(i)?;
            assert_eq!(admitted.context_layout(), Some(&layout));
            assert!(!admitted.context_allocated);
            assert_eq!(admitted.placement.pool_tokens, 1_048_576);
            for (layer, assignment) in admitted.placement.layers.iter().enumerate() {
                assert_eq!(assignment.mode, if cfg.attention[layer] == KimiAttention::Mla {
                    LayerMode::ContextSplit
                } else { LayerMode::HeadSplit });
            }
            let expected_kv = cfg.mla_layers() as u64 * admitted.placement.pool_tokens / 2 * format.record_bytes() as u64;
            for rank in 0..2 {
                assert_eq!(admitted.mla_layouts[rank].bytes() as u64, expected_kv);
                assert_eq!(admitted.placement.items[rank].iter().filter(|item| item.group == "records")
                    .map(|item| item.bytes).sum::<u64>(), expected_kv);
                let kda_kv = admitted.kda_layout.demands(rank as u8)?.into_iter()
                    .filter(|demand| demand.category == Category::Kv).map(|demand| demand.bytes).sum::<u64>();
                assert_eq!(admitted.placement.items[rank].iter().filter(|item| item.category == Category::Kv)
                    .map(|item| item.bytes).sum::<u64>(), expected_kv + kda_kv);
            }
            for demand in layout.buffers().demands()? {
                assert_eq!(admitted.placement.items[demand.gpu as usize].iter().filter(|item| item.group == demand.group)
                    .map(|item| (item.bytes, item.basis)).collect::<Vec<_>>(), [(demand.bytes, Basis::Exact)]);
            }
            let set = admitted.graph_set.as_ref().context("Kimi context graphs missing")?;
            super::super::graphs::check_placement(&cfg, &admitted.placement, &set.keys)?;
            assert_eq!(set.keys.iter().filter(|key| matches!(key.op, super::super::graphs::Op::Context { .. })).count(),
                cfg.mla_layers() * 2 * layout.decode().plain().len());
        }
        Ok(())
    }

    #[test]
    fn automatic_context_resolves_real_workspace_staging_and_lane_tables() -> Result<()> {
        let cfg = cfg();
        let mut i = inputs(&cfg);
        i.lanes = 1;
        i.lane_layouts.truncate(1);
        i.cache_format = cuteafd_core::MlaKvLayout::Fp8;
        i.attention = Some(AttentionPlacement::Context);
        let initial = context_layout(i.cache_format)?;
        i.context = Some(initial.clone());
        i.serving_context = cuteafd_loader_placement::placement::planner::Context::automatic(1_048_576);
        i.requested_pool = Some(262_144);
        let admitted = admit(i)?;
        assert_eq!(admitted.placement.pool_tokens, 262_144);
        let resolved = initial.with_served_context(262_144)?;
        assert_eq!(admitted.context_layout(), Some(&resolved));
        assert!(resolved.buffers().workspace_bytes < initial.buffers().workspace_bytes);
        for demand in resolved.buffers().demands()? {
            let items = admitted.placement.items[demand.gpu as usize].iter()
                .filter(|item| item.group == demand.group).collect::<Vec<_>>();
            assert_eq!(items.len(), 1);
            assert_eq!(items[0].bytes, demand.bytes);
        }
        for (rank, layout) in admitted.lane_layouts[0].iter().enumerate() {
            assert_eq!(layout.max_context(), 262_144);
            let demand = layout.demand(rank as u8, 0)?;
            assert_eq!(admitted.placement.items[rank].iter().filter(|item| item.group == demand.group)
                .map(|item| item.bytes).sum::<u64>(), demand.bytes);
        }
        Ok(())
    }

    #[test]
    fn auto_pair_charges_exactly_explicit_context_and_single_stays_layers() -> Result<()> {
        let cfg = cfg();
        let pair = |attention| -> Result<_> {
            let mut i = inputs(&cfg);
            i.attention = attention;
            i.context = Some(context_layout(i.cache_format)?);
            i.lanes = 1;
            i.lane_layouts.truncate(1);
            admit(i)
        };
        let auto = pair(None)?;
        let context = pair(Some(AttentionPlacement::Context))?;
        assert_eq!(auto.placement.attention_placement, AttentionPlacement::Context);
        assert_eq!(auto.placement.layers, context.placement.layers);
        assert_eq!(auto.placement.items, context.placement.items);
        assert_eq!(auto.placement.pool_tokens, context.placement.pool_tokens);
        assert_eq!(auto.context_layout(), context.context_layout());
        for (layer, assignment) in auto.placement.layers.iter().enumerate() {
            assert_eq!(assignment.mode, if cfg.attention[layer] == KimiAttention::Mla {
                LayerMode::ContextSplit
            } else { LayerMode::HeadSplit });
        }
        let mut i = inputs_for_ranks::<1>(&cfg);
        i.attention = None;
        let single = admit(i)?;
        assert_eq!(cuteafd_loader_kimi_k3::families::kimi_k3::resolve_attention(None, 1), AttentionPlacement::Layers);
        assert_eq!(single.placement.attention_placement, AttentionPlacement::Heads);
        assert!(single.context_layout().is_none());
        assert!(single.placement.layers.iter().all(|layer| layer.mode == WHOLE));
        Ok(())
    }

    #[test]
    fn explicit_layers_and_heads_do_not_charge_context_storage() -> Result<()> {
        let cfg = cfg();
        for attention in [Some(AttentionPlacement::Layers), Some(AttentionPlacement::Heads)] {
            let mut i = inputs(&cfg);
            i.attention = attention;
            let admitted = admit(i)?;
            assert!(admitted.context_layout().is_none());
            assert!(admitted.placement.items.iter().flatten().all(|item| !item.group.starts_with("context ")));
            for (layer, assignment) in admitted.placement.layers.iter().enumerate() {
                if cfg.attention[layer] == KimiAttention::Kda || attention == Some(AttentionPlacement::Heads) {
                    assert_eq!(assignment.mode, LayerMode::HeadSplit);
                } else {
                    assert_eq!(assignment.mode, LayerMode::Whole {
                        gpu: u8::from(layer == 3), ffn: FfnMode::Split });
                }
            }
            for rank in 0..2 {
                let owners = if attention == Some(AttentionPlacement::Heads) { 2 } else { 1 };
                assert_eq!(admitted.mla_layouts[rank].bytes(), owners
                    * admitted.placement.pool_tokens as usize * MLA_RECORD_BYTES);
            }
        }
        Ok(())
    }

    #[test]
    fn context_layout_is_rejected_for_other_modes_or_mismatched_storage() -> Result<()> {
        let cfg = cfg();
        for case in 0..4 {
            let mut i = inputs(&cfg);
            i.context = Some(context_layout(cuteafd_core::MlaKvLayout::Fp8)?);
            match case {
                0 => i.attention = None,
                1 => i.attention = Some(AttentionPlacement::Heads),
                2 => i.attention = Some(AttentionPlacement::Context), // unsupported second lane
                _ => {
                    i.attention = Some(AttentionPlacement::Context);
                    i.lanes = 1;
                    i.lane_layouts.truncate(1); // BF16 cache versus FP8 staging
                }
            }
            assert!(admit(i).is_err(), "case {case}");
        }
        Ok(())
    }

    #[test]
    fn single_owner_admits_full_state_whole_experts_and_no_peer_hops() -> Result<()> {
        let cfg = cfg();
        let mut i = inputs_for_ranks::<1>(&cfg);
        i.rtx = Some(RtxInventory { pmul: None, package: Default::default(),
            costs: cfg.dense.iter().map(|dense| vec![if *dense { Bytes2::default() }
                else { Bytes2 { resident: 1 << 20, staging: 4096 } }]).collect(),
            workspace: 8192, layers: Onboard::Layers(1) });
        let admitted = admit(i)?;
        assert_eq!(admitted.devices, [0]);
        assert_eq!(admitted.global_layouts.len(), 1);
        assert_eq!(admitted.mla_layouts.len(), 1);
        assert!(admitted.layouts.iter().all(|owners| owners.len() == 1));
        assert!(admitted.placement.layers.iter().all(|layer| layer.mode == WHOLE));
        assert_eq!(admitted.placement.onboard_layers, 1);
        let working = admitted.working_set();
        assert_eq!(working.rtx_layers.len(), 1);
        assert_eq!(working.spark_layers.len(), cfg.layers - 2);
        assert!(admitted.placement.layers.iter().filter(|layer| layer.experts != ExpertHome::Dense)
            .all(|layer| matches!(layer.experts, ExpertHome::RtxWhole { gpu: 0 } | ExpertHome::Spark)));
        let full_state = KdaLayout::for_ranks(&cfg, 2, admitted.mark_selection.slots as usize, 2, 1)?;
        assert_eq!(admitted.kda_layout, full_state);
        let plan = admitted.execution_plan()?;
        assert_eq!((plan.spec().entry_gpu, plan.spec().head_gpu), (0, 0));
        assert!(plan.hops().is_empty());
        assert!(admitted.placement.items[0].iter().all(|item|
            !item.group.contains("peer exchange") && !item.group.contains("hop link")));
        assert!(admitted.check_kda(1, 1).is_err());
        assert!(admitted.check_global(1, 1).is_err());
        Ok(())
    }

    #[test]
    fn single_owner_cap_counts_both_frontends_and_whole_layer_weights() -> Result<()> {
        let cfg = cfg();
        let core = Default::default();
        let expected = (0..cfg.layers).try_fold(
            GlobalLayout::ranks_with_core(&cfg, &core, 1)?[0].bytes()? as u64,
            |sum, layer| -> Result<_> {
                sum.checked_add(LayerLayout::ranks_with_core(&cfg, layer, WHOLE, &core, 1)?[0].bytes()? as u64)
                    .context("single-owner native resident weights overflow")
            })?;
        let mut i = inputs_for_ranks::<1>(&cfg);
        i.resident_weight_limit = ResidentWeights(expected);
        let mut request = request(i)?;
        assert_eq!(request.fixed.iter().map(|d| d.resident_weights.0).sum::<u64>()
            + request.layers.iter().map(|d| d.weights.whole).sum::<u64>(), expected);
        assert!(solve(&request).is_ok());
        request.resident_weight_limit = Some(ResidentWeights(expected - 1));
        let error = solve(&request).unwrap_err();
        let mut typed = &error;
        while let PlacementError::OwnerCandidates { source, .. }
            | PlacementError::PrefixMarks { source, .. } = typed { typed = source; }
        assert_eq!(*typed, PlacementError::ResidentWeightLimit { gpu: 0, required: expected, limit: expected - 1 });
        Ok(())
    }

    #[test]
    fn single_owner_draft_is_head_local_and_allocation_is_once_only() -> Result<()> {
        let cfg = cfg();
        let mut i = inputs_for_ranks::<1>(&cfg);
        i.draft = Some(draft_layout(i.state_slots, i.state_slots, 1_048_576));
        let mut admitted = admit(i)?;
        assert!(admitted.check_draft(1).is_err());
        let expected = admitted.check_draft(0)?.clone();
        assert_eq!(draft::home(&admitted.placement), Some(0));
        assert!(admitted.placement.items[0].iter().any(|item| item.group == DRAFT_MARKS));
        admitted.allocate_draft_with(0, |layout| { assert_eq!(layout, expected); Ok(()) })?;
        assert!(admitted.allocate_draft_with(0, |_| Ok(())).is_err());
        let mut bad = inputs_for_ranks::<1>(&cfg);
        bad.fixed.push(Demand::new(1, Category::Workspace, "foreign owner", 1, Basis::Exact));
        assert!(request(bad).is_err());
        let mut bad = inputs_for_ranks::<1>(&cfg);
        bad.unit_rows = Some(4096);
        assert!(request(bad).is_err());
        let mut bad = inputs_for_ranks::<1>(&cfg);
        bad.devices[0] = -1;
        assert!(request(bad).is_err());
        Ok(())
    }

    #[test]
    fn whole_mla_homes_price_transfers_and_retain_only_the_selected_native_head() -> Result<()> {
        let cfg = cfg();
        let layout = draft_layout(2, 2, 1048576);
        let mut i = inputs(&cfg);
        i.draft = Some(layout.clone());
        let admitted = admit(i)?;
        let home = draft::home(&admitted.placement).context("MLA home")?;
        assert!(admitted.check_draft(i32::from(home)).is_ok());
        assert!(admitted.check_draft(i32::from(1-home)).is_err());
        assert!(admitted.receipt.decisions.draft_traffic_bytes_per_cycle == 0 || home == 1);
        assert_eq!(admitted.receipt.facts.allocations.iter().filter(|owner|owner.id=="kimi/draft-head/0").count(), usize::from(home==0));
        Ok(())
    }

    /// Offline admission and serving admission size the host tier from one geometry: the
    /// target units, KDA plus drafter window marks and the drafter's full-context pages, which
    /// below the cap grow the automatic quota by their own slab class.
    #[test]
    fn host_prefix_budget_charges_the_drafter_pages_kimi_prefix_reports() -> Result<()> {
        use cuteafd_loader_kimi_k3::placement::families::kimi;
        let draft = draft_layout_with_cache(2, 2, 8192, cuteafd_core::MlaKvLayout::Fp8);
        let DraftLayout::Mla(mla) = &draft else { unreachable!() };
        let (page, marks) = (93 * 64 * 656, 1 << 20);
        let target = kimi::host_prefix_geometry(page, marks, None)?;
        let drafted = kimi::host_prefix_geometry(page, marks, Some(&draft))?;
        assert_eq!(drafted.draft_page_bytes, mla.paged_cache().page_bytes() as u64);
        assert!(drafted.draft_page_bytes > 0, "the fixture keeps a full-context layer");
        assert_eq!(drafted.mark_bytes, marks + draft.window_mark_bytes()? as u64);
        for context in [false, true] {
            let layout = super::host_prefix_layout(drafted, context, cuteafd_core::prefix::OpenPageRows::NoBmsPages)?;
            assert_eq!(layout.host_geometry(), drafted, "serving and offline admission share every class");
            assert_eq!(layout.draft_page_bytes, mla.paged_cache().page_bytes());
        }
        let (context, concurrency, host_total) = (32768, 4, 512u64 << 30);
        let quota = |g: cuteafd_core::prefix::HostCacheGeometry| g.resolve(None, context, concurrency, host_total, g.chunk_bytes()).unwrap();
        assert!(quota(drafted) < 32 << 30, "below the cap");
        // The draft-page class alone: (C + 4) conversations of context / 64 pages in whole chunks.
        let without = cuteafd_core::prefix::HostCacheGeometry { draft_page_bytes: 0, ..drafted };
        assert_eq!(without.chunk_bytes(), drafted.chunk_bytes());
        let pages = (concurrency + 4) * context.div_ceil(64);
        let chunks = pages.div_ceil(drafted.chunk_bytes() / drafted.draft_page_bytes);
        assert_eq!(quota(drafted), quota(without) + chunks * drafted.chunk_bytes());
        assert!(quota(without) >= quota(target));
        Ok(())
    }

    fn draft_layout(slots: usize, sequences: usize, context: usize) -> DraftLayout {
        draft_layout_with_cache(slots, sequences, context, cuteafd_core::MlaKvLayout::Bf16)
    }

    fn draft_layout_with_cache(slots: usize, sequences: usize, context: usize,
        cache: cuteafd_core::MlaKvLayout) -> DraftLayout {
        use cuteafd_loader_plan::{draft_representation::GlmDraftCapacity, draft_representation::GlmDraftRepresentation};
        use cuteafd_loader_plan::formats::dflash::MlaDflashConfig;
        let config = serde_json::json!({"architectures":["DFlash2DraftModel"], "hidden_size":7168,
            "intermediate_size":14336, "num_hidden_layers":5, "num_attention_heads":64,
            "num_key_value_heads":64, "q_lora_rank":1536, "kv_lora_rank":512,
            "qk_nope_head_dim":128, "qk_rope_head_dim":64, "v_head_dim":128,
            "rms_norm_eps":1e-5, "vocab_size":163840, "draft_vocab_size":163840,
            "max_position_embeddings":1048576, "num_target_layers":93,
            "layer_types":["sliding_attention","sliding_attention","sliding_attention",
                "sliding_attention","full_attention"], "sliding_window":4096,
            "use_sliding_window":true, "is_causal":false, "mla_use_output_gate":false,
            "attention_bias":false, "hidden_act":"silu", "fc_norm":false,
            "rope_parameters":{"rope_type":"yarn", "rope_theta":50000.0, "factor":32.0,
                "original_max_position_embeddings":32768, "beta_fast":32, "beta_slow":1,
                "mscale":1.0, "mscale_all_dim":1.0},
            "dflash_config":{"attention_mode":"mla", "block_size":8,
                "conv_kernel_size":2, "conv_group_size":16, "selector_rank":256,
                "selector_top_k":16, "target_layer_ids":[0,1], "mask_token_id":163592}});
        MlaDflashConfig::from_json(&config).unwrap().runtime_layout(GlmDraftRepresentation::Fp8Only,
            GlmDraftCapacity::new(slots, sequences, 8).unwrap(), context, slots * context, 188, 2, cache).unwrap().into()
    }

    #[test]
    fn tp1_four_onboard_draft_marks_match_omitted_zero_and_exact_positive_charges() -> Result<()> {
        let fixture = tempfile::tempdir()?;
        cuteafd_loader_kimi_k3::plan::testing::write_kimi_core_snapshot(fixture.path(), false);
        let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open(fixture.path())?;
        let cfg = KimiK3Config::from_hf(&checkpoint.config)?;
        let core = cuteafd_loader_kimi_k3::plan::families::kimi::core_inventory(&checkpoint)?;
        for marks in [0, 1, 2] {
            let mut i = inputs_for_ranks::<1>(&cfg);
            i.core = core.clone();
            i.cache_format = cuteafd_core::MlaKvLayout::Fp8;
            i.rows = 2048; i.waves = 2; i.unit_rows = Some(1024); i.lanes = 1;
            i.state_slots = 2; i.prefix_marks = marks; i.requested_pool = Some(16384);
            i.serving_context = cuteafd_loader_placement::placement::planner::Context::pinned(8192);
            i.lane_layouts = vec![[LaneLayout::for_ranks(&cfg, 2048, 1024, 8192,
                super::super::device::NativeScratch { kda: 1024, mla: [512, 0, 1024] }, 1)?]];
            i.draft = Some(draft_layout_with_cache(2, 2, 8192, i.cache_format));
            // Only checkpoint expert payload sizes are synthetic; the live shape,
            // pool, slots, drafter and exact allocation check match the failed run.
            i.rtx = Some(RtxInventory { pmul: None, package: Default::default(),
                costs: cfg.dense.iter().map(|dense| vec![if *dense { Bytes2::default() }
                    else { Bytes2 { resident: 1 << 20, staging: 4096 } }]).collect(),
                workspace: 8192, layers: Onboard::Layers(4) });
            let mut admitted = admit(i)?;
            assert_eq!(admitted.placement.onboard_layers, 4);
            assert_eq!(admitted.mark_selection.slots, marks as u64);
            let bytes = admitted.draft_layout().unwrap().window_mark_bytes()? * marks;
            let charges = admitted.placement.items[0].iter().filter(|item| item.group == DRAFT_MARKS)
                .map(|item| item.bytes).collect::<Vec<_>>();
            assert_eq!(charges, if marks == 0 { vec![] } else { vec![bytes as u64] });
            assert_eq!(admitted.draft_mark_bytes(0)?, bytes);
            assert!(admitted.draft_mark_bytes(1).is_err());
            let original = admitted.placement.items[0].clone();
            if marks == 0 {
                let mut invalid = original[0].clone();
                invalid.group = DRAFT_MARKS.into(); invalid.bytes = 0;
                admitted.placement.items[0].push(invalid);
                assert!(admitted.draft_mark_bytes(0).is_err());
            } else {
                let charge = admitted.placement.items[0].iter_mut().find(|item| item.group == DRAFT_MARKS).unwrap();
                charge.bytes += 1;
                assert!(admitted.draft_mark_bytes(0).is_err());
                admitted.placement.items[0].retain(|item| item.group != DRAFT_MARKS);
                assert!(admitted.draft_mark_bytes(0).is_err());
                admitted.placement.items[0] = original.clone();
                let duplicate = original.iter().find(|item| item.group == DRAFT_MARKS).unwrap().clone();
                admitted.placement.items[0].push(duplicate);
                assert!(admitted.draft_mark_bytes(0).is_err());
            }
            admitted.placement.items[0] = original;
            admitted.draft_marks_allocated = true;
            assert!(admitted.draft_mark_bytes(0).is_err());
        }
        Ok(())
    }

    #[test]
    fn mla_draft_admission_pins_exact_inventory_and_allocates_once_before_target() -> Result<()> {
        let cfg = cfg();
        let full = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        for context in [262144, 1048576] {
            let mut i = inputs(&cfg);
            i.serving_context = cuteafd_loader_placement::placement::planner::Context::pinned(context as u64);
            i.lane_layouts = vec![std::array::from_fn(|_| LaneLayout::new(&full, i.rows, test_unit(i.rows, i.waves, i.unit_rows), context,
                super::super::device::NativeScratch { kda: 1024, mla: [512, 0, 1024] }).unwrap()); i.lanes];
            let layout = draft_layout(i.state_slots, i.state_slots, context);
            let (demand, peak) = layout.demands(1)?;
            i.draft = Some(layout.clone());
            let request = request(i)?;
            assert_eq!(request.movables, [demand.movable(2)?]);
            assert!(request.startup.contains(&peak));
            assert!(!request.fixed.iter().any(|d| d.group == peak.group));
            let mut i = inputs(&cfg);
            i.serving_context = cuteafd_loader_placement::placement::planner::Context::pinned(context as u64);
            i.lane_layouts = vec![std::array::from_fn(|_| LaneLayout::new(&full, i.rows, test_unit(i.rows, i.waves, i.unit_rows), context,
                super::super::device::NativeScratch { kda: 1024, mla: [512, 0, 1024] }).unwrap()); i.lanes];
            i.draft = Some(layout.clone());
            let mut admitted = admit(i)?;
            let home = i32::from(draft::home(&admitted.placement).context("selected draft home")?);
            assert!(admitted.check_draft(1-home).is_err());
            let layout = layout.with_pool_tokens(usize::try_from(admitted.placement.pool_tokens)?)?;
            assert_eq!(admitted.check_draft(home)?, &layout);
            let allocated = admitted.allocate_draft_with(home, |owned| {
                assert_eq!(owned, layout);
                let DraftLayout::Mla(owned)=owned else { anyhow::bail!("fixture requires MLA draft") };
                owned.allocate_with(|buffer| Ok((buffer.name.clone(), buffer.bytes)))
            })?;
            let DraftLayout::Mla(layout)=layout else { anyhow::bail!("fixture requires MLA draft") };
            assert_eq!(allocated.iter().map(|(_, bytes)| *bytes as u64).sum::<u64>(), layout.buffer_bytes()?);
            assert!(admitted.check_draft(home).is_err());
        }
        let mut i = inputs(&cfg);
        i.draft = Some(draft_layout(i.state_slots, i.state_slots, 1048576));
        let mut admitted = admit(i)?;
        let home = i32::from(draft::home(&admitted.placement).context("selected draft home")?);
        assert!(admitted.allocate_draft_with::<()>(home, |_| anyhow::bail!("injected partial allocation")).is_err());
        assert!(admitted.check_draft(home).is_err());
        Ok(())
    }

    #[test]
    fn context_draft_admission_preserves_both_physical_owners_and_page_pairs() -> Result<()> {
        let cfg = cfg();
        let mut i = inputs(&cfg);
        i.draft = Some(draft_layout(i.state_slots, i.state_slots, 1048576).with_context_split(true)?);
        let admitted = admit(i)?;
        let layout = admitted.check_draft(1)?;
        assert!(layout.context_split());
        assert_eq!(admitted.placement.pool_tokens % 128, 0);
        let (demand, _) = layout.demands(1)?;
        for rank in 0..2 {
            assert!(demand.owned.iter().any(|owner| usize::from(owner.gpu) == rank));
            assert!(admitted.placement.items[rank].iter().any(|owner|
                owner.group.starts_with("MLA DFlash Context layer.")));
        }
        let mut i = inputs_for_ranks::<1>(&cfg);
        i.draft = Some(draft_layout(i.state_slots, i.state_slots, 1048576).with_context_split(true)?);
        assert!(admit(i).is_err());
        Ok(())
    }

    #[test]
    fn owned_candidates_keep_matching_graphs_and_shared_draft_pool() -> Result<()> {
        let cfg = cfg();
        let mut i = inputs(&cfg);
        // The configured arena is independent of the winning key inventory.
        let reserve = cuteafd_loader_kimi_k3::families::kimi_k3::allocation::graph_reserve_demands(cuteafd_loader_kimi_k3::serving_capacity::kimi_prewarm::KimiCoreFormat::Bf16, 2, true)?;
        i.startup = reserve.clone();
        i.draft = Some(draft_layout(i.state_slots, i.state_slots, 1048576));
        let admitted = admit(i)?;
        let layout = admitted.draft_layout().unwrap();
        let DraftLayout::Mla(mla) = layout else { anyhow::bail!("fixture requires MLA draft") };
        assert_eq!(mla.paged_cache().target_tokens as u64, admitted.placement.pool_tokens);
        assert_eq!(mla.paged_cache().full_bytes,
            admitted.placement.pool_tokens.div_ceil(64) * 64 * mla.paged_cache().record_bytes as u64);
        let set = admitted.graph_set.as_ref().context("winning owner graphs missing")?;
        super::super::graphs::check_placement(&cfg, &admitted.placement, &set.keys)?;
        for rank in 0..2 {
            let charges = admitted.placement.items[rank].iter().filter(|item|
                item.group == super::super::graphs::RESERVE).collect::<Vec<_>>();
            assert_eq!(super::super::graphs::RESERVE, "graph reserve",
                "shared reconciliation recognizes the canonical graph owner");
            assert!(!admitted.placement.items[rank].iter().any(|item|
                item.group == "Kimi startup graph reserve"));
            assert_eq!(charges.len(), 1, "one configured graph arena per device");
            assert_eq!(charges[0].bytes, reserve[rank].bytes);
        }
        let home = usize::from(draft::home(&admitted.placement).context("selected draft home")?);
        let marks = admitted.placement.items[home].iter().find(|item| item.group == DRAFT_MARKS).unwrap();
        assert_eq!(marks.bytes, layout.window_mark_bytes()? as u64 * admitted.mark_selection.slots);
        let owners = admitted.placement.layers.iter().filter_map(|layer| match layer.mode {
            LayerMode::Whole { gpu, .. } => Some(gpu), _ => None,
        }).collect::<Vec<_>>();
        assert!(owners.windows(2).filter(|pair| pair[0] != pair[1]).count() <= 1);
        Ok(())
    }

    #[test]
    fn mla_draft_rejects_wrong_inventory_duplicate_charge_and_late_allocation() -> Result<()> {
        let cfg = cfg();
        for layout in [draft_layout(1, 1, 1048576), draft_layout(2, 2, 262144)] {
            let mut i = inputs(&cfg); i.draft = Some(layout);
            assert!(request(i).is_err());
        }
        let mut mixed = inputs(&cfg);
        mixed.cache_format = cuteafd_core::MlaKvLayout::Fp8;
        mixed.draft = Some(draft_layout(2, 2, 1048576));
        assert!(request(mixed).is_ok(), "draft cache records are independent of target records");
        let mut i = inputs(&cfg);
        i.draft = Some(draft_layout(2, 2, 1048576));
        i.fixed.push(i.draft.as_ref().unwrap().demands(1)?.0.owned[0].clone());
        assert!(request(i).is_err());
        let mut wrong = cfg.clone(); wrong.vocab_size -= 1;
        let mut i = inputs(&wrong); i.draft = Some(draft_layout(2, 2, 1048576));
        assert!(request(i).is_err());
        let mut wrong = cfg.clone(); wrong.layers = 1; wrong.attention.truncate(1); wrong.dense.truncate(1);
        let mut i = inputs(&wrong); i.draft = Some(draft_layout(2, 2, 1048576));
        assert!(request(i).is_err());
        let mut i = inputs(&cfg); i.draft = Some(draft_layout(2, 2, 1048576));
        let mut admitted = admit(i)?;
        let home = i32::from(draft::home(&admitted.placement).context("selected draft home")?);
        admitted.global_uploaded[0] = true;
        assert!(admitted.check_draft(home).is_err());
        admitted.global_uploaded[0] = false;
        admitted.placement.movables[0].1 = (1-home) as u8;
        assert!(admitted.check_draft(home).is_err());
        admitted.placement.movables[0].1 = home as u8;
        let charge = admitted.receipt.facts.allocations.iter_mut().find(|owner| owner.id == format!("kimi/draft/{home}")).unwrap();
        charge.bytes -= 1;
        assert!(admitted.check_draft(home).is_err());
        assert!(admit(inputs(&cfg))?.check_draft(1).is_err());
        Ok(())
    }

    #[test]
    fn tp2_rank_slices_are_admitted_on_both_gpus_and_removed_from_spark_selection() -> Result<()> {
        let cfg = cfg();
        let mut i = inputs(&cfg);
        i.rtx = Some(RtxInventory { pmul: None, package: "not-loaded".into(), costs: vec![vec![Bytes2 {
            resident: 1024 * 1024, staging: 4096 }; 2]; cfg.layers], workspace: 8192, layers: Onboard::Layers(3) });
        let admitted = admit(i)?;
        let local = admitted.working_set();
        assert_eq!(local.rtx_layers, [1, 2, 3]);
        assert_eq!(local.spark_layers, [4]);
        for layer in 1..=3 { assert_eq!(admitted.placement.layers[layer].experts, ExpertHome::RtxTp2); }
        for rank in 0..2 {
            assert_eq!(admitted.placement.tp2.as_ref().unwrap().peak_bytes[rank], 3 * 1024 * 1024 + 2 * 8192 + 4096);
        }
        Ok(())
    }

    #[test]
    fn automatic_tp2_admission_uses_complete_spark_budget_and_numeric_override_is_strict() -> Result<()> {
        let cfg = cfg();
        let make = |selection| {
            let mut i = inputs(&cfg);
            i.rtx = Some(RtxInventory { pmul: None, package: "not-loaded".into(), costs: vec![vec![Bytes2 {
                resident: 1024 * 1024, staging: 4096 }; 2]; cfg.layers], workspace: 8192, layers: selection });
            let runtime = cuteafd_core::memory_layout::spark_runtime_reserve_bytes(0).unwrap();
            i.spark_budget = Some(SparkBudgetInventory { load_owners: Vec::new(), rank_budgets: Vec::new(), layers: vec![1, 2, 3, 4],
                resident: vec![vec![100; 4]; 6], overhead: vec![runtime + 50; 6], budget: runtime + 253 });
            i
        };
        let admitted = admit(make(Onboard::Auto))?;
        assert!(admitted.placement.onboard_layers >= 2);
        assert!(admitted.placement.onboard_layers < 4);
        assert!(!admitted.working_set().spark_layers.is_empty());
        assert!(admitted.placement.pool_tokens >= 1 << 20);
        assert!(admitted.mark_selection.slots > 0);
        let error = admit(make(Onboard::Layers(1))).err().context("strict override must refuse")?.to_string();
        assert!(error.contains("explicit --rtx-expert-layers 1") && error.contains("--spark-memory-cap"));
        Ok(())
    }

    #[test]
    fn automatic_pool_ceiling_includes_max_but_explicit_requests_stay_strict() -> Result<()> {
        use cuteafd_core::memory_policy::MemoryPolicy;
        let cfg = cfg();
        MemoryPolicy { kv_max: Some(100_000_000), ..Default::default() }.scoped(|| -> Result<()> {
            let automatic = request(inputs(&cfg))?;
            let derived = (192u64 << 30) / (cfg.mla_layers() as u64 * MLA_PAGE_ROWS as u64
                * cuteafd_core::MlaKvLayout::Bf16.record_bytes() as u64) * MLA_PAGE_ROWS as u64;
            assert_eq!(automatic.pool.maximum_tokens(), 100_000_000.min(derived));
            assert_eq!(automatic.pool.target(), 2 << 20);
            assert_eq!(automatic.pool.compiled_context(), 1 << 20);
            let mut pinned = inputs(&cfg);
            pinned.requested_pool = Some(2 << 20);
            let pinned = request(pinned)?;
            assert_eq!(pinned.pool.maximum_tokens(), 2 << 20);
            assert_eq!(pinned.pool.requested(), Some(2 << 20));
            Ok(())
        })
    }

    #[test]
    fn automatic_and_explicit_pools_preserve_compiled_context() -> Result<()> {
        let cfg = cfg();
        for requested in [None, Some(0), Some(262_144), Some(2 << 20)] {
            let mut i = inputs(&cfg);
            i.requested_pool = requested;
            let request = request(i)?;
            assert_eq!(request.pool.target(), 2 << 20);
            assert_eq!(request.pool.floor(), requested.filter(|&n| n > 0).unwrap_or(1 << 20).max(1 << 20));
            if requested.is_some_and(|n| n > 0 && n < 1 << 20) {
                assert_eq!(solve(&request), Err(PlacementError::RequestedBelowContext {
                    requested: requested.unwrap(), floor: 1 << 20,
                }));
            }
            assert_eq!(request.pool.requested(), requested.filter(|&n| n > 0));
        }
        let mut i = inputs(&cfg);
        let full = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        i.lane_layouts[1][1] = LaneLayout::new(&full, i.rows, test_unit(i.rows, i.waves, i.unit_rows), 524_288,
            super::super::device::NativeScratch { kda: 1024, mla: [512, 0, 1024] })?;
        assert!(request(i).is_err());
        Ok(())
    }

    #[test]
    fn installed_single_owner_planner_and_runtime_remaining_kv_match() -> Result<()> {
        use cuteafd_loader::plan::testing;
        use cuteafd_loader_kimi_k3::families::kimi_k3::allocation;
        use cuteafd_loader_plan::{plan::layout::LayoutOptions, plan::ExpertPlacement, plan::PlanOptions};
        use cuteafd_core::memory_layout::DeviceKind;
        let snapshot = tempfile::tempdir()?;
        testing::write_kimi_snapshot(snapshot.path(), true);
        let plan_input = testing::BudgetedPlanInput::open(snapshot.path())?;
        let package_root = tempfile::tempdir()?;
        let path = testing::write_kimi_installed_inventory(package_root.path(), false);
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        let cfg = KimiK3Config::from_hf(&testing::kimi_k3_config())?;
        // BF16 headers isolate owner accounting; the real 96-GiB card uses K6.
        let capacity = 192 << 30;
        let context = 1_048_576;
        let (unit, waves, slots, marks) = (1024, 3, 2, 2);
        let rows = unit * waves;
        let spark_bytes = 110 << 30;
        let options = PlanOptions {
            vision: cuteafd_loader_plan::plan::MediaMode::Off,
            placement: ExpertPlacement::Sparks { ranks: 6 }, coordinator_budget_bytes: capacity,
            layout: Some(LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                rtx_bytes: vec![capacity], head_split: false, concurrency: slots as u64,
                state_slots: Some(slots as u64), prefix_slots: Some(marks as u64),
                host_cache_bytes: Some(0), context_tokens: context as u64,
                prefill_rows: unit as u64, prefill_lanes: waves as u64,
                workspace_manifest: Some(path.clone()), onboard: Some(OnboardSetting::Auto),
                spark_allocation_budget_bytes: Some(spark_bytes), ..Default::default() }),
            ..Default::default()
        };
        let report = plan_input.plan(&options)?;
        ensure!(report.fits && report.placement_supported && report.executable(), "{:?}", report.hints);
        let catalog = plan_input.expert_catalog()?;
        let mut rtx = plan_rtx_for_ranks(&cfg, &catalog,
            allocation::expert_package_for_ranks_codebook(&path, 1, catalog.exl3().unwrap().codebook())?, unit, 92, 1)?;
        rtx.layers = Onboard::Auto;
        let working = SparkWorkingSet { rtx_layers: vec![], spark_layers: (1..93).collect(),
            spark_ranks: 6, prefill_lanes: 1 };
        let spark = SparkBudgetInventory::exl3(&catalog, &working,
            &[cuteafd_core::SparkEndpoint { ring_depth: None, capacity: unit as u32,
                ingress: cuteafd_core::SparkIngress::Fp8K32, partial_reply_bytes: None }],
            cuteafd_loader_plan::plan::layout::configured_spark_rings()?, spark_bytes,
            cuteafd_loader_kimi_k3::families::kimi_k3::spark::reserve_bytes(6, waves as u64, unit as u64)?)?;
        let arch = ArchContext::for_device("sm_120", capacity);
        let programs = ProgramSet::from_manifest(&manifest, &["kimik3"]);
        let code = cuteafd_loader_placement::placement::inventory::loaded_code_allowance(
            "kimik3", "exl3", false, 0, arch, Some(&programs));
        let resident = code.bytes;
        let runtime_inputs = || -> Result<_> {
            let mut i = inputs_for_ranks::<1>(&cfg);
            i.resident_weight_limit = ResidentWeights(options.coordinator_budget_bytes);
            i.rows = rows; i.waves = waves; i.unit_rows = Some(unit);
            i.lanes = 1; i.state_slots = slots; i.prefix_marks = marks;
            i.cache_format = cuteafd_core::MlaKvLayout::Fp8;
            i.lane_layouts = vec![[LaneLayout::for_ranks(&cfg, rows, unit, context,
                allocation::NativeScratch::from_manifest_for_ranks(&manifest, 1)?, 1)?]];
            i.fixed = vec![allocation::code_demand(0,
                code.pending(arch.context_bytes + resident, arch.context_bytes), 1)?];
            i.startup = cuteafd_loader_kimi_k3::families::kimi_k3::allocation::graph_reserve_demands(cuteafd_loader_kimi_k3::serving_capacity::kimi_prewarm::KimiCoreFormat::Bf16, 1, true)?;
            i.gpus[0] = GpuBudget { capacity_bytes: capacity, reserve_bytes: cuteafd_loader_placement::placement::reserve::gpu("kimi_k3"),
                baseline: Baseline::Measured { free_bytes: capacity - arch.context_bytes - resident } };
            Ok(i)
        };
        assert_eq!(request(runtime_inputs()?)?.resident_weight_limit,
            Some(ResidentWeights(options.coordinator_budget_bytes)));
        let mut i = runtime_inputs()?;
        i.rtx = Some(rtx); i.spark_budget = Some(spark);
        let mut host_options = options.clone();
        host_options.layout.as_mut().unwrap().kimi_device_sampling = false;
        let host_plan = plan_input.plan(&host_options)?;
        let mut host_inputs = i.clone();
        host_inputs.device_sampling = false;
        let host = admit(host_inputs)?;
        let admitted = admit(i)?;
        for (offline, live, device_sampling) in [(&report, &admitted, true), (&host_plan, &host, false)] {
            use cuteafd_loader_placement::placement::planner::{Phase, PhaseBudget};
            let growth = |phases: &[PhaseBudget], budget: &str| {
                let bytes = |phase| phases.iter().find(|p| p.budget == budget && p.phase == phase).unwrap().owned;
                bytes(Phase::Growth) - bytes(Phase::Ready)
            };
            for budget in ["rtx0", "host"] {
                let delta = growth(&live.receipt.phases, budget);
                assert_eq!(growth(&offline.phase_ledger.as_ref().unwrap().phases, budget), delta);
                assert_eq!(delta > 0, device_sampling);
            }
        }
        assert_eq!(report.phase_ledger.as_ref().context("Kimi planned policy")?.pool_policy,
            admitted.receipt.pool_policy, "Kimi plan and runtime policy must be identical");
        let memory = report.memory_layout.context("single-owner installed ledger")?;
        assert_eq!(memory.pool_tokens, admitted.placement.pool_tokens);
        assert_eq!(admitted.devices, [0]);
        assert!(admitted.placement.layers.iter().all(|layer| layer.mode == WHOLE));
        let devices = memory.devices.iter().filter(|d| d.kind == DeviceKind::Rtx).collect::<Vec<_>>();
        assert_eq!(devices.len(), 1);
        let planned = devices[0];
        assert_eq!(planned.index, 0);
        use cuteafd_loader_kimi_k3::families::kimi_k3::weight_layout;
        let global = weight_layout::GlobalLayout::ranks_with_core(&cfg, &Default::default(), 1)?;
        let layers = (0..cfg.layers).map(|layer|
            weight_layout::LayerLayout::ranks_with_core(&cfg, layer, WHOLE, &Default::default(), 1))
            .collect::<Result<Vec<_>>>()?;
        let arena = weight_layout::coordinator_arena(0,
            &global[0], &layers.iter().map(|pair| &pair[0]).collect::<Vec<_>>())?;
        // Each of the 69 whole KDA A_log views is 384 bytes, then aligns to 512.
        assert_eq!(arena.padding_bytes(), cfg.kda_layers() * 128);
        assert_eq!(arena.padding_bytes(), 8832);
        reconcile_arena(0, &arena, MemoryKind::Weights, &admitted.receipt.facts)?;
        for items in [&planned.items, &admitted.placement.items[0]] {
            let roots = items.iter().filter(|item| item.group == "weight arena").collect::<Vec<_>>();
            assert_eq!(roots.len(), 1);
            assert_eq!(roots[0].bytes, arena.bytes() as u64);
            assert!(!items.iter().any(|item| item.group == "kimi arena padding" || item.group == "Kimi global weights"
                || item.group == "layers" || item.group.starts_with("Kimi layer ")));
        }
        let runtime_bytes = admitted.placement.items[0].iter().map(|item| item.bytes).sum::<u64>();
        // The plan's named-reserve item (absent at the default 0) is the runtime's kept-free bytes.
        assert_eq!(planned.used_bytes(), runtime_bytes + cuteafd_loader_placement::placement::reserve::gpu("kimi_k3"));
        let mark_bytes = cfg.kda_layers() as u64 * (cfg.kda_state_bytes() + cfg.kda_conv_bytes());
        assert_eq!(planned.items.iter().filter(|item| item.category == Category::Prefix)
            .map(|item| item.bytes).sum::<u64>(), mark_bytes * marks as u64);
        assert!(!planned.items.iter().any(|item| item.group.starts_with("Kimi peer ")));
        Ok(())
    }

    #[test]
    fn live_admission_enforces_exact_resident_weight_cap() -> Result<()> {
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        let globals = cuteafd_loader_kimi_k3::families::kimi_k3::weight_layout::GlobalLayout::pair(&cfg)?;
        let layers = (0..cfg.layers).map(|layer|
            cuteafd_loader_kimi_k3::families::kimi_k3::weight_layout::LayerLayout::pair(&cfg, layer, LayerMode::HeadSplit))
            .collect::<Result<Vec<_>>>()?;
        let arena = cuteafd_loader_kimi_k3::families::kimi_k3::weight_layout::coordinator_arena(0,
            &globals[0], &layers.iter().map(|pair| &pair[0]).collect::<Vec<_>>())?;
        let expected = arena.bytes() as u64;
        for (gib, accepted) in [(80u64, true), (1, false)] {
            let mut i = inputs(&cfg);
            i.resident_weight_limit = ResidentWeights(gib << 30);
            i.attention = Some(AttentionPlacement::Heads);
            i.requested_pool = Some(262144);
            i.serving_context = cuteafd_loader_placement::placement::planner::Context::pinned(262144);
            i.prefix_marks = 0;
            i.lanes = 1;
            i.lane_layouts = vec![std::array::from_fn(|_| LaneLayout::new(&cfg, i.rows,
                test_unit(i.rows, i.waves, i.unit_rows), 262144,
                super::super::device::NativeScratch { kda: 1024, mla: [512, 0, 1024] }).unwrap())];
            let admitted = admit(i);
            if accepted {
                assert_eq!(admitted?.placement.pool_tokens, 262144);
            } else {
                let error = admitted.err().context("live admission must refuse the cap")?;
                let typed = error.downcast_ref::<cuteafd_loader_placement::placement::planner::Refusal>()
                    .context("typed live refusal")?;
                assert_eq!(*typed, cuteafd_loader_placement::placement::planner::Refusal::ResidentWeightLimit {
                    gpu: 0, required: expected, limit: gib << 30 });
            }
        }
        Ok(())
    }


    #[test]
    fn installed_max_planner_and_runtime_remaining_kv_match_per_gpu() -> Result<()> {
        use cuteafd_loader::plan::testing;
        use cuteafd_loader_kimi_k3::families::kimi_k3::allocation;
        use cuteafd_loader_plan::{plan, plan::layout::LayoutOptions, plan::ExpertPlacement, plan::PlanOptions};
        use cuteafd_core::memory_layout::DeviceKind;
        use clap::Parser;
        #[derive(clap::Parser)]
        struct PrefixCli { #[command(flatten)] serve: super::super::serve::ServeArgs }
        let snapshot = tempfile::tempdir()?;
        testing::write_kimi_snapshot(snapshot.path(), true);
        let plan_input = cuteafd_loader::plan::testing::BudgetedPlanInput::open(snapshot.path())?;
        let package_root = tempfile::tempdir()?;
        let manifest_path = testing::write_kimi_installed_inventory(package_root.path(), false);
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest_path)?)?;
        let cfg = KimiK3Config::from_hf(&testing::kimi_k3_config())?;
        let context = 1_048_576;
        let capacity = cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES;
        let spark_bytes = 115_964_116_992;
        use cuteafd_core::MlaKvLayout;
        let automatic = plan_input.plan_spark_count(&PlanOptions {
            vision: plan::MediaMode::Off,
            attention_placement: Some(AttentionPlacement::Layers),
            placement: ExpertPlacement::Sparks { ranks: 6 },
            layout: Some(LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                rtx_bytes: vec![capacity; 2], concurrency: 16,
                workspace_manifest: Some(manifest_path.clone()),
                spark_allocation_budget_bytes: Some(spark_bytes), ..Default::default() }),
            ..Default::default()
        }, 6, Some(6))?;
        ensure!(automatic.fits && automatic.placement_supported && automatic.executable(), "Auto shape/pool: {:?}", automatic.hints);
        assert!(!automatic.hints.iter().any(|hint| hint.what.contains("prefill reserve does not fit")));
        assert_eq!((automatic.prefill_unit_rows, automatic.prefill_waves), (Some(2752), Some(3)));
        let unit = automatic.prefill_unit_rows.context("planned Kimi unit rows")? as usize;
        let receive = cuteafd_loader_kimi_k3::families::kimi_k3::core::exchange_recv_bytes(unit)?;
        crate::shared::peer_split::validate_slot_sizes([0, 1], &[receive])?;
        let diagnostics = cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics();
        let demands = super::super::startup::exchange_demands(&Default::default(), unit, diagnostics)?;
        assert_eq!(demands.iter().filter(|d| d.group == "Kimi peer receive")
            .map(|d| d.bytes).collect::<Vec<_>>(), [receive as u64; 2]);
        // The max config's remote DFlash bridge has control-only slots. Its
        // planner charge and runtime extents must agree before touching CUDA.
        use cuteafd_loader_plan::{placement::draft::BRIDGE_SLOT_SIZES, placement::draft::BRIDGE_EXCHANGE_BYTES};
        crate::shared::peer_split::validate_slot_sizes([0, 1], &BRIDGE_SLOT_SIZES)?;
        assert_eq!(BRIDGE_SLOT_SIZES.iter().sum::<usize>() as u64 + 256 + 256, BRIDGE_EXCHANGE_BYTES);
        let draft = draft_layout(16, 16, context);
        let demands = super::super::draft::bridge_demands(&draft,
            automatic.prefill_span_rows.context("planned Kimi span rows")? as usize)?;
        for gpu in 0..2 {
            let exchange = demands.iter().find(|demand| demand.gpu == gpu && demand.group == "DFlash bridge exchange")
                .context("planned Kimi remote draft exchange")?;
            assert_eq!(exchange.bytes, BRIDGE_EXCHANGE_BYTES);
        }
        assert!(automatic.memory_layout.context("automatic Kimi ledger")?.pool_tokens
            >= cuteafd_core::memory_policy::AGENTIC_FLOOR_TOKENS);
        let mut refused = 0;
        for ((slots, prefix_slots, host_cache_bytes, entries, format, requested_pool), waves) in [
            (16, Some(1), Some(0), 20, MlaKvLayout::Fp8, None),
            (8, None, Some(32 << 30), 20, MlaKvLayout::Fp8, None),
            (16, None, Some(8 << 30), 20, MlaKvLayout::Fp8, None),
            (8, None, Some(0), 20, MlaKvLayout::Bf16, None),
        ].into_iter().flat_map(|case| [2usize, 3, 4].map(move |waves| (case, waves)))
            // Reduced Spark scratch lets all automatic pools fit; retain an
            // explicitly infeasible pool to exercise the typed refusal path.
            .chain([((8, None, Some(0), 20, MlaKvLayout::Bf16, Some(1 << 30)), 3)]) {
            let shape = cuteafd_loader_placement::serving_capacity::prefill_waves::prefill_shape(6,
                Default::default(), cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillOverrides {
                    waves: Some(waves as u64), ..Default::default()
                })?;
            let rows = shape.span_rows as usize;
            let unit = shape.unit_rows as usize;
            let rule = crate::shared::prefix::MarkRule { lanes: slots as usize, entries,
                budget_bytes: 512 << 20, host: host_cache_bytes != Some(0) };
            let mark_bytes = cfg.kda_layers() as u64 * (cfg.kda_state_bytes() + cfg.kda_conv_bytes());
            let marks = prefix_slots.unwrap_or_else(|| rule.slots(usize::try_from(mark_bytes).unwrap()) as u64);
            assert_eq!(marks, if entries == 0 { 0 } else if rule.host { 2 } else { 1 });
            let options = PlanOptions { vision: plan::MediaMode::Off, attention_placement: Some(AttentionPlacement::Layers), placement: ExpertPlacement::Sparks { ranks: 6 },
                layout: Some(LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![capacity; 2], prefill_rows: unit as u64, prefill_lanes: waves as u64,
                    concurrency: slots, state_slots: Some(slots), prefix_slots,
                    mimo_prefix_entries: entries as u64, mimo_prefix_mark_bytes: rule.budget_bytes,
                    context_tokens: context as u64, pool_tokens: requested_pool, host_cache_bytes, mla_kv: format,
                    workspace_manifest: Some(manifest_path.clone()), onboard: Some(OnboardSetting::Auto),
                    spark_allocation_budget_bytes: Some(spark_bytes), ..Default::default() }), ..Default::default() };
            let report = plan_input.plan(&options)?;
            assert_eq!((report.prefill_unit_rows, report.prefill_waves, report.prefill_span_rows),
                (Some(unit as u64), Some(waves as u64), Some(rows as u64)));
            let catalog = plan_input.expert_catalog()?;
            let package = allocation::expert_package_for_ranks_codebook(&manifest_path, 2, catalog.exl3().unwrap().codebook())?;
            // Startup charges hook-local owners (TP2 workspace, Spark endpoint,
            // peer exchange, graphs) at the unit; row planes at the lane.
            let mut rtx = plan_rtx(&cfg, &catalog, package, unit, 92)?;
            rtx.layers = Onboard::Auto;
            let working = SparkWorkingSet { rtx_layers: vec![], spark_layers: (1..93).collect(),
                spark_ranks: 6, prefill_lanes: 1 };
            let spark = SparkBudgetInventory::exl3(&catalog, &working,
                &[cuteafd_core::SparkEndpoint { ring_depth: None, capacity: unit as u32, ingress: cuteafd_core::SparkIngress::Fp8K32, partial_reply_bytes: None }],
                cuteafd_loader_plan::plan::layout::configured_spark_rings()?, spark_bytes,
                cuteafd_loader_kimi_k3::families::kimi_k3::spark::reserve_bytes(6, waves as u64, unit as u64)?)?;
            let programs = ProgramSet::from_manifest(&manifest, &["kimik3"]);
            let arch = ArchContext::for_device("sm_120", capacity);
            // The installed plan resolves the same pinned host retention this
            // case asks for; the runtime must be given that quota too, or its
            // coordinator ledger omits the retained prefix and its mapping.
            let prefix_cli = PrefixCli::try_parse_from(["serve", "--snapshot", "/fixture",
                "--native-lib", "/native",
                "--peers", "127.0.0.1:19000,127.0.0.1:19001,127.0.0.1:19002,127.0.0.1:19003,127.0.0.1:19004,127.0.0.1:19005",
                "--host-cache-bytes", &host_cache_bytes.unwrap_or(0).to_string()])?;
            let prefix_args = prefix_cli.serve.prefix;
            let mut i = inputs(&cfg);
            i.prefix = Some(&prefix_args);
            i.cache_format = format;
            i.requested_pool = requested_pool;
            i.rows = rows; i.waves = waves; i.unit_rows = Some(unit);
            i.lanes = 1; i.state_slots = slots as usize; i.prefix_marks = marks as usize;
            i.lane_layouts = vec![std::array::from_fn(|_| LaneLayout::new(&cfg, rows, test_unit(rows, i.waves, i.unit_rows), context,
                allocation::NativeScratch::from_manifest(&manifest).unwrap()).unwrap())];
            i.fixed = super::super::startup::exchange_demands(&i.core, unit, diagnostics)?;
            i.startup = cuteafd_loader_kimi_k3::families::kimi_k3::allocation::graph_reserve_demands(cuteafd_loader_kimi_k3::serving_capacity::kimi_prewarm::KimiCoreFormat::Bf16, 2, true)?;
            for rank in 0..2 {
                let code = cuteafd_loader_placement::placement::inventory::loaded_code_allowance(
                    "kimik3", "exl3", true, rank as u8, arch, Some(&programs));
                // Model an identical post-module sample: context + resident code are
                // already allocated; actual native head handles are separate future owners.
                let resident = code.bytes;
                i.gpus[rank] = GpuBudget { capacity_bytes: capacity, reserve_bytes: cuteafd_loader_placement::placement::reserve::gpu("kimi_k3"),
                    baseline: Baseline::Measured { free_bytes: capacity - arch.context_bytes - resident } };
                i.fixed.push(super::super::startup::code_demand(rank,
                    code.pending(arch.context_bytes + resident, arch.context_bytes))?);
            }
            i.rtx = Some(rtx); i.spark_budget = Some(spark);
            let admitted = match admit(i) {
                Ok(admitted) => {
                    ensure!(report.fits && report.placement_supported,
                        "concurrency={slots} waves={waves} format={format}: {:?}", report.hints);
                    admitted
                }
                Err(error) => {
                    assert!(!report.fits && !report.placement_supported,
                        "planner admitted a shape refused by runtime: {error:#}");
                    use cuteafd_loader_placement::placement::planner::Refusal;
                    let typed = error.downcast_ref::<Refusal>()
                        .context("explicit Kimi capacity refusal must remain typed")?;
                    match typed {
                        Refusal::FullContextShortfall { context: floor, tokens, .. } =>
                            assert!(*floor == context as u64 && *tokens < *floor, "{typed}"),
                        Refusal::Capacity { required, available, .. } =>
                            assert!(required > available, "{typed}"),
                        Refusal::PoolBelowContext { tokens, context: floor } =>
                            assert!(*tokens < *floor, "{typed}"),
                        Refusal::PoolExceedsMemoryBound { requested, bound } => {
                            assert_eq!(Some(*requested), requested_pool);
                            let derived = 2 * capacity / (cfg.mla_layers() as u64 * 64
                                * format.record_bytes() as u64) * 64;
                            assert_eq!(*bound, derived);
                            assert!(*requested > *bound, "{typed}");
                            assert!(typed.to_string().contains(&format!("memory-derived bound of {bound} tokens")));
                        }
                        _ => panic!("unexpected Kimi capacity refusal: {typed}"),
                    }
                    // Planner uses Baseline::Planned ("CUDA context (estimated)" + descriptive
                    // KDA state label) while runtime uses Baseline::Measured (context already
                    // subtracted from free_bytes, "Kimi KDA active state"). Verify exact match
                    // on the refusal header (context, pool tokens, budget, phase, required &
                    // available bytes) AND strict set equality on every owner name after
                    // mapping those two Baseline::Planned-only label differences.
                    let rendered = typed.to_string();
                    let parse_owners = |text: &str| -> Option<(String, Vec<String>)> {
                        let (head, rest) = text.split_once("; owners [")?;
                        let (list, _) = rest.split_once(']')?;
                        let mut owners: Vec<String> = list.split(", \"")
                            .map(|s| s.trim_matches('"').to_string())
                            .filter(|s| !s.is_empty() && !s.starts_with("CUDA context (estimated)."))
                            .map(|s| if let Some(rank) = s.strip_prefix("KDA FP32 state + BF16 conv, ")
                                .and_then(|r| r.rsplit_once('.').map(|(_, r)| r)) {
                                format!("Kimi KDA active state.{rank}")
                            } else { s })
                            .collect();
                        owners.sort();
                        Some((head.to_string(), owners))
                    };
                    if let Some((expected_head, expected_owners)) = parse_owners(&rendered) {
                        assert!(report.hints.iter().any(|hint| {
                            parse_owners(&hint.what).is_some_and(|(h, o)| h.contains(&expected_head) && o == expected_owners)
                        }), "planner/runtime capacity refusal differs: {:?}; {error:#}", report.hints);
                    } else {
                        assert!(report.hints.iter().any(|hint| hint.what.contains(&rendered)),
                            "planner/runtime capacity refusal differs: {:?}; {error:#}", report.hints);
                    }
                    assert_eq!(report.memory_layout.context("refused Kimi ledger")?.pool_tokens, 0);
                    refused += 1;
                    continue;
                }
            };
            assert_eq!(report.phase_ledger.as_ref().context("TP2 Kimi planned policy")?.pool_policy,
                admitted.receipt.pool_policy, "TP2 Kimi plan and serve policy must match");
            let memory = report.memory_layout.context("installed Kimi planner ledger")?;
            assert_eq!(memory.pool_tokens, admitted.placement.pool_tokens);
            assert_eq!(admitted.mark_selection.slots, marks);
            for rank in 0..2 {
                let planned = memory.devices.iter().find(|d| d.kind == DeviceKind::Rtx && d.index == rank as u32)
                    .context("planned RTX rank")?;
                let planned_marks = planned.items.iter().filter(|item| item.category == Category::Prefix)
                    .map(|item| item.bytes).sum::<u64>();
                assert_eq!(planned_marks, mark_bytes as u64 / 2 * marks,
                    "rank {rank}, concurrency {slots}, {format}: planner must charge runtime staging marks");
                let runtime_bytes = admitted.placement.items[rank].iter().map(|item| item.bytes).sum::<u64>();
                assert_eq!(planned.used_bytes(), runtime_bytes + cuteafd_loader_placement::placement::reserve::gpu("kimi_k3"),
                    "rank {rank}, {format}: installed planner and runtime must charge identical owners");
            }
            assert!(admitted.placement.pool_tokens >= context as u64);
        }
        assert!(refused > 0, "the explicit-shape matrix must exercise a real capacity refusal");
        Ok(())
    }

    #[test]
    fn layers_graphs_and_native_owners_follow_the_admitted_uneven_split() -> Result<()> {
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        let mut i = inputs(&cfg);
        i.attention = Some(AttentionPlacement::Layers);
        let reserve = cuteafd_loader_kimi_k3::families::kimi_k3::allocation::graph_reserve_demands(cuteafd_loader_kimi_k3::serving_capacity::kimi_prewarm::KimiCoreFormat::Bf16, 2, true)?;
        i.startup = reserve.clone();
        // A fixed asymmetric owner makes equal layer counts the wrong balance.
        let whole = LayerLayout::pair(&cfg, 3,
            LayerMode::Whole { gpu: 0, ffn: FfnMode::Split })?[0].attention_bytes()? as u64;
        i.fixed.push(Demand::new(1, Category::Runtime, "asymmetric runtime owner",
            3 * (whole + (2_097_152 * i.cache_format.record_bytes()) as u64), Basis::Exact));
        let admitted = admit(i)?;
        let owners = [0, 1].map(|rank| admitted.placement.layers.iter().filter(|layer|
            matches!(layer.mode, LayerMode::Whole { gpu, .. } if usize::from(gpu) == rank)).count());
        assert!(owners[0] > owners[1], "{owners:?}");
        let graphs = admitted.graph_set.as_ref().context("admitted graph set")?;
        super::super::graphs::check_placement(&cfg, &admitted.placement, &graphs.keys)?;
        for rank in 0..2 {
            let bytes = admitted.placement.items[rank].iter().filter(|item| item.group == super::super::graphs::RESERVE)
                .map(|item| item.bytes).sum::<u64>();
            assert_eq!(bytes, reserve[rank].bytes);
            for (layer, assignment) in admitted.placement.layers.iter().enumerate() {
                let layouts = LayerLayout::pair(&cfg, layer, assignment.mode)?;
                assert_eq!(admitted.layouts[layer][rank].bytes()?, layouts[rank].bytes()?);
            }
        }
        Ok(())
    }

    #[test]
    fn planner_equals_runtime_context_extent_at_256k_512k_and_1m() -> Result<()> {
        use clap::Parser;
        use cuteafd_loader::plan::testing;
        use cuteafd_loader_plan::{plan, plan::layout::LayoutOptions, plan::ExpertPlacement, plan::PlanOptions};
        let snapshot = tempfile::tempdir()?;
        testing::write_kimi_snapshot(snapshot.path(), true);
        let plan_input = cuteafd_loader::plan::testing::BudgetedPlanInput::open(snapshot.path())?;
        let cfg = KimiK3Config::from_hf(&testing::kimi_k3_config())?;
        for format in [cuteafd_core::MlaKvLayout::Bf16, cuteafd_core::MlaKvLayout::Fp8] {
            let mut lane_bytes = Vec::new();
            let mut cache_bytes = Vec::new();
            for context in [262_144, 524_288, 1_048_576] {
                let text = context.to_string();
                let cli = crate::cli::Cli::try_parse_from(["cuteafd", "serve-kimi", "--snapshot", "/fixture",
                    "--native-lib", "/fixture.so", "--max-context-tokens", &text, "--pool-tokens", &text,
                    "--mla-kv-cache", format.label()])?;
                let crate::cli::Commands::ServeKimi(args) = cli.command else { panic!("Kimi command") };
                let mut i = inputs(&cfg);
                i.cache_format = args.kv_cache;
                i.serving_context = cuteafd_loader_placement::placement::planner::Context::pinned(context);
                i.requested_pool = args.pool_tokens;
                i.lane_layouts = vec![std::array::from_fn(|_| LaneLayout::new(&cfg, i.rows, test_unit(i.rows, i.waves, i.unit_rows), args.max_context.unwrap(),
                    super::super::device::NativeScratch { kda: 1024, mla: [512, 0, 1024] }).unwrap()); i.lanes];
                lane_bytes.push(i.lane_layouts[0][0].bytes()?);
                let mut under = request(i)?;
                assert_eq!(under.pool.compiled_context(), context);
                assert_eq!(under.pool.floor(), context);
                under.pool = cuteafd_loader_placement::placement::prepare_pool(cuteafd_loader_placement::placement::PoolFacts::new(under.pool.context(), Some(context - 64), 64)).unwrap();
                assert_eq!(solve(&under), Err(PlacementError::RequestedBelowContext {
                    requested: context - 64, floor: context,
                }));
                let mut i = inputs(&cfg);
                i.cache_format = format;
                i.serving_context = cuteafd_loader_placement::placement::planner::Context::pinned(context);
                i.requested_pool = Some(context);
                for layouts in &mut i.lane_layouts {
                    for layout in layouts {
                        *layout = LaneLayout::new(&cfg, i.rows, test_unit(i.rows, i.waves, i.unit_rows), context as usize,
                            super::super::device::NativeScratch { kda: 1024, mla: [512, 0, 1024] })?;
                    }
                }
                let admitted = admit(i)?;
                let mut options = PlanOptions { attention_placement: Some(AttentionPlacement::Layers), placement: ExpertPlacement::Sparks { ranks: 6 },
                    layout: Some(LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2], concurrency: 2,
                        mla_kv: format, context_tokens: context, pool_tokens: Some(context), prefix_slots: Some(2),
                        host_cache_bytes: Some(0), onboard: Some(OnboardSetting::Auto), ..Default::default() }),
                    ..Default::default() };
                let report = plan_input.plan(&options)?;
                ensure!(report.fits && report.placement_supported, "{:?}", report.hints);
                let memory = report.memory_layout.context("Kimi planned layout")?;
                assert_eq!(memory.pool_tokens, admitted.placement.pool_tokens);
                assert_eq!(memory.pool_tokens, context);
                let mut total = 0;
                for rank in 0..2 {
                    let mla = super::super::mla::CacheLayout::new(&cfg, &admitted.placement, rank, format)?;
                    total += mla.bytes();
                    let planned = memory.devices.iter().find(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Rtx
                        && d.index == rank as u32).context("planned RTX")?;
                    let kv = |items: &[cuteafd_core::memory_layout::Item]| items.iter()
                        .filter(|item| item.category == Category::Kv).map(|item| item.bytes).sum::<u64>();
                    assert_eq!(kv(&planned.items), kv(&admitted.placement.items[rank]), "rank {rank}, context {context}, format {format}");
                }
                cache_bytes.push(total);
                options.layout.as_mut().unwrap().pool_tokens = Some(context - 64);
                let refused = plan_input.plan(&options)?;
                assert!(!refused.fits, "planner must not shrink the explicit context floor");
            }
            let i = inputs(&cfg);
            let banks = i.lane_layouts[0][0].metadata_banks();
            assert_eq!(lane_bytes[1] - lane_bytes[0], banks << 20);
            assert_eq!(lane_bytes[2] - lane_bytes[0], 3 * banks << 20);
            assert_eq!(cache_bytes[1] - cache_bytes[0], 24 * (524_288 - 262_144) * format.record_bytes());
            assert_eq!(cache_bytes[2] - cache_bytes[0], 24 * (1_048_576 - 262_144) * format.record_bytes());
        }
        Ok(())
    }

    fn check_automatic_pool_runtime(cfg: &KimiK3Config, format: cuteafd_core::MlaKvLayout) -> Result<()> {
        use cuteafd_core::memory_policy::AGENTIC_FLOOR_TOKENS;
        let mut i = inputs(cfg);
        i.cache_format = format;
        i.serving_context = cuteafd_loader_placement::placement::planner::Context::automatic(cfg.max_position as u64);
        i.lane_layouts = vec![std::array::from_fn(|_| LaneLayout::new(cfg, i.rows, test_unit(i.rows, i.waves, i.unit_rows), cfg.max_position,
            super::super::device::NativeScratch { kda: 1024, mla: [512, 0, 1024] }).unwrap()); i.lanes];
        let request = request(i)?;
        assert_eq!(request.pool.floor(), AGENTIC_FLOOR_TOKENS);
        assert_eq!(request.pool.compiled_context(), cfg.max_position as u64);
        assert!(request.pool.target() > request.pool.floor());
        assert!(solve(&request)?.pool_tokens > request.pool.floor());
        Ok(())
    }

    #[test]
    fn automatic_pool_runtime_clamps_to_model_and_admission() -> Result<()> {
        use cuteafd_loader::plan::testing;
        let cfg = KimiK3Config::from_hf(&testing::kimi_k3_config())?;
        for format in [cuteafd_core::MlaKvLayout::Bf16, cuteafd_core::MlaKvLayout::Fp8] {
            check_automatic_pool_runtime(&cfg, format)?;
        }
        Ok(())
    }

    #[test]
    fn automatic_pool_serves_model_maximum_clamped_to_admission() -> Result<()> {
        use cuteafd_core::memory_policy::AGENTIC_FLOOR_TOKENS;
        use cuteafd_loader::plan::testing;
        use cuteafd_loader_plan::{plan, plan::layout::LayoutOptions, plan::ExpertPlacement, plan::PlanOptions};
        let snapshot = tempfile::tempdir()?;
        testing::write_kimi_snapshot(snapshot.path(), true);
        let plan_input = cuteafd_loader::plan::testing::BudgetedPlanInput::open(snapshot.path())?;
        let cfg = KimiK3Config::from_hf(&testing::kimi_k3_config())?;
        for format in [cuteafd_core::MlaKvLayout::Bf16, cuteafd_core::MlaKvLayout::Fp8] {
            check_automatic_pool_runtime(&cfg, format)?;
            // Both runtime formats reach the same automatic context contract;
            // one complete plan verifies the external report/notes seam.
            if format != cuteafd_core::MlaKvLayout::Fp8 { continue; }
            let report = plan_input.plan(&PlanOptions {
                attention_placement: Some(AttentionPlacement::Layers),
                placement: ExpertPlacement::Sparks { ranks: 6 },
                layout: Some(LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2], concurrency: 2,
                    mla_kv: format, prefix_slots: Some(2), host_cache_bytes: Some(0),
                    onboard: Some(OnboardSetting::Auto), ..Default::default() }),
                ..Default::default()
            })?;
            ensure!(report.fits && report.placement_supported, "{:?}", report.hints);
            let memory = report.memory_layout.context("Kimi default planned layout")?;
            assert!(memory.pool_tokens > AGENTIC_FLOOR_TOKENS);
            let served = (cfg.max_position as u64).min(memory.pool_tokens);
            assert!(memory.notes.iter().any(|note| note.contains(&format!("API max context: {served} tokens; compiled max context: 1048576 tokens"))));
        }
        Ok(())
    }

    #[test]
    fn diagnostic_prefix_admits_only_selected_layers_and_uses_shared_plan() -> Result<()> {
        let full = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        for layers in [1, 2, 4, 5, 12, 92, 93] {
            let selected = prefix(&full, layers)?;
            check_prefix(&full, &selected)?;
            let mut input = inputs(&selected);
            input.requested_pool = Some(2 << 20);
            let admitted = admit(input)?;
            assert_eq!(admitted.execution_plan()?.modes().len(), layers);
            assert_eq!(admitted.layouts.len(), layers);
            assert_eq!(admitted.cfg, selected);
            assert!(admitted.working_set().spark_layers.iter().all(|&layer| layer < layers));
        }
        for layers in [0, 94] { assert!(prefix(&full, layers).is_err()); }
        let mut changed = prefix(&full, 4)?;
        changed.rms_norm_eps *= 2.0;
        assert!(check_prefix(&full, &changed).is_err());
        let mut changed = prefix(&full, 4)?;
        changed.attention[0] = KimiAttention::Mla;
        assert!(check_prefix(&full, &changed).is_err());
        Ok(())
    }

    #[test]
    fn owned_mla_charges_nonowner_ffn_and_exact_native_weights() -> Result<()> {
        let cfg = cfg();
        let admitted = cuteafd_core::memory_policy::MemoryPolicy { kv_max: Some(2 << 20),
            ..Default::default() }.scoped(|| admit(inputs(&cfg)))?;
        assert_eq!(admitted.placement.pool_tokens, 2 << 20);
        for (layer, owner) in [(1, 0), (3, 1)] {
            assert_eq!(admitted.placement.layers[layer].mode, LayerMode::Whole { gpu: owner, ffn: FfnMode::Split });
            let nonowner = usize::from(1 - owner);
            assert_eq!(admitted.layouts[layer][nonowner].attention_bytes()?, 0);
            let bytes = admitted.layouts[layer][nonowner].bytes()? as u64;
            assert!(bytes > 0);
            admitted.check_global(nonowner, nonowner as i32)?;
            assert!(!admitted.placement.items[nonowner].iter().any(|item| item.group.starts_with("Kimi layer ")));
        }
        let working = admitted.working_set();
        assert!(working.rtx_layers.is_empty());
        assert_eq!(working.spark_layers, cfg.dense.iter().enumerate().filter_map(|(layer, dense)| (!dense).then_some(layer)).collect::<Vec<_>>());
        assert_eq!(working.spark_ranks, 6);
        Ok(())
    }

    #[test]
    fn mixed_k6_weights_match_shared_admission_in_owned_and_split_modes() -> Result<()> {
        use cuteafd_loader_io::formats::exl3_storage::Exl3Codebook;
        use cuteafd_loader_kimi_k3::{families::kimi_k3::core::CoreInventory, families::kimi_k3::core::CoreProjection, families::kimi_k3::core::split};
        let cfg=cfg();
        let mut core=CoreInventory::default();
        for (layer,leaf,shape,stored_outputs) in [
            (0,"self_attn.q_proj",[12288,7168],12288),
            (0,"self_attn.k_proj",[12288,7168],12288),
            (0,"self_attn.v_proj",[12288,7168],12288),
            (0,"self_attn.g_proj",[12288,7168],12288),
            (0,"self_attn.o_proj",[7168,12288],7168),
            (1,"self_attn.q_a_proj",[1536,7168],1536),
            (1,"self_attn.q_b_proj",[18432,1536],18432),
            (1,"self_attn.g_proj",[12288,7168],12288),
            (1,"self_attn.kv_a_proj_with_mqa",[576,7168],640),
            (1,"self_attn.o_proj",[7168,12288],7168),
            (2,"block_sparse_moe.shared_experts.gate_proj",[6144,7168],6144),
            (2,"block_sparse_moe.shared_experts.up_proj",[6144,7168],6144),
            (2,"block_sparse_moe.shared_experts.down_proj",[7168,6144],7168),
            (1,"block_sparse_moe.routed_expert_down_proj",[3584,7168],3584),
            (1,"block_sparse_moe.routed_expert_up_proj",[7168,3584],7168),
            (2,"block_sparse_moe.routed_expert_down_proj",[3584,7168],3584),
            (2,"block_sparse_moe.routed_expert_up_proj",[7168,3584],7168)] {
            let stem=format!("language_model.model.layers.{layer}.{leaf}");
            core.projections.insert(stem.clone(),CoreProjection{split:split(&stem).unwrap(),stem,
                bits:6,codebook:Exl3Codebook::Mul1,shape,stored_outputs,source_bytes:0});
        }
        let stem="language_model.lm_head".to_owned();
        core.projections.insert(stem.clone(),CoreProjection{split:split(&stem).unwrap(),stem,bits:6,
            codebook:Exl3Codebook::Mul1,shape:[cfg.vocab_size,cfg.hidden],stored_outputs:cfg.vocab_size,source_bytes:0});
        for attention in [Some(AttentionPlacement::Layers),Some(AttentionPlacement::Heads)] {
            let mut i=inputs(&cfg);i.core=core.clone();i.attention=attention;
            let mixed=admit(i)?;
            let mut i=inputs(&cfg);i.attention=attention;
            let original=admit(i)?;
            let expected_global=GlobalLayout::pair_with_core(&cfg,&core)?;
            for rank in 0..2 {
                assert_eq!(mixed.global_layouts[rank],expected_global[rank]);
                mixed.check_global(rank, rank as i32)?;
                assert_eq!(mixed.io_layouts[rank],IoLayout::with_core(&cfg,rank,mixed.lane_layouts[0][rank].rows(),&core)?);
            }
            assert!(mixed.global_layouts[1].bytes()?<original.global_layouts[1].bytes()?);
            let mut freed=[0;2];
            for (layer,assignment) in mixed.placement.layers.iter().enumerate() {
                let expected=LayerLayout::pair_with_core(&cfg,layer,assignment.mode,&core)?;
                let baseline=LayerLayout::pair(&cfg,layer,assignment.mode)?;
                for rank in 0..2 {
                    assert_eq!(mixed.layouts[layer][rank],expected[rank]);
                    freed[rank]+=baseline[rank].bytes()? - expected[rank].bytes()?;
                }
            }
            for rank in 0..2 {
                let charge=|a:&Admission<'_>|a.layouts.iter().map(|pair| pair[rank].bytes().unwrap() as u64).sum::<u64>();
                let baseline_same_placement=mixed.placement.layers.iter().enumerate().map(|(layer,assignment)|
                    LayerLayout::pair(&cfg,layer,assignment.mode).unwrap()[rank].bytes().unwrap() as u64).sum::<u64>();
                assert_eq!(baseline_same_placement-charge(&mixed),freed[rank] as u64);
                assert!(freed[rank]>0);
                if attention == Some(AttentionPlacement::Heads) {assert_eq!(charge(&original)-charge(&mixed),freed[rank] as u64);}
            }
            // BF16 KDA fallback is selected by the inventory, with no mode flag.
            for rank in 0..2 {
                assert_eq!(mixed.layouts[2][rank].attention_bytes()?,
                    LayerLayout::pair(&cfg,2,LayerMode::HeadSplit)?[rank].attention_bytes()?);
            }
        }
        Ok(())
    }

    #[test]
    fn explicit_heads_preserves_ffns_and_replicates_mla_cache() -> Result<()> {
        cuteafd_core::memory_policy::MemoryPolicy { kv_max: Some(2 << 20), ..Default::default() }.scoped(|| {
            let cfg = cfg();
            let owned = admit(inputs(&cfg))?;
            let mut i = inputs(&cfg);
            i.attention = Some(AttentionPlacement::Heads);
            let heads = admit(i)?;
            assert!(heads.placement.layers.iter().all(|layer| layer.mode == LayerMode::HeadSplit));
            let records = |admitted: &Admission| admitted.placement.items.iter().flatten()
                .filter(|item| item.group == "records").map(|item| item.bytes).sum::<u64>();
            assert_eq!(records(&heads), 2 * records(&owned));
            for rank in 0..2 {
                for category in [Category::Kv, Category::Workspace, Category::Prefix] {
                    let state = |a: &Admission| a.placement.items[rank].iter().filter(|item|
                        item.category == category && item.group.starts_with("Kimi")).map(|item| item.bytes).sum::<u64>();
                    assert_eq!(state(&heads), state(&owned));
                }
            }
            Ok(())
                })
    }

    #[test]
    fn compact_cache_admission_and_owner_ranges_use_the_same_record() -> Result<()> {
        let cfg = cfg();
        for attention in [Some(AttentionPlacement::Layers), Some(AttentionPlacement::Heads)] {
            for format in [cuteafd_core::MlaKvLayout::Bf16, cuteafd_core::MlaKvLayout::Fp8] {
                let mut input = inputs(&cfg);
                input.cache_format = format;
                input.attention = attention;
                let admitted = admit(input)?;
                for rank in 0..2 {
                    let layout = admitted.check_mla(rank, rank as i32)?;
                    let layers = if attention == Some(AttentionPlacement::Heads) { 2 } else { 1 };
                    assert_eq!(layout.bytes(), layers * admitted.placement.pool_tokens as usize * format.record_bytes());
                    for layer in [1, 3] {
                        if let Ok((offset, bytes)) = layout.page_range(layer, 1, 17) {
                            assert_eq!(offset, 64 * format.record_bytes());
                            assert_eq!(bytes, 17 * format.record_bytes());
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn mla_cache_residency_and_pages_follow_accepted_core_views() -> Result<()> {
        cuteafd_core::memory_policy::MemoryPolicy { kv_max: Some(2 << 20), ..Default::default() }.scoped(|| {
            let cfg = cfg();
            let owned = admit(inputs(&cfg))?;
            let mut i = inputs(&cfg);
            i.attention = Some(AttentionPlacement::Heads);
            let heads = admit(i)?;
            let tokens = owned.placement.pool_tokens as usize;
            let pages = tokens / MLA_PAGE_ROWS;
            let layer_bytes = tokens * MLA_RECORD_BYTES;
            for rank in 0..2 {
                let layout = owned.check_mla(rank, rank as i32)?;
                assert_eq!(layout.bytes(), layer_bytes);
                assert_eq!(heads.check_mla(rank, rank as i32)?.bytes(), 2 * layer_bytes);
                for layer in 0..cfg.layers {
                    let resident = layer == 1 + 2 * rank;
                    assert_eq!(layout.page_range(layer, 0, 64).is_ok(), resident);
                    assert_eq!(heads.mla_layouts[rank].page_range(layer, 0, 64).is_ok(),
                        cfg.attention[layer] == KimiAttention::Mla);
                    if !resident { continue; }
                    let mut next = 0;
                    for page in 0..pages {
                        let (offset, bytes) = layout.page_range(layer, page, 64)?;
                        assert_eq!(offset, next);
                        next += bytes;
                    }
                    assert_eq!(next, layer_bytes);
                    assert_eq!(layout.page_range(layer, pages - 1, 1)?,
                        (layer_bytes - MLA_PAGE_ROWS * MLA_RECORD_BYTES, MLA_RECORD_BYTES));
                    for (page, rows) in [(pages, 1), (0, 0), (0, 65)] {
                        assert!(layout.page_range(layer, page, rows).is_err());
                    }
                }
                assert!(layout.page_range(cfg.layers, 0, 1).is_err());
            }
            let mut placement = owned.placement.clone();
            for invalid in [LayerMode::ContextSplit, LayerMode::Whole { gpu: 2, ffn: FfnMode::Split }] {
                placement.layers[1].mode = invalid;
                assert!(CacheLayout::new(&cfg, &placement, 0, cuteafd_core::MlaKvLayout::Bf16).is_err());
            }
            placement = owned.placement.clone();
            for pool in [0, 65, u64::MAX] {
                placement.pool_tokens = pool;
                assert!(CacheLayout::new(&cfg, &placement, 0, cuteafd_core::MlaKvLayout::Bf16).is_err());
            }
            assert!(CacheLayout::new(&cfg, &owned.placement, 2, cuteafd_core::MlaKvLayout::Bf16).is_err());
            Ok(())
                })
    }

    #[test]
    fn mla_allocation_rejects_duplicate_device_and_tampered_record_charges() -> Result<()> {
        let cfg = cfg();
        let mut admitted = admit(inputs(&cfg))?;
        assert!(admitted.check_mla(2, 0).is_err());
        assert!(admitted.check_mla(0, 1).is_err());
        admitted.mla_allocated[0] = true;
        assert!(admitted.check_mla(0, 0).is_err());
        admitted.mla_allocated[0] = false;
        for case in 0..5 {
            let mut admitted = admit(inputs(&cfg))?;
            let record = admitted.placement.items[0].iter_mut().find(|item| item.group == "records").unwrap();
            match case {
                0 => record.bytes -= 1,
                1 => record.category = Category::Workspace,
                2 => record.basis = Basis::Formula,
                3 => { let duplicate = record.clone(); admitted.placement.items[0].push(duplicate); }
                _ => admitted.placement.items[0].retain(|item| item.group != "records"),
            }
            assert!(admitted.check_mla(0, 0).is_err(), "case {case}");
        }
        Ok(())
    }

    #[test]
    fn spark_connections_cannot_replace_expired_admitted_owners() -> Result<()> {
        let cfg = cfg();
        let mut admitted = admit(inputs(&cfg))?;
        assert!(admitted.check_spark(admitted.spark_connected.len()).is_err());
        for lane in 0..admitted.spark_connected.len() {
            assert!(admitted.lane_readers[lane][1].upgrade().is_none());
            let missing = admitted.check_spark(lane).err().unwrap().to_string();
            assert!(missing.contains("requires admitted GPU1 intake stream"));
            admitted.spark_connected[lane] = true;
            let duplicate = admitted.check_spark(lane).err().unwrap().to_string();
            assert!(duplicate.contains("already connected"));
        }
        Ok(())
    }

    #[test]
    fn native_layer_uploads_are_single_owner_per_rank_even_after_owner_release() -> Result<()> {
        let cfg = cfg();
        let mut admitted = admit(inputs(&cfg))?;
        for layer in 0..cfg.layers {
            for rank in 0..2 { admitted.check_layer(rank, layer, rank as i32)?; }
        }
        for (rank, layer, device) in [(2, 0, 0), (0, cfg.layers, 0), (0, 0, 1)] {
            assert!(admitted.check_layer(rank, layer, device).is_err());
        }
        admitted.layer_uploaded[0][1] = true;
        assert!(admitted.layer_owners[0][1].upgrade().is_none());
        assert!(admitted.check_layer(1, 0, 1).is_err());
        let source = include_str!("admission.rs").split("#[cfg(test)]").next().unwrap();
        let bind = source.split("pub fn bind_local").nth(1).unwrap().split("pub fn allocate_io").next().unwrap();
        assert!(bind.contains("programs.check_inventory(&self.cfg)?"));
        assert!(bind.contains("Rc::ptr_eq(&expected, &allocated.stream)"));
        assert!(bind.contains("self.layer_owners.iter()"));
        assert!(bind.contains("self.global_owners[rank].upgrade()"));
        assert!(bind.contains("self.kda_owners[rank].upgrade()"));
        assert!(bind.contains("self.mla_owners[rank].upgrade()"));
        assert!(bind.contains("!self.local_bound[lane][rank]"));
        for rank in 0..2 {
            assert!(admitted.kda_owners[rank].upgrade().is_none());
            assert!(admitted.mla_owners[rank].upgrade().is_none());
            admitted.kda_allocated[rank] = true;
            admitted.mla_allocated[rank] = true;
            assert!(admitted.check_kda(rank, rank as i32).is_err());
            assert!(admitted.check_mla(rank, rank as i32).is_err());
        }
        Ok(())
    }

    #[test]
    fn global_weight_admission_rejects_duplicate_and_altered_inventory() -> Result<()> {
        let cfg = cfg();
        let mut admitted = admit(inputs(&cfg))?;
        assert_eq!(admitted.global_layout(0)?.bytes()?, cfg.vocab_size * cfg.hidden * 2);
        assert_eq!(admitted.global_layout(1)?.bytes()?, cfg.vocab_size * cfg.hidden * 2 + cfg.hidden * 6);
        admitted.check_global(0, 0)?;
        admitted.check_global(1, 1)?;
        assert!(admitted.check_global(2, 0).is_err());
        assert!(admitted.check_global(0, 1).is_err());
        admitted.global_uploaded[0] = true;
        assert!(admitted.check_global(0, 0).is_err());
        for case in 0..5 {
            let mut admitted = admit(inputs(&cfg))?;
            let charge = admitted.receipt.facts.allocations.iter_mut().find(|owner| owner.id == "kimi/coordinator/1").unwrap();
            match case {
                0 => charge.bytes -= 1,
                1 => charge.category = Category::Workspace,
                2 => charge.lifetime = planner::Lifetime::TARGET,
                3 => { let duplicate = charge.clone(); admitted.receipt.facts.allocations.push(duplicate); }
                _ => admitted.receipt.facts.allocations.retain(|owner| owner.id != "kimi/coordinator/1"),
            }
            assert!(admitted.check_global(1, 1).is_err(), "case {case}");
        }
        let mut i = inputs(&cfg);
        i.fixed.push(GlobalLayout::pair(&cfg)?[0].demand()?);
        assert!(admit(i).is_err());
        Ok(())
    }

    #[test]
    fn bounded_head_output_is_charged_once_before_allocation() -> Result<()> {
        let cfg = cfg();
        let admitted = admit(inputs(&cfg))?;
        for rank in 0..2 {
            for lane in 0..2 {
                let demand = admitted.io_layouts[rank].demand(lane)?;
                let charged = admitted.placement.items[rank].iter()
                    .filter(|item| item.group == demand.group).collect::<Vec<_>>();
                assert_eq!(charged.len(), 1);
                assert_eq!(charged[0].bytes, demand.bytes);
                admitted.check_io(rank, lane, rank as i32)?;
            }
        }
        Ok(())
    }

    #[test]
    fn token_io_admission_rejects_duplicate_device_and_charge_mismatch() -> Result<()> {
        let cfg = cfg();
        let mut admitted = admit(inputs(&cfg))?;
        for rank in 0..2 {
            for lane in 0..2 { admitted.check_io(rank, lane, rank as i32)?; }
        }
        for (rank, lane, device) in [(2, 0, 0), (0, 2, 0), (0, 0, 1)] {
            assert!(admitted.check_io(rank, lane, device).is_err());
        }
        admitted.io_allocated[0][1] = true;
        assert!(admitted.check_io(1, 0, 1).is_err());
        admitted.io_allocated[0][1] = false;
        let group = admitted.io_layouts[1].demand(0)?.group;
        admitted.placement.items[1].iter_mut().find(|item| item.group == group).unwrap().bytes -= 1;
        assert!(admitted.check_io(1, 0, 1).is_err());
        let mut i = inputs(&cfg);
        i.fixed.push(IoLayout::new(&cfg, 1, i.rows)?.demand(0)?);
        assert!(admit(i).is_err());
        Ok(())
    }

    #[test]
    fn draft_bridge_ledger_tracks_each_input_on_the_remapped_target() -> Result<()> {
        use cuteafd_ffi::{memory_ledger, native_library_lifetime_fixture::Fixture};
        use crate::shared::memory_report::reconcile::ledger_owner_rows;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.extent_only(&library)?;
        let device = Device { library: &library, id: 1 };
        let layout = draft_layout(2, 2, 1048576);
        let demands = super::super::draft::bridge_demands(&layout, 4096)?;
        let inputs = demands.iter().filter(|d| d.category == Category::Drafter).collect::<Vec<_>>();
        assert_eq!(inputs.len(), 3);
        let buffers = inputs.iter().map(|d| super::super::draft::allocate_bridge_input(device, &demands, &d.group))
            .collect::<Result<Vec<_>>>()?;
        let records = memory_ledger::allocations();
        let target = ledger_owner_rows(&records, device.id);
        let remote = ledger_owner_rows(&records, 0);
        for demand in &inputs {
            let actual = target.iter().find(|row| row["owner"] == demand.group).context("missing draft input owner")?;
            assert_eq!(actual["bytes"], demand.bytes);
            assert_eq!(actual["allocations"], 1);
            assert!(!remote.iter().any(|row| row["owner"] == demand.group));
        }
        drop(buffers);
        let remaining = ledger_owner_rows(&memory_ledger::allocations(), device.id);
        assert!(inputs.iter().all(|d| !remaining.iter().any(|row| row["owner"] == d.group)));
        Ok(())
    }

    #[test]
    fn lane_ledger_matches_admission_on_the_physical_device_until_release() -> Result<()> {
        use cuteafd_ffi::{memory_ledger, native_library_lifetime_fixture::Fixture};
        use crate::shared::memory_report::reconcile::ledger_owner_rows;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.extent_only(&library)?;
        let cfg = cfg();
        let mut input = inputs(&cfg);
        input.devices = [1, 0];
        let mut admitted = admit(input)?;
        let device = Device { library: &library, id: 1 };
        let first = admitted.allocate_lane(device, 0, 0)?;
        let second = admitted.allocate_lane_on(device, 0, 1, Rc::new(Stream::new(device)?))?;
        let owner_bytes = |lane: usize| -> Result<Option<u64>> {
            let demand = admitted.lane_layouts[lane][0].demand(0, lane)?;
            let rows = ledger_owner_rows(&memory_ledger::allocations(), device.id);
            Ok(rows.iter().find(|row| row["owner"] == demand.group).and_then(|row| row["bytes"].as_u64()))
        };
        let bytes = |lane: usize| admitted.lane_layouts[lane][0].demand(0, lane).unwrap().bytes;
        assert_eq!(owner_bytes(0)?, Some(bytes(0)));
        assert_eq!(owner_bytes(1)?, Some(bytes(1)));
        drop(first);
        assert_eq!(owner_bytes(0)?, None);
        assert_eq!(owner_bytes(1)?, Some(bytes(1)));
        drop(second);
        assert_eq!(owner_bytes(1)?, None);
        Ok(())
    }

    #[test]
    fn lane_allocations_require_immutable_accepted_rank_extents() -> Result<()> {
        let cfg = cfg();
        let mut admitted = admit(inputs(&cfg))?;
        let expected = admitted.lane_layouts[0][0].bytes()?;
        assert_eq!(admitted.check_lane(0, 0, 0)?.0.bytes()?, expected);
        for (rank, lane, device) in [(2, 0, 0), (0, 2, 0), (0, 0, 1), (1, 0, -1)] {
            assert!(admitted.check_lane(rank, lane, device).is_err());
        }
        admitted.lane_allocated[0][0] = true;
        assert!(admitted.check_lane(0, 0, 0).is_err());
        admitted.lane_allocated[0][0] = false;
        let group = admitted.lane_layouts[0][0].demand(0, 0)?.group;
        admitted.placement.items[0].iter_mut().find(|item| item.group == group).unwrap().bytes -= 1;
        assert!(admitted.check_lane(0, 0, 0).is_err());
        let mut i = inputs(&cfg);
        i.fixed.push(i.lane_layouts[0][0].demand(0, 0)?);
        assert!(admit(i).is_err());
        let mut i = inputs(&cfg);
        i.lane_layouts.pop();
        assert!(admit(i).is_err());
        Ok(())
    }

    #[test]
    fn spark_intake_planes_are_charged_once_per_lane_before_allocation() -> Result<()> {
        let cfg = cfg();
        let i = inputs(&cfg);
        let ranks = i.spark_ranks;
        let lanes = i.lanes;
        let admitted = admit(i)?;
        let waves = admitted.waves;
        let unit = admitted.unit_rows;
        for lane in 0..lanes {
            let demand = super::super::spark::admitted_demand(waves, unit, lane, ranks, cuteafd_core::SparkReplyFormat::Bf16)?;
            let items = admitted.placement.items[1].iter().filter(|item| item.group == demand.group).collect::<Vec<_>>();
            assert_eq!(items.len(), 1);
            assert_eq!(items[0].bytes, ranks as u64
                * cuteafd_core::serving_capacity::spark_intake_allocation_bytes(
                    (waves * unit * 3584 * 2) as u64)?);
            assert_eq!(items[0].basis, Basis::Exact);
            assert_eq!(items[0].category, Category::Workspace);
            assert!(!admitted.placement.items[0].iter().any(|item| item.group == demand.group));
        }
        let mut duplicate = inputs(&cfg);
        duplicate.fixed.push(super::super::spark::admitted_demand(waves, unit, 0, ranks, cuteafd_core::SparkReplyFormat::Bf16)?);
        assert!(admit(duplicate).is_err());
        Ok(())
    }

    #[test]
    fn kda_pool_allocation_requires_exact_accepted_lane_isolated_charges() -> Result<()> {
        let cfg = cfg();
        let mut admitted = admit(inputs(&cfg))?;
        admitted.check_kda(0, 0)?;
        admitted.check_kda(1, 1)?;
        assert!(admitted.check_kda(2, 0).is_err());
        assert!(admitted.check_kda(0, 1).is_err());
        admitted.kda_allocated[0] = true;
        assert!(admitted.check_kda(0, 0).is_err());
        admitted.kda_allocated[0] = false;
        let replay = admitted.placement.items[0].iter_mut().find(|item| item.group == "Kimi KDA replay").unwrap();
        assert_eq!(replay.bytes, 3 * 2 * cuteafd_ffi::KimiKda::replay_bytes() as u64);
        replay.bytes /= 2;
        assert!(admitted.check_kda(0, 0).is_err());
        let mut i = inputs(&cfg);
        i.fixed.push(KdaLayout::new(&cfg, i.state_slots, i.prefix_marks, i.lanes)?.demands(0)?[0].clone());
        assert!(admit(i).is_err());
        Ok(())
    }

    #[test]
    fn only_named_startup_graph_reserve_may_be_estimated() -> Result<()> {
        let cfg = cfg();
        let inventory = super::super::graphs::owned_inventory(&cfg, 1, 64, 4, 0)?;
        let reserve = super::super::graphs::demand(&inventory.inventory, 0);
        let mut i = inputs(&cfg);
        i.startup.push(reserve.clone());
        let admitted = admit(i)?;
        assert!(admitted.placement.items[0].iter().any(|item|
            item.group == super::super::graphs::RESERVE && item.basis == Basis::Exact));
        for case in 0..7 {
            let mut i = inputs(&cfg);
            let mut changed = reserve.clone();
            match case {
                0 => changed.group = "unqualified startup allocation".into(),
                1 => changed.category = Category::Workspace,
                2 => changed.category = Category::Weights,
                3 => changed.gpu = 2,
                4 => changed.lifetime = cuteafd_core::memory_layout::ItemLifetime::PostReadyReserve,
                5 => { i.fixed.push(changed); assert!(admit(i).is_err()); continue; }
                _ => {
                    i.pool_bounded.push(BoundedDemand { gpu: 0, category: Category::Runtime,
                        group: super::super::graphs::RESERVE.into(), bytes_per_unit: 1,
                        offset_units: 0, cap_units: 1, basis: Basis::Estimated });
                    assert!(admit(i).is_err()); continue;
                }
            }
            i.startup.push(changed);
            assert!(admit(i).is_err(), "case {case}");
        }
        Ok(())
    }

    #[test]
    fn skipped_routed_golden_has_no_expert_or_transport_demands() -> Result<()> {
        let cfg = cfg();
        let mut i = inputs(&cfg);
        i.skip_routed_experts = true;
        i.spark_ranks = 0;
        i.spark_budget = None;
        let demand = request(i)?;
        assert!(demand.layers.iter().all(|layer| layer.experts.is_none()));
        assert!(!demand.fixed.iter().any(|d| d.group.contains("Spark")));
        fn check<const RANKS: usize>(cfg: &KimiK3Config) -> Result<()> {
            let mut i = inputs_for_ranks::<RANKS>(cfg);
            i.skip_routed_experts = true;
            i.spark_ranks = 0;
            i.spark_budget = None;
            let admitted = admit(i)?;
            assert!(admitted.skip_routed_experts);
            assert_eq!(admitted.spark_ranks, 0);
            assert!(admitted.spark_links.is_empty());
            assert!(admitted.rtx.is_none() && admitted.expert_usage.is_none() && admitted.draft.is_none());
            assert!(admitted.placement.layers.iter().all(|layer| layer.experts == ExpertHome::Dense));
            assert!(admitted.working_set().spark_layers.is_empty());
            assert!(admitted.placement.items.iter().flatten().all(|item|
                !item.group.contains("Spark") && !item.group.contains("push host")));
            Ok(())
        }
        check::<1>(&cfg)?;
        check::<2>(&cfg)?;
        for case in 0..3 {
            let mut i = inputs(&cfg);
            i.skip_routed_experts = true;
            i.spark_budget = None;
            i.spark_ranks = 0;
            match case { 0 => i.spark_ranks = 1, 1 => i.expert_usage = true,
                _ => i.skip_routed_experts = false }
            assert!(request(i).is_err(), "case {case}");
        }
        Ok(())
    }

    #[test]
    fn refuses_unsupported_or_unmeasured_runtime_inventory() {
        let cfg = cfg();
        for case in 0..10 {
            let mut i = inputs(&cfg);
            match case {
                0 => i.spark_ranks = 9,
                1 => i.peer_access = false,
                2 => i.attention = Some(AttentionPlacement::Context),
                3 => i.requested_pool = Some(262_143),
                4 => i.state_slots = cuteafd_core::concurrency::MAX_CONCURRENCY as usize + 1,
                5 => i.gpus[0].baseline = Baseline::Planned { context_bytes: 0, loaded_bytes: 0 },
                6 => i.fixed[0].basis = Basis::Estimated,
                7 => i.fixed[0].gpu = 2,
                8 => i.devices = [1, 1],
                _ => i.devices[0] = -1,
            }
            assert!(admit(i).is_err(), "case {case}");
        }
        let mut no_marks = inputs(&cfg);
        no_marks.prefix_marks = 0;
        assert_eq!(admit(no_marks).unwrap().mark_selection.slots, 0);
        let mut i = inputs(&cfg);
        i.requested_pool = Some(2 << 20);
        i.gpus[1].baseline = Baseline::Measured { free_bytes: 2 << 30 };
        assert!(admit(i).is_err());
    }

    #[test]
    fn packed_mla_admission_matches_rank_backings_across_pool_sizes_and_placements() -> Result<()> {
        use cuteafd_core::MlaKvLayout::{Bf16, Fp8};
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;

        fn check<const RANKS: usize>(cfg: &KimiK3Config, format: cuteafd_core::MlaKvLayout,
            mode: Option<AttentionPlacement>, pool: usize, library: &cuteafd_ffi::NativeLibrary) -> Result<()> {
            let mut input = inputs_for_ranks::<RANKS>(cfg);
            input.attention = mode;
            input.cache_format = format;
            input.requested_pool = Some(pool as u64);
            input.serving_context = cuteafd_loader_placement::placement::planner::Context::pinned(262_144);
            let context = cuteafd_loader_kimi_k3::families::kimi_k3::resolve_attention(mode, RANKS) == AttentionPlacement::Context;
            if context {
                input.lanes = 1;
                input.lane_layouts.truncate(1);
                input.context = Some(context_layout(format)?);
                let graph = super::super::graphs::owned_inventory(cfg, 1, 2048, input.state_slots, 0)?;
                input.startup = (0..RANKS).map(|rank| super::super::graphs::demand(&graph.inventory, rank)).collect();
            }
            let admitted = admit(input).with_context(|| format!("{RANKS} ranks, {mode:?}, {format:?}, pool {pool}"))?;
            assert_eq!(admitted.placement.pool_tokens, pool as u64);
            for rank in 0..RANKS {
                let device = Device { id: rank as i32, library };
                let layout = admitted.check_mla(rank, device.id)?;
                let bank = layout.allocate(device, vec![Rc::new(Stream::new(device)?)])?;
                let layers = cfg.attention.iter().zip(&admitted.placement.layers).enumerate().filter_map(
                    |(i, (kind, assigned))| (*kind == KimiAttention::Mla && !matches!(assigned.mode,
                        LayerMode::Whole { gpu, .. } if usize::from(gpu) != rank)).then_some(i)
                ).collect::<Vec<_>>();
                let token_count = if context { pool / 2 } else { pool };
                let record_stride = token_count * if format == Bf16 { 1152 } else { 656 };
                let index_stride = token_count * 132;
                let raw = [record_stride * layers.len(), index_stride * layers.len()];
                let owners = bank.owners();
                let kinds = if cfg.dsa.is_some() { 2 } else { 1 };
                assert_eq!(owners.iter().map(|owner| owner.buffer.bytes).collect::<Vec<_>>(),
                    if layers.is_empty() { &[] } else { &raw[..kinds] });
                for (index, &layer) in layers.iter().enumerate() {
                    assert_eq!(bank.layer(layer)?.ptr as usize - owners[0].buffer.ptr as usize, index * record_stride);
                    if cfg.dsa.is_some() {
                        assert_eq!(bank.index(layer)?.ptr as usize - owners[1].buffer.ptr as usize, index * index_stride);
                    }
                }
                // At 256K, each full index layer is 16.5 slabs and each parity
                // half is 8.25. Round the packed allocation once for this GPU.
                let index_charge = match (cfg.dsa.is_some(), pool, context) {
                    (false, ..) => 0,
                    (true, 262_144, true) => [0, 9, 17, 25][layers.len()] * (2 << 20),
                    (true, 262_144, false) => [0, 17, 33, 50][layers.len()] * (2 << 20),
                    _ => raw[1],
                };
                assert_eq!(layout.mla_reserved_bytes(), raw[0] as u64);
                assert_eq!(layout.index_reserved_bytes(), index_charge as u64);
            }
            Ok(())
        }

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.extent_only(&library)?;
        let mut cfg = cfg();
        cfg.attention[2] = KimiAttention::Mla; // three layers exercise uneven TP2 profiles
        for dsa in [None, Some(cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiDsaConfig {
            heads: 32, head_dim: 128, topk: 2048 })] {
            cfg.dsa = dsa;
            for format in [Bf16, Fp8] {
                for pool in [262_144, 1_048_576, 2_097_152] {
                    check::<1>(&cfg, format, None, pool, &library)?;
                    for mode in [None, Some(AttentionPlacement::Layers), Some(AttentionPlacement::Heads),
                        Some(AttentionPlacement::Context)] {
                        check::<2>(&cfg, format, mode, pool, &library)?;
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn k31_mla_and_index_cache_owners_reconcile_without_cross_cancellation() -> Result<()> {
        use cuteafd_loader_kimi_k3::{families::kimi_k3::allocation::CONTEXT_MEASURED, families::kimi_k3::allocation::DsaScratch, families::kimi_k3::allocation::NativeScratch, serving_capacity::kimi_prewarm::KimiCoreFormat};
        use cuteafd_loader_placement::{placement::inventory::loaded_code_allowance, placement::inventory::PRO_TOTAL_BYTES, placement::ArchContext, placement::ProgramSet};

        let mut raw = cuteafd_loader_placement::plan::testing::kimi_k3_config();
        raw["model_type"] = serde_json::json!("kimi_k31");
        raw["architectures"] = serde_json::json!(["KimiK31ForConditionalGeneration"]);
        raw["text_config"]["dsa_config"] = serde_json::json!({
            "dsa_layers": raw["text_config"]["linear_attn_config"]["full_attn_layers"],
            "index_num_heads": 32, "index_head_dim": 128, "index_topk": 2048,
            "index_rope_dim": 0, "index_k_norm_type": "layernorm",
            "index_topk_freq": 1, "index_skip_topk_offset": 1,
        });
        let full = KimiK3Config::from_hf(&raw)?;
        assert_eq!(full.mla_layers(), 24);

        // No literal scratch fallback: missing installed PROGRAMS.json fails the test,
        // matching scripts/dev/cpu-gate's live-planner rule.
        let manifest_path = cuteafd_core::paths::placement_inputs_manifest()
            .context("CuteAFD builds root unavailable")?;
        ensure!(manifest_path.is_file(), "required installed PROGRAMS.json missing: {}", manifest_path.display());
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest_path)?)?;
        let scratch = NativeScratch::from_manifest_for_config(&manifest, &full, 1)?;
        let dsa_scratch = DsaScratch::from_manifest(&manifest)?;
        let mut lane = LaneLayout::for_ranks(&full, 4096, 4096, 1_048_576, scratch, 1)?;
        *lane = (*lane).clone().with_sparse_mla_rows(96, cuteafd_loader_kimi_k3::families::kimi_k3::allocation::sparse_mla_chunk(&manifest)?)?.with_dsa(&full, dsa_scratch)?
            .with_live_projection_rows(96, 1)?;

        let arch = ArchContext::for_device("sm_120", PRO_TOTAL_BYTES);
        let selected = {
            use cuteafd_loader_kimi_k3::{families::kimi_k3::records::DraftKv, families::kimi_k3::records::KvFormats, families::kimi_k3::records::ProgramChargeScope};
            KvFormats::new(cuteafd_core::MlaKvLayout::Fp8, DraftKv::Absent)?.charged_programs_from_manifest(
                &manifest,
                ProgramChargeScope { is_k31: true, has_split_core: false, gpus: 1, decode_rows: 64 },
                &[],
            )?
        };
        let code_allowance = loaded_code_allowance("kimik3", "exl3", false, 0, arch, Some(&selected));

        let try_prefix = |last_layer: usize, free_bytes: u64, graphs: bool, verify_rows: usize| -> Result<Admission> {
            let truncated = prefix(&full, last_layer + 1)?;
            let untracked = PRO_TOTAL_BYTES.saturating_sub(free_bytes);
            let pending = code_allowance.pending(untracked, arch.context_bytes);
            let reserve_demands = if graphs {
                cuteafd_loader_kimi_k3::families::kimi_k3::allocation::graph_reserve_demands(KimiCoreFormat::Bf16, 1, true)?
            } else {
                vec![]
            };
            admit(Inputs::<1> { device_sampling: true, vision: None,
                skip_routed_experts: true,
                expert_usage: false,
                cfg: &truncated,
                core: Default::default(),
                resident_weight_limit: ResidentWeights::DEFAULT_LIMIT,
                cache_format: cuteafd_core::MlaKvLayout::Fp8,
                gpus: [GpuBudget {
                    capacity_bytes: PRO_TOTAL_BYTES,
                    reserve_bytes: cuteafd_loader_placement::placement::reserve::gpu("kimi_k3"),
                    baseline: Baseline::Measured { free_bytes },
                }],
                devices: [0],
                peer_access: false,
                spark_ranks: 0,
                attention: None,
                context: None,
                serving_context: cuteafd_loader_placement::placement::planner::Context::pinned(1_048_576),
                requested_pool: Some(1_048_576),
                state_slots: 1,
                prefix_marks: 1,
                rows: 4096,
                lanes: 1,
                waves: 1,
                unit_rows: Some(4096),
                lane_layouts: vec![[lane.clone()]],
                fixed: vec![cuteafd_loader_kimi_k3::families::kimi_k3::allocation::code_demand(0, pending, 1)?],
                startup: reserve_demands,
                pool_bounded: vec![],
                rtx: None,
                pmul_host: Vec::new(), spark_budget: None,
                draft: None,
                verify_rows,
                prefix: None,
            })
        };

        let dsa_layers: Vec<usize> = full.attention.iter().enumerate()
            .filter_map(|(layer, kind)| (*kind == KimiAttention::Mla).then_some(layer))
            .collect();
        // 1. Host-independent bound from ARCH_CONTEXTS[1] (PRO_TOTAL_BYTES, cold context + manifest code allowance).
        let cold_free = PRO_TOTAL_BYTES - arch.context_bytes;
        assert_eq!(code_allowance.pending(arch.context_bytes, arch.context_bytes), code_allowance.bytes);
        for (graphs, verify_rows) in [(false, 0), (true, 0), (true, 5)] {
            let best = dsa_layers.iter().copied()
                .filter(|&layer| try_prefix(layer, cold_free, graphs, verify_rows).is_ok())
                .max()
                .context("at least one DSA prefix must admit on 1x RTX PRO 6000")?;
            assert!(best >= 59, "bounded scratch must retain the qualified prefix");
            if let Some(next) = dsa_layers.iter().copied().find(|&layer| layer > best) {
                assert!(try_prefix(next, cold_free, graphs, verify_rows).is_err());
            }
        }

        // 2. Recorded PreWeight CUDA driver samples on rtx0 (516ae8fa8 hardware runs 1 & 2):
        //    - decode_eager / decode / verify (and run 1): free_bytes = 101,294,800,896 (untracked = 678,690,816 = 10,356 * 64 KiB)
        //    - prefill (run 2): free_bytes = 101,294,735,360 (untracked = 678,756,352 = 10,357 * 64 KiB, +1 * 65,536 B CUDA driver slab)
        //    Both samples follow NativePrograms PreWeight module loading (85,983,232 B > 56,623,104 B allowance),
        //    so pending_code evaluates to 0 without any hardcoded zero override.
        const FREE_DECODE_EAGER: u64 = 101_294_800_896;
        const FREE_PREFILL: u64 = 101_294_735_360;
        assert_eq!(code_allowance.pending(PRO_TOTAL_BYTES - FREE_DECODE_EAGER, arch.context_bytes), 0);
        assert_eq!(code_allowance.pending(PRO_TOTAL_BYTES - FREE_PREFILL, arch.context_bytes), 0);

        for (free, graphs, verify_rows) in [
            (FREE_PREFILL, false, 0),
            (FREE_DECODE_EAGER, false, 0),
            (FREE_DECODE_EAGER, true, 0),
            (FREE_DECODE_EAGER, true, 5),
        ] {
            let best = dsa_layers.iter().copied()
                .filter(|&layer| try_prefix(layer, free, graphs, verify_rows).is_ok())
                .max()
                .context("at least one DSA prefix must admit on recorded rtx0 sample")?;
            assert!(best >= 59, "bounded scratch must retain the recorded prefix");
            if let Some(next) = dsa_layers.iter().copied().find(|&layer| layer > best) {
                assert!(try_prefix(next, free, graphs, verify_rows).is_err());
            }
        }

        let admitted_prefill = try_prefix(59, FREE_PREFILL, false, 0)?;
        let admitted_decode_eager = try_prefix(59, FREE_DECODE_EAGER, false, 0)?;
        let admitted_decode = try_prefix(59, FREE_DECODE_EAGER, true, 0)?;
        let mut admitted_verify = try_prefix(59, FREE_DECODE_EAGER, true, 5)?;

        let context_group = cuteafd_loader_placement::placement::sampled_baseline::source(CONTEXT_MEASURED);
        let total_bytes = |adm: &Admission| -> u64 { adm.placement.items[0].iter().map(|item| item.bytes).sum() };
        let context_item = |adm: &Admission| -> Result<u64> {
            Ok(adm.placement.items[0].iter()
                .find(|item| item.category == Category::Runtime && item.group == context_group)
                .context("missing sampled_baseline(CONTEXT_MEASURED) runtime owner")?.bytes)
        };
        let owned_non_context = |adm: &Admission| -> Vec<(Category, String, u64)> {
            adm.placement.items[0].iter()
                .filter(|item| !(item.category == Category::Runtime && item.group == context_group))
                .map(|item| (item.category, item.group.clone(), item.bytes))
                .collect()
        };

        // At Ready, the 64-row selector has a device output and an equally
        // sized portable landing alongside the 64 MiB H2D staging buffer.
        // Charge the mappings separately before rounding their combined slab.
        let selector_output = 64_u64 * 12;
        let landing = selector_output.div_ceil(512);
        let staging = (64_u64 << 20).div_ceil(512);
        let tables = (landing + staging).next_multiple_of(2 << 20);
        for (adm, non_table_bytes) in [
            (&admitted_decode_eager, 93_338_387_244),
            (&admitted_prefill, 93_338_452_780),
            (&admitted_decode, 94_371_063_852),
            (&admitted_verify, 94_371_063_852),
        ] {
            let charges = adm.placement.items[0].iter()
                .filter(|item| item.category == Category::Runtime
                    && item.group == cuteafd_core::memory_layout::DRIVER_PAGE_TABLES_GROUP)
                .map(|item| item.bytes).collect::<Vec<_>>();
            assert_eq!(charges, [landing, staging, tables - landing - staging]);
            assert_eq!(total_bytes(adm), non_table_bytes + selector_output + tables);
        }

        // The 65,536 B (64 KiB) difference between prefill and decode_eager
        // is owned 100% by CONTEXT_MEASURED ("CUDA context and loaded modules"),
        // reflecting one 64 KiB CUDA driver page-table/context slab in PreWeight cuMemGetInfo_v2;
        // every weight, KV, workspace and 2 MiB CUmem granularity item is byte-identical.
        assert_eq!(context_item(&admitted_prefill)?, 678_756_352);
        assert_eq!(context_item(&admitted_decode_eager)?, 678_690_816);
        assert_eq!(context_item(&admitted_prefill)? - context_item(&admitted_decode_eager)?, 65_536);
        assert_eq!(total_bytes(&admitted_prefill) - total_bytes(&admitted_decode_eager), 65_536);
        assert_eq!(owned_non_context(&admitted_prefill), owned_non_context(&admitted_decode_eager));

        let weights_bytes: u64 = admitted_verify.placement.items[0].iter()
            .filter(|item| item.category == Category::Weights)
            .map(|item| item.bytes)
            .sum();
        let mla_bytes = admitted_verify.mla_layouts[0].mla_reserved_bytes();
        let index_bytes = admitted_verify.mla_layouts[0].index_reserved_bytes();
        assert_eq!(weights_bytes, 75_709_284_352);
        assert_eq!(mla_bytes, 10_317_987_840);
        assert_eq!(index_bytes, 2_076_180_480);
        assert_eq!(admitted_verify.mla_layouts[0].reserved_bytes(), mla_bytes + index_bytes);
        admitted_verify.check_mla(0, 0)?;

        // Equal-and-opposite perturbation across "records" and "index records"
        // preserves total KV bytes yet must fail per-owner reconciliation.
        let delta = 2 << 20;
        let records_idx = admitted_verify.placement.items[0].iter()
            .position(|item| item.category == Category::Kv && item.group == "records")
            .context("missing MLA records item")?;
        let index_idx = admitted_verify.placement.items[0].iter()
            .position(|item| item.category == Category::Kv && item.group == "index records")
            .context("missing DSA index records item")?;
        admitted_verify.placement.items[0][records_idx].bytes += delta;
        admitted_verify.placement.items[0][index_idx].bytes -= delta;
        assert_eq!(
            admitted_verify.placement.items[0][records_idx].bytes + admitted_verify.placement.items[0][index_idx].bytes,
            mla_bytes + index_bytes,
        );
        assert!(admitted_verify.check_mla(0, 0).is_err(),
            "cross-owner cancellation between MLA records and DSA index records must fail");
        Ok(())
    }

    /// Regression test for #1493 (measured in #39252): offline `cuteafd plan` and live
    /// serving admission (`admit`) must share one host-cache sizing calculation using the
    /// configured context (`--max-context-tokens`), never `compiled_context()` (~1M), across
    /// 1-RTX and 2-RTX topologies, auto/explicit/zero/undersized quotas, and small-RAM hosts.
    #[test]
    fn plan_and_server_host_cache_sizing_match_for_configured_context() -> Result<()> {
        use clap::Parser;
        use cuteafd_core::MlaKvLayout;
        use cuteafd_loader::plan::testing;
        use cuteafd_loader_kimi_k3::families::kimi_k3::allocation;
        use cuteafd_loader_plan::{plan::layout::LayoutOptions, plan::ExpertPlacement, plan::PlanOptions};

        #[derive(Parser)]
        struct ServeCli {
            #[command(flatten)]
            serve: super::super::serve::ServeArgs,
        }

        let snapshot = tempfile::tempdir()?;
        testing::write_kimi_snapshot(snapshot.path(), true);
        let plan_input = testing::BudgetedPlanInput::open(snapshot.path())?;
        let package_root = tempfile::tempdir()?;
        let manifest_path = testing::write_kimi_installed_inventory(package_root.path(), false);
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest_path)?)?;
        let cfg = KimiK3Config::from_hf(&testing::kimi_k3_config())?;
        let catalog = plan_input.expert_catalog()?;
        let codebook = catalog.exl3().context("Kimi fixture EXL3")?.codebook();
        let raptor_ram = testing::SimulatedHost::raptor().host_ram;
        // Ample GPU/Spark budgets isolate host-cache sizing parity across all shapes.
        let capacity = 192u64 << 30;
        let spark_bytes = 110u64 << 30;
        let (unit, waves) = (1024usize, 3usize);
        let rows = unit * waves;
        let arch = ArchContext::for_device("sm_120", capacity);
        let programs = ProgramSet::from_manifest(&manifest, &["kimik3"]);
        let working = SparkWorkingSet {
            rtx_layers: vec![],
            spark_layers: (1..cfg.layers).collect(),
            spark_ranks: 6,
            prefill_lanes: 1,
        };
        let spark = SparkBudgetInventory::exl3(
            &catalog,
            &working,
            &[cuteafd_core::SparkEndpoint {
                ring_depth: None,
                capacity: unit as u32,
                ingress: cuteafd_core::SparkIngress::Fp8K32,
                partial_reply_bytes: None,
            }],
            cuteafd_loader_plan::plan::layout::configured_spark_rings()?,
            spark_bytes,
            cuteafd_loader_kimi_k3::families::kimi_k3::spark::reserve_bytes(6, waves as u64, unit as u64)?,
        )?;
        let rtx_tp1 = {
            let mut r = plan_rtx_for_ranks(
                &cfg, &catalog, allocation::expert_package_for_ranks_codebook(&manifest_path, 1, codebook)?,
                unit, cfg.layers - 1, 1,
            )?;
            r.layers = Onboard::Auto;
            r
        };
        let rtx_tp2 = {
            let mut r = plan_rtx_for_ranks(
                &cfg, &catalog, allocation::expert_package_for_ranks_codebook(&manifest_path, 2, codebook)?,
                unit, cfg.layers - 1, 2,
            )?;
            r.layers = Onboard::Auto;
            r
        };

        let receipt_host_prefix = |facts: &cuteafd_loader_placement::placement::planner::Facts| -> u64 {
            facts.deferred.iter()
                .filter(|owner| owner.id == "kimi.host.prefix")
                .map(|owner| owner.bytes)
                .sum()
        };

        // 1. Exact #39252 / #1493 matrix on 1 RTX + 6 Sparks (C=4 & C=16 at 49,152 tokens),
        //    plus auto context (~1M), 0, explicit 4 GiB, zero entries, undersized explicit refusal,
        //    and small-host automatic fallback.
        let tp1_cases: &[(&str, Option<u64>, u64, &str, u64, MlaKvLayout, (u64, u64))] = &[
            ("1rtx-49k-c4-auto-fp8", Some(49_152), 4, "auto", 20, MlaKvLayout::Fp8, raptor_ram),
            ("1rtx-49k-c16-auto-fp8", Some(49_152), 16, "auto", 20, MlaKvLayout::Fp8, raptor_ram),
            ("1rtx-49k-c4-auto-bf16", Some(49_152), 4, "auto", 20, MlaKvLayout::Bf16, raptor_ram),
            ("1rtx-auto-ctx-c4-auto-fp8", None, 4, "auto", 20, MlaKvLayout::Fp8, raptor_ram),
            ("1rtx-auto-ctx-c16-auto-fp8", None, 16, "auto", 20, MlaKvLayout::Fp8, raptor_ram),
            ("1rtx-49k-off", Some(49_152), 16, "0", 20, MlaKvLayout::Fp8, raptor_ram),
            ("1rtx-49k-explicit-4g", Some(49_152), 16, "4GiB", 20, MlaKvLayout::Fp8, raptor_ram),
            ("1rtx-49k-zero-entries", Some(49_152), 16, "auto", 0, MlaKvLayout::Fp8, raptor_ram),
            ("1rtx-49k-small-host-auto", Some(49_152), 16, "auto", 20, MlaKvLayout::Fp8, (1 << 30, 1 << 30)),
            ("1rtx-49k-undersized", Some(49_152), 16, "1", 20, MlaKvLayout::Fp8, raptor_ram),
        ];

        let mut tp1_49k_c4_auto_bytes = 0u64;
        let mut tp1_49k_c16_auto_bytes = 0u64;
        let mut tp1_1m_auto_bytes = 0u64;
        for &(label, configured_ctx, concurrency, host_flag, entries, format, host_ram) in tp1_cases {
            let mut argv = vec![
                "serve", "--snapshot", "/fixture", "--native-lib", "/native",
                "--peers", "127.0.0.1:19000,127.0.0.1:19001,127.0.0.1:19002,127.0.0.1:19003,127.0.0.1:19004,127.0.0.1:19005",
                "--max-sequences",
            ];
            let conc_str = concurrency.to_string();
            let entries_str = entries.to_string();
            let ctx_str = configured_ctx.map(|n| n.to_string());
            argv.extend_from_slice(&[&conc_str, "--host-cache-bytes", host_flag, "--prefix-cache-entries", &entries_str]);
            if let Some(ctx) = ctx_str.as_deref() {
                argv.extend_from_slice(&["--max-context-tokens", ctx]);
            }
            let mut serve = ServeCli::try_parse_from(argv)?.serve;
            serve.prefix.resolve_entries(concurrency as usize);
            let explicit_opt = match serve.prefix.host_cache_bytes {
                crate::shared::prefix::HostBudget::Auto => None,
                crate::shared::prefix::HostBudget::Bytes(b) => Some(b),
            };
            // Mirror serve.rs:212-213 verbatim so compiled_context() stays 1M even when pinned to 49,152!
            let lane_ctx = serve.max_context.filter(|&n| n > 0).unwrap_or(cfg.max_position);
            let serving_context = cuteafd_loader_placement::placement::planner::Context::resolve(
                cfg.max_position as u64,
                serve.max_context.map(|n| n as u64),
            );
            assert_eq!(serving_context.maximum, cfg.max_position as u64, "{label}");
            assert_eq!(serving_context.configured(), lane_ctx as u64, "{label}");

            let options = PlanOptions {
                vision: cuteafd_loader_plan::plan::MediaMode::Off,
                placement: ExpertPlacement::Sparks { ranks: 6 },
                coordinator_budget_bytes: capacity,
                layout: Some(LayoutOptions {
                    host_memory: Some(host_ram),
                    rtx_bytes: vec![capacity],
                    head_split: false,
                    concurrency,
                    state_slots: Some(concurrency),
                    prefix_slots: Some(2),
                    mimo_prefix_entries: entries,
                    host_cache_bytes: explicit_opt,
                    context_tokens: configured_ctx.unwrap_or(0),
                    mla_kv: format,
                    prefill_rows: unit as u64,
                    prefill_lanes: waves as u64,
                    workspace_manifest: Some(manifest_path.clone()),
                    onboard: Some(OnboardSetting::Auto),
                    spark_allocation_budget_bytes: Some(spark_bytes),
                    ..Default::default()
                }),
                ..Default::default()
            };
            let report = plan_input.plan(&options)?;

            let code = cuteafd_loader_placement::placement::inventory::loaded_code_allowance(
                "kimik3", "exl3", false, 0, arch, Some(&programs));
            let resident = code.bytes;
            let mut i = inputs_for_ranks::<1>(&cfg);
            i.resident_weight_limit = ResidentWeights(options.coordinator_budget_bytes);
            i.serving_context = serving_context;
            i.cache_format = format;
            i.rows = rows; i.waves = waves; i.unit_rows = Some(unit);
            i.lanes = 1; i.state_slots = concurrency as usize; i.prefix_marks = 2;
            i.lane_layouts = vec![[LaneLayout::for_ranks(&cfg, rows, unit, lane_ctx,
                allocation::NativeScratch::from_manifest_for_ranks(&manifest, 1)?, 1)?]];
            i.fixed = vec![allocation::code_demand(0,
                code.pending(arch.context_bytes + resident, arch.context_bytes), 1)?];
            i.startup = allocation::graph_reserve_demands(
                cuteafd_loader_kimi_k3::serving_capacity::kimi_prewarm::KimiCoreFormat::Bf16, 1, true)?;
            i.gpus[0] = GpuBudget {
                capacity_bytes: capacity,
                reserve_bytes: cuteafd_loader_placement::placement::reserve::gpu("kimi_k3"),
                baseline: Baseline::Measured { free_bytes: capacity - arch.context_bytes - resident },
            };
            i.rtx = Some(rtx_tp1.clone());
            i.spark_budget = Some(spark.clone());
            i.prefix = Some(&serve.prefix);

            // Prove compiled_context() is still 1M in server admission while configured() is 49,152.
            let req = request(i.clone())?;
            assert_eq!(req.pool.compiled_context(), cfg.max_position as u64, "{label}");
            assert_eq!(req.pool.context().configured(), lane_ctx as u64, "{label}");

            if host_flag == "1" {
                assert!(!report.fits && !report.placement_supported, "{label}: plan must refuse undersized host quota");
                let err = admit_with_prefill_and_host_memory(i, None, Some(host_ram))
                    .err().context("server must refuse undersized host quota")?;
                assert!(format!("{err:#}").contains("HOST_CACHE_BYTES to at least"), "{label}: {err:#}");
                continue;
            }
            // Small 1 GiB host fails the 40 GiB host reserve cleanly on both sides; verify host quota itself was 0.
            if host_ram.0 == (1 << 30) {
                assert_eq!(report.host_budget_bytes, 0, "{label}: small host auto quota must resolve to 0");
                let err = admit_with_prefill_and_host_memory(i, None, Some(host_ram))
                    .err().context("small host fails host reserve after resolving 0 prefix")?;
                assert!(matches!(
                    err.downcast_ref::<cuteafd_loader_placement::placement::planner::Refusal>(),
                    Some(cuteafd_loader_placement::placement::planner::Refusal::Capacity { budget, .. }) if budget == "host"
                ), "{label}: {err:#}");
                continue;
            }
            ensure!(report.fits && report.placement_supported, "{label}: {:?}", report.hints);
            let admitted = admit_with_prefill_and_host_memory(i, None, Some(host_ram))?;
            let server_bytes = admitted.host_prefix.as_ref().map_or(0, |c| c.bytes);
            let plan_bytes = report.host_budget_bytes;
            assert_eq!(server_bytes, plan_bytes, "{label}: server host cache ({server_bytes}) != plan ({plan_bytes})");
            assert_eq!(report.host_ledger.as_ref().context("plan host ledger")?.host_budget_bytes, plan_bytes, "{label}");
            assert_eq!(receipt_host_prefix(&admitted.receipt.facts), server_bytes, "{label}: server receipt");
            let ready_host_owned = |phases: &[cuteafd_loader_placement::placement::planner::PhaseBudget]| {
                phases.iter()
                    .find(|p| p.budget == "host" && p.phase == cuteafd_loader_placement::placement::planner::Phase::Ready)
                    .map(|p| p.owned)
            };
            assert_eq!(
                ready_host_owned(&admitted.receipt.phases),
                ready_host_owned(&report.phase_ledger.as_ref().context("plan phase ledger")?.phases),
                "{label}: Ready host phase ledger mismatch",
            );
            if let Some(config) = &admitted.host_prefix {
                assert_eq!(config.max_tokens as u64, admitted.receipt.served_context(), "{label}");
            }
            if label == "1rtx-49k-c4-auto-fp8" { tp1_49k_c4_auto_bytes = server_bytes; }
            if label == "1rtx-49k-c16-auto-fp8" { tp1_49k_c16_auto_bytes = server_bytes; }
            if label == "1rtx-auto-ctx-c16-auto-fp8" { tp1_1m_auto_bytes = server_bytes; }
        }
        let tp1_chunk = host_geometry(&cfg, &vec![WHOLE; cfg.layers], 1, MlaKvLayout::Fp8, false, None)?.chunk_bytes();
        let expected_1m_cap = cuteafd_core::prefix::default_host_cache_bytes(raptor_ram.0) / tp1_chunk * tp1_chunk;
        assert!(tp1_49k_c4_auto_bytes > 0 && tp1_49k_c4_auto_bytes < tp1_49k_c16_auto_bytes
            && tp1_49k_c16_auto_bytes < tp1_1m_auto_bytes,
            "49,152-token auto host cache (C4={tp1_49k_c4_auto_bytes} B, C16={tp1_49k_c16_auto_bytes} B) must stay strictly below 1M auto cap ({tp1_1m_auto_bytes} B)");
        assert_eq!(tp1_1m_auto_bytes, expected_1m_cap, "1M auto context hits the rounded 32 GiB auto cap");

        // 2. 2-RTX TP2 parity across Layers and Heads attention placements at 49,152 tokens, HOST_CACHE_BYTES=auto.
        for (attention, concurrency) in [
            (AttentionPlacement::Layers, 4u64),
            (AttentionPlacement::Layers, 16u64),
            (AttentionPlacement::Heads, 4u64),
        ] {
            let conc_str = concurrency.to_string();
            let mut serve = ServeCli::try_parse_from([
                "serve", "--snapshot", "/fixture", "--native-lib", "/native",
                "--peers", "127.0.0.1:19000,127.0.0.1:19001,127.0.0.1:19002,127.0.0.1:19003,127.0.0.1:19004,127.0.0.1:19005",
                "--max-sequences", &conc_str, "--max-context-tokens", "49152", "--host-cache-bytes", "auto",
            ])?.serve;
            serve.prefix.resolve_entries(concurrency as usize);
            let serving_context = cuteafd_loader_placement::placement::planner::Context::resolve(
                cfg.max_position as u64,
                serve.max_context.map(|n| n as u64),
            );
            let options = PlanOptions {
                vision: cuteafd_loader_plan::plan::MediaMode::Off,
                attention_placement: Some(attention),
                placement: ExpertPlacement::Sparks { ranks: 6 },
                coordinator_budget_bytes: capacity,
                layout: Some(LayoutOptions {
                    host_memory: Some(raptor_ram),
                    rtx_bytes: vec![capacity; 2],
                    concurrency,
                    state_slots: Some(concurrency),
                    prefix_slots: Some(2),
                    mimo_prefix_entries: 20,
                    host_cache_bytes: None,
                    context_tokens: 49_152,
                    mla_kv: MlaKvLayout::Fp8,
                    prefill_rows: unit as u64,
                    prefill_lanes: waves as u64,
                    workspace_manifest: Some(manifest_path.clone()),
                    onboard: Some(OnboardSetting::Auto),
                    spark_allocation_budget_bytes: Some(spark_bytes),
                    ..Default::default()
                }),
                ..Default::default()
            };
            let report = plan_input.plan(&options)?;
            ensure!(report.fits && report.placement_supported, "2rtx {attention:?} C{concurrency}: {:?}", report.hints);

            let mut i = inputs(&cfg);
            i.attention = Some(attention);
            i.resident_weight_limit = ResidentWeights(options.coordinator_budget_bytes);
            i.serving_context = serving_context;
            i.cache_format = MlaKvLayout::Fp8;
            i.rows = rows; i.waves = waves; i.unit_rows = Some(unit);
            i.lanes = 1; i.state_slots = concurrency as usize; i.prefix_marks = 2;
            i.lane_layouts = vec![std::array::from_fn(|_| LaneLayout::new(&cfg, rows, unit, 49_152,
                allocation::NativeScratch::from_manifest(&manifest).unwrap()).unwrap())];
            i.fixed = super::super::startup::exchange_demands(&i.core, unit,
                cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics())?;
            i.startup = allocation::graph_reserve_demands(
                cuteafd_loader_kimi_k3::serving_capacity::kimi_prewarm::KimiCoreFormat::Bf16, 2, true)?;
            for rank in 0..2 {
                let code = cuteafd_loader_placement::placement::inventory::loaded_code_allowance(
                    "kimik3", "exl3", true, rank as u8, arch, Some(&programs));
                let resident = code.bytes;
                i.gpus[rank] = GpuBudget {
                    capacity_bytes: capacity,
                    reserve_bytes: cuteafd_loader_placement::placement::reserve::gpu("kimi_k3"),
                    baseline: Baseline::Measured { free_bytes: capacity - arch.context_bytes - resident },
                };
                i.fixed.push(super::super::startup::code_demand(rank,
                    code.pending(arch.context_bytes + resident, arch.context_bytes))?);
            }
            i.rtx = Some(rtx_tp2.clone());
            i.spark_budget = Some(spark.clone());
            i.prefix = Some(&serve.prefix);

            let admitted = admit_with_prefill_and_host_memory(i, None, Some(raptor_ram))?;
            let server_bytes = admitted.host_prefix.as_ref().context("2rtx host prefix")?.bytes;
            assert_eq!(server_bytes, report.host_budget_bytes, "2rtx {attention:?} C{concurrency}: server != plan");
            assert_eq!(receipt_host_prefix(&admitted.receipt.facts), report.host_budget_bytes, "2rtx {attention:?} C{concurrency}: receipt");
            assert!(server_bytes < expected_1m_cap, "2rtx {attention:?} C{concurrency}: 49k auto ({server_bytes}) must stay below 1M auto cap ({expected_1m_cap})");
        }
        Ok(())
    }
}

fn draft_layout_report(layout: &DraftLayout, home: u8, devices: &[i32], plan: &cuteafd_loader_placement::placement::planner::ResolvedPlan)
    -> Result<crate::shared::draft::report::DrafterLayout> {
    use crate::shared::draft::report::{self, Kind, Placement};
    let (kind, placement, lead) = match layout {
        DraftLayout::BlockTp2 { lead, .. } => (Kind::Dspark, Placement::PairedBlock, u8::try_from(*lead)?),
        DraftLayout::Block(_) => (Kind::Dspark, if home == 0 { Placement::Whole } else { Placement::Remote }, home),
        DraftLayout::Mla(layout) => (Kind::Dflash2,
            if layout.context_split() { Placement::Split } else if home == 0 { Placement::Whole } else { Placement::Remote }, home),
    };
    report::from_plan(kind, placement, lead, devices, plan, |owner|
        owner.group.starts_with("block dSpark ") || owner.id.starts_with("kimi/draft-head/")
            || matches!(owner.group.as_str(), K6_DRAFT_HEAD_GROUP | FP8_DRAFT_HEAD_GROUP))
}

#[cfg(test)]
#[test]
fn paired_block_report_uses_the_draft_selector_rank() -> Result<()> {
    use crate::shared::draft::report::{Kind, Placement, Rank, tests::{owner, plan}};
    use cuteafd_loader_placement::{plan::testing::t, plan::testing::write_safetensors};
    use cuteafd_loader_plan::{formats::block_dspark::block_dspark_weight_recipe, formats::block_dspark::BlockDsparkConfig};
    let root = tempfile::tempdir()?;
    let raw = serde_json::json!({"architectures":["DSparkDraftModel"], "speculators_model_type":"dspark",
        "aux_hidden_state_layer_ids":[1,2], "block_size":2, "confidence_head_with_markov":true,
        "draft_vocab_size":16, "enable_confidence_head":true, "markov_head_type":"vanilla", "markov_rank":256,
        "mask_token_id":0, "sample_from_anchor":true, "sliding_window_non_causal":false,
        "transformer_layer_config":{"attention_bias":false, "head_dim":128, "hidden_act":"silu",
            "hidden_size":256, "intermediate_size":256, "layer_types":["sliding_attention"],
            "max_position_embeddings":64, "model_type":"qwen3", "num_attention_heads":2, "num_hidden_layers":1,
            "num_key_value_heads":2, "rms_norm_eps":1e-5, "rope_parameters":{"rope_theta":10000.0,"rope_type":"default"},
            "sliding_window":32, "vocab_size":16}});
    std::fs::write(root.path().join("config.json"), serde_json::to_vec(&raw)?)?;
    let cfg = BlockDsparkConfig::read(root.path())?;
    let shapes = std::cell::RefCell::new(Vec::new());
    block_dspark_weight_recipe(&cfg, |name, shape| { shapes.borrow_mut().push(t(name, "BF16", shape)); Ok::<_, anyhow::Error>(()) },
        |parts, cols| { for (name, rows) in parts { shapes.borrow_mut().push(t(*name, "BF16", &[*rows, cols])); } Ok(()) })?;
    write_safetensors(&root.path().join("model.safetensors"), &shapes.into_inner());
    let options = super::draft::Options { snapshot: root.path().to_owned(), fp8: false, tp2_dflash: false,
        cache_format: cuteafd_core::MlaKvLayout::Bf16, context_window: 0, draft_kv_cache: cuteafd_core::KvPrecision::Fp8 };
    let layout = options.layout(2, 64, 188, 1)?;
    let reported = draft_layout_report(&layout, 1, &[5, 2], &plan(vec![owner(0, 100), owner(1, 200)]))?;
    assert_eq!((reported.kind, reported.placement, reported.lead), (Kind::Dspark, Some(Placement::PairedBlock), Some(Rank::CudaRank(2))));
    assert_eq!(reported.ranks, [Rank::CudaRank(5), Rank::CudaRank(2)]);
    assert_eq!(reported.arena_bytes, [100, 200]);
    Ok(())
}
