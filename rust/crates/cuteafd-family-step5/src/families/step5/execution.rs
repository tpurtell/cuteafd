//! One native execution owner with shared per-rank scratch.
use super::{scratch::Arena, cache::CacheRank, csa::CsaLayer, ffn::{DenseFfn, DensePlan},
    rope::TargetTables, routed::{RoutedFfn, RoutedPlan}, swa::SwaLayer,
    transaction::{Staging, Step}};
use crate::shared::{experts::{rtx::pair::{self, SubmissionScope}, staging::RouteStaging},
    memory::{device::{Allocation, Device, DeviceOwner, Stream}, Tag},
    peer_split::{PeerExchange, RankDevice, attention::{self, AttentionStateOwners,
        HeadKernels, HeadMerge, HeadPrecision, HeadProjection, HeadSequence,
        LaneOrder, LayerKernels, LayerProtocol, PipelineKernels}, hop::{HopLink, HopTicket}, TerminalState}, spark_intake::SparkLink};
use anyhow::{ensure, Context, Result};
use crate::shared::memory::weight_arena::DeviceWeightArena;
use cuteafd_ffi::{CuteafdDeviceBuffer, programs::Programs};
use cuteafd_hostcache::copy::CopyEngine;
use cuteafd_loader_placement::{placement::Hop, placement::HopPoint, placement::LayerMode, plan::checkpoint::Checkpoint};
use cuteafd_loader_step5::{plan::families::step5::coordinator::CoordinatorContract, plan::families::step5::coordinator::RankWeightLayout, plan::families::step5::ownership::ExecutionOwnership};
use cuteafd_transport::{ExpertProtocolV2Request, ExpertProtocolV2RouteEntry,
    ExpertProtocolV2RowDescriptor, ExpertV2Dtype, ExpertV2SourceKind,
    expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16};
use std::{cell::{Cell, RefCell}, ffi::c_void, rc::Rc};
use cuteafd_core::memory_layout::ArenaTag;

const H: usize = 4096;

fn decode_peer_bytes(capacity: usize) -> usize {
    super::live_rows::decode_rows(capacity) * H * 4
}

/// Immutable headers are shared across every native plan and allocation in a launch.
pub(super) struct NativePlan {
    pub(super) contract: Rc<CoordinatorContract>,
    pub(super) layouts: Vec<RankWeightLayout>,
    pub(super) native_selection: Option<Rc<cuteafd_loader_step5::plan::families::step5::native::NativeSelection>>,
}
impl NativePlan {
    pub(super) fn new(checkpoint: &Checkpoint, ownership: &ExecutionOwnership,
        contract: Rc<CoordinatorContract>) -> Result<Self> {
        let cfg = cuteafd_loader_step5::plan::families::step5::Config::parse(checkpoint)?;
        let layouts = (0..ownership.ranks()).map(|rank|
            RankWeightLayout::from_contract(&contract, &cfg, rank, ownership.ranks(), Some(ownership)))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { contract, layouts, native_selection: None })
    }

    pub(super) fn with_selection(mut self, checkpoint: &Checkpoint, depth: usize, rows: usize,
        selection: Rc<cuteafd_loader_step5::plan::families::step5::native::NativeSelection>) -> Result<Self> {
        for layout in &self.layouts { selection.validate_layout(layout, rows)?; }
        let mtp = RankWeightLayout::mtp_from_contract(checkpoint, &self.contract, depth)?;
        selection.validate_layout(&mtp, rows)?;
        self.native_selection = Some(selection);
        Ok(self)
    }

    fn layer(&self, rank: usize, layer: usize) -> Result<(&CoordinatorContract, &RankWeightLayout)> {
        ensure!(layer < self.contract.layers.len(), "Step-5 native layer outside contract");
        let layout = self.layouts.get(rank).context("Step-5 native rank outside launch plan")?;
        Ok((&self.contract, layout))
    }
}

/// Exact native allocation bytes, excluding caller-owned cache/transport/code reserves.
/// The final head contributes weights once and shares the sequential scratch arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RankAdmission {
    pub(super) immutable: u64,
    pub(super) workspace: u64,
}
impl RankAdmission {
    pub(super) fn bytes(self) -> Result<u64> {
        self.workspace.checked_add(self.immutable).context("Step-5 native admission overflow")
    }

    pub(super) fn check(self, available: u64, reservations: &[u64]) -> Result<u64> {
        let bytes = self.bytes()?;
        let total = reservations.iter().try_fold(bytes, |n, &v| n.checked_add(v))
            .context("Step-5 native reservation overflow")?;
        ensure!(total <= available, "Step-5 native weights and workspace need {total} bytes, available {available}");
        Ok(bytes)
    }

    pub(super) fn with_head(self, head: &super::head::HeadPlan, projection_bytes: u64) -> Result<Self> {
        Ok(Self {
            immutable: self.immutable.checked_add(head.private_scratch_bytes()?)
                .context("Step-5 native head weight overflow")?,
            workspace: cuteafd_loader_step5::plan::families::step5::native::with_arena_phase(
                self.workspace, projection_bytes, head.workspace_bytes())?,
        })
    }
}

enum Attention<'a> { Sliding(SwaLayer<'a>), Sparse(CsaLayer<'a>) }
enum Ffn<'a> { Dense(DenseFfn<'a>), Routed(RoutedFfn<'a>) }
struct Layer<'a> { attention: Attention<'a>, ffn: Ffn<'a> }
impl<'a> Layer<'a> {
    fn input(&self) -> CuteafdDeviceBuffer {
        match &self.attention { Attention::Sliding(l) => l.input(), Attention::Sparse(l) => l.input() }
    }
    fn post(&self) -> CuteafdDeviceBuffer {
        match &self.attention { Attention::Sliding(l) => l.attention_output(), Attention::Sparse(l) => l.attention_output() }
    }
    fn output(&self) -> CuteafdDeviceBuffer {
        match &self.ffn { Ffn::Dense(l) => l.output(), Ffn::Routed(l) => l.output() }
    }
    fn ffn_input(&self) -> CuteafdDeviceBuffer {
        match &self.ffn { Ffn::Dense(l) => l.input(), Ffn::Routed(l) => l.input() }
    }
    fn decode_route_thresholds(&self, max_rows: usize) -> Result<Vec<usize>> {
        let mut edges = match &self.attention {
            Attention::Sliding(l) => l.decode_route_thresholds(max_rows)?,
            Attention::Sparse(l) => l.decode_route_thresholds(max_rows)?,
        };
        match &self.ffn {
            Ffn::Dense(l) => edges.extend(l.decode_route_thresholds(max_rows)?),
            Ffn::Routed(l) => edges.extend(l.decode_route_thresholds(max_rows)?),
        }
        edges.sort_unstable();
        edges.dedup();
        Ok(edges)
    }
    /// Twins this layer's bucketed sections up to `rows` lack, and their program route edges.
    fn live_audit(&self, rows: usize, missing: &mut Vec<String>, edges: &mut Vec<usize>) {
        match &self.attention {
            Attention::Sliding(l) => l.live_audit(rows, missing, edges),
            Attention::Sparse(l) => l.live_audit(rows, missing, edges),
        }
        match &self.ffn {
            Ffn::Dense(l) => l.live_audit(rows, missing, edges),
            Ffn::Routed(l) => l.live_audit(rows, missing, edges),
        }
    }
}

/// The native owner retains component operands and one sequential arena per rank.
struct NativeOwners<'a> {
    contract: Rc<CoordinatorContract>,
    ranks: Vec<Vec<Option<Layer<'a>>>>,
    head: Option<super::head::TargetHeadOwner<'a>>,
    arenas: Vec<Arena<'a>>,
    rope: Vec<Rc<TargetTables<'a>>>,
    /// Onboarded routed layers' EXL3 experts, whole on the entry GPU (one RTX).
    onboarded: Option<RefCell<crate::shared::experts::rtx::exl3::Exl3Tp2<'a>>>,
    /// Two RTX: each rank's TP2 halves of the onboarded layers (EXL3 or
    /// fp8moe), bound to the lane streams as a shared pair at execution binding.
    onboarded_tp2: Option<crate::shared::experts::rtx::Tp2Weights<'a>>,
}
impl<'a> NativeOwners<'a> {
    fn load(programs: &'a Programs<'a>, checkpoint: &'a Checkpoint,
        ownership: &ExecutionOwnership, devices: &[Device<'a>], rows: usize, span: usize, logits: usize,
        count: usize, available: &[u64], reservations: &[u64], depth: usize, kv_format: cuteafd_core::GqaPlaneServingLayout, full_format: cuteafd_core::GqaPlaneServingLayout,
        plan: &NativePlan, weight_arenas: &[DeviceWeightArena<'a>]) -> Result<Self> {
        validate_rank_inventory(ownership.ranks(), &[devices.len(), available.len(), reservations.len()])?;
        ensure!(matches!(count, 1 | 92), "Step-5 native layer inventory");
        let head_rank = ownership.execution().spec().head_gpu as usize;
        ensure!(head_rank < ownership.ranks(), "Step-5 final head rank");
        let head_plan = (count == 92).then(||
            super::head::HeadPlan::for_execution(programs, checkpoint, logits, ownership, &plan.layouts[head_rank])).transpose()?;
        let mut admission = vec![RankAdmission { immutable: 0, workspace: 0 }; ownership.ranks()];
        for (rank, admitted) in admission.iter_mut().enumerate() {
            *admitted = Execution::rank_admission(programs, checkpoint, ownership, rank, rows, span, count, plan)?;
            if rank == head_rank {
                let projection = native_scratch_bytes(&plan.layouts[rank], rows, count)?;
                if let Some(head) = &head_plan { *admitted = admitted.with_head(head, projection)?; }
                admitted.workspace = cuteafd_loader_step5::plan::families::step5::native::with_arena_phase(
                    admitted.workspace, projection,
                    cuteafd_loader_step5::plan::families::step5::native::mtp_forecast_workspace(rows, depth, kv_format)?)?;
            }
        }
        ensure!(weight_arenas.len() == devices.len(), "Step-5 target arena rank inventory");
        let catalog = (count > 3).then(|| cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(
            checkpoint.view.as_ref().context("Step-5 execution requires its selected checkpoint view")?, cuteafd_loader_step5::FAMILIES)).transpose()?;
        admit_native(&admission, available, reservations, || {
            let contract = &plan.contract;
            let mut ranks: Vec<Vec<Option<Layer<'a>>>> = (0..ownership.ranks()).map(|_| Vec::new()).collect();
            let mut arenas = Vec::with_capacity(ownership.ranks());
            let mut tables = Vec::with_capacity(ownership.ranks());
            let ffn_offset = (0..ownership.ranks()).map(|rank| ffn_offset(checkpoint, ownership, rank, rows, count))
                .collect::<Result<Vec<_>>>()?;
            for rank in 0..ownership.ranks() {
                let device = devices[rank];
                let (_, rank_layout) = plan.layer(rank, 0)?;
                let native_layout = native_scratch_layout(rank_layout, rows, count)?;
                let native_bytes = native_layout.as_ref().map(|l| l.packed_bytes()).transpose()?.unwrap_or(0);
                // The arena holds the sequential attention/FFN regions and, after they
                // retire, the MTP stage scratch. One backing keeps one kind and charge.
                let arena = Arena::new(device, usize::try_from(admission[rank].workspace)? - native_bytes,
                    Tag::workspace("step5/sequential-scratch"))?;
                let native_scratch = native_layout.map(|layout| super::native::NativeScratch::allocate(device, &layout, crate::shared::memory::Tag::workspace("step5/target-layer-projection"))
                    .map(Rc::new)).transpose()?;
                let rope = Rc::new(TargetTables::load_in(device, programs, &contract, super::weights::ROPE_PREFIX,
                    available[rank], &[], Some(&weight_arenas[rank]))?);
                tables.push(rope.clone());
                for layer in 0..count {
                    if ownership.layer(layer, rank)?.query_heads == 0 { ranks[rank].push(None); continue; }
                    let attention = if contract.layers[layer].sliding.is_some() {
                        Attention::Sliding(SwaLayer::for_execution(device, programs, checkpoint, layer,
                            rows, Some(rope.clone()), available[rank], &[], rank, &arena, ownership, kv_format,
                            native_scratch.clone(), contract, rank_layout, &weight_arenas[rank])?)
                    } else {
                        Attention::Sparse(CsaLayer::for_execution(device, programs, checkpoint, layer,
                            rows, Some(rope.clone()), available[rank], &[], rank, &arena, ownership, full_format,
                            native_scratch.clone(), contract, rank_layout, &weight_arenas[rank])?)
                    };
                    // Every FFN kind lives in one region after this rank's largest
                    // attention region: no attention or other FFN kind overwrites a
                    // pending FFN's live rows (native::routed_layout/dense_layout).
                    let offset = usize::try_from(ffn_offset[rank])?;
                    let ffn = if contract.layers[layer].dense_activation.is_some() {
                        let plan = DensePlan::for_execution(programs, checkpoint, layer, rows, u64::MAX, &[], rank, ownership, contract, rank_layout)?
                            .with_span(span)?;
                        Ffn::Dense(DenseFfn::load_plan_shared(device, programs, checkpoint, plan, Some((&arena, offset)),
                            native_scratch.clone(), Some(&weight_arenas[rank]))?)
                    } else {
                        let plan = RoutedPlan::for_execution(programs, checkpoint, layer, rows, u64::MAX, &[], rank, ownership, contract, rank_layout)?
                            .with_span(span)?
                            .with_bf16_input({
                                let catalog = catalog.as_ref().context("Step-5 routed expert headers missing")?;
                                super::experts::StepExperts::from_catalog(catalog)?.layer_bf16_input(catalog, layer)?
                            });
                        Ffn::Routed(RoutedFfn::load_shared(device, programs, checkpoint, layer, plan, Some((&arena, offset)),
                            native_scratch.clone(), Some(&weight_arenas[rank]))?)
                    };
                    ranks[rank].push(Some(Layer { attention, ffn }));
                }
                arenas.push(arena);
            }
            let head = head_plan.map(|plan| super::head::TargetHeadOwner::load_in(devices[head_rank],
                programs, checkpoint, plan, available[head_rank], &[], Some((&arenas[head_rank], 0)), Some(&weight_arenas[head_rank]))).transpose()?;
            Ok(Self { contract: plan.contract.clone(), ranks, head, arenas, rope: tables, onboarded: None, onboarded_tp2: None })
        })
    }
}

/// The one serialized native projection scratch shared by a rank's layers.
fn native_scratch_layout(layout: &RankWeightLayout, rows: usize, count: usize)
    -> Result<Option<cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout>> {
    cuteafd_loader_step5::plan::families::step5::native::projection_scratch_layout(layout,rows,|name|
        (0..count).any(|layer|name.starts_with(&format!("model.layers.{layer}."))))
}

fn native_scratch_bytes(layout: &RankWeightLayout, rows: usize, count: usize) -> Result<u64> {
    Ok(native_scratch_layout(layout, rows, count)?.map(|l| l.packed_bytes()).transpose()?.unwrap_or(0) as u64)
}

/// The rank's FFN region starts after its largest loaded attention region.
fn ffn_offset(checkpoint: &Checkpoint, ownership: &ExecutionOwnership, rank: usize, rows: usize,
    count: usize) -> Result<u64> {
    use cuteafd_loader_step5::{plan::families::step5::native, plan::families::step5::Config};
    let cfg = Config::parse(checkpoint)?;
    if count == 92 { return native::rank_attention_bytes(&cfg, ownership, rank, rows); }
    ensure!(count == 1, "Step-5 native layer inventory");
    let local = ownership.layer(0, rank)?;
    if local.query_heads == 0 { return Ok(0); }
    native::attention_bytes(rows, cfg.full[0], local.query_heads)
}

fn validate_rank_inventory(ranks: usize, lengths: &[usize]) -> Result<()> {
    ensure!(matches!(ranks, 1 | 2) && lengths.iter().all(|&length| length == ranks),
        "Step-5 rank inventory must match one or two admitted ranks");
    Ok(())
}

fn admit_native<T>(admission: &[RankAdmission],
    available: &[u64], reservations: &[u64], allocate: impl FnOnce() -> Result<T>) -> Result<T> {
    validate_rank_inventory(admission.len(), &[available.len(), reservations.len()])?;
    for rank in 0..admission.len() { admission[rank].check(available[rank], &[reservations[rank]])?; }
    allocate()
}

pub(super) struct Execution<'e, 'a> {
    main: MainExecution<'e, 'a>,
}

struct MainExecution<'e, 'a> {
    graphs: Vec<super::graphs::Graphs<'a>>,
    graph_enabled: Cell<bool>,
    graph_cycles: RefCell<Option<crate::shared::decode_graph::device::EventCycles<'a>>>,
    checkpoint: &'a Checkpoint,
    ownership: ExecutionOwnership,
    native: NativeOwners<'a>,
    caches: Vec<&'e RefCell<CacheRank<'a>>>,
    stages: Vec<&'e Staging<'a>>,
    exchange: Exchange<'a>,
    sequence: RefCell<HeadSequence>,
    /// Sent Spark waves, oldest first (one per in-flight prefill unit).
    pending_wave: RefCell<std::collections::VecDeque<crate::shared::spark_waves::WaveTicket>>,
    transport: RefCell<Option<DeviceOwner<'a, SparkLink<'a>>>>,
    routed_reply: Allocation<'a>,
    tp2: Option<Tp2Onboard<'a>>,
    rows: usize,
    inventory: Vec<Inventory>,
    requests: Cell<u64>,
    placement_version: u64,
    terminal_output: Cell<Option<CuteafdDeviceBuffer>>,
    poison_scratch: Cell<bool>,
    diagnostic_outputs: RefCell<std::collections::BTreeMap<usize, Vec<u8>>>,
}

enum Exchange<'a> {
    Local(Cell<TerminalState>),
    Pair { peer: PeerExchange<'a>, hops: HopLink<'a> },
}
impl<'a> Exchange<'a> {
    fn peer(&self) -> Result<&PeerExchange<'a>> {
        match self { Self::Pair { peer, .. } => Ok(peer), Self::Local(_) => anyhow::bail!("Step-5 local execution has no peer") }
    }
    fn terminal_state(&self) -> TerminalState {
        match self { Self::Pair { peer, .. } => peer.terminal_state(), Self::Local(state) => state.get() }
    }
    fn publish_abort(&self) -> Result<()> {
        match self {
            Self::Pair { peer, .. } => peer.publish_abort(),
            // Idempotent like the peer exchange: only a retained owner refuses.
            Self::Local(state) => {
                ensure!(state.get() != TerminalState::Retained, "Step-5 local execution is retained");
                if state.get() == TerminalState::Active { state.set(TerminalState::Aborting); }
                Ok(())
            }
        }
    }
    fn finish_terminal(&self, drained: bool) {
        match self {
            Self::Pair { peer, .. } => peer.finish_terminal(drained),
            Self::Local(state) => state.set(if drained { TerminalState::Drained } else { TerminalState::Retained }),
        }
    }
}
impl LayerProtocol for Exchange<'_> {
    type Ticket = HopTicket;
    fn require_live(&self) -> Result<()> {
        ensure!(self.terminal_state() == TerminalState::Active, "Step-5 terminal execution cannot be reused");
        Ok(())
    }
    fn push_entry(&self, from: usize, source: *const c_void, destination: *mut c_void, bytes: usize) -> Result<()> {
        self.peer()?.push_to(from, crate::shared::peer_split::DIRECT, source, destination, bytes)
    }
    fn wait_entry(&self, to: usize) -> Result<()> { self.peer()?.wait(to, crate::shared::peer_split::DIRECT) }
    fn send(&self, index: usize, lane: usize, source: *const c_void, rows: usize) -> Result<Self::Ticket> {
        match self { Self::Pair { hops, .. } => hops.send(index, lane, source, rows),
            Self::Local(_) => anyhow::bail!("Step-5 local execution cannot send a peer hop") }
    }
    fn land(&self, ticket: Self::Ticket) -> Result<*mut c_void> {
        match self { Self::Pair { hops, .. } => hops.land(ticket),
            Self::Local(_) => anyhow::bail!("Step-5 local execution cannot receive a peer hop") }
    }
}

struct Inventory { weights: Vec<u8>, kv: Vec<u8>, indexer: Option<Vec<u8>>, compressor: Option<Vec<u8>> }

impl<'e, 'a> Execution<'e, 'a> {
    pub fn required_bytes(programs: &'a Programs<'a>, checkpoint: &'a Checkpoint,
        ownership: &ExecutionOwnership, rank: usize, rows: usize) -> Result<u64> {
        Self::required_bytes_count(programs, checkpoint, ownership, rank, rows, 92)
    }

    pub(super) fn required_bytes_count(programs: &'a Programs<'a>, checkpoint: &'a Checkpoint,
        ownership: &ExecutionOwnership, rank: usize, rows: usize, count: usize) -> Result<u64> {
        ensure!(matches!(count, 1 | 92), "Step-5 diagnostic layer count");
        ensure!(matches!(ownership.ranks(), 1 | 2), "Step-5 shared execution rank count");
        let plan = NativePlan::new(checkpoint, ownership, Rc::new(CoordinatorContract::from_checkpoint(checkpoint)?))?;
        let arena = super::weights::target_arena(&plan.layouts[rank], Some(&plan.contract.rope_tables),
            rank as i32, count, false)?;
        let bytes = arena.bytes() as u64;
        let tail = cuteafd_loader_placement::placement::planner::allocation_granularity_forecast(&[bytes])?;
        Self::rank_admission(programs, checkpoint, ownership, rank, rows, rows, count, &plan)?
            .bytes()?.checked_add(bytes).and_then(|n| n.checked_add(tail))
            .context("Step-5 diagnostic arena charge overflow")
    }

    /// Includes the vocabulary head on its owning rank. Call for every rank before
    /// allocating native owners; cache, staging, input, transport and code are reserves.
    /// `logits` is the head's row capacity (`native::head_rows`), not the chunk rows.
    pub(super) fn serving_admission(programs: &'a Programs<'a>, checkpoint: &'a Checkpoint,
        ownership: &ExecutionOwnership, rank: usize, rows: usize, span: usize, logits: usize) -> Result<RankAdmission> {
        let plan = NativePlan::new(checkpoint, ownership, Rc::new(CoordinatorContract::from_checkpoint(checkpoint)?))?;
        let mut admission = Self::serving_admission_with_plan(programs, checkpoint, ownership, rank, rows, span, logits, &plan)?;
        // Standalone goldens have no solved ledger reserving their target backing.
        let arena = super::weights::target_arena(&plan.layouts[rank], Some(&plan.contract.rope_tables),
            rank as i32, 92, false)?;
        let bytes = arena.bytes() as u64;
        let tail = cuteafd_loader_placement::placement::planner::allocation_granularity_forecast(&[bytes])?;
        admission.immutable = admission.immutable.checked_add(bytes).and_then(|n| n.checked_add(tail))
            .context("Step-5 standalone target backing overflow")?;
        Ok(admission)
    }

    pub(super) fn serving_admission_with_plan(programs: &'a Programs<'a>, checkpoint: &'a Checkpoint,
        ownership: &ExecutionOwnership, rank: usize, rows: usize, span: usize, logits: usize,
        plan: &NativePlan) -> Result<RankAdmission> {
        ensure!((1..=span).contains(&logits), "Step-5 head rows outside the span");
        let admission = Self::rank_admission(programs, checkpoint, ownership, rank, rows, span, 92, plan)?;
        let admission = if rank == ownership.execution().spec().head_gpu as usize {
            admission.with_head(&super::head::HeadPlan::for_execution(programs, checkpoint, logits, ownership,
                &plan.layouts[rank])?, native_scratch_bytes(&plan.layouts[rank], rows, 92)?)?
        } else { admission };
        // Weight arenas (including rotary and embedding) are separate solved owners.
        Ok(admission)
    }

    fn rank_admission(programs: &'a Programs<'a>, checkpoint: &'a Checkpoint,
        ownership: &ExecutionOwnership, rank: usize, rows: usize, span: usize, count: usize,
        plan: &NativePlan) -> Result<RankAdmission> {
        ensure!(matches!(count, 1 | 92) && rank < ownership.ranks(), "Step-5 native rank/layer admission");
        ensure!(rows as u64 <= ownership.execution().spec().rows, "Step-5 native row admission");
        let (contract, layout) = plan.layer(rank, 0)?;
        let immutable = 0;
        // Plans validate every owned layer's ABI and shapes; the arena is one
        // attention region plus one FFN region shared by every FFN kind.
        let mut owned = false;
        for layer in 0..count {
            if ownership.layer(layer, rank)?.query_heads == 0 { continue; }
            owned = true;
            let (planes, ffn) = if contract.layers[layer].dense_activation.is_some() {
                let plan = DensePlan::for_execution(programs, checkpoint, layer, rows, u64::MAX, &[], rank, ownership, contract, layout)?
                    .with_span(span)?;
                (plan.workspace_bytes(), "dense")
            } else {
                let plan = RoutedPlan::for_execution(programs, checkpoint, layer, rows, u64::MAX, &[], rank, ownership, contract, layout)?
                    .with_span(span)?;
                (plan.workspace_bytes(), "routed")
            };
            ensure!(planes <= cuteafd_loader_step5::plan::families::step5::native::ffn_region_bytes(rows, span)?,
                "Step-5 {ffn} FFN planes exceed the shared FFN region");
        }
        let workspace = if !owned { 0 } else {
            ffn_offset(checkpoint, ownership, rank, rows, count)?
                .checked_add(cuteafd_loader_step5::plan::families::step5::native::ffn_region_bytes(rows, span)?)
                .and_then(|n| n.checked_add(native_scratch_bytes(&layout, rows, count).ok()?))
                .context("Step-5 native rank workspace overflow")?
        };
        Ok(RankAdmission { immutable, workspace })
    }

    pub fn load(programs: &'a Programs<'a>, checkpoint: &'a Checkpoint,
        ownership: ExecutionOwnership, caches: Vec<&'e RefCell<CacheRank<'a>>>,
        stages: Vec<&'e Staging<'a>>, rows: usize, available: Vec<u64>,
        reservations: Vec<u64>, transport: Option<DeviceOwner<'a, SparkLink<'a>>>,
        placement_version: u64) -> Result<Self> {
        Self::load_count(programs, checkpoint, ownership, caches, stages, rows, available,
            reservations, transport, 92, placement_version)
    }

    /// The full target with prefill units of `unit` rows inside `span`-row steps.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_units(programs: &'a Programs<'a>, checkpoint: &'a Checkpoint,
        ownership: ExecutionOwnership, caches: Vec<&'e RefCell<CacheRank<'a>>>,
        stages: Vec<&'e Staging<'a>>, unit: usize, span: usize, available: Vec<u64>,
        reservations: Vec<u64>, transport: Option<DeviceOwner<'a, SparkLink<'a>>>,
        placement_version: u64) -> Result<Self> {
        // Diagnostic goldens score every row: their head holds the whole span.
        let native = Self::load_native(programs, checkpoint, &ownership, &caches, &stages, unit, span, span, &available,
            &reservations, 92)?;
        Self::bind_native(checkpoint, ownership, native, caches, stages, span, transport, 92, placement_version)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_count(programs: &'a Programs<'a>, checkpoint: &'a Checkpoint,
        ownership: ExecutionOwnership, caches: Vec<&'e RefCell<CacheRank<'a>>>,
        stages: Vec<&'e Staging<'a>>, rows: usize, available: Vec<u64>,
        reservations: Vec<u64>, transport: Option<DeviceOwner<'a, SparkLink<'a>>>,
        count: usize, placement_version: u64) -> Result<Self> {
        // Diagnostic goldens score every row: their head holds the whole chunk.
        let native = Self::load_native(programs, checkpoint, &ownership, &caches, &stages, rows, rows, rows, &available,
            &reservations, count)?;
        Self::bind_native(checkpoint, ownership, native, caches, stages, rows, transport, count, placement_version)
    }

    /// The admitted native owners (weights and arenas) alone, before any Spark
    /// transport exists: serving loads them while Spark admission is in flight.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_native(programs: &'a Programs<'a>, checkpoint: &'a Checkpoint,
        ownership: &ExecutionOwnership, caches: &[&'e RefCell<CacheRank<'a>>], stages: &[&'e Staging<'a>],
        rows: usize, span: usize, logits: usize, available: &[u64], reservations: &[u64], count: usize) -> Result<LoadedNative<'a>> {
        let plan = NativePlan::new(checkpoint, ownership, Rc::new(CoordinatorContract::from_checkpoint(checkpoint)?))?;
        Self::load_native_with_plan(programs, checkpoint, ownership, caches, stages, rows, span,
            logits, available, reservations, count, &plan, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_native_with_plan(programs: &'a Programs<'a>, checkpoint: &'a Checkpoint,
        ownership: &ExecutionOwnership, caches: &[&'e RefCell<CacheRank<'a>>], stages: &[&'e Staging<'a>],
        rows: usize, span: usize, logits: usize, available: &[u64], reservations: &[u64], count: usize,
        plan: &NativePlan, weight_arenas: Option<&[DeviceWeightArena<'a>]>) -> Result<LoadedNative<'a>> {
        ensure!(matches!(count, 1 | 92), "Step-5 execution count must be layer-zero diagnostic or full target");
        ensure!(rows <= span && (1..=span).contains(&logits), "Step-5 unit or head rows outside the span");
        validate_rank_inventory(ownership.ranks(), &[caches.len(), stages.len(), available.len(), reservations.len()])?;
        let (kv_format, full_format) = {
            let cache = caches[0].borrow();
            (cache.layout().kv_format, cache.layout().full_format)
        };
        ensure!(!matches!(kv_format, cuteafd_core::GqaPlaneServingLayout::I4 | cuteafd_core::GqaPlaneServingLayout::I8I4),
            "Step-5 SWA may not contain i4");
        for rank in 0..ownership.ranks() {
            ensure!(rows as u64 <= ownership.execution().spec().rows, "Step-5 live rows exceed execution plan");
            let cache = caches[rank].borrow();
            ensure!(cache.layout().kv_format == kv_format && cache.layout().full_format == full_format, "Step-5 rank cache formats differ");
            ensure!(cache.rank() == rank && cache.layout().ranks.len() == ownership.ranks(), "Step-5 cache rank inventory");
            stages[rank].validate_cache(&cache)?;
        }
        let devices: Vec<_> = caches.iter().map(|cache| cache.borrow().stream.device).collect();
        ensure!(devices.iter().enumerate().all(|(rank, device)|
            std::ptr::eq(device.library, devices[0].library)
                && devices[..rank].iter().all(|other| other.id != device.id)), "Step-5 rank devices/library differ");
        let depth = caches[ownership.execution().spec().head_gpu as usize].borrow()
            .layout().ranks[ownership.execution().spec().head_gpu as usize].mtp_lengths.len();
        // Standalone diagnostics own their arenas; serve passes the arenas that
        // also hold the entry embedding.
        let owned;
        let weight_arenas = match weight_arenas {
            Some(arenas) => arenas,
            None => {
                owned = devices.iter().enumerate().map(|(rank, &device)| DeviceWeightArena::new(device,
                    super::weights::target_arena(&plan.layouts[rank], Some(&plan.contract.rope_tables),
                        device.id, count, false)?, ArenaTag::weights("step5/target")))
                    .collect::<Result<Vec<_>>>()?;
                &owned
            }
        };
        Ok(LoadedNative(NativeOwners::load(programs, checkpoint, ownership, &devices, rows, span, logits, count, available,
            reservations, depth, kv_format, full_format, plan, weight_arenas)?))
    }

    /// Binds loaded native owners to the caches and the (now connected) transport.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn bind_native(checkpoint: &'a Checkpoint, ownership: ExecutionOwnership, native: LoadedNative<'a>,
        caches: Vec<&'e RefCell<CacheRank<'a>>>, stages: Vec<&'e Staging<'a>>, rows: usize,
        transport: Option<DeviceOwner<'a, SparkLink<'a>>>, count: usize, placement_version: u64) -> Result<Self> {
        ensure!(placement_version != 0, "Step-5 execution needs an admitted placement version");
        ensure!(transport.is_some() == (count == 92), "Step-5 main Spark transport inventory");
        let main = MainExecution::bind(checkpoint, ownership, native.0, caches, stages, rows, transport, count,
            placement_version)?;
        Ok(Self { main })
    }
}

/// Native owners loaded ahead of their execution binding.
pub(super) struct LoadedNative<'a>(NativeOwners<'a>);

impl<'a> LoadedNative<'a> {
    /// Every retained target weight on every rank: attention, FFN and head
    /// operands plus native trellis owners, each a view of its rank's arena.
    pub(super) fn inventory(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>) -> Result<()> {
        for (rank, layers) in self.0.ranks.iter().enumerate() {
            for (layer, owner) in layers.iter().enumerate() {
                let Some(owner) = owner else { continue };
                let prefix = format!("gpu.{rank}.layer.{layer}");
                match &owner.attention {
                    Attention::Sliding(attention) => attention.inventory(inventory, &prefix)?,
                    Attention::Sparse(attention) => attention.inventory(inventory, &prefix)?,
                }
                match &owner.ffn {
                    Ffn::Dense(ffn) => ffn.inventory(inventory, &format!("{prefix}.ffn"))?,
                    Ffn::Routed(ffn) => ffn.inventory(inventory, &format!("{prefix}.ffn"))?,
                }
            }
        }
        if let Some(head) = &self.0.head {
            head.inventory(inventory, &format!("device.{}.head", head.device().id))?;
        }
        for (rank, rope) in self.0.rope.iter().enumerate() {
            rope.inventory(inventory, &format!("gpu.{rank}"))?;
        }
        Ok(())
    }

    /// Predictor weights share the target's admitted owners before publication.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_predictor(&self, programs: &'a Programs<'a>, checkpoint: &'a Checkpoint,
        cache: &CacheRank<'a>, stream: Rc<crate::shared::memory::device::Stream<'a>>,
        depth: usize, rows: usize, available: u64, reservations: &[u64]) -> Result<super::mtp::Runtime<'a>> {
        let rank = cache.rank();
        super::mtp::Runtime::load(&self.0.contract, self.0.rope.get(rank).context("Step-5 predictor rope rank")?.clone(),
            self.0.arenas.get(rank).context("Step-5 predictor arena rank")?, stream,
            programs, checkpoint, cache, depth, rows, available, reservations)
    }

    /// Loads the solver's onboarded routed layers whole on `device` (the entry
    /// GPU) from the installed `rtx-tp1` package, inside `budget` bytes.
    pub(super) fn with_onboarded(mut self, device: Device<'a>, catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        package: &std::path::Path, layers: &[usize], rows: usize, budget: usize,
        pushed: Option<crate::shared::experts::rtx::push::PushedExperts<'a>>) -> Result<Self> {
        if layers.is_empty() { return Ok(self); }
        use crate::shared::experts::rtx::{exl3::Exl3Tp2, RtxSelectionPolicy};
        let weights = match pushed {
            Some(pushed) => Exl3Tp2::pushed_whole_weights(device, catalog, package, layers.to_vec(), rows,
                budget, RtxSelectionPolicy::CanonicalDecode, pushed.exl3()?)?,
            None => Exl3Tp2::load_whole_weights(device, catalog, package, layers.to_vec(), rows, budget,
                RtxSelectionPolicy::CanonicalDecode)?,
        };
        self.0.onboarded = Some(RefCell::new(weights.execution()?));
        tracing::info!(layers = layers.len(), "Step-5 EXL3 routed layers onboarded on the entry RTX");
        Ok(self)
    }

    /// Loads the solver's onboarded routed layers as TP2 halves over both GPUs
    /// from the installed TP2 package (EXL3 `rtx-tp2`, or fp8moe `tp2`),
    /// inside each rank's TP2 arena peak.
    pub(super) fn with_onboarded_tp2(mut self, devices: [Device<'a>; 2], catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        package: &std::path::Path, layers: &[usize], rows: usize, budgets: [usize; 2],
        pushed: Option<[crate::shared::experts::rtx::push::PushedExperts<'a>; 2]>) -> Result<Self> {
        if layers.is_empty() { return Ok(self); }
        use crate::shared::experts::rtx::{exl3::Exl3Tp2, fp8moe::Fp8MoeTp2, RtxSelectionPolicy, Tp2Weights};
        self.0.onboarded_tp2 = Some(if catalog.exl3().is_some() {
            Tp2Weights::Exl3(match pushed {
                Some([first, second]) => Exl3Tp2::pushed_pair_weights(devices, catalog, cuteafd_core::ExpertGeometry::STEP5,
                    [package, package], layers.to_vec(), rows, budgets, RtxSelectionPolicy::CanonicalDecode, crate::shared::experts::exl3::execution::Exl3Prefill::A16,
                    [first.exl3()?, second.exl3()?])?,
                None => Exl3Tp2::load_pair_weights(devices, catalog, cuteafd_core::ExpertGeometry::STEP5,
                    [package, package], layers.to_vec(), rows, budgets, RtxSelectionPolicy::CanonicalDecode, crate::shared::experts::exl3::execution::Exl3Prefill::A16)?,
            })
        } else {
            let tensors = catalog.fp8().context("Step-5 FP8 expert tensors")?;
            Tp2Weights::Fp8(match pushed {
                Some([first, second]) => Fp8MoeTp2::pushed_pair(devices, tensors, package, layers.to_vec(), rows,
                    budgets, [first.fp8()?, second.fp8()?])?,
                None => Fp8MoeTp2::load_pair(devices, tensors, package, layers.to_vec(), rows, budgets)?,
            })
        });
        tracing::info!(layers = layers.len(), "Step-5 routed layers onboarded TP2 over both RTX");
        Ok(self)
    }
}

/// Two-RTX onboarded routed layers: the shared pair (routes, and for a
/// whole-owned layer its input rows, published by the router's rank), each
/// rank's routed partial, the peer's partial as received and the route
/// broadcast scratch. EXL3 sums F32 partials, rounding once to BF16 into the
/// routed plane as a Spark reply does; fp8moe halves exchange BF16 partials
/// (as GLM Flash FP8). The native join then adds the shared expert.
struct Tp2Onboard<'a> {
    pair: crate::shared::experts::rtx::pair::Pair<'a>,
    partial: [Allocation<'a>; 2],
    /// The peer's partial: head-split layers, and a whole layer's owner.
    incoming: [Allocation<'a>; 2],
    owner_incoming: [Allocation<'a>; 2],
    scratch: [Allocation<'a>; 2],
    broadcast_logged: Vec<Cell<bool>>,
}

/// One lane's TP2 scratch: packed routes (ids, then weights) and the input rows.
struct ScratchLayout { ids: usize, weights: usize, input: usize }
fn scratch_layout(unit: usize) -> ScratchLayout {
    let packed = crate::shared::experts::rtx::pair::PackedRoutes::new(unit, 8);
    ScratchLayout { ids: 0, weights: packed.weights, input: packed.bytes }
}

impl<'a> Tp2Onboard<'a> {
    /// #2544: resolve both ranks' lazy backend capacities and combine first use
    /// at startup, before any peer wait exists, on each rank's lane stream.
    /// Lane 0's admitted scratch holds valid maximum-row routes and zero input
    /// rows; its partial plane takes the discarded output. Passes the same null
    /// shared half as `tp2_ffn` (Step-5 adds its shared expert in `finish_ffn`),
    /// so startup exercises the real step combine path (#947).
    fn prime(&self, devices: &[Device<'a>], unit: usize, layout: &ScratchLayout) -> Result<()> {
        use crate::shared::experts::rtx::{ExpertInput, Routes, SharedHalf};
        let ids = (0..unit * 8).map(|i| u32::try_from(i % super::routed::EXPERTS).map(u32::to_le_bytes))
            .collect::<Result<Vec<_>, _>>()?.concat();
        for rank in 0..2 {
            let device = devices[rank];
            let scratch = self.scratch[rank].buffer;
            let at = |offset: usize| scratch.ptr.cast::<u8>().wrapping_add(offset).cast::<c_void>();
            device.run(|| {
                device.library.cuda_zero_bytes(scratch, scratch.bytes)?;
                device.library.copy_h2d(CuteafdDeviceBuffer { ptr: at(layout.ids), bytes: ids.len(), ..scratch }, &ids)
            })?;
            let input = if self.pair.uses_fp8_input() { ExpertInput::Fp8K32(at(layout.input)) }
                else { ExpertInput::Bf16(at(layout.input)) };
            // SAFETY: initialized maximum-row routes/input in this rank's admitted
            // scratch and a disjoint partial output, all live on the drained
            // startup stream with no peer wait queued.
            unsafe { self.pair.prime(rank, input, Routes { ids: at(layout.ids), weights: at(layout.weights) }, unit,
                SharedHalf::Bf16(std::ptr::null()), self.partial[rank].buffer.ptr)?; }
        }
        Ok(())
    }
}

impl<'e, 'a> MainExecution<'e, 'a> {
    #[allow(clippy::too_many_arguments)]
    fn bind(checkpoint: &'a Checkpoint, ownership: ExecutionOwnership, native: NativeOwners<'a>,
        caches: Vec<&'e RefCell<CacheRank<'a>>>, stages: Vec<&'e Staging<'a>>, rows: usize,
        transport: Option<DeviceOwner<'a, SparkLink<'a>>>, count: usize,
        placement_version: u64) -> Result<Self> {
        let contract = &native.contract;
        let devices: Vec<_> = caches.iter().map(|cache| cache.borrow().stream.device).collect();
        let exchange = if ownership.ranks() == 2 {
            let native_ranks = std::array::from_fn(|rank| RankDevice { device: devices[rank].id,
                stream: stages[rank].stream.raw });
            // Peer partials and replications complete inside one unit's hook.
            let unit = usize::try_from(ownership.execution().spec().rows)?;
            let peer = devices[0].run(|| PeerExchange::new_abortable(devices[0].library, native_ranks, 8, unit * H * 4, decode_peer_bytes(rows)))?;
            // One hop lane per prefill unit slot (spec lanes = waves in flight).
            let mut hops = devices[0].run(|| HopLink::new(devices[0].library, native_ranks,
                ownership.execution().hops(), ownership.execution().spec(),
                rows.min(64) * ownership.execution().spec().row_bytes as usize))?;
            hops.attach_abort([peer.abort_word(0)?.context("Step-5 lead abort")?,
                peer.abort_word(1)?.context("Step-5 peer abort")?])?;
            hops.validate_binding(ownership.execution(), &peer)?;
            Exchange::Pair { peer, hops }
        } else {
            ensure!(ownership.execution().hops().is_empty(), "Step-5 local execution cannot own peer hops");
            Exchange::Local(Cell::new(TerminalState::Active))
        };
        let ranks = &native.ranks;
        let mut inventory = Vec::new();
        for layer in 0..count {
            let mut state = Inventory { weights: Vec::new(), kv: Vec::new(),
                indexer: contract.layers[layer].sliding.is_none().then(Vec::new),
                compressor: contract.layers[layer].sliding.is_none().then(Vec::new) };
            for rank in 0..ownership.ranks() {
                if let Some(local) = &ranks[rank][layer] {
                    match &local.attention {
                        Attention::Sliding(owner) => owner.validate_live_weights(devices[rank])?,
                        Attention::Sparse(owner) => owner.validate_live_weights(devices[rank])?,
                    }
                    match &local.ffn {
                        Ffn::Dense(owner) => owner.validate_live_weights(devices[rank])?,
                        Ffn::Routed(owner) => owner.validate_live_weights(devices[rank])?,
                    }
                    state.weights.push(rank as u8);
                }
                let cache = caches[rank].borrow();
                let layout = &cache.layout().ranks[rank];
                if let Some(ring) = layout.sliding.iter().find(|ring| ring.layer == layer && !ring.mtp) {
                    let key = cache.request_component(ring.key, 0)?;
                    let value = cache.request_component(ring.value, 0)?;
                    ensure!(!key.ptr.is_null() && !value.ptr.is_null() && key.bytes > 0 && value.bytes > 0,
                        "Step-5 live SWA state missing");
                    state.kv.push(rank as u8);
                }
                if let Some(region) = layout.regions.iter().find(|region| region.layer == layer) {
                    let (key, value) = cache.csa_planes(layer)?;
                    ensure!(!key.ptr.is_null() && !value.ptr.is_null() && key.bytes > 0 && value.bytes > 0,
                        "Step-5 live CSA pages missing");
                    state.kv.push(rank as u8);
                    let summary = cache.request_component(region.summaries.context("Step-5 CSA summary owner")?, 0)?;
                    ensure!(!summary.ptr.is_null() && summary.bytes > 0, "Step-5 live indexer state missing");
                    state.indexer.as_mut().context("Step-5 unexpected indexer")?.push(rank as u8);
                    ensure!(stages[rank].owns_compressor(&cache, layer), "Step-5 live compressor missing");
                    state.compressor.as_mut().context("Step-5 unexpected compressor")?.push(rank as u8);
                }
            }
            for owners in [Some(state.weights.as_slice()), Some(state.kv.as_slice()),
                state.indexer.as_deref(), state.compressor.as_deref()].into_iter().flatten() {
                ownership.execution().validate_state_owners(layer, owners)?;
            }
            inventory.push(state);
        }
        let entry = usize::from(ownership.execution().spec().entry_gpu);
        if let Some(link) = &transport {
            ensure!(link.device.id == devices[entry].id, "Step-5 main intake must be on the entry GPU");
            link.installed_grouping()?;
        }
        let routed_reply = Allocation::new(devices[entry], rows * H * 2, Tag::transport("step5/routed-reply"))?;
        let mut native = native;
        let tp2 = match native.onboarded_tp2.take() {
            None => None,
            Some(weights) => {
                use crate::shared::experts::rtx::{pair::Pair, ExchangeDtype, RtxExpertLayer};
                ensure!(ownership.ranks() == 2, "Step-5 TP2 onboarding needs two ranks");
                let spec = ownership.execution().spec();
                let (unit, lanes) = (usize::try_from(spec.rows)?, usize::try_from(spec.lanes)?);
                use cuteafd_loader_step5::{plan::families::step5::admission::tp2_exchange_requests, plan::families::step5::admission::Tp2Exchange};
                let kind = match &weights {
                    crate::shared::experts::rtx::Tp2Weights::Exl3(_) => Tp2Exchange::Exl3,
                    crate::shared::experts::rtx::Tp2Weights::Fp8(_) => Tp2Exchange::Fp8,
                    _ => anyhow::bail!("Step-5 TP2 onboarding runs EXL3 or fp8moe halves"),
                };
                let ranks: [Box<dyn RtxExpertLayer + 'a>; 2] = weights.execution()?;
                ensure!(ranks[0].layers() == ownership.onboarded_layers(), "Step-5 TP2 layers differ from the solved homes");
                let exchange_dtype = ExchangeDtype::Bf16;
                let streams = std::array::from_fn(|rank| RankDevice { device: devices[rank].id, stream: stages[rank].stream.raw });
                let pair = devices[0].run(|| Pair::new_with_wire(devices[0].library, streams, ranks, H, 8, unit, rows.min(64), lanes,
                    exchange_dtype, true))?;
                let plane = |rank: usize, bytes: usize, tag: Tag| {
                    Allocation::new(devices[rank], bytes.max(256), tag)
                };
                let section = unit * 8 * 4;
                let routes = (section.next_multiple_of(16) + section).next_multiple_of(16);
                let scratch = routes + unit * kind.input_row_bytes(H);
                let partial = lanes * unit * H * kind.partial_bytes();
                let onboard = Tp2Onboard {
                    pair,
                    partial: [plane(0, partial, Tag::transport("step5/tp2-partial"))?,
                        plane(1, partial, Tag::transport("step5/tp2-partial"))?],
                    incoming: [plane(0, partial, Tag::transport("step5/tp2-incoming"))?,
                        plane(1, partial, Tag::transport("step5/tp2-incoming"))?],
                    owner_incoming: [plane(0, partial, Tag::transport("step5/tp2-owner-incoming"))?,
                        plane(1, partial, Tag::transport("step5/tp2-owner-incoming"))?],
                    scratch: [plane(0, lanes * scratch, Tag::workspace("step5/tp2-scratch"))?,
                        plane(1, lanes * scratch, Tag::workspace("step5/tp2-scratch"))?],
                    broadcast_logged: (0..count).map(|_| Cell::new(false)).collect(),
                };
                onboard.prime(&devices, unit, &scratch_layout(unit))?;
                let mut expected = tp2_exchange_requests(unit, lanes, kind)?;
                if cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics() {
                    expected.push(cuteafd_loader_placement::serving_capacity::PeerStorageLayout::new(
                        2 * lanes, scratch, true)?.progress_bytes as u64);
                }
                expected.sort_unstable();
                let retained = onboard.pair.routes.allocation_buffers();
                for rank in 0..2 {
                    let planes = [&onboard.partial[rank], &onboard.incoming[rank], &onboard.owner_incoming[rank],
                        &onboard.scratch[rank]];
                    let mut requests = planes.iter().map(|a| a.buffer.bytes as u64)
                        .chain(retained.iter().filter(|(owner, _, _)| *owner == rank)
                            .map(|(_, _, buffer)| buffer.bytes as u64)).collect::<Vec<_>>();
                    requests.sort_unstable();
                    ensure!(requests == expected, "Step-5 TP2 exchange requests differ from admission: {requests:?} != {expected:?}");
                }
                Some(onboard)
            }
        };
        let execution = Self { graphs: (0..devices.len()).map(|_| super::graphs::Graphs::new()).collect(),
            graph_enabled: Cell::new(false), graph_cycles: RefCell::new(None), checkpoint, ownership, native, caches, stages, exchange,
            sequence: RefCell::new(HeadSequence::new(0)?), pending_wave: RefCell::new(std::collections::VecDeque::new()), transport: RefCell::new(transport), routed_reply, tp2, rows, inventory, requests: Cell::new(0), placement_version,
            terminal_output: Cell::new(None), poison_scratch: Cell::new(false),
            diagnostic_outputs: RefCell::new(std::collections::BTreeMap::new()) };
        if count == 92 { execution.validate_replications()?; }
        Ok(execution)
    }

    fn device(&self, rank: usize) -> Result<Device<'a>> {
        Ok(self.caches.get(rank).context("Step-5 device outside admitted ranks")?.borrow().stream.device)
    }
    fn layer(&self, rank: usize, layer: usize) -> Result<&Layer<'a>> {
        self.native.ranks.get(rank).and_then(|layers| layers.get(layer)).and_then(Option::as_ref)
            .context("Step-5 missing live layer owner")
    }
    fn drain_compute(&self) -> Result<()> {
        match &self.exchange {
            Exchange::Pair { peer, .. } => peer.drain_compute(),
            Exchange::Local(state) => {
                ensure!(state.get() == TerminalState::Aborting, "Step-5 local drain requires terminal state");
                collect_lane_results(self.stages.iter().map(|stage| stage.stream.drain()))
            }
        }
    }
    fn output(&self, layer: usize) -> Result<(Device<'a>, CuteafdDeviceBuffer)> {
        let rank = match self.ownership.execution().mode(layer)? {
            LayerMode::Whole { gpu, .. } => gpu as usize, LayerMode::HeadSplit => 0,
            LayerMode::ContextSplit => anyhow::bail!("Step-5 context output unsupported"),
        };
        Ok((self.device(rank)?, self.layer(rank, layer)?.output()))
    }
    pub(super) fn head(&self) -> Result<&super::head::TargetHeadOwner<'a>> {
        self.native.head.as_ref().context("Step-5 final head not loaded for this diagnostic")
    }
    pub(super) fn diagnostic_layer0(&self, rank: usize) -> Result<(&SwaLayer<'a>, &DenseFfn<'a>)> {
        let layer = self.layer(rank, 0)?;
        let (Attention::Sliding(attention), Ffn::Dense(ffn)) = (&layer.attention, &layer.ffn)
            else { anyhow::bail!("Step-5 layer zero diagnostic ownership"); };
        Ok((attention, ffn))
    }

    pub(super) fn enqueue_layer0<'s, E: CopyEngine>(&'s self, step: &mut Step<'s, 'a, E>,
        input: &'s Allocation<'a>, directory: &'s std::path::Path) -> Result<()> {
        ensure!(self.ownership.ranks() == 2 && self.native.ranks.iter().all(|layers| layers.len() == 1), "layer-zero diagnostic must load only layer zero");
        step.validate_binding(&self.caches, &self.stages, self.rows)?;
        pair::submit_scoped(|| self.exchange.require_live(), || self.shutdown(), |scope| {
            step.in_submission(scope, |step| {
                step.compose(0, input, |_, _| Ok(()))?;
                attention::replicate_terminal(self.exchange.peer()?, input.buffer, self.layer(1, 0)?.input(), step.rows() * H * 4)?;
                let mut binding = Bindings { execution: self, step, scope,
                    current: vec![None, Some(self.layer(1, 0)?.input())],
                    pending_finish: vec![None; self.ownership.ranks()],
                    ffn_prefused: vec![None; self.ownership.ranks()],
                    input: input.buffer,
                    kind: ExpertV2SourceKind::Benchmark, layer: 0, diagnostic: Some(directory), units: false, lane: 0 };
                binding.heads(0)?;
                binding.ffn(0, None)?;
                for stage in &self.stages { stage.stream.drain()?; }
                Ok(())
            })
        })
    }

    /// Whole steps and replication checks address the live FFN planes from
    /// row zero; a previous prefill's last unit must not stay selected.
    fn reset_units(&self) -> Result<()> {
        for layers in &self.native.ranks {
            for layer in layers.iter().flatten() {
                match &layer.ffn {
                    Ffn::Dense(ffn) => ffn.select_unit(0, 1)?,
                    Ffn::Routed(ffn) => ffn.select_unit(0, 1)?,
                }
            }
        }
        Ok(())
    }

    fn validate_replications(&self) -> Result<()> {
        self.reset_units()?;
        let mut copies = self.ownership.routed_replications()?;
        for (layer, copy) in copies.iter_mut().enumerate() {
            if let Some(copy) = copy {
                let Ffn::Routed(destination) = &self.layer(1 - copy.source as usize, layer)?.ffn else { anyhow::bail!("Step-5 routed receive executor"); };
                let (source, destination) = (self.routed_reply.buffer, destination.routed_output());
                ensure!(!source.ptr.is_null() && !destination.ptr.is_null()
                    && source.bytes >= self.rows * H * 2 && destination.bytes >= self.rows * H * 2
                    && source.device_id == self.device(copy.source as usize)?.id
                    && destination.device_id == self.device(1 - copy.source as usize)?.id,
                    "Step-5 routed replication live storage/device");
                copy.storage = destination.ptr as usize;
            }
        }
        self.ownership.execution().validate_routed_replications(&copies)?;
        Ok(())
    }

    /// Both peer exchanges this execution queues waits on.
    fn require_live(&self) -> Result<()> {
        self.exchange.require_live()?;
        if let Exchange::Pair { peer, .. } = &self.exchange { peer.require_live()?; }
        if let Some(tp2) = &self.tp2 { tp2.pair.routes.require_live()?; }
        Ok(())
    }

    fn shutdown(&self) -> Result<()> {
        if self.exchange.terminal_state() == TerminalState::Drained { return Ok(()); }
        let result = pair::teardown(&mut pair::Teardown {
            abort: || {
                // The TP2 route exchange first: its waits block the same lane streams.
                let routes = self.tp2.as_ref().map_or(Ok(()), |tp2| tp2.pair.routes.publish_abort());
                let exchange = self.exchange.publish_abort();
                routes.and(exchange)
            },
            ranks: || {
                if let Some(tp2) = &self.tp2 { tp2.pair.routes.drain_compute()?; }
                self.drain_compute()
            },
            links: || self.with_transport(|link| link.terminal_quiesce()),
            copies: || self.with_transport(|link| { link.terminal_drain_copies()?; link.terminal_release() }),
            graphs: || {
                for bank in &self.graphs { bank.clear_drained(); }
                Ok(())
            },
            finish: |drained| {
                self.exchange.finish_terminal(drained);
                if !drained { self.caches[0].borrow().stream.device.library.quarantine_module_after_failed_drain(); }
            },
        });
        crate::shared::decode_graph::fatal_drain(result, "Step-5 pipeline terminal owners");
        Ok(())
    }

    fn with_transport(&self, work: impl FnOnce(&mut SparkLink<'a>) -> Result<()>) -> Result<()> {
        if let Some(link) = self.transport.borrow_mut().as_mut() {
            let device = link.device;
            device.run(|| work(link.get_mut()))?;
        }
        Ok(())
    }
}
impl Drop for MainExecution<'_, '_> {
    fn drop(&mut self) { if let Err(error) = self.shutdown() {
        tracing::error!(%error, "Step-5 native pipeline teardown retained queued owners");
    }}
}

// Attempt every owner in a phase, even if an earlier owner fails. In particular,
// every abort publication precedes the first compute drain across all ranks.
pub(super) fn collect_lane_results(results: impl IntoIterator<Item = Result<()>>) -> Result<()> {
    let failures: Vec<_> = results.into_iter().filter_map(Result::err)
        .map(|error| format!("{error:#}")).collect();
    ensure!(failures.is_empty(), "Step-5 rank owners: {}", failures.join("; "));
    Ok(())
}

struct GraphEnableRestore<'a> { enabled: &'a Cell<bool>, previous: bool }
impl<'a> GraphEnableRestore<'a> {
    fn disable(enabled: &'a Cell<bool>) -> Self { Self { enabled, previous: enabled.replace(false) } }
}
impl Drop for GraphEnableRestore<'_> {
    fn drop(&mut self) { self.enabled.set(self.previous); }
}

impl<'e, 'a> Execution<'e, 'a> {

    /// Attaches the section banks and resolves `--decode-graph-buckets` through
    /// the shared switch; returns the bucketed decode width when active.
    pub(super) fn configure_graphs(&mut self, enabled: bool, buckets: crate::shared::decode_graph::DecodeGraphBuckets,
        layout: Option<cuteafd_loader_step5::serving_capacity::step5_graphs::Step5GraphLayout>) -> Result<Option<usize>> {
        let width = super::live_rows::decode_rows(self.main.rows);
        let bucketed = self.resolve_buckets(buckets, enabled, width)?.then_some(width);
        if enabled {
            let ranks = self.main.graphs.len();
            for rank in 0..ranks {
                let device = self.main.device(rank)?;
                let mut thresholds = Vec::new();
                if let Some(layers) = self.main.native.ranks.get(rank) {
                    for layer in layers.iter().flatten() {
                        thresholds.extend(layer.decode_route_thresholds(self.main.rows)?);
                    }
                }
                thresholds.sort_unstable();
                thresholds.dedup();
                let live = match bucketed {
                    Some(width) => Some((width, self.main.stages.get(rank).context("Step-5 bucketed rank staging")?.live_header()?)),
                    None => None,
                };
                self.main.graphs[rank].attach(device.library, device.id, rank, ranks, layout, self.main.rows, &thresholds, live)?;
            }
        }
        for stage in &self.main.stages { stage.upload_live_rows(bucketed); }
        if enabled {
            let streams = self.main.stages.iter().map(|stage| (stage.stream.device.id, stage.stream.raw)).collect::<Vec<_>>();
            *self.main.graph_cycles.borrow_mut() = Some(crate::shared::decode_graph::device::EventCycles::new(self.main.device(0)?.library, &streams)?);
        }
        self.main.graph_enabled.set(enabled);
        Ok(bucketed)
    }

    /// The shared resolver over this execution's requirements: every section
    /// owner's `*_live` twins and native live routes, the live router symbol,
    /// and every native and program route edge registered as a threshold.
    fn resolve_buckets(&self, requested: crate::shared::decode_graph::DecodeGraphBuckets, enabled: bool,
        width: usize) -> Result<bool> {
        let layers = || self.main.native.ranks.iter().flat_map(|layers| layers.iter().flatten());
        let mut native = Vec::new();
        let mut missing = Vec::new();
        let mut programs = Vec::new();
        for layer in layers() {
            native.extend(layer.decode_route_thresholds(width)?);
            layer.live_audit(width, &mut missing, &mut programs);
        }
        for edges in [&mut native, &mut programs] { edges.sort_unstable(); edges.dedup(); }
        let thresholds = super::live_rows::thresholds(&native, &programs);
        let library = self.main.device(0)?.library;
        let ranks = self.main.graphs.len();
        let staged = self.main.stages.len();
        super::live_rows::resolve(requested, super::live_rows::QUALIFIED, enabled, width, || {
            let mut ineligible = Vec::new();
            if staged < ranks { ineligible.push(format!("{staged} staging lanes for {ranks} ranks")); }
            if layers().next().is_none() { ineligible.push("no bound target layers".into()); }
            missing.extend(super::live_rows::missing_abi(library));
            missing.sort_unstable();
            missing.dedup();
            crate::shared::decode_graph::LiveDecodeRequirements::checked(ineligible, missing)
        }, &thresholds)
    }

    /// The bucketed decode width, when zero-waste section graphs are active.
    pub(super) fn graph_buckets(&self) -> Option<usize> { self.main.graphs.first().and_then(|bank| bank.bucketed()) }

    /// The graph row key every rank's bank derives for `rows` (`Graphs::graph_key`).
    pub(super) fn graph_rows(&self, rows: usize) -> usize {
        self.main.graphs.first().map_or(rows, |bank| bank.graph_rows(rows))
    }

    pub(super) fn graph_capture_ready_per_rank(&self, rows: usize) -> Result<Vec<(i32, bool)>> {
        self.main.graphs.iter().enumerate()
            .map(|(rank, bank)| Ok((self.main.device(rank)?.id, bank.capture_ready(rows))))
            .collect()
    }

    /// Diagnostic-only inventory, inspected after all rank streams have completed.
    pub(super) fn retained_graph_rows(&self, rows: usize) -> Result<Vec<(i32, usize)>> {
        self.main.graphs.iter().enumerate().map(|(rank, bank)|
            Ok((self.main.device(rank)?.id, bank.retained_rows(rows)))).collect()
    }

    pub(super) fn warming_graphs<T>(&self, work: impl FnOnce() -> Result<T>) -> Result<T> {
        struct Restore<'s, 'a>(&'s [super::graphs::Graphs<'a>]);
        impl Drop for Restore<'_, '_> {
            fn drop(&mut self) { for bank in self.0 { bank.warming(false); } }
        }
        for bank in &self.main.graphs { bank.warming(true); }
        let _restore = Restore(&self.main.graphs);
        work()
    }

    pub(super) fn observe_graph_startup(&self) -> Result<()> {
        collect_lane_results(self.main.stages.iter().map(|stage| stage.stream.drain()))?;
        for rank in 0..self.main.graphs.len() {
            let device = self.main.device(rank)?;
            crate::shared::decode_graph::device::observe_device(device.library, device.id)?;
        }
        Ok(())
    }

    pub(super) fn without_graphs<T>(&self, work: impl FnOnce() -> Result<T>) -> Result<T> {
        let _restore = GraphEnableRestore::disable(&self.main.graph_enabled);
        work()
    }

    fn graph_cycle(&self, kind: ExpertV2SourceKind) {
        use crate::shared::decode_graph::device::Cycle;
        let cycle = match kind {
            ExpertV2SourceKind::Decode => Cycle::Decode,
            ExpertV2SourceKind::MtpVerify => Cycle::Verify,
            ExpertV2SourceKind::Prefill => Cycle::Prefill,
            ExpertV2SourceKind::Benchmark => Cycle::Other,
        };
        for bank in &self.main.graphs { bank.cycle(cycle); }
    }

    fn begin_graph_cycle(&self) -> Result<()> {
        if !self.main.graph_enabled.get() { return Ok(()) }
        if let Some(cycles) = self.main.graph_cycles.borrow_mut().as_mut() {
            // SAFETY: all graph operands are persistent staging/engine owners.
            unsafe { cycles.begin_persistent(|visit| { for bank in &self.main.graphs { bank.visit(visit)?; } Ok(()) })?; }
        }
        Ok(())
    }

    fn graph_completed(&self) -> Result<()> {
        if !self.main.graph_enabled.get() { return Ok(()) }
        let mut cycles = self.main.graph_cycles.borrow_mut();
        let Some(cycles) = cycles.as_mut() else { return Ok(()) };
        for bank in &self.main.graphs { bank.tick(); }
        // SAFETY: all rank submissions are queued.
        unsafe { cycles.complete()?; }
        if self.main.graphs.iter().any(|bank| bank.first_touch_pending() || bank.is_warming()) {
            // Startup/prewarm and lazy module initialization require a settled baseline.
            let wait = std::time::Instant::now();
            collect_lane_results(self.main.stages.iter().map(|stage| stage.stream.drain()))?;
            cycles.record_drain(wait.elapsed());
            self.main.require_live()?;
            cycles.poll()?;
            for bank in &self.main.graphs { bank.observed(); }
        }
        Ok(())
    }

    /// Drain every rank stream and settle recorded graph-cycle completion events so
    /// offline diagnostics (`step5-golden --graph-oracle`) observe settled `captures`
    /// and `charged` counters immediately after a capture or replay arm.
    pub(super) fn settle_graph_cycles(&self) -> Result<()> {
        if !self.main.graph_enabled.get() { return Ok(()); }
        collect_lane_results(self.main.stages.iter().map(|stage| stage.stream.drain()))?;
        self.main.require_live()?;
        if let Some(cycles) = self.main.graph_cycles.borrow_mut().as_mut() {
            cycles.poll()?;
        }
        Ok(())
    }

    pub(super) fn validate_caches(&self, caches: &[&RefCell<CacheRank<'a>>], rows: usize) -> Result<()> {
        let owner = &self.main;
        ensure!(owner.rows == rows && caches.len() == owner.caches.len()
            && caches.iter().zip(&owner.caches).all(|(left, right)| std::ptr::eq(*left, *right)),
            "Step-5 backend cache owners differ from execution");
        Ok(())
    }
    pub(super) fn terminal_output(&self) -> Result<(Device<'a>, CuteafdDeviceBuffer)> {
        let rank = self.main.ownership.execution().spec().head_gpu as usize;
        Ok((self.main.device(rank)?, self.main.terminal_output.take().context("Step-5 terminal wave absent")?))
    }
    pub(super) fn require_live(&self) -> Result<()> {
        self.main.require_live()?;
        ensure!(self.main.caches.iter().all(|cache| !cache.borrow().poisoned.get()), "Step-5 poisoned cache");
        Ok(())
    }
    pub(super) fn packed_row_cap(&self, rows: usize) -> Result<usize> {
        let transport = self.main.transport.borrow();
        let reports = transport.as_ref().context("Step-5 main transport missing")?.installed_grouping()?;
        let inputs = spark_packing_inputs(&self.main.ownership, |layer| -> Result<_> {
            let owner = owner_of(&self.main, layer)?.unwrap_or(0);
            let Ffn::Routed(ffn) = &self.main.layer(owner, layer)?.ffn else {
                anyhow::bail!("Step-5 routed layer missing from packing admission");
            };
            Ok(ffn.wire_dtype() == ExpertV2Dtype::Bf16)
        })?;
        Ok(packed_route_cap(rows, &reports, &inputs))
    }
    pub(super) fn poison_scratch_between_layers(&self) { self.main.poison_scratch.set(true); }
    pub(super) fn retain_diagnostic_outputs(&self, layers: &[usize]) -> Result<()> {
        ensure!(layers.iter().all(|&layer| layer < self.main.inventory.len()), "Step-5 diagnostic layer outside loaded target");
        *self.main.diagnostic_outputs.borrow_mut() = layers.iter().map(|&layer| (layer, Vec::new())).collect();
        Ok(())
    }
    pub(super) fn diagnostic_output(&self, layer: usize) -> Result<Vec<f32>> {
        let outputs = self.main.diagnostic_outputs.borrow();
        let bytes = outputs.get(&layer).filter(|bytes| !bytes.is_empty())
            .context("Step-5 diagnostic residual was not retained before scratch reuse")?;
        Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
    }
    pub(super) fn stages(&self) -> Vec<&'e Staging<'a>> { self.main.stages.clone() }
    pub(super) fn ownership(&self) -> &ExecutionOwnership { &self.main.ownership }
    pub(super) fn head(&self) -> Result<&super::head::TargetHeadOwner<'a>> { self.main.head() }
    pub(super) fn diagnostic_layer0(&self, rank: usize) -> Result<(&SwaLayer<'a>, &DenseFfn<'a>)> { self.main.diagnostic_layer0(rank) }
    pub(super) fn enqueue_layer0<'s, E: CopyEngine>(&'s self, step: &mut Step<'s, 'a, E>,
        input: &'s Allocation<'a>, directory: &'s std::path::Path) -> Result<()> { self.main.enqueue_layer0(step, input, directory) }
    pub fn enqueue<'s, E: CopyEngine>(&'s self, step: &mut Step<'s, 'a, E>,
        input: &'s Allocation<'a>, kind: ExpertV2SourceKind) -> Result<()> {
        let main = &self.main;
        self.graph_cycle(kind);
        main.terminal_output.set(None);
        step.validate_binding(&main.caches, &main.stages, main.rows)?;
        if let Exchange::Pair { peer, hops } = &main.exchange {
            hops.validate_binding(main.ownership.execution(), peer)?;
            hops.validate_dispatch(0, false)?;
        }
        main.validate_replications()?;
        ensure!(!input.buffer.ptr.is_null()
            && input.buffer.device_id == main.device(main.ownership.execution().spec().entry_gpu as usize)?.id
            && input.buffer.bytes >= step.rows() * H * 4, "Step-5 live input allocation");
        pair::submit_scoped(|| main.require_live(), || main.shutdown(), |scope| step.in_submission(scope, |step| {
            self.begin_graph_cycle()?;
            step.compose(main.ownership.execution().spec().entry_gpu as usize, input, |_, _| Ok(()))?;
            let mut binding = Bindings { execution: main, step, scope, current: vec![None; main.ownership.ranks()],
                pending_finish: vec![None; main.ownership.ranks()],
                ffn_prefused: vec![None; main.ownership.ranks()],
                input: input.buffer, kind, layer: 0, diagnostic: None, units: false, lane: 0 };
            let rows = binding.step.rows();
            attention::layer_pipeline_with(scope, main.ownership.execution(), &main.exchange,
                LaneOrder::Independent, &[rows], std::slice::from_mut(&mut binding))?;
            ensure!(binding.pending_finish.iter().all(Option::is_none)
                && binding.ffn_prefused.iter().all(Option::is_none),
                "Step-5 pipeline ended with unconsumed deferred graph sections");
            let head = main.ownership.execution().spec().head_gpu as usize;
            let output = binding.current[head].context("Step-5 pipeline omitted terminal head output")?;
            ensure!(output.device_id == main.device(head)?.id, "Step-5 terminal output rank mismatch");
            self.graph_completed()?;
            main.terminal_output.set(Some(output));
            Ok(())
        }))
    }
}

impl<'e, 'a> Execution<'e, 'a> {
    /// The main Spark link at rest, between steps (#762: depth transitions).
    pub(super) fn with_link<T>(&self, work: impl FnOnce(&mut SparkLink<'a>) -> Result<T>) -> Result<Option<T>> {
        let mut result = None;
        self.main.with_transport(|link| { result = Some(work(link)?); Ok(()) })?;
        Ok(result)
    }

    /// One sequence's prefill as row units on the single lane and Spark link
    /// (PLAN "Prefill contract"): up to `waves` units' Spark waves in flight.
    /// The terminal residual of every unit lands in its rows of `input`.
    pub fn enqueue_units<'s, E: CopyEngine>(&'s self, step: &mut Step<'s, 'a, E>,
        input: &'s Allocation<'a>, kind: ExpertV2SourceKind, units: &[crate::shared::prefill_pipeline::Unit],
        waves: usize) -> Result<()> {
        self.graph_cycle(kind);
        let main = &self.main;
        main.terminal_output.set(None);
        step.validate_binding(&main.caches, &main.stages, main.rows)?;
        if let Exchange::Pair { peer, hops } = &main.exchange {
            hops.validate_binding(main.ownership.execution(), peer)?;
        }
        main.validate_replications()?;
        let spec = main.ownership.execution().spec();
        let (entry, head) = (usize::from(spec.entry_gpu), usize::from(spec.head_gpu));
        ensure!(entry == head, "Step-5 prefill units collect terminal rows on the entry GPU");
        ensure!(waves as u64 <= spec.lanes && units.iter().all(|unit| unit.slot < waves && unit.sequence == 0
            && unit.layers == (0..main.inventory.len())), "Step-5 prefill units outside admitted lanes/layers");
        ensure!(input.buffer.device_id == main.device(entry)?.id && input.buffer.bytes >= step.rows() * H * 4,
            "Step-5 live input allocation");
        step.set_units(units.iter().map(|unit| unit.rows.clone()).collect())?;
        tracing::info!(rows = step.rows(), units = units.len(), waves,
            sizes = ?units.iter().map(|unit| unit.rows.len()).collect::<Vec<_>>(), "Step-5 prefill units");
        pair::submit_scoped(|| main.require_live(), || main.shutdown(), |scope| step.in_submission(scope, |step| {
            step.compose(entry, input, |_, _| Ok(()))?;
            // Routed waves build, post and land on the main link's exchange
            // worker while this thread queues GPU work.
            let binding = Bindings { execution: main, step, scope, current: vec![None; main.ownership.ranks()],
                pending_finish: vec![None; main.ownership.ranks()],
                ffn_prefused: vec![None; main.ownership.ranks()],
                input: input.buffer, kind, layer: 0, diagnostic: None, units: true, lane: 0 };
            let mut hooks = UnitHooks { binding, span: input.buffer,
                current: units.iter().map(|_| vec![None; main.ownership.ranks()]).collect(),
                consumed: vec![vec![0; main.ownership.execution().hops().len()]; units.len()] };
            crate::shared::prefill_pipeline::run_prefill_units(&mut hooks, units, waves)?;
            ensure!(hooks.consumed.iter().flatten().all(|&count| count == 1), "Step-5 unit hop inventory");
            ensure!(main.pending_wave.borrow().is_empty(), "Step-5 prefill ended with Spark waves outstanding");
            hooks.binding.step.finish_units();
            main.reset_units()?;
            main.terminal_output.set(Some(input.buffer));
            // The head runs on the same stream. Step publication or abandonment
            // waits on every rank before releasing the staging and cache owners.
            Ok(())
        }))
    }
}

/// Each unit owns its rows of the step input, the live FFN planes and the
/// entry routed reply, plus one hop lane and one Spark return slot. Its
/// residual pointer per rank is kept here between hooks. Attention and FFN
/// scratch are hook-local and rewritten inside each hook.
struct UnitHooks<'s, 'b, 'e, 'a, 'g, E: CopyEngine> {
    binding: Bindings<'s, 'b, 'e, 'a, 'g, E>,
    span: CuteafdDeviceBuffer,
    current: Vec<Vec<Option<CuteafdDeviceBuffer>>>,
    consumed: Vec<Vec<usize>>,
}

impl<E: CopyEngine> UnitHooks<'_, '_, '_, '_, '_, E> {
    fn select(&mut self, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        self.binding.step.select_unit(unit.index)?;
        self.binding.lane = unit.slot;
        let offset = unit.rows.start * H * 4;
        self.binding.input = CuteafdDeviceBuffer { ptr: self.span.ptr.wrapping_byte_add(offset),
            bytes: self.span.bytes - offset, ..self.span };
        self.binding.current = std::mem::take(&mut self.current[unit.index]);
        Ok(())
    }
    fn release(&mut self, unit: &crate::shared::prefill_pipeline::Unit) {
        self.current[unit.index] = std::mem::take(&mut self.binding.current);
    }
}

impl<E: CopyEngine> crate::shared::prefill_pipeline::PrefillHooks for UnitHooks<'_, '_, '_, '_, '_, E> {
    type Ticket = Option<usize>;
    fn route(&self, layer: usize) -> crate::shared::prefill_pipeline::FfnRoute {
        let routed = (0..self.binding.execution.ownership.ranks()).any(|rank|
            self.binding.execution.ownership.layer(layer, rank).is_ok_and(|local| local.routed_wave));
        if routed { crate::shared::prefill_pipeline::FfnRoute::Spark } else { crate::shared::prefill_pipeline::FfnRoute::Local }
    }
    fn begin_unit(&mut self, _: &crate::shared::prefill_pipeline::Unit) -> Result<()> { Ok(()) }
    fn attention(&mut self, layer: usize, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        self.select(unit)?;
        let plan = self.binding.execution.ownership.execution();
        let rows = unit.rows.len();
        let result = attention::pipeline_attention(&self.binding.execution.exchange, plan, layer, unit.slot, rows,
            &mut self.binding, &mut self.consumed[unit.index]).map(|_| ());
        self.release(unit);
        result
    }
    fn local_ffn(&mut self, layer: usize, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        self.select(unit)?;
        let owner = owner_of(self.binding.execution, layer)?;
        let result = self.binding.begin_ffn(layer, owner).and_then(|ticket| {
            ensure!(ticket.is_none(), "Step-5 local FFN dispatched a Spark wave");
            self.binding.finish_ffn(layer, ticket)
        });
        self.release(unit);
        result
    }
    fn send_experts(&mut self, layer: usize, unit: &crate::shared::prefill_pipeline::Unit) -> Result<Option<usize>> {
        self.select(unit)?;
        let owner = owner_of(self.binding.execution, layer)?;
        let result = self.binding.begin_ffn(layer, owner);
        self.release(unit);
        result
    }
    fn land_experts(&mut self, layer: usize, unit: &crate::shared::prefill_pipeline::Unit, ticket: Option<usize>)
        -> Result<()> {
        self.select(unit)?;
        let result = self.binding.finish_ffn(layer, ticket);
        self.release(unit);
        result
    }
    fn end_unit(&mut self, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        self.select(unit)?;
        let plan = self.binding.execution.ownership.execution();
        let result = (|| {
            attention::pipeline_hops(&self.binding.execution.exchange, plan, HopPoint::Exit, unit.slot,
                unit.rows.len(), &mut self.binding, &mut self.consumed[unit.index])?;
            let head = usize::from(plan.spec().head_gpu);
            let output = self.binding.current[head].context("Step-5 unit omitted its terminal residual")?;
            // Collect the unit's terminal rows into its rows of the step input,
            // free since its first attention copied them out.
            let destination = self.binding.input;
            self.binding.copy(head, destination, output)
        })();
        self.release(unit);
        result
    }
    fn commit_unit(&mut self, _: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        // KV, rings and summaries were staged per unit; the step publishes once.
        Ok(())
    }
}

fn spark_packing_inputs(ownership: &ExecutionOwnership,
    mut bf16: impl FnMut(usize) -> Result<bool>) -> Result<Vec<(usize, bool)>> {
    (3..91).filter(|&layer| !ownership.onboarded(layer))
        .map(|layer| Ok((layer, bf16(layer)?))).collect()
}

pub(super) fn packed_route_cap(rows: usize,
    reports: &[cuteafd_transport::worker_selection::InstalledExpertGrouping], inputs: &[(usize, bool)]) -> usize {
    let mut cap = rows;
    for &(layer, bf16) in inputs {
        let mut found = false;
        for report in reports {
            if report.layers().iter().any(|range| (range.first as usize..range.end as usize).contains(&layer)) {
                cap = cap.min(report.packed_row_cap(bf16));
                found = true;
            }
        }
        if !found { return 0; }
    }
    cap
}

/// The attention owner of a whole-owned layer, or None for head split.
fn owner_of(execution: &MainExecution<'_, '_>, layer: usize) -> Result<Option<usize>> {
    Ok(match execution.ownership.execution().mode(layer)? {
        LayerMode::Whole { gpu, .. } => Some(usize::from(gpu)),
        LayerMode::HeadSplit => None,
        LayerMode::ContextSplit => anyhow::bail!("Step-5 context split has no unit binding"),
    })
}

fn expert_request(identity: u64, placement_version: u64, layer: usize,
    dtype: ExpertV2Dtype, rows: Vec<ExpertProtocolV2RowDescriptor>, routes: Vec<ExpertProtocolV2RouteEntry>, wire: bytes::Bytes,
) -> Result<ExpertProtocolV2Request> {
    ensure!(identity != 0 && placement_version != 0 && (3..91).contains(&layer),
        "Step-5 routed request identity, placement or target layer");
    let mut request = ExpertProtocolV2Request::new_bytes(identity, placement_version,
        u32::try_from(layer)?, H as u32, dtype, rows, routes, wire)?;
    request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
    Ok(request)
}

pub(super) fn bootstrap_shape(rows: usize, format: &super::experts::StepExperts)
    -> Result<cuteafd_transport::SparkSessionShape> {
    ensure!((1..=4096).contains(&rows), "Step-5 bootstrap row capacity");
    let dtype = match format.ingress() {
        cuteafd_core::SparkIngress::Fp8K32 => ExpertV2Dtype::Fp8E4m3Ue8m0K32,
        cuteafd_core::SparkIngress::Bf16 | cuteafd_core::SparkIngress::Native => ExpertV2Dtype::Bf16,
        cuteafd_core::SparkIngress::Bf16Decode { .. } => anyhow::bail!("Step-5 has no row-dependent ingress"),
        cuteafd_core::SparkIngress::Nvfp4 => anyhow::bail!("Step-5 NVFP4 carries per-expert input scales; BF16 ingress only"),
    };
    let mut shape = cuteafd_transport::SparkSessionShape::new(rows as u32, H as u32, 8, dtype)?;
    shape.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
    Ok(shape)
}

fn request_identity(ordinal: u64) -> Result<u64> {
    ordinal.checked_add(1).context("Step-5 request namespace exhausted")
}

/// Returns true when rank `rank`'s routed FFN finish at `layer` can fuse into
/// the start of `layer + 1`'s `Projection` section without crossing a hop or
/// rank handoff.
fn plan_fuses_finish(plan: &cuteafd_loader_placement::placement::LayerExecutionPlan,
    layers: usize, rank: usize, layer: usize) -> Result<bool> {
    let next = layer + 1;
    if next >= layers { return Ok(false); }
    let runs_next = match plan.mode(next)? {
        LayerMode::HeadSplit => true,
        LayerMode::Whole { gpu, .. } => usize::from(gpu) == rank,
        LayerMode::ContextSplit => false,
    };
    if !runs_next { return Ok(false); }
    let has_hop = plan.hops().iter().any(|hop| {
        hop.at == HopPoint::BeforeLayer(next)
            && (usize::from(hop.from) == rank || usize::from(hop.to) == rank)
    });
    Ok(!has_hop)
}

fn copy_post_to_ffn<'a>(local: &Layer<'a>, rows: usize, stream: &Stream<'a>) -> Result<()> {
    let dst = local.ffn_input();
    let src = local.post();
    ensure!(dst.device_id == stream.device.id && src.device_id == dst.device_id
        && !src.ptr.is_null() && !dst.ptr.is_null()
        && src.bytes >= rows * H * 4 && dst.bytes >= rows * H * 4,
        "Step-5 FFN residual copy live rank extent");
    if src.ptr == dst.ptr { return Ok(()); }
    let live_rows = super::live_rows::current();
    stream.device.run(|| {
        // SAFETY: `local.post()` and `local.ffn_input()` are persistent same-device planes owned by `execution`;
        // inside a bucketed capture the live header outlives every replay.
        unsafe {
            crate::shared::memory::device::copy_device_rows_ordered(
                stream.device.library, dst, src, H * 4, rows, live_rows, stream.raw,
            )
        }
    })
}

fn enqueue_ffn_prelude<'e, 'a>(execution: &MainExecution<'e, 'a>, rank: usize, layer: usize,
    rows: usize, stream: &Stream<'a>) -> Result<()> {
    let local = execution.layer(rank, layer)?;
    copy_post_to_ffn(local, rows, stream)?;
    match &local.ffn {
        Ffn::Dense(ffn) => ffn.enqueue_on(rows, stream),
        Ffn::Routed(ffn) => {
            let tp2 = execution.tp2.is_some() && execution.ownership.onboarded(layer);
            let dispatch = execution.ownership.layer(layer, rank)?.routed_wave;
            let onboarded = execution.ownership.onboarded(layer);
            if tp2 || (dispatch && onboarded) {
                ffn.frontend_on(rows, stream)?;
                ffn.shared_on(rows, stream)
            } else if dispatch {
                ffn.frontend_on(rows, stream)
            } else {
                ffn.normalize_on(rows, stream)
            }
        }
    }
}

fn consume_prefused(slot: &mut Option<usize>, rank: usize, layer: usize) -> Result<bool> {
    match slot.take() {
        None => Ok(false),
        Some(prev) => {
            ensure!(prev == layer, "Step-5 stale prefused FFN {prev} on rank {rank} at layer {layer}");
            Ok(true)
        }
    }
}

struct Bindings<'s, 'b, 'e, 'a, 'g, E: CopyEngine> {
    execution: &'s MainExecution<'e, 'a>, step: &'b mut Step<'s, 'a, E>,
    scope: &'g SubmissionScope<'g>, current: Vec<Option<CuteafdDeviceBuffer>>,
    /// Per rank: preceding routed layer whose `finish_on` + residual copy is
    /// deferred to fuse into the next layer's `Section::Projection`.
    pending_finish: Vec<Option<usize>>,
    /// Per rank: whole-owned layer whose `copy + Dense/Frontend[+Shared]` was
    /// already fused into `Section::Attention`.
    ffn_prefused: Vec<Option<usize>>,
    input: CuteafdDeviceBuffer, kind: ExpertV2SourceKind, layer: usize,
    diagnostic: Option<&'s std::path::Path>,
    /// Prefill units: residuals and hop landings are slot-owned per unit.
    units: bool,
    /// The selected unit's in-flight slot (0 outside prefill units): its
    /// TP2 route slots and exchange planes.
    lane: usize,
}
impl<'s, 'a, E: CopyEngine> Bindings<'s, '_, '_, 'a, '_, E> {
    fn graphing(&self) -> bool {
        self.execution.graph_enabled.get() && !self.units && self.diagnostic.is_none()
            && !self.execution.poison_scratch.get()
            && matches!(self.kind, ExpertV2SourceKind::Decode | ExpertV2SourceKind::MtpVerify)
    }
    fn can_defer_finish(&self) -> bool {
        self.graphing() && self.execution.diagnostic_outputs.borrow().is_empty()
    }
    fn next_layer_fuses_finish(&self, rank: usize, layer: usize) -> Result<bool> {
        if !self.can_defer_finish() { return Ok(false); }
        plan_fuses_finish(self.execution.ownership.execution(), self.execution.inventory.len(), rank, layer)
    }
    fn take_prefused(&mut self, rank: usize, layer: usize) -> Result<bool> {
        consume_prefused(&mut self.ffn_prefused[rank], rank, layer)
    }
    /// Rows of the selected unit: every hook runs these, never the span.
    fn rows(&self) -> usize { self.step.unit_rows().len() }

    /// Points every FFN owner's live planes, and the entry routed reply, at the
    /// selected unit's rows.
    fn select_ffn(&self, layer: usize) -> Result<()> {
        let window = self.step.unit_rows();
        for rank in 0..self.execution.ownership.ranks() {
            if let Ok(local) = self.execution.layer(rank, layer) {
                match &local.ffn {
                    Ffn::Dense(ffn) => ffn.select_unit(window.start, window.len())?,
                    Ffn::Routed(ffn) => ffn.select_unit(window.start, window.len())?,
                }
            }
        }
        Ok(())
    }

    /// The entry rank's routed reply plane for a non-entry owner, at the unit's rows.
    fn routed_reply(&self) -> Result<CuteafdDeviceBuffer> {
        let reply = self.execution.routed_reply.buffer;
        let offset = self.step.unit_rows().start * H * 2;
        ensure!(offset + self.rows() * H * 2 <= reply.bytes, "Step-5 routed reply outside the span");
        Ok(CuteafdDeviceBuffer { ptr: reply.ptr.wrapping_byte_add(offset), bytes: reply.bytes - offset, ..reply })
    }

    fn retain_diagnostic_output(&self, layer: usize) -> Result<()> {
        if !self.execution.diagnostic_outputs.borrow().contains_key(&layer) { return Ok(()); }
        let (device, output) = self.execution.output(layer)?;
        let rank = match self.execution.ownership.execution().mode(layer)? {
            LayerMode::Whole { gpu, .. } => gpu as usize,
            LayerMode::HeadSplit => 0,
            LayerMode::ContextSplit => anyhow::bail!("Step-5 context diagnostic unsupported"),
        };
        self.execution.stages[rank].stream.drain()?;
        let mut bytes = vec![0; self.rows() * H * 4];
        self.execution.stages[rank].stream.copy_d2h(&mut bytes, output)?;
        self.execution.diagnostic_outputs.borrow_mut().insert(layer, bytes);
        Ok(())
    }

    /// A two-RTX onboarded layer: both ranks run their TP2 half of the layer's
    /// EXL3 experts through the shared pair, exchange F32 routed partials over
    /// the peer slots routed replication would otherwise use (4 head split, 5
    /// whole), and sum them in rank order into every FFN rank's routed plane:
    /// one F32 -> BF16 rounding, as a Spark reply. A head-split layer routes on
    /// both ranks (replicated routes); a whole-owned layer's owner publishes its
    /// routes and wire rows and alone receives the sum. Ticket: the routed
    /// result's rank for `finish_ffn` (its join adds the shared expert).
    fn tp2_ffn(&mut self, layer: usize, owner: Option<usize>) -> Result<Option<usize>> {
        let execution = self.execution;
        let graphing = self.graphing();
        let onboard = execution.tp2.as_ref().context("Step-5 TP2 onboarding not bound")?;
        let rows = self.rows();
        let lane = self.lane;
        let source = execution.ownership.routed_source(layer)?;
        ensure!(source == owner, "Step-5 TP2 routed source differs from the layer owner");
        let routers: Vec<usize> = match source { Some(owner) => vec![owner], None => vec![0, 1] };
        let at = |plane: &Allocation<'_>, stride: usize| CuteafdDeviceBuffer {
            ptr: plane.buffer.ptr.wrapping_byte_add(lane * stride), bytes: stride, ..plane.buffer };
        let unit = usize::try_from(execution.ownership.execution().spec().rows)?;
        ensure!(rows <= unit && lane < usize::try_from(execution.ownership.execution().spec().lanes)?,
            "Step-5 TP2 rows or lane outside admission");
        let partial_bytes = unit * H * onboard.pair.combine.payload_bytes(1, 1);
        let scratch_bytes = onboard.scratch[0].buffer.bytes / usize::try_from(execution.ownership.execution().spec().lanes)?;
        // Router, shared expert and wire rows on each rank that holds the FFN.
        for &rank in &routers {
            let local = execution.layer(rank, layer)?;
            let Ffn::Routed(ffn) = &local.ffn else { anyhow::bail!("Step-5 TP2 layer without a routed FFN"); };
            if !self.take_prefused(rank, layer)? {
                if graphing {
                    self.step.compose(rank, ffn, |ffn, meta| {
                        execution.graphs[rank].run(super::graphs::Key {
                            layer, rows: meta.rows, section: super::graphs::Section::Frontend, prev_finish: false,
                        }, meta.stream, |rows| {
                            copy_post_to_ffn(local, rows, meta.stream)?;
                            ffn.frontend_on(rows, meta.stream)?;
                            ffn.shared_on(rows, meta.stream)
                        })
                    })?;
                } else {
                    self.copy(rank, local.ffn_input(), local.post())?;
                    self.step.compose(rank, ffn, |ffn, meta| ffn.frontend_on(meta.rows, meta.stream))?;
                    self.step.compose(rank, ffn, |ffn, meta| ffn.shared_on(meta.rows, meta.stream))?;
                }
            }
            self.current[rank] = Some(local.output());
        }
        let slot = if source.is_some() { 5 } else { 4 };
        let peer = execution.exchange.peer()?;
        for rank in 0..2 {
            let partial = at(&onboard.partial[rank], partial_bytes);
            let scratch = at(&onboard.scratch[rank], scratch_bytes);
            let (input, routes) = match execution.layer(rank, layer).ok().map(|l| &l.ffn) {
                Some(Ffn::Routed(ffn)) => {
                    let [ids, weights, _] = ffn.wave_inputs();
                    // EXL3 halves read the FP8 K32 wire; fp8moe halves the BF16 rows.
                    let input = if onboard.pair.uses_fp8_input() {
                        crate::shared::experts::rtx::ExpertInput::Fp8K32(ffn.wire_input().ptr)
                    } else { crate::shared::experts::rtx::ExpertInput::Bf16(ffn.bf16_input().ptr) };
                    (input, crate::shared::experts::rtx::Routes { ids: ids.ptr, weights: weights.ptr })
                }
                // A whole layer's non-owner receives routes and wire rows.
                _ => (crate::shared::experts::rtx::ExpertInput::Fp8K32(std::ptr::null_mut()),
                    crate::shared::experts::rtx::Routes { ids: std::ptr::null_mut(), weights: std::ptr::null_mut() }),
            };
            self.step.compose(rank, execution, |_, meta| {
                ensure!(meta.stream.raw == execution.stages[rank].stream.raw, "Step-5 TP2 lane stream");
                let mut abort = || {
                    let _ = onboard.pair.routes.publish_abort();
                    let _ = peer.publish_abort();
                };
                // SAFETY: the router wrote WIRE/IDS/ROUTES for `rows` rows on this
                // lane stream; the lane's scratch and partial planes are admitted
                // and reused only after this unit's exchange completes in order.
                unsafe {
                    match source {
                        None => onboard.pair.enqueue(rank, layer, lane, rows, input, routes, scratch,
                            crate::shared::experts::rtx::SharedHalf::Bf16(std::ptr::null()), partial.ptr, &mut abort),
                        Some(owner) => {
                            onboard.pair.enqueue_from(rank, owner, layer, lane, rows, input, routes,
                                scratch, crate::shared::experts::rtx::SharedHalf::Bf16(std::ptr::null()), partial.ptr, &mut abort)?;
                            if rank == owner && !onboard.broadcast_logged[layer].replace(true) {
                                tracing::info!(layer, owner, rows, source = "Broadcast", "Step-5 TP2 route source executed");
                            }
                            Ok(())
                        },
                    }
                }
            })?;
        }
        // Exchange BF16 partials (EXL3 narrows F32 -> BF16 inside Pair::combine.partial):
        // both ways for head split, to the owner for a whole layer.
        for from in 0..2 {
            let to = 1 - from;
            if source.is_some_and(|owner| owner != to) { continue; }
            let partial = at(&onboard.partial[from], partial_bytes);
            let incoming = at(if source.is_some() { &onboard.owner_incoming[to] } else { &onboard.incoming[to] }, partial_bytes);
            peer.push_to(from, slot, partial.ptr, incoming.ptr, onboard.pair.combine.payload_bytes(rows, H))?;
        }
        for rank in 0..2 {
            if source.is_some_and(|owner| owner != rank) { continue; }
            peer.wait(rank, slot)?;
            let mine = at(&onboard.partial[rank], partial_bytes).ptr;
            let theirs = at(if source.is_some() { &onboard.owner_incoming[rank] } else { &onboard.incoming[rank] },
                partial_bytes).ptr;
            let (rank0, rank1) = if rank == 0 { (mine, theirs) } else { (theirs, mine) };
            let Ffn::Routed(ffn) = &execution.layer(rank, layer)?.ffn else { anyhow::bail!("Step-5 TP2 routed receiver"); };
            let output = ffn.routed_output();
            self.step.compose(rank, ffn, |_, meta| meta.stream.device.run(|| {
                // SAFETY: both BF16 partials are complete on this stream (own enqueue,
                // peer wait); the routed plane is this rank's admitted unit view.
                unsafe { onboard.pair.combine.sum(rank0, rank1, output.ptr.cast(), meta.rows, H, meta.stream.raw) }
            }))?;
        }
        Ok(Some(source.unwrap_or(0)))
    }

    fn copy(&mut self, rank: usize, destination: CuteafdDeviceBuffer, source: CuteafdDeviceBuffer) -> Result<()> {
        ensure!(destination.device_id == self.execution.device(rank)?.id
            && source.device_id == destination.device_id && !source.ptr.is_null() && !destination.ptr.is_null()
            && source.bytes >= self.rows() * H * 4 && destination.bytes >= self.rows() * H * 4,
            "Step-5 residual copy live rank extent");
        if source.ptr == destination.ptr { return Ok(()); }
        self.step.compose(rank, self.execution, |_, meta| meta.stream.device.run(|| {
            // SAFETY: the transaction borrows the complete execution owner; admitted disjoint rank planes survive drainage.
            unsafe { crate::shared::memory::device::copy_device_ordered(meta.stream.device.library, destination, source, meta.rows * H * 4, meta.stream.raw) }
        }))
    }
    fn attention_with_post(&mut self, rank: usize, layer: usize, fuse_ffn: bool) -> Result<()> {
        let execution = self.execution;
        let owner = execution.layer(rank, layer)?;
        let source = self.current[rank].unwrap_or(self.input);
        let prev_finish = self.pending_finish[rank].take();
        if let Some(prev_layer) = prev_finish {
            let prev_local = execution.layer(rank, prev_layer)?;
            ensure!(source.ptr == prev_local.output().ptr,
                "Step-5 deferred finish source differs from previous layer output on rank {rank} layer {layer}");
            if source.ptr != owner.input().ptr {
                ensure!(owner.input().device_id == execution.device(rank)?.id
                    && source.device_id == owner.input().device_id
                    && !source.ptr.is_null() && !owner.input().ptr.is_null()
                    && source.bytes >= self.rows() * H * 4 && owner.input().bytes >= self.rows() * H * 4,
                    "Step-5 deferred residual copy live rank extent");
            }
        } else {
            self.copy(rank, owner.input(), source)?;
        }
        if execution.poison_scratch.get() {
            execution.stages[rank].stream.drain()?;
            execution.native.arenas[rank].poison_after(self.rows() * H * 4)?;
        }
        if self.graphing() {
            let pre_project = |rows: usize, stream: &Stream<'a>| -> Result<()> {
                let Some(prev_layer) = prev_finish else { return Ok(()); };
                let prev_local = execution.layer(rank, prev_layer)?;
                let Ffn::Routed(prev_ffn) = &prev_local.ffn else {
                    anyhow::bail!("Step-5 deferred finish requires routed FFN on rank {rank} layer {prev_layer}");
                };
                prev_ffn.finish_on(rows, stream)?;
                let src = prev_local.output();
                let dst = owner.input();
                if src.ptr != dst.ptr {
                    let live_rows = super::live_rows::current();
                    stream.device.run(|| {
                        // SAFETY: both internal layer planes belong to `execution` and survive stream drainage;
                        // inside a bucketed capture the live header outlives every replay.
                        unsafe {
                            crate::shared::memory::device::copy_device_rows_ordered(
                                stream.device.library, dst, src, H * 4, rows, live_rows, stream.raw,
                            )
                        }
                    })?;
                }
                Ok(())
            };
            let post_attention = |rows: usize, stream: &Stream<'a>| -> Result<()> {
                if fuse_ffn {
                    enqueue_ffn_prelude(execution, rank, layer, rows, stream)?;
                }
                Ok(())
            };
            let batched = match &owner.attention {
                Attention::Sliding(owner) => owner.enqueue_attention_graphed(
                    self.step, rank, &execution.graphs[rank], prev_finish.is_some(), pre_project, post_attention)?,
                Attention::Sparse(owner) => owner.enqueue_attention_graphed(
                    self.step, rank, &execution.graphs[rank], prev_finish.is_some(), pre_project, post_attention)?,
            };
            if fuse_ffn && batched {
                ensure!(self.ffn_prefused[rank].is_none(),
                    "Step-5 previous prefused FFN unconsumed on rank {rank} layer {layer}");
                self.ffn_prefused[rank] = Some(layer);
            }
            Ok(())
        } else {
            ensure!(prev_finish.is_none(), "Step-5 deferred finish requires active decode graphs");
            match &owner.attention {
                Attention::Sliding(owner) => owner.enqueue_attention_step(self.step, rank),
                Attention::Sparse(owner) => owner.enqueue_attention_step(self.step, rank),
            }
        }
    }
}
impl<E: CopyEngine> LayerKernels for Bindings<'_, '_, '_, '_, '_, E> {
    fn pack(&mut self, hop: Hop) -> Result<*const c_void> {
        ensure!(self.pending_finish[hop.from as usize].is_none(),
            "Step-5 deferred finish unconsumed before hop pack from rank {}", hop.from);
        Ok(self.current[hop.from as usize].unwrap_or(self.input).ptr.cast_const())
    }
    fn entry_destination(&mut self, rank: usize) -> Result<*mut c_void> {
        // A whole step's entry hop lands directly in the first layer's input.
        // A unit's lands in its own rows of layer 0's live FFN input: the
        // hook-local attention input may still be read by another unit's
        // merge on that GPU, a slot-owned row never is.
        if self.units {
            self.select_ffn(0)?;
            return Ok(self.execution.layer(rank, 0)?.ffn_input().ptr);
        }
        Ok(self.execution.layer(rank, 0)?.input().ptr)
    }
    fn adopt(&mut self, hop: Hop, residual: *mut c_void) -> Result<()> {
        ensure!(matches!(hop.at, HopPoint::Entry | HopPoint::BeforeLayer(_) | HopPoint::Exit),
            "Step-5 whole native FFN never broadcasts after attention");
        ensure!(self.pending_finish[hop.to as usize].is_none(),
            "Step-5 deferred finish unconsumed before hop adopt on rank {}", hop.to);
        self.current[hop.to as usize] = Some(CuteafdDeviceBuffer { ptr: residual,
            bytes: self.rows() * H * 4, device_id: self.execution.device(hop.to as usize)?.id, flags: 0 });
        Ok(())
    }
    fn heads(&mut self, layer: usize) -> Result<()> {
        self.layer = layer;
        self.attention_with_post(0, layer, false)?;
        self.attention_with_post(1, layer, false)?;
        if let Some(directory) = self.diagnostic {
            // Capture before merge reuses the normalized input plane.
            for rank in 0..2 {
                self.execution.stages[rank].stream.drain()?;
                let (owner, _) = self.execution.diagnostic_layer0(rank)?;
                let stream = &self.execution.stages[rank].stream;
                super::golden::dump_plane(directory, &format!("rank{rank}-attention_input"), stream,
                    owner.diagnostic_norm(), self.rows(), true)?;
                super::golden::dump_plane(directory, &format!("rank{rank}-o_partial"), stream,
                    owner.projection_partial()?, self.rows(), false)?;
            }
        }
        let execution = self.execution;
        attention::head_partials(self.scope, execution.exchange.peer()?, &mut execution.sequence.borrow_mut(),
            self.rows() * H, HeadPrecision::F32, self)
    }
    fn context(&mut self, _layer: usize, _ordinal: usize) -> Result<()> {
        anyhow::bail!("Step-5 context split has no qualified binding")
    }
    fn owned(&mut self, layer: usize, rank: usize) -> Result<()> {
        self.layer = layer;
        let fuse_ffn = self.graphing() && matches!(
            self.execution.ownership.execution().mode(layer)?,
            LayerMode::Whole { gpu, ffn: cuteafd_loader_placement::placement::FfnMode::Owner } if usize::from(gpu) == rank
        );
        if fuse_ffn { self.select_ffn(layer)?; }
        self.attention_with_post(rank, layer, fuse_ffn)
    }
    fn ffn(&mut self, layer: usize, owner: Option<usize>) -> Result<()> {
        let ticket = self.begin_ffn(layer, owner)?;
        self.finish_ffn(layer, ticket)
    }
}

impl<E: CopyEngine> PipelineKernels for Bindings<'_, '_, '_, '_, '_, E> {
    type FfnTicket = Option<usize>;
    fn state_owners(&self, layer: usize) -> Result<AttentionStateOwners<'_>> {
        let state = self.execution.inventory.get(layer).context("Step-5 live state inventory")?;
        Ok(AttentionStateOwners { weights: &state.weights, kv: &state.kv,
            indexer: state.indexer.as_deref(), compressor: state.compressor.as_deref() })
    }
    fn begin_ffn(&mut self, layer: usize, owner: Option<usize>) -> Result<Self::FfnTicket> {
        let execution = self.execution;
        self.select_ffn(layer)?;
        if execution.tp2.is_some() && execution.ownership.onboarded(layer) {
            return self.tp2_ffn(layer, owner);
        }
        let mut wave = None;
        for rank in 0..execution.ownership.ranks() {
            if owner.is_some_and(|owner| owner != rank) { continue; }
            let local = execution.layer(rank, layer)?;
            let prefused = self.take_prefused(rank, layer)?;
            match &local.ffn {
                Ffn::Dense(ffn) => {
                    if !prefused {
                        let graphing = self.graphing();
                        if graphing {
                            self.step.compose(rank, ffn, |ffn, meta| {
                                execution.graphs[rank].run(super::graphs::Key {
                                    layer, rows: meta.rows, section: super::graphs::Section::Dense, prev_finish: false,
                                }, meta.stream, |rows| {
                                    copy_post_to_ffn(local, rows, meta.stream)?;
                                    ffn.enqueue_on(rows, meta.stream)
                                })
                            })?;
                        } else {
                            self.copy(rank, local.ffn_input(), local.post())?;
                            self.step.compose(rank, ffn, |ffn, meta| ffn.enqueue_on(meta.rows, meta.stream))?;
                        }
                    }
                },
                Ffn::Routed(ffn) => {
                    let dispatch = execution.ownership.layer(layer, rank)?.routed_wave;
                    let onboarded = execution.ownership.onboarded(layer);
                    let graphing = self.graphing();
                    if !prefused {
                        if dispatch && onboarded && graphing {
                            self.step.compose(rank, ffn, |ffn, meta| {
                                execution.graphs[rank].run(super::graphs::Key {
                                    layer, rows: meta.rows, section: super::graphs::Section::Frontend, prev_finish: false,
                                }, meta.stream, |rows| {
                                    copy_post_to_ffn(local, rows, meta.stream)?;
                                    ffn.frontend_on(rows, meta.stream)?;
                                    ffn.shared_on(rows, meta.stream)
                                })
                            })?;
                        } else if dispatch && graphing {
                            self.step.compose(rank, ffn, |ffn, meta| {
                                execution.graphs[rank].run(super::graphs::Key {
                                    layer, rows: meta.rows, section: super::graphs::Section::Frontend, prev_finish: false,
                                }, meta.stream, |rows| {
                                    copy_post_to_ffn(local, rows, meta.stream)?;
                                    ffn.frontend_on(rows, meta.stream)
                                })
                            })?;
                        } else if dispatch && onboarded {
                            self.copy(rank, local.ffn_input(), local.post())?;
                            self.step.compose(rank, ffn, |ffn, meta| ffn.frontend_on(meta.rows, meta.stream))?;
                            self.step.compose(rank, ffn, |ffn, meta| ffn.shared_on(meta.rows, meta.stream))?;
                        } else if dispatch {
                            self.copy(rank, local.ffn_input(), local.post())?;
                            self.step.compose(rank, ffn, |ffn, meta| ffn.frontend_on(meta.rows, meta.stream))?;
                        } else {
                            self.copy(rank, local.ffn_input(), local.post())?;
                            self.step.compose(rank, ffn, |ffn, meta| ffn.normalize_on(meta.rows, meta.stream))?;
                        }
                    }
                    if dispatch && onboarded {
                        // Onboarded: the entry GPU's EXL3 experts replace the Spark wave.
                        ensure!(wave.is_none(), "Step-5 duplicate routed dispatch");
                        let experts = execution.native.onboarded.as_ref().context("Step-5 onboarded experts not loaded")?;
                        self.step.compose(rank, ffn, |ffn, meta| ffn.onboard_on(experts, meta.rows, meta.stream))?;
                        wave = Some(rank);
                    } else if dispatch {
                        ensure!(wave.is_none(), "Step-5 duplicate routed Spark wave");
                        let layout = RouteStaging::new(self.rows(), 8, ffn.wire_row_bytes())?;
                        let dtype = ffn.wire_dtype();
                        let descriptors = self.step.expert_rows(self.kind)?;
                        let combined_reply = crate::shared::spark_waves::combined_reply_eligible(descriptors.iter().map(|row|
                            (row.source_request_id, row.source_kind == ExpertV2SourceKind::Prefill)));
                        let ordinal = execution.requests.get();
                        let identity = request_identity(ordinal)?;
                        execution.requests.set(identity);
                        let placement_version = execution.placement_version;
                        let rows = self.rows();
                        let mut transport = execution.transport.borrow_mut();
                        let link = transport.as_mut().context("Step-5 main transport missing")?;
                        let exchange = link.get_mut().exchange()?;
                        ensure!(execution.pending_wave.borrow().len() < exchange.waves(),
                            "Step-5 Spark waves in flight exceed the transport's return slots");
                        let ticket = self.step.compose(rank, ffn, |ffn, meta| meta.stream.device.run(|| {
                            let [ids, weights, input] = ffn.wave_inputs();
                            // SAFETY: the routed front end wrote these rows on
                            // this lane stream; the copies read them in order.
                            unsafe { exchange.send(rows, exchange.compact_payload(rows), layout, [ids, weights, input], meta.stream.raw, combined_reply,
                                Box::new(move |routes, wire| expert_request(identity, placement_version, layer,
                                    dtype, descriptors, routes, wire))) }
                        }))?;
                        drop(transport);
                        // The shared expert runs eagerly in the Spark RDMA round-trip shadow.
                        self.step.compose(rank, ffn, |ffn, meta| ffn.shared_on(meta.rows, meta.stream))?;
                        execution.pending_wave.borrow_mut().push_back(ticket);
                        wave = Some(rank);
                    } else {
                        // Receiving rank runs shared expert eagerly in the Spark RDMA shadow.
                        self.step.compose(rank, ffn, |ffn, meta| ffn.shared_on(meta.rows, meta.stream))?;
                    }
                }
            }
            self.current[rank] = Some(local.output());
        }
        Ok(wave)
    }
    fn finish_ffn(&mut self, layer: usize, ticket: Self::FfnTicket) -> Result<()> {
        let execution = self.execution;
        let Some(rank) = ticket else {
            return self.retain_diagnostic_output(layer);
        };
        self.select_ffn(layer)?;
        let entry = usize::from(execution.ownership.execution().spec().entry_gpu);
        let Ffn::Routed(ffn) = &execution.layer(rank, layer)?.ffn else { anyhow::bail!("Step-5 routed completion owner"); };
        let split = execution.ownership.execution().mode(layer)? == LayerMode::HeadSplit;
        let output = if rank == entry { ffn.routed_output() } else { self.routed_reply()? };
        let tp2 = execution.tp2.is_some() && execution.ownership.onboarded(layer);
        if tp2 {
            // The TP2 pair summed both halves into every FFN rank's routed plane.
        } else if execution.ownership.onboarded(layer) {
            // The onboarded experts already wrote the BF16 reply on the entry GPU's stream.
            ensure!(rank == entry, "Step-5 onboarded routed layer off the entry GPU");
        } else {
            // Waves land in dispatch order: the executor lands the oldest first.
            let wave = execution.pending_wave.borrow_mut().pop_front().context("Step-5 main wave absent")?;
            let mut transport = execution.transport.borrow_mut();
            let link = transport.as_mut().context("Step-5 main transport missing")?;
            let exchange = link.get_mut().exchange()?;
            self.step.compose(entry, &execution.routed_reply, |_, meta| meta.stream.device.run(|| {
                let slot = wave.slot();
                exchange.land(wave, meta.stream.raw)?;
                // SAFETY: the slot's planes and the admitted BF16 reply owner are
                // disjoint; `land` ordered the planes on this lane stream.
                unsafe { exchange.reduce(slot, std::ptr::null(), output.ptr.cast(), meta.rows, meta.stream.raw) }
            }))?;
            drop(transport);
        }
        if !tp2 && (split || rank != entry) {
            let destination_rank = 1 - entry;
            let Ffn::Routed(destination) = &execution.layer(destination_rank, layer)?.ffn else { anyhow::bail!("Step-5 routed receive owner"); };
            let binding = execution.ownership.routed_replications()?[layer].context("Step-5 routed publication binding")?;
            attention::replicate_result(self.scope, execution.exchange.peer()?, entry, binding.slot,
                output, destination.routed_output(), self.rows() * H * 2)?;
        }
        for at in 0..execution.ownership.ranks() {
            if !split && at != rank { continue; }
            let Ffn::Routed(ffn) = &execution.layer(at, layer)?.ffn else { anyhow::bail!("Step-5 native routed join missing"); };
            if self.next_layer_fuses_finish(at, layer)? {
                ensure!(self.pending_finish[at].is_none(),
                    "Step-5 previous deferred finish unconsumed on rank {at} layer {layer}");
                self.pending_finish[at] = Some(layer);
            } else {
                // Hop boundaries and non-graphed passes run the 4-op join eagerly (no standalone Finish graph).
                self.step.compose(at, ffn, |ffn, meta| ffn.finish_on(meta.rows, meta.stream))?;
            }
        }
        self.retain_diagnostic_output(layer)
    }
}

impl<E: CopyEngine> HeadKernels for Bindings<'_, '_, '_, '_, '_, E> {
    fn project(&mut self, rank: usize) -> Result<HeadProjection> {
        // heads() has queued both projections through the cache transaction.
        let layer = self.layer;
        let Attention::Sliding(owner) = &self.execution.layer(rank, layer)?.attention else { anyhow::bail!("Step-5 head split requires SWA"); };
        Ok(HeadProjection { partial: owner.projection_partial()?, rounded: Some(owner.diagnostic_norm()) })
    }
    fn merge(&mut self, rank: usize, values: HeadMerge) -> Result<()> {
        let layer = self.layer;
        let Attention::Sliding(owner) = &self.execution.layer(rank, layer)?.attention else { anyhow::bail!("Step-5 head split requires SWA"); };
        let HeadMerge::F32(values) = values else { anyhow::bail!("Step-5 head merge requires BF16-wire F32 partials"); };
        let bf16_add = self.execution.exchange.peer()?.bf16_f32_add(rank)?;
        let capture = self.diagnostic.map(|directory| (directory, rank));
        self.step.compose(rank, owner, |owner, meta| owner.merge_partial_capture_on(meta.rows, values, bf16_add, meta.stream, capture))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::peer_split::{attention::{LayerProtocol, layer_pipeline_with},
        order::{check_submission_faults, host::{HostSchedule, check_host}}};
    use cuteafd_loader_step5::plan::families::step5::Config;
    use std::cell::Cell;

    #[test]
    fn explicit_eager_guard_restores_policy_on_failure_and_nested_calls() {
        let enabled = Cell::new(true);
        let result: Result<()> = (|| {
            let _outer = GraphEnableRestore::disable(&enabled);
            assert!(!enabled.get());
            { let _inner = GraphEnableRestore::disable(&enabled); assert!(!enabled.get()); }
            assert!(!enabled.get());
            anyhow::bail!("diagnostic failed")
        })();
        assert!(result.is_err());
        assert!(enabled.get());
        enabled.set(false);
        { let _disabled = GraphEnableRestore::disable(&enabled); }
        assert!(!enabled.get());
    }

    struct Trace {
        ownership: ExecutionOwnership,
        host: RefCell<HostSchedule>,
        heads: Cell<usize>,
        waves: Cell<usize>,
    }
    impl Trace {
        fn record(&self, from: usize, exchange: &'static str, slot: usize) {
            let mut host = self.host.borrow_mut();
            host.push(from, exchange, slot, "publication");
            host.wait(1 - from, exchange, slot, "receive");
        }
    }
    impl LayerProtocol for Trace {
        type Ticket = (usize, usize);
        fn require_live(&self) -> Result<()> { Ok(()) }
        fn push_entry(&self, from: usize, _: *const c_void, _: *mut c_void, _: usize) -> Result<()> {
            self.host.borrow_mut().push(from, "entry", 0, "entry push"); Ok(())
        }
        fn wait_entry(&self, to: usize) -> Result<()> {
            self.host.borrow_mut().wait(to, "entry", 0, "entry receive"); Ok(())
        }
        fn send(&self, index: usize, _: usize, _: *const c_void, _: usize) -> Result<Self::Ticket> {
            let hop = self.ownership.execution().hops()[index];
            self.host.borrow_mut().push(hop.from as usize, "hop", index, "hop push");
            Ok((hop.to as usize, index))
        }
        fn land(&self, (to, index): Self::Ticket) -> Result<*mut c_void> {
            self.host.borrow_mut().wait(to, "hop", index, "hop receive");
            Ok(std::ptr::null_mut())
        }
    }
    struct Recorder<'a>(&'a Trace);
    impl LayerKernels for Recorder<'_> {
        fn pack(&mut self, _: Hop) -> Result<*const c_void> { Ok(std::ptr::null()) }
        fn entry_destination(&mut self, _: usize) -> Result<*mut c_void> { Ok(std::ptr::null_mut()) }
        fn adopt(&mut self, _: Hop, _: *mut c_void) -> Result<()> { Ok(()) }
        fn heads(&mut self, _: usize) -> Result<()> {
            let ordinal = self.0.heads.get();
            let mut host = self.0.host.borrow_mut();
            // Mirrors head_partials: both projections/publications precede waits.
            for rank in 0..2 { host.push(rank, "heads", ordinal % 2, "head push"); }
            for rank in 0..2 { host.wait(rank, "heads", ordinal % 2, "native head merge"); }
            self.0.heads.set(ordinal + 1); Ok(())
        }
        fn context(&mut self, _: usize, _: usize) -> Result<()> { anyhow::bail!("no context binding") }
        fn owned(&mut self, _: usize, _: usize) -> Result<()> { Ok(()) }
        fn ffn(&mut self, _: usize, _: Option<usize>) -> Result<()> { unreachable!() }
    }
    impl PipelineKernels for Recorder<'_> {
        type FfnTicket = Option<usize>;
        fn state_owners(&self, layer: usize) -> Result<AttentionStateOwners<'_>> {
            let owners: &[u8] = match self.0.ownership.execution().mode(layer)? {
                LayerMode::Whole { gpu: 0, .. } => &[0],
                LayerMode::Whole { gpu: 1, .. } => &[1],
                LayerMode::HeadSplit => &[0, 1],
                _ => unreachable!(),
            };
            let sparse = layer % 4 == 3;
            Ok(AttentionStateOwners { weights: owners, kv: owners,
                indexer: sparse.then_some(owners), compressor: sparse.then_some(owners) })
        }
        fn begin_ffn(&mut self, layer: usize, _: Option<usize>) -> Result<Self::FfnTicket> {
            let mut wave = None;
            for rank in 0..self.0.ownership.ranks() {
                if self.0.ownership.layer(layer, rank)?.routed_wave {
                    assert!(wave.is_none(), "duplicate routed dispatch");
                    self.0.host.borrow_mut().sync(rank, "route D2H before Spark dispatch");
                    self.0.waves.set(self.0.waves.get() + 1);
                    wave = Some(rank);
                }
            }
            Ok(wave)
        }
        fn finish_ffn(&mut self, layer: usize, wave: Option<usize>) -> Result<()> {
            if let Some(rank) = wave {
                assert!(self.0.ownership.layer(layer, rank)?.routed_wave);
                if let Some(copy) = self.0.ownership.routed_replications()?[layer] {
                    assert_eq!(copy.source, self.0.ownership.execution().spec().entry_gpu);
                    self.0.record(copy.source as usize, "routed", copy.slot);
                }
            }
            Ok(())
        }
    }
    fn config() -> Config {
        Config { norm_eps: 1e-5, hidden: H, vocab: 128896, layers: 92, mtp: 3,
            dense: 13824, experts: 352, intermediate: 1536, shared: 1536, topk: 8,
            heads: 64, groups: 4, dim: 192, window: 512, max_context: 1 << 20,
            full: (0..95).map(|l| l < 92 && l % 4 == 3).collect(),
            moe: (0..95).map(|l| (3..91).contains(&l)).collect(),
            theta: vec![], rotary: vec![], rope_scaling: None, scale_full: false,
            scale_sliding: false, activation: vec![], shared_activation: vec![] }
    }
    /// Planner == runtime: one served backing and one tail, with rotary and
    /// embedding only in that backing and private head scratch kept outside it.
    #[test]
    fn planned_arena_charges_equal_the_served_arenas_and_single_tails() -> Result<()> {
        use cuteafd_loader::plan::testing;
        use cuteafd_loader_placement::placement::*;
        use cuteafd_loader_plan::{plan, plan::layout::LayoutOptions, plan::ExpertPlacement, plan::PlanOptions};
        let fixture = tempfile::tempdir()?;
        testing::write_step5_exl3_snapshot(fixture.path());
        let checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_with_families(cuteafd_loader_step5::FAMILIES, fixture.path(), false, true)?;
        let cfg = Config::parse(&checkpoint)?;
        let contract = CoordinatorContract::from_checkpoint(&checkpoint)?;
        let manifest = testing::step5_native_manifest(fixture.path());
        let rope = crate::shared::rope::RotaryTables::arena_requests(&contract.rope_tables, super::super::weights::ROPE_PREFIX)?;
        for (ranks, sparks) in [(2, 6)] {
            let report = testing::plan(fixture.path(), &PlanOptions {
                placement: ExpertPlacement::from_spark_ranks(sparks),
                draft_ownership: Some(plan::spec::DraftOwnership::NativeMtp),
                layout: Some(LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                    rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; ranks], workspace_manifest: Some(manifest.clone()),
                    context_tokens: 1 << 20, ..Default::default() }), ..Default::default()
            })?;
            let placement = report.solver_placement.as_ref().context("arena-test placement")?;
            let spec = HopSpec { storage: HopStorage::ReceiveSlots, row_bytes: (H * 4) as u64,
                rows: 64, lanes: 1, entry_gpu: 0, head_gpu: 0, terminal: TerminalHome::AttentionOwner };
            let ownership = ExecutionOwnership::new(&cfg, ranks, LayerExecutionPlan::new(placement, spec)?)?;
            let plan = NativePlan::new(&checkpoint, &ownership, Rc::new(contract.clone()))?;
            assert!(plan.layer(ranks, 0).is_err(), "out-of-range rank");
            assert!(plan.layer(0, plan.contract.layers.len()).is_err(), "out-of-range layer");
            for rank in 0..ranks {
                let layout = &plan.layouts[rank];
                // Every layer must reuse the same launch-scoped headers and rank layout,
                // rather than construct or retain another backing.
                for layer in 0..plan.contract.layers.len() {
                    let (shared, selected) = plan.layer(rank, layer)?;
                    assert!(std::ptr::eq(shared, plan.contract.as_ref()), "rank {rank} layer {layer}: contract");
                    assert!(std::ptr::eq(selected, layout), "rank {rank} layer {layer}: layout");
                    assert_eq!(shared.layers[layer].layer, layer);
                }
                let entry = rank == usize::from(ownership.execution().spec().entry_gpu);
                let served = super::super::weights::target_arena(layout, Some(&contract.rope_tables),
                    rank as i32, 92, entry)?;
                // Rotary views are exactly the daemon's requests.
                for (name, bytes) in &rope {
                    assert_eq!(served.view(name).map(|v| v.bytes()), Some(*bytes), "rank {rank} {name}");
                }
                let admitted = cuteafd_loader_step5::plan::families::step5::native::rank_admission_for_layout(
                    &contract, &cfg, layout, &ownership, rank, 64, 64, 1)?;
                let head = rank == usize::from(ownership.execution().spec().head_gpu);
                let head_scratch = if head { layout.core.get("lm_head.weight").map(|core|
                    cuteafd_loader_placement::formats::head::native_private_scratch_for_weight(core, 64)?.packed_bytes())
                    .transpose()?.unwrap_or(0) as u64 } else { 0 };
                assert_eq!(admitted.immutable, head_scratch);
                assert_eq!(admitted.weight_arenas[0].0, served);
                let components = cuteafd_loader_placement::placement::planner::weight_arena_components(
                    &served, cuteafd_loader_placement::placement::planner::Location::coordinator(rank as u8),
                    cuteafd_loader_placement::placement::planner::Lifetime::RESIDENT, 1, cuteafd_core::memory_layout::MemoryKind::Weights)?;
                let charge = components.iter().filter(|component| !matches!(component.kind,
                    cuteafd_loader_placement::placement::planner::ComponentKind::ResidentWeight(_)))
                    .map(|component| component.bytes.at(1)).collect::<Result<Vec<_>, _>>()?
                    .into_iter().sum::<u64>();
                assert_eq!(charge, (served.bytes() as u64).div_ceil(2 << 20) * (2 << 20));
                let embedding = layout.operands.iter().find(|o| o.name == "model.embed_tokens.weight")
                    .map_or(0, |o| o.allocation_bytes);
                assert_eq!(served.payload_bytes() as u64, admitted.resident_weights.0 + contract.rope_tables.allocation_bytes
                    + if entry { embedding } else { 0 }, "ranks {ranks} rank {rank}: served payload owners");
                assert_eq!(admitted.weight_arenas[0].1.0, admitted.resident_weights.0 + if entry { embedding } else { 0 });
            }
        }
        for depth in 1..=cfg.mtp {
            let layout = RankWeightLayout::mtp_from_contract(&checkpoint, &contract, depth)?;
            assert_eq!(RankWeightLayout::mtp_weight_charge(&checkpoint, &contract, depth)?,
                (layout.mtp_arena(0)?.bytes() as u64).div_ceil(2 << 20) * (2 << 20), "predictor depth {depth}");
        }
        Ok(())
    }

    #[test]
    fn exl3_draft_prices_cover_every_min_rank_and_actual_onboarding_home() -> Result<()> {
        use cuteafd_loader::plan::testing;
        use cuteafd_loader_placement::placement::*;
        use cuteafd_loader_plan::{plan, plan::layout::LayoutOptions, plan::ExpertPlacement, plan::PlanOptions};
        let fixture = tempfile::tempdir()?;
        testing::write_step5_exl3_snapshot(fixture.path());
        let manifest = testing::step5_native_manifest(fixture.path());
        let checkpoint = Checkpoint::inventory(fixture.path())?;
        let cfg = Config::parse(&checkpoint)?;
        for (gpus, sparks, pool, native_mtp) in [
            (1, 3, None, false), (2, 6, None, true),
        ] {
            let report = testing::plan(fixture.path(), &PlanOptions {
                placement: ExpertPlacement::from_spark_ranks(sparks),
                draft_ownership: Some(if native_mtp { plan::spec::DraftOwnership::NativeMtp }
                    else { plan::spec::DraftOwnership::None }),
                layout: Some(LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                    rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus], workspace_manifest: Some(manifest.clone()),
                    pool_tokens: pool, context_tokens: pool.unwrap_or(1 << 20),
                    ..Default::default() }), ..Default::default()
            })?;
            assert!(report.wip_launchable(), "{:?}", report.hints);
            let memory = report.memory_layout.as_ref().context("Step fixture memory layout")?;
            let rtx_free = memory.devices.iter().filter(|device|
                device.kind == cuteafd_core::memory_layout::DeviceKind::Rtx)
                .map(|device| device.free_bytes()).collect::<Vec<_>>();
            eprintln!("Step draft {gpus}+{sparks} MTP={native_mtp} requested pool {pool:?}: pool {}, RTX free bytes {rtx_free:?}, notes {:?}, hints {:?}",
                memory.pool_tokens, memory.notes, report.hints);
            let placement = report.solver_placement.as_ref().context("Step fixture placement")?;
            let onboarded = placement.layers.iter().enumerate().filter_map(|(layer, assignment)|
                matches!(assignment.experts, ExpertHome::RtxWhole { .. } | ExpertHome::RtxTp2).then_some(layer))
                .collect::<Vec<_>>();
            if gpus == 2 || pool.is_some() {
                assert!(!onboarded.is_empty(), "roomy fixture must exercise RTX onboarding");
            }
            let spec = HopSpec { storage: HopStorage::ReceiveSlots, row_bytes: (H * 4) as u64,
                rows: 64, lanes: 1, entry_gpu: 0, head_gpu: 0, terminal: TerminalHome::AttentionOwner };
            let ownership = ExecutionOwnership::new(&cfg, gpus, LayerExecutionPlan::new(placement, spec)?)?
                .with_onboarded(onboarded.clone())?;
            assert_exl3_draft_prices(gpus, sparks, &ownership)?;
        }
        Ok(())
    }

    #[test]
    fn exl3_draft_prices_filter_onboarded_layers_and_require_all_rank_reports() -> Result<()> {
        use cuteafd_loader_placement::placement::*;
        let cfg = config();
        for (gpus, sparks, onboarded) in [(1, 3, vec![]), (1, 3, vec![3]), (2, 6, vec![3, 7])] {
            let modes = (0..cfg.layers).map(|layer| {
                if gpus == 2 && !cfg.full[layer] { LayerMode::HeadSplit }
                else { LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner } }
            }).collect::<Vec<_>>();
            let spec = HopSpec { storage: HopStorage::ReceiveSlots, row_bytes: (H * 4) as u64,
                rows: 64, lanes: 1, entry_gpu: 0, head_gpu: 0, terminal: TerminalHome::AttentionOwner };
            let ownership = ExecutionOwnership::for_modes(&cfg, gpus, &modes, spec)?
                .with_onboarded(onboarded)?;
            assert_exl3_draft_prices(gpus, sparks, &ownership)?;
        }
        Ok(())
    }

    fn assert_exl3_draft_prices(gpus: usize, sparks: usize, ownership: &ExecutionOwnership) -> Result<()> {
        use cuteafd_transport::worker_selection::{ExpertGroupingSelector,
            InstalledExpertGrouping, InstalledExpertVariant, WorkerIdentity, WorkerSelection};
        let onboarded = ownership.onboarded_layers();
        let remote = (3..91).filter(|&layer| !ownership.onboarded(layer)).collect::<Vec<_>>();
        let identity: WorkerIdentity = serde_json::from_value(serde_json::json!({
            "checkpoint": "0".repeat(64), "geometry": [4096, 352, 8, 1536, 91],
            "world": sparks,
        }))?;
        let loaded = WorkerSelection::new(identity.clone(), &remote)?;
        let variants = cuteafd_core::Exl3RowPolicy::Nearest.capacities(64)?.into_iter()
            .map(|capacity| InstalledExpertVariant::from_queries(capacity as usize, |_| Ok(16))?
                .with_arithmetic_routes(|_| Ok(Some((1, capacity as usize)))))
            .collect::<Result<Vec<_>>>()?;
        let reports = (0..sparks).map(|rank| InstalledExpertGrouping::new(loaded.clone(), rank, 64,
            ExpertGroupingSelector::Exl3Nearest, variants.clone())).collect::<Result<Vec<_>>>()?;
        for (rank, installed) in reports.iter().enumerate() {
            for &layer in &remote { installed.validate_for(&identity, rank, 64, layer..layer + 1)?; }
            assert!(installed.weight_read_bytes().is_err(), "EXL3 must not fabricate FP8 descriptors");
        }
        let inputs = spark_packing_inputs(ownership, |layer| {
            assert!(!ownership.onboarded(layer), "RTX layers must never query Spark packing reports");
            Ok(false)
        })?;
        assert_eq!(inputs.iter().map(|&(layer, _)| layer).collect::<Vec<_>>(), remote);
        let known_cap = cuteafd_core::Exl3RowPolicy::Nearest.capacities(64)?[0] as usize;
        assert_eq!(packed_route_cap(64, &reports, &inputs), known_cap);
        assert!(known_cap > 0, "known arithmetic routes must permit packing");
        if let Some(&layer) = onboarded.first() {
            let mut invalid = inputs.clone();
            invalid.push((layer, false));
            assert_eq!(packed_route_cap(64, &reports, &invalid), 0,
                "an onboarded layer has no Spark report; filter it before computing the cap");
        }
        eprintln!("Step draft {gpus} RTX + {sparks} Sparks: {} Local, {} Remote; all ranks covered", onboarded.len(), remote.len());
        Ok(())
    }

    #[test]
    fn routed_request_preserves_admitted_version_and_owned_row_metadata() -> Result<()> {
        let rows = vec![ExpertProtocolV2RowDescriptor { row_id: 0,
            source_kind: ExpertV2SourceKind::Decode, source_request_id: 7,
            token_position: 1234, route_offset: 0, route_count: 8 }];
        let routes = (0..8).map(|expert| ExpertProtocolV2RouteEntry {
            row_index: 0, expert_id: expert, gate_weight: 0.125 }).collect::<Vec<_>>();
        let wire = bytes::Bytes::from(vec![0; H * 2]);
        let request = expert_request(39, 812, 88, ExpertV2Dtype::Bf16, rows.clone(), routes.clone(), wire.clone())?;
        assert_eq!((request.header.request_id, request.header.placement_version, request.header.layer_id), (39, 812, 88));
        assert_eq!(request.rows, rows);
        let fp8 = expert_request(40, 812, 3, ExpertV2Dtype::Fp8E4m3Ue8m0K32,
            rows.clone(), routes.clone(), vec![0; H + H / 32].into())?;
        assert_eq!(fp8.header.hidden_dtype, ExpertV2Dtype::Fp8E4m3Ue8m0K32);
        assert_eq!(fp8.header.hidden_row_stride_bytes, (H + H / 32) as u32);
        assert_ne!(request.header.flags & EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16, 0);
        for (id, version, layer) in [(0, 812, 88), (39, 0, 88), (39, 812, 2), (39, 812, 91)] {
            assert!(expert_request(id, version, layer, ExpertV2Dtype::Bf16, rows.clone(), routes.clone(), wire.clone()).is_err());
        }
        Ok(())
    }

    #[test]
    fn bootstrap_matches_checkpoint_ingress_and_widest_wire() -> Result<()> {
        use super::super::experts::StepExperts;
        use cuteafd_loader_placement::formats::fp8_experts::ExpertFormat;
        for (format, dtype, row_bytes) in [
            (StepExperts::Exl3(vec![4, 6], cuteafd_loader_io::Exl3Codebook::Mcg), ExpertV2Dtype::Fp8E4m3Ue8m0K32, H + H / 32),
            (StepExperts::Native(ExpertFormat::Fp8Block128), ExpertV2Dtype::Bf16, H * 2),
            (StepExperts::Native(ExpertFormat::Nvfp4), ExpertV2Dtype::Bf16, H * 2),
        ] {
            for rows in [1, 64, 640, 2752, 4096] {
                let shape = bootstrap_shape(rows, &format)?;
                assert_eq!(shape.hidden_dtype, dtype);
                assert_eq!(shape.hidden_row_stride_bytes as usize, row_bytes);
                assert_eq!(shape.hidden_payload_bytes as usize, rows * row_bytes);
                assert_eq!(shape.row_count as usize, rows);
                assert_eq!(shape.route_count as usize, rows * 8);
                assert_ne!(shape.flags & EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16, 0);
                for kind in [ExpertV2SourceKind::Decode, ExpertV2SourceKind::Prefill] {
                    let descriptors = (0..rows as u32).map(|row| ExpertProtocolV2RowDescriptor {
                        row_id: row as u64, source_kind: kind, source_request_id: 1,
                        token_position: row as u64, route_offset: row * 8, route_count: 8,
                    }).collect();
                    let routes = (0..rows * 8).map(|i| ExpertProtocolV2RouteEntry {
                        row_index: (i / 8) as u32, expert_id: (i % 288) as u32, gate_weight: 0.0,
                    }).collect();
                    let real = expert_request(1, 17, 88, dtype, descriptors, routes,
                        vec![0; rows * row_bytes].into())?;
                    let real = cuteafd_transport::SparkSessionShape::from_request(&real)?;
                    assert_eq!(shape.request_wire_bytes, real.request_wire_bytes);
                    assert!(shape.response_wire_bytes >= real.response_wire_bytes);
                }
            }
            for rows in [0, 4097] { assert!(bootstrap_shape(rows, &format).is_err()); }
        }
        Ok(())
    }

    #[test]
    fn request_identities_are_checked_and_never_zero() -> Result<()> {
        for ordinal in 0..1024 { assert_eq!(request_identity(ordinal)?, ordinal + 1); }
        assert_eq!(request_identity(u64::MAX - 1)?, u64::MAX);
        assert!(request_identity(u64::MAX).is_err());
        Ok(())
    }

    #[test]
    fn grouped_terminal_phases_attempt_both_owners_and_abort_before_draining() {
        for fault in [None, Some("abort"), Some("ranks"), Some("links"), Some("copies")] {
            for cancelled in [false, true] {
                let events = RefCell::new(Vec::new());
                let phase = |name| collect_lane_results((0..2).map(|lane| {
                    events.borrow_mut().push((name, lane));
                    ensure!(fault != Some(name) || lane != 0, "injected {name} failure");
                    Ok(())
                }));
                let shutdown = || pair::teardown(&mut pair::Teardown {
                    abort: || phase("abort"), ranks: || phase("ranks"),
                    links: || phase("links"), copies: || phase("copies"),
                    graphs: || Ok(()),
                    finish: |drained| events.borrow_mut().push((if drained { "drained" } else { "retained" }, 2)),
                });
                if cancelled {
                    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let _: Result<()> = pair::submit_scoped(|| Ok(()), shutdown, |_| {
                            panic!("injected submission cancellation")
                        });
                    })).is_err());
                } else {
                    let result: Result<()> = pair::submit_scoped(|| Ok(()), shutdown, |_| {
                        anyhow::bail!("injected submission failure")
                    });
                    assert!(result.is_err());
                }
                let mut expected = vec![("abort", 0), ("abort", 1)];
                if fault != Some("abort") { expected.extend([("ranks", 0), ("ranks", 1)]); }
                expected.extend([("links", 0), ("links", 1)]);
                if !matches!(fault, Some("abort" | "ranks" | "links")) {
                    expected.extend([("copies", 0), ("copies", 1)]);
                }
                expected.push((if fault.is_none() { "drained" } else { "retained" }, 2));
                assert_eq!(*events.borrow(), expected, "fault={fault:?} cancelled={cancelled}");
            }
        }
    }

    #[test]
    fn single_rank_target_uses_common_pipeline() -> Result<()> {
        use cuteafd_loader_placement::placement::*;
        let cfg = config();
        let modes = vec![LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner }; cfg.layers];
        let spec = HopSpec { storage: HopStorage::ReceiveSlots, row_bytes: (H * 4) as u64,
            rows: 64, lanes: 1, entry_gpu: 0, head_gpu: 0, terminal: TerminalHome::AttentionOwner };
        let placement = Placement { pool_tokens: 0, pool_limits: PoolLimits(vec![]),
            attention_placement: AttentionPlacement::Layers, attention_by_kind: vec![], peer_row_bytes: 0,
            onboard_layers: 0, max_pool_tokens_no_onboard: None, layers: modes.iter().map(|&mode| LayerAssignment { mode, experts: ExpertHome::Spark }).collect(),
            movables: vec![], expert_ranges: vec![], residual: residual_homes(&modes, &spec)?,
            hops: plan_hops(&modes, &spec)?, tp2: None, draft_experts: None, items: vec![] };
        let ownership = ExecutionOwnership::new(&cfg, 1, LayerExecutionPlan::new(&placement, spec)?)?;
        let trace = Trace { ownership, host: RefCell::new(HostSchedule::default()),
            heads: Cell::new(0), waves: Cell::new(0) };
        let local = Exchange::Local(Cell::new(TerminalState::Active));
        for order in [LaneOrder::Independent, LaneOrder::OrderedChunks] {
            pair::submit_scoped(|| local.require_live(), || Ok(()), |scope|
                crate::shared::peer_split::attention::layer_pipeline_selected_instances(scope, trace.ownership.execution(), &[&local],
                    &[0], order, &[64], &mut [Recorder(&trace)]))?;
        }
        assert_eq!(trace.heads.get(), 0);
        assert_eq!(trace.waves.get(), 176);
        assert!(trace.ownership.execution().hops().is_empty());
        check_host(&trace.host.borrow()).map_err(anyhow::Error::msg)?;
        Ok(())
    }

    #[test]
    fn one_lane_native_plan_orders_host_syncs_hops_and_routed_replies_across_odd_head_passes() -> Result<()> {
        let trace = Trace { ownership: super::super::golden::split_ownership(&config(), 64)?,
            host: RefCell::new(HostSchedule::default()), heads: Cell::new(0), waves: Cell::new(0) };
        for pass in 0..2 {
            pair::submit_scoped(|| Ok(()), || Ok(()), |scope| {
                layer_pipeline_with(scope, trace.ownership.execution(), &trace,
                    LaneOrder::Independent, &[64], &mut [Recorder(&trace)])
            })?;
            assert_eq!(trace.heads.get(), (pass + 1) * 69);
            assert_eq!(trace.waves.get(), (pass + 1) * 88);
            check_host(&trace.host.borrow()).map_err(anyhow::Error::msg)?;
        }
        check_submission_faults(&trace.host.borrow().streams()).map_err(anyhow::Error::msg)?;
        Ok(())
    }
}

#[cfg(test)]
mod admission_tests {
    use super::*;

    #[test]
    fn native_workspace_is_charged_once() -> Result<()> {
        let plan = RankAdmission { immutable: 1_000_000, workspace: 123_456 };
        assert_eq!(plan.check(1_123_456, &[])?, 1_123_456);
        assert!(plan.check(1_123_455, &[]).is_err());
        Ok(())
    }

    #[test]
    fn final_head_only_adds_private_scratch_and_reuses_workspace() -> Result<()> {
        let head = super::super::head::tests::admission_plan(64);
        let base = RankAdmission { immutable: 1000, workspace: 2000 };
        let plan = base.with_head(&head, 0)?;
        assert_eq!(head.private_scratch_bytes()?, 0);
        assert_eq!(plan.immutable, base.immutable);
        assert_eq!(plan.bytes()?, base.immutable + head.workspace_bytes());
        assert!(plan.check(plan.bytes()? - 1, &[]).is_err());
        assert!(RankAdmission { immutable: u64::MAX, workspace: 0 }.with_head(&head, 0)?.bytes().is_err());
        assert_eq!(RankAdmission { immutable: 0, workspace: u64::MAX }.with_head(&head, 0)?.workspace, u64::MAX);
        let projection = 257_851_656;
        let head = super::super::head::tests::admission_plan(3 * 2752);
        let layer = cuteafd_loader_step5::plan::families::step5::native::layer_workspace(2752, 3 * 2752, true, 64)?;
        let base = RankAdmission { immutable: 0, workspace: layer + projection };
        let runtime = base.with_head(&head, projection)?;
        let offline = cuteafd_loader_step5::plan::families::step5::native::with_arena_phase(
            base.workspace, projection, head.workspace_bytes())?;
        assert_eq!(runtime.workspace, offline);
        assert_eq!(runtime.workspace - projection, layer.max(head.workspace_bytes()));
        assert!(layer > head.workspace_bytes(), "bounded head no longer dominates the layer arena");
        Ok(())
    }

    #[test]
    fn all_ranks_are_admitted_before_the_allocation_callback() -> Result<()> {
        let admission = [RankAdmission { immutable: 100, workspace: 20 },
            RankAdmission { immutable: 200, workspace: 30 }];
        let calls = std::cell::Cell::new(0);
        let allocate = || { calls.set(calls.get() + 1); Ok(()) };
        // Rank zero fits, but rank one must fail without loading either rank.
        assert!(admit_native(&admission, &[120, 229], &[0, 0], allocate).is_err());
        assert_eq!(calls.get(), 0);
        assert!(admit_native(&admission, &[120, 230], &[0, 1], allocate).is_err());
        assert_eq!(calls.get(), 0);
        admit_native(&admission, &[127, 239], &[7, 9], allocate)?;
        assert_eq!(calls.get(), 1);
        Ok(())
    }

    #[test]
    fn rank_inventory_rejects_missing_and_fake_ranks_before_allocation() -> Result<()> {
        for ranks in 1..=2 {
            validate_rank_inventory(ranks, &[ranks, ranks, ranks])?;
            for length in 0..=3 {
                if length != ranks { assert!(validate_rank_inventory(ranks, &[ranks, length]).is_err()); }
            }
        }
        assert!(validate_rank_inventory(0, &[]).is_err());
        assert!(validate_rank_inventory(3, &[3]).is_err());
        let admission = [RankAdmission { immutable: 100, workspace: 20 }];
        let calls = Cell::new(0);
        let allocate = || { calls.set(calls.get() + 1); Ok(()) };
        assert!(admit_native(&admission, &[119], &[0], allocate).is_err());
        assert!(admit_native(&admission, &[120, 120], &[0], allocate).is_err());
        assert_eq!(calls.get(), 0);
        admit_native(&admission, &[120], &[0], allocate)?;
        assert_eq!(calls.get(), 1);
        Ok(())
    }

    /// #2544: the TP2 pair is primed while binding, before the execution (and
    /// so any step that could queue a peer wait) exists.
    #[test]
    fn tp2_pair_is_primed_before_execution_exists() {
        let source = include_str!("execution.rs").split("#[cfg(test)]").next().unwrap();
        let bind = source.split("    fn bind(checkpoint: &'a Checkpoint").nth(1).unwrap();
        let primed = bind.find("onboard.prime(&devices, unit, &scratch_layout(unit))?").expect("bind primes the pair");
        assert!(primed < bind.find("Some(onboard)").unwrap() && primed < bind.find("let execution = Self {").unwrap());
        let prime = source.split("    fn prime(&self, devices: &[Device<'a>]").nth(1).unwrap().split("\n    }\n").next().unwrap();
        assert!(prime.contains("for rank in 0..2") && prime.contains("self.pair.prime(rank,"));
        assert!(
            prime.contains("SharedHalf::Bf16(std::ptr::null()), self.partial[rank].buffer.ptr")
                && !prime.contains("self.incoming"),
            "Tp2Onboard::prime must pass the same null shared half as tp2_ffn (#947)"
        );
    }

    #[test]
    fn local_protocol_rejects_peer_operations_and_terminal_reuse() -> Result<()> {
        let local = Exchange::Local(Cell::new(TerminalState::Active));
        local.require_live()?;
        assert!(local.peer().is_err());
        assert!(local.push_entry(0, std::ptr::null(), std::ptr::null_mut(), 1).is_err());
        assert!(local.wait_entry(0).is_err());
        assert!(local.send(0, 1, std::ptr::null(), 1).is_err());
        local.publish_abort()?;
        assert_eq!(local.terminal_state(), TerminalState::Aborting);
        local.publish_abort()?;
        assert_eq!(local.terminal_state(), TerminalState::Aborting);
        assert!(local.require_live().is_err());
        local.finish_terminal(true);
        assert_eq!(local.terminal_state(), TerminalState::Drained);
        local.publish_abort()?;
        assert!(local.require_live().is_err());
        let failed = Exchange::Local(Cell::new(TerminalState::Active));
        failed.publish_abort()?;
        failed.finish_terminal(false);
        assert_eq!(failed.terminal_state(), TerminalState::Retained);
        assert!(failed.require_live().is_err());
        assert!(failed.publish_abort().is_err());
        Ok(())
    }

    #[test]
    fn native_admission_refuses_underbudget_and_overflow() {
        let plan = RankAdmission { immutable: 100, workspace: 20 };
        assert!(plan.check(119, &[]).is_err());
        assert!(plan.check(120, &[1]).is_err());
        assert!(plan.check(u64::MAX, &[u64::MAX]).is_err());
        assert!(RankAdmission { immutable: u64::MAX, workspace: 1 }.bytes().is_err());
    }
}

/// Unit schedules against the real per-rank arena layout. Units own disjoint
/// rows of every per-row plane (the shared prefill contract); hooks write
/// their own planes, and one unit's live bytes must survive every other
/// unit's hooks: attention planes until its own begin, a routed wave's INPUT,
/// SHARED and ROUTED (including the peer's replicated reply) until its
/// finish, and each layer's OUTPUT until its next attention.
#[cfg(test)]
mod unit_overwrite_tests {
    use cuteafd_loader_step5::plan::families::step5::native;
    use std::ops::Range;

    const CHUNK: usize = 2048;
    const LAYERS: usize = 92;

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Mode { Split, Whole(usize) }
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Hook { Attention, Begin, Finish, Head }

    fn full(layer: usize) -> bool { layer % 4 == 3 }
    fn routed(layer: usize) -> bool { (3..91).contains(&layer) }
    fn heads(mode: Mode) -> usize { if mode == Mode::Split { 32 } else { 64 } }
    fn owns(mode: Mode, rank: usize) -> bool { mode == Mode::Split || mode == Mode::Whole(rank) }

    /// Byte ranges in one rank's arena, per row when the plane scales with rows.
    #[derive(Clone)]
    struct Plane { offset: usize, bytes: usize, stride: Option<usize> }
    impl Plane {
        fn rows(&self, rows: &Range<usize>) -> Range<usize> {
            match self.stride {
                Some(stride) => self.offset + rows.start * stride..self.offset + rows.end * stride,
                None => self.offset..self.offset + self.bytes,
            }
        }
    }

    fn planes(layout: &[(usize, usize)], base: usize, half: &[(usize, usize)]) -> Vec<Plane> {
        layout.iter().zip(half).map(|(&(offset, bytes), &(_, small))|
            Plane { offset: base + offset, bytes, stride: (bytes == 2 * small).then(|| bytes / CHUNK) }).collect()
    }

    fn sequential(sizes: &[usize]) -> Vec<(usize, usize)> {
        let mut next = 0;
        sizes.iter().map(|&bytes| { let at = next; next = (next + bytes).div_ceil(16) * 16; (at, bytes) }).collect()
    }

    fn attention(layer: usize, mode: Mode, rows: usize) -> Vec<usize> {
        if full(layer) { native::csa_planes(rows).unwrap().to_vec() }
        else { native::swa_planes(rows, heads(mode)).unwrap().to_vec() }
    }

    /// Per rank and layer: attention planes and FFN planes with the
    /// routed live indices (OUTPUT, INPUT, SHARED, ROUTED) or dense (OUTPUT, INPUT).
    struct Layout { attention: Vec<Vec<Vec<Plane>>>, ffn: Vec<Vec<Vec<Plane>>>, head: Vec<Plane> }

    fn layout(modes: &[Mode], shared_region: bool) -> Layout {
        let mut out = Layout { attention: vec![vec![]; 2], ffn: vec![vec![]; 2], head: vec![] };
        for rank in 0..2 {
            let largest = (0..LAYERS).filter(|&l| owns(modes[l], rank))
                .map(|l| native::attention_bytes(CHUNK, full(l), heads(modes[l])).unwrap() as usize).max().unwrap();
            for (layer, &mode) in modes.iter().enumerate() {
                let sizes = attention(layer, mode, CHUNK);
                let half = attention(layer, mode, CHUNK / 2);
                out.attention[rank].push(planes(&sequential(&sizes), 0, &sequential(&half)));
                let own = native::plane_bytes(&sizes).unwrap() as usize;
                let (ffn, ffn_half) = match (routed(layer), shared_region) {
                    (true, true) => (native::routed_layout(CHUNK, CHUNK, full(layer)).unwrap().to_vec(),
                        native::routed_layout(CHUNK / 2, CHUNK / 2, full(layer)).unwrap().to_vec()),
                    (false, true) => (native::dense_layout(CHUNK, CHUNK).unwrap().to_vec(),
                        native::dense_layout(CHUNK / 2, CHUNK / 2).unwrap().to_vec()),
                    (true, false) => (sequential(&native::routed_planes(CHUNK).unwrap()), sequential(&native::routed_planes(CHUNK / 2).unwrap())),
                    (false, false) => (sequential(&native::dense_planes(CHUNK).unwrap()), sequential(&native::dense_planes(CHUNK / 2).unwrap())),
                };
                out.ffn[rank].push(planes(&ffn, if shared_region { largest } else { own }, &ffn_half));
            }
        }
        let rows = native::head_rows(CHUNK);
        out.head = planes(&sequential(&native::head_planes(rows).unwrap()), 0, &sequential(&native::head_planes(rows).unwrap()));
        out
    }

    const ROUTED_LIVE: [usize; 3] = [0, 8, 9];
    const OUTPUT: [usize; 2] = [13, 5];

    /// Units stream through layers with up to `inflight` routed waves open;
    /// a unit's previous FFN finishes before its own next attention, and its
    /// attention is followed by its own begin before any other attention.
    fn schedule(units: usize, inflight: usize) -> Vec<(Hook, usize, usize)> {
        let mut actions = Vec::new();
        let mut pending: std::collections::VecDeque<(usize, usize)> = Default::default();
        for layer in 0..LAYERS {
            for unit in 0..units {
                if let Some(at) = pending.iter().position(|&(l, u)| u == unit && l + 1 == layer) {
                    for (l, u) in pending.drain(..=at) { actions.push((Hook::Finish, l, u)); }
                }
                actions.push((Hook::Attention, layer, unit));
                if routed(layer) && pending.len() == inflight {
                    let (l, u) = pending.pop_front().unwrap();
                    actions.push((Hook::Finish, l, u));
                }
                actions.push((Hook::Begin, layer, unit));
                if routed(layer) { pending.push_back((layer, unit)); } else { actions.push((Hook::Finish, layer, unit)); }
            }
        }
        actions.extend(pending.drain(..).map(|(l, u)| (Hook::Finish, l, u)));
        actions.push((Hook::Head, LAYERS, units - 1));
        actions
    }

    fn overlaps(a: &Range<usize>, b: &Range<usize>) -> bool { a.start < b.end && b.start < a.end }

    /// First hazard: a write by one unit over another unit's live bytes.
    fn replay(modes: &[Mode], layout: &Layout, units: usize, inflight: usize) -> Option<String> {
        let width = CHUNK / units;
        let rows = |unit: usize| unit * width..(unit + 1) * width;
        // Per rank: (unit, live byte range, what).
        let mut live: Vec<Vec<(usize, Range<usize>, String)>> = vec![vec![]; 2];
        for (hook, layer, unit) in schedule(units, inflight) {
            let span = rows(unit);
            let mut writes: Vec<(usize, Range<usize>)> = Vec::new();
            let mut keep: Vec<(usize, Range<usize>, String)> = Vec::new();
            for rank in 0..2 {
                if hook == Hook::Head {
                    if rank == 0 { writes.extend(layout.head.iter().map(|p| (0, p.offset..p.offset + p.bytes))); }
                    continue;
                }
                if !owns(modes[layer], rank) { continue; }
                let attention = &layout.attention[rank][layer];
                let ffn = &layout.ffn[rank][layer];
                match hook {
                    Hook::Attention => {
                        live[rank].retain(|(u, _, what)| *u != unit || !what.starts_with("output"));
                        writes.extend(attention.iter().map(|p| (rank, p.rows(&span))));
                        keep.extend(attention.iter().enumerate().map(|(i, p)| (rank, p.rows(&span), format!("attention {layer} plane {i}"))));
                    }
                    Hook::Begin => {
                        live[rank].retain(|(u, _, what)| *u != unit || !what.starts_with("attention"));
                        let local: Vec<usize> = if routed(layer) { vec![0, 1, 2, 3, 4, 5, 6, 7, 8] } else { (0..6).collect() };
                        writes.extend(local.iter().map(|&i| (rank, ffn[i].rows(&span))));
                        if routed(layer) {
                            keep.extend(ROUTED_LIVE.iter().map(|&i| (rank, ffn[i].rows(&span), format!("wave {layer} plane {i}"))));
                        } else {
                            keep.push((rank, ffn[5].rows(&span), format!("output {layer}")));
                        }
                    }
                    Hook::Finish if routed(layer) => {
                        live[rank].retain(|(u, _, what)| *u != unit || !what.starts_with(&format!("wave {layer} ")));
                        // ROUTED lands from the intake or the peer's replication.
                        writes.extend([9, 10, 11, 12, 13].iter().map(|&i| (rank, ffn[i].rows(&span))));
                        keep.push((rank, ffn[OUTPUT[0]].rows(&span), format!("output {layer}")));
                    }
                    Hook::Finish | Hook::Head => {}
                }
            }
            for (rank, range) in &writes {
                if let Some((other, _, what)) = live[*rank].iter().find(|(u, held, _)| *u != unit && overlaps(held, range)) {
                    return Some(format!("{hook:?} layer {layer} unit {unit} rank {rank} overwrites unit {other} {what}"));
                }
            }
            live.iter_mut().for_each(|rank| rank.retain(|(u, _, what)| *u != unit
                || !(hook == Hook::Attention && what.starts_with("attention"))));
            for (rank, range, what) in keep { live[rank].push((unit, range, what)); }
        }
        None
    }

    fn modes(contiguous: bool) -> Vec<Mode> {
        let csa: Vec<usize> = (0..LAYERS).filter(|&l| full(l)).collect();
        (0..LAYERS).map(|layer| if !full(layer) { Mode::Split } else {
            let ordinal = csa.iter().position(|&l| l == layer).unwrap();
            Mode::Whole(if contiguous { usize::from(ordinal >= csa.len() / 2) } else { ordinal % 2 })
        }).collect()
    }

    #[test]
    fn shared_ffn_region_survives_csa_transitions_and_replicated_replies() {
        for contiguous in [true, false] {
            let modes = modes(contiguous);
            let shared = layout(&modes, true);
            for (units, inflight) in [(1, 1), (2, 1), (3, 1), (2, 2), (3, 2), (4, 2), (4, 3)] {
                assert_eq!(replay(&modes, &shared, units, inflight), None,
                    "{units} units, {inflight} in flight, contiguous={contiguous}");
            }
            // The per-kind layout (FFN after each layer's own attention) loses
            // live rows as soon as two units interleave across layer kinds.
            let old = layout(&modes, false);
            assert_eq!(replay(&modes, &old, 1, 1), None);
            let hazard = replay(&modes, &old, 2, 1).expect("per-kind offsets must be caught");
            assert!(hazard.contains("overwrites unit"), "{hazard}");
        }
    }

    /// The executor's startup check: the peer's replicated routed reply never
    /// lands in storage a previous replication used without a head exchange
    /// in between. Region offsets must keep CSA and head-split replies apart.
    #[test]
    fn replicated_replies_never_reuse_storage_without_a_head_exchange() {
        for contiguous in [true, false] {
            let modes = modes(contiguous);
            for (shared, expect) in [(true, true), (false, true)] {
                let layout = layout(&modes, shared);
                let mut pending: Vec<(usize, usize, usize)> = Vec::new(); // (layer, destination rank, offset)
                let mut ok = true;
                for (layer, &mode) in modes.iter().enumerate() {
                    if mode == Mode::Split { pending.clear(); }
                    if !routed(layer) { continue; }
                    // Entry is GPU0: head-split layers and GPU1-owned layers replicate to GPU1.
                    let destination = match mode { Mode::Split => 1, Mode::Whole(1) => 1, _ => continue };
                    let offset = layout.ffn[destination][layer][9].offset;
                    if pending.iter().any(|&(_, rank, at)| rank == destination && at == offset) { ok = false; }
                    pending.push((layer, destination, offset));
                }
                assert_eq!(ok, expect, "shared={shared} contiguous={contiguous}");
            }
        }
    }

    #[test]
    fn schedule_finishes_each_unit_before_its_next_attention() {
        for (units, inflight) in [(1, 1), (3, 1), (3, 2), (4, 3)] {
            let mut done = vec![vec![false; LAYERS]; units];
            let mut open = 0usize;
            let mut last_attention: Option<usize> = None;
            for (hook, layer, unit) in schedule(units, inflight) {
                match hook {
                    Hook::Attention => {
                        assert!(layer == 0 || done[unit][layer - 1]);
                        assert!(last_attention.is_none(), "attention before the previous unit's begin");
                        last_attention = Some(unit);
                    }
                    Hook::Begin => {
                        assert_eq!(last_attention.take(), Some(unit));
                        if routed(layer) { open += 1; assert!(open <= inflight); }
                    }
                    Hook::Finish => { if routed(layer) { open -= 1; } done[unit][layer] = true; }
                    Hook::Head => assert!(done.iter().all(|unit| unit.iter().all(|&d| d))),
                }
            }
        }
    }
}

/// The real executor schedule (`prefill_schedule`) against the real unit
/// layout: attention and FFN scratch are hook-local (one unit, offset zero),
/// live FFN planes hold every unit's rows at its offset, and each unit slot
/// owns a hop lane. No hook writes bytes another unit still needs: live FFN
/// rows between a send and its land, and a unit's residual (its FFN OUTPUT
/// rows, or its hop receive slot) until its next attention copies it out.
#[cfg(test)]
mod executor_schedule_tests {
    use crate::shared::prefill_pipeline::{prefill_schedule, prefill_units, FfnRoute, Step, Unit};
    use cuteafd_loader_step5::plan::families::step5::native;
    use std::ops::Range;

    const LAYERS: usize = 92;
    fn full(layer: usize) -> bool { layer % 4 == 3 }
    fn routed(layer: usize) -> bool { (3..91).contains(&layer) }

    fn overlaps(a: &Range<usize>, b: &Range<usize>) -> bool { a.start < b.end && b.start < a.end }

    /// One rank's arena: [attention region | FFN region]; hop receive slots by
    /// (lane, parity) are separate buffers, keyed past the arena.
    /// Planes are admitted for `unit_rows x waves`; a call may run a shorter span.
    fn check(unit_rows: usize, waves: usize, rows: usize) -> Result<(), String> {
        check_with(unit_rows, waves, rows, true, true)
    }

    /// `hop_lanes`: one hop lane per unit slot; `unit_rows_live`: live FFN planes
    /// addressed at the unit's rows. Either off is a known hazard (controls).
    fn check_with(unit_rows: usize, waves: usize, rows: usize, hop_lanes: bool, unit_rows_live: bool)
        -> Result<(), String> {
        let span = unit_rows * waves;
        let attention = native::attention_bytes(unit_rows, true, 64).unwrap() as usize;
        let ffn = |layer: usize| if routed(layer) {
            native::routed_layout(unit_rows, span, full(layer)).unwrap().to_vec()
        } else { native::dense_layout(unit_rows, span).unwrap().to_vec() };
        let live = |layer: usize, plane: usize| if routed(layer) { native::routed_live(plane) } else { native::dense_live(plane) };
        let rows_of = |layer: usize, plane: usize, range: &Range<usize>, bytes: usize| -> Range<usize> {
            let base = attention + ffn(layer)[plane].0;
            if live(layer, plane) && unit_rows_live { let stride = bytes / span; base + range.start * stride..base + range.end * stride }
            else if live(layer, plane) { let stride = bytes / span; base..base + range.len() * stride }
            else { base..base + bytes }
        };
        let units = prefill_units(rows, unit_rows, waves, 64).map_err(|e| e.to_string())?.into_iter().enumerate()
            .map(|(index, rows)| Unit { index, sequence: 0, segments: Vec::new(), rows, layers: 0..LAYERS, slot: index % waves, barrier: false })
            .collect::<Vec<_>>();
        let routes = (0..LAYERS).map(|l| if routed(l) { FfnRoute::Spark } else { FfnRoute::Local }).collect::<Vec<_>>();
        let steps = prefill_schedule(&routes, &units, waves).map_err(|e| e.to_string())?;
        // (unit, bytes, what) held live across hooks.
        let mut held: Vec<(usize, Range<usize>, String)> = Vec::new();
        let hop = |slot: usize, parity: usize| { let at = 1 << 40 | (slot << 8 | parity) << 24; at..at + unit_rows * 16384 };
        let mut hop_parity = vec![0usize; units.len()];
        for step in steps {
            let (unit, writes, keep, release): (usize, Vec<Range<usize>>, Vec<(Range<usize>, String)>, &str) = match step {
                Step::Attention { layer, unit } => {
                    let u = &units[unit];
                    // Copy the residual into hook-local attention input; a hop
                    // before a head-split group lands in this unit's lane.
                    let mut writes = vec![0..attention];
                    let mut keep = Vec::new();
                    if layer % 4 == 0 && layer > 0 {
                        let slot = hop(if hop_lanes { u.slot } else { 0 }, hop_parity[unit] % 2);
                        hop_parity[unit] += 1;
                        writes.push(slot.clone());
                        keep.push((slot, format!("hop {layer}")));
                    }
                    (unit, writes, keep, "output")
                }
                Step::Local { layer, unit } | Step::Send { layer, unit } => {
                    let u = &units[unit];
                    let planes = ffn(layer);
                    let writes = (0..planes.len()).map(|p| rows_of(layer, p, &u.rows, planes[p].1)).collect::<Vec<_>>();
                    let keep = if matches!(step, Step::Send { .. }) {
                        [0usize, 8, 9].iter().map(|&p| (rows_of(layer, p, &u.rows, planes[p].1), format!("wave {layer}"))).collect()
                    } else { vec![(rows_of(layer, 5, &u.rows, planes[5].1), format!("output {layer}"))] };
                    (unit, writes, keep, "attention")
                }
                Step::Land { layer, unit } => {
                    let u = &units[unit];
                    let planes = ffn(layer);
                    let writes = (9..14).map(|p| rows_of(layer, p, &u.rows, planes[p].1)).collect::<Vec<_>>();
                    (unit, writes, vec![(rows_of(layer, 13, &u.rows, planes[13].1), format!("output {layer}"))], "wave")
                }
                Step::Begin { .. } | Step::End { .. } | Step::Commit { .. } => continue,
            };
            held.retain(|(owner, _, what)| *owner != unit || !what.starts_with(release)
                && !(release == "output" && what.starts_with("hop")));
            for range in &writes {
                if let Some((other, _, what)) = held.iter().find(|(owner, bytes, _)| *owner != unit && overlaps(bytes, range)) {
                    return Err(format!("{step:?} overwrites unit {other} {what}"));
                }
            }
            held.extend(keep.into_iter().map(|(bytes, what)| (unit, bytes, what)));
        }
        Ok(())
    }

    #[test]
    fn real_schedule_never_overwrites_another_units_live_rows() {
        for (unit, waves) in [(256, 1), (256, 2), (512, 2), (1024, 2), (2048, 2), (512, 4), (1024, 3)] {
            for span in [unit * waves, unit * waves - 64 * waves] {
                check(unit, waves, span).unwrap_or_else(|error| panic!("unit {unit} x {waves}, span {span}: {error}"));
            }
        }
        // Controls: a shared hop lane, or live rows at offset zero, are caught.
        assert!(check_with(512, 2, 1024, false, true).unwrap_err().contains("hop"));
        assert!(check_with(512, 2, 1024, true, false).unwrap_err().contains("overwrites"));
        assert!(check_with(512, 1, 512, false, false).is_ok());
    }
}

/// A prefill's last unit must not stay selected on the FFN owners: whole steps
/// and the replication check address the live planes from row zero.
#[cfg(test)]
mod unit_selection_reset_tests {
    #[test]
    fn whole_steps_and_unit_prefills_reset_the_unit_selection() {
        let source = include_str!("execution.rs");
        let body = |name: &str| { let start = source.find(name).unwrap();
            &source[start..start + source[start..].find("\n    }\n").unwrap()] };
        let validate = body("fn validate_replications(&self)");
        assert!(validate.contains("self.reset_units()?;"));
        let enqueue = body("pub fn enqueue<'s");
        assert!(enqueue.contains("main.validate_replications()?;"));
        let units = body("pub fn enqueue_units<'s");
        let finish = units.find("finish_units()").unwrap();
        assert!(units[finish..].contains("main.reset_units()?;"));
    }
}

#[cfg(test)]
mod decode_extent_tests {
    use super::*;

    #[test]
    fn declared_decode_extent_matches_native_residual_and_tp2_packets() {
        use crate::shared::experts::rtx::pair::PackedRoutes;
        use cuteafd_loader_step5::plan::families::step5::admission::Tp2Exchange;
        for capacity in [32usize, 64, 2048] {
            let rows = capacity.min(64);
            for kind in [Tp2Exchange::Exl3, Tp2Exchange::Fp8] {
                let residual = rows * H * std::mem::size_of::<f32>();
                let routed = rows * H * kind.partial_bytes();
                assert_eq!(decode_peer_bytes(capacity), residual.max(routed));
                let routes = PackedRoutes::new(rows, 8);
                let input = rows * kind.input_row_bytes(H);
                assert_eq!(PackedRoutes::with_input_bytes(rows, 8, kind.input_row_bytes(H)), routes.bytes + input);
            }
        }
    }

    #[test]
    fn finish_fusion_and_coalesced_section_budget_match_1x_and_2x_step5_plans() -> Result<()> {
        use cuteafd_loader_placement::placement::*;
        let spec = HopSpec { storage: HopStorage::ReceiveSlots, row_bytes: (H * 4) as u64,
            rows: 64, lanes: 1, entry_gpu: 0, head_gpu: 0, terminal: TerminalHome::AttentionOwner };
        let build_plan = |modes: Vec<LayerMode>| -> Result<LayerExecutionPlan> {
            let placement = Placement {
                pool_tokens: 0, pool_limits: PoolLimits(vec![]),
                attention_placement: AttentionPlacement::Layers, attention_by_kind: vec![], peer_row_bytes: 0,
                onboard_layers: 0, max_pool_tokens_no_onboard: None,
                layers: modes.iter().map(|&mode| LayerAssignment { mode, experts: ExpertHome::Spark }).collect(),
                movables: vec![], expert_ranges: vec![],
                residual: residual_homes(&modes, &spec)?,
                hops: plan_hops(&modes, &spec)?,
                tp2: None, draft_experts: None, items: vec![],
            };
            Ok(LayerExecutionPlan::new(&placement, spec)?)
        };

        // 1x RTX: zero hops, every routed layer 3..90 fuses Finish into next Projection.
        let one = build_plan(vec![LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner }; 92])?;
        let mut fused_1x = 0usize;
        for layer in 3..91 {
            if plan_fuses_finish(&one, 92, 0, layer)? { fused_1x += 1; }
        }
        assert_eq!(fused_1x, 88, "1x RTX must fuse all 88 routed Finish sections into next Projection");
        assert!(!plan_fuses_finish(&one, 92, 0, 91)?, "terminal layer has no successor");

        // 2x RTX: SWA layers HeadSplit, CSA layers (l % 4 == 3) alternating Whole on GPU 0 / GPU 1.
        let mut csa_ordinal = 0usize;
        let two_modes: Vec<LayerMode> = (0..92).map(|layer| {
            if layer % 4 == 3 {
                let gpu = (csa_ordinal % 2) as u8;
                csa_ordinal += 1;
                LayerMode::Whole { gpu, ffn: FfnMode::Owner }
            } else {
                LayerMode::HeadSplit
            }
        }).collect();
        let two = build_plan(two_modes)?;
        let mut fused_2x = [0usize; 2];
        let mut unfused_2x = [0usize; 2];
        for layer in 3..91 {
            let mode = two.mode(layer)?;
            for rank in 0..2 {
                let runs = matches!(mode, LayerMode::HeadSplit)
                    || matches!(mode, LayerMode::Whole { gpu, .. } if usize::from(gpu) == rank);
                if !runs { continue; }
                if plan_fuses_finish(&two, 92, rank, layer)? {
                    fused_2x[rank] += 1;
                    assert!(!two.hops().iter().any(|h| h.at == HopPoint::BeforeLayer(layer + 1)
                        && (usize::from(h.from) == rank || usize::from(h.to) == rank)));
                } else {
                    unfused_2x[rank] += 1;
                }
            }
        }
        // 55 SWA->SWA + SWA->owned-CSA transitions fuse per rank; 22 CSA handoffs stay non-deferred.
        assert_eq!(fused_2x, [55, 55], "2x fused={fused_2x:?}, unfused={unfused_2x:?}");
        assert_eq!(unfused_2x, [22, 22]);
        let prod = include_str!("execution.rs").split("#[cfg(test)]").next().unwrap();
        assert!(!prod.contains("Section::Shared"));
        assert!(!prod.contains("Section::Finish"));
        // Fail-closed consumption of prefused FFN markers rejects stale layer indices.
        let mut slot = None;
        assert!(!consume_prefused(&mut slot, 0, 7)?);
        slot = Some(7);
        assert!(consume_prefused(&mut slot, 0, 7)?);
        assert!(slot.is_none());
        slot = Some(3);
        let stale = consume_prefused(&mut slot, 1, 7).unwrap_err().to_string();
        assert!(stale.contains("stale prefused FFN 3 on rank 1 at layer 7"), "got: {stale}");
        Ok(())
    }

    /// #947: Step-5 TP2 onboarding passes a null shared half in both `Tp2Onboard::prime`
    /// and `tp2_ffn` (the shared expert is added in `finish_ffn`). Exercise real `Tp2Onboard`
    /// priming and steps on CPU for BF16 partials (FP8 / NVFP4, at both SM-copy decode and
    /// D2D-copy prefill widths) and FP32 partials (EXL3) without `cuteafd_peer_add_bf16_async`.
    #[test]
    fn tp2_onboard_prime_and_steps_exercise_null_shared_for_fp8_and_exl3() -> Result<()> {
        use crate::shared::{
            experts::rtx::{
                combine::host_kernels::{bf16_of, f32_of},
                pair::Pair,
                ExchangeDtype, ExpertInput, FusedCombine, PartialDtype, Routes, RtxExpertLayer, RtxShard,
            },
            memory::device::{Allocation, Device, Stream, DECODE_PEER_COPY_BYTES},
            peer_split::RankDevice,
        };
        struct Step5HostHalf<'a> {
            rank: u8,
            partial: PartialDtype,
            fp8_input: bool,
            output: Allocation<'a>,
        }
        impl RtxExpertLayer for Step5HostHalf<'_> {
            fn shard(&self) -> RtxShard { RtxShard::Tp2 { rank: self.rank } }
            fn partial(&self) -> PartialDtype { self.partial }
            fn uses_fp8_input(&self) -> bool { self.fp8_input }
            fn layers(&self) -> &[usize] { &[3, 4] }
            fn device(&self) -> i32 { self.output.device.id }
            fn workspace_bytes(&self) -> usize { self.output.buffer.bytes }
            fn output(&self) -> *mut c_void { self.output.buffer.ptr }
            unsafe fn enqueue(&mut self, layer: usize, rows: usize, input: ExpertInput, routes: Routes,
                stream: *mut c_void, _: &mut dyn FnMut()) -> Result<()> {
                let ptr = match (self.fp8_input, input) {
                    (true, ExpertInput::Fp8K32(ptr)) | (false, ExpertInput::Bf16(ptr)) => ptr,
                    _ => anyhow::bail!("Step-5 host half input dtype mismatch"),
                };
                let stride = if self.fp8_input { H + H / 32 } else { H * 2 };
                // SAFETY: fixture buffers are host memory; drain orders peer-broadcast input/routes.
                unsafe {
                    self.output.device.library.cuda_stream_synchronize(stream)?;
                    let inp = std::slice::from_raw_parts(ptr.cast::<u8>(), rows * stride);
                    let ids = std::slice::from_raw_parts(routes.ids.cast::<u32>(), rows * 8);
                    for row in 0..rows {
                        let head = if self.fp8_input {
                            f32::from(inp[row * stride]) * 0.25
                        } else {
                            f32_of(u16::from_le_bytes([inp[row * stride], inp[row * stride + 1]]))
                        };
                        let val = head + (ids[row * 8] as usize + layer + usize::from(self.rank) * 5 + 1) as f32 * 0.125;
                        match self.partial {
                            PartialDtype::Bf16 => {
                                let bits = bf16_of(val);
                                let dst = std::slice::from_raw_parts_mut(
                                    self.output.buffer.ptr.cast::<u16>().add(row * H), H);
                                dst.fill(bits);
                            }
                            PartialDtype::F32 => {
                                let dst = std::slice::from_raw_parts_mut(
                                    self.output.buffer.ptr.cast::<f32>().add(row * H), H);
                                dst.fill(val);
                            }
                        }
                    }
                }
                Ok(())
            }
        }

        let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        fixture.peer_ordering_model(&library)?;
        let devices = [0, 1].map(|id| Device { library: &library, id });
        let streams = [Stream::new(devices[0])?, Stream::new(devices[1])?];
        let rank_devices = [0, 1].map(|r| RankDevice { device: devices[r].id, stream: streams[r].raw });

        // Test FP8/NVFP4 (BF16 partials, BF16 input) at both decode SM-copy width (unit=4)
        // and prefill D2D-copy width (unit=128 > DECODE_PEER_COPY_BYTES), plus EXL3 (F32 partials).
        for (partial, fp8_input, unit) in [
            (PartialDtype::Bf16, false, 4usize),
            (PartialDtype::Bf16, false, 128usize),
            (PartialDtype::F32, true, 4usize),
        ] {
            let elem_bytes = if partial == PartialDtype::F32 { 4 } else { 2 };
            let partial_bytes = unit * H * 2;
            if unit == 128 {
                assert!(partial_bytes > DECODE_PEER_COPY_BYTES);
            } else {
                assert!(partial_bytes <= DECODE_PEER_COPY_BYTES);
            }
            let input_row = if fp8_input { H + H / 32 } else { H * 2 };
            let layout = scratch_layout(unit);
            let scratch_bytes = layout.input + unit * input_row;
            let ranks: [Box<dyn RtxExpertLayer>; 2] = [0, 1].map(|r| {
                Box::new(Step5HostHalf {
                    rank: r as u8,
                    partial,
                    fp8_input,
                    output: Allocation::new(devices[r], unit * H * elem_bytes, crate::shared::memory::TEST).unwrap(),
                }) as Box<dyn RtxExpertLayer>
            });
            let mut pair = Pair::new_with_wire(
                &library,
                rank_devices,
                ranks,
                H,
                8,
                unit,
                unit.min(64),
                1,
                ExchangeDtype::Bf16,
                true,
            )?;
            if partial == PartialDtype::F32 {
                // SAFETY: host stand-ins operate on host-memory fixture buffers.
                pair.combine = unsafe { FusedCombine::from_host_kernels_for_tests(&library, ExchangeDtype::Bf16) };
            }
            let onboard = Tp2Onboard {
                pair,
                partial: [0, 1].map(|r| Allocation::new(devices[r], partial_bytes, crate::shared::memory::TEST).unwrap()),
                incoming: [0, 1].map(|r| Allocation::new(devices[r], partial_bytes, crate::shared::memory::TEST).unwrap()),
                owner_incoming: [0, 1].map(|r| Allocation::new(devices[r], partial_bytes, crate::shared::memory::TEST).unwrap()),
                scratch: [0, 1].map(|r| Allocation::new(devices[r], scratch_bytes, crate::shared::memory::TEST).unwrap()),
                broadcast_logged: vec![Cell::new(false); 6],
            };
            // Canary `incoming` before `prime`: `Tp2Onboard::prime` must not zero or pass it as a fake shared half.
            let canary = vec![0x5Au8; partial_bytes];
            for r in 0..2 {
                devices[r].run(|| library.copy_h2d(onboard.incoming[r].buffer, &canary))?;
            }

            onboard.prime(&devices, unit, &layout)?;

            for r in 0..2 {
                let mut got_incoming = vec![0u8; partial_bytes];
                streams[r].copy_d2h(&mut got_incoming, onboard.incoming[r].buffer)?;
                assert_eq!(got_incoming, canary, "prime must not overwrite incoming as a fake shared half");
                let mut got_partial = vec![0u8; partial_bytes];
                streams[r].copy_d2h(&mut got_partial, onboard.partial[r].buffer)?;
                for row in 0..unit {
                    let expected = bf16_of(((row * 8) % super::super::routed::EXPERTS + 3 + r * 5 + 1) as f32 * 0.125).to_le_bytes();
                    assert_eq!(&got_partial[row * H * 2..row * H * 2 + 2], &expected,
                        "prime partial mismatch partial={partial:?} unit={unit} rank={r} row={row}");
                }
            }

            // Also run one head-split (`enqueue`) and one whole-layer broadcast (`enqueue_from`)
            // step with `std::ptr::null()`, exactly as `tp2_ffn` does. Use `unit` active rows for
            // the 128-row case so both live enqueue paths cross `DECODE_PEER_COPY_BYTES` too.
            let step_rows = if unit == 128 { unit } else { 2 };
            let step_bytes = step_rows * H * 2;
            if unit == 128 {
                assert!(step_bytes > DECODE_PEER_COPY_BYTES);
            } else {
                assert!(step_bytes <= DECODE_PEER_COPY_BYTES);
            }
            let ids: Vec<u32> = (0..step_rows * 8).map(|i| ((i + 7) % super::super::routed::EXPERTS) as u32).collect();
            let id_bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
            let weight_bytes = vec![0u8; step_rows * 8 * 4];
            let input_bytes = if fp8_input {
                vec![8u8; step_rows * input_row]
            } else {
                bf16_of(1.5).to_le_bytes().repeat(step_rows * H)
            };
            let step_inputs = [0, 1].map(|r| Allocation::new(devices[r], input_bytes.len(), crate::shared::memory::TEST).unwrap());
            let step_ids = [0, 1].map(|r| Allocation::new(devices[r], id_bytes.len(), crate::shared::memory::TEST).unwrap());
            let step_weights = [0, 1].map(|r| Allocation::new(devices[r], weight_bytes.len(), crate::shared::memory::TEST).unwrap());
            for r in 0..2 {
                devices[r].run(|| {
                    library.copy_h2d(step_inputs[r].buffer, &input_bytes)?;
                    library.copy_h2d(step_ids[r].buffer, &id_bytes)?;
                    library.copy_h2d(step_weights[r].buffer, &weight_bytes)
                })?;
            }
            for source in [None, Some(0usize)] {
                for r in 0..2 {
                    devices[r].run(|| library.copy_h2d(onboard.partial[r].buffer, &vec![0xA5u8; partial_bytes]))?;
                }
                for r in 0..2 {
                    let (inp, rt) = if source.is_some_and(|owner| owner != r) {
                        (ExpertInput::Fp8K32(std::ptr::null_mut()),
                            Routes { ids: std::ptr::null_mut(), weights: std::ptr::null_mut() })
                    } else {
                        let inp = if fp8_input { ExpertInput::Fp8K32(step_inputs[r].buffer.ptr) }
                            else { ExpertInput::Bf16(step_inputs[r].buffer.ptr) };
                        (inp, Routes { ids: step_ids[r].buffer.ptr, weights: step_weights[r].buffer.ptr })
                    };
                    // SAFETY: live disjoint buffers on rank streams.
                    unsafe {
                        match source {
                            None => onboard.pair.enqueue(r, 4, 0, step_rows, inp, rt,
                                onboard.scratch[r].buffer, crate::shared::experts::rtx::SharedHalf::Bf16(std::ptr::null()), onboard.partial[r].buffer.ptr, &mut || {})?,
                            Some(owner) => onboard.pair.enqueue_from(r, owner, 4, 0, step_rows, inp, rt,
                                onboard.scratch[r].buffer, crate::shared::experts::rtx::SharedHalf::Bf16(std::ptr::null()), onboard.partial[r].buffer.ptr, &mut || {})?,
                        }
                    }
                }
                for stream in &streams { stream.drain()?; }
                let head = if fp8_input { 8.0 * 0.25 } else { 1.5 };
                for r in 0..2 {
                    let mut got = vec![0u8; partial_bytes];
                    streams[r].copy_d2h(&mut got, onboard.partial[r].buffer)?;
                    for row in 0..step_rows {
                        let expected = bf16_of(head + (ids[row * 8] as usize + 4 + r * 5 + 1) as f32 * 0.125).to_le_bytes();
                        assert!(
                            got[row * H * 2..(row + 1) * H * 2].chunks_exact(2).all(|word| word == expected),
                            "step partial mismatch partial={partial:?} unit={unit} source={source:?} rank={r} row={row}"
                        );
                    }
                    if step_rows < unit {
                        assert!(
                            got[step_bytes..].iter().all(|&b| b == 0xA5),
                            "step partial tail beyond {step_bytes} bytes was overwritten: partial={partial:?} unit={unit} source={source:?} rank={r}"
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
