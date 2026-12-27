//! Step-5 physical owners for the shared planner: the executor's fixed CSA
//! boundary, exact per-rank native owners and the pool record unit, prepared
//! once. The family states facts; pool, onboarding count and fitting are the
//! shared solver's decisions, and execution consumes the owners it admitted.
use cuteafd_loader_placement::placement::planner::*;
use cuteafd_loader_placement::{placement::AttentionClass, placement::AttentionPlacement, placement::Bytes2, placement::Demand, placement::ExpertCost, placement::ExpertHome, placement::ExpertRange, placement::FfnMode, placement::HopSpec, placement::HopStorage, placement::Inventory, placement::LayerAssignment, placement::LayerExecutionPlan, placement::LayerMode, placement::Placement, placement::PoolLimits, placement::PoolPolicy, placement::ResidentWeights, placement::TerminalHome, placement::Tp2Range};
use crate::{plan::families::step5::admission::input_bytes, plan::families::step5::admission::staging_bytes, plan::families::step5::admission::MarkRule, plan::families::step5::admission::OnboardInputs, plan::families::step5::admission::Reservation, plan::families::step5::admission::RuntimeInputs, plan::families::step5::native::RankAdmission, plan::families::step5::ownership::ExecutionOwnership, plan::families::step5::Config};
use crate::serving_capacity::step5::Step5CacheLayout;
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{Basis, Category};

pub const PAGE_ROWS: u64 = 64;
/// The agentic context floor; an explicit pool below it is refused.
const FLOOR: u64 = 262_144;
const WHOLE0: LayerMode = LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner };
const WHOLE1: LayerMode = LayerMode::Whole { gpu: 1, ffn: FfnMode::Owner };
const EXECUTOR: cuteafd_loader_placement::placement::ExecutorModes = cuteafd_loader_placement::placement::executor_modes::STEP5;
/// No onboarding profile: the per-layer expert owners are never active.
const NO_EXPERT: ExpertCost = ExpertCost {
    whole: Bytes2 { resident: 0, staging: 0 },
    half: [Bytes2 { resident: 0, staging: 0 }; 2],
    tp2: false,
    whole_supported: true,
    spark_ok: true,
};

/// The family's own figures at one fixed owner choice, before any pool.
#[derive(Clone)]
struct Figures {
    cache: Step5CacheLayout,
    marks: u64,
    /// Every non-pool, non-hop owner of each rank, in the plan's group names.
    fixed: Vec<Demand>,
    /// One root and tail per physical weight arena, including the embedding.
    weights: Vec<Component>,
    /// Physical requests behind fixed logical owners; weight arena tails are separate.
    granularity: Vec<Component>,
    /// Measured driver stream slabs and retained BF16 vocabulary handles.
    runtime: Vec<Component>,
    /// Residual receive slots, charged by the shared solver apart from `fixed`.
    hops: Vec<u64>,
}

impl Figures {
    fn total(&self, rank: u8, pages: u64) -> Result<u64> {
        let fixed = self
            .fixed
            .iter()
            .filter(|demand| demand.gpu == rank)
            .try_fold(0u64, |sum, demand| sum.checked_add(demand.bytes))
            .context("Step-5 rank owner total overflow")?;
        let unit = self
            .cache
            .geometry
            .ranks
            .get(usize::from(rank))
            .context("Step-5 pool geometry rank")?
            .persistent_unit_bytes;
        let pool = pool_physical_bytes(unit, pages)?;
        let weights = self.weights.iter().chain(&self.granularity).chain(&self.runtime).filter(|component| match &component.kind {
            ComponentKind::Allocation { template, .. } => template.location == Location::coordinator(rank),
            ComponentKind::AllocationGranularity(owner) => owner.location == Location::coordinator(rank),
            ComponentKind::Allowance(owner) | ComponentKind::PhysicalAllowance(owner) => owner.location == Location::coordinator(rank)
                && owner.lifetime.contains(Phase::Growth, PhaseOrder::TARGET_THEN_DRAFT),
            _ => false,
        }).try_fold(0u64, |sum, component| -> Result<u64> {
            sum.checked_add(component.bytes.at(pages)?).context("Step-5 arena charge overflow")
        })?;
        fixed.checked_add(weights).and_then(|bytes| bytes.checked_add(pool))
            .and_then(|bytes| bytes.checked_add(self.hops[usize::from(rank)]))
            .context("Step-5 rank total overflow")
    }
}

fn checked_sum(values: impl IntoIterator<Item = u64>) -> Result<u64> {
    values
        .into_iter()
        .try_fold(0u64, |n, v| n.checked_add(v))
        .context("Step-5 admission sum overflow")
}

/// One rank's BMS owners ([`Step5CacheLayout::bms_rank`]): none unless its CSA pages are BMS.
/// Decode and verify run at most [`DECODE_ROWS`] rows; a launch is at most one unit.
pub fn bms_owners(cache: &Step5CacheLayout, rank: usize, inputs: &RuntimeInputs)
    -> Result<Vec<cuteafd_core::memory_policy::ReserveComponent>> {
    let rank = cache.bms_rank(rank, inputs.sequences, inputs.rows.min(DECODE_ROWS), inputs.unit_rows(), inputs.rows)?;
    Ok(rank.map(|rank| rank.owners()).transpose()?.map_or_else(Vec::new, Vec::from))
}

/// Rows one Step-5 decode or verify step carries at most.
pub const DECODE_ROWS: usize = 64;

fn exact(fixed: &mut Vec<Demand>, rank: usize, category: Category, group: &str, bytes: u64) {
    fixed.push(Demand::new(rank as u8, category, group, bytes, Basis::Exact));
}

fn owner_id(rank: u8, group: &str) -> String {
    format!("step5.owner.{rank}.{}", group.replace(' ', "."))
}

fn physical(fixed: &mut Vec<Demand>, backings: &mut Vec<GranularityBacking>, rank: usize,
    category: Category, group: &str, requests: Vec<u64>) -> Result<()> {
    let requests = requests.into_iter().filter(|&bytes| bytes > 0).collect::<Vec<_>>();
    let bytes = checked_sum(requests.iter().copied())?;
    exact(fixed, rank, category, group, bytes);
    if bytes > 0 {
        backings.push(GranularityBacking { backing: owner_id(rank as u8, group), requests });
    }
    Ok(())
}

/// FP8 plane alignment can make head splits larger than whole-layer records.
/// The domain must cover either layout, before the owner cut is selected.
fn pool_unit_lower_bound(cfg: &Config, ranks: usize, context: u64, depth: usize,
    rows: u64, step: u64, full: cuteafd_core::GqaPlaneServingLayout, sliding: cuteafd_core::GqaPlaneServingLayout) -> Result<u64> {
    (1..=ranks).map(|count| {
        let cache = Step5CacheLayout::with_formats(cfg, count, context, depth, rows, step, full, sliding)?;
        checked_sum(cache.geometry.ranks.iter().map(|rank| rank.persistent_unit_bytes))
    }).collect::<Result<Vec<_>>>()?.into_iter().min().context("Step-5 pool owner geometry")
}

fn pool_physical_bytes(unit: u64, pages: u64) -> Result<u64, Refusal> {
    unit.checked_mul(pages).ok_or(Refusal::Overflow("Step-5 pool backing"))
        .and_then(sm120_request_backing)
}

/// Both automatic and explicit pools price the backing's physical round-up.
/// Page counts remain unaligned; the shared solver keeps the last affordable page.
fn pool_curve(unit: u64, maximum: u64) -> Result<ByteCurve, Refusal> {
    pool_physical_bytes(unit, maximum)?;
    Ok(ByteCurve(vec![BytePiece { first: 1, last: maximum, bytes_at_first: unit,
        bytes_per_page: unit, granularity: SM120_ALLOCATION_GRANULARITY_BYTES, backings: 1, }]))
}

#[cfg(test)]
mod physical_pool_tests {
    use super::*;

    #[test]
    fn native_pool_domain_covers_whole_layer_and_head_split_records() -> Result<()> {
        struct NativeRecords { units: Vec<u64>, maximum: u64 }
        impl Recipe for NativeRecords {
            fn prepare(&self, _: &Request) -> Result<Contract, Refusal> {
                let facts = Facts { phase_order: PhaseOrder::TARGET_THEN_DRAFT,
                    allocations: vec![], deferred: vec![], sequential: vec![], reservations: vec![],
                    allowances: vec![], resident_weights: vec![], driver_page_tables: vec![], allocation_granularity: vec![] };
                let mut contract = Contract::fixed(PAGE_ROWS, self.maximum, self.units.len(), facts);
                contract.variables = vec![Variable::Attention { layer: 0, values: vec![LayerMode::HeadSplit] },
                    Variable::Prefill(vec![PrefillShape { rows: 64, waves: 1 }]), Variable::Lanes(vec![1])];
                for (rank, &unit) in self.units.iter().enumerate() {
                    let owner = Allocation::buffer(format!("native.records.{rank}"), Location::coordinator(rank as u8),
                        unit, Lifetime::TARGET, Category::Kv, "native records");
                    let curve = pool_curve(unit, self.maximum)?;
                    let mut component = Component::allocation(owner, curve.clone(), false, self.maximum);
                    component.byte_extent(curve)?;
                    contract.components.push(component);
                }
                Ok(contract)
            }
        }
        let dir = crate::plan::families::step5::tests::exl3_snapshot();
        let cfg = Config::parse(&cuteafd_loader_placement::plan::Checkpoint::open(dir.path())?)?;
        let modes = Step5Recipe::modes(&cfg, 2, cfg.layers / 2);
        let ownership = ExecutionOwnership::for_modes(&cfg, 2, &modes, HopSpec {
            storage: HopStorage::ReceiveSlots, row_bytes: 4096 * 4, rows: 64, lanes: 1,
            entry_gpu: 0, head_gpu: 0, terminal: TerminalHome::AttentionOwner })?;
        for format in [cuteafd_core::GqaPlaneKvLayout::Bf16, cuteafd_core::GqaPlaneKvLayout::Fp8] {
            let minimum = pool_unit_lower_bound(&cfg, 2, 262_144, 0, 64, 64, format.into(), format.into())?;
            let whole = Step5CacheLayout::for_execution(&cfg, &ownership, 262_144, 0, 64, 64, format)?;
            let split = Step5CacheLayout::new(&cfg, 2, 262_144, 0, 64, 64, format)?;
            for bytes in [32u64 << 30, 96 << 30, 192 << 30] {
                let cards = [bytes * 2];
                let pool = cuteafd_loader_placement::placement::prepare_pool(cuteafd_loader_plan::plan::testing::pool_facts(
                    &cards, cuteafd_loader_placement::placement::planner::Context::automatic(262_144), None, PAGE_ROWS, &[minimum]))?;
                for cache in [&whole, &split] {
                    let recipe = NativeRecords { units: cache.geometry.ranks.iter()
                        .map(|rank| rank.persistent_unit_bytes).collect(),
                        maximum: pool.maximum_tokens() / PAGE_ROWS * 2 };
                    let budgets = (0..2).map(|rank| Budget { id: format!("rtx{rank}"),
                        locations: vec![Location::coordinator(rank)], physical_bytes: bytes, logical_bytes: bytes,
                        baseline: Baseline::Forecast { occupied: 0, source: "simulated native records".into(), assumed: false },
                        headroom: 0 }).collect();
                    let request = Request { context: cuteafd_loader_placement::placement::planner::Context::automatic(262_144), pool: Pin::Auto, onboard: Pin::Auto,
                        prefill: Pin::Auto, spark_reply_formats: Default::default(), operation: Operation::Serving,
                        resident_weight_limit: None };
                    let solved = solve(request, budgets, &recipe)?;
                    assert!(pool.maximum_tokens() >= solved.admitted_extent(),
                        "{format:?}: domain {} < admitted {}", pool.maximum_tokens(), solved.admitted_extent());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn pool_curve_prices_exact_physical_backing_without_aligning_pages() -> Result<()> {
        let page = SM120_ALLOCATION_GRANULARITY_BYTES;
        for unit in [0, 1, 7, page / 16, page / 2, page, page + 7, 13 * page / 8] {
            let maximum = 259;
            let curve = pool_curve(unit, maximum)?;
            assert_eq!(curve.0.len(), 1, "physical rounding must not expand the page domain");
            assert_eq!(curve.0.first().unwrap().first, 1);
            assert_eq!(curve.0.last().unwrap().last, maximum);
            assert!(curve.0.windows(2).all(|pair| pair[0].last + 1 == pair[1].first));
            for pages in 1..=maximum {
                // A pool at or below the shared-request threshold costs its own
                // bytes; larger requests each back their own 2 MiB blocks.
                let request = unit * pages;
                let expected = if request <= SM120_SHARED_REQUEST_BYTES { request }
                    else { request.div_ceil(page) * page };
                assert_eq!(curve.at(pages)?, expected);
            }
        }
        let baseline_pages = 22_096;
        let unit = 2_308_096;
        assert_eq!(pool_curve(unit, baseline_pages)?.at(baseline_pages)?,
            (unit * baseline_pages).div_ceil(page) * page);
        assert!(pool_curve(u64::MAX, 2).is_err());
        Ok(())
    }
}

fn scaled(bytes: u64, count: usize) -> Result<u64> {
    bytes
        .checked_mul(u64::try_from(count)?)
        .context("Step-5 admission product overflow")
}

/// One prepared candidate: the facts the shared planner prices.
pub struct Step5Recipe<'a> {
    pub pool: cuteafd_loader_placement::placement::PoolPolicy,
    pub cfg: &'a Config,
    pub inputs: &'a RuntimeInputs,
    pub depth: usize,
    pub gpus: usize,
    pub page_rows: u64,
    pub maximum_pages: u64,
    /// The executor's fixed attention ownership: head-split SWA and one
    /// contiguous CSA boundary per GPU (every layer on one GPU).
    pub attention: Vec<LayerMode>,
    pub prefill: PrefillShape,
    pub lanes: u64,
    /// Routed layers the RTX may onboard, in execution order.
    pub routes: Vec<usize>,
    /// Ordered onboarding counts, `0..=routes.len()`.
    pub counts: Vec<usize>,
    /// Destination GPUs of one onboarded routed layer.
    pub destination: Vec<u8>,
    /// Per-rank expert arena workspace, charged once a layer is onboarded.
    pub arena: Vec<u64>,
    pub expert: Vec<ExpertCost>,
    pub marks: u64,
    pub host_geometry: cuteafd_core::prefix::HostCacheGeometry,
    pub host_cache_bytes: u64,
    figures: Figures,
    /// Owners before onboarding: the executor's native binding.
    pub ownership: ExecutionOwnership,
}

impl<'a> Step5Recipe<'a> {
    /// Binds the native owners for every candidate CSA boundary, then keeps
    /// the boundary whose max per-rank total at the layout target is smallest.
    /// The native bytes come from the same callback execution uses; this is
    /// one family fact, not a second admission.
    pub fn new(
        cfg: &'a Config,
        inputs: &'a RuntimeInputs,
        depth: usize,
        mut native: impl FnMut(&ExecutionOwnership) -> Result<Vec<RankAdmission>>,
    ) -> Result<Self> {
        inputs.validate(cfg)?;
        ensure!(depth <= cfg.mtp, "Step-5 forecast predictor depth exceeds checkpoint");
        let gpus = inputs.inventory.gpus.len();
        let capacities = inputs
            .inventory
            .gpus
            .iter()
            .map(|gpu| gpu.capacity_bytes)
            .collect::<Vec<_>>();
        let mut facts = cuteafd_loader_placement::placement::PoolFacts::new(inputs.serving_context, inputs.requested_pool, PAGE_ROWS);
        facts.memory = vec![cuteafd_loader_placement::placement::PoolMemory {
            available_bytes: checked_sum(capacities.iter().copied())?,
            bytes_per_unit: pool_unit_lower_bound(cfg, gpus, inputs.context, depth,
                inputs.unit_rows() as u64, inputs.rows as u64, inputs.full_format, inputs.kv_format)?,
        }];
        facts.target = inputs.target_pool;
        let pool = cuteafd_loader_placement::placement::prepare_pool(facts)?;
        pool.validate_explicit()?;
        let maximum_pages = pool.maximum_tokens().div_ceil(PAGE_ROWS);
        let layout_pages = pool.requested().unwrap_or(pool.target()).div_ceil(PAGE_ROWS).min(maximum_pages);
        ensure!(maximum_pages > 0, "Step-5 empty pool ceiling");
        let prefill = PrefillShape {
            rows: inputs.unit_rows() as u64,
            waves: inputs.waves as u64,
        };
        let lanes = inputs.waves as u64;
        let mut best: Option<(u64, Vec<LayerMode>, ExecutionOwnership, Figures)> = None;
        for boundary in Self::boundaries(cfg, gpus) {
            let attention = Self::modes(cfg, gpus, boundary);
            let ownership = ExecutionOwnership::for_modes(cfg, gpus, &attention, inputs.hops())?;
            let admitted = native(&ownership)?;
            let figures = Self::figures(cfg, inputs, depth, &ownership, &admitted, maximum_pages)?;
            let score = (0..gpus as u8)
                .map(|rank| figures.total(rank, layout_pages))
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .max()
                .unwrap_or(0);
            if best.as_ref().is_none_or(|(old, ..)| score < *old) {
                best = Some((score, attention, ownership, figures));
            }
        }
        let (_, attention, ownership, figures) =
            best.context("Step-5 has no legal attention owner candidate")?;
        let routes = (0..cfg.layers).filter(|&layer| cfg.moe[layer]).collect::<Vec<_>>();
        let counts = (0..=routes.len()).collect::<Vec<_>>();
        let destination = if gpus == 2 { vec![0, 1] } else { vec![0] };
        let mut arena = inputs.onboard.as_ref().map_or(vec![0; gpus], |onboard| {
            if gpus == 2 {
                onboard.tp2_workspace.to_vec()
            } else {
                vec![onboard.workspace]
            }
        });
        if gpus == 2 && inputs.peer_diagnostics && inputs.onboard.is_some() {
            let progress = cuteafd_loader_placement::serving_capacity::PeerStorageLayout::new(
                2 * inputs.waves, 1, true)?.progress_bytes as u64;
            for bytes in &mut arena {
                *bytes = bytes.checked_add(progress).context("Step-5 expert diagnostic storage overflow")?;
            }
        }
        let expert = inputs
            .onboard
            .as_ref()
            .map_or_else(Vec::new, |onboard| onboard.costs.clone());
        let host_geometry = cuteafd_core::prefix::HostCacheGeometry {
            unit_rows: PAGE_ROWS,
            page_bytes: checked_sum(figures.cache.geometry.ranks.iter().map(|rank| rank.persistent_unit_bytes))?,
            mark_bytes: checked_sum(figures.cache.ranks.iter().map(|rank| rank.mark_bytes))?,
            draft_bytes: 0, draft_page_bytes: 0,
        };
        let host_cache_bytes = if !inputs.marks.host || inputs.marks.entries == 0 { 0 } else {
            host_geometry.resolve(inputs.host.cache_bytes, inputs.context, inputs.sequences as u64,
                inputs.host.memory.0, host_geometry.chunk_bytes()).context("Step-5 host prefix geometry")?
        };
        Ok(Self {
            pool,
            host_geometry, host_cache_bytes,
            cfg,
            inputs,
            depth,
            gpus,
            page_rows: PAGE_ROWS,
            maximum_pages,
            attention,
            prefill,
            lanes,
            routes,
            counts,
            destination,
            arena,
            expert,
            marks: figures.marks,
            figures,
            ownership,
        })
    }

    /// CSA boundaries are layer indexes: every layer past one belongs to GPU1.
    /// SWA layers are always head-split, so only a CSA layer can end a range.
    fn boundaries(cfg: &Config, gpus: usize) -> Vec<usize> {
        if gpus == 1 {
            return vec![cfg.layers];
        }
        let groups = cfg.full[..cfg.layers]
            .iter()
            .map(|&full| (full, None))
            .collect::<Vec<_>>();
        cuteafd_loader_placement::placement::attention::owner_boundaries(&groups, false)
    }

    fn modes(cfg: &Config, gpus: usize, boundary: usize) -> Vec<LayerMode> {
        (0..cfg.layers)
            .map(|layer| {
                if gpus == 1 {
                    WHOLE0
                } else if cfg.full[layer] {
                    if layer < boundary {
                        WHOLE0
                    } else {
                        WHOLE1
                    }
                } else {
                    LayerMode::HeadSplit
                }
            })
            .collect()
    }

    /// Exact per-rank owners at one fixed attention choice. Nothing here is a
    /// free-memory total: each figure is a native/layout owner the executor
    /// allocates, and the pool enters as its own per-page record unit.
    fn figures(
        cfg: &Config,
        inputs: &RuntimeInputs,
        depth: usize,
        ownership: &ExecutionOwnership,
        native: &[RankAdmission],
        maximum_pages: u64,
    ) -> Result<Figures> {
        let ranks = ownership.ranks();
        ensure!(native.len() == ranks, "Step-5 native admission rank inventory");
        let cache = Step5CacheLayout::for_execution_formats(
            cfg,
            ownership,
            inputs.context,
            depth,
            inputs.unit_rows() as u64,
            inputs.rows as u64,
            inputs.full_format,
            inputs.kv_format,
        )?;
        let mark_bytes_u64 = checked_sum(cache.ranks.iter().map(|r| r.mark_bytes))?;
        let page_bytes = checked_sum(cache.geometry.ranks.iter().map(|r| r.persistent_unit_bytes))?;
        let host_geometry = cuteafd_core::prefix::HostCacheGeometry {
            unit_rows: PAGE_ROWS,
            page_bytes,
            mark_bytes: mark_bytes_u64,
            draft_bytes: 0,
            draft_page_bytes: 0,
        };
        let host_active = inputs.marks.host
            && if inputs.host.cache_bytes.is_none() {
                host_geometry.host_tier_active(
                    None,
                    inputs.host.memory.0,
                    host_geometry.chunk_bytes(),
                )
            } else {
                true
            };
        let mark_bytes = usize::try_from(mark_bytes_u64)?;
        let marks = crate::plan::families::step5::admission::MarkRule {
            host: host_active,
            ..inputs.marks
        }
        .slots(mark_bytes) as u64;
        let hops = cuteafd_loader_placement::placement::hop_buffer_bytes(
            &cuteafd_loader_placement::placement::plan_hops(ownership.execution().modes(), &inputs.hops())?,
            &inputs.hops(),
            ranks,
        )
        .context("Step-5 residual hop storage")?;
        let mut fixed = Vec::new();
        let mut weights = Vec::new();
        let mut granularity = Vec::new();
        for rank in 0..ranks {
            let mut backings = Vec::new();
            let reservation =
                Reservation::new(&cache, rank, inputs.sequences as u64, marks, 1, usize::MAX)?;
            // Target and predictor load before the same recorded delivery (or
            // on serial mounts), so a rank with both uses only one backing.
            if native[rank].weight_arenas.iter().any(|(arena, _, _)|
                arena.views().keys().any(|name| name.ends_with(".trellis"))) {
                weights.push(cuteafd_loader_placement::shared::dense_read::trellis_device_staging(rank as u8, maximum_pages));
            }
            for (arena, logical, kind) in &native[rank].weight_arenas {
                ensure!(logical.0 <= arena.bytes() as u64, "Step-5 logical weights exceed arena");
                let mut components = weight_arena_components(arena, Location::coordinator(rank as u8),
                    Lifetime::RESIDENT, maximum_pages, *kind)?;
                components.retain(|component| !matches!(component.kind, ComponentKind::ResidentWeight(_)));
                let owner = components.iter().find_map(|component| match &component.kind {
                    ComponentKind::Allocation { template, .. } => Some(template),
                    _ => None,
                }).context("Step-5 arena root missing")?;
                let resident = Component::resident_weight(ResidentWeight::from_allocation(owner, *logical),
                    ByteCurve::fixed(logical.0, maximum_pages));
                components.push(resident);
                weights.extend(components);
            }
            ensure!(checked_sum(native[rank].private_requests.iter().chain(&native[rank].drafter_requests).copied())? == native[rank].immutable,
                "Step-5 private projection requests differ from admission");
            physical(&mut fixed, &mut backings, rank, Category::Workspace, "Step-5 private native scratch",
                native[rank].private_requests.clone())?;
            physical(&mut fixed, &mut backings, rank, Category::Drafter, "Step-5 MTP native scratch",
                native[rank].drafter_requests.clone())?;
            physical(&mut fixed, &mut backings, rank, Category::Workspace, "Step-5 native workspace",
                vec![native[rank].projection_bytes, native[rank].workspace.checked_sub(native[rank].projection_bytes)
                    .context("Step-5 projection exceeds shared workspace")?])?;
            physical(&mut fixed, &mut backings, rank, Category::Kv, "Step-5 active sequence state",
                vec![reservation.active as u64])?;
            physical(&mut fixed, &mut backings, rank, Category::Prefix, "Step-5 exact retained marks",
                vec![reservation.marks as u64])?;
            physical(&mut fixed, &mut backings, rank, Category::Staging, "Step-5 private transaction staging",
                vec![staging_bytes(&cache, rank, inputs.sequences)? as u64])?;
            // BMS CSA pages (RFC #402 C8): open-page staging, the seal list and the launch rows,
            // each its own named owner.
            for owner in bms_owners(&cache, rank, inputs)? {
                physical(&mut fixed, &mut backings, rank, Category::Kv, &owner.name, vec![owner.bytes])?;
            }
            exact(&mut fixed, rank, Category::Runtime, "Step-5 pending code", inputs.pending_code[rank]);
            if rank == 0 {
                let rows = inputs.rows as u64;
                let requests = vec![rows * 4, rows * 4096 * 2, rows * 4096 * 4];
                ensure!(checked_sum(requests.iter().copied())? == input_bytes(inputs.rows)?, "Step-5 input request inventory");
                physical(&mut fixed, &mut backings, rank, Category::Workspace, "Step-5 input", requests)?;
                let capacity = inputs.decode.rows();
                let mut requests = cuteafd_core::target_sampler_allocations(capacity, cfg.vocab)
                    .map_err(anyhow::Error::msg)?.into_iter().filter(|a| !a.pinned)
                    .map(|a| a.bytes as u64).collect::<Vec<_>>();
                requests.push(scaled(12, capacity)?);
                physical(&mut fixed, &mut backings, rank, Category::Workspace,
                    "Step-5 selector and device sampler", requests)?;
            }
            if rank == usize::from(ownership.execution().spec().entry_gpu) {
                let count = inputs.inventory.spark_ranks;
                let bytes = cuteafd_loader_placement::serving_capacity::prefill_return_bytes_with_format(1, inputs.rows as u64,
                    count as u64, 4096, inputs.spark_reply_formats.prefill(false))?.max(256 * count as u64);
                physical(&mut fixed, &mut backings, rank, Category::Transport, "Step-5 Spark intake planes",
                    if count == 0 { vec![] } else { vec![bytes / count as u64; count] })?;
                physical(&mut fixed, &mut backings, rank, Category::Workspace, "Step-5 routed reply",
                    vec![(inputs.rows as u64 * 4096 * 2).max(256)])?;
            }
            if ranks == 2 {
                let mut requests = vec![(inputs.unit_rows() as u64 * 4096 * 4).max(256); 8];
                requests.extend([256; 2]);
                if inputs.peer_diagnostics { requests.push((9 * 48).max(256)); }
                physical(&mut fixed, &mut backings, rank, Category::Transport,
                    "Step-5 private peer control", requests)?;
                let spec = inputs.hops();
                let plan = cuteafd_loader_placement::placement::plan_hops(ownership.execution().modes(), &spec)?;
                let layout = cuteafd_loader_placement::placement::HopLinkLayout::new(&plan, &spec)
                    .context("Step-5 hop control layout")?;
                physical(&mut fixed, &mut backings, rank, Category::Transport,
                    "residual hop control", vec![layout.control_bytes])?;
                let slot = inputs.hops().rows * inputs.hops().row_bytes;
                if hops[rank] > 0 {
                    ensure!(slot > 0 && hops[rank] % slot == 0, "Step-5 hop request inventory");
                    backings.push(GranularityBacking { backing: format!("step5.hops.{rank}"),
                        requests: vec![slot; usize::try_from(hops[rank] / slot)?] });
                }
            }
            if !backings.is_empty() {
                granularity.push(allocation_granularity_component(AllocationGranularity {
                    id: format!("step5.runtime.{rank}.tail"), location: Location::coordinator(rank as u8),
                    lifetime: Lifetime::RESIDENT, backings, evidence: GranularityEvidence::Forecast,
                }, maximum_pages)?);
            }
        }
        let heads = native.iter().enumerate().flat_map(|(rank, native)| native.vocabulary_heads.iter()
            .map(move |head| {
                let mode = if head == "target" { inputs.bf16_target_head } else { serving::BlasHead::Gemm };
                serving::BlasOwners {
                    name: format!("step5/vocabulary/{head}"), process: "coordinator".into(),
                    thread: "step5/blas/serve".into(), location: Location::coordinator(rank as u8),
                    gemm: mode.gemm(), lt: mode.lt(),
                    lifetime: Lifetime::RESIDENT, activation: Activation::always(),
                }
            })).collect::<Vec<_>>();
        let mut runtime = serving::blas_components("sm_120", &heads, maximum_pages, PhaseOrder::TARGET_THEN_DRAFT)?;
        if inputs.decode_graphs {
            for rank in 0..ranks {
                let reserve = crate::serving_capacity::step5_graphs::policy(inputs.graph_layout, ranks, rank)?;
                runtime.push(Component { activation: Activation::always(), bytes: ByteCurve::fixed(reserve.bytes, maximum_pages),
                    kind: ComponentKind::Allowance(Allowance { location: Location::coordinator(rank as u8),
                        bytes: reserve.bytes, lifetime: Lifetime { first: Phase::Warmup, last: Phase::Growth },
                        assumed: false, source: cuteafd_loader_placement::placement::graph_reserve::source(&format!("step5.graphs.{rank}")) }) });
            }
        }
        let peak = crate::plan::families::step5::admission::startup_peak_live_streams();
        let bytes = cuda_stream_slab_bytes(peak)?;
        for rank in 0..ranks {
            // Slab residency survives delivery-stream retirement. This is not
            // a cudaMalloc request, so it receives no allocation-tail charge.
            runtime.push(Component { activation: Activation::always(), bytes: ByteCurve::fixed(bytes, maximum_pages),
                kind: ComponentKind::PhysicalAllowance(Allowance { location: Location::coordinator(rank as u8), bytes,
                    lifetime: Lifetime::RESIDENT, assumed: false,
                    source: format!("step5/driver-stream-slabs/gpu{rank} ({peak} peak live streams, SM120 driver/runtime13020 LAZY, #1511 2026-11-08)") }) });
        }
        Ok(Figures { cache, marks, fixed, weights, granularity, runtime, hops })
    }

    /// The live/offline request: explicit CLI values stay strict, zero and
    /// omission both select automatic admission.
    pub fn request(&self) -> Request {
        Request {
            context: self.inputs.serving_context,
            pool: PoolPolicy::normalize_request(self.inputs.requested_pool)
                .map_or(Pin::Auto, Pin::Exact),
            onboard: match self.inputs.onboard.as_ref().map(|onboard| onboard.mode) {
                None | Some(cuteafd_loader_placement::placement::Onboard::Auto) => Pin::Auto,
                Some(cuteafd_loader_placement::placement::Onboard::Layers(count)) => Pin::Exact(count as u64),
            },
            prefill: Pin::Exact(self.prefill),
            operation: Operation::Serving,
            resident_weight_limit: self.inputs.resident_weight_limit,
            spark_reply_formats: self.inputs.spark_reply_formats,
        }
    }

    /// Charges the expert owners an ordered onboarding prefix holds: one
    /// cumulative owner set per count option, so option k prices layers[..k],
    /// plus one arena plane while any layer is onboarded.
    fn expert_components(
        &self,
        contract: &mut Contract,
        onboard: Option<usize>,
    ) -> Result<(), Refusal> {
        let Some(onboard) = onboard else { return Ok(()) };
        let mut sums = vec![0u64; self.gpus];
        for (position, &layer) in self.routes.iter().enumerate() {
            let cost = self.expert.get(position).copied().unwrap_or(NO_EXPERT);
            for gpu in 0..self.gpus {
                let part = if self.gpus == 2 {
                    cost.half[gpu].resident
                } else {
                    cost.whole.resident
                };
                sums[gpu] = sums[gpu]
                    .checked_add(part)
                    .ok_or(Refusal::Overflow("Step-5 onboarded expert sum"))?;
            }
            for gpu in 0..self.gpus {
                let bytes = sums[gpu];
                if bytes == 0 {
                    continue;
                }
                let owner = Allocation::buffer(
                    format!("step5.expert.{layer}.{gpu}"),
                    Location::coordinator(gpu as u8),
                    bytes,
                    Lifetime::RESIDENT,
                    Category::Experts,
                    "Step-5 onboarded routed expert",
                );
                for component in [
                    Component::resident_weight(
                        ResidentWeight::from_allocation(&owner, ResidentWeights(bytes)),
                        ByteCurve::fixed(bytes, self.maximum_pages),
                    ),
                    Component::allocation(
                        owner,
                        ByteCurve::fixed(bytes, self.maximum_pages),
                        false,
                        self.maximum_pages,
                    ),
                ] {
                    contract.components.push(Component {
                        activation: Activation::choice(onboard, position + 1),
                        ..component
                    });
                }
                contract.components.push(Component {
                    activation: Activation::choice(onboard, position + 1),
                    ..allocation_granularity_component(AllocationGranularity {
                        id: format!("step5.expert.{layer}.{gpu}.tail"), location: Location::coordinator(gpu as u8),
                        lifetime: Lifetime::RESIDENT,
                        backings: vec![GranularityBacking { backing: format!("step5.expert.{layer}.{gpu}"),
                            requests: vec![bytes] }], evidence: GranularityEvidence::Forecast,
                    }, self.maximum_pages)?
                });
            }
        }
        // The arena plane is held by every count option that onboards a layer.
        let clauses = (1..=self.routes.len())
            .map(|option| vec![Choice { variable: onboard, option }])
            .collect::<Vec<_>>();
        for gpu in 0..self.gpus {
            let bytes = self.arena[gpu];
            if bytes == 0 {
                continue;
            }
            let owner = Allocation::buffer(
                format!("step5.expert.arena.{gpu}"),
                Location::coordinator(gpu as u8),
                bytes,
                Lifetime::RESIDENT,
                Category::Experts,
                "Step-5 RTX expert arena",
            );
            let mut requests = self.inputs.onboard.as_ref().and_then(|o| o.workspace_requests.get(gpu))
                .ok_or_else(|| Refusal::InvalidFact("Step-5 missing expert workspace requests".into()))?.clone();
            if self.gpus == 2 && self.inputs.peer_diagnostics {
                let progress = cuteafd_loader_placement::serving_capacity::PeerStorageLayout::new(
                    2 * self.inputs.waves, 1, true)
                    .map_err(|e| Refusal::InvalidFact(e.to_string()))?.progress_bytes as u64;
                requests.push(progress);
            }
            if requests.iter().try_fold(0u64, |sum, &bytes| sum.checked_add(bytes)) != Some(bytes) {
                return Err(Refusal::InvalidFact("Step-5 expert workspace request total".into()));
            }
            let tail = allocation_granularity_component(AllocationGranularity {
                id: format!("step5.expert.arena.{gpu}.tail"), location: owner.location,
                lifetime: owner.lifetime, backings: vec![GranularityBacking {
                    backing: owner.id.clone(), requests: requests.clone(),
                }], evidence: GranularityEvidence::Forecast,
            }, self.maximum_pages)?;
            for component in [Component::allocation(owner,
                ByteCurve::fixed(bytes, self.maximum_pages), false, self.maximum_pages), tail] {
                contract.components.push(Component { activation: Activation { clauses: clauses.clone() }, ..component });
            }
        }
        Ok(())
    }
}

impl Recipe for Step5Recipe<'_> {
    fn prepare(&self, request: &Request) -> Result<Contract, Refusal> {
        if self.gpus != self.inputs.inventory.gpus.len()
            || !(1..=2).contains(&self.gpus)
            || self.attention.len() != self.cfg.layers
            || self.maximum_pages == 0
            || self.maximum_pages == u64::MAX
            || request.context.maximum != self.inputs.context
            || request.context.maximum < FLOOR
            || request.context.maximum > self.cfg.max_context
            || self.counts.len() != self.routes.len() + 1
            || self.destination.is_empty()
            || self.cfg.layers != 92
        {
            return Err(Refusal::InvalidFact("Step-5 invalid contract extent".into()));
        }
        let mut contract = Contract {
            phase_order: PhaseOrder::TARGET_THEN_DRAFT,
            spark_reply_formats: (self.inputs.inventory.spark_ranks > 0).then(|| cuteafd_core::spark_reply::SparkReplyFormats {
                prefill: Some(request.spark_reply_formats.prefill(false)),
                decode: Some(request.spark_reply_formats.decode()),
            }),
            resident_weight_limit: request.resident_weight_limit,
            page_rows: self.page_rows,
            pool_page_multiple: 1,
            maximum_pages: self.maximum_pages,
            gpus: self.gpus,
            variables: vec![Variable::Prefill(vec![self.prefill])],
            requires: vec![],
            components: vec![],
        };
        contract.variables.push(Variable::Lanes(vec![self.lanes]));
        contract
            .variables
            .push(Variable::Embedding(vec![EmbeddingHome::Device(0)]));
        // Without an onboarding profile the domain is a single zero: nothing
        // may be onboarded, and the per-layer expert owners are never active.
        let onboard = self.inputs.onboard.as_ref().map(|_| {
            let index = contract.variables.len();
            contract.variables.push(Variable::Onboard {
                layers: self.routes.clone(),
                destination: self.destination.clone(),
                counts: self.counts.clone(),
            });
            index
        });
        if self.inputs.inventory.spark_ranks > 0 {
            contract.variables.push(Variable::ExpertHome {
                layers: self.routes.clone(),
                rank_sets: vec![(0..self.inputs.inventory.spark_ranks as u8).collect()],
            });
        } else if let Some(variable) = onboard {
            for option in 0..self.routes.len() {
                contract.requires.push(Requires { when: Choice { variable, option }, any_of: vec![] });
            }
        } else {
            return Err(Refusal::Unsupported);
        }
        contract.components.extend(self.figures.weights.iter().chain(&self.figures.granularity).chain(&self.figures.runtime).cloned());
        for demand in &self.figures.fixed {
            let location = Location::coordinator(demand.gpu);
            let owner = Allocation::buffer(
                owner_id(demand.gpu, &demand.group),
                location,
                demand.bytes,
                Lifetime::RESIDENT,
                demand.category,
                demand.group.clone(),
            );
            if demand.resident_weights.0 > 0 {
                contract.components.push(Component::resident_weight(
                    ResidentWeight::from_allocation(&owner, demand.resident_weights),
                    ByteCurve::fixed(demand.resident_weights.0, self.maximum_pages),
                ));
            }
            // All fixed demands, including pending program code, are physical.
            contract.components.push(Component::fixed_occupancy(owner, self.maximum_pages));
        }
        for rank in 0..self.gpus {
            let unit = self
                .figures
                .cache
                .geometry
                .ranks
                .get(rank)
                .ok_or_else(|| Refusal::InvalidFact("Step-5 pool geometry rank".into()))?
                .persistent_unit_bytes;
            let owner = Allocation::buffer(format!("step5.records.{rank}"),
                Location::coordinator(rank as u8), unit, Lifetime::RESIDENT, Category::Kv, "records");
            contract.components.push(Component::allocation(owner,
                pool_curve(unit, self.maximum_pages)?, false, self.maximum_pages));
        }
        for (rank, &bytes) in self.figures.hops.iter().enumerate() {
            if bytes == 0 {
                continue;
            }
            let owner = Allocation::buffer(format!("step5.hops.{rank}"),
                Location::coordinator(rank as u8), bytes, Lifetime::RESIDENT, Category::Transport,
                "residual hops");
            contract.components.push(Component::allocation(owner,
                ByteCurve::fixed(bytes, self.maximum_pages), false, self.maximum_pages));
        }
        for (id, location, category, bytes, lifetime) in [
            ("prefix", Location::PINNED, Category::Prefix, self.host_cache_bytes,
                Lifetime { first: Phase::Ready, last: Phase::Growth }),
            ("logits", Location::HOST, Category::Staging,
                cuteafd_core::memory_layout::host_logits_bytes(
                    self.inputs.rows.min(64) as u64,
                    self.inputs.rows.min(64) as u64,
                    self.cfg.vocab as u64).ok_or(Refusal::Overflow("Step-5 host logits"))?,
                Lifetime { first: Phase::Ready, last: Phase::Growth }),
        ] {
            let owner = Allocation::buffer(format!("step5.host.{id}"), location, bytes, lifetime,
                category, format!("Step-5 host {id}"));
            contract.components.push(Component::allocation(owner,
                ByteCurve::fixed(bytes, self.maximum_pages), true, self.maximum_pages));
        }
        let transport = if self.inputs.inventory.spark_ranks == 0 { [0; 3] } else {
            cuteafd_loader_placement::serving_capacity::spark_host_transport(cuteafd_core::ExpertGeometry::STEP5,
            1, self.inputs.inventory.spark_ranks, false, false, false,
            self.inputs.unit_rows() as u64, self.inputs.unit_rows() as u64, self.inputs.waves as u64, None)
            .map_err(|error| Refusal::InvalidFact(error.to_string()))? };
        for (kind, bytes) in [("egress", transport[1]), ("intake", transport[2])] {
            let owner = Allocation::buffer(format!("step5.host.transport.{kind}"), Location::PINNED,
                bytes, Lifetime::RESIDENT, Category::Transport, format!("Step-5 host transport {kind}"));
            contract.components.push(Component::allocation(owner,
                ByteCurve::fixed(bytes, self.maximum_pages), false, self.maximum_pages));
        }
        if self.depth > 0 {
            let bytes = crate::plan::families::step5::native::mtp_host_staging_bytes(
                self.inputs.unit_rows(),
                self.depth,
                self.inputs.sequences,
            )
            .map_err(|error| Refusal::InvalidFact(error.to_string()))?;
            let owner = Allocation::buffer("step5.host.mtp.uploads", Location::PINNED, bytes,
                Lifetime::RESIDENT, Category::Staging, "Step-5 MTP host uploads");
            contract.components.push(Component::allocation(owner,
                ByteCurve::fixed(bytes, self.maximum_pages), false, self.maximum_pages));
        }
        // One compact mirror per independently reserved bank on every CSA-bearing rank.
        for rank in 0..self.figures.cache.ranks.len() {
            if let Some(bms) = self.figures.cache.bms_rank(rank, self.inputs.sequences,
                self.inputs.rows.min(DECODE_ROWS), self.inputs.unit_rows(), self.inputs.rows)
                .map_err(|err| Refusal::InvalidFact(err.to_string()))? {
                for (kind, bytes) in [("prefill", bms.seal_list.prefill_bytes),
                    ("commit", bms.seal_list.commit_bytes)] {
                    let owner = Allocation::buffer(format!("step5.host.upload.bms_seal_{kind}.{rank}"),
                        Location::PINNED, bytes, Lifetime::RESIDENT, Category::Staging,
                        cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER);
                    contract.components.push(Component::allocation(owner,
                        ByteCurve::fixed(bytes, self.maximum_pages), false, self.maximum_pages));
                }
            }
        }
        if self.inputs.host.retained_sync_h2d_bytes > 0 {
            let bytes = self.inputs.host.retained_sync_h2d_bytes;
            let owner = Allocation::buffer("step5.host.sync_h2d", Location::PINNED, bytes,
                Lifetime::RESIDENT, Category::Staging, "Step-5 retained synchronous H2D staging");
            contract.components.push(Component::allocation(owner,
                ByteCurve::fixed(bytes, self.maximum_pages), false, self.maximum_pages));
        }
        for owner in self.inputs.host.attention_mount_load.allocations("step5.attention.load") {
            contract.components.push(Component::allocation(owner.clone(),
                ByteCurve::fixed(owner.bytes, self.maximum_pages), false, self.maximum_pages));
        }
        for (rank, gpu) in self.inputs.inventory.gpus.iter().enumerate() {
            if let Some(occupied) = sampled_occupancy(gpu)?.filter(|bytes| *bytes > 0) {
                contract.components.push(Component { activation: Activation::always(),
                    bytes: ByteCurve::fixed(occupied, self.maximum_pages),
                    kind: ComponentKind::Allowance(Allowance { location: Location::coordinator(rank as u8),
                        bytes: occupied, lifetime: Lifetime::RESIDENT, assumed: false,
                        source: cuteafd_loader_placement::placement::sampled_baseline::source(&format!("Step-5 context and selected modules; {occupied} B occupied at the pre-weight CUDA free memory sample")) }) });
            }
        }
        self.expert_components(&mut contract, onboard)?;
        for (count, ranks) in self.inputs.spark_owners.iter().enumerate() {
            if ranks.len() != self.inputs.inventory.spark_ranks {
                return Err(Refusal::InvalidFact("Step-5 remote owner rank count".into()));
            }
            let activation = onboard.map_or_else(Activation::always, |variable| Activation::choice(variable, count));
            // Both sides register the same endpoint spans. The chosen suffix fixes
            // which ranks are active and whether native ingress reserves BF16 width.
            let rings = ranks.iter().try_fold(0u64, |n, rank| n.checked_add(rank.ring_bytes))
                .ok_or(Refusal::Overflow("Step-5 coordinator rings"))?;
            if rings > 0 {
                let owner = Allocation::buffer(format!("step5.host.transport.rings.{count}"), Location::PINNED,
                    rings, Lifetime::RESIDENT, Category::Transport, "Step-5 host transport rings");
                contract.components.push(Component { activation: activation.clone(),
                    ..Component::allocation(owner, ByteCurve::fixed(rings, self.maximum_pages), false, self.maximum_pages) });
            }
            for (rank, selected) in ranks.iter().enumerate() {
                let items = &selected.items;
                let location = Location { device: Device::Spark(rank as u8), domain: Domain::Managed };
                for (index, item) in items.iter().enumerate() {
                    let owner = Allocation::buffer(format!("step5.spark.{count}.{rank}.{index}"), location,
                        item.bytes, Lifetime::RESIDENT, item.category, &item.group);
                    if item.category == Category::Experts {
                        contract.components.push(Component { activation: activation.clone(),
                            bytes: ByteCurve::fixed(item.bytes, self.maximum_pages),
                            kind: ComponentKind::DriverPageTables { model: DriverPageTableModel::Sm121Arena,
                                location, lifetime: owner.lifetime, backing: owner.id.clone() } });
                    }
                    contract.components.push(Component { activation: activation.clone(),
                        ..Component::allocation(owner, ByteCurve::fixed(item.bytes, self.maximum_pages),
                            false, self.maximum_pages) });
                }
            }
        }
        if let Some(vision) = &self.inputs.vision {
            vision.extend(&mut contract.variables, &mut contract.components, self.maximum_pages)?;
            vision.require_spark_worker(&contract.variables, &mut contract.requires);
        }
        Ok(contract)
    }
}

fn sampled_occupancy(gpu: &cuteafd_loader_placement::placement::GpuBudget) -> Result<Option<u64>, Refusal> {
    match gpu.baseline {
        cuteafd_loader_placement::placement::Baseline::Measured { free_bytes } => gpu.capacity_bytes.checked_sub(free_bytes)
            .map(Some).ok_or_else(|| Refusal::InvalidFact("Step-5 sample exceeds physical capacity".into())),
        cuteafd_loader_placement::placement::Baseline::Planned { .. } => Ok(None),
    }
}

/// One physical budget per coordinator and Spark rank. Live pre-weight
/// occupancy is a named resident owner in the recipe, not a second deduction.
pub fn budgets(inputs: &RuntimeInputs) -> Result<Vec<Budget>, Refusal> {
    let mut budgets = Vec::new();
    for (rank, gpu) in inputs.inventory.gpus.iter().enumerate() {
        let baseline = match gpu.baseline {
            cuteafd_loader_placement::placement::Baseline::Measured { .. } => {
                sampled_occupancy(gpu)?;
                Baseline::Forecast { occupied: 0, assumed: false,
                    source: "physical capacity; pre-weight occupancy charged once in Step-5 recipe".into() }
            },
            cuteafd_loader_placement::placement::Baseline::Planned { context_bytes, loaded_bytes } => {
                Baseline::Forecast {
                    occupied: context_bytes
                        .checked_add(loaded_bytes)
                        .ok_or(Refusal::Overflow("Step-5 planned baseline"))?,
                    source: "offline CUDA context and loading forecast".into(),
                    assumed: true,
                }
            }
        };
        budgets.push(Budget {
            id: format!("rtx{rank}"),
            locations: vec![Location::coordinator(rank as u8)],
            physical_bytes: gpu.capacity_bytes,
            logical_bytes: gpu.capacity_bytes,
            baseline,
            headroom: gpu.reserve_bytes,
        });
    }
    for rank in 0..inputs.inventory.spark_ranks {
        let bytes = *inputs.spark_bytes.get(rank).filter(|bytes| **bytes > 0)
            .ok_or_else(|| Refusal::InvalidFact(format!("missing measured capacity for Step-5 Spark rank {rank}")))?;
        budgets.push(Budget {
            id: format!("spark{rank}"),
            locations: vec![Location {
                device: Device::Spark(rank as u8),
                domain: Domain::Managed,
            }],
            physical_bytes: bytes,
            logical_bytes: bytes,
            baseline: Baseline::Forecast {
                occupied: 0,
                source: "Spark target weights outlive each request".into(),
                assumed: true,
            },
            headroom: 0,
        });
    }
    let (total, available) = inputs.host.memory;
    budgets.push(Budget { id: "host".into(), locations: vec![Location::HOST, Location::PINNED],
        physical_bytes: total, logical_bytes: total,
        baseline: Baseline::Forecast { occupied: total.saturating_sub(available),
            source: "Step-5 pre-admission host MemAvailable".into(), assumed: false },
        headroom: cuteafd_loader_placement::placement::reserve::host(total, inputs.host.headroom) });
    Ok(budgets)
}

/// The solver's admitted owners, bound to the executor's placement.
#[derive(Debug, Clone)]
pub struct Admission {
    pub placement: Placement,
    pub ownership: ExecutionOwnership,
    pub cache: Step5CacheLayout,
    pub marks: usize,
    pub reservations: Vec<Reservation>,
    /// Exact fixed demands without the pool records.
    pub fixed: Vec<Demand>,
    pub host_geometry: cuteafd_core::prefix::HostCacheGeometry,
    pub host_cache_bytes: u64,
    pub solved: ResolvedPlan,
}

impl Step5Recipe<'_> {
    pub fn execution(&self, solved: &ResolvedPlan) -> Result<Admission> {
        ensure!(
            solved.decisions.prefill == self.prefill
                && solved.decisions.lanes == self.lanes
                && solved.decisions.embedding == Some(EmbeddingHome::Device(0))
                && solved.decisions.attention.is_empty()
                && solved.pool_tokens % self.page_rows == 0
                && solved.pool_tokens >= self.inputs.serving_context.required(),
            "Step-5 resolved execution differs from prepared geometry"
        );
        // Search prices physical backing bytes; receipts describe the actual cudaMalloc
        // request and its one separate tail, without changing the selected phase costs.
        let mut solved = solved.clone();
        let pages = solved.pool_tokens / self.page_rows;
        for rank in 0..self.gpus {
            let id = format!("step5.records.{rank}");
            let unit = self.figures.cache.geometry.ranks[rank].persistent_unit_bytes;
            let bytes = unit.checked_mul(pages).context("Step-5 records request overflow")?;
            if bytes == 0 { continue; }
            let root = solved.facts.allocations.iter_mut().find(|owner| owner.id == id)
                .context("Step-5 selected records owner missing")?;
            ensure!(root.bytes == pool_physical_bytes(unit, pages)?, "Step-5 searched records cost changed");
            root.bytes = bytes;
            root.shape = vec![bytes];
            if bytes > 0 {
                solved.facts.allocation_granularity.push(AllocationGranularity {
                    id: format!("{id}.tail"), location: root.location, lifetime: root.lifetime,
                    backings: vec![GranularityBacking { backing: id, requests: vec![bytes] }],
                    evidence: GranularityEvidence::Forecast,
                });
            }
        }
        let phases = evaluate(&solved.facts, &solved.budgets)?;
        ensure!(phases.len() == solved.phases.len() && phases.iter().zip(&solved.phases).all(|(exact, searched)|
            exact.budget == searched.budget && exact.phase == searched.phase && exact.available == searched.available
                && exact.owned.checked_add(exact.opaque) == searched.owned.checked_add(searched.opaque)),
            "Step-5 selected records refinement changed physical phase costs");
        solved.phases = phases;
        let onboarded = solved.decisions.onboard_layers.first().cloned().unwrap_or_default();
        ensure!(
            solved.decisions.onboard_layers.iter().all(|layers| *layers == onboarded)
                && onboarded.iter().copied().eq(self.routes.iter().copied().take(onboarded.len()))
                && (self.inputs.onboard.is_some() || onboarded.is_empty()),
            "Step-5 resolved onboarding differs from the prepared profile"
        );
        let layers = self
            .attention
            .iter()
            .enumerate()
            .map(|(layer, &mode)| LayerAssignment {
                mode,
                experts: if !self.cfg.moe[layer] {
                    ExpertHome::Dense
                } else if onboarded.contains(&layer) {
                    if self.gpus == 2 {
                        ExpertHome::RtxTp2
                    } else {
                        ExpertHome::RtxWhole { gpu: 0 }
                    }
                } else {
                    ExpertHome::Spark
                },
            })
            .collect::<Vec<_>>();
        let mut arena = vec![0u64; self.gpus];
        if !onboarded.is_empty() {
            for gpu in 0..self.gpus {
                arena[gpu] = self.arena[gpu];
            }
            for &layer in &onboarded {
                let position = self
                    .routes
                    .iter()
                    .position(|&routed| routed == layer)
                    .context("Step-5 onboarded layer is not routed")?;
                let cost = self.expert.get(position).copied().unwrap_or(NO_EXPERT);
                for gpu in 0..self.gpus {
                    let part = if self.gpus == 2 {
                        cost.half[gpu].resident
                    } else {
                        cost.whole.resident
                    };
                    arena[gpu] = arena[gpu]
                        .checked_add(part)
                        .context("Step-5 expert arena overflow")?;
                }
            }
        }
        let first = self.routes.first().copied().unwrap_or(0);
        let mut expert_ranges = (0..self.gpus)
            .map(|gpu| ExpertRange { first, layers: 0, peak_bytes: arena[gpu] })
            .collect::<Vec<_>>();
        let tp2 = if self.gpus == 2 && !onboarded.is_empty() {
            Some(Tp2Range { first, layers: onboarded.len(), peak_bytes: [arena[0], arena[1]] })
        } else {
            expert_ranges[0].layers = onboarded.len();
            None
        };
        let spec = self.inputs.hops();
        let placement = Placement {
            pool_tokens: solved.pool_tokens,
            pool_limits: PoolLimits(vec![]),
            attention_placement: AttentionPlacement::Layers,
            attention_by_kind: if self.gpus == 2 {
                vec![
                    (AttentionClass::Csa, AttentionPlacement::Layers),
                    (AttentionClass::Swa, AttentionPlacement::Heads),
                ]
            } else {
                vec![]
            },
            peer_row_bytes: 0,
            onboard_layers: onboarded.len(),
            max_pool_tokens_no_onboard: None,
            layers,
            movables: vec![],
            expert_ranges,
            residual: cuteafd_loader_placement::placement::residual_homes(&self.attention, &spec)?,
            hops: cuteafd_loader_placement::placement::plan_hops(&self.attention, &spec)?,
            tp2,
            draft_experts: None,
            items: (0..self.gpus)
                .map(|rank| solved.items(Location::coordinator(rank as u8)))
                .collect::<Result<Vec<_>, _>>()?,
        };
        EXECUTOR.check(&placement)?;
        let ownership = ExecutionOwnership::new(
            self.cfg,
            self.gpus,
            LayerExecutionPlan::new(&placement, spec)?,
        )?
        .with_onboarded(onboarded)?;
        let pages = solved.pool_tokens / self.page_rows;
        ensure!(pages <= u32::MAX as u64, "Step-5 pool page identifiers overflow");
        let reservations = (0..self.gpus)
            .map(|rank| Reservation::new(&self.figures.cache, rank, self.inputs.sequences as u64,
                self.marks, pages, usize::MAX))
            .collect::<Result<Vec<_>>>()?;
        let cache = self.figures.cache.clone();
        Ok(Admission {
            placement,
            ownership,
            cache,
            marks: usize::try_from(self.marks)?,
            reservations,
            fixed: self.figures.fixed.clone(),
            host_geometry: self.host_geometry,
            host_cache_bytes: self.host_cache_bytes,
            solved: solved.clone(),
        })
    }
}
