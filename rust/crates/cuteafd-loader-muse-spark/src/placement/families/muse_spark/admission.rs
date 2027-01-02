//! Muse Spark physical owners for the shared contract planner.
//!
//! A family supplies facts, never a private solver: this module names every
//! owner Muse charges (layer weights, KV, rings, marks, workspaces, transport,
//! expert arenas, bundled towers, drafter), where it lives and for which
//! lifetime. `cuteafd plan --layout` and serving startup build the same recipe
//! and run the same solve, so the two edges differ only in the coordinator
//! baseline (a planned forecast versus one measured sample) and in whether the
//! image's code is already loaded.
use super::{combine_tables_bytes, executor, intake, ring_rows, rope_tables, spark_endpoint,
    spark_reserve_bytes_for_rows, step_tables, tp2_partial_bytes, LocalPackage, MediaAdmission,
    MediaOptions, MuseDrafter, LANES, MUSE_SPARK, PAGE_ROWS};
#[cfg(test)]
use super::mark_bytes;
use crate::{families::muse_spark::core::CoreInventory, families::muse_spark::weight_layout::GlobalLayout, families::muse_spark::weight_layout::LayerLayout, families::muse_spark::MuseAttention, families::muse_spark::MuseSparkConfig};
use cuteafd_loader_placement::placement::planner::*;
use cuteafd_loader_placement::{placement::plan_hops, placement::residual_homes, placement::AttentionClass, placement::AttentionPlacement, placement::Demand, placement::ExpertHome, placement::ExpertRange, placement::HopSpec, placement::HopStorage, placement::LayerAssignment, placement::LayerMode, placement::Onboard, placement::Placement, placement::PoolLimits, placement::PoolPolicy, placement::ResidentWeights, placement::SparkBudgetInventory, placement::SparkWorkingSet, placement::TerminalHome, placement::Tp2Range};
use cuteafd_loader_plan::plan::encoder::EncoderPlacement;
use cuteafd_loader_plan::plan::MediaMode;
use cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan;
use cuteafd_core::memory_layout::{Basis, Category, Item};
use cuteafd_core::spark_reply::SparkReplyFormats;
use anyhow::Context as _;

/// A condition names a domain value, never a solver variable index: one
/// onboarding count or one joint bundled-tower option, or nothing at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum When {
    Onboard(usize),
    Encoder(usize),
}

#[derive(Debug, Clone)]
pub struct Case<T> {
    pub when: Vec<When>,
    pub value: T,
}

fn invalid(detail: &str) -> Refusal {
    Refusal::InvalidFact(format!("Muse Spark component contract: {detail}"))
}

fn anyhow_refusal(error: anyhow::Error) -> Refusal { invalid(&format!("{error:#}")) }

/// Physical dma-buf exportable mark arena bytes per coordinator rank charged by Muse admission
/// (`dmabuf_overalloc_bytes((mark_bytes * mark_slots).max(256), REMOTE_ARENA_DMABUF_ALIGN)`).
pub fn mark_arena_bytes(mark_bytes: u64, mark_slots: u64) -> Result<u64, Refusal> {
    if mark_slots == 0 {
        return Ok(0);
    }
    let logical = mark_bytes
        .checked_mul(mark_slots)
        .ok_or(Refusal::Overflow("Muse exact sliding marks"))?
        .max(256);
    let logical_usize = usize::try_from(logical)
        .map_err(|_| Refusal::Overflow("Muse exact sliding marks"))?;
    cuteafd_core::remote_arena::dmabuf_overalloc_bytes(
        logical_usize,
        cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN,
    )
    .map(|bytes| bytes as u64)
    .map_err(|err| invalid(&format!("Muse exact sliding marks dma-buf alignment failed: {err}")))
}

/// One coordinator GPU's planned budget: the CUDA context is the forecast
/// charge; everything else the family states as an owner.
pub fn planned_budget(gpu: u8, physical_bytes: u64, capacity_bytes: u64, headroom_bytes: u64, context_bytes: u64) -> Budget {
    Budget { id: format!("rtx{gpu}"), locations: vec![Location::coordinator(gpu)],
        physical_bytes, logical_bytes: capacity_bytes, headroom: headroom_bytes,
        baseline: Baseline::Forecast { occupied: context_bytes,
            source: "CUDA context and modules on the coordinator GPU".into(), assumed: false } }
}

/// A measured sample keeps physical occupancy independent of the logical cap.
pub fn measured_budget(gpu: u8, physical_bytes: u64, capacity_bytes: u64, headroom_bytes: u64, free_bytes: u64) -> Budget {
    Budget { id: format!("rtx{gpu}"), locations: vec![Location::coordinator(gpu)],
        physical_bytes, logical_bytes: capacity_bytes, headroom: headroom_bytes,
        baseline: Baseline::Sampled { free: free_bytes, phase: Phase::Load,
            source: "coordinator free memory at admission".into() } }
}

/// One Spark worker's managed arena: the operator budget is both ceilings, and
/// its I/O and runtime reserve are owners inside it (as the runtime charges them).
pub fn spark_budget(rank: u8, bytes: u64) -> Budget {
    Budget { id: format!("spark{rank}"),
        locations: vec![Location { device: Device::Spark(rank), domain: Domain::Managed }],
        physical_bytes: bytes, logical_bytes: bytes, headroom: 0,
        baseline: Baseline::Forecast { occupied: 0,
            source: "Spark worker arena owned by the serving process".into(), assumed: false } }
}

/// The one request both edges submit; no edge re-derives a pin.
pub fn production_request(context: impl Into<cuteafd_loader_placement::placement::planner::Context>, pool: Option<u64>, onboard: Onboard, prefill: PrefillShape,
    operation: Operation, resident_weight_limit: Option<ResidentWeights>,
    spark_reply_formats: cuteafd_core::spark_reply::SparkReplyFormats) -> Request {
    Request { context: context.into(),
        pool: PoolPolicy::normalize_request(pool).map_or(Pin::Auto, Pin::Exact),
        onboard: match onboard { Onboard::Auto => Pin::Auto, Onboard::Layers(n) => Pin::Exact(n as u64) },
        prefill: Pin::Exact(prefill), operation, resident_weight_limit, spark_reply_formats }
}

/// One host sample and the operator's retention settings. HOST and PINNED
/// consume the same physical budget; quotas are resolved before the solve.
#[derive(Debug, Clone, Copy)]
pub struct HostInput {
    pub total: u64,
    pub available: u64,
    pub reserve: u64,
    pub prefix_bytes: Option<u64>,
    pub prefix_entries: u64,
    pub media_bytes: Option<u64>,
    pub device_sampling: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct HostAdmission {
    pub prefix_bytes: u64,
    pub prefix_chunk: u64,
    pub media_bytes: u64,
}

/// Conservative estimate rounded above the complete 1,233,498,112-byte ordinary
/// RSS census; not an exact residual calibration of allocator/metadata state.
pub const HOST_RUNTIME: cuteafd_loader_placement::placement::inventory::MemoryFigure = cuteafd_loader_placement::placement::inventory::MemoryFigure {
    bytes: 1536 << 20,
    attribution: cuteafd_loader_placement::placement::inventory::FigureAttribution::Estimated {
        derivation: "1.5 GiB ordinary state; 2026-11-06 Muse min scheduler-ready RSS 1233498112 B rounded up (#1326)" },
    evidence: "planner-muse-close-build media smoke; complete ordinary RSS census (#1326)",
    producing_commit: "c6d6fd47efa3daeac460772673f9826e20a32944",
    identity: cuteafd_loader_placement::placement::inventory::FigureIdentity { declared_graphs: "Muse serving",
        programs_sha256: "unmeasured", native_sha256: "unmeasured", toolchain: "unmeasured",
        gpu_class: "sm120", driver: "unmeasured", layout: "Muse host ordinary residual" },
};

/// Streams that can be live at once on one coordinator GPU: the model stream
/// (`serve.rs` `Stream::new` per device), the push loader's copy streams
/// (`push_load::COPY_STREAMS`, used while the dense load is recorded), and the
/// transient rotary-table builder (`shared/rope.rs` `RotaryTables::load`).
/// Destroyed streams reuse driver slots, so only the peak counts (#1561).
pub fn startup_peak_live_streams() -> u64 { 1 + cuteafd_loader_placement::push_load::COPY_STREAMS as u64 + 1 }

impl HostInput {
    pub fn budget(self) -> Budget {
        Budget { id: "host".into(), locations: vec![Location::HOST, Location::PINNED],
            physical_bytes: self.total, logical_bytes: self.total, headroom: cuteafd_loader_placement::placement::reserve::host(self.total, self.reserve),
            baseline: Baseline::Sampled { free: self.available, phase: Phase::Load,
                source: "coordinator MemAvailable/cgroup working set before admission".into() } }
    }

    pub fn quotas(self, cfg: &MuseSparkConfig, context: u64, slots: u64) -> Result<HostAdmission, Refusal> {
        let default = crate::families::muse_spark::cache::DEFAULT_KV;
        let cache = crate::families::muse_spark::cache::MuseCacheLayout::with_formats(cfg, 1, default, default)
            .map_err(|error| invalid(&error.to_string()))?;
        self.quotas_for_layout(cfg, context, slots, &cache)
    }

    pub fn quotas_with_format(self, cfg: &MuseSparkConfig, context: u64, slots: u64,
        format: cuteafd_core::GqaRowKvLayout) -> Result<HostAdmission, Refusal> {
        let cache = crate::families::muse_spark::cache::MuseCacheLayout::with_format(cfg, 1, format)
            .map_err(|error| invalid(&error.to_string()))?;
        self.quotas_for_layout(cfg, context, slots, &cache)
    }

    pub fn quotas_for_layout(self, cfg: &MuseSparkConfig, context: u64, slots: u64,
        cache: &crate::families::muse_spark::cache::MuseCacheLayout) -> Result<HostAdmission, Refusal> {
        let geometry = host_geometry(cfg, cache, slots)?;
        let prefix_bytes = if self.prefix_entries == 0 { 0 } else {
            geometry.resolve(self.prefix_bytes, context, slots, self.total, geometry.chunk_bytes())
                .map_err(|error| invalid(&error.to_string()))? };
        Ok(HostAdmission { prefix_bytes, prefix_chunk: geometry.chunk_bytes().min(prefix_bytes),
            media_bytes: self.media_bytes.unwrap_or((8 << 30).min(self.total / 20)) })
    }
}

/// The host prefix tier's page and mark geometry: every rank's full-layer pages, and a mark of
/// every rank's sliding windows plus, for BMS pages, the open-page segment of the model's
/// channels (`HostCacheGeometry::with_bms_marks`; the device marks carry it split per rank).
pub fn host_geometry(cfg: &MuseSparkConfig, cache: &crate::families::muse_spark::cache::MuseCacheLayout, slots: u64)
    -> Result<cuteafd_core::prefix::HostCacheGeometry, Refusal> {
    let state = crate::families::muse_spark::cache::MuseStateLayout::new(cfg, cache, slots)
        .map_err(|error| invalid(&error.to_string()))?;
    let geometry = cuteafd_core::prefix::HostCacheGeometry { unit_rows: PAGE_ROWS,
        page_bytes: cache.geometry.ranks.iter().map(|rank| rank.persistent_unit_bytes).sum(),
        mark_bytes: state.window_bytes() * cache.ranks as u64, draft_bytes: 0, draft_page_bytes: 0 };
    match crate::families::muse_spark::cache::open_page_segment(cfg, 1, cache.full_format) {
        Some(segment) => geometry.with_bms_marks(segment).ok_or_else(|| invalid("Muse BMS mark geometry overflow")),
        None => Ok(geometry),
    }
}

/// Everything Muse knows before a solve: geometry, budgets and header-exact
/// cost tables, identical on the planned and measured edges.
pub struct ProductionInput<'a> {
    pub full_format: cuteafd_core::GqaRowServingLayout,
    pub sliding_format: cuteafd_core::GqaRowServingLayout,
    pub cfg: &'a MuseSparkConfig,
    pub core: &'a CoreInventory,
    /// Preweight resolution retained unchanged through admission and owner checks.
    pub projections: Vec<crate::families::muse_spark::weight_layout::RankProjections>,
    pub catalog: &'a cuteafd_loader_placement::OfficialV41Catalog,
    /// One coordinator budget per RTX plus one managed budget per Spark rank.
    pub budgets: Vec<Budget>,
    pub host: HostInput,
    pub prefill: PrefillPlan,
    pub bf16_target_head: serving::BlasHead,
    /// Active sequence slots (each owns its sliding rings).
    pub slots: u64,
    /// Resolved per-lane decode/verify row budget (`DECODE_ROWS`, 1..=128).
    pub decode_rows: u32,
    /// Device mark slots from the shared prefix rule (the host tier holds retention).
    pub mark_slots: u64,
    /// The compiled context floor; `pool` carries the resolved extent.
    pub context: u64,
    pub pool: PoolPolicy,
    pub partial_bf16_max_rows: usize,
    pub partial_reply_formats: cuteafd_core::spark_reply::SparkReplyFormats,
    /// The coordinator EXL3 package for onboarded layers.
    pub local: LocalPackage,
    /// The DFlash2 drafter, charged on the head GPU.
    pub drafter: Option<MuseDrafter>,
    /// Runtime-only code the image will load (the planner's full allowance,
    /// startup's not-yet-loaded remainder).
    pub fixed: Vec<Demand>,
    /// Bundled-tower headroom facts.
    pub media: MediaOptions,
    /// `--decode-graphs`: off charges no graph reserve.
    pub decode_graphs: bool,
    /// Planned bucketed decode graphs (`muse_graphs::buckets`): the bucketed census.
    pub graph_buckets: bool,
}

/// The prepared recipe plus everything the caller reports from it.
pub struct PreparedMuse<'a> {
    pub pool: PoolPolicy,
    cache: crate::families::muse_spark::cache::MuseCacheLayout,
    pub recipe: MuseRecipe<'a>,
    budgets: Vec<Budget>,
    local: LocalPackage,
    drafter: Option<MuseDrafter>,
    layouts: Vec<Vec<LayerLayout>>,
    global: GlobalLayout,
    projections: Vec<crate::families::muse_spark::weight_layout::RankProjections>,
    spark_budget: SparkBudgetInventory,
    host: HostAdmission,
}

/// The one admitted answer. Both edges read the same fields.
pub struct AdmittedMuse {
    pub cache: crate::families::muse_spark::cache::MuseCacheLayout,
    pub placement: Placement,
    pub spark: SparkWorkingSet,
    pub solved: ResolvedPlan,
    pub media: MediaAdmission,
    pub local: LocalPackage,
    pub drafter: Option<MuseDrafter>,
    /// The coordinator GPU the solve placed the drafter on (the target head).
    pub draft_home: Option<u8>,
    /// Per layer, per coordinator rank: the operands the device packs.
    pub layouts: Vec<Vec<LayerLayout>>,
    pub global: GlobalLayout,
    /// Per rank: the K6 programs it binds and their shared scratch.
    pub projections: Vec<crate::families::muse_spark::weight_layout::RankProjections>,
    /// Header-exact per-rank Spark arena slices for the selected onboarding.
    pub spark_budget: SparkBudgetInventory,
    pub solve_us: u64,
    pub host: HostAdmission,
}

impl AdmittedMuse {
    /// Bytes of one rank's layer weights across all layers.
    pub fn layer_bytes(&self, gpu: usize) -> anyhow::Result<u64> {
        self.layouts.iter().try_fold(0u64, |sum, ranks| {
            let bytes = ranks.get(gpu).context("Muse layout rank")?.bytes()? as u64;
            sum.checked_add(bytes).context("Muse layer bytes overflow")
        })
    }
}

/// The family's immutable cost terms. Every component byte figure is fixed;
/// the pool charge is the paged full-layer KV slope the contract prices per page.
pub struct MuseRecipe<'a> {
    pub cfg: &'a MuseSparkConfig,
    pub context: u64,
    pub gpus: usize,
    pub maximum_pages: u64,
    pub prefill: PrefillShape,
    pub attention: Vec<LayerMode>,
    pub spark_ranks: usize,
    /// Joint bundled-tower options, in preference order (`Off` last for `Auto`).
    pub encoders: Vec<(EncoderPlacement, EncoderPlacement)>,
    pub modes: (MediaMode, MediaMode),
    pub cases: Vec<Case<Vec<Component>>>,
    /// Expert arena peak per onboarding count, per GPU.
    pub peaks: Vec<[u64; 2]>,
    pub local: LocalPackage,
    /// The DFlash2 drafter whose head-adjacent owner the contract declares.
    pub drafter: Option<MuseDrafter>,
    pub head_backend: serving::BlasHead,
}

/// One allocation, dropped when it charges nothing.
fn buffer(id: String, location: Location, bytes: u64, lifetime: Lifetime, category: Category, group: &str,
    maximum: u64) -> Option<Component> {
    (bytes > 0).then(|| Component::allocation(
        Allocation::buffer(id, location, bytes, lifetime, category, group),
        ByteCurve::fixed(bytes, maximum), false, maximum))
}

/// Retained weights: their allocation plus the residency fact, whether or not
/// the allocation is still in the ledger.
fn weights(id: String, location: Location, bytes: u64, resident: u64, category: Category, group: &str,
    maximum: u64) -> Result<Vec<Component>, Refusal> {
    if resident > bytes { return Err(invalid("resident weights exceed their backing allocation")); }
    let mut out = buffer(id.clone(), location, bytes, Lifetime::RESIDENT, category, group, maximum)
        .into_iter().collect::<Vec<_>>();
    if resident > 0 {
        out.push(Component::resident_weight(ResidentWeight { id, location, weights: ResidentWeights(resident) },
            ByteCurve::fixed(resident, maximum)));
    }
    Ok(out)
}

/// Extend the already-checked 0..count-1 expert arena prefix by its next
/// layer, in rank order. The zero-layer case has no resident expert bytes.
fn advance_expert_prefix(sum: &mut [u64; 2], count: usize, gpus: usize,
    mut arena: impl FnMut(usize, usize) -> Result<u64, Refusal>) -> Result<(), Refusal> {
    if count > 0 {
        for gpu in 0..gpus {
            let bytes = arena(count - 1, gpu)?;
            sum[gpu] = sum[gpu].checked_add(bytes).ok_or(Refusal::Overflow("Muse expert arena"))?;
        }
    }
    Ok(())
}

/// The joint preference order of the two bundled towers: every Spark replica
/// set (the requested lead first), then the RTX owner, then — for automatic
/// media only — disabled last. No free-memory screen: the one solve decides
/// capacity, so a plan and a measured startup build the same order.
fn tower_options(media: &MediaOptions, gpus: usize, sparks: usize)
    -> Result<Vec<(EncoderPlacement, EncoderPlacement)>, Refusal> {
    use cuteafd_loader_plan::{plan::encoder::candidates, plan::encoder::encoder_placement, plan::encoder::EncoderGpuBudget, plan::encoder::EncoderHardware, plan::encoder::EncoderRequest, plan::encoder::EncoderSparkBudget};
    let hardware = EncoderHardware { v41: false,
        gpus: (0..gpus).map(|_| EncoderGpuBudget { free_bytes: u64::MAX, kv_target_bytes: 0 }).collect(),
        sparks: (0..sparks).map(|rank| EncoderSparkBudget { rank, host: format!("spark{rank}"), idle: false,
            expert_bytes: 0, free_bytes: u64::MAX }).collect() };
    let tower = |name: &str, mode: MediaMode, bytes: (u64, u64), copies: usize| -> Result<Vec<EncoderPlacement>, Refusal> {
        let mut list = candidates(&EncoderRequest { mode, weights: bytes.0, scratch: bytes.1, copies }, &hardware);
        if mode == MediaMode::Auto && bytes.0 > 0 {
            // Auto always closes its domain with Off; an enabled tower the
            // solver rejects is then reported by the shared capacity
            // diagnosis, while a selected Off shows as disabled media bytes.
            list.push(encoder_placement(MediaMode::Off, &hardware, 0, 0, 1));
        }
        if list.is_empty() {
            return Err(invalid(&format!("requested {name} tower ({mode:?}) has no executable device")));
        }
        Ok(list)
    };
    let vision = tower("vision", media.vision, media.vision_bytes, media.replicas)?;
    let audio = tower("audio", media.audio, media.audio_bytes, 1)?;
    Ok(vision.iter().flat_map(|vision| audio.iter().map(move |audio| (vision.clone(), audio.clone())))
        .collect())
}

/// Strided inline descales alias their record backing. `bytes` is the address
/// envelope, not a second charge; shape names only the FP32 scale elements.
fn scale_alias(id: String, backing: String, location: Location, lifetime: Lifetime,
    payload: u64, record: u64, heads: usize, bytes: ByteCurve, rows: ByteCurve, maximum: u64) -> Component {
    let mut owner = Allocation::buffer(id, location, bytes.at(1).expect("validated scale extent"), lifetime,
        Category::Kv, format!("Muse KV FP32 scale plane (record stride {record} B)"));
    owner.view = Some(View { backing, offset: payload });
    owner.dtype = "f32".into();
    owner.alignment = 16;
    owner.shape = vec![1, 2, heads as u64];
    let mut component = Component::allocation(owner, bytes, false, maximum);
    if let ComponentKind::Allocation { shape, .. } = &mut component.kind {
        *shape = vec![rows, ByteCurve::fixed(2, maximum), ByteCurve::fixed(heads as u64, maximum)];
    }
    component
}

/// Item kinds of one rank's BMS owners (`muse.kv_bms.{gpu}.{kind}`), in
/// [`crate::families::muse_spark::cache::MuseBmsPlan::owners`] order.
pub const BMS_OWNERS: [&str; 3] = ["staging", "seal_list", "launch_rows"];

/// The category every BMS owner is charged under; the runtime tags them to match.
pub const BMS_OWNER_CATEGORY: Category = Category::Kv;

impl<'a> ProductionInput<'a> {
    pub fn prepare(self) -> Result<PreparedMuse<'a>, Refusal> {
        let ProductionInput { full_format, sliding_format, cfg, core, projections, catalog, mut budgets, host, prefill, bf16_target_head, slots, decode_rows, mark_slots,
            context, pool, partial_bf16_max_rows, partial_reply_formats, local, drafter, fixed,
            media, decode_graphs, graph_buckets } = self;
        let coordinator = budgets.iter().filter(|budget| budget.locations.iter()
            .any(|location| matches!(location.device, Device::Coordinator(_)))).count();
        let spark_ranks = budgets.iter().filter(|budget| budget.locations.iter()
            .any(|location| matches!(location.device, Device::Spark(_)))).count();
        if !(1..=2).contains(&coordinator) || spark_ranks > 8 {
            return Err(invalid("Muse Spark runs on one or two RTX with at most eight Spark ranks"));
        }
        let maximum_pool_tokens = pool.maximum_tokens();
        if maximum_pool_tokens < context {
            return Err(Refusal::PoolBelowContext { tokens: maximum_pool_tokens, context });
        }
        if slots == 0 || context == 0 || context > cfg.max_position as u64 {
            return Err(invalid(&format!("slots {slots} / context {context} outside 1..={}", cfg.max_position)));
        }
        if !catalog.per_expert_output_norm() {
            return Err(invalid("Spark experts must carry their post-expert norm"));
        }
        let gpus = coordinator;
        let cache = crate::families::muse_spark::cache::MuseCacheLayout::with_formats(cfg, gpus, full_format, sliding_format)
            .map_err(|error| invalid(&error.to_string()))?;
        let state = crate::families::muse_spark::cache::MuseStateLayout::new(cfg, &cache, slots)
            .map_err(|error| invalid(&error.to_string()))?;
        let host_quotas = host.quotas_for_layout(cfg, context, slots, &cache)?;
        budgets.push(host.budget());
        let pair = gpus == 2;
        let (_, modes) = executor(gpus).map_err(anyhow_refusal)?;
        let attention = vec![modes[0]; cfg.layers];
        let layouts = (0..cfg.layers).map(|layer| LayerLayout::ranks(cfg, layer, gpus, core))
            .collect::<anyhow::Result<Vec<_>>>().map_err(anyhow_refusal)?;
        let global = GlobalLayout::new(cfg, core).map_err(anyhow_refusal)?;
        let maximum_pages = maximum_pool_tokens.div_ceil(PAGE_ROWS);
        let slots_usize = usize::try_from(slots).map_err(|_| Refusal::Overflow("Muse slots"))?;
        let unit_rows = usize::try_from(prefill.unit_rows).map_err(|_| Refusal::Overflow("Muse prefill rows"))?;
        let waves = usize::try_from(prefill.waves).map_err(|_| Refusal::Overflow("Muse prefill waves"))?;
        let rings = state.active_bytes();
        let marks = state.mark_bytes();
        let lane = crate::families::muse_spark::lane::LanePlanes::with_sliding_format(cfg, gpus, unit_rows, waves, sliding_format)
            .and_then(|planes| planes.bytes()).map_err(anyhow_refusal)? as u64;
        let tables = step_tables(unit_rows, slots_usize, context, waves, full_format).map_err(anyhow_refusal)?.bytes()
            as u64;
        if projections.len() != gpus { return Err(invalid("projection rank count differs from budgets")); }
        for (gpu, admitted) in projections.iter().enumerate() {
            let actual = layouts.iter().flat_map(|ranks| ranks[gpu].native.values().cloned()
                .map(crate::families::muse_spark::weight_layout::NativeRequest::new)).collect::<Vec<_>>();
            admitted.validate_native_owners(&actual, unit_rows)?;
        }
        let combine = combine_tables_bytes(unit_rows) as u64 * prefill.waves;
        let rope = rope_tables(cfg, context).map_err(anyhow_refusal)?.allocation_bytes;
        let decode_rows_usize = usize::try_from(decode_rows).map_err(|_| Refusal::Overflow("Muse decode rows"))?;
        // BMS full pages: each rank's open-page staging, seal list and launch rows (RFC #402 C8).
        let span_rows = usize::try_from(prefill.span_rows).map_err(|_| Refusal::Overflow("Muse prefill span"))?;
        if cache.full_format.bms_layout().is_some() && unit_rows.checked_mul(waves) != Some(span_rows) {
            return Err(invalid("Muse BMS prefill span differs from unit rows x waves"));
        }
        let bms_plan = crate::families::muse_spark::cache::MuseBmsPlan::new(cfg, &cache, slots_usize, decode_rows_usize, unit_rows, span_rows)
            .map_err(|error| invalid(&error.to_string()))?;
        let bms = bms_plan.map(|plan| plan.owners()).transpose().map_err(|error| invalid(&error.to_string()))?;
        let attention_scratch = crate::families::muse_spark::lane::attention_scratch_for_formats(
            cfg, gpus, decode_rows_usize, full_format, sliding_format)
            .map_err(anyhow_refusal)? as u64;
        let (stored, trimmed) = crate::families::muse_spark::lane::head_planes_for_rows(
            decode_rows_usize, global.stored_head_outputs(cfg.vocab_size), cfg.vocab_size)
            .map_err(anyhow_refusal)?;

        // Validate the same widest verify step the runtime seals.
        let cutoff = crate::families::muse_spark::replies::Cutoff::with_formats(partial_bf16_max_rows,
            crate::families::muse_spark::replies::DEFAULT_BF16_MAX_ROWS,
            partial_reply_formats).map_err(anyhow_refusal)?;
        let (_, planes) = intake(cfg, prefill, cutoff, slots_usize, spark_ranks).map_err(anyhow_refusal)?;
        let head_gpu = u8::try_from(gpus - 1).map_err(|_| Refusal::Overflow("Muse GPUs"))?;

        // Fixed owners: the list the request builder charged, now with real
        // lifetimes and one uniform charge path.
        let mut components = cuteafd_loader_placement::placement::planner::serving::ServingOwners {
            selector: cuteafd_loader_placement::placement::planner::serving::SelectorOwners {
                location: Location::coordinator(head_gpu),
                capacity: decode_rows_usize, vocab: cfg.vocab_size,
                device_sampling: host.device_sampling },
            prefix: cuteafd_loader_placement::placement::planner::serving::HostPrefixOwners {
                quota_bytes: host_quotas.prefix_bytes, chunk_bytes: host_quotas.prefix_chunk },
        }.components(maximum_pages)?;
        let transport = super::host_transport(cfg, prefill, cutoff, slots_usize, spark_ranks)
            .map_err(anyhow_refusal)?;
        for (id, group, bytes) in [("rings", "transport/rdma-rings", transport.rings),
            ("egress", "transport/egress", transport.egress),
            ("intake", "spark-intake", transport.intake)] {
            components.extend(buffer(format!("muse.host.{id}"), Location::PINNED, bytes,
                Lifetime::RESIDENT, Category::Staging, group, maximum_pages));
        }

        components.push(Component { activation: Activation::always(),
            bytes: ByteCurve::fixed(HOST_RUNTIME.bytes, maximum_pages),
            kind: ComponentKind::Allowance(Allowance { location: Location::HOST, bytes: HOST_RUNTIME.bytes,
                lifetime: Lifetime::RESIDENT, source: HOST_RUNTIME.evidence.into(), assumed: true }) });
        for gpu in 0..gpus {
            let location = Location::coordinator(gpu as u8);
            // Driver stream slabs survive delivery-stream retirement and are
            // driver-allocated, not a cudaMalloc request, so they receive no
            // allocation-tail charge of their own.
            let peak = startup_peak_live_streams();
            let slab = cuda_stream_slab_bytes(peak)?;
            components.push(Component { activation: Activation::always(),
                bytes: ByteCurve::fixed(slab, maximum_pages),
                kind: ComponentKind::PhysicalAllowance(Allowance { location, bytes: slab,
                    lifetime: Lifetime::RESIDENT, assumed: false,
                    source: format!("muse/driver-stream-slabs/gpu{gpu} ({peak} peak live streams: \
                        model + {} push copies + transient rotary, SM120 driver/runtime13020 LAZY, \
                        #1511 2026-11-08)", cuteafd_loader_placement::push_load::COPY_STREAMS) }) });
            let rank_layers = layouts.iter().map(|ranks| &ranks[gpu]).collect::<Vec<_>>();
            let arena = crate::families::muse_spark::weight_layout::coordinator_arena(
                gpu, gpus, &global, &rank_layers).map_err(anyhow_refusal)?;
            components.extend(weight_arena_components(&arena, location, Lifetime::RESIDENT, maximum_pages, cuteafd_core::memory_layout::MemoryKind::Weights)?);
            if (gpu + 1 == gpus && global.head.is_some()) || rank_layers.iter().any(|layer| !layer.core.is_empty()) {
                components.push(cuteafd_loader_placement::shared::dense_read::trellis_device_staging(gpu as u8, maximum_pages));
            }
            let mount = crate::families::muse_spark::weight_layout::native_mount_load(
                layouts.iter().flat_map(|ranks| ranks[gpu].native.values())
                    .chain((gpu + 1 == gpus).then_some(global.head_native.as_ref()).flatten()))
                .map_err(anyhow_refusal)?;
            for owner in mount.allocations(&format!("muse.native.load.{gpu}")) {
                let bytes = ByteCurve::fixed(owner.bytes, maximum_pages);
                components.push(Component::allocation(owner, bytes, false, maximum_pages));
            }
            // Each fixed rank buffer is a single CUDA request, including all
            // waves or mark slots. The FP8 scale view shares the ring backing.
            let mut rank_buffer = |name: &str, bytes, category, group: &str| -> Result<(), Refusal> {
                let id = format!("muse.{name}.{gpu}");
                components.extend(buffer(id.clone(), location, bytes, Lifetime::RESIDENT, category, group, maximum_pages));
                components.extend(request_list_tail(&id, location, Lifetime::RESIDENT, vec![bytes], maximum_pages)?);
                Ok(())
            };
            rank_buffer("rings", rings, Category::Kv,
                &format!("sliding rings, {slots} sequences x {} layers", cfg.sliding_layers()))?;
            if mark_slots > 0 {
                let raw = mark_arena_bytes(marks, mark_slots)?;
                rank_buffer("marks", raw, Category::Prefix,
                    &format!("Muse exact sliding marks, {mark_slots} slots"))?;
            }
            rank_buffer("lane_planes", lane, Category::Workspace, "Muse lane planes")?;
            rank_buffer("attention_scratch", attention_scratch, Category::Workspace,
                "Muse attention split scratch")?;
            rank_buffer("step_tables", tables, Category::Workspace, "Muse step metadata")?;
            if let cuteafd_core::GqaRowServingLayout::Fp8 = sliding_format {
                let payload = cuteafd_core::GqaRowKvLayout::Fp8.payload_bytes(cfg.kv_heads / gpus, cfg.head_dim) as u64;
                let rank_record = cache.sliding_record_bytes;
                let rows = cfg.sliding_layers() as u64 * ring_rows(cfg).map_err(anyhow_refusal)? * slots;
                components.push(scale_alias(format!("muse.rings.{gpu}.scales"),
                    format!("muse.rings.{gpu}"), location, Lifetime::RESIDENT,
                    payload, rank_record, cfg.kv_heads / gpus,
                    ByteCurve::fixed(rows * rank_record - payload, maximum_pages),
                    ByteCurve::fixed(rows, maximum_pages), maximum_pages));
            }
            if let Some(scratch) = &projections[gpu].scratch {
                let bytes = scratch.bytes().map_err(anyhow_refusal)? as u64;
                components.extend(buffer(format!("muse.projections.{gpu}"), location, bytes,
                    Lifetime::RESIDENT, Category::Workspace, "Muse K6 projection scratch", maximum_pages));
            }
            let native = &projections[gpu].native_programs;
            if native.fp8_scratch_bytes > 0 {
                let group = if native.resolution == cuteafd_loader_placement::placement::planner::native_attention::NativeResolution::Assumed {
                    "Muse native FP8 projection scratch (assumed; program manifest absent)"
                } else { "Muse native FP8 projection scratch" };
                let owner = Allocation::buffer(format!("muse.native.scratch.{gpu}"), location,
                    native.fp8_scratch_bytes, Lifetime::RESIDENT, Category::Workspace, group);
                components.push(Component::allocation(owner, ByteCurve::fixed(native.fp8_scratch_bytes, maximum_pages),
                    false, maximum_pages));
            }
            components.extend(buffer(format!("muse.rope.{gpu}"), location, rope, Lifetime::RESIDENT,
                Category::Workspace, "Muse RoPE tables", maximum_pages));
            for (kind, owner) in BMS_OWNERS.iter().zip(bms.iter().flatten()) {
                components.extend(buffer(format!("muse.kv_bms.{gpu}.{kind}"), location, owner.bytes,
                    Lifetime::RESIDENT, BMS_OWNER_CATEGORY, &owner.name, maximum_pages));
            }
            if let Some(plan) = bms_plan {
                for (kind, bytes) in [("prefill", plan.seal_list.prefill_bytes), ("commit", plan.seal_list.commit_bytes)] {
                    components.extend(buffer(format!("muse.kv_bms.{gpu}.seal_upload.{kind}"), Location::PINNED, bytes,
                        Lifetime::RESIDENT, Category::Staging, cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER, maximum_pages));
                }
            }
            // Full layers page complete payload+scale records (and a BMS page's block-mean
            // headers): the only pool slope, split across a head-split pair like every other
            // per-layer owner.
            let slope = cache.page_bytes;
            for layer in 0..cfg.layers {
                if cfg.attention[layer] != MuseAttention::Full { continue; }
                components.push(Component::allocation(
                    Allocation::buffer(format!("muse.kv.{gpu}.{layer}"), location, slope, Lifetime::TARGET,
                        Category::Kv, "full-layer KV (paged K+V records)"),
                    ByteCurve::linear(slope, slope, maximum_pages), false, maximum_pages));
                if let cuteafd_core::GqaRowServingLayout::Fp8 = full_format {
                    let payload = cuteafd_core::GqaRowKvLayout::Fp8.payload_bytes(cfg.kv_heads / gpus, cfg.head_dim) as u64;
                    let rank_record = cache.record_bytes;
                    components.push(scale_alias(format!("muse.kv.{gpu}.{layer}.scales"),
                        format!("muse.kv.{gpu}.{layer}"), location, Lifetime::TARGET,
                        payload, rank_record, cfg.kv_heads / gpus,
                        ByteCurve::linear(slope - payload, slope, maximum_pages),
                        ByteCurve::linear(PAGE_ROWS, PAGE_ROWS, maximum_pages), maximum_pages));
                }
            }
        }
        components.extend(buffer("muse.combine".into(), Location::coordinator(0), combine, Lifetime::RESIDENT,
            Category::Workspace, "Muse Spark combine tables", maximum_pages));
        components.extend(buffer("muse.head_logits".into(), Location::coordinator(head_gpu),
            (stored + trimmed) as u64, Lifetime::RESIDENT, Category::Workspace, "Muse head logits",
            maximum_pages));
        // The head allocates the stored and trimmed planes separately.
        components.extend(request_list_tail("muse.head_logits", Location::coordinator(head_gpu),
            Lifetime::RESIDENT, vec![stored as u64, trimmed as u64], maximum_pages)?);
        if global.head.is_none() {
            components.extend(buffer("muse.head_workspace".into(), Location::coordinator(head_gpu),
                cuteafd_loader_placement::serving_capacity::GLMF_HEAD_WORKSPACE, Lifetime::RESIDENT,
                Category::Workspace, "Muse native target/drafter head workspace", maximum_pages));
        }

        components.extend(buffer("muse.partial_planes".into(), Location::coordinator(0), planes,
            Lifetime::RESIDENT, Category::Transport, "Muse Spark partial reply planes", maximum_pages));
        // SparkIntake::with_waves allocates one equal-sized backing per rank,
        // with all of that rank's waves sharing the same export range.
        if spark_ranks > 0 {
            components.extend(request_list_tail("muse.partial_planes", Location::coordinator(0),
                Lifetime::RESIDENT, vec![planes / spark_ranks as u64; spark_ranks], maximum_pages)?);
        }
        // The drafter is not a fixed owner: it borrows the target head (its
        // weights, embedding and taps), so its home is a declared domain.
        for (index, demand) in fixed.iter().enumerate() {
            if demand.bytes == 0 { continue; }
            components.extend(weights(format!("muse.fixed.{index}"), Location::coordinator(demand.gpu),
                demand.bytes, demand.resident_weights.0, demand.category, &demand.group, maximum_pages)?);
        }
        let mut cases = vec![Case { when: vec![], value: components }];

        // Expert arenas per onboarding count. A pair splits every routed layer
        // across both GPUs (TP2 halves plus the partial combine); one RTX holds
        // the whole layer. The executor workspace is charged exactly when a
        // layer is, and the Spark side keeps the intermediate slices of every
        // layer not onboarded.
        let manifest = catalog.exl3().ok_or_else(|| invalid("routed experts need EXL3 headers"))?;
        let tp2_partial = tp2_partial_bytes(cfg, unit_rows) as u64;
        let diagnostics = cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics();
        let arena = |layer: usize, world: usize, rank: usize| -> Result<u64, Refusal> {
            let residency = manifest.residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(layer), world, rank)
                .map_err(anyhow_refusal)?;
            let (_, bytes) = residency.device_arena_layout()
                .map_err(|error| invalid(&format!("Muse expert arena: {error}")))?;
            Ok(bytes as u64)
        };
        let working = SparkWorkingSet { rtx_layers: vec![], spark_layers: (0..cfg.layers).collect(),
            spark_ranks, prefill_lanes: LANES };
        let (endpoint, spark_rings) = spark_endpoint(prefill, cutoff, slots_usize).map_err(anyhow_refusal)?;
        let spark_bytes = budgets.iter().find(|budget| budget.locations.iter()
            .any(|location| matches!(location.device, Device::Spark(0))))
            .map_or(0, |budget| budget.physical_bytes);
        let spark_budget = if spark_ranks == 0 {
            SparkBudgetInventory { load_owners: Vec::new(), rank_budgets: Vec::new(), layers: working.spark_layers.clone(), resident: vec![], overhead: vec![], budget: 0 }
        } else {
            SparkBudgetInventory::exl3(catalog, &working, &[endpoint], spark_rings, spark_bytes,
                spark_reserve_bytes_for_rows(spark_ranks, prefill.waves, prefill.unit_rows, decode_rows).map_err(anyhow_refusal)?)
                .map_err(anyhow_refusal)?
        };
        let mut peaks = vec![[0u64; 2]; cfg.layers + 1];
        let mut expert_cases = Vec::with_capacity(cfg.layers + 1);
        // Count zero is a case too: with every routed layer on the Sparks, the
        // slice ledger is the whole Spark charge and must bind their budgets.
        let mut sum = [0u64; 2];
        for count in 0..=cfg.layers {
            advance_expert_prefix(&mut sum, count, gpus, |layer, gpu| {
                if pair { arena(layer, 2, gpu) } else { arena(layer, 1, 0) }
            })?;
            let mut components = Vec::new();
            let exchange = pair.then(|| crate::families::muse_spark::tp2::slot_sizes(
                cfg.hidden, cfg.expert_hidden, cfg.topk, unit_rows, count > 0)).transpose().map_err(anyhow_refusal)?;
            for gpu in 0..gpus {
                let location = Location::coordinator(gpu as u8);
                if let Some(sizes) = &exchange {
                    components.extend(serving::abortable_peer_components(&format!("muse.tp2_exchange.{gpu}"),
                        "Muse TP2 exchange slots", location, Lifetime::RESIDENT, sizes, diagnostics, maximum_pages)?);
                }
                // Price the captured FFN set within this onboarding candidate,
                // not after the solve whose available KV it changes.
                let graph = crate::serving_capacity::muse_graphs::policy(gpus, count, gpu, decode_graphs, graph_buckets)
                    .map_err(|error| anyhow_refusal(error.into()))?;
                components.push(Component { activation: Activation::always(),
                    bytes: ByteCurve::fixed(graph.bytes, maximum_pages),
                    kind: ComponentKind::Allowance(Allowance { location: Location::coordinator(gpu as u8), bytes: graph.bytes,
                        lifetime: Lifetime::RESIDENT, assumed: false,
                        source: cuteafd_loader_placement::placement::graph_reserve::source(&format!("muse_spark.graphs.{gpu}")) }) });
                // The executor workspace opens with the first onboarded layer:
                // a zero-layer case carries no coordinator expert demand.
                let mut bytes = 0;
                if count > 0 {
                    bytes = sum[gpu].checked_add(local.workspace()).ok_or(Refusal::Overflow("Muse expert arena"))?;
                    // onboard::budgets subtracts both planes on TP2. Keep its peak intact,
                    // but charge the peer plane only in the exchange and our own once here.
                    let own = tp2_partial / 2;
                    peaks[count][gpu] = bytes.checked_add(if pair { tp2_partial } else { own })
                        .ok_or(Refusal::Overflow("Muse partial planes"))?;
                    if pair {
                        let id = format!("muse.local_partials.{gpu}");
                        components.extend(buffer(id.clone(), location, own, Lifetime::RESIDENT,
                            Category::Workspace, "Muse local expert partials", maximum_pages));
                        components.extend(request_list_tail(&id, location, Lifetime::RESIDENT, vec![own], maximum_pages)?);
                    } else {
                        bytes = peaks[count][gpu];
                    }
                }
                let group = if pair { format!("TP2 expert layer halves 0..{count}") }
                    else { format!("resident routed layers 0..{count}") };
                components.extend(weights(format!("muse.experts.{gpu}.{count}"),
                    Location::coordinator(gpu as u8), bytes, sum[gpu], Category::Experts, &group,
                    maximum_pages)?);
            }
            for rank in 0..spark_ranks {
                let location = Location { device: Device::Spark(rank as u8), domain: Domain::Managed };
                if let Some(costs) = spark_budget.resident.get(rank).and_then(|costs| costs.get(count..)) {
                    components.extend(buffer(format!("muse.spark.experts.{rank}.{count}"), location,
                        costs.iter().sum::<u64>(), Lifetime::RESIDENT, Category::Experts,
                        "routed experts (intermediate slices)", maximum_pages));
                }
                if count < cfg.layers {
                    let runtime = cuteafd_core::memory_layout::spark_runtime_reserve_bytes(0)
                        .ok_or(Refusal::Overflow("Muse Spark reserve"))?;
                    let owners = spark_budget.overhead.get(rank).copied().unwrap_or(0)
                        .checked_sub(runtime).ok_or(Refusal::Overflow("Muse Spark owner decomposition"))?;
                    components.extend(buffer(format!("muse.spark.io.{rank}.{count}"), location,
                        owners, Lifetime::RESIDENT, Category::Workspace, "Spark I/O and execution owners", maximum_pages));
                    components.extend(buffer(format!("muse.spark.startup.{rank}.{count}"), location,
                        runtime, Lifetime::RESIDENT, Category::Runtime,
                        cuteafd_core::memory_layout::spark_runtime_reserve_group(), maximum_pages));
                    let resident = spark_budget.resident[rank][count..].iter().sum();
                    if resident != 0 {
                        components.push(Component {
                            activation: Activation::always(),
                            bytes: ByteCurve::fixed(resident, maximum_pages),
                            kind: ComponentKind::DriverPageTables {
                                model: DriverPageTableModel::Sm121Arena, location,
                                lifetime: Lifetime::RESIDENT,
                                backing: format!("muse.spark.experts.{rank}.{count}"),
                            },
                        });
                    }
                }
            }
            expert_cases.push(Case { when: vec![When::Onboard(count)], value: components });
        }

        // Bundled towers: one joint option per (vision, audio) candidate pair.
        let encoders = tower_options(&media, gpus, spark_ranks)?;
        let mut encoder_cases = Vec::with_capacity(encoders.len());
        for (option, (vision, audio)) in encoders.iter().enumerate() {
            let mut components = Vec::new();
            if vision.admitted_bytes() > 0 || audio.admitted_bytes() > 0 {
                components.extend(buffer(format!("muse.host.media.{option}"), Location::HOST,
                    host_quotas.media_bytes, Lifetime { first: Phase::Warmup, last: Phase::Growth },
                    Category::Embedding, "media/embedding-cache", maximum_pages));
            }
            for (name, placement) in [("vision", vision), ("audio", audio)] {
                let locations: Vec<Location> = match placement.kind {
                    cuteafd_loader_plan::plan::encoder::EncoderKind::Off => Vec::new(),
                    cuteafd_loader_plan::plan::encoder::EncoderKind::Rtx { gpu } => vec![Location::coordinator(gpu as u8)],
                    _ => placement.spark_ranks().into_iter()
                        .map(|rank| Location { device: Device::Spark(rank as u8), domain: Domain::Managed })
                        .collect(),
                };
                for (copy, location) in locations.into_iter().enumerate() {
                    // Residency is a coordinator ceiling; Spark towers are
                    // charged only inside their worker's managed arena.
                    let resident = if matches!(location.device, Device::Coordinator(_)) {
                        placement.weights
                    } else { 0 };
                    components.extend(weights(format!("muse.{name}.weights.{option}.{copy}"), location,
                        placement.weights, resident, Category::Weights, if name == "vision" { cuteafd_loader_placement::media::still_tower::vision_weight_arena_label() } else { "audio tower" },
                        maximum_pages)?);
                    components.extend(buffer(format!("muse.{name}.scratch.{option}.{copy}"), location,
                        placement.scratch, Lifetime::RESIDENT, Category::Workspace,
                        &format!("{name} scratch"), maximum_pages));
                }
            }
            encoder_cases.push(Case { when: vec![When::Encoder(option)], value: components });
        }
        cases.extend(expert_cases);
        cases.extend(encoder_cases);
        let recipe = MuseRecipe { cfg, context, gpus, maximum_pages,
            prefill: PrefillShape { rows: prefill.unit_rows, waves: prefill.waves }, attention,
            spark_ranks, encoders, modes: (media.vision, media.audio), cases, peaks, local: local.clone(),
            drafter: drafter.clone(), head_backend: if global.head.is_none() && global.head_native.is_none() { bf16_target_head } else { serving::BlasHead::Native } };
        Ok(PreparedMuse { pool, cache, recipe, budgets, local, drafter, layouts, global, projections,
            spark_budget, host: host_quotas })
    }
}

struct Domains {
    onboard: usize,
    encoders: usize,
}

impl Domains {
    /// The activation of one component condition: every option satisfying all
    /// of its conditions, as a cartesian product of single-choice clauses.
    fn activation(&self, when: &[When], onboard: usize, encoder: usize) -> Result<Activation, Refusal> {
        let mut domains = std::collections::BTreeMap::<usize, std::collections::BTreeSet<usize>>::new();
        for condition in when {
            let (variable, options): (usize, Vec<usize>) = match condition {
                When::Onboard(count) => {
                    if *count > self.onboard {
                        return Err(invalid("onboarding condition above the routed layer count"));
                    }
                    (onboard, vec![*count])
                }
                When::Encoder(option) => {
                    if *option >= self.encoders { return Err(invalid("encoder condition outside the options")); }
                    (encoder, vec![*option])
                }
            };
            match domains.get_mut(&variable) {
                Some(existing) => {
                    existing.retain(|option| options.contains(option));
                    if existing.is_empty() { return Err(invalid("contradictory component conditions")); }
                }
                None => { domains.insert(variable, options.into_iter().collect()); }
            }
        }
        let mut clauses = vec![vec![]];
        for (variable, options) in domains {
            clauses = clauses.into_iter().flat_map(|clause| {
                options.iter().map(move |&option| {
                    let mut clause = clause.clone();
                    clause.push(Choice { variable, option });
                    clause
                })
            }).collect();
        }
        Ok(Activation { clauses })
    }
}

impl MuseRecipe<'_> {
    /// Place the selected assignment: layer modes, expert homes, residual hops
    /// and the Spark working set. Plan and runtime read this verbatim.
    pub fn execution(&self, solved: &ResolvedPlan) -> Result<(Placement, SparkWorkingSet), Refusal> {
        if solved.decisions.attention != self.attention {
            return Err(invalid("resolved layer modes differ from the contract"));
        }
        let local: Vec<usize> = solved.decisions.onboard_layers.iter().flatten().copied()
            .collect::<std::collections::BTreeSet<_>>().into_iter().collect();
        let count = local.len();
        if count > self.cfg.layers || local.iter().copied().ne(0..count) {
            return Err(invalid("resolved onboarding is not the declared ordered prefix"));
        }
        let peak = *self.peaks.get(count).ok_or_else(|| invalid("resolved count outside the peaks"))?;
        let pair = self.gpus == 2;
        let assignments = (0..self.cfg.layers).map(|layer| LayerAssignment {
            mode: self.attention[layer],
            experts: if layer >= count { ExpertHome::Spark }
                else if pair { ExpertHome::RtxTp2 } else { ExpertHome::RtxWhole { gpu: 0 } },
        }).collect();
        let tp2 = (!local.is_empty() && pair)
            .then(|| Tp2Range { first: local[0], layers: count, peak_bytes: peak });
        let ranges = (0..self.gpus).map(|gpu| {
            if tp2.is_some() || local.is_empty() { ExpertRange { first: 0, layers: 0, peak_bytes: 0 } }
            else { ExpertRange { first: local[0], layers: count, peak_bytes: peak[gpu] } }
        }).collect();
        let hop_spec = HopSpec { storage: HopStorage::ReceiveSlots,
            row_bytes: (self.cfg.hidden as u64).checked_mul(2).ok_or(Refusal::Overflow("Muse hop rows"))?,
            rows: 0, lanes: 0, entry_gpu: 0, head_gpu: u8::try_from(self.gpus - 1).map_err(|_| Refusal::Overflow("Muse GPUs"))?,
            terminal: if pair { TerminalHome::Replicated } else { TerminalHome::AttentionOwner } };
        let residual = residual_homes(&self.attention, &hop_spec)
            .map_err(|error| invalid(&error.to_string()))?;
        let hops = plan_hops(&self.attention, &hop_spec).map_err(|error| invalid(&error.to_string()))?;
        let home = solved.decisions.draft_home;
        if home.is_some() != self.drafter.is_some()
            || home.is_some_and(|gpu| usize::from(gpu) + 1 != self.gpus) {
            return Err(invalid("resolved draft home differs from the declared head"));
        }
        let placement = Placement { pool_tokens: solved.pool_tokens, pool_limits: PoolLimits(vec![]),
            attention_placement: AttentionPlacement::Heads,
            attention_by_kind: vec![(AttentionClass::Gqa, AttentionPlacement::Heads),
                (AttentionClass::Swa, AttentionPlacement::Heads)],
            peer_row_bytes: 0, onboard_layers: count, max_pool_tokens_no_onboard: None,
            layers: assignments, movables: home.into_iter().map(|gpu| (cuteafd_loader_placement::placement::MovableId::Drafter, gpu)).collect(), expert_ranges: ranges, residual, hops, tp2, draft_experts: None,
            items: (0..self.gpus).map(|gpu| solved.items(Location::coordinator(gpu as u8)))
                .collect::<Result<_, _>>()? };
        MUSE_SPARK.check(&placement).map_err(|error| invalid(&error.to_string()))?;
        self.local.check(&placement).map_err(anyhow_refusal)?;
        let working = SparkWorkingSet { rtx_layers: local,
            spark_layers: (count..self.cfg.layers).collect(),
            spark_ranks: if count == self.cfg.layers { 0 } else { self.spark_ranks },
            prefill_lanes: LANES };
        Ok((placement, working))
    }

    /// The selected towers. An automatic tower the shared solution disabled
    /// carries the solution's own diagnostic, in the shared wording.
    fn media(&self, solved: &ResolvedPlan) -> Result<MediaAdmission, Refusal> {
        let option = solved.decisions.encoder.ok_or_else(|| invalid("missing admitted encoder"))?;
        let (vision, audio) = self.encoders.get(option)
            .ok_or_else(|| invalid("admitted encoder outside the prepared options"))?.clone();
        let mut spark_items = vec![Vec::new(); self.spark_ranks];
        for (name, placement) in [("vision", &vision), ("audio", &audio)] {
            let items = [Item::new(Category::Weights, if name == "vision" { cuteafd_loader_placement::media::still_tower::vision_weight_arena_label() } else { "audio tower" }, "BF16 native",
                placement.weights, Basis::Exact),
                Item::new(Category::Workspace, format!("{name} scratch"), "resident", placement.scratch,
                    Basis::Exact)];
            for rank in placement.spark_ranks() {
                let rank_items = spark_items.get_mut(rank)
                    .ok_or_else(|| invalid("tower rank outside the Spark worker set"))?;
                rank_items.extend(items.iter().cloned());
            }
        }
        // Only the vision tower's missing bytes are known: audio gives way to a larger pool and more layers on the cards.
        let (mut vision, mut audio) = (vision, audio);
        if self.modes.0 == MediaMode::Auto && !vision.vision_on() && self.encoders.iter().any(|(tower, _)| tower.vision_on()) {
            vision.declined(solved);
        }
        if self.modes.1 == MediaMode::Auto && !audio.vision_on() && self.encoders.iter().any(|(_, tower)| tower.vision_on()) {
            audio.reason = format!("{} in the chosen layout", cuteafd_loader_plan::plan::encoder::NO_ROOM);
        }
        Ok(MediaAdmission { vision, audio, spark_items })
    }
}

impl Recipe for MuseRecipe<'_> {
    fn prepare(&self, request: &Request) -> Result<Contract, Refusal> {
        if let (LocalPackage::Missing(package), Pin::Exact(n)) = (&self.local, request.onboard) {
            if n > 0 {
                return Err(invalid(&format!("{}; an explicit {n} RTX expert layers was requested",
                    LocalPackage::refusal(package))));
            }
        }
        if !(1..=2).contains(&self.gpus)
            || self.cfg.layers == 0
            || self.context == 0
            || request.context.maximum != self.context
            || self.maximum_pages == 0
            || self.maximum_pages == u64::MAX
            || self.prefill.rows == 0
            || self.prefill.waves == 0
            || self.attention.len() != self.cfg.layers
            || self.spark_ranks > 8
            || self.encoders.is_empty()
            || self.peaks.len() != self.cfg.layers + 1
        {
            return Err(invalid("invalid extent or empty domain"));
        }
        if self.attention.iter().any(|mode| match mode {
            LayerMode::HeadSplit => self.gpus != 2,
            LayerMode::Whole { gpu, .. } => usize::from(*gpu) >= self.gpus,
            _ => true,
        }) {
            return Err(invalid("layer mode outside the Muse executor"));
        }
        let mut contract = Contract {
            resident_weight_limit: request.resident_weight_limit,
            phase_order: PhaseOrder::TARGET_THEN_DRAFT,
            spark_reply_formats: Some(SparkReplyFormats {
                prefill: Some(request.spark_reply_formats.prefill(
                    cuteafd_core::ExpertGeometry::MUSE_SPARK.partial_replies())),
                decode: Some(request.spark_reply_formats.decode()),
            }),
            page_rows: PAGE_ROWS,
            pool_page_multiple: 1,
            maximum_pages: self.maximum_pages,
            gpus: self.gpus,
            variables: self.attention.iter().enumerate()
                .map(|(layer, &mode)| Variable::Attention { layer, values: vec![mode] })
                .collect(),
            requires: vec![],
            components: vec![],
        };
        contract.variables.push(Variable::Prefill(vec![self.prefill]));
        contract.variables.push(Variable::Lanes(vec![LANES]));
        let onboard = contract.variables.len();
        contract.variables.push(Variable::Onboard {
            layers: (0..self.cfg.layers).collect(),
            destination: (0..self.gpus as u8).collect(),
            counts: (0..=self.cfg.layers).collect(),
        });
        if self.spark_ranks == 0 {
            for option in 0..self.cfg.layers {
                contract.requires.push(Requires { when: Choice { variable: onboard, option }, any_of: vec![] });
            }
        }
        let encoder = contract.variables.len();
        contract.variables.push(Variable::Encoder(cuteafd_loader_plan::plan::encoder::solver_options(self.encoders.iter().map(|(vision, audio)| [vision, audio]))));
        // The DFlash2 drafter reads the target head, its embedding and its
        // taps, so the head GPU is its only home; declaring the domain keeps
        // the owner charged and named by the shared solve.
        if let Some(drafter) = &self.drafter {
            let home = u8::try_from(self.gpus - 1).map_err(|_| Refusal::Overflow("Muse GPUs"))?;
            let variable = contract.variables.len();
            contract.variables.push(Variable::DraftHome(vec![home]));
            let activation = Activation::choice(variable, 0);
            let lifetime = Lifetime { first: Phase::DraftLoad, last: Phase::Growth };
            let ranks = if drafter.tp2.is_empty() { 1 } else { 2 };
            if drafter.arena_requests.len() != ranks {
                return Err(invalid("Muse drafter arena recipes differ from its rank count"));
            }
            for rank in 0..ranks {
                let gpu = if ranks == 1 { home } else { (1 - rank) as u8 };
                let arena = drafter.arena(rank, gpu).map_err(anyhow_refusal)?;
                for mut component in weight_arena_components(&arena, Location::coordinator(gpu),
                    lifetime, self.maximum_pages, cuteafd_core::memory_layout::MemoryKind::DrafterWeights)? {
                    component.activation = activation.clone();
                    contract.components.push(component);
                }
            }
            if !drafter.tp2.is_empty() {
                if self.gpus != 2 || drafter.tp2.len() != 2 {
                    return Err(invalid("Muse TP2 drafter needs two rank-local layouts"));
                }
                for (rank, layout) in drafter.tp2.iter().enumerate() {
                    let location = Location::coordinator((1 - rank) as u8);
                    let prefix = format!("muse.drafter.rank{rank}");
                    let weights = layout.weight_owners().map(|owner| format!("{prefix}.{}", owner.id))
                        .collect::<std::collections::BTreeSet<_>>();
                    for owner in layout.allocations(&prefix, location).into_iter()
                        .filter(|owner| !weights.contains(&owner.id)) {
                        if owner.location == location {
                            if let Some(mut tail) = request_list_tail(&owner.id, location, owner.lifetime,
                                vec![owner.bytes], self.maximum_pages)? {
                                tail.activation = activation.clone();
                                contract.components.push(tail);
                            }
                        }
                        let bytes = ByteCurve::fixed(owner.bytes, self.maximum_pages);
                        let mut component = Component::allocation(owner, bytes, false, self.maximum_pages);
                        component.activation = activation.clone();
                        contract.components.push(component);
                    }
                }
            }
            let owned = if drafter.tp2.is_empty() {
                drafter.owned.checked_sub(drafter.weights.0).and_then(|bytes| bytes.checked_add(drafter.scratch))
                    .ok_or(Refusal::Overflow("Muse drafter nonweight storage"))?
            } else { 0 };
            let bytes = [owned, drafter.head_scratch, drafter.runtime].into_iter()
                .try_fold(0u64, |sum, bytes| sum.checked_add(bytes)).ok_or(Refusal::Overflow("Muse drafter"))?;
            if let Some(mut component) = buffer("muse.drafter".into(), Location::coordinator(home), bytes,
                Lifetime::RESIDENT, Category::Drafter, "Drafter", self.maximum_pages) {
                component.activation = activation.clone();
                contract.components.push(component);
                // MuseDraft allocates stored logits, trimmed logits and input ids separately.
                // Only the single-rank charge also contains the DFlash rings and workspace.
                let trimmed = drafter.runtime.checked_mul(self.cfg.vocab_size as u64)
                    .ok_or(Refusal::Overflow("Muse trimmed draft logits"))?;
                let stored = drafter.head_scratch.checked_sub(trimmed)
                    .ok_or_else(|| invalid("Muse drafter head scratch below trimmed logits"))?;
                let mut requests = vec![stored, trimmed, drafter.runtime];
                if drafter.tp2.is_empty() { requests.extend_from_slice(&drafter.single_requests); }
                if let Some(mut tail) = request_list_tail("muse.drafter", Location::coordinator(home),
                    Lifetime::RESIDENT, requests, self.maximum_pages)? {
                    tail.activation = activation;
                    contract.components.push(tail);
                }
            }
        }
        // A Spark tower keeps a retained expert worker: a full onboarding has
        // no Spark layer left to run it.
        for (option, (vision, audio)) in self.encoders.iter().enumerate() {
            if vision.spark_ranks().is_empty() && audio.spark_ranks().is_empty() { continue; }
            contract.requires.push(Requires { when: Choice { variable: encoder, option },
                any_of: (0..self.cfg.layers).map(|count| Choice { variable: onboard, option: count }).collect() });
        }
        let mut blas = Vec::new();
        if self.head_backend.bf16() {
            blas.push(serving::BlasOwners { name: "Muse shared target/drafter head".into(),
                process: "coordinator".into(), thread: "muse/blas/serve".into(),
                location: Location::coordinator((self.gpus - 1) as u8),
                gemm: self.head_backend.gemm(), lt: self.head_backend.lt(),
                lifetime: Lifetime::RESIDENT, activation: Activation::always() });
        }
        for (option, (vision, audio)) in self.encoders.iter().enumerate() {
            for (name, placement) in [("vision", vision), ("audio", audio)] {
                let locations = match placement.kind {
                    cuteafd_loader_plan::plan::encoder::EncoderKind::Off => vec![],
                    cuteafd_loader_plan::plan::encoder::EncoderKind::Rtx { gpu } => vec![Location::coordinator(gpu as u8)],
                    _ => placement.spark_ranks().into_iter().map(|rank| Location {
                        device: Device::Spark(rank as u8), domain: Domain::Managed }).collect(),
                };
                for location in locations {
                    blas.push(serving::BlasOwners { name: format!("Muse {name} {option}/{:?}", location.device),
                        process: match location.device { Device::Spark(rank) => format!("muse-media-worker-{rank}"),
                            _ => "coordinator".into() }, thread: "muse/blas/media".into(), location,
                        gemm: true, lt: false, lifetime: Lifetime::RESIDENT,
                        activation: Activation::choice(encoder, option) });
                }
            }
        }
        for arch in ["sm_120", "sm_121"] {
            let owners = blas.iter().filter(|owner| matches!(owner.location.device, Device::Coordinator(_))
                == (arch == "sm_120")).cloned().collect::<Vec<_>>();
            contract.components.extend(serving::blas_components(arch, &owners,
                self.maximum_pages, contract.phase_order)?);
        }
        let domains = Domains { onboard: self.cfg.layers, encoders: self.encoders.len() };
        for case in &self.cases {
            let activation = domains.activation(&case.when, onboard, encoder)?;
            for mut component in case.value.iter().cloned() {
                if component.activation != Activation::always() {
                    return Err(invalid("subrecipe supplied a private activation"));
                }
                component.activation = activation.clone();
                contract.components.push(component);
            }
        }
        // Even a single RTX without a drafter retains muse.combine. Pool all
        // small device requests together so it shares backing with draft metadata.
        // Large media towers and Spark owners must not multiply the pool's selection domain.
        let small = contract.components.iter().filter(|component| match &component.kind {
            ComponentKind::Allocation { template, .. } => template.location.domain == Domain::Device
                && template.bytes <= SM120_SHARED_REQUEST_BYTES,
            ComponentKind::AllocationGranularity(_) => true,
            _ => false,
        }).cloned().collect::<Vec<_>>();
        contract.components.extend(pooled_small_request_selections(&small, &contract.variables,
            contract.phase_order, self.maximum_pages)?);
        Ok(contract)
    }
}

/// The linked expert path remains required until local-only startup is qualified.
pub const LOCAL_ONLY_REFUSAL: Refusal = Refusal::MissingExecutor {
    family: "Muse Spark", executor: "coordinator-only routed experts", issue: 1395,
};

fn solve_sampled(request: Request, mut budgets: Vec<Budget>, recipe: &MuseRecipe<'_>, pool: &PoolPolicy)
    -> Result<ResolvedPlan, Refusal> {
    let mut contract = recipe.prepare(&request)?;
    cuteafd_loader_placement::placement::sampled_baseline::charge_once(&mut budgets, &mut contract, "Muse")?;
    struct Prepared(Contract);
    impl Recipe for Prepared {
        fn prepare(&self, _: &Request) -> Result<Contract, Refusal> { Ok(self.0.clone()) }
    }
    solve_prepared(request, budgets, &Prepared(contract), pool)
}

impl PreparedMuse<'_> {
    /// The single admission solve. Planner and serving call this one verb.
    pub fn admit(self, request: Request) -> Result<AdmittedMuse, Refusal> {
        let PreparedMuse { pool, cache, recipe, budgets, local, drafter, layouts, global, projections,
            spark_budget, mut host } = self;
        let started = std::time::Instant::now();
        let solved = solve_sampled(request, budgets, &recipe, &pool)?;
        let solve_us = started.elapsed().as_micros().try_into().unwrap_or(u64::MAX);
        let (placement, spark) = recipe.execution(&solved)?;
        if spark.spark_layers.is_empty() { return Err(LOCAL_ONLY_REFUSAL); }
        let media = recipe.media(&solved)?;
        if media.vision.admitted_bytes() == 0 && media.audio.admitted_bytes() == 0 { host.media_bytes = 0; }
        Ok(AdmittedMuse { cache, placement, spark, draft_home: solved.decisions.draft_home, solved, media, local,
            drafter, layouts, global, projections, spark_budget, solve_us, host })
    }
}

#[cfg(test)]
mod contract_tests {
    use super::*;

    #[test]
    fn expert_arena_running_prefix_matches_triangular_replay() -> Result<(), Refusal> {
        // Rank-distinct example byte counts test the arithmetic seam, without
        // another complete checkpoint solve. Every prefix must equal the old
        // checked triangular replay for TP1 and TP2.
        let layers = [[11u64, 23], [37, 41], [59, 71], [83, 97]];
        for gpus in 1..=2 {
            let mut sum = [0; 2];
            let mut seen = Vec::new();
            for count in 0..=layers.len() {
                advance_expert_prefix(&mut sum, count, gpus, |layer, gpu| {
                    seen.push((layer, gpu));
                    Ok(layers[layer][gpu])
                })?;
                let mut replay = [0u64; 2];
                for layer in &layers[..count] {
                    for gpu in 0..gpus {
                        replay[gpu] = replay[gpu].checked_add(layer[gpu])
                            .ok_or(Refusal::Overflow("Muse expert arena"))?;
                    }
                }
                assert_eq!(sum, replay, "TP{gpus}, count {count}");
            }
            assert_eq!(seen, (0..layers.len()).flat_map(|layer| (0..gpus).map(move |gpu|
                (layer, gpu))).collect::<Vec<_>>());
        }

        // The maximal valid prefix is retained, and crossing it refuses on the
        // same rank in the same order as the original checked-add loop.
        for overflowing_rank in 0..2 {
            let mut sum = [0; 2];
            advance_expert_prefix(&mut sum, 1, 2, |_, gpu| Ok(if gpu == overflowing_rank {
                u64::MAX
            } else { 7 }))?;
            let mut seen = Vec::new();
            assert!(matches!(advance_expert_prefix(&mut sum, 2, 2, |layer, gpu| {
                seen.push((layer, gpu));
                Ok(1)
            }), Err(Refusal::Overflow("Muse expert arena"))));
            assert_eq!(seen, (0..=overflowing_rank).map(|gpu| (1, gpu)).collect::<Vec<_>>());
        }
        Ok(())
    }

    /// Pool facts from the family's real per-rank page geometry.
    fn pool_facts(cfg: &MuseSparkConfig, cards: &[u64], context: impl Into<Context>,
        requested: Option<u64>) -> cuteafd_loader_placement::placement::PoolFacts {
        let cache = crate::families::muse_spark::cache::MuseCacheLayout::with_format(cfg, cards.len(),
            cuteafd_core::GqaRowKvLayout::Bf16).unwrap();
        let units = cache.geometry.ranks.iter().map(|rank| rank.persistent_unit_bytes).collect::<Vec<_>>();
        cuteafd_loader_plan::plan::testing::pool_facts(cards, context, requested, PAGE_ROWS, &units)
    }

    #[test]
    fn tp2_peer_slots_follow_onboarding_and_bind_each_gpu() -> anyhow::Result<()> {
        use crate::families::muse_spark::weight_layout::projections;
        use cuteafd_loader_plan::plan::testing;
        use cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics;
        let dir = tempfile::tempdir()?;
        testing::write_muse_spark_complete_headers(dir.path());
        let model = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let checkpoint = model.checkpoint();
        let cfg = MuseSparkConfig::from_hf(&checkpoint.config)?;
        let core = CoreInventory::from_checkpoint(&cfg, checkpoint)?;
        let cards = [96 << 30; 2];
        let mut budgets = cards.iter().enumerate().map(|(rank, &bytes)|
            planned_budget(rank as u8, bytes, bytes, 0, 0)).collect::<Vec<_>>();
        budgets.extend((0..6).map(|rank| spark_budget(rank, 120 << 30)));
        let shape = PrefillShape { rows: 2752, waves: 3 };
        let format = cuteafd_core::GqaRowKvLayout::Bf16.into();
        let prepared = ProductionInput {
            full_format: format, sliding_format: format, cfg: &cfg, core: &core,
            projections: projections(&cfg, &core, 2, 2752)?, catalog: model.expert_catalog()?, budgets,
            host: HostInput { total: 256 << 30, available: 256 << 30, reserve: 0, prefix_bytes: Some(0),
                prefix_entries: 0, media_bytes: None, device_sampling: true },
            prefill: PrefillPlan { unit_rows: shape.rows, waves: shape.waves, span_rows: shape.rows * shape.waves },
            bf16_target_head: serving::BlasHead::TensorLt, slots: 2, decode_rows: 64, mark_slots: 1, context: 8192,
            pool: cuteafd_loader_placement::placement::prepare_pool(pool_facts(&cfg, &cards, 8192, Some(8192)))?,
            partial_bf16_max_rows: crate::families::muse_spark::replies::DEFAULT_BF16_MAX_ROWS,
            partial_reply_formats: Default::default(), local: LocalPackage::Unknown, drafter: None, fixed: vec![],
            media: MediaOptions::from_checkpoint(checkpoint, MediaMode::Off, MediaMode::Off, 2)?,
            decode_graphs: true, graph_buckets: false,
        }.prepare()?;
        for count in [0, 1] {
            let request = production_request(8192, Some(8192), Onboard::Layers(count), shape,
                Operation::Serving, None, Default::default());
            let plan = solve_sampled(request, prepared.budgets.clone(), &prepared.recipe, &prepared.pool)?;
            let (core, half, own) = (2752 * 8192 * 4, 2752 * 4096, 2752 * 4096 * 8 * 2);
            let partial = if count > 0 { own } else { 256 };
            let slots = [core, core, half, partial, half, core, core];
            for gpu in 0..2 {
                let at = Location::coordinator(gpu as u8);
                let bytes = |id: &str| plan.facts.allocations.iter().find(|a| a.id == id && a.location == at)
                    .map_or(0, |a| a.bytes);
                let id = format!("muse.tp2_exchange.{gpu}");
                assert_eq!(bytes(&format!("{id}.recv")), slots.iter().sum::<u64>());
                assert_eq!(bytes(&format!("{id}.control")), 256);
                assert_eq!(bytes(&format!("{id}.abort")), 256);
                let progress = (8 * std::mem::size_of::<cuteafd_ffi::peer_exchange::PeerProgress>()).max(256);
                assert_eq!(bytes(&format!("{id}.progress")), if peer_wait_diagnostics() { progress as u64 } else { 0 });
                let tail = format!("{id}.recv.tail");
                let owner = plan.facts.allocation_granularity.iter().find(|o| o.id == tail).unwrap();
                assert_eq!(owner.requests(), slots);
                // Each 10.75 MiB half receives its own 12 MiB backing.
                assert_eq!(assert_tails_bind(&plan, &[&tail], at), 5 << 19);
                assert_pooled_small_rounding(&plan, at);
                let local = bytes(&format!("muse.local_partials.{gpu}"));
                assert_eq!(local, if count > 0 { own } else { 0 });
                let experts = format!("muse.experts.{gpu}.{count}");
                let weights = plan.facts.resident_weights.iter().find(|a| a.id == experts).map_or(0, |a| a.weights.0);
                assert_eq!(bytes(&experts), weights, "no partial plane in the expert arena");
                assert_eq!(weights + 2 * local, prepared.recipe.peaks[count][gpu]);
            }
        }
        Ok(())
    }

    fn trellis_staging_follows_each_muse_target_rank(model: &cuteafd_loader_plan::plan::testing::BudgetedPlanInput) -> anyhow::Result<()> {
        use crate::families::muse_spark::weight_layout::projections;
        use cuteafd_core::GqaRowKvLayout;
        use cuteafd_loader_plan::plan::MediaMode;
        let checkpoint = model.checkpoint();
        let cfg = MuseSparkConfig::from_hf(&checkpoint.config)?;
        let compact = CoreInventory::from_checkpoint(&cfg, checkpoint)?;
        let mut head_only = compact.clone();
        head_only.projections.retain(|name, _| name == "lm_head");
        for (core, expected) in [(&CoreInventory::default(), &[][..]), (&head_only, &[1][..]), (&compact, &[0, 1][..])] {
            let cards = [96 << 30; 2];
            let mut budgets = cards.iter().enumerate().map(|(rank, &bytes)|
                planned_budget(rank as u8, bytes, bytes, 0, 0)).collect::<Vec<_>>();
            budgets.extend((0..6).map(|rank| spark_budget(rank, 120 << 30)));
            let prepared = ProductionInput { full_format: GqaRowKvLayout::Bf16.into(), sliding_format: GqaRowKvLayout::Bf16.into(), cfg: &cfg, core,
                projections: projections(&cfg, core, 2, 64)?, catalog: model.expert_catalog()?, budgets,
                host: HostInput { total: 256 << 30, available: 256 << 30, reserve: 0, prefix_bytes: Some(0),
                    prefix_entries: 0, media_bytes: None, device_sampling: true },
                prefill: PrefillPlan { unit_rows: 64, waves: 1, span_rows: 64 }, bf16_target_head: serving::BlasHead::TensorLt,
                slots: 1, decode_rows: cuteafd_loader_plan::plan::decode_rows::DEFAULT_DECODE_ROWS, mark_slots: 1, context: 64,
                pool: cuteafd_loader_placement::placement::prepare_pool(pool_facts(&cfg, &cards, 64, Some(64)))?,
                partial_bf16_max_rows: crate::families::muse_spark::replies::DEFAULT_BF16_MAX_ROWS,
                partial_reply_formats: Default::default(), local: LocalPackage::Unknown,
                drafter: None, fixed: vec![], media: MediaOptions::from_checkpoint(checkpoint, MediaMode::Off, MediaMode::Off, 2)?,
                decode_graphs: true, graph_buckets: false,
            }.prepare()?;
            let request = production_request(64, Some(64), cuteafd_loader_placement::placement::Onboard::Auto,
                PrefillShape { rows: 64, waves: 1 }, Operation::Serving, None, Default::default());
            let contract = prepared.recipe.prepare(&request)?;
            let facts = contract.facts(&vec![0; contract.variables.len()], 1)?;
            cuteafd_loader_placement::shared::dense_read::assert_trellis_device_staging(&facts, expected);
        }
        Ok(())
    }

    fn mixed_full_and_sliding_admission_uses_rank_exact_geometry(model: &cuteafd_loader_plan::plan::testing::BudgetedPlanInput, full_matrix: bool) -> anyhow::Result<()> {
        use crate::{families::muse_spark::cache::MuseCacheLayout, families::muse_spark::cache::MuseStateLayout, families::muse_spark::weight_layout::projections};
        use cuteafd_core::GqaRowServingLayout;
        use cuteafd_loader_plan::{plan::testing, plan::MediaMode};
        let checkpoint = model.checkpoint();
        let cfg = MuseSparkConfig::from_hf(&checkpoint.config)?;
        let core = CoreInventory::from_checkpoint(&cfg, checkpoint)?;
        let full = GqaRowServingLayout::I8I4;
        let sliding = GqaRowServingLayout::Fp8;
        for ranks in [2] {
            let cache = MuseCacheLayout::with_formats(&cfg, ranks, full, sliding)?;
            let state = MuseStateLayout::new(&cfg, &cache, 2)?;
            let cards = vec![96 << 30; ranks];
            let mut budgets = cards.iter().enumerate().map(|(rank, &bytes)|
                planned_budget(rank as u8, bytes, bytes, 0, 0)).collect::<Vec<_>>();
            budgets.extend((0..6).map(|rank| spark_budget(rank, 120 << 30)));
            let units = cache.geometry.ranks.iter().map(|rank| rank.persistent_unit_bytes).collect::<Vec<_>>();
            let pool = cuteafd_loader_placement::placement::prepare_pool(testing::pool_facts(&cards, 64, Some(64), PAGE_ROWS, &units))?;
            let prepared = ProductionInput {
                full_format: full, sliding_format: sliding, cfg: &cfg, core: &core,
                projections: projections(&cfg, &core, ranks, 64)?, catalog: model.expert_catalog()?, budgets,
                host: HostInput { total: 256 << 30, available: 256 << 30, reserve: 0, prefix_bytes: Some(0),
                    prefix_entries: 0, media_bytes: None, device_sampling: true },
                prefill: PrefillPlan { unit_rows: 64, waves: 1, span_rows: 64 }, bf16_target_head: serving::BlasHead::TensorLt,
                slots: 2, decode_rows: cuteafd_loader_plan::plan::decode_rows::DEFAULT_DECODE_ROWS, mark_slots: 3, context: 64, pool,
                partial_bf16_max_rows: crate::families::muse_spark::replies::DEFAULT_BF16_MAX_ROWS,
                partial_reply_formats: Default::default(), local: LocalPackage::Unknown,
                drafter: None, fixed: vec![], media: MediaOptions::from_checkpoint(checkpoint, MediaMode::Off, MediaMode::Off, ranks)?,
                decode_graphs: true, graph_buckets: false,
            }.prepare()?;
            assert_eq!(prepared.cache, cache);
            let request = production_request(64, Some(64), cuteafd_loader_placement::placement::Onboard::Auto,
                PrefillShape { rows: 64, waves: 1 }, Operation::Serving, None, Default::default());
            let contract = prepared.recipe.prepare(&request)?;
            let facts = contract.facts(&vec![0; contract.variables.len()], 1)?;
            for rank in 0..ranks {
                let read = |id: &str| facts.allocations.iter().find(|owner| owner.id == id).unwrap().bytes;
                assert_eq!(read(&format!("muse.rings.{rank}")), state.active_bytes());
                assert_eq!(
                    read(&format!("muse.marks.{rank}")),
                    cuteafd_core::remote_arena::dmabuf_overalloc_bytes(
                        (3 * state.mark_bytes()).max(256) as usize,
                        cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN,
                    )? as u64
                );
                for (layer, kind) in cfg.attention.iter().enumerate() {
                    if *kind == MuseAttention::Full {
                        assert_eq!(read(&format!("muse.kv.{rank}.{layer}")), PAGE_ROWS * cache.record_bytes);
                    }
                }
                assert_eq!(read(&format!("muse.lane_planes.{rank}")),
                    crate::families::muse_spark::lane::LanePlanes::with_sliding_format(&cfg, ranks, 64, 1, sliding)?.bytes()? as u64);
                // Unsplit pair (i8:i4 full + fp8 sliding) charges only the 1 KiB placeholder.
                assert_eq!(read(&format!("muse.attention_scratch.{rank}")), 1024);
                assert_eq!(read(&format!("muse.attention_scratch.{rank}")),
                    crate::families::muse_spark::lane::attention_scratch_for_formats(
                        &cfg, ranks, 64, full, sliding)? as u64);
            }
        }
        // Verify split-format (i8+i8 -> 32 splits) and mixed SWA-split (i8:i4+i8 -> 2 splits)
        // planner items match the exact runtime startup sizing formula byte-for-byte.
        for (full, sliding, expected_splits) in [
            (GqaRowServingLayout::I8, GqaRowServingLayout::I8, 32usize),
            (GqaRowServingLayout::I8I4, GqaRowServingLayout::I8, 2usize),
            (GqaRowServingLayout::Fp8, GqaRowServingLayout::Fp8, 1usize),
        ] {
            if !full_matrix && expected_splits != 2 { continue; }
            for ranks in [1 + usize::from(expected_splits != 1)] {
                let cache = MuseCacheLayout::with_formats(&cfg, ranks, full, sliding)?;
                let cards = vec![96 << 30; ranks];
                let mut budgets = cards.iter().enumerate().map(|(rank, &bytes)|
                    planned_budget(rank as u8, bytes, bytes, 0, 0)).collect::<Vec<_>>();
                budgets.extend((0..6).map(|rank| spark_budget(rank, 120 << 30)));
                let units = cache.geometry.ranks.iter().map(|rank| rank.persistent_unit_bytes).collect::<Vec<_>>();
                let pool = cuteafd_loader_placement::placement::prepare_pool(testing::pool_facts(&cards, 64, Some(64), PAGE_ROWS, &units))?;
                let prepared = ProductionInput {
                    full_format: full, sliding_format: sliding, cfg: &cfg, core: &core,
                    projections: projections(&cfg, &core, ranks, 64)?, catalog: model.expert_catalog()?, budgets,
                    host: HostInput { total: 256 << 30, available: 256 << 30, reserve: 0, prefix_bytes: Some(0),
                        prefix_entries: 0, media_bytes: None, device_sampling: true },
                    prefill: PrefillPlan { unit_rows: 64, waves: 1, span_rows: 64 }, bf16_target_head: serving::BlasHead::TensorLt,
                    slots: 2, decode_rows: cuteafd_loader_plan::plan::decode_rows::DEFAULT_DECODE_ROWS, mark_slots: 3, context: 64, pool,
                    partial_bf16_max_rows: crate::families::muse_spark::replies::DEFAULT_BF16_MAX_ROWS,
                    partial_reply_formats: Default::default(), local: LocalPackage::Unknown,
                    drafter: None, fixed: vec![], media: MediaOptions::from_checkpoint(checkpoint, MediaMode::Off, MediaMode::Off, ranks)?,
                    decode_graphs: true, graph_buckets: false,
                }.prepare()?;
                let request = production_request(64, Some(64), cuteafd_loader_placement::placement::Onboard::Auto,
                    PrefillShape { rows: 64, waves: 1 }, Operation::Serving, None, Default::default());
                let contract = prepared.recipe.prepare(&request)?;
                let facts = contract.facts(&vec![0; contract.variables.len()], 1)?;
                for rank in 0..ranks {
                    let planned = facts.allocations.iter()
                        .find(|owner| owner.id == format!("muse.attention_scratch.{rank}")).unwrap().bytes;
                    let startup = crate::families::muse_spark::lane::attention_scratch_for_formats(
                        &cfg, ranks, 64, prepared.cache.full_format, prepared.cache.sliding_format)? as u64;
                    let direct = crate::families::muse_spark::lane::attention_scratch_for_rank(
                        &cfg, ranks, 64, expected_splits)? as u64;
                    assert_eq!(planned, startup, "TP{ranks} {full:?}/{sliding:?}: planner == startup");
                    assert_eq!(planned, direct, "TP{ranks} {full:?}/{sliding:?}: expected {expected_splits} splits");
                }
            }
        }
        Ok(())
    }

    /// One complete TP2 checkpoint and cached catalog exercise every trellis
    /// staging class, split/unsplit mixed KV, and K1/BMS page-owner contracts.
    /// The release tier repeats the additional format matrix and TP1 layouts.
    #[test]
    fn rank_exact_trellis_kv_and_bms_owner_contracts() -> anyhow::Result<()> {
        use cuteafd_loader_plan::plan::testing;
        let dir = tempfile::tempdir()?;
        testing::write_muse_spark_complete_headers(dir.path());
        let model = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        trellis_staging_follows_each_muse_target_rank(&model)?;
        mixed_full_and_sliding_admission_uses_rank_exact_geometry(&model, false)?;
        check_bms_page_owners(&model, 2, false)
    }

    #[test]
    fn rank_exact_kv_and_bms_owner_full_matrix() -> anyhow::Result<()> {
        use cuteafd_loader_plan::plan::testing;
        let dir = tempfile::tempdir()?;
        testing::write_muse_spark_complete_headers(dir.path());
        let model = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        mixed_full_and_sliding_admission_uses_rank_exact_geometry(&model, true)?;
        check_bms_page_owners(&model, 2, true)
    }

    // The same complete admission matrix at TP1 supplements the per-rank TP2
    // merge witness and the cheap host/state geometry checks for both counts.
    #[test]
    fn bms_pages_charge_their_stride_and_named_open_page_owners_tp1() -> anyhow::Result<()> {
        use cuteafd_loader_plan::plan::testing;
        let dir = tempfile::tempdir()?;
        testing::write_muse_spark_complete_headers(dir.path());
        let model = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        check_bms_page_owners(&model, 1, true)
    }

    /// BMS full pages (RFC #402 C8): the pool slope is the BMS page stride per 64 rows per full
    /// layer, each rank charges its open pages, seal list and launch rows as named owners with
    /// exact bytes, marks grow by exactly the open-page segment, and nothing else changes; the
    /// K1 formats keep their items and bytes (the K1 slope, no BMS owner).
    fn check_bms_page_owners(model: &cuteafd_loader_plan::plan::testing::BudgetedPlanInput, ranks: usize, full_matrix: bool) -> anyhow::Result<()> {
        use crate::{families::muse_spark::cache::MuseBmsPlan, families::muse_spark::cache::MuseCacheLayout, families::muse_spark::cache::MuseStateLayout, families::muse_spark::weight_layout::projections};
        use cuteafd_core::{BmsPageLayout, GqaBmsKvLayout, GqaRowIntKvLayout, GqaRowServingLayout as Layout};
        use cuteafd_loader_plan::{plan::testing, plan::MediaMode};
        let checkpoint = model.checkpoint();
        let cfg = MuseSparkConfig::from_hf(&checkpoint.config)?;
        let core = CoreInventory::from_checkpoint(&cfg, checkpoint)?;
        let (slots, unit_rows, decode_rows) = (2u64, 128u64, 64usize);
        let facts = |full: Layout| -> anyhow::Result<(Facts, Facts)> {
            let cache = MuseCacheLayout::with_formats(&cfg, ranks, full, Layout::I8)?;
            let cards = vec![96 << 30; ranks];
            let mut budgets = cards.iter().enumerate().map(|(rank, &bytes)|
                planned_budget(rank as u8, bytes, bytes, 0, 0)).collect::<Vec<_>>();
            budgets.extend((0..6).map(|rank| spark_budget(rank, 120 << 30)));
            let units = cache.geometry.ranks.iter().map(|rank| rank.persistent_unit_bytes).collect::<Vec<_>>();
            let pool = cuteafd_loader_placement::placement::prepare_pool(testing::pool_facts(&cards, 256, Some(256), PAGE_ROWS, &units))?;
            let prepared = ProductionInput {
                full_format: full, sliding_format: Layout::I8, cfg: &cfg, core: &core,
                projections: projections(&cfg, &core, ranks, unit_rows as usize)?, catalog: model.expert_catalog()?, budgets,
                host: HostInput { total: 256 << 30, available: 256 << 30, reserve: 0, prefix_bytes: Some(0),
                    prefix_entries: 0, media_bytes: None, device_sampling: true },
                prefill: PrefillPlan { unit_rows, waves: 1, span_rows: unit_rows }, bf16_target_head: serving::BlasHead::TensorLt,
                slots, decode_rows: decode_rows as u32, mark_slots: 3, context: 256, pool,
                partial_bf16_max_rows: crate::families::muse_spark::replies::DEFAULT_BF16_MAX_ROWS,
                partial_reply_formats: Default::default(), local: LocalPackage::Unknown,
                drafter: None, fixed: vec![], media: MediaOptions::from_checkpoint(checkpoint, MediaMode::Off, MediaMode::Off, ranks)?,
                decode_graphs: true, graph_buckets: false,
            }.prepare()?;
            let request = production_request(256, Some(256), cuteafd_loader_placement::placement::Onboard::Auto,
                PrefillShape { rows: unit_rows, waves: 1 }, Operation::Serving, None, Default::default());
            let contract = prepared.recipe.prepare(&request)?;
            // The page curve is already fixed in this prepared contract; evaluate
            // both points without rebuilding its identical expert/owner catalog.
            let choices = vec![0; contract.variables.len()];
            Ok((contract.facts(&choices, 1)?, contract.facts(&choices, 3)?))
        };
        let read = |facts: &Facts, id: &str| facts.allocations.iter().find(|owner| owner.id == id).map(|owner| owner.bytes);
        let full_layers = cfg.attention.iter().enumerate().filter(|(_, kind)| **kind == MuseAttention::Full)
            .map(|(layer, _)| layer).collect::<Vec<_>>();
        assert_eq!(full_layers.len(), 16);
        {
            let heads = cfg.kv_heads / ranks;
            // K1 i4: the K1 slope (64 records), no BMS owner.
            let (k1_one, k1) = facts(Layout::I4)?;
            let k1_record = GqaRowIntKvLayout::I4.record_bytes(heads, 64, 64) as u64;
            for &layer in &full_layers { assert_eq!(read(&k1, &format!("muse.kv.0.{layer}")), Some(3 * PAGE_ROWS * k1_record)); }
            assert!(k1.allocations.iter().all(|owner| !owner.id.starts_with("muse.kv_bms")
                && !owner.group.starts_with("kv bms")));
            for (value, bms) in [(Layout::I4m, GqaBmsKvLayout::I4m), (Layout::I8I4m, GqaBmsKvLayout::I8I4m)] {
                if !full_matrix && value != Layout::I4m { continue; }
                let page = BmsPageLayout::gqa_rows(bms, heads, 64, 64, 64);
                let channels = bms.channels(heads, 64, 64);
                assert_eq!(page.stride(), 64 * page.record + 4 * page.header);
                let (one, three) = facts(value)?;
                let cache = MuseCacheLayout::with_formats(&cfg, ranks, value, Layout::I8)?;
                let state = MuseStateLayout::new(&cfg, &cache, slots)?;
                let k1_state = MuseStateLayout::new(&cfg, &MuseCacheLayout::with_formats(&cfg, ranks, Layout::I4, Layout::I8)?, slots)?;
                for rank in 0..ranks {
                    for &layer in &full_layers {
                        let id = format!("muse.kv.{rank}.{layer}");
                        assert_eq!(read(&three, &id).unwrap() - read(&one, &id).unwrap(), 2 * page.stride() as u64, "{value:?}");
                        assert_eq!(read(&one, &id), Some(page.stride() as u64));
                    }
                    let owner = |kind: &str| one.allocations.iter().find(|owner| owner.id == format!("muse.kv_bms.{rank}.{kind}"))
                        .map(|owner| (owner.group.clone(), owner.bytes)).unwrap();
                    let launch = unit_rows as usize;
                    assert_eq!(owner("staging"), ("kv bms open pages".into(), (slots as usize * 16 * 64 * channels * 2) as u64));
                    assert_eq!(owner("seal_list"), ("kv bms seal list".into(), ((2 * slots as usize + launch / 64) * 8) as u64));
                    assert_eq!(owner("launch_rows"), ("kv bms launch rows".into(), (launch * channels * 2) as u64));
                    let plan = MuseBmsPlan::new(&cfg, &cache, slots as usize, decode_rows, launch, launch)?.unwrap();
                    assert_eq!(plan.owners()?.map(|owner| owner.bytes),
                        [owner("staging").1, owner("seal_list").1, owner("launch_rows").1]);
                    for (kind, bytes) in [("prefill", plan.seal_list.prefill_bytes), ("commit", plan.seal_list.commit_bytes)] {
                        let id = format!("muse.kv_bms.{rank}.seal_upload.{kind}");
                        let mirror = one.allocations.iter().find(|owner| owner.id == id).unwrap();
                        assert_eq!((mirror.location, mirror.bytes, mirror.group.as_str()),
                            (Location::PINNED, bytes, cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER));
                    }
                    // Marks grow by exactly the open-page segment (charged with dma-buf alignment).
                    assert_eq!(read(&one, &format!("muse.marks.{rank}")), Some(mark_arena_bytes(state.mark_bytes(), 3)?));
                    assert_eq!(state.mark_bytes() - k1_state.mark_bytes(), (64 * channels * 2 * 16) as u64);
                }
                // Everything else matches the K1 i4 ledger: same ids, same bytes.
                let others = |facts: &Facts| facts.allocations.iter().filter(|owner| !owner.id.starts_with("muse.kv")
                    && !owner.id.starts_with("muse.marks") && !owner.id.starts_with("muse.step_tables"))
                    .map(|owner| (owner.id.clone(), owner.bytes)).collect::<Vec<_>>();
                assert_eq!(others(&one), others(&k1_one), "{value:?}");
                // The step tables gain only the per-row staging-slot plane in each bank.
                let tables = |full| step_tables(unit_rows as usize, slots as usize, 256, 1, full).unwrap().bytes() as u64;
                assert_eq!(read(&one, "muse.step_tables.0"), Some(tables(value)));
                assert_eq!(tables(value) - tables(Layout::I4), 2 * (unit_rows * 4).next_multiple_of(256));
            }
        }
        Ok(())
    }

    /// The host tier's mark and page bytes are the device ranks' together (the runtime's
    /// `FamilyLayout`): a BMS mark grows by exactly the segment of every rank's channels.
    #[test]
    fn host_marks_carry_every_ranks_open_page_segment() -> anyhow::Result<()> {
        use crate::{families::muse_spark::cache::MuseCacheLayout, families::muse_spark::cache::MuseStateLayout, families::muse_spark::cache::DEFAULT_KV};
        use cuteafd_core::GqaRowServingLayout as Layout;
        let cfg = MuseSparkConfig::from_hf(&cuteafd_loader_plan::plan::testing::muse_spark_config())?;
        for ranks in [1, 2] {
            for (full, segment) in [(Layout::I8, 0), (Layout::I4, 0), (Layout::I4m, 64 * 16 * 128 * 2 * 16),
                (Layout::I8I4m, 64 * 16 * 64 * 2 * 16)] {
                let cache = MuseCacheLayout::with_formats(&cfg, ranks, full, DEFAULT_KV)?;
                let geometry = host_geometry(&cfg, &cache, 2)?;
                let state = MuseStateLayout::new(&cfg, &cache, 2)?;
                assert_eq!(geometry.mark_bytes, state.mark_bytes() * ranks as u64, "{ranks} {full:?}");
                assert_eq!(geometry.mark_bytes, state.window_bytes() * ranks as u64 + segment);
                assert_eq!(geometry.page_bytes, cache.page_bytes * 16 * ranks as u64);
            }
        }
        Ok(())
    }

    #[test]
    fn impossible_explicit_bundled_tower_refuses_by_name() -> anyhow::Result<()> {
        use cuteafd_loader_plan::plan::testing;
        let dir = tempfile::tempdir()?;
        testing::write_muse_media_snapshot(dir.path(), &(0..62).collect::<Vec<_>>());
        let model = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        for (vision, audio, what) in [
            (MediaMode::Rtx(Some(8)), MediaMode::Off, "requested vision tower (Rtx(Some(8))) has no executable device"),
            (MediaMode::Off, MediaMode::Spark(Some(8)), "requested audio tower (Spark(Some(8))) has no executable device"),
        ] {
            let media = MediaOptions::from_checkpoint(model.checkpoint(), vision, audio, 1)?;
            let error = tower_options(&media, 1, 6).err().expect("explicit tower rejected");
            assert!(error.to_string().contains(what), "{error}");
        }
        Ok(())
    }

    #[test]
    fn program_inventory_retains_only_the_selected_kv_modules() {
        use cuteafd_core::GqaRowKvLayout;
        let manifest = serde_json::json!({"programs": [
            {"name":"muse_qk_norm_rope_swa"}, {"name":"muse_qk_norm_rope_swa_kv_fp8"},
            {"name":"muse2_attention_full_decode"}, {"name":"muse2_attention_full_decode_kv_fp8"},
            {"name":"muse2_swa_commit"}, {"name":"muse2_swa_commit_kv_fp8"},
            {"name":"muse2_attention_output"}, {"name":"muse_router"}, {"name":"step5_norm"},
            {"name":"muse_qk_norm_rope_swa_kv_i8", "scratch_bytes_at_capacity":{"scratch":1024}},
            {"name":"muse2_attention_full_decode_kv_i8_i4", "scratch_bytes_at_capacity":{"scratch":2048}},
            {"name":"muse2_swa_commit_kv_i8"}, {"name":"muse2_attention_full_decode_kv_i4"}]});
        for format in [GqaRowKvLayout::Bf16, GqaRowKvLayout::Fp8] {
            let set = super::super::program_set(&manifest, 2, format);
            assert_eq!(set.names.len(), 5);
            assert!(set.scratch.is_empty());
            assert!(set.names.iter().any(|name| name == "muse_router"));
            assert!(set.names.iter().any(|name| name == "muse2_attention_output"));
            for name in set.names.iter().filter(|name| !matches!(name.as_str(), "muse_router" | "muse2_attention_output")) {
                assert_eq!(name.ends_with("_kv_fp8"), format == GqaRowKvLayout::Fp8);
            }
        }
        use cuteafd_core::GqaRowServingLayout;
        let selected = super::super::program_set_with_formats(&manifest, 2,
            GqaRowServingLayout::I8I4, GqaRowServingLayout::I8);
        assert_eq!(selected.names.len(), 5);
        assert!(selected.names.iter().any(|name| name == "muse2_attention_full_decode_kv_i8_i4"));
        assert!(selected.names.iter().any(|name| name == "muse_qk_norm_rope_swa_kv_i8"));
        assert_eq!(selected.scratch.iter().map(|(_, bytes)| *bytes).sum::<u64>(), 3072);
        // BMS seals load only under their own full format.
        let mut sealed = manifest.clone();
        sealed["programs"].as_array_mut().unwrap().extend(["muse2_bms_seal_kv_i4m", "muse2_bms_seal_from_kv_i4m",
            "muse2_bms_seal_kv_i8_i4m", "muse2_bms_seal_from_kv_i8_i4m", "muse2_attention_full_decode_kv_i4m"]
            .map(|name| serde_json::json!({ "name": name })));
        for (full, expected) in [(GqaRowServingLayout::I8I4, &[][..]),
            (GqaRowServingLayout::I4m, &["muse2_bms_seal_from_kv_i4m", "muse2_bms_seal_kv_i4m"][..]),
            (GqaRowServingLayout::I8I4m, &["muse2_bms_seal_from_kv_i8_i4m", "muse2_bms_seal_kv_i8_i4m"][..])] {
            let set = super::super::program_set_with_formats(&sealed, 2, full, GqaRowServingLayout::I8);
            let mut seals = set.names.iter().filter(|name| name.contains("bms_seal")).map(String::as_str).collect::<Vec<_>>();
            seals.sort_unstable();
            assert_eq!(seals, expected, "{full:?}");
            assert_eq!(set.names.iter().any(|name| name == "muse2_attention_full_decode_kv_i4m"), full == GqaRowServingLayout::I4m);
        }

    }

    #[test]
    fn inline_scale_alias_is_aligned_exact_and_never_a_second_charge() {
        for (heads, record) in [(16usize, 2176u64), (8, 1088)] {
            let payload = (heads * 128) as u64;
            let slope = record * PAGE_ROWS;
            let alias = scale_alias("kv.scales".into(), "kv".into(), Location::coordinator(0),
                Lifetime::TARGET, payload, record, heads,
                ByteCurve::linear(slope - payload, slope, 8), ByteCurve::linear(PAGE_ROWS, PAGE_ROWS, 8), 8);
            let ComponentKind::Allocation { template, offset, shape, .. } = alias.kind else { panic!("scale alias") };
            assert_eq!(template.view.unwrap(), View { backing: "kv".into(), offset: payload });
            assert_eq!(payload % template.alignment, 0);
            for pages in [1u64, 2, 8] {
                assert_eq!(offset.as_ref().unwrap().at(pages).unwrap() + alias.bytes.at(pages).unwrap(), pages * slope);
                assert_eq!(shape[0].at(pages).unwrap(), pages * PAGE_ROWS);
                assert_eq!(shape[1].at(pages).unwrap() * shape[2].at(pages).unwrap() * 4,
                    record - payload);
            }
        }
    }

    #[test]
    fn blas_joint_towers_share_only_their_selected_process_thread() {
        use cuteafd_loader_plan::plan::encoder::EncoderKind;
        let cfg = MuseSparkConfig::from_hf(&cuteafd_loader_plan::plan::testing::muse_spark_config()).unwrap();
        let tower = |kind| EncoderPlacement { kind, weights: 0, scratch: 0, replicas: vec![],
            reason: "test".into(), shortfall: 0 };
        let prefill = PrefillShape { rows: 64, waves: 1 };
        let recipe = MuseRecipe { cfg: &cfg, context: 64, gpus: 2, maximum_pages: 1, prefill,
            attention: vec![LayerMode::HeadSplit; cfg.layers], spark_ranks: 2,
            encoders: vec![(tower(EncoderKind::Off), tower(EncoderKind::Off)),
                (tower(EncoderKind::Rtx { gpu: 0 }), tower(EncoderKind::Rtx { gpu: 0 })),
                (tower(EncoderKind::Rtx { gpu: 0 }), tower(EncoderKind::Rtx { gpu: 1 })),
                (tower(EncoderKind::Spark { rank: 1 }), tower(EncoderKind::Spark { rank: 1 }))],
            modes: (MediaMode::Auto, MediaMode::Auto), cases: vec![], peaks: vec![[0; 2]; cfg.layers + 1],
            local: LocalPackage::Unknown, drafter: None, head_backend: serving::BlasHead::Native };
        let request = production_request(64, None, Onboard::Auto, prefill, Operation::Serving, None,
            SparkReplyFormats::default());
        let contract = recipe.prepare(&request).unwrap();
        let encoder = contract.variables.iter().position(|value| matches!(value, Variable::Encoder(_))).unwrap();
        for option in 0..4 {
            let mut choices = vec![0; contract.variables.len()];
            choices[encoder] = option;
            let facts = contract.facts(&choices, 1).unwrap();
            let handles = |location| facts.allowances.iter().filter(|owner|
                owner.location == location && owner.source.starts_with("cuBLAS handles:")
                    && owner.lifetime.contains(Phase::Ready, contract.phase_order))
                .map(|owner| owner.bytes).sum::<u64>();
            assert_eq!(handles(Location::coordinator(0)), u64::from(option == 1 || option == 2) * (64 << 20));
            assert_eq!(handles(Location::coordinator(1)), u64::from(option == 2) * (64 << 20));
            assert_eq!(handles(Location { device: Device::Spark(1), domain: Domain::Managed }),
                u64::from(option == 3) * 67_508_224);
        }
    }

    #[test]
    fn drafter_charge_table_matches_both_bf16_recipes() {
        use cuteafd_loader_plan::{draft_physical::GlmDflashConfig, draft_physical::GlmDflashPhysicalLayout, draft_physical::gqa_arena_requests, draft_representation::GlmDraftCapacity};
        let target = MuseSparkConfig::from_hf(&cuteafd_loader_plan::plan::testing::muse_spark_config()).unwrap();
        let configs = [
            (include_str!("../../../../../cuteafd-family-muse-spark/src/families/muse_spark/fixtures/drafters/nvidia.json"),
                8_768_324_864u64, [4_993_452_544u64, 4_782_361_088]),
            (include_str!("../../../../../cuteafd-family-muse-spark/src/families/muse_spark/fixtures/drafters/radixark.json"),
                9_774_959_104, [5_496_769_024, 5_285_677_568]),
        ];
        for (raw, old_single, old_pair) in configs {
            let config = serde_json::from_str(raw).unwrap();
            let cfg = GlmDflashConfig::from_value(&config).unwrap();
            let draft = super::super::drafter_inventory(&target, &config, 16, 16, 202_112, 188,
                cuteafd_core::GqaPlaneKvLayout::Fp8).unwrap();
            assert_eq!(draft.weights.0, old_single);
            let arena = draft.arena(0, 0).unwrap();
            let floor_delta = if cfg.head_dim == 64 { 1_280 } else { 0 };
            assert_eq!(arena.bytes() as u64, old_single + floor_delta);
            assert_eq!((arena.bytes() as u64).div_ceil(2 << 20) * (2 << 20)
                - arena.bytes() as u64, 1_963_520);
            let capacity = GlmDraftCapacity::new(16, 16, cfg.block).unwrap();
            for (rank, old) in old_pair.into_iter().enumerate() {
                let physical = GlmDflashPhysicalLayout::new(&cfg.for_tp(2).unwrap(),
                    draft.representation, capacity, 188, 2,
                    cuteafd_core::GqaPlaneKvLayout::Fp8).unwrap();
                let payload = physical.weight_owners().filter(|owner| rank == 0 || !owner.id.starts_with("head."))
                    .map(|owner| owner.bytes).sum::<u64>();
                assert_eq!(payload, old);
                let arena = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new("draft", gqa_arena_requests(
                    &cfg, draft.representation, rank, 2).unwrap()).unwrap();
                assert_eq!(arena.bytes() as u64, old);
                let tail = (arena.bytes() as u64).div_ceil(2 << 20) * (2 << 20) - arena.bytes() as u64;
                assert_eq!(tail, if rank == 0 { 1_963_520 } else { 1_242_624 });
            }
        }
    }

    #[test]
    fn drafter_arena_contract_replaces_only_weights_and_preserves_chronology() {
        use cuteafd_loader_plan::{draft_physical::GlmDflashConfig, plan::testing};
        let cfg = MuseSparkConfig::from_hf(&cuteafd_loader_plan::plan::testing::muse_spark_config()).unwrap();
        let config = serde_json::from_str(include_str!(
            "../../../../../cuteafd-family-muse-spark/src/families/muse_spark/fixtures/drafters/nvidia.json")).unwrap();
        let draft_cfg = GlmDflashConfig::from_value(&config).unwrap();
        let base = super::super::drafter_inventory(&cfg, &config, 16, 16, cfg.vocab_size, 188,
            cuteafd_core::GqaPlaneKvLayout::Fp8).unwrap();
        let snapshot = tempfile::tempdir().unwrap();
        std::fs::write(snapshot.path().join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
        testing::write_safetensors(&snapshot.path().join("model.safetensors"), &draft_cfg.tensor_shapes()
            .iter().map(|(name, shape)| testing::t(name, "BF16", shape)).collect::<Vec<_>>());
        for ranks in [1, 2] {
            let draft = if ranks == 1 { base.clone() } else {
                base.clone().with_tp2(snapshot.path(), &[188, 188], cuteafd_core::GqaPlaneKvLayout::Fp8).unwrap()
            };
            let off = EncoderPlacement { kind: cuteafd_loader_plan::plan::encoder::EncoderKind::Off,
                weights: 0, scratch: 0, replicas: vec![], reason: String::new(), shortfall: 0 };
            let prefill = PrefillShape { rows: 64, waves: 1 };
            let recipe = MuseRecipe { cfg: &cfg, context: 64, gpus: 2, maximum_pages: 1, prefill,
                attention: vec![LayerMode::HeadSplit; cfg.layers], spark_ranks: 6,
                encoders: vec![(off.clone(), off)], modes: (MediaMode::Off, MediaMode::Off),
                cases: vec![], peaks: vec![[0; 2]; cfg.layers + 1], local: LocalPackage::Unknown,
                drafter: Some(draft.clone()), head_backend: serving::BlasHead::Native };
            let request = production_request(64, None, Onboard::Auto, prefill, Operation::Serving, None,
                SparkReplyFormats::default());
            let contract = recipe.prepare(&request).unwrap();
            assert_eq!(contract.phase_order, PhaseOrder::TARGET_THEN_DRAFT);
            let variable = contract.variables.iter().position(|value| matches!(value, Variable::DraftHome(_))).unwrap();
            for component in &contract.components {
                // The shared pool has no choice to make with a single draft home.
                if matches!(&component.kind, ComponentKind::PhysicalAllowance(a) if a.source.starts_with(SUB_MIB_POOL_GROUP)) {
                    assert_eq!(component.activation, Activation::always());
                } else {
                    assert_eq!(component.activation, Activation::choice(variable, 0));
                }
            }
            let selected = vec![0; contract.variables.len()];
            let facts = contract.facts(&selected, 1).unwrap();
            assert_eq!(facts.resident_weights.len(), ranks);
            let draft_tail = facts.allocation_granularity.iter().find(|o| o.id == "muse.drafter.tail").unwrap();
            assert_eq!(draft_tail.location, Location::coordinator(1));
            let requests = &draft_tail.backings[0].requests;
            if ranks == 1 {
                // #20091 Ready and First Request: NVIDIA BF16 drafter, unpadded target head.
                assert_eq!(requests.len(), 44);
                assert_eq!(requests.iter().sum::<u64>(), 1_002_384_064);
                assert_eq!(draft_tail.bytes().unwrap(), 6_324_224);
                let small = requests.iter().filter(|&&bytes| bytes <= SM120_SHARED_REQUEST_BYTES).sum::<u64>();
                assert_eq!(small, 2_075_328);
                let pool = facts.allowances.iter().filter(|a| a.source.starts_with(SUB_MIB_POOL_GROUP)
                    && a.location == draft_tail.location && a.lifetime.first == Phase::Ready).collect::<Vec<_>>();
                assert_eq!(pool.len(), 1);
                assert_eq!(pool[0].bytes, (2 << 20) - small);
            } else {
                assert_eq!(requests, &[103_448_576, 103_448_576, 512]);
            }
            let mut rounded_owners = 0;
            for rank in 0..ranks {
                let gpu = if ranks == 1 { 1 } else { (1 - rank) as u8 };
                let arena = draft.arena(rank, gpu).unwrap();
                let root = facts.allocations.iter().find(|owner| owner.id == arena.id()).unwrap();
                assert_eq!((root.location, root.bytes, root.lifetime), (Location::coordinator(gpu),
                    arena.bytes() as u64, Lifetime { first: Phase::DraftLoad, last: Phase::Growth }));
                let tail = facts.allocation_granularity.iter().find(|owner| owner.id == format!("{}.tail", root.id)).unwrap();
                assert_eq!(tail.lifetime, root.lifetime);
                assert_eq!(tail.backings, [GranularityBacking { backing: root.id.clone(), requests: vec![root.bytes] }]);
                if ranks == 2 {
                    let layout = &draft.tp2[rank];
                    // NVIDIA FP8 KV, 16 slots and sequences. Only the lead owns
                    // the three Muse head requests. Neither count includes weights.
                    let prefix = format!("muse.drafter.rank{rank}.");
                    let count = facts.allocations.iter().filter(|owner| owner.location == root.location
                        && owner.id.starts_with(&prefix)).count();
                    let tail_bytes = facts.allocation_granularity.iter().filter(|owner| owner.id.starts_with(&prefix))
                        .map(|owner| owner.bytes().unwrap()).sum::<u64>();
                    if rank == 0 {
                        assert_eq!((count + requests.len(), tail_bytes + draft_tail.bytes().unwrap()), (45, 17_072_128));
                    } else {
                        assert_eq!((count, tail_bytes), (32, 12_845_056));
                    }
                    let weights = layout.weight_owners().map(|owner| owner.id.as_str()).collect::<std::collections::BTreeSet<_>>();
                    for owner in layout.owners() {
                        let id = format!("muse.drafter.rank{rank}.{}", owner.id);
                        assert_eq!(facts.allocations.iter().any(|allocation| allocation.id == id), !weights.contains(owner.id.as_str()));
                        let tail = facts.allocation_granularity.iter().find(|o| o.id == format!("{id}.tail"));
                        let rounded = !weights.contains(owner.id.as_str()) && owner.location == Location::coordinator(0)
                            && owner.bytes > SM120_SHARED_REQUEST_BYTES && owner.bytes % (2 << 20) != 0;
                        rounded_owners += usize::from(rounded);
                        assert_eq!(tail.is_some(), rounded, "{id}");
                        if let Some(tail) = tail {
                            assert_eq!((tail.location, tail.lifetime), (root.location, owner.lifetime));
                            assert_eq!(tail.backings[0].requests, [owner.bytes]);
                        }
                    }
                }
            }
            assert_eq!(facts.allocation_granularity.len(), ranks + 1 + rounded_owners);
            let nonweights = facts.allocations.iter().find(|owner| owner.id == "muse.drafter").unwrap();
            assert_eq!(nonweights.bytes, draft.head_scratch + draft.runtime + if ranks == 1 {
                draft.owned - draft.weights.0 + draft.scratch
            } else { 0 });
            assert_eq!(nonweights.lifetime, Lifetime::RESIDENT);
        }
    }

    #[test]
    fn sampled_preweight_occupancy_is_one_capacity_neutral_named_owner() {
        use cuteafd_loader_plan::plan::encoder::EncoderKind;
        let cfg = MuseSparkConfig::from_hf(&cuteafd_loader_plan::plan::testing::muse_spark_config()).unwrap();
        let off = EncoderPlacement { kind: EncoderKind::Off, weights: 0, scratch: 0,
            replicas: vec![], reason: "test".into(), shortfall: 0 };
        let prefill = PrefillShape { rows: 64, waves: 1 };
        let recipe = MuseRecipe { cfg: &cfg, context: 64, gpus: 2, maximum_pages: 2, prefill,
            attention: vec![LayerMode::HeadSplit; cfg.layers], spark_ranks: 2,
            encoders: vec![(off.clone(), off)], modes: (MediaMode::Off, MediaMode::Off),
            cases: vec![], peaks: vec![[0; 2]; cfg.layers + 1],
            local: LocalPackage::Unknown, drafter: None, head_backend: serving::BlasHead::Native };
        let request = || production_request(64, None, Onboard::Layers(0), prefill,
            Operation::Serving, None, SparkReplyFormats::default());
        let pool = cuteafd_loader_placement::placement::prepare_pool(pool_facts(&cfg, &[96 << 30; 2], 64, None)).unwrap();
        for logical in [96 << 30, 80 << 30] {
            for sampled in [0, 674_496_512] {
                let budgets = vec![measured_budget(0, 96 << 30, logical, 100 << 20,
                    (96 << 30) - sampled),
                    measured_budget(1, 96 << 30, logical, 100 << 20, (96 << 30) - sampled),
                    Budget { id: "host".into(), locations: vec![Location::HOST],
                        physical_bytes: 128 << 30, logical_bytes: 128 << 30, headroom: 0,
                        baseline: Baseline::Sampled { free: 120 << 30, phase: Phase::Load,
                            source: "host sample".into() } }];
                let previous = solve(request(), cuteafd_loader_placement::placement::sampled_baseline::testing::budget_side(&budgets),
                    &recipe).unwrap();
                let plan = solve_sampled(request(), budgets, &recipe, &pool).unwrap();
                assert_eq!(plan.pool_tokens, previous.pool_tokens);
                assert_eq!(plan.decisions, previous.decisions);
                assert_eq!(plan.budgets[2], previous.budgets[2], "host baseline stays sampled");
                for rank in 0..2 {
                    assert_eq!(plan.budgets[rank].logical_bytes, logical);
                    assert!(matches!(plan.budgets[rank].baseline,
                        Baseline::Forecast { occupied: 0, .. }));
                    for phase in [Phase::Load, Phase::Ready, Phase::Growth] {
                        let items = plan.items_at(Location::coordinator(rank as u8), phase).unwrap();
                        let owners = items.iter().filter(|item|
                            cuteafd_loader_placement::placement::sampled_baseline::is_source(&item.group)).collect::<Vec<_>>();
                        assert_eq!(owners.len(), usize::from(sampled > 0));
                        assert_eq!(owners.iter().map(|owner| owner.bytes).sum::<u64>(), sampled);
                        let breakdown = cuteafd_loader_placement::placement::reserve::breakdown(format!("rtx{rank}"),
                            cuteafd_core::memory_policy::DeviceKind::Gpu, 96 << 30, 100 << 20, &items);
                        assert_eq!(breakdown.reserve.iter().filter(|owner|
                            owner.name == "sampled baseline")
                            .map(|owner| owner.bytes).sum::<u64>(), sampled);
                        let id = format!("rtx{rank}");
                        let now = plan.phases.iter().find(|row| row.budget == id && row.phase == phase).unwrap();
                        let before = previous.phases.iter().find(|row| row.budget == id && row.phase == phase).unwrap();
                        assert_eq!(now.available - now.owned - now.opaque,
                            before.available - before.owned - before.opaque);
                    }
                }
            }
        }
        let forecast = solve_sampled(request(), vec![
            planned_budget(0, 96 << 30, 96 << 30, 0, 674_496_512),
            planned_budget(1, 96 << 30, 96 << 30, 0, 674_496_512)], &recipe, &pool).unwrap();
        assert!(!forecast.facts.allowances.iter().any(|owner|
            cuteafd_loader_placement::placement::sampled_baseline::is_source(&owner.source)));
        assert!(solve_sampled(request(), vec![
            measured_budget(0, 96 << 30, 96 << 30, 0, (96 << 30) + 1)], &recipe, &pool).is_err());
    }

    #[test]
    fn pool_facts_do_not_inject_a_family_target() {
        let cfg = MuseSparkConfig::from_hf(&cuteafd_loader_plan::plan::testing::muse_spark_config()).unwrap();
        let mut facts = pool_facts(&cfg, &[32 << 30], Context::automatic(1 << 20), None);
        assert_eq!(cuteafd_loader_placement::placement::prepare_pool(facts.clone()).unwrap().target(), 2 << 20);
        facts.target = Some(3 << 20);
        assert_eq!(cuteafd_loader_placement::placement::prepare_pool(facts).unwrap().target(), 3 << 20);
    }

    #[test]
    fn capped_sample_keeps_physical_occupied_bytes() {
        let budget = measured_budget(0, 96 << 30, 80 << 30, 2 << 30, 92 << 30);
        assert_eq!(budget.available().unwrap(), 74 << 30);
        let planned = planned_budget(0, 96 << 30, 80 << 30, 2 << 30, 4 << 30);
        assert_eq!(planned.available().unwrap(), budget.available().unwrap());
        assert!(measured_budget(0, 96 << 30, 2 << 30, 0, 92 << 30).available().is_err());
    }

    #[test]
    fn host_prefix_quota_matches_runtime_chunk_geometry() {
        let cfg = MuseSparkConfig::from_hf(&cuteafd_loader_plan::plan::testing::muse_spark_config()).unwrap();
        let mut input = HostInput { total: 256 << 30, available: 256 << 30, reserve: cuteafd_loader_placement::placement::reserve::DEFAULT_HOST_FLOOR,
            prefix_bytes: None, prefix_entries: 20, media_bytes: Some(123), device_sampling: true };
        let quota = input.quotas(&cfg, 1 << 20, 16).unwrap();
        let chunk = (256u64 << 20).max(mark_bytes(&cfg, 1));
        assert_eq!(quota.prefix_bytes, (32u64 << 30) / chunk * chunk);
        assert_eq!(quota.prefix_chunk, chunk);
        assert_eq!(quota.media_bytes, 123);
        let min_bytes = host_geometry(
            &cfg,
            &crate::families::muse_spark::cache::MuseCacheLayout::with_formats(
                &cfg,
                1,
                crate::families::muse_spark::cache::DEFAULT_KV,
                crate::families::muse_spark::cache::DEFAULT_KV,
            )
            .unwrap(),
            16,
        )
        .unwrap()
        .min_bytes(chunk)
        .unwrap();
        input.prefix_bytes = Some(1234);
        let err = input.quotas(&cfg, 1 << 20, 16).unwrap_err().to_string();
        assert!(err.contains("1234 B") && err.contains(&cuteafd_core::prefix::format_host_cache_bytes(min_bytes)), "{err}");
        input.prefix_bytes = Some(min_bytes - 1);
        assert!(input.quotas(&cfg, 1 << 20, 16).is_err());
        input.prefix_bytes = Some(min_bytes);
        let at_min = input.quotas(&cfg, 1 << 20, 16).unwrap();
        assert_eq!((at_min.prefix_bytes, at_min.prefix_chunk), (min_bytes, chunk));
        input.prefix_bytes = Some(0);
        assert_eq!(input.quotas(&cfg, 1 << 20, 16).unwrap().prefix_bytes, 0);
        input.prefix_bytes = Some(1234);
        input.prefix_entries = 0;
        assert_eq!(input.quotas(&cfg, 1 << 20, 16).unwrap().prefix_bytes, 0);
        input.prefix_entries = 20;
        input.prefix_bytes = None;
        input.total = 1;
        let tiny = input.quotas(&cfg, 1 << 20, 16).unwrap();
        assert_eq!((tiny.prefix_bytes, tiny.prefix_chunk), (0, 0));
        // 1 GiB and 2 GiB hosts -> 25% caps (256/512 MiB) < 768 MiB min -> Auto disables cleanly
        // and device mark sizing from admitted `prefix_bytes > 0` retains full device-budgeted
        // marks (matching HOST_CACHE_BYTES=0), not the 2 host-staging slots.
        let mark_bytes = crate::placement::families::muse_spark::total_mark_bytes(&cfg, 1, crate::families::muse_spark::cache::MuseKvFormats::default());
        let expected_off_marks = cuteafd_core::prefix::mark_slots_with_host(16, 20, mark_bytes, 2 << 30, false);
        assert!(expected_off_marks > cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS);
        for small_total in [1u64 << 30, 2u64 << 30] {
            input.prefix_bytes = None;
            input.total = small_total;
            let small = input.quotas(&cfg, 1 << 20, 16).unwrap();
            assert_eq!((small.prefix_bytes, small.prefix_chunk), (0, 0));
            let small_marks = cuteafd_core::prefix::mark_slots_with_host(
                16, 20, mark_bytes, 2 << 30, small.prefix_bytes > 0,
            );
            assert_eq!(small_marks, expected_off_marks);
        }
        // 3 GiB host -> 25% cap is 768 MiB == min -> Auto enables host tier and uses 2 staging marks.
        input.prefix_bytes = None;
        input.total = 3 << 30;
        let at_min_auto = input.quotas(&cfg, 1 << 20, 16).unwrap();
        assert_eq!((at_min_auto.prefix_bytes, at_min_auto.prefix_chunk), (min_bytes, chunk));
        assert_eq!(
            cuteafd_core::prefix::mark_slots_with_host(16, 20, mark_bytes, 2 << 30, at_min_auto.prefix_bytes > 0),
            cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS
        );
        // Explicit undersized quota still refuses on small hosts.
        input.total = 1 << 30;
        input.prefix_bytes = Some(256 << 20);
        assert!(input.quotas(&cfg, 1 << 20, 16).is_err());
    }

    #[test]
    fn host_and_pinned_share_one_sample_and_headroom() {
        let host = HostInput { total: 128 << 30, available: 100 << 30, reserve: cuteafd_loader_placement::placement::reserve::DEFAULT_HOST_FLOOR,
            prefix_bytes: Some(0), prefix_entries: 20, media_bytes: Some(0), device_sampling: true };
        let budget = host.budget();
        assert_eq!(budget.locations, vec![Location::HOST, Location::PINNED]);
        assert_eq!(budget.available().unwrap(), (100 << 30) - (128 << 30) / 10);
    }
}
