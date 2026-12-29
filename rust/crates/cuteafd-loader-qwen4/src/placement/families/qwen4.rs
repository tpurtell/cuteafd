//! Qwen's shared planner facts. Checkpoint weights, the mapped PLE table and
//! the resident expert arenas are already on the device when the free sample
//! is taken, so the sample's whole occupancy is one named owner (context,
//! selected modules and resident weights) and every owner after it is declared
//! once here and admitted by one typed request.
//! The graph reserve is one owner keyed by the resolved capture shape (owner
//! count and Sparks attached), charged before KV sizing, so admission needs one
//! solve instead of a second pass over the pool.
use crate::families::qwen4::Qwen4Attention;
use cuteafd_loader_placement::{placement::planner::solve_prepared, placement::planner::Activation, placement::planner::Allocation, placement::planner::Allowance, placement::planner::Baseline as PlanBaseline, placement::planner::Budget, placement::planner::ByteCurve, placement::planner::BytePiece, placement::planner::Component, placement::planner::ComponentKind, placement::planner::Contract, placement::planner::Lifetime as PlanLifetime, placement::planner::Location, placement::planner::Operation, placement::planner::Phase, placement::planner::PhaseOrder, placement::planner::Pin, placement::planner::PrefillShape as PlanPrefill, placement::planner::Recipe, placement::planner::Refusal, placement::planner::Request, placement::planner::ResidentWeight, placement::planner::ResolvedPlan, placement::planner::Variable, placement::planner::exact_owner_tail, placement::planner::request_list_tail, placement::planner::serving::SelectorOwners, placement::planner::serving::ServingOwners, placement::planner::weight_arena_components, placement::planner::SM120_ALLOCATION_GRANULARITY_BYTES};
use cuteafd_loader_placement::placement::*;
use crate::{serving_capacity::qwen_graphs::qwen_admission, serving_capacity::qwen_graphs::qwen_admission_bms_candidate, serving_capacity::qwen_graphs::qwen_admission_step_requests, serving_capacity::qwen_graphs::qwen_resolve_reserve, serving_capacity::qwen_graphs::QwenAdmission, serving_capacity::qwen_graphs::QwenAdmissionInputs, serving_capacity::qwen_graphs::QwenGraphShapeKey, serving_capacity::qwen_graphs::QWEN_UNIT_ROWS};
use cuteafd_loader_placement::serving_capacity::Exl3Epilogue;
use cuteafd_core::memory_layout::{Basis, Category};
use cuteafd_core::spark_reply::{SparkReplyFormat, SparkReplyFormats};
use std::collections::BTreeMap;

pub mod encoder;
pub mod experts;
pub mod host;
pub mod moe_experts;
pub mod moe_plan;
pub use experts::{ExpertCandidate, QwenExperts};
pub use encoder::QwenEncoders;
pub use host::QwenHost;

pub const DEFAULT_MARK_SLOTS: u64 = 18;
pub const SPARK_WORKSPACE_BYTES: u64 = 56 * (1 << 30) / 100;

/// A dual Qwen executor requires nonempty whole-width ownership on both ends.
/// Do not silently turn the shared solver's legal all-on-one-rank cut into a
/// private cut heuristic or a partly idle dual executor.
pub fn check_dual_layer_owners(owners: &[usize]) -> anyhow::Result<()> {
    anyhow::ensure!(owners.first() == Some(&0) && owners.last() == Some(&1)
        && owners.iter().all(|&owner| owner <= 1)
        && owners.windows(2).filter(|pair| pair[0] != pair[1]).count() == 1,
        "Qwen dual attention needs nonempty owners and one contiguous owner-zero to owner-one cutover");
    Ok(())
}

pub struct QwenInputs<'a> {
    /// `--decode-graphs` (default on): off charges no graph reserve.
    pub decode_graphs: bool,
    pub target_pool: Option<u64>,
    pub experts: Option<QwenExperts>,
    pub onboard: Onboard,
    pub resident_weight_limit: Option<ResidentWeights>,
    /// Checkpoint owners already charged to the physical baseline.
    pub loaded_weights: ResidentWeights,
    /// Future checkpoint backings for callers that sample before uploading.
    pub arenas: Vec<cuteafd_loader_placement::serving_capacity::WeightArenaLayout>,
    /// Resident routed-expert backings, distinct from target/draft arenas.
    pub expert_arenas: Vec<cuteafd_loader_placement::serving_capacity::WeightArenaLayout>,
    /// Whether the measured baseline predates embeddings and Spark intake.
    pub preallocation: bool,
    /// Exact future expert, workspace and load-staging owners.
    pub future: Vec<Demand>,
    pub spark_reply_format: cuteafd_core::SparkReplyFormat,
    /// Shared model extent and optional operator context pin.
    pub context: cuteafd_loader_placement::placement::planner::Context,
    pub admission: QwenAdmissionInputs<'a>,
    pub capacity_bytes: u64,
    pub baseline: Baseline,
    pub pending_code_bytes: u64,
    pub blas_head: cuteafd_loader_placement::placement::planner::serving::BlasHead,
    pub max_context: u64,
    pub requested_pool: Option<u64>,
    pub spark_ranks: usize,
    /// The serving decode shape space (sequences, speculation) whose prewarm
    /// set and graphs are admitted; None is a diagnostic plan with no graphs.
    /// Coordinator host owners and the host sample they are admitted against.
    pub host: QwenHost,
    /// Bundled vision tower candidates, chosen by the solve.
    pub encoders: QwenEncoders,
}

const WHOLE_OWNER_0: LayerMode = LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner };

fn prefill_of(admission: &QwenAdmissionInputs<'_>) -> PlanPrefill {
    match admission.prefill_shape {
        Some(shape) => PlanPrefill { rows: shape.unit_rows.max(1), waves: shape.waves.max(1) },
        None => PlanPrefill { rows: admission.prefill_rows.max(64), waves: 1 },
    }
}

fn check_prefill_waves(prefill: PlanPrefill, spark_ranks: usize, has_experts: bool, onboard: Onboard, layers: usize) -> Result<(), Refusal> {
    if prefill.waves <= 1 { return Ok(()); }
    let max_unit_rows = crate::families::qwen4::prefill_limits(true).max_unit_rows;
    if spark_ranks == 0 && has_experts {
        return Err(Refusal::InvalidFact(format!(
            "unsupported prefill shape: {} waves x {} rows; executor supports at most 1 waves x {max_unit_rows} rows without Spark experts (spark_expert_world == 0); add Spark expert ranks or set PREFILL_WAVES=1",
            prefill.waves, prefill.rows
        )));
    }
    if spark_ranks > 0 && layers > 0 && onboard == Onboard::Layers(layers) {
        return Err(Refusal::InvalidFact(format!(
            "unsupported prefill shape: {} waves x {} rows; all {layers} routed layers are onboarded onto coordinator GPUs (spark_expert_world == 0), so the executor supports at most 1 waves x {max_unit_rows} rows; lower RTX_EXPERT_LAYERS below {layers} or set PREFILL_WAVES=1",
            prefill.waves, prefill.rows
        )));
    }
    Ok(())
}

fn reply_formats(format: SparkReplyFormat, spark_ranks: usize) -> SparkReplyFormats {
    if spark_ranks == 0 { SparkReplyFormats::default() }
    else { SparkReplyFormats { prefill: Some(format), decode: Some(format) } }
}

/// The legacy budget is one physical capacity with a sampled or planned
/// baseline; the contract names the same witness, so both routes admit the same
/// bytes without subtracting the owners twice.
fn plan_baseline(baseline: &Baseline, physical_bytes: u64, source: &str) -> Result<PlanBaseline, Refusal> {
    Ok(match baseline {
        Baseline::Planned { context_bytes, loaded_bytes } => PlanBaseline::Forecast {
            occupied: context_bytes.checked_add(*loaded_bytes)
                .ok_or(Refusal::Overflow("Qwen planned baseline"))?,
            source: format!("{source}: plan-time owners already on the device; the recipe charges every later owner"),
            assumed: false },
        // The sample is the witness for every byte already on the device. Those
        // bytes are charged once as a named owner (see `measured_occupancy`)
        // instead of a baseline deduction, so the budget keeps its whole
        // physical extent and a Ready capture sees the same bytes the sample saw.
        Baseline::Measured { free_bytes } => {
            if *free_bytes > physical_bytes {
                return Err(Refusal::InvalidFact(
                    format!("{source}: free sample exceeds physical capacity")));
            }
            PlanBaseline::Forecast {
                occupied: 0,
                source: format!("{source}: {free_bytes} B free of {physical_bytes} B measured after \
                    the resident weights were uploaded; that occupancy is one named owner and the \
                    recipe charges every later owner"),
                assumed: false }
        }
    })
}

/// Device bytes the family already held when a measured free sample was taken:
/// the CUDA context, selected modules, resident dense weights and the PLE
/// table. They are charged once as one named owner at their sampled bytes.
/// `mapped` is mapping the recipe charges in its own named driver page-table
/// rows even though the sample already counted those pages.
fn measured_occupancy(baseline: &Baseline, physical_bytes: u64, mapped: u64) -> Result<u64, Refusal> {
    let Baseline::Measured { free_bytes } = baseline else { return Ok(0) };
    if *free_bytes > physical_bytes {
        return Err(Refusal::InvalidFact("Qwen measured free sample exceeds physical capacity".into()));
    }
    physical_bytes.checked_sub(*free_bytes).and_then(|occupied| occupied.checked_sub(mapped))
        .ok_or_else(|| Refusal::InvalidFact(format!(
            "Qwen measured occupancy is below the {mapped} B of embedding mapping the recipe charges")))
}

/// The single-GPU post-load witness already includes the embedding's
/// physical table blocks. Later mappings can share their unused space.
fn embedding_tables(bytes: u64) -> Result<u64, Refusal> {
    use cuteafd_loader_placement::{placement::planner::driver_page_table_bytes, placement::planner::portable_table_bytes};
    portable_table_bytes(driver_page_table_bytes(bytes))
}

/// The one measured-occupancy owner of a device, at the bytes the sample saw.
fn measured_occupancy_owner(source: &str, baseline: &Baseline, physical_bytes: u64, mapped: u64,
    location: Location, maximum: u64) -> Result<Option<Component>, Refusal> {
    let occupied = measured_occupancy(baseline, physical_bytes, mapped)?;
    if occupied == 0 { return Ok(None); }
    let free = physical_bytes.saturating_sub(occupied).saturating_sub(mapped);
    Ok(Some(allowance(&cuteafd_loader_placement::placement::sampled_baseline::source(&format!("{source}: {occupied} B occupied at the {free} B free sample of \
        {physical_bytes} B ({mapped} B embedding mapping charged separately by driver page tables); \
        CUDA context, selected modules, resident dense weights and the PLE table")),
        location, occupied, PlanLifetime::RESIDENT, maximum)))
}

/// One fixed byte owner. Zero-byte owners are dropped mechanically by the
/// contract, so callers may declare every optional demand.
fn owner(id: impl Into<String>, location: Location, bytes: u64, category: Category, group: &str,
    lifetime: PlanLifetime, maximum: u64) -> Component {
    Component::allocation(Allocation::buffer(id, location, bytes, lifetime, category, group),
        ByteCurve::fixed(bytes, maximum), false, maximum)
}

/// Exact Spark `#1519` KV-tiering component bank groups (`(banks_in_group, KvBankPage)`) for
/// Qwen4 / Qwen4 MoE across 1-GPU Whole, 2-GPU Layers (`Uniform`), and 2-GPU Heads (`Uniform`),
/// for both non-BMS and BMS (`i4m`, `i8:i4m`, `i4mr`) KV formats, matching
/// `PrefixFamilyPageMapper::from_family_with_devices` 1-to-1.
///
/// Each native 256-row allocation unit holds 4 KV pages (`4 * kv_page_bytes`) + 1 pooled
/// block-key page (`64 * 128 * 2 = 16,384 B`) per full-attention layer (in global layer order,
/// followed by peer rank-1 layers under head-split).
pub fn qwen4_spark_kv_components(
    cfg: &crate::families::qwen4::Qwen4Config,
    owners: &[usize],
    heads: bool,
    kv_format: cuteafd_core::GqaRowServingLayout,
) -> anyhow::Result<Vec<(u32, cuteafd_core::remote_arena::KvBankPage)>> {
    const UNIT_ROWS: u64 = QWEN_UNIT_ROWS as u64;
    const POOL_PAGE_BYTES: u64 = 64 * 128 * 2;
    let rank_cfg = if heads { cfg.tp2_half()? } else { cfg.clone() };
    let kv_unit_bytes = 4u64
        .checked_mul(rank_cfg.kv_page_bytes(kv_format) as u64)
        .ok_or_else(|| anyhow::anyhow!("Qwen4 Spark KV unit bytes overflow"))?;
    anyhow::ensure!(
        kv_unit_bytes > 0 && kv_unit_bytes % UNIT_ROWS == 0,
        "invalid Qwen4 KV unit bytes ({kv_unit_bytes}) for {UNIT_ROWS} rows"
    );
    let kv_page = cuteafd_core::remote_arena::KvBankPage {
        page_bytes: kv_unit_bytes,
        records_per_page: UNIT_ROWS,
        record_bytes: kv_unit_bytes / UNIT_ROWS,
        format_version: 1,
        bms: None,
    };
    let pool_page = cuteafd_core::remote_arena::KvBankPage {
        page_bytes: POOL_PAGE_BYTES,
        records_per_page: UNIT_ROWS,
        record_bytes: POOL_PAGE_BYTES / UNIT_ROWS,
        format_version: 1,
        bms: None,
    };
    let mut groups: Vec<(usize, cuteafd_core::remote_arena::KvBankPage, u32)> = Vec::new();
    let mut push_group = |gpu: usize,
                          page: cuteafd_core::remote_arena::KvBankPage,
                          banks: u32|
     -> anyhow::Result<()> {
        if banks == 0 {
            return Ok(());
        }
        if let Some((_, _, existing)) = groups
            .iter_mut()
            .find(|(g, p, _)| *g == gpu && p.page_bytes == page.page_bytes)
        {
            *existing = existing
                .checked_add(banks)
                .ok_or_else(|| anyhow::anyhow!("Qwen4 Spark KV bank count overflow"))?;
        } else {
            groups.push((gpu, page, banks));
        }
        Ok(())
    };
    let layer_count = if heads { cfg.layers } else { owners.len() };
    anyhow::ensure!(
        layer_count <= cfg.attention.len(),
        "Qwen4 Spark KV layer count {layer_count} exceeds config layers {}",
        cfg.attention.len()
    );
    if heads {
        let full_count = u32::try_from(
            cfg.attention[..layer_count]
                .iter()
                .filter(|&&a| a == crate::families::qwen4::Qwen4Attention::Full)
                .count(),
        )?;
        for gpu in 0..2 {
            push_group(gpu, kv_page, full_count)?;
            push_group(gpu, pool_page, full_count)?;
        }
    } else {
        for (layer, &gpu) in owners.iter().enumerate() {
            if cfg.attention[layer] == crate::families::qwen4::Qwen4Attention::Full {
                push_group(gpu, kv_page, 1)?;
                push_group(gpu, pool_page, 1)?;
            }
        }
    }
    anyhow::ensure!(!groups.is_empty(), "Qwen4 Spark KV layout has no full-attention layers");
    Ok(groups
        .into_iter()
        .map(|(_, page, banks)| (banks, page))
        .collect())
}

/// A pooled record set whose charge is its physical cudaMalloc. The engine
/// holds one arena per pooled record set (records, token keys and pool keys at
/// aligned offsets of one block, `Qwen4Engine::new_placed`), so the set rounds
/// once at the SM120 granule rather than once per part. Page counts stay
/// unaligned; the solver keeps the last affordable page.
fn pooled_backing(id: impl Into<String>, location: Location, per_unit: u64, category: Category,
    group: &str, maximum: u64) -> Result<Component, Refusal> {
    pooled_backing_with_dmabuf(id, location, per_unit, 0, category, group, maximum)
}

fn pooled_backing_with_dmabuf(id: impl Into<String>, location: Location, per_unit: u64, dmabuf_pad: u64,
    category: Category, group: &str, maximum: u64) -> Result<Component, Refusal> {
    let first = per_unit.checked_add(dmabuf_pad).ok_or(Refusal::Overflow("Qwen dmabuf KV backing"))?;
    let curve = ByteCurve(vec![BytePiece { first: 1, last: maximum, bytes_at_first: first,
        bytes_per_page: per_unit, granularity: SM120_ALLOCATION_GRANULARITY_BYTES, backings: 1 }]);
    let mut component = Component::allocation(Allocation::buffer(id, location, first,
        PlanLifetime::TARGET, category, group), curve.clone(), false, maximum);
    component.byte_extent(curve)?;
    Ok(component)
}

/// Already-loaded weights: declared once per owner, limit-checked, never
/// capacity-charged because they are part of the admission baseline.
fn weights(id: impl Into<String>, location: Location, weights: ResidentWeights,
    maximum: u64) -> Component {
    Component::resident_weight(ResidentWeight { id: id.into(), location, weights },
        ByteCurve::fixed(weights.0, maximum))
}

/// A calibrated runtime allowance, not an allocation the family resizes.
fn allowance(source: &str, location: Location, bytes: u64, lifetime: PlanLifetime,
    maximum: u64) -> Component {
    Component { activation: Activation::always(), bytes: ByteCurve::fixed(bytes, maximum),
        kind: ComponentKind::Allowance(Allowance { location, bytes, lifetime,
            source: source.to_string(), assumed: false }) }
}

/// Which census prices a GPU's decode graphs.
enum GraphReserve { Shape(QwenGraphShapeKey), Heads }

/// The graph reserve as one named owner, charged before KV sizing: the exact-row
/// W1 soft cap plus `2x` largest-capture hard margin, which `GPU_GRAPH_RESERVE`
/// overrides per device.
fn graph_reserve_owner(decode_graphs: bool, graphs: GraphReserve, rank: usize, location: Location,
    maximum: u64) -> Result<Component, Refusal> {
    let reserve = if !decode_graphs { cuteafd_loader_placement::placement::graph_reserve::disabled(rank) } else {
        match graphs {
            GraphReserve::Shape(shape) => qwen_resolve_reserve(shape, rank),
            GraphReserve::Heads => crate::serving_capacity::qwen_graphs::qwen_heads_resolve_reserve(rank),
        }.map_err(Refusal::InvalidFact)?
    };
    Ok(allowance(&cuteafd_loader_placement::placement::graph_reserve::source(&format!("qwen4.graphs.{rank}")),
        location, reserve.bytes, PlanLifetime { first: Phase::Warmup, last: Phase::Growth }, maximum))
}

/// The single-owner route prepared once: admission bytes, the outer context and
/// the finite pool extent.
pub struct QwenSingle<'a> {
    inputs: &'a QwenInputs<'a>,
    admission: QwenAdmission,
    pool: PoolPolicy,
    context: u64,
    maximum_pages: u64,
    allow_rotated_i4mr: bool,
    dmabuf_kv: bool,
}

impl<'a> QwenSingle<'a> {
    pub fn new(inputs: &'a QwenInputs<'a>) -> Result<Self, Refusal> {
        Self::new_inner(inputs, false)
    }

    /// Crate-private BMS candidate constructor admitting rotated `i4mr` while keeping public `new()`
    /// fail-closed (`NeedsBmsRollout`) and keeping `i8:i4mr`, native MTP, and `decode_rows > 64`
    /// refused everywhere.
    #[cfg(test)]
    pub fn new_bms_candidate(inputs: &'a QwenInputs<'a>) -> Result<Self, Refusal> {
        Self::new_inner(inputs, true)
    }

    fn new_inner(inputs: &'a QwenInputs<'a>, allow_rotated_i4mr: bool) -> Result<Self, Refusal> {
        check_prefill_waves(prefill_of(&inputs.admission), inputs.spark_ranks, inputs.experts.is_some(), inputs.onboard, inputs.admission.layers)?;
        let rotated_i4mr = allow_rotated_i4mr
            && inputs.admission.kv_format == cuteafd_core::GqaRowServingLayout::I4mr;
        if !rotated_i4mr {
            cuteafd_core::require_p3d_row_serving("qwen4", inputs.admission.kv_format, None)
                .map_err(|e| Refusal::InvalidFact(e.to_string()))?;
        }
        if inputs.admission.kv_format.bms_layout().is_some() {
            if inputs.admission.mtp {
                return Err(Refusal::InvalidFact(
                    "Qwen4 BMS KV cache refuses native MTP (RFC #402 C2); set SPECULATOR=off".into(),
                ));
            }
            if inputs.admission.decode_rows > cuteafd_core::KV_BMS_SEAL_ROWS {
                return Err(Refusal::InvalidFact(
                    cuteafd_core::BmsError::DecodeRows(inputs.admission.decode_rows).to_string(),
                ));
            }
        }
        let admission = if allow_rotated_i4mr {
            qwen_admission_bms_candidate(&inputs.admission)
        } else {
            qwen_admission(&inputs.admission)
        }
            .map_err(|error| Refusal::InvalidFact(format!("Qwen admission: {error}")))?;
        let page = QWEN_UNIT_ROWS as u64;
        if let Some(tokens) = inputs.requested_pool.filter(|&tokens| tokens > 0 && tokens < inputs.context.required()) {
            return Err(Refusal::PoolBelowContext { tokens, context: inputs.context.required() });
        }
        let requested = inputs.requested_pool;
        let cards = [inputs.capacity_bytes];
        let mut facts = PoolFacts::new(inputs.context, requested, page);
        // The pool unit's real admitted cost: records plus the page map and
        // metadata, exactly the per-token charge the contract prices. A model
        // with no full-attention records still pays its page tables, so this
        // slope is never zero and always yields a finite pool domain.
        let unit_bytes = admission.per_token.checked_mul(page)
            .ok_or(Refusal::Overflow("Qwen pool unit"))?;
        facts.memory = cards.iter().map(|&available_bytes| PoolMemory { available_bytes,
            bytes_per_unit: unit_bytes }).collect();
        facts.target = inputs.target_pool;
        let pool = prepare_pool(facts).map_err(|error| Refusal::InvalidFact(error.to_string()))?;
        let context = pool.compiled_context();
        let maximum_pages = pool.maximum_tokens().max(pool.floor()).div_ceil(page);
        if pool.floor() == 0 || maximum_pages == 0 || maximum_pages == u64::MAX {
            return Err(Refusal::InvalidFact("invalid Qwen single-owner pool extent".into()));
        }
        Ok(Self { inputs, admission, pool, context, maximum_pages, allow_rotated_i4mr, dmabuf_kv: false })
    }

    pub fn request(&self) -> Result<Request, Refusal> {
        let inputs = self.inputs;
        Ok(Request { context: inputs.context, pool: self.pool.requested().map_or(Pin::Auto, Pin::Exact),
            onboard: QwenExperts::pin(inputs.onboard), prefill: Pin::Exact(prefill_of(&inputs.admission)),
            operation: Operation::Serving, resident_weight_limit: inputs.resident_weight_limit,
            spark_reply_formats: reply_formats(inputs.spark_reply_format, inputs.spark_ranks) })
    }

    pub fn budget(&self) -> Result<Budget, Refusal> {
        let baseline = plan_baseline(&self.inputs.baseline, self.inputs.capacity_bytes,
            "qwen4 single-owner")?;
        measured_occupancy(&self.inputs.baseline, self.inputs.capacity_bytes,
            if self.inputs.preallocation { 0 } else {
                embedding_tables(self.inputs.host.host_embedding)? })?;
        Ok(Budget { id: "rtx0".into(), locations: vec![Location::coordinator(0)],
            physical_bytes: self.inputs.capacity_bytes, logical_bytes: self.inputs.capacity_bytes,
            baseline,
            headroom: self.admission.headroom })
    }

    pub fn admit(&self) -> Result<ResolvedPlan, Refusal> {
        let mut budgets = vec![self.budget()?, self.inputs.host.budget(self.inputs.admission.cfg.family_id())?];
        budgets.extend(self.inputs.encoders.spark_budgets.iter().cloned());
        solve_prepared(self.request()?, budgets, self, &self.pool)
    }

    /// Mechanical executor output: the admitted owners, not a second solve.
    pub fn execution(&self, solved: &ResolvedPlan) -> Result<Placement, Refusal> {
        use cuteafd_loader_placement::{placement::AttentionClass, placement::ExpertHome, placement::ExpertRange, placement::HopSpec, placement::HopStorage, placement::LayerAssignment, placement::Placement, placement::PoolLimits, placement::TerminalHome, placement::plan_hops, placement::residual_homes};
        let inputs = self.inputs;
        let a = &inputs.admission;
        let modes = &solved.decisions.attention;
        if modes.len() != a.layers || modes.iter().any(|mode| *mode != WHOLE_OWNER_0) {
            return Err(Refusal::InvalidFact(
                "resolved Qwen modes differ from the prepared single owner".into()));
        }
        if solved.decisions.prefill != prefill_of(a) || solved.decisions.lanes != 1 {
            return Err(Refusal::InvalidFact(
                "resolved Qwen prefill differs from the prepared shape".into()));
        }
        let hop_spec = HopSpec { storage: HopStorage::ReceiveSlots,
            row_bytes: a.cfg.hc_count as u64 * a.cfg.hidden as u64 * 2,
            rows: a.prefill_rows.max(64), lanes: 1, entry_gpu: 0, head_gpu: 0,
            terminal: TerminalHome::AttentionOwner };
        let residual = residual_homes(modes, &hop_spec)
            .map_err(|error| Refusal::InvalidFact(error.to_string()))?;
        let hops = plan_hops(modes, &hop_spec)
            .map_err(|error| Refusal::InvalidFact(error.to_string()))?;
        let mut by_kind = BTreeMap::new();
        for &kind in &a.cfg.attention[..a.layers] {
            by_kind.insert(if kind == Qwen4Attention::Full { AttentionClass::Gqa }
                else { AttentionClass::Gdn }, AttentionPlacement::Heads);
        }
        let local = &solved.decisions.onboard_layers[0];
        if let Some(experts) = &inputs.experts { experts.selected(local)?; }
        Ok(Placement { pool_tokens: solved.pool_tokens, pool_limits: PoolLimits(vec![]),
            attention_placement: AttentionPlacement::Heads,
            attention_by_kind: by_kind.into_iter().collect(),
            peer_row_bytes: 0, onboard_layers: local.len(), max_pool_tokens_no_onboard: None,
            layers: modes.iter().enumerate().map(|(layer, &mode)| LayerAssignment { mode,
                experts: if local.contains(&layer) || inputs.spark_ranks == 0 {
                    ExpertHome::RtxWhole { gpu: 0 }
                } else { ExpertHome::Spark } })
                .collect(),
            movables: Vec::new(),
            expert_ranges: vec![ExpertRange { first: 0, layers: 0, peak_bytes: 0 }],
            residual, hops, tp2: None, draft_experts: None,
            items: vec![solved.items(Location::coordinator(0))?] })
    }
}


/// Exact per-buffer device requests behind `qwen_admission`'s aggregated `"state"`
/// item on a single owner (`Qwen4Engine::new_placed_with_decode_rows` + `GdnBank`).
fn qwen_single_state_requests(a: &QwenAdmissionInputs<'_>) -> Result<Vec<u64>, Refusal> {
    let cfg = a.cfg;
    let full = cfg.attention[..a.layers].iter().filter(|&&k| k == Qwen4Attention::Full).count() as u64;
    let gdn = a.layers as u64 - full;
    let g = cfg.gdn_geometry();
    let cap = a.decode_capacity() as u64;
    let conv_slot = ((g.conv_kernel - 1) * g.conv_width() * 2) as u64;
    let recurrent_slot = (g.value_width() * g.key_dim * 4) as u64;
    let hc_width = (cfg.hc_count * cfg.hidden) as u64;
    let has_ple = cfg.ple_layers.first().is_some_and(|&first| first < a.layers);
    let ple_slot = if has_ple { 9 * hc_width * 2 } else { 0 };
    let mtp_pending_slot = if a.mtp { 64 * hc_width * 2 } else { 0 };
    let replay_row = (g.key_heads * g.key_dim * 4 + g.value_width() * 4
        + g.value_heads * 8 + g.conv_width() * 2) as u64;
    let gdn_replay = (replay_row * cap).div_ceil(1024) * 1024 * gdn;
    let ple_replay = if has_ple { cap * hc_width * 2 } else { 0 };
    let [tails, tail_replay] = crate::serving_capacity::qwen_index_tail_requests(full, a.slots, cap)
        .ok_or(Refusal::Overflow("index tails"))?;
    let mtp_tails = if a.mtp { crate::serving_capacity::QWEN_MTP_INDEX_TAIL_BYTES } else { 0 };
    let mut requests = vec![
        gdn.checked_mul(conv_slot).and_then(|n| n.checked_mul(a.slots)).ok_or(Refusal::Overflow("GDN conv"))?,
        gdn.checked_mul(recurrent_slot).and_then(|n| n.checked_mul(a.slots)).ok_or(Refusal::Overflow("GDN state"))?,
        ple_slot.checked_mul(a.slots).ok_or(Refusal::Overflow("PLE state"))?,
        mtp_pending_slot.checked_mul(a.slots).ok_or(Refusal::Overflow("MTP pending"))?,
        tails,
        mtp_tails.checked_mul(a.slots).ok_or(Refusal::Overflow("MTP index tails"))?,
        gdn_replay,
        ple_replay,
        tail_replay,
        3 * cap * 4,
        if a.mtp { 64 * cap * 4 } else { 0 },
    ];
    requests.retain(|&bytes| bytes > 0);
    Ok(requests)
}

impl Recipe for QwenSingle<'_> {
    fn prepare(&self, request: &Request) -> Result<Contract, Refusal> {
        let inputs = self.inputs;
        let a = &inputs.admission;
        let cfg = a.cfg;
        let page = QWEN_UNIT_ROWS as u64;
        let gpu = Location::coordinator(0);
        if request.context.maximum != self.context || self.maximum_pages == 0
            || self.maximum_pages == u64::MAX || a.layers == 0 || a.layers > cfg.layers
        {
            return Err(Refusal::InvalidFact("invalid Qwen single-owner extent".into()));
        }
        let compute = |layers, mtp| {
            let res = if self.allow_rotated_i4mr {
                crate::serving_capacity::qwen_cache_geometry_rows_bms_candidate(
                    cfg, layers, mtp, a.kv_format, a.decode_capacity(),
                )
            } else {
                crate::serving_capacity::qwen_cache_geometry_rows(
                    cfg, layers, mtp, a.kv_format, a.decode_capacity(),
                )
            };
            res.map_err(|error| Refusal::InvalidFact(format!("Qwen cache geometry: {error}")))
        };
        let mut components = Vec::new();
        let mut previous = 0u64;
        let dmabuf_pad = if self.dmabuf_kv {
            cuteafd_core::remote_arena::DMABUF_AFFINE_OVERALLOC_BYTES as u64
        } else {
            0
        };
        for layer in 0..a.layers {
            let current = compute(layer + 1, false)?.ranks[0].persistent_unit_bytes;
            let unit = current.checked_sub(previous)
                .ok_or_else(|| Refusal::InvalidFact("Qwen per-layer records shrink".into()))?;
            previous = current;
            let pad = if unit > 0 { dmabuf_pad } else { 0 };
            components.push(pooled_backing_with_dmabuf(format!("qwen.records.{layer}"), gpu, unit, pad, Category::Kv,
                "records", self.maximum_pages)?);
        }
        // The MTP layer is its own record arena on owner zero; the rest of the
        // per-token pool total is page tables and their per-token rounding.
        let unit_bytes = self.admission.per_token.checked_mul(page)
            .ok_or(Refusal::Overflow("Qwen pool unit"))?;
        let overhead = unit_bytes.checked_sub(previous)
            .ok_or_else(|| Refusal::InvalidFact("Qwen per-token pool total is below its records".into()))?;
        let mtp_records = if a.mtp {
            compute(a.layers, true)?.ranks[0].persistent_unit_bytes
                .checked_sub(previous)
                .ok_or_else(|| Refusal::InvalidFact("Qwen MTP records shrink".into()))?
        } else {
            0
        };
        if mtp_records > 0 {
            components.push(pooled_backing("qwen.records.mtp", gpu, mtp_records, Category::Kv,
                "records", self.maximum_pages)?);
        }
        let tables = overhead.checked_sub(mtp_records)
            .ok_or_else(|| Refusal::InvalidFact("Qwen pool total is below its record arenas".into()))?;
        if tables > 0 {
            components.push(pooled_backing("qwen.records.metadata", gpu, tables, Category::Kv, "records",
                self.maximum_pages)?);
        }
        let steps = qwen_admission_step_requests(a);
        for (index, &(category, group, bytes)) in self.admission.items.iter().enumerate() {
            let id = format!("qwen.admission.{index}");
            components.push(owner(id.clone(), gpu, bytes, category, group,
                PlanLifetime::RESIDENT, self.maximum_pages));
            // A step workspace or state bank is one cudaMalloc per buffer: its tail
            // rounds each above 1 MiB and hands sub-MiB pieces to the shared pool.
            if let Some((_, step)) = steps.iter().find(|(name, _)| *name == group) {
                components.extend(request_list_tail(&id, gpu, PlanLifetime::RESIDENT, step.requests(),
                    self.maximum_pages)?);
            } else if group == "state" {
                components.extend(request_list_tail(&id, gpu, PlanLifetime::RESIDENT,
                    qwen_single_state_requests(a)?, self.maximum_pages)?);
            } else if group == "marks" {
                components.extend(exact_owner_tail(format!("{id}.tail"), id, gpu,
                    PlanLifetime::RESIDENT, vec![bytes], self.maximum_pages)?);
            }
        }
        if inputs.pending_code_bytes > 0 {
            components.push(Component::fixed_occupancy(Allocation::buffer("qwen.loaded.code", gpu,
                inputs.pending_code_bytes, PlanLifetime::RESIDENT, Category::Runtime, "loaded code"), self.maximum_pages));
        }
        let single_owners = vec![0usize; a.layers];
        let unit_rows = crate::families::qwen4::bms_launch_rows(a.prefill_rows as usize, a.prefill_shape);
        if let Some(bms) = crate::families::qwen4::Qwen4BmsRank::for_owners(
            cfg, &single_owners, 0, a.slots as usize, unit_rows, a.prefill_rows as usize, a.decode_rows, a.kv_format,
        ).map_err(|e| Refusal::InvalidFact(e.to_string()))? {
            let staging = bms.staging_bytes().map_err(|e| Refusal::InvalidFact(e.to_string()))?;
            let launch_rows = bms.launch_rows_bytes().map_err(|e| Refusal::InvalidFact(e.to_string()))?;
            let seal_list = bms.seal_list_bytes().map_err(|e| Refusal::InvalidFact(e.to_string()))?;
            let staging_slots = bms.staging_slots_bytes();
            for (suffix, group, cat, bytes) in [
                ("staging", cuteafd_core::KV_BMS_STAGING_OWNER, Category::Kv, staging),
                ("launch-rows", cuteafd_core::KV_BMS_LAUNCH_ROWS_OWNER, Category::Workspace, launch_rows),
                ("seal-list", cuteafd_core::KV_BMS_SEAL_LIST_OWNER, Category::Workspace, seal_list),
                ("staging-slots", cuteafd_core::KV_BMS_STAGING_SLOTS_OWNER, Category::Workspace, staging_slots),
            ] {
                let id = format!("qwen.bms.{suffix}");
                components.push(owner(id.clone(), gpu, bytes, cat, group, PlanLifetime::RESIDENT, self.maximum_pages));
                components.extend(exact_owner_tail(format!("{id}.tail"), id, gpu,
                    PlanLifetime::RESIDENT, vec![bytes], self.maximum_pages)?);
            }
            if bms.rht128_bytes > 0 {
                let id = "qwen.bms.rht128-signs".to_string();
                components.push(owner(
                    id.clone(), gpu, bms.rht128_bytes, Category::Tables,
                    cuteafd_core::RHT128_SIGN_TABLES_OWNER, PlanLifetime::RESIDENT, self.maximum_pages,
                ));
                components.extend(exact_owner_tail(
                    format!("{id}.tail"), id, gpu, PlanLifetime::RESIDENT,
                    vec![bms.rht128_bytes], self.maximum_pages,
                )?);
                components.push(owner(
                    "qwen.bms.rht128-upload", Location::PINNED, bms.rht128_bytes, Category::Staging,
                    "shared/rht128-upload", PlanLifetime { first: Phase::Load, last: Phase::Load },
                    self.maximum_pages,
                ));
            }
            for (suffix, group, bytes) in bms.pinned_upload_components().map_err(|e| Refusal::InvalidFact(e.to_string()))? {
                components.push(owner(format!("qwen.bms.{suffix}"), Location::PINNED, bytes,
                    Category::Staging, group, PlanLifetime::RESIDENT, self.maximum_pages));
            }
        }
        if inputs.spark_ranks > 0 && (inputs.preallocation || matches!(inputs.baseline, Baseline::Planned { .. })) {
            // A pre-weight sample cannot already include the future SparkLink.
            let requests = cuteafd_loader_placement::serving_capacity::prefill_return_requests_with_format(
                a.prefill_shape.map_or(1, |shape| shape.waves),
                a.prefill_shape.map_or(a.prefill_rows, |shape| shape.unit_rows).max(a.decode_rows as u64),
                inputs.spark_ranks as u64, cfg.hidden as u64, inputs.spark_reply_format)
                .map_err(|error| Refusal::InvalidFact(format!("Qwen Spark intake: {error:#}")))?;
            let bytes = requests.iter().copied().sum();
            components.push(owner("qwen.spark.intake", gpu, bytes, Category::Transport,
                "Spark intake planes", PlanLifetime::RESIDENT, self.maximum_pages));
            components.extend(request_list_tail("qwen.spark.intake", gpu, PlanLifetime::RESIDENT,
                requests, self.maximum_pages)?);
        }
        // The graph reserve is one owner, charged before KV sizing: the family's
        // measured bootstrap high-water plus one in-flight capture's headroom.
        components.push(graph_reserve_owner(inputs.decode_graphs, GraphReserve::Shape(QwenGraphShapeKey::resolve(1, inputs.spark_ranks > 0)), 0, gpu,
            self.maximum_pages)?);
        // Everything the free sample already saw is one measured owner, so the
        // Ready capture reconciles against named bytes rather than a silent
        // baseline deduction.
        if let Some(owner) = measured_occupancy_owner("Qwen context and selected modules",
            &inputs.baseline, inputs.capacity_bytes,
            if inputs.preallocation { 0 } else {
                embedding_tables(inputs.host.host_embedding)? },
            gpu, self.maximum_pages)? {
            components.push(owner);
        }
        components.push(weights("qwen.loaded.owners", gpu, inputs.loaded_weights, self.maximum_pages));
        for layout in &inputs.arenas {
            components.extend(weight_arena_components(layout, gpu, PlanLifetime::RESIDENT,
                self.maximum_pages, if layout.id().contains("/mtp/") {
                    cuteafd_core::memory_layout::MemoryKind::DrafterWeights
                } else { cuteafd_core::memory_layout::MemoryKind::Weights })?);
        }
        for layout in &inputs.expert_arenas {
            components.extend(weight_arena_components(layout, gpu, PlanLifetime::RESIDENT,
                self.maximum_pages, cuteafd_core::memory_layout::MemoryKind::Experts)?);
        }
        for (index, demand) in inputs.future.iter().enumerate() {
            if demand.gpu != 0 {
                return Err(Refusal::InvalidFact("Qwen single future owner outside rank zero".into()));
            }
            let id = format!("qwen.future.{index}");
            components.push(owner(id.clone(), gpu, demand.bytes, demand.category, &demand.group,
                PlanLifetime::RESIDENT, self.maximum_pages));
            if demand.resident_weights.0 > 0 {
                components.push(weights(id, gpu, demand.resident_weights, self.maximum_pages));
            }
        }
        if inputs.host.uploads.len() != 1 {
            return Err(Refusal::InvalidFact("Qwen single-owner host owners must name one upload owner".into()));
        }
        components.extend(inputs.host.components(self.maximum_pages)?);
        let mut variables: Vec<_> = (0..a.layers)
            .map(|layer| Variable::Attention { layer, values: vec![WHOLE_OWNER_0] })
            .chain([Variable::Prefill(vec![prefill_of(a)]), Variable::Lanes(vec![1])])
            .collect();
        let mut requires = Vec::new();
        if let Some(experts) = &inputs.experts {
            let variable = variables.len();
            experts.extend(&mut variables, &mut components, self.maximum_pages)?;
            requires.extend(experts.requirements(inputs.spark_ranks, prefill_of(a).waves, variable));
        }
        inputs.encoders.extend(&mut variables, &mut components, 1, inputs.blas_head, false, self.maximum_pages)?;
        for allocation in (SelectorOwners {
            location: gpu,
            capacity: a.decode_capacity(),
            vocab: cfg.vocab_size,
            device_sampling: false,
        })
        .allocations("qwen.selector", ServingOwners::LIFETIME)?
        {
            let bytes = allocation.bytes;
            components.push(Component::allocation(allocation, ByteCurve::fixed(bytes, self.maximum_pages),
                false, self.maximum_pages));
        }
        let mut contract = Contract { phase_order: PhaseOrder::TARGET_THEN_DRAFT,
            spark_reply_formats: (inputs.spark_ranks > 0)
                .then(|| reply_formats(inputs.spark_reply_format, inputs.spark_ranks)),
            resident_weight_limit: request.resident_weight_limit, page_rows: page, pool_page_multiple: 1,
            maximum_pages: self.maximum_pages, gpus: 1, variables, requires, components };
        // Sub-MiB requests share driver blocks across owners: one dynamic rounding per
        // phase and device over every live small request (fixed and page-scaled).
        contract.add_small_request_pool();
        Ok(contract)
    }
}

/// Admit the single-owner route and publish the executor's placement.
pub fn placement(inputs: &QwenInputs<'_>) -> anyhow::Result<Placement> {
    Ok(admitted(inputs)?.0)
}

/// The placement with its solved plan (phase ledger and host owners).
pub fn admitted(inputs: &QwenInputs<'_>) -> anyhow::Result<(Placement, ResolvedPlan)> {
    admitted_with_dmabuf(inputs, false)
}

/// As [`admitted`], pricing `+ DMABUF_AFFINE_OVERALLOC_BYTES` per full-attention KV arena
/// when `dmabuf_kv` is `true` (`KV_TIER=spark|spark-ddr5`; `#1521`).
pub fn admitted_with_dmabuf(inputs: &QwenInputs<'_>, dmabuf_kv: bool) -> anyhow::Result<(Placement, ResolvedPlan)> {
    let mut recipe = QwenSingle::new(inputs)?;
    recipe.dmabuf_kv = dmabuf_kv;
    let solved = recipe.admit()?;
    Ok((recipe.execution(&solved)?, solved))
}

/// Crate-private BMS candidate single-owner admission admitting rotated `i4mr`.
#[cfg(test)]
pub fn admitted_bms_candidate(inputs: &QwenInputs<'_>) -> anyhow::Result<(Placement, ResolvedPlan)> {
    let recipe = QwenSingle::new_bms_candidate(inputs)?;
    let solved = recipe.admit()?;
    Ok((recipe.execution(&solved)?, solved))
}

/// The single owner's physical weight backings: the target arena (globals,
/// head and an optional device embedding as views) and the separate MTP
/// arena, `layout.bytes()` once each, including owner-local PLE scale views.
/// TP1 loads these before its free-memory sample, so the backings and their
/// SM120 tails are already outside that baseline: this is a resident-weight
/// declaration only, never a capacity charge (#1462 arena charges, option b).
pub fn single_owner_weights(checkpoint: &cuteafd_loader_placement::plan::Checkpoint, cfg: &crate::families::qwen4::Qwen4Config,
    layers: usize, mtp: bool, selected: crate::families::qwen4::resident::Qwen4Representation,
    host_embedding: bool) -> anyhow::Result<ResidentWeights> {
    use crate::{families::qwen4::weight_layout::embedding_table_bytes, families::qwen4::weight_layout::single_arena_bytes};
    let embedding = if host_embedding { 0 } else { embedding_table_bytes(checkpoint)? };
    let arenas = single_arena_bytes(checkpoint, cfg, layers, mtp, selected, embedding)?;
    Ok(ResidentWeights(arenas))
}

/// Native TP1 arenas selected by the single-owner executor. Package scratch
/// and conversion staging are independent storage, not checkpoint weights.
pub fn single_expert_weights(catalog: &cuteafd_loader_placement::OfficialV41Catalog, layers: usize,
    local: bool, mtp: bool) -> anyhow::Result<ResidentWeights> {
    use cuteafd_loader_placement::{formats::fp8_experts::Fp8Projection, formats::fp8_experts::Slicing};
    use cuteafd_loader_placement::V41Exl3Layer;
    let shape = catalog.routed_experts();
    let mut selections = (shape.first_layer..if local { layers } else { shape.first_layer })
        .map(V41Exl3Layer::Backbone)
        .chain((0..usize::from(mtp)).map(V41Exl3Layer::Dspark));
    selections.try_fold(ResidentWeights::default(), |sum, selection| {
        let bytes = if let Some(exl3) = catalog.exl3() {
            exl3.residency(selection, 1, 0)?.device_arena_layout()?.1 as u64
        } else {
            let layer = match selection {
                V41Exl3Layer::Backbone(layer) => layer,
                V41Exl3Layer::Dspark(stage) => shape.layers + stage,
            };
            let tensors = catalog.fp8().ok_or_else(|| anyhow::anyhow!("Qwen expert headers unavailable"))?
                .for_layer(layer)?.for_coordinator();
            tensors.validate_layer(layer)?;
            Fp8Projection::ALL.iter().try_fold(0u64, |sum, &projection| {
                let (weights, _) = tensors.slice_bytes_with(projection, 1, 0, Slicing::Padded)?;
                let scales = tensors.scale_region_bytes_with(projection, 1, 0, Slicing::Padded)?;
                (weights as u64).checked_mul(shape.experts as u64)
                    .and_then(|bytes| bytes.checked_add(scales as u64))
                    .and_then(|bytes| sum.checked_add(bytes))
                    .ok_or_else(|| anyhow::anyhow!("Qwen expert residency overflow"))
            })?
        };
        Ok(sum.checked_add(ResidentWeights(bytes))?)
    })
}

/// The TP2 half of the routed experts that coordinator `gpu` holds: half 0 is 384 of the 640 inner units, half 1 is 256.
/// With the head split, GPU 0 also runs the embedding, PLE, the last mixer, the head and MTP, so GPU 1 takes the wider half.
pub fn expert_half(attention: AttentionPlacement, gpu: usize) -> usize {
    if attention == AttentionPlacement::Heads { 1 - gpu } else { gpu }
}

/// Header-only exact expert costs, `half` by GPU. Qwen TP2 owns complete H128 blocks: at
/// intermediate640 the halves are384/256. Callers must validate packages with
/// those widths before admitting this request; padded320/320 is not this ABI.
pub fn dual_expert_costs(catalog: &cuteafd_loader_placement::OfficialV41Catalog, layers: usize, attention: AttentionPlacement)
    -> anyhow::Result<Vec<Option<ExpertCost>>> {
    let shape = catalog.routed_experts();
    anyhow::ensure!(shape.first_layer == 0 && layers <= shape.layers,
        "Qwen expert costs require a complete routed backbone prefix");
    (0..layers).map(|layer| {
        let bytes = |world, rank| -> anyhow::Result<Bytes2> {
            let resident = if let Some(exl3) = catalog.exl3() {
                exl3.residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(layer), world, rank)?.device_arena_layout()?.1 as u64
            } else {
                use cuteafd_loader_placement::{formats::fp8_experts::Fp8Projection, formats::fp8_experts::Slicing};
                let tensors = catalog.fp8().ok_or_else(|| anyhow::anyhow!("Qwen TP2 needs EXL3/FP8/NVFP4 tensors"))?
                    .for_layer(layer)?.for_coordinator();
                tensors.validate_layer(layer)?;
                let slicing = if world == 2 { Slicing::Blocks(128) } else { Slicing::Padded };
                Fp8Projection::ALL.iter().try_fold(0u64, |total, &projection| {
                    let (weights, _) = tensors.slice_bytes_with(projection, world, rank, slicing)?;
                    let scales = tensors.scale_region_bytes_with(projection, world, rank, slicing)?;
                    (weights as u64).checked_mul(shape.experts as u64)
                        .and_then(|n| n.checked_add(scales as u64)).and_then(|n| n.checked_add(total))
                        .ok_or_else(|| anyhow::anyhow!("Qwen TP2 expert residency overflow"))
                })?
            };
            Ok(Bytes2 { resident, staging: 0 })
        };
        let supported = catalog.fp8().map(|tensors| tensors.layer_format(layer)
            .map(|format| format == tensors.format())).transpose()?.unwrap_or(true);
        Ok(Some(ExpertCost { whole: bytes(1, 0)?, half: [bytes(2, expert_half(attention, 0))?, bytes(2, expert_half(attention, 1))?],
            tp2: supported, whole_supported: supported, spark_ok: true }))
    }).collect()
}

/// The planner reads the published metadata tree beside PROGRAMS.json; live
/// loaders read the corresponding native package tree beside their library.
pub fn metadata_library(catalog: &cuteafd_loader_placement::OfficialV41Catalog, manifest: Option<&std::path::Path>)
    -> std::path::PathBuf {
    let manifest = manifest.unwrap_or(std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json"));
    let share = manifest.parent().unwrap_or(std::path::Path::new("/opt/cuteafd/share"));
    let metadata = catalog.exl3().is_some_and(|exl3| {
        share.join(format!("exl3/{}/rtx-tp1/m1/v41_exl3.json", exl3.package_name("qwen4"))).is_file()
    });
    (if metadata { share.to_owned() } else { cuteafd_loader_placement::placement::inventory::image_lib(Some(manifest)) })
        .join("libcuteafd_native.so")
}

/// Package selection is checkpoint-native and shared by plan and runtime.
pub fn dual_packages(catalog: &cuteafd_loader_placement::OfficialV41Catalog, native_lib: &std::path::Path)
    -> anyhow::Result<[std::path::PathBuf; 2]> {
    let root = native_lib.parent().unwrap_or(std::path::Path::new("."));
    if let Some(exl3) = catalog.exl3() {
        let root = root.join("exl3").join(exl3.package_name("qwen4"));
        Ok([0, 1].map(|rank| root.join(format!("rtx-tp2-rank{rank}"))))
    } else {
        let tensors = catalog.fp8().ok_or_else(|| anyhow::anyhow!("Qwen TP2 needs native expert headers"))?.for_coordinator();
        let root = root.join("fp8").join(tensors.format().package_name("qwen4"));
        let rank = |rank| -> anyhow::Result<_> {
            Ok(root.join(format!("tp2-w{}", tensors.rank_width(2, rank,
                cuteafd_loader_placement::formats::fp8_experts::Slicing::Blocks(128))?)))
        };
        Ok([rank(0)?, rank(1)?])
    }
}

/// The separate, full-width MTP expert arena stays on the head owner. Include
/// every retained TP1 capacity, not the target's half-width workspace.
pub fn dual_draft_demands(catalog: &cuteafd_loader_placement::OfficialV41Catalog, native_lib: &std::path::Path,
    rows: u64) -> anyhow::Result<Vec<Demand>> {
    use cuteafd_loader_placement::{formats::fp8_experts::ExpertFormat, formats::fp8_experts::Fp8Projection, formats::fp8_experts::Slicing};
    let shape = catalog.routed_experts();
    anyhow::ensure!(rows > 0, "Qwen MTP workspace needs positive rows");
    let root = native_lib.parent().unwrap_or(std::path::Path::new("."));
    let (resident, scratch) = if let Some(exl3) = catalog.exl3() {
        let resident = exl3.residency(cuteafd_loader_placement::V41Exl3Layer::Dspark(0), 1, 0)?.device_arena_layout()?.1 as u64;
        let root = root.join("exl3").join(exl3.package_name("qwen4")).join("rtx-tp1");
        anyhow::ensure!(rows > 0 && rows <= 4096, "Qwen MTP EXL3 capacity exceeds 4096 rows");
        let manifests = cuteafd_loader_placement::placement::inventory::exl3_capacities(rows).into_iter().map(|capacity| {
            let path = root.join(format!("m{capacity}/v41_exl3.json"));
            let m: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).map_err(|error| anyhow::anyhow!("Qwen expert package {}: {error}", path.display()))?)?;
            exl3.codebook().check_aot_manifest(&m)?;
            anyhow::ensure!(m["hidden"].as_u64() == Some(shape.hidden as u64)
                && m["intermediate"].as_u64() == Some(shape.intermediate as u64)
                && m["experts"].as_u64() == Some(shape.experts as u64)
                && m["top_k"].as_u64() == Some(shape.topk as u64)
                && m["capacity"].as_u64() == Some(capacity), "Qwen MTP package geometry: {}", path.display());
            Ok(m)
        }).collect::<anyhow::Result<Vec<_>>>()?;
        (resident, cuteafd_loader_placement::serving_capacity::exl3_workspace_bytes(&manifests, true, Exl3Epilogue::Sum)? + rows * shape.hidden as u64 * 2)
    } else {
        let tensors = catalog.fp8().ok_or_else(|| anyhow::anyhow!("Qwen MTP format unsupported"))?.for_layer(shape.layers)?;
        tensors.validate_layer(shape.layers)?;
        let resident = Fp8Projection::ALL.iter().try_fold(0u64, |total, &projection| {
            let (weights, _) = tensors.slice_bytes_with(projection, 1, 0, Slicing::Padded)?;
            let scales = tensors.scale_region_bytes_with(projection, 1, 0, Slicing::Padded)?;
            Ok::<_, anyhow::Error>(total + weights as u64 * shape.experts as u64 + scales as u64)
        })?;
        let root = root.join("fp8").join(tensors.format().package_name("qwen4"));
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(root.join("manifest.json"))?)?;
        let info = &manifest["layouts"]["tp1"];
        let weights = match tensors.format() {
            ExpertFormat::Fp8Block128 => info["weights"].as_str() == Some("fp8"),
            ExpertFormat::Mxfp4 => info["weights"].as_str() == Some("mxfp4"),
            ExpertFormat::Mxfp8 => info["weights"].as_str() == Some("mxfp8"),
            ExpertFormat::Bf16 => info["weights"].as_str() == Some("bf16"),
            ExpertFormat::Nvfp4 => matches!(info["weights"].as_str(), Some("nvfp4" | "nvfp4a4")),
        };
        anyhow::ensure!(info["tp"].as_u64() == Some(1)
            && info["hidden"].as_u64() == Some(shape.hidden as u64)
            && info["intermediate"].as_u64() == Some(shape.intermediate as u64)
            && info["slice"].as_u64() == Some(shape.intermediate as u64)
            && info["experts"].as_u64() == Some(shape.experts as u64)
            && info["top_k"].as_u64() == Some(shape.topk as u64)
            && info["input"].as_str() == Some("bf16") && weights,
            "Qwen MTP package must be native full-width BF16-input TP1: {}", root.display());
        let scratch = cuteafd_loader_placement::placement::inventory::fp8moe_scratch_bytes(&manifest, "tp1", rows)?
            .ok_or_else(|| anyhow::anyhow!("Qwen MTP package has no capacity for {rows} rows"))?.max(256);
        (resident, scratch)
    };
    Ok(vec![Demand::new(0, Category::Experts, "MTP expert weights", resident, Basis::Exact)
            .with_resident_weights(ResidentWeights(resident)),
        Demand::new(0, Category::Experts, "MTP expert workspace", scratch, Basis::Formula)])
}

/// Exact rank-package workspace before CUDA initialization. Packages are
/// explicitly selected by the caller; unequal ranks may never fall back to a
/// padded sibling. The runtime also checks its DSO ABI against these totals.
pub fn dual_expert_workspace(catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    packages: [&std::path::Path; 2], rows: u64) -> anyhow::Result<[u64; 2]> {
    use cuteafd_loader_placement::{formats::fp8_experts::ExpertFormat, formats::fp8_experts::Slicing};
    let shape = catalog.routed_experts();
    anyhow::ensure!(rows > 0, "Qwen TP2 workspace needs positive rows");
    let mut bytes = [0; 2];
    for rank in 0..2 {
        let package = packages[rank];
        let width = if let Some(exl3) = catalog.exl3() {
            exl3.residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(0), 2, rank)?.intermediate as u64
        } else {
            catalog.fp8().ok_or_else(|| anyhow::anyhow!("Qwen TP2 expert format is unsupported"))?.for_coordinator()
                .rank_width(2, rank, Slicing::Blocks(128))? as u64
        };
        let scratch = if catalog.exl3().is_some() {
            anyhow::ensure!(rows <= 4096, "Qwen EXL3 TP2 capacity exceeds 4096 rows");
            let manifests = cuteafd_loader_placement::placement::inventory::exl3_capacities(rows).into_iter().map(|capacity| {
                let path = package.join(format!("m{capacity}/v41_exl3.json"));
                let value: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).map_err(|error| anyhow::anyhow!("Qwen expert package {}: {error}", path.display()))?)?;
                anyhow::ensure!(value["hidden"].as_u64() == Some(shape.hidden as u64)
                    && value["intermediate"].as_u64() == Some(width)
                    && value["experts"].as_u64() == Some(shape.experts as u64)
                    && value["top_k"].as_u64() == Some(shape.topk as u64)
                    && value["capacity"].as_u64() == Some(capacity)
                    && value["output_dtype"].as_str() == Some("fp32"),
                    "Qwen EXL3 TP2 rank {rank} package geometry mismatch: {}", path.display());
                Ok(value)
            }).collect::<anyhow::Result<Vec<_>>>()?;
            cuteafd_loader_placement::serving_capacity::exl3_workspace_bytes(&manifests, true, Exl3Epilogue::Sum)?
        } else {
            let tensors = catalog.fp8().unwrap();
            let parent = package.parent().ok_or_else(|| anyhow::anyhow!("Qwen TP2 package has no parent"))?;
            let name = package.file_name().and_then(|n| n.to_str())
                .ok_or_else(|| anyhow::anyhow!("Qwen TP2 package has no layout name"))?;
            let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(parent.join("manifest.json"))?)?;
            let info = &manifest["layouts"][name];
            let weights = match tensors.format() {
                ExpertFormat::Fp8Block128 => info["weights"].as_str() == Some("fp8"),
                ExpertFormat::Mxfp4 => info["weights"].as_str() == Some("mxfp4"),
            ExpertFormat::Mxfp8 => info["weights"].as_str() == Some("mxfp8"),
            ExpertFormat::Bf16 => info["weights"].as_str() == Some("bf16"),
                ExpertFormat::Nvfp4 => matches!(info["weights"].as_str(), Some("nvfp4" | "nvfp4a4")),
            };
            anyhow::ensure!(info["tp"].as_u64() == Some(2)
                && info["hidden"].as_u64() == Some(shape.hidden as u64)
                && info["intermediate"].as_u64() == Some(shape.intermediate as u64)
                && info["slice"].as_u64() == Some(width)
                && info["experts"].as_u64() == Some(shape.experts as u64)
                && info["top_k"].as_u64() == Some(shape.topk as u64)
                && info["input"].as_str() == Some("bf16") && weights,
                "Qwen FP8/NVFP4 TP2 rank {rank} package geometry mismatch: {}", package.display());
            cuteafd_loader_placement::placement::inventory::fp8moe_scratch_bytes(&manifest, name, rows)?
                .ok_or_else(|| anyhow::anyhow!("Qwen TP2 rank {rank} has no capacity for {rows} rows"))?
        };
        let output_element = if catalog.exl3().is_some() { 4 } else { 2 };
        bytes[rank] = rows.checked_mul(shape.hidden as u64).and_then(|n| n.checked_mul(output_element))
            .and_then(|output| output.checked_add(scratch))
            .ok_or_else(|| anyhow::anyhow!("Qwen TP2 workspace overflow"))?;
    }
    Ok(bytes)
}

/// The device conversion scratch each dual GPU allocates while loading FP8
/// projections: exactly one `STEP_BYTES` buffer per GPU, reused for every step.
/// Push gives each GPU one `DenseArena` with one `scratch` (daemon
/// `shared/experts/rtx/dense.rs` `DenseArena::scratch`, run at `step.run`); the
/// mount fallback keeps one per `step.device` (`dense/records.rs` `Mount::step`).
/// Both allocate it in `Step::run_jobs` at `STEP_BYTES`, only for device-copy
/// jobs: Qwen's `RowQuant` (FP8 projections). `Widen` and the head's `Quant`
/// read pinned staging directly. Every step is bounded at `STEP_BYTES`, so no
/// conversion needs more. Kept as a steady-state reserve until load lifetimes
/// are modeled; the paired group does not bias the owner-boundary objective.
pub fn dual_projection_load_staging(selected: crate::families::qwen4::resident::Qwen4Representation) -> Vec<Demand> {
    if !selected.fp8_projections { return Vec::new(); }
    (0..2).map(|gpu| Demand::new(gpu, Category::Staging, "FP8 projection load staging",
        cuteafd_loader_placement::shared::dense_read::STEP_BYTES as u64, Basis::Exact)).collect()
}

/// Validate mapped PLE headers without extra demands: the scale belongs to
/// the target arena and step workspace already includes gathered row staging.
pub fn dual_ple_demands(cfg: &crate::families::qwen4::Qwen4Config, layers: usize,
    resident: &crate::families::qwen4::resident::Qwen4CheckpointResident) -> anyhow::Result<Vec<Vec<LayerExtraDemand>>> {
    anyhow::ensure!(layers <= cfg.layers && cfg.ple_layers.len() <= 1,
        "Qwen PLE demands need a backbone prefix and at most one table");
    if let Some(&layer) = cfg.ple_layers.first().filter(|&&layer| layer < layers) {
        anyhow::ensure!(resident.ple_table_bytes > 0, "Qwen PLE layer {layer} has no table backing headers");
    }
    // The scale follows its layer inside the target arena, never a second owner.
    Ok(vec![Vec::new(); layers])
}

/// Admission contract for the private whole-owner executor. Unlike the legacy
/// single-owner path, layer weights and routed halves are future allocations;
/// both baselines must be sampled before loading them. The public selector
/// stays single-owner until safety and numerical gates enable this caller.
/// Match each owner's loaded program recipe, including its attention reduction plan.
pub fn dual_program_manifests(manifest: &serde_json::Value, sms: [u32; 2],
    plan: cuteafd_core::coordinator_programs::AttentionReductionPlan,
    layout: cuteafd_core::GqaRowServingLayout, live: bool) -> anyhow::Result<[serde_json::Value; 2]> {
    let halves = crate::families::qwen4::head_split::programs(layout);
    let selected = |name: &str| crate::families::qwen4::selected_program(name, layout, live) || halves.iter().any(|half| half == name);
    let mut manifests = [manifest.clone(), manifest.clone()];
    for (owner, manifest) in manifests.iter_mut().enumerate() {
        cuteafd_core::coordinator_programs::select_card_plans(manifest, sms[owner])?;
        crate::families::qwen4::select_record_manifest(manifest, layout, live);
        for entry in manifest["programs"].as_array_mut().into_iter().flatten() {
            if entry["name"].as_str().is_some_and(selected) {
                if let Some(bytes) = cuteafd_core::coordinator_programs::attention_plan_scratch(&entry["geometry"], plan)? {
                    entry["scratch_bytes_at_capacity"]["scratch"] = bytes.into();
                }
            }
        }
    }
    Ok(manifests)
}

/// PeerExchange has two receive slots plus its control slot; progress is 48
/// bytes per slot, with the allocator's 256-byte minimum on each owner.
pub fn dual_peer_diagnostics(enabled: bool) -> Vec<Demand> {
    if !enabled { return Vec::new(); }
    [0, 1].map(|gpu| Demand::new(gpu, Category::Workspace,
        "expert peer diagnostics", 256, Basis::Exact)).to_vec()
}
pub struct QwenDualInputs<'a> {
    /// `Layers`: whole layers on one GPU each. `Heads`: every layer on both GPUs, each with half its
    /// heads and half the shared expert; `arenas` are then `weight_layout::head_split_arenas`.
    pub attention: AttentionPlacement,
    /// `--decode-graphs` (default on): off charges no graph reserve.
    pub decode_graphs: bool,
    pub target_pool: Option<u64>,
    pub experts: Option<QwenExperts>,
    pub resident_weight_limit: Option<ResidentWeights>,
    /// Shared model extent and optional operator context pin.
    pub context: cuteafd_loader_placement::placement::planner::Context,
    pub admission: QwenAdmissionInputs<'a>,
    pub owner_manifests: [Option<&'a serde_json::Value>; 2],
    pub gpus: [GpuBudget; 2],
    /// The loader's own arena layouts at the fixed cut (`weight_layout::dual_arenas`):
    /// each GPU's target arena and the entry rank's optional MTP arena. They are
    /// future allocations, charged once each with their single SM120 tail.
    pub arenas: &'a [(usize, cuteafd_loader_placement::serving_capacity::WeightArenaLayout)],
    pub layer_experts: &'a [Option<ExpertCost>],
    /// Owner-local allocations outside the already charged weight arenas.
    pub layer_extra: &'a [Vec<LayerExtraDemand>],
    /// Head, MTP weights/experts, embedding and exact transport
    /// buffers. Head/MTP are owner-only groups, not paired rank groups.
    pub fixed: Vec<Demand>,
    pub tp2_workspace: [u64; 2],
    pub pending_code_bytes: [u64; 2],
    pub blas_head: cuteafd_loader_placement::placement::planner::serving::BlasHead,
    pub mark_slots: u64,
    pub max_context: u64,
    pub requested_pool: Option<u64>,
    pub spark_ranks: usize,
    pub onboard: Onboard,
    /// Coordinator host owners and the host sample they are admitted against.
    pub host: QwenHost,
    /// Bundled vision tower candidates, chosen by the solve.
    pub encoders: QwenEncoders,
}

/// The executor's only legal owner chain today is one contiguous cutover, so
/// the family states the balanced cut once instead of searching per-layer cuts
/// the executor cannot run and the shipped dense route never reaches.
pub fn dual_cut(layers: usize) -> usize { layers / 2 }

pub fn dual_owners(layers: usize) -> Vec<usize> {
    let cut = dual_cut(layers);
    (0..layers).map(|layer| usize::from(layer >= cut)).collect()
}

/// Each layer's mode: its whole owner, or the head split when there are no owners.
fn dual_modes(owners: &[usize], layers: usize) -> Vec<LayerMode> {
    if owners.is_empty() { return vec![LayerMode::HeadSplit; layers]; }
    owners.iter().map(|&gpu| LayerMode::Whole { gpu: gpu as u8, ffn: FfnMode::Owner }).collect()
}

/// TP2 arenas follow the executor's load chronology: one workspace opened once,
/// both halves' resident bytes, and the largest staging peak beside them. A
/// layer without a routed expert package contributes nothing.
fn tp2_arena(inputs: &QwenDualInputs<'_>) -> Result<([u64; 2], [u64; 2]), Refusal> {
    let mut resident = inputs.tp2_workspace;
    let mut peak = inputs.tp2_workspace;
    for cost in inputs.layer_experts.iter().flatten() {
        for gpu in 0..2 {
            let loading = resident[gpu].checked_add(cost.half[gpu].resident)
                .and_then(|bytes| bytes.checked_add(cost.half[gpu].staging))
                .ok_or(Refusal::Overflow("Qwen TP2 arena"))?;
            peak[gpu] = peak[gpu].max(loading);
            resident[gpu] = resident[gpu].checked_add(cost.half[gpu].resident)
                .ok_or(Refusal::Overflow("Qwen TP2 resident halves"))?;
        }
    }
    let halves = [resident[0] - inputs.tp2_workspace[0], resident[1] - inputs.tp2_workspace[1]];
    Ok((peak, halves))
}

/// The dual arenas must be exactly the loader's: one target arena per GPU, the
/// MTP arena on the entry rank iff MTP, each whole layer on its fixed owner,
/// and no view in two backings (one physical owner per tensor).
fn check_dual_arenas(arenas: &[(usize, cuteafd_loader_placement::serving_capacity::WeightArenaLayout)], owners: &[usize],
    mtp: bool) -> Result<(), Refusal> {
    let invalid = |what: String| Refusal::InvalidFact(format!("Qwen dual arenas: {what}"));
    let mut seen = std::collections::BTreeSet::new();
    let mut targets = [false; 2];
    let mut draft = false;
    for (rank, layout) in arenas {
        let (is_draft, expected) = if layout.id().contains("/mtp/") { (true, "qwen4/mtp/rank0".to_string()) }
            else { (false, format!("qwen4/target/rank{rank}")) };
        if *rank >= 2 || layout.id() != expected || (is_draft && *rank != 0) {
            return Err(invalid(format!("{} is not a dual arena on rank {rank}", layout.id())));
        }
        let slot = if is_draft { &mut draft } else { &mut targets[*rank] };
        if std::mem::replace(slot, true) { return Err(invalid(format!("{} appears twice", layout.id()))); }
        for name in layout.views().keys() {
            if !seen.insert(name.clone()) { return Err(invalid(format!("{name} has two backings"))); }
            let Some(layer) = name.strip_prefix("model.language_model.layers.")
                .and_then(|rest| rest.split('.').next()).and_then(|n| n.parse::<usize>().ok()) else { continue };
            if is_draft || owners.get(layer) != Some(rank) {
                return Err(invalid(format!("{name} is outside its owner's target arena")));
            }
        }
    }
    if targets != [true, true] || draft != mtp {
        return Err(invalid(format!("expected both target arenas and MTP={mtp}, found {targets:?}, MTP={draft}")));
    }
    Ok(())
}

/// The head split's arenas: a target arena per GPU that holds every layer, the MTP arena on GPU 0 iff
/// MTP, and the entry tensors on GPU 0 alone.
fn check_head_split_arenas(arenas: &[(usize, cuteafd_loader_placement::serving_capacity::WeightArenaLayout)], layers: usize,
    mtp: bool) -> Result<(), Refusal> {
    let invalid = |what: String| Refusal::InvalidFact(format!("Qwen head split arenas: {what}"));
    let expected: Vec<_> = [(0, "qwen4/target/rank0"), (1, "qwen4/target/rank1")].into_iter()
        .chain(mtp.then_some((0, "qwen4/mtp/rank0"))).collect();
    let found: Vec<_> = arenas.iter().map(|(rank, layout)| (*rank, layout.id())).collect();
    if found != expected { return Err(invalid(format!("expected {expected:?}, found {found:?}"))); }
    for (rank, layout) in &arenas[..2] {
        let held: std::collections::BTreeSet<usize> = layout.views().keys()
            .filter_map(|name| name.strip_prefix("model.language_model.layers.")?.split('.').next()?.parse().ok()).collect();
        if !held.iter().copied().eq(0..layers) { return Err(invalid(format!("GPU {rank} does not hold every layer"))); }
        if *rank == 1 {
            if let Some(name) = layout.views().keys().find(|name| !name.contains(".layers.") || name.contains(".ple.")) {
                return Err(invalid(format!("{name} belongs to GPU 0 only")));
            }
        }
    }
    Ok(())
}

/// Cache bytes by GPU for either attention placement, from one set of admission inputs.
struct DualCache<'a> {
    admission: &'a QwenAdmissionInputs<'a>,
    /// The layer owners, or `None` with the head split.
    owners: Option<&'a [usize]>,
    allow_rotated_i4mr: bool,
}

impl DualCache<'_> {
    /// `layers` backbone layers as `gpu` prices them. With whole layers this counts all of them, so
    /// callers take differences for the layers a GPU owns.
    fn cumulative(&self, layers: usize, mtp: bool, gpu: usize) -> Result<cuteafd_loader_placement::serving_capacity::RankCacheGeometry, Refusal> {
        use crate::serving_capacity::{qwen_cache_geometry_heads_rows, qwen_cache_geometry_rows, qwen_cache_geometry_rows_bms_candidate};
        let a = self.admission;
        let rows = a.decode_capacity();
        let (geometry, rank) = if self.owners.is_none() {
            (qwen_cache_geometry_heads_rows(a.cfg, layers, mtp, a.kv_format, rows), gpu)
        } else if self.allow_rotated_i4mr {
            (qwen_cache_geometry_rows_bms_candidate(a.cfg, layers, mtp, a.kv_format, rows), 0)
        } else {
            (qwen_cache_geometry_rows(a.cfg, layers, mtp, a.kv_format, rows), 0)
        };
        geometry.map(|geometry| geometry.ranks[rank])
            .map_err(|error| Refusal::InvalidFact(format!("Qwen cache geometry: {error}")))
    }

    /// What `layer` adds on each GPU that holds it.
    fn layer(&self, layer: usize) -> Result<Vec<(usize, cuteafd_loader_placement::serving_capacity::RankCacheGeometry)>, Refusal> {
        use cuteafd_loader_placement::serving_capacity::RankCacheGeometry;
        let homes = self.owners.map_or_else(|| vec![0, 1], |owners| vec![owners[layer]]);
        homes.into_iter().map(|gpu| {
            let current = self.cumulative(layer + 1, false, gpu)?;
            let previous = if layer == 0 { RankCacheGeometry::default() } else { self.cumulative(layer, false, gpu)? };
            let less = |a: u64, b: u64| a.checked_sub(b).ok_or_else(|| Refusal::InvalidFact("Qwen per-layer records shrink".into()));
            Ok((gpu, RankCacheGeometry {
                persistent_unit_bytes: less(current.persistent_unit_bytes, previous.persistent_unit_bytes)?,
                active_state_per_sequence_bytes: less(current.active_state_per_sequence_bytes, previous.active_state_per_sequence_bytes)?,
                retained_mark_bytes: less(current.retained_mark_bytes, previous.retained_mark_bytes)?,
                speculative_replay_bytes: less(current.speculative_replay_bytes, previous.speculative_replay_bytes)?,
                ..Default::default() }))
        }).collect()
    }
}

/// The dual route prepared once: the balanced cut, per-owner pool units, both
/// TP2 arenas and each owner chain's graph reserve.
pub struct QwenDual<'a> {
    pool: PoolPolicy,
    inputs: &'a QwenDualInputs<'a>,
    owners: Vec<usize>,
    context: u64,
    maximum_pages: u64,
    arena: [u64; 2],
    resident: [u64; 2],
    hop_spec: HopSpec,
    /// The layer split's residual receive slots; the head split has none.
    hop_layout: Option<HopLinkLayout>,
    allow_rotated_i4mr: bool,
    dmabuf_kv: bool,
}

impl<'a> QwenDual<'a> {
    pub fn new(inputs: &'a QwenDualInputs<'a>) -> Result<Self, Refusal> {
        Self::new_inner(inputs, false)
    }

    /// Crate-private BMS candidate constructor admitting rotated `i4mr` while keeping public `new()`
    /// fail-closed (`NeedsBmsRollout`) and keeping `i8:i4mr`, native MTP, and `decode_rows > 64`
    /// refused everywhere.
    #[cfg(test)]
    pub fn new_bms_candidate(inputs: &'a QwenDualInputs<'a>) -> Result<Self, Refusal> {
        Self::new_inner(inputs, true)
    }

    fn new_inner(inputs: &'a QwenDualInputs<'a>, allow_rotated_i4mr: bool) -> Result<Self, Refusal> {
        let rotated_i4mr = allow_rotated_i4mr
            && inputs.admission.kv_format == cuteafd_core::GqaRowServingLayout::I4mr;
        if !rotated_i4mr {
            cuteafd_core::require_p3d_row_serving("qwen4", inputs.admission.kv_format, None)
                .map_err(|e| Refusal::InvalidFact(e.to_string()))?;
        }
        if inputs.admission.kv_format.bms_layout().is_some() {
            if inputs.admission.mtp {
                return Err(Refusal::InvalidFact(
                    "Qwen4 BMS KV cache refuses native MTP (RFC #402 C2); set SPECULATOR=off".into(),
                ));
            }
            if inputs.admission.decode_rows > cuteafd_core::KV_BMS_SEAL_ROWS {
                return Err(Refusal::InvalidFact(
                    cuteafd_core::BmsError::DecodeRows(inputs.admission.decode_rows).to_string(),
                ));
            }
        }
        let a = &inputs.admission;
        check_prefill_waves(prefill_of(a), inputs.spark_ranks, inputs.experts.is_some(), inputs.onboard, a.layers)?;
        let page = QWEN_UNIT_ROWS as u64;
        if a.layers <= 1 || a.layers > a.cfg.layers
            || inputs.layer_experts.len() != a.layers
            || inputs.layer_extra.len() != a.layers
        {
            return Err(Refusal::InvalidFact("Qwen dual demands must name every backbone layer".into()));
        }
        if inputs.spark_ranks != 0 && inputs.experts.is_none() {
            return Err(Refusal::InvalidFact("Qwen Spark layouts require declared routed-prefix owners".into()));
        }
        if a.future_expert_bytes != 0 {
            return Err(Refusal::InvalidFact("Qwen dual experts must be solver-owned TP2 halves".into()));
        }
        // A layer with no routed expert package has nothing to split; any
        // package that is present must be the TP2 half the executor loads.
        if inputs.layer_experts.iter().flatten().any(|cost| !cost.tp2) {
            return Err(Refusal::InvalidFact(
                "Qwen dual requires TP2 expert packages on every routed layer".into()));
        }
        if inputs.experts.is_none() {
            match inputs.onboard {
                Onboard::Auto => {}
                Onboard::Layers(count) if count == a.layers => {}
                Onboard::Layers(count) => return Err(Refusal::InvalidFact(format!(
                    "Qwen dual needs declared prefix owners for {count} of {} layers", a.layers))),
            }
        }
        let heads = match inputs.attention {
            AttentionPlacement::Layers => false,
            AttentionPlacement::Heads => true,
            AttentionPlacement::Context => return Err(Refusal::InvalidFact("Qwen has no context-split attention".into())),
        };
        if heads && inputs.spark_ranks != 0 {
            return Err(Refusal::InvalidFact("the Qwen head split keeps every routed expert on the two RTX GPUs".into()));
        }
        // With the head split both GPUs hold every layer and `owners` is empty.
        let owners = if heads { Vec::new() } else { dual_owners(a.layers) };
        if heads { check_head_split_arenas(inputs.arenas, a.layers, a.mtp)?; } else {
            check_dual_layer_owners(&owners).map_err(|error| Refusal::InvalidFact(error.to_string()))?;
            check_dual_arenas(inputs.arenas, &owners, a.mtp)?;
        }
        let modes = dual_modes(&owners, a.layers);
        // The head split's stream copies land in GPU 1's own step inputs; its partials have their own exchange.
        let hop_spec = HopSpec { storage: if heads { HopStorage::DirectInput } else { HopStorage::ReceiveSlots },
            row_bytes: a.cfg.hc_width() as u64 * 2, rows: a.prefill_rows.max(64), lanes: 1,
            entry_gpu: 0, head_gpu: 0, terminal: if heads { TerminalHome::Replicated } else { TerminalHome::AttentionOwner } };
        let hops = plan_hops(&modes, &hop_spec)
            .map_err(|error| Refusal::InvalidFact(error.to_string()))?;
        let hop_layout = if heads { None } else {
            Some(HopLinkLayout::new(&hops, &hop_spec).ok_or(Refusal::Overflow("Qwen residual hop buffers"))?)
        };
        let (arena, resident) = tp2_arena(inputs)?;
        if let Some(tokens) = inputs.requested_pool.filter(|&tokens| tokens > 0 && tokens < inputs.context.required()) {
            return Err(Refusal::PoolBelowContext { tokens, context: inputs.context.required() });
        }
        let requested = inputs.requested_pool;
        let cards = inputs.gpus.map(|gpu| gpu.capacity_bytes);
        let mut facts = PoolFacts::new(inputs.context, requested, page);
        let decode_cap = a.decode_capacity() as u64;
        let cache = DualCache { admission: a, owners: (!heads).then_some(&owners[..]), allow_rotated_i4mr };
        // Each GPU's records: what its layers add, and GPU 0's MTP layer.
        let mut records = [0u64; 2];
        for layer in 0..a.layers {
            for (gpu, added) in cache.layer(layer)? {
                records[gpu] = records[gpu].checked_add(added.persistent_unit_bytes)
                    .ok_or(Refusal::Overflow("Qwen per-rank records"))?;
            }
        }
        let complete = cache.cumulative(a.layers, a.mtp, 0)?;
        if a.mtp {
            let target = cache.cumulative(a.layers, false, 0)?.persistent_unit_bytes;
            records[0] = records[0].checked_add(complete.persistent_unit_bytes.checked_sub(target)
                .ok_or_else(|| Refusal::InvalidFact("Qwen MTP records shrink".into()))?)
                .ok_or(Refusal::Overflow("Qwen per-rank records"))?;
        }
        // Each rank also owns its pool page map and metadata for the whole
        // pool, so a model with no full-attention records still pays a
        // nonzero slope and keeps a finite domain. Mirrors `prepare`.
        let tables = (1 + decode_cap) * 5 * 4;
        let mut slopes = [0u64; 2];
        for (gpu, slope) in slopes.iter_mut().enumerate() {
            let overhead = tables.checked_add(if gpu == 0 { complete.pool_metadata_unit_bytes } else { 0 })
                .ok_or(Refusal::Overflow("Qwen pool metadata"))?;
            let overhead = overhead.div_ceil(page).checked_mul(page)
                .ok_or(Refusal::Overflow("Qwen pool page map"))?;
            *slope = records[gpu].checked_add(overhead)
                .ok_or(Refusal::Overflow("Qwen per-rank pool unit"))?;
        }
        facts.memory = cards.iter().zip(slopes).map(|(&available_bytes, bytes_per_unit)|
            PoolMemory { available_bytes, bytes_per_unit }).collect();
        facts.target = inputs.target_pool;
        let policy = prepare_pool(facts).map_err(|error| Refusal::InvalidFact(error.to_string()))?;
        let maximum_pages = policy.maximum_tokens().max(policy.floor()).div_ceil(page);
        if maximum_pages == 0 || maximum_pages == u64::MAX || policy.floor() == 0 {
            return Err(Refusal::InvalidFact("invalid Qwen dual pool extent".into()));
        }
        Ok(Self { inputs, owners, pool: policy, context: policy.compiled_context(), maximum_pages, arena, resident,
            hop_spec, hop_layout, allow_rotated_i4mr, dmabuf_kv: false })
    }

    pub fn request(&self) -> Result<Request, Refusal> {
        let inputs = self.inputs;
        Ok(Request { context: inputs.context, pool: self.pool.requested().map_or(Pin::Auto, Pin::Exact),
            onboard: QwenExperts::pin(inputs.onboard), prefill: Pin::Exact(prefill_of(&inputs.admission)),
            operation: Operation::Serving, resident_weight_limit: inputs.resident_weight_limit,
            spark_reply_formats: reply_formats(SparkReplyFormat::Bf16, inputs.spark_ranks) })
    }

    pub fn budgets(&self) -> Result<Vec<Budget>, Refusal> {
        let mut budgets = self.inputs.gpus.iter().enumerate().map(|(gpu, budget)| Ok(Budget {
            id: format!("rtx{gpu}"), locations: vec![Location::coordinator(gpu as u8)],
            physical_bytes: budget.capacity_bytes, logical_bytes: budget.capacity_bytes,
            baseline: plan_baseline(&budget.baseline, budget.capacity_bytes,
                &format!("qwen4 dual owner{gpu}"))?,
            headroom: budget.reserve_bytes })).collect::<Result<Vec<_>, Refusal>>()?;
        budgets.push(self.inputs.host.budget(self.inputs.admission.cfg.family_id())?);
        budgets.extend(self.inputs.encoders.spark_budgets.iter().cloned());
        Ok(budgets)
    }

    pub fn admit(&self) -> Result<ResolvedPlan, Refusal> {
        solve_prepared(self.request()?, self.budgets()?, self, &self.pool)
    }

    /// Mechanical executor output: the prepared cut, TP2 arenas and hop
    /// buffers, never a re-solve.
    pub fn execution(&self, solved: &ResolvedPlan) -> Result<Placement, Refusal> {
        let a = &self.inputs.admission;
        let modes = &solved.decisions.attention;
        if *modes != dual_modes(&self.owners, a.layers) {
            return Err(Refusal::InvalidFact(
                "resolved Qwen owner modes differ from the prepared cut".into()));
        }
        if solved.decisions.prefill != prefill_of(a) || solved.decisions.lanes != 1 {
            return Err(Refusal::InvalidFact(
                "resolved Qwen prefill differs from the prepared shape".into()));
        }
        let local = &solved.decisions.onboard_layers[0];
        if solved.decisions.onboard_layers[1] != *local {
            return Err(Refusal::InvalidFact("Qwen TP2 halves disagree on routed layer IDs".into()));
        }
        let peak = if let Some(experts) = &self.inputs.experts {
            let candidate = experts.selected(local)?;
            let mut peak = [0; 2];
            for (rank, arena) in &candidate.arenas { peak[*rank] += arena.bytes() as u64; }
            for allocation in candidate.workspace.iter().filter(|allocation| allocation.view.is_none()) {
                if let cuteafd_loader_placement::placement::planner::Device::Coordinator(rank) = allocation.location.device {
                    if !allocation.id.starts_with("qwen.experts.rank") { continue; }
                    peak[rank as usize] += allocation.bytes;
                }
            }
            peak
        } else {
            if local.len() != a.layers {
                return Err(Refusal::InvalidFact("Qwen dual has no declared partial owner".into()));
            }
            self.arena
        };
        let residual = residual_homes(modes, &self.hop_spec)
            .map_err(|error| Refusal::InvalidFact(error.to_string()))?;
        let hops = plan_hops(modes, &self.hop_spec)
            .map_err(|error| Refusal::InvalidFact(error.to_string()))?;
        let mut by_kind = BTreeMap::new();
        for &kind in &a.cfg.attention[..a.layers] {
            by_kind.insert(if kind == Qwen4Attention::Full { AttentionClass::Gqa }
                else { AttentionClass::Gdn }, self.inputs.attention);
        }
        Ok(Placement { pool_tokens: solved.pool_tokens, pool_limits: PoolLimits(vec![]),
            attention_placement: self.inputs.attention,
            attention_by_kind: by_kind.into_iter().collect(),
            peer_row_bytes: 0, onboard_layers: local.len(), max_pool_tokens_no_onboard: None,
            layers: modes.iter().enumerate().map(|(layer, &mode)| LayerAssignment { mode,
                experts: if local.contains(&layer) { ExpertHome::RtxTp2 } else { ExpertHome::Spark } })
                .collect(),
            movables: Vec::new(),
            expert_ranges: (0..2).map(|_| ExpertRange { first: 0, layers: 0, peak_bytes: 0 })
                .collect(),
            residual, hops,
            tp2: (!local.is_empty()).then_some(Tp2Range { first: 0, layers: local.len(), peak_bytes: peak }),
            draft_experts: None,
            items: (0..2).map(|gpu| solved.items(Location::coordinator(gpu as u8)))
                .collect::<Result<Vec<_>, Refusal>>()? })
    }
}

impl Recipe for QwenDual<'_> {
    fn prepare(&self, request: &Request) -> Result<Contract, Refusal> {
        let inputs = self.inputs;
        let a = &inputs.admission;
        let cfg = a.cfg;
        let page = QWEN_UNIT_ROWS as u64;
        if request.context.maximum != self.context || self.maximum_pages == 0 {
            return Err(Refusal::InvalidFact("invalid Qwen dual extent".into()));
        }
        let decode_cap = a.decode_capacity() as u64;
        let heads = self.owners.is_empty();
        let cache = DualCache { admission: a, owners: (!heads).then_some(&self.owners[..]), allow_rotated_i4mr: self.allow_rotated_i4mr };
        let mut components = Vec::new();
        let dmabuf_pad = if self.dmabuf_kv {
            cuteafd_core::remote_arena::DMABUF_AFFINE_OVERALLOC_BYTES as u64
        } else {
            0
        };
        for layer in 0..a.layers {
            let homes = cache.layer(layer)?;
            for &(gpu, added) in &homes {
                let state = added.active_state_per_sequence_bytes.checked_mul(a.slots)
                    .and_then(|bytes| bytes.checked_add(added.speculative_replay_bytes))
                    .and_then(|bytes| bytes.checked_add(added.retained_mark_bytes.checked_mul(inputs.mark_slots)?))
                    .ok_or(Refusal::Overflow("Qwen owner state"))?;
                let location = Location::coordinator(gpu as u8);
                let id = if heads { format!("qwen.layer.{layer}.half{gpu}") } else { format!("qwen.layer.{layer}") };
                components.push(owner(format!("{id}.state"), location, state,
                    Category::Kv, "layer state and marks", PlanLifetime::RESIDENT, self.maximum_pages));
                let pad = if added.persistent_unit_bytes > 0 { dmabuf_pad } else { 0 };
                components.push(pooled_backing_with_dmabuf(format!("{id}.records"), location, added.persistent_unit_bytes,
                    pad, Category::Kv, "records", self.maximum_pages)?);
            }
            // PLE, the only layer extra, is GPU 0's with the head split.
            let location = Location::coordinator(homes[0].0 as u8);
            for (index, demand) in inputs.layer_extra[layer].iter().enumerate() {
                let id = format!("qwen.layer.{layer}.extra.{index}");
                components.push(owner(id.clone(), location, demand.bytes, demand.category,
                    &demand.group, PlanLifetime::RESIDENT, self.maximum_pages));
                if demand.resident_weights.0 > 0 {
                    components.push(weights(id, location, demand.resident_weights, self.maximum_pages));
                }
            }
        }
        // Coordinator weights are future allocations here: each arena's exact
        // backing B, its resident-weight claim and one derived SM120 tail,
        // replacing the per-layer and owner0 payload charges. The cut is fixed,
        // so no placement choice gates them.
        for (rank, layout) in inputs.arenas {
            components.extend(weight_arena_components(layout, Location::coordinator(*rank as u8),
                PlanLifetime::RESIDENT, self.maximum_pages, if layout.id().contains("/mtp/") { cuteafd_core::memory_layout::MemoryKind::DrafterWeights } else { cuteafd_core::memory_layout::MemoryKind::Weights })?);
        }
        let previous = cache.cumulative(a.layers, false, 0)?;
        let complete = cache.cumulative(a.layers, a.mtp, 0)?;
        // Both ranks allocate full-width page tables; owner0 alone owns pool
        // metadata, the MTP record arena and pending rows, and the deferred MTP
        // id buffer. The MTP arena is priced as its own physical backing.
        let tables = (1 + decode_cap) * 5 * 4;
        if let Some(hops) = &self.hop_layout {
            components.extend(hops.control_components("qwen.hops", PlanLifetime::RESIDENT, self.maximum_pages));
        }
        let mut overhead = [tables, tables];
        let mtp_records = if a.mtp {
            complete.persistent_unit_bytes
                .checked_sub(previous.persistent_unit_bytes)
                .ok_or_else(|| Refusal::InvalidFact("Qwen MTP records shrink".into()))?
        } else {
            0
        };
        if mtp_records > 0 {
            components.push(pooled_backing("qwen.owner0.mtp.records", Location::coordinator(0),
                mtp_records, Category::Kv, "records", self.maximum_pages)?);
        }
        overhead[0] = overhead[0].checked_add(complete.pool_metadata_unit_bytes)
            .ok_or(Refusal::Overflow("Qwen pool metadata"))?;
        // Preserve the single-owner per-token rounding of table bytes.
        for bytes in &mut overhead {
            *bytes = bytes.div_ceil(page).checked_mul(page)
                .ok_or(Refusal::Overflow("Qwen pool rounding"))?;
        }
        for gpu in 0..2 {
            let location = Location::coordinator(gpu as u8);
            components.push(pooled_backing(format!("qwen.owner{gpu}.records.metadata"), location,
                overhead[gpu], Category::Kv, "records", self.maximum_pages)?);
            components.push(owner(format!("qwen.owner{gpu}.commit"), location,
                3 * decode_cap * 4, Category::Kv, "owner commit tables",
                PlanLifetime::RESIDENT, self.maximum_pages));
            components.push(Component::fixed_occupancy(Allocation::buffer(format!("qwen.owner{gpu}.code"),
                location, inputs.pending_code_bytes[gpu], PlanLifetime::RESIDENT, Category::Runtime, "loaded code"),
                self.maximum_pages));
            let (transport_id, group, requests) = match &self.hop_layout {
                Some(hops) => (format!("qwen.owner{gpu}.hops"), "residual hops", hops.receive[gpu].clone()),
                None => {
                    let shape = prefill_of(a);
                    let requests = crate::families::qwen4::head_split::exchange_requests(cfg.hidden as u64,
                        shape.rows.max(decode_cap), shape.waves).ok_or(Refusal::Overflow("Qwen partial exchange"))?;
                    (format!("qwen.owner{gpu}.partials"), "partial exchange", requests)
                }
            };
            components.push(owner(transport_id.clone(), location, requests.iter().sum(),
                Category::Transport, group, PlanLifetime::RESIDENT, self.maximum_pages));
            components.extend(request_list_tail(&transport_id, location, PlanLifetime::RESIDENT,
                requests, self.maximum_pages)?);
            let unit_rows = crate::families::qwen4::bms_launch_rows(a.prefill_rows as usize, a.prefill_shape);
            let bms = if heads { None } else {
                crate::families::qwen4::Qwen4BmsRank::for_owners(
                    cfg, &self.owners, gpu, a.slots as usize, unit_rows, a.prefill_rows as usize, a.decode_rows, a.kv_format,
                ).map_err(|e| Refusal::InvalidFact(e.to_string()))?
            };
            if let Some(bms) = bms {
                let staging = bms.staging_bytes().map_err(|e| Refusal::InvalidFact(e.to_string()))?;
                let launch_rows = bms.launch_rows_bytes().map_err(|e| Refusal::InvalidFact(e.to_string()))?;
                let seal_list = bms.seal_list_bytes().map_err(|e| Refusal::InvalidFact(e.to_string()))?;
                let staging_slots = bms.staging_slots_bytes();
                for (suffix, group, cat, bytes) in [
                    ("staging", cuteafd_core::KV_BMS_STAGING_OWNER, Category::Kv, staging),
                    ("launch-rows", cuteafd_core::KV_BMS_LAUNCH_ROWS_OWNER, Category::Workspace, launch_rows),
                    ("seal-list", cuteafd_core::KV_BMS_SEAL_LIST_OWNER, Category::Workspace, seal_list),
                    ("staging-slots", cuteafd_core::KV_BMS_STAGING_SLOTS_OWNER, Category::Workspace, staging_slots),
                ] {
                    let id = format!("qwen.owner{gpu}.bms.{suffix}");
                    components.push(owner(id.clone(), location, bytes, cat, group,
                        PlanLifetime::RESIDENT, self.maximum_pages));
                    components.extend(exact_owner_tail(format!("{id}.tail"), id, location,
                        PlanLifetime::RESIDENT, vec![bytes], self.maximum_pages)?);
                }
                if bms.rht128_bytes > 0 {
                    let id = format!("qwen.owner{gpu}.bms.rht128-signs");
                    components.push(owner(
                        id.clone(), location, bms.rht128_bytes, Category::Tables,
                        cuteafd_core::RHT128_SIGN_TABLES_OWNER, PlanLifetime::RESIDENT, self.maximum_pages,
                    ));
                    components.extend(exact_owner_tail(
                        format!("{id}.tail"), id, location, PlanLifetime::RESIDENT,
                        vec![bms.rht128_bytes], self.maximum_pages,
                    )?);
                    components.push(owner(
                        format!("qwen.owner{gpu}.bms.rht128-upload"), Location::PINNED, bms.rht128_bytes,
                        Category::Staging, "shared/rht128-upload",
                        PlanLifetime { first: Phase::Load, last: Phase::Load }, self.maximum_pages,
                    ));
                }
                for (suffix, group, bytes) in bms.pinned_upload_components().map_err(|e| Refusal::InvalidFact(e.to_string()))? {
                    components.push(owner(format!("qwen.owner{gpu}.bms.{suffix}"), Location::PINNED, bytes,
                        Category::Staging, group, PlanLifetime::RESIDENT, self.maximum_pages));
                }
            }
            let rank_ple = cfg.ple_layers.iter().any(|&layer| layer < a.layers && self.owners.get(layer).copied().unwrap_or(0) == gpu);
            let owner_admission = QwenAdmissionInputs { prefill_shape: a.prefill_shape, cfg,
                layers: a.layers, mtp: gpu == 0 && a.mtp, kv_format: a.kv_format,
                manifest: inputs.owner_manifests[gpu].or(a.manifest), prefill_rows: a.prefill_rows,
                slots: a.slots, mark_bytes: a.mark_bytes,
                ple: rank_ple.then_some(a.ple).flatten(), future_expert_bytes: 0, headroom: a.headroom, decode_rows: a.decode_rows };
            let steps = if heads { crate::serving_capacity::qwen_graphs::qwen_heads_step_requests(&owner_admission)
                .map_err(|error| Refusal::InvalidFact(format!("Qwen head split step: {error:#}")))? }
                else { qwen_admission_step_requests(&owner_admission) };
            for (index, (group, step)) in steps.iter().enumerate() {
                let id = format!("qwen.owner{gpu}.step.{index}");
                components.push(owner(id.clone(), location, step.bytes(),
                    Category::Workspace, group, PlanLifetime::RESIDENT, self.maximum_pages));
                // Each retained workspace buffer is its own cudaMalloc: the owner's
                // payload is their sum, and its SM120 tail rounds each one above 1 MiB.
                components.extend(request_list_tail(&id, location,
                    PlanLifetime::RESIDENT, step.requests(), self.maximum_pages)?);
            }
            if inputs.experts.is_none() {
                let group = format!("TP2 expert layer halves 0..{}", a.layers);
                components.push(owner(format!("qwen.tp2.{gpu}"), location, self.arena[gpu],
                    Category::Experts, &group, PlanLifetime::RESIDENT, self.maximum_pages));
                components.push(weights(format!("qwen.tp2.{gpu}"), location,
                    ResidentWeights(self.resident[gpu]), self.maximum_pages));
            }
            if inputs.spark_ranks > 0 && gpu == 0 {
                let requests = cuteafd_loader_placement::serving_capacity::prefill_return_requests_with_format(
                    prefill_of(a).waves, prefill_of(a).rows.max(a.decode_rows as u64), inputs.spark_ranks as u64,
                    cfg.hidden as u64, SparkReplyFormat::Bf16)
                    .map_err(|error| Refusal::InvalidFact(error.to_string()))?;
                let bytes = requests.iter().copied().sum();
                let intake_id = format!("qwen.spark.intake.{gpu}");
                components.push(owner(intake_id.clone(), location, bytes,
                    Category::Transport, "Spark intake planes", PlanLifetime::RESIDENT, self.maximum_pages));
                components.extend(request_list_tail(&intake_id, location, PlanLifetime::RESIDENT,
                    requests, self.maximum_pages)?);
            }
            let reserve = if heads { GraphReserve::Heads } else { GraphReserve::Shape(QwenGraphShapeKey::resolve(2, inputs.spark_ranks > 0)) };
            components.push(graph_reserve_owner(inputs.decode_graphs, reserve, gpu, location, self.maximum_pages)?);
            // The measured pre-admission occupancy of this rank is one owner.
            // TP2 maps the host embedding after this sample, so its mapping is
            // not part of the sample and no credit is taken for it.
            if let Some(owner) = measured_occupancy_owner("Qwen context and selected modules",
                &inputs.gpus[gpu].baseline, inputs.gpus[gpu].capacity_bytes, 0,
                location, self.maximum_pages)? {
                components.push(owner);
            }
        }
        for (index, demand) in inputs.fixed.iter().enumerate() {
            if usize::from(demand.gpu) >= 2 {
                return Err(Refusal::InvalidFact(format!(
                    "Qwen dual demand {} names owner {}", demand.group, demand.gpu)));
            }
            let location = Location::coordinator(demand.gpu);
            let id = format!("qwen.demand.{index}");
            components.push(owner(id.clone(), location, demand.bytes, demand.category,
                &demand.group, PlanLifetime::RESIDENT, self.maximum_pages));
            if demand.resident_weights.0 > 0 {
                components.push(weights(id, location, demand.resident_weights, self.maximum_pages));
            }
        }
        let mtp_seq_pending = complete.active_state_per_sequence_bytes
            .checked_sub(previous.active_state_per_sequence_bytes)
            .and_then(|bytes| bytes.checked_mul(a.slots))
            .ok_or(Refusal::Overflow("Qwen MTP pending state"))?;
        let mtp_drafts = complete.fixed_state_bytes
            .checked_sub(3 * decode_cap * 4)
            .ok_or(Refusal::Overflow("Qwen MTP drafts"))?;
        let pending = mtp_seq_pending.checked_add(mtp_drafts).ok_or(Refusal::Overflow("Qwen MTP state"))?;
        // The MTP layer reads the head owner's pre-mixer streams every step and
        // shares its head and embedding, so it stays on owner0; its MTP KV
        // record stays in that owner's pool unit.
        if pending > 0 {
            components.push(owner("qwen.owner0.mtp.pending", Location::coordinator(0), pending,
                Category::Kv, "owner0 MTP pending", PlanLifetime::RESIDENT, self.maximum_pages));
            let mtp_tails = if a.mtp { crate::serving_capacity::QWEN_MTP_INDEX_TAIL_BYTES * a.slots } else { 0 };
            let mut pending_requests = vec![mtp_seq_pending - mtp_tails, mtp_tails, mtp_drafts];
            pending_requests.retain(|&bytes| bytes > 0);
            components.extend(request_list_tail("qwen.owner0.mtp.pending", Location::coordinator(0),
                PlanLifetime::RESIDENT, pending_requests, self.maximum_pages)?);
        }
        if inputs.host.uploads.len() != 2 {
            return Err(Refusal::InvalidFact("Qwen dual host owners must name both upload owners".into()));
        }
        components.extend(inputs.host.components(self.maximum_pages)?);
        let mut variables = Vec::with_capacity(a.layers + 3);
        for (layer, mode) in dual_modes(&self.owners, a.layers).into_iter().enumerate() {
            variables.push(Variable::Attention { layer, values: vec![mode] });
        }
        variables.push(Variable::Prefill(vec![prefill_of(a)]));
        variables.push(Variable::Lanes(vec![1]));
        let mut requires = Vec::new();
        if let Some(experts) = &inputs.experts {
            let variable = variables.len();
            experts.extend(&mut variables, &mut components, self.maximum_pages)?;
            requires.extend(experts.requirements(inputs.spark_ranks, prefill_of(a).waves, variable));
        } else {
            variables.push(Variable::Onboard { layers: (0..a.layers).collect(),
                destination: vec![0, 1], counts: vec![a.layers] });
        }
        inputs.encoders.extend(&mut variables, &mut components, 2, inputs.blas_head, false, self.maximum_pages)?;
        for allocation in (SelectorOwners {
            location: Location::coordinator(0),
            capacity: a.decode_capacity(),
            vocab: cfg.vocab_size,
            device_sampling: false,
        })
        .allocations("qwen.selector", ServingOwners::LIFETIME)?
        {
            let bytes = allocation.bytes;
            components.push(Component::allocation(allocation, ByteCurve::fixed(bytes, self.maximum_pages),
                false, self.maximum_pages));
        }
        let mut contract = Contract { phase_order: PhaseOrder::TARGET_THEN_DRAFT,
            spark_reply_formats: (inputs.spark_ranks > 0).then(|| reply_formats(SparkReplyFormat::Bf16, inputs.spark_ranks)),
            resident_weight_limit: request.resident_weight_limit, page_rows: page, pool_page_multiple: 1,
            maximum_pages: self.maximum_pages, gpus: 2, variables, requires, components };
        contract.add_small_request_pool();
        Ok(contract)
    }
}

/// Admit the dual route and publish the executor's placement.
pub fn dual_placement(inputs: &QwenDualInputs<'_>) -> anyhow::Result<Placement> {
    Ok(dual_admitted(inputs)?.0)
}

/// The placement with its solved plan (phase ledger and host owners).
pub fn dual_admitted(inputs: &QwenDualInputs<'_>) -> anyhow::Result<(Placement, ResolvedPlan)> {
    dual_admitted_with_dmabuf(inputs, false)
}

/// As [`dual_admitted`], pricing `+ DMABUF_AFFINE_OVERALLOC_BYTES` per full-attention KV arena
/// when `dmabuf_kv` is `true` (`KV_TIER=spark|spark-ddr5`; `#1521`).
pub fn dual_admitted_with_dmabuf(inputs: &QwenDualInputs<'_>, dmabuf_kv: bool) -> anyhow::Result<(Placement, ResolvedPlan)> {
    let mut recipe = QwenDual::new(inputs)?;
    recipe.dmabuf_kv = dmabuf_kv;
    let solved = recipe.admit()?;
    Ok((recipe.execution(&solved)?, solved))
}

/// Crate-private BMS candidate dual-owner admission admitting rotated `i4mr`.
#[cfg(test)]
pub fn dual_admitted_bms_candidate(inputs: &QwenDualInputs<'_>) -> anyhow::Result<(Placement, ResolvedPlan)> {
    let recipe = QwenDual::new_bms_candidate(inputs)?;
    let solved = recipe.admit()?;
    Ok((recipe.execution(&solved)?, solved))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::qwen4::Qwen4Config;
    use cuteafd_core::GqaRowServingLayout;

    #[test]
    fn single_expert_weights_use_native_whole_arenas_not_tp2_halves_or_workspace() {
        use crate::{plan::testing::qwen4_config, plan::testing::qwen4_exl3, plan::testing::write_snapshot};
        let dir = tempfile::tempdir().unwrap();
        let config = qwen4_config(1);
        let (tensors, manifest) = qwen4_exl3(1, 4);
        write_snapshot(dir.path(), &config, &tensors, None);
        crate::plan::testing::write_quantize_config(dir.path(), &manifest);
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), crate::FAMILIES).unwrap();
        let cost = dual_expert_costs(&catalog, 1, AttentionPlacement::Layers).unwrap()[0].unwrap();
        assert_eq!(single_expert_weights(&catalog, 1, true, false).unwrap(), ResidentWeights(cost.whole.resident));
        assert_eq!(single_expert_weights(&catalog, 1, false, false).unwrap(), ResidentWeights(0));
        assert_ne!(cost.whole.resident, cost.half[0].resident);
        assert_eq!(cost.whole.staging, 0);
    }

    #[test]
    fn qwen_serial_target_and_draft_charge_mutable_scratch_once() {
        use crate::plan::testing::*;
        let dir = tempfile::tempdir().unwrap();
        let mut config = qwen4_config(1);
        config["text_config"]["mtp_num_hidden_layers"] = 1.into();
        let (mut tensors, metadata) = qwen4_exl3(2, 4);
        for tensor in &mut tensors {
            tensor.0 = tensor.0.replace("model.language_model.layers.1.", "mtp.layers.0.");
        }
        let metadata: serde_json::Value = serde_json::from_str(&serde_json::to_string(&metadata).unwrap()
            .replace("model.language_model.layers.1.", "mtp.layers.0.")).unwrap();
        write_snapshot(dir.path(), &config, &tensors, None);
        write_quantize_config(dir.path(), &metadata);
        write_qwen4_exl3_capacities(dir.path(), "45");
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), crate::FAMILIES).unwrap();
        let mut experts = QwenExperts::read(&catalog, &dir.path().join("lib/libcuteafd_native.so"), 1, 1, AttentionPlacement::Layers, 4096).unwrap();
        let original = experts.candidates[1].workspace.iter().filter(|owner| owner.view.is_none())
            .map(|owner| owner.bytes).sum::<u64>();
        let (draft, fixed) = experts.serial_draft(&catalog, 3).unwrap();
        let regions = vec![("Dspark { stage: 0 }.0".to_string(), draft.view("Dspark { stage: 0 }.0").unwrap().bytes())];
        assert_eq!(draft.id(), cuteafd_loader_placement::serving_capacity::expert_weight_arena_id("exl3", 3, &regions).unwrap());
        assert_eq!(draft.views().len(), 1);
        assert!(draft.view("Dspark { stage: 0 }.0").is_some());
        for candidate in &experts.candidates {
            assert!(!candidate.workspace.iter().any(|owner| owner.id.contains(".shared.") || owner.id.ends_with(".output")));
        }
        let private = experts.candidates[1].workspace.iter().filter(|owner| owner.view.is_none())
            .map(|owner| owner.bytes).sum::<u64>();
        let shared = fixed.iter().filter(|owner| owner.group.starts_with("serial EXL3")).map(|owner| owner.bytes).sum::<u64>();
        let draft_private = fixed.iter().filter(|owner| owner.group.starts_with("MTP EXL3")).map(|owner| owner.bytes).sum::<u64>();
        assert_eq!(shared + private, original);
        assert_eq!(private, draft_private);
        assert!(shared > private, "large mutable scratch is owned once, not per weight set");
    }

    /// A real fixture checkpoint (the loader's own source tensors) and its dual
    /// arenas at the fixed cut: tests charge the layouts the loader allocates.
    fn dual_fixture(cfg_json: &serde_json::Value, mtp: bool)
        -> (tempfile::TempDir, Vec<(usize, cuteafd_loader_placement::serving_capacity::WeightArenaLayout)>) {
        use crate::{families::qwen4::resident::Qwen4Representation, families::qwen4::weight_layout::dual_arenas};
        let dir = tempfile::tempdir().unwrap();
        let cfg = Qwen4Config::from_hf(cfg_json).unwrap();
        let mut tensors = crate::plan::testing::qwen4_coordinator(cfg_json, mtp);
        for &layer in &cfg.ple_layers {
            tensors.push(crate::plan::testing::t(format!("model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_0.weight"),
                "BF16", &[100, 160]));
        }
        crate::plan::testing::write_snapshot(dir.path(), cfg_json, &tensors, None);
        let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open(dir.path()).unwrap();
        let arenas = dual_arenas(&checkpoint, &cfg, &dual_owners(cfg.layers), mtp,
            Qwen4Representation::default(), 0).unwrap();
        (dir, arenas)
    }

    fn hybrid_fixture(gpus: usize, layers: usize) -> QwenExperts {
        QwenExperts { layers: (0..layers).collect(), destinations: (0..gpus as u8).collect(),
            candidates: (0..=layers).map(|count| ExpertCandidate {
                layers: (0..count).collect(),
                arenas: if count == 0 { vec![] } else { (0..gpus).map(|rank| (rank,
                    cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(format!("qwen.test.experts.{rank}"),
                        (0..count).map(|layer| (layer.to_string(), 1usize << 30))).unwrap())).collect() },
                workspace: if count == 0 && gpus == 2 { QwenExperts::terminal_owners() } else { vec![] },
                backend_bytes: vec![count as u64 * (1 << 30); gpus],
            }).collect() }
    }

    #[test]
    fn qwen_hybrid_tp2_candidates_charge_peer_diagnostics_once() {
        use crate::{plan::testing::qwen4_config, plan::testing::qwen4_exl3, plan::testing::write_snapshot, plan::testing::write_quantize_config};
        let dir = tempfile::tempdir().unwrap();
        let (tensors, metadata) = qwen4_exl3(1, 4);
        write_snapshot(dir.path(), &qwen4_config(1), &tensors, None);
        write_quantize_config(dir.path(), &metadata);
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), crate::FAMILIES).unwrap();
        let experts = QwenExperts::headers(&catalog, 1, 2, AttentionPlacement::Layers, 64).unwrap();
        let enabled = cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics();
        for (count, candidate) in experts.candidates.iter().enumerate() {
            let diagnostics = candidate.workspace.iter().filter(|owner|
                owner.group == "expert peer diagnostics").collect::<Vec<_>>();
            assert_eq!(diagnostics.len(), if enabled && count > 0 { 2 } else { 0 });
            for (rank, owner) in diagnostics.iter().enumerate() {
                assert_eq!(owner.location, Location::coordinator(rank as u8));
                assert_eq!(owner.bytes, 256);
            }
            if count == 0 {
                assert_eq!(candidate.workspace.len(), if enabled { 8 } else { 6 });
            }
        }
    }

    /// The head split's experts charge the route link its `Pair` allocates, without the layer split's row transport;
    /// a plan without installed packages charges the same exchange as one with them.
    #[test]
    fn expert_exchange_follows_the_placement_and_the_prefill_rows() {
        use crate::{plan::testing::qwen4_config, plan::testing::qwen4_exl3, plan::testing::write_snapshot, plan::testing::write_quantize_config};
        let dir = tempfile::tempdir().unwrap();
        let (tensors, metadata) = qwen4_exl3(1, 4);
        write_snapshot(dir.path(), &qwen4_config(1), &tensors, None);
        write_quantize_config(dir.path(), &metadata);
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), crate::FAMILIES).unwrap();
        let lib = dir.path().join("lib/libcuteafd_native.so");
        for (package, width) in dual_packages(&catalog, &lib).unwrap().into_iter().zip([384, 256]) {
            for capacity in cuteafd_core::expert_geometry::EXL3_CAPACITIES {
                let path = package.join(format!("m{capacity}"));
                std::fs::create_dir_all(&path).unwrap();
                std::fs::write(path.join("v41_exl3.json"), serde_json::json!({"hidden": 2560, "intermediate": width, "experts": 512,
                    "top_k": 10, "capacity": capacity, "decode_capacity": true, "output_dtype": "fp32",
                    "tile": [64, 128, 64, 128], "trellis_lut": {"bytes": 32}, "buffers": {"scratch": {"allocation": "scratch",
                        "bytes": u64::from(capacity) * width, "dtype": "f16", "zero_on_create": false}}}).to_string()).unwrap();
            }
        }
        // The head split puts the wider half on GPU 1, the layer split on GPU 0: package, arena and cost alike.
        // `read` checks each GPU's package width against its half.
        for (attention, widths) in [(AttentionPlacement::Heads, [256, 384]), (AttentionPlacement::Layers, [384, 256])] {
            let cost = dual_expert_costs(&catalog, 1, attention).unwrap()[0].unwrap();
            let experts = QwenExperts::read(&catalog, &lib, 1, 2, attention, 64).unwrap();
            for (gpu, width) in widths.into_iter().enumerate() {
                let half = expert_half(attention, gpu);
                let residency = catalog.exl3().unwrap().residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(0), 2, half).unwrap();
                assert_eq!(residency.intermediate, width, "{attention:?}, GPU {gpu}");
                let bytes = residency.device_arena_layout().unwrap().1;
                let (owner, arena) = &experts.candidates[1].arenas[gpu];
                let name = format!("BackboneTp2 {{ layer: 0, rank: {half} }}.0");
                assert_eq!((*owner, arena.views().len(), arena.view(&name).unwrap().bytes()), (gpu, 1, bytes));
                assert_eq!(cost.half[gpu].resident, bytes as u64);
            }
        }
        let exchange = |experts: QwenExperts| [0u8, 1].map(|gpu| experts.candidates[1].workspace.iter()
            .filter(|owner| owner.category == Category::Transport && owner.location == Location::coordinator(gpu))
            .map(|owner| owner.bytes).collect::<Vec<_>>());
        for rows in [64, 2752, 4096] {
            for attention in [AttentionPlacement::Heads, AttentionPlacement::Layers] {
                let installed = exchange(QwenExperts::read(&catalog, &lib, 1, 2, attention, rows).unwrap());
                assert_eq!(exchange(QwenExperts::headers(&catalog, 1, 2, attention, rows).unwrap()), installed, "{attention:?}, {rows} rows");
                let bytes = installed[0].iter().sum::<u64>();
                if attention == AttentionPlacement::Heads {
                    assert_eq!(installed, [0; 2].map(|_: i32| crate::families::qwen4::head_split::route_requests(10, rows as usize)));
                } else { assert!(bytes > rows * 2560 * 8, "two receive slots of FP32 rows"); }
            }
        }
    }

    #[test]
    fn qwen_hybrid_dual_pins_route_exact_prefixes_and_zero_keeps_only_terminal() {
        let config = crate::plan::testing::qwen4_config(4);
        let cfg = Qwen4Config::from_hf(&config).unwrap();
        let (_dir, arenas) = dual_fixture(&config, false);
        let costs = vec![Some(tp2_cost()); 4];
        let extra = vec![vec![]; 4];
        for count in 0..=4 {
            let inputs = QwenDualInputs { attention: cuteafd_loader_placement::placement::AttentionPlacement::Layers, decode_graphs: true, target_pool: None, experts: Some(hybrid_fixture(2, 4)),
                blas_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::Native,
                resident_weight_limit: None, context: cuteafd_loader_placement::placement::planner::Context::pinned(131072),
                admission: QwenAdmissionInputs { prefill_shape: None, cfg: &cfg, layers: 4, mtp: false,
                    kv_format: GqaRowServingLayout::Bf16, manifest: None, prefill_rows: 4096, slots: 8,
                    mark_bytes: 0, ple: None, future_expert_bytes: 0, headroom: 0, decode_rows: 64 },
                owner_manifests: [None; 2],
                gpus: [GpuBudget { capacity_bytes: 96 << 30, reserve_bytes: 0,
                    baseline: Baseline::Measured { free_bytes: 96 << 30 } }; 2],
                arenas: &arenas, layer_experts: &costs, layer_extra: &extra, fixed: vec![],
                tp2_workspace: [0; 2], pending_code_bytes: [0; 2], mark_slots: 18,
                max_context: 131072, requested_pool: Some(131072), spark_ranks: 4,
                onboard: Onboard::Layers(count), host: QwenHost::ample(&cfg, 2, 4096).unwrap(),
                encoders: Default::default() };
            let (placement, solved) = dual_admitted(&inputs).unwrap();
            assert_eq!(placement.onboard_layers, count);
            assert_eq!(solved.decisions.onboard_layers, vec![(0..count).collect::<Vec<_>>(); 2]);
            assert_eq!(placement.layers.iter().map(|layer| layer.experts).collect::<Vec<_>>(),
                (0..4).map(|layer| if layer < count { ExpertHome::RtxTp2 } else { ExpertHome::Spark }).collect::<Vec<_>>());
            let intakes = solved.facts.allocations.iter().filter(|allocation| allocation.group == "Spark intake planes").collect::<Vec<_>>();
            assert_eq!(intakes.len(), 1, "one link/endpoint, regardless of attention owner count");
            assert_eq!(intakes[0].location, Location::coordinator(0));
            let terminal = solved.facts.allocations.iter().filter(|allocation|
                allocation.group == "Qwen terminal exchange").collect::<Vec<_>>();
            if count == 0 {
                assert!(placement.tp2.is_none());
                assert_eq!(terminal.len(), QwenExperts::terminal_owners().len());
                assert_eq!(terminal.iter().map(|owner| owner.bytes).sum::<u64>(),
                    QwenExperts::terminal_owners().len() as u64 * 256);
                assert!(!solved.facts.allocations.iter().any(|allocation| allocation.id.starts_with("qwen.test.experts")));
            } else {
                assert_eq!(placement.tp2.unwrap().layers, count);
                assert!(terminal.is_empty());
            }
        }
    }

    #[test]
    fn qwen_hybrid_single_auto_is_pool_first_and_explicit_pins_refuse() {
        let cfg = Qwen4Config::from_hf(&crate::plan::testing::qwen4_config(4)).unwrap();
        let mut inputs = single_inputs(&cfg, Baseline::Measured { free_bytes: 96 << 30 },
            4, Some(131072), ResidentWeights(0), None);
        inputs.experts = Some(hybrid_fixture(1, 4));
        let target = placement(&inputs).unwrap();
        assert_eq!(target.onboard_layers, 4);
        inputs.capacity_bytes = target.items[0].iter().map(|item| item.bytes).sum::<u64>() - (1 << 29);
        inputs.baseline = Baseline::Measured { free_bytes: inputs.capacity_bytes };
        let smaller = placement(&inputs).unwrap();
        assert_eq!(smaller.pool_tokens, target.pool_tokens);
        assert!(smaller.onboard_layers < target.onboard_layers);
        inputs.onboard = Onboard::Layers(4);
        assert!(placement(&inputs).is_err());
        inputs.onboard = Onboard::Layers(0);
        assert_eq!(placement(&inputs).unwrap().onboard_layers, 0);
        inputs.spark_ranks = 0;
        assert!(placement(&inputs).is_err());
    }

    #[test]
    fn qwen_dual_arenas_charge_backing_and_one_tail_and_refuse_foreign_layouts() {
        let config = crate::plan::testing::qwen4_config(4);
        for mtp in [false, true] {
            let mut config = config.clone();
            config["text_config"]["mtp_num_hidden_layers"] = serde_json::json!(usize::from(mtp));
            let (_dir, arenas) = dual_fixture(&config, mtp);
            let owners = dual_owners(4);
            check_dual_arenas(&arenas, &owners, mtp).unwrap();
            assert_eq!(arenas.len(), 2 + usize::from(mtp));
            for (rank, layout) in &arenas {
                let components = weight_arena_components(layout, Location::coordinator(*rank as u8),
                    PlanLifetime::RESIDENT, 64, if layout.id().contains("/mtp/") { cuteafd_core::memory_layout::MemoryKind::DrafterWeights } else { cuteafd_core::memory_layout::MemoryKind::Weights }).unwrap();
                // Root B (payload + padding, never the payload alone), its claim, one tail.
                let ComponentKind::Allocation { template, .. } = &components[0].kind else { panic!("root") };
                assert_eq!((template.id.as_str(), template.bytes), (layout.id(), layout.bytes() as u64));
                assert_eq!(template.category, if layout.id().contains("/mtp/") {
                    cuteafd_core::memory_layout::MemoryKind::DrafterWeights.category()
                } else { Category::Weights });
                assert_eq!(template.bytes, (layout.payload_bytes() + layout.padding_bytes()) as u64);
                let ComponentKind::AllocationGranularity(tail) = &components[2].kind else { panic!("tail") };
                assert_eq!(tail.requests(), [layout.bytes() as u64]);
            }
            // The MTP arena and the head live on the entry rank only.
            assert!(arenas.iter().filter(|(_, l)| l.id().contains("/mtp/")).all(|(r, _)| *r == 0));
            assert!(arenas.iter().any(|(r, l)| *r == 0 && l.view("lm_head.weight").is_some()));
            // Refusals: a missing target, a layer on the wrong owner, or a stale MTP choice.
            assert!(check_dual_arenas(&arenas[..1], &owners, mtp).is_err());
            assert!(check_dual_arenas(&arenas, &[1, 1, 0, 0], mtp).is_err());
            assert!(check_dual_arenas(&arenas, &owners, !mtp).is_err());
        }
    }

    #[test]
    fn qwen_dual_ple_demands_do_not_double_charge_arena_scale() {
        use crate::families::qwen4::resident::Qwen4CheckpointResident;
        let mut cfg = Qwen4Config::from_hf(&crate::plan::testing::qwen4_config(4)).unwrap();
        cfg.ple_layers = vec![1];
        let resident = Qwen4CheckpointResident { ple_table_bytes: 123_456, ..Default::default() };
        let demands = dual_ple_demands(&cfg, 4, &resident).unwrap();
        assert!(demands.iter().enumerate().all(|(layer, extra)| layer == 1 || extra.is_empty()));
        assert!(demands.iter().all(Vec::is_empty));
        assert!(dual_ple_demands(&cfg, 1, &resident).unwrap()[0].is_empty());
        assert!(dual_ple_demands(&cfg, 4, &Qwen4CheckpointResident::default()).is_err());
        let resident = Qwen4CheckpointResident { ple_table_bytes: u64::MAX, ..Default::default() };
        assert!(dual_ple_demands(&cfg, 4, &resident).unwrap().iter().all(Vec::is_empty));
    }
    /// A fixture TP2 cost with no resident halves: these tests price the
    /// planner's own owners, not checkpoint bytes.
    fn tp2_cost() -> ExpertCost {
        let zero = Bytes2 { resident: 0, staging: 0 };
        ExpertCost { whole: zero, half: [zero, zero], tp2: true, whole_supported: true, spark_ok: true }
    }

    #[test]
    fn qwen_dual_place_scale_follows_the_balanced_cut_and_hops_are_charged() {
        let mut config = crate::plan::testing::qwen4_config(4);
        config["text_config"]["ple_layer_ids"] = serde_json::json!([2]);
        config["text_config"]["ple_embed_dim"] = serde_json::json!(2560);
        let cfg = Qwen4Config::from_hf(&config).unwrap();
        assert_eq!((cfg.ple_layers.as_slice(), cfg.ple_dim), (&[1usize][..], 2560));
        let (_dir, arenas) = dual_fixture(&config, false);
        let resident = crate::families::qwen4::resident::Qwen4CheckpointResident {
            ple_table_bytes: 1 << 30, ..Default::default() };
        let extra = dual_ple_demands(&cfg, 4, &resident).unwrap();
        let experts = vec![Some(tp2_cost()); 4];
        let gib = 1u64 << 30;
        let inputs = QwenDualInputs { attention: cuteafd_loader_placement::placement::AttentionPlacement::Layers, decode_graphs: true, target_pool: None,
        experts: None,            blas_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::Native, resident_weight_limit: None, context: cuteafd_loader_placement::placement::planner::Context::pinned(131_072),
            admission: QwenAdmissionInputs { prefill_shape: None, cfg: &cfg, layers: 4, mtp: false,
                kv_format: GqaRowServingLayout::Bf16, manifest: None, prefill_rows: 4096, slots: 16,
                mark_bytes: 0,  ple: None, future_expert_bytes: 0, headroom: 0, decode_rows: 64 },
            owner_manifests: [None; 2],
            gpus: [GpuBudget { capacity_bytes: 96 * gib, reserve_bytes: 0,
                baseline: Baseline::Measured { free_bytes: 96 * gib } }; 2],
            arenas: &arenas, layer_experts: &experts, layer_extra: &extra,
            fixed: Vec::new(), tp2_workspace: [0; 2], pending_code_bytes: [0; 2], mark_slots: 18,
            max_context: 131072, requested_pool: Some(2 << 20), spark_ranks: 0, onboard: Onboard::Auto,
            host: QwenHost::ample(&cfg, 2, 4096).unwrap(), encoders: Default::default(),
        };
        let placement = dual_placement(&inputs).unwrap();
        assert_eq!(placement.pool_tokens, 2 << 20);
        assert!(placement.movables.is_empty());
        assert_eq!(dual_cut(4), 2);
        // The PLE scale is an owner-local fact: it moves with the cutover the
        // family states, never a second search or a replicated copy.
        assert_eq!(placement.layers.iter().take_while(|layer|
            layer.mode == LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner }).count(), 2);
        for (gpu, scales) in [(0, Vec::<u64>::new()), (1, Vec::new())] {
            assert_eq!(placement.items[gpu].iter().filter(|item| item.category == Category::Tables)
                .map(|item| item.bytes).collect::<Vec<_>>(), scales);
        }
        for rank in 0..2 {
            let controls = placement.items[rank].iter().filter(|item| item.group == "residual hop control")
                .collect::<Vec<_>>();
            assert_eq!(controls.len(), 1);
            assert_eq!(controls[0].bytes, 256);
        }
        // Both charged hops are receive slots the executor allocates.
        let row = cfg.hc_width() as u64 * 2;
        for gpu in 0..2 {
            assert_eq!(placement.items[gpu].iter().filter(|item| item.group == "residual hops")
                .map(|item| item.bytes).sum::<u64>(), 4096 * row);
        }
    }
    #[test]
    fn qwen_dual_projection_staging_preserves_bf16_and_host_head_defaults() {
        use crate::families::qwen4::resident::Qwen4Representation;
        use cuteafd_loader_placement::shared::dense_read::STEP_BYTES;
        for fp8_head in [false, true] {
            assert!(dual_projection_load_staging(Qwen4Representation { fp8_projections: false, fp8_head }).is_empty());
            let demands = dual_projection_load_staging(Qwen4Representation { fp8_projections: true, fp8_head });
            assert_eq!(demands.len(), 2);
            for (gpu, demand) in demands.iter().enumerate() {
                // The one STEP_BYTES device scratch each GPU allocates for RowQuant.
                assert_eq!((demand.gpu, demand.bytes), (gpu as u8, STEP_BYTES as u64));
                assert_eq!((demand.category, demand.basis), (Category::Staging, Basis::Exact));
                assert_eq!(demand.group, "FP8 projection load staging");
            }
        }
        // Each staged step is bounded at STEP_BYTES, so the largest real
        // projection row window never needs more than that scratch.
        let cfg = Qwen4Config::from_hf(&crate::plan::testing::qwen4_config(48)).unwrap();
        let rows = crate::families::qwen4::resident::resident_bytes(&cfg, 48, true,
            Qwen4Representation { fp8_projections: true, fp8_head: true }).max_device_staging;
        assert!(rows > STEP_BYTES, "fixture projection exceeds one step and must be windowed");
    }

    #[test]
    fn qwen_tp2_transport_matches_owner_buffers_and_abi() -> anyhow::Result<()> {
        for wire in [false, true] {
            for rows in [1, 3, 64, 4096] {
                let p = cuteafd_loader_placement::serving_capacity::OwnerTp2Rows::new(2560, 10, rows, wire)?;
                let align = |bytes: u64| bytes.div_ceil(16) * 16;
                let payload = align(rows * if wire { 2640 } else { 5120 }) + 2 * align(rows * 40);
                assert_eq!(p.bytes, payload);
                assert_eq!(p.partial_bytes, rows * 2560 * if wire { 4 } else { 2 });
                assert_eq!(p.reduction_bytes, rows * 5120);
                assert_eq!(p.exchange_slot_bytes, align(payload.max(p.partial_bytes)));
                let demands = p.demands()?;
                assert_eq!(demands.len(), 10);
                for rank in 0..2 {
                    let rank_bytes = demands.iter().filter(|d| d.gpu == rank).map(|d| d.bytes).sum::<u64>();
                    assert_eq!(rank_bytes, payload + 2 * p.exchange_slot_bytes.max(256) + rows * 5120 + 512);
                }
            }
        }
        let tiny = cuteafd_loader_placement::serving_capacity::OwnerTp2Rows::new(32, 1, 1, true)?;
        assert_eq!(tiny.demands()?.iter().filter(|d| d.group == "expert receive")
            .map(|d| d.bytes).collect::<Vec<_>>(), vec![512, 512]);
        for (hidden, topk, rows, wire) in [(0, 10, 64, false), (2560, 0, 64, false),
            (2560, 10, 0, true), (2561, 10, 64, true), (u64::MAX, 10, 64, false)] {
            assert!(cuteafd_loader_placement::serving_capacity::OwnerTp2Rows::new(hidden, topk, rows, wire).is_err());
        }
        Ok(())
    }

    #[test]
    fn qwen_tp2_costs_use_exact_header_storage() {
        use crate::{plan::testing::qwen4_config, plan::testing::qwen4_exl3, plan::testing::nvfp4, plan::testing::write_snapshot};
        let dir = tempfile::tempdir().unwrap();
        let config = qwen4_config(1);
        let (tensors, manifest) = qwen4_exl3(1, 4);
        write_snapshot(dir.path(), &config, &tensors, None);
        crate::plan::testing::write_quantize_config(dir.path(), &manifest);
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), crate::FAMILIES).unwrap();
        let costs = dual_expert_costs(&catalog, 1, AttentionPlacement::Layers).unwrap();
        let cost = costs[0].unwrap();
        assert!(cost.half[0].resident > cost.half[1].resident);
        for rank in 0..2 {
            let residency = catalog.exl3().unwrap().residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(0), 2, rank).unwrap();
            assert_eq!(cost.half[rank].resident, residency.device_arena_layout().unwrap().1 as u64);
            assert_eq!(cost.half[rank].staging, 0);
        }
        let packages = [dir.path().join("rtx-tp2-rank0"), dir.path().join("rtx-tp2-rank1")];
        for (rank, width) in [384, 256].into_iter().enumerate() {
            for capacity in [1, 16, 80] {
                let path = packages[rank].join(format!("m{capacity}"));
                std::fs::create_dir_all(&path).unwrap();
                let manifest = serde_json::json!({"hidden": 2560, "intermediate": width, "experts": 512,
                    "top_k": 10, "capacity": capacity, "output_dtype": "fp32", "tile": [64, 128, 64, 128], "trellis_lut": {"bytes": 32},
                    "buffers": {"scratch": {"allocation": "scratch", "bytes": capacity * width,
                        "dtype": "f16", "zero_on_create": false},
                        "state": {"allocation": "state", "bytes": 16, "zero_on_create": true}}});
                std::fs::write(path.join("v41_exl3.json"), serde_json::to_vec(&manifest).unwrap()).unwrap();
            }
        }
        assert_eq!(dual_expert_workspace(&catalog, packages.each_ref().map(|p| p.as_path()), 16).unwrap(),
            [80 * 384 + 3 * (32 + 16) + 80 * 2560 * 2 + 16 * 2560 * 4,
             80 * 256 + 3 * (32 + 16) + 80 * 2560 * 2 + 16 * 2560 * 4]);
        assert!(dual_expert_workspace(&catalog, [packages[1].as_path(), packages[0].as_path()], 16).is_err());
        assert_eq!(dual_expert_workspace(&catalog, packages.each_ref().map(|p| p.as_path()), 17).unwrap(),
            [80 * 384 + 3 * (32 + 16) + 80 * 2560 * 2 + 17 * 2560 * 4,
             80 * 256 + 3 * (32 + 16) + 80 * 2560 * 2 + 17 * 2560 * 4]);
        assert!(dual_expert_workspace(&catalog, packages.each_ref().map(|p| p.as_path()), 81).is_err());
        assert!(dual_expert_workspace(&catalog, packages.each_ref().map(|p| p.as_path()), 4097).is_err());
        std::fs::remove_file(packages[1].join("m80/v41_exl3.json")).unwrap();
        assert!(dual_expert_workspace(&catalog, packages.each_ref().map(|p| p.as_path()), 16).is_err());
        let mut config = config;
        config["quantization_config"] = serde_json::json!({"quant_method": "modelopt", "quant_algo": "NVFP4",
            "config_groups": {"group_0": {"weights": {"num_bits": 4, "type": "float", "group_size": 16}}}});
        let mut tensors = Vec::new();
        for expert in 0..512 {
            for (projection, n, k) in [("gate_proj", 640, 2560), ("up_proj", 640, 2560), ("down_proj", 2560, 640)] {
                tensors.extend(nvfp4(&format!("model.language_model.layers.0.mlp.experts.{expert}.{projection}"), n, k));
            }
        }
        // New directory avoids the EXL3 side-file cross-check from the first fixture.
        let dir = tempfile::tempdir().unwrap();
        write_snapshot(dir.path(), &config, &tensors, None);
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), crate::FAMILIES).unwrap();
        let cost = dual_expert_costs(&catalog, 1, AttentionPlacement::Layers).unwrap()[0].unwrap();
        // Three projection value+scale grids, plus alpha and input scale per expert.
        for (rank, width) in [384_u64, 256].into_iter().enumerate() {
            assert_eq!(cost.half[rank], Bytes2 { resident: 512 * (3 * width * 2560 * 9 / 16 + 3 * 8), staging: 0 });
        }
        assert_eq!(cost.whole.resident, 512 * (3 * 640 * 2560 * 9 / 16 + 3 * 8));
        let package = |width, scratch| serde_json::json!({"tp": 2, "hidden": 2560, "slice": width,
            "intermediate": 640, "experts": 512, "top_k": 10, "input": "bf16", "weights": "nvfp4a4",
            "abi_version":7,"projection":"bf16","activation":"silu_bf16_product","swiglu_limit":0.0,"swiglu_alpha":1.0,"swiglu_beta":0.0,"capacities": [{"capacity": 1, "scratch_bytes": 128}, {"capacity": 16, "scratch_bytes": scratch}]});
        let mut manifest = serde_json::json!({"layouts": {"tp2-w384": package(384, 1000),
            "tp2-w256": package(256, 2000)}});
        let save = |value: &serde_json::Value| std::fs::write(dir.path().join("manifest.json"),
            serde_json::to_vec(value).unwrap()).unwrap();
        save(&manifest);
        let packages = [dir.path().join("tp2-w384"), dir.path().join("tp2-w256")];
        let paths = packages.each_ref().map(|p| p.as_path());
        assert_eq!(dual_expert_workspace(&catalog, paths, 9).unwrap(), [1000 + 9 * 2560 * 2, 2000 + 9 * 2560 * 2]);
        assert_eq!(dual_expert_workspace(&catalog, paths, 1).unwrap(), [256 + 2560 * 2; 2]);
        assert!(dual_expert_workspace(&catalog, [paths[1], paths[0]], 9).is_err());
        assert!(dual_expert_workspace(&catalog, paths, 17).is_err());
        assert!(dual_expert_workspace(&catalog, paths, 0).is_err());
        manifest["layouts"]["tp2-w256"]["input"] = serde_json::json!("wire");
        save(&manifest);
        assert!(dual_expert_workspace(&catalog, paths, 9).is_err());

        config["text_config"]["mtp_num_hidden_layers"] = 1.into();
        for expert in 0..512 {
            for (projection, n, k) in [("gate_proj", 640, 2560), ("up_proj", 640, 2560), ("down_proj", 2560, 640)] {
                tensors.extend(nvfp4(&format!("mtp.layers.0.mlp.experts.{expert}.{projection}"), n, k));
            }
        }
        let draft_dir = tempfile::tempdir().unwrap();
        write_snapshot(draft_dir.path(), &config, &tensors, None);
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(draft_dir.path(), crate::FAMILIES).unwrap();
        let lib = draft_dir.path().join("lib/libcuteafd_native.so");
        let root = lib.parent().unwrap().join("fp8/fp8-qwen4-nvfp4a4");
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("manifest.json");
        let mut draft_manifest = serde_json::json!({"layouts": {"tp1": package(640, 1000)}});
        draft_manifest["layouts"]["tp1"]["tp"] = 1.into();
        let save_draft = |value: &serde_json::Value| std::fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
        save_draft(&draft_manifest);
        let demand = dual_draft_demands(&catalog, &lib, 9).unwrap();
        assert_eq!(demand[0].bytes, cost.whole.resident);
        assert_eq!(demand[1].bytes, 1000);
        assert!(dual_draft_demands(&catalog, &lib, 0).is_err());
        assert!(dual_draft_demands(&catalog, &lib, 17).is_err());
        for (key, invalid) in [("tp", serde_json::json!(2)), ("slice", serde_json::json!(384)),
            ("input", serde_json::json!("wire")), ("weights", serde_json::json!("fp8"))] {
            let mut wrong = draft_manifest.clone();
            wrong["layouts"]["tp1"][key] = invalid;
            save_draft(&wrong);
            assert!(dual_draft_demands(&catalog, &lib, 9).is_err(), "invalid {key}");
        }
    }

    #[test]
    #[ignore = "requires a sealed FlashNext role with 66 exact and 28 live exports"]
    fn sealed_flash_coordinator_prices_only_the_selected_modules() -> anyhow::Result<()> {
        use crate::{families::qwen4::select_record_manifest, families::qwen4::selected_program};
        use cuteafd_loader_placement::placement::ProgramSet;
        use cuteafd_core::{coordinator_programs::AttentionReductionPlan, GqaRowServingLayout, PhysicalKvLayout};
        let manifest = std::env::var("CUTEAFD_QWEN4_FLASH_TEST_MANIFEST")?;
        let full: serde_json::Value = serde_json::from_slice(&std::fs::read(manifest)?)?;
        let role = ProgramSet::from_manifest(&full, &["qwen4"]);
        assert_eq!(role.names.len(), 94);
        assert_eq!(role.names.iter().filter(|n| n.ends_with("_live")).count(), 28);
        let plan = AttentionReductionPlan::new(64, Some(3), None)?;
        for &layout in GqaRowServingLayout::ALL {
            for live in [false, true] {
                let loaded: Vec<_> = role.names.iter().filter(|n| selected_program(n, layout, live)).collect();
                let count = match (live, layout) {
                    (false, _) => 50,
                    (true, GqaRowServingLayout::Fp8 | GqaRowServingLayout::Bf16) => 75,
                    (true, _) => 72,
                };
                assert_eq!(loaded.len(), count);
                for format in ["fp8", "bf16"] {
                    for phase in ["", "_decode"] {
                        let base = format!("qwen4_ple_{format}{phase}");
                        assert!(loaded.contains(&&base));
                        assert_eq!(loaded.contains(&&format!("{base}_live")), live);
                    }
                }
                let mut single = full.clone();
                select_record_manifest(&mut single, layout, live);
                let dual = dual_program_manifests(&full, [188, 188], plan, layout, live)?;
                for owner in [&single, &dual[0], &dual[1]] {
                    let charged = ProgramSet::from_manifest(owner, &["qwen4"]);
                    assert_eq!(charged.names.iter().collect::<Vec<_>>(), loaded);
                    assert_eq!(charged.module_bytes(), if live { 42 << 20 } else { 40 << 20 });
                }
            }
        }
        Ok(())
    }

    #[test]
    fn mixed_record_manifest_retains_exact_selected_names_on_both_owners() {
        use crate::{families::qwen4::kv_record_program, families::qwen4::select_record_manifest, families::qwen4::selected_program};
        use cuteafd_core::GqaRowServingLayout::*;
        let cases = [(Bf16, ""), (Fp8, "_kv_fp8"), (I8, "_kv_i8"),
            (I8I4, "_kv_i8_i4"), (I4, "_kv_i4")];
        let mut entries = vec![serde_json::json!({"name":"qwen4_shared"}),
            serde_json::json!({"name":"inkling_global_attn_post_kv_i8"}),
            serde_json::json!({"name":"qwen4_ple_bf16_decode"}), serde_json::json!({"name":"qwen4_ple_fp8_decode"})];
        for (index, (layout, suffix)) in cases.iter().enumerate() {
            let writer = format!("qwen4_attn_post_c{suffix}");
            assert_eq!(kv_record_program(&writer), Some(*layout));
            entries.push(serde_json::json!({"name":writer}));
            for rows in [64, 128, 4096] {
                let reader = format!("qwen4_sparse_gqa{suffix}_m{rows}");
                assert_eq!(kv_record_program(&reader), Some(*layout));
                entries.push(serde_json::json!({"name":reader,
                    "card_plans":[
                        {"sm_count":170,"scratch_bytes_at_capacity":{"scratch":(index+1)*4096},"geometry":{}},
                        {"sm_count":188,"scratch_bytes_at_capacity":{"scratch":(index+1)*1024},"geometry":{}}
                    ]}));
            }
        }
        let full = serde_json::json!({"programs":entries});
        let names = |manifest: &serde_json::Value| manifest["programs"].as_array().unwrap().iter()
            .map(|entry| entry["name"].as_str().unwrap().to_owned()).collect::<Vec<_>>();
        let plan = cuteafd_core::coordinator_programs::AttentionReductionPlan::new(64, None, None).unwrap();
        for (index, (layout, suffix)) in cases.into_iter().enumerate() {
            let expected_names = ["qwen4_shared".into(), "inkling_global_attn_post_kv_i8".into(),
                "qwen4_ple_bf16_decode".into(), "qwen4_ple_fp8_decode".into(),
                format!("qwen4_attn_post_c{suffix}"),format!("qwen4_sparse_gqa{suffix}_m64"),
                format!("qwen4_sparse_gqa{suffix}_m128"),format!("qwen4_sparse_gqa{suffix}_m4096")];
            let mut single = full.clone();
            select_record_manifest(&mut single, layout, false);
            assert_eq!(names(&single), expected_names);
            assert_eq!(names(&full).into_iter().filter(|name| selected_program(name, layout, false)).collect::<Vec<_>>(),
                expected_names.iter().filter(|name| name.starts_with("qwen4_")).cloned().collect::<Vec<_>>());
            let owners = dual_program_manifests(&full, [170,188], plan, layout, false).unwrap();
            for (rank, owner) in owners.iter().enumerate() {
                assert_eq!(names(owner), expected_names);
                assert_eq!(crate::serving_capacity::qwen_graphs::qwen_step_scratch(owner, true, false, layout).0,
                    ((index+1) * if rank == 0 { 4096 } else { 1024 }) as u64);
            }
        }
        assert!(kv_record_program("qwen4_sparse_gqa_kv_i4_m256").is_none());
        assert!(selected_program("qwen4_new_program", Fp8, false)); // geometry validation fails closed
    }

    #[test]
    fn dual_card_scratch_selects_each_owner_and_diagnostics_are_opt_in() {
        let manifest = serde_json::json!({"programs": [{"name": "qwen4_sparse_gqa_kv_fp8_m64",
            "card_plans": [
                {"sm_count": 170, "scratch_bytes_at_capacity": {"scratch": 8192}, "geometry": {}},
                {"sm_count": 188, "scratch_bytes_at_capacity": {"scratch": 1024}, "geometry": {}}
            ]}]});
        let plan = cuteafd_core::coordinator_programs::AttentionReductionPlan::new(64, None, None).unwrap();
        for sms in [[170, 188], [188, 170]] {
            let owners = dual_program_manifests(&manifest, sms, plan, GqaRowServingLayout::Fp8, false).unwrap();
            for rank in 0..2 {
                assert_eq!(crate::serving_capacity::qwen_graphs::qwen_step_scratch(
                    &owners[rank], true, false, GqaRowServingLayout::Fp8).0,
                    if sms[rank] == 170 { 8192 } else { 1024 });
            }
        }
        // Malformed card metadata is a catalog error even on an unselected integer KV record.
        let mut malformed = manifest.clone();
        malformed["programs"].as_array_mut().unwrap().push(serde_json::json!({
            "name": "qwen4_sparse_gqa_kv_i4_m64", "card_plans": null
        }));
        assert!(dual_program_manifests(&malformed, [170, 188], plan, GqaRowServingLayout::Fp8, false)
            .unwrap_err().to_string().contains("qwen4_sparse_gqa_kv_i4_m64"));
        assert!(dual_peer_diagnostics(false).is_empty());
        let demands = dual_peer_diagnostics(true);
        assert_eq!(demands.len(), 2);
        for (rank, demand) in demands.iter().enumerate() {
            assert_eq!(demand.gpu as usize, rank);
            assert_eq!(demand.bytes, 256);
        }
    }

    fn single_inputs<'a>(cfg: &'a Qwen4Config, baseline: Baseline, spark_ranks: usize,
        requested_pool: Option<u64>,
        loaded: ResidentWeights, limit: Option<ResidentWeights>) -> QwenInputs<'a> {
        let gib = 1u64 << 30;
        QwenInputs { decode_graphs: true, target_pool: None, experts: None, onboard: Onboard::Auto,
            blas_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::Native, resident_weight_limit: limit, loaded_weights: loaded,
            arenas: vec![], expert_arenas: vec![], preallocation: false, future: vec![],
            spark_reply_format: cuteafd_core::SparkReplyFormat::Bf16, context: cuteafd_loader_placement::placement::planner::Context::pinned(131_072),
            admission: QwenAdmissionInputs { prefill_shape: None, cfg, layers: cfg.layers, mtp: false,
                kv_format: GqaRowServingLayout::Bf16, manifest: None, prefill_rows: 4096, slots: 16,
                mark_bytes: 0,  ple: None, future_expert_bytes: 0, headroom: 0, decode_rows: 64 },
            capacity_bytes: 96 * gib, baseline, pending_code_bytes: 0, max_context: 131072,
            requested_pool, spark_ranks,
            host: QwenHost::ample(cfg, 1, 4096).unwrap(), encoders: Default::default() }
    }

    fn check_spark_encoder_budgets(mut admit: impl FnMut(QwenEncoders) -> Result<ResolvedPlan, Refusal>) {
        use cuteafd_loader_plan::{plan::encoder::EncoderKind, plan::encoder::EncoderPlacement};
        use cuteafd_loader_placement::{placement::planner::Device, placement::planner::Domain};
        for replicas in [vec![], vec![2]] {
            let tower = EncoderPlacement { kind: EncoderKind::Spark { rank: 0 }, weights: 1024,
                scratch: 4096, replicas, reason: "test".into(), shortfall: 0 };
            let mut encoders = QwenEncoders { candidates: vec![tower.clone()], media_cache: 0,
                spark_budgets: tower.spark_ranks().into_iter().map(|rank| Budget {
                    id: format!("spark{rank}"),
                    locations: vec![Location { device: Device::Spark(rank as u8), domain: Domain::Managed }],
                    physical_bytes: 1 << 30, logical_bytes: 1 << 30, headroom: 0,
                    baseline: PlanBaseline::Forecast { occupied: 64 << 20, source: "existing worker".into(), assumed: false },
                }).collect() };
            let roomy = admit(encoders.clone()).unwrap();
            for budget in &mut encoders.spark_budgets {
                let location = budget.locations[0];
                let items = roomy.items(location).unwrap();
                assert_eq!(items.iter().filter(|item| item.group.starts_with("vision "))
                    .map(|item| item.bytes).sum::<u64>(), tower.admitted_bytes());
                assert_eq!(items.iter().filter(|item| item.group.starts_with("cuBLAS handles:"))
                    .map(|item| item.bytes).sum::<u64>(), 67_508_224);
                assert_eq!(items.iter().filter(|item| item.group.starts_with("cuBLAS first use"))
                    .map(|item| item.bytes).sum::<u64>(), 158_674_944);
                let required = roomy.phases.iter().filter(|phase| phase.budget == budget.id)
                    .map(|phase| phase.owned + phase.opaque).max().unwrap();
                budget.physical_bytes = (64 << 20) + required;
                budget.logical_bytes = budget.physical_bytes;
            }
            let exact = admit(encoders.clone()).unwrap();
            assert_eq!(exact.pool_tokens, roomy.pool_tokens);
            for index in 0..encoders.spark_budgets.len() {
                let mut short = encoders.clone();
                short.spark_budgets[index].logical_bytes -= 1;
                assert!(matches!(admit(short.clone()), Err(Refusal::Capacity { .. })));
                short.candidates.push(EncoderPlacement { kind: EncoderKind::Off, weights: 0,
                    scratch: 0, replicas: vec![], reason: "off fallback".into(), shortfall: 0 });
                let off = admit(short).unwrap();
                assert_eq!(off.decisions.encoder, Some(1));
                assert_eq!(off.pool_tokens, roomy.pool_tokens);
                for budget in &encoders.spark_budgets {
                    assert!(off.items(budget.locations[0]).unwrap().is_empty());
                }
            }
            let mut missing = encoders;
            missing.spark_budgets.clear();
            assert!(matches!(admit(missing), Err(Refusal::InvalidFact(_))));
        }
    }

    #[test]
    fn single_and_dual_price_spark_tower_blas_and_replicas_in_one_physical_budget() {
        let config = crate::plan::testing::qwen4_config(4);
        let cfg = Qwen4Config::from_hf(&config).unwrap();
        check_spark_encoder_budgets(|encoders| {
            let mut inputs = single_inputs(&cfg, Baseline::Measured { free_bytes: 96 << 30 },
                0, Some(131072), ResidentWeights(0), None);
            inputs.encoders = encoders;
            QwenSingle::new(&inputs)?.admit()
        });
        let (_dir, arenas) = dual_fixture(&config, false);
        let experts = vec![Some(tp2_cost()); cfg.layers];
        let extra = vec![vec![]; cfg.layers];
        check_spark_encoder_budgets(|encoders| {
            let inputs = QwenDualInputs { attention: cuteafd_loader_placement::placement::AttentionPlacement::Layers, decode_graphs: true, target_pool: None,
        experts: None,                blas_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::Native,
                resident_weight_limit: None, context: cuteafd_loader_placement::placement::planner::Context::pinned(131072),
                admission: QwenAdmissionInputs { prefill_shape: None, cfg: &cfg, layers: cfg.layers, mtp: false,
                    kv_format: GqaRowServingLayout::Bf16, manifest: None, prefill_rows: 4096, slots: 16,
                    mark_bytes: 0,  ple: None, future_expert_bytes: 0, headroom: 0, decode_rows: 64 },
                owner_manifests: [None; 2], gpus: [GpuBudget { capacity_bytes: 96 << 30, reserve_bytes: 0,
                    baseline: Baseline::Measured { free_bytes: 96 << 30 } }; 2],
                arenas: &arenas, layer_experts: &experts, layer_extra: &extra, fixed: vec![],
                tp2_workspace: [0; 2], pending_code_bytes: [0; 2], mark_slots: 18,
                max_context: 131072, requested_pool: Some(131072), spark_ranks: 0, onboard: Onboard::Auto,
                host: QwenHost::ample(&cfg, 2, 4096).unwrap(), encoders,
            };
            QwenDual::new(&inputs)?.admit()
        });
    }

    /// Plan-time and serve-time baselines describe the same owners; the recipe
    /// declares every allocation after them, so both must admit one placement.
    #[test]
    fn explicit_unaligned_pool_keeps_shared_round_up() {
        let cfg = Qwen4Config::from_hf(&crate::plan::testing::qwen4_config(4)).unwrap();
        let inputs = single_inputs(&cfg, Baseline::Measured { free_bytes: 96 << 30 },
            0, Some(131_073), ResidentWeights(0), None);
        let admitted = QwenSingle::new(&inputs).unwrap().admit().unwrap();
        assert_eq!(admitted.pool_tokens, 131_328);
        assert_eq!(admitted.pool_policy.unwrap().requested(), Some(131_328));
    }

    #[test]
    fn planner_equals_runtime_qwen4() {
        let cfg = Qwen4Config::from_hf(&crate::plan::testing::qwen4_config(4)).unwrap();
        use cuteafd_core::memory_policy::MemoryPolicy;
        // A finite KV max pins this fixture's record arithmetic; the prepared-pool test covers unbounded growth.
        MemoryPolicy { kv_max: Some(2 << 20), ..Default::default() }.scoped(|| {
            let planned = placement(&single_inputs(&cfg, Baseline::Planned { context_bytes: 0, loaded_bytes: 0 },
                0, None, ResidentWeights(1024), None)).unwrap();
            let runtime = placement(&single_inputs(&cfg, Baseline::Measured { free_bytes: 96 << 30 },
                0, None, ResidentWeights(1024), None)).unwrap();
            assert_eq!(planned, runtime);
            assert!(!planned.items.iter().flatten().any(|item| item.group == "residual hop control"));
            assert_eq!(planned.pool_tokens, 2 << 20);
            // Both baselines and CLI zero select the same automatic admission.
            let zero = placement(&single_inputs(&cfg, Baseline::Measured { free_bytes: 96 << 30 },
                0, Some(0), ResidentWeights(1024), None)).unwrap();
            assert_eq!(zero, runtime);
            let admission = qwen_admission(&single_inputs(&cfg, Baseline::Measured { free_bytes: 96 << 30 },
                0, None, ResidentWeights(1024), None).admission).unwrap();
            // One arena per pooled record set: the engine allocates the layer's
            // records, token keys and pool keys as one block, so each set is
            // charged as its single physical cudaMalloc, rounding once at the
            // SM120 granule. Everything else in the pool total (page tables and
            // their per-token rounding) stays linear.
            let granule = SM120_ALLOCATION_GRANULARITY_BYTES;
            let pool_pages = (2u64 << 20) / QWEN_UNIT_ROWS as u64;
            let geometry = |layers, mtp| crate::serving_capacity::qwen_cache_geometry(&cfg, layers, mtp,
                GqaRowServingLayout::Bf16).unwrap().ranks[0].persistent_unit_bytes;
            let (mut previous, mut expected) = (0u64, 0u64);
            for layer in 0..cfg.layers {
                let current = geometry(layer + 1, false);
                expected += ((current - previous) * pool_pages).div_ceil(granule) * granule;
                previous = current;
            }
            expected += (admission.per_token * QWEN_UNIT_ROWS as u64 - geometry(cfg.layers, false)) * pool_pages;
            assert_eq!(planned.items[0].iter().filter(|item| item.group == "records")
                .map(|item| item.bytes).sum::<u64>(), expected);
            let reserve = qwen_resolve_reserve(QwenGraphShapeKey::Single0Spark, 0).unwrap();
            assert_eq!(planned.items[0].iter().filter(|item| item.group == "graph reserve: qwen4.graphs.0")
                .map(|item| item.bytes).collect::<Vec<_>>(), vec![reserve.bytes]);

            // MTP records are their own record arena on owner zero, so they round
            // once as a physical cudaMalloc instead of sharing the pool table
            // rounding; everything left in the per-token total is page tables.
            let mut mtp_json = crate::plan::testing::qwen4_config(4);
            mtp_json["text_config"]["mtp_num_hidden_layers"] = serde_json::json!(1);
            let mtp_cfg = Qwen4Config::from_hf(&mtp_json).unwrap();
            let mut mtp_inputs = single_inputs(&mtp_cfg, Baseline::Measured { free_bytes: 96 << 30 },
                0, None, ResidentWeights(1024), None);
            mtp_inputs.admission.mtp = true;
            let mtp_admission = qwen_admission(&mtp_inputs.admission).unwrap();
            let mtp_planned = placement(&mtp_inputs).unwrap();
            assert_eq!(mtp_planned.pool_tokens, 2 << 20);
            let geometry_mtp = |layers, mtp| crate::serving_capacity::qwen_cache_geometry(&mtp_cfg, layers, mtp,
                GqaRowServingLayout::Bf16).unwrap().ranks[0].persistent_unit_bytes;
            let mtp_records = geometry_mtp(mtp_cfg.layers, true) - geometry_mtp(mtp_cfg.layers, false);
            let (mut previous, mut mtp_expected) = (0u64, 0u64);
            for layer in 0..mtp_cfg.layers {
                let current = geometry_mtp(layer + 1, false);
                mtp_expected += ((current - previous) * pool_pages).div_ceil(granule) * granule;
                previous = current;
            }
            mtp_expected += (mtp_records * pool_pages).div_ceil(granule) * granule;
            mtp_expected += (mtp_admission.per_token * QWEN_UNIT_ROWS as u64
                - geometry_mtp(mtp_cfg.layers, true)) * pool_pages;
            assert_eq!(mtp_planned.items[0].iter().filter(|item| item.group == "records")
                .map(|item| item.bytes).sum::<u64>(), mtp_expected);
            // The first typed refusal is preserved, not clamped or re-solved.
            let limited = single_inputs(&cfg, Baseline::Measured { free_bytes: 96 << 30 }, 0,
                None, ResidentWeights(2048), Some(ResidentWeights(1)));
            let refused = QwenSingle::new(&limited).unwrap();
            assert_eq!(refused.admit().unwrap_err(),
                Refusal::ResidentWeightLimit { gpu: 0, required: 2048, limit: 1 });
        });
    }

    #[test]
    fn prepared_pool_matches_plan_and_runtime_and_is_not_reresolved() {
        use cuteafd_core::memory_policy::MemoryPolicy;
        let cfg = Qwen4Config::from_hf(&crate::plan::testing::qwen4_config(4)).unwrap();
        for requested in [None, Some(262_145)] {
            let plan = single_inputs(&cfg, Baseline::Planned { context_bytes: 0, loaded_bytes: 0 },
                0, requested, ResidentWeights(0), None);
            let serve = single_inputs(&cfg, Baseline::Measured { free_bytes: 96 << 30 },
                0, requested, ResidentWeights(0), None);
            let default = QwenSingle::new(&plan).unwrap().admit().unwrap();
            MemoryPolicy { kv_max: Some(2 << 20), ..Default::default() }.scoped(|| {
                let prepared = QwenSingle::new(&plan).unwrap();
                let live = QwenSingle::new(&serve).unwrap();
                // A resolved preparation stays authoritative after the ambient policy changes.
                let solved = MemoryPolicy::default().scoped(|| prepared.admit()).unwrap();
                let runtime = live.admit().unwrap();
                assert_eq!(solved.pool_policy, Some(prepared.pool));
                assert_eq!(solved.pool_policy, runtime.pool_policy);
                assert_eq!(solved.pool_tokens, runtime.pool_tokens);
                assert_eq!(solved.decisions, runtime.decisions);
                assert_eq!(solved.decisions.onboard_layers, default.decisions.onboard_layers);
                if requested.is_some() {
                    assert_eq!(solved.pool_tokens, 262_400);
                } else {
                    assert!(default.pool_tokens > 2 << 20, "an unbounded max grows into the admitted memory");
                    assert_eq!(solved.pool_tokens, 2 << 20);
                }
            });
        }
    }

    #[test]
    fn small_card_pool_defaults_and_supplied_target_are_shared_facts() {
        let cfg = Qwen4Config::from_hf(&crate::plan::testing::qwen4_config(4)).unwrap();
        let mut inputs = single_inputs(&cfg, Baseline::Measured { free_bytes: 32 << 30 },
            0, None, ResidentWeights(0), None);
        inputs.capacity_bytes = 32 << 30;
        assert_eq!(QwenSingle::new(&inputs).unwrap().admit().unwrap().pool_policy.unwrap().target(), 2 << 20);
        inputs.target_pool = Some(524_288);
        let solved = QwenSingle::new(&inputs).unwrap().admit().unwrap();
        assert_eq!(solved.pool_policy.unwrap().target(), 524_288);
        assert!(solved.pool_tokens >= 524_288, "the target sizes the layout; the pool still grows");
    }

    /// The header-only planner reserves Spark return planes beside a planned
    /// baseline; the runtime already created SparkLink before sampling free
    /// memory, so the same owners are never charged twice.
    #[test]
    fn spark_intake_is_charged_once_across_planned_and_measured_baselines() {
        let cfg = Qwen4Config::from_hf(&crate::plan::testing::qwen4_config(4)).unwrap();
        let intake = |baseline| {
            let inputs = single_inputs(&cfg, baseline, 4, None,
                ResidentWeights(0), None);
            (placement(&inputs).unwrap(), inputs)
        };
        use cuteafd_core::memory_policy::MemoryPolicy;
        let pinned = || MemoryPolicy { kv_max: Some(2 << 20), ..Default::default() };
        let (planned, inputs) = pinned().scoped(|| intake(Baseline::Planned { context_bytes: 0, loaded_bytes: 0 }));
        let planes = planned.items[0].iter().filter(|item| item.group == "Spark intake planes")
            .map(|item| item.bytes).collect::<Vec<_>>();
        assert_eq!(planes.len(), 1);
        assert_eq!(planes[0], cuteafd_loader_placement::serving_capacity::prefill_return_bytes_with_format(1, 4096,
            4, cfg.hidden as u64, cuteafd_core::SparkReplyFormat::Bf16).unwrap());
        assert_eq!(planned.pool_tokens, 2 << 20);
        drop(inputs);
        let (runtime, _) = pinned().scoped(|| intake(Baseline::Measured { free_bytes: 96 << 30 }));
        assert!(!runtime.items[0].iter().any(|item| item.group == "Spark intake planes"));
        assert_eq!(runtime.pool_tokens, planned.pool_tokens);
    }

    #[test]
    fn preweight_sample_keeps_occupancy_and_charges_future_mapping_and_intake() {
        let cfg = Qwen4Config::from_hf(&crate::plan::testing::qwen4_config(4)).unwrap();
        let occupied = 4u64 << 20;
        let mut inputs = single_inputs(&cfg, Baseline::Measured { free_bytes: (96 << 30) - occupied },
            4, Some(131072), ResidentWeights(0), None);
        inputs.preallocation = true;
        let control = admitted(&inputs).unwrap().1;
        let planes = control.items(Location::coordinator(0)).unwrap().into_iter()
            .filter(|item| item.group == "Spark intake planes").collect::<Vec<_>>();
        assert_eq!(planes.len(), 1);
        assert_eq!(planes[0].bytes, cuteafd_loader_placement::serving_capacity::prefill_return_bytes_with_format(1, 4096,
            4, cfg.hidden as u64, cuteafd_core::SparkReplyFormat::Bf16).unwrap());
        inputs.host.host_embedding = 327_681;
        let embedded = admitted(&inputs).unwrap().1;
        let baseline = embedded.facts.allowances.iter().filter(|owner|
            cuteafd_loader_placement::placement::sampled_baseline::is_source(&owner.source)).collect::<Vec<_>>();
        assert_eq!(baseline.len(), 1);
        assert_eq!(baseline[0].bytes, occupied);
        assert_embedding_charge(&control, &embedded, inputs.host.host_embedding, 1);
    }

    #[test]
    fn preweight_expert_arena_has_one_backing_resident_claim_and_tail() {
        let cfg = Qwen4Config::from_hf(&crate::plan::testing::qwen4_config(4)).unwrap();
        let mut inputs = single_inputs(&cfg, Baseline::Measured { free_bytes: 96 << 30 },
            0, Some(131072), ResidentWeights(0), None);
        let layout = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new("qwen.test.experts",
            [("first".into(), (3 << 20) + 1), ("second".into(), 17)]).unwrap();
        let bytes = layout.bytes() as u64;
        inputs.preallocation = true;
        inputs.expert_arenas.push(layout);
        let solved = admitted(&inputs).unwrap().1;
        let roots = solved.facts.allocations.iter().filter(|owner| owner.id == "qwen.test.experts")
            .collect::<Vec<_>>();
        assert_eq!(roots.len(), 1);
        assert_eq!(roots[0].bytes, bytes);
        assert_eq!(roots[0].category, Category::Experts);
        let claims = solved.facts.resident_weights.iter().filter(|owner| owner.id == "qwen.test.experts")
            .collect::<Vec<_>>();
        assert_eq!(claims.len(), 1);
        assert_eq!(claims[0].weights, ResidentWeights(bytes));
        assert_eq!(solved.facts.allocation_granularity.iter().filter(|tail|
            tail.id == "qwen.test.experts.tail").count(), 1);
    }

    fn assert_embedding_charge(control: &ResolvedPlan, embedded: &ResolvedPlan, bytes: u64, gpus: usize) {
        let roots: Vec<_> = embedded.facts.allocations.iter()
            .filter(|root| root.id == "qwen.host.embedding").collect();
        assert_eq!(roots.len(), usize::from(bytes > 0));
        if let Some(root) = roots.first() {
            assert_eq!((root.location, root.bytes, root.view.as_ref()), (Location::PINNED, bytes, None));
        }
        let mapping = cuteafd_loader_placement::placement::planner::driver_page_table_bytes(bytes);
        for gpu in 0..gpus {
            let rows: Vec<_> = embedded.facts.driver_page_tables.iter()
                .filter(|row| row.backing == "qwen.host.embedding"
                    && row.location == Location::coordinator(gpu as u8)).collect();
            assert_eq!(rows.len(), usize::from(bytes > 0));
            if let Some(row) = rows.first() { assert_eq!(row.bytes(), mapping); }
        }
        for (before, after) in control.phases.iter().zip(&embedded.phases) {
            assert_eq!((&before.budget, before.phase), (&after.budget, after.phase));
            assert_eq!(before.available, after.available);
            let delta = if after.budget == host::HOST_BUDGET { bytes } else {
                let other = control.facts.driver_page_tables.iter()
                    .filter(|m| m.location == Location::coordinator(0)
                        && m.lifetime.contains(after.phase, control.facts.phase_order))
                    .map(|m| m.bytes()).sum::<u64>();
                (other + mapping).next_multiple_of(2 << 20) - other.next_multiple_of(2 << 20)
            };
            assert_eq!(after.owned + after.opaque, before.owned + before.opaque + delta,
                "{} {:?}: mapping charged once beside the baseline", after.budget, after.phase);
        }
        assert_eq!(control.phases.len(), embedded.phases.len());
    }

    #[test]
    fn sampled_context_survives_zero_gpu_reserve() {
        cuteafd_core::memory_policy::MemoryPolicy { gpu_reserve: Some(0), ..Default::default() }.scoped(|| {
            let cfg = Qwen4Config::from_hf(&crate::plan::testing::qwen4_config(4)).unwrap();
            let occupied = 686_424_064;
            let mut inputs = single_inputs(&cfg, Baseline::Measured { free_bytes: (96 << 30) - occupied },
                1, Some(131072), ResidentWeights(0), None);
            inputs.pending_code_bytes = 32 << 20;
            let solved = admitted(&inputs).unwrap().1;
            assert_eq!(solved.items(Location::coordinator(0)).unwrap().iter()
                .filter(|item| item.group == "loaded code").map(|item| item.bytes).sum::<u64>(), inputs.pending_code_bytes);
            let owners: Vec<_> = solved.facts.allowances.iter().filter(|owner|
                cuteafd_loader_placement::placement::sampled_baseline::is_source(&owner.source)).collect();
            assert_eq!(owners.len(), 1);
            assert_eq!(owners[0].bytes, occupied);
            assert_eq!(solved.budgets[0].headroom, 0);
        });
    }

    #[test]
    fn single_host_embedding_mapping_is_charged_once_after_post_load_sample() {
        let cfg = Qwen4Config::from_hf(&crate::plan::testing::qwen4_config(4)).unwrap();
        let capacity = 96u64 << 30;
        let occupied = 4u64 << 20;
        for measured in [false, true] {
            let build = |bytes: u64| {
                let mapping = bytes.div_ceil(1u64 << 30) * (2 << 20);
                let baseline = if measured { Baseline::Measured { free_bytes: capacity - occupied - mapping } }
                    else { Baseline::Planned { context_bytes: occupied, loaded_bytes: 0 } };
                let mut inputs = single_inputs(&cfg, baseline, 0, Some(131072), ResidentWeights(0), None);
                inputs.host.host_embedding = bytes;
                admitted(&inputs).unwrap().1
            };
            let control = build(0);
            for bytes in [327_680, 327_681] {
                let embedded = build(bytes);
                // A measured witness keeps the whole physical extent and charges
                // its occupancy once as a named owner, so the engine budget is
                // unchanged; a planned baseline names those owners itself.
                assert_eq!(embedded.budgets[0].available().unwrap(),
                    if measured { capacity } else { capacity - occupied });
                let owners = embedded.items(Location::coordinator(0)).unwrap().into_iter()
                    .filter(|item| item.group.starts_with("sampled baseline: Qwen context and selected modules"))
                    .map(|item| item.bytes).collect::<Vec<_>>();
                assert_eq!(owners, if measured { vec![occupied] } else { vec![] },
                    "the measured occupancy is one named owner at its sampled bytes");
                assert_embedding_charge(&control, &embedded, bytes, 1);
            }
        }
        let mut invalid = single_inputs(&cfg, Baseline::Measured { free_bytes: capacity },
            0, Some(131072), ResidentWeights(0), None);
        invalid.host.host_embedding = 512;
        assert!(matches!(QwenSingle::new(&invalid).unwrap().budget(), Err(Refusal::InvalidFact(_))));
    }

    #[test]
    fn dual_host_embedding_mapping_is_charged_once_per_preweight_context() {
        let config = crate::plan::testing::qwen4_config(4);
        let cfg = Qwen4Config::from_hf(&config).unwrap();
        let (_dir, arenas) = dual_fixture(&config, false);
        let extras = vec![Vec::new(); 4];
        let experts = vec![None; 4];
        let capacity = 96u64 << 30;
        let occupied = 4u64 << 20;
        for measured in [false, true] {
            let build = |bytes| {
                let mut host = QwenHost::ample(&cfg, 2, 4096).unwrap();
                host.host_embedding = bytes;
                let inputs = QwenDualInputs { attention: cuteafd_loader_placement::placement::AttentionPlacement::Layers, decode_graphs: true, target_pool: None,
        experts: None,                    blas_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::Native,
                    resident_weight_limit: None, context: cuteafd_loader_placement::placement::planner::Context::pinned(131072),
                    admission: single_inputs(&cfg, Baseline::Planned { context_bytes: 0, loaded_bytes: 0 },
                        0, None, ResidentWeights(0), None).admission,
                    owner_manifests: [None; 2],
                    gpus: [GpuBudget { capacity_bytes: capacity, reserve_bytes: 0,
                        baseline: if measured { Baseline::Measured { free_bytes: capacity - occupied } }
                            else { Baseline::Planned { context_bytes: occupied, loaded_bytes: 0 } } }; 2],
                    arenas: &arenas, layer_experts: &experts, layer_extra: &extras,
                    fixed: Vec::new(), tp2_workspace: [0; 2], pending_code_bytes: [0; 2], mark_slots: 18,
                    max_context: 131072, requested_pool: Some(131072), spark_ranks: 0, onboard: Onboard::Auto,
                    host, encoders: Default::default(),
                };
                dual_admitted(&inputs).unwrap().1
            };
            let control = build(0);
            for bytes in [327_680, 327_681] {
                let embedded = build(bytes);
                assert_embedding_charge(&control, &embedded, bytes, 2);
            }
        }
    }

    /// The shared reconciliation reads only reserve components named exactly
    /// `graph reserve` (`shared/memory_report/reconcile.rs`). The breakdown
    /// names each component by its item group's leading label, so the family's
    /// `graph reserve: qwen4.graphs.N` items must fold into exactly one
    /// canonical, nonzero row per device, with no family-named graph owner.
    fn canonical_graph_reserve(items: &[cuteafd_core::memory_layout::Item], gpu: u8) -> u64 {
        let device = cuteafd_loader_placement::placement::reserve::breakdown(format!("rtx{gpu}"),
            cuteafd_core::memory_policy::DeviceKind::Gpu, 96 << 30, 0, items);
        let rows = device.reserve.iter().filter(|component| component.name == "graph reserve")
            .collect::<Vec<_>>();
        let named = device.reserve.iter().map(|component| (component.name.as_str(), component.bytes))
            .collect::<Vec<_>>();
        assert_eq!(rows.len(), 1, "one canonical graph reserve row per device: {named:?}");
        assert!(rows[0].bytes > 0, "the canonical graph reserve is charged: {named:?}");
        assert!(!device.reserve.iter().any(|component|
            component.name != "graph reserve" && component.name.to_ascii_lowercase().contains("graph")),
            "no family-named graph owner: {named:?}");
        assert_eq!(rows[0].bytes, items.iter().filter(|item| item.group.starts_with("graph reserve: "))
            .map(|item| item.bytes).sum::<u64>(), "the canonical row is the whole graph charge");
        rows[0].bytes
    }

    /// The graph reserve is one owner, charged before KV sizing whether or not
    /// this plan captures: a diagnostic plan reserves the same arena, and only
    /// `GPU_GRAPH_RESERVE=0` charges nothing.
    #[test]
    fn qwen_pool_demands_match_geometry_and_lazily_loaded_experts() {
        let cfg = Qwen4Config::from_hf(&crate::plan::testing::qwen4_config(4)).unwrap();
        let lazy = placement(&single_inputs(&cfg, Baseline::Measured { free_bytes: 96 << 30 },
            0, None, ResidentWeights(0), None)).unwrap();
        assert_eq!(lazy.items[0].iter().filter(|item| item.group.contains("graph"))
            .map(|item| item.group.as_str()).collect::<Vec<_>>(), ["graph reserve: qwen4.graphs.0"]);
        assert!(canonical_graph_reserve(&lazy.items[0], 0) > 0);
        // An explicit pool below the context is the first typed refusal.
        let short = single_inputs(&cfg, Baseline::Measured { free_bytes: 96 << 30 }, 0,
            Some(65536), ResidentWeights(0), None);
        assert!(matches!(QwenSingle::new(&short), Err(Refusal::PoolBelowContext {
            tokens: 65536, context: 131072 })));
        let almost = single_inputs(&cfg, Baseline::Measured { free_bytes: 96 << 30 }, 0,
            Some(131_071), ResidentWeights(0), None);
        assert!(matches!(QwenSingle::new(&almost), Err(Refusal::PoolBelowContext {
            tokens: 131_071, context: 131_072 })));
    }

    /// The dual route states its cut, arenas and receive-slot hops once; the
    /// executor consumes them and never re-assigns an owner.
    #[test]
    fn dual_arenas_and_owner_graphs_come_from_the_prepared_facts() {
        let config = crate::plan::testing::qwen4_config(4);
        let cfg = Qwen4Config::from_hf(&config).unwrap();
        let (_dir, arenas) = dual_fixture(&config, false);
        let extra = vec![Vec::new(); 4];
        let costs = [Bytes2 { resident: 64 << 20, staging: 8 << 20 }; 2];
        let experts: Vec<_> = (0..4).map(|_| Some(ExpertCost { whole: Bytes2 { resident: 0, staging: 0 },
            half: costs, tp2: true, whole_supported: true, spark_ok: true })).collect();
        let gib = 1u64 << 30;
        let build = || QwenDualInputs { attention: cuteafd_loader_placement::placement::AttentionPlacement::Layers, decode_graphs: true, target_pool: None,
        experts: None,            blas_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::Native, resident_weight_limit: None, context: cuteafd_loader_placement::placement::planner::Context::pinned(131_072),
            admission: QwenAdmissionInputs { prefill_shape: None, cfg: &cfg, layers: 4, mtp: false,
                kv_format: GqaRowServingLayout::Bf16, manifest: None, prefill_rows: 4096, slots: 16,
                mark_bytes: 0,  ple: None, future_expert_bytes: 0, headroom: 0, decode_rows: 64 },
            owner_manifests: [None; 2],
            gpus: [GpuBudget { capacity_bytes: 96 * gib, reserve_bytes: 0,
                baseline: Baseline::Measured { free_bytes: 96 * gib } }; 2],
            arenas: &arenas, layer_experts: &experts,
            layer_extra: &extra, fixed: Vec::new(),
            tp2_workspace: [1 << 20; 2], pending_code_bytes: [0; 2], mark_slots: 18,
            max_context: 131072, requested_pool: None, spark_ranks: 0, onboard: Onboard::Auto,
            host: QwenHost::ample(&cfg, 2, 4096).unwrap(), encoders: Default::default(),
        };
        let lazy = build();
        let placement = dual_placement(&lazy).unwrap();
        // One workspace, four halves resident, and the largest staging peak.
        let peak = (1 << 20) + 4 * (64 << 20) + (8 << 20);
        assert_eq!(placement.tp2, Some(Tp2Range { first: 0, layers: 4, peak_bytes: [peak; 2] }));
        for gpu in 0..2 {
            assert_eq!(placement.items[gpu].iter().filter(|item|
                item.group == "TP2 expert layer halves 0..4").map(|item| item.bytes).collect::<Vec<_>>(),
                vec![peak]);
            assert_eq!(placement.items[gpu].iter().filter(|item| item.group.contains("graph"))
                .map(|item| item.group.clone()).collect::<Vec<_>>(),
                [format!("graph reserve: qwen4.graphs.{gpu}")]);
        }
        assert_eq!(placement.layers.iter().map(|layer| layer.experts).collect::<Vec<_>>(),
            vec![ExpertHome::RtxTp2; 4]);
        drop(lazy);
        let mut serving = build();
        serving.pending_code_bytes = [32 << 20, 34 << 20];
        let placement = cuteafd_core::memory_policy::MemoryPolicy { gpu_reserve: Some(0), ..Default::default() }
            .scoped(|| dual_placement(&serving)).unwrap();
        let reserves: Vec<_> = (0..2)
            .map(|gpu| qwen_resolve_reserve(QwenGraphShapeKey::Dual0Spark, gpu).unwrap().bytes).collect();
        // Rank 0 (25 segments, largest capture 2 MiB -> 112+4 = 116 MiB) and
        // rank 1 (24 segments, largest capture 4 MiB -> 112+8 = 120 MiB) carry independent reserves.
        assert_ne!(reserves[0], reserves[1]);
        for gpu in 0..2 {
            assert_eq!(placement.items[gpu].iter().filter(|item| item.group == "loaded code")
                .map(|item| item.bytes).collect::<Vec<_>>(), [serving.pending_code_bytes[gpu]]);
            assert_eq!(placement.items[gpu].iter().filter(|item| item.group == format!("graph reserve: qwen4.graphs.{gpu}"))
                .map(|item| item.bytes).collect::<Vec<_>>(), vec![reserves[gpu]]);
            // TP2: each device's breakdown carries one canonical graph row.
            assert_eq!(canonical_graph_reserve(&placement.items[gpu], gpu as u8), reserves[gpu]);
        }
    }

    /// FlashNext on two RTX, 64-row decode at H2560: each owner's retained step
    /// workspaces are aggregate payload owners whose buffers are separate
    /// cudaMallocs. Each carries one exact SM120 tail on its own owner, rank and
    /// lifetime; the decode pair of 1,310,720 B hyper-connection streams adds
    /// 1,572,864 B per rank. An equal budget admits and one byte less refuses.
    #[test]
    fn dual_step_workspaces_charge_their_request_tails_per_rank() {
        use cuteafd_loader_placement::{placement::planner::GranularityBacking, placement::planner::GranularityEvidence, placement::planner::independent_backing_slack};
        let config = crate::plan::testing::qwen4_config(4);
        let cfg = Qwen4Config::from_hf(&config).unwrap();
        assert_eq!(cfg.hidden, 2560);
        let (_dir, arenas) = dual_fixture(&config, false);
        let extra = vec![Vec::new(); 4];
        let experts = vec![None; 4];
        let gib = 1u64 << 30;
        let admission = || QwenAdmissionInputs { prefill_shape: None, cfg: &cfg, layers: 4, mtp: false,
            kv_format: GqaRowServingLayout::Bf16, manifest: None, prefill_rows: 4096, slots: 16,
            mark_bytes: 0, ple: None, future_expert_bytes: 0, headroom: 0, decode_rows: 64 };
        let inputs = QwenDualInputs { attention: cuteafd_loader_placement::placement::AttentionPlacement::Layers, decode_graphs: true, target_pool: None, experts: None,
            blas_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::Native, resident_weight_limit: None,
            context: cuteafd_loader_placement::placement::planner::Context::pinned(131_072),
            admission: admission(),
            owner_manifests: [None; 2],
            gpus: [GpuBudget { capacity_bytes: 96 * gib, reserve_bytes: 0,
                baseline: Baseline::Measured { free_bytes: 96 * gib } }; 2],
            arenas: &arenas, layer_experts: &experts, layer_extra: &extra, fixed: Vec::new(),
            tp2_workspace: [1 << 20; 2], pending_code_bytes: [0; 2], mark_slots: 18,
            max_context: 131072, requested_pool: Some(131072), spark_ranks: 0, onboard: Onboard::Auto,
            host: QwenHost::ample(&cfg, 2, 4096).unwrap(), encoders: Default::default(),
        };
        let solved = dual_admitted(&inputs).unwrap().1;
        let steps = qwen_admission_step_requests(&admission());
        let decode = &steps.iter().find(|(group, _)| *group == "decode step").unwrap().1;
        assert_eq!(decode.activation[..2], [64 * 4 * 2560 * 2; 2]);
        assert_eq!(decode.activation[..2], [1_310_720; 2]);
        assert_eq!(independent_backing_slack(decode.activation[..2].iter().copied()).unwrap(), 1_572_864);
        for gpu in 0..2u8 {
            let location = Location::coordinator(gpu);
            let mut tails = Vec::new();
            for owner in solved.facts.allocations.iter()
                .filter(|owner| owner.id.starts_with(&format!("qwen.owner{gpu}.step."))) {
                let step = &steps.iter().find(|(group, _)| *group == owner.group).unwrap().1;
                // The typed payload is unchanged: the aggregate of its own requests.
                assert_eq!((owner.location, owner.bytes, owner.lifetime, owner.view.is_none()),
                    (location, step.bytes(), PlanLifetime::RESIDENT, true), "{}", owner.id);
                let slack = independent_backing_slack(step.requests()).unwrap();
                let tail = solved.facts.allocation_granularity.iter()
                    .find(|tail| tail.id == format!("{}.tail", owner.id));
                let Some(tail) = tail else { assert_eq!(slack, 0, "{}", owner.id); continue };
                assert_eq!((tail.location, tail.lifetime, &tail.evidence), (location, owner.lifetime,
                    &GranularityEvidence::IndependentLarge));
                assert_eq!(tail.backings, [GranularityBacking { backing: owner.id.clone(), requests: step.requests() }]);
                assert_eq!(tail.bytes().unwrap(), slack);
                if owner.group == "decode step" {
                    // Every other decode request of this H2560 fixture shares driver blocks.
                    assert_eq!(slack, 1_572_864, "rank {gpu} decode streams");
                }
                tails.push(tail.id.clone());
            }
            assert!(tails.iter().any(|id| id.starts_with(&format!("qwen.owner{gpu}.step.0"))), "rank {gpu} decode tail");
            let ids = tails.iter().map(String::as_str).collect::<Vec<_>>();
            let bytes = cuteafd_loader_placement::placement::planner::assert_tails_bind(&solved, &ids, location);
            assert!(bytes >= 1_572_864, "rank {gpu}: {bytes}");
        }
    }

    /// `ATTENTION_PLACEMENT=heads`: every owner the recipe declares per GPU, against the loader's arenas, the cache
    /// geometry and the request lists the engine allocates from.
    #[test]
    fn head_split_admits_half_of_every_layer_on_both_gpus() {
        use crate::families::qwen4::{resident::Qwen4Representation, weight_layout::head_split_arenas};
        use crate::serving_capacity::{qwen_cache_geometry_heads_rows, qwen_graphs::qwen_heads_step_requests};
        let mut config = crate::plan::testing::qwen4_config(4);
        config["text_config"]["mtp_num_hidden_layers"] = 1.into();
        config["text_config"]["ple_layer_ids"] = serde_json::json!([2]);
        config["text_config"]["ple_embed_dim"] = 2560.into();
        let cfg = Qwen4Config::from_hf(&config).unwrap();
        assert_eq!(cfg.ple_layers, [1]);
        let (extra, experts, gib) = (vec![Vec::new(); 4], vec![None; 4], 1u64 << 30);
        for mtp in [false, true] {
            let (dir, layer_arenas) = dual_fixture(&config, mtp);
            let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open(dir.path()).unwrap();
            let arenas = head_split_arenas(&checkpoint, &cfg, 4, mtp, Qwen4Representation::default(), 0).unwrap();
            for shape in [None, Some(cuteafd_loader_placement::serving_capacity::PrefillShape { unit_rows: 2048, waves: 2 })] {
                let admission = |gpu: usize| QwenAdmissionInputs { prefill_shape: shape, cfg: &cfg, layers: 4, mtp: mtp && gpu == 0,
                    kv_format: GqaRowServingLayout::Fp8, manifest: None, prefill_rows: 4096, slots: 16, mark_bytes: 0,
                    ple: (gpu == 0).then_some((160, true)), future_expert_bytes: 0, headroom: 0, decode_rows: 64 };
                let inputs = || QwenDualInputs { attention: AttentionPlacement::Heads, decode_graphs: true, target_pool: None, experts: None,
                    blas_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::Native, resident_weight_limit: None,
                    context: cuteafd_loader_placement::placement::planner::Context::pinned(131_072), admission: admission(0),
                    owner_manifests: [None; 2], gpus: [GpuBudget { capacity_bytes: 96 * gib, reserve_bytes: 0,
                        baseline: Baseline::Measured { free_bytes: 96 * gib } }; 2],
                    arenas: &arenas, layer_experts: &experts, layer_extra: &extra, fixed: Vec::new(),
                    tp2_workspace: [1 << 20; 2], pending_code_bytes: [0; 2], mark_slots: 18, max_context: 131072,
                    requested_pool: Some(131072), spark_ranks: 0, onboard: Onboard::Auto,
                    host: QwenHost::ample(&cfg, 2, 4096).unwrap(), encoders: Default::default() };
                let (placement, solved) = dual_admitted(&inputs()).unwrap();
                assert!(placement.layers.iter().all(|layer| layer.mode == LayerMode::HeadSplit && layer.experts == ExpertHome::RtxTp2));
                assert_eq!(placement.attention_placement, AttentionPlacement::Heads);
                assert!(placement.attention_by_kind.iter().all(|(_, mode)| *mode == AttentionPlacement::Heads));
                // The embedded streams reach GPU 1 in its own step input.
                assert_eq!(placement.hops.iter().map(|hop| (hop.at, hop.to, hop.charged())).collect::<Vec<_>>(), [(HopPoint::Entry, 1, false)]);
                let geometry = qwen_cache_geometry_heads_rows(&cfg, 4, mtp, GqaRowServingLayout::Fp8, 64).unwrap();
                let pages = placement.pool_tokens / QWEN_UNIT_ROWS as u64;
                for gpu in 0..2usize {
                    let bytes = |id: &str| solved.facts.allocations.iter().filter(|a| a.location == Location::coordinator(gpu as u8)
                        && a.id.starts_with(id)).map(|a| a.bytes).sum::<u64>();
                    // Each arena is one backing, rounded up to the driver's blocks by its own tail owner.
                    let arena: u64 = arenas.iter().filter(|(rank, _)| *rank == gpu).map(|(_, layout)| { let bytes = layout.bytes() as u64;
                        bytes + cuteafd_loader_placement::placement::planner::independent_backing_slack([bytes]).unwrap() }).sum();
                    assert_eq!(placement.items[gpu].iter().filter(|item| item.category == Category::Weights || item.category == Category::Drafter)
                        .map(|item| item.bytes).sum::<u64>(), arena, "GPU {gpu} weights");
                    let rank = geometry.ranks[gpu];
                    let records: u64 = (0..4).map(|layer| bytes(&format!("qwen.layer.{layer}.half{gpu}.records"))).sum::<u64>()
                        + bytes("qwen.owner0.mtp.records");
                    assert_eq!(records, rank.persistent_unit_bytes * pages, "GPU {gpu} records");
                    // MTP's pending rows and its mark tail have their own owners.
                    let target = qwen_cache_geometry_heads_rows(&cfg, 4, false, GqaRowServingLayout::Fp8, 64).unwrap().ranks[gpu];
                    let state: u64 = (0..4).map(|layer| bytes(&format!("qwen.layer.{layer}.half{gpu}.state"))).sum();
                    assert_eq!(state, target.active_state_per_sequence_bytes * 16 + target.speculative_replay_bytes
                        + target.retained_mark_bytes * 18, "GPU {gpu} state and marks");
                    let progress = if cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics() {
                        if shape.is_some() { 9 * 48 } else { 256 }
                    } else { 0 };
                    // Four FP32 partials per lane, one control block and one abort word on each GPU.
                    assert_eq!(bytes(&format!("qwen.owner{gpu}.partials")), 4 * 4096 * 2560 * 4 + 256 + progress + 256);
                    assert_eq!(bytes(&format!("qwen.owner{gpu}.hops")) + bytes("qwen.hops"), 0, "no residual hop link");
                    let steps = qwen_heads_step_requests(&admission(gpu)).unwrap();
                    assert_eq!(bytes(&format!("qwen.owner{gpu}.step.")), steps.iter().map(|(_, step)| step.bytes()).sum::<u64>());
                    let reserve = canonical_graph_reserve(&placement.items[gpu], gpu as u8);
                    assert_eq!(reserve, crate::serving_capacity::qwen_graphs::qwen_heads_resolve_reserve(gpu).unwrap().bytes);
                }
                // The layer split's arenas, Sparks and context shards are refused.
                for (refused, words) in [(QwenDualInputs { arenas: &layer_arenas, ..inputs() }, "does not hold every layer"),
                    (QwenDualInputs { attention: AttentionPlacement::Context, ..inputs() }, "no context-split"),
                    (QwenDualInputs { attention: AttentionPlacement::Layers, ..inputs() }, "outside its owner's target arena")] {
                    let error = dual_admitted(&refused).unwrap_err().to_string();
                    assert!(error.contains(words), "{error}");
                }
            }
        }
    }

    /// Half attention planes, FP32 partials and whole planes only where the MTP layer shares a workspace.
    #[test]
    fn head_split_steps_size_the_partials_and_the_mtp_layers_whole_width() {
        use crate::serving_capacity::qwen_graphs::{qwen_heads_step_requests, qwen_admission_step_requests};
        let cfg = Qwen4Config::from_hf(&crate::plan::testing::qwen4_config(4)).unwrap();
        let program = |name: &str, scratch: u64| serde_json::json!({"name": name, "scratch_bytes_at_capacity": {"scratch": scratch}});
        let manifest = serde_json::json!({"programs": [program("qwen4_sparse_gqa_kv_fp8_m64", 5000), program("qwen42_sparse_gqa_kv_fp8_m64", 3000),
            program("qwen42_gdn_m64", 2000), program("qwen4_sparse_gqa_kv_fp8_m4096", 50_000), program("qwen42_sparse_gqa_kv_fp8_m4096", 30_000),
            program("qwen4_index_topk_m64", 700)]});
        let inputs = |mtp| QwenAdmissionInputs { prefill_shape: None, cfg: &cfg, layers: 4, mtp, kv_format: GqaRowServingLayout::Fp8,
            manifest: Some(&manifest), prefill_rows: 4096, slots: 16, mark_bytes: 0, ple: None, future_expert_bytes: 0, headroom: 0, decode_rows: 64 };
        let decode = |steps: Vec<(&'static str, crate::serving_capacity::qwen_graphs::QwenWorkspaceRequests)>| steps.into_iter()
            .find(|(group, _)| *group == "decode step").unwrap().1;
        let whole = decode(qwen_admission_step_requests(&inputs(false)));
        let half = decode(qwen_heads_step_requests(&inputs(false)).unwrap());
        let with_mtp = decode(qwen_heads_step_requests(&inputs(true)).unwrap());
        // Query, query gate and attention output halve; `shared` widens to FP32; the attention partial
        // (FP32) and the MoE payload (BF16) are new.
        let sum = |step: &crate::serving_capacity::qwen_graphs::QwenWorkspaceRequests| step.activation.iter().sum::<u64>();
        let (h, width) = (64 * 2560u64, 64 * 24 * 256 * 2u64);
        assert_eq!(sum(&half), sum(&whole) - 3 * width / 2 + 2 * h + 4 * h + 2 * h);
        assert_eq!(sum(&with_mtp), sum(&whole) + 8 * h, "the MTP layer's planes are whole");
        assert_eq!([&whole, &half, &with_mtp].map(|step| (step.program_scratch, step.index_scratch)), [(5000, 700), (3000, 700), (5000, 700)]);
    }

    /// FlashNext on one RTX, 64-row decode at H2560: the single-owner step
    /// workspaces are aggregate payload owners with one request-list tail each
    /// (the decode streams add 1,572,864 B), and every sub-MiB request on the GPU
    /// shares one pooled rounding per phase. An equal budget admits and one byte
    /// less refuses.
    #[test]
    fn single_step_workspaces_charge_request_tails_and_pooled_sub_mib_rounding() {
        use cuteafd_loader_placement::{placement::planner::independent_backing_slack, placement::planner::GranularityBacking, placement::planner::GranularityEvidence, placement::planner::SM120_SHARED_REQUEST_BYTES, placement::planner::SUB_MIB_POOL_GROUP};
        let cfg = Qwen4Config::from_hf(&crate::plan::testing::qwen4_config(4)).unwrap();
        let inputs = single_inputs(&cfg, Baseline::Measured { free_bytes: 96 << 30 }, 0, Some(131072),
            ResidentWeights(0), None);
        let solved = admitted(&inputs).unwrap().1;
        let steps = qwen_admission_step_requests(&inputs.admission);
        let location = Location::coordinator(0);
        let mut tails = Vec::new();
        let mut step_small = 0u64;
        for owner in solved.facts.allocations.iter().filter(|owner| owner.id.starts_with("qwen.admission.")) {
            let Some((_, step)) = steps.iter().find(|(group, _)| *group == owner.group) else { continue };
            assert_eq!((owner.location, owner.bytes, owner.lifetime, owner.view.is_none()),
                (location, step.bytes(), PlanLifetime::RESIDENT, true), "{}", owner.id);
            let tail = solved.facts.allocation_granularity.iter()
                .find(|tail| tail.id == format!("{}.tail", owner.id)).expect("every step keeps its request list");
            assert_eq!((tail.location, tail.lifetime, &tail.evidence),
                (location, owner.lifetime, &GranularityEvidence::IndependentLarge));
            assert_eq!(tail.backings, [GranularityBacking { backing: owner.id.clone(), requests: step.requests() }]);
            assert_eq!(tail.bytes().unwrap(), independent_backing_slack(step.requests()).unwrap());
            if owner.group == "decode step" {
                assert_eq!(step.activation[..2], [1_310_720; 2]);
                assert_eq!(tail.bytes().unwrap(), 1_572_864, "decode streams; the rest share driver blocks");
            }
            step_small += step.requests().into_iter().filter(|&bytes| bytes <= SM120_SHARED_REQUEST_BYTES)
                .sum::<u64>();
            tails.push(tail.id.clone());
        }
        assert_eq!(tails.len(), 2, "decode and prefill steps");
        // Each phase pools every live sub-MiB request on the GPU, the steps' among them.
        let pools = solved.facts.allowances.iter().filter(|owner| owner.source.starts_with(SUB_MIB_POOL_GROUP))
            .collect::<Vec<_>>();
        assert!(!pools.is_empty());
        for pool in &pools {
            assert_eq!((pool.location, pool.lifetime.first), (location, pool.lifetime.last));
            let requested: u64 = pool.source.split(" requests, ").nth(1).unwrap()
                .split(" B;").next().unwrap().parse().unwrap();
            assert!(requested >= step_small, "{}", pool.source);
            assert_eq!(pool.bytes, requested.div_ceil(2 << 20) * (2 << 20) - requested, "{}", pool.source);
        }
        let ids = tails.iter().map(String::as_str).collect::<Vec<_>>();
        assert!(cuteafd_loader_placement::placement::planner::assert_tails_bind(&solved, &ids, location) >= 1_572_864);
    }

    #[test]
    fn pooled_sub_mib_rounding_persists_under_gpu_reserve_override() {
        use cuteafd_loader_placement::placement::planner::SUB_MIB_POOL_GROUP;
        use cuteafd_core::memory_policy::MemoryPolicy;
        let cfg = Qwen4Config::from_hf(&crate::plan::testing::qwen4_config(4)).unwrap();
        let baseline_inputs = single_inputs(&cfg, Baseline::Measured { free_bytes: 96 << 30 }, 0, Some(131072),
            ResidentWeights(0), None);
        let baseline = admitted(&baseline_inputs).unwrap().1;
        let pooled_rows = |plan: &ResolvedPlan| -> Vec<(Location, PlanLifetime, String, u64)> {
            plan.facts.allowances.iter()
                .filter(|owner| owner.source.starts_with(SUB_MIB_POOL_GROUP))
                .map(|owner| (owner.location, owner.lifetime, owner.source.clone(), owner.bytes))
                .collect()
        };
        let expected = pooled_rows(&baseline);
        assert!(!expected.is_empty());
        for reserve in [0u64, 256 << 20] {
            let solved = MemoryPolicy { gpu_reserve: Some(reserve), ..Default::default() }.scoped(|| {
                let inputs = single_inputs(&cfg, Baseline::Measured { free_bytes: 96 << 30 }, 0, Some(131072),
                    ResidentWeights(0), None);
                admitted(&inputs).unwrap().1
            });
            assert_eq!(solved.budgets[0].headroom, reserve);
            assert_eq!(pooled_rows(&solved), expected, "reserve={reserve}");
        }
    }

    #[test]
    fn dual_rank_ple_workspace_gates_scratch_and_staging_on_ple_owner() {
        let mut config = crate::plan::testing::qwen4_config(4);
        config["text_config"]["ple_layer_ids"] = serde_json::json!([2]);
        config["text_config"]["ple_embed_dim"] = serde_json::json!(2560);
        config["text_config"]["ngram_size"] = serde_json::json!(3);
        config["text_config"]["heads_per_ngram"] = serde_json::json!(8);
        let cfg = Qwen4Config::from_hf(&config).unwrap();
        assert_eq!(cfg.ple_layers, vec![1]);
        assert_eq!(dual_owners(4), vec![0, 0, 1, 1]);
        let (_dir, arenas) = dual_fixture(&config, false);
        let extra = vec![Vec::new(); 4];
        let experts = vec![None; 4];
        let gib = 1u64 << 30;
        let ple_scratch = 293_601_280u64;
        let hc_scratch = 173_047_808u64;
        let manifest = serde_json::json!({
            "programs": [
                {"name": "qwen4_hc_pre", "scratch_bytes_at_capacity": {"scratch": hc_scratch}},
                {"name": "qwen4_ple_fp8_decode", "scratch_bytes_at_capacity": {"scratch": ple_scratch}},
                {"name": "qwen4_ple_bf16_decode", "scratch_bytes_at_capacity": {"scratch": ple_scratch}},
                {"name": "qwen4_ple_fp8", "scratch_bytes_at_capacity": {"scratch": ple_scratch}},
                {"name": "qwen4_ple_bf16", "scratch_bytes_at_capacity": {"scratch": ple_scratch}},
            ]
        });
        let build = |ple: Option<(u64, bool)>| {
            let inputs = QwenDualInputs {
                attention: cuteafd_loader_placement::placement::AttentionPlacement::Layers,
                decode_graphs: true, target_pool: None, experts: None,
                blas_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::Native,
                resident_weight_limit: None, context: cuteafd_loader_placement::placement::planner::Context::pinned(131_072),
                admission: QwenAdmissionInputs {
                    prefill_shape: None, cfg: &cfg, layers: 4, mtp: false,
                    kv_format: GqaRowServingLayout::Fp8, manifest: Some(&manifest),
                    prefill_rows: 4096, slots: 16, mark_bytes: 0, ple,
                    future_expert_bytes: 0, headroom: 0, decode_rows: 64,
                },
                owner_manifests: [Some(&manifest), Some(&manifest)],
                gpus: [GpuBudget { capacity_bytes: 96 * gib, reserve_bytes: 0,
                    baseline: Baseline::Measured { free_bytes: 96 * gib } }; 2],
                arenas: &arenas, layer_experts: &experts, layer_extra: &extra,
                fixed: Vec::new(), tp2_workspace: [0; 2], pending_code_bytes: [0; 2],
                mark_slots: 18, max_context: 131_072, requested_pool: Some(131_072),
                spark_ranks: 0, onboard: Onboard::Auto,
                host: QwenHost::ample(&cfg, 2, 4096).unwrap(), encoders: Default::default(),
            };
            dual_placement(&inputs).unwrap()
        };
        let with_ple = build(Some((160, true)));
        let without_ple = build(None);
        for (group, rows) in [("decode step", 64u64), ("prefill step", 4096u64)] {
            let item = |p: &Placement, gpu: usize| {
                p.items[gpu].iter().find(|item| item.group == group).unwrap().bytes
            };
            // Rank 0 owns layer 1 (PLE): charges PLE scratch delta + ple_rows + local IDs.
            let expected_r0 = (ple_scratch - hc_scratch) + rows * cfg.ple_rows() as u64 * (8 + 160);
            assert_eq!(item(&with_ple, 0) - item(&without_ple, 0), expected_r0, "rank 0 {group}");
            // Rank 1 owns layers 2..4 (no PLE): zero PLE scratch and zero PLE staging.
            assert_eq!(item(&with_ple, 1), item(&without_ple, 1), "rank 1 {group}");
        }
    }

    #[test]
    fn dual_rank_bms_admission_charges_named_owners_and_refuses_mtp_and_decode128() {
        let config = crate::plan::testing::qwen4_config(4);
        let cfg = Qwen4Config::from_hf(&config).unwrap();
        let (_dir, arenas) = dual_fixture(&config, false);
        let extra = vec![Vec::new(); 4];
        let experts = vec![None; 4];
        let gib = 1u64 << 30;
        let make_inputs = |kv_format: GqaRowServingLayout, mtp: bool, decode_rows: usize| QwenDualInputs {
                attention: cuteafd_loader_placement::placement::AttentionPlacement::Layers,
            decode_graphs: true, target_pool: None, experts: None,
            blas_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::Native,
            resident_weight_limit: None, context: cuteafd_loader_placement::placement::planner::Context::pinned(131_072),
            admission: QwenAdmissionInputs {
                prefill_shape: None, cfg: &cfg, layers: 4, mtp,
                kv_format, manifest: None,
                prefill_rows: 4096, slots: 8, mark_bytes: 0, ple: None,
                future_expert_bytes: 0, headroom: 0, decode_rows,
            },
            owner_manifests: [None, None],
            gpus: [GpuBudget { capacity_bytes: 96 * gib, reserve_bytes: 0,
                baseline: Baseline::Measured { free_bytes: 96 * gib } }; 2],
            arenas: &arenas, layer_experts: &experts, layer_extra: &extra,
            fixed: Vec::new(), tp2_workspace: [0; 2], pending_code_bytes: [0; 2],
            mark_slots: 8, max_context: 131_072, requested_pool: Some(131_072),
            spark_ranks: 0, onboard: Onboard::Auto,
            host: QwenHost::ample(&cfg, 2, 4096).unwrap(), encoders: Default::default(),
        };
        for (layout, stride, channels) in [
            (GqaRowServingLayout::I4m, 38_016usize, 1024usize),
            (GqaRowServingLayout::I8I4m, 53_312, 512),
        ] {
            // MTP + BMS and DECODE_ROWS > 64 + BMS fail closed.
            assert!(dual_placement(&make_inputs(layout, true, 64)).is_err(), "{layout} mtp");
            assert!(dual_placement(&make_inputs(layout, false, 128)).is_err(), "{layout} decode128");
            assert!(crate::serving_capacity::qwen_cache_geometry_rows(&cfg, 4, true, layout, 64).is_err());
            assert!(crate::serving_capacity::qwen_cache_geometry_rows(&cfg, 4, false, layout, 128).is_err());

            // Cache geometry uses exact 4-page BMS unit bytes and extends mark_bytes with open-page segment.
            let geom = crate::serving_capacity::qwen_cache_geometry_rows(&cfg, 4, false, layout, 64).unwrap();
            let full_layers = cfg.attention.iter().filter(|&&k| k == crate::families::qwen4::Qwen4Attention::Full).count();
            let fp8_geom = crate::serving_capacity::qwen_cache_geometry_rows(&cfg, 4, false, GqaRowServingLayout::Fp8, 64).unwrap();
            let fp8_unit = 256 * GqaRowServingLayout::Fp8.record_bytes(cfg.kv_heads, cfg.head_dim);
            let bms_unit = 4 * stride;
            assert_eq!(
                fp8_geom.ranks[0].persistent_unit_bytes - geom.ranks[0].persistent_unit_bytes,
                (full_layers * (fp8_unit - bms_unit)) as u64
            );
            assert_eq!(
                geom.ranks[0].retained_mark_bytes - fp8_geom.ranks[0].retained_mark_bytes,
                (full_layers * 64 * channels * 2) as u64
            );

            // Admitted 2-RTX placement charges all 4 named BMS device owners on the full-layer owner rank
            // and never puts BMS bytes in an unnamed/other group.
            let (placed, solved) = dual_admitted(&make_inputs(layout, false, 64)).unwrap();
            let owners = dual_owners(4);
            for gpu in 0..2 {
                let rank_full = cfg.attention.iter().enumerate()
                    .filter(|&(i, &k)| owners[i] == gpu && k == crate::families::qwen4::Qwen4Attention::Full)
                    .count();
                let find = |group: &str| placed.items[gpu].iter().find(|i| i.group == group).map(|i| i.bytes);
                if rank_full > 0 {
                    assert_eq!(find(cuteafd_core::KV_BMS_STAGING_OWNER), Some((8 * rank_full * 64 * channels * 2) as u64));
                    assert_eq!(find(cuteafd_core::KV_BMS_LAUNCH_ROWS_OWNER), Some((4096 * channels * 2) as u64));
                    assert_eq!(find(cuteafd_core::KV_BMS_SEAL_LIST_OWNER), Some(((8 + 4096 / 64 + 8) * cuteafd_core::KV_BMS_PREPARED_SEAL_ENTRY_BYTES) as u64));
                    assert_eq!(find(cuteafd_core::KV_BMS_STAGING_SLOTS_OWNER), Some((4096 * 4) as u64));
                } else {
                    assert_eq!(find(cuteafd_core::KV_BMS_STAGING_OWNER), None);
                }
                assert!(placed.items[gpu].iter().all(|i| i.group != "other"));
            }

            // The solved host phase carries two exact immutable bank mirrors
            // plus the existing launch-slot table, not the old aggregate.
            let banks = cuteafd_core::BmsPreparedSealBanks::new(8, 4096).unwrap();
            for gpu in 0..2 {
                let prefix = format!("qwen.owner{gpu}.bms.");
                let has_full = cfg.attention.iter().enumerate()
                    .any(|(i, &kind)| owners[i] == gpu && kind == crate::families::qwen4::Qwen4Attention::Full);
                for (suffix, group, bytes) in [
                    ("prefill-seal-upload", cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER, banks.prefill_bytes),
                    ("commit-seal-upload", cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER, banks.commit_bytes),
                    ("staging-slot-upload", "staging/bms-uploads", 4096 * 4),
                ] {
                    let found = solved.facts.allocations.iter().filter(|a| a.id == format!("{prefix}{suffix}")).collect::<Vec<_>>();
                    assert_eq!(found.len(), usize::from(has_full), "{prefix}{suffix}");
                    if has_full {
                        assert_eq!((found[0].location, found[0].bytes, found[0].lifetime), (Location::PINNED, bytes, PlanLifetime::RESIDENT));
                        assert_eq!(found[0].group, group);
                    }
                }
                assert!(!solved.facts.allocations.iter().any(|a| a.id == format!("{prefix}pinned-uploads")));
            }

            // Explicit `prefill_shape` with `unit_rows < prefill_rows` sizes launch_rows,
            // staging_slots via the shared `bms_launch_rows` helper; the
            // prepared seal list stays sized for the whole admitted span.
            let shape = cuteafd_loader_placement::serving_capacity::PrefillShape { unit_rows: 2048, waves: 2 };
            let mut shaped_inputs = make_inputs(layout, false, 64);
            shaped_inputs.admission.prefill_shape = Some(shape);
            shaped_inputs.admission.prefill_rows = 4096;
            let expected_rows = crate::families::qwen4::bms_launch_rows(4096, Some(shape));
            assert_eq!(expected_rows, 2048);
            let placed_shaped = dual_placement(&shaped_inputs).unwrap();
            for gpu in 0..2 {
                let rank_full = cfg.attention.iter().enumerate()
                    .filter(|&(i, &k)| owners[i] == gpu && k == crate::families::qwen4::Qwen4Attention::Full)
                    .count();
                let find = |group: &str| placed_shaped.items[gpu].iter().find(|i| i.group == group).map(|i| i.bytes);
                if rank_full > 0 {
                    assert_eq!(find(cuteafd_core::KV_BMS_STAGING_OWNER), Some((8 * rank_full * 64 * channels * 2) as u64));
                    assert_eq!(find(cuteafd_core::KV_BMS_LAUNCH_ROWS_OWNER), Some((expected_rows * channels * 2) as u64));
                    assert_eq!(find(cuteafd_core::KV_BMS_SEAL_LIST_OWNER), Some(banks.bytes().unwrap()));
                    assert_eq!(find(cuteafd_core::KV_BMS_STAGING_SLOTS_OWNER), Some((expected_rows * 4) as u64));
                } else {
                    assert_eq!(find(cuteafd_core::KV_BMS_STAGING_OWNER), None);
                }
            }
        }
    }

    #[test]
    fn rht128_i4mr_public_admission_stays_fail_closed_and_candidate_charges_sign_tables() {
        let config = crate::plan::testing::qwen4_config(48);
        let cfg = Qwen4Config::from_hf(&config).unwrap();
        let (_dir, arenas) = dual_fixture(&config, false);
        let extra = vec![Vec::new(); 48];
        let experts = vec![None; 48];
        let gib = 1u64 << 30;
        let make_single = |kv_format: GqaRowServingLayout, mtp: bool, decode_rows: usize| QwenInputs {
            decode_graphs: true, target_pool: None, experts: None, onboard: Onboard::Auto,
            resident_weight_limit: None, loaded_weights: ResidentWeights::default(),
            arenas: Vec::new(), expert_arenas: Vec::new(), preallocation: false, future: Vec::new(),
            spark_reply_format: SparkReplyFormat::Bf16,
            context: cuteafd_loader_placement::placement::planner::Context::pinned(131_072),
            admission: QwenAdmissionInputs {
                prefill_shape: None, cfg: &cfg, layers: 48, mtp, kv_format, manifest: None,
                prefill_rows: 4096, slots: 8, mark_bytes: 0, ple: None,
                future_expert_bytes: 0, headroom: 0, decode_rows,
            },
            capacity_bytes: 96 * gib, baseline: Baseline::Measured { free_bytes: 96 * gib },
            pending_code_bytes: 0, blas_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::Native,
            max_context: 131_072, requested_pool: Some(131_072), spark_ranks: 0,
            host: QwenHost::ample(&cfg, 1, 4096).unwrap(), encoders: Default::default(),
        };
        let make_dual = |kv_format: GqaRowServingLayout, mtp: bool, decode_rows: usize| QwenDualInputs {
                attention: cuteafd_loader_placement::placement::AttentionPlacement::Layers,
            decode_graphs: true, target_pool: None, experts: None,
            blas_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::Native,
            resident_weight_limit: None, context: cuteafd_loader_placement::placement::planner::Context::pinned(131_072),
            admission: QwenAdmissionInputs {
                prefill_shape: None, cfg: &cfg, layers: 48, mtp, kv_format, manifest: None,
                prefill_rows: 4096, slots: 8, mark_bytes: 0, ple: None,
                future_expert_bytes: 0, headroom: 0, decode_rows,
            },
            owner_manifests: [None, None],
            gpus: [GpuBudget { capacity_bytes: 96 * gib, reserve_bytes: 0,
                baseline: Baseline::Measured { free_bytes: 96 * gib } }; 2],
            arenas: &arenas, layer_experts: &experts, layer_extra: &extra,
            fixed: Vec::new(), tp2_workspace: [0; 2], pending_code_bytes: [0; 2],
            mark_slots: 8, max_context: 131_072, requested_pool: Some(131_072),
            spark_ranks: 0, onboard: Onboard::Auto,
            host: QwenHost::ample(&cfg, 2, 4096).unwrap(), encoders: Default::default(),
        };

        // 1. Public admission stays fail-closed (NeedsBmsRollout) for BOTH i4mr and i8:i4mr.
        for rotated in [GqaRowServingLayout::I4mr, GqaRowServingLayout::I8I4mr] {
            let err1 = QwenSingle::new(&make_single(rotated, false, 64)).err().expect("public single must refuse");
            assert!(err1.to_string().contains("BMS page format"), "{rotated}: {err1}");
            let err2 = QwenDual::new(&make_dual(rotated, false, 64)).err().expect("public dual must refuse");
            assert!(err2.to_string().contains("BMS page format"), "{rotated}: {err2}");
        }

        // 2. Private candidate refuses i8:i4mr, native MTP, and DECODE_ROWS > 64.
        assert!(QwenSingle::new_bms_candidate(&make_single(GqaRowServingLayout::I8I4mr, false, 64)).is_err());
        assert!(QwenDual::new_bms_candidate(&make_dual(GqaRowServingLayout::I8I4mr, false, 64)).is_err());
        assert!(QwenSingle::new_bms_candidate(&make_single(GqaRowServingLayout::I4mr, true, 64)).is_err());
        assert!(QwenSingle::new_bms_candidate(&make_single(GqaRowServingLayout::I4mr, false, 128)).is_err());
        assert!(QwenDual::new_bms_candidate(&make_dual(GqaRowServingLayout::I4mr, true, 64)).is_err());
        assert!(QwenDual::new_bms_candidate(&make_dual(GqaRowServingLayout::I4mr, false, 128)).is_err());

        // 3. Private single-RTX i4mr admits exact 6,144 B RHT-128 sign tables (other_bytes == 0)
        //    and load-only pinned staging (0 B at Growth); unrotated i4m charges 0 B RHT-128.
        let (placed1, solved1) = admitted_bms_candidate(&make_single(GqaRowServingLayout::I4mr, false, 64)).unwrap();
        let signs1 = placed1.items[0].iter().find(|i| i.group == cuteafd_core::RHT128_SIGN_TABLES_OWNER)
            .expect("single i4mr must charge rht128-sign-tables");
        assert_eq!(signs1.bytes, 6_144);
        let bd1 = cuteafd_loader_placement::placement::reserve::breakdown(
            "rtx0", cuteafd_core::memory_policy::DeviceKind::Gpu, 96 * gib, 0, &placed1.items[0],
        );
        assert_eq!(bd1.other_bytes, 0, "rht128-sign-tables must not land in other_bytes");
        assert!(bd1.reserve.iter().any(|c| c.name == cuteafd_core::RHT128_SIGN_TABLES_OWNER && c.bytes == 6_144));
        let load_upload = solved1.facts.allocations.iter().find(|a| a.group == "shared/rht128-upload")
            .expect("single i4mr must charge load-only rht128 upload");
        assert_eq!((load_upload.location, load_upload.bytes, load_upload.lifetime),
            (Location::PINNED, 6_144, PlanLifetime { first: Phase::Load, last: Phase::Load }));

        let (unrot1, solved_unrot1) = admitted(&make_single(GqaRowServingLayout::I4m, false, 64)).unwrap();
        assert!(!unrot1.items[0].iter().any(|i| i.group == cuteafd_core::RHT128_SIGN_TABLES_OWNER));
        assert!(!solved_unrot1.facts.allocations.iter().any(|a| a.group == "shared/rht128-upload"));

        // 4. Private 2-RTX i4mr splits 6,144 B across ranks (3,072 + 3,072 on 24/24 split), other_bytes == 0.
        let (placed2, solved2) = dual_admitted_bms_candidate(&make_dual(GqaRowServingLayout::I4mr, false, 64)).unwrap();
        let r0_signs = placed2.items[0].iter().find(|i| i.group == cuteafd_core::RHT128_SIGN_TABLES_OWNER).unwrap().bytes;
        let r1_signs = placed2.items[1].iter().find(|i| i.group == cuteafd_core::RHT128_SIGN_TABLES_OWNER).unwrap().bytes;
        assert_eq!((r0_signs, r1_signs, r0_signs + r1_signs), (3_072, 3_072, 6_144));
        for gpu in 0..2 {
            let bd = cuteafd_loader_placement::placement::reserve::breakdown(
                format!("rtx{gpu}"), cuteafd_core::memory_policy::DeviceKind::Gpu, 96 * gib, 0, &placed2.items[gpu],
            );
            assert_eq!(bd.other_bytes, 0);
        }
        assert_eq!(
            solved2.facts.allocations.iter()
                .filter(|a| a.group == "shared/rht128-upload" && a.lifetime == PlanLifetime { first: Phase::Load, last: Phase::Load })
                .map(|a| a.bytes)
                .sum::<u64>(),
            6_144
        );
    }

    /// Regression for #792 on FlashNext (`QwenSingle` and `QwenDual`): state/marks
    /// (with MTP-off omitting `qwen4/mtp-drafts` and `decode_rows=128` scaling
    /// commit + drafts without constant-64 misattribution), per-rank Spark intake,
    /// dual residual hops, RTX vision weights/scratch, `qwen.selector.output`,
    /// and dynamic pooled sub-MiB rounding on both GPUs.
    #[test]
    fn single_and_dual_granularity_covers_transport_state_marks_vision_and_sub_mib_pool() {
        use cuteafd_loader_placement::{placement::planner::independent_backing_slack, placement::planner::SM120_ALLOCATION_GRANULARITY_BYTES as PAGE, placement::planner::SM120_SHARED_REQUEST_BYTES as SMALL, placement::planner::SUB_MIB_POOL_GROUP};
        let config = crate::plan::testing::qwen4_config(4);
        let cfg = Qwen4Config::from_hf(&config).unwrap();
        let vis_w = encoder::qwen_vision_weight_bytes(cfg.hidden);
        let vis_s = encoder::qwen_vision_scratch_bytes(cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS as u64, cfg.hidden);

        // 1. QwenSingle: 1× RTX + 2 Sparks + marks + RTX vision (MTP off).
        let mut s_inputs = single_inputs(&cfg, Baseline::Planned { context_bytes: 0, loaded_bytes: 0 },
            2, Some(131_072), ResidentWeights(0), None);
        s_inputs.admission.prefill_rows = 2752;
        s_inputs.admission.mark_bytes = 51_838_976; // non-2 MiB multiple
        s_inputs.encoders = QwenEncoders {
            candidates: vec![cuteafd_loader_plan::plan::encoder::EncoderPlacement {
                kind: cuteafd_loader_plan::plan::encoder::EncoderKind::Rtx { gpu: 0 },
                weights: vis_w, scratch: vis_s, replicas: vec![], reason: "rtx0".into(), shortfall: 0,
            }],
            media_cache: 0, spark_budgets: vec![],
        };
        let s_solved = admitted(&s_inputs).unwrap().1;
        let find_tail = |plan: &ResolvedPlan, id: &str| plan.facts.allocation_granularity.iter()
            .find(|g| g.id == id).map(|g| g.bytes().unwrap());
        // Pin exact `state` request list when MTP is off: NO phantom 16 KiB `qwen4/mtp-drafts`!
        let state_owner = s_solved.facts.allocations.iter().find(|a| a.group == "state").unwrap();
        let expected_state_reqs = qwen_single_state_requests(&s_inputs.admission).unwrap();
        // The one full layer's index record is 16 KiB too.
        let drafts_sized = |requests: &[u64]| requests.iter().filter(|&&bytes| bytes == 64 * 64 * 4).count();
        assert_eq!(drafts_sized(&expected_state_reqs), 1,
            "MTP-off QwenSingle state requests must omit 16 KiB mtp-drafts: {expected_state_reqs:?}");
        assert!(expected_state_reqs.contains(&(3 * 64 * 4)), "commit tables (768 B) present");
        assert_eq!(expected_state_reqs.iter().sum::<u64>(), state_owner.bytes);
        let state_tail = s_solved.facts.allocation_granularity.iter()
            .find(|g| g.id == format!("{}.tail", state_owner.id))
            .expect("QwenSingle state request list tail");
        assert_eq!(state_tail.requests(), expected_state_reqs);
        assert_eq!(state_tail.bytes().unwrap(), independent_backing_slack(expected_state_reqs.iter().copied()).unwrap());
        assert_eq!(find_tail(&s_solved, "qwen.spark.intake.tail"),
            Some(independent_backing_slack(
                cuteafd_loader_placement::serving_capacity::prefill_return_requests_with_format(
                    1, 2752, 2, cfg.hidden as u64, SparkReplyFormat::Bf16).unwrap()
            ).unwrap()));
        assert_eq!(find_tail(&s_solved, "qwen.encoder.0.weights.tail"), Some(independent_backing_slack([vis_w]).unwrap()));
        assert_eq!(find_tail(&s_solved, "qwen.encoder.0.scratch.tail"), Some(independent_backing_slack([vis_s]).unwrap()));
        let marks_owner = s_solved.facts.allocations.iter().find(|a| a.group == "marks").unwrap();
        assert_eq!(find_tail(&s_solved, &format!("{}.tail", marks_owner.id)),
            Some(independent_backing_slack([51_838_976]).unwrap()));
        assert!(s_solved.facts.allocations.iter().any(|a| a.id == "qwen.selector.output" && a.bytes == 64 * 12));
        // Pin exact Ready sub-MiB pool requested sum and tail bytes on QwenSingle.
        let s_pool = s_solved.facts.allowances.iter().find(|a|
            a.location == Location::coordinator(0)
                && a.lifetime == PlanLifetime { first: Phase::Ready, last: Phase::Ready }
                && a.source.starts_with(SUB_MIB_POOL_GROUP))
            .expect("QwenSingle Ready sub-MiB pool");
        let s_backed: std::collections::BTreeSet<&str> = s_solved.facts.allocation_granularity.iter()
            .filter(|g| g.location == Location::coordinator(0))
            .flat_map(|g| g.backings.iter().map(|b| b.backing.as_str()))
            .collect();
        let s_small_from_tails: u64 = s_solved.facts.allocation_granularity.iter()
            .filter(|g| g.location == Location::coordinator(0)
                && g.evidence == cuteafd_loader_placement::placement::planner::GranularityEvidence::IndependentLarge)
            .flat_map(|g| g.requests().into_iter().filter(|&b| b <= SMALL))
            .sum();
        let s_small_unbacked: u64 = s_solved.facts.allocations.iter()
            .filter(|a| a.view.is_none()
                && a.location == Location::coordinator(0)
                && !matches!(a.category, Category::Runtime | Category::Reserved)
                && !s_backed.contains(a.id.as_str())
                && a.bytes <= SMALL)
            .map(|a| a.bytes)
            .sum();
        let s_expected_small = s_small_from_tails + s_small_unbacked;
        let s_expected_tail = s_expected_small.div_ceil(PAGE) * PAGE - s_expected_small;
        assert_eq!(s_pool.bytes, s_expected_tail, "QwenSingle Ready pool tail ({})", s_pool.source);
        assert!(s_pool.source.contains(&format!(", {s_expected_small} B;")),
            "QwenSingle Ready pool requested sum: {}", s_pool.source);

        // 1b. QwenSingle with MTP enabled includes `64 * cap * 4` (`16,384 B`) in state requests.
        let mut mtp_config = crate::plan::testing::qwen4_config(4);
        mtp_config["text_config"]["mtp_num_hidden_layers"] = serde_json::json!(1);
        let mtp_cfg = Qwen4Config::from_hf(&mtp_config).unwrap();
        let mut s_mtp_inputs = single_inputs(&mtp_cfg, Baseline::Planned { context_bytes: 0, loaded_bytes: 0 },
            0, Some(131_072), ResidentWeights(0), None);
        s_mtp_inputs.admission.mtp = true;
        let s_mtp_reqs = qwen_single_state_requests(&s_mtp_inputs.admission).unwrap();
        assert_eq!(drafts_sized(&s_mtp_reqs), 2, "MTP-on QwenSingle includes 16 KiB mtp-drafts");
        let s_mtp_solved = admitted(&s_mtp_inputs).unwrap().1;
        let s_mtp_state = s_mtp_solved.facts.allocations.iter().find(|a| a.group == "state").unwrap();
        assert_eq!(s_mtp_reqs.iter().sum::<u64>(), s_mtp_state.bytes);

        // 2. QwenDual: 2× RTX + 2 Sparks at 2752 rows (MTP off: no phantom `owner0.mtp.pending`,
        // nonzero hop & spark-intake tails + both GPUs pooled).
        let (_dir, arenas) = dual_fixture(&config, false);
        let extra = vec![Vec::new(); 4];
        let experts = vec![None; 4];
        let gib = 1u64 << 30;
        let d_inputs = QwenDualInputs {
                attention: cuteafd_loader_placement::placement::AttentionPlacement::Layers,
            decode_graphs: true, target_pool: None, experts: Some(hybrid_fixture(2, 4)),
            blas_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::Native,
            resident_weight_limit: None, context: cuteafd_loader_placement::placement::planner::Context::pinned(131_072),
            admission: QwenAdmissionInputs {
                prefill_shape: None, cfg: &cfg, layers: 4, mtp: false,
                kv_format: GqaRowServingLayout::Bf16, manifest: None, prefill_rows: 2752, slots: 16,
                mark_bytes: 0, ple: None, future_expert_bytes: 0, headroom: 0, decode_rows: 64,
            },
            owner_manifests: [None; 2],
            gpus: [GpuBudget { capacity_bytes: 96 * gib, reserve_bytes: 0,
                baseline: Baseline::Measured { free_bytes: 96 * gib } }; 2],
            arenas: &arenas, layer_experts: &experts, layer_extra: &extra, fixed: Vec::new(),
            tp2_workspace: [1 << 20; 2], pending_code_bytes: [0; 2], mark_slots: 18,
            max_context: 131_072, requested_pool: Some(131_072), spark_ranks: 2, onboard: Onboard::Auto,
            host: QwenHost::ample(&cfg, 2, 2752).unwrap(),
            encoders: QwenEncoders {
                candidates: vec![cuteafd_loader_plan::plan::encoder::EncoderPlacement {
                    kind: cuteafd_loader_plan::plan::encoder::EncoderKind::Rtx { gpu: 1 },
                    weights: vis_w, scratch: vis_s, replicas: vec![], reason: "rtx1".into(), shortfall: 0,
                }],
                media_cache: 0, spark_budgets: vec![],
            },
        };
        let d_solved = dual_admitted(&d_inputs).unwrap().1;
        assert!(d_solved.facts.allocations.iter().all(|a| a.id != "qwen.owner0.mtp.pending"),
            "MTP-off QwenDual must not emit phantom qwen.owner0.mtp.pending");
        assert!(d_solved.facts.allocation_granularity.iter().all(|g| g.id != "qwen.owner0.mtp.pending.tail"),
            "MTP-off QwenDual must not emit phantom qwen.owner0.mtp.pending.tail");
        for gpu in 0..2 {
            assert!(find_tail(&d_solved, &format!("qwen.owner{gpu}.hops.tail")).is_some_and(|b| b > 0),
                "dual 2752-row residual hops tail on rtx{gpu}");
            let pool = d_solved.facts.allowances.iter().find(|a|
                a.location == Location::coordinator(gpu as u8)
                    && a.lifetime == PlanLifetime { first: Phase::Ready, last: Phase::Ready }
                    && a.source.starts_with(SUB_MIB_POOL_GROUP))
                .expect("dual Ready sub-MiB pool on both ranks");
            let requested: u64 = pool.source.split(" requests, ").nth(1).unwrap()
                .split(" B;").next().unwrap().parse().unwrap();
            assert_eq!(pool.bytes, requested.div_ceil(PAGE) * PAGE - requested);
        }
        assert_eq!(find_tail(&d_solved, "qwen.spark.intake.0.tail"),
            Some(independent_backing_slack(
                cuteafd_loader_placement::serving_capacity::prefill_return_requests_with_format(
                    1, 2752, 2, cfg.hidden as u64, SparkReplyFormat::Bf16).unwrap()
            ).unwrap()));
        assert_eq!(find_tail(&d_solved, "qwen.encoder.0.weights.tail"), Some(independent_backing_slack([vis_w]).unwrap()));
        assert_eq!(find_tail(&d_solved, "qwen.encoder.0.scratch.tail"), Some(independent_backing_slack([vis_s]).unwrap()));
        assert!(d_solved.facts.allocations.iter().any(|a| a.id == "qwen.selector.output" && a.bytes == 64 * 12));

        // 3. QwenDual at `decode_rows = 128` (MTP off AND MTP on):
        // verifies commit tables scale to `3 * 128 * 4 = 1,536 B` without subtracting constant 64
        // (no 768 B misattribution into `mtp_drafts`).
        let mut d128_off = d_inputs;
        d128_off.admission.decode_rows = 128;
        let d128_off_solved = dual_admitted(&d128_off).unwrap().1;
        assert!(d128_off_solved.facts.allocations.iter().all(|a| a.id != "qwen.owner0.mtp.pending"),
            "MTP-off QwenDual at 128 decode rows must not emit 768 B phantom mtp.pending");
        for gpu in 0..2 {
            assert!(d128_off_solved.facts.allocations.iter()
                .any(|a| a.id == format!("qwen.owner{gpu}.commit") && a.bytes == 3 * 128 * 4));
        }

        let (_mtp_dir, mtp_arenas) = dual_fixture(&mtp_config, true);
        let d128_mtp = QwenDualInputs {
                attention: cuteafd_loader_placement::placement::AttentionPlacement::Layers,
            decode_graphs: true, target_pool: None, experts: Some(hybrid_fixture(2, 4)),
            blas_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::Native,
            resident_weight_limit: None, context: cuteafd_loader_placement::placement::planner::Context::pinned(131_072),
            admission: QwenAdmissionInputs {
                prefill_shape: None, cfg: &mtp_cfg, layers: 4, mtp: true,
                kv_format: GqaRowServingLayout::Bf16, manifest: None, prefill_rows: 2752, slots: 16,
                mark_bytes: 0, ple: None, future_expert_bytes: 0, headroom: 0, decode_rows: 128,
            },
            owner_manifests: [None; 2],
            gpus: [GpuBudget { capacity_bytes: 96 * gib, reserve_bytes: 0,
                baseline: Baseline::Measured { free_bytes: 96 * gib } }; 2],
            arenas: &mtp_arenas, layer_experts: &experts, layer_extra: &extra, fixed: Vec::new(),
            tp2_workspace: [1 << 20; 2], pending_code_bytes: [0; 2], mark_slots: 18,
            max_context: 131_072, requested_pool: Some(131_072), spark_ranks: 2, onboard: Onboard::Auto,
            host: QwenHost::ample(&mtp_cfg, 2, 2752).unwrap(),
            encoders: QwenEncoders::default(),
        };
        let d128_mtp_solved = dual_admitted(&d128_mtp).unwrap().1;
        let expected_seq_pending = 64 * (mtp_cfg.hc_count * mtp_cfg.hidden) as u64 * 2 * 16;
        let expected_drafts = 64 * 128 * 4; // 32,768 B (NOT 33,536 B!)
        let mtp_pending_owner = d128_mtp_solved.facts.allocations.iter()
            .find(|a| a.id == "qwen.owner0.mtp.pending")
            .expect("MTP-on QwenDual 128-row mtp.pending");
        let expected_tails = 2 * 784 * 16;
        assert_eq!(mtp_pending_owner.bytes, expected_seq_pending + expected_tails + expected_drafts);
        let mtp_pending_tail = d128_mtp_solved.facts.allocation_granularity.iter()
            .find(|g| g.id == "qwen.owner0.mtp.pending.tail")
            .expect("MTP-on QwenDual 128-row mtp.pending.tail");
        assert_eq!(mtp_pending_tail.requests(), vec![expected_seq_pending, expected_tails, expected_drafts]);
    }

    #[test]
    fn qwen4_spark_kv_components_and_dmabuf_admission_stay_exact() -> anyhow::Result<()> {
        use cuteafd_core::remote_arena::{
            plan_spark_kv_tier_vaults, DMABUF_AFFINE_OVERALLOC_BYTES, REMOTE_ARENA_DMABUF_ALIGN,
        };
        use cuteafd_loader_placement::placement::planner::SM120_ALLOCATION_GRANULARITY_BYTES as PAGE;

        let config = crate::plan::testing::qwen4_config(4);
        let cfg = Qwen4Config::from_hf(&config)?;
        let full_layers: usize = cfg
            .attention
            .iter()
            .filter(|&&a| a == crate::families::qwen4::Qwen4Attention::Full)
            .count();
        assert!(full_layers > 0);

        // 1. `qwen4_spark_kv_components` across 1-GPU Whole, 2-GPU Layers, and 2-GPU Heads
        //    for non-BMS (Fp8, Bf16) and BMS (I4m, I8I4m), plus zero-slack Spark vault sizing.
        for kv_format in [
            GqaRowServingLayout::Fp8,
            GqaRowServingLayout::Bf16,
            GqaRowServingLayout::I4m,
            GqaRowServingLayout::I8I4m,
        ] {
            let single = qwen4_spark_kv_components(&cfg, &vec![0; cfg.layers], false, kv_format)?;
            assert_eq!(single.len(), 2);
            assert_eq!(single[0].0 as usize, full_layers);
            assert_eq!(single[0].1.page_bytes, 4 * cfg.kv_page_bytes(kv_format) as u64);
            assert_eq!(single[0].1.records_per_page, QWEN_UNIT_ROWS as u64);
            assert_eq!(single[1].0 as usize, full_layers);
            assert_eq!(single[1].1.page_bytes, 64 * 128 * 2);

            let dual_layers =
                qwen4_spark_kv_components(&cfg, &dual_owners(cfg.layers), false, kv_format)?;
            let total_kv_banks: u32 = dual_layers
                .iter()
                .filter(|(_, p)| p.page_bytes == single[0].1.page_bytes)
                .map(|(b, _)| *b)
                .sum();
            let total_pool_banks: u32 = dual_layers
                .iter()
                .filter(|(_, p)| p.page_bytes == 64 * 128 * 2)
                .map(|(b, _)| *b)
                .sum();
            assert_eq!(total_kv_banks as usize, full_layers);
            assert_eq!(total_pool_banks as usize, full_layers);

            let dual_heads =
                qwen4_spark_kv_components(&cfg, &vec![0; cfg.layers], true, kv_format)?;
            let half_cfg = cfg.tp2_half()?;
            assert_eq!(dual_heads.len(), 4);
            assert_eq!(dual_heads[0].0 as usize, full_layers);
            assert_eq!(dual_heads[0].1.page_bytes, 4 * half_cfg.kv_page_bytes(kv_format) as u64);
            assert_eq!(dual_heads[2].0 as usize, full_layers);

            let leftovers = vec![16u64 << 30; 2];
            let plan = plan_spark_kv_tier_vaults(
                &leftovers,
                None,
                REMOTE_ARENA_DMABUF_ALIGN as u64,
                QWEN_UNIT_ROWS as u16,
                &single,
            )
            .map_err(|e| anyhow::anyhow!("{e}"))?;
            assert!(plan.per_rank_arena_bytes > 0 && plan.complete_vault_tokens > 0);
            assert_eq!(plan.per_rank_arena_bytes % (2 << 20), 0);
        }

        // 2. `admitted_with_dmabuf` on `QwenSingle` charges exact `+ DMABUF_AFFINE_OVERALLOC_BYTES`
        //    per full-attention KV arena before SM120 2 MiB rounding while default `dmabuf_kv=false`
        //    matches `admitted` bit-for-bit.
        let s_inputs = single_inputs(
            &cfg,
            Baseline::Planned { context_bytes: 0, loaded_bytes: 0 },
            2,
            Some(131_072),
            ResidentWeights(0),
            None,
        );
        let (p_off, s_off) = admitted(&s_inputs)?;
        let (p_off2, s_off2) = admitted_with_dmabuf(&s_inputs, false)?;
        assert_eq!(p_off.pool_tokens, p_off2.pool_tokens);
        assert_eq!(s_off.facts.allocations, s_off2.facts.allocations);

        let (p_on, s_on) = admitted_with_dmabuf(&s_inputs, true)?;
        assert_eq!(p_on.pool_tokens, p_off.pool_tokens);
        let kv_off: Vec<&Allocation> = s_off
            .facts
            .allocations
            .iter()
            .filter(|a| {
                a.id.starts_with("qwen.records.")
                    && a.id != "qwen.records.metadata"
                    && a.bytes > 0
                    && a.view.is_none()
            })
            .collect();
        let kv_on: Vec<&Allocation> = s_on
            .facts
            .allocations
            .iter()
            .filter(|a| {
                a.id.starts_with("qwen.records.")
                    && a.id != "qwen.records.metadata"
                    && a.bytes > 0
                    && a.view.is_none()
            })
            .collect();
        assert_eq!(kv_off.len(), full_layers);
        assert_eq!(kv_on.len(), full_layers);
        for (a_off, a_on) in kv_off.iter().zip(&kv_on) {
            assert_eq!(a_off.id, a_on.id);
            let units = p_off.pool_tokens / QWEN_UNIT_ROWS as u64;
            let raw_unit = 4 * cfg.kv_page_bytes(s_inputs.admission.kv_format) as u64 + 64 * 128 * 2;
            let expected_off = (units * raw_unit).div_ceil(PAGE) * PAGE;
            let expected_on =
                (units * raw_unit + DMABUF_AFFINE_OVERALLOC_BYTES as u64).div_ceil(PAGE) * PAGE;
            assert_eq!(a_off.bytes, expected_off);
            assert_eq!(a_on.bytes, expected_on);
        }
        Ok(())
    }
}
