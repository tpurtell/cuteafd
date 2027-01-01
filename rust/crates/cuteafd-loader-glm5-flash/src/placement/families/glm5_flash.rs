//! GLM Flash admission before weights: planner and runtime differ only in baseline.
use crate::{families::glm5_flash::GlmNextAttention, families::glm5_flash::GlmNextConfig, families::glm5_flash::resident::GlmfRepresentation, families::glm5_flash::resident::GlmfResidentRank};
use crate::serving_capacity as cache;
use crate::serving_capacity::glmf_graphs;
use cuteafd_loader_placement::placement::*;
use cuteafd_core::memory_layout::{Basis, Category};


pub mod admission;

const DEFAULT_ATTENTION_PLAN_ROWS: usize = 8;

/// Keep the target's sparse MLA reduction tree fixed across drafter configurations.
/// Preserve the eight-row DFlash2 recipe even for serial decode. Both m64 and
/// m128 select scratch from this same 64-row numerical domain before admission.
pub fn target_attention_plan(active_drafts: Option<usize>, override_rows: Option<usize>)
    -> Result<cuteafd_core::coordinator_programs::AttentionReductionPlan,
        cuteafd_core::coordinator_programs::AttentionPlanError> {
    cuteafd_core::coordinator_programs::AttentionReductionPlan::new(
        cache::GLMF_DECODE_ROWS as usize, active_drafts, Some(override_rows.unwrap_or(DEFAULT_ATTENTION_PLAN_ROWS)))
}

/// Two-GPU attention placement of GLM Flash's MLA layers and the `context` programs' scratch.
/// `context` (PLAN.md "v3 attention placement without latent replication", GLM Flash DSA):
/// projections head-split, every 256-token allocation unit of the MLA records and pool keys on
/// one GPU (logical unit `u` on GPU `u % 2`), decode/verify exchanging q / candidates / partials
/// and merging by LSE, prefill gathering the history into a staging view. Explicit `layers`
/// gives complete MLA attention and caches to alternating owners, keeping KDA and FFNs split.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GlmfAttention {
    pub selector_tile: Option<cuteafd_core::coordinator_programs::scored_decode::ScoredDecodeTile>,
    pub mode: AttentionPlacement,
    pub first_owner: u8,
    pub topk_scratch: u64,
    pub partial_scratch: u64,
}

/// Programs `context` needs beside the split partials (any `_s<N>` variant of both head halves).
pub const CONTEXT_PROGRAMS: [&str; 6] = ["glmf_scored_index_topk_decode_m64", "glmf_dsa_candidate_merge",
    "glmf_lse_combine2", "glmf_paged_staging_gather_kv", "glmf_paged_staging_gather_index",
    "glmf_index_expand_owned"];

/// Every attention mode uses the shared executor's admitted wave policy.
pub fn admitted_prefill_waves(_mode: AttentionPlacement, requested: u64) -> Result<u64, PlacementError> {
    validate_layer_pipeline_lanes(requested, requested as usize)
        .map_err(|_| PlacementError::Inventory("GLM Flash executor needs shared-policy prefill units"))?;
    Ok(requested)
}

/// The `context` programs (beside the split partials), for the fail-closed
/// reason when a build's manifest lacks them (issue #202).
pub fn context_program_list() -> String {
    context_program_list_rows(cache::GLMF_DECODE_ROWS)
}

/// [`context_program_list`] at explicit decode capacity `decode_rows` (64 or 128).
pub fn context_program_list_rows(decode_rows: u64) -> String {
    let mut names: Vec<String> = CONTEXT_PROGRAMS.iter().map(|n| (*n).to_string()).collect();
    names.extend(["glmf2_kda_commit_c", "glmf_index_producer_c_m64", "glmf_index_producer_c_m4096",
        "glmf_sparse_mla_partial_h0_s*_m64", "glmf_sparse_mla_partial_h32_s*_m64"].map(str::to_string));
    if decode_rows > cache::GLMF_DECODE_ROWS {
        names.extend([
            "glmf_scored_index_topk_decode_m128",
            "glmf2_kda_commit_c_m128",
            "glmf_index_producer_c_m128",
            "glmf_sparse_mla_partial_h0_s*_m128",
            "glmf_sparse_mla_partial_h32_s*_m128",
        ].map(str::to_string));
    }
    names.join(", ")
}

/// The `context` programs of a build and their scratch (`lookup`: name -> scratch bytes), or None
/// when it lacks any of them (a chosen `context` then fails closed).
/// Needs the head split's compact commit too.
pub fn context_programs<'n>(names: impl IntoIterator<Item = &'n str> + Clone,
    lookup: impl Fn(&str) -> Option<u64>) -> Option<GlmfAttention> {
    context_programs_rows(names, lookup, cache::GLMF_DECODE_ROWS)
}

/// [`context_programs`] at explicit decode capacity `decode_rows` (64 or 128).
pub fn context_programs_rows<'n>(names: impl IntoIterator<Item = &'n str> + Clone,
    lookup: impl Fn(&str) -> Option<u64>, decode_rows: u64) -> Option<GlmfAttention> {
    let partial = |begin: usize, rows: usize| names.clone().into_iter()
        .filter(|n| cuteafd_core::coordinator_programs::is_attention_partial(n, "glmf", "sparse_mla", "", begin, rows))
        .filter_map(&lookup).max();
    CONTEXT_PROGRAMS.iter().chain(&["glmf2_kda_commit_c", "glmf_index_producer_c_m64", "glmf_index_producer_c_m4096"])
        .all(|n| lookup(n).is_some()).then_some(())?;
    let mut topk_scratch = lookup(CONTEXT_PROGRAMS[0])?;
    let mut partial_scratch = partial(0, 64)?.max(partial(32, 64)?);
    if decode_rows > cache::GLMF_DECODE_ROWS {
        for required in ["glmf_scored_index_topk_decode_m128", "glmf2_kda_commit_c_m128", "glmf_index_producer_c_m128"] {
            lookup(required)?;
        }
        topk_scratch = topk_scratch.max(lookup("glmf_scored_index_topk_decode_m128")?);
        partial_scratch = partial_scratch.max(partial(0, 128)?).max(partial(32, 128)?);
    }
    Some(GlmfAttention { selector_tile: None, mode: AttentionPlacement::Context, first_owner: 0,
        topk_scratch, partial_scratch })
}

/// The `context` programs a manifest carries (PROGRAMS.json), as [`context_programs`].
pub fn manifest_context(manifest: &serde_json::Value) -> Option<GlmfAttention> {
    manifest_context_rows(manifest, cache::GLMF_DECODE_ROWS)
}

/// [`manifest_context`] at explicit decode capacity `decode_rows` (64 or 128).
pub fn manifest_context_rows(manifest: &serde_json::Value, decode_rows: u64) -> Option<GlmfAttention> {
    let programs = manifest["programs"].as_array()?;
    let names = programs.iter().filter_map(|p| p["name"].as_str());
    let mut context = context_programs_rows(names, |name| programs.iter().find(|p| p["name"].as_str() == Some(name))
        .map(|p| p["scratch_bytes_at_capacity"]["scratch"].as_u64().unwrap_or(0)), decode_rows)?;
    let topk_name = if decode_rows > cache::GLMF_DECODE_ROWS {
        "glmf_scored_index_topk_decode_m128"
    } else {
        CONTEXT_PROGRAMS[0]
    };
    context.selector_tile = cuteafd_core::coordinator_programs::scored_decode::ScoredDecodeTile::from_geometry(
        &programs.iter().find(|p| p["name"] == topk_name)?["geometry"]).ok()?;
    Some(context)
}

/// Whether an FP8 launch takes `name`'s plan-selected scratch: its own programs, the `_m128` ones
/// with wide decode (`wide`) and the `glmf2_` shares with a second GPU (`split`). Another MLA
/// record's recipe is never read, so it cannot fail or change an FP8 launch.
pub fn recipe_program(name: &str, wide: bool, split: bool) -> bool {
    let base = name.strip_suffix("_live").unwrap_or(name);
    let stem = base.strip_suffix("_bf16").unwrap_or(base);
    cuteafd_core::coordinator_programs::fp8_base_record(base) == cuteafd_core::MlaKvLayout::Fp8
        && (wide || !stem.ends_with("_m128"))
        && (stem.starts_with("glmf_") || (split && stem.starts_with("glmf2_")))
}

/// Context admission selects the same partial program as runtime, not the largest exported variant.
pub fn manifest_context_for_plan(manifest: &serde_json::Value, heads: usize, sms: usize,
    plan: &cuteafd_core::coordinator_programs::AttentionReductionPlan) -> anyhow::Result<Option<GlmfAttention>> {
    manifest_context_for_plan_rows(manifest, heads, sms, plan, cache::GLMF_DECODE_ROWS)
}

/// [`manifest_context_for_plan`] at explicit decode capacity `decode_rows` (64 or 128).
pub fn manifest_context_for_plan_rows(manifest: &serde_json::Value, heads: usize, sms: usize,
    plan: &cuteafd_core::coordinator_programs::AttentionReductionPlan, decode_rows: u64) -> anyhow::Result<Option<GlmfAttention>> {
    let Some(mut context) = manifest_context_rows(manifest, decode_rows) else { return Ok(None) };
    let mut scratch = 0;
    let caps: &[usize] = if decode_rows > cache::GLMF_DECODE_ROWS { &[64, 128] } else { &[64] };
    for &cap in caps {
        for begin in [0, heads / 2] {
            let Ok(name) = cuteafd_core::coordinator_programs::attention_partial_program(
                manifest, "glmf", "", begin, cap, sms, plan) else { return Ok(None) };
            let bytes = crate::serving_capacity::glmf_manifest_scratch(manifest)(&name)
                .ok_or_else(|| anyhow::anyhow!("selected Flash context partial missing: {name}"))?;
            scratch = scratch.max(bytes);
        }
    }
    context.partial_scratch = scratch;
    Ok(Some(context))
}

/// Resolve the same per-card numerical recipes for serving and plan admission.
pub fn manifest_context_for_cards(manifest: &serde_json::Value, heads: usize, sms: &[usize],
    plan: cuteafd_core::coordinator_programs::AttentionReductionPlan) -> anyhow::Result<Option<GlmfAttention>> {
    manifest_context_for_cards_rows(manifest, heads, sms, plan, cache::GLMF_DECODE_ROWS)
}

/// [`manifest_context_for_cards`] at explicit decode capacity `decode_rows` (64 or 128).
pub fn manifest_context_for_cards_rows(manifest: &serde_json::Value, heads: usize, sms: &[usize],
    plan: cuteafd_core::coordinator_programs::AttentionReductionPlan, decode_rows: u64) -> anyhow::Result<Option<GlmfAttention>> {
    let mut context: Option<GlmfAttention> = None;
    let wide = decode_rows > cache::GLMF_DECODE_ROWS;
    for &sm_count in sms {
        let mut selected = manifest.clone();
        cuteafd_core::coordinator_programs::select_card_plans(&mut selected, sm_count.try_into()?)?;
        cuteafd_core::coordinator_programs::select_core_view_plans(&mut selected, plan,
            |name| recipe_program(name, wide, true))?;
        let Some(card) = manifest_context_for_plan_rows(&selected, heads, sm_count, &plan, decode_rows)? else { return Ok(None) };
        context = Some(match context {
            Some(previous) => GlmfAttention { topk_scratch: previous.topk_scratch.max(card.topk_scratch),
                partial_scratch: previous.partial_scratch.max(card.partial_scratch), ..card },
            None => card,
        });
    }
    Ok(context)
}

/// The MLA placement a GLM Flash engine on `gpus` GPUs serves: `requested` (None: auto), checked
/// against the build's `context` programs. Auto is `context` on two GPUs, as `ExecutorModes::check_attention`
/// records for this family; without context programs auto uses whole MLA owners (`layers`).
/// Explicit `context` still fails closed naming the programs. One GPU and explicit `heads` stay heads.
pub fn resolve_attention(requested: Option<AttentionPlacement>, gpus: usize, programs: Option<GlmfAttention>)
    -> Result<GlmfAttention, PlacementError> {
    let heads = GlmfAttention { mode: AttentionPlacement::Heads, ..programs.unwrap_or_default() };
    let refuse = |mode, reason| Err(PlacementError::AttentionPlacement { family: "glm5_flash", mode, reason });
    let context = |p: GlmfAttention| GlmfAttention { mode: AttentionPlacement::Context, ..p };
    let missing = || Err(PlacementError::MissingContextPrograms { family: "glm5_flash",
        programs: context_program_list() });
    match requested {
        Some(AttentionPlacement::Heads) => Ok(heads),
        Some(mode) if gpus != 2 => refuse(mode, "requires two coordinator GPUs with peer access"),
        Some(AttentionPlacement::Layers) => Ok(GlmfAttention { mode: AttentionPlacement::Layers, ..heads }),
        Some(AttentionPlacement::Context) => programs.map(context).map_or_else(missing, Ok),
        None if gpus == 2 => Ok(programs.map(context).unwrap_or_else(|| {
            tracing::warn!(family = "glm5_flash", programs = %context_program_list(), fallback = "layers",
                "auto context programs missing; falling back to whole-layer attention without KV replication");
            GlmfAttention { mode: AttentionPlacement::Layers, ..heads }
        })),
        None => Ok(heads),
    }
}

/// Units one GPU commits per prefill lane of `rows` rows: a range spans one more unit than it
/// fills, and every second unit is this GPU's.
pub fn context_commit_units(rows: u64) -> u64 {
    (rows.div_ceil(256) + 1).div_ceil(2)
}

/// Every allocation the `context` executor adds on one GPU beside the exchange and the staging,
/// in order; `glm5_flash::engine::context` allocates exactly this list (each with its 256-byte
/// floor) and the solver charges its sum. Decode reuses the step's own tables: its page table
/// holds the compact unit table, its pool table the compact pool table, its cache lengths the
/// shard's pools; `local` holds the candidate merge's local pool slots and counts.
pub fn context_workspace(cfg: &GlmNextConfig, extent: u64, rows: u64, lanes: u64,
    context: GlmfAttention) -> Vec<(&'static str, u64)> {
    context_workspace_rows(cfg, extent, rows, cache::GLMF_DECODE_ROWS, lanes, context)
}

/// [`context_workspace`] at explicit decode capacity `decode_rows` (64 or 128).
pub fn context_workspace_rows(cfg: &GlmNextConfig, extent: u64, rows: u64, decode_rows: u64, lanes: u64,
    context: GlmfAttention) -> Vec<(&'static str, u64)> {
    let decode = decode_rows;
    let k = (cfg.index_topk / cfg.index_kpool) as u64;
    let partial = decode * cfg.heads as u64 / 2 * (512 * 2 + 4);
    let units = extent.div_ceil(256);
    // Per owner: a record-page table over every logical page, then its local units.
    let gather = (2 * units * 4 + 2 * units.div_ceil(2)) * 4;
    let mut out = vec![("candidates", decode * k * 8), ("local pools", decode * (k + 1) * 4),
        ("own-head partial", partial), ("peer-head partial", partial),
        ("scored top-k scratch", context.selector_tile.map_or(context.topk_scratch, |tile|
            tile.bytes(cuteafd_core::coordinator_programs::scored_decode::admitted_pages(extent, cfg.index_kpool as u64 * 64))
                .expect("validated deployment selector capacity"))), ("partial scratch", context.partial_scratch),
        ("gather tables", gather)];
    out.extend((0..lanes).map(|_| ("commit blocks", 3 * 3 * context_commit_units(rows) * 8)));
    // The staging view's identity pool-page map (the prefill index expansion reads it).
    out.push(("staging pool map", extent.div_ceil(256) * 4));
    // lse_combine2 still requires a device pointer when the sink is disabled.
    out.push(("disabled sink", 0));
    out
}

pub fn context_buffers(cfg: &GlmNextConfig, extent: u64, rows: u64, lanes: u64,
    context: GlmfAttention) -> ContextBuffers {
    context_buffers_rows(cfg, extent, rows, cache::GLMF_DECODE_ROWS, lanes, context)
}

/// [`context_buffers`] at explicit decode capacity `decode_rows` (64 or 128).
pub fn context_buffers_rows(cfg: &GlmNextConfig, extent: u64, rows: u64, decode_rows: u64, lanes: u64,
    context: GlmfAttention) -> ContextBuffers {
    ContextBuffers { staging_unit_bytes: 256 * cfg.record_bytes() as u64 + 64 * 132, staging_unit_rows: 256,
        query_row_bytes: cfg.heads as u64 / 2 * 512 * 2,
        partial_row_bytes: cfg.heads as u64 / 2 * (512 * 2 + 4),
        candidate_row_bytes: (cfg.index_topk / cfg.index_kpool) as u64 * 8,
        compiled_extent: extent, decode_rows, lanes: 1,
        workspace_bytes: context_workspace_rows(cfg, extent, rows, decode_rows, lanes, context).iter()
            .map(|&(_, bytes)| bytes.max(256)).sum() }
}

#[derive(Debug, Clone)]
pub struct GlmfInputs<'a> {
    /// Split-input projections borrow the BF16 suffix in each TP2 receive slot.
    pub native_core: Option<&'a crate::families::glm5_flash::core_admission::CoreCharges>,
    pub target_pool_tokens: Option<u64>,
    pub resident_weight_limit: Option<ResidentWeights>,
    pub spark_reply_format: cuteafd_core::SparkReplyFormat,
    /// Shared model extent and optional operator context pin.
    pub context: cuteafd_loader_placement::placement::planner::Context,
    pub attention: GlmfAttention,
    pub cfg: &'a GlmNextConfig,
    pub layers: usize,
    /// Sample after programs, before any weights; planned baseline charges context/code only.
    pub gpus: Vec<(u64, Baseline)>,
    /// Code not present at the baseline sample: selected modules minus already-sampled code, per rank.
    pub pending_code: Vec<u64>,
    /// Measured native EXL3 TP2 program/package path, not the legacy Spark graph path.
    pub local_tp2_exl3: bool,
    pub headroom_bytes: u64,
    pub spark_ranks: usize,
    pub prefill_lanes: u64,
    pub prefill_rows: u64,
    pub decode_rows: u64,
    pub partial_bytes: u64,
    pub max_context: u64,
    pub sequences: u64,
    /// Served graph policy, independent of whether DFlash weights are resident.
    pub speculation: bool,
    /// `--decode-graphs` (default on): off charges no graph reserve.
    pub decode_graphs: bool,
    pub state_slots: u64,
    pub mark_slots: u64,
    /// What every mark holds of the drafter's rings on each GPU
    /// ([`cuteafd_loader_plan::draft_physical::prefix_ring_bytes`]).
    pub mark_rings: [u64; 2],
    pub pool_marks: bool,
    pub index: cuteafd_loader_placement::serving_capacity::GlmfIndexCache,
    pub kda_state_bytes: u64,
    pub shared_replay: bool,
    pub representation: GlmfRepresentation,
    pub blas_head: cuteafd_loader_placement::placement::planner::serving::BlasHead,
    pub resident: Vec<GlmfResidentRank>,
    /// Exact component-owned step rows with Spark lanes and without Sparks.
    pub workspace: Vec<GlmfBufferDemand>,
    pub local_workspace: Vec<GlmfBufferDemand>,
    /// Routed layers in backbone order, not including dense layers.
    pub experts: Vec<ExpertCost>,
    pub expert_workspace: u64,
    pub tp2_workspace: [u64; 2],
    /// SM-independent draft weights and owned activations; embedding stays host mapped.
    pub drafter_bytes: u64,
    /// Retained checkpoint weights only, excluding the owned activation/cache payload.
    pub drafter_weights: ResidentWeights,
    /// Linear and attention scratch on each candidate GPU, sized by physical SM count.
    pub drafter_scratch: Vec<u64>,
    /// The DFlash2 drafter's real device request lists on each candidate GPU (the
    /// resident owners, then the linear/attention scratch), when its checkpoint
    /// layout is known; `None` charges each row as one request of its extent.
    pub drafter_requests: Option<(Vec<Vec<u64>>, Vec<Vec<u64>>)>,
    /// Present only when the GPU1 DFlash2 executor is requested. dSpark stays local.
    pub drafter_bridge: Option<MovableDemands>,
    pub requested_pool: Option<u64>,
    pub onboard: Onboard,
    /// `#1520` Step 2b static partial-layer expert cache boundary (`off` default = v10 identical).
    pub expert_swap_boundary: cuteafd_core::expert_cache::ExpertSwapBoundary,
    /// Optional diagnostic test-only expert ranking permutation per layer (`layer_id -> perm of 0..E`).
    pub expert_static_ranking: Option<std::sync::Arc<std::collections::BTreeMap<usize, Vec<usize>>>>,
    /// Where a server saves its decode use; its file ranks the experts unless `ranking` does.
    pub saved_use: Option<cuteafd_loader_placement::placement::saved_use::SavedUseDir>,
    /// Optional diagnostic cap on static partial expert cache bytes (`None` = use full physical card slack).
    pub expert_static_budget_bytes: Option<u64>,
}

/// One drafter's exact device request lists on each candidate GPU: the resident
/// owners (rings, taps, context update, workspace) and the linear/attention scratch.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DrafterRequests {
    pub resident: Vec<Vec<u64>>,
    pub scratch: Vec<Vec<u64>>,
}

impl DrafterRequests {
    pub fn from_rows((resident, scratch): (Vec<Vec<u64>>, Vec<Vec<u64>>)) -> Self {
        Self { resident, scratch }
    }

    /// The resident owner row's requests on `gpu` (none without a layout).
    pub fn resident(&self, gpu: usize) -> &[u64] { self.resident.get(gpu).map_or(&[], Vec::as_slice) }

    /// The linear/attention scratch row's requests on `gpu` (none without a layout).
    pub fn scratch(&self, gpu: usize) -> &[u64] { self.scratch.get(gpu).map_or(&[], Vec::as_slice) }
}

pub fn default_onboard() -> Onboard { Onboard::Auto }

/// Duplicate context-scaling MLA records on the second GPU, excluding the
/// small replicated compact tails, KDA state and pool metadata.
pub fn replicated_mla_bytes(cfg: &GlmNextConfig, index: cuteafd_loader_placement::serving_capacity::GlmfIndexCache,
    placed: &Placement) -> Result<u64, PlacementError> {
    if placed.items.len() != 2 { return Ok(0); }
    if placed.layers.len() > cfg.attention.len() {
        return Err(PlacementError::Inventory("GLM Flash waste layer inventory"));
    }
    let replicas = placed.layers.iter().zip(&cfg.attention).filter(|(layer, kind)|
        **kind == GlmNextAttention::Mla && layer.mode == LayerMode::HeadSplit).count() as u64;
    let unit = 256 * (cfg.record_bytes() as u64 + if index == cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Keys { 512 } else { 0 }) + 64 * 132;
    replicas.checked_mul(unit).and_then(|bytes| bytes.checked_mul(placed.pool_tokens.div_ceil(256)))
        .ok_or(PlacementError::Overflow("GLM Flash replicated MLA records"))
}

/// Shared checkpoint-derived inventory; linear/attention scratch follows the chosen GPU.
pub fn drafter_inventory(config: &serde_json::Value, slots: usize, sequences: usize,
    sms: &[u64], representation: cuteafd_loader_plan::draft_representation::GlmDraftRepresentation,
    mode: u8, kv_cache: cuteafd_core::GqaPlaneKvLayout) -> Result<(MovablePart, Vec<u64>), cuteafd_loader_plan::draft_representation::GlmDraftStorageError> {
    use cuteafd_loader_plan::{draft_representation::draft_resident_bytes_with_mode, draft_representation::GlmDraftStorageError};
    if ![1, 2].contains(&sms.len()) {
        return Err(GlmDraftStorageError::Unsupported("GLM Flash draft candidate inventory needs one or two GPUs"));
    }
    let mut owned = None;
    let mut scratch = Vec::with_capacity(sms.len());
    for &sms in sms {
        let residency = draft_resident_bytes_with_mode(config, slots, sequences, sms, representation, mode, kv_cache)?;
        let part = MovablePart::new(Bytes2 { resident: residency.owned, staging: 0 }, residency.weights);
        if owned.is_some_and(|previous| previous != part) {
            return Err(GlmDraftStorageError::Unsupported("GLM Flash owned draft bytes depend on SM count"));
        }
        residency.owned.checked_add(residency.scratch).ok_or(GlmDraftStorageError::Overflow)?;
        owned = Some(part);
        scratch.push(residency.scratch);
    }
    Ok((owned.unwrap(), scratch))
}

/// The same checkpoint-native rank recipes consumed by the shared GQA executor.
pub fn drafter_tp2_inventory(snapshot: &std::path::Path,
    capacity: cuteafd_loader_plan::draft_representation::GlmDraftCapacity, sms: &[u64],
    representation: cuteafd_loader_plan::draft_representation::GlmDraftRepresentation,
    mode: u8, kv_cache: impl Into<cuteafd_core::WindowedPlaneKvLayout>)
    -> anyhow::Result<Vec<cuteafd_loader_plan::draft_physical::GlmDflashPhysicalLayout>> {
    let kv_cache = kv_cache.into();
    anyhow::ensure!(sms.len() == 2, "TP2 DFlash requires two coordinator GPUs");
    sms.iter().enumerate().map(|(rank, &sm)| cuteafd_loader_plan::draft_physical::GlmDflashPhysicalLayout::read_tp(
        snapshot, representation, capacity, usize::try_from(sm)?, mode, kv_cache, rank, 2)).collect()
}

/// GPU1 DFlash bridge inventory, conditional on installing its executor.
/// `rows` is the drafter's full admitted batch (sequences * block), not a
/// target-head launch chunk. GPU1's existing draft destinations are already
/// in the movable; publisher streams/modules belong to the sampled baseline.
pub fn remote_dflash_bridge_demands(hidden: u64, vocab: u64, taps: u64, rows: u64)
    -> Result<MovableDemands, PlacementError> {
    cuteafd_loader_plan::placement::draft::remote_dflash_bridge_demands(hidden, vocab, taps, rows, 0)
}

/// Derive bridge capacity from the same checkpoint and batch used by runtime.
/// Opaque fixture byte totals and dSpark do not imply a remote executor.
pub fn drafter_bridge_inventory(config: &serde_json::Value, slots: usize, sequences: usize)
    -> anyhow::Result<Option<MovableDemands>> {
    if config["speculators_model_type"] == "dspark" { return Ok(None); }
    use cuteafd_loader_plan::{draft_representation::draft_geometry, draft_representation::GlmDraftCapacity};
    let (g, block) = draft_geometry(config)?;
    let capacity = GlmDraftCapacity::new(slots, sequences, usize::try_from(block)?)?;
    Ok(Some(remote_dflash_bridge_demands(g.hidden, g.vocab, g.taps, capacity.block_rows as u64)?))
}

pub use cuteafd_loader_placement::{placement::ComponentDemand as GlmfBufferDemand, placement::SparkWorkingSet as GlmfWorkingSet, placement::WorkingSetComponent as GlmfComponent};

/// Shared attention/head temporaries remain allocated when every expert is remote.
/// Both callers use the exact base plus optional RTX-buffer delta.
pub fn step_workspace_demands(cfg: &GlmNextConfig, lanes: usize, prefill_rows: u64, decode_rows: u64,
    shape: cache::GlmfStepShape, decode: cache::GlmfScratch, prefill: cache::GlmfScratch) -> Vec<GlmfBufferDemand> {
    (0..if shape.split { 2 } else { 1 }).flat_map(|rank| {
        let full = if rank == 0 { shape } else {
            cache::GlmfStepShape { lead: false, local_experts: false, spark: false, ..shape }
        };
        let base = cache::GlmfStepShape { local_experts: false, tp2_experts: false, ..full };
        let bytes = |shape| cache::glmf_step_workspaces(cfg, lanes, prefill_rows, decode_rows,
            &shape, decode, prefill).device_bytes();
        let always = bytes(base);
        let pairs = cache::glmf_step_request_pairs(cfg, lanes, prefill_rows, decode_rows,
            &base, &full, decode, prefill);
        debug_assert!(pairs.iter().all(|&(at_base, at_full)| at_full >= at_base));
        // Every step buffer is its own device request. A request the base shape allocates
        // belongs to the always row at its base size; the bytes local expert ownership adds
        // to that same request, and every request only the local-expert shape allocates,
        // belong to the local-expert row. The request lists therefore sum to their rows'
        // extents exactly.
        let always_requests: Vec<u64> = pairs.iter().map(|&(at_base, _)| at_base)
            .filter(|&at_base| at_base > 0).collect();
        let grown_requests: Vec<u64> = pairs.iter().filter(|&&(at_base, at_full)| at_full > at_base)
            .map(|&(at_base, at_full)| at_full - at_base).collect();
        debug_assert_eq!(always_requests.iter().sum::<u64>(), always);
        debug_assert_eq!(grown_requests.iter().sum::<u64>(), bytes(full) - always);
        [GlmfBufferDemand::new(GlmfComponent::Always, rank as u8, Category::Workspace, "steps", always, Basis::Formula)
            .with_requests(always_requests),
            GlmfBufferDemand::new(GlmfComponent::RtxExperts, rank as u8, Category::Workspace, "steps",
                bytes(full) - always, Basis::Formula)
            .with_requests(grown_requests)]
    }).collect()
}

/// Checkpoint and executor facts, before selection of an expert working set.
pub struct GlmfFacts {
    pub geometry: cuteafd_loader_placement::serving_capacity::FamilyCacheGeometry,
    /// Resident MLA layers on each rank, the backing count of every pool piece.
    pub mla_layers: Vec<u64>,
    pub layers: Vec<LayerDemand>,
    /// Component-tagged owners before working-set filtering.
    pub fixed: Vec<GlmfBufferDemand>,
    pub pool_overhead: Vec<u64>,
    pub pool_bounded: Vec<BoundedDemand>,
    pub routed: usize,
    pub expert_gpus: usize,
    /// The drafter's per-GPU device request lists, carried into admission's rows.
    pub drafter_requests: Option<DrafterRequests>,
}

pub fn facts(i: &GlmfInputs<'_>) -> Result<GlmfFacts, PlacementError> {
    let ranks = i.gpus.len();
    if !(1..=2).contains(&ranks) || i.layers == 0 || i.layers > i.cfg.layers
        || i.cfg.dense.len() < i.layers || i.cfg.attention.len() < i.layers
        || i.resident.len() != ranks
        || i.native_core.is_some_and(|core| core.ranks.len() != ranks)
        || i.pending_code.len() != ranks || i.drafter_scratch.len() != ranks
        || ![2, 4].contains(&i.partial_bytes) || i.attention.first_owner as usize >= ranks {
        return Err(PlacementError::Inventory("GLM Flash rank/layer inventory"));
    }
    if i.drafter_requests.as_ref().is_some_and(|(resident, scratch)|
        resident.len() != ranks || scratch.len() != ranks) {
        return Err(PlacementError::Inventory("GLM Flash drafter request inventory"));
    }
    let prefill_lanes = admitted_prefill_waves(i.attention.mode, i.prefill_lanes)?;
    // attach_peer extends each partial receive buffer for split-input projections.
    // The native core borrows this memory, so only the exchange owns the suffix.
    let rows = i.prefill_rows.max(i.decode_rows) as usize;
    let suffix = i.native_core.map_or(0, |core| core.ranks[0].receive_suffix);
    if let Some(core) = i.native_core {
        if core.ranks.iter().any(|rank| rank.receive_suffix != suffix)
            || suffix > 0 && (ranks != 2 || crate::families::glm5_flash::core_admission::receive_suffix_bytes(
                rows, i.cfg.hidden, prefill_lanes as usize, i.representation.output_shard).ok() != Some(suffix)) {
            return Err(PlacementError::Inventory("GLM Flash peer receive suffix geometry"));
        }
    }
    // Context attention commits and gathers latent rows at a uniform row stride; BMS pages have
    // their headers inside each 64-row page.
    if i.cfg.kv_cache.is_bms() && i.attention.mode == AttentionPlacement::Context {
        return Err(PlacementError::Inventory("GLM Flash MLA_KV_CACHE=i4m has no context-attention page writer"));
    }
    let geometry = cache::glm_flash_placed_cache_geometry_rows(i.cfg, i.layers, ranks, i.index,
        i.kda_state_bytes, i.decode_rows, i.attention.mode, i.attention.first_owner as usize)
        .map_err(|_| PlacementError::Inventory("GLM Flash cache geometry"))?;
    let routed = i.cfg.dense[..i.layers].iter().filter(|&&d| !d).count();
    if i.experts.len() != routed {
        return Err(PlacementError::Inventory("GLM Flash routed expert inventory"));
    }
    let mul = |a: u64, b: u64| a.checked_mul(b).ok_or(PlacementError::Overflow("GLM Flash fixed demand"));
    let mut fixed = Vec::new();
    let mut mla_layers = Vec::with_capacity(ranks);
    let mut expert = i.experts.iter();
    let mut layers = Vec::new();
    for layer in 0..i.layers {
        let mla = i.cfg.attention[layer] == GlmNextAttention::Mla;
        let unit = if mla { i.cfg.records_bytes(256) as u64 + 256 * if i.index == cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Keys { 512 } else { 0 } + 64 * 132 } else { 0 };
        layers.push(LayerDemand { kind: if mla { AttentionClass::Dsa } else { AttentionClass::Kda },
            weights: ModeBytes::default(), kv_unit: KvDemand { unit_bytes_whole: unit, unit_bytes_split: [unit; 2],
                unit_bytes_context: mla.then_some([unit / 2; 2]) },
            fixed_bytes: ModeBytes::default(), context_indexer: mla, colocate: None, extra: vec![],
            experts: if i.cfg.dense[layer] { None } else { expert.next().copied() },
            modes: if ranks == 2 && mla { vec![LayerMode::HeadSplit, LayerMode::ContextSplit,
                LayerMode::Whole { gpu: 0, ffn: FfnMode::Split }, LayerMode::Whole { gpu: 1, ffn: FfnMode::Split }] }
                else if ranks == 2 { vec![LayerMode::HeadSplit] }
                else { vec![LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner }] } });
    }
    let mla = i.cfg.attention[..i.layers].iter().filter(|&&a| a == GlmNextAttention::Mla).count() as u64;
    for (rank, g) in geometry.ranks.iter().enumerate() {
        let local_mla = if i.attention.mode == AttentionPlacement::Layers {
            mla / 2 + u64::from(rank == i.attention.first_owner as usize) * (mla % 2)
        } else { mla };
        mla_layers.push(local_mla);
        let tails = if i.index == cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Compact { local_mla * cuteafd_loader_placement::serving_capacity::GLMF_INDEX_TAIL_BYTES } else { 0 };
        let index_replay = if tails > 0 { local_mla * i.decode_rows * 512 } else { 0 };
        let gpu = rank as u8;
        fixed.push(GlmfBufferDemand::new(GlmfComponent::Always, gpu, Category::Runtime, "pending code", i.pending_code.get(rank).copied().unwrap_or(0), Basis::Calibrated));
        fixed.push(GlmfBufferDemand::new(GlmfComponent::Always, gpu, Category::Embedding, "embedding", i.resident[rank].embedding, Basis::Exact)
            .with_resident_weights(ResidentWeights(i.resident[rank].embedding)));
        fixed.push(GlmfBufferDemand::new(GlmfComponent::Always, gpu, Category::Weights, "target weights", i.resident[rank].weights, Basis::Exact)
            .with_resident_weights(ResidentWeights(i.resident[rank].weights)));
        let replay = if i.shared_replay { 0 } else { g.speculative_replay_bytes - index_replay };
        // The recurrent state, the short-conv state and (when not shared) the replay records
        // are separate cache allocations; each carries its own driver granularity.
        let (recurrent, conv) = cache::glm_flash_kda_state_pieces(i.cfg, ranks, i.kda_state_bytes)
            .map_err(|_| PlacementError::Inventory("GLM Flash KDA state geometry"))?;
        let kda_layers = i.layers as u64 - mla;
        let mut kda_requests = vec![mul(mul(kda_layers, i.state_slots)?, recurrent)?,
            mul(mul(kda_layers, i.state_slots)?, conv)?];
        if replay > 0 { kda_requests.push(replay); }
        fixed.push(GlmfBufferDemand::new(GlmfComponent::Always, gpu, Category::Kv, "KDA state and replay",
            mul(g.active_state_per_sequence_bytes - tails, i.state_slots)? + replay, Basis::Formula)
            .with_requests(kda_requests));
        fixed.push(GlmfBufferDemand::new(GlmfComponent::Always, gpu, Category::Kv, "DSA index tails and replay",
            mul(tails, i.state_slots)? + index_replay, Basis::Formula));
        fixed.push(GlmfBufferDemand::new(GlmfComponent::Always, gpu, Category::Kv, "commit tables", g.fixed_state_bytes, Basis::Formula));
        for (owner, bytes) in cuteafd_loader_placement::placement::bms::BmsCharges::owners_for(
            i.cfg.kv_cache, local_mla, i.state_slots, i.decode_rows, i.prefill_rows * prefill_lanes as u64)? {
            // The writers' staging-slot tables are step tables, the rest KV state.
            let category = if owner == cuteafd_core::KV_BMS_STAGING_SLOTS_OWNER { Category::Workspace } else { Category::Kv };
            fixed.push(GlmfBufferDemand::new(GlmfComponent::Always, gpu, category, owner, bytes, Basis::Formula));
        }
        if !i.pool_marks {
            fixed.push(GlmfBufferDemand::new(GlmfComponent::Always, gpu, Category::Prefix, "marks", mul(g.retained_mark_bytes.checked_add(i.mark_rings[rank]).ok_or(PlacementError::Overflow("GLM Flash prefix mark"))?, i.mark_slots)?, Basis::Formula));
        } else {
            fixed.push(GlmfBufferDemand::new(GlmfComponent::Always, gpu, Category::Prefix, "reserved units",
                (g.persistent_unit_bytes + g.pool_metadata_unit_bytes
                    + g.glmf_pool_mark_backing_unit_bytes(i.pool_marks)) * cuteafd_loader_placement::serving_capacity::GLMF_POOL_MARK_RESERVED_UNITS, Basis::Formula));
        }
        if ranks == 2 {
            let requests = glmf_graphs::peer_exchange_requests(prefill_lanes, rows as u64, i.cfg.hidden as u64,
                glmf_graphs::peer_value_bytes(i.partial_bytes == 4, suffix > 0), i.representation.output_shard)
                .map_err(|_| PlacementError::Overflow("GLM Flash peer exchange"))?;
            fixed.push(GlmfBufferDemand::new(GlmfComponent::Always, gpu, Category::Transport, "peer exchange",
                requests.iter().sum(), Basis::Exact).with_requests(requests));
            // new_abortable owns a separate 256-byte word on each exchange end.
            // CUDA publisher streams/function loading are driver costs, not payload storage.
            fixed.push(GlmfBufferDemand::new(GlmfComponent::Always, gpu, Category::Transport,
                "peer abort word", 256, Basis::Formula));
            fixed.push(GlmfBufferDemand::new(GlmfComponent::RtxExperts, gpu, Category::Transport,
                "route abort word", 256, Basis::Formula));
            let slots = 2 * prefill_lanes;
            fixed.push(GlmfBufferDemand::new(GlmfComponent::RtxExperts, gpu, Category::Transport, "route exchange",
                slots * (i.prefill_rows.max(i.decode_rows) * i.cfg.topk as u64 * 8).max(256)
                    + ((slots + 1) * 16).max(256), Basis::Formula));
        }
        if rank == 0 {
            if i.decode_rows > cache::GLMF_DECODE_ROWS {
                fixed.push(GlmfBufferDemand::new(GlmfComponent::Always, gpu, Category::Workspace, "wide decode selector",
                    cache::glmf_selector_bytes(i.decode_rows, i.cfg.vocab_size as u64)
                        - cache::glmf_selector_bytes(cache::GLMF_DECODE_ROWS, i.cfg.vocab_size as u64), Basis::Formula));
            }
            // One device reserve per Spark rank's returned rows.
            fixed.push(GlmfBufferDemand::new(GlmfComponent::SparkExperts, gpu, Category::Transport, "Spark intake",
                cuteafd_loader_placement::serving_capacity::prefill_return_bytes_with_format(prefill_lanes, i.prefill_rows,
                    i.spark_ranks as u64, i.cfg.hidden as u64, i.spark_reply_format)
                    .map_err(|_| PlacementError::Inventory("GLM Flash Spark reply width or allocation overflow"))?, Basis::Formula)
                .with_requests(cuteafd_loader_placement::serving_capacity::prefill_return_requests_with_format(prefill_lanes, i.prefill_rows,
                    i.spark_ranks as u64, i.cfg.hidden as u64, i.spark_reply_format)
                    .map_err(|_| PlacementError::Inventory("GLM Flash Spark reply width or allocation overflow"))?));
        }
    }

    let pool_overhead: Vec<u64> = geometry.ranks.iter().map(|g| g.pool_metadata_unit_bytes).collect();
    let pool_bounded: Vec<BoundedDemand> = geometry.ranks.iter().enumerate().filter_map(|(rank, g)| {
        let bytes = g.glmf_pool_mark_backing_unit_bytes(i.pool_marks);
        (bytes > 0).then(|| BoundedDemand { gpu: rank as u8, category: Category::Prefix,
            group: format!("KDA-only pool marks ({bytes} bytes/unit)"), bytes_per_unit: bytes,
            offset_units: 0, cap_units: u64::MAX, basis: Basis::Formula })
    }).collect();
    let expert_gpus = usize::from(ranks == 1 || i.experts.iter().all(|cost| cost.tp2));
    Ok(GlmfFacts { geometry, mla_layers, layers, fixed, pool_overhead, pool_bounded, routed, expert_gpus,
        drafter_requests: i.drafter_requests.as_ref().map(|rows| DrafterRequests::from_rows(rows.clone())) })
}

/// Exact header-only layer residency: the shared RTX onboarding costs.
pub use cuteafd_loader_placement::placement::rtx_onboard::expert_costs;

/// Exact compiled package arenas (`fp8-glmf*` or EXL3); missing packages fail
/// closed, never become zero scratch.
pub fn expert_workspace(catalog: &cuteafd_loader_placement::OfficialV41Catalog, manifest: Option<&std::path::Path>, rows: u64,
    tp: usize) -> anyhow::Result<u64> {
    expert_workspace_for(catalog, manifest, rows, tp, cuteafd_loader_placement::plan::fitq_prefill::Request::Exact)
}

/// [`expert_workspace`] under a launch's `EXL3_PREFILL`: a FITQ checkpoint
/// sizes the `m<capacity>-a8` routed prefill exports its lanes bind (whole layer and TP2), unless `exact`.
pub fn expert_workspace_for(catalog: &cuteafd_loader_placement::OfficialV41Catalog, manifest: Option<&std::path::Path>, rows: u64,
    tp: usize, fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Request) -> anyhow::Result<u64> {
    expert_workspace_for_decode(
        catalog,
        manifest,
        rows,
        tp,
        fitq_prefill,
        cuteafd_loader_placement::plan::fitq_decode::Decode::EXACT,
    )
}

/// [`expert_workspace_for`] under both `EXL3_PREFILL` and `EXL3_DECODE`: when `fitq_decode` asks
/// for routed INT8 decode (`rtx:int8`), sizes the `m{1,16,64}-a8-decode` siblings in place of the
/// 16-bit decode capacities.
pub fn expert_workspace_for_decode(
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    manifest: Option<&std::path::Path>,
    rows: u64,
    tp: usize,
    fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Request,
    fitq_decode: cuteafd_loader_placement::plan::fitq_decode::Decode,
) -> anyhow::Result<u64> {
    if catalog.exl3().is_none() {
        return cuteafd_loader_placement::placement::rtx_onboard::expert_workspace(catalog, manifest, rows, tp, "glmf");
    }
    anyhow::ensure!([1, 2].contains(&tp), "RTX experts need TP1 or TP2");
    anyhow::ensure!((1..=4096).contains(&rows), "RTX expert capacity must be 1..=4096 rows");
    cuteafd_loader_placement::placement::rtx_onboard::exl3_workspace_with_decode(
        catalog,
        manifest,
        rows,
        tp,
        fitq_prefill,
        fitq_decode,
    )?
    .into_iter()
    .try_fold(0u64, |sum, (_, bytes)| sum.checked_add(bytes))
    .ok_or_else(|| anyhow::anyhow!("RTX workspace sum overflow"))
}

/// Family-specific canonical selection and solved-home validation over the shared set.
trait GlmfWorkingSetExt: Sized {
    fn candidate(i: &GlmfInputs<'_>, n: usize) -> Result<Self, PlacementError>;
    fn validate(&self, placed: &Placement) -> Result<(), PlacementError>;
}

impl GlmfWorkingSetExt for GlmfWorkingSet {
    fn candidate(i: &GlmfInputs<'_>, n: usize) -> Result<Self, PlacementError> {
        let dense = i.cfg.dense.get(..i.layers).ok_or(PlacementError::Inventory("GLM Flash layer inventory"))?;
        let routed: Vec<_> = dense.iter().enumerate().filter_map(|(layer, &dense)| (!dense).then_some(layer)).collect();
        if n > routed.len() || (i.spark_ranks == 0 && n != routed.len()) {
            return Err(PlacementError::Inventory("GLM Flash expert working set inventory"));
        }
        let spark_layers = routed[n..].to_vec();
        let spark_ranks = if spark_layers.is_empty() { 0 } else { i.spark_ranks };
        let prefill_lanes = admitted_prefill_waves(i.attention.mode, i.prefill_lanes)?;
        Ok(Self { rtx_layers: routed[..n].to_vec(), spark_layers, spark_ranks, prefill_lanes })
    }

    fn validate(&self, placed: &Placement) -> Result<(), PlacementError> {
        let layers = |spark| placed.layers.iter().enumerate().filter_map(|(layer, home)| {
            let selected = if spark { home.experts == ExpertHome::Spark } else {
                matches!(home.experts, ExpertHome::RtxWhole { .. } | ExpertHome::RtxTp2)
            };
            selected.then_some(layer)
        }).collect::<Vec<_>>();
        if layers(true) != self.spark_layers || layers(false) != self.rtx_layers {
            return Err(PlacementError::Inventory("GLM Flash selected expert set disagrees with solved homes"));
        }
        Ok(())
    }
}

/// The zero-byte embedding alias records its home without charging the table twice.
/// Host-mapped tables have no device alias and retain the entry GPU's home.
pub fn embedding_home(placed: &Placement) -> u8 {
    placed.items.iter().position(|items| items.iter().any(|item|
        item.category == Category::Embedding && item.group == "embedding"))
        .unwrap_or(0) as u8
}

/// The selected first MLA owner is already recorded by the immutable layer plan.
pub fn placed_attention(attention: GlmfAttention, placed: &Placement) -> GlmfAttention {
    if attention.mode != AttentionPlacement::Layers { return attention; }
    let first_owner = placed.layers.iter().find_map(|layer| match layer.mode {
        LayerMode::Whole { gpu, ffn: FfnMode::Split } => Some(gpu),
        _ => None,
    }).unwrap_or(attention.first_owner);
    GlmfAttention { first_owner, ..attention }
}


#[cfg(test)]
pub mod tests {
    use super::*;

    fn assert_sampled_parity(planned: &Placement, sampled: &Placement) {
        let mut planned = planned.clone();
        let mut sampled = sampled.clone();
        for (offline, live) in planned.items.iter_mut().zip(&mut sampled.items) {
            let base = offline.iter().filter(|item| item.group == "context+modules").collect::<Vec<_>>();
            let measured = live.iter().filter(|item|
                cuteafd_loader_placement::placement::sampled_baseline::is_source(&item.group)).collect::<Vec<_>>();
            assert_eq!(base.len(), 1);
            assert_eq!(measured.len(), 1);
            assert_eq!(base[0].bytes, measured[0].bytes);
            assert_eq!(base[0].category, measured[0].category);
            assert_eq!(base[0].lifetime, measured[0].lifetime);
            // Only runtime-base provenance differs; compare every other owner
            // and placement decision without normalization.
            offline.retain(|item| item.group != "context+modules");
            live.retain(|item| !cuteafd_loader_placement::placement::sampled_baseline::is_source(&item.group));
        }
        assert_eq!(planned, sampled);
    }


    #[test]
    fn context_capability_scratch_and_recipes_take_only_this_records_programs() {
        use cuteafd_core::attention::{select_sparse_mla_manifest, AttentionPrecision};
        let entry = |name: String, bytes: u64| serde_json::json!({"name": name,
            "params": {"device_sm_counts": [170, 188], "row_caps": {"170": [64], "188": [64]}},
            "scratch_bytes_at_capacity": {"scratch": bytes}});
        let base: Vec<_> = CONTEXT_PROGRAMS.iter().chain(&["glmf2_kda_commit_c", "glmf_index_producer_c_m64",
            "glmf_index_producer_c_m4096"]).map(|name| entry(name.to_string(), 70)).collect();
        let partials = |suffix: &str, bytes: u64| [0, 32].map(|begin|
            entry(format!("glmf_sparse_mla_partial_h{begin}_s4{suffix}"), bytes)).to_vec();
        let others: Vec<_> = ["_kvbf16_m64", "_kvi8_m64", "_kvi4_m64", "_kvi2_m64", "_m64_kvi8", "x_m64"]
            .into_iter().flat_map(|suffix| partials(suffix, 9000)).collect();
        let manifest = |parts: &[Vec<serde_json::Value>]| serde_json::json!({"programs": parts.concat()});
        let mixed = manifest(&[base.clone(), others.clone(), partials("_m64", 100)]);
        assert_eq!(manifest_context(&mixed).unwrap().partial_scratch, 100, "another record was charged");
        assert!(manifest_context(&manifest(&[base.clone(), others])).is_none(), "another record made context available");
        let alternates = manifest(&[base.clone(), partials("_m64", 100), partials("_m64_bf16", 300)]);
        assert_eq!(manifest_context(&alternates).unwrap().partial_scratch, 100);
        for (mode, bytes) in [(AttentionPrecision::Fp8, 100), (AttentionPrecision::Bf16, 300)] {
            let mut selected = alternates.clone();
            select_sparse_mla_manifest(&mut selected, mode);
            assert_eq!(manifest_context(&selected).unwrap().partial_scratch, bytes, "{mode}");
        }
        // A broken recipe on another record's program must not fail an FP8 launch.
        let plan = cuteafd_core::coordinator_programs::AttentionReductionPlan::new(64, None, None).unwrap();
        let broken = serde_json::json!({"attention_plan_capacity_rows": 64, "attention_plan_scratch": "broken"});
        for name in ["glmf_sparse_mla_decode_kvi8_m64", "glmf2_sparse_mla_decode_kvbf16_m64"] {
            let mut other = mixed.clone();
            other["programs"].as_array_mut().unwrap().push(serde_json::json!({"name": name, "geometry": broken,
                "scratch_bytes_at_capacity": {"scratch": 1}}));
            assert!(manifest_context_for_cards(&other, 64, &[170, 188], plan).unwrap().is_some(), "{name}");
        }
        let mut own = mixed;
        own["programs"].as_array_mut().unwrap().push(serde_json::json!({"name": "glmf_sparse_mla_decode_m64",
            "geometry": broken, "scratch_bytes_at_capacity": {"scratch": 1}}));
        assert!(manifest_context_for_cards(&own, 64, &[170], plan).is_err(), "an FP8 recipe is still checked");
        for (name, wide, split, taken) in [("glmf_kda_m64", false, false, true), ("glmf_kda_m128", false, true, false),
            ("glmf_kda_m128", true, false, true), ("glmf2_kda_m64", false, true, true),
            ("glmf2_kda_m64", true, false, false), ("glmf_sparse_mla_decode_kvi4_m128", true, true, false),
            ("glmf2_mla_producer_kvi8_m64", true, true, false), ("glm_producer_m64", true, true, false),
            ("glmf_sparse_mla_decode_m64_live", false, false, true),
            ("glmf_sparse_mla_decode_m64_bf16_live", false, false, true),
            ("glmf_sparse_mla_decode_m128_live", false, true, false),
            ("glmf_sparse_mla_decode_m128_bf16_live", false, true, false),
            ("glmf_sparse_mla_decode_m128_bf16_live", true, false, true),
            ("glmf_mla_producer_kvi8_m64_live", true, true, false),
            ("glmf_stage_rank_norm_kvbf16_m64_live", true, true, false)] {
            assert_eq!(recipe_program(name, wide, split), taken, "{name} wide={wide} split={split}");
        }
    }

    /// The planner's real sequence on a selected record: the lead card's plans, then each card's
    /// again on a clone. Every record, split and card has its own scratch, so any mix-up shows.
    #[test]
    fn a_selected_record_keeps_its_own_scratch_through_repeated_card_selection() {
        use cuteafd_core::coordinator_programs::{launch::{launch_manifest, LaunchPrograms, RawManifest}, select_card_plans,
            select_core_view_plans, AttentionReductionPlan};
        use cuteafd_core::MlaKvLayout::{self, Bf16, Fp8, I4, I8};
        use serde_json::json;
        let plan = AttentionReductionPlan::new(64, None, None).unwrap();
        let records = [Fp8, Bf16, I8, I4];
        // Partials: s4 serves 170 SMs and s9 serves 188. The h0 half is larger for s4, and h32 for s9.
        let partial = |record: usize, splits: usize, begin: usize|
            (100_000 * (record + 1) + 1_000 * splits + if (splits, begin) == (4, 0) || (splits, begin) == (9, 32) { 32 } else { 0 }) as u64;
        // The larger half on each card, written by hand: 170 SMs (h0), then 188 (h32).
        const MAXIMA: [[u64; 2]; 4] = [[104_032, 109_032], [204_032, 209_032], [304_032, 309_032], [404_032, 409_032]];
        let reader = |record: usize, sms: u32| 10_000_000 * (record as u64 + 1) + u64::from(sms);
        let mut programs: Vec<_> = CONTEXT_PROGRAMS.iter().filter(|name| !name.ends_with("gather_kv"))
            .chain(&["glmf2_kda_commit_c", "glmf_index_producer_c_m64", "glmf_index_producer_c_m4096"])
            .map(|name| json!({"name": name, "scratch_bytes_at_capacity": {"scratch": 70}})).collect();
        for (index, record) in records.into_iter().enumerate() {
            let tag = record.fp8_base_program_suffix(false);
            let bytes = record.nope_record_bytes();
            let geometry = if record == Fp8 { json!({"record_bytes": bytes}) }
                else { json!({"kv_cache": record.program_tag(), "record_bytes": bytes}) };
            programs.push(json!({"name": format!("glmf_paged_staging_gather_kv{tag}"),
                "geometry": {"row_bytes": bytes, "page_rows": 64, "page_bytes": bytes * 64}}));
            for (splits, sms) in [(4, "170"), (9, "188")] {
                for begin in [0, 32] {
                    programs.push(json!({"name": format!("glmf_sparse_mla_partial_h{begin}_s{splits}{tag}_m64"),
                        "params": {"row_caps": {sms: [64]}}, "geometry": geometry,
                        "scratch_bytes_at_capacity": {"scratch": partial(index, splits, begin)}}));
                }
            }
            let cards: Vec<_> = [170, 188].into_iter().map(|sms| {
                let mut geometry = geometry.clone();
                geometry["attention_plan_capacity_rows"] = 64.into();
                geometry["attention_plan_scratch"] = json!([{"rows_cap": 64, "scratch": reader(index, sms)}]);
                json!({"sm_count": sms, "geometry": geometry, "scratch_bytes_at_capacity": {"scratch": 1}})
            }).collect();
            programs.push(json!({"name": format!("glmf_sparse_mla_decode{tag}_m64"), "geometry": geometry,
                "card_plans": cards, "scratch_bytes_at_capacity": {"scratch": 1}}));
        }
        let raw = json!({"programs": programs});
        let choose = |manifest: &serde_json::Value, record| launch_manifest(
            &RawManifest::from_manifest_bytes(&serde_json::to_vec(manifest).unwrap()).unwrap(),
            LaunchPrograms { family: "glm5_flash", record, precision: cuteafd_core::attention::AttentionPrecision::Fp8 });
        for (index, record) in records.into_iter().enumerate() {
            let selected = choose(&raw, record).unwrap().manifest().clone();
            for lead in [170u32, 188] {
                // As plan/layout/glm5_flash.rs does, on its own copy.
                let mut planned = selected.clone();
                select_card_plans(&mut planned, lead).unwrap();
                select_core_view_plans(&mut planned, plan, |name| recipe_program(name, false, true)).unwrap();
                assert_eq!(crate::serving_capacity::glmf_manifest_scratch(&planned)("glmf_sparse_mla_decode_m64"),
                    Some(reader(index, lead)), "{record} lead {lead}");
                for (cards, largest) in [(&[170][..], 0), (&[188], 1), (&[170, 188], 1), (&[188, 170], 1)] {
                    let context = manifest_context_for_cards(&planned, 64, cards, plan).unwrap().unwrap();
                    assert_eq!(context.partial_scratch, MAXIMA[index][largest], "{record} lead {lead} cards {cards:?}");
                }
                // The helper selects each card itself. Only the other card's recipe is broken, so the lead card
                // alone works, and any list with the other card fails.
                let other = if lead == 170 { 188 } else { 170 };
                let mut broken = planned.clone();
                let entry = broken["programs"].as_array_mut().unwrap().iter_mut()
                    .find(|p| p["name"] == "glmf_sparse_mla_decode_m64").unwrap();
                let card = entry["card_plans"].as_array_mut().unwrap().iter_mut().find(|card| card["sm_count"] == other).unwrap();
                card["geometry"]["attention_plan_scratch"] = json!("broken");
                let (lead_card, other_card) = (lead as usize, other as usize);
                assert!(manifest_context_for_cards(&broken, 64, &[lead_card], plan).unwrap().is_some(), "{record} lead {lead}");
                for cards in [&[other_card][..], &[lead_card, other_card], &[other_card, lead_card]] {
                    let error = manifest_context_for_cards(&broken, 64, cards, plan).err()
                        .unwrap_or_else(|| panic!("{record} lead {lead}: cards {cards:?} were accepted"));
                    assert_eq!(error.to_string(), "invalid attention recipe scratch contract or numerical domain mismatch");
                }
                // What each repeated card selection leaves for the reader on that card.
                for sms in [170u32, 188] {
                    let mut card = planned.clone();
                    select_card_plans(&mut card, sms).unwrap();
                    select_core_view_plans(&mut card, plan, |name| recipe_program(name, false, true)).unwrap();
                    let entry = card["programs"].as_array().unwrap().iter()
                        .find(|p| p["name"] == "glmf_sparse_mla_decode_m64").unwrap();
                    assert_eq!(entry["scratch_bytes_at_capacity"]["scratch"], reader(index, sms), "{record} lead {lead} card {sms}");
                    if record != Fp8 { assert_eq!(entry["geometry"]["kv_cache"], record.program_tag()); }
                }
            }
            if record != Fp8 {
                // With one of its partials missing, the launch fails; it never borrows another record's.
                let missing = format!("glmf_sparse_mla_partial_h32_s9{}_m64", MlaKvLayout::fp8_base_program_suffix(record, false));
                let mut broken = raw.clone();
                broken["programs"].as_array_mut().unwrap().retain(|p| p["name"] != missing.as_str());
                let error = choose(&broken, record).unwrap_err();
                assert!(error.to_string().contains(&missing), "{error}");
            }
        }
    }

    #[test]
    fn mismatched_card_recipes_resolve_auto_to_layers_but_keep_heads_explicit() {
        let plan = cuteafd_core::coordinator_programs::AttentionReductionPlan::new(64, None, None).unwrap();
        let mut programs: Vec<_> = CONTEXT_PROGRAMS.iter().chain(&[
            "glmf2_kda_commit_c", "glmf_index_producer_c_m64", "glmf_index_producer_c_m4096"])
            .map(|name| serde_json::json!({"name": name})).collect();
        for begin in [0, 32] {
            for splits in [2, 4] {
                programs.push(serde_json::json!({"name": format!("glmf_sparse_mla_partial_h{begin}_s{splits}_m64"),
                    "params": {"device_sm_counts": [170], "row_caps": {"170": [64]}},
                    "scratch_bytes_at_capacity": {"scratch": splits * 100}}));
            }
        }
        let manifest = serde_json::json!({"programs": programs});
        assert!(manifest_context(&manifest).is_some());
        assert!(manifest_context_for_cards(&manifest, 64, &[170], plan).unwrap().is_some());
        let context = manifest_context_for_cards(&manifest, 64, &[170, 188], plan).unwrap();
        assert!(context.is_none());
        assert_eq!(resolve_attention(None, 2, context).unwrap().mode, AttentionPlacement::Layers);
        assert!(matches!(resolve_attention(Some(AttentionPlacement::Context), 2, context),
            Err(PlacementError::MissingContextPrograms { .. })));
        assert_eq!(resolve_attention(Some(AttentionPlacement::Heads), 2, context).unwrap().mode, AttentionPlacement::Heads);
    }

    pub use super::fixture::inputs;
    use super::fixture::workspace_fixture;

    fn contract(input: &GlmfInputs<'_>) -> Result<admission::AdmittedGlmf, planner::Refusal> {
        admission::prepare(input, 188, true, admission::ProcessOwners::new((512 << 30, 512 << 30), 8 << 30).with_spark_capacities(cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes()))?.admit()
    }

    fn admitted_case(input: &GlmfInputs<'_>, automatic_context: bool, sms: usize,
        rtx_experts: bool, alternate: Option<&[GlmfResidentRank]>)
        -> Result<(Placement, admission::GlmfGraphs, GlmfWorkingSet), planner::Refusal> {
        let mut input = input.clone();
        input.context = cuteafd_loader_placement::placement::planner::Context::resolve(input.max_context, (!automatic_context).then_some(input.max_context));
        let mut process = admission::ProcessOwners::new((512 << 30, 512 << 30), 8 << 30).with_spark_capacities(cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes());
        process.alternate_resident = alternate.map(<[GlmfResidentRank]>::to_vec);
        let selected = admission::prepare(&input, sms, rtx_experts, process)?.admit()?;
        Ok((selected.placement, selected.graphs, selected.working))
    }

    fn sampled<'a>(input: &GlmfInputs<'a>) -> GlmfInputs<'a> {
        let mut input = input.clone();
        for (capacity, baseline) in &mut input.gpus {
            let Baseline::Planned { context_bytes, loaded_bytes } = *baseline else { unreachable!() };
            *baseline = Baseline::Measured { free_bytes: *capacity - context_bytes - loaded_bytes };
        }
        input
    }

    #[test]
    fn default_and_explicit_target_are_preparation_facts() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(4)).unwrap();
        let mut input = inputs(&cfg, 1, 32 << 30);
        let process = || admission::ProcessOwners::new((512 << 30, 512 << 30), 8 << 30)
            .with_spark_capacities(cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes());
        let prepared = admission::prepare(&input, 170, true, process()).unwrap();
        assert_eq!(prepared.pool.target(), 2 << 20);
        let sampled = sampled(&input);
        assert_eq!(admission::prepare(&sampled, 188, true, process()).unwrap().pool,
            admission::prepare(&input, 188, true, process()).unwrap().pool);
        input.target_pool_tokens = Some(3 << 20);
        assert_eq!(admission::prepare(&input, 170, true, process()).unwrap().pool.target(), 3 << 20);
        let pro = inputs(&cfg, 1, inventory::PRO_TOTAL_BYTES);
        assert_eq!(admission::prepare(&pro, 188, true, process()).unwrap().pool.target(), 2 << 20);
    }

    #[test]
    fn prepared_pool_is_shared_by_forecast_and_sampled_admission() {
        use cuteafd_core::memory_policy::MemoryPolicy;
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(4)).unwrap();
        for gpus in [1, 2] {
            let input = inputs(&cfg, gpus, inventory::PRO_TOTAL_BYTES);
            let default = MemoryPolicy::default().scoped(|| contract(&input)).unwrap();
            let process = admission::ProcessOwners::new((512 << 30, 512 << 30), 8 << 30)
                .with_spark_capacities(cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes());
            let prepared = MemoryPolicy { kv_max: Some(100_000_000), ..Default::default() }
                .scoped(|| admission::prepare(&input, 188, true, process)).unwrap();
            let pool = prepared.pool;
            let grown = prepared.admit().unwrap();
            assert_eq!(grown.solved.pool_policy, Some(pool));
            assert_eq!(grown.placement.onboard_layers, default.placement.onboard_layers);
            // An unbounded default already grows into the declared memory
            // bound; an explicit max above that bound changes nothing.
            assert_eq!(grown.solved.pool_tokens, default.solved.pool_tokens);
            assert!(grown.solved.pool_tokens > pool.target(), "automatic growth fills the memory bound");
            let runtime = MemoryPolicy { kv_max: Some(100_000_000), ..Default::default() }
                .scoped(|| contract(&sampled(&input))).unwrap();
            assert_eq!(grown.solved.pool_policy, runtime.solved.pool_policy);
            let mut explicit = input.clone();
            explicit.requested_pool = Some(default.solved.pool_tokens);
            let pinned = MemoryPolicy { kv_max: Some(100_000_000), ..Default::default() }
                .scoped(|| contract(&explicit)).unwrap();
            assert_eq!(pinned.solved.pool_tokens, default.solved.pool_tokens);
        }
    }

    #[test]
    fn tp2_dflash_whole_home_matches_plan_and_serve_without_remote_candidate() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(4)).unwrap();
        for heavy in [0, 1] {
            let mut planned = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
            planned.spark_ranks = 0;
            planned.prefill_lanes = 1;
            planned.requested_pool = Some(262_144);
            planned.resident[heavy].weights += 6 << 30;
            assert!(planned.drafter_bridge.is_none());
            let offline = contract(&planned).unwrap().placement;
            let serving = contract(&sampled(&planned)).unwrap().placement;
            assert_eq!(offline.movables, [(MovableId::Drafter, 0)]);
            assert_eq!(offline.movables, serving.movables);
            assert_eq!(offline.pool_tokens, serving.pool_tokens);
            assert_sampled_parity(&offline, &serving);
        }
    }

    #[test]
    fn mount_load_adds_only_host_load_owners_without_changing_device_plan() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(4)).unwrap();
        for ranks in [1, 2] {
            let input = inputs(&cfg, ranks, inventory::PRO_TOTAL_BYTES);
            let before = contract(&input).unwrap();
            let mut process = admission::ProcessOwners::new((512 << 30, 512 << 30), 8 << 30).with_spark_capacities(cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes());
            let receipt = cuteafd_loader_placement::shared::dense_read::MountLoad { pinned_source: 32 << 20,
                full_row_cache: 64 << 20, pinned_tables: 1 << 20, ..Default::default() };
            process.mount_load = Some(receipt);
            let after = admission::prepare(&input, 188, true, process).unwrap().admit().unwrap();
            assert_eq!(before.solved.decisions, after.solved.decisions);
            assert_eq!(before.solved.pool_tokens, after.solved.pool_tokens);
            assert_eq!(before.placement.items, after.placement.items);
            let existing = after.solved.facts.allocations.iter()
                .filter(|owner| !owner.id.starts_with("glmf.load.mount.")).cloned().collect::<Vec<_>>();
            assert_eq!(before.solved.facts.allocations, existing);
            assert_eq!(after.mount_load, Some(receipt));
            let added = after.solved.facts.allocations.iter()
                .filter(|owner| owner.id.starts_with("glmf.load.mount.")).collect::<Vec<_>>();
            assert_eq!(added.iter().map(|owner| owner.bytes).sum::<u64>(), 97 << 20);
            assert!(added.iter().all(|owner| owner.lifetime.last == planner::Phase::Load));
        }
    }

    /// The exact 12-bit head (`--fp8-head packed`) owns, beside its resident bytes (the caller's
    /// inventory), the landed BF16 head while loading and the drafter's coarse-plane scratch
    /// from the drafter's load on; its target GEMV runs in the step workspaces' head workspace.
    /// It serves one coordinator GPU; the other forms add nothing.
    #[test]
    fn packed_head_adds_its_bf16_load_source_and_draft_scratch_on_one_gpu() {
        use crate::families::glm5_flash::resident::GlmfHeadFormat;
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(4)).unwrap();
        let fp8 = inputs(&cfg, 1, inventory::PRO_TOTAL_BYTES);
        let mut packed = fp8.clone();
        packed.representation.head = GlmfHeadFormat::Packed;
        let before = contract(&fp8).unwrap();
        let after = contract(&packed).unwrap();
        let ids = |admitted: &admission::AdmittedGlmf| admitted.solved.facts.allocations.iter()
            .map(|owner| owner.id.clone()).collect::<std::collections::BTreeSet<_>>();
        assert!(ids(&before).is_subset(&ids(&after)));
        assert_eq!(ids(&after).difference(&ids(&before)).cloned().collect::<Vec<_>>(),
            ["glmf.draft.head.0", "glmf.load.head.bf16"]);
        let owner = |id: &str| after.solved.facts.allocations.iter().find(|owner| owner.id == id).unwrap().clone();
        let source = owner("glmf.load.head.bf16");
        assert_eq!((source.bytes, source.location), (64 * 4096 * 2, planner::Location::coordinator(0)));
        assert_eq!(source.lifetime, planner::Lifetime { first: planner::Phase::Load, last: planner::Phase::Load });
        // The fixture's 64-row vocabulary splits K 32 ways: one pass's fragments and partials.
        let scratch = owner("glmf.draft.head.0");
        assert_eq!(scratch.bytes, 4096 * 64 * 2 + 32 * 64 * 64 * 4);
        assert_eq!(scratch.lifetime, planner::Lifetime { first: planner::Phase::DraftLoad, last: planner::Phase::Growth });
        let mut undrafted = packed.clone();
        (undrafted.drafter_bytes, undrafted.drafter_weights) = (0, ResidentWeights(0));
        assert_eq!(admission::packed_head_owners(&undrafted, 188).unwrap().draft_scratch, 0);
        for head in [GlmfHeadFormat::Bf16, GlmfHeadFormat::Fp8] {
            let mut other = fp8.clone();
            other.representation.head = head;
            assert_eq!(admission::packed_head_owners(&other, 188).unwrap(), Default::default());
        }
        let mut split = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        split.representation.head = GlmfHeadFormat::Packed;
        assert!(contract(&split).err().unwrap().to_string().contains("one coordinator GPU"));
        // GLM 5.3 Flash's real head keeps one K split, 512 KiB, until 606 SMs split it past the
        // 4 MiB head workspace.
        let mut flash = cfg.clone();
        flash.vocab_size = 154_880;
        let mut real = packed.clone();
        real.cfg = &flash;
        let owners = admission::packed_head_owners(&real, 605).unwrap();
        assert_eq!(owners.draft_scratch, 524_288);
        assert_eq!(owners.source.unwrap().bytes, 1_268_776_960);
        assert!(admission::packed_head_owners(&real, 606).unwrap_err().to_string().contains("head workspace"));
    }

    /// `GPU_GRAPH_RESERVE=0` (#2586): the pool-first planner admits the launch,
    /// charges exactly zero and registers no `glmf.graphs.{gpu}` owner, so its
    /// planned and sampled admissions agree and decode runs eagerly. Run in a
    /// child process: the key is read from the environment.
    #[test]
    fn zero_graph_reserve_admits_with_no_graph_owner_and_plan_equals_runtime() {
        const CHILD: &str = "CUTEAFD_GLMF_ZERO_GRAPH_RESERVE_TEST";
        let test = "placement::families::glm5_flash::tests::zero_graph_reserve_admits_with_no_graph_owner_and_plan_equals_runtime";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([test, "--exact", "--nocapture"]).env(CHILD, "1").env("CUTEAFD_GPU_GRAPH_RESERVE", "0")
                .env_remove("CUTEAFD_GPU_GRAPH_RESERVE_EXTRA").env_remove("CUTEAFD_GPU_GRAPH_RESERVE_EXTRA_CAP")
                .output().unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success() && stdout.contains("1 passed"), "{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr));
            return;
        }
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(45)).unwrap();
        for ranks in [1, 2] {
            // The min card shape: RTX plus two Sparks, original view, C1.
            let mut input = inputs(&cfg, ranks, inventory::PRO_TOTAL_BYTES);
            input.spark_ranks = 2;
            input.sequences = 1;
            let admitted = contract(&input).unwrap_or_else(|refusal| panic!("{ranks} RTX: {refusal:?}"));
            assert_eq!(admitted.solved.phases,
                planner::evaluate(&admitted.solved.facts, &admitted.solved.budgets).unwrap());
            assert_eq!(admitted.graphs.charges(), vec![0; ranks]);
            for policy in &admitted.graphs.policies {
                assert_eq!((policy.source, policy.base_bytes), ("user total", 0));
            }
            assert!(!admitted.solved.facts.allowances.iter().any(|owner| owner.source.contains("glmf.graphs.")),
                "{:?}", admitted.solved.facts.allowances);
            assert!(!admitted.placement.items.iter().flatten().any(|item| item.group.contains("glmf.graphs.")));
            let (planned, planned_graphs, planned_working) = admitted_case(&input, false, 188, true, None).unwrap();
            let (runtime, runtime_graphs, runtime_working) = admitted_case(&sampled(&input), false, 188, true, None).unwrap();
            assert_sampled_parity(&planned, &runtime);
            assert_eq!((planned_graphs, planned_working), (runtime_graphs, runtime_working));
        }
    }

    /// Every coordinator device charges the launch's whole graph reserve as
    /// one fixed opaque owner, before KV sizing, with the launch's own
    /// lag-8 working set plus its reserve margin behind it.
    /// The driver rounds each request above 1 MiB up to 2 MiB. With 2752 rows of 4 bytes per value a slot has 43 MiB.
    #[test]
    fn the_exchange_between_two_cards_charges_the_rounding_of_every_slot() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(4)).unwrap();
        for (rows, output_shard, tail) in [(4096u64, false, 0u64), (4096, true, 0), (2752, false, 12 << 20), (2752, true, 18 << 20)] {
            let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
            (input.prefill_rows, input.prefill_lanes, input.partial_bytes) = (rows, 3, 4);
            input.representation.output_shard = output_shard;
            let requests = glmf_graphs::peer_exchange_requests(3, rows, 4096, 4, output_shard).unwrap();
            assert_eq!(requests.len(), if output_shard { 18 } else { 12 } + 1);
            let physical: u64 = requests.iter().map(|&n| if n > 1 << 20 { n.next_multiple_of(2 << 20) } else { n }).sum();
            let facts = contract(&input).unwrap().solved.facts;
            for rank in 0..2 {
                let owner = facts.allocations.iter().find(|a| a.group == "peer exchange"
                    && a.location == planner::Location::coordinator(rank)).unwrap();
                let rounding: u64 = facts.allocation_granularity.iter().filter(|t| t.backings.iter().any(|b| b.backing == owner.id))
                    .map(|t| t.bytes().unwrap()).sum();
                assert_eq!((owner.bytes, rounding, owner.bytes + rounding), (requests.iter().sum(), tail, physical),
                    "card {rank}, {rows} rows, output shard {output_shard}");
            }
        }
    }

    #[test]
    fn contract_graph_reserve_is_one_fixed_opaque_owner_per_device() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(45)).unwrap();
        for ranks in [1, 2] {
            let mut input = inputs(&cfg, ranks, inventory::PRO_TOTAL_BYTES);
            input.requested_pool = Some(262_144);
            let admitted = contract(&input).unwrap();
            assert_eq!(admitted.solved.phases,
                planner::evaluate(&admitted.solved.facts, &admitted.solved.budgets).unwrap());
            let (soft, hard): (&[u64], &[u64]) = if ranks == 1 { (&[170], &[178]) } else { (&[190, 188], &[198, 196]) };
            for (gpu, policy) in admitted.graphs.policies.iter().enumerate() {
                assert_eq!(policy.base_bytes, soft[gpu] << 20);
                assert_eq!(policy.bytes, hard[gpu] << 20);
                assert_eq!(policy.growth_headroom, Some(8 << 20));
                let boot = glmf_graphs::bootstrap_bytes(ranks, input.spark_ranks > 0, gpu);
                assert_eq!(admitted.graphs.bootstraps[gpu], boot);
                assert_eq!(admitted.graphs.executables[gpu], policy.base_bytes.div_ceil(boot));
                let owner = admitted.solved.facts.allowances.iter()
                    .find(|owner| owner.source == format!("graph reserve: glmf.graphs.{gpu}")).unwrap();
                assert_eq!(owner.bytes, policy.bytes);
                // The configured budget, not a census estimate awaiting capture.
                assert!(!owner.assumed);
                assert_eq!(owner.location, planner::Location::coordinator(gpu as u8));
                assert_eq!(owner.lifetime.first, planner::Phase::Warmup);
                assert_eq!(owner.lifetime.last, planner::Phase::Growth);
                assert_eq!(admitted.solved.facts.allowances.iter()
                    .filter(|owner| owner.source == format!("graph reserve: glmf.graphs.{gpu}")).count(), 1);
                assert!(!admitted.solved.facts.allocations.iter()
                    .any(|owner| owner.id.starts_with(&format!("glmf.graphs.{gpu}"))));
            }
        }
    }

    /// Shared reconciliation (`memory_report/reconcile.rs`) replaces only the
    /// reserve component named exactly "graph reserve" with the measured arena;
    /// a family-named graph owner would make `graph_reserve_bytes` read zero.
    #[test]
    fn graph_reserve_is_the_canonical_reconciliation_component() {
        use cuteafd_core::memory_policy::DeviceKind;
        use cuteafd_loader_placement::{placement::planner::Device, placement::planner::Location, placement::planner::Phase};
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(45)).unwrap();
        for ranks in [1, 2] {
            let mut input = inputs(&cfg, ranks, inventory::PRO_TOTAL_BYTES);
            input.requested_pool = Some(262_144);
            let admitted = contract(&input).unwrap();
            let mut found = 0;
            for budget in &admitted.solved.budgets {
                let Some(&location) = budget.locations.first() else { continue };
                let Device::Coordinator(gpu) = location.device else { continue };
                let items = admitted.solved.items_at(location, Phase::Growth).unwrap();
                let device = cuteafd_loader_placement::placement::reserve::breakdown(budget.id.clone(), DeviceKind::Gpu,
                    budget.physical_bytes.min(budget.logical_bytes), budget.headroom, &items);
                let graph: Vec<_> = device.reserve.iter()
                    .filter(|row| row.name == "graph reserve").collect();
                assert_eq!(graph.len(), 1, "one canonical graph reserve row per device");
                assert_eq!(graph[0].bytes, admitted.graphs.policies[gpu as usize].bytes);
                assert!(!device.reserve.iter().any(|row| row.name != "graph reserve"
                    && (row.name.starts_with("startup graph") || row.name.contains("glmf graph"))),
                    "no family-named graph owner may follow the canonical row");
                found += 1;
            }
            assert_eq!(found, ranks);
        }
    }

    #[test]
    fn graph_reserve_is_independent_of_the_solved_pool() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(45)).unwrap();
        let input = inputs(&cfg, 1, 32 << 30);
        let (placed, graphs, _) = admitted_case(&input, true, 170, true, None).unwrap();
        assert!(placed.pool_tokens < 1 << 20);
        assert_eq!(graphs.policies[0].base_bytes, 170 << 20);
        assert_eq!(graphs.charges(), [178 << 20]);
    }

    #[test]
    fn contract_zero_and_unset_preserve_exact_geometry_and_first_refusal() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(4)).unwrap();
        let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        let unset = contract(&input).unwrap();
        input.requested_pool = Some(0);
        let zero = contract(&input).unwrap();
        assert_eq!(unset.solved.pool_tokens, zero.solved.pool_tokens);
        assert_eq!(unset.solved.decisions, zero.solved.decisions);
        assert_eq!(unset.solved.facts.allocations, zero.solved.facts.allocations);
        input.requested_pool = Some(1 << 40);
        let first = contract(&input).err().unwrap().to_string();
        assert_eq!(first, contract(&input).err().unwrap().to_string());
        assert!(!first.contains("reserve does not fit"));
    }

    #[test]
    fn contract_malformed_process_and_family_facts_are_typed_refusals() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(4)).unwrap();
        let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        for host in [(0, 0), (100, 101)] {
            assert!(matches!(admission::prepare(&input, 188, true,
                admission::ProcessOwners::new(host, 0)), Err(planner::Refusal::InvalidFact(_))));
        }
        input.drafter_scratch.pop();
        assert!(matches!(contract(&input), Err(planner::Refusal::InvalidFact(_))));
        input.drafter_scratch.push(0);
        input.partial_bytes = 8;
        assert!(matches!(contract(&input), Err(planner::Refusal::InvalidFact(_))));
    }

    #[test]
    fn contract_encoder_owners_and_host_pinned_capacity_are_joint() {
        use cuteafd_loader_plan::{plan::encoder::EncoderKind, plan::encoder::EncoderPlacement};
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(4)).unwrap();
        let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        input.requested_pool = Some(262_144);
        let encoder = |kind| EncoderPlacement { kind, weights: 123456, scratch: 654321,
            replicas: vec![], reason: "test physical owner".into(), shortfall: 0 };
        for kind in [EncoderKind::Off, EncoderKind::Rtx { gpu: 1 }, EncoderKind::Spark { rank: 2 }] {
            let mut process = admission::ProcessOwners::new((512 << 30, 512 << 30), 8 << 30).with_spark_capacities(cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes());
            process.encoders = vec![encoder(kind.clone())];
            process.media_cache_bytes = 7654321;
            let admitted = admission::prepare(&input, 188, true, process).unwrap().admit().unwrap();
            let media = admitted.solved.facts.allocations.iter().find(|owner| owner.id == "glmf.media.cache");
            assert_eq!(media.map(|owner| owner.bytes), (kind != EncoderKind::Off).then_some(7654321));
            if kind == EncoderKind::Off {
                assert!(!admitted.solved.facts.allocations.iter().any(|owner| owner.id.starts_with("glmf.encoder.")));
            } else {
                let owners = admitted.solved.facts.allocations.iter().filter(|owner| owner.id.starts_with("glmf.encoder."))
                    .collect::<Vec<_>>();
                assert_eq!(owners.len(), 2);
                assert_eq!(owners.iter().map(|owner| owner.bytes).sum::<u64>(), 123456 + 654321);
                let expected = if matches!(kind, EncoderKind::Rtx { .. }) { planner::Location::coordinator(1) }
                    else { planner::Location { device: planner::Device::Spark(2), domain: planner::Domain::Managed } };
                assert!(owners.iter().all(|owner| owner.location == expected && owner.lifetime == planner::Lifetime::RESIDENT));
            }
        }
        for kind in [EncoderKind::Rtx { gpu: 2 }, EncoderKind::Spark { rank: 4 }] {
            let mut process = admission::ProcessOwners::new((512 << 30, 512 << 30), 8 << 30).with_spark_capacities(cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes());
            process.encoders = vec![encoder(kind)];
            assert!(matches!(admission::prepare(&input, 188, true, process), Err(planner::Refusal::InvalidFact(_))));
        }
        input.onboard = Onboard::Layers(input.experts.len());
        input.spark_ranks = 0;
        input.prefill_lanes = 1;
        let mut process = admission::ProcessOwners::new((512 << 30, 512 << 30), 8 << 30).with_spark_capacities(cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes());
        process.encoders = vec![encoder(EncoderKind::Spark { rank: 0 })];
        process.physical_sparks = 1;
        let admitted = admission::prepare(&input, 188, true, process).unwrap().admit().unwrap();
        assert!(admitted.working.spark_layers.is_empty());
        assert!(admitted.solved.facts.allocations.iter().filter(|owner| owner.id.starts_with("glmf.encoder."))
            .all(|owner| owner.location.device == planner::Device::Spark(0)));
        assert_eq!(admitted.encoder.unwrap().kind, EncoderKind::Spark { rank: 0 });
        let mut process = admission::ProcessOwners::new((1 << 30, 1 << 30), 0).with_spark_capacities(cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes());
        for (id, location) in [("host", planner::Location::HOST), ("pinned", planner::Location::PINNED)] {
            process.allocations.push(planner::Allocation::buffer(id, location, 600 << 20,
                planner::Lifetime::RESIDENT, Category::Staging, id));
        }
        let refusal = admission::prepare(&input, 188, true, process).unwrap().admit().err().unwrap();
        assert!(refusal.to_string().contains("coordinator host RAM"), "{refusal}");
    }

    #[test]
    fn kda_only_pool_backing_is_named_and_limits_automatic_capacity() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(2)).unwrap();
        for first in [0, 1] {
            let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
            input.attention = GlmfAttention { mode: AttentionPlacement::Layers, first_owner: first,
                ..Default::default() };
            input.index = cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Compact;
            input.pool_marks = true;
            input.onboard = Onboard::Layers(0);
            input.drafter_bytes = 0;
            input.resident.iter_mut().for_each(|rank| rank.embedding = 0);
            input.context = cuteafd_loader_placement::placement::planner::Context::automatic(input.max_context);
            let owner = (1 - first) as usize;
            let marked = contract(&input).unwrap();
            let glmf = facts(&input).unwrap();
            let rank = &glmf.geometry.ranks[owner];
            let layers = glmf.mla_layers[owner];
            // Every pool piece is its own request list rounded per resident MLA layer;
            // the shared unit-index map is one linear allocation.
            let pool_cost = |units: u64| {
                let pieces = cache::glm_flash_mla_unit_pieces(input.cfg, input.index, input.attention.mode).iter()
                    .map(|&(_, per_layer)| per_layer * layers).filter(|&piece| piece > 0)
                    .map(|piece| cuteafd_loader_placement::placement::planner::ByteCurve::paged(piece, piece,
                        cuteafd_loader_placement::placement::planner::SM120_ALLOCATION_GRANULARITY_BYTES, layers, u64::MAX)
                        .at(units).unwrap()).sum::<u64>();
                pieces + (rank.pool_metadata_unit_bytes + rank.glmf_pool_mark_backing_unit_bytes(input.pool_marks)) * units
            };
            let pool: u64 = marked.solved.facts.allocations.iter()
                .filter(|allocation| allocation.id.starts_with(&format!("glmf.pool.{owner}."))
                    && allocation.group == "KV pool")
                .map(|allocation| allocation.bytes).sum();
            let units = marked.solved.pool_tokens / 256;
            assert_eq!(pool, pool_cost(units));
            let phase = marked.solved.phases.iter().find(|phase| phase.phase == planner::Phase::Growth
                && phase.budget == format!("rtx{owner}")).unwrap();
            let used = phase.owned + phase.opaque;
            let runtime = marked.solved.facts.allocations.iter()
                .find(|allocation| allocation.id == format!("glmf.runtime.{owner}")).unwrap().bytes;
            let fixed = used - pool - runtime;
            input.gpus[owner].1 = Baseline::Measured {
                free_bytes: fixed + pool_cost(64) + input.headroom_bytes };
            let bounded = cuteafd_core::memory_policy::MemoryPolicy { kv_min: Some(256), ..Default::default() }
                .scoped(|| contract(&input)).unwrap();
            assert_eq!(bounded.placement.pool_tokens, 64 * 256);
            input.pool_marks = false;
            assert!(contract(&input).unwrap().placement.pool_tokens > bounded.placement.pool_tokens);
        }
    }

    #[test]
    fn local_tp2_code_no_longer_reuses_mixed_staged_runtime() {
        let programs = ProgramSet::from_names(&["glmf", "glmf2"], ["glmf_decode", "glmf2_decode"]);
        for rank in 0..2 {
            let code = inventory::loaded_code_allowance("glmf", "exl3-tp2-local", true, rank,
                ArchContext::for_device("sm_120", inventory::PRO_TOTAL_BYTES), Some(&programs));
            assert_eq!(code.basis, Basis::Estimated);
            assert_eq!(code.bytes, programs.module_bytes());
            assert_eq!(code.pending(586_416_128 + 100, 586_416_128), code.bytes - 100);
        }
    }

    #[test]
    fn gpu_reserve_keeps_the_planned_or_sampled_context_once() {
        use cuteafd_core::memory_policy::MemoryPolicy;
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(45)).unwrap();
        let total = inventory::PRO_TOTAL_BYTES;
        let arch = ArchContext::coordinator(total, None);
        let mut planned = inputs(&cfg, 2, total);
        planned.context = planner::Context::automatic(planned.max_context);
        // Header plans charge selected programs separately from the context.
        for (rank, (_, baseline)) in planned.gpus.iter_mut().enumerate() {
            *baseline = Baseline::Planned { context_bytes: arch.context_bytes, loaded_bytes: 0 };
            planned.pending_code[rank] = inventory::loaded_code_allowance("glmf", "exl3", true,
                rank as u8, &arch, None).bytes;
        }
        for unsampled_cards in [true, false] {
            for bytes in [0, 200 << 20] {
                let run = |policy: MemoryPolicy| policy.scoped(|| {
                    let mut input = if unsampled_cards { planned.clone() } else { sampled(&planned) };
                    input.headroom_bytes = reserve::gpu("glm5_flash");
                    contract(&input).unwrap().solved
                });
                // The same explicit headroom without replacing built-in reserves.
                let reference = run(MemoryPolicy { unsampled_cards, family_reserve: Some(bytes),
                    memory_padding: Some(0), ..Default::default() });
                let actual = run(MemoryPolicy { unsampled_cards, gpu_reserve: Some(bytes),
                    ..Default::default() });
                for rank in 0..2 {
                    let items = actual.items(planner::Location::coordinator(rank)).unwrap();
                    let contexts = items.iter().filter(|item| item.group == "context+modules"
                        || sampled_baseline::is_source(&item.group)).collect::<Vec<_>>();
                    assert_eq!(contexts.len(), 1, "gpu{rank}, unsampled={unsampled_cards}, reserve={bytes}");
                    assert_eq!(contexts[0].bytes, arch.context_bytes);
                    assert_eq!(contexts[0].group == "context+modules", unsampled_cards);
                    assert_eq!(actual.budgets[rank as usize].headroom, bytes + if unsampled_cards { 68 << 20 } else { 0 });
                }
                assert_eq!(actual.pool_tokens, reference.pool_tokens);
                assert_eq!(actual.decisions, reference.decisions);
                assert_eq!(actual.facts, reference.facts);
                assert_eq!(actual.phases, reference.phases);
            }
        }
    }

    #[test]
    fn planner_equals_runtime_glm5_flash() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(45)).unwrap();
        for (ranks, capacity) in [(1, 32 << 30), (1, inventory::PRO_TOTAL_BYTES), (2, inventory::PRO_TOTAL_BYTES)] {
            let mut planned = inputs(&cfg, ranks, capacity);
            planned.context = cuteafd_loader_placement::placement::planner::Context::automatic(planned.max_context);
            let p = contract(&planned).unwrap();
            let r = contract(&sampled(&planned)).unwrap();
            assert_eq!(p.solved.pool_tokens, r.solved.pool_tokens);
            assert_eq!(p.solved.decisions, r.solved.decisions);
            assert_sampled_parity(&p.placement, &r.placement);
            let mut offline = p.solved.facts.clone();
            let mut live = r.solved.facts.clone();
            for rank in 0..ranks {
                let location = planner::Location::coordinator(rank as u8);
                let base = offline.allocations.iter().filter(|owner|
                    owner.location == location && owner.group == "context+modules").collect::<Vec<_>>();
                let measured = live.allowances.iter().filter(|owner|
                    owner.location == location && cuteafd_loader_placement::placement::sampled_baseline::is_source(&owner.source))
                    .collect::<Vec<_>>();
                assert_eq!(base.len(), 1);
                assert_eq!(measured.len(), 1);
                assert_eq!(base[0].bytes, measured[0].bytes);
                assert_eq!(base[0].lifetime, measured[0].lifetime);
                assert!(!measured[0].assumed);
                offline.allocations.retain(|owner|
                    owner.location != location || owner.group != "context+modules");
                live.allowances.retain(|owner|
                    owner.location != location || !cuteafd_loader_placement::placement::sampled_baseline::is_source(&owner.source));
            }
            assert_eq!(offline, live);
            assert_eq!(p.graphs, r.graphs);
            assert_eq!(p.working, r.working);
        }
    }

    #[test]
    fn context_pool_uses_page_pairs_and_refuses_an_odd_explicit_unit_count() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(45)).unwrap();
        let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        input.attention.mode = AttentionPlacement::Context;
        input.index = cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Compact;
        input.attention.topk_scratch = 1 << 20;
        input.attention.partial_scratch = 1 << 20;
        let automatic = contract(&input).unwrap();
        assert_eq!(automatic.solved.pool_tokens % 512, 0);
        input.requested_pool = Some(automatic.solved.pool_tokens - 256);
        assert!(matches!(contract(&input), Err(planner::Refusal::MisalignedPool { page_rows: 512, .. })));
    }

    fn draft_config() -> serde_json::Value {
        serde_json::json!({"hidden_size":4096, "intermediate_size":12288, "num_hidden_layers":5,
            "num_attention_heads":32, "num_key_value_heads":8, "head_dim":128, "vocab_size":154880,
            "dflash_config":{"target_layer_ids":[0,8,16,24,32], "conv_group_size":16,
                "selector_rank":256, "block_size":8}})
    }

    #[test]
    fn selected_spark_working_set_matches_planned_and_sampled_baselines() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(4)).unwrap();
        for (onboard, lanes, expected) in [(Onboard::Auto, 1, 3), (Onboard::Auto, 2, 2), (Onboard::Layers(1), 2, 1)] {
            let mut planned = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
            planned.prefill_lanes = lanes;
            planned.onboard = onboard;
            let (p, pg, working) = admitted_case(&planned, false, 188, true, None).unwrap();
            assert_eq!(p.onboard_layers, expected);
            let spark = expected < planned.experts.len();
            assert_eq!(working.spark_ranks, if spark { 4 } else { 0 });
            assert_eq!(working.prefill_lanes, lanes);
            assert_eq!(working.spark_layers, match expected { 1 => vec![2, 3], 2 => vec![3], _ => vec![] });
            let mut measured = planned.clone();
            for rank in 0..2 {
                let Baseline::Planned { context_bytes, loaded_bytes } = planned.gpus[rank].1 else { unreachable!() };
                let sampled = context_bytes / 3 + loaded_bytes;
                measured.gpus[rank].1 = Baseline::Measured { free_bytes: measured.gpus[rank].0 - sampled };
                measured.pending_code[rank] += context_bytes - sampled;
            }
            let (r, rg, runtime_working) = admitted_case(&measured, false, 188, true, None).unwrap();
            assert_eq!(pg, rg);
            assert_eq!(working, runtime_working);
            assert_eq!((p.pool_tokens, &p.layers, p.tp2), (r.pool_tokens, &r.layers, r.tp2));
            let group = |placed: &Placement, rank: usize, name: &str| placed.items[rank].iter()
                .filter(|d| d.group == name).map(|d| d.bytes).sum::<u64>();
            assert_eq!(group(&p, 0, "Spark intake"), if spark { 4 * cuteafd_core::serving_capacity::spark_intake_allocation_bytes(lanes * 4096 * cfg.hidden as u64 * 2).unwrap() } else { 0 });
            for rank in 0..2 {
                assert_eq!(group(&p, rank, "steps"), if spark { planned.workspace[rank].demand.bytes } else { planned.local_workspace[rank].demand.bytes });
                let total = |placed: &Placement| placed.items[rank].iter().map(|d| d.bytes).sum::<u64>();
                assert_eq!(total(&p), total(&r));
            }
        }
    }

    #[test]
    fn spark_prefill_slots_share_one_padded_backing_per_rank() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(4)).unwrap();
        for gpus in [1, 2] {
            let mut input = inputs(&cfg, gpus, inventory::PRO_TOTAL_BYTES);
            input.onboard = Onboard::Layers(1);
            input.prefill_rows = 80;
            for format in [cuteafd_core::SparkReplyFormat::Bf16, cuteafd_core::SparkReplyFormat::Fp8,
                    cuteafd_core::SparkReplyFormat::Nvfp4] {
                input.spark_reply_format = format;
                let selected = contract(&input).unwrap();
                let intake = selected.placement.items.iter().flatten().filter(|d| d.group == "Spark intake")
                    .map(|d| d.bytes).sum::<u64>();
                let rows = input.prefill_lanes * input.prefill_rows;
                assert_eq!(intake, 4 * cuteafd_core::serving_capacity::spark_intake_allocation_bytes(
                    rows * cfg.hidden as u64 * 2).unwrap());
            }
        }
    }

    #[test]
    fn empty_spark_candidate_can_fit_only_because_its_own_costs_are_charged() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(4)).unwrap();
        let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        input.prefill_lanes = 1;
        input.requested_pool = Some(2 << 20);
        input.workspace = workspace_fixture(2, 100 << 30);
        let (placed, _, working) = admitted_case(&input, false, 188, true, None).unwrap();
        assert_eq!(placed.onboard_layers, input.experts.len());
        assert!(working.spark_layers.is_empty());
        assert_eq!((working.spark_ranks, working.prefill_lanes), (0, 1));
        assert!(placed.items[0].iter().all(|d| d.group != "Spark intake"));
        // Multi-wave prefill excludes the all-local candidate and refuses rather than silently dropping Sparks.
        let mut multiwave = input.clone();
        multiwave.prefill_lanes = 2;
        assert!(admitted_case(&multiwave, false, 188, true, None).is_err());
        input.onboard = Onboard::Layers(1);
        assert!(admitted_case(&input, false, 188, true, None).is_err());
    }

    #[test]
    fn zero_peer_auto_pool_grows_to_memory_for_planned_and_sampled_baselines() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(4)).unwrap();
        let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        input.spark_ranks = 0;
        input.prefill_lanes = 1;
        input.workspace = input.local_workspace.clone();
        for pool in [None, Some(2 << 20)] {
            input.requested_pool = pool;
            let (placed, graphs, working) = admitted_case(&input, false, 188, true, None).unwrap();
            match pool {
                Some(tokens) => assert_eq!(placed.pool_tokens, tokens),
                None => assert!(placed.pool_tokens > 2 << 20,
                    "an unbounded max grows into the declared memory bound"),
            }
            assert_eq!(placed.onboard_layers, input.experts.len());
            assert!(placed.layers.iter().enumerate().filter(|(layer, _)| !cfg.dense[*layer])
                .all(|(_, layer)| layer.experts == ExpertHome::RtxTp2));
            let mut sampled = input.clone();
            for rank in 0..2 {
                let Baseline::Planned { context_bytes, loaded_bytes } = input.gpus[rank].1 else { unreachable!() };
                sampled.gpus[rank].1 = Baseline::Measured { free_bytes: sampled.gpus[rank].0 - context_bytes - loaded_bytes };
            }
            let (runtime, runtime_graphs, runtime_working) = admitted_case(&sampled, false, 188, true, None).unwrap();
            assert_eq!((placed.pool_tokens, &placed.layers, placed.tp2), (runtime.pool_tokens, &runtime.layers, runtime.tp2));
            assert_eq!(graphs, runtime_graphs);
            assert_eq!(working, runtime_working);
            assert_eq!((working.spark_ranks, working.prefill_lanes), (0, 1));
            assert!(working.spark_layers.is_empty());
        }
    }

    #[test]
    fn native_tp2_zero_spark_dflash_default_concurrency_plan_equals_runtime() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(45)).unwrap();
        let capacity = inventory::PRO_TOTAL_BYTES;
        let options = cuteafd_loader_plan::plan::layout::LayoutOptions { rtx_bytes: vec![capacity; 2], ..Default::default() };
        let mut planned = inputs(&cfg, 2, capacity);
        planned.spark_ranks = 0;
        planned.prefill_lanes = 1;
        planned.prefill_rows = 4096;
        planned.sequences = options.resolved_concurrency("glm5_flash");
        planned.state_slots = options.resolved_state_slots("glm5_flash");
        planned.workspace = planned.local_workspace.clone();
        planned.speculation = true;
        let (slots, batch) = cuteafd_loader_plan::draft_representation::flash_serving_draft_limits(
            planned.sequences as usize, options.glm_draft_sequences() as usize, None);
        let config = draft_config();
        let draft_capacity = cuteafd_loader_plan::draft_representation::flash_draft_capacity(&config, slots, batch).unwrap();
        let (owned, scratch) = drafter_inventory(&config, draft_capacity.context_slots, draft_capacity.max_batch_sequences, &[188; 2],
            cuteafd_loader_plan::draft_representation::GlmDraftRepresentation::Fp8Only,
            2, options.draft_kv_cache).unwrap();
        planned.drafter_bytes = owned.memory.resident;
        planned.drafter_weights = owned.resident_weights;
        planned.drafter_scratch = scratch;
        let mut runtime = planned.clone();
        let boot = cuteafd_core::serving_capacity::default_concurrency(capacity);
        runtime.sequences = boot;
        runtime.state_slots = cuteafd_core::concurrency::state_slots(boot);
        assert_eq!(planned.sequences, 16);
        for rank in 0..2 {
            let Baseline::Planned { context_bytes, loaded_bytes } = planned.gpus[rank].1 else { unreachable!() };
            runtime.gpus[rank].1 = Baseline::Measured { free_bytes: capacity - context_bytes - loaded_bytes };
        }
        let (plan, pg, pw) = admitted_case(&planned, true, 188, true, None).unwrap();
        let (live, lg, lw) = admitted_case(&runtime, true, 188, true, None).unwrap();
        assert_eq!(plan.pool_tokens, live.pool_tokens);
        assert_sampled_parity(&plan, &live);
        assert_eq!(plan.layers, live.layers);
        assert_eq!(pg, lg);
        assert_eq!(pw, lw);
    }

    #[test]
    fn local_and_tp2_candidates_preserve_every_admitted_lane_without_spark_costs() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(4)).unwrap();
        for ranks in [1, 2] {
            let mut input = inputs(&cfg, ranks, inventory::PRO_TOTAL_BYTES);
            input.spark_ranks = 0;
            input.requested_pool = Some(2 << 20);
            input.prefill_lanes = 1;
            let (placed, _, working) = admitted_case(&input, false, 188, true, None).unwrap();
            assert_eq!((working.spark_ranks, working.prefill_lanes), (0, 1));
            assert_eq!(working.rtx_layers, vec![1, 2, 3]);
            assert!(working.spark_layers.is_empty());
            working.validate(&placed).unwrap();
            input.onboard = Onboard::Layers(working.rtx_layers.len());
            let selected = contract(&input).unwrap();
            assert_eq!(selected.working.prefill_lanes, 1);
            for rank in 0..ranks {
                let charged = |name: &str| selected.placement.items[rank].iter().filter(|d| d.group == name)
                    .map(|d| d.bytes).sum::<u64>();
                assert_eq!(charged("Spark intake"), 0);
                assert_eq!(charged("steps"), input.local_workspace[rank].demand.bytes);
                if ranks == 2 {
                    let slots = if input.representation.output_shard { 6 } else { 4 };
                    assert_eq!(charged("peer exchange"), slots * 4096 * 4096 * 2 + 256);
                }
            }
            // Zero Spark experts refuse multi-wave prefill in shared admission (matching `resolve_prefill`).
            input.prefill_lanes = 2;
            let err = admitted_case(&input, false, 188, true, None).unwrap_err().to_string();
            assert!(err.contains("unsupported prefill shape: 2 waves") && err.contains("PREFILL_WAVES=1"), "{err}");
        }
    }

    #[test]
    fn abort_words_follow_exchange_ownership_on_each_rank() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(4)).unwrap();
        for ranks in [1, 2] {
            let mut input = inputs(&cfg, ranks, inventory::PRO_TOTAL_BYTES);
            for onboard in [0, 1, 3] {
                input.prefill_lanes = if onboard == input.experts.len() { 1 } else { 2 };
                let working = GlmfWorkingSet::candidate(&input, onboard).unwrap();
                input.onboard = Onboard::Layers(working.rtx_layers.len());
                let selected = contract(&input).unwrap();
                for rank in 0..ranks {
                    let bytes = |group: &str| selected.placement.items[rank].iter()
                        .filter(|d| d.group == group).map(|d| d.bytes).sum::<u64>();
                    assert_eq!(bytes("peer abort word"), if ranks == 2 { 256 } else { 0 });
                    assert_eq!(bytes("route abort word"), if ranks == 2 && onboard > 0 { 256 } else { 0 });
                }
            }
        }
    }

    #[test]
    fn component_owned_rows_reject_forged_sets_and_drop_inactive_buffers() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(4)).unwrap();
        let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        for profile in [&mut input.workspace, &mut input.local_workspace] {
            for (component, group) in [(GlmfComponent::RtxExperts, "RTX test buffer"),
                (GlmfComponent::SparkExperts, "Spark test buffer")] {
                profile.push(GlmfBufferDemand::new(component, 0, Category::Workspace, group, 987654, Basis::Formula));
            }
        }
        for n in [0, 1, 3] {
            input.prefill_lanes = if n == input.experts.len() { 1 } else { 2 };
            let working: cuteafd_loader_placement::placement::SparkWorkingSet = GlmfWorkingSet::candidate(&input, n).unwrap();
            input.onboard = Onboard::Layers(working.rtx_layers.len());
            let selected = contract(&input).unwrap();
            assert_eq!(working.selected_ranks().count(), if n == input.experts.len() { 0 } else { input.spark_ranks });
            let rows = cache::glmf_expert_rows(input.prefill_rows, input.decode_rows) as u32;
            let pinned = working.coordinator_staging(cuteafd_core::ExpertGeometry::GLM5_FLASH, rows, false).unwrap();
            assert_eq!(pinned, if n == input.experts.len() { 0 } else {
                input.prefill_lanes * u64::from(rows) * (input.cfg.hidden as u64 * 33 / 32 + input.cfg.topk as u64 * 8)
            });
            for (component, group) in [(GlmfComponent::RtxExperts, "RTX test buffer"),
                (GlmfComponent::SparkExperts, "Spark test buffer")] {
                assert_eq!(selected.placement.items.iter().flatten().any(|d| d.group == group), working.includes(component));
            }
            let mut forged = working;
            forged.prefill_lanes += 1;
            assert_ne!(forged, selected.working);
            assert!(forged.validate(&selected.placement).is_ok());
        }
    }

    #[test]
    fn selected_working_set_preserves_exact_counts() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(4)).unwrap();
        let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        for (onboard, expected) in [(Onboard::Layers(0), 0), (Onboard::Layers(2), 2), (Onboard::Layers(3), 3)] {
            input.prefill_lanes = if expected == input.experts.len() { 1 } else { 2 };
            input.onboard = onboard;
            let (placed, _, working) = admitted_case(&input, false, 188, true, None).unwrap();
            assert_eq!(placed.onboard_layers, expected);
            assert_eq!(working.spark_layers.len(), input.experts.len() - expected);
        }
    }

    #[test]
    fn spark_auto_keeps_smaller_pool_and_explicit_pool_stays_strict() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(45)).unwrap();
        let mut input = inputs(&cfg, 1, 32 << 30);
        input.max_context = 4 << 20;
        input.context = cuteafd_loader_placement::placement::planner::Context::pinned(input.max_context);
        let (placed, _, working) = admitted_case(&input, true, 170, true, None).unwrap();
        assert!(placed.pool_tokens < input.max_context);
        assert_eq!(working.spark_ranks, 4);
        input.requested_pool = Some(4 << 20);
        assert!(admitted_case(&input, true, 170, true, None).is_err());
    }

    #[test]
    fn sparse_routed_candidates_preserve_exact_local_and_spark_inventories() {
        let mut cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(4)).unwrap();
        cfg.dense[2] = true;
        for ranks in [1, 2] {
            let mut input = inputs(&cfg, ranks, inventory::PRO_TOTAL_BYTES);
            input.requested_pool = Some(2 << 20);
            for n in 0..=2 {
                input.prefill_lanes = if n == 2 { 1 } else { 2 };
                input.onboard = Onboard::Layers(n);
                let (placed, _, working) = admitted_case(&input, false, 188, true, None).unwrap();
                assert_eq!(placed.onboard_layers, n);
                assert_eq!(working.rtx_layers, [1, 3][..n]);
                assert_eq!(working.spark_layers, [1, 3][n..]);
                assert_eq!(placed.layers[0].experts, ExpertHome::Dense);
                assert_eq!(placed.layers[2].experts, ExpertHome::Dense);
                working.validate(&placed).unwrap();
                let mut missing = working.clone();
                if let Some(layer) = missing.spark_layers.pop() {
                    assert!(missing.validate(&placed).is_err());
                    missing.spark_layers.push(layer);
                }
                missing.spark_layers.push(2);
                assert!(missing.validate(&placed).is_err());
            }
            input.prefill_lanes = 1;
            input.onboard = Onboard::Auto;
            let (placed, _, working) = admitted_case(&input, false, 188, true, None).unwrap();
            assert_eq!(placed.onboard_layers, 2);
            assert_eq!(working.rtx_layers, [1, 3]);
            assert!(working.spark_layers.is_empty());
        }
    }

    #[test]
    fn draft_inventory_keeps_owned_bytes_independent_and_scratch_candidate_local() {
        use cuteafd_loader_plan::{draft_representation::draft_resident_bytes_with_mode, draft_representation::GlmDraftRepresentation};
        use cuteafd_core::GqaPlaneKvLayout;
        for mode in 0..=2 {
            for representation in [GlmDraftRepresentation::Fp8Only, GlmDraftRepresentation::Bf16Only] {
                for format in [GqaPlaneKvLayout::Bf16, GqaPlaneKvLayout::Fp8] {
                    let (owned, scratch) = drafter_inventory(&draft_config(), 8, 8, &[188, 170], representation, mode, format).unwrap();
                    for (rank, sms) in [188, 170].into_iter().enumerate() {
                        let expected = draft_resident_bytes_with_mode(&draft_config(), 8, 8,
                            sms, representation, mode, format).unwrap();
                        assert_eq!((owned.memory.resident, owned.resident_weights, scratch[rank]),
                            (expected.owned, expected.weights, expected.scratch));
                    }
                    let attention: Vec<_> = [188, 170].into_iter().map(|sms|
                        cuteafd_loader_placement::serving_capacity::draft_attention_workspace_bytes(8, 8, 2, 2056, 128, sms).unwrap()).collect();
                    if representation == GlmDraftRepresentation::Bf16Only { assert_eq!(scratch, attention); }
                    else { assert!(scratch.iter().zip(attention).all(|(&total, arena)| total > arena)); }
                    assert!(scratch[0] > scratch[1]);
                }
            }
        }
        let (owned, scratch) = drafter_inventory(&draft_config(), 8, 8, &[188, 170], GlmDraftRepresentation::Fp8Only, 2, cuteafd_core::GqaPlaneKvLayout::Bf16).unwrap();
        let old_attention = 8 * 8 * 17 * 64 * 130 * 4;
        let attention: Vec<_> = [188, 170].into_iter().map(|sms|
            cuteafd_loader_placement::serving_capacity::draft_attention_workspace_bytes(8, 8, 2, 2056, 128, sms).unwrap()).collect();
        assert_eq!(owned.memory.resident, 1_835_700_096 - old_attention);
        // The shared fc arena adds 128 rows * (20480 / 256) K tiles * 4 B.
        let row_max_bytes = 128 * 80 * 4;
        assert_eq!(scratch, [30_491_648 + row_max_bytes + attention[0],
            28_394_496 + row_max_bytes + attention[1]]);
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(2)).unwrap();
        let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        input.drafter_bytes = owned.memory.resident;
        input.drafter_weights = owned.resident_weights;
        input.drafter_scratch = scratch;
        let actual = contract(&input).unwrap().placement;
        assert_eq!(actual.movables, [(MovableId::Drafter, 0)]);
        assert_eq!(actual.items[0].iter().filter(|d| d.group == "DFlash").map(|d| d.bytes).sum::<u64>(), owned.memory.resident - owned.resident_weights.0);
        assert_eq!(actual.items[0].iter().find(|d| d.group == "DFlash linear/attention scratch").unwrap().bytes,
            30_491_648 + row_max_bytes + attention[0]);
        assert!(actual.items[1].iter().all(|d| d.group != "DFlash" && d.group != "DFlash linear/attention scratch"));
        input.drafter_bytes += input.drafter_scratch[0];
        input.drafter_scratch.fill(0);
        let lumped = contract(&input).unwrap().placement;
        assert_eq!(actual.pool_tokens, lumped.pool_tokens);
        assert_eq!(actual.layers, lumped.layers);
        for rank in 0..2 {
            assert_eq!(actual.items[rank].iter().map(|d| d.bytes).sum::<u64>(),
                lumped.items[rank].iter().map(|d| d.bytes).sum::<u64>());
        }
    }

    #[test]
    fn draft_device_requests_cover_each_drafter_row_exactly() {
        use cuteafd_loader_plan::draft_representation::GlmDraftRepresentation;
        use cuteafd_core::GqaPlaneKvLayout;
        // The runtime's checkpoint reader validates the fields the plan's loose
        // fixture omits; fill in the shipping drafter's own values.
        let mut config = draft_config();
        let map = config.as_object_mut().unwrap();
        map.insert("sliding_window".into(), serde_json::json!(2048));
        map.insert("rms_norm_eps".into(), serde_json::json!(1e-6));
        map.insert("rope_theta".into(), serde_json::json!(10000.0));
        let dflash = map["dflash_config"].as_object_mut().unwrap();
        dflash.insert("conv_kernel_size".into(), serde_json::json!(2));
        dflash.insert("selector_top_k".into(), serde_json::json!(16));
        dflash.insert("mask_token_id".into(), serde_json::json!(0));
        let sms = [188u64, 170];
        for mode in 0..=2 {
            for representation in [GlmDraftRepresentation::Fp8Only, GlmDraftRepresentation::Bf16Only] {
                let (owned, scratch) = drafter_inventory(&config, 8, 8, &sms,
                    representation, mode, GqaPlaneKvLayout::Bf16).unwrap();
                let (resident, linear) = cuteafd_loader_plan::draft_physical::draft_device_requests(
                    &config, 8, 8, &sms, representation, mode, GqaPlaneKvLayout::Bf16)
                    .unwrap().expect("DFlash has an exact request inventory");
                for rank in 0..2 {
                    assert_eq!(resident[rank].iter().sum::<u64>(),
                        owned.memory.resident - owned.resident_weights.0);
                    assert_eq!(linear[rank].iter().sum::<u64>(), scratch[rank]);
                    assert!(resident[rank].iter().all(|&bytes| bytes > 0));
                    assert!(linear[rank].iter().all(|&bytes| bytes > 0));
                }
            }
        }
    }

    #[test]
    fn draft_inventory_rejects_bad_devices_and_orphan_or_overflow_scratch() {
        use cuteafd_loader_plan::draft_representation::GlmDraftRepresentation;
        for sms in [vec![], vec![188, 170, 188], vec![0], vec![4097], vec![188, 0]] {
            assert!(drafter_inventory(&draft_config(), 8, 8, &sms, GlmDraftRepresentation::Fp8Only, 2, cuteafd_core::GqaPlaneKvLayout::Bf16).is_err());
        }
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(2)).unwrap();
        let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        input.drafter_scratch = vec![256];
        assert!(matches!(contract(&input), Err(planner::Refusal::InvalidFact(_))));
        input.drafter_scratch = vec![256, 0];
        input.drafter_bytes = 0;
        assert!(matches!(contract(&input), Err(planner::Refusal::InvalidFact(_))));
        input.drafter_bytes = u64::MAX;
        assert!(contract(&input).is_err());
    }

    #[test]
    fn draft_inventory_keeps_dspark_local_and_category_separated() {
        use cuteafd_loader_plan::draft_representation::GlmDraftRepresentation;
        let config = serde_json::json!({"speculators_model_type":"dspark", "block_size":4, "markov_rank":256,
            "aux_hidden_state_layer_ids":[1,9,17,25,33], "markov_head_type":"vanilla",
            "sample_from_anchor":true, "enable_confidence_head":true, "confidence_head_with_markov":true,
            "draft_vocab_size":154880, "mask_token_id":154000, "transformer_layer_config":{
                "hidden_size":4096, "intermediate_size":12288, "num_hidden_layers":3, "num_attention_heads":32,
                "num_key_value_heads":8, "head_dim":64, "vocab_size":154880, "rms_norm_eps":1e-6,
                "rope_parameters":{"rope_type":"default","rope_theta":10000.0}, "hidden_act":"silu",
                "layer_types":["sliding_attention","sliding_attention","sliding_attention"], "sliding_window":2048}});
        let (owned, scratch) = drafter_inventory(&config, 8, 8, &[188, 170], GlmDraftRepresentation::Fp8Only, 2, cuteafd_core::GqaPlaneKvLayout::Bf16).unwrap();
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(2)).unwrap();
        let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        input.drafter_bytes = owned.memory.resident;
        input.drafter_weights = owned.resident_weights;
        input.drafter_scratch = scratch;
        let selected = contract(&input).unwrap();
        assert_eq!(selected.placement.movables, [(MovableId::Drafter, 0)]);
        assert_eq!(selected.placement.items[0].iter().find(|item| item.group == "DFlash linear/attention scratch").unwrap().category,
            Category::Workspace);
    }

    #[test]
    fn remote_dflash_candidate_combines_scratch_bridge_and_whole_owner() {
        use cuteafd_loader_plan::draft_representation::GlmDraftRepresentation;
        let config = draft_config();
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(2)).unwrap();
        let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        let (owned, scratch) = drafter_inventory(&config, 8, 8, &[188, 170], GlmDraftRepresentation::Fp8Only, 2, cuteafd_core::GqaPlaneKvLayout::Bf16).unwrap();
        input.drafter_bytes = owned.memory.resident;
        input.drafter_weights = owned.resident_weights;
        input.drafter_scratch = scratch;
        input.drafter_bridge = drafter_bridge_inventory(&config, 8, 8).unwrap();
        for home in [0, 1] {
            let mut process = admission::ProcessOwners::new((512 << 30, 512 << 30), 8 << 30).with_spark_capacities(cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes());
            // Domains and component activations must be prepared together, so bias
            // the complete physical inventory rather than rewriting a solved home.
            input.resident[(1 - home) as usize].weights += 16 << 30;
            process.allocations.clear();
            let actual = admission::prepare(&input, 188, true, process).unwrap().admit().unwrap().placement;
            assert_eq!(actual.movables, [(MovableId::Drafter, home)]);
            assert_eq!(actual.items[home as usize].iter().filter(|d| d.group == "DFlash").map(|d| d.bytes).sum::<u64>(), owned.memory.resident - owned.resident_weights.0);
            for rank in 0..2 {
                let bridge = actual.items[rank].iter().filter(|d| d.group.starts_with("DFlash bridge"))
                    .map(|d| d.bytes).sum::<u64>();
                let expected = if home == 1 { input.drafter_bridge.as_ref().unwrap().demands.iter()
                    .filter(|d| d.gpu as usize == rank).map(|d| d.bytes).sum() } else { 0 };
                assert_eq!(bridge, expected);
            }
            input.resident[(1 - home) as usize].weights -= 16 << 30;
        }
    }

    #[test]
    fn remote_dflash_solver_home_and_charges_equal_planned_and_sampled_baselines() {
        use cuteafd_loader_plan::draft_representation::GlmDraftRepresentation;
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(4)).unwrap();
        for expected_home in [0u8, 1] {
            let mut planned = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
            planned.spark_ranks = 0;
            planned.prefill_lanes = 1;
            planned.requested_pool = Some(262_144);
            // Make one target rank heavier without forcing the Movable's home.
            planned.resident[1 - expected_home as usize].weights += 6 << 30;
            let (owned, scratch) = drafter_inventory(&draft_config(), 8, 8, &[188, 170],
                GlmDraftRepresentation::Fp8Only, 2, cuteafd_core::GqaPlaneKvLayout::Bf16).unwrap();
            planned.drafter_bytes = owned.memory.resident;
            planned.drafter_weights = owned.resident_weights;
            planned.drafter_scratch = scratch;
            planned.drafter_bridge = drafter_bridge_inventory(&draft_config(), 8, 8).unwrap();
            let (p, pg, pw) = admitted_case(&planned, false, 188, true, None).unwrap();
            assert_eq!(p.movables, [(MovableId::Drafter, expected_home)]);
            let mut measured = planned.clone();
            for rank in 0..2 {
                let Baseline::Planned { context_bytes, loaded_bytes } = planned.gpus[rank].1 else { unreachable!() };
                let sampled_code = context_bytes / 3 + loaded_bytes;
                let prepared_controls = 1536;
                let raw_free = measured.gpus[rank].0 - sampled_code - prepared_controls;
                // Runtime credits prepared controls before charging the selected candidate.
                measured.gpus[rank].1 = Baseline::Measured { free_bytes: raw_free + prepared_controls };
                measured.pending_code[rank] = context_bytes - sampled_code;
            }
            let (r, rg, rw) = admitted_case(&measured, false, 188, true, None).unwrap();
            assert_eq!((pg, pw), (rg, rw));
            assert_eq!((&p.movables, p.pool_tokens, &p.layers, p.tp2),
                (&r.movables, r.pool_tokens, &r.layers, r.tp2));
            let bridge = planned.drafter_bridge.as_ref().unwrap();
            for rank in 0..2 {
                let bytes = |placed: &Placement, group: &str| placed.items[rank].iter()
                    .filter(|item| item.group == group).map(|item| item.bytes).sum::<u64>();
                assert_eq!(bytes(&p, "DFlash"), if rank == expected_home as usize { owned.memory.resident - owned.resident_weights.0 } else { 0 });
                for demand in &bridge.demands {
                    if demand.gpu as usize != rank { continue; }
                    let expected = if expected_home == 1 { demand.bytes } else { 0 };
                    assert_eq!(bytes(&p, &demand.group), expected);
                    assert_eq!(bytes(&r, &demand.group), expected);
                }
                assert_eq!(bytes(&p, "DFlash linear/attention scratch"),
                    if rank == expected_home as usize { planned.drafter_scratch[rank] } else { 0 });
                let total = |placed: &Placement| placed.items[rank].iter().map(|item| item.bytes).sum::<u64>();
                assert_eq!(total(&p), total(&r));
            }
        }
    }

    #[test]
    fn remote_dflash_candidate_rejects_absent_owner_and_device() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(2)).unwrap();
        for ranks in [1, 2] {
            let mut input = inputs(&cfg, ranks, inventory::PRO_TOTAL_BYTES);
            input.drafter_bridge = drafter_bridge_inventory(&draft_config(), 8, 8).unwrap();
            if ranks == 2 { input.drafter_bytes = 0; }
            assert!(matches!(contract(&input), Err(planner::Refusal::InvalidFact(_))));
        }
        assert!(drafter_bridge_inventory(&draft_config(), 0, 1).is_err());
        assert!(drafter_bridge_inventory(&draft_config(), 8, 9).is_err());
        assert_eq!(drafter_bridge_inventory(&serde_json::json!({"speculators_model_type":"dspark"}), 8, 8).unwrap(), None);
    }

    #[test]
    fn remote_dflash_bridge_counts_full_rows_and_only_new_allocations() {
        let bridge = remote_dflash_bridge_demands(4096, 154_880, 6, 16 * 8).unwrap();
        assert_eq!(bridge.placement_gpu, 1);
        let actual: Vec<_> = bridge.demands.iter().map(|d|
            (d.gpu, d.category, d.group.as_str(), d.bytes, d.basis)).collect();
        assert_eq!(actual, vec![
            (0, Category::Drafter, "DFlash bridge taps", 100_663_296, Basis::Formula),
            (0, Category::Drafter, "DFlash bridge input ids", 512, Basis::Formula),
            (0, Category::Drafter, "DFlash bridge gathered input", 1_048_576, Basis::Formula),
            (0, Category::Drafter, "DFlash bridge normalized hidden", 1_048_576, Basis::Formula),
            (0, Category::Drafter, "DFlash bridge logits", 79_298_560, Basis::Formula),
            (0, Category::Drafter, "DFlash bridge head scratch", 4_194_304, Basis::Formula),
            (0, Category::Transport, "DFlash bridge exchange", 1536, Basis::Formula),
            (1, Category::Transport, "DFlash bridge exchange", 1536, Basis::Formula),
        ]);
        assert_eq!(bridge.demands.iter().filter(|d| d.gpu == 0).map(|d| d.bytes).sum::<u64>(), 186_255_360);
        // Even tiny direct payloads retain their allocator's 256B minimum.
        let tiny = remote_dflash_bridge_demands(1, 1, 1, 1).unwrap();
        for group in ["DFlash bridge input ids", "DFlash bridge gathered input",
            "DFlash bridge normalized hidden", "DFlash bridge logits"] {
            assert_eq!(tiny.demands.iter().find(|d| d.group == group).unwrap().bytes, 256);
        }
    }

    #[test]
    fn remote_dflash_bridge_rejects_geometry_product_and_total_overflow() {
        for (hidden, vocab, taps, rows) in [(0, 1, 1, 1), (1, 0, 1, 1), (1, 1, 0, 1),
            (1, 1, 1, 0), (1, 1, 1, i32::MAX as u64 + 1)] {
            assert!(matches!(remote_dflash_bridge_demands(hidden, vocab, taps, rows),
                Err(PlacementError::Inventory(_))));
        }
        for (hidden, vocab, taps, rows) in [(u64::MAX, 1, 1, 1), (1, u64::MAX, 1, 1),
            (1, 1, u64::MAX, 1), (u64::MAX / 4096, 1, 1, 1)] {
            assert!(matches!(remote_dflash_bridge_demands(hidden, vocab, taps, rows),
                Err(PlacementError::Overflow(_))));
        }
    }

    #[test]
    fn remote_dflash_bridge_stays_dormant_for_gpu0_only_drafter() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(2)).unwrap();
        let input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        let actual = contract(&input).unwrap().placement;
        assert_eq!(actual.movables, [(MovableId::Drafter, 0)]);
        assert!(actual.items.iter().flatten().all(|d| !d.group.starts_with("DFlash bridge")));
    }

    #[test]
    fn glm5_flash_header_costs_and_fp8_package_scratch_are_static() {
        use crate::{plan::testing::glm5_flash_config, plan::testing::glm5_flash_tensors, plan::testing::write_snapshot};
        use cuteafd_loader_placement::{formats::fp8_experts::Fp8Projection, formats::fp8_experts::Slicing};
        let dir = tempfile::tempdir().unwrap();
        let config = glm5_flash_config(2);
        write_snapshot(dir.path(), &config, &glm5_flash_tensors(&config), None);
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), crate::FAMILIES).unwrap();
        let fp8 = catalog.fp8().unwrap();
        let costs = expert_costs(&catalog, true).unwrap();
        let exact = |tp, rank| Fp8Projection::ALL.iter().map(|&proj| {
            let (bytes, _) = fp8.slice_bytes_with(proj, tp, rank, Slicing::Blocks(128)).unwrap();
            (bytes * fp8.shape().experts).max(256) as u64
                + fp8.scale_region_bytes_with(proj, tp, rank, Slicing::Blocks(128)).unwrap().max(256) as u64
        }).sum::<u64>();
        assert_eq!(costs[0].whole.resident, exact(1, 0));
        assert_eq!(costs[0].half.map(|c| c.resident), [exact(2, 0), exact(2, 1)]);
        let share = dir.path().join("share");
        let package = dir.path().join("lib/fp8/fp8-glmf");
        std::fs::create_dir_all(&share).unwrap();
        std::fs::create_dir_all(&package).unwrap();
        let path = share.join("PROGRAMS.json");
        assert!(expert_workspace(&catalog, Some(&path), 4096, 2).is_err());
        std::fs::write(package.join("manifest.json"), serde_json::json!({"layouts": {
            "tp1": {"abi_version":7,"projection":"bf16","activation":"silu_bf16_product","swiglu_limit":0.0,"swiglu_alpha":1.0,"swiglu_beta":0.0,"weights":"fp8","capacities":[{"capacity":4096,"scratch_bytes":12345}]},
            "tp2": {"abi_version":7,"projection":"bf16","activation":"silu_bf16_product","swiglu_limit":0.0,"swiglu_alpha":1.0,"swiglu_beta":0.0,"weights":"fp8","capacities":[{"capacity":4096,"scratch_bytes":67890}]}}}).to_string()).unwrap();
        assert_eq!(expert_workspace(&catalog, Some(&path), 4096, 1).unwrap(), 12345);
        assert_eq!(expert_workspace(&catalog, Some(&path), 4096, 2).unwrap(), 67890 + 4096 * 4096 * 2);
        assert!(expert_workspace(&catalog, Some(&path), 4097, 2).is_err());
        // Measured GLMf TP2 package ABI maxima, plus its owned BF16 output.
        std::fs::write(package.join("manifest.json"), serde_json::json!({"layouts": {
            "tp2": {"abi_version":7,"projection":"bf16","activation":"silu_bf16_product","swiglu_limit":0.0,"swiglu_alpha":1.0,"swiglu_beta":0.0,"weights":"fp8","capacities":[{"capacity":1024,"scratch_bytes":163779584},
                {"capacity":4096,"scratch_bytes":734346240}]}}}).to_string()).unwrap();
        for (rows, scratch) in [(1024, 163779584), (4096, 734346240)] {
            assert_eq!(expert_workspace(&catalog, Some(&path), rows, 2).unwrap(), scratch + rows * 4096 * 2);
        }
        let cfg = GlmNextConfig::from_hf(&config).unwrap();
        let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open(dir.path()).unwrap();
        assert_eq!(crate::families::glm5_flash::resident::router_replica_bytes(&checkpoint, &cfg, 2).unwrap(),
            288 * 4096 * 2 + 288 * 4);
    }

    #[test]
    fn glm5_flash_nvfp4_requires_native_a4_package_scratch() {
        use crate::{plan::testing::glm5_flash_config, plan::testing::glm5_flash_tensors, plan::testing::nvfp4, plan::testing::write_snapshot};
        let dir = tempfile::tempdir().unwrap();
        let mut config = glm5_flash_config(2);
        config["quantization_config"] = serde_json::json!({"quant_method":"modelopt", "quant_algo":"NVFP4",
            "config_groups":{"group_0":{"weights":{"num_bits":4,"type":"float","group_size":16}}}});
        let mut tensors = glm5_flash_tensors(&config);
        tensors.retain(|(name, ..)| !name.contains(".mlp.experts."));
        for expert in 0..288 {
            for (proj, n, k) in [("gate_proj", 2048, 4096), ("up_proj", 2048, 4096), ("down_proj", 4096, 2048)] {
                tensors.extend(nvfp4(&format!("model.language_model.layers.1.mlp.experts.{expert}.{proj}"), n, k));
            }
        }
        write_snapshot(dir.path(), &config, &tensors, None);
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), crate::FAMILIES).unwrap();
        assert_eq!(catalog.fp8().unwrap().format(), cuteafd_loader_placement::formats::fp8_experts::ExpertFormat::Nvfp4);
        let share = dir.path().join("share");
        std::fs::create_dir_all(&share).unwrap();
        let manifest = share.join("PROGRAMS.json");
        let package = |name: &str, scratch| {
            let root = dir.path().join("lib/fp8").join(name);
            std::fs::create_dir_all(root.join("tp2")).unwrap();
            std::fs::write(root.join("manifest.json"), serde_json::json!({"layouts":{
                "tp2":{"abi_version":7,"projection":"bf16","activation":"silu_bf16_product","swiglu_limit":0.0,"swiglu_alpha":1.0,"swiglu_beta":0.0,"weights":"fp8","capacities":[{"capacity":4096,"scratch_bytes":scratch}]}}}).to_string()).unwrap();
            root
        };
        package("fp8-glmf-nvfp4", 12345);
        let a4 = package("fp8-glmf-nvfp4a4", 67890);
        // work/p0 at 2b373eeb29 defaulted A4 on and chose this installed
        // directory before its obsolete weight-only fallback.
        let baseline = if a4.join("tp2").is_dir() { a4.clone() }
            else { dir.path().join("lib/fp8/fp8-glmf-nvfp4") };
        let selected = dir.path().join("lib/fp8")
            .join(catalog.fp8().unwrap().format().package_name("glmf"));
        assert_eq!(selected.join("tp2"), baseline.join("tp2"));
        assert_eq!(selected, a4);
        let output = 4096 * 4096 * 2;
        assert_eq!(expert_workspace(&catalog, Some(&manifest), 4096, 2).unwrap(), 67890 + output);
        std::fs::remove_dir(a4.join("tp2")).unwrap();
        assert!(expert_workspace(&catalog, Some(&manifest), 4096, 2).is_err());
    }

    #[test]
    fn hop_control_exists_only_for_two_rank_layer_executor() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(2)).unwrap();
        for mode in [AttentionPlacement::Heads, AttentionPlacement::Context, AttentionPlacement::Layers] {
            let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
            input.attention.mode = mode;
            input.index = if mode == AttentionPlacement::Heads { cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Keys }
                else { cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Compact };
            let process = admission::ProcessOwners::new((512 << 30, 512 << 30), 8 << 30).with_spark_capacities(cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes());
            let prepared = admission::prepare(&input, 188, true, process).unwrap();
            let solved = prepared.admit().unwrap();
            let count = solved.placement.items.iter().flatten().filter(|item|
                item.group == "residual hop control").count();
            assert_eq!(count, if mode == AttentionPlacement::Layers { 2 } else { 0 });
        }
    }

    #[test]
    fn unit_admission_keeps_every_shared_policy_wave_without_clamping() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(45)).unwrap();
        let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        input.prefill_lanes = 4;
        for mode in [AttentionPlacement::Heads, AttentionPlacement::Context] {
            input.attention.mode = mode;
            assert_eq!(GlmfWorkingSet::candidate(&input, 0).unwrap().prefill_lanes, 4);
        }
        input.attention.mode = AttentionPlacement::Layers;
        for lanes in 1..=cuteafd_loader_placement::serving_capacity::prefill_waves::MAX_WAVES {
            input.prefill_lanes = lanes;
            for onboard in [0, input.experts.len()] {
                let working = GlmfWorkingSet::candidate(&input, onboard).unwrap();
                assert_eq!(working.prefill_lanes, lanes);
                validate_layer_pipeline_lanes(working.prefill_lanes, working.prefill_lanes as usize).unwrap();
            }
        }
        for lanes in [0, 5] {
            input.prefill_lanes = lanes;
            assert!(GlmfWorkingSet::candidate(&input, 0).is_err());
        }
    }

    #[test]
    fn candidate_mla_modes_have_no_replicated_kv_and_keep_kda_split() {
        let mut config = crate::plan::testing::glm5_flash_config(45);
        config["text_config"]["layer_types"] = serde_json::json!((0..45).map(|l|
            if l % 4 == 3 { "deepseek_sparse_attention" } else { "linear_attention" }).collect::<Vec<_>>());
        let cfg = GlmNextConfig::from_hf(&config).unwrap();
        for sparks in [0, 4] {
            let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
            input.spark_ranks = sparks;
            input.prefill_lanes = if sparks == 0 { 1 } else { 2 };
            input.onboard = Onboard::Layers(if sparks == 0 { input.experts.len() } else { 0 });
            input.pool_marks = false;
            input.drafter_bytes = 0;
            input.requested_pool = Some(2 << 20);
            // Synthetic experts isolate cache storage while retaining the real
            // working-set, TP2, graph and per-layer hop admission arithmetic.
            for expert in &mut input.experts { expert.whole = Bytes2::default(); expert.half = [Bytes2::default(); 2]; }
            let heads = contract(&input).map(|a| a.placement).unwrap();
            let heads_bytes = replicated_mla_bytes(&cfg, input.index, &heads).unwrap();
            assert_eq!(heads_bytes, 11 * (256 * (528 + 512) + 64 * 132) * (2 << 20) / 256);
            // Two-GPU heads with compact index cache: cuts replicated MLA KV by 47.72% while
            // accounting for every compact tail, replay buffer, and paged KV granule on both GPUs.
            input.index = cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Compact;
            input.attention.mode = AttentionPlacement::Heads;
            let heads_compact_admitted = contract(&input).unwrap();
            let heads_compact = &heads_compact_admitted.placement;
            assert_eq!(heads_compact.attention_placement, AttentionPlacement::Heads);
            assert_eq!(heads_compact.pool_tokens, 2 << 20);
            assert!(heads_compact.layers.iter().all(|layer| layer.mode == LayerMode::HeadSplit));
            let heads_compact_replicated = replicated_mla_bytes(&cfg, input.index, heads_compact).unwrap();
            assert_eq!(heads_compact_replicated, 11 * (256 * 528 + 64 * 132) * (2 << 20) / 256);
            assert_eq!(heads_bytes - heads_compact_replicated, 11 * 256 * 512 * (2 << 20) / 256);
            for gpu in 0..2 {
                let tails_replay: u64 = heads_compact.items[gpu].iter()
                    .filter(|item| item.group == "DSA index tails and replay")
                    .map(|item| item.bytes).sum();
                assert_eq!(tails_replay,
                    11 * cuteafd_loader_placement::serving_capacity::GLMF_INDEX_TAIL_BYTES * input.state_slots
                        + 11 * input.decode_rows * 512);
            }
            // Exact named admission: zero `index-keys` pool backing, named `records`/`pool-keys`/
            // `metadata` backings and zero `"other"` items on both GPUs, with every phase in budget.
            for gpu in 0..2 {
                let ids: std::collections::BTreeSet<&str> = heads_compact_admitted.solved.facts.allocations.iter()
                    .filter(|a| a.location == cuteafd_loader_placement::placement::planner::Location::coordinator(gpu as u8))
                    .map(|a| a.id.as_str()).collect();
                assert!(ids.contains(format!("glmf.pool.{gpu}.records").as_str()));
                assert!(ids.contains(format!("glmf.pool.{gpu}.pool-keys").as_str()));
                assert!(ids.contains(format!("glmf.pool.{gpu}.metadata").as_str()));
                assert!(!ids.contains(format!("glmf.pool.{gpu}.index-keys").as_str()));
                assert!(heads_compact.items[gpu].iter().all(|item| item.group != "other"));
            }
            for phase in &heads_compact_admitted.solved.phases {
                assert!(phase.owned + phase.opaque <= phase.available, "phase exceeded budget: {phase:?}");
            }
            let heads_compact_runtime = contract(&sampled(&input)).unwrap().placement;
            assert_sampled_parity(heads_compact, &heads_compact_runtime);
            for mode in [AttentionPlacement::Context, AttentionPlacement::Layers] {
                input.index = cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Compact;
                input.attention.mode = mode;
                let placed = contract(&input).unwrap().placement;
                assert_eq!(placed.attention_placement, mode);
                assert_eq!(placed.pool_tokens, 2 << 20);
                assert_eq!(replicated_mla_bytes(&cfg, input.index, &placed).unwrap(), 0);
                assert!(placed.layers.iter().zip(&cfg.attention).filter(|(_, kind)| **kind == GlmNextAttention::Kda)
                    .all(|(layer, _)| layer.mode == LayerMode::HeadSplit));
                let mla: Vec<_> = placed.layers.iter().zip(&cfg.attention).filter(|(_, kind)| **kind == GlmNextAttention::Mla)
                    .map(|(layer, _)| layer.mode).collect();
                if mode == AttentionPlacement::Context {
                    assert_eq!(mla, vec![LayerMode::ContextSplit; 11]);
                } else {
                    assert_eq!(mla, (0..11).map(|i| LayerMode::Whole { gpu: (i % 2) as u8,
                        ffn: FfnMode::Split }).collect::<Vec<_>>());
                }
                let facts = facts(&input).unwrap();
                let geometry = &facts.geometry;
                let units = (2 << 20) / 256;
                let cost = |units: u64| facts.mla_layers.iter().enumerate().map(|(gpu, &layers)| {
                    let rank = &geometry.ranks[gpu];
                    let pieces = cache::glm_flash_mla_unit_pieces(input.cfg, input.index, input.attention.mode).iter()
                        .map(|&(_, per_layer)| per_layer * layers).filter(|&piece| piece > 0)
                        .map(|piece| cuteafd_loader_placement::placement::planner::ByteCurve::paged(piece, piece,
                            cuteafd_loader_placement::placement::planner::SM120_ALLOCATION_GRANULARITY_BYTES, layers, u64::MAX)
                            .at(units).unwrap()).sum::<u64>();
                    pieces + (rank.pool_metadata_unit_bytes + rank.glmf_pool_mark_backing_unit_bytes(input.pool_marks)) * units
                }).sum::<u64>();
                let pool_bytes: u64 = placed.items.iter().flatten().filter(|item| item.group == "KV pool")
                    .map(|item| item.bytes).sum();
                // One device request per pool piece and resident MLA layer, each rounded to
                // its own driver granule; the unit-index metadata is one linear allocation.
                assert_eq!(pool_bytes, cost(units));
                let runtime = contract(&sampled(&input)).unwrap().placement;
                assert_sampled_parity(&placed, &runtime);
                assert_eq!(placed.layers, runtime.layers);
                assert_eq!(placed.pool_tokens, runtime.pool_tokens);
            }
        }
    }

    #[test]
    fn whole_owner_selection_uses_actual_residency_drafter_and_measured_headroom() {
        use crate::families::glm5_flash::resident::resident_weights_placed;
        use crate::{plan::testing::glm5_flash_config, plan::testing::glm5_flash_tensors, plan::testing::write_snapshot};
        // One MLA means the other rank has KDA state but no MLA cache tails.
        let config = glm5_flash_config(2);
        let cfg = GlmNextConfig::from_hf(&config).unwrap();
        let dir = tempfile::tempdir().unwrap();
        write_snapshot(dir.path(), &config, &glm5_flash_tensors(&config), None);
        let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open(dir.path()).unwrap();
        for expected in [1, 0] {
            let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
            input.spark_ranks = 0;
            input.prefill_lanes = 1;
            input.index = cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Compact;
            input.requested_pool = Some(2 << 20);
            input.attention.mode = AttentionPlacement::Layers;
            input.workspace = workspace_fixture(2, 0);
            input.local_workspace = workspace_fixture(2, 0);
            // The ordinary drafter stays on GPU0. Reversing headroom with a real
            // peer workspace demand must reverse ownership, not add a rank knob.
            if expected == 0 { input.local_workspace[1].demand.bytes = 8 << 30; }
            input.resident = resident_weights_placed(&checkpoint, &cfg, cfg.layers, 2,
                input.representation, AttentionPlacement::Layers, 0).unwrap();
            let mut alternate = input.clone();
            alternate.attention.first_owner = 1;
            alternate.resident = resident_weights_placed(&checkpoint, &cfg, cfg.layers, 2,
                input.representation, AttentionPlacement::Layers, 1).unwrap();
            let selected = admitted_case(&input, false, 188, true, Some(&alternate.resident)).unwrap();
            assert_eq!(placed_attention(input.attention, &selected.0).first_owner, expected);
            assert_eq!(placed_attention(input.attention, &selected.0).first_owner, expected);
            assert_eq!(selected.0.pool_tokens, 2 << 20);
            assert_eq!(selected.0.movables, [(MovableId::Drafter, 0)]);
            let mut measured_input = input.clone();
            for (capacity, baseline) in &mut measured_input.gpus {
                let Baseline::Planned { context_bytes, loaded_bytes } = *baseline else { unreachable!() };
                *baseline = Baseline::Measured { free_bytes: *capacity - context_bytes - loaded_bytes };
            }
            let runtime = admitted_case(&measured_input, false, 188, true, Some(&alternate.resident)).unwrap();
            assert_sampled_parity(&selected.0, &runtime.0);
            let resident = if expected == 0 { &input.resident } else { &alternate.resident };
            for rank in 0..2 {
                let bytes: u64 = selected.0.items[rank].iter().filter(|i| i.group == "weight arena")
                    .map(|i| i.bytes).sum();
                assert_eq!(bytes, resident[rank].weights
                    + if embedding_home(&selected.0) as usize == rank { resident.iter().map(|r| r.embedding).sum::<u64>()
                        + (256 - resident[rank].weights % 256) % 256 } else { 0 }
                    + if rank == 0 { input.drafter_weights.0 } else { 0 });
            }
        }
    }

    #[test]
    fn embedding_home_equalizes_complete_inventory_and_matches_measured_admission() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(4)).unwrap();
        for requested in [None, Some(262_144)] {
            for expected in [0, 1] {
                let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
                input.spark_ranks = 0;
                input.prefill_lanes = 1;
                input.requested_pool = requested;
                // Include a cold tower/foreign reservation in the sampled baseline,
                // not a device-index preference. Reverse it to reverse the home.
                let busy = 1 - expected;
                let Baseline::Planned { loaded_bytes, .. } = &mut input.gpus[busy].1 else { unreachable!() };
                *loaded_bytes += 8 << 30;
                let (planned, _, _) = admitted_case(&input, false, 188, true, None).unwrap();
                assert_eq!(embedding_home(&planned), expected as u8);
                assert_eq!(planned.movables, [(MovableId::Drafter, 0)]);
                let bytes = input.resident[0].embedding;
                for rank in 0..2 {
                    let charged: u64 = planned.items[rank].iter().filter(|item|
                        item.category == Category::Embedding).map(|item| item.bytes).sum();
                    assert_eq!(charged, 0, "embedding is an uncharged alias of its target arena");
                    let arena: u64 = planned.items[rank].iter().filter(|i| i.group == "weight arena").map(|i| i.bytes).sum();
                    assert_eq!(arena, input.resident[rank].weights + if rank == expected { bytes } else { 0 }
                        + if rank == 0 { input.drafter_weights.0 } else { 0 });
                }
                let mut sampled = input.clone();
                for (capacity, baseline) in &mut sampled.gpus {
                    let Baseline::Planned { context_bytes, loaded_bytes } = *baseline else { unreachable!() };
                    *baseline = Baseline::Measured { free_bytes: *capacity - context_bytes - loaded_bytes };
                }
                let (runtime, _, _) = admitted_case(&sampled, false, 188, true, None).unwrap();
                assert_sampled_parity(&planned, &runtime);
                input.resident[0].embedding = 0;
                let host = admitted_case(&input, false, 188, true, None).unwrap().0;
                assert_eq!(embedding_home(&host), 0);
                assert!(host.items.iter().flatten().filter(|item| item.category == Category::Embedding)
                    .all(|item| item.bytes == 0));
            }
        }
    }

    #[test]
    fn whole_owner_score_charges_reserved_units_and_original_ties() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(2)).unwrap();
        let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        input.spark_ranks = 0;
        input.prefill_lanes = 1;
        input.attention = GlmfAttention { mode: AttentionPlacement::Layers, first_owner: 1, ..Default::default() };
        input.index = cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Compact;
        input.requested_pool = Some(262_144);
        let a = admitted_case(&input, false, 188, true, Some(&input.resident)).unwrap();
        let b = admitted_case(&input, false, 188, true, Some(&input.resident)).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.0.pool_tokens, 262_144);
        assert_eq!(a.0.onboard_layers, input.experts.len());
    }

    #[test]
    fn owner_inventory_is_optional_for_heads_and_context_and_invalid_elsewhere() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(2)).unwrap();
        for mode in [AttentionPlacement::Heads, AttentionPlacement::Context, AttentionPlacement::Layers] {
            let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
            input.attention.mode = mode;
            input.index = if mode == AttentionPlacement::Heads { cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Keys }
                else { cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Compact };
            let original = admitted_case(&input, false, 188, true, None).unwrap();
            assert_eq!(placed_attention(input.attention, &original.0), input.attention);
            if mode != AttentionPlacement::Layers {
                assert!(matches!(admitted_case(&input, false, 188, true, Some(&input.resident)),
                    Err(planner::Refusal::InvalidFact(_))));
            }
            for count in [0, 1, 3] {
                let malformed = vec![input.resident[0].clone(); count];
                assert!(matches!(admitted_case(&input, false, 188, true, Some(&malformed)),
                    Err(planner::Refusal::InvalidFact(_))));
            }
        }
    }

    #[test]
    fn whole_two_rtx_planner_and_runtime_charge_every_router_replica_once() {
        use crate::{families::glm5_flash::resident::resident_weights_placed, families::glm5_flash::resident::router_replica_bytes};
        use crate::{plan::testing::glm5_flash_config, plan::testing::glm5_flash_tensors, plan::testing::write_snapshot};
        let config = glm5_flash_config(6);
        let cfg = GlmNextConfig::from_hf(&config).unwrap();
        let dir = tempfile::tempdir().unwrap();
        write_snapshot(dir.path(), &config, &glm5_flash_tensors(&config), None);
        let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open(dir.path()).unwrap();
        // Independent upload arithmetic: each routed layer replicates a BF16 gate
        // matrix and an FP32 correction vector, each allocation floored at 256 bytes.
        let routed = cfg.dense.iter().filter(|&&dense| !dense).count() as u64;
        let routers = routed * ((cfg.experts * cfg.hidden * 2) as u64).max(256)
            + routed * ((cfg.experts * 4) as u64).max(256);
        assert_eq!(router_replica_bytes(&checkpoint, &cfg, cfg.layers).unwrap(), routers);
        assert!(routers > 0);
        for first_owner in [0, 1] {
            let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
            input.spark_ranks = 0;
            input.prefill_lanes = 1;
            input.attention = GlmfAttention { mode: AttentionPlacement::Layers, first_owner,
                ..Default::default() };
            input.index = cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Compact;
            input.resident = resident_weights_placed(&checkpoint, &cfg, cfg.layers, 2,
                input.representation, AttentionPlacement::Layers, first_owner as usize).unwrap();
            let placed = contract(&input).unwrap().placement;
            for rank in 0..2 {
                let charged: u64 = placed.items[rank].iter()
                    .filter(|item| item.group == "weight arena").map(|item| item.bytes).sum();
                assert_eq!(charged, input.resident[rank].weights
                    + if embedding_home(&placed) as usize == rank { input.resident.iter().map(|r| r.embedding).sum::<u64>()
                        + (256 - input.resident[rank].weights % 256) % 256 } else { 0 }
                    + if rank == 0 { input.drafter_weights.0 } else { 0 });
                assert!(charged >= routers);
                assert!(!placed.items[rank].iter().any(|item| item.group == "router replica"),
                    "routers are part of target weights, never an extra demand");
            }
            let admitted = contract(&sampled(&input)).unwrap().placement;
            assert_sampled_parity(&placed, &admitted);
            assert_eq!(placed.layers, admitted.layers);
            assert_eq!(placed.pool_tokens, admitted.pool_tokens);
            // Removing only router headers from the inventory changes each rank's
            // charge by precisely the actual replica bytes, independent of owner.
            let mut no_router = cuteafd_loader_placement::plan::Checkpoint::open(dir.path()).unwrap();
            for tensor in &mut no_router.tensors {
                if tensor.meta.name.contains(".mlp.gate.") {
                    tensor.meta.byte_length = 0;
                    tensor.meta.shape = vec![0];
                }
            }
            let floor = routed * 2 * 256;
            let without = resident_weights_placed(&no_router, &cfg, cfg.layers, 2,
                input.representation, AttentionPlacement::Layers, first_owner as usize).unwrap();
            for rank in 0..2 {
                assert_eq!(input.resident[rank].weights - without[rank].weights, routers - floor);
            }
        }
    }

    #[test]
    fn candidate_context_inventory_matches_exchange_and_allocation_floor() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(4)).unwrap();
        let context = GlmfAttention { mode: AttentionPlacement::Context, topk_scratch: 123456,
            partial_scratch: 654321, ..Default::default() };
        let buffers = context_buffers(&cfg, 1 << 20, 4096, 3, context);
        assert_eq!((buffers.query_row_bytes, buffers.partial_row_bytes, buffers.candidate_row_bytes),
            (32768, 32896, 4096));
        assert_eq!(buffers.lanes, 1);
        let workspace = context_workspace(&cfg, 1 << 20, 4096, 3, context);
        let (sink, workspace) = workspace.split_last().unwrap();
        assert_eq!(*sink, ("disabled sink", 0));
        assert_eq!(workspace.len(), 11);
        assert_eq!(workspace[workspace.len() - 2].1, 3 * 3 * 9 * 8);
        assert_eq!(workspace.last().unwrap().1, (1 << 20) / 256 * 4);
        assert_eq!(buffers.workspace_bytes, 256 + workspace.iter().map(|&(_, bytes)| bytes.max(256)).sum::<u64>());
        let demands = buffers.demands().unwrap();
        for gpu in 0..2 {
            let bytes = |group: &str| demands.iter().find(|d| d.gpu == gpu && d.group == group).unwrap().bytes;
            assert_eq!(bytes("context staging"), 2 * (1 << 20) / 256 * (256 * 528 + 64 * 132));
            assert_eq!(bytes("context exchange"), ContextExchangeLayout::new(&buffers).bytes().unwrap());
            assert_eq!(bytes("context workspace"), buffers.workspace_bytes);
        }
    }

    #[test]
    fn glm5_flash_resolves_auto_to_context_or_layers_without_replicating_kv() {
        let programs = Some(GlmfAttention { mode: AttentionPlacement::Context, topk_scratch: 7, partial_scratch: 9,
            ..Default::default() });
        use AttentionPlacement::{Context, Heads, Layers};
        assert_eq!(resolve_attention(None, 2, programs).unwrap().mode, Context);
        assert_eq!(resolve_attention(None, 1, programs).unwrap().mode, Heads);
        assert_eq!(resolve_attention(Some(Heads), 2, programs).unwrap().mode, Heads);
        assert_eq!(resolve_attention(None, 1, None).unwrap().mode, Heads);
        assert_eq!(resolve_attention(Some(Heads), 2, None).unwrap().mode, Heads);
        assert_eq!(resolve_attention(Some(Context), 2, programs).unwrap().topk_scratch, 7);
        assert_eq!(resolve_attention(None, 2, None).unwrap().mode, Layers);
        // Only explicit context fails without its programs.
        for (requested, gpus, programs) in [(Some(Context), 2, None)] {
            let error = resolve_attention(requested, gpus, programs).unwrap_err();
            assert!(matches!(error, PlacementError::MissingContextPrograms { family: "glm5_flash", .. }),
                "{requested:?}: {error}");
            assert!(error.to_string().contains("glmf_dsa_candidate_merge"), "{error}");
        }
        for (mode, gpus, programs) in [(Context, 1, programs), (Layers, 1, programs)] {
            assert!(matches!(resolve_attention(Some(mode), gpus, programs), Err(PlacementError::AttentionPlacement { .. })));
        }
        let cfg_heads = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(2)).unwrap();
        let mut reference = None;
        for programs in [programs, None] {
            let mut i = inputs(&cfg_heads, 2, inventory::PRO_TOTAL_BYTES);
            i.attention = resolve_attention(Some(Heads), 2, programs).unwrap();
            let placed = contract(&i).map(|a| a.placement).unwrap();
            assert_eq!(placed.attention_placement, Heads);
            assert!(placed.layers.iter().all(|layer| layer.mode == LayerMode::HeadSplit));
            if let Some(expected) = &reference { assert_eq!(&placed, expected); }
            reference = Some(placed);
            i.attention = resolve_attention(None, 2, programs).unwrap();
            i.index = if i.attention.mode == Context { cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Compact }
                else { cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Keys };
            let placed = contract(&i).map(|a| a.placement).unwrap();
            assert_eq!(placed.attention_placement, if programs.is_some() { Context } else { Layers });
        }
        // Explicit layers does not need the context programs.
        for programs in [programs, None] {
            assert_eq!(resolve_attention(Some(Layers), 2, programs).unwrap().mode, Layers);
        }
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(2)).unwrap();
        let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        let geometry = facts(&input).unwrap();
        assert!(geometry.layers.iter().filter(|l| l.kind == AttentionClass::Kda).all(|l| l.kv_unit.unit_bytes_context.is_none()));
        assert!(geometry.layers.iter().filter(|l| l.kind == AttentionClass::Dsa).all(|l| l.kv_unit.unit_bytes_context.is_some()));
        assert_eq!(contract(&input).unwrap().placement.attention_placement, Heads);
        input.attention.mode = Layers;
        input.index = cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Compact;
        let placed = contract(&input).unwrap().placement;
        assert_eq!(placed.attention_placement, Layers);
        assert!(placed.layers.iter().zip(&cfg.attention).all(|(layer, kind)|
            if *kind == GlmNextAttention::Kda { layer.mode == LayerMode::HeadSplit } else {
                matches!(layer.mode, LayerMode::Whole { ffn: FfnMode::Split, .. })
            }));
    }

    #[test]
    fn explicit_layers_keep_the_context_default_and_single_rank_owner_executor() {
        let executor = cuteafd_loader_placement::placement::executor_modes::GLM5_FLASH;
        assert_eq!(executor.attention_default(), AttentionPlacement::Context);
        assert_eq!(executor.check_attention(Some(AttentionPlacement::Layers), 2, true).unwrap(), AttentionPlacement::Layers);
        assert!(executor.check_attention(Some(AttentionPlacement::Layers), 1, false).is_err());
        for gpu in 0..2 {
            assert!(executor.runs(LayerMode::Whole { gpu, ffn: FfnMode::Split }));
        }
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(2)).unwrap();
        let one = inputs(&cfg, 1, inventory::PRO_TOTAL_BYTES);
        let placed = contract(&one).map(|a| a.placement).unwrap();
        assert!(placed.layers.iter().all(|layer| layer.mode == LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner }));
        executor.check(&placed).unwrap();
    }

    #[test]
    fn marks_and_host_copies_are_planned_with_the_drafters_rings() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(2)).unwrap();
        for (ranks, rings) in [(1, [21_626_880, 0]), (2, [21_626_880, 0]), (2, [10_813_440; 2])] {
            let mut input = inputs(&cfg, ranks, inventory::PRO_TOTAL_BYTES);
            let planned = |input: &GlmfInputs<'_>| {
                let marks = facts(input).unwrap().fixed.iter().filter(|demand| demand.demand.group == "marks")
                    .map(|demand| demand.demand.bytes).collect::<Vec<_>>();
                (marks, admission::host_geometry_before_weights(input).unwrap().mark_bytes)
            };
            let (without, host) = planned(&input);
            input.mark_rings = rings;
            let (with, hosted) = planned(&input);
            for rank in 0..ranks { assert_eq!(with[rank] - without[rank], input.mark_slots * rings[rank], "{ranks} GPUs, GPU {rank}"); }
            assert_eq!(hosted - host, rings.iter().sum::<u64>());
        }
    }

    #[test]
    fn glm5_flash_split_without_tp2_cannot_place_whole_experts() {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(2)).unwrap();
        let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        for expert in &mut input.experts { expert.tp2 = false; }
        let placed = contract(&input).map(|a| a.placement).unwrap();
        assert_eq!(placed.onboard_layers, 0);
        input.onboard = Onboard::Layers(1);
        assert!(contract(&input).map(|a| a.placement).is_err());
    }
}


#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub mod fixture {
    use super::*;
    pub(super) fn workspace_fixture(ranks: usize, bytes: u64) -> Vec<GlmfBufferDemand> {
        (0..ranks).map(|rank| GlmfBufferDemand::new(GlmfComponent::Always,
            rank as u8, Category::Workspace, "steps", bytes, Basis::Formula)).collect()
    }

    pub fn inputs(cfg: &GlmNextConfig, ranks: usize, capacity: u64) -> GlmfInputs<'_> {
        let context = ArchContext::coordinator(capacity, None).context_bytes;
        GlmfInputs { native_core: None, decode_graphs: true, target_pool_tokens: None, resident_weight_limit: None, spark_reply_format: cuteafd_core::SparkReplyFormat::Bf16, context: cuteafd_loader_placement::placement::planner::Context::pinned(262_144),
            attention: Default::default(), cfg, layers: cfg.layers,
            gpus: (0..ranks).map(|rank| (capacity, Baseline::Planned {
                context_bytes: context + inventory::loaded_code_allowance("glmf", "exl3", ranks == 2,
                    rank as u8, ArchContext::for_device("sm_120", capacity), None).bytes,
                loaded_bytes: 0 })).collect(), pending_code: vec![0; ranks], local_tp2_exl3: false, headroom_bytes: 1 << 30,
            spark_ranks: 4, prefill_lanes: 2, prefill_rows: 4096, decode_rows: 64, partial_bytes: 2,
            max_context: 262_144, sequences: 8, speculation: true, state_slots: 8, mark_slots: 16, mark_rings: [0; 2], pool_marks: false,
            index: cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Keys, kda_state_bytes: 4, shared_replay: false,
            representation: GlmfRepresentation::default(), blas_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::Native,
            resident: (0..ranks).map(|rank| GlmfResidentRank {
                embedding: if rank == 0 { 1 << 30 } else { 0 }, weights: (5 << 30) + if rank == 1 { 64 << 20 } else { 0 } }).collect(), workspace: workspace_fixture(ranks, 3 << 30), local_workspace: workspace_fixture(ranks, 2 << 30),
            experts: cfg.dense.iter().filter(|&&dense| !dense).map(|_| ExpertCost {
                whole: Bytes2 { resident: 2 << 30, staging: 0 },
                half: [Bytes2 { resident: 1 << 30, staging: 0 }; 2], tp2: ranks == 2, whole_supported: true, spark_ok: true }).collect(),
            expert_workspace: 128 << 20, tp2_workspace: [128 << 20; 2], drafter_bytes: 3 << 30, drafter_weights: ResidentWeights(2 << 30),
            drafter_scratch: vec![0; ranks], drafter_requests: None, drafter_bridge: None, requested_pool: None, onboard: default_onboard(),
            expert_swap_boundary: cuteafd_core::expert_cache::ExpertSwapBoundary::Off,
            expert_static_ranking: None,
            saved_use: None,
            expert_static_budget_bytes: None,

        }
    }

}
