//! DeepSeek V4 (Flash/Pro) onto the shared solver: the one place that turns
//! V4's cache geometry, workspace formulas, exchange slots and expert
//! residency into a [`Contract`]. `plan --layout` and serve-dsv4 both call
//! [`prepare`] and [`production_request`]; they differ only in a
//! [`V4Inputs::gpus`] baseline.
//!
//! V4's reserve envelope, the 262K legacy expert reserve and the per-device
//! pool sizing live here, once.
mod admission;
mod host;
pub use admission::{prepare, production_request, AdmittedV4, PreparedV4};
pub use host::{pool_units, HostPrefix, PinnedTables, V4Host};

use crate::families::deepseek_v4::DeepseekV4Config;
use cuteafd_loader_placement::placement::*;
use crate::{serving_capacity::deepseek_v4_cache_geometry, serving_capacity::deepseek_v4_expert_cost, serving_capacity::deepseek_v4_layer_unit_bytes, serving_capacity::V4ExpertCost, serving_capacity::V4WorkspaceRank};
use cuteafd_core::memory_layout::{Basis, Category};

/// Step workspace allowance per role at 4096 prefill rows, used only when no
/// program manifest gives the exact geometry.
pub const WORKSPACE_BYTES: [u64; 3] = [gib(480), gib(414), gib(355)];
/// The largest pool a fixed onboard fills: V4's compressed slots are i32
/// indices of `tokens / 4` C4 groups, so 2^31 tokens stays well inside them.
pub const POOL_CEILING_TOKENS: u64 = 1 << 31;

const fn gib(hundredths: u64) -> u64 { hundredths * (1 << 30) / 100 }

/// Everything V4 admission depends on, gathered by the caller from the
/// checkpoint, the program manifest and the CLI.
#[derive(Debug, Clone)]
pub struct V4Inputs {
    pub target_pool: Option<u64>,
    pub decode_graphs: bool,
    pub decode_graph_buckets: cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode,
    /// Selected checkpoint, device and attention records match the #317 max card.
    pub bucket_census_programs: bool,
    pub expert_usage: bool,
    pub resident_weight_limit: Option<ResidentWeights>,
    pub spark_reply_format: cuteafd_core::SparkReplyFormat,
    /// Shared model extent and optional operator context pin.
    pub serving_context: cuteafd_loader_placement::placement::planner::Context,
    pub cfg: DeepseekV4Config,
    /// The admitted target/dSpark weight arenas and their Load-only startup owners.
    pub weights: crate::families::deepseek_v4::resident::WeightInventory,
    /// dSpark stages that hold caches (all the checkpoint's stages).
    pub cache_stages: usize,
    /// Per-GPU cap and baseline; one or two entries. Each keeps the memory
    /// policy's named reserve (`placement::reserve::gpu("deepseek_v4")`) free.
    /// The baseline's occupancy is charged once as the named Runtime
    /// `context+modules` owner, so the cap starts whole on both sides (#1614).
    pub gpus: Vec<(u64, Baseline)>,
    pub spark_ranks: usize,
    pub sequences: u64,
    pub prefill_rows: u64,
    pub prefill_waves: u64,
    pub decode_rows: u64,
    /// Per-handoff Spark decode rows (equal to `decode_rows` for EXL3/FP8; capped at 80 for Native MXFP4).
    pub spark_decode_rows: u64,
    pub max_context: u64,
    /// Prefix mark slots (`MarkArena::slots_for`), 0 without a prefix cache.
    pub mark_slots: u64,
    /// Exact per-rank step workspaces from the program manifest, or `None`
    /// for the calibrated allowance.
    pub workspace: Option<Vec<V4WorkspaceRank>>,
    /// Per-layer whole-layer residency (backbone routed layers in order),
    /// empty when routed experts never stay on RTX.
    pub experts: Vec<V4ExpertCost>,
    /// Whole dSpark costs; used on GPU0 unless `draft_half` selects TP2.
    pub draft: Vec<V4ExpertCost>,
    /// dSpark halves in stage order; empty for the single-GPU/explicit-off arena.
    pub draft_half: Vec<[V4ExpertCost; 2]>,
    /// Half-layer residency per routed backbone layer and rank.
    pub experts_half: Vec<[V4ExpertCost; 2]>,
    pub tp2_workspace: [u64; 2],
    /// Force FP32 FFN payloads for prefill as well as decode.
    pub exchange_f32: bool,
    /// The local expert arena's workspace.
    pub expert_workspace: u64,
    pub first_routed: usize,
    pub requested_pool: Option<u64>,
    /// `RTX_EXPERT_LAYERS` / `--rtx-expert-layers`.
    pub onboard: Onboard,
    /// Per GPU, selected-program code still to load by ready
    /// (`CodeAllowance::pending`): the planner's allowance offline, the measured
    /// remainder serve-dsv4 can still attribute. Charged as the named Runtime
    /// `loaded code` owner, never folded into a free-memory sample (#1614).
    pub pending_code: Vec<u64>,
    /// The build's C4 token-split programs (`manifest_context`), required for
    /// automatic or explicit context placement on two GPUs.
    pub context: Option<V4Context>,
    /// `--attention-placement`: `None` is auto (the family's recorded default).
    pub attention: Option<AttentionPlacement>,
    /// Owners a caller adds after the family's own facts (an RTX media tower).
    /// They are priced exactly like a fixed demand, so the same admission runs.
    pub extra: Vec<Demand>,
    /// Each GPU's physical capacity, apart from the logical ceiling in `gpus`;
    /// empty when they are the same card size.
    pub physical_bytes: Vec<u64>,
    /// The coordinator host tier; `None` only in unit fixtures.
    pub host: Option<V4Host>,
}

/// Native C4 context kernel scratch, read from the selected AOT manifest.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct V4Context {
    pub selector_tile: Option<cuteafd_core::coordinator_programs::scored_decode::ScoredDecodeTile>,
    pub topk_scratch: u64,
    pub partial_scratch: u64,
}

/// Return no context capability when either head range or any gather/merge primitive is absent.
pub fn manifest_context(manifest: &serde_json::Value, family: &str, heads: usize,
    decode_rows: u64) -> Option<V4Context> {
    let programs = manifest["programs"].as_array()?;
    let lookup = |name: &str| programs.iter().find(|p| p["name"].as_str() == Some(name))
        .map(|p| p["scratch_bytes_at_capacity"]["scratch"].as_u64().unwrap_or(0));
    if heads == 0 || heads % 2 != 0 || decode_rows == 0 { return None; }
    for suffix in ["dsa_candidate_merge", "lse_combine2", "paged_staging_gather_c4", "paged_staging_gather_index"] {
        lookup(&format!("{family}_{suffix}"))?;
    }
    let partial = |begin| programs.iter().filter(|p| p["name"].as_str().is_some_and(|name|
        cuteafd_core::coordinator_programs::is_attention_partial(
            name, family, "sparse_mla", "", begin, decode_rows as usize)))
        .map(|p| p["scratch_bytes_at_capacity"]["scratch"].as_u64().unwrap_or(0)).max();
    Some(V4Context { selector_tile: cuteafd_core::coordinator_programs::scored_decode::ScoredDecodeTile::from_geometry(
        &programs.iter().find(|p| p["name"] == format!("{family}_scored_index_topk_decode_m{decode_rows}"))?["geometry"]).ok()?, topk_scratch: lookup(&format!("{family}_scored_index_topk_decode_m{decode_rows}"))?,
        partial_scratch: partial(0)?.max(partial(heads / 2)?) })
}

/// A prefill lane may finish a group begun in history and span an extra unit.
/// Every second unit is local; four planes cover payload, footer, keys, scales.
pub fn context_commit_units(prefill_rows: u64) -> u64 {
    (prefill_rows.div_ceil(256) + 1).div_ceil(2)
}

/// Non-owner compressor CTAs need distinct output rows, not one aliased slot.
pub fn context_scratch_units(decode_rows: u64) -> u64 {
    decode_rows.div_ceil(64)
}

/// Per-rank buffers beside staging/exchange, with the engine's 256-byte floor.
/// Scratch output pages exist per C4 layer; everything else is shared by layer.
pub fn context_workspace(cfg: &DeepseekV4Config, extent: u64, prefill_rows: u64, decode_rows: u64,
    prefill_lanes: u64, context: V4Context) -> Vec<(&'static str, u64)> {
    let partial = decode_rows * cfg.n_heads as u64 / 2 * (512 * 2 + 4);
    let half = extent.div_ceil(256).div_ceil(2);
    let commit = 4 * 3 * context_commit_units(prefill_rows) * 8;
    let mut out = vec![("candidates", decode_rows * cfg.index_topk as u64 * 8),
        ("own-head partial", partial), ("peer-head partial", partial),
        ("scored top-k scratch", context.selector_tile.map_or(context.topk_scratch, |tile|
            tile.bytes(cuteafd_core::coordinator_programs::scored_decode::admitted_pages(extent, 256))
                .expect("validated deployment selector capacity"))), ("partial scratch", context.partial_scratch),
        ("gather tables", (prefill_lanes + crate::serving_capacity::V4_PACKED_MEMBERS as u64) * 2 * half * 4), ("local selected lengths", decode_rows * 4),
        ("empty window lengths", decode_rows * 4)];
    out.extend((0..prefill_lanes + crate::serving_capacity::V4_PACKED_MEMBERS as u64).map(|_| ("commit blocks", commit)));
    let scratch_units = context_scratch_units(decode_rows);
    for _ in cfg.compress_ratios.iter().filter(|&&ratio| ratio == 4) {
        out.push(("C4 scratch records", scratch_units * 37_440));
        out.push(("C4 scratch index", scratch_units * 8_448));
    }
    out
}

/// One canonical demand for the runtime's context-only memory. Prefill gathers
/// through two staging parities; decode exchanges on a single lane.
pub fn context_buffers(cfg: &DeepseekV4Config, extent: u64, prefill_rows: u64, decode_rows: u64,
    prefill_lanes: u64, context: V4Context) -> ContextBuffers {
    ContextBuffers { staging_unit_bytes: deepseek_v4_layer_unit_bytes(4), staging_unit_rows: 256,
        query_row_bytes: cfg.n_heads as u64 / 2 * 512 * 2,
        partial_row_bytes: cfg.n_heads as u64 / 2 * (512 * 2 + 4),
        candidate_row_bytes: cfg.index_topk as u64 * 8, compiled_extent: extent, decode_rows, lanes: 1,
        workspace_bytes: context_workspace(cfg, extent, prefill_rows, decode_rows, prefill_lanes, context)
            .iter().map(|&(_, bytes)| bytes.max(256)).sum() }
}

/// Replicated TP2 Heads snapshots cannot use the single-owner host copy path.
/// Keep retention on device until host restore can restore both replicas.
pub fn host_marks_enabled(gpus: usize, partitioned: bool, host: bool) -> bool {
    host && (gpus == 1 || partitioned)
}

/// Peak live CUDA streams in one coordinator context at Ready (#1511): the
/// engine's stream and the prefix cache's copy stream on the rank, one intake
/// copy stream per Spark link, and -- when the retained host tier is live --
/// the host copy engine's store/restore pair plus its event probe per device.
/// Load, rotary and push streams retire before Ready. Only the band matters
/// (the driver retains a 2 MiB slab per four live streams): 2 and 4 streams
/// stay in the first band, 6 and 8 in the second.
pub fn startup_peak_live_streams(host_tier: bool, spark_links: bool) -> u64 {
    let serving = 1 + 1 + if spark_links { 2 } else { 0 };
    serving + if host_tier { 4 } else { 0 }
}

/// Prefix mark slots over one complete replica (including the lead's draft
/// stages). The physical arenas are still charged on every rank.
pub fn mark_slots(cfg: &DeepseekV4Config, gpus: usize, prefill_rows: u64, cache_stages: usize, sequences: u64,
    entries: u64, budget_bytes: u64, host: bool) -> Result<u64, PlacementError> {
    let geometry = deepseek_v4_cache_geometry(cfg, gpus, prefill_rows, cache_stages)
        .map_err(|_| PlacementError::Inventory("V4 cache geometry"))?;
    let mark = geometry.ranks.iter().map(|r| r.retained_mark_bytes).max().unwrap_or(0);
    Ok(cuteafd_core::prefix::mark_slots_with_host(sequences, entries, mark, budget_bytes, host))
}

/// Sum one owner's exact device requests.
fn requests_bytes(what: &'static str, requests: &[u64]) -> Result<u64, PlacementError> {
    requests.iter().try_fold(0u64, |sum, &bytes| sum.checked_add(bytes))
        .ok_or(PlacementError::Overflow(what))
}

/// The rank's Spark intake allocations: one combined prefill return plane per
/// rank, then one decode intake plane per rank (`SparkIntake::with_waves`).
fn intake_requests(inputs: &V4Inputs, rank: usize) -> Result<Vec<u64>, PlacementError> {
    if rank != 0 || inputs.spark_ranks == 0 { return Ok(Vec::new()); }
    let (hidden, ranks) = (inputs.cfg.dim as u64, inputs.spark_ranks as u64);
    let mut requests = cuteafd_loader_placement::serving_capacity::prefill_return_requests_with_format(
        inputs.prefill_waves, inputs.prefill_rows, ranks, hidden, inputs.spark_reply_format,
    )
    .map_err(|_| PlacementError::Inventory("V4 Spark reply width or allocation overflow"))?;
    requests.extend(cuteafd_loader_placement::serving_capacity::spark_intake_requests(
        1, ranks, inputs.spark_decode_rows, hidden));
    Ok(requests)
}

/// The "steps" demand's exact device requests: this rank's workspace
/// builders plus its intake planes. `None` when the caller
/// supplied no exact workspace geometry for this rank.
pub fn steps_requests(inputs: &V4Inputs, rank: usize) -> Result<Option<Vec<u64>>, PlacementError> {
    let Some(workspace) = inputs.workspace.as_ref().and_then(|ranks| ranks.get(rank)) else {
        return Ok(None);
    };
    let mut requests = workspace.requests.clone();
    requests.extend(intake_requests(inputs, rank)?);
    Ok(Some(requests))
}

/// Fixed V4 demands plus each GPU's reserve, the ones both sides previously
/// computed apart. Every pool-owned term (window rings, records, carry, RoPE and lane page
/// tables) lives in the single per-device KV owner in `Recipe::prepare`,
/// so nothing here scales with the pool.
pub fn fixed_demands(inputs: &V4Inputs) -> Result<(Vec<Demand>, Vec<u64>), PlacementError> {
    let gpus = inputs.gpus.len();
    let geometry = deepseek_v4_cache_geometry(&inputs.cfg, gpus, inputs.prefill_rows, inputs.cache_stages)
        .map_err(|_| PlacementError::Inventory("V4 cache geometry"))?;
    let mut demands = Vec::new();
    let mut reserves = Vec::new();
    for (rank, cache) in geometry.ranks.iter().enumerate() {
        let gpu = rank as u8;
        let role = if gpus == 1 { 0 } else if rank == 0 { 1 } else { 2 };
        let mul = |a: u64, b: u64, what| a.checked_mul(b).ok_or(PlacementError::Overflow(what));
        let intake = requests_bytes("V4 Spark intake", &intake_requests(inputs, rank)?)?;
        let workspace = inputs.workspace.as_ref().and_then(|w| w.get(rank)).map(|w| w.fixed_device_bytes)
            .unwrap_or(WORKSPACE_BYTES[role] * inputs.prefill_rows / 4096) + intake;
        reserves.push(cuteafd_loader_placement::placement::reserve::gpu("deepseek_v4"));
        // The pre-weight base (the planner's context and module allowance
        // offline, the measured sample's occupancy in serve) and the code
        // still to load are named Runtime owners, so the cap starts whole and
        // every coordinator GPU, peer included, names them (#1614).
        let (runtime_basis, code_basis) = match inputs.gpus[rank].1 {
            Baseline::Planned { .. } => (Basis::Formula, Basis::Estimated),
            Baseline::Measured { .. } => (Basis::Calibrated, Basis::Calibrated),
        };
        let runtime = runtime_occupancy(inputs, rank)?;
        if runtime > 0 {
            demands.push(Demand::new(gpu, Category::Runtime, "context+modules", runtime, runtime_basis));
        }
        if let Some(&code) = inputs.pending_code.get(rank).filter(|&&code| code > 0) {
            demands.push(Demand::new(gpu, Category::Runtime, "loaded code", code, code_basis));
        }
        let basis = if inputs.workspace.is_some() { Basis::Formula } else { Basis::Estimated };
        if inputs.mark_slots > 0 && cache.retained_mark_bytes > 0 {
            let logical = mul(cache.retained_mark_bytes, inputs.mark_slots, "V4 marks")?.max(256);
            let logical_usize = usize::try_from(logical)
                .map_err(|_| PlacementError::Overflow("V4 marks"))?;
            let raw = cuteafd_core::remote_arena::dmabuf_overalloc_bytes(
                logical_usize,
                cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN,
            )
            .map_err(|_| PlacementError::Overflow("V4 marks"))? as u64;
            demands.push(Demand::new(gpu, Category::Prefix, "marks", raw, Basis::Formula));
        }
        demands.push(Demand::new(gpu, Category::Workspace, "steps", workspace, basis));
    }
    Ok((demands, reserves))
}

/// #317 measured MCG K2 experts and BF16 sparse MLA on two 188-SM RTX GPUs.
pub fn bucket_census_programs(catalog: &cuteafd_loader_placement::OfficialV41Catalog, precision: cuteafd_core::attention::AttentionPrecision,
    sms: impl Iterator<Item = u32>) -> bool {
    sms.eq([188, 188]) && precision == cuteafd_core::attention::AttentionPrecision::Bf16
        && catalog.exl3().is_some_and(|manifest| manifest.codebook() == cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mcg
            && !manifest.projections.is_empty() && manifest.projections.values().all(|projection| projection.bits == 2))
}

/// The code-inventory package key of a V4 catalog: EXL3 packages load their own modules (the
/// coordinator holds dSpark and any RTX layers in them), native MXFP4 does not.
pub fn code_experts(catalog: &cuteafd_loader_placement::OfficialV41Catalog) -> &'static str {
    if catalog.exl3().is_some() { "exl3" } else { "*" }
}

/// This rank's pre-weight occupancy: the CUDA context and every module the
/// family loaded before the sample, which the budget's `Measured` baseline
/// already excludes. Charged once as the Runtime `context+modules` owner so
/// the ledger names it on every coordinator GPU instead of hiding it in a
/// free sample (#1614).
fn runtime_occupancy(inputs: &V4Inputs, rank: usize) -> Result<u64, PlacementError> {
    let (logical, baseline) = inputs.gpus[rank];
    let physical = inputs.physical_bytes.get(rank).copied().unwrap_or(logical).max(logical);
    match baseline {
        Baseline::Planned { context_bytes, loaded_bytes } => context_bytes
            .checked_add(loaded_bytes).ok_or(PlacementError::Overflow("V4 planned runtime base")),
        // The sample is effective under the logical ceiling, so the occupancy
        // it implies is measured against that same smaller extent.
        Baseline::Measured { free_bytes } => Ok(physical.min(logical).saturating_sub(free_bytes.min(logical))),
    }
}

/// V4 defaults uniformly to pool-first placement. Explicit `max` remains
/// supported; on two RTX every resident backbone expert is a TP2 half.
pub fn default_onboard() -> Onboard {
    Onboard::Auto
}

#[cfg(test)]
mod bucket_tests;

#[cfg(test)]
mod default_tests {
    use super::*;
    use cuteafd_loader_placement::placement::planner::Refusal;

    #[test]
    fn default_onboard_is_pool_first_for_every_v4_layout() {
        assert_eq!(default_onboard(), Onboard::Auto);
    }

    fn context_cfg() -> DeepseekV4Config {
        DeepseekV4Config::from_model_args(&serde_json::json!({
            "vocab_size":129280,"dim":4096,"moe_inter_dim":2048,"n_layers":43,"n_hash_layers":3,
            "n_heads":64,"n_routed_experts":256,"n_shared_experts":1,"n_activated_experts":6,
            "score_func":"sqrtsoftplus","route_scale":1.5,"swiglu_limit":10.0,"q_lora_rank":1024,
            "head_dim":512,"rope_head_dim":64,"o_groups":8,"o_lora_rank":1024,"window_size":128,
            "original_seq_len":65536,"rope_theta":10000,"rope_factor":16,"beta_fast":32,"beta_slow":1,
            "index_n_heads":64,"index_head_dim":128,"index_topk":512,"hc_mult":4,"hc_sinkhorn_iters":20,
            "compress_rope_theta":160000,"compress_ratios":(0..43).map(|i|
                if i < 2 { 0 } else if i % 2 == 0 { 4 } else { 128 }).collect::<Vec<_>>()
        }), 0).unwrap()
    }

    #[test]
    fn combined_reply_formats_reuse_bf16_capacity_for_flash_and_pro() {
        for (hidden, heads, topk) in [(4096, 64, 512), (7168, 128, 1024)] {
            let mut cfg = context_cfg();
            cfg.dim = hidden;
            cfg.n_heads = heads;
            cfg.index_topk = topk;
            for gpus in [1, 2] {
                let mut input = V4Inputs { target_pool: None, decode_graphs: true, decode_graph_buckets: Default::default(), bucket_census_programs: false,
                    expert_usage: false, resident_weight_limit: None,
                    spark_reply_format: cuteafd_core::SparkReplyFormat::Bf16, serving_context: cuteafd_loader_placement::placement::planner::Context::pinned(262_144),
                    cfg: cfg.clone(), weights: test_weights(gpus),
                    cache_stages: 0, gpus: vec![(96 << 30, Baseline::Planned {
                        context_bytes: 0, loaded_bytes: 0 }); gpus],
                    spark_ranks: 6, sequences: 16, prefill_rows: 2752, prefill_waves: 3,
                    decode_rows: 64, spark_decode_rows: 64, max_context: 262144, mark_slots: 0,
                    workspace: None, experts: Vec::new(), draft: Vec::new(), draft_half: Vec::new(), experts_half: Vec::new(),
                    tp2_workspace: [0; 2], exchange_f32: false, expert_workspace: 0,
                    first_routed: 0, requested_pool: Some(262144), onboard: Onboard::Layers(0),
                    pending_code: Vec::new(), context: None, attention: None,
                    extra: Vec::new(), physical_bytes: Vec::new(), host: None,
                };
                let baseline = fixed_demands(&input).unwrap().0;
                for format in [cuteafd_core::SparkReplyFormat::Bf16, cuteafd_core::SparkReplyFormat::Fp8,
                    cuteafd_core::SparkReplyFormat::Nvfp4] {
                    input.spark_reply_format = format;
                    let fixed = fixed_demands(&input).unwrap().0;
                    for rank in 0..gpus {
                        let steps = |items: &[Demand]| items.iter().find(|d|
                            d.gpu == rank as u8 && d.group == "steps").unwrap().bytes;
                        assert_eq!(steps(&fixed) - steps(&baseline),
                            0);
                    }
                }
            }
        }
    }

    #[test]
    fn context_workspace_charges_distinct_scratch_pages_and_four_commit_planes() {
        let mut cfg = context_cfg();
        for (heads, topk, c4_layers) in [(64, 512, 21), (128, 1024, 30)] {
            cfg.n_heads = heads;
            cfg.index_topk = topk;
            cfg.compress_ratios = vec![4; c4_layers];
            for rows in [1, 64, 65, 128] {
                let scratch = V4Context { selector_tile: None, topk_scratch: 12345, partial_scratch: 56789 };
                let buffers = context_buffers(&cfg, 1 << 20, 4096, rows, 2, scratch);
                let workspace = context_workspace(&cfg, 1 << 20, 4096, rows, 2, scratch);
                assert_eq!(buffers.lanes, 1);
                assert_eq!(buffers.staging_unit_bytes, 45_888);
                assert_eq!(buffers.query_row_bytes, heads as u64 / 2 * 1024);
                assert_eq!(buffers.partial_row_bytes, heads as u64 / 2 * 1028);
                assert_eq!(buffers.candidate_row_bytes, topk as u64 * 8);
                assert_eq!(buffers.workspace_bytes, workspace.iter().map(|&(_, n)| n.max(256)).sum::<u64>());
                assert_eq!(workspace.iter().filter(|&&(name, _)| name == "commit blocks").count(), 2 + crate::serving_capacity::V4_PACKED_MEMBERS);
                assert!(workspace.iter().filter(|&&(name, _)| name == "commit blocks")
                    .all(|&(_, n)| n == 4 * 3 * 9 * 8));
                let scratch_bytes: u64 = workspace.iter().filter(|&&(name, _)| name.starts_with("C4 scratch"))
                    .map(|&(_, n)| n).sum();
                assert_eq!(scratch_bytes, c4_layers as u64 * rows.div_ceil(64) * 45_888);
                let demands = buffers.demands().unwrap();
                assert_eq!(demands.iter().find(|d| d.group == "context staging").unwrap().bytes,
                    2 * 4096 * 45_888);
            }
        }
        assert_eq!(context_commit_units(1), 1);
        assert_eq!(context_commit_units(257), 2);
    }

    /// One minimal admitted target arena per GPU, no drafter.
    fn test_weights(gpus: usize) -> crate::families::deepseek_v4::resident::WeightInventory {
        crate::families::deepseek_v4::resident::WeightInventory {
            target: (0..gpus).map(|rank| cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(
                format!("v4/target/{rank}"), [("norm.weight".to_string(), 1 << 20)]).unwrap()).collect(),
            draft: None, startup: Default::default() }
    }

    pub(super) fn plan_inputs(cfg: &DeepseekV4Config) -> V4Inputs {
        V4Inputs { target_pool: None, decode_graphs: true, decode_graph_buckets: Default::default(), bucket_census_programs: false,
            expert_usage: false, resident_weight_limit: None, spark_reply_format: cuteafd_core::SparkReplyFormat::Bf16,
            serving_context: cuteafd_loader_placement::placement::planner::Context::pinned(262_144), cfg: cfg.clone(),
            weights: test_weights(2),
            cache_stages: 0, gpus: vec![(96 << 30, Baseline::Planned { context_bytes: 0, loaded_bytes: 0 }); 2],
            spark_ranks: 6, sequences: 1, prefill_rows: 4096, prefill_waves: 3,
            decode_rows: 64, spark_decode_rows: 64, max_context: 262144, mark_slots: 0,
            workspace: None, experts: Vec::new(), draft: Vec::new(), draft_half: Vec::new(), experts_half: Vec::new(),
            tp2_workspace: [0; 2], exchange_f32: false, expert_workspace: 0, first_routed: 0,
            requested_pool: Some(262144), onboard: Onboard::Layers(0),
            pending_code: Vec::new(), context: None, attention: None, extra: Vec::new(),
            physical_bytes: Vec::new(), host: None,
        }
    }

    #[test]
    fn v4_host_links_use_configured_rings() {
        use cuteafd_loader_placement::serving_capacity::DEFAULT_SPARK_RINGS;
        const CHILD: &str = "CUTEAFD_V4_RING_TEST_CASE";
        const DEPTH: &str = "CUTEAFD_VERBS_HOST_RING_DEPTH";
        const SLOT: &str = "CUTEAFD_VERBS_HOST_RING_SLOT_BYTES";
        // Isolate direct-launch overrides from concurrent placement tests.
        let Ok(case) = std::env::var(CHILD) else {
            for (case, depth, slot) in [("default", "", ""), ("custom", "3", "12582913"),
                ("invalid", "9", "12582913")] {
                let status = std::process::Command::new(std::env::current_exe().unwrap())
                    .arg("v4_host_links_use_configured_rings").env(CHILD, case)
                    .env(DEPTH, depth).env(SLOT, slot).status().unwrap();
                assert!(status.success(), "{case}");
            }
            return;
        };
        let input = plan_inputs(&context_cfg());
        if case == "invalid" {
            assert!(matches!(host::links(&input), Err(Refusal::InvalidFact(reason)) if reason.contains(DEPTH)));
            return;
        }
        let expected = if case == "custom" {
            cuteafd_core::SparkRings { depth: 3, slot_bytes: 12_582_913, ..DEFAULT_SPARK_RINGS }
        } else { DEFAULT_SPARK_RINGS };
        let links = host::links(&input).unwrap();
        assert_eq!(links.len(), 2);
        for (link, rows) in links.iter().zip([input.spark_decode_rows, input.prefill_rows]) {
            let owners = link.geometry().endpoints;
            assert_eq!(owners.rings, expected);
            assert_eq!(u64::from(owners.endpoint.capacity), rows);
            let bytes = owners.allocations("v4", cuteafd_loader_placement::placement::planner::Lifetime::TARGET)
                .unwrap().iter().map(|owner| owner.bytes).sum::<u64>();
            let per_rank = owners.endpoint.ring_bytes(owners.geometry, expected).unwrap();
            assert_eq!(bytes, (per_rank * input.spark_ranks) as u64);
        }
    }

    fn admitted(input: &V4Inputs) -> Result<Placement, Refusal> {
        let prepared = prepare(input)?;
        let request = production_request(input);
        prepared.admit(request).map(|admitted| admitted.placement)
    }

    #[test]
    fn replicated_v4_marks_keep_single_rank_slots_and_charge_every_arena() {
        let mut cfg = context_cfg();
        cfg.n_mtp_layers = 3;
        for stages in [0, 3] {
            let one = deepseek_v4_cache_geometry(&cfg, 1, 4096, stages).unwrap().ranks[0].retained_mark_bytes;
            let mut input = plan_inputs(&cfg);
            input.cache_stages = stages;
            let two = deepseek_v4_cache_geometry(&cfg, 2, 4096, stages).unwrap();
            assert_eq!(two.ranks[0].retained_mark_bytes, one);
            assert_eq!(two.ranks[1].retained_mark_bytes, one - stages as u64 * 128 * 584);
            // Binding budget below the requested 42 slots; summing replicas
            // previously afforded only ~17 of these 34 complete frontiers.
            let budget = 34 * one;
            for (entries, host, expected) in [(20, false, 34), (20, true, 2), (0, false, 0)] {
                for gpus in [1, 2] {
                    assert_eq!(mark_slots(&cfg, gpus, 4096, stages, 16, entries, budget, host).unwrap(), expected);
                }
                input.mark_slots = expected;
                let (demands, _) = fixed_demands(&input).unwrap();
                for (rank, cache) in two.ranks.iter().enumerate() {
                    let charged = demands.iter().filter(|d| d.gpu == rank as u8 && d.category == Category::Prefix)
                        .map(|d| d.bytes).sum::<u64>();
                    let expected_bytes = if expected == 0 {
                        0
                    } else {
                        cuteafd_core::remote_arena::dmabuf_overalloc_bytes(
                            (expected * cache.retained_mark_bytes).max(256) as usize,
                            cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN,
                        )
                        .unwrap() as u64
                    };
                    assert_eq!(charged, expected_bytes);
                }
            }
        }
    }

    #[test]
    fn speculating_v4_fixed_steps_do_not_charge_removed_route_probe_storage() {
        let mut input = plan_inputs(&context_cfg());
        let before = fixed_demands(&input).unwrap().0;
        input.draft = vec![V4ExpertCost { resident_bytes: 1024, staging_bytes: 0 }];
        let after = fixed_demands(&input).unwrap().0;
        for gpu in 0..2 {
            let steps = |items: &[Demand]| items.iter().find(|owner|
                owner.gpu == gpu && owner.group == "steps").unwrap().bytes;
            assert_eq!(steps(&before), steps(&after), "a drafter adds no route-probe workspace");
        }
        assert!(after.iter().all(|owner| !owner.group.contains("probe")));
    }

    #[test]
    fn prepared_pool_matches_plan_and_runtime_and_preserves_strict_requests() {
        use cuteafd_core::memory_policy::MemoryPolicy;
        let cfg = context_cfg();
        let mut input = plan_inputs(&cfg);
        input.requested_pool = None;
        input.attention = Some(AttentionPlacement::Heads);
        let default = prepare(&input).unwrap().admit(production_request(&input)).unwrap();
        assert!(default.solved.pool_tokens > 2 << 20, "an unbounded max grows into the admitted memory");
        MemoryPolicy { kv_max: Some(2 << 20), ..Default::default() }.scoped(|| {
            let prepared = prepare(&input).unwrap();
            let grown = MemoryPolicy::default().scoped(|| prepared.admit(production_request(&input))).unwrap();
            let mut live = input.clone();
            for (_, baseline) in &mut live.gpus {
                *baseline = Baseline::Measured { free_bytes: 96 << 30 };
            }
            let served = prepare(&live).unwrap().admit(production_request(&live)).unwrap();
            assert_eq!(grown.solved.pool_policy, served.solved.pool_policy);
            assert_eq!(grown.solved.pool_policy.unwrap().ceiling(), 2 << 20);
            assert_eq!(grown.solved.pool_tokens, served.solved.pool_tokens);
            assert_eq!(grown.solved.decisions, served.solved.decisions);
            assert_eq!(grown.solved.pool_tokens, 2 << 20);
            assert_eq!(grown.solved.decisions.onboard_layers, default.solved.decisions.onboard_layers);
            input.requested_pool = Some(262_144);
            let strict = prepare(&input).unwrap().admit(production_request(&input)).unwrap();
            assert_eq!(strict.solved.pool_tokens, 262_144);
        });
    }

    #[test]
    fn small_card_pool_defaults_and_supplied_target_are_shared_facts() {
        let mut input = plan_inputs(&context_cfg());
        input.requested_pool = None;
        input.gpus = vec![(32 << 30, Baseline::Planned { context_bytes: 0, loaded_bytes: 0 }); 2];
        input.attention = Some(AttentionPlacement::Heads);
        let default = prepare(&input).unwrap().admit(production_request(&input)).unwrap();
        assert_eq!(default.solved.pool_policy.unwrap().target(), 2 << 20);
        input.target_pool = Some(524_288);
        let selected = prepare(&input).unwrap().admit(production_request(&input)).unwrap();
        assert_eq!(selected.solved.pool_policy.unwrap().target(), 524_288);
        assert!(selected.solved.pool_tokens >= 524_288, "the target sizes the layout; the pool still grows");
    }

    /// The graph arena is exactly one canonical `graph reserve` owner per
    /// coordinator GPU. `/v1/stats` reconciliation sums only owners named
    /// exactly that (shared/memory_report/reconcile.rs), so a family-named row
    /// would report a zero reserve and no measured-arena slack.
    #[test]
    fn graph_reserve_is_one_canonical_owner_per_coordinator_gpu() {
        use cuteafd_loader_placement::{placement::planner::Location, placement::planner::Phase};
        let mut input = plan_inputs(&context_cfg());
        input.attention = Some(AttentionPlacement::Heads);
        let admitted = prepare(&input).unwrap().admit(production_request(&input)).unwrap();
        assert_eq!(admitted.graph_policies.len(), 2);
        for (rank, policy) in admitted.graph_policies.iter().enumerate() {
            let reserve = policy.bytes;
            assert!(reserve > 0, "rtx{rank} admits a graph arena");
            let items = admitted.solved.items_at(Location::coordinator(rank as u8), Phase::Growth).unwrap();
            let owners = cuteafd_core::memory_policy::MemoryPolicy::default().scoped(||
                cuteafd_loader_placement::placement::reserve::breakdown(format!("rtx{rank}"),
                    cuteafd_core::memory_policy::DeviceKind::Gpu, 96 << 30, 0, &items));
            let graph: Vec<_> = owners.reserve.iter().filter(|owner| owner.name == "graph reserve").collect();
            assert_eq!(graph.len(), 1, "one graph reserve owner on rtx{rank}: {:?}",
                owners.reserve.iter().map(|owner| owner.name.as_str()).collect::<Vec<_>>());
            assert_eq!(graph[0].bytes, reserve, "the owner charges the admitted arena once");
            assert!(owners.reserve.iter().all(|owner|
                    owner.name == "graph reserve" || !owner.name.contains("graph")),
                "no other graph owner row: {:?}",
                owners.reserve.iter().map(|owner| owner.name.as_str()).collect::<Vec<_>>());
        }
    }

    #[test]
    fn cache_stages_and_tables_share_one_physical_kv_owner_per_gpu() {
        use cuteafd_loader_placement::{placement::planner::Location, placement::planner::sm120_request_backing};
        for attention in [AttentionPlacement::Heads, AttentionPlacement::Context] {
            let mut cfg = context_cfg();
            cfg.n_mtp_layers = 3;
            let mut input = plan_inputs(&cfg);
            input.cache_stages = 3;
            input.attention = Some(attention);
            input.context = (attention == AttentionPlacement::Context)
                .then_some(V4Context { selector_tile: None, topk_scratch: 12345, partial_scratch: 56789 });
            let prepared = prepare(&input).unwrap();
            let solved = prepared.admit(production_request(&input)).unwrap().solved;
            for gpu in 0..2u8 {
                let owners = solved.facts.allocations.iter().filter(|a|
                    a.category == Category::Kv && a.location == Location::coordinator(gpu)).collect::<Vec<_>>();
                assert_eq!(owners.len(), 1);
                assert_eq!(owners[0].id, format!("v4.kv.arena.{gpu}"));
                let units = host::pool_units(solved.pool_tokens / solved.pool_page_rows, if attention == AttentionPlacement::Context { 512 } else { 256 },
                    input.sequences, attention == AttentionPlacement::Context).unwrap();
                let ring = cuteafd_core::prefix::swa_ring(128, input.prefill_rows, 256).unwrap().rows / 256;
                let layout = crate::serving_capacity::V4KvLayout::new(&cfg, input.sequences as usize,
                    ring as usize, units as usize, attention == AttentionPlacement::Context,
                    if gpu == 0 { 3 } else { 0 }, input.max_context as usize,
                    input.prefill_waves as usize, input.decode_rows as usize).unwrap();
                assert_eq!(owners[0].bytes, sm120_request_backing(layout.bytes() as u64).unwrap());
                assert_eq!(layout.views().keys().filter(|n| n.ends_with(".main")).count(), if gpu == 0 { 46 } else { 43 });
                assert_eq!(layout.views().keys().filter(|n| n.starts_with("layer") && n.ends_with(".compressed")).count(), 41);
                assert_eq!(layout.views().keys().filter(|n| n.ends_with(".index")).count(), 21);
            }
        }
    }

    #[test]
    fn planned_context_and_pending_code_survive_gpu_reserve() {
        use cuteafd_loader_placement::placement::planner::Location;
        cuteafd_core::memory_policy::MemoryPolicy { gpu_reserve: Some(200 << 20), unsampled_cards: true,
            ..Default::default() }.scoped(|| {
            let mut input = plan_inputs(&context_cfg());
            input.attention = Some(AttentionPlacement::Heads);
            let context_bytes = cuteafd_core::serving_capacity::SM120_CUDA_CONTEXT_BYTES;
            for (_, baseline) in &mut input.gpus {
                *baseline = Baseline::Planned { context_bytes, loaded_bytes: 0 };
            }
            input.pending_code = vec![32 << 20; input.gpus.len()];
            let admitted = prepare(&input).unwrap().admit(production_request(&input)).unwrap();
            for (rank, code) in input.pending_code.iter().enumerate() {
                let items = admitted.solved.items(Location::coordinator(rank as u8)).unwrap();
                let bytes = |group| items.iter().filter(|item| item.group == group).map(|item| item.bytes).sum::<u64>();
                assert_eq!(bytes("context+modules"), context_bytes);
                assert_eq!(bytes("loaded code"), *code);
            }
        });
    }

    /// The pre-weight base and the code still to load are named Runtime owners
    /// on every coordinator GPU, lead and peer alike: the planned allowance
    /// offline, the measured sample's occupancy in serve (#1614).
    #[test]
    fn sampled_context_survives_zero_gpu_reserve() {
        cuteafd_core::memory_policy::MemoryPolicy { gpu_reserve: Some(0), ..Default::default() }.scoped(|| {
            let mut input = plan_inputs(&context_cfg());
            input.attention = Some(AttentionPlacement::Heads);
            for (capacity, baseline) in &mut input.gpus {
                *baseline = Baseline::Measured { free_bytes: *capacity - 686_424_064 };
            }
            let admitted = prepare(&input).unwrap().admit(production_request(&input)).unwrap();
            let owners: Vec<_> = admitted.solved.facts.allowances.iter().filter(|owner|
                cuteafd_loader_placement::placement::sampled_baseline::is_source(&owner.source)).collect();
            assert_eq!(owners.len(), input.gpus.len());
            assert!(owners.iter().all(|owner| owner.bytes == 686_424_064));
        });
    }

    #[test]
    fn runtime_base_is_a_named_owner_on_every_coordinator_gpu() {
        use cuteafd_core::memory_layout::ItemLifetime;
        let group = |items: &[Demand], rank: u8, name: &str| -> u64 {
            items.iter().filter(|d| d.gpu == rank && d.group == name).map(|d| d.bytes).sum()
        };
        let mut input = plan_inputs(&context_cfg());
        for (total, baseline) in input.gpus.iter_mut() {
            *baseline = Baseline::Planned { context_bytes: 1_170_800_640, loaded_bytes: 42 << 20 };
            *total = 96 << 30;
        }
        let planned = fixed_demands(&input).unwrap().0;
        for rank in 0..2 {
            // The planned allowance carries the context and the preloaded owners.
            assert_eq!(group(&planned, rank, "context+modules"), 1_170_800_640 + (42 << 20));
            // No measured remainder offline, and both names are ready-resident.
            assert_eq!(group(&planned, rank, "loaded code"), 0);
            assert!(planned.iter().filter(|d| d.gpu == rank && d.group == "context+modules")
                .all(|d| d.category == Category::Runtime && d.lifetime == ItemLifetime::ReadyResident));
        }
        // Serve: the sample is effective under the logical ceiling, so the
        // occupancy it implies is measured against that same extent, and pending
        // code is charged beside it instead of being netted out of the sample.
        let cap = 96u64 << 30;
        input.physical_bytes = vec![100 << 30; 2];
        input.pending_code = vec![967_770_976, 0];
        for (total, baseline) in input.gpus.iter_mut() {
            *total = cap;
            *baseline = Baseline::Measured { free_bytes: cap - 854_189_872 };
        }
        let measured = fixed_demands(&input).unwrap().0;
        for rank in 0..2 {
            assert_eq!(group(&measured, rank, "context+modules"), 854_189_872);
        }
        assert_eq!(group(&measured, 0, "loaded code"), 967_770_976);
        assert_eq!(group(&measured, 1, "loaded code"), 0);
    }

    #[test]
    fn peer_exchange_requests_follow_the_installed_tp2_arena() {
        use cuteafd_loader_placement::placement::planner::{assert_pooled_small_rounding, assert_tails_bind, Location};
        use cuteafd_loader_placement::serving_capacity::{peer_wait_diagnostics, PeerStorageLayout};
        let mut input = plan_inputs(&context_cfg());
        input.attention = Some(AttentionPlacement::Heads);
        let expert = V4ExpertCost { resident_bytes: 4 << 20, staging_bytes: 2048 };
        input.experts = vec![expert];
        // Explicit off can omit TP2 kernels entirely. Auto may still pick
        // zero resident layers when their half inventory is available.
        for (halves, count, split_draft) in [(0, 0, false), (1, 0, false), (1, 1, false), (1, 0, true)] {
            input.experts_half = vec![[expert; 2]; halves];
            input.onboard = Onboard::Layers(count);
            input.draft = vec![expert; usize::from(split_draft)];
            input.draft_half = vec![[expert; 2]; input.draft.len()];
            let tp2 = count > 0 || split_draft;
            for (rows, f32) in [(2752, true), (16, false)] {
                input.prefill_rows = rows;
                input.exchange_f32 = f32;
                let admitted = prepare(&input).unwrap().admit(production_request(&input)).unwrap();
                assert_eq!(admitted.placement.tp2.is_some(), tp2);
                let head = if f32 { 43 << 20 } else if tp2 { 1 << 20 } else { 1 << 19 };
                for gpu in 0..2 {
                    let location = Location::coordinator(gpu);
                    let facts = &admitted.solved.facts;
                    let check = |group: &str, slots: usize, size: u64, slack: u64| {
                        let mut expected = vec![size; slots];
                        let storage = PeerStorageLayout::new(slots, size as usize, peer_wait_diagnostics()).unwrap();
                        expected.push(storage.control_bytes as u64);
                        if storage.progress_bytes > 0 { expected.push(storage.progress_bytes as u64); }
                        expected.push(256);
                        let owners = facts.allocations.iter().filter(|a| a.location == location && a.group == group)
                            .collect::<Vec<_>>();
                        assert_eq!(owners.len(), 1);
                        assert_eq!(owners[0].bytes, expected.iter().sum::<u64>());
                        let tail = facts.allocation_granularity.iter()
                            .find(|t| t.backings.iter().any(|b| b.backing == owners[0].id)).unwrap();
                        assert_eq!(tail.requests(), expected);
                        assert_eq!(tail.bytes().unwrap(), slack);
                    };
                    check("peer exchange", 12, head, if f32 { 12 << 20 } else { 0 });
                    if tp2 {
                        check("expert peer exchange", 6, rows.max(64) * 6 * 8 + 16, 0);
                    } else {
                        assert!(!facts.allocations.iter().any(|a| a.group == "expert peer exchange"));
                    }
                    assert_pooled_small_rounding(&admitted.solved, location);
                    if f32 {
                        let tail = format!("v4.peer.{gpu}.tail");
                        assert_eq!(assert_tails_bind(&admitted.solved, &[&tail], location), 12 << 20);
                    }
                }
            }
        }
    }

    #[test]
    fn tp2_draft_is_mandatory_at_zero_onboarding_and_shares_one_workspace() {
        let mut input = plan_inputs(&context_cfg());
        input.attention = Some(AttentionPlacement::Heads);
        input.expert_workspace = 1024;
        input.tp2_workspace = [2048; 2];
        let full = V4ExpertCost { resident_bytes: 8 << 20, staging_bytes: 4096 };
        let half = V4ExpertCost { resident_bytes: 4 << 20, staging_bytes: 2048 };
        input.draft = vec![full; 3];
        input.experts = vec![full; 2];
        input.experts_half = vec![[half; 2]; 2];
        let off = admitted(&input).unwrap();
        assert!(off.tp2.is_none());
        assert!(off.expert_ranges[0].peak_bytes > 0);
        input.draft_half = vec![[half; 2]; 3];
        let payload = crate::serving_capacity::deepseek_v4_tp2_payload_bytes(
            input.cfg.dim as u64, input.prefill_rows, input.decode_rows, input.prefill_waves).unwrap();
        for count in 0..=2 {
            input.onboard = Onboard::Layers(count);
            let prepared = prepare(&input).unwrap();
            let result = prepared.admit(production_request(&input)).unwrap();
            assert!(result.solve_us > 0, "prepare and admission work must be timed");
            let tp2 = result.placement.tp2.unwrap();
            let expected = 2048 + payload + (3 + count as u64) * half.resident_bytes + half.staging_bytes;
            assert_eq!(tp2.peak_bytes, [expected; 2]);
            assert_eq!(tp2.layers, count);
            assert!(result.placement.expert_ranges.iter().all(|r| r.peak_bytes == 0));
            for gpu in 0..2 {
                let actual: u64 = result.placement.items[gpu].iter().filter(|i| i.group == "tp2").map(|i| i.bytes).sum();
                assert_eq!(actual, expected);
            }
            let ids = result.solved.facts.allocations.iter().map(|a| &a.id).collect::<std::collections::BTreeSet<_>>();
            assert_eq!(ids.len(), result.solved.facts.allocations.len());
        }
        input.draft_half.pop();
        assert!(prepare(&input).is_err());
        input.draft_half.push([half; 2]);
        input.gpus.truncate(1);
        assert!(prepare(&input).is_err());
    }

    #[test]
    fn telemetry_geometry_is_shared_with_recipe_and_excludes_dense_prefix() {
        let cfg = context_cfg();
        let mut input = plan_inputs(&cfg);
        input.attention = Some(AttentionPlacement::Heads);
        input.expert_usage = true;
        input.first_routed = 1;
        let prepared = prepare(&input).unwrap();
        let geometry = prepared.expert_usage().unwrap();
        assert_eq!(geometry.routed_layers, (1..cfg.n_layers).collect::<Vec<_>>());
        let contract = planner::Recipe::prepare(&prepared, &production_request(&input)).unwrap();
        let expected = cuteafd_loader_placement::placement::expert_usage::components(geometry, &[0], contract.maximum_pages).unwrap();
        for component in expected {
            let planner::ComponentKind::Allocation { template: expected, .. } = component.kind else { panic!("allocation"); };
            assert!(contract.components.iter().any(|component| matches!(&component.kind,
                planner::ComponentKind::Allocation { template, .. } if template == &expected)));
        }
        input.expert_usage = false;
        assert!(prepare(&input).unwrap().expert_usage().is_none());
    }

    #[test]
    fn auto_requires_matching_context_programs_but_explicit_heads_always_plans() {
        for (family, hidden, heads) in [("dsv4f", 4096, 64), ("dsv4p", 7168, 128)] {
            let mut cfg = context_cfg();
            cfg.dim = hidden;
            cfg.n_heads = heads;
            let names = ["dsa_candidate_merge", "lse_combine2", "paged_staging_gather_c4",
                "paged_staging_gather_index"].map(|suffix| format!("{family}_{suffix}"))
                .into_iter().chain([format!("{family}_scored_index_topk_decode_m64"),
                    format!("{family}_sparse_mla_partial_h0_s4_m64"),
                    format!("{family}_sparse_mla_partial_h{}_s4_m64", heads / 2)]).collect::<Vec<_>>();
            let complete = serde_json::json!({"programs": names.iter().map(|name|
                serde_json::json!({"name": name})).collect::<Vec<_>>()});
            let mut manifests = vec![serde_json::json!({}),
                serde_json::json!({"programs": []}),
                serde_json::from_str(&complete.to_string().replace(family,
                    if family == "dsv4f" { "dsv4p" } else { "dsv4f" })).unwrap(),
                serde_json::from_str(&complete.to_string().replace("_m64", "_m128")).unwrap()];
            for missing in 0..names.len() {
                let mut manifest = complete.clone();
                manifest["programs"].as_array_mut().unwrap().remove(missing);
                manifests.push(manifest);
            }
            for manifest in manifests {
                let mut input = plan_inputs(&cfg);
                input.context = manifest_context(&manifest, family, heads, 64);
                assert!(input.context.is_none());
                for attention in [None, Some(AttentionPlacement::Context)] {
                    input.attention = attention;
                    let Refusal::InvalidFact(message) = admitted(&input).unwrap_err() else {
                        panic!("expected the missing context programs, got {:?}", admitted(&input))
                    };
                    assert!(message.contains(&format!(
                        "{family}_sparse_mla_partial_h{}_s*_m64", heads / 2)), "{message}");
                }
                input.attention = Some(AttentionPlacement::Heads);
                let heads_plan = admitted(&input).unwrap();
                input.context = manifest_context(&complete, family, heads, 64);
                assert_eq!(heads_plan, admitted(&input).unwrap(),
                    "explicit heads replicates and charges the same KV regardless of context programs");
                assert!(heads_plan.layers.iter().all(|layer| layer.mode == LayerMode::HeadSplit));
                input.attention = None;
                let auto = admitted(&input).unwrap();
                assert_eq!(auto.attention_placement, AttentionPlacement::Context);
                for gpu in 0..2 {
                    let kv = |plan: &Placement| plan.items[gpu].iter().filter(|item| item.group == "KV arena")
                        .map(|item| item.bytes).sum::<u64>();
                    assert!(kv(&heads_plan) > kv(&auto));
                }
            }
            let mut one = plan_inputs(&cfg);
            one.gpus.truncate(1);
            one.weights = test_weights(1);
            assert_eq!(admitted(&one).unwrap().attention_placement, AttentionPlacement::Heads);
            assert!(cuteafd_loader_placement::placement::executor_modes::DEEPSEEK_V4.check_attention(Some(AttentionPlacement::Layers), 2, true).is_err());
        }
    }

    #[test]
    fn context_manifest_needs_both_head_ranges_and_every_primitive() {
        let names = ["dsv4f_scored_index_topk_decode_m64", "dsv4f_dsa_candidate_merge", "dsv4f_lse_combine2",
            "dsv4f_paged_staging_gather_c4", "dsv4f_paged_staging_gather_index",
            "dsv4f_sparse_mla_partial_h0_s4_m64", "dsv4f_sparse_mla_partial_h32_s8_m64"];
        let manifest = serde_json::json!({"programs":names.iter().enumerate().map(|(i, name)|
            serde_json::json!({"name":name,"scratch_bytes_at_capacity":{"scratch":i as u64 * 1024}}))
            .collect::<Vec<_>>()});
        assert_eq!(manifest_context(&manifest, "dsv4f", 64, 64),
            Some(V4Context { selector_tile: None, topk_scratch: 0, partial_scratch: 6144 }));
        // Only exact untagged names count, for capability and for scratch.
        let mut tagged = manifest.clone();
        for begin in [0, 32] {
            for suffix in ["s4_kvi8_m64", "s4x_m64", "s_m64", "s4_m64_bf16", "s4_m128_m64"] {
                tagged["programs"].as_array_mut().unwrap().push(serde_json::json!({
                    "name": format!("dsv4f_sparse_mla_partial_h{begin}_{suffix}"),
                    "scratch_bytes_at_capacity": {"scratch": 1 << 20}}));
            }
        }
        assert_eq!(manifest_context(&tagged, "dsv4f", 64, 64), manifest_context(&manifest, "dsv4f", 64, 64));
        tagged["programs"].as_array_mut().unwrap().retain(|p| p["name"] != names[5]);
        assert_eq!(manifest_context(&tagged, "dsv4f", 64, 64), None);
        for missing in 0..names.len() {
            let mut incomplete = manifest.clone();
            incomplete["programs"].as_array_mut().unwrap().remove(missing);
            assert!(manifest_context(&incomplete, "dsv4f", 64, 64).is_none());
        }
        assert!(manifest_context(&manifest, "dsv4p", 128, 64).is_none());
        assert!(manifest_context(&manifest, "dsv4f", 64, 128).is_none());
        assert!(manifest_context(&manifest, "dsv4f", 0, 64).is_none());
    }
}

/// Exact TP2 halves in backbone order, CPU only.
pub fn expert_half_costs(catalog: &cuteafd_loader_placement::OfficialV41Catalog) -> anyhow::Result<Vec<[V4ExpertCost; 2]>> {
    let routed = catalog.routed_experts();
    (routed.first_layer..routed.layers).map(|layer| Ok([
        crate::serving_capacity::deepseek_v4_tp2_expert_cost(catalog, layer, 0)?,
        crate::serving_capacity::deepseek_v4_tp2_expert_cost(catalog, layer, 1)?,
    ])).collect()
}

/// Stage halves use V4's backbone TP2 package and exact same-geometry residency.
pub fn draft_half_costs(catalog: &cuteafd_loader_placement::OfficialV41Catalog, stages: usize) -> anyhow::Result<Vec<[V4ExpertCost; 2]>> {
    (0..stages).map(|stage| {
        let layer = catalog.routed_experts().layers + stage;
        Ok([crate::serving_capacity::deepseek_v4_tp2_expert_cost(catalog, layer, 0)?,
            crate::serving_capacity::deepseek_v4_tp2_expert_cost(catalog, layer, 1)?])
    }).collect()
}

/// Whole-layer residency of every routed backbone layer and `stages` dSpark
/// stages, from the catalog (no CUDA).
pub fn expert_costs(catalog: &cuteafd_loader_placement::OfficialV41Catalog, stages: usize)
    -> anyhow::Result<(Vec<V4ExpertCost>, Vec<V4ExpertCost>)> {
    let routed = catalog.routed_experts();
    let layers = (routed.first_layer..routed.layers).map(|layer| deepseek_v4_expert_cost(catalog, layer, false))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let draft = (0..stages).map(|stage| deepseek_v4_expert_cost(catalog, stage, true))
        .collect::<anyhow::Result<Vec<_>>>()?;
    Ok((layers, draft))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startup_streams_price_each_ready_band() {
        let slab = cuteafd_loader_placement::placement::planner::cuda_stream_slab_bytes;
        // Engine and prefix-copy streams, plus one pair when Sparks carry experts.
        assert_eq!(startup_peak_live_streams(false, false), 2);
        assert_eq!(startup_peak_live_streams(false, true), 4);
        assert_eq!(slab(2).unwrap(), 2 << 20);
        assert_eq!(slab(4).unwrap(), 2 << 20);
        // The host tier's copy engine crosses into the second band.
        assert_eq!(startup_peak_live_streams(true, false), 6);
        assert_eq!(startup_peak_live_streams(true, true), 8);
        assert_eq!(slab(6).unwrap(), 4 << 20);
        assert_eq!(slab(8).unwrap(), 4 << 20);
    }
}
