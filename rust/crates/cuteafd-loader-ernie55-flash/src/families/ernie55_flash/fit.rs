//! Native ERNIE coordinator and Spark ownership, prepared from checkpoint headers.
//! The shared placement contract selects an executable routed prefix and KV pool.
//! This module materializes its selected arenas, workspaces, transport and caches.
//!
//! On a pair, each MLA layer owns its projections. Its KV and index banks
//! live on that rank (`layers`) or partition pages by parity (`context`).
//! HCA splits heads and replicates its compressed pool, SWA rings and pending
//! planes. The selected checkpoint and native layouts determine target
//! weights and workspaces. Eager serving has no graph allowance.
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, DeviceLayout, Item};
use cuteafd_core::tp_units::LayerShard;
use cuteafd_core::DsparkRingKvLayout;

use super::config::Ernie55FlashConfig;
use super::kv::{KvAdmission, KvFormats, SLOT_CAPACITY, UNIT_TOKENS};
use super::weights::{fp8_role, share, Share};
use cuteafd_loader_placement::{placement::AttentionPlacement, placement::Onboard, placement::planner::GranularityBacking};
use cuteafd_loader_placement::{plan::checkpoint::Checkpoint, plan::checkpoint::CoreView};

/// Routed-expert ownership unit: whole 128-row intermediate blocks.
pub const EXPERT_BLOCK: usize = 128;
/// Largest Spark world (`MAX_SPARK_WORLD`).
pub const MAX_SPARKS: usize = cuteafd_core::MAX_SPARK_WORLD;

/// Routed bytes of one layer: what TP slices and what every rank repeats.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LayerExperts {
    /// Intermediate-sliced members (`w1`/`w3` outputs, `w2` inputs: trellises and their side vectors).
    pub sliced: u64,
    /// Members on the latent side, repeated whole on every rank.
    pub replicated: u64,
}

impl LayerExperts {
    pub fn whole(self) -> u64 { self.sliced + self.replicated }

    /// One rank's bytes of a `width`-row slice of `intermediate`.
    pub fn rank_bytes(self, width: usize, intermediate: usize) -> Result<u64> {
        let scaled = self.sliced.checked_mul(width as u64).context("expert slice overflow")?;
        ensure!(scaled % intermediate as u64 == 0, "expert slice of {width}/{intermediate} rows is not byte-exact");
        Ok(scaled / intermediate as u64 + self.replicated)
    }
}

/// Header bytes of every routed expert, per layer (`model.layers.L`) and per dSpark stage.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExpertInventory {
    pub target: std::collections::BTreeMap<usize, LayerExperts>,
    pub draft: std::collections::BTreeMap<usize, LayerExperts>,
}

impl ExpertInventory {
    pub fn read(checkpoint: &Checkpoint) -> Result<Self> {
        let mut out = Self::default();
        for tensor in &checkpoint.tensors {
            let name = tensor.meta.name.as_str();
            let Some((index, draft, rest)) = expert_member(name) else { continue };
            let (projection, suffix) = rest.rsplit_once('.').unwrap_or((rest, ""));
            if suffix == "mul1" { continue; } // the four-byte codebook marker stays on host
            // w1/w3 output and w2 input are the intermediate side.
            let sliced = match (projection, suffix) {
                (_, "trellis" | "weight") => true,
                ("w1" | "w3", "svh") | ("w2", "suh") => true,
                ("w1" | "w3", "suh") | ("w2", "svh") => false,
                _ => anyhow::bail!("{name}: unknown ERNIE routed-expert member"),
            };
            let layer = if draft { out.draft.entry(index) } else { out.target.entry(index) }.or_default();
            if sliced { layer.sliced += tensor.meta.byte_length } else { layer.replicated += tensor.meta.byte_length }
        }
        Ok(out)
    }

    pub fn target_bytes(&self) -> u64 { self.target.values().map(|l| l.whole()).sum() }
    pub fn draft_bytes(&self) -> u64 { self.draft.values().map(|l| l.whole()).sum() }
}

/// `(index, is_draft, projection.suffix)` of a routed expert member.
fn expert_member(name: &str) -> Option<(usize, bool, &str)> {
    for (prefix, draft) in [("model.layers.", false), (super::weights::MTP_PREFIX, true)] {
        if let Some((index, rest)) = cuteafd_loader_placement::plan::names::indexed(name, prefix) {
            let (_, rest) = cuteafd_loader_placement::plan::names::indexed(rest.strip_prefix("block_sparse_moe.")?, "experts.")?;
            return Some((index, draft, rest));
        }
    }
    None
}

/// One Spark rank's intermediate shard of `layer` (whole 128-row blocks,
/// rotated by layer when the blocks do not divide evenly).
pub fn spark_shard(cfg: &Ernie55FlashConfig, layer: usize, world: usize, rank: usize) -> Result<LayerShard> {
    LayerShard::new(cfg.moe_intermediate, EXPERT_BLOCK, layer, world, rank)
        .map_err(|error| anyhow::anyhow!("ERNIE TP{world} rank {rank} layer {layer}: {error}"))
}

/// Resident bytes of one non-expert tensor in the selected view.
fn resident_bytes(checkpoint: &Checkpoint, name: &str, bytes: u64) -> Result<u64> {
    if name.ends_with(".mul1") { return Ok(0); }
    if !checkpoint.converts_to_fp8(name) { return Ok(bytes); }
    let header = checkpoint.header(name).with_context(|| format!("{name}: fp8-compact header missing"))?;
    let [n, k] = fp8_role(name).stored_shape([header.shape[0], header.shape[1]])?;
    Ok((n * k + 4 * n.div_ceil(128) * k.div_ceil(128)) as u64)
}

/// One coordinator GPU's resident non-expert weights and MLA layout.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CoordinatorWeights {
    pub embedding: u64,
    pub target: u64,
    /// Header-derived projected KV-A row stride for this rank.
    pub mla_stride: usize,
    pub projection_scratch: usize,
}

/// One non-expert tensor's resident bytes on each of `gpus` coordinator GPUs in
/// the selected view (opt-in FlashIndexer tensors charge nothing).
pub fn tensor_charges(cfg: &Ernie55FlashConfig, checkpoint: &Checkpoint, name: &str, stored: u64, gpus: usize)
    -> Result<Vec<u64>> {
    let bytes = resident_bytes(checkpoint, name, stored)?;
    let mut out = vec![0u64; gpus];
    match share(cfg, name, gpus) {
        Share::Optional => {}
        Share::Owner(gpu) => out[gpu] = bytes,
        Share::Replicated => out.iter_mut().for_each(|b| *b = bytes),
        Share::Split => {
            ensure!(bytes % gpus as u64 == 0, "{name}: {bytes} B does not split evenly over {gpus} GPUs");
            out.iter_mut().for_each(|b| *b = bytes / gpus as u64);
        }
    }
    Ok(out)
}

/// Non-expert weights of each coordinator GPU.
pub fn coordinator_weights(cfg: &Ernie55FlashConfig, checkpoint: &Checkpoint, gpus: usize, rows: usize, attention: AttentionPlacement)
    -> Result<Vec<CoordinatorWeights>> {
    let mut out = vec![CoordinatorWeights::default(); gpus];
    for (rank, slot) in out.iter_mut().enumerate() {
        let plan = super::projections::WeightPlan::target(cfg, checkpoint, rank, gpus, attention)?;
        slot.projection_scratch = plan.projection_scratch(rows)?.map(|s| s.packed_bytes()).transpose()?.unwrap_or(0);
        // Embedding is a view of this backing, not a second device allocation.
        slot.embedding = plan.tensors.get("model.embed_tokens.weight").map_or(0, |t| t.bytes() as u64);
        slot.target = plan.arena.bytes() as u64 - slot.embedding;
        slot.mla_stride = plan.mla_stride()?;
    }
    Ok(out)
}

use cuteafd_ffi::ernie55_flash::dspark::{MEMBERS as DRAFT_MEMBERS, WIDTH as DRAFT_WIDTH};

/// One proposal wave up to 16 sequences at width 7.
pub const DRAFT_EXPERT_ROWS: usize = DRAFT_MEMBERS * DRAFT_WIDTH;
/// The qualified dSpark intake unit: the automatic unit with the drafter.
/// The tap staging covers the admitted unit (at least one SWA-128 window),
/// so an explicit wider page-aligned unit charges wider taps.
pub const DRAFT_TAP_ROWS: usize = 128;
/// Widest single intake unit (native EXL3, tap, write and KV kernels).
pub const MAX_UNIT_ROWS: usize = 4096;
/// Automatic dSpark intake unit without Sparks (2 RTX). Measured K8 max
/// pairs against 1024 (three, one in reversed order): median 8K prefill
/// +10.9% with C1 decode flat, for 8.2% of the KV pool (5.64M vs 6.15M
/// tokens, still well above the 2M target). Wider units cost more pool.
pub const TP2_DRAFT_UNIT_ROWS: usize = 2048;
pub const DRAFT_VERIFY_ROWS: usize = 64;
pub const WIDE_VERIFY_ROWS: usize = 128;
pub const VERIFY_META_BYTES: usize = DRAFT_VERIFY_ROWS * 5 * 4;

pub fn verify_meta_bytes(rows: usize) -> usize {
    rows * 5 * 4
}

pub fn deferred_hca_arena(rank: usize, layers: usize) -> Result<cuteafd_loader_placement::serving_capacity::WeightArenaLayout> {
    deferred_hca_arena_for_rows(rank, layers, DRAFT_VERIFY_ROWS)
}

pub fn deferred_hca_arena_for_rows(
    rank: usize,
    layers: usize,
    rows: usize,
) -> Result<cuteafd_loader_placement::serving_capacity::WeightArenaLayout> {
    ensure!(layers == 37, "ERNIE deferred compressor layer count");
    ensure!((1..=WIDE_VERIFY_ROWS).contains(&rows), "ERNIE deferred verify rows {rows} outside 1..={WIDE_VERIFY_ROWS}");
    let bytes = rows * 512 * 2;
    let mut planes = Vec::with_capacity(layers * 2 + 1);
    for ordinal in 0..layers {
        planes.push((format!("kv.{ordinal}"), bytes));
        planes.push((format!("gate.{ordinal}"), bytes));
    }
    planes.push(("accepted".into(), verify_meta_bytes(rows)));
    cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(format!("ernie55_flash.verify.hca.rank{rank}"), planes)
}

pub const WAVE_INPUT_BYTES: usize = DRAFT_EXPERT_ROWS * 4 * 2 + DRAFT_MEMBERS * 12 + DRAFT_MEMBERS * 4;

pub fn wave_pinned(rank: usize) -> usize {
    WAVE_INPUT_BYTES + if rank == 0 {
        DRAFT_MEMBERS * (DRAFT_WIDTH + 1) * 4 + DRAFT_MEMBERS * DRAFT_WIDTH * 4
    } else {
        0
    }
}

/// Taps for the whole admitted intake unit: the ring keeps each span's final 128.
/// Every prefill wave in flight owns one such tap slot.
pub fn draft_tap_rows(stage_rows: usize) -> Result<usize> {
    ensure!(stage_rows > 0 && stage_rows.is_multiple_of(64) && stage_rows <= MAX_UNIT_ROWS,
        "ERNIE dSpark tap unit must be page-aligned up to {MAX_UNIT_ROWS} rows");
    Ok(stage_rows.max(DRAFT_TAP_ROWS))
}

/// Target taps and their positions for each of `slots` units in flight, then
/// one serialized tap projection and private BF16 KV windows for all three
/// stages: a unit's taps wait in its slot from capture to its ordered commit,
/// which alone uses the projection and KV staging.
pub fn draft_context_arena(rank: usize, rows: usize, slots: usize, state_slots: usize) -> Result<cuteafd_loader_placement::serving_capacity::WeightArenaLayout> {
    ensure!(rows >= DRAFT_TAP_ROWS && rows <= MAX_UNIT_ROWS && rows.is_multiple_of(64), "ERNIE dSpark tap rows");
    ensure!((1..=cuteafd_loader_placement::serving_capacity::prefill_waves::MAX_WAVES as usize).contains(&slots), "ERNIE dSpark tap slots");
    let mut planes = Vec::with_capacity(2 * slots + 7);
    for slot in 0..slots {
        planes.push((format!("taps.{slot}"), rows * 3 * 4096 * 2));
        planes.push((format!("positions.{slot}"), rows * 4));
    }
    planes.extend([("projection".to_owned(), rows * 4096 * 2), ("main_x".into(), rows * 4096 * 2),
        ("kv_projection".into(), rows * 512 * 2),
        ("write_descriptors".into(), cuteafd_ffi::V41DsparkCache::descriptor_bytes(state_slots)?)]);
    planes.extend((0..3).map(|stage| (format!("kv.{stage}"), rows * 512 * 2)));
    cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(format!("ernie55_flash.dspark.context.rank{rank}"), planes)
}

pub fn draft_ring_arena(rank: usize, state_slots: usize, layout: DsparkRingKvLayout) -> Result<cuteafd_loader_placement::serving_capacity::WeightArenaLayout> {
    validate_state_slots(state_slots)?;
    let bytes = layout.stage_bytes(state_slots).context("ERNIE dSpark ring extent")?;
    cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(format!("ernie55_flash.dspark.rings.rank{rank}"),
        (0..3).map(|stage| (format!("ring.{stage}"), bytes)))
}

/// Stable eager execution planes used in sequence by the three native draft stages.
pub fn draft_stage_arena(cfg: &Ernie55FlashConfig, rank: usize, ranks: usize) -> Result<cuteafd_loader_placement::serving_capacity::WeightArenaLayout> {
    ensure!(matches!(ranks, 1 | 2) && rank < ranks, "ERNIE draft stage rank");
    let rows = DRAFT_EXPERT_ROWS;
    let bf = |width| rows * width * 2;
    let fp = |width| rows * width * 4;
    let shared_width = cfg.moe_intermediate.checked_mul(cfg.shared_experts)
        .context("ERNIE draft shared width overflow")?;
    ensure!(cfg.heads % ranks == 0 && cfg.o_groups % ranks == 0 && shared_width % ranks == 0,
        "ERNIE draft stage geometry must divide exactly across ranks");
    let local_heads = cfg.heads / ranks;
    let groups = cfg.o_groups / ranks;
    let shared = shared_width / ranks;
    let mut planes = vec![("wave", WAVE_INPUT_BYTES), ("attention_residual", bf(4 * 4096)), ("output_residual", bf(4 * 4096)),
        ("normalized", bf(4096)), ("post", fp(4)), ("comb", fp(16)), ("mhc_scratch", fp(64 * 25)),
        ("q_down", bf(1024)), ("q_latent", bf(1024)), ("q_raw", bf(local_heads * 512)), ("query", bf(local_heads * 512)),
        ("kv_projection", bf(512)), ("kv", bf(512)), ("attention", bf(local_heads * 512)),
        ("vha_partial", fp(16 * 512)), ("mixed", bf(local_heads * 512)), ("group_in", bf(4096)),
        ("group_out", bf(1024)), ("grouped", bf(groups * 1024)), ("gate_logits", bf(groups * 1024)),
        ("gated", bf(groups * 1024)), ("delta", bf(4096)), ("route_ids", fp(10)),
        ("route_weights", fp(10)), ("router_scratch", rows * 4096), ("latent", bf(2048)), ("latent_sum", fp(2048)),
        ("latent_norm", bf(2048)), ("latent_output", bf(4096)), ("shared_output", bf(4096)),
        ("ffn_gate", bf(shared)), ("ffn_up", bf(shared)), ("ffn_activated", bf(shared))];
    if ranks == 2 {
        planes.extend([("vha_sum", fp(16 * 512)), ("partial", fp(4096)), ("sum", fp(4096)), ("latent_partial", fp(2048))]);
    }
    cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(format!("ernie55_flash.dspark.stages.rank{rank}"),
        planes.into_iter().map(|(name, bytes)| (name.to_owned(), bytes)))
}

pub fn proposal_arena(rank: usize, ranks: usize) -> Result<cuteafd_loader_placement::serving_capacity::WeightArenaLayout> {
    let shard = cuteafd_ffi::ernie55_flash::draft_head::HeadShard::new(rank, ranks)?;
    let hidden_bytes = DRAFT_EXPERT_ROWS * 4096 * 2;
    let extents = [("pre_norm", hidden_bytes), ("normed", hidden_bytes), ("logits", shard.logits()),
        ("vocabulary_workspace", cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE),
        ("tiles", shard.tiles()), ("choices", shard.choices()), ("ids", shard.ids()),
        ("peer_choices", shard.peer_choices()), ("confidence", if rank == 0 { shard.probabilities() } else { 0 })];
    cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(format!("ernie55_flash.dspark.head.rank{rank}"),
        extents.into_iter().filter(|(_, bytes)| *bytes > 0).map(|(name, bytes)| (name.to_owned(), bytes)))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftRank {
    pub ranks: usize,
    pub ring_layout: DsparkRingKvLayout,
    /// The lead owns a full outer embedding and head for a whole draft on a split target.
    pub whole_outer: bool,
    pub arena: cuteafd_loader_placement::serving_capacity::WeightArenaLayout,
    /// Target tap rows staged per intake unit (`draft_tap_rows`).
    pub tap_rows: usize,
    /// Tap slots: one per admitted prefill wave.
    pub tap_slots: usize,
    pub state_slots: usize,
    pub projection_scratch: usize,
    pub expert_workspace: Vec<(String, u64)>,
    pub proposal: cuteafd_loader_placement::serving_capacity::WeightArenaLayout,
    pub context: cuteafd_loader_placement::serving_capacity::WeightArenaLayout,
    pub rings: cuteafd_loader_placement::serving_capacity::WeightArenaLayout,
    pub stages: cuteafd_loader_placement::serving_capacity::WeightArenaLayout,
    pub write_descriptor_pinned: usize,
    pub wave_pinned: usize,
}

impl DraftRank {
    fn physical_backings(&self) -> Vec<GranularityBacking> {
        let mut out = vec![
            backing("dSpark weight arena", [self.arena.bytes() as u64]),
            backing("dSpark context rings", [self.rings.bytes() as u64]),
            backing("dSpark stage workspace", [self.stages.bytes() as u64]),
            backing("dSpark tap and KV staging", [self.context.bytes() as u64]),
            backing("dSpark proposal head", [self.proposal.bytes() as u64]),
            backing("dSpark projection scratch", [self.projection_scratch as u64]),
        ];
        out.extend(self.expert_workspace.iter().map(|(name, bytes)| backing(format!("dSpark EXL3 {name}"), [*bytes])));
        out
    }
}

/// Retained host quota facts sampled once before the allocating fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostQuota {
    pub explicit: Option<u64>,
    pub host_total: u64,
    pub concurrency: u64,
}
impl HostQuota {
    fn bytes(self, geometry: cuteafd_core::prefix::HostCacheGeometry, context: u64) -> Result<u64> {
        geometry.resolve(self.explicit, context, self.concurrency, self.host_total, geometry.chunk_bytes())
            .context("ERNIE retained host quota geometry")
    }

    pub fn payload(self, geometry: cuteafd_core::prefix::HostCacheGeometry, context: u64) -> Result<u64> {
        whole_chunk_payload(geometry, self.bytes(geometry, context)?)
    }

    pub fn mapping_bytes(self, geometry: cuteafd_core::prefix::HostCacheGeometry, context: u64) -> Result<u64> {
        let bytes = self.bytes(geometry, context)?;
        if bytes == 0 { return Ok(0); }
        let chunk = geometry.chunk_bytes().min(bytes);
        ensure!(chunk > 0, "ERNIE retained host quota resolves to zero");
        // SlabPool allocates quota/chunk independent Portable|Mapped chunks.
        let logical = (bytes / chunk) * cuteafd_loader_placement::placement::planner::driver_page_table_bytes(chunk);
        Ok(cuteafd_loader_placement::placement::planner::portable_table_bytes(logical)?)
    }
}

fn whole_chunk_payload(geometry: cuteafd_core::prefix::HostCacheGeometry, bytes: u64) -> Result<u64> {
    if bytes == 0 { return Ok(0); }
    let chunk = geometry.chunk_bytes().min(bytes);
    ensure!(chunk > 0, "empty retained host quota");
    Ok(bytes / chunk * chunk)
}

/// Offline plans use the portable mapping projection. During startup the solver
/// discovers candidate shapes using measured costs or the last measured lower
/// extent. Only the currently held extent can become the allocating fit.
#[derive(Debug, Clone, Default)]
pub struct HostMapping {
    observations: Vec<(u64, Vec<u64>)>,
    estimates: std::collections::BTreeMap<u64, Vec<u64>>,
    discover: bool,
    held: Option<usize>,
    pub host_capacity: Option<u64>,
}

impl HostMapping {
    pub fn for_staging() -> Self { Self { discover: true, ..Default::default() } }

    /// Host budget available for physical slabs after all remaining host owners
    /// and headroom. A full allocation can be infeasible while a smaller pool fits.
    pub fn limit_host_payload(&mut self, bytes: u64) -> Result<()> {
        ensure!(self.discover && bytes > 0, "no host headroom available for retained prefix slabs");
        ensure!(self.host_capacity.is_none_or(|cap| bytes < cap), "host mapping budget failed to constrain selected extent");
        self.host_capacity = Some(bytes);
        Ok(())
    }

    pub fn record(&mut self, payload: u64, ranks: Vec<u64>) -> Result<()> {
        ensure!(self.discover && payload > 0 && !ranks.is_empty(), "invalid staged host mapping sample");
        ensure!(self.observations.first().is_none_or(|(_, costs)| costs.len() == ranks.len()),
            "missing host mapping rank");
        // Only the candidate estimates are adjusted. Observations stay tied to
        // their native allocation and accept no edits after recording.
        for (&extent, estimate) in &mut self.estimates {
            for (cost, &actual) in estimate.iter_mut().zip(&ranks) {
                if extent < payload { *cost = (*cost).min(actual); }
                if extent > payload { *cost = (*cost).max(actual); }
            }
        }
        self.estimates.insert(payload, ranks.clone());
        self.observations.push((payload, ranks));
        Ok(())
    }

    pub fn hold(&mut self, payload: u64) -> Result<()> {
        let index = self.observations.iter().rposition(|(extent, _)| *extent == payload)
            .context("held host mapping extent has no physical measurement")?;
        self.held = Some(index);
        Ok(())
    }

    fn measured(&self, payload: u64) -> Option<&Vec<u64>> {
        self.held.and_then(|index| self.observations.get(index))
            .filter(|(extent, _)| *extent == payload).map(|(_, costs)| costs)
    }

    fn bytes(&self, payload: u64, rank: usize, forecast: u64) -> Result<u64> {
        if !self.discover { return Ok(forecast); }
        if let Some(costs) = self.measured(payload) {
            return costs.get(rank).copied().context("missing held host mapping rank");
        }
        let Some((_, costs)) = self.estimates.range(..=payload).next_back() else { return Ok(forecast); };
        costs.get(rank).copied().context("missing host mapping rank")
    }
}

impl FitRequest {
    pub fn host_mapping_bytes(&self, geometry: cuteafd_core::prefix::HostCacheGeometry, context: u64, rank: usize) -> Result<u64> {
        let Some(quota) = self.host_quota else { return Ok(0) };
        self.host_mapping.bytes(quota.payload(geometry, context)?, rank, quota.mapping_bytes(geometry, context)?)
    }
}

/// One logical owner and its actual independent requests, excluding views.
fn backing(name: impl Into<String>, requests: impl IntoIterator<Item = u64>) -> GranularityBacking {
    GranularityBacking { backing: name.into(), requests: requests.into_iter().filter(|&n| n > 0).collect() }
}

fn backing_tail(backings: &[GranularityBacking]) -> Result<u64> {
    independent_tail(backings.iter().flat_map(|owner| owner.requests.iter().copied()))
}

fn pool_requests(kv: &KvAdmission, tokens: u64) -> [u64; 3] {
    [kv.mla_bytes(tokens), kv.indexer_bytes(tokens), kv.hca_bytes(tokens)]
}

fn pool_backings(kv: &KvAdmission, tokens: u64) -> Vec<GranularityBacking> {
    ["MLA-DSA records", "DSA indexer keys", "HCA compressed pages"].into_iter()
        .zip(pool_requests(kv, tokens)).map(|(name, bytes)| backing(name, [bytes])).collect()
}

/// The probed candidate is priced by its actual physical request list;
/// candidate envelopes are not themselves backings.
pub fn link_backings(candidate: &cuteafd_loader_placement::placement::SparkLinkCandidate) -> Vec<GranularityBacking> {
    use cuteafd_loader_placement::placement::planner::Location;
    candidate.owners.iter().filter(|a| a.location == Location::coordinator(0) && a.view.is_none())
        .map(|a| backing(&a.id, [a.bytes])).collect()
}

/// Charge independently backed SM120 requests, not logical views or
/// aggregate groups. Smaller requests share driver blocks; no artificial
/// per-owner small-allocation padding is introduced.
fn independent_tail(requests: impl IntoIterator<Item = u64>) -> Result<u64> {
    Ok(cuteafd_loader_placement::placement::planner::independent_backing_slack(requests)?)
}

fn pool_tail(kv: &KvAdmission, tokens: u64) -> Result<u64> {
    independent_tail(pool_requests(kv, tokens))
}

#[cfg(test)]
mod physical_pool_tests {
    use super::*;
    use cuteafd_loader_placement::placement::planner::Context as PoolContext;

    #[test]
    fn retained_mapping_uses_actual_whole_chunks_and_served_context() -> Result<()> {
        let cfg = Ernie55FlashConfig::from_hf(&super::super::tests::published())?;
        let geometry = super::super::execution::TargetCacheGeometry::host_geometry(
            &cfg, 1, true, KvFormats::DEFAULT)?;
        let chunk = geometry.chunk_bytes();
        assert_eq!(chunk, 256 << 20);
        // SlabPool discards an explicit quota's partial final chunk; any quota
        // below the 3-class minimum (page + mark + draft ring = 3 chunks) is refused.
        let fixed = |bytes| HostQuota { explicit: Some(bytes), host_total: 0, concurrency: 16 };
        assert_eq!(fixed(3 * chunk + 1).mapping_bytes(geometry, UNIT_TOKENS)?, 2 << 20);
        assert!(fixed(2 * chunk + 1).mapping_bytes(geometry, UNIT_TOKENS).is_err());
        assert!(fixed(chunk / 2).mapping_bytes(geometry, UNIT_TOKENS).is_err());
        let quota = HostQuota { explicit: None, host_total: 197_356_040_192, concurrency: 16 };
        let per_chunk = chunk / geometry.page_bytes;
        let first = UNIT_TOKENS;
        let later = per_chunk * UNIT_TOKENS;
        let context = PoolContext::automatic(later);
        assert!(quota.mapping_bytes(geometry, context.served(first))?
            < quota.mapping_bytes(geometry, context.served(later))?);
        assert_eq!(quota.mapping_bytes(geometry, context.served(later))?,
            quota.mapping_bytes(geometry, context.served(later + UNIT_TOKENS))?);
        Ok(())
    }
}

fn granularity_item(bytes: u64) -> Item {
    Item::new(Category::Runtime, cuteafd_loader_placement::placement::planner::ALLOCATION_GRANULARITY_GROUP,
        "SM120 independent cudaMalloc backings", bytes, Basis::Calibrated)
}

/// A layout request.
#[derive(Debug, Clone)]
pub struct FitRequest {
    /// Qualification only. Independent of dSpark and exact decode.
    pub target_prefill: Option<super::projections::TargetPrefill>,
    /// Per-device total memory ceilings, not post-context free bytes.
    pub gpu_bytes: Vec<u64>,
    pub resident_weight_limit: cuteafd_loader_placement::placement::ResidentWeights,
    /// Allocation ceiling of each Spark rank (0 or 1..=8 ranks).
    pub spark_bytes: Vec<u64>,
    pub drafter: bool,
    pub draft_tp2: bool,
    pub attention: AttentionPlacement,
    pub formats: KvFormats,
    /// Context and operator pool inputs (`POOL_TOKENS`, `KV_*_TOKENS`); the
    /// solver supplies each GPU's memory to the shared pool policy.
    pub pool: cuteafd_loader_placement::placement::PoolFacts,
    pub onboard: Onboard,
    /// Verify rows the F32 head scores per step.
    pub decode_rows: u32,
    /// Live sequence slots, independent of verify rows, marks and intake waves.
    pub state_slots: usize,
    /// None for the standalone scoring pilot, otherwise the serving selection policy.
    pub device_sampling: Option<bool>,
    /// Simultaneously held ordinary unit slots. Compute scratch is serialized.
    pub prefill_waves: u64,
    /// Maximum rows in one ordinary unit or decode batch; HCA writes the
    /// new SWA rows to disjoint staging records before committing its ring.
    pub stage_rows: usize,
    /// Device mark slots (the shared prefix cache controls retention).
    pub prefix_mark_slots: usize,
    /// Retained host snapshots use exactly two staging marks when enabled.
    /// Graph mode charges the same per-layout working set either way.
    pub host_cache_enabled: bool,
    pub host_quota: Option<HostQuota>,
    pub host_mapping: HostMapping,
    /// Named per-GPU reserve items (`FAMILY_RESERVE`, release padding).
    pub reserve: Vec<Item>,
    /// Exact per-rank graph executable budgets; empty means disabled.
    pub graph_reserve: Vec<cuteafd_loader_placement::placement::graph_reserve::Resolved>,
    /// Pre-weight physical occupancy on each rank, measured once at startup.
    /// Header-only plans use the architecture context census instead.
    pub preweight: Option<Vec<Preweight>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Preweight {
    pub total: u64,
    pub free: u64,
    pub modules: u64,
}

impl Preweight {
    fn owners(self, cap: u64) -> Result<(Item, Item)> {
        ensure!(cap > 0 && cap <= self.total && self.free <= self.total,
            "ERNIE invalid pre-weight device ceiling/sample");
        let occupied = self.total - self.free;
        ensure!(self.modules <= occupied && occupied <= cap,
            "ERNIE pre-weight device occupancy exceeds ceiling or module delta");
        Ok((
            Item::new(Category::Runtime, "pre-weight context and existing residency", "live measured device occupancy",
                occupied - self.modules, Basis::Calibrated),
            Item::new(Category::Runtime, "pre-weight program modules", "live measured module delta",
                self.modules, Basis::Calibrated),
        ))
    }
}

/// With Sparks the target runs the shared prefill contract: the fixed depth
/// of units cut from the reserve, each wave owning an ordinary slot, a return
/// slot and (with the drafter) a tap slot. Without Sparks it holds one
/// serialized unit: with the drafter the automatic unit is the measured
/// 2048 rows, and an explicit page-aligned PREFILL_ROWS up to 4096 pins it.
/// The tap staging is charged at the admitted unit. EXL3's covering package
/// may be wider than a logical page-aligned unit (e.g. 128 -> m256).
pub fn serving_prefill_limits(drafter: bool, sparks: usize) -> cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillLimits {
    use cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillLimits;
    if sparks > 0 {
        PrefillLimits { max_unit_rows: MAX_UNIT_ROWS as u64, ..Default::default() }
    } else if drafter {
        PrefillLimits { max_unit_rows: MAX_UNIT_ROWS as u64, max_span_rows: MAX_UNIT_ROWS as u64,
            max_waves: 1, capacities: &[64, DRAFT_TAP_ROWS as u32, TP2_DRAFT_UNIT_ROWS as u32], ..Default::default() }
    } else {
        PrefillLimits { max_waves: 1, ..Default::default() }
    }
}

/// Only previously qualified layouts enable graphs by default. Other
/// view/format modes within those layouts retain the shared envelope policy.
pub fn default_decode_graphs(gpus: usize, sparks: usize, drafter: bool, draft_tp2: bool) -> bool {
    (gpus == 1 && sparks == 2) || (gpus == 2 && sparks == 0 && (!drafter || draft_tp2))
}

/// Target executor support, independent of whether a particular checkpoint
/// and physical per-rank budget can fit.
pub fn serving_topology(gpus: usize, sparks: usize) -> bool {
    matches!((gpus, sparks), (1, 1..=MAX_SPARKS) | (2, 0..=MAX_SPARKS))
}


/// The common eager serving admission parameters, independent of CLI and
/// scheduler. Host retention uses staged exact marks and, with graphs, its own census.
#[derive(Debug, Clone, Copy)]
pub struct EagerServing {
    pub concurrency: u64,
    pub prefix_entries: u64,
    pub prefix_mark_budget: u64,
    pub explicit_mark_slots: Option<u64>,
    pub host_cache_enabled: bool,
    pub decode_graphs: bool,
    pub device_sampling: bool,
}

/// Resolve the same attention topology for plan and serve.
pub fn resolve_attention(requested: Option<AttentionPlacement>, gpus: usize) -> Result<AttentionPlacement> {
    match requested.unwrap_or(AttentionPlacement::Layers) {
        AttentionPlacement::Layers => Ok(AttentionPlacement::Layers),
        AttentionPlacement::Context if gpus == 2 => Ok(AttentionPlacement::Context),
        AttentionPlacement::Context => anyhow::bail!("ERNIE attention placement context requires two RTX GPUs"),
        AttentionPlacement::Heads => anyhow::bail!("ERNIE attention placement heads has no executor"),
    }
}

pub(super) fn validate_state_slots(slots: usize) -> Result<()> {
    cuteafd_core::concurrency::validate("ernie55_flash", slots as u64)?;
    Ok(())
}

impl FitRequest {
    pub fn draft_world(&self) -> usize {
        if !self.drafter { 0 } else if self.draft_tp2 { 2 } else { 1 }
    }

    pub fn for_eager_serving(self, cfg: &Ernie55FlashConfig, view: CoreView, options: EagerServing) -> Result<Self> {
        self.resolve_eager(cfg, view, options, false)
    }

    fn resolve_eager(mut self, cfg: &Ernie55FlashConfig, view: CoreView, options: EagerServing, resolve_graphs: bool) -> Result<Self> {
        // The graph census depends on the host shape, so resolve it first.
        self.host_cache_enabled = options.host_cache_enabled && options.prefix_entries > 0;
        cuteafd_core::concurrency::validate("ernie55_flash", options.concurrency)?;
        let capacity = cuteafd_core::serving_capacity::CapacityPolicy {
            concurrency: u32::try_from(options.concurrency)?, ..Default::default()
        };
        let slots = capacity.state_slots()?;
        ensure!(self.state_slots == usize::try_from(slots)?, "ERNIE scheduler state slots differ from admitted fit");
        ensure!(slots <= self.decode_rows, "ERNIE serving sequence capacity");
        if resolve_graphs && options.decode_graphs {
            self.graph_reserve = self.resolve_graph_reserve(cfg, view)?;
        }
        ensure!(options.decode_graphs == !self.graph_reserve.is_empty(),
            "ERNIE graphs require an admitted GPU_GRAPH_RESERVE for every rank");
        self.validate_graph_reserve(cfg, view)?;
        ensure!(options.device_sampling, "ERNIE serving requires device token selection");
        let gpus = self.gpu_bytes.len();
        let sparks = self.spark_bytes.len();
        ensure!(gpus != 2 || sparks == 0 || !options.decode_graphs,
            "ERNIE mixed TP2 + Sparks requires DECODE_GRAPHS=off until mixed target graphs are qualified");
        ensure!(!self.draft_tp2 || (self.drafter && gpus == 2), "ERNIE split dSpark requires two target ranks");
        ensure!(matches!(gpus, 1 | 2) && sparks <= MAX_SPARKS,
            "ERNIE needs one or two coordinator RTX and at most {MAX_SPARKS} Sparks");
        ensure!(gpus != 1 || sparks > 0, "one RTX cannot hold all ERNIE routed experts; add Spark ranks or a second RTX");
        ensure!(sparks == 0 || !matches!(self.onboard, Onboard::Layers(n) if n == cfg.routed_layers().len()),
            "ERNIE all routed layers resident with requested Sparks; use SPARK_COUNT=0 or explicit RTX_EXPERT_LAYERS below {}", cfg.routed_layers().len());
        ensure!(sparks != 0 || !matches!(self.onboard, Onboard::Layers(n) if n != cfg.routed_layers().len()),
            "ERNIE TP2 requires all {} routed layers on RTX", cfg.routed_layers().len());
        ensure!(self.decode_rows > 0 && self.decode_rows <= WIDE_VERIFY_ROWS as u32, "ERNIE decode row capacity");
        ensure!(!self.formats.mla.is_bms() || self.decode_rows as usize <= cuteafd_core::KV_BMS_SEAL_ROWS,
            "{}", cuteafd_core::BmsError::DecodeRows(self.decode_rows as usize));
        let limits = serving_prefill_limits(self.drafter, sparks);
        ensure!(self.stage_rows >= self.decode_rows as usize && self.stage_rows.is_multiple_of(64),
            "ERNIE eager serving requires page-aligned intake units covering the decode rows");
        // The same shape rule as the planner and the launch: executor depth and the live-slot reserve.
        cuteafd_loader_placement::serving_capacity::prefill_waves::prefill_shape(sparks, limits,
            cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillOverrides {
                unit_rows: Some(self.stage_rows as u64), waves: Some(self.prefill_waves), ..Default::default() })
            .map_err(|error| anyhow::anyhow!("ERNIE eager serving prefill admission: {error}"))?;
        let mark_bytes = super::execution::TargetCacheGeometry::budget_mark_bytes(
            cfg, self.gpu_bytes.len(), self.drafter, self.formats);
        let marks = cuteafd_core::prefix::mark_slots_with_host(options.concurrency,
            options.prefix_entries, mark_bytes, options.prefix_mark_budget, self.host_cache_enabled);
        if let Some(explicit) = options.explicit_mark_slots {
            ensure!(explicit == marks, "ERNIE explicit prefix slots {explicit} differ from the serving mark rule ({marks})");
        }
        self.prefix_mark_slots = usize::try_from(marks)?;
        self.validate_host_retention()?;
        self.device_sampling = Some(options.device_sampling);
        Ok(self)
    }

    fn graph_item(&self, rank: usize) -> Option<Item> {
        let budgets = self.graph_reserve.iter().map(|policy| policy.bytes).collect::<Vec<_>>();
        // The shared inventory marks the lazy executable entitlement as
        // post-ready growth, not bytes already allocated at readiness.
        cuteafd_loader_placement::placement::inventory::GraphSet::budget(&budgets).items(rank).into_iter().next()
    }

    /// Graphs capture only decode/verify sections (at most `decode_rows`
    /// wide) and no host offload, so the layout's census holds for any
    /// admitted prefill unit and wave count, with retained host off or on.
    /// The census was measured with FP8 MLA and FP8 draft rings, not the
    /// release i8 MLA default or private BF16 draft ring.
    /// The stock measured ABI allocated all 64 physical state slots. Smaller
    /// banks change captured descriptors/offsets and need a separate census.
    pub fn graph_layout(&self, cfg: &Ernie55FlashConfig, view: CoreView)
        -> Option<crate::serving_capacity::ernie55_graphs::ErnieGraphLayout> {
        if view != CoreView::K8Compact || self.formats.mla != cuteafd_core::MlaKvLayout::Fp8
            || self.formats.draft != DsparkRingKvLayout::Fp8
            || !self.drafter || (self.gpu_bytes.len() == 2 && !self.draft_tp2) || self.decode_rows != 64
            || self.state_slots != SLOT_CAPACITY as usize
            || cfg.routed_layers().len() != 42 || cfg.dspark_block != 7 {
            return None;
        }
        crate::serving_capacity::ernie55_graphs::ErnieGraphLayout::resolve(
            self.gpu_bytes.len(),
            self.spark_bytes.len(),
            self.attention,
        )
    }

    fn validate_graph_reserve(&self, cfg: &Ernie55FlashConfig, view: CoreView) -> Result<()> {
        use cuteafd_loader_placement::{placement::graph_reserve::GRAPH_CHUNK, placement::graph_reserve::GraphFamily, placement::graph_reserve::envelope_bytes, placement::graph_reserve::resolve_envelope, placement::graph_reserve::resolve_working_set, placement::graph_reserve::scale_envelope_for_rows};
        use crate::serving_capacity::ernie55_graphs;
        if self.graph_reserve.is_empty() { return Ok(()); }
        ensure!(self.gpu_bytes.len() != 2 || self.spark_bytes.is_empty(),
            "ERNIE mixed TP2 + Sparks requires DECODE_GRAPHS=off until mixed target graphs are qualified");
        let gpus = self.gpu_bytes.len();
        let layout = self.graph_layout(cfg, view);
        ensure!(self.graph_reserve.len() == gpus
            && self.graph_reserve.iter().zip(&self.gpu_bytes).enumerate().all(|(rank, (policy, &cap))| {
                if policy.bytes == 0 || !policy.bytes.is_multiple_of(GRAPH_CHUNK) || policy.bytes >= cap {
                    return false;
                }
                if policy.source == "user total" {
                    return true;
                }
                match layout.and_then(|l| ernie55_graphs::working_set_for_rows(Some(l), rank, self.decode_rows)) {
                    Some(census) => resolve_working_set(None, None, None, rank, census)
                        .is_ok_and(|expected| *policy == expected),
                    None => {
                        let extra = (policy.extra_source == "user override")
                            .then(|| policy.extra_bytes.to_string());
                        let cap = (policy.cap_source == "user override")
                            .then(|| policy.cap_bytes.map(|bytes| bytes.to_string()))
                            .flatten();
                        resolve_envelope(
                            None,
                            extra.as_deref(),
                            cap.as_deref(),
                            rank,
                            scale_envelope_for_rows(
                                envelope_bytes(GraphFamily::Ernie55Flash, gpus, rank),
                                self.decode_rows,
                            ),
                        )
                        .is_ok_and(|expected| *policy == expected)
                    }
                }
            }),
            "ERNIE graph budget must be the exact working-set/envelope policy or a positive, 2 MiB-aligned explicit total per GPU");
        Ok(())
    }

    fn resolve_graph_reserve(&self, cfg: &Ernie55FlashConfig, view: CoreView)
        -> Result<Vec<cuteafd_loader_placement::placement::graph_reserve::Resolved>> {
        use crate::serving_capacity::ernie55_graphs;
        let layout = self.graph_layout(cfg, view);
        let gpus = self.gpu_bytes.len();
        (0..gpus).map(|rank| {
            let policy = ernie55_graphs::reserve_policy_for_rows(layout, gpus, rank, self.decode_rows, true)?;
            ensure!(policy.bytes > 0,
                "ERNIE GPU_GRAPH_RESERVE must be a positive per-rank total; use DECODE_GRAPHS=off for eager mode");
            Ok(policy)
        }).collect()
    }

    /// Retained host takes the shared host mark rule. Pool and onboarding
    /// stay automatic; with graphs, the census is the host-on one.
    fn validate_host_retention(&self) -> Result<()> {
        ensure!(!self.host_cache_enabled
            || self.prefix_mark_slots as u64 == cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS,
            "ERNIE host retention requires the exact two staging marks");
        Ok(())
    }

    /// Extent of the native phase/selector contracts before the pool solve.
    pub fn program_context(&self) -> Result<usize> {
        Ok(usize::try_from(if self.pool.context.required() == 0 {
            self.pool.context.maximum
        } else { self.pool.context.required() })?)
    }

    /// Intersect each requested ceiling with the measured allocatable total.
    /// External observers can reserve physical capacity before startup. The
    /// sample's occupied bytes include the program modules exactly once.
    pub fn record_preweight(mut self, samples: Vec<Preweight>) -> Result<Self> {
        ensure!(samples.len() == self.gpu_bytes.len(), "ERNIE pre-weight rank count");
        for (capacity, &sample) in self.gpu_bytes.iter_mut().zip(&samples) {
            *capacity = (*capacity).min(sample.total);
            sample.owners(*capacity)?;
        }
        self.preweight = Some(samples);
        Ok(self)
    }
}

/// Build the offline planner and serving runtime's identical eager fit request
/// from the resolved shared layout options and prefill shape.
pub fn eager_request_from_layout(cfg: &Ernie55FlashConfig, view: CoreView, opts: &cuteafd_loader_plan::plan::layout::LayoutOptions,
    ranks: usize, decode_rows: u32, prefill: cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan,
    formats: KvFormats, attention: AttentionPlacement) -> Result<FitRequest> {
    ensure!(formats.draft == opts.ernie_draft_kv, "ERNIE fit draft format differs from resolved layout");
    ensure!(!opts.host_embedding, "ERNIE serving requires GPU embedding");
    ensure!(ranks == 0 || (opts.spark_reply_formats.prefill.is_none() && opts.spark_reply_formats.decode.is_none()),
        "ERNIE Spark replies require native FP32");
    ensure!(opts.native_mtp_layers == 0 || opts.native_mtp_layers == cfg.dspark_stages(),
        "ERNIE bundled dSpark must keep all checkpoint stages");
    ensure!(prefill.waves >= 1 && prefill.span_rows == prefill.waves * prefill.unit_rows
        && (ranks > 0 || prefill.waves == 1),
        "ERNIE serving reserves its admitted intake units: one without Sparks");
    let context = cuteafd_loader_placement::placement::planner::Context::resolve(cfg.max_position,
        (opts.context_tokens > 0).then_some(opts.context_tokens));
    let mut pool = cuteafd_loader_placement::placement::PoolFacts::new(context, opts.pool_tokens, UNIT_TOKENS);
    pool.target = opts.target_pool_tokens.filter(|&t| t > 0);
    let routed = cfg.routed_layers().len();

    let request = FitRequest {
        target_prefill: None,
        gpu_bytes: opts.rtx_bytes.clone(),
        resident_weight_limit: cuteafd_loader_placement::placement::ResidentWeights(opts.weight_budget_bytes),
        spark_bytes: (0..ranks).map(|rank| opts.spark_capacity(rank)).collect(),
        drafter: opts.native_mtp_layers > 0,
        draft_tp2: opts.native_mtp_layers > 0 && opts.rtx_bytes.len() == 2 && opts.tp2_dflash,
        attention: resolve_attention(Some(attention), opts.rtx_bytes.len())?,
        formats,
        pool,
        onboard: opts.resolve_onboard(routed).unwrap_or(Onboard::Auto),
        decode_rows,
        state_slots: usize::try_from(opts.resolved_state_slots("ernie55_flash"))?,
        device_sampling: None,
        prefill_waves: prefill.waves,
        stage_rows: prefill.unit_rows.max(u64::from(decode_rows)) as usize,
        prefix_mark_slots: 0,
        host_cache_enabled: opts.host_cache_bytes != Some(0) && opts.prefix_entries("ernie55_flash") > 0,
        host_quota: None,
        reserve: cuteafd_loader_placement::placement::reserve::gpu_item("ernie55_flash"),
        host_mapping: Default::default(),
        preweight: None,
        graph_reserve: vec![],
    };
    // Resolve state/host shape before selecting the graph census.
    let mut request = request.resolve_eager(cfg, view, EagerServing {
        concurrency: opts.resolved_concurrency("ernie55_flash"),
        prefix_entries: opts.prefix_entries("ernie55_flash"),
        prefix_mark_budget: opts.mimo_prefix_mark_bytes,
        explicit_mark_slots: opts.prefix_slots,
        host_cache_enabled: opts.host_cache_bytes != Some(0),
        decode_graphs: opts.decode_graphs,
        device_sampling: true,
    }, true)?;
    if request.host_cache_enabled {
        let host_total = if opts.host_cache_bytes.is_none() {
            cuteafd_loader_plan::plan::layout::planner_host_memory(opts.host_memory, cuteafd_loader_plan::plan::layout::HostMemorySample::Raw)?.0
        } else { 0 };
        let geometry = super::execution::TargetCacheGeometry::host_geometry_with_draft_world(
            cfg, request.gpu_bytes.len(), request.draft_world(), request.formats)?;
        let concurrency = opts.resolved_concurrency("ernie55_flash");
        if let Some(bytes) = opts.host_cache_bytes {
            super::execution::TargetCacheGeometry::validate_host_quota(geometry, bytes, geometry.unit_rows)?;
            request.host_quota = Some(HostQuota { explicit: Some(bytes), host_total, concurrency });
        } else {
            let quota = geometry.resolve(None, 1, concurrency, host_total, geometry.chunk_bytes())
                .context("ERNIE retained host quota geometry")?;
            if quota == 0 {
                request.host_cache_enabled = false;
                let mark_bytes = super::execution::TargetCacheGeometry::budget_mark_bytes(
                    cfg, request.gpu_bytes.len(), request.drafter, request.formats);
                let marks = cuteafd_core::prefix::mark_slots_with_host(concurrency,
                    opts.prefix_entries("ernie55_flash"), mark_bytes, opts.mimo_prefix_mark_bytes, false);
                if let Some(explicit) = opts.prefix_slots {
                    ensure!(explicit == marks, "ERNIE explicit prefix slots {explicit} differ from the serving mark rule ({marks})");
                }
                request.prefix_mark_slots = usize::try_from(marks)?;
            } else {
                request.host_quota = Some(HostQuota { explicit: None, host_total, concurrency });
            }
        }
    }
    Ok(request)
}

/// The startup contract for one locally resident native target expert lane.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidentExpertRank {
    pub rank: usize,
    pub ranks: usize,
    pub rows: usize,
    pub layers: Vec<usize>,
    pub weights: u64,
    pub workspace: Vec<(String, u64)>,
}

impl ResidentExpertRank {
    pub fn budget(&self) -> Result<usize> {
        let total = self.workspace.iter().try_fold(self.weights, |sum, (_, bytes)| sum.checked_add(*bytes))
            .context("ERNIE expert resident budget overflow")?;
        Ok(usize::try_from(total)?)
    }
}

/// Each resident rank loads the physical owners selected by the fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetRank {
    pub static_weights: usize,
    pub context: usize,
    pub cache: super::execution::TargetCacheGeometry,
    pub workspace: super::execution::WorkspaceAdmission,
}

impl TargetRank {
    fn physical_backings(self, rows: usize) -> Result<Vec<GranularityBacking>> {
        let k = self.cache.kv;
        let slots = self.cache.slots as u64;
        let w = self.workspace;
        let mut owners = vec![
            backing("target weight arena", [self.static_weights as u64]),
            backing("HCA SWA rings and unit staging", [slots * k.swa_ring_bytes() + self.cache.swa_stage_bytes(rows)]),
            backing("HCA compressor pending planes", [slots * k.pending_bytes() / 2; 2]),
            backing("exact prefix marks", [self.cache.snapshot_bytes()]),
            backing(cuteafd_core::KV_BMS_STAGING_OWNER, [self.cache.bms_staging_bytes()?]),
            backing(cuteafd_core::KV_BMS_SEAL_LIST_OWNER, [self.cache.bms_seal_list_bytes(rows)?]),
            backing("dSpark prefix marks", [self.cache.marks as u64 * self.cache.draft_mark_bytes()]),
            backing("target section workspace", [w.attention as u64]),
            backing("target phase tables", [w.phases as u64 / 2; 2]),
            backing("target selected head rows", [w.head as u64]),
            backing("target vocabulary projection", [w.vocabulary_workspace as u64]),
            backing("target projection scratch", [w.projection as u64]),
            backing("target ordinary units", std::iter::repeat_n(w.ordinary as u64, w.ordinary_slots)),
        ];
        if let Some(prefill) = w.mul1_prefill {
            owners.extend(prefill.map(|(name, bytes)| backing(name, [bytes as u64])));
        }
        Ok(owners)
    }
}

fn pair_backings(peer: super::execution::PairTransportAdmission) -> Vec<GranularityBacking> {
    vec![backing("target TP2 receive planes", peer.receive.map(|n| n as u64)),
        backing("target TP2 control", [peer.control as u64, peer.progress as u64, peer.abort as u64])]
}

/// The remote worker selection and transport geometry used by this fit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetSpark {
    pub working: cuteafd_loader_placement::placement::SparkWorkingSet,
    pub executions: cuteafd_core::SparkExecutions,
}

impl TargetSpark {
    pub fn link(&self) -> Result<cuteafd_loader_placement::placement::PreparedSparkLink> {
        Ok(super::spark::link(self.working.spark_ranks, self.executions.capacity(),
            usize::from(self.executions.prefill.buffered_units))?)
    }
}

/// A solved layout.
#[derive(Debug, Clone, PartialEq)]
pub struct Fit {
    pub graph_reserve: Vec<cuteafd_loader_placement::placement::graph_reserve::Resolved>,
    pub host_cache_enabled: bool,
    pub host_cache_bytes: u64,
    pub host_geometry: cuteafd_core::prefix::HostCacheGeometry,
    pub measured_host_mapping: Option<Vec<u64>>,
    pub served_context: u64,
    /// Exact rank-local retained pinned H2D requests (host accounting).
    pub target_pinned: Vec<u64>,
    pub spark: Option<TargetSpark>,
    pub spark_pinned: Vec<cuteafd_loader_placement::placement::planner::Allocation>,
    pub selector: Vec<cuteafd_loader_placement::placement::planner::Allocation>,
    /// Exact selected coordinator export names, shared with preweight preload.
    pub programs: Vec<cuteafd_loader_placement::placement::inventory::ProgramSet>,
    pub target_ranks: Vec<TargetRank>,
    pub draft_ranks: Vec<DraftRank>,
    /// Target verify rollback scratch exists on all target ranks even for a whole lead draft.
    pub deferred_ranks: Vec<cuteafd_loader_placement::serving_capacity::WeightArenaLayout>,
    pub transport: Option<super::execution::PairTransportAdmission>,
    pub resident_experts: Vec<ResidentExpertRank>,
    pub devices: Vec<DeviceLayout>,
    /// Rank-local physical requests, excluding probed Spark candidates.
    pub physical_backings: Vec<Vec<GranularityBacking>>,
    pub pool_tokens: u64,
    pub onboarded: usize,
    pub notes: Vec<String>,
    pub decode_warnings: Vec<cuteafd_core::unqualified_work::UnqualifiedWorkWarning>,
}

impl Fit {
    /// Coordinator pinned backings for host admission before target and transport allocation.
    pub fn pinned_owners(&self) -> std::collections::BTreeMap<String, u64> {
        let mut owners = std::collections::BTreeMap::new();
        for (rank, &bytes) in self.target_pinned.iter().enumerate() {
            owners.insert(format!("ernie55_flash.host.rank.{rank}.ordered_h2d"), bytes);
        }
        for (rank, draft) in self.draft_ranks.iter().enumerate() {
            owners.insert(format!("ernie55_flash.host.rank.{rank}.draft.write_descriptors"), draft.write_descriptor_pinned as u64);
            owners.insert(format!("ernie55_flash.host.rank.{rank}.draft.proposal_wave"), draft.wave_pinned as u64);
        }
        for (rank, arena) in self.deferred_ranks.iter().enumerate() {
            let meta = arena.view("accepted").map_or(VERIFY_META_BYTES, |view| view.bytes());
            owners.insert(format!("ernie55_flash.host.rank.{rank}.draft.hca_accept"), meta as u64);
        }
        for owner in self.selector.iter().filter(|owner|
            owner.location == cuteafd_loader_placement::placement::planner::Location::PINNED) {
            owners.insert(format!("ernie55_flash.host.{}", owner.id), owner.bytes);
        }
        for owner in &self.spark_pinned {
            owners.insert(owner.id.clone(), owner.bytes);
        }
        owners
    }
}

const GIB: f64 = (1u64 << 30) as f64;

/// Ready-resident opaque BLAS owners on one RTX coordinator rank. The
/// target always borrows the fixed Lt plan; the optional drafter borrows
/// legacy GEMM on the same execution thread/device pool. Explicit vocabulary
/// workspaces are priced separately by their arena layouts.
fn coordinator_blas_items(rank: u8, drafter: bool) -> Result<Vec<Item>> {
    use cuteafd_loader_placement::{placement::planner::Activation, placement::planner::ComponentKind, placement::planner::Lifetime, placement::planner::Location, placement::planner::Phase, placement::planner::PhaseOrder, placement::planner::serving::blas_components, placement::planner::serving::BlasOwners};
    let owner = |name: &str, gemm, lt, lifetime| BlasOwners {
        name: name.into(), process: "coordinator".into(), thread: "ernie55_flash/blas/serve".into(),
        location: Location::coordinator(rank), gemm, lt, lifetime, activation: Activation::always(),
    };
    let mut owners = vec![owner("target vocabulary", false, true, Lifetime::RESIDENT)];
    if drafter {
        owners.push(owner("draft vocabulary", true, false,
            Lifetime { first: Phase::DraftLoad, last: Phase::Growth }));
    }
    let components = blas_components("sm_120", &owners, 1, PhaseOrder::TARGET_THEN_DRAFT)?;
    Ok(components.into_iter().filter_map(|component| match component.kind {
        ComponentKind::Allowance(a) | ComponentKind::PhysicalAllowance(a) if a.lifetime.first == Phase::Ready =>
            Some(Item::new(Category::Runtime, a.source, "", a.bytes, Basis::Calibrated)),
        _ => None,
    }).collect())
}

#[cfg(test)]
mod blas_admission_tests {
    use super::*;

    #[test]
    fn fixed_target_and_optional_draft_blas_are_charged_once_per_rank() -> Result<()> {
        use cuteafd_loader_placement::{placement::planner::serving::BLAS_INITIALIZATION_OWNER, placement::planner::serving::CUBLAS_HANDLE_OWNER};
        for rank in 0..2 {
            for drafter in [false, true] {
                let items = coordinator_blas_items(rank, drafter)?;
                let initialization = items.iter().filter(|item| item.group.starts_with(BLAS_INITIALIZATION_OWNER))
                    .collect::<Vec<_>>();
                let gemm = items.iter().filter(|item| item.group.starts_with(CUBLAS_HANDLE_OWNER))
                    .collect::<Vec<_>>();
                assert_eq!(initialization.len(), 1);
                assert_eq!(initialization[0].bytes, 2 << 20);
                assert_eq!(gemm.len(), usize::from(drafter));
                if drafter { assert_eq!(gemm[0].bytes, 64 << 20); }
                assert_eq!(items.len(), 1 + usize::from(drafter));
                assert_eq!(items.iter().map(|item| item.bytes).sum::<u64>(), (2 + 64 * u64::from(drafter)) << 20);
            }
        }
        Ok(())
    }
}

/// Native worker owners replace exactly one legacy intake owner. Refuse any
/// drift in the shared charge rather than silently charging both.
fn retire_legacy_intake(items: &mut Vec<Item>) -> Result<()> {
    let mut intake = items.iter().enumerate().filter(|(_, item)| item.group == "expert intake");
    let index = intake.next().context("ERNIE Spark missing legacy expert intake owner")?.0;
    ensure!(intake.next().is_none(), "ERNIE Spark duplicate legacy expert intake owner");
    items.remove(index);
    Ok(())
}

#[cfg(test)]
mod spark_link_admission_tests {
    use super::*;

    #[test]
    fn replace_exactly_one_legacy_intake() -> Result<()> {
        let make = |name| Item::new(Category::Workspace, name, "", 128, Basis::Exact);
        let other = make("host expert exchange");
        let legacy = make("expert intake");
        let mut items = vec![other.clone(), legacy.clone()];
        retire_legacy_intake(&mut items)?;
        assert_eq!(items, vec![other]);
        assert!(retire_legacy_intake(&mut items).is_err());
        items.extend([legacy.clone(), legacy]);
        assert!(retire_legacy_intake(&mut items).is_err());
        Ok(())
    }
}

/// Solve one layout, or the reason it cannot be placed.
pub fn solve(cfg: &Ernie55FlashConfig, input: &cuteafd_loader_plan::plan::PlanInput, experts: &ExpertInventory, request: &FitRequest,
    manifest: Option<&std::path::Path>)
    -> Result<Fit, String> {
    solve_inner(cfg, input, experts, request, manifest).map_err(|error| format!("{error:#}"))
}

/// Native owners and packages available to the shared placement contract.
pub struct PreparedFit {
    pub routed: Vec<usize>,
    pub programs: Vec<cuteafd_loader_placement::placement::inventory::ProgramSet>,
    pub host_geometry: cuteafd_core::prefix::HostCacheGeometry,
    pub kv: Vec<KvAdmission>,
    pub deferred_ranks: Vec<cuteafd_loader_placement::serving_capacity::WeightArenaLayout>,
    pub devices: Vec<DeviceLayout>,
    pub target_ranks: Vec<TargetRank>,
    pub draft_ranks: Vec<DraftRank>,
    pub transport: Option<super::execution::PairTransportAdmission>,
    pub selector: Vec<cuteafd_loader_placement::placement::planner::Allocation>,
    pub spark: Option<TargetSpark>,
    pub physical_backings: Vec<Vec<GranularityBacking>>,
    pub target_pinned: Vec<u64>,
    /// Empty only when a requested remote-only prefix needs no RTX package.
    pub resident: Vec<Vec<u64>>,
    pub expert_workspace: Vec<(String, u64)>,
    target_persistent: bool,
    draft_persistent: bool,
}

fn expert_rank_workspace(catalog: &cuteafd_loader_placement::OfficialV41Catalog, manifest: Option<&std::path::Path>,
    rows: usize, tp: usize) -> Result<(Vec<(String, u64)>, bool)> {
    use cuteafd_loader_placement::plan::{fitq_decode::Decode, fitq_prefill::{Request, ROUTED_DECODE_ROWS}};
    let rank = cuteafd_loader_placement::placement::rtx_onboard::exl3_rank_workspace(
        catalog, manifest, rows as u64, tp, Request::Exact, Decode::EXACT)?;
    let persistent = rank.manifests.iter().any(|m| m["mul1_routed_decode"] == true);
    for m in &rank.manifests {
        let capacity = m["capacity"].as_u64().context("ERNIE missing expert capacity")?;
        let decode = capacity <= u64::from(ROUTED_DECODE_ROWS);
        let marker = m.get("mul1_routed_decode").map_or(Some(false), serde_json::Value::as_bool);
        ensure!(marker == Some(persistent && decode)
            && (marker != Some(true) || (m["codebook"] == "mul1" && m["decode_capacity"] == true
                && m["bits"] == serde_json::json!([4, 5]))),
            "ERNIE TP{tp} m{capacity} inconsistent persistent MUL1 decode package");
    }
    Ok((rank.requests, persistent))
}

pub fn prepare_fit(cfg: &Ernie55FlashConfig, input: &cuteafd_loader_plan::plan::PlanInput,
    experts: &ExpertInventory, request: &FitRequest, manifest: Option<&std::path::Path>)
    -> Result<PreparedFit> {
    let checkpoint = input.checkpoint();
    validate_state_slots(request.state_slots)?;
    ensure!(request.state_slots <= request.decode_rows as usize, "ERNIE state slots exceed decode rows");
    request.validate_graph_reserve(cfg, checkpoint.core_view())?;
    request.validate_host_retention()?;
    let gpus = request.gpu_bytes.len();
    let ranks = request.spark_bytes.len();
    let context_split = resolve_attention(Some(request.attention), gpus)? == AttentionPlacement::Context;
    ensure!(matches!(gpus, 1 | 2), "ERNIE 5.5 Flash needs one or two coordinator GPUs, not {gpus}");
    ensure!(ranks <= MAX_SPARKS, "ERNIE 5.5 Flash solver geometry supports at most {MAX_SPARKS} Spark ranks, not {ranks}");
    ensure!(gpus == 2 || ranks > 0,
        "one RTX cannot hold the {:.2} GiB of routed experts; add Spark ranks or a second RTX",
        experts.target_bytes() as f64 / GIB);
    if let Some(samples) = &request.preweight {
        ensure!(samples.len() == gpus, "ERNIE pre-weight rank count");
        for (&cap, &sample) in request.gpu_bytes.iter().zip(samples) { sample.owners(cap)?; }
    }
    let routed = cfg.routed_layers();
    ensure!(ranks != 0 || !matches!(request.onboard, Onboard::Layers(n) if n != routed.len()),
        "ERNIE TP2 requires all {} routed layers on RTX", routed.len());
    ensure!(routed.iter().all(|layer| experts.target.contains_key(layer)) && experts.target.len() == routed.len(),
        "checkpoint routed-expert layers {:?} differ from the configured routed layers {}..{}",
        experts.target.keys().collect::<Vec<_>>(), cfg.first_dense, cfg.layers);

    let active = super::programs::active_programs(cfg, input, request, manifest)?;
    let chain_rows = active.target_prefill.as_ref().map_or(request.stage_rows, |layout| layout.chain_rows(request.decode_rows as usize));
    let weights = coordinator_weights(cfg, checkpoint, gpus, chain_rows, request.attention)?;
    let programs = active.ranks;
    let draft_world = request.draft_world();
    ensure!(draft_world <= gpus, "ERNIE dSpark rank count");
    let whole_outer = gpus == 2 && draft_world == 1;
    ensure!(request.host_cache_enabled == request.host_quota.is_some(), "ERNIE retained host quota facts differ from fit");
    let host_geometry = super::execution::TargetCacheGeometry::host_geometry_with_draft_world(
        cfg, gpus, draft_world, request.formats)?;
    let kv: Vec<KvAdmission> = (0..gpus).map(|gpu| KvAdmission::for_rank(cfg, gpu, gpus, gpu < draft_world, request.formats, context_split)).collect();
    let deferred_ranks = if request.drafter {
        let verify_rows = (request.decode_rows as usize).max(DRAFT_VERIFY_ROWS);
        (0..gpus).map(|rank| deferred_hca_arena_for_rows(rank, cfg.hca_layers().len(), verify_rows)).collect::<Result<Vec<_>>>()?
    } else { Vec::new() };
    let mut devices = Vec::new();
    let mut target_ranks = Vec::with_capacity(gpus);
    let mut draft_ranks = Vec::new();
    let mut draft_persistent = false;
    if request.drafter {
        let catalog = input.expert_catalog()?;
        let exl3 = catalog.exl3().context("ERNIE dSpark needs RTX-resident EXL3 experts")?;
        let (expert_workspace, persistent) = expert_rank_workspace(catalog, manifest, DRAFT_EXPERT_ROWS, draft_world)?;
        draft_persistent = persistent;
        for rank in 0..draft_world {
            let plan = super::projections::WeightPlan::draft_with_outer(cfg, checkpoint, rank, draft_world, exl3, whole_outer)?;
            let tap_rows = draft_tap_rows(request.stage_rows)?;
            let tap_slots = usize::try_from(request.prefill_waves)?;
            let projection_scratch = plan.projection_scratch(tap_rows)?
                .map(|scratch| scratch.packed_bytes()).transpose()?.unwrap_or(0);
            let rings = draft_ring_arena(rank, request.state_slots, request.formats.draft)?;
            ensure!(rings.bytes() as u64 == request.state_slots as u64 * kv[rank].dspark_ring_bytes(), "ERNIE draft ring format differs from admission");
            draft_ranks.push(DraftRank { ranks: draft_world, ring_layout: request.formats.draft, whole_outer, tap_rows, tap_slots, state_slots: request.state_slots, context: draft_context_arena(rank, tap_rows, tap_slots, request.state_slots)?, rings,
                stages: draft_stage_arena(cfg, rank, draft_world)?,
                write_descriptor_pinned: cuteafd_ffi::V41DsparkCache::descriptor_bytes(request.state_slots)?, wave_pinned: wave_pinned(rank), arena: plan.arena, projection_scratch, proposal: proposal_arena(rank, draft_world)?,
                expert_workspace: expert_workspace.clone() });
        }
    }
    let transport = (gpus == 2).then(|| super::execution::PairTransportAdmission::new(
        if request.draft_tp2 { request.stage_rows.max(DRAFT_EXPERT_ROWS) } else {request.stage_rows},
        request.decode_rows as usize, cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics())).transpose()?;
    use cuteafd_loader_placement::{placement::planner::Lifetime, placement::planner::Location, placement::planner::serving::SelectorOwners};
    let selector = request.device_sampling.map(|device_sampling| SelectorOwners {
        location: Location::coordinator(0), capacity: request.decode_rows as usize,
        vocab: cfg.vocab, device_sampling,
    }.allocations("selector.next", Lifetime::RESIDENT)).transpose()?.unwrap_or_default();
    let spark = if ranks == 0 { None } else {
        let executions = super::spark::admit_executions(request.decode_rows, request.stage_rows as u64, request.prefill_waves)?;
        Some(TargetSpark { working: cuteafd_loader_placement::placement::SparkWorkingSet {
            spark_ranks: ranks, prefill_lanes: request.prefill_waves, ..Default::default()
        }, executions })
    };
    let mut physical_backings = Vec::with_capacity(gpus);
    let mut target_pinned = Vec::with_capacity(gpus);
    for gpu in 0..gpus {
        let arch = cuteafd_loader_placement::placement::ArchContext::coordinator(request.gpu_bytes[gpu], None);
        let w = weights[gpu];
        let context = request.program_context()?;
        let mut work = super::execution::WorkspaceAdmission::new(request.stage_rows, request.decode_rows as usize,
            gpu, gpus, context, w.mla_stride, w.projection_scratch, usize::try_from(request.prefill_waves)?, request.state_slots,
            (request.attention == cuteafd_loader_placement::placement::AttentionPlacement::Context).then_some(request.formats.mla),
            request.formats.mla.is_bms())?;
        work.mul1_prefill = active.target_prefill.as_ref().map(|layout| layout.receipts()).transpose()?;
        target_pinned.push(super::execution::ordered_h2d_pinned_bytes(request.stage_rows, context,
            w.mla_stride, gpus, work.ordinary_slots, request.state_slots, request.formats.mla.is_bms(),
            (request.attention == cuteafd_loader_placement::placement::AttentionPlacement::Context)
                .then_some((request.formats.mla, request.decode_rows as usize)))?);
        let ordinary = (work.ordinary as u64).checked_mul(work.ordinary_slots as u64)
            .context("ERNIE ordinary slot extent overflow")?;
        let target_cache = super::execution::TargetCacheGeometry::for_rank(cfg, gpu, gpus,
            1, request.state_slots, request.prefix_mark_slots, gpu < draft_world, request.formats, context_split)?;
        target_ranks.push(TargetRank {
            static_weights: usize::try_from(w.target.checked_add(w.embedding).context("ERNIE target arena extent")?)?,
            context, cache: target_cache, workspace: work,
        });
        let mut items = vec![
            Item::new(Category::Embedding, "embedding", "bf16", w.embedding, Basis::Exact),
            Item::new(Category::Weights, "target core", checkpoint.core_view().name(), w.target, Basis::Exact),
            Item::new(Category::Kv, "HCA SWA-128 rings", "584 B records", request.state_slots as u64 * kv[gpu].swa_ring_bytes(), Basis::Formula),
            Item::new(Category::Kv, "HCA compressor pending planes", "f32", request.state_slots as u64 * kv[gpu].pending_bytes(), Basis::Formula),
            Item::new(Category::Kv, "HCA SWA unit staging", "584 B records", target_cache.swa_stage_bytes(request.stage_rows), Basis::Formula),
            Item::new(Category::Kv, "exact prefix marks", "SWA + both pending planes", target_cache.snapshot_bytes(), Basis::Formula),
            Item::new(Category::Kv, cuteafd_core::KV_BMS_STAGING_OWNER,
                "64 BF16 latent rows per owned MLA layer, state slot and launch page",
                target_cache.bms_staging_bytes()?, Basis::Formula),
            Item::new(Category::Kv, cuteafd_core::KV_BMS_SEAL_LIST_OWNER, "source slot and page per seal",
                target_cache.bms_seal_list_bytes(request.stage_rows)?, Basis::Formula),
            Item::new(Category::Drafter, "dSpark context rings", request.formats.draft.label(), request.state_slots as u64 * kv[gpu].dspark_ring_bytes(), Basis::Formula),
            Item::new(Category::Workspace, "target section workspace", "serialized MLA/HCA/FFN + metadata", work.attention as u64, Basis::Exact),
            Item::new(Category::Workspace, "target phase tables", "plain MLA + target YaRN", work.phases as u64, Basis::Exact),
            Item::new(Category::Workspace, "target selected head rows", "rank-local packed features and logits", work.head as u64, Basis::Exact),
            Item::new(Category::Workspace, "target vocabulary projection", "native head workspace", work.vocabulary_workspace as u64, Basis::Exact),
            Item::new(Category::Workspace, "target ordinary units", "rank-local packed activations per slot", ordinary, Basis::Exact),
            Item::new(Category::Workspace, "target projection scratch", "packed native route planes", work.projection as u64, Basis::Exact),
        ];
        if let Some(prefill) = work.mul1_prefill {
            items.extend(prefill.map(|(name, bytes)| Item::new(Category::Workspace, name, "TP1 target prefill", bytes as u64, Basis::Exact)));
        }
        if let Some(samples) = &request.preweight {
            let (context, modules) = samples[gpu].owners(request.gpu_bytes[gpu])?;
            items.extend([context, modules]);
        } else {
            items.push(Item::new(Category::Runtime, "CUDA context", "", arch.context_bytes, Basis::Calibrated));
            items.push(Item::new(Category::Runtime, "selected program modules",
                "shared selected-program code estimate; startup measures all retained modules",
                programs[gpu].module_bytes(), Basis::Estimated));
        }
        items.extend(coordinator_blas_items(u8::try_from(gpu)?, gpu < draft_world)?);
        if let Some(deferred) = deferred_ranks.get(gpu) {
            items.push(Item::new(Category::Workspace, "deferred HCA verify", "per-layer BF16 KV/gate and accepted metadata",
                deferred.bytes() as u64, Basis::Exact));
        }
        if let Some(draft) = draft_ranks.get(gpu) {
            items.push(Item::new(Category::Drafter, "dSpark weight arena", "packed dense and K4 expert stages",
                draft.arena.bytes() as u64, Basis::Exact));
            if target_cache.marks > 0 {
                items.push(Item::new(Category::Drafter, "dSpark prefix marks", "three physical rings and cursor image",
                    target_cache.marks as u64 * target_cache.draft_mark_bytes(), Basis::Exact));
            }
            items.push(Item::new(Category::Drafter, "dSpark stage workspace", "rank-local HCA, mHC, latent MoE",
                draft.stages.bytes() as u64, Basis::Exact));
            items.push(Item::new(Category::Drafter, "dSpark tap and KV staging", "three target taps per unit slot and three private stage windows",
                draft.context.bytes() as u64, Basis::Exact));
            items.push(Item::new(Category::Drafter, "dSpark proposal head", "packed fixed-wave features, logits and selection",
                draft.proposal.bytes() as u64, Basis::Exact));
            items.push(Item::new(Category::Drafter, "dSpark projection scratch", "SWA-128 tap or proposal",
                draft.projection_scratch as u64, Basis::Exact));
            for (name, bytes) in &draft.expert_workspace {
                items.push(Item::new(Category::Workspace, format!("dSpark EXL3 {name}"),
                    "dedicated draft execution workspace", *bytes, Basis::Exact));
            }
        }
        if let Some(peer) = transport {
            items.push(Item::new(Category::Transport, "target TP2 peer exchange",
                "three receive planes + abortable control", peer.bytes_per_rank() as u64, Basis::Exact));
        }
        if gpu == 0 {
            for owner in selector.iter().filter(|owner| owner.location == Location::coordinator(0)) {
                items.push(Item::new(owner.category, &owner.id, "", owner.bytes, Basis::Exact));
            }
        }
        let mut backings = target_ranks[gpu].physical_backings(request.stage_rows)?;
        if let Some(deferred) = deferred_ranks.get(gpu) {
            backings.push(backing("deferred HCA verify", [deferred.bytes() as u64]));
        }
        if let Some(draft) = draft_ranks.get(gpu) { backings.extend(draft.physical_backings()); }
        if let Some(peer) = transport { backings.extend(pair_backings(peer)); }
        if gpu == 0 {
            backings.extend(selector.iter().filter(|owner| owner.location == Location::coordinator(0) && owner.view.is_none())
                .map(|owner| backing(&owner.id, [owner.bytes])));
        }
        items.push(granularity_item(backing_tail(&backings)?));
        physical_backings.push(backings);
        items.extend(request.graph_item(gpu));
        items.extend(request.reserve.iter().cloned());
        items.retain(|item| item.bytes > 0);
        devices.push(DeviceLayout { kind: DeviceKind::Rtx, index: gpu as u32, capacity_bytes: request.gpu_bytes[gpu],
            worker_budget_bytes: 0, items, kv_tokens: 0 });
    }

    // Routed layers resident on the coordinator(s).
    let include_rtx = ranks == 0 || !matches!(request.onboard, Onboard::Layers(0));
    let (resident, expert_workspace, target_persistent) = if include_rtx {
        let catalog = input.expert_catalog()?;
        ensure!(catalog.routed_experts().geometry()? == cuteafd_core::ExpertGeometry::ERNIE55_FLASH,
            "ERNIE resident expert catalog differs from target geometry");
        let exl3 = catalog.exl3().context("ERNIE resident experts need EXL3")?;
        // Each native layer region ends on a 2 MiB boundary in the rank's
        // packed weight arena. This includes both tiers' vectors and descriptors.
        let resident = routed.iter().map(|&layer| exl3.resident_arena_bytes_all_ranks(
            cuteafd_loader_placement::V41Exl3Layer::Backbone(layer), gpus, false)).collect::<Result<Vec<_>>>()?;
        let (workspace, persistent) = expert_rank_workspace(catalog, manifest, request.stage_rows, gpus)?;
        (resident, workspace, persistent)
    } else { (Vec::new(), Vec::new(), false) };
    Ok(PreparedFit { routed, programs, host_geometry, kv, deferred_ranks, devices,
        target_ranks, draft_ranks, transport, selector, spark, physical_backings,
        target_pinned, resident, expert_workspace, target_persistent, draft_persistent })
}

/// A prepared-but-unselected Spark endpoint must not price a zero-weight
/// worker arena. Zero ranks are legal only without a remote suffix.
fn validate_spark_device_selection(ranks: usize, working: &cuteafd_loader_placement::placement::SparkWorkingSet)
    -> Result<()> {
    ensure!(ranks <= MAX_SPARKS && ranks == working.spark_ranks,
        "ERNIE Spark device layout rank count differs from the selected work");
    if ranks == 0 {
        ensure!(working.spark_layers.is_empty(), "ERNIE local-only layout has remote routed layers");
    } else {
        ensure!(!working.spark_layers.is_empty(),
            "ERNIE Spark device layout requires at least one remote routed layer");
    }
    Ok(())
}

#[test]
fn spark_device_selection_requires_a_remote_suffix_for_positive_ranks() {
    use cuteafd_loader_placement::placement::SparkWorkingSet;
    let mut working = SparkWorkingSet { spark_ranks: 4, ..Default::default() };
    assert!(validate_spark_device_selection(4, &working).unwrap_err().to_string()
        .contains("requires at least one remote routed layer"));
    working.rtx_layers = vec![1, 2];
    assert!(validate_spark_device_selection(4, &working).is_err());
    working.spark_layers = vec![3];
    assert!(validate_spark_device_selection(4, &working).is_ok());
    working.rtx_layers.clear();
    assert!(validate_spark_device_selection(4, &working).is_ok());
    assert!(validate_spark_device_selection(3, &working).is_err());
    working.spark_ranks = 0;
    assert!(validate_spark_device_selection(0, &working).is_err());
    working.spark_layers.clear();
    working.rtx_layers = vec![1, 2, 3];
    assert!(validate_spark_device_selection(0, &working).is_ok());
}

/// Exact worker owners for one legal remote suffix, before shared capacity admission.
pub fn spark_devices(request: &FitRequest, spark: &TargetSpark, regions: &[Vec<u64>]) -> Result<Vec<DeviceLayout>> {
    let ranks = request.spark_bytes.len();
    validate_spark_device_selection(ranks, &spark.working)?;
    ensure!(regions.len() == spark.working.spark_layers.len() && regions.iter().all(|layer| layer.len() == ranks),
        "ERNIE Spark arena region dimensions differ from the requested suffix and worker count");
    let mut devices = Vec::new();
    for rank in 0..ranks {
        let mut device = DeviceLayout { kind: DeviceKind::Spark, index: rank as u32,
            capacity_bytes: request.spark_bytes[rank], worker_budget_bytes: request.spark_bytes[rank],
            kv_tokens: 0, items: Vec::new() };
        let sizes = regions.iter().map(|layer| usize::try_from(layer[rank])).collect::<Result<Vec<_>, _>>()?;
        let bytes = cuteafd_loader_placement::serving_capacity::PackedWeightRegions::new(sizes)?.bytes;
        device.items.push(Item::new(Category::Experts, format!("routed experts TP{ranks} rank {rank}"),
            "exl3-k45-mul1", u64::try_from(bytes)?, Basis::Exact));
        cuteafd_loader_plan::plan::layout::charge_spark_io(&mut device, &spark.working,
            cuteafd_core::ExpertGeometry::ERNIE55_FLASH, spark.executions.capacity(), true,
            cuteafd_loader_plan::plan::layout::spark_ring_geometry(1), 0)?;
        // The retained typed execution owners include worker input, route and output
        // buffers. The independent host exchange, rings and prefixes remain charged.
        retire_legacy_intake(&mut device.items)?;
        super::spark::charge_worker(&mut device, &spark.executions, ranks)?;
        // The shared finalizer is idempotent: include the calibrated
        // process/driver arena owner in the allocating fit, not just the
        // plan report emitted after the solver returns.
        cuteafd_core::memory_layout::charge_spark_runtime(&mut device)
            .context("ERNIE Spark arena reserve overflow")?;
        device.items.retain(|item| item.bytes > 0);
        devices.push(device);
    }
    Ok(devices)
}

fn solve_inner(cfg: &Ernie55FlashConfig, input: &cuteafd_loader_plan::plan::PlanInput, experts: &ExpertInventory, request: &FitRequest,
    manifest: Option<&std::path::Path>)
    -> Result<Fit> {
    let checkpoint = input.checkpoint();
    let gpus = request.gpu_bytes.len();
    let ranks = request.spark_bytes.len();
    let prepared = prepare_fit(cfg, input, experts, request, manifest)?;
    let decision = crate::placement::families::ernie55_flash::admit(cfg, input, request, &prepared)?;
    let PreparedFit { routed, programs, host_geometry, kv, deferred_ranks,
        mut devices, mut target_ranks, draft_ranks, transport, selector, mut spark,
        mut physical_backings, target_pinned, resident, expert_workspace, target_persistent, draft_persistent, .. } = prepared;
    let onboarded = decision.onboarded;
    let pool_tokens = decision.solved.pool_tokens;
    let expert_tail = independent_tail(expert_workspace.iter().map(|(_, bytes)| *bytes))?;
    use cuteafd_loader_placement::placement::planner::Location;
    if let Some(spark) = &mut spark {
        let (local, remote) = routed.split_at(onboarded);
        spark.working.rtx_layers.extend_from_slice(local);
        spark.working.spark_layers.extend_from_slice(remote);
        let (bytes, tail) = decision.link;
        if tail > 0 { devices[0].items.push(granularity_item(tail)); }
        devices[0].items.push(Item::new(Category::Transport, "target SparkLink", "probed receive candidates", bytes, Basis::Formula));
    }
    let mut resident_experts = Vec::new();
    if onboarded > 0 {
        for (gpu, device) in devices.iter_mut().enumerate() {
            let weights = resident[..onboarded].iter().map(|bytes| bytes[gpu]).sum::<u64>();
            resident_experts.push(ResidentExpertRank {
                rank: gpu, ranks: gpus, rows: request.stage_rows, layers: routed[..onboarded].to_vec(),
                weights, workspace: expert_workspace.clone(),
            });
            // Native resident arena is already aligned; record it once, not each layer.
            physical_backings[gpu].push(backing("target routed expert arena", [weights]));
            physical_backings[gpu].extend(expert_workspace.iter().map(|(name, bytes)| backing(format!("target EXL3 {name}"), [*bytes])));
            if expert_tail > 0 { device.items.push(granularity_item(expert_tail)); }
            device.items.push(Item::new(Category::Experts, format!("routed experts ({onboarded} layers{})",
                if gpus == 2 { ", TP2" } else { "" }), "EXL3 K4 MUL1 weight arena", weights, Basis::Exact));
            for (name, bytes) in &expert_workspace {
                device.items.push(Item::new(Category::Workspace, format!("target EXL3 {name}"),
                    "resident native BF16 input / FP32 sum", *bytes, Basis::Exact));
            }
        }
    }
    for (gpu, device) in devices.iter_mut().enumerate() {
        target_ranks[gpu].cache.pages = usize::try_from(pool_tokens / UNIT_TOKENS)?;
        let k = &kv[gpu];
        physical_backings[gpu].extend(pool_backings(k, pool_tokens));
        let mapping = request.host_mapping_bytes(host_geometry, request.pool.context.served(pool_tokens), gpu)?;
        if mapping > 0 {
            let quota = request.host_quota.context("missing retained host quota")?;
            let extent = quota.payload(host_geometry, request.pool.context.served(pool_tokens))?;
            let (source, basis) = if request.host_mapping.measured(extent).is_some() {
                ("measured CUDA mapping of retained prefix slabs", Basis::Exact)
            } else if request.host_mapping.discover {
                ("candidate retained prefix mapping before final staging", Basis::Estimated)
            } else { ("SM120 Portable|Mapped retained-prefix slab chunks", Basis::Calibrated) };
            device.items.push(Item::new(Category::Runtime, "retained host mapping page tables", source, mapping, basis));
        }
        let tail = pool_tail(k, pool_tokens)?;
        if tail > 0 { device.items.push(granularity_item(tail)); }
        device.items.push(Item::new(Category::Kv, "MLA-DSA records", request.formats.mla.label(), k.mla_bytes(pool_tokens), Basis::Formula));
        device.items.push(Item::new(Category::Kv, "DSA indexer keys", "fp8 132 B", k.indexer_bytes(pool_tokens), Basis::Formula));
        device.items.push(Item::new(Category::Kv, "HCA compressed pages", "1,728 B / 256 tokens", k.hca_bytes(pool_tokens), Basis::Formula));
        let tail = device.items.iter().filter(|item| item.group == cuteafd_loader_placement::placement::planner::ALLOCATION_GRANULARITY_GROUP)
            .map(|item| item.bytes).sum::<u64>();
        device.items.retain(|item| item.bytes > 0 && item.group != cuteafd_loader_placement::placement::planner::ALLOCATION_GRANULARITY_GROUP);
        if tail > 0 { device.items.push(granularity_item(tail)); }
        if ranks == 0 {
            use cuteafd_loader_placement::placement::planner::{allocation_granularity_forecast, independent_request, SUB_MIB_POOL_GROUP};
            // Recompute from the final physical inventory, including KV at the
            // selected page count. The planner/executor equality below checks both.
            let small = physical_backings[gpu].iter().flat_map(|owner| owner.requests.iter().copied())
                .filter(|&bytes| !independent_request(bytes)).collect::<Vec<_>>();
            let pooled = allocation_granularity_forecast(&small)?;
            if pooled > 0 {
                device.items.push(Item::new(Category::Runtime, format!("{SUB_MIB_POOL_GROUP}/gpu{gpu}"),
                    "SM120 shared cudaMalloc blocks", pooled, Basis::Calibrated));
            }
        }
        device.kv_tokens = pool_tokens;
    }

    devices.extend(decision.spark_devices);
    // Every executor row must be covered exactly once by the selected contract.
    for (budget, device) in decision.solved.budgets.iter().zip(&devices) {
        let growth = decision.solved.phases.iter().find(|phase| phase.budget == budget.id
            && phase.phase == cuteafd_loader_placement::placement::planner::Phase::Growth).context("ERNIE missing growth budget")?;
        let charged = device.capacity_bytes.checked_sub(growth.available)
            .and_then(|n| n.checked_add(growth.owned)).and_then(|n| n.checked_add(growth.opaque))
            .context("ERNIE physical owner total overflow")?;
        ensure!(charged == device.used_bytes() && charged <= device.capacity_bytes,
            "ERNIE {} shared planner charges {charged}, executor charges {} of {}",
            budget.id, device.used_bytes(), device.capacity_bytes);
    }
    let mut notes = vec![format!(
        "ERNIE 5.5 Flash {}: {} GPU{} + {ranks} Spark{}; pool {pool_tokens} tokens ({} MLA_KV, HCA fixed, DRAFT_KV {}); \
         {onboarded} of {} routed layers on RTX; per-slot state charged for {} slots",
        checkpoint.core_view(), gpus, if gpus == 1 { "" } else { "s" }, if ranks == 1 { "" } else { "s" },
        request.formats.mla.label(), request.formats.draft.label(), routed.len(), request.state_slots)];
    if gpus == 2 {
        let mla = if request.attention == AttentionPlacement::Context { "MLA-DSA records and indexer keys partitioned by 256-token page parity" }
            else { "MLA-DSA records and indexer keys owned per layer (3 per GPU)" };
        notes.push(format!("attention {}: {mla}; HCA heads split with replicated compressed pages, SWA rings and pending planes", request.attention));
    }
    for device in &devices {
        notes.push(format!("{}: {:.2} GiB of {:.2} GiB", device.name(), device.used_bytes() as f64 / GIB,
            device.capacity_bytes as f64 / GIB));
    }
    let mut spark_pinned = Vec::new();
    if let Some(spark) = &spark {
        let link = spark.link()?;
        let maximum = link.envelope().get(&Location::PINNED).context("missing ERNIE pinned link envelope")?;
        for candidate in link.candidates() {
            let owners = candidate.owners.iter().filter(|owner| owner.location == Location::PINNED && owner.view.is_none());
            if owners.clone().map(|a| a.bytes).sum::<u64>() == *maximum {
                spark_pinned.extend(owners.cloned());
                break;
            }
        }
        ensure!(!spark_pinned.is_empty(), "missing ERNIE pinned candidate");
    }
    ensure!(host_geometry == super::execution::TargetCacheGeometry::host_geometry_for_ranks(
        &target_ranks.iter().map(|rank| rank.cache).collect::<Vec<_>>())?, "ERNIE retained host geometry changed");
    let served_context = request.pool.context.served(pool_tokens);
    let host_cache_bytes = request.host_quota.map(|quota| quota.bytes(host_geometry, served_context))
        .transpose()?.unwrap_or(0);
    let host_cache_enabled = request.host_cache_enabled && host_cache_bytes > 0;
    let measured_host_mapping = if host_cache_bytes == 0 { None } else {
        request.host_mapping.measured(whole_chunk_payload(host_geometry, host_cache_bytes)?).cloned()
    };
    let mut decode_warnings = Vec::new();
    for (owner, tp, active) in [("target", gpus, target_persistent && onboarded > 0),
        ("dspark", draft_ranks.len(), draft_persistent)] {
        if active {
            let warning = cuteafd_core::unqualified_work::UnqualifiedWorkWarning::new(
                "mul1_persistent_decode_rtx", "ernie55_flash",
                format!("owner={owner} tp={tp} sparks={ranks} onboarded={onboarded} decode_rows={}", request.decode_rows),
                "Persistent MUL1 routed decode has not passed end-to-end serving qualification");
            notes.push(warning.format());
            decode_warnings.push(warning);
        }
    }
    Ok(Fit { decode_warnings, measured_host_mapping, graph_reserve: request.graph_reserve.clone(), host_cache_enabled, host_cache_bytes, host_geometry, served_context, target_pinned,
        spark, spark_pinned, selector, programs, target_ranks, draft_ranks, deferred_ranks, transport, resident_experts, devices, physical_backings, pool_tokens, onboarded, notes })
}

#[test]
fn retained_host_mapping_counts_only_allocated_chunks() -> Result<()> {
    let geometry = cuteafd_core::prefix::HostCacheGeometry { unit_rows: 256, page_bytes: 1 << 20,
        mark_bytes: 1 << 20, draft_bytes: 0, draft_page_bytes: 0 };
    let q = HostQuota { explicit: Some((32 << 30) + 123), host_total: 0, concurrency: 16 };
    assert_eq!(q.mapping_bytes(geometry, 131072)?, 64 << 20);
    let small = HostQuota { explicit: Some((512 << 20) + 1), ..q };
    assert_eq!(small.mapping_bytes(geometry, 131072)?, 2 << 20);
    let too_small = HostQuota { explicit: Some((128 << 20) + 1), ..q };
    assert!(too_small.mapping_bytes(geometry, 131072).is_err());
    // Auto on a small host (25% cap 256 MiB < 512 MiB min) cleanly disables the host tier.
    let small_auto = HostQuota { explicit: None, host_total: 1 << 30, concurrency: 16 };
    assert_eq!(small_auto.payload(geometry, 131072)?, 0);
    assert_eq!(small_auto.mapping_bytes(geometry, 131072)?, 0);
    assert_eq!(independent_tail([1 << 20, (1 << 20) + 1, 2 << 20])?, (1 << 20) - 1);
    Ok(())
}

#[test]
fn prefill_is_three_waves_with_sparks_and_draft_taps_are_per_slot() -> Result<()> {
    use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides, serving_capacity::prefill_waves::PrefillError, serving_capacity::prefill_waves::DEPTH, serving_capacity::prefill_waves::MAX_WAVES};
    for drafter in [false, true] {
        // Min: the shared fixed depth over the standard reserve, drafter or not.
        let min = serving_prefill_limits(drafter, 2);
        let shape = prefill_shape(2, min, Default::default())?;
        assert_eq!((shape.waves, shape.unit_rows, shape.span_rows), (DEPTH, 2752, 3 * 2752));
        // A fit-capped reserve is cut in three as for every Spark family.
        let capped = prefill_shape(2, min, PrefillOverrides { reserve_rows: Some(3264), ..Default::default() })?;
        assert_eq!((capped.waves, capped.unit_rows), (3, 1088));
        // Measurement arms pin either side: equal width at one wave against three.
        for (waves, rows) in [(1, 2752), (3, 2752), (1, 128), (3, 128), (2, 4096), (4, 2048), (1, 4096)] {
            let pinned = prefill_shape(2, min, PrefillOverrides { unit_rows: Some(rows), waves: Some(waves), ..Default::default() })?;
            assert_eq!((pinned.waves, pinned.unit_rows, pinned.span_rows), (waves, rows, waves * rows));
        }
        for (waves, rows) in [(3, 4096), (4, 2752), (MAX_WAVES + 1, 64), (3, 96)] {
            assert!(matches!(prefill_shape(2, min, PrefillOverrides { unit_rows: Some(rows), waves: Some(waves), ..Default::default() }),
                Err(PrefillError::InvalidShape { .. } | PrefillError::ExecutorCapacity { .. } | PrefillError::ReserveExceeded { .. })),
                "{waves}x{rows}");
        }
        // Max: one serialized unit (the shared depth without Sparks), no second wave.
        let max = serving_prefill_limits(drafter, 0);
        let shape = prefill_shape(0, max, Default::default())?;
        assert_eq!((shape.waves, shape.unit_rows, shape.span_rows),
            if drafter { (1, TP2_DRAFT_UNIT_ROWS as u64, TP2_DRAFT_UNIT_ROWS as u64) } else { (1, 4096, 4096) });
        assert!(prefill_shape(0, max, PrefillOverrides { waves: Some(2), ..Default::default() }).is_err());
        for rows in [64, 128, 256, 512, 1024, 2048, 2752, 4096] {
            let pinned = prefill_shape(0, max, PrefillOverrides { unit_rows: Some(rows), ..Default::default() })?;
            assert_eq!((pinned.waves, pinned.unit_rows, pinned.span_rows), (1, rows, rows));
        }
        for rows in [96, 4160, 8192] {
            assert!(matches!(prefill_shape(0, max, PrefillOverrides { unit_rows: Some(rows), ..Default::default() }),
                Err(PrefillError::InvalidShape { .. } | PrefillError::ExecutorCapacity { .. })), "{rows}");
        }
    }
    // Taps cover the whole admitted unit, at least one SWA-128 window, once per slot.
    for (stage, taps) in [(64, 128), (128, 128), (512, 512), (2752, 2752), (4096, 4096)] {
        assert_eq!(draft_tap_rows(stage)?, taps);
        for slots in 1..=MAX_WAVES as usize {
            let arena = draft_context_arena(0, taps, slots, 64)?;
            for slot in 0..slots {
                assert_eq!(arena.view(&format!("positions.{slot}")).unwrap().bytes(), taps * 4);
                assert_eq!(arena.view(&format!("taps.{slot}")).unwrap().bytes(), taps * 3 * 4096 * 2);
            }
            assert!(arena.view(&format!("taps.{slots}")).is_none() && arena.view("taps").is_none());
            // Projection and KV staging serve the ordered commit only: one copy.
            for stage in 0..3 {
                assert_eq!(arena.view(&format!("kv.{stage}")).unwrap().bytes(), taps * 512 * 2);
            }
            assert_eq!(arena.view("projection").unwrap().bytes(), taps * 4096 * 2);
        }
        let per_slot = (taps * (3 * 4096 * 2 + 4)) as u64;
        let (one, three) = (draft_context_arena(0, taps, 1, 64)?.bytes() as u64, draft_context_arena(0, taps, 3, 64)?.bytes() as u64);
        // Two more slots, up to arena alignment of each added plane.
        assert!(three >= one + 2 * per_slot && three < one + 2 * per_slot + (4 << 21), "{taps}: {one} {three}");
    }
    assert!(draft_context_arena(0, 2048, 1, 64)?.bytes() > draft_context_arena(0, 128, 1, 64)?.bytes() * 15);
    for bad in [0, 96, 4160] { assert!(draft_tap_rows(bad).is_err(), "{bad}"); }
    for bad in [64, 160, 4160] { assert!(draft_context_arena(0, bad, 1, 64).is_err(), "{bad}"); }
    for bad in [0, MAX_WAVES as usize + 1] { assert!(draft_context_arena(0, 128, bad, 64).is_err(), "{bad}"); }
    Ok(())
}

#[test]
fn staged_host_mapping_resolves_rank_local_charge_at_the_selected_extent() -> Result<()> {
    const CHUNK: u64 = 256 << 20;
    const TABLE: u64 = 2 << 20;
    let mut mapping = HostMapping::for_staging();
    assert_eq!(mapping.bytes(CHUNK, 0, CHUNK / 512)?, CHUNK / 512);
    // Both outcomes occurred with 128 chunks in the Ready receipts.
    mapping.record(128 * CHUNK, vec![32 * TABLE, 33 * TABLE])?;
    for (rank, expected) in [32 * TABLE, 33 * TABLE].into_iter().enumerate() {
        assert_eq!(mapping.bytes(128 * CHUNK, rank, 128 * CHUNK / 512)?, expected);
    }
    mapping.record(108 * CHUNK, vec![28 * TABLE, 28 * TABLE])?;
    assert_eq!(mapping.bytes(108 * CHUNK, 1, 27 * TABLE)?, 28 * TABLE);
    assert!(mapping.measured(108 * CHUNK).is_none());
    mapping.hold(108 * CHUNK)?;
    assert_eq!(mapping.measured(108 * CHUNK), Some(&vec![28 * TABLE, 28 * TABLE]));
    assert_eq!(mapping.bytes(129 * CHUNK, 1, 0)?, 33 * TABLE);
    assert!(mapping.hold(129 * CHUNK).is_err());
    assert!(mapping.measured(129 * CHUNK).is_none());
    let recorded = mapping.observations.clone();
    assert!(mapping.record(109 * CHUNK, vec![0]).is_err());
    assert_eq!(mapping.observations, recorded);
    assert_eq!(mapping.bytes(128 * CHUNK, 1, 32 * TABLE)?, 33 * TABLE);
    mapping.record(128 * CHUNK, vec![20 * TABLE, 20 * TABLE])?;
    assert_eq!(mapping.bytes(108 * CHUNK, 1, 27 * TABLE)?, 28 * TABLE);
    assert_eq!(mapping.bytes(CHUNK, 0, CHUNK / 512)?, CHUNK / 512);
    mapping.record(CHUNK, vec![0, TABLE])?;
    assert_eq!(mapping.bytes(CHUNK, 0, CHUNK / 512)?, 0);
    assert!(mapping.bytes(CHUNK, 2, CHUNK / 512).is_err());
    Ok(())
}

#[test]
fn measured_preweight_replaces_not_duplicates_context_and_modules() -> Result<()> {
    // Deterministic ownership arithmetic only, not a hardware measurement.
    let sample = Preweight { total: 100, free: 70, modules: 12 };
    let (context, modules) = sample.owners(90)?;
    assert_eq!((context.bytes, modules.bytes), (18, 12));
    assert_eq!(context.bytes + modules.bytes, sample.total - sample.free);
    assert!(sample.owners(101).is_err());
    assert!(sample.owners(29).is_err());
    assert!(Preweight { total: 100, free: 101, modules: 0 }.owners(100).is_err());
    assert!(Preweight { modules: 31, ..sample }.owners(100).is_err());
    Ok(())
}

/// Max (2 RTX + 0 Sparks) retains as many frontiers as min under the same
/// mark budget: each rank holds a full mark replica, so the budget counts one.
/// Counting both replicas gave 25 slots (the 2 GiB default), below the
/// 2 x 16 + 2 lane floor, and a 16-wide wave of prompt and turn captures
/// evicted the shared prefix it had just restored.
#[test]
fn two_rank_marks_keep_one_rank_retention_within_the_budget() -> Result<()> {
    use super::execution::TargetCacheGeometry;
    let cfg = Ernie55FlashConfig::from_hf(&crate::families::ernie55_flash::tests::published())?;
    let min = FitRequest {
        target_prefill: None,
        resident_weight_limit: cuteafd_loader_placement::placement::ResidentWeights(u64::MAX),
        gpu_bytes: vec![100 << 30], spark_bytes: vec![120 << 30; 2],
        drafter: true, draft_tp2: false, attention: AttentionPlacement::Layers, formats: KvFormats::DEFAULT,
        pool: cuteafd_loader_placement::placement::PoolFacts::new(cfg.max_position, None, UNIT_TOKENS),
        onboard: Onboard::Auto, decode_rows: 64, state_slots: 16, device_sampling: None,
        prefill_waves: 1, stage_rows: 128, prefix_mark_slots: 0, host_cache_enabled: false, host_quota: None, reserve: vec![], host_mapping: Default::default(),
        preweight: None, graph_reserve: vec![],
    };
    let max = FitRequest { gpu_bytes: vec![100 << 30; 2], spark_bytes: vec![], draft_tp2: true, ..min.clone() };
    let one = TargetCacheGeometry::budget_mark_bytes(&cfg, 1, true, KvFormats::DEFAULT);
    assert_eq!(TargetCacheGeometry::budget_mark_bytes(&cfg, 2, true, KvFormats::DEFAULT), one);
    assert_eq!(TargetCacheGeometry::total_mark_bytes(&cfg, 2, true, KvFormats::DEFAULT), 2 * one);
    for budget in [2u64 << 30, 768 << 20, 64 << 20] {
        let opts = EagerServing { concurrency: 16, prefix_entries: 20, prefix_mark_budget: budget,
            explicit_mark_slots: None, host_cache_enabled: false, decode_graphs: false, device_sampling: true };
        let (min, max) = (min.clone().for_eager_serving(&cfg, CoreView::Original, opts)?,
            max.clone().for_eager_serving(&cfg, CoreView::Original, opts)?);
        assert_eq!(max.prefix_mark_slots, min.prefix_mark_slots, "budget {budget}");
        // Still bounded: each device's arena of its own replica fits the budget.
        assert!(max.prefix_mark_slots as u64 * one <= budget, "budget {budget}");
        if budget == 2 << 30 {
            // Both prompt and turn banks of 20 plus two, above the 2 x 16 + 2 lane floor.
            assert_eq!(max.prefix_mark_slots, 42);
        } else {
            assert_eq!(max.prefix_mark_slots as u64, budget / one);
        }
    }
    Ok(())
}

#[test]
fn eager_serving_refuses_unowned_or_mismatched_settings() -> Result<()> {
    let cfg = Ernie55FlashConfig::from_hf(&crate::families::ernie55_flash::tests::published())?;
    let request = FitRequest {
        target_prefill: None,
        resident_weight_limit: cuteafd_loader_placement::placement::ResidentWeights(u64::MAX),
        gpu_bytes: vec![100 << 30], spark_bytes: vec![120 << 30; 2],
        drafter: true, draft_tp2: false, attention: AttentionPlacement::Layers, formats: KvFormats::DEFAULT,
        pool: cuteafd_loader_placement::placement::PoolFacts::new(cfg.max_position, None, UNIT_TOKENS),
        onboard: Onboard::Auto, decode_rows: 64, state_slots: 16, device_sampling: None,
        prefill_waves: 1, stage_rows: 128, prefix_mark_slots: 0, host_cache_enabled: false, host_quota: None, reserve: vec![], host_mapping: Default::default(),
        preweight: None, graph_reserve: vec![],
    };
    let opts = EagerServing { concurrency: 16, prefix_entries: 20, prefix_mark_budget: 2 << 30,
        explicit_mark_slots: None, host_cache_enabled: false, decode_graphs: false, device_sampling: true };
    let admitted = request.clone().for_eager_serving(&cfg, CoreView::Original, opts)?;
    assert_eq!(admitted.device_sampling, Some(true));
    assert!(admitted.prefix_mark_slots > 0);
    for wrong in [
        EagerServing { decode_graphs: true, ..opts },
        EagerServing { device_sampling: false, ..opts },
        EagerServing { concurrency: 0, ..opts },
        EagerServing { concurrency: 65, ..opts },
        EagerServing { explicit_mark_slots: Some(999), ..opts },
    ] {
        assert!(request.clone().for_eager_serving(&cfg, CoreView::Original, wrong).is_err());
    }
    for wrong in [
        FitRequest { state_slots: 64, ..request.clone() },
        FitRequest { spark_bytes: vec![], ..request.clone() },
        FitRequest { gpu_bytes: vec![100 << 30; 3], ..request.clone() },
        FitRequest { prefill_waves: 0, ..request.clone() },
        FitRequest { prefill_waves: 5, ..request.clone() },
        // Three 4096-row units exceed the shared live-slot reserve.
        FitRequest { prefill_waves: 3, stage_rows: 4096, ..request.clone() },
        // Without Sparks the executor holds one unit.
        FitRequest { gpu_bytes: vec![100 << 30; 2], spark_bytes: vec![], prefill_waves: 2, ..request.clone() },
        FitRequest { stage_rows: 32, ..request.clone() },
        FitRequest { stage_rows: 1000, ..request.clone() },
        FitRequest { stage_rows: 4160, ..request.clone() },
    ] {
        assert!(wrong.for_eager_serving(&cfg, CoreView::Original, opts).is_err());
    }
    for rows in [256, 512, 1024, 2048, 2752, 4096] {
        let wide = FitRequest { stage_rows: rows, ..request.clone() }.for_eager_serving(&cfg, CoreView::Original, opts)?;
        assert_eq!(wide.stage_rows, rows);
    }
    // Min admits the planned waves: the shared depth and the measurement pins.
    for (waves, rows) in [(3, 2752), (3, 128), (2, 4096), (4, 2048)] {
        let waved = FitRequest { prefill_waves: waves, stage_rows: rows, ..request.clone() }
            .for_eager_serving(&cfg, CoreView::Original, opts)?;
        assert_eq!((waved.prefill_waves, waved.stage_rows), (waves, rows));
    }
    assert!(request.clone().record_preweight(vec![]).is_err());

    // The first rank has fewer allocatable bytes than its initial device cap.
    // The second rank retains its lower explicit cap and its own module sample.
    let samples = vec![
        Preweight { total: 101_396_774_912, free: 100_697_767_936, modules: 92_274_688 },
        Preweight { total: 101_393_629_184, free: 100_686_233_600, modules: 92_274_688 },
    ];
    let observed = FitRequest { gpu_bytes: vec![100 << 30, 90 << 30], ..request.clone() }
        .record_preweight(samples.clone())?;
    assert_eq!(observed.gpu_bytes, vec![samples[0].total, 90 << 30]);
    for (&sample, &capacity) in samples.iter().zip(&observed.gpu_bytes) {
        let (context, modules) = sample.owners(capacity)?;
        assert_eq!(context.bytes + modules.bytes, sample.total - sample.free);
    }

    // Both exact serving topologies use one rank-local reserve owner; graph
    // reserve resolves through working-set census or family envelope fallback,
    // without requiring environment mutation or live host state.
    use cuteafd_loader_placement::{placement::graph_reserve::GraphFamily, placement::graph_reserve::envelope_bytes, placement::graph_reserve::resolve, placement::graph_reserve::resolve_envelope};
    let graph_opts = EagerServing { decode_graphs: true, ..opts };
    for (gpus, sparks) in [(1, 2), (2, 0)] {
        let policies = (0..gpus).map(|rank|
            resolve(Some("gpu0=67108864,gpu1=100663296"), rank, false, 0, 0))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut graph = FitRequest { target_prefill: None, gpu_bytes: vec![100 << 30; gpus], spark_bytes: vec![120 << 30; sparks],
            graph_reserve: policies.clone(), onboard: Onboard::Layers(if gpus == 1 { 19 } else { 42 }), draft_tp2: gpus == 2,
            ..request.clone() };
        graph.pool.requested = Some(2 << 20);
        let result = graph.clone().for_eager_serving(&cfg, CoreView::Original, graph_opts)?;
        assert_eq!(result.graph_reserve, policies);
        let owner = result.graph_item(0).unwrap();
        assert_eq!(owner.bytes, 64 << 20);
        assert_eq!(owner.group, cuteafd_loader_placement::placement::inventory::GRAPH_GROWTH);
        assert_eq!(owner.lifetime, cuteafd_core::memory_layout::ItemLifetime::PostReadyReserve);
        if gpus == 2 {
            assert_eq!(result.graph_item(1).unwrap().bytes, 96 << 20);
        }
        assert!(result.graph_item(gpus).is_none());
        assert!(graph.clone().for_eager_serving(&cfg, CoreView::Original, opts).is_err());
        // Graphs hold no mark pointers: an explicit total admits retained host
        // with its two staging marks and the same graph owner.
        let both = graph.clone().for_eager_serving(&cfg, CoreView::Original, EagerServing {
            host_cache_enabled: true, ..graph_opts })?;
        assert!(both.host_cache_enabled && both.graph_reserve == policies);
        assert_eq!(both.prefix_mark_slots as u64, cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS);
        assert_eq!(both.graph_item(0), result.graph_item(0));
        FitRequest { host_cache_enabled: true, prefix_mark_slots: 2, ..graph.clone() }.validate_host_retention()?;
        assert!(FitRequest { host_cache_enabled: true, prefix_mark_slots: 3, ..graph.clone() }
            .validate_host_retention().is_err());
        // Explicit user-total and unmeasured envelope reserves both allow Onboard::Auto and auto pool.
        let auto_user = FitRequest {
            onboard: Onboard::Auto,
            pool: cuteafd_loader_placement::placement::PoolFacts::new(cfg.max_position, None, UNIT_TOKENS),
            ..graph.clone()
        }.for_eager_serving(&cfg, CoreView::Original, graph_opts)?;
        assert!(matches!(auto_user.onboard, Onboard::Auto));
        let envelope = FitRequest {
            onboard: Onboard::Auto,
            pool: cuteafd_loader_placement::placement::PoolFacts::new(cfg.max_position, None, UNIT_TOKENS),
            graph_reserve: (0..gpus)
                .map(|rank| resolve_envelope(None, None, None, rank, envelope_bytes(GraphFamily::Ernie55Flash, gpus, rank)))
                .collect::<std::result::Result<_, _>>()?,
            ..graph.clone()
        };
        for view in [CoreView::Original, CoreView::K6Compact, CoreView::Fp8Compact] {
            let admitted = envelope.clone().for_eager_serving(&cfg, view, graph_opts)?;
            assert_eq!(admitted.graph_item(0).unwrap().bytes, if gpus == 1 { 188 << 20 } else { 282 << 20 });
        }
        // Cap-only and extra+cap envelope overrides admit cleanly, while tampered bytes/extra fail closed.
        let base_env_mib = if gpus == 1 { 188 } else { 282 };
        let cap_only = FitRequest {
            graph_reserve: (0..gpus)
                .map(|rank| resolve_envelope(None, None, Some("67108864"), rank, envelope_bytes(GraphFamily::Ernie55Flash, gpus, rank)))
                .collect::<std::result::Result<_, _>>()?,
            ..envelope.clone()
        };
        let admitted_cap_only = cap_only.for_eager_serving(&cfg, CoreView::Original, graph_opts)?;
        assert_eq!(admitted_cap_only.graph_item(0).unwrap().bytes, base_env_mib << 20);
        let extra_and_cap = FitRequest {
            graph_reserve: (0..gpus)
                .map(|rank| resolve_envelope(None, Some("134217728"), Some("67108864"), rank, envelope_bytes(GraphFamily::Ernie55Flash, gpus, rank)))
                .collect::<std::result::Result<_, _>>()?,
            ..envelope.clone()
        };
        let admitted_capped = extra_and_cap.clone().for_eager_serving(&cfg, CoreView::Original, graph_opts)?;
        assert_eq!(admitted_capped.graph_item(0).unwrap().bytes, (base_env_mib + 64) << 20);
        let mut tampered_bytes = extra_and_cap.clone();
        tampered_bytes.graph_reserve[0].bytes += 64 << 20;
        assert!(tampered_bytes.for_eager_serving(&cfg, CoreView::Original, graph_opts).is_err());
        let mut tampered_effective = extra_and_cap;
        tampered_effective.graph_reserve[0].effective_extra_bytes = 128 << 20;
        tampered_effective.graph_reserve[0].bytes = tampered_effective.graph_reserve[0].base_bytes + (128 << 20);
        assert!(tampered_effective.for_eager_serving(&cfg, CoreView::Original, graph_opts).is_err());
        // Unmeasured MLA KV (including the i8 default), non-64 decode rows, and no-drafter admit with envelope + auto fit.
        for format in ["bf16", "i8", "i8:i8", "i4", "i4:i8"] {
            let unmeasured = FitRequest {
                formats: KvFormats { mla: format.parse()?, ..KvFormats::DEFAULT },
                ..envelope.clone()
            };
            assert!(unmeasured.for_eager_serving(&cfg, CoreView::K8Compact, graph_opts).is_ok(), "{format}");
        }
        for unmeasured in [
            FitRequest { decode_rows: 32, ..envelope.clone() },
            FitRequest { drafter: false, draft_tp2: false, ..envelope.clone() },
        ] {
            assert!(unmeasured.for_eager_serving(&cfg, CoreView::K8Compact, graph_opts).is_ok());
        }
        assert!(envelope.clone().for_eager_serving(&cfg, CoreView::K8Compact, graph_opts).is_ok());
        let stock_graph_opts = EagerServing { concurrency: 64, ..graph_opts };
        assert!(FitRequest { state_slots: 64, ..envelope.clone() }
            .for_eager_serving(&cfg, CoreView::K8Compact, stock_graph_opts).is_ok());
        let fp8 = KvFormats { mla: cuteafd_core::MlaKvLayout::Fp8, ..KvFormats::DEFAULT };
        // A measured FP8 shape must not substitute the unmeasured envelope.
        assert!(FitRequest { state_slots: 64, formats: fp8, ..envelope.clone() }
            .for_eager_serving(&cfg, CoreView::K8Compact, stock_graph_opts).is_err());
        for bad in [vec![], vec![resolve(None, 0, false, 64 << 20, 0)?; gpus],
            vec![resolve(Some("0"), 0, false, 0, 0)?; gpus],
            vec![resolve(Some("1048576"), 0, false, 0, 0)?; gpus],
            vec![resolve(Some("67108864"), 0, false, 0, 0)?; gpus + 1]] {
            assert!(FitRequest { graph_reserve: bad, ..graph.clone() }.for_eager_serving(&cfg, CoreView::Original, graph_opts).is_err());
        }
        // Measured K8/FP8 exact census permits auto placement, but the same
        // working-set policy object cannot be attached to an unmeasured core or row geometry.
        let graph = FitRequest { state_slots: 64, formats: fp8, ..graph };
        let layout = graph.graph_layout(&cfg, CoreView::K8Compact);
        let graph_opts = EagerServing { concurrency: 64, ..graph_opts };
        let measured = FitRequest { onboard: Onboard::Auto,
            pool: cuteafd_loader_placement::placement::PoolFacts::new(cfg.max_position, None, UNIT_TOKENS),
            graph_reserve: (0..gpus).map(|rank| {
                let census = crate::serving_capacity::ernie55_graphs::working_set(layout, rank).unwrap();
                cuteafd_loader_placement::placement::graph_reserve::resolve_working_set(None, None, None, rank, census)
            }).collect::<std::result::Result<_, _>>()?, ..graph.clone() };
        assert!(FitRequest { state_slots: 16, ..measured.clone() }.for_eager_serving(&cfg, CoreView::K8Compact,
            EagerServing { concurrency: 16, ..graph_opts }).is_err());
        let typed = FitRequest { formats: KvFormats { draft: DsparkRingKvLayout::Bf16, ..fp8 }, ..measured.clone() };
        assert!(typed.graph_layout(&cfg, CoreView::K8Compact).is_none(), "unmeasured BF16 ring borrowed FP8 census");
        assert!(typed.for_eager_serving(&cfg, CoreView::K8Compact, graph_opts).is_err(),
            "unmeasured typed ring accepted measured FP8 graph reserve");
        let admitted = measured.clone().for_eager_serving(&cfg, CoreView::K8Compact, graph_opts)?;
        assert_eq!(admitted.graph_item(0).unwrap().bytes, if gpus == 1 { 188 << 20 } else { 282 << 20 });
        if gpus == 2 {
            assert_eq!(admitted.graph_item(1).unwrap().bytes, 280 << 20);
            let context = FitRequest { attention: AttentionPlacement::Context, ..measured.clone() };
            assert!(context.graph_layout(&cfg, CoreView::K8Compact).is_none());
            assert!(context.for_eager_serving(&cfg, CoreView::K8Compact, graph_opts).is_err());
            let context = FitRequest { attention: AttentionPlacement::Context, ..envelope.clone() };
            context.for_eager_serving(&cfg, CoreView::K8Compact, EagerServing {
                concurrency: envelope.state_slots as u64, ..graph_opts
            })?;
        }
        // Graphs capture only decode/verify sections: a wider intake unit keeps the census.
        for rows in [512, 1024, 2048, 4096] {
            let wide = FitRequest { stage_rows: rows, ..measured.clone() };
            assert_eq!(wide.graph_layout(&cfg, CoreView::K8Compact), layout);
            assert!(wide.for_eager_serving(&cfg, CoreView::K8Compact, graph_opts).is_ok());
        }
        // The shipping shape of each topology keeps it too: three 2752-row
        // waves with Sparks, one 2048-row unit without.
        let shipping = if sparks > 0 { (3u64, 2752usize) } else { (1, TP2_DRAFT_UNIT_ROWS) };
        let default = FitRequest { prefill_waves: shipping.0, stage_rows: shipping.1, ..measured.clone() };
        assert_eq!(default.graph_layout(&cfg, CoreView::K8Compact), layout);
        assert!(default.for_eager_serving(&cfg, CoreView::K8Compact, graph_opts).is_ok());
        // Nor do the prefill waves change it: the layout keys the working set.
        if sparks > 0 {
            for (waves, rows) in [(3, 128), (3, 1024), (2, 2752)] {
                let waved = FitRequest { prefill_waves: waves, stage_rows: rows, ..measured.clone() };
                assert_eq!(waved.graph_layout(&cfg, CoreView::K8Compact), layout);
                assert!(waved.for_eager_serving(&cfg, CoreView::K8Compact, graph_opts).is_ok());
            }
        }
        let explicit = FitRequest {
            graph_reserve: (0..gpus).map(|rank| {
                let census = crate::serving_capacity::ernie55_graphs::working_set(layout, rank).unwrap();
                cuteafd_loader_placement::placement::graph_reserve::resolve_working_set(
                    Some("268435456"), None, None, rank, census)
            }).collect::<std::result::Result<_, _>>()?, ..measured.clone() };
        let explicit = explicit.for_eager_serving(&cfg, CoreView::K8Compact, graph_opts)?;
        assert!(matches!(explicit.onboard, Onboard::Auto));
        assert!(explicit.graph_reserve.iter().all(|r| r.source == "user total" && r.bytes == 256 << 20));
        for view in [CoreView::Original, CoreView::K6Compact, CoreView::Fp8Compact] {
            assert!(measured.clone().for_eager_serving(&cfg, view, graph_opts).is_err());
        }
        assert!(FitRequest { decode_rows: 32, ..measured.clone() }
            .for_eager_serving(&cfg, CoreView::K8Compact, graph_opts).is_err());
        assert!(FitRequest { formats: KvFormats::DEFAULT, ..measured.clone() }
            .for_eager_serving(&cfg, CoreView::K8Compact, graph_opts).is_err());
        assert!(FitRequest { drafter: false, ..measured.clone() }
            .for_eager_serving(&cfg, CoreView::K8Compact, graph_opts).is_err());
        // Retained host charges the same per-layout working set: decode and
        // verify graphs capture no host offload. Pool and layers stay automatic.
        let host_graph_opts = EagerServing { host_cache_enabled: true, ..graph_opts };
        assert_eq!(FitRequest { host_cache_enabled: true, ..measured.clone() }.graph_layout(&cfg, CoreView::K8Compact), layout);
        let admitted = measured.clone().for_eager_serving(&cfg, CoreView::K8Compact, host_graph_opts)?;
        assert!(admitted.host_cache_enabled && admitted.graph_reserve == measured.graph_reserve);
        assert_eq!(admitted.prefix_mark_slots as u64, cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS);
        assert!(matches!(admitted.onboard, Onboard::Auto) && admitted.pool.requested.is_none());
    }
    // Retained host keeps automatic pool and onboarding on both topologies;
    // fixed settings remain valid and TP2 still keeps every routed layer.
    let host = request.clone();
    let host_opts = EagerServing { host_cache_enabled: true, ..opts };
    let pair = FitRequest { gpu_bytes: vec![100 << 30; 2], spark_bytes: vec![], ..host.clone() };
    for base in [host.clone(), pair.clone()] {
        let mut fixed = FitRequest { onboard: Onboard::Layers(if base.gpu_bytes.len() == 1 { 19 } else { 42 }), ..base.clone() };
        fixed.pool.requested = Some(2 << 20);
        let mut small = fixed.clone();
        small.pool.requested = Some((2 << 20) - UNIT_TOKENS);
        for candidate in [base, fixed, small] {
            let admitted = candidate.clone().for_eager_serving(&cfg, CoreView::Original, host_opts)?;
            assert!(admitted.host_cache_enabled && admitted.graph_reserve.is_empty());
            assert_eq!(admitted.prefix_mark_slots as u64, cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS);
            assert_eq!((admitted.onboard, admitted.pool.requested), (candidate.onboard, candidate.pool.requested));
        }
    }
    assert!(FitRequest { onboard: Onboard::Layers(19), ..pair.clone() }.for_eager_serving(&cfg, CoreView::Original, host_opts).is_err());
    assert!(FitRequest { onboard: Onboard::Layers(19), ..pair }.for_eager_serving(&cfg, CoreView::Original, opts).is_err());
    let disabled = host.for_eager_serving(&cfg, CoreView::Original, EagerServing { prefix_entries: 0, ..host_opts })?;
    assert!(!disabled.host_cache_enabled);
    assert_eq!(disabled.prefix_mark_slots, 0);
    Ok(())
}
