//! ERNIE 5.5 Flash CPU placement: what each coordinator GPU and Spark rank
//! holds for a layout, from the selected view's own headers and the KV
//! admission terms.
//!
//! Layouts: two coordinator GPUs with every routed layer TP2-split on them
//! (0 Sparks), or one GPU with N Spark ranks (TP-N slices of every routed
//! layer the GPU does not onboard, the Hy4-flash convention). The pool target
//! is reserved first; onboarding takes whole routed layers from what is left;
//! the pool grows into the remainder up to the policy maximum.
//!
//! On a pair, MLA-DSA attention and indexer layers are whole-owned (they
//! alternate GPUs) while HCA attention splits heads and keeps its compressed
//! pool, SWA rings and pending planes replicated (attention placement
//! `layers`). The selected checkpoint and native layouts determine target
//! weights and workspaces. Eager serving has no graph allowance.
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, DeviceLayout, Item};
use cuteafd_core::tp_units::LayerShard;

use super::config::Ernie55FlashConfig;
use super::kv::{KvAdmission, KvFormats, SLOT_CAPACITY, UNIT_TOKENS};
use super::weights::{fp8_role, share, Share};
use crate::placement::Onboard;
use crate::plan::checkpoint::{Checkpoint, CoreView};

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
        if let Some((index, rest)) = crate::plan::names::indexed(name, prefix) {
            let (_, rest) = crate::plan::names::indexed(rest.strip_prefix("block_sparse_moe.")?, "experts.")?;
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
pub fn coordinator_weights(cfg: &Ernie55FlashConfig, checkpoint: &Checkpoint, gpus: usize, rows: usize)
    -> Result<Vec<CoordinatorWeights>> {
    let mut out = vec![CoordinatorWeights::default(); gpus];
    for (rank, slot) in out.iter_mut().enumerate() {
        let plan = super::projections::WeightPlan::target(cfg, checkpoint, rank, gpus)?;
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
/// Automatic dSpark intake unit without Sparks (2 RTX). Measured 8K prefill
/// (128/512/1024/2048/2752/4096, interleaved): 1024 has the full gain
/// (6.04 s -> 3.97 s) with the tightest spread for 7.7% of the pool.
pub const TP2_DRAFT_UNIT_ROWS: usize = 1024;
pub const DRAFT_VERIFY_ROWS: usize = 64;
pub const VERIFY_META_BYTES: usize = DRAFT_VERIFY_ROWS * 5 * 4;

pub fn deferred_hca_arena(rank: usize, layers: usize) -> Result<crate::serving_capacity::WeightArenaLayout> {
    ensure!(layers == 37, "ERNIE deferred compressor layer count");
    let bytes = DRAFT_VERIFY_ROWS * 512 * 2;
    let mut planes = Vec::with_capacity(layers * 2 + 1);
    for ordinal in 0..layers {
        planes.push((format!("kv.{ordinal}"), bytes));
        planes.push((format!("gate.{ordinal}"), bytes));
    }
    planes.push(("accepted".into(), VERIFY_META_BYTES));
    crate::serving_capacity::WeightArenaLayout::new(format!("ernie55_flash.verify.hca.rank{rank}"), planes)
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
pub fn draft_context_arena(rank: usize, rows: usize, slots: usize) -> Result<crate::serving_capacity::WeightArenaLayout> {
    ensure!(rows >= DRAFT_TAP_ROWS && rows <= MAX_UNIT_ROWS && rows.is_multiple_of(64), "ERNIE dSpark tap rows");
    ensure!((1..=crate::serving_capacity::prefill_waves::MAX_WAVES as usize).contains(&slots), "ERNIE dSpark tap slots");
    let mut planes = Vec::with_capacity(2 * slots + 7);
    for slot in 0..slots {
        planes.push((format!("taps.{slot}"), rows * 3 * 4096 * 2));
        planes.push((format!("positions.{slot}"), rows * 4));
    }
    planes.extend([("projection".to_owned(), rows * 4096 * 2), ("main_x".into(), rows * 4096 * 2),
        ("kv_projection".into(), rows * 512 * 2),
        ("write_descriptors".into(), cuteafd_core::V41_WRITE_DESCRIPTOR_BYTES)]);
    planes.extend((0..3).map(|stage| (format!("kv.{stage}"), rows * 512 * 2)));
    crate::serving_capacity::WeightArenaLayout::new(format!("ernie55_flash.dspark.context.rank{rank}"), planes)
}

pub fn draft_ring_arena(rank: usize) -> Result<crate::serving_capacity::WeightArenaLayout> {
    let bytes = SLOT_CAPACITY as usize * cuteafd_ffi::V41DsparkCache::SLOT_BYTES;
    crate::serving_capacity::WeightArenaLayout::new(format!("ernie55_flash.dspark.rings.rank{rank}"),
        (0..3).map(|stage| (format!("ring.{stage}"), bytes)))
}

/// Stable eager execution planes used in sequence by the three native draft stages.
pub fn draft_stage_arena(cfg: &Ernie55FlashConfig, rank: usize, ranks: usize) -> Result<crate::serving_capacity::WeightArenaLayout> {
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
    crate::serving_capacity::WeightArenaLayout::new(format!("ernie55_flash.dspark.stages.rank{rank}"),
        planes.into_iter().map(|(name, bytes)| (name.to_owned(), bytes)))
}

pub fn proposal_arena(rank: usize, ranks: usize) -> Result<crate::serving_capacity::WeightArenaLayout> {
    let shard = cuteafd_ffi::ernie55_flash::draft_head::HeadShard::new(rank, ranks)?;
    let hidden_bytes = DRAFT_EXPERT_ROWS * 4096 * 2;
    let extents = [("pre_norm", hidden_bytes), ("normed", hidden_bytes), ("logits", shard.logits()),
        ("vocabulary_workspace", cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE),
        ("tiles", shard.tiles()), ("choices", shard.choices()), ("ids", shard.ids()),
        ("peer_choices", shard.peer_choices()), ("confidence", if rank == 0 { shard.probabilities() } else { 0 })];
    crate::serving_capacity::WeightArenaLayout::new(format!("ernie55_flash.dspark.head.rank{rank}"),
        extents.into_iter().filter(|(_, bytes)| *bytes > 0).map(|(name, bytes)| (name.to_owned(), bytes)))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftRank {
    pub arena: crate::serving_capacity::WeightArenaLayout,
    /// Target tap rows staged per intake unit (`draft_tap_rows`).
    pub tap_rows: usize,
    /// Tap slots: one per admitted prefill wave.
    pub tap_slots: usize,
    pub projection_scratch: usize,
    pub expert_workspace: Vec<(String, u64)>,
    pub proposal: crate::serving_capacity::WeightArenaLayout,
    pub context: crate::serving_capacity::WeightArenaLayout,
    pub rings: crate::serving_capacity::WeightArenaLayout,
    pub stages: crate::serving_capacity::WeightArenaLayout,
    pub write_descriptor_pinned: usize,
    pub wave_pinned: usize,
    pub deferred: crate::serving_capacity::WeightArenaLayout,
}

/// A layout request.
#[derive(Debug, Clone)]
pub struct FitRequest {
    /// Per-device total memory ceilings, not post-context free bytes.
    pub gpu_bytes: Vec<u64>,
    /// Allocation ceiling of each Spark rank (0 or 1..=8 ranks).
    pub spark_bytes: Vec<u64>,
    pub drafter: bool,
    pub formats: KvFormats,
    /// Context and operator pool inputs (`POOL_TOKENS`, `KV_*_TOKENS`); the
    /// solver supplies each GPU's memory to the shared pool policy.
    pub pool: crate::placement::PoolFacts,
    pub onboard: Onboard,
    /// Verify rows the F32 head scores per step.
    pub decode_rows: u32,
    /// None for the standalone scoring pilot, otherwise the serving selection policy.
    pub device_sampling: Option<bool>,
    /// Simultaneously held ordinary unit slots. Compute scratch is serialized.
    pub prefill_waves: u64,
    /// Maximum rows in one ordinary unit or decode batch; HCA writes the
    /// new SWA rows to disjoint staging records before committing its ring.
    pub stage_rows: usize,
    /// Device mark slots (the shared prefix cache controls retention).
    pub prefix_mark_slots: usize,
    /// Retained host snapshots use exactly two staging marks when enabled,
    /// and graph mode charges the retained-host census.
    pub host_cache_enabled: bool,
    /// Named per-GPU reserve items (`FAMILY_RESERVE`, release padding).
    pub reserve: Vec<Item>,
    /// Exact per-rank graph executable budgets; empty means disabled.
    pub graph_reserve: Vec<crate::placement::graph_reserve::Resolved>,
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
/// 1024 rows, and an explicit page-aligned PREFILL_ROWS up to 4096 pins it.
/// The tap staging is charged at the admitted unit. EXL3's covering package
/// may be wider than a logical page-aligned unit (e.g. 128 -> m256).
pub fn serving_prefill_limits(drafter: bool, sparks: usize) -> crate::serving_capacity::prefill_waves::PrefillLimits {
    use crate::serving_capacity::prefill_waves::PrefillLimits;
    if sparks > 0 {
        PrefillLimits { max_unit_rows: MAX_UNIT_ROWS as u64, ..Default::default() }
    } else if drafter {
        PrefillLimits { max_unit_rows: MAX_UNIT_ROWS as u64, max_span_rows: MAX_UNIT_ROWS as u64,
            max_waves: 1, capacities: &[64, DRAFT_TAP_ROWS as u32, TP2_DRAFT_UNIT_ROWS as u32], ..Default::default() }
    } else {
        PrefillLimits { max_waves: 1, ..Default::default() }
    }
}

/// Only these two deployment shapes have a serving adapter; the wider
/// family solver may still be used internally for projections.
pub fn serving_topology(gpus: usize, sparks: usize) -> bool {
    matches!((gpus, sparks), (1, 2) | (2, 0))
}

/// The intake shapes (unit rows, waves) the graph census was measured at, per
/// qualified topology: the C-stage 128 x 1 unit, and the shipping defaults.
/// Matched graphs-on censuses (128 vs the default, bring-up reserve, native
/// capture records) captured the same decode/verify graph geometry and the
/// same capture, hit, miss and charged counts at every sample: graphs hold
/// only decode and verify sections, whatever the prefill unit.
pub const MEASURED_GRAPH_SHAPES: &[(usize, usize, usize, usize)] = &[
    // (gpus, sparks, unit rows, waves)
    (2, 0, 128, 1), (2, 0, TP2_DRAFT_UNIT_ROWS, 1),
    (1, 2, 128, 1), (1, 2, 2752, 3),
];

/// Measured K8/FP8/bundled dSpark graph working set of a qualified
/// topology's automatic (shipping) intake shape, with retained host off or
/// on. The caller must also check the actual checkpoint and execution
/// geometry, as FitRequest::graph_working_set does.
pub fn measured_k8_graph_working_set(gpus: usize, sparks: usize, host: bool)
    -> Option<crate::placement::graph_reserve::WorkingSet> {
    let shape = match (gpus, sparks) {
        (2, 0) => (2, 0, TP2_DRAFT_UNIT_ROWS, 1),
        (1, 2) => (1, 2, 2752, 3),
        _ => return None,
    };
    graph_census(shape, host)
}

/// The census entry of one (gpus, sparks, unit rows, waves) shape.
fn graph_census(shape: (usize, usize, usize, usize), host: bool) -> Option<crate::placement::graph_reserve::WorkingSet> {
    GRAPH_CENSUS.iter().find(|(measured, _)| *measured == shape).and_then(|(_, sets)| sets[usize::from(host)])
}

/// C-stage native graph census at the 128 x 1 unit (#3323 max, #3380 min):
/// the sum of the instantiated graphs.
const fn c_stage_working_set(gpus: usize) -> crate::placement::graph_reserve::WorkingSet {
    crate::placement::graph_reserve::WorkingSet {
        w1: 84 << 20, step_growth: 14 << 20,
        capture_growth: if gpus == 1 { 4 << 20 } else { 2 << 20 },
    }
}

/// A shipping shape's working set: `w1_mib` is the measured charged steady W1
/// per rank, which the reserve must cover, not the smaller native-instantiate sum.
const fn steady_working_set(w1_mib: u64) -> crate::placement::graph_reserve::WorkingSet {
    crate::placement::graph_reserve::WorkingSet { w1: w1_mib << 20, step_growth: 14 << 20, capture_growth: 4 << 20 }
}

/// Graph working sets per measured (gpus, sparks, unit rows, waves) shape, as
/// [retained host off, retained host on (two device staging marks, host
/// captures and restores between graph launches)]. The automatic shapes carry
/// the provisional charged steady W1 of the matched host-off/host-auto
/// censuses; the working-set soft-cap rule (resolve_working_set) applies
/// unchanged, and a later census refines these values. The C-stage 128 x 1
/// unit keeps its measured set and was run with the host tier off only.
/// Unmeasured entries and shapes need an explicit per-rank GPU_GRAPH_RESERVE
/// with a fixed pool and expert layers, HOST_CACHE_BYTES=0 where that is the
/// gap, or DECODE_GRAPHS=off.
const GRAPH_CENSUS: &[((usize, usize, usize, usize), [Option<crate::placement::graph_reserve::WorkingSet>; 2])] = &[
    ((2, 0, 128, 1), [Some(c_stage_working_set(2)), None]),
    ((2, 0, TP2_DRAFT_UNIT_ROWS, 1), [Some(steady_working_set(446)), Some(steady_working_set(448))]),
    ((1, 2, 128, 1), [Some(c_stage_working_set(1)), None]),
    ((1, 2, 2752, 3), [Some(steady_working_set(462)), Some(steady_working_set(472))]),
];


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

impl FitRequest {
    pub fn for_eager_serving(mut self, cfg: &Ernie55FlashConfig, view: CoreView, options: EagerServing) -> Result<Self> {
        ensure!(options.decode_graphs == !self.graph_reserve.is_empty(),
            "ERNIE graphs require an admitted GPU_GRAPH_RESERVE for every rank");
        // The graph census depends on the host shape, so resolve it first.
        self.host_cache_enabled = options.host_cache_enabled && options.prefix_entries > 0;
        self.validate_graph_reserve(cfg, view)?;
        ensure!(options.device_sampling, "ERNIE serving requires device token selection");
        let gpus = self.gpu_bytes.len();
        let sparks = self.spark_bytes.len();
        ensure!(matches!(gpus, 1 | 2) && sparks <= MAX_SPARKS,
            "ERNIE needs one or two coordinator RTX and at most {MAX_SPARKS} Sparks");
        ensure!(gpus != 2 || sparks == 0, "2 RTX + {sparks} Sparks has no ERNIE TP2-coordinator Spark executor plan");
        ensure!(gpus != 1 || sparks > 0, "one RTX cannot hold all ERNIE routed experts; add Spark ranks or a second RTX");
        ensure!(gpus != 2 || !matches!(self.onboard, Onboard::Layers(n) if n != cfg.routed_layers().len()),
            "ERNIE TP2 requires all {} routed layers on RTX", cfg.routed_layers().len());
        ensure!(self.decode_rows > 0 && self.decode_rows <= 64, "ERNIE decode row capacity");
        ensure!(options.concurrency > 0 && options.concurrency <= SLOT_CAPACITY
            && options.concurrency <= u64::from(self.decode_rows), "ERNIE serving sequence capacity");
        let limits = serving_prefill_limits(self.drafter, sparks);
        ensure!(self.stage_rows >= self.decode_rows as usize && self.stage_rows.is_multiple_of(64),
            "ERNIE eager serving requires page-aligned intake units covering the decode rows");
        // The same shape rule as the planner and the launch: executor depth and the live-slot reserve.
        crate::serving_capacity::prefill_waves::prefill_shape(sparks, limits,
            crate::serving_capacity::prefill_waves::PrefillOverrides {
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
        crate::placement::inventory::GraphSet::budget(&budgets).items(rank).into_iter().next()
    }

    /// The measured working set of this request's intake shape and host tier
    /// (GRAPH_CENSUS). All shapes have the 672 section keys (42 layers x 8
    /// widths x 2 sites). Any other unit, depth or host mode needs its own
    /// census or an explicit per-rank GPU_GRAPH_RESERVE.
    fn graph_working_set(&self, cfg: &Ernie55FlashConfig, view: CoreView)
        -> Option<crate::placement::graph_reserve::WorkingSet> {
        let gpus = self.gpu_bytes.len();
        if !serving_topology(gpus, self.spark_bytes.len())
            || view != CoreView::K8Compact || self.formats != KvFormats::DEFAULT
            || !self.drafter || self.decode_rows != 64
            || !MEASURED_GRAPH_SHAPES.contains(&(gpus, self.spark_bytes.len(), self.stage_rows, self.prefill_waves as usize))
            || cfg.routed_layers().len() != 42 || cfg.dspark_block != 7 {
            return None;
        }
        graph_census((gpus, self.spark_bytes.len(), self.stage_rows, self.prefill_waves as usize), self.host_cache_enabled)
    }

    fn validate_graph_reserve(&self, cfg: &Ernie55FlashConfig, view: CoreView) -> Result<()> {
        use crate::placement::graph_reserve::{GRAPH_CHUNK, resolve_working_set};
        if self.graph_reserve.is_empty() { return Ok(()); }
        let measured = self.graph_working_set(cfg, view);
        ensure!(self.graph_reserve.len() == self.gpu_bytes.len()
            && self.graph_reserve.iter().zip(&self.gpu_bytes).enumerate().all(|(rank, (policy, &cap))|
                policy.bytes > 0 && policy.bytes.is_multiple_of(GRAPH_CHUNK) && policy.bytes < cap
                && (policy.source == "user total" || measured.is_some_and(|census|
                    resolve_working_set(None, None, None, rank, census).is_ok_and(|expected| *policy == expected)))),
            "ERNIE graph budget must be the exact measured working-set policy or a positive, 2 MiB-aligned explicit total per GPU");
        if measured.is_none() {
            ensure!(self.pool.requested.is_some_and(|tokens| tokens >= (2 << 20)),
                "ERNIE unmeasured graph mode requires an explicit pool of at least 2 Mi tokens");
            ensure!(matches!(self.onboard, Onboard::Layers(_)),
                "ERNIE unmeasured graph mode requires explicit RTX expert layers");
        }
        Ok(())
    }

    fn resolve_graph_reserve(&self, cfg: &Ernie55FlashConfig, view: CoreView)
        -> Result<Vec<crate::placement::graph_reserve::Resolved>> {
        use crate::placement::graph_reserve;
        let measured = self.graph_working_set(cfg, view);
        // Only the retained host tier separates this shape from a measured one.
        let host_only = measured.is_none() && self.host_cache_enabled
            && Self { host_cache_enabled: false, ..self.clone() }.graph_working_set(cfg, view).is_some();
        (0..self.gpu_bytes.len()).map(|rank| {
            let policy = if let Some(census) = measured {
                graph_reserve::current_working_set(rank, census)?
            } else {
                graph_reserve::current(rank, false, 0, 0)?
            };
            ensure!(measured.is_some() || policy.source == "user total",
                "ERNIE {}graph mode has no measured working set; set explicit per-rank GPU_GRAPH_RESERVE with fixed pool/layers{} or use DECODE_GRAPHS=off",
                if host_only { "retained-host " } else { "" }, if host_only { ", HOST_CACHE_BYTES=0" } else { "" });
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
    pub(crate) fn program_context(&self) -> Result<usize> {
        Ok(usize::try_from(if self.pool.context.required() == 0 {
            self.pool.context.maximum
        } else { self.pool.context.required() })?)
    }

    /// Bind the physical startup sample to the same total-cap request. The
    /// sample replaces the calibrated context item rather than adding a
    /// second module allowance to an already reduced free-memory budget.
    pub fn record_preweight(mut self, samples: Vec<Preweight>) -> Result<Self> {
        ensure!(samples.len() == self.gpu_bytes.len(), "ERNIE pre-weight rank count");
        for (&cap, &sample) in self.gpu_bytes.iter().zip(&samples) { sample.owners(cap)?; }
        self.preweight = Some(samples);
        Ok(self)
    }
}

/// Build the planner and private serve adapter's identical eager fit request
/// from the resolved shared layout options and prefill shape.
pub fn eager_request_from_layout(cfg: &Ernie55FlashConfig, view: CoreView, opts: &crate::plan::layout::LayoutOptions,
    ranks: usize, decode_rows: u32, prefill: crate::serving_capacity::prefill_waves::PrefillPlan,
    formats: KvFormats) -> Result<FitRequest> {
    ensure!(!opts.host_embedding, "ERNIE serving requires GPU embedding");
    ensure!(ranks == 0 || (opts.spark_reply_formats.prefill.is_none() && opts.spark_reply_formats.decode.is_none()),
        "ERNIE Spark replies require native FP32");
    ensure!(opts.native_mtp_layers == 0 || opts.native_mtp_layers == cfg.dspark_stages(),
        "ERNIE bundled dSpark must keep all checkpoint stages");
    ensure!(prefill.waves >= 1 && prefill.span_rows == prefill.waves * prefill.unit_rows
        && (ranks > 0 || prefill.waves == 1),
        "ERNIE serving reserves its admitted intake units: one without Sparks");
    let context = crate::placement::planner::Context::resolve(cfg.max_position,
        (opts.context_tokens > 0).then_some(opts.context_tokens));
    let mut pool = crate::placement::PoolFacts::new(context, opts.pool_tokens, UNIT_TOKENS);
    pool.target = opts.target_pool_tokens.filter(|&t| t > 0);
    let routed = cfg.routed_layers().len();

    let mut request = FitRequest {
        gpu_bytes: opts.rtx_bytes.clone(),
        spark_bytes: (0..ranks).map(|rank| opts.spark_capacity(rank)).collect(),
        drafter: opts.native_mtp_layers > 0,
        formats,
        pool,
        onboard: opts.resolve_onboard(routed).unwrap_or(Onboard::Auto),
        decode_rows,
        device_sampling: None,
        prefill_waves: prefill.waves,
        stage_rows: prefill.unit_rows.max(u64::from(decode_rows)) as usize,
        prefix_mark_slots: 0,
        host_cache_enabled: opts.host_cache_bytes != Some(0) && opts.prefix_entries("ernie55_flash") > 0,
        reserve: crate::placement::reserve::gpu_item("ernie55_flash"),
        preweight: None,
        graph_reserve: vec![],
    };
    // The host shape selects the graph census before the reserve resolves.
    if opts.decode_graphs { request.graph_reserve = request.resolve_graph_reserve(cfg, view)?; }
    let request = request.for_eager_serving(cfg, view, EagerServing {
        concurrency: opts.resolved_concurrency("ernie55_flash"),
        prefix_entries: opts.prefix_entries("ernie55_flash"),
        prefix_mark_budget: opts.mimo_prefix_mark_bytes,
        explicit_mark_slots: opts.prefix_slots,
        host_cache_enabled: opts.host_cache_bytes != Some(0),
        decode_graphs: opts.decode_graphs,
        device_sampling: true,
    })?;
    if request.host_cache_enabled {
        if let Some(bytes) = opts.host_cache_bytes {
            let geometry = super::execution::TargetCacheGeometry::host_geometry(
                cfg, request.gpu_bytes.len(), request.drafter, request.formats)?;
            super::execution::TargetCacheGeometry::validate_host_quota(geometry, bytes, geometry.unit_rows)?;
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

/// The remote worker selection and transport geometry used by this fit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetSpark {
    pub working: crate::placement::SparkWorkingSet,
    pub executions: cuteafd_core::SparkExecutions,
}

impl TargetSpark {
    pub fn link(&self) -> Result<crate::placement::PreparedSparkLink> {
        Ok(super::spark::link(self.working.spark_ranks, self.executions.capacity(),
            usize::from(self.executions.prefill.buffered_units))?)
    }
}

/// A solved layout.
#[derive(Debug, Clone, PartialEq)]
pub struct Fit {
    pub graph_reserve: Vec<crate::placement::graph_reserve::Resolved>,
    pub host_cache_enabled: bool,
    pub host_geometry: cuteafd_core::prefix::HostCacheGeometry,
    pub served_context: u64,
    /// Exact rank-local retained pinned H2D requests (host accounting).
    pub target_pinned: Vec<u64>,
    pub spark: Option<TargetSpark>,
    pub spark_pinned: Vec<crate::placement::planner::Allocation>,
    pub selector: Vec<crate::placement::planner::Allocation>,
    /// Exact selected coordinator export names, shared with preweight preload.
    pub programs: Vec<crate::placement::inventory::ProgramSet>,
    pub target_ranks: Vec<TargetRank>,
    pub draft_ranks: Vec<DraftRank>,
    pub transport: Option<super::execution::PairTransportAdmission>,
    pub resident_experts: Vec<ResidentExpertRank>,
    pub devices: Vec<DeviceLayout>,
    pub pool_tokens: u64,
    pub onboarded: usize,
    pub notes: Vec<String>,
}

const GIB: f64 = (1u64 << 30) as f64;

/// Ready-resident opaque BLAS owners on one RTX coordinator rank. The
/// target always borrows the fixed Lt plan; the optional drafter borrows
/// legacy GEMM on the same execution thread/device pool. Explicit vocabulary
/// workspaces are priced separately by their arena layouts.
fn coordinator_blas_items(rank: u8, drafter: bool) -> Result<Vec<Item>> {
    use crate::placement::planner::{Activation, ComponentKind, Lifetime, Location, Phase, PhaseOrder,
        serving::{blas_components, BlasOwners}};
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
        ComponentKind::Allowance(a) if a.lifetime.first == Phase::Ready =>
            Some(Item::new(Category::Runtime, a.source, "", a.bytes, Basis::Calibrated)),
        _ => None,
    }).collect())
}

#[cfg(test)]
mod blas_admission_tests {
    use super::*;

    #[test]
    fn fixed_target_and_optional_draft_blas_are_charged_once_per_rank() -> Result<()> {
        use crate::placement::planner::serving::{BLAS_INITIALIZATION_OWNER, CUBLAS_HANDLE_OWNER};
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

/// Auto with one RTX + Sparks is sized for the requested pool, excluding
/// the receive envelope until the remote topology is known. A fully
/// resident TP1 target has no executor yet; refuse that topology instead of
/// charging an unused link or advertising empty Spark devices.
fn auto_spark_onboarded(available_after_pool: i128, workspace_bytes: u64, link_bytes: u64,
    layer_bytes: impl Iterator<Item = u64>) -> Result<usize> {
    let mut resident = available_after_pool - i128::from(workspace_bytes);
    let mut remote = resident - i128::from(link_bytes);
    let mut count = 0;
    for bytes in layer_bytes {
        resident -= i128::from(bytes);
        remote -= i128::from(bytes);
        if remote >= 0 { count += 1; }
    }
    ensure!(resident < 0, "ERNIE one RTX all-resident target has no executor plan; use resident TP2");
    Ok(count)
}

fn explicit_spark_onboarded(n: usize, routed: usize) -> Result<usize> {
    ensure!(n <= routed, "RTX_EXPERT_LAYERS={n} exceeds the {routed} routed layers");
    ensure!(n < routed, "ERNIE one RTX all-resident target has no executor plan; use resident TP2");
    Ok(n)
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
    fn auto_prices_link_only_for_supported_remote_layout() -> Result<()> {
        let layers = [100, 100, 200];
        // Workspace 50, link 20, two layers fit with the real remote charge.
        assert_eq!(auto_spark_onboarded(400, 50, 20, layers.into_iter())?, 2);
        // No link-free all-resident fit, but the envelope displaces one layer.
        assert_eq!(auto_spark_onboarded(260, 50, 20, layers.into_iter())?, 1);
        assert_eq!(auto_spark_onboarded(100, 50, 20, layers.into_iter())?, 0);
        // At the link-free all-resident boundary do not return an unsupported
        // TP1 resident plan or force an artificial Spark layer to keep the link.
        assert!(auto_spark_onboarded(450, 50, 20, layers.into_iter()).is_err());
        assert!(auto_spark_onboarded(470, 50, 20, layers.into_iter()).is_err());
        assert_eq!(explicit_spark_onboarded(0, 3)?, 0);
        assert_eq!(explicit_spark_onboarded(2, 3)?, 2);
        assert!(explicit_spark_onboarded(3, 3).is_err());
        assert!(explicit_spark_onboarded(4, 3).is_err());
        Ok(())
    }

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
pub fn solve(cfg: &Ernie55FlashConfig, input: &crate::plan::PlanInput, experts: &ExpertInventory, request: &FitRequest,
    manifest: Option<&std::path::Path>)
    -> Result<Fit, String> {
    solve_inner(cfg, input, experts, request, manifest).map_err(|error| format!("{error:#}"))
}

fn solve_inner(cfg: &Ernie55FlashConfig, input: &crate::plan::PlanInput, experts: &ExpertInventory, request: &FitRequest,
    manifest: Option<&std::path::Path>)
    -> Result<Fit> {
    let checkpoint = input.checkpoint();
    request.validate_graph_reserve(cfg, checkpoint.core_view())?;
    request.validate_host_retention()?;
    let gpus = request.gpu_bytes.len();
    let ranks = request.spark_bytes.len();
    ensure!(matches!(gpus, 1 | 2), "ERNIE 5.5 Flash needs one or two coordinator GPUs, not {gpus}");
    ensure!(ranks <= MAX_SPARKS, "ERNIE 5.5 Flash solver geometry supports at most {MAX_SPARKS} Spark ranks, not {ranks}");
    ensure!(!(gpus == 2 && ranks > 0),
        "ERNIE 5.5 Flash layouts are 2 RTX with every routed layer on the pair (0 Sparks) or 1 RTX + Sparks; \
         2 RTX + {ranks} Sparks has no TP2-coordinator Spark executor plan yet");
    ensure!(gpus == 2 || ranks > 0,
        "one RTX cannot hold the {:.2} GiB of routed experts; add Spark ranks or a second RTX",
        experts.target_bytes() as f64 / GIB);
    if let Some(samples) = &request.preweight {
        ensure!(samples.len() == gpus, "ERNIE pre-weight rank count");
        for (&cap, &sample) in request.gpu_bytes.iter().zip(samples) { sample.owners(cap)?; }
    }
    let routed = cfg.routed_layers();
    ensure!(gpus != 2 || !matches!(request.onboard, Onboard::Layers(n) if n != routed.len()),
        "ERNIE TP2 requires all {} routed layers on RTX", routed.len());
    ensure!(routed.iter().all(|layer| experts.target.contains_key(layer)) && experts.target.len() == routed.len(),
        "checkpoint routed-expert layers {:?} differ from the configured routed layers {}..{}",
        experts.target.keys().collect::<Vec<_>>(), cfg.first_dense, cfg.layers);

    let weights = coordinator_weights(cfg, checkpoint, gpus, request.stage_rows)?;
    let programs = super::programs::active_programs(cfg, input, request, manifest)?.ranks;
    let kv: Vec<KvAdmission> = (0..gpus).map(|gpu| KvAdmission::new(cfg, gpu, gpus, request.drafter, request.formats)).collect();
    let mut devices = Vec::new();
    let mut target_ranks = Vec::with_capacity(gpus);
    let mut draft_ranks = Vec::new();
    if request.drafter {
        let catalog = input.expert_catalog()?;
        let exl3 = catalog.exl3().context("ERNIE dSpark needs RTX-resident EXL3 experts")?;
        let expert_workspace = crate::placement::rtx_onboard::exl3_workspace(catalog, manifest,
            DRAFT_EXPERT_ROWS as u64, gpus)?;
        for rank in 0..gpus {
            let plan = super::projections::WeightPlan::draft(cfg, checkpoint, rank, gpus, exl3)?;
            let tap_rows = draft_tap_rows(request.stage_rows)?;
            let tap_slots = usize::try_from(request.prefill_waves)?;
            let projection_scratch = plan.projection_scratch(tap_rows)?
                .map(|scratch| scratch.packed_bytes()).transpose()?.unwrap_or(0);
            let rings = draft_ring_arena(rank)?;
            ensure!(rings.bytes() as u64 == SLOT_CAPACITY * kv[rank].dspark_ring_bytes(), "ERNIE draft ring format differs from FP8 admission");
            draft_ranks.push(DraftRank { tap_rows, tap_slots, context: draft_context_arena(rank, tap_rows, tap_slots)?, rings, stages: draft_stage_arena(cfg, rank, gpus)?,
                deferred: deferred_hca_arena(rank, cfg.hca_layers().len())?,
                write_descriptor_pinned: cuteafd_core::V41_WRITE_DESCRIPTOR_BYTES, wave_pinned: wave_pinned(rank), arena: plan.arena, projection_scratch, proposal: proposal_arena(rank, gpus)?,
                expert_workspace: expert_workspace.clone() });
        }
    }
    let transport = (gpus == 2).then(|| super::execution::PairTransportAdmission::new(
        if request.drafter { request.stage_rows.max(DRAFT_EXPERT_ROWS) } else {request.stage_rows},
        request.decode_rows as usize, crate::serving_capacity::peer_wait_diagnostics())).transpose()?;
    use crate::placement::planner::{Lifetime, Location, serving::SelectorOwners};
    let selector = request.device_sampling.map(|device_sampling| SelectorOwners {
        location: Location::coordinator(0), capacity: request.decode_rows as usize,
        vocab: cfg.vocab, device_sampling,
    }.allocations("selector.next", Lifetime::RESIDENT)).transpose()?.unwrap_or_default();
    let mut spark = if ranks == 0 { None } else {
        let executions = super::spark::admit_executions(request.decode_rows, request.stage_rows as u64, request.prefill_waves)?;
        Some(TargetSpark { working: crate::placement::SparkWorkingSet {
            spark_ranks: ranks, prefill_lanes: request.prefill_waves, ..Default::default()
        }, executions })
    };
    let mut fixed = Vec::new();
    let mut target_pinned = Vec::with_capacity(gpus);
    for gpu in 0..gpus {
        let arch = crate::placement::ArchContext::coordinator(request.gpu_bytes[gpu], None);
        let w = weights[gpu];
        let context = request.program_context()?;
        let work = super::execution::WorkspaceAdmission::new(request.stage_rows, request.decode_rows as usize,
            gpu, gpus, context, w.mla_stride, w.projection_scratch, usize::try_from(request.prefill_waves)?)?;
        target_pinned.push(super::execution::ordered_h2d_pinned_bytes(request.stage_rows, context,
            w.mla_stride, gpus, work.ordinary_slots)?);
        let ordinary = (work.ordinary as u64).checked_mul(work.ordinary_slots as u64)
            .context("ERNIE ordinary slot extent overflow")?;
        let target_cache = super::execution::TargetCacheGeometry::new(cfg, gpu, gpus,
            1, SLOT_CAPACITY as usize, request.prefix_mark_slots, request.drafter, request.formats)?;
        target_ranks.push(TargetRank {
            static_weights: usize::try_from(w.target.checked_add(w.embedding).context("ERNIE target arena extent")?)?,
            context, cache: target_cache, workspace: work,
        });
        let mut items = vec![
            Item::new(Category::Embedding, "embedding", "bf16", w.embedding, Basis::Exact),
            Item::new(Category::Weights, "target core", checkpoint.core_view().name(), w.target, Basis::Exact),
            Item::new(Category::Kv, "HCA SWA-128 rings", "584 B records", SLOT_CAPACITY * kv[gpu].swa_ring_bytes(), Basis::Formula),
            Item::new(Category::Kv, "HCA compressor pending planes", "f32", SLOT_CAPACITY * kv[gpu].pending_bytes(), Basis::Formula),
            Item::new(Category::Kv, "HCA SWA unit staging", "584 B records", target_cache.swa_stage_bytes(request.stage_rows), Basis::Formula),
            Item::new(Category::Kv, "exact prefix marks", "SWA + both pending planes", target_cache.snapshot_bytes(), Basis::Formula),
            Item::new(Category::Drafter, "dSpark context rings", request.formats.draft.label(), SLOT_CAPACITY * kv[gpu].dspark_ring_bytes(), Basis::Formula),
            Item::new(Category::Workspace, "target section workspace", "serialized MLA/HCA/FFN + metadata", work.attention as u64, Basis::Exact),
            Item::new(Category::Workspace, "target phase tables", "plain MLA + target YaRN", work.phases as u64, Basis::Exact),
            Item::new(Category::Workspace, "target selected head rows", "rank-local packed features and logits", work.head as u64, Basis::Exact),
            Item::new(Category::Workspace, "target vocabulary projection", "native head workspace", work.vocabulary_workspace as u64, Basis::Exact),
            Item::new(Category::Workspace, "target ordinary units", "rank-local packed activations per slot", ordinary, Basis::Exact),
            Item::new(Category::Workspace, "target projection scratch", "packed native route planes", work.projection as u64, Basis::Exact),
        ];
        if let Some(samples) = &request.preweight {
            let (context, modules) = samples[gpu].owners(request.gpu_bytes[gpu])?;
            items.extend([context, modules]);
        } else {
            items.push(Item::new(Category::Runtime, "CUDA context", "", arch.context_bytes, Basis::Calibrated));
            items.push(Item::new(Category::Runtime, "selected program modules",
                "shared selected-program code estimate; startup measures all retained modules",
                programs[gpu].module_bytes(), Basis::Estimated));
        }
        items.extend(coordinator_blas_items(u8::try_from(gpu)?, request.drafter)?);
        if let Some(draft) = draft_ranks.get(gpu) {
            items.push(Item::new(Category::Drafter, "dSpark weight arena", "packed dense and K4 expert stages",
                draft.arena.bytes() as u64, Basis::Exact));
            if target_cache.marks > 0 {
                items.push(Item::new(Category::Drafter, "dSpark prefix marks", "three physical rings and cursor image",
                    target_cache.marks as u64 * target_cache.draft_mark_bytes(), Basis::Exact));
            }
            items.push(Item::new(Category::Workspace, "deferred HCA verify", "per-layer BF16 KV/gate and accepted metadata",
                draft.deferred.bytes() as u64, Basis::Exact));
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
        items.extend(request.graph_item(gpu));
        items.extend(request.reserve.iter().cloned());
        items.retain(|item| item.bytes > 0);
        fixed.push(items.iter().map(|i| i.bytes).sum::<u64>());
        devices.push(DeviceLayout { kind: DeviceKind::Rtx, index: gpu as u32, capacity_bytes: request.gpu_bytes[gpu],
            worker_budget_bytes: 0, items, kv_tokens: 0 });
    }

    // Routed layers resident on the coordinator(s).
    let include_rtx = ranks == 0 || !matches!(request.onboard, Onboard::Layers(0));
    let (resident, expert_workspace) = if include_rtx {
        let catalog = input.expert_catalog()?;
        ensure!(catalog.routed_experts().geometry()? == cuteafd_core::ExpertGeometry::ERNIE55_FLASH,
            "ERNIE resident expert catalog differs from target geometry");
        let exl3 = catalog.exl3().context("ERNIE resident experts need EXL3")?;
        // Each native layer region ends on a 2 MiB boundary in the rank's
        // packed weight arena. This includes both tiers' vectors and descriptors.
        let resident = routed.iter().map(|&layer| exl3.resident_arena_bytes_all_ranks(
            crate::V41Exl3Layer::Backbone(layer), gpus, false)).collect::<Result<Vec<_>>>()?;
        let workspace = crate::placement::rtx_onboard::exl3_workspace(catalog, manifest,
            request.stage_rows as u64, gpus)?;
        (resident, workspace)
    } else { (Vec::new(), Vec::new()) };
    let workspace_bytes = expert_workspace.iter().map(|(_, bytes)| *bytes).sum::<u64>();
    let free = |gpu: usize, used: u64| request.gpu_bytes[gpu] as i128 - used as i128;
    // The one shared pool policy (`placement::prepare_pool`) over each GPU's free bytes.
    let policy = |memory: Vec<crate::placement::PoolMemory>| crate::placement::prepare_pool(
        crate::placement::PoolFacts { memory, unit_rows: UNIT_TOKENS, ..request.pool.clone() })
        .map_err(|error| anyhow::anyhow!("KV pool policy: {error}"));
    let memory = |fixed: &[u64]| (0..gpus).map(|gpu| crate::placement::PoolMemory {
        available_bytes: u64::try_from(free(gpu, fixed[gpu]).max(0)).unwrap_or(0),
        bytes_per_unit: kv[gpu].unit_bytes() }).collect::<Vec<_>>();
    // Onboarding reserves the pool the layout is sized for: an explicit pool, else the target.
    // At this point fixed contains no SparkLink owner.
    let sized = policy(memory(&fixed))?;
    let target = sized.requested().unwrap_or(sized.target());
    // Resident TP2 always onboards every routed layer. Auto selection in
    // the other arm is exclusively for the mandatory single RTX + Sparks.
    let onboarded = if let Some(spark) = &mut spark {
        let link = spark.link()?;
        let link_bytes = *link.envelope().get(&Location::coordinator(0))
            .context("missing ERNIE SparkLink coordinator envelope")?;
        let count = match request.onboard {
            Onboard::Layers(n) => explicit_spark_onboarded(n, routed.len())?,
            Onboard::Auto => auto_spark_onboarded(free(0, fixed[0] + kv[0].pool_bytes(target)),
                workspace_bytes, link_bytes, resident.iter().map(|bytes| bytes[0]))?,
        };
        let (local, remote) = routed.split_at(count);
        ensure!(!remote.is_empty(), "ERNIE Spark target requires remote routed layers");
        spark.working.rtx_layers.extend_from_slice(local);
        spark.working.spark_layers.extend_from_slice(remote);
        // The supported remote layout owns exactly one endpoint envelope on rank 0.
        fixed[0] = fixed[0].checked_add(link_bytes).context("ERNIE SparkLink fixed budget overflow")?;
        devices[0].items.push(Item::new(Category::Transport, "target SparkLink", "probed receive candidates",
            link_bytes, Basis::Formula));
        count
    } else { routed.len() };
    let mut resident_experts = Vec::new();
    if onboarded > 0 {
        for (gpu, device) in devices.iter_mut().enumerate() {
            let weights = resident[..onboarded].iter().map(|bytes| bytes[gpu]).sum::<u64>();
            resident_experts.push(ResidentExpertRank {
                rank: gpu, ranks: gpus, rows: request.stage_rows, layers: routed[..onboarded].to_vec(),
                weights, workspace: expert_workspace.clone(),
            });
            fixed[gpu] += weights + workspace_bytes;
            device.items.push(Item::new(Category::Experts, format!("routed experts ({onboarded} layers{})",
                if gpus == 2 { ", TP2" } else { "" }), "EXL3 K4 MUL1 weight arena", weights, Basis::Exact));
            for (name, bytes) in &expert_workspace {
                device.items.push(Item::new(Category::Workspace, format!("target EXL3 {name}"),
                    "resident native BF16 input / FP32 sum", *bytes, Basis::Exact));
            }
        }
    }
    // The pool grows into what the fixed layout leaves, up to the policy maximum.
    let pool = policy(memory(&fixed))?;
    let available = pool.ceiling();
    let pool_tokens = pool.max().map_or(available, |max| available.min(max));
    ensure!(pool.floor() <= pool_tokens,
        "{} holds a {available}-token pool after weights, {onboarded} onboarded routed layers and reserves; \
         the layout needs at least {}",
        if gpus == 2 { "each coordinator GPU" } else { "the coordinator GPU" }, pool.floor());

    ensure!(pool_tokens > 0 && pool_tokens % UNIT_TOKENS == 0, "ERNIE target pool needs complete pages");
    for (gpu, device) in devices.iter_mut().enumerate() {
        target_ranks[gpu].cache.pages = usize::try_from(pool_tokens / UNIT_TOKENS)?;
        let k = &kv[gpu];
        device.items.push(Item::new(Category::Kv, "MLA-DSA records", request.formats.mla.label(), k.mla_bytes(pool_tokens), Basis::Formula));
        device.items.push(Item::new(Category::Kv, "DSA indexer keys", "fp8 132 B", k.indexer_bytes(pool_tokens), Basis::Formula));
        device.items.push(Item::new(Category::Kv, "HCA compressed pages", "1,728 B / 256 tokens", k.hca_bytes(pool_tokens), Basis::Formula));
        device.items.retain(|item| item.bytes > 0);
        device.kv_tokens = pool_tokens;
    }

    // Spark ranks: TP-N slices of every routed layer the coordinator does not hold.
    if let Some(spark) = &spark {
        for rank in 0..ranks {
            let mut device = DeviceLayout { kind: DeviceKind::Spark, index: rank as u32,
                capacity_bytes: request.spark_bytes[rank], worker_budget_bytes: request.spark_bytes[rank],
                kv_tokens: 0, items: Vec::new() };
            let catalog = input.expert_catalog()?;
            let regions = spark.working.spark_layers.iter().map(|&layer| -> Result<usize> {
                Ok(usize::try_from(catalog.exl3_spark_arena_bytes(layer, ranks)?[rank])?)
            }).collect::<Result<Vec<_>>>()?;
            let bytes = crate::serving_capacity::PackedWeightRegions::new(regions)?.bytes;
            device.items.push(Item::new(Category::Experts, format!("routed experts TP{ranks} rank {rank}"),
                "exl3-k45-mul1", u64::try_from(bytes)?, Basis::Exact));
            crate::plan::layout::charge_spark_io(&mut device, &spark.working,
                cuteafd_core::ExpertGeometry::ERNIE55_FLASH, spark.executions.capacity(), true,
                crate::plan::layout::spark_ring_geometry(1), 0)?;
            // The retained typed execution owners include worker input, route and output
            // buffers. The independent host exchange, rings and prefixes remain charged.
            retire_legacy_intake(&mut device.items)?;
            super::spark::charge_worker(&mut device, &spark.executions, ranks)?;
            // The shared finalizer is idempotent: include the calibrated
            // process/driver arena owner in the allocating fit, not just the
            // plan report emitted after the solver returns.
            cuteafd_core::memory_layout::charge_spark_runtime(&mut device)
                .context("ERNIE Spark arena reserve overflow")?;
            ensure!(device.used_bytes() <= device.capacity_bytes,
                "ERNIE Spark rank {rank} exceeds its measured capacity");
            device.items.retain(|item| item.bytes > 0);
            devices.push(device);
        }
    }

    let mut notes = vec![format!(
        "ERNIE 5.5 Flash {}: {} GPU{} + {ranks} Spark{}; pool {pool_tokens} tokens ({} MLA_KV, HCA fixed, DRAFT_KV {}); \
         {onboarded} of {} routed layers on RTX; per-slot state charged for {SLOT_CAPACITY} slots",
        checkpoint.core_view(), gpus, if gpus == 1 { "" } else { "s" }, if ranks == 1 { "" } else { "s" },
        request.formats.mla.label(), request.formats.draft.label(), routed.len())];
    if gpus == 2 {
        notes.push("attention layers: MLA-DSA records and indexer keys owned per layer (3 per GPU), \
            HCA heads split with replicated compressed pages, SWA rings and pending planes".into());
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
    let host_geometry = super::execution::TargetCacheGeometry::host_geometry_for_ranks(
        &target_ranks.iter().map(|rank| rank.cache).collect::<Vec<_>>())?;
    let served_context = request.pool.context.served(pool_tokens);
    Ok(Fit { graph_reserve: request.graph_reserve.clone(), host_cache_enabled: request.host_cache_enabled, host_geometry, served_context, target_pinned,
        spark, spark_pinned, selector, programs, target_ranks, draft_ranks, transport, resident_experts, devices, pool_tokens, onboarded, notes })
}

#[test]
fn prefill_is_three_waves_with_sparks_and_draft_taps_are_per_slot() -> Result<()> {
    use crate::serving_capacity::prefill_waves::{prefill_shape, PrefillOverrides, PrefillError, DEPTH, MAX_WAVES};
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
            let arena = draft_context_arena(0, taps, slots)?;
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
        let (one, three) = (draft_context_arena(0, taps, 1)?.bytes() as u64, draft_context_arena(0, taps, 3)?.bytes() as u64);
        // Two more slots, up to arena alignment of each added plane.
        assert!(three >= one + 2 * per_slot && three < one + 2 * per_slot + (4 << 21), "{taps}: {one} {three}");
    }
    assert!(draft_context_arena(0, 2048, 1)?.bytes() > draft_context_arena(0, 128, 1)?.bytes() * 15);
    for bad in [0, 96, 4160] { assert!(draft_tap_rows(bad).is_err(), "{bad}"); }
    for bad in [64, 160, 4160] { assert!(draft_context_arena(0, bad, 1).is_err(), "{bad}"); }
    for bad in [0, MAX_WAVES as usize + 1] { assert!(draft_context_arena(0, 128, bad).is_err(), "{bad}"); }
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
        gpu_bytes: vec![100 << 30], spark_bytes: vec![120 << 30; 2],
        drafter: true, formats: KvFormats::DEFAULT,
        pool: crate::placement::PoolFacts::new(cfg.max_position, None, UNIT_TOKENS),
        onboard: Onboard::Auto, decode_rows: 64, device_sampling: None,
        prefill_waves: 1, stage_rows: 128, prefix_mark_slots: 0, host_cache_enabled: false, reserve: vec![], preweight: None, graph_reserve: vec![],
    };
    let max = FitRequest { gpu_bytes: vec![100 << 30; 2], spark_bytes: vec![], ..min.clone() };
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
        gpu_bytes: vec![100 << 30], spark_bytes: vec![120 << 30; 2],
        drafter: true, formats: KvFormats::DEFAULT,
        pool: crate::placement::PoolFacts::new(cfg.max_position, None, UNIT_TOKENS),
        onboard: Onboard::Auto, decode_rows: 64, device_sampling: None,
        prefill_waves: 1, stage_rows: 128, prefix_mark_slots: 0, host_cache_enabled: false, reserve: vec![], preweight: None, graph_reserve: vec![],
    };
    let opts = EagerServing { concurrency: 16, prefix_entries: 20, prefix_mark_budget: 2 << 30,
        explicit_mark_slots: None, host_cache_enabled: false, decode_graphs: false, device_sampling: true };
    let admitted = request.clone().for_eager_serving(&cfg, CoreView::Original, opts)?;
    assert_eq!(admitted.device_sampling, Some(true));
    assert!(admitted.prefix_mark_slots > 0);
    for wrong in [
        EagerServing { decode_graphs: true, ..opts },
        EagerServing { device_sampling: false, ..opts },
        EagerServing { concurrency: 65, ..opts },
        EagerServing { explicit_mark_slots: Some(999), ..opts },
    ] {
        assert!(request.clone().for_eager_serving(&cfg, CoreView::Original, wrong).is_err());
    }
    for wrong in [
        FitRequest { spark_bytes: vec![], ..request.clone() },
        FitRequest { gpu_bytes: vec![100 << 30; 2], ..request.clone() },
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

    // Both exact serving topologies use one rank-local reserve owner; graph
    // policy must be explicitly supplied even if the generic resolver could
    // invent an envelope. No environment mutation, no live host state.
    use crate::placement::graph_reserve::resolve;
    let graph_opts = EagerServing { decode_graphs: true, ..opts };
    for (gpus, sparks) in [(1, 2), (2, 0)] {
        let policies = (0..gpus).map(|rank|
            resolve(Some("gpu0=67108864,gpu1=100663296"), rank, false, 0, 0))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut graph = FitRequest { gpu_bytes: vec![100 << 30; gpus], spark_bytes: vec![120 << 30; sparks],
            graph_reserve: policies.clone(), onboard: Onboard::Layers(if gpus == 1 { 19 } else { 42 }),
            ..request.clone() };
        graph.pool.requested = Some(2 << 20);
        let result = graph.clone().for_eager_serving(&cfg, CoreView::Original, graph_opts)?;
        assert_eq!(result.graph_reserve, policies);
        let owner = result.graph_item(0).unwrap();
        assert_eq!(owner.bytes, 64 << 20);
        assert_eq!(owner.group, crate::placement::inventory::GRAPH_GROWTH);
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
        assert!(FitRequest { onboard: Onboard::Auto, ..graph.clone() }.for_eager_serving(&cfg, CoreView::Original, graph_opts).is_err());
        for bad in [vec![], vec![resolve(None, 0, false, 64 << 20, 0)?; gpus],
            vec![resolve(Some("0"), 0, false, 0, 0)?; gpus],
            vec![resolve(Some("1048576"), 0, false, 0, 0)?; gpus],
            vec![resolve(Some("67108864"), 0, false, 0, 0)?; gpus + 1]] {
            assert!(FitRequest { graph_reserve: bad, ..graph.clone() }.for_eager_serving(&cfg, CoreView::Original, graph_opts).is_err());
        }
        // Measured K8/FP8 exact census permits auto placement, but the same
        // policy cannot be attached to an unmeasured core or row geometry.
        let census = graph.graph_working_set(&cfg, CoreView::K8Compact).unwrap();
        let measured = FitRequest { onboard: Onboard::Auto,
            pool: crate::placement::PoolFacts::new(cfg.max_position, None, UNIT_TOKENS),
            graph_reserve: (0..gpus).map(|rank|
                crate::placement::graph_reserve::resolve_working_set(None, None, None, rank, census))
                .collect::<std::result::Result<_, _>>()?, ..graph.clone() };
        let admitted = measured.clone().for_eager_serving(&cfg, CoreView::K8Compact, graph_opts)?;
        assert_eq!(admitted.graph_item(0).unwrap().bytes, if gpus == 1 { 188 << 20 } else { 184 << 20 });
        // The shipping shape of this topology charges its own working set,
        // the measured charged steady W1 (462 MiB min, 446 MiB per rank max)
        // under the standing soft-cap rule: W1 + max(20%, 100 MB, 2 x 14 MiB
        // step) rounded to 2 MiB, plus twice the 4 MiB capture growth.
        // Every other unit or depth stays unmeasured.
        let shipping = if sparks > 0 { (3u64, 2752usize) } else { (1, TP2_DRAFT_UNIT_ROWS) };
        let shipping_census = measured_k8_graph_working_set(gpus, sparks, false).unwrap();
        assert_eq!((shipping_census.w1, shipping_census.step_growth, shipping_census.capture_growth),
            (if gpus == 1 { 462 << 20 } else { 446 << 20 }, 14 << 20, 4 << 20));
        assert!(shipping_census.w1 > census.w1);
        let default = FitRequest { prefill_waves: shipping.0, stage_rows: shipping.1,
            graph_reserve: (0..gpus).map(|rank|
                crate::placement::graph_reserve::resolve_working_set(None, None, None, rank, shipping_census))
                .collect::<std::result::Result<_, _>>()?, ..measured.clone() };
        assert_eq!(default.graph_working_set(&cfg, CoreView::K8Compact), Some(shipping_census));
        // The C-stage reserve is not the shipping shape's, nor the reverse.
        assert!(FitRequest { prefill_waves: shipping.0, stage_rows: shipping.1, ..measured.clone() }
            .for_eager_serving(&cfg, CoreView::K8Compact, graph_opts).is_err());
        assert!(FitRequest { graph_reserve: default.graph_reserve.clone(), ..measured.clone() }
            .for_eager_serving(&cfg, CoreView::K8Compact, graph_opts).is_err());
        let admitted = default.for_eager_serving(&cfg, CoreView::K8Compact, graph_opts)?;
        assert_eq!(admitted.graph_reserve[0].base_bytes, if gpus == 1 { 558 << 20 } else { 542 << 20 });
        assert_eq!(admitted.graph_item(0).unwrap().bytes, if gpus == 1 { 566 << 20 } else { 550 << 20 });
        // Every census key is a measured shape and the reverse.
        assert!(GRAPH_CENSUS.iter().map(|(shape, _)| *shape).eq(MEASURED_GRAPH_SHAPES.iter().copied()));
        for rows in [512, 1024, 2048, 2752, 4096].into_iter().filter(|&rows| sparks > 0 || rows != TP2_DRAFT_UNIT_ROWS) {
            let wide = FitRequest { stage_rows: rows, ..measured.clone() };
            assert_eq!(wide.graph_working_set(&cfg, CoreView::K8Compact), None, "{rows}x1");
            assert!(wide.for_eager_serving(&cfg, CoreView::K8Compact, graph_opts).is_err());
        }
        // With Sparks, three slots of the 128-row unit are a different shape.
        if sparks > 0 {
            for (waves, rows) in [(3, 128), (3, 1024), (2, 2752)] {
                let waved = FitRequest { prefill_waves: waves, stage_rows: rows, ..measured.clone() };
                assert_eq!(waved.graph_working_set(&cfg, CoreView::K8Compact), None);
                assert!(waved.clone().for_eager_serving(&cfg, CoreView::K8Compact, graph_opts).is_err());
                // An explicit per-rank reserve with a fixed pool and layers admits it for bring-up.
                let mut explicit = FitRequest { graph_reserve: policies.clone(), onboard: Onboard::Layers(19), ..waved };
                explicit.pool.requested = Some(2 << 20);
                assert_eq!(explicit.for_eager_serving(&cfg, CoreView::K8Compact, graph_opts)?.graph_reserve, policies);
            }
        }
        let explicit = FitRequest {
            graph_reserve: (0..gpus).map(|rank|
                crate::placement::graph_reserve::resolve_working_set(
                    Some("268435456"), None, None, rank, census))
                .collect::<std::result::Result<_, _>>()?, ..measured.clone() };
        let explicit = explicit.for_eager_serving(&cfg, CoreView::K8Compact, graph_opts)?;
        assert!(matches!(explicit.onboard, Onboard::Auto));
        assert!(explicit.graph_reserve.iter().all(|r| r.source == "user total" && r.bytes == 256 << 20));
        for view in [CoreView::Original, CoreView::K6Compact, CoreView::Fp8Compact] {
            assert!(measured.clone().for_eager_serving(&cfg, view, graph_opts).is_err());
        }
        assert!(FitRequest { decode_rows: 32, ..measured.clone() }
            .for_eager_serving(&cfg, CoreView::K8Compact, graph_opts).is_err());
        assert!(FitRequest { drafter: false, ..measured.clone() }
            .for_eager_serving(&cfg, CoreView::K8Compact, graph_opts).is_err());
        // Retained host is charged only at its own measured shapes: the
        // shipping default, not the C-stage 128 x 1 unit host-off admits.
        let host_graph_opts = EagerServing { host_cache_enabled: true, ..graph_opts };
        assert_eq!(FitRequest { host_cache_enabled: true, ..measured.clone() }
            .graph_working_set(&cfg, CoreView::K8Compact), None);
        assert!(measured.clone().for_eager_serving(&cfg, CoreView::K8Compact, host_graph_opts).is_err());
        let (rows, waves) = if gpus == 1 { (2752, 3) } else { (TP2_DRAFT_UNIT_ROWS, 1) };
        let shipping = FitRequest { stage_rows: rows, prefill_waves: waves, ..measured.clone() };
        let host_census = measured_k8_graph_working_set(gpus, sparks, true).unwrap();
        // Retained host has its own charged steady W1: 472 MiB min, 448 MiB per rank max.
        assert_eq!(host_census, crate::placement::graph_reserve::WorkingSet {
            w1: if gpus == 1 { 472 << 20 } else { 448 << 20 }, ..shipping_census });
        assert_eq!(FitRequest { host_cache_enabled: true, ..shipping.clone() }
            .graph_working_set(&cfg, CoreView::K8Compact), Some(host_census));
        let host_policies = (0..gpus).map(|rank| crate::placement::graph_reserve::resolve_working_set(
            None, None, None, rank, host_census)).collect::<std::result::Result<Vec<_>, _>>()?;
        let admitted = FitRequest { graph_reserve: host_policies.clone(), ..shipping.clone() }
            .for_eager_serving(&cfg, CoreView::K8Compact, host_graph_opts)?;
        assert!(admitted.host_cache_enabled && admitted.graph_reserve == host_policies);
        assert_eq!(admitted.prefix_mark_slots as u64, cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS);
        assert!(matches!(admitted.onboard, Onboard::Auto) && admitted.pool.requested.is_none());
        // Unmeasured host shape: an explicit total with a fixed pool and layers.
        let explicit = FitRequest { graph_reserve: (0..gpus).map(|rank|
            crate::placement::graph_reserve::resolve_working_set(Some("268435456"), None, None, rank, census))
            .collect::<std::result::Result<_, _>>()?, ..measured.clone() };
        assert!(explicit.clone().for_eager_serving(&cfg, CoreView::K8Compact, host_graph_opts).is_err());
        let mut fixed = FitRequest { onboard: Onboard::Layers(if gpus == 1 { 19 } else { 42 }), ..explicit };
        fixed.pool.requested = Some(2 << 20);
        let admitted = fixed.for_eager_serving(&cfg, CoreView::K8Compact, host_graph_opts)?;
        assert!(admitted.host_cache_enabled);
        assert!(admitted.graph_reserve.iter().all(|r| r.source == "user total" && r.bytes == 256 << 20));
        graph.pool.requested = Some((2 << 20) - UNIT_TOKENS);
        assert!(graph.for_eager_serving(&cfg, CoreView::Original, graph_opts).is_err());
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
