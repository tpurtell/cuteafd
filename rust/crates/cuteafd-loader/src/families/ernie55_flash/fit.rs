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
//! `layers`). Weights are header-exact; named runtime owners without a
//! runtime yet (prefill activations, decode graphs) are labelled estimates.
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, DeviceLayout, Item, ItemLifetime};
use cuteafd_core::tp_units::LayerShard;

use super::config::Ernie55FlashConfig;
use super::kv::{KvAdmission, KvFormats, SLOT_CAPACITY, UNIT_TOKENS};
use super::weights::{fp8_role, share, Share};
use crate::placement::Onboard;
use crate::plan::checkpoint::Checkpoint;

/// Routed-expert ownership unit: whole 128-row intermediate blocks.
pub const EXPERT_BLOCK: usize = 128;
/// Largest Spark world (`MAX_SPARK_WORLD`).
pub const MAX_SPARKS: usize = cuteafd_core::MAX_SPARK_WORLD;
/// Live activation planes per prefill row: four F32 residual streams in and
/// out (128 KiB), BF16 HCA queries and outputs (2 x 64 KiB), ten routed latent
/// copies in BF16 (40 KiB) and their F32 sums (80 KiB), and the dense layer-0
/// SiTU intermediates (56 KiB). An estimate until E3 measures the census.
pub const PREFILL_ROW_BYTES: u64 = 2 * 4 * 4096 * 4 + 2 * 32768 * 2 + 10 * 2048 * 2 + 10 * 2048 * 4 + 2 * 14336 * 2;
/// Decode graph allowance per GPU (RFC v2.1 §4); an estimate until E3 measures
/// its graph cache.
pub const DECODE_GRAPH_BYTES: u64 = 5 << 29;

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
    pub drafter: u64,
    /// Header-derived projected KV-A row stride for this rank.
    pub mla_stride: usize,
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
        Share::Entry => out[0] = bytes,
        Share::Replicated => out.iter_mut().for_each(|b| *b = bytes),
        Share::Split => {
            ensure!(bytes % gpus as u64 == 0, "{name}: {bytes} B does not split evenly over {gpus} GPUs");
            out.iter_mut().for_each(|b| *b = bytes / gpus as u64);
        }
    }
    Ok(out)
}

/// Non-expert weights of each coordinator GPU.
pub fn coordinator_weights(cfg: &Ernie55FlashConfig, checkpoint: &Checkpoint, gpus: usize, drafter: bool)
    -> Result<Vec<CoordinatorWeights>> {
    let mut out = vec![CoordinatorWeights::default(); gpus];
    for (rank, slot) in out.iter_mut().enumerate() {
        let plan = super::projections::TargetWeightPlan::read(cfg, checkpoint, rank, gpus)?;
        // Embedding is a view of this backing, not a second device allocation.
        slot.embedding = plan.tensors.get("model.embed_tokens.weight").map_or(0, |t| t.bytes() as u64);
        slot.target = plan.arena.bytes() as u64 - slot.embedding;
        let mut strides = plan.linears.iter()
            .filter(|(name, _)| name.ends_with(".self_attn.kv_a_proj_with_mqa"))
            .map(|(_, l)| l.shape[0]);
        slot.mla_stride = strides.next().context("ERNIE target rank lacks MLA KV-A")?;
        ensure!(matches!(slot.mla_stride,576|640) && strides.all(|stride| stride == slot.mla_stride),
            "ERNIE target rank has inconsistent native KV-A stride");
    }
    if drafter {
        for tensor in &checkpoint.tensors {
            let name = tensor.meta.name.as_str();
            if !name.starts_with(super::weights::MTP_PREFIX) || expert_member(name).is_some() { continue; }
            for (slot, bytes) in out.iter_mut().zip(tensor_charges(cfg, checkpoint, name, tensor.meta.byte_length, gpus)?) {
                slot.drafter += bytes;
            }
        }
    }
    Ok(out)
}

/// A layout request.
#[derive(Debug, Clone)]
pub struct FitRequest {
    /// CUDA-reported bytes of each coordinator GPU (1 or 2).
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
    /// Prefill rows live at once (unit rows x waves).
    pub prefill_rows: u64,
    /// Maximum rows in one ordinary unit or decode batch; HCA writes the
    /// new SWA rows to disjoint staging records before committing its ring.
    pub stage_rows: usize,
    /// Device mark slots (the shared prefix cache controls retention).
    pub prefix_mark_slots: usize,
    /// Named per-GPU reserve items (`FAMILY_RESERVE`, release padding).
    pub reserve: Vec<Item>,
}

/// A solved layout.
#[derive(Debug, Clone, PartialEq)]
pub struct Fit {
    pub devices: Vec<DeviceLayout>,
    pub pool_tokens: u64,
    pub onboarded: usize,
    pub notes: Vec<String>,
}

const GIB: f64 = (1u64 << 30) as f64;

/// Solve one layout, or the reason it cannot be placed.
pub fn solve(cfg: &Ernie55FlashConfig, checkpoint: &Checkpoint, experts: &ExpertInventory, request: &FitRequest)
    -> Result<Fit, String> {
    solve_inner(cfg, checkpoint, experts, request).map_err(|error| format!("{error:#}"))
}

fn solve_inner(cfg: &Ernie55FlashConfig, checkpoint: &Checkpoint, experts: &ExpertInventory, request: &FitRequest)
    -> Result<Fit> {
    let gpus = request.gpu_bytes.len();
    let ranks = request.spark_bytes.len();
    ensure!(matches!(gpus, 1 | 2), "ERNIE 5.5 Flash needs one or two coordinator GPUs, not {gpus}");
    ensure!(ranks <= MAX_SPARKS, "ERNIE 5.5 Flash supports at most {MAX_SPARKS} Spark ranks, not {ranks}");
    ensure!(!(gpus == 2 && ranks > 0),
        "ERNIE 5.5 Flash layouts are 2 RTX with every routed layer on the pair (0 Sparks) or 1 RTX + Sparks; \
         2 RTX + {ranks} Sparks has no TP2-coordinator Spark executor plan yet");
    ensure!(gpus == 2 || ranks > 0,
        "one RTX cannot hold the {:.2} GiB of routed experts; add Spark ranks or a second RTX",
        experts.target_bytes() as f64 / GIB);
    let routed = cfg.routed_layers();
    ensure!(routed.iter().all(|layer| experts.target.contains_key(layer)) && experts.target.len() == routed.len(),
        "checkpoint routed-expert layers {:?} differ from the configured routed layers {}..{}",
        experts.target.keys().collect::<Vec<_>>(), cfg.first_dense, cfg.layers);
    let intermediate = cfg.moe_intermediate;

    let weights = coordinator_weights(cfg, checkpoint, gpus, request.drafter)?;
    let kv: Vec<KvAdmission> = (0..gpus).map(|gpu| KvAdmission::new(cfg, gpu, gpus, request.drafter, request.formats)).collect();
    let mut devices = Vec::new();
    let mut fixed = Vec::new();
    for gpu in 0..gpus {
        let arch = crate::placement::ArchContext::coordinator(request.gpu_bytes[gpu], None);
        let w = weights[gpu];
        let draft_experts: u64 = if !request.drafter { 0 } else if gpus == 1 {
            experts.draft_bytes()
        } else {
            experts.draft.values().map(|l| l.rank_bytes(intermediate / 2, intermediate)).sum::<Result<u64>>()?
        };
        let vocab_share = cfg.vocab.div_ceil(gpus) as u64;
        let context = usize::try_from(if request.pool.context.required() == 0 {
            request.pool.context.maximum
        } else { request.pool.context.required() })?;
        let mla_unit = super::execution::mla_unit_layout(request.stage_rows, context, w.mla_stride)?;
        let target_cache = super::execution::TargetCacheGeometry::new(cfg, gpu, gpus,
            1, SLOT_CAPACITY as usize, request.prefix_mark_slots, request.formats)?;
        let mut items = vec![
            Item::new(Category::Embedding, "embedding", "bf16", w.embedding, Basis::Exact),
            Item::new(Category::Weights, "target core", checkpoint.core_view().name(), w.target, Basis::Exact),
            Item::new(Category::Drafter, "dSpark drafter core", checkpoint.core_view().name(), w.drafter, Basis::Exact),
            Item::new(Category::Drafter, "dSpark drafter experts", "exl3-k4-mul1", draft_experts, Basis::Exact),
            Item::new(Category::Kv, "HCA SWA-128 rings", "584 B records", SLOT_CAPACITY * kv[gpu].swa_ring_bytes(), Basis::Formula),
            Item::new(Category::Kv, "HCA compressor pending planes", "f32", SLOT_CAPACITY * kv[gpu].pending_bytes(), Basis::Formula),
            Item::new(Category::Kv, "HCA SWA unit staging", "584 B records", target_cache.swa_stage_bytes(request.stage_rows), Basis::Formula),
            Item::new(Category::Kv, "exact prefix marks", "SWA + both pending planes", target_cache.snapshot_bytes(), Basis::Formula),
            Item::new(Category::Kv, "dSpark context rings", request.formats.draft.label(), SLOT_CAPACITY * kv[gpu].dspark_ring_bytes(), Basis::Formula),
            Item::new(Category::Runtime, "CUDA context + cuBLAS", "", arch.context_bytes + arch.cublas_bytes, Basis::Calibrated),
            Item::new(Category::Workspace, "MLA-DSA section workspace", "E3 fixed-stride selector + projections + metadata", mla_unit.bytes() as u64, Basis::Exact),
            Item::new(Category::Workspace, "target phase tables", "plain MLA + target YaRN", super::execution::target_phase_bytes(context) as u64, Basis::Exact),
            Item::new(Category::Workspace, "F32 head logits", "f32", u64::from(request.decode_rows) * vocab_share * 4, Basis::Formula),
            Item::new(Category::Workspace, "prefill activations (estimate)", "", request.prefill_rows * PREFILL_ROW_BYTES / gpus as u64, Basis::Estimated),
            Item::new(Category::Runtime, "decode graphs (estimate)", "", DECODE_GRAPH_BYTES, Basis::Estimated)
                .with_lifetime(ItemLifetime::PostReadyReserve),
        ];
        items.extend(request.reserve.iter().cloned());
        items.retain(|item| item.bytes > 0);
        fixed.push(items.iter().map(|i| i.bytes).sum::<u64>());
        devices.push(DeviceLayout { kind: DeviceKind::Rtx, index: gpu as u32, capacity_bytes: request.gpu_bytes[gpu],
            worker_budget_bytes: 0, items, kv_tokens: 0 });
    }

    // Routed layers resident on the coordinator(s).
    let gpu_layer_bytes = |layer: usize| -> Result<u64> {
        let l = experts.target[&layer];
        if gpus == 2 { l.rank_bytes(intermediate / 2, intermediate) } else { Ok(l.whole()) }
    };
    let free = |gpu: usize, used: u64| request.gpu_bytes[gpu] as i128 - used as i128;
    // The one shared pool policy (`placement::prepare_pool`) over each GPU's free bytes.
    let policy = |memory: Vec<crate::placement::PoolMemory>| crate::placement::prepare_pool(
        crate::placement::PoolFacts { memory, unit_rows: UNIT_TOKENS, ..request.pool.clone() })
        .map_err(|error| anyhow::anyhow!("KV pool policy: {error}"));
    let memory = |fixed: &[u64]| (0..gpus).map(|gpu| crate::placement::PoolMemory {
        available_bytes: u64::try_from(free(gpu, fixed[gpu]).max(0)).unwrap_or(0),
        bytes_per_unit: kv[gpu].unit_bytes() }).collect::<Vec<_>>();
    // Onboarding reserves the pool the layout is sized for: an explicit pool, else the target.
    let sized = policy(memory(&fixed))?;
    let target = sized.requested().unwrap_or(sized.target());
    let onboarded = if ranks == 0 {
        for gpu in 0..gpus {
            fixed[gpu] += routed.iter().map(|&l| gpu_layer_bytes(l)).sum::<Result<u64>>()?;
        }
        routed.len()
    } else {
        // GPU0 only: the pool target first, then whole layers in what is left.
        let after_pool = free(0, fixed[0] + kv[0].pool_bytes(target));
        let layer = gpu_layer_bytes(routed[0])?;
        let fit = if after_pool > 0 { (after_pool as u64 / layer) as usize } else { 0 }.min(routed.len());
        let onboarded = match request.onboard { Onboard::Auto => fit, Onboard::Layers(n) => n };
        ensure!(onboarded <= routed.len(), "RTX_EXPERT_LAYERS={onboarded} exceeds the {} routed layers", routed.len());
        fixed[0] += routed[..onboarded].iter().map(|&l| gpu_layer_bytes(l)).sum::<Result<u64>>()?;
        onboarded
    };
    // The pool grows into what the fixed layout leaves, up to the policy maximum.
    let pool = policy(memory(&fixed))?;
    let available = pool.ceiling();
    let pool_tokens = pool.max().map_or(available, |max| available.min(max));
    ensure!(pool.floor() <= pool_tokens,
        "{} holds a {available}-token pool after weights, {onboarded} onboarded routed layers and reserves; \
         the layout needs at least {}",
        if gpus == 2 { "each coordinator GPU" } else { "the coordinator GPU" }, pool.floor());

    for (gpu, device) in devices.iter_mut().enumerate() {
        let k = &kv[gpu];
        if gpus == 2 || onboarded > 0 {
            let layers = if ranks == 0 { routed.len() } else { onboarded };
            let bytes = routed[..layers].iter().map(|&l| gpu_layer_bytes(l)).sum::<Result<u64>>()?;
            device.items.push(Item::new(Category::Experts, format!("routed experts ({layers} layers{})",
                if gpus == 2 { ", TP2" } else { "" }), "exl3-k4-mul1", bytes, Basis::Exact));
        }
        device.items.push(Item::new(Category::Kv, "MLA-DSA records", request.formats.mla.label(), k.mla_bytes(pool_tokens), Basis::Formula));
        device.items.push(Item::new(Category::Kv, "DSA indexer keys", "fp8 132 B", k.indexer_bytes(pool_tokens), Basis::Formula));
        device.items.push(Item::new(Category::Kv, "HCA compressed pages", "1,728 B / 256 tokens", k.hca_bytes(pool_tokens), Basis::Formula));
        device.items.retain(|item| item.bytes > 0);
        device.kv_tokens = pool_tokens;
    }

    // Spark ranks: TP-N slices of every routed layer the coordinator does not hold.
    for rank in 0..ranks {
        let bytes = routed[onboarded..].iter().map(|&layer| {
            let shard = spark_shard(cfg, layer, ranks, rank)?;
            experts.target[&layer].rank_bytes(shard.width, intermediate)
        }).sum::<Result<u64>>()?;
        devices.push(DeviceLayout { kind: DeviceKind::Spark, index: rank as u32,
            capacity_bytes: request.spark_bytes[rank], worker_budget_bytes: request.spark_bytes[rank], kv_tokens: 0,
            items: vec![Item::new(Category::Experts, format!("routed experts TP{ranks} rank {rank}"), "exl3-k4-mul1",
                bytes, Basis::Exact)] });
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
    Ok(Fit { devices, pool_tokens, onboarded, notes })
}
