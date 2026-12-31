//! Bundled DFly2 checkpoint geometry and its separately retired weight arenas.
use std::collections::BTreeMap;

use anyhow::{ensure, Context, Result};
use cuteafd_core::DType;
use cuteafd_ffi::fitq2_fq6_rot64::{self, Fitq2Fq6Rot64Spec, Phase};

use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
use cuteafd_loader_io::formats::exl3_storage::Exl3Codebook;
use cuteafd_loader_placement::{formats::trellis_core::CoreProjection, formats::trellis_core::CoreSplit, formats::trellis_core::CoreWeightLayout};
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;

use cuteafd_loader_io::formats::fitq2::{fq6_vision_payload_bytes, Kind, Record, FITQ2_FQ6_MARKER};
use cuteafd_loader_placement::formats::fitq2::{dense_staging_arena_layout, plan_dense_projection, DenseProjectionStaging};
use cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout;
use cuteafd_loader_placement::plan::fitq_prefill::Policy;
use super::fitq2::dense::ProgramKey;
use super::{DflyCorrection, Hy4DflyConfig, Hy4FlashConfig};

pub const PREFIX: &str = "model.dfly_layers.";
pub const ARENA_ID: &str = "hy4_flash/dfly2/gpu0";

/// The installed BF16 and MUL1 programs cover this FFN width. The real header
/// is still checked below (including the EXL3 logical geometry).
pub const MLP_WIDTH: usize = 9216;
/// The logit correction's installed programs: its rank and the block rows that have a scale.
pub const LOGIT_RANK: usize = 128;
pub const LOGIT_SLOTS: usize = 7;
/// Rows of the shared LM head's logits buffer; a logit correction needs all of a request's rows at once.
pub const HEAD_ROWS: usize = super::execution::HEAD_TILE_ROWS;
/// The longest supported draft block.
pub const MAX_BLOCK: usize = 7;
/// All admitted Hy4 request slots may have a proposal in the same round.
pub const MAX_BATCH: usize = 64;

pub fn arena_id(rank: usize) -> String {
    format!("hy4_flash/dfly2/gpu{rank}")
}

pub fn workspace_id(rank: usize, tp: usize) -> String {
    if tp == 1 {
        "hy4_flash/dfly2/workspace".to_owned()
    } else {
        format!("hy4_flash/dfly2/workspace/gpu{rank}")
    }
}

pub fn trellis_id(rank: usize, tp: usize) -> String {
    if tp == 1 {
        "hy4_flash/dfly2/trellis".to_owned()
    } else {
        format!("hy4_flash/dfly2/trellis/gpu{rank}")
    }
}

/// The draft attention program lays out at most 16 resident partials per launched row across 32 heads. Its manifest
/// lists the six rows per request it was exported with; the program itself takes any number.
pub fn attention_scratch_bytes(block_rows: usize, slots: usize, tp: usize) -> usize {
    (block_rows * 32 * 16 * (512 * 2 + 4) / tp) * slots
}

pub fn verify_key_bytes(cfg: &Hy4FlashConfig, rows: usize, owned_dsa: usize) -> usize {
    owned_dsa * rows * cfg.indexer_head_dim * 2
}

pub fn matrix_split(suffix: &str) -> CoreSplit {
    match suffix {
        "self_attn.q_b_proj"
        | "self_attn.kv_b_proj"
        | "self_attn.linear_gate"
        | "mlp.gate_proj"
        | "mlp.up_proj" => CoreSplit::Output,
        "self_attn.o_proj" | "mlp.down_proj" => CoreSplit::Input,
        _ => CoreSplit::Whole,
    }
}

pub fn matrix_shapes(cfg: &Hy4FlashConfig, layer: usize) -> [(&'static str, [usize; 2]); 9] {
    let a = cfg.attention(layer);
    let h = cfg.hidden;
    [
        ("self_attn.q_a_proj", [cfg.q_lora_rank, h]),
        (
            "self_attn.q_b_proj",
            [a.heads * a.qk_head_dim(), cfg.q_lora_rank],
        ),
        (
            "self_attn.kv_a_proj_with_mqa",
            [cfg.kv_lora_rank + a.qk_rope_dim, h],
        ),
        (
            "self_attn.kv_b_proj",
            [a.heads * (a.qk_nope_dim + a.v_head_dim), cfg.kv_lora_rank],
        ),
        ("self_attn.linear_gate", [a.heads * a.v_head_dim, h]),
        ("self_attn.o_proj", [h, a.heads * a.v_head_dim]),
        ("mlp.gate_proj", [MLP_WIDTH, h]),
        ("mlp.up_proj", [MLP_WIDTH, h]),
        ("mlp.down_proj", [h, MLP_WIDTH]),
    ]
}

/// The norms of one drafter layer.
fn layer_norms(cfg: &Hy4FlashConfig) -> [(&'static str, usize); 5] {
    [
        ("input_layernorm.weight", cfg.hidden),
        ("post_attention_layernorm.weight", cfg.hidden),
        ("self_attn.q_a_layernorm.weight", cfg.q_lora_rank),
        ("self_attn.kv_a_layernorm.weight", cfg.kv_lora_rank),
        ("self_attn.post_proj_norm.weight", cfg.hidden),
    ]
}

/// The drafter's tensors outside its layers. The pinned vendor proposal path explicitly skips
/// [`CONFIDENCE_HEAD`]: shared history calibrates from verifier outcomes, as for unscored MTP.
fn shared_shapes(text: &Hy4FlashConfig, cfg: &Hy4DflyConfig) -> Vec<(&'static str, Vec<usize>)> {
    let h = text.hidden;
    let mut out = vec![
        ("mtp_fusion.enorm.weight", vec![h]),
        ("mtp_fusion.hnorm.weight", vec![h]),
        ("mtp_fusion.eh_proj.weight", vec![h, 2 * h]),
        ("final_norm.weight", vec![h]),
    ];
    out.extend(FUSION_GATES[..cfg.fused_rows].iter().map(|&gate| (gate, vec![h])));
    out.extend(match cfg.correction {
        DflyCorrection::Hidden => vec![
            ("hidden_correction.hidden_norm.weight", vec![h]),
            ("hidden_correction.embed_norm.weight", vec![h]),
            ("hidden_correction.gate_proj.weight", vec![h, 2 * h]),
            ("hidden_correction.up_proj.weight", vec![h, 2 * h]),
            ("hidden_correction.down_proj.weight", vec![h, h]),
        ],
        DflyCorrection::Logit => vec![
            ("logit_correction.hidden_norm.weight", vec![h]),
            ("logit_correction.embed_norm.weight", vec![h]),
            ("logit_correction.gate_proj.weight", vec![h, 2 * h]),
            ("logit_correction.up_proj.weight", vec![h, 2 * h]),
            ("logit_correction.down_proj.weight", vec![LOGIT_RANK, h]),
            ("logit_correction.out_proj.weight", vec![text.vocab_size, LOGIT_RANK]),
            (SLOT_SCALE, vec![LOGIT_SLOTS]),
        ],
    });
    out
}

/// The gate of each leading block row that receives the target's hidden state.
pub const FUSION_GATES: [&str; 3] = ["mtp_fusion.gate", "mtp_fusion.gate1", "mtp_fusion.gate2"];

/// One factor per block row. The gate program scales by channel, so each factor is repeated `LOGIT_RANK` times on the GPU.
pub const SLOT_SCALE: &str = "logit_correction.slot_scale";

/// Drafter tensors a checkpoint may hold and no program reads.
pub const CONFIDENCE_HEAD: &str = "model.dfly_layers.confidence_head.";

/// Every tensor [`DraftWeights::plan`] reads, with its shape. All are BF16 in an unencoded drafter.
pub fn tensor_shapes(text: &Hy4FlashConfig, cfg: &Hy4DflyConfig) -> BTreeMap<String, Vec<usize>> {
    let mut out = BTreeMap::new();
    for (stage, &layer) in cfg.target_kv_layers.iter().enumerate() {
        for (suffix, shape) in matrix_shapes(text, layer) {
            out.insert(format!("{PREFIX}{stage}.{suffix}.weight"), shape.to_vec());
        }
        for (suffix, width) in layer_norms(text) {
            out.insert(format!("{PREFIX}{stage}.{suffix}"), vec![width]);
        }
        out.insert(format!("{PREFIX}{stage}.self_attn.learnable_sink_param"), vec![text.attention(layer).heads]);
    }
    out.extend(shared_shapes(text, cfg).into_iter().map(|(suffix, shape)| (format!("{PREFIX}{suffix}"), shape)));
    out
}

/// All rank-local kv_a projections see the same rows. The decode program
/// uses a fixed split count across the full 64-request, 7-row proposal range.
pub const KV_A_FQ6: Fitq2Fq6Rot64Spec = Fitq2Fq6Rot64Spec {
    k: 3072, n: 576, min_rows: MAX_BATCH * MAX_BLOCK, phase: Phase::Decode,
    precision: "a8", live_rows: false,
};

pub fn kv_a_spec(decode: Policy) -> Fitq2Fq6Rot64Spec {
    Fitq2Fq6Rot64Spec { precision: if decode.dense() { "a8" } else { "a16" }, ..KV_A_FQ6 }
}

/// Only matrices in the DFly2.1 block, fusion and low-rank correction
/// have packed programs. The vocabulary projection always stays exact.
pub(super) fn check_fq6(cfg: &Hy4DflyConfig, name: &str, shape: &[usize], record: &Record) -> Result<()> {
    ensure!(cfg.correction == DflyCorrection::Logit && cfg.layers == 5,
        "an encoded drafter has no programs outside DFly2.1");
    let found = || match &record.kind {
        Kind::Linear { marker, .. } => format!("{} H128 {:?}", cuteafd_loader_plan::plan::fitq2::code_name(*marker), record.shape),
        Kind::Fq6Rot64 { .. } => format!("fq6 H128/H64 {:?}", record.shape),
        kind => format!("{kind:?} {:?}", record.shape),
    };
    if name.ends_with(".self_attn.kv_a_proj_with_mqa.weight") {
        ensure!(matches!(record.kind, Kind::Fq6Rot64 { .. })
            && record.shape == shape && shape == [KV_A_FQ6.n, KV_A_FQ6.k],
            "{name}: expected DFly2.1 fq6 H128/H64 at [576, 3072], found {}", found());
        return Ok(());
    }
    ensure!(matches!(record.kind, Kind::Linear { marker: FITQ2_FQ6_MARKER, .. })
        && record.shape == shape && shape.len() == 2 && shape.iter().all(|n| n % 128 == 0)
        && !name.ends_with(".logit_correction.out_proj.weight"),
        "{name}: expected a DFly2.1 fq6 H128 projection at {shape:?}, found {}", found());
    Ok(())
}

fn fitq_source(checkpoint: &Checkpoint, cfg: &Hy4DflyConfig, name: &str, shape: &[usize],
    split: CoreSplit, rank: usize, tp: usize) -> Result<Option<DenseProjectionStaging>> {
    let Some(manifest) = checkpoint.view.as_ref().and_then(|view| view.fitq2()) else { return Ok(None) };
    let record = manifest.records.get(name).with_context(|| format!("missing DFly2 record {name}"))?;
    if record.kind == Kind::Exact { return Ok(None); }
    check_fq6(cfg, name, shape, record)?;
    let side = if tp == 2 && split == CoreSplit::Input { TrellisSide::Input } else { TrellisSide::Output };
    Ok(Some(plan_dense_projection(manifest, name, side, rank, tp, None)?))
}

#[derive(Debug, Clone)]
pub struct DraftWeights {
    pub rank: usize,
    pub tp: usize,
    pub arena: WeightArenaLayout,
    /// K8 MUL1 projections retained in their native storage format.
    pub native: BTreeMap<String, CoreWeightLayout>,
    /// K8 sources for load-time conversion into the arena's absorbed BF16 views.
    pub absorbed: BTreeMap<String, CoreProjection>,
    /// FITQ matrices staged directly into this rank's packed arena.
    pub fitq: Vec<DenseProjectionStaging>,
    /// Replicated unpadded kv_a matrices, one stem per stage.
    pub fitq_rot64: Vec<String>,
    /// As for the target, absorbed MLA retains only the W_UK/W_UV views.
    pub fitq_absorbed: BTreeMap<String, DenseProjectionStaging>,
}

impl DraftWeights {
    /// `checkpoint` supplies DFly2's selected header inventory, not a side manifest.
    pub fn plan(
        checkpoint: &Checkpoint,
        text: &Hy4FlashConfig,
        cfg: &Hy4DflyConfig,
        core: &BTreeMap<String, CoreProjection>,
    ) -> Result<Self> {
        Self::plan_rank(checkpoint, text, cfg, core, 0, 1)
    }

    /// Plan one rank's DFly2 weight arena for TP1 (`tp = 1`) or TP2 (`tp = 2`).
    /// Shards attention heads (`q_b`, `kv_b`, `linear_gate`, `o_proj`, sinks) and
    /// MLP neurons (`gate`, `up`, `down`); replicates norms, `q_a`, and `kv_a`;
    /// keeps `mtp_fusion`, the correction, and `final_norm` on lead rank 0.
    pub fn plan_rank(
        checkpoint: &Checkpoint,
        text: &Hy4FlashConfig,
        cfg: &Hy4DflyConfig,
        core: &BTreeMap<String, CoreProjection>,
        rank: usize,
        tp: usize,
    ) -> Result<Self> {
        ensure!(
            matches!(tp, 1 | 2) && rank < tp,
            "DFly2 supports TP1 or TP2 rank geometry, got rank {rank}/{tp}"
        );
        cfg.validate_serving(text)?;
        let mut views = BTreeMap::new();
        let mut native = BTreeMap::new();
        let mut absorbed = BTreeMap::new();
        let mut fitq = Vec::new();
        let mut fitq_rot64 = Vec::new();
        let mut fitq_absorbed = BTreeMap::new();
        for (stage, &layer) in cfg.target_kv_layers.iter().enumerate() {
            for (suffix, shape) in matrix_shapes(text, layer) {
                let stem = format!("{PREFIX}{stage}.{suffix}");
                let split = matrix_split(suffix);
                let eff_ranks = if split == CoreSplit::Whole { 1 } else { tp };
                let eff_rank = if split == CoreSplit::Whole { 0 } else { rank };
                let name = format!("{stem}.weight");
                if suffix == "self_attn.kv_a_proj_with_mqa" {
                    if let Some(record) = checkpoint.view.as_ref().and_then(|v| v.fitq2())
                        .and_then(|manifest| manifest.records.get(&name)).filter(|r| r.kind != Kind::Exact)
                    {
                        check_fq6(cfg, &name, &shape, record)?;
                        let [n, k] = shape;
                        views.insert(format!("{stem}.trellis"), fq6_vision_payload_bytes(k, n)?);
                        views.insert(format!("{stem}.suh"), k * 2);
                        views.insert(format!("{stem}.svh"), n * 2);
                        fitq_rot64.push(stem);
                        continue;
                    }
                }
                if let Some(source) = fitq_source(checkpoint, cfg, &name, &shape, split, eff_rank, eff_ranks)? {
                    if suffix == "self_attn.kv_b_proj" {
                        views.insert(name, source.local_shape.iter().product::<usize>() * 2);
                        fitq_absorbed.insert(stem, source);
                    } else {
                        views.extend(source.arena_regions());
                        fitq.push(source);
                    }
                } else if let Some(projection) = core.get(&stem) {
                    ensure!(
                        projection.shape == shape
                            && projection.bits == 8
                            && projection.codebook == Exl3Codebook::Mul1,
                        "{stem}: DFly2 expects K8 MUL1 at {shape:?}"
                    );
                    if suffix == "self_attn.kv_b_proj" {
                        ensure!(
                            shape[0] % eff_ranks == 0,
                            "{stem}: output dim {} does not divide TP{eff_ranks}",
                            shape[0]
                        );
                        // Same exception as the target: absorbed MLA needs both W_UK
                        // and W_UV. Only the packed BF16 backing remains resident.
                        views.insert(
                            format!("{stem}.weight"),
                            (shape[0] / eff_ranks) * shape[1] * 2,
                        );
                        absorbed.insert(stem, projection.clone());
                    } else {
                        let side = if eff_ranks == 2 && split == CoreSplit::Input {
                            TrellisSide::Input
                        } else {
                            TrellisSide::Output
                        };
                        let layout = CoreWeightLayout::new(projection, side, eff_rank, eff_ranks)?;
                        views.extend(layout.arena_tensors(&stem)?);
                        native.insert(stem, layout);
                    }
                } else {
                    let full_bytes = validate_bf16(checkpoint, &name, &shape)?;
                    ensure!(
                        match split {
                            CoreSplit::Output => shape[0] % eff_ranks == 0,
                            CoreSplit::Input => shape[1] % eff_ranks == 0,
                            CoreSplit::Whole => true,
                        },
                        "{name}: shape {shape:?} does not divide TP{eff_ranks}"
                    );
                    views.insert(name, full_bytes / eff_ranks);
                }
            }
            for (suffix, width) in layer_norms(text) {
                add_bf16(
                    checkpoint,
                    &mut views,
                    format!("{PREFIX}{stage}.{suffix}"),
                    &[width],
                )?;
            }
            let name = format!("{PREFIX}{stage}.self_attn.learnable_sink_param");
            let heads = text.attention(layer).heads;
            ensure!(
                heads % tp == 0,
                "{name}: heads {heads} do not divide TP{tp}"
            );
            validate_bf16(checkpoint, &name, &[heads])?;
            // The shared sink/UV program takes F32; expanding BF16 is exact.
            views.insert(name, (heads / tp) * 4);
        }
        if rank == 0 {
            for (suffix, shape) in shared_shapes(text, cfg) {
                let name = format!("{PREFIX}{suffix}");
                if let Some(source) = fitq_source(checkpoint, cfg, &name, &shape, CoreSplit::Whole, 0, 1)? {
                    views.extend(source.arena_regions());
                    fitq.push(source);
                    continue;
                }
                add_bf16(checkpoint, &mut views, name, &shape)?;
                if suffix == SLOT_SCALE {
                    views.insert(format!("{PREFIX}{suffix}"), LOGIT_SLOTS * LOGIT_RANK * 2);
                }
            }
        }
        Ok(Self {
            rank,
            tp,
            arena: WeightArenaLayout::new(arena_id(rank), views)?,
            native,
            absorbed,
            fitq,
            fitq_rot64,
            fitq_absorbed,
        })
    }
}

fn validate_bf16(checkpoint: &Checkpoint, name: &str, shape: &[usize]) -> Result<usize> {
    let header = checkpoint
        .header(name)
        .with_context(|| format!("DFly2 lacks {name}"))?;
    ensure!(
        header.dtype == DType::Bf16 && header.shape == shape,
        "{name}: DFly2 expects BF16 {shape:?}, found {:?} {:?}",
        header.dtype,
        header.shape
    );
    let expected = shape.iter().product::<usize>() * 2;
    ensure!(
        header.byte_length == expected as u64,
        "{name}: DFly2 BF16 payload extent differs from {shape:?}"
    );
    Ok(expected)
}

fn add_bf16(
    checkpoint: &Checkpoint,
    views: &mut BTreeMap<String, usize>,
    name: String,
    shape: &[usize],
) -> Result<()> {
    let bytes = validate_bf16(checkpoint, &name, shape)?;
    views.insert(name, bytes);
    Ok(())
}

/// Named scratch for all admitted request blocks on one rank. Target taps are
/// indexed by slot and provisional row; one latent staging slab is reused across layers.
pub fn workspace(
    cfg: &Hy4DflyConfig,
    text: &Hy4FlashConfig,
    kv: cuteafd_core::MlaKvLayout,
    slots: usize,
    verify_rows: usize,
    attention_scratch: usize,
) -> Result<WeightArenaLayout> {
    workspace_rank(cfg, text, kv, slots, verify_rows, attention_scratch, 0, 1, false)
}

pub fn workspace_with_context(
    cfg: &Hy4DflyConfig,
    text: &Hy4FlashConfig,
    kv: cuteafd_core::MlaKvLayout,
    slots: usize,
    verify_rows: usize,
    attention_scratch: usize,
    context_split: bool,
) -> Result<WeightArenaLayout> {
    workspace_rank(cfg, text, kv, slots, verify_rows, attention_scratch, 0, 1, context_split)
}

#[allow(clippy::too_many_arguments)]
pub fn workspace_rank(
    cfg: &Hy4DflyConfig,
    text: &Hy4FlashConfig,
    kv: cuteafd_core::MlaKvLayout,
    slots: usize,
    verify_rows: usize,
    attention_scratch: usize,
    rank: usize,
    tp: usize,
    context_split: bool,
) -> Result<WeightArenaLayout> {
    ensure!(
        matches!(tp, 1 | 2) && rank < tp,
        "DFly2 workspace rank {rank}/{tp} invalid"
    );
    ensure!(
        (1..=MAX_BATCH).contains(&slots),
        "DFly2 draft batch exceeds installed capacity"
    );
    let block = cfg.block_rows();
    let r = slots * block;
    let h = text.hidden;
    let heads = text.sparse_heads / tp;
    let mlp_width = MLP_WIDTH / tp;
    let k = cfg.target_index_topk;
    let record = kv.record_bytes();
    let recall = cfg.layers * k * 4;
    let mut planes: Vec<(&str, usize)> = vec![
        // [rows,3] M-RoPE positions (text rows repeat one position on every axis).
        ("positions", r * 24),
        ("write_slots", r * 8),
        ("page_table", r * (k + block) * 4),
        ("lengths", r * 4),
        ("cu", (r + 1) * 4),
        ("kv", slots * (k + block) * record),
        ("state", r * h * 2),
        ("residual", r * h * 2),
        ("norm", r * h * 2),
        ("delta", r * h * 2),
        ("q_a", r * text.q_lora_rank * 2),
        ("q_norm", r * text.q_lora_rank * 2),
        ("kv_a", r * record.max(1280)),
        ("kv_padded", r * 1280),
        ("q_b", r * heads * 256 * 2),
        ("query", r * heads * 576 * 2),
        ("gate", r * heads * 256 * 2),
        ("uv", r * heads * 256 * 2),
        ("attn", r * heads * 512 * 2),
        ("lse", r * heads * 4),
        ("attn_scratch", attention_scratch.max(256)),
        ("gate_ffn", r * mlp_width * 2),
        ("up_ffn", r * mlp_width * 2),
        ("act", r * mlp_width * 2),
        ("tap_recall", slots * recall),
        ("verify_recall", verify_rows * recall),
    ];
    if context_split {
        planes.push(("tap_recall_peer", slots * recall));
        planes.push(("verify_recall_peer", verify_rows * recall));
    }
    if tp == 2 {
        planes.extend([("delta_f32", r * h * 4), ("delta_sum_f32", r * h * 4)]);
    }
    if rank == 0 {
        planes.extend([
            ("ids", r * 4),
            ("joined", slots * h * 4),
            ("anchor_ids", slots * 4),
            ("anchor", slots * h * 2),
            ("features", slots * h * 2),
            ("join_left", slots * h * 2),
            ("join_right", slots * h * 2),
            ("greedy_ids", r * 4),
            ("greedy_scores", r * 4),
            ("tap_hidden", slots * h * 2),
            ("verify_hidden", verify_rows * h * 2),
        ]);
        if cfg.correction == DflyCorrection::Logit {
            planes.extend([
                ("logit_low", slots * LOGIT_RANK * 2),
                ("logit_zero", slots * LOGIT_RANK * 2),
                ("logit_scaled", slots * LOGIT_RANK * 2),
                ("logit_delta", slots.min(HEAD_ROWS / cfg.num_speculative_tokens) * text.vocab_size * 4),
                ("logit_sum", slots.min(HEAD_ROWS / cfg.num_speculative_tokens) * text.vocab_size * 4),
            ]);
        }
    }
    WeightArenaLayout::new(
        workspace_id(rank, tp),
        planes.into_iter().map(|(name, bytes)| (name.into(), bytes)),
    )
}

impl DraftWeights {
    fn native_scratch(
        &self,
        rows: usize,
    ) -> Result<Option<cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout>> {
        let mut merged: Option<cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout> = None;
        for layout in self.native.values() {
            let next = cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout::for_weight(layout, rows)?;
            if let Some(old) = &mut merged {
                old.merge(&next)?;
            } else {
                merged = Some(next);
            }
        }
        Ok(merged)
    }
}

#[derive(Clone, Debug)]
pub struct RankAdmission {
    pub rank: usize,
    pub weights: DraftWeights,
    pub workspace: WeightArenaLayout,
    pub trellis: Option<ProjectionScratchLayout>,
    pub fitq_decode: Option<Policy>,
    pub conversion_requests: Vec<u64>,
}

impl RankAdmission {
    fn needs_fitq(&self) -> bool {
        !self.weights.fitq.is_empty() || !self.weights.fitq_rot64.is_empty() || !self.weights.fitq_absorbed.is_empty()
    }

    pub fn trellis_bytes(&self) -> Result<u64> {
        ensure!(!self.needs_fitq() || self.fitq_decode.is_some(), "DFly2.1 programs must be bound before placement");
        Ok(self.trellis.as_ref().map(|s| s.packed_bytes()).transpose()?.unwrap_or(0) as u64)
    }
}

#[derive(Clone, Debug)]
pub struct Admission {
    pub tp: usize,
    pub slots: usize,
    pub block_rows: usize,
    pub ranks: Vec<RankAdmission>,
    verify_bytes_per_layer: usize,
}

impl Admission {
    pub fn needs_fitq(&self) -> bool {
        self.ranks.iter().any(RankAdmission::needs_fitq)
    }

    /// The input program owns counters for the widest consumer of each K in
    /// the installed union. Size the serialized slot from that ABI, not local N.
    pub fn bind_fitq_programs(&mut self, programs: &serde_json::Value, decode: Policy) -> Result<()> {
        use cuteafd_ffi::dense_trellis::{validate_fitq_abi, validate_package_a8_decode,
            validate_package_geometry_bits, TrellisDType, FITQ_A8_DECODE_MAX_ROWS};
        validate_fitq_abi(programs)?;
        let rows = self.draft_rows();
        let stripe = rows.min(FITQ_A8_DECODE_MAX_ROWS);
        let mut seen = BTreeMap::new();
        for rank in &mut self.ranks {
            if !rank.needs_fitq() { continue; }
            let weights = &rank.weights;
            if !weights.fitq_rot64.is_empty() {
                let (_, _, scratch) = fitq2_fq6_rot64::validate_manifest_entry(programs, kv_a_spec(decode))?;
                // The H64 kernel writes 576 columns directly. No K8 padding plane.
                let planes = rank.workspace.views().iter()
                    .filter(|(name, _)| !matches!(name.as_str(), "kv_padded" | "kv_a_fq6_scratch"))
                    .map(|(name, v)| (name.clone(), v.bytes()));
                rank.workspace = WeightArenaLayout::new(rank.workspace.id(), planes.chain([("kv_a_fq6_scratch".into(), scratch)]))?;
            }
            let mut layout = weights.native_scratch(rows)?;
            for source in &weights.fitq {
                let key = source.program_key();
                let (k, n, side, bits, book) = key;
                let next = match seen.entry(key) {
                    std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::btree_map::Entry::Vacant(e) => {
                        // K-split egress runs on the entire reduced F32 plane.
                        validate_package_geometry_bits(programs, k, n, side, bits, book, rows, TrellisDType::Bf16)
                            .with_context(|| format!("{}: missing DFly2.1 fq6 program", source.record_name))?;
                        let next = if decode.dense() {
                            let bundle = validate_package_a8_decode(programs, k, n, side, bits, book, stripe)
                                .with_context(|| format!("{}: invalid INT8 decode program", source.record_name))?
                                .with_context(|| format!("{}: missing INT8 decode policy", source.record_name))?;
                            let mut slot = ProjectionScratchLayout::for_a8_decode(stripe, n, bundle.scratch)?;
                            // One logical range across routes, one physical stripe for INT8.
                            slot.rows = rows;
                            slot
                        } else {
                            ProjectionScratchLayout::for_exact_core(k, n, rows, false, book, bits)?
                        };
                        e.insert(next)
                    }
                };
                if let Some(old) = &mut layout { old.merge(next)?; } else { layout = Some(next.clone()); }
            }
            for source in weights.fitq_absorbed.values() {
                let (k, n, side, bits, book) = source.program_key();
                validate_package_geometry_bits(programs, k, n, side, bits, book, k, TrellisDType::Bf16)
                    .with_context(|| format!("{}: missing DFly2.1 absorbed fq6 program", source.record_name))?;
            }
            rank.trellis = layout;
            rank.fitq_decode = Some(decode);
        }
        Ok(())
    }

    pub fn new(
        checkpoint: &Checkpoint,
        text: &Hy4FlashConfig,
        cfg: &Hy4DflyConfig,
        core: &BTreeMap<String, CoreProjection>,
        kv: cuteafd_core::MlaKvLayout,
        slots: usize,
        rows: usize,
    ) -> Result<Self> {
        Self::new_tp_with_context(checkpoint, text, cfg, core, kv, slots, rows, 1, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_context(
        checkpoint: &Checkpoint,
        text: &Hy4FlashConfig,
        cfg: &Hy4DflyConfig,
        core: &BTreeMap<String, CoreProjection>,
        kv: cuteafd_core::MlaKvLayout,
        slots: usize,
        rows: usize,
        context_split: bool,
    ) -> Result<Self> {
        Self::new_tp_with_context(checkpoint, text, cfg, core, kv, slots, rows, 1, context_split)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_tp(
        checkpoint: &Checkpoint,
        text: &Hy4FlashConfig,
        cfg: &Hy4DflyConfig,
        core: &BTreeMap<String, CoreProjection>,
        kv: cuteafd_core::MlaKvLayout,
        slots: usize,
        rows: usize,
        tp: usize,
    ) -> Result<Self> {
        Self::new_tp_with_context(checkpoint, text, cfg, core, kv, slots, rows, tp, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_tp_with_context(
        checkpoint: &Checkpoint,
        text: &Hy4FlashConfig,
        cfg: &Hy4DflyConfig,
        core: &BTreeMap<String, CoreProjection>,
        kv: cuteafd_core::MlaKvLayout,
        slots: usize,
        rows: usize,
        tp: usize,
        context_split: bool,
    ) -> Result<Self> {
        ensure!(matches!(tp, 1 | 2), "DFly2 supports TP1 or TP2, got {tp}");
        let block_rows = cfg.block_rows();
        let extent = block_rows * slots;
        let attn_scratch = attention_scratch_bytes(block_rows, slots, tp);
        let mut ranks = Vec::with_capacity(tp);
        for rank in 0..tp {
            let weights = DraftWeights::plan_rank(checkpoint, text, cfg, core, rank, tp)?;
            let workspace =
                workspace_rank(cfg, text, kv, slots, rows, attn_scratch, rank, tp, context_split)?;
            let trellis = weights.native_scratch(extent)?;
            let conversion_requests = if let Some(source) = weights.fitq_absorbed.values().next() {
                let [n, k] = source.local_shape;
                let records = dense_staging_arena_layout("hy4_flash/decoded", std::slice::from_ref(source))?;
                let scratch = ProgramKey::new(source).decode_scratch()?;
                vec![records.bytes() as u64, scratch.packed_bytes()? as u64, (k * k * 2) as u64, (k * n * 2) as u64]
            } else if let Some(projection) = weights.absorbed.values().next() {
                let source = CoreWeightLayout::new(projection, TrellisSide::Output, rank, tp)?;
                let [n, k] = source.shape;
                let scratch = cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout::new(k, n, k)?;
                [
                    source.allocation_extents().as_slice(),
                    &[
                        scratch.packed_bytes()? as u64,
                        (k * k * 2) as u64,
                        (k * n * 2) as u64,
                    ],
                ]
                .concat()
            } else {
                Vec::new()
            };
            ranks.push(RankAdmission {
                rank,
                weights,
                workspace,
                trellis,
                fitq_decode: None,
                conversion_requests,
            });
        }
        Ok(Self {
            tp,
            slots,
            block_rows,
            ranks,
            verify_bytes_per_layer: verify_key_bytes(text, rows, 1),
        })
    }

    pub fn draft_rows(&self) -> usize {
        self.slots * self.block_rows
    }

    pub fn rank(&self, gpu: usize) -> Option<&RankAdmission> {
        self.ranks.get(gpu)
    }

    pub fn verify_bytes(&self, owned_dsa: usize) -> usize {
        owned_dsa * self.verify_bytes_per_layer
    }

    pub fn backing_bytes(&self, rank: usize, owned_dsa: usize) -> Result<u64> {
        use cuteafd_loader_placement::placement::planner::allocation_granularity_forecast;
        let mut owners = vec![self.verify_bytes(owned_dsa) as u64];
        if let Some(local) = self.rank(rank) {
            owners.extend([
                local.weights.arena.bytes() as u64,
                local.workspace.bytes() as u64,
                local.trellis_bytes()?,
            ]);
            owners.extend(local.conversion_requests.iter().copied());
        }
        owners.retain(|&bytes| bytes != 0);
        let payload = owners.iter().sum::<u64>();
        payload
            .checked_add(allocation_granularity_forecast(&owners)?)
            .context("Hy4 DFly2 physical extent overflow")
    }
}

#[cfg(test)]
mod tests {
    use super::super::engram_remote::test_fixture::{hy4_config_with_primes, LAYER_PRIMES};
    use super::*;
    use cuteafd_core::MlaKvLayout;
    use serde_json::{json, Value};

    /// The drafter settings of tencent/Hy4-flash@d88c9dfd.
    fn dfly2() -> Value {
        json!({"dfly_context_local_window": null, "dfly_enable_hidden_correction": true, "dfly_mask_token_id": 120009,
            "dfly_mtp_fusion": "slot0", "dfly_num_hidden_layers": 5, "dfly_target_index_layer": [25, 29, 33, 37, 41],
            "dfly_target_index_topk": 2048, "dfly_target_kv_layers": [25, 29, 33, 37, 41],
            "speculative_config": {"method": "dfly", "num_speculative_tokens": 5}})
    }

    /// The drafter settings of tencent/Hy4.1-flash@0db36964.
    fn dfly21() -> Value {
        json!({"dfly_attn_causal": true, "dfly_attn_post_proj_norm": true, "dfly_block_size": 8,
            "dfly_confidence_head_with_lc": true, "dfly_context_local_window": null, "dfly_enable_confidence_head": true,
            "dfly_enable_hidden_correction": false, "dfly_enable_ihc": false, "dfly_enable_lm_head_fp32": false,
            "dfly_enable_logit_correction": true, "dfly_has_own_lm_head": false,
            "dfly_hidden_correction_intermediate_size": null, "dfly_intermediate_size": 9216,
            "dfly_logit_correction_intermediate_size": 3072, "dfly_logit_correction_num_slots": 7,
            "dfly_logit_correction_rank": 128, "dfly_mask_token_id": 120009, "dfly_mlp_type": "dense",
            "dfly_mtp_fusion": "fuse012", "dfly_num_hidden_layers": 5, "dfly_rms_norm_eps": 1e-5,
            "dfly_sample_from_anchor": true, "dfly_target_index_layer": [25, 29, 33, 37, 41],
            "dfly_target_index_topk": 2048, "dfly_target_kv_layers": [25, 29, 33, 37, 41], "dfly_use_mtp_fuse012": true})
    }

    fn root(drafter: Value) -> Value {
        let mut root = hy4_config_with_primes(&LAYER_PRIMES);
        for layer in [25, 29, 33, 37, 41] { root["text_config"]["layer_types"][layer] = json!("deepseek_sparse_attention"); }
        for (key, value) in drafter.as_object().unwrap() { root[key] = value.clone(); }
        root
    }

    fn parse(root: &Value) -> Result<(Hy4FlashConfig, Hy4DflyConfig)> {
        let text = Hy4FlashConfig::from_hf(root)?;
        let config = Hy4DflyConfig::from_hf(root, &text)?.context("no drafter")?;
        config.validate_serving(&text)?;
        Ok((text, config))
    }

    #[test]
    fn both_releases_are_read_from_their_settings() {
        let (text, old) = parse(&root(dfly2())).unwrap();
        assert_eq!((old.correction, old.fused_rows, old.num_speculative_tokens, old.block_rows()), (DflyCorrection::Hidden, 1, 5, 6));
        let (_, new) = parse(&root(dfly21())).unwrap();
        assert_eq!((new.correction, new.fused_rows, new.num_speculative_tokens, new.block_rows()), (DflyCorrection::Logit, 3, 7, 7));

        let (old_shapes, new_shapes) = (tensor_shapes(&text, &old), tensor_shapes(&text, &new));
        let only = |a: &BTreeMap<String, Vec<usize>>, b: &BTreeMap<String, Vec<usize>>| a.iter()
            .filter(|(name, _)| !b.contains_key(*name)).map(|(name, shape)| (name[PREFIX.len()..].to_owned(), shape.clone()))
            .collect::<Vec<_>>();
        let named = |entries: &[(&str, &[usize])]| entries.iter().map(|(name, shape)| (name.to_string(), shape.to_vec())).collect::<Vec<_>>();
        assert_eq!(only(&old_shapes, &new_shapes), named(&[
            ("hidden_correction.down_proj.weight", &[3072, 3072]), ("hidden_correction.embed_norm.weight", &[3072]),
            ("hidden_correction.gate_proj.weight", &[3072, 6144]), ("hidden_correction.hidden_norm.weight", &[3072]),
            ("hidden_correction.up_proj.weight", &[3072, 6144])]));
        assert_eq!(only(&new_shapes, &old_shapes), named(&[
            ("logit_correction.down_proj.weight", &[128, 3072]), ("logit_correction.embed_norm.weight", &[3072]),
            ("logit_correction.gate_proj.weight", &[3072, 6144]), ("logit_correction.hidden_norm.weight", &[3072]),
            ("logit_correction.out_proj.weight", &[120_832, 128]), ("logit_correction.slot_scale", &[7]),
            ("logit_correction.up_proj.weight", &[3072, 6144]), ("mtp_fusion.gate1", &[3072]), ("mtp_fusion.gate2", &[3072])]));
        assert_eq!((old_shapes.len(), new_shapes.len()), (85, 89));
    }

    #[test]
    fn only_a_config_without_drafter_settings_has_no_drafter() {
        let read = |root: &Value| Hy4DflyConfig::from_hf(root, &Hy4FlashConfig::from_hf(root).unwrap()).map(|config| config.is_some());
        assert!(!read(&root(json!({}))).unwrap());
        assert!(!read(&root(json!({"dfly_num_hidden_layers": null, "dfly_mlp_type": null}))).unwrap());
        for count in [json!(-5), json!("5"), json!(0), json!(17), json!(5.5), json!([5])] {
            let mut root = root(dfly21());
            root["dfly_num_hidden_layers"] = count.clone();
            let error = format!("{:#}", read(&root).unwrap_err());
            assert!(error.contains(&format!("invalid Hy4-flash dfly_num_hidden_layers {count}")), "{error}");
        }
        // An unknown key is named even without a layer count.
        for (settings, expected) in [(json!({"dfly_new_switch": 1}), "unknown Hy4-flash drafter setting dfly_new_switch"),
            (json!({"dfly_block_size": 8}), "Hy4-flash has dfly_block_size but no dfly_num_hidden_layers")] {
            let error = format!("{:#}", read(&root(settings)).unwrap_err());
            assert!(error.contains(expected), "{error}");
        }
    }

    #[test]
    #[ignore = "manual archive check, install retired tencent/Hy4-flash@d88c9dfd alongside tencent/Hy4.1-flash under CUTEAFD_DEPLOYMENT_TEST_HF_HOME"]
    fn both_real_checkpoints_have_the_drafter_we_read() {
        use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView, CoreView};
        let hub = std::path::PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME").unwrap()).join("hub");
        for (snapshot, correction) in [
            ("models--tencent--Hy4-flash/snapshots/d88c9dfd96ba4f2e6b92adba0b8e8f1c8696f959", DflyCorrection::Hidden),
            ("models--tencent--Hy4.1-flash/snapshots/0db369642c550cab91645d0c4a6bc1739da2ac0c", DflyCorrection::Logit),
        ] {
            let checkpoint = Checkpoint::open_view(&CheckpointView::select(&hub.join(snapshot), CoreView::Original).unwrap()).unwrap();
            let (text, config) = parse(&checkpoint.config).unwrap();
            assert_eq!(config.correction, correction);
            let mut stored: BTreeMap<_, _> = checkpoint.tensors.iter().filter(|tensor| tensor.meta.name.starts_with(PREFIX))
                .map(|tensor| (tensor.meta.name.clone(), tensor.meta.shape.clone())).collect();
            for (name, shape) in tensor_shapes(&text, &config) { assert_eq!(stored.remove(&name), Some(shape), "{name}"); }
            // Nothing reads the confidence head: we always draft the full length.
            stored.retain(|name, _| !name.contains(".confidence_head."));
            assert!(stored.is_empty(), "{snapshot}: {stored:?}");
        }
    }

    #[test]
    fn unsupported_settings_are_refused_by_name() {
        for (drafter, key, value) in [
            (dfly21(), "dfly_new_switch", json!(1)), (dfly21(), "dfly_context_local_window", json!(4096)),
            (dfly21(), "dfly_attn_causal", json!(false)), (dfly21(), "dfly_attn_post_proj_norm", json!(false)),
            (dfly21(), "dfly_mlp_type", json!("moe")), (dfly21(), "dfly_intermediate_size", json!(13824)),
            (dfly21(), "dfly_rms_norm_eps", json!(1e-6)), (dfly21(), "dfly_enable_ihc", json!(true)),
            (dfly21(), "dfly_has_own_lm_head", json!(true)), (dfly21(), "dfly_mtp_fusion", json!("slot1")),
            (dfly21(), "dfly_use_mtp_fuse012", json!(false)), (dfly21(), "dfly_enable_hidden_correction", json!(true)),
            (dfly21(), "dfly_logit_correction_rank", json!(64)), (dfly21(), "dfly_logit_correction_num_slots", json!(6)),
            (dfly21(), "dfly_logit_correction_intermediate_size", json!(1536)), (dfly21(), "dfly_block_size", json!(9)),
            // Without a length the drafter does not fall back to its layer count.
            (dfly21(), "dfly_block_size", json!(null)), (dfly2(), "speculative_config", json!(null)),
            (dfly2(), "dfly_enable_hidden_correction", json!(false)), (dfly2(), "dfly_sample_from_anchor", json!("yes")),
        ] {
            let mut root = root(drafter);
            root[key] = value.clone();
            let error = format!("{:#}", parse(&root).unwrap_err());
            let named = match key { "dfly_block_size" if value == json!(9) => "dfly_logit_correction_num_slots",
                "dfly_block_size" => "speculative_config.num_speculative_tokens", key => key };
            assert!(error.contains(named), "{key}={value}: {error}");
        }
    }

    #[test]
    fn hy4_flash_keeps_its_workspace() {
        let (text, old) = parse(&root(dfly2())).unwrap();
        let (_, new) = parse(&root(dfly21())).unwrap();
        for tp in [1, 2] {
            assert_eq!(attention_scratch_bytes(old.block_rows(), 16, tp), 16 * 6 * 32 / tp * 16 * 1028);
            assert_eq!(attention_scratch_bytes(new.block_rows(), 16, tp), 16 * 7 * 32 / tp * 16 * 1028);
        }
        let plan = |config: &Hy4DflyConfig, slots| workspace(config, &text, MlaKvLayout::I8, slots, 64, 256).unwrap();
        let old_plan = plan(&old, 16);
        assert!(!old_plan.views().keys().any(|name| name.starts_with("logit_")));
        assert_eq!(old_plan.view("state").unwrap().bytes(), 16 * 6 * 3072 * 2);
        // Nine requests share one LM head pass of 63 rows; more take another.
        for (slots, held) in [(1, 1), (9, 9), (64, 9)] {
            let new_plan = plan(&new, slots);
            assert_eq!(new_plan.view("logit_delta").unwrap().bytes(), held * 120_832 * 4);
            assert_eq!(new_plan.view("logit_scaled").unwrap().bytes(), slots * 128 * 2);
        }
    }
}
