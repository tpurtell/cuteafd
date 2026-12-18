//! NemoChonk coordinator, MTP, RTX MXFP4, Spark MXFP4, and Pixtral 30L vision
//! step workspaces. Every allocation has one named owner charged once (`other_bytes == 0`).
use anyhow::{ensure, Context, Result};

use super::cache::{align, GdpLayout, PAGE_ROWS};
use super::config::NemoChonkConfig;

/// Rows of one GDP prefill chunk (chunked WY state window).
pub const GDP_CHUNK_ROWS: u64 = 64;
/// Maximum prefill unit rows.
pub const PREFILL_CAPACITY: u64 = 4096;
/// Split-K partials for decode DSA MQA.
pub const DSA_DECODE_SPLITS: u64 = 16;
/// TP2 peer receive slots per lane (attention + FFN partials).
pub const PEER_SLOTS_PER_LANE: u64 = 2;
/// `DecodeStepHeader` bytes for live-row decode graphs.
pub const STEP_HEADER_BYTES: u64 = 16;

pub const fn peer_slots(waves: u64) -> u64 {
    PEER_SLOTS_PER_LANE * (waves + 1)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Decode,
    Prefill,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plane {
    pub name: &'static str,
    pub bytes: u64,
}

/// One coordinator rank's step workspace geometry.
#[derive(Debug, Clone, Copy)]
pub struct RankStep<'a> {
    pub cfg: &'a NemoChonkConfig,
    pub gdp: GdpLayout,
    pub ranks: u64,
    pub has_dsa: bool,
    pub context: u64,
    pub drafter: bool,
}

impl RankStep<'_> {
    pub fn ffn_width(&self) -> u64 {
        let dense = if !self.cfg.dense_ffn_blocks().is_empty() {
            self.cfg.hidden_dim
        } else {
            0
        };
        let shared = self.cfg.moe.expert_hidden_dim * self.cfg.moe.num_shared_experts;
        (dense.max(shared) as u64) / self.ranks
    }

    pub fn dsa_heads(&self) -> u64 {
        if self.has_dsa {
            self.cfg.n_heads as u64
        } else {
            0
        }
    }

    pub fn capacity(phase: Phase, rows: u64) -> u64 {
        match phase {
            Phase::Decode => rows,
            Phase::Prefill => PREFILL_CAPACITY,
        }
    }

    /// Quantized activation staging for MXFP8 core / MXFP4 latent inputs at prefill capacity.
    pub fn projection_scratch(&self, phase: Phase) -> u64 {
        if phase == Phase::Decode {
            return 256;
        }
        let c = self.cfg;
        let widest = [
            c.dim as u64,
            self.gdp.conv_dim(),
            self.ffn_width(),
            self.dsa_heads() * c.head_dim as u64,
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        // E4M3 activations + UE8M0 block-32 scales.
        (align(PREFILL_CAPACITY * widest) + align(PREFILL_CAPACITY * widest.div_ceil(32))).max(256)
    }

    /// DSA decode split-K output/LSE + FP8 top-k indexer score buffer (`rows * context` logits).
    pub fn attention_scratch(&self, phase: Phase, rows: u64) -> u64 {
        let heads = self.dsa_heads();
        if heads == 0 {
            return 0;
        }
        let a = |n: u64| n.div_ceil(1024) * 1024;
        let topk = self.cfg.dsa.topk as u64;
        let topk_indices = a(rows * topk * 4);
        if phase == Phase::Prefill {
            // Prefill indexer scores chunked per 64-row tile + selected top-k indices.
            let idx_tile = a(64 * self.context.min(131_072) * 4);
            return topk_indices + idx_tile;
        }
        let d = self.cfg.head_dim as u64;
        let split_out = a(rows * heads * DSA_DECODE_SPLITS * d * 2);
        let split_lse = a(rows * heads * DSA_DECODE_SPLITS * 4);
        let idx_scores = a(rows * self.context.min(131_072) * 4);
        topk_indices + split_out + split_lse + idx_scores
    }

    /// Chunked prefill GDP WY-form scratch: decode scratch at capacity plus one `[v_dim, qk_dim]`
    /// FP32 state window per head per 64-row chunk.
    pub fn gdp_prefill_scratch(&self) -> Result<u64> {
        let chunks = PREFILL_CAPACITY / GDP_CHUNK_ROWS;
        let windows = self
            .gdp
            .heads
            .checked_mul(chunks)
            .and_then(|n| n.checked_mul(self.gdp.v_dim * self.gdp.qk_dim * 4))
            .context("NemoChonk GDP chunk windows")?;
        self.gdp
            .decode_scratch_bytes(PREFILL_CAPACITY)?
            .checked_add(windows)
            .context("NemoChonk GDP prefill scratch")
    }

    /// Aliased stage region across GDP, DSA+indexer, and FFN/LatentMoE sub-steps.
    fn stage_bytes(&self, rows: u64) -> Result<u64> {
        let c = self.cfg;
        let h = c.dim as u64;
        let w = self.ffn_width();
        let latent = c.moe.expert_latent_dim as u64;
        let experts = c.moe.num_experts as u64;
        let topk = c.moe.num_experts_per_tok as u64;
        let sum = |parts: &[u64]| parts.iter().map(|&b| align(b)).sum::<u64>();

        let gdp_stage = sum(&[
            rows * self.gdp.conv_dim() * 2,
            rows * self.gdp.out_dim() * 2,
            rows * self.gdp.out_dim() * 2,
            rows * self.gdp.heads * self.gdp.householder * 4,
            rows * self.gdp.heads * 4,
        ]);
        let dsa_stage = if self.has_dsa {
            let q_dim = (c.n_heads * c.head_dim) as u64;
            let kv_dim = (c.n_kv_heads * c.head_dim) as u64;
            let idx_q = (c.dsa.n_heads * c.dsa.head_dim) as u64;
            let idx_k = c.dsa.head_dim as u64;
            sum(&[
                rows * q_dim * 2,
                rows * kv_dim * 2,
                rows * kv_dim * 2,
                rows * q_dim * 2,
                rows * idx_q * 2,
                rows * idx_k * 2,
                rows * c.dsa.n_heads as u64 * 4,
            ])
        } else {
            0
        };
        let ffn_stage = sum(&[
            rows * w * 2,            // dense / shared w1 act
            rows * h * 2,            // shared / FFN output
            rows * latent * 2,       // routed_expert_down_proj output + RMSNorm
            rows * latent * 2,       // routed expert summed latent output
            rows * experts * 4,      // router logits FP32
            rows * topk * 4,         // topk expert ids
            rows * topk * 4,         // topk routing weights
        ]);
        Ok(gdp_stage.max(dsa_stage).max(ffn_stage))
    }

    pub fn planes(&self, phase: Phase, rows: u64) -> Result<Vec<Plane>> {
        ensure!(
            rows > 0 && rows <= PREFILL_CAPACITY,
            "NemoChonk step of {rows} rows exceeds {PREFILL_CAPACITY}"
        );
        let h = self.cfg.dim as u64;
        let wr = self.cfg.wide_residual.num_residuals as u64;
        let capacity = Self::capacity(phase, rows);
        let batch = if phase == Phase::Decode { rows } else { 1 };
        let pages = self.context.div_ceil(PAGE_ROWS);
        let plane = |name, bytes| Plane { name, bytes };
        let mut planes = vec![
            // Wide residual stream buffer: num_residuals (3) streams of [rows, dim] BF16.
            plane("wide_residual", rows * wr * h * 2),
            plane("x", rows * h * 2),
            plane("delta", rows * h * 2),
            plane("update", rows * h * 2),
            plane("stage", self.stage_bytes(rows)?),
            plane("tokens", rows * 4),
            plane("gdp.slots", rows * 4),
            plane("gdp.first", rows * 4),
            plane("dsa.slots", rows * 8),
            plane("page_table", batch * pages * 4),
            plane("seqlens", batch * 4),
            plane("cu_seqlens", (batch + 1) * 4),
        ];
        if phase == Phase::Decode {
            planes.push(plane("gdp.tables", 3 * rows * 4));
            planes.push(plane("step_header", STEP_HEADER_BYTES));
        }
        if self.ranks == 2 {
            planes.push(plane("partial", rows * h * 4));
            planes.push(plane("sum", rows * h * 4));
        }
        if phase == Phase::Prefill || !self.drafter {
            let replay_rows = if phase == Phase::Prefill {
                GDP_CHUNK_ROWS
            } else {
                capacity.max(GDP_CHUNK_ROWS)
            };
            planes.push(plane("gdp.replay", self.gdp.replay_bytes(replay_rows)? / self.gdp.layers.max(1)));
        }
        let gdp_core = if phase == Phase::Prefill {
            self.gdp_prefill_scratch()?
        } else {
            0
        };
        let scratch = [
            self.projection_scratch(phase),
            self.attention_scratch(phase, capacity),
            gdp_core,
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        planes.push(plane("scratch", scratch));
        Ok(planes)
    }

    fn total(&self, phase: Phase, rows: u64) -> Result<u64> {
        self.planes(phase, rows)?
            .into_iter()
            .try_fold(0u64, |sum, p| sum.checked_add(align(p.bytes)))
            .context("NemoChonk step workspace overflows")
    }

    pub fn decode_bytes(&self, decode_rows: u64) -> Result<u64> {
        self.total(Phase::Decode, decode_rows)
    }

    pub fn unit_bytes(&self, prefill_rows: u64) -> Result<u64> {
        self.total(Phase::Prefill, prefill_rows)
    }
}

/// MTP 1-layer DSA + LatentMoE step workspace on the head GPU.
pub fn mtp_bytes(cfg: &NemoChonkConfig, decode_rows: u64, prefill_span: u64, context: u64) -> Result<u64> {
    let h = cfg.dim as u64;
    let q_dim = (cfg.n_heads * cfg.head_dim) as u64;
    let kv_dim = (cfg.n_kv_heads * cfg.head_dim) as u64;
    let shared_w = (cfg.moe.expert_hidden_dim * cfg.moe.num_shared_experts) as u64;
    let latent = cfg.moe.expert_latent_dim as u64;
    let pages = context.div_ceil(PAGE_ROWS);
    let parts = [
        // Prefill hidden capture buffer (`mtp_norm_h` / `mtp_norm_e` -> `mtp_linear`).
        prefill_span.max(decode_rows) * h * 2,
        decode_rows * 2 * h * 2,
        decode_rows * h * 2,
        decode_rows * q_dim * 2,
        decode_rows * kv_dim * 2,
        decode_rows * kv_dim * 2,
        decode_rows * shared_w * 2,
        decode_rows * latent * 2,
        decode_rows * cfg.moe.num_experts as u64 * 4,
        decode_rows * pages * 4,
        decode_rows * cfg.dsa.topk as u64 * 4,
        decode_rows * (cfg.n_heads as u64) * DSA_DECODE_SPLITS * (cfg.head_dim as u64) * 2,
    ];
    parts
        .iter()
        .try_fold(0u64, |sum, &b| sum.checked_add(align(b)))
        .context("NemoChonk MTP workspace overflows")
}

/// Pinned host upload planes for MTP decode steps.
pub fn mtp_uploads(cfg: &NemoChonkConfig, decode_rows: u64, context: u64) -> Result<Vec<(&'static str, u64)>> {
    let pages = context.div_ceil(PAGE_ROWS);
    Ok(vec![
        ("tokens", align(decode_rows * 4)),
        ("slots", align(decode_rows * 8)),
        ("page_table", align(decode_rows * pages * 4)),
        ("seqlens", align(decode_rows * 4)),
        ("cu_seqlens", align((decode_rows + 1) * 4)),
        ("header", align(cfg.dim.min(256) as u64 * 4)),
    ])
}

/// Onboarded RTX W4A8 MXFP4×MXFP8 ungated LatentMoE workspace (for `expert_width` per GPU).
/// Sized for up to `PREFILL_CAPACITY` routed rows: MXFP8 latent input + UE8M0 scales,
/// permuted activations, FC1 intermediate (`expert_width` BF16), routed output, and routing indices.
pub fn rtx_mxfp4_workspace(cfg: &NemoChonkConfig, expert_width: u64, max_rows: u64) -> u64 {
    let rows = max_rows.max(64);
    let latent = cfg.moe.expert_latent_dim as u64;
    let topk = cfg.moe.num_experts_per_tok as u64;
    let routed_rows = rows * topk;
    let parts = [
        // MXFP8 quantized latent input + UE8M0 block-32 scales.
        rows * latent,
        rows * latent.div_ceil(32),
        // Permuted latent inputs & scales for active expert tokens.
        routed_rows * latent,
        routed_rows * latent.div_ceil(32),
        // Ungated FC1 clamped-ReLU^2 output (single matrix w1, no gate/up doubling).
        // Streamed in 1024-row tiles at prefill so peak stays bounded.
        routed_rows.min(1024 * topk) * expert_width * 2,
        // Per-token routed output in latent space + scatter indices.
        routed_rows * latent * 2,
        rows * latent * 2,
        routed_rows * 4 * 4,
        (cfg.moe.num_experts as u64 + 1) * 4 * 2,
    ];
    parts.into_iter().map(align).sum()
}

/// MTP local MXFP4 expert workspace on the head GPU (sized for `DECODE_ROWS` verify/draft steps).
pub fn mtp_mxfp4_workspace(cfg: &NemoChonkConfig, decode_rows: u64) -> u64 {
    rtx_mxfp4_workspace(cfg, cfg.moe.expert_hidden_dim as u64, decode_rows.max(64))
}

/// Provisional Spark W4A8 MXFP4 execution workspace per rank (until M2/M4 SM121 census publishes).
pub fn spark_execution_bytes(
    cfg: &NemoChonkConfig,
    prefill_rows: u64,
    waves: u64,
    decode_rows: u64,
    widest_slice: u64,
) -> u64 {
    let prefill = rtx_mxfp4_workspace(cfg, widest_slice, prefill_rows);
    let decode = rtx_mxfp4_workspace(cfg, widest_slice, decode_rows);
    let route_staging = align(prefill_rows * waves * cfg.moe.num_experts_per_tok as u64 * 8);
    prefill + decode + route_staging
}

/// Exact Pixtral 30L vision scratch bytes for `merged` tokens (`55 x 55 = 3025` max)
/// and LM hidden width `lm_dim` (3072 Nano / 5632 Flash), generalizing `layout::mistral_scratch_bytes`.
pub fn pixtral_vision_scratch_bytes(merged: u64, lm_dim: usize) -> u64 {
    const MIB: u64 = 1 << 20;
    let n = merged * 4;
    let span = merged + 55;
    let d = lm_dim as u64;
    [
        n * 2048 * 4,
        n * 2048 * 4,
        n * 2048 * 2,
        n * 588 * 2,
        n * 2048 * 2,
        n * 2048 * 2,
        n * 2048 * 2,
        n * 2048 * 2,
        span * d * 2,
        4096 * 6144 * 4,
        4096 * 2048 * 4,
        4096 * 12288 * 4,
        4096 * 6144 * 2,
        4096 * d * 4,
        4096 * d * 2,
        4096 * d * 4,
        n * 588,
        3 * 256 * 4,
        n * 2 * 4,
        16384 * 16 * 4,
        2 * 4,
        4 * MIB,
    ]
    .into_iter()
    .map(align)
    .sum()
}
