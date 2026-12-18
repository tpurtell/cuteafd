//! NemoChonk coordinator, MTP, RTX MXFP4, Spark MXFP4, and Pixtral 30L vision
//! step workspaces. Every allocation has one named owner charged once (`other_bytes == 0`).
use anyhow::{ensure, Context, Result};

use super::cache::{checked_align, product, GdpLayout, PAGE_ROWS};
use super::config::NemoChonkConfig;

fn checked_align_1024(bytes: u64) -> Result<u64> {
    bytes
        .div_ceil(1024)
        .checked_mul(1024)
        .context("NemoChonk 1024-byte alignment overflows")
}

fn sum_aligned(what: &str, parts: &[u64]) -> Result<u64> {
    parts.iter().try_fold(0u64, |sum, &b| {
        sum.checked_add(checked_align(b)?)
            .with_context(|| format!("NemoChonk {what} overflows"))
    })
}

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
    pub fn ffn_width(&self) -> Result<u64> {
        ensure!(self.ranks > 0, "NemoChonk ranks must be positive");
        let dense = if !self.cfg.dense_ffn_blocks().is_empty() {
            u64::try_from(self.cfg.hidden_dim).context("NemoChonk hidden_dim overflows u64")?
        } else {
            0
        };
        let shared = product(
            "shared expert width",
            &[
                u64::try_from(self.cfg.moe.expert_hidden_dim)
                    .context("NemoChonk expert_hidden_dim overflows u64")?,
                u64::try_from(self.cfg.moe.num_shared_experts)
                    .context("NemoChonk num_shared_experts overflows u64")?,
            ],
        )?;
        Ok(dense.max(shared) / self.ranks)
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
    pub fn projection_scratch(&self, phase: Phase) -> Result<u64> {
        if phase == Phase::Decode {
            return Ok(256);
        }
        let c = self.cfg;
        let dsa_q = product(
            "DSA Q projection width",
            &[
                self.dsa_heads(),
                u64::try_from(c.head_dim).context("NemoChonk head_dim overflows u64")?,
            ],
        )?;
        let widest = [
            u64::try_from(c.dim).context("NemoChonk dim overflows u64")?,
            self.gdp.conv_dim_checked()?,
            self.ffn_width()?,
            dsa_q,
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        // E4M3 activations + UE8M0 block-32 scales.
        let act = checked_align(product("projection activation scratch", &[PREFILL_CAPACITY, widest])?)?;
        let scales = checked_align(product(
            "projection scale scratch",
            &[PREFILL_CAPACITY, widest.div_ceil(32)],
        )?)?;
        Ok(act
            .checked_add(scales)
            .context("NemoChonk projection scratch overflows")?
            .max(256))
    }

    /// DSA decode split-K output/LSE + FP8 top-k indexer score buffer (`rows * context` logits).
    pub fn attention_scratch(&self, phase: Phase, rows: u64) -> Result<u64> {
        let heads = self.dsa_heads();
        if heads == 0 {
            return Ok(0);
        }
        let topk = u64::try_from(self.cfg.dsa.topk).context("NemoChonk dsa.topk overflows u64")?;
        let topk_indices = checked_align_1024(product("DSA top-k indices", &[rows, topk, 4])?)?;
        if phase == Phase::Prefill {
            // Prefill indexer scores chunked per 64-row tile + selected top-k indices.
            let idx_tile = checked_align_1024(product(
                "DSA prefill indexer tile",
                &[64, self.context.min(131_072), 4],
            )?)?;
            return topk_indices
                .checked_add(idx_tile)
                .context("NemoChonk DSA prefill attention scratch overflows");
        }
        let d = u64::try_from(self.cfg.head_dim).context("NemoChonk head_dim overflows u64")?;
        let split_out = checked_align_1024(product(
            "DSA decode split-K output",
            &[rows, heads, DSA_DECODE_SPLITS, d, 2],
        )?)?;
        let split_lse = checked_align_1024(product(
            "DSA decode split-K LSE",
            &[rows, heads, DSA_DECODE_SPLITS, 4],
        )?)?;
        let idx_scores = checked_align_1024(product(
            "DSA decode indexer scores",
            &[rows, self.context.min(131_072), 4],
        )?)?;
        topk_indices
            .checked_add(split_out)
            .and_then(|n| n.checked_add(split_lse))
            .and_then(|n| n.checked_add(idx_scores))
            .context("NemoChonk DSA decode attention scratch overflows")
    }

    /// Chunked prefill GDP WY-form scratch: decode scratch at capacity plus one `[v_dim, qk_dim]`
    /// FP32 state window per head per 64-row chunk.
    pub fn gdp_prefill_scratch(&self) -> Result<u64> {
        let chunks = PREFILL_CAPACITY / GDP_CHUNK_ROWS;
        let windows = product(
            "GDP chunk windows",
            &[self.gdp.heads, chunks, self.gdp.v_dim, self.gdp.qk_dim, 4],
        )?;
        self.gdp
            .decode_scratch_bytes(PREFILL_CAPACITY)?
            .checked_add(windows)
            .context("NemoChonk GDP prefill scratch overflows")
    }

    /// Aliased stage region across GDP, DSA+indexer, and FFN/LatentMoE sub-steps.
    fn stage_bytes(&self, rows: u64) -> Result<u64> {
        let c = self.cfg;
        let h = u64::try_from(c.dim).context("NemoChonk dim overflows u64")?;
        let w = self.ffn_width()?;
        let latent = u64::try_from(c.moe.expert_latent_dim).context("NemoChonk expert_latent_dim overflows u64")?;
        let experts = u64::try_from(c.moe.num_experts).context("NemoChonk num_experts overflows u64")?;
        let topk = u64::try_from(c.moe.num_experts_per_tok).context("NemoChonk num_experts_per_tok overflows u64")?;

        let gdp_conv = self.gdp.conv_dim_checked()?;
        let gdp_out = self.gdp.out_dim_checked()?;
        let gdp_stage = sum_aligned(
            "GDP stage",
            &[
                product("GDP conv stage", &[rows, gdp_conv, 2])?,
                product("GDP out stage 0", &[rows, gdp_out, 2])?,
                product("GDP out stage 1", &[rows, gdp_out, 2])?,
                product("GDP householder stage", &[rows, self.gdp.heads, self.gdp.householder, 4])?,
                product("GDP decay stage", &[rows, self.gdp.heads, 4])?,
            ],
        )?;
        let dsa_stage = if self.has_dsa {
            let head_dim = u64::try_from(c.head_dim).context("NemoChonk head_dim overflows u64")?;
            let q_dim = product("DSA q_dim", &[u64::try_from(c.n_heads).context("n_heads overflows u64")?, head_dim])?;
            let kv_dim = product("DSA kv_dim", &[u64::try_from(c.n_kv_heads).context("n_kv_heads overflows u64")?, head_dim])?;
            let idx_heads = u64::try_from(c.dsa.n_heads).context("dsa.n_heads overflows u64")?;
            let idx_k = u64::try_from(c.dsa.head_dim).context("dsa.head_dim overflows u64")?;
            let idx_q = product("DSA indexer q_dim", &[idx_heads, idx_k])?;
            sum_aligned(
                "DSA stage",
                &[
                    product("DSA Q stage", &[rows, q_dim, 2])?,
                    product("DSA K stage", &[rows, kv_dim, 2])?,
                    product("DSA V stage", &[rows, kv_dim, 2])?,
                    product("DSA O stage", &[rows, q_dim, 2])?,
                    product("DSA indexer Q stage", &[rows, idx_q, 2])?,
                    product("DSA indexer K stage", &[rows, idx_k, 2])?,
                    product("DSA indexer weights stage", &[rows, idx_heads, 4])?,
                ],
            )?
        } else {
            0
        };
        let ffn_stage = sum_aligned(
            "FFN stage",
            &[
                product("FFN act stage", &[rows, w, 2])?,
                product("FFN out stage", &[rows, h, 2])?,
                product("MoE latent down stage", &[rows, latent, 2])?,
                product("MoE latent sum stage", &[rows, latent, 2])?,
                product("MoE router logits stage", &[rows, experts, 4])?,
                product("MoE topk ids stage", &[rows, topk, 4])?,
                product("MoE topk weights stage", &[rows, topk, 4])?,
            ],
        )?;
        Ok(gdp_stage.max(dsa_stage).max(ffn_stage))
    }

    pub fn planes(&self, phase: Phase, rows: u64) -> Result<Vec<Plane>> {
        ensure!(
            rows > 0 && rows <= PREFILL_CAPACITY,
            "NemoChonk step of {rows} rows exceeds {PREFILL_CAPACITY}"
        );
        let h = u64::try_from(self.cfg.dim).context("NemoChonk dim overflows u64")?;
        let wr = u64::try_from(self.cfg.wide_residual.num_residuals)
            .context("NemoChonk wide_residual.num_residuals overflows u64")?;
        let capacity = Self::capacity(phase, rows);
        let batch = if phase == Phase::Decode { rows } else { 1 };
        let pages = self.context.div_ceil(PAGE_ROWS);
        let plane = |name, bytes| Plane { name, bytes };
        let mut planes = vec![
            // Wide residual stream buffer: num_residuals (3) streams of [rows, dim] BF16.
            plane("wide_residual", product("wide_residual plane", &[rows, wr, h, 2])?),
            plane("x", product("x plane", &[rows, h, 2])?),
            plane("delta", product("delta plane", &[rows, h, 2])?),
            plane("update", product("update plane", &[rows, h, 2])?),
            plane("stage", self.stage_bytes(rows)?),
            plane("tokens", product("tokens plane", &[rows, 4])?),
            plane("gdp.slots", product("gdp.slots plane", &[rows, 4])?),
            plane("gdp.first", product("gdp.first plane", &[rows, 4])?),
            plane("dsa.slots", product("dsa.slots plane", &[rows, 8])?),
            plane("page_table", product("page_table plane", &[batch, pages, 4])?),
            plane("seqlens", product("seqlens plane", &[batch, 4])?),
            plane(
                "cu_seqlens",
                product(
                    "cu_seqlens plane",
                    &[batch.checked_add(1).context("NemoChonk batch + 1 overflows")?, 4],
                )?,
            ),
        ];
        if phase == Phase::Decode {
            planes.push(plane("gdp.tables", product("gdp.tables plane", &[3, rows, 4])?));
            planes.push(plane("step_header", STEP_HEADER_BYTES));
        }
        if self.ranks == 2 {
            planes.push(plane("partial", product("partial plane", &[rows, h, 4])?));
            planes.push(plane("sum", product("sum plane", &[rows, h, 4])?));
        }
        if phase == Phase::Prefill || !self.drafter {
            let replay_rows = if phase == Phase::Prefill {
                GDP_CHUNK_ROWS
            } else {
                capacity.max(GDP_CHUNK_ROWS)
            };
            planes.push(plane(
                "gdp.replay",
                self.gdp.replay_bytes(replay_rows)? / self.gdp.layers.max(1),
            ));
        }
        let gdp_core = if phase == Phase::Prefill {
            self.gdp_prefill_scratch()?
        } else {
            0
        };
        let scratch = [
            self.projection_scratch(phase)?,
            self.attention_scratch(phase, capacity)?,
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
            .try_fold(0u64, |sum, p| {
                sum.checked_add(checked_align(p.bytes)?)
                    .context("NemoChonk step workspace overflows")
            })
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
    let mtp = cfg
        .mtp
        .as_ref()
        .context("NemoChonk MTP workspace requires mtp config in params.json")?;
    let h = u64::try_from(cfg.dim).context("NemoChonk dim overflows u64")?;
    let n_heads = u64::try_from(cfg.n_heads).context("NemoChonk n_heads overflows u64")?;
    let n_kv_heads = u64::try_from(cfg.n_kv_heads).context("NemoChonk n_kv_heads overflows u64")?;
    let head_dim = u64::try_from(cfg.head_dim).context("NemoChonk head_dim overflows u64")?;
    let q_dim = product("MTP q_dim", &[n_heads, head_dim])?;
    let kv_dim = product("MTP kv_dim", &[n_kv_heads, head_dim])?;
    let shared_w = product(
        "MTP shared expert width",
        &[
            u64::try_from(cfg.moe.expert_hidden_dim).context("expert_hidden_dim overflows u64")?,
            u64::try_from(cfg.moe.num_shared_experts).context("num_shared_experts overflows u64")?,
        ],
    )?;
    let latent = u64::try_from(cfg.moe.expert_latent_dim).context("expert_latent_dim overflows u64")?;
    let experts = u64::try_from(cfg.moe.num_experts).context("num_experts overflows u64")?;
    let mtp_topk = u64::try_from(mtp.dsa.topk).context("mtp.dsa.topk overflows u64")?;
    let pages = context.div_ceil(PAGE_ROWS);
    let parts = [
        // Prefill hidden capture buffer (`mtp_norm_h` / `mtp_norm_e` -> `mtp_linear`).
        product("MTP prefill hidden capture", &[prefill_span.max(decode_rows), h, 2])?,
        product("MTP linear input", &[decode_rows, 2, h, 2])?,
        product("MTP linear output", &[decode_rows, h, 2])?,
        product("MTP Q buffer", &[decode_rows, q_dim, 2])?,
        product("MTP K buffer", &[decode_rows, kv_dim, 2])?,
        product("MTP V buffer", &[decode_rows, kv_dim, 2])?,
        product("MTP shared expert buffer", &[decode_rows, shared_w, 2])?,
        product("MTP latent buffer", &[decode_rows, latent, 2])?,
        product("MTP router logits", &[decode_rows, experts, 4])?,
        product("MTP page table", &[decode_rows, pages, 4])?,
        product("MTP DSA top-k selector", &[decode_rows, mtp_topk, 4])?,
        product("MTP DSA decode splits", &[decode_rows, n_heads, DSA_DECODE_SPLITS, head_dim, 2])?,
    ];
    sum_aligned("MTP workspace", &parts)
}

/// Pinned host upload planes for MTP decode steps.
pub fn mtp_uploads(cfg: &NemoChonkConfig, decode_rows: u64, context: u64) -> Result<Vec<(&'static str, u64)>> {
    let pages = context.div_ceil(PAGE_ROWS);
    Ok(vec![
        ("tokens", checked_align(product("MTP upload tokens", &[decode_rows, 4])?)?),
        ("slots", checked_align(product("MTP upload slots", &[decode_rows, 8])?)?),
        ("page_table", checked_align(product("MTP upload page_table", &[decode_rows, pages, 4])?)?),
        ("seqlens", checked_align(product("MTP upload seqlens", &[decode_rows, 4])?)?),
        (
            "cu_seqlens",
            checked_align(product(
                "MTP upload cu_seqlens",
                &[decode_rows.checked_add(1).context("NemoChonk decode_rows + 1 overflows")?, 4],
            )?)?,
        ),
        ("header", checked_align(product("MTP upload header", &[cfg.dim.min(256) as u64, 4])?)?),
    ])
}

/// Onboarded RTX W4A8 MXFP4×MXFP8 ungated LatentMoE workspace (for `expert_width` per GPU).
/// Sized for up to `PREFILL_CAPACITY` routed rows: MXFP8 latent input + UE8M0 scales,
/// permuted activations, FC1 intermediate (`expert_width` BF16), routed output, and routing indices.
pub fn rtx_mxfp4_workspace(cfg: &NemoChonkConfig, expert_width: u64, max_rows: u64) -> Result<u64> {
    let rows = max_rows.max(64);
    let latent = u64::try_from(cfg.moe.expert_latent_dim).context("expert_latent_dim overflows u64")?;
    let topk = u64::try_from(cfg.moe.num_experts_per_tok).context("num_experts_per_tok overflows u64")?;
    let experts = u64::try_from(cfg.moe.num_experts).context("num_experts overflows u64")?;
    let routed_rows = product("RTX MXFP4 routed rows", &[rows, topk])?;
    let tile_cap = product("RTX MXFP4 tile cap", &[1024, topk])?;
    let parts = [
        // MXFP8 quantized latent input + UE8M0 block-32 scales.
        product("RTX MXFP4 latent input", &[rows, latent])?,
        product("RTX MXFP4 latent scales", &[rows, latent.div_ceil(32)])?,
        // Permuted latent inputs & scales for active expert tokens.
        product("RTX MXFP4 permuted input", &[routed_rows, latent])?,
        product("RTX MXFP4 permuted scales", &[routed_rows, latent.div_ceil(32)])?,
        // Ungated FC1 clamped-ReLU^2 output (single matrix w1, no gate/up doubling).
        // Streamed in 1024-row tiles at prefill so peak stays bounded.
        product("RTX MXFP4 FC1 intermediate", &[routed_rows.min(tile_cap), expert_width, 2])?,
        // Per-token routed output in latent space + scatter indices.
        product("RTX MXFP4 routed output", &[routed_rows, latent, 2])?,
        product("RTX MXFP4 reduced output", &[rows, latent, 2])?,
        product("RTX MXFP4 scatter indices", &[routed_rows, 4, 4])?,
        product(
            "RTX MXFP4 expert offsets",
            &[experts.checked_add(1).context("num_experts + 1 overflows")?, 4, 2],
        )?,
    ];
    sum_aligned("RTX MXFP4 workspace", &parts)
}

/// MTP local MXFP4 expert workspace on the head GPU (sized for `DECODE_ROWS` verify/draft steps).
pub fn mtp_mxfp4_workspace(cfg: &NemoChonkConfig, decode_rows: u64) -> Result<u64> {
    let expert_width =
        u64::try_from(cfg.moe.expert_hidden_dim).context("expert_hidden_dim overflows u64")?;
    rtx_mxfp4_workspace(cfg, expert_width, decode_rows.max(64))
}

/// Provisional Spark W4A8 MXFP4 execution workspace per rank (until M2/M4 SM121 census publishes).
pub fn spark_execution_bytes(
    cfg: &NemoChonkConfig,
    prefill_rows: u64,
    waves: u64,
    decode_rows: u64,
    widest_slice: u64,
) -> Result<u64> {
    let prefill = rtx_mxfp4_workspace(cfg, widest_slice, prefill_rows)?;
    let decode = rtx_mxfp4_workspace(cfg, widest_slice, decode_rows)?;
    let topk = u64::try_from(cfg.moe.num_experts_per_tok).context("num_experts_per_tok overflows u64")?;
    let route_staging = checked_align(product("Spark route staging", &[prefill_rows, waves, topk, 8])?)?;
    prefill
        .checked_add(decode)
        .and_then(|n| n.checked_add(route_staging))
        .context("NemoChonk Spark execution workspace overflows")
}

/// Exact Pixtral 30L vision scratch bytes for `merged` tokens (`55 x 55 = 3025` max)
/// and LM hidden width `lm_dim` (3072 Nano / 5632 Flash), generalizing `layout::mistral_scratch_bytes`.
pub fn pixtral_vision_scratch_bytes(merged: u64, lm_dim: usize) -> Result<u64> {
    const MIB: u64 = 1 << 20;
    let n = product("Pixtral vision patches", &[merged, 4])?;
    let span = merged.checked_add(55).context("Pixtral vision span overflows")?;
    let d = u64::try_from(lm_dim).context("Pixtral lm_dim overflows u64")?;
    let parts = [
        product("Pixtral scratch 0", &[n, 2048, 4])?,
        product("Pixtral scratch 1", &[n, 2048, 4])?,
        product("Pixtral scratch 2", &[n, 2048, 2])?,
        product("Pixtral scratch 3", &[n, 588, 2])?,
        product("Pixtral scratch 4", &[n, 2048, 2])?,
        product("Pixtral scratch 5", &[n, 2048, 2])?,
        product("Pixtral scratch 6", &[n, 2048, 2])?,
        product("Pixtral scratch 7", &[n, 2048, 2])?,
        product("Pixtral scratch 8", &[span, d, 2])?,
        4096 * 6144 * 4,
        4096 * 2048 * 4,
        4096 * 12288 * 4,
        4096 * 6144 * 2,
        product("Pixtral scratch 13", &[4096, d, 4])?,
        product("Pixtral scratch 14", &[4096, d, 2])?,
        product("Pixtral scratch 15", &[4096, d, 4])?,
        product("Pixtral scratch 16", &[n, 588])?,
        3 * 256 * 4,
        product("Pixtral scratch 18", &[n, 2, 4])?,
        16384 * 16 * 4,
        2 * 4,
        4 * MIB,
    ];
    sum_aligned("Pixtral vision scratch", &parts)
}
