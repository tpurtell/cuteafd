//! NemoChonk coordinator, MTP, RTX MXFP4, Spark MXFP4, and Pixtral 30L vision
//! step workspaces. Every allocation has one named owner charged once (`other_bytes == 0`).
use anyhow::{bail, ensure, Context, Result};
use cuteafd_loader_placement::formats::trellis_core::{CoreProjection, ProjectionScratchLayout};
use cuteafd_loader_placement::plan::fitq_decode;
use std::collections::BTreeMap;

use super::cache::{checked_align, product, GdpLayout, PAGE_ROWS};
use super::config::{CoreNumericsMode, NemoChonkConfig};
use super::core;
use super::weights::{is_trunk_core, part, share_for_mode, Part, Share};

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

    /// Quantized activation staging and FP32 GEMM output for Ask #301 `fp8-compact` MXFP8 W8A8
    /// (`dense_mxfp8_quant` records + FP32 GEMM output before `f32_narrow_pack`).
    pub fn projection_scratch(&self, phase: Phase) -> Result<u64> {
        let rows = Self::capacity(phase, super::cache::WIDE_DECODE_ROWS);
        let c = self.cfg;
        let d = u64::try_from(c.dim).context("NemoChonk dim overflows u64")?;
        let dsa_q = product(
            "DSA Q projection width",
            &[
                self.dsa_heads(),
                u64::try_from(c.head_dim).context("NemoChonk head_dim overflows u64")?,
            ],
        )?;
        let max_k = [d, self.ffn_width()?, dsa_q]
            .into_iter()
            .max()
            .unwrap_or(d);
        let max_n = [d, self.ffn_width()?, dsa_q]
            .into_iter()
            .max()
            .unwrap_or(d);
        // `dense_mxfp8` records (`ceil(rows/16) * ceil(K/32) * 528`) + FP32 output `[rows, max_n]`.
        let records = checked_align(product(
            "MXFP8 activation records",
            &[rows.div_ceil(16), max_k.div_ceil(32), 528],
        )?)?;
        let f32_out = checked_align(product("MXFP8 FP32 output", &[rows, max_n, 4])?)?;
        Ok(records
            .checked_add(f32_out)
            .context("NemoChonk projection scratch overflows")?
            .max(256))
    }

    /// DSA decode/prefill attention & FP8 indexer top-k scratch, matching
    /// `cuteafd_ffi::nemochonk::{index_topk_scratch_bytes, sparse_mqa_scratch_bytes}` verbatim.
    pub fn attention_scratch(&self, phase: Phase, rows: u64) -> Result<u64> {
        let heads = self.dsa_heads();
        if heads == 0 {
            return Ok(0);
        }
        let max_rows = usize::try_from(rows).context("NemoChonk attention scratch rows overflow")?;
        let max_pages = usize::try_from(
            self.context
                .max(cuteafd_ffi::nemochonk::DEFAULT_MAX_CONTEXT as u64)
                .div_ceil(PAGE_ROWS),
        )
        .context("NemoChonk attention max_pages overflow")?;
        let idx_heads = self.cfg.dsa.n_heads;
        let topk = self.cfg.dsa.topk;
        let mode = match phase {
            Phase::Decode => cuteafd_ffi::nemochonk::NemoChonkMqaMode::Decode,
            Phase::Prefill => cuteafd_ffi::nemochonk::NemoChonkMqaMode::Prefill,
        };
        let topk_scratch = if matches!(topk, 512 | 1024 | 2048) {
            u64::try_from(
                cuteafd_ffi::nemochonk::index_topk_scratch_bytes(
                    idx_heads, max_rows, max_pages, mode, topk,
                )
                .map_err(|e| anyhow::anyhow!("{e}"))?,
            )?
        } else {
            let base = u64::try_from(
                cuteafd_ffi::nemochonk::index_topk_scratch_bytes(
                    idx_heads, max_rows, max_pages, mode, 2048,
                )
                .map_err(|e| anyhow::anyhow!("{e}"))?,
            )?;
            base.max(checked_align_1024(product(
                "DSA synthetic top-k scratch",
                &[rows, topk as u64, 4],
            )?)?)
        };
        let mqa_scratch = if heads <= 128 {
            u64::try_from(
                cuteafd_ffi::nemochonk::sparse_mqa_scratch_bytes(
                    heads as usize,
                    max_rows,
                    mode,
                    None,
                )
                .map_err(|e| anyhow::anyhow!("{e}"))?,
            )?
        } else {
            0
        };
        Ok(topk_scratch.max(mqa_scratch))
    }

    /// Chunked/prefill GDP core scratch (`gdp_core_scratch_bytes` at prefill capacity).
    pub fn gdp_prefill_scratch(&self) -> Result<u64> {
        let conv = checked_align_1024(product(
            "GDP prefill conv scratch",
            &[PREFILL_CAPACITY, self.gdp.conv_dim_checked()?, 2],
        )?)?;
        let val = checked_align_1024(product(
            "GDP prefill value scratch",
            &[PREFILL_CAPACITY, self.gdp.out_dim_checked()?, 2],
        )?)?;
        conv.checked_add(val)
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
                    product("DSA indexer q_normed stage", &[rows, h, 2])?,
                    product("DSA indexer Q stage", &[rows, idx_q, 2])?,
                    product("DSA indexer Q fp8 stage", &[rows, idx_q])?,
                    product("DSA indexer K stage", &[rows, idx_k, 2])?,
                    product("DSA indexer weights bf16 stage", &[rows, idx_heads, 2])?,
                    product("DSA indexer weights f32 stage", &[rows, idx_heads, 4])?,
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
                product("MoE wire quant stage", &[rows, latent + latent / 32])?,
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
        let dsa_topk = u64::try_from(self.cfg.dsa.topk).context("NemoChonk dsa.topk overflows u64")?;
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
            plane("request_ids", product("request_ids plane", &[rows, 4])?),
            plane("page_table", product("page_table plane", &[batch, pages, 4])?),
            // Per-row causal cache lengths (used by both prefill & decode DSA indexer + sparse MQA).
            plane("seqlens", product("seqlens plane", &[rows, 4])?),
            plane(
                "cu_seqlens",
                product(
                    "cu_seqlens plane",
                    &[batch.checked_add(1).context("NemoChonk batch + 1 overflows")?, 4],
                )?,
            ),
            plane("rotated_inputs", 256),
        ];
        if self.has_dsa {
            planes.push(plane(
                "topk_indices",
                product("topk_indices plane", &[rows, dsa_topk, 4])?,
            ));
        }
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

/// Maximum native MTP chain depth reserved in step scratch (`draft.result`, `nemochonk.mtp.draft.staging`).
pub const MTP_MAX_DRAFTS: u64 = 3;

/// Host-written planes reserved for ordered H2D uploads in an MTP step.
pub const MTP_UPLOADS: [&str; 7] = [
    "tokens",
    "dsa.slots",
    "request_ids",
    "page_table",
    "seqlens",
    "rotated_inputs",
    "draft.index",
];

/// Carved planes of the MTP 1-layer DSA + LatentMoE step workspace (`nemochonk.mtp.scratch`).
pub fn mtp_planes(
    cfg: &NemoChonkConfig,
    decode_rows: u64,
    prefill_span: u64,
    context: u64,
) -> Result<Vec<Plane>> {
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
    let idx_heads = u64::try_from(mtp.dsa.n_heads).context("MTP dsa.n_heads overflows u64")?;
    let idx_k = u64::try_from(mtp.dsa.head_dim).context("MTP dsa.head_dim overflows u64")?;
    let idx_q = product("MTP indexer q_dim", &[idx_heads, idx_k])?;
    let shared_w = product(
        "MTP shared expert width",
        &[
            u64::try_from(cfg.moe.expert_hidden_dim).context("expert_hidden_dim overflows u64")?,
            u64::try_from(cfg.moe.num_shared_experts).context("num_shared_experts overflows u64")?,
        ],
    )?;
    let latent = u64::try_from(cfg.moe.expert_latent_dim).context("expert_latent_dim overflows u64")?;
    let experts = u64::try_from(cfg.moe.num_experts).context("num_experts overflows u64")?;
    let moe_topk = u64::try_from(cfg.moe.num_experts_per_tok).context("num_experts_per_tok overflows u64")?;
    let mtp_topk = u64::try_from(mtp.dsa.topk).context("mtp.dsa.topk overflows u64")?;
    let pages = context.div_ceil(PAGE_ROWS);

    let dsa_stage = sum_aligned(
        "MTP DSA stage",
        &[
            product("MTP Q stage", &[decode_rows, q_dim, 2])?,
            product("MTP K stage", &[decode_rows, kv_dim, 2])?,
            product("MTP V stage", &[decode_rows, kv_dim, 2])?,
            product("MTP O stage", &[decode_rows, q_dim, 2])?,
            product("MTP indexer q_normed stage", &[decode_rows, h, 2])?,
            product("MTP indexer Q stage", &[decode_rows, idx_q, 2])?,
            product("MTP indexer Q fp8 stage", &[decode_rows, idx_q])?,
            product("MTP indexer K stage", &[decode_rows, idx_k, 2])?,
            product("MTP indexer weights bf16 stage", &[decode_rows, idx_heads, 2])?,
            product("MTP indexer weights f32 stage", &[decode_rows, idx_heads, 4])?,
        ],
    )?;
    let ffn_stage = sum_aligned(
        "MTP FFN stage",
        &[
            product("MTP shared act stage", &[decode_rows, shared_w, 2])?,
            product("MTP shared out stage", &[decode_rows, h, 2])?,
            product("MTP latent down stage", &[decode_rows, latent, 2])?,
            product("MTP latent sum stage", &[decode_rows, latent, 2])?,
            product("MTP router logits stage", &[decode_rows, experts, 4])?,
            product("MTP topk ids stage", &[decode_rows, moe_topk, 4])?,
            product("MTP topk weights stage", &[decode_rows, moe_topk, 4])?,
            product("MTP wire quant stage", &[decode_rows, latent + latent / 32])?,
        ],
    )?;

    let max_rows_u = usize::try_from(decode_rows).context("MTP decode_rows overflow")?;
    let max_pages_u = usize::try_from(
        context
            .max(cuteafd_ffi::nemochonk::DEFAULT_MAX_CONTEXT as u64)
            .div_ceil(PAGE_ROWS),
    )
    .context("MTP max_pages overflow")?;
    let topk_scratch = if matches!(mtp.dsa.topk, 512 | 1024 | 2048) {
        u64::try_from(
            cuteafd_ffi::nemochonk::index_topk_scratch_bytes(
                mtp.dsa.n_heads,
                max_rows_u,
                max_pages_u,
                cuteafd_ffi::nemochonk::NemoChonkMqaMode::Decode,
                mtp.dsa.topk,
            )
            .map_err(|e| anyhow::anyhow!("{e}"))?,
        )?
    } else {
        let base = u64::try_from(
            cuteafd_ffi::nemochonk::index_topk_scratch_bytes(
                mtp.dsa.n_heads,
                max_rows_u,
                max_pages_u,
                cuteafd_ffi::nemochonk::NemoChonkMqaMode::Decode,
                2048,
            )
            .map_err(|e| anyhow::anyhow!("{e}"))?,
        )?;
        base.max(checked_align_1024(product(
            "MTP synthetic top-k scratch",
            &[decode_rows, mtp_topk, 4],
        )?)?)
    };
    let mqa_scratch = if n_heads <= 128 {
        u64::try_from(
            cuteafd_ffi::nemochonk::sparse_mqa_scratch_bytes(
                n_heads as usize,
                max_rows_u,
                cuteafd_ffi::nemochonk::NemoChonkMqaMode::Decode,
                None,
            )
            .map_err(|e| anyhow::anyhow!("{e}"))?,
        )?
    } else {
        0
    };
    let max_k = [h.checked_mul(2).context("MTP 2*dim overflow")?, q_dim, shared_w]
        .into_iter()
        .max()
        .unwrap_or(h);
    let max_n = [h, q_dim, shared_w].into_iter().max().unwrap_or(h);
    let mxfp8_records = checked_align(product(
        "MTP MXFP8 records",
        &[decode_rows.div_ceil(16), max_k.div_ceil(32), 528],
    )?)?;
    let mxfp8_f32 = checked_align(product("MTP MXFP8 f32 output", &[decode_rows, max_n, 4])?)?;
    let mxfp8_scratch = mxfp8_records
        .checked_add(mxfp8_f32)
        .context("MTP MXFP8 scratch overflow")?;
    let scratch = topk_scratch.max(mqa_scratch).max(mxfp8_scratch);

    let plane = |name, bytes| Plane { name, bytes };
    Ok(vec![
        plane("capture", product("MTP prefill hidden capture", &[prefill_span.max(decode_rows), h, 2])?),
        plane("eh_in", product("MTP linear input", &[decode_rows, 2, h, 2])?),
        plane("residual", product("MTP residual", &[decode_rows, h, 2])?),
        plane("shortcut", product("MTP shortcut_in", &[decode_rows, h, 2])?),
        plane("x", product("MTP x", &[decode_rows, h, 2])?),
        plane("delta", product("MTP delta", &[decode_rows, h, 2])?),
        plane("extra", product("MTP extra", &[decode_rows, h, 2])?),
        plane("stage", dsa_stage.max(ffn_stage)),
        plane("topk_indices", product("MTP DSA top-k indices", &[decode_rows, mtp_topk, 4])?),
        plane("tokens", product("MTP tokens", &[decode_rows, 4])?),
        plane("dsa.slots", product("MTP slots", &[decode_rows, 8])?),
        plane("request_ids", product("MTP request_ids", &[decode_rows, 4])?),
        plane("page_table", product("MTP page_table", &[decode_rows, pages, 4])?),
        plane("seqlens", product("MTP seqlens", &[decode_rows, 4])?),
        plane("rotated_inputs", 256),
        // Device-side MTP greedy draft token selection (`cuda_logits_greedy_f32_async` inside
        // captured DraftStep graph -> accumulated across 1..=MTP_MAX_DRAFTS steps into one
        // contiguous `draft.result` buffer: `[ids (MTP_MAX_DRAFTS*decode_rows) | status (...)]`,
        // downloaded in 1 stream drain + 1 single D2H copy).
        plane(
            "draft.argmax",
            product("MTP draft argmax", &[decode_rows.next_multiple_of(4), 4])?,
        ),
        plane(
            "draft.argmax_status",
            product("MTP draft argmax status", &[decode_rows.next_multiple_of(4), 4])?,
        ),
        plane(
            "draft.result",
            product("MTP draft ids+status", &[2, MTP_MAX_DRAFTS, decode_rows, 4])?,
        ),
        plane("draft.index", product("MTP draft gather index", &[decode_rows, 4])?),
        plane("scratch", scratch),
    ])
}

/// MTP 1-layer DSA + LatentMoE step workspace on the head GPU.
pub fn mtp_bytes(cfg: &NemoChonkConfig, decode_rows: u64, prefill_span: u64, context: u64) -> Result<u64> {
    mtp_planes(cfg, decode_rows, prefill_span, context)?
        .into_iter()
        .try_fold(0u64, |sum, p| {
            sum.checked_add(checked_align(p.bytes)?)
                .context("NemoChonk MTP workspace overflows")
        })
}

/// Pinned host upload planes for MTP catch-up / single-step ordered uploads.
pub fn mtp_uploads(cfg: &NemoChonkConfig, decode_rows: u64, context: u64) -> Result<Vec<(&'static str, u64)>> {
    let planes = mtp_planes(cfg, decode_rows, decode_rows, context)?;
    MTP_UPLOADS
        .iter()
        .map(|&name| {
            let p = planes
                .iter()
                .find(|p| p.name == name)
                .with_context(|| format!("missing MTP upload plane {name}"))?;
            Ok((name, checked_align(p.bytes)?))
        })
        .collect()
}

/// Per-step pinned host staging planes for one step of a depth-`MTP_MAX_DRAFTS` device-side
/// MTP draft round (`nemochonk.mtp.draft.staging`). Each step `0..MTP_MAX_DRAFTS` owns its own
/// disjoint pinned slice for every host-written MTP plane so all steps enqueue asynchronously
/// into the fixed graphed device operands with zero inter-step `cudaEventSynchronize` waits.
pub fn mtp_draft_staging_step_planes(
    cfg: &NemoChonkConfig,
    decode_rows: u64,
    context: u64,
) -> Result<Vec<Plane>> {
    let planes = mtp_planes(cfg, decode_rows, decode_rows, context)?;
    MTP_UPLOADS
        .iter()
        .map(|&name| {
            let p = planes
                .iter()
                .find(|p| p.name == name)
                .with_context(|| format!("missing MTP upload plane {name}"))?;
            Ok(Plane { name, bytes: p.bytes })
        })
        .collect()
}

/// 256-byte-aligned byte stride of one step in `nemochonk.mtp.draft.staging`.
pub fn mtp_draft_staging_step_bytes(
    cfg: &NemoChonkConfig,
    decode_rows: u64,
    context: u64,
) -> Result<u64> {
    mtp_draft_staging_step_planes(cfg, decode_rows, context)?
        .into_iter()
        .try_fold(0u64, |sum, p| {
            sum.checked_add(checked_align(p.bytes)?)
                .context("NemoChonk MTP draft staging step overflows")
        })
}

/// Total pinned host bytes for `nemochonk.mtp.draft.staging` (`MTP_MAX_DRAFTS` disjoint steps).
pub fn mtp_draft_staging_bytes(
    cfg: &NemoChonkConfig,
    decode_rows: u64,
    context: u64,
) -> Result<u64> {
    product(
        "NemoChonk MTP per-step draft staging",
        &[MTP_MAX_DRAFTS, mtp_draft_staging_step_bytes(cfg, decode_rows, context)?],
    )
}

/// Physical RTX W4A8 MXFP4 routed-expert workspace allocations (`scratch` and `output`).
/// Both `Whole` (1× RTX), `Fp8MoeTp2` (2× RTX), and `MtpExperts` allocate `scratch` and
/// `output` as two separate device buffers; charging them separately gives exact SM120
/// 2 MiB allocation granularity and sub-MiB pool rounding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RtxExpertWorkspace {
    pub scratch: u64,
    pub output: u64,
}

impl RtxExpertWorkspace {
    pub fn total(self) -> Result<u64> {
        self.scratch
            .checked_add(self.output)
            .context("RTX MXFP4 workspace total overflows")
    }
}

/// Onboarded RTX W4A8 MXFP4×MXFP8 ungated LatentMoE workspace parts (`scratch`, `output`)
/// for `expert_width` per GPU. Runtime startup overrides this offline bound with the exact
/// `manifest.json` `(scratch_bytes, output_bytes)` from `Whole::plan` / `Fp8MoeTp2::plan`.
pub fn rtx_mxfp4_workspace_parts(
    cfg: &NemoChonkConfig,
    expert_width: u64,
    max_rows: u64,
) -> Result<RtxExpertWorkspace> {
    let rows = max_rows.max(64);
    let latent = u64::try_from(cfg.moe.expert_latent_dim).context("expert_latent_dim overflows u64")?;
    let topk = u64::try_from(cfg.moe.num_experts_per_tok).context("num_experts_per_tok overflows u64")?;
    let experts = u64::try_from(cfg.moe.num_experts).context("num_experts overflows u64")?;
    let routed_rows = product("RTX MXFP4 routed rows", &[rows, topk])?;
    let grouped_rows = product("RTX MXFP4 grouped rows", &[experts, 128])?;
    let scratch_parts = [
        // 128-row grouped-GEMM MXFP8 FC1 intermediate + UE8M0 block-32 scales across all experts.
        product("RTX MXFP4 grouped FC1 intermediate", &[grouped_rows, expert_width])?,
        product("RTX MXFP4 grouped FC1 scales", &[grouped_rows, expert_width.div_ceil(32)])?,
        // Routed-row MXFP8 FC1 intermediate + scales + permuted latent inputs & scales.
        product("RTX MXFP4 routed FC1 intermediate", &[routed_rows, expert_width])?,
        product("RTX MXFP4 routed FC1 scales", &[routed_rows, expert_width.div_ceil(32)])?,
        product("RTX MXFP4 permuted input", &[routed_rows, latent])?,
        product("RTX MXFP4 permuted scales", &[routed_rows, latent.div_ceil(32)])?,
        // Per-token routed output in latent space + scatter/offset metadata.
        product("RTX MXFP4 routed output", &[routed_rows, latent, 2])?,
        product("RTX MXFP4 scatter indices", &[routed_rows, 4, 4])?,
        product(
            "RTX MXFP4 expert offsets",
            &[experts.checked_add(1).context("num_experts + 1 overflows")?, 4, 2],
        )?,
    ];
    let scratch = sum_aligned("RTX MXFP4 scratch", &scratch_parts)?;
    let output = product("RTX MXFP4 output", &[rows, latent, 2])?;
    Ok(RtxExpertWorkspace { scratch, output })
}

/// Combined offline RTX MXFP4 routed-expert workspace bound (`scratch + output`).
pub fn rtx_mxfp4_workspace(cfg: &NemoChonkConfig, expert_width: u64, max_rows: u64) -> Result<u64> {
    rtx_mxfp4_workspace_parts(cfg, expert_width, max_rows)?.total()
}

/// MTP local MXFP4 expert workspace parts (`scratch`, `output`) on the head GPU.
pub fn mtp_mxfp4_workspace_parts(
    cfg: &NemoChonkConfig,
    decode_rows: u64,
) -> Result<RtxExpertWorkspace> {
    let expert_width =
        u64::try_from(cfg.moe.expert_hidden_dim).context("expert_hidden_dim overflows u64")?;
    rtx_mxfp4_workspace_parts(cfg, expert_width, decode_rows.max(64))
}

/// MTP local MXFP4 expert workspace on the head GPU (sized for `DECODE_ROWS` verify/draft steps).
pub fn mtp_mxfp4_workspace(cfg: &NemoChonkConfig, decode_rows: u64) -> Result<u64> {
    mtp_mxfp4_workspace_parts(cfg, decode_rows)?.total()
}

/// Exact SM121 Spark W4A8 MXFP4×MXFP8 execution & pinned route/address staging workspace
/// for one Spark rank holding the distinct stored intermediate slice `widths` across its
/// admitted `executions` (matches `Fp8Worker::package_workspace` byte-for-byte).
pub fn spark_mxfp4_workspace(
    cfg: &NemoChonkConfig,
    widths: &[u32],
    executions: &cuteafd_core::SparkExecutions,
) -> Result<cuteafd_core::expert_geometry::SparkWorkspaceBytes> {
    use cuteafd_core::spark_executions::{
        mxfp8_act_row_bytes, segment_input_bytes, segment_scratch_bytes, SegmentArithmetic,
        SEGMENT_MAX_ROWS,
    };
    ensure!(
        !widths.is_empty(),
        "NemoChonk Spark MXFP4 workspace requires at least one distinct rank slice width"
    );
    let hidden = u32::try_from(cfg.moe.expert_latent_dim).context("expert_latent_dim overflows u32")?;
    ensure!(
        hidden > 0 && hidden % 32 == 0,
        "NemoChonk expert_latent_dim {hidden} must be a positive multiple of 32"
    );
    let experts = u32::try_from(cfg.moe.num_experts).context("num_experts overflows u32")?;
    let topk = u32::try_from(cfg.moe.num_experts_per_tok).context("num_experts_per_tok overflows u32")?;
    let wire_row = u64::from(hidden) + u64::from(hidden / 32);
    let wire_row_u32 = u32::try_from(wire_row).context("wire_row overflows u32")?;
    let route_row = u64::from(topk)
        .checked_mul(8)
        .context("Spark route row bytes overflow")?;
    let io_row = wire_row
        .checked_add(route_row)
        .and_then(|n| n.checked_add(u64::from(hidden) * 2))
        .context("Spark I/O row bytes overflow")?;

    executions.workspace_bytes(|extent| {
        let mut scratch = 0u64;
        let mut io = 0u64;
        let mut address_staging = 0u64;
        let cap = u64::from(extent.capacity);
        let base_io = cap.checked_mul(io_row).context("Spark base I/O overflows")?;
        let base_in = cap.checked_mul(wire_row).context("Spark base input overflows")?;

        for &width in widths {
            let act_row_bytes = mxfp8_act_row_bytes(width).with_context(|| {
                format!("NemoChonk Spark MXFP4 slice width {width} invalid for MXFP8 activation row")
            })?;
            let arithmetic = SegmentArithmetic::Stream { act_row_bytes };
            let compiled_scratch = segment_scratch_bytes(
                hidden,
                experts,
                topk,
                arithmetic,
                extent.compiled,
                extent.compiled,
            )
            .context("NemoChonk Spark compiled scratch overflows")?
            .max(256);
            scratch = scratch.max(compiled_scratch);
            io = io.checked_add(base_io).context("NemoChonk Spark I/O sum overflows")?;

            // `fp8-nemochonk_{nano,flash}` ships one row-addressed stream program (`minimum_rows = 1`).
            if let (Some(seg_rows), Some(staged_rows)) =
                (extent.segment_rows(), extent.staged_rows())
            {
                let seg_scratch = segment_scratch_bytes(
                    hidden,
                    experts,
                    topk,
                    arithmetic,
                    seg_rows,
                    SEGMENT_MAX_ROWS,
                )
                .context("NemoChonk Spark segmented scratch overflows")?;
                scratch = scratch.max(seg_scratch);
                let table_bytes = u64::from(seg_rows)
                    .checked_mul(16u64.checked_add(route_row).context("Spark table row overflows")?)
                    .context("NemoChonk Spark wave table bytes overflow")?;
                let staged_in = segment_input_bytes(extent.capacity, staged_rows, wire_row_u32, None)
                    .context("NemoChonk Spark segmented input overflows")?;
                let extra_in = staged_in
                    .checked_sub(base_in)
                    .context("NemoChonk Spark segmented input underflows base input")?;
                io = io
                    .checked_add(table_bytes)
                    .and_then(|n| n.checked_add(extra_in))
                    .context("NemoChonk Spark segmented I/O overflows")?;
                address_staging = address_staging
                    .checked_add(u64::from(extent.staging_rows) * 16)
                    .context("NemoChonk Spark address staging overflows")?;
            }
        }
        let route_staging = u64::from(extent.staging_rows)
            .checked_mul(route_row)
            .and_then(|n| n.checked_mul(widths.len() as u64))
            .context("NemoChonk Spark route staging overflows")?;
        let pinned_staging = route_staging
            .checked_add(address_staging)
            .context("NemoChonk Spark pinned staging overflows")?;
        Ok::<_, anyhow::Error>(cuteafd_core::OwnerBytes {
            scratch,
            io,
            pinned_staging,
        })
    })?
    .context("NemoChonk Spark MXFP4 workspace sum overflows")
}

/// Packed dense trellis scratch sizes for one coordinator rank (`nemochonk.r{g}.trellis.scratch`,
/// `nemochonk.head.trellis.scratch` on the ranks that hold the head, and `nemochonk.mtp.trellis.scratch` on `head_rank`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TrellisScratchBytes {
    pub body: u64,
    pub head: u64,
    pub mtp: u64,
}

/// Exported H128 scratch offsets use the compiled capacity even on short prompts.
pub const A8_PREFILL_ROWS: usize = 4096;

/// Trunk A8 prefill writes the full accumulator but never uses the 16-bit ingress or partials.
/// Decode and verification share those planes, in 64-row stripes for A8 decode.
#[allow(clippy::too_many_arguments)]
pub fn dense_prefill_layout(
    k: usize, n: usize, decode_rows: usize, rows: usize, fused: bool, book: &str,
    width: usize, prefill_bytes: usize, decode_bytes: Option<usize>,
) -> Result<ProjectionScratchLayout> {
    match decode_bytes {
        Some(bytes) => ProjectionScratchLayout::for_a8_prefill_a8_decode(
            k, n, decode_rows, rows, fused, book, width, prefill_bytes, bytes,
        ),
        None => ProjectionScratchLayout::for_a8_prefill_exact_decode(
            k, n, decode_rows, rows, fused, book, width, prefill_bytes,
        ),
    }
}

/// Dense trellis scratch bytes for
/// one coordinator rank's trunk compact core (`body`), vocabulary head (`head`, half on each rank when split),
/// and MTP compact core (`mtp` on `head_rank`). Returns zeroes when `compact_core` is empty.
/// When `dense_a8_decode` is `true` (`#1148`), charges `"a8_decode"` inside `"route arena"` for every
/// non-head trunk & MTP projection (at each `K`'s shared input-step arrival-counter owner width)
/// and covers the 4-matrix GDP stack (`cover_a8_decode_stack`) in `"route arena"` + `"accumulator"`.
#[allow(clippy::too_many_arguments)]
pub fn trellis_scratch_bytes(
    cfg: &NemoChonkConfig,
    compact_core: &BTreeMap<String, CoreProjection>,
    rank: usize,
    ranks: usize,
    trunk_rows: usize,
    decode_rows: usize,
    dense_a8_decode: bool,
    dense_a8_prefill: bool,
) -> Result<TrellisScratchBytes> {
    if compact_core.is_empty() {
        return Ok(TrellisScratchBytes::default());
    }
    let mut a8_k_owners = BTreeMap::<usize, usize>::new();
    if dense_a8_decode {
        for (stem, proj) in compact_core {
            if stem == "output" {
                continue;
            }
            let k = proj.shape[1];
            let n = proj.stored_outputs;
            a8_k_owners
                .entry(k)
                .and_modify(|v| *v = (*v).max(n))
                .or_insert(n);
            if ranks > 1
                && proj.split == cuteafd_loader_placement::formats::trellis_core::CoreSplit::Input
                && k % ranks == 0
            {
                a8_k_owners
                    .entry(k / ranks)
                    .and_modify(|v| *v = (*v).max(n))
                    .or_insert(n);
            }
        }
    }
    let mut body: Option<ProjectionScratchLayout> = None;
    let mut head: Option<ProjectionScratchLayout> = None;
    let mut mtp: Option<ProjectionScratchLayout> = None;
    let mode = CoreNumericsMode::Exl3Compact { bits: 6 };
    let head_gpu = super::weights::head_rank(ranks);
    let body_rows = trunk_rows.clamp(1, 4096);
    let head_rows = decode_rows.clamp(1, 4096);
    for (stem, proj) in compact_core {
        let Some(p) = part(cfg, &format!("{stem}.weight")) else { continue };
        let is_mtp = p == Part::MtpCore;
        let is_head = stem == "output";
        if !is_mtp && !is_trunk_core(p) {
            continue;
        }
        if is_mtp && rank != head_gpu {
            continue;
        }
        let (local_k, local_n, side) = if is_mtp {
            (proj.shape[1], proj.stored_outputs, 1usize)
        } else {
            let Some(sh) = share_for_mode(cfg, p, ranks, mode) else { continue };
            match sh {
                Share::Whole(owner) if owner != rank => continue,
                Share::Whole(_) | Share::Replicated => (proj.shape[1], proj.stored_outputs, 1usize),
                Share::Split => {
                    let wl = core::weight_layout(proj, rank, ranks)?;
                    let side = if wl.side == cuteafd_loader_io::formats::dense_trellis::TrellisSide::Input {
                        2
                    } else {
                        1
                    };
                    (wl.shape[1], wl.shape[0], side)
                }
            }
        };
        let rows = if is_mtp || is_head { head_rows } else { body_rows };
        let width = proj.width();
        let fused = ProjectionScratchLayout::has_fused_k8_route(local_k, local_n, side, width);
        let code = proj.codebook.native_name(proj.bits);
        let decode_bytes = if dense_a8_decode && !is_head {
            let owner_n = a8_k_owners.get(&local_k).copied().unwrap_or(local_n).max(local_n);
            let a8_bytes = cuteafd_ffi::dense_trellis::fitq_a8_decode_scratch_bytes(
                cuteafd_ffi::dense_trellis::FITQ_A8_DECODE_MAX_ROWS,
                local_k,
                owner_n,
            )
            .map_err(|err| anyhow::anyhow!("NemoChonk FITQ A8 decode scratch for {stem}: {err}"))?;
            Some(a8_bytes)
        } else { None };
        let layout = if dense_a8_prefill && !is_head && !is_mtp {
            dense_prefill_layout(
                local_k, local_n, head_rows, rows, fused, code, width,
                cuteafd_ffi::dense_trellis::fitq_a8_scratch_bytes(A8_PREFILL_ROWS, local_k)?,
                decode_bytes,
            )?
        } else {
            let exact = ProjectionScratchLayout::for_exact_core(local_k, local_n, rows, fused, code, width)?;
            match decode_bytes {
                Some(bytes) => exact.with_a8_decode(bytes)?,
                None => exact,
            }
        };
        let slot = if is_mtp {
            &mut mtp
        } else if is_head {
            &mut head
        } else {
            &mut body
        };
        match slot {
            Some(acc) => acc.merge(&layout)?,
            None => *slot = Some(layout),
        }
    }
    if dense_a8_decode && compact_core.values().any(|p| p.codebook.is_fitq()) {
        if let Some(body_layout) = body.as_mut() {
            let stacks = super::fitq2::gdp_stacks(cfg, ranks, |stem| compact_core.get(stem).map(|p| p.bits))?;
            for stack_key in stacks.into_values() {
                let stack_rows = head_rows
                    .min(body_layout.rows)
                    .min(cuteafd_ffi::dense_trellis::FITQ_A8_DECODE_MAX_ROWS);
                let stack_scratch = cuteafd_ffi::dense_trellis::fitq_a8_decode_scratch_bytes(
                    cuteafd_ffi::dense_trellis::FITQ_A8_DECODE_MAX_ROWS,
                    stack_key.input(),
                    stack_key.output(),
                )
                .map_err(|err| anyhow::anyhow!("NemoChonk FITQ A8 decode GDP stack scratch: {err}"))?;
                body_layout.cover_a8_decode_stack(stack_rows, stack_key.output(), stack_scratch)?;
            }
        }
    }
    Ok(TrellisScratchBytes {
        body: body.map_or(Ok(0), |l| l.packed_bytes().map(|b| b as u64))?,
        head: head.map_or(Ok(0), |l| l.packed_bytes().map(|b| b as u64))?,
        mtp: mtp.map_or(Ok(0), |l| l.packed_bytes().map(|b| b as u64))?,
    })
}

/// Maximum SM count compiled into SM120/SM121 EXL3 AOT workspaces
/// (`b12x/moe/_shared/kernels/w4a16/mixed_trellis.py`: `EXL3_AOT_MAX_SMS`).
const SM120_EXL3_AOT_MAX_SMS: u64 = cuteafd_loader_plan::plan::fitq_bank::export_sms(false);
const SM121_EXL3_AOT_MAX_SMS: u64 = cuteafd_loader_plan::plan::fitq_bank::export_sms(true);
/// Minimum direct-owner allocation floor enforced by `Exl3WorkspaceLayout::from_manifests`.
const EXL3_MIN_OWNER_BYTES: u64 = 16;

/// Mirror `b12x.moe._shared.kernels.w4a16.host.max_packed_route_slots`.
fn exl3_max_packed_route_slots(numel: u64, block_size: u64, num_experts: u64) -> Result<u64> {
    ensure!(block_size > 0, "EXL3 route block_size must be positive");
    let pad = product("EXL3 route slot padding", &[num_experts, block_size - 1])?;
    let mut slots = numel
        .checked_add(pad)
        .context("EXL3 max_packed_route_slots overflows")?;
    if numel < num_experts {
        let direct = product("EXL3 small-numel route slots", &[numel, block_size])?;
        slots = slots.min(direct);
    }
    Ok(slots)
}

/// Mirror `b12x.moe._shared.kernels.w4a16.host.route_pack_capacity`: returns
/// `(bucketed_route_slots, bucketed_route_blocks)`.
fn exl3_route_pack_capacity(
    cap: u64,
    topk: u64,
    block_size: u64,
    num_experts: u64,
) -> Result<(u64, u64)> {
    let tok_cap = cap
        .max(1)
        .checked_next_power_of_two()
        .context("EXL3 route token bucket overflows u64")?;
    let numel_cap = product("EXL3 route bucket numel", &[tok_cap, topk])?;
    let slots = exl3_max_packed_route_slots(numel_cap, block_size, num_experts)?.max(1);
    let blocks = slots.div_ceil(block_size).max(1);
    Ok((slots, blocks))
}

/// Mirror `b12x.moe._shared.kernels.w4a16.host.packed_gemm_scratch_elements * 4` (FP32).
fn exl3_packed_gemm_scratch_bytes(
    size_n: u64,
    raw_route_slots: u64,
    block_size: u64,
    sms: u64,
) -> Result<u64> {
    let cap_elems = product("EXL3 GEMM scratch cap", &[sms, 4, block_size, 256])?;
    let mut elems =
        product("EXL3 GEMM scratch elements", &[size_n, raw_route_slots])?.min(cap_elems);
    if block_size == 8 {
        elems = elems
            .checked_mul(2)
            .context("EXL3 block-8 GEMM scratch overflows")?;
    }
    product("EXL3 GEMM scratch bytes", &[elems.max(1), 4])
}

/// Exact direct-owner buffer byte breakdown for one ungated (`clamped_relu2`) NemoChonk
/// EXL3/FITQ capacity specialization, matching `b12x`'s `_make_mixed_trellis_buffers` +
/// `export_b12x_exl3_aot.py` (`rotation_up` and `fc2` alias `rotation_gate`; `fc1` is
/// single-width `1 * width`; `workspace` is zero-on-create private per retained capacity).
/// The INT8 prefill program of a slot package has its own, smaller buffers ([`Self::compute_a8_prefill`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct UngatedExl3CapacityBuffers {
    pub rotation_gate: u64,
    pub fc1: u64,
    pub activated: u64,
    /// The INT8 prefill program's own `fc2`; 0 where `fc2` lies in `rotation_gate`.
    pub fc2: u64,
    pub output: u64,
    pub packed_route_indices: u64,
    pub block_expert_ids: u64,
    pub packed_route_count: u64,
    pub expert_offsets: u64,
    pub expert_counts: u64,
    pub fc1_scratch: u64,
    pub fc2_scratch: u64,
    pub workspace: u64,
}

impl UngatedExl3CapacityBuffers {
    fn compute(
        hidden: u64,
        width: u64,
        experts: u64,
        topk: u64,
        cap: u64,
        block_size: u64,
        sms: u64,
        output_elem_bytes: u64,
    ) -> Result<Self> {
        let routes = product("EXL3 routed rows", &[cap, topk])?;
        let raw_slots = exl3_max_packed_route_slots(routes, block_size, experts)?;
        let (bucket_slots, bucket_blocks) =
            exl3_route_pack_capacity(cap, topk, block_size, experts)?;
        let ws_words = product("EXL3 workspace SM words", &[sms, 4])?
            .checked_add(2)
            .context("EXL3 workspace words overflow")?;
        Ok(Self {
            rotation_gate: product("EXL3 rotation_gate", &[routes, hidden, 2])?,
            fc1: product("EXL3 fc1", &[routes, width, 2])?,
            activated: product("EXL3 activated", &[routes, width, 2])?,
            fc2: 0,
            output: product("EXL3 output", &[cap, hidden, output_elem_bytes])?,
            packed_route_indices: product("EXL3 packed_route_indices", &[bucket_slots, 4])?,
            block_expert_ids: product("EXL3 block_expert_ids", &[bucket_blocks, 4])?,
            packed_route_count: 4,
            expert_offsets: product(
                "EXL3 expert_offsets",
                &[experts.checked_add(1).context("num_experts + 1 overflows")?, 4],
            )?,
            expert_counts: product("EXL3 expert_counts", &[experts, 4])?,
            fc1_scratch: exl3_packed_gemm_scratch_bytes(width, raw_slots, block_size, sms)?,
            fc2_scratch: exl3_packed_gemm_scratch_bytes(hidden, raw_slots, block_size, sms)?,
            workspace: product("EXL3 workspace", &[ws_words, 4])?,
        })
    }

    /// The buffers of a slot package's INT8 prefill program (`m<capacity>-a8`, above 128 rows) for ungated experts,
    /// as SparkInfer's `make_slot_buffers` sizes them (`fitq2_slots_ws_a8_host.py`): one rotated INT8 row per token
    /// (`hidden` bytes, and `hidden / 16` of scales in `fc1`), INT8 activations with one F16 scale for every 16
    /// values in 16-byte rows, and no FC1 or FC2 rows. The private zeroed `workspace` holds 1536 B of counters, the
    /// FC2 accumulators (one i32 per output on the cards; the last two 256-wide output tiles on a Spark, whose core
    /// finalizes the sum itself) and one word per token, rounded up to 256 B. Routes pack in blocks of 64.
    fn compute_a8_prefill(hidden: u64, width: u64, experts: u64, topk: u64, cap: u64, spark: bool) -> Result<Self> {
        let routes = product("FITQ A8 routed rows", &[cap, topk])?;
        let (bucket_slots, bucket_blocks) = exl3_route_pack_capacity(cap, topk, 64, experts)?;
        let stride = width
            .checked_add(width / 16)
            .context("FITQ A8 activated stride overflows")?
            .next_multiple_of(16);
        let accumulators = product("FITQ A8 accumulators", &[cap, 4, if spark { hidden.min(512) } else { hidden }])?;
        let tokens = product("FITQ A8 token words", &[cap, 4])?.next_multiple_of(256);
        Ok(Self {
            rotation_gate: product("FITQ A8 rotation_gate", &[cap, hidden])?,
            fc1: product("FITQ A8 fc1", &[cap, hidden])? / 16,
            activated: product("FITQ A8 activated", &[routes, stride])?,
            fc2: 16,
            output: product("FITQ A8 output", &[cap, hidden, if spark { 2 } else { 4 }])?,
            packed_route_indices: product("FITQ A8 packed_route_indices", &[bucket_slots, 4])?,
            block_expert_ids: product("FITQ A8 block_expert_ids", &[bucket_blocks, 4])?,
            packed_route_count: 4,
            expert_offsets: product(
                "FITQ A8 expert_offsets",
                &[experts.checked_add(1).context("num_experts + 1 overflows")?, 4],
            )?,
            expert_counts: product("FITQ A8 expert_counts", &[experts, 4])?,
            fc1_scratch: 16,
            fc2_scratch: 16,
            workspace: 1536u64
                .checked_add(accumulators)
                .and_then(|bytes| bytes.checked_add(tokens))
                .context("FITQ A8 workspace overflows")?,
        })
    }
}

/// The `buffers` and `fitq_ws_a8` records of an INT8 prefill export (`m<capacity>-a8`), for the program banks that
/// tests write: the sizes of [`UngatedExl3CapacityBuffers::compute_a8_prefill`], which a test holds against the
/// compiled programs, and the exporter's contract of ungated experts (one SUH row for every expert; FP32 sums
/// finalized after the kernel on a card, BF16 sums finalized in it on a Spark).
#[cfg(any(test, feature = "test-support"))]
pub fn a8_prefill_export_records(cfg: &NemoChonkConfig, width: u64, capacity: u32, spark: bool) -> Result<[serde_json::Value; 2]> {
    let b = UngatedExl3CapacityBuffers::compute_a8_prefill(
        cfg.moe.expert_latent_dim as u64, width, cfg.moe.num_experts as u64, cfg.moe.num_experts_per_tok as u64,
        u64::from(capacity), spark,
    )?;
    let output = if spark { "torch.bfloat16" } else { "torch.float32" };
    let buffers: serde_json::Map<String, serde_json::Value> = [
        ("rotation_gate", "torch.float16", "rotation_gate", b.rotation_gate),
        ("rotation_up", "torch.float16", "rotation_gate", b.rotation_gate),
        ("fc1", "torch.float16", "fc1", b.fc1),
        ("activated", "torch.float16", "activated", b.activated),
        ("fc2", "torch.float16", "fc2", b.fc2),
        ("output", output, "output", b.output),
        ("packed_route_indices", "torch.int32", "packed_route_indices", b.packed_route_indices),
        ("block_expert_ids", "torch.int32", "block_expert_ids", b.block_expert_ids),
        ("packed_route_count", "torch.int32", "packed_route_count", b.packed_route_count),
        ("expert_offsets", "torch.int32", "expert_offsets", b.expert_offsets),
        ("expert_counts", "torch.int32", "expert_counts", b.expert_counts),
        ("fc1_scratch", "torch.float32", "fc1_scratch", b.fc1_scratch),
        ("fc2_scratch", "torch.float32", "fc2_scratch", b.fc2_scratch),
        ("workspace", "torch.int32", "workspace", b.workspace),
    ].into_iter().map(|(name, dtype, owner, bytes)| (name.to_owned(), serde_json::json!({
        "bytes": bytes, "dtype": dtype, "allocation": owner, "zero_on_create": name == "workspace",
    }))).collect();
    let sum_input = if spark { ("fc2", 0) } else { ("workspace", 1536) };
    let contract = serde_json::json!({
        "abi_version": 315, "schedule": "fused", "accum_bits": 32, "workspace_words": b.workspace / 4,
        "tok_exp_off": b.workspace - (u64::from(capacity) * 4).next_multiple_of(256),
        "in_kernel_finalize": spark, "activated_stride_bytes": (width + width / 16).next_multiple_of(16),
        "sum_input": {"buffer": sum_input.0, "offset_bytes": sum_input.1},
        "zero_initialized": true, "exclusive_owner": true, "prefill_only": true, "prerotate": true,
        "broadcast_suh": true, "shared_fc1_rotation": false,
    });
    Ok([buffers.into(), contract])
}

/// SM121 Spark packed-route M block for ungated NemoChonk (`package_exl3_aot.py`:
/// cooperative `route_block = 8` for decode `<= 128`, warp-specialized `ws_route_block = 64`
/// for prefill `> 128`).
const fn spark_exl3_route_block(capacity: u32) -> u64 {
    if capacity > 128 { 64 } else { 8 }
}

/// SM120 RTX packed-route M block for ungated NemoChonk (`package_exl3_aot.py`):
/// - Two-tier MUL1/MCG packages: `8` for `<= 128`, `32` at `256` (`_WS_S14_M256`), `64` for
///   `>= 1024` (`_WS_S14`).
/// - FITQ 2.0 slot packages (#1053): `8` for `<= 128`, `64` above, as on the Sparks.
const fn rtx_exl3_route_block(capacity: u32, recipe: Exl3Recipe) -> u64 {
    match recipe {
        Exl3Recipe::TwoTier if capacity == 256 => 32,
        _ => spark_exl3_route_block(capacity),
    }
}

/// The kind of a routed EXL3/FITQ package, which sets its prefill programs' route block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Exl3Recipe {
    /// A MUL1 or MCG package of two tiers.
    TwoTier,
    /// A FITQ 2.0 slot package, whose programs each own the absent-slot guard too.
    Slots,
}

impl Exl3Recipe {
    /// The recipe of a package of these tiers: a slot package's are its class menu.
    fn of_tiers(tiers: &[usize]) -> Self {
        use cuteafd_loader_io::formats::fitq2::slots::SlotClass;
        if SlotClass::ALL.iter().any(|class| class.menu() == tiers) { Self::Slots } else { Self::TwoTier }
    }

    fn of(backend: &super::weights::RoutedBackend) -> Result<Self> {
        match backend {
            super::weights::RoutedBackend::Exl3 { codebook, .. } if codebook.is_fitq() => Ok(Self::Slots),
            super::weights::RoutedBackend::Exl3 { .. } => Ok(Self::TwoTier),
            super::weights::RoutedBackend::Mxfp4 => bail!("NemoChonk MXFP4 experts have no EXL3 workspace"),
        }
    }
}

/// Total scratch and private bytes of one package, matching
/// `Exl3WorkspaceLayout::from_manifests_with_align(..., Standard)` across
/// all retained `capacities` for an ungated (`clamped_relu2`) NemoChonk EXL3/FITQ owner:
/// takes the exact per-buffer maximum (with the 16-byte floor) across all retained
/// capacities for the 11 shared buffers (capturing non-monotonic `block_expert_ids` when
/// `route_block` jumps from `8` to `64`), plus per-capacity private `workspace` and
/// `trellis_lut` (`4096 B`), and a slot program's 64 B guard. Under INT8 `prefill` the capacities
/// above 128 rows are the slot package's `m<capacity>-a8` programs, which add their own 16 B `fc2`.
#[allow(clippy::too_many_arguments)]
fn ungated_exl3_scratch_bytes(
    cfg: &NemoChonkConfig,
    width: u64,
    experts: u64,
    capacities: &[u32],
    sms: u64,
    output_elem_bytes: u64,
    recipe: Exl3Recipe,
    prefill: fitq_decode::Policy,
    package_count: usize,
    route_block_for_cap: impl Fn(u32) -> u64,
) -> Result<(u64, u64)> {
    ensure!(
        prefill == fitq_decode::Policy::Exact || recipe == Exl3Recipe::Slots,
        "NemoChonk routed INT8 prefill requires a FITQ 2.0 slot package"
    );
    ensure!(
        !capacities.is_empty(),
        "NemoChonk EXL3 workspace requires at least one retained capacity"
    );
    ensure!(
        package_count > 0,
        "NemoChonk EXL3 workspace requires at least one bound package"
    );
    let geometry = crate::placement::families::nemochonk::geometry(cfg);
    let hidden = u64::from(geometry.hidden);
    let topk = u64::from(geometry.topk);
    let lut_bytes =
        cuteafd_core::spark_executions::Exl3SegmentGeometry::LUT_BYTES.max(EXL3_MIN_OWNER_BYTES);
    let guard_bytes = match recipe {
        Exl3Recipe::Slots => cuteafd_loader_io::formats::fitq2::slots::SLOT_SENTINEL_BYTES as u64,
        Exl3Recipe::TwoTier => 0,
    };

    let mut shared = [0u64; 12];
    let mut private_total = 0u64;
    for &cap in capacities {
        let bufs = if prefill.routed_a8(cap) {
            UngatedExl3CapacityBuffers::compute_a8_prefill(
                hidden,
                width,
                experts,
                topk,
                u64::from(cap),
                sms == SM121_EXL3_AOT_MAX_SMS,
            )?
        } else {
            UngatedExl3CapacityBuffers::compute(
                hidden,
                width,
                experts,
                topk,
                u64::from(cap),
                route_block_for_cap(cap),
                sms,
                output_elem_bytes,
            )?
        };
        let cap_shared = [
            bufs.rotation_gate,
            bufs.fc1,
            bufs.activated,
            bufs.fc2,
            bufs.output,
            bufs.packed_route_indices,
            bufs.block_expert_ids,
            bufs.packed_route_count,
            bufs.expert_offsets,
            bufs.expert_counts,
            bufs.fc1_scratch,
            bufs.fc2_scratch,
        ];
        // Only `fc2` can be absent as an owner (0): in 16-bit programs it lies in `rotation_gate`.
        for (slot, raw) in shared.iter_mut().zip(cap_shared).filter(|(_, raw)| *raw > 0) {
            *slot = (*slot).max(raw.max(EXL3_MIN_OWNER_BYTES));
        }
        let ws_bytes = bufs.workspace.max(EXL3_MIN_OWNER_BYTES);
        private_total = private_total
            .checked_add(ws_bytes)
            .and_then(|v| v.checked_add(lut_bytes + guard_bytes))
            .context("NemoChonk EXL3 per-capacity private workspace overflows")?;
    }
    let all_private = private_total
        .checked_mul(package_count as u64)
        .context("NemoChonk EXL3 multi-package private workspace overflows")?;
    let total = shared
        .iter()
        .try_fold(all_private, |acc, &b| {
            acc.checked_add(b)
                .context("NemoChonk EXL3 shared workspace sum overflows")
        })?;
    Ok((total, private_total))
}

/// Offline SM120 RTX EXL3/FITQ routed-expert workspace `(scratch, output)` parts matching
/// `Exl3Tp2::allocation_sizes_for_selection_aligned` (`Exl3WorkspaceLayout::from_manifests`
/// across the retained capacities of `max_rows` + `exl3_rtx_output_bytes(max_rows, hidden)`).
/// Under routed INT8 decode the retained decode programs are the slot package's `m{1,16,64}-a8-decode`,
/// whose buffers have the sizes of a 16-bit decode program of the same capacity. Under routed INT8 prefill the
/// capacities above 128 rows are its `m<capacity>-a8` programs.
pub fn rtx_exl3_workspace_parts_for_backend(
    cfg: &NemoChonkConfig,
    expert_width: u64,
    max_rows: u64,
    backend: &super::weights::RoutedBackend,
    programs: fitq_decode::RoutedPrograms,
) -> Result<RtxExpertWorkspace> {
    rtx_exl3_workspace_parts_for_backend_packages(cfg, expert_width, max_rows, backend, programs, 1)
}

/// Multi-package version of [`rtx_exl3_workspace_parts_for_backend`] (e.g. `package_count = 2`
/// when uniform `ZeroFilledFull` and compact ragged layers share one RTX scratch arena).
pub fn rtx_exl3_workspace_parts_for_backend_packages(
    cfg: &NemoChonkConfig,
    expert_width: u64,
    max_rows: u64,
    backend: &super::weights::RoutedBackend,
    programs: fitq_decode::RoutedPrograms,
    package_count: usize,
) -> Result<RtxExpertWorkspace> {
    rtx_exl3_workspace_parts_with_recipe(
        cfg,
        expert_width,
        max_rows,
        Exl3Recipe::of(backend)?,
        programs,
        package_count,
    )
}

fn rtx_exl3_workspace_parts_with_recipe(
    cfg: &NemoChonkConfig,
    expert_width: u64,
    max_rows: u64,
    recipe: Exl3Recipe,
    programs: fitq_decode::RoutedPrograms,
    package_count: usize,
) -> Result<RtxExpertWorkspace> {
    ensure!(
        programs.decode == fitq_decode::Policy::Exact || recipe == Exl3Recipe::Slots,
        "NemoChonk routed INT8 decode requires a FITQ 2.0 slot package"
    );
    let geometry = crate::placement::families::nemochonk::geometry(cfg);
    let policy = cuteafd_core::Exl3RowPolicy::for_geometry(geometry);
    let rows = usize::try_from(max_rows.max(1)).context("RTX EXL3 max_rows overflows usize")?;
    let capacities = programs.capacities(policy, rows)?;
    let (scratch, _) = ungated_exl3_scratch_bytes(
        cfg,
        expert_width,
        u64::from(geometry.experts),
        &capacities,
        SM120_EXL3_AOT_MAX_SMS,
        4,
        recipe,
        programs.prefill,
        package_count,
        |cap| rtx_exl3_route_block(cap, recipe),
    )?;
    let output = cuteafd_loader_placement::serving_capacity::exl3_rtx_output_bytes(
        max_rows,
        u64::from(geometry.hidden),
    )
    .map_err(|err| anyhow::anyhow!("NemoChonk RTX EXL3 output bytes: {err}"))?;
    Ok(RtxExpertWorkspace { scratch, output })
}

/// Offline MTP EXL3/FITQ expert workspace `(scratch, output)` parts on the head GPU
/// (whole `rtx-tp1` expert width, sized for `decode_rows` — matching
/// `MtpExpertsBackend::plan_fitq2_workspace` byte-for-byte) for a package of `tiers`, under the routed `decode`.
pub fn mtp_exl3_workspace_parts(
    cfg: &NemoChonkConfig,
    tiers: &[usize],
    decode_rows: u64,
    decode: fitq_decode::Policy,
) -> Result<RtxExpertWorkspace> {
    let expert_width =
        u64::try_from(cfg.moe.expert_hidden_dim).context("expert_hidden_dim overflows u64")?;
    // The drafter binds decode capacities only: no prefill program reaches it.
    let programs = fitq_decode::RoutedPrograms { decode, ..fitq_decode::Policy::Exact.into() };
    rtx_exl3_workspace_parts_with_recipe(cfg, expert_width, decode_rows, Exl3Recipe::of_tiers(tiers), programs, 1)
}

/// Derive exact package-backed SM120 RTX (or MTP `rtx_gpus = 1`) FITQ 2.0 workspace
/// `(scratch, output)` from installed `exl3/exl3-nemochonk_{nano,flash}-k<tiers>-fitq/rtx-tp{1,2}/m<cap>/v41_exl3.json`
/// manifests (matching `Exl3Tp2::allocation_sizes_for_selection_aligned` byte-for-byte,
/// including `slot_sentinel` for slot-class packages). Routed INT8 `decode` sizes the installed
/// `m{1,16,64}-a8-decode` programs in place of the 16-bit decode ones. Returns `Ok(None)` when no installed
/// SM120 layout directory exists yet (offline pre-export planning); fails closed on partial
/// or malformed packages.
#[allow(clippy::too_many_arguments)]
pub fn rtx_exl3_workspace_from_fitq2_if_installed(
    cfg: &NemoChonkConfig,
    codebook: cuteafd_loader_io::Exl3Codebook,
    tiers: &[usize],
    rtx_gpus: usize,
    max_rows: u64,
    requested: cuteafd_loader_placement::plan::fitq_prefill::Request,
    decode: fitq_decode::Decode,
    a8_block: Option<cuteafd_loader_io::formats::fitq2::A8Block>,
    manifest: Option<&std::path::Path>,
) -> Result<Option<RtxExpertWorkspace>> {
    rtx_exl3_workspace_from_fitq2_packages_if_installed(
        cfg,
        codebook,
        tiers,
        rtx_gpus,
        max_rows,
        requested,
        decode,
        a8_block,
        manifest,
        &[false],
    )
}

/// Multi-package version of [`rtx_exl3_workspace_from_fitq2_if_installed`]: sizes shared scratch
/// once across all bound `ragged_modes` (`&[false]`, `&[true]`, or `&[false, true]`) plus each
/// bound package's private storage via `Exl3WorkspaceLayout::from_packages_with_align`.
#[allow(clippy::too_many_arguments)]
pub fn rtx_exl3_workspace_from_fitq2_packages_if_installed(
    cfg: &NemoChonkConfig,
    codebook: cuteafd_loader_io::Exl3Codebook,
    tiers: &[usize],
    rtx_gpus: usize,
    max_rows: u64,
    requested: cuteafd_loader_placement::plan::fitq_prefill::Request,
    decode: fitq_decode::Decode,
    a8_block: Option<cuteafd_loader_io::formats::fitq2::A8Block>,
    manifest: Option<&std::path::Path>,
    ragged_modes: &[bool],
) -> Result<Option<RtxExpertWorkspace>> {
    use cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms;
    ensure!(
        !ragged_modes.is_empty(),
        "NemoChonk RTX FITQ 2.0 workspace sizing requires at least one ragged mode"
    );
    ensure!(
        matches!(rtx_gpus, 1 | 2) && cfg.moe.expert_hidden_dim % rtx_gpus == 0,
        "NemoChonk RTX FITQ 2.0 requires 1 or 2 GPUs dividing expert_hidden_dim {}, got {rtx_gpus}",
        cfg.moe.expert_hidden_dim
    );
    let routed = super::weights::RoutedBackend::Exl3 {
        codebook,
        tiers: tiers.to_vec(),
    };
    let policy = crate::placement::families::nemochonk::check_fitq2_prefill(
        requested, &routed, a8_block,
    )?;
    if decode.routed == fitq_decode::Policy::Int8 {
        crate::placement::families::nemochonk::check_fitq2_decode(
            decode.into(), std::path::Path::new("nemochonk"), &routed,
            codebook == cuteafd_loader_io::Exl3Codebook::FitqF32,
            a8_block, fitq_decode::MAX_ROWS as usize, 0,
        )?;
    }
    let Some(family) = crate::plan::families::nemochonk::exl3_package_family(cfg) else {
        return Ok(None);
    };
    let pkg_name = codebook.package_name(family, tiers);
    let root = manifest
        .and_then(|p| p.parent())
        .unwrap_or_else(|| std::path::Path::new("/opt/cuteafd/share"));
    let pkg_dir = super::fitq2::resolve_exl3_package_dir(root, &pkg_name);
    let layout_dir = pkg_dir.join(format!("rtx-tp{rtx_gpus}"));
    if !layout_dir.is_dir() {
        return Ok(None);
    }
    let geom = crate::placement::families::nemochonk::geometry(cfg);
    let row_policy = cuteafd_core::Exl3RowPolicy::for_geometry(geom);
    let rows = usize::try_from(max_rows.max(1)).context("RTX FITQ 2.0 max_rows overflows usize")?;
    let programs = RoutedPrograms { prefill: policy, decode: decode.routed, c6_decode: false };
    let caps = programs.capacities(row_policy, rows)?;
    let width = cfg.moe.expert_hidden_dim / rtx_gpus;
    let mut tile_order = None;
    let mut package_manifests = Vec::with_capacity(ragged_modes.len());
    for &ragged in ragged_modes {
        let mut manifests = Vec::with_capacity(caps.len());
        for &cap in &caps {
            let cap_dir = layout_dir.join(programs.export_for(cap, ragged));
            let path = cap_dir.join("v41_exl3.json");
            let doc: serde_json::Value = cuteafd_loader_io::read_json_file(&path)
                .with_context(|| format!("reading NemoChonk SM120 FITQ 2.0 manifest {}", path.display()))?;
            if codebook == cuteafd_loader_io::Exl3Codebook::FitqF32 {
                super::fitq2::verify_fitq2_routed_manifest_with_experts_ragged(
                    &doc,
                    cfg,
                    tiers,
                    Some(width),
                    cfg.moe.num_experts,
                    Some([12, 0]),
                    a8_block,
                    requested,
                    decode,
                    Some(cap),
                    ragged,
                )
                .with_context(|| format!("verifying {}", path.display()))?;
                let order = super::fitq2::parse_fitq2_routed_layout(&doc)
                    .with_context(|| format!("verifying Option-C layout {}", path.display()))?;
                super::fitq2::merge_consistent_tile_order(&mut tile_order, order, &path, "RTX")?;
            } else {
                ensure!(!ragged, "non-FITQ package cannot bind ragged export {}", path.display());
                codebook.check_aot_manifest(&doc)?;
                cuteafd_loader_placement::plan::fitq_prefill::check_a8_form(&doc)?;
                let is_a8 = cuteafd_loader_placement::plan::fitq_prefill::manifest_a8(&doc)?;
                ensure!(
                    is_a8 == policy.routed_a8(cap),
                    "{}: manifest activations a8={is_a8} differs from resolved policy {policy} for m{cap}",
                    path.display()
                );
            }
            manifests.push(doc);
        }
        package_manifests.push(manifests);
    }
    let refs: Vec<&[serde_json::Value]> = package_manifests.iter().map(Vec::as_slice).collect();
    let layout = cuteafd_loader_placement::serving_capacity::Exl3WorkspaceLayout::from_packages_with_align(
        &refs,
        false,
        cuteafd_loader_placement::serving_capacity::Exl3Epilogue::Sum,
        cuteafd_loader_placement::serving_capacity::Exl3WorkspaceAlign::for_rtx_geometry(geom),
    )
    .map_err(|err| anyhow::anyhow!("NemoChonk SM120 FITQ 2.0 RTX workspace layout: {err}"))?;
    let scratch = layout
        .bytes()
        .map_err(|err| anyhow::anyhow!("NemoChonk SM120 FITQ 2.0 RTX scratch bytes: {err}"))?;
    let output = cuteafd_loader_placement::serving_capacity::exl3_rtx_output_bytes(
        max_rows,
        u64::from(geom.hidden),
    )
    .map_err(|err| anyhow::anyhow!("NemoChonk SM120 FITQ 2.0 RTX output bytes: {err}"))?;
    Ok(Some(RtxExpertWorkspace { scratch, output }))
}

/// Shared package-derived SM121 Spark EXL3/FITQ execution workspace from a rank's retained
/// `v41_exl3.json` manifests (delegating directly to `spark_slots::exl3_package_owner_bytes_from_manifests`).
///
/// Because NemoChonk uses BF16 ingress (`geometry.exl3_bf16_input() == true`), `exl3_has_segments`
/// skips merged-wave segments and allocates the singleton package layout plus one BF16 input plane
/// and routes (`spark_slots.rs:524-529, 751-755`), matching `Exl3Worker::plan_for_extent` byte-for-byte.
pub fn spark_exl3_workspace_from_manifests(
    cfg: &NemoChonkConfig,
    manifests: &[serde_json::Value],
    spark_width: u32,
    world: usize,
    compact: bool,
    executions: &cuteafd_core::SparkExecutions,
    programs: impl Into<fitq_decode::RoutedPrograms>,
) -> Result<cuteafd_core::expert_geometry::SparkWorkspaceBytes> {
    let programs = programs.into();
    programs.check_spark_executions(executions)?;
    let geometry = crate::placement::families::nemochonk::geometry(cfg);
    let policy = cuteafd_core::Exl3RowPolicy::for_geometry(geometry);
    executions
        .workspace_bytes(|extent| {
            let capacities = programs.capacities(policy, extent.capacity as usize)?;
            let selected = capacities
                .iter()
                .map(|&cap| {
                    manifests
                        .iter()
                        .find(|m| m["capacity"].as_u64() == Some(u64::from(cap)))
                        .cloned()
                        .with_context(|| {
                            format!(
                                "NemoChonk SM121 EXL3 manifests lack retained capacity m{cap} for width{spark_width}"
                            )
                        })
                })
                .collect::<Result<Vec<_>>>()?;
            cuteafd_loader_plan::plan::layout::spark_slots::exl3_package_owner_bytes_from_manifests(
                &selected,
                geometry,
                spark_width,
                world,
                compact,
                extent,
            )
        })?
        .context("NemoChonk Spark EXL3 package workspace sum overflows")
}

/// Exact SM121 Spark EXL3/FITQ execution workspace for one rank derived directly from the
/// installed SM121 package (or sealed SM121 census) via `spark_slots::catalog_owner_bytes_with`.
/// Fails closed if the SM121 package/census is missing or malformed.
#[allow(clippy::too_many_arguments)]
pub fn spark_exl3_workspace_from_catalog(
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    cfg: &NemoChonkConfig,
    sparks: usize,
    rank: usize,
    executions: &cuteafd_core::SparkExecutions,
    requested: cuteafd_loader_placement::plan::fitq_prefill::Request,
    manifest: Option<&std::path::Path>,
) -> Result<(
    cuteafd_core::expert_geometry::SparkWorkspaceBytes,
    cuteafd_loader_placement::plan::fitq_prefill::Policy,
)> {
    let first_sublayer = cfg
        .moe_blocks()
        .first()
        .map(|&b| cfg.blocks[b].mixer_sublayer)
        .context("NemoChonk config has no routed MoE blocks")?;
    let working = cuteafd_loader_placement::placement::SparkWorkingSet {
        rtx_layers: Vec::new(),
        spark_layers: vec![first_sublayer],
        spark_ranks: sparks,
        prefill_lanes: 1,
    };
    let mut resolved_policy = None;
    let ws = executions
        .workspace_bytes(|extent| {
            let (bytes, policy) =
                cuteafd_loader_plan::plan::layout::spark_slots::catalog_owner_bytes_with(
                    catalog,
                    "nemochonk",
                    &working,
                    rank,
                    extent,
                    requested,
                    manifest,
                )?;
            ensure!(
                *resolved_policy.get_or_insert(policy) == policy,
                "NemoChonk Spark EXL3 rank {rank} owners resolve different routed prefills"
            );
            Ok(bytes)
        })?
        .context("NemoChonk Spark EXL3 workspace sum overflows")?;
    let policy = resolved_policy.context("NemoChonk Spark EXL3 rank has no execution owner")?;
    Ok((ws, policy))
}

/// Derive exact package-backed SM121 Spark EXL3 workspaces for all `sparks` ranks when an
/// installed SM121 EXL3 layout package (beside `manifest` or `/opt/cuteafd/share/PROGRAMS.json`)
/// or sealed SM121 census row is present; returns `Ok(None)` only for pre-export offline planning
/// where no SM121 package or census exists yet. Any partial install or malformed manifest fails closed.
pub fn spark_exl3_workspaces_from_catalog_if_installed(
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    cfg: &NemoChonkConfig,
    sparks: usize,
    executions: &cuteafd_core::SparkExecutions,
    requested: cuteafd_loader_placement::plan::fitq_prefill::Request,
    manifest: Option<&std::path::Path>,
) -> Result<Option<Vec<cuteafd_core::expert_geometry::SparkWorkspaceBytes>>> {
    let Some(exl3) = catalog.exl3() else {
        return Ok(None);
    };
    let Some(package_key) = crate::plan::families::nemochonk::spark_exl3_package_key(
        cfg,
        exl3.codebook(),
        exl3.decoder_tiers(),
    ) else {
        return Ok(None);
    };
    let recipe = cuteafd_loader_placement::plan::experts_core::spark_recipe(
        &package_key,
        cfg.moe.expert_hidden_dim,
        sparks,
    )
    .map_err(|err| anyhow::anyhow!("NemoChonk Spark EXL3 recipe: {err}"))?;
    let mut any_installed = false;
    for layout in &recipe.required_layouts {
        if cuteafd_loader_placement::placement::rtx_onboard::exl3_layout_package(
            catalog, manifest, layout,
        )?
        .is_some()
        {
            any_installed = true;
        }
    }
    let has_census = cuteafd_loader_plan::plan::layout::spark_slots::exl3_census()
        .iter()
        .any(|row| row["family"] == "nemochonk" && row["format"] == "exl3");
    if !any_installed && !has_census {
        return Ok(None);
    }
    let workspaces = (0..sparks)
        .map(|rank| {
            spark_exl3_workspace_from_catalog(
                catalog, cfg, sparks, rank, executions, requested, manifest,
            )
            .map(|(ws, _)| ws)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Some(workspaces))
}

/// Derive exact package-backed SM121 Spark FITQ 2.0 workspaces for all `sparks` ranks from
/// installed `exl3/exl3-nemochonk_{nano,flash}-k<tiers>-fitq/<layout>/m<cap>/v41_exl3.json`
/// manifests (without requiring a legacy `OfficialV41Catalog`). Enforces `#31367` + `a8_block`,
/// `Exl3Codebook::FitqF32.check_aot_manifest` (`fitq_abi == 1`), and even H128 Spark
/// worlds. Returns `Ok(None)` when no SM121 package directory is installed yet (pre-export
/// offline planning); fails closed on partial or malformed packages.
#[allow(clippy::too_many_arguments)]
pub fn spark_exl3_workspaces_from_fitq2_if_installed(
    cfg: &NemoChonkConfig,
    codebook: cuteafd_loader_io::Exl3Codebook,
    tiers: &[usize],
    sparks: usize,
    executions: &cuteafd_core::SparkExecutions,
    requested: cuteafd_loader_placement::plan::fitq_prefill::Request,
    decode: fitq_decode::Decode,
    a8_block: Option<cuteafd_loader_io::formats::fitq2::A8Block>,
    manifest: Option<&std::path::Path>,
) -> Result<Option<Vec<cuteafd_core::expert_geometry::SparkWorkspaceBytes>>> {
    let routed = super::weights::RoutedBackend::Exl3 {
        codebook,
        tiers: tiers.to_vec(),
    };
    let policy = crate::placement::families::nemochonk::check_fitq2_prefill(
        requested, &routed, a8_block,
    )?;
    let programs = fitq_decode::RoutedPrograms { prefill: policy, decode: decode.routed, c6_decode: false };
    programs.check_spark_executions(executions)?;
    if decode.routed == fitq_decode::Policy::Int8 {
        crate::placement::families::nemochonk::check_fitq2_decode(
            decode.into(), std::path::Path::new("nemochonk"), &routed,
            codebook == cuteafd_loader_io::Exl3Codebook::FitqF32,
            a8_block, executions.decode.iter().map(|lane| lane.capacity).max().unwrap_or(1) as usize,
            sparks,
        )?;
    }
    let Some(family) = crate::plan::families::nemochonk::exl3_package_family(cfg) else {
        return Ok(None);
    };
    let (required_layouts, stored_widths, compiled_experts): (Vec<String>, Vec<usize>, usize) =
        if codebook == cuteafd_loader_io::Exl3Codebook::FitqF32 {
            let split = cuteafd_core::tp_units::fitq_spark_split(sparks, cfg.moe.expert_hidden_dim)
                .map_err(|_| anyhow::anyhow!(
                    "NemoChonk Spark FITQ 2.0 supports 1..=8 Sparks (got {sparks})"
                ))?;
            let compiled = cuteafd_core::tp_units::fitq_ep_compiled_experts(cfg.moe.num_experts, split.ep)
                .map_err(|_| anyhow::anyhow!("invalid NemoChonk Spark FITQ 2.0 EP world {}", split.ep))?;
            (
                (0..sparks).map(|rank| format!("tp{sparks}-rank{rank}")).collect(),
                vec![split.width; sparks],
                compiled,
            )
        } else {
            let Some(package_key) =
                crate::plan::families::nemochonk::spark_exl3_package_key(cfg, codebook, tiers)
            else {
                return Ok(None);
            };
            let recipe = cuteafd_loader_placement::plan::experts_core::spark_recipe(
                &package_key,
                cfg.moe.expert_hidden_dim,
                sparks,
            )
            .map_err(|err| anyhow::anyhow!("NemoChonk Spark EXL3 recipe: {err}"))?;
            (recipe.required_layouts, recipe.stored_widths, cfg.moe.num_experts)
        };
    let pkg_name = codebook.package_name(family, tiers);
    let root = manifest
        .and_then(|p| p.parent())
        .unwrap_or_else(|| std::path::Path::new("/opt/cuteafd/share"));
    let pkg_dir = super::fitq2::resolve_exl3_package_dir(root, &pkg_name);
    let any_installed = required_layouts
        .iter()
        .any(|layout| pkg_dir.join(layout).is_dir());
    if !any_installed {
        return Ok(None);
    }
    let geom = crate::placement::families::nemochonk::geometry(cfg);
    let row_policy = cuteafd_core::Exl3RowPolicy::for_geometry(geom);
    let caps = programs.capacities(row_policy, executions.capacity() as usize)?;
    let mut workspaces = Vec::with_capacity(sparks);
    for rank in 0..sparks {
        let layout = required_layouts
            .get(rank)
            .with_context(|| format!("NemoChonk Spark FITQ 2.0 recipe lacks rank {rank}"))?;
        let layout_dir = pkg_dir.join(layout);
        ensure!(
            layout_dir.is_dir(),
            "NemoChonk partial SM121 FITQ 2.0 package: missing {}",
            layout_dir.display()
        );
        let width = u32::try_from(
            *stored_widths
                .get(rank)
                .with_context(|| format!("NemoChonk Spark FITQ 2.0 recipe lacks width for rank {rank}"))?,
        )
        .context("NemoChonk Spark FITQ 2.0 width overflows u32")?;
        let mut rank_tile_order = None;
        let mut manifests = Vec::with_capacity(caps.len());
        for &cap in &caps {
            let cap_dir = layout_dir.join(programs.export(cap));
            let path = cap_dir.join("v41_exl3.json");
            let doc: serde_json::Value = cuteafd_loader_io::read_json_file(&path)
                .with_context(|| format!("reading NemoChonk SM121 FITQ 2.0 manifest {}", path.display()))?;
            if codebook == cuteafd_loader_io::Exl3Codebook::FitqF32 {
                super::fitq2::verify_fitq2_routed_manifest_with_experts(
                    &doc,
                    cfg,
                    tiers,
                    Some(width as usize),
                    compiled_experts,
                    Some([12, 1]),
                    a8_block,
                    requested,
                    decode,
                    Some(cap),
                )
                .with_context(|| format!("verifying {}", path.display()))?;
                let order = super::fitq2::parse_fitq2_routed_layout(&doc)
                    .with_context(|| format!("verifying Option-C layout {}", path.display()))?;
                super::fitq2::merge_consistent_tile_order(
                    &mut rank_tile_order,
                    order,
                    &path,
                    "Spark",
                )?;
            } else {
                codebook.check_aot_manifest(&doc)?;
                cuteafd_loader_placement::plan::fitq_prefill::check_a8_form(&doc)?;
            }
            let is_a8 = cuteafd_loader_placement::plan::fitq_prefill::manifest_a8(&doc)?;
            ensure!(
                is_a8 == (programs.a8_decode(cap) || policy.routed_a8(cap)),
                "{}: manifest activations a8={is_a8} differs from resolved programs {programs:?} for m{cap}",
                path.display()
            );
            manifests.push(doc);
        }
        workspaces.push(spark_exl3_workspace_from_manifests(
            cfg,
            &manifests,
            width,
            sparks,
            false,
            executions,
            programs,
        )?);
    }
    Ok(Some(workspaces))
}

/// Exact offline/separated SM121 Spark EXL3/FITQ singleton workspace bound when no local
/// SM121 `tp<world>-rank*` package directory is installed beside `PROGRAMS.json` (`cuteafd plan`
/// offline sizing and separated SM120 coordinator -> remote SM121 Spark admission `#31631`).
///
/// Mirrors `b12x`'s `_make_mixed_trellis_buffers` + `Exl3WorkspaceLayout::from_manifests` +
/// `spark_slots::exl3_singleton_owner_bytes` byte-for-byte across all 9 SM121 capacities
/// (`m1..m4096`): per-buffer maximum across every retained capacity of an owner for all 11
/// shared direct buffers (`rotation_gate` [aliased by `rotation_up`/`fc2`], `fc1`, `activated`,
/// `output`, bucketed `packed_route_indices` & `block_expert_ids`, `packed_route_count` [16 B
/// floor], `expert_offsets`, `expert_counts`, FP32 `fc1_scratch` & `fc2_scratch`), plus
/// per-retained-capacity private zeroed `workspace` (`776 B`) and `trellis_lut` (`4096 B`),
/// plus one BF16 input plane and routes (`capacity * (hidden * 2 + topk * 8)`). A FITQ 2.0 slot
/// package (`backend`) adds its programs' 64 B absent-slot guards. Under routed INT8 prefill the capacities
/// above 128 rows are the package's `m<capacity>-a8` programs (BF16 sums finalized in the core, 8.4 MB of
/// zeroed `workspace` at 4096 rows of Flash).
pub fn spark_exl3_workspace(
    cfg: &NemoChonkConfig,
    spark_width: u32,
    executions: &cuteafd_core::SparkExecutions,
    backend: &super::weights::RoutedBackend,
    programs: fitq_decode::RoutedPrograms,
) -> Result<cuteafd_core::expert_geometry::SparkWorkspaceBytes> {
    spark_exl3_workspace_with_experts(
        cfg,
        spark_width,
        cfg.moe.num_experts,
        executions,
        backend,
        programs,
    )
}

/// Like [`spark_exl3_workspace`] for an EP-sharded FITQ 2.0 Spark rank whose compiled programs
/// hold `compiled_experts` experts (`ceil(num_experts / ep)`).
pub fn spark_exl3_workspace_with_experts(
    cfg: &NemoChonkConfig,
    spark_width: u32,
    compiled_experts: usize,
    executions: &cuteafd_core::SparkExecutions,
    backend: &super::weights::RoutedBackend,
    programs: fitq_decode::RoutedPrograms,
) -> Result<cuteafd_core::expert_geometry::SparkWorkspaceBytes> {
    spark_exl3_workspace_for_packages(
        cfg, spark_width, compiled_experts, executions, backend, programs, 1, None,
    )
}

/// Uniform and compact programs share direct buffers but keep separate private workspace and LUTs.
/// Installed exports supply exact shared scratch and I/O. Only the private
/// buffers of additional siblings are added to that already-priced first owner.
#[allow(clippy::too_many_arguments)]
pub fn spark_exl3_workspace_for_packages(
    cfg: &NemoChonkConfig,
    spark_width: u32,
    compiled_experts: usize,
    executions: &cuteafd_core::SparkExecutions,
    backend: &super::weights::RoutedBackend,
    programs: fitq_decode::RoutedPrograms,
    package_count: usize,
    installed: Option<cuteafd_core::expert_geometry::SparkWorkspaceBytes>,
) -> Result<cuteafd_core::expert_geometry::SparkWorkspaceBytes> {
    programs.check_spark_executions(executions)?;
    let recipe = Exl3Recipe::of(backend)?;
    let geometry = crate::placement::families::nemochonk::geometry(cfg);
    let policy = cuteafd_core::Exl3RowPolicy::for_geometry(geometry);
    let width = u64::from(spark_width);
    let experts = u64::try_from(compiled_experts).context("compiled_experts overflows u64")?;
    let priced = executions
        .workspace_bytes(|extent| {
            let capacities = programs.capacities(policy, extent.capacity as usize)?;
            let (scratch, private) = ungated_exl3_scratch_bytes(
                cfg,
                width,
                experts,
                &capacities,
                SM121_EXL3_AOT_MAX_SMS,
                2,
                recipe,
                programs.prefill,
                package_count,
                spark_exl3_route_block,
            )?;
            if installed.is_some() {
                return Ok(cuteafd_core::OwnerBytes {
                    scratch: private.checked_mul((package_count - 1) as u64)
                        .context("additional Spark FITQ private owner overflow")?,
                    io: 0,
                    pinned_staging: 0,
                });
            }
            cuteafd_loader_plan::plan::layout::spark_slots::exl3_singleton_owner_bytes(
                scratch, geometry, extent,
            )
        })?
        .context("NemoChonk Spark EXL3 workspace sum overflows")?;
    if let Some(mut first) = installed {
        first.device_bytes = first.device_bytes.checked_add(priced.device_bytes)
            .context("Spark FITQ installed workspace sum overflows")?;
        Ok(first)
    } else {
        Ok(priced)
    }
}

/// 256-byte-aligned per-slot byte stride for one prefill wave's Spark request plane
/// (`Fp8K32` for MXFP4 experts, `Bf16` for EXL3/FITQ experts).
pub fn spark_wire_request_slot_bytes_for(
    cfg: &NemoChonkConfig,
    unit_rows: u64,
    ingress: cuteafd_core::SparkIngress,
) -> Result<u64> {
    let latent = u64::try_from(cfg.moe.expert_latent_dim).context("expert_latent_dim overflows u64")?;
    ensure!(
        latent > 0 && latent % 32 == 0,
        "NemoChonk expert_latent_dim {latent} must be a positive multiple of 32"
    );
    let wire_row = match ingress {
        cuteafd_core::SparkIngress::Fp8K32 => latent + latent / 32,
        cuteafd_core::SparkIngress::Bf16 => latent * 2,
        other => anyhow::bail!("unsupported NemoChonk Spark ingress {other:?}"),
    };
    checked_align(product("Spark in-place wire request slot", &[unit_rows, wire_row])?)
}

/// 256-byte-aligned per-slot byte stride for one prefill wave's MXFP8 (`Fp8K32`) Spark request plane.
pub fn spark_wire_request_slot_bytes(cfg: &NemoChonkConfig, unit_rows: u64) -> Result<u64> {
    spark_wire_request_slot_bytes_for(cfg, unit_rows, cuteafd_core::SparkIngress::Fp8K32)
}

/// Logical 64 KiB-aligned device region shared by all prefill `RequestPlane` slots (one RDMA MR).
pub fn spark_wire_request_logical_bytes_for(
    cfg: &NemoChonkConfig,
    unit_rows: u64,
    waves: u64,
    ingress: cuteafd_core::SparkIngress,
) -> Result<u64> {
    if waves == 0 || unit_rows == 0 {
        return Ok(0);
    }
    let slot = spark_wire_request_slot_bytes_for(cfg, unit_rows, ingress)?;
    let raw = product("Spark in-place wire request region", &[slot, waves])?;
    raw.checked_next_multiple_of(cuteafd_core::aligned_device::DEVICE_ALIGN_64K_U64)
        .context("NemoChonk Spark in-place wire request logical extent overflows")
}

/// Logical 64 KiB-aligned device region shared by all prefill `RequestPlane` slots (one RDMA MR).
pub fn spark_wire_request_logical_bytes(
    cfg: &NemoChonkConfig,
    unit_rows: u64,
    waves: u64,
) -> Result<u64> {
    spark_wire_request_logical_bytes_for(cfg, unit_rows, waves, cuteafd_core::SparkIngress::Fp8K32)
}

/// Raw physical `cudaMalloc` bytes charged for `nemochonk.r0.spark.wire` via `Allocation::aligned_64k`.
pub fn spark_wire_request_bytes_for(
    cfg: &NemoChonkConfig,
    unit_rows: u64,
    waves: u64,
    ingress: cuteafd_core::SparkIngress,
) -> Result<u64> {
    let logical = spark_wire_request_logical_bytes_for(cfg, unit_rows, waves, ingress)?;
    if logical == 0 {
        return Ok(0);
    }
    cuteafd_core::aligned_device::aligned_64k_raw_bytes_u64(logical)
        .map_err(|e| anyhow::anyhow!("NemoChonk Spark in-place wire request raw backing: {e}"))
}

/// Raw physical `cudaMalloc` bytes charged for `nemochonk.r0.spark.wire` via `Allocation::aligned_64k`.
pub fn spark_wire_request_bytes(
    cfg: &NemoChonkConfig,
    unit_rows: u64,
    waves: u64,
) -> Result<u64> {
    spark_wire_request_bytes_for(cfg, unit_rows, waves, cuteafd_core::SparkIngress::Fp8K32)
}

/// Exact Pixtral 30L vision scratch bytes for `merged` tokens (`55 x 55 = 3025` max)
/// and LM hidden width `lm_dim` (3072 Nano / 5632 Flash), delegating to the shared
/// Layer-1 Pixtral contract (`vision_contracts::pixtral::scratch_bytes`).
pub fn pixtral_vision_scratch_bytes(merged: u64, lm_dim: usize) -> Result<u64> {
    cuteafd_loader_io::media::vision_contracts::pixtral::scratch_bytes(merged, lm_dim)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::families::nemochonk::tests::flash_params_json;

    /// The buffers of the slot INT8 decode programs (`m{1,16,64}-a8-decode`) of NemoChonk Flash, as SparkInfer
    /// compiled them: job #40556, SparkInfer snapshot 6d2932d4, whose kernels equal SparkInfer 28fb22bc. Each row is
    /// (SMs, rank width, capacity, bytes of rotation_gate, fc1, activated, output, packed_route_indices,
    /// block_expert_ids, packed_route_count, expert_offsets, expert_counts, fc1_scratch, fc2_scratch, workspace).
    /// Classes M and X compiled to the same sizes. 188 SMs are the cards' `rtx-tp1` and `rtx-tp2`, 48 SMs the Spark
    /// worlds 1, 2, 4, 7 and 8.
    const COMPILED_A8_DECODE: [(u64, u64, u32, [u64; 12]); 21] = [
        (188, 7168, 1, [30720, 143360, 143360, 6144, 320, 40, 4, 2052, 2048, 4587520, 983040, 3016]),
        (188, 7168, 16, [491520, 2293760, 2293760, 98304, 5120, 640, 4, 2052, 2048, 12320768, 12320768, 3016]),
        (188, 7168, 64, [1966080, 9175040, 9175040, 393216, 16896, 2112, 4, 2052, 2048, 12320768, 12320768, 3016]),
        (188, 3584, 1, [30720, 71680, 71680, 6144, 320, 40, 4, 2052, 2048, 2293760, 983040, 3016]),
        (188, 3584, 16, [491520, 1146880, 1146880, 98304, 5120, 640, 4, 2052, 2048, 12320768, 12320768, 3016]),
        (188, 3584, 64, [1966080, 4587520, 4587520, 393216, 16896, 2112, 4, 2052, 2048, 12320768, 12320768, 3016]),
        (48, 7168, 1, [30720, 143360, 143360, 3072, 320, 40, 4, 2052, 2048, 3145728, 983040, 776]),
        (48, 7168, 16, [491520, 2293760, 2293760, 49152, 5120, 640, 4, 2052, 2048, 3145728, 3145728, 776]),
        (48, 7168, 64, [1966080, 9175040, 9175040, 196608, 16896, 2112, 4, 2052, 2048, 3145728, 3145728, 776]),
        (48, 3584, 1, [30720, 71680, 71680, 3072, 320, 40, 4, 2052, 2048, 2293760, 983040, 776]),
        (48, 3584, 16, [491520, 1146880, 1146880, 49152, 5120, 640, 4, 2052, 2048, 3145728, 3145728, 776]),
        (48, 3584, 64, [1966080, 4587520, 4587520, 196608, 16896, 2112, 4, 2052, 2048, 3145728, 3145728, 776]),
        (48, 1792, 1, [30720, 35840, 35840, 3072, 320, 40, 4, 2052, 2048, 1146880, 983040, 776]),
        (48, 1792, 16, [491520, 573440, 573440, 49152, 5120, 640, 4, 2052, 2048, 3145728, 3145728, 776]),
        (48, 1792, 64, [1966080, 2293760, 2293760, 196608, 16896, 2112, 4, 2052, 2048, 3145728, 3145728, 776]),
        (48, 1024, 1, [30720, 20480, 20480, 3072, 320, 40, 4, 2052, 2048, 655360, 983040, 776]),
        (48, 1024, 16, [491520, 327680, 327680, 49152, 5120, 640, 4, 2052, 2048, 3145728, 3145728, 776]),
        (48, 1024, 64, [1966080, 1310720, 1310720, 196608, 16896, 2112, 4, 2052, 2048, 3145728, 3145728, 776]),
        (48, 896, 1, [30720, 17920, 17920, 3072, 320, 40, 4, 2052, 2048, 573440, 983040, 776]),
        (48, 896, 16, [491520, 286720, 286720, 49152, 5120, 640, 4, 2052, 2048, 3145728, 3145728, 776]),
        (48, 896, 64, [1966080, 1146880, 1146880, 196608, 16896, 2112, 4, 2052, 2048, 3145728, 3145728, 776]),
    ];

    /// Routed INT8 decode over a 16-bit prefill.
    const INT8_DECODE: fitq_decode::RoutedPrograms = fitq_decode::RoutedPrograms {
        prefill: fitq_decode::Policy::Exact,
        decode: fitq_decode::Policy::Int8,
        c6_decode: false,
    };

    fn compiled(sms: u64, width: u64, capacity: u32) -> [u64; 12] {
        COMPILED_A8_DECODE.iter().find(|row| (row.0, row.1, row.2) == (sms, width, capacity)).expect("a compiled row").3
    }

    #[test]
    fn offline_formula_equals_the_compiled_slot_int8_decode_buffers_of_flash() {
        let cfg = NemoChonkConfig::from_params(&flash_params_json()).unwrap();
        let geometry = crate::placement::families::nemochonk::geometry(&cfg);
        for (sms, width, capacity, bytes) in COMPILED_A8_DECODE {
            let rtx = sms == SM120_EXL3_AOT_MAX_SMS;
            let block = if rtx { rtx_exl3_route_block(capacity, Exl3Recipe::Slots) } else { spark_exl3_route_block(capacity) };
            let b = UngatedExl3CapacityBuffers::compute(u64::from(geometry.hidden), width, u64::from(geometry.experts),
                u64::from(geometry.topk), u64::from(capacity), block, sms, if rtx { 4 } else { 2 }).unwrap();
            assert_eq!(
                [b.rotation_gate, b.fc1, b.activated, b.output, b.packed_route_indices, b.block_expert_ids,
                    b.packed_route_count, b.expert_offsets, b.expert_counts, b.fc1_scratch, b.fc2_scratch, b.workspace],
                bytes, "{sms} SMs, width {width}, m{capacity}-a8-decode");
        }
    }

    /// A decode lane of the cards binds `m1-a8-decode` alone at one row and all three programs up to 64 rows. Its
    /// workspace is derived here from the compiled buffers by the rule of `Exl3WorkspaceLayout`: the 11 shared
    /// buffers at their largest (16 B at least), and each program's own `workspace`, 4096 B decode table and 64 B
    /// absent-slot guard. The trunk on 1 and 2 cards and the drafter (whole width, on the head card) agree with it.
    #[test]
    fn rtx_int8_decode_workspace_is_the_layout_of_the_compiled_programs() {
        let cfg = NemoChonkConfig::from_params(&flash_params_json()).unwrap();
        let class_x = cuteafd_loader_io::formats::fitq2::slots::SlotClass::X.menu();
        let backend = super::super::weights::RoutedBackend::Exl3 {
            codebook: cuteafd_loader_io::Exl3Codebook::FitqF32,
            tiers: class_x.to_vec(),
        };
        let whole = cfg.moe.expert_hidden_dim as u64;
        for (width, rows, capacities) in [(whole, 1u64, &[1u32][..]), (whole, 16, &[1, 16]), (whole, 64, &[1, 16, 64]),
            (whole / 2, 1, &[1]), (whole / 2, 64, &[1, 16, 64])] {
            let programs: Vec<[u64; 12]> =
                capacities.iter().map(|&capacity| compiled(SM120_EXL3_AOT_MAX_SMS, width, capacity)).collect();
            let shared: u64 = (0..11).map(|buffer| programs.iter().map(|p| p[buffer].max(16)).max().unwrap()).sum();
            let private: u64 = programs.iter().map(|p| p[11] + 4096 + 64).sum();
            let int8 = rtx_exl3_workspace_parts_for_backend(&cfg, width, rows, &backend, INT8_DECODE).unwrap();
            assert_eq!((int8.scratch, int8.output), (shared + private, rows * 1536 * 4), "width {width}, {rows} rows");
            if width == whole {
                assert_eq!(mtp_exl3_workspace_parts(&cfg, class_x, rows, fitq_decode::Policy::Int8).unwrap(), int8);
            }
        }
        // A two-tier package has no INT8 decode program.
        let mul1 = super::super::weights::RoutedBackend::Exl3 { codebook: cuteafd_loader_io::Exl3Codebook::Mul1, tiers: vec![4, 5] };
        assert!(rtx_exl3_workspace_parts_for_backend(&cfg, whole, 64, &mul1, INT8_DECODE).is_err());
        // Nor an INT8 prefill program.
        let int8_prefill = fitq_decode::RoutedPrograms::from(fitq_decode::Policy::Int8);
        assert!(rtx_exl3_workspace_parts_for_backend(&cfg, whole, 4096, &mul1, int8_prefill).is_err());
    }

    /// The buffers of the slot INT8 prefill programs (`m<capacity>-a8`) of NemoChonk Flash and Nano, as SparkInfer
    /// compiled them off the card: `nemo-a8p-compile/result.json` of #1477, SparkInfer snapshot 6d2932d4, whose
    /// kernels equal SparkInfer 28fb22bc. 130 programs compiled; classes M and X have the same buffers, which leaves
    /// these 65 rows. Each is (SMs, hidden, rank width, capacity, bytes of rotation_gate, fc1, activated, fc2, output,
    /// packed_route_indices, block_expert_ids, packed_route_count, expert_offsets, expert_counts, fc1_scratch,
    /// fc2_scratch, workspace). Every buffer is its own allocation except `rotation_up`, which lies in
    /// `rotation_gate`; only `workspace` is zeroed. 188 SMs are the cards' `rtx-tp1` and `rtx-tp2` (separate sum, FP32),
    /// 48 SMs the Spark worlds 1, 2, 4, 7 and 8 of Flash and 1, 2, 4 and 8 of Nano (sum finalized in the core, BF16,
    /// no shared FC1 row).
    const COMPILED_A8_PREFILL: [(u64, u64, u64, u32, [u64; 13]); 65] = [
        (188, 1536, 7168, 256, [393216, 24576, 19496960, 16, 1572864, 139264, 2176, 4, 2052, 2048, 16, 16, 1575424]),
        (188, 1536, 7168, 1024, [1572864, 98304, 77987840, 16, 6291456, 169984, 2656, 4, 2052, 2048, 16, 16, 6297088]),
        (188, 1536, 7168, 2048, [3145728, 196608, 155975680, 16, 12582912, 210944, 3296, 4, 2052, 2048, 16, 16, 12592640]),
        (188, 1536, 7168, 2752, [4227072, 264192, 209592320, 16, 16908288, 292864, 4576, 4, 2052, 2048, 16, 16, 16920832]),
        (188, 1536, 7168, 4096, [6291456, 393216, 311951360, 16, 25165824, 292864, 4576, 4, 2052, 2048, 16, 16, 25183744]),
        (188, 1536, 3584, 256, [393216, 24576, 9748480, 16, 1572864, 139264, 2176, 4, 2052, 2048, 16, 16, 1575424]),
        (188, 1536, 3584, 1024, [1572864, 98304, 38993920, 16, 6291456, 169984, 2656, 4, 2052, 2048, 16, 16, 6297088]),
        (188, 1536, 3584, 2048, [3145728, 196608, 77987840, 16, 12582912, 210944, 3296, 4, 2052, 2048, 16, 16, 12592640]),
        (188, 1536, 3584, 2752, [4227072, 264192, 104796160, 16, 16908288, 292864, 4576, 4, 2052, 2048, 16, 16, 16920832]),
        (188, 1536, 3584, 4096, [6291456, 393216, 155975680, 16, 25165824, 292864, 4576, 4, 2052, 2048, 16, 16, 25183744]),
        (48, 1536, 7168, 256, [393216, 24576, 19496960, 16, 786432, 139264, 2176, 4, 2052, 2048, 16, 16, 526848]),
        (48, 1536, 7168, 1024, [1572864, 98304, 77987840, 16, 3145728, 169984, 2656, 4, 2052, 2048, 16, 16, 2102784]),
        (48, 1536, 7168, 2048, [3145728, 196608, 155975680, 16, 6291456, 210944, 3296, 4, 2052, 2048, 16, 16, 4204032]),
        (48, 1536, 7168, 2752, [4227072, 264192, 209592320, 16, 8454144, 292864, 4576, 4, 2052, 2048, 16, 16, 5648640]),
        (48, 1536, 7168, 4096, [6291456, 393216, 311951360, 16, 12582912, 292864, 4576, 4, 2052, 2048, 16, 16, 8406528]),
        (48, 1536, 3584, 256, [393216, 24576, 9748480, 16, 786432, 139264, 2176, 4, 2052, 2048, 16, 16, 526848]),
        (48, 1536, 3584, 1024, [1572864, 98304, 38993920, 16, 3145728, 169984, 2656, 4, 2052, 2048, 16, 16, 2102784]),
        (48, 1536, 3584, 2048, [3145728, 196608, 77987840, 16, 6291456, 210944, 3296, 4, 2052, 2048, 16, 16, 4204032]),
        (48, 1536, 3584, 2752, [4227072, 264192, 104796160, 16, 8454144, 292864, 4576, 4, 2052, 2048, 16, 16, 5648640]),
        (48, 1536, 3584, 4096, [6291456, 393216, 155975680, 16, 12582912, 292864, 4576, 4, 2052, 2048, 16, 16, 8406528]),
        (48, 1536, 1792, 256, [393216, 24576, 4874240, 16, 786432, 139264, 2176, 4, 2052, 2048, 16, 16, 526848]),
        (48, 1536, 1792, 1024, [1572864, 98304, 19496960, 16, 3145728, 169984, 2656, 4, 2052, 2048, 16, 16, 2102784]),
        (48, 1536, 1792, 2048, [3145728, 196608, 38993920, 16, 6291456, 210944, 3296, 4, 2052, 2048, 16, 16, 4204032]),
        (48, 1536, 1792, 2752, [4227072, 264192, 52398080, 16, 8454144, 292864, 4576, 4, 2052, 2048, 16, 16, 5648640]),
        (48, 1536, 1792, 4096, [6291456, 393216, 77987840, 16, 12582912, 292864, 4576, 4, 2052, 2048, 16, 16, 8406528]),
        (48, 1536, 1024, 256, [393216, 24576, 2785280, 16, 786432, 139264, 2176, 4, 2052, 2048, 16, 16, 526848]),
        (48, 1536, 1024, 1024, [1572864, 98304, 11141120, 16, 3145728, 169984, 2656, 4, 2052, 2048, 16, 16, 2102784]),
        (48, 1536, 1024, 2048, [3145728, 196608, 22282240, 16, 6291456, 210944, 3296, 4, 2052, 2048, 16, 16, 4204032]),
        (48, 1536, 1024, 2752, [4227072, 264192, 29941760, 16, 8454144, 292864, 4576, 4, 2052, 2048, 16, 16, 5648640]),
        (48, 1536, 1024, 4096, [6291456, 393216, 44564480, 16, 12582912, 292864, 4576, 4, 2052, 2048, 16, 16, 8406528]),
        (48, 1536, 896, 256, [393216, 24576, 2457600, 16, 786432, 139264, 2176, 4, 2052, 2048, 16, 16, 526848]),
        (48, 1536, 896, 1024, [1572864, 98304, 9830400, 16, 3145728, 169984, 2656, 4, 2052, 2048, 16, 16, 2102784]),
        (48, 1536, 896, 2048, [3145728, 196608, 19660800, 16, 6291456, 210944, 3296, 4, 2052, 2048, 16, 16, 4204032]),
        (48, 1536, 896, 2752, [4227072, 264192, 26419200, 16, 8454144, 292864, 4576, 4, 2052, 2048, 16, 16, 5648640]),
        (48, 1536, 896, 4096, [6291456, 393216, 39321600, 16, 12582912, 292864, 4576, 4, 2052, 2048, 16, 16, 8406528]),
        (188, 768, 4096, 256, [196608, 12288, 11141120, 16, 786432, 139264, 2176, 4, 2052, 2048, 16, 16, 788992]),
        (188, 768, 4096, 1024, [786432, 49152, 44564480, 16, 3145728, 169984, 2656, 4, 2052, 2048, 16, 16, 3151360]),
        (188, 768, 4096, 2048, [1572864, 98304, 89128960, 16, 6291456, 210944, 3296, 4, 2052, 2048, 16, 16, 6301184]),
        (188, 768, 4096, 2752, [2113536, 132096, 119767040, 16, 8454144, 292864, 4576, 4, 2052, 2048, 16, 16, 8466688]),
        (188, 768, 4096, 4096, [3145728, 196608, 178257920, 16, 12582912, 292864, 4576, 4, 2052, 2048, 16, 16, 12600832]),
        (188, 768, 2048, 256, [196608, 12288, 5570560, 16, 786432, 139264, 2176, 4, 2052, 2048, 16, 16, 788992]),
        (188, 768, 2048, 1024, [786432, 49152, 22282240, 16, 3145728, 169984, 2656, 4, 2052, 2048, 16, 16, 3151360]),
        (188, 768, 2048, 2048, [1572864, 98304, 44564480, 16, 6291456, 210944, 3296, 4, 2052, 2048, 16, 16, 6301184]),
        (188, 768, 2048, 2752, [2113536, 132096, 59883520, 16, 8454144, 292864, 4576, 4, 2052, 2048, 16, 16, 8466688]),
        (188, 768, 2048, 4096, [3145728, 196608, 89128960, 16, 12582912, 292864, 4576, 4, 2052, 2048, 16, 16, 12600832]),
        (48, 768, 4096, 256, [196608, 12288, 11141120, 16, 393216, 139264, 2176, 4, 2052, 2048, 16, 16, 526848]),
        (48, 768, 4096, 1024, [786432, 49152, 44564480, 16, 1572864, 169984, 2656, 4, 2052, 2048, 16, 16, 2102784]),
        (48, 768, 4096, 2048, [1572864, 98304, 89128960, 16, 3145728, 210944, 3296, 4, 2052, 2048, 16, 16, 4204032]),
        (48, 768, 4096, 2752, [2113536, 132096, 119767040, 16, 4227072, 292864, 4576, 4, 2052, 2048, 16, 16, 5648640]),
        (48, 768, 4096, 4096, [3145728, 196608, 178257920, 16, 6291456, 292864, 4576, 4, 2052, 2048, 16, 16, 8406528]),
        (48, 768, 2048, 256, [196608, 12288, 5570560, 16, 393216, 139264, 2176, 4, 2052, 2048, 16, 16, 526848]),
        (48, 768, 2048, 1024, [786432, 49152, 22282240, 16, 1572864, 169984, 2656, 4, 2052, 2048, 16, 16, 2102784]),
        (48, 768, 2048, 2048, [1572864, 98304, 44564480, 16, 3145728, 210944, 3296, 4, 2052, 2048, 16, 16, 4204032]),
        (48, 768, 2048, 2752, [2113536, 132096, 59883520, 16, 4227072, 292864, 4576, 4, 2052, 2048, 16, 16, 5648640]),
        (48, 768, 2048, 4096, [3145728, 196608, 89128960, 16, 6291456, 292864, 4576, 4, 2052, 2048, 16, 16, 8406528]),
        (48, 768, 1024, 256, [196608, 12288, 2785280, 16, 393216, 139264, 2176, 4, 2052, 2048, 16, 16, 526848]),
        (48, 768, 1024, 1024, [786432, 49152, 11141120, 16, 1572864, 169984, 2656, 4, 2052, 2048, 16, 16, 2102784]),
        (48, 768, 1024, 2048, [1572864, 98304, 22282240, 16, 3145728, 210944, 3296, 4, 2052, 2048, 16, 16, 4204032]),
        (48, 768, 1024, 2752, [2113536, 132096, 29941760, 16, 4227072, 292864, 4576, 4, 2052, 2048, 16, 16, 5648640]),
        (48, 768, 1024, 4096, [3145728, 196608, 44564480, 16, 6291456, 292864, 4576, 4, 2052, 2048, 16, 16, 8406528]),
        (48, 768, 512, 256, [196608, 12288, 1392640, 16, 393216, 139264, 2176, 4, 2052, 2048, 16, 16, 526848]),
        (48, 768, 512, 1024, [786432, 49152, 5570560, 16, 1572864, 169984, 2656, 4, 2052, 2048, 16, 16, 2102784]),
        (48, 768, 512, 2048, [1572864, 98304, 11141120, 16, 3145728, 210944, 3296, 4, 2052, 2048, 16, 16, 4204032]),
        (48, 768, 512, 2752, [2113536, 132096, 14970880, 16, 4227072, 292864, 4576, 4, 2052, 2048, 16, 16, 5648640]),
        (48, 768, 512, 4096, [3145728, 196608, 22282240, 16, 6291456, 292864, 4576, 4, 2052, 2048, 16, 16, 8406528]),
    ];

    const A8_PREFILL_BUFFERS: [(&str, &str); 13] = [
        ("rotation_gate", "torch.float16"), ("fc1", "torch.float16"), ("activated", "torch.float16"),
        ("fc2", "torch.float16"), ("output", ""), ("packed_route_indices", "torch.int32"),
        ("block_expert_ids", "torch.int32"), ("packed_route_count", "torch.int32"), ("expert_offsets", "torch.int32"),
        ("expert_counts", "torch.int32"), ("fc1_scratch", "torch.float32"), ("fc2_scratch", "torch.float32"),
        ("workspace", "torch.int32"),
    ];

    #[test]
    fn offline_formula_equals_the_compiled_slot_int8_prefill_buffers() {
        for (sms, hidden, width, capacity, bytes) in COMPILED_A8_PREFILL {
            let b = UngatedExl3CapacityBuffers::compute_a8_prefill(hidden, width, 512, 10, u64::from(capacity),
                sms == SM121_EXL3_AOT_MAX_SMS).unwrap();
            assert_eq!(
                [b.rotation_gate, b.fc1, b.activated, b.fc2, b.output, b.packed_route_indices, b.block_expert_ids,
                    b.packed_route_count, b.expert_offsets, b.expert_counts, b.fc1_scratch, b.fc2_scratch, b.workspace],
                bytes, "{sms} SMs, hidden {hidden}, width {width}, m{capacity}-a8");
        }
        // The private workspace of the widest program: 25 MB on a card, 8.4 MB on a Spark (Flash, 4096 rows).
        let workspace = |sms, width| COMPILED_A8_PREFILL.iter()
            .find(|row| (row.0, row.1, row.2, row.3) == (sms, 1536, width, 4096)).expect("a compiled row").4[12];
        assert_eq!((workspace(188, 7168), workspace(188, 3584), workspace(48, 3584)), (25_183_744, 25_183_744, 8_406_528));
    }

    /// What `Exl3WorkspaceLayout` allocates for the programs a prefill lane binds under INT8 prefill: the 16-bit (or
    /// INT8) decode programs up to 128 rows, with the buffers of the offline 16-bit formula, and the compiled INT8
    /// prefill programs above. The offline workspace of the cards and of a Spark's owner equals it, for Flash and
    /// Nano, and is smaller than the 16-bit one.
    #[test]
    fn int8_prefill_workspace_is_the_layout_of_the_compiled_programs() {
        use cuteafd_loader_placement::serving_capacity::{Exl3Epilogue, Exl3WorkspaceLayout};
        let class_x = cuteafd_loader_io::formats::fitq2::slots::SlotClass::X.menu();
        let backend = super::super::weights::RoutedBackend::Exl3 {
            codebook: cuteafd_loader_io::Exl3Codebook::FitqF32,
            tiers: class_x.to_vec(),
        };
        let manifest = |capacity: u32, buffers: Vec<(&str, &str, &str, u64)>| {
            let buffers: serde_json::Map<String, serde_json::Value> = buffers.into_iter().map(|(name, dtype, owner, bytes)| {
                (name.to_owned(), serde_json::json!({"bytes": bytes, "dtype": dtype, "allocation": owner,
                    "zero_on_create": name == "workspace"}))
            }).collect();
            serde_json::json!({"capacity": capacity, "buffers": buffers, "trellis_lut": {"bytes": 4096}, "fitq2_slots": true})
        };
        for (params, hidden) in [(flash_params_json(), 1536u64), (crate::plan::families::nemochonk::tests::nano_params_json(), 768)] {
            let cfg = NemoChonkConfig::from_params(&params).unwrap();
            let geometry = crate::placement::families::nemochonk::geometry(&cfg);
            let ladder = cuteafd_core::Exl3RowPolicy::for_geometry(geometry);
            let whole = cfg.moe.expert_hidden_dim as u64;
            for (sms, width) in [(188u64, whole), (188, whole / 2), (48, whole), (48, whole / 2), (48, whole / 4), (48, whole / 8)] {
                let spark = sms == SM121_EXL3_AOT_MAX_SMS;
                let (output, element) = if spark { ("torch.bfloat16", 2) } else { ("torch.float32", 4) };
                for decode in [fitq_decode::Policy::Exact, fitq_decode::Policy::Int8] {
                    for rows in [256usize, 2752, 4096] {
                        let label = format!("hidden {hidden}, {sms} SMs, width {width}, {rows} rows, {decode:?} decode");
                        let programs = fitq_decode::RoutedPrograms { prefill: fitq_decode::Policy::Int8, decode, c6_decode: false };
                        let capacities = programs.capacities(ladder, rows).unwrap();
                        assert!(capacities.iter().any(|&capacity| capacity > 128), "{label}");
                        let manifests: Vec<_> = capacities.iter().map(|&capacity| {
                            if capacity > 128 {
                                let bytes = COMPILED_A8_PREFILL.iter()
                                    .find(|row| (row.0, row.1, row.2, row.3) == (sms, hidden, width, capacity))
                                    .unwrap_or_else(|| panic!("{label}: no compiled m{capacity}-a8")).4;
                                let mut buffers: Vec<_> = A8_PREFILL_BUFFERS.iter().zip(bytes)
                                    .map(|(&(name, dtype), bytes)| (name, if name == "output" { output } else { dtype }, name, bytes))
                                    .collect();
                                buffers.push(("rotation_up", "torch.float16", "rotation_gate", bytes[0]));
                                manifest(capacity, buffers)
                            } else {
                                let block = if spark { spark_exl3_route_block(capacity) } else { rtx_exl3_route_block(capacity, Exl3Recipe::Slots) };
                                let b = UngatedExl3CapacityBuffers::compute(hidden, width, 512, 10, u64::from(capacity), block, sms, element).unwrap();
                                manifest(capacity, vec![
                                    ("rotation_gate", "torch.float16", "rotation_gate", b.rotation_gate),
                                    ("rotation_up", "torch.float16", "rotation_gate", b.rotation_gate),
                                    ("fc2", "torch.float16", "rotation_gate", b.rotation_gate),
                                    ("fc1", "torch.float16", "fc1", b.fc1), ("activated", "torch.float16", "activated", b.activated),
                                    ("output", output, "output", b.output),
                                    ("packed_route_indices", "torch.int32", "packed_route_indices", b.packed_route_indices),
                                    ("block_expert_ids", "torch.int32", "block_expert_ids", b.block_expert_ids),
                                    ("packed_route_count", "torch.int32", "packed_route_count", b.packed_route_count),
                                    ("expert_offsets", "torch.int32", "expert_offsets", b.expert_offsets),
                                    ("expert_counts", "torch.int32", "expert_counts", b.expert_counts),
                                    ("fc1_scratch", "torch.float32", "fc1_scratch", b.fc1_scratch),
                                    ("fc2_scratch", "torch.float32", "fc2_scratch", b.fc2_scratch),
                                    ("workspace", "torch.int32", "workspace", b.workspace),
                                ])
                            }
                        }).collect();
                        let layout = Exl3WorkspaceLayout::from_manifests(&manifests, false, Exl3Epilogue::Sum).unwrap().bytes().unwrap();
                        let scratch = |programs: fitq_decode::RoutedPrograms| ungated_exl3_scratch_bytes(&cfg, width,
                            cfg.moe.num_experts as u64, &capacities,
                            sms, element, Exl3Recipe::Slots, programs.prefill, 1,
                            |capacity| if spark { spark_exl3_route_block(capacity) } else { rtx_exl3_route_block(capacity, Exl3Recipe::Slots) }).unwrap().0;
                        assert_eq!(scratch(programs), layout, "{label}");
                        let exact = scratch(fitq_decode::RoutedPrograms { prefill: fitq_decode::Policy::Exact, ..programs });
                        assert!(layout < exact, "{label}: {layout} >= {exact}");
                        if !spark {
                            let parts = rtx_exl3_workspace_parts_for_backend(&cfg, width, rows as u64, &backend, programs).unwrap();
                            assert_eq!((parts.scratch, parts.output), (layout, rows as u64 * hidden * 4), "{label}");
                        }
                    }
                }
            }
        }
    }

    /// EP-sharded Spark worlds (`compiled_experts = ceil(E / ep) < E`) price identically between
    /// the offline formula (`spark_exl3_workspace_with_experts`) and the manifest-derived path
    /// (`spark_exl3_workspace_from_manifests`), across Nano (3 and 6 Sparks) and Flash (5 and 6 Sparks)
    /// for both 16-bit and INT8 prefill/decode.
    #[test]
    fn spark_exl3_workspace_with_experts_matches_ep_manifests() {
        let class_x = cuteafd_loader_io::formats::fitq2::slots::SlotClass::X.menu();
        let backend = super::super::weights::RoutedBackend::Exl3 {
            codebook: cuteafd_loader_io::Exl3Codebook::FitqF32,
            tiers: class_x.to_vec(),
        };
        let manifest_for = |capacity: u32, buffers: Vec<(&str, &str, &str, u64)>| {
            let buffers: serde_json::Map<String, serde_json::Value> = buffers
                .into_iter()
                .map(|(name, dtype, owner, bytes)| {
                    (
                        name.to_owned(),
                        serde_json::json!({
                            "bytes": bytes,
                            "dtype": dtype,
                            "allocation": owner,
                            "zero_on_create": name == "workspace",
                        }),
                    )
                })
                .collect();
            serde_json::json!({
                "capacity": capacity,
                "buffers": buffers,
                "trellis_lut": {"bytes": 4096},
                "fitq2_slots": true,
            })
        };
        let cases = [
            ("Nano 3S EP3xTP1", crate::plan::families::nemochonk::tests::nano_params_json(), 3usize),
            ("Nano 6S EP3xTP2", crate::plan::families::nemochonk::tests::nano_params_json(), 6usize),
            ("Flash 5S EP5xTP1", flash_params_json(), 5usize),
            ("Flash 6S EP3xTP2", flash_params_json(), 6usize),
        ];
        for (name, params, sparks) in cases {
            let cfg = NemoChonkConfig::from_params(&params).unwrap();
            let geometry = crate::placement::families::nemochonk::geometry(&cfg);
            let split = cuteafd_core::tp_units::fitq_spark_split(sparks, cfg.moe.expert_hidden_dim).unwrap();
            assert!(split.ep > 1, "{name} must be EP > 1");
            let compiled_experts =
                cuteafd_core::tp_units::fitq_ep_compiled_experts(cfg.moe.num_experts, split.ep).unwrap();
            assert!(compiled_experts < cfg.moe.num_experts, "{name}");
            let ladder = cuteafd_core::Exl3RowPolicy::for_geometry(geometry);
            let hidden = u64::from(geometry.hidden);
            let width = split.width as u64;
            for prefill in [fitq_decode::Policy::Exact, fitq_decode::Policy::Int8] {
                for decode in [fitq_decode::Policy::Exact, fitq_decode::Policy::Int8] {
                    let programs = fitq_decode::RoutedPrograms { prefill, decode, c6_decode: false };
                    let executions = crate::placement::families::nemochonk::spark_executions_for(
                        &cfg, &backend, 64, 2752, 3, decode,
                    )
                    .unwrap();
                    let caps = programs.capacities(ladder, executions.capacity() as usize).unwrap();
                    let manifests: Vec<_> = caps
                        .iter()
                        .map(|&cap| {
                            let is_a8_prefill = prefill.routed_a8(cap);
                            if is_a8_prefill {
                                let b = UngatedExl3CapacityBuffers::compute_a8_prefill(
                                    hidden,
                                    width,
                                    compiled_experts as u64,
                                    u64::from(geometry.topk),
                                    u64::from(cap),
                                    true,
                                )
                                .unwrap();
                                let bytes = [
                                    b.rotation_gate, b.fc1, b.activated, b.fc2, b.output,
                                    b.packed_route_indices, b.block_expert_ids, b.packed_route_count,
                                    b.expert_offsets, b.expert_counts, b.fc1_scratch, b.fc2_scratch,
                                    b.workspace,
                                ];
                                let mut buffers: Vec<_> = A8_PREFILL_BUFFERS
                                    .iter()
                                    .zip(bytes)
                                    .map(|(&(buf, dtype), sz)| {
                                        (buf, if buf == "output" { "torch.bfloat16" } else { dtype }, buf, sz)
                                    })
                                    .collect();
                                buffers.push(("rotation_up", "torch.float16", "rotation_gate", b.rotation_gate));
                                manifest_for(cap, buffers)
                            } else {
                                let block = spark_exl3_route_block(cap);
                                let b = UngatedExl3CapacityBuffers::compute(
                                    hidden,
                                    width,
                                    compiled_experts as u64,
                                    u64::from(geometry.topk),
                                    u64::from(cap),
                                    block,
                                    SM121_EXL3_AOT_MAX_SMS,
                                    2,
                                )
                                .unwrap();
                                manifest_for(
                                    cap,
                                    vec![
                                        ("rotation_gate", "torch.float16", "rotation_gate", b.rotation_gate),
                                        ("rotation_up", "torch.float16", "rotation_gate", b.rotation_gate),
                                        ("fc2", "torch.float16", "rotation_gate", b.rotation_gate),
                                        ("fc1", "torch.float16", "fc1", b.fc1),
                                        ("activated", "torch.float16", "activated", b.activated),
                                        ("output", "torch.bfloat16", "output", b.output),
                                        ("packed_route_indices", "torch.int32", "packed_route_indices", b.packed_route_indices),
                                        ("block_expert_ids", "torch.int32", "block_expert_ids", b.block_expert_ids),
                                        ("packed_route_count", "torch.int32", "packed_route_count", b.packed_route_count),
                                        ("expert_offsets", "torch.int32", "expert_offsets", b.expert_offsets),
                                        ("expert_counts", "torch.int32", "expert_counts", b.expert_counts),
                                        ("fc1_scratch", "torch.float32", "fc1_scratch", b.fc1_scratch),
                                        ("fc2_scratch", "torch.float32", "fc2_scratch", b.fc2_scratch),
                                        ("workspace", "torch.int32", "workspace", b.workspace),
                                    ],
                                )
                            }
                        })
                        .collect();
                    let offline = spark_exl3_workspace_with_experts(
                        &cfg,
                        split.width as u32,
                        compiled_experts,
                        &executions,
                        &backend,
                        programs,
                    )
                    .unwrap();
                    let from_manifests = spark_exl3_workspace_from_manifests(
                        &cfg,
                        &manifests,
                        split.width as u32,
                        sparks,
                        false,
                        &executions,
                        programs,
                    )
                    .unwrap();
                    let label = format!("{name} prefill={prefill:?} decode={decode:?}");
                    assert_eq!(offline, from_manifests, "{label}");
                    let full_e = spark_exl3_workspace(
                        &cfg,
                        split.width as u32,
                        &executions,
                        &backend,
                        programs,
                    )
                    .unwrap();
                    assert!(
                        offline.device_bytes < full_e.device_bytes,
                        "{label}: EP compiled_experts={compiled_experts} should save expert table bytes vs full E={}",
                        cfg.moe.num_experts
                    );
                }
            }
        }
    }
}
