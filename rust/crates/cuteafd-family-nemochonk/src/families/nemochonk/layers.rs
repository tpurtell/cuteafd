//! NemoChonk per-block GPU execution (GDP, DSA Sparse MQA + FP8 Indexer,
//! Dense ClampedReLU2 FFN, Shortcut LatentMoE via `shared::latent_moe`,
//! 3-stream Wide Residual, readout, and FP32 LM head), plus shared DSA/MoE
//! primitives reused verbatim by `mtp.rs`.
use super::{
    experts::{RoutedExperts, SparkWave},
    programs::PhasePrograms,
    weights::{ClampedFfnWeights, DsaWeights, LinearWeight, MoeCoreWeights, RankWeights},
    workspace::Workspace,
};
use crate::shared::{
    latent_moe::{
        run_latent_moe_layer, LatentCoordinator, LatentExpertRoute, LatentNormMode,
    },
    prefix::view,
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_ffi::{
    nemochonk::{
        self, GdpCoreBatch, GdpCoreWeights, IndexTopKBatch, KvCacheWriteBatch,
        Mxfp8ProjectionBatch, NemoChonkClampedRelu2, NemoChonkIndexQQuant, NemoChonkKvCacheWrite,
        NemoChonkMqaMode, NemoChonkProjectionOutput, NemoChonkSparseMqa, SparseMqaBatch,
        WideResidualReadNormBatch, WideResidualSecondRead, WideResidualWriteBatch,
    },
    CuteafdDeviceBuffer as Buffer, NativeLibrary,
};
use cuteafd_loader_nemochonk::families::nemochonk::{
    cache::align,
    config::{BlockFfn, BlockMixer, NemoChonkConfig},
};
use cuteafd_transport::ExpertV2SourceKind;
use std::{cell::RefCell, ffi::c_void};

/// Fixed slots inside `ws.plane("rotated_inputs")` (256 B, 8-byte aligned) for Ask #301
/// `CORE_VIEW=fp8-compact` MXFP8 projections. Populated in ONE 40-byte upload per step.
pub const SLOT_X: usize = 0;
pub const SLOT_STAGE0: usize = 1;
pub const SLOT_DSA_O: usize = 2;
pub const SLOT_DSA_QN: usize = 3;
pub const SLOT_EH_IN: usize = 4;

/// Per-layer GDP state operands passed into `run_mixer`.
#[derive(Debug, Clone, Copy)]
pub struct GdpBatch {
    pub state: Buffer,
    pub conv_state: Buffer,
    pub replay: Option<Buffer>,
    pub scratch: Buffer,
    pub state_slots: usize,
    pub speculative: bool,
}

/// Per-layer DSA KV + FP8 indexer operands passed into `run_mixer` or MTP DSA.
#[derive(Debug, Clone, Copy)]
pub struct DsaBatch {
    pub kv_cache: Buffer,
    pub indexer_cache: Option<Buffer>,
    pub pool_pages: usize,
    /// `1` for single-sequence prefill unit, `rows` for per-row independent decode/verify/MTP.
    pub table_batch: usize,
    pub table_width: usize,
    /// `0` for 1D prefill page table, `table_width` for 2D decode/verify/MTP page table.
    pub table_stride: usize,
}

/// Immutable per-step execution context for one coordinator rank.
pub struct StepCtx<'r, 'a> {
    pub cfg: &'r NemoChonkConfig,
    pub phase: &'r PhasePrograms<'a>,
    pub weights: &'r RankWeights<'a>,
    pub ws: &'r Workspace<'a>,
    pub library: &'a NativeLibrary,
    pub stream: *mut c_void,
    pub rows: usize,
    pub sm_count: usize,
}

/// Carve the 10 disjoint DSA + indexer staging planes from `ws.plane("stage")`.
pub fn carve_dsa_stage(ws: &Workspace<'_>, cfg: &NemoChonkConfig, idx_heads: usize, rows: usize) -> Result<Vec<Buffer>> {
    let d = cfg.dim;
    let q_dim = cfg.n_heads * cfg.head_dim;
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    let idx_k = cfg.dsa.head_dim;
    let idx_q = idx_heads * idx_k;
    ws.stage(
        rows,
        &[
            q_dim * 2,      // 0: q
            kv_dim * 2,     // 1: k
            kv_dim * 2,     // 2: v
            q_dim * 2,      // 3: o
            d * 2,          // 4: q_normed
            idx_q * 2,      // 5: idx_q
            idx_q,          // 6: idx_q_fp8
            idx_k * 2,      // 7: idx_k
            idx_heads * 2,  // 8: idx_w_bf16
            idx_heads * 4,  // 9: idx_w_f32
        ],
    )
}

/// Carve the 8 disjoint FFN / LatentMoE staging planes from `ws.plane("stage")`.
pub fn carve_ffn_stage(ws: &Workspace<'_>, cfg: &NemoChonkConfig, act_width: usize, rows: usize) -> Result<Vec<Buffer>> {
    let d = cfg.dim;
    let latent = cfg.moe.expert_latent_dim;
    let experts = cfg.moe.num_experts;
    let topk = cfg.moe.num_experts_per_tok;
    ws.stage(
        rows,
        &[
            act_width * 2,         // 0: act (dense or shared_act; at stage offset 0 == SLOT_STAGE0)
            d * 2,                 // 1: shared_out
            latent * 2,            // 2: latent_down
            latent * 2,            // 3: latent_sum
            experts * 4,           // 4: router_logits (F32)
            topk * 4,              // 5: topk_ids (I32)
            topk * 4,              // 6: topk_weights (F32)
            latent + latent / 32,  // 7: wire_quant (Fp8E4m3Ue8m0K32 Spark ingress)
        ],
    )
}

/// Upload the 5-slot `rotated_inputs` device pointer table for Ask #301 `fp8-compact` once per step.
///
/// # Safety
/// `ws` and `stream` belong to the current device; readers of `rotated_inputs` are ordered on `stream`.
pub unsafe fn upload_rotated_inputs(
    library: &NativeLibrary,
    ws: &Workspace<'_>,
    cfg: &NemoChonkConfig,
    idx_heads: usize,
    rows: usize,
    stream: *mut c_void,
) -> Result<()> {
    let dsa = carve_dsa_stage(ws, cfg, idx_heads, rows)?;
    let eh_ptr = ws.plane("eh_in").map_or(0u64, |b| b.ptr as u64);
    let ptrs: [u64; 5] = [
        ws.plane("x")?.ptr as u64,
        ws.plane("stage")?.ptr as u64,
        dsa[3].ptr as u64,
        dsa[4].ptr as u64,
        eh_ptr,
    ];
    let mut bytes = [0u8; 40];
    for (i, ptr) in ptrs.iter().enumerate() {
        bytes[i * 8..(i + 1) * 8].copy_from_slice(&ptr.to_le_bytes());
    }
    // SAFETY: `rotated_inputs` (256 B >= 40 B, 8-byte aligned) was reserved on `stream`;
    // caller guarantees `ws` and `stream` belong to the current device and readers are stream-ordered.
    unsafe { ws.upload(library, "rotated_inputs", &bytes, stream) }
}

/// Project `input -> out` using either plain BF16 (`original` or unquantized linears)
/// or Ask #301 OCP MXFP8 W8A8 (`fp8-compact`: `mxfp8_quant` -> `mxfp8_proj` -> `f32_narrow_pack`).
///
/// When `reuse_quantized_records == true`, skips `mxfp8_quant` and reuses `scratch[0..rec_bytes]`
/// from the preceding sibling projection over the identical `input_slot` and `k`.
///
/// # Safety
/// All operand buffers are live on `stream`'s device and retained until stream drain.
#[allow(clippy::too_many_arguments)]
pub unsafe fn project_linear(
    phase: &PhasePrograms<'_>,
    ws: &Workspace<'_>,
    rows: usize,
    sm_count: usize,
    linear: LinearWeight,
    input: Buffer,
    input_slot: usize,
    out: Buffer,
    reuse_quantized_records: bool,
    stream: *mut c_void,
) -> Result<()> {
    match linear {
        LinearWeight::Bf16 { weight, k, n } => {
            let prog = phase.bf16(k, n, NemoChonkProjectionOutput::Bf16)?;
            // SAFETY: `prog` matches `(k, n)` BF16 geometry; caller guarantees `input`, `weight`,
            // and `out` are live, appropriately sized buffers on `stream`'s device retained through drain.
            unsafe { prog.launch(rows, input, weight, out, stream)? };
            Ok(())
        }
        LinearWeight::Mxfp8 { payload, scales, k, n } => {
            let mxfp8 = phase
                .mxfp8
                .as_ref()
                .context("MXFP8 linear weight mounted without bound MXFP8 programs")?;
            let cta_limit = i32::try_from(sm_count.saturating_mul(4).max(1))
                .context("MXFP8 cta_limit overflow")?;
            let rot_ptr = view(ws.plane("rotated_inputs")?, input_slot * 8, 8)?;
            let scratch = ws.plane("scratch")?;
            let rec_bytes = nemochonk::dense_mxfp8_record_bytes(rows, k)?;
            let records = view(scratch, 0, rec_bytes)?;
            let f32_off = usize::try_from(align(rec_bytes as u64))?;
            let f32_bytes = rows
                .checked_mul(n)
                .and_then(|v| v.checked_mul(4))
                .context("MXFP8 FP32 output overflow")?;
            let f32_out = view(scratch, f32_off, f32_bytes)?;
            if !reuse_quantized_records {
                let quant = mxfp8
                    .quant
                    .get(&k)
                    .with_context(|| format!("missing MXFP8 quantizer for K={k}"))?;
                // SAFETY: `rot_ptr` (8 B slot) and `records` (`rec_bytes` at scratch offset 0) are
                // bounds-checked views in `ws` on `stream`'s device; `upload_rotated_inputs` ran earlier on `stream`.
                unsafe { quant.launch(rows, cta_limit, rot_ptr, records, stream)? };
            }
            let proj = mxfp8
                .proj
                .get(&(k, n))
                .with_context(|| format!("missing MXFP8 projection for K={k}, N={n}"))?;
            // SAFETY: `records` and `f32_out` are disjoint aligned views of `ws.plane("scratch")`,
            // `payload`/`scales` are resident MXFP8 weight buffers on `stream`'s device, and `records`
            // holds valid quantized activations from this or the preceding sibling projection on `stream`.
            unsafe {
                proj.launch(
                    Mxfp8ProjectionBatch {
                        rows,
                        cta_limit,
                        rotated_inputs: rot_ptr,
                        payload,
                        scales,
                        records,
                        output: f32_out,
                    },
                    stream,
                )?;
            }
            let narrow = mxfp8
                .narrow
                .get(&n)
                .with_context(|| format!("missing f32_narrow_pack for N={n}"))?;
            // SAFETY: `f32_out` (`[rows, n]` F32 in `ws` scratch) was written by `proj.launch`
            // on `stream`, and `out` is a live `[rows, n]` BF16 buffer on `stream`'s device.
            unsafe { narrow.launch(rows, 0, f32_out, out, stream)? };
            Ok(())
        }
    }
}

/// Project `input -> out_f32` (`F32 [rows, n]`) for TP2 split-output projections
/// (`dense_ffn.w2`, `shared_experts.w2`) so rank partials reduce in FP32 with a single
/// final BF16 narrow under both `original` (BF16) and Ask #301 `fp8-compact` (MXFP8).
///
/// # Safety
/// All operand buffers are live on `stream`'s device and retained until stream drain.
#[allow(clippy::too_many_arguments)]
pub unsafe fn project_linear_f32(
    phase: &PhasePrograms<'_>,
    ws: &Workspace<'_>,
    rows: usize,
    sm_count: usize,
    linear: LinearWeight,
    input: Buffer,
    input_slot: usize,
    out_f32: Buffer,
    reuse_quantized_records: bool,
    stream: *mut c_void,
) -> Result<()> {
    match linear {
        LinearWeight::Bf16 { weight, k, n } => {
            let prog = phase.bf16(k, n, NemoChonkProjectionOutput::F32)?;
            // SAFETY: `prog` matches `(k, n)` BF16->F32 geometry; caller guarantees `input`, `weight`,
            // and `out_f32` are live, appropriately sized buffers on `stream`'s device retained through drain.
            unsafe { prog.launch(rows, input, weight, out_f32, stream)? };
            Ok(())
        }
        LinearWeight::Mxfp8 { payload, scales, k, n } => {
            let mxfp8 = phase
                .mxfp8
                .as_ref()
                .context("MXFP8 linear weight mounted without bound MXFP8 programs")?;
            let cta_limit = i32::try_from(sm_count.saturating_mul(4).max(1))
                .context("MXFP8 cta_limit overflow")?;
            let rot_ptr = view(ws.plane("rotated_inputs")?, input_slot * 8, 8)?;
            let scratch = ws.plane("scratch")?;
            let rec_bytes = nemochonk::dense_mxfp8_record_bytes(rows, k)?;
            let records = view(scratch, 0, rec_bytes)?;
            if !reuse_quantized_records {
                let quant = mxfp8
                    .quant
                    .get(&k)
                    .with_context(|| format!("missing MXFP8 quantizer for K={k}"))?;
                // SAFETY: `rot_ptr` and `records` are bounds-checked views of `ws` on `stream`'s device
                // and `upload_rotated_inputs` populated `rot_ptr` earlier on `stream`.
                unsafe { quant.launch(rows, cta_limit, rot_ptr, records, stream)? };
            }
            let proj = mxfp8
                .proj
                .get(&(k, n))
                .with_context(|| format!("missing MXFP8 projection for K={k}, N={n}"))?;
            // SAFETY: `records` (scratch offset 0) and resident `payload`/`scales` match `(k, n)` on
            // `stream`'s device, and caller guarantees `out_f32` holds `[rows, n]` F32 disjoint from scratch.
            unsafe {
                proj.launch(
                    Mxfp8ProjectionBatch {
                        rows,
                        cta_limit,
                        rotated_inputs: rot_ptr,
                        payload,
                        scales,
                        records,
                        output: out_f32,
                    },
                    stream,
                )?;
            }
            Ok(())
        }
    }
}

/// Deterministically sum rank-0 and rank-1 F32 partials (`rank0 + rank1`) into `ws.plane("sum")`
/// and narrow once to BF16 in `out_bf16`. Strictly elementwise (batch-row-count invariant).
///
/// # Safety
/// All operand buffers are live, disjoint where required, and ordered on `stream`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn reduce_f32_to_bf16(
    phase: &PhasePrograms<'_>,
    ws: &Workspace<'_>,
    rank: usize,
    local_f32: Buffer,
    peer_f32: Buffer,
    out_bf16: Buffer,
    count: usize,
    stream: *mut c_void,
) -> Result<()> {
    let (add, narrow) = phase
        .reduce
        .as_ref()
        .context("TP2 F32 partial reduction requires bound f32_add and f32_bf16_narrow")?;
    let f32_bytes = count.checked_mul(4).context("TP2 F32 partial extent overflow")?;
    let bf16_bytes = count.checked_mul(2).context("TP2 BF16 narrow extent overflow")?;
    ensure!(
        local_f32.bytes >= f32_bytes && peer_f32.bytes >= f32_bytes && out_bf16.bytes >= bf16_bytes,
        "TP2 F32 reduction buffer smaller than {count} elements"
    );
    let sum = view(ws.plane("sum")?, 0, f32_bytes)?;
    let (rank0, rank1) = if rank == 0 {
        (local_f32, peer_f32)
    } else {
        (peer_f32, local_f32)
    };
    // SAFETY: `local_f32`, `peer_f32`, `out_bf16`, and `sum` were bounds-checked above for `count`
    // elements, reside on `stream`'s device, and execute sequentially on `stream`.
    unsafe {
        add.launch(rank0, rank1, sum, count, stream)?;
        narrow.launch(sum.ptr, out_bf16.ptr, count, stream)?;
    }
    Ok(())
}

/// Broadcast `[rows, dim]` BF16 embeddings into `[rows, 3, dim]` `wide_residual` streams.
///
/// # Safety
/// `embed` and `wide_residual` are disjoint device buffers on `stream`'s device.
pub unsafe fn init_wide_residual(
    library: &NativeLibrary,
    cfg: &NemoChonkConfig,
    embed: Buffer,
    wide_residual: Buffer,
    rows: usize,
    stream: *mut c_void,
) -> Result<()> {
    let num_streams = cfg.wide_residual.num_residuals;
    let pitch = cfg.dim * 2;
    let dst_pitch = num_streams * pitch;
    let total = rows * dst_pitch;
    ensure!(
        embed.bytes >= rows * pitch && wide_residual.bytes >= total,
        "NemoChonk wide_residual init buffer extent mismatch"
    );
    for s in 0..num_streams {
        let offset = s * pitch;
        let dst = view(wide_residual, offset, total - offset)?;
        // SAFETY: `embed` and `wide_residual` extents were checked above, caller guarantees
        // disjointness on `stream`'s device, and each stream `s` writes disjoint strided columns.
        unsafe {
            library.copy_d2d_2d_async(dst, dst_pitch, embed, pitch, pitch, rows, stream)?;
        }
    }
    Ok(())
}

/// Shared DSA KV + FP8 Indexer K cache write only (used by MTP catch-up records).
/// Reads normed attention input from `ws.plane("x")` (`SLOT_X`).
///
/// # Safety
/// All operand buffers are live on `stream`'s device.
#[allow(clippy::too_many_arguments)]
pub unsafe fn run_dsa_records_only(
    cfg: &NemoChonkConfig,
    phase: &PhasePrograms<'_>,
    kv_write: &NemoChonkKvCacheWrite<'_>,
    ws: &Workspace<'_>,
    dsa_w: &DsaWeights,
    dsa_batch: DsaBatch,
    idx_heads: usize,
    index_norm_eps: f32,
    rows: usize,
    sm_count: usize,
    stream: *mut c_void,
) -> Result<()> {
    let d = cfg.dim;
    let x = ws.rows("x", 0, rows, d, 2)?;
    let st = carve_dsa_stage(ws, cfg, idx_heads, rows)?;
    let (k, v, idx_k) = (st[1], st[2], st[7]);
    let slots = ws.rows("dsa.slots", 0, rows, 1, 8)?;
    // SAFETY: `x`, `slots`, and carved stage slices (`k`, `v`, `idx_k`) are disjoint bounds-checked
    // views in `ws`; caller guarantees `dsa_w` weights and `dsa_batch` caches are live on `stream`'s device.
    unsafe {
        project_linear(phase, ws, rows, sm_count, dsa_w.wk, x, SLOT_X, k, false, stream)?;
        project_linear(phase, ws, rows, sm_count, dsa_w.wv, x, SLOT_X, v, true, stream)?;
        kv_write.launch(
            KvCacheWriteBatch {
                rows,
                pool_pages: dsa_batch.pool_pages,
                scale_floor: 0.0,
                key: k,
                value: v,
                kv_cache: dsa_batch.kv_cache,
                slot_mapping: slots,
            },
            stream,
        )?;
        if let Some(idx_w) = &dsa_w.indexer {
            let idx_cache = dsa_batch
                .indexer_cache
                .context("DSA block with indexer lacks indexer_cache")?;
            let wk_prog = phase.bf16(d, cfg.dsa.head_dim, NemoChonkProjectionOutput::Bf16)?;
            wk_prog.launch(rows, x, idx_w.wk, idx_k, stream)?;
            phase.index_k_write.launch(
                rows,
                dsa_batch.pool_pages,
                index_norm_eps,
                0.0,
                idx_k,
                idx_w.k_norm_w,
                idx_w.k_norm_b,
                idx_cache,
                slots,
                stream,
            )?;
        }
    }
    Ok(())
}

/// Enforce the shared DSA indexer `topk_indices` reuse contract fail-closed:
/// - Full DSA block (`has_indexer == true`): must own its own indexer (`indexer_source_block == block_idx`),
///   returning `Some(block_idx)` to record as the active `topk_indices` owner.
/// - Shared DSA block (`has_indexer == false`): workspace `topk_indices` MUST have been produced in
///   the current step by `indexer_source_block`, preventing stale or cross-owner index reuse.
pub fn check_dsa_indexer_reuse(
    last_indexer_block: Option<usize>,
    block_idx: usize,
    has_indexer: bool,
    indexer_source_block: usize,
) -> Result<Option<usize>> {
    if has_indexer {
        ensure!(
            indexer_source_block == block_idx,
            "NemoChonk DSA block {block_idx} declares has_indexer=true with mismatched indexer_source_block={indexer_source_block}"
        );
        Ok(Some(block_idx))
    } else {
        ensure!(
            last_indexer_block == Some(indexer_source_block),
            "NemoChonk shared DSA block {block_idx} requires topk_indices from indexer block {indexer_source_block}, \
             but workspace last_indexer_block is {last_indexer_block:?}"
        );
        Ok(last_indexer_block)
    }
}

/// Shared full DSA Sparse MQA + FP8 Indexer forward pass (used by BOTH trunk DSA blocks and MTP).
/// Reads normed attention input from `ws.plane("x")` (`SLOT_X`) and writes `out` (`BF16 [rows, D]`).
///
/// # Safety
/// All operand buffers are live on `stream`'s device.
#[allow(clippy::too_many_arguments)]
pub unsafe fn run_dsa_attention(
    cfg: &NemoChonkConfig,
    phase: &PhasePrograms<'_>,
    kv_write: &NemoChonkKvCacheWrite<'_>,
    sparse_mqa: &NemoChonkSparseMqa<'_>,
    ws: &Workspace<'_>,
    dsa_w: &DsaWeights,
    dsa_batch: DsaBatch,
    block_idx: usize,
    indexer_source_block: usize,
    idx_heads: usize,
    index_norm_eps: f32,
    topk: usize,
    rows: usize,
    sm_count: usize,
    out: Buffer,
    stream: *mut c_void,
) -> Result<()> {
    let d = cfg.dim;
    let x = ws.rows("x", 0, rows, d, 2)?;
    let st = carve_dsa_stage(ws, cfg, idx_heads, rows)?;
    let (q, k, v, o, q_normed, idx_q, idx_q_fp8, idx_k, idx_w_bf16, idx_w_f32) = (
        st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7], st[8], st[9],
    );
    let slots = ws.rows("dsa.slots", 0, rows, 1, 8)?;
    let page_table = view(
        ws.plane("page_table")?,
        0,
        dsa_batch.table_batch * dsa_batch.table_width * 4,
    )?;
    let request_ids = ws.rows("request_ids", 0, rows, 1, 4)?;
    let seqlens = ws.rows("seqlens", 0, rows, 1, 4)?;
    let topk_indices = ws.rows("topk_indices", 0, rows, topk, 4)?;
    let scratch = ws.plane("scratch")?;

    // SAFETY: all stage views (`q..idx_w_f32`), `x`, `slots`, `page_table`, `request_ids`, `seqlens`,
    // `topk_indices`, and `scratch` are bounds-checked views of `ws`; `check_dsa_indexer_reuse` gates
    // `topk_indices` provenance fail-closed; caller guarantees weights, caches, and `out` live on `stream`.
    unsafe {
        // Q, K, V share input `x` (`SLOT_X`); under `fp8-compact` only `wq` runs `mxfp8_quant`.
        project_linear(phase, ws, rows, sm_count, dsa_w.wq, x, SLOT_X, q, false, stream)?;
        project_linear(phase, ws, rows, sm_count, dsa_w.wk, x, SLOT_X, k, true, stream)?;
        project_linear(phase, ws, rows, sm_count, dsa_w.wv, x, SLOT_X, v, true, stream)?;
        kv_write.launch(
            KvCacheWriteBatch {
                rows,
                pool_pages: dsa_batch.pool_pages,
                scale_floor: 0.0,
                key: k,
                value: v,
                kv_cache: dsa_batch.kv_cache,
                slot_mapping: slots,
            },
            stream,
        )?;
        if let Some(idx_w) = &dsa_w.indexer {
            let next_owner =
                check_dsa_indexer_reuse(ws.last_indexer_block(), block_idx, true, indexer_source_block)?;
            let idx_cache = dsa_batch
                .indexer_cache
                .context("DSA block with indexer lacks indexer_cache")?;
            phase.layernorm.launch(
                rows,
                index_norm_eps,
                x,
                idx_w.q_input_norm_w,
                idx_w.q_input_norm_b,
                q_normed,
                stream,
            )?;
            project_linear(phase, ws, rows, sm_count, idx_w.wq_b, q_normed, SLOT_DSA_QN, idx_q, false, stream)?;
            phase
                .bf16(d, cfg.dsa.head_dim, NemoChonkProjectionOutput::Bf16)?
                .launch(rows, x, idx_w.wk, idx_k, stream)?;
            phase
                .bf16(d, idx_heads, NemoChonkProjectionOutput::Bf16)?
                .launch(rows, x, idx_w.weights_proj, idx_w_bf16, stream)?;
            phase.index_q_quant.launch(
                rows,
                NemoChonkIndexQQuant::default_weights_scale(idx_heads)?,
                0.0,
                idx_q,
                idx_w_bf16,
                idx_q_fp8,
                idx_w_f32,
                stream,
            )?;
            phase.index_k_write.launch(
                rows,
                dsa_batch.pool_pages,
                index_norm_eps,
                0.0,
                idx_k,
                idx_w.k_norm_w,
                idx_w.k_norm_b,
                idx_cache,
                slots,
                stream,
            )?;
            phase.index_topk.launch(
                IndexTopKBatch {
                    rows,
                    pool_pages: dsa_batch.pool_pages,
                    table_width: dsa_batch.table_width,
                    table_stride: dsa_batch.table_stride,
                    device_sm_count: Some(sm_count),
                    q_fp8: idx_q_fp8,
                    weights: idx_w_f32,
                    index_k_cache: idx_cache,
                    page_table,
                    cache_lengths: seqlens,
                    output_indices: topk_indices,
                    scratch,
                },
                stream,
            )?;
            if let Some(owner) = next_owner {
                ws.set_last_indexer_block(owner);
            }
        } else {
            check_dsa_indexer_reuse(ws.last_indexer_block(), block_idx, false, indexer_source_block)?;
        }
        sparse_mqa.launch(
            SparseMqaBatch {
                rows,
                num_cache_pages: dsa_batch.pool_pages,
                table_batch: dsa_batch.table_batch,
                table_width: dsa_batch.table_width,
                topk_width: topk,
                sm_scale: NemoChonkSparseMqa::default_sm_scale(),
                query: q,
                kv_cache: dsa_batch.kv_cache,
                block_table: page_table,
                request_ids,
                topk_indices: Some(topk_indices),
                cache_seqlens: seqlens,
                output: o,
                lse_out: None,
                scratch,
            },
            stream,
        )?;
        project_linear(phase, ws, rows, sm_count, dsa_w.wo, o, SLOT_DSA_O, out, false, stream)?;
    }
    Ok(())
}

/// Shared `LatentCoordinator` over `shared::latent_moe::run_latent_moe_layer`, parameterized
/// by an expert-run callback and combine callback so BOTH trunk blocks (3-stream wide residual
/// FP32 combine) and MTP layer 0 (single-residual `add_rmsnorm_extra`) share one coordinator path.
pub struct LocalLatentCoord<'r, 'a, FCombine> {
    pub cfg: &'r NemoChonkConfig,
    pub phase: &'r PhasePrograms<'a>,
    pub clamped_relu2_shared: &'r NemoChonkClampedRelu2<'a>,
    pub ws: &'r Workspace<'a>,
    pub moe: MoeCoreWeights,
    pub experts: &'r mut RoutedExperts<'a>,
    pub is_mtp: bool,
    pub kind: ExpertV2SourceKind,
    pub slot: Option<usize>,
    pub routed_in: Buffer,
    pub shared_in: Buffer,
    pub routed_out: Buffer,
    pub shared_out: Buffer,
    pub rows: usize,
    pub sm_count: usize,
    pub stream: *mut c_void,
    pub combine: FCombine,
    // Disjoint staging views carved once up front.
    act: Buffer,
    latent_down: Buffer,
    latent_sum: Buffer,
    router_logits: Buffer,
    topk_ids: Buffer,
    topk_weights: Buffer,
    wire_quant: Buffer,
}

impl<'r, 'a, FCombine> LocalLatentCoord<'r, 'a, FCombine>
where
    FCombine: FnMut(Buffer, Buffer) -> Result<()>,
{
    /// Execute one LatentMoE layer (route -> down_proj -> routed experts -> shared overlap ->
    /// latent norm -> up_proj -> `combine`) on `stream`.
    ///
    /// # Safety
    /// - **Liveness, device, and sizing**: `routed_in`, `shared_in`, `routed_out`, optional
    ///   `shared_out_override`, `ws`, `moe`, and `experts` must hold live, appropriately sized
    ///   device buffers on `stream`'s active CUDA device (`[rows, cfg.dim]` BF16 for the four
    ///   hidden-dim buffers; `ws` carrying `stage`, `scratch`, and `rotated_inputs` planes sized
    ///   for at least `rows`), and must outlive all work enqueued on `stream`. When
    ///   `moe.shared.w1` is `LinearWeight::Mxfp8`, `ws.plane("rotated_inputs")` must already be
    ///   populated on `stream` via [`upload_rotated_inputs`] with `SLOT_X` pointing at
    ///   `shared_in` (the `rows`-row prefix of `ws.plane("x")`).
    /// - **Permitted workspace views and read-only aliasing**: `routed_in`, `shared_in`,
    ///   `routed_out`, and `shared_out_override` may be non-overlapping views carved from named
    ///   planes of `ws` (outside `stage`, `scratch`, and `rotated_inputs`). `routed_in` and
    ///   `shared_in` are read-only for the duration of this call and **may alias each other**
    ///   (for example, both passing `ws.rows("x", ...)` when shortcut MoE is disabled).
    /// - **Required disjointness within `stream`**:
    ///   - Live read inputs (`routed_in`, `shared_in`, `ws.plane("rotated_inputs")`, `moe`, and
    ///     `experts`'s resident weights) must be disjoint from every written destination:
    ///     `routed_out`, `shared_out` (`shared_out_override` if `Some`, otherwise `st[1]` of
    ///     `ws.plane("stage")`), all 8 carved sub-planes of `ws.plane("stage")` (`act`/
    ///     `SLOT_STAGE0`, default `shared_out`, `latent_down`, `latent_sum`, `router_logits`,
    ///     `topk_ids`, `topk_weights`, `wire_quant`), `ws.plane("scratch")` (MXFP8 quant/FP32
    ///     scratch), and `experts`'s internal scratch/output/Spark request planes.
    ///   - `routed_out` and `shared_out` must be mutually disjoint, and any caller-supplied
    ///     `routed_out` or `shared_out_override` must be disjoint from `ws.plane("stage")`,
    ///     `ws.plane("scratch")`, `ws.plane("rotated_inputs")`, and `experts`'s internal buffers.
    ///   - `combine(routed_out, shared_out)` runs on `stream` strictly after `routed_in` and
    ///     `shared_in` are last read and after `routed_out` and `shared_out` are populated; it
    ///     may therefore write into a plane that previously backed `routed_in`/`shared_in` so
    ///     long as `combine`'s own outputs remain disjoint from its live reads (`routed_out`,
    ///     `shared_out`, and any other inputs except permitted in-place operands).
    /// - **Disjointness across concurrent streams / async transfers**: No other CUDA stream or
    ///   asynchronous host/RDMA transfer may concurrently write any live read input (`routed_in`,
    ///   `shared_in`, `ws.plane("rotated_inputs")`, `moe`, `experts` weights) or concurrently
    ///   read/write `routed_out`, `shared_out`, `ws.plane("stage")`, `ws.plane("scratch")`, or
    ///   `experts`'s scratch/output/in-flight Spark request-plane slot until all work enqueued on
    ///   `stream` (including `combine`) is ordered or drained.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run(
        cfg: &'r NemoChonkConfig,
        phase: &'r PhasePrograms<'a>,
        clamped_relu2_shared: &'r NemoChonkClampedRelu2<'a>,
        shared_w: usize,
        ws: &'r Workspace<'a>,
        moe: MoeCoreWeights,
        experts: &'r mut RoutedExperts<'a>,
        is_mtp: bool,
        kind: ExpertV2SourceKind,
        slot: Option<usize>,
        layer: usize,
        routed_in: Buffer,
        shared_in: Buffer,
        routed_out: Buffer,
        shared_out_override: Option<Buffer>,
        rows: usize,
        sm_count: usize,
        stream: *mut c_void,
        combine: FCombine,
    ) -> Result<()> {
        let st = carve_ffn_stage(ws, cfg, shared_w, rows)?;
        let shared_out = shared_out_override.unwrap_or(st[1]);
        let mut coord = Self {
            cfg,
            phase,
            clamped_relu2_shared,
            ws,
            moe,
            experts,
            is_mtp,
            kind,
            slot,
            routed_in,
            shared_in,
            routed_out,
            shared_out,
            rows,
            sm_count,
            stream,
            combine,
            act: st[0],
            latent_down: st[2],
            latent_sum: st[3],
            router_logits: st[4],
            topk_ids: st[5],
            topk_weights: st[6],
            wire_quant: st[7],
        };
        run_latent_moe_layer(&mut coord, layer, |_| Ok(()))
    }
}

impl<FCombine> LatentCoordinator for LocalLatentCoord<'_, '_, FCombine>
where
    FCombine: FnMut(Buffer, Buffer) -> Result<()>,
{
    type Routes = (Buffer, Buffer);
    type LatentInput = Buffer;
    type SparkTicket = RefCell<Option<SparkWave>>;

    fn norm_mode(&self) -> LatentNormMode {
        if self.cfg.moe.expert_latent_rms_norm {
            LatentNormMode::Separate
        } else {
            LatentNormMode::None
        }
    }

    fn expert_route(&self, layer: usize) -> Result<LatentExpertRoute> {
        if self.is_mtp {
            Ok(LatentExpertRoute::Onboarded)
        } else {
            self.experts.route_sublayer(layer)
        }
    }

    fn route(&mut self, _layer: usize, _route: LatentExpertRoute) -> Result<Self::Routes> {
        let gate = self
            .phase
            .bf16(self.cfg.dim, self.cfg.moe.num_experts, NemoChonkProjectionOutput::F32)?;
        // SAFETY: `self.router_logits`, `self.topk_ids`, and `self.topk_weights` are disjoint
        // bounds-checked views carved by `carve_ffn_stage`; `LocalLatentCoord::run` guarantees
        // `self.routed_in`, `self.moe`, and `self.stream` are valid on the active device.
        unsafe {
            gate.launch(self.rows, self.routed_in, self.moe.gate, self.router_logits, self.stream)?;
            self.phase.router.launch(
                self.rows,
                self.router_logits,
                self.moe.router_biases,
                self.topk_ids,
                self.topk_weights,
                self.stream,
            )?;
        }
        Ok((self.topk_ids, self.topk_weights))
    }

    fn latent_down(&mut self, _layer: usize, _route: LatentExpertRoute) -> Result<Self::LatentInput> {
        let down = self.phase.bf16(
            self.cfg.dim,
            self.cfg.moe.expert_latent_dim,
            NemoChonkProjectionOutput::Bf16,
        )?;
        // SAFETY: `self.latent_down` is a carved staging slice of `self.ws`; `LocalLatentCoord::run`
        // guarantees `self.routed_in`, `self.moe.down_proj`, and `self.stream` live on the active device.
        unsafe {
            down.launch(self.rows, self.routed_in, self.moe.down_proj, self.latent_down, self.stream)?;
        }
        Ok(self.latent_down)
    }

    fn dispatch_onboarded(
        &mut self,
        layer: usize,
        (ids, weights): Self::Routes,
        latent: Self::LatentInput,
    ) -> Result<()> {
        // SAFETY: `latent`, `ids`, `weights`, and `self.latent_sum` are disjoint views carved in
        // `LocalLatentCoord::run` populated earlier on `self.stream`; `self.experts` owns weights on this device.
        unsafe {
            if self.is_mtp {
                self.experts
                    .run_mtp(self.rows, latent, ids, weights, self.latent_sum, self.stream)
            } else {
                self.experts
                    .run_trunk(layer, self.rows, latent, ids, weights, self.latent_sum, self.stream)
            }
        }
    }

    fn dispatch_spark(
        &mut self,
        layer: usize,
        routes: Self::Routes,
        latent: Self::LatentInput,
    ) -> Result<Self::SparkTicket> {
        ensure!(!self.is_mtp, "NemoChonk MTP routed experts stay on the head RTX GPU");
        // SAFETY: `latent`, `routes`, `self.wire_quant`, and `self.latent_sum` are disjoint views
        // in `self.ws` on `self.stream`'s device; `LocalLatentCoord::run` retains `self.ws` through drain.
        let wave = unsafe {
            self.experts.dispatch_spark(
                &self.phase.expert_input_quant,
                self.sm_count,
                layer,
                self.rows,
                self.kind,
                self.slot,
                latent,
                routes,
                self.wire_quant,
                self.latent_sum,
                self.stream,
            )?
        };
        Ok(RefCell::new(Some(wave)))
    }

    fn prepare_shared(&mut self, _layer: usize, _has_routed: bool) -> Result<()> {
        // SAFETY: `self.act` (at `SLOT_STAGE0`) is a disjoint carved staging view of `self.ws`,
        // `self.shared_in` (`SLOT_X`) and `self.shared_out` are live on `self.stream`'s device per
        // `LocalLatentCoord::run`, and `self.moe.shared` weights live on the same device.
        unsafe {
            project_linear(
                self.phase,
                self.ws,
                self.rows,
                self.sm_count,
                self.moe.shared.w1,
                self.shared_in,
                SLOT_X,
                self.act,
                false,
                self.stream,
            )?;
            self.clamped_relu2_shared
                .launch(self.rows, self.act, self.act, self.stream)?;
            project_linear(
                self.phase,
                self.ws,
                self.rows,
                self.sm_count,
                self.moe.shared.w2,
                self.act,
                SLOT_STAGE0,
                self.shared_out,
                false,
                self.stream,
            )?;
        }
        Ok(())
    }

    fn land_spark(&mut self, layer: usize, ticket: &Self::SparkTicket) -> Result<()> {
        let wave = ticket
            .borrow_mut()
            .take()
            .with_context(|| format!("NemoChonk Spark wave for sublayer {layer} already consumed"))?;
        ensure!(
            wave.layer == layer,
            "NemoChonk Spark wave sublayer {} differs from land sublayer {layer}",
            wave.layer
        );
        // SAFETY: `self.latent_sum` is a disjoint carved BF16 staging view in `self.ws` on
        // `self.stream`'s device, retained through completion of `land_spark`.
        unsafe { self.experts.land_spark(wave, self.latent_sum, self.stream) }
    }

    fn abort_spark(&mut self, _layer: usize, ticket: Self::SparkTicket) -> Result<()> {
        if let Some(wave) = ticket.into_inner() {
            self.experts.abort_spark(wave);
        }
        Ok(())
    }

    fn routed_expert_norm(&mut self, _layer: usize) -> Result<()> {
        // SAFETY: `self.latent_sum` is a live `[rows, latent]` BF16 view in `self.ws` populated
        // earlier on `self.stream`, and `self.moe.latent_norm` is resident on the same device.
        unsafe {
            self.phase.rmsnorm_latent.launch(
                self.rows,
                self.cfg.norm_eps as f32,
                self.latent_sum,
                self.moe.latent_norm,
                self.latent_sum,
                self.stream,
            )?;
        }
        Ok(())
    }

    fn latent_up(&mut self, _layer: usize) -> Result<()> {
        let up = self.phase.bf16(
            self.cfg.moe.expert_latent_dim,
            self.cfg.dim,
            NemoChonkProjectionOutput::Bf16,
        )?;
        // SAFETY: `self.latent_sum` was populated earlier on `self.stream`, `self.moe.up_proj` is
        // resident, and `LocalLatentCoord::run` guarantees `self.routed_out` is live on `self.stream`'s device.
        unsafe {
            up.launch(self.rows, self.latent_sum, self.moe.up_proj, self.routed_out, self.stream)?;
        }
        Ok(())
    }

    fn combine_routed_and_shared(&mut self, _layer: usize) -> Result<()> {
        (self.combine)(self.routed_out, self.shared_out)
    }

    fn finalize_shared_only(&mut self, _layer: usize) -> Result<()> {
        bail!("NemoChonk MoE block requires routed experts")
    }
}

impl<'a> StepCtx<'_, 'a> {
    fn wide_residual(&self) -> Result<Buffer> {
        let wr = self.cfg.wide_residual.num_residuals;
        self.ws.rows("wide_residual", 0, self.rows, wr * self.cfg.dim, 2)
    }

    fn eps(&self) -> f32 {
        self.cfg.norm_eps as f32
    }

    fn max_forget(&self) -> f32 {
        self.cfg.wide_residual.retention_max_forget as f32
    }

    /// Per-rank FFN intermediate width (`hidden_dim / ranks` for dense, `(expert_hidden_dim *
    /// num_shared_experts) / ranks` for trunk shared experts).
    pub fn ffn_act_width(&self, dense: bool) -> Result<usize> {
        let full = if dense {
            self.cfg.hidden_dim
        } else {
            self.cfg.moe.expert_hidden_dim * self.cfg.moe.num_shared_experts
        };
        let ranks = self.phase.ranks;
        ensure!(
            ranks > 0 && full % ranks == 0,
            "NemoChonk FFN width {full} not divisible by ranks {ranks}"
        );
        Ok(full / ranks)
    }

    /// Pre-mixer wide-residual read into `x` (plus pre-attention shortcut MoE read into `update`
    /// when the block has `shortcut_moe_pos1`).
    ///
    /// # Safety
    /// All workspace and weight operands are live on `self.stream`.
    pub unsafe fn wide_read_mixer(&self, block_idx: usize) -> Result<()> {
        let block = self
            .cfg
            .blocks
            .get(block_idx)
            .with_context(|| format!("NemoChonk block {block_idx} out of range"))?;
        let d = self.cfg.dim;
        let sub = block.mixer_sublayer;
        let streams = self.wide_residual()?;
        let x = self.ws.rows("x", 0, self.rows, d, 2)?;
        let update = self.ws.rows("update", 0, self.rows, d, 2)?;
        let attn_conn = self.weights.attention_conn(sub)?;
        let attn_norm = self.weights.attention_norm(sub)?;

        let has_shortcut = matches!(block.ffn, BlockFfn::Moe { .. }) && self.cfg.moe.shortcut_moe_pos1;
        if has_shortcut {
            let BlockFfn::Moe { sublayer: moe_sub } = block.ffn else {
                unreachable!()
            };
            let moe_w = self.weights.moe_core(self.cfg, moe_sub)?;
            let read_logit2 = moe_w
                .shortcut_reader
                .context("shortcut_moe_pos1 MoE block lacks shortcut_moe_reader.read_logit")?;
            let weight2 = moe_w
                .shortcut_norm
                .context("shortcut_moe_pos1 MoE block lacks shortcut_moe_pre_norm.weight")?;
            // SAFETY: `streams`, `x`, and `update` are disjoint bounds-checked views of `self.ws`,
            // and caller guarantees weights and `self.stream` are live on the current device.
            unsafe {
                self.phase.wide_read_dual.launch(
                    WideResidualReadNormBatch {
                        rows: self.rows,
                        eps: self.eps(),
                        streams,
                        read_logit: attn_conn.read_logit,
                        weight: attn_norm,
                        out: x,
                        quant: None,
                        second: Some(WideResidualSecondRead {
                            read_logit2,
                            weight2,
                            out2: update,
                            eps2: self.eps(),
                        }),
                    },
                    self.stream,
                )?;
            }
        } else {
            // SAFETY: `streams` and `x` are disjoint bounds-checked views of `self.ws`, and
            // caller guarantees `attn_conn`/`attn_norm` and `self.stream` live on the current device.
            unsafe {
                self.phase.wide_read.launch(
                    WideResidualReadNormBatch {
                        rows: self.rows,
                        eps: self.eps(),
                        streams,
                        read_logit: attn_conn.read_logit,
                        weight: attn_norm,
                        out: x,
                        quant: None,
                        second: None,
                    },
                    self.stream,
                )?;
            }
        }
        Ok(())
    }

    /// Execute one rank's GDP mixer body (`[n_qk_heads/ranks, n_v_heads/ranks]`) from `x` into
    /// `out` (`BF16 [rows, D]` when `!f32_out`, `F32 [rows, D]` partial when `f32_out`).
    ///
    /// # Safety
    /// All workspace, weight, and GDP state operands are live on `self.stream`.
    pub unsafe fn run_gdp_body(
        &self,
        block_idx: usize,
        b: GdpBatch,
        out: Buffer,
        f32_out: bool,
    ) -> Result<()> {
        let block = self
            .cfg
            .blocks
            .get(block_idx)
            .with_context(|| format!("NemoChonk block {block_idx} out of range"))?;
        ensure!(
            matches!(block.mixer, BlockMixer::Gdp),
            "NemoChonk run_gdp_body called on non-GDP block {block_idx}"
        );
        let d = self.cfg.dim;
        let sub = block.mixer_sublayer;
        let ranks = self.phase.ranks;
        let x = self.ws.rows("x", 0, self.rows, d, 2)?;
        let gw = self.weights.gdp(sub)?;
        let g = &self.cfg.gdp;
        ensure!(
            ranks > 0
                && g.n_qk_heads % ranks == 0
                && g.conv_dim() % ranks == 0
                && g.out_dim() % ranks == 0,
            "NemoChonk GDP head geometry not divisible by ranks {ranks}"
        );
        let heads = g.n_qk_heads / ranks;
        let conv_w = g.conv_dim() / ranks;
        let out_w = g.out_dim() / ranks;
        let beta_w = heads * g.num_householder;
        let st = self.ws.stage(
            self.rows,
            &[
                conv_w * 2, // 0: mixed_qkv
                out_w * 2,  // 1: gate
                out_w * 2,  // 2: gdp_out
                beta_w * 2, // 3: beta_logits
                heads * 2,  // 4: decay
            ],
        )?;
        let (mixed_qkv, gate, gdp_out, beta_logits, decay) = (st[0], st[1], st[2], st[3], st[4]);
        let slots = self.ws.rows("gdp.slots", 0, self.rows, 1, 4)?;
        let seq_first = self.ws.rows("gdp.first", 0, self.rows, 1, 4)?;
        let wo_out = if f32_out {
            NemoChonkProjectionOutput::F32
        } else {
            NemoChonkProjectionOutput::Bf16
        };
        // SAFETY: `x`, `slots`, `seq_first`, and carved stage planes (`mixed_qkv..decay`) are
        // disjoint bounds-checked views of `self.ws`; caller guarantees `gw`, GDP state `b`, and
        // `out` live on `self.stream`'s device and outlive queued work.
        unsafe {
            self.phase
                .bf16(d, conv_w, NemoChonkProjectionOutput::Bf16)?
                .launch(self.rows, x, gw.wqkv, mixed_qkv, self.stream)?;
            self.phase
                .bf16(d, out_w, NemoChonkProjectionOutput::Bf16)?
                .launch(self.rows, x, gw.wo_gate, gate, self.stream)?;
            self.phase
                .bf16(d, heads, NemoChonkProjectionOutput::Bf16)?
                .launch(self.rows, x, gw.w_decay, decay, self.stream)?;
            self.phase
                .bf16(d, beta_w, NemoChonkProjectionOutput::Bf16)?
                .launch(self.rows, x, gw.w_beta, beta_logits, self.stream)?;
            self.phase.gdp_core.launch(
                GdpCoreWeights {
                    conv_w: gw.conv_w,
                    a_log: gw.a_log,
                    dt_bias: gw.dt_bias,
                    norm_w: gw.o_norm,
                },
                GdpCoreBatch {
                    rows: self.rows,
                    state_slots: b.state_slots,
                    speculative: b.speculative,
                    mixed_qkv,
                    gate,
                    decay,
                    beta_logits,
                    conv_state: b.conv_state,
                    state: b.state,
                    slots,
                    seq_first,
                    out: gdp_out,
                    replay: b.replay,
                    scratch: b.scratch,
                },
                self.stream,
            )?;
            self.phase
                .bf16(out_w, d, wo_out)?
                .launch(self.rows, gdp_out, gw.wo, out, self.stream)?;
        }
        Ok(())
    }

    /// Execute one whole-layer DSA Sparse MQA + FP8 Indexer mixer body from `x` into `out` (`BF16 [rows, D]`).
    ///
    /// # Safety
    /// All workspace, weight, and DSA cache operands are live on `self.stream`.
    pub unsafe fn run_dsa_body(&self, block_idx: usize, b: DsaBatch, out: Buffer) -> Result<()> {
        let block = self
            .cfg
            .blocks
            .get(block_idx)
            .with_context(|| format!("NemoChonk block {block_idx} out of range"))?;
        let BlockMixer::Dsa {
            has_indexer,
            indexer_source_block,
        } = block.mixer
        else {
            bail!("NemoChonk run_dsa_body called on non-DSA block {block_idx}");
        };
        let dsa_w = self.weights.dsa(self.cfg, block.mixer_sublayer, has_indexer)?;
        // SAFETY: caller guarantees workspace, weights (`dsa_w`), DSA caches (`b`), and `out`
        // are live on `self.stream`'s device and ordered on `self.stream`.
        unsafe {
            run_dsa_attention(
                self.cfg,
                self.phase,
                &self.phase.kv_write,
                &self.phase.sparse_mqa,
                self.ws,
                &dsa_w,
                b,
                block_idx,
                indexer_source_block,
                self.cfg.dsa.n_heads,
                self.cfg.dsa.norm_eps as f32,
                self.cfg.dsa.topk,
                self.rows,
                self.sm_count,
                out,
                self.stream,
            )
        }
    }

    /// Post-mixer wide-residual write (in-place on `wide_residual`) from `update` (`BF16 [rows, D]`).
    ///
    /// # Safety
    /// All operands are live on `self.stream`.
    pub unsafe fn wide_write_mixer(&self, block_idx: usize, update: Buffer) -> Result<()> {
        let block = self
            .cfg
            .blocks
            .get(block_idx)
            .with_context(|| format!("NemoChonk block {block_idx} out of range"))?;
        let streams = self.wide_residual()?;
        let attn_conn = self.weights.attention_conn(block.mixer_sublayer)?;
        // SAFETY: `streams` is a bounds-checked view of `self.ws`; caller guarantees `update`,
        // `attn_conn`, and `self.stream` are live on the current device.
        unsafe {
            self.phase.wide_write.launch(
                WideResidualWriteBatch {
                    rows: self.rows,
                    max_forget: self.max_forget(),
                    streams,
                    update,
                    extra_update: None,
                    write_logit: attn_conn.write_logit,
                    retention_logit: attn_conn.retention_logit,
                    new_streams: streams,
                },
                self.stream,
            )?;
        }
        Ok(())
    }

    /// Run one trunk block's mixer (`GDP` or `DSA Sparse MQA`) on 1 GPU, preserving pre-attention
    /// `shortcut_in` inside `ws.plane("update")` when the block has `shortcut_moe_pos1`.
    ///
    /// # Safety
    /// All workspace, weight, state, and cache operands are valid on `self.stream`.
    pub unsafe fn run_mixer(
        &self,
        block_idx: usize,
        gdp: Option<GdpBatch>,
        dsa: Option<DsaBatch>,
    ) -> Result<()> {
        let block = self
            .cfg
            .blocks
            .get(block_idx)
            .with_context(|| format!("NemoChonk block {block_idx} out of range"))?;
        let delta = self.ws.rows("delta", 0, self.rows, self.cfg.dim, 2)?;
        // SAFETY: `delta` is a bounds-checked `[rows, dim]` view of `self.ws`; caller guarantees
        // all workspace, weight, state, and cache operands are live and ordered on `self.stream`.
        unsafe {
            self.wide_read_mixer(block_idx)?;
            match block.mixer {
                BlockMixer::Gdp => {
                    let b = gdp.context("GDP block missing GdpBatch")?;
                    self.run_gdp_body(block_idx, b, delta, false)?;
                }
                BlockMixer::Dsa { .. } => {
                    let b = dsa.context("DSA block missing DsaBatch")?;
                    self.run_dsa_body(block_idx, b, delta)?;
                }
            }
            self.wide_write_mixer(block_idx, delta)
        }
    }

    /// Execute one rank's Dense ClampedReLU2 FFN body (`wide_read -> w1 -> clamped_relu2 -> w2`)
    /// into `out` (`BF16 [rows, D]` when `!f32_out`, `F32 [rows, D]` partial when `f32_out`).
    ///
    /// # Safety
    /// All workspace and weight operands are live on `self.stream`.
    pub unsafe fn run_dense_body(&self, block_idx: usize, out: Buffer, f32_out: bool) -> Result<()> {
        let block = self
            .cfg
            .blocks
            .get(block_idx)
            .with_context(|| format!("NemoChonk block {block_idx} out of range"))?;
        let BlockFfn::Dense { sublayer } = block.ffn else {
            bail!("NemoChonk run_dense_body called on non-dense block {block_idx}");
        };
        let d = self.cfg.dim;
        let streams = self.wide_residual()?;
        let x = self.ws.rows("x", 0, self.rows, d, 2)?;
        let ffn_conn = self.weights.ffn_conn(sublayer)?;
        let ffn_norm = self.weights.ffn_norm(sublayer)?;
        let ClampedFfnWeights { w1, w2 } = self.weights.dense_ffn(self.cfg, sublayer)?;
        let st = carve_ffn_stage(self.ws, self.cfg, self.ffn_act_width(true)?, self.rows)?;
        let act = st[0];
        // SAFETY: `streams`, `x`, and `act` (`SLOT_STAGE0`) are disjoint bounds-checked views of
        // `self.ws`; caller guarantees `w1`/`w2`, `ffn_conn`/`ffn_norm`, and `out` live on `self.stream`.
        unsafe {
            self.phase.wide_read.launch(
                WideResidualReadNormBatch {
                    rows: self.rows,
                    eps: self.eps(),
                    streams,
                    read_logit: ffn_conn.read_logit,
                    weight: ffn_norm,
                    out: x,
                    quant: None,
                    second: None,
                },
                self.stream,
            )?;
            project_linear(
                self.phase,
                self.ws,
                self.rows,
                self.sm_count,
                w1,
                x,
                SLOT_X,
                act,
                false,
                self.stream,
            )?;
            self.phase
                .clamped_relu2_dense
                .launch(self.rows, act, act, self.stream)?;
            if f32_out {
                project_linear_f32(
                    self.phase,
                    self.ws,
                    self.rows,
                    self.sm_count,
                    w2,
                    act,
                    SLOT_STAGE0,
                    out,
                    false,
                    self.stream,
                )?;
            } else {
                project_linear(
                    self.phase,
                    self.ws,
                    self.rows,
                    self.sm_count,
                    w2,
                    act,
                    SLOT_STAGE0,
                    out,
                    false,
                    self.stream,
                )?;
            }
        }
        Ok(())
    }

    /// Post-FFN wide-residual write (Dense single update or MoE FP32 `routed + shared` combine).
    ///
    /// # Safety
    /// All operands are live on `self.stream`.
    pub unsafe fn wide_write_ffn(
        &self,
        block_idx: usize,
        update: Buffer,
        extra_update: Option<Buffer>,
    ) -> Result<()> {
        let block = self
            .cfg
            .blocks
            .get(block_idx)
            .with_context(|| format!("NemoChonk block {block_idx} out of range"))?;
        let sublayer = match block.ffn {
            BlockFfn::Dense { sublayer } | BlockFfn::Moe { sublayer } => sublayer,
            BlockFfn::None => bail!("NemoChonk wide_write_ffn called on BlockFfn::None block {block_idx}"),
        };
        let streams = self.wide_residual()?;
        let ffn_conn = self.weights.ffn_conn(sublayer)?;
        let prog = if extra_update.is_some() {
            &self.phase.wide_write_extra
        } else {
            &self.phase.wide_write
        };
        // SAFETY: `streams` is a bounds-checked view of `self.ws`; caller guarantees `update`,
        // optional `extra_update`, `ffn_conn`, and `self.stream` are live on the current device.
        unsafe {
            prog.launch(
                WideResidualWriteBatch {
                    rows: self.rows,
                    max_forget: self.max_forget(),
                    streams,
                    update,
                    extra_update,
                    write_logit: ffn_conn.write_logit,
                    retention_logit: ffn_conn.retention_logit,
                    new_streams: streams,
                },
                self.stream,
            )?;
        }
        Ok(())
    }

    /// Read post-mixer wide residual into `x` for MoE `shared_experts` (and `routed_in` when
    /// `!shortcut_moe_pos1`).
    ///
    /// # Safety
    /// All operands are live on `self.stream`.
    pub unsafe fn run_moe_wide_read(&self, sublayer: usize) -> Result<Buffer> {
        let streams = self.wide_residual()?;
        let x = self.ws.rows("x", 0, self.rows, self.cfg.dim, 2)?;
        let ffn_conn = self.weights.ffn_conn(sublayer)?;
        let ffn_norm = self.weights.ffn_norm(sublayer)?;
        // SAFETY: `streams` and `x` are disjoint bounds-checked views of `self.ws`; caller
        // guarantees `ffn_conn`/`ffn_norm` and `self.stream` are live on the current device.
        unsafe {
            self.phase.wide_read.launch(
                WideResidualReadNormBatch {
                    rows: self.rows,
                    eps: self.eps(),
                    streams,
                    read_logit: ffn_conn.read_logit,
                    weight: ffn_norm,
                    out: x,
                    quant: None,
                    second: None,
                },
                self.stream,
            )?;
        }
        Ok(x)
    }

    /// Execute one rank's MoE shared expert (`w1 -> clamped_relu2_shared -> w2`) from `shared_in`
    /// (`SLOT_X`) into `out` (`BF16 [rows, D]` when `!f32_out`, `F32 [rows, D]` partial when `f32_out`).
    ///
    /// # Safety
    /// All workspace and weight operands are live on `self.stream`.
    pub unsafe fn run_shared_body(
        &self,
        sublayer: usize,
        shared_in: Buffer,
        out: Buffer,
        f32_out: bool,
    ) -> Result<()> {
        let moe = self.weights.moe_core(self.cfg, sublayer)?;
        let st = carve_ffn_stage(self.ws, self.cfg, self.ffn_act_width(false)?, self.rows)?;
        let act = st[0];
        // SAFETY: `act` (`SLOT_STAGE0`) is a bounds-checked staging view in `self.ws`; caller
        // guarantees `shared_in` (`SLOT_X`), `out`, `moe.shared`, and `self.stream` live on this device.
        unsafe {
            project_linear(
                self.phase,
                self.ws,
                self.rows,
                self.sm_count,
                moe.shared.w1,
                shared_in,
                SLOT_X,
                act,
                false,
                self.stream,
            )?;
            self.phase
                .clamped_relu2_shared
                .launch(self.rows, act, act, self.stream)?;
            if f32_out {
                project_linear_f32(
                    self.phase,
                    self.ws,
                    self.rows,
                    self.sm_count,
                    moe.shared.w2,
                    act,
                    SLOT_STAGE0,
                    out,
                    false,
                    self.stream,
                )?;
            } else {
                project_linear(
                    self.phase,
                    self.ws,
                    self.rows,
                    self.sm_count,
                    moe.shared.w2,
                    act,
                    SLOT_STAGE0,
                    out,
                    false,
                    self.stream,
                )?;
            }
        }
        Ok(())
    }

    /// Run replicated MoE router + `down_proj` on `routed_in`, returning
    /// `(latent_down, topk_ids, topk_weights, wire_quant)` inside `ws.plane("stage")`.
    ///
    /// # Safety
    /// All workspace and weight operands are live on `self.stream`.
    pub unsafe fn run_moe_route_and_down(
        &self,
        sublayer: usize,
        routed_in: Buffer,
    ) -> Result<(Buffer, Buffer, Buffer, Buffer)> {
        let d = self.cfg.dim;
        let moe = self.weights.moe_core(self.cfg, sublayer)?;
        let st = carve_ffn_stage(self.ws, self.cfg, self.ffn_act_width(false)?, self.rows)?;
        let (latent_down, router_logits, topk_ids, topk_weights, wire_quant) =
            (st[2], st[4], st[5], st[6], st[7]);
        let gate = self
            .phase
            .bf16(d, self.cfg.moe.num_experts, NemoChonkProjectionOutput::F32)?;
        let down = self.phase.bf16(
            d,
            self.cfg.moe.expert_latent_dim,
            NemoChonkProjectionOutput::Bf16,
        )?;
        // SAFETY: `latent_down`, `router_logits`, `topk_ids`, and `topk_weights` are disjoint
        // bounds-checked stage views of `self.ws`; caller guarantees `routed_in`, `moe`, and `self.stream` are live.
        unsafe {
            gate.launch(self.rows, routed_in, moe.gate, router_logits, self.stream)?;
            self.phase.router.launch(
                self.rows,
                router_logits,
                moe.router_biases,
                topk_ids,
                topk_weights,
                self.stream,
            )?;
            down.launch(self.rows, routed_in, moe.down_proj, latent_down, self.stream)?;
        }
        Ok((latent_down, topk_ids, topk_weights, wire_quant))
    }

    /// Run optional `routed_expert_norm` from `latent_in` into `latent_normed` (may alias
    /// `latent_in`). Returns the buffer holding the post-norm latent vector (`latent_normed` when
    /// `expert_latent_rms_norm == true`, else `latent_in`).
    ///
    /// # Safety
    /// All operands are live on `self.stream`.
    pub unsafe fn run_moe_latent_norm(
        &self,
        sublayer: usize,
        latent_in: Buffer,
        latent_normed: Buffer,
    ) -> Result<Buffer> {
        if !self.cfg.moe.expert_latent_rms_norm {
            return Ok(latent_in);
        }
        let moe = self.weights.moe_core(self.cfg, sublayer)?;
        // SAFETY: caller guarantees `latent_in`, `latent_normed`, `moe.latent_norm`, and
        // `self.stream` are live on the current device (in-place aliasing is supported by RMSNorm).
        unsafe {
            self.phase.rmsnorm_latent.launch(
                self.rows,
                self.eps(),
                latent_in,
                moe.latent_norm,
                latent_normed,
                self.stream,
            )?;
        }
        Ok(latent_normed)
    }

    /// Project latent vector `latent` (`BF16 [rows, latent]`) up to hidden dim in `routed_out`.
    ///
    /// # Safety
    /// All operands are live on `self.stream`.
    pub unsafe fn run_moe_up_proj(
        &self,
        sublayer: usize,
        latent: Buffer,
        routed_out: Buffer,
    ) -> Result<()> {
        let moe = self.weights.moe_core(self.cfg, sublayer)?;
        let up = self.phase.bf16(
            self.cfg.moe.expert_latent_dim,
            self.cfg.dim,
            NemoChonkProjectionOutput::Bf16,
        )?;
        // SAFETY: caller guarantees `latent`, `moe.up_proj`, `routed_out`, and `self.stream` are
        // live, appropriately sized buffers on the current device.
        unsafe {
            up.launch(self.rows, latent, moe.up_proj, routed_out, self.stream)?;
        }
        Ok(())
    }

    /// Run one trunk block's FFN (`None`, `Dense ClampedReLU2`, or `Shortcut LatentMoE`
    /// routed to either onboarded RTX experts or Spark W4A8 MXFP4 servers) on 1 GPU.
    ///
    /// # Safety
    /// All workspace, weight, and expert operands are live on `self.stream`'s active device and
    /// outlive queued work; `self.ws` is exclusively ordered on `self.stream` (no concurrent
    /// stream touching its planes), and `upload_rotated_inputs` ran earlier on `self.stream` when
    /// MXFP8 projections are active.
    pub unsafe fn run_ffn(
        &self,
        block_idx: usize,
        kind: ExpertV2SourceKind,
        slot: Option<usize>,
        experts: &mut RoutedExperts<'a>,
    ) -> Result<()> {
        let block = self
            .cfg
            .blocks
            .get(block_idx)
            .with_context(|| format!("NemoChonk block {block_idx} out of range"))?;
        let d = self.cfg.dim;
        let streams = self.wide_residual()?;
        let delta = self.ws.rows("delta", 0, self.rows, d, 2)?;

        match block.ffn {
            BlockFfn::None => Ok(()),
            // SAFETY: `delta` is a bounds-checked `[rows, dim]` view of `self.ws`; caller guarantees
            // all workspace and weight operands are live and ordered on `self.stream`.
            BlockFfn::Dense { .. } => unsafe {
                self.run_dense_body(block_idx, delta, false)?;
                self.wide_write_ffn(block_idx, delta, None)
            },
            BlockFfn::Moe { sublayer } => {
                let ffn_conn = self.weights.ffn_conn(sublayer)?;
                let moe_w = self.weights.moe_core(self.cfg, sublayer)?;
                // SAFETY: caller guarantees `self.ws`, weights, and `self.stream` are live on this device.
                let x = unsafe { self.run_moe_wide_read(sublayer)? };
                let routed_in = if self.cfg.moe.shortcut_moe_pos1 {
                    self.ws.rows("update", 0, self.rows, d, 2)?
                } else {
                    x
                };
                let max_forget = self.max_forget();
                let phase = self.phase;
                let stream = self.stream;
                let rows = self.rows;
                let shared_w = self.ffn_act_width(false)?;
                let combine = |routed_out, shared_out| {
                    // M0-GPU bisect invariant: FP32 `routed_out + shared_out` inside
                    // `wide_residual_write(has_extra_update=true)` -> single final BF16 cast!
                    // SAFETY: `streams` (`"wide_residual"`), `routed_out` (`"delta"`), and
                    // `shared_out` (`st[1]` in `"stage"`) are disjoint live views on
                    // distinct planes of `self.ws` populated earlier on `stream`
                    // (`wide_write_extra` permits in-place `streams` -> `new_streams`),
                    // and `ffn_conn` is resident on this device.
                    unsafe {
                        phase.wide_write_extra.launch(
                            WideResidualWriteBatch {
                                rows,
                                max_forget,
                                streams,
                                update: routed_out,
                                extra_update: Some(shared_out),
                                write_logit: ffn_conn.write_logit,
                                retention_logit: ffn_conn.retention_logit,
                                new_streams: streams,
                            },
                            stream,
                        )?;
                    }
                    Ok(())
                };
                // SAFETY: `routed_in` (`"update"` when `shortcut_moe_pos1`, else read-only alias
                // of `x`), `shared_in` (`x`, matching `SLOT_X` in `rotated_inputs`), and
                // `routed_out` (`delta`) are bounds-checked `[rows, d]` BF16 views on distinct
                // named planes of `self.ws`, all disjoint from `self.ws`'s `"stage"` (which holds
                // the carved scratch sub-planes and default `shared_out` at `st[1]`), `"scratch"`,
                // and `"rotated_inputs"` planes; caller guarantees `self.ws`, `moe_w`, and
                // `experts` live on `self.stream`'s active device, outlive queued work, and have
                // no concurrent stream writing live reads or sharing `self.ws`'s outputs/scratch.
                unsafe {
                    LocalLatentCoord::run(
                        self.cfg,
                        self.phase,
                        &self.phase.clamped_relu2_shared,
                        shared_w,
                        self.ws,
                        moe_w,
                        experts,
                        false,
                        kind,
                        slot,
                        sublayer,
                        routed_in,
                        x,
                        delta,
                        None,
                        self.rows,
                        self.sm_count,
                        self.stream,
                        combine,
                    )
                }
            }
        }
    }

    /// Split-phase prefill phase 1 (`PrefillHooks::send_experts`) on 1 GPU or rank 0 of TP2:
    /// run router + `down_proj` + `expert_input_quant` and dispatch a non-blocking latent Spark
    /// wave (`SparkIngress::Fp8K32`).
    ///
    /// When `shortcut_moe_pos1` is enabled, `routed_in` is already live in `ws.plane("update")`
    /// from `wide_read_mixer`, so the RDMA wave departs immediately before `wide_read` / `shared`.
    ///
    /// # Safety
    /// All workspace, weight, and Spark exchange operands are valid on `self.stream`.
    pub unsafe fn send_spark_ffn(
        &self,
        block_idx: usize,
        slot: usize,
        experts: &mut RoutedExperts<'a>,
    ) -> Result<SparkWave> {
        let block = self
            .cfg
            .blocks
            .get(block_idx)
            .with_context(|| format!("NemoChonk block {block_idx} out of range"))?;
        let BlockFfn::Moe { sublayer } = block.ffn else {
            bail!("NemoChonk send_spark_ffn called on non-MoE block {block_idx}");
        };
        ensure!(
            !experts.has_trunk(sublayer),
            "NemoChonk send_spark_ffn called on RTX-onboarded sublayer {sublayer}"
        );
        let routed_in = if self.cfg.moe.shortcut_moe_pos1 {
            self.ws.rows("update", 0, self.rows, self.cfg.dim, 2)?
        } else {
            // SAFETY: caller guarantees workspace, weights, and `self.stream` are live on this device.
            unsafe { self.run_moe_wide_read(sublayer)? }
        };
        // SAFETY: `routed_in` is a live `[rows, dim]` view in `self.ws` populated earlier on `self.stream`.
        let (latent_down, topk_ids, topk_weights, wire_quant) =
            unsafe { self.run_moe_route_and_down(sublayer, routed_in)? };
        // SAFETY: `latent_down`, `topk_ids`, `topk_weights`, and `wire_quant` are disjoint stage
        // views in `self.ws` populated above on `self.stream`, retained until wave landing.
        unsafe {
            experts.send_spark_prefill(
                &self.phase.expert_input_quant,
                self.sm_count,
                sublayer,
                slot,
                self.rows,
                latent_down,
                (topk_ids, topk_weights),
                wire_quant,
                self.stream,
            )
        }
    }

    /// Split-phase prefill phase 2 (`PrefillHooks::land_experts`) on 1 GPU: overlap `wide_read` +
    /// `shared_experts` with the in-flight Spark wave, land & FP32-reduce all Spark rank partials
    /// into `latent_sum`, run `routed_expert_norm` + `up_proj`, and write the combined FP32
    /// `routed + shared` update into the 3-stream wide residual.
    ///
    /// # Safety
    /// All workspace, weight, and Spark exchange operands are valid on `self.stream`.
    pub unsafe fn land_spark_ffn(
        &self,
        block_idx: usize,
        experts: &mut RoutedExperts<'a>,
        wave: SparkWave,
    ) -> Result<()> {
        let mut pending = Some(wave);
        let result = (|| -> Result<()> {
            let block = self
                .cfg
                .blocks
                .get(block_idx)
                .with_context(|| format!("NemoChonk block {block_idx} out of range"))?;
            let BlockFfn::Moe { sublayer } = block.ffn else {
                bail!("NemoChonk land_spark_ffn called on non-MoE block {block_idx}");
            };
            {
                let w = pending.as_ref().expect("pending wave");
                ensure!(
                    w.layer == sublayer && w.rows == self.rows,
                    "NemoChonk land_spark_ffn wave (sublayer={}, rows={}) differs from block {block_idx} (sublayer={}, rows={})",
                    w.layer,
                    w.rows,
                    sublayer,
                    self.rows
                );
            }
            let d = self.cfg.dim;
            let x = if self.cfg.moe.shortcut_moe_pos1 {
                // SAFETY: caller guarantees workspace, weights, and `self.stream` are live on this device.
                unsafe { self.run_moe_wide_read(sublayer)? }
            } else {
                self.ws.rows("x", 0, self.rows, d, 2)?
            };
            let delta = self.ws.rows("delta", 0, self.rows, d, 2)?;
            let st = carve_ffn_stage(self.ws, self.cfg, self.ffn_act_width(false)?, self.rows)?;
            let (shared_out, latent_sum) = (st[1], st[3]);

            // Overlap shared FFN with in-flight Spark wave.
            // SAFETY: `x` (`SLOT_X`) and `shared_out` are disjoint bounds-checked views of `self.ws`
            // on `self.stream`'s device, independent of the in-flight Spark wave.
            unsafe { self.run_shared_body(sublayer, x, shared_out, false)? };

            // Land Spark wave and FP32-reduce all rank partials into `latent_sum` (null residual).
            let wave = pending.take().expect("pending wave");
            // SAFETY: `latent_sum` is a disjoint carved BF16 staging view in `self.ws` on
            // `self.stream`'s device, retained through completion of `land_spark`.
            unsafe { experts.land_spark(wave, latent_sum, self.stream)? };

            // Post-reduce latent RMSNorm -> up_proj -> FP32 wide-residual combine.
            // SAFETY: `latent_sum` was populated by `land_spark` and `shared_out` by `run_shared_body`
            // earlier on `self.stream`; `delta` and `wide_residual` are bounds-checked views in `self.ws`.
            unsafe {
                let normed = self.run_moe_latent_norm(sublayer, latent_sum, latent_sum)?;
                self.run_moe_up_proj(sublayer, normed, delta)?;
                self.wide_write_ffn(block_idx, delta, Some(shared_out))?;
            }
            Ok(())
        })();
        if result.is_err() {
            if let Some(wave) = pending.take() {
                experts.abort_spark(wave);
            }
        }
        result
    }

    /// Final 3-stream wide-residual readout + `norm.weight` into `ws.plane("x")`.
    ///
    /// # Safety
    /// All operands are live on `self.stream`.
    pub unsafe fn readout_final(&self) -> Result<()> {
        let streams = self.wide_residual()?;
        let x = self.ws.rows("x", 0, self.rows, self.cfg.dim, 2)?;
        // SAFETY: `streams` and `x` are disjoint bounds-checked views of `self.ws`; caller
        // guarantees readout/norm weights and `self.stream` are live on the current device.
        unsafe {
            self.phase.wide_read.launch(
                WideResidualReadNormBatch {
                    rows: self.rows,
                    eps: self.eps(),
                    streams,
                    read_logit: self.weights.wide_readout()?,
                    weight: self.weights.final_norm()?,
                    out: x,
                    quant: None,
                    second: None,
                },
                self.stream,
            )?;
        }
        Ok(())
    }

    /// FP32 vocabulary LM head over `x_rows` (`BF16 [count, dim]`) into `logits` (`F32 [count, vocab]`).
    ///
    /// # Safety
    /// `x_rows`, `head_weight`, and `logits` are live on `self.stream`.
    pub unsafe fn lm_head(
        &self,
        count: usize,
        x_rows: Buffer,
        logits: Buffer,
    ) -> Result<()> {
        let proj = self
            .phase
            .bf16(self.cfg.dim, self.cfg.vocab_size, NemoChonkProjectionOutput::F32)?;
        // SAFETY: `proj` matches `(dim, vocab_size)` BF16->F32; caller guarantees `x_rows`,
        // `head_weight`, and `logits` are live, appropriately sized buffers on `self.stream`.
        unsafe { proj.launch(count, x_rows, self.weights.head()?, logits, self.stream)? };
        Ok(())
    }
}

/// Verify that `mode` matches `table_batch`/`table_stride` invariants before DSA launch.
pub fn validate_dsa_mode(mode: NemoChonkMqaMode, batch: DsaBatch, rows: usize) -> Result<()> {
    match mode {
        NemoChonkMqaMode::Prefill => {
            ensure!(
                batch.table_batch == 1 && batch.table_stride == 0,
                "NemoChonk prefill DSA requires 1D page table (table_batch=1, table_stride=0)"
            );
        }
        NemoChonkMqaMode::Decode => {
            ensure!(
                batch.table_batch == rows && batch.table_stride >= batch.table_width,
                "NemoChonk decode DSA requires per-row 2D page table"
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_dsa_indexer_reuse_contract_fails_closed_on_mismatch() -> Result<()> {
        // Full DSA block 5 produces topk_indices owned by block 5.
        let owner = check_dsa_indexer_reuse(None, 5, true, 5)?;
        assert_eq!(owner, Some(5));
        // Shared DSA block 6 reusing block 5 succeeds and keeps owner = Some(5).
        assert_eq!(check_dsa_indexer_reuse(owner, 6, false, 5)?, Some(5));
        // Shared DSA block before any indexer ran in this step fails closed.
        assert!(check_dsa_indexer_reuse(None, 6, false, 5).is_err());
        // Shared DSA block expecting an earlier owner after a later full block overwrote topk_indices fails closed.
        let later = check_dsa_indexer_reuse(owner, 12, true, 12)?;
        assert_eq!(later, Some(12));
        assert!(check_dsa_indexer_reuse(later, 13, false, 5).is_err());
        // Full DSA block pointing to another block fails closed.
        assert!(check_dsa_indexer_reuse(None, 5, true, 3).is_err());
        Ok(())
    }
}
