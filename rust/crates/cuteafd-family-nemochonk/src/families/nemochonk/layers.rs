//! NemoChonk per-block GPU execution (GDP, DSA Sparse MQA + FP8 Indexer,
//! Dense ClampedReLU2 FFN, Shortcut LatentMoE via `shared::latent_moe`,
//! 3-stream Wide Residual, readout, and FP32 LM head), plus shared DSA/MoE
//! primitives reused verbatim by `mtp.rs`.
use super::{
    experts::{RoutedExperts, SparkWave},
    programs::{BlockFp8Programs, PhasePrograms, TrellisPrograms},
    weights::{ClampedFfnWeights, DsaWeights, GdpQkv, LinearWeight, MoeCoreWeights, RankWeights},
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
        Mxfp8ProjectionBatch, NemoChonkIndexQQuant, NemoChonkKvCacheWrite, NemoChonkMqaMode,
        NemoChonkProjectionOutput, NemoChonkSparseMqa, SparseMqaBatch, WideResidualReadNormBatch,
        WideResidualSecondRead, WideResidualWriteBatch,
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
    unsafe { ws.upload(library, "rotated_inputs", &bytes, stream) }
}

/// Optional compact-core program overrides (used by MTP so `mtp_layers.0` uses its own
/// `MtpPrograms` trellis scratch & block-FP8 bindings rather than trunk's).
#[derive(Clone, Copy, Default)]
pub struct CompactOverrides<'r, 'a> {
    pub trellis: Option<&'r TrellisPrograms<'a>>,
    pub block_fp8: Option<&'r BlockFp8Programs<'a>>,
}

/// Project `input -> out` using plain BF16 (`original` or unquantized linears),
/// Ask #301 OCP MXFP8 W8A8 (plain Nano `fp8-compact`), MC block-128 FP8 (`Fp8Block128`),
/// or MC dense EXL3/FITQ trellis (`k8-compact` / `k6-compact`).
///
/// When `reuse_quantized_records == true`, skips `mxfp8_quant` and reuses `scratch[0..rec_bytes]`
/// from the preceding sibling projection over the identical `input_slot` and `k`.
///
/// # Safety
/// All operand buffers are live on `stream`'s device and retained until stream drain.
#[allow(clippy::too_many_arguments)]
pub unsafe fn project_linear(
    phase: &PhasePrograms<'_>,
    weights: &RankWeights<'_>,
    compact: CompactOverrides<'_, '_>,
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
                unsafe { quant.launch(rows, cta_limit, rot_ptr, records, stream)? };
            }
            let proj = mxfp8
                .proj
                .get(&(k, n))
                .with_context(|| format!("missing MXFP8 projection for K={k}, N={n}"))?;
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
            unsafe { narrow.launch(rows, 0, f32_out, out, stream)? };
            Ok(())
        }
        LinearWeight::BlockFp8 { values, scales, k, n } => {
            let fp8 = compact
                .block_fp8
                .or(phase.block_fp8.as_ref())
                .context("BlockFp8 linear weight mounted without bound Fp8Projections")?;
            unsafe {
                fp8.launch_body(ws.plane("scratch")?, rows, k, n, input, values, scales, out, stream)
            }
        }
        LinearWeight::Trellis { index, .. } => {
            let trellis = compact
                .trellis
                .or(phase.trellis.as_deref())
                .context("Trellis linear weight mounted without bound TrellisPrograms")?;
            let w = weights.trellis_weight(index)?;
            let decode = phase.mode == NemoChonkMqaMode::Decode;
            trellis.launch_body(w, rows, input, out, decode, stream)
        }
    }
}

/// Project `input` (`BF16 [rows, dim]`) through the vocabulary head (`output`) into FP32 `logits`
/// (`F32 [rows, vocab]`) across BF16, MC `fp8-compact`, and MC `k8-compact`/`k6-compact` views.
///
/// # Safety
/// All operand buffers are live on `stream`'s device and retained until stream drain.
#[allow(clippy::too_many_arguments)]
pub unsafe fn project_head(
    phase: &PhasePrograms<'_>,
    weights: &RankWeights<'_>,
    ws: &Workspace<'_>,
    rows: usize,
    head: LinearWeight,
    input: Buffer,
    logits: Buffer,
    stream: *mut c_void,
) -> Result<()> {
    match head {
        LinearWeight::Bf16 { weight, k, n } => {
            let proj = phase.bf16(k, n, NemoChonkProjectionOutput::F32)?;
            unsafe { proj.launch(rows, input, weight, logits, stream)? };
            Ok(())
        }
        LinearWeight::BlockFp8 { values, scales, k, n } => {
            let fp8 = phase
                .block_fp8
                .as_ref()
                .context("BlockFp8 head mounted without bound Fp8Projections")?;
            unsafe {
                fp8.launch_head(ws.plane("scratch")?, rows, k, n, input, values, scales, logits, stream)
            }
        }
        LinearWeight::Trellis { index, .. } => {
            let trellis = phase
                .trellis
                .as_deref()
                .context("Trellis head mounted without bound TrellisPrograms")?;
            let w = weights.trellis_weight(index)?;
            trellis.launch_head(w, rows, input, logits, stream)
        }
        LinearWeight::Mxfp8 { .. } => bail!("NemoChonk vocabulary head is never MXFP8"),
    }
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
    weights: &RankWeights<'_>,
    compact: CompactOverrides<'_, '_>,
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
    unsafe {
        project_linear(phase, weights, compact, ws, rows, sm_count, dsa_w.wk, x, SLOT_X, k, false, stream)?;
        project_linear(phase, weights, compact, ws, rows, sm_count, dsa_w.wv, x, SLOT_X, v, true, stream)?;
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
    weights: &RankWeights<'_>,
    compact: CompactOverrides<'_, '_>,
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

    unsafe {
        // Q, K, V share input `x` (`SLOT_X`); under `fp8-compact` only `wq` runs `mxfp8_quant`.
        project_linear(phase, weights, compact, ws, rows, sm_count, dsa_w.wq, x, SLOT_X, q, false, stream)?;
        project_linear(phase, weights, compact, ws, rows, sm_count, dsa_w.wk, x, SLOT_X, k, true, stream)?;
        project_linear(phase, weights, compact, ws, rows, sm_count, dsa_w.wv, x, SLOT_X, v, true, stream)?;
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
            project_linear(phase, weights, compact, ws, rows, sm_count, idx_w.wq_b, q_normed, SLOT_DSA_QN, idx_q, false, stream)?;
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
        project_linear(phase, weights, compact, ws, rows, sm_count, dsa_w.wo, o, SLOT_DSA_O, out, false, stream)?;
    }
    Ok(())
}

/// Shared `LatentCoordinator` over `shared::latent_moe::run_latent_moe_layer`, parameterized
/// by an expert-run callback and combine callback so BOTH trunk blocks (3-stream wide residual
/// FP32 combine) and MTP layer 0 (single-residual `add_rmsnorm_extra`) share one coordinator path.
pub struct LocalLatentCoord<'r, 'a, FCombine> {
    pub cfg: &'r NemoChonkConfig,
    pub phase: &'r PhasePrograms<'a>,
    pub weights: &'r RankWeights<'a>,
    pub compact: CompactOverrides<'r, 'a>,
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
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        cfg: &'r NemoChonkConfig,
        phase: &'r PhasePrograms<'a>,
        weights: &'r RankWeights<'a>,
        compact: CompactOverrides<'r, 'a>,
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
        let shared_w = cfg.moe.expert_hidden_dim * cfg.moe.num_shared_experts;
        let st = carve_ffn_stage(ws, cfg, shared_w, rows)?;
        let shared_out = shared_out_override.unwrap_or(st[1]);
        let mut coord = Self {
            cfg,
            phase,
            weights,
            compact,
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
        ensure!(!self.is_mtp, "NemoChonk MTP routed experts stay on RTX GPU 0");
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
        unsafe {
            project_linear(
                self.phase,
                self.weights,
                self.compact,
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
            self.phase
                .clamped_relu2_shared
                .launch(self.rows, self.act, self.act, self.stream)?;
            project_linear(
                self.phase,
                self.weights,
                self.compact,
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
        unsafe { self.experts.land_spark(wave, self.latent_sum, self.stream) }
    }

    fn abort_spark(&mut self, _layer: usize, ticket: Self::SparkTicket) -> Result<()> {
        if let Some(wave) = ticket.into_inner() {
            self.experts.abort_spark(wave);
        }
        Ok(())
    }

    fn routed_expert_norm(&mut self, _layer: usize) -> Result<()> {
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

    /// Run one trunk block's mixer (`GDP` or `DSA Sparse MQA`), preserving pre-attention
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
        let d = self.cfg.dim;
        let sub = block.mixer_sublayer;
        let streams = self.wide_residual()?;
        let x = self.ws.rows("x", 0, self.rows, d, 2)?;
        let delta = self.ws.rows("delta", 0, self.rows, d, 2)?;
        let update = self.ws.rows("update", 0, self.rows, d, 2)?;
        let attn_conn = self.weights.attention_conn(sub)?;
        let attn_norm = self.weights.attention_norm(sub)?;

        // 1. Pre-mixer wide-residual read (+ simultaneous shortcut MoE pre-attention read!).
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

        // 2. Mixer forward into `delta`.
        match block.mixer {
            BlockMixer::Gdp => {
                let b = gdp.context("GDP block missing GdpBatch")?;
                let gw = self.weights.gdp(self.cfg, sub)?;
                let g = &self.cfg.gdp;
                let conv_w = g.conv_dim();
                let out_w = g.out_dim();
                let heads = g.n_qk_heads;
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
                let (mixed_qkv, gate, gdp_out, beta_logits, decay) =
                    (st[0], st[1], st[2], st[3], st[4]);
                let slots = self.ws.rows("gdp.slots", 0, self.rows, 1, 4)?;
                let seq_first = self.ws.rows("gdp.first", 0, self.rows, 1, 4)?;
                let compact = CompactOverrides::default();
                unsafe {
                    match gw.qkv {
                        GdpQkv::Fused(wqkv) => {
                            self.phase
                                .bf16(d, conv_w, NemoChonkProjectionOutput::Bf16)?
                                .launch(self.rows, x, wqkv, mixed_qkv, self.stream)?;
                        }
                        GdpQkv::Split { wq, wk, wv } => {
                            let (q_dim, k_dim, v_dim) = (g.q_dim(), g.k_dim(), g.v_dim());
                            if self.rows == 1 {
                                let q_out = view(mixed_qkv, 0, q_dim * 2)?;
                                let k_out = view(mixed_qkv, q_dim * 2, k_dim * 2)?;
                                let v_out = view(mixed_qkv, (q_dim + k_dim) * 2, v_dim * 2)?;
                                project_linear(self.phase, self.weights, compact, self.ws, 1, self.sm_count, wq, x, SLOT_X, q_out, false, self.stream)?;
                                project_linear(self.phase, self.weights, compact, self.ws, 1, self.sm_count, wk, x, SLOT_X, k_out, false, self.stream)?;
                                project_linear(self.phase, self.weights, compact, self.ws, 1, self.sm_count, wv, x, SLOT_X, v_out, false, self.stream)?;
                            } else {
                                // Leave scratch[0..256] disjoint for BlockFp8 256-byte scratch.
                                let scratch = self.ws.plane("scratch")?;
                                let dst_pitch = conv_w * 2;
                                for (proj, col_off, part_dim) in [
                                    (wq, 0usize, q_dim),
                                    (wk, q_dim, k_dim),
                                    (wv, q_dim + k_dim, v_dim),
                                ] {
                                    let part_pitch = part_dim * 2;
                                    let part_out = view(scratch, 256, self.rows * part_pitch)?;
                                    project_linear(self.phase, self.weights, compact, self.ws, self.rows, self.sm_count, proj, x, SLOT_X, part_out, false, self.stream)?;
                                    let dst_off = col_off * 2;
                                    let dst = view(mixed_qkv, dst_off, mixed_qkv.bytes - dst_off)?;
                                    self.library.copy_d2d_2d_async(
                                        dst,
                                        dst_pitch,
                                        part_out,
                                        part_pitch,
                                        part_pitch,
                                        self.rows,
                                        self.stream,
                                    )?;
                                }
                            }
                        }
                    }
                    project_linear(
                        self.phase,
                        self.weights,
                        compact,
                        self.ws,
                        self.rows,
                        self.sm_count,
                        gw.wo_gate,
                        x,
                        SLOT_X,
                        gate,
                        false,
                        self.stream,
                    )?;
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
                    project_linear(
                        self.phase,
                        self.weights,
                        compact,
                        self.ws,
                        self.rows,
                        self.sm_count,
                        gw.wo,
                        gdp_out,
                        SLOT_STAGE0,
                        delta,
                        false,
                        self.stream,
                    )?;
                }
            }
            BlockMixer::Dsa {
                has_indexer,
                indexer_source_block,
            } => {
                let b = dsa.context("DSA block missing DsaBatch")?;
                let dsa_w = self.weights.dsa(self.cfg, sub, has_indexer)?;
                unsafe {
                    run_dsa_attention(
                        self.cfg,
                        self.phase,
                        self.weights,
                        CompactOverrides::default(),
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
                        delta,
                        self.stream,
                    )?;
                }
            }
        }

        // 3. Post-mixer wide-residual write (in-place on `wide_residual`).
        unsafe {
            self.phase.wide_write.launch(
                WideResidualWriteBatch {
                    rows: self.rows,
                    max_forget: self.max_forget(),
                    streams,
                    update: delta,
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

    /// Run one trunk block's FFN (`None`, `Dense ClampedReLU2`, or `Shortcut LatentMoE`
    /// routed to either onboarded RTX experts or Spark W4A8 MXFP4 servers).
    ///
    /// # Safety
    /// All workspace, weight, and expert operands are valid on `self.stream`.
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
        let x = self.ws.rows("x", 0, self.rows, d, 2)?;
        let delta = self.ws.rows("delta", 0, self.rows, d, 2)?;

        match block.ffn {
            BlockFfn::None => Ok(()),
            BlockFfn::Dense { sublayer } => {
                let ffn_conn = self.weights.ffn_conn(sublayer)?;
                let ffn_norm = self.weights.ffn_norm(sublayer)?;
                let ClampedFfnWeights { w1, w2 } = self.weights.dense_ffn(self.cfg, sublayer)?;
                let st = carve_ffn_stage(self.ws, self.cfg, self.cfg.hidden_dim, self.rows)?;
                let act = st[0];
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
                        self.weights,
                        CompactOverrides::default(),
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
                    project_linear(
                        self.phase,
                        self.weights,
                        CompactOverrides::default(),
                        self.ws,
                        self.rows,
                        self.sm_count,
                        w2,
                        act,
                        SLOT_STAGE0,
                        delta,
                        false,
                        self.stream,
                    )?;
                    self.phase.wide_write.launch(
                        WideResidualWriteBatch {
                            rows: self.rows,
                            max_forget: self.max_forget(),
                            streams,
                            update: delta,
                            extra_update: None,
                            write_logit: ffn_conn.write_logit,
                            retention_logit: ffn_conn.retention_logit,
                            new_streams: streams,
                        },
                        self.stream,
                    )?;
                }
                Ok(())
            }
            BlockFfn::Moe { sublayer } => {
                let ffn_conn = self.weights.ffn_conn(sublayer)?;
                let ffn_norm = self.weights.ffn_norm(sublayer)?;
                let moe_w = self.weights.moe_core(self.cfg, sublayer)?;
                let routed_in = if self.cfg.moe.shortcut_moe_pos1 {
                    self.ws.rows("update", 0, self.rows, d, 2)?
                } else {
                    x
                };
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
                let max_forget = self.max_forget();
                let phase = self.phase;
                let stream = self.stream;
                let rows = self.rows;
                LocalLatentCoord::run(
                    self.cfg,
                    self.phase,
                    self.weights,
                    CompactOverrides::default(),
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
                    |routed_out, shared_out| {
                        // M0-GPU bisect invariant: FP32 `routed_out + shared_out` inside
                        // `wide_residual_write(has_extra_update=true)` -> single final BF16 cast!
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
                    },
                )
            }
        }
    }

    /// Split-phase prefill phase 1 (`PrefillHooks::send_experts`): run router + `down_proj` +
    /// `expert_input_quant` and dispatch a non-blocking latent Spark wave (`SparkIngress::Fp8K32`).
    ///
    /// When `shortcut_moe_pos1` is enabled, `routed_in` is already live in `ws.plane("update")`
    /// from `run_mixer`, so the RDMA wave departs immediately before `wide_read` / `shared_experts`.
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
        let d = self.cfg.dim;
        let moe = self.weights.moe_core(self.cfg, sublayer)?;
        let routed_in = if self.cfg.moe.shortcut_moe_pos1 {
            self.ws.rows("update", 0, self.rows, d, 2)?
        } else {
            let streams = self.wide_residual()?;
            let x = self.ws.rows("x", 0, self.rows, d, 2)?;
            let ffn_conn = self.weights.ffn_conn(sublayer)?;
            let ffn_norm = self.weights.ffn_norm(sublayer)?;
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
            x
        };
        let shared_w = self.cfg.moe.expert_hidden_dim * self.cfg.moe.num_shared_experts;
        let st = carve_ffn_stage(self.ws, self.cfg, shared_w, self.rows)?;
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

    /// Split-phase prefill phase 2 (`PrefillHooks::land_experts`): overlap `wide_read` +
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
            let streams = self.wide_residual()?;
            let x = self.ws.rows("x", 0, self.rows, d, 2)?;
            let delta = self.ws.rows("delta", 0, self.rows, d, 2)?;
            let ffn_conn = self.weights.ffn_conn(sublayer)?;
            let ffn_norm = self.weights.ffn_norm(sublayer)?;
            let moe = self.weights.moe_core(self.cfg, sublayer)?;
            let shared_w = self.cfg.moe.expert_hidden_dim * self.cfg.moe.num_shared_experts;
            let st = carve_ffn_stage(self.ws, self.cfg, shared_w, self.rows)?;
            let (act, shared_out, latent_sum) = (st[0], st[1], st[3]);

            // Overlap shared FFN with in-flight Spark wave.
            if self.cfg.moe.shortcut_moe_pos1 {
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
            }
            unsafe {
                project_linear(
                    self.phase,
                    self.weights,
                    CompactOverrides::default(),
                    self.ws,
                    self.rows,
                    self.sm_count,
                    moe.shared.w1,
                    x,
                    SLOT_X,
                    act,
                    false,
                    self.stream,
                )?;
                self.phase
                    .clamped_relu2_shared
                    .launch(self.rows, act, act, self.stream)?;
                project_linear(
                    self.phase,
                    self.weights,
                    CompactOverrides::default(),
                    self.ws,
                    self.rows,
                    self.sm_count,
                    moe.shared.w2,
                    act,
                    SLOT_STAGE0,
                    shared_out,
                    false,
                    self.stream,
                )?;
            }

            // Land Spark wave and FP32-reduce all rank partials into `latent_sum` (null residual).
            let wave = pending.take().expect("pending wave");
            unsafe { experts.land_spark(wave, latent_sum, self.stream)? };

            // Post-reduce latent RMSNorm -> up_proj -> FP32 wide-residual combine.
            let up = self.phase.bf16(
                self.cfg.moe.expert_latent_dim,
                d,
                NemoChonkProjectionOutput::Bf16,
            )?;
            unsafe {
                if self.cfg.moe.expert_latent_rms_norm {
                    self.phase.rmsnorm_latent.launch(
                        self.rows,
                        self.eps(),
                        latent_sum,
                        moe.latent_norm,
                        latent_sum,
                        self.stream,
                    )?;
                }
                up.launch(self.rows, latent_sum, moe.up_proj, delta, self.stream)?;
                self.phase.wide_write_extra.launch(
                    WideResidualWriteBatch {
                        rows: self.rows,
                        max_forget: self.max_forget(),
                        streams,
                        update: delta,
                        extra_update: Some(shared_out),
                        write_logit: ffn_conn.write_logit,
                        retention_logit: ffn_conn.retention_logit,
                        new_streams: streams,
                    },
                    self.stream,
                )?;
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
        unsafe {
            project_head(
                self.phase,
                self.weights,
                self.ws,
                count,
                self.weights.head()?,
                x_rows,
                logits,
                self.stream,
            )
        }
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
