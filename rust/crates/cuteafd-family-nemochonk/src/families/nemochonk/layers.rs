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
        begin_latent_routed, finish_latent_routed, run_latent_moe_layer, LatentCoordinator,
        LatentExpertRoute, LatentNormMode, LatentWaveKind, LatentWaveTicket,
    },
    prefill_pipeline::ReplyOrigins,
    prefix::view,
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_ffi::{
    dense_trellis::InputStep,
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

/// One contiguous sequence segment inside a packed prefill DSA step.
#[derive(Debug, Clone, Copy)]
pub struct DsaSegment {
    /// First row of this segment inside the unit workspace (`0..unit_rows`).
    pub first: usize,
    /// Number of rows in this segment (`1..=unit_rows`).
    pub rows: usize,
    /// 1D page table slice (`[table_width]` i32) for this segment.
    pub page_table: Buffer,
    /// Number of active pages (`end.div_ceil(PAGE_ROWS)`).
    pub table_width: usize,
}

/// Only constructed after validating the writer and reader against the typed pool.
#[derive(Clone, Copy)]
pub struct RowAttention<'s> {
    pool: Buffer,
    pages: usize,
    writer: &'s NemoChonkKvCacheWrite<'s>,
    reader: &'s NemoChonkSparseMqa<'s>,
}

#[derive(Clone, Copy)]
pub enum DsaKv<'s> {
    Rows(RowAttention<'s>),
    Bms(&'s super::bms::TargetDecode<'s>),
}

impl<'s> DsaKv<'s> {
    pub fn rows(
        kv: super::state::KvRows,
        writer: &'s NemoChonkKvCacheWrite<'s>,
        reader: &'s NemoChonkSparseMqa<'s>,
    ) -> Result<Self> {
        let pool = kv.operand(writer.layout.kv_format, Some(reader.layout.kv_format))?;
        Ok(Self::Rows(RowAttention { pool, pages: kv.pages(), writer, reader }))
    }
}

/// Per-layer DSA KV + FP8 indexer operands passed into `run_mixer` or MTP DSA.
#[derive(Clone, Copy)]
pub struct DsaBatch<'s> {
    pub kv: DsaKv<'s>,
    pub indexer_cache: Option<Buffer>,
    /// `1` for single-sequence prefill unit, `rows` for per-row independent decode/verify/MTP.
    pub table_batch: usize,
    pub table_width: usize,
    /// `0` for 1D prefill page table, `table_width` for 2D decode/verify/MTP page table.
    pub table_stride: usize,
    /// Per-sequence segments for packed prefill units; empty runs a single launch over all `rows`.
    pub segments: &'s [DsaSegment],
}

/// Fail-closed validation that packed DSA segments contiguously tile `0..rows`
/// with valid positive 1D page-table slices.
pub fn validate_dsa_segments(segments: &[DsaSegment], rows: usize) -> Result<()> {
    ensure!(!segments.is_empty(), "NemoChonk packed DSA segments must not be empty");
    let mut cursor = 0usize;
    for (idx, seg) in segments.iter().enumerate() {
        ensure!(
            seg.first == cursor && seg.rows > 0,
            "NemoChonk packed DSA segment {idx} ({:?}..+{}) does not continue from row {cursor}",
            seg.first,
            seg.rows
        );
        ensure!(
            seg.table_width > 0 && seg.page_table.bytes == seg.table_width * 4,
            "NemoChonk packed DSA segment {idx} page_table bytes {} != {} * 4",
            seg.page_table.bytes,
            seg.table_width
        );
        cursor = cursor
            .checked_add(seg.rows)
            .context("NemoChonk packed DSA segment rows overflow")?;
    }
    ensure!(
        cursor == rows,
        "NemoChonk packed DSA segments cover {cursor} rows != unit {rows}"
    );
    Ok(())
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

/// Encode the 5-slot `rotated_inputs` device pointer table for Ask #301 `fp8-compact`.
pub(super) fn rotated_inputs_bytes(
    ws: &Workspace<'_>,
    cfg: &NemoChonkConfig,
    idx_heads: usize,
    rows: usize,
) -> Result<[u8; 40]> {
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
    Ok(bytes)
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
    let bytes = rotated_inputs_bytes(ws, cfg, idx_heads, rows)?;
    // SAFETY: `rotated_inputs` (256 B >= 40 B, 8-byte aligned) was reserved on `stream`;
    // caller guarantees `ws` and `stream` belong to the current device and readers are stream-ordered.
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
    // SAFETY: caller upholds `project_linear_with_prev` buffer/stream invariants.
    unsafe {
        project_linear_with_prev(
            phase,
            weights,
            compact,
            ws,
            rows,
            sm_count,
            linear,
            input,
            input_slot,
            out,
            reuse_quantized_records,
            None,
            stream,
        )
    }
}

/// [`project_linear`] with an optional immediately preceding sibling projection over the exact
/// same `input` buffer so FITQ INT8 decode can pass [`InputStep::Reuse`] when both matrices
/// share identical stored input signs (`suh`) and input program without counter ownership.
///
/// # Safety
/// All operand buffers are live on `stream`'s device and retained until stream drain; if
/// `prev_same_input` is `Some(_)`, the caller guarantees the immediately preceding launch on
/// `stream` projected the exact same `input` buffer without overwriting the trellis scratch.
#[allow(clippy::too_many_arguments)]
unsafe fn project_linear_with_prev(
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
    prev_same_input: Option<LinearWeight>,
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
        LinearWeight::BlockFp8 { values, scales, k, n } => {
            let fp8 = compact
                .block_fp8
                .or(phase.block_fp8.as_ref())
                .context("BlockFp8 linear weight mounted without bound Fp8Projections")?;
            // SAFETY: caller guarantees live operand buffers on `stream`'s device; `ws.plane("scratch")`
            // holds at least 256 B of block-FP8 scratch ordered on `stream`.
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
            let step = match prev_same_input {
                Some(LinearWeight::Trellis { index: prev_idx, .. }) => {
                    let prev_w = weights.trellis_weight(prev_idx)?;
                    if trellis.can_reuse_input(prev_w, w, rows, decode) {
                        InputStep::Reuse
                    } else {
                        InputStep::Rotate
                    }
                }
                _ => InputStep::Rotate,
            };
            trellis.launch_body_from(w, rows, input, step, out, decode, stream)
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
            // SAFETY: `proj` matches `(k, n)` BF16->F32; caller guarantees live operand buffers on `stream`.
            unsafe { proj.launch(rows, input, weight, logits, stream)? };
            Ok(())
        }
        LinearWeight::BlockFp8 { values, scales, k, n } => {
            let fp8 = phase
                .block_fp8
                .as_ref()
                .context("BlockFp8 head mounted without bound Fp8Projections")?;
            // SAFETY: caller guarantees live operand buffers on `stream`; `ws.plane("scratch")` holds FP8 scratch.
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

/// Project `input -> out_f32` (`F32 [rows, n]`) for TP2 split-output projections
/// (`gdp.wo`, `dense_ffn.w2`, `shared_experts.w2`) so rank partials reduce in FP32 with a single
/// final BF16 narrow (or H128/svh trellis egress) under `original` (BF16), Ask #301 `fp8-compact`
/// (MXFP8), and compact/FITQ 2.0 dense trellis cores.
///
/// # Safety
/// All operand buffers are live on `stream`'s device and retained until stream drain.
#[allow(clippy::too_many_arguments)]
pub unsafe fn project_linear_f32(
    phase: &PhasePrograms<'_>,
    weights: &RankWeights<'_>,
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
        LinearWeight::Trellis { index, .. } => {
            let trellis = phase
                .trellis
                .as_deref()
                .context("Trellis K-split linear weight mounted without bound TrellisPrograms")?;
            let w = weights.trellis_weight(index)?;
            let decode = phase.mode == NemoChonkMqaMode::Decode;
            trellis.launch_body_core_f32(w, rows, input, out_f32, decode, stream)
        }
        LinearWeight::BlockFp8 { .. } => {
            bail!("NemoChonk TP2 FP32 partial projection is not yet implemented for BlockFp8 core")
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

/// Linear-aware TP2 F32 partial reduction: sums rank-0 and rank-1 F32 partials deterministically
/// into `ws.plane("sum")`, then runs ONE H128/`svh` egress into BF16 when `linear` is
/// `LinearWeight::Trellis` (K-split rotated partials), or a plain `f32_bf16_narrow` for BF16/MXFP8.
///
/// # Safety
/// All operand buffers are live, disjoint where required, and ordered on `stream`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn reduce_f32_to_bf16_for(
    phase: &PhasePrograms<'_>,
    weights: &RankWeights<'_>,
    ws: &Workspace<'_>,
    rank: usize,
    linear: LinearWeight,
    local_f32: Buffer,
    peer_f32: Buffer,
    out_bf16: Buffer,
    rows: usize,
    width: usize,
    stream: *mut c_void,
) -> Result<()> {
    let count = rows.checked_mul(width).context("TP2 reduction count overflow")?;
    match linear {
        LinearWeight::Trellis { index, .. } => {
            let (add, _) = phase
                .reduce
                .as_ref()
                .context("TP2 F32 partial reduction requires bound f32_add")?;
            let trellis = phase
                .trellis
                .as_deref()
                .context("TP2 trellis egress requires bound TrellisPrograms")?;
            let w = weights.trellis_weight(index)?;
            let f32_bytes = count.checked_mul(4).context("TP2 F32 partial extent overflow")?;
            let bf16_bytes = count.checked_mul(2).context("TP2 BF16 egress extent overflow")?;
            ensure!(
                local_f32.bytes >= f32_bytes
                    && peer_f32.bytes >= f32_bytes
                    && out_bf16.bytes >= bf16_bytes,
                "TP2 trellis F32 reduction buffer smaller than {count} elements"
            );
            let sum = view(ws.plane("sum")?, 0, f32_bytes)?;
            let (rank0, rank1) = if rank == 0 {
                (local_f32, peer_f32)
            } else {
                (peer_f32, local_f32)
            };
            // SAFETY: `local_f32`, `peer_f32`, `out_bf16`, and `sum` were bounds-checked above;
            // `add.launch` sums rotated partials in F32, then `launch_body_egress` applies H128/svh + BF16 narrow.
            unsafe {
                add.launch(rank0, rank1, sum, count, stream)?;
            }
            trellis.launch_body_egress(w, rows, sum, out_bf16, stream)
        }
        _ => {
            // SAFETY: caller upholds `reduce_f32_to_bf16` buffer/stream invariants.
            unsafe {
                reduce_f32_to_bf16(phase, ws, rank, local_f32, peer_f32, out_bf16, count, stream)
            }
        }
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
    weights: &RankWeights<'_>,
    compact: CompactOverrides<'_, '_>,
    ws: &Workspace<'_>,
    dsa_w: &DsaWeights,
    dsa_batch: DsaBatch<'_>,
    idx_heads: usize,
    index_norm_eps: f32,
    rows: usize,
    sm_count: usize,
    stream: *mut c_void,
) -> Result<()> {
    let DsaKv::Rows(RowAttention { pool: kv_cache, pages, writer: kv_write, .. }) = dsa_batch.kv
    else { bail!("MTP requires row KV") };
    let d = cfg.dim;
    let x = ws.rows("x", 0, rows, d, 2)?;
    let st = carve_dsa_stage(ws, cfg, idx_heads, rows)?;
    let (k, v, idx_k) = (st[1], st[2], st[7]);
    let slots = ws.rows("dsa.slots", 0, rows, 1, 8)?;
    // SAFETY: `x`, `slots`, and carved stage slices (`k`, `v`, `idx_k`) are disjoint bounds-checked
    // views in `ws`; caller guarantees `dsa_w` weights and `dsa_batch` caches are live on `stream`'s device.
    unsafe {
        project_linear_with_prev(phase, weights, compact, ws, rows, sm_count, dsa_w.wk, x, SLOT_X, k, false, None, stream)?;
        project_linear_with_prev(phase, weights, compact, ws, rows, sm_count, dsa_w.wv, x, SLOT_X, v, true, Some(dsa_w.wk), stream)?;
        kv_write.launch(
            KvCacheWriteBatch {
                rows,
                pool_pages: pages,
                scale_floor: 0.0,
                key: k,
                value: v,
                kv_cache,
                slot_mapping: slots,
            },
            stream,
        )?;
        if let Some(idx_w) = &dsa_w.indexer {
            let idx_cache = dsa_batch
                .indexer_cache
                .context("DSA block with indexer lacks indexer_cache")?;
            project_linear_with_prev(
                phase,
                weights,
                compact,
                ws,
                rows,
                sm_count,
                idx_w.wk,
                x,
                SLOT_X,
                idx_k,
                false,
                Some(dsa_w.wv),
                stream,
            )?;
            phase.index_k_write.launch(
                rows,
                pages,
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
    ws: &Workspace<'_>,
    dsa_w: &DsaWeights,
    dsa_batch: DsaBatch<'_>,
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
    let pages = match dsa_batch.kv {
        DsaKv::Rows(RowAttention { pages, .. }) => pages,
        DsaKv::Bms(target) => {
            target.check_workspace(ws, stream)?;
            validate_dsa_mode(phase.mode, dsa_batch, rows)?;
            ws.require_dsa_mapping(rows)?;
            ensure!(phase.mode != NemoChonkMqaMode::Decode || dsa_batch.table_stride == dsa_batch.table_width,
                "BMS requires dense decode tables");
            target.pages()
        }
    };
    let d = cfg.dim;
    let x = ws.rows("x", 0, rows, d, 2)?;
    let st = carve_dsa_stage(ws, cfg, idx_heads, rows)?;
    let (q, k, v, o, q_normed, idx_q, idx_q_fp8, idx_k, idx_w_bf16, idx_w_f32) = (
        st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7], st[8], st[9],
    );
    let slots = ws.rows("dsa.slots", 0, rows, 1, 8)?;
    let page_table = if dsa_batch.segments.is_empty() {
        Some(view(
            ws.plane("page_table")?,
            0,
            dsa_batch.table_batch * dsa_batch.table_width * 4,
        )?)
    } else {
        validate_dsa_segments(dsa_batch.segments, rows)?;
        None
    };
    let request_ids = ws.rows("request_ids", 0, rows, 1, 4)?;
    let seqlens = ws.rows("seqlens", 0, rows, 1, 4)?;
    let topk_indices = ws.rows("topk_indices", 0, rows, topk, 4)?;
    let scratch = ws.plane("scratch")?;

    // SAFETY: all stage views (`q..idx_w_f32`), `x`, `slots`, `page_table`, `request_ids`, `seqlens`,
    // `topk_indices`, and `scratch` are bounds-checked views of `ws`; `check_dsa_indexer_reuse` gates
    // `topk_indices` provenance fail-closed; caller guarantees weights, caches, and `out` live on `stream`.
    unsafe {
        // Q, K, V share input `x` (`SLOT_X`); under `fp8-compact` only `wq` runs `mxfp8_quant`,
        // and under FITQ INT8 decode `wk` and `wv` reuse `wq`'s rotated+quantized INT8 scratch.
        project_linear_with_prev(phase, weights, compact, ws, rows, sm_count, dsa_w.wq, x, SLOT_X, q, false, None, stream)?;
        project_linear_with_prev(phase, weights, compact, ws, rows, sm_count, dsa_w.wk, x, SLOT_X, k, true, Some(dsa_w.wq), stream)?;
        project_linear_with_prev(phase, weights, compact, ws, rows, sm_count, dsa_w.wv, x, SLOT_X, v, true, Some(dsa_w.wk), stream)?;
        if let DsaKv::Rows(RowAttention { pool: kv_cache, writer, .. }) = dsa_batch.kv {
            writer.launch(
                KvCacheWriteBatch {
                    rows,
                    pool_pages: pages,
                    scale_floor: 0.0,
                    key: k,
                    value: v,
                    kv_cache,
                    slot_mapping: slots,
                },
                stream,
            )?;
        }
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
            match idx_w.wk {
                LinearWeight::Bf16 { weight, .. } => {
                    phase.index_kw.launch(rows, x, [weight, idx_w.weights_proj], [idx_k, idx_w_bf16], stream)?;
                }
                idx_wk => {
                    project_linear(
                        phase,
                        weights,
                        compact,
                        ws,
                        rows,
                        sm_count,
                        idx_wk,
                        x,
                        SLOT_X,
                        idx_k,
                        false,
                        stream,
                    )?;
                    let weights_prog = phase.bf16(d, idx_heads, NemoChonkProjectionOutput::Bf16)?;
                    weights_prog.launch(rows, x, idx_w.weights_proj, idx_w_bf16, stream)?;
                }
            }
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
                pages,
                index_norm_eps,
                0.0,
                idx_k,
                idx_w.k_norm_w,
                idx_w.k_norm_b,
                idx_cache,
                slots,
                stream,
            )?;
            if dsa_batch.segments.is_empty() {
                phase.index_topk.launch(
                    IndexTopKBatch {
                        rows,
                        pool_pages: pages,
                        table_width: dsa_batch.table_width,
                        table_stride: dsa_batch.table_stride,
                        device_sm_count: Some(sm_count),
                        q_fp8: idx_q_fp8,
                        weights: idx_w_f32,
                        index_k_cache: idx_cache,
                        page_table: page_table.expect("singleton page_table"),
                        cache_lengths: seqlens,
                        output_indices: topk_indices,
                        scratch,
                    },
                    stream,
                )?;
            } else {
                let idx_q_row_bytes = idx_heads * cfg.dsa.head_dim;
                let idx_w_row_bytes = idx_heads * 4;
                for seg in dsa_batch.segments {
                    let seg_q_fp8 = view(
                        idx_q_fp8,
                        seg.first * idx_q_row_bytes,
                        seg.rows * idx_q_row_bytes,
                    )?;
                    let seg_w_f32 = view(
                        idx_w_f32,
                        seg.first * idx_w_row_bytes,
                        seg.rows * idx_w_row_bytes,
                    )?;
                    let seg_seqlens = ws.rows("seqlens", seg.first, seg.rows, 1, 4)?;
                    let seg_topk = ws.rows("topk_indices", seg.first, seg.rows, topk, 4)?;
                    phase.index_topk.launch(
                        IndexTopKBatch {
                            rows: seg.rows,
                            pool_pages: pages,
                            table_width: seg.table_width,
                            table_stride: 0,
                            device_sm_count: Some(sm_count),
                            q_fp8: seg_q_fp8,
                            weights: seg_w_f32,
                            index_k_cache: idx_cache,
                            page_table: seg.page_table,
                            cache_lengths: seg_seqlens,
                            output_indices: seg_topk,
                            scratch,
                        },
                        stream,
                    )?;
                }
            }
            if let Some(owner) = next_owner {
                ws.set_last_indexer_block(owner);
            }
        } else {
            check_dsa_indexer_reuse(ws.last_indexer_block(), block_idx, false, indexer_source_block)?;
        }
        // The BMS writer consumes the same projections only after index selection.
        // Its reader writes stage[3], consumed by the common output projection.
        match dsa_batch.kv {
            DsaKv::Bms(target) => {
                target.launch(ws, block_idx, rows, dsa_batch.table_width, dsa_batch.segments)?;
            }
            DsaKv::Rows(RowAttention { pool: kv_cache, reader: sparse_mqa, .. }) if dsa_batch.segments.is_empty() => {
                sparse_mqa.launch(
                    SparseMqaBatch {
                        rows,
                        num_cache_pages: pages,
                        table_batch: dsa_batch.table_batch,
                        table_width: dsa_batch.table_width,
                        topk_width: topk,
                        sm_scale: NemoChonkSparseMqa::default_sm_scale(),
                        query: q,
                        kv_cache,
                        block_table: page_table.expect("singleton page_table"),
                        request_ids,
                        topk_indices: Some(topk_indices),
                        cache_seqlens: seqlens,
                        output: o,
                        lse_out: None,
                        scratch,
                    },
                    stream,
                )?;
            }
            DsaKv::Rows(RowAttention { pool: kv_cache, reader: sparse_mqa, .. }) => {
                let q_row_bytes = cfg.n_heads * cfg.head_dim * 2;
                for seg in dsa_batch.segments {
                    let seg_q = view(q, seg.first * q_row_bytes, seg.rows * q_row_bytes)?;
                    let seg_o = view(o, seg.first * q_row_bytes, seg.rows * q_row_bytes)?;
                    let seg_request_ids = ws.rows("request_ids", seg.first, seg.rows, 1, 4)?;
                    let seg_topk = ws.rows("topk_indices", seg.first, seg.rows, topk, 4)?;
                    let seg_seqlens = ws.rows("seqlens", seg.first, seg.rows, 1, 4)?;
                    sparse_mqa.launch(
                        SparseMqaBatch {
                            rows: seg.rows,
                            num_cache_pages: pages,
                            table_batch: 1,
                            table_width: seg.table_width,
                            topk_width: topk,
                            sm_scale: NemoChonkSparseMqa::default_sm_scale(),
                            query: seg_q,
                            kv_cache,
                            block_table: seg.page_table,
                            request_ids: seg_request_ids,
                            topk_indices: Some(seg_topk),
                            cache_seqlens: seg_seqlens,
                            output: seg_o,
                            lse_out: None,
                            scratch,
                        },
                        stream,
                    )?;
                }
            }
        }
        project_linear(
            phase,
            weights,
            compact,
            ws,
            rows,
            sm_count,
            dsa_w.wo,
            o,
            SLOT_DSA_O,
            out,
            false,
            stream,
        )?;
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
    // Split prefill must retain the exact request-plane slot and packed reply origins.
    prefill: Option<(usize, Option<ReplyOrigins>)>,
    // Optional peer-abort hook published if a TP2 routed expert enqueue fails.
    peer_abort: Option<&'r mut dyn FnMut()>,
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
    /// Drive a complete layer or one phase of a split LatentMoE layer (route -> down_proj -> routed experts -> shared overlap ->
    /// latent norm -> up_proj -> `combine`) on `stream`.
    ///
    /// # Safety
    /// - `drive` must invoke only the shared driver for the matching sublayer. For a split
    ///   dispatch, the same slot and planes must remain reserved until finish or abort.
    ///   Each input must be populated before its consuming phase on the same stream.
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
    pub unsafe fn with_coord<T>(
        cfg: &'r NemoChonkConfig,
        phase: &'r PhasePrograms<'a>,
        clamped_relu2_shared: &'r NemoChonkClampedRelu2<'a>,
        shared_w: usize,
        weights: &'r RankWeights<'a>,
        compact: CompactOverrides<'r, 'a>,
        ws: &'r Workspace<'a>,
        moe: MoeCoreWeights,
        experts: &'r mut RoutedExperts<'a>,
        is_mtp: bool,
        kind: ExpertV2SourceKind,
        slot: Option<usize>,
        drive: impl FnOnce(&mut Self) -> Result<T>,
        routed_in: Buffer,
        shared_in: Buffer,
        routed_out: Buffer,
        shared_out_override: Option<Buffer>,
        rows: usize,
        sm_count: usize,
        stream: *mut c_void,
        combine: FCombine,
    ) -> Result<T> {
        // SAFETY: forwarded caller contract with no peer abort hook.
        unsafe {
            Self::with_coord_with_abort(
                cfg,
                phase,
                clamped_relu2_shared,
                shared_w,
                weights,
                compact,
                ws,
                moe,
                experts,
                is_mtp,
                kind,
                slot,
                None,
                drive,
                routed_in,
                shared_in,
                routed_out,
                shared_out_override,
                rows,
                sm_count,
                stream,
                combine,
            )
        }
    }

    /// Internal implementation of [`Self::with_coord`] that also threads an optional TP2 peer
    /// abort hook for routed expert enqueue errors.
    ///
    /// # Safety
    /// Inherits the full safety contract of [`Self::with_coord`]; if `peer_abort` is supplied, it
    /// must satisfy `RtxExpertLayer::enqueue`'s non-blocking abort publication contract.
    #[allow(clippy::too_many_arguments)]
    unsafe fn with_coord_with_abort<T>(
        cfg: &'r NemoChonkConfig,
        phase: &'r PhasePrograms<'a>,
        clamped_relu2_shared: &'r NemoChonkClampedRelu2<'a>,
        shared_w: usize,
        weights: &'r RankWeights<'a>,
        compact: CompactOverrides<'r, 'a>,
        ws: &'r Workspace<'a>,
        moe: MoeCoreWeights,
        experts: &'r mut RoutedExperts<'a>,
        is_mtp: bool,
        kind: ExpertV2SourceKind,
        slot: Option<usize>,
        peer_abort: Option<&'r mut dyn FnMut()>,
        drive: impl FnOnce(&mut Self) -> Result<T>,
        routed_in: Buffer,
        shared_in: Buffer,
        routed_out: Buffer,
        shared_out_override: Option<Buffer>,
        rows: usize,
        sm_count: usize,
        stream: *mut c_void,
        combine: FCombine,
    ) -> Result<T> {
        let st = carve_ffn_stage(ws, cfg, shared_w, rows)?;
        let shared_out = shared_out_override.unwrap_or(st[1]);
        let mut coord = Self {
            cfg,
            phase,
            clamped_relu2_shared,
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
            prefill: None,
            peer_abort,
            act: st[0],
            latent_down: st[2],
            latent_sum: st[3],
            router_logits: st[4],
            topk_ids: st[5],
            topk_weights: st[6],
            wire_quant: st[7],
        };
        drive(&mut coord)
    }
}

/// Launch MoE router gate + `routed_expert_down_proj` + router top-k selection on `stream`.
/// Uses the fused BF16 `route_down` pair kernel when `moe.down_proj` is BF16; when `moe.down_proj`
/// is quantized (e.g. FITQ 2.0 `plain8` / `fq6` on trunk or MTP), launches standalone BF16 F32
/// `gate` plus native `project_linear` on `routed_in`.
///
/// # Safety
/// All workspace, stage, and weight operands are disjoint and live on `stream`'s active device.
#[allow(clippy::too_many_arguments)]
unsafe fn launch_moe_route_and_down(
    cfg: &NemoChonkConfig,
    phase: &PhasePrograms<'_>,
    weights: &RankWeights<'_>,
    compact: CompactOverrides<'_, '_>,
    ws: &Workspace<'_>,
    moe: MoeCoreWeights,
    rows: usize,
    sm_count: usize,
    routed_in: Buffer,
    latent_down: Buffer,
    router_logits: Buffer,
    topk_ids: Buffer,
    topk_weights: Buffer,
    stream: *mut c_void,
) -> Result<()> {
    // SAFETY: caller guarantees all workspace, stage, and weight operands are disjoint and live
    // on `stream`'s active device through completion.
    unsafe {
        match moe.down_proj {
            LinearWeight::Bf16 { weight, .. } => {
                phase.route_down.launch(
                    rows,
                    ws.widen(routed_in, phase.route_down.pair.x_rows(rows), cfg.dim * 2)?,
                    [moe.gate, weight],
                    [router_logits, latent_down],
                    stream,
                )?;
            }
            LinearWeight::Mxfp8 { .. } => {
                bail!("NemoChonk routed_expert_down_proj does not support MXFP8 rotated_inputs slot");
            }
            down_proj => {
                let gate_prog = phase.bf16(
                    cfg.dim,
                    cfg.moe.num_experts,
                    NemoChonkProjectionOutput::F32,
                )?;
                gate_prog.launch(rows, routed_in, moe.gate, router_logits, stream)?;
                project_linear(
                    phase,
                    weights,
                    compact,
                    ws,
                    rows,
                    sm_count,
                    down_proj,
                    routed_in,
                    SLOT_X,
                    latent_down,
                    false,
                    stream,
                )?;
            }
        }
        phase.router.launch(
            rows,
            router_logits,
            moe.router_biases,
            topk_ids,
            topk_weights,
            stream,
        )?;
        Ok(())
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
        // SAFETY: `self.router_logits`, `self.latent_down`, `self.topk_ids`, and `self.topk_weights` are disjoint
        // bounds-checked views carved by `carve_ffn_stage`; `LocalLatentCoord::with_coord` guarantees
        // `self.routed_in`, `self.moe`, and `self.stream` are valid on the active device.
        unsafe {
            launch_moe_route_and_down(
                self.cfg,
                self.phase,
                self.weights,
                self.compact,
                self.ws,
                self.moe,
                self.rows,
                self.sm_count,
                self.routed_in,
                self.latent_down,
                self.router_logits,
                self.topk_ids,
                self.topk_weights,
                self.stream,
            )?;
        }
        Ok((self.topk_ids, self.topk_weights))
    }

    fn latent_down(&mut self, _layer: usize, _route: LatentExpertRoute) -> Result<Self::LatentInput> {
        Ok(self.latent_down)
    }

    fn dispatch_onboarded(
        &mut self,
        layer: usize,
        (ids, weights): Self::Routes,
        latent: Self::LatentInput,
    ) -> Result<()> {
        // SAFETY: `latent`, `ids`, `weights`, and `self.latent_sum` are disjoint views carved in
        // `LocalLatentCoord::with_coord` populated earlier on `self.stream`; `self.experts` owns weights on this device.
        unsafe {
            if self.is_mtp {
                self.experts
                    .run_mtp(self.rows, latent, ids, weights, self.latent_sum, self.stream)
            } else {
                self.experts
                    .run_trunk(self.phase.usage_phase(), layer, self.rows, latent, ids, weights, self.latent_sum, self.stream)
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
        // SAFETY: `latent`, `routes`, and `self.wire_quant` are disjoint views
        // in `self.ws` on `self.stream`'s device; `LocalLatentCoord::with_coord` retains `self.ws` through drain.
        let wave = unsafe {
            if let Some((slot, origins)) = self.prefill.take() {
                let mut noop = || {};
                let abort: &mut dyn FnMut() = match self.peer_abort.as_deref_mut() {
                    Some(abort) => abort,
                    None => &mut noop,
                };
                self.experts.send_spark_prefill(
                    &self.phase.expert_input_quant,
                    self.sm_count,
                    layer,
                    slot,
                    self.rows,
                    latent,
                    routes,
                    self.wire_quant,
                    origins,
                    self.stream,
                    abort,
                )?
            } else {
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
                    self.stream,
                )?
            }
        };
        Ok(RefCell::new(Some(wave)))
    }

    fn prepare_shared(&mut self, _layer: usize, _has_routed: bool) -> Result<()> {
        // SAFETY: `self.act` (at `SLOT_STAGE0`) is a disjoint carved staging view of `self.ws`,
        // `self.shared_in` (`SLOT_X`) and `self.shared_out` are live on `self.stream`'s device per
        // `LocalLatentCoord::with_coord`, and `self.moe.shared` weights live on the same device.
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
            self.clamped_relu2_shared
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
        // SAFETY: `self.latent_sum` was populated earlier on `self.stream`, `self.moe.up_proj` is
        // resident, and `LocalLatentCoord::with_coord` guarantees `self.routed_out` is live on `self.stream`'s device.
        unsafe {
            project_linear(
                self.phase,
                self.weights,
                self.compact,
                self.ws,
                self.rows,
                self.sm_count,
                self.moe.up_proj,
                self.latent_sum,
                SLOT_STAGE0,
                self.routed_out,
                false,
                self.stream,
            )
        }
    }

    fn combine_routed_and_shared(&mut self, _layer: usize) -> Result<()> {
        (self.combine)(self.routed_out, self.shared_out)
    }

    fn finalize_shared_only(&mut self, _layer: usize) -> Result<()> {
        bail!("NemoChonk MoE block requires routed experts")
    }
}

/// Covers device selection and fallible coordinator setup before the shared finish guard
/// takes ownership of a split prefill wave.
pub(super) struct PendingSpark<'r, 'a> {
    pub experts: &'r mut RoutedExperts<'a>,
    pub wave: Option<SparkWave>,
}

impl Drop for PendingSpark<'_, '_> {
    fn drop(&mut self) {
        if let Some(wave) = self.wave.take() {
            self.experts.abort_spark(wave);
        }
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
        let gw = self.weights.gdp(self.cfg, sub)?;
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
        let compact = CompactOverrides::default();
        // SAFETY: `x`, `slots`, `seq_first`, and carved stage planes (`mixed_qkv..decay`) are
        // disjoint bounds-checked views of `self.ws`; caller guarantees `gw`, GDP state `b`, and
        // `out` live on `self.stream`'s device and outlive queued work.
        unsafe {
            let mut gate_done = false;
            match gw.qkv {
                GdpQkv::Fused(wqkv) => {
                    self.phase
                        .bf16(d, conv_w, NemoChonkProjectionOutput::Bf16)?
                        .launch(self.rows, x, wqkv, mixed_qkv, self.stream)?;
                }
                GdpQkv::Split { wq, wk, wv } => {
                    let (q_dim, k_dim, v_dim) = (g.q_dim() / ranks, g.k_dim() / ranks, g.v_dim() / ranks);
                    let stacked = match (self.phase.mode, self.phase.trellis.as_deref(), wq, wk, wv, gw.wo_gate) {
                        (
                            NemoChonkMqaMode::Decode,
                            Some(trellis),
                            LinearWeight::Trellis { index: iq, .. },
                            LinearWeight::Trellis { index: ik, .. },
                            LinearWeight::Trellis { index: iv, .. },
                            LinearWeight::Trellis { index: ig, .. },
                        ) if trellis.has_gdp_stack() => {
                            let matrices = [
                                self.weights.trellis_weight(iq)?,
                                self.weights.trellis_weight(ik)?,
                                self.weights.trellis_weight(iv)?,
                                self.weights.trellis_weight(ig)?,
                            ];
                            let total_w = conv_w + out_w;
                            if self.rows == 1
                                && (mixed_qkv.ptr as usize).checked_add(conv_w * 2) == Some(gate.ptr as usize)
                            {
                                // `conv_w * 2` is an exact multiple of 256 B across all NemoChonk
                                // TP1/TP2 geometries, so `ws.stage(1, ...)` places `gate` right
                                // after `mixed_qkv`: zero-copy 4-matrix stacked INT8 decode!
                                let joined = view(self.ws.plane("stage")?, 0, total_w * 2)?;
                                ensure!(
                                    joined.ptr == mixed_qkv.ptr,
                                    "GDP mixed_qkv stage[0] does not start at stage offset 0"
                                );
                                trellis.launch_gdp_qkvg_stack(
                                    matrices,
                                    1,
                                    x,
                                    joined,
                                    self.stream,
                                )?
                            } else {
                                let total_pitch = total_w * 2;
                                let needed = self
                                    .rows
                                    .checked_mul(total_pitch)
                                    .context("GDP stacked output extent overflow")?;
                                let scratch = self.ws.plane("scratch")?;
                                ensure!(
                                    scratch.bytes >= needed,
                                    "GDP stacked output ({needed} B for {} rows) exceeds workspace scratch ({} B)",
                                    self.rows,
                                    scratch.bytes
                                );
                                let stacked_out = view(scratch, 0, needed)?;
                                let ran = trellis.launch_gdp_qkvg_stack(
                                    matrices,
                                    self.rows,
                                    x,
                                    stacked_out,
                                    self.stream,
                                )?;
                                if ran {
                                    let qkv_pitch = conv_w * 2;
                                    let gate_pitch = out_w * 2;
                                    self.library.copy_d2d_2d_async(
                                        mixed_qkv,
                                        qkv_pitch,
                                        stacked_out,
                                        total_pitch,
                                        qkv_pitch,
                                        self.rows,
                                        self.stream,
                                    )?;
                                    let gate_src = view(
                                        stacked_out,
                                        qkv_pitch,
                                        stacked_out.bytes - qkv_pitch,
                                    )?;
                                    self.library.copy_d2d_2d_async(
                                        gate,
                                        gate_pitch,
                                        gate_src,
                                        total_pitch,
                                        gate_pitch,
                                        self.rows,
                                        self.stream,
                                    )?;
                                }
                                ran
                            }
                        }
                        _ => false,
                    };
                    if stacked {
                        gate_done = true;
                    } else if self.rows == 1 {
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
            if !gate_done {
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
            }
            self.phase.gdp_scalars.launch(
                self.rows,
                x,
                [gw.w_decay, gw.w_beta],
                [decay, beta_logits],
                self.stream,
            )?;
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
            if f32_out {
                project_linear_f32(
                    self.phase,
                    self.weights,
                    self.ws,
                    self.rows,
                    self.sm_count,
                    gw.wo,
                    gdp_out,
                    SLOT_STAGE0,
                    out,
                    false,
                    self.stream,
                )?;
            } else {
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
                    out,
                    false,
                    self.stream,
                )?;
            }
        }
        Ok(())
    }

    /// Execute one whole-layer DSA Sparse MQA + FP8 Indexer mixer body from `x` into `out` (`BF16 [rows, D]`).
    ///
    /// # Safety
    /// All workspace, weight, and DSA cache operands are live on `self.stream`.
    pub unsafe fn run_dsa_body(&self, block_idx: usize, b: DsaBatch<'_>, out: Buffer) -> Result<()> {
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
                self.weights,
                CompactOverrides::default(),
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

    /// Finish one trunk block's mixer (`GDP` or `DSA Sparse MQA`) on 1 GPU, preserving pre-attention
    /// `shortcut_in` inside `ws.plane("update")` when the block has `shortcut_moe_pos1`.
    ///
    /// # Safety
    /// All workspace, weight, state, and cache operands are valid on `self.stream`.
    /// `wide_read_mixer` has populated `x` on this stream.
    pub unsafe fn finish_mixer(
        &self,
        block_idx: usize,
        gdp: Option<GdpBatch>,
        dsa: Option<DsaBatch<'_>>,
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
            if f32_out {
                project_linear_f32(
                    self.phase,
                    self.weights,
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
                    self.weights,
                    CompactOverrides::default(),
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
                self.weights,
                CompactOverrides::default(),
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
                    self.weights,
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
                    self.weights,
                    CompactOverrides::default(),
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
        let moe = self.weights.moe_core(self.cfg, sublayer)?;
        let st = carve_ffn_stage(self.ws, self.cfg, self.ffn_act_width(false)?, self.rows)?;
        let (latent_down, router_logits, topk_ids, topk_weights, wire_quant) =
            (st[2], st[4], st[5], st[6], st[7]);
        // SAFETY: `latent_down`, `router_logits`, `topk_ids`, and `topk_weights` are disjoint
        // bounds-checked stage views of `self.ws`; caller guarantees `routed_in`, `moe`, and `self.stream` are live.
        unsafe {
            launch_moe_route_and_down(
                self.cfg,
                self.phase,
                self.weights,
                CompactOverrides::default(),
                self.ws,
                moe,
                self.rows,
                self.sm_count,
                routed_in,
                latent_down,
                router_logits,
                topk_ids,
                topk_weights,
                self.stream,
            )?;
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
        // SAFETY: caller guarantees `latent`, `moe.up_proj`, `routed_out`, and `self.stream` are
        // live, appropriately sized buffers on the current device.
        unsafe {
            project_linear(
                self.phase,
                self.weights,
                CompactOverrides::default(),
                self.ws,
                self.rows,
                self.sm_count,
                moe.up_proj,
                latent,
                SLOT_STAGE0,
                routed_out,
                false,
                self.stream,
            )
        }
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
        match block.ffn {
            BlockFfn::None => Ok(()),
            BlockFfn::Dense { .. } => {
                let delta = self.ws.rows("delta", 0, self.rows, self.cfg.dim, 2)?;
                // SAFETY: the caller retains the disjoint delta and residual planes on this stream.
                unsafe {
                    self.run_dense_body(block_idx, delta, false)?;
                    self.wide_write_ffn(block_idx, delta, None)
                }
            }
            BlockFfn::Moe { sublayer } => {
                // SAFETY: the caller retains the unit workspace and weights through completion.
                unsafe {
                    self.run_moe_wide_read(sublayer)?;
                    self.with_trunk(block_idx, sublayer, kind, slot, experts, None, |coord| {
                        run_latent_moe_layer(coord, sublayer, |_| Ok(()))
                    })
                }
            }
        }
    }

    /// Bind one unit's disjoint workspace views for either a full layer or a split phase.
    ///
    /// # Safety
    /// The caller must satisfy `run_ffn`'s lifetime and ordering contract across both phases,
    /// and populate the shared input before finish (after dispatch for shortcut prefill).
    #[allow(clippy::too_many_arguments)]
    unsafe fn with_trunk<T>(
        &self,
        block_idx: usize,
        sublayer: usize,
        kind: ExpertV2SourceKind,
        slot: Option<usize>,
        experts: &mut RoutedExperts<'a>,
        mut peer_abort: Option<&mut dyn FnMut()>,
        drive: impl FnOnce(&mut LocalLatentCoord<'_, 'a, &mut dyn FnMut(Buffer, Buffer) -> Result<()>>) -> Result<T>,
    ) -> Result<T> {
        let x = self.ws.rows("x", 0, self.rows, self.cfg.dim, 2)?;
        let routed_in = if self.cfg.moe.shortcut_moe_pos1 {
            self.ws.rows("update", 0, self.rows, self.cfg.dim, 2)?
        } else {
            x
        };
        let delta = self.ws.rows("delta", 0, self.rows, self.cfg.dim, 2)?;
        let mut combine = |routed, shared| {
            // SAFETY: the shared driver populated distinct delta and stage[1] views on this
            // stream. The FP32 wide write combines them with a single final BF16 cast.
            unsafe { self.wide_write_ffn(block_idx, routed, Some(shared)) }
        };
        let mut forward_abort = || {
            if let Some(abort) = peer_abort.as_deref_mut() {
                abort();
            }
        };
        let peer_abort_ref: Option<&mut dyn FnMut()> = Some(&mut forward_abort);
        // SAFETY: update (or read-only alias of x), x (SLOT_X), and delta are named planes
        // disjoint from stage, scratch and rotated_inputs. Caller retains the slot, weights
        // and experts on this stream through both phases and orders the wide reads.
        unsafe {
            LocalLatentCoord::with_coord_with_abort(
                self.cfg, self.phase, &self.phase.clamped_relu2_shared, self.ffn_act_width(false)?,
                self.weights, CompactOverrides::default(), self.ws,
                self.weights.moe_core(self.cfg, sublayer)?, experts, false, kind, slot, peer_abort_ref, drive,
                routed_in, x, delta, None, self.rows, self.sm_count, self.stream,
                &mut combine as &mut dyn FnMut(Buffer, Buffer) -> Result<()>,
            )
        }
    }

    /// Split-phase prefill phase 1 on 1 GPU or rank 0 of TP2:
    /// run router + `down_proj` + `expert_input_quant` and dispatch a non-blocking latent Spark
    /// wave (`SparkIngress::Fp8K32`).
    ///
    /// When `shortcut_moe_pos1` is enabled, `routed_in` is already live in `ws.plane("update")`
    /// from `wide_read_mixer`. Dispatch reads only that input, leaving `x` for the mixer.
    /// Routes and any staged payload copy out on this stream before the mixer reuses stage.
    /// An in-place payload lives in the slot's separate request plane through landing.
    ///
    /// # Safety
    /// All workspace, weight, and Spark exchange operands are valid on `self.stream`.
    pub unsafe fn send_spark_ffn(
        &self,
        block_idx: usize,
        slot: usize,
        origins: Option<ReplyOrigins>,
        experts: &mut RoutedExperts<'a>,
        peer_abort: &mut dyn FnMut(),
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
        // SAFETY: the caller retains this slot through landing. Shortcut input is already
        // in update; without a shortcut both branches consume the same wide read of x.
        unsafe {
            if !self.cfg.moe.shortcut_moe_pos1 {
                self.run_moe_wide_read(sublayer)?;
            }
            self.with_trunk(
                block_idx, sublayer, ExpertV2SourceKind::Prefill, Some(slot), experts, Some(peer_abort),
                |coord| {
                    coord.prefill = Some((slot, origins));
                    match begin_latent_routed(coord, sublayer)?.kind {
                        LatentWaveKind::Spark(ticket) => ticket.into_inner().context("empty Spark ticket"),
                        _ => bail!("NemoChonk split prefill requires a Spark wave"),
                    }
                },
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
    pub(super) unsafe fn land_spark_ffn(
        &self,
        block_idx: usize,
        pending: &mut PendingSpark<'_, 'a>,
    ) -> Result<()> {
        let block = self.cfg.blocks.get(block_idx).context("missing Spark prefill block")?;
        let BlockFfn::Moe { sublayer } = block.ffn else {
            bail!("NemoChonk land_spark_ffn called on non-MoE block {block_idx}");
        };
        let wave = pending.wave.as_ref().context("missing Spark prefill wave")?;
        ensure!(
            wave.layer == sublayer && wave.rows == self.rows,
            "NemoChonk land_spark_ffn wave (sublayer={}, rows={}) differs from block {block_idx} (sublayer={}, rows={})",
            wave.layer, wave.rows, sublayer, self.rows
        );
        // SAFETY: the caller reserved the same workspace and stream as dispatch. The
        // shortcut wide read writes only x, independent of the in-flight routed wave.
        unsafe {
            if self.cfg.moe.shortcut_moe_pos1 {
                self.run_moe_wide_read(sublayer)?;
            }
            self.with_trunk(
                block_idx, sublayer, ExpertV2SourceKind::Prefill, wave.slot, pending.experts, None,
                |coord| {
                    let wave = pending.wave.take().expect("checked Spark prefill wave");
                    let ticket = LatentWaveTicket {
                        layer: wave.layer,
                        kind: LatentWaveKind::Spark(RefCell::new(Some(wave))),
                    };
                    finish_latent_routed(coord, sublayer, ticket)
                },
            )
        }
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
        // SAFETY: caller guarantees `x_rows`, head weights, and `logits` are live, appropriately
        // sized buffers on `self.stream`'s device retained through completion.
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
pub fn validate_dsa_mode(mode: NemoChonkMqaMode, batch: DsaBatch<'_>, rows: usize) -> Result<()> {
    match mode {
        NemoChonkMqaMode::Prefill => {
            if batch.segments.is_empty() {
                ensure!(
                    batch.table_batch == 1 && batch.table_stride == 0 && batch.table_width > 0,
                    "NemoChonk prefill DSA requires 1D page table (table_batch=1, table_stride=0)"
                );
            } else {
                validate_dsa_segments(batch.segments, rows)?;
            }
        }
        NemoChonkMqaMode::Decode => {
            ensure!(
                batch.segments.is_empty()
                    && batch.table_batch == rows
                    && batch.table_stride >= batch.table_width,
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

    #[test]
    fn packed_dsa_segments_validate_contiguous_coverage_and_table_bytes() -> Result<()> {
        let buf = |entries: usize| Buffer {
            ptr: 0x1000 as *mut _,
            bytes: entries * 4,
            device_id: 0,
            flags: 0,
        };
        let valid = [
            DsaSegment { first: 0, rows: 37, page_table: buf(1), table_width: 1 },
            DsaSegment { first: 37, rows: 2200, page_table: buf(35), table_width: 35 },
            DsaSegment { first: 2237, rows: 1, page_table: buf(9), table_width: 9 },
        ];
        validate_dsa_segments(&valid, 2238)?;
        assert!(validate_dsa_segments(&[], 10).is_err());
        assert!(validate_dsa_segments(&valid, 2237).is_err());
        let mut gap = valid;
        gap[1].first = 38;
        assert!(validate_dsa_segments(&gap, 2238).is_err());
        let mut bad_bytes = valid;
        bad_bytes[1].page_table.bytes = 34 * 4;
        assert!(validate_dsa_segments(&bad_bytes, 2238).is_err());
        Ok(())
    }
}
