//! Composable native target operations. The projections and collectives belong
//! to the eventual rank executor; these calls preserve the E2 operand order.
use super::programs::{rank_contracts};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{programs::{BoundProgram, Programs, Scalar, VocabularyHead, HeadMode,
    VOCABULARY_HEAD_WORKSPACE}, CuteafdDeviceBuffer as Buffer};
use crate::shared::memory::{device::{Allocation, Device, Stream}, Tag};
use std::collections::BTreeMap;

pub(crate) struct NativeTarget<'a> {
    programs: BTreeMap<&'static str, BoundProgram<'a>>,
    capacity: usize,
    heads: usize,
    context: usize,
}

impl<'a> NativeTarget<'a> {
    pub fn load(programs: &Programs<'a>, tp: usize, rows: usize, context: usize) -> Result<Self> {
        let contracts = rank_contracts(tp)?;
        // Preflight all names before loading any device module.
        for c in &contracts {
            c.validate(programs.spec(c.name)?, if c.name == "ernie55f_phase_target" { context } else { rows })?;
        }
        let mut loaded = BTreeMap::new();
        for c in contracts {
            loaded.insert(c.name, c.load(programs, if c.name == "ernie55f_phase_target" { context } else { rows })?);
        }
        Ok(Self { programs: loaded, capacity: rows, heads: 64 / tp, context })
    }

    pub fn context(&self) -> usize { self.context }

    fn get(&self, name: &str) -> Result<&BoundProgram<'a>> {
        self.programs.get(name).with_context(|| format!("ERNIE rank has no {name} program"))
    }

    /// # Safety
    /// The output is a retained F32 [context,64] target YaRN phase table.
    pub unsafe fn phase(&self, phase: Buffer, stream: &Stream<'_>) -> Result<()> {
        ensure!(phase.bytes >= self.context * 64 * 4, "ERNIE phase table extent");
        // SAFETY: caller retains the documented phase table.
        unsafe { self.get("ernie55f_phase_target")?.launch(&[phase.ptr],
            &[Scalar::I32(i32::try_from(self.context)?)], stream.raw) }
    }

    /// # Safety
    /// Operands are the E2 mHC-pre views in its ABI order, including F32
    /// mixing logits and scratch: residual, fn, scale, base, norm, post,
    /// comb, y, scratch.
    pub unsafe fn mhc_pre(&self, operands: [Buffer; 9], rows: usize, stream: &Stream<'_>) -> Result<()> {
        ensure!(rows > 0 && rows <= self.capacity, "ERNIE mHC extent");
        // SAFETY: caller retains the documented E2 operands.
        unsafe { self.get("ernie55f_mhc_pre")?.launch(&operands.map(|b| b.ptr),
            &[Scalar::I32(i32::try_from(rows)?)], stream.raw) }
    }

    /// # Safety
    /// E2 mHC-post views: x, residual, prev_post, prev_comb, out.
    pub unsafe fn mhc_post(&self, operands: [Buffer; 5], rows: usize, stream: &Stream<'_>) -> Result<()> {
        ensure!(rows > 0 && rows <= self.capacity, "ERNIE mHC extent");
        // SAFETY: caller retains the documented E2 operands.
        unsafe { self.get("ernie55f_mhc_post")?.launch(&operands.map(|b| b.ptr),
            &[Scalar::I32(i32::try_from(rows)?)], stream.raw) }
    }

    /// F32 router: selection bias is used for IDs only; gather uncorrected
    /// scores, renormalize, then apply each selected expert's learned scale.
    ///
    /// # Safety
    /// E2 buffers: x, w0, w1, bias, scale, ids, weights, scratch.
    pub unsafe fn router(&self, operands: [Buffer; 8], rows: usize, stream: &Stream<'_>) -> Result<()> {
        ensure!(rows > 0 && rows <= self.capacity, "ERNIE router extent");
        // SAFETY: caller retains the documented E2 operands.
        unsafe { self.get("ernie55f_router")?.launch(&operands.map(|b| b.ptr),
            &[Scalar::I32(i32::try_from(rows)?)], stream.raw) }
    }

    /// Produce FP32 [rows,16,512] HCA or [rows,16,256] MLA partials.
    /// On TP2 HCA these must be reduced across ranks before apply; whole
    /// owned MLA requires no collective.
    ///
    /// # Safety
    /// o, u and z are the live E2 operand views of this rank.
    pub unsafe fn vha_partial(&self, mla: bool, o: Buffer, u: Buffer, z: Buffer,
        rows: usize, stream: &Stream<'_>) -> Result<()> {
        ensure!(rows > 0 && rows <= self.capacity, "ERNIE VHA extent");
        let (heads, dim) = if mla { (64, 256) } else { (self.heads, 512) };
        // SAFETY: caller retains the documented E2 operands.
        unsafe { self.get(&format!("ernie55f_vha_partial_{heads}_{dim}"))?.launch(
            &[o.ptr, u.ptr, z.ptr], &[Scalar::I32(i32::try_from(rows)?)], stream.raw) }
    }

    /// Apply VHA to a whole-owned MLA output (no inverse RoPE).
    ///
    /// # Safety
    /// o, v, z and out are live E2 operand views.
    pub unsafe fn mla_vha_apply(&self, operands: [Buffer; 4], rows: usize, stream: &Stream<'_>) -> Result<()> {
        ensure!(rows > 0 && rows <= self.capacity, "ERNIE MLA VHA extent");
        // SAFETY: caller retains the documented E2 operands.
        unsafe { self.get("ernie55f_vha_apply_64_256")?.launch(&operands.map(|b| b.ptr),
            &[Scalar::I32(i32::try_from(rows)?)], stream.raw) }
    }

    /// Apply HCA VHA and inverse target YaRN in one native program.
    ///
    /// # Safety
    /// o, v, z, positions, phase, out are live E2 operand views; z holds
    /// the *complete* low-rank sum, not a rank-local partial on TP2.
    pub unsafe fn hca_vha_apply(&self, operands: [Buffer; 6], rows: usize, stream: &Stream<'_>) -> Result<()> {
        ensure!(rows > 0 && rows <= self.capacity, "ERNIE HCA VHA extent");
        // SAFETY: caller retains the documented E2 operands.
        unsafe { self.get(&format!("ernie55f_vha_apply_{}_512", self.heads))?.launch(
            &operands.map(|b| b.ptr), &[Scalar::I32(i32::try_from(rows)?)], stream.raw) }
    }

    /// # Safety
    /// z, logits, out are live BF16 operands at the rank's output-projection width.
    pub unsafe fn output_gate(&self, mla: bool, operands: [Buffer; 3], rows: usize,
        stream: &Stream<'_>) -> Result<()> {
        ensure!(rows > 0 && rows <= self.capacity, "ERNIE gate extent");
        let width = if mla { 16384 } else { 8192 * self.heads / 64 };
        // SAFETY: caller retains the documented E2 operands.
        unsafe { self.get(&format!("ernie55f_gate{width}"))?.launch(&operands.map(|b| b.ptr),
            &[Scalar::I32(i32::try_from(rows)?)], stream.raw) }
    }

    /// Enqueue one projected HCA unit. Phase is target YaRN; q is already
    /// normalized/rotated. The two pending planes are consumed before commit.
    /// Caller copies the staged SWA records into the persistent ring afterwards.
    ///
    /// # Safety
    /// All buffers are admitted device owners or valid views on the stream's
    /// device, and remain live through drain. Uploaded row metadata corresponds
    /// to the same contiguous spans and committed frontier as these projections.
    pub unsafe fn hca(&self, b: HcaOperands, rows: usize, table_stride: usize, stream: &Stream<'_>) -> Result<()> {
        ensure!(rows > 0 && rows <= self.capacity && table_stride > 0, "ERNIE HCA launch extent");
        let count = Scalar::I32(i32::try_from(rows)?);
        let stride = Scalar::I32(i32::try_from(table_stride)?);
        let attn = self.get(&format!("ernie55f_hca{}", self.heads))?;
        // SAFETY: buffers, extents and reader lifetimes are the caller's contract.
        unsafe {
            self.get("ernie55f_swa")?.launch(&[b.swa_projection.ptr, b.swa_norm.ptr, b.phase.ptr,
                b.positions.ptr, b.swa_write_slots.ptr, b.swa_cache.ptr], &[count], stream.raw)?;
            self.get("ernie55f_pool")?.launch(&[b.compress_kv.ptr, b.compress_gate.ptr, b.ape.ptr,
                b.compress_norm.ptr, b.phase.ptr, b.meta.ptr, b.pending_kv.ptr, b.pending_score.ptr,
                b.compressed_cache.ptr], &[count], stream.raw)?;
            attn.launch(&[b.query.ptr, b.positions.ptr, b.sequence_ids.ptr, b.compressed_pages.ptr,
                b.compressed_cache.ptr, b.swa_read_slots.ptr, b.swa_cache.ptr, b.sink.ptr, b.out.ptr,
                b.lse.ptr], &[count, stride], stream.raw)?;
            self.get("ernie55f_commit")?.launch(&[b.compress_kv.ptr, b.compress_gate.ptr, b.ape.ptr,
                b.meta.ptr, b.pending_kv.ptr, b.pending_score.ptr], &[count], stream.raw)?;
        }
        Ok(())
    }

    /// mHC head collapse plus model RMSNorm, before the F32 vocabulary head.
    ///
    /// # Safety
    /// Buffers are live, admitted device views of the E2 operand shapes.
    pub unsafe fn head_features(&self, operands: [Buffer; 7], rows: usize, stream: &Stream<'_>) -> Result<()> {
        ensure!(rows > 0 && rows <= self.capacity, "ERNIE head extent");
        // SAFETY: caller owns the E2 operands until the stream drains.
        unsafe { self.get("ernie55f_mhc_head")?.launch(&operands.map(|b| b.ptr),
            &[Scalar::I32(i32::try_from(rows)?)], stream.raw) }
    }

    /// Full-vocabulary F32 transform, after gathering TP2 logit shards.
    ///
    /// # Safety
    /// Buffers are live, admitted device views of the E2 operand shapes.
    pub unsafe fn multimax(&self, logits: Buffer, ranges: Buffer, ts: Buffer, out: Buffer,
        rows: usize, stream: &Stream<'_>) -> Result<()> {
        ensure!(rows > 0 && rows <= self.capacity, "ERNIE multimax extent");
        // SAFETY: full [rows,201216] F32 logits, four BF16 range and slope entries.
        unsafe { self.get("ernie55f_multimax")?.launch(&[logits.ptr, ranges.ptr, ts.ptr, out.ptr],
            &[Scalar::I32(i32::try_from(rows)?)], stream.raw) }
    }
}

pub(crate) struct HcaOperands {
    pub swa_projection: Buffer,
    pub swa_norm: Buffer,
    pub phase: Buffer,
    pub positions: Buffer,
    pub swa_write_slots: Buffer,
    pub swa_cache: Buffer,
    pub compress_kv: Buffer,
    pub compress_gate: Buffer,
    pub ape: Buffer,
    pub compress_norm: Buffer,
    pub meta: Buffer,
    pub pending_kv: Buffer,
    pub pending_score: Buffer,
    pub compressed_cache: Buffer,
    pub query: Buffer,
    pub sequence_ids: Buffer,
    pub compressed_pages: Buffer,
    pub swa_read_slots: Buffer,
    pub sink: Buffer,
    pub out: Buffer,
    pub lse: Buffer,
}

/// BF16 checkpoint weight and feature storage with the reference's F32
/// projection arithmetic. TP2 computes half the vocabulary per rank.
pub(crate) struct TargetHead<'a> {
    head: VocabularyHead<'a>,
    _workspace: Allocation<'a>,
    vocab: usize,
    capacity: usize,
}

impl<'a> TargetHead<'a> {
    pub fn new(device: Device<'a>, tp: usize, capacity: usize) -> Result<Self> {
        ensure!(matches!(tp, 1 | 2) && capacity > 0, "ERNIE head geometry");
        let vocab = 201216 / tp;
        let workspace = Allocation::new(device, VOCABULARY_HEAD_WORKSPACE, Tag::workspace("ernie55_flash/head"))?;
        let head = device.run(|| {
            // SAFETY: the workspace is retained behind the head and on its device.
            unsafe { device.library.vocabulary_head_rows(workspace.buffer.ptr, 4096,
                u32::try_from(capacity)?, vocab as u32, HeadMode::Gemm) }
        })?;
        Ok(Self { head, _workspace: workspace, vocab, capacity })
    }

    /// # Safety
    /// Serialize head workspace use; feature, weight, and logits owner views
    /// stay live through stream drain. The vocabulary shard is rank-local.
    pub unsafe fn project(&self, input: Buffer, weight: Buffer, logits: Buffer, rows: usize,
        stream: &Stream<'_>) -> Result<()> {
        ensure!(rows > 0 && rows <= self.capacity && input.bytes >= rows * 4096 * 2
            && weight.bytes >= self.vocab * 4096 * 2 && logits.bytes >= rows * self.vocab * 4,
            "ERNIE vocabulary projection extent");
        // SAFETY: admitted BF16 input/weight, F32 output, retained workspace.
        unsafe { self.head.launch(input.ptr.cast(), weight.ptr.cast(), logits.ptr.cast(),
            u32::try_from(rows)?, stream.raw) }
    }
}
