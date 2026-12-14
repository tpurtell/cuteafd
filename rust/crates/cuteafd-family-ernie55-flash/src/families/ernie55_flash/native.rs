//! Composable native target operations. The projections and collectives belong
//! to the eventual rank executor; these calls preserve the E2 operand order.
use super::{
    StepPhase,
    programs::{draft_contracts, load_contract, rank_contracts, wide_rank_contracts},
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{programs::{BoundProgram, Programs, Scalar, VocabularyHead,
    VOCABULARY_HEAD_WORKSPACE}, CuteafdDeviceBuffer as Buffer};
use crate::shared::{memory::{device::{Allocation, Device, Stream}, Tag}, target_head::{self, TargetHead as HeadRoute}};
use std::collections::BTreeMap;

pub struct NativeTarget<'a> {
    programs: BTreeMap<&'static str, BoundProgram<'a>>,
    live: super::programs::LivePrograms<'a>,
    capacity: usize,
    decode_rows: usize,
    heads: usize,
    context: usize,
}

impl<'a> NativeTarget<'a> {
    pub fn load(
        programs: &Programs<'a>,
        tp: usize,
        rows: usize,
        decode_rows: usize,
        context: usize,
    ) -> Result<Self> {
        let mut target = Self::load_contracts(programs, tp, rows, decode_rows, context, rank_contracts(tp)?)?;
        if decode_rows > 64 {
            let wide = wide_rank_contracts(tp)?;
            for c in &wide {
                c.validate(programs.spec(c.name)?, decode_rows)?;
            }
            for c in wide {
                target.programs.insert(c.name, load_contract(c, programs, decode_rows)?);
            }
        }
        Ok(target)
    }

    pub(super) fn draft(programs: &Programs<'a>, tp: usize, rows: usize) -> Result<Self> {
        let contracts = draft_contracts(tp)?;
        Self::load_contracts(programs, tp, rows, 64, 0, contracts)
    }

    fn load_contracts(
        programs: &Programs<'a>,
        tp: usize,
        rows: usize,
        decode_rows: usize,
        context: usize,
        contracts: Vec<super::programs::Contract>,
    ) -> Result<Self> {
        // Preflight all names before loading any device module.
        for c in &contracts {
            c.validate(programs.spec(c.name)?, if c.name == "ernie55f_phase_target" { context } else { rows })?;
        }
        let mut loaded = BTreeMap::new();
        for c in contracts {
            loaded.insert(c.name, load_contract(c, programs, if c.name == "ernie55f_phase_target" { context } else { rows })?);
        }
        Ok(Self { programs: loaded, live: super::programs::LivePrograms::new(), capacity: rows, decode_rows, heads: 64 / tp, context })
    }

    pub fn context(&self) -> usize { self.context }

    fn get(&self, name: &str) -> Result<&BoundProgram<'a>> {
        self.programs.get(name).with_context(|| format!("ERNIE rank has no {name} program"))
    }

    pub(super) fn missing_live(&self, programs: &Programs<'a>) -> Vec<String> {
        super::programs::missing_live_variants(programs, self.programs.keys().copied().filter(|name| *name != "ernie55f_phase_target"))
    }

    pub(super) fn bind_live(&self, programs: &Programs<'a>) -> Result<()> {
        self.live.bind(programs, self.programs.keys().copied()
            .filter(|name| *name != "ernie55f_phase_target"))
    }

    /// # Safety
    /// See LivePrograms::scoped; caller retains the header/stream.
    pub(super) unsafe fn with_live<T>(&self, header: *const u32,
        work: impl FnOnce() -> Result<T>) -> Result<T> {
        unsafe { self.live.scoped(header, work) }
    }

    unsafe fn launch(&self, name: &str, pointers: &[*mut std::ffi::c_void],
        scalars: &[Scalar], stream: *mut std::ffi::c_void) -> Result<()> {
        unsafe { self.live.launch(name, self.get(name)?, pointers, scalars, stream) }
    }

    /// # Safety
    /// The output is a retained F32 [context,64] target YaRN phase table.
    pub unsafe fn phase(&self, phase: Buffer, stream: &Stream<'_>) -> Result<()> {
        ensure!(phase.bytes >= self.context * 64 * 4, "ERNIE phase table extent");
        // SAFETY: caller retains the documented phase table.
        unsafe { self.launch("ernie55f_phase_target", &[phase.ptr],
            &[Scalar::I32(i32::try_from(self.context)?)], stream.raw) }
    }

    /// # Safety
    /// Operands are the E2 mHC-pre views in its ABI order, including F32
    /// mixing logits and scratch: residual, fn, scale, base, norm, post,
    /// comb, y, scratch.
    pub unsafe fn mhc_pre(&self, operands: [Buffer; 9], rows: usize, stream: &Stream<'_>) -> Result<()> {
        ensure!(rows > 0 && rows <= self.capacity, "ERNIE mHC extent");
        // SAFETY: caller retains the documented E2 operands.
        unsafe { self.launch("ernie55f_mhc_pre", &operands.map(|b| b.ptr),
            &[Scalar::I32(i32::try_from(rows)?)], stream.raw) }
    }

    /// # Safety
    /// E2 mHC-post views: x, residual, prev_post, prev_comb, out.
    pub unsafe fn mhc_post(&self, operands: [Buffer; 5], rows: usize, stream: &Stream<'_>) -> Result<()> {
        ensure!(rows > 0 && rows <= self.capacity, "ERNIE mHC extent");
        // SAFETY: caller retains the documented E2 operands.
        unsafe { self.launch("ernie55f_mhc_post", &operands.map(|b| b.ptr),
            &[Scalar::I32(i32::try_from(rows)?)], stream.raw) }
    }

    /// Fused post-residual update + next-sublayer mHC-pre + RMSNorm.
    ///
    /// `residual` and `residual_out` must be disjoint; `prev_post == post` and
    /// `prev_comb == comb` may alias identically in place.
    ///
    /// # Safety
    /// Operands are the E2 mHC post+pre views in ABI order: x, residual,
    /// prev_post, prev_comb, fn, scale, base, norm, residual_out, post, comb,
    /// y, scratch. All views stay live on `stream` through completion/replay.
    pub unsafe fn mhc_post_pre(&self, operands: [Buffer; 13], rows: usize, stream: &Stream<'_>) -> Result<()> {
        check_mhc_post_pre(self.capacity, stream.device.id, &operands, rows)?;
        // SAFETY: validated operand extents, alignments, and aliasing on one device.
        unsafe { self.launch("ernie55f_mhc_post_pre", &operands.map(|b| b.ptr),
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
        unsafe { self.launch("ernie55f_router", &operands.map(|b| b.ptr),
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
        unsafe { self.launch(&format!("ernie55f_vha_partial_{heads}_{dim}"),
            &[o.ptr, u.ptr, z.ptr], &[Scalar::I32(i32::try_from(rows)?)], stream.raw) }
    }

    /// Apply VHA to a whole-owned MLA output (no inverse RoPE).
    ///
    /// # Safety
    /// o, v, z and out are live E2 operand views.
    pub unsafe fn mla_vha_apply(&self, operands: [Buffer; 4], rows: usize, stream: &Stream<'_>) -> Result<()> {
        ensure!(rows > 0 && rows <= self.capacity, "ERNIE MLA VHA extent");
        // SAFETY: caller retains the documented E2 operands.
        unsafe { self.launch("ernie55f_vha_apply_64_256", &operands.map(|b| b.ptr),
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
        unsafe { self.launch(&format!("ernie55f_vha_apply_{}_512", self.heads),
            &operands.map(|b| b.ptr), &[Scalar::I32(i32::try_from(rows)?)], stream.raw) }
    }

    /// # Safety
    /// z, logits, out are live BF16 operands at the rank's output-projection width.
    pub unsafe fn output_gate(&self, mla: bool, operands: [Buffer; 3], rows: usize,
        stream: &Stream<'_>) -> Result<()> {
        ensure!(rows > 0 && rows <= self.capacity, "ERNIE gate extent");
        let width = if mla { 16384 } else { 8192 * self.heads / 64 };
        // SAFETY: caller retains the documented E2 operands.
        unsafe { self.launch(&format!("ernie55f_gate{width}"), &operands.map(|b| b.ptr),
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
    pub unsafe fn hca(
        &self,
        b: HcaOperands,
        rows: usize,
        phase: StepPhase,
        table_stride: usize,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let per_row = cuteafd_loader::families::ernie55_flash::execution::hca_attention_scratch_per_row(64 / self.heads)?;
        ensure!(rows > 0 && rows <= self.capacity && table_stride > 0, "ERNIE HCA launch extent");
        ensure!(
            b.scratch.device_id == stream.device.id
                && !b.scratch.ptr.is_null()
                && (b.scratch.ptr as usize).is_multiple_of(16)
                && b.scratch.bytes >= rows * per_row,
            "ERNIE HCA scratch extent"
        );
        let count = Scalar::I32(i32::try_from(rows)?);
        let stride = Scalar::I32(i32::try_from(table_stride)?);
        let attn = if phase == StepPhase::Decode && self.decode_rows > 64 {
            ensure!(rows <= self.decode_rows, "ERNIE decode HCA rows {rows} > {}", self.decode_rows);
            format!("ernie55f_hca{}_m128", self.heads)
        } else {
            format!("ernie55f_hca{}", self.heads)
        };
        // SAFETY: buffers, extents and reader lifetimes are the caller's contract.
        // dsv4_programs.cc injects device_sm_count for the trailing 's' scalar slot.
        unsafe {
            self.launch("ernie55f_swa", &[b.swa_projection.ptr, b.swa_norm.ptr, b.phase.ptr,
                b.positions.ptr, b.swa_write_slots.ptr, b.swa_cache.ptr], &[count], stream.raw)?;
            self.launch("ernie55f_pool", &[b.compress_kv.ptr, b.compress_gate.ptr, b.ape.ptr,
                b.compress_norm.ptr, b.phase.ptr, b.meta.ptr, b.pending_kv.ptr, b.pending_score.ptr,
                b.compressed_cache.ptr], &[count], stream.raw)?;
            self.launch(&attn, &[b.query.ptr, b.positions.ptr, b.sequence_ids.ptr, b.compressed_pages.ptr,
                b.compressed_cache.ptr, b.swa_read_slots.ptr, b.swa_cache.ptr, b.sink.ptr, b.out.ptr,
                b.lse.ptr, b.scratch.ptr], &[count, stride], stream.raw)?;
        }
        Ok(())
    }

    /// # Safety
    /// All six E2 operands remain owned on this stream. Accepted row bounds
    /// come from the same unpermuted projections that produced the pool.
    pub unsafe fn commit_hca(&self, operands: [Buffer; 6], rows: usize, stream: &Stream<'_>) -> Result<()> {
        ensure!(rows > 0 && rows <= self.capacity, "ERNIE HCA commit extent");
        unsafe { self.launch("ernie55f_commit", &operands.map(|b| b.ptr),
            &[Scalar::I32(i32::try_from(rows)?)], stream.raw) }
    }

    /// mHC head collapse plus model RMSNorm, before the F32 vocabulary head.
    ///
    /// # Safety
    /// Buffers are live, admitted device views of the E2 operand shapes.
    pub unsafe fn head_features(&self, operands: [Buffer; 7], rows: usize, stream: &Stream<'_>) -> Result<()> {
        ensure!(rows > 0 && rows <= self.capacity, "ERNIE head extent");
        // SAFETY: caller owns the E2 operands until the stream drains.
        unsafe { self.launch("ernie55f_mhc_head", &operands.map(|b| b.ptr),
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
        unsafe { self.launch("ernie55f_multimax", &[logits.ptr, ranges.ptr, ts.ptr, out.ptr],
            &[Scalar::I32(i32::try_from(rows)?)], stream.raw) }
    }
}

pub struct HcaOperands {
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
    pub scratch: Buffer,
}

/// BF16 checkpoint weight and feature storage with the reference's F32
/// projection arithmetic. TP2 computes half the vocabulary per rank.
pub struct TargetHead<'a> {
    head: VocabularyHead<'a>,
    route: HeadRoute,
    _workspace: Allocation<'a>,
    vocab: usize,
    capacity: usize,
}

/// ERNIE's measured pedantic GEMM route changes FP32 logits with live row
/// count; it is not a valid target diagnostic under strict speculation.
fn target_route(value: Option<&str>) -> Result<HeadRoute> {
    let route = HeadRoute::parse(value)?;
    ensure!(route == HeadRoute::Tensor,
        "ERNIE requires TARGET_HEAD=tensor: CUTEAFD_TARGET_HEAD=exact is row-count dependent and violates strict spec==decode");
    Ok(route)
}

/// Validate before checkpoint weights or native GPU owners are loaded.
pub(super) fn require_target_route() -> Result<()> {
    let value = match std::env::var("CUTEAFD_TARGET_HEAD") {
        Ok(value) => Some(value),
        Err(std::env::VarError::NotPresent) => None,
        Err(error) => return Err(error).context("ERNIE CUTEAFD_TARGET_HEAD"),
    };
    target_route(value.as_deref()).map(|_| ())
}

impl<'a> TargetHead<'a> {
    pub fn new(device: Device<'a>, tp: usize, capacity: usize,
        diagnostics: &super::attribution::StartupAttribution) -> Result<Self> {
        require_target_route()?;
        ensure!(matches!(tp, 1 | 2) && capacity > 0, "ERNIE head geometry");
        let workspace = Allocation::new(device, VOCABULARY_HEAD_WORKSPACE, Tag::workspace("ernie55_flash/head"))?;
        // The target must use the same fixed reduction at M1 and every verify width.
        Self::from_workspace(device, tp, capacity, workspace, HeadRoute::Tensor, diagnostics)
    }

    /// The proposal head is not a target verifier; preserve its existing
    /// pedantic GEMM route and packed drafter workspace.
    pub(super) fn from_draft_workspace(device: Device<'a>, tp: usize, capacity: usize,
        workspace: Allocation<'a>, diagnostics: &super::attribution::StartupAttribution) -> Result<Self> {
        Self::from_workspace(device, tp, capacity, workspace, HeadRoute::Exact, diagnostics)
    }

    fn from_workspace(device: Device<'a>, tp: usize, capacity: usize, workspace: Allocation<'a>,
        route: HeadRoute, diagnostics: &super::attribution::StartupAttribution) -> Result<Self> {
        ensure!(matches!(tp, 1 | 2) && capacity > 0 && workspace.buffer.device_id == device.id
            && workspace.buffer.bytes == VOCABULARY_HEAD_WORKSPACE, "ERNIE vocabulary owner differs from admission");
        let vocab = 201216 / tp;
        let site = match route {
            HeadRoute::Tensor => super::attribution::Site::TargetVocabularyHandle,
            HeadRoute::Exact => super::attribution::Site::DraftVocabularyHandle,
        };
        // The explicit workspace was already allocated; this narrower nested
        // window observes opaque native/BLAS initialization without charging it.
        let head = diagnostics.observe(&[device.id], site, || device.run(|| {
            // SAFETY: the workspace is retained behind the head and on its device.
            unsafe { device.library.vocabulary_head_rows(workspace.buffer.ptr, 4096,
                u32::try_from(capacity)?, vocab as u32, route.native_mode()) }
        }))?;
        Ok(Self { head, route, _workspace: workspace, vocab, capacity })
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
        unsafe { target_head::launch(self.route, &self.head, input.ptr, weight.ptr, logits.ptr.cast(),
            rows, stream.raw) }
    }
}


fn check_mhc_post_pre(capacity: usize, device_id: i32, operands: &[Buffer; 13], rows: usize) -> Result<()> {
    ensure!(rows > 0 && rows <= capacity, "ERNIE mHC post+pre extent");
    let vec_bf16 = rows.checked_mul(4096 * 2).context("ERNIE mHC bf16 vector bytes")?;
    let residual = rows.checked_mul(4 * 4096 * 2).context("ERNIE mHC residual bytes")?;
    let post = rows.checked_mul(4 * 4).context("ERNIE mHC post bytes")?;
    let comb = rows.checked_mul(16 * 4).context("ERNIE mHC comb bytes")?;
    let scratch = rows.checked_mul(6400).context("ERNIE mHC scratch bytes")?;
    let expected: [(usize, usize); 13] = [
        (vec_bf16, 16),          // x
        (residual, 16),          // residual
        (post, 4),               // prev_post
        (comb, 4),               // prev_comb
        (16384 * 24 * 4, 4),     // fn
        (3 * 4, 4),              // scale
        (24 * 4, 4),             // base
        (4096 * 2, 16),          // norm
        (residual, 16),          // residual_out
        (post, 4),               // post
        (comb, 4),               // comb
        (vec_bf16, 16),          // y
        (scratch, 4),            // scratch
    ];
    let mut spans = [(0usize, 0usize); 13];
    for (idx, (&buf, &(bytes, align))) in operands.iter().zip(&expected).enumerate() {
        ensure!(
            !buf.ptr.is_null()
                && buf.device_id == device_id
                && buf.bytes >= bytes
                && (buf.ptr as usize).is_multiple_of(align),
            "ERNIE mHC post+pre operand {idx} extent, device, or alignment"
        );
        let start = buf.ptr as usize;
        let end = start.checked_add(bytes).context("ERNIE mHC operand address wrap")?;
        spans[idx] = (start, end);
    }
    let disjoint = |a: (usize, usize), b: (usize, usize)| a.1 <= b.0 || b.1 <= a.0;
    for i in 8..13 {
        for j in (i + 1)..13 {
            ensure!(disjoint(spans[i], spans[j]), "ERNIE mHC post+pre overlapping outputs ({i}, {j})");
        }
    }
    for i in 0..8 {
        for j in 8..13 {
            let exact_inplace = matches!((i, j), (2, 9) | (3, 10)) && operands[i].ptr == operands[j].ptr;
            ensure!(
                exact_inplace || disjoint(spans[i], spans[j]),
                "ERNIE mHC post+pre unsafe alias ({i}, {j})"
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod target_route_tests {
    use super::*;

    #[test]
    fn ernie_target_requires_fixed_tensor_route() -> Result<()> {
        assert_eq!(target_route(None)?, HeadRoute::Tensor);
        assert_eq!(target_route(Some("tensor"))?, HeadRoute::Tensor);
        let exact = target_route(Some("exact")).unwrap_err().to_string();
        assert!(exact.contains("row-count dependent") && exact.contains("spec==decode"));
        assert!(target_route(Some("invalid")).is_err());
        Ok(())
    }

    #[test]
    fn mhc_post_pre_validates_alignment_extents_and_disjoint_residuals() {
        let rows = 2usize;
        let vec_bf16 = rows * 4096 * 2;
        let res = rows * 4 * 4096 * 2;
        let post_bytes = rows * 4 * 4;
        let comb_bytes = rows * 16 * 4;
        let fn_bytes = 16384 * 24 * 4;
        let scale_bytes = 12usize;
        let base_bytes = 96usize;
        let norm_bytes = 4096 * 2;
        let scratch_bytes = rows * 6400;

        let spans = [
            vec_bf16, res, post_bytes, comb_bytes, fn_bytes, scale_bytes, base_bytes, norm_bytes,
            res, post_bytes, comb_bytes, vec_bf16, scratch_bytes,
        ];
        // Pack all buffers with 256-byte stride so every base slice is >=16B aligned.
        let mut offsets = [0usize; 13];
        let mut cursor = 0usize;
        for (i, &size) in spans.iter().enumerate() {
            offsets[i] = cursor;
            cursor += (size + 255) & !255;
        }
        let mut backing = vec![0u128; (cursor + 256) / 16];
        let base_ptr = backing.as_mut_ptr().cast::<u8>();
        let align_pad = (16 - (base_ptr as usize % 16)) % 16;
        let b = |off: usize, bytes: usize| Buffer {
            ptr: base_ptr.wrapping_add(align_pad + off).cast(),
            bytes,
            device_id: 0,
            flags: 0,
        };
        let distinct: [Buffer; 13] = std::array::from_fn(|i| b(offsets[i], spans[i]));
        assert!(check_mhc_post_pre(64, 0, &distinct, rows).is_ok());

        // Exact in-place post/comb reuse is permitted across layers.
        let mut inplace = distinct;
        inplace[2] = inplace[9];
        inplace[3] = inplace[10];
        assert!(check_mhc_post_pre(64, 0, &inplace, rows).is_ok());

        // Row bounds & capacity rejections.
        assert!(check_mhc_post_pre(64, 0, &distinct, 0).is_err());
        assert!(check_mhc_post_pre(1, 0, &distinct, rows).is_err());

        // Device mismatch and truncated extent rejections.
        let mut bad_dev = distinct;
        bad_dev[0].device_id = 1;
        assert!(check_mhc_post_pre(64, 0, &bad_dev, rows).is_err());
        let mut short_res = distinct;
        short_res[8].bytes -= 2;
        assert!(check_mhc_post_pre(64, 0, &short_res, rows).is_err());

        // Misaligned BF16 (2B off) and F32 (2B off) rejections.
        let mut bad_align = distinct;
        bad_align[0].ptr = bad_align[0].ptr.wrapping_byte_add(2);
        assert!(check_mhc_post_pre(64, 0, &bad_align, rows).is_err());
        let mut bad_post_align = distinct;
        bad_post_align[9].ptr = bad_post_align[9].ptr.wrapping_byte_add(2);
        assert!(check_mhc_post_pre(64, 0, &bad_post_align, rows).is_err());

        // Residual aliasing & partial shifted overlap on post/comb must fail.
        let mut same_res = distinct;
        same_res[8] = same_res[1];
        assert!(check_mhc_post_pre(64, 0, &same_res, rows).is_err());
        let mut shifted_post = inplace;
        shifted_post[2] = b(offsets[9] + 4, post_bytes);
        assert!(check_mhc_post_pre(64, 0, &shifted_post, rows).is_err());
        let mut overlapping_out = distinct;
        overlapping_out[11] = overlapping_out[8];
        assert!(check_mhc_post_pre(64, 0, &overlapping_out, rows).is_err());
    }
}
