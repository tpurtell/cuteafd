//! DFlash2 drafter kernels (GLM 5.3 and GLM 5.3 Flash) (`native/families/glm5/cuda/glm_dflash.cu`) and
//! the cuBLAS BF16 linear its GEMMs use. Every pointer is device memory of
//! the documented shape on the stream's device; the stream orders them.
//! Retained K/V planes use the selected windowed record, with FP32 head descales for
//! FP8 or per-group FP16 scales and zero points for int8. Queries and speculative block K/V use BF16.
use crate::NativeLibrary;
use cuteafd_core::WindowedPlaneKvLayout;
use anyhow::{ensure, Result};
use std::ffi::c_void;

type P = *const c_void;
type M = *mut c_void;

fn check(status: i32, what: &str) -> Result<()> {
    ensure!(status == 0, "DFlash2 {what} failed with {status}");
    Ok(())
}

fn i(value: usize) -> Result<i32> {
    Ok(i32::try_from(value)?)
}

impl NativeLibrary {
    /// `out` [rows, n] BF16 = `x` [rows, k] BF16 @ `w`^T (`w` [n, k] BF16), FP32 accumulation.
    ///
    /// # Safety
    /// Pointers are live device buffers of those shapes.
    pub unsafe fn linear_bf16(&self, x: P, w: P, out: M, rows: usize, k: usize, n: usize, stream: M) -> Result<()> {
        type F = unsafe extern "C" fn(P, P, P, M, usize, usize, usize, M) -> i32;
        let f = *unsafe { self.lib.get::<F>(b"cuteafd_cuda_linear_bf16_cublas_async") }?;
        check(unsafe { f(x, w, std::ptr::null(), out, rows, k, n, stream) }, "linear")
    }

    /// Qwen3 RMSNorm of `rows` rows of `width` BF16 values.
    ///
    /// # Safety
    /// As [`Self::linear_bf16`].
    pub unsafe fn glm_dflash_rmsnorm(&self, x: P, w: P, out: M, rows: usize, width: usize, eps: f32, stream: M)
        -> Result<()> {
        type F = unsafe extern "C" fn(P, P, M, i32, i32, f32, M) -> i32;
        let f = *unsafe { self.lib.get::<F>(b"cuteafd_glm_dflash_rmsnorm") }?;
        check(unsafe { f(x, w, out, i(rows)?, i(width)?, eps, stream) }, "rmsnorm")
    }

    /// Side-0 dynamic convolution of block rows.
    ///
    /// # Safety
    /// As [`Self::linear_bf16`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn glm_dflash_conv(&self, source: P, dynamic: P, base: P, out: M, rows: usize, block_rows: usize,
        hidden: usize, group: usize, stream: M) -> Result<()> {
        type F = unsafe extern "C" fn(P, P, P, M, i32, i32, i32, i32, M) -> i32;
        let f = *unsafe { self.lib.get::<F>(b"cuteafd_glm_dflash_conv") }?;
        check(unsafe { f(source, dynamic, base, out, i(rows)?, i(block_rows)?, i(hidden)?, i(group)?, stream) }, "conv")
    }

    /// `residual_out = residual + conv1(source)`, `normalized = RMSNorm(residual_out) * w`.
    ///
    /// # Safety
    /// As [`Self::linear_bf16`]; `residual_out` may alias `residual`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn glm_dflash_conv_residual_norm(&self, source: P, dynamic: P, base: P, residual: P, w: P,
        residual_out: M, normalized: M, rows: usize, block_rows: usize, hidden: usize, group: usize, eps: f32,
        stream: M) -> Result<()> {
        type F = unsafe extern "C" fn(P, P, P, P, P, M, M, i32, i32, i32, i32, f32, M) -> i32;
        let f = *unsafe { self.lib.get::<F>(b"cuteafd_glm_dflash_conv_residual_norm") }?;
        check(unsafe {
            f(source, dynamic, base, residual, w, residual_out, normalized, i(rows)?, i(block_rows)?, i(hidden)?,
                i(group)?, eps, stream)
        }, "conv residual norm")
    }

    /// Per-head RMSNorm + RoPE of `qkv` rows; k/v rows land at `slots[row]`
    /// (row when null, skipped when negative).
    ///
    /// # Safety
    /// As [`Self::linear_bf16`]; `positions` I64 [rows], `slots` I32 [rows].
    /// `head_dim` 128 or 64 selects the entry points (`_d64`: same operands,
    /// 64-wide heads and norm weights).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn glm_dflash_qk_rope(&self, qkv: P, q_norm: P, k_norm: P, positions: P, slots: P, q_out: M,
        k_out: M, v_out: M, rows: usize, heads: usize, kv_heads: usize, theta: f32, eps: f32, format: WindowedPlaneKvLayout,
        head_dim: usize, stream: M) -> Result<()> {
        type F = unsafe extern "C" fn(P, P, P, P, P, M, M, M, i32, i32, i32, f32, f32, M) -> i32;
        let symbol: &[u8] = match (head_dim, format) {
            (128, WindowedPlaneKvLayout::I8) => b"cuteafd_glm_dflash_qk_rope_i8",
            (128, WindowedPlaneKvLayout::Fp8) => b"cuteafd_glm_dflash_qk_rope_fp8",
            (128, WindowedPlaneKvLayout::Bf16) => b"cuteafd_glm_dflash_qk_rope",
            (64, WindowedPlaneKvLayout::I8) => b"cuteafd_glm_dflash_qk_rope_d64_i8",
            (64, WindowedPlaneKvLayout::Fp8) => b"cuteafd_glm_dflash_qk_rope_d64_fp8",
            (64, WindowedPlaneKvLayout::Bf16) => b"cuteafd_glm_dflash_qk_rope_d64",
            _ => anyhow::bail!("DFlash2 qk rope takes 128- or 64-wide heads, not {head_dim}"),
        };
        // SAFETY: every width/format symbol has the native signature above.
        let f = *unsafe { self.lib.get::<F>(symbol) }?;
        check(unsafe {
            f(qkv, q_norm, k_norm, positions, slots, q_out, k_out, v_out, i(rows)?, i(heads)?, i(kv_heads)?, theta,
                eps, stream)
        }, "qk rope")
    }

    /// Workspace bytes of [`Self::glm_dflash_attention`].
    /// `head_dim` 128 or 64 selects the entry point.
    pub fn glm_dflash_attention_workspace(&self, sequences: usize, kv_heads: usize, max_keys: usize,
        head_dim: usize) -> Result<usize> {
        type F = unsafe extern "C" fn(i32, i32, i32) -> u64;
        let symbol: &[u8] = match head_dim {
            128 => b"cuteafd_glm_dflash_attention_workspace",
            64 => b"cuteafd_glm_dflash_attention_workspace_d64",
            _ => anyhow::bail!("DFlash2 attention takes 128- or 64-wide heads, not {head_dim}"),
        };
        let f = *unsafe { self.lib.get::<F>(symbol) }?;
        Ok(usize::try_from(unsafe { f(i(sequences)?, i(kv_heads)?, i(max_keys)?) })?)
    }

    /// Block attention over each sequence's ring context and block; `window` > 0
    /// limits each block row to context positions within it, and `causal`
    /// limits block row r to block rows 0..=r (non-causal: every block row).
    ///
    /// # Safety
    /// As [`Self::linear_bf16`]; the I32 tables hold one entry per sequence.
    /// `head_dim` 128 or 64 selects the entry points (`_d64`: identical
    /// operands, 64-wide heads).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn glm_dflash_attention(&self, q: P, k_block: P, v_block: P, k_ring: P, v_ring: P, seq_slots: P,
        ctx_lengths: P, ctx_ends: P, out: M, workspace: M, sequences: usize, block_rows: usize, heads: usize,
        kv_heads: usize, ring: usize, max_keys: usize, window: usize, causal: bool, scale: f32, format: WindowedPlaneKvLayout,
        head_dim: usize, stream: M) -> Result<()> {
        type F = unsafe extern "C" fn(P, P, P, P, P, P, P, P, M, M, i32, i32, i32, i32, i32, i32, i32, i32, f32, M) -> i32;
        let symbol: &[u8] = match (head_dim, format) {
            (128, WindowedPlaneKvLayout::I8) => b"cuteafd_glm_dflash_attention_i8",
            (128, WindowedPlaneKvLayout::Fp8) => b"cuteafd_glm_dflash_attention_fp8",
            (128, WindowedPlaneKvLayout::Bf16) => b"cuteafd_glm_dflash_attention",
            (64, WindowedPlaneKvLayout::I8) => b"cuteafd_glm_dflash_attention_d64_i8",
            (64, WindowedPlaneKvLayout::Fp8) => b"cuteafd_glm_dflash_attention_d64_fp8",
            (64, WindowedPlaneKvLayout::Bf16) => b"cuteafd_glm_dflash_attention_d64",
            _ => anyhow::bail!("DFlash2 attention takes 128- or 64-wide heads, not {head_dim}"),
        };
        // SAFETY: every width/format symbol has the native signature above.
        let f = *unsafe { self.lib.get::<F>(symbol) }?;
        check(unsafe {
            f(q, k_block, v_block, k_ring, v_ring, seq_slots, ctx_lengths, ctx_ends, out, workspace, i(sequences)?,
                i(block_rows)?, i(heads)?, i(kv_heads)?, i(ring)?, i(max_keys)?, i(window)?, i32::from(causal), scale, stream)
        }, "attention")
    }

    /// `out` [rows, inter] = silu(gate) * up of `gate_up` [rows, 2 * inter].
    ///
    /// # Safety
    /// As [`Self::linear_bf16`].
    pub unsafe fn glm_dflash_silu_mul(&self, gate_up: P, out: M, rows: usize, inter: usize, stream: M) -> Result<()> {
        type F = unsafe extern "C" fn(P, M, i32, i32, M) -> i32;
        let f = *unsafe { self.lib.get::<F>(b"cuteafd_glm_dflash_silu_mul") }?;
        check(unsafe { f(gate_up, out, i(rows)?, i(inter)?, stream) }, "silu mul")
    }

    /// Workspace bytes of [`Self::glm_dflash_topk`] for `rows` drafted rows.
    pub fn glm_dflash_topk_workspace(&self, rows: usize) -> Result<usize> {
        type F = unsafe extern "C" fn(i32) -> u64;
        let f = *unsafe { self.lib.get::<F>(b"cuteafd_glm_dflash_topk_workspace") }?;
        Ok(usize::try_from(unsafe { f(i(rows)?) })?)
    }

    /// Top-16 (F32 values of BF16-rounded logits, I32 ids) of block rows
    /// 1..=drafts of each sequence.
    ///
    /// # Safety
    /// As [`Self::linear_bf16`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn glm_dflash_topk(&self, logits: P, unary: M, candidates: M, workspace: M, sequences: usize,
        block_rows: usize, drafts: usize, vocab: usize, stream: M) -> Result<()> {
        type F = unsafe extern "C" fn(P, M, M, M, i32, i32, i32, i32, M) -> i32;
        let f = *unsafe { self.lib.get::<F>(b"cuteafd_glm_dflash_topk") }?;
        check(unsafe {
            f(logits, unary, candidates, workspace, i(sequences)?, i(block_rows)?, i(drafts)?, i(vocab)?, stream)
        }, "top-k")
    }

    /// Exact native selector scratch for the checkpoint's 16- or 32-candidate width.
    pub fn dflash_topk_workspace_width(&self, rows: usize, top_k: usize) -> Result<usize> {
        anyhow::ensure!(rows > 0 && matches!(top_k, 16 | 32), "invalid DFlash selector extent");
        type F = unsafe extern "C" fn(i32, i32) -> u64;
        // SAFETY: symbol signature matches the native width-selecting workspace ABI.
        let f = *unsafe { self.lib.get::<F>(b"cuteafd_dflash_topk_workspace_width") }?;
        Ok(usize::try_from(unsafe { f(i(rows)?, i(top_k)?) })?)
    }

    /// Top-k of BF16-rounded logits, with checkpoint-selected output width.
    ///
    /// # Safety
    /// As [`Self::linear_bf16`]; output and workspace extents include `top_k`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash_topk_width(&self, logits: P, unary: M, candidates: M, workspace: M,
        sequences: usize, block_rows: usize, drafts: usize, vocab: usize, top_k: usize, stream: M) -> Result<()> {
        anyhow::ensure!(matches!(top_k, 16 | 32), "unsupported DFlash selector width");
        type F = unsafe extern "C" fn(P, M, M, M, i32, i32, i32, i32, i32, M) -> i32;
        let f = *unsafe { self.lib.get::<F>(b"cuteafd_dflash_topk_width") }?;
        check(unsafe { f(logits, unary, candidates, workspace, i(sequences)?, i(block_rows)?,
            i(drafts)?, i(vocab)?, i(top_k)?, stream) }, "width top-k")
    }

    /// Width-selecting greedy candidate-selector walk.
    ///
    /// # Safety
    /// As [`Self::linear_bf16`]; candidate and unary rows each contain `top_k` entries.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash_select_width(&self, pred_cb: P, succ_cb: P, projected: P, candidates: P,
        unary: P, anchors: P, tokens: M, features: M, sequences: usize, block_rows: usize,
        drafts: usize, rank: usize, top_k: usize, stream: M) -> Result<()> {
        anyhow::ensure!(matches!(top_k, 16 | 32), "unsupported DFlash selector width");
        type F = unsafe extern "C" fn(P, P, P, P, P, P, M, M, i32, i32, i32, i32, i32, M) -> i32;
        let f = *unsafe { self.lib.get::<F>(b"cuteafd_dflash_select_width") }?;
        check(unsafe { f(pred_cb, succ_cb, projected, candidates, unary, anchors, tokens, features,
            i(sequences)?, i(block_rows)?, i(drafts)?, i(rank)?, i(top_k)?, stream) }, "width select")
    }

    /// Top-k over the valid prefix of each stored-width vocabulary row.
    ///
    /// # Safety
    /// As [`Self::dflash_topk_width`]; logits are stored with the supplied stride.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash_topk_valid(&self, logits: P, unary: M, candidates: M, workspace: M,
        sequences: usize, block_rows: usize, drafts: usize, vocab: usize, stride: usize,
        top_k: usize, stream: M) -> Result<()> {
        anyhow::ensure!(top_k == 16 && vocab >= top_k && stride >= vocab, "invalid DFlash valid vocabulary");
        type F = unsafe extern "C" fn(P, M, M, M, i32, i32, i32, i32, i32, i32, M) -> i32;
        let f = *unsafe { self.lib.get::<F>(b"cuteafd_dflash_topk_valid") }?;
        check(unsafe { f(logits, unary, candidates, workspace, i(sequences)?, i(block_rows)?,
            i(drafts)?, i(vocab)?, i(stride)?, i(top_k)?, stream) }, "valid-vocab top-k")
    }

    /// Apply the trained softcap after adding the candidate correction.
    ///
    /// # Safety
    /// As [`Self::dflash_select_width`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash_select_post_softcap(&self, pred_cb: P, succ_cb: P, projected: P,
        candidates: P, unary: P, anchors: P, tokens: M, features: M, sequences: usize,
        block_rows: usize, drafts: usize, rank: usize, top_k: usize, softcap: f32, stream: M) -> Result<()> {
        anyhow::ensure!(top_k == 16 && softcap.is_finite() && softcap > 0.0, "invalid DFlash post-softcap selector");
        type F = unsafe extern "C" fn(P, P, P, P, P, P, M, M, i32, i32, i32, i32, i32, f32, M) -> i32;
        let f = *unsafe { self.lib.get::<F>(b"cuteafd_dflash_select_post_softcap") }?;
        check(unsafe { f(pred_cb, succ_cb, projected, candidates, unary, anchors, tokens, features,
            i(sequences)?, i(block_rows)?, i(drafts)?, i(rank)?, i(top_k)?, softcap, stream) }, "post-softcap select")
    }

    /// Top-k over packed contiguous drafted rows `[rows, stride]` (valid prefix `0..vocab`).
    ///
    /// # Safety
    /// As [`Self::dflash_topk_valid`]; `logits` holds `rows` contiguous rows of width `stride`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash_topk_packed(&self, logits: P, unary: M, candidates: M, workspace: M,
        rows: usize, vocab: usize, stride: usize, top_k: usize, stream: M) -> Result<()> {
        anyhow::ensure!(rows > 0 && matches!(top_k, 16 | 32) && vocab >= top_k && stride >= vocab,
            "invalid DFlash packed top-k extent");
        type F = unsafe extern "C" fn(P, M, M, M, i32, i32, i32, i32, M) -> i32;
        let f = *unsafe { self.lib.get::<F>(b"cuteafd_dflash_topk_packed") }?;
        check(unsafe { f(logits, unary, candidates, workspace, i(rows)?, i(vocab)?, i(stride)?,
            i(top_k)?, stream) }, "packed top-k")
    }

    /// Packed/ragged greedy candidate-selector walk over contiguous live drafted rows.
    /// `seq_offsets` points to `sequences + 1` device `u32` monotonic row offsets.
    ///
    /// # Safety
    /// As [`Self::dflash_select_width`]; `projected`, `candidates`, `unary`, `tokens`, and `features`
    /// cover `seq_offsets[sequences]` contiguous rows.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash_select_packed(&self, pred_cb: P, succ_cb: P, projected: P, candidates: P,
        unary: P, anchors: P, seq_offsets: P, tokens: M, features: M, sequences: usize,
        rank: usize, top_k: usize, post_softcap: Option<f32>, stream: M) -> Result<()> {
        let cap = post_softcap.unwrap_or(0.0);
        anyhow::ensure!(sequences > 0 && matches!(top_k, 16 | 32) && cap.is_finite() && cap >= 0.0
            && (cap == 0.0 || top_k == 16), "invalid DFlash packed selector arguments");
        type F = unsafe extern "C" fn(P, P, P, P, P, P, P, M, M, i32, i32, i32, f32, M) -> i32;
        let f = *unsafe { self.lib.get::<F>(b"cuteafd_dflash_select_packed") }?;
        check(unsafe { f(pred_cb, succ_cb, projected, candidates, unary, anchors, seq_offsets, tokens,
            features, i(sequences)?, i(rank)?, i(top_k)?, cap, stream) }, "packed select")
    }

    /// Greedy candidate-selector walk: tokens [sequences, drafts] U32 and
    /// features [sequences, drafts, 4] F32.
    ///
    /// # Safety
    /// As [`Self::linear_bf16`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn glm_dflash_select(&self, pred_cb: P, succ_cb: P, projected: P, candidates: P, unary: P,
        anchors: P, tokens: M, features: M, sequences: usize, block_rows: usize, drafts: usize, rank: usize,
        stream: M) -> Result<()> {
        type F = unsafe extern "C" fn(P, P, P, P, P, P, M, M, i32, i32, i32, i32, M) -> i32;
        let f = *unsafe { self.lib.get::<F>(b"cuteafd_glm_dflash_select") }?;
        check(unsafe {
            f(pred_cb, succ_cb, projected, candidates, unary, anchors, tokens, features, i(sequences)?,
                i(block_rows)?, i(drafts)?, i(rank)?, stream)
        }, "select")
    }

    /// `dst[row, offset..offset + width] = src[row]` for BF16 rows.
    ///
    /// # Safety
    /// As [`Self::linear_bf16`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn glm_dflash_tap(&self, src: P, dst: M, rows: usize, width: usize, stride: usize, offset: usize,
        stream: M) -> Result<()> {
        type F = unsafe extern "C" fn(P, M, i32, i32, i32, i32, M) -> i32;
        let f = *unsafe { self.lib.get::<F>(b"cuteafd_glm_dflash_tap") }?;
        check(unsafe { f(src, dst, i(rows)?, i(width)?, i(stride)?, i(offset)?, stream) }, "tap")
    }

    /// `dst[row, offset..offset + width] = bf16(mean of the row's hc streams)`
    /// for `src` [rows, hc, width] BF16 (the mHC contraction DFlash2 taps).
    ///
    /// # Safety
    /// As [`Self::linear_bf16`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn glm_dflash_tap_mean(&self, src: P, dst: M, rows: usize, width: usize, hc: usize, stride: usize,
        offset: usize, stream: M) -> Result<()> {
        type F = unsafe extern "C" fn(P, M, i32, i32, i32, i32, i32, M) -> i32;
        let f = *unsafe { self.lib.get::<F>(b"cuteafd_glm_dflash_tap_mean") }?;
        check(unsafe { f(src, dst, i(rows)?, i(width)?, i(hc)?, i(stride)?, i(offset)?, stream) }, "tap mean")
    }
}
