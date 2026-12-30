//! Safe Rust FFI wrappers around `exp/magi2/native/cuda/magi2_ops.cu` (`magi2_ops.h`).
//!
//! When built with `--features cuda-ops`, symbols link directly to the compiled SM120+SM121
//! `libmagi2_ops.a` static archive. When built CPU-only (default), argument validation and ABI
//! layout contracts remain compiled and unit-tested without requiring CUDA runtime libraries.

use crate::DitError;
use libc::c_void;

#[cfg(feature = "cuda-ops")]
extern "C" {
    pub fn magi2_mhc_rms_inv_bf16(
        streams_bf16: *const u16,
        rms_inv_out: *mut f32,
        rows: i64,
        wide_dim: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_mhc_sinkhorn_and_pre_bf16(
        streams_bf16: *const u16,
        raw_logits_f32: *const f32,
        rms_inv_f32: *const f32,
        bias_f32: *const f32,
        inp_bf16: *mut u16,
        h_post_bf16: *mut u16,
        h_res_bf16: *mut u16,
        rows: i64,
        hidden_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_mhc_post_bf16(
        streams_bf16: *const u16,
        out_bf16: *const u16,
        h_post_bf16: *const u16,
        h_res_bf16: *const u16,
        next_streams_bf16: *mut u16,
        rows: i64,
        hidden_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_mhc_rms_inv_and_proj_bf16_x_f32(
        streams_bf16: *const u16,
        weight_f32: *const f32,
        rms_inv_out: *mut f32,
        logits_out_f32: *mut f32,
        rows: i64,
        wide_dim: i32,
        num_modalities: i32,
        mod0_end: i64,
        mod1_end: i64,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_grouped_bf16_x_f32_n64(
        x_bf16: *const u16,
        weight_f32: *const f32,
        out_f32: *mut f32,
        rows: i64,
        in_dim: i32,
        num_modalities: i32,
        mod0_end: i64,
        mod1_end: i64,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_mhc_sinkhorn_pre_and_rms_norm_bf16(
        streams_bf16: *const u16,
        raw_logits_f32: *const f32,
        rms_inv_f32: *const f32,
        bias_f32: *const f32,
        norm_weight_f32: *const f32,
        norm_out_bf16: *mut u16,
        h_post_bf16: *mut u16,
        h_res_bf16: *mut u16,
        rows: i64,
        hidden_dim: i32,
        num_modalities: i32,
        mod0_end: i64,
        mod1_end: i64,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_mhc_post_moe3_bf16(
        streams_bf16: *const u16,
        routed_bf16: *const u16,
        shared_bf16: *const u16,
        specific_bf16: *const u16,
        h_post_bf16: *const u16,
        h_res_bf16: *const u16,
        next_streams_bf16: *mut u16,
        rows: i64,
        hidden_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_qkv_qk_norm_perm_rope_bf16(
        qkv_mod_bf16: *const u16,
        q_norm_weight_f32: *const f32,
        k_norm_weight_f32: *const f32,
        rope_96_seq_f32: *const f32,
        inv_perm_seq_to_mod: *const i32,
        q_rope_seq_bf16: *mut u16,
        k_rope_seq_bf16: *mut u16,
        v_seq_bf16: *mut u16,
        rows: i64,
        num_heads_q: i32,
        num_heads_kv: i32,
        num_modalities: i32,
        mod0_end: i64,
        mod1_end: i64,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_grouped_rms_norm_bf16(
        x_bf16: *const u16,
        weight_f32: *const f32,
        out_bf16: *mut u16,
        rows: i64,
        dim: i32,
        num_modalities: i32,
        mod0_end: i64,
        mod1_end: i64,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_grouped_rms_norm_f32(
        x_bf16: *const u16,
        weight_f32: *const f32,
        out_f32: *mut f32,
        rows: i64,
        num_heads: i32,
        head_dim: i32,
        num_modalities: i32,
        mod0_end: i64,
        mod1_end: i64,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_partial_rope_96_128_bf16(
        qk_f32: *const f32,
        rope_96_f32: *const f32,
        out_bf16: *mut u16,
        rows: i64,
        num_heads: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_swiglu7_bf16(
        gate_up_bf16: *const u16,
        out_bf16: *mut u16,
        rows: i64,
        inter_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_attn_sink_rescale_and_gate_bf16(
        attn_seq_bf16: *const u16,
        lse_seq_f32: *const f32,
        sinks_f32: *const f32,
        gate_mod_f32: *const f32,
        perm_mod_to_seq: *const i32,
        out_mod_bf16: *mut u16,
        rows: i64,
        valid_rows: i64,
        num_heads: i32,
        head_dim: i32,
        apply_sink_rescale: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_preadapter_time_overwrite_bf16(
        hidden_bf16: *mut u16,
        raw_t_f32: *const f32,
        rows: i64,
        valid_rows: i64,
        wide_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_stream_edit_prepare_f32(
        x_clean: *const f32,
        x_state: *const f32,
        r_mask: *const f32,
        sigma_i: f32,
        x_tilde_out: *mut f32,
        t_tok_out: *mut f32,
        num_tokens: i64,
        channels: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_stream_edit_advance_f32(
        x_clean: *const f32,
        x_state: *const f32,
        x_tilde: *const f32,
        velocity: *const f32,
        r_mask: *const f32,
        sigma_i: f32,
        delta_sigma: f32,
        x_next_out: *mut f32,
        num_tokens: i64,
        channels: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_ops_abi_sizes(
        out_abi_version: *mut u32,
        out_span_size: *mut u32,
        out_head_size: *mut u32,
        out_status_size: *mut u32,
        out_desc_size: *mut u32,
    );

    // Blackwell FP8 / SageAttention2++ Smooth-K & NVFP4 Q/K/V transport & attention kernels
    pub fn magi2_smooth_k_mean_bf16(
        k_bf16: *const u16,
        k_mean_f32: *mut f32,
        rows: i64,
        valid_rows: i64,
        num_heads: i32,
        head_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_quant_qkv_fp8_e4m3_bf16(
        src_bf16: *const u16,
        channel_mean_f32: *const f32,
        dst_fp8: *mut u8,
        scales_f32: *mut f32,
        rows: i64,
        valid_rows: i64,
        num_heads: i32,
        head_dim: i32,
        block_size: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_dequant_qkv_fp8_e4m3_bf16(
        src_fp8: *const u8,
        scales_f32: *const f32,
        channel_mean_f32: *const f32,
        dst_bf16: *mut u16,
        rows: i64,
        valid_rows: i64,
        num_heads: i32,
        head_dim: i32,
        block_size: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_quant_qkv_nvfp4_bf16(
        src_bf16: *const u16,
        channel_mean_f32: *const f32,
        dst_nvfp4: *mut u8,
        block_scales_ue4m3: *mut u8,
        outer_scales_f32: *mut f32,
        rows: i64,
        valid_rows: i64,
        num_heads: i32,
        head_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_dequant_qkv_nvfp4_bf16(
        src_nvfp4: *const u8,
        block_scales_ue4m3: *const u8,
        outer_scales_f32: *const f32,
        channel_mean_f32: *const f32,
        dst_bf16: *mut u16,
        rows: i64,
        valid_rows: i64,
        num_heads: i32,
        head_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_quant_attn_sink_shift_f32(
        q_bf16: *const u16,
        k_mean_f32: *const f32,
        sinks_f32: *const f32,
        sinks_eff_f32: *mut f32,
        rows: i64,
        valid_rows: i64,
        num_heads_q: i32,
        num_heads_kv: i32,
        head_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_quant_attn_abi_info(
        out_abi_version: *mut u32,
        out_fp8_default_block: *mut u32,
        out_nvfp4_group_size: *mut u32,
    );
}

/// Verified C-vs-Rust ABI geometry snapshot for `MagiMoeV1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaOpsAbiSizes {
    pub abi_version: u32,
    pub span_size: u32,
    pub head_size: u32,
    pub status_size: u32,
    pub desc_size: u32,
}

impl CudaOpsAbiSizes {
    pub fn rust_expected() -> Self {
        Self {
            abi_version: magi2_core::MAGI_MOE_V1_ABI_VERSION,
            span_size: std::mem::size_of::<magi2_core::MagiMoeV1RowSpan>() as u32,
            head_size: std::mem::size_of::<magi2_core::MagiMoeV1HeadRecord>() as u32,
            status_size: std::mem::size_of::<magi2_core::MagiMoeV1DeviceStatus>() as u32,
            desc_size: std::mem::size_of::<magi2_core::MagiMoeV1Descriptor>() as u32,
        }
    }

    #[cfg(feature = "cuda-ops")]
    pub fn query_native() -> Self {
        let mut s = Self {
            abi_version: 0,
            span_size: 0,
            head_size: 0,
            status_size: 0,
            desc_size: 0,
        };
        // SAFETY: all output pointers point to initialized stack locals.
        unsafe {
            magi2_ops_abi_sizes(
                &mut s.abi_version,
                &mut s.span_size,
                &mut s.head_size,
                &mut s.status_size,
                &mut s.desc_size,
            );
        }
        s
    }
}

/// Checks launch dimensions & alignment for device pointers prior to invoking any CUDA op.
pub fn validate_device_launch_args(
    op: &'static str,
    rows: i64,
    dim: i32,
    ptrs: &[u64],
) -> Result<(), DitError> {
    if rows < 0 || dim <= 0 {
        return Err(DitError::InvalidArgument(format!(
            "{op}: invalid rows={rows} dim={dim}"
        )));
    }
    if rows == 0 {
        return Ok(());
    }
    for (idx, &p) in ptrs.iter().enumerate() {
        if p == 0 {
            return Err(DitError::InvalidArgument(format!(
                "{op}: null device pointer at arg {idx}"
            )));
        }
    }
    Ok(())
}

/// Launches `magi2_swiglu7_bf16` on `stream` when `cuda-ops` feature is compiled in.
///
/// # Safety
/// Caller must guarantee `gate_up_bf16` has `rows * 2 * inter_dim` BF16 elements and
/// `out_bf16` has `rows * inter_dim` BF16 elements resident on the current CUDA device.
#[cfg(feature = "cuda-ops")]
pub unsafe fn launch_swiglu7_bf16(
    gate_up_bf16: *const u16,
    out_bf16: *mut u16,
    rows: i64,
    inter_dim: i32,
    stream: *mut c_void,
) -> Result<(), DitError> {
    crate::cuda_runtime::validate_non_null_stream("magi2_swiglu7_bf16", stream)?;
    validate_device_launch_args(
        "magi2_swiglu7_bf16",
        rows,
        inter_dim,
        &[gate_up_bf16 as u64, out_bf16 as u64],
    )?;
    let rc = magi2_swiglu7_bf16(gate_up_bf16, out_bf16, rows, inter_dim, stream);
    if rc != 0 {
        return Err(DitError::CudaOpFailed {
            op: "magi2_swiglu7_bf16",
            code: rc,
        });
    }
    Ok(())
}

#[cfg(not(feature = "cuda-ops"))]
pub fn cuda_ops_linked() -> bool {
    let _ = std::ptr::null::<c_void>();
    false
}

#[cfg(feature = "cuda-ops")]
pub fn cuda_ops_linked() -> bool {
    true
}

/// Verified C-vs-Rust ABI constants for `magi2_quant_attn.cu`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantAttnAbiInfo {
    pub abi_version: u32,
    pub fp8_default_block: u32,
    pub nvfp4_group_size: u32,
}

impl QuantAttnAbiInfo {
    pub fn rust_expected() -> Self {
        Self {
            abi_version: magi2_core::QUANT_ATTN_ABI_VERSION,
            fp8_default_block: magi2_core::FP8_DEFAULT_BLOCK_SIZE as u32,
            nvfp4_group_size: magi2_core::NVFP4_ATTN_GROUP_SIZE as u32,
        }
    }

    #[cfg(feature = "cuda-ops")]
    pub fn query_native() -> Self {
        let mut info = Self {
            abi_version: 0,
            fp8_default_block: 0,
            nvfp4_group_size: 0,
        };
        // SAFETY: output pointers point to initialized stack locals.
        unsafe {
            magi2_quant_attn_abi_info(
                &mut info.abi_version,
                &mut info.fp8_default_block,
                &mut info.nvfp4_group_size,
            );
        }
        info
    }
}

/// Safe device launcher for `magi2_quant_qkv_fp8_e4m3_bf16` when `cuda-ops` is enabled.
///
/// # Safety
/// Device pointers must be valid allocations on the active CUDA device for the given geometry.
#[cfg(feature = "cuda-ops")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_quant_qkv_fp8_e4m3_bf16(
    src_bf16: *const u16,
    channel_mean_f32: *const f32,
    dst_fp8: *mut u8,
    scales_f32: *mut f32,
    rows: i64,
    valid_rows: i64,
    num_heads: i32,
    head_dim: i32,
    block_size: i32,
    stream: *mut c_void,
) -> Result<(), DitError> {
    crate::cuda_runtime::validate_non_null_stream("magi2_quant_qkv_fp8_e4m3_bf16", stream)?;
    validate_device_launch_args(
        "magi2_quant_qkv_fp8_e4m3_bf16",
        rows,
        head_dim,
        &[src_bf16 as u64, dst_fp8 as u64, scales_f32 as u64],
    )?;
    let rc = magi2_quant_qkv_fp8_e4m3_bf16(
        src_bf16,
        channel_mean_f32,
        dst_fp8,
        scales_f32,
        rows,
        valid_rows,
        num_heads,
        head_dim,
        block_size,
        stream,
    );
    if rc != 0 {
        return Err(DitError::CudaOpFailed {
            op: "magi2_quant_qkv_fp8_e4m3_bf16",
            code: rc,
        });
    }
    Ok(())
}

/// Safe device launcher for `magi2_dequant_qkv_fp8_e4m3_bf16` when `cuda-ops` is enabled.
///
/// # Safety
/// Device pointers must be valid allocations on the active CUDA device for the given geometry.
#[cfg(feature = "cuda-ops")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_dequant_qkv_fp8_e4m3_bf16(
    src_fp8: *const u8,
    scales_f32: *const f32,
    channel_mean_f32: *const f32,
    dst_bf16: *mut u16,
    rows: i64,
    valid_rows: i64,
    num_heads: i32,
    head_dim: i32,
    block_size: i32,
    stream: *mut c_void,
) -> Result<(), DitError> {
    crate::cuda_runtime::validate_non_null_stream("magi2_dequant_qkv_fp8_e4m3_bf16", stream)?;
    validate_device_launch_args(
        "magi2_dequant_qkv_fp8_e4m3_bf16",
        rows,
        head_dim,
        &[src_fp8 as u64, scales_f32 as u64, dst_bf16 as u64],
    )?;
    let rc = magi2_dequant_qkv_fp8_e4m3_bf16(
        src_fp8,
        scales_f32,
        channel_mean_f32,
        dst_bf16,
        rows,
        valid_rows,
        num_heads,
        head_dim,
        block_size,
        stream,
    );
    if rc != 0 {
        return Err(DitError::CudaOpFailed {
            op: "magi2_dequant_qkv_fp8_e4m3_bf16",
            code: rc,
        });
    }
    Ok(())
}

/// Safe device launcher for `magi2_quant_qkv_nvfp4_bf16` when `cuda-ops` is enabled.
///
/// # Safety
/// Device pointers must be valid allocations on the active CUDA device for the given geometry.
#[cfg(feature = "cuda-ops")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_quant_qkv_nvfp4_bf16(
    src_bf16: *const u16,
    channel_mean_f32: *const f32,
    dst_nvfp4: *mut u8,
    block_scales_ue4m3: *mut u8,
    outer_scales_f32: *mut f32,
    rows: i64,
    valid_rows: i64,
    num_heads: i32,
    head_dim: i32,
    stream: *mut c_void,
) -> Result<(), DitError> {
    crate::cuda_runtime::validate_non_null_stream("magi2_quant_qkv_nvfp4_bf16", stream)?;
    validate_device_launch_args(
        "magi2_quant_qkv_nvfp4_bf16",
        rows,
        head_dim,
        &[
            src_bf16 as u64,
            dst_nvfp4 as u64,
            block_scales_ue4m3 as u64,
            outer_scales_f32 as u64,
        ],
    )?;
    let rc = magi2_quant_qkv_nvfp4_bf16(
        src_bf16,
        channel_mean_f32,
        dst_nvfp4,
        block_scales_ue4m3,
        outer_scales_f32,
        rows,
        valid_rows,
        num_heads,
        head_dim,
        stream,
    );
    if rc != 0 {
        return Err(DitError::CudaOpFailed {
            op: "magi2_quant_qkv_nvfp4_bf16",
            code: rc,
        });
    }
    Ok(())
}

/// Safe device launcher for `magi2_dequant_qkv_nvfp4_bf16` when `cuda-ops` is enabled.
///
/// # Safety
/// Device pointers must be valid allocations on the active CUDA device for the given geometry.
#[cfg(feature = "cuda-ops")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_dequant_qkv_nvfp4_bf16(
    src_nvfp4: *const u8,
    block_scales_ue4m3: *const u8,
    outer_scales_f32: *const f32,
    channel_mean_f32: *const f32,
    dst_bf16: *mut u16,
    rows: i64,
    valid_rows: i64,
    num_heads: i32,
    head_dim: i32,
    stream: *mut c_void,
) -> Result<(), DitError> {
    crate::cuda_runtime::validate_non_null_stream("magi2_dequant_qkv_nvfp4_bf16", stream)?;
    validate_device_launch_args(
        "magi2_dequant_qkv_nvfp4_bf16",
        rows,
        head_dim,
        &[
            src_nvfp4 as u64,
            block_scales_ue4m3 as u64,
            outer_scales_f32 as u64,
            dst_bf16 as u64,
        ],
    )?;
    let rc = magi2_dequant_qkv_nvfp4_bf16(
        src_nvfp4,
        block_scales_ue4m3,
        outer_scales_f32,
        channel_mean_f32,
        dst_bf16,
        rows,
        valid_rows,
        num_heads,
        head_dim,
        stream,
    );
    if rc != 0 {
        return Err(DitError::CudaOpFailed {
            op: "magi2_dequant_qkv_nvfp4_bf16",
            code: rc,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rust_abi_sizes_match_frozen_contract() {
        let exp = CudaOpsAbiSizes::rust_expected();
        assert_eq!(exp.abi_version, 1);
        assert_eq!(exp.span_size, 32);
        assert_eq!(exp.head_size, 88);
        assert_eq!(exp.status_size, 32);
        assert_eq!(exp.desc_size, 1528);
        let qexp = QuantAttnAbiInfo::rust_expected();
        assert_eq!(qexp.abi_version, 1);
        assert_eq!(qexp.fp8_default_block, 128);
        assert_eq!(qexp.nvfp4_group_size, 16);
        #[cfg(feature = "cuda-ops")]
        {
            assert_eq!(CudaOpsAbiSizes::query_native(), exp);
            assert_eq!(QuantAttnAbiInfo::query_native(), qexp);
        }
    }
}
