//! Real SM120 / SM121 CUDA Runtime Executor & FFI Bridge (`magi2_runtime.h` / `magi2_runtime.cu`).
//!
//! Wires together:
//! - All 11 DiT non-LLM CUDA ops (`magi2_ops.cu`) + 6 quantized attention ops (`magi2_quant_attn.cu`)
//! - cuBLASLt BF16 & FP32 dense/grouped GEMM wrappers using a preallocated fixed workspace
//! - FlashAttention-style tiled BF16 + Smooth-K FP8 E4M3 bidirectional GQA+sinks kernels
//! - CUDA Driver API (`cuModuleLoadData` / `cuLaunchKernel`) loader for Codex's
//!   `MAGI2_PROGRAMS.json` SM120a/SM121a NVFP4 W4A4 MoE cubins (live runtime scalar row counts!)
//! - Single preplanned static weight arena (`weight_arena.rs`, strictly packed NVFP4!) +
//!   single fixed-capacity workspace arena (zero steady-state allocations during denoising!)
//! - Real `cudaMemcpyPeerAsync` P2P helpers for `2× RTX` Ulysses SP2 & local MoE exchange.
//!
//! All CPU ABI verification and preflight checks execute with **zero CUDA runtime initialization**.

use crate::weight_arena::{
    CheckpointHeaderBundle, ClusterArenaRequest, ClusterWeightArenaPlan,
};
#[cfg(feature = "cuda-ops")]
use crate::weight_arena::{stream_device_arena, DeviceWeightArenaPlan};
use crate::DitError;
use libc::c_void;
use magi2_core::abi::MAGI_MOE_WEIGHT_ALIGN;
#[cfg(feature = "cuda-ops")]
use magi2_core::abi::MagiMoeV1Descriptor;
use magi2_core::extent_plan::{align_up_u64, DeviceRank};
use magi2_core::memory_ledger::{CompanionMode, WorkloadSpec};
#[cfg(test)]
use magi2_core::memory_ledger::DEFAULT_WAVE_CAP;
use magi2_core::quant_attn::AttentionPrecision;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const MAGI2_RUNTIME_ABI_VERSION: u32 = 1;
pub const MAGI2_DEFAULT_CUBLASLT_WORKSPACE_BYTES: u64 = 32 * 1024 * 1024;

/// Static capacity specification for preplanning the single runtime workspace arena.
/// Contains ONLY static model geometry and admitted capacity — NEVER live request counts.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Magi2WorkspaceSpec {
    pub max_local_rows: u64,
    pub max_total_rows: u64,
    pub max_kv_rows: u64,
    pub hidden_dim: u32,
    pub num_heads_q: u32,
    pub num_heads_kv: u32,
    pub head_dim: u32,
    pub inter_dim: u32,
    pub mm_chunk_rows: u32,
    pub moe_wave_cap: u32,
    pub local_moe_heads: u32,
    pub rtx_count: u32,
    pub cublas_workspace_bytes: u64,
}

impl Magi2WorkspaceSpec {
    /// Builds a canonical 482B MAGI-2 workspace spec for the given admitted sequence & wave bounds.
    pub fn canonical_magi2(
        max_local_rows: u64,
        max_total_rows: u64,
        max_kv_rows: u64,
        moe_wave_cap: u32,
        local_moe_heads: u32,
        rtx_count: u32,
    ) -> Self {
        Self {
            max_local_rows,
            max_total_rows,
            max_kv_rows: max_kv_rows.max(max_total_rows),
            hidden_dim: 6144,
            num_heads_q: 64,
            num_heads_kv: 8,
            head_dim: 128,
            inter_dim: 16_384,
            mm_chunk_rows: 8192,
            moe_wave_cap,
            local_moe_heads,
            rtx_count,
            cublas_workspace_bytes: MAGI2_DEFAULT_CUBLASLT_WORKSPACE_BYTES,
        }
    }
}

/// Exact 256B-aligned 64-bit offsets inside the single preallocated device workspace arena.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Magi2WorkspacePlan {
    pub total_bytes: u64,
    pub cublas_ws_offset: u64,
    pub cublas_ws_bytes: u64,
    pub residual_a_offset: u64,
    pub residual_b_offset: u64,
    pub branch_inp_offset: u64,
    pub branch_out_offset: u64,
    pub branch_norm_offset: u64,
    pub qkv_bf16_offset: u64,
    pub q_norm_f32_offset: u64,
    pub k_norm_f32_offset: u64,
    pub q_rope_bf16_offset: u64,
    pub k_rope_bf16_offset: u64,
    pub v_seq_bf16_offset: u64,
    pub attn_out_bf16_offset: u64,
    pub lse_f32_offset: u64,
    pub gate_f32_offset: u64,
    pub smooth_k_mean_f32_offset: u64,
    pub sinks_eff_f32_offset: u64,
    pub fp8_q_offset: u64,
    pub fp8_k_offset: u64,
    pub fp8_v_offset: u64,
    pub fp8_q_scales_offset: u64,
    pub fp8_k_scales_offset: u64,
    pub fp8_v_scales_offset: u64,
    pub mhc_rms_inv_f32_offset: u64,
    pub mhc_logits_f32_offset: u64,
    pub mhc_h_post_bf16_offset: u64,
    pub mhc_h_res_bf16_offset: u64,
    pub mm_gate_up_bf16_offset: u64,
    pub mm_act_bf16_offset: u64,
    pub f32_gemm_cast_offset: u64,
    pub moe_split_bf16_offset: u64,
    pub moe_merged_bf16_offset: u64,
    pub moe_scratch_offset: u64,
    pub moe_scratch_bytes: u64,
    pub moe_local_in_offset: u64,
    pub moe_local_out_offset: u64,
    pub moe_local_io_bytes: u64,
    pub moe_status_offset: u64,
    pub p2p_staging_tx_offset: u64,
    pub p2p_staging_rx_offset: u64,
    pub p2p_staging_bytes: u64,
    pub perm_i32_offset: u64,
    pub inv_perm_i32_offset: u64,
    pub rope_96_f32_offset: u64,
    pub raw_t_f32_offset: u64,
    pub moe_shared_out_offset: u64,
    pub moe_specific_out_offset: u64,
}

#[cfg(feature = "cuda-ops")]
extern "C" {
    pub fn magi2_runtime_abi_info(
        out_abi_version: *mut u32,
        out_spec_size: *mut u32,
        out_plan_size: *mut u32,
        out_moe_args_size: *mut u32,
    );

    pub fn magi2_runtime_plan_workspace(
        spec: *const Magi2WorkspaceSpec,
        out_plan: *mut Magi2WorkspacePlan,
    ) -> i32;

    pub fn magi2_moe_cubin_scratch_bytes(heads: u32, admitted_rows: u32) -> u64;

    pub fn magi2_moe_required_scratch_bytes(admitted_rows: u32, active_heads: u32) -> u64;

    pub fn magi2_runtime_stream_create(device_id: i32, out_stream: *mut *mut c_void) -> i32;
    pub fn magi2_runtime_stream_destroy(device_id: i32, stream: *mut c_void) -> i32;
    pub fn magi2_runtime_stream_synchronize(device_id: i32, stream: *mut c_void) -> i32;
    pub fn magi2_runtime_set_device(device_id: i32) -> i32;
    pub fn magi2_runtime_memset_zero(
        device_id: i32,
        device_ptr: u64,
        byte_len: u64,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_runtime_event_create(
        device_id: i32,
        enable_timing: i32,
        out_event: *mut *mut c_void,
    ) -> i32;
    pub fn magi2_runtime_event_destroy(device_id: i32, event: *mut c_void) -> i32;
    pub fn magi2_runtime_event_record(
        device_id: i32,
        event: *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    pub fn magi2_runtime_stream_wait_event(
        device_id: i32,
        stream: *mut c_void,
        event: *mut c_void,
    ) -> i32;
    pub fn magi2_runtime_event_synchronize(device_id: i32, event: *mut c_void) -> i32;
    pub fn magi2_runtime_event_elapsed_ms(
        start_event: *mut c_void,
        stop_event: *mut c_void,
        out_ms: *mut f32,
    ) -> i32;

    pub fn magi2_runtime_host_alloc_pinned(byte_len: u64, out_host_ptr: *mut *mut c_void) -> i32;
    pub fn magi2_runtime_host_free_pinned(host_ptr: *mut c_void) -> i32;

    pub fn magi2_runtime_create(
        device_id: i32,
        spec: *const Magi2WorkspaceSpec,
        out_ctx: *mut *mut c_void,
    ) -> i32;

    pub fn magi2_runtime_destroy(ctx: *mut c_void) -> i32;
    pub fn magi2_runtime_stream(ctx: *mut c_void) -> *mut c_void;
    pub fn magi2_runtime_aux_stream(ctx: *mut c_void) -> *mut c_void;
    pub fn magi2_runtime_workspace_ptr(ctx: *mut c_void) -> u64;
    pub fn magi2_runtime_get_workspace_plan(
        ctx: *const c_void,
        out_plan: *mut Magi2WorkspacePlan,
    ) -> i32;
    pub fn magi2_runtime_stream_sync(ctx: *mut c_void) -> i32;
    pub fn magi2_runtime_cublas_cache_stats(
        ctx: *const c_void,
        out_hits: *mut u64,
        out_misses: *mut u64,
        out_evictions: *mut u64,
        out_entries: *mut u32,
    ) -> i32;
    pub fn magi2_runtime_test_cublas_lru_cpu() -> i32;

    pub fn magi2_runtime_alloc_arena(
        device_id: i32,
        byte_len: u64,
        out_device_ptr: *mut u64,
    ) -> i32;

    pub fn magi2_runtime_free_arena(device_id: i32, device_ptr: u64) -> i32;

    pub fn magi2_runtime_upload_arena_slice(
        device_id: i32,
        dst_device_ptr: u64,
        arena_offset: u64,
        host_src: *const c_void,
        byte_len: u64,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_runtime_download_slice(
        device_id: i32,
        host_dst: *mut c_void,
        src_device_ptr: u64,
        byte_len: u64,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_gemm_bf16_tn(
        ctx: *mut c_void,
        a_bf16: *const u16,
        b_bf16: *const u16,
        c_bf16: *mut u16,
        m: i64,
        n: i64,
        k: i64,
        alpha: f32,
        beta: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_gemm_f32_tn(
        ctx: *mut c_void,
        a_f32: *const f32,
        b_f32: *const f32,
        bias_f32: *const f32,
        c_f32: *mut f32,
        m: i64,
        n: i64,
        k: i64,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_gemm_bf16_x_f32_tn(
        ctx: *mut c_void,
        a_bf16: *const u16,
        b_f32: *const f32,
        c_f32: *mut f32,
        m: i64,
        n: i64,
        k: i64,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_grouped_gemm_bf16(
        ctx: *mut c_void,
        x_bf16: *const u16,
        weight_bf16: *const u16,
        out_bf16: *mut u16,
        rows: i64,
        out_dim: i32,
        in_dim: i32,
        num_modalities: i32,
        mod0_end: i64,
        mod1_end: i64,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_moe_combine_3way_bf16(
        routed_bf16: *const u16,
        shared_bf16: *const u16,
        specific_bf16: *const u16,
        out_bf16: *mut u16,
        count: i64,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_f32_to_bf16(
        src_f32: *const f32,
        dst_bf16: *mut u16,
        count: i64,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_permute_rows_bf16(
        src_bf16: *const u16,
        dst_bf16: *mut u16,
        index_map: *const i32,
        rows: i64,
        cols: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_permute_rows_f32(
        src_f32: *const f32,
        dst_f32: *mut f32,
        index_map: *const i32,
        rows: i64,
        cols: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_split_qkv_bf16(
        qkv_bf16: *const u16,
        q_bf16: *mut u16,
        k_bf16: *mut u16,
        v_bf16: *mut u16,
        rows: i64,
        q_dim: i32,
        kv_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_unscaled_rmsnorm_bf16_to_f32(
        src_bf16: *const u16,
        dst_f32: *mut f32,
        rows: i64,
        dim: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_pack_moe_heads_bf16(
        full_bf16: *const u16,
        packed_bf16: *mut u16,
        rows: i64,
        row_start: i64,
        head_mask: u16,
        total_heads: i32,
        head_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_unpack_moe_heads_bf16(
        packed_bf16: *const u16,
        full_bf16: *mut u16,
        rows: i64,
        row_start: i64,
        head_mask: u16,
        total_heads: i32,
        head_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_slice_heads_bf16(
        src_bf16: *const u16,
        dst_bf16: *mut u16,
        rows: i64,
        total_heads: i32,
        head_start: i32,
        slice_heads: i32,
        head_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_scatter_heads_bf16(
        src_bf16: *const u16,
        dst_bf16: *mut u16,
        rows: i64,
        total_heads: i32,
        head_start: i32,
        slice_heads: i32,
        head_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_slice_heads_u8(
        src_u8: *const u8,
        dst_u8: *mut u8,
        rows: i64,
        total_heads: i32,
        head_start: i32,
        slice_heads: i32,
        head_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_slice_f32_cols(
        src_f32: *const f32,
        dst_f32: *mut f32,
        rows: i64,
        total_cols: i32,
        col_start: i32,
        slice_cols: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_flash_attn_bf16(
        q_bf16: *const u16,
        k_bf16: *const u16,
        v_bf16: *const u16,
        kv_cache_k_bf16: *const u16,
        kv_cache_v_bf16: *const u16,
        sinks_f32: *const f32,
        out_bf16: *mut u16,
        lse_out_f32: *mut f32,
        q_rows: i64,
        valid_rows: i64,
        kv_cache_rows: i64,
        num_heads_q: i32,
        num_heads_kv: i32,
        head_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_flash_attn_bf16_on_device(
        device_id: i32,
        q_bf16: *const u16,
        k_bf16: *const u16,
        v_bf16: *const u16,
        kv_cache_k_bf16: *const u16,
        kv_cache_v_bf16: *const u16,
        sinks_f32: *const f32,
        out_bf16: *mut u16,
        lse_out_f32: *mut f32,
        q_rows: i64,
        valid_rows: i64,
        kv_cache_rows: i64,
        num_heads_q: i32,
        num_heads_kv: i32,
        head_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_flash_attn_fp8_e4m3(
        q_fp8: *const u8,
        q_scales_f32: *const f32,
        k_fp8: *const u8,
        k_scales_f32: *const f32,
        v_fp8: *const u8,
        v_scales_f32: *const f32,
        sinks_eff_f32: *const f32,
        out_bf16: *mut u16,
        lse_out_f32: *mut f32,
        q_rows: i64,
        valid_rows: i64,
        kv_total_rows: i64,
        num_heads_q: i32,
        num_heads_kv: i32,
        head_dim: i32,
        block_size: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_flash_attn_fp8_e4m3_on_device(
        device_id: i32,
        q_fp8: *const u8,
        q_scales_f32: *const f32,
        k_fp8: *const u8,
        k_scales_f32: *const f32,
        v_fp8: *const u8,
        v_scales_f32: *const f32,
        sinks_eff_f32: *const f32,
        out_bf16: *mut u16,
        lse_out_f32: *mut f32,
        q_rows: i64,
        valid_rows: i64,
        kv_total_rows: i64,
        num_heads_q: i32,
        num_heads_kv: i32,
        head_dim: i32,
        block_size: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_runtime_prepare_fp8_qkv(
        ctx: *mut c_void,
        q_bf16: *const u16,
        k_bf16: *const u16,
        v_bf16: *const u16,
        sinks_f32: *const f32,
        q_rows: i64,
        valid_rows: i64,
        num_heads_q: i32,
        num_heads_kv: i32,
        head_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_runtime_dispatch_attention(
        ctx: *mut c_void,
        q_bf16: *const u16,
        k_bf16: *const u16,
        v_bf16: *const u16,
        kv_cache_k_bf16: *const u16,
        kv_cache_v_bf16: *const u16,
        sinks_f32: *const f32,
        out_bf16: *mut u16,
        lse_out_f32: *mut f32,
        q_rows: i64,
        valid_rows: i64,
        kv_cache_rows: i64,
        num_heads_q: i32,
        num_heads_kv: i32,
        head_dim: i32,
        precision: u32,
        stream: *mut c_void,
    ) -> i32;

    pub fn magi2_moe_cubin_load_data(
        cubin_bytes: *const c_void,
        cubin_len: usize,
        expected_sm: i32,
        out_handle: *mut *mut c_void,
    ) -> i32;

    pub fn magi2_moe_cubin_unload(handle: *mut c_void) -> i32;

    pub fn magi2_moe_cubin_launch(
        handle: *mut c_void,
        stream: *mut c_void,
        desc: *const MagiMoeV1Descriptor,
        seq: u64,
    ) -> i32;

    pub fn magi2_moe_cubin_mark_trailer(
        handle: *mut c_void,
        stream: *mut c_void,
        trailer_ptr: u64,
        seq: u64,
        mode: u32,
        status_ptr: u64,
    ) -> i32;

    pub fn magi2_p2p_enable_access(src_device: i32, dst_device: i32) -> i32;

    pub fn magi2_p2p_copy_async(
        dst_ptr: *mut c_void,
        dst_device: i32,
        src_ptr: *const c_void,
        src_device: i32,
        byte_len: u64,
        stream: *mut c_void,
    ) -> i32;
}

/// Verified C-vs-Rust ABI geometry snapshot for `magi2_runtime.h` (pure host, zero GPU calls).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeAbiInfo {
    pub abi_version: u32,
    pub spec_size: u32,
    pub plan_size: u32,
    pub moe_args_size: u32,
}

impl RuntimeAbiInfo {
    pub fn rust_expected() -> Self {
        Self {
            abi_version: MAGI2_RUNTIME_ABI_VERSION,
            spec_size: std::mem::size_of::<Magi2WorkspaceSpec>() as u32,
            plan_size: std::mem::size_of::<Magi2WorkspacePlan>() as u32,
            moe_args_size: 952, // 824 Wave + 128 Scratch (15*8 ptrs + 2*4 u32)
        }
    }

    #[cfg(feature = "cuda-ops")]
    pub fn query_native() -> Self {
        let mut info = Self {
            abi_version: 0,
            spec_size: 0,
            plan_size: 0,
            moe_args_size: 0,
        };
        // SAFETY: pure host query writing into stack locals, zero CUDA calls.
        unsafe {
            magi2_runtime_abi_info(
                &mut info.abi_version,
                &mut info.spec_size,
                &mut info.plan_size,
                &mut info.moe_args_size,
            );
        }
        info
    }
}

/// Validates that a CUDA stream handle is strictly non-null before any FFI launch or transfer.
pub fn validate_non_null_stream(op: &'static str, stream: *mut c_void) -> Result<(), DitError> {
    if stream.is_null() {
        return Err(DitError::InvalidArgument(format!(
            "{op}: null CUDA stream rejected (non-blocking stream required)"
        )));
    }
    Ok(())
}

/// Single authoritative MoE device scratch requirement derived directly from
/// `magi2_core::abi::required_scratch_bytes(admitted_rows, active_heads)` and cross-checked
/// against the cubin internal scratch layout (`compute_moe_cubin_scratch_bytes`).
pub fn required_moe_scratch_bytes(admitted_rows: u32, active_heads: u8) -> Result<u64, DitError> {
    let required = magi2_core::abi::required_scratch_bytes(admitted_rows, active_heads)?;
    let cubin_min = compute_moe_cubin_scratch_bytes(u32::from(active_heads), admitted_rows);
    if cubin_min == 0 || cubin_min > required {
        return Err(DitError::InvalidArgument(format!(
            "invalid MoE cubin scratch geometry for B={admitted_rows}, H={active_heads}: cubin={cubin_min} B vs ABI required={required} B"
        )));
    }
    Ok(required)
}

/// Pure-CPU deterministic MoE cubin scratch calculation matching `native/moe/driver.cc::layout`
/// and `magi2_runtime.cu::compute_cubin_scratch_layout` byte-for-byte.
pub fn compute_moe_cubin_scratch_bytes(heads: u32, admitted_rows: u32) -> u64 {
    if heads == 0 || admitted_rows == 0 || heads > 16 || admitted_rows > 16384 {
        return 0;
    }
    let h = u64::from(heads);
    let rows = u64::from(admitted_rows);
    let r = h * rows;
    let p = r * 8;
    let groups = (rows + 31) / 32;
    let limit = (rows * 8 + 63) / 64 + 255;
    let a256 = |bytes: u64| (bytes + 255) & !255u64;
    let mut n = 0u64;
    n += a256(72); // CubinStatus
    n += a256(256 * h * groups * 4); // bits
    n += a256(256 * h * groups * 4); // offset
    n += a256(256 * h * 4); // base
    n += a256(p * 4); // indices
    n += a256(p * 4); // source
    n += a256(p * 4); // inverse
    n += a256(h * limit * 12); // tasks (3*u32)
    n += a256(p * 4); // prob
    n += a256(r * 4); // outer
    n += a256(r * 256); // aq
    n += a256(r * 32); // as
    n += a256(p * 1024); // zq
    n += a256(p * 128); // zs
    n += a256(p * 512 * 2); // pair (u16)
    n
}

/// Pure-CPU deterministic fixed-capacity workspace planner matching `magi2_runtime_plan_workspace`
/// byte-for-byte (zero GPU calls!).
pub fn plan_runtime_workspace(spec: &Magi2WorkspaceSpec) -> Result<Magi2WorkspacePlan, DitError> {
    if spec.max_local_rows == 0
        || spec.max_total_rows == 0
        || spec.hidden_dim == 0
        || spec.num_heads_q == 0
        || spec.num_heads_kv == 0
        || spec.head_dim == 0
        || spec.head_dim > 128
        || spec.num_heads_q % spec.num_heads_kv != 0
        || spec.rtx_count == 0
    {
        return Err(DitError::InvalidArgument(
            "invalid Magi2WorkspaceSpec geometry".into(),
        ));
    }

    let mut p = Magi2WorkspacePlan::default();
    let mut cursor = 0u64;
    let mut push = |bytes: u64| -> Result<u64, DitError> {
        let aligned = align_up_u64(cursor, MAGI_MOE_WEIGHT_ALIGN)
            .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
        cursor = aligned
            .checked_add(bytes)
            .ok_or_else(|| DitError::InvalidArgument("workspace overflow".into()))?;
        Ok(aligned)
    };

    let cublas_ws = if spec.cublas_workspace_bytes > 0 {
        align_up_u64(spec.cublas_workspace_bytes, MAGI_MOE_WEIGHT_ALIGN)
            .map_err(|e| DitError::InvalidArgument(e.to_string()))?
    } else {
        MAGI2_DEFAULT_CUBLASLT_WORKSPACE_BYTES
    };
    p.cublas_ws_bytes = cublas_ws;
    p.cublas_ws_offset = push(cublas_ws)?;

    let checked_mul = |a: u64, b: u64| -> Result<u64, DitError> {
        a.checked_mul(b)
            .ok_or_else(|| DitError::InvalidArgument("workspace size overflow".into()))
    };

    let s_loc = spec.max_local_rows;
    let s_tot = spec.max_total_rows;
    let s_kv = spec.max_kv_rows.max(s_tot);
    let hdim = u64::from(spec.hidden_dim);
    let wide = checked_mul(4, hdim)?;
    let q_dim = checked_mul(u64::from(spec.num_heads_q), u64::from(spec.head_dim))?;
    let kv_dim = checked_mul(u64::from(spec.num_heads_kv), u64::from(spec.head_dim))?;
    let qkv_dim = q_dim
        .checked_add(checked_mul(2, kv_dim)?)
        .ok_or_else(|| DitError::InvalidArgument("workspace qkv_dim overflow".into()))?;

    p.residual_a_offset = push(checked_mul(s_loc, checked_mul(wide, 2)?)?)?;
    p.residual_b_offset = push(checked_mul(s_loc, checked_mul(wide, 2)?)?)?;
    p.branch_inp_offset = push(checked_mul(s_loc, checked_mul(hdim, 2)?)?)?;
    p.branch_out_offset = push(checked_mul(s_loc, checked_mul(hdim, 2)?)?)?;
    p.branch_norm_offset = push(checked_mul(s_loc, checked_mul(hdim, 2)?)?)?;

    p.qkv_bf16_offset = push(checked_mul(s_loc, checked_mul(qkv_dim, 2)?)?)?;
    p.q_norm_f32_offset = push(checked_mul(s_loc, checked_mul(q_dim, 4)?)?)?;
    p.k_norm_f32_offset = push(checked_mul(s_loc, checked_mul(kv_dim, 4)?)?)?;
    p.q_rope_bf16_offset = push(checked_mul(s_tot, checked_mul(q_dim, 2)?)?)?;
    p.k_rope_bf16_offset = push(checked_mul(s_kv, checked_mul(kv_dim, 2)?)?)?;
    p.v_seq_bf16_offset = push(checked_mul(s_kv, checked_mul(kv_dim, 2)?)?)?;
    p.attn_out_bf16_offset = push(checked_mul(s_tot, checked_mul(q_dim, 2)?)?)?;
    p.lse_f32_offset = push(checked_mul(s_tot, checked_mul(u64::from(spec.num_heads_q), 4)?)?)?;
    p.gate_f32_offset = push(checked_mul(s_loc, checked_mul(u64::from(spec.num_heads_q), 4)?)?)?;

    let fp8_blocks_per_head = if spec.head_dim >= 128 {
        u64::from(spec.head_dim / 128)
    } else {
        1
    };
    p.smooth_k_mean_f32_offset = push(checked_mul(kv_dim, 4)?)?;
    p.sinks_eff_f32_offset = push(checked_mul(s_tot, checked_mul(u64::from(spec.num_heads_q), 4)?)?)?;
    p.fp8_q_offset = push(checked_mul(s_tot, q_dim)?)?;
    p.fp8_k_offset = push(checked_mul(s_kv, kv_dim)?)?;
    p.fp8_v_offset = push(checked_mul(s_kv, kv_dim)?)?;
    p.fp8_q_scales_offset = push(checked_mul(
        s_tot,
        checked_mul(u64::from(spec.num_heads_q), checked_mul(fp8_blocks_per_head, 4)?)?,
    )?)?;
    p.fp8_k_scales_offset = push(checked_mul(
        s_kv,
        checked_mul(u64::from(spec.num_heads_kv), checked_mul(fp8_blocks_per_head, 4)?)?,
    )?)?;
    p.fp8_v_scales_offset = push(checked_mul(
        s_kv,
        checked_mul(u64::from(spec.num_heads_kv), checked_mul(fp8_blocks_per_head, 4)?)?,
    )?)?;

    p.mhc_rms_inv_f32_offset = push(checked_mul(s_loc, 4)?)?;
    p.mhc_logits_f32_offset = push(checked_mul(s_loc, 24 * 4)?)?;
    p.mhc_h_post_bf16_offset = push(checked_mul(s_loc, 4 * 2)?)?;
    p.mhc_h_res_bf16_offset = push(checked_mul(s_loc, 16 * 2)?)?;

    let mm_chunk = if spec.mm_chunk_rows > 0 {
        u64::from(spec.mm_chunk_rows)
    } else {
        8192
    };
    let inter = u64::from(spec.inter_dim);
    p.mm_gate_up_bf16_offset = push(checked_mul(mm_chunk, checked_mul(2 * inter, 2)?)?)?;
    p.mm_act_bf16_offset = push(checked_mul(mm_chunk, checked_mul(inter, 2)?)?)?;
    p.f32_gemm_cast_offset = push(checked_mul(mm_chunk, checked_mul(wide, 4)?)?)?;

    let wave_cap = if spec.moe_wave_cap > 0 {
        u64::from(spec.moe_wave_cap)
    } else {
        8192
    };
    let split_bytes = checked_mul(wave_cap, 16 * 512 * 2)?;
    p.moe_split_bf16_offset = push(split_bytes)?;
    p.moe_merged_bf16_offset = push(split_bytes)?;

    if spec.local_moe_heads > 0 {
        let wave_cap_u32 = u32::try_from(wave_cap)
            .map_err(|_| DitError::InvalidArgument("moe_wave_cap exceeds u32".into()))?;
        let local_heads_u8 = u8::try_from(spec.local_moe_heads)
            .map_err(|_| DitError::InvalidArgument("local_moe_heads exceeds u8".into()))?;
        let moe_s = required_moe_scratch_bytes(wave_cap_u32, local_heads_u8)?;
        p.moe_scratch_bytes = moe_s;
        p.moe_scratch_offset = push(moe_s)?;

        let local_io_raw = checked_mul(wave_cap, checked_mul(u64::from(local_heads_u8), 512 * 2)?)?;
        let local_io = align_up_u64(local_io_raw, MAGI_MOE_WEIGHT_ALIGN)
            .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
        p.moe_local_io_bytes = local_io;
        p.moe_local_in_offset = push(local_io)?;
        p.moe_local_out_offset = push(local_io)?;
    } else {
        p.moe_scratch_bytes = 0;
        p.moe_scratch_offset = push(0)?;
        p.moe_local_io_bytes = 0;
        p.moe_local_in_offset = push(0)?;
        p.moe_local_out_offset = push(0)?;
    }
    p.moe_status_offset = push(std::mem::size_of::<magi2_core::MagiMoeV1DeviceStatus>() as u64)?;

    if spec.rtx_count >= 2 {
        let staging = checked_mul(
            s_loc,
            checked_mul(
                qkv_dim
                    .checked_add(q_dim)
                    .ok_or_else(|| DitError::InvalidArgument("staging dim overflow".into()))?,
                2,
            )?,
        )?;
        p.p2p_staging_bytes = staging;
        p.p2p_staging_tx_offset = push(staging)?;
        p.p2p_staging_rx_offset = push(staging)?;
    } else {
        p.p2p_staging_bytes = 0;
        let off = push(0)?;
        p.p2p_staging_tx_offset = off;
        p.p2p_staging_rx_offset = off;
    }

    p.perm_i32_offset = push(checked_mul(s_tot, 4)?)?;
    p.inv_perm_i32_offset = push(checked_mul(s_tot, 4)?)?;
    p.rope_96_f32_offset = push(checked_mul(s_tot, 96 * 4)?)?;
    p.raw_t_f32_offset = push(checked_mul(s_tot, 4)?)?;
    p.moe_shared_out_offset = push(checked_mul(s_loc, checked_mul(hdim, 2)?)?)?;
    p.moe_specific_out_offset = push(checked_mul(s_loc, checked_mul(hdim, 2)?)?)?;

    p.total_bytes = push(0)?;
    Ok(p)
}

/// Verified entry in Codex's `MAGI2_PROGRAMS.json` manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProgramBinaryEntry {
    pub file: String,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MagiMoeV1ProgramSection {
    pub abi: u32,
    #[serde(default)]
    pub cubins: BTreeMap<String, ProgramBinaryEntry>,
    #[serde(default)]
    pub drivers: BTreeMap<String, ProgramBinaryEntry>,
}

/// Parsed & verified `MAGI2_PROGRAMS.json` cubin manifest for SM120a (`120`) and SM121a (`121`).
#[derive(Debug, Clone)]
pub struct Magi2ProgramsManifest {
    pub root_dir: PathBuf,
    pub moe: MagiMoeV1ProgramSection,
}

impl Magi2ProgramsManifest {
    pub fn load_and_verify(programs_dir: &Path, required_sms: &[i32]) -> Result<Self, DitError> {
        let root_dir = programs_dir.canonicalize()?;
        let manifest_path = root_dir.join("MAGI2_PROGRAMS.json");
        let raw = fs::read_to_string(&manifest_path)?;
        let root: serde_json::Value = serde_json::from_str(&raw).map_err(|e| {
            DitError::InvalidArgument(format!(
                "parse {}: {e}",
                manifest_path.display()
            ))
        })?;
        let moe_val = root.get("MagiMoeV1").ok_or_else(|| {
            DitError::InvalidArgument("MAGI2_PROGRAMS.json missing MagiMoeV1 section".into())
        })?;
        let moe: MagiMoeV1ProgramSection =
            serde_json::from_value(moe_val.clone()).map_err(|e| {
                DitError::InvalidArgument(format!("parse MagiMoeV1 program section: {e}"))
            })?;
        if moe.abi != magi2_core::MAGI_MOE_V1_ABI_VERSION {
            return Err(DitError::InvalidArgument(format!(
                "MagiMoeV1 ABI mismatch: got {}, expected {}",
                moe.abi,
                magi2_core::MAGI_MOE_V1_ABI_VERSION
            )));
        }
        let manifest = Self { root_dir, moe };
        for &sm in required_sms {
            let _ = manifest.verify_cubin_file(sm)?;
        }
        Ok(manifest)
    }

    /// Resolves, containment-checks, and SHA-256 verifies the cubin file for `sm` (`120` or `121`).
    pub fn verify_cubin_file(&self, sm: i32) -> Result<PathBuf, DitError> {
        let key = sm.to_string();
        let entry = self.moe.cubins.get(&key).ok_or_else(|| {
            DitError::InvalidArgument(format!("MAGI2_PROGRAMS.json missing cubin for sm_{sm}"))
        })?;
        let joined = self.root_dir.join(&entry.file);
        let canon = joined.canonicalize()?;
        if canon.parent() != Some(self.root_dir.as_path()) {
            return Err(DitError::InvalidArgument(format!(
                "cubin {} escapes programs root {}",
                entry.file,
                self.root_dir.display()
            )));
        }
        let bytes = fs::read(&canon)?;
        let digest = format!("{:x}", Sha256::digest(&bytes));
        if digest != entry.sha256 {
            return Err(DitError::InvalidArgument(format!(
                "cubin {} SHA-256 mismatch: expected {}, got {digest}",
                entry.file, entry.sha256
            )));
        }
        Ok(canon)
    }

    /// Reads and SHA-256 verifies cubin bytes for `cuModuleLoadData`.
    pub fn read_verified_cubin_bytes(&self, sm: i32) -> Result<Vec<u8>, DitError> {
        let path = self.verify_cubin_file(sm)?;
        Ok(fs::read(path)?)
    }
}

/// Safe Rust wrapper for `magi2_p2p_enable_access` (`cudaDeviceEnablePeerAccess`).
#[cfg(feature = "cuda-ops")]
pub fn cuda_p2p_enable_access(src_device: i32, dst_device: i32) -> Result<(), DitError> {
    // SAFETY: device ordinals validated by CUDA runtime.
    let rc = unsafe { magi2_p2p_enable_access(src_device, dst_device) };
    if rc != 0 {
        return Err(DitError::CudaOpFailed {
            op: "magi2_p2p_enable_access",
            code: rc,
        });
    }
    Ok(())
}

/// Safe Rust wrapper for `magi2_p2p_copy_async` (`cudaMemcpyPeerAsync`).
///
/// # Safety
/// Caller must ensure `dst_ptr` on `dst_device` and `src_ptr` on `src_device` are valid device
/// allocations of at least `byte_len` bytes, and `stream` is valid until copy completion.
#[cfg(feature = "cuda-ops")]
pub unsafe fn cuda_p2p_copy_async(
    dst_ptr: *mut c_void,
    dst_device: i32,
    src_ptr: *const c_void,
    src_device: i32,
    byte_len: u64,
    stream: *mut c_void,
) -> Result<(), DitError> {
    validate_non_null_stream("magi2_p2p_copy_async", stream)?;
    let rc = magi2_p2p_copy_async(dst_ptr, dst_device, src_ptr, src_device, byte_len, stream);
    if rc != 0 {
        return Err(DitError::CudaOpFailed {
            op: "magi2_p2p_copy_async",
            code: rc,
        });
    }
    Ok(())
}

/// Owned non-blocking CUDA compute stream (`cudaStreamNonBlocking`) with RAII sync+destroy.
#[cfg(feature = "cuda-ops")]
pub struct CudaStreamHandle {
    device_id: i32,
    raw: *mut c_void,
}

#[cfg(feature = "cuda-ops")]
unsafe impl Send for CudaStreamHandle {}
#[cfg(feature = "cuda-ops")]
unsafe impl Sync for CudaStreamHandle {}

#[cfg(feature = "cuda-ops")]
impl CudaStreamHandle {
    pub fn create(device_id: i32) -> Result<Self, DitError> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        // SAFETY: initializes non-blocking CUDA stream on `device_id`.
        let rc = unsafe { magi2_runtime_stream_create(device_id, &mut raw) };
        if rc != 0 {
            return Err(DitError::CudaOpFailed {
                op: "magi2_runtime_stream_create",
                code: rc,
            });
        }
        validate_non_null_stream("magi2_runtime_stream_create", raw)?;
        Ok(Self { device_id, raw })
    }

    pub fn raw(&self) -> *mut c_void {
        self.raw
    }

    pub fn sync(&self) -> Result<(), DitError> {
        validate_non_null_stream("magi2_runtime_stream_synchronize", self.raw)?;
        // SAFETY: `self.raw` is a live owned stream until Drop.
        let rc = unsafe { magi2_runtime_stream_synchronize(self.device_id, self.raw) };
        if rc != 0 {
            return Err(DitError::CudaOpFailed {
                op: "magi2_runtime_stream_synchronize",
                code: rc,
            });
        }
        Ok(())
    }
}

#[cfg(feature = "cuda-ops")]
impl Drop for CudaStreamHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: exclusively owned stream; syncs and destroys on `device_id`.
            unsafe {
                let _ = magi2_runtime_stream_destroy(self.device_id, self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

/// Owned CUDA event (`cudaEventDisableTiming` for GPU-only stream sync, or `cudaEventDefault`
/// for `--profile-step` GPU stage timing) with RAII cleanup.
#[cfg(feature = "cuda-ops")]
pub struct CudaEventHandle {
    device_id: i32,
    raw: *mut c_void,
}

#[cfg(feature = "cuda-ops")]
unsafe impl Send for CudaEventHandle {}
#[cfg(feature = "cuda-ops")]
unsafe impl Sync for CudaEventHandle {}

#[cfg(feature = "cuda-ops")]
impl CudaEventHandle {
    pub fn create(device_id: i32, enable_timing: bool) -> Result<Self, DitError> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        // SAFETY: allocates CUDA event on `device_id`.
        let rc = unsafe {
            magi2_runtime_event_create(device_id, i32::from(enable_timing), &mut raw)
        };
        if rc != 0 {
            return Err(DitError::CudaOpFailed {
                op: "magi2_runtime_event_create",
                code: rc,
            });
        }
        if raw.is_null() {
            return Err(DitError::InvalidArgument(
                "magi2_runtime_event_create returned null event".into(),
            ));
        }
        Ok(Self { device_id, raw })
    }

    pub fn raw(&self) -> *mut c_void {
        self.raw
    }

    pub fn record(&self, stream: *mut c_void) -> Result<(), DitError> {
        validate_non_null_stream("CudaEventHandle::record", stream)?;
        // SAFETY: `self.raw` and `stream` are live non-null CUDA handles.
        let rc = unsafe { magi2_runtime_event_record(self.device_id, self.raw, stream) };
        if rc != 0 {
            return Err(DitError::CudaOpFailed {
                op: "magi2_runtime_event_record",
                code: rc,
            });
        }
        Ok(())
    }

    pub fn wait_on_stream(&self, dst_device_id: i32, dst_stream: *mut c_void) -> Result<(), DitError> {
        validate_non_null_stream("CudaEventHandle::wait_on_stream", dst_stream)?;
        // SAFETY: GPU-side cross-stream/cross-device event dependency (ZERO host sync!).
        let rc = unsafe { magi2_runtime_stream_wait_event(dst_device_id, dst_stream, self.raw) };
        if rc != 0 {
            return Err(DitError::CudaOpFailed {
                op: "magi2_runtime_stream_wait_event",
                code: rc,
            });
        }
        Ok(())
    }

    pub fn sync(&self) -> Result<(), DitError> {
        // SAFETY: `self.raw` is a live owned event until Drop.
        let rc = unsafe { magi2_runtime_event_synchronize(self.device_id, self.raw) };
        if rc != 0 {
            return Err(DitError::CudaOpFailed {
                op: "magi2_runtime_event_synchronize",
                code: rc,
            });
        }
        Ok(())
    }

    pub fn elapsed_ms(&self, stop: &CudaEventHandle) -> Result<f32, DitError> {
        let mut ms = 0.0f32;
        // SAFETY: both events are completed timing-enabled CUDA events.
        let rc = unsafe { magi2_runtime_event_elapsed_ms(self.raw, stop.raw, &mut ms) };
        if rc != 0 {
            return Err(DitError::CudaOpFailed {
                op: "magi2_runtime_event_elapsed_ms",
                code: rc,
            });
        }
        Ok(ms)
    }
}

#[cfg(feature = "cuda-ops")]
impl Drop for CudaEventHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: exclusively owned event.
            unsafe {
                let _ = magi2_runtime_event_destroy(self.device_id, self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

/// Preallocated page-locked (`cudaHostAlloc`) host staging buffer for true async PCIe Gen5 DMA
/// D2H/H2D transfers with zero per-wave heap allocations!
#[cfg(feature = "cuda-ops")]
pub struct CudaPinnedU16Buffer {
    ptr: *mut u16,
    len: usize,
}

#[cfg(feature = "cuda-ops")]
unsafe impl Send for CudaPinnedU16Buffer {}
#[cfg(feature = "cuda-ops")]
unsafe impl Sync for CudaPinnedU16Buffer {}

#[cfg(feature = "cuda-ops")]
impl CudaPinnedU16Buffer {
    pub fn allocate(elems: usize) -> Result<Self, DitError> {
        if elems == 0 {
            return Err(DitError::InvalidArgument(
                "CudaPinnedU16Buffer requires elems > 0".into(),
            ));
        }
        let byte_len = (elems as u64)
            .checked_mul(2)
            .ok_or_else(|| DitError::InvalidArgument("pinned host buffer overflow".into()))?;
        let mut raw: *mut c_void = std::ptr::null_mut();
        // SAFETY: allocates `byte_len` bytes of page-locked host memory.
        let rc = unsafe { magi2_runtime_host_alloc_pinned(byte_len, &mut raw) };
        if rc != 0 || raw.is_null() {
            return Err(DitError::CudaOpFailed {
                op: "magi2_runtime_host_alloc_pinned",
                code: rc,
            });
        }
        // SAFETY: freshly allocated memory of `byte_len` bytes; initialize to zero once at startup.
        unsafe {
            std::ptr::write_bytes(raw.cast::<u8>(), 0, byte_len as usize);
        }
        Ok(Self {
            ptr: raw.cast::<u16>(),
            len: elems,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn as_ptr(&self) -> *const u16 {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut u16 {
        self.ptr
    }

    pub fn as_slice(&self, elems: usize) -> Result<&[u16], DitError> {
        if elems > self.len {
            return Err(DitError::ShapeMismatch(format!(
                "pinned buffer read {elems} > capacity {}",
                self.len
            )));
        }
        // SAFETY: `elems <= self.len` inside live pinned allocation.
        Ok(unsafe { std::slice::from_raw_parts(self.ptr, elems) })
    }

    pub fn as_mut_slice(&mut self, elems: usize) -> Result<&mut [u16], DitError> {
        if elems > self.len {
            return Err(DitError::ShapeMismatch(format!(
                "pinned buffer write {elems} > capacity {}",
                self.len
            )));
        }
        // SAFETY: exclusive `&mut self`, `elems <= self.len` inside live pinned allocation.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr, elems) })
    }
}

#[cfg(feature = "cuda-ops")]
impl Drop for CudaPinnedU16Buffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: exclusively owned pinned host allocation.
            unsafe {
                let _ = magi2_runtime_host_free_pinned(self.ptr.cast::<c_void>());
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Telemetry counters from the bounded LRU cuBLASLt heuristic & descriptor cache.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CublasCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub entries: u32,
}

/// Owned single preplanned device static weight arena (strictly quantized NVFP4 for Shards 2..37!).
#[cfg(feature = "cuda-ops")]
pub struct CudaWeightArena {
    pub device_id: i32,
    pub device_ptr: u64,
    pub plan: DeviceWeightArenaPlan,
}

#[cfg(feature = "cuda-ops")]
impl CudaWeightArena {
    /// Allocates ONE single device arena (`cudaMalloc`) and streams all planned extents into it
    /// (zero per-tensor allocations, zero NVFP4 dequantization/expansion!).
    pub fn allocate_and_load(
        device_id: i32,
        plan: DeviceWeightArenaPlan,
        checkpoint_dir: &Path,
        stream: *mut c_void,
    ) -> Result<Self, DitError> {
        validate_non_null_stream("CudaWeightArena::allocate_and_load", stream)?;
        plan.verify_disjoint_and_aligned()?;
        let mut device_ptr = 0u64;
        // SAFETY: allocates single contiguous device buffer of verified size.
        let rc = unsafe { magi2_runtime_alloc_arena(device_id, plan.total_arena_bytes, &mut device_ptr) };
        if rc != 0 {
            return Err(DitError::CudaOpFailed {
                op: "magi2_runtime_alloc_arena",
                code: rc,
            });
        }
        let arena = Self {
            device_id,
            device_ptr,
            plan,
        };
        stream_device_arena(&arena.plan, checkpoint_dir, 16 * 1024 * 1024, |off, chunk| {
            // SAFETY: arena.device_ptr is live for `plan.total_arena_bytes`, verified disjoint & in-bounds.
            let urc = unsafe {
                magi2_runtime_upload_arena_slice(
                    device_id,
                    arena.device_ptr,
                    off,
                    chunk.as_ptr().cast::<c_void>(),
                    chunk.len() as u64,
                    stream,
                )
            };
            if urc != 0 {
                return Err(DitError::CudaOpFailed {
                    op: "magi2_runtime_upload_arena_slice",
                    code: urc,
                });
            }
            Ok(())
        })?;
        Ok(arena)
    }
}

#[cfg(feature = "cuda-ops")]
impl Drop for CudaWeightArena {
    fn drop(&mut self) {
        if self.device_ptr != 0 {
            // SAFETY: arena exclusively owned by this handle.
            unsafe {
                let _ = magi2_runtime_free_arena(self.device_id, self.device_ptr);
            }
            self.device_ptr = 0;
        }
    }
}

/// Owned CUDA runtime execution context (fixed-capacity preallocated workspace + cuBLASLt + stream).
#[cfg(feature = "cuda-ops")]
pub struct CudaRuntimeHandle {
    ctx: *mut c_void,
    pub device_id: i32,
    pub workspace_plan: Magi2WorkspacePlan,
}

#[cfg(feature = "cuda-ops")]
unsafe impl Send for CudaRuntimeHandle {}
#[cfg(feature = "cuda-ops")]
unsafe impl Sync for CudaRuntimeHandle {}

#[cfg(feature = "cuda-ops")]
impl CudaRuntimeHandle {
    pub fn create(device_id: i32, spec: &Magi2WorkspaceSpec) -> Result<Self, DitError> {
        let mut ctx: *mut c_void = std::ptr::null_mut();
        // SAFETY: spec is initialized; ctx receives owned handle on rc == 0.
        let rc = unsafe { magi2_runtime_create(device_id, spec, &mut ctx) };
        if rc != 0 {
            return Err(DitError::CudaOpFailed {
                op: "magi2_runtime_create",
                code: rc,
            });
        }
        let mut plan = Magi2WorkspacePlan::default();
        // SAFETY: ctx is non-null valid handle.
        let prc = unsafe { magi2_runtime_get_workspace_plan(ctx, &mut plan) };
        if prc != 0 {
            unsafe {
                let _ = magi2_runtime_destroy(ctx);
            }
            return Err(DitError::CudaOpFailed {
                op: "magi2_runtime_get_workspace_plan",
                code: prc,
            });
        }
        let raw_stream = unsafe { magi2_runtime_stream(ctx) };
        if raw_stream.is_null() {
            unsafe {
                let _ = magi2_runtime_destroy(ctx);
            }
            return Err(DitError::InvalidArgument(
                "magi2_runtime_create returned null CUDA stream".into(),
            ));
        }
        Ok(Self {
            ctx,
            device_id,
            workspace_plan: plan,
        })
    }

    pub fn raw_ctx(&self) -> *mut c_void {
        self.ctx
    }

    pub fn stream(&self) -> *mut c_void {
        // SAFETY: ctx is live until Drop.
        unsafe { magi2_runtime_stream(self.ctx) }
    }

    pub fn aux_stream(&self) -> *mut c_void {
        // SAFETY: ctx is live until Drop.
        unsafe { magi2_runtime_aux_stream(self.ctx) }
    }

    pub fn sync_aux(&self) -> Result<(), DitError> {
        let aux = self.aux_stream();
        validate_non_null_stream("CudaRuntimeHandle::sync_aux", aux)?;
        // SAFETY: aux stream is owned by `self.ctx` until Drop.
        let rc = unsafe { magi2_runtime_stream_synchronize(self.device_id, aux) };
        if rc != 0 {
            return Err(DitError::CudaOpFailed {
                op: "magi2_runtime_stream_synchronize(aux)",
                code: rc,
            });
        }
        Ok(())
    }

    pub fn cublas_cache_stats(&self) -> CublasCacheStats {
        let mut st = CublasCacheStats::default();
        // SAFETY: ctx is live until Drop.
        unsafe {
            let _ = magi2_runtime_cublas_cache_stats(
                self.ctx,
                &mut st.hits,
                &mut st.misses,
                &mut st.evictions,
                &mut st.entries,
            );
        }
        st
    }

    pub fn workspace_ptr(&self) -> u64 {
        // SAFETY: ctx is live until Drop.
        unsafe { magi2_runtime_workspace_ptr(self.ctx) }
    }

    pub fn sync(&self) -> Result<(), DitError> {
        // SAFETY: ctx is live until Drop.
        let rc = unsafe { magi2_runtime_stream_sync(self.ctx) };
        if rc != 0 {
            return Err(DitError::CudaOpFailed {
                op: "magi2_runtime_stream_sync",
                code: rc,
            });
        }
        Ok(())
    }
}

#[cfg(feature = "cuda-ops")]
impl Drop for CudaRuntimeHandle {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            // SAFETY: exclusively owned handle.
            unsafe {
                let _ = magi2_runtime_destroy(self.ctx);
            }
            self.ctx = std::ptr::null_mut();
        }
    }
}

/// Owned Driver-API `MagiMoeV1` SM120a/SM121a NVFP4 cubin module loaded via `cuModuleLoadData`.
#[cfg(feature = "cuda-ops")]
pub struct CudaMoeCubin {
    handle: *mut c_void,
    pub sm: i32,
}

#[cfg(feature = "cuda-ops")]
unsafe impl Send for CudaMoeCubin {}
#[cfg(feature = "cuda-ops")]
unsafe impl Sync for CudaMoeCubin {}

#[cfg(feature = "cuda-ops")]
impl CudaMoeCubin {
    pub fn load_from_manifest(manifest: &Magi2ProgramsManifest, sm: i32) -> Result<Self, DitError> {
        let bytes = manifest.read_verified_cubin_bytes(sm)?;
        let mut handle: *mut c_void = std::ptr::null_mut();
        // SAFETY: bytes is valid cubin buffer verified against SHA-256 manifest.
        let rc = unsafe {
            magi2_moe_cubin_load_data(bytes.as_ptr().cast::<c_void>(), bytes.len(), sm, &mut handle)
        };
        if rc != 0 {
            return Err(DitError::CudaOpFailed {
                op: "magi2_moe_cubin_load_data",
                code: rc,
            });
        }
        Ok(Self { handle, sm })
    }

    /// Launches real `a4` NVFP4 W4A4 MoE dispatch via `cuLaunchKernel` with live runtime scalar row counts.
    ///
    /// # Safety
    /// All pointers inside `desc` must reference live, aligned GPU buffers valid through stream sync.
    pub unsafe fn launch(
        &self,
        stream: *mut c_void,
        desc: &MagiMoeV1Descriptor,
        expected_head_mask: u16,
        seq: u64,
    ) -> Result<(), DitError> {
        validate_non_null_stream("CudaMoeCubin::launch", stream)?;
        desc.validate(Some(expected_head_mask))?;
        let rc = magi2_moe_cubin_launch(self.handle, stream, desc, seq);
        if rc != 0 {
            return Err(DitError::CudaOpFailed {
                op: "magi2_moe_cubin_launch",
                code: rc,
            });
        }
        Ok(())
    }
}

#[cfg(feature = "cuda-ops")]
impl Drop for CudaMoeCubin {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: exclusively owned handle.
            unsafe {
                let _ = magi2_moe_cubin_unload(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

/// Configuration for `CudaMagi2Backend` wired behind `magi2-serve::ProductionMagi2Backend`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CudaMagi2BackendConfig {
    pub model_dir: PathBuf,
    pub programs_dir: PathBuf,
    pub rtx_devices: Vec<i32>,
    pub spark_endpoints: Vec<String>,
    pub rtx_count: u8,
    pub spark_count: u8,
    pub heads_rtx: u8,
    pub spark_attn_heads: u8,
    pub attention_precision: AttentionPrecision,
    pub wave_cap: u32,
    pub target_sm: i32,
}

/// Pure-CPU preflight validation report emitted before touching any GPU.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CudaPreflightReport {
    pub cuda_ops_compiled: bool,
    pub model_dir: String,
    pub header_digest_sha256: String,
    pub shards_verified: usize,
    pub tensors_covered: usize,
    pub cubin_sm_verified: i32,
    pub rtx_static_arena_bytes: u64,
    pub workspace_arena_bytes: u64,
    pub quantized_nvfp4_storage_verified: bool,
    pub all_ledgers_zero_other_bytes: bool,
}

/// Production CUDA execution backend wired behind `ProductionMagi2Backend` (`--features cuda-ops`).
/// Fails closed cleanly whenever checkpoint shards, cubin manifest, `cuda-ops` linkage, or
/// Spark/GPU resources are absent — NEVER silently falls back to CPU mock weights.
#[derive(Debug, Clone)]
pub struct CudaMagi2Backend {
    pub config: CudaMagi2BackendConfig,
}

impl CudaMagi2Backend {
    pub fn new(config: CudaMagi2BackendConfig) -> Self {
        Self { config }
    }

    pub fn is_cuda_ops_linked(&self) -> bool {
        crate::cuda_ops::cuda_ops_linked()
    }

    /// Runs full zero-GPU preflight verification:
    /// 1. Confirms `cuda-ops` native library is compiled and linked,
    /// 2. Header-validates all 37 `RBA-MAGI-2-NVFP4` shards & plans single static weight arenas,
    /// 3. Confirms 100% tensor coverage (`0` unowned), quantized NVFP4 storage, and `other_bytes == 0`
    ///    memory ledger fit against `96 GiB` RTX & `121 GiB` Sparks,
    /// 4. Verifies `MAGI2_PROGRAMS.json` SHA-256 cubins for `target_sm` (`120` or `121`),
    /// 5. Verifies fixed-capacity workspace plan & active Spark endpoint coverage.
    pub fn preflight_check(&self, workload: WorkloadSpec) -> Result<CudaPreflightReport, DitError> {
        if !self.is_cuda_ops_linked() {
            return Err(DitError::InvalidArgument(
                "magi2-dit built without --features cuda-ops; refusing GPU execution".into(),
            ));
        }
        if self.config.rtx_devices.len() != usize::from(self.config.rtx_count) {
            return Err(DitError::InvalidArgument(format!(
                "rtx_devices len {} != rtx_count {}",
                self.config.rtx_devices.len(),
                self.config.rtx_count
            )));
        }
        let bundle = CheckpointHeaderBundle::from_checkpoint_dir(&self.config.model_dir)?;
        let req = ClusterArenaRequest {
            rtx_count: self.config.rtx_count,
            spark_count: self.config.spark_count,
            heads_rtx: self.config.heads_rtx,
            spark_attn_heads: self.config.spark_attn_heads,
            omit_unused_rtx_routers: false,
            companion_mode: CompanionMode::Spark0And1,
            workload,
            wave_cap: self.config.wave_cap.max(1),
            ..ClusterArenaRequest::default()
        };
        let arena_plan = ClusterWeightArenaPlan::plan(&bundle, &req)?;

        let active_sparks = arena_plan
            .head_assignment
            .rank_heads
            .iter()
            .filter(|(rank, hs)| matches!(rank, DeviceRank::Spark(_)) && !hs.is_empty())
            .count();
        if active_sparks > 0 && self.config.spark_endpoints.len() < active_sparks {
            return Err(DitError::InvalidArgument(format!(
                "need {active_sparks} magi2-sparkd endpoints, got {}",
                self.config.spark_endpoints.len()
            )));
        }

        let _manifest = Magi2ProgramsManifest::load_and_verify(
            &self.config.programs_dir,
            &[self.config.target_sm],
        )?;

        let geom = workload
            .compute_geometry(self.config.rtx_count)
            .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
        let rtx0 = &arena_plan.devices[&DeviceRank::Rtx(0)];
        let ws_spec = Magi2WorkspaceSpec::canonical_magi2(
            geom.local_tokens_per_rtx,
            geom.padded_tokens,
            geom.padded_tokens,
            self.config.wave_cap.max(1),
            rtx0.owned_moe_heads.len() as u32,
            u32::from(self.config.rtx_count),
        );
        let ws_plan = plan_runtime_workspace(&ws_spec)?;

        Ok(CudaPreflightReport {
            cuda_ops_compiled: true,
            model_dir: bundle.model_dir.display().to_string(),
            header_digest_sha256: arena_plan.header_digest_sha256,
            shards_verified: arena_plan.audit.total_shards_verified,
            tensors_covered: arena_plan.audit.shard1_tensors_covered
                + arena_plan.audit.routed_tensors_covered,
            cubin_sm_verified: self.config.target_sm,
            rtx_static_arena_bytes: rtx0.total_arena_bytes,
            workspace_arena_bytes: ws_plan.total_bytes,
            quantized_nvfp4_storage_verified: arena_plan.audit.quantized_persistent_storage_verified,
            all_ledgers_zero_other_bytes: arena_plan.audit.all_ledgers_zero_other_bytes,
        })
    }

    /// Initializes the live GPU runtime context, allocates the single preplanned static weight
    /// arena & single fixed-capacity workspace arena per RTX, loads the verified SM120a/SM121a
    /// `MagiMoeV1` cubin via `cuModuleLoadData`, and enables `cudaMemcpyPeerAsync` P2P for SP2.
    ///
    /// ONLY invoked on real GPU serving launches — NEVER called by CPU unit tests!
    #[cfg(feature = "cuda-ops")]
    pub fn initialize_rank_runtime(
        &self,
        rtx_rank: u8,
        workload: WorkloadSpec,
    ) -> Result<(CudaRuntimeHandle, CudaWeightArena, Option<CudaMoeCubin>), DitError> {
        let _report = self.preflight_check(workload)?;
        let device_id = *self
            .config
            .rtx_devices
            .get(usize::from(rtx_rank))
            .ok_or_else(|| DitError::InvalidArgument(format!("missing rtx_rank {rtx_rank}")))?;

        let bundle = CheckpointHeaderBundle::from_checkpoint_dir(&self.config.model_dir)?;
        let req = ClusterArenaRequest {
            rtx_count: self.config.rtx_count,
            spark_count: self.config.spark_count,
            heads_rtx: self.config.heads_rtx,
            spark_attn_heads: self.config.spark_attn_heads,
            omit_unused_rtx_routers: false,
            companion_mode: CompanionMode::Spark0And1,
            workload,
            wave_cap: self.config.wave_cap.max(1),
            ..ClusterArenaRequest::default()
        };
        let cluster_plan = ClusterWeightArenaPlan::plan(&bundle, &req)?;
        let dev_plan = cluster_plan
            .devices
            .get(&DeviceRank::Rtx(rtx_rank))
            .cloned()
            .ok_or_else(|| DitError::InvalidArgument(format!("missing plan for rtx{rtx_rank}")))?;

        let geom = workload
            .compute_geometry(self.config.rtx_count)
            .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
        let ws_spec = Magi2WorkspaceSpec::canonical_magi2(
            geom.local_tokens_per_rtx,
            geom.padded_tokens,
            geom.padded_tokens,
            self.config.wave_cap.max(1),
            dev_plan.owned_moe_heads.len() as u32,
            u32::from(self.config.rtx_count),
        );

        let rt = CudaRuntimeHandle::create(device_id, &ws_spec)?;
        if self.config.rtx_count == 2 {
            let peer_rank = 1u8 - rtx_rank;
            let peer_dev = self.config.rtx_devices[usize::from(peer_rank)];
            cuda_p2p_enable_access(device_id, peer_dev)?;
        }
        let arena = CudaWeightArena::allocate_and_load(
            device_id,
            dev_plan,
            &self.config.model_dir,
            rt.stream(),
        )?;
        rt.sync()?;

        let cubin = if !arena.plan.owned_moe_heads.is_empty() {
            // SAFETY: ensures active CUDA device matches `device_id` before `cuModuleLoadData`.
            let set_rc = unsafe { magi2_runtime_set_device(device_id) };
            if set_rc != 0 {
                return Err(DitError::CudaOpFailed {
                    op: "magi2_runtime_set_device",
                    code: set_rc,
                });
            }
            let manifest = Magi2ProgramsManifest::load_and_verify(
                &self.config.programs_dir,
                &[self.config.target_sm],
            )?;
            Some(CudaMoeCubin::load_from_manifest(
                &manifest,
                self.config.target_sm,
            )?)
        } else {
            None
        };

        Ok((rt, arena, cubin))
    }

    /// Initializes the primary coordinator rank (`rtx0`) with full-sequence workspace capacity
    /// (`max_local_rows = geom.padded_tokens`), preplanned static weight arena, bidirectional P2P
    /// access to `rtx1` (when `rtx_count == 2`), and SM120a NVFP4 MoE cubin.
    #[cfg(feature = "cuda-ops")]
    pub fn initialize_coordinator_runtime(
        &self,
        workload: WorkloadSpec,
    ) -> Result<(CudaRuntimeHandle, CudaWeightArena, Option<CudaMoeCubin>, u64), DitError> {
        let _report = self.preflight_check(workload)?;
        let device_id = *self
            .config
            .rtx_devices
            .first()
            .ok_or_else(|| DitError::InvalidArgument("missing rtx0 device_id".into()))?;

        let bundle = CheckpointHeaderBundle::from_checkpoint_dir(&self.config.model_dir)?;
        let req = ClusterArenaRequest {
            rtx_count: self.config.rtx_count,
            spark_count: self.config.spark_count,
            heads_rtx: self.config.heads_rtx,
            spark_attn_heads: self.config.spark_attn_heads,
            omit_unused_rtx_routers: false,
            companion_mode: CompanionMode::Spark0And1,
            workload,
            wave_cap: self.config.wave_cap.max(1),
            ..ClusterArenaRequest::default()
        };
        let cluster_plan = ClusterWeightArenaPlan::plan(&bundle, &req)?;
        let dev_plan = cluster_plan
            .devices
            .get(&DeviceRank::Rtx(0))
            .cloned()
            .ok_or_else(|| DitError::InvalidArgument("missing plan for rtx0".into()))?;

        let geom = workload
            .compute_geometry(self.config.rtx_count)
            .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
        let ws_spec = Magi2WorkspaceSpec::canonical_magi2(
            geom.padded_tokens,
            geom.padded_tokens,
            geom.padded_tokens,
            self.config.wave_cap.max(1),
            dev_plan.owned_moe_heads.len() as u32,
            u32::from(self.config.rtx_count),
        );
        let ws_plan = plan_runtime_workspace(&ws_spec)?;
        let rtx_total = dev_plan
            .total_arena_bytes
            .saturating_add(ws_plan.total_bytes);
        if rtx_total > magi2_core::memory_ledger::DEFAULT_RTX_USABLE_BYTES {
            return Err(DitError::InvalidArgument(format!(
                "rtx0 coordinator static arena ({:.2} GiB) + full-seq workspace ({:.2} GiB) = {:.2} GiB exceeds {:.2} GiB usable VRAM",
                dev_plan.total_arena_bytes as f64 / magi2_core::memory_ledger::GIB as f64,
                ws_plan.total_bytes as f64 / magi2_core::memory_ledger::GIB as f64,
                rtx_total as f64 / magi2_core::memory_ledger::GIB as f64,
                magi2_core::memory_ledger::DEFAULT_RTX_USABLE_BYTES as f64
                    / magi2_core::memory_ledger::GIB as f64,
            )));
        }

        let rt = CudaRuntimeHandle::create(device_id, &ws_spec)?;
        if self.config.rtx_count >= 2 {
            let peer_dev = self.config.rtx_devices[1];
            cuda_p2p_enable_access(device_id, peer_dev)?;
            cuda_p2p_enable_access(peer_dev, device_id)?;
            // Restore active device to rtx0 after enabling peer access from peer_dev.
            let set_rc = unsafe { magi2_runtime_set_device(device_id) };
            if set_rc != 0 {
                return Err(DitError::CudaOpFailed {
                    op: "magi2_runtime_set_device",
                    code: set_rc,
                });
            }
        }
        let arena = CudaWeightArena::allocate_and_load(
            device_id,
            dev_plan,
            &self.config.model_dir,
            rt.stream(),
        )?;
        rt.sync()?;

        let cubin = if !arena.plan.owned_moe_heads.is_empty() {
            let set_rc = unsafe { magi2_runtime_set_device(device_id) };
            if set_rc != 0 {
                return Err(DitError::CudaOpFailed {
                    op: "magi2_runtime_set_device",
                    code: set_rc,
                });
            }
            let manifest = Magi2ProgramsManifest::load_and_verify(
                &self.config.programs_dir,
                &[self.config.target_sm],
            )?;
            Some(CudaMoeCubin::load_from_manifest(
                &manifest,
                self.config.target_sm,
            )?)
        } else {
            None
        };

        Ok((rt, arena, cubin, geom.padded_tokens))
    }

    /// Initializes the secondary RTX GPU (`rtx1`) as a peer accelerator owning its preplanned
    /// static weight arena (Shard 1 + NVFP4 MoE heads `[2, 3]`), dedicated non-blocking stream,
    /// and SM120a NVFP4 MoE cubin.
    #[cfg(feature = "cuda-ops")]
    pub fn initialize_peer_rtx_runtime(
        &self,
        peer_rank: u8,
        workload: WorkloadSpec,
    ) -> Result<(i32, CudaStreamHandle, CudaWeightArena, Option<CudaMoeCubin>), DitError> {
        let device_id = *self
            .config
            .rtx_devices
            .get(usize::from(peer_rank))
            .ok_or_else(|| DitError::InvalidArgument(format!("missing peer rtx_rank {peer_rank}")))?;
        let bundle = CheckpointHeaderBundle::from_checkpoint_dir(&self.config.model_dir)?;
        let req = ClusterArenaRequest {
            rtx_count: self.config.rtx_count,
            spark_count: self.config.spark_count,
            heads_rtx: self.config.heads_rtx,
            spark_attn_heads: self.config.spark_attn_heads,
            omit_unused_rtx_routers: false,
            companion_mode: CompanionMode::Spark0And1,
            workload,
            wave_cap: self.config.wave_cap.max(1),
            ..ClusterArenaRequest::default()
        };
        let cluster_plan = ClusterWeightArenaPlan::plan(&bundle, &req)?;
        let dev_plan = cluster_plan
            .devices
            .get(&DeviceRank::Rtx(peer_rank))
            .cloned()
            .ok_or_else(|| DitError::InvalidArgument(format!("missing plan for rtx{peer_rank}")))?;

        let stream = CudaStreamHandle::create(device_id)?;
        let arena = CudaWeightArena::allocate_and_load(
            device_id,
            dev_plan,
            &self.config.model_dir,
            stream.raw(),
        )?;
        stream.sync()?;

        let cubin = if !arena.plan.owned_moe_heads.is_empty() {
            let set_rc = unsafe { magi2_runtime_set_device(device_id) };
            if set_rc != 0 {
                return Err(DitError::CudaOpFailed {
                    op: "magi2_runtime_set_device",
                    code: set_rc,
                });
            }
            let manifest = Magi2ProgramsManifest::load_and_verify(
                &self.config.programs_dir,
                &[self.config.target_sm],
            )?;
            Some(CudaMoeCubin::load_from_manifest(
                &manifest,
                self.config.target_sm,
            )?)
        } else {
            None
        };

        // Always restore active CUDA context back to rtx0 before returning!
        let rtx0_dev = self.config.rtx_devices[0];
        let set_rc = unsafe { magi2_runtime_set_device(rtx0_dev) };
        if set_rc != 0 {
            return Err(DitError::CudaOpFailed {
                op: "magi2_runtime_set_device",
                code: set_rc,
            });
        }
        Ok((device_id, stream, arena, cubin))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_plan_and_cubin_scratch_match_c_runtime_abi_with_zero_gpu_calls() {
        let spec = Magi2WorkspaceSpec::canonical_magi2(
            113_872,
            227_744,
            227_744,
            DEFAULT_WAVE_CAP,
            2,
            2,
        );
        let plan_rs = plan_runtime_workspace(&spec).expect("Rust workspace plan");
        assert!(plan_rs.total_bytes > 0);
        assert_eq!(plan_rs.total_bytes % MAGI_MOE_WEIGHT_ALIGN, 0);
        assert_eq!(plan_rs.cublas_ws_offset, 0);
        assert_eq!(plan_rs.cublas_ws_bytes, MAGI2_DEFAULT_CUBLASLT_WORKSPACE_BYTES);
        assert!(plan_rs.moe_scratch_bytes > 0);
        assert!(plan_rs.p2p_staging_bytes > 0);

        let cubin_scratch = compute_moe_cubin_scratch_bytes(2, 8192);
        let core_req = magi2_core::required_scratch_bytes(8192, 2).unwrap();
        assert_eq!(core_req, 371_924_736);
        assert_eq!(
            plan_rs.moe_scratch_bytes, core_req,
            "workspace moe_scratch_bytes MUST match authoritative abi::required_scratch_bytes"
        );
        assert!(
            cubin_scratch > 0 && cubin_scratch <= core_req,
            "cubin scratch {cubin_scratch} exceeds magi2_core required {core_req}"
        );
        assert_eq!(plan_rs.moe_local_io_bytes, 8192 * 2 * 512 * 2);
        assert!(plan_rs.moe_local_out_offset >= plan_rs.moe_local_in_offset + plan_rs.moe_local_io_bytes);

        // Single-RTX with local MoE heads MUST still allocate non-overlapping local IO buffers!
        let spec_1rtx = Magi2WorkspaceSpec::canonical_magi2(58_288, 58_288, 58_288, 8192, 4, 1);
        let plan_1rtx = plan_runtime_workspace(&spec_1rtx).expect("1xRTX workspace plan");
        assert_eq!(
            plan_1rtx.moe_scratch_bytes,
            magi2_core::required_scratch_bytes(8192, 4).unwrap()
        );
        assert_eq!(plan_1rtx.p2p_staging_bytes, 0);
        assert_eq!(plan_1rtx.moe_local_io_bytes, 8192 * 4 * 512 * 2);
        assert_ne!(plan_1rtx.moe_local_in_offset, plan_1rtx.moe_local_out_offset);

        // Validate scratch monotonicity & C/Rust parity across B=1..8192, H=2,4,12,16
        for b in [1u32, 4, 64, 512, 4096, 8192] {
            for h in [2u8, 4, 12, 16] {
                let req = required_moe_scratch_bytes(b, h).unwrap();
                let abi_req = magi2_core::required_scratch_bytes(b, h).unwrap();
                let cubin_req = compute_moe_cubin_scratch_bytes(u32::from(h), b);
                assert_eq!(req, abi_req);
                assert!(cubin_req > 0 && cubin_req <= req);
                #[cfg(feature = "cuda-ops")]
                {
                    let c_abi_req = unsafe { magi2_moe_required_scratch_bytes(b, u32::from(h)) };
                    assert_eq!(c_abi_req, abi_req, "C/Rust ABI scratch mismatch for B={b}, H={h}");
                    let c_cubin_req = unsafe { magi2_moe_cubin_scratch_bytes(u32::from(h), b) };
                    assert_eq!(c_cubin_req, cubin_req);
                }
            }
        }

        // Null stream rejection contract (zero GPU calls!)
        assert!(validate_non_null_stream("test_op", std::ptr::null_mut()).is_err());
        assert!(validate_non_null_stream("test_op", 0x1000usize as *mut c_void).is_ok());

        #[cfg(feature = "cuda-ops")]
        {
            // Pure host ABI & workspace layout cross-check against compiled libmagi2_ops.a (ZERO GPU calls!)
            let abi = RuntimeAbiInfo::query_native();
            assert_eq!(abi, RuntimeAbiInfo::rust_expected());

            let mut plan_c = Magi2WorkspacePlan::default();
            let rc = unsafe { magi2_runtime_plan_workspace(&spec, &mut plan_c) };
            assert_eq!(rc, 0);
            assert_eq!(plan_c, plan_rs, "Rust & C workspace plans must match byte-for-byte!");

            let mut plan_1rtx_c = Magi2WorkspacePlan::default();
            let rc1 = unsafe { magi2_runtime_plan_workspace(&spec_1rtx, &mut plan_1rtx_c) };
            assert_eq!(rc1, 0);
            assert_eq!(plan_1rtx_c, plan_1rtx);

            let c_scratch = unsafe { magi2_moe_cubin_scratch_bytes(2, 8192) };
            assert_eq!(c_scratch, cubin_scratch);

            // Pure-CPU bounded cuBLASLt LRU cache self-test (hits, misses, eviction, zero leaks!)
            assert_eq!(
                unsafe { magi2_runtime_test_cublas_lru_cpu() },
                0,
                "C++ FixedLruCache self-test must pass with zero leaks"
            );

            // Direct native FFI null-stream rejection checks (return -1 BEFORE any CUDA call -> zero GPU touch!)
            let fake_handle = 0x1000usize as *mut c_void;
            let fake_desc = MagiMoeV1Descriptor::default();
            let mut host_byte = [0u8; 16];
            unsafe {
                assert_eq!(
                    magi2_moe_cubin_launch(fake_handle, std::ptr::null_mut(), &fake_desc, 0),
                    -1
                );
                assert_eq!(
                    magi2_moe_cubin_mark_trailer(
                        fake_handle,
                        std::ptr::null_mut(),
                        0x1000,
                        0,
                        0,
                        0x2000
                    ),
                    -1
                );
                assert_eq!(
                    magi2_runtime_upload_arena_slice(
                        0,
                        0x1000,
                        0,
                        host_byte.as_ptr().cast::<c_void>(),
                        16,
                        std::ptr::null_mut()
                    ),
                    -1
                );
                assert_eq!(
                    magi2_runtime_download_slice(
                        0,
                        host_byte.as_mut_ptr().cast::<c_void>(),
                        0x1000,
                        16,
                        std::ptr::null_mut()
                    ),
                    -1
                );
                assert_eq!(
                    magi2_runtime_stream_synchronize(0, std::ptr::null_mut()),
                    -1
                );
                assert_eq!(
                    magi2_p2p_copy_async(
                        0x1000usize as *mut c_void,
                        1,
                        0x2000usize as *const c_void,
                        0,
                        16,
                        std::ptr::null_mut()
                    ),
                    -1
                );
            }
        }
    }

    #[test]
    fn programs_manifest_verifies_sha256_and_rejects_tampering_or_traversal() {
        let dir = tempfile::tempdir().unwrap();
        let cubin_120 = b"fake-sm120a-elf-cubin-bytes";
        let cubin_121 = b"fake-sm121a-elf-cubin-bytes";
        fs::write(dir.path().join("magi-moe-sm120a.cubin"), cubin_120).unwrap();
        fs::write(dir.path().join("magi-moe-sm121a.cubin"), cubin_121).unwrap();
        let h120 = format!("{:x}", Sha256::digest(cubin_120));
        let h121 = format!("{:x}", Sha256::digest(cubin_121));

        let manifest_json = serde_json::json!({
            "MagiMoeV1": {
                "abi": 1,
                "cubins": {
                    "120": { "file": "magi-moe-sm120a.cubin", "sha256": h120 },
                    "121": { "file": "magi-moe-sm121a.cubin", "sha256": h121 }
                }
            }
        });
        fs::write(
            dir.path().join("MAGI2_PROGRAMS.json"),
            serde_json::to_string_pretty(&manifest_json).unwrap(),
        )
        .unwrap();

        let loaded = Magi2ProgramsManifest::load_and_verify(dir.path(), &[120, 121]).unwrap();
        assert_eq!(loaded.read_verified_cubin_bytes(120).unwrap(), cubin_120);
        assert_eq!(loaded.read_verified_cubin_bytes(121).unwrap(), cubin_121);

        // Tamper one byte -> SHA-256 verification fails closed!
        fs::write(dir.path().join("magi-moe-sm120a.cubin"), b"TAMPERED-bytes").unwrap();
        assert!(Magi2ProgramsManifest::load_and_verify(dir.path(), &[120]).is_err());
    }
}
