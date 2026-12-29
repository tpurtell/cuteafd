//! Quantized Q/K/V wire packet codec (`Bf16 | Fp8E4m3 | Nvfp4` + Smooth-K) for 2× RTX Ulysses SP2
//! PCIe P2P all-to-all and Spark-distributed attention RoCEv2 transfers.

use crate::topology::FabricError;
use magi2_core::quant_attn::{
    compute_smooth_k_mean_bf16, dequantize_qkv_fp8_e4m3_bf16, dequantize_qkv_nvfp4_bf16,
    quantize_qkv_fp8_e4m3_bf16, quantize_qkv_nvfp4_bf16, AttentionPrecision, Fp8PackedQkv,
    Nvfp4PackedQkv, FP8_DEFAULT_BLOCK_SIZE,
};

#[derive(Debug, Clone)]
pub enum WirePacket {
    Bf16 {
        data: Vec<u16>,
        rows: usize,
        valid_rows: usize,
        num_heads: usize,
        head_dim: usize,
    },
    Fp8E4m3 {
        packed: Fp8PackedQkv,
        channel_mean_f32: Option<Vec<f32>>,
    },
    Nvfp4 {
        packed: Nvfp4PackedQkv,
        channel_mean_f32: Option<Vec<f32>>,
    },
}

impl WirePacket {
    pub fn precision(&self) -> AttentionPrecision {
        match self {
            Self::Bf16 { .. } => AttentionPrecision::Bf16,
            Self::Fp8E4m3 { .. } => AttentionPrecision::Fp8E4m3,
            Self::Nvfp4 { .. } => AttentionPrecision::Nvfp4,
        }
    }

    pub fn raw_bf16_bytes(&self) -> u64 {
        match self {
            Self::Bf16 { data, .. } => (data.len() * 2) as u64,
            Self::Fp8E4m3 { packed, .. } => (packed.rows * packed.num_heads * packed.head_dim * 2) as u64,
            Self::Nvfp4 { packed, .. } => (packed.rows * packed.num_heads * packed.head_dim * 2) as u64,
        }
    }

    /// Exact compressed payload bytes crossing P2P or RoCEv2.
    pub fn wire_bytes(&self) -> u64 {
        match self {
            Self::Bf16 { data, .. } => (data.len() * 2) as u64,
            Self::Fp8E4m3 {
                packed,
                channel_mean_f32,
            } => {
                let mean_b = channel_mean_f32.as_ref().map(|m| m.len() * 4).unwrap_or(0) as u64;
                packed.wire_bytes() + mean_b
            }
            Self::Nvfp4 {
                packed,
                channel_mean_f32,
            } => {
                let mean_b = channel_mean_f32.as_ref().map(|m| m.len() * 4).unwrap_or(0) as u64;
                packed.wire_bytes() + mean_b
            }
        }
    }
}

/// Encodes `[rows, num_heads, head_dim]` BF16 into a `WirePacket` at the selected
/// `AttentionPrecision` (with optional Smooth-K channel-mean extraction for Keys!).
pub fn encode_wire_packet(
    src_bf16: &[u16],
    rows: usize,
    valid_rows: usize,
    num_heads: usize,
    head_dim: usize,
    precision: AttentionPrecision,
    use_smooth_k: bool,
) -> Result<WirePacket, FabricError> {
    match precision {
        AttentionPrecision::Bf16 => Ok(WirePacket::Bf16 {
            data: src_bf16.to_vec(),
            rows,
            valid_rows,
            num_heads,
            head_dim,
        }),
        AttentionPrecision::Fp8E4m3 => {
            let block_size = if head_dim % FP8_DEFAULT_BLOCK_SIZE == 0 {
                FP8_DEFAULT_BLOCK_SIZE
            } else {
                head_dim
            };
            let mean = if use_smooth_k {
                Some(compute_smooth_k_mean_bf16(
                    src_bf16,
                    rows,
                    valid_rows,
                    num_heads,
                    head_dim,
                )?)
            } else {
                None
            };
            let packed = quantize_qkv_fp8_e4m3_bf16(
                src_bf16,
                mean.as_deref(),
                rows,
                valid_rows,
                num_heads,
                head_dim,
                block_size,
            )?;
            Ok(WirePacket::Fp8E4m3 {
                packed,
                channel_mean_f32: mean,
            })
        }
        AttentionPrecision::Nvfp4 => {
            let mean = if use_smooth_k {
                Some(compute_smooth_k_mean_bf16(
                    src_bf16,
                    rows,
                    valid_rows,
                    num_heads,
                    head_dim,
                )?)
            } else {
                None
            };
            let packed = quantize_qkv_nvfp4_bf16(
                src_bf16,
                mean.as_deref(),
                rows,
                valid_rows,
                num_heads,
                head_dim,
            )?;
            Ok(WirePacket::Nvfp4 {
                packed,
                channel_mean_f32: mean,
            })
        }
    }
}

/// Decodes a `WirePacket` back to `[rows, num_heads, head_dim]` BF16 (restoring Smooth-K mean if present).
pub fn decode_wire_packet(pkt: &WirePacket) -> Result<Vec<u16>, FabricError> {
    match pkt {
        WirePacket::Bf16 { data, .. } => Ok(data.clone()),
        WirePacket::Fp8E4m3 {
            packed,
            channel_mean_f32,
        } => Ok(dequantize_qkv_fp8_e4m3_bf16(packed, channel_mean_f32.as_deref())?),
        WirePacket::Nvfp4 {
            packed,
            channel_mean_f32,
        } => Ok(dequantize_qkv_nvfp4_bf16(packed, channel_mean_f32.as_deref())?),
    }
}

/// Decodes a `WirePacket` directly into Smooth-K zero-mean domain alongside the extracted `k_mean`
/// (so attention can run in SageAttention2++ shifted-sink mode without adding `k_mean` back).
pub fn decode_wire_packet_smooth_k(
    pkt: &WirePacket,
) -> Result<(Vec<u16>, Option<Vec<f32>>), FabricError> {
    match pkt {
        WirePacket::Bf16 { data, .. } => Ok((data.clone(), None)),
        WirePacket::Fp8E4m3 {
            packed,
            channel_mean_f32,
        } => Ok((
            dequantize_qkv_fp8_e4m3_bf16(packed, None)?,
            channel_mean_f32.clone(),
        )),
        WirePacket::Nvfp4 {
            packed,
            channel_mean_f32,
        } => Ok((
            dequantize_qkv_nvfp4_bf16(packed, None)?,
            channel_mean_f32.clone(),
        )),
    }
}
