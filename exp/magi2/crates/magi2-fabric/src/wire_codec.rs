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

    /// Serializes a `WirePacket` into compact little-endian wire bytes (28-byte header + payload)
    /// for real `cudaMemcpyPeerAsync` P2P staging buffers and TCP/RoCE `M2AT` attention frames.
    pub fn encode_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.wire_bytes() as usize + 32);
        out.extend_from_slice(b"M2WP");
        match self {
            Self::Bf16 {
                data,
                rows,
                valid_rows,
                num_heads,
                head_dim,
            } => {
                out.push(0); // BF16
                out.push(0); // no mean
                out.extend_from_slice(&0u16.to_le_bytes()); // block_size unused
                out.extend_from_slice(&(*rows as u32).to_le_bytes());
                out.extend_from_slice(&(*valid_rows as u32).to_le_bytes());
                out.extend_from_slice(&(*num_heads as u32).to_le_bytes());
                out.extend_from_slice(&(*head_dim as u32).to_le_bytes());
                for &v in data {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Self::Fp8E4m3 {
                packed,
                channel_mean_f32,
            } => {
                out.push(1); // FP8 E4M3
                out.push(u8::from(channel_mean_f32.is_some()));
                out.extend_from_slice(&(packed.block_size as u16).to_le_bytes());
                out.extend_from_slice(&(packed.rows as u32).to_le_bytes());
                out.extend_from_slice(&(packed.valid_rows as u32).to_le_bytes());
                out.extend_from_slice(&(packed.num_heads as u32).to_le_bytes());
                out.extend_from_slice(&(packed.head_dim as u32).to_le_bytes());
                out.extend_from_slice(&packed.data_fp8);
                for &s in &packed.scales_f32 {
                    out.extend_from_slice(&s.to_le_bytes());
                }
                if let Some(mean) = channel_mean_f32 {
                    for &m in mean {
                        out.extend_from_slice(&m.to_le_bytes());
                    }
                }
            }
            Self::Nvfp4 {
                packed,
                channel_mean_f32,
            } => {
                out.push(2); // NVFP4
                out.push(u8::from(channel_mean_f32.is_some()));
                out.extend_from_slice(&16u16.to_le_bytes());
                out.extend_from_slice(&(packed.rows as u32).to_le_bytes());
                out.extend_from_slice(&(packed.valid_rows as u32).to_le_bytes());
                out.extend_from_slice(&(packed.num_heads as u32).to_le_bytes());
                out.extend_from_slice(&(packed.head_dim as u32).to_le_bytes());
                out.extend_from_slice(&packed.data_nvfp4);
                out.extend_from_slice(&packed.block_scales_ue4m3);
                for &s in &packed.outer_scales_f32 {
                    out.extend_from_slice(&s.to_le_bytes());
                }
                if let Some(mean) = channel_mean_f32 {
                    for &m in mean {
                        out.extend_from_slice(&m.to_le_bytes());
                    }
                }
            }
        }
        out
    }

    /// Decodes a `WirePacket` from compact little-endian wire bytes produced by `encode_bytes`.
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, FabricError> {
        if bytes.len() < 24 || &bytes[0..4] != b"M2WP" {
            return Err(FabricError::Transport("invalid WirePacket header".into()));
        }
        let kind = bytes[4];
        let has_mean = bytes[5] != 0;
        let block_size = u16::from_le_bytes(bytes[6..8].try_into().unwrap()) as usize;
        let rows = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let valid_rows = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let num_heads = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        let head_dim = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
        let mut cursor = 24usize;

        let read_slice = |c: &mut usize, n: usize| -> Result<&[u8], FabricError> {
            let end = c
                .checked_add(n)
                .ok_or_else(|| FabricError::Transport("WirePacket slice overflow".into()))?;
            if end > bytes.len() {
                return Err(FabricError::Transport("WirePacket truncated".into()));
            }
            let s = &bytes[*c..end];
            *c = end;
            Ok(s)
        };
        let read_f32s = |c: &mut usize, count: usize| -> Result<Vec<f32>, FabricError> {
            let raw = read_slice(c, count * 4)?;
            Ok(raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect())
        };

        match kind {
            0 => {
                let elems = rows * num_heads * head_dim;
                let raw = read_slice(&mut cursor, elems * 2)?;
                let data = raw
                    .chunks_exact(2)
                    .map(|b| u16::from_le_bytes([b[0], b[1]]))
                    .collect();
                Ok(Self::Bf16 {
                    data,
                    rows,
                    valid_rows,
                    num_heads,
                    head_dim,
                })
            }
            1 => {
                if block_size == 0 || head_dim % block_size != 0 {
                    return Err(FabricError::Transport("invalid FP8 block_size".into()));
                }
                let data_fp8 = read_slice(&mut cursor, rows * num_heads * head_dim)?.to_vec();
                let scales_f32 = read_f32s(&mut cursor, rows * num_heads * (head_dim / block_size))?;
                let channel_mean_f32 = if has_mean {
                    Some(read_f32s(&mut cursor, num_heads * head_dim)?)
                } else {
                    None
                };
                Ok(Self::Fp8E4m3 {
                    packed: Fp8PackedQkv {
                        data_fp8,
                        scales_f32,
                        rows,
                        valid_rows,
                        num_heads,
                        head_dim,
                        block_size,
                    },
                    channel_mean_f32,
                })
            }
            2 => {
                if head_dim % 16 != 0 {
                    return Err(FabricError::Transport("invalid NVFP4 head_dim".into()));
                }
                let data_nvfp4 = read_slice(&mut cursor, rows * num_heads * (head_dim / 2))?.to_vec();
                let block_scales_ue4m3 =
                    read_slice(&mut cursor, rows * num_heads * (head_dim / 16))?.to_vec();
                let outer_scales_f32 = read_f32s(&mut cursor, rows * num_heads)?;
                let channel_mean_f32 = if has_mean {
                    Some(read_f32s(&mut cursor, num_heads * head_dim)?)
                } else {
                    None
                };
                Ok(Self::Nvfp4 {
                    packed: Nvfp4PackedQkv {
                        data_nvfp4,
                        block_scales_ue4m3,
                        outer_scales_f32,
                        rows,
                        valid_rows,
                        num_heads,
                        head_dim,
                    },
                    channel_mean_f32,
                })
            }
            other => Err(FabricError::Transport(format!(
                "unknown WirePacket kind {other}"
            ))),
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
