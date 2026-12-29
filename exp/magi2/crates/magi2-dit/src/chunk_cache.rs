//! Autoregressive multi-chunk prior-context KV cache (`ChunkKvCache`) for MAGI-2 DiT.
//!
//! Stores post-RoPE clean (`t = 0`) K and V tensors from prior generated video+audio chunks across
//! all 40 DiT layers, supporting persistent storage in `AttentionPrecision::Bf16`, `Fp8E4m3`
//! (with Smooth-K channel mean), or `Nvfp4` (blackwell E2M1 + UE4M3 block-16).

use crate::DitError;
use magi2_core::quant_attn::{
    compute_smooth_k_mean_bf16, dequantize_qkv_fp8_e4m3_bf16, dequantize_qkv_nvfp4_bf16,
    quantize_qkv_fp8_e4m3_bf16, quantize_qkv_nvfp4_bf16, AttentionPrecision, Fp8PackedQkv,
    Nvfp4PackedQkv, FP8_DEFAULT_BLOCK_SIZE,
};

#[derive(Debug, Clone)]
enum StoredKvPayload {
    Bf16 {
        k_bf16: Vec<u16>,
        v_bf16: Vec<u16>,
    },
    Fp8 {
        k_mean: Vec<f32>,
        k_fp8: Fp8PackedQkv,
        v_fp8: Fp8PackedQkv,
    },
    Nvfp4 {
        k_mean: Vec<f32>,
        k_nvfp4: Nvfp4PackedQkv,
        v_nvfp4: Nvfp4PackedQkv,
    },
}

#[derive(Debug, Clone)]
struct ChunkKvEntry {
    payload: StoredKvPayload,
}

#[derive(Debug, Clone)]
struct LayerKvCache {
    num_heads_kv: usize,
    head_dim: usize,
    entries: Vec<ChunkKvEntry>,
    total_rows: usize,
}

impl LayerKvCache {
    fn new(num_heads_kv: usize, head_dim: usize) -> Self {
        Self {
            num_heads_kv,
            head_dim,
            entries: Vec::new(),
            total_rows: 0,
        }
    }

    fn append(
        &mut self,
        k_bf16: &[u16],
        v_bf16: &[u16],
        rows: usize,
        precision: AttentionPrecision,
    ) -> Result<(), DitError> {
        let expected = rows * self.num_heads_kv * self.head_dim;
        if k_bf16.len() != expected || v_bf16.len() != expected {
            return Err(DitError::ShapeMismatch(format!(
                "ChunkKvCache append len mismatch: got ({}, {}), expected {expected}",
                k_bf16.len(),
                v_bf16.len()
            )));
        }
        if rows == 0 {
            return Ok(());
        }
        let payload = match precision {
            AttentionPrecision::Bf16 => StoredKvPayload::Bf16 {
                k_bf16: k_bf16.to_vec(),
                v_bf16: v_bf16.to_vec(),
            },
            AttentionPrecision::Fp8E4m3 => {
                let block_size = if self.head_dim % FP8_DEFAULT_BLOCK_SIZE == 0 {
                    FP8_DEFAULT_BLOCK_SIZE
                } else {
                    self.head_dim
                };
                let k_mean = compute_smooth_k_mean_bf16(
                    k_bf16,
                    rows,
                    rows,
                    self.num_heads_kv,
                    self.head_dim,
                )
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                let k_fp8 = quantize_qkv_fp8_e4m3_bf16(
                    k_bf16,
                    Some(&k_mean),
                    rows,
                    rows,
                    self.num_heads_kv,
                    self.head_dim,
                    block_size,
                )
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                let v_fp8 = quantize_qkv_fp8_e4m3_bf16(
                    v_bf16,
                    None,
                    rows,
                    rows,
                    self.num_heads_kv,
                    self.head_dim,
                    block_size,
                )
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                StoredKvPayload::Fp8 {
                    k_mean,
                    k_fp8,
                    v_fp8,
                }
            }
            AttentionPrecision::Nvfp4 => {
                let k_mean = compute_smooth_k_mean_bf16(
                    k_bf16,
                    rows,
                    rows,
                    self.num_heads_kv,
                    self.head_dim,
                )
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                let k_nvfp4 = quantize_qkv_nvfp4_bf16(
                    k_bf16,
                    Some(&k_mean),
                    rows,
                    rows,
                    self.num_heads_kv,
                    self.head_dim,
                )
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                let v_nvfp4 = quantize_qkv_nvfp4_bf16(
                    v_bf16,
                    None,
                    rows,
                    rows,
                    self.num_heads_kv,
                    self.head_dim,
                )
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                StoredKvPayload::Nvfp4 {
                    k_mean,
                    k_nvfp4,
                    v_nvfp4,
                }
            }
        };
        self.entries.push(ChunkKvEntry { payload });
        self.total_rows += rows;
        Ok(())
    }

    /// Materializes contiguous `[total_rows, num_heads_kv, head_dim]` BF16 `(K, V)` views on the fly
    /// (zero persistent dense cache when quantized!).
    fn materialize_bf16(&self) -> Result<(Vec<u16>, Vec<u16>), DitError> {
        let stride = self.num_heads_kv * self.head_dim;
        let mut k_out = Vec::with_capacity(self.total_rows * stride);
        let mut v_out = Vec::with_capacity(self.total_rows * stride);
        for entry in &self.entries {
            match &entry.payload {
                StoredKvPayload::Bf16 { k_bf16, v_bf16 } => {
                    k_out.extend_from_slice(k_bf16);
                    v_out.extend_from_slice(v_bf16);
                }
                StoredKvPayload::Fp8 {
                    k_mean,
                    k_fp8,
                    v_fp8,
                } => {
                    let kd = dequantize_qkv_fp8_e4m3_bf16(k_fp8, Some(k_mean))
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    let vd = dequantize_qkv_fp8_e4m3_bf16(v_fp8, None)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    k_out.extend_from_slice(&kd);
                    v_out.extend_from_slice(&vd);
                }
                StoredKvPayload::Nvfp4 {
                    k_mean,
                    k_nvfp4,
                    v_nvfp4,
                } => {
                    let kd = dequantize_qkv_nvfp4_bf16(k_nvfp4, Some(k_mean))
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    let vd = dequantize_qkv_nvfp4_bf16(v_nvfp4, None)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    k_out.extend_from_slice(&kd);
                    v_out.extend_from_slice(&vd);
                }
            }
        }
        Ok((k_out, v_out))
    }

    fn resident_bytes(&self) -> u64 {
        let mut total = 0u64;
        for entry in &self.entries {
            total += match &entry.payload {
                StoredKvPayload::Bf16 { k_bf16, v_bf16 } => ((k_bf16.len() + v_bf16.len()) * 2) as u64,
                StoredKvPayload::Fp8 {
                    k_mean,
                    k_fp8,
                    v_fp8,
                } => (k_mean.len() * 4) as u64 + k_fp8.wire_bytes() + v_fp8.wire_bytes(),
                StoredKvPayload::Nvfp4 {
                    k_mean,
                    k_nvfp4,
                    v_nvfp4,
                } => (k_mean.len() * 4) as u64 + k_nvfp4.wire_bytes() + v_nvfp4.wire_bytes(),
            };
        }
        total
    }
}

/// Multi-layer autoregressive chunk KV cache supporting quantized persistent storage.
#[derive(Debug, Clone)]
pub struct ChunkKvCache {
    pub num_layers: usize,
    pub num_heads_kv: usize,
    pub head_dim: usize,
    pub storage_precision: AttentionPrecision,
    pub chunks_committed: usize,
    layers: Vec<LayerKvCache>,
}

impl ChunkKvCache {
    pub fn new(
        num_layers: usize,
        num_heads_kv: usize,
        head_dim: usize,
        storage_precision: AttentionPrecision,
    ) -> Self {
        let layers = (0..num_layers)
            .map(|_| LayerKvCache::new(num_heads_kv, head_dim))
            .collect();
        Self {
            num_layers,
            num_heads_kv,
            head_dim,
            storage_precision,
            chunks_committed: 0,
            layers,
        }
    }

    pub fn cached_rows(&self, layer_idx: usize) -> usize {
        self.layers.get(layer_idx).map(|l| l.total_rows).unwrap_or(0)
    }

    pub fn append_layer_kv(
        &mut self,
        layer_idx: usize,
        k_bf16: &[u16],
        v_bf16: &[u16],
        rows: usize,
    ) -> Result<(), DitError> {
        let precision = self.storage_precision;
        let layer = self.layers.get_mut(layer_idx).ok_or_else(|| {
            DitError::InvalidArgument(format!("ChunkKvCache layer_idx {layer_idx} out of range"))
        })?;
        layer.append(k_bf16, v_bf16, rows, precision)
    }

    pub fn materialize_layer_bf16(
        &self,
        layer_idx: usize,
    ) -> Result<(Vec<u16>, Vec<u16>, usize), DitError> {
        let layer = self.layers.get(layer_idx).ok_or_else(|| {
            DitError::InvalidArgument(format!("ChunkKvCache layer_idx {layer_idx} out of range"))
        })?;
        if layer.total_rows == 0 {
            return Ok((Vec::new(), Vec::new(), 0));
        }
        let (k, v) = layer.materialize_bf16()?;
        Ok((k, v, layer.total_rows))
    }

    pub fn mark_chunk_committed(&mut self) {
        self.chunks_committed += 1;
    }

    pub fn total_resident_bytes(&self) -> u64 {
        self.layers.iter().map(|l| l.resident_bytes()).sum()
    }

    pub fn clear(&mut self) {
        for l in &mut self.layers {
            l.entries.clear();
            l.total_rows = 0;
        }
        self.chunks_committed = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magi2_core::oracle_math::f32_to_bf16_rne;

    #[test]
    fn chunk_kv_cache_supports_bf16_fp8_nvfp4_and_reports_reduced_bytes() {
        let rows = 16usize;
        let hkv = 2usize;
        let hd = 32usize;
        let k: Vec<u16> = (0..(rows * hkv * hd))
            .map(|i| f32_to_bf16_rne(((i as f32) * 0.13).sin() * 1.2))
            .collect();
        let v: Vec<u16> = (0..(rows * hkv * hd))
            .map(|i| f32_to_bf16_rne(((i as f32) * 0.17).cos() * 0.9))
            .collect();

        let mut c_bf16 = ChunkKvCache::new(2, hkv, hd, AttentionPrecision::Bf16);
        let mut c_fp8 = ChunkKvCache::new(2, hkv, hd, AttentionPrecision::Fp8E4m3);
        let mut c_nv4 = ChunkKvCache::new(2, hkv, hd, AttentionPrecision::Nvfp4);

        for c in [&mut c_bf16, &mut c_fp8, &mut c_nv4] {
            c.append_layer_kv(0, &k, &v, rows).unwrap();
            c.append_layer_kv(0, &k, &v, rows).unwrap();
            assert_eq!(c.cached_rows(0), 2 * rows);
            let (mk, mv, mr) = c.materialize_layer_bf16(0).unwrap();
            assert_eq!(mr, 2 * rows);
            assert_eq!(mk.len(), 2 * rows * hkv * hd);
            assert_eq!(mv.len(), 2 * rows * hkv * hd);
        }
        assert!(c_fp8.total_resident_bytes() < c_bf16.total_resident_bytes());
        assert!(c_nv4.total_resident_bytes() < c_fp8.total_resident_bytes());
    }
}
