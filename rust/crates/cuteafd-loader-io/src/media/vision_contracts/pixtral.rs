//! Shared Layer-1 contract for Pixtral 30L bundled vision towers (NemoChonk Nano/Flash).
//!
//! Pure geometry, header validation, packed weight arena layout, axial RoPE frequencies,
//! and exact native `scratch_mistral` byte accounting — shared verbatim by `StillTowerInventory`,
//! `cuteafd-loader-nemochonk`, and `cuteafd-daemon-shared::shared::vision::mistral`.
use anyhow::{ensure, Context, Result};
use cuteafd_core::DType;
use serde_json::Value;
use std::collections::BTreeMap;

use crate::SafetensorsTensorMetadata;

/// Native tower selector (`cuteafd_ffi::vision::MISTRAL_RESERVED`).
pub const RESERVED: u32 = 4;
pub const HIDDEN: usize = 2048;
pub const DEPTH: usize = 30;
pub const HEADS: usize = 16;
pub const HEAD_DIM: usize = 128;
pub const INTERMEDIATE: usize = 6144;
pub const PATCH: usize = 14;
pub const MERGE: usize = 2;
pub const MERGED: usize = HIDDEN * MERGE * MERGE;
pub const MAX_SIDE: usize = 55;
/// Largest merged image (`[IMG]` rows) the resident tower admits: `1540 / 28 = 55` per side.
pub const MAX_MERGED_TOKENS: usize = MAX_SIDE * MAX_SIDE;
/// Largest LM span (`55 * (55 + 1)`) including one `[IMG_BREAK]`/`[IMG_END]` per merged row.
pub const MAX_SPAN_TOKENS: usize = MAX_SIDE * (MAX_SIDE + 1);

const CHUNK: u64 = 4096;
const BLAS_BYTES: u64 = 4 << 20;

/// Largest merged `[IMG]` row count of any `h x w` grid (`1 <= h, w <= max_edge`) whose LM span
/// `h * (w + 1)` fits within `span_tokens`.
pub fn merged_capacity_for_edge(span_tokens: usize, max_edge: usize) -> usize {
    let edge = max_edge.min(MAX_SIDE);
    (1..=edge)
        .map(|h| h * (span_tokens / h).saturating_sub(1).min(edge))
        .max()
        .unwrap_or(0)
}

/// Largest merged `[IMG]` row count of any `h x w` grid (`h, w <= 55`) whose LM span
/// `h * (w + 1)` fits within `span_tokens`.
pub fn merged_capacity(span_tokens: usize) -> usize {
    merged_capacity_for_edge(span_tokens, MAX_SIDE)
}

/// Axial frequencies in Pixtral's interleaved order: `inv_freq[0::2]` (height)
/// then `inv_freq[1::2]` (width), 32 each, over `head_dim = 128`.
pub fn axial_inv_freq() -> [f32; HEAD_DIM / 2] {
    let base: Vec<f32> = (0..HEAD_DIM / 2)
        .map(|i| 1.0 / 10000f32.powf((2 * i) as f32 / HEAD_DIM as f32))
        .collect();
    std::array::from_fn(|i| {
        if i < HEAD_DIM / 4 {
            base[2 * i]
        } else {
            base[2 * (i - HEAD_DIM / 4) + 1]
        }
    })
}

/// Whether `name` is one of the Pixtral 30L consolidated vision tower / merger / adapter keys.
pub fn is_vision_tensor(name: &str) -> bool {
    name.starts_with("vision_encoder.")
        || name == "pre_mm_projector_norm.weight"
        || name == "patch_merger.merging_layer.weight"
        || name == "vision_language_adapter.w_in.weight"
        || name == "vision_language_adapter.w_out.weight"
}

/// Validated Pixtral 30L contract parsed from NemoChonk's `params.json`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NemoChonkPixtralContract {
    pub lm_hidden: usize,
    pub norm_eps: f32,
    pub tanh_gelu: bool,
    pub image_token_id: u32,
    pub image_break_token_id: u32,
    pub image_end_token_id: u32,
    pub max_image_size: usize,
}

impl NemoChonkPixtralContract {
    /// Parse and validate the bundled Pixtral 30L tower from NemoChonk `params.json`.
    pub fn from_params(config: &Value) -> Result<Self> {
        let v = config
            .get("vision_encoder")
            .filter(|val| val.is_object())
            .context("NemoChonk params.json lacks vision_encoder object")?;
        for (name, expected) in [
            ("hidden_size", HIDDEN),
            ("num_hidden_layers", DEPTH),
            ("num_attention_heads", HEADS),
            ("intermediate_size", INTERMEDIATE),
            ("patch_size", PATCH),
            ("spatial_merge_size", MERGE),
        ] {
            let got = v.get(name).and_then(Value::as_u64);
            ensure!(
                got == Some(expected as u64),
                "NemoChonk vision_encoder.{name}={got:?}; expected {expected}"
            );
        }
        let channels = v.get("num_channels").and_then(Value::as_u64).unwrap_or(3);
        ensure!(channels == 3, "NemoChonk vision_encoder.num_channels={channels}; expected 3");
        let rope_theta = v.get("rope_theta").and_then(Value::as_f64);
        ensure!(
            rope_theta == Some(10000.0),
            "NemoChonk vision_encoder.rope_theta={rope_theta:?}; expected 10000.0"
        );
        let pre_norm = v
            .get("add_pre_mm_projector_layer_norm")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        ensure!(
            pre_norm,
            "NemoChonk Pixtral tower requires add_pre_mm_projector_layer_norm=true"
        );
        let adapter_bias = v
            .get("adapter_bias")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        ensure!(
            !adapter_bias,
            "NemoChonk Pixtral tower requires adapter_bias=false"
        );
        let tanh_gelu = v
            .get("projector_gelu_tanh_approximate")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let lm_hidden = config
            .get("dim")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .context("NemoChonk params.json lacks dim")?;
        ensure!(
            matches!(lm_hidden, 3072 | 5632),
            "NemoChonk Pixtral LM output width {lm_hidden} unsupported (expected 3072 Nano or 5632 Flash)"
        );
        let norm_eps = config
            .get("norm_eps")
            .and_then(Value::as_f64)
            .context("NemoChonk params.json lacks norm_eps")?;
        ensure!(
            (norm_eps - 1e-5).abs() < 1e-12,
            "NemoChonk Pixtral norm_eps={norm_eps}; expected 1e-5"
        );
        let image_size = v
            .get("image_size")
            .and_then(Value::as_u64)
            .context("NemoChonk vision_encoder lacks image_size")?;
        let max_image_size = v
            .get("max_image_size")
            .and_then(Value::as_u64)
            .unwrap_or(image_size);
        let max_image_size = usize::try_from(max_image_size).context("max_image_size overflow")?;
        let cell = PATCH * MERGE;
        ensure!(
            max_image_size >= cell && max_image_size <= MAX_SIDE * cell,
            "NemoChonk vision_encoder.max_image_size={max_image_size} outside {cell}..={}",
            MAX_SIDE * cell
        );
        let token_id = |k: &str| -> Result<u32> {
            let raw = v
                .get(k)
                .and_then(Value::as_u64)
                .with_context(|| format!("NemoChonk vision_encoder lacks {k}"))?;
            u32::try_from(raw).with_context(|| format!("NemoChonk vision_encoder.{k} overflows u32"))
        };
        let image_token_id = token_id("image_token_id")?;
        let image_break_token_id = token_id("image_break_token_id")?;
        let image_end_token_id = token_id("image_end_token_id")?;
        ensure!(
            image_token_id != image_break_token_id
                && image_token_id != image_end_token_id
                && image_break_token_id != image_end_token_id,
            "NemoChonk vision_encoder marker token IDs must be distinct"
        );
        Ok(Self {
            lm_hidden,
            norm_eps: 1e-5,
            tanh_gelu,
            image_token_id,
            image_break_token_id,
            image_end_token_id,
            max_image_size,
        })
    }

    pub fn merged_edge(&self) -> usize {
        self.max_image_size.div_ceil(PATCH * MERGE)
    }

    pub fn max_merged_tokens(&self) -> usize {
        let edge = self.merged_edge();
        edge * edge
    }

    pub fn max_span_tokens(&self) -> usize {
        let edge = self.merged_edge();
        edge * (edge + 1)
    }

    /// Largest merged `[IMG]` row count of any grid bounded on BOTH axes by `self.merged_edge()`
    /// whose LM span `h * (w + 1)` fits within `span_tokens`.
    pub fn merged_capacity(&self, span_tokens: usize) -> usize {
        merged_capacity_for_edge(span_tokens, self.merged_edge())
    }

    /// Every tower tensor in native packing order with its BF16 shape (276 tensors).
    pub fn tower_tensors(&self) -> Vec<(String, Vec<usize>)> {
        let mut out = vec![
            ("vision_encoder.patch_conv.weight".into(), vec![HIDDEN, 3, PATCH, PATCH]),
            ("vision_encoder.ln_pre.weight".into(), vec![HIDDEN]),
        ];
        for i in 0..DEPTH {
            let p = format!("vision_encoder.transformer.layers.{i}");
            // wq | wk | wv adjacent and w1 | w3 adjacent match native fused GEMM layout.
            for (name, shape) in [
                ("attention.wq.weight", vec![HIDDEN, HIDDEN]),
                ("attention.wk.weight", vec![HIDDEN, HIDDEN]),
                ("attention.wv.weight", vec![HIDDEN, HIDDEN]),
                ("attention.wo.weight", vec![HIDDEN, HIDDEN]),
                ("feed_forward.w1.weight", vec![INTERMEDIATE, HIDDEN]),
                ("feed_forward.w3.weight", vec![INTERMEDIATE, HIDDEN]),
                ("feed_forward.w2.weight", vec![HIDDEN, INTERMEDIATE]),
                ("attention_norm.weight", vec![HIDDEN]),
                ("ffn_norm.weight", vec![HIDDEN]),
            ] {
                out.push((format!("{p}.{name}"), shape));
            }
        }
        out.extend([
            ("pre_mm_projector_norm.weight".into(), vec![HIDDEN]),
            ("patch_merger.merging_layer.weight".into(), vec![HIDDEN, MERGED]),
            ("vision_language_adapter.w_in.weight".into(), vec![self.lm_hidden, HIDDEN]),
            ("vision_language_adapter.w_out.weight".into(), vec![self.lm_hidden, self.lm_hidden]),
        ]);
        out
    }

    /// Exact resident regions of the packed vision weight arena:
    /// 276 BF16 tower tensors + `[IMG_BREAK]` row + `[IMG_END]` row + 64 FP32 `rotary.inv_freq`.
    pub fn resident_regions(&self) -> Vec<(String, usize)> {
        let mut regions: Vec<(String, usize)> = self
            .tower_tensors()
            .into_iter()
            .map(|(name, shape)| (name, shape.into_iter().product::<usize>() * 2))
            .collect();
        let row_bytes = self.lm_hidden * 2;
        regions.push((format!("tok_embeddings.weight[{}]", self.image_break_token_id), row_bytes));
        regions.push((format!("tok_embeddings.weight[{}]", self.image_end_token_id), row_bytes));
        regions.push(("rotary.inv_freq".into(), (HEAD_DIM / 2) * 4));
        regions
    }

    /// Exact 256-byte aligned resident weight arena bytes, matching `NativeVision::required`
    /// and `WeightArenaLayout::new` byte-for-byte.
    pub fn resident_weight_bytes(&self) -> u64 {
        let align = |n: u64| (n + 255) & !255;
        let mut cursor = 0u64;
        for (_, bytes) in self.resident_regions() {
            cursor = align(cursor) + bytes as u64;
        }
        cursor
    }

    /// Header-only tensor validation against checkpoint safetensors headers.
    pub fn validate_tensors<'a>(
        &self,
        tensors: impl IntoIterator<Item = &'a SafetensorsTensorMetadata>,
    ) -> Result<()> {
        let map: BTreeMap<&str, &SafetensorsTensorMetadata> =
            tensors.into_iter().map(|m| (m.name.as_str(), m)).collect();
        let expected = self.tower_tensors();
        for (name, shape) in &expected {
            let meta = map
                .get(name.as_str())
                .with_context(|| format!("missing Pixtral vision tensor {name}"))?;
            let bytes = (shape.iter().product::<usize>() * 2) as u64;
            ensure!(
                meta.dtype == DType::Bf16 && meta.shape == *shape && meta.byte_length == bytes,
                "{name}: got {:?} {:?} ({} B); expected BF16 {shape:?} ({bytes} B)",
                meta.dtype,
                meta.shape,
                meta.byte_length
            );
        }
        let vision_count = map.keys().filter(|name| is_vision_tensor(name)).count();
        ensure!(
            vision_count == expected.len(),
            "unexpected Pixtral vision tensor count: found {vision_count}, expected {}",
            expected.len()
        );
        let emb = map
            .get("tok_embeddings.weight")
            .context("missing tok_embeddings.weight for Pixtral marker rows")?;
        let vocab = emb.shape.first().copied().unwrap_or(0);
        ensure!(
            emb.dtype == DType::Bf16
                && emb.shape == [vocab, self.lm_hidden]
                && (self.image_break_token_id as usize) < vocab
                && (self.image_end_token_id as usize) < vocab,
            "tok_embeddings.weight must be BF16 [vocab, {}] holding markers [{}, {}]",
            self.lm_hidden,
            self.image_break_token_id,
            self.image_end_token_id
        );
        Ok(())
    }
}

/// Exact mirror of native `vision_mistral.cuh::scratch_mistral(o, max_merged, lm_hidden)`
/// (including 4 MiB cuBLAS workspace), 256-byte aligned per arena buffer.
pub fn scratch_bytes(max_merged: u64, lm_hidden: usize) -> Result<u64> {
    ensure!(
        (1..=MAX_MERGED_TOKENS as u64).contains(&max_merged),
        "Pixtral merged token capacity {max_merged} outside 1..={MAX_MERGED_TOKENS}"
    );
    let d = u64::try_from(lm_hidden).context("Pixtral lm_hidden overflows u64")?;
    let n = max_merged.checked_mul(4).context("Pixtral patches overflow")?;
    let span = max_merged
        .checked_add(MAX_SIDE as u64)
        .context("Pixtral span overflow")?;
    let align = |b: u64| -> Result<u64> {
        b.checked_add(255)
            .map(|v| v & !255)
            .context("Pixtral scratch alignment overflow")
    };
    let mul = |vals: &[u64]| -> Result<u64> {
        vals.iter()
            .try_fold(1u64, |acc, &v| acc.checked_mul(v))
            .context("Pixtral scratch product overflow")
    };
    let parts = [
        mul(&[n, HIDDEN as u64, 4])?,
        mul(&[n, HIDDEN as u64, 4])?,
        mul(&[n, HIDDEN as u64, 2])?,
        mul(&[n, 588, 2])?,
        mul(&[n, HIDDEN as u64, 2])?,
        mul(&[n, HIDDEN as u64, 2])?,
        mul(&[n, HIDDEN as u64, 2])?,
        mul(&[n, HIDDEN as u64, 2])?,
        mul(&[span, d, 2])?,
        CHUNK * 3 * HIDDEN as u64 * 4,
        CHUNK * HIDDEN as u64 * 4,
        CHUNK * 2 * INTERMEDIATE as u64 * 4,
        CHUNK * INTERMEDIATE as u64 * 2,
        mul(&[CHUNK, d, 4])?,
        mul(&[CHUNK, d, 2])?,
        mul(&[CHUNK, d, 4])?,
        mul(&[n, 588])?,
        3 * 256 * 4,
        mul(&[n, 2, 4])?,
        16384 * HEADS as u64 * 4,
        2 * 4,
        BLAS_BYTES,
    ];
    parts.iter().try_fold(0u64, |sum, &b| {
        sum.checked_add(align(b)?)
            .context("Pixtral scratch total overflow")
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_params(dim: usize) -> Value {
        json!({
            "dim": dim,
            "norm_eps": 1e-5,
            "vision_encoder": {
                "hidden_size": 2048,
                "intermediate_size": 6144,
                "num_hidden_layers": 30,
                "num_attention_heads": 16,
                "patch_size": 14,
                "spatial_merge_size": 2,
                "num_channels": 3,
                "image_size": 1540,
                "max_image_size": 1540,
                "rope_theta": 10000.0,
                "add_pre_mm_projector_layer_norm": true,
                "adapter_bias": false,
                "projector_gelu_tanh_approximate": true,
                "image_token_id": 10,
                "image_break_token_id": 12,
                "image_end_token_id": 13
            }
        })
    }

    #[test]
    fn nano_and_flash_contracts_parse_and_size_deterministically() {
        let nano = NemoChonkPixtralContract::from_params(&sample_params(3072)).unwrap();
        let flash = NemoChonkPixtralContract::from_params(&sample_params(5632)).unwrap();
        assert_eq!(nano.tower_tensors().len(), 276);
        assert_eq!(nano.resident_regions().len(), 279);
        assert!(nano.tanh_gelu && flash.tanh_gelu);
        assert_eq!((nano.max_merged_tokens(), nano.max_span_tokens()), (3025, 3080));
        assert!(flash.resident_weight_bytes() > nano.resident_weight_bytes());
        assert_eq!(nano.resident_weight_bytes() % 256, 0);
        assert_eq!(flash.resident_weight_bytes() % 256, 0);
        assert!(scratch_bytes(3025, 5632).unwrap() > scratch_bytes(3025, 3072).unwrap());
        assert!(scratch_bytes(0, 3072).is_err());
        assert!(scratch_bytes(3026, 3072).is_err());
    }

    #[test]
    fn merged_capacity_respects_contract_edge_at_420px_and_ceils_1536px() {
        // 420px -> 15 cells per axis -> max_merged = 225, max_span = 240.
        // Unbounded 55-cell inversion permits 5x47=235, which exceeds 15 cells on the width axis;
        // contract-bounded inversion caps BOTH axes at 15 and yields 225.
        let mut p420 = sample_params(3072);
        p420["vision_encoder"]["image_size"] = json!(420);
        p420["vision_encoder"]["max_image_size"] = json!(420);
        let c420 = NemoChonkPixtralContract::from_params(&p420).unwrap();
        assert_eq!(c420.merged_edge(), 15);
        assert_eq!(c420.max_merged_tokens(), 225);
        assert_eq!(c420.max_span_tokens(), 240);
        assert_eq!(merged_capacity(240), 235);
        assert_eq!(c420.merged_capacity(240), 225);
        assert_eq!(c420.merged_capacity(3080), 225);
        assert_eq!(merged_capacity_for_edge(240, 15), 225);

        // 1536px -> ceil(1536 / 28) = 55 (not floor 54) -> max_merged = 3025, max_span = 3080.
        let mut p1536 = sample_params(5632);
        p1536["vision_encoder"]["image_size"] = json!(1536);
        p1536["vision_encoder"]["max_image_size"] = json!(1536);
        let c1536 = NemoChonkPixtralContract::from_params(&p1536).unwrap();
        assert_eq!(c1536.merged_edge(), 55);
        assert_eq!(c1536.max_merged_tokens(), 3025);
        assert_eq!(c1536.max_span_tokens(), 3080);
        assert_eq!(c1536.merged_capacity(3080), 3025);
    }
}
