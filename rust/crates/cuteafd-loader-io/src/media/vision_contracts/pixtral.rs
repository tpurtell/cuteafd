//! Shared Layer-1 contract for Pixtral 30L bundled vision towers (NemoChonk Nano/Flash).
//!
//! Pure geometry, header validation, packed weight arena layout, axial RoPE frequencies,
//! and exact native `scratch_mistral` byte accounting — shared verbatim by `StillTowerInventory`,
//! `cuteafd-loader-nemochonk`, and `cuteafd-daemon-shared::shared::vision::mistral`.
use anyhow::{ensure, Context, Result};
use cuteafd_core::DType;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

use crate::formats::fitq2::{Bf16Rows, Kind, Manifest, Record, FITQ2_FQ6_MARKER};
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

/// The matrices that a FITQ 2.0 package may store as `fq6`, as patterns of
/// [`Forms::decoded`](crate::formats::fitq2::Forms::decoded): they are decoded to BF16 while loading.
/// The patch convolution and the norms are always BF16.
pub const DECODED_MATRICES: &[&str] = &[
    "vision_encoder.transformer.layers.*.attention.wq.weight",
    "vision_encoder.transformer.layers.*.attention.wk.weight",
    "vision_encoder.transformer.layers.*.attention.wv.weight",
    "vision_encoder.transformer.layers.*.attention.wo.weight",
    "vision_encoder.transformer.layers.*.feed_forward.w1.weight",
    "vision_encoder.transformer.layers.*.feed_forward.w2.weight",
    "vision_encoder.transformer.layers.*.feed_forward.w3.weight",
    "patch_merger.merging_layer.weight",
    "vision_language_adapter.w_in.weight",
    "vision_language_adapter.w_out.weight",
];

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
            ("num_channels", 3),
        ] {
            let got = v.get(name).and_then(Value::as_u64);
            ensure!(
                got == Some(expected as u64),
                "NemoChonk vision_encoder.{name}={got:?}; expected {expected}"
            );
        }
        let rope_theta = v.get("rope_theta").and_then(Value::as_f64);
        ensure!(
            rope_theta == Some(10000.0),
            "NemoChonk vision_encoder.rope_theta={rope_theta:?}; expected 10000.0"
        );
        let flag = |k: &str| {
            v.get(k)
                .and_then(Value::as_bool)
                .with_context(|| format!("NemoChonk params.json lacks vision_encoder.{k}"))
        };
        let pre_norm = flag("add_pre_mm_projector_layer_norm")?;
        ensure!(
            pre_norm,
            "NemoChonk Pixtral tower requires add_pre_mm_projector_layer_norm=true"
        );
        let adapter_bias = flag("adapter_bias")?;
        ensure!(
            !adapter_bias,
            "NemoChonk Pixtral tower requires adapter_bias=false"
        );
        let tanh_gelu = flag("projector_gelu_tanh_approximate")?;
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
        let max_image_size = v
            .get("max_image_size")
            .and_then(Value::as_u64)
            .context("NemoChonk params.json lacks vision_encoder.max_image_size")?;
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
                .with_context(|| format!("NemoChonk params.json lacks vision_encoder.{k}"))?;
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

    /// Check the tower of a FITQ 2.0 package: exact BF16 tensors and `fq6` matrices that become BF16
    /// while loading. Any other code, rotation, shape or part size is refused by name. Returns the
    /// largest host workspace that decoding one matrix or one `int8row` marker row takes; the resident
    /// tower is the BF16 one either way.
    pub fn check_fitq2(&self, manifest: &Manifest) -> Result<u64> {
        let part = |name: &str, record: &Record, field: &str, bytes: usize| {
            let part = record.parts.get(field).with_context(|| format!("{name}: missing part {field}"))?;
            ensure!(
                part.byte_length == bytes as u64 && (field != "data" || part.dtype == DType::Bf16),
                "{name}: part {field} has {} B of {:?}; expected {bytes} B{}",
                part.byte_length,
                part.dtype,
                if field == "data" { " of BF16" } else { "" }
            );
            Ok(())
        };
        let mut host = 0;
        let expected = self.tower_tensors();
        for (name, shape) in &expected {
            let record = manifest
                .records
                .get(name)
                .with_context(|| format!("missing Pixtral vision tensor {name}"))?;
            ensure!(record.shape == *shape, "{name}: shape {:?}; expected {shape:?}", record.shape);
            match &record.kind {
                Kind::Exact => {
                    part(name, record, "data", shape.iter().product::<usize>() * 2)?;
                }
                Kind::Decoded { marker: FITQ2_FQ6_MARKER, rot_in: 128, rot_out: 1, sign_in } => {
                    ensure!(shape.len() == 2, "{name}: only the tower's matrices may be fq6");
                    let (rows, cols) = (shape[0], shape[1]);
                    part(name, record, "streams", rows * cols * 6 / 8)?;
                    part(name, record, "s_row", rows * 4)?;
                    let signs = manifest
                        .records
                        .get(sign_in)
                        .with_context(|| format!("{name}: missing input signs {sign_in}"))?;
                    ensure!(
                        signs.kind == Kind::Signs && signs.shape == [cols],
                        "{name}: input signs {sign_in} do not hold {cols} values"
                    );
                    part(sign_in, signs, "bits", cols / 8)?;
                    host = host.max(Bf16Rows::host_bytes(&record.kind, [rows, cols])?);
                }
                kind => anyhow::bail!(
                    "{name}: the Pixtral tower loads exact BF16 tensors and fq6 matrices with rotations 128 and 1, not {kind:?}"
                ),
            }
        }
        let known: BTreeSet<&str> = expected.iter().map(|(name, _)| name.as_str()).collect();
        if let Some(name) = manifest.records.keys().find(|name| is_vision_tensor(name) && !known.contains(name.as_str())) {
            anyhow::bail!("{name}: not a tensor of the Pixtral tower");
        }
        let name = "tok_embeddings.weight";
        let embedding = manifest.records.get(name).with_context(|| format!("missing {name} for the image marker rows"))?;
        ensure!(
            matches!(embedding.kind, Kind::Exact | Kind::Int8Row),
            "{name}: the image marker rows need BF16 or int8row, not {:?}",
            embedding.kind
        );
        let vocab = embedding.shape.first().copied().unwrap_or(0);
        ensure!(
            embedding.shape == [vocab, self.lm_hidden]
                && (self.image_break_token_id.max(self.image_end_token_id) as usize) < vocab,
            "{name}: shape {:?} does not hold markers [{}, {}] of width {}",
            embedding.shape,
            self.image_break_token_id,
            self.image_end_token_id,
            self.lm_hidden
        );
        if embedding.kind == Kind::Exact {
            part(name, embedding, "data", vocab * self.lm_hidden * 2)?;
        } else {
            part(name, embedding, "scale", vocab * 2)?;
            part(name, embedding, "u8", vocab * self.lm_hidden)?;
            host = host.max(Bf16Rows::host_bytes(&Kind::Int8Row, [1, self.lm_hidden])?);
        }
        Ok(host as u64)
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

    #[test]
    fn every_setting_must_be_in_params_json_and_the_error_names_it() {
        for key in [
            "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "patch_size",
            "spatial_merge_size", "num_channels", "max_image_size", "rope_theta", "add_pre_mm_projector_layer_norm",
            "adapter_bias", "projector_gelu_tanh_approximate", "image_token_id", "image_break_token_id",
            "image_end_token_id",
        ] {
            let mut params = sample_params(5632);
            params["vision_encoder"].as_object_mut().unwrap().remove(key).unwrap();
            let error = format!("{:#}", NemoChonkPixtralContract::from_params(&params).unwrap_err());
            assert!(error.contains(key), "{key}: {error}");
        }
    }

    const GATES: [&str; 2] = [
        "vision_encoder.transformer.layers.1.feed_forward.w1.weight",
        "vision_encoder.transformer.layers.2.feed_forward.w1.weight",
    ];

    /// The records of a package whose matrices are `fq6` except `exact`.
    fn stored(contract: &NemoChonkPixtralContract, exact: &[&str]) -> Manifest {
        let record = |kind: Kind, shape: &[usize], parts: &[(&str, DType, usize)]| Record {
            kind,
            shape: shape.to_vec(),
            layer: -1,
            role: "vision".into(),
            shard: "model.safetensors".into(),
            parts: parts
                .iter()
                .map(|(field, dtype, bytes)| {
                    let part = SafetensorsTensorMetadata {
                        name: (*field).into(),
                        dtype: dtype.clone(),
                        shape: vec![*bytes],
                        byte_offset: 0,
                        byte_length: *bytes as u64,
                    };
                    ((*field).to_owned(), part)
                })
                .collect(),
        };
        let mut records = std::collections::BTreeMap::new();
        for (name, shape) in contract.tower_tensors() {
            if shape.len() == 2 && !exact.contains(&name.as_str()) {
                let sign_in = format!("VISION.in.{name}");
                records.insert(sign_in.clone(), record(Kind::Signs, &shape[1..], &[("bits", DType::from_safetensors("U32"), shape[1] / 8)]));
                let kind = Kind::Decoded { marker: FITQ2_FQ6_MARKER, rot_in: 128, rot_out: 1, sign_in };
                let parts = [("streams", DType::from_safetensors("U32"), shape[0] * shape[1] / 4 * 3), ("s_row", DType::F32, shape[0] * 4)];
                records.insert(name, record(kind, &shape, &parts));
            } else {
                let bytes = shape.iter().product::<usize>() * 2;
                records.insert(name, record(Kind::Exact, &shape, &[("data", DType::Bf16, bytes)]));
            }
        }
        let lm = contract.lm_hidden;
        records.insert(
            "tok_embeddings.weight".into(),
            record(Kind::Int8Row, &[64, lm], &[("scale", DType::F16, 128), ("u8", DType::U8, 64 * lm)]),
        );
        Manifest {
            records,
            shards: vec![],
            a8: crate::formats::fitq2::A8Block::Default,
            weights_sha256: String::new(),
            addendum: None,
            names_layers: "layers.".into(),
            names_experts: "experts".into(),
            ragged: None,
        }
    }

    #[test]
    fn stored_tower_may_mix_formats_and_decodes_within_one_matrix_workspace() {
        for lm in [3072, 5632] {
            let contract = NemoChonkPixtralContract::from_params(&sample_params(lm)).unwrap();
            let kind = Kind::Decoded { marker: FITQ2_FQ6_MARKER, rot_in: 128, rot_out: 1, sign_in: "x".into() };
            let widest = [[2048, 2048], [6144, 2048], [2048, 6144], [2048, 8192], [lm, 2048], [lm, lm]]
                .map(|shape| Bf16Rows::host_bytes(&kind, shape).unwrap());
            assert_eq!(contract.check_fitq2(&stored(&contract, &GATES)).unwrap(), *widest.iter().max().unwrap() as u64);
            let all: Vec<_> = contract.tower_tensors().into_iter().map(|t| t.0).collect();
            let all: Vec<_> = all.iter().map(String::as_str).collect();
            // Without a packed matrix the marker rows remain: the packed row, its BF16 values and the scale.
            let mut exact = stored(&contract, &all);
            assert_eq!(contract.check_fitq2(&exact).unwrap(), 3 * lm as u64 + 4);
            let embedding = exact.records.get_mut("tok_embeddings.weight").unwrap();
            let mut data = embedding.parts.remove("u8").unwrap();
            (data.dtype, data.byte_length) = (DType::Bf16, data.byte_length * 2);
            embedding.parts.insert("data".into(), data);
            embedding.kind = Kind::Exact;
            assert_eq!(contract.check_fitq2(&exact).unwrap(), 0);
        }
    }

    #[test]
    fn stored_tower_refuses_every_other_record_by_name() {
        let contract = NemoChonkPixtralContract::from_params(&sample_params(5632)).unwrap();
        let refuse = |name: &str, edit: &dyn Fn(&mut Manifest)| {
            let mut manifest = stored(&contract, &GATES);
            edit(&mut manifest);
            let error = format!("{:#}", contract.check_fitq2(&manifest).unwrap_err());
            assert!(error.contains(name), "{name}: {error}");
        };
        let up = "vision_encoder.transformer.layers.1.feed_forward.w3.weight";
        let norm = "vision_encoder.transformer.layers.1.ffn_norm.weight";
        let sign = format!("VISION.in.{up}");
        // A neighbour's format or sizes.
        refuse(GATES[0], &|m| {
            let kind = m.records[up].kind.clone();
            m.records.get_mut(GATES[0]).unwrap().kind = kind;
        });
        refuse(up, &|m| m.records.get_mut(up).unwrap().kind = Kind::Exact);
        refuse(up, &|m| m.records.get_mut(up).unwrap().shape = vec![2048, 6144]);
        refuse(up, &|m| m.records.get_mut(up).unwrap().parts.get_mut("streams").unwrap().byte_length -= 96);
        refuse(up, &|m| m.records.get_mut(up).unwrap().parts.get_mut("s_row").unwrap().byte_length -= 4);
        refuse(GATES[0], &|m| m.records.get_mut(GATES[0]).unwrap().parts.get_mut("data").unwrap().dtype = DType::F16);
        // Another code or rotation.
        for (marker, rot_in, rot_out) in [(1035, 128, 1), (FITQ2_FQ6_MARKER, 16, 1), (FITQ2_FQ6_MARKER, 128, 64)] {
            refuse(up, &|m| {
                m.records.get_mut(up).unwrap().kind = Kind::Decoded { marker, rot_in, rot_out, sign_in: sign.clone() };
            });
        }
        refuse(up, &|m| m.records.get_mut(up).unwrap().kind = Kind::Linear { marker: FITQ2_FQ6_MARKER, sign_in: sign.clone() });
        refuse(norm, &|m| {
            let kind = m.records[up].kind.clone();
            m.records.get_mut(norm).unwrap().kind = kind;
        });
        // Missing and surplus records.
        refuse(&sign, &|m| drop(m.records.remove(&sign)));
        refuse(&sign, &|m| m.records.get_mut(&sign).unwrap().shape = vec![1024]);
        refuse(norm, &|m| drop(m.records.remove(norm)));
        refuse("vision_encoder.extra.weight", &|m| {
            let record = m.records[norm].clone();
            m.records.insert("vision_encoder.extra.weight".into(), record);
        });
        refuse("tok_embeddings.weight", &|m| drop(m.records.remove("tok_embeddings.weight")));
        refuse("tok_embeddings.weight", &|m| m.records.get_mut("tok_embeddings.weight").unwrap().shape = vec![13, 5632]);
    }
}
