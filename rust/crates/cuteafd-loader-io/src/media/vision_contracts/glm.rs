//! The bundled GLM ViT of GLM 5.3 Flash and GLM-5.4: geometry, tensors and packed sizes.
//! Both towers have the same 24 blocks; the merger is as wide as the LM and SwiGLU is
//! clamped only where the checkpoint names a limit.
use crate::SafetensorsTensorMetadata;
use anyhow::{ensure, Context, Result};
use cuteafd_core::DType;
use serde_json::Value;
use std::collections::BTreeMap;

pub struct GlmTower {
    pub label: &'static str,
    pub model_type: &'static str,
    /// LM width, and the width of the whole merger behind the downsample.
    pub width: usize,
    /// The reference treats zero and below like no limit.
    pub swiglu_limit: Option<f64>,
    /// Largest image the native tower admits.
    pub max_tokens: usize,
}
pub const GLM_FLASH: GlmTower = GlmTower {
    label: "GLM Flash", model_type: "glm5_next", width: 4096, swiglu_limit: Some(10.0), max_tokens: 4096 };
pub const GLM54: GlmTower = GlmTower {
    label: "GLM-5.4", model_type: "glm_loop", width: 6144, swiglu_limit: None,
    max_tokens: crate::media::GLM54_MAX_IMAGE_TOKENS };

/// FP32 rotary inverse frequencies behind the packed tensors.
pub const ROTARY_BYTES: usize = 16 * 4;

/// The 2D vision-tower linear weight matrices eligible for stock FITQ v2.0.1 `rot_out=1`
/// decoding (`--vision fq6`). Excludes 1D norms/biases and 4D/5D convolution kernels
/// (`patch_embed.proj.weight`, `downsample.weight`).
pub const DECODED_VISION_PATTERNS: &[&str] = &[
    "model.visual.blocks.*.attn.qkv.weight",
    "model.visual.blocks.*.attn.proj.weight",
    "model.visual.blocks.*.mlp.gate_proj.weight",
    "model.visual.blocks.*.mlp.up_proj.weight",
    "model.visual.blocks.*.mlp.down_proj.weight",
    "model.visual.merger.proj.weight",
    "model.visual.merger.gate_proj.weight",
    "model.visual.merger.up_proj.weight",
    "model.visual.merger.down_proj.weight",
];

impl GlmTower {
    /// Whether `name` (with `model.visual.` prefix) is one of the 124 2D linear matrices
    /// eligible for stock FITQ v2.0.1 `rot_out=1` decoding (`--vision fq6`).
    pub fn is_decoded_matrix(&self, name: &str) -> bool {
        let Some(tail) = name.strip_prefix("model.visual.") else {
            return false;
        };
        if matches!(
            tail,
            "merger.proj.weight"
                | "merger.gate_proj.weight"
                | "merger.up_proj.weight"
                | "merger.down_proj.weight"
        ) {
            return true;
        }
        let Some(rest) = tail.strip_prefix("blocks.") else {
            return false;
        };
        let Some((block, leaf)) = rest.split_once('.') else {
            return false;
        };
        block.parse::<usize>().is_ok_and(|idx| idx < 24)
            && matches!(
                leaf,
                "attn.qkv.weight"
                    | "attn.proj.weight"
                    | "mlp.gate_proj.weight"
                    | "mlp.up_proj.weight"
                    | "mlp.down_proj.weight"
            )
    }

    /// The native tower serves exactly this geometry.
    pub fn validate(&self, config: &Value) -> Result<()> {
        let v = &config["vision_config"];
        for (name, expected) in [("depth", 24), ("hidden_size", 1024), ("intermediate_size", 4096),
            ("num_heads", 16), ("out_hidden_size", self.width as u64), ("patch_size", 14), ("temporal_patch_size", 2),
            ("spatial_merge_size", 2), ("projection_intermediate_size", 10240), ("in_channels", 3)] {
            ensure!(v[name].as_u64() == Some(expected),
                "vision_config.{name}={}; need {expected}; add a GLM tower kernel", v[name]);
        }
        let limit = &v["swiglu_limit"];
        ensure!(config["model_type"] == self.model_type && config["text_config"]["hidden_size"] == self.width
            && v["attention_bias"] == true && v["hidden_act"] == "silu" && v["rms_norm_eps"].as_f64() == Some(1e-5)
            && (limit.is_null() || limit.is_number())
            && limit.as_f64().filter(|&limit| limit > 0.0) == self.swiglu_limit,
            "{} vision/LM geometry is not supported by the resident tower", self.label);
        ensure!(v.get("rope_parameters").is_none_or(|rope|
            rope["rope_type"] == "axial" && rope["rope_theta"].as_f64() == Some(10000.0)),
            "GLM tower needs axial RoPE theta=10000");
        Ok(())
    }

    /// Every tensor under `model.visual.`, in packed order.
    pub fn tensors(&self) -> Vec<(String, Vec<usize>)> {
        let width = self.width;
        let mut tensors = vec![
            ("patch_embed.proj.weight".into(), vec![1024, 3, 2, 14, 14]),
            ("patch_embed.proj.bias".into(), vec![1024]),
        ];
        for layer in 0..24 {
            for (name, shape) in [
                ("attn.qkv.weight", vec![3072, 1024]), ("attn.qkv.bias", vec![3072]),
                ("attn.proj.weight", vec![1024, 1024]), ("attn.proj.bias", vec![1024]),
                ("mlp.gate_proj.weight", vec![4096, 1024]), ("mlp.up_proj.weight", vec![4096, 1024]),
                ("mlp.gate_proj.bias", vec![4096]), ("mlp.up_proj.bias", vec![4096]),
                ("mlp.down_proj.weight", vec![1024, 4096]), ("mlp.down_proj.bias", vec![1024]),
                ("norm1.weight", vec![1024]), ("norm2.weight", vec![1024]),
                ("attn.q_norm.weight", vec![64]), ("attn.k_norm.weight", vec![64]),
            ] { tensors.push((format!("blocks.{layer}.{name}"), shape)); }
        }
        for (name, shape) in [
            ("post_layernorm.weight", vec![1024]), ("downsample.weight", vec![width, 1024, 2, 2]),
            ("downsample.bias", vec![width]), ("merger.proj.weight", vec![width, width]),
            ("merger.post_projection_norm.weight", vec![width]), ("merger.post_projection_norm.bias", vec![width]),
            ("merger.gate_proj.weight", vec![10240, width]), ("merger.up_proj.weight", vec![10240, width]),
            ("merger.down_proj.weight", vec![width, 10240]),
        ] { tensors.push((name.into(), shape)); }
        tensors
    }

    /// Resident bytes per tensor: BF16 matrices, vectors widened to FP32, then the rotary table. `source` holds the
    /// tensors by their logical name, which a FITQ 2.0 manifest may store under another one.
    pub fn resident_regions<'a>(&self, source: impl IntoIterator<Item = (&'a str, &'a SafetensorsTensorMetadata)>)
        -> Result<Vec<(String, usize)>> {
        let source: BTreeMap<_, _> = source.into_iter()
            .filter_map(|(name, meta)| name.strip_prefix("model.visual.").map(|name| (name, meta))).collect();
        let expected = self.tensors();
        ensure!(source.len() == expected.len(), "GLM resident tower needs {} tensors, found {}", expected.len(), source.len());
        let mut regions = Vec::with_capacity(expected.len() + 1);
        for (name, shape) in expected {
            let meta = source.get(name.as_str()).with_context(|| format!("missing model.visual.{name}"))?;
            let bytes = shape.iter().product::<usize>() * 2;
            ensure!(meta.dtype == DType::Bf16 && meta.shape == shape && meta.byte_length == bytes as u64,
                "model.visual.{name} needs BF16 {shape:?}");
            regions.push((format!("model.visual.{name}"), if shape.len() == 1 { 2 * bytes } else { bytes }));
        }
        regions.push(("rotary.inv_freq".into(), ROTARY_BYTES));
        Ok(regions)
    }
}

/// GLM-5.4's encode workspace, cuBLAS workspace included: native `scratch_glm`.
pub fn glm54_scratch_bytes(tokens: usize) -> Result<u64> {
    ensure!((1..=GLM54.max_tokens).contains(&tokens), "GLM-5.4 images have 1..={} tokens", GLM54.max_tokens);
    const CHUNK: usize = 4096;
    const MERGER_CHUNK: usize = 1024;
    let (n, width) = (4 * tokens, GLM54.width);
    let mut requests = vec![n * 1024 * 4, n * 1024 * 2, n * 1176 * 2]; // residual, norm, patches
    requests.extend([n * 1024 * 2; 4]); // Q, K, V, attention output
    requests.extend([
        tokens * width * 2,
        CHUNK * 3072 * 4, CHUNK * 1024 * 4, CHUNK * 8192 * 4, CHUNK * 4096 * 2,
        MERGER_CHUNK * width * 4, MERGER_CHUNK * width * 2, MERGER_CHUNK * width * 4,
        n * 14 * 14 * 3, 3 * 256 * 4,
        n * 2 * 4, n * 2 * 4, tokens * 4, tokens * 4, // merge-order coordinates
        n * 16 * 4, 2 * 4, // attention LSE, lengths
        4 << 20,
    ]);
    Ok(requests.iter().map(|bytes| bytes.next_multiple_of(256) as u64).sum())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scratch_matches_the_native_ledger() {
        // `cuteafd_vision_required` of the compiled vision_runtime.cu, scratch plus BLAS workspace.
        for (tokens, bytes) in [(1, 302_076_160), (256, 322_913_536), (1024, 385_674_496), (4096, 636_718_336), (8000, 955_753_216)] {
            assert_eq!(glm54_scratch_bytes(tokens).unwrap(), bytes, "{tokens}");
        }
        assert!(glm54_scratch_bytes(0).is_err() && glm54_scratch_bytes(8001).is_err());
    }

    #[test]
    fn decoded_vision_matrices_match_all_124_2d_weights_only() {
        let tensors = GLM54.tensors();
        assert_eq!(tensors.len(), 347);
        let mut decoded = 0usize;
        for (leaf, shape) in &tensors {
            let full = format!("model.visual.{leaf}");
            let is_2d_weight = shape.len() == 2 && leaf.ends_with(".weight");
            assert_eq!(GLM54.is_decoded_matrix(&full), is_2d_weight, "{full}");
            if is_2d_weight {
                decoded += 1;
            }
        }
        assert_eq!(decoded, 124);
        assert!(!GLM54.is_decoded_matrix("model.visual.blocks.24.attn.qkv.weight"));
        assert!(!GLM54.is_decoded_matrix("model.visual.patch_embed.proj.weight"));
        assert!(!GLM54.is_decoded_matrix("model.visual.downsample.weight"));
        assert!(!GLM54.is_decoded_matrix("model.visual.blocks.0.attn.qkv.bias"));
    }
}
