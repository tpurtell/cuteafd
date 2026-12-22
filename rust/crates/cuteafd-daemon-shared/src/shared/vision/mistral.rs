//! Mistral Large 4's officially bundled Pixtral tower (consolidated naming);
//! header-only until admission.
//!
//! Official arithmetic (transformers `pixtral` + `mistral_large4`, BF16):
//! patch_conv (no bias) -> ln_pre RMS -> 30 x [attention_norm RMS, wq/wk/wv,
//! axial RoPE, full attention, wo, residual; ffn_norm RMS, SiLU(w1) * w3, w2,
//! residual] -> pre_mm_projector_norm RMS -> 2x2 unfold merger (8192 -> 2048)
//! -> w_in (2048 -> 6144), GELU, w_out (6144 -> 6144). Every RMS norm is
//! Pixtral's (eps 1e-5, rounded to BF16 before gamma); nothing carries a bias.
//!
//! The LM span is Mistral's own layout: per merged row, `[IMG]` x w then
//! `[IMG_BREAK]`; the last token is `[IMG_END]`. The tower writes the
//! checkpoint's own `[IMG_BREAK]`/`[IMG_END]` embedding rows (copied from
//! `tok_embeddings`) into those positions, so the injected span is exactly
//! what the LM's embedding gather would produce for the marker tokens.
use super::{ReadTransform,ConstantRegion, Result, TensorRead, TowerSpec, VisionError};
pub use cuteafd_loader_glm5::families::mistral_large4::vision::*;
use cuteafd_core::DType;
use cuteafd_ffi::vision::{VisionBlock, VisionSpec, NO_VISION_OFFSET};
use cuteafd_loader_io::{read_safetensors_metadata, SafetensorsTensorMetadata};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Component, Path, PathBuf},
};

fn catalog(snapshot: &Path) -> Result<BTreeMap<String, (PathBuf, SafetensorsTensorMetadata)>> {
    let index_path = cuteafd_loader_placement::plan::checkpoint::index_path(snapshot)
        .map_err(|e| VisionError::Unsupported(e.to_string()))?;
    let index: serde_json::Value = cuteafd_loader_io::read_json_file(&index_path)?;
    let map = index["weight_map"].as_object()
        .ok_or_else(|| VisionError::Unsupported(format!("{} weight_map absent", index_path.display())))?;
    let wanted = |name: &str| ["vision_encoder.", "patch_merger.", "pre_mm_projector_norm.",
        "vision_language_adapter."].iter().any(|p| name.starts_with(p)) || name == "tok_embeddings.weight";
    let mut files = BTreeSet::new();
    for (name, file) in map.iter().filter(|(name, _)| wanted(name)) {
        let file = file.as_str().ok_or_else(|| VisionError::Unsupported(format!("invalid shard for {name}")))?;
        let path = Path::new(file);
        if path.is_absolute() || path.components().any(|c| !matches!(c, Component::Normal(_))) {
            return Err(VisionError::Unsupported(format!("invalid shard path {file}")));
        }
        files.insert(snapshot.join(path));
    }
    let mut tensors = BTreeMap::new();
    for path in files {
        for metadata in read_safetensors_metadata(&path).map_err(|e| VisionError::Unsupported(e.to_string()))? {
            if wanted(&metadata.name) {
                let name = metadata.name.clone();
                if tensors.insert(name.clone(), (path.clone(), metadata)).is_some() {
                    return Err(VisionError::Unsupported(format!("duplicate {name}")));
                }
            }
        }
    }
    Ok(tensors)
}

impl TowerSpec {
    pub fn mistral_large4(snapshot: &Path, max_tokens: usize) -> Result<Self> {
        let config: serde_json::Value = cuteafd_loader_io::read_json_file(&snapshot.join("config.json"))?;
        validate(&config, max_tokens).map_err(VisionError::Unsupported)?;
        let markers = Markers::from_snapshot(snapshot).map_err(VisionError::Unsupported)?;
        let spec = Self::pack_pixtral(snapshot, max_tokens, LM_HIDDEN, markers, false, false)?;
        debug_assert_eq!(spec.native.weight_bytes, resident_weight_bytes());
        Ok(spec)
    }

    /// NemoChonk's officially bundled Pixtral 30L tower (consolidated `params.json` naming,
    /// LM width 3072 Nano / 5632 Flash, GELU-tanh adapter).
    pub fn nemochonk_pixtral(snapshot: &Path, max_tokens: usize) -> Result<Self> {
        use cuteafd_loader_io::media::vision_contracts::pixtral::NemoChonkPixtralContract;
        let params: serde_json::Value = cuteafd_loader_io::read_json_file(&snapshot.join("params.json"))?;
        let contract = NemoChonkPixtralContract::from_params(&params)
            .map_err(|e| VisionError::Unsupported(format!("{e:#}")))?;
        if max_tokens == 0 || max_tokens > contract.max_merged_tokens() {
            return Err(VisionError::Unsupported(format!(
                "NemoChonk Pixtral merged capacity {max_tokens} outside 1..={}",
                contract.max_merged_tokens()
            )));
        }
        let markers = Markers {
            image: contract.image_token_id,
            row_break: contract.image_break_token_id,
            end: contract.image_end_token_id,
        };
        let spec = Self::pack_pixtral(snapshot, max_tokens, contract.lm_hidden, markers, contract.tanh_gelu, true)?;
        debug_assert_eq!(spec.native.weight_bytes, contract.resident_weight_bytes());
        Ok(spec)
    }

    fn pack_pixtral(
        snapshot: &Path,
        max_tokens: usize,
        lm_hidden: usize,
        markers: Markers,
        tanh_gelu: bool,
        interleaved_rope: bool,
    ) -> Result<Self> {
        let tensors = catalog(snapshot)?;
        let mut reads = Vec::new();
        let mut cursor = 0usize;
        // Every tensor stays BF16: the shared RMS program reads BF16 gammas.
        let mut put = |name: &str, shape: &[usize], vector: bool| -> Result<u64> {
            let (path, metadata) = tensors.get(name).ok_or_else(|| VisionError::Unsupported(format!("missing {name}")))?;
            if metadata.dtype != DType::Bf16 || metadata.shape != shape
                || metadata.byte_length != (shape.iter().product::<usize>() * 2) as u64 {
                return Err(VisionError::Unsupported(format!("{name}: {:?} {:?}; need BF16 {shape:?}",
                    metadata.dtype, metadata.shape)));
            }
            cursor = (cursor + 255) & !255;
            let destination = cursor;
            cursor += metadata.byte_length as usize * if vector { 2 } else { 1 };
            reads.push(TensorRead { path: path.clone(), metadata: metadata.clone(), destination, transform: if vector {ReadTransform::Bf16ToF32}else{ReadTransform::Direct} });
            Ok(destination as u64)
        };
        let mut native = VisionSpec {
            abi_version: 2, reserved: RESERVED, max_tokens: max_tokens as u32, output_width: lm_hidden as u32,
            hidden: HIDDEN as u32, heads: HEADS as u32, kv_heads: HEADS as u32, head_dim: HEAD_DIM as u32,
            intermediate: INTERMEDIATE as u32, patch_size: PATCH as u32, merger_width: MERGED as u32, norm_eps: 1e-5,
            geometry_reserved: u32::from(tanh_gelu) | (u32::from(interleaved_rope) << 1),
            patch_bias: NO_VISION_OFFSET, pos_embed: NO_VISION_OFFSET, merger_norm_bias: NO_VISION_OFFSET,
            merger_fc1_bias: NO_VISION_OFFSET, merger_fc2_bias: NO_VISION_OFFSET,
            merger_extra: [NO_VISION_OFFSET; 8],
            ..Default::default()
        }.with_depth(DEPTH);
        for layer in [&mut native.norm1_bias, &mut native.norm2_bias, &mut native.q_norm, &mut native.k_norm] {
            layer.fill(NO_VISION_OFFSET);
        }
        native.patch = put("vision_encoder.patch_conv.weight", &[HIDDEN, 3, PATCH, PATCH], false)?;
        // merger_extra: [ln_pre, merger, w_in, w_out, [IMG_BREAK] row, [IMG_END] row].
        native.merger_extra[0] = put("vision_encoder.ln_pre.weight", &[HIDDEN], false)?;
        for i in 0..DEPTH {
            let p = format!("vision_encoder.transformer.layers.{i}");
            // wq | wk | wv are adjacent so one GEMM produces the fused [q | k | v].
            let qkv = put(&format!("{p}.attention.wq.weight"), &[HIDDEN, HIDDEN], false)?;
            for name in ["wk", "wv"] {
                let at = put(&format!("{p}.attention.{name}.weight"), &[HIDDEN, HIDDEN], false)?;
                debug_assert_eq!(at as usize % 256, 0);
            }
            let proj = put(&format!("{p}.attention.wo.weight"), &[HIDDEN, HIDDEN], false)?;
            // w1 | w3 adjacent: one GEMM produces [gate | up].
            let gate_up = put(&format!("{p}.feed_forward.w1.weight"), &[INTERMEDIATE, HIDDEN], false)?;
            put(&format!("{p}.feed_forward.w3.weight"), &[INTERMEDIATE, HIDDEN], false)?;
            let down = put(&format!("{p}.feed_forward.w2.weight"), &[HIDDEN, INTERMEDIATE], false)?;
            let norm1 = put(&format!("{p}.attention_norm.weight"), &[HIDDEN], false)?;
            let norm2 = put(&format!("{p}.ffn_norm.weight"), &[HIDDEN], false)?;
            native.blocks[i] = VisionBlock { qkv, qkv_bias: NO_VISION_OFFSET, proj, proj_bias: NO_VISION_OFFSET,
                gate_up, gate_up_bias: NO_VISION_OFFSET, down, down_bias: NO_VISION_OFFSET, norm1, norm2,
                key0_bias: NO_VISION_OFFSET, window: 0, column_order: 0 };
        }
        native.merger_norm = put("pre_mm_projector_norm.weight", &[HIDDEN], false)?;
        native.merger_extra[1] = put("patch_merger.merging_layer.weight", &[HIDDEN, MERGED], false)?;
        native.merger_fc1 = put("vision_language_adapter.w_in.weight", &[lm_hidden, HIDDEN], false)?;
        native.merger_fc2 = put("vision_language_adapter.w_out.weight", &[lm_hidden, lm_hidden], false)?;
        drop(put);
        let tower = reads.len();
        if tower != tower_tensors().len()
            || tensors.keys().filter(|name| *name != "tok_embeddings.weight").count() != tower {
            return Err(VisionError::Unsupported("unmapped Mistral vision tensors; update tower loader".into()));
        }
        // The two marker rows of the BF16 embedding table, byte for byte.
        let (path, embedding) = tensors.get("tok_embeddings.weight")
            .ok_or_else(|| VisionError::Unsupported("missing tok_embeddings.weight".into()))?;
        let vocab = *embedding.shape.first().unwrap_or(&0);
        if embedding.dtype != DType::Bf16 || embedding.shape != [vocab, lm_hidden]
            || markers.row_break as usize >= vocab || markers.end as usize >= vocab {
            return Err(VisionError::Unsupported(format!(
                "tok_embeddings must be BF16 [vocab, {lm_hidden}] holding the markers"
            )));
        }
        let row = (lm_hidden * 2) as u64;
        for (slot, id) in [(4, markers.row_break), (5, markers.end)] {
            cursor = (cursor + 255) & !255;
            let mut metadata = embedding.clone();
            metadata.name = format!("tok_embeddings.weight[{id}]");
            metadata.byte_offset += u64::from(id) * row;
            metadata.byte_length = row;
            metadata.shape = vec![lm_hidden];
            native.merger_extra[slot] = cursor as u64;
            reads.push(TensorRead { path: path.clone(), metadata, destination: cursor, transform: ReadTransform::Direct });
            cursor += row as usize;
        }
        cursor = (cursor + 255) & !255;
        native.inv_freq = cursor as u64;
        native.weight_bytes = (cursor + (HEAD_DIM / 2) * 4) as u64;
        let constant=ConstantRegion::fp32("rotary.inv_freq",native.inv_freq,axial_inv_freq(),
            "Pixtral vendor axial FP32 frequency recipe","PixtralRotaryEmbedding axial interleave (theta=10000)");
        Self::from_parts_with_constants(native,reads,vec![constant])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_selector_and_span_rows_agree_with_the_ffi() {
        assert_eq!(RESERVED, cuteafd_ffi::vision::MISTRAL_RESERVED);
        let markers = Markers { image: 10, row_break: 12, end: 13 };
        for (h, w) in [(2, 2), (6, 4), (110, 110), (2, 110)] {
            assert_eq!(cuteafd_ffi::vision::output_rows([h, w], true), span_tokens(markers, h / 2, w / 2).len());
            assert_eq!(cuteafd_ffi::vision::output_rows([h, w], false), h / 2 * (w / 2));
        }
    }

    #[test]
    fn header_plan_reads_only_the_tower_and_two_marker_rows() {
        use cuteafd_loader::plan::testing;
        let dir = tempfile::tempdir().unwrap();
        testing::write_mistral_large4_snapshot(dir.path(), Some(&[1]), true);
        let spec = TowerSpec::from_snapshot(dir.path(), MAX_MERGED_TOKENS).unwrap();
        super::super::constants::assert_original_table(&spec);
        assert_eq!(spec.native.reserved, RESERVED);
        assert_eq!(spec.reads.len(), tower_tensors().len() + 2);
        assert_eq!(spec.native.weight_bytes, resident_weight_bytes());
        super::super::push::tests::assert_vision_plan(dir.path(), &spec);
        assert!(spec.reads.iter().all(|r| !r.metadata.name.starts_with("layers.")));
        let markers = Markers::from_snapshot(dir.path()).unwrap();
        assert_eq!(markers, Markers { image: 10, row_break: 12, end: 13 });
        let row = |slot: usize| spec.reads.iter().find(|r| r.destination as u64 == spec.native.merger_extra[slot]).unwrap();
        let embedding = spec.reads.iter().find(|r| r.metadata.name.starts_with("tok_embeddings.weight[12]")).unwrap();
        assert_eq!(row(4).metadata.byte_offset, embedding.metadata.byte_offset);
        assert_eq!(row(5).metadata.byte_length, 6144 * 2);
        for (i, block) in spec.native.blocks.iter().enumerate() {
            let at = |name: &str| spec.reads.iter().find(|r| r.metadata.name
                == format!("vision_encoder.transformer.layers.{i}.{name}.weight")).unwrap().destination as u64;
            assert_eq!(block.qkv, at("attention.wq"));
            assert_eq!(at("attention.wk"), block.qkv + 2048 * 2048 * 2);
            assert_eq!(at("attention.wv"), block.qkv + 2 * 2048 * 2048 * 2);
            assert_eq!(at("feed_forward.w3"), block.gate_up + 6144 * 2048 * 2);
        }
        assert_eq!(spec.image_family(), cuteafd_loader_io::media::ImageFamily::Mistral);
    }

    /// The planner's tower scratch (`mistral_scratch_bytes`) is the native
    /// ledger's, byte for byte, at the full 55 x 55 capacity.
    #[test]
    #[ignore = "requires VISION_LIBRARY built with vision AOT (no CUDA initialization)"]
    fn native_ledger_equals_the_planner_charge() {
        use cuteafd_loader::plan::testing;
        let library = std::path::PathBuf::from(std::env::var("VISION_LIBRARY").unwrap());
        let dir = tempfile::tempdir().unwrap();
        testing::write_mistral_large4_snapshot(dir.path(), Some(&[1]), true);
        let spec = TowerSpec::from_snapshot(dir.path(), MAX_MERGED_TOKENS + 55).unwrap();
        assert_eq!(spec.native.max_tokens as usize, MAX_MERGED_TOKENS);
        let ledger = cuteafd_ffi::vision::NativeVision::required(&library, &spec.native).unwrap();
        assert_eq!(ledger.weights, resident_weight_bytes());
        assert_eq!(ledger.scratch + ledger.blas_workspace,
            cuteafd_loader_plan::plan::layout::mistral_scratch_bytes(MAX_MERGED_TOKENS as u64));
    }

    #[test]
    fn nemochonk_pixtral_header_plan_supports_nano_and_flash_and_validates_handshake() {
        use cuteafd_loader::plan::testing::{t, write_safetensors};
        use cuteafd_loader_io::media::{vision_contracts::pixtral, ImageFamily, ProcessorConfig};

        let mut ids = Vec::new();
        for dim in [3072usize, 5632usize] {
            let dir = tempfile::tempdir().unwrap();
            let params = serde_json::json!({
                "dim": dim,
                "norm_eps": 1e-5,
                "hybrid_layer_pattern": "M-M*",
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
            });
            std::fs::write(dir.path().join("params.json"), params.to_string()).unwrap();
            let contract = pixtral::NemoChonkPixtralContract::from_params(&params).unwrap();
            let mut tensors: Vec<_> = contract
                .tower_tensors()
                .into_iter()
                .map(|(name, shape)| t(&name, "BF16", &shape))
                .collect();
            tensors.push(t("tok_embeddings.weight", "BF16", &[64, dim]));
            write_safetensors(&dir.path().join("consolidated-00001-of-00001.safetensors"), &tensors);
            let weight_map: serde_json::Map<String, serde_json::Value> = tensors
                .iter()
                .map(|(name, _, _)| (name.clone(), serde_json::json!("consolidated-00001-of-00001.safetensors")))
                .collect();
            std::fs::write(
                dir.path().join("consolidated.safetensors.index.json"),
                serde_json::json!({ "weight_map": weight_map }).to_string(),
            )
            .unwrap();

            let processor = ProcessorConfig::from_snapshot(dir.path(), ImageFamily::Mistral).unwrap();
            assert_eq!(processor.max_image_tokens, 55 * 56);
            let spec = TowerSpec::from_snapshot(dir.path(), processor.max_image_tokens).unwrap();
            super::super::constants::assert_original_table(&spec);
            assert_eq!(spec.native.reserved, RESERVED);
            assert_eq!(spec.native.output_width, dim as u32);
            assert_eq!(spec.native.geometry_reserved, 3);
            assert_eq!(spec.native.max_tokens as usize, MAX_MERGED_TOKENS);
            assert_eq!(spec.native.weight_bytes, contract.resident_weight_bytes());
            assert_eq!(spec.reads.len(), 278);
            assert_eq!(spec.row_markers(), 1);
            assert_eq!(spec.image_family(), ImageFamily::Mistral);

            let id = spec.encoder_id("rev0", 121);
            ids.push(id);
            let handshake = super::super::worker::image_handshake(&spec, &processor, id, [0x11; 32]);
            assert_eq!(handshake.output_width, dim as u32);
            assert_eq!(handshake.max_patches, 3025 * 4);
            assert_eq!(handshake.max_output_rows, 3080);
            assert_eq!(handshake.patch_size, 14);
            assert_eq!(handshake.merge_size, 2);
            assert_eq!(handshake.row_markers, 1);
        }
        assert_ne!(ids[0], ids[1]);
    }

    #[test]
    fn nemochonk_pixtral_420px_1536px_and_gelu_flag_encoder_id() {
        use cuteafd_core::media::{ImageEncodeLimits, ImagePixels};
        use cuteafd_loader::plan::testing::{t, write_safetensors};
        use cuteafd_loader_io::media::{vision_contracts::pixtral, ImageFamily, ProcessorConfig};

        let write_snap = |dir: &std::path::Path, dim: usize, max_image_size: usize, tanh_gelu: bool| {
            let params = serde_json::json!({
                "dim": dim,
                "norm_eps": 1e-5,
                "hybrid_layer_pattern": "M-M*",
                "vision_encoder": {
                    "hidden_size": 2048,
                    "intermediate_size": 6144,
                    "num_hidden_layers": 30,
                    "num_attention_heads": 16,
                    "patch_size": 14,
                    "spatial_merge_size": 2,
                    "num_channels": 3,
                    "image_size": max_image_size,
                    "max_image_size": max_image_size,
                    "rope_theta": 10000.0,
                    "add_pre_mm_projector_layer_norm": true,
                    "adapter_bias": false,
                    "projector_gelu_tanh_approximate": tanh_gelu,
                    "image_token_id": 10,
                    "image_break_token_id": 12,
                    "image_end_token_id": 13
                }
            });
            std::fs::write(dir.join("params.json"), params.to_string()).unwrap();
            let contract = pixtral::NemoChonkPixtralContract::from_params(&params).unwrap();
            let mut tensors: Vec<_> = contract
                .tower_tensors()
                .into_iter()
                .map(|(name, shape)| t(&name, "BF16", &shape))
                .collect();
            tensors.push(t("tok_embeddings.weight", "BF16", &[64, dim]));
            write_safetensors(&dir.join("consolidated-00001-of-00001.safetensors"), &tensors);
            let weight_map: serde_json::Map<String, serde_json::Value> = tensors
                .iter()
                .map(|(name, _, _)| (name.clone(), serde_json::json!("consolidated-00001-of-00001.safetensors")))
                .collect();
            std::fs::write(
                dir.join("consolidated.safetensors.index.json"),
                serde_json::json!({ "weight_map": weight_map }).to_string(),
            )
            .unwrap();
            contract
        };

        // 1. 420px: span=240, contract max_merged=225 (15x15). Fixed-55 inversion used to yield
        //    5x47=235 and fail nemochonk_pixtral; contract-bounded inversion admits 225 cleanly
        //    and rejects 5x47=235 both in TowerSpec::nemochonk_pixtral and in LocalEncoder limits.
        let dir420 = tempfile::tempdir().unwrap();
        let c420 = write_snap(dir420.path(), 3072, 420, true);
        assert_eq!((c420.merged_edge(), c420.max_merged_tokens(), c420.max_span_tokens()), (15, 225, 240));
        let proc420 = ProcessorConfig::from_snapshot(dir420.path(), ImageFamily::Mistral).unwrap();
        assert_eq!(proc420.max_image_tokens, 240);
        let spec420 = TowerSpec::from_snapshot(dir420.path(), proc420.max_image_tokens).unwrap();
        assert_eq!(spec420.native.max_tokens, 225);
        assert!(TowerSpec::nemochonk_pixtral(dir420.path(), 235).is_err());

        // Local/remote encode limits built from `spec.native.max_tokens` (225) accept 15x15
        // (30x30 patches = 900, span 240) and reject 5x47 (10x94 patches = 940 > 900, span 240).
        let local_max = spec420.native.max_tokens as usize;
        let limits420 = ImageEncodeLimits {
            max_patches: (local_max * 4) as u32,
            max_output_rows: proc420.max_image_tokens.max(local_max) as u32,
            max_canvas_pixels: (local_max as u64) * 4 * 196,
            geometry: proc420.token_geometry(),
        };
        assert!(limits420.validate([1, 30, 30], ImagePixels::full(420, 420), 240, 420 * 420 * 3).is_ok());
        assert!(limits420.validate([1, 10, 94], ImagePixels::full(1316, 140), 240, 1316 * 140 * 3).is_err());

        let hs420 = super::super::worker::image_handshake(&spec420, &proc420, spec420.encoder_id("rev420", 121), [0x22; 32]);
        assert_eq!((hs420.max_patches, hs420.max_output_rows), (225 * 4, 240));

        // 2. 1536px: ceil(1536 / 28) = 55 -> span=3080, merged=3025 (matches contract + processor).
        let dir1536 = tempfile::tempdir().unwrap();
        let c1536 = write_snap(dir1536.path(), 5632, 1536, true);
        assert_eq!((c1536.merged_edge(), c1536.max_merged_tokens(), c1536.max_span_tokens()), (55, 3025, 3080));
        let proc1536 = ProcessorConfig::from_snapshot(dir1536.path(), ImageFamily::Mistral).unwrap();
        assert_eq!(proc1536.max_image_tokens, 3080);
        let spec1536 = TowerSpec::from_snapshot(dir1536.path(), proc1536.max_image_tokens).unwrap();
        assert_eq!(spec1536.native.max_tokens, 3025);

        // 3. Finding #7: encoder_id hashes the actual GELU bit (`geometry_reserved & 1`),
        //    distinguishing `projector_gelu_tanh_approximate=true` (bits=3) from `false` (bits=2).
        let dir_erf = tempfile::tempdir().unwrap();
        write_snap(dir_erf.path(), 3072, 420, false);
        let spec_erf = TowerSpec::from_snapshot(dir_erf.path(), 240).unwrap();
        assert_eq!(spec420.native.geometry_reserved, 3);
        assert_eq!(spec_erf.native.geometry_reserved, 2);
        assert_ne!(
            spec420.encoder_id("rev-same", 121),
            spec_erf.encoder_id("rev-same", 121),
            "encoder_id must distinguish tanh-GELU vs exact-erf GELU"
        );
    }

    #[test]
    fn catalog_resolves_hf_fitq_and_mistral_large4_consolidated_indexes() {
        use cuteafd_loader::plan::testing::{t, write_mistral_large4_snapshot, write_safetensors};
        use cuteafd_loader_io::media::{vision_contracts::pixtral, ImageFamily, ProcessorConfig};

        // 1. FITQ 2.0 / standard HF layout: config.json without transformers_weights + params.json
        //    + model.safetensors.index.json (no consolidated.safetensors.index.json).
        let hf_dir = tempfile::tempdir().unwrap();
        let params = serde_json::json!({
            "dim": 5632,
            "norm_eps": 1e-5,
            "hybrid_layer_pattern": "M-M*",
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
        });
        std::fs::write(hf_dir.path().join("config.json"), params.to_string()).unwrap();
        std::fs::write(hf_dir.path().join("params.json"), params.to_string()).unwrap();
        let contract = pixtral::NemoChonkPixtralContract::from_params(&params).unwrap();
        let mut tensors: Vec<_> = contract
            .tower_tensors()
            .into_iter()
            .map(|(name, shape)| t(&name, "BF16", &shape))
            .collect();
        tensors.push(t("tok_embeddings.weight", "BF16", &[64, 5632]));
        write_safetensors(&hf_dir.path().join("model-00001-of-00001.safetensors"), &tensors);
        let weight_map: serde_json::Map<String, serde_json::Value> = tensors
            .iter()
            .map(|(name, _, _)| (name.clone(), serde_json::json!("model-00001-of-00001.safetensors")))
            .collect();
        std::fs::write(
            hf_dir.path().join("model.safetensors.index.json"),
            serde_json::json!({ "weight_map": weight_map }).to_string(),
        )
        .unwrap();
        let hf_proc = ProcessorConfig::from_snapshot(hf_dir.path(), ImageFamily::Mistral).unwrap();
        let hf_spec = TowerSpec::from_snapshot(hf_dir.path(), hf_proc.max_image_tokens).unwrap();
        assert_eq!(hf_spec.reads.len(), tower_tensors().len() + 2);
        assert_eq!(hf_spec.native.weight_bytes, contract.resident_weight_bytes());

        // 2. Mistral Large 4 layout: config.json declaring transformers_weights -> consolidated index.
        let ml4_dir = tempfile::tempdir().unwrap();
        write_mistral_large4_snapshot(ml4_dir.path(), Some(&[1]), true);
        let ml4_spec = TowerSpec::from_snapshot(ml4_dir.path(), MAX_MERGED_TOKENS).unwrap();
        assert_eq!(ml4_spec.reads.len(), tower_tensors().len() + 2);
        assert_eq!(ml4_spec.native.weight_bytes, resident_weight_bytes());
    }
}
