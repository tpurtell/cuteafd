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
use super::{ling_fitq::Sources, ReadTransform,ConstantRegion, Result, TensorRead, TowerSpec, VisionError};
pub use cuteafd_loader_glm5::families::mistral_large4::vision::*;
use cuteafd_core::DType;
use cuteafd_ffi::vision::{VisionBlock, VisionSpec, NO_VISION_OFFSET};
use cuteafd_loader_io::{
    formats::fitq2::{Kind, Manifest},
    media::vision_contracts::pixtral::{is_vision_tensor, NemoChonkPixtralContract, NATIVE_FQ6},
    read_safetensors_metadata, SafetensorsTensorMetadata,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Component, Path, PathBuf},
    sync::Arc,
};

const EMBEDDING: &str = "tok_embeddings.weight";
type Catalog = BTreeMap<String, (PathBuf, SafetensorsTensorMetadata)>;

/// A tower's tensors and how they are stored.
struct Stored {
    tensors: Catalog,
    /// The `[IMG_BREAK]` and `[IMG_END]` rows of the embedding.
    markers: [(PathBuf, SafetensorsTensorMetadata); 2],
    /// Stages packed `fq6` matrices and decodes `int8row` markers.
    sources: Option<Arc<Sources>>,
}

impl Stored {
    /// Official BF16 tensors under their own names.
    fn bf16(snapshot: &Path, lm_hidden: usize, markers: Markers) -> Result<Self> {
        let mut tensors = catalog(snapshot)?;
        let (path, embedding) = tensors.remove(EMBEDDING)
            .ok_or_else(|| VisionError::Unsupported(format!("missing {EMBEDDING}")))?;
        let markers = marker_rows(&path, &embedding, lm_hidden, markers)?;
        Ok(Self { tensors, markers, sources: None })
    }

    /// A FITQ 2.0 package: the exact BF16 tensors, and the `fq6` matrices in native regions.
    fn fitq2(root: &Path, manifest: &Manifest, contract: &NemoChonkPixtralContract, markers: Markers)
        -> anyhow::Result<Self> {
        contract.check_fitq2(manifest)?;
        let (mut sources, tensors) = Sources::open_from_manifest(root, manifest, MERGED,
            is_vision_tensor, is_vision_tensor, |_| Some(128))?;
        let record = &manifest.records[EMBEDDING];
        let markers = if record.kind == Kind::Int8Row {
            [sources.add_int8_row(manifest, EMBEDDING, markers.row_break as usize)?,
                sources.add_int8_row(manifest, EMBEDDING, markers.end as usize)?]
        } else {
            marker_rows(&root.join(&record.shard), &record.parts["data"], contract.lm_hidden, markers)?
        };
        Ok(Self { tensors, markers, sources: (!sources.is_empty()).then(|| Arc::new(sources)) })
    }
}

/// The two marker rows of a BF16 embedding table, byte for byte.
fn marker_rows(path: &Path, embedding: &SafetensorsTensorMetadata, lm_hidden: usize, markers: Markers)
    -> Result<[(PathBuf, SafetensorsTensorMetadata); 2]> {
    let vocab = *embedding.shape.first().unwrap_or(&0);
    if embedding.dtype != DType::Bf16 || embedding.shape != [vocab, lm_hidden]
        || markers.row_break as usize >= vocab || markers.end as usize >= vocab {
        return Err(VisionError::Unsupported(format!(
            "tok_embeddings must be BF16 [vocab, {lm_hidden}] holding the markers"
        )));
    }
    let row = (lm_hidden * 2) as u64;
    Ok([markers.row_break, markers.end].map(|id| (path.to_owned(), SafetensorsTensorMetadata {
        name: format!("{EMBEDDING}[{id}]"),
        dtype: DType::Bf16,
        shape: vec![lm_hidden],
        byte_offset: embedding.byte_offset + u64::from(id) * row,
        byte_length: row,
    })))
}

fn catalog(snapshot: &Path) -> Result<Catalog> {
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
        let stored = Stored::bf16(snapshot, LM_HIDDEN, markers)?;
        let spec = Self::pack_pixtral(stored, max_tokens, LM_HIDDEN, false, false)?;
        debug_assert_eq!(spec.native.weight_bytes, resident_weight_bytes());
        Ok(spec)
    }

    /// NemoChonk's bundled Pixtral 30L tower (consolidated naming, LM width 3072 Nano / 5632 Flash).
    /// Its settings are those of `params.json`. `max_span` counts LM rows with the row markers;
    /// `manifest` is the package's when the tensors are stored in FITQ 2.0.
    pub fn nemochonk_pixtral(manifest: Option<&Manifest>, snapshot: &Path, max_span: usize) -> Result<Self> {
        let params = cuteafd_loader_placement::plan::checkpoint::read_plain_config(snapshot)
            .map_err(|e| VisionError::Unsupported(format!("{e:#}")))?;
        let contract = NemoChonkPixtralContract::from_params(&params)
            .map_err(|e| VisionError::Unsupported(format!("{e:#}")))?;
        Self::nemochonk_merged(manifest, snapshot, &contract, contract.merged_capacity(max_span))
    }

    fn nemochonk_merged(manifest: Option<&Manifest>, snapshot: &Path, contract: &NemoChonkPixtralContract,
        max_tokens: usize) -> Result<Self> {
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
        let stored = match manifest {
            Some(manifest) => Stored::fitq2(snapshot, manifest, contract, markers)
                .map_err(|e| VisionError::Unsupported(format!("{e:#}")))?,
            None => Stored::bf16(snapshot, contract.lm_hidden, markers)?,
        };
        let spec = Self::pack_pixtral(stored, max_tokens, contract.lm_hidden, contract.tanh_gelu, true)?;
        if !spec.has_native_fq6() {
            debug_assert_eq!(spec.native.weight_bytes, contract.resident_weight_bytes());
        }
        Ok(spec)
    }

    fn pack_pixtral(
        stored: Stored,
        max_tokens: usize,
        lm_hidden: usize,
        tanh_gelu: bool,
        interleaved_rope: bool,
    ) -> Result<Self> {
        let Stored { tensors, markers, sources } = stored;
        let mut reads = Vec::new();
        let mut cursor = 0usize;
        let packed = |name: &str| sources.as_ref().is_some_and(|src| src.is_native_fq6(name));
        let mut put = |name: &str, shape: &[usize], vector: bool| -> Result<u64> {
            let (path, metadata) = tensors.get(name).ok_or_else(|| VisionError::Unsupported(format!("missing {name}")))?;
            if packed(name) {
                if metadata.dtype != DType::U8 || metadata.shape != shape || vector {
                    return Err(VisionError::Unsupported(format!("{name}: invalid packed Pixtral region")));
                }
            } else if metadata.dtype != DType::Bf16 || metadata.shape != shape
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
        // Ordering follows the seven matrix reads in each nine-tensor block. Each bit is
        // independent because FITQ's reconstruction guard can retain any projection as BF16.
        let mask = |group: &[TensorRead]| group.iter().enumerate().fold(0u64, |bits, (i, read)| {
            bits | (u64::from(packed(&read.metadata.name)) << i)
        });
        let adapter = mask(&reads[reads.len() - 3..]);
        for (block, group) in native.blocks.iter_mut().zip(reads[2..].chunks_exact(9).take(DEPTH)) {
            block.column_order = mask(&group[..7]) as i32;
        }
        if adapter != 0 || native.blocks.iter().any(|b| b.column_order != 0) {
            native.geometry_reserved |= NATIVE_FQ6;
            native.merger_extra[6] = adapter;
        }
        let tower = reads.len();
        if tower != tower_tensors().len() || tensors.len() != tower {
            return Err(VisionError::Unsupported("unmapped Mistral vision tensors; update tower loader".into()));
        }
        for (slot, (path, metadata)) in [4, 5].into_iter().zip(markers) {
            cursor = (cursor + 255) & !255;
            native.merger_extra[slot] = cursor as u64;
            let bytes = metadata.byte_length as usize;
            reads.push(TensorRead { path, metadata, destination: cursor, transform: ReadTransform::Direct });
            cursor += bytes;
        }
        cursor = (cursor + 255) & !255;
        native.inv_freq = cursor as u64;
        native.weight_bytes = (cursor + (HEAD_DIM / 2) * 4) as u64;
        let constant=ConstantRegion::fp32("rotary.inv_freq",native.inv_freq,axial_inv_freq(),
            "Pixtral vendor axial FP32 frequency recipe","PixtralRotaryEmbedding axial interleave (theta=10000)");
        let mut spec = Self::from_parts_with_constants(native,reads,vec![constant])?;
        spec.ling_fitq = sources;
        Ok(spec)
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
        assert!(TowerSpec::nemochonk_merged(None, dir420.path(), &c420, 235).is_err());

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

    const W1: [&str; 2] = ["vision_encoder.transformer.layers.1.feed_forward.w1.weight",
        "vision_encoder.transformer.layers.2.feed_forward.w1.weight"];

    fn flash_contract() -> NemoChonkPixtralContract {
        NemoChonkPixtralContract::from_params(&flash_params()).unwrap()
    }

    fn flash_params() -> serde_json::Value {
        serde_json::json!({"dim": 5632, "norm_eps": 1e-5, "hybrid_layer_pattern": "M-*E", "gdp": {},
            "residual": {"wide_residual": {}}, "moe": {"expert_latent_dim": 1024}, "vision_encoder": {
            "hidden_size": 2048, "intermediate_size": 6144, "num_hidden_layers": 30, "num_attention_heads": 16,
            "patch_size": 14, "spatial_merge_size": 2, "num_channels": 3, "image_size": 1540, "max_image_size": 1540,
            "rope_theta": 10000.0, "add_pre_mm_projector_layer_norm": true, "adapter_bias": false,
            "projector_gelu_tanh_approximate": true, "image_token_id": 10, "image_break_token_id": 12,
            "image_end_token_id": 13}})
    }

    fn read_package(dir: &Path) -> Manifest {
        use cuteafd_loader_io::formats::fitq2::{Forms, INDEX, MANIFEST};
        Manifest::read(dir, Forms { native_fq6_vision: true, int8row_embedding: true, ..Default::default() },
            &std::fs::read(dir.join(MANIFEST)).unwrap(), &std::fs::read(dir.join(INDEX)).unwrap(), None).unwrap()
    }

    /// The tower of the Flash packages, sizes only: with `packed` every matrix is `fq6` except the two gates in `W1`,
    /// otherwise all are BF16. The embedding is `int8row`.
    fn write_pixtral_package(dir: &Path, packed: bool, lm: usize) {
        use cuteafd_loader_io::formats::fitq2::fixture::{linear_extents, signs_record, write_package, PartSpec};
        use serde_json::json;
        let mut records = Vec::new();
        let mut params = flash_params();
        params["dim"] = json!(lm);
        for (name, shape) in NemoChonkPixtralContract::from_params(&params).unwrap().tower_tensors() {
            if packed && shape.len() == 2 && !W1.contains(&name.as_str()) {
                let sign = format!("VISION.in.{}", name.strip_suffix(".weight").unwrap());
                let (mut signs, mut parts) = signs_record(shape[1], 128, 5);
                signs["role"] = json!("vision");
                parts[0].3.clear();
                records.push((sign.clone(), -1, (signs, parts)));
                let (mut record, mut parts) = linear_extents("fq6", [shape[0], shape[1]], [128, 1], &sign);
                record["role"] = json!("vision");
                parts.iter_mut().find(|p| p.0 == "s_row").unwrap().3 = 1f32.to_le_bytes().repeat(shape[0]);
                records.push((name, -1, (record, parts)));
            } else {
                records.push((name, -1, (json!({"kind":"exact","dtype":"BF16","role":"vision","shape":shape}),
                    vec![PartSpec("data", "BF16", shape, Vec::new())])));
            }
        }
        records.push((EMBEDDING.into(), -1, (json!({"kind":"int8row","role":"embedding","shape":[64, lm]}),
            vec![PartSpec("scale", "F16", vec![64], 0x3c00u16.to_le_bytes().repeat(64)),
                PartSpec("u8", "U8", vec![64, lm], Vec::new())])));
        write_package(dir, json!({"model_type": "nemochonk"}), records, |root| root["meta"]["names"]["embedding"] = json!(EMBEDDING));
        std::fs::write(dir.join("params.json"), params.to_string()).unwrap();
    }

    #[test]
    fn fitq2_nano_packed_arena_matches_every_admitted_region() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        write_pixtral_package(dir.path(), true, 3072);
        let manifest = read_package(dir.path());
        let spec = TowerSpec::nemochonk_pixtral(Some(&manifest), dir.path(), 3080)?;
        let mut contract = flash_contract();
        contract.lm_hidden = 3072;
        let (regions, host) = contract.check_fitq2(&manifest)?;
        let mut cursor = 0usize;
        assert_eq!(regions.len(), spec.reads.len() + 1);
        for ((name, bytes), read) in regions.iter().zip(&spec.reads) {
            assert_eq!(name, &read.metadata.name);
            assert_eq!((read.destination, read.metadata.byte_length as usize), (cursor, *bytes));
            cursor += bytes;
        }
        assert_eq!(cursor as u64, spec.native.inv_freq);
        assert_eq!(spec.native.weight_bytes, (cursor + 256) as u64);
        assert_eq!(host, spec.decoded_host_bytes(false) as u64);
        assert_eq!(spec.native.output_width, 3072);
        assert_eq!(spec.native.merger_extra[6], 7);
        Ok(())
    }

    #[test]
    fn fitq2_tower_keeps_packed_regions_and_exact_gate_exceptions() {
        use cuteafd_loader::plan::testing::{t, write_safetensors};
        use cuteafd_loader_placement::media::still_tower::StillTowerInventory;
        let (dir, original) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        write_pixtral_package(dir.path(), true, 5632);
        let (manifest, contract) = (read_package(dir.path()), flash_contract());
        let spec = TowerSpec::nemochonk_pixtral(Some(&manifest), dir.path(), 3080).unwrap();

        let shard = "consolidated-00001-of-00001.safetensors";
        let mut tensors: Vec<_> = contract.tower_tensors().iter().map(|(name, shape)| t(name, "BF16", shape)).collect();
        tensors.push(t(EMBEDDING, "BF16", &[64, 5632]));
        write_safetensors(&original.path().join(shard), &tensors);
        let map: serde_json::Map<_, _> = tensors.iter().map(|t| (t.0.clone(), shard.into())).collect();
        std::fs::write(original.path().join("consolidated.safetensors.index.json"),
            serde_json::json!({"weight_map": map}).to_string()).unwrap();
        std::fs::write(original.path().join("params.json"), flash_params().to_string()).unwrap();
        let bf16 = TowerSpec::nemochonk_pixtral(None, original.path(), 3080).unwrap();

        assert!(spec.native.weight_bytes < bf16.native.weight_bytes / 2);
        assert_eq!(spec.native_fq6_aot_entry(), Some((128, false, "fitq2_nemochonk")));
        assert_eq!(spec.native.merger_extra[6], 7);
        for (i, block) in spec.native.blocks.iter().enumerate() {
            assert_eq!(block.column_order, if i == 1 || i == 2 { 0x6f } else { 0x7f });
        }
        let sources = spec.ling_fitq.as_ref().unwrap();
        for name in W1 { assert!(sources.rows(name).unwrap().is_none(), "{name} is stored as BF16"); }

        let plan = StillTowerInventory::pixtral(&contract, MAX_MERGED_TOKENS, Some(&manifest)).unwrap();
        assert_eq!(spec.native.weight_bytes, plan.arena.bytes() as u64);
        assert_eq!(spec.decoded_host_bytes(false) as u64, plan.decoded_host_bytes);
        assert!(plan.decoded_host_bytes > 0 && bf16.decoded_host_bytes(false) == 0);

        // A tower without packed matrices still decodes its two marker rows: packed values, BF16 values and the scale.
        let exact = tempfile::tempdir().unwrap();
        write_pixtral_package(exact.path(), false, 5632);
        let manifest = read_package(exact.path());
        let spec = TowerSpec::nemochonk_pixtral(Some(&manifest), exact.path(), 3080).unwrap();
        assert_eq!(format!("{:?}", spec.native), format!("{:?}", bf16.native));
        assert_eq!(spec.decoded_host_bytes(false), 5632 + 2 * 5632 + 4);
        assert_eq!(spec.decoded_host_bytes(false) as u64, contract.check_fitq2(&manifest).unwrap().1);

        std::fs::remove_file(dir.path().join("params.json")).unwrap();
        let error = TowerSpec::nemochonk_pixtral(Some(&manifest), dir.path(), 3080).unwrap_err();
        assert!(error.to_string().contains("params.json"), "{error}");
    }

    #[test]
    fn fitq2_gate_and_up_of_two_formats_and_int8_markers_load_the_same_by_mount_and_push() -> anyhow::Result<()> {
        use crate::shared::vision::push::Contribution;
        use cuteafd_loader_io::formats::fitq2::{fixture::{int8row_record, linear_record, signs_record, write_package, PartSpec},
            Bf16Rows, fq6_vision_region_bytes, stage_fq6_tiles_into, unpack_signs_f16_range_into};
        use serde_json::json;
        let dir = tempfile::tempdir()?;
        let (rows, cols) = (256usize, 512usize);
        let w3 = W1[0].replace("w1", "w3");
        let sign = "VISION.in.vision_encoder.transformer.layers.1.feed_forward.w3";
        let gate: Vec<u8> = (0..rows * cols).flat_map(|i| (0x3c00 + (i % 251) as u16).to_le_bytes()).collect();
        let (mut packed, packed_parts) = linear_record("fq6", [rows, cols], [128, 1], sign, 77);
        packed["role"] = json!("vision");
        let signs = signs_record(cols, 128, 13);
        let streams = packed_parts.iter().find(|p| p.0 == "streams").unwrap().3.clone();
        let scales = packed_parts.iter().find(|p| p.0 == "s_row").unwrap().3.clone();
        let bits = signs.1[0].3.clone();
        // Row r of the embedding has the scale 2^-r; its values differ from row to row.
        let values: Vec<u8> = (0..8 * cols).map(|i| (i * 7 + i / cols) as u8).collect();
        let row_scales: Vec<u16> = (0..8u16).map(|r| 0x3c00 - (r << 10)).collect();
        write_package(dir.path(), json!({}), vec![
            (W1[0].to_owned(), -1, (json!({"kind":"exact","dtype":"BF16","role":"vision","shape":[rows, cols]}),
                vec![PartSpec("data", "BF16", vec![rows, cols], gate.clone())])),
            (sign.to_owned(), -1, signs),
            (w3.clone(), -1, (packed, packed_parts)),
            (EMBEDDING.to_owned(), -1, int8row_record([8, cols], &row_scales, values.clone())),
        ], |root| root["meta"]["names"]["embedding"] = json!(EMBEDDING));
        let manifest = read_package(dir.path());
        let (mut sources, tensors) = Sources::open_from_manifest(dir.path(), &manifest, MERGED, is_vision_tensor,
            is_vision_tensor, |_| Some(128))?;
        let markers = [sources.add_int8_row(&manifest, EMBEDDING, 3)?, sources.add_int8_row(&manifest, EMBEDDING, 5)?];
        assert!(sources.add_int8_row(&manifest, EMBEDDING, 8).is_err());

        let (up, first) = (gate.len(), gate.len() + fq6_vision_region_bytes(cols, rows)?);
        let second = first + (cols * 2).next_multiple_of(256);
        let bytes = second + cols * 2;
        let mut expected = vec![0u8; bytes];
        expected[..up].copy_from_slice(&gate);
        let scales_at = up + streams.len();
        let signs_at = scales_at + scales.len();
        stage_fq6_tiles_into(&streams, &mut expected[up..scales_at])?;
        expected[scales_at..signs_at].copy_from_slice(&scales);
        unpack_signs_f16_range_into(&bits, cols, 0..cols, &mut expected[signs_at..first])?;
        // The two rows through the reader of the whole table.
        let table = Bf16Rows::open(dir.path(), &manifest, EMBEDDING)?;
        for (row, start) in [(3, first), (5, second)] {
            table.read_into(row..row + 1, &mut expected[start..start + cols * 2])?;
        }
        assert_ne!(expected[first..first + cols * 2], expected[second..second + cols * 2]);

        let mut reads = vec![];
        for (name, destination) in [(W1[0], 0), (w3.as_str(), up)] {
            let (path, metadata) = tensors[name].clone();
            reads.push(TensorRead { path, metadata, destination, transform: ReadTransform::Direct });
        }
        for ((path, metadata), destination) in markers.into_iter().zip([first, second]) {
            reads.push(TensorRead { path, metadata, destination, transform: ReadTransform::Direct });
        }
        let mut spec = TowerSpec::from_parts(VisionSpec { weight_bytes: bytes as u64, ..Default::default() }, reads)?;
        spec.ling_fitq = Some(Arc::new(sources));
        let mut mounted = vec![0u8; bytes];
        spec.stream_weights(64 * 1024, |offset, part| {
            mounted[offset as usize..offset as usize + part.len()].copy_from_slice(part);
            Ok(())
        })?;
        assert!(mounted == expected, "mounted tower differs");

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1usize << 30)?;
        fixture.immediate_copies(&library)?;
        fixture.quiet_events(&library, true)?;
        let device = crate::shared::memory::device::Device { library: &library, id: 0 };
        let alloc = crate::shared::memory::DeviceAllocation::new(&library, bytes, crate::shared::memory::TEST)?;
        library.copy_h2d(alloc.buffer, &vec![0u8; bytes])?;
        let records = Contribution::prepare(0, Some((&spec, alloc.buffer.ptr as usize)), None, None, None)?.records();
        let layout = crate::shared::experts::rtx::dense::RankLayout::new(records.operands, records.steps, 0)?
            .with_media(&records.media)?;
        assert_eq!(spec.push_host_staging()?, layout.host_staging);
        crate::shared::experts::rtx::dense::testing::replay(device, layout, dir.path(), 1, 0)?;
        let mut pushed = vec![0x5au8; bytes];
        library.copy_d2h_quiescent(&mut pushed, alloc.buffer)?;
        assert!(pushed == expected, "pushed tower differs");
        Ok(())
    }

    /// (cosine, relative L2) of `actual` against `expected`.
    fn compare(actual: &[f32], expected: &[f32]) -> (f64, f64) {
        assert_eq!(actual.len(), expected.len());
        let (mut dot, mut aa, mut ee, mut dd) = (0f64, 0f64, 0f64, 0f64);
        for (&a, &e) in actual.iter().zip(expected) {
            let (a, e) = (f64::from(a), f64::from(e));
            (dot, aa, ee, dd) = (dot + a * e, aa + a * a, ee + e * e, dd + (a - e) * (a - e));
        }
        (dot / (aa * ee).sqrt(), (dd / ee).sqrt())
    }

    fn bf16(bytes: &[u8]) -> Vec<f32> {
        bytes.chunks_exact(2).map(|b| f32::from_le_bytes([0, 0, b[0], b[1]])).collect()
    }

    /// The published FITQ 2.0 packages of NemoChonk-Flash and the BF16 original, as `repository/snapshots/revision`.
    const PACKAGES: [&str; 2] = [
        "models--wrldsuksgo2mars--NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.4bpw-no-zeros/snapshots/a659b4786b26c18dcf028e117ac506f8d60a574d",
        "models--wrldsuksgo2mars--NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.4bpw-empirically-alive/snapshots/b9e1e1c3deb8c1a2b7ccd795caa35d3beba4ecb6",
    ];
    const ORIGINAL: &str =
        "models--mistralai--NemoChonk-Flash-422B-A24B-Preview/snapshots/418b84aa0a1f4c912fe220f544f515a44b259389";

    /// The real towers of [`PACKAGES`] against the BF16 original: every tensor, then the hidden states and
    /// the projector on images of several sizes. `VISION_HUB` is the Hugging Face hub folder. `VISION_IMAGES` holds `<name>.<rows>x<cols>.rgb` rasters, sizes
    /// in patches of 14. Prints one JSON object per line.
    #[test]
    #[ignore = "requires VISION_HUB, VISION_LIBRARY, VISION_IMAGES and a SM120/SM121 GPU"]
    fn real_fitq2_towers_against_the_original() {
        use super::super::VitRuntime;
        let env = |name: &str| std::path::PathBuf::from(std::env::var(name).unwrap());
        let (hub, library) = (env("VISION_HUB"), env("VISION_LIBRARY"));
        let original = hub.join(ORIGINAL);
        use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
        let views = PACKAGES.map(|package| CheckpointView::select(&hub.join(package), CoreView::Original).unwrap());
        let source = TowerSpec::from_snapshot(&original, 3080).unwrap();
        let packages = views.each_ref().map(|view| TowerSpec::from_view(view, 3080).unwrap());
        let arena = |spec: &TowerSpec| {
            let mut arena = vec![0u8; spec.native.weight_bytes as usize];
            spec.stream_weights(TowerSpec::UPLOAD_CHUNK_BYTES, |at, bytes| {
                arena[at as usize..at as usize + bytes.len()].copy_from_slice(bytes);
                Ok(())
            }).unwrap();
            arena
        };
        let expected = arena(&source);
        for ((package, view), spec) in PACKAGES.iter().zip(&views).zip(&packages) {
            let (manifest, decoded) = (view.fitq2().unwrap(), arena(spec));
            for (a, b) in source.reads.iter().zip(&spec.reads) {
                assert_eq!(a.metadata.name, b.metadata.name);
                if b.metadata.dtype == DType::U8 {
                    assert!(matches!(manifest.records[&b.metadata.name].kind, Kind::NativeVisionFq6 { .. }));
                    continue; // packed bytes are exercised by the stage comparison below
                }
                let actual = b.destination..b.destination + b.metadata.byte_length as usize;
                let at = a.destination..a.destination + a.metadata.byte_length as usize;
                let (cosine, error) = compare(&bf16(&decoded[actual.clone()]), &bf16(&expected[at.clone()]));
                let exact = manifest.records.get(&a.metadata.name).is_some_and(|r| r.kind == Kind::Exact);
                assert!(!exact || expected[at.clone()] == decoded[actual], "{}: exact tensor differs", a.metadata.name);
                println!("{}", serde_json::json!({"package": package, "tensor": a.metadata.name, "exact": exact, "cosine": cosine, "rel_l2": error}));
                assert!(cosine > 0.99, "{package} {}: cosine {cosine}", a.metadata.name);
            }
        }
        drop(expected);

        let processor = cuteafd_loader_io::media::ProcessorConfig::from_snapshot(&original,
            cuteafd_loader_io::media::ImageFamily::Mistral).unwrap();
        let lut = super::super::normalization_lut(&processor);
        let mut images: Vec<_> = std::fs::read_dir(env("VISION_IMAGES")).unwrap().map(|f| f.unwrap().path())
            .filter(|path| path.extension().is_some_and(|e| e == "rgb")).collect();
        images.sort();
        assert!(!images.is_empty());
        // SAFETY: the same trusted native library that the tower owner loads.
        let native = unsafe { cuteafd_ffi::NativeLibrary::load(&library) }.unwrap();
        let mut runs = std::iter::once(source).chain(packages).map(|spec| {
            let bytes = cuteafd_ffi::vision::NativeVision::required(&library, &spec.native).unwrap().total_bytes();
            let width = spec.native.output_width as usize;
            let mut runtime = VitRuntime::load(spec, &library, 0, bytes).unwrap();
            // A panicking observer comes back as a panic, and the tower encodes on afterwards.
            let (rgb, mut output) = (vec![0u8; 4 * 14 * 14 * 3], vec![0u16; cuteafd_ffi::vision::output_rows([2, 2], true) * width]);
            let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                runtime.native.encode_observed(&rgb, [2, 2], &lut, &mut output, &mut |_, _, _, _| panic!("observer"))
            }));
            assert_eq!(*panic.unwrap_err().downcast_ref::<&str>().unwrap(), "observer");
            images.iter().map(|path| {
                let size = path.file_stem().unwrap().to_str().unwrap().rsplit_once('.').unwrap().1;
                let (rows, cols) = size.split_once('x').unwrap();
                let grid = [rows.parse().unwrap(), cols.parse().unwrap()];
                let mut output = vec![0u16; cuteafd_ffi::vision::output_rows(grid, true) * width];
                let mut stages = Vec::new();
                runtime.native.encode_observed(&std::fs::read(path).unwrap(), grid, &lut, &mut output, &mut |stage, data, rows, width| {
                    // The hidden states are FP32, the output is BF16.
                    let mut bytes = vec![0u8; rows * width * if stage == 31 { 2 } else { 4 }];
                    let source = cuteafd_ffi::CuteafdDeviceBuffer { ptr: data as *mut _, bytes: bytes.len(), device_id: 0, flags: 0 };
                    native.copy_d2h_quiescent(&mut bytes, source).map_err(|e| cuteafd_ffi::vision::VisionError::Runtime(e.to_string()))?;
                    let values = if stage == 31 { bf16(&bytes) } else {
                        bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
                    };
                    assert_eq!(values.len(), rows * width);
                    stages.push((stage, width, values));
                    Ok(())
                }).unwrap();
                assert_eq!(stages.last().unwrap().0, 31, "the last stage is the projector");
                stages
            }).collect::<Vec<_>>()
        });
        let original = runs.next().unwrap();
        for (package, run) in PACKAGES.iter().zip(runs) {
            for ((path, original), run) in images.iter().zip(&original).zip(&run) {
                for ((stage, width, expected), (_, _, actual)) in original.iter().zip(run) {
                    let (cosine, error) = compare(actual, expected);
                    let mut rows: Vec<f64> = actual.chunks_exact(*width).zip(expected.chunks_exact(*width)).map(|(a, e)| compare(a, e).0).collect();
                    rows.sort_by(f64::total_cmp);
                    println!("{}", serde_json::json!({"package": package, "image": path.file_name().unwrap().to_str(), "stage": stage,
                        "cosine": cosine, "rel_l2": error, "row_cosine_min": rows[0], "row_cosine_p10": rows[rows.len() / 10],
                        "row_cosine_median": rows[rows.len() / 2]}));
                    assert!(cosine > 0.9 && rows[rows.len() / 2] > 0.98, "{package} {} stage {stage} is far from the original", path.display());
                }
            }
        }
    }
}
