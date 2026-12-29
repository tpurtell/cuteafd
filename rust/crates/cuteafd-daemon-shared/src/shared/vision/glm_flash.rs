//! The officially bundled GLM 5.3 Flash and GLM-5.4 towers; header-only until admission.
use super::{ReadTransform,axial_frequency, ConstantRegion, Result, TensorRead, TowerSpec, VisionError};
use cuteafd_core::DType;
use cuteafd_ffi::vision::{VisionBlock, VisionSpec, NO_VISION_OFFSET};
use cuteafd_loader_io::media::vision_contracts::glm::{GlmTower, GLM54, GLM_FLASH};
use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
};

/// `geometry_reserved` bit 0 of native tower 3: SwiGLU without a clamp.
const UNCLAMPED_SWIGLU: u32 = 1;
/// `geometry_reserved` bit 1 of native tower 3: native `#1405` packed `fq6` vision GEMMs
/// (124-bit per-matrix mask stored in `merger_extra[5]` and `merger_extra[7]`).
const GLM54_FITQ2_FQ6: u32 = 2;

/// Canonical 0..124 bit index for GLM-5.4 vision GEMMs in `merger_extra[5]` (0..64) and `merger_extra[7]` (64..124).
pub fn glm54_gemm_bit_index(leaf: &str) -> Option<usize> {
    match leaf {
        "merger.proj.weight" => return Some(120),
        "merger.gate_proj.weight" => return Some(121),
        "merger.up_proj.weight" => return Some(122),
        "merger.down_proj.weight" => return Some(123),
        _ => {}
    }
    let rest = leaf.strip_prefix("blocks.")?;
    let (block, tail) = rest.split_once('.')?;
    let i: usize = block.parse().ok()?;
    if i >= 24 {
        return None;
    }
    let slot = match tail {
        "attn.qkv.weight" => 0,
        "attn.proj.weight" => 1,
        "mlp.gate_proj.weight" => 2,
        "mlp.up_proj.weight" => 3,
        "mlp.down_proj.weight" => 4,
        _ => return None,
    };
    Some(5 * i + slot)
}

fn validate(tower: &GlmTower, config: &serde_json::Value, max_tokens: usize) -> Result<()> {
    tower.validate(config).map_err(|error| VisionError::Unsupported(error.to_string()))?;
    if max_tokens == 0 || max_tokens > tower.max_tokens {
        return Err(VisionError::Unsupported(format!("{} images have 1 to {} tokens, not {max_tokens}",
            tower.label, tower.max_tokens)));
    }
    Ok(())
}

fn original_view(snapshot: &Path) -> Result<CheckpointView> {
    CheckpointView::select(snapshot, CoreView::Original)
        .map_err(|error| VisionError::Unsupported(error.to_string()))
}

impl TowerSpec {
    pub fn glm_flash(snapshot: &Path, max_tokens: usize) -> Result<Self> {
        Self::glm(&GLM_FLASH, &original_view(snapshot)?, max_tokens)
    }

    pub fn glm_flash_view(view: &CheckpointView, max_tokens: usize) -> Result<Self> {
        Self::glm(&GLM_FLASH, view, max_tokens)
    }

    pub fn glm54(snapshot: &Path, max_tokens: usize) -> Result<Self> {
        Self::glm(&GLM54, &original_view(snapshot)?, max_tokens)
    }

    pub fn glm54_view(view: &CheckpointView, max_tokens: usize) -> Result<Self> {
        Self::glm(&GLM54, view, max_tokens)
    }

    fn glm(tower: &GlmTower, view: &CheckpointView, max_tokens: usize) -> Result<Self> {
        let config = view.config().map_err(|error| VisionError::Unsupported(error.to_string()))?;
        validate(tower, &config, max_tokens)?;
        let width = tower.width;
        let (fitq_sources, tensors): (Option<Arc<super::ling_fitq::Sources>>, BTreeMap<String, (PathBuf, cuteafd_loader_io::SafetensorsTensorMetadata)>) =
            if tower.model_type == GLM54.model_type {
                if let Some(manifest) = view.fitq2() {
                    let (sources, catalog) = super::ling_fitq::Sources::open_from_manifest(
                        view.snapshot(),
                        manifest,
                        10_240,
                        |name| name.starts_with("model.visual."),
                        |name| GLM54.is_decoded_matrix(name),
                        |name| GLM54.is_decoded_matrix(name).then_some(128),
                    )
                    .map_err(|error| VisionError::Unsupported(format!("{error:#}")))?;
                    ((!sources.is_empty()).then(|| Arc::new(sources)), catalog)
                } else {
                    let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open_view_for_role(view, &format!("{} vision", tower.label),
                        |name| name.starts_with("model.visual."))
                        .map_err(|error| VisionError::Unsupported(error.to_string()))?;
                    let headers = cuteafd_loader_glm5_flash::plan::families::glm5_flash::glm_flash_vision_headers(&checkpoint)
                        .map_err(VisionError::Unsupported)?;
                    (None, headers.into_iter().map(|(k, (shard, meta))| (k.to_owned(), (view.snapshot().join(shard), meta.clone()))).collect())
                }
            } else {
                let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open_view_for_role(view, &format!("{} vision", tower.label),
                    |name| name.starts_with("model.visual."))
                    .map_err(|error| VisionError::Unsupported(error.to_string()))?;
                let headers = cuteafd_loader_glm5_flash::plan::families::glm5_flash::glm_flash_vision_headers(&checkpoint)
                    .map_err(VisionError::Unsupported)?;
                (None, headers.into_iter().map(|(k, (shard, meta))| (k.to_owned(), (view.snapshot().join(shard), meta.clone()))).collect())
            };
        let mut reads = Vec::new();
        let mut cursor = 0usize;
        let mut fq6_mask_lo = 0u64;
        let mut fq6_mask_hi = 0u64;
        let fitq_ref = fitq_sources.as_deref();
        let mut put = |name: &str, shape: &[usize], vector: bool, align: bool| -> Result<u64> {
            let full = format!("model.visual.{name}");
            let (path, metadata) = tensors
                .get(full.as_str())
                .ok_or_else(|| VisionError::Unsupported(format!("missing {full}")))?;
            let is_native_fq6 = fitq_ref.is_some_and(|s| s.is_native_fq6(&full));
            if is_native_fq6 {
                let bit = glm54_gemm_bit_index(name).ok_or_else(|| {
                    VisionError::Unsupported(format!("{full}: not an eligible GLM-5.4 native fq6 vision GEMM"))
                })?;
                let &[rows, cols] = shape else {
                    return Err(VisionError::Unsupported(format!("{full}: native fq6 vision tensor is not 2D")));
                };
                let region_bytes = cuteafd_loader_io::formats::fitq2::fq6_vision_region_bytes(cols, rows)
                    .map_err(|e| VisionError::Unsupported(format!("{e:#}")))?;
                if vector || metadata.shape != shape || metadata.byte_length != region_bytes as u64 {
                    return Err(VisionError::Unsupported(format!(
                        "{full}: invalid native fq6 region {:?} ({} bytes vs {region_bytes})",
                        metadata.shape, metadata.byte_length
                    )));
                }
                if bit < 64 {
                    fq6_mask_lo |= 1u64 << bit;
                } else {
                    fq6_mask_hi |= 1u64 << (bit - 64);
                }
            } else if metadata.dtype != DType::Bf16
                || metadata.shape != shape
                || metadata.byte_length != (shape.iter().product::<usize>() * 2) as u64
            {
                return Err(VisionError::Unsupported(format!(
                    "{full}: {:?} {:?}; need BF16 {shape:?}",
                    metadata.dtype, metadata.shape
                )));
            }
            if align || is_native_fq6 {
                cursor = (cursor + 255) & !255;
            }
            let destination = cursor;
            cursor += metadata.byte_length as usize * if vector { 2 } else { 1 };
            reads.push(TensorRead {
                path: path.clone(),
                metadata: metadata.clone(),
                destination,
                transform: if vector {ReadTransform::Bf16ToF32}else{ReadTransform::Direct},
            });
            Ok(destination as u64)
        };
        let depth = config["vision_config"]["depth"].as_u64().unwrap() as usize;
        let mut native = VisionSpec {
            abi_version: 2,
            reserved: 3,
            max_tokens: max_tokens as u32,
            output_width: width as u32,
            hidden: 1024,
            depth: 24,
            heads: 16,
            kv_heads: 16,
            head_dim: 64,
            intermediate: 4096,
            patch_size: 14,
            merger_width: width as u32,
            norm_eps: 1e-5,
            geometry_reserved: if tower.swiglu_limit.is_none() { UNCLAMPED_SWIGLU } else { 0 },
            patch_bias: NO_VISION_OFFSET,
            pos_embed: NO_VISION_OFFSET,
            merger_norm_bias: NO_VISION_OFFSET,
            merger_fc1_bias: NO_VISION_OFFSET,
            merger_fc2_bias: NO_VISION_OFFSET,
            merger_extra: [NO_VISION_OFFSET; 8],
            norm1_bias: vec![NO_VISION_OFFSET; depth],
            norm2_bias: vec![NO_VISION_OFFSET; depth],
            q_norm: vec![NO_VISION_OFFSET; depth],
            k_norm: vec![NO_VISION_OFFSET; depth],
            ..Default::default()
        }.with_depth(depth);
        native.patch = put(
            "patch_embed.proj.weight",
            &[1024, 3, 2, 14, 14],
            false,
            true,
        )?;
        native.patch_bias = put("patch_embed.proj.bias", &[1024], true, true)?;
        for i in 0..depth {
            let mut field = |suffix: &str, shape: &[usize], vector: bool, align: bool| {
                put(&format!("blocks.{i}.{suffix}"), shape, vector, align)
            };
            let block = &mut native.blocks[i];
            *block = VisionBlock {
                qkv: field("attn.qkv.weight", &[3072, 1024], false, true)?,
                qkv_bias: field("attn.qkv.bias", &[3072], true, true)?,
                proj: field("attn.proj.weight", &[1024, 1024], false, true)?,
                proj_bias: field("attn.proj.bias", &[1024], true, true)?,
                gate_up: field("mlp.gate_proj.weight", &[4096, 1024], false, true)?,
                key0_bias: NO_VISION_OFFSET,
                ..Default::default()
            };
            field("mlp.up_proj.weight", &[4096, 1024], false, false)?;
            block.gate_up_bias = field("mlp.gate_proj.bias", &[4096], true, true)?;
            field("mlp.up_proj.bias", &[4096], true, false)?;
            block.down = field("mlp.down_proj.weight", &[1024, 4096], false, true)?;
            block.down_bias = field("mlp.down_proj.bias", &[1024], true, true)?;
            block.norm1 = field("norm1.weight", &[1024], true, true)?;
            block.norm2 = field("norm2.weight", &[1024], true, true)?;
            native.q_norm[i] = field("attn.q_norm.weight", &[64], true, true)?;
            native.k_norm[i] = field("attn.k_norm.weight", &[64], true, true)?;
        }
        native.merger_norm = put("post_layernorm.weight", &[1024], true, true)?;
        native.merger_extra[0] = put("downsample.weight", &[width, 1024, 2, 2], false, true)?;
        native.merger_extra[1] = put("downsample.bias", &[width], true, true)?;
        native.merger_extra[2] = put("merger.proj.weight", &[width, width], false, true)?;
        native.merger_extra[3] = put("merger.post_projection_norm.weight", &[width], true, true)?;
        native.merger_norm_bias = put("merger.post_projection_norm.bias", &[width], true, true)?;
        native.merger_extra[4] = put("merger.gate_proj.weight", &[10240, width], false, true)?;
        put("merger.up_proj.weight", &[10240, width], false, false)?;
        native.merger_extra[6] = put("merger.down_proj.weight", &[width, 10240], false, true)?;
        drop(put);
        if (fq6_mask_lo | fq6_mask_hi) != 0 {
            native.geometry_reserved |= GLM54_FITQ2_FQ6;
            native.merger_extra[5] = fq6_mask_lo;
            native.merger_extra[7] = fq6_mask_hi;
        }
        if reads.len() != tensors.len() {
            return Err(VisionError::Unsupported(
                "unmapped GLM vision tensors; update tower loader".into(),
            ));
        }
        cursor = (cursor + 255) & !255;
        native.inv_freq = cursor as u64;
        native.weight_bytes = (cursor + 64) as u64;
        let constant=ConstantRegion::fp32("rotary.inv_freq",native.inv_freq,
            (0..16).map(|i| axial_frequency(i,16)),
            "f32 reciprocal pow(theta=10000,index/16)","GLM5.3Flash vision rotary inverse frequencies (theta=10000)");
        let mut spec = Self::from_parts_with_constants(native,reads,vec![constant])?;
        spec.ling_fitq = fitq_sources;
        Ok(spec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{collections::BTreeMap, fs::File};
    fn config() -> serde_json::Value {
        let mut config = cuteafd_loader_placement::plan::testing::glm5_flash_config(2);
        config["vision_config"] = serde_json::json!({
            "depth":24,"hidden_size":1024,"intermediate_size":4096,"num_heads":16,
            "out_hidden_size":4096,"patch_size":14,"temporal_patch_size":2,"spatial_merge_size":2,
            "projection_intermediate_size":10240,"in_channels":3,"attention_bias":true,
            "hidden_act":"silu","rms_norm_eps":1e-5,"swiglu_limit":10.0});
        config
    }
    fn config54() -> serde_json::Value {
        let mut config = config();
        config["model_type"] = "glm_loop".into();
        config["text_config"]["hidden_size"] = 6144.into();
        config["vision_config"]["out_hidden_size"] = 6144.into();
        config["vision_config"].as_object_mut().unwrap().remove("swiglu_limit");
        config
    }
    /// A sparse shard with this tower's official names and shapes, and an unread text shard.
    fn write_tower(root: &Path, config: &serde_json::Value, tower: &GlmTower) -> u64 {
        use std::io::Write;
        std::fs::write(
            root.join("config.json"),
            serde_json::to_vec(config).unwrap(),
        )
        .unwrap();
        let mut header = serde_json::Map::new();
        let mut end = 0u64;
        for (name, shape) in tower.tensors() {
            let start = end;
            end += shape.iter().product::<usize>() as u64 * 2;
            header.insert(format!("model.visual.{name}"),
                serde_json::json!({"dtype":"BF16","shape":shape,"data_offsets":[start,end]}));
        }
        let bytes = serde_json::to_vec(&header).unwrap();
        let mut file = File::create(root.join("vision.safetensors")).unwrap();
        file.write_all(&(bytes.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&bytes).unwrap();
        file.set_len(8 + bytes.len() as u64 + end).unwrap();
        let mut map = serde_json::Map::new();
        for name in header.keys() {
            map.insert(name.clone(), serde_json::json!("vision.safetensors"));
        }
        map.insert(
            "model.language_model.layers.0.unread".into(),
            serde_json::json!("missing-text.safetensors"),
        );
        std::fs::write(
            root.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({"weight_map":map})).unwrap(),
        )
        .unwrap();
        end
    }
    #[test]
    fn rejects_unknown_geometry_before_tensor_reads() {
        for (tower, config, most) in [(&GLM_FLASH, config(), 4096), (&GLM54, config54(), 8000)] {
            assert!(validate(tower, &config, most).is_ok());
            for cap in [0, most + 1] { assert!(validate(tower, &config, cap).is_err()); }
        }
        // Neither tower takes the other's checkpoint, whole or in part.
        assert!(validate(&GLM54, &config(), 4096).is_err());
        assert!(validate(&GLM_FLASH, &config54(), 4096).is_err());
        for (name, value) in [("out_hidden_size", serde_json::json!(4096)), ("swiglu_limit", serde_json::json!(10.0)),
            ("swiglu_limit", serde_json::json!("none")), ("rope_parameters", serde_json::json!({"rope_type":"axial","rope_theta":8e6}))] {
            let mut cfg = config54();
            cfg["vision_config"][name] = value;
            assert!(validate(&GLM54, &cfg, 8000).is_err(), "{name}");
        }
        for (name, value) in [
            ("num_heads", serde_json::json!(8)),
            ("patch_size", serde_json::json!(16)),
            ("rms_norm_eps", serde_json::json!(1e-6)),
            ("swiglu_limit", serde_json::json!(0.0)),
        ] {
            let mut cfg = config();
            cfg["vision_config"][name] = value;
            assert!(validate(&GLM_FLASH, &cfg, 4096).is_err(), "{name}");
        }
    }
    #[test]
    #[ignore = "requires an installed official GLM HF snapshot"]
    fn installed_snapshot_is_header_only_and_has_347_tensors() {
        let path = std::env::var("CUTEAFD_GLM_VISION_SNAPSHOT").expect("snapshot path");
        let spec = TowerSpec::from_snapshot(Path::new(&path), 4096).unwrap();
        assert_eq!(spec.reads.len(), 347);
        assert_eq!(spec.native.hidden, 1024);
        assert_eq!(spec.native.output_width, 4096);
        assert_eq!(spec.native.blocks[0].key0_bias, NO_VISION_OFFSET);
        assert_eq!(
            spec.image_family(),
            cuteafd_loader_io::media::ImageFamily::GlmFlash
        );
    }
    #[test]
    fn glm54_tower_loads_from_a_fitq_2_package() {
        use cuteafd_loader_glm54::families::glm54::testing;
        use cuteafd_loader_placement::media::still_tower::StillTowerInventory;
        let dir = tempfile::tempdir().unwrap();
        testing::write(dir.path(), |_| {});
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        assert!(view.fitq2().is_some());
        // The coordinator opens the view, a Spark worker the snapshot.
        for spec in [TowerSpec::from_view(&view, 8000).unwrap(), TowerSpec::from_snapshot(dir.path(), 8000).unwrap()] {
            assert_eq!((spec.reads.len(), spec.native.weight_bytes), (347, 1_312_600_128));
            assert_eq!(spec.reads.iter().map(|read| read.metadata.byte_length).sum::<u64>(), 1_311_815_680);
            // Every read lies where the shard's own header puts the tensor.
            let mut shards = BTreeMap::new();
            for read in &spec.reads {
                let headers = shards.entry(&read.path).or_insert_with(||
                    cuteafd_loader_io::read_safetensors_metadata(&read.path).unwrap());
                let header = headers.iter().find(|meta| meta.name == read.metadata.name).unwrap();
                assert_eq!((header.byte_offset, header.byte_length), (read.metadata.byte_offset, read.metadata.byte_length));
            }
            let processor = cuteafd_loader_io::media::ProcessorConfig::for_family(cuteafd_loader_io::media::ImageFamily::Glm54);
            let shake = super::super::worker::image_handshake(&spec, &processor, cuteafd_loader_io::media::EncoderId([0; 32]), [0; 32]);
            assert_eq!((shake.max_patches, shake.max_output_rows, shake.output_width), (32_000, 8_000, 6144));
        }
        let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open_view(&view).unwrap();
        let inventory = StillTowerInventory::from_checkpoint(&checkpoint, 8000).unwrap();
        assert_eq!((inventory.arena.bytes() as u64, inventory.scratch), (1_312_600_128, 955_753_216));
        // A package without one of the tower's tensors is refused by its name.
        let dir = tempfile::tempdir().unwrap();
        testing::write(dir.path(), |manifest| {
            manifest["tensors"].as_object_mut().unwrap().remove("model.visual.merger.proj.weight").unwrap();
        });
        let path = dir.path().join("model.safetensors.index.json");
        let mut index: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        index["weight_map"].as_object_mut().unwrap().remove("model.visual.merger.proj.weight").unwrap();
        std::fs::write(&path, index.to_string()).unwrap();
        let error = TowerSpec::from_snapshot(dir.path(), 8000).unwrap_err().to_string();
        assert!(error.contains("model.visual.merger.proj.weight"), "{error}");
    }
    #[test]
    fn glm54_tower_is_flash_with_a_wider_unclamped_merger() {
        let (dir, flash_dir) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let bytes = write_tower(dir.path(), &config54(), &GLM54);
        write_tower(flash_dir.path(), &config(), &GLM_FLASH);
        // The official shard's vision bytes (headers of model-00282-of-00282).
        assert_eq!(bytes, 1_311_815_680);
        let spec = TowerSpec::from_snapshot(dir.path(), 8000).unwrap();
        let flash = TowerSpec::from_snapshot(flash_dir.path(), 4096).unwrap();
        assert_eq!(spec.image_family(), cuteafd_loader_io::media::ImageFamily::Glm54);
        assert_eq!((spec.native.output_width, spec.native.merger_width, spec.native.max_tokens), (6144, 6144, 8000));
        assert_eq!((spec.native.geometry_reserved, flash.native.geometry_reserved), (UNCLAMPED_SWIGLU, 0));
        assert_eq!(spec.reads.len(), 347);
        // The blocks are the same tower: same names, same places in the arena.
        let blocks = |spec: &TowerSpec| spec.reads.iter().filter(|r| !["downsample", "merger."].iter()
            .any(|part| r.metadata.name.contains(part))).map(|r| (r.metadata.name.clone(), r.destination)).collect::<Vec<_>>();
        assert_eq!(blocks(&spec).len(), 339);
        assert_eq!(blocks(&spec), blocks(&flash));
        assert_ne!(spec.encoder_id("revision", 120), flash.encoder_id("revision", 120));
        super::super::constants::assert_original_table(&spec);
        super::super::tests::assert_ctypes_spec(dir.path(), "glm54", &spec);
        super::super::push::tests::assert_vision_plan(dir.path(), &spec);
        // The Spark worker selects the tower from the same checkpoint.
        let view = original_view(dir.path()).unwrap();
        assert_eq!(TowerSpec::from_view(&view, 8000).unwrap().encoder_id("revision", 121), spec.encoder_id("revision", 121));
        assert!(TowerSpec::from_snapshot(dir.path(), 8001).is_err());
        // The planner's inventory is the same arena, tensor by tensor.
        let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open(dir.path()).unwrap();
        let inventory = cuteafd_loader_placement::media::still_tower::StillTowerInventory::from_checkpoint(
            &checkpoint, 8000).unwrap();
        assert_eq!(inventory.arena.bytes() as u64, spec.native.weight_bytes);
        let views: BTreeMap<_, _> = inventory.arena.views().iter().map(|(name, view)| (name.to_string(), view.offset())).collect();
        assert_eq!(views.len(), 348);
        assert_eq!(views["rotary.inv_freq"] as u64, spec.native.inv_freq);
        for read in &spec.reads { assert_eq!(views[&read.metadata.name], read.destination, "{}", read.metadata.name); }
    }
    #[test]
    fn fitq2_vision_resident_bytes_match_the_physical_tower_reads() -> anyhow::Result<()> {
        use cuteafd_loader_glm5_flash::plan::families::glm5_flash::{
            glm_flash_vision_resident_weights, glm_flash_vision_tensors,
        };
        use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView, CoreView};
        let dir = tempfile::tempdir()?;
        let tower = glm_flash_vision_tensors().into_iter()
            .map(|(name, shape)| (format!("model.visual.{name}"), shape)).collect::<Vec<_>>();
        let exacts = tower.iter().map(|(name, shape)| (name.as_str(), "BF16", shape.clone(), -1, "native", 0))
            .collect::<Vec<_>>();
        cuteafd_loader_io::formats::fitq2::fixture::generate_sparse_checkpoint(
            dir.path(), 1, 2, None, &[], &[], &exacts);
        let path = dir.path().join("config.json");
        let generated: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        let mut cfg = config();
        cfg["quantization_config"] = generated["quantization_config"].clone();
        std::fs::write(path, serde_json::to_vec(&cfg)?)?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let checkpoint = Checkpoint::open_metadata_view(&view)?;
        let planned = glm_flash_vision_resident_weights(&checkpoint).map_err(anyhow::Error::msg)?;
        let spec = TowerSpec::glm_flash_view(&view, 4096)?;
        assert_eq!(spec.native.weight_bytes, planned);
        assert_eq!(spec.reads.len(), tower.len());
        let manifest = view.fitq2().unwrap();
        for (name, _) in tower {
            let record = &manifest.records[&name];
            let data = &record.parts["data"];
            let read = spec.reads.iter().find(|r| r.metadata.name == data.name).unwrap();
            assert_eq!(read.path, dir.path().join(&record.shard));
            assert_eq!(read.metadata.byte_offset, data.byte_offset);
        }
        Ok(())
    }
    #[test]
    fn header_plan_fuses_gate_up_and_does_not_open_text_shards() {
        let dir = tempfile::tempdir().unwrap();
        let end = write_tower(dir.path(), &config(), &GLM_FLASH);
        let spec = TowerSpec::from_snapshot(dir.path(), 4096).unwrap();
        assert_eq!(
            spec.image_family(),
            cuteafd_loader_io::media::ImageFamily::GlmFlash
        );
        super::super::constants::assert_original_table(&spec);
        super::super::tests::assert_ctypes_spec(dir.path(), "glm5_flash", &spec);
        super::super::push::tests::assert_vision_plan(dir.path(), &spec);
        assert_eq!(spec.reads.len(), 347);
        assert_eq!(spec.native.reserved, 3);
        for i in 0..24 {
            let read = |suffix| {
                spec.reads
                    .iter()
                    .find(|r| r.metadata.name == format!("model.visual.blocks.{i}.mlp.{suffix}"))
                    .unwrap()
            };
            let gate = read("gate_proj.weight");
            let up = read("up_proj.weight");
            assert_eq!(
                up.destination,
                gate.destination + gate.metadata.byte_length as usize
            );
            assert_eq!(spec.native.blocks[i].gate_up, gate.destination as u64);
        }
        assert!(spec.native.weight_bytes > end);
        use cuteafd_loader_placement::{plan::checkpoint::CoreView, plan::checkpoint::CheckpointView};
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        std::fs::write(dir.path().join("config.json"), b"invalid unselected config").unwrap();
        std::fs::write(dir.path().join("model.safetensors.index.json"), b"invalid unselected index").unwrap();
        let compact = TowerSpec::glm_flash_view(&view, 4096).unwrap();
        assert_eq!(compact.reads.len(), spec.reads.len());
        assert_eq!(compact.native.weight_bytes, spec.native.weight_bytes);
        let worker = TowerSpec::from_view(&view, 4096).unwrap();
        assert_eq!(worker.reads.len(), compact.reads.len());
        assert_eq!(worker.native.weight_bytes, compact.native.weight_bytes);
        assert_eq!(worker.encoder_id("selected", 121), compact.encoder_id("selected", 121));

    }

    #[test]
    fn glm54_fq6_vision_loads_on_rtx_and_spark_and_matches_mount_vs_push() -> anyhow::Result<()> {
        use crate::shared::experts::rtx::dense::{Job, RankLayout, Rect};
        use crate::shared::vision::push::Contribution;
        use cuteafd_loader_glm54::families::glm54::{testing, GlmLoopConfig};
        use cuteafd_loader_io::formats::fitq2::{
            fixture::{linear_record, signs_record, write_package, PartSpec},
            Bf16Rows, Forms, Manifest, INDEX, MANIFEST,
        };
        use cuteafd_loader_placement::media::still_tower::StillTowerInventory;
        use std::os::unix::fs::FileExt;

        // 1. Full 347-tensor stock `#37900` GLM-5.4 package (`--vision fq6` + 1 recon_guard exact matrix).
        let dir = tempfile::tempdir()?;
        let full = GlmLoopConfig::from_hf(&testing::config())?;
        testing::write_stock_fitq2(
            &full,
            dir.path(),
            |name| name == "model.visual.blocks.0.attn.proj.weight",
            |_| "fq6",
            testing::expert_code,
            false,
            |_| {},
        );
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let from_view = TowerSpec::from_view(&view, 8000)?;
        let from_snap = TowerSpec::from_snapshot(dir.path(), 8000)?;
        assert_eq!(from_view.encoder_id("rev-37900", 121), from_snap.encoder_id("rev-37900", 121));
        assert_eq!((from_view.reads.len(), from_view.native.weight_bytes), (347, 1_312_600_128));
        let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open_view(&view)?;
        let inventory = StillTowerInventory::from_checkpoint(&checkpoint, 8000)?;
        assert_eq!((inventory.arena.bytes() as u64, inventory.scratch), (1_312_600_128, 955_753_216));
        assert!(inventory.decoded_host_bytes > 0);
        assert_eq!(from_view.decoded_host_bytes(false) as u64, inventory.decoded_host_bytes);
        assert!(from_view.decoded_host_bytes(true) > 0);
        let push_staging = from_view.push_host_staging()?;
        assert!(push_staging.table_bytes >= from_view.decoded_host_bytes(true));
        let contrib = Contribution::prepare(0, Some((&from_view, 4096)), None, None, None)?;
        let records = contrib.records();
        // 123 decoded fq6 matrices produce FitqVision steps; exact 2D/4D/5D produce direct operands.
        assert!(records.steps.iter().any(|s| matches!(s.jobs.first(), Some(Job::FitqVision { .. }))));
        assert_eq!(RankLayout::new(records.operands, records.steps, 0)?.host_staging, push_staging);

        // Negative control: wrong rot_out or missing sign on a vision matrix fails closed.
        let bad_dir = tempfile::tempdir()?;
        testing::write_stock_fitq2(&full, bad_dir.path(), |_| false, |_| "fq6", testing::expert_code, false, |m| {
            m["tensors"]["model.visual.merger.down_proj.weight"]["rot_out"] = serde_json::json!(64);
        });
        assert!(CheckpointView::select(bad_dir.path(), CoreView::Original).is_err()
            || TowerSpec::from_snapshot(bad_dir.path(), 8000).is_err());

        // 2. Real byte-for-byte mount (`stream_weights`) vs push (`Contribution::prepare` + `Step::decode_vision`)
        //    vs `Bf16Rows` parity on GLM-5.4's widest 10240-wide merger dimensions (multi-window `rot_in=128, rot_out=1`).
        let mini = tempfile::tempdir()?;
        const DOWN_NAME: &str = "model.visual.merger.down_proj.weight";
        let down_name = DOWN_NAME;
        let exact_name = "model.visual.blocks.0.attn.proj.weight";
        let (rows, cols) = (256usize, 10_240usize); // wide 10240-col merger width; exceeds Ling's 4608 bound
        let sign_name = "VISION.in.model.visual.merger.down_proj";
        let exact_bytes: Vec<u8> = (0..128 * 128u16)
            .flat_map(|i| (0x3f00u16.wrapping_add(i % 127)).to_le_bytes())
            .collect();
        let (mut down_rec, down_parts) = linear_record("fq6", [rows, cols], [128, 1], sign_name, 42);
        down_rec["role"] = serde_json::json!("vision");
        write_package(
            mini.path(),
            config54(),
            vec![
                (sign_name, -1, signs_record(cols, 128, 7)),
                (down_name, -1, (down_rec, down_parts)),
                (
                    exact_name,
                    -1,
                    (
                        serde_json::json!({"kind":"exact","dtype":"BF16","role":"vision","shape":[128, 128]}),
                        vec![PartSpec("data", "BF16", vec![128, 128], exact_bytes.clone())],
                    ),
                ),
            ],
            |_| {},
        );
        let forms = Forms {
            decoded: &[DOWN_NAME],
            ..Default::default()
        };
        let manifest = Manifest::read(
            mini.path(),
            forms,
            &std::fs::read(mini.path().join(MANIFEST))?,
            &std::fs::read(mini.path().join(INDEX))?,
            None,
        )?;
        let (source, catalog) = super::super::ling_fitq::Sources::open_from_manifest(
            mini.path(),
            &manifest,
            10_240,
            |n| n.starts_with("model.visual."),
            |n| GLM54.is_decoded_matrix(n),
            |n| GLM54.is_decoded_matrix(n).then_some(128),
        )?;
        let mut expected = Vec::new();
        let mut reads = Vec::new();
        for (name, (path, metadata)) in catalog {
            let bytes = if name == exact_name {
                exact_bytes.clone()
            } else {
                let reader = Bf16Rows::open(mini.path(), &manifest, &name)?;
                let mut out = vec![0u8; rows * cols * 2];
                reader.read_into(0..rows, &mut out)?;
                out
            };
            reads.push(TensorRead { path, metadata, destination: expected.len(), transform: ReadTransform::Direct });
            expected.extend(bytes);
        }
        let mut spec = TowerSpec::from_parts(VisionSpec { weight_bytes: expected.len() as u64, ..Default::default() }, reads)?;
        spec.ling_fitq = Some(Arc::new(source));
        // Mount / Spark `stream_weights` path:
        let mut mounted = vec![0xaa; expected.len()];
        spec.stream_weights(1 << 20, |offset, bytes| {
            let start = offset as usize;
            mounted[start..start + bytes.len()].copy_from_slice(bytes);
            Ok(())
        })?;
        anyhow::ensure!(mounted == expected, "mounted GLM-5.4 fq6 vision differs from Bf16Rows");
        // RTX SparkNest push path:
        let address = 4096usize;
        let records = Contribution::prepare(0, Some((&spec, address)), None, None, None)?.records();
        let mut pushed = vec![0x55; expected.len()];
        let read_rect = |rect: &Rect| -> anyhow::Result<Vec<u8>> {
            let f = std::fs::File::open(&rect.path)?;
            let mut bytes = vec![0; rect.bytes()];
            for (r, dst) in rect.rows.clone().zip(bytes.chunks_exact_mut(rect.cols.len())) {
                f.read_exact_at(dst, rect.base + (r * rect.row_bytes + rect.cols.start) as u64)?;
            }
            Ok(bytes)
        };
        for op in &records.operands {
            let start = op.buffer.ptr as usize - address;
            pushed[start..start + op.bytes].copy_from_slice(&read_rect(&op.lands[0].0)?);
        }
        for step in &records.steps {
            let [Job::FitqVision { dst, .. }] = &step.jobs[..] else { anyhow::bail!("unexpected job") };
            let parts = step.rects.iter().map(read_rect).collect::<anyhow::Result<Vec<_>>>()?.concat();
            let out = step.decode_vision(&parts)?;
            let start = dst.ptr as usize - address;
            pushed[start..start + out.len()].copy_from_slice(&out);
        }
        anyhow::ensure!(pushed == mounted, "pushed GLM-5.4 fq6 vision differs from mounted bytes");
        Ok(())
    }

    #[test]
    fn native_fq6_glm54_vision_descriptor_mask_mount_and_push_parity() -> anyhow::Result<()> {
        use crate::shared::vision::push::Contribution;
        use cuteafd_loader_glm54::families::glm54::{testing, GlmLoopConfig};
        use cuteafd_loader_io::formats::fitq2::fixture::{linear_record, signs_record, write_package};
        use cuteafd_loader_io::formats::fitq2::{
            fq6_vision_region_bytes, fq6_vision_suh_offset, fq6_vision_tiles_bytes,
            stage_fq6_tiles_into, unpack_signs_f16_range_into, Forms, Manifest, INDEX, MANIFEST,
        };
        use cuteafd_loader_placement::media::still_tower::StillTowerInventory;

        // 1. Full 347-tensor GLM-5.4 stock package with `native_non128 = true`.
        let dir = tempfile::tempdir()?;
        let full = GlmLoopConfig::from_hf(&testing::config())?;
        testing::write_stock_fitq2(&full, dir.path(), |_| false, |_| "fq6", testing::expert_code, false, |_| {});
        let legacy_view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let native_view = CheckpointView::select_with_native_non128(dir.path(), CoreView::Original, true)?;
        let legacy_spec = TowerSpec::glm54_view(&legacy_view, 8000)?;
        let native_spec = TowerSpec::glm54_view(&native_view, 8000)?;

        assert_eq!(native_spec.native.geometry_reserved, UNCLAMPED_SWIGLU | GLM54_FITQ2_FQ6);
        assert_eq!(native_spec.native.merger_width, 6144);
        // All 124 vision GEMMs set in the 124-bit mask (bits 0..64 in [5], bits 64..124 in [7]).
        assert_eq!(native_spec.native.merger_extra[5], u64::MAX);
        assert_eq!(native_spec.native.merger_extra[7], (1u64 << 60) - 1);
        assert_eq!(native_spec.decoded_host_bytes(false), 0);
        assert_ne!(
            legacy_spec.encoder_id("rev-1405", 120),
            native_spec.encoder_id("rev-1405", 120),
            "encoder_id must distinguish native fq6 from decoded BF16"
        );
        let native_ckpt = cuteafd_loader_placement::plan::Checkpoint::open_view(&native_view)?;
        let inv = StillTowerInventory::from_checkpoint(&native_ckpt, 8000)?;
        assert_eq!(native_spec.native.weight_bytes, inv.arena.bytes() as u64);
        assert_eq!(inv.decoded_host_bytes, 0);

        // 2. Real byte-for-byte mount (`stream_weights`) vs SparkNest push (`Contribution::prepare`)
        //    vs reference packed `[staged tiles || f32 s_row || pad256 || f16 suh || pad256]`
        //    on GLM-5.4's widest 10240-col merger GEMM.
        let mini = tempfile::tempdir()?;
        const DOWN_NAME: &str = "model.visual.merger.down_proj.weight";
        let (rows, cols) = (256usize, 10_240usize);
        let sign_name = "VISION.in.model.visual.merger.down_proj";
        let (sign_rec, sign_parts) = signs_record(cols, 128, 13);
        let (mut down_rec, down_parts) = linear_record("fq6", [rows, cols], [128, 1], sign_name, 77);
        down_rec["role"] = serde_json::json!("vision");
        let raw_streams = down_parts.iter().find(|p| p.0 == "streams").unwrap().3.clone();
        let raw_s_row = down_parts.iter().find(|p| p.0 == "s_row").unwrap().3.clone();
        let raw_sign_bits = sign_parts[0].3.clone();
        write_package(
            mini.path(),
            config54(),
            vec![
                (sign_name, -1, (sign_rec, sign_parts)),
                (DOWN_NAME, -1, (down_rec, down_parts)),
            ],
            |_| {},
        );
        let manifest = Manifest::read(
            mini.path(),
            Forms { native_fq6_vision: true, ..Default::default() },
            &std::fs::read(mini.path().join(MANIFEST))?,
            &std::fs::read(mini.path().join(INDEX))?,
            None,
        )?;
        let (source, catalog) = super::super::ling_fitq::Sources::open_from_manifest(
            mini.path(),
            &manifest,
            10_240,
            |n| n.starts_with("model.visual."),
            |n| GLM54.is_decoded_matrix(n),
            |n| GLM54.is_decoded_matrix(n).then_some(128),
        )?;
        let (path, meta) = catalog.get(DOWN_NAME).unwrap().clone();
        let region = fq6_vision_region_bytes(cols, rows)?;
        let tiles_len = fq6_vision_tiles_bytes(cols, rows)?;
        let suh_off = fq6_vision_suh_offset(cols, rows)?;
        assert_eq!(meta.byte_length as usize, region);

        let mut expected = vec![0u8; region];
        stage_fq6_tiles_into(&raw_streams, &mut expected[..tiles_len])?;
        expected[tiles_len..tiles_len + rows * 4].copy_from_slice(&raw_s_row);
        unpack_signs_f16_range_into(&raw_sign_bits, cols, 0..cols, &mut expected[suh_off..suh_off + cols * 2])?;

        let mut spec = TowerSpec::from_parts(
            VisionSpec { weight_bytes: region as u64, ..Default::default() },
            vec![TensorRead { path, metadata: meta, destination: 0, transform: ReadTransform::Direct }],
        )?;
        spec.ling_fitq = Some(Arc::new(source));

        let mut mounted = vec![0xA5u8; region];
        spec.stream_weights(256 * 1024, |offset, bytes| {
            let start = offset as usize;
            mounted[start..start + bytes.len()].copy_from_slice(bytes);
            Ok(())
        })?;
        assert_eq!(mounted, expected, "mounted GLM-5.4 native fq6 region differs from reference layout");

        // SparkNest push path parity via real DenseArena replay over a 0xA5-initialized buffer.
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1usize << 30)?;
        fixture.immediate_copies(&library)?;
        fixture.quiet_events(&library, true)?;
        let device = crate::shared::memory::device::Device { library: &library, id: 0 };
        let alloc = crate::shared::memory::DeviceAllocation::new(
            &library,
            region,
            crate::shared::memory::TEST,
        )?;
        library.copy_h2d(alloc.buffer, &vec![0xA5u8; region])?;
        let records = Contribution::prepare(
            0,
            Some((&spec, alloc.buffer.ptr as usize)),
            None,
            None,
            None,
        )?
        .records();
        let layout = crate::shared::experts::rtx::dense::RankLayout::new(
            records.operands,
            records.steps,
            0,
        )?
        .with_media(&records.media)?;
        assert_eq!(spec.push_host_staging()?, layout.host_staging);
        crate::shared::experts::rtx::dense::testing::replay(device, layout, mini.path(), 1, 0)?;
        let mut pushed = vec![0x5Au8; region];
        library.copy_d2h_quiescent(&mut pushed, alloc.buffer)?;
        assert_eq!(pushed, expected, "pushed GLM-5.4 native fq6 region differs from reference layout");
        assert_eq!(pushed, mounted, "pushed GLM-5.4 native fq6 region differs from mounted bytes");
        Ok(())
    }

    #[test]
    fn native_fq6_glm54_rejects_rot16_mismatch_and_nonfinite_s_row_on_mount_and_push() -> anyhow::Result<()> {
        use crate::shared::vision::push::Contribution;
        use cuteafd_loader_io::formats::fitq2::fixture::{linear_record, signs_record, write_package};
        use cuteafd_loader_io::formats::fitq2::{
            fq6_vision_region_bytes, Forms, Manifest, INDEX, MANIFEST,
        };

        // 1. Rotation mismatch: GLM-5.4 QKV [3072, 1024] with consistent block-16 signs (`rot_in=16`)
        //    must fail closed at runtime before staging because vision_glm.cuh dispatches r128.
        const QKV_NAME: &str = "model.visual.blocks.0.attn.qkv.weight";
        let bad_rot_dir = tempfile::tempdir()?;
        let (srec, sparts) = signs_record(1024, 16, 19);
        let (mut qkv_rec, qkv_parts) =
            linear_record("fq6", [3072, 1024], [16, 1], "VISION.in.qkv16", 23);
        qkv_rec["role"] = serde_json::json!("vision");
        write_package(
            bad_rot_dir.path(),
            config54(),
            vec![
                ("VISION.in.qkv16", -1, (srec, sparts)),
                (QKV_NAME, -1, (qkv_rec, qkv_parts)),
            ],
            |_| {},
        );
        let bad_rot_manifest = Manifest::read(
            bad_rot_dir.path(),
            Forms { native_fq6_vision: true, ..Default::default() },
            &std::fs::read(bad_rot_dir.path().join(MANIFEST))?,
            &std::fs::read(bad_rot_dir.path().join(INDEX))?,
            None,
        )?;
        let rot_err = super::super::ling_fitq::Sources::open_from_manifest(
            bad_rot_dir.path(),
            &bad_rot_manifest,
            10_240,
            |n| n.starts_with("model.visual."),
            |n| GLM54.is_decoded_matrix(n),
            |n| GLM54.is_decoded_matrix(n).then_some(128),
        )
        .unwrap_err()
        .to_string();
        assert!(
            rot_err.contains(QKV_NAME) && rot_err.contains("rot_in=128") && rot_err.contains("rot_in=16"),
            "GLM-5.4 must reject rot_in=16 vision GEMM, got: {rot_err}"
        );

        // 2. Non-finite s_row rejection (NaN, +Inf, -Inf) on BOTH mount and push.
        const DOWN_NAME: &str = "model.visual.merger.down_proj.weight";
        let (rows, cols) = (256usize, 10_240usize);
        let region = fq6_vision_region_bytes(cols, rows)?;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1usize << 30)?;
        fixture.immediate_copies(&library)?;
        fixture.quiet_events(&library, true)?;
        let device = crate::shared::memory::device::Device { library: &library, id: 0 };

        for (label, bad_scale) in [
            ("NaN", f32::NAN),
            ("+Inf", f32::INFINITY),
            ("-Inf", f32::NEG_INFINITY),
        ] {
            let dir = tempfile::tempdir()?;
            let sign_name = "VISION.in.model.visual.merger.down_proj";
            let (sign_rec, sign_parts) = signs_record(cols, 128, 13);
            let (mut down_rec, mut down_parts) =
                linear_record("fq6", [rows, cols], [128, 1], sign_name, 77);
            down_rec["role"] = serde_json::json!("vision");
            let s_row_part = down_parts.iter_mut().find(|p| p.0 == "s_row").unwrap();
            s_row_part.3[16..20].copy_from_slice(&bad_scale.to_le_bytes());
            write_package(
                dir.path(),
                config54(),
                vec![
                    (sign_name, -1, (sign_rec, sign_parts)),
                    (DOWN_NAME, -1, (down_rec, down_parts)),
                ],
                |_| {},
            );
            let manifest = Manifest::read(
                dir.path(),
                Forms { native_fq6_vision: true, ..Default::default() },
                &std::fs::read(dir.path().join(MANIFEST))?,
                &std::fs::read(dir.path().join(INDEX))?,
                None,
            )?;
            let (source, catalog) = super::super::ling_fitq::Sources::open_from_manifest(
                dir.path(),
                &manifest,
                10_240,
                |n| n.starts_with("model.visual."),
                |n| GLM54.is_decoded_matrix(n),
                |n| GLM54.is_decoded_matrix(n).then_some(128),
            )?;
            let (path, meta) = catalog.get(DOWN_NAME).unwrap().clone();
            let mut spec = TowerSpec::from_parts(
                VisionSpec { weight_bytes: region as u64, ..Default::default() },
                vec![TensorRead { path, metadata: meta, destination: 0, transform: ReadTransform::Direct }],
            )?;
            spec.ling_fitq = Some(Arc::new(source));

            let mount_err = spec
                .stream_weights(256 * 1024, |_, _| Ok(()))
                .unwrap_err()
                .to_string();
            assert!(
                mount_err.contains("non-finite"),
                "GLM-5.4 mount must reject {label} s_row, got: {mount_err}"
            );

            let alloc = crate::shared::memory::DeviceAllocation::new(
                &library,
                region,
                crate::shared::memory::TEST,
            )?;
            let records = Contribution::prepare(
                0,
                Some((&spec, alloc.buffer.ptr as usize)),
                None,
                None,
                None,
            )?
            .records();
            let layout = crate::shared::experts::rtx::dense::RankLayout::new(
                records.operands,
                records.steps,
                0,
            )?
            .with_media(&records.media)?;
            let push_err = format!(
                "{:#}",
                crate::shared::experts::rtx::dense::testing::replay(
                    device,
                    layout,
                    dir.path(),
                    1,
                    0,
                )
                .unwrap_err()
            );
            assert!(
                push_err.contains("non-finite"),
                "GLM-5.4 push must reject {label} s_row, got: {push_err}"
            );
        }
        Ok(())
    }
}
