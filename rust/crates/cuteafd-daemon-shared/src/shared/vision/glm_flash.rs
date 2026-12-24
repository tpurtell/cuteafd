//! The officially bundled GLM 5.3 Flash and GLM-5.4 towers; header-only until admission.
use super::{ReadTransform,axial_frequency, ConstantRegion, Result, TensorRead, TowerSpec, VisionError};
use cuteafd_core::DType;
use cuteafd_ffi::vision::{VisionBlock, VisionSpec, NO_VISION_OFFSET};
use cuteafd_loader_io::media::vision_contracts::glm::{GlmTower, GLM54, GLM_FLASH};
use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
use std::{
    path::Path,
};

/// `geometry_reserved` bit 0 of native tower 3: SwiGLU without a clamp.
const UNCLAMPED_SWIGLU: u32 = 1;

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
        let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open_view_for_role(view, &format!("{} vision", tower.label),
            |name| name.starts_with("model.visual."))
            .map_err(|error| VisionError::Unsupported(error.to_string()))?;
        let tensors = cuteafd_loader_glm5_flash::plan::families::glm5_flash::glm_flash_vision_headers(&checkpoint)
            .map_err(VisionError::Unsupported)?;
        let mut reads = Vec::new();
        let mut cursor = 0usize;
        let mut put = |name: &str, shape: &[usize], vector: bool, align: bool| -> Result<u64> {
            let full = format!("model.visual.{name}");
            let &(shard, metadata) = tensors
                .get(full.as_str())
                .ok_or_else(|| VisionError::Unsupported(format!("missing {full}")))?;
            if metadata.dtype != DType::Bf16
                || metadata.shape != shape
                || metadata.byte_length != (shape.iter().product::<usize>() * 2) as u64
            {
                return Err(VisionError::Unsupported(format!(
                    "{full}: {:?} {:?}; need BF16 {shape:?}",
                    metadata.dtype, metadata.shape
                )));
            }
            if align {
                cursor = (cursor + 255) & !255;
            }
            let destination = cursor;
            cursor += metadata.byte_length as usize * if vector { 2 } else { 1 };
            reads.push(TensorRead {
                path: view.snapshot().join(shard),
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
        Self::from_parts_with_constants(native,reads,vec![constant])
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
        use std::io::Write;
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
        let hf_index = std::fs::read(dir.path().join("model.safetensors.index.json")).unwrap();
        // Native EXLR8 keeps the same tower under dense/, without an HF index.
        std::fs::remove_file(dir.path().join("model.safetensors.index.json")).unwrap();
        std::fs::create_dir(dir.path().join("dense")).unwrap();
        std::fs::create_dir(dir.path().join("experts")).unwrap();
        std::fs::rename(dir.path().join("vision.safetensors"),
            dir.path().join("dense/vision-bf16.safetensors")).unwrap();
        let index = serde_json::to_vec(&serde_json::json!({"__metadata__": {
            "format":"exlr8-v2", "scheme":"exlr8-e4m3-v2"
        }})).unwrap();
        let mut file = File::create(dir.path().join("experts/exlr8-layer-000.index.safetensors")).unwrap();
        file.write_all(&(index.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&index).unwrap();
        let native = TowerSpec::from_snapshot(dir.path(), 4096).unwrap();
        assert_eq!(native.reads.len(), 347);
        assert_eq!(native.native.weight_bytes, spec.native.weight_bytes);
        assert_eq!(native.reads.iter().map(|r| r.metadata.byte_length).sum::<u64>(), 1_127_254_016);
        assert!(native.reads.iter().all(|read|
            read.path == dir.path().join("dense/vision-bf16.safetensors")));
        super::super::push::tests::assert_vision_plan(dir.path(), &native);
        // Restore the HF fixture before testing the selected compact bundle.
        std::fs::rename(dir.path().join("dense/vision-bf16.safetensors"),
            dir.path().join("vision.safetensors")).unwrap();
        std::fs::remove_file(dir.path().join("experts/exlr8-layer-000.index.safetensors")).unwrap();
        std::fs::write(dir.path().join("model.safetensors.index.json"), hf_index).unwrap();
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
}
