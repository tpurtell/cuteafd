//! The officially bundled GLM 5.3 Flash tower; header-only until admission.
use super::{ReadTransform,axial_frequency, ConstantRegion, Result, TensorRead, TowerSpec, VisionError};
use cuteafd_core::DType;
use cuteafd_ffi::vision::{VisionBlock, VisionSpec, NO_VISION_OFFSET};
use std::{
    path::Path,
};

fn validate(config: &serde_json::Value, max_tokens: usize) -> Result<()> {
    let v = &config["vision_config"];
    for (name, expected) in [
        ("depth", 24),
        ("hidden_size", 1024),
        ("intermediate_size", 4096),
        ("num_heads", 16),
        ("out_hidden_size", 4096),
        ("patch_size", 14),
        ("temporal_patch_size", 2),
        ("spatial_merge_size", 2),
        ("projection_intermediate_size", 10240),
        ("in_channels", 3),
    ] {
        if v[name].as_u64() != Some(expected) {
            return Err(VisionError::Unsupported(format!(
                "vision_config.{name}={}; need {expected}; add a GLM tower kernel",
                v[name]
            )));
        }
    }
    if config["model_type"] != "glm5_next"
        || config["text_config"]["hidden_size"] != 4096
        || v["attention_bias"] != true
        || v["hidden_act"] != "silu"
        || v["rms_norm_eps"].as_f64() != Some(1e-5)
        || v["swiglu_limit"].as_f64() != Some(10.0)
        || max_tokens == 0
        || max_tokens > 4096
    {
        return Err(VisionError::Unsupported(
            "GLM Flash vision/LM geometry or image capacity".into(),
        ));
    }
    if let Some(rope) = v.get("rope_parameters") {
        if rope["rope_type"] != "axial" || rope["rope_theta"].as_f64() != Some(10000.0) {
            return Err(VisionError::Unsupported(
                "GLM tower needs axial RoPE theta=10000".into(),
            ));
        }
    }
    Ok(())
}

impl TowerSpec {
    pub fn glm_flash(snapshot: &Path, max_tokens: usize) -> Result<Self> {
        let view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(snapshot,
            cuteafd_loader_placement::plan::checkpoint::CoreView::Original)
            .map_err(|error| VisionError::Unsupported(error.to_string()))?;
        Self::glm_flash_view(&view, max_tokens)
    }

    pub fn glm_flash_view(view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView, max_tokens: usize) -> Result<Self> {
        let config = view.config().map_err(|error| VisionError::Unsupported(error.to_string()))?;
        validate(&config, max_tokens)?;
        let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open_view_for_role(view, "GLM Flash vision",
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
            output_width: 4096,
            hidden: 1024,
            depth: 24,
            heads: 16,
            kv_heads: 16,
            head_dim: 64,
            intermediate: 4096,
            patch_size: 14,
            merger_width: 4096,
            norm_eps: 1e-5,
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
        native.merger_extra[0] = put("downsample.weight", &[4096, 1024, 2, 2], false, true)?;
        native.merger_extra[1] = put("downsample.bias", &[4096], true, true)?;
        native.merger_extra[2] = put("merger.proj.weight", &[4096, 4096], false, true)?;
        native.merger_extra[3] = put("merger.post_projection_norm.weight", &[4096], true, true)?;
        native.merger_norm_bias = put("merger.post_projection_norm.bias", &[4096], true, true)?;
        native.merger_extra[4] = put("merger.gate_proj.weight", &[10240, 4096], false, true)?;
        put("merger.up_proj.weight", &[10240, 4096], false, false)?;
        native.merger_extra[6] = put("merger.down_proj.weight", &[4096, 10240], false, true)?;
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
    use std::fs::File;
    fn config() -> serde_json::Value {
        let mut config = cuteafd_loader_placement::plan::testing::glm5_flash_config(2);
        config["vision_config"] = serde_json::json!({
            "depth":24,"hidden_size":1024,"intermediate_size":4096,"num_heads":16,
            "out_hidden_size":4096,"patch_size":14,"temporal_patch_size":2,"spatial_merge_size":2,
            "projection_intermediate_size":10240,"in_channels":3,"attention_bias":true,
            "hidden_act":"silu","rms_norm_eps":1e-5,"swiglu_limit":10.0});
        config
    }
    #[test]
    fn rejects_unknown_geometry_before_tensor_reads() {
        assert!(validate(&config(), 4096).is_ok());
        for cap in [0, 4097] {
            assert!(validate(&config(), cap).is_err());
        }
        for (name, value) in [
            ("num_heads", serde_json::json!(8)),
            ("patch_size", serde_json::json!(16)),
            ("rms_norm_eps", serde_json::json!(1e-6)),
            ("swiglu_limit", serde_json::json!(0.0)),
        ] {
            let mut cfg = config();
            cfg["vision_config"][name] = value;
            assert!(validate(&cfg, 4096).is_err(), "{name}");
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
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&config()).unwrap(),
        )
        .unwrap();
        let mut header = serde_json::Map::new();
        let mut end = 0u64;
        let mut add = |name: String, shape: Vec<usize>| {
            let start = end;
            end += shape.iter().product::<usize>() as u64 * 2;
            header.insert(
                format!("model.visual.{name}"),
                serde_json::json!({"dtype":"BF16","shape":shape,"data_offsets":[start,end]}),
            );
        };
        add("patch_embed.proj.weight".into(), vec![1024, 3, 2, 14, 14]);
        add("patch_embed.proj.bias".into(), vec![1024]);
        for i in 0..24 {
            for (name, shape) in [
                ("attn.qkv.weight", vec![3072, 1024]),
                ("attn.qkv.bias", vec![3072]),
                ("attn.proj.weight", vec![1024, 1024]),
                ("attn.proj.bias", vec![1024]),
                ("attn.q_norm.weight", vec![64]),
                ("attn.k_norm.weight", vec![64]),
                ("norm1.weight", vec![1024]),
                ("norm2.weight", vec![1024]),
                ("mlp.gate_proj.weight", vec![4096, 1024]),
                ("mlp.up_proj.weight", vec![4096, 1024]),
                ("mlp.gate_proj.bias", vec![4096]),
                ("mlp.up_proj.bias", vec![4096]),
                ("mlp.down_proj.weight", vec![1024, 4096]),
                ("mlp.down_proj.bias", vec![1024]),
            ] {
                add(format!("blocks.{i}.{name}"), shape);
            }
        }
        for (name, shape) in [
            ("post_layernorm.weight", vec![1024]),
            ("downsample.weight", vec![4096, 1024, 2, 2]),
            ("downsample.bias", vec![4096]),
            ("merger.proj.weight", vec![4096, 4096]),
            ("merger.post_projection_norm.weight", vec![4096]),
            ("merger.post_projection_norm.bias", vec![4096]),
            ("merger.gate_proj.weight", vec![10240, 4096]),
            ("merger.up_proj.weight", vec![10240, 4096]),
            ("merger.down_proj.weight", vec![4096, 10240]),
        ] {
            add(name.into(), shape);
        }
        let bytes = serde_json::to_vec(&header).unwrap();
        let mut file = File::create(dir.path().join("vision.safetensors")).unwrap();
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
            dir.path().join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({"weight_map":map})).unwrap(),
        )
        .unwrap();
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
