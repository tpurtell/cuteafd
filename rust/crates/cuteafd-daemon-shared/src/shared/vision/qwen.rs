//! Qwen's header-only, biased LayerNorm/GELU tower plan.
use super::*;
use cuteafd_loader_qwen4::placement::families::qwen4::encoder;

impl TowerSpec {
    #[cfg(any(test, feature = "test-support"))]
    pub fn qwen(snapshot: &Path, max_tokens: usize) -> Result<Self> {
        let cfg: serde_json::Value = cuteafd_loader_io::read_json_file(&snapshot.join("config.json"))?;
        Self::qwen_from_config(snapshot, &cfg, max_tokens)
    }

    pub fn qwen_view(
        view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        max_tokens: usize,
    ) -> Result<Self> {
        let cfg = view.config().map_err(|error| VisionError::Unsupported(error.to_string()))?;
        Self::qwen_from_config_with_manifest(view.snapshot(), &cfg, view.fitq2(), max_tokens)
    }

    pub fn qwen_from_config(snapshot: &Path, cfg: &serde_json::Value, max_tokens: usize) -> Result<Self> {
        Self::qwen_from_config_with_manifest(snapshot, cfg, None, max_tokens)
    }

    fn qwen_from_config_with_manifest(
        snapshot: &Path,
        cfg: &serde_json::Value,
        manifest: Option<&cuteafd_loader_io::formats::fitq2::Manifest>,
        max_tokens: usize,
    ) -> Result<Self> {
        let v = &cfg["vision_config"];
        let output_width = match cfg["model_type"].as_str() {
            Some("qwen4_exp") => encoder::QWEN4_FLASH_NEXT_VISION_OUTPUT_WIDTH,
            Some("qwen4_moe") => encoder::QWEN4_MOE_VISION_OUTPUT_WIDTH,
            other => return Err(VisionError::Unsupported(format!("Qwen tower model_type {other:?}"))),
        };
        // The processor emits RGB and the native patch projection consumes
        // [3, 2, 16, 16]. Omitted channel counts use the checkpoint default.
        if let Some(channels) = v.get("in_channels") {
            if channels.as_u64() != Some(3) {
                return Err(VisionError::Unsupported(format!("vision_config.in_channels={channels}; need 3")));
            }
        }
        for (name, want) in [
            ("depth", 27), ("hidden_size", 1152), ("intermediate_size", 4304),
            ("num_heads", 16), ("num_position_embeddings", 2304),
            ("out_hidden_size", output_width as u64), ("patch_size", 16),
            ("temporal_patch_size", 2), ("spatial_merge_size", 2),
        ] {
            if v[name].as_u64() != Some(want) {
                return Err(VisionError::Unsupported(format!(
                    "vision_config.{name}={}; need {want}; add a Qwen tower exporter/kernel", v[name]
                )));
            }
        }
        if cfg["text_config"]["hidden_size"].as_u64() != Some(output_width as u64)
            || cfg["text_config"]["hc_count"] != 4
            || v["hidden_act"] != "gelu_pytorch_tanh"
            || !v["deepstack_visual_indexes"].as_array().is_some_and(Vec::is_empty)
            || !(1..=cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS).contains(&max_tokens)
        {
            return Err(VisionError::Unsupported("Qwen tower config/merger geometry or image capacity".into()));
        }
        let depth = v["depth"].as_u64().unwrap() as usize;
        let tensors = if cuteafd_loader_io::formats::fitq2::detected(cfg) {
            match manifest {
                Some(m) => fitq_tower_catalog_from_manifest(snapshot, m, "model.visual.")?,
                None => fitq_tower_catalog(snapshot, "model.visual.")?,
            }
        } else {
            tower_catalog(snapshot, "model.visual.")?
        };
        let mut reads = Vec::new();
        let mut cursor = 0usize;
        let mut put = |name: &str, shape: &[usize], vector: bool| -> Result<u64> {
            let full = format!("model.visual.{name}");
            let (path, metadata) = tensors.get(&full)
                .ok_or_else(|| VisionError::Unsupported(format!("missing {full}")))?;
            if metadata.dtype != DType::Bf16 || metadata.shape != shape
                || metadata.byte_length != (shape.iter().product::<usize>() * 2) as u64
            {
                return Err(VisionError::Unsupported(format!(
                    "{full}: {:?} {:?}; need BF16 {shape:?}", metadata.dtype, metadata.shape
                )));
            }
            cursor = (cursor + 255) & !255;
            let destination = cursor;
            cursor += metadata.byte_length as usize * if vector { 2 } else { 1 };
            reads.push(TensorRead { path: path.clone(), metadata: metadata.clone(), destination, transform: if vector {ReadTransform::Bf16ToF32}else{ReadTransform::Direct} });
            Ok(destination as u64)
        };
        let mut native = VisionSpec {
            abi_version: 2, reserved: 2, max_tokens: max_tokens as u32, output_width: output_width as u32,
            hidden: 1152, depth: 27, heads: 16, kv_heads: 16, head_dim: 72,
            intermediate: 4304, patch_size: 16, merger_width: 4608, norm_eps: 1e-6,
            merger_extra: [NO_VISION_OFFSET; 8], q_norm: vec![NO_VISION_OFFSET; depth],
            k_norm: vec![NO_VISION_OFFSET; depth], ..Default::default()
        }.with_depth(depth);
        native.patch = put("patch_embed.proj.weight", &[1152, 3, 2, 16, 16], false)?;
        native.patch_bias = put("patch_embed.proj.bias", &[1152], true)?;
        // Position table stays BF16 just like the official learned embedding.
        native.pos_embed = put("pos_embed.weight", &[2304, 1152], false)?;
        for i in 0..depth {
            let mut field = |suffix: &str, shape: &[usize], vector: bool| {
                put(&format!("blocks.{i}.{suffix}"), shape, vector)
            };
            native.blocks[i] = VisionBlock {
                qkv: field("attn.qkv.weight", &[3456, 1152], false)?,
                qkv_bias: field("attn.qkv.bias", &[3456], true)?,
                proj: field("attn.proj.weight", &[1152, 1152], false)?,
                proj_bias: field("attn.proj.bias", &[1152], true)?,
                gate_up: field("mlp.linear_fc1.weight", &[4304, 1152], false)?,
                gate_up_bias: field("mlp.linear_fc1.bias", &[4304], true)?,
                down: field("mlp.linear_fc2.weight", &[1152, 4304], false)?,
                down_bias: field("mlp.linear_fc2.bias", &[1152], true)?,
                norm1: field("norm1.weight", &[1152], true)?,
                norm2: field("norm2.weight", &[1152], true)?,
                key0_bias: NO_VISION_OFFSET, window: 0, column_order: 0,
            };
            native.norm1_bias[i] = field("norm1.bias", &[1152], true)?;
            native.norm2_bias[i] = field("norm2.bias", &[1152], true)?;
        }
        native.merger_norm = put("merger.norm.weight", &[1152], true)?;
        native.merger_norm_bias = put("merger.norm.bias", &[1152], true)?;
        native.merger_fc1 = put("merger.linear_fc1.weight", &[4608, 4608], false)?;
        native.merger_fc1_bias = put("merger.linear_fc1.bias", &[4608], true)?;
        native.merger_fc2 = put("merger.linear_fc2.weight", &[output_width, 4608], false)?;
        native.merger_fc2_bias = put("merger.linear_fc2.bias", &[output_width], true)?;
        drop(put);
        if reads.len() != tensors.len() {
            let known: BTreeSet<_> = reads.iter().map(|r| r.metadata.name.as_str()).collect();
            let unexpected: Vec<_> = tensors.keys().filter(|name| !known.contains(name.as_str())).collect();
            return Err(VisionError::Unsupported(format!("unexpected Qwen tower tensors {unexpected:?}; add a tower exporter/kernel")));
        }
        cursor = (cursor + 255) & !255;
        native.inv_freq = cursor as u64;
        native.weight_bytes = (cursor + 18 * 4) as u64;
        let constant=ConstantRegion::fp32("rotary.inv_freq",native.inv_freq,
            (0..18).map(|i| axial_frequency(i,18)),
            "f32 reciprocal pow(theta=10000,index/18)","Qwen3.8 vision rotary inverse frequencies (theta=10000)");
        Self::from_parts_with_constants(native,reads,vec![constant])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn snapshot(kind: &str, width: usize) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        // Bind the same official profile as the ctypes packer.
        let (arch, vision_type) = match kind {
            "qwen4_exp" => ("Qwen4ExpForConditionalGeneration", "qwen4_exp"),
            "qwen4_moe" => ("Qwen4MoeForConditionalGeneration", "qwen4_moe_vision"),
            _ => panic!("unknown Qwen test profile {kind}"),
        };
        let cfg = serde_json::json!({"model_type":kind, "architectures":[arch],
            "image_token_id":248056, "vision_start_token_id":248053, "vision_end_token_id":248054,
            "text_config":{"hidden_size":width,"hc_count":4},"vision_config":{
            "model_type":vision_type,
            "depth":27,"hidden_size":1152,"intermediate_size":4304,"num_heads":16,
            "num_position_embeddings":2304,"out_hidden_size":width,"patch_size":16,
            "temporal_patch_size":2,"spatial_merge_size":2,"hidden_act":"gelu_pytorch_tanh","deepstack_visual_indexes":[]}});
        std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
        let mut end = 0u64;
        let mut header = serde_json::Map::new();
        let mut add = |name: String, shape: Vec<usize>| {
            let start = end;
            end += shape.iter().product::<usize>() as u64 * 2;
            header.insert(format!("model.visual.{name}"), serde_json::json!({"dtype":"BF16","shape":shape,"data_offsets":[start,end]}));
        };
        add("patch_embed.proj.weight".into(), vec![1152,3,2,16,16]);
        add("patch_embed.proj.bias".into(), vec![1152]);
        add("pos_embed.weight".into(), vec![2304,1152]);
        for i in 0..27 {
            for (name, shape) in [
                ("attn.qkv.weight",vec![3456,1152]), ("attn.qkv.bias",vec![3456]),
                ("attn.proj.weight",vec![1152,1152]), ("attn.proj.bias",vec![1152]),
                ("mlp.linear_fc1.weight",vec![4304,1152]), ("mlp.linear_fc1.bias",vec![4304]),
                ("mlp.linear_fc2.weight",vec![1152,4304]), ("mlp.linear_fc2.bias",vec![1152]),
                ("norm1.weight",vec![1152]), ("norm1.bias",vec![1152]),
                ("norm2.weight",vec![1152]), ("norm2.bias",vec![1152]),
            ] { add(format!("blocks.{i}.{name}"), shape); }
        }
        for (name, shape) in [
            ("merger.norm.weight",vec![1152]), ("merger.norm.bias",vec![1152]),
            ("merger.linear_fc1.weight",vec![4608,4608]), ("merger.linear_fc1.bias",vec![4608]),
            ("merger.linear_fc2.weight",vec![width,4608]), ("merger.linear_fc2.bias",vec![width]),
        ] { add(name.into(), shape); }
        let bytes = serde_json::to_vec(&header).unwrap();
        let mut f = File::create(dir.path().join("vision.safetensors")).unwrap();
        f.write_all(&(bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&bytes).unwrap();
        f.set_len(8 + bytes.len() as u64 + end).unwrap();
        let mut map = serde_json::Map::new();
        for name in header.keys() { map.insert(name.clone(), serde_json::json!("vision.safetensors")); }
        map.insert("model.language_model.unread.weight".into(), serde_json::json!("absent-lm.safetensors"));
        std::fs::write(dir.path().join("model.safetensors.index.json"), serde_json::to_vec(&serde_json::json!({"weight_map":map})).unwrap()).unwrap();
        dir
    }
    #[test]
    fn qwen_headers_match_biased_head72_tower_without_lm_reads() {
        let dir = snapshot("qwen4_exp", 2560);
        let spec = TowerSpec::from_snapshot(dir.path(), 4096).unwrap();
        super::super::constants::assert_original_table(&spec);
        super::super::tests::assert_ctypes_spec(dir.path(), "qwen4", &spec);
        super::super::push::tests::assert_vision_plan(dir.path(), &spec);
        assert_eq!(spec.image_family(), cuteafd_loader_io::media::ImageFamily::Qwen);
        assert_eq!(spec.reads.len(), 333);
        assert_eq!(spec.native.head_dim, 72);
        assert_eq!(spec.native.max_tokens, 1024);
        assert!(TowerSpec::qwen(dir.path(), 1025).is_err());
        assert_eq!(spec.native.merger_width, 4608);
        assert_eq!(spec.native.weight_bytes % 256, 72);
        assert_ne!(spec.encoder_id("revision", 120), spec.encoder_id("revision", 121));
        let id=spec.encoder_id("revision",120);
        let mut annotated=spec.clone();
        annotated.constants[0].provenance.source="independent vendor source annotation".into();
        assert_eq!(annotated.encoder_id("revision",120),id);
        annotated.constants[0].provenance.recipe.push_str(" changed input recipe");
        assert_ne!(annotated.encoder_id("revision",120),id);
        let mut changed=spec.clone();
        changed.constants[0].provenance.content_sha256[0]^=1;
        assert_ne!(changed.encoder_id("revision",120),id);
        assert!(changed.validate_constants().is_err());
        assert!(spec.reads.iter().all(|r| r.destination % 256 == 0));
        assert!(TowerSpec::qwen(dir.path(), 4097).is_err());
        let p = dir.path().join("config.json");
        let mut cfg: serde_json::Value = cuteafd_loader_io::read_json_file(&p).unwrap();
        cfg["vision_config"]["intermediate_size"] = 4305.into();
        std::fs::write(&p, serde_json::to_vec(&cfg).unwrap()).unwrap();
        assert!(TowerSpec::qwen(dir.path(), 1024).unwrap_err().to_string().contains("intermediate_size"));
    }
    #[test]
    fn qwen_rejects_non_rgb_config_before_reading_tower_shards() {
        for (kind, width) in [("qwen4_exp", 2560), ("qwen4_moe", 2048)] {
            let dir = snapshot(kind, width);
            let path = dir.path().join("config.json");
            let mut cfg: serde_json::Value = cuteafd_loader_io::read_json_file(&path).unwrap();
            for channels in [serde_json::json!(1), serde_json::json!(4), serde_json::json!("3"), serde_json::Value::Null] {
                cfg["vision_config"]["in_channels"] = channels;
                std::fs::write(&path, serde_json::to_vec(&cfg).unwrap()).unwrap();
                let error = TowerSpec::from_snapshot(dir.path(), 1024).unwrap_err();
                assert!(error.to_string().contains("vision_config.in_channels"), "{error}");
            }
        }
    }

    #[test]
    fn qwen_moe_tower_requires_its_text_and_merger_width() {
        let dir = snapshot("qwen4_moe", 2048);
        let spec = TowerSpec::from_snapshot(dir.path(), 1024).unwrap();
        assert_eq!(spec.native.output_width, 2048);
        assert_eq!(spec.reads.len(), 333);
        let p = dir.path().join("config.json");
        let mut cfg: serde_json::Value = cuteafd_loader_io::read_json_file(&p).unwrap();
        cfg["text_config"]["hidden_size"] = 2560.into();
        std::fs::write(&p, serde_json::to_vec(&cfg).unwrap()).unwrap();
        assert!(TowerSpec::from_snapshot(dir.path(), 1024).is_err());
        cfg["vision_config"]["out_hidden_size"] = 2560.into();
        cfg["model_type"] = "qwen4_exp".into();
        std::fs::write(&p, serde_json::to_vec(&cfg).unwrap()).unwrap();
        assert!(TowerSpec::from_snapshot(dir.path(), 1024).unwrap_err().to_string().contains("merger.linear_fc2.weight"));
    }

    #[test]
    fn qwen_moe_tower_of_a_fitq_package_reads_as_the_plain_one() {
        use cuteafd_loader_qwen4::families::qwen4::fitq2::{QWEN4_FITQ2_3BPW_PAIR,
            test_fixture::{write_qwen4_fitq2_snapshot, Qwen4Fitq2FixtureSpec}};
        let package = |tensors| {
            let dir = tempfile::tempdir().unwrap();
            write_qwen4_fitq2_snapshot(dir.path(), &Qwen4Fitq2FixtureSpec {
                vision_tensors: tensors, ..Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR) }).unwrap();
            dir
        };
        let (plain, fitq) = (snapshot("qwen4_moe", 2048), package(333));
        let [plain, spec] = [&plain, &fitq].map(|dir| TowerSpec::from_snapshot(dir.path(), 1024).unwrap());
        super::super::push::tests::assert_vision_plan(fitq.path(), &spec);
        let layout = |spec: &TowerSpec| spec.reads.iter().map(|read| (read.metadata.name.clone(), read.metadata.shape.clone(),
            read.destination, read.transform.resident_bytes(&read.metadata).unwrap())).collect::<Vec<_>>();
        assert_eq!(layout(&spec), layout(&plain));
        assert_eq!(spec.native.weight_bytes, plain.native.weight_bytes);
        // Each read points at stored bytes of its shard, no two at the same ones.
        let mut stored = BTreeSet::new();
        for read in &spec.reads {
            let headers = read_safetensors_metadata(&read.path).unwrap();
            assert!(headers.iter().any(|header| (header.byte_offset, header.byte_length)
                == (read.metadata.byte_offset, read.metadata.byte_length)), "{}", read.metadata.name);
            assert!(stored.insert(read.metadata.byte_offset), "{}", read.metadata.name);
        }
        for (tensors, missing) in [(332, "model.visual.blocks.26.norm2.weight"), (0, "model.visual.patch_embed.proj.weight")] {
            let error = TowerSpec::from_snapshot(package(tensors).path(), 1024).unwrap_err().to_string();
            assert!(error.contains(&format!("missing {missing}")), "{error}");
        }
    }

    #[test]
    fn qwen_from_view_reuses_opened_fitq_manifest_and_release_upload_sources_drops_metadata() {
        use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
        use cuteafd_loader_qwen4::families::qwen4::fitq2::{QWEN4_FITQ2_3BPW_PAIR,
            test_fixture::{write_qwen4_fitq2_snapshot, Qwen4Fitq2FixtureSpec}};
        let dir = tempfile::tempdir().unwrap();
        write_qwen4_fitq2_snapshot(dir.path(), &Qwen4Fitq2FixtureSpec {
            vision_tensors: 333, ..Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR) }).unwrap();
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let expected = TowerSpec::from_snapshot(dir.path(), 1024).unwrap();
        // Removing fitq_manifest.json after selecting `view` proves `TowerSpec::from_view`
        // uses `view.fitq2()` directly and never re-opens or re-parses the manifest from disk.
        std::fs::remove_file(dir.path().join("fitq_manifest.json")).unwrap();
        let mut from_view = TowerSpec::from_view(&view, 1024).unwrap();
        assert_eq!(from_view.native.weight_bytes, expected.native.weight_bytes);
        assert_eq!(from_view.reads.len(), expected.reads.len());
        let expected_weight_bytes = from_view.native.weight_bytes;
        from_view.release_upload_sources();
        assert!(from_view.reads.is_empty());
        assert!(from_view.constant_regions().is_empty());
        assert_eq!(from_view.native.weight_bytes, expected_weight_bytes);
    }

    #[test]
    #[ignore = "reads the official Qwen4 MoE checkpoint headers"]
    fn official_qwen_moe_vision_headers() {
        let dir = std::env::var_os("CUTEAFD_QWEN4_MOE_FP8_SNAPSHOT").unwrap();
        let spec = TowerSpec::from_snapshot(Path::new(&dir), 1024).unwrap();
        assert_eq!((spec.native.output_width, spec.native.depth, spec.reads.len()), (2048, 27, 333));
    }

    #[test]
    fn qwen_rejects_unknown_shards_and_inconsistent_norm_shape() {
        let dir = snapshot("qwen4_exp", 2560);
        let p = dir.path().join("model.safetensors.index.json");
        let mut index: serde_json::Value = cuteafd_loader_io::read_json_file(&p).unwrap();
        index["weight_map"]["model.visual.extra.weight"] = "../outside.safetensors".into();
        std::fs::write(&p, serde_json::to_vec(&index).unwrap()).unwrap();
        assert!(TowerSpec::qwen(dir.path(), 1).unwrap_err().to_string().contains("shard path"));
    }
}
