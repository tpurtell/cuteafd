//! Family-specific test fixtures for `cuteafd-loader-ergo`.
use serde_json::json;
use std::fs;
use std::path::Path;
pub use cuteafd_loader_plan::plan::testing::*;

/// Complete EXL3-K4-MC multi-view Ergo header snapshot (`original`, `k6-compact`, `k8-compact`, `fp8-compact`).
pub fn write_ergo_mc_snapshot(dir: &Path) {
    cuteafd_loader_placement::plan::testing::header_templates::snapshot(dir, "ergo-exl3-mc-headers-v1", write_ergo_mc_snapshot_uncached);
}


fn write_ergo_mc_snapshot_uncached(dir: &Path) {
    use sha2::{Digest, Sha256};
    use std::collections::BTreeMap;
    fs::create_dir_all(dir).unwrap();
    let cfg = crate::families::ergo::ErgoConfig::from_hf(&ergo_config()).unwrap();
    let core_shapes = crate::families::ergo::core::expected(&cfg);
    let core_stems: BTreeMap<String, Vec<usize>> = core_shapes.clone();
    let mut non_core = ergo_common_and_core_tensors()
        .into_iter()
        .filter(|(name, ..)| {
            let stem = name.strip_suffix(".weight").unwrap_or(name);
            !core_stems.keys().any(|k| k.strip_suffix(".weight").unwrap_or(k) == stem)
        })
        .collect::<Vec<_>>();
    let mut expert_shards: BTreeMap<usize, Vec<Tensor>> = BTreeMap::new();
    let mut expert_projections = Vec::new();
    for layer in 1..64 {
        let mut layer_tensors = Vec::new();
        for expert in 0..256 {
            for (proj, n, k) in [("up_proj", 4096, 8192), ("down_proj", 8192, 4096)] {
                let name = format!("layers.{layer}.feed_forward.experts.{expert}.{proj}");
                layer_tensors.extend(exl3_mul1(&name, n, k, 4));
                expert_projections.push((name, 4, k, n));
            }
        }
        expert_shards.insert(layer, layer_tensors);
    }
    non_core.sort_by(|a, b| a.0.cmp(&b.0));
    let shared_shard = "shared.safetensors";
    write_safetensors(&dir.join(shared_shard), &non_core);
    let mut shared_map: BTreeMap<String, String> = non_core
        .iter()
        .map(|(name, ..)| (name.clone(), shared_shard.into()))
        .collect();
    for (layer, tensors) in &expert_shards {
        let file = format!("experts-{layer:05}.safetensors");
        write_safetensors(&dir.join(&file), tensors);
        for (name, ..) in tensors {
            shared_map.insert(name.clone(), file.clone());
        }
    }
    let mut h = Sha256::new();
    for (name, shard) in &shared_map {
        h.update(format!("{name}\0{shard}\n"));
    }
    let shared_digest = format!("{:x}", h.finalize());

    let mut base_compact = exl3_compact(4);
    base_compact["codebook"] = json!("mul1");
    let mut base_config = ergo_config();
    base_config["quantization_config"] = base_compact.clone();

    let mut variants = Vec::new();
    for (view, bits, suffix) in [
        ("original", 16, ""),
        ("k6-compact", 6, ".k6"),
        ("k8-compact", 8, ".k8"),
    ] {
        let index_name = format!("model{suffix}.safetensors.index.json");
        let config_name = format!("config{suffix}.json");
        let quant_name = format!("quantize_config{suffix}.json");
        let mut core_tensors = Vec::new();
        let mut core_projections = expert_projections.clone();
        for (name, shape) in &core_shapes {
            let stem = name.strip_suffix(".weight").unwrap_or(name);
            if bits == 16 {
                core_tensors.push(t(
                    name,
                    "BF16",
                    &crate::families::ergo::core::checkpoint_shape(stem, [shape[0], shape[1]]),
                ));
            } else {
                core_tensors.extend(exl3_mul1(stem, shape[0], shape[1], bits));
                core_projections.push((stem.to_owned(), bits, shape[1], shape[0]));
            }
        }
        let core_shard = format!("core{suffix}.safetensors");
        write_safetensors(&dir.join(&core_shard), &core_tensors);
        let mut weights = shared_map.clone();
        for (name, ..) in &core_tensors {
            weights.insert(name.clone(), core_shard.clone());
        }
        let mut cfg_val = base_config.clone();
        let mut qcfg = base_compact.clone();
        qcfg["per_module_metadata"] = json!(format!("{quant_name}:tensor_storage"));
        if bits != 16 {
            qcfg["core_bits"] = json!(bits as f64);
            qcfg["head_bits"] = json!(bits as f64);
            qcfg["lm_head"] = json!(true);
        } else {
            qcfg["lm_head"] = json!(false);
        }
        cfg_val["quantization_config"] = qcfg.clone();
        cfg_val["transformers_weights"] = json!(index_name);
        let quant = exl3_manifest(&qcfg, &core_projections);
        let mut hashes = BTreeMap::new();
        for (name, value) in [
            (&config_name, cfg_val),
            (&quant_name, quant),
            (&index_name, json!({"weight_map": weights})),
        ] {
            let bytes = serde_json::to_vec(&value).unwrap();
            hashes.insert(name.clone(), format!("{:x}", Sha256::digest(&bytes)));
            fs::write(dir.join(name), bytes).unwrap();
        }
        let mut core_names: Vec<String> = core_tensors.into_iter().map(|t| t.0).collect();
        core_names.sort();
        let mut vh = Sha256::new();
        vh.update(format!("cuteafd-mc-view-v1\0{view}\0{shared_digest}\0"));
        for (name, digest) in &hashes {
            vh.update(format!("{name}\0{digest}\n"));
        }
        variants.push(json!({
            "name": view,
            "index": index_name,
            "config": config_name,
            "quantize": quant_name,
            "core_bits": bits,
            "core_tensors": core_names,
            "metadata_sha256": hashes,
            "fingerprint": format!("{:x}", vh.finalize()),
        }));
    }
    fs::write(
        dir.join("cuteafd-mc.json"),
        json!({
            "schema": "cuteafd-mc-v1",
            "source": {"repo": "test/ergo-mc", "revision": "0123456789012345678901234567890123456789"},
            "original_core_dtype": "BF16",
            "shared_inventory_sha256": shared_digest,
            "variants": variants,
        })
        .to_string(),
    )
    .unwrap();
}

/// Declare a `reply_ref` sidecar entry (#573) in an Ergo MC snapshot's manifest, bound to
/// its own source and covering every routed layer, on a snapshot published as the Hub publishes
/// it: `dir` must be `<repo>/snapshots/<revision>`, and its expert shards become links into
/// `<repo>/blobs`. The sidecar has its real header and length, but a hole for its payload.
pub fn add_ergo_reply_ref(dir: &Path) {
    write_ergo_reply_ref(dir, &(1..64).collect::<Vec<_>>(), false);
}

/// [`add_ergo_reply_ref`] for `layers`, with the real payload (one constant mean, every expert
/// well above `min_rows`) and its sha256.
pub fn publish_ergo_reply_ref(dir: &Path, layers: &[usize]) {
    write_ergo_reply_ref(dir, layers, true);
}

fn write_ergo_reply_ref(dir: &Path, layers: &[usize], payload: bool) {
    use cuteafd_loader_placement::plan::checkpoint::mc::{REPLY_REF_FILE, REPLY_REF_METHOD, REPLY_REF_SCHEMA};
    use sha2::{Digest, Sha256};
    let path = dir.join("cuteafd-mc.json");
    let mut manifest: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    manifest["reply_ref"] = json!({
        "schema": REPLY_REF_SCHEMA, "file": REPLY_REF_FILE, "sha256": "d".repeat(64),
        "source": manifest["source"].clone(),
        "layers": layers, "experts": 256, "intermediate": 4096, "dtype": "F32", "min_rows": 8,
        "calibration": {
            "dataset": {"repo_id": "test/calibration", "revision": "e".repeat(40), "sha256sums_sha256": "b".repeat(64)},
            "tokens": 1_000_000u64, "method": REPLY_REF_METHOD, "producer": {"commit": "f".repeat(40)},
        },
    });
    if payload {
        // As the published package declares it; the derived table's digest names the codebook.
        manifest["exl3_codebook"] = json!({"name": "mul1", "multiplier": 0x83DC_D12Du64});
    }
    let entry = &mut manifest["reply_ref"];
    let (experts, intermediate) = (256usize, 4096usize);
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".into(), json!({"schema": entry["schema"],
        "source_repo": entry["source"]["repo"], "source_revision": entry["source"]["revision"]}));
    let (mean, rows) = (experts * intermediate * 4, experts * 4);
    for (index, &layer) in layers.iter().enumerate() {
        let (mean_name, rows_name) = cuteafd_loader_placement::plan::checkpoint::mc::ReplyRef::tensor_names(layer);
        let at = index * (mean + rows);
        header.insert(mean_name, json!({"dtype": "F32", "shape": [experts, intermediate], "data_offsets": [at, at + mean]}));
        header.insert(rows_name, json!({"dtype": "I32", "shape": [experts], "data_offsets": [at + mean, at + mean + rows]}));
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    let length = bytes.len() + layers.len() * (mean + rows);
    if payload {
        for _ in layers {
            bytes.extend(1e-3f32.to_le_bytes().repeat(experts * intermediate));
            bytes.extend(100i32.to_le_bytes().repeat(experts));
        }
        entry["sha256"] = json!(format!("{:x}", Sha256::digest(&bytes)));
    }
    let file = dir.join(REPLY_REF_FILE);
    fs::write(&file, &bytes).unwrap();
    fs::OpenOptions::new().write(true).open(&file).unwrap().set_len(length as u64).unwrap();
    fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();

    let blobs = dir.parent().and_then(Path::parent).unwrap().join("blobs");
    fs::create_dir_all(&blobs).unwrap();
    for &layer in layers {
        let name = format!("experts-{layer:05}.safetensors");
        let id = format!("{:x}", Sha256::digest(name.as_bytes()));
        fs::rename(dir.join(&name), blobs.join(&id)).unwrap();
        std::os::unix::fs::symlink(Path::new("../../blobs").join(&id), dir.join(&name)).unwrap();
    }
}

