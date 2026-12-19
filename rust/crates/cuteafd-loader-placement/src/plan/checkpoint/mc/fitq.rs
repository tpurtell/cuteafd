//! Inspect an extended FITQ compact view without making it a runtime CoreView.
//! Metadata discovery and physical preflight are separate operations.
use crate::formats::fitq_package;
use super::{Manifest, MC_MANIFEST, metadata_bytes};
use anyhow::{Context, Result, ensure};
use cuteafd_loader_io::formats::{exl3_contract::routed, exl3_storage::{
    self as storage, Exl3Codebook, Exl3StorageMap, FITQ_FORMAT_F32, FITQ_Q3K4P5, FITQ_Q3K5, FITQ_Q3K5P5,
}};
use serde::Deserialize;
use serde_json::{Number, Value};
use std::{collections::{BTreeMap, BTreeSet}, path::Path};

pub const CORE_FEATURE: &str = "fitq-compact-core-v1";

#[derive(Clone, Copy)]
pub(super) struct Width {
    name: &'static str,
    marker: usize,
}

impl Width {
    pub(super) const ALL: [Self; 4] = [
        Self { name: "k4-compact", marker: 4 },
        Self { name: "k4p5-compact", marker: FITQ_Q3K4P5 },
        Self { name: "k5-compact", marker: FITQ_Q3K5 },
        Self { name: "k5p5-compact", marker: FITQ_Q3K5P5 },
    ];
    pub(super) fn lookup(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|width| width.name == name)
    }
    pub(super) fn files(self) -> [String; 3] {
        let tag = self.name.trim_end_matches("-compact");
        [format!("model.{tag}.safetensors.index.json"), format!("config.{tag}.json"), format!("quantize_config.{tag}.json")]
    }
    pub(super) fn bits(self) -> Number {
        // A stored integer width is an integer in JSON, even for the K5 stream code.
        let words = storage::trellis_width(self.marker);
        if words % 16 == 0 { (words / 16).into() }
        else { Number::from_f64(storage::bits_per_weight(self.marker)).expect("finite half step") }
    }
}

/// The marker is the dense program key, not the bits per weight.
#[derive(Debug)]
pub struct Inspection {
    pub marker: usize,
    pub fingerprint: String,
    pub dense: Exl3StorageMap,
}

#[derive(Deserialize)]
struct Index {
    #[serde(deserialize_with = "crate::plan::checkpoint::unique_map")]
    weight_map: BTreeMap<String, String>,
}

/// Read only the manifest and the three selected metadata files.
pub fn inspect(snapshot: &Path, name: &str) -> Result<Inspection> {
    inspect_view(snapshot, name, false)
}

/// Also check every selected shard header and each dense and routed FITQ
/// companion payload. Packed trellises have no forbidden bit patterns, so
/// only their physical extents are checked. Does not authorize serving.
pub fn inspect_physical(snapshot: &Path, name: &str) -> Result<Inspection> {
    inspect_view(snapshot, name, true)
}

fn inspect_view(snapshot: &Path, name: &str, physical: bool) -> Result<Inspection> {
    let width = Width::lookup(name).with_context(|| format!("unknown extended FITQ view {name}"))?;
    let (manifest, _) = Manifest::read(snapshot)?.with_context(|| format!("missing {MC_MANIFEST}"))?;
    let variant = manifest.variants.iter().find(|v| v.name == name)
        .with_context(|| format!("MC view {name} is absent"))?;
    let read = |file: &str| -> Result<Vec<u8>> {
        let bytes = metadata_bytes(&snapshot.join(file)).with_context(|| format!("reading {file}"))?;
        variant.check_metadata(file, &bytes)?;
        Ok(bytes)
    };
    let index: Index = serde_json::from_slice(&read(&variant.index)?)?;
    manifest.check_index(variant, &index.weight_map)?;
    let config: Value = serde_json::from_slice(&read(&variant.config)?)?;
    let quantize: Value = serde_json::from_slice(&read(&variant.quantize)?)?;
    ensure!(config.get("transformers_weights").is_none_or(|value| value.is_null() || value == &variant.index),
        "{name} references unselected index");
    let reference = format!("{}:tensor_storage", variant.quantize);
    for q in [&config["quantization_config"], &quantize].into_iter()
        .chain(config.pointer("/text_config/quantization_config")) {
        ensure!(q["codebook"] == "fitq" && q["fitq_format"] == FITQ_FORMAT_F32,
            "{name} requires FITQ format 3 with FP32 row scales");
        ensure!(q["core_bits"].as_number() == Some(&variant.core_bits), "{name} core_bits mismatch");
        ensure!(q["per_module_metadata"] == reference
            && q.get("safetensors_index").is_none_or(|value| value == &variant.index),
            "{name} references unselected metadata");
    }
    let records = &quantize["tensor_storage"];
    let mut modules = storage::parse_storage_map(&variant.quantize, records)?;
    ensure!(modules.len() == index.weight_map.keys().filter(|key| key.ends_with(".trellis")).count(),
        "{name} indexed trellises and storage records disagree");
    storage::check_fitq_format(&quantize, &modules).map_err(anyhow::Error::msg)?;
    let mut core: BTreeSet<_> = variant.core_tensors.iter().map(String::as_str).collect();
    for (stem, module) in &modules {
        ensure!(module.codebook == Exl3Codebook::FitqF32, "{stem} requires FITQ FP32 scales");
        let dense = !routed(stem);
        if dense {
            ensure!(module.bits == width.marker && records[stem]["bits_per_weight"].as_number() == Some(&variant.core_bits),
                "{stem} does not match {name}");
        }
        // MTP experts can be private to compact views. Ownership must be uniform for
        // every tensor of a module, even when a routed width differs from the core.
        let private = dense || core.contains(format!("{stem}.trellis").as_str());
        for suffix in module.tensors.keys() {
            let tensor = format!("{stem}.{suffix}");
            ensure!(index.weight_map.contains_key(&tensor), "missing {tensor} in {name} index");
            ensure!(core.remove(tensor.as_str()) == private, "{tensor} has inconsistent {name} core ownership");
        }
    }
    ensure!(core.is_empty(), "{name} contains undeclared core tensors");
    if physical {
        let headers = fitq_package::selected_headers(snapshot, &index.weight_map)?;
        let derived = storage::derive_storage_map(&headers)?;
        storage::verify_storage_map(&variant.quantize, &modules, &derived)?;
        fitq_package::checked_members(snapshot, &index.weight_map, headers, &modules)?;
    }
    modules.retain(|stem, _| !routed(stem));
    ensure!(!modules.is_empty(), "{name} has no dense FITQ projections");
    Ok(Inspection { marker: width.marker, fingerprint: variant.fingerprint.clone(), dense: modules })
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{CoreView, FITQ_FEATURE, stored_fingerprint};
    use crate::plan::{checkpoint::CheckpointView, testing};
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::{fs, os::unix::fs::FileExt};
    use cuteafd_loader_io::read_safetensors_metadata;

    const EXPERT: &str = "model.layers.0.mlp.experts.0.gate_proj";

    // Build the original and K6/K8 with the common MC generator and extend it with the
    // same EXL3 storage generator. No shard data is required for inspection.
    fn fixture(edit: impl Fn(&mut Value, &mut Value)) -> Result<tempfile::TempDir> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let mut declaration = testing::exl3_compact(4);
        declaration["codebook"] = json!("fitq");
        declaration["fitq_format"] = json!(3);
        let expert = EXPERT;
        let mut shared = testing::exl3_codebook(expert, 128, 128, 4, "fitq");
        for (tensor, dtype, _) in &mut shared {
            if tensor.ends_with(".fitq_srow") { *dtype = "F32"; }
        }
        testing::write_mc_views(root, &json!({"quantization_config":declaration}), &shared,
            &BTreeMap::from([("lm_head.weight".into(), vec![256, 128])]), &BTreeMap::new(), &[], &[]);
        let mut doc: Value = serde_json::from_slice(&fs::read(root.join(MC_MANIFEST))?)?;
        doc["required_features"] = json!([FITQ_FEATURE, CORE_FEATURE]);
        for width in Width::ALL {
            let [index, config, quantize] = width.files();
            declaration["core_bits"] = json!(width.bits());
            declaration["per_module_metadata"] = json!(format!("{quantize}:tensor_storage"));
            declaration["safetensors_index"] = json!(index);
            let mut cfg = json!({"quantization_config":declaration,"text_config":{"quantization_config":declaration}});
            let mut quant = testing::exl3_manifest(&declaration, &[
                ("lm_head".into(), width.marker, 128, 256), (expert.into(), 4, 128, 128)]);
            let core = quant["tensor_storage"]["lm_head"]["stored_tensors"].as_object().unwrap()
                .keys().cloned().collect::<BTreeSet<_>>();
            let shard = format!("{}.safetensors", width.name);
            let weights: BTreeMap<_, _> = core.iter().map(|key| (key, shard.as_str()))
                .chain(shared.iter().map(|(key, ..)| (key, "shared-and-core.safetensors"))).collect();
            if width.marker == FITQ_Q3K5 { edit(&mut cfg, &mut quant); }
            let mut hashes = BTreeMap::new();
            for (path, json) in [(&config, cfg), (&quantize, quant), (&index, json!({"weight_map":weights}))] {
                let bytes = serde_json::to_vec(&json)?;
                hashes.insert(path.clone(), format!("{:x}", Sha256::digest(&bytes)));
                fs::write(root.join(path), bytes)?;
            }
            let fingerprint = stored_fingerprint(width.name, doc["shared_inventory_sha256"].as_str().unwrap(), &hashes);
            doc["variants"].as_array_mut().unwrap().push(json!({"name":width.name,"core_bits":width.bits(),
                "index":index,"config":config,"quantize":quantize,"metadata_sha256":hashes,
                "core_tensors":core,"fingerprint":fingerprint}));
        }
        fs::write(root.join(MC_MANIFEST), serde_json::to_vec(&doc)?)?;
        Ok(dir)
    }

    // Populate the companions in the repository's sparse EXL3 shard generator.
    fn shard(path: &Path, stem: &str, n: usize, marker: usize) -> Result<()> {
        let mut tensors = testing::exl3_codebook(stem, n, 128, marker, "fitq");
        for (name, dtype, _) in &mut tensors {
            if name.ends_with(".fitq_srow") { *dtype = "F32"; }
        }
        testing::write_safetensors(path, &tensors);
        let file = fs::OpenOptions::new().write(true).open(path)?;
        for h in read_safetensors_metadata(path)? {
            let value = match h.name.rsplit('.').next().unwrap() {
                "fitq" => (marker as u32).to_le_bytes().to_vec(),
                "fitq_srow" => f32::MIN_POSITIVE.to_le_bytes().repeat(n),
                "suh" | "svh" => 0x3c00u16.to_le_bytes().repeat(h.byte_length as usize / 2),
                _ => continue,
            };
            file.write_all_at(&value, h.byte_offset)?;
        }
        Ok(())
    }

    #[test]
    fn check_physical_view_and_shared_expert() -> Result<()> {
        let dir = fixture(|_, _| {})?;
        let root = dir.path();
        let shared = root.join("shared-and-core.safetensors");
        shard(&shared, EXPERT, 128, 4)?;
        for width in Width::ALL {
            let path = root.join(format!("{}.safetensors", width.name));
            assert!(inspect_physical(root, width.name).is_err());
            shard(&path, "lm_head", 256, width.marker)?;
            let check = || inspect_physical(root, width.name);
            assert_eq!(check()?.marker, width.marker);
            let headers = read_safetensors_metadata(&path)?;
            let offset = |suffix: &str| headers.iter().find(|h| h.name.ends_with(suffix)).unwrap().byte_offset;
            let file = fs::OpenOptions::new().write(true).open(&path)?;
            file.write_all_at(&5u32.to_le_bytes(), offset(".fitq"))?;
            assert!(check().unwrap_err().to_string().contains("marker"));
            file.write_all_at(&(width.marker as u32).to_le_bytes(), offset(".fitq"))?;
            for bad in [0., -1., f32::from_bits(1), f32::NAN, f32::INFINITY] {
                file.write_all_at(&bad.to_le_bytes(), offset(".fitq_srow") + 255 * 4)?;
                assert!(check().unwrap_err().to_string().contains("fitq_srow[255]"));
            }
            testing::write_safetensors(&path, &testing::exl3_codebook("lm_head", 256, 128, width.marker, "fitq"));
            assert!(check().unwrap_err().to_string().contains("fitq_srow"));
            shard(&path, "lm_head", 256, width.marker)?;
            file.set_len(file.metadata()?.len() - 1)?;
            assert!(check().unwrap_err().to_string().contains("extends beyond"));
        }
        let path = root.join("k5-compact.safetensors");
        shard(&path, "lm_head", 256, FITQ_Q3K5)?;
        shard(&shared, EXPERT, 128, FITQ_Q3K5)?;
        assert!(inspect_physical(root, "k5-compact").unwrap_err().to_string().contains(EXPERT));
        Ok(())
    }

    #[test]
    fn reject_ambiguous_physical_headers() -> Result<()> {
        let dir = fixture(|_, _| {})?;
        let root = dir.path();
        let path = root.join("k4-compact.safetensors");
        shard(&root.join("shared-and-core.safetensors"), EXPERT, 128, 4)?;
        shard(&path, "lm_head", 256, 4)?;
        let bytes = fs::read(&path)?;
        let end = 8 + u64::from_le_bytes(bytes[..8].try_into()?) as usize;
        let header = std::str::from_utf8(&bytes[8..end])?;
        let file = fs::OpenOptions::new().write(true).open(&path)?;
        file.write_all_at(header.replace("lm_head.svh", "lm_head.suh").as_bytes(), 8)?;
        let err = inspect_physical(root, "k4-compact").unwrap_err();
        assert!(format!("{err:#}").contains("duplicate safetensors"));
        let mut entries: Value = serde_json::from_str(header)?;
        let start = entries["lm_head.svh"]["data_offsets"][0].as_u64().unwrap();
        entries["lm_head.svh"]["data_offsets"] = json!([start - 2, start + 510]);
        let changed = serde_json::to_vec(&entries)?;
        assert_eq!(changed.len(), header.len());
        file.write_all_at(&changed, 8)?;
        let err = inspect_physical(root, "k4-compact").unwrap_err();
        assert!(err.to_string().contains("overlapping tensors"));
        Ok(())
    }

    #[test]
    fn inspect_stored_cores_without_runtime_admission() -> Result<()> {
        let dir = fixture(|_, _| {})?;
        #[derive(Deserialize)]
        struct Contract { name: String, bits: Number, marker: usize, words: usize }
        let path = cuteafd_core::paths::crate_manifest_dir("cuteafd-loader")
            .join("../../../scripts/tests/fixtures/mc-fitq-widths.json");
        let widths: Vec<Contract> = serde_json::from_slice(&fs::read(path)?)?;
        assert_eq!(widths.len(), Width::ALL.len());
        for Contract { name, bits, marker, words } in widths {
            assert_eq!(Width::lookup(&name).unwrap().bits(), bits);
            let view = inspect(dir.path(), &name)?;
            assert_eq!(view.marker, marker);
            assert_eq!(view.dense.len(), 1);
            let head = &view.dense["lm_head"];
            assert_eq!(head.bits, marker);
            assert_eq!(head.tensors["trellis"].shape, [8, 16, words]);
            assert_eq!(head.codebook, Exl3Codebook::FitqF32);
            assert!(name.parse::<CoreView>().is_err());
        }
        for mode in [CoreView::Original, CoreView::Fp8Compact, CoreView::K6Compact, CoreView::K8Compact] {
            let err = CheckpointView::select(dir.path(), mode).unwrap_err();
            assert!(err.to_string().contains("inspection only"), "{err:#}");
        }
        fs::remove_file(dir.path().join("config.k4.json"))?;
        inspect(dir.path(), "k5-compact")?;
        fs::write(dir.path().join("config.k5.json"), "{}")?;
        assert!(inspect(dir.path(), "k5-compact").unwrap_err().to_string().contains("digest mismatch"));
        Ok(())
    }

    #[test]
    fn reject_wrong_features_and_noncanonical_widths() -> Result<()> {
        let dir = fixture(|_, _| {})?;
        let path = dir.path().join(MC_MANIFEST);
        let doc: Value = serde_json::from_slice(&fs::read(&path)?)?;
        for features in [json!([FITQ_FEATURE]), json!([CORE_FEATURE])] {
            let mut bad = doc.clone();
            bad["required_features"] = features;
            fs::write(&path, serde_json::to_vec(&bad)?)?;
            assert!(Manifest::read(dir.path()).is_err());
        }
        let mut bad = doc.clone();
        bad["variants"].as_array_mut().unwrap().truncate(3);
        fs::write(&path, serde_json::to_vec(&bad)?)?;
        assert!(Manifest::read(dir.path()).is_err());
        for rate in [json!(5.0), json!(1035), json!(5.5)] {
            let mut bad = doc.clone();
            let view = bad["variants"].as_array_mut().unwrap().iter_mut().find(|v| v["name"] == "k5-compact").unwrap();
            view["core_bits"] = rate;
            fs::write(&path, serde_json::to_vec(&bad)?)?;
            assert!(Manifest::read(dir.path()).is_err());
        }
        Ok(())
    }

    #[test]
    fn reject_rehashed_scale_and_rate_mismatches() -> Result<()> {
        for change in 0..7 {
            let dir = fixture(|config, quant| {
                let entry = &mut quant["tensor_storage"]["lm_head"];
                match change {
                    0 => config["text_config"]["quantization_config"]["fitq_format"] = json!(2),
                    1 => entry["stored_tensors"]["lm_head.fitq_srow"]["torch_dtype"] = json!("float16"),
                    2 => entry["bits_per_weight"] = json!(5.0),
                    3 => entry["codebook"] = json!("fitq_q3k4p5"),
                    4 => config["quantization_config"]["core_bits"] = json!(4.5),
                    5 => config["transformers_weights"] = json!("model.k6.safetensors.index.json"),
                    _ => quant["tensor_storage"].as_object_mut().unwrap().retain(|key, _| key == "lm_head"),
                }
            })?;
            assert!(inspect(dir.path(), "k5-compact").is_err(), "accepted change {change}");
        }
        Ok(())
    }
}
