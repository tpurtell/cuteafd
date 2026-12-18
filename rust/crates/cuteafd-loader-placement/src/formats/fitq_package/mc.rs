//! Offline FITQ MC preflight. Only selected index entries belong to this view.
//! In particular a K6 view may reference MTP tensors in a shared K8 shard.
use super::{plan_map, Layer};
use crate::plan::checkpoint::{CheckpointView, CoreView};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_io::{
    formats::exl3_contract::{check_gptqmodel_manifest, check_retained_native_tensors, routed},
    formats::exl3_storage::{
        adopt_declared_codes, check_quantization_config, derive_storage_map,
        fitq_package::check_payloads, fitq_q, fitq_q_unit_factors, parse_storage_metadata,
        Exl3Codebook, Exl3StorageMap, FITQ_FORMAT_ROTATION,
    },
    read_safetensors_metadata, SafetensorsTensorMetadata,
};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

/// Return stored bytes for the selected routed projections, excluding dense
/// core tensors and the original view's unquantized BF16 drafter experts.
/// Compact views include the drafter's stored FITQ projections. Validate the selected core, index, and companions together.
pub fn plan_view(root: &Path, view: &str) -> Result<BTreeMap<String, Layer>> {
    visit_view(root, view, |_, _, _| Ok(()))
}

/// After preflight succeeds, visit each routed field with its indexed shard,
/// absolute file range and validated projection code ID. Dense core fields
/// are excluded even when they share a physical shard with the draft.
pub fn visit_view(
    root: &Path,
    view: &str,
    mut visit: impl FnMut(&str, &SafetensorsTensorMetadata, usize) -> Result<()>,
) -> Result<BTreeMap<String, Layer>> {
    let mode: CoreView = view.parse()?;
    ensure!(
        mode != CoreView::Fp8Compact,
        "expected a stored FITQ core view"
    );
    let selected = CheckpointView::select(root, mode)?;
    ensure!(selected.is_mc(), "expected an MC checkpoint");
    let config = selected.config()?;
    let compact = &config["quantization_config"];
    check_quantization_config(compact)?;
    ensure!(
        compact["codebook"] == "fitq" && compact["fitq_format"] == FITQ_FORMAT_ROTATION,
        "expected FITQ format 2"
    );
    let weights = selected.weight_map().context("missing index")?;
    let headers = selected_headers(root, weights)?;
    let mut modules = derive_storage_map(&headers)?;
    let [name] = selected.quant_names() else {
        anyhow::bail!("expected one MC quantization map")
    };
    let path = root.join(name);
    let bytes = std::fs::read(&path)?;
    selected.check_metadata_bytes(name, &bytes)?;
    let manifest = parse_storage_metadata(&path, &bytes, Some(&modules))?;
    adopt_declared_codes(&mut modules, &manifest)?;
    let text = config.get("text_config").unwrap_or(&config);
    let layers = usize::try_from(
        text["num_hidden_layers"]
            .as_u64()
            .context("missing layer count")?,
    )?;
    check_gptqmodel_manifest(compact, &manifest, &modules, layers)?;
    check_retained_native_tensors(&manifest, &modules, &headers.iter().collect::<Vec<_>>())?;
    let mut files = BTreeMap::<&str, File>::new();
    let members: Vec<_> = headers
        .into_iter()
        .filter(|h| {
            h.name
                .rsplit_once('.')
                .is_some_and(|(stem, _)| modules.contains_key(stem))
        })
        .collect();
    ensure!(
        modules.values().all(|m| m.codebook == Exl3Codebook::Fitq),
        "mixed codebook in FITQ package"
    );
    check_payloads(&members, &modules, |h| {
        let shard = weights[&h.name].as_str();
        let file = match files.entry(shard) {
            std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::btree_map::Entry::Vacant(e) => {
                e.insert(File::open(root.join(shard))?)
            }
        };
        file.seek(SeekFrom::Start(h.byte_offset))?;
        let mut bytes = vec![0; usize::try_from(h.byte_length)?];
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    })?;
    modules.retain(|name, _| routed(name));
    let q_codes: BTreeSet<_> = modules
        .values()
        .map(|m| m.bits)
        .filter(|&key| fitq_q(key))
        .collect();
    if !q_codes.is_empty() {
        let factors = fitq_q_unit_factors(
            "codes.json",
            selected
                .fitq_codes()
                .context("missing FITQ Q units in codes.json")?,
        )?;
        for key in q_codes {
            ensure!(
                factors.contains_key(&key),
                "codes.json lacks FITQ Q unit for marker {key}"
            );
        }
    }
    let layers = plan_experts(&config, &modules, mode.compact(), &manifest)?;
    for h in &members {
        let (stem, _) = h.name.rsplit_once('.').context("missing field suffix")?;
        if let Some(module) = modules.get(stem) {
            visit(&weights[&h.name], h, module.bits)?;
        }
    }
    Ok(layers)
}

fn selected_headers(
    root: &Path,
    index: &BTreeMap<String, String>,
) -> Result<Vec<SafetensorsTensorMetadata>> {
    let mut result = Vec::with_capacity(index.len());
    let mut names = BTreeSet::new();
    for shard in index.values().collect::<BTreeSet<_>>() {
        ensure!(
            Path::new(shard)
                .file_name()
                .is_some_and(|s| s == shard.as_str()),
            "invalid shard name"
        );
        for header in read_safetensors_metadata(&root.join(shard))? {
            if index.get(&header.name) == Some(shard) {
                ensure!(
                    names.insert(header.name.clone()),
                    "duplicate tensor {}",
                    header.name
                );
                result.push(header);
            }
        }
    }
    ensure!(
        names.len() == index.len(),
        "selected index missing tensor {}",
        index
            .keys()
            .find(|name| !names.contains(*name))
            .context("index mismatch")?
    );
    Ok(result)
}

fn plan_experts(
    config: &Value,
    modules: &Exl3StorageMap,
    compact: bool,
    manifest: &Value,
) -> Result<BTreeMap<String, Layer>> {
    let backbone_layers = check_experts(config, modules, compact)?;
    plan_map(modules, manifest, backbone_layers)
}

fn check_experts(config: &Value, modules: &Exl3StorageMap, compact: bool) -> Result<usize> {
    let text = config.get("text_config").unwrap_or(config);
    let field = |key: &str| {
        text[key]
            .as_u64()
            .filter(|&v| v > 0)
            .with_context(|| format!("invalid {key}"))
    };
    let hidden = field("hidden_size")?;
    let intermediate = field("moe_intermediate_size")?;
    let layers = field("num_hidden_layers")?;
    let backbone = "model.language_model.layers";
    let (experts, first, draft_prefix, draft_first, draft_key) = match config["model_type"].as_str()
    {
        Some("qwen4_moe") => (
            field("num_experts")?,
            0,
            "mtp.layers",
            0,
            "mtp_num_hidden_layers",
        ),
        Some("glm5_next") => {
            let first = text["first_k_dense_replace"]
                .as_u64()
                .filter(|&n| n < layers)
                .context("invalid first_k_dense_replace")?;
            if let Some(types) = text.get("mlp_layer_types") {
                let types = types.as_array().context("invalid mlp_layer_types")?;
                ensure!(
                    types.len() as u64 == layers
                        && types.iter().enumerate().all(|(i, kind)| kind
                            == if (i as u64) < first {
                                "dense"
                            } else {
                                "sparse"
                            }),
                    "inconsistent GLM expert layers"
                );
            }
            (
                field("n_routed_experts")?,
                first,
                backbone,
                layers,
                "num_nextn_predict_layers",
            )
        }
        other => anyhow::bail!("unsupported FITQ MC family {other:?}"),
    };
    let draft = if compact {
        text.get(draft_key)
            .map(|v| v.as_u64().context("invalid draft layer count"))
            .transpose()?
            .unwrap_or(0)
    } else {
        0
    };
    let end = draft_first
        .checked_add(draft)
        .context("draft layer overflow")?;
    let mut count = 0;
    for (prefix, range) in [(backbone, first..layers), (draft_prefix, draft_first..end)] {
        for layer in range {
            for expert in 0..experts {
                let mut gate = None;
                for projection in ["gate_proj", "up_proj", "down_proj"] {
                    let name = format!("{prefix}.{layer}.mlp.experts.{expert}.{projection}");
                    let m = modules
                        .get(&name)
                        .with_context(|| format!("missing routed projection {name}"))?;
                    match projection {
                        "gate_proj" => gate = Some(m.bits),
                        "up_proj" => {
                            ensure!(gate == Some(m.bits), "gate/up code mismatch at {name}")
                        }
                        _ => {}
                    }
                    let dims = if projection == "down_proj" {
                        (intermediate, hidden)
                    } else {
                        (hidden, intermediate)
                    };
                    ensure!(
                        (m.input_features as u64, m.output_features as u64) == dims,
                        "wrong expert geometry at {name}"
                    );
                    // Gate/up may use a full-hidden rotation. Down projections always use 128.
                    let rotation = m.rotation()[0];
                    ensure!(
                        rotation == 128 || (projection != "down_proj" && rotation as u64 == hidden),
                        "invalid expert input rotation {rotation} at {name}"
                    );
                    count += 1;
                }
            }
        }
    }
    ensure!(modules.len() == count, "unexpected routed projection");
    Ok(usize::try_from(layers)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_io::formats::exl3_storage::parse_storage_map;
    use serde_json::json;

    #[test]
    fn glm_compact_expert_inventory_and_backbone_bits() -> Result<()> {
        // Reuse the encoder's square projection geometry for all three roles.
        let metadata: Value = serde_json::from_str(include_str!(
            "../../../tests/fitq_3p5/goldens/quantize_config.json"
        ))?;
        let mut stored = parse_storage_map("golden", &metadata["tensor_storage"])?;
        let (_, projection) = stored.pop_first().unwrap();
        let config = json!({
            "model_type": "glm5_next",
            "text_config": {
                "hidden_size": projection.input_features,
                "moe_intermediate_size": projection.output_features,
                "num_hidden_layers": 3, "first_k_dense_replace": 1,
                "n_routed_experts": 2, "num_nextn_predict_layers": 1
            }
        });
        let mut modules = Exl3StorageMap::new();
        for layer in 1..=3 {
            for expert in 0..2 {
                for role in ["gate", "up", "down"] {
                    let name = format!(
                        "model.language_model.layers.{layer}.mlp.experts.{expert}.{role}_proj"
                    );
                    let mut module = projection.clone();
                    if layer == 3 {
                        module.bits = 4;
                        module.tensors.get_mut("trellis").unwrap().shape[2] = 64;
                    }
                    modules.insert(name, module);
                }
            }
        }
        let plan =
            |map: &Exl3StorageMap, manifest: &Value| plan_experts(&config, map, true, manifest);
        assert_eq!(plan(&modules, &metadata)?.len(), 3);
        let err = plan(&modules, &json!({"bits": 4})).unwrap_err();
        assert!(err.to_string().contains("backbone"), "{err}");

        let up = "model.language_model.layers.2.mlp.experts.1.up_proj";
        modules.insert(
            up.into(),
            modules["model.language_model.layers.3.mlp.experts.1.up_proj"].clone(),
        );
        let err = plan(&modules, &metadata).unwrap_err();
        assert!(err.to_string().contains("gate/up"), "{err}");
        modules.remove(up).unwrap();
        let err = plan(&modules, &metadata).unwrap_err();
        assert!(err.to_string().contains(up), "{err}");
        modules.retain(|name, _| !name.contains(".layers.2."));
        let err = plan(&modules, &metadata).unwrap_err();
        assert!(err.to_string().contains(".layers.2."), "{err}");
        Ok(())
    }

    #[test]
    #[ignore = "requires the encoder's tiny mixed GLM Flash packages"]
    fn glm_expert_ranges() -> Result<()> {
        let samples =
            std::path::PathBuf::from(std::env::var_os("FITQ_3P5_SAMPLES").context("samples")?);
        for mix in ["3P5", "4"] {
            let root = samples.join(format!("glm5-flash-tiny-FITQp-K3-{mix}M3P25-MC"));
            for mode in ["original", "k6-compact", "k8-compact"] {
                let layers = plan_view(&root, mode)?;
                assert_eq!(layers.len(), if mode == "original" { 2 } else { 3 });
                for layer in layers.values() {
                    assert_eq!(
                        layer.bytes_by_code.values().sum::<u64>(),
                        layer.stored_bytes
                    );
                }
            }
            let view = CheckpointView::select(&root, CoreView::K6Compact)?;
            let config = view.config()?;
            let headers = selected_headers(&root, view.weight_map().unwrap())?;
            let mut modules = derive_storage_map(&headers)?;
            modules.retain(|name, _| routed(name));
            check_experts(&config, &modules, true)?;
            if mix == "3P5" {
                assert!(plan_map(&modules, &serde_json::json!({"bits":4}), 5).is_err());
            }
            let up = "model.language_model.layers.3.mlp.experts.0.up_proj";
            let original = modules[up].bits;
            modules.get_mut(up).unwrap().bits = if original == 3 { 4 } else { 3 };
            assert!(check_experts(&config, &modules, true)
                .unwrap_err()
                .to_string()
                .contains("gate/up"));
            modules.remove(up).unwrap();
            assert!(check_experts(&config, &modules, true)
                .unwrap_err()
                .to_string()
                .contains(up));
            modules.retain(|k, _| !k.contains(".layers.3."));
            assert!(check_experts(&config, &modules, true).is_err());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires verified FITQ MC samples"]
    fn flat_views() -> Result<()> {
        let dir = std::path::PathBuf::from(
            std::env::var_os("FITQ_3P5_SAMPLES").context("sample directory")?,
        )
        .join("pkg-flat-3p5");
        let mut baseline = None;
        for view in ["original", "k6-compact", "k8-compact"] {
            let mut layers = plan_view(&dir, view)?;
            assert_eq!(layers.len(), if view == "original" { 5 } else { 6 });
            for layer in layers.values() {
                assert_eq!(layer.codes, [10235]);
                assert_eq!(layer.trellis, 96 * 64 * 112);
                assert_eq!(layer.stored_bytes, 96 * (64 * 112 + 3 * 256 + 4));
            }
            println!(
                "view={view} layers={} expert_bytes={}",
                layers.len(),
                layers.values().map(|v| v.stored_bytes).sum::<u64>()
            );
            if view == "original" {
                baseline = Some(layers);
            } else {
                ensure!(layers.remove("mtp.layers.0.mlp").is_some());
                assert_eq!(Some(layers), baseline);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires verified FITQ MC samples"]
    fn refuse_crossed_shards_and_geometry() -> Result<()> {
        let dir = std::path::PathBuf::from(
            std::env::var_os("FITQ_3P5_SAMPLES").context("sample directory")?,
        )
        .join("pkg-flat-3p5");
        let selected = CheckpointView::select(&dir, CoreView::K6Compact)?;
        let mut index = selected.weight_map().unwrap().clone();
        let headers = selected_headers(&dir, &index)?;
        let modules = derive_storage_map(&headers)?;
        let name = &selected.quant_names()[0];
        let path = dir.join(name);
        let mut metadata: Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        let up = "model.language_model.layers.0.mlp.experts.0.up_proj";
        for key in ["in_features", "stored_out_features", "out_features"] {
            let before = metadata["tensor_storage"][up][key].take();
            metadata["tensor_storage"][up][key] = Value::from(129);
            let bytes = serde_json::to_vec(&metadata)?;
            assert!(selected.check_metadata_bytes(name, &bytes).is_err());
            let err = parse_storage_metadata(&path, &bytes, Some(&modules)).unwrap_err();
            assert!(format!("{err:#}").contains("feature counts"));
            metadata["tensor_storage"][up][key] = before;
        }
        let mut routed_modules = modules;
        routed_modules.retain(|name, _| routed(name));
        let config = selected.config()?;
        assert!(check_experts(&config, &routed_modules, false).is_err());
        routed_modules.remove(up).unwrap();
        assert!(check_experts(&config, &routed_modules, true).is_err());
        let core = index["lm_head.trellis"].clone();
        index.insert(format!("{up}.trellis"), core);
        assert!(selected_headers(&dir, &index)
            .unwrap_err()
            .to_string()
            .contains("missing tensor"));
        assert!(plan_view(&dir, "fp8-compact").is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires the published FITQp K4 metadata"]
    fn wide_published_rotations() -> Result<()> {
        use cuteafd_loader_io::formats::exl3_storage::{check_fitq_format, parse_storage_map};
        let hub =
            std::path::PathBuf::from(std::env::var_os("HF_HOME").context("HF_HOME")?).join("hub");
        for (k, revision, key) in [(4, "7a2c9992eb056754df4e73177d2b74fa3ebc054f", 4)] {
            let root = hub.join(format!(
                "models--wrldsuksgo2mars--Qwen4-35B-A3B-FITQp-K{k}-MC/snapshots/{revision}"
            ));
            let config: Value = serde_json::from_slice(&std::fs::read(root.join("config.json"))?)?;
            let mut quant: Value =
                serde_json::from_slice(&std::fs::read(root.join("quantize_config.json"))?)?;
            let modules = parse_storage_map("quantize_config.json", &quant["tensor_storage"])?;
            check_fitq_format(&quant, &modules).map_err(anyhow::Error::msg)?;
            check_experts(&config, &modules, false)?;
            let mut counts = [0; 2];
            for (name, m) in &modules {
                assert_eq!(m.bits, key);
                let down = name.ends_with(".down_proj");
                assert_eq!(m.rotation(), [if down { 128 } else { 2048 }, 128]);
                counts[usize::from(down)] += 1;
            }
            assert_eq!(counts, [20480, 10240]);
            println!(
                "published K{k} input rotations 2048={} 128={}",
                counts[0], counts[1]
            );
            let name = modules
                .keys()
                .find(|name| name.ends_with(".gate_proj"))
                .unwrap();
            let mut entry = quant["tensor_storage"][name].take();
            entry["rotation"]["input"] = 128.into();
            assert!(parse_storage_map("changed", &serde_json::json!({(name):entry})).is_err());
        }
        Ok(())
    }
}
