//! Preflight the exact FITQ checkpoint payload by layer. This is independent of
//! executable decoder tiers, sharding, and runtime workspace reservations.
#[path = "fitq_package/mc.rs"]
mod mc;
pub use mc::{plan_view, visit_view};
pub(crate) use mc::{checked_members, selected_headers};

use anyhow::{ensure, Context, Result};
use cuteafd_loader_io::{
    formats::exl3_storage::{
        bits_tag,
        fitq_package::{check_payloads, checked_map},
        trellis_bytes, trellis_width, Exl3StorageMap, FITQ_Q4K6,
    },
    SafetensorsTensorMetadata,
};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Debug, Default, Eq, PartialEq)]
pub struct Layer {
    /// Code ids ordered by tile size, never the integer marker value.
    pub codes: Vec<usize>,
    /// Total stored bytes per marker, including all companions.
    pub bytes_by_code: BTreeMap<usize, u64>,
    pub trellis: u64,
    pub signs: u64,
    pub row_scales: u64,
    pub markers: u64,
    pub stored_bytes: u64,
}

impl Layer {
    /// Resolve occupancy against a caller's explicit ordered pair. A uniform
    /// layer leaves the other tier empty. Its identity cannot be inferred from
    /// the occupied tier's byte count or from a numeric target rate.
    pub fn occupied_tiers(&self, pair: [usize; 2]) -> Result<[bool; 2]> {
        use cuteafd_loader_io::formats::exl3_storage::Exl3Codebook;
        ensure!(
            pair.iter().all(
                |&k| k != 8 && Exl3Codebook::Fitq.native_name(k) != "fitq"
            ),
            "invalid routed code"
        );
        ensure!(
            matches!(
                trellis_width(pair[1]).checked_sub(trellis_width(pair[0])),
                Some(8 | 16)
            ) || pair == [4, FITQ_Q4K6],
            "invalid ordered FITQ pair"
        );
        ensure!(
            !self.codes.is_empty() && self.codes.iter().all(|key| pair.contains(key)),
            "layer code outside the declared pair"
        );
        Ok(pair.map(|key| self.codes.contains(&key)))
    }
}

fn add(total: &mut u64, n: u64) -> Result<()> {
    *total = total.checked_add(n).context("FITQ byte count overflow")?;
    Ok(())
}

/// Check one routed-only safetensors package. The streaming metadata pass
/// catches duplicate modules before JSON object materialization can hide them.
/// Pass the model's num_hidden_layers, excluding any appended drafter layers.
pub fn plan_file(
    weights: &std::path::Path,
    manifest: &std::path::Path,
    backbone_layers: usize,
) -> Result<BTreeMap<String, Layer>> {
    use cuteafd_loader_io::formats::exl3_storage::{derive_storage_map, parse_storage_metadata};
    use std::io::{Read, Seek, SeekFrom};
    let headers = cuteafd_loader_io::read_safetensors_metadata(weights)?;
    let derived = derive_storage_map(&headers)?;
    let bytes = std::fs::read(manifest)?;
    parse_storage_metadata(manifest, &bytes, Some(&derived))?;
    let metadata: Value = serde_json::from_slice(&bytes)?;
    let mut file = std::fs::File::open(weights)?;
    plan(&headers, &metadata, backbone_layers, |h| {
        file.seek(SeekFrom::Start(h.byte_offset))?;
        let mut payload = vec![0; usize::try_from(h.byte_length)?];
        file.read_exact(&mut payload)?;
        Ok(payload)
    })
}

/// Input headers and tensor_storage must both contain just routed projections.
/// GLM names drafter layers like backbone layers, so the model's num_hidden_layers
/// is needed to keep drafter-only codes out of the base width check.
/// A layer may use a single code, the canonical K4 pair, or two rates up to one bit apart.
/// Existing executable packages (including 4+q4k6) use their own decoder policy.
pub fn plan(
    headers: &[SafetensorsTensorMetadata],
    metadata: &Value,
    backbone_layers: usize,
    read: impl FnMut(&SafetensorsTensorMetadata) -> Result<Vec<u8>>,
) -> Result<BTreeMap<String, Layer>> {
    let modules = checked_map(headers, metadata)?;
    check_payloads(headers, &modules, read)?;
    plan_map(&modules, metadata, backbone_layers)
}

/// Metadata-only estimate. Call plan with a companion reader to validate stored data.
pub fn plan_headers(
    headers: &[SafetensorsTensorMetadata],
    metadata: &Value,
    backbone_layers: usize,
) -> Result<BTreeMap<String, Layer>> {
    plan_map(&checked_map(headers, metadata)?, metadata, backbone_layers)
}

fn plan_map(
    modules: &Exl3StorageMap,
    metadata: &Value,
    backbone_layers: usize,
) -> Result<BTreeMap<String, Layer>> {
    let mut layers = BTreeMap::<String, Layer>::new();
    let mut seen_base = false;
    for (name, module) in modules {
        let (layer, _) = name
            .split_once(".experts.")
            .context("missing routed layer")?;
        let key = module.bits;
        ensure!(
            key != 8,
            "{name}: unsupported routed code {}",
            bits_tag(key)
        );
        seen_base |= !cuteafd_loader_io::formats::exl3_contract::mtp(name, backbone_layers)
            && cuteafd_loader_io::formats::exl3_storage::declares_bits(&metadata["bits"], key);
        let entry = layers.entry(layer.to_owned()).or_default();
        if !entry.codes.contains(&key) {
            entry.codes.push(key);
            entry.codes.sort_by_key(|&k| trellis_width(k));
            ensure!(entry.codes.len() <= 2, "{layer}: more than two FITQ codes");
            if let [lo, hi] = entry.codes.as_slice() {
                ensure!(
                    matches!(trellis_width(*hi) - trellis_width(*lo), 8 | 16) || [*lo, *hi] == [4, FITQ_Q4K6],
                    "{layer}: invalid FITQ pair {} + {}",
                    bits_tag(*lo),
                    bits_tag(*hi)
                );
            }
        }
        let (k, n) = (module.input_features, module.output_features);
        let by_code = entry.bytes_by_code.entry(key).or_default();
        for (field, bytes) in [
            (&mut entry.trellis, trellis_bytes(k, n, key) as u64),
            (&mut entry.signs, 2 * (k as u64 + n as u64)),
            (&mut entry.row_scales, module.codebook.row_scale_bytes(n) as u64),
            (&mut entry.markers, 4),
        ] {
            add(field, bytes)?;
            add(by_code, bytes)?;
            add(&mut entry.stored_bytes, bytes)?;
        }
    }
    ensure!(
        seen_base,
        "FITQ base bits disagree with backbone routed codes"
    );
    Ok(layers)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::DType;
    use cuteafd_loader_io::formats::exl3_storage::{
        bits_per_weight, Exl3Codebook, FITQ_Q2K3P5,
    };
    use serde_json::json;
    use std::{fs, path::PathBuf};

    const STEM: &str = "model.layers.0.mlp.experts.0.up_proj";
    const LAYER: &str = "model.layers.0.mlp";

    fn require_no_dispatch(headers: &[SafetensorsTensorMetadata], metadata: &Value) -> Result<()> {
        use crate::families::deepseek_v41::v41_exl3::{
            decoder_family, V41Exl3Projection, V41Exl3ProjectionKind,
        };
        let projections = checked_map(headers, metadata)?
            .into_iter()
            .map(|(name, m)| {
                let projection = V41Exl3Projection {
                    name: name.clone(),
                    kind: V41Exl3ProjectionKind::Up,
                    codebook: m.codebook,
                    bits: m.bits,
                    input_features: m.input_features,
                    output_features: m.output_features,
                    input_rotation: m.rotation()[0],
                };
                (name, projection)
            })
            .collect();
        assert!(decoder_family(&projections).is_err());
        Ok(())
    }

    // The sample contains raw tensor files and an index, not a safetensors shard.
    // Retain the stored shape (including padded outputs) for all byte planning.
    #[test]
    #[ignore = "set FITQ_3P5_SAMPLES to the documented half-step-codes samples"]
    fn supplied_matrix() -> Result<()> {
        let dir = PathBuf::from(std::env::var_os("FITQ_3P5_SAMPLES").context("sample directory")?);
        let index: Value = serde_json::from_slice(&fs::read(dir.join("index.json"))?)?;
        let mut headers = vec![];
        let mut files = BTreeMap::new();
        let mut stored = json!({});
        for suffix in ["trellis", "suh", "svh", "fitq_srow", "fitq"] {
            let prefix = format!("matrix.{suffix}.");
            let (file, record) = index["files"]
                .as_object()
                .unwrap()
                .iter()
                .find(|(file, _)| file.starts_with(&prefix))
                .unwrap();
            let (dtype, label) = match record["dtype"].as_str().unwrap() {
                "i16" => (DType::I16, "int16"),
                "i32" => (DType::I32, "int32"),
                "f16" => (DType::F16, "float16"),
                _ => unreachable!(),
            };
            let name = format!("{STEM}.{suffix}");
            let path = dir.join(file);
            let byte_length = fs::metadata(&path)?.len();
            files.insert(name.clone(), path);
            stored[&name] = json!({"dtype":label,"shape":record["shape"],"n_bytes":byte_length});
            headers.push(SafetensorsTensorMetadata {
                name,
                dtype,
                shape: serde_json::from_value(record["shape"].clone())?,
                byte_offset: 0,
                byte_length,
            });
        }
        let read =
            |h: &SafetensorsTensorMetadata| -> Result<Vec<u8>> { Ok(fs::read(&files[&h.name])?) };
        let mut metadata = json!({
            "codebook":"fitq","bits":3.5,"fitq_format":2,
            "tensor_storage":{(STEM):{
                "quant_format":"exl3","bits_per_weight":3.5,"codebook":index["code"],
                "rotation":{"input":256,"output":128},"stored_tensors":stored
            }}
        });
        assert_eq!(index["marker"], FITQ_Q2K3P5);
        for shape in [vec![1], vec![]] {
            headers[4].shape = shape.clone();
            metadata["tensor_storage"][STEM]["stored_tensors"][format!("{STEM}.fitq")]["shape"] =
                json!(shape);
            require_no_dispatch(&headers, &metadata)?;
            let actual = plan(&headers, &metadata, 1, read)?;
            let layer = &actual[LAYER];
            assert_eq!(layer.codes, [10235]);
            assert_eq!(
                (
                    layer.trellis,
                    layer.signs,
                    layer.row_scales,
                    layer.markers,
                    layer.stored_bytes
                ),
                (28672, 1024, 512, 4, 30212)
            );
            // Repackage only the supplied bytes, without a decode or requantization.
            let temp = tempfile::tempdir()?;
            let weights = temp.path().join("model.safetensors");
            let config = temp.path().join("quantize_config.json");
            let mut tensors = json!({});
            let mut data = Vec::new();
            for h in &headers {
                let start = data.len();
                data.extend(read(h)?);
                tensors[&h.name] = json!({"dtype":format!("{:?}",h.dtype),
                    "shape":h.shape,"data_offsets":[start,data.len()]});
            }
            let mut index_bytes = serde_json::to_vec(&tensors)?;
            index_bytes.resize(index_bytes.len().next_multiple_of(8), b' ');
            let mut bytes = (index_bytes.len() as u64).to_le_bytes().to_vec();
            bytes.extend(index_bytes);
            bytes.extend(data);
            fs::write(&weights, bytes)?;
            fs::write(&config, serde_json::to_vec(&metadata)?)?;
            assert_eq!(plan_file(&weights, &config, 1)?, actual);
            println!("sample shape={shape:?} {layer:?}");
        }
        for suffix in ["fitq", "fitq_srow", "svh", "suh"] {
            let result = plan(&headers, &metadata, 1, |h| {
                let mut bytes = read(h)?;
                if h.name.ends_with(suffix) {
                    bytes[..2].copy_from_slice(&0x7c00u16.to_le_bytes());
                }
                Ok(bytes)
            });
            assert!(result.is_err(), "{suffix}");
        }
        for (field, value) in [
            ("codebook", json!("fitq_q3k3")),
            ("bits_per_weight", json!(3)),
            ("bits_per_weight", json!("3.5")),
            ("rotation", json!({"input":128,"output":128})),
        ] {
            let mut bad = metadata.clone();
            bad["tensor_storage"][STEM][field] = value;
            assert!(plan_headers(&headers, &bad, 1).is_err(), "{field}");
        }
        let mut duplicate = headers.clone();
        duplicate.push(headers[4].clone());
        assert!(plan_headers(&duplicate, &metadata, 1).is_err());
        for width in [48, 64, usize::MAX] {
            let mut bad = headers.clone();
            bad[0].shape[2] = width;
            assert!(plan_headers(&bad, &metadata, 1).is_err());
        }
        // Reuse the real sign geometry and map for a metadata-only rate sweep.
        // The integration suite checks actual mixed payloads.
        let pair = |keys: &[usize]| {
            let mut map = metadata.clone();
            map["tensor_storage"] = json!({});
            map["bits"] = json!(bits_per_weight(keys[0]));
            if bits_per_weight(keys[0]).fract() == 0.0 {
                map["bits"] = json!(bits_per_weight(keys[0]) as usize);
            }
            let mut members = vec![];
            for (expert, &key) in keys.iter().enumerate() {
                let name = STEM.replace("experts.0", &format!("experts.{expert}"));
                let mut entry = metadata["tensor_storage"][STEM].clone();
                entry["stored_tensors"] = json!({});
                entry["codebook"] = json!(Exl3Codebook::Fitq.native_name(key));
                let bits = bits_per_weight(key);
                entry["bits_per_weight"] = if bits.fract() == 0.0 {
                    json!(bits as usize)
                } else {
                    json!(bits)
                };
                for mut h in headers.clone() {
                    let mut tensor = stored[&h.name].clone();
                    h.name = h.name.replace(STEM, &name);
                    if h.dtype == DType::I16 {
                        h.shape[2] = trellis_width(key);
                        h.byte_length = (h.shape.iter().product::<usize>() * 2) as u64;
                    }
                    tensor["shape"] = json!(h.shape);
                    tensor["n_bytes"] = json!(h.byte_length);
                    entry["stored_tensors"][&h.name] = tensor;
                    members.push(h);
                }
                map["tensor_storage"][&name] = entry;
            }
            let plan = plan_headers(&members, &map, 1)?;
            if keys != [4, FITQ_Q4K6] { require_no_dispatch(&members, &map)?; }
            Ok::<_, anyhow::Error>(plan)
        };
        let q3_half = pair(&[FITQ_Q2K3P5, 10325])?;
        assert_eq!(q3_half[LAYER].codes, [10325, FITQ_Q2K3P5]);
        assert_eq!(
            q3_half[LAYER].occupied_tiers([10325, FITQ_Q2K3P5])?,
            [true, true]
        );
        for keys in [
            [4, 10345],
            [10345, 1035],
            [1035, 10355],
            [4, 1046],
            [10355, 1046],
            [1035, 1046],
        ] {
            assert_eq!(pair(&keys)?[LAYER].occupied_tiers(keys)?, [true, true]);
        }
        for invalid in [
            &[3, 6][..],
            &[25, 10325],
            &[3, 1033],
            &[3, FITQ_Q2K3P5, 4],
            &[3, 8],
        ] {
            assert!(pair(invalid).is_err(), "{invalid:?}");
        }
        Ok(())
    }

    #[test]
    fn reject_swapped_or_retired_fitq_markers() -> Result<()> {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fitq_3p5/goldens");
        let headers = cuteafd_loader_io::read_safetensors_metadata(&root.join("up.safetensors"))?;
        let metadata: Value =
            serde_json::from_slice(&fs::read(root.join("quantize_config.json"))?)?;
        let mut modules = checked_map(&headers, &metadata)?;
        let marker = headers.iter().find(|h| h.name.ends_with(".fitq")).unwrap();
        for (code, wrong) in [(FITQ_Q2K3P5, 10325), (10325, FITQ_Q2K3P5), (2020, 1032), (2030, 1033), (2020, 2), (2030, 3)] {
            let module = modules.values_mut().next().unwrap();
            module.bits = code;
            module.tensors.get_mut("trellis").unwrap().shape[2] = trellis_width(code);
            let check = |value: usize| {
                check_payloads(std::slice::from_ref(marker), &modules, |_| {
                    Ok((value as u32).to_le_bytes().to_vec())
                })
            };
            check(code)?;
            let err = check(wrong).unwrap_err();
            assert!(
                err.to_string()
                    .contains(&format!("marker {wrong} disagrees")),
                "{err}"
            );
        }
        Ok(())
    }

    /// Sweep only metadata on the recorded H128 projection. Payload fidelity is
    /// checked separately against encoder output.
    #[test]
    fn fitq_format3_streams_charge_native_tiles_and_f32_rows() -> Result<()> {
        use cuteafd_loader_io::formats::exl3_storage::{derive_storage_map, fitq_fixed_factor, parse_storage_metadata};
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fitq_3p5/goldens");
        let config = root.join("quantize_config.json");
        let stem = "model.language_model.layers.0.mlp.experts.0.up_proj";
        for (rate, key, code, words, half) in [(2, 2020, "fitq_fq2", 32, 0x3d80_4030),
                                               (3, 2030, "fitq_fq3", 48, 0x3d98_a01c)] {
            let mut headers = cuteafd_loader_io::read_safetensors_metadata(&root.join("up.safetensors"))?;
            let mut metadata: Value = serde_json::from_slice(&fs::read(&config)?)?;
            metadata["bits"] = json!(rate);
            metadata["fitq_format"] = json!(3);
            let entry = &mut metadata["tensor_storage"][stem];
            entry["bits_per_weight"] = json!(rate);
            entry["codebook"] = json!(code);
            for h in &mut headers {
                let t = &mut entry["stored_tensors"][&h.name];
                if h.name.ends_with(".trellis") {
                    h.shape[2] = words;
                    h.byte_length = (2 * h.shape.iter().product::<usize>()) as u64;
                    t["shape"] = json!(h.shape);
                } else if h.name.ends_with(".fitq_srow") {
                    h.dtype = DType::F32;
                    h.byte_length = 4 * h.shape[0] as u64;
                    t["torch_dtype"] = json!("float32");
                }
            }
            let derived = derive_storage_map(&headers)?;
            parse_storage_metadata(&config, &serde_json::to_vec(&metadata)?, Some(&derived))?;
            let plan = plan_headers(&headers, &metadata, 1)?;
            let layer = &plan["model.language_model.layers.0.mlp"];
            assert_eq!(layer.codes, [key]);
            assert_eq!(layer.row_scales, 128 * 4);
            assert_eq!(layer.stored_bytes, 128 * 128 * rate / 8 + 2 * 256 + 128 * 4 + 4);
            assert_eq!(fitq_fixed_factor(key), Some(half));
            metadata["fitq_format"] = json!(2);
            assert!(plan_headers(&headers, &metadata, 1).is_err());
        }
        Ok(())
    }

    #[test]
    fn q3_half_identity_requires_matching_name_and_marker() -> Result<()> {
        use cuteafd_loader_io::{
            formats::{
                exl3_contract::check_routed_header_widths,
                exl3_storage::{
                    adopt_declared_codes, derive_storage_map, parse_storage_metadata, FITQ_Q3K2P5,
                },
            },
            read_safetensors_metadata,
        };
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fitq_3p5/goldens");
        let path = root.join("up.safetensors");
        let config = root.join("quantize_config.json");
        let stem = "model.language_model.layers.0.mlp.experts.0.up_proj";
        let headers = read_safetensors_metadata(&path)?;
        assert_eq!(headers.len(), 5);
        let metadata: Value = serde_json::from_slice(&fs::read(&config)?)?;
        let weights = fs::read(path)?;
        let read = |h: &SafetensorsTensorMetadata| {
            weights[h.byte_offset as usize..(h.byte_offset + h.byte_length) as usize].to_vec()
        };
        let parse = |manifest: &Value| -> Result<_> {
            let mut map = derive_storage_map(&headers)?;
            let compact =
                parse_storage_metadata(&config, &serde_json::to_vec(manifest)?, Some(&map))?;
            adopt_declared_codes(&mut map, &compact)?;
            Ok(map)
        };
        let map = parse(&metadata)?;
        assert_eq!(map[stem].bits, FITQ_Q3K2P5);
        assert_eq!(map, checked_map(&headers, &metadata)?);
        require_no_dispatch(&headers, &metadata)?;
        let baseline = plan(&headers, &metadata, 1, |h| Ok(read(h)))?;
        // Move the same projection just beyond the GLM backbone boundary.
        let draft: Value =
            serde_json::from_str(&metadata.to_string().replace(".layers.0.", ".layers.1."))?;
        let mut draft_headers = headers.clone();
        for h in &mut draft_headers {
            h.name = h.name.replace(".layers.0.", ".layers.1.");
        }
        for error in [
            plan_headers(&draft_headers, &draft, 1).unwrap_err(),
            plan(&draft_headers, &draft, 1, |h| Ok(read(h))).unwrap_err(),
        ] {
            assert!(error.to_string().contains("backbone"), "{error}");
        }
        let name = "model.language_model.layers.0.mlp";
        assert_eq!(baseline[name].codes, [FITQ_Q3K2P5]);
        for widths in [
            json!({"codebook":"fitq","expert_bits":2.5}),
            json!({"codebook":"fitq","expert_bits":3,"expert_bits_by_layer":{"0":2.5}}),
        ] {
            check_routed_header_widths(&widths, &map, 5)?;
        }
        assert!(
            check_routed_header_widths(&json!({"codebook":"fitq","expert_bits":3}), &map, 5)
                .is_err()
        );
        for (field, bad) in [
            ("bits_per_weight", json!(10325)),
            ("bits_per_weight", json!("2.5")),
            ("bits_per_weight", json!(2)),
            ("codebook", json!("fitq_q3k2")),
            ("codebook", json!("fitq_q3k2p50")),
            ("codebook", Value::Null),
        ] {
            let mut conflict = metadata.clone();
            let entry = &mut conflict["tensor_storage"][stem];
            if bad.is_null() {
                entry.as_object_mut().unwrap().remove(field);
            } else {
                entry[field] = bad;
            }
            assert!(parse(&conflict).is_err());
            assert!(plan_headers(&headers, &conflict, 1).is_err());
        }
        let mut legacy = metadata.clone();
        legacy["tensor_storage"][stem]["codebook"] = json!("fitq_t2p5");
        assert!(parse(&legacy).is_err());
        assert!(plan_headers(&headers, &legacy, 1).is_err());
        let mismatch = plan(&headers, &metadata, 1, |h| {
            Ok(if h.name.ends_with(".fitq") {
                25u32.to_le_bytes().to_vec()
            } else {
                read(h)
            })
        })
        .unwrap_err();
        ensure!(mismatch.to_string().contains("marker 25 disagrees"));
        Ok(())
    }
}
