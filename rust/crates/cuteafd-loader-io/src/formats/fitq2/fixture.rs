//! Metadata fixture generator. Sparse files provide extents only, never numeric references.
use super::*;
use serde_json::json;
pub const VERSION: &str = "2.0";
use std::{
    fs::{self, File},
    io::Write,
};

pub fn generate(dir: &Path, split: bool) -> Value {
    generate_with(dir, split, |_| {})
}
pub(super) fn generate_with(dir: &Path, split: bool, edit: impl Fn(&mut Value)) -> Value {
    generate_shape(dir, split, 128, edit)
}

/// A packed matrix with enough output rows to split both gate and up on TP2.
pub fn generate_fused(dir: &Path) -> Value {
    generate_shape(dir, true, 512, |_| {})
}

fn generate_shape(dir: &Path, split: bool, n: usize, edit: impl Fn(&mut Value)) -> Value {
    let names = json!({"embedding":"embed_tokens","head":"lm_head","layers":"model.layers","experts":"experts"});
    let mut tensors = json!({
        "model.layers.0.q_proj.weight":{"kind":"packed","layer":0,"role":"q_proj","shape":[n,256],"shard":0,"parts":{"streams":"a","s_row":"b","out_signs":"c"},"rot_in":128,"rot_out":128,"sign_in":"input","tile_order":"input_major","code":"fq6","effort":"default","unit":f32::from_bits(0x3d116618) as f64},
        "model.layers.0.k_proj.weight":{"kind":"plain8","layer":0,"role":"k_proj","shape":[128,256],"shard":0,"parts":{"u8":"d","s_row":"e","out_signs":"f"},"rot_in":128,"rot_out":128,"sign_in":"input"},
        "input":{"kind":"signs","n":256,"block":128,"shape":[256],"layer":0,"role":"signs","shard":0,"parts":{"bits":"g"}},
        "model.norm.weight":{"kind":"exact","dtype":"BF16","shape":[256],"layer":-1,"role":"norm","shard":0,"parts":{"data":"h"}}
    });
    if split {
        tensors["model.norm.weight"]["shard"] = 1.into();
    }
    let mut shards = Vec::new();
    let mut map = json!({});
    for i in 0..=usize::from(split) {
        let name = if split {
            format!("model-0000{}-of-00002.safetensors", i + 1)
        } else {
            "model.safetensors".into()
        };
        let mut header = json!({"__metadata__":{"format":"fitq","version":VERSION,"tile_order":"input_major","manifest":MANIFEST}});
        let mut end = 0usize;
        for (key, dtype, shape, len) in [
            ("a", "U32", vec![16, n / 16, 48], n * 192),
            ("b", "F32", vec![n], n * 4),
            ("d", "U8", vec![128, 256], 32768),
            ("e", "F32", vec![128], 512),
            ("h", "BF16", vec![256], 512),
            ("c", "U32", vec![n / 32], n / 8),
            ("f", "U32", vec![4], 16),
            ("g", "U32", vec![8], 32),
        ] {
            if usize::from(key == "h" && split) != i {
                continue;
            }
            header[key] = json!({"dtype":dtype,"shape":shape,"data_offsets":[end,end+len]});
            map[key] = name.clone().into();
            end += len;
        }
        let mut offset = 256;
        loop {
            let bytes = (end + offset).next_multiple_of(16384);
            header["__fitq_shard_pad"] =
                json!({"dtype":"U8","shape":[bytes-end-offset],"data_offsets":[end,bytes-offset]});
            if serde_json::to_vec(&header).unwrap().len() + 8 > offset {
                offset += 256;
                continue;
            }
            edit(&mut header);
            let mut raw = serde_json::to_vec(&header).unwrap();
            assert!(raw.len() <= offset - 8);
            raw.resize(offset - 8, b' ');
            let mut f = File::create(dir.join(&name)).unwrap();
            f.write_all(&(raw.len() as u64).to_le_bytes()).unwrap();
            f.write_all(&raw).unwrap();
            f.set_len(bytes as u64).unwrap();
            shards.push(
                json!({"file":name,"bytes":bytes,"data_offset":offset,"sha256":"0".repeat(64)}),
            );
            break;
        }
    }
    let root = json!({"format":"FITQ","version":2,"tile_order":"input_major","meta":{"snapshot":VERSION,"partial":null,"names":names,"shards":shards,"weights_sha256":"fixture-identity"},"tensors":tensors});
    fs::write(dir.join(MANIFEST), serde_json::to_vec(&root).unwrap()).unwrap();
    fs::write(
        dir.join(INDEX),
        json!({"metadata":{},"weight_map":map}).to_string(),
    )
    .unwrap();
    fs::write(dir.join("config.json"),json!({"model_type":"qwen4_moe","num_hidden_layers":1,"quantization_config":{"quant_method":"fitq","version":VERSION,"manifest":MANIFEST,"tile_order":"input_major"}}).to_string()).unwrap();
    root
}

/// Deterministic non-zero byte pattern for synthetic FITQ 2.0 fixture payloads
/// (never all-zero; includes negative FP32 row scales as allowed by FITQ 2.0 R8).
pub fn patterned_bytes(seed: u64, dtype: &str, byte_len: usize) -> Vec<u8> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_1234_5678;
    let mut next_u32 = || -> u32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let x = ((state >> 32) as u32) ^ (state as u32);
        if x == 0 { 0x1357_9BDF } else { x }
    };
    let mut out = Vec::with_capacity(byte_len);
    match dtype {
        "F32" => {
            assert_eq!(byte_len % 4, 0);
            for i in 0..byte_len / 4 {
                let mag = 0.0625f32 + ((next_u32() & 0x3FF) as f32) / 512.0;
                // Deliberately include negative normal row scales (valid in FITQ 2.0 R8).
                let val = if i % 5 == 0 { -mag } else { mag };
                out.extend_from_slice(&val.to_le_bytes());
            }
        }
        "BF16" => {
            assert_eq!(byte_len % 2, 0);
            for i in 0..byte_len / 2 {
                let bits = 0x3F00u16.wrapping_add(((next_u32() as usize + i) % 127) as u16);
                out.extend_from_slice(&bits.to_le_bytes());
            }
        }
        "U32" => {
            assert_eq!(byte_len % 4, 0);
            for _ in 0..byte_len / 4 {
                out.extend_from_slice(&next_u32().to_le_bytes());
            }
        }
        _ => {
            for _ in 0..byte_len {
                let b = (next_u32() & 0xFF) as u8;
                out.push(if b == 0 { 1 } else { b });
            }
        }
    }
    out
}

/// Write non-zero deterministic payloads into every tensor part of a generated
/// FITQ 2.0 fixture directory, returning the map `physical_part_name -> raw_bytes`.
pub fn populate_patterned_fixture(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    use std::io::{Seek, SeekFrom};
    let manifest_bytes = fs::read(dir.join(MANIFEST)).unwrap();
    let index_bytes = fs::read(dir.join(INDEX)).unwrap();
    let parsed = Manifest::read(dir, &manifest_bytes, &index_bytes, None).unwrap();
    let mut raw_by_part = BTreeMap::new();
    let mut seed = 1u64;
    for (rec_name, rec) in &parsed.records {
        let mut f = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(dir.join(&rec.shard))
            .unwrap();
        for (field, meta) in &rec.parts {
            let dtype = match meta.dtype {
                cuteafd_core::DType::F32 => "F32",
                cuteafd_core::DType::Bf16 => "BF16",
                _ if matches!(field.as_str(), "streams" | "bits" | "out_signs") => "U32",
                _ => "U8",
            };
            let bytes = patterned_bytes(
                seed ^ rec_name.len() as u64 ^ (field.len() as u64).rotate_left(17),
                dtype,
                meta.byte_length as usize,
            );
            f.seek(SeekFrom::Start(meta.byte_offset)).unwrap();
            f.write_all(&bytes).unwrap();
            raw_by_part.insert(meta.name.clone(), bytes);
            seed = seed.wrapping_add(1);
        }
    }
    raw_by_part
}

/// Specification of one synthetic linear projection in a rich FITQ 2.0 test checkpoint.
#[derive(Debug, Clone)]
pub struct FixtureLinearSpec {
    pub record_name: String,
    pub layer: i64,
    pub role: String,
    pub shape: [usize; 2],
    pub code: String,
    pub sign_in: String,
    pub shard: usize,
}

/// Build a full, spec-valid FITQ 2.0 synthetic checkpoint (single-file or multi-shard)
/// with opaque physical part keys (`p0`, `p1`, ... — never HF suffixes!), arbitrary dense
/// and routed projections (including single-code `fq6`, mixed tiers `fq4`+`fq6`, fused
/// `gate_up`, ungated `up`+`down`), exact tensors, shared `signs` records, and non-zero
/// deterministic payloads. Returns `(manifest_json, physical_part_name -> raw_bytes)`.
pub fn generate_custom_checkpoint(
    dir: &Path,
    shards_count: usize,
    num_hidden_layers: usize,
    a8_block_size: Option<Option<u64>>,
    signs: &[(&str, usize, i64, usize)],
    linears: &[FixtureLinearSpec],
    exacts: &[(&str, &str, Vec<usize>, i64, &str, usize)],
) -> (Value, BTreeMap<String, Vec<u8>>) {
    assert!(shards_count >= 1);
    let names = json!({
        "embedding": "embed_tokens",
        "head": "lm_head",
        "layers": "model.layers",
        "experts": "experts"
    });
    let mut tensors = serde_json::Map::new();
    struct PhysicalSpec {
        shard: usize,
        key: String,
        dtype: String,
        shape: Vec<usize>,
        len: usize,
        align256: bool,
    }
    let mut phys = Vec::<PhysicalSpec>::new();
    let mut next_part = 0usize;
    let mut alloc_key = || -> String {
        let k = format!("p{next_part}");
        next_part += 1;
        k
    };
    for &(name, n, layer, shard) in signs {
        assert!(shard < shards_count);
        let bits_key = alloc_key();
        phys.push(PhysicalSpec {
            shard,
            key: bits_key.clone(),
            dtype: "U32".into(),
            shape: vec![n / 32],
            len: n / 8,
            align256: (n / 8) >= 256,
        });
        tensors.insert(
            name.into(),
            json!({
                "kind": "signs",
                "n": n,
                "block": 128,
                "shape": [n],
                "layer": layer,
                "role": "signs",
                "shard": shard,
                "parts": { "bits": bits_key }
            }),
        );
    }
    for spec in linears {
        assert!(spec.shard < shards_count);
        let [n, k] = spec.shape;
        let s_row_key = alloc_key();
        let out_signs_key = alloc_key();
        phys.push(PhysicalSpec {
            shard: spec.shard,
            key: s_row_key.clone(),
            dtype: "F32".into(),
            shape: vec![n],
            len: n * 4,
            align256: true,
        });
        phys.push(PhysicalSpec {
            shard: spec.shard,
            key: out_signs_key.clone(),
            dtype: "U32".into(),
            shape: vec![n / 32],
            len: n / 8,
            align256: (n / 8) >= 256,
        });
        if spec.code == "plain8" {
            let u8_key = alloc_key();
            phys.push(PhysicalSpec {
                shard: spec.shard,
                key: u8_key.clone(),
                dtype: "U8".into(),
                shape: vec![n, k],
                len: n * k,
                align256: true,
            });
            tensors.insert(
                spec.record_name.clone(),
                json!({
                    "kind": "plain8",
                    "layer": spec.layer,
                    "role": spec.role,
                    "shape": [n, k],
                    "shard": spec.shard,
                    "parts": {
                        "u8": u8_key,
                        "s_row": s_row_key,
                        "out_signs": out_signs_key
                    },
                    "rot_in": 128,
                    "rot_out": 128,
                    "sign_in": spec.sign_in
                }),
            );
        } else {
            let (_, words, unit_bits) = code(&spec.code).expect("supported FITQ 2.0 fixture code");
            let streams_key = alloc_key();
            let streams_len = (k / 16) * (n / 16) * words * 4;
            phys.push(PhysicalSpec {
                shard: spec.shard,
                key: streams_key.clone(),
                dtype: "U32".into(),
                shape: vec![k / 16, n / 16, words],
                len: streams_len,
                align256: true,
            });
            tensors.insert(
                spec.record_name.clone(),
                json!({
                    "kind": "packed",
                    "layer": spec.layer,
                    "role": spec.role,
                    "shape": [n, k],
                    "shard": spec.shard,
                    "parts": {
                        "streams": streams_key,
                        "s_row": s_row_key,
                        "out_signs": out_signs_key
                    },
                    "rot_in": 128,
                    "rot_out": 128,
                    "sign_in": spec.sign_in,
                    "tile_order": "input_major",
                    "code": spec.code,
                    "effort": "default",
                    "unit": f32::from_bits(unit_bits) as f64
                }),
            );
        }
    }
    for (name, dtype, shape, layer, role, shard) in exacts {
        assert!(*shard < shards_count);
        let elem = match *dtype {
            "U8" | "I8" | "BOOL" | "F8_E4M3" | "F8_E5M2" => 1,
            "U16" | "I16" | "F16" | "BF16" => 2,
            "U32" | "I32" | "F32" => 4,
            "U64" | "I64" | "F64" => 8,
            other => panic!("unsupported fixture exact dtype {other}"),
        };
        let len: usize = shape.iter().product::<usize>() * elem;
        let data_key = alloc_key();
        phys.push(PhysicalSpec {
            shard: *shard,
            key: data_key.clone(),
            dtype: (*dtype).into(),
            shape: shape.clone(),
            len,
            align256: len >= 256,
        });
        tensors.insert(
            (*name).into(),
            json!({
                "kind": "exact",
                "dtype": dtype,
                "shape": shape,
                "layer": layer,
                "role": role,
                "shard": shard,
                "parts": { "data": data_key }
            }),
        );
    }

    let mut shards = Vec::new();
    let mut weight_map = serde_json::Map::new();
    for shard_idx in 0..shards_count {
        let filename = if shards_count == 1 {
            "model.safetensors".into()
        } else {
            format!("model-{:05}-of-{:05}.safetensors", shard_idx + 1, shards_count)
        };
        let mut header = json!({
            "__metadata__": {
                "format": "fitq",
                "version": VERSION,
                "tile_order": "input_major",
                "manifest": MANIFEST
            }
        });
        let mut end = 0usize;
        let mut pad_idx = 0usize;
        // Group aligned large tensors first, then small tensors at shard end (F2 spec).
        let mut shard_parts: Vec<&PhysicalSpec> =
            phys.iter().filter(|p| p.shard == shard_idx).collect();
        shard_parts.sort_by_key(|p| (!p.align256, p.key.clone()));
        for p in shard_parts {
            if p.align256 && end % 256 != 0 {
                let pad_len = 256 - (end % 256);
                header[format!("__fitq_pad_{pad_idx}")] = json!({
                    "dtype": "U8",
                    "shape": [pad_len],
                    "data_offsets": [end, end + pad_len]
                });
                pad_idx += 1;
                end += pad_len;
            }
            header[&p.key] = json!({
                "dtype": p.dtype,
                "shape": p.shape,
                "data_offsets": [end, end + p.len]
            });
            weight_map.insert(p.key.clone(), filename.clone().into());
            end += p.len;
        }
        let mut offset = 256usize;
        loop {
            let bytes = (end + offset).next_multiple_of(16384);
            let pad_tail = bytes - end - offset;
            if pad_tail > 0 {
                header["__fitq_shard_pad"] = json!({
                    "dtype": "U8",
                    "shape": [pad_tail],
                    "data_offsets": [end, bytes - offset]
                });
            } else {
                header.as_object_mut().unwrap().remove("__fitq_shard_pad");
            }
            let raw_len = serde_json::to_vec(&header).unwrap().len();
            if raw_len + 8 > offset {
                offset += 256;
                continue;
            }
            let mut raw = serde_json::to_vec(&header).unwrap();
            raw.resize(offset - 8, b' ');
            let mut f = File::create(dir.join(&filename)).unwrap();
            f.write_all(&(raw.len() as u64).to_le_bytes()).unwrap();
            f.write_all(&raw).unwrap();
            f.set_len(bytes as u64).unwrap();
            shards.push(json!({
                "file": filename,
                "bytes": bytes,
                "data_offset": offset,
                "sha256": "0".repeat(64)
            }));
            break;
        }
    }

    let mut meta = json!({
        "snapshot": VERSION,
        "partial": null,
        "names": names,
        "shards": shards,
        "weights_sha256": "custom-fixture-identity"
    });
    if let Some(a8) = a8_block_size {
        meta["a8_block_size"] = match a8 {
            None => Value::Null,
            Some(v) => json!(v),
        };
    }
    let root = json!({
        "format": "FITQ",
        "version": 2,
        "tile_order": "input_major",
        "meta": meta,
        "tensors": tensors
    });
    fs::write(dir.join(MANIFEST), serde_json::to_vec(&root).unwrap()).unwrap();
    fs::write(
        dir.join(INDEX),
        json!({"metadata": {}, "weight_map": weight_map}).to_string(),
    )
    .unwrap();
    fs::write(
        dir.join("config.json"),
        json!({
            "model_type": "qwen4_moe",
            "num_hidden_layers": num_hidden_layers,
            "quantization_config": {
                "quant_method": "fitq",
                "version": VERSION,
                "manifest": MANIFEST,
                "tile_order": "input_major"
            }
        })
        .to_string(),
    )
    .unwrap();
    let raw = populate_patterned_fixture(dir);
    (root, raw)
}
