//! Metadata fixture generator. Sparse files provide extents only, never numeric references.
use super::*;
use crate::formats::exl3_storage::fitq_low_code;
use rayon::prelude::*;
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
    let parsed = Manifest::read(dir, Forms::default(), &manifest_bytes, &index_bytes, None).unwrap();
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
    /// A FITQ 2.0 code or `plain8`, or [`UNROTATED_HEAD`].
    pub code: String,
    pub sign_in: String,
    pub shard: usize,
}

/// `plain8` without output rotation, which only a head may have.
pub const UNROTATED_HEAD: &str = "plain8 rot_out=1";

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
    let root = generate_sparse_checkpoint(dir, shards_count, num_hidden_layers, a8_block_size, signs, linears, exacts);
    (root, populate_patterned_fixture(dir))
}

/// Same headers and extents without materializing multi-GiB data for admission tests.
pub fn generate_sparse_checkpoint(
    dir: &Path,
    shards_count: usize,
    num_hidden_layers: usize,
    a8_block_size: Option<Option<u64>>,
    signs: &[(&str, usize, i64, usize)],
    linears: &[FixtureLinearSpec],
    exacts: &[(&str, &str, Vec<usize>, i64, &str, usize)],
) -> Value {
    assert!(shards_count >= 1);
    let names = json!({
        "embedding": "embed_tokens",
        "head": linears.iter().find(|l| l.code == UNROTATED_HEAD).map_or("lm_head", |l| l.record_name.as_str()),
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
        let rotated = spec.code != UNROTATED_HEAD;
        let out_signs_key = alloc_key();
        phys.push(PhysicalSpec {
            shard: spec.shard,
            key: s_row_key.clone(),
            dtype: "F32".into(),
            shape: vec![n],
            len: n * 4,
            align256: true,
        });
        if rotated {
            phys.push(PhysicalSpec {
                shard: spec.shard,
                key: out_signs_key.clone(),
                dtype: "U32".into(),
                shape: vec![n / 32],
                len: n / 8,
                align256: (n / 8) >= 256,
            });
        }
        if spec.code == "plain8" || !rotated {
            let u8_key = alloc_key();
            phys.push(PhysicalSpec {
                shard: spec.shard,
                key: u8_key.clone(),
                dtype: "U8".into(),
                shape: vec![n, k],
                len: n * k,
                align256: true,
            });
            let mut parts = json!({ "u8": u8_key, "s_row": s_row_key });
            if rotated {
                parts["out_signs"] = out_signs_key.into();
            }
            tensors.insert(
                spec.record_name.clone(),
                json!({
                    "kind": "plain8",
                    "layer": spec.layer,
                    "role": spec.role,
                    "shape": [n, k],
                    "shard": spec.shard,
                    "parts": parts,
                    "rot_in": 128,
                    "rot_out": if rotated { 128 } else { 1 },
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
    let mut weight_map = Vec::<u8>::with_capacity(phys.len() * 48 + 32);
    weight_map.extend_from_slice(br#"{"metadata":{},"weight_map":{"#);
    let mut wm_first = true;
    for shard_idx in 0..shards_count {
        let filename = if shards_count == 1 {
            "model.safetensors".into()
        } else {
            format!("model-{:05}-of-{:05}.safetensors", shard_idx + 1, shards_count)
        };
        let filename_json = serde_json::to_string(&filename).unwrap();
        let mut raw = Vec::<u8>::with_capacity(phys.len() * 96 + 256);
        raw.extend_from_slice(br#"{"__metadata__":{"format":"fitq","version":"#);
        raw.extend_from_slice(serde_json::to_string(VERSION).unwrap().as_bytes());
        raw.extend_from_slice(br#","tile_order":"input_major","manifest":"#);
        raw.extend_from_slice(serde_json::to_string(MANIFEST).unwrap().as_bytes());
        raw.push(b'}');
        let mut end = 0usize;
        let mut pad_idx = 0usize;
        // Group aligned large tensors first, then small tensors at shard end (F2 spec).
        let mut shard_parts: Vec<&PhysicalSpec> =
            phys.iter().filter(|p| p.shard == shard_idx).collect();
        shard_parts.sort_by_key(|p| (!p.align256, p.key.as_str()));
        for p in shard_parts {
            if p.align256 && end % 256 != 0 {
                let pad_len = 256 - (end % 256);
                let _ = write!(
                    raw,
                    r#","__fitq_pad_{pad_idx}":{{"dtype":"U8","shape":[{pad_len}],"data_offsets":[{end},{}]}}"#,
                    end + pad_len
                );
                pad_idx += 1;
                end += pad_len;
            }
            raw.push(b',');
            serde_json::to_writer(&mut raw, &p.key).unwrap();
            raw.extend_from_slice(br#":{"dtype":"#);
            serde_json::to_writer(&mut raw, &p.dtype).unwrap();
            raw.extend_from_slice(br#","shape":"#);
            serde_json::to_writer(&mut raw, &p.shape).unwrap();
            let _ = write!(raw, r#","data_offsets":[{end},{}]}}"#, end + p.len);
            if !wm_first {
                weight_map.push(b',');
            }
            wm_first = false;
            serde_json::to_writer(&mut weight_map, &p.key).unwrap();
            weight_map.push(b':');
            weight_map.extend_from_slice(filename_json.as_bytes());
            end += p.len;
        }
        raw.push(b'}');
        let base_len = raw.len();
        let mut offset = (base_len + 8).next_multiple_of(256);
        let bytes = loop {
            let bytes = (end + offset).next_multiple_of(16384);
            let pad_tail = bytes - end - offset;
            let pad_entry = if pad_tail > 0 {
                format!(
                    r#","__fitq_shard_pad":{{"dtype":"U8","shape":[{pad_tail}],"data_offsets":[{end},{}]}}"#,
                    bytes - offset
                )
            } else {
                String::new()
            };
            if base_len + pad_entry.len() + 8 <= offset {
                if !pad_entry.is_empty() {
                    raw.pop();
                    raw.extend_from_slice(pad_entry.as_bytes());
                    raw.push(b'}');
                }
                break bytes;
            }
            offset += 256;
        };
        if offset - 8 - raw.len() >= 256 {
            raw.pop();
            raw.resize(offset - 9, b' ');
            raw.push(b'}');
        }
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
    }
    weight_map.extend_from_slice(b"}}");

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
    fs::write(dir.join(INDEX), &weight_map).unwrap();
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
    root
}

/// Word `i` of a payload. `quantization/tests/test_mcq_fitq2.py` uses the same formula for the golden rows.
pub fn payload_word(seed: u32, i: u32) -> u32 {
    let x = ((i + 1).wrapping_mul(0x9e37_79b1) ^ seed.wrapping_mul(0x85eb_ca6b)).wrapping_mul(0xc2b2_ae35);
    x ^ x >> 15
}

/// Row scale `i`, negative for every fifth row.
pub fn payload_scale(i: usize) -> f32 {
    let scale = 0.25 + (i % 7) as f32 * 0.125;
    if i % 5 == 0 { -scale } else { scale }
}

/// One stored tensor of a record: field, dtype, shape and bytes.
pub struct PartSpec(pub &'static str, pub &'static str, pub Vec<usize>, pub Vec<u8>);

fn u32_part(field: &'static str, shape: Vec<usize>, seed: u32) -> PartSpec {
    let words = shape.iter().product::<usize>() as u32;
    PartSpec(field, "U32", shape, (0..words).flat_map(|i| payload_word(seed, i).to_le_bytes()).collect())
}

/// The input-sign record of `n` values; unused high bits are zero.
pub fn signs_record(n: usize, block: usize, seed: u32) -> (Value, Vec<PartSpec>) {
    let mut part = u32_part("bits", vec![n.div_ceil(32)], seed);
    for i in n..part.3.len() * 8 {
        part.3[i / 8] &= !(1 << (i % 8));
    }
    (json!({"kind":"signs","role":"signs","n":n,"block":block,"shape":[n]}), vec![part])
}

/// A linear record of any rotation without its bytes; `code` is a FITQ 2.0 name or `plain8`. Without an input
/// rotation it links to no signs.
pub fn linear_extents(
    code_name: &str,
    [n, k]: [usize; 2],
    [rot_in, rot_out]: [usize; 2],
    sign_in: &str,
) -> (Value, Vec<PartSpec>) {
    let mut record = json!({"role":"proj","shape":[n,k],"rot_in":rot_in,"rot_out":rot_out,
        "sign_in":(rot_in > 1).then_some(sign_in)});
    let mut parts = vec![PartSpec("s_row", "F32", vec![n], Vec::new())];
    if rot_out > 1 {
        parts.push(PartSpec("out_signs", "U32", vec![n.div_ceil(32)], Vec::new()));
    }
    if code_name == "plain8" {
        record["kind"] = "plain8".into();
        parts.push(PartSpec("u8", "U8", vec![n, k], Vec::new()));
    } else {
        let (_, words, unit) = code(code_name).unwrap();
        for (field, value) in [("kind", json!("packed")), ("code", json!(code_name)), ("effort", json!("1x")),
            ("tile_order", json!("input_major")), ("unit", json!(f64::from(f32::from_bits(unit))))] {
            record[field] = value;
        }
        parts.push(PartSpec("streams", "U32", vec![k / 16, n / 16, words], Vec::new()));
    }
    (record, parts)
}

/// [`linear_extents`] with deterministic bytes.
pub fn linear_record(
    code_name: &str,
    [n, k]: [usize; 2],
    [rot_in, rot_out]: [usize; 2],
    sign_in: &str,
    seed: u32,
) -> (Value, Vec<PartSpec>) {
    let (record, mut parts) = linear_extents(code_name, [n, k], [rot_in, rot_out], sign_in);
    for part in &mut parts {
        part.3 = match part.0 {
            "s_row" => (0..n).flat_map(|i| payload_scale(i).to_le_bytes()).collect(),
            "out_signs" => signs_record(n, rot_out, seed + 1).1.remove(0).3,
            "u8" => u32_part("u8", vec![n * k / 4], seed).3,
            _ => u32_part("streams", part.2.clone(), seed).3,
        };
    }
    (record, parts)
}

/// The 256 values of a tile in a code below 2 bits, output-major: value `p` is output `p / 16`, input `p % 16`. The
/// engine has no host decoder of these codes; stock FITQ's reader gives the same (`tests/fixtures/fitq2_low_dense`).
pub fn low_tile(code: &str, words: &[u32]) -> Vec<u8> {
    const K0: [u32; 4] = [0xa4b0_a0d3, 0x56a3_8bfb, 0x67bc_822d, 0xed74_4423];
    const K1: [u32; 4] = [0xca26_0199, 0xe0a3_bae7, 0x3054_1ca5, 0x6764_aa37];
    let (values, step) = match code {
        "fq0p5" => (16, 8), "fq0p75" => (16, 12), "fq1" => (8, 8), "fq1p25" => (8, 10), "fq1p5" => (8, 12), "fq1p75" => (4, 7),
        _ => panic!("{code} is not below 2 bits"),
    };
    let ring = 32 * words.len();
    assert_eq!(ring, 256 / values * step, "{code}");
    let mut out = Vec::with_capacity(256);
    for t in 0..256 / values {
        // The state is the 32 bits of the ring that end with this step's, the first one highest.
        let start = (step * (t + 1) + ring - 32) % ring;
        let pair = u64::from(words[start / 32]) << 32 | u64::from(words[(start / 32 + 1) % words.len()]);
        let state = (pair >> (32 - start % 32)) as u32;
        let (a, b) = (state.wrapping_mul(K0[t % 4]), state.wrapping_mul(K1[t % 4]));
        for quad in 0..values / 4 {
            let four = match code {
                "fq0p5" => a >> (2 * quad) & 0x0303_0303,
                "fq0p75" => (a - (a >> 1 & 0x5555_5555)) >> (2 * quad) & 0x0303_0303,
                "fq1" => a >> (4 * quad) & 0x0f0f_0f0f,
                _ => {
                    let x = [a, b][quad];
                    x.wrapping_sub(15u32.wrapping_mul(x >> 4 & 0x0f0f_0f0f))
                }
            };
            out.extend(four.to_le_bytes());
        }
    }
    out
}

/// Refuses a matrix without whole blocks of 128, and inputs that are not whole rows.
fn whole_rows([n, k]: [usize; 2], x: &[f32]) -> Result<()> {
    ensure!(n > 0 && k > 0 && n % 128 == 0 && k % 128 == 0 && !x.is_empty() && x.len() % k == 0, "{} inputs for a [{n}, {k}] matrix", x.len());
    Ok(())
}

/// The outputs `[rows, N]` of a matrix in a code below 2 bits with both rotations, for the inputs `x`, `[rows, K]`.
/// `parts` are the stored bytes of its `streams` and `s_row`, of its input signs and of its `out_signs`.
pub fn low_outputs(code_name: &str, [n, k]: [usize; 2], [streams, s_row, inputs, outputs]: [&[u8]; 4], x: &[f32]) -> Result<Vec<f32>> {
    whole_rows([n, k], x)?;
    let (_, words, unit) = code(code_name)?;
    let (found, wanted) = ([streams, s_row, inputs, outputs].map(<[u8]>::len), [n / 16 * (k / 16) * words * 4, n * 4, k / 8, n / 8]);
    ensure!(found == wanted, "a [{n}, {k}] matrix in {code_name} has parts of {found:?} bytes, not {wanted:?}");
    let centre = match code_name { "fq0p5" => 1.5, "fq0p75" => 1.0, "fq1" => 7.5, _ => 15.0 };
    let flips = unpack_signs(inputs, k)?;
    let x: Vec<f32> = x.chunks_exact(k).flat_map(|x| {
        let x = x.iter().zip(&flips).map(|(x, flip)| x * f32::from(*flip)).collect::<Vec<_>>();
        x.chunks_exact(128).flat_map(hadamard).collect::<Vec<_>>()
    }).collect();
    let word = |i: usize| u32::from_le_bytes(streams[4 * i..][..4].try_into().unwrap());
    let sums = (0..n / 16).into_par_iter().flat_map_iter(|band| {
        let mut sums = vec![0f32; 16 * x.len() / k];
        let rows = x.len() / k;
        for column in 0..k / 16 {
            // The file has all output tiles of the first 16 inputs, then those of the next.
            let first = (column * (n / 16) + band) * words;
            let tile = low_tile(code_name, &(first..first + words).map(word).collect::<Vec<_>>());
            for (output, values) in tile.chunks_exact(16).enumerate() {
                for row in 0..rows {
                    sums[output * rows + row] += values.iter().zip(&x[row * k + column * 16..]).map(|(q, x)| (f32::from(*q) - centre) * x).sum::<f32>();
                }
            }
        }
        for (output, sums) in sums.chunks_exact_mut(rows).enumerate() {
            let scale = f32::from_le_bytes(s_row[4 * (band * 16 + output)..][..4].try_into().unwrap()) * f32::from_bits(unit);
            sums.iter_mut().for_each(|sum| *sum *= scale);
        }
        sums
    }).collect::<Vec<_>>();
    Ok(rotate_outputs(&sums, &unpack_signs(outputs, n)?))
}

fn hadamard(block: &[f32]) -> Vec<f32> {
    (0..128).map(|i| (0..128).map(|j: usize| if (i & j).count_ones() % 2 == 0 { block[j] } else { -block[j] }).sum::<f32>() / 128f32.sqrt()).collect()
}

/// `sums` is `[N, rows]`, before the output rotation; the result is `[rows, N]`.
fn rotate_outputs(sums: &[f32], flips: &[i8]) -> Vec<f32> {
    let rows = sums.len() / flips.len();
    (0..rows).flat_map(|row| flips.chunks_exact(128).enumerate().flat_map(move |(block, flips)| {
        let sums = (0..128).map(|j| sums[(block * 128 + j) * rows + row]).collect::<Vec<_>>();
        hadamard(&sums).into_iter().zip(flips).map(|(out, flip)| out * f32::from(*flip)).collect::<Vec<_>>()
    })).collect()
}

/// The rows of outputs `[rows, N]` that [`linear_record`]`(code, shape, [128, 128], signs, seed)` with the input signs
/// [`signs_record`]`(K, 128, sign_seed)` gives for the inputs `x`, `[rows, K]`. The matrix comes from [`Bf16Rows`], or
/// below 2 bits from [`low_outputs`], so from no program of a card. `dir` is an empty folder for its package.
pub fn linear_outputs(dir: &Path, code: &str, shape: [usize; 2], [sign_seed, seed]: [u32; 2], x: &[f32]) -> Result<Vec<f32>> {
    const NAME: &str = "lm_head.weight";
    const BAND: usize = 1024;
    let [n, k] = shape;
    whole_rows(shape, x)?;
    if slots::FITQ2_CODE_LADDER.iter().any(|&(name, marker)| name == code && fitq_low_code(marker)) {
        let (_, parts) = linear_record(code, shape, [128, 128], "HEAD.in", seed);
        let part = |field: &str| parts.iter().find(|part| part.0 == field).unwrap().3.as_slice();
        return low_outputs(code, shape, [part("streams"), part("s_row"), &signs_record(k, 128, sign_seed).1[0].3, part("out_signs")], x);
    }
    write_package(dir, json!({}), vec![
        ("HEAD.in", -1, signs_record(k, 128, sign_seed)),
        (NAME, -1, linear_record(code, shape, [128, 1], "HEAD.in", seed)),
    ], |_| {});
    let matrix = Bf16Rows::open(dir, &open_package(dir, EVERY_FORM)?, NAME)?;
    let flips = unpack_signs(&signs_record(n, 128, seed + 1).1[0].3, n)?;
    // One band of outputs, `[outputs, rows]`, before the output rotation.
    let band = |start: usize| -> Result<Vec<f32>> {
        let range = start..n.min(start + BAND);
        let mut bytes = vec![0; range.len() * k * 2];
        matrix.read_into(range, &mut bytes)?;
        let weights: Vec<f32> = bytes.chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)).collect();
        Ok(weights.chunks_exact(k).flat_map(|w| x.chunks_exact(k).map(|x| {
            let mut sums = [0f32; 16];
            for (w, x) in w.chunks_exact(16).zip(x.chunks_exact(16)) {
                for lane in 0..16 { sums[lane] += w[lane] * x[lane]; }
            }
            sums.iter().sum::<f32>()
        })).collect())
    };
    let bands = (0..n).step_by(BAND).collect::<Vec<_>>().into_par_iter().map(band).collect::<Result<Vec<_>>>()?;
    Ok(rotate_outputs(&bands.concat(), &flips))
}

/// The matrix `[N, K]` behind [`linear_outputs`], row by row.
pub fn linear_matrix(dir: &Path, code: &str, shape: [usize; 2], [sign_seed, seed]: [u32; 2]) -> Result<Vec<f32>> {
    const NAME: &str = "lm_head.weight";
    let [n, k] = shape;
    ensure!(n > 0 && k > 0 && n % 128 == 0 && k % 128 == 0, "a [{n}, {k}] matrix has no whole blocks");
    write_package(dir, json!({}), vec![
        ("HEAD.in", -1, signs_record(k, 128, sign_seed)),
        (NAME, -1, linear_record(code, shape, [128, 1], "HEAD.in", seed)),
    ], |_| {});
    let matrix = Bf16Rows::open(dir, &open_package(dir, EVERY_FORM)?, NAME)?;
    let flips = unpack_signs(&signs_record(n, 128, seed + 1).1[0].3, n)?;
    let mut out = vec![0f32; n * k];
    out.par_chunks_exact_mut(128 * k).enumerate().try_for_each(|(block, rows)| -> Result<()> {
        let mut bytes = vec![0; rows.len() * 2];
        matrix.read_into(block * 128..(block + 1) * 128, &mut bytes)?;
        for (value, b) in rows.iter_mut().zip(bytes.chunks_exact(2)) {
            *value = f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16);
        }
        // The output rotation, over all inputs at once.
        for half in [64, 32, 16, 8, 4, 2, 1] {
            for pair in rows.chunks_exact_mut(2 * half * k) {
                let (a, b) = pair.split_at_mut(half * k);
                for (a, b) in a.iter_mut().zip(b) { (*a, *b) = (*a + *b, *a - *b); }
            }
        }
        for (row, values) in rows.chunks_exact_mut(k).enumerate() {
            let factor = flips[block * 128 + row] as f32 / 128f32.sqrt();
            for value in values { *value *= factor; }
        }
        Ok(())
    })?;
    Ok(out)
}

/// Write a one-shard package: part names, 256-byte alignment and padding as a FITQ 2.0 writer lays them out.
/// A part without bytes gets its extent only, as a hole in the file, so a package can have full-size matrices.
/// `edit` changes the manifest, `config` is `config.json` without the FITQ 2.0 block.
pub fn write_package(
    dir: &Path,
    config: Value,
    records: Vec<(impl AsRef<str>, i64, (Value, Vec<PartSpec>))>,
    edit: impl Fn(&mut Value),
) {
    const SHARD: &str = "model.safetensors";
    let mut raw = Vec::<u8>::with_capacity(records.len() * 256 + 256);
    raw.extend_from_slice(br#"{"__metadata__":{"format":"fitq","version":"#);
    raw.extend_from_slice(serde_json::to_string(VERSION).unwrap().as_bytes());
    raw.extend_from_slice(br#","tile_order":"input_major","manifest":"#);
    raw.extend_from_slice(serde_json::to_string(MANIFEST).unwrap().as_bytes());
    raw.push(b'}');
    let mut index_buf = Vec::<u8>::with_capacity(records.len() * 128 + 32);
    index_buf.extend_from_slice(br#"{"metadata":{},"weight_map":{"#);
    let mut index_first = true;
    let mut tensors = serde_json::Map::with_capacity(records.len());
    let (mut end, mut pads) = (0usize, 0usize);
    let mut payloads = Vec::<(usize, Vec<u8>)>::new();
    let block_float = records.iter().any(|(_, _, (record, _))| record.get("block_float").is_some());
    let write_entry = |raw: &mut Vec<u8>, end: &mut usize, name: &str, dtype: &str, shape: &[usize]| -> usize {
        let width = match dtype { "U8" | "F8_E4M3" => 1, "F16" | "BF16" => 2, "I32" | "U32" | "F32" => 4, _ => panic!("fixture dtype {dtype}") };
        let start = *end;
        *end += shape.iter().product::<usize>() * width;
        raw.push(b',');
        serde_json::to_writer(&mut *raw, name).unwrap();
        raw.extend_from_slice(br#":{"dtype":"#);
        serde_json::to_writer(&mut *raw, dtype).unwrap();
        raw.extend_from_slice(br#","shape":"#);
        serde_json::to_writer(&mut *raw, shape).unwrap();
        let _ = write!(&mut *raw, r#","data_offsets":[{start},{}]}}"#, *end);
        start
    };
    for (name, layer, (mut record, parts)) in records {
        let name = name.as_ref();
        let mut names = serde_json::Map::with_capacity(parts.len());
        for PartSpec(field, dtype, shape, bytes) in parts {
            let part = match field {
                "data" => name.to_owned(),
                "bits" => format!("{name}.signs"),
                "u8" => format!("{name}.q"),
                "scale" => format!("{name}.scales"),
                field => format!("{name}.{field}"),
            };
            let pad = end.next_multiple_of(256) - end;
            if pad > 0 {
                let pad_end = end + pad;
                let _ = write!(
                    raw,
                    r#","__fitq_pad_{pads}":{{"dtype":"U8","shape":[{pad}],"data_offsets":[{end},{pad_end}]}}"#
                );
                end = pad_end;
                pads += 1;
            }
            let start = write_entry(&mut raw, &mut end, &part, dtype, &shape);
            if !bytes.is_empty() {
                assert_eq!(bytes.len(), end - start, "{part}");
                payloads.push((start, bytes));
            }
            if !index_first {
                index_buf.push(b',');
            }
            index_first = false;
            serde_json::to_writer(&mut index_buf, &part).unwrap();
            index_buf.extend_from_slice(br#":"model.safetensors""#);
            names.insert(field.to_owned(), Value::String(part));
        }
        let obj = record.as_object_mut().expect("fixture record object");
        obj.insert("layer".to_owned(), layer.into());
        obj.insert("shard".to_owned(), 0.into());
        obj.insert("parts".to_owned(), Value::Object(names));
        tensors.insert(name.to_owned(), record);
    }
    raw.push(b'}');
    index_buf.extend_from_slice(b"}}");
    // The smallest offset the header fits before, with the pad that fills the shard to 16 KiB.
    let base_len = raw.len();
    let mut offset = (base_len + 8).next_multiple_of(256);
    let bytes = loop {
        let bytes = (end + offset).next_multiple_of(16384);
        let pad_entry = if bytes > end + offset {
            format!(
                r#","__fitq_shard_pad":{{"dtype":"U8","shape":[{}],"data_offsets":[{end},{}]}}"#,
                bytes - end - offset,
                bytes - offset
            )
        } else {
            String::new()
        };
        if base_len + pad_entry.len() + 8 <= offset {
            if !pad_entry.is_empty() {
                raw.pop();
                raw.extend_from_slice(pad_entry.as_bytes());
                raw.push(b'}');
            }
            break bytes;
        }
        offset += 256;
    };
    if offset - 8 - raw.len() >= 256 {
        // Without the pad entry the header is too short for this offset: a reader allows 255 spaces after it.
        raw.pop();
        raw.resize(offset - 9, b' ');
        raw.push(b'}');
    }
    raw.resize(offset - 8, b' ');
    let mut file = File::create(dir.join(SHARD)).unwrap();
    file.write_all(&(raw.len() as u64).to_le_bytes()).unwrap();
    file.write_all(&raw).unwrap();
    file.set_len(bytes as u64).unwrap();
    for (start, bytes) in payloads {
        std::os::unix::fs::FileExt::write_all_at(&file, &bytes, (offset + start) as u64).unwrap();
    }
    let names = json!({"embedding":"model.embed_tokens.weight","head":"lm_head.weight","layers":"model.layers.","experts":"mlp.experts"});
    let mut root = json!({"format":"FITQ","version":2,"tile_order":"input_major","tensors":Value::Object(tensors),"meta":{
        "snapshot":VERSION,"partial":null,"names":names,"weights_sha256":"forms-fixture-identity",
        "shards":[{"file":SHARD,"bytes":bytes,"data_offset":offset,"sha256":"0".repeat(64)}]}});
    if block_float { root["meta"]["required_features"] = json!([BLOCK_FLOAT_FEATURE]); }
    edit(&mut root);
    fs::write(dir.join(MANIFEST), serde_json::to_vec(&root).unwrap()).unwrap();
    fs::write(dir.join(INDEX), &index_buf).unwrap();
    let mut config = config;
    config["quantization_config"] =
        json!({"quant_method":"fitq","version":VERSION,"manifest":MANIFEST,"tile_order":"input_major"});
    fs::write(dir.join("config.json"), config.to_string()).unwrap();
}

/// Write the one-shard package in `dir` again with the records that `edit` leaves, and with the names of its
/// `[embedding, head]`. Everything else stays.
pub fn edit_package(dir: &Path, names: [&str; 2], edit: impl FnOnce(&mut BTreeMap<String, (i64, (Value, Vec<PartSpec>))>)) {
    let read = |name: &str| serde_json::from_slice::<Value>(&fs::read(dir.join(name)).unwrap()).unwrap();
    let (mut root, config) = (read(MANIFEST), read("config.json"));
    assert_eq!(root["meta"]["shards"].as_array().unwrap().len(), 1);
    let start = root["meta"]["shards"][0]["data_offset"].as_u64().unwrap() as usize;
    let shard = fs::read(dir.join("model.safetensors")).unwrap();
    let header: Value = serde_json::from_slice(&shard[8..start]).unwrap();
    let known = |all: &[&'static str], name: &str| *all.iter().find(|known| **known == name).unwrap();
    let mut records = root["tensors"].as_object().unwrap().iter().map(|(name, record)| {
        let parts = record["parts"].as_object().unwrap().iter().map(|(field, part)| {
            let part = &header[part.as_str().unwrap()];
            let [from, to] = [0, 1].map(|i| start + part["data_offsets"][i].as_u64().unwrap() as usize);
            PartSpec(known(&["data", "bits", "u8", "scale", "s_row", "out_signs", "streams"], field),
                known(&["U8", "F16", "BF16", "U32", "F32"], part["dtype"].as_str().unwrap()),
                serde_json::from_value(part["shape"].clone()).unwrap(), shard[from..to].to_vec())
        }).collect();
        (name.clone(), (record["layer"].as_i64().unwrap(), (record.clone(), parts)))
    }).collect();
    edit(&mut records);
    let mut meta = root["meta"].take();
    (meta["names"]["embedding"], meta["names"]["head"]) = (names[0].into(), names[1].into());
    write_package(dir, config, records.into_iter().map(|(name, (layer, record))| (name, layer, record)).collect(), |root| {
        let shards = root["meta"]["shards"].take();
        root["meta"] = meta.clone();
        root["meta"]["shards"] = shards;
    });
}

/// An `int8row` record of `u8s` with one F16 scale per row, given as bits.
pub fn int8row_record(shape: [usize; 2], scales: &[u16], u8s: Vec<u8>) -> (Value, Vec<PartSpec>) {
    int8row_record_with_role("embedding", shape, scales, u8s)
}

/// An `int8row` record with an explicit `role` (`"embedding"` or `"table"`).
pub fn int8row_record_with_role(
    role: &str,
    shape: [usize; 2],
    scales: &[u16],
    u8s: Vec<u8>,
) -> (Value, Vec<PartSpec>) {
    (json!({"kind":"int8row","role":role,"shape":shape}), vec![
        PartSpec("scale", "F16", vec![shape[0]], scales.iter().flat_map(|s| s.to_le_bytes()).collect()),
        PartSpec("u8", "U8", shape.to_vec(), u8s),
    ])
}

/// A `packedrow (fq6)` lookup-table record (`role: "table"`) of `streams` words and F16 scales.
pub fn packedrow_fq6_record(
    shape: [usize; 2],
    scales: &[u16],
    streams_le_bytes: Vec<u8>,
) -> (Value, Vec<PartSpec>) {
    let row_words = packedrow_fq6_row_words(shape[1]).expect("valid packedrow fq6 width");
    (
        json!({
            "kind": "packedrow",
            "role": "table",
            "shape": shape,
            "code": "fq6",
            "effort": "1x",
            "unit": f32::from_bits(FITQ2_FQ6_UNIT_BITS) as f64,
        }),
        vec![
            PartSpec("scale", "F16", vec![shape[0]], scales.iter().flat_map(|s| s.to_le_bytes()).collect()),
            PartSpec("streams", "U32", vec![shape[0], row_words], streams_le_bytes),
        ],
    )
}

/// An exact matrix in FP8 with block scales, and the record of its scales. Without a `seed` both are holes.
pub fn block_float_records(name: &str, [n, k]: [usize; 2], seed: Option<u64>) -> [(String, (Value, Vec<PartSpec>)); 2] {
    let scale = format!("{name}_scale_inv");
    let blocks = vec![n.div_ceil(BLOCK_FLOAT_BLOCK[0]), k.div_ceil(BLOCK_FLOAT_BLOCK[1])];
    let bytes = |more, dtype, bytes| seed.map_or_else(Vec::new, |seed| patterned_bytes(seed + more, dtype, bytes));
    let weight = (json!({"kind":"exact","dtype":"F8_E4M3","role":"linear_gate","shape":[n, k],
        "block_float":{"format":"fp8","block":BLOCK_FLOAT_BLOCK,"scale":scale}}),
        vec![PartSpec("data", "F8_E4M3", vec![n, k], bytes(0, "F8_E4M3", n * k))]);
    let scales = (json!({"kind":"exact","dtype":"F32","role":"linear_gate","shape":blocks}),
        vec![PartSpec("data", "F32", blocks.clone(), bytes(1, "F32", blocks[0] * blocks[1] * 4))]);
    [(name.to_owned(), weight), (scale, scales)]
}

/// Every form of [`generate_every_form`]'s package.
pub const EVERY_FORM: Forms = Forms {
    int8row_embedding: true,
    input_rotated_head: true,
    mapped_tables: false,
    native_fq6_vision: false,
    native_plain8_rot64: false, native_fq6_rot64: &[],
    ragged_experts: false,
    block_float: false,
    unused: Some("vit."),
    decoded: &[],
};

/// Read a package folder.
pub fn open_package(dir: &Path, forms: Forms) -> Result<Manifest> {
    let read = |name: &str| fs::read(dir.join(name)).with_context(|| name.to_owned());
    Manifest::read(dir, forms, &read(MANIFEST)?, &read(INDEX)?, None)
}

/// A small package with every form of [`Forms`]: an `int8row` embedding, a head without output
/// rotation and an encoded vision tower with sizes that are no multiple of 128.
pub fn generate_every_form(dir: &Path, config: Value, edit: impl Fn(&mut Value)) {
    let exact = |shape: Vec<usize>| {
        let bytes = patterned_bytes(7, "BF16", shape.iter().product::<usize>() * 2);
        (json!({"kind":"exact","dtype":"BF16","role":"norm","shape":shape.clone()}), vec![PartSpec("data", "BF16", shape, bytes)])
    };
    let scales = (0..128u16).flat_map(|i| (0x2c00 + i * 8).to_le_bytes()).collect();
    let mut values = u32_part("u8", vec![128 * 256 / 4], 2);
    (values.1, values.2) = ("U8", vec![128, 256]);
    let embedding = (json!({"kind":"int8row","role":"embedding","shape":[128,256]}),
        vec![PartSpec("scale", "F16", vec![128], scales), values]);
    write_package(dir, config, vec![
        ("model.embed_tokens.weight", -1, embedding),
        ("L0.in", 0, signs_record(256, 128, 11)),
        ("model.layers.0.self_attn.o_proj.weight", 0, linear_record("fq6", [128, 256], [128, 128], "L0.in", 12)),
        ("model.norm.weight", -1, exact(vec![256])),
        ("HEAD.in", -1, signs_record(256, 128, 21)),
        ("lm_head.weight", -1, linear_record("fq6", [128, 256], [128, 1], "HEAD.in", 22)),
        ("vit.patch.weight", -1, exact(vec![16, 3, 4, 4])),
        ("VIT.in.fc1", -1, signs_record(128, 128, 31)),
        ("VIT.in.fc2", -1, signs_record(144, 16, 32)),
        ("VIT.in.q", -1, signs_record(256, 128, 36)),
        ("vit.layers.0.q_proj.weight", -1, linear_record("fq6", [128, 256], [128, 128], "VIT.in.q", 33)),
        ("vit.layers.0.mlp.fc1.weight", -1, linear_record("fq6", [144, 128], [128, 16], "VIT.in.fc1", 34)),
        ("vit.layers.0.mlp.fc2.weight", -1, linear_record("fq6", [128, 144], [16, 128], "VIT.in.fc2", 35)),
    ], edit);
}
