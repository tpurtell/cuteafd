//! A small Hy4-flash FITQ 2.0 package and the MC checkpoint it takes tables and tower from.
use super::super::engram_remote::test_fixture::{hy4_config_with_primes, write_hy4_fp8_engram_source, LAYER_PRIMES};
use super::*;
use cuteafd_loader_io::formats::fitq2::fixture::{generate_sparse_checkpoint, FixtureLinearSpec};
use serde_json::{json, Value};
use std::io::Write;
use std::path::PathBuf;

/// Rows of layers 1, 11, 21, 31: the sums of `LAYER_PRIMES`.
pub const ROWS: [usize; 4] = [2206, 3604, 5096, 6684];
pub const TABLE_SHARD: &str = "model-00002-of-00003.safetensors";
pub const TOWER_SHARD: &str = "model-00003-of-00003.safetensors";

#[derive(Clone, Copy, PartialEq)]
pub enum Vit {
    Encoded,
    /// Encoded, and a text matrix uses the same input signs.
    SharedSigns,
    /// Native packed FITQ 2.0 `fq6` (`rot_out=1`, `role="vision"`) vision tower (#1619):
    /// 279 exact BF16 + 162 native `fq6` matrices + 162 `VISION.in.*` input signs.
    NativeFq6,
    Plain,
}

fn merge(into: &mut Value, from: &Value) {
    match (into, from) {
        (Value::Object(into), Value::Object(from)) =>
            for (key, value) in from { merge(into.entry(key.clone()).or_insert(Value::Null), value); },
        (into, from) => *into = from.clone(),
    }
}

pub fn config() -> Value {
    let mut config = hy4_config_with_primes(&LAYER_PRIMES);
    merge(&mut config, &serde_json::from_str(include_str!(
        "../../../../../cuteafd-loader/src/families/hy4_flash/fixtures/vision_config.json")).unwrap());
    config
}

pub fn tower_shapes() -> Vec<(String, Vec<usize>)> { VisionContract::from_config(&config()).unwrap().tensor_shapes() }

fn json_file(path: &Path) -> Value { serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap() }

/// Store the parts of `shard`'s records that `named` accepts under the record's name, as a plain safetensors file does.
fn name_parts(dir: &Path, shard: usize, named: impl Fn(&str) -> bool) {
    let shard_file = format!("model-0000{}-of-00003.safetensors", shard + 1);
    let (mut manifest, mut index) = (json_file(&dir.join("fitq_manifest.json")), json_file(&dir.join("model.safetensors.index.json")));
    let path = dir.join(&shard_file);
    let raw = std::fs::read(&path).unwrap();
    let length = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    let mut header: Value = serde_json::from_slice(&raw[8..8 + length]).unwrap();
    let header = header.as_object_mut().unwrap();
    for (name, record) in manifest["tensors"].as_object_mut().unwrap().iter_mut().filter(|(name, _)| named(name)) {
        let part = record["parts"]["data"].as_str().unwrap().to_owned();
        record["parts"]["data"] = json!(name);
        header.insert(name.clone(), header[&part].clone());
        header.remove(&part);
        let weights = index["weight_map"].as_object_mut().unwrap();
        weights.remove(&part);
        weights.insert(name.clone(), json!(shard_file));
    }
    header.remove("__fitq_shard_pad");
    let pad = |bytes: u64, end: u64| json!({"dtype": "U8", "shape": [bytes], "data_offsets": [end, end + bytes]});
    let end = header.iter().filter(|(name, _)| *name != "__metadata__")
        .map(|(_, entry)| entry["data_offsets"][1].as_u64().unwrap()).max().unwrap();
    // The final padding's own entry is no longer than this one.
    header.insert("__fitq_shard_pad".into(), pad(16384, end));
    let offset = (serde_json::to_vec(header).unwrap().len() as u64 + 8).next_multiple_of(256);
    header.remove("__fitq_shard_pad");
    let bytes = (end + offset).next_multiple_of(16384);
    if bytes > end + offset { header.insert("__fitq_shard_pad".into(), pad(bytes - end - offset, end)); }
    let mut text = serde_json::to_vec(header).unwrap();
    text.resize(offset as usize - 8, b' ');
    let mut file = File::create(&path).unwrap();
    file.write_all(&(text.len() as u64).to_le_bytes()).unwrap();
    file.write_all(&text).unwrap();
    file.set_len(bytes).unwrap();
    let shard = &mut manifest["meta"]["shards"][shard];
    (shard["bytes"], shard["data_offset"]) = (json!(bytes), json!(offset));
    std::fs::write(dir.join("fitq_manifest.json"), manifest.to_string()).unwrap();
    std::fs::write(dir.join("model.safetensors.index.json"), index.to_string()).unwrap();
}

/// A FITQ 2.0 package with BF16 Engram tables in a shard of their own.
pub fn package(dir: &Path, vit: Vit) {
    use cuteafd_loader_io::formats::fitq2::fixture::{linear_extents, signs_record, write_package, PartSpec};
    std::fs::create_dir_all(dir).unwrap();
    let layers = [1i64, 11, 21, 31];
    let lookups = layers.map(|layer| format!("model.layers.{layer}.engram_layer.lookup_table"));
    let tables = layers.map(|layer| format!("model.layers.{layer}.engram_layer.multi_head_embedding.embedding.weight"));
    if vit == Vit::NativeFq6 {
        let mut records = Vec::<(String, i64, (Value, Vec<PartSpec>))>::new();
        let exact = |dtype: &'static str, role: &'static str, shape: Vec<usize>| {
            (json!({"kind":"exact","dtype":dtype,"role":role,"shape":shape}), vec![PartSpec("data", dtype, shape, Vec::new())])
        };
        records.push(("model.norm.weight".into(), -1, exact("BF16", "norm", vec![3072])));
        for i in 0..4 {
            records.push((lookups[i].clone(), layers[i], exact("I32", "lookup_table", vec![120_818])));
            records.push((tables[i].clone(), layers[i], exact("BF16", "engram", vec![ROWS[i], 96])));
        }
        for (name, shape) in tower_shapes() {
            let record = match shape[..] {
                [n, k] if VisionContract::is_native_fq6_matrix(&name) => {
                    let rot_in = VisionContract::expected_native_fq6_rot_in(&name).unwrap();
                    let sign = format!("VISION.in.{name}");
                    let (srec, mut sparts) = signs_record(k, rot_in, 1);
                    sparts[0].3.clear();
                    records.push((sign.clone(), -1, (srec, sparts)));
                    let (mut rec, parts) = linear_extents("fq6", [n, k], [rot_in, 1], &sign);
                    rec["role"] = json!("vision");
                    (rec, parts)
                }
                _ => exact("BF16", "vision", shape),
            };
            records.push((name, -1, record));
        }
        let mut full = config();
        full["quantization_config"] = json!({"quant_method":"fitq","version":"2.0.3","tile_order":"input_major","manifest":"fitq_manifest.json"});
        write_package(dir, full, records, |_| {});
        let ids: Vec<u8> = (0..120_818i32).flat_map(i32::to_le_bytes).collect();
        let view = select(dir);
        for name in &lookups {
            let record = &view.fitq2().unwrap().records[name];
            let part = &record.parts["data"];
            File::options().write(true).open(dir.join(&record.shard)).unwrap().write_all_at(&ids, part.byte_offset).unwrap();
        }
        for (index, name) in tables.iter().enumerate() { write_own_rows(dir, name, ROWS[index], |row| row); }
        encoded_from(dir, "synthetic/hy4-flash", &"a".repeat(40));
        return;
    }
    let tower = if vit == Vit::Plain { tower_shapes() } else { vec![("vit.layers.0.self_attn.q_proj.bias".into(), vec![1152])] };
    let mut exacts = vec![("model.norm.weight", "BF16", vec![3072], -1, "norm", 0)];
    for i in 0..4 {
        exacts.push((lookups[i].as_str(), "I32", vec![120_818], layers[i], "lookup_table", 0));
        exacts.push((tables[i].as_str(), "BF16", vec![ROWS[i], 96], layers[i], "engram", 1));
    }
    exacts.extend(tower.iter().map(|(name, shape)| (name.as_str(), "BF16", shape.clone(), -1, "vision", 2)));
    let encoded = FixtureLinearSpec { record_name: "vit.layers.0.self_attn.q_proj.weight".into(), layer: 0, role: "q_proj".into(),
        shape: [1152, 1152], code: "fq6".into(), sign_in: "vision_signs".into(), shard: 2 };
    let text = FixtureLinearSpec { record_name: "model.layers.0.mlp.down_proj.weight".into(), role: "down_proj".into(), shard: 0,
        ..encoded.clone() };
    let (signs, linears) = match vit {
        Vit::Encoded => (vec![("vision_signs", 1152, 0, 2)], vec![encoded]),
        Vit::SharedSigns => (vec![("vision_signs", 1152, 0, 2)], vec![encoded, text]),
        Vit::Plain => (vec![], vec![]),
        Vit::NativeFq6 => unreachable!(),
    };
    generate_sparse_checkpoint(dir, 3, 42, None, &signs, &linears, &exacts);
    name_parts(dir, 0, lookup_table);
    name_parts(dir, 1, table);
    if vit == Vit::Plain { name_parts(dir, 2, |name| name.starts_with("vit.")); }
    let mut full = config();
    full["quantization_config"] = json_file(&dir.join("config.json"))["quantization_config"].clone();
    std::fs::write(dir.join("config.json"), full.to_string()).unwrap();
    let ids: Vec<u8> = (0..120_818i32).flat_map(i32::to_le_bytes).collect();
    let view = select(dir);
    let mut shard = File::options().write(true).open(dir.join("model-00001-of-00003.safetensors")).unwrap();
    for name in &lookups {
        let part = &view.fitq2().unwrap().records[name].parts["data"];
        std::io::Seek::seek(&mut shard, std::io::SeekFrom::Start(part.byte_offset)).unwrap();
        shard.write_all(&ids).unwrap();
    }
    for (index, name) in tables.iter().enumerate() { write_own_rows(dir, name, ROWS[index], |row| row); }
    encoded_from(dir, "synthetic/hy4-flash", &"a".repeat(40));
}

/// Make `package` one of a model trained on BF16 rows, with other values in every table row. Returns the tables.
pub fn unrounded(dir: &Path) -> Vec<Vec<u8>> {
    let mut config = json_file(&dir.join("config.json"));
    config["text_config"]["engram_fp8_embedding"] = json!(false);
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let view = select(dir);
    [1u32, 11, 21, 31].into_iter().zip(ROWS).map(|(layer, rows)| {
        let record = &view.fitq2().unwrap().records[&format!("model.layers.{layer}.engram_layer.multi_head_embedding.embedding.weight")];
        let shard = File::options().write(true).open(dir.join(&record.shard)).unwrap();
        let part = &record.parts["data"];
        // Finite values of both signs, with more digits than FP8 keeps.
        let bytes: Vec<u8> = (0..rows as u32 * 96).flat_map(|at| {
            let mixed = (at + layer * 1_000_003).wrapping_mul(2_654_435_761);
            (0x3c00 | (mixed >> 16) as u16 & 0x81ff).to_le_bytes()
        }).collect();
        shard.write_all_at(&bytes, part.byte_offset).unwrap();
        bytes
    }).collect()
}

/// The rows the F32 reference looks up (`engram_rows` and the `index_select` of `python/reference/families/hy4_flash/
/// model.py`) for [`reference_tokens`] at each layer of Hy4.1-flash at 0db369642c550cab91645d0c4a6bc1739da2ac0c:
/// the [`f32_digest`] of each layer.
pub const REFERENCE_ROWS: [(usize, &str); 4] = [
    (1, "fe6c523de268a6b7d6ce9a819423314762f45aa9558b2e9ee29f37381f53ce46"),
    (11, "2d0ef1ee7b3784b2e817b9109f321c80a9c7a001d63635bf74335ee271656145"),
    (21, "8d46b1c42629ca6e9d3a4b08b646af06610dc9c80aa6d374d56ee2e300637251"),
    (31, "e73eb43300cf25da240e3ab59c7bd1c60a3f82692145d21d5ede1215d82a143e"),
];

pub fn reference_tokens() -> Vec<u32> { (0..256).map(|i| (i * 7919 + 13) % 120_818).collect() }

/// SHA-256 over BF16 values widened to F32.
pub fn f32_digest(bf16: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let hash = bf16.chunks_exact(2).fold(Sha256::new(), |hash, value| hash.chain_update([0, 0, value[0], value[1]]));
    format!("{:x}", hash.finalize())
}

/// Name the original checkpoint of a package; [`package`] names the one [`source`] declares.
pub fn encoded_from(dir: &Path, repo: &str, revision: &str) {
    let weights = json_file(&dir.join("fitq_manifest.json"))["meta"]["weights_sha256"].clone();
    std::fs::write(dir.join("cuteafd.json"), json!({"schema": "cuteafd-fitq-v1", "base": {"weights_sha256": weights},
        "source": {"repo": repo, "revision": revision}}).to_string()).unwrap();
}

/// Fill the BF16 table `name` so that row `r` encodes to the scale that `source` writes for row `like(r)`.
pub fn write_own_rows(dir: &Path, name: &str, rows: usize, like: impl Fn(usize) -> usize) {
    let view = select(dir);
    let record = &view.fitq2().unwrap().records[name];
    let mut bytes = vec![0u8; rows * 192];
    for (row, out) in bytes.chunks_exact_mut(192).enumerate() {
        let peak = 448.0 * (0.5 + (like(row) % 17) as f32 * 0.125);
        let at = row % 96 * 2;
        out[at..at + 2].copy_from_slice(&((-peak).to_bits() >> 16).to_le_bytes()[..2]);
    }
    let shard = File::options().write(true).open(dir.join(&record.shard)).unwrap();
    shard.write_all_at(&bytes, record.parts.values().next().unwrap().byte_offset).unwrap();
}

pub fn source(dir: &Path, tower: &[(String, Vec<usize>)]) -> Vec<Vec<u8>> {
    std::fs::create_dir_all(dir).unwrap();
    write_hy4_fp8_engram_source(dir, &config(), 2, tower).unwrap().1
}

/// Give `package` FP8 tables of its own: those of `source`.
pub fn own_tables(package: &Path, source: &Path) {
    let mc = json_file(&source.join("cuteafd-mc.json"));
    for part in mc["engram_fp8"]["layers"].as_array().unwrap().iter().flat_map(|layer| layer["parts"].as_array().unwrap()) {
        let file = part["file"].as_str().unwrap();
        std::fs::copy(source.join(file), package.join(file)).unwrap();
    }
    edit_addendum(package, |addendum| {
        addendum["engram_fp8"] = mc["engram_fp8"].clone();
        addendum["engram_fp8"]["source"] = mc["source"].clone();
    });
}

pub fn edit_addendum(package: &Path, edit: impl FnOnce(&mut Value)) {
    let mut addendum = json_file(&package.join("cuteafd.json"));
    edit(&mut addendum);
    std::fs::write(package.join("cuteafd.json"), addendum.to_string()).unwrap();
}

pub fn select(dir: &Path) -> CheckpointView { CheckpointView::select(dir, CoreView::Original).unwrap() }

pub fn hub(home: &Path, model: &str, revision: &str) -> PathBuf {
    home.join(format!("hub/models--{}/snapshots/{revision}", model.replace('/', "--")))
}
