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

/// Store every part of the last shard under its record's name, as a plain safetensors file does.
fn name_tower_parts(dir: &Path) {
    let (mut manifest, mut index) = (json_file(&dir.join("fitq_manifest.json")), json_file(&dir.join("model.safetensors.index.json")));
    let path = dir.join(TOWER_SHARD);
    let raw = std::fs::read(&path).unwrap();
    let length = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    let mut header: Value = serde_json::from_slice(&raw[8..8 + length]).unwrap();
    let header = header.as_object_mut().unwrap();
    for (name, record) in manifest["tensors"].as_object_mut().unwrap().iter_mut().filter(|(name, _)| name.starts_with("vit.")) {
        let part = record["parts"]["data"].as_str().unwrap().to_owned();
        record["parts"]["data"] = json!(name);
        header.insert(name.clone(), header[&part].clone());
        header.remove(&part);
        let weights = index["weight_map"].as_object_mut().unwrap();
        weights.remove(&part);
        weights.insert(name.clone(), json!(TOWER_SHARD));
    }
    header.remove("__fitq_shard_pad");
    let end = header.iter().filter(|(name, _)| *name != "__metadata__")
        .map(|(_, entry)| entry["data_offsets"][1].as_u64().unwrap()).max().unwrap();
    // The final padding's own entry is shorter than this.
    let offset = (serde_json::to_vec(header).unwrap().len() as u64 + 8 + 128).next_multiple_of(256);
    let bytes = (end + offset).next_multiple_of(16384);
    if bytes > end + offset {
        header.insert("__fitq_shard_pad".into(), json!({"dtype": "U8", "shape": [bytes - end - offset],
            "data_offsets": [end, bytes - offset]}));
    }
    let mut text = serde_json::to_vec(header).unwrap();
    text.resize(offset as usize - 8, b' ');
    let mut file = File::create(&path).unwrap();
    file.write_all(&(text.len() as u64).to_le_bytes()).unwrap();
    file.write_all(&text).unwrap();
    file.set_len(bytes).unwrap();
    let shard = &mut manifest["meta"]["shards"][2];
    (shard["bytes"], shard["data_offset"]) = (json!(bytes), json!(offset));
    std::fs::write(dir.join("fitq_manifest.json"), manifest.to_string()).unwrap();
    std::fs::write(dir.join("model.safetensors.index.json"), index.to_string()).unwrap();
}

/// A FITQ 2.0 package with BF16 Engram tables in a shard of their own.
pub fn package(dir: &Path, vit: Vit) {
    std::fs::create_dir_all(dir).unwrap();
    let layers = [1i64, 11, 21, 31];
    let lookups = layers.map(|layer| format!("model.layers.{layer}.engram_layer.lookup_table"));
    let tables = layers.map(|layer| format!("model.layers.{layer}.engram_layer.multi_head_embedding.embedding.weight"));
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
    };
    generate_sparse_checkpoint(dir, 3, 42, None, &signs, &linears, &exacts);
    if vit == Vit::Plain { name_tower_parts(dir); }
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

/// [`source`] without a core: `engram-fp8.json` declares its tables.
pub fn tables_only(dir: &Path, tower: &[(String, Vec<usize>)]) -> Vec<Vec<u8>> {
    let tables = source(dir, tower);
    let (mc, mut index) = (json_file(&dir.join("cuteafd-mc.json")), json_file(&dir.join("model.safetensors.index.json")));
    index["weight_map"].as_object_mut().unwrap().retain(|name, _| lookup_table(name) || name.starts_with("vit."));
    let kept = index["weight_map"].as_object().unwrap().values().map(|shard| shard.as_str().unwrap().to_owned())
        .collect::<std::collections::BTreeSet<_>>();
    for entry in std::fs::read_dir(dir).unwrap() {
        let name = entry.unwrap().file_name().into_string().unwrap();
        if name != "config.json" && !name.starts_with("engram-fp8-layer-") && !kept.contains(&name) {
            std::fs::remove_file(dir.join(name)).unwrap();
        }
    }
    std::fs::write(dir.join("model.safetensors.index.json"), index.to_string()).unwrap();
    std::fs::write(dir.join("engram-fp8.json"), json!({"schema": "cuteafd-engram-fp8-v1", "source": mc["source"],
        "engram_fp8": mc["engram_fp8"]}).to_string()).unwrap();
    tables
}

pub fn select(dir: &Path) -> CheckpointView { CheckpointView::select(dir, CoreView::Original).unwrap() }

pub fn hub(home: &Path, model: &str, revision: &str) -> PathBuf {
    home.join(format!("hub/models--{}/snapshots/{revision}", model.replace('/', "--")))
}
