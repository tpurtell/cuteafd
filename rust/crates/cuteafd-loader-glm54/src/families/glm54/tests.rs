use super::{testing::*, *};
use cuteafd_core::DType;
use cuteafd_loader_io::catalog::SafetensorsTensorMetadata;
use cuteafd_loader_io::formats::fitq2::{A8Block, Kind, Manifest, Record};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn cfg() -> GlmLoopConfig { GlmLoopConfig::from_hf(&config()).unwrap() }

#[test]
fn reads_the_official_config() {
    let cfg = cfg();
    assert_eq!((cfg.hidden, cfg.layers, cfg.heads, cfg.experts, cfg.topk), (6144, 78, 64, 256, 8));
    assert_eq!(cfg.loops, LoopConfig { prelude: 26, layers: 28, cycles: 2, coda: 24, window: 128 });
    assert_eq!(cfg.indexer.iter().filter(|full| **full).count(), 21);
    assert_eq!(cfg.mrope_section, [8, 12, 12]);
    assert_eq!(cfg.eos_tokens, [154820, 154827, 154829]);
    assert_eq!((cfg.media.image, cfg.media.video), (154854, 154855));
    assert_eq!(cfg.vision.out_hidden, 6144);
    assert_eq!((cfg.record_bytes(), cfg.page_bytes()), (656, 64 * 656));
}

#[test]
fn refuses_the_official_formats_by_name() {
    let mut other = official_config();
    let refusal = |config: &Value| GlmLoopConfig::from_hf(config).unwrap_err().to_string();
    assert!(refusal(&other).contains("BF16") && refusal(&other).contains("FITQ 2.0 package only"));
    other["quantization_config"] = json!({"quant_method": "mxfp8"});
    assert!(refusal(&other).contains("MXFP8"));
    other["quantization_config"] = json!({"quant_method": "awq"});
    assert!(refusal(&other).contains("awq"));
}

/// Every checked value: a change is refused, and the message names the key.
#[test]
fn refuses_any_deviation_by_name() {
    fn leaves(at: &str, value: &Value, out: &mut Vec<String>) {
        match value {
            Value::Object(map) => map.iter().for_each(|(key, v)| leaves(&format!("{at}/{key}"), v, out)),
            _ => out.push(at.to_owned()),
        }
    }
    // What a checkpoint may choose, or no program depends on.
    let free = ["/eos_token_id", "/image_token_id", "/image_start_token_id", "/image_end_token_id", "/video_token_id",
        "/video_start_token_id", "/video_end_token_id", "/transformers_version", "/text_config/attention_dropout",
        "/text_config/dtype", "/text_config/eos_token_id", "/text_config/pad_token_id",
        "/text_config/max_position_embeddings", "/vision_config/attention_dropout", "/vision_config/initializer_range"];
    let official = config();
    let mut paths = Vec::new();
    leaves("", &official, &mut paths);
    paths.retain(|path| !path.starts_with("/quantization_config")); // the format has a test of its own
    assert!(free.iter().all(|path| paths.iter().any(|p| p == path)));
    for path in paths.iter().filter(|path| !free.contains(&path.as_str())) {
        let mut changed = official.clone();
        let value = changed.pointer_mut(path).unwrap();
        *value = match value.take() {
            Value::Bool(b) => json!(!b),
            Value::Number(n) => json!(n.as_f64().unwrap() + 1.0),
            Value::String(s) => json!(format!("{s}x")),
            Value::Array(mut list) => { list.pop(); json!(list) }
            other => panic!("{path}: {other}"),
        };
        let error = GlmLoopConfig::from_hf(&changed).expect_err(path).to_string();
        let key = path.trim_start_matches('/').replace('/', ".");
        assert!(error.contains(&key), "{path}: {error}");
        let (parent, key) = path.rsplit_once('/').unwrap();
        let mut absent = official.clone();
        absent.pointer_mut(parent).unwrap().as_object_mut().unwrap().shift_remove(key);
        let error = GlmLoopConfig::from_hf(&absent).expect_err(path).to_string();
        assert!(error.contains(key), "{path}: {error}");
    }
    for (path, value) in [("/text_config/indexer_types/5", json!("full")), ("/text_config/layer_types/77", json!("full_attention")),
        ("/text_config/mlp_layer_types/2", json!("sparse"))] {
        let mut changed = official.clone();
        *changed.pointer_mut(path).unwrap() = value;
        let error = GlmLoopConfig::from_hf(&changed).unwrap_err().to_string();
        let (list, i) = path[1..].rsplit_once('/').unwrap();
        assert!(error.contains(&format!("{}[{i}]", list.replace('/', "."))), "{error}");
    }
    let mut clamped = official.clone();
    clamped["vision_config"]["swiglu_limit"] = json!(10.0);
    assert!(GlmLoopConfig::from_hf(&clamped).unwrap_err().to_string().contains("vision_config.swiglu_limit"));
}

#[test]
fn layers_run_in_the_order_of_the_reference() {
    let cfg = cfg();
    let plan = LayerPlan::new(&cfg);
    assert_eq!((plan.layers.len(), plan.history_banks, plan.window_banks, plan.index_banks), (106, 78, 28, 21));
    assert_eq!(plan.cycles, [Cycle { cycle: 0, logical: 26..54 }, Cycle { cycle: 1, logical: 54..82 }]);
    assert!(plan.layers.iter().enumerate().all(|(i, layer)| layer.logical == i));
    // The reference's loop, written out: the selection moves along the chain of layers, the second cycle takes the
    // one of its own offset, the coda goes on from the first cycle.
    let mut expected = Vec::new();
    let (mut chain, mut bank, mut first_cycle) = (None, 0, Vec::new());
    for physical in (0..54).chain(26..54).chain(54..78) {
        let logical = expected.len();
        let layer = if (54..82).contains(&logical) {
            LogicalLayer { logical, physical, region: Region::Loop { cycle: 1 },
                topk: TopK::From { logical: first_cycle[logical - 54] },
                kv: KvBank::Window { bank: logical - 54, window: 128, history: physical } }
        } else {
            let topk = if cfg.indexer[physical] {
                chain = Some(logical);
                bank += 1;
                TopK::Indexer { bank: bank - 1 }
            } else {
                TopK::From { logical: chain.unwrap() }
            };
            if (26..54).contains(&logical) { first_cycle.push(chain.unwrap()); }
            let region = match logical { 0..26 => Region::Prelude, 26..54 => Region::Loop { cycle: 0 }, _ => Region::Coda };
            LogicalLayer { logical, physical, region, topk, kv: KvBank::History { bank: physical } }
        };
        expected.push(layer);
    }
    assert_eq!(plan.layers, expected);
    // Physical layer 26 has an indexer, and its second run doesn't use it.
    let runs: Vec<_> = plan.runs(26).map(|layer| (layer.logical, layer.topk)).collect();
    assert_eq!(runs, [(26, TopK::Indexer { bank: 8 }), (54, TopK::From { logical: 26 })]);
}

/// A tensor's name with its numbers replaced, and its layer.
fn collapse(name: &str) -> (String, Option<usize>) {
    let layer = name.strip_prefix(catalog::LAYERS).map(|rest| rest.split_once('.').unwrap().0.parse().unwrap());
    let parts: Vec<_> = name.split('.').map(|part| if part.parse::<usize>().is_ok() { "N" } else { part }).collect();
    (parts.join("."), layer)
}

/// `tests/census.json` counts the headers of the official 16-bit checkpoint by name, type, shape and layer.
#[test]
fn expects_the_tensors_of_the_official_checkpoint() {
    let census: Value = serde_json::from_str(include_str!("../../../tests/census.json")).unwrap();
    let mut found = BTreeMap::<_, (usize, Vec<usize>)>::new();
    let tensors = catalog::expected(&cfg());
    for (name, tensor) in &tensors {
        assert_eq!(catalog::role(name), Some(tensor.role), "{name}");
        let dtype = if tensor.forms == catalog::Forms::F32 { "F32" } else { "BF16" };
        let (name, layer) = collapse(name);
        let entry = found.entry((name, dtype.to_owned(), tensor.shape.clone())).or_default();
        entry.0 += 1;
        entry.1.extend(layer);
    }
    for entry in found.values_mut() {
        entry.1.sort_unstable();
        entry.1.dedup();
    }
    let expected: BTreeMap<_, _> = census["census"].as_array().unwrap().iter().map(|row| {
        let runs: Vec<[usize; 2]> = serde_json::from_value(row["layers"].clone()).unwrap();
        let shape: Vec<usize> = serde_json::from_value(row["shape"].clone()).unwrap();
        ((row["name"].as_str().unwrap().to_owned(), row["dtype"].as_str().unwrap().to_owned(), shape),
            (row["count"].as_u64().unwrap() as usize, runs.iter().flat_map(|r| r[0]..=r[1]).collect::<Vec<_>>()))
    }).collect();
    assert_eq!(found, expected);
    assert_eq!(tensors.len() as u64, census["tensors"]);
}

/// A manifest as the encoder writes one: a 6-bit core, 4-bit experts and the embedding as `int8row`.
fn manifest() -> Manifest {
    let records = catalog::expected(&cfg()).into_iter().map(|(name, tensor)| {
        let linear = |marker| Kind::Linear { marker, sign_in: "in".into() };
        let (kind, dtype) = match tensor.forms {
            catalog::Forms::Bf16 => (Kind::Exact, DType::Bf16),
            catalog::Forms::F32 => (Kind::Exact, DType::F32),
            catalog::Forms::Embedding => (Kind::Int8Row, DType::U8),
            catalog::Forms::Core => (linear(1046), DType::U8),
            catalog::Forms::Expert => (linear(1044), DType::U8),
        };
        let data = SafetensorsTensorMetadata { name: name.clone(), dtype, shape: tensor.shape.clone(), byte_offset: 0, byte_length: 0 };
        (name, Record { kind, shape: tensor.shape, layer: -1, role: String::new(), shard: String::new(),
            parts: BTreeMap::from([("data".to_owned(), data)]) })
    }).collect();
    Manifest { records, a8: A8Block::Default, weights_sha256: String::new(), addendum: None }
}

#[test]
fn the_catalog_reads_a_package_and_names_what_is_wrong() {
    let mut package = manifest();
    package.records.insert("L3.in.core.k6144".into(), Record { kind: Kind::Signs, ..package.records[catalog::HEAD].clone() });
    let opened = Catalog::from_manifest(cfg(), &package).unwrap();
    assert_eq!(opened.layer(5, Operand::Up).unwrap(), &Tensor { role: Role::Layer { layer: 5, operand: Operand::Up },
        shape: vec![2048, 6144], stored: Stored::Fitq { code: 1046 } });
    assert_eq!(opened.expert(77, 255, Operand::Down).unwrap().stored, Stored::Fitq { code: 1044 });
    assert_eq!(opened.get(catalog::EMBEDDING).unwrap().stored, Stored::Int8Row);
    assert_eq!(opened.layer(3, Operand::RouterBias).unwrap().stored, Stored::Exact(DType::F32));
    assert_eq!(opened.vision().count(), 24 * 14 + 11);

    let refusal = |edit: &dyn Fn(&mut Manifest)| {
        let mut package = manifest();
        edit(&mut package);
        Catalog::from_manifest(cfg(), &package).unwrap_err().to_string()
    };
    let gate = "loop_region_gate_1_1.weight";
    let expert = catalog::expert_tensor(9, 17, Operand::Gate);
    let to = |name: &str, kind: Kind| { let name = name.to_owned();
        refusal(&move |p| p.records.get_mut(&name).unwrap().kind = kind.clone()) };
    let linear = Kind::Linear { marker: 1046, sign_in: "in".into() };
    assert!(refusal(&|p| { p.records.remove(gate); }).contains(&format!("lacks {gate} (1 tensors missing)")));
    let error = refusal(&|p| { let extra = p.records[gate].clone(); p.records.insert("loop_region_gate_1_2.weight".into(), extra); });
    assert!(error.contains("loop_region_gate_1_2.weight is not a tensor"), "{error}");
    let error = refusal(&|p| p.records.get_mut(gate).unwrap().shape = vec![6144]);
    assert!(error.contains(gate) && error.contains("[1, 6144]") && error.contains("[6144]"), "{error}");
    let error = refusal(&|p| p.records.get_mut(gate).unwrap().parts.get_mut("data").unwrap().dtype = DType::F16);
    assert!(error.contains(gate) && error.contains("F16"), "{error}");
    // An encoded gate, an unencoded expert, an 8-bit table that isn't the embedding: no program.
    for (name, kind) in [(gate, linear), (expert.as_str(), Kind::Exact), (catalog::HEAD, Kind::Int8Row)] {
        let error = to(name, kind);
        assert!(error.contains(name) && error.contains("no program"), "{error}");
    }
}

/// A layer's matrices may stay BF16 one by one.
#[test]
fn core_matrices_and_the_embedding_may_stay_bf16() {
    let mut package = manifest();
    let names = [catalog::EMBEDDING.to_owned(), catalog::HEAD.to_owned(), catalog::layer_tensor(&cfg(), 30, Operand::QB)];
    for name in &names {
        let record = package.records.get_mut(name).unwrap();
        record.kind = Kind::Exact;
        record.parts.get_mut("data").unwrap().dtype = DType::Bf16;
    }
    let opened = Catalog::from_manifest(cfg(), &package).unwrap();
    for name in &names { assert_eq!(opened.get(name).unwrap().stored, Stored::Exact(DType::Bf16), "{name}"); }
}
