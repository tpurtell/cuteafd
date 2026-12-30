use super::{testing::*, *};
use cuteafd_core::DType;
use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
use cuteafd_loader_io::formats::fitq2::{slots::FITQ2_CODE_LADDER, Kind, Manifest, Record};
use cuteafd_loader_placement::formats::fitq2::{fitq2_layer_codes, plan_routed_layer_staging_ep, ExpertTileOrder};
use cuteafd_loader_placement::placement::AttentionPlacement;
use cuteafd_loader_placement::plan::{checkpoint::{CheckpointView, CoreView}, testing::{t, write_snapshot}};
use cuteafd_loader_plan::plan::PlanInput;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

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

/// The last token of the vocabulary is 154,879. The next number is no token, wherever it stands.
#[test]
fn token_ids_must_be_in_the_vocabulary() {
    for path in ["/text_config/eos_token_id/2", "/text_config/pad_token_id", "/image_token_id", "/image_start_token_id",
        "/image_end_token_id", "/video_token_id", "/video_start_token_id", "/video_end_token_id"] {
        let read = |id: Value| {
            let mut changed = config();
            *changed.pointer_mut(path).unwrap() = id;
            GlmLoopConfig::from_hf(&changed).map_err(|error| error.to_string())
        };
        read(json!(154_879)).unwrap();
        let key = path[1..].trim_end_matches("/2").replace('/', ".");
        for id in [json!(154_880), json!(u64::from(u32::MAX) + 1), json!(-1)] {
            assert_eq!(read(id.clone()).unwrap_err(), format!("GLM-5.4 {key} = {id} is not one of the 154880 tokens"));
        }
    }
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

/// The package of [`write`] and its manifest. Reading 60,000 tensors takes a moment, so all tests share it.
fn package() -> &'static CheckpointView {
    static PACKAGE: OnceLock<(tempfile::TempDir, CheckpointView)> = OnceLock::new();
    &PACKAGE.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), |_| {});
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        (dir, view)
    }).1
}

#[test]
fn the_catalog_reads_a_whole_package() {
    let catalog = Catalog::open(package()).unwrap();
    assert_eq!(catalog.tensors.len(), 59_936);
    assert_eq!(catalog.layer(5, Operand::Up).unwrap(), &Tensor { role: Role::Layer { layer: 5, operand: Operand::Up },
        shape: vec![2048, 6144], stored: Stored::Fitq { code: 1046 } });
    assert!(matches!(catalog.expert(77, 255, Operand::Down).unwrap().stored, Stored::Fitq { code } if code != 1046));
    assert_eq!(catalog.get(catalog::EMBEDDING).unwrap().stored, Stored::Int8Row);
    assert_eq!(catalog.layer(3, Operand::RouterBias).unwrap().stored, Stored::Exact(DType::F32));
    assert_eq!(catalog.layer(78, Operand::DraftInput).unwrap().shape, [6144, 12288]);
    assert_eq!(catalog.vision().count(), 347);
    assert_eq!(catalog.tensors.values().filter(|t| matches!(t.role, Role::LoopGate { .. } | Role::LoopGateBias { .. })).count(), 4);
}

#[test]
fn what_a_package_holds_wrong_is_named() {
    let refusal = |edit: &dyn Fn(&mut Manifest)| {
        let mut package = package().fitq2().unwrap().clone();
        edit(&mut package);
        Catalog::from_manifest(cfg(), &package).unwrap_err().to_string()
    };
    let gate = "loop_region_gate_1_1.weight";
    let expert = catalog::expert_tensor(9, 17, Operand::Gate).unwrap();
    let error = refusal(&|p| { p.records.remove(gate); });
    assert!(error.contains(&format!("lacks {gate} (1 tensors missing)")), "{error}");
    let error = refusal(&|p| { let extra = p.records[gate].clone(); p.records.insert("loop_region_gate_1_2.weight".into(), extra); });
    assert!(error.contains("loop_region_gate_1_2.weight is not a tensor"), "{error}");
    let error = refusal(&|p| p.records.get_mut(gate).unwrap().shape = vec![6144]);
    assert!(error.contains(gate) && error.contains("[1, 6144]") && error.contains("[6144]"), "{error}");
    let error = refusal(&|p| p.records.get_mut(gate).unwrap().parts.get_mut("data").unwrap().dtype = DType::F16);
    assert!(error.contains(gate) && error.contains("F16"), "{error}");
    // An encoded gate, an unencoded expert, an 8-bit table that isn't the embedding: no program.
    let linear = |marker| Kind::Linear { marker, sign_in: "in".into() };
    for (name, kind) in [(gate, linear(1046)), (expert.as_str(), Kind::Exact), (catalog::HEAD, Kind::Int8Row)] {
        let error = refusal(&|p| p.records.get_mut(name).unwrap().kind = kind.clone());
        assert!(error.contains(name) && error.contains("no program"), "{error}");
    }
}

/// An operand that a layer or an expert doesn't have is an error, never a panic.
#[test]
fn a_lookup_of_something_absent_is_an_error() {
    let catalog = Catalog::open(package()).unwrap();
    for (operand, _) in catalog::LAYER {
        let error = catalog.expert(9, 17, operand).unwrap_err().to_string();
        assert!(error.contains(&format!("no {operand:?}")), "{error}");
    }
    for (operand, _) in catalog::FFN { catalog.expert(9, 17, operand).unwrap(); }
    assert!(catalog.expert(2, 0, Operand::Gate).is_err()); // a dense layer
    assert!(catalog.expert(9, 256, Operand::Gate).is_err());
    assert!(catalog.layer(2, Operand::Router).is_err());
    assert!(catalog.layer(3, Operand::IndexK).is_err()); // takes the selection of layer 2
}

/// Both one and two cards accept BF16 `o_proj` and `down_proj` (column-split along K on two cards)
/// alongside BF16 output-split matrices (`q_b_proj`, `gate_proj`, `up_proj`); invalid card counts
/// remain refused.
#[test]
fn two_cards_accept_bf16_input_split_matrices_and_refuse_invalid_card_counts() {
    for (layer, leaf) in [(1, Operand::Down), (40, Operand::Down), (40, Operand::Up), (78, Operand::Down), (1, Operand::O), (40, Operand::O),
        (40, Operand::QB), (78, Operand::O)] {
        let name = catalog::layer_tensor(&cfg(), layer, leaf);
        let mut package = package().fitq2().unwrap().clone();
        let record = package.records.get_mut(&name).unwrap();
        *record = Record { shape: record.shape.clone(), ..package_record(catalog::FINAL_NORM) };
        let catalog = Catalog::from_manifest(cfg(), &package).unwrap();
        catalog.check_cards(1).unwrap();
        catalog.check_cards(2).unwrap();
    }
    assert!(Catalog::open(package()).unwrap().check_cards(0).is_err());
    assert!(Catalog::open(package()).unwrap().check_cards(3).is_err());
}

fn package_record(name: &str) -> Record { package().fitq2().unwrap().records[name].clone() }

/// Dense matrices accept every FITQ 2.0 dense code (`fq0p5`..`fq6` and `plain8`) and fail closed on unknown markers.
/// The experts take every code of the slot programs.
#[test]
fn dense_matrices_accept_every_fitq_code() {
    let layer = |operand| catalog::layer_tensor(&cfg(), 9, operand);
    let dense = [layer(Operand::QB), layer(Operand::Down), catalog::HEAD.to_owned()];
    let expert = catalog::expert_tensor(9, 17, Operand::Gate).unwrap();
    let expected = catalog::expected(&cfg());
    let read = |name: &str, code: usize| {
        let mut record = package().fitq2().unwrap().records[name].clone();
        record.kind = Kind::Linear { marker: code as u32, sign_in: "in".into() };
        catalog::stored(name, &record, expected[name].forms)
    };
    for (_, code) in FITQ2_CODE_LADDER { assert_eq!(read(&expert, code).unwrap(), Stored::Fitq { code }); }
    for (code_name, code) in FITQ2_CODE_LADDER.into_iter().chain([("plain8", 8)]) {
        for name in &dense {
            assert_eq!(read(name, code).unwrap(), Stored::Fitq { code }, "{name} {code_name}");
        }
    }
    for invalid in [0usize, 1, 2, 3, 5, 6, 7, 20025, 99999] {
        for name in &dense {
            let error = read(name, invalid).unwrap_err().to_string();
            assert!(error.starts_with(name.as_str()) && error.contains("no GLM-5.4 program runs a dense matrix"), "{error}");
        }
    }
}

#[test]
fn glm54_checks_the_codes_of_both_host_decoded_forms() {
    let kva = catalog::layer_tensor(&cfg(), 9, Operand::KvA);
    let expected = catalog::expected(&cfg());
    for (name, kind, what) in [
        (catalog::HEAD, Kind::InputRotated { marker: 99999, sign_in: "in".into() }, "input-rotated head"),
        (kva.as_str(), Kind::Decoded { marker: 99999, rot_in: 128, rot_out: 64, sign_in: "in".into() }, "decoded tensor"),
    ] {
        let mut record = package_record(name);
        record.kind = kind;
        let error = catalog::stored(name, &record, expected[name].forms).unwrap_err().to_string();
        assert_eq!(error, format!("{name}: no GLM-5.4 decoder handles {what} in code 99999"));
    }
}

/// Stock `fitq v2.0.1` GLM-5.4 2.00 bpw mixes `fq1p5` (`q_b_proj`/`o_proj`), `fq0p5..fq1p75`, `fq2..fq6`, `plain8`,
/// and BF16 exact projections; TP1 and TP2 slice and stage exact packed tile bytes.
#[test]
fn dense_slices_and_staging_charge_exact_sub2_tile_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let select = |name: &str| match name {
        n if n.ends_with("layers.1.self_attn.q_b_proj.weight") => "fq1p5",
        n if n.ends_with("layers.2.self_attn.o_proj.weight") => "fq1p5",
        n if n.ends_with("layers.3.self_attn.q_b_proj.weight") => "fq0p5",
        n if n.ends_with("layers.4.self_attn.q_b_proj.weight") => "fq0p75",
        n if n.ends_with("layers.5.self_attn.q_b_proj.weight") => "fq1",
        n if n.ends_with("layers.6.self_attn.q_b_proj.weight") => "fq1p25",
        n if n.ends_with("layers.7.self_attn.q_b_proj.weight") => "fq1p75",
        n if n.ends_with("layers.8.mlp.shared_experts.gate_proj.weight") => "fq2",
        n if n.ends_with("layers.8.mlp.shared_experts.up_proj.weight") => "fq2",
        n if n.ends_with("layers.8.mlp.shared_experts.down_proj.weight") => "fq3p5",
        _ => "fq6",
    };
    write_coded(dir.path(), |name| name.ends_with("layers.0.self_attn.q_b_proj.weight"), select);
    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    let catalog = Catalog::open(&view).unwrap();
    let one = catalog.dense_slices(&view, 1, AttentionPlacement::Context).unwrap();
    let two = catalog.dense_slices(&view, 2, AttentionPlacement::Context).unwrap();
    for (stem, tile_bytes, tp1_shape, tp2_shape) in [
        ("model.language_model.layers.1.self_attn.q_b_proj", 48u64, [16384, 2048], [8192, 2048]),
        ("model.language_model.layers.2.self_attn.o_proj", 48, [6144, 16384], [6144, 8192]),
        ("model.language_model.layers.3.self_attn.q_b_proj", 16, [16384, 2048], [8192, 2048]),
        ("model.language_model.layers.4.self_attn.q_b_proj", 24, [16384, 2048], [8192, 2048]),
        ("model.language_model.layers.5.self_attn.q_b_proj", 32, [16384, 2048], [8192, 2048]),
        ("model.language_model.layers.6.self_attn.q_b_proj", 40, [16384, 2048], [8192, 2048]),
        ("model.language_model.layers.7.self_attn.q_b_proj", 56, [16384, 2048], [8192, 2048]),
        ("model.language_model.layers.8.mlp.shared_experts.gate_proj", 64, [2048, 6144], [1024, 6144]),
        ("model.language_model.layers.8.mlp.shared_experts.down_proj", 112, [6144, 2048], [6144, 1024]),
    ] {
        let s1 = &one[stem];
        let s2 = &two[stem];
        assert_eq!(s1.shape, tp1_shape, "{stem}");
        assert_eq!(s2.shape, tp2_shape, "{stem}");
        assert_eq!(s1.bytes.tiles, (tp1_shape[0] * tp1_shape[1] / 256) as u64 * tile_bytes, "{stem}");
        assert_eq!(s2.bytes.tiles, (tp2_shape[0] * tp2_shape[1] / 256) as u64 * tile_bytes, "{stem}");
        assert_eq!(s1.bytes.row_scales, tp1_shape[0] as u64 * 4, "{stem}");
        assert_eq!(s2.bytes.row_scales, tp2_shape[0] as u64 * 4, "{stem}");
    }
    for rank in 0..2 {
        let staged = catalog.dense_staging(&view, rank, 2, AttentionPlacement::Context).unwrap();
        for part in &staged {
            assert_eq!(part.matrix_bytes(), two[&part.stem].bytes, "{}", part.stem);
        }
    }
}

/// Core matrices and the embedding may stay BF16, one by one.
#[test]
fn a_matrix_that_stays_bf16_is_no_dense_slice() {
    let dir = tempfile::tempdir().unwrap();
    let names = [catalog::EMBEDDING.to_owned(), catalog::HEAD.to_owned(), catalog::layer_tensor(&cfg(), 30, Operand::QB)];
    write_with(dir.path(), |name| names.iter().any(|n| n == name), |_| {});
    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    let catalog = Catalog::open(&view).unwrap();
    for name in &names { assert_eq!(catalog.get(name).unwrap().stored, Stored::Exact(DType::Bf16), "{name}"); }
    let slices = catalog.dense_slices(&view, 1, AttentionPlacement::Heads).unwrap();
    assert_eq!(slices.len(), 78 * CORE.len() - 1);
    assert!(!slices.contains_key("lm_head"));
}

#[test]
fn two_cards_split_the_dense_matrices_like_glm_5_3() {
    let (view, catalog) = (package(), Catalog::open(package()).unwrap());
    let one = catalog.dense_slices(view, 1, AttentionPlacement::Heads).unwrap();
    assert_eq!(one.len(), 78 * CORE.len() + 1); // and the head; not the drafter
    let stem = |leaf: &str| format!("{}30.{leaf}", catalog::LAYERS);
    for (attention, split) in [(AttentionPlacement::Heads, 2), (AttentionPlacement::Layers, 1)] {
        let two = catalog.dense_slices(view, 2, attention).unwrap();
        for (leaf, tp, shape) in [
            ("self_attn.q_a_proj", 1, [2048, 6144]),
            ("self_attn.q_b_proj", split, [16384 / split, 2048]),
            ("self_attn.o_proj", split, [6144, 16384 / split]),
            ("mlp.shared_experts.gate_proj", 2, [1024, 6144]),
            ("mlp.shared_experts.up_proj", 2, [1024, 6144]),
            ("mlp.shared_experts.down_proj", 2, [6144, 1024]),
        ] {
            let slice = &two[&stem(leaf)];
            assert_eq!((slice.tp, slice.shape), (tp, shape), "{leaf} {attention:?}");
            assert_eq!(slice.bytes.tiles * tp as u64, one[&stem(leaf)].bytes.tiles, "{leaf}");
        }
        assert_eq!(two["lm_head"].tp, 1);
        // The blocks of a whole matrix lie in the order of its outputs, whichever side two cards would split.
        for part in &catalog.dense_staging(view, 0, 1, attention).unwrap() {
            assert_eq!((part.side, part.local_shape), (TrellisSide::Output, part.global_shape), "{}", part.stem);
        }
        for rank in 0..2 {
            let staged = catalog.dense_staging(view, rank, 2, attention).unwrap();
            assert_eq!(staged.len(), two.len());
            for part in &staged { assert_eq!(part.matrix_bytes(), two[&part.stem].bytes, "{}", part.stem); }
        }
    }
}

#[test]
fn slot_programs_serve_the_experts_of_every_layer() {
    let (view, catalog) = (package(), Catalog::open(package()).unwrap());
    catalog.routed_programs(view).unwrap();
    let layer = |layer, world, rank| plan_routed_layer_staging_ep(view, &catalog::routed_prefix(layer), world, rank, 1, 0,
        true, true, ExpertTileOrder::InputMajor).unwrap();
    for rank in 0..4 {
        let plan = layer(3, 4, rank);
        assert_eq!((plan.experts, plan.hidden, plan.global_intermediate, plan.local_intermediate), (256, 6144, 2048, 512));
        assert_eq!((plan.intermediate_start, plan.gated), (rank * 512, true));
        plan.verify_accounting().unwrap();
    }
    let codes: BTreeSet<_> = fitq2_layer_codes(view).unwrap().into_keys().collect();
    assert_eq!(codes, (3..78).map(catalog::routed_prefix).collect());
}

/// Every part of the package appears once, the built-in drafter as not used.
#[test]
fn the_plan_lists_every_tensor_by_component() {
    use cuteafd_loader_plan::plan::{family::Family, spec::Component as C, Status};
    let view = package();
    let manifest = view.fitq2().unwrap();
    let parts = crate::plan::GLM54.fitq2_components(view).unwrap();
    let bytes = |parts: &mut dyn Iterator<Item = &Record>| parts.flat_map(|r| r.parts.values()).map(|p| p.byte_length).sum::<u64>();
    assert_eq!(parts.iter().map(|p| p.bytes).sum::<u64>(), bytes(&mut manifest.records.values()));
    let part = |component| parts.iter().find(|part| part.component == component).unwrap();
    assert_eq!(part(C::RoutedExpert).formats, BTreeMap::from([("FITQ fq3p5".into(), 75 * 384), ("FITQ fq4".into(), 75 * 384)]));
    assert_eq!(part(C::SpeculatorExpert).formats.values().sum::<usize>(), 768);
    assert_eq!(part(C::Vision).formats, BTreeMap::from([("BF16".into(), 347)]));
    assert_eq!(part(C::Vision).bytes, 1_311_815_680);
    assert_eq!(part(C::Embedding).formats, BTreeMap::from([("int8row".into(), 1)]));
    for part in &parts {
        let unused = matches!(part.component, C::Speculator | C::SpeculatorExpert);
        assert_eq!(part.status == Status::Unused, unused, "{:?}", part.component);
        assert_eq!(part.rejected, 0);
    }
}

/// The registry finds the family for a package, and for the official checkpoint, which it refuses by its format.
#[test]
fn a_package_opens_as_glm54_and_the_official_checkpoint_does_not() {
    let input = PlanInput::open_view_with_families(package(), crate::FAMILIES).unwrap();
    let family = input.family().unwrap();
    assert_eq!(family.id(), "glm54");
    let model = family.open(input.checkpoint()).unwrap();
    assert_eq!((model.spec().layers.len(), model.spec().vision), (78, true));
    assert!(model.spec().notes[0].contains("78 physical layers make 106 logical ones"));

    let dir = tempfile::tempdir().unwrap();
    write_snapshot(dir.path(), &official_config(), &[t("lm_head.weight", "BF16", &[154_880, 6144])], None);
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let error = input.family().unwrap().open(input.checkpoint()).err().unwrap().to_string();
    assert!(error.contains("BF16") && error.contains("FITQ 2.0 package only"), "{error}");
}

/// Complete `#37900`-faithful stock `fitq v2.0.1` manifests (`--protect auto --head fq6 --vision fq6 --mtp fq6 --allow-lowbit`)
/// for BOTH `3.25 bpw` and `2.00 bpw` open cleanly, pass `dense_slices`/`dense_staging` on TP1 & TP2, and classify all
/// 59,936 tensors byte-exact; malformed head/vision records fail closed.
#[test]
fn stock_fitq2_325bpw_and_200bpw_packages_open_slice_and_fail_closed() {
    use cuteafd_loader_io::formats::fitq2::Bf16Rows;
    use cuteafd_loader_plan::plan::{family::Family, spec::Component as C, Status};
    let full = cfg();
    let protect_auto = |name: &str, recon_guard_2bpw: bool| -> bool {
        if name.contains(".layers.78.") {
            return false;
        }
        if name.ends_with(".self_attn.q_a_proj.weight")
            || name.ends_with(".self_attn.kv_a_proj_with_mqa.weight")
            || name.ends_with(".self_attn.kv_b_proj.weight")
            || name.contains(".mlp.shared_experts.")
        {
            return true;
        }
        // Mixed exact + fq6 vision (`recon_guard` fallback on one block proj).
        if name == "model.visual.blocks.0.attn.proj.weight" {
            return true;
        }
        recon_guard_2bpw
            && (name.ends_with(".layers.0.self_attn.q_b_proj.weight")
                || name.ends_with(".layers.2.self_attn.q_b_proj.weight"))
    };
    let expert_325 = |expert: usize| match expert % 3 { 0 => "fq3", 1 => "fq3p5", _ => "fq4" };
    let expert_200 = |expert: usize| match expert % 4 { 0 => "fq1p5", 1 => "fq1p75", 2 => "fq2", _ => "fq2p5" };
    let core_325 = |name: &str| {
        if name.ends_with("o_proj.weight") { "fq4" } else { "fq6" }
    };
    let core_200 = |name: &str| match name {
        n if n.ends_with("layers.1.self_attn.q_b_proj.weight")
            || n.ends_with("layers.3.self_attn.q_b_proj.weight")
            || n.ends_with("layers.5.self_attn.q_b_proj.weight")
            || n.ends_with("layers.2.self_attn.o_proj.weight")
            || n.ends_with("layers.0.mlp.gate_proj.weight")
            || n.ends_with("layers.0.mlp.up_proj.weight") => "fq1p5",
        n if n.ends_with("layers.4.self_attn.q_b_proj.weight") => "fq0p75",
        n if n.ends_with("layers.6.self_attn.q_b_proj.weight") => "fq1",
        n if n.ends_with("layers.7.self_attn.q_b_proj.weight") => "fq1p25",
        n if n.ends_with("layers.8.self_attn.q_b_proj.weight") => "fq1p75",
        _ => "fq2p5",
    };

    for (label, is_2bpw, core_fn, expert_fn) in [
        ("3.25bpw", false, core_325 as fn(&str) -> &'static str, expert_325 as fn(usize) -> &'static str),
        ("2.00bpw", true, core_200 as fn(&str) -> &'static str, expert_200 as fn(usize) -> &'static str),
    ] {
        let dir = tempfile::tempdir().unwrap();
        write_stock_fitq2(&full, dir.path(), |n| protect_auto(n, is_2bpw), core_fn, expert_fn, false, |_| {});
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let catalog = Catalog::open(&view).unwrap();
        assert_eq!(catalog.tensors.len(), 59_936, "{label}");
        assert_eq!(catalog.get(catalog::EMBEDDING).unwrap().stored, Stored::Int8Row);
        assert_eq!(
            catalog.get(catalog::HEAD).unwrap().stored,
            Stored::Decoded { code: 1046, rot_in: 128, rot_out: 1 },
            "{label}"
        );
        // Layer 78 (`--mtp fq6`): all linears encoded, including kv_a (rot_out=64), eh_proj, kv_b, indexer.{wq_b, wk}.
        assert_eq!(
            catalog.layer(78, Operand::KvA).unwrap().stored,
            Stored::Decoded { code: 1046, rot_in: 128, rot_out: 64 },
            "{label}"
        );
        for op in [Operand::DraftInput, Operand::KvB, Operand::IndexQ, Operand::IndexK, Operand::Down] {
            assert_eq!(catalog.layer(78, op).unwrap().stored, Stored::Fitq { code: 1046 }, "{label} L78 {op:?}");
        }
        // `--protect auto`: all 75 MoE shared_experts.{gate,up,down}_proj + q_a + kv_a + kv_b are exact BF16.
        for layer in 3..78 {
            for op in [Operand::QA, Operand::KvA, Operand::KvB, Operand::Gate, Operand::Up, Operand::Down] {
                assert_eq!(catalog.layer(layer, op).unwrap().stored, Stored::Exact(DType::Bf16), "{label} L{layer} {op:?}");
            }
        }
        // Vision: 123 fq6 decoded + 1 recon_guard exact BF16 + 223 exact (1D/conv) = 347.
        let decoded_vision = catalog.vision().filter(|(_, t)| t.stored.is_decoded()).count();
        assert_eq!(decoded_vision, 123, "{label}");
        assert_eq!(
            catalog.get("model.visual.blocks.0.attn.proj.weight").unwrap().stored,
            Stored::Exact(DType::Bf16)
        );
        // Host decode peak for lm_head and vision matches Bf16Rows::host_bytes.
        let head_host = catalog.decoded_host_bytes(&view, [catalog::HEAD]).unwrap();
        assert_eq!(
            head_host,
            Bf16Rows::host_bytes(&view.fitq2().unwrap().records[catalog::HEAD].kind, [154_880, 6144]).unwrap()
        );
        let vision_host = catalog.decoded_host_bytes(&view, catalog.vision().map(|(n, _)| n)).unwrap();
        let merger_kind = &view.fitq2().unwrap().records["model.visual.merger.gate_proj.weight"].kind;
        assert_eq!(
            vision_host,
            Bf16Rows::host_bytes(merger_kind, [10_240, 6144]).unwrap()
                .max(Bf16Rows::host_bytes(merger_kind, [6144, 10_240]).unwrap())
        );
        // TP1 & TP2 slicing and staging succeed cleanly without lm_head or BF16 shared_experts.
        for ranks in [1, 2] {
            let slices = catalog.dense_slices(&view, ranks, AttentionPlacement::Context).unwrap();
            assert!(!slices.contains_key("lm_head"), "{label} TP{ranks}");
            assert!(!slices.keys().any(|stem| stem.contains("shared_experts")), "{label} TP{ranks}");
            for rank in 0..ranks {
                let staged = catalog.dense_staging(&view, rank, ranks, AttentionPlacement::Context).unwrap();
                assert_eq!(staged.len(), slices.len(), "{label} TP{ranks} rank {rank}");
            }
        }
        // Component census accounts for every manifest byte cleanly.
        let parts = crate::plan::GLM54.fitq2_components(&view).unwrap();
        let manifest = view.fitq2().unwrap();
        let total: u64 = manifest.records.values().flat_map(|r| r.parts.values()).map(|p| p.byte_length).sum();
        assert_eq!(parts.iter().map(|p| p.bytes).sum::<u64>(), total, "{label}");
        let part = |c| parts.iter().find(|p| p.component == c).unwrap();
        assert_eq!(part(C::LmHead).formats, BTreeMap::from([("FITQ fq6".into(), 1)]));
        assert_eq!(part(C::Vision).formats, BTreeMap::from([("BF16".into(), 224), ("FITQ fq6".into(), 123)]));
        assert_eq!(part(C::Speculator).status, Status::Unused);
        assert_eq!(part(C::SpeculatorExpert).status, Status::Unused);
    }

    // Negative controls: bad head marker, decoded conv vision weight, and decoded trunk kv_b fail closed.
    let dir = tempfile::tempdir().unwrap();
    write_stock_fitq2(&full, dir.path(), |n| protect_auto(n, false), core_325, expert_325, false, |_| {});
    let base = CheckpointView::select(dir.path(), CoreView::Original).unwrap().fitq2().unwrap().clone();
    for (name, kind) in [
        (catalog::HEAD, Kind::InputRotated { marker: 99999, sign_in: "HEAD.in.lm_head".into() }),
        ("model.visual.patch_embed.proj.weight", Kind::Decoded { marker: 1046, rot_in: 128, rot_out: 1, sign_in: "HEAD.in.lm_head".into() }),
        ("model.language_model.layers.0.self_attn.kv_b_proj.weight", Kind::Decoded { marker: 1046, rot_in: 128, rot_out: 64, sign_in: "HEAD.in.lm_head".into() }),
    ] {
        let mut bad = base.clone();
        bad.records.get_mut(name).unwrap().kind = kind;
        let err = Catalog::from_manifest(full.clone(), &bad).unwrap_err().to_string();
        assert!(err.contains(name), "{name}: {err}");
    }
}

/// Real stock `fitq v2.0.3` GLM-5.4 packages (`3.25bpw` / `2bpw`) emit fused `gate_up` + `down`
/// routed expert records and natively pack looped-region `self_attn.indexer.{wk,wq_b}.weight`
/// (`layers.{26,30,34,38,42,46,50}`) in `fq4` (`rot_in=rot_out=128`) while non-looped indexer
/// layers stay exact BF16.
#[test]
fn fused_stock_fitq2_experts_and_encoded_loop_indexer_open_and_stage() {
    let full = cfg();
    let dir = tempfile::tempdir().unwrap();
    let loop_idx_layer = |name: &str| -> bool {
        [26usize, 30, 34, 38, 42, 46, 50].iter().any(|l| {
            name == format!("model.language_model.layers.{l}.self_attn.indexer.wk.weight")
                || name == format!("model.language_model.layers.{l}.self_attn.indexer.wq_b.weight")
        })
    };
    let keep = |name: &str| -> bool {
        if name.contains(".layers.78.") { return false; }
        name.ends_with(".self_attn.q_a_proj.weight")
            || name.ends_with(".self_attn.kv_a_proj_with_mqa.weight")
            || name.ends_with(".self_attn.kv_b_proj.weight")
            || name.contains(".mlp.shared_experts.")
            || ((name.ends_with(".self_attn.indexer.wk.weight") || name.ends_with(".self_attn.indexer.wq_b.weight"))
                && !loop_idx_layer(name))
    };
    let core_code = |name: &str| if loop_idx_layer(name) { "fq4" } else { "fq6" };
    let expert_2bpw = |e: usize| ["fq0p5", "fq1p5", "fq3"][e % 3];
    write_stock_fitq2_with(&full, dir.path(), keep, core_code, expert_2bpw, false, true, |_| {});

    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    let catalog = Catalog::open(&view).unwrap();
    assert_eq!(catalog.expert(3, 0, Operand::GateUp).unwrap().shape, [4096, 6144]);
    assert_eq!(catalog.expert(3, 0, Operand::Down).unwrap().shape, [6144, 2048]);
    assert_eq!(catalog.layer(0, Operand::IndexK).unwrap().stored, Stored::Exact(DType::Bf16));
    assert_eq!(catalog.layer(26, Operand::IndexK).unwrap().stored, Stored::Fitq { code: 4 });
    assert!(matches!(catalog.layer(78, Operand::IndexK).unwrap().stored, Stored::Fitq { .. }));
    let error = mtp::MtpStaging::open(&view, 0, 1, ExpertTileOrder::InputMajor).unwrap_err();
    assert!(error.to_string().contains("exact BF16 IndexK"), "{error}");
    assert_eq!(catalog.layer(26, Operand::IndexQ).unwrap().stored, Stored::Fitq { code: 4 });

    for ranks in [1, 2] {
        let slices = catalog.dense_slices(&view, ranks, AttentionPlacement::Context).unwrap();
        let wk = &slices["model.language_model.layers.26.self_attn.indexer.wk"];
        let wqb = &slices["model.language_model.layers.26.self_attn.indexer.wq_b"];
        assert_eq!((wk.tp, wk.shape), (1, [128, 6144]), "TP{ranks}: indexer.wk stays whole");
        assert_eq!((wqb.tp, wqb.shape), (1, [4096, 2048]), "TP{ranks}: indexer.wq_b stays whole");
        assert!(!slices.contains_key("model.language_model.layers.0.self_attn.indexer.wk"));
    }

    let plan = plan_routed_layer_staging_ep(&view, &catalog::routed_prefix(3), 4, 0, 1, 0, true, true,
        ExpertTileOrder::InputMajor).unwrap();
    assert_eq!((plan.experts, plan.hidden, plan.global_intermediate, plan.local_intermediate), (256, 6144, 2048, 512));
    plan.verify_accounting().unwrap();
}

#[test]
fn native_mtp_stages_only_the_physical_draft_layer() -> anyhow::Result<()> {
    let open = |rank, cards| mtp::MtpStaging::open(package(), rank, cards, ExpertTileOrder::InputMajor);
    assert!(open(2, 2).is_err());
    for (rank, cards) in [(0, 1), (0, 2), (1, 2)] {
        let plan = open(rank, cards)?;
        assert_eq!((plan.layer, plan.dense.len(), plan.exact.len()), (78, 6, if rank == 0 { 17 } else { 13 }));
        let prefix = "model.language_model.layers.78.";
        assert!(plan.exact.iter().all(|part| part.record_name.starts_with(prefix)));
        for op in [Operand::DraftInput, Operand::DraftEmbeddingNorm, Operand::DraftHiddenNorm, Operand::DraftHeadNorm] {
            let name = catalog::layer_tensor(&cfg(), 78, op);
            assert_eq!(plan.arena.views().contains_key(&name), rank == 0);
        }
        for part in &plan.dense {
            assert!(part.record_name.starts_with(prefix));
            let whole = part.stem.ends_with(".q_a_proj");
            let input = part.stem.ends_with(".o_proj") || part.stem.ends_with(".down_proj");
            assert_eq!((part.rank, part.ranks), if whole { (0, 1) } else { (rank, cards) });
            assert_eq!(part.side == TrellisSide::Input, cards == 2 && input);
        }
        assert_eq!(plan.experts.layer_prefix, catalog::routed_prefix(78));
        assert_eq!((plan.experts.experts, plan.experts.local_intermediate), (256, 2048 / cards));
        plan.experts.verify_accounting()?;
    }
    Ok(())
}

#[test]
fn native_mtp_rejects_unbound_bf16_and_mixed_codebook_projections() -> anyhow::Result<()> {
    for exact in [true, false] {
        let dir = tempfile::tempdir()?;
        let draft_q = catalog::layer_tensor(&cfg(), 78, Operand::QA);
        write_coded(dir.path(), |name| exact && name == draft_q,
            |name| if name == draft_q { "fq4" } else { "fq6" });
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let error = mtp::MtpStaging::open(&view, 0, 1, ExpertTileOrder::InputMajor).unwrap_err();
        assert!(error.to_string().contains("QA") && error.to_string().contains("no matching target projection"), "{error}");
    }
    Ok(())
}
