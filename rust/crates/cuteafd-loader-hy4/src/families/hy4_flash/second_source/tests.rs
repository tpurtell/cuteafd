use super::super::engram::{engram_placement, read_lookup_table, Hy4EngramTable};
use super::super::engram_remote::test_fixture::{hy4_config_with_primes, write_hy4_fp8_engram_source, LAYER_PRIMES};
use super::super::engram_remote::{hy4_flash_column_map_for_plan, prepare_hy4_flash_engram};
use super::*;
use cuteafd_loader_io::formats::fitq2::fixture::{generate_sparse_checkpoint, FixtureLinearSpec};
use cuteafd_loader_placement::media::still_tower::StillTowerInventory;
use cuteafd_loader_placement::placement::planner::{Baseline, Domain, Location};
use serde_json::{json, Value};
use std::io::Write;
use std::path::PathBuf;

/// Rows of layers 1, 11, 21, 31: the sums of `LAYER_PRIMES`.
const ROWS: [usize; 4] = [2206, 3604, 5096, 6684];
/// 17,590 rows of 96 code bytes and a 4-byte scale.
const TABLE_BYTES: u64 = 1_759_000;
const TABLE_SHARD: &str = "model-00002-of-00003.safetensors";
const TOWER_SHARD: &str = "model-00003-of-00003.safetensors";

#[derive(Clone, Copy, PartialEq)]
enum Vit { Encoded, Plain }

fn merge(into: &mut Value, from: &Value) {
    match (into, from) {
        (Value::Object(into), Value::Object(from)) =>
            for (key, value) in from { merge(into.entry(key.clone()).or_insert(Value::Null), value); },
        (into, from) => *into = from.clone(),
    }
}

fn config() -> Value {
    let mut config = hy4_config_with_primes(&LAYER_PRIMES);
    merge(&mut config, &serde_json::from_str(include_str!(
        "../../../../../cuteafd-loader/src/families/hy4_flash/fixtures/vision_config.json")).unwrap());
    config
}

fn tower_shapes() -> Vec<(String, Vec<usize>)> { VisionContract::from_config(&config()).unwrap().tensor_shapes() }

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
fn package(dir: &Path, vit: Vit) {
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
    let (signs, linears) = if vit == Vit::Encoded { (vec![("vision_signs", 1152, 0, 2)], vec![encoded]) } else { (vec![], vec![]) };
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
}

fn source(dir: &Path, tower: &[(String, Vec<usize>)]) -> Vec<Vec<u8>> {
    std::fs::create_dir_all(dir).unwrap();
    write_hy4_fp8_engram_source(dir, &config(), 2, tower).unwrap().1
}

fn select(dir: &Path) -> CheckpointView { CheckpointView::select(dir, CoreView::Original).unwrap() }

fn hub(home: &Path, model: &str, revision: &str) -> PathBuf {
    home.join(format!("hub/models--{}/snapshots/{revision}", model.replace('/', "--")))
}

#[test]
fn a_package_takes_fp8_tables_and_an_unencoded_tower_from_the_pinned_checkpoint() {
    let home = tempfile::tempdir().unwrap();
    let dir = hub(home.path(), "test/Hy4-flash-FITQ", "abc");
    let pinned = hub(home.path(), "wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC", "cc72179113573d751ed3245e3e58d3640694378d");
    package(&dir, Vit::Encoded);
    let tables = source(&pinned, &tower_shapes());
    let alone = select(&dir);
    assert!(needs_source(&alone).unwrap());
    // Everything the source stands in for could be gone: nothing below opens it.
    for shard in [TABLE_SHARD, TOWER_SHARD] { std::fs::remove_file(dir.join(shard)).unwrap(); }

    let view = with_source(alone.clone(), None).unwrap();
    assert!(!needs_source(&view).unwrap());
    let companion = view.companion().unwrap();
    assert_eq!(companion.label(), "wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC@cc72179113573d751ed3245e3e58d3640694378d");
    // 4 x 2 table parts, 4 lookup tables, 441 tower tensors; the package's BF16 tables, lookup tables,
    // encoded matrix (3 parts), its input signs and bias.
    assert_eq!(companion.report().tensors.len(), 8 + 4 + 441);
    assert_eq!(view.replaced().len(), 4 + 4 + 3 + 1 + 1);
    assert_eq!(companion.shards().len(), 8 + 2);
    assert_ne!(view.fingerprint(), alone.fingerprint());

    assert!(view.weight_map().unwrap().values().all(|shard| shard != TABLE_SHARD && shard != TOWER_SHARD));
    let checkpoint = Checkpoint::open_view(&view).unwrap();
    let from = |shard: &str| checkpoint.tensors.iter().filter(|tensor| tensor.shard.ends_with(shard)).count();
    assert_eq!((from(TABLE_SHARD), from("native-globals-0001.safetensors")), (0, 441));
    assert_eq!(view.fitq2().unwrap().records.keys().collect::<Vec<_>>(), ["model.norm.weight"]);

    let cfg = Hy4FlashConfig::from_hf(&checkpoint.config).unwrap();
    let placement = engram_placement(&checkpoint, &cfg).unwrap();
    assert_eq!((placement.table_bytes, placement.preloaded_bytes, placement.mapped), (TABLE_BYTES, 0, 4));
    assert!(placement.reason.ends_with(&format!("from {}", companion.label())), "{}", placement.reason);
    for (index, layer) in [1, 11, 21, 31].into_iter().enumerate() {
        // SAFETY: nothing writes the shards while the table is mapped.
        let table = unsafe { Hy4EngramTable::open(&checkpoint, &cfg, layer, [1, 1]) }.unwrap();
        let last = ROWS[index] - 1;
        assert_eq!(table.mapped().row(last as u64).unwrap(), &tables[index][last * 100..]);
        assert_eq!(read_lookup_table(&checkpoint, layer, 120_818).unwrap()[120_817], 120_817);
    }

    assert_eq!(tower(&view).unwrap(), Tower::Source);
    assert_eq!(tower_snapshot(&view).unwrap(), pinned);
    let arena = StillTowerInventory::from_checkpoint(&checkpoint, 4096).unwrap().arena;
    let plain = tempfile::tempdir().unwrap();
    source(plain.path(), &tower_shapes());
    let original = Checkpoint::open_view(&select(plain.path())).unwrap();
    assert_eq!(arena.bytes(), StillTowerInventory::from_checkpoint(&original, 4096).unwrap().arena.bytes());
    for mode in [MediaMode::Auto, MediaMode::Off, MediaMode::Rtx(None)] {
        assert_eq!(vision_mode(&view, mode).unwrap(), (mode, None));
    }
    let error = vision_mode(&view, MediaMode::Spark(None)).unwrap_err().to_string();
    assert!(error.contains("VISION=spark") && error.contains("ENGRAM_MODEL_ID"), "{error}");

    let budget = |id: &str, location| Budget { id: id.into(), locations: vec![location], physical_bytes: 1, logical_bytes: 1,
        baseline: Baseline::Forecast { occupied: 0, source: "test".into(), assumed: false },
        headroom: cuteafd_loader_placement::placement::reserve::spark() };
    let budgets = || vec![budget("rtx0", Location::coordinator(0)),
        budget("spark0", Location { device: Device::Spark(0), domain: Domain::Managed }), budget("host", Location::HOST)];
    let ids = |view: &CheckpointView| vision_budgets(view, budgets()).unwrap().into_iter().map(|budget| budget.id).collect::<Vec<_>>();
    assert_eq!(ids(&view), ["rtx0", "host"]);
    assert_eq!(ids(&select(plain.path())), ["rtx0", "spark0", "host"]);

    // Workers open the package only, so its tables cannot go to the Sparks.
    let error = prepare_hy4_flash_engram(&checkpoint, &cfg, 2).err().unwrap().to_string();
    assert_eq!(error, SPARK_ENGRAM_UNSUPPORTED);
    assert_eq!(hy4_flash_column_map_for_plan(&checkpoint, &cfg, 2).err().unwrap().to_string(), SPARK_ENGRAM_UNSUPPORTED);
}

#[test]
fn an_unencoded_tower_of_the_package_is_used_as_it_is() {
    let (dir, other) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    package(dir.path(), Vit::Plain);
    source(other.path(), &tower_shapes());
    let view = with_source(select(dir.path()), Some(other.path())).unwrap();
    assert_eq!(tower(&view).unwrap(), Tower::Checkpoint);
    assert_eq!(tower_snapshot(&view).unwrap(), dir.path());
    assert!(!view.companion().unwrap().tensors().keys().any(|name| VisionContract::is_tensor(name)));
    let checkpoint = Checkpoint::open_view(&view).unwrap();
    let own = checkpoint.tensors.iter().filter(|t| VisionContract::is_tensor(&t.meta.name)).collect::<Vec<_>>();
    assert_eq!(own.len(), 441);
    assert!(own.iter().all(|tensor| tensor.shard == TOWER_SHARD));
    assert_eq!(vision_mode(&view, MediaMode::Spark(None)).unwrap(), (MediaMode::Spark(None), None));
}

#[test]
fn without_a_tower_images_are_refused_by_name_and_text_works() {
    let (dir, other) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    package(dir.path(), Vit::Encoded);
    source(other.path(), &[]);
    let view = with_source(select(dir.path()), Some(other.path())).unwrap();
    let checkpoint = Checkpoint::open_view(&view).unwrap();
    let cfg = Hy4FlashConfig::from_hf(&checkpoint.config).unwrap();
    assert_eq!(engram_placement(&checkpoint, &cfg).unwrap().table_bytes, TABLE_BYTES);
    assert_eq!(tower(&view).unwrap(), Tower::Missing);
    assert_eq!(vision_mode(&view, MediaMode::Auto).unwrap(), (MediaMode::Off, Some(NO_TOWER)));
    assert_eq!(vision_mode(&view, MediaMode::Off).unwrap(), (MediaMode::Off, None));
    for mode in [MediaMode::Rtx(None), MediaMode::Spark(None)] {
        let error = vision_mode(&view, mode).unwrap_err().to_string();
        assert!(error.starts_with("VISION: ") && error.contains("ENGRAM_MODEL_ID"), "{error}");
    }
}

#[test]
fn an_unfit_source_is_refused_by_name_before_the_start() {
    let dir = tempfile::tempdir().unwrap();
    package(dir.path(), Vit::Encoded);
    let refusal = |write: &dyn Fn(&Path)| {
        let other = tempfile::tempdir().unwrap();
        write(other.path());
        let error = format!("{:#}", with_source(select(dir.path()), Some(other.path())).unwrap_err());
        assert!(error.starts_with(PURPOSE) && PURPOSE.contains("ENGRAM_MODEL_ID"), "{error}");
        error
    };
    let changed = |edit: fn(&mut Value)| move |other: &Path| {
        let mut config = config();
        edit(&mut config);
        write_hy4_fp8_engram_source(other, &config, 2, &[]).unwrap();
    };
    // The same bytes after `from` became `to`.
    let patched = |file: &'static str, from: &'static str, to: &'static str| move |other: &Path| {
        source(other, &[]);
        let mut bytes = std::fs::read(other.join(file)).unwrap();
        let at = bytes.windows(from.len()).position(|w| w == from.as_bytes()).unwrap();
        assert_eq!(from.len(), to.len());
        bytes[at..at + from.len()].copy_from_slice(to.as_bytes());
        std::fs::write(other.join(file), bytes).unwrap();
    };
    let part = "engram-fp8-layer-21-part-00001.safetensors";
    type Write<'a> = Box<dyn Fn(&Path) + 'a>;
    let cases: Vec<(Write, &str)> = vec![
        (Box::new(|other| { source(other, &[]); std::fs::remove_file(other.join(part)).unwrap(); }),
            "lacks engram-fp8-layer-21-part-00001.safetensors"),
        (Box::new(patched("cuteafd-mc.json", "\"rows\":1103", "\"rows\":1102")), "layer 1 has 2205 rows, config expects 2206"),
        (Box::new(patched(part, "[2548,100]", "[2548,128]")), "shape mismatch (expected [2548, 100])"),
        (Box::new(changed(|c| {
            c["text_config"]["engram_layer_ids"] = json!([2, 12, 22, 31]);
            let sizes = c["text_config"]["engram_layer_head_vocab_sizes"].as_object_mut().unwrap();
            let last = sizes.remove("32").unwrap();
            sizes.insert("31".into(), last);
        })), "its Engram layers are [1, 11, 21, 30], not [1, 11, 21, 31]"),
        (Box::new(changed(|c| c["text_config"]["engram_seed"] = json!(10_008))), "its Engram geometry is another model's"),
        (Box::new(|other| {
            std::fs::write(other.join("config.json"), r#"{"model_type":"deepseek_v41"}"#).unwrap();
            std::fs::write(other.join("model.safetensors.index.json"), r#"{"weight_map":{}}"#).unwrap();
        }), "it is not a Hy4-flash checkpoint (model_type \"deepseek_v41\")"),
        (Box::new(|other| { source(other, &[]); std::fs::remove_file(other.join("cuteafd-mc.json")).unwrap(); }), "has no FP8 Engram tables"),
        (Box::new(|other| {
            source(other, &[]);
            let path = other.join("engram-lookup.safetensors");
            let mut bytes = std::fs::read(&path).unwrap();
            *bytes.last_mut().unwrap() ^= 1;
            std::fs::write(path, bytes).unwrap();
        }), "model.layers.31.engram_layer.lookup_table differs, so its tables belong to another model"),
        (Box::new(|other| {
            let mut tower = tower_shapes();
            tower[1].1 = vec![1153];
            source(other, &tower);
        }), "vit.embeddings.patch_embedding.bias"),
    ];
    for (write, expected) in cases {
        let error = refusal(&*write);
        assert!(error.contains(expected), "{expected}: {error}");
    }
}

#[test]
fn no_downloaded_source_names_the_setting_and_the_download() {
    let home = tempfile::tempdir().unwrap();
    let dir = hub(home.path(), "test/Hy4-flash-FITQ", "abc");
    package(&dir, Vit::Encoded);
    let error = format!("{:#}", with_source(select(&dir), None).unwrap_err());
    assert!(error.contains("ENGRAM_MODEL_ID") && error.contains("wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC@\
        cc72179113573d751ed3245e3e58d3640694378d is not downloaded; run `nest hf download"), "{error}");
}

#[test]
fn a_package_with_its_own_fp8_tables_stays_as_it_was() {
    let dir = tempfile::tempdir().unwrap();
    source(dir.path(), &tower_shapes());
    let alone = select(dir.path());
    let view = with_source(alone.clone(), None).unwrap();
    assert!(view.companion().is_none() && view.replaced().is_empty());
    assert_eq!((view.fingerprint(), view.engram_fp8_snapshot()), (alone.fingerprint(), dir.path()));
    let checkpoint = Checkpoint::open_view(&view).unwrap();
    let cfg = Hy4FlashConfig::from_hf(&checkpoint.config).unwrap();
    let placement = engram_placement(&checkpoint, &cfg).unwrap();
    assert_eq!((placement.table_bytes, placement.reason.as_str()), (TABLE_BYTES, "Hy4-flash FP8 Engram is mmap-only"));
    assert!(hy4_flash_column_map_for_plan(&checkpoint, &cfg, 2).is_ok());
    for mode in [MediaMode::Auto, MediaMode::Off, MediaMode::Rtx(None), MediaMode::Spark(None)] {
        assert_eq!(vision_mode(&view, mode).unwrap(), (mode, None));
    }
    assert_eq!(tower_snapshot(&view).unwrap(), dir.path());
    let error = with_source(alone, Some(dir.path())).unwrap_err().to_string();
    assert!(error.ends_with("takes no separate Engram tables; unset ENGRAM_MODEL_ID and ENGRAM_MODEL_REVISION"), "{error}");
}
