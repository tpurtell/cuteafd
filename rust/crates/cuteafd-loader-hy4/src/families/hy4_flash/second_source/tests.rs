use super::super::engram::{engram_placement, read_lookup_table, Hy4EngramTable};
use super::super::engram_remote::test_fixture::write_hy4_fp8_engram_source;
use super::super::engram_remote::{hy4_flash_column_map_for_plan, prepare_hy4_flash_engram};
use super::test_fixture::*;
use super::*;
use cuteafd_loader_placement::media::still_tower::StillTowerInventory;
use cuteafd_loader_placement::placement::planner::{Baseline, Domain, Location};
use serde_json::{json, Value};

/// 17,590 rows of 96 code bytes and a 4-byte scale.
const TABLE_BYTES: u64 = 1_759_000;

#[test]
fn a_package_takes_fp8_tables_and_an_unencoded_tower_from_the_pinned_checkpoint() {
    let home = tempfile::tempdir().unwrap();
    let dir = hub(home.path(), "test/Hy4-flash-FITQ", "abc");
    let pinned = hub(home.path(), "wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC", "cc72179113573d751ed3245e3e58d3640694378d");
    package(&dir, Vit::Encoded);
    let tables = source(&pinned, &tower_shapes());
    let alone = select(&dir);
    assert!(needs_source(&alone).unwrap());
    std::fs::remove_file(dir.join(TOWER_SHARD)).unwrap();
    let view = with_source(alone.clone(), None, MediaMode::Auto).unwrap();
    // The package's own tables only prove whose the FP8 tables are: nothing below opens them.
    std::fs::remove_file(dir.join(TABLE_SHARD)).unwrap();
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
    let view = with_source(select(dir.path()), Some(other.path()), MediaMode::Auto).unwrap();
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
    let view = with_source(select(dir.path()), Some(other.path()), MediaMode::Auto).unwrap();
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
        let error = format!("{:#}", with_source(select(dir.path()), Some(other.path()), MediaMode::Auto).unwrap_err());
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

/// Hy4-flash and Hy4.1-flash have tables of the same sizes, hashes and lookup tables; only the rows differ.
#[test]
fn tables_of_another_training_are_refused_by_name() {
    let other = tempfile::tempdir().unwrap();
    source(other.path(), &tower_shapes());
    let table = |layer: usize| format!("model.layers.{layer}.engram_layer.multi_head_embedding.embedding.weight");
    let start = |dir: &Path| with_source(select(dir), Some(other.path()), MediaMode::Auto);
    let dir = tempfile::tempdir().unwrap();
    package(dir.path(), Vit::Encoded);
    start(dir.path()).unwrap();
    // One other row, in the last table.
    write_own_rows(dir.path(), &table(31), ROWS[3], |row| if row == 1023 { row + 1 } else { row });
    let error = format!("{:#}", start(dir.path()).unwrap_err());
    assert!(error.contains("1 of the first 1024 rows of Engram layer 31 differ from the package's own, so these tables belong to \
        another model; name this model's FP8 tables in ENGRAM_MODEL_ID"), "{error}");
}

/// Hy4-flash's tables beside Hy4.1-flash, and the other way round, in both kinds of source.
#[test]
fn tables_made_from_another_checkpoint_are_refused_by_name() {
    let dir = tempfile::tempdir().unwrap();
    package(dir.path(), Vit::Encoded);
    type Write = fn(&Path, &[(String, Vec<usize>)]) -> Vec<Vec<u8>>;
    for write in [source as Write, tables_only] {
        let other = tempfile::tempdir().unwrap();
        write(other.path(), &tower_shapes());
        let start = || with_source(select(dir.path()), Some(other.path()), MediaMode::Auto).map_err(|error| format!("{error:#}"));
        let (repo, revision) = ("synthetic/hy4-flash", "a".repeat(40));
        encoded_from(dir.path(), repo, &revision);
        start().unwrap();
        for (repo, revision) in [("synthetic/hy4.1-flash", revision.clone()), (repo, "b".repeat(40))] {
            encoded_from(dir.path(), repo, &revision);
            let error = start().unwrap_err();
            assert!(error.contains(&format!("its Engram tables were made from synthetic/hy4-flash@{}, but the package from \
                {repo}@{revision}; name this model's FP8 tables in ENGRAM_MODEL_ID", "a".repeat(40))), "{error}");
        }
        // A package that names no original is decided by its rows.
        std::fs::remove_file(dir.path().join("cuteafd.json")).unwrap();
        start().unwrap();
        write_own_rows(dir.path(), "model.layers.1.engram_layer.multi_head_embedding.embedding.weight", ROWS[0], |row| row + 1);
        let error = start().unwrap_err();
        assert!(error.contains("rows of Engram layer 1 differ from the package's own"), "{error}");
        write_own_rows(dir.path(), "model.layers.1.engram_layer.multi_head_embedding.embedding.weight", ROWS[0], |row| row);
    }
}

#[test]
fn a_repository_of_tables_alone_is_a_source() {
    let (dir, other) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    package(dir.path(), Vit::Encoded);
    let tables = tables_only(other.path(), &tower_shapes());
    let start = || with_source(select(dir.path()), Some(other.path()), MediaMode::Auto);
    let view = start().unwrap();
    assert_eq!(tower(&view).unwrap(), Tower::Source);
    assert_eq!(view.companion().unwrap().report().tensors.len(), 8 + 4 + 441);
    let checkpoint = Checkpoint::open_view(&view).unwrap();
    let cfg = Hy4FlashConfig::from_hf(&checkpoint.config).unwrap();
    for (index, layer) in [1, 11, 21, 31].into_iter().enumerate() {
        // SAFETY: nothing writes the shards while the table is mapped.
        let table = unsafe { Hy4EngramTable::open(&checkpoint, &cfg, layer, [1, 1]) }.unwrap();
        let last = ROWS[index] - 1;
        assert_eq!(table.mapped().row(last as u64).unwrap(), &tables[index][last * 100..]);
    }

    let path = other.path().join("engram-fp8.json");
    let good: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let edits: [(fn(&mut Value), &str); 5] = [
        (|v| v["schema"] = json!("cuteafd-engram-fp8-v2"), "unsupported engram-fp8.json schema cuteafd-engram-fp8-v2"),
        (|v| v["source"]["revision"] = json!("main"), "engram-fp8.json requires a pinned source repo and revision"),
        (|v| { v.as_object_mut().unwrap().remove("source"); }, "missing field `source`"),
        (|v| v["tables"] = json!(1), "unknown field `tables`"),
        (|v| v["engram_fp8"]["row_bytes"] = json!(192), "invalid FP8 Engram layout"),
    ];
    for (edit, expected) in edits {
        let mut bad = good.clone();
        edit(&mut bad);
        std::fs::write(&path, bad.to_string()).unwrap();
        let error = format!("{:#}", start().unwrap_err());
        assert!(error.contains(expected), "{expected}: {error}");
    }
}

/// Five parts put layer 1's first 1,024 rows into three files.
#[test]
fn compared_rows_are_read_across_the_parts() {
    let (dir, other) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    package(dir.path(), Vit::Encoded);
    write_hy4_fp8_engram_source(other.path(), &config(), 5, &tower_shapes()).unwrap();
    let start = || with_source(select(dir.path()), Some(other.path()), MediaMode::Auto);
    start().unwrap();
    let table = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight";
    let per_part = ROWS[0].div_ceil(5);
    for (changed, differ) in [(per_part - 1, 1), (per_part, 1), (2 * per_part + 7, 1), (1023, 1), (1024, 0)] {
        write_own_rows(dir.path(), table, ROWS[0], |row| if row == changed { row + 1 } else { row });
        let error = start().err().map(|error| format!("{error:#}"));
        assert_eq!(error.is_some(), differ == 1, "row {changed}: {error:?}");
        assert!(error.is_none_or(|error| error.contains("1 of the first 1024 rows of Engram layer 1 differ")), "row {changed}");
    }
}

/// Real rows: a Hy4-flash package takes Hy4-flash's FP8 tables, and Hy4.1-flash's own rows do not fit them.
#[test]
#[ignore = "reads downloaded checkpoints under CUTEAFD_DEPLOYMENT_TEST_HF_HOME"]
fn real_tables_fit_their_own_model_only() {
    let hub = Path::new(&std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME").unwrap()).join("hub");
    let snapshot = |model: &str| std::fs::read_dir(hub.join(model).join("snapshots")).unwrap().next().unwrap().unwrap().path();
    let tables = snapshot("models--wrldsuksgo2mars--Hy4-flash-EXL3-K4-MC");
    with_source(select(&snapshot("models--wrldsuksgo2mars--Hy4-flash-FITQ2-4bpw")), Some(&tables), MediaMode::Auto).unwrap();

    let source = select(&tables);
    let cfg = Hy4FlashConfig::from_hf(&source.config().unwrap()).unwrap();
    let fp8 = hy4_flash_engram_sources(&tables, &cfg, source.engram_fp8().unwrap()).unwrap();
    for (model, fits) in [("models--tencent--Hy4-flash", true), ("models--tencent--Hy4.1-flash", false)] {
        let original = Checkpoint::open_view(&select(&snapshot(model))).unwrap();
        for (layer, table) in cfg.engram_layers.iter().zip(&fp8) {
            let EngramLayerSource::SinglePlane { parts, .. } = table else { panic!("layout") };
            let name = format!("model.layers.{layer}.engram_layer.multi_head_embedding.embedding.weight");
            let own = original.tensors.iter().find(|tensor| tensor.meta.name == name).unwrap();
            let read = |path: &Path, offset, bytes| {
                let mut out = vec![0; bytes];
                File::open(path).unwrap().read_exact_at(&mut out, offset).unwrap();
                out
            };
            let other = different_scales(&read(&original.snapshot.join(&own.shard), own.meta.byte_offset, 1024 * 192),
                &read(&parts[0].path, parts[0].offset, 1024 * 100));
            println!("{model} layer {layer}: {other} of 1024 scales differ");
            assert_eq!(other == 0, fits, "{model} layer {layer}");
        }
    }
}

#[test]
fn no_downloaded_source_names_the_setting_and_the_download() {
    let home = tempfile::tempdir().unwrap();
    let dir = hub(home.path(), "test/Hy4-flash-FITQ", "abc");
    package(&dir, Vit::Encoded);
    let error = format!("{:#}", with_source(select(&dir), None, MediaMode::Auto).unwrap_err());
    assert!(error.contains("ENGRAM_MODEL_ID") && error.contains("wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC@\
        cc72179113573d751ed3245e3e58d3640694378d is not downloaded; run `nest hf download"), "{error}");
}

#[test]
fn a_package_with_its_own_fp8_tables_stays_as_it_was() {
    let dir = tempfile::tempdir().unwrap();
    source(dir.path(), &tower_shapes());
    let alone = select(dir.path());
    let view = with_source(alone.clone(), None, MediaMode::Auto).unwrap();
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
    let error = with_source(alone, Some(dir.path()), MediaMode::Auto).unwrap_err().to_string();
    assert!(error.ends_with("takes no separate Engram tables; unset ENGRAM_MODEL_ID and ENGRAM_MODEL_REVISION"), "{error}");
}

#[test]
fn with_vision_off_a_broken_tower_of_the_source_stops_nothing() {
    let (dir, other) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    package(dir.path(), Vit::Encoded);
    let mut tower = tower_shapes();
    tower[1].1 = vec![1153];
    source(other.path(), &tower);
    let select = |vision| with_source(select(dir.path()), Some(other.path()), vision);
    for vision in [MediaMode::Auto, MediaMode::Rtx(None)] {
        let error = format!("{:#}", select(vision).unwrap_err());
        assert!(error.contains("vit.embeddings.patch_embedding.bias"), "{error}");
    }
    std::fs::remove_file(other.path().join("native-globals-0001.safetensors")).unwrap();
    let view = select(MediaMode::Off).unwrap();
    let checkpoint = Checkpoint::open_view(&view).unwrap();
    let cfg = Hy4FlashConfig::from_hf(&checkpoint.config).unwrap();
    assert_eq!(engram_placement(&checkpoint, &cfg).unwrap().table_bytes, TABLE_BYTES);
    // Neither tower is in the view.
    assert_eq!(view.fitq2().unwrap().records.keys().collect::<Vec<_>>(), ["model.norm.weight"]);
    assert!(!view.companion().unwrap().tensors().keys().any(|name| VisionContract::is_tensor(name)));
    // The tables stay mandatory.
    std::fs::remove_file(other.path().join("engram-fp8-layer-21-part-00001.safetensors")).unwrap();
    assert!(format!("{:#}", select(MediaMode::Off).unwrap_err()).contains("lacks engram-fp8-layer-21-part-00001.safetensors"));
}

/// The reader marks the input signs of the encoded tower as unused; they leave with it, unless a kept matrix needs them.
#[test]
fn input_signs_leave_with_the_encoded_tower_unless_a_kept_matrix_uses_them() {
    use cuteafd_loader_io::formats::fitq2::Kind;
    let other = tempfile::tempdir().unwrap();
    source(other.path(), &tower_shapes());
    for (vit, marked, left) in [(Vit::Encoded, Kind::Unused, &["model.norm.weight"][..]),
        (Vit::SharedSigns, Kind::Signs, &["model.layers.0.mlp.down_proj.weight", "model.norm.weight", "vision_signs"][..])] {
        let dir = tempfile::tempdir().unwrap();
        package(dir.path(), vit);
        let alone = select(dir.path());
        assert_eq!(alone.fitq2().unwrap().records["vision_signs"].kind, marked);
        let view = with_source(alone, Some(other.path()), MediaMode::Auto).unwrap();
        assert_eq!(view.fitq2().unwrap().records.keys().collect::<Vec<_>>(), left);
        let opened = Checkpoint::open_view(&view).unwrap().tensors.iter().filter(|tensor| tensor.shard == TOWER_SHARD).count();
        assert_eq!(opened, left.len() / 3);
    }
}
