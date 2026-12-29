use super::super::engram::{engram_placement, read_lookup_table, Hy4EngramHasher, Hy4EngramTable, ENGRAM_HEADS};
use super::super::engram_remote::test_fixture::write_hy4_fp8_engram_source;
use super::super::engram_remote::{hy4_flash_column_map_for_plan, prepare_hy4_flash_engram};
use super::test_fixture::*;
use super::*;
use cuteafd_loader_io::formats::mapped_table::token_table::TokenTable;
use cuteafd_loader_io::formats::mapped_table::ReadPriority;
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
        another model"), "{error}");
}

/// Hy4-flash's tables beside Hy4.1-flash, and the other way round.
#[test]
fn tables_made_from_another_checkpoint_are_refused_by_name() {
    let (dir, other) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    package(dir.path(), Vit::Encoded);
    source(other.path(), &tower_shapes());
    let start = || with_source(select(dir.path()), Some(other.path()), MediaMode::Auto).map_err(|error| format!("{error:#}"));
    start().unwrap();
    let (repo, revision) = ("synthetic/hy4-flash", "a".repeat(40));
    for (repo, revision) in [("synthetic/hy4.1-flash", revision), (repo, "b".repeat(40))] {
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
}

#[test]
fn a_package_with_fp8_tables_of_its_own_needs_no_second_checkpoint() {
    let (dir, other) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    package(dir.path(), Vit::Plain);
    let tables = source(other.path(), &tower_shapes());
    own_tables(dir.path(), other.path());
    let alone = select(dir.path());
    assert!(!needs_source(&alone).unwrap());
    let view = with_source(alone.clone(), None, MediaMode::Auto).unwrap();
    // A Spark worker selects the package itself.
    assert_eq!(super::super::engram_remote::prepare_hy4_flash_engram_from_snapshot(dir.path(), 2).unwrap().1.len(), 4);
    // The BF16 tables only prove whose the FP8 tables are: nothing below opens them.
    std::fs::remove_file(dir.path().join(TABLE_SHARD)).unwrap();
    assert!(view.companion().is_none());
    assert_eq!(view.replaced().len(), 4);
    assert_eq!((view.fingerprint(), view.engram_fp8_snapshot()), (alone.fingerprint(), dir.path()));
    let checkpoint = Checkpoint::open_view(&view).unwrap();
    let cfg = Hy4FlashConfig::from_hf(&checkpoint.config).unwrap();
    assert_eq!(engram_placement(&checkpoint, &cfg).unwrap().table_bytes, TABLE_BYTES);
    for (index, layer) in [1, 11, 21, 31].into_iter().enumerate() {
        // SAFETY: nothing writes the shards while the table is mapped.
        let table = unsafe { Hy4EngramTable::open(&checkpoint, &cfg, layer, [1, 1]) }.unwrap();
        let last = ROWS[index] - 1;
        assert_eq!(table.mapped().row(last as u64).unwrap(), &tables[index][last * 100..]);
        assert_eq!(read_lookup_table(&checkpoint, layer, 120_818).unwrap()[120_817], 120_817);
    }
    assert_eq!((tower(&view).unwrap(), tower_snapshot(&view).unwrap()), (Tower::Checkpoint, dir.path()));
    // Workers open the same package, so its tables can go to the Sparks.
    assert_eq!(prepare_hy4_flash_engram(&checkpoint, &cfg, 2).unwrap().sources.len(), 4);
    // Selected again, the view stays as it is; a second checkpoint is refused.
    assert_eq!(with_source(view.clone(), None, MediaMode::Auto).unwrap().fingerprint(), view.fingerprint());
    let error = with_source(alone, Some(other.path()), MediaMode::Auto).unwrap_err().to_string();
    assert!(error.ends_with("takes no separate Engram tables; unset ENGRAM_MODEL_ID and ENGRAM_MODEL_REVISION"), "{error}");
}

#[test]
fn unfit_tables_of_the_package_itself_are_refused_by_name() {
    let other = tempfile::tempdir().unwrap();
    source(other.path(), &[]);
    let part = "engram-fp8-layer-21-part-00001.safetensors";
    type Change = fn(&Path);
    let cases: [(Change, &str); 7] = [
        (|dir| edit_addendum(dir, |v| v["engram_fp8"]["source"]["repo"] = json!("synthetic/hy4.1-flash")),
            "cuteafd.json engram_fp8 was made from synthetic/hy4.1-flash@aaaa"),
        (|dir| edit_addendum(dir, |v| v["engram_fp8"]["source"]["revision"] = json!("b".repeat(40))),
            "but the package from synthetic/hy4-flash@aaaa"),
        (|dir| edit_addendum(dir, |v| { v["engram_fp8"].as_object_mut().unwrap().remove("source"); }), "cuteafd.json source"),
        (|dir| edit_addendum(dir, |v| v["engram_fp8"]["row_bytes"] = json!(192)), "invalid FP8 Engram layout"),
        (|dir| edit_addendum(dir, |v| { v["engram_fp8"]["layers"].as_array_mut().unwrap().pop(); }), "declares 3 layers, config expects 4"),
        (|dir| std::fs::remove_file(dir.join("engram-fp8-layer-21-part-00001.safetensors")).unwrap(), part),
        (|dir| write_own_rows(dir, "model.layers.31.engram_layer.multi_head_embedding.embedding.weight", ROWS[3], |row| row + 1),
            "rows of Engram layer 31 differ from the package's own"),
    ];
    for (change, expected) in cases {
        let dir = tempfile::tempdir().unwrap();
        package(dir.path(), Vit::Plain);
        own_tables(dir.path(), other.path());
        change(dir.path());
        let started = CheckpointView::select(dir.path(), CoreView::Original).and_then(|view| with_source(view, None, MediaMode::Auto));
        let error = format!("{:#}", started.unwrap_err());
        assert!(error.contains(expected), "{expected}: {error}");
    }
}

/// The rows as the card gets them.
fn gather(table: &Hy4EngramTable, rows: &[u64]) -> Vec<u8> {
    let mut out = vec![0; rows.len() * 192];
    table.gather_decoded_bf16_into(rows, ReadPriority::Decode, true, &mut out).unwrap();
    out
}

fn open_table(checkpoint: &Checkpoint, cfg: &Hy4FlashConfig, layer: usize) -> Hy4EngramTable {
    let shares = TokenTable::shares(128, 1, 16, ENGRAM_HEADS);
    // SAFETY: nothing writes the shards while the table is mapped.
    unsafe { Hy4EngramTable::open(checkpoint, cfg, layer, shares) }.unwrap()
}

/// The first and last row, and the first ones that cross a 4 KiB page of the file.
fn edge_rows(offset: u64, rows: u64) -> Vec<u64> {
    let crossing = (0..rows).filter(|row| (offset + row * 192) / 4096 != (offset + row * 192 + 191) / 4096).take(8);
    [0, rows - 1].into_iter().chain(crossing).collect()
}

#[test]
fn a_model_trained_on_bf16_rows_reads_the_packages_own_tables_unrounded() {
    let (dir, other) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    package(dir.path(), Vit::Plain);
    let tables = unrounded(dir.path());
    source(other.path(), &tower_shapes());
    // FP8 tables beside them change nothing.
    for fp8_beside in [false, true] {
        if fp8_beside { own_tables(dir.path(), other.path()); }
        let alone = select(dir.path());
        assert!(!needs_source(&alone).unwrap());
        let error = with_source(alone.clone(), Some(other.path()), MediaMode::Auto).unwrap_err().to_string();
        assert!(error.ends_with("takes no separate Engram tables; unset ENGRAM_MODEL_ID and ENGRAM_MODEL_REVISION"), "{error}");
        let view = with_source(alone.clone(), None, MediaMode::Auto).unwrap();
        assert!(view.companion().is_none() && view.replaced().is_empty());
        assert_eq!(view.fingerprint(), alone.fingerprint());
        let checkpoint = Checkpoint::open_view(&view).unwrap();
        let cfg = Hy4FlashConfig::from_hf(&checkpoint.config).unwrap();
        let placement = engram_placement(&checkpoint, &cfg).unwrap();
        assert_eq!((placement.table_bytes, placement.preloaded_bytes, placement.mapped), (17_590 * 192, 0, 4));
        assert_eq!(placement.reason, "Hy4-flash BF16 Engram is mmap-only");
        for (stored, layer) in tables.iter().zip([1, 11, 21, 31]) {
            let table = open_table(&checkpoint, &cfg, layer);
            assert_eq!((table.rows(), table.row_bytes()), (stored.len() as u64 / 192, 192));
            let name = super::table_name(layer);
            let offset = checkpoint.tensors.iter().find(|tensor| tensor.meta.name == name).unwrap().meta.byte_offset;
            let rows = edge_rows(offset, table.rows());
            assert_eq!(rows.len(), 10);
            let want = |shift: u64| rows.iter().flat_map(|row| {
                let at = ((row + shift) % table.rows()) as usize * 192;
                stored[at..at + 192].to_vec()
            }).collect::<Vec<_>>();
            assert_eq!(gather(&table, &rows), want(0));
            assert_ne!(gather(&table, &rows), want(1));
        }
        for error in [prepare_hy4_flash_engram(&checkpoint, &cfg, 2).err().unwrap(),
            hy4_flash_column_map_for_plan(&checkpoint, &cfg, 2).err().unwrap(),
            super::super::engram_remote::prepare_hy4_flash_engram_from_snapshot(dir.path(), 2).err().unwrap()] {
            assert_eq!(error.to_string(), SPARK_ENGRAM_BF16_UNSUPPORTED);
        }
    }
}

#[test]
fn missing_or_misshapen_bf16_tables_are_refused_by_name() {
    let dir = tempfile::tempdir().unwrap();
    package(dir.path(), Vit::Plain);
    unrounded(dir.path());
    let mut checkpoint = Checkpoint::open_view(&select(dir.path())).unwrap();
    let cfg = Hy4FlashConfig::from_hf(&checkpoint.config).unwrap();
    let own = checkpoint.tensors.iter().position(|tensor| tensor.meta.name == super::table_name(21)).unwrap();
    let whole = checkpoint.tensors[own].clone();
    checkpoint.tensors[own].meta.shape[0] -= 1;
    let short = engram_placement(&checkpoint, &cfg).unwrap_err().to_string();
    checkpoint.tensors[own] = whole;
    checkpoint.tensors[own].meta.dtype = DType::F16;
    let dtype = engram_placement(&checkpoint, &cfg).unwrap_err().to_string();
    for error in [short, dtype] { assert!(error.contains("layers.21.") && error.contains("must be BF16 [5096, 96]"), "{error}"); }
    checkpoint.tensors.remove(own);
    assert_eq!(engram_placement(&checkpoint, &cfg).unwrap_err().to_string(), "engram_fp8_embedding is false, so the model reads \
        its own BF16 Engram tables, but the checkpoint lacks model.layers.21.engram_layer.multi_head_embedding.embedding.weight");
}

/// Real rows of Hy4.1-flash, against the F32 reference's lookup and the file.
#[test]
#[ignore = "reads the downloaded Hy4.1-flash under CUTEAFD_DEPLOYMENT_TEST_HF_HOME"]
fn real_bf16_rows_equal_the_references_bit_for_bit() {
    let snapshot = Path::new(&std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME").unwrap())
        .join("hub/models--tencent--Hy4.1-flash/snapshots/0db369642c550cab91645d0c4a6bc1739da2ac0c");
    let checkpoint = Checkpoint::open_view(&select(&snapshot)).unwrap();
    let cfg = Hy4FlashConfig::from_hf(&checkpoint.config).unwrap();
    assert_eq!(engram_placement(&checkpoint, &cfg).unwrap().table_bytes, 660_006_416 * 192);
    let tokens = reference_tokens();
    for (layer, reference) in REFERENCE_ROWS {
        let hasher = Hy4EngramHasher::new(&cfg, layer, read_lookup_table(&checkpoint, layer, 120_818).unwrap()).unwrap();
        let mut rows = Vec::new();
        hasher.hash(&mut hasher.start(), &tokens, &mut rows).unwrap();
        let table = open_table(&checkpoint, &cfg, layer);
        assert_eq!(f32_digest(&gather(&table, &rows)), reference, "layer {layer}");
        // One row off in one of the 4,096 lookups.
        rows[4095] ^= 1;
        assert_ne!(f32_digest(&gather(&table, &rows)), reference, "layer {layer}");

        let own = checkpoint.tensors.iter().find(|tensor| tensor.meta.name == super::table_name(layer)).unwrap();
        let file = File::open(snapshot.join(&own.shard)).unwrap();
        let edges = edge_rows(own.meta.byte_offset, table.rows());
        let mut stored = vec![0; edges.len() * 192];
        for (row, out) in edges.iter().zip(stored.chunks_exact_mut(192)) {
            file.read_exact_at(out, own.meta.byte_offset + row * 192).unwrap();
        }
        assert_eq!(gather(&table, &edges), stored, "layer {layer}");
    }
}

/// An encoded tower is not run, and nothing supplies another.
#[test]
fn own_tables_beside_an_encoded_tower_serve_text() {
    let (dir, other) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    package(dir.path(), Vit::Encoded);
    source(other.path(), &[]);
    own_tables(dir.path(), other.path());
    let view = with_source(select(dir.path()), None, MediaMode::Auto).unwrap();
    assert!(!view.fitq2().unwrap().records.keys().any(|name| name.starts_with("vit.")));
    assert_eq!(vision_mode(&view, MediaMode::Auto).unwrap(), (MediaMode::Off, Some(NO_TOWER)));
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
#[ignore = "manual archive check, install retired Hy4-flash checkpoints (EXL3-K4-MC, FITQ2-4bpw, tencent/Hy4-flash) under CUTEAFD_DEPLOYMENT_TEST_HF_HOME"]
fn real_tables_fit_their_own_model_only() {
    let hub = Path::new(&std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME").unwrap()).join("hub");
    let snapshot = |model: &str| std::fs::read_dir(hub.join(model).join("snapshots")).unwrap().next().unwrap().unwrap().path();
    let tables = snapshot("models--wrldsuksgo2mars--Hy4-flash-EXL3-K4-MC");
    let package = snapshot("models--wrldsuksgo2mars--Hy4-flash-FITQ2-4bpw");
    with_source(select(&package), Some(&tables), MediaMode::Auto).unwrap();
    // The same package with the same tables as its own.
    let own = tempfile::tempdir().unwrap();
    for (dir, prefix) in [(&package, ""), (&tables, "engram-fp8-")] {
        for file in std::fs::read_dir(dir).unwrap().map(|file| file.unwrap()) {
            let name = file.file_name().into_string().unwrap();
            if name.starts_with(prefix) && name != "cuteafd.json" {
                std::os::unix::fs::symlink(file.path().canonicalize().unwrap(), own.path().join(name)).unwrap();
            }
        }
    }
    let read = |path: std::path::PathBuf| serde_json::from_slice::<serde_json::Value>(&std::fs::read(path).unwrap()).unwrap();
    let mut addendum = read(package.join("cuteafd.json"));
    addendum["engram_fp8"] = read(tables.join("cuteafd-mc.json"))["engram_fp8"].clone();
    addendum["engram_fp8"]["source"] = addendum["source"].clone();
    std::fs::write(own.path().join("cuteafd.json"), addendum.to_string()).unwrap();
    let view = with_source(select(own.path()), None, MediaMode::Auto).unwrap();
    assert!(view.companion().is_none());
    let checkpoint = Checkpoint::open_view(&view).unwrap();
    let placement = engram_placement(&checkpoint, &Hy4FlashConfig::from_hf(&checkpoint.config).unwrap()).unwrap();
    assert_eq!(placement.table_bytes, 66_000_641_600);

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

/// #1619: Native packed FITQ 2.0 `fq6` vision tower (`vit.*`) stays in the main checkpoint for both
/// Hy4.1-flash (BF16 Engram, no companion) and Hy4-flash (with `ENGRAM_MODEL_ID` FP8 tables),
/// supports `VISION=auto`, `VISION=rtx`, and `VISION=spark`, and prices exact packed ~0.42 GB VRAM
/// with zero decoded BF16 weight cache.
#[test]
fn native_fq6_vision_tower_serves_from_main_checkpoint_on_hy41_and_with_engram_source() {
    use cuteafd_loader_io::formats::fitq2::{fq6_vision_region_bytes, hy4_flash_vision_fq6_scratch_bytes};

    // 1. Hy4.1-flash (`engram_fp8_embedding = false`, no companion): native fq6 vit.* from main checkpoint.
    let hy41 = tempfile::tempdir().unwrap();
    package(hy41.path(), Vit::NativeFq6);
    unrounded(hy41.path());
    let alone = select(hy41.path());
    assert!(!needs_source(&alone).unwrap());
    let view = with_source(alone, None, MediaMode::Auto).unwrap();
    assert!(view.companion().is_none() && view.replaced().is_empty());
    assert_eq!(tower(&view).unwrap(), Tower::Checkpoint);
    assert_eq!(tower_snapshot(&view).unwrap(), hy41.path());
    for mode in [MediaMode::Auto, MediaMode::Off, MediaMode::Rtx(None), MediaMode::Spark(None)] {
        assert_eq!(vision_mode(&view, mode).unwrap(), (mode, None));
    }
    let ckpt = Checkpoint::open_view(&view).unwrap();
    let inv = StillTowerInventory::from_checkpoint(&ckpt, 4096).unwrap();
    assert_eq!(inv.decoded_host_bytes, 0, "native fq6 vision must keep zero BF16 host decode buffer");
    // 162 packed fq6 matrices + 279 exact BF16 tensors: ~0.42 GB (~421 MB), ~488 MiB below full BF16 (~934 MB).
    let expected_fq6: usize = 108 * fq6_vision_region_bytes(1152, 1152).unwrap()
        + 27 * fq6_vision_region_bytes(1152, 4304).unwrap()
        + 27 * fq6_vision_region_bytes(4304, 1152).unwrap();
    assert_eq!(expected_fq6, 309_940_992);
    assert!(inv.arena.bytes() > 410_000_000 && inv.arena.bytes() < 435_000_000,
        "unexpected Hy4.1-flash native fq6 vision arena bytes: {}", inv.arena.bytes());
    let bf16_scratch = cuteafd_loader_placement::media::still_tower::scratch_bytes(
        cuteafd_loader_placement::media::still_tower::StillTowerKind::Hy4Flash, 4096,
    ).unwrap();
    let fq6_scratch = hy4_flash_vision_fq6_scratch_bytes(4096, true).unwrap().next_multiple_of(256) as u64;
    assert_eq!(inv.scratch, bf16_scratch + fq6_scratch);

    // 2. Hy4-flash (`engram_fp8_embedding = true`, paired with `ENGRAM_MODEL_ID`): companion supplies
    //    ONLY FP8 Engram tables + lookup tables; native fq6 vit.* stays in main checkpoint so
    //    VISION=spark and Spark vision budgets remain enabled.
    let (hy4, other) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    package(hy4.path(), Vit::NativeFq6);
    source(other.path(), &tower_shapes());
    let view = with_source(select(hy4.path()), Some(other.path()), MediaMode::Auto).unwrap();
    assert_eq!(tower(&view).unwrap(), Tower::Checkpoint);
    assert_eq!(tower_snapshot(&view).unwrap(), hy4.path());
    assert!(!view.companion().unwrap().tensors().keys().any(|name| VisionContract::is_tensor(name)));
    assert_eq!(vision_mode(&view, MediaMode::Spark(None)).unwrap(), (MediaMode::Spark(None), None));
    let budget = |id: &str, location| Budget { id: id.into(), locations: vec![location], physical_bytes: 1, logical_bytes: 1,
        baseline: Baseline::Forecast { occupied: 0, source: "test".into(), assumed: false },
        headroom: cuteafd_loader_placement::placement::reserve::spark() };
    let budgets = vec![
        budget("rtx0", Location::coordinator(0)),
        budget("spark0", Location { device: Device::Spark(0), domain: Domain::Managed }),
        budget("host", Location::HOST),
    ];
    let ids: Vec<_> = vision_budgets(&view, budgets).unwrap().into_iter().map(|b| b.id).collect();
    assert_eq!(ids, ["rtx0", "spark0", "host"]);
}

/// Helper to build a custom Hy4-flash FITQ 2.0 package (with valid Engram rows/lookups)
/// from arbitrary `vit.*` records so malformed-tower and legacy-encoding tests share one writer.
fn write_custom_hy4_fitq_package(
    dir: &Path,
    vit_records: Vec<(String, i64, (Value, Vec<cuteafd_loader_io::formats::fitq2::fixture::PartSpec>))>,
) {
    use cuteafd_loader_io::formats::fitq2::fixture::{write_package, PartSpec};
    use std::os::unix::fs::FileExt;
    std::fs::create_dir_all(dir).unwrap();
    let layers = [1i64, 11, 21, 31];
    let lookups = layers.map(|layer| format!("model.layers.{layer}.engram_layer.lookup_table"));
    let tables = layers.map(|layer| format!("model.layers.{layer}.engram_layer.multi_head_embedding.embedding.weight"));
    let exact = |dtype: &'static str, role: &'static str, shape: Vec<usize>| {
        (json!({"kind":"exact","dtype":dtype,"role":role,"shape":shape}), vec![PartSpec("data", dtype, shape, Vec::new())])
    };
    let mut records = Vec::<(String, i64, (Value, Vec<PartSpec>))>::new();
    records.push(("model.norm.weight".into(), -1, exact("BF16", "norm", vec![3072])));
    for i in 0..4 {
        records.push((lookups[i].clone(), layers[i], exact("I32", "lookup_table", vec![120_818])));
        records.push((tables[i].clone(), layers[i], exact("BF16", "engram", vec![ROWS[i], 96])));
    }
    records.extend(vit_records);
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
}

/// OCR #5571 Finding #6: `tower()` must verify every expected `vit.*` name, shape, and BF16 dtype
/// (and native fq6 contract), never relying on record count alone — so malformed `vit.*` records
/// fall back cleanly to a valid companion tower instead of skipping it and failing placement,
/// and fail closed (`Tower::Missing`) when no companion supplies a tower.
#[test]
fn malformed_own_vit_records_never_return_checkpoint_and_fall_back_or_fail_closed() {
    use cuteafd_loader_io::formats::fitq2::fixture::{linear_extents, signs_record, PartSpec};

    enum Fault {
        WrongName,
        WrongExactShape,
        WrongExactDtype,
        WrongNativeFq6Shape,
    }

    let companion = tempfile::tempdir().unwrap();
    source(companion.path(), &tower_shapes());

    for (label, fault) in [
        ("wrong_name", Fault::WrongName),
        ("wrong_exact_shape", Fault::WrongExactShape),
        ("wrong_exact_dtype", Fault::WrongExactDtype),
        ("wrong_native_fq6_shape", Fault::WrongNativeFq6Shape),
    ] {
        let mut vit_records = Vec::<(String, i64, (Value, Vec<PartSpec>))>::new();
        for (idx, (name, shape)) in tower_shapes().into_iter().enumerate() {
            match fault {
                Fault::WrongName if idx == 1 => {
                    // Same record count (441), but replaces `vit.embeddings.patch_embedding.bias`
                    // with an unexpected `vit.*` name of valid BF16 shape.
                    vit_records.push((
                        "vit.unexpected.extra.bias".into(),
                        -1,
                        (
                            json!({"kind":"exact","dtype":"BF16","role":"vision","shape":shape}),
                            vec![PartSpec("data", "BF16", shape, Vec::new())],
                        ),
                    ));
                    continue;
                }
                Fault::WrongExactShape if name == "vit.embeddings.patch_embedding.bias" => {
                    let bad_shape = vec![1153];
                    vit_records.push((
                        name,
                        -1,
                        (
                            json!({"kind":"exact","dtype":"BF16","role":"vision","shape":bad_shape}),
                            vec![PartSpec("data", "BF16", bad_shape, Vec::new())],
                        ),
                    ));
                    continue;
                }
                Fault::WrongExactDtype if name == "vit.embeddings.patch_embedding.bias" => {
                    vit_records.push((
                        name,
                        -1,
                        (
                            json!({"kind":"exact","dtype":"F32","role":"vision","shape":shape}),
                            vec![PartSpec("data", "F32", shape, Vec::new())],
                        ),
                    ));
                    continue;
                }
                Fault::WrongNativeFq6Shape if name == "vit.layers.0.self_attn.q_proj.weight" => {
                    // Valid native fq6 geometry (1152x1280, rot_in=128) with exact count 441,
                    // but wrong shape vs contract [1152, 1152].
                    let sign = format!("VISION.in.{name}");
                    let (srec, mut sparts) = signs_record(1280, 128, 1);
                    sparts[0].3.clear();
                    vit_records.push((sign.clone(), -1, (srec, sparts)));
                    let (mut rec, parts) = linear_extents("fq6", [1152, 1280], [128, 1], &sign);
                    rec["role"] = json!("vision");
                    vit_records.push((name, -1, (rec, parts)));
                    continue;
                }
                _ => {}
            }
            let record = match shape[..] {
                [n, k] if VisionContract::is_native_fq6_matrix(&name) => {
                    let rot_in = VisionContract::expected_native_fq6_rot_in(&name).unwrap();
                    let sign = format!("VISION.in.{name}");
                    let (srec, mut sparts) = signs_record(k, rot_in, 1);
                    sparts[0].3.clear();
                    vit_records.push((sign.clone(), -1, (srec, sparts)));
                    let (mut rec, parts) = linear_extents("fq6", [n, k], [rot_in, 1], &sign);
                    rec["role"] = json!("vision");
                    (rec, parts)
                }
                _ => (
                    json!({"kind":"exact","dtype":"BF16","role":"vision","shape":shape}),
                    vec![PartSpec("data", "BF16", shape, Vec::new())],
                ),
            };
            vit_records.push((name, -1, record));
        }

        // 1. With a valid companion tower: falls back cleanly to Tower::Source and passes placement inventory.
        let with_comp = tempfile::tempdir().unwrap();
        write_custom_hy4_fitq_package(with_comp.path(), vit_records);
        let alone = select(with_comp.path());
        assert_eq!(tower(&alone).unwrap(), Tower::Missing, "{label}: alone must be Tower::Missing");
        let fallback = with_source(alone, Some(companion.path()), MediaMode::Auto).unwrap();
        assert_eq!(tower(&fallback).unwrap(), Tower::Source, "{label}: must fall back to companion Tower::Source");
        assert_eq!(tower_snapshot(&fallback).unwrap(), companion.path(), "{label}");
        let ckpt = Checkpoint::open_view(&fallback).unwrap();
        let inv = StillTowerInventory::from_checkpoint(&ckpt, 4096).unwrap();
        assert!(inv.arena.bytes() > 900_000_000, "{label}: companion BF16 tower must pass placement inventory");

        // 2. Without a companion (Hy4.1-flash BF16 Engram): fails closed as Tower::Missing.
        unrounded(with_comp.path());
        let no_comp = with_source(select(with_comp.path()), None, MediaMode::Auto).unwrap();
        assert_eq!(tower(&no_comp).unwrap(), Tower::Missing, "{label}: no companion must stay Tower::Missing");
        assert_eq!(vision_mode(&no_comp, MediaMode::Auto).unwrap(), (MediaMode::Off, Some(NO_TOWER)), "{label}");
        assert!(vision_mode(&no_comp, MediaMode::Rtx(None)).is_err(), "{label}: explicit VISION=rtx must fail closed");
    }
}

/// OCR #5571 Finding #7: Legacy Hy4-flash FITQ 2.0 checkpoints whose `vit.*` matrices use
/// non-128 dimensions with 16-wide rotations and `rot_out > 1` (e.g. `[4304, 1152]` `[128, 16]`
/// and `[1152, 4304]` `[16, 128]`) still parse as `Kind::Unused` and fall back cleanly to the
/// companion `Tower::Source` via `with_source`.
#[test]
fn legacy_non128_rot_out_gt_1_vit_package_parses_and_falls_back_to_companion_source() {
    use cuteafd_loader_io::formats::fitq2::fixture::{linear_extents, signs_record, PartSpec};

    let (dir, companion) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    source(companion.path(), &tower_shapes());

    let (s128, mut p128) = signs_record(1152, 128, 11);
    p128[0].3.clear();
    let (s16, mut p16) = signs_record(4304, 16, 12);
    p16[0].3.clear();
    let (mut fc1, pfc1) = linear_extents("fq6", [4304, 1152], [128, 16], "VIT.in.fc1");
    fc1["role"] = json!("vision");
    let (mut fc2, pfc2) = linear_extents("fq6", [1152, 4304], [16, 128], "VIT.in.fc2");
    fc2["role"] = json!("vision");

    write_custom_hy4_fitq_package(
        dir.path(),
        vec![
            ("VIT.in.fc1".into(), -1, (s128, p128)),
            ("VIT.in.fc2".into(), -1, (s16, p16)),
            ("vit.layers.0.mlp.dense_h_to_4h.weight".into(), -1, (fc1, pfc1)),
            ("vit.layers.0.mlp.dense_4h_to_h.weight".into(), -1, (fc2, pfc2)),
            (
                "vit.layers.0.self_attn.q_proj.bias".into(),
                -1,
                (
                    json!({"kind":"exact","dtype":"BF16","role":"vision","shape":[1152]}),
                    vec![PartSpec("data", "BF16", vec![1152], Vec::new())],
                ),
            ),
        ],
    );

    let alone = select(dir.path());
    let manifest = alone.fitq2().unwrap();
    for name in [
        "VIT.in.fc1",
        "VIT.in.fc2",
        "vit.layers.0.mlp.dense_h_to_4h.weight",
        "vit.layers.0.mlp.dense_4h_to_h.weight",
    ] {
        assert_eq!(manifest.records[name].kind, Kind::Unused, "{name}");
    }
    assert_eq!(tower(&alone).unwrap(), Tower::Missing);

    let view = with_source(alone, Some(companion.path()), MediaMode::Auto).unwrap();
    assert_eq!(tower(&view).unwrap(), Tower::Source);
    assert_eq!(tower_snapshot(&view).unwrap(), companion.path());
    assert_eq!(view.fitq2().unwrap().records.keys().collect::<Vec<_>>(), ["model.norm.weight"]);
    let ckpt = Checkpoint::open_view(&view).unwrap();
    let inv = StillTowerInventory::from_checkpoint(&ckpt, 4096).unwrap();
    assert_eq!(inv.decoded_host_bytes, 0);
    assert!(inv.arena.bytes() > 900_000_000);
}

/// OCR #5580 Finding #1: Structurally valid `vit.*` matrices encoded as `fq4` with `rot_out == 1`
/// and native-compatible geometry must classify as `Kind::Unused` (along with their unshared
/// signs) so checkpoint opening succeeds and `with_source` falls back cleanly to the companion
/// `Tower::Source`, while malformed native `fq6` data still fails closed at open.
#[test]
fn valid_rot_out_1_fq4_vit_package_classifies_unused_and_falls_back_to_companion_source() {
    use cuteafd_loader_io::formats::fitq2::fixture::{linear_extents, signs_record, PartSpec};

    let (dir, companion) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    source(companion.path(), &tower_shapes());

    let (s128, mut p128) = signs_record(1152, 128, 21);
    p128[0].3.clear();
    let (s16, mut p16) = signs_record(4304, 16, 22);
    p16[0].3.clear();
    let (mut q4, pq4) = linear_extents("fq4", [1152, 1152], [128, 1], "VIT.in.q4");
    q4["role"] = json!("vision");
    let (mut fc2_4, pfc2_4) = linear_extents("fq4", [1152, 4304], [16, 1], "VIT.in.fc2_4");
    fc2_4["role"] = json!("vision");

    write_custom_hy4_fitq_package(
        dir.path(),
        vec![
            ("VIT.in.q4".into(), -1, (s128, p128)),
            ("VIT.in.fc2_4".into(), -1, (s16, p16)),
            ("vit.layers.0.self_attn.q_proj.weight".into(), -1, (q4, pq4)),
            ("vit.layers.0.mlp.dense_4h_to_h.weight".into(), -1, (fc2_4, pfc2_4)),
            (
                "vit.layers.0.self_attn.q_proj.bias".into(),
                -1,
                (
                    json!({"kind":"exact","dtype":"BF16","role":"vision","shape":[1152]}),
                    vec![PartSpec("data", "BF16", vec![1152], Vec::new())],
                ),
            ),
        ],
    );

    let alone = select(dir.path());
    let manifest = alone.fitq2().unwrap();
    for name in [
        "VIT.in.q4",
        "VIT.in.fc2_4",
        "vit.layers.0.self_attn.q_proj.weight",
        "vit.layers.0.mlp.dense_4h_to_h.weight",
    ] {
        assert_eq!(manifest.records[name].kind, Kind::Unused, "{name}");
    }
    assert_eq!(tower(&alone).unwrap(), Tower::Missing);

    let view = with_source(alone, Some(companion.path()), MediaMode::Auto).unwrap();
    assert_eq!(tower(&view).unwrap(), Tower::Source);
    assert_eq!(tower_snapshot(&view).unwrap(), companion.path());
    assert_eq!(view.fitq2().unwrap().records.keys().collect::<Vec<_>>(), ["model.norm.weight"]);
    let ckpt = Checkpoint::open_view(&view).unwrap();
    let inv = StillTowerInventory::from_checkpoint(&ckpt, 4096).unwrap();
    assert_eq!(inv.decoded_host_bytes, 0);
    assert!(inv.arena.bytes() > 900_000_000);

    // Malformed native `fq6` (`rot_out == 1`, invalid `rot_in == 32`) still fails closed at open.
    let bad = tempfile::tempdir().unwrap();
    let (s32, mut p32) = signs_record(1152, 32, 23);
    p32[0].3.clear();
    let (mut q32, pq32) = linear_extents("fq6", [1152, 1152], [32, 1], "VISION.in.bad32");
    q32["role"] = json!("vision");
    let mut full = config();
    full["quantization_config"] = json!({"quant_method":"fitq","version":"2.0.3","tile_order":"input_major","manifest":"fitq_manifest.json"});
    cuteafd_loader_io::formats::fitq2::fixture::write_package(
        bad.path(),
        full,
        vec![
            ("VISION.in.bad32", -1, (s32, p32)),
            ("vit.layers.0.self_attn.q_proj.weight", -1, (q32, pq32)),
        ],
        |_| {},
    );
    let err = format!("{:#}", CheckpointView::select(bad.path(), CoreView::Original).unwrap_err());
    assert!(err.contains("native fq6 vision requires rot_in in {16, 128}"), "{err}");
}
