use super::*;
use sha2::{Digest, Sha256};

#[test]
fn python_identity_contract() {
    assert_eq!(digest(b"abc"), "06b05ab6733a618578af5f94892f3950");
    assert_eq!(
        key("probe", json!({"é":"敬","a":[1,null,false]})).unwrap(),
        "119315c05b48f450033a5fd91d5366ab"
    );
    for raw in [
        r#"{"a":{"b":1,"b":2}}"#,
        r#"{"b":1,"a":2}"#,
        "1.0",
        "18446744073709551616",
    ] {
        assert!(decode(raw.as_bytes()).is_err(), "{raw}");
    }
    for path in [
        "",
        ".",
        "/absolute",
        "a//b",
        "a/./b",
        "a/../b",
        "a\\b",
        "a\0b",
    ] {
        assert!(relative(path).is_err());
    }
}

// scripts/dev/placement-parity supplies both Python pins and the original
// archive locations. Producer edits change the set and receipt identities.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReaderPins {
    batch: u32,
    root: std::path::PathBuf,
    selection: String,
    set: String,
    receipt: String,
    receipt_bytes: usize,
    max_index_bytes: usize,
    views_sha256: BTreeMap<String, String>,
}

fn selection_map(variable: &str, sha256: &str) -> BTreeMap<String, String> {
    // Deserialize only the source hashes, skipping hundreds of MiB of records.
    #[derive(Deserialize)]
    struct Inputs {
        selection_sources_sha256: BTreeMap<String, String>,
    }
    let root = std::env::var_os(format!("CUTEAFD_GROUP_TEST_{variable}")).unwrap();
    let bytes = fs::read(Path::new(&root).join("INPUTS.json")).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        sha256,
        "{variable}"
    );
    serde_json::from_slice::<Inputs>(&bytes)
        .unwrap()
        .selection_sources_sha256
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Batch {
    batch: u32,
    all: String,
    v4: String,
    selection: String,
    views: usize,
    payload_bytes: usize,
    labels: usize,
    generic_labels: usize,
    dense_recipe_sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ArchiveSpec {
    schema: u32,
    revision: String,
    source_tree_sha256: String,
    toolchain_xxh128: String,
    batches: [Batch; 2],
    rebuilds: usize,
    changed_reads: usize,
}

fn spec() -> &'static ArchiveSpec {
    static SPEC: std::sync::OnceLock<ArchiveSpec> = std::sync::OnceLock::new();
    SPEC.get_or_init(|| {
        let spec: ArchiveSpec = serde_json::from_str(include_str!("../../../../../../../scripts/build/placement-parity-archives.json"))
        .unwrap();
        assert_eq!(spec.schema, 1);
        assert!(spec.batches[0].batch < spec.batches[1].batch);
        assert!(spec.changed_reads <= spec.rebuilds);
        for batch in &spec.batches {
            assert!(batch.generic_labels > 0 && batch.generic_labels < batch.labels);
            hex(&batch.dense_recipe_sha256, 64).unwrap();
        }
        spec
    })
}

fn archives() -> &'static [ReaderPins; 2] {
    static PINS: std::sync::OnceLock<[ReaderPins; 2]> = std::sync::OnceLock::new();
    PINS.get_or_init(|| {
        [0, 1].map(|index| {
            let archive = &spec().batches[index];
            let batch = archive.batch;
            let prefix = if index == 0 {
                String::new()
            } else {
                format!("B{batch}_")
            };
            let sources = json!({
                "all": selection_map(&format!("{prefix}ALL"), &archive.all),
                "v4": selection_map(&format!("{prefix}V4"), &archive.v4),
            });
            let selection = key("selection", sources).unwrap();
            assert_eq!(selection, archive.selection);
            let raw = std::env::var(format!("CUTEAFD_GROUP_TEST_B{batch}")).unwrap();
            let pins: ReaderPins = serde_json::from_str(&raw).unwrap();
            assert_eq!(pins.batch, batch);
            assert_eq!(pins.max_index_bytes, records::MAX_INDEX_BYTES);
            // read() also compares this selection with the sealed SET.json.
            assert_eq!(pins.selection, selection);
            pins
        })
    })
}

fn request<'a>(checkout: &'a Path, pins: &'a ReaderPins) -> Request<'a> {
    Request {
        checkout,
        set_xxh128: &pins.set,
        receipt_xxh128: &pins.receipt,
        revision: &spec().revision,
        source_tree_sha256: &spec().source_tree_sha256,
        selection_xxh128: &pins.selection,
        build_kind: "development",
        toolchain_xxh128: &spec().toolchain_xxh128,
    }
}

#[test]
#[ignore = "requires both Python archive reader pins and matching producer checkout"]
fn archived_both_views() {
    let checkout = std::env::var_os("CUTEAFD_GROUP_TEST_CHECKOUT").unwrap();
    let [first, second] = archives();
    assert_ne!(first.set, second.set);
    assert_ne!(first.receipt, second.receipt);
    for (pins, other) in [(first, second), (second, first)] {
        check_views(Path::new(&checkout), pins, other);
    }
    check_activated_views(Path::new(&checkout), first, second);
}

#[test]
fn activation_rejects_pending_missing_and_crossed_pins() {
    let temp = tempfile::tempdir().unwrap();
    let store = temp.path().join("placement-sets");
    let releases = store.join("releases");
    fs::create_dir_all(&releases).unwrap();
    let [first, second] = &spec().batches;
    let view = store
        .join("sets")
        .join(digest(first.all.as_bytes()))
        .join("all");
    let raw = canonical(json!({"schema":1, "set":digest(second.all.as_bytes())})).unwrap();
    let token = digest(&raw);
    let path = releases.join(&token);
    let read = |pin| activated_with(&view, "all", pin, || panic!("unvalidated checkout"));
    assert!(
        activated(&temp.path().join("placement-inputs/current"), "all")
            .unwrap()
            .is_none()
    );
    assert_eq!(
        activated(&view, "v4").unwrap_err().to_string(),
        "wrong grouped placement view"
    );
    assert!(
        read(None).is_err(),
        "missing ACTIVE accepted for a grouped path"
    );
    assert!(read(Some(token.clone().into())).is_err(), "missing release");
    fs::write(&path, &raw).unwrap();
    for phase in ["prepare", "commit"] {
        fs::write(
            store.join("ACTIVE.json"),
            canonical(json!({
                "schema":1, "phase":phase, "release":token
            }))
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            read(None).unwrap_err().to_string(),
            "placement switch incomplete"
        );
        assert_eq!(
            read(Some(token.clone().into())).unwrap_err().to_string(),
            "crossed grouped placement"
        );
    }
    fs::write(&path, b"{}").unwrap();
    assert_eq!(
        read(Some(token.into())).unwrap_err().to_string(),
        "placement release changed"
    );
}

fn check_activated_views(checkout: &Path, pins: &ReaderPins, other: &ReaderPins) {
    // Mirror the real Python-built archive under a private root so installing
    // test transaction records cannot modify the supplied store.
    let temp = tempfile::tempdir().unwrap();
    let store = temp.path().join("placement-sets");
    let sets = store.join("sets");
    let releases = store.join("releases");
    fs::create_dir_all(&sets).unwrap();
    fs::create_dir(&releases).unwrap();
    for dir in [
        "placement-groups".to_owned(),
        format!("placement-sets/sets/{}", pins.set),
    ] {
        assert!(
            std::process::Command::new("cp")
                .args(["-al", "--"])
                .arg(pins.root.join(&dir))
                .arg(temp.path().join(dir))
                .status()
                .unwrap()
                .success()
        );
    }

    let fork: Value = serde_json::from_slice(
        &fs::read(checkout.join("third_party/sparkinfer.lock.json")).unwrap(),
    )
    .unwrap();
    let source = || Ok((checkout.to_owned(), fork.clone()));
    let fingerprint = |kind| {
        json!({
            "sparkinfer_revision":fork["revision"], "source_tree_sha256":fork["source_tree_sha256"],
            "engine_sources_sha256":super::super::compiled_source_hashes(checkout, kind).unwrap(),
            "selection_sources_sha256":super::super::selection_source_hashes(checkout, kind).unwrap()
        })
    };
    let raw = canonical(json!({
        "schema":1, "set":pins.set, "receipt":pins.receipt, "selection":pins.selection,
        "toolchain":spec().toolchain_xxh128,
        "fingerprints":{"all":fingerprint("all"), "v4":fingerprint("v4")}
    }))
    .unwrap();
    let token = digest(&raw);
    fs::write(releases.join(&token), raw).unwrap();
    let state = store.join("ACTIVE.json");
    fs::write(
        &state,
        canonical(json!({"schema":1,"phase":"ready","release":token})).unwrap(),
    )
    .unwrap();
    let root = sets.join(&pins.set);
    let crossed = sets.join(&other.set).join("v4");
    assert_eq!(
        activated_with(&crossed, "v4", Some(token.clone().into()), source)
            .unwrap_err()
            .to_string(),
        "crossed grouped placement"
    );

    for (kind, pin) in [("all", None), ("v4", Some(token.clone().into()))] {
        if pin.is_some() {
            // The gate pinned this release before the next promotion started.
            fs::write(
                &state,
                canonical(json!({"schema":1,"phase":"prepare","release":other.receipt})).unwrap(),
            )
            .unwrap();
        }
        let files = activated_with(&root.join(kind), kind, pin, source)
            .unwrap()
            .unwrap();
        let hashes: BTreeMap<_, _> = files
            .into_iter()
            .map(|(name, data)| {
                (
                    format!("{kind}/{name}"),
                    format!("{:x}", Sha256::digest(&data)),
                )
            })
            .collect();
        let bytes = canonical(json!(hashes)).unwrap();
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            pins.views_sha256[kind]
        );
    }
}

fn check_views(checkout: &Path, pins: &ReaderPins, other: &ReaderPins) {
    let root = &pins.root;
    let expected = || request(checkout, pins);
    let snapshot = read(root, &expected()).unwrap();
    assert_eq!(snapshot.receipt_bytes, pins.receipt_bytes);
    // Match each complete path-to-SHA256 map against Python's archive digest.
    let inventories = ["all", "v4"].map(|view| {
        let prefix = format!("{view}/");
        let hashes: BTreeMap<_, _> = snapshot
            .files
            .iter()
            .filter(|(name, _)| name.starts_with(&prefix))
            .map(|(name, data)| (name, format!("{:x}", Sha256::digest(data))))
            .collect();
        let bytes = canonical(json!(hashes)).unwrap();
        (view.to_owned(), format!("{:x}", Sha256::digest(bytes)))
    });
    assert_eq!(BTreeMap::from(inventories), pins.views_sha256);
    // Two distinct sets can have identical selection sources.
    assert_ne!(pins.set, other.set);
    let wrong_selection = digest(pins.selection.as_bytes());
    for (mismatch, reason) in [
        (
            Request {
                selection_xxh128: &wrong_selection,
                ..expected()
            },
            "placement selection mismatch",
        ),
        (
            Request {
                receipt_xxh128: &other.receipt,
                ..expected()
            },
            "wrong SET.json seal",
        ),
    ] {
        let err = read(root, &mismatch)
            .err()
            .expect("accepted cross-batch pins");
        assert_eq!(err.root_cause().to_string(), reason);
    }
    assert!(snapshot.receipt_bytes > 0 && snapshot.receipt_bytes <= 7 * BUDGET / 10);
    let batch = spec()
        .batches
        .iter()
        .find(|b| b.batch == pins.batch)
        .unwrap();
    assert_eq!(snapshot.files.len(), batch.views);
    assert_eq!(
        snapshot.files.values().map(Vec::len).sum::<usize>(),
        batch.payload_bytes
    );
    assert!(snapshot.read("all/share/PROGRAMS.json").is_ok());
    assert!(snapshot.read("v4/pro-2-1048576/PROGRAMS.json").is_ok());
    assert!(snapshot.read("SET.json").is_err());
    let wrong = "f".repeat(32);
    for request in [
        Request {
            receipt_xxh128: &wrong,
            ..expected()
        },
        Request {
            selection_xxh128: &wrong,
            ..expected()
        },
        Request {
            toolchain_xxh128: &wrong,
            ..expected()
        },
        Request {
            build_kind: "release",
            ..expected()
        },
    ] {
        assert!(read(root, &request).is_err());
    }
}

#[test]
fn inventory_enforces_exact_tree_even_over_publication_budget() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let data = include_bytes!("../../../../../cuteafd-loader/src/plan/fixtures/ergo-sm120-exl3-grouped.json");
    let marker = canonical(json!({
        "schema":1,"required_features":[],"empty":["views/empty"],
        "files":{"views/manifest.json":[data.len(),digest(data)]}
    }))
    .unwrap();
    fs::write(root.join("SET.json"), &marker).unwrap();
    fs::create_dir_all(root.join("views/empty")).unwrap();
    let path = root.join("views/manifest.json");
    fs::write(&path, data).unwrap();
    let check = |mut budget| inventory(root, "SET.json", &digest(&marker), &mut budget);
    assert!(check(marker.len()).is_ok());
    assert!(check(BUDGET + 1).is_ok());
    fs::remove_dir(root.join("views/empty")).unwrap();
    assert!(check(BUDGET).is_err());
    fs::create_dir(root.join("views/empty")).unwrap();
    fs::write(root.join("unlisted"), data).unwrap();
    assert!(check(BUDGET).is_err());
    fs::remove_file(root.join("unlisted")).unwrap();
    let mut changed = data.to_vec();
    changed[0] ^= 1;
    fs::write(&path, changed).unwrap();
    assert!(check(BUDGET).is_err());
    fs::remove_file(&path).unwrap();
    assert!(check(BUDGET).is_err());
    std::os::unix::fs::symlink("../SET.json", &path).unwrap();
    assert!(check(BUDGET).is_err());
}

#[test]
#[ignore = "requires both Python archive reader pins"]
fn archived_compact_record_mutations() {
    for pins in archives() {
        check_record_mutations(&pins.root, &pins.set);
    }
}

fn check_record_mutations(root: &Path, set: &str) {
    hex(set, 32).unwrap();
    let header =
        decode(&fs::read(root.join("placement-sets/sets").join(set).join("SET.json")).unwrap())
            .unwrap();
    let groups: Groups = serde_json::from_value(header["groups"].clone()).unwrap();
    let id = &groups
        .iter()
        .find(|g| g[1] == "131072/programs/v4")
        .unwrap()[2];
    hex(id, 32).unwrap();
    let group = root.join("placement-groups/v4").join(id);
    let header = decode(&fs::read(group.join("GROUP.json")).unwrap()).unwrap();
    let job: Job = serde_json::from_value(header["job"].clone()).unwrap();
    let raw = fs::read(group.join("RECORDS.json")).unwrap();
    records::verify(&raw, &job).unwrap();
    let index = records::unpack(&raw).unwrap();
    for (pointer, change) in [
        ("/rows/0/8", json!(0)),
        ("/rows/0/8", json!(true)),
        ("/rows/0/0", json!([0, "../label"])),
        ("/rows/0/0/0", json!(1)),
        ("/rows/0/0/0", json!(false)),
        ("/schema", json!(2)),
        ("/rows/0/5", json!("f".repeat(32))),
        ("/rows/0/6", json!([])),
        ("/ir/0", json!("a".repeat(43))),
        ("/rows/0/3", json!(u64::MAX)),
        ("/symbols/0/0", json!(1)),
        ("/images/0/1/0/0", json!(u64::MAX)),
        ("/paths/0/0", json!(1)),
        ("/reads/0", json!([0, 0])),
    ] {
        let mut changed = index.clone();
        *changed.pointer_mut(pointer).unwrap() = change;
        assert!(
            records::verify_index(changed, &job).is_err(),
            "{pointer}"
        );
    }
}

#[test]
#[ignore = "requires both Python archive reader pins and matching producer checkout"]
fn archived_rejects_changed_generic_invocations_and_verifier() {
    let checkout = std::env::var_os("CUTEAFD_GROUP_TEST_CHECKOUT").unwrap();
    for pins in archives() {
        check_producer_mutations(Path::new(&checkout), pins);
    }
}

fn check_producer_mutations(checkout: &Path, pins: &ReaderPins) {
    let copy = producer::copy_inputs(checkout);
    let check = || read(&pins.root, &request(copy.path(), pins));
    check().unwrap();
    let path = copy.path().join("scripts/build/placement-jobs.json");
    let original = fs::read(&path).unwrap();
    let jobs: Value = serde_json::from_slice(&original).unwrap();
    for (kind, name) in [("all", "programs"), ("v4", "131072"), ("v4", "1048576")] {
        for field in [1, 2] {
            let mut changed = jobs.clone();
            let entry = changed[kind]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|job| job[0] == name)
                .unwrap();
            if field == 1 {
                entry[1] = json!("changed-exporter.py");
            } else {
                entry[2].as_array_mut().unwrap().swap(0, 1);
            }
            fs::write(&path, serde_json::to_vec(&changed).unwrap()).unwrap();
            let err = check().err().expect("changed generic invocation accepted");
            assert_eq!(
                err.root_cause().to_string(),
                "wrong producer recipe",
                "{err:#}"
            );
        }
    }
    fs::write(path, original).unwrap();
    use std::io::Write;
    fs::OpenOptions::new()
        .append(true)
        .open(
            copy.path()
                .join("scripts/build/verify-sparkinfer-source.py"),
        )
        .unwrap()
        .write_all(b"\n")
        .unwrap();
    let err = check().err().expect("changed source verifier accepted");
    assert_eq!(err.root_cause().to_string(), "wrong placement assembler");
}
