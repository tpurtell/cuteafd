//! Non-executable byte fixtures laid out as `seal_link_receipt` installs a
//! bank. Nothing here is ever dlopen'd: `open_library` is exercised only on
//! substituted bytes, which are refused before loading.
use super::*;
use super::fixture::{bank_entry, bytes, install_bank, kit_document};
use crate::families::ling3::Ling3Config;
use crate::plan::experts::ling::{LingHome, LingLayerBankRecipe, ling_bank_recipe};
use serde_json::json;
use LingRoutedClass::{Once0, Post10};
use LingRoutedFormat::{Exl3K45Mul1, Fp8};
use LingRoutedRole::{Rtx, Spark};

fn cfg() -> Ling3Config {
    Ling3Config::from_hf(&serde_json::from_str(include_str!("../../../../../cuteafd-loader/src/families/ling3/fixtures/config.json")).unwrap()).unwrap()
}

struct Fixture {
    _root: tempfile::TempDir,
    manifest: PathBuf,
    ling: PathBuf,
    role: LingRoutedRole,
    recipe: LingLayerBankRecipe,
    kit: Value,
}

impl Fixture {
    /// Every bank `role` needs at `world`, installed and listed in its kit.
    fn new(format: LingRoutedFormat, role: LingRoutedRole, world: usize) -> Self {
        let cfg = cfg();
        let (local, remote): (Vec<_>, Vec<_>) = cfg.routed_layers().into_iter().partition(|l| l % 3 == 2);
        let (rtx, spark) = match role {
            Rtx => (LingHome { world, layers: &local }, LingHome { world: 3, layers: &remote }),
            Spark => (LingHome { world: 1, layers: &local }, LingHome { world, layers: &remote }),
        };
        let recipe = ling_bank_recipe(&cfg, format, rtx, spark).unwrap();
        let root = tempfile::tempdir().unwrap();
        let manifest = root.path().join("PROGRAMS.json");
        let ling = root.path().join(KIT_DIRECTORY);
        let (fork, tree) = pinned_fork().unwrap();
        let keys = recipe.ranks(role).iter().flat_map(|r| r.required().iter().copied()).collect::<BTreeSet<_>>();
        let banks = keys.into_iter().map(|key| bank_entry(key, &install_bank(&ling, key, &fork, &tree, &|_, _| None))).collect();
        let fixture = Self { kit: kit_document(role, &fork, &tree, banks), _root: root, manifest, ling, role, recipe };
        fixture.write_kit();
        fixture
    }

    fn write_kit(&self) {
        fixture::write_document(&self.manifest, self.role, self.kit.clone());
    }

    fn banks(&self, rank: usize) -> &LingRankBanks {
        &self.recipe.ranks(self.role)[rank]
    }

    fn open(&self, rank: usize) -> Result<LingKit> {
        LingKit::open(&self.manifest, self.role, self.banks(rank))
    }

    fn opens_every_rank(&self) -> bool {
        (0..self.recipe.ranks(self.role).len()).all(|rank| self.open(rank).is_ok())
    }

    fn key(&self, rank: usize) -> LingBankKey {
        self.banks(rank).required()[0]
    }

    fn dir(&self, key: LingBankKey) -> PathBuf {
        self.ling.join(key.artifact_directory())
    }

    fn entry(&mut self, key: LingBankKey) -> &mut Value {
        self.kit["banks"].as_array_mut().unwrap().iter_mut()
            .find(|b| b["directory"] == key.artifact_directory()).unwrap()
    }

    /// Republish the listed digest of `name` after editing it in place.
    fn relist(&mut self, key: LingBankKey, name: &str) {
        let sha = sha_file(&self.dir(key).join(name)).unwrap();
        self.entry(key)["files"][name] = json!(sha);
        self.write_kit();
    }
}

#[test]
fn every_role_format_and_world_opens_by_key_and_returns_authenticated_bytes() {
    for format in [Exl3K45Mul1, Fp8] {
        for (role, world) in [(Spark, 1), (Spark, 3), (Spark, 8), (Rtx, 1), (Rtx, 2)] {
            let fixture = Fixture::new(format, role, world);
            for (rank, banks) in fixture.recipe.ranks(role).iter().enumerate() {
                let kit = fixture.open(rank).unwrap();
                assert_eq!(kit.role(), role);
                assert_eq!(kit.digest(), canonical_sha256(&fixture.kit).unwrap());
                let (fork, tree) = pinned_fork().unwrap();
                assert_eq!((kit.fork_revision(), kit.source_tree_sha256()), (fork.as_str(), tree.as_str()));
                for &key in banks.required() {
                    let bank = kit.bank(key).unwrap();
                    assert_eq!(bank.key(), key);
                    assert_eq!(bank.directory(), fixture.dir(key));
                    assert_eq!(bank.native_words(), Identity::from_key(key).unwrap().native_words().unwrap());
                    assert_eq!(bank.geometry().activation(), match key.class() {
                        Once0 => cuteafd_core::FfnActivation::SiluFp32Once,
                        Post10 => cuteafd_core::FfnActivation::SiluPostClampFp32Product { limit: 10.0 },
                    });
                    let library = bank.read_verified(bank.library()).unwrap();
                    assert_eq!(library, fs::read(fixture.dir(key).join(bank.library())).unwrap());
                    assert!(bank.read_verified("unlisted.bin").is_err());
                    if format == Exl3K45Mul1 {
                        for name in [ROUTES_LIBRARY, ROUTES_MANIFEST, TRELLIS_LUT, "v41_exl3.json"] {
                            assert!(bank.files().contains_key(name));
                        }
                    }
                }
                // Keys this rank does not require were never authenticated.
                let other = LingBankKey::from_parts(role, format, if world == 1 { 2 } else { 1 },
                    if world == 1 { 640 } else { 1280 }, Once0).unwrap();
                assert!(kit.bank(other).is_err());
            }
        }
    }
}

#[test]
fn substituted_missing_or_unlisted_bytes_are_refused() {
    for format in [Exl3K45Mul1, Fp8] {
        let library = Identity::from_key(Fixture::new(format, Spark, 3).key(0)).unwrap().library();
        let mut substituted = vec![library, LINK_RECEIPT, LINK_RECORDS, LINK_CONTEXT];
        substituted.push(if format == Exl3K45Mul1 { "v41_exl3.json" } else { "ling-fp8-export.json" });
        if format == Exl3K45Mul1 { substituted.extend([ROUTES_LIBRARY, ROUTES_MANIFEST, TRELLIS_LUT]); }
        for name in substituted {
            let fixture = Fixture::new(format, Spark, 3);
            let key = fixture.key(0);
            fs::write(fixture.dir(key).join(name), b"substituted").unwrap();
            assert!(fixture.open(0).is_err(), "{name}");
            fs::remove_file(fixture.dir(key).join(name)).unwrap();
            assert!(fixture.open(0).is_err(), "missing {name}");
        }
        for extra in ["extra.bin", "routes/extra.so", "LING-LINK-RECEIPT/extra.json", ".hidden"] {
            let fixture = Fixture::new(format, Spark, 3);
            let path = fixture.dir(fixture.key(0)).join(extra);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, b"unlisted").unwrap();
            assert!(fixture.open(0).is_err(), "unlisted {extra}");
        }
        // A listed name replaced by a symlink to identical bytes is refused.
        let fixture = Fixture::new(format, Spark, 3);
        let dir = fixture.dir(fixture.key(0));
        fs::rename(dir.join(library), fixture.ling.join("moved.so")).unwrap();
        std::os::unix::fs::symlink(fixture.ling.join("moved.so"), dir.join(library)).unwrap();
        assert!(fixture.open(0).is_err());
    }
}

#[test]
fn substitution_after_open_is_refused_before_parse_or_dlopen() {
    for format in [Exl3K45Mul1, Fp8] {
        let fixture = Fixture::new(format, Rtx, 2);
        let kit = fixture.open(1).unwrap();
        let key = fixture.key(1);
        let bank = kit.bank(key).unwrap();
        let library = bank.library().to_owned();
        fs::write(fixture.dir(key).join(&library), b"substituted after open").unwrap();
        assert!(bank.read_verified(&library).is_err());
        // SAFETY: the digest check refuses these bytes before any dlopen.
        let error = unsafe { bank.open_library(&library) }.unwrap_err();
        assert!(format!("{error:#}").contains("SHA256"), "{error:#}");
        // SAFETY: refused by name before any file access.
        assert!(unsafe { bank.open_library(LINK_RECEIPT) }.is_err());
        assert!(unsafe { bank.open_library("unlisted.so") }.is_err());
    }
}

#[test]
fn missing_bank_wrong_fork_tree_role_or_schema_are_refused() {
    let mut fixture = Fixture::new(Exl3K45Mul1, Spark, 3);
    assert!(fixture.opens_every_rank());
    let key = fixture.key(2);
    fixture.kit["banks"].as_array_mut().unwrap().retain(|b| b["directory"] != key.artifact_directory());
    fixture.write_kit();
    assert!(fixture.open(2).is_err());

    for (field, bad) in [("fork_revision", json!("2".repeat(40))), ("source_tree_sha256", json!("3".repeat(64))),
        ("fork_revision", json!(null)), ("schema", json!("cuteafd.ling3-kit.v0")), ("role", json!("rtx")),
        ("extra", json!(true))] {
        let mut fixture = Fixture::new(Fp8, Spark, 2);
        fixture.kit[field] = bad;
        fixture.write_kit();
        assert!(!(0..2).any(|rank| fixture.open(rank).is_ok()), "{field}");
    }

    // A Spark kit never serves RTX ranks, and banks stay sorted and unique.
    let fixture = Fixture::new(Fp8, Spark, 2);
    assert!(LingKit::open(&fixture.manifest, Rtx, fixture.banks(0)).is_err());
    let mut fixture = Fixture::new(Fp8, Spark, 2);
    fixture.kit["banks"].as_array_mut().unwrap().reverse();
    fixture.write_kit();
    assert!(fixture.open(0).is_err());
    let mut fixture = Fixture::new(Fp8, Spark, 2);
    let first = fixture.kit["banks"][0].clone();
    fixture.kit["banks"].as_array_mut().unwrap().insert(0, first);
    fixture.write_kit();
    assert!(fixture.open(0).is_err());
    let mut fixture = Fixture::new(Fp8, Spark, 2);
    fixture.kit["banks"][0]["unknown"] = json!(1);
    fixture.write_kit();
    assert!(fixture.open(0).is_err());
}

#[test]
fn class_aliases_wrong_widths_and_identity_drift_are_refused() {
    for format in [Exl3K45Mul1, Fp8] {
        let fixture = Fixture::new(format, Spark, 3);
        let key = fixture.key(0);
        let alias_class = if key.class() == Once0 { Post10 } else { Once0 };
        let alias = LingBankKey::from_parts(key.role(), key.format(), key.world(), key.width(), alias_class).unwrap();
        let alias_identity = serde_json::to_value(Identity::from_key(alias).unwrap()).unwrap();
        let alias_words = json!(Identity::from_key(alias).unwrap().native_words().unwrap());
        let edits: Vec<(&str, Box<dyn Fn(&mut Value)>)> = vec![
            ("key class only", Box::new(move |e: &mut Value| e["key"]["activation_class"] = json!(alias_class.tag()))),
            ("key+directory alias", Box::new(move |e: &mut Value| {
                e["key"]["activation_class"] = json!(alias_class.tag());
                e["directory"] = json!(alias.artifact_directory());
            })),
            ("identity alias", { let v = alias_identity.clone(); Box::new(move |e: &mut Value| e["identity"] = v.clone()) }),
            ("native word alias", { let v = alias_words.clone(); Box::new(move |e: &mut Value| e["native_words"] = v.clone()) }),
            ("wrong width", Box::new(|e: &mut Value| e["key"]["width"] = json!(640))),
            ("identity width", Box::new(|e: &mut Value| e["identity"]["width"] = json!(640))),
            ("identity limit omitted", Box::new(|e: &mut Value| { e["identity"].as_object_mut().unwrap().remove("limit_bits"); })),
            ("identity limit string", Box::new(|e: &mut Value| e["identity"]["limit_bits"] = json!("0"))),
            ("identity world", Box::new(|e: &mut Value| e["identity"]["world"] = json!(4))),
            ("rtx world 3", Box::new(|e: &mut Value| e["key"]["role"] = json!("rtx"))),
            ("legacy class", Box::new(|e: &mut Value| e["key"]["activation_class"] = json!("silu_bf16_product"))),
            ("directory without m80", Box::new(move |e: &mut Value| e["directory"] = json!(key.directory() + "/m64"))),
            ("extra listed file", Box::new(|e: &mut Value| e["files"]["extra.bin"] = json!("0".repeat(64)))),
            ("dropped listed file", Box::new(|e: &mut Value| { e["files"].as_object_mut().unwrap().remove(LINK_CONTEXT); })),
            ("uppercase digest", Box::new(|e: &mut Value| {
                let files = e["files"].as_object_mut().unwrap();
                let first = files.values_mut().next().unwrap();
                *first = json!(first.as_str().unwrap().to_uppercase());
            })),
        ];
        for (label, edit) in edits {
            let mut fixture = Fixture::new(format, Spark, 3);
            edit(fixture.entry(key));
            fixture.write_kit();
            assert!(fixture.open(0).is_err(), "{label}");
        }
    }
}

#[test]
fn linked_receipt_must_bind_the_same_class_fork_files_and_records() {
    let receipt_edits: Vec<(&str, Box<dyn Fn(&mut Value)>)> = vec![
        ("schema", Box::new(|r: &mut Value| r["schema"] = json!("cuteafd.ling3-decode-class.v1"))),
        ("fork", Box::new(|r: &mut Value| r["fork_revision"] = json!("2".repeat(40)))),
        ("tree", Box::new(|r: &mut Value| r["source_tree_sha256"] = json!("3".repeat(64)))),
        ("class", Box::new(|r: &mut Value| r["identity"]["activation_class"] = json!("post10-v1"))),
        ("native words", Box::new(|r: &mut Value| r["native_words"][2] = json!(2))),
        ("installed file", Box::new(|r: &mut Value| r["files"]["libcuteafd_exl3.so"] = json!("0".repeat(64)))),
        ("extra installed", Box::new(|r: &mut Value| r["files"]["extra.bin"] = json!("0".repeat(64)))),
        ("context", Box::new(|r: &mut Value| r["context_sha256"] = json!("0".repeat(64)))),
        ("records", Box::new(|r: &mut Value| r["records_sha256"] = json!("0".repeat(64)))),
        ("objects", Box::new(|r: &mut Value| { r["objects"].as_array_mut().unwrap().pop(); })),
        ("raw object", Box::new(|r: &mut Value| r["raw_files"]["v41_exl3_core.o"] = json!("0".repeat(64)))),
        ("raw header", Box::new(|r: &mut Value| r["raw_files"]["v41_exl3_core.h"] = json!("0".repeat(64)))),
    ];
    for (label, edit) in receipt_edits {
        let mut fixture = Fixture::new(Exl3K45Mul1, Spark, 3);
        let key = fixture.banks(0).required().iter().copied().find(|k| k.class() == Once0).unwrap();
        let path = fixture.dir(key).join(LINK_RECEIPT);
        let mut receipt: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        edit(&mut receipt);
        fs::write(&path, bytes(&receipt)).unwrap();
        fixture.relist(key, LINK_RECEIPT);
        assert!(fixture.open(0).is_err(), "{label}");
    }
    let record_edits: Vec<(&str, Box<dyn Fn(&mut Value)>)> = vec![
        ("compile key", Box::new(|r: &mut Value| r["raw/v41_exl3_core.o"]["compile_key"] = json!("0".repeat(64)))),
        ("compile inputs", Box::new(|r: &mut Value| r["raw/v41_exl3_core.o"]["compile_inputs"]["target"] = json!([12, 0]))),
        ("float input", Box::new(|r: &mut Value| r["raw/v41_exl3_core.o"]["compile_inputs"]["x"] = json!(1.5))),
        ("object", Box::new(|r: &mut Value| r["raw/v41_exl3_sum.o"]["object_sha256"] = json!("0".repeat(64)))),
        ("images", Box::new(|r: &mut Value| r["raw/v41_exl3_sum.o"]["cubin_sha256"] = json!([]))),
        ("abi", Box::new(|r: &mut Value| r["raw/v41_exl3_sum.o"]["abi_sha256"] = json!("0".repeat(64)))),
        ("core omitted", Box::new(|r: &mut Value| { r.as_object_mut().unwrap().remove("raw/v41_exl3_core.o"); })),
    ];
    for (label, edit) in record_edits {
        let mut fixture = Fixture::new(Exl3K45Mul1, Spark, 3);
        let key = fixture.key(0);
        let path = fixture.dir(key).join(LINK_RECORDS);
        let mut records: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        edit(&mut records);
        fs::write(&path, bytes(&records)).unwrap();
        // Keep the receipt's record digest consistent so only the record check can refuse.
        let receipt_path = fixture.dir(key).join(LINK_RECEIPT);
        let mut receipt: Value = serde_json::from_slice(&fs::read(&receipt_path).unwrap()).unwrap();
        receipt["records_sha256"] = json!(digest(&bytes(&records)));
        fs::write(&receipt_path, bytes(&receipt)).unwrap();
        fixture.relist(key, LINK_RECORDS);
        fixture.relist(key, LINK_RECEIPT);
        assert!(fixture.open(0).is_err(), "{label}");
    }
}

#[test]
fn canonical_digest_matches_python_for_reordered_nested_objects() {
    // hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    let expected = "a647928e6dce4cf91c64e673eb75c48789b907cf4a1acb41c4b52d259cca1f30";
    let mut data = json!({"z": [{"β": "\x7f🐉", "a": 1}, "a"], "a": {"z": true, "A": "é\n"}});
    let reordered = json!({"a": {"A": "é\n", "z": true}, "z": [{"a": 1, "β": "\x7f🐉"}, "a"]});
    assert_eq!(canonical_sha256(&data).unwrap(), expected);
    assert_eq!(canonical_sha256(&reordered).unwrap(), expected);
    data["z"].as_array_mut().unwrap().reverse();
    assert_ne!(canonical_sha256(&data).unwrap(), expected);
    assert!(canonical_sha256(&json!({"a": [1, {"b": 0.5}]})).is_err());
}

/// The golden kit both the Rust reader and the Python publisher's
/// `kit_document` must hash identically (scripts/tests/test_ling3_decode_package.py).
const GOLDEN_KIT_SHA256: &str = "0e0d8aac6af81f7403d76c80545e68b7baf2eb7b1c98a5d716fb7861c48b106c";

#[test]
fn golden_kit_digest_is_independent_of_writer_key_order() {
    let banks = [Once0, Post10].map(|class| {
        let key = LingBankKey::from_parts(Rtx, Fp8, 1, 1280, class).unwrap();
        let files = Identity::from_key(key).unwrap().files().into_iter()
            .map(|name| (name.to_string(), digest(name.as_bytes()))).collect::<BTreeMap<_, _>>();
        bank_entry(key, &files)
    });
    let kit = kit_document(Rtx, &"1".repeat(40), &"2".repeat(64), banks.to_vec());
    let reordered: Value = {
        let mut map = serde_json::Map::new();
        for (k, v) in kit.as_object().unwrap().iter().rev() { map.insert(k.clone(), v.clone()); }
        Value::Object(map)
    };
    assert_eq!(serde_json::to_string(&kit).unwrap().len(), serde_json::to_string(&reordered).unwrap().len());
    assert_ne!(serde_json::to_string(&kit).unwrap(), serde_json::to_string(&reordered).unwrap());
    assert_eq!(canonical_sha256(&kit).unwrap(), canonical_sha256(&reordered).unwrap());
    assert_eq!(canonical_sha256(&kit).unwrap(), GOLDEN_KIT_SHA256, "{}", serde_json::to_string(&kit).unwrap());
}

#[test]
fn spark_union_resolves_every_rank_and_activation_class() {
    use cuteafd_loader_placement::plan::experts_core::{SparkPackageRecipe, spark_package_recipe};
    use crate::plan::families::ling3::{PACKAGE_EXL3, PACKAGE_FP8};
    let root = tempfile::tempdir().unwrap();
    let manifest = root.path().join("PROGRAMS.json");
    let cfg = cfg();
    let layers = cfg.routed_layers();
    let mut keys = BTreeSet::new();
    let mut recipes = Vec::new();
    for world in [2, 3, 4, 6] {
        let recipe = ling_bank_recipe(&cfg, Exl3K45Mul1, LingHome { world: 0, layers: &[] },
            LingHome { world, layers: &layers }).unwrap();
        let ranks = recipe.ranks(Spark);
        let widest = ranks.iter().flat_map(|r| r.required()).map(|key| key.width()).max().unwrap();
        assert_eq!(spark_package_recipe(PACKAGE_EXL3, 1280, world), Ok(SparkPackageRecipe::LingBanks { widest }));
        assert_eq!(spark_package_recipe(PACKAGE_FP8, 1280, world), Ok(SparkPackageRecipe::LingBanks { widest }));
        for rank in ranks { keys.extend(rank.required()); }
        recipes.push(recipe);
    }
    assert_eq!(keys.len(), 14);
    fixture::write_role_kit(&manifest, Spark, &keys, &|_, _| None);
    for recipe in recipes {
        for rank in recipe.ranks(Spark) {
            let kit = LingKit::open(&manifest, Spark, rank).unwrap();
            for &key in rank.required() { assert_eq!(kit.bank(key).unwrap().key(), key); }
        }
    }
    assert!(spark_package_recipe("ling3:unknown", 1280, 4).is_err());
    assert!(spark_package_recipe(PACKAGE_EXL3, 512, 4).is_err());
    assert!(spark_package_recipe(PACKAGE_FP8, 512, 4).is_err());
    assert!(spark_package_recipe(PACKAGE_EXL3, 1280, 9).is_err());
    assert!(spark_package_recipe(PACKAGE_FP8, 1280, 9).is_err());
    fs::write(&manifest, bytes(&json!({"schema": 1, "programs": []}))).unwrap();
    assert!(LingKit::open(&manifest, Spark, &Fixture::new(Exl3K45Mul1, Spark, 2).recipe.ranks(Spark)[0]).is_err());
}

#[test]
fn spark_class_programs_are_authenticated_and_ordered_by_capacity() -> Result<()> {
    let mut f = Fixture::new(Exl3K45Mul1, Spark, 4);
    let key = f.key(0);
    let (fork, tree) = pinned_fork()?;
    let mut entries = f.kit["banks"].as_array().unwrap().clone();
    {
        let capacity = SPARK_PREFILL_CAPACITY;
        let identity = Identity::program(key, capacity)?;
        let files = fixture::install_program(&f.ling, key, identity.clone(), &fork, &tree, &|_, _| None);
        entries.push(fixture::program_entry(key, identity, &files));
    }
    f.kit = kit_document(Spark, &fork, &tree, entries.clone());
    f.write_kit();
    let kit = f.open(0)?;
    assert_eq!(kit.bank(key)?.capacity(), 80);
    let programs = kit.programs(key)?;
    assert_eq!(programs.keys().copied().collect::<Vec<_>>(), [80, 2752]);
    for (&capacity, program) in programs {
        assert!(program.directory().ends_with(format!("m{capacity}")));
        assert_eq!(&program.native_words()[6..], &[u32::from(capacity == 80), capacity]);
    }
    let mut missing = entries.clone();
    missing.retain(|entry| entry["directory"] != key.artifact_directory());
    let mut duplicate = entries.clone();
    duplicate.push(entries.last().unwrap().clone());
    let mut alias = entries.clone();
    alias.last_mut().unwrap()["identity"]["capacity"] = json!(80);
    for invalid in [missing, duplicate, alias] {
        fixture::write_document(&f.manifest, Spark, kit_document(Spark, &fork, &tree, invalid));
        assert!(f.open(0).is_err());
    }
    f.write_kit();
    fs::write(programs[&2752].directory().join(TRELLIS_LUT), b"substituted")?;
    assert!(f.open(0).is_err());
    Ok(())
}
