//! Test-support writer for installed Ling role kits: bank directories laid
//! out as `seal_link_receipt` installs them, with linked receipts and kernel
//! records, plus the kit document the Python publisher emits. Placeholder
//! files are non-executable bytes; nothing written here can be dlopen'd.
use super::*;
use serde_json::json;

/// Optional bytes for one bank file; `None` writes a tagged placeholder.
pub type Content<'a> = &'a dyn Fn(LingBankKey, &str) -> Option<Vec<u8>>;

/// Install every bank in `keys` beside `manifest` (a `PROGRAMS.json` path)
/// and publish `role`'s kit listing them, pinned to the locked SparkInfer.
pub fn write_role_kit(manifest: &Path, role: LingRoutedRole, keys: &BTreeSet<LingBankKey>, content: Content) {
    let ling = manifest.parent().expect("manifest directory").join(KIT_DIRECTORY);
    let (fork, tree) = pinned_fork().unwrap();
    let banks = keys.iter().map(|&key| bank_entry(key, &install_bank(&ling, key, &fork, &tree, content))).collect();
    write_document(manifest, role, kit_document(role, &fork, &tree, banks));
}

/// [`write_role_kit`] for Spark EXL3 banks holding both programs; `content` also takes the capacity.
pub fn write_spark_programs(manifest: &Path, keys: &BTreeSet<LingBankKey>,
    content: &dyn Fn(LingBankKey, u32, &str) -> Option<Vec<u8>>) {
    let ling = manifest.parent().expect("manifest directory").join(KIT_DIRECTORY);
    let (fork, tree) = pinned_fork().unwrap();
    let mut banks = Vec::new();
    for &key in keys {
        for identity in [Identity::from_key(key).unwrap(), Identity::program(key, SPARK_PREFILL_CAPACITY).unwrap()] {
            let files = install_program(&ling, key, identity.clone(), &fork, &tree,
                &|key, name| content(key, identity.capacity, name));
            banks.push(program_entry(key, identity, &files));
        }
    }
    write_document(manifest, LingRoutedRole::Spark, kit_document(LingRoutedRole::Spark, &fork, &tree, banks));
}

pub(super) fn write_document(manifest: &Path, role: LingRoutedRole, kit: Value) {
    let path = LingKit::path(manifest, role).unwrap();
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let document = match role {
        LingRoutedRole::Spark => json!({"schema": 1, "programs": [], "ling3_spark": kit}),
        LingRoutedRole::Rtx => kit,
    };
    fs::write(path, bytes(&document)).unwrap();
}

pub(super) fn bytes(value: &Value) -> Vec<u8> {
    serde_json::to_vec_pretty(value).unwrap()
}

/// Install one bank directory exactly as `seal_link_receipt` leaves it and
/// return its full files table. `content` may supply a file's bytes (for
/// example a parseable export manifest); others get a tagged placeholder.
pub(super) fn install_bank(ling: &Path, key: LingBankKey, fork: &str, tree: &str, content: Content) -> BTreeMap<String, String> {
    install_program(ling, key, Identity::from_key(key).unwrap(), fork, tree, content)
}

pub(super) fn install_program(ling: &Path, key: LingBankKey, identity: Identity, fork: &str, tree: &str,
    content: Content) -> BTreeMap<String, String> {
    let tag = identity.directory(key);
    let dir = ling.join(&tag);
    let mut installed = BTreeMap::new();
    for name in identity.files() {
        if name.starts_with("LING-LINK-RECEIPT/") { continue; }
        let path = dir.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let content = content(key, name).unwrap_or_else(|| format!("{name} fixture for {tag}").into_bytes());
        fs::write(&path, &content).unwrap();
        installed.insert(name.to_string(), digest(&content));
    }
    let mut raw_files = BTreeMap::new();
    let mut records = serde_json::Map::new();
    let mut objects: Vec<String> = identity.core_objects().iter().map(|o| o.to_string()).collect();
    if identity.exl3() { objects.extend(["routes/small_prefix.cubin".into(), "routes/sort.cubin".into()]); }
    for object in &objects {
        let object_sha = digest(format!("{object} object {tag}").as_bytes());
        raw_files.insert(object.clone(), object_sha.clone());
        let abi = object.strip_suffix(".o").map(|stem| {
            let sha = digest(format!("{stem}.h header {tag}").as_bytes());
            raw_files.insert(format!("{stem}.h"), sha.clone());
            sha
        });
        let inputs = json!({"ir_sha256": digest(object.as_bytes()), "target": identity.compute,
            "toolchain": {"torch": "2.9", "nvidia-cutlass-dsl": "4.3"}, "environment": {"Z": "1", "A": "é"},
            "abi_sha256": abi, "build_kind": "aot", "job_global_inputs": {"sms": 48, "args": ["--world", "3"]}});
        records.insert(format!("raw/{object}"), json!({"object_sha256": object_sha,
            "cubin_sha256": [digest(format!("{object} image").as_bytes())], "abi_sha256": abi,
            "ir_sha256": digest(object.as_bytes()), "compile_inputs": inputs,
            "compile_key": canonical_sha256(&inputs).unwrap()}));
    }
    let records = Value::Object(records);
    let context = json!({"exporter": "ling3_decode_package.py", "cuda_initialized": false});
    let receipt_dir = dir.join("LING-LINK-RECEIPT");
    fs::create_dir_all(&receipt_dir).unwrap();
    fs::write(receipt_dir.join("LING-PROGRAMS.json"), bytes(&records)).unwrap();
    fs::write(receipt_dir.join("LING-CONTEXT.json"), bytes(&context)).unwrap();
    let mut object_keys = records.as_object().unwrap().keys().cloned().collect::<Vec<_>>();
    object_keys.sort();
    let receipt = json!({"schema": LINKED_CAPTURE_SCHEMA, "identity": identity, "fork_revision": fork,
        "source_tree_sha256": tree, "native_words": identity.native_words().unwrap(),
        "native_execution_verified": false, "files": installed, "raw_files": raw_files,
        "context_sha256": digest(&bytes(&context)), "records_sha256": digest(&bytes(&records)),
        "link_commands": [["ld", "-shared"]], "objects": object_keys});
    fs::write(receipt_dir.join("LING-LINKED-CLASS.json"), bytes(&receipt)).unwrap();
    walk(&dir).unwrap().into_iter().map(|name| {
        let sha = sha_file(&dir.join(&name)).unwrap();
        (name, sha)
    }).collect()
}

/// One kit bank entry, as the Python publisher emits it.
pub(super) fn bank_entry(key: LingBankKey, files: &BTreeMap<String, String>) -> Value {
    program_entry(key, Identity::from_key(key).unwrap(), files)
}

pub(super) fn program_entry(key: LingBankKey, identity: Identity, files: &BTreeMap<String, String>) -> Value {
    json!({"key": {"format": key.format().tag(), "role": key.role().tag(), "world": key.world(),
            "width": key.width(), "activation_class": key.class().tag()},
        "directory": identity.directory(key), "identity": identity,
        "native_words": identity.native_words().unwrap(), "files": files})
}

pub(super) fn kit_document(role: LingRoutedRole, fork: &str, tree: &str, mut banks: Vec<Value>) -> Value {
    banks.sort_by(|a, b| a["directory"].as_str().cmp(&b["directory"].as_str()));
    json!({"schema": KIT_SCHEMA, "role": role.tag(), "fork_revision": fork,
        "source_tree_sha256": tree, "banks": banks})
}
