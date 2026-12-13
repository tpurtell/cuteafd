//! Ling routed-expert class banks under `ling3/<bank directory>`.
//! The Spark union indexes every packaged world in `PROGRAMS.json`'s
//! `ling3_spark` field. The RTX kit lives in `ling3/rtx/kit.json`.
//!
//! Banks are keyed by (fork revision, source tree, role, [`LingBankKey`]) and
//! never by rank: a rank's [`LingRankBanks`] selects the keys it needs. Each
//! bank carries its identity, native class words and the SHA-256 of every
//! installed file: main DSO, route DSO, route JSON, trellis LUT, export
//! manifest and the linked-capture receipt with its kernel records (which in
//! turn bind every object, cubin and ABI header the DSOs were linked from).
//! Callers consume only bytes returned by [`LingBank::read_verified`] or images
//! loaded by [`LingBank::open_library`]; nothing is reopened by path after
//! authentication. This certifies content and class identity, not arithmetic.
use super::routed::{LingBankKey, LingRoutedClass, LingRoutedFormat, LingRoutedRole};
use crate::plan::experts::LingRankBanks;
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::{BTreeMap, BTreeSet}, fs, io, path::{Path, PathBuf}};

pub const SPARK_PREFILL_CAPACITY: u32 = 2752;
pub const KIT_SCHEMA: &str = "cuteafd.ling3-kit.v1";
pub const LINKED_CAPTURE_SCHEMA: &str = "cuteafd.ling3-linked-capture.v1";
/// Directory beside `PROGRAMS.json` holding role kits and banks.
pub const KIT_DIRECTORY: &str = "ling3";
pub const LINK_RECEIPT: &str = "LING-LINK-RECEIPT/LING-LINKED-CLASS.json";
pub const LINK_CONTEXT: &str = "LING-LINK-RECEIPT/LING-CONTEXT.json";
pub const LINK_RECORDS: &str = "LING-LINK-RECEIPT/LING-PROGRAMS.json";
pub const ROUTES_LIBRARY: &str = "routes/libv41_exl3_routes.so";
pub const ROUTES_MANIFEST: &str = "routes/v41_exl3_routes.json";
pub const TRELLIS_LUT: &str = "trellis_lut.bin";

/// The class identity a bank's linked-capture receipt and kit entry repeat.
/// Field names and order match `LingDecodeIdentity.identity()` in
/// `python/tools/aot/ling3_decode_package.py`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct Identity {
    format: String, role: String, world: usize, width: usize,
    activation_class: String, capacity: u32, compute: [u32; 2],
    input: String, projection: String, activation: String,
    limit_bits: Option<u32>,
    policy: String,
}

impl Identity {
    pub(crate) fn from_key(key: LingBankKey) -> Result<Self> {
        let key = LingBankKey::from_parts(key.role(), key.format(), key.world(), key.width(), key.class())?;
        let once = key.class() == LingRoutedClass::Once0;
        let exl3 = key.format() == LingRoutedFormat::Exl3K45Mul1;
        let spark = key.role() == LingRoutedRole::Spark;
        Ok(Self {
            format: key.format().tag().into(),
            role: key.role().tag().into(),
            world: key.world(), width: key.width(), activation_class: key.class().tag().into(),
            capacity: if exl3 { 80 } else { 64 },
            compute: [12, u32::from(spark)],
            input: if !exl3 && spark { "wire" } else { "bf16" }.into(),
            projection: "bf16".into(),
            activation: match (exl3, once) {
                (true, true) => "silu", (true, false) => "silu_post_clamp",
                (false, true) => "silu_fp32_once", (false, false) => "silu_post_clamp_fp32_product",
            }.into(),
            limit_bits: if once && exl3 { None } else { Some(if once { 0 } else { 0x41200000 }) },
            policy: "ling-fixed64-v1".into(),
        })
    }

    fn program(key: LingBankKey, capacity: u32) -> Result<Self> {
        let mut identity = Self::from_key(key)?;
        if capacity != identity.capacity {
            ensure!(identity.exl3() && key.role() == LingRoutedRole::Spark
                && capacity == SPARK_PREFILL_CAPACITY, "unsupported Ling program m{capacity} for {key:?}");
            identity.capacity = capacity;
            identity.policy = "ling-prefill-v1".into();
        }
        Ok(identity)
    }

    fn directory(&self, key: LingBankKey) -> String {
        if self.exl3() { format!("{}/m{}", key.directory(), self.capacity) } else { key.directory() }
    }

    fn exl3(&self) -> bool { self.format == "exl3-k45-mul1" }

    fn library(&self) -> &'static str {
        if self.exl3() { "libcuteafd_exl3.so" } else { "libcuteafd_fp8moe.so" }
    }

    /// The static class words the bank's main DSO must report: the EXL3
    /// additive class query, or the FP8 ABI7 info words.
    pub(crate) fn native_words(&self) -> Result<Vec<u32>> {
        let once = self.activation_class == "once0-v1";
        if self.exl3() {
            ensure!(self.limit_bits == if once { None } else { Some(0x41200000) },
                "Ling EXL3 absent/limit contract mismatch");
            Ok(vec![1, 1, if once { 1 } else { 2 }, u32::from(!once),
                self.limit_bits.unwrap_or(0), self.width as u32, u32::from(self.capacity == 80), self.capacity])
        } else {
            let limit = self.limit_bits.context("Ling FP8 requires explicit limit bits")?;
            ensure!(limit == if once { 0 } else { 0x41200000 }, "Ling FP8 class limit mismatch");
            let mut words = vec![7 | 1 << 8 | (if once { 6 } else { 2 }) << 16 | 1 << 24,
                4096, self.width as u32, 512, 8, 1280, self.world as u32,
                if self.input == "wire" { 7 } else { 1 }, limit,
                1, 64];
            words.extend([0; 7]);
            words.extend([0x3f800000, 0]);
            Ok(words)
        }
    }

    /// Every file an installed bank directory holds, exactly.
    fn files(&self) -> BTreeSet<&'static str> {
        let mut files = BTreeSet::from([self.library(), LINK_RECEIPT, LINK_CONTEXT, LINK_RECORDS]);
        if self.exl3() {
            files.extend(["v41_exl3.json", ROUTES_LIBRARY, ROUTES_MANIFEST, TRELLIS_LUT]);
        } else {
            files.insert("ling-fp8-export.json");
        }
        files
    }

    /// Kernel objects the linked main DSO must have been built from.
    fn core_objects(&self) -> &'static [&'static str] {
        if self.exl3() { &["v41_exl3_core.o", "v41_exl3_sum.o"] } else { &["fp8moe_ling3_decode.o"] }
    }
}

fn digest(bytes: &[u8]) -> String { format!("{:x}", Sha256::digest(bytes)) }

fn hex(value: &str, len: usize) -> bool {
    value.len() == len && value.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// SHA-256 of Python `json.dumps(value, sort_keys=True, separators=(",", ":"),
/// ensure_ascii=True)`. The workspace enables serde_json `preserve_order`, so
/// object keys are sorted recursively (array order kept) rather than hashing
/// insertion order. Floats are refused: their text differs between the two.
pub fn canonical_sha256(value: &Value) -> Result<String> {
    use std::fmt::Write;
    fn integral(value: &Value) -> bool {
        match value {
            Value::Number(n) => n.is_i64() || n.is_u64(),
            Value::Array(items) => items.iter().all(integral),
            Value::Object(map) => map.values().all(integral),
            _ => true,
        }
    }
    ensure!(integral(value), "canonical JSON digest refuses floating-point numbers");
    let mut sorted = value.clone();
    sorted.sort_all_objects();
    let json = serde_json::to_string(&sorted)?;
    let mut ascii = String::with_capacity(json.len());
    for unit in json.encode_utf16() {
        if unit >= 0x7f {
            write!(ascii, "\\u{unit:04x}")?;
        } else {
            ascii.push(unit as u8 as char);
        }
    }
    Ok(digest(ascii.as_bytes()))
}

/// The pinned SparkInfer (revision, source tree) every bank must be built from.
fn pinned_fork() -> Result<(String, String)> {
    let lock: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"), "/../../../third_party/sparkinfer.lock.json")))?;
    let revision = lock["revision"].as_str().context("lock revision")?;
    let tree = lock["source_tree_sha256"].as_str().context("lock source tree")?;
    ensure!(hex(revision, 40) && hex(tree, 64), "malformed SparkInfer lock");
    Ok((revision.into(), tree.into()))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct KitDocument {
    schema: String,
    role: String,
    fork_revision: String,
    source_tree_sha256: String,
    banks: Vec<BankDocument>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BankDocument {
    key: KeyDocument,
    directory: String,
    identity: Value,
    native_words: Vec<u32>,
    files: BTreeMap<String, String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct KeyDocument {
    format: String,
    role: String,
    world: usize,
    width: usize,
    activation_class: String,
}

/// The fields of `seal_link_receipt`'s envelope this reader binds.
#[derive(Deserialize)]
struct LinkedReceipt {
    schema: String,
    identity: Value,
    fork_revision: String,
    source_tree_sha256: String,
    native_words: Vec<u32>,
    files: BTreeMap<String, String>,
    raw_files: BTreeMap<String, String>,
    context_sha256: String,
    records_sha256: String,
    objects: Vec<String>,
}

/// One authenticated program of an installed class bank.
#[derive(Debug)]
pub struct LingBank {
    key: LingBankKey,
    capacity: u32,
    directory: PathBuf,
    files: BTreeMap<String, String>,
    library: &'static str,
    native_words: Vec<u32>,
}

impl LingBank {
    pub fn key(&self) -> LingBankKey { self.key }

    pub fn capacity(&self) -> u32 { self.capacity }

    pub fn directory(&self) -> &Path { &self.directory }

    /// The main kernel DSO's file name (`libcuteafd_exl3.so` or `libcuteafd_fp8moe.so`).
    pub fn library(&self) -> &str { self.library }

    /// The static class words [`Self::open_library`] checks on the main DSO.
    pub fn native_words(&self) -> &[u32] { &self.native_words }

    /// File name to SHA-256, the whole installed directory.
    pub fn files(&self) -> &BTreeMap<String, String> { &self.files }

    /// The class-keyed geometry native validation of this bank takes.
    pub fn geometry(&self) -> cuteafd_core::ExpertGeometry { self.key.class().expert_geometry() }

    /// Read `name` once and return those bytes only if they match the kit.
    /// Parse exactly the returned bytes; never reopen the path.
    pub fn read_verified(&self, name: &str) -> Result<Vec<u8>> {
        let expected = self.files.get(name)
            .with_context(|| format!("Ling bank {} does not list {name}", self.key.directory()))?;
        let path = self.directory.join(name);
        let bytes = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        ensure!(digest(&bytes) == *expected, "Ling bank file SHA-256 mismatch: {}", path.display());
        Ok(bytes)
    }

    /// Copy a listed DSO once to a sealed memfd, authenticate it against the
    /// kit and load it. The main DSO's static class query then runs on that
    /// same image, which the caller hands to the owning module's
    /// `from_sealed_library` constructor.
    ///
    /// # Safety
    /// Loads native code: the kit digest must be bound to trusted release
    /// provenance, and the caller trusts the image's dynamic dependencies.
    pub unsafe fn open_library(&self, name: &str) -> Result<cuteafd_ffi::SealedLibrary> {
        ensure!(name.ends_with(".so"), "Ling bank {name} is not a shared library");
        let expected = self.files.get(name)
            .with_context(|| format!("Ling bank {} does not list {name}", self.key.directory()))?;
        // SAFETY: the digest comes from the authenticated kit; the caller
        // accepts the trust contract above.
        let sealed = unsafe { cuteafd_ffi::SealedLibrary::open(&self.directory.join(name), expected)? };
        if name == self.library {
            // SAFETY: the sealed image is the authenticated main DSO whose
            // static class queries implement the fixed word ABI.
            unsafe { cuteafd_ffi::verify_ling_decode_info(&sealed,
                self.key.format() == LingRoutedFormat::Exl3K45Mul1, &self.native_words)? };
        }
        Ok(sealed)
    }
}

/// An opened role kit restricted to the banks one rank requires.
#[derive(Debug)]
pub struct LingKit {
    role: LingRoutedRole,
    digest: String,
    fork_revision: String,
    source_tree_sha256: String,
    banks: BTreeMap<LingBankKey, BTreeMap<u32, LingBank>>,
}

impl LingKit {
    /// Spark banks are indexed directly by the union.
    pub fn path(manifest: &Path, role: LingRoutedRole) -> Result<PathBuf> {
        if role == LingRoutedRole::Spark { return Ok(manifest.to_path_buf()); }
        Ok(manifest.parent().context("Ling kit manifest has no parent directory")?
            .join(KIT_DIRECTORY).join(role.tag()).join("kit.json"))
    }

    /// Open and authenticate the role kit for one rank.
    /// Every listed bank is validated against its key; every bank `banks`
    /// requires must be listed, and its directory must hold exactly the
    /// listed files with the listed digests and a consistent linked receipt.
    pub fn open(manifest: &Path, role: LingRoutedRole, banks: &LingRankBanks) -> Result<Self> {
        let (fork, tree) = pinned_fork()?;
        let path = Self::path(manifest, role)?;
        let bytes = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        let mut value: Value = serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))?;
        if role == LingRoutedRole::Spark {
            ensure!(value["schema"] == 1 && value["programs"].is_array(), "invalid Spark PROGRAMS.json");
            value = value.get_mut("ling3_spark").context("missing Ling Spark union banks")?.take();
        }
        let document: KitDocument = serde_json::from_value(value.clone())
            .with_context(|| format!("{}: Ling kit schema", path.display()))?;
        ensure!(document.schema == KIT_SCHEMA, "Ling kit schema {:?}, expected {KIT_SCHEMA}", document.schema);
        ensure!(document.role == role.tag(), "Ling kit role {:?} is not {}", document.role, role.tag());
        ensure!(document.fork_revision == fork && document.source_tree_sha256 == tree,
            "Ling kit fork {} tree {} differs from pinned SparkInfer {fork} tree {tree}",
            document.fork_revision, document.source_tree_sha256);
        let root = manifest.parent().context("Ling kit root")?.join(KIT_DIRECTORY);
        let mut listed = BTreeMap::new();
        let mut previous: Option<String> = None;
        for bank in document.banks {
            ensure!(previous.as_ref().is_none_or(|p| *p < bank.directory),
                "Ling kit banks must be sorted by directory and unique");
            previous = Some(bank.directory.clone());
            let (key, bank) = Self::bank_entry(&root, role, bank)?;
            let programs = listed.entry(key).or_insert_with(BTreeMap::new);
            ensure!(programs.insert(bank.capacity, bank).is_none(), "duplicate Ling program for {key:?}");
        }
        for (&key, programs) in &listed {
            ensure!(programs.contains_key(&Identity::from_key(key)?.capacity), "missing Ling decode program for {key:?}");
        }
        ensure!(banks.required().iter().all(|key| key.role() == role),
            "Ling {role:?} kit cannot serve another role's banks");
        banks.verify_coverage(&listed.keys().copied().collect())?;
        let mut selected = BTreeMap::new();
        for key in banks.required() {
            let bank = listed.remove(key).expect("coverage verified");
            for program in bank.values() {
                verify_installed(program, &fork, &tree)
                    .with_context(|| format!("Ling program {}", program.directory.display()))?;
            }
            selected.insert(*key, bank);
        }
        Ok(Self { role, digest: canonical_sha256(&value)?, fork_revision: fork,
            source_tree_sha256: tree, banks: selected })
    }

    fn bank_entry(root: &Path, role: LingRoutedRole, bank: BankDocument) -> Result<(LingBankKey, LingBank)> {
        let k = &bank.key;
        let key = LingBankKey::from_parts(LingRoutedRole::from_tag(&k.role)?, LingRoutedFormat::from_tag(&k.format)?,
            k.world, k.width, LingRoutedClass::from_tag(&k.activation_class)?)?;
        ensure!(key.role() == role, "Ling {role:?} kit lists a {:?} bank", key.role());
        let capacity = serde_json::from_value(bank.identity["capacity"].clone()).context("Ling program capacity")?;
        let identity = Identity::program(key, capacity)?;
        ensure!(bank.directory == identity.directory(key),
            "Ling bank directory {:?} is not {:?}", bank.directory, identity.directory(key));
        ensure!(bank.identity == serde_json::to_value(&identity)?,
            "Ling bank {} identity disagrees with its key", bank.directory);
        let native_words = identity.native_words()?;
        ensure!(bank.native_words == native_words, "Ling bank {} native words disagree with its key", bank.directory);
        ensure!(bank.files.keys().map(String::as_str).collect::<BTreeSet<_>>() == identity.files(),
            "Ling bank {} file table is not the exact installed set", bank.directory);
        ensure!(bank.files.values().all(|sha| hex(sha, 64)), "Ling bank {} has a malformed digest", bank.directory);
        Ok((key, LingBank { key, capacity, directory: root.join(&bank.directory), files: bank.files,
            library: identity.library(), native_words }))
    }

    pub fn role(&self) -> LingRoutedRole { self.role }

    /// Python-parity canonical SHA-256 of the role document, for binding to trusted provenance.
    pub fn digest(&self) -> &str { &self.digest }

    pub fn fork_revision(&self) -> &str { &self.fork_revision }

    pub fn source_tree_sha256(&self) -> &str { &self.source_tree_sha256 }

    /// The decode program of a bank this rank requires.
    pub fn bank(&self, key: LingBankKey) -> Result<&LingBank> {
        self.programs(key)?.get(&Identity::from_key(key)?.capacity).context("missing Ling decode program")
    }

    /// All authenticated programs in numeric capacity order, independent of path order.
    pub fn programs(&self, key: LingBankKey) -> Result<&BTreeMap<u32, LingBank>> {
        self.banks.get(&key).with_context(|| format!("Ling bank {key:?} is not required by this rank"))
    }
}

/// Every regular file under `directory`, as `/`-separated relative names.
/// Symlinks and special files are refused.
fn walk(directory: &Path) -> Result<BTreeSet<String>> {
    fn visit(base: &Path, directory: &Path, files: &mut BTreeSet<String>) -> Result<()> {
        for entry in fs::read_dir(directory).with_context(|| format!("list {}", directory.display()))? {
            let entry = entry?;
            let kind = entry.file_type()?;
            let path = entry.path();
            if kind.is_dir() {
                visit(base, &path, files)?;
            } else if kind.is_file() {
                let name = path.strip_prefix(base)?.to_str().context("non-UTF-8 Ling bank file name")?;
                files.insert(name.replace(std::path::MAIN_SEPARATOR, "/"));
            } else {
                bail!("Ling bank holds a symlink or special file: {}", path.display());
            }
        }
        Ok(())
    }
    let mut files = BTreeSet::new();
    visit(directory, directory, &mut files)?;
    Ok(files)
}

fn sha_file(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut sha = Sha256::new();
    io::copy(&mut file, &mut sha)?;
    Ok(format!("{:x}", sha.finalize()))
}

/// The directory holds exactly the listed bytes, and its linked-capture
/// receipt binds the same class, fork, installed files and kernel records.
fn verify_installed(bank: &LingBank, fork: &str, tree: &str) -> Result<()> {
    let actual = walk(&bank.directory)?;
    let listed = bank.files.keys().cloned().collect::<BTreeSet<_>>();
    ensure!(actual == listed, "installed files differ from the kit: missing {:?}, unlisted {:?}",
        listed.difference(&actual).collect::<Vec<_>>(), actual.difference(&listed).collect::<Vec<_>>());
    for (name, expected) in &bank.files {
        ensure!(sha_file(&bank.directory.join(name))? == *expected, "SHA-256 mismatch: {name}");
    }
    let identity = Identity::program(bank.key, bank.capacity)?;
    let receipt: LinkedReceipt = serde_json::from_slice(&bank.read_verified(LINK_RECEIPT)?)?;
    let installed = bank.files.iter().filter(|(name, _)| !name.starts_with("LING-LINK-RECEIPT/"))
        .map(|(name, sha)| (name.clone(), sha.clone())).collect::<BTreeMap<_, _>>();
    ensure!(receipt.schema == LINKED_CAPTURE_SCHEMA
        && receipt.identity == serde_json::to_value(&identity)?
        && receipt.native_words == bank.native_words
        && receipt.fork_revision == fork && receipt.source_tree_sha256 == tree,
        "linked receipt has another class, fork or tree");
    ensure!(receipt.files == installed, "linked receipt installed files differ from the kit");
    ensure!(receipt.context_sha256 == bank.files[LINK_CONTEXT] && receipt.records_sha256 == bank.files[LINK_RECORDS],
        "linked receipt context/records digest differs from the kit");
    let records: BTreeMap<String, Value> = serde_json::from_slice(&bank.read_verified(LINK_RECORDS)?)?;
    ensure!(receipt.objects == records.keys().cloned().collect::<Vec<_>>(),
        "linked receipt objects differ from its kernel records");
    for object in identity.core_objects() {
        ensure!(records.contains_key(&format!("raw/{object}")), "kernel records omit {object}");
    }
    for (key, record) in &records {
        let name = key.strip_prefix("raw/").with_context(|| format!("kernel record {key} is not raw/"))?;
        let cubins = record["cubin_sha256"].as_array();
        ensure!(receipt.raw_files.get(name).is_some_and(|sha| record["object_sha256"].as_str() == Some(sha.as_str()))
            && cubins.is_some_and(|c| !c.is_empty() && c.iter().all(|d| d.as_str().is_some_and(|d| hex(d, 64))))
            && record["compile_inputs"].is_object()
            && record["compile_key"].as_str() == Some(canonical_sha256(&record["compile_inputs"])?.as_str()),
            "kernel record {key} does not bind its object, images and compile key");
        if let Some(stem) = name.strip_suffix(".o") {
            let header = receipt.raw_files.get(&format!("{stem}.h")).context("record header digest")?;
            ensure!(record["abi_sha256"].as_str() == Some(header.as_str())
                && record["compile_inputs"]["abi_sha256"].as_str() == Some(header.as_str()),
                "kernel record {key} does not bind its ABI header");
        }
    }
    Ok(())
}

#[cfg(any(test, feature = "test-support"))]
pub mod fixture;
#[cfg(test)]
mod tests;
