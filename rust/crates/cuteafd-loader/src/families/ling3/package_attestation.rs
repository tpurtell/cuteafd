//! Decode-only Ling artifact receipts. Not an installed registry or readiness
//! mechanism. Callers must supply the digest from trusted release provenance;
//! neither a self-declared JSON manifest nor shape alone authorizes a class.
use super::routed::{LingBankKey, LingRoutedClass, LingRoutedFormat, LingRoutedRole};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs, io, path::{Path, PathBuf}};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Identity {
    format: String, role: String, world: usize, width: usize,
    activation_class: String, capacity: u32, compute: [u32; 2],
    input: String, projection: String, activation: String,
    limit_bits: Option<u32>,
    policy: String,
}

impl Identity {
    fn from_key(key: LingBankKey) -> Result<Self> {
        let (format, role, world, width, class) = (key.format(), key.role(), key.world(), key.width(), key.class());
        ensure!((1..=8).contains(&world) && (role != LingRoutedRole::Rtx || world <= 2)
            && [10 / world * 128, 10usize.div_ceil(world) * 128].contains(&width),
            "invalid Ling package world/width");
        let once = class == LingRoutedClass::Once0;
        let exl3 = format == LingRoutedFormat::Exl3K45Mul1;
        let spark = role == LingRoutedRole::Spark;
        Ok(Self {
            format: if exl3 { "exl3-k45-mul1" } else { "fp8" }.into(),
            role: if spark { "spark" } else { "rtx" }.into(),
            world, width, activation_class: class.tag().into(),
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

    fn exl3(&self) -> bool { self.format == "exl3-k45-mul1" }

    fn library(&self) -> &'static str {
        if self.exl3() { "libcuteafd_exl3.so" } else { "libcuteafd_fp8moe.so" }
    }

    fn native_words(&self) -> Result<Vec<u32>> {
        let once = self.activation_class == "once0-v1";
        if self.exl3() {
            ensure!(self.limit_bits == if once { None } else { Some(0x41200000) },
                "Ling EXL3 absent/limit contract mismatch");
            Ok(vec![1, 1, if once { 1 } else { 2 }, u32::from(!once),
                self.limit_bits.unwrap_or(0), self.width as u32, 1, 80])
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
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    schema: String, identity: Identity, fork_revision: String, native_words: Vec<u32>,
    library: String, library_sha256: String, records_sha256: String,
    export_manifest_sha256: String, record_key: String, object_sha256: String,
    cubin_sha256: Vec<String>, compile_key: String, abi_sha256: String,
}

fn digest(bytes: &[u8]) -> String { format!("{:x}", Sha256::digest(bytes)) }

/// Match Python json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=True).
/// The workspace enables preserve_order, so compact serialization alone would
/// hash the producer's insertion order, including objects inside arrays.
fn compile_key(inputs: &serde_json::Value) -> Result<String> {
    use std::fmt::Write;
    let mut sorted = inputs.clone();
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

fn sha_file(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut sha = Sha256::new();
    io::copy(&mut file, &mut sha)?;
    Ok(format!("{:x}", sha.finalize()))
}

fn hex(value: &str, len: usize) -> bool {
    value.len() == len && value.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// File attestation only, before any native code is loaded. Does not certify
/// arithmetic or authorize a runtime bank.
#[derive(Debug)]
pub struct VerifiedLingDecodeReceipt {
    library: PathBuf,
    library_sha256: String,
    identity: Identity,
}

impl VerifiedLingDecodeReceipt {
    /// Static query only, using a sealed copy whose bytes are authenticated
    /// before native loading. This is not authorization to open the path again
    /// for a later runtime module; that owner must retain/reverify its bytes.
    /// # Safety
    /// A trusted digest authenticates the candidate library, not its dependencies.
    /// Caller trusts the published code and loader environment; native loading
    /// may execute constructors even though no device context is created here.
    pub unsafe fn verify_static_native(&self) -> Result<()> {
        let words = self.identity.native_words()?;
        // SAFETY: caller trusts the externally authenticated code and dependency
        // environment. FFI hashes its own sealed snapshot before dlopen.
        unsafe { cuteafd_ffi::verify_ling_decode_info(&self.library, &self.library_sha256,
            self.identity.exl3(), &words) }
    }
}

pub fn verify_ling_decode_receipt(root: &Path, key: LingBankKey,
    expected_fork: &str, trusted_receipt_sha256: &str) -> Result<VerifiedLingDecodeReceipt> {
    ensure!(hex(trusted_receipt_sha256, 64) && hex(expected_fork, 40),
        "Ling receipt requires exact trusted digest and fork revision");
    let expected = Identity::from_key(key)?;
    let mut directory = root.join(key.directory());
    if expected.exl3() { directory.push("m80"); }
    let envelope = directory.join("LING-RECEIPT");
    let bytes = fs::read(envelope.join("LING-CLASS.json"))?;
    ensure!(digest(&bytes) == trusted_receipt_sha256, "Ling receipt digest mismatch");
    let raw: serde_json::Value = serde_json::from_slice(&bytes)?;
    ensure!(raw["identity"].get("limit_bits").is_some(), "Ling receipt omits limit_bits");
    let receipt: Receipt = serde_json::from_slice(&bytes)?;
    ensure!(receipt.schema == "cuteafd.ling3-decode-class.v1"
        && receipt.identity == expected && receipt.fork_revision == expected_fork
        && receipt.native_words == expected.native_words()? && receipt.library == expected.library(),
        "Ling receipt has wrong class/world/format/role/ABI/revision");
    ensure!([&receipt.library_sha256, &receipt.records_sha256, &receipt.export_manifest_sha256,
        &receipt.object_sha256, &receipt.compile_key, &receipt.abi_sha256].iter().all(|d| hex(d, 64))
        && !receipt.cubin_sha256.is_empty() && receipt.cubin_sha256.iter().all(|d| hex(d, 64)),
        "Ling receipt missing kernel or binary digest");
    let library = directory.join(&receipt.library);
    ensure!(fs::metadata(&library)?.len() > 0 && sha_file(&library)? == receipt.library_sha256,
        "Ling raw library SHA256 mismatch");
    let export = fs::read(envelope.join("LING-EXPORT.json"))?;
    let records = fs::read(envelope.join("LING-PROGRAMS.json"))?;
    ensure!(digest(&export) == receipt.export_manifest_sha256
        && digest(&records) == receipt.records_sha256, "Ling export/record digest mismatch");
    let export: serde_json::Value = serde_json::from_slice(&export)?;
    let records: serde_json::Value = serde_json::from_slice(&records)?;
    let label = if expected.exl3() { "v41_exl3_core" } else { "fp8moe_ling3_decode" };
    let core_name = format!("{label}.o");
    ensure!(export["ling_class"] == serde_json::to_value(&expected)?
        && export["sparkinfer_revision"] == expected_fork
        && export["objects"].as_array().is_some_and(|objects| objects.iter().any(|o|
            o["label"] == label && o["object_sha256"] == receipt.object_sha256))
        && Path::new(&receipt.record_key).file_name().and_then(|n| n.to_str()) == Some(core_name.as_str()),
        "Ling export manifest does not attest requested core");
    use serde_json::json;
    if expected.exl3() {
        ensure!(export["hidden"] == 4096 && export["intermediate"] == expected.width
            && export["experts"] == 512 && export["top_k"] == 8
            && export["capacity"] == 80 && export["bits"] == json!([4, 5])
            && export["codebook"] == "mul1" && export["tile"] == json!([64, 128, 64, 128])
            && export["compute"] == json!(expected.compute) && export["output_dtype"] == "bf16"
            && export["direct"] == false
            && export.get("activation").map_or("silu", |v| v.as_str().unwrap_or("")) == expected.activation
            && export.get("swiglu_limit") == Some(&if expected.limit_bits.is_none() { json!(null) } else { json!(10.0) })
            && export.get("route_block").map_or(true, |v| *v == 8)
            && ["warp_specialized", "descriptor_rows", "row_addresses", "token_major_rotation", "wire_input"]
                .iter().all(|k| export.get(*k).is_none_or(|v| *v == false || v.is_null())),
            "Ling EXL3 emitted native geometry/activation mismatch");
    } else {
        ensure!(export["native_words"] == json!(expected.native_words()?)
            && export["arithmetic_routes"] == json!([{"end_rows": 64, "route_id": 1}])
            && export["weight_read_grouping"] == json!({"contract": "exact_grouping",
                "segments": [{"end_rows": 64, "group_rows": 64}]}),
            "Ling FP8 emitted native geometry/activation mismatch");
    }
    let record = &records[&receipt.record_key];
    ensure!(record["object_sha256"] == receipt.object_sha256
        && record["cubin_sha256"] == serde_json::to_value(&receipt.cubin_sha256)?
        && record["compile_key"] == receipt.compile_key && record["abi_sha256"] == receipt.abi_sha256
        && record["compile_inputs"]["target"] == serde_json::to_value(expected.compute)?
        && record["compile_inputs"]["abi_sha256"] == receipt.abi_sha256
        && record["compile_inputs"].is_object()
        && compile_key(&record["compile_inputs"])? == receipt.compile_key,
        "Ling kernel records disagree with receipt");
    Ok(VerifiedLingDecodeReceipt { library, library_sha256: receipt.library_sha256, identity: expected })
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{Ling3Config, routed::LingLayerSlice};
    use serde_json::{json, Value};

    const FORK: &str = "1111111111111111111111111111111111111111";

    #[test]
    fn compile_key_matches_python_for_reordered_nested_objects() {
        // hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        let expected = "a647928e6dce4cf91c64e673eb75c48789b907cf4a1acb41c4b52d259cca1f30";
        let mut data = json!({"z": [{"β": "\x7f🐉", "a": 1}, "a"], "a": {"z": true, "A": "é\n"}});
        let reordered = json!({"a": {"A": "é\n", "z": true}, "z": [{"a": 1, "β": "\x7f🐉"}, "a"]});
        assert_eq!(compile_key(&data).unwrap(), expected);
        assert_eq!(compile_key(&reordered).unwrap(), expected);
        data["z"].as_array_mut().unwrap().reverse();
        assert_ne!(compile_key(&data).unwrap(), expected);
    }

    fn key(format: LingRoutedFormat, role: LingRoutedRole, layer: usize, world: usize, rank: usize) -> LingBankKey {
        let cfg = Ling3Config::from_hf(&serde_json::from_str(include_str!("fixtures/config.json")).unwrap()).unwrap();
        LingBankKey::new(LingLayerSlice::new(&cfg, layer, world, rank).unwrap(),
            role, format)
    }

    fn write(dir: &Path, name: &str, document: &Value) -> String {
        let bytes = serde_json::to_vec(document).unwrap();
        fs::write(dir.join(name), &bytes).unwrap();
        digest(&bytes)
    }

    /// Non-executable content-identity fixture. Never dlsym/load this library.
    fn fixture(root: &Path, key: LingBankKey) -> (PathBuf, Value) {
        let identity = Identity::from_key(key).unwrap();
        let mut dir = root.join(key.directory());
        let label = if identity.exl3() { dir.push("m80"); "v41_exl3_core" } else { "fp8moe_ling3_decode" };
        fs::create_dir_all(&dir).unwrap();
        let envelope = dir.join("LING-RECEIPT");
        fs::create_dir(&envelope).unwrap();
        let record_key = format!("{label}.o");
        fs::write(dir.join(identity.library()), b"linked-binary-byte-fixture").unwrap();
        let object = digest(b"object-byte-fixture");
        let abi = digest(b"header-byte-fixture");
        let inputs = json!({"target": identity.compute, "abi_sha256": abi});
        let compile_key = compile_key(&inputs).unwrap();
        let cubins = vec![digest(b"cubin-byte-fixture")];
        let records = json!({(record_key.clone()): {"object_sha256": object, "cubin_sha256": cubins,
            "abi_sha256": abi, "compile_key": compile_key, "compile_inputs": inputs}});
        let mut export = json!({"ling_class": identity, "sparkinfer_revision": FORK,
            "objects": [{"label": label, "object_sha256": object}]});
        if identity.exl3() {
            export.as_object_mut().unwrap().extend(json!({"hidden": 4096, "intermediate": identity.width,
                "experts": 512, "top_k": 8, "capacity": 80, "bits": [4, 5], "codebook": "mul1",
                "tile": [64, 128, 64, 128], "compute": identity.compute, "output_dtype": "bf16",
                "direct": false, "activation": identity.activation,
                "swiglu_limit": if identity.limit_bits.is_none() { json!(null) } else { json!(10.0) }})
                .as_object().unwrap().clone());
        } else {
            export.as_object_mut().unwrap().extend(json!({"native_words": identity.native_words().unwrap(),
                "arithmetic_routes": [{"end_rows": 64, "route_id": 1}],
                "weight_read_grouping": {"contract":"exact_grouping", "segments":[{"end_rows":64, "group_rows":64}]}})
                .as_object().unwrap().clone());
        }
        let receipt = json!({"schema": "cuteafd.ling3-decode-class.v1", "identity": identity,
            "fork_revision": FORK, "native_words": identity.native_words().unwrap(), "library": identity.library(),
            "library_sha256": sha_file(&dir.join(identity.library())).unwrap(),
            "records_sha256": write(&envelope, "LING-PROGRAMS.json", &records),
            "export_manifest_sha256": write(&envelope, "LING-EXPORT.json", &export),
            "record_key": record_key, "object_sha256": object, "cubin_sha256": cubins,
            "abi_sha256": abi, "compile_key": compile_key});
        (dir, receipt)
    }

    #[test]
    fn ling_receipt_exact_key_and_raw_bytes_fail_closed() {
        for format in [LingRoutedFormat::Exl3K45Mul1, LingRoutedFormat::Fp8] {
            for layer in [63, 64] {
                for (role, world, rank) in [(LingRoutedRole::Spark, 3, 0),
                    (LingRoutedRole::Spark, 3, 1), (LingRoutedRole::Spark, 8, 7),
                    (LingRoutedRole::Rtx, 1, 0), (LingRoutedRole::Rtx, 2, 1)] {
                    let root = tempfile::tempdir().unwrap();
                    let key = key(format, role, layer, world, rank);
                    let (dir, receipt) = fixture(root.path(), key);
                    let envelope = dir.join("LING-RECEIPT");
                    let trusted = write(&envelope, "LING-CLASS.json", &receipt);
                    assert!(verify_ling_decode_receipt(root.path(), key, FORK, &trusted).is_ok());
                    assert!(verify_ling_decode_receipt(root.path(), key, &"2".repeat(40), &trusted).is_err());
                    assert!(verify_ling_decode_receipt(root.path(), key, FORK, &"0".repeat(64)).is_err());
                    for (member, bad) in [("world", json!(10)), ("width", json!(192)),
                        ("activation_class", json!("legacy")), ("role", json!("invalid")),
                        ("limit_bits", json!(0x80000000u32))] {
                        let mut wrong = receipt.clone();
                        wrong["identity"][member] = bad;
                        let sha = write(&envelope, "LING-CLASS.json", &wrong);
                        assert!(verify_ling_decode_receipt(root.path(), key, FORK, &sha).is_err());
                    }
                    let mut missing = receipt.clone();
                    missing["identity"].as_object_mut().unwrap().remove("limit_bits");
                    let sha = write(&envelope, "LING-CLASS.json", &missing);
                    assert!(verify_ling_decode_receipt(root.path(), key, FORK, &sha).is_err());
                    let mut malformed = receipt.clone();
                    malformed["identity"]["limit_bits"] = json!("0");
                    let sha = write(&envelope, "LING-CLASS.json", &malformed);
                    assert!(verify_ling_decode_receipt(root.path(), key, FORK, &sha).is_err());
                    let mut invalid_identity = Identity::from_key(key).unwrap();
                    invalid_identity.limit_bits = Some(0x80000000);
                    assert!(invalid_identity.native_words().is_err());
                    let trusted = write(&envelope, "LING-CLASS.json", &receipt);
                    fs::write(dir.join(Identity::from_key(key).unwrap().library()), b"swapped library").unwrap();
                    assert!(verify_ling_decode_receipt(root.path(), key, FORK, &trusted).is_err());
                    fs::write(dir.join(Identity::from_key(key).unwrap().library()), b"linked-binary-byte-fixture").unwrap();
                    fs::remove_file(envelope.join("LING-PROGRAMS.json")).unwrap();
                    assert!(verify_ling_decode_receipt(root.path(), key, FORK, &trusted).is_err());
                    fs::remove_file(envelope.join("LING-CLASS.json")).unwrap();
                    assert!(verify_ling_decode_receipt(root.path(), key, FORK, &trusted).is_err());
                }
            }
        }
    }
}
