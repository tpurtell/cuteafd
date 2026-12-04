//! Binds Qwen4 MoE expert records to verified physical role library bytes, supporting both
//! the production union-role `ProgramKit` sidecar (`kit.json` beside `PROGRAMS.json`) and
//! the legacy standalone historical role link kits.
use super::super::moe_experts::programs::{OfflinePrograms, UnionProgramRecord};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::qwen4_moe::Declaration;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

/// Widened 32-program physical role receipts (sparkinfer origin/work/agy/qwen4-wide-spark-267-fork @ 29eac503).
pub(crate) const WIDENED_ROLE_PROGRAMS: usize = 32;
pub(crate) const COORDINATOR_ROLE_RECEIPT_SHA256: &str =
    "345ecff4c03da212f12c8c39252b54ac74ec3d6f0409ed3b13f77a1ee3886697";
pub(crate) const SPARK_ROLE_RECEIPT_SHA256: &str =
    "e0b7d31c09d4d677753f0f149c018121d99fb64c5c23cf88d782761c19f402db";

pub(crate) const KIT_SCHEMA_V2: &str = "qwen4moe.program-kit.v2";
pub(crate) const ROLE_RECEIPT_SCHEMA_V2: &str = "qwen4moe.union-role-receipt.v2";

/// Exact 32 widened `(max_rows, units_per_expert, owned_units)` geometries required per SM role.
pub(crate) const WIDENED_GEOMETRIES: [(usize, usize, usize); WIDENED_ROLE_PROGRAMS] = [
    (1, 4, 1024),
    (64, 1, 128),
    (64, 1, 146),
    (64, 1, 147),
    (64, 1, 170),
    (64, 1, 171),
    (64, 1, 204),
    (64, 1, 205),
    (64, 1, 256),
    (64, 2, 512),
    (64, 4, 1024),
    (128, 1, 128),
    (128, 1, 146),
    (128, 1, 147),
    (128, 1, 170),
    (128, 1, 171),
    (128, 1, 204),
    (128, 1, 205),
    (128, 1, 256),
    (128, 2, 512),
    (128, 4, 1024),
    (4096, 1, 128),
    (4096, 1, 146),
    (4096, 1, 147),
    (4096, 1, 170),
    (4096, 1, 171),
    (4096, 1, 204),
    (4096, 1, 205),
    (4096, 1, 256),
    (4096, 2, 512),
    (4096, 4, 1024),
    (8192, 1, 171),
];

/// Cryptographic identity of one verified Qwen4 MoE physical role (coordinator or Spark).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RoleIdentity {
    pub role: String,
    pub host: String,
    pub sm: u32,
    pub manifest_sha256: String,
    pub library_sha256: String,
    pub receipt_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sparkinfer_revision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sparkinfer_source_tree_sha256: Option<String>,
}

pub struct ExpertPrograms {
    pub(super) offline: OfflinePrograms,
    coordinator: RoleIdentity,
    spark: Option<RoleIdentity>,
}

fn verify_hex_sha256(value: &str, label: &str) -> Result<String> {
    ensure!(
        value.len() == 64
            && value.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            && value.bytes().any(|b| b != b'0'),
        "{label}: expected non-zero canonical 64-hex SHA-256"
    );
    Ok(value.to_owned())
}

fn verify_shared_elf(path: &Path, expected_machine: u16, label: &str) -> Result<String> {
    let image = fs::read(path).with_context(|| format!("{label}: read {}", path.display()))?;
    ensure!(
        image.get(..6) == Some(b"\x7fELF\x02\x01")
            && image.get(16..18) == Some(&3u16.to_le_bytes())
            && image.get(18..20) == Some(&expected_machine.to_le_bytes()),
        "{label}: expected 64-bit little-endian ELF ET_DYN with e_machine={expected_machine}"
    );
    Ok(format!("{:x}", Sha256::digest(&image)))
}

fn parse_union_role_receipt(
    receipt_bytes: &[u8],
    expected_role: &str,
    expected_host: &str,
    expected_sm: u32,
    expected_machine: u16,
    expected_manifest_sha: Option<&str>,
    expected_library_sha: Option<&str>,
    expected_lock: Option<(&str, &str)>,
    manifest_routed: Option<&BTreeMap<String, Value>>,
) -> Result<(RoleIdentity, Vec<UnionProgramRecord>)> {
    let receipt_sha = format!("{:x}", Sha256::digest(receipt_bytes));
    let doc: Value = serde_json::from_slice(receipt_bytes).with_context(|| format!("{expected_role}: parse role receipt"))?;
    ensure!(
        doc["schema"] == ROLE_RECEIPT_SCHEMA_V2
            && doc["package"] == "qwen4moe:fp8"
            && doc["role"] == expected_role
            && doc["host"] == expected_host
            && doc["sm"] == expected_sm
            && doc["elf_machine"] == expected_machine
            && doc["expected_routed_programs"] == WIDENED_ROLE_PROGRAMS,
        "{expected_role}: unqualified union role receipt metadata"
    );
    let manifest_sha = verify_hex_sha256(
        doc["manifest_sha256"].as_str().context("role receipt manifest_sha256")?,
        &format!("{expected_role}: manifest_sha256"),
    )?;
    let library_sha = verify_hex_sha256(
        doc["library_sha256"].as_str().context("role receipt library_sha256")?,
        &format!("{expected_role}: library_sha256"),
    )?;
    if let Some(want) = expected_manifest_sha {
        ensure!(manifest_sha == want, "{expected_role}: role receipt manifest_sha256 mismatch");
    }
    if let Some(want) = expected_library_sha {
        ensure!(library_sha == want, "{expected_role}: role receipt library_sha256 mismatch");
    }
    let rev = doc.get("sparkinfer_revision").and_then(Value::as_str).map(str::to_owned);
    let tree = doc.get("sparkinfer_source_tree_sha256").and_then(Value::as_str).map(str::to_owned);
    if let Some(t) = tree.as_deref() {
        verify_hex_sha256(t, &format!("{expected_role}: sparkinfer_source_tree_sha256"))?;
    }
    if let Some((want_rev, want_tree)) = expected_lock {
        ensure!(
            rev.as_deref() == Some(want_rev) && tree.as_deref() == Some(want_tree),
            "{expected_role}: role receipt SparkInfer source identity mismatch"
        );
    }

    let rows = doc["programs"].as_array().context("role receipt programs array")?;
    ensure!(rows.len() == WIDENED_ROLE_PROGRAMS, "{expected_role}: expected 32 widened routed programs");
    let expected_geoms: BTreeSet<(usize, usize, usize)> = WIDENED_GEOMETRIES.into_iter().collect();
    let mut seen_geoms = BTreeSet::new();
    let mut seen_names = BTreeSet::new();
    let mut out = Vec::with_capacity(WIDENED_ROLE_PROGRAMS);
    for row in rows {
        let table_name = row["table_name"].as_str().context("table_name")?;
        let prog_receipt_sha = verify_hex_sha256(
            row["receipt_sha256"].as_str().context("program receipt_sha256")?,
            &format!("{expected_role}: {table_name} receipt_sha256"),
        )?;
        let object_sha = verify_hex_sha256(
            row["object_sha256"].as_str().context("program object_sha256")?,
            &format!("{expected_role}: {table_name} object_sha256"),
        )?;
        let scratch = row["scratch_bytes"].as_u64().context("scratch_bytes")?;
        let rank_geom = &row["rank_geometry"];
        let declaration = Declaration::from_receipt(expected_sm, rank_geom, &prog_receipt_sha, &object_sha, scratch)
            .with_context(|| format!("{expected_role}: {table_name} invalid routed declaration"))?;
        ensure!(
            declaration.name() == table_name && row["arch"] == expected_sm,
            "{expected_role}: {table_name} name or arch disagrees with receipt"
        );
        let max_rows = usize::try_from(row["max_rows"].as_u64().context("max_rows")?)?;
        let units = usize::try_from(row["units_per_expert"].as_u64().context("units_per_expert")?)?;
        let owned = usize::try_from(row["owned_units"].as_u64().context("owned_units")?)?;
        ensure!(
            rank_geom["max_rows"] == max_rows
                && rank_geom["units_per_expert"] == units
                && rank_geom["owned_units"] == owned,
            "{expected_role}: {table_name} rank_geometry mismatch"
        );
        let key = (max_rows, units, owned);
        ensure!(
            expected_geoms.contains(&key) && seen_geoms.insert(key) && seen_names.insert(table_name.to_owned()),
            "{expected_role}: unexpected or duplicate widened geometry {key:?} ({table_name})"
        );
        if let Some(by_name) = manifest_routed {
            let record = by_name
                .get(table_name)
                .with_context(|| format!("{expected_role}: sibling PROGRAMS.json missing routed program {table_name}"))?;
            // The full manifest hash is already bound to this role receipt.
            // Compare every declared ABI/geometry field exactly, while allowing
            // additive generic exporter provenance (params, entry, object file).
            // A routed declaration has exactly one static object, not card plans.
            let declared = declaration.record();
            let fields = declared.as_object().context("declared routed record")?;
            ensure!(
                fields.iter().all(|(key, value)| record.get(key) == Some(value))
                    && record.get("card_plans").is_none()
                    && record.get("object_sha256").is_none_or(|value| value.as_str() == Some(object_sha.as_str())),
                "{expected_role}: sibling PROGRAMS.json record differs from verified receipt for {table_name}"
            );
        }
        out.push(UnionProgramRecord {
            arch: expected_sm,
            max_rows,
            units_per_expert: units,
            owned_units: owned,
            scratch_bytes: scratch,
            object_sha256: object_sha,
            declaration,
        });
    }
    ensure!(seen_geoms == expected_geoms, "{expected_role}: incomplete widened 32-program geometry set");
    if let Some(by_name) = manifest_routed {
        ensure!(
            by_name.len() == WIDENED_ROLE_PROGRAMS,
            "{expected_role}: sibling PROGRAMS.json carries {} routed qwen4moe entries, expected 32",
            by_name.len()
        );
    }
    Ok((
        RoleIdentity {
            role: expected_role.to_owned(),
            host: expected_host.to_owned(),
            sm: expected_sm,
            manifest_sha256: manifest_sha,
            library_sha256: library_sha,
            receipt_sha256: receipt_sha,
            sparkinfer_revision: rev,
            sparkinfer_source_tree_sha256: tree,
        },
        out,
    ))
}

impl ExpertPrograms {
    pub fn coordinator_identity(&self) -> &RoleIdentity {
        &self.coordinator
    }

    pub fn spark_identity(&self) -> Option<&RoleIdentity> {
        self.spark.as_ref()
    }

    /// Open a production union-role `ProgramKit` sidecar (`kit.json` beside `PROGRAMS.json`),
    /// binding both coordinator (SM120) and optional Spark (SM121) routed tables fail-closed
    /// to the exact union manifest, shared library ELF, and SparkInfer lock.
    pub(super) fn open_union(
        kit_root: &Path,
        manifest_value: &Value,
        manifest_sha256: &str,
        native_lib: Option<&Path>,
        kit: &Value,
        spark: bool,
    ) -> Result<Self> {
        ensure!(
            kit["schema"] == KIT_SCHEMA_V2
                && kit["package"] == "qwen4moe:fp8"
                && kit["role"] == "coordinator"
                && kit["host"] == "x86_64"
                && kit["sm"] == 120
                && kit["elf_machine"] == 62
                && kit["manifest_sha256"] == manifest_sha256,
            "unqualified Qwen4 MoE union ProgramKit coordinator metadata"
        );
        let kit_lib_sha = verify_hex_sha256(
            kit["library_sha256"].as_str().context("kit library_sha256")?,
            "kit.json: library_sha256",
        )?;
        if let Some(lib_path) = native_lib {
            let actual_lib_sha = verify_shared_elf(lib_path, 62, "coordinator libcuteafd_native.so")?;
            ensure!(
                actual_lib_sha == kit_lib_sha,
                "coordinator libcuteafd_native.so SHA-256 differs from ProgramKit binding"
            );
        }
        let kit_lock = match (
            kit.get("sparkinfer_revision").and_then(Value::as_str),
            kit.get("sparkinfer_source_tree_sha256").and_then(Value::as_str),
        ) {
            (Some(rev), Some(tree)) => {
                verify_hex_sha256(tree, "kit.json: sparkinfer_source_tree_sha256")?;
                Some((rev, tree))
            }
            (None, None) => None,
            _ => anyhow::bail!("kit.json has partial SparkInfer lock metadata"),
        };

        let programs = manifest_value["programs"].as_array().context("PROGRAMS.json programs array")?;
        let mut routed_by_name = BTreeMap::new();
        for entry in programs {
            if entry["family"] == "qwen4moe"
                && entry["name"].as_str().is_some_and(|n| n.starts_with("qwen4moe_fp8_"))
            {
                let name = entry["name"].as_str().unwrap().to_owned();
                ensure!(routed_by_name.insert(name, entry.clone()).is_none(), "duplicate routed qwen4moe entry");
            }
        }

        let coord_meta = &kit["roles"]["coordinator"];
        ensure!(
            coord_meta["receipt"] == "roles/coordinator/role-receipt.json"
                && coord_meta["sm"] == 120
                && coord_meta["host"] == "x86_64"
                && coord_meta["elf_machine"] == 62
                && coord_meta["manifest_sha256"] == manifest_sha256
                && coord_meta["library_sha256"] == kit_lib_sha
                && coord_meta["program_count"] == WIDENED_ROLE_PROGRAMS,
            "unqualified coordinator role summary in kit.json"
        );
        let coord_bytes = fs::read(kit_root.join("roles/coordinator/role-receipt.json"))
            .context("missing roles/coordinator/role-receipt.json")?;
        ensure!(
            format!("{:x}", Sha256::digest(&coord_bytes)) == coord_meta["receipt_sha256"],
            "coordinator role-receipt.json SHA-256 mismatch with kit.json"
        );
        let (coordinator, mut records) = parse_union_role_receipt(
            &coord_bytes,
            "coordinator",
            "x86_64",
            120,
            62,
            Some(manifest_sha256),
            Some(&kit_lib_sha),
            kit_lock,
            Some(&routed_by_name),
        )?;

        let spark_identity = if spark {
            let spark_meta = kit["roles"]
                .get("spark")
                .context("Spark-enabled Qwen4 MoE admission requires roles/spark/role-receipt.json in ProgramKit")?;
            ensure!(
                spark_meta["receipt"] == "roles/spark/role-receipt.json"
                    && spark_meta["sm"] == 121
                    && spark_meta["host"] == "aarch64"
                    && spark_meta["elf_machine"] == 183
                    && spark_meta["program_count"] == WIDENED_ROLE_PROGRAMS,
                "unqualified Spark role summary in kit.json"
            );
            let spark_manifest_sha = verify_hex_sha256(
                spark_meta["manifest_sha256"].as_str().context("spark manifest_sha256")?,
                "kit.json: roles.spark.manifest_sha256",
            )?;
            let spark_lib_sha = verify_hex_sha256(
                spark_meta["library_sha256"].as_str().context("spark library_sha256")?,
                "kit.json: roles.spark.library_sha256",
            )?;
            let spark_bytes = fs::read(kit_root.join("roles/spark/role-receipt.json"))
                .context("missing roles/spark/role-receipt.json")?;
            ensure!(
                format!("{:x}", Sha256::digest(&spark_bytes)) == spark_meta["receipt_sha256"],
                "Spark role-receipt.json SHA-256 mismatch with kit.json"
            );
            let (spark_id, spark_records) = parse_union_role_receipt(
                &spark_bytes,
                "spark",
                "aarch64",
                121,
                183,
                Some(&spark_manifest_sha),
                Some(&spark_lib_sha),
                kit_lock,
                None,
            )?;
            records.extend(spark_records);
            Some(spark_id)
        } else {
            None
        };

        let offline = OfflinePrograms::from_union_records(records)?;
        Ok(Self { offline, coordinator, spark: spark_identity })
    }

    /// The trusted offline inventory and each role link receipt select one host ABI.
    pub fn open(index: &Path, native: &Path, roles: &Path, spark: bool) -> Result<Self> {
        let offline = OfflinePrograms::open_for_roles(index, native, spark)?;
        let source_hash = format!("{:x}", Sha256::digest(fs::read(index)?));
        let mut coordinator_id = None;
        let mut spark_id = None;
        for (role, host, machine, sm, digest) in [
            ("coordinator", "x86_64", 62_u16, 120_u32, COORDINATOR_ROLE_RECEIPT_SHA256),
            ("spark", "aarch64", 183, 121, SPARK_ROLE_RECEIPT_SHA256),
        ] {
            if !spark && role == "spark" {
                continue;
            }
            let dir = roles.join(role);
            let receipt = fs::read(dir.join("link-receipt.json"))?;
            let receipt_sha = format!("{:x}", Sha256::digest(&receipt));
            ensure!(receipt_sha == digest, "{role}: unqualified role link receipt");
            let link: Value = serde_json::from_slice(&receipt)?;
            let image = fs::read(dir.join("libqwen4moe_expert_table.so"))?;
            let image_sha = format!("{:x}", Sha256::digest(&image));
            let manifest = fs::read(dir.join("PROGRAMS.json"))?;
            let manifest_sha = format!("{:x}", Sha256::digest(&manifest));
            ensure!(
                image.get(..6) == Some(b"\x7fELF\x02\x01")
                    && image.get(16..18) == Some(&3u16.to_le_bytes())
                    && image.get(18..20) == Some(&machine.to_le_bytes())
                    && link["package"] == "qwen4moe:fp8"
                    && link["role"] == role
                    && link["host"] == host
                    && link["sm"] == sm
                    && link["inventory_sha256"] == source_hash
                    && link["library_sha256"] == image_sha
                    && link["manifest_sha256"] == manifest_sha,
                "{role}: unqualified role image or manifest"
            );
            let manifest: Value = serde_json::from_slice(&manifest)?;
            let docs = manifest["programs"].as_array().context("role program records")?;
            let linked = link["programs"].as_array().context("role link bindings")?;
            let mut ids = BTreeSet::new();
            for p in offline.programs_on(sm) {
                let name = p.declaration().name();
                ensure!(
                    ids.insert(name)
                        && docs.iter().any(|r| r == &p.declaration().record())
                        && linked
                            .iter()
                            .any(|r| r["table_name"] == name && r["source_object_sha256"] == p.object_sha256()),
                    "{role}: missing or inconsistent native record {name}"
                );
            }
            ensure!(
                ids.len() == WIDENED_ROLE_PROGRAMS && ids.len() == docs.len() && ids.len() == linked.len(),
                "{role}: incomplete role set"
            );
            let identity = RoleIdentity {
                role: role.to_owned(),
                host: host.to_owned(),
                sm,
                manifest_sha256: manifest_sha,
                library_sha256: image_sha,
                receipt_sha256: receipt_sha,
                sparkinfer_revision: None,
                sparkinfer_source_tree_sha256: None,
            };
            if role == "coordinator" {
                coordinator_id = Some(identity);
            } else {
                spark_id = Some(identity);
            }
        }
        Ok(Self {
            offline,
            coordinator: coordinator_id.context("missing coordinator role identity")?,
            spark: spark_id,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widened_role_pins_reject_legacy_13_program_receipt_digests() {
        const OLD_COORDINATOR: &str = "2744d37df6b7e4206618aa2869851c404423953a2874801346617d26fe6bf193";
        const OLD_SPARK: &str = "16c50bdacf376e1b64e7ac5df6cd39dec5faf74a0f50e61cde9469dd81789979";
        assert_ne!(COORDINATOR_ROLE_RECEIPT_SHA256, OLD_COORDINATOR);
        assert_ne!(SPARK_ROLE_RECEIPT_SHA256, OLD_SPARK);
        assert_ne!(COORDINATOR_ROLE_RECEIPT_SHA256, SPARK_ROLE_RECEIPT_SHA256);
        assert_eq!(WIDENED_ROLE_PROGRAMS, 32);
    }

    #[test]
    fn open_fails_closed_on_missing_or_unqualified_role_receipt() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let native = dir.path().join("native");
        fs::create_dir(&native)?;
        let index = native.join("inventory.json");
        // Empty program list must fail before touching role receipts.
        fs::write(&index, r#"{"package":"qwen4moe:fp8","programs":[]}"#)?;
        assert!(ExpertPrograms::open(&index, &native, dir.path(), false).is_err());

        // Single valid fixture entry (1 < 32 programs) with an unqualified receipt must refuse.
        let fixture: Value =
            serde_json::from_str(include_str!("../../../../../tests/fixtures/qwen4_moe_fp8_native_excerpt.json"))?;
        let mut entry = fixture["entry"].clone();
        let obj_bytes = b"\x7fELF\x02\x01\x01\0\0\0\0\0\0\0\0\0\x01\0\x3e\0".to_vec();
        let stem = entry["name"].as_str().unwrap();
        let sym = fixture["receipt"]["header"]["symbol"].as_str().unwrap();
        let header_bytes = format!(
            "void _mlir_{stem}_cuda_init(void **);\nvoid _mlir_{stem}_cuda_load_to_device(void **);\nvoid {sym}(void **args, int32_t num_args);\n"
        )
        .into_bytes();
        let obj_sha = format!("{:x}", Sha256::digest(&obj_bytes));
        let mut receipt_val = fixture["receipt"].clone();
        receipt_val["object_sha256"] = obj_sha.clone().into();
        let receipt_bytes = serde_json::to_vec(&receipt_val)?;
        let prog_dir = native.join(entry["path"].as_str().unwrap());
        fs::create_dir(&prog_dir)?;
        fs::write(prog_dir.join(format!("{stem}.o")), &obj_bytes)?;
        fs::write(prog_dir.join(format!("{stem}.h")), &header_bytes)?;
        fs::write(prog_dir.join("receipt.json"), &receipt_bytes)?;
        entry["sha256"] = serde_json::json!({
            format!("{stem}.o"): obj_sha,
            format!("{stem}.h"): format!("{:x}", Sha256::digest(&header_bytes)),
            "receipt.json": format!("{:x}", Sha256::digest(&receipt_bytes)),
        });
        fs::write(&index, serde_json::to_vec(&serde_json::json!({ "package": "qwen4moe:fp8", "programs": [entry] }))?)?;
        let coord = dir.path().join("coordinator");
        fs::create_dir(&coord)?;
        fs::write(coord.join("link-receipt.json"), b"{\"role\":\"coordinator\"}")?;
        let err = ExpertPrograms::open(&index, &native, dir.path(), false)
            .err()
            .context("unqualified role link receipt must refuse")?;
        ensure!(err.to_string().contains("unqualified role link receipt"), "{err}");
        Ok(())
    }
}
