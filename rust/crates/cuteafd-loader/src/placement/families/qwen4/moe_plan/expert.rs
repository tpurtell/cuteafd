//! Binds the host-correct standalone expert records to verified physical role library bytes.
use super::super::moe_experts::programs::OfflinePrograms;
use anyhow::{ensure, Context, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, fs, path::Path};

/// Widened 32-program physical role receipts (sparkinfer origin/work/agy/qwen4-wide-spark-267-fork @ 29eac503).
pub(crate) const WIDENED_ROLE_PROGRAMS: usize = 32;
pub(crate) const COORDINATOR_ROLE_RECEIPT_SHA256: &str =
    "345ecff4c03da212f12c8c39252b54ac74ec3d6f0409ed3b13f77a1ee3886697";
pub(crate) const SPARK_ROLE_RECEIPT_SHA256: &str =
    "e0b7d31c09d4d677753f0f149c018121d99fb64c5c23cf88d782761c19f402db";

pub struct ExpertPrograms {
    pub(super) offline: OfflinePrograms,
}

impl ExpertPrograms {
    /// The trusted offline inventory and each role link receipt select one host ABI.
    pub fn open(index: &Path, native: &Path, roles: &Path, spark: bool) -> Result<Self> {
        let offline = OfflinePrograms::open_for_roles(index, native, spark)?;
        let source_hash = format!("{:x}", Sha256::digest(fs::read(index)?));
        for (role, host, machine, sm, digest) in [
            ("coordinator", "x86_64", 62_u16, 120, COORDINATOR_ROLE_RECEIPT_SHA256),
            ("spark", "aarch64", 183, 121, SPARK_ROLE_RECEIPT_SHA256),
        ] {
            if !spark && role == "spark" {
                continue;
            }
            let dir = roles.join(role);
            let receipt = fs::read(dir.join("link-receipt.json"))?;
            ensure!(format!("{:x}", Sha256::digest(&receipt)) == digest, "{role}: unqualified role link receipt");
            let link: Value = serde_json::from_slice(&receipt)?;
            let image = fs::read(dir.join("libqwen4moe_expert_table.so"))?;
            let manifest = fs::read(dir.join("PROGRAMS.json"))?;
            ensure!(
                image.get(..6) == Some(b"\x7fELF\x02\x01")
                    && image.get(16..18) == Some(&3u16.to_le_bytes())
                    && image.get(18..20) == Some(&machine.to_le_bytes())
                    && link["package"] == "qwen4moe:fp8"
                    && link["role"] == role
                    && link["host"] == host
                    && link["sm"] == sm
                    && link["inventory_sha256"] == source_hash
                    && link["library_sha256"] == format!("{:x}", Sha256::digest(image))
                    && link["manifest_sha256"] == format!("{:x}", Sha256::digest(&manifest)),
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
        }
        Ok(Self { offline })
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
