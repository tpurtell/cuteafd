//! Binds the host-correct standalone expert records to verified physical role library bytes.
use super::super::moe_experts::programs::OfflinePrograms;
use anyhow::{ensure, Context, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, fs, path::Path};

pub struct ExpertPrograms {
    pub(super) offline: OfflinePrograms,
}

impl ExpertPrograms {
    /// The trusted offline inventory and each role link receipt select one host ABI.
    pub fn open(index: &Path, native: &Path, roles: &Path, spark: bool) -> Result<Self> {
        let offline = OfflinePrograms::open_for_roles(index, native, spark)?;
        let source_hash = format!("{:x}", Sha256::digest(fs::read(index)?));
        for (role, host, machine, sm, digest) in [
            ("coordinator", "x86_64", 62_u16, 120, "2744d37df6b7e4206618aa2869851c404423953a2874801346617d26fe6bf193"),
            ("spark", "aarch64", 183, 121, "16c50bdacf376e1b64e7ac5df6cd39dec5faf74a0f50e61cde9469dd81789979"),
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
                !ids.is_empty() && ids.len() == docs.len() && ids.len() == linked.len(),
                "{role}: incomplete role set"
            );
        }
        Ok(Self { offline })
    }
}
