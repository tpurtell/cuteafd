//! Source-bound BF16 coordinator scratch from the 6f07ec20 export. Physical module residency is measured separately.
use anyhow::{ensure, Context, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::Path};

pub struct CorePrograms(BTreeMap<String, (u64, u64)>);

impl CorePrograms {
    /// These two CPU qualification manifests freeze ABI, object bytes and resources for this private recipe.
    pub fn open(abi: &Path, census: &Path, root: &Path) -> Result<Self> {
        fn pinned(path: &Path, digest: &str) -> Result<Value> {
            let bytes = fs::read(path)?;
            ensure!(
                format!("{:x}", Sha256::digest(&bytes)) == digest,
                "unqualified nonexpert manifest {}",
                path.display()
            );
            Ok(serde_json::from_slice(&bytes)?)
        }
        let abi = pinned(abi, "7029bde56aa7ebf94c120aa1cfab8b9cc4b1f529caa5b29a23fa2b8b5778068b")?;
        let census = pinned(census, "7985ee35740f40c0dab09aebb190b2081cb6439f407a593ac679b33de9e29c9c")?;
        let mut programs = BTreeMap::new();
        for entry in census["120"].as_array().context("missing SM120 core exports")? {
            let name = entry["name"].as_str().context("missing program name")?;
            let record: Value = serde_json::from_slice(&fs::read(root.join(format!("{name}.json")))?)?;
            for (ext, key) in [("o", "object_sha256"), ("h", "header_sha256")] {
                let bytes = fs::read(root.join(format!("{name}.{ext}")))?;
                ensure!(entry[key] == format!("{:x}", Sha256::digest(&bytes)), "incorrect SM120 {name}.{ext}");
                if ext == "o" {
                    ensure!(
                        bytes.get(..6) == Some(b"\x7fELF\x02\x01") && bytes.get(18..20) == Some(&62u16.to_le_bytes()),
                        "{name}: incorrect coordinator ELF"
                    );
                }
            }
            ensure!(
                record["name"] == name
                    && record["arch"] == 120
                    && record["object_sha256"] == entry["object_sha256"]
                    && ["capacity_rows", "abi", "geometry", "scratch_bytes"]
                        .iter()
                        .all(|key| record[*key] == abi[name][*key]),
                "{name}: receipt differs from qualified core ABI"
            );
            let scratch = record["scratch_bytes"].as_object().context("missing scratch map")?;
            ensure!(
                scratch.is_empty() || scratch.len() == 1 && scratch.contains_key("scratch"),
                "{name}: unknown scratch owner"
            );
            let bytes = scratch.get("scratch").map(|v| v.as_u64().context("scratch bytes")).transpose()?.unwrap_or(0);
            programs.insert(name.to_owned(), (record["capacity_rows"].as_u64().context("capacity")?, bytes));
        }
        Ok(Self(programs))
    }

    /// The existing executor owns one general scratch and one independent index-top-k scratch per workspace.
    pub(super) fn workspace(
        &self,
        rows: usize,
        full: bool,
        gdn: bool,
        ple: bool,
        head: bool,
        mtp: bool,
    ) -> Result<(u64, u64)> {
        let mut names = vec![
            "hc_pre".into(),
            "hc_post_pre".into(),
            "hc_post".into(),
            "shared".into(),
            "router_scores".into(),
            "add".into(),
        ];
        if head {
            names.push("head".into());
        }
        if mtp {
            names.push("mtp_feedback".into());
        }
        if full {
            names.extend([
                "attn_post_kv_fp8".into(),
                "index_expand".into(),
                format!("attn_projection_m{rows}"),
                format!("attn_o_m{rows}"),
                format!("sparse_gqa_kv_fp8_m{rows}"),
            ]);
        }
        if gdn {
            names.push(format!("gdn_m{rows}"));
        }
        if ple {
            names.push("ple_fp8".into());
        }
        if rows <= 128 {
            let suffix = if rows == 64 { "" } else { "_m128" };
            if gdn {
                names.push(format!("gdn_commit{suffix}"));
            }
            if ple {
                names.push(format!("ple_commit{suffix}"));
            }
        }
        let read = |op: &str| -> Result<u64> {
            let (cap, bytes) = self.0.get(&format!("qwen4moe_{op}")).with_context(|| format!("missing core {op}"))?;
            ensure!(*cap >= rows as u64, "{op}: core row capacity {cap} below {rows}");
            Ok(*bytes)
        };
        let mut general = 0;
        for n in names {
            general = general.max(read(&n)?);
        }
        let index = if full { read(&format!("index_topk_m{rows}"))? } else { 0 };
        Ok((general, index))
    }
}
