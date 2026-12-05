//! Source-bound BF16 coordinator scratch for Qwen4 MoE, supporting both the production
//! union-role `ProgramKit` sidecar (`core/core-receipt.json` bound to `PROGRAMS.json`)
//! and the historical 6f07ec20 standalone export. Physical module residency is measured separately.
use anyhow::{ensure, Context, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

pub(crate) const CORE_RECEIPT_SCHEMA_V2: &str = "qwen4moe.union-core-receipt.v2";
pub(crate) const EXPECTED_CORE_PROGRAMS: usize = 46;

pub(crate) const EXPECTED_CORE_NAMES: [&str; EXPECTED_CORE_PROGRAMS] = [
    "qwen4moe_add",
    "qwen4moe_attn_o_m128",
    "qwen4moe_attn_o_m4096",
    "qwen4moe_attn_o_m64",
    "qwen4moe_attn_post",
    "qwen4moe_attn_post_kv_fp8",
    "qwen4moe_attn_post_kv_i4",
    "qwen4moe_attn_post_kv_i8",
    "qwen4moe_attn_post_kv_i8_i4",
    "qwen4moe_attn_projection_m128",
    "qwen4moe_attn_projection_m4096",
    "qwen4moe_attn_projection_m64",
    "qwen4moe_gdn_commit",
    "qwen4moe_gdn_commit_m128",
    "qwen4moe_gdn_m128",
    "qwen4moe_gdn_m4096",
    "qwen4moe_gdn_m64",
    "qwen4moe_hc_post",
    "qwen4moe_hc_post_pre",
    "qwen4moe_hc_pre",
    "qwen4moe_head",
    "qwen4moe_index_expand",
    "qwen4moe_index_topk_m128",
    "qwen4moe_index_topk_m4096",
    "qwen4moe_index_topk_m64",
    "qwen4moe_mtp_feedback",
    "qwen4moe_ple_commit",
    "qwen4moe_ple_commit_m128",
    "qwen4moe_ple_fp8",
    "qwen4moe_router_scores",
    "qwen4moe_shared",
    "qwen4moe_sparse_gqa_kv_fp8_m128",
    "qwen4moe_sparse_gqa_kv_fp8_m4096",
    "qwen4moe_sparse_gqa_kv_fp8_m64",
    "qwen4moe_sparse_gqa_kv_i4_m128",
    "qwen4moe_sparse_gqa_kv_i4_m4096",
    "qwen4moe_sparse_gqa_kv_i4_m64",
    "qwen4moe_sparse_gqa_kv_i8_i4_m128",
    "qwen4moe_sparse_gqa_kv_i8_i4_m4096",
    "qwen4moe_sparse_gqa_kv_i8_i4_m64",
    "qwen4moe_sparse_gqa_kv_i8_m128",
    "qwen4moe_sparse_gqa_kv_i8_m4096",
    "qwen4moe_sparse_gqa_kv_i8_m64",
    "qwen4moe_sparse_gqa_m128",
    "qwen4moe_sparse_gqa_m4096",
    "qwen4moe_sparse_gqa_m64",
];

pub struct CorePrograms {
    programs: BTreeMap<String, (u64, u64)>,
    receipt_sha256: String,
}

impl CorePrograms {
    pub(super) fn names(&self) -> impl Iterator<Item = &str> {
        self.programs.keys().map(String::as_str)
    }

    pub fn receipt_sha256(&self) -> &str {
        &self.receipt_sha256
    }

    /// Open coordinator BF16 core programs from a production union-role `ProgramKit` sidecar
    /// (`core/core-receipt.json`), verified fail-closed against `kit.json` and sibling `PROGRAMS.json`.
    pub(super) fn open_union(
        kit_root: &Path,
        manifest_value: &Value,
        manifest_sha256: &str,
        kit: &Value,
    ) -> Result<Self> {
        let core_meta = kit["core"].as_object().context("coordinator kit missing core receipt metadata")?;
        ensure!(
            core_meta.get("receipt").and_then(Value::as_str) == Some("core/core-receipt.json")
                && core_meta.get("program_count").and_then(Value::as_u64) == Some(EXPECTED_CORE_PROGRAMS as u64),
            "invalid coordinator core receipt metadata in kit.json"
        );
        let core_bytes =
            fs::read(kit_root.join("core/core-receipt.json")).context("missing core/core-receipt.json")?;
        let receipt_sha = format!("{:x}", Sha256::digest(&core_bytes));
        ensure!(
            core_meta.get("receipt_sha256").and_then(Value::as_str) == Some(receipt_sha.as_str()),
            "core/core-receipt.json SHA-256 mismatch with kit.json"
        );
        let doc: Value = serde_json::from_slice(&core_bytes).context("parse core/core-receipt.json")?;
        ensure!(
            doc["schema"] == CORE_RECEIPT_SCHEMA_V2
                && doc["role"] == "coordinator"
                && doc["sm"] == 120
                && doc["manifest_sha256"] == manifest_sha256
                && doc["library_sha256"] == kit["library_sha256"]
                && doc["expected_core_programs"] == EXPECTED_CORE_PROGRAMS,
            "unqualified union core receipt metadata"
        );
        if let Some(rev) = kit.get("sparkinfer_revision") {
            ensure!(
                doc.get("sparkinfer_revision") == Some(rev)
                    && doc.get("sparkinfer_source_tree_sha256") == kit.get("sparkinfer_source_tree_sha256"),
                "core/core-receipt.json SparkInfer lock mismatch with kit.json"
            );
        }

        let manifest_programs = manifest_value["programs"].as_array().context("PROGRAMS.json programs array")?;
        let mut core_in_manifest = BTreeMap::new();
        for entry in manifest_programs {
            if entry["family"] == "qwen4moe"
                && !entry["name"].as_str().is_some_and(|n| n.starts_with("qwen4moe_fp8_"))
            {
                let name = entry["name"].as_str().context("core program name")?.to_owned();
                ensure!(core_in_manifest.insert(name, entry).is_none(), "duplicate qwen4moe core entry in PROGRAMS.json");
            }
        }
        ensure!(
            core_in_manifest.len() == EXPECTED_CORE_PROGRAMS,
            "sibling PROGRAMS.json carries {} core qwen4moe templates, expected {EXPECTED_CORE_PROGRAMS}",
            core_in_manifest.len()
        );

        let expected_names: BTreeSet<&str> = EXPECTED_CORE_NAMES.into_iter().collect();
        let rows = doc["programs"].as_array().context("core receipt programs array")?;
        ensure!(rows.len() == EXPECTED_CORE_PROGRAMS, "incomplete union core receipt");
        let mut programs = BTreeMap::new();
        for row in rows {
            let name = row["name"].as_str().context("core receipt program name")?;
            ensure!(expected_names.contains(name), "{name}: unexpected Qwen4 MoE core program");
            let expected_op = name.strip_prefix("qwen4moe_").context("core program prefix")?;
            let manifest_entry = core_in_manifest
                .get(name)
                .with_context(|| format!("sibling PROGRAMS.json missing core program {name}"))?;
            let cap = row["capacity_rows"].as_u64().context("core capacity_rows")?;
            let scratch = row["scratch_bytes"].as_u64().context("core scratch_bytes")?;
            let scratch_map = manifest_entry["scratch_bytes_at_capacity"]
                .as_object()
                .context("manifest scratch_bytes_at_capacity")?;
            ensure!(
                scratch_map.is_empty() || scratch_map.len() == 1 && scratch_map.contains_key("scratch"),
                "{name}: unknown scratch owner"
            );
            let manifest_scratch =
                scratch_map.get("scratch").map(|v| v.as_u64().context("scratch bytes")).transpose()?.unwrap_or(0);
            ensure!(
                cap > 0
                    && row["op"] == expected_op
                    && manifest_entry["op"] == expected_op
                    && manifest_entry["capacity_rows"] == cap
                    && manifest_scratch == scratch
                    && manifest_entry["pointers"] == row["pointers"]
                    && manifest_entry["scalars"] == row["scalars"]
                    && manifest_entry["geometry"] == row["geometry"],
                "{name}: core receipt differs from sibling PROGRAMS.json"
            );
            ensure!(programs.insert(name.to_owned(), (cap, scratch)).is_none(), "{name}: duplicate core receipt entry");
        }
        ensure!(programs.len() == EXPECTED_CORE_PROGRAMS, "incomplete union core inventory");
        Ok(Self { programs, receipt_sha256: receipt_sha })
    }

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
        const ABI_DIGEST: &str = "7029bde56aa7ebf94c120aa1cfab8b9cc4b1f529caa5b29a23fa2b8b5778068b";
        const CENSUS_DIGEST: &str = "7985ee35740f40c0dab09aebb190b2081cb6439f407a593ac679b33de9e29c9c";
        let abi = pinned(abi, ABI_DIGEST)?;
        let census = pinned(census, CENSUS_DIGEST)?;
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
        let receipt_sha256 = format!("{:x}", Sha256::digest(format!("{ABI_DIGEST}:{CENSUS_DIGEST}")));
        Ok(Self { programs, receipt_sha256 })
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
        kv_format: cuteafd_core::GqaRowServingLayout,
        prefill: bool,
    ) -> Result<(u64, u64)> {
        // workspace_rows() retains the m4096 program scratch for every prefill
        // slot, even when the admitted unit is only 64 or 128 logical rows.
        let program_rows = if prefill { 4096 } else { rows };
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
            let suffix = kv_format.program_suffix();
            names.extend([
                format!("attn_post{suffix}"),
                "index_expand".into(),
                format!("attn_projection_m{program_rows}"),
                format!("attn_o_m{program_rows}"),
                format!("sparse_gqa{suffix}_m{program_rows}"),
            ]);
        }
        if gdn {
            names.push(format!("gdn_m{program_rows}"));
        }
        if ple {
            names.push("ple_fp8".into());
        }
        if !prefill && rows <= 128 {
            let suffix = if rows == 64 { "" } else { "_m128" };
            if gdn {
                names.push(format!("gdn_commit{suffix}"));
            }
            if ple {
                names.push(format!("ple_commit{suffix}"));
            }
        }
        let read = |op: &str| -> Result<u64> {
            let (cap, bytes) =
                self.programs.get(&format!("qwen4moe_{op}")).with_context(|| format!("missing core {op}"))?;
            ensure!(*cap >= rows as u64, "{op}: core row capacity {cap} below {rows}");
            Ok(*bytes)
        };
        let mut general = 0;
        for n in names {
            general = general.max(read(&n)?);
        }
        let index = if full { read(&format!("index_topk_m{program_rows}"))? } else { 0 };
        Ok((general, index))
    }
}
