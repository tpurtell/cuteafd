//! Source-bound BF16 coordinator scratch for Qwen4 MoE from the union-role `ProgramKit`
//! sidecar (`core/core-receipt.json` bound to `PROGRAMS.json`). Physical module residency is
//! measured separately.
use anyhow::{ensure, Context, Result};
use cuteafd_core::{GqaRowServingLayout, PhysicalKvLayout};
use serde_json::{json, Value};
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

const LIVE_CORE_SCHEMA: &str = "qwen4moe.union-core-receipt.v3";

fn live_names(layout: GqaRowServingLayout, capacity: usize) -> BTreeSet<String> {
    let suffix = layout.program_suffix();
    ["hc_pre".to_owned(), "hc_post_pre".into(), "hc_post".into(), "ple_fp8".into(), "index_expand".into(),
        format!("attn_post{suffix}"), format!("sparse_gqa{suffix}_m{capacity}"),
        format!("gdn_m{capacity}"), format!("attn_projection_m{capacity}"),
        format!("index_topk_m{capacity}"), format!("attn_o_m{capacity}")]
        .into_iter().map(|op| format!("qwen4moe_{op}_live")).collect()
}

fn core_scratch(name: &str, record: &Value, bind_abi: bool) -> Result<u64> {
    let map = record["scratch_bytes_at_capacity"].as_object().context("core scratch_bytes_at_capacity")?;
    ensure!(map.is_empty() || map.len() == 1 && map.contains_key("scratch"), "{name}: unknown scratch owner");
    let bytes = map.get("scratch").map(|v| v.as_u64().context("scratch bytes")).transpose()?;
    if bind_abi {
        let pointers = record["pointers"].as_array().context("core pointers")?;
        let mut scratch = pointers.iter().filter(|p| p["role"] == "scratch" || p["name"] == "scratch");
        ensure!(match (scratch.next(), bytes) {
            (None, None) => true,
            (Some(p), Some(n)) => p["role"] == "scratch" && p["name"] == "scratch" && n > 0 && scratch.next().is_none(),
            _ => false,
        }, "{name}: scratch bytes do not match the signed scratch pointer");
    }
    Ok(bytes.unwrap_or(0))
}

fn live_record(name: &str, row: &Value, record: &Value, manifest: &BTreeMap<String, &Value>, scratch: u64) -> Result<()> {
    // A v3 receipt stores the entire manifest record as its signed preimage. V2 stores individual fields.
    let raw = row["record_json"].as_str().context("live core record digest preimage")?;
    ensure!(row["record_sha256"] == format!("{:x}", Sha256::digest(raw.as_bytes()))
        && serde_json::from_str::<Value>(raw)? == *record, "{name}: core record digest or manifest mismatch");
    ensure!(record["geometry"].is_object() && record["scalars"].is_array(), "{name}: missing core geometry or scalar ABI");
    let object = record["object_sha256"].as_str().context("core object digest")?;
    ensure!(object.len() == 64 && object.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
        && object.bytes().any(|c| c != b'0')
        && record["entry"].as_str().is_some_and(|entry| entry.starts_with(&format!("_mlir_cuteafd_{name}__"))),
        "{name}: invalid core object or entry identity");
    let Some(base_name) = name.strip_suffix("_live") else { return Ok(()); };
    let base = manifest.get(base_name).context("missing exact core twin")?;
    let mut geometry = base["geometry"].as_object().context("exact core geometry")?.clone();
    let mut params = base["params"].as_object().context("exact core params")?.clone();
    let mut pointers = base["pointers"].as_array().context("exact core pointers")?.clone();
    ensure!(geometry.insert("live_rows".into(), true.into()).is_none()
        && params.insert("live_rows".into(), true.into()).is_none(), "{name}: relabeled live core base");
    pointers.push(json!({"name": "live_rows_ptr", "dtype": "int32", "shape": "[1]", "role": "in"}));
    ensure!(record["geometry"] == Value::Object(geometry) && record["params"] == Value::Object(params)
        && record["pointers"] == Value::Array(pointers) && record["scalars"] == base["scalars"]
        && record["capacity_rows"] == base["capacity_rows"]
        && scratch <= core_scratch(base_name, base, true)?,
        "{name}: incompatible live core ABI, capacity, geometry or scratch");
    Ok(())
}

pub struct CorePrograms {
    programs: BTreeMap<String, (u64, u64)>,
    pub(super) live: bool,
    object_digests: BTreeMap<String, String>,
    receipt_sha256: String,
}

impl CorePrograms {
    /// Verified coordinator core objects loaded for one rank. Routed objects are independently bound.
    pub fn selected_names(&self, shape: &super::Shape) -> Result<BTreeSet<&str>> {
        ensure!(!shape.live_core || shape.graphs && self.live,
            "Qwen4 MoE live decode requires decode graphs and a sealed 74-entry v3 coordinator core");
        let live = if shape.live_core {
            let capacity = crate::families::qwen4::decode_capacity(shape.decode_rows);
            let names = live_names(shape.kv_format, capacity);
            for name in &names {
                ensure!(self.programs.contains_key(name),
                    "missing required coordinator program {name} for capacity {capacity}, KV {:?}", shape.kv_format);
            }
            names
        } else { BTreeSet::new() };
        Ok(self.programs.keys().map(String::as_str).filter(|name| {
            if name.ends_with("_live") { return live.contains(*name); }
            let op = name.trim_start_matches("qwen4moe_");
            crate::families::qwen4::kv_record_operation(op).is_none_or(|layout| layout == shape.kv_format)
        }).collect())
    }

    /// Match the names and object digests actually selected by the measured coordinator.
    /// PROGRAMS.json is bound to both the core and routed receipts when the kit opens.
    pub(super) fn has_measured_live_selection(&self, selected: &crate::placement::ProgramSet) -> bool {
        const MEASURED_SELECTION: &str = "cbf41c0b9b9828c5cd6472ec5415281a0964bd4519a1f6249f7203a63acd48d4";
        let mut digest = Sha256::new();
        for name in &selected.names {
            let Some(object) = self.object_digests.get(name) else { return false };
            digest.update(name.as_bytes());
            digest.update([0]);
            digest.update(object.as_bytes());
            digest.update(b"\n");
        }
        self.live && format!("{:x}", digest.finalize()) == MEASURED_SELECTION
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
        let count = usize::try_from(core_meta.get("program_count").and_then(Value::as_u64).context("core program count")?)?;
        let live = count == 74;
        ensure!(
            core_meta.get("receipt").and_then(Value::as_str) == Some("core/core-receipt.json")
                && (count == EXPECTED_CORE_PROGRAMS || live),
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
            doc["schema"] == (if live { LIVE_CORE_SCHEMA } else { CORE_RECEIPT_SCHEMA_V2 })
                && doc["role"] == "coordinator"
                && doc["sm"] == 120
                && doc["manifest_sha256"] == manifest_sha256
                && doc["library_sha256"] == kit["library_sha256"]
                && doc["expected_core_programs"] == count,
            "unqualified union core receipt metadata"
        );
        if live {
            let lock: Value = serde_json::from_str(include_str!(concat!(env!("CARGO_MANIFEST_DIR"),
                "/../../../third_party/sparkinfer.lock.json")))?;
            let revision = lock["revision"].as_str().filter(|s| !s.is_empty()).context("SparkInfer lock revision")?;
            let tree = lock["source_tree_sha256"].as_str().filter(|s| !s.is_empty()).context("SparkInfer lock source tree")?;
            ensure!(kit["sparkinfer_revision"].as_str() == Some(revision)
                && kit["sparkinfer_source_tree_sha256"].as_str() == Some(tree),
                "live coordinator kit differs from the compiled SparkInfer lock");
        }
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
            core_in_manifest.len() == count,
            "sibling PROGRAMS.json carries {} core qwen4moe templates, expected {count}",
            core_in_manifest.len()
        );

        let mut expected_names: BTreeSet<String> = EXPECTED_CORE_NAMES.into_iter().map(str::to_owned).collect();
        if live {
            for layout in GqaRowServingLayout::ALL.iter().copied() {
                for rows in [64, 128] { expected_names.extend(live_names(layout, rows)); }
            }
        }
        let rows = doc["programs"].as_array().context("core receipt programs array")?;
        ensure!(rows.len() == count, "incomplete union core receipt");
        let mut programs = BTreeMap::new();
        if live {
            ensure!(rows.iter().filter_map(|row| row["name"].as_str()).eq(expected_names.iter().map(String::as_str)),
                "live core inventory names or ordering differ");
        }
        for row in rows {
            let name = row["name"].as_str().context("core receipt program name")?;
            ensure!(expected_names.contains(name), "{name}: unexpected Qwen4 MoE core program");
            let expected_op = name.strip_prefix("qwen4moe_").context("core program prefix")?;
            let manifest_entry = core_in_manifest
                .get(name)
                .with_context(|| format!("sibling PROGRAMS.json missing core program {name}"))?;
            let cap = manifest_entry["capacity_rows"].as_u64().context("core capacity_rows")?;
            let manifest_scratch = core_scratch(name, manifest_entry, live)?;
            ensure!(cap > 0 && manifest_entry["op"] == expected_op, "{name}: invalid core capacity or operation");
            if live {
                live_record(name, row, manifest_entry, &core_in_manifest, manifest_scratch)?;
            } else {
                ensure!(row["op"] == expected_op && row["capacity_rows"] == cap && row["scratch_bytes"] == manifest_scratch
                    && manifest_entry["pointers"] == row["pointers"] && manifest_entry["scalars"] == row["scalars"]
                    && manifest_entry["geometry"] == row["geometry"], "{name}: core receipt differs from sibling PROGRAMS.json");
            }
            ensure!(programs.insert(name.to_owned(), (cap, manifest_scratch)).is_none(), "{name}: duplicate core receipt entry");
        }
        ensure!(programs.len() == count, "incomplete union core inventory");
        let mut object_digests = BTreeMap::new();
        if live {
            for entry in manifest_programs.iter().filter(|entry| entry["family"] == "qwen4moe") {
                let name = entry["name"].as_str().context("coordinator program name")?;
                let object = entry["object_sha256"].as_str().context("coordinator object digest")?;
                ensure!(object_digests.insert(name.to_owned(), object.to_owned()).is_none(),
                    "{name}: duplicate coordinator object");
            }
        }
        Ok(Self { programs, live, object_digests, receipt_sha256: receipt_sha })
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a sealed SM120 live coordinator role"]
    fn sealed_live_core_receipt_binds_manifest_fields_and_scratch_owner() -> Result<()> {
        let path = std::path::PathBuf::from(std::env::var("CUTEAFD_QWEN4_MOE_TEST_MANIFEST")?);
        let root = super::super::ProgramKit::beside(&path).context("sealed coordinator kit")?.root;
        let manifest: Value = serde_json::from_slice(&fs::read(path)?)?;
        let receipt: Value = serde_json::from_slice(&fs::read(root.join("core/core-receipt.json"))?)?;
        let entries: BTreeMap<_, _> = manifest["programs"].as_array().unwrap().iter()
            .map(|entry| (entry["name"].as_str().unwrap().to_owned(), entry)).collect();
        let name = "qwen4moe_gdn_m64_live";
        let record = entries[name];
        let row = receipt["programs"].as_array().unwrap().iter().find(|r| r["name"] == name).unwrap();
        let bytes = core_scratch(name, record, true)?;
        assert!(bytes > 0);
        live_record(name, row, record, &entries, bytes)?;
        for field in ["capacity_rows", "scratch_bytes_at_capacity", "pointers", "scalars", "geometry"] {
            let mut changed = record.clone();
            changed.as_object_mut().unwrap().remove(field);
            assert!(live_record(name, row, &changed, &entries, bytes).is_err(), "{field}");
        }
        for invalid in [Value::Null, json!({}), json!({"scratch": 0}), json!({"scratch": "0"})] {
            let mut changed = record.clone();
            changed["scratch_bytes_at_capacity"] = invalid;
            assert!(core_scratch(name, &changed, true).is_err());
        }
        let no_owner = "qwen4moe_attn_post_kv_fp8_live";
        assert_eq!(core_scratch(no_owner, entries[no_owner], true)?, 0);
        let mut changed = entries[no_owner].clone();
        changed["scratch_bytes_at_capacity"] = record["scratch_bytes_at_capacity"].clone();
        assert!(core_scratch(no_owner, &changed, true).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires a sealed SM120 live coordinator role"]
    fn sealed_live_coordinator_requires_both_source_ids() -> Result<()> {
        let manifest = std::path::PathBuf::from(std::env::var("CUTEAFD_QWEN4_MOE_TEST_MANIFEST")?);
        let root = super::super::ProgramKit::beside(&manifest).context("sealed coordinator kit")?.root;
        let bytes = fs::read(manifest)?;
        let digest = format!("{:x}", Sha256::digest(&bytes));
        let manifest = serde_json::from_slice(&bytes)?;
        let kit: Value = serde_json::from_slice(&fs::read(root.join("kit.json"))?)?;
        for field in ["sparkinfer_revision", "sparkinfer_source_tree_sha256"] {
            for value in [None, Some(Value::Null), Some(json!("")), Some(json!(42))] {
                let mut broken = kit.clone();
                if let Some(value) = value {
                    broken[field] = value;
                } else {
                    broken.as_object_mut().unwrap().remove(field);
                }
                let err = CorePrograms::open_union(&root, &manifest, &digest, &broken)
                    .err().context("accepted missing or malformed source identity")?;
                assert!(err.to_string().contains("compiled SparkInfer lock"), "{field}: {err}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a sealed SM120 live coordinator role"]
    fn sealed_live_coordinator_rejects_missing_selected_program() -> Result<()> {
        let manifest = std::path::PathBuf::from(std::env::var("CUTEAFD_QWEN4_MOE_TEST_MANIFEST")?);
        let (_, mut core) = super::super::ProgramKit::beside(&manifest).context("sealed coordinator kit")?.open(false)?;
        let mut shape = super::super::tests::shape();
        shape.live_core = true;
        shape.decode_rows = 64;
        let missing = "qwen4moe_sparse_gqa_kv_fp8_m64_live";
        assert!(core.selected_names(&shape)?.contains(missing));
        core.programs.remove(missing).context("selected live program in sealed role")?;
        let err = core.selected_names(&shape).unwrap_err().to_string();
        assert!(err.contains(missing) && err.contains("capacity 64"), "{err}");
        shape.decode_rows = 128;
        assert!(core.selected_names(&shape)?.contains("qwen4moe_sparse_gqa_kv_fp8_m128_live"));
        Ok(())
    }
}
