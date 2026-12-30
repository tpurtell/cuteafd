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

pub const CORE_RECEIPT_SCHEMA_V2: &str = "qwen4moe.union-core-receipt.v2";
pub const EXPECTED_CORE_PROGRAMS: usize = 51;
pub const EXPECTED_BMS_CORE_PROGRAMS: usize = 10;
pub const EXPECTED_RHT128_CORE_PROGRAMS: usize = 3;
pub const EXPECTED_BMS_RHT128_CORE_PROGRAMS: usize =
    EXPECTED_CORE_PROGRAMS + EXPECTED_BMS_CORE_PROGRAMS + EXPECTED_RHT128_CORE_PROGRAMS;
pub const LIVE_CORE_PROGRAMS: usize = 80;
pub const LIVE_BMS_CORE_PROGRAMS: usize = LIVE_CORE_PROGRAMS + EXPECTED_BMS_CORE_PROGRAMS;
pub const LIVE_BMS_RHT128_CORE_PROGRAMS: usize =
    LIVE_BMS_CORE_PROGRAMS + EXPECTED_RHT128_CORE_PROGRAMS;

/// The MC compact-core (K8/K6 trellis) stage programs (#610): optional in every kit, present
/// as a whole set (with their six decode live twins in a live kit) or not at all.
pub const EXPECTED_COMPACT_CORE_PROGRAMS: usize = 7;
pub const LIVE_COMPACT_CORE_PROGRAMS: usize = 6;
pub const EXPECTED_COMPACT_CORE_NAMES: [&str; EXPECTED_COMPACT_CORE_PROGRAMS] = [
    "qwen4moe_attn_gate",
    "qwen4moe_attn_pack",
    "qwen4moe_gdn_projected_m128",
    "qwen4moe_gdn_projected_m4096",
    "qwen4moe_gdn_projected_m64",
    "qwen4moe_shared_act",
    "qwen4moe_shared_gate",
];
const LIVE_COMPACT_CORE_NAMES: [&str; LIVE_COMPACT_CORE_PROGRAMS] = [
    "qwen4moe_attn_gate_live",
    "qwen4moe_attn_pack_live",
    "qwen4moe_gdn_projected_m128_live",
    "qwen4moe_gdn_projected_m64_live",
    "qwen4moe_shared_act_live",
    "qwen4moe_shared_gate_live",
];

const MTP_NORM: &str = "qwen4moe_mtp_norm";

fn compact_name(name: &str) -> bool {
    let base = name.strip_suffix("_live").unwrap_or(name);
    EXPECTED_COMPACT_CORE_NAMES.contains(&base)
}

/// `(live, bms, rht128)` of a kit's core program count, net of an optional compact set.
fn classify_count(count: usize, compact: bool, mtp_norm: bool) -> Option<(bool, bool, bool)> {
    if mtp_norm && !compact { return None; }
    let exact = count.checked_sub(if compact { EXPECTED_COMPACT_CORE_PROGRAMS + usize::from(mtp_norm) } else { 0 });
    let live = count.checked_sub(if compact { EXPECTED_COMPACT_CORE_PROGRAMS + LIVE_COMPACT_CORE_PROGRAMS + 2 * usize::from(mtp_norm) } else { 0 });
    match (exact, live) {
        (Some(EXPECTED_CORE_PROGRAMS), _) => Some((false, false, false)),
        (Some(n), _) if n == EXPECTED_CORE_PROGRAMS + EXPECTED_BMS_CORE_PROGRAMS => Some((false, true, false)),
        (Some(EXPECTED_BMS_RHT128_CORE_PROGRAMS), _) => Some((false, true, true)),
        (_, Some(LIVE_CORE_PROGRAMS)) => Some((true, false, false)),
        (_, Some(LIVE_BMS_CORE_PROGRAMS)) => Some((true, true, false)),
        (_, Some(LIVE_BMS_RHT128_CORE_PROGRAMS)) => Some((true, true, true)),
        _ => None,
    }
}

pub const EXPECTED_RHT128_CORE_NAMES: [&str; EXPECTED_RHT128_CORE_PROGRAMS] = [
    "qwen4moe_attn_post_c_kv_i4mr",
    "qwen4moe_sparse_gqa_kv_i4mr_m4096",
    "qwen4moe_sparse_gqa_kv_i4mr_m64",
];

pub const EXPECTED_BMS_CORE_NAMES: [&str; EXPECTED_BMS_CORE_PROGRAMS] = [
    "qwen4moe_attn_post_c_kv_i4m",
    "qwen4moe_attn_post_c_kv_i8_i4m",
    "qwen4moe_bms_seal_from_kv_i4m",
    "qwen4moe_bms_seal_from_kv_i8_i4m",
    "qwen4moe_bms_seal_kv_i4m",
    "qwen4moe_bms_seal_kv_i8_i4m",
    "qwen4moe_sparse_gqa_kv_i4m_m4096",
    "qwen4moe_sparse_gqa_kv_i4m_m64",
    "qwen4moe_sparse_gqa_kv_i8_i4m_m4096",
    "qwen4moe_sparse_gqa_kv_i8_i4m_m64",
];

pub const EXPECTED_CORE_NAMES: [&str; EXPECTED_CORE_PROGRAMS] = [
    "qwen4moe_add",
    "qwen4moe_add_post_norm",
    "qwen4moe_attn_o_m128",
    "qwen4moe_attn_o_m4096",
    "qwen4moe_attn_o_m64",
    "qwen4moe_attn_post_c",
    "qwen4moe_attn_post_c_kv_fp8",
    "qwen4moe_attn_post_c_kv_i4",
    "qwen4moe_attn_post_c_kv_i8",
    "qwen4moe_attn_post_c_kv_i8_i4",
    "qwen4moe_attn_projection_m128",
    "qwen4moe_attn_projection_m4096",
    "qwen4moe_attn_projection_m64",
    "qwen4moe_gdn_commit",
    "qwen4moe_gdn_commit_m128",
    "qwen4moe_gdn_m128",
    "qwen4moe_gdn_m4096",
    "qwen4moe_gdn_m64",
    "qwen4moe_hc_normed",
    "qwen4moe_hc_post",
    "qwen4moe_hc_post_pre",
    "qwen4moe_hc_pre",
    "qwen4moe_head",
    "qwen4moe_index_commit",
    "qwen4moe_index_commit_m128",
    "qwen4moe_index_expand",
    "qwen4moe_index_topk_m128",
    "qwen4moe_index_topk_m4096",
    "qwen4moe_index_topk_m64",
    "qwen4moe_mtp_feedback",
    "qwen4moe_ple_commit",
    "qwen4moe_ple_commit_m128",
    "qwen4moe_ple_fp8",
    "qwen4moe_router_partials",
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

pub(super) const LIVE_CORE_SCHEMA: &str = "qwen4moe.union-core-receipt.v3";

pub(super) fn live_names(layout: GqaRowServingLayout, capacity: usize) -> BTreeSet<String> {
    let suffix = layout.program_suffix();
    ["hc_pre".to_owned(), "hc_post_pre".into(), "hc_post".into(), "hc_normed".into(), "ple_fp8".into(), "index_expand".into(),
        format!("attn_post_c{suffix}"), format!("sparse_gqa{suffix}_m{capacity}"),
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
    /// Optional `qwen4moe2` head-split half programs read from the sibling `PROGRAMS.json`
    /// (outside the sealed `qwen4moe` core receipt, #1595).
    head_split: BTreeMap<String, (u64, u64)>,
    pub(super) live: bool,
    /// The kit carries the MC compact-core stage programs.
    compact: bool,
    object_digests: BTreeMap<String, String>,
    receipt_sha256: String,
}

impl CorePrograms {
    /// Verified coordinator core objects loaded for one rank. Routed objects are independently bound.
    /// A compact core view (`compact`) adds the compact-core stage programs, which only it launches.
    pub fn selected_names(&self, shape: &super::Shape, compact: bool) -> Result<BTreeSet<&str>> {
        ensure!(!compact || self.compact, "the Qwen4 MoE program kit has no compact-core stage programs \
            (qwen4moe_gdn_projected / attn_pack / attn_gate / shared_act / shared_gate); install a kit exported \
            from a SparkInfer pin with the #610 stage programs or serve CORE_VIEW=original");
        ensure!(!shape.live_core || shape.graphs && self.live,
            "Qwen4 MoE live decode requires decode graphs and a sealed 80-entry (or 90/93-entry BMS) v3 coordinator core");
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
            if *name == MTP_NORM { return compact && shape.mtp; }
            if compact_name(name) { return compact; }
            let op = name.trim_start_matches("qwen4moe_");
            crate::families::qwen4::kv_record_operation_matches(op, shape.kv_format)
        }).collect())
    }

    /// Match the names and object digests actually selected by the measured coordinator.
    /// PROGRAMS.json is bound to both the core and routed receipts when the kit opens.
    pub(super) fn matches_selection(&self, selected: &cuteafd_loader_placement::placement::ProgramSet, expected: &str) -> bool {
        let mut digest = Sha256::new();
        for name in &selected.names {
            let Some(object) = self.object_digests.get(name) else { return false };
            digest.update(name.as_bytes());
            digest.update([0]);
            digest.update(object.as_bytes());
            digest.update(b"\n");
        }
        format!("{:x}", digest.finalize()) == expected
    }

    pub fn has_head_split(&self, kv_format: GqaRowServingLayout, live: bool) -> bool {
        crate::families::qwen4::head_split::programs_for(
            crate::families::qwen4::config::Qwen4Architecture::Moe,
            kv_format,
            live,
        )
        .iter()
        .all(|name| self.head_split.contains_key(name))
    }

    pub fn require_head_split(&self, kv_format: GqaRowServingLayout, live: bool) -> Result<()> {
        crate::families::qwen4::head_split::check_programs_for(
            crate::families::qwen4::config::Qwen4Architecture::Moe,
            kv_format,
            live,
            |name| self.head_split.contains_key(name),
        )
    }

    pub(super) fn contains(&self, name: &str) -> bool {
        self.programs.contains_key(name)
    }

    pub fn receipt_sha256(&self) -> &str {
        &self.receipt_sha256
    }

    #[cfg(test)]
    pub(crate) fn with_head_split_exports(&self, live: bool) -> Self {
        use crate::families::qwen4::{config::Qwen4Architecture, head_split};
        // Exact SM120 capacity_rows & scratch_bytes_at_capacity from SparkInfer `qwen4moe2` export.
        let verified_entry = |name: &str| -> (u64, u64) {
            let base = name.strip_suffix("_live").unwrap_or(name);
            match base {
                "qwen4moe2_gdn_commit" => (64, 0),
                "qwen4moe2_gdn_m64" => (64, 1_839_104),
                "qwen4moe2_gdn_m4096" => (4096, 192_977_920),
                "qwen4moe2_attn_projection_m64" => (64, 671_744),
                "qwen4moe2_attn_projection_m4096" => (4096, 42_991_616),
                "qwen4moe2_attn_post_c" | "qwen4moe2_attn_post_c_kv_fp8" => (4096, 0),
                "qwen4moe2_sparse_gqa_m64" | "qwen4moe2_sparse_gqa_kv_fp8_m64" => (64, 2_048),
                "qwen4moe2_sparse_gqa_m4096" | "qwen4moe2_sparse_gqa_kv_fp8_m4096" => (4096, 32_768),
                "qwen4moe2_attn_o_m64" => (64, 262_144),
                "qwen4moe2_attn_o_m4096" => (4096, 16_777_216),
                "qwen4moe2_shared" => (4096, 6_299_648),
                other => panic!("unexpected qwen4moe2 program {other}"),
            }
        };
        let mut head_split = self.head_split.clone();
        for layout in [GqaRowServingLayout::Bf16, GqaRowServingLayout::Fp8] {
            for name in head_split::programs_for(Qwen4Architecture::Moe, layout, live) {
                let entry = verified_entry(&name);
                head_split.insert(name, entry);
            }
        }
        Self {
            programs: self.programs.clone(),
            head_split,
            live: self.live || live,
            compact: self.compact,
            object_digests: self.object_digests.clone(),
            receipt_sha256: self.receipt_sha256.clone(),
        }
    }

    #[cfg(test)]
    pub(super) fn with_bms_exports(&self) -> Self {
        let mut programs = self.programs.clone();
        for name in EXPECTED_BMS_CORE_NAMES {
            let cap = if name.ends_with("_m64") || name.contains("_bms_seal_kv_") { 64 } else { 4096 };
            programs.entry(name.to_owned()).or_insert((cap, 0));
        }
        Self { programs, head_split: self.head_split.clone(), live: self.live, compact: self.compact, object_digests: self.object_digests.clone(), receipt_sha256: self.receipt_sha256.clone() }
    }

    #[cfg(test)]
    pub(super) fn without_export(&self, name: &str) -> Self {
        let mut programs = self.programs.clone();
        programs.remove(name);
        let mut head_split = self.head_split.clone();
        head_split.remove(name);
        Self { programs, head_split, live: self.live, compact: self.compact, object_digests: self.object_digests.clone(), receipt_sha256: self.receipt_sha256.clone() }
    }

    /// The kit with the MC compact-core stage programs (their scratch: the GDN layer's at
    /// each capacity, the shared-expert gate/up join at 4096 rows).
    #[cfg(test)]
    pub(super) fn with_compact_exports(&self) -> Self {
        let mut programs = self.programs.clone();
        for name in EXPECTED_COMPACT_CORE_NAMES {
            let entry = match name.strip_prefix("qwen4moe_gdn_projected_") {
                Some(cap) => self.programs[&format!("qwen4moe_gdn_{cap}")],
                None if name == "qwen4moe_shared_act" => (4096, 4096 * 2 * 512 * 2),
                None => (4096, 0),
            };
            programs.insert(name.to_owned(), entry);
        }
        Self { programs, head_split: self.head_split.clone(), live: self.live, compact: true, object_digests: self.object_digests.clone(),
            receipt_sha256: self.receipt_sha256.clone() }
    }

    #[cfg(test)]
    pub(super) fn with_live_and_bms_exports(&self) -> Self {
        let mut out = self.with_bms_exports();
        for layout in GqaRowServingLayout::ALL.iter().copied().filter(|layout| layout.bms_layout().is_none()) {
            for rows in [64usize, 128] {
                for name in live_names(layout, rows) {
                    let base = name.strip_suffix("_live").unwrap();
                    let entry = out.programs.get(base).copied().unwrap_or((rows as u64, 0));
                    out.programs.entry(name).or_insert(entry);
                }
            }
        }
        out.live = true;
        out
    }

    #[cfg(test)]
    pub(crate) fn with_bms_rht128_exports(&self) -> Self {
        let mut out = self.with_bms_exports();
        for name in EXPECTED_RHT128_CORE_NAMES {
            let (cap, scratch) = if name.ends_with("_m64") {
                (64, 2_048)
            } else if name.ends_with("_m4096") {
                (4096, 32_768)
            } else {
                (4096, 0)
            };
            out.programs.entry(name.to_owned()).or_insert((cap, scratch));
        }
        out
    }

    #[cfg(test)]
    pub(super) fn with_live_and_bms_rht128_exports(&self) -> Self {
        let mut out = self.with_live_and_bms_exports();
        for name in EXPECTED_RHT128_CORE_NAMES {
            let (cap, scratch) = if name.ends_with("_m64") {
                (64, 2_048)
            } else if name.ends_with("_m4096") {
                (4096, 32_768)
            } else {
                (4096, 0)
            };
            out.programs.entry(name.to_owned()).or_insert((cap, scratch));
        }
        out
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
        // The compact set is optional and named, so it is read from the sibling manifest.
        let manifest_programs = manifest_value["programs"].as_array().context("PROGRAMS.json programs array")?;
        let compact = manifest_programs.iter().any(|entry| entry["family"] == "qwen4moe"
            && entry["name"].as_str().is_some_and(compact_name));
        let mtp_norm = manifest_programs.iter().any(|entry| entry["family"] == "qwen4moe" && entry["name"] == MTP_NORM);
        let classified = classify_count(count, compact, mtp_norm);
        ensure!(
            core_meta.get("receipt").and_then(Value::as_str) == Some("core/core-receipt.json") && classified.is_some(),
            "invalid coordinator core receipt metadata in kit.json"
        );
        let (live, has_bms, has_rht128) = classified.context("core program count")?;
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
            let lock: Value = serde_json::from_str(include_str!("../../../../../../../../third_party/sparkinfer.lock.json"))?;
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
        if has_bms {
            expected_names.extend(EXPECTED_BMS_CORE_NAMES.into_iter().map(str::to_owned));
        }
        if has_rht128 {
            expected_names.extend(EXPECTED_RHT128_CORE_NAMES.into_iter().map(str::to_owned));
        }
        if compact {
            expected_names.extend(EXPECTED_COMPACT_CORE_NAMES.into_iter().map(str::to_owned));
        }
        if mtp_norm {
            expected_names.insert(MTP_NORM.into());
            if live { expected_names.insert(format!("{MTP_NORM}_live")); }
        }
        if live {
            for layout in GqaRowServingLayout::ALL.iter().copied().filter(|layout| layout.bms_layout().is_none()) {
                for rows in [64, 128] { expected_names.extend(live_names(layout, rows)); }
            }
            if compact { expected_names.extend(LIVE_COMPACT_CORE_NAMES.into_iter().map(str::to_owned)); }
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
            if let Some(entry) = core_in_manifest.get(name) {
                cuteafd_ffi::qwen4::validate_record_entry(name, entry)?;
            }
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
        let mut head_split = BTreeMap::new();
        for entry in manifest_programs.iter().filter(|entry| entry["family"] == "qwen4moe2") {
            let name = entry["name"].as_str().context("qwen4moe2 program name")?.to_owned();
            let cap = entry["capacity_rows"].as_u64().context("qwen4moe2 capacity_rows")?;
            let scratch = core_scratch(&name, entry, false)?;
            ensure!(cap > 0, "{name}: invalid qwen4moe2 capacity_rows");
            if let Some(object) = entry["object_sha256"].as_str() {
                object_digests.insert(name.clone(), object.to_owned());
            }
            ensure!(head_split.insert(name, (cap, scratch)).is_none(), "duplicate qwen4moe2 entry in PROGRAMS.json");
        }
        Ok(Self { programs, head_split, live, compact, object_digests, receipt_sha256: receipt_sha })
    }

    /// General step scratch and independent index-top-k scratch for one rank of
    /// `ATTENTION_PLACEMENT=heads`, matching `WorkspaceFactory::create` (`workspace_scratch_programs`)
    /// across whole shared `qwen4moe_*` ops and `qwen4moe2_*` half ops.
    pub(super) fn workspace_heads(
        &self,
        rows: usize,
        ple: bool,
        mtp_shared: bool,
        kv_format: cuteafd_core::GqaRowServingLayout,
        prefill: bool,
    ) -> Result<(u64, u64)> {
        use crate::families::qwen4::{
            config::Qwen4Architecture, workspace_index_topk_program, workspace_scratch_programs,
            WorkspaceStepLayers,
        };
        let layers = if mtp_shared { WorkspaceStepLayers::HalfAndMtp } else { WorkspaceStepLayers::Half };
        let (names, _) = workspace_scratch_programs(
            Qwen4Architecture::Moe,
            !prefill,
            rows,
            kv_format,
            ple.then_some(true),
            false,
            false,
            layers,
        )?;
        let read = |name: &str| -> Result<u64> {
            let (cap, bytes) = self
                .programs
                .get(name)
                .or_else(|| self.head_split.get(name))
                .with_context(|| format!("missing Qwen4 MoE head-split program {name}"))?;
            ensure!(*cap >= rows as u64, "{name}: row capacity {cap} below {rows}");
            Ok(*bytes)
        };
        let mut general = 0u64;
        for name in &names {
            general = general.max(read(name)?);
        }
        let topk_name = workspace_index_topk_program(Qwen4Architecture::Moe, !prefill, rows);
        let index = read(&topk_name)?;
        Ok((general, index))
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
        compact: bool,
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
        if !prefill {
            // Decode's router parts and the c1 site rest (#552 stage 3).
            names.extend(["router_partials".into(), "hc_normed".into()]);
        }
        if head {
            names.push("head".into());
        }
        if mtp {
            names.push("mtp_feedback".into());
        }
        if full {
            let suffix = kv_format.program_suffix();
            names.extend([
                format!("attn_post_c{suffix}"),
                "index_expand".into(),
                format!("attn_projection_m{program_rows}"),
                format!("attn_o_m{program_rows}"),
                format!("sparse_gqa{suffix}_m{program_rows}"),
            ]);
        }
        if gdn {
            names.push(format!("gdn_m{program_rows}"));
        }
        // A compact view's layers launch the stage programs between their trellis projections;
        // their scratch shares the same step scratch.
        if compact {
            names.extend(["shared_act".into(), "shared_gate".into()]);
            if full { names.extend(["attn_pack".into(), "attn_gate".into()]); }
            if gdn { names.push(format!("gdn_projected_m{program_rows}")); }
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
            if full {
                names.push(format!("index_commit{suffix}"));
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
        let no_owner = "qwen4moe_attn_post_c_kv_fp8_live";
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
        assert!(core.selected_names(&shape, false)?.contains(missing));
        core.programs.remove(missing).context("selected live program in sealed role")?;
        let err = core.selected_names(&shape, false).unwrap_err().to_string();
        assert!(err.contains(missing) && err.contains("capacity 64"), "{err}");
        shape.decode_rows = 128;
        assert!(core.selected_names(&shape, false)?.contains("qwen4moe_sparse_gqa_kv_fp8_m128_live"));
        Ok(())
    }

    #[test]
    fn compact_mtp_norm_requires_a_complete_kit_and_live_twin() {
        for (base, live) in [(51, 80), (61, 90), (64, 93)] {
            assert_eq!(classify_count(base + 8, true, true), classify_count(base + 7, true, false));
            assert_eq!(classify_count(live + 15, true, true), classify_count(live + 13, true, false));
            assert!(classify_count(live + 14, true, true).is_none());
            assert!(classify_count(base + 1, false, true).is_none());
        }
    }

    #[test]
    fn open_union_accepts_61_and_90_entry_bms_kits_and_rejects_partial_bms() -> Result<()> {
        use cuteafd_core::{BmsPageLayout, GqaBmsKvLayout, KV_BMS_BLOCK_ROWS, KV_BMS_PAGE_VERSION, KV_BMS_SEAL_ROWS};
        let lock: Value = serde_json::from_str(include_str!("../../../../../../../../third_party/sparkinfer.lock.json"))?;
        let rev = lock["revision"].as_str().unwrap();
        let tree = lock["source_tree_sha256"].as_str().unwrap();
        let lib_sha = format!("{:x}", Sha256::digest(b"synthetic-coordinator-dso"));
        let core_fixture: Vec<Value> = serde_json::from_str(include_str!(
            "../../../../../../cuteafd-daemon/tests/fixtures/qwen4_moe_core_programs.json"
        ))?;
        let mut base_records: BTreeMap<String, Value> = BTreeMap::new();
        for row in &core_fixture {
            let name = row["name"].as_str().unwrap().to_owned();
            let op = name.strip_prefix("qwen4moe_").unwrap();
            let cap = row["capacity_rows"].as_u64().unwrap();
            let scratch_bytes = row["scratch"].get("scratch").and_then(Value::as_u64);
            let pointers: Vec<Value> = row["pointers"].as_array().unwrap().iter().map(|p| {
                let p = p.as_str().unwrap();
                let role = if p == "scratch" { "scratch" } else { "in" };
                json!({"name": p, "dtype": if p == "scratch" { "uint8" } else { "bfloat16" }, "shape": "[rows]", "role": role})
            }).collect();
            let scalars: Vec<Value> = (0..row["scalar_kinds"].as_str().unwrap().len())
                .map(|i| json!({"name": format!("s{i}"), "type": "int32"}))
                .collect();
            let scratch_map = match scratch_bytes {
                Some(n) if n > 0 => json!({"scratch": n}),
                _ => json!({}),
            };
            base_records.insert(name.clone(), json!({
                "name": name,
                "family": "qwen4moe",
                "op": op,
                "params": {"max_rows": cap},
                "capacity_rows": cap,
                "scratch_bytes_at_capacity": scratch_map,
                "pointers": pointers,
                "scalars": scalars,
                "geometry": row["geometry"],
                "entry": format!("_mlir_cuteafd_{name}__entry"),
                "object_sha256": format!("{:x}", Sha256::digest(format!("obj:{name}"))),
            }));
        }
        let mut bms_records: BTreeMap<String, Value> = BTreeMap::new();
        for bms in [GqaBmsKvLayout::I4m, GqaBmsKvLayout::I8I4m] {
            let tag = bms.program_tag();
            let page = BmsPageLayout::gqa_rows(bms, 2, 256, 256, KV_BMS_SEAL_ROWS);
            let channels = bms.channels(2, 256, 256);
            let page_shape = format!("[pages,{}]", page.stride());
            let staging_shape = format!("[staging_slots,{KV_BMS_SEAL_ROWS},{channels}]");
            let launch_shape = format!("[rows,{channels}]");
            let writer_name = format!("qwen4moe_attn_post_c_kv_{tag}");
            bms_records.insert(writer_name.clone(), json!({
                "name": writer_name,
                "family": "qwen4moe",
                "op": format!("attn_post_c_kv_{tag}"),
                "params": {"max_rows": 4096},
                "capacity_rows": 4096,
                "scratch_bytes_at_capacity": {},
                "pointers": [
                    {"name": "proj", "dtype": "bfloat16", "shape": "[rows,9856]", "role": "in"},
                    {"name": "q_norm", "dtype": "bfloat16", "shape": "[256]", "role": "in"},
                    {"name": "k_norm", "dtype": "bfloat16", "shape": "[256]", "role": "in"},
                    {"name": "iq_norm", "dtype": "bfloat16", "shape": "[128]", "role": "in"},
                    {"name": "ik_norm", "dtype": "bfloat16", "shape": "[128]", "role": "in"},
                    {"name": "rope_positions", "dtype": "int32", "shape": "[rows,3]", "role": "in"},
                    {"name": "block_rope_positions", "dtype": "int32", "shape": "[rows,3]", "role": "in"},
                    {"name": "positions", "dtype": "int64", "shape": "[rows]", "role": "in"},
                    {"name": "kv_slots", "dtype": "int64", "shape": "[rows]", "role": "in"},
                    {"name": "pool_slots", "dtype": "int64", "shape": "[rows]", "role": "in"},
                    {"name": "state_slots", "dtype": "int32", "shape": "[rows]", "role": "in"},
                    {"name": "seq_first", "dtype": "int32", "shape": "[rows]", "role": "in"},
                    {"name": "kv_cache", "dtype": "uint8", "shape": page_shape, "role": "inout"},
                    {"name": "tails", "dtype": "uint8", "shape": "[slots,784]", "role": "inout"},
                    {"name": "replay", "dtype": "bfloat16", "shape": "[replay_rows,128]", "role": "out"},
                    {"name": "index_cache", "dtype": "bfloat16", "shape": "[pool_slots,128]", "role": "inout"},
                    {"name": "query", "dtype": "bfloat16", "shape": "[rows,16,256]", "role": "out"},
                    {"name": "gate", "dtype": "bfloat16", "shape": "[rows,4096]", "role": "out"},
                    {"name": "index_q", "dtype": "bfloat16", "shape": "[rows,4,128]", "role": "out"},
                    {"name": "staging", "dtype": "bfloat16", "shape": staging_shape, "role": "inout"},
                    {"name": "staging_slots", "dtype": "int32", "shape": "[rows]", "role": "in"},
                    {"name": "launch_rows", "dtype": "bfloat16", "shape": launch_shape, "role": "out"},
                ],
                "scalars": [
                    {"name": "rows", "type": "int32"},
                    {"name": "spec", "type": "int32"},
                    {"name": "staging_slot_stride", "type": "int64"},
                    {"name": "launch_rows_stride", "type": "int64"},
                ],
                "geometry": {
                    "heads": 16, "kv_heads": 2, "head_dim": 256, "page_rows": KV_BMS_SEAL_ROWS,
                    "max_rows": 4096, "tail_bytes": 784, "kv_format": bms.label(), "kv_cache": bms.label(),
                    "record_bytes": page.record, "header_bytes": page.header,
                    "page_stride_bytes": page.stride(), "bms_version": KV_BMS_PAGE_VERSION,
                    "kv_bms_page_version": KV_BMS_PAGE_VERSION,
                    "staging_channels": channels, "staging_row_bytes": channels * 2,
                },
                "entry": format!("_mlir_cuteafd_{writer_name}__entry"),
                "object_sha256": format!("{:x}", Sha256::digest(format!("obj:{writer_name}"))),
            }));
            for (rows, route) in [(64u64, "decode"), (4096u64, "prefill")] {
                let reader_name = format!("qwen4moe_sparse_gqa_kv_{tag}_m{rows}");
                bms_records.insert(reader_name.clone(), json!({
                    "name": reader_name,
                    "family": "qwen4moe",
                    "op": format!("sparse_gqa_kv_{tag}_m{rows}"),
                    "params": {"max_rows": rows},
                    "capacity_rows": rows,
                    "scratch_bytes_at_capacity": {"scratch": 16_384u64},
                    "pointers": [
                        {"name": "query", "dtype": "bfloat16", "shape": "[rows,16,256]", "role": "in"},
                        {"name": "kv_cache", "dtype": "uint8", "shape": page_shape, "role": "in"},
                        {"name": "positions", "dtype": "int64", "shape": "[rows]", "role": "in"},
                        {"name": "page_table", "dtype": "int32", "shape": "[rows|1,table_stride]", "role": "in"},
                        {"name": "indices", "dtype": "int32", "shape": "[rows,2112]", "role": "in"},
                        {"name": "out", "dtype": "bfloat16", "shape": "[rows,4096]", "role": "out"},
                        {"name": "scratch", "dtype": "uint8", "shape": "[sparse_gqa_scratch_bytes]", "role": "scratch"},
                    ],
                    "scalars": [
                        {"name": "rows", "type": "int32"}, {"name": "table_width", "type": "int32"},
                        {"name": "table_stride", "type": "int32"}, {"name": "plan_rows", "type": "int32"},
                    ],
                    "geometry": {
                        "heads": 16, "kv_heads": 2, "head_dim": 256, "width": 2112,
                        "page_rows": KV_BMS_SEAL_ROWS, "max_rows": rows, "route": route,
                        "kv_format": bms.label(), "record_bytes": page.record, "header_bytes": page.header,
                        "page_stride_bytes": page.stride(), "bms_version": KV_BMS_PAGE_VERSION,
                    },
                    "entry": format!("_mlir_cuteafd_{reader_name}__entry"),
                    "object_sha256": format!("{:x}", Sha256::digest(format!("obj:{reader_name}"))),
                }));
            }
            for (stem, from, cap) in [("bms_seal", false, 64u64), ("bms_seal_from", true, 4096u64)] {
                let (ptrs, scalars, mode) = cuteafd_core::bms_seal_abi(from);
                let src_shape = if from { launch_shape.clone() } else { staging_shape.clone() };
                let seal_name = format!("qwen4moe_{stem}_kv_{tag}");
                bms_records.insert(seal_name.clone(), json!({
                    "name": seal_name,
                    "family": "qwen4moe",
                    "op": format!("{stem}_kv_{tag}"),
                    "params": {"max_rows": cap},
                    "capacity_rows": cap,
                    "scratch_bytes_at_capacity": {},
                    "pointers": [
                        {"name": ptrs[0], "dtype": "bfloat16", "shape": src_shape, "role": "in"},
                        {"name": ptrs[1], "dtype": "uint8", "shape": page_shape, "role": "inout"},
                        {"name": ptrs[2], "dtype": "int32", "shape": "[count]", "role": "in"},
                        {"name": ptrs[3], "dtype": "int32", "shape": "[count]", "role": "in"},
                    ],
                    "scalars": scalars.iter().map(|&(n, t)| json!({"name": n, "type": t})).collect::<Vec<_>>(),
                    "geometry": {
                        "kv_heads": 2, "k_dim": 256, "v_dim": 256,
                        "kv_format": bms.label(), "kv_cache": bms.label(),
                        "bms_version": KV_BMS_PAGE_VERSION, "kv_bms_page_version": KV_BMS_PAGE_VERSION,
                        "page_rows": KV_BMS_SEAL_ROWS, "block_rows": KV_BMS_BLOCK_ROWS,
                        "record_bytes": page.record, "header_bytes": page.header,
                        "page_stride_bytes": page.stride(),
                        "staging_channels": channels, "staging_row_bytes": channels * 2,
                        "mode": mode,
                    },
                    "entry": format!("_mlir_cuteafd_{seal_name}__entry"),
                    "object_sha256": format!("{:x}", Sha256::digest(format!("obj:{seal_name}"))),
                }));
            }
        }
        assert_eq!(bms_records.len(), EXPECTED_BMS_CORE_PROGRAMS);

        let open_synthetic = |records: &BTreeMap<String, Value>, live: bool| -> Result<CorePrograms> {
            let dir = tempfile::tempdir()?;
            fs::create_dir_all(dir.path().join("core"))?;
            let manifest = json!({"schema": 1, "programs": records.values().cloned().collect::<Vec<_>>()});
            let manifest_bytes = serde_json::to_vec(&manifest)?;
            let manifest_sha = format!("{:x}", Sha256::digest(&manifest_bytes));
            let rows: Vec<Value> = records.iter().map(|(name, rec)| {
                let raw = serde_json::to_string(rec).unwrap();
                let sha = format!("{:x}", Sha256::digest(raw.as_bytes()));
                if live {
                    json!({"name": name, "record_json": raw, "record_sha256": sha})
                } else {
                    json!({
                        "name": name,
                        "op": rec["op"],
                        "capacity_rows": rec["capacity_rows"],
                        "scratch_bytes": rec["scratch_bytes_at_capacity"].get("scratch").and_then(Value::as_u64).unwrap_or(0),
                        "pointers": rec["pointers"],
                        "scalars": rec["scalars"],
                        "geometry": rec["geometry"],
                        "record_sha256": sha,
                    })
                }
            }).collect();
            let core_bytes = serde_json::to_vec(&json!({
                "schema": if live { LIVE_CORE_SCHEMA } else { CORE_RECEIPT_SCHEMA_V2 },
                "role": "coordinator",
                "sm": 120,
                "manifest_sha256": manifest_sha,
                "library_sha256": lib_sha,
                "sparkinfer_revision": rev,
                "sparkinfer_source_tree_sha256": tree,
                "expected_core_programs": records.len(),
                "programs": rows,
            }))?;
            fs::write(dir.path().join("core/core-receipt.json"), &core_bytes)?;
            let receipt_sha = format!("{:x}", Sha256::digest(&core_bytes));
            let kit = json!({
                "library_sha256": lib_sha,
                "sparkinfer_revision": rev,
                "sparkinfer_source_tree_sha256": tree,
                "core": {
                    "receipt": "core/core-receipt.json",
                    "receipt_sha256": receipt_sha,
                    "program_count": records.len(),
                },
            });
            CorePrograms::open_union(dir.path(), &manifest, &manifest_sha, &kit)
        };

        // 1. 61-entry v2 exact+BMS kit opens cleanly.
        let mut records_61 = base_records.clone();
        records_61.extend(bms_records.clone());
        let core_61 = open_synthetic(&records_61, false)?;
        assert!(!core_61.live);
        assert_eq!(core_61.programs.len(), 61);
        for name in EXPECTED_BMS_CORE_NAMES {
            assert!(core_61.contains(name), "61-entry missing {name}");
        }

        // 2. 90-entry v3 live+BMS kit opens cleanly (29 non-BMS live twins, zero BMS live twins).
        let mut records_90 = records_61.clone();
        let mut live_set = BTreeSet::new();
        for layout in GqaRowServingLayout::ALL.iter().copied().filter(|l| l.bms_layout().is_none()) {
            for rows in [64, 128] { live_set.extend(live_names(layout, rows)); }
        }
        assert_eq!(live_set.len(), 29);
        for live_name in live_set {
            let base_name = live_name.strip_suffix("_live").unwrap();
            let mut rec = base_records[base_name].clone();
            rec["name"] = json!(live_name);
            rec["op"] = json!(live_name.strip_prefix("qwen4moe_").unwrap());
            rec["params"]["live_rows"] = json!(true);
            rec["geometry"]["live_rows"] = json!(true);
            rec["pointers"].as_array_mut().unwrap()
                .push(json!({"name": "live_rows_ptr", "dtype": "int32", "shape": "[1]", "role": "in"}));
            rec["entry"] = json!(format!("_mlir_cuteafd_{live_name}__entry"));
            rec["object_sha256"] = json!(format!("{:x}", Sha256::digest(format!("obj:{live_name}"))));
            records_90.insert(live_name, rec);
        }
        assert_eq!(records_90.len(), 90);
        let mut core_90 = open_synthetic(&records_90, true)?;
        assert!(core_90.live);
        assert_eq!(core_90.programs.len(), 90);
        for name in EXPECTED_BMS_CORE_NAMES {
            assert!(core_90.contains(name), "90-entry missing {name}");
            assert!(!core_90.contains(&format!("{name}_live")), "BMS must never have live twins");
        }

        let names = ["qwen4moe_add", "qwen4moe_gdn_m64_live"];
        let selection = cuteafd_loader_placement::placement::ProgramSet::from_names(&["qwen4moe"], names);
        assert_eq!(selection.names.len(), names.len());
        let signed_objects = names.map(|name| records_90[name]["object_sha256"].as_str().unwrap());
        let preimage = format!("{}\0{}\n{}\0{}\n", names[0], signed_objects[0], names[1], signed_objects[1]);
        let expected = format!("{:x}", Sha256::digest(preimage));
        assert!(core_90.matches_selection(&selection, &expected));
        core_90.object_digests.insert(names[1].into(), signed_objects[0].into());
        assert!(!core_90.matches_selection(&selection, &expected));
        core_90.object_digests.remove(names[1]);
        assert!(!core_90.matches_selection(&selection, &expected));

        // 3. Partial BMS sets (e.g. 60 or 89 entries) fail closed.
        let mut partial_60 = records_61.clone();
        partial_60.remove("qwen4moe_bms_seal_kv_i4m").unwrap();
        assert!(open_synthetic(&partial_60, false).is_err());
        let mut partial_89 = records_90.clone();
        partial_89.remove("qwen4moe_bms_seal_from_kv_i8_i4m").unwrap();
        assert!(open_synthetic(&partial_89, true).is_err());
        Ok(())
    }
}
