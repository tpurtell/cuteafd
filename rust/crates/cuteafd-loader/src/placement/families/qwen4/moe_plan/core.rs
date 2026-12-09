//! Source-bound BF16 coordinator scratch for Qwen4 MoE from the union-role `ProgramKit`
//! sidecar (`core/core-receipt.json` bound to `PROGRAMS.json`). Physical module residency is
//! measured separately.
use anyhow::{ensure, Context, Result};
use crate::families::qwen4::resident::{Fp8Projections, Qwen4Representation};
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
pub(crate) const EXPECTED_BMS_CORE_PROGRAMS: usize = 10;
pub(crate) const EXPECTED_RHT128_CORE_PROGRAMS: usize = 3;
pub(crate) const EXPECTED_BMS_RHT128_CORE_PROGRAMS: usize =
    EXPECTED_CORE_PROGRAMS + EXPECTED_BMS_CORE_PROGRAMS + EXPECTED_RHT128_CORE_PROGRAMS;
pub(crate) const LIVE_CORE_PROGRAMS: usize = 74;
pub(crate) const LIVE_BMS_CORE_PROGRAMS: usize = LIVE_CORE_PROGRAMS + EXPECTED_BMS_CORE_PROGRAMS;
pub(crate) const LIVE_BMS_RHT128_CORE_PROGRAMS: usize =
    LIVE_BMS_CORE_PROGRAMS + EXPECTED_RHT128_CORE_PROGRAMS;

pub(crate) const EXPECTED_RHT128_CORE_NAMES: [&str; EXPECTED_RHT128_CORE_PROGRAMS] = [
    "qwen4moe_attn_post_kv_i4mr",
    "qwen4moe_sparse_gqa_kv_i4mr_m4096",
    "qwen4moe_sparse_gqa_kv_i4mr_m64",
];

pub(crate) const EXPECTED_BMS_CORE_NAMES: [&str; EXPECTED_BMS_CORE_PROGRAMS] = [
    "qwen4moe_attn_post_kv_i4m",
    "qwen4moe_attn_post_kv_i8_i4m",
    "qwen4moe_bms_seal_from_kv_i4m",
    "qwen4moe_bms_seal_from_kv_i8_i4m",
    "qwen4moe_bms_seal_kv_i4m",
    "qwen4moe_bms_seal_kv_i8_i4m",
    "qwen4moe_sparse_gqa_kv_i4m_m4096",
    "qwen4moe_sparse_gqa_kv_i4m_m64",
    "qwen4moe_sparse_gqa_kv_i8_i4m_m4096",
    "qwen4moe_sparse_gqa_kv_i8_i4m_m64",
];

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

/// The opt-in FP8 group: FP8-only projection programs (`Fp8Projections::program_stem`) at every
/// capacity and the FP8 head, made from the checkpoint's BF16 weights at load. A kit carries
/// all of them or none; live kits add the decode-capacity twins.
pub(crate) const FP8_PROJECTION_STEMS: [&str; 5] = ["gdn_w8", "gdn_w8in", "gdn_w8out", "attn_projection_w8", "attn_o_w8"];
pub(crate) const EXPECTED_FP8_CORE_PROGRAMS: usize = 1 + FP8_PROJECTION_STEMS.len() * 3;
pub(crate) const LIVE_FP8_CORE_PROGRAMS: usize = FP8_PROJECTION_STEMS.len() * 2;

fn fp8_core_names(live: bool) -> BTreeSet<String> {
    let mut names: BTreeSet<String> = FP8_PROJECTION_STEMS.iter()
        .flat_map(|stem| [64, 128, 4096].map(|cap| format!("qwen4moe_{stem}_m{cap}"))).collect();
    names.insert("qwen4moe_head_fp8".into());
    if live {
        names.extend(FP8_PROJECTION_STEMS.iter()
            .flat_map(|stem| [64, 128].map(|cap| format!("qwen4moe_{stem}_m{cap}_live"))));
    }
    names
}

/// Whether the core program `op` (no `qwen4moe_` prefix, no `_live`) serves `representation`:
/// exactly one variant of each layer projection program and the head the shape holds.
pub(crate) fn representation_selects(op: &str, representation: Qwen4Representation) -> bool {
    if op == "head_fp8" {
        return representation.fp8_head;
    }
    match op.rsplit_once("_m") {
        Some((stem, cap)) if cap.parse::<usize>().is_ok() => match Fp8Projections::stem_base(stem) {
            Some(base) => representation.fp8_projections.program_stem(base) == Some(stem),
            None => true,
        },
        _ => true,
    }
}

const LIVE_CORE_SCHEMA: &str = "qwen4moe.union-core-receipt.v3";

fn live_names(layout: GqaRowServingLayout, capacity: usize, fp8: Fp8Projections) -> BTreeSet<String> {
    let suffix = layout.program_suffix();
    let stem = |base: &str| fp8.program_stem(base).expect("projection program stem");
    ["hc_pre".to_owned(), "hc_post_pre".into(), "hc_post".into(), "ple_fp8".into(), "index_expand".into(),
        format!("attn_post{suffix}"), format!("sparse_gqa{suffix}_m{capacity}"),
        format!("{}_m{capacity}", stem("gdn")), format!("{}_m{capacity}", stem("attn_projection")),
        format!("index_topk_m{capacity}"), format!("{}_m{capacity}", stem("attn_o"))]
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
            "Qwen4 MoE live decode requires decode graphs and a sealed 74-entry (or 84/87-entry BMS) v3 coordinator core");
        let representation = shape.representation;
        if !representation.is_checkpoint() {
            ensure!(self.programs.contains_key("qwen4moe_head_fp8"),
                "Qwen4 MoE FP8 projections/head ({}, head {}) need a coordinator kit with the FP8 core programs",
                representation.fp8_projections, if representation.fp8_head { "fp8" } else { "bf16" });
        }
        let live = if shape.live_core {
            let capacity = crate::families::qwen4::decode_capacity(shape.decode_rows);
            let names = live_names(shape.kv_format, capacity, representation.fp8_projections);
            for name in &names {
                ensure!(self.programs.contains_key(name),
                    "missing required coordinator program {name} for capacity {capacity}, KV {:?}", shape.kv_format);
            }
            names
        } else { BTreeSet::new() };
        Ok(self.programs.keys().map(String::as_str).filter(|name| {
            if name.ends_with("_live") { return live.contains(*name); }
            let op = name.trim_start_matches("qwen4moe_");
            crate::families::qwen4::kv_record_operation_matches(op, shape.kv_format)
                && representation_selects(op, representation)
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

    pub(super) fn contains(&self, name: &str) -> bool {
        self.programs.contains_key(name)
    }

    pub fn receipt_sha256(&self) -> &str {
        &self.receipt_sha256
    }

    #[cfg(test)]
    pub(super) fn with_bms_exports(&self) -> Self {
        let mut programs = self.programs.clone();
        for name in EXPECTED_BMS_CORE_NAMES {
            let cap = if name.ends_with("_m64") || name.contains("_bms_seal_kv_") { 64 } else { 4096 };
            programs.entry(name.to_owned()).or_insert((cap, 0));
        }
        Self { programs, live: self.live, object_digests: self.object_digests.clone(), receipt_sha256: self.receipt_sha256.clone() }
    }

    #[cfg(test)]
    pub(super) fn without_export(&self, name: &str) -> Self {
        let mut programs = self.programs.clone();
        programs.remove(name);
        Self { programs, live: self.live, object_digests: self.object_digests.clone(), receipt_sha256: self.receipt_sha256.clone() }
    }

    #[cfg(test)]
    pub(super) fn with_live_and_bms_exports(&self) -> Self {
        let mut out = self.with_bms_exports();
        for layout in GqaRowServingLayout::ALL.iter().copied().filter(|layout| layout.bms_layout().is_none()) {
            for rows in [64usize, 128] {
                for name in live_names(layout, rows, Fp8Projections::NONE) {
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
    pub(super) fn with_bms_rht128_exports(&self) -> Self {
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
        // The opt-in FP8 group rides on any base inventory; its presence is named by the FP8 head.
        let has_fp8 = manifest_value["programs"].as_array().is_some_and(|rows| rows.iter()
            .any(|row| row["family"] == "qwen4moe" && row["name"] == "qwen4moe_head_fp8"));
        let base_count = |live: bool| count.checked_sub(if !has_fp8 { 0 }
            else if live { EXPECTED_FP8_CORE_PROGRAMS + LIVE_FP8_CORE_PROGRAMS } else { EXPECTED_FP8_CORE_PROGRAMS });
        let live = base_count(true).is_some_and(|base|
            matches!(base, LIVE_CORE_PROGRAMS | LIVE_BMS_CORE_PROGRAMS | LIVE_BMS_RHT128_CORE_PROGRAMS));
        let base = base_count(live).context("core program count below the FP8 group")?;
        let has_rht128 = matches!(base, EXPECTED_BMS_RHT128_CORE_PROGRAMS | LIVE_BMS_RHT128_CORE_PROGRAMS);
        let has_bms = has_rht128
            || base == EXPECTED_CORE_PROGRAMS + EXPECTED_BMS_CORE_PROGRAMS
            || base == LIVE_BMS_CORE_PROGRAMS;
        ensure!(
            core_meta.get("receipt").and_then(Value::as_str) == Some("core/core-receipt.json")
                && (base == EXPECTED_CORE_PROGRAMS || has_bms || live),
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
        if has_bms {
            expected_names.extend(EXPECTED_BMS_CORE_NAMES.into_iter().map(str::to_owned));
        }
        if has_rht128 {
            expected_names.extend(EXPECTED_RHT128_CORE_NAMES.into_iter().map(str::to_owned));
        }
        if live {
            for layout in GqaRowServingLayout::ALL.iter().copied().filter(|layout| layout.bms_layout().is_none()) {
                for rows in [64, 128] { expected_names.extend(live_names(layout, rows, Fp8Projections::NONE)); }
            }
        }
        if has_fp8 {
            expected_names.extend(fp8_core_names(live));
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
        fp8: Fp8Projections,
    ) -> Result<(u64, u64)> {
        let stem = |base: &str| fp8.program_stem(base).expect("projection program stem");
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
                format!("{}_m{program_rows}", stem("attn_projection")),
                format!("{}_m{program_rows}", stem("attn_o")),
                format!("sparse_gqa{suffix}_m{program_rows}"),
            ]);
        }
        if gdn {
            names.push(format!("{}_m{program_rows}", stem("gdn")));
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

    #[test]
    fn open_union_accepts_56_and_84_entry_bms_kits_and_rejects_partial_bms() -> Result<()> {
        use cuteafd_core::{BmsPageLayout, GqaBmsKvLayout, KV_BMS_BLOCK_ROWS, KV_BMS_PAGE_VERSION, KV_BMS_SEAL_ROWS};
        let lock: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../third_party/sparkinfer.lock.json"
        )))?;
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
            let writer_name = format!("qwen4moe_attn_post_kv_{tag}");
            bms_records.insert(writer_name.clone(), json!({
                "name": writer_name,
                "family": "qwen4moe",
                "op": format!("attn_post_kv_{tag}"),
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
                    {"name": "kv_slots", "dtype": "int64", "shape": "[rows]", "role": "in"},
                    {"name": "pool_slots", "dtype": "int64", "shape": "[rows]", "role": "in"},
                    {"name": "kv_cache", "dtype": "uint8", "shape": page_shape, "role": "inout"},
                    {"name": "token_keys", "dtype": "bfloat16", "shape": "[record_slots,128]", "role": "inout"},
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
                    {"name": "staging_slot_stride", "type": "int64"},
                    {"name": "launch_rows_stride", "type": "int64"},
                ],
                "geometry": {
                    "heads": 16, "kv_heads": 2, "head_dim": 256, "page_rows": KV_BMS_SEAL_ROWS,
                    "max_rows": 4096, "kv_format": bms.label(), "kv_cache": bms.label(),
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

        // 1. 56-entry v2 exact+BMS kit opens cleanly.
        let mut records_56 = base_records.clone();
        records_56.extend(bms_records.clone());
        let core_56 = open_synthetic(&records_56, false)?;
        assert!(!core_56.live);
        assert_eq!(core_56.programs.len(), 56);
        for name in EXPECTED_BMS_CORE_NAMES {
            assert!(core_56.contains(name), "56-entry missing {name}");
        }

        // 2. 84-entry v3 live+BMS kit opens cleanly (28 non-BMS live twins, zero BMS live twins).
        let mut records_84 = records_56.clone();
        let mut live_set = BTreeSet::new();
        for layout in GqaRowServingLayout::ALL.iter().copied().filter(|l| l.bms_layout().is_none()) {
            for rows in [64, 128] { live_set.extend(live_names(layout, rows, Fp8Projections::NONE)); }
        }
        assert_eq!(live_set.len(), 28);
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
            records_84.insert(live_name, rec);
        }
        assert_eq!(records_84.len(), 84);
        let core_84 = open_synthetic(&records_84, true)?;
        assert!(core_84.live);
        assert_eq!(core_84.programs.len(), 84);
        for name in EXPECTED_BMS_CORE_NAMES {
            assert!(core_84.contains(name), "84-entry missing {name}");
            assert!(!core_84.contains(&format!("{name}_live")), "BMS must never have live twins");
        }

        // 3. Partial BMS sets (e.g. 55 or 83 entries) fail closed.
        let mut partial_55 = records_56.clone();
        partial_55.remove("qwen4moe_bms_seal_kv_i4m").unwrap();
        assert!(open_synthetic(&partial_55, false).is_err());
        let mut partial_83 = records_84.clone();
        partial_83.remove("qwen4moe_bms_seal_from_kv_i8_i4m").unwrap();
        assert!(open_synthetic(&partial_83, true).is_err());
        Ok(())
    }
}
