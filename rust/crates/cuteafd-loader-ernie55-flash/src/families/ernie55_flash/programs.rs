//! Header-derived active coordinator program contracts: a union image is not
//! a runtime inventory. The exact same rank/format/weight selectors drive
//! pre-weight module loading and the offline placement forecast.
use anyhow::{Context, Result, ensure};
use cuteafd_core::MlaKvLayout;
use cuteafd_ffi::programs::ProgramSpec;
use super::{execution::SELECTOR_SCRATCH, kv::{mla_bms_programs, mla_program_names}};
use std::collections::BTreeSet;

/// The native core table and the native expert modules must match the engine's
/// pinned source. Family and shape checks follow during individual binding.
pub fn validate_coordinator_source(manifest: &serde_json::Value) -> Result<()> {
    let lock: serde_json::Value = serde_json::from_str(include_str!("../../../../../../third_party/sparkinfer.lock.json"))?;
    ensure!(manifest["sparkinfer_revision"] == lock["revision"], "ERNIE program/source mismatch");
    ensure!(manifest["capability"] == serde_json::json!([12, 0]), "ERNIE coordinator programs require SM120");
    Ok(())
}

#[derive(Clone, Copy)]
pub struct Contract {
    pub name: &'static str,
    pub pointers: &'static [&'static str],
    pub scalars: &'static [u8],
    pub geometry: &'static str,
    pub scratch_per_row: u64,
}

impl Contract {
    pub fn validate(self, spec: &ProgramSpec, rows: usize) -> Result<()> {
        ensure!(spec.name == self.name && spec.pointers.iter().map(String::as_str).eq(self.pointers.iter().copied())
            && spec.scalar_kinds == self.scalars && rows > 0 && rows <= spec.capacity_rows as usize,
            "{}: target program ABI/capacity differs from E2", self.name);
        let expected: serde_json::Value = serde_json::from_str(self.geometry)?;
        ensure!(expected.as_object().unwrap().iter().all(|(key, value)| &spec.geometry[key] == value),
            "{}: target program geometry differs from E2", self.name);
        let scratch = self.scratch_per_row * u64::from(spec.capacity_rows);
        ensure!(if scratch == 0 { spec.scratch.is_empty() } else {
            spec.scratch.len() == 1 && spec.scratch.get("scratch") == Some(&scratch)
        }, "{}: target program scratch differs from E2", self.name);
        Ok(())
    }
}

pub const TARGET_CONTRACTS: &[Contract] = &[
    Contract { name: "ernie55f_mhc_pre",
        pointers: &["residual", "fn", "scale", "base", "norm", "post", "comb", "y", "scratch"],
        scalars: b"i", geometry: r#"{"hidden":4096,"eps_outside_sqrt":true,"eps":1e-06,"sinkhorn_iters":20}"#, scratch_per_row: 6400 },
    Contract { name: "ernie55f_mhc_post",
        pointers: &["x", "residual", "prev_post", "prev_comb", "out"],
        scalars: b"i", geometry: r#"{"hidden":4096}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_mhc_post_pre",
        pointers: &["x", "residual", "prev_post", "prev_comb", "fn", "scale", "base", "norm", "residual_out", "post", "comb", "y", "scratch"],
        scalars: b"i", geometry: r#"{"hidden":4096,"eps_outside_sqrt":true,"eps":1e-06,"sinkhorn_iters":20}"#, scratch_per_row: 6400 },
    Contract { name: "ernie55f_mhc_head",
        pointers: &["residual", "fn", "scale", "base", "norm", "collapsed", "out"],
        scalars: b"i", geometry: r#"{"hidden":4096,"eps_outside_sqrt":false,"eps":1e-06}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_swa",
        pointers: &["kv", "norm", "phase", "positions", "slots", "records"],
        scalars: b"i", geometry: r#"{"width":512,"ratio":128}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_pool",
        pointers: &["kv", "gate", "ape", "norm", "phase", "meta", "kv_state", "score_state", "records"],
        scalars: b"i", geometry: r#"{"width":512,"ratio":128}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_commit",
        pointers: &["kv", "gate", "ape", "meta", "kv_state", "score_state"],
        scalars: b"i", geometry: r#"{"width":512,"ratio":128}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_phase_target",
        pointers: &["phase"],
        scalars: b"i", geometry: r#"{"mode":"target"}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_router",
        pointers: &["x", "w0", "w1", "bias", "scale", "ids", "weights", "scratch"],
        scalars: b"i", geometry: r#"{"experts":512,"topk":10}"#, scratch_per_row: 4096 },
    Contract { name: "ernie55f_multimax",
        pointers: &["logits", "ranges", "ts", "out"],
        scalars: b"i", geometry: r#"{"vocab_size":201216}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_hca64",
        pointers: &["q", "positions", "sequence_ids", "compressed_pages", "compressed_cache", "swa_slots", "swa_cache", "sink", "out", "lse", "scratch"],
        scalars: b"ii",
        geometry: r#"{"heads":64,"compress_ratio":128,"window":128,"max_splits":4,"split_chunk":64,"partial_fmt":"fp32","runtime_sm_count":true}"#,
        scratch_per_row: super::execution::HCA_ATTENTION_SCRATCH_PER_ROW_TP1 as u64 },
    Contract { name: "ernie55f_vha_partial_64_512",
        pointers: &["o", "u", "z"],
        scalars: b"i", geometry: r#"{"heads":64,"dim":512}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_vha_apply_64_512",
        pointers: &["o", "v", "z", "positions", "phase", "out"],
        scalars: b"i", geometry: r#"{"heads":64,"dim":512}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_vha_partial_64_256",
        pointers: &["o", "u", "z"],
        scalars: b"i", geometry: r#"{"heads":64,"dim":256}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_vha_apply_64_256",
        pointers: &["o", "v", "z", "out"],
        scalars: b"i", geometry: r#"{"heads":64,"dim":256}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_hca32",
        pointers: &["q", "positions", "sequence_ids", "compressed_pages", "compressed_cache", "swa_slots", "swa_cache", "sink", "out", "lse", "scratch"],
        scalars: b"ii",
        geometry: r#"{"heads":32,"compress_ratio":128,"window":128,"max_splits":4,"split_chunk":64,"partial_fmt":"fp32","runtime_sm_count":true}"#,
        scratch_per_row: super::execution::HCA_ATTENTION_SCRATCH_PER_ROW_TP2 as u64 },
    Contract { name: "ernie55f_vha_partial_32_512",
        pointers: &["o", "u", "z"],
        scalars: b"i", geometry: r#"{"heads":32,"dim":512}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_vha_apply_32_512",
        pointers: &["o", "v", "z", "positions", "phase", "out"],
        scalars: b"i", geometry: r#"{"heads":32,"dim":512}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_vha_partial_32_256",
        pointers: &["o", "u", "z"],
        scalars: b"i", geometry: r#"{"heads":32,"dim":256}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_vha_apply_32_256",
        pointers: &["o", "v", "z", "out"],
        scalars: b"i", geometry: r#"{"heads":32,"dim":256}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_gate4096",
        pointers: &["z", "logits", "out"],
        scalars: b"i", geometry: r#"{"width":4096}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_gate8192",
        pointers: &["z", "logits", "out"],
        scalars: b"i", geometry: r#"{"width":8192}"#, scratch_per_row: 0 },
    Contract { name: "ernie55f_gate16384",
        pointers: &["z", "logits", "out"],
        scalars: b"i", geometry: r#"{"width":16384}"#, scratch_per_row: 0 },
];

/// Wide-decode (`DECODE_ROWS=128`) HCA contracts locked to the split-K decode path across `1..=128`.
pub const WIDE_TARGET_CONTRACTS: &[Contract] = &[
    Contract { name: "ernie55f_hca64_m128",
        pointers: &["q", "positions", "sequence_ids", "compressed_pages", "compressed_cache", "swa_slots", "swa_cache", "sink", "out", "lse", "scratch"],
        scalars: b"ii",
        geometry: r#"{"heads":64,"compress_ratio":128,"window":128,"max_splits":4,"split_chunk":64,"partial_fmt":"fp32","runtime_sm_count":true,"max_rows":128}"#,
        scratch_per_row: super::execution::HCA_ATTENTION_SCRATCH_PER_ROW_TP1 as u64 },
    Contract { name: "ernie55f_hca32_m128",
        pointers: &["q", "positions", "sequence_ids", "compressed_pages", "compressed_cache", "swa_slots", "swa_cache", "sink", "out", "lse", "scratch"],
        scalars: b"ii",
        geometry: r#"{"heads":32,"compress_ratio":128,"window":128,"max_splits":4,"split_chunk":64,"partial_fmt":"fp32","runtime_sm_count":true,"max_rows":128}"#,
        scratch_per_row: super::execution::HCA_ATTENTION_SCRATCH_PER_ROW_TP2 as u64 },
];

pub fn wide_rank_contracts(tp: usize) -> Result<Vec<Contract>> {
    ensure!(matches!(tp, 1 | 2), "ERNIE target requires TP1 or TP2");
    let heads = 64 / tp;
    Ok(WIDE_TARGET_CONTRACTS.iter().copied().filter(|c| c.name == format!("ernie55f_hca{heads}_m128")).collect())
}

/// Select only the actual head geometries of this rank. MLA layers are whole
/// owned on TP2, so their VHA uses 64 heads and never the 32-head variant.
pub fn rank_contracts(tp: usize) -> Result<Vec<Contract>> {
    ensure!(matches!(tp, 1 | 2), "ERNIE target requires TP1 or TP2");
    let heads = 64 / tp;
    Ok(TARGET_CONTRACTS.iter().copied().filter(|c| {
        let name = c.name;
        if name.starts_with("ernie55f_hca") { return name == format!("ernie55f_hca{heads}"); }
        if name.starts_with("ernie55f_vha_") {
            return name.ends_with(&format!("_{heads}_512")) || name.ends_with("_64_256");
        }
        // HCA group output is 8192/TP, MLA output is 16384.
        if name.starts_with("ernie55f_gate") {
            return name == format!("ernie55f_gate{}", 8192 / tp) || name == "ernie55f_gate16384";
        }
        true
    }).collect())
}

/// Draft stages reuse a subset of the target rank's program names.
pub fn draft_contracts(tp: usize) -> Result<Vec<Contract>> {
    Ok(rank_contracts(tp)?.into_iter().filter(|c| {
        matches!(c.name, "ernie55f_mhc_pre" | "ernie55f_mhc_post_pre" | "ernie55f_router")
            || (c.name.starts_with("ernie55f_vha_") && c.name.ends_with("_512"))
            || c.name == format!("ernie55f_gate{}", 8192 / tp)
    }).collect())
}

#[derive(Debug, Clone)]
pub struct MlaContract {
    pub name: String,
    pub pointers: &'static [&'static str],
    pub geometry: serde_json::Value,
}

/// The record writer's operands.
const RANK_PACK_POINTERS: &[&str] = &["q_a", "kv_a", "q_weight", "kv_weight", "positions", "slots", "phase", "q_c", "cache"];
/// A BMS record's pre-pass: the rank pack's normalization and RoPE, leaving the launch's BF16
/// latent `[rows, 512]` and RoPE key `[rows, 64]` for the open-page writer instead of a record.
const BMS_LATENT_POINTERS: &[&str] = &["q_a", "kv_a", "q_weight", "kv_weight", "positions", "phase", "q_c", "latent", "rope"];

/// `geometry` with a BMS record's page fields ([`cuteafd_core::bms_mla_program_geometry`]).
fn with_page(format: MlaKvLayout, mut geometry: serde_json::Value) -> serde_json::Value {
    if let Some(serde_json::Value::Object(page)) = cuteafd_core::bms_mla_program_geometry(format) {
        geometry.as_object_mut().expect("contract geometry is an object").extend(page);
    }
    geometry
}

pub fn mla_contracts(format: MlaKvLayout, stride: usize) -> Vec<MlaContract> {
    let [rank_pack, attention] = mla_program_names(format, stride);
    let record = format.kernel_kv_cache(true);
    let bytes = format.record_bytes();
    let mut contracts = vec![
        if format.is_bms() {
            MlaContract { name: rank_pack, pointers: BMS_LATENT_POINTERS,
                geometry: serde_json::json!({"q_rank":1024,"kv_rank":512,"eps":1e-06,"kv_a_stride":stride}) }
        } else {
            MlaContract { name: rank_pack, pointers: RANK_PACK_POINTERS,
                geometry: serde_json::json!({"q_rank":1024,"kv_rank":512,"eps":1e-06,"record_bytes":bytes,
                    "kv_cache":record,"kv_a_stride":stride}) }
        },
        MlaContract {
            name: attention,
            pointers: &["query","cache","selected","lengths","sink","latent","lse","scratch"],
            geometry: with_page(format, serde_json::json!({"heads":64,"latent":512,"rope":64,"union":2176,"scale":0.0625,
                "record_bytes":bytes,"kv_cache":record,"max_splits":8,"split_chunk":288,
                "partial_fmt":"bf16","runtime_sm_count":true})),
        },
        MlaContract {
            name: "ernie55_mla_phase".into(),
            pointers: &["phase"],
            geometry: serde_json::json!({"theta":8000000,"rope":64,"mode":"plain"}),
        },
        MlaContract {
            name: "ernie55_mla_q_absorb".into(),
            pointers: &["q", "w_uk", "positions", "phase", "query"],
            geometry: serde_json::json!({"heads":64,"nope":192,"rope":64,"latent":512}),
        },
        MlaContract {
            name: "ernie55_index_project".into(),
            pointers: &["x", "q_c", "w_iq", "w_ik", "w_iw", "iq", "ik", "iw"],
            geometry: serde_json::json!({"heads":64,"head_dim":128,"hidden":4096,"q_rank":1024}),
        },
        MlaContract {
            name: "ernie55_index_post".into(),
            pointers: &[
                "iq",
                "ik",
                "iw",
                "k_weight",
                "k_bias",
                "positions",
                "slots",
                "phase",
                "query",
                "weights",
                "cache",
            ],
            geometry: serde_json::json!({"heads":64,"head_dim":128,"rope":64,"eps":1e-06,"record_bytes":132,"page_rows":256}),
        },
        MlaContract {
            name: "ernie55_index_select".into(),
            pointers: &[
                "query",
                "weights",
                "cache",
                "positions",
                "sequence_ids",
                "pages",
                "logits",
                "prefix",
                "values",
                "indices",
                "values_alt",
                "indices_alt",
                "selected",
                "lengths",
            ],
            geometry: serde_json::json!({"heads":64,"page_rows":256,"topk":2048,"window":128,"union":2176,"smem_candidates":8192,"score_chunk":2048,"deterministic":true,"carry_banks":2}),
        },
        MlaContract {
            name: "ernie55_mla_uv".into(),
            pointers: &["latent", "w_uv", "out"],
            geometry: serde_json::json!({"heads":64,"latent":512,"value":256}),
        },
    ];
    // The shared MLA Option (a) programs, at the shared binding's operands and geometry.
    if let (Some(names), Some(owner)) = (mla_bms_programs(format), super::kv::mla_bms_owner(format)) {
        contracts.extend(names.into_iter().zip(cuteafd_core::MlaBmsProgram::ALL).map(|(name, program)|
            MlaContract { name, pointers: program.pointers(), geometry: owner.geometry(program) }));
    }
    contracts
}

/// The ContextSplit prefill gather's operands (record and BMS gathers alike).
const GATHER_POINTERS: &[&str] = &["mla0", "mla1", "idx0", "idx1", "pages", "staged_mla", "staged_index"];

pub fn context_contracts(format: MlaKvLayout) -> Vec<MlaContract> {
    let op = |name: &str, pointers: &'static [&'static str], geometry| MlaContract {
        name: format!("ernie55_context_{name}"), pointers, geometry,
    };
    use serde_json::json;
    vec![
        op("scatter", &["packed_mla", "packed_index", "slots", "mla0", "mla1", "idx0", "idx1"], json!({"page_rows":256, "index_record_bytes":132})),
        op("score", &["query", "weights", "local_cache", "positions", "sequence_ids", "pages",
            "logits", "tile_bounds", "values_alt", "indices_alt", "selected", "prefix"], json!({"page_rows":256,"heads":64,"super_chunk":8192,"index_record_bytes":132})),
        op("fold", &["query", "weights", "cache0", "cache1", "positions", "sequence_ids", "pages",
            "logits", "tile_bounds", "prefix", "values", "indices", "values_alt", "indices_alt", "selected", "lengths"], json!({"page_rows":256,"heads":64,"super_chunk":8192,"index_record_bytes":132})),
        op("partition", &["selected", "lengths", "selected0", "lengths0", "selected1", "lengths1"], json!({"page_rows":256,"union":2176})),
        // A BMS record gathers whole 256-row units (4 pages and their headers): `gather_<tag>`.
        if format.is_bms() {
            op(&format!("gather_{}", format.program_tag()), GATHER_POINTERS, with_page(format,
                json!({"unit_rows":256, "pages_per_unit":4, "index_record_bytes":132, "mode":"context_gather",
                    "unit_stride_bytes": 4 * format.page_bytes(cuteafd_core::MLA_ROPE_DIMS, cuteafd_core::KV_BMS_SEAL_ROWS)})))
        } else {
            op("gather", GATHER_POINTERS, json!({"page_rows":256, "index_record_bytes":132}))
        },
        op("combine", &["o0", "l0", "o1", "l1", "sink", "out"], json!({"heads":64,"has_sink":true})),
        op(&format!("partial_{}", format.program_tag()),
            &["query","cache","selected","lengths","latent","lse","scratch"],
            with_page(format, json!({"record_bytes": format.record_bytes(), "heads":64, "lse_base":2, "has_sink":false, "runtime_sm_count":true, "max_rows":64,
                "partial_fmt":"bf16", "kv_cache":format.kernel_kv_cache(true), "max_splits":8, "split_chunk":288}))),
    ]
}

/// Wide-decode (`DECODE_ROWS=128`) MLA-DSA contracts locked to decode/verify kernels across `1..=128`.
pub fn wide_mla_contracts(format: MlaKvLayout) -> Vec<MlaContract> {
    let record = format.kernel_kv_cache(true);
    let bytes = format.record_bytes();
    vec![
        MlaContract {
            name: format!("ernie55_mla_attention_{}_m128", format.program_tag()),
            pointers: &["query","cache","selected","lengths","sink","latent","lse","scratch"],
            geometry: with_page(format, serde_json::json!({"heads":64,"latent":512,"rope":64,"union":2176,"scale":0.0625,
                "record_bytes":bytes,"kv_cache":record,"max_splits":8,"split_chunk":288,
                "partial_fmt":"bf16","runtime_sm_count":true,"max_rows":128})),
        },
        MlaContract {
            name: "ernie55_index_select_m128".into(),
            pointers: &[
                "query", "weights", "cache", "positions", "sequence_ids", "pages",
                "logits", "prefix", "values", "indices", "values_alt", "indices_alt",
                "selected", "lengths",
            ],
            geometry: serde_json::json!({"heads":64,"page_rows":256,"topk":2048,"window":128,"union":2176,
                "smem_candidates":8192,"score_chunk":2048,"deterministic":true,"carry_banks":2,"max_rows":128}),
        },
    ]
}

pub fn wide_context_contracts(format: MlaKvLayout) -> Vec<MlaContract> {
    let op = |name: &str, pointers: &'static [&'static str], geometry| MlaContract {
        name: format!("ernie55_context_{name}_m128"), pointers, geometry,
    };
    use serde_json::json;
    vec![
        op("score", &["query", "weights", "local_cache", "positions", "sequence_ids", "pages",
            "logits", "tile_bounds", "values_alt", "indices_alt", "selected", "prefix"],
            json!({"page_rows":256,"heads":64,"super_chunk":8192,"index_record_bytes":132,"max_rows":128})),
        op("fold", &["query", "weights", "cache0", "cache1", "positions", "sequence_ids", "pages",
            "logits", "tile_bounds", "prefix", "values", "indices", "values_alt", "indices_alt", "selected", "lengths"],
            json!({"page_rows":256,"heads":64,"super_chunk":8192,"index_record_bytes":132,"max_rows":128})),
        op("partition", &["selected", "lengths", "selected0", "lengths0", "selected1", "lengths1"],
            json!({"page_rows":256,"union":2176})),
        op("combine", &["o0", "l0", "o1", "l1", "sink", "out"], json!({"heads":64,"has_sink":true})),
        op(&format!("partial_{}", format.program_tag()),
            &["query","cache","selected","lengths","latent","lse","scratch"],
            with_page(format, json!({"record_bytes": format.record_bytes(), "heads":64, "lse_base":2, "has_sink":false,
                "runtime_sm_count":true, "max_rows":128, "partial_fmt":"bf16",
                "kv_cache":format.kernel_kv_cache(true), "max_splits":8, "split_chunk":288}))),
    ]
}

impl MlaContract {
    pub fn validate(&self, spec: &ProgramSpec, rows: usize, context: usize) -> Result<()> {
        let base_name = self.name.strip_suffix("_m128").unwrap_or(self.name.as_str());
        let selector = base_name == "ernie55_index_select";
        let attention = base_name.starts_with("ernie55_mla_attention_") || base_name.starts_with("ernie55_context_partial_");
        let phase = base_name == "ernie55_mla_phase";
        // A shared MLA Option (a) program takes the shared binding's scalars (`lli`, `lli`, `li`).
        // The longest matching stem: `mla_bms_seal` is a prefix of `mla_bms_seal_from`.
        let bms = cuteafd_core::MlaBmsProgram::ALL.into_iter()
            .filter(|program| base_name.starts_with(&format!("ernie55_{}_", program.stem())))
            .max_by_key(|program| program.stem().len());
        let bms_kinds = bms.map(cuteafd_core::MlaBmsProgram::scalar_kinds);
        let scalars: &[u8] = match (base_name, &bms_kinds) {
            (_, Some(kinds)) => kinds,
            ("ernie55_context_score", _) => b"iiiii",
            ("ernie55_context_fold", _) => b"iiii",
            ("ernie55_context_scatter" | "ernie55_context_gather", _) => b"ii",
            // The BMS gather copies whole pages: its only scalar is the page count.
            (name, _) if name.starts_with("ernie55_context_gather_") => b"i",
            ("ernie55_index_select", _) => b"iii",
            _ => b"i",
        };
        // A seal launch is page-indexed: no row capacity.
        let bms_seal = bms.is_some_and(|program| program != cuteafd_core::MlaBmsProgram::OpenWrite);
        let capacity = if phase { context } else if bms_seal { 0 } else if self.name.ends_with("_m128") {
            rows.min(128)
        } else if self.name.starts_with("ernie55_context_")
            && !matches!(self.name.as_str(), "ernie55_context_scatter" | "ernie55_context_gather")
            && !self.name.starts_with("ernie55_context_gather_") { rows.min(64) } else { rows };
        ensure!(
            spec.name == self.name
                && spec
                    .pointers
                    .iter()
                    .map(String::as_str)
                    .eq(self.pointers.iter().copied())
                && spec.scalar_kinds
                    == scalars
                && spec.capacity_rows as usize >= capacity,
            "{}: MLA-DSA ABI/capacity mismatch",
            self.name
        );
        let geometry = &self.geometry;
        ensure!(
            geometry
                .as_object()
                .unwrap()
                .iter()
                .all(|(key, value)| spec.geometry.get(key) == Some(value)),
            "{}: MLA-DSA geometry mismatch",
            self.name
        );
        if selector {
            ensure!(
                spec.geometry["max_rows"] == spec.capacity_rows
                    && spec.geometry["max_context"]
                        .as_u64()
                        .is_some_and(|c| c >= context as u64)
                    && spec.scratch.len() == SELECTOR_SCRATCH.len()
                    && SELECTOR_SCRATCH.iter().all(|(n, b)| spec.scratch.get(*n)
                        == Some(&(*b as u64 * u64::from(spec.capacity_rows)))),
                "ERNIE E3 selector capacity/scratch mismatch"
            );
        } else if attention {
            let expected = super::execution::MLA_ATTENTION_SCRATCH_PER_ROW as u64
                * u64::from(spec.capacity_rows);
            ensure!(
                spec.scratch.len() == 1 && spec.scratch.get("scratch") == Some(&expected),
                "{}: MLA-DSA attention scratch mismatch",
                self.name
            );
        } else {
            ensure!(spec.scratch.is_empty(), "{}: unexpected scratch", self.name);
        }
        Ok(())
    }
}

/// The HCA query is selected by the local head split, not the MLA owner.
pub fn hca_query_contract(ranks: usize) -> Result<MlaContract> {
    ensure!(matches!(ranks,1|2), "ERNIE HCA query rank count");
    let heads = 64 / ranks;
    Ok(MlaContract {
        name: format!("ernie55_hca_query_h{heads}"),
        pointers: &["raw", "positions", "phase", "query"],
        geometry: serde_json::json!({"heads":heads,"dim":512,"eps":1e-6,"rope":64}),
    })
}

/// Resolve only a selected entry, including its ABI; unrelated union programs
/// are not interpreted. The runtime also checks the complete linked name table.
fn selected_spec(manifest: &serde_json::Value, name: &str) -> Result<ProgramSpec> {
    let entries = manifest["programs"].as_array().context("ERNIE program inventory")?;
    let mut matches = entries.iter().filter(|entry| entry["name"] == name);
    let entry = matches.next().with_context(|| format!("missing ERNIE program {name}"))?;
    ensure!(matches.next().is_none(), "duplicate ERNIE program {name}");
    Ok(cuteafd_loader_placement::placement::inventory::ProgramEntry::from_manifest(entry)
        .with_context(|| format!("ERNIE selected program {name}"))?.spec)
}

fn add_target(manifest: &serde_json::Value, names: &mut BTreeSet<String>, rank: usize,
    ranks: usize, rows: usize, decode_rows: usize, context: usize, format: MlaKvLayout,
    plan: &super::projections::WeightPlan) -> Result<()> {
    for contract in rank_contracts(ranks)? {
        contract.validate(&selected_spec(manifest, contract.name)?, if contract.name == "ernie55f_phase_target" { context } else { rows })?;
        names.insert(contract.name.into());
    }
    let stride = plan.mla_stride().with_context(|| format!("ERNIE rank {rank} MLA geometry"))?;
    for contract in mla_contracts(format, stride).into_iter().chain([hca_query_contract(ranks)?]) {
        contract.validate(&selected_spec(manifest, &contract.name)?, rows, context)?;
        names.insert(contract.name);
    }
    if decode_rows > 64 {
        for contract in wide_rank_contracts(ranks)? {
            contract.validate(&selected_spec(manifest, contract.name)?, decode_rows)?;
            names.insert(contract.name.into());
        }
        for contract in wide_mla_contracts(format) {
            contract.validate(&selected_spec(manifest, &contract.name)?, decode_rows, context)?;
            names.insert(contract.name);
        }
    }

    Ok(())
}

fn add_draft(manifest: &serde_json::Value, names: &mut BTreeSet<String>,
    ranks: usize, plan: &super::projections::WeightPlan, stage_rows: usize) -> Result<()> {
    use super::fit::{DRAFT_EXPERT_ROWS, draft_tap_rows};
    // The draft's mHC head is bound by Proposal, while stages use the
    // shared native subset. Their names also exist in the target inventory.
    let head = TARGET_CONTRACTS.iter().copied().find(|c| c.name == "ernie55f_mhc_head").unwrap();
    for contract in draft_contracts(ranks)?.into_iter().chain([head]) {
        contract.validate(&selected_spec(manifest, contract.name)?, DRAFT_EXPERT_ROWS)?;
        names.insert(contract.name.into());
    }
    let query = hca_query_contract(ranks)?;
    query.validate(&selected_spec(manifest, &query.name)?, DRAFT_EXPERT_ROWS, 0)?;
    names.insert(query.name);
    names.extend(plan.selected_projection_programs(manifest, draft_tap_rows(stage_rows)?)?);
    Ok(())
}

/// The record programs a launch of `format` loads on ranks of KV-A `strides`, with ContextSplit
/// attention or not.
pub fn record_program_names(format: MlaKvLayout, strides: impl IntoIterator<Item = usize>, context: bool) -> BTreeSet<String> {
    let mut names: BTreeSet<String> = strides.into_iter().flat_map(|stride| mla_contracts(format, stride))
        .map(|contract| contract.name).collect();
    if context { names.extend(context_contracts(format).into_iter().map(|contract| contract.name)); }
    names
}

/// A BMS launch (`i4m`, `i4m:i8`) is refused, naming the absent programs, until its kernels are
/// exported: the writer, the attention reader, the seal and the ContextSplit partial for its record.
fn require_bms_kernels(manifest: &serde_json::Value, cfg: &super::Ernie55FlashConfig, checkpoint: &cuteafd_loader_placement::plan::Checkpoint,
    request: &super::fit::FitRequest) -> Result<()> {
    let format = request.formats.mla;
    if !format.is_bms() { return Ok(()); }
    let ranks = request.gpu_bytes.len();
    let strides = (0..ranks).map(|rank| super::projections::WeightPlan::target(cfg, checkpoint, rank, ranks, request.attention)?
        .mla_stride()).collect::<Result<Vec<_>>>()?;
    let context = request.attention == cuteafd_loader_placement::placement::AttentionPlacement::Context;
    Ok(missing_bms_kernels(manifest, format, &strides, context)?)
}

/// [`require_bms_kernels`] over the manifest's listed names.
fn missing_bms_kernels(manifest: &serde_json::Value, format: MlaKvLayout, strides: &[usize], context: bool)
    -> Result<(), cuteafd_core::BmsKernelsNotExported> {
    let listed: BTreeSet<&str> = manifest["programs"].as_array().map_or(&[][..], Vec::as_slice).iter()
        .filter_map(|entry| entry["name"].as_str()).collect();
    let names: Vec<String> = record_program_names(format, strides.iter().copied(), context).into_iter().collect();
    cuteafd_core::require_bms_exported("ernie55_flash", "MLA_KV_CACHE", format.label(), &names, |name| listed.contains(name))
}

/// Present only in builds that export ERNIE's native live twins.
const LIVE_FAMILY_MARKER: &str = "ernie55f_router_live";

/// Live twins are charged only where live buckets can run: captured graphs
/// with a nonzero reserve, no context split, non-BMS MLA pages, and an ERNIE
/// live export.
fn preloads_live_twins(attention: cuteafd_loader_placement::placement::AttentionPlacement, bms: bool,
    reserve: &[cuteafd_loader_placement::placement::graph_reserve::Resolved], available: &BTreeSet<&str>) -> bool {
    !bms
        && attention != cuteafd_loader_placement::placement::AttentionPlacement::Context
        && reserve.iter().any(|policy| policy.bytes > 0)
        && available.contains(LIVE_FAMILY_MARKER)
}

/// Header-only rank selection reused by offline placement and native startup.
pub struct ActivePrograms {
    pub manifest: std::sync::Arc<serde_json::Value>,
    pub ranks: Vec<cuteafd_loader_placement::placement::inventory::ProgramSet>,
    pub target_prefill: Option<super::projections::PrefillLayout>,
}

pub fn active_programs(cfg: &super::Ernie55FlashConfig, input: &cuteafd_loader_plan::plan::PlanInput,
    request: &super::fit::FitRequest, path: Option<&std::path::Path>) -> Result<ActivePrograms> {
    let path = path.unwrap_or(std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json"));
    let manifest = input.manifest(path).with_context(|| format!("ERNIE active program manifest {}", path.display()))?;
    validate_coordinator_source(&manifest)?;
    let checkpoint = input.checkpoint();
    let ranks = request.gpu_bytes.len();
    let context = request.program_context()?;
    let draft = if request.drafter { Some(input.expert_catalog()?.exl3()
        .context("ERNIE dSpark requires EXL3 expert inventory")?) } else { None };
    let mut selected = Vec::with_capacity(ranks);
    let mut target_prefill = None;
    require_bms_kernels(&manifest, cfg, checkpoint, request)?;
    for rank in 0..ranks {
        let target = super::projections::WeightPlan::target(cfg, checkpoint, rank, ranks, request.attention)?;
        let mut names = BTreeSet::new();
        let decode_rows = request.decode_rows as usize;
        add_target(&manifest, &mut names, rank, ranks, request.stage_rows, decode_rows, context, request.formats.mla, &target)?;
        if request.attention == cuteafd_loader_placement::placement::AttentionPlacement::Context {
            for contract in context_contracts(request.formats.mla) {
                contract.validate(&selected_spec(&manifest, &contract.name)?, request.stage_rows, context)?;
                names.insert(contract.name);
            }
            if decode_rows > 64 {
                for contract in wide_context_contracts(request.formats.mla) {
                    contract.validate(&selected_spec(&manifest, &contract.name)?, decode_rows, context)?;
                    names.insert(contract.name);
                }
            }
        }
        target_prefill = request.target_prefill.map(|config| target.prefill_layout(config, request.stage_rows)).transpose()?;
        let chain_rows = target_prefill.as_ref().map_or(request.stage_rows, |layout| layout.chain_rows(decode_rows));
        names.extend(target.selected_projection_programs_with_chain(&manifest, request.stage_rows, decode_rows, chain_rows)?);
        let target_names = names.clone();
        // Prefill-only programs never participate in live decode capture.
        if let Some(layout) = &target_prefill {
            names.extend(layout.program_names(&manifest)?);
        }
        if let Some(draft) = draft.filter(|_| rank < request.draft_world()) {
            let world = request.draft_world();
            let plan = super::projections::WeightPlan::draft_with_outer(cfg, checkpoint, rank, world, draft, ranks == 2 && world == 1)?;
            add_draft(&manifest, &mut names, world, &plan, request.stage_rows)?;
        }
        // A build with ERNIE live exports preloads the selected exact program
        // twins before the same measured module inventory and allocation-time
        // fit, only where live buckets can run: captured graphs with a nonzero
        // reserve and no context split. Default builds export no ERNIE twins,
        // so overlapping shared (glmf) twins are never loaded for ERNIE there.
        // On-mode runtime still checks every required variant, not just suffixes.
        let entries = manifest["programs"].as_array().context("ERNIE program inventory")?;
        let available: BTreeSet<&str> = entries.iter()
            .filter_map(|entry| entry["name"].as_str()).collect();
        if preloads_live_twins(request.attention, request.formats.mla.is_bms(), &request.graph_reserve, &available) {
            for name in &target_names {
                let live = cuteafd_ffi::live_program_name(name);
                if !available.contains(live.as_str()) { continue; }
                // Native family variants are exact ABI twins; shared projections
                // use their own route-specific (including limited-row) validation
                // at bind. Never admit a malformed native twin into the inventory.
                if name.starts_with("ernie55f_") || name.starts_with("ernie55_") {
                    cuteafd_ffi::validate_live_twin(&selected_spec(&manifest, name)?,
                        &selected_spec(&manifest, &live)?, &[])?;
                }
                names.insert(live);
            }
        }
        // Scratch is already priced by exact target/draft workspace owners.
        // ProgramSet provides only the shared estimated module residency here.
        selected.push(cuteafd_loader_placement::placement::inventory::ProgramSet {
            families: vec!["ernie55_flash".into()], names: names.into_iter().collect(), scratch: Vec::new(),
        });
    }
    Ok(ActivePrograms { manifest, ranks: selected, target_prefill })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A manifest listing `names`, each exported with the contract's ABI and geometry.
    fn manifest(contracts: &[MlaContract]) -> serde_json::Value {
        serde_json::json!({"programs": contracts.iter().map(|c| serde_json::json!({"name": c.name})).collect::<Vec<_>>()})
    }

    #[test]
    fn bms_records_are_refused_until_their_kernels_are_exported() {
        use cuteafd_core::PhysicalKvLayout;
        // Today's PROGRAMS.json: every existing record's programs, no BMS program.
        let installed: Vec<MlaContract> = MlaKvLayout::ALL.iter().flat_map(|&format| [576, 640].into_iter()
            .flat_map(move |stride| mla_contracts(format, stride).into_iter().chain(context_contracts(format)))).collect();
        let today = manifest(&installed);
        for format in MlaKvLayout::ALL.iter().copied() {
            assert_eq!(missing_bms_kernels(&today, format, &[576, 640], true), Ok(()), "{format:?}");
        }
        for format in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8] {
            let tag = format.program_tag();
            let error = missing_bms_kernels(&today, format, &[640], false).unwrap_err();
            assert_eq!(error.missing, [format!("ernie55_mla_attention_{tag}"), "ernie55_mla_bms_latent_s640".into(),
                format!("ernie55_mla_bms_open_write_{tag}"), format!("ernie55_mla_bms_seal_from_{tag}"),
                format!("ernie55_mla_bms_seal_{tag}")].join(", "));
            let text = error.to_string();
            assert!(text.contains(&format!("ernie55_flash MLA_KV_CACHE={} needs BMS kernels this build does not export",
                format.label())) && text.contains("PROGRAMS.json"), "{text}");
            // ContextSplit also names its partial and its page gather; exporting them all clears the
            // refusal.
            let error = missing_bms_kernels(&today, format, &[576], true).unwrap_err();
            assert_eq!(error.missing.split(", ").count(), 7);
            for name in [format!("ernie55_context_partial_{tag}"), format!("ernie55_context_gather_{tag}")] {
                assert!(error.missing.contains(&name), "{}", error.missing);
            }
            let exported: Vec<MlaContract> = installed.iter().cloned().chain(mla_contracts(format, 576))
                .chain(mla_contracts(format, 640)).chain(context_contracts(format)).collect();
            assert_eq!(missing_bms_kernels(&manifest(&exported), format, &[576, 640], true), Ok(()));
        }
    }

    #[test]
    fn bms_contracts_extend_the_writer_and_add_the_seal_only_for_bms_records() {
        use cuteafd_core::PhysicalKvLayout;
        for &format in MlaKvLayout::ALL {
            for stride in [576, 640] {
                let contracts = mla_contracts(format, stride);
                // Existing records keep their eight programs, ABIs and geometry.
                assert_eq!(contracts.len(), 8);
                assert_eq!(contracts[0].pointers, RANK_PACK_POINTERS);
                assert!(contracts.iter().all(|c| c.geometry.get("page_stride_bytes").is_none() && !c.name.contains("bms")));
            }
        }
        for (format, stride, rope) in [(MlaKvLayout::I4m, 27_712, "bf16"), (MlaKvLayout::I4mRopeI8, 23_616, "i8")] {
            let tag = format.program_tag();
            let contracts = mla_contracts(format, 640);
            // The pre-pass replaces the K1 rank pack; the shared open-page writer and both seals follow.
            assert_eq!(contracts.len(), 11);
            assert_eq!((contracts[0].name.as_str(), contracts[0].pointers), ("ernie55_mla_bms_latent_s640", BMS_LATENT_POINTERS));
            let owner = super::super::kv::mla_bms_owner(format).unwrap();
            let shared = [&contracts[8], &contracts[9], &contracts[10]];
            for (contract, (program, stem)) in shared.into_iter().zip(cuteafd_core::MlaBmsProgram::ALL.into_iter()
                .zip(["open_write", "seal", "seal_from"])) {
                assert_eq!((contract.name.as_str(), contract.pointers),
                    (format!("ernie55_mla_bms_{stem}_{tag}").as_str(), program.pointers()));
                assert_eq!(contract.geometry, owner.geometry(program));
            }
            for contract in [&contracts[1]].into_iter().chain(shared) {
                assert_eq!((contract.geometry["page_rows"].as_u64(), contract.geometry["page_stride_bytes"].as_u64()),
                    (Some(64), Some(stride)), "{}", contract.name);
                assert_eq!(contract.geometry["rope_fmt"], rope);
                format.require_program_record(&contract.name, &contract.geometry).unwrap();
            }
            // The sparkinfer exports pass their contracts with the Option (a) scalars (`lli` for
            // the writer and the staging seal, `li` for the launch-row seal) and their exact
            // operands; the pre-Option (a) `li` writer and seal, the GQA seal's operands or
            // another page's geometry do not.
            for (contract, kinds) in shared.into_iter().zip([&b"lli"[..], b"lli", b"li"]) {
                let spec = |pointers: &[&str], scalars: &[u8]| ProgramSpec { name: contract.name.clone(),
                    pointers: pointers.iter().map(|&p| p.into()).collect(), scalar_kinds: scalars.to_vec(),
                    scratch: Default::default(), capacity_rows: 4096, geometry: contract.geometry.clone() };
                contract.validate(&spec(contract.pointers, kinds), 4096, 65536).unwrap();
                assert!(contract.validate(&spec(contract.pointers, b"i"), 4096, 65536).is_err());
                assert!(contract.validate(&spec(contract.pointers, if kinds == b"li" { b"lli" } else { b"li" }), 4096, 65536).is_err());
                assert!(contract.validate(&spec(cuteafd_core::KV_BMS_SEAL_POINTERS, kinds), 4096, 65536).is_err());
                let mut other = spec(contract.pointers, kinds);
                other.geometry["page_stride_bytes"] = 19_520.into();
                assert!(contract.validate(&other, 4096, 65536).is_err());
            }
        }
    }

    #[test]
    fn live_twins_preload_only_with_a_reserve_layer_attention_and_an_ernie_export() {
        use cuteafd_loader_placement::{placement::AttentionPlacement, placement::graph_reserve::Resolved};
        let policy = |bytes| Resolved { bytes, source: "test", base_bytes: bytes, base_source: "test",
            extra_bytes: 0, extra_source: "test", cap_bytes: None, cap_source: "test",
            effective_extra_bytes: 0, growth_headroom: None };
        let ernie: BTreeSet<&str> = ["ernie55f_router", LIVE_FAMILY_MARKER, "dense_trellis_k6_live"].into();
        // A default (glmf-only) build exports overlapping shared twins but no ERNIE twins.
        let glmf: BTreeSet<&str> = ["ernie55f_router", "dense_trellis_k6_live"].into();
        let reserved = [policy(256 << 20), policy(0)];
        assert!(preloads_live_twins(AttentionPlacement::Layers, false, &reserved, &ernie));
        assert!(!preloads_live_twins(AttentionPlacement::Layers, true, &reserved, &ernie));
        assert!(!preloads_live_twins(AttentionPlacement::Layers, false, &reserved, &glmf));
        assert!(!preloads_live_twins(AttentionPlacement::Context, false, &reserved, &ernie));
        assert!(!preloads_live_twins(AttentionPlacement::Layers, false, &[policy(0), policy(0)], &ernie));
        assert!(!preloads_live_twins(AttentionPlacement::Layers, false, &[], &ernie));
    }

    #[test]
    fn mhc_post_pre_contract_matches_abi_and_belongs_to_target_and_draft_ranks() {
        let contract = TARGET_CONTRACTS
            .iter()
            .copied()
            .find(|c| c.name == "ernie55f_mhc_post_pre")
            .expect("ernie55f_mhc_post_pre contract registered");
        assert_eq!(
            contract.pointers,
            &[
                "x",
                "residual",
                "prev_post",
                "prev_comb",
                "fn",
                "scale",
                "base",
                "norm",
                "residual_out",
                "post",
                "comb",
                "y",
                "scratch"
            ]
        );
        assert_eq!(contract.scalars, b"i");
        assert_eq!(contract.scratch_per_row, 6400);

        for tp in [1, 2] {
            let target = rank_contracts(tp).unwrap();
            assert!(target.iter().any(|c| c.name == "ernie55f_mhc_post_pre"));
            assert!(target.iter().any(|c| c.name == "ernie55f_mhc_post"));
            assert!(target.iter().any(|c| c.name == "ernie55f_mhc_pre"));
            let draft = draft_contracts(tp).unwrap();
            assert!(draft.iter().any(|c| c.name == "ernie55f_mhc_post_pre"));
            assert!(draft.iter().any(|c| c.name == "ernie55f_mhc_pre"));
            assert!(!draft.iter().any(|c| c.name == "ernie55f_mhc_post"));
        }

        let capacity = 4096u32;
        let valid = ProgramSpec {
            name: "ernie55f_mhc_post_pre".into(),
            pointers: contract.pointers.iter().map(|&s| s.to_owned()).collect(),
            scalar_kinds: b"i".to_vec(),
            scratch: [("scratch".into(), 6400 * u64::from(capacity))].into(),
            capacity_rows: capacity,
            geometry: serde_json::json!({
                "hidden": 4096,
                "eps_outside_sqrt": true,
                "eps": 1e-6,
                "sinkhorn_iters": 20,
            }),
        };
        assert!(contract.validate(&valid, 2752).is_ok());

        let mut bad_scratch = valid.clone();
        bad_scratch.scratch.insert("scratch".into(), 6400 * u64::from(capacity) - 4);
        assert!(contract.validate(&bad_scratch, 64).is_err());

        let mut bad_eps = valid.clone();
        bad_eps.geometry["eps_outside_sqrt"] = serde_json::json!(false);
        assert!(contract.validate(&bad_eps, 64).is_err());

        let mut swapped = valid.clone();
        swapped.pointers.swap(0, 1);
        assert!(contract.validate(&swapped, 64).is_err());
    }
}
