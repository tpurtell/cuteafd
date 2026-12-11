//! The Muse Spark coordinator programs the engine binds, by exported name and
//! checked pointer order (fork `b12x/integration/cuteafd/muse.py` and
//! `_muse_attention.py` at the pinned revision; exported by
//! `python/tools/aot/export_b12x_muse_aot.py`). `muse_*` serve 128 query heads
//! (one RTX), `muse2_*` 64 per GPU (head-split TP2); geometry-free programs
//! (norms, gate, router, softcap) exist once per prefix. K6 core projections
//! are bound by package geometry (`shared/dense_trellis.rs`), not here.
use anyhow::{ensure, Result};
use cuteafd_core::{GqaRowKvLayout, GqaRowServingLayout};
use cuteafd_ffi::programs::{Program, Programs};
use std::borrow::Cow;

/// A program's exported name and checked pointer order.
pub(crate) type Required = (String, Cow<'static, [&'static str]>);

/// The full layers' record writer: a BMS full format binds it with the open-page staging
/// operands after its K1 pointers (`bms_kernels::writer_pointers`).
pub(crate) const FULL_WRITER: &str = "qk_norm_nope_full";

/// The full layers' attention readers: a BMS page reads its headers from the page bytes, so
/// their pointers are the K1 programs'.
pub(crate) const FULL_READERS: [&str; 2] = ["attention_full_prefill", "attention_full_decode"];

/// The shared rotary-table builder the sliding layers' tables come from
/// (`rope_tables_bf16` at span 64; `shared/rope.rs`).
pub(crate) const ROPE_TABLES: &str = "muse_rope_s64_plain";

/// (stem without prefix, pointer order). Head-dependent programs exist per prefix.
pub(crate) const POINTWISE: &[(&str, &[&str])] = &[
    ("embed_norm", &["x", "out"]),
    ("input_norm", &["x", "weight", "out"]),
    ("pre_ffn_norm", &["x", "weight", "out"]),
    ("pre_expert_norm", &["x", "weight", "out"]),
    ("post_attn_norm", &["x", "out"]),
    ("post_ffn_norm", &["x", "weight", "out"]),
    ("final_norm", &["x", "weight", "out"]),
    ("residual_gate", &["residual", "x", "alpha", "beta", "out"]),
    ("route_select", &["logits", "bias", "ids", "weights"]),
    ("softcap", &["logits", "out"]),
    ("router", &["x", "weight", "out"]),
    // Expert-width rows -> the shared FP8 K32 Spark wire (E 4096).
    ("expert_input_quant", &["source_ptr", "values_ptr", "scale_rows_ptr", "scale_mma_ptr"]),
    // Partials -> combined expert rows (rank sum, post-expert norm, weight, top-k sum), per reply format;
    // `rank_regions` is an i64 device table of each rank's region base (contract addendum 2026-11-01).
    ("tp_combine_bf16", &["rank_regions", "row_map", "weights", "norm", "out"]),
    ("tp_combine_nvfp4", &["rank_regions", "row_map", "weights", "norm", "out"]),
    ("tp_combine_fp8", &["rank_regions", "row_map", "weights", "norm", "out"]),
];

pub(crate) const PER_HEADS: &[(&str, &[&str])] = &[
    // q plus each row's K|V record at kv_dst + kv_slots[row] * R (contract addendum 2026-10-31).
    // cos/sin: the shared half-width table [P, 32] (contract addendum, rotary tables).
    ("qk_norm_rope_swa", &["q_raw", "k_raw", "v", "positions", "cos", "sin", "kv_slots", "q", "kv_dst"]),
    ("qk_norm_nope_full", &["q_raw", "k_raw", "v", "positions", "cos", "sin", "kv_slots", "q", "kv_dst"]),
    ("attention_output", &["attn", "gate", "out"]),
    // The shared BF16 projection exporter names its weight `w`.
    ("gate_proj", &["x", "w", "out"]),
    ("attention_full_prefill", &["q", "kv_cache", "positions", "page_table", "out", "scratch"]),
    ("attention_full_decode", &["q", "kv_cache", "positions", "page_table", "out", "scratch"]),
    ("attention_swa_prefill", &["q", "kv_step", "ring", "positions", "ring_slots", "seq_first", "out", "scratch"]),
    ("attention_swa_decode", &["q", "kv_step", "ring", "positions", "ring_slots", "seq_first", "out", "scratch"]),
    ("swa_commit", &["kv_step", "ring", "ring_slots", "seq_first"]),
];

/// Every program a bucketed decode section launches (#649), by stem: their
/// `{name}_live` twins are what `live_rows` needs from the package
/// (`python/tools/aot/live_programs/muse.py` exports the same set). Prefill
/// attention, the embedding and final norms, the softcap, the rotary tables and
/// the TP2 combine run outside the bucketed sections.
pub(crate) const SECTION_STEMS: [&str; 16] = ["input_norm", "post_attn_norm", "pre_ffn_norm", "pre_expert_norm",
    "post_ffn_norm", "residual_gate", "router", "route_select", "expert_input_quant", "qk_norm_rope_swa",
    "qk_norm_nope_full", "attention_output", "gate_proj", "attention_full_decode", "attention_swa_decode", "swa_commit"];

/// The program prefix of a coordinator layout: whole heads on one RTX or a TP2 half.
pub(crate) fn prefix(ranks: usize) -> Result<&'static str> {
    match ranks {
        1 => Ok("muse"),
        2 => Ok("muse2"),
        other => anyhow::bail!("Muse Spark coordinators run one RTX or a head-split pair, not {other}"),
    }
}

/// Every program a coordinator rank binds, as (exported name, pointer order).
pub(crate) fn required(ranks: usize) -> Result<Vec<Required>> {
    required_with_format(ranks, cuteafd_core::GqaRowKvLayout::Bf16)
}

pub(crate) fn required_with_format(ranks: usize, format: cuteafd_core::GqaRowKvLayout) -> Result<Vec<Required>> {
    required_with_formats(ranks, format.into(), format.into())
}

/// The layer programs a rank binds by stem. A BMS full format binds its writer and readers
/// under the BMS suffix, the writer with [`crate::shared::bms_kernels::writer_pointers`]; its
/// seal programs bind apart ([`bms_seal_names`], `bms_kernels::bind_seals`).
pub(crate) fn required_with_formats(ranks: usize, full: GqaRowServingLayout,
    sliding: GqaRowServingLayout) -> Result<Vec<Required>> {
    ensure!(!matches!(sliding, GqaRowServingLayout::I4 | GqaRowServingLayout::I8I4) && sliding.bms_layout().is_none(),
        "Muse SWA may not contain i4");
    let head = prefix(ranks)?;
    Ok(POINTWISE.iter().map(|(stem, pointers)| (format!("muse_{stem}"), Cow::Borrowed(*pointers)))
        .chain(PER_HEADS.iter().map(|(stem, pointers)| {
            let pointers = if *stem == FULL_WRITER && full.bms_layout().is_some() {
                Cow::Owned(crate::shared::bms_kernels::writer_pointers(pointers))
            } else { Cow::Borrowed(*pointers) };
            (name_for_formats(head, stem, full, sliding).expect("catalogued per-heads program"), pointers)
        })).collect())
}

/// The staging and launch-row seal programs a BMS full format launches on a rank of `ranks`
/// (`None` otherwise).
pub(crate) fn bms_seal_names(ranks: usize, full: GqaRowServingLayout) -> Result<Option<[String; 2]>> {
    let head = prefix(ranks)?;
    Ok(full.bms_layout().map(|bms| crate::shared::bms_kernels::seal_names(head, bms.program_suffix())))
}

/// Every BMS program a rank of `ranks` needs for `full` (none for a non-BMS format): the full
/// layers' writer and readers under the BMS suffix, then both seals. The launch refuses unless the
/// manifest exports all of them (`bms_kernels::require_exported`).
pub(crate) fn bms_programs(ranks: usize, full: GqaRowServingLayout) -> Result<Vec<String>> {
    let Some(seals) = bms_seal_names(ranks, full)? else { return Ok(Vec::new()) };
    let head = prefix(ranks)?;
    Ok(std::iter::once(FULL_WRITER).chain(FULL_READERS).map(|stem| format!("{head}_{stem}{}", full.program_suffix()))
        .chain(seals).collect())
}

/// Exact lookup, using the same catalogue and KV suffix as startup binding.
pub(crate) fn name_for(prefix: &str, stem: &str, format: GqaRowKvLayout) -> Option<String> {
    name_for_formats(prefix, stem, format.into(), format.into())
}

pub(crate) fn name_for_formats(prefix: &str, stem: &str, full: GqaRowServingLayout,
    sliding: GqaRowServingLayout) -> Option<String> {
    if POINTWISE.iter().any(|(name, _)| *name == stem) {
        Some(format!("muse_{stem}"))
    } else if PER_HEADS.iter().any(|(name, _)| *name == stem) {
        let suffix = match cuteafd_core::coordinator_programs::muse_kv_stem_is_swa(stem) {
            Some(true) => sliding.program_suffix(),
            Some(false) => full.program_suffix(),
            None => "",
        };
        Some(format!("{prefix}_{stem}{suffix}"))
    } else { None }
}

/// Per-row split-K geometry read from a Muse attention program's manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AttentionSplitContract {
    pub max_splits: usize,
    pub split_chunk: usize,
}

impl Default for AttentionSplitContract {
    fn default() -> Self { Self { max_splits: 1, split_chunk: 0 } }
}

/// Validate and extract the per-row split-K contract from a Muse attention
/// program's exported `geometry`. Prefill stays single-split; decode allows
/// `max_splits == 1` (unsplit) or `2..=32` with positive `split_chunk` and
/// `per_row_splits == true` (clamped to `ceil(window / split_chunk)` for SWA).
pub(crate) fn validate_attention_splits(name: &str, stem: &str, geometry: &serde_json::Value)
    -> Result<AttentionSplitContract> {
    use cuteafd_loader::families::muse_spark::lane::ATTENTION_DECODE_MAX_SPLITS;
    let max_splits = match geometry.get("max_splits") {
        None | Some(serde_json::Value::Null) => 1usize,
        Some(value) => value.as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| anyhow::anyhow!("{name}: geometry.max_splits must be a positive integer"))?,
    };
    let split_chunk = match geometry.get("split_chunk") {
        None | Some(serde_json::Value::Null) => 0usize,
        Some(value) => value.as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| anyhow::anyhow!("{name}: geometry.split_chunk must be a non-negative integer"))?,
    };
    let per_row = match geometry.get("per_row_splits") {
        None | Some(serde_json::Value::Null) => false,
        Some(serde_json::Value::Bool(flag)) => *flag,
        Some(other) => anyhow::bail!("{name}: geometry.per_row_splits must be boolean, found {other}"),
    };
    let is_decode = matches!(stem, "attention_full_decode" | "attention_swa_decode");
    if !is_decode {
        ensure!(max_splits == 1 && split_chunk == 0 && !per_row,
            "{name}: Muse prefill attention must stay single-split (max_splits={max_splits}, split_chunk={split_chunk}, per_row_splits={per_row})");
        return Ok(AttentionSplitContract::default());
    }
    if max_splits == 1 {
        ensure!(split_chunk == 0 && !per_row,
            "{name}: single-split Muse decode attention cannot set split_chunk={split_chunk} or per_row_splits={per_row}");
        return Ok(AttentionSplitContract::default());
    }
    ensure!((2..=ATTENTION_DECODE_MAX_SPLITS).contains(&max_splits) && split_chunk > 0 && per_row,
        "{name}: split Muse decode attention requires max_splits in 2..={ATTENTION_DECODE_MAX_SPLITS}, split_chunk > 0, and per_row_splits=true (found max_splits={max_splits}, split_chunk={split_chunk}, per_row_splits={per_row})");
    if stem == "attention_swa_decode" {
        if let Some(window) = geometry.get("window").and_then(serde_json::Value::as_u64).filter(|&w| w > 0) {
            let cap = usize::try_from(window)?.div_ceil(split_chunk);
            ensure!(max_splits <= cap,
                "{name}: Muse SWA decode max_splits={max_splits} exceeds ceil(window={window} / split_chunk={split_chunk})={cap}");
        }
    }
    Ok(AttentionSplitContract { max_splits, split_chunk })
}

/// Resolve every required program on the current device: a missing program or
/// a drifted pointer order fails startup before any allocation.
pub(crate) fn bind<'a>(programs: &'a Programs<'a>, ranks: usize) -> Result<Vec<(String, Program<'a>)>> {
    bind_with_format(programs, ranks, cuteafd_core::GqaRowKvLayout::Bf16)
}

pub(crate) fn bind_with_format<'a>(programs: &'a Programs<'a>, ranks: usize,
    format: cuteafd_core::GqaRowKvLayout) -> Result<Vec<(String, Program<'a>)>> {
    bind_with_formats(programs, ranks, format.into(), format.into())
}

pub(crate) fn bind_with_formats<'a>(programs: &'a Programs<'a>, ranks: usize,
    full: GqaRowServingLayout, sliding: GqaRowServingLayout) -> Result<Vec<(String, Program<'a>)>> {
    prefix(ranks)?;
    let heads = 128 / ranks;
    let kv_heads = 16 / ranks;
    required_with_formats(ranks, full, sliding)?.into_iter().map(|(name, pointers)| {
        let stem = name.split_once('_').map(|(_, stem)| stem).unwrap_or_default();
        for base in cuteafd_core::coordinator_programs::MUSE_KV_STEMS {
            if stem == *base || stem.strip_prefix(*base).is_some_and(|suffix| suffix.starts_with("_kv_")) {
                let is_swa = cuteafd_core::coordinator_programs::muse_kv_stem_is_swa(base) == Some(true);
                let format = if is_swa { sliding } else { full };
                ensure!(kv_geometry_matches(&programs.spec(&name)?.geometry, format, heads, kv_heads),
                    "{name}: Muse integer KV geometry differs from retained layout");
                break;
            }
        }
        let program = programs.program(&name, &pointers)?;
        Ok((name, program))
    }).collect()
}

/// Whether a KV program's exported `geometry` stores `format` on a rank of `heads` query and
/// `kv_heads` KV heads. The exported K3 pointer ABI is identical to legacy, but integer
/// geometry names its version, grouping and K/V code widths; a BMS export names its launch
/// value and page (records, headers, stride and page version) instead of the K1 label.
/// BF16 and FP8 programs carry no record geometry.
pub(crate) fn kv_geometry_matches(g: &serde_json::Value, format: GqaRowServingLayout, heads: usize, kv_heads: usize)
    -> bool {
    let Some(layout) = format.integer() else { return true };
    // SparkInfer's `integer_record_layout` names each half's code: a BMS half is `i4m`, a K1
    // half its K1 code (`i8:i4m` keys are `i8`).
    let [k_format, v_format] = match format.bms_layout() {
        Some(bms) => [if bms.key_means() { "i4m" } else { layout.k().label() }, "i4m"],
        None => [layout.k().label(), layout.v().label()],
    };
    let records = g["heads"] == heads && g["kv_heads"] == kv_heads
        && g["record_bytes"] == format.record_bytes(kv_heads, 64)
        && g["kv_layout_version"] == cuteafd_core::KV_INT_LAYOUT_VERSION
        && g["kv_group"] == cuteafd_core::KV_INT_GROUP
        && g["k_format"] == k_format && g["v_format"] == v_format;
    match format.bms_layout() {
        None => records && g["kv_cache"] == layout.label(),
        Some(bms) => {
            let page = cuteafd_core::BmsPageLayout::gqa_rows(bms, kv_heads, 64, 64, PAGE_ROWS);
            records && g["kv_cache"] == bms.label() && g["bms_version"] == cuteafd_core::KV_BMS_PAGE_VERSION
                && g["page_rows"] == page.rows && g["header_bytes"] == page.header && g["page_stride_bytes"] == page.stride()
        }
    }
}

const PAGE_ROWS: usize = super::step::PAGE_ROWS;

#[cfg(test)]
mod tests {
    use super::*;

    fn exported() -> serde_json::Value {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/families/muse_spark/fixtures/exported_abi.json");
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    }

    #[test]
    fn scaled_kv_replaces_only_producers_attention_and_commit() {
        use cuteafd_core::GqaRowKvLayout;
        for ranks in [1, 2] {
            let bf16 = required_with_format(ranks, GqaRowKvLayout::Bf16).unwrap();
            let fp8 = required_with_format(ranks, GqaRowKvLayout::Fp8).unwrap();
            assert_eq!(bf16.len(), fp8.len());
            let mut replaced = 0;
            for ((old, old_pointers), (new, new_pointers)) in bf16.iter().zip(&fp8) {
                assert_eq!(old_pointers, new_pointers);
                if old != new {
                    replaced += 1;
                    assert_eq!(new, &format!("{old}_kv_fp8"));
                }
            }
            assert_eq!(replaced, 7);
        }
    }

    /// BMS full pages bind the full layers' writer and readers under the BMS suffix (the writer
    /// with the staging operands after its K1 pointers) and need the seal: every other program
    /// and pointer list is the K1 `i4` / `i8:i4` one.
    #[test]
    fn bms_formats_name_the_suffixed_writer_readers_and_seal() {
        use cuteafd_core::GqaRowServingLayout::{I4, I4m, I8, I8I4, I8I4m};
        for ranks in [1, 2] {
            let head = prefix(ranks).unwrap();
            for (bms, k1, suffix) in [(I4m, I4, "_kv_i4m"), (I8I4m, I8I4, "_kv_i8_i4m")] {
                assert_eq!(bms_programs(ranks, bms).unwrap(), [format!("{head}_qk_norm_nope_full{suffix}"),
                    format!("{head}_attention_full_prefill{suffix}"), format!("{head}_attention_full_decode{suffix}"),
                    format!("{head}_bms_seal{suffix}"), format!("{head}_bms_seal_from{suffix}")]);
                assert_eq!(bms_seal_names(ranks, bms).unwrap(),
                    Some([format!("{head}_bms_seal{suffix}"), format!("{head}_bms_seal_from{suffix}")]));
                let (bms_set, k1_set) = (required_with_formats(ranks, bms, I8).unwrap(), required_with_formats(ranks, k1, I8).unwrap());
                assert_eq!(bms_set.len(), k1_set.len());
                for ((name, pointers), (k1_name, k1_pointers)) in bms_set.iter().zip(&k1_set) {
                    let stem = k1_name.split_once('_').unwrap().1.strip_suffix(k1.program_suffix());
                    match stem {
                        Some(FULL_WRITER) => {
                            assert_eq!(name, &format!("{head}_{FULL_WRITER}{suffix}"));
                            assert_eq!(*pointers, crate::shared::bms_kernels::writer_pointers(k1_pointers));
                        }
                        Some(stem) if FULL_READERS.contains(&stem) => {
                            assert_eq!(name, &format!("{head}_{stem}{suffix}"));
                            assert_eq!(pointers, k1_pointers);
                        }
                        _ => assert_eq!((name, pointers), (k1_name, k1_pointers)),
                    }
                }
            }
            assert!(required_with_formats(ranks, I8, I4m).is_err(), "rings never take BMS records");
        }
    }

    /// Every existing format keeps its program names and catalogue pointer lists, and needs no
    /// BMS program.
    #[test]
    fn existing_formats_bind_their_unchanged_catalogue() {
        use cuteafd_core::GqaRowServingLayout::{Bf16, Fp8, I4, I8, I8I4};
        for ranks in [1, 2] {
            for full in [Bf16, Fp8, I8, I8I4, I4] {
                for sliding in [Bf16, Fp8, I8] {
                    assert!(bms_programs(ranks, full).unwrap().is_empty() && bms_seal_names(ranks, full).unwrap().is_none());
                    let catalogue = POINTWISE.iter().chain(PER_HEADS).map(|(_, pointers)| *pointers);
                    for ((name, pointers), expected) in required_with_formats(ranks, full, sliding).unwrap().into_iter().zip(catalogue) {
                        assert!(matches!(pointers, Cow::Borrowed(_)), "{name}");
                        assert_eq!(&*pointers, expected, "{name}");
                    }
                }
            }
        }
    }

    /// A BMS export's geometry names its value and page; a K1 export's names its K1 label, so
    /// neither binds for the other. Code names follow SparkInfer's `integer_record_layout`: a BMS
    /// half is `i4m` (`i4m`: both; `i8:i4m`: `i8` keys, `i4m` values).
    #[test]
    fn kv_geometry_binds_only_its_own_records_and_pages() {
        use cuteafd_core::GqaRowServingLayout::{Bf16, I4, I4m, I8I4m};
        let k1 = serde_json::json!({"heads": 64, "kv_heads": 8, "kv_cache": "i4", "record_bytes": I4.record_bytes(8, 64),
            "kv_layout_version": cuteafd_core::KV_INT_LAYOUT_VERSION, "kv_group": 64, "k_format": "i4", "v_format": "i4"});
        assert!(kv_geometry_matches(&k1, I4, 64, 8));
        assert!(!kv_geometry_matches(&k1, I4m, 64, 8));
        let page = cuteafd_core::BmsPageLayout::gqa_rows(cuteafd_core::GqaBmsKvLayout::I4m, 8, 64, 64, 64);
        let mut bms = k1.clone();
        for (key, value) in [("kv_cache", serde_json::json!("i4m")), ("bms_version", serde_json::json!(cuteafd_core::KV_BMS_PAGE_VERSION)),
            ("page_rows", serde_json::json!(64)), ("header_bytes", serde_json::json!(page.header)),
            ("page_stride_bytes", serde_json::json!(page.stride())), ("k_format", serde_json::json!("i4m")),
            ("v_format", serde_json::json!("i4m"))] { bms[key] = value; }
        assert!(kv_geometry_matches(&bms, I4m, 64, 8));
        assert!(!kv_geometry_matches(&bms, I4, 64, 8));
        let mut k1_codes = bms.clone();
        (k1_codes["k_format"], k1_codes["v_format"]) = (serde_json::json!("i4"), serde_json::json!("i4"));
        assert!(!kv_geometry_matches(&k1_codes, I4m, 64, 8), "BMS halves are i4m, not K1 i4");
        let mixed = cuteafd_core::BmsPageLayout::gqa_rows(cuteafd_core::GqaBmsKvLayout::I8I4m, 8, 64, 64, 64);
        let mut i8_i4m = bms.clone();
        for (key, value) in [("kv_cache", serde_json::json!("i8:i4m")), ("record_bytes", serde_json::json!(I8I4m.record_bytes(8, 64))),
            ("header_bytes", serde_json::json!(mixed.header)), ("page_stride_bytes", serde_json::json!(mixed.stride())),
            ("k_format", serde_json::json!("i8")), ("v_format", serde_json::json!("i4m"))] { i8_i4m[key] = value; }
        assert!(kv_geometry_matches(&i8_i4m, I8I4m, 64, 8));
        i8_i4m["v_format"] = serde_json::json!("i4");
        assert!(!kv_geometry_matches(&i8_i4m, I8I4m, 64, 8), "i8:i4m values are i4m");
        bms["page_stride_bytes"] = serde_json::json!(64 * page.record);
        assert!(!kv_geometry_matches(&bms, I4m, 64, 8), "a K1 page stride");
        assert!(kv_geometry_matches(&serde_json::json!({}), Bf16, 64, 8));
    }

    #[test]
    fn rank_lookup_never_falls_back_to_bf16_or_unsplit_attention() {
        use cuteafd_core::GqaRowKvLayout::{Bf16, Fp8};
        assert_eq!(name_for("muse2", "attention_full_decode", Fp8).as_deref(),
            Some("muse2_attention_full_decode_kv_fp8"));
        assert_eq!(name_for("muse2", "attention_full_decode", Bf16).as_deref(),
            Some("muse2_attention_full_decode"));
        assert_eq!(name_for("muse2", "router", Fp8).as_deref(), Some("muse_router"));
        assert!(name_for("muse2", "attention_full_decode_kv_i8", Bf16).is_none());
    }

    #[test]
    fn independent_full_and_swa_formats_select_exact_native_names() {
        for ranks in [1, 2] {
            let prefix = prefix(ranks).unwrap();
            for slide in [GqaRowServingLayout::Bf16, GqaRowServingLayout::Fp8, GqaRowServingLayout::I8] {
                let required = required_with_formats(ranks, GqaRowServingLayout::I8I4, slide).unwrap();
                let selected = |stem: &str| name_for_formats(prefix, stem, GqaRowServingLayout::I8I4, slide).unwrap();
                assert_eq!(selected("qk_norm_nope_full"), format!("{prefix}_qk_norm_nope_full_kv_i8_i4"));
                assert_eq!(selected("attention_full_decode"), format!("{prefix}_attention_full_decode_kv_i8_i4"));
                assert_eq!(selected("qk_norm_rope_swa"), format!("{prefix}_qk_norm_rope_swa{}", slide.program_suffix()));
                assert_eq!(selected("swa_commit"), format!("{prefix}_swa_commit{}", slide.program_suffix()));
                for (name, _) in required { assert!(cuteafd_core::coordinator_programs::muse_kv_program(&name, GqaRowServingLayout::I8I4, slide)); }
            }
            assert!(required_with_formats(ranks, GqaRowServingLayout::I8I4, GqaRowServingLayout::I4).is_err());
            assert!(required_with_formats(ranks, GqaRowServingLayout::I8I4, GqaRowServingLayout::I8I4).is_err());
        }
    }

    #[test]
    fn missing_p3c_program_isolates_only_the_affected_format_and_default_loads_none() {
        for ranks in [1, 2] {
            let pfx = prefix(ranks).unwrap();
            // Build an explicit published set containing all BF16 and FP8 programs while
            // omitting all P3-C integer (`_kv_i8`, `_kv_i8_i4`, `_kv_i4`) exports, so this test
            // never depends on whether `fixtures/exported_abi.json` includes P3-C programs.
            let bf16 = required_with_formats(ranks, GqaRowServingLayout::Bf16, GqaRowServingLayout::Bf16).unwrap();
            let fp8 = required_with_formats(ranks, GqaRowServingLayout::Fp8, GqaRowServingLayout::Fp8).unwrap();
            let published: std::collections::BTreeSet<String> = bf16
                .iter()
                .chain(&fp8)
                .map(|(name, _)| name.clone())
                .filter(|name| !name.contains("_kv_i8") && !name.contains("_kv_i4"))
                .collect();
            // Both BF16 (default) and FP8 resolve completely with zero missing programs,
            // and neither enables any P3-C integer program.
            for (label, req, fmt) in [
                ("bf16", &bf16, GqaRowServingLayout::Bf16),
                ("fp8", &fp8, GqaRowServingLayout::Fp8),
            ] {
                let missing: Vec<&str> = req
                    .iter()
                    .map(|(name, _)| name.as_str())
                    .filter(|name| !published.contains(*name))
                    .collect();
                assert!(missing.is_empty(), "Muse TP{ranks} {label} missing programs: {missing:?}");
                for suffix in ["_kv_i8", "_kv_i8_i4", "_kv_i4"] {
                    assert!(!cuteafd_core::coordinator_programs::muse_kv_program(
                        &format!("{pfx}_attention_full_decode{suffix}"),
                        fmt,
                        fmt,
                    ));
                }
            }
            // Requesting P3-C integer formats (`i8`/`i8` and `i8:i4`/`i8`) against the same
            // published set fails closed naming the exact missing P3-C programs.
            for (full, slide, expected_full) in [
                (GqaRowServingLayout::I8, GqaRowServingLayout::I8, format!("{pfx}_attention_full_decode_kv_i8")),
                (GqaRowServingLayout::I8I4, GqaRowServingLayout::I8, format!("{pfx}_attention_full_decode_kv_i8_i4")),
            ] {
                let p3c = required_with_formats(ranks, full, slide).unwrap();
                let missing: Vec<&str> = p3c
                    .iter()
                    .map(|(name, _)| name.as_str())
                    .filter(|name| !published.contains(*name))
                    .collect();
                assert!(missing.contains(&expected_full.as_str()), "missing {expected_full}: {missing:?}");
                assert!(missing.contains(&format!("{pfx}_attention_swa_decode_kv_i8").as_str()), "{missing:?}");
            }
        }
    }

    /// The pinned fixture matches pin `54c8f281ca0b` BF16 ABI and attention split
    /// geometry; scaled programs keep identical pointer order under distinct names.
    #[test]
    fn bound_pointers_match_the_exported_manifests() {
        let abi = exported();
        for ranks in [1, 2] {
            for (name, pointers) in required(ranks).unwrap() {
                let program = &abi["programs"][&name];
                assert!(program.is_object(), "{name} was not exported");
                let names: Vec<&str> = program["pointers"].as_array().unwrap().iter().map(|p| p.as_str().unwrap()).collect();
                assert_eq!(names, *pointers, "{name} pointer order");
                let stem = name.split_once('_').map(|(_, s)| s).unwrap_or_default();
                if matches!(stem, "attention_full_decode" | "attention_full_prefill"
                    | "attention_swa_decode" | "attention_swa_prefill") {
                    let splits = validate_attention_splits(&name, stem, &program["geometry"]).unwrap();
                    let expected = match stem {
                        "attention_full_decode" => AttentionSplitContract { max_splits: 32, split_chunk: 1024 },
                        "attention_swa_decode" => AttentionSplitContract { max_splits: 2, split_chunk: 1024 },
                        _ => AttentionSplitContract { max_splits: 1, split_chunk: 0 },
                    };
                    assert_eq!(splits, expected, "{name} split contract");
                }
            }
        }
    }

    /// The binding table lists every program the pinned exporter builds, with no
    /// extras: parsed from `export_b12x_muse_aot.py` and the fork's NORMS table.
    #[test]
    fn binding_table_matches_the_exporter() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let exporter = std::fs::read_to_string(root.join("python/tools/aot/export_b12x_muse_aot.py")).unwrap();
        let muse = std::fs::read_to_string(root.join("third_party/sparkinfer/b12x/integration/cuteafd/muse.py")).unwrap();
        let norms: Vec<&str> = muse.split("NORMS = {").nth(1).unwrap().split('}').next().unwrap()
            .lines().filter_map(|line| line.trim().strip_prefix('"').and_then(|l| l.split('"').next())).collect();
        assert_eq!(norms.len(), 7, "{norms:?}");
        let mut table: Vec<&str> = POINTWISE.iter().map(|(stem, _)| *stem).collect();
        table.extend(PER_HEADS.iter().map(|(stem, _)| *stem));
        for stem in &table {
            let named = exporter.contains(&format!("{stem}=")) || exporter.contains(&format!("\"{stem}\""))
                || norms.contains(stem) || (stem.starts_with("attention_") && exporter.contains("attention_{kind}_{route}"))
                || (stem.starts_with("tp_combine_") && exporter.contains("tp_combine_{format}")
                    && exporter.contains(&format!("\"{}\"", stem.trim_start_matches("tp_combine_"))));
            assert!(named, "{stem} is not built by the exporter");
        }
        for norm in &norms { assert!(table.contains(norm), "exporter norm {norm} is not bound"); }
        assert_eq!(required(1).unwrap().len(), POINTWISE.len() + PER_HEADS.len());
        assert!(required(2).unwrap().iter().any(|(name, _)| name == "muse2_attention_swa_decode"));
        assert!(required(2).unwrap().iter().any(|(name, _)| name == "muse_route_select"));
        assert!(prefix(3).is_err());
    }

    /// Section stems are catalogued programs; the eager ones never are section stems.
    #[test]
    fn section_stems_are_catalogued_and_exclude_the_eager_programs() {
        let catalogue: Vec<&str> = POINTWISE.iter().chain(PER_HEADS).map(|(stem, _)| *stem).collect();
        for stem in SECTION_STEMS { assert!(catalogue.contains(&stem), "{stem}"); }
        for eager in ["embed_norm", "final_norm", "softcap", "attention_full_prefill", "attention_swa_prefill",
            "tp_combine_bf16", "tp_combine_nvfp4", "tp_combine_fp8"] {
            assert!(!SECTION_STEMS.contains(&eager), "{eager}");
        }
        for ranks in [1, 2] {
            let prefix = prefix(ranks).unwrap();
            let names = SECTION_STEMS.map(|stem| name_for(prefix, stem, GqaRowKvLayout::Fp8).unwrap());
            assert!(names.contains(&format!("{prefix}_attention_full_decode_kv_fp8")) && names.contains(&"muse_router".to_owned()));
        }
    }

    #[test]
    fn attention_split_geometry_contract_enforces_decode_bounds_and_rejects_prefill_splits() -> Result<()> {
        use serde_json::json;
        // Legacy/unsplit geometry remains valid with defaults.
        assert_eq!(validate_attention_splits("muse_attention_full_decode", "attention_full_decode", &json!({}))?,
            AttentionSplitContract { max_splits: 1, split_chunk: 0 });
        // Split full decode (32 splits, chunk 1024).
        assert_eq!(validate_attention_splits("muse_attention_full_decode", "attention_full_decode",
            &json!({"max_splits": 32, "split_chunk": 1024, "per_row_splits": true}))?,
            AttentionSplitContract { max_splits: 32, split_chunk: 1024 });
        // SWA window=2048 -> 2 splits, window=4096 -> 4 splits, window=512 -> 1 split.
        assert_eq!(validate_attention_splits("muse_attention_swa_decode", "attention_swa_decode",
            &json!({"window": 2048, "max_splits": 2, "split_chunk": 1024, "per_row_splits": true}))?,
            AttentionSplitContract { max_splits: 2, split_chunk: 1024 });
        assert_eq!(validate_attention_splits("muse_attention_swa_decode", "attention_swa_decode",
            &json!({"window": 4096, "max_splits": 4, "split_chunk": 1024, "per_row_splits": true}))?,
            AttentionSplitContract { max_splits: 4, split_chunk: 1024 });
        assert_eq!(validate_attention_splits("muse_attention_swa_decode", "attention_swa_decode",
            &json!({"window": 512, "max_splits": 1, "split_chunk": 0, "per_row_splits": false}))?,
            AttentionSplitContract { max_splits: 1, split_chunk: 0 });
        // Fail-closed cases: prefill splits, missing per_row_splits/chunk, out-of-range splits, SWA > ceil(window/chunk).
        for (stem, geo) in [
            ("attention_full_prefill", json!({"max_splits": 2, "split_chunk": 1024, "per_row_splits": true})),
            ("attention_swa_prefill", json!({"max_splits": 2, "split_chunk": 1024, "per_row_splits": true})),
            ("attention_full_decode", json!({"max_splits": 0, "split_chunk": 0, "per_row_splits": false})),
            ("attention_full_decode", json!({"max_splits": 33, "split_chunk": 1024, "per_row_splits": true})),
            ("attention_full_decode", json!({"max_splits": 32, "split_chunk": 0, "per_row_splits": true})),
            ("attention_full_decode", json!({"max_splits": 32, "split_chunk": 1024, "per_row_splits": false})),
            ("attention_full_decode", json!({"max_splits": 1, "split_chunk": 1024, "per_row_splits": true})),
            ("attention_swa_decode", json!({"window": 2048, "max_splits": 3, "split_chunk": 1024, "per_row_splits": true})),
        ] {
            assert!(validate_attention_splits("test_prog", stem, &geo).is_err(), "{stem} {geo}");
        }
        Ok(())
    }
}
