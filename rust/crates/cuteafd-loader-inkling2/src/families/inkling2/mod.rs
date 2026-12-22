//! Inkling 2 Small checkpoint facts. Execution uses the shared engine contracts.
pub mod admission;
pub mod config;
pub mod experts;
pub mod execution;
pub mod bms;
pub mod bms_admission;
pub mod bms_plan;
pub mod weight_layout;
pub mod live_twins;
pub mod verify;
pub mod conv;
pub mod draft;
pub mod recurrent_draft;
pub use config::{Inkling2Config, Inkling2MtpConfig, Inkling2VisionConfig};

/// Global KV records for Inkling 2 Small and Inkling 2 Mini when a launch names none (`GQA_KV_CACHE=i8`).
pub const DEFAULT_KV: cuteafd_core::GqaRowServingLayout = cuteafd_core::GqaRowServingLayout::I8;
/// Sliding-window ring records for Inkling 2 Small and Inkling 2 Mini when a launch names none (`SWA_KV_CACHE=i8`).
pub const DEFAULT_SWA_KV: cuteafd_core::GqaRowServingLayout = cuteafd_core::GqaRowServingLayout::I8;

/// Whether an Inkling 2 (`mini == false`) or Inkling 2 Mini launch resolves zero-waste
/// bucketed decode graphs (#650), so admission charges the bucketed graph census: graphs on,
/// `on` or a qualified `auto`, at most 64 decode rows, a non-BMS global record, an `i8`,
/// `fp8`, or `bf16` SWA record, and the family's complete package proof ([`live_twins::proof`],
/// [`super::inkling2_mini::live_twins::proof`]). The engine's startup decision
/// (`cuteafd-daemon` `families/inkling2*/live.rs` `decide`) reads the same proof.
pub fn buckets_resolved(mini: bool, mode: cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode,
    decode_graphs: bool, decode_rows: u32, global: cuteafd_core::GqaRowServingLayout,
    swa: cuteafd_core::GqaRowServingLayout,
    proof: impl FnOnce() -> cuteafd_loader_placement::serving_capacity::decode_graph_buckets::LiveProof) -> bool {
    use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;
    let qualified = if mini { crate::serving_capacity::inkling2_mini_graphs::BUCKETS_QUALIFIED }
        else { crate::serving_capacity::inkling2_graphs::BUCKETS_QUALIFIED };
    let requested = match mode { BucketsMode::Off => false, BucketsMode::Auto => qualified, BucketsMode::On => true };
    requested && decode_graphs && buckets_eligible(global, swa, decode_rows as usize)
        && proof().holds(decode_rows as usize)
}

/// The record and width rule both Inkling families bucket under (#650): BMS pages, SWA
/// records other than `i8` / `bf16` / `fp8` and more than 64 decode rows stay exact-row.
pub fn buckets_eligible(global: cuteafd_core::GqaRowServingLayout, swa: cuteafd_core::GqaRowServingLayout,
    decode_rows: usize) -> bool {
    use cuteafd_core::GqaRowServingLayout as Layout;
    global.bms_layout().is_none() && matches!(swa, Layout::Bf16 | Layout::I8 | Layout::Fp8) && decode_rows <= 64
}

/// Record-dependent target exports must agree with the selected global
/// format, independently selected local ring, head partition and bound decode capacities.
/// Other target operations retain the existing offline code-estimate policy.
pub fn selected_target_program(name: &str, mini: bool, parts: usize, decode_rows: usize,
    global: cuteafd_core::GqaRowServingLayout, swa: cuteafd_core::GqaRowServingLayout) -> bool {
    use cuteafd_core::GqaRowServingLayout as Layout;
    let family = if mini { "inkling2_mini" } else { "inkling2" };
    if cuteafd_core::coordinator_programs::program_namespace(name) != Some(family) {
        return false;
    }
    let Some(op) = name.strip_prefix(family).and_then(|name| name.strip_prefix('_')) else {
        return false;
    };
    let tp = if parts == 2 { "_tp2" } else { "" };
    if op.starts_with("bms_seal_") {
        return global.bms_layout().is_some() && ["bms_seal_kv", "bms_seal_from_kv"].into_iter()
            .any(|stem| op == format!("{stem}_{}{tp}", global.program_tag()));
    }
    if op.starts_with("kv_pack_") {
        return [swa, global].into_iter().any(|format|
            ["bf16", "f32"].into_iter().any(|precision|
                op == format!("kv_pack_{}_{}_v2{tp}", format.program_tag(), precision)));
    }
    if op.starts_with("global_attention_") || op.starts_with("local_attention_") {
        let cap = if decode_rows > 64 { 128 } else { 64 };
        return [("local", swa), ("global", global)].into_iter().any(|(kind, format)| {
            let tag = format.program_tag();
            op == format!("{kind}_attention_prefill_{tag}_v2_m4096{tp}")
                || op == format!("{kind}_attention_decode_{tag}_v2_m{cap}{tp}")
                || (mini && cap == 128 && op == format!("{kind}_attention_decode_{tag}_v2_m64{tp}"))
        });
    }
    if mini && op.starts_with("attn_prep_") {
        return ["replay", "strided"].into_iter().any(|route|
            (swa == Layout::Bf16 && op == format!("attn_prep_local_bf16_{route}"))
                || (global.legacy().is_some() && op == format!("attn_prep_global_{}_{route}", global.program_tag())));
    }
    true
}

/// Require the exact native writers and readers the rank will bind before charging their code.
pub fn validate_target_records(manifest: Option<&serde_json::Value>, mini: bool,
    parts: usize, decode_rows: usize, global: cuteafd_core::GqaRowServingLayout,
    swa: cuteafd_core::GqaRowServingLayout) -> anyhow::Result<()> {
    execution::validate_swa_format(swa)?;
    if let Some(layout) = global.bms_layout() {
        // Native records may be present before page owners/commit/prefix wiring
        // lands. Diagnose the exact absent/corrupt records first, but never
        // accidentally serve a BMS layout through a K1 row owner.
        validate_bms_target_records(manifest, mini, parts, decode_rows, layout)?;
        return Err(cuteafd_core::BmsEngineNotWired {
            family: if mini { "inkling2_mini" } else { "inkling2" },
            key: "GQA_KV_CACHE", choice: layout.label(),
            gap: "Inkling BMS staging, separate seal ABIs, page ownership and exact mark/restore are not wired",
        }.into());
    }
    execution::validate_global_format(global)?;
    if global.legacy().is_some() && swa == cuteafd_core::GqaRowServingLayout::Bf16 {
        return Ok(());
    }
    let family = if mini { "inkling2_mini" } else { "inkling2" };
    let suffix = if parts == 2 { "_tp2" } else { "" };
    let capacity = if decode_rows > 64 { 128 } else { 64 };
    let mut required = std::collections::BTreeSet::new();
    for (kind, record) in [("local", swa), ("global", global)] {
        if record == cuteafd_core::GqaRowServingLayout::Bf16 || (kind == "global" && record.legacy().is_some()) { continue; }
        let tag = record.program_tag();
        for precision in ["bf16", "f32"] {
            required.insert(format!("{family}_kv_pack_{tag}_{precision}_v2{suffix}"));
        }
        required.insert(format!("{family}_{kind}_attention_prefill_{tag}_v2_m4096{suffix}"));
        required.insert(format!("{family}_{kind}_attention_decode_{tag}_v2_m{capacity}{suffix}"));
        if mini && capacity == 128 {
            required.insert(format!("{family}_{kind}_attention_decode_{tag}_v2_m64"));
        }
    }
    let entries = manifest.and_then(|m| m["programs"].as_array())
        .ok_or_else(|| anyhow::anyhow!("{family}: target requires a native program manifest"))?;
    let mut seen = std::collections::BTreeSet::new();
    for entry in entries {
        let Some(name) = entry["name"].as_str().filter(|n| required.contains(*n)) else { continue; };
        anyhow::ensure!(seen.insert(name), "{family}: duplicate selected target export {name}");
        cuteafd_ffi::inkling2::records::validate_entry(name, entry)?;
    }
    for name in required {
        anyhow::ensure!(seen.contains(name.as_str()), "{family}: missing selected target export {name}");
    }
    Ok(())
}

/// Candidate inventory for an exact native Inkling BMS head partition.
/// Runtime admission remains fail-closed in `validate_target_records`.
pub fn bms_target_names(mini: bool, parts: usize, decode_rows: usize,
    layout: cuteafd_core::GqaBmsKvLayout) -> anyhow::Result<Vec<String>> {
    cuteafd_ffi::inkling2::records::BmsGeometry::new(mini, parts, layout)?;
    anyhow::ensure!((1..=128).contains(&decode_rows), "Inkling BMS decode capacity outside native range");
    let family = if mini { "inkling2_mini" } else { "inkling2" };
    let tp = if parts == 2 { "_tp2" } else { "" };
    let tag = layout.program_tag();
    let cap = execution::replay_capacity(decode_rows);
    let mut names = vec![
        format!("{family}_kv_pack_{tag}_bf16_v2{tp}"),
        format!("{family}_kv_pack_{tag}_f32_v2{tp}"),
        format!("{family}_global_attention_prefill_{tag}_v2_m4096{tp}"),
        format!("{family}_global_attention_decode_{tag}_v2_m{cap}{tp}"),
    ];
    names.extend(cuteafd_core::bms_seal_names(family,&format!("{}{tp}",layout.program_suffix())));
    if mini && cap == 128 {
        names.push(format!("{family}_global_attention_decode_{tag}_v2_m64"));
    }
    Ok(names)
}

pub fn validate_bms_target_records(manifest: Option<&serde_json::Value>, mini: bool,
    parts: usize, decode_rows: usize, layout: cuteafd_core::GqaBmsKvLayout) -> anyhow::Result<()> {
    let family=if mini {"inkling2_mini"} else {"inkling2"};
    let names=bms_target_names(mini,parts,decode_rows,layout)?;
    let entries = manifest.and_then(|m| m["programs"].as_array()).map(Vec::as_slice).unwrap_or_default();
    cuteafd_core::require_bms_exported(family, "GQA_KV_CACHE", layout.label(), &names,
        |name| entries.iter().any(|entry| entry["name"] == name))?;
    for name in names {
        let mut matches = entries.iter().filter(|entry| entry["name"] == name);
        let entry = matches.next().expect("required BMS name");
        anyhow::ensure!(matches.next().is_none(), "{family}: duplicate BMS target export {name}");
        cuteafd_ffi::inkling2::records::validate_entry(&name, entry)?;
    }
    Ok(())
}

/// Existing recurrent stores have exactly two physical ABIs on the frozen
/// pin. Reject other store stems rather than loading a neighboring variant.
/// The portable draft projection family is format-independent.
pub fn selected_draft_program(name: &str, recurrent: Option<(cuteafd_core::GqaPlaneKvLayout, usize)>) -> bool {
    use cuteafd_ffi::recurrent_draft::Op;
    let Some((format, heads)) = recurrent else { return false; };
    if !name.starts_with("inkling_draft_") { return false; }
    if name.starts_with("inkling_draft_kv_store_") {
        // The integer writer consumes the same BF16 projections directly in the native library.
        if format == cuteafd_core::GqaPlaneKvLayout::I8 { return false; }
        return Op::Store { kv_heads: heads, fp8: format == cuteafd_core::GqaPlaneKvLayout::Fp8 }
            .name().is_ok_and(|selected| name == selected);
    }
    true
}

#[cfg(test)]
mod program_selection_tests {
    use super::*;
    use cuteafd_core::{GqaPlaneKvLayout, GqaRowServingLayout as Layout, PhysicalKvLayout};

    #[test]
    fn bms_targets_are_not_admitted_by_existing_k1_exports() -> anyhow::Result<()> {
        let manifest: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/inkling2_integer_records.json"))?;
        assert_eq!((DEFAULT_KV, DEFAULT_SWA_KV), (Layout::I8, Layout::I8));
        for &layout in Layout::BMS {
            assert!(matches!(Layout::resolve(layout.format()),
                Err(cuteafd_core::KvFormatError::NeedsBmsRollout { .. })));
            for mini in [false, true] {
                for parts in if mini { vec![1] } else { vec![1, 2] } {
                    for rows in [64, 128] {
                        assert!(validate_target_records(Some(&manifest), mini, parts,
                            rows, layout, Layout::I8).unwrap_err().to_string().contains("BMS"));
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn inkling_bms_native_records_and_refusal() -> anyhow::Result<()> {
        use cuteafd_core::{GqaBmsKvLayout, BmsEngineNotWired};
        // Actual offline SM120 compiler/header records, not synthetic fixtures.
        let manifest: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/inkling2_bms_records.json"))?;
        let entries = manifest["programs"].as_array().unwrap();
        assert_eq!(entries.len(), 42);
        for entry in entries {
            let name = entry["name"].as_str().unwrap();
            cuteafd_ffi::inkling2::records::validate_entry(name, entry)?;
            for field in ["page_stride_bytes", "header_bytes", "staging_row_bytes", "kv_bms_page_version"] {
                let mut bad = entry.clone();
                bad["geometry"][field] = 0.into();
                assert!(cuteafd_ffi::inkling2::records::validate_entry(name, &bad).is_err(), "{name} {field}");
            }
            for field in ["dtype", "shape", "role"] {
                let mut bad = entry.clone();
                bad["pointers"][0][field] = "wrong".into();
                assert!(cuteafd_ffi::inkling2::records::validate_entry(name, &bad).is_err(), "{name} {field}");
            }
            let mut bad = entry.clone();
            bad["scalars"][0]["type"] = "float32".into();
            assert!(cuteafd_ffi::inkling2::records::validate_entry(name, &bad).is_err(), "{name} scalar");
        }
        for (mini, parts) in [(false,1), (false,2), (true,1)] {
            for (layout, global) in [(GqaBmsKvLayout::I4m,Layout::I4m), (GqaBmsKvLayout::I8I4m,Layout::I8I4m)] {
                for rows in [64, 128] {
                    validate_bms_target_records(Some(&manifest),mini,parts,rows,layout)?;
                    let err = validate_target_records(Some(&manifest),mini,parts,rows,global,Layout::I8).unwrap_err();
                    assert!(err.downcast_ref::<BmsEngineNotWired>().is_some(), "{err}");
                    for (index, entry) in entries.iter().enumerate() {
                        let name = entry["name"].as_str().unwrap();
                        let mut missing = manifest.clone();
                        missing["programs"].as_array_mut().unwrap().remove(index);
                        let result = validate_bms_target_records(Some(&missing),mini,parts,rows,layout);
                        let selected = selected_target_program(name,mini,parts,rows,global,Layout::I8);
                        assert_eq!(result.is_err(), selected, "{name}: selected={selected}, result={result:?}");
                        assert!(!selected_target_program(name,mini,parts,rows,Layout::I8,Layout::I8));
                        if selected {
                            let mut duplicate = manifest.clone();
                            duplicate["programs"].as_array_mut().unwrap().push(entry.clone());
                            assert!(validate_bms_target_records(Some(&duplicate),mini,parts,rows,layout).is_err());
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn installed_integer_target_set_requires_the_exact_selected_writers_and_readers() -> anyhow::Result<()> {
        use cuteafd_core::GqaRowServingLayout as Layout;
        // Actual Pin 54 compiler records, including the unrelated Small TP2 local-ring reader.
        let manifest: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/inkling2_integer_records.json"))?;
        let validate = |m: &serde_json::Value| super::validate_target_records(
            Some(m), true, 1, 128, Layout::I8I4, Layout::Bf16);
        validate(&manifest)?;
        let entries = manifest["programs"].as_array().unwrap();
        for (index, entry) in entries.iter().enumerate() {
            let name = entry["name"].as_str().unwrap();
            let mut missing = manifest.clone();
            missing["programs"].as_array_mut().unwrap().remove(index);
            if !name.starts_with("inkling2_mini_") {
                validate(&missing)?;
                cuteafd_ffi::inkling2::records::validate_entry(name, entry)?;
                let mut bad_ring = entry.clone();
                bad_ring["pointers"][2]["shape"] = "[rings*1088,2144]".into();
                assert!(cuteafd_ffi::inkling2::records::validate_entry(name, &bad_ring).is_err());
                continue;
            }
            assert!(validate(&missing).unwrap_err().to_string().contains(name));
            let mut duplicate = manifest.clone();
            duplicate["programs"].as_array_mut().unwrap().push(entry.clone());
            assert!(validate(&duplicate).is_err());
            for (field, value) in [("role", "out"), ("shape", "[bad]"), ("dtype", "int64")] {
                let mut corrupt = manifest.clone();
                corrupt["programs"][index]["pointers"][0][field] = value.into();
                assert!(validate(&corrupt).is_err(), "{name} {field}");
            }
            let mut corrupt = manifest.clone();
            corrupt["programs"][index]["geometry"]["record_bytes"] = 2144.into();
            assert!(validate(&corrupt).is_err(), "{name} record geometry");
        }
        assert!(super::validate_target_records(None, true, 1, 64, Layout::I8I4, Layout::Bf16).is_err());
        super::validate_target_records(None, true, 1, 64, Layout::Fp8, Layout::Bf16)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires the installed Inkling SM120 manifest"]
    fn installed_fp8_ring_requires_each_selected_writer_and_reader() -> anyhow::Result<()> {
        let bytes = std::fs::read(std::env::var("CUTEAFD_INKLING_PROGRAMS")?)?;
        let mut manifest: serde_json::Value = serde_json::from_slice(&bytes)?;
        for (mini, parts) in [(false, 1), (false, 2), (true, 1)] {
            for rows in [64, 128] {
                let validate = |m: &serde_json::Value| super::validate_target_records(
                    Some(m), mini, parts, rows, Layout::I8, Layout::Fp8);
                validate(&manifest)?;
                let programs = manifest["programs"].as_array().unwrap();
                let mut selected = Vec::new();
                for (index, entry) in programs.iter().enumerate() {
                    let name = entry["name"].as_str().unwrap();
                    if name.contains("_fp8_") && (name.contains("_local_attention_") || name.contains("_kv_pack_"))
                        && selected_target_program(name, mini, parts, rows, Layout::I8, Layout::Fp8) {
                        selected.push(index);
                    }
                }
                assert_eq!(selected.len(), if mini && rows == 128 { 5 } else { 4 });
                for index in selected {
                    let entry = manifest["programs"].as_array_mut().unwrap().remove(index);
                    let name = entry["name"].as_str().unwrap();
                    assert!(validate(&manifest).unwrap_err().to_string().contains(name), "{name}");
                    manifest["programs"].as_array_mut().unwrap().insert(index, entry);
                    let scale_offset = manifest["programs"][index]["geometry"]["scale_offset"].take();
                    assert!(validate(&manifest).is_err(), "{name}", name = manifest["programs"][index]["name"]);
                    manifest["programs"][index]["geometry"]["scale_offset"] = scale_offset;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn target_record_inventory_keeps_only_bound_global_ring_and_capacity() {
        for mini in [false, true] {
            for parts in if mini { vec![1] } else { vec![1, 2] } {
                let family = if mini { "inkling2_mini" } else { "inkling2" };
                let tp = if parts == 2 { "_tp2" } else { "" };
                for &format in Layout::ALL {
                    for swa in [Layout::Bf16, Layout::I8, Layout::Fp8] {
                        let keep = |op: &str| selected_target_program(&format!("{family}_{op}"), mini, parts, 128, format, swa);
                        for &variant in Layout::ALL {
                            let tag = variant.program_tag();
                            assert_eq!(keep(&format!("kv_pack_{tag}_f32_v2{tp}")), variant == swa || variant == format);
                            assert_eq!(keep(&format!("local_attention_decode_{tag}_v2_m128{tp}")), variant == swa);
                            assert_eq!(keep(&format!("global_attention_decode_{tag}_v2_m128{tp}")), variant == format);
                            assert_eq!(keep(&format!("global_attention_decode_{tag}_v2_m64{tp}")), mini && variant == format);
                            assert_eq!(keep(&format!("global_attention_prefill_{tag}_v2_m4096{tp}")), variant == format);
                        }
                        assert!(!keep(&format!("global_attention_decode_{}_v2_m256{tp}", format.program_tag())));
                        if mini {
                            assert_eq!(keep("attn_prep_local_bf16_replay"), swa == Layout::Bf16);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn recurrent_inventory_cannot_load_a_second_record_or_wrong_head_partition() {
        for heads in [4, 8] {
            for format in [GqaPlaneKvLayout::Bf16, GqaPlaneKvLayout::Fp8, GqaPlaneKvLayout::I8] {
                let keep = |name: &str| selected_draft_program(name, Some((format, heads)));
                for candidate_heads in [4, 8] {
                    for candidate in ["bf16", "fp8", "i8", "i4"] {
                        let name = format!("inkling_draft_kv_store_k{candidate_heads}_{candidate}");
                        assert_eq!(keep(&name), format != GqaPlaneKvLayout::I8 && heads == candidate_heads && candidate == format.to_string());
                    }
                }
                assert!(keep("inkling_draft_recurrent_gate"));
                assert!(!keep("inkling2_mini_global_attention_decode_fp8_v2_m64"));
            }
        }
        assert!(!selected_draft_program("inkling_draft_kv_store_k8_bf16", None));
    }
}

#[cfg(test)]
mod bucket_census_tests {
    use super::{buckets_resolved, live_twins, weight_layout::{CoordinatorWeights, HEAD}};
    use crate::families::inkling2_mini::live_twins as mini_twins;
    use cuteafd_loader_placement::formats::trellis_core::CoreSplit;
    use cuteafd_loader_placement::formats::native_attention::NativeLayout;
    use cuteafd_loader_placement::{serving_capacity::decode_graph_buckets::twinned_manifest, serving_capacity::decode_graph_buckets::without_program, serving_capacity::decode_graph_buckets::BucketsMode::Auto, serving_capacity::decode_graph_buckets::BucketsMode::Off, serving_capacity::decode_graph_buckets::BucketsMode::On, serving_capacity::WeightArenaLayout};
    use cuteafd_core::GqaRowServingLayout as Kv;
    use serde_json::{json, Value};

    /// Ranks whose core keeps BF16 projections: no compact twin is needed.
    fn bf16(parts: usize) -> Vec<CoordinatorWeights> {
        (0..parts).map(|rank| CoordinatorWeights { rank, layers: vec![], core: Default::default(), fp8: Default::default(),
            arena: WeightArenaLayout::new("bucket-census", [("fixture".to_string(), 256)]).unwrap() }).collect()
    }
    fn small(manifest: Option<&Value>, mode: cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode, graphs: bool,
        rows: u32, kv: Kv, swa: Kv, targets: &[CoordinatorWeights]) -> bool {
        buckets_resolved(false, mode, graphs, rows, kv, swa,
            || live_twins::proof(manifest, kv, swa, rows as usize, targets))
    }

    /// The bucketed census is charged only where the engine resolves buckets: graphs on,
    /// `on` or qualified `auto`, an eligible record and width, and every twin installed.
    #[test]
    fn buckets_charge_only_where_the_engine_resolves_them() {
        for parts in [1, 2] {
            let targets = bf16(parts);
            let full = twinned_manifest(live_twins::section_programs(Kv::I8, Kv::I8, parts, 64).unwrap());
            for mode in [Auto, On] {
                for rows in [16, 17, 64] {
                    assert!(small(Some(&full), mode, true, rows, Kv::I8, Kv::I8, &targets), "{parts}/{rows}");
                }
            }
            assert!(!small(Some(&full), Off, true, 64, Kv::I8, Kv::I8, &targets));
            assert!(!small(Some(&full), Auto, false, 64, Kv::I8, Kv::I8, &targets));
            assert!(!small(Some(&full), Auto, true, 128, Kv::I8, Kv::I8, &targets));
            assert!(!small(Some(&full), Auto, true, 64, Kv::I4m, Kv::I8, &targets));
            assert!(!small(Some(&full), Auto, true, 64, Kv::Fp8, Kv::I8, &targets), "no fp8 twin installed");
            assert!(!small(None, Auto, true, 64, Kv::I8, Kv::I8, &targets));
            assert!(!small(Some(&full), Auto, true, 64, Kv::I8, Kv::I8, &bf16(3 - parts)), "the other head split's twins");
        }
        let mini = |manifest: Option<&Value>, mode| buckets_resolved(true, mode, true, 64, Kv::I8, Kv::I8,
            || mini_twins::proof(manifest, Kv::I8, Kv::I8, 64));
        let full = twinned_manifest(mini_twins::section_programs(Kv::I8, Kv::I8).unwrap());
        assert!(mini(Some(&full), On) && !mini(Some(&full), Auto) && !mini(Some(&full), Off) && !mini(None, On), "only `on` buckets Mini");
        let other = twinned_manifest(live_twins::section_programs(Kv::I8, Kv::I8, 1, 64).unwrap());
        assert!(!mini(Some(&other), On), "Small twins never prove Mini");
    }

    /// A partial package (any one twin absent, unmarked or with another ABI, whichever it is)
    /// charges the exact-row census, as the engine then runs.
    #[test]
    fn a_partial_manifest_charges_exact_rows() {
        let check = |programs: std::collections::BTreeSet<String>, resolved: &dyn Fn(&Value) -> bool| {
            let full = twinned_manifest(programs.iter().cloned());
            assert!(resolved(&full));
            for name in &programs {
                let twin = cuteafd_ffi::live_program_name(name);
                assert!(!resolved(&without_program(&full, &twin)), "{twin} absent");
                for (path, value) in [("/params/live_rows", json!(false)), ("/pointers/1/name", json!("rows_ptr")),
                    ("/capacity_rows", json!(64))] {
                    let mut manifest = full.clone();
                    let entry = manifest["programs"].as_array_mut().unwrap().iter_mut()
                        .find(|entry| entry["name"].as_str() == Some(&twin)).unwrap();
                    *entry.pointer_mut(path).unwrap() = value;
                    assert!(!resolved(&manifest), "{twin} {path}");
                }
            }
        };
        for (kv, swa) in [(Kv::I8, Kv::I8), (Kv::Fp8, Kv::Bf16)] {
            for parts in [1, 2] {
                let targets = bf16(parts);
                check(live_twins::section_programs(kv, swa, parts, 64).unwrap(),
                    &|manifest| small(Some(manifest), Auto, true, 64, kv, swa, &targets));
            }
            check(mini_twins::section_programs(kv, swa).unwrap(), &|manifest| buckets_resolved(true, On, true, 64, kv, swa,
                || mini_twins::proof(Some(manifest), kv, swa, 64)));
        }
    }

    /// Above 64 decode rows the body binds the one-order `m128` stage beside the wide prefill stage; the head keeps
    /// its 64-row stage.
    #[test]
    fn wide_decode_binds_one_fp8_program_to_its_row_budget() {
        let layout = |stem: &str, n: usize| (stem.to_string(), NativeLayout { stem: stem.into(), shape: [n, 4608],
            fp8: true, rank: 0, ranks: 1, split: CoreSplit::Whole });
        let mut target = bf16(1).remove(0);
        target.fp8 = [layout("model.llm.layers.0.attn.wq_du", 6144), layout(HEAD, 201088)].into();
        let program = |n: usize, stage: usize| {
            let decode_rows = if stage == 128 { 128 } else { 64 };
            json!({"name": format!("native_attention_n{n}_k4608_m{stage}_f32"), "capacity_rows": stage,
                "pointers": [{"name": "x"}, {"name": "weight"}, {"name": "scales"}, {"name": "out"}, {"name": "scratch"}],
                "scalars": [{"type": "int32"}], "scratch_bytes_at_capacity": {"scratch": 256 + stage},
                "geometry": {"input_features": 4608, "output_features": n, "output_dtype": "torch.float32", "max_rows": stage,
                    "decode_rows": decode_rows, "scale_block": 128, "storage": "row_major_e4m3",
                    "reduction": format!("canonical_fp8_gemv{decode_rows}_w8a16")}})
        };
        let body = json!({"programs": [program(6144, 64), program(6144, 4096), program(201088, 64)]});
        let mut full = body.clone();
        full["programs"].as_array_mut().unwrap().push(program(6144, 128));
        let names = |rows, decode_rows| target.fp8_programs(&full, rows, decode_rows).unwrap().into_keys().collect::<Vec<_>>();
        let head = "native_attention_n201088_k4608_m64_f32";
        let stage = |stage: usize| format!("native_attention_n6144_k4608_m{stage}_f32");
        assert_eq!(names(64, 64), [head.to_string(), stage(64)]);
        assert_eq!(names(2048, 64), [head.to_string(), stage(4096), stage(64)]);
        assert_eq!(names(2048, 128), [head.to_string(), stage(128), stage(4096)]);
        assert_eq!(target.fp8_scratch(&full, 2048, 128).unwrap(), 256 + 4096);
        let error = format!("{:#}", target.fp8_programs(&body, 2048, 65).unwrap_err());
        assert!(error.contains(&stage(128)) && error.contains("DECODE_ROWS=64"), "{error}");
    }

    /// The checkpoint's compact projections need their twins too, except the vocabulary head,
    /// which runs outside the sections; a twin whose route edge a bucket straddles does not count.
    #[test]
    fn compact_projection_twins_and_route_edges_join_the_proof() {
        let layout = |stem: &str, n: usize, k: usize| (stem.to_string(), NativeLayout { stem: stem.into(), shape: [n, k],
            fp8: true, rank: 0, ranks: 1, split: CoreSplit::Whole });
        let mut targets = bf16(1);
        targets[0].fp8 = [layout("model.llm.layers.0.attn.wq_du", 6144, 4608), layout(HEAD, 201088, 4608)].into();
        let mut full = twinned_manifest(live_twins::section_programs(Kv::I8, Kv::I8, 1, 64).unwrap());
        let resolved = |manifest: &Value| small(Some(manifest), Auto, true, 64, Kv::I8, Kv::I8, &targets);
        assert!(!resolved(&full), "the FP8 projection's programs are not installed");
        let name = "native_attention_n6144_k4608_m64_f32";
        let mut exact = json!({"name": name, "params": {}, "capacity_rows": 64,
            "pointers": [{"name": "x"}, {"name": "weight"}, {"name": "scales"}, {"name": "out"}, {"name": "scratch"}],
            "scalars": [{"type": "int32"}], "scratch_bytes_at_capacity": {"scratch": 256},
            "geometry": {"input_features": 4608, "output_features": 6144, "output_dtype": "torch.float32", "max_rows": 64,
                "decode_rows": 64, "scale_block": 128, "storage": "row_major_e4m3", "reduction": "canonical_fp8_gemv64_w8a16"}});
        full["programs"].as_array_mut().unwrap().push(exact.clone());
        assert_eq!(live_twins::proof(Some(&full), Kv::I8, Kv::I8, 64, &targets).missing, [format!("{name}_live missing")]);
        assert!(!resolved(&full));
        exact["name"] = json!(format!("{name}_live"));
        exact["params"]["live_rows"] = json!(true);
        exact["geometry"]["live_rows"] = json!(true);
        exact["pointers"].as_array_mut().unwrap().push(json!({"name": "live_rows_ptr"}));
        full["programs"].as_array_mut().unwrap().push(exact);
        assert!(resolved(&full));

        for entry in full["programs"].as_array_mut().unwrap() {
            if entry["geometry"]["tiles_by_rows"].is_array() { entry["geometry"]["tiles_by_rows"][0][0] = json!(20); }
        }
        let proof = live_twins::proof(Some(&full), Kv::I8, Kv::I8, 64, &targets);
        assert!(proof.missing.is_empty() && proof.edges.contains(&("Inkling BF16 projection tile", 20)));
        assert!(!proof.holds(64) && !resolved(&full), "bucket 32 straddles edge 20");
    }
}
