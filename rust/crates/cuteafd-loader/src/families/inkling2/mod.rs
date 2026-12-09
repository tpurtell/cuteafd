//! Inkling 2 Small checkpoint facts. Execution uses the shared engine contracts.
pub mod admission;
pub mod config;
pub mod experts;
pub mod execution;
pub mod bms;
pub mod bms_admission;
pub mod bms_plan;
pub mod weight_layout;
pub mod verify;
pub mod conv;
pub mod draft;
pub use config::{Inkling2Config, Inkling2MtpConfig, Inkling2VisionConfig};

/// Global KV records for Inkling 2 Small and Inkling 2 Mini when a launch names none (`GQA_KV_CACHE=i8`).
pub const DEFAULT_KV: cuteafd_core::GqaRowServingLayout = cuteafd_core::GqaRowServingLayout::I8;
/// Sliding-window ring records for Inkling 2 Small and Inkling 2 Mini when a launch names none (`SWA_KV_CACHE=i8`).
pub const DEFAULT_SWA_KV: cuteafd_core::GqaRowServingLayout = cuteafd_core::GqaRowServingLayout::I8;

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
pub fn validate_integer_target_records(manifest: Option<&serde_json::Value>, mini: bool,
    parts: usize, decode_rows: usize, global: cuteafd_core::GqaRowServingLayout,
    swa: cuteafd_core::GqaRowServingLayout) -> anyhow::Result<()> {
    execution::validate_swa_format(swa)?;
    if swa == cuteafd_core::GqaRowServingLayout::Fp8 {
        validate_fp8_swa_target_records(manifest, mini, parts, decode_rows)?;
    }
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
    if global.legacy().is_some() && swa.legacy().is_some() {
        return Ok(());
    }
    let family = if mini { "inkling2_mini" } else { "inkling2" };
    let suffix = if parts == 2 { "_tp2" } else { "" };
    let capacity = if decode_rows > 64 { 128 } else { 64 };
    let mut required = std::collections::BTreeSet::new();
    for (kind, record) in [("local", swa), ("global", global)] {
        if record.legacy().is_some() { continue; }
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
        .ok_or_else(|| anyhow::anyhow!("{family}: integer target requires a native program manifest"))?;
    let mut seen = std::collections::BTreeSet::new();
    for entry in entries {
        let Some(name) = entry["name"].as_str().filter(|n| required.contains(*n)) else { continue; };
        anyhow::ensure!(seen.insert(name), "{family}: duplicate selected integer target export {name}");
        cuteafd_ffi::inkling2::records::validate_entry(name, entry)?;
    }
    for name in required {
        anyhow::ensure!(seen.contains(name.as_str()), "{family}: missing selected integer target export {name}");
    }
    Ok(())
}

/// The private FP8 ring has independently selected readers and shares only
/// the existing FP8 packers with global pages. Mini binds both decode caps.
pub fn fp8_swa_target_names(mini: bool, parts: usize, decode_rows: usize) -> anyhow::Result<Vec<String>> {
    anyhow::ensure!(parts == 1 || (!mini && parts == 2), "Inkling FP8 SWA supports Small TP1/TP2 and Mini TP1");
    anyhow::ensure!((1..=128).contains(&decode_rows), "Inkling FP8 SWA decode capacity outside native range");
    let family = if mini { "inkling2_mini" } else { "inkling2" };
    let suffix = if parts == 2 { "_tp2" } else { "" };
    let cap = execution::replay_capacity(decode_rows);
    let mut names = vec![
        format!("{family}_kv_pack_fp8_bf16_v2{suffix}"),
        format!("{family}_kv_pack_fp8_f32_v2{suffix}"),
        format!("{family}_local_attention_prefill_fp8_v2_m4096{suffix}"),
        format!("{family}_local_attention_decode_fp8_v2_m{cap}{suffix}"),
    ];
    if mini && cap == 128 { names.push(format!("{family}_local_attention_decode_fp8_v2_m64")); }
    Ok(names)
}

pub fn validate_fp8_swa_target_records(manifest: Option<&serde_json::Value>, mini: bool,
    parts: usize, decode_rows: usize) -> anyhow::Result<()> {
    let names = fp8_swa_target_names(mini, parts, decode_rows)?;
    let entries = manifest.and_then(|m|m["programs"].as_array())
        .ok_or_else(||anyhow::anyhow!("Inkling FP8 SWA qualification requires a native program manifest"))?;
    for name in &names {
        let mut candidates = entries.iter().filter(|entry|entry["name"] == name.as_str());
        let entry = candidates.next().ok_or_else(||anyhow::anyhow!("missing selected FP8 SWA export {name}"))?;
        anyhow::ensure!(candidates.next().is_none(), "duplicate selected FP8 SWA export {name}");
        cuteafd_ffi::inkling2::records::validate_fp8_swa_entry(name, entry)?;
    }
    Ok(())
}

/// Check the manifest against the actually attached native program table
/// before any candidate owners are allocated. The raw check also covers the
/// shared FP8 packer ABI (legacy global packers do not require this extra check).
pub fn require_fp8_swa_linked_programs(manifest: &serde_json::Value,
    programs: &cuteafd_ffi::programs::Programs<'_>, mini: bool, parts: usize, decode_rows: usize) -> anyhow::Result<()> {
    validate_fp8_swa_target_records(Some(manifest), mini, parts, decode_rows)?;
    let entries = manifest["programs"].as_array().expect("validated manifest");
    for name in fp8_swa_target_names(mini, parts, decode_rows)? {
        let entry = entries.iter().find(|entry|entry["name"] == name.as_str()).expect("validated entry");
        let spec = programs.spec(&name)?;
        let pointers = entry["pointers"].as_array().expect("validated pointers");
        let scalars = entry["scalars"].as_array().expect("validated scalars");
        let scratch = entry["scratch_bytes_at_capacity"].as_object().expect("validated scratch");
        anyhow::ensure!(spec.name == name && spec.geometry == entry["geometry"]
            && entry["capacity_rows"].as_u64() == Some(u64::from(spec.capacity_rows))
            && spec.pointers.iter().map(String::as_str).eq(pointers.iter().map(|p|p["name"].as_str().expect("validated name")))
            && spec.scalar_kinds.len() == scalars.len() && spec.scalar_kinds.iter().all(|&kind|kind == b'i')
            && spec.scratch.len() == scratch.len()
            && spec.scratch.iter().all(|(key,&bytes)|scratch.get(key).and_then(serde_json::Value::as_u64)==Some(bytes)),
            "Inkling FP8 SWA selected native role differs for {name}");
    }
    Ok(())
}

/// Candidate inventory for an exact native Inkling BMS head partition.
/// Runtime admission remains fail-closed in `validate_integer_target_records`.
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
    fn fp8_swa_writer_compiler_records_use_public_dispatch() -> anyhow::Result<()> {
        use cuteafd_ffi::inkling2::records::validate_entry;

        // These are the six actual shared FP8 packer records, not synthesized
        // descriptors. Both precision names must route after TP2 normalization.
        let manifest: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/inkling2_fp8_swa_records.json"))?;
        let records = manifest["programs"].as_array().unwrap();
        let mut writers = 0;
        for (family, suffix) in [("inkling2", ""), ("inkling2", "_tp2"), ("inkling2_mini", "")] {
            for precision in ["bf16", "f32"] {
                let name = format!("{family}_kv_pack_fp8_{precision}_v2{suffix}");
                let entry = records.iter().find(|e| e["name"] == name).unwrap();
                validate_entry(&name, entry)?;
                writers += 1;
                for field in ["cache_abi", "kv_format", "record_bytes", "scale_offset",
                              "max_rows", "heads", "dim", "input_dtype"] {
                    let mut bad = entry.clone();
                    bad["geometry"][field] = "corrupt".into();
                    assert!(validate_entry(&name, &bad).is_err(), "{name} geometry {field}");
                }
                for field in ["input_dtype", "max_rows", "kv_format"] {
                    let mut bad = entry.clone();
                    bad["params"][field] = "corrupt".into();
                    assert!(validate_entry(&name, &bad).is_err(), "{name} params {field}");
                }
                for idx in 0..4 {
                    for field in ["name", "shape", "role", "dtype"] {
                        let mut bad = entry.clone();
                        bad["pointers"][idx][field] = "corrupt".into();
                        assert!(validate_entry(&name, &bad).is_err(), "{name} pointer {idx} {field}");
                    }
                }
                let mut bad = entry.clone();
                bad["scalars"][0]["type"] = "int64".into();
                assert!(validate_entry(&name, &bad).is_err(), "{name} scalar");
                let mut bad = entry.clone();
                bad["scratch_bytes_at_capacity"]["scratch"] = 1024.into();
                assert!(validate_entry(&name, &bad).is_err(), "{name} scratch");
                let mut bad = entry.clone();
                bad["capacity_rows"] = 64.into();
                assert!(validate_entry(&name, &bad).is_err(), "{name} capacity");
            }
        }
        assert_eq!(writers, 6);
        Ok(())
    }

    #[test]
    fn fp8_swa_candidate_compiler_records_fail_closed_and_preserve_global_i8() -> anyhow::Result<()> {
        // 9 readers from #524 CPU AOT SM120, 6 FP8 packers + 15 unchanged
        // i8 global controls from the actual installed B6 manifest (same pin as Wave4 source).
        let manifest: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/inkling2_fp8_swa_records.json"))?;
        let records = manifest["programs"].as_array().unwrap();
        assert_eq!(records.len(), 30);
        assert_eq!((DEFAULT_KV,DEFAULT_SWA_KV),(Layout::I8,Layout::I8));
        for (mini,parts) in [(false,1),(false,2),(true,1)] {
            for rows in [64,128] {
                let names = fp8_swa_target_names(mini,parts,rows)?;
                assert_eq!(names.len(), if mini && rows == 128 { 5 } else { 4 });
                validate_fp8_swa_target_records(Some(&manifest),mini,parts,rows)?;
                // FP8 legacy global cannot hide missing local entries, and the
                // shipping i8 global records remain independently selected.
                validate_integer_target_records(Some(&manifest),mini,parts,rows,Layout::Fp8,Layout::Fp8)?;
                validate_integer_target_records(Some(&manifest),mini,parts,rows,Layout::I8,Layout::Fp8)?;
                assert!(validate_integer_target_records(None,mini,parts,rows,Layout::Fp8,Layout::Fp8).is_err());
                for (idx, entry) in records.iter().enumerate() {
                    let name = entry["name"].as_str().unwrap();
                    let selected = names.iter().any(|n|n==name);
                    let candidate = name.contains("_fp8_");
                    if candidate {
                        assert_eq!(selected_target_program(name,mini,parts,rows,Layout::I8,Layout::Fp8),selected);
                        assert!(!selected_target_program(name,mini,parts,rows,Layout::I8,Layout::I8));
                    }
                    let mut missing = manifest.clone();
                    missing["programs"].as_array_mut().unwrap().remove(idx);
                    assert_eq!(validate_fp8_swa_target_records(Some(&missing),mini,parts,rows).is_err(),selected);
                    if selected {
                        let mut duplicate=manifest.clone();
                        duplicate["programs"].as_array_mut().unwrap().push(entry.clone());
                        assert!(validate_fp8_swa_target_records(Some(&duplicate),mini,parts,rows).is_err());
                        for field in ["cache_abi","kv_format","record_bytes","scale_offset","max_rows","heads"] {
                            let mut bad=entry.clone();bad["geometry"][field]="corrupt".into();
                            assert!(cuteafd_ffi::inkling2::records::validate_fp8_swa_entry(name,&bad).is_err(),"{name} {field}");
                        }
                        for field in ["name","shape","role","dtype"] {
                            let mut bad=entry.clone();bad["pointers"][1][field]="corrupt".into();
                            assert!(cuteafd_ffi::inkling2::records::validate_fp8_swa_entry(name,&bad).is_err(),"{name} {field}");
                        }
                        let mut bad=entry.clone();bad["scalars"][0]["type"]="int64".into();
                        assert!(cuteafd_ffi::inkling2::records::validate_fp8_swa_entry(name,&bad).is_err());
                        let mut bad=entry.clone();bad["scratch_bytes_at_capacity"]["scratch"]=2048.into();
                        assert!(cuteafd_ffi::inkling2::records::validate_fp8_swa_entry(name,&bad).is_err());
                    }
                }
                assert!(cuteafd_core::require_p3d_row_serving(
                    if mini { "inkling2_mini" } else { "inkling2" },Layout::I8,Some(Layout::Fp8)).is_err());
            }
        }
        assert!(fp8_swa_target_names(true,2,64).is_err());
        assert!(fp8_swa_target_names(false,1,129).is_err());
        Ok(())
    }

    #[test]
    fn bms_targets_are_not_admitted_by_existing_k1_exports() -> anyhow::Result<()> {
        let manifest: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/inkling2_integer_records.json"))?;
        assert_eq!((DEFAULT_KV, DEFAULT_SWA_KV), (Layout::I8, Layout::I8));
        for &layout in Layout::BMS {
            assert!(matches!(Layout::resolve(layout.format()),
                Err(cuteafd_core::KvFormatError::NeedsBmsRollout { .. })));
            for mini in [false, true] {
                for parts in if mini { vec![1] } else { vec![1, 2] } {
                    for rows in [64, 128] {
                        assert!(validate_integer_target_records(Some(&manifest), mini, parts,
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
            "../../../tests/fixtures/inkling2_bms_records.json"))?;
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
                    let err = validate_integer_target_records(Some(&manifest),mini,parts,rows,global,Layout::I8).unwrap_err();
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
            "../../../tests/fixtures/inkling2_integer_records.json"))?;
        let validate = |m: &serde_json::Value| super::validate_integer_target_records(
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
        assert!(super::validate_integer_target_records(None, true, 1, 64, Layout::I8I4, Layout::Bf16).is_err());
        super::validate_integer_target_records(None, true, 1, 64, Layout::Fp8, Layout::Bf16)?;
        Ok(())
    }

    #[test]
    fn target_record_inventory_keeps_only_bound_global_ring_and_capacity() {
        for mini in [false, true] {
            for parts in if mini { vec![1] } else { vec![1, 2] } {
                let family = if mini { "inkling2_mini" } else { "inkling2" };
                let tp = if parts == 2 { "_tp2" } else { "" };
                for &format in Layout::ALL {
                    for swa in [Layout::Bf16, Layout::I8] {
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
