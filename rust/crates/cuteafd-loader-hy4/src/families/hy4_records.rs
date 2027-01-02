//! KV record programs shared by Hy4 and Hy4-flash: what a launch needs, and whether the
//! installed set has it. Each family lists its own programs and the record each one is for.

use crate::families::hy4_common::HEAD_STEM;
use cuteafd_loader_placement::formats::native_attention::NativeLayout;
use cuteafd_loader_placement::formats::trellis_core::CoreSplit;
use cuteafd_loader_placement::{placement::inventory::ProgramEntry, placement::inventory::ProgramsManifest};
use cuteafd_loader_placement::{placement::planner::native_attention::NativeProgram, placement::planner::native_attention::NativePrograms};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{check_installed_programs, InstalledProgramErrors, MlaKvLayout};
use cuteafd_ffi::draft_projection::ProjectionOutput;
use cuteafd_ffi::programs::ProgramSpec;
use std::collections::BTreeMap;
use std::path::Path;

/// What one launch reads and writes: `gpus` target ranks, ContextSplit's gathered staging and
/// partials, and the DFly2 drafter over `draft_tp` ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordScope {
    pub gpus: usize,
    pub context_split: bool,
    pub draft_tp: Option<usize>,
}

/// Every KV program a launch loads, with the record it must be compiled for.
pub type RecordPrograms = BTreeMap<String, MlaKvLayout>;

/// Heads reads the full local index on both ranks. Check the actual two-rank
/// decoder ABI before restart, including on narrow launches where the wide
/// manifest validator does not run. ContextSplit uses partials for decode.
pub fn require_hy4_installed(
    manifest: Option<&Path>,
    layout: MlaKvLayout,
    scope: RecordScope,
    decode_rows: usize,
) -> Result<()> {
    if layout.int().is_none() { return Ok(()); }
    let programs = crate::families::hy4::records::record_programs(layout, scope);
    let path = manifest.context("Hy4 integer KV records need the installed PROGRAMS.json")?;
    let value = read_manifest_json(path)?;
    require_in_manifest("Hy4", &value, &programs)?;
    if scope.gpus == 2 && !scope.context_split {
        let name = format!("hy42_mla_dsa_decode_{}", layout.program_tag());
        check_mla_decode_geom(&selected_program_spec(&value, &name)?, 32, 2048, decode_rows)?;
    }
    Ok(())
}

/// Refuses a launch with an integer record unless the installed `PROGRAMS.json` lists each of its
/// integer programs once, compiled for that record on either card. BF16 and FP8 programs are in every build; the
/// daemon checks the record of each program it loads, whatever its format. A BMS launch (`i4m`,
/// `i4m:i8`) missing any of its programs is refused as [`cuteafd_core::BmsKernelsNotExported`].
pub fn require_installed(family: &'static str, manifest: Option<&Path>, programs: &RecordPrograms) -> Result<()> {
    if programs.values().all(|layout| layout.int().is_none()) { return Ok(()); }
    let path = manifest.with_context(|| format!("{family} integer KV records need the installed PROGRAMS.json"))?;
    let text = std::fs::read_to_string(path).with_context(|| format!("reading PROGRAMS.json at {}", path.display()))?;
    let value: serde_json::Value = serde_json::from_str(&text)
        .with_context(|| format!("parsing PROGRAMS.json at {}", path.display()))?;
    require_in_manifest(family, &value, programs)
}

pub fn require_in_manifest(family: &'static str, manifest: &serde_json::Value, programs: &RecordPrograms) -> Result<()> {
    ensure!(manifest["programs"].is_array(), "PROGRAMS.json has no programs");
    // A BMS pre-pass leaves BF16 rows, no record: only its presence is checked.
    let integer = programs.iter().filter(|(name, layout)| layout.int().is_some()
            && !name.ends_with(crate::families::hy4_bms::LATENT_STEM))
        .map(|(name, layout)| (name.clone(), *layout)).collect();
    let InstalledProgramErrors { missing, wrong } = check_installed_programs(manifest, &integer);
    if let Some(bms) = programs.values().find(|layout| layout.is_bms()) {
        let listed: std::collections::BTreeSet<&str> = manifest["programs"].as_array().into_iter().flatten()
            .filter_map(|entry| entry["name"].as_str()).collect();
        let names: Vec<String> = programs.keys().cloned().collect();
        cuteafd_core::require_bms_exported(family, "MLA_KV_CACHE", bms.label(), &names, |name| listed.contains(name))?;
    }
    ensure!(wrong.is_empty(), "{family} KV records: {}", wrong.join("; "));
    ensure!(missing.is_empty(), "this build has no {family} programs for the selected KV records: {} missing ({})",
        missing.len(), missing.join(", "));
    Ok(())
}

/// Validates every KV program in `programs` (including BF16 and FP8, never skipping float records)
/// against an installed `PROGRAMS.json` manifest.
pub fn require_all_in_manifest(
    family: &'static str,
    manifest: &serde_json::Value,
    programs: &RecordPrograms,
) -> Result<()> {
    ensure!(manifest["programs"].is_array(), "PROGRAMS.json has no programs");
    let checked = programs
        .iter()
        .filter(|(name, _)| !name.ends_with(crate::families::hy4_bms::LATENT_STEM))
        .map(|(name, layout)| (name.clone(), *layout))
        .collect();
    let InstalledProgramErrors { missing, wrong } = check_installed_programs(manifest, &checked);
    if let Some(bms) = programs.values().find(|layout| layout.is_bms()) {
        let listed: std::collections::BTreeSet<&str> = manifest["programs"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|entry| entry["name"].as_str())
            .collect();
        let names: Vec<String> = programs.keys().cloned().collect();
        cuteafd_core::require_bms_exported(family, "MLA_KV_CACHE", bms.label(), &names, |name| listed.contains(name))?;
    }
    ensure!(wrong.is_empty(), "{family} KV records: {}", wrong.join("; "));
    ensure!(
        missing.is_empty(),
        "this build has no {family} programs for the selected KV records: {} missing ({})",
        missing.len(),
        missing.join(", ")
    );
    Ok(())
}

fn read_manifest_json(path: &Path) -> Result<serde_json::Value> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading PROGRAMS.json at {}", path.display()))?;
    serde_json::from_str(&text)
        .with_context(|| format!("parsing PROGRAMS.json at {}", path.display()))
}

fn selected_program_spec(manifest: &serde_json::Value, name: &str) -> Result<ProgramSpec> {
    let entries = manifest["programs"]
        .as_array()
        .context("PROGRAMS.json has no programs")?;
    let mut matches = entries
        .iter()
        .filter(|entry| entry["name"].as_str() == Some(name));
    let entry = matches
        .next()
        .with_context(|| format!("installed PROGRAMS.json missing required program {name}"))?;
    ensure!(
        matches.next().is_none(),
        "installed PROGRAMS.json lists duplicate program {name}"
    );
    Ok(ProgramEntry::from_manifest(entry)
        .with_context(|| format!("invalid PROGRAMS.json entry for {name}"))?
        .spec)
}

fn check_abi(
    spec: &ProgramSpec,
    pointers: &[&str],
    scalars: &[u8],
    min_rows: usize,
) -> Result<()> {
    ensure!(
        spec.pointers.iter().map(String::as_str).eq(pointers.iter().copied())
            && spec.scalar_kinds == scalars
            && spec.capacity_rows as usize >= min_rows,
        "{}: ABI/capacity mismatch (expected pointers={pointers:?}, scalars={scalars:?}, capacity>={min_rows}, got pointers={:?}, scalars={:?}, capacity={})",
        spec.name,
        spec.pointers,
        spec.scalar_kinds,
        spec.capacity_rows
    );
    Ok(())
}

fn check_router_m128(spec: &ProgramSpec, hidden: u64, experts: u64, decode_rows: usize) -> Result<()> {
    check_abi(spec, &["x", "w", "logits"], b"i", decode_rows)?;
    let g = &spec.geometry;
    ensure!(
        g["hidden"].as_u64() == Some(hidden)
            && g["experts"].as_u64() == Some(experts)
            && g["skinny_max_rows"].as_u64() == Some(128)
            && g["exact_row_cap"].as_u64() == Some(128),
        "{}: wide router geometry mismatch (expected hidden={hidden}, experts={experts}, skinny_max_rows=128, exact_row_cap=128, got {g:?})",
        spec.name
    );
    Ok(())
}

fn check_sink_gate_uv_m128(spec: &ProgramSpec, heads: u64, decode_rows: usize) -> Result<()> {
    check_abi(spec, &["attn", "w_uv", "gate", "lse", "sink", "out"], b"i", decode_rows)?;
    let g = &spec.geometry;
    ensure!(
        g["heads"].as_u64() == Some(heads)
            && g["v_head_dim"].as_u64() == Some(256)
            && g["kv_lora_rank"].as_u64() == Some(512)
            && g["exact_row_cap"]
                .as_u64()
                .is_some_and(|cap| cap >= decode_rows as u64),
        "{}: wide sink_gate_uv geometry mismatch (expected heads={heads}, v_head_dim=256, kv_lora_rank=512, exact_row_cap>={decode_rows}, got {g:?})",
        spec.name
    );
    Ok(())
}

const MLA_ATTN_POINTERS: [&str; 8] = [
    "query",
    "kv_cache",
    "page_table",
    "cache_seqlens",
    "cu_seqlens_q",
    "attn",
    "lse",
    "scratch",
];

fn check_mla_decode_geom(
    spec: &ProgramSpec,
    expected_heads: u64,
    expected_max_context: u64,
    decode_rows: usize,
) -> Result<()> {
    check_abi(spec, &MLA_ATTN_POINTERS, b"iili", decode_rows)?;
    let g = &spec.geometry;
    let num_splits = g["num_splits"]
        .as_u64()
        .with_context(|| format!("{} lacks MLA geometry num_splits", spec.name))?;
    ensure!(
        g["heads"].as_u64() == Some(expected_heads)
            && g["max_context"].as_u64() == Some(expected_max_context)
            && (1..=16).contains(&num_splits),
        "{}: MLA decode geometry mismatch (expected heads={expected_heads}, max_context={expected_max_context}, num_splits=1..=16, got {g:?})",
        spec.name
    );
    Ok(())
}

fn check_mla_partial_geom(spec: &ProgramSpec, expected_head_count: u64, decode_rows: usize) -> Result<()> {
    check_abi(spec, &MLA_ATTN_POINTERS, b"ili", decode_rows)?;
    let g = &spec.geometry;
    let num_splits = g["num_splits"]
        .as_u64()
        .with_context(|| format!("{} lacks MLA geometry num_splits", spec.name))?;
    ensure!(
        g["head_count"].as_u64() == Some(expected_head_count)
            && (2..=16).contains(&num_splits),
        "{}: ContextSplit DSA partial geometry mismatch (expected head_count={expected_head_count}, num_splits=2..=16, got {g:?})",
        spec.name
    );
    Ok(())
}

/// Validate Hy4 / Hy4-flash non-head native FP8 projections for decode width `decode_rows`
/// via [`NativePrograms::resolve_decode`]. When `manifest` is `Some`, fails closed unless every
/// required `native_attention_*_m128[_f32]` export is present with valid geometry and `<= 256 B` scratch.
/// When `manifest` is `None`, validates only shape/row legality (offline estimation).
pub fn validate_hy4_native_fp8_decode(
    family: &'static str,
    fp8_layouts: &[(&str, &NativeLayout)],
    decode_rows: usize,
    manifest: Option<&ProgramsManifest>,
) -> Result<()> {
    let requests: Vec<NativeProgram<'_>> = fp8_layouts
        .iter()
        .filter(|(stem, _)| *stem != HEAD_STEM)
        .map(|(_, layout)| NativeProgram {
            layout,
            output: if layout.ranks > 1 && layout.split == CoreSplit::Input {
                ProjectionOutput::F32
            } else {
                ProjectionOutput::Bf16
            },
        })
        .collect();
    if requests.is_empty() {
        return Ok(());
    }
    let resolved = NativePrograms::resolve_decode(&requests, decode_rows, manifest)
        .map_err(|error| anyhow::anyhow!("{family} native FP8 decode_rows={decode_rows} exports refused: {error}"))?;
    ensure!(
        resolved.fp8_scratch_bytes <= 256,
        "{family} native FP8 decode_rows={decode_rows} scratch {} exceeds 256 B admission",
        resolved.fp8_scratch_bytes
    );
    Ok(())
}

/// Fail-closed installed-manifest validation for Hy4 wide decode (`decode_rows > 64`),
/// shared by planner (`admission::gather`) and serve (`serve-hy4`).
pub fn validate_hy4_wide_decode_manifest(
    manifest: &serde_json::Value,
    gpus: usize,
    kv_format: MlaKvLayout,
    context_split: bool,
    draft_tp: Option<usize>,
    decode_rows: usize,
    fp8_layouts: &[(&str, &NativeLayout)],
) -> Result<()> {
    if decode_rows <= 64 {
        return Ok(());
    }
    ensure!(
        matches!(gpus, 1 | 2) && decode_rows <= 128 && (!context_split || gpus == 2),
        "invalid Hy4 wide decode request (gpus={gpus}, context_split={context_split}, decode_rows={decode_rows})"
    );
    let prefix = if gpus == 1 { "hy4" } else { "hy42" };
    let tag = kv_format.program_tag();

    // 1. Wide router, sink+gate+UV, and DSA index top-k decode exports.
    check_router_m128(&selected_program_spec(manifest, &format!("{prefix}_router_m128"))?, 6144, 256, decode_rows)?;
    check_sink_gate_uv_m128(
        &selected_program_spec(manifest, &format!("{prefix}_mla_sink_gate_uv_dsa_m128"))?,
        (64 / gpus) as u64,
        decode_rows,
    )?;
    let idx_topk = selected_program_spec(manifest, &format!("{prefix}_index_topk_decode_m128"))?;
    check_abi(
        &idx_topk,
        &[
            "q_fp8",
            "weights",
            "index_k_cache",
            "page_table",
            "cache_lengths",
            "output_indices",
            "scratch",
        ],
        b"iii",
        decode_rows,
    )?;
    ensure!(
        idx_topk.scratch.get("scratch").copied().is_some_and(|b| b > 0),
        "{}: missing non-zero scratch_bytes_at_capacity.scratch",
        idx_topk.name
    );
    if context_split {
        let scored = selected_program_spec(manifest, "hy42_scored_index_topk_decode_m128")?;
        check_abi(
            &scored,
            &["q", "weights", "cache", "table", "lengths", "indices", "scores", "scratch"],
            b"iiiiii",
            decode_rows,
        )?;
        ensure!(
            scored.scratch.get("scratch").copied().is_some_and(|b| b > 0),
            "{}: missing non-zero scratch_bytes_at_capacity.scratch",
            scored.name
        );
    }

    // 2. All KV record programs (including BF16 and FP8) and wide decode capacity on MLA decode/partials.
    let records = crate::families::hy4::records::record_programs(
        kv_format,
        RecordScope { gpus, context_split, draft_tp },
    );
    require_all_in_manifest("Hy4", manifest, &records)?;
    check_mla_decode_geom(
        &selected_program_spec(manifest, &format!("{prefix}_mla_dsa_decode_{tag}"))?,
        (64 / gpus) as u64,
        2048,
        decode_rows,
    )?;
    if context_split {
        for head in [0, 32] {
            check_mla_partial_geom(
                &selected_program_spec(manifest, &format!("{prefix}_mla_dsa_partial_{tag}_h{head}"))?,
                32,
                decode_rows,
            )?;
        }
    }

    // 3. Native FP8 m128 decode projections (fp8-compact) via shared NativePrograms::resolve_decode.
    if fp8_layouts.iter().any(|(stem, _)| *stem != HEAD_STEM) {
        let native_manifest = ProgramsManifest::from_manifest(manifest)
            .context("parsing native FP8 entries from PROGRAMS.json")?;
        validate_hy4_native_fp8_decode("Hy4", fp8_layouts, decode_rows, Some(&native_manifest))?;
    }
    Ok(())
}

/// Path wrapper for [`validate_hy4_wide_decode_manifest`].
pub fn require_hy4_wide_decode_installed(
    manifest_path: &Path,
    gpus: usize,
    kv_format: MlaKvLayout,
    context_split: bool,
    draft_tp: Option<usize>,
    decode_rows: usize,
    fp8_layouts: &[(&str, &NativeLayout)],
) -> Result<()> {
    if decode_rows <= 64 {
        return Ok(());
    }
    let manifest = read_manifest_json(manifest_path)?;
    validate_hy4_wide_decode_manifest(&manifest, gpus, kv_format, context_split, draft_tp, decode_rows, fp8_layouts)
}

/// Fail-closed installed-manifest validation for Hy4-flash wide decode (`decode_rows > 64`),
/// shared by planner (`admission::gather`) and serve (`serve-hy4f`). Never skips BF16 or FP8.
pub fn validate_hy4_flash_wide_decode_manifest(
    manifest: &serde_json::Value,
    gpus: usize,
    formats: crate::families::hy4_flash::records::KvFormats,
    context_split: bool,
    draft_tp: Option<usize>,
    decode_rows: usize,
    fp8_layouts: &[(&str, &NativeLayout)],
) -> Result<()> {
    if decode_rows <= 64 {
        return Ok(());
    }
    ensure!(
        matches!(gpus, 1 | 2) && decode_rows <= 128 && (!context_split || gpus == 2),
        "invalid Hy4-flash wide decode request (gpus={gpus}, context_split={context_split}, decode_rows={decode_rows})"
    );
    let prefix = if gpus == 1 { "hy4f" } else { "hy4f2" };
    let (dsa_tag, swa_tag) = (formats.dsa.program_tag(), formats.swa.program_tag());

    // 1. Wide router, DSA + SWA sink+gate+UV, and SWA decode m128 exports (for ALL KV formats incl. BF16/FP8).
    check_router_m128(&selected_program_spec(manifest, &format!("{prefix}_router_m128"))?, 3072, 512, decode_rows)?;
    check_sink_gate_uv_m128(
        &selected_program_spec(manifest, &format!("{prefix}_mla_sink_gate_uv_dsa_m128"))?,
        (32 / gpus) as u64,
        decode_rows,
    )?;
    check_sink_gate_uv_m128(
        &selected_program_spec(manifest, &format!("{prefix}_mla_sink_gate_uv_swa_m128"))?,
        (64 / gpus) as u64,
        decode_rows,
    )?;
    let swa_name = format!("{prefix}_mla_swa_decode_{swa_tag}_m128");
    let swa_spec = selected_program_spec(manifest, &swa_name)?;
    check_mla_decode_geom(&swa_spec, (64 / gpus) as u64, 512, decode_rows)?;

    // 2. All KV record programs (including BF16 and FP8, never skipped!) and MLA decode/partial capacities.
    let records = crate::families::hy4_flash::records::record_programs_for_rows(
        formats,
        RecordScope { gpus, context_split, draft_tp },
        decode_rows,
    );
    require_all_in_manifest("Hy4-flash", manifest, &records)?;
    check_mla_decode_geom(
        &selected_program_spec(manifest, &format!("{prefix}_mla_dsa_decode_{dsa_tag}"))?,
        (32 / gpus) as u64,
        2048,
        decode_rows,
    )?;
    if context_split {
        for head in [0, 16] {
            check_mla_partial_geom(
                &selected_program_spec(manifest, &format!("{prefix}_mla_dsa_partial_{dsa_tag}_h{head}"))?,
                16,
                decode_rows,
            )?;
        }
    }

    // 3. Native FP8 m128 decode projections (fp8-compact) via shared NativePrograms::resolve_decode.
    if fp8_layouts.iter().any(|(stem, _)| *stem != HEAD_STEM) {
        let native_manifest = ProgramsManifest::from_manifest(manifest)
            .context("parsing native FP8 entries from PROGRAMS.json")?;
        validate_hy4_native_fp8_decode("Hy4-flash", fp8_layouts, decode_rows, Some(&native_manifest))?;
    }
    Ok(())
}

/// Path wrapper for [`validate_hy4_flash_wide_decode_manifest`].
pub fn require_hy4_flash_wide_decode_installed(
    manifest_path: &Path,
    gpus: usize,
    formats: crate::families::hy4_flash::records::KvFormats,
    context_split: bool,
    draft_tp: Option<usize>,
    decode_rows: usize,
    fp8_layouts: &[(&str, &NativeLayout)],
) -> Result<()> {
    if decode_rows <= 64 {
        return Ok(());
    }
    let manifest = read_manifest_json(manifest_path)?;
    validate_hy4_flash_wide_decode_manifest(
        &manifest,
        gpus,
        formats,
        context_split,
        draft_tp,
        decode_rows,
        fp8_layouts,
    )
}

/// A manifest entry for `name`, as the exporter records a program compiled for `layout`.
#[cfg(any(test, feature = "test-support"))]
pub fn exported_entry(name: &str, layout: MlaKvLayout) -> serde_json::Value {
    if name.starts_with("hy42_mla_dsa_decode_") && !layout.is_bms() {
        return mla_attn_entry(name, layout, 32, 2048, 4096);
    }
    basic_entry(name, layout)
}

#[cfg(any(test, feature = "test-support"))]
fn basic_entry(name: &str, layout: MlaKvLayout) -> serde_json::Value {
    let bytes = layout.record_bytes();
    let geometry = if name.contains("_gather_") {
        serde_json::json!({"row_bytes": bytes, "page_bytes": layout.page_bytes(cuteafd_core::MLA_ROPE_DIMS, 64)})
    } else if name.ends_with(crate::families::hy4_bms::LATENT_STEM) { serde_json::json!({"rope": 64}) }
    else if layout.is_bms() { cuteafd_core::bms_mla_program_geometry(layout).unwrap() }
    else { serde_json::json!({"kv_cache": layout.kernel_kv_cache(true)}) };
    serde_json::json!({"name": name, "geometry": geometry})
}

/// `entry` with a plan for each card class, compiled for `first` (170 SMs) and `second` (188).
#[cfg(any(test, feature = "test-support"))]
pub fn planned_entry(name: &str, first: MlaKvLayout, second: MlaKvLayout) -> serde_json::Value {
    let plan = |sms: u32, layout| serde_json::json!({"sm_count": sms, "scratch_bytes_at_capacity": {},
        "geometry": exported_entry(name, layout)["geometry"]});
    serde_json::json!({"name": name, "geometry": exported_entry(name, first)["geometry"],
        "card_plans": [plan(170, first), plan(188, second)]})
}

/// Every one of `programs`, as the exporter records it.
#[cfg(any(test, feature = "test-support"))]
pub fn exported_manifest(programs: &RecordPrograms) -> serde_json::Value {
    serde_json::json!({"programs": programs.iter().map(|(name, layout)| exported_entry(name, *layout)).collect::<Vec<_>>()})
}

/// Checks every one of `programs`, whatever its record, against the published placement inputs,
/// as the daemon checks each before loading it.
#[cfg(any(test, feature = "test-support"))]
pub fn assert_published(programs: &RecordPrograms) -> Result<()> {
    let path = cuteafd_core::paths::placement_inputs_manifest().context("CuteAFD builds root unavailable")?;
    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)
        .with_context(|| format!("required installed PROGRAMS.json: {}", path.display()))?)?;
    let errors = check_installed_programs(&manifest, programs);
    ensure!(errors == InstalledProgramErrors::default(), "{errors:?}");
    Ok(())
}

/// Checks that `programs` needs each of its integer entries, compiled for exactly its record.
#[cfg(any(test, feature = "test-support"))]
pub fn assert_each_program_is_required(family: &'static str, programs: &RecordPrograms) {
    use cuteafd_core::PhysicalKvLayout;
    let complete = exported_manifest(programs);
    require_in_manifest(family, &complete, programs).unwrap();
    for (index, (name, layout)) in programs.iter().enumerate().filter(|(_, (_, layout))| layout.int().is_some()) {
        let mut without = complete.clone();
        without["programs"].as_array_mut().unwrap().remove(index);
        let error = require_in_manifest(family, &without, programs).unwrap_err().to_string();
        assert!(error.contains("1 missing") && error.contains(name.as_str()), "{name}: {error}");
        for other in MlaKvLayout::ALL.iter().filter(|other| *other != layout) {
            let mut mixed = complete.clone();
            mixed["programs"][index] = exported_entry(name, *other);
            let error = require_in_manifest(family, &mixed, programs).unwrap_err().to_string();
            assert!(error.contains(name.as_str()) && error.contains("was compiled for"), "{name} {other:?}: {error}");
            mixed["programs"][index] = planned_entry(name, *layout, *other);
            let error = require_in_manifest(family, &mixed, programs).unwrap_err().to_string();
            assert!(error.contains(name.as_str()) && error.contains("was compiled for"), "{name} 188 plan {other:?}: {error}");
        }
        let mut planned = complete.clone();
        planned["programs"][index] = planned_entry(name, *layout, *layout);
        require_in_manifest(family, &planned, programs).unwrap();
        planned["programs"][index]["card_plans"] = serde_json::Value::Null;
        assert!(require_in_manifest(family, &planned, programs).unwrap_err().to_string().contains(name.as_str()), "{name}");
        let mut repeated = complete.clone();
        repeated["programs"].as_array_mut().unwrap().push(exported_entry(name, *layout));
        let error = require_in_manifest(family, &repeated, programs).unwrap_err().to_string();
        assert!(error.contains(&format!("{name} is listed 2 times")), "{error}");
    }
}

#[cfg(any(test, feature = "test-support"))]
pub fn fp8_m128_entry(k: usize, n: usize, output: ProjectionOutput) -> serde_json::Value {
    let name = cuteafd_ffi::native_attention::name_scheduled(
        k,
        n,
        128,
        output,
        cuteafd_ffi::draft_projection::ProjectionSchedule::RowTiled,
    );
    serde_json::json!({
        "name": name,
        "capacity_rows": 128,
        "pointers": [{"name": "x"}, {"name": "weight"}, {"name": "scales"}, {"name": "out"}, {"name": "scratch"}],
        "scalars": [{"type": "int32"}],
        "scratch_bytes_at_capacity": {"scratch": 256},
        "geometry": {
            "input_features": k,
            "output_features": n,
            "output_dtype": output.torch_dtype(),
            "max_rows": 128,
            "decode_rows": 128,
            "scale_block": 128,
            "storage": "row_major_e4m3",
            "reduction": "canonical_fp8_gemv128_w8a16"
        }
    })
}

#[cfg(any(test, feature = "test-support"))]
fn mla_attn_entry(
    name: &str,
    layout: MlaKvLayout,
    heads: u64,
    max_context: u64,
    capacity_rows: u64,
) -> serde_json::Value {
    let mut geometry = basic_entry(name, layout)["geometry"].clone();
    let obj = geometry.as_object_mut().unwrap();
    obj.insert("heads".into(), serde_json::json!(heads));
    obj.insert("max_context".into(), serde_json::json!(max_context));
    obj.insert("num_splits".into(), serde_json::json!(8));
    serde_json::json!({
        "name": name,
        "capacity_rows": capacity_rows,
        "pointers": MLA_ATTN_POINTERS.map(|p| serde_json::json!({"name": p})),
        "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int64"}, {"type": "int32"}],
        "scratch_bytes_at_capacity": {"scratch": 33_685_504},
        "geometry": geometry
    })
}

#[cfg(any(test, feature = "test-support"))]
fn mla_partial_entry(
    name: &str,
    layout: MlaKvLayout,
    head_count: u64,
    capacity_rows: u64,
) -> serde_json::Value {
    let mut geometry = exported_entry(name, layout)["geometry"].clone();
    let obj = geometry.as_object_mut().unwrap();
    obj.insert("head_count".into(), serde_json::json!(head_count));
    obj.insert("num_splits".into(), serde_json::json!(8));
    serde_json::json!({
        "name": name,
        "capacity_rows": capacity_rows,
        "pointers": MLA_ATTN_POINTERS.map(|p| serde_json::json!({"name": p})),
        "scalars": [{"type": "int32"}, {"type": "int64"}, {"type": "int32"}],
        "scratch_bytes_at_capacity": {"scratch": 33_685_504},
        "geometry": geometry
    })
}

/// Complete valid wide (`m128`) manifest for Hy4 with the requested KV format, scope, and optional FP8 layouts.
#[cfg(any(test, feature = "test-support"))]
pub fn wide_hy4_manifest(
    kv_format: MlaKvLayout,
    scope: RecordScope,
    fp8_layouts: &[(&str, &NativeLayout)],
) -> serde_json::Value {
    let prefix = if scope.gpus == 1 { "hy4" } else { "hy42" };
    let heads = (64 / scope.gpus) as u64;
    let records = crate::families::hy4::records::record_programs(kv_format, scope);
    let mut programs: Vec<serde_json::Value> = records
        .iter()
        .map(|(name, layout)| {
            if name.starts_with(&format!("{prefix}_mla_dsa_decode_")) {
                mla_attn_entry(name, *layout, heads, 2048, 4096)
            } else if name.starts_with(&format!("{prefix}_mla_dsa_partial_")) {
                mla_partial_entry(name, *layout, 32, 4096)
            } else {
                exported_entry(name, *layout)
            }
        })
        .collect();
    programs.push(serde_json::json!({
        "name": format!("{prefix}_router_m128"),
        "capacity_rows": 128,
        "pointers": [{"name": "x"}, {"name": "w"}, {"name": "logits"}],
        "scalars": [{"type": "int32"}],
        "scratch_bytes_at_capacity": {},
        "geometry": {"hidden": 6144, "experts": 256, "skinny_max_rows": 128, "exact_row_cap": 128}
    }));
    programs.push(serde_json::json!({
        "name": format!("{prefix}_mla_sink_gate_uv_dsa_m128"),
        "capacity_rows": 128,
        "pointers": [
            {"name": "attn"}, {"name": "w_uv"}, {"name": "gate"},
            {"name": "lse"}, {"name": "sink"}, {"name": "out"}
        ],
        "scalars": [{"type": "int32"}],
        "scratch_bytes_at_capacity": {},
        "geometry": {"heads": heads, "v_head_dim": 256, "kv_lora_rank": 512, "exact_row_cap": 128}
    }));
    programs.push(serde_json::json!({
        "name": format!("{prefix}_index_topk_decode_m128"),
        "capacity_rows": 128,
        "pointers": [
            {"name": "q_fp8"}, {"name": "weights"}, {"name": "index_k_cache"},
            {"name": "page_table"}, {"name": "cache_lengths"},
            {"name": "output_indices"}, {"name": "scratch"}
        ],
        "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
        "scratch_bytes_at_capacity": {"scratch": 4_194_304},
        "geometry": {"topk": 2048}
    }));
    if scope.context_split {
        programs.push(serde_json::json!({
            "name": "hy42_scored_index_topk_decode_m128",
            "capacity_rows": 128,
            "pointers": [
                {"name": "q"}, {"name": "weights"}, {"name": "cache"}, {"name": "table"},
                {"name": "lengths"}, {"name": "indices"}, {"name": "scores"}, {"name": "scratch"}
            ],
            "scalars": [
                {"type": "int32"}, {"type": "int32"}, {"type": "int32"},
                {"type": "int32"}, {"type": "int32"}, {"type": "int32"}
            ],
            "scratch_bytes_at_capacity": {"scratch": 4_194_304},
            "geometry": {"topk": 2048}
        }));
    }
    let mut seen_fp8 = std::collections::BTreeSet::new();
    for (stem, layout) in fp8_layouts {
        if *stem == HEAD_STEM {
            continue;
        }
        let output = if layout.ranks > 1 && layout.split == CoreSplit::Input {
            ProjectionOutput::F32
        } else {
            ProjectionOutput::Bf16
        };
        let [n, k] = layout.shape;
        if seen_fp8.insert((k, n, output == ProjectionOutput::F32)) {
            programs.push(fp8_m128_entry(k, n, output));
        }
    }
    serde_json::json!({"programs": programs})
}

/// Complete valid wide (`m128`) manifest for Hy4-flash with the requested KV formats, scope, and optional FP8 layouts.
#[cfg(any(test, feature = "test-support"))]
pub fn wide_hy4_flash_manifest(
    formats: crate::families::hy4_flash::records::KvFormats,
    scope: RecordScope,
    fp8_layouts: &[(&str, &NativeLayout)],
) -> serde_json::Value {
    let prefix = if scope.gpus == 1 { "hy4f" } else { "hy4f2" };
    let dsa_heads = (32 / scope.gpus) as u64;
    let swa_heads = (64 / scope.gpus) as u64;
    let records = crate::families::hy4_flash::records::record_programs_for_rows(formats, scope, 128);
    let mut programs: Vec<serde_json::Value> = records
        .iter()
        .map(|(name, layout)| {
            if name.starts_with(&format!("{prefix}_mla_dsa_decode_")) {
                mla_attn_entry(name, *layout, dsa_heads, 2048, 4096)
            } else if name.starts_with(&format!("{prefix}_mla_swa_decode_")) {
                mla_attn_entry(name, *layout, swa_heads, 512, 128)
            } else if name.starts_with(&format!("{prefix}_mla_dsa_partial_")) {
                mla_partial_entry(name, *layout, 16, 4096)
            } else {
                exported_entry(name, *layout)
            }
        })
        .collect();
    programs.push(serde_json::json!({
        "name": format!("{prefix}_router_m128"),
        "capacity_rows": 128,
        "pointers": [{"name": "x"}, {"name": "w"}, {"name": "logits"}],
        "scalars": [{"type": "int32"}],
        "scratch_bytes_at_capacity": {},
        "geometry": {"hidden": 3072, "experts": 512, "skinny_max_rows": 128, "exact_row_cap": 128}
    }));
    programs.push(serde_json::json!({
        "name": format!("{prefix}_mla_sink_gate_uv_dsa_m128"),
        "capacity_rows": 128,
        "pointers": [
            {"name": "attn"}, {"name": "w_uv"}, {"name": "gate"},
            {"name": "lse"}, {"name": "sink"}, {"name": "out"}
        ],
        "scalars": [{"type": "int32"}],
        "scratch_bytes_at_capacity": {},
        "geometry": {"heads": dsa_heads, "v_head_dim": 256, "kv_lora_rank": 512, "exact_row_cap": 128}
    }));
    programs.push(serde_json::json!({
        "name": format!("{prefix}_mla_sink_gate_uv_swa_m128"),
        "capacity_rows": 128,
        "pointers": [
            {"name": "attn"}, {"name": "w_uv"}, {"name": "gate"},
            {"name": "lse"}, {"name": "sink"}, {"name": "out"}
        ],
        "scalars": [{"type": "int32"}],
        "scratch_bytes_at_capacity": {},
        "geometry": {"heads": swa_heads, "v_head_dim": 256, "kv_lora_rank": 512, "exact_row_cap": 128}
    }));
    let mut seen_fp8 = std::collections::BTreeSet::new();
    for (stem, layout) in fp8_layouts {
        if *stem == HEAD_STEM {
            continue;
        }
        let output = if layout.ranks > 1 && layout.split == CoreSplit::Input {
            ProjectionOutput::F32
        } else {
            ProjectionOutput::Bf16
        };
        let [n, k] = layout.shape;
        if seen_fp8.insert((k, n, output == ProjectionOutput::F32)) {
            programs.push(fp8_m128_entry(k, n, output));
        }
    }
    serde_json::json!({"programs": programs})
}

#[cfg(test)]
mod wide_decode_tests {
    use super::*;

    fn remove_program(manifest: &serde_json::Value, name: &str) -> serde_json::Value {
        let mut out = manifest.clone();
        out["programs"]
            .as_array_mut()
            .unwrap()
            .retain(|entry| entry["name"].as_str() != Some(name));
        out
    }

    #[test]
    fn hy4_heads_integer_requires_rank_local_decoder_abi() -> Result<()> {
        let layout = MlaKvLayout::I8;
        let scope = RecordScope { gpus: 2, context_split: false, draft_tp: None };
        let records = crate::families::hy4::records::record_programs(layout, scope);
        assert_eq!(records.len(), 2);
        let mut manifest = exported_manifest(&records);
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("PROGRAMS.json");
        let check = |value: &serde_json::Value| -> Result<()> {
            std::fs::write(&path, serde_json::to_vec(value)?)?;
            require_hy4_installed(Some(&path), layout, scope, 64)
        };
        check(&manifest)?;
        let index = manifest["programs"].as_array().unwrap().iter()
            .position(|p| p["name"] == "hy42_mla_dsa_decode_i8").unwrap();
        manifest["programs"][index]["geometry"]["heads"] = 64.into();
        assert!(check(&manifest).unwrap_err().to_string().contains("expected heads=32"));
        manifest["programs"][index]["geometry"]["heads"] = 32.into();
        manifest["programs"][index]["capacity_rows"] = 32.into();
        assert!(check(&manifest).unwrap_err().to_string().contains("capacity>=64"));
        Ok(())
    }

    #[test]
    fn hy4_wide_decode_manifest_requires_every_m128_and_fp8_symbol() {
        let bf16_proj = NativeLayout {
            stem: "model.layers.0.self_attn.q_a_proj".into(),
            shape: [2048, 6144],
            fp8: true,
            rank: 0,
            ranks: 2,
            split: CoreSplit::Output,
        };
        let f32_proj = NativeLayout {
            stem: "model.layers.0.self_attn.o_proj".into(),
            shape: [6144, 8192],
            fp8: true,
            rank: 0,
            ranks: 2,
            split: CoreSplit::Input,
        };
        let lm_head = NativeLayout {
            stem: HEAD_STEM.into(),
            shape: [120_832, 6144],
            fp8: true,
            rank: 0,
            ranks: 1,
            split: CoreSplit::Whole,
        };
        let fp8 = [
            (bf16_proj.stem.as_str(), &bf16_proj),
            (f32_proj.stem.as_str(), &f32_proj),
            (HEAD_STEM, &lm_head),
        ];

        for (gpus, context_split) in [(1usize, false), (2, true)] {
            let prefix = if gpus == 1 { "hy4" } else { "hy42" };
            for &kv in &[MlaKvLayout::Bf16, MlaKvLayout::Fp8, MlaKvLayout::I8, MlaKvLayout::I4RopeI8] {
                let scope = RecordScope { gpus, context_split, draft_tp: None };
                // Narrow (m64-only) manifest accepted at 64, refused at 128 for ALL formats incl. BF16 & FP8.
                let narrow = exported_manifest(&crate::families::hy4::records::record_programs(kv, scope));
                validate_hy4_wide_decode_manifest(&narrow, gpus, kv, context_split, None, 64, &fp8).unwrap();
                assert!(
                    validate_hy4_wide_decode_manifest(&narrow, gpus, kv, context_split, None, 128, &fp8).is_err(),
                    "narrow manifest must fail closed for Hy4 gpus={gpus} kv={kv}"
                );

                // Complete wide manifest passes 128 (without needing an m128 export for lm_head!).
                let wide = wide_hy4_manifest(kv, scope, &fp8);
                validate_hy4_wide_decode_manifest(&wide, gpus, kv, context_split, None, 128, &fp8).unwrap();

                // Dropping ANY required wide symbol fails closed.
                let mut required = vec![
                    format!("{prefix}_router_m128"),
                    format!("{prefix}_mla_sink_gate_uv_dsa_m128"),
                    format!("{prefix}_index_topk_decode_m128"),
                    format!("{prefix}_mla_dsa_decode_{}", kv.program_tag()),
                    "native_attention_n2048_k6144_m128".to_string(),
                    "native_attention_n6144_k8192_m128_f32".to_string(),
                ];
                if context_split {
                    required.push("hy42_scored_index_topk_decode_m128".to_string());
                    required.push(format!("hy42_mla_dsa_partial_{}_h0", kv.program_tag()));
                    required.push(format!("hy42_mla_dsa_partial_{}_h32", kv.program_tag()));
                }
                for sym in required {
                    let missing = remove_program(&wide, &sym);
                    let err = validate_hy4_wide_decode_manifest(&missing, gpus, kv, context_split, None, 128, &fp8)
                        .expect_err(&format!("dropping {sym} must fail closed for Hy4 gpus={gpus} kv={kv}"));
                    assert!(format!("{err:#}").contains(&sym), "expected error mentioning {sym}, got {err:#}");
                }
            }
        }
    }

    #[test]
    fn hy4_flash_wide_decode_manifest_requires_every_m128_bf16_fp8_and_native_symbol() {
        use crate::families::hy4_flash::records::KvFormats;
        let bf16_proj = NativeLayout {
            stem: "model.layers.0.self_attn.q_a_proj".into(),
            shape: [1024, 3072],
            fp8: true,
            rank: 0,
            ranks: 2,
            split: CoreSplit::Output,
        };
        let f32_proj = NativeLayout {
            stem: "model.layers.0.self_attn.o_proj".into(),
            shape: [3072, 4096],
            fp8: true,
            rank: 0,
            ranks: 2,
            split: CoreSplit::Input,
        };
        let fp8 = [
            (bf16_proj.stem.as_str(), &bf16_proj),
            (f32_proj.stem.as_str(), &f32_proj),
        ];

        for (gpus, context_split) in [(1usize, false), (2, true)] {
            let prefix = if gpus == 1 { "hy4f" } else { "hy4f2" };
            for formats in [
                KvFormats { dsa: MlaKvLayout::Bf16, swa: MlaKvLayout::Bf16 },
                KvFormats { dsa: MlaKvLayout::Fp8, swa: MlaKvLayout::Fp8 },
                KvFormats { dsa: MlaKvLayout::I8, swa: MlaKvLayout::I8 },
                KvFormats { dsa: MlaKvLayout::I4RopeI8, swa: MlaKvLayout::I8RopeI8 },
            ] {
                let scope = RecordScope { gpus, context_split, draft_tp: None };
                let narrow = exported_manifest(
                    &crate::families::hy4_flash::records::record_programs_for_rows(formats, scope, 64),
                );
                validate_hy4_flash_wide_decode_manifest(&narrow, gpus, formats, context_split, None, 64, &fp8).unwrap();
                assert!(
                    validate_hy4_flash_wide_decode_manifest(&narrow, gpus, formats, context_split, None, 128, &fp8)
                        .is_err(),
                    "narrow manifest must fail closed for Hy4-flash gpus={gpus} {formats:?}"
                );

                let wide = wide_hy4_flash_manifest(formats, scope, &fp8);
                validate_hy4_flash_wide_decode_manifest(&wide, gpus, formats, context_split, None, 128, &fp8).unwrap();

                let mut required = vec![
                    format!("{prefix}_router_m128"),
                    format!("{prefix}_mla_sink_gate_uv_dsa_m128"),
                    format!("{prefix}_mla_sink_gate_uv_swa_m128"),
                    format!("{prefix}_mla_swa_decode_{}_m128", formats.swa.program_tag()),
                    format!("{prefix}_mla_dsa_decode_{}", formats.dsa.program_tag()),
                    "native_attention_n1024_k3072_m128".to_string(),
                    "native_attention_n3072_k4096_m128_f32".to_string(),
                ];
                if context_split {
                    required.push(format!("hy4f2_mla_dsa_partial_{}_h0", formats.dsa.program_tag()));
                    required.push(format!("hy4f2_mla_dsa_partial_{}_h16", formats.dsa.program_tag()));
                }
                for sym in required {
                    let missing = remove_program(&wide, &sym);
                    let err = validate_hy4_flash_wide_decode_manifest(
                        &missing,
                        gpus,
                        formats,
                        context_split,
                        None,
                        128,
                        &fp8,
                    )
                    .expect_err(&format!("dropping {sym} must fail closed for Hy4-flash gpus={gpus} {formats:?}"));
                    assert!(format!("{err:#}").contains(&sym), "expected error mentioning {sym}, got {err:#}");
                }
            }
        }
    }
}
