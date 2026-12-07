//! KV record programs shared by Hy4 and Hy4-flash: what a launch needs, and whether the
//! installed set has it. Each family lists its own programs and the record each one is for.

use anyhow::{ensure, Context, Result};
use cuteafd_core::{check_installed_programs, InstalledProgramErrors, MlaKvLayout};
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

pub(crate) fn require_in_manifest(family: &'static str, manifest: &serde_json::Value, programs: &RecordPrograms) -> Result<()> {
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

/// A manifest entry for `name`, as the exporter records a program compiled for `layout`.
#[cfg(test)]
pub(crate) fn exported_entry(name: &str, layout: MlaKvLayout) -> serde_json::Value {
    let bytes = layout.record_bytes();
    let geometry = if name.contains("_gather_") {
        serde_json::json!({"row_bytes": bytes, "page_bytes": layout.page_bytes(cuteafd_core::MLA_ROPE_DIMS, 64)})
    } else if name.ends_with(crate::families::hy4_bms::LATENT_STEM) { serde_json::json!({"rope": 64}) }
    else if layout.is_bms() { cuteafd_core::bms_mla_program_geometry(layout).unwrap() }
    else { serde_json::json!({"kv_cache": layout.kernel_kv_cache(true)}) };
    serde_json::json!({"name": name, "geometry": geometry})
}

/// `entry` with a plan for each card class, compiled for `first` (170 SMs) and `second` (188).
#[cfg(test)]
pub(crate) fn planned_entry(name: &str, first: MlaKvLayout, second: MlaKvLayout) -> serde_json::Value {
    let plan = |sms: u32, layout| serde_json::json!({"sm_count": sms, "scratch_bytes_at_capacity": {},
        "geometry": exported_entry(name, layout)["geometry"]});
    serde_json::json!({"name": name, "geometry": exported_entry(name, first)["geometry"],
        "card_plans": [plan(170, first), plan(188, second)]})
}

/// Every one of `programs`, as the exporter records it.
#[cfg(test)]
pub(crate) fn exported_manifest(programs: &RecordPrograms) -> serde_json::Value {
    serde_json::json!({"programs": programs.iter().map(|(name, layout)| exported_entry(name, *layout)).collect::<Vec<_>>()})
}

/// Checks every one of `programs`, whatever its record, against the published placement inputs,
/// as the daemon checks each before loading it.
#[cfg(test)]
pub(crate) fn assert_published(programs: &RecordPrograms) -> Result<()> {
    let path = cuteafd_core::paths::placement_inputs_manifest().context("CuteAFD builds root unavailable")?;
    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)
        .with_context(|| format!("required installed PROGRAMS.json: {}", path.display()))?)?;
    let errors = check_installed_programs(&manifest, programs);
    ensure!(errors == InstalledProgramErrors::default(), "{errors:?}");
    Ok(())
}

/// Checks that `programs` needs each of its integer entries, compiled for exactly its record.
#[cfg(test)]
pub(crate) fn assert_each_program_is_required(family: &'static str, programs: &RecordPrograms) {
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
