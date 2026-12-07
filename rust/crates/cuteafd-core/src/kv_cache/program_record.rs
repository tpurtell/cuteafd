//! The KV record a compiled MLA program reads or writes, as its exporter recorded it.
//!
//! A program's name says which record it is for, but only its geometry says which one was
//! compiled. Every 512 + 64 record has its own size, so any one of the fields below is enough
//! to tell two records apart.

use super::MlaKvLayout;
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum MlaProgramRecordError {
    #[error("program {0} does not say which KV record it was compiled for (kv_cache, record_bytes, row_bytes or a BMS page)")]
    Unrecorded(String),
    #[error("program {program} was compiled for {field} {found}; {layout} MLA records need {expected}")]
    Mismatch { program: String, field: &'static str, found: String, layout: &'static str, expected: String },
}

impl MlaKvLayout {
    /// Refuses `program` unless every KV field its `geometry` records is this layout's 512 + 64
    /// record: readers and writers name the kernel's `kv_cache` (writers also `record_bytes`),
    /// raw page gathers the `row_bytes` they copy. A program that records none is refused.
    pub fn require_program_record(self, program: &str, geometry: &Value) -> Result<(), MlaProgramRecordError> {
        let mut expected = vec![("kv_cache", Value::from(self.kernel_kv_cache(true))),
            ("record_bytes", Value::from(self.record_bytes())), ("row_bytes", Value::from(self.record_bytes()))];
        // A BMS page program (sparkinfer `MlaBmsOpenWrite`, `MlaBmsSeal`) records its page.
        if let Some(Value::Object(page)) = super::bms::mla_program_geometry(self) {
            expected.extend([("page_stride_bytes", page["page_stride_bytes"].clone()), ("rope_fmt", page["rope_fmt"].clone())]);
        }
        let mut recorded = false;
        for (field, expected) in expected {
            let Some(found) = geometry.get(field) else { continue };
            recorded = true;
            if *found != expected {
                return Err(MlaProgramRecordError::Mismatch { program: program.into(), field, found: found.to_string(),
                    layout: self.label(), expected: expected.to_string() });
            }
        }
        if recorded { Ok(()) } else { Err(MlaProgramRecordError::Unrecorded(program.into())) }
    }
}

/// What [`check_installed_programs`] found wrong with a manifest.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InstalledProgramErrors {
    pub missing: Vec<String>,
    pub wrong: Vec<String>,
}

/// Checks that `manifest` (a `PROGRAMS.json`) lists each of `programs` once, compiled for its
/// record. It reads the geometry a start uses on either card: a card plan replaces its entry's
/// whole geometry, so a plan takes no field from it, and one invalid plan on any program refuses
/// the whole manifest.
///
/// This is stricter than a start in one way. A start never reads an entry's own geometry if the
/// entry has card plans, so it would accept right plans beside an own geometry that names another
/// record. This refuses that entry, but not one whose own geometry records nothing. If a real
/// program ever needs the first, change this check to match the start, never the package.
pub fn check_installed_programs(manifest: &Value, programs: &BTreeMap<String, MlaKvLayout>) -> InstalledProgramErrors {
    let mut errors = InstalledProgramErrors::default();
    let entries = manifest["programs"].as_array().map_or(&[][..], Vec::as_slice);
    let planned = entries.iter().any(|entry| entry.get("card_plans").is_some());
    // As `Programs::with_manifest` resolves them, for each card class.
    let resolved = if planned {
        [170, 188].into_iter().map(|sms| {
            let mut selected = manifest.clone();
            crate::coordinator_programs::select_card_plans(&mut selected, sms).map(|()| selected)
        }).collect::<Result<Vec<_>, _>>()
    } else { Ok(Vec::new()) };
    let resolved = resolved.unwrap_or_else(|error| { errors.wrong.push(error.to_string()); Vec::new() });
    for (name, layout) in programs {
        let found = (0..entries.len()).filter(|&index| entries[index]["name"] == name.as_str()).collect::<Vec<_>>();
        let &[index] = found.as_slice() else {
            if found.is_empty() { errors.missing.push(name.clone()); }
            else { errors.wrong.push(format!("program {name} is listed {} times", found.len())); }
            continue;
        };
        let own = &entries[index]["geometry"];
        let mut geometries = Vec::new();
        if entries[index].get("card_plans").is_none() {
            geometries.push(own);
        } else {
            geometries.extend(resolved.iter().map(|selected| &selected["programs"][index]["geometry"]));
            if ["kv_cache", "record_bytes", "row_bytes"].iter().any(|field| own.get(field).is_some()) { geometries.push(own); }
        }
        for geometry in geometries {
            if let Err(error) = layout.require_program_record(name, geometry) { errors.wrong.push(error.to_string()); }
        }
    }
    errors
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PhysicalKvLayout;
    use serde_json::json;

    #[test]
    fn a_program_is_accepted_only_for_the_record_it_was_compiled_for() {
        // The `kv_cache` spellings and record sizes sparkinfer's exporters write.
        let compiled = [(MlaKvLayout::Bf16, "bf16", 1152), (MlaKvLayout::Fp8, "fp8", 656), (MlaKvLayout::I8, "i8:bf16", 672),
            (MlaKvLayout::I8RopeI8, "i8:i8", 608), (MlaKvLayout::I4, "i4:bf16", 416), (MlaKvLayout::I4RopeI8, "i4:i8", 352)];
        assert_eq!(compiled.map(|(layout, ..)| layout).as_slice(), MlaKvLayout::ALL);
        for &launch in MlaKvLayout::ALL {
            for (record, kv_cache, bytes) in compiled {
                for geometry in [json!({"kv_cache": kv_cache}), json!({"kv_cache": kv_cache, "record_bytes": bytes}),
                    json!({"row_bytes": bytes, "page_bytes": bytes * 64})] {
                    let checked = launch.require_program_record("hy4_test", &geometry);
                    assert_eq!(checked.is_ok(), launch == record, "{launch:?} with {geometry}: {checked:?}");
                }
            }
        }
    }

    #[test]
    fn every_recorded_field_must_agree_and_one_is_enough() {
        // A raw gather records only its row size, so no two records may share one.
        let sizes = MlaKvLayout::ALL.iter().map(|layout| layout.record_bytes()).collect::<std::collections::BTreeSet<_>>();
        assert_eq!(sizes.len(), MlaKvLayout::ALL.len(), "two records share a size: {sizes:?}");
        let names = MlaKvLayout::ALL.iter().map(|layout| layout.kernel_kv_cache(true)).collect::<std::collections::BTreeSet<_>>();
        assert_eq!(names.len(), MlaKvLayout::ALL.len(), "two records share a kernel name: {names:?}");
        for &layout in MlaKvLayout::ALL {
            let bytes = layout.record_bytes();
            let full = json!({"kv_cache": layout.kernel_kv_cache(true), "record_bytes": bytes, "row_bytes": bytes});
            layout.require_program_record("p", &full).unwrap();
            for field in ["kv_cache", "record_bytes", "row_bytes"] {
                let mut without = full.clone();
                without.as_object_mut().unwrap().remove(field);
                layout.require_program_record("p", &without).unwrap_or_else(|error| panic!("{layout:?} without {field}: {error}"));
                let only = json!({field: full[field]});
                layout.require_program_record("p", &only).unwrap_or_else(|error| panic!("{layout:?} only {field}: {error}"));
                // The other two fields still agree; this one names another record.
                for &other in MlaKvLayout::ALL.iter().filter(|other| **other != layout) {
                    let mut mixed = full.clone();
                    mixed[field] = if field == "kv_cache" { other.kernel_kv_cache(true).into() } else { other.record_bytes().into() };
                    assert!(matches!(layout.require_program_record("p", &mixed),
                        Err(MlaProgramRecordError::Mismatch { field: found, .. }) if found == field), "{layout:?} {field} as {other:?}");
                }
            }
        }
    }

    #[test]
    fn a_program_with_mixed_or_missing_record_fields_is_refused() {
        let layout = MlaKvLayout::I8;
        // Each field is checked, not only the first one present.
        for geometry in [json!({"kv_cache": "i8:bf16", "record_bytes": 656}), json!({"kv_cache": "fp8", "record_bytes": 672}),
            json!({"kv_cache": "i8:bf16", "row_bytes": 608}), json!({"kv_cache": null}), json!({"row_bytes": "672"})] {
            assert!(matches!(layout.require_program_record("p", &geometry), Err(MlaProgramRecordError::Mismatch { .. })), "{geometry}");
        }
        for geometry in [Value::Null, json!({}), json!({"heads": 64, "page_bytes": 43008})] {
            assert_eq!(layout.require_program_record("p", &geometry), Err(MlaProgramRecordError::Unrecorded("p".into())));
        }
    }

    /// An entry with one valid plan per card, each with its own geometry.
    fn planned(own: Value, plans: [Value; 2]) -> Value {
        let [first, second] = plans;
        json!({"name": "p", "geometry": own, "card_plans": [
            {"sm_count": 170, "scratch_bytes_at_capacity": {"scratch": 1}, "geometry": first},
            {"sm_count": 188, "scratch_bytes_at_capacity": {"scratch": 2}, "geometry": second}]})
    }

    fn check(entries: &[Value]) -> InstalledProgramErrors {
        check_installed_programs(&json!({"programs": entries}), &BTreeMap::from([("p".to_owned(), MlaKvLayout::I8)]))
    }

    #[test]
    fn an_installed_program_is_listed_once_with_its_record_on_every_card() {
        let (i8, i4) = (json!({"kv_cache": "i8:bf16"}), json!({"kv_cache": "i4:bf16"}));
        let plain = json!({"name": "p", "geometry": i8});
        let ok = InstalledProgramErrors::default();
        assert_eq!(check(&[plain.clone()]), ok);
        assert_eq!(check(&[]), InstalledProgramErrors { missing: vec!["p".into()], wrong: vec![] });
        // Identical or not, the first entry isn't the one a start necessarily keeps.
        for second in [plain.clone(), json!({"name": "p", "geometry": i4})] {
            assert_eq!(check(&[plain.clone(), second]).wrong, ["program p is listed 2 times"]);
        }
        // Valid plans decide, whether the entry's own geometry records the format or nothing.
        for own in [i8.clone(), json!({}), Value::Null] {
            assert_eq!(check(&[planned(own, [i8.clone(), i8.clone()])]), ok);
        }
        // Either card's plan for another record, and a plan that leaves its record to the entry.
        for plans in [[i4.clone(), i8.clone()], [i8.clone(), i4.clone()], [json!({}), i8.clone()], [i8.clone(), json!({})]] {
            let errors = check(&[planned(i8.clone(), plans.clone())]);
            assert_eq!((errors.missing.len(), errors.wrong.len()), (0, 1), "{plans:?}: {errors:?}");
        }
        assert_eq!(check(&[planned(i4.clone(), [i8.clone(), i8.clone()])]).wrong.len(), 1);
    }

    #[test]
    fn invalid_card_plans_on_any_program_refuse_the_manifest() {
        let i8 = json!({"kv_cache": "i8:bf16"});
        let valid = planned(i8.clone(), [i8.clone(), i8.clone()]);
        let invalid = [Value::Null, json!({}), json!("plan"), json!([]), json!([valid["card_plans"][0]]),
            json!([valid["card_plans"][0], valid["card_plans"][0]])];
        for plans in invalid {
            let mut needed = valid.clone();
            needed["card_plans"] = plans.clone();
            assert!(!check(&[needed]).wrong.is_empty(), "{plans}");
            let other = json!({"name": "other", "geometry": {}, "card_plans": plans});
            assert!(!check(&[json!({"name": "p", "geometry": i8}), other]).wrong.is_empty(), "{plans}");
        }
    }
}
