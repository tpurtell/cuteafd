//! Shared Hy4 family daemon primitives (`hy4` and `hy4_flash`).
//!
//! Lifts the genuinely identical compact-core native linear owner, absorbed
//! KV-B / dense weight loading helpers, router program contract validation,
//! and golden scoring helpers so `hy4` and `hy4_flash` share one implementation
//! without copy-paste.

use anyhow::{ensure, Context, Result};
use cuteafd_ffi::programs::{Program, ProgramSpec, Programs};
use cuteafd_loader::families::hy4_records::RecordPrograms;

pub(crate) mod bms;
pub(crate) mod golden;
pub(crate) mod native;
pub(crate) mod weights;

/// Loads one of the launch's KV programs, after checking that it was compiled for the record the
/// launch stores there: a program for another record would read these bytes as its own.
pub(crate) fn record_program<'a>(
    programs: &'a Programs<'a>,
    records: &RecordPrograms,
    name: &str,
    pointers: &[&str],
) -> Result<Program<'a>> {
    let layout = records
        .get(name)
        .with_context(|| format!("{name} is not one of this launch's KV programs"))?;
    let spec = programs
        .spec(name)
        .with_context(|| format!("this build has no program for {} KV records", layout.label()))?;
    layout.require_program_record(name, &spec.geometry)?;
    programs.program(name, pointers)
}

/// Expected low-row skinny GEMV threshold shared with GLM (`dsv4_ffn.ROUTER_SKINNY_MAX_ROWS`).
pub(crate) const ROUTER_SKINNY_MAX_ROWS: u64 = 64;
/// Wide decode skinny GEMV ceiling for `*_router_m128` exports.
pub(crate) const ROUTER_WIDE_SKINNY_MAX_ROWS: u64 = 128;

/// Explicit execution phase for decode/verify vs prefill kernel dispatch.
/// Never infer phase from `rows <= 64` or `capacity == 64`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StepPhase {
    Decode,
    Prefill,
}

impl StepPhase {
    pub(crate) const fn from_decode(decode: bool) -> Self {
        if decode { Self::Decode } else { Self::Prefill }
    }
}

/// Validate that a loaded Hy4 / Hy4-flash router program is the shared
/// skinny-GEMV (<= `cap` rows, row-invariant) / TMA-MMA (> `cap` rows) FP32 scores
/// program and not a stale `Bf16PrefillKernel` (`skinny_rows=0`) export.
pub(crate) fn validate_router_spec_with_cap(spec: &ProgramSpec, hidden: u64, experts: u64, cap: u64) -> Result<()> {
    let g = &spec.geometry;
    ensure!(
        g["hidden"].as_u64() == Some(hidden) && g["experts"].as_u64() == Some(experts),
        "{} router geometry {:?} does not match expected hidden={hidden} experts={experts}",
        spec.name,
        g
    );
    ensure!(
        g["skinny_max_rows"].as_u64() == Some(cap)
            && g["exact_row_cap"].as_u64() == Some(cap),
        "{} must publish skinny_max_rows={cap} and exact_row_cap={cap}, got {:?}",
        spec.name,
        g
    );
    Ok(())
}

/// Validate that a loaded Hy4 / Hy4-flash router program is the shared
/// skinny-GEMV (<= 64 rows, row-invariant) / TMA-MMA (> 64 rows) FP32 scores
/// program and not a stale `Bf16PrefillKernel` (`skinny_rows=0`) export.
pub(crate) fn validate_router_spec(spec: &ProgramSpec, hidden: u64, experts: u64) -> Result<()> {
    validate_router_spec_with_cap(spec, hidden, experts, ROUTER_SKINNY_MAX_ROWS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::HashMap;

    fn spec(name: &str, geometry: serde_json::Value) -> ProgramSpec {
        ProgramSpec {
            name: name.into(),
            pointers: vec!["x".into(), "w".into(), "logits".into()],
            scalar_kinds: vec![0],
            scratch: HashMap::new(),
            capacity_rows: 4096,
            geometry,
        }
    }

    #[test]
    fn validate_router_spec_accepts_skinny_router_for_hy4_and_hy4_flash() {
        let hy4 = spec(
            "hy4_router",
            json!({"hidden": 6144, "experts": 256, "skinny_max_rows": 64, "exact_row_cap": 64}),
        );
        validate_router_spec(&hy4, 6144, 256).unwrap();

        let hy4f = spec(
            "hy4f_router",
            json!({"hidden": 3072, "experts": 512, "skinny_max_rows": 64, "exact_row_cap": 64}),
        );
        validate_router_spec(&hy4f, 3072, 512).unwrap();
    }

    #[test]
    fn validate_router_spec_rejects_bf16_prefill_or_mismatched_geometry() {
        let stale = spec(
            "hy4_router",
            json!({"width": 6144, "outputs": 256, "output_dtype": "torch.float32", "skinny_rows": 0, "exact_row_cap": 2147483647}),
        );
        assert!(validate_router_spec(&stale, 6144, 256).is_err());

        let wrong_cap = spec(
            "hy4_router",
            json!({"hidden": 6144, "experts": 256, "skinny_max_rows": 0, "exact_row_cap": 2147483647}),
        );
        assert!(validate_router_spec(&wrong_cap, 6144, 256).is_err());

        let wrong_shape = spec(
            "hy4f_router",
            json!({"hidden": 6144, "experts": 256, "skinny_max_rows": 64, "exact_row_cap": 64}),
        );
        assert!(validate_router_spec(&wrong_shape, 3072, 512).is_err());
    }
}

#[cfg(test)]
mod record_tests {
    use super::*;
    use cuteafd_core::{MlaKvLayout, PhysicalKvLayout};
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use serde_json::json;

    const GATHER: [&str; 3] = ["pool", "table", "staging"];

    /// Loads `name` through the real table after the fixture library exports `geometry` for it.
    fn load(name: &str, geometry: serde_json::Value, records: &RecordPrograms) -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let pointers = GATHER.map(|name| json!({"name": name}));
        let entry = json!({"name": "hy4_draft_gather_i8", "pointers": pointers, "scalars": [], "geometry": geometry,
            "capacity_rows": 64, "scratch_bytes_at_capacity": {}});
        fixture.register_programs(&library, &[entry.clone()])?;
        let path = fixture.directory().join("PROGRAMS.json");
        std::fs::write(&path, serde_json::to_vec(&json!({"programs": [entry]}))?)?;
        let programs = library.programs()?.with_manifest(&path)?;
        record_program(&programs, records, name, &GATHER).map(|_| ())
    }

    /// Planning accepts a manifest exactly when the daemon's own table accepts the program on both
    /// card classes. The fixture has one SM, so a load itself uses the 170-SM plan.
    #[test]
    fn planning_and_the_daemon_agree_on_card_plans() {
        let name = "hy4_draft_gather_i8";
        let layout = MlaKvLayout::I8;
        let geometry = |layout: MlaKvLayout| json!({"row_bytes": layout.record_bytes()});
        let (right, wrong) = (geometry(layout), geometry(MlaKvLayout::I4));
        let plan = |sms: u32, geometry: &serde_json::Value| json!({"sm_count": sms, "scratch_bytes_at_capacity": {}, "geometry": geometry});
        let both = |first, second| json!([plan(170, first), plan(188, second)]);
        let none = json!({});
        let cases = [
            (Some(both(&right, &right)), right.clone(), true), (Some(both(&right, &right)), none.clone(), true),
            (Some(both(&wrong, &right)), right.clone(), false), (Some(both(&right, &wrong)), right.clone(), false),
            (Some(both(&none, &right)), right.clone(), false), (Some(both(&right, &none)), right.clone(), false),
            (Some(json!(null)), right.clone(), false), (Some(json!({})), right.clone(), false), (Some(json!([])), right.clone(), false),
            (Some(json!([plan(170, &right)])), right.clone(), false), (None, right.clone(), true), (None, wrong.clone(), false),
        ];
        let records = RecordPrograms::from([(name.to_owned(), layout)]);
        for (plans, own, accepted) in cases {
            let mut entry = json!({"name": name, "pointers": GATHER.map(|name| json!({"name": name})), "scalars": [],
                "geometry": own, "capacity_rows": 64, "scratch_bytes_at_capacity": {}});
            if let Some(plans) = &plans { entry["card_plans"] = plans.clone(); }
            let manifest = json!({"programs": [entry.clone()]});
            let planned = cuteafd_core::check_installed_programs(&manifest, &records) == Default::default();
            let fixture = Fixture::build_for_tests().unwrap();
            let library = fixture.load().unwrap();
            fixture.register_programs(&library, &[entry]).unwrap();
            let path = fixture.directory().join("PROGRAMS.json");
            std::fs::write(&path, manifest.to_string()).unwrap();
            let daemon = |sms: usize| -> Result<()> {
                let programs = library.programs()?.with_manifest_for_sms(&path, sms)?;
                layout.require_program_record(name, &programs.spec_for_sms(name, sms)?.geometry)?;
                if sms == 170 { record_program(&programs, &records, name, &GATHER)?; }
                Ok(())
            };
            let started = [170, 188].map(daemon).into_iter().all(|result| result.is_ok());
            assert_eq!((planned, started), (accepted, accepted), "{plans:?} with {own}");
        }
    }

    #[test]
    fn a_kv_program_loads_only_for_the_record_it_was_compiled_for() {
        let name = "hy4_draft_gather_i8";
        let bytes = |layout: MlaKvLayout| json!({"row_bytes": layout.record_bytes(), "page_bytes": layout.record_bytes()});
        let records = RecordPrograms::from([(name.to_owned(), MlaKvLayout::I8)]);
        load(name, bytes(MlaKvLayout::I8), &records).unwrap();
        // The right name compiled for another record, BF16 and FP8 included.
        for &layout in MlaKvLayout::ALL.iter().filter(|layout| **layout != MlaKvLayout::I8) {
            let error = format!("{:#}", load(name, bytes(layout), &records).unwrap_err());
            assert!(error.contains(name) && error.contains("was compiled for"), "{layout:?}: {error}");
        }
        let error = format!("{:#}", load(name, json!({"page_bytes": 672}), &records).unwrap_err());
        assert!(error.contains("does not say which KV record"), "{error}");
        // A program the launch did not list, and one this build does not have.
        let error = format!("{:#}", load(name, bytes(MlaKvLayout::I8), &RecordPrograms::new()).unwrap_err());
        assert!(error.contains("not one of this launch's KV programs"), "{error}");
        let absent = RecordPrograms::from([("hy4_draft_gather_i4".to_owned(), MlaKvLayout::I4)]);
        let error = format!("{:#}", load("hy4_draft_gather_i4", bytes(MlaKvLayout::I8), &absent).unwrap_err());
        assert!(error.contains("this build has no program for i4 KV records"), "{error}");
    }
}
