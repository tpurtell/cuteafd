//! The SparkInfer BMS Wave E exports (sparkinfer-glmrt 32c99937, #418 / #421) as `PROGRAMS.json`
//! lists them: every program of ERNIE 5.5 Flash's and Hy4 / Hy4-flash's (TP1 and TP2) opt-in BMS
//! inventories, with its operands, native scalar kinds and geometry. Generated without compiling
//! (`compile_program` stubbed) by `gen_wave_e_fixture.py` in the #418/#421 data directory.

/// The fixture's manifest (`{"programs": [...]}`).
pub(crate) fn manifest() -> serde_json::Value {
    serde_json::from_str(include_str!("../../tests/fixtures/ernie_hy4_bms_programs_32c99937.json")).unwrap()
}

/// The fixture's entry `name`, if exported.
pub(crate) fn entry(name: &str) -> Option<serde_json::Value> {
    manifest()["programs"].as_array().unwrap().iter().find(|entry| entry["name"] == name).cloned()
}

/// The entry `name` as the runtime reads it: the native table's scalar kinds (a runtime SM
/// count, `s`, is injected by the native launcher and is not one of them) and the manifest's
/// operands, capacity, scratch and geometry.
pub(crate) fn spec(name: &str) -> cuteafd_ffi::programs::ProgramSpec {
    let entry = entry(name).unwrap_or_else(|| panic!("{name} is not a Wave E export"));
    let kinds = entry["scalar_kinds"].as_str().unwrap().trim_end_matches('s').as_bytes().to_vec();
    cuteafd_ffi::programs::ProgramSpec { name: name.into(),
        pointers: entry["pointers"].as_array().unwrap().iter().map(|pointer| pointer["name"].as_str().unwrap().into()).collect(),
        scalar_kinds: kinds, scratch: serde_json::from_value(entry["scratch_bytes_at_capacity"].clone()).unwrap(),
        capacity_rows: entry["capacity_rows"].as_u64().unwrap() as u32, geometry: entry["geometry"].clone() }
}

/// The names of every entry of `family` (`ernie55_flash`, `hy4`, `hy4_flash`).
pub(crate) fn names(family: &str) -> Vec<String> {
    manifest()["programs"].as_array().unwrap().iter().filter(|entry| entry["family"] == family)
        .map(|entry| entry["name"].as_str().unwrap().to_string()).collect()
}
