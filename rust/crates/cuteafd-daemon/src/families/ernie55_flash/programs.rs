//! ERNIE rank bindings use the same CPU contracts as placement.
use anyhow::Result;
use cuteafd_ffi::programs::{BoundProgram, Programs};
pub(crate) use cuteafd_loader::families::ernie55_flash::programs::{
    Contract, TARGET_CONTRACTS, draft_contracts, rank_contracts, wide_rank_contracts,
};

#[cfg(test)]
pub(crate) use cuteafd_loader::families::ernie55_flash::programs::validate_coordinator_source;
pub(crate) fn load_contract<'a>(contract: Contract, programs: &Programs<'a>, rows: usize)
    -> Result<BoundProgram<'a>> {
    contract.validate(programs.spec(contract.name)?, rows)?;
    programs.bound(contract.name, contract.pointers)
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context;
    use cuteafd_ffi::programs::ProgramSpec;
    #[test]
    fn whole_owned_mla_and_split_hca_select_distinct_vha_geometry() {
        let one = rank_contracts(1).unwrap();
        let two = rank_contracts(2).unwrap();
        for (rank, heads) in [(one, 64), (two, 32)] {
            assert!(rank.iter().any(|c| c.name == format!("ernie55f_hca{heads}")));
            assert!(rank.iter().any(|c| c.name == format!("ernie55f_vha_apply_{heads}_512")
                && c.pointers.contains(&"phase")));
            assert!(rank.iter().any(|c| c.name == "ernie55f_vha_apply_64_256"
                && !c.pointers.contains(&"phase")));
        }
    }

    #[test]
    fn hca_contracts_require_split_scratch_and_runtime_sm_count() {
        for (name, heads, per_row) in [("ernie55f_hca64", 64usize, 526_336u64), ("ernie55f_hca32", 32usize, 263_168u64)] {
            let contract = TARGET_CONTRACTS.iter().copied().find(|c| c.name == name).unwrap();
            let capacity = 128u32;
            let mut spec = ProgramSpec {
                name: name.into(),
                pointers: contract.pointers.iter().map(|s| (*s).to_owned()).collect(),
                scalar_kinds: b"ii".to_vec(),
                scratch: [("scratch".into(), per_row * u64::from(capacity))].into(),
                capacity_rows: capacity,
                geometry: serde_json::json!({
                    "heads": heads,
                    "compress_ratio": 128,
                    "window": 128,
                    "max_splits": 4,
                    "split_chunk": 64,
                    "partial_fmt": "fp32",
                    "runtime_sm_count": true,
                }),
            };
            contract.validate(&spec, 64).unwrap();
            spec.scratch.insert("scratch".into(), per_row * u64::from(capacity) - 1);
            assert!(contract.validate(&spec, 64).is_err());
            spec.scratch = [("scratch".into(), per_row * u64::from(capacity))].into();
            spec.geometry["runtime_sm_count"] = serde_json::json!(false);
            assert!(contract.validate(&spec, 64).is_err());
        }
    }

    #[test]
    fn wide_hca_m128_contracts_require_128_capacity_and_max_rows() {
        for (tp, name, heads, per_row) in [
            (1usize, "ernie55f_hca64_m128", 64usize, 526_336u64),
            (2usize, "ernie55f_hca32_m128", 32usize, 263_168u64),
        ] {
            let contracts = wide_rank_contracts(tp).unwrap();
            assert_eq!(contracts.len(), 1);
            let contract = contracts[0];
            assert_eq!(contract.name, name);
            let mut spec = ProgramSpec {
                name: name.into(),
                pointers: contract.pointers.iter().map(|s| (*s).to_owned()).collect(),
                scalar_kinds: b"ii".to_vec(),
                scratch: [("scratch".into(), per_row * 128)].into(),
                capacity_rows: 128,
                geometry: serde_json::json!({
                    "heads": heads,
                    "compress_ratio": 128,
                    "window": 128,
                    "max_splits": 4,
                    "split_chunk": 64,
                    "partial_fmt": "fp32",
                    "runtime_sm_count": true,
                    "max_rows": 128,
                }),
            };
            contract.validate(&spec, 128).unwrap();
            spec.capacity_rows = 64;
            spec.scratch.insert("scratch".into(), per_row * 64);
            assert!(contract.validate(&spec, 128).is_err());
            spec.capacity_rows = 128;
            spec.scratch.insert("scratch".into(), per_row * 128);
            spec.geometry["max_rows"] = serde_json::json!(64);
            assert!(contract.validate(&spec, 128).is_err());
        }
    }

    #[test]
    #[ignore = "reads the approved E2 CPU export manifest"]
    fn approved_manifest_matches_runtime_contracts() -> Result<()> {
        let path = std::env::var("CUTEAFD_ERNIE_E2_MANIFEST")?;
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let entries = manifest["programs"].as_array().unwrap();
        for c in TARGET_CONTRACTS {
            let entry = entries.iter().find(|e| e["name"] == c.name).context(c.name)?;
            let spec = ProgramSpec {
                name: c.name.into(),
                pointers: entry["pointers"].as_array().unwrap().iter()
                    .map(|p| p["name"].as_str().unwrap().to_owned()).collect(),
                scalar_kinds: entry["scalars"].as_array().unwrap().iter()
                    .map(|s| { assert_eq!(s["type"], "int32"); b'i' }).collect(),
                scratch: serde_json::from_value(entry["scratch_bytes_at_capacity"].clone())?,
                capacity_rows: u32::try_from(entry["capacity_rows"].as_u64().unwrap())?,
                geometry: entry["geometry"].clone(),
            };
            c.validate(&spec, spec.capacity_rows as usize)?;
        }
        Ok(())
    }
}
