//! ERNIE rank bindings use the same CPU contracts as placement.
use anyhow::Result;
use cuteafd_ffi::programs::{BoundProgram, Programs};
pub use cuteafd_loader::families::ernie55_flash::programs::{
    Contract, TARGET_CONTRACTS, draft_contracts, rank_contracts, wide_rank_contracts,
};

#[cfg(test)]
pub use cuteafd_loader::families::ernie55_flash::programs::validate_coordinator_source;
pub fn load_contract<'a>(contract: Contract, programs: &Programs<'a>, rows: usize)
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

/// A live variant must have exactly the original row ABI, followed by the
/// shared device-header pointer. In particular, don't accept a changed
/// reduction geometry, scratch extent, or scalar order based on a suffix.
pub(super) fn validate_live_variant(
    base: &cuteafd_ffi::programs::ProgramSpec,
    live: &cuteafd_ffi::programs::ProgramSpec,
) -> Result<()> {
    cuteafd_ffi::validate_live_twin(base, live, &[])
}

/// Exact ABI probe without binding or launching a module.
pub(super) fn missing_live_variants<'n>(
    programs: &Programs<'_>, names: impl IntoIterator<Item = &'n str>,
) -> Vec<String> {
    names.into_iter().filter_map(|name| {
        let live_name = format!("{name}_live");
        let checked = (|| -> Result<()> {
            validate_live_variant(programs.spec(name)?, programs.spec(&live_name)?)
        })();
        checked.err().map(|e| format!("{live_name}: {e:#}"))
    }).collect()
}

/// Bound on the owning device only after the whole family probe has admitted
/// the relevant live programs. The caller owns the captured header pointer.
pub(super) fn bind_live_variant<'a>(
    programs: &Programs<'a>,
    name: &str,
) -> Result<BoundProgram<'a>> {
    let live_name = format!("{name}_live");
    let base = programs.spec(name)?;
    let live = programs.spec(&live_name)?;
    validate_live_variant(base, live)?;
    let pointers: Vec<&str> = live.pointers.iter().map(String::as_str).collect();
    programs.bound(&live_name, &pointers)
}

#[cfg(test)]
mod live_variant_tests {
    use super::*;
    use cuteafd_ffi::programs::ProgramSpec;

    #[test]
    fn live_variant_requires_same_geometry_and_trailing_header() {
        // Only an ABI declaration, not a numerical reference.
        let base = ProgramSpec {
            name: "ernie55f_hca64".into(),
            pointers: vec!["q".into(), "scratch".into()],
            scalar_kinds: b"ii".to_vec(),
            capacity_rows: 64,
            scratch: [("scratch".into(), 64)].into(),
            geometry: serde_json::json!({"heads":64,"max_splits":4}),
        };
        let mut live = base.clone();
        live.name.push_str("_live");
        live.pointers.push("live_rows_ptr".into());
        live.geometry["live_rows"] = true.into();
        assert!(validate_live_variant(&base, &live).is_ok());
        live.geometry["max_splits"] = 2.into();
        assert!(validate_live_variant(&base, &live).is_err());
        live.geometry["max_splits"] = 4.into();
        live.pointers.swap(0, 2);
        assert!(validate_live_variant(&base, &live).is_err());
    }
}

/// Native variants are pre-bound only as part of an admitted live graph
/// program set. The host scope selects a trailing device header; the count
/// is read by each kernel on replay, not by host routing. Eager callers see
/// no active header.
pub(super) struct LivePrograms<'a> {
    bound: std::cell::RefCell<std::collections::BTreeMap<String, BoundProgram<'a>>>,
    active: std::cell::Cell<*const u32>,
}

impl<'a> LivePrograms<'a> {
    pub(super) fn new() -> Self {
        Self { bound: Default::default(), active: std::cell::Cell::new(std::ptr::null()) }
    }

    pub(super) fn bind<'n>(
        &self, programs: &Programs<'a>, names: impl IntoIterator<Item = &'n str>,
    ) -> Result<()> {
        anyhow::ensure!(self.active.get().is_null(), "ERNIE live program bind during capture");
        let mut bound = std::collections::BTreeMap::new();
        for name in names {
            bound.insert(name.to_owned(), bind_live_variant(programs, name)?);
        }
        *self.bound.borrow_mut() = bound;
        Ok(())
    }

    /// # Safety
    /// The device header is a stable, aligned, stream-ordered owner through
    /// every recorded graph's lifetime. Caller has admitted all row kernels.
    pub(super) unsafe fn scoped<T>(
        &self, header: *const u32, work: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        anyhow::ensure!(!header.is_null() && (header as usize).is_multiple_of(16)
            && self.active.get().is_null() && !self.bound.borrow().is_empty(),
            "ERNIE live capture scope lacks header or bound programs");
        struct Reset<'a>(&'a std::cell::Cell<*const u32>);
        impl Drop for Reset<'_> {
            fn drop(&mut self) { self.0.set(std::ptr::null()); }
        }
        self.active.set(header);
        let _reset = Reset(&self.active);
        work()
    }

    /// # Safety
    /// All operands are retained through drain, and any scoped header is
    /// live. A missing live variant fails closed without exact fallback.
    pub(super) unsafe fn launch(
        &self, name: &str, base: &BoundProgram<'a>,
        pointers: &[*mut std::ffi::c_void], scalars: &[cuteafd_ffi::programs::Scalar],
        stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        let header = self.active.get();
        if header.is_null() {
            return unsafe { base.launch(pointers, scalars, stream) };
        }
        let bound = self.bound.borrow();
        let program = bound.get(name).ok_or_else(|| anyhow::anyhow!("ERNIE live capture missing {name}_live"))?;
        let mut live = pointers.to_vec();
        live.push(header.cast_mut().cast());
        unsafe { program.launch(&live, scalars, stream) }
    }
}
