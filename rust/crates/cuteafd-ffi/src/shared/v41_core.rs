//! The programs only V4.1's dense EXL3 matrices run, as the shared `dense_trellis_k6` package states them: a flat list of
//! names, `v41_programs`. Which of them runs at which row count is V4.1's own rule.
use anyhow::{Context, Result};
use serde_json::Value;
use std::collections::BTreeSet;

/// Every program of the package starts with it; `v41_programs` and the row policies leave it out.
pub const PREFIX: &str = "dense_trellis_k6_";

/// The programs that belong to V4.1 alone in `core`, the `dense_trellis_k6` metadata, by their full names. Every family's
/// programs share that package and prefix: whoever reads them all has to know that no family but V4.1 launches these.
pub fn only_v41(core: &Value) -> Result<BTreeSet<String>> {
    let Some(stated) = core.get("v41_programs") else { return Ok(BTreeSet::new()) };
    stated.as_array().context("v41_programs")?.iter()
        .map(|name| Ok(format!("{PREFIX}{}", name.as_str().context("v41_programs name")?))).collect()
}

/// Which of `names` (without the prefix) `package` does not both state as V4.1's and contain.
pub fn missing<'n>(package: &Value, names: impl IntoIterator<Item = &'n String>) -> Result<Vec<String>> {
    let stated = only_v41(&package["families"]["dense_trellis_k6"])?;
    let inventory = package["programs"].as_array().context("program inventory")?.iter()
        .filter_map(|program| program["name"].as_str()).collect::<BTreeSet<_>>();
    Ok(names.into_iter().filter(|name| {
        let full = format!("{PREFIX}{name}");
        !stated.contains(&full) || !inventory.contains(full.as_str())
    }).cloned().collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_package_states_and_holds_v41s_own_programs() -> Result<()> {
        let mut package = json!({"families": {"dense_trellis_k6": {"v41_programs": ["v41_a", "v41_b"]}},
            "programs": [{"name": "dense_trellis_k6_v41_a"}, {"name": "dense_trellis_k6_v41_b"}, {"name": "dense_trellis_k6_v41_c"}]});
        let names = ["v41_a", "v41_b", "v41_c"].map(String::from);
        assert_eq!(only_v41(&package["families"]["dense_trellis_k6"])?,
            ["dense_trellis_k6_v41_a", "dense_trellis_k6_v41_b"].map(String::from).into());
        assert_eq!(missing(&package, &names)?, ["v41_c"], "held, but not stated");
        package["programs"].as_array_mut().unwrap().remove(0);
        assert_eq!(missing(&package, &names)?, ["v41_a", "v41_c"], "stated, but not held");
        package["families"]["dense_trellis_k6"] = json!({});
        assert_eq!(missing(&package, &names)?, names, "a package from before these programs");
        for bad in [json!({"v41_programs": {}}), json!({"v41_programs": [5]})] { assert!(only_v41(&bad).is_err(), "{bad}"); }
        assert!(only_v41(&Value::Null)?.is_empty());
        Ok(())
    }
}
