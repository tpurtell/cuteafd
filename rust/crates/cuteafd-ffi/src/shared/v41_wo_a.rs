//! The programs that run V4.1's eight EXL3 `attn.wo_a` slices together, the inverse RoPE included: what a package
//! states about them. A package without them runs the slices in turn.
use anyhow::{ensure, Context, Result};
use serde_json::Value;

/// `[K, N]` of one slice, whose row policy names the programs.
pub const SLICE: [usize; 2] = [4096, 1024];
pub const MAX_ROWS: usize = 4096;

/// The programs of one step of `first..=last` rows, in launch order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowRange { pub first: usize, pub last: usize, pub programs: Vec<String> }

/// The programs `manifest` exports for slices of `bits` per weight, by row range, `None` without them. The ranges have to
/// cover 1 to [`MAX_ROWS`] rows, and a captured decode graph runs `rungs` rows for any smaller count: a range may end only
/// on one of them, or above them all.
pub fn programs(manifest: &Value, bits: usize, codebook: &str, rungs: &[usize]) -> Result<Option<Vec<RowRange>>> {
    let family = &manifest["families"]["dense_trellis_k6"];
    let states = |entry: &Value, key: &str, value: usize| entry[key].as_u64() == Some(value as u64);
    let slice = family["row_policies"].as_array().context("dense_trellis_k6 row policies")?.iter()
        .find(|policy| states(policy, "input_features", SLICE[0]) && states(policy, "output_features", SLICE[1])
            && states(policy, "sharded_side", 1) && policy["codebook"] == codebook
            && policy.get("bits").map_or(Some(6), Value::as_u64) == Some(bits as u64));
    let Some(stated) = slice.and_then(|policy| policy.get("wo_a_programs")) else { return Ok(None) };
    let inventory = manifest["programs"].as_array().context("program inventory")?;
    let (mut ranges, mut next) = (Vec::new(), 1);
    for range in stated.as_array().context("wo_a row ranges")? {
        let edge = |key: &str| range[key].as_u64().with_context(|| format!("wo_a {key}")).map(|row| row as usize);
        let (first, last) = (edge("first_row")?, edge("last_row")?);
        ensure!(first == next && last >= first, "K{bits} {codebook} wo_a programs run rows {first} to {last} where row {next} is due");
        ensure!(rungs.contains(&last) || rungs.iter().all(|&rung| rung < last),
            "K{bits} {codebook} wo_a programs change after {last} rows, between two decode graph sizes {rungs:?}");
        let programs = range["programs"].as_array().context("wo_a programs")?.iter().map(|name| {
            let name = format!("dense_trellis_k6_{}", name.as_str().context("wo_a program name")?);
            let spec = inventory.iter().find(|program| program["name"] == name.as_str())
                .with_context(|| format!("{name} is not in the package"))?;
            let geometry = &spec["geometry"];
            // A step around the projection serves every width and states none.
            ensure!(spec["capacity_rows"].as_u64().is_some_and(|rows| rows >= last as u64)
                && geometry.get("bits").is_none_or(|stated| *stated == bits)
                && geometry.get("codebook").is_none_or(|stated| stated == codebook),
                "{name} does not run K{bits} {codebook} slices over {last} rows");
            Ok(name)
        }).collect::<Result<Vec<_>>>()?;
        ensure!(!programs.is_empty(), "K{bits} {codebook} wo_a names no program for rows {first} to {last}");
        ranges.push(RowRange { first, last, programs });
        next = last + 1;
    }
    ensure!(next == MAX_ROWS + 1, "K{bits} {codebook} wo_a programs cover {} of {MAX_ROWS} rows", next - 1);
    Ok(Some(ranges))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const RUNGS: [usize; 5] = [1, 4, 16, 64, 128];

    /// One program up to 64 rows; above, a step shared by all widths and the K5 projection.
    fn package() -> Value {
        json!({"families": {"dense_trellis_k6": {"row_policies": [
            {"input_features": 4096, "output_features": 1024, "sharded_side": 1, "codebook": "mul1"},
            {"input_features": 4096, "output_features": 1024, "sharded_side": 1, "codebook": "mul1", "bits": 5, "wo_a_programs": [
                {"first_row": 1, "last_row": 64, "programs": ["narrow_k5"]},
                {"first_row": 65, "last_row": 4096, "programs": ["rotate", "wide_k5"]}]},
            {"input_features": 4096, "output_features": 1024, "sharded_side": 1, "codebook": "mul1", "bits": 4}]}},
            "programs": [
                {"name": "dense_trellis_k6_narrow_k5", "capacity_rows": 64, "geometry": {"bits": 5, "codebook": "mul1"}},
                {"name": "dense_trellis_k6_rotate", "capacity_rows": 4096, "geometry": {}},
                {"name": "dense_trellis_k6_wide_k5", "capacity_rows": 4096, "geometry": {"bits": 5, "codebook": "mul1"}}]})
    }

    #[test]
    fn a_package_names_the_programs_per_width_and_row_range() -> Result<()> {
        let range = |first, last, programs: &[&str]| RowRange { first, last,
            programs: programs.iter().map(|name| format!("dense_trellis_k6_{name}")).collect() };
        assert_eq!(programs(&package(), 5, "mul1", &RUNGS)?,
            Some(vec![range(1, 64, &["narrow_k5"]), range(65, 4096, &["rotate", "wide_k5"])]));
        for (bits, codebook) in [(4, "mul1"), (3, "mul1"), (6, "mul1"), (5, "mcg")] {
            assert_eq!(programs(&package(), bits, codebook, &RUNGS)?, None, "K{bits} {codebook}");
        }
        Ok(())
    }

    #[test]
    fn incomplete_or_foreign_programs_are_refused() {
        for (path, value, reason) in [
            ("/families/dense_trellis_k6/row_policies/1/wo_a_programs/0/last_row", json!(63), "between two decode graph sizes"),
            ("/families/dense_trellis_k6/row_policies/1/wo_a_programs/1/first_row", json!(66), "where row 65 is due"),
            ("/families/dense_trellis_k6/row_policies/1/wo_a_programs/1/first_row", json!(64), "where row 65 is due"),
            ("/families/dense_trellis_k6/row_policies/1/wo_a_programs/1/last_row", json!(2752), "cover 2752 of 4096 rows"),
            ("/families/dense_trellis_k6/row_policies/1/wo_a_programs/1/programs", json!([]), "names no program"),
            ("/families/dense_trellis_k6/row_policies/1/wo_a_programs", json!([]), "cover 0 of 4096 rows"),
            ("/programs/1/name", json!("dense_trellis_k6_other"), "is not in the package"),
            ("/programs/0/capacity_rows", json!(63), "over 64 rows"),
            ("/programs/2/geometry/bits", json!(4), "does not run K5 mul1 slices"),
            ("/programs/2/geometry/codebook", json!("mcg"), "does not run K5 mul1 slices"),
        ] {
            let mut package = package();
            *package.pointer_mut(path).unwrap() = value;
            let error = format!("{:#}", programs(&package, 5, "mul1", &RUNGS).unwrap_err());
            assert!(error.contains(reason), "{path}: {error}");
        }
    }
}
