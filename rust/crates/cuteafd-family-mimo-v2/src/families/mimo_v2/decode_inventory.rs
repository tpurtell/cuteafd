//! The startup program inventory of a MiMo boot decode capacity (#438).
//!
//! The shipping `_m64` capacity keeps its existing per-program checks. A wider capacity
//! refuses before any module loads or weight is staged unless every decode-route program
//! it launches is exported at that capacity, and unless its KV records can stage a step
//! of that width (BMS pages seal at most `KV_BMS_SEAL_ROWS` rows a step).
use anyhow::{ensure, Result};
use cuteafd_loader::families::mimo_v2::MimoKvFormats;
use cuteafd_loader::families::mimo_v2::decode_graph::MimoDecodeCapacity;

/// Refuses a boot capacity whose programs or KV records cannot serve it. `capacity_of`
/// returns an exported program's `capacity_rows`, `None` when the build lacks it.
pub(super) fn require(decode: MimoDecodeCapacity, geometries: &[&str], kv: MimoKvFormats,
    bf16_output: bool, fp8_output: bool, capacity_of: impl Fn(&str) -> Option<u32>) -> Result<()> {
    if decode == MimoDecodeCapacity::M64 {
        return Ok(());
    }
    let rows = decode.rows();
    if kv.full.bms_layout().is_some() {
        ensure!(rows <= cuteafd_core::KV_BMS_SEAL_ROWS, "MiMo DECODE_ROWS={rows} refused: {}",
            cuteafd_core::BmsError::DecodeRows(rows));
    }
    let missing = cuteafd_loader::families::mimo_v2::admission::decode_programs(geometries, kv, decode,
        bf16_output, fp8_output).into_iter()
        .filter_map(|name| match capacity_of(&name) {
            Some(capacity) if capacity as usize >= rows => None,
            Some(capacity) => Some(format!("{name} (capacity {capacity})")),
            None => Some(name),
        })
        .collect::<Vec<_>>();
    ensure!(missing.is_empty(), "MiMo DECODE_ROWS={rows} needs the {} decode programs at capacity {rows}; \
        this build lacks: {}. Export the mimo*_{} coordinator decode programs (#438) or set DECODE_ROWS=64",
        decode.program_cap(), missing.join(", "), decode.program_cap());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::{GqaBmsKvLayout, MimoServingKvLayout};
    use cuteafd_loader::families::mimo_v2::admission::decode_programs;

    #[test]
    fn shipping_capacity_keeps_its_existing_checks() {
        assert!(require(MimoDecodeCapacity::M64, &["mimop"], MimoKvFormats::default(), true, true, |_| None).is_ok());
    }

    #[test]
    fn wide_capacity_requires_every_m128_decode_program_of_both_geometries() {
        let kv = MimoKvFormats::default();
        let names = decode_programs(&["mimop", "mimop2"], kv, MimoDecodeCapacity::M128, true, true);
        assert_eq!(names.len(), 14);
        assert!(names.iter().all(|name| name.ends_with("_m128")), "{names:?}");
        for name in ["mimop_full_qkv_projection_m128", "mimop2_swa_qkv_projection_m128", "mimop2_ffn_m128",
            "mimop_o_m128", "mimop2_o_w8_m128"] {
            assert!(names.iter().any(|n| n == name), "{name}");
        }
        let complete = |name: &str| names.iter().any(|n| n == name).then_some(128);
        require(MimoDecodeCapacity::M128, &["mimop", "mimop2"], kv, true, true, complete).unwrap();
        // The m64 exports alone (today's builds) refuse by name.
        let shipping = decode_programs(&["mimop", "mimop2"], kv, MimoDecodeCapacity::M64, true, true);
        let error = require(MimoDecodeCapacity::M128, &["mimop", "mimop2"], kv, true, true,
            |name| shipping.iter().any(|n| n == name).then_some(64)).unwrap_err().to_string();
        assert!(error.contains("DECODE_ROWS=128") && error.contains("mimop_ffn_m128")
            && error.contains("mimo*_m128"), "{error}");
        // A program exported below the capacity is named with its capacity.
        let error = require(MimoDecodeCapacity::M128, &["mimop"], kv, true, false,
            |name| Some(if name == "mimop_ffn_m128" { 64 } else { 128 })).unwrap_err().to_string();
        assert!(error.contains("mimop_ffn_m128 (capacity 64)"), "{error}");
        // Only the selected o_proj siblings are required.
        let bf16_only = decode_programs(&["mimop"], kv, MimoDecodeCapacity::M128, true, false);
        assert!(bf16_only.iter().any(|n| n == "mimop_o_m128") && !bf16_only.iter().any(|n| n.contains("o_w8")));
    }

    #[test]
    fn bms_pages_refuse_a_wide_capacity_before_programs() {
        let kv = MimoKvFormats { full: MimoServingKvLayout::Bms(GqaBmsKvLayout::I4m), ..MimoKvFormats::default() };
        let error = require(MimoDecodeCapacity::M128, &["mimop"], kv, true, true, |_| Some(128))
            .unwrap_err().to_string();
        assert!(error.contains("DECODE_ROWS=128"), "{error}");
    }
}
