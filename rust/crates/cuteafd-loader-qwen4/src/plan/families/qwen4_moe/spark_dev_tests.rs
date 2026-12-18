//! Exhaustive Cartesian Spark layout matrices for Qwen4-35B-A3B MC quants (#1002 dev tier).
//!
//! Representative unique-codepath coverage stays in `spark_tests.rs` on the standard merge gate.
//! Run these on demand when modifying Qwen4 MC Spark placement:
//!   `scripts/dev/cpu-gate --task <slug> --dev cuteafd-loader-qwen4::spark_dev_tests`
use super::spark_tests::{CODEBOOKS, check_spark_layout_snapshot, check_spark_quant_package};
use cuteafd_loader_io::formats::exl3_storage::{
    FITQ_Q2K2, FITQ_Q2K3, FITQ_Q2_TIERS, FITQ_Q3K2, FITQ_Q3K3, FITQ_Q3_TIERS, FITQ_T2P5,
};
use cuteafd_loader_placement::plan::checkpoint::CoreView;

#[test]
#[ignore = "dev-tier: exhaustive 4-snapshot x 4-topology x 2-onboard x 2-compact-view Qwen4 Spark matrix"]
fn mc_spark_layouts_admit_and_price_all_snapshots_dev() -> anyhow::Result<()> {
    for snapshot in CODEBOOKS.into_iter().chain(["fitq-wide"]) {
        check_spark_layout_snapshot(
            snapshot,
            &[(1, 2), (1, 1), (2, 4), (1, 4)],
            &[0, 12],
            &[CoreView::K8Compact, CoreView::K6Compact],
            true,
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "dev-tier: exhaustive 12-quant Qwen4 Spark package selection matrix"]
fn mc_spark_layouts_use_each_quants_own_package_all_12_dev() -> anyhow::Result<()> {
    for (codebook, bits, tiers, package) in [
        ("mcg", 4, [4, 5], "qwen4moe:exl3-k45"),
        ("mul1", 4, [4, 5], "qwen4moe:exl3-k45-mul1"),
        ("fitq", 4, [4, 6], "qwen4moe:exl3-k46-fitq"),
        ("mcg", 2, [2, 3], "qwen4moe:exl3-k23"),
        ("mul1", 2, [2, 3], "qwen4moe:exl3-k23-mul1"),
        ("fitq", 2, [2, 3], "qwen4moe:exl3-k23-fitq"),
        ("fitq", 3, [2, 3], "qwen4moe:exl3-k23-fitq"),
        ("fitq", FITQ_T2P5, [FITQ_T2P5, 3], "qwen4moe:exl3-k2p53-fitq"),
        ("fitq", FITQ_Q3K2, FITQ_Q3_TIERS, "qwen4moe:exl3-k23q3-fitq"),
        ("fitq", FITQ_Q3K3, FITQ_Q3_TIERS, "qwen4moe:exl3-k23q3-fitq"),
        ("fitq", FITQ_Q2K2, FITQ_Q2_TIERS, "qwen4moe:exl3-k23q2-fitq"),
        ("fitq", FITQ_Q2K3, FITQ_Q2_TIERS, "qwen4moe:exl3-k23q2-fitq"),
    ] {
        check_spark_quant_package(codebook, bits, tiers, package)?;
    }
    Ok(())
}
