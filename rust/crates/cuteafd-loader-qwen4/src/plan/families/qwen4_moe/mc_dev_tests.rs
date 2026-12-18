//! Exhaustive 14-quant Cartesian matrices for Qwen4-35B-A3B MC EXL3 planning (#1002 dev tier).
//!
//! Representative unique-codepath coverage stays in `mc_tests.rs` on the standard merge gate.
//! Run these on demand when modifying Qwen4 MC storage/layout logic:
//!   `scripts/dev/cpu-gate --task <slug> --dev cuteafd-loader-qwen4::mc_dev_tests`
use super::mc_tests::{
    QUANTS, check_mc_compact_layout_for_quant, check_mc_fitq_wide_inputs,
    check_mc_layout_admits_exl3_owners, check_mc_native_mtp_compact,
    check_mc_plan_routes_experts, check_mc_routed_int8_prefill, check_mc_views_classified,
};
use cuteafd_loader_io::formats::exl3_storage::{FITQ_Q3K2, FITQ_Q3K3, FITQ_Q3_TIERS};
use cuteafd_loader_placement::plan::checkpoint::CoreView;

#[test]
#[ignore = "dev-tier: exhaustive 14-quant x 4-view Qwen4 MC census matrix"]
fn mc_views_plan_with_every_tensor_classified_all_quants_dev() -> anyhow::Result<()> {
    for quant in &QUANTS {
        check_mc_views_classified(quant)?;
    }
    Ok(())
}

#[test]
#[ignore = "dev-tier: exhaustive 14-quant x 3-view Qwen4 MC expert routing matrix"]
fn mc_plan_routes_experts_all_quants_dev() -> anyhow::Result<()> {
    for quant in &QUANTS {
        check_mc_plan_routes_experts(quant)?;
    }
    Ok(())
}

#[test]
#[ignore = "dev-tier: exhaustive 14-quant Qwen4 MC RTX EXL3 layout matrix"]
fn mc_layout_admits_exl3_owners_all_quants_dev() -> anyhow::Result<()> {
    for quant in &QUANTS {
        check_mc_layout_admits_exl3_owners(quant)?;
    }
    Ok(())
}

#[test]
#[ignore = "dev-tier: exhaustive 14-quant x 3-view Qwen4 MC compact core layout matrix"]
fn mc_compact_layouts_all_quants_dev() -> anyhow::Result<()> {
    for quant in &QUANTS {
        check_mc_compact_layout_for_quant(quant)?;
    }
    Ok(())
}

#[test]
#[ignore = "dev-tier: exhaustive 14-quant x 2-view Qwen4 MC native MTP compact matrix"]
fn mc_native_mtp_compact_all_quants_dev() -> anyhow::Result<()> {
    for quant in &QUANTS {
        check_mc_native_mtp_compact(quant, &[CoreView::K6Compact, CoreView::K8Compact])?;
    }
    Ok(())
}

#[test]
#[ignore = "dev-tier: exhaustive 3-width x 2-view Qwen4 FITQ wide-input matrix"]
fn mc_fitq_wide_inputs_all_widths_and_views_dev() -> anyhow::Result<()> {
    for (bits, tiers) in [(4, [4, 6]), (FITQ_Q3K2, FITQ_Q3_TIERS), (FITQ_Q3K3, FITQ_Q3_TIERS)] {
        check_mc_fitq_wide_inputs(bits, tiers, &[CoreView::K8Compact, CoreView::K6Compact])?;
    }
    Ok(())
}

#[test]
#[ignore = "dev-tier: exhaustive 14-quant Qwen4 MC routed A8 prefill matrix"]
fn mc_routed_int8_prefill_all_quants_dev() -> anyhow::Result<()> {
    for quant in &QUANTS {
        check_mc_routed_int8_prefill(quant)?;
    }
    Ok(())
}
