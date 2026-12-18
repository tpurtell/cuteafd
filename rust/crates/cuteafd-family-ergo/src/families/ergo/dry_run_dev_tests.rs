//! Exhaustive 2 x 7 Cartesian reply-mode matrix for Ergo EXL3 Spark CPU dry-runs (#1002 dev tier).
//!
//! Unique reply-mode codepaths run in `dry_run_tests.rs`; run this exhaustive matrix on demand
//! when editing Ergo Spark reply-wire or workspace admission logic:
//!   `scripts/dev/cpu-gate --task <slug> --dev cuteafd-family-ergo::dry_run_dev_tests`
use anyhow::Result;
use super::dry_run_tests::{card, dry_run_cases};

#[test]
#[ignore = "dev-tier: exhaustive 2x7 decode-rows x reply-mode Ergo EXL3 Spark dry-run matrix"]
fn ergo_exl3_every_reply_mode_cartesian_dev() -> Result<()> {
    use cuteafd_core::SparkReplyFormat::{Bf16, Fp8, I6, I8, Nvfp4};
    let mut cases = Vec::new();
    for rows in [64, 128] {
        cases.extend([Bf16, Fp8, Nvfp4, I8, I6].map(|format| card(61, rows, format, false)));
        cases.extend([I8, I6].map(|format| card(61, rows, format, true)));
    }
    dry_run_cases(&cases)
}
