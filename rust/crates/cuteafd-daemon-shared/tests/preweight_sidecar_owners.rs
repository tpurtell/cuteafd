//! Isolated integration test: proves ZERO double-deduction when both coordinator
//! `spark_memory::install_sidecar_deductions` AND `preweight::install_sidecar_preweight_owners`
//! are installed in the same process (covering Qwen4 FITQ 2 empty `media: &[]` + `local.rs`
//! worker reservation + non-preweight `spark_memory::runtime_*` paths simultaneously).
use anyhow::Result;
use cuteafd_daemon_shared::shared::placement::preweight::{
    install_sidecar_preweight_owners, sidecar_preweight_owner_for_rank, SidecarPreweightOwner,
    SparkPreweight,
};
use cuteafd_loader_placement::placement::planner::{Baseline, Phase};
use cuteafd_loader_placement::serving_capacity::spark_memory::{
    install_samples, install_sidecar_deductions, runtime_bytes, runtime_parts,
    runtime_physical_bytes, set_carveout_enabled,
};
use cuteafd_transport::worker_selection::{PreweightMemorySample, PreweightSamplePhase};

const GB10: u64 = 130_594_156_544;

#[test]
fn placement_preweight_and_spark_memory_deduct_sidecars_once_without_double_counting() -> Result<()> {
    let asr_native = 2_625_000_000u64;
    let asr_blas = 226_183_168u64;
    let asr_total = 2_941_000_000u64;
    let pre0 = 120u64 << 30;
    let pre1 = 119u64 << 30;
    let carveout = 2_143_289_344u64;

    // Coordinator startup installs BOTH:
    // 1. `spark_memory::install_sidecar_deductions` (used by V4.1 / Hy4-flash / GLM-Flash / etc.)
    // 2. `preweight::install_sidecar_preweight_owners` (used by Qwen4 / Qwen4 FITQ 2)
    let samples_json = format!(
        r#"[{{"bytes":{pre0},"boot_id":"a","age_seconds":0,"carveout_bytes":{carveout}}},
            {{"bytes":{pre1},"boot_id":"b","age_seconds":0,"carveout_bytes":{carveout}}}]"#
    );
    install_samples(&samples_json)?;
    set_carveout_enabled(true);
    install_sidecar_deductions(&[asr_total, 0])?;
    let owner0 = SidecarPreweightOwner {
        rank: 0,
        planned_total_bytes: asr_total,
        planned_native_ledger_bytes: asr_native,
        planned_blas_bytes: asr_blas,
        sidecar_names: vec!["qwen3-asr".into()],
    };
    install_sidecar_preweight_owners(std::slice::from_ref(&owner0))?;
    assert_eq!(sidecar_preweight_owner_for_rank(0), Some(owner0));
    assert_eq!(sidecar_preweight_owner_for_rank(1), None);

    // 1. Non-preweight families deduct `asr_total` strictly once from `available`, never touching `carveout`.
    let peers = vec!["ostrich:19441".to_owned(), "dodo:19441".to_owned()];
    assert_eq!(runtime_parts(&peers)?, vec![(pre0 - asr_total, carveout), (pre1, carveout)]);
    assert_eq!(
        runtime_bytes(&peers)?,
        vec![(pre0 - asr_total) + carveout, pre1 + carveout]
    );
    assert_eq!(
        runtime_physical_bytes(&peers, 2)?,
        vec![(pre0 - asr_total) + carveout, pre1 + carveout]
    );

    // 2. Worker (`local.rs` in its own process) starts sidecar on rank 0, subtracting `asr_native`
    //    from its own `device_budget` once and serving `PostMediaPreweight` with `free_bytes = pre0 - asr_total`
    //    (eager) or `pre0 - asr_native` (lazy BLAS).
    //    Qwen4 FITQ 2 calls `budgets_with_witness(2, &[], None, 0)` with EMPTY `media: &[]`!
    let preweight_samples = vec![
        PreweightMemorySample {
            rank: 0,
            world: 2,
            session_id: 0xaa01,
            device_id: 0,
            device_name: "NVIDIA GB10".into(),
            arch: "sm_121".into(),
            sm_major: 12,
            sm_minor: 1,
            phase: PreweightSamplePhase::PostMediaPreweight,
            physical_bytes: GB10,
            free_bytes: pre0 - asr_total,
            pre_media_free_bytes: Some(pre0),
            media_reserved_bytes: asr_native,
            source: "live spark0 post-sidecar".into(),
        },
        PreweightMemorySample {
            rank: 1,
            world: 2,
            session_id: 0xaa02,
            device_id: 0,
            device_name: "NVIDIA GB10".into(),
            arch: "sm_121".into(),
            sm_major: 12,
            sm_minor: 1,
            phase: PreweightSamplePhase::PreMediaPreweight,
            physical_bytes: GB10,
            free_bytes: pre1,
            pre_media_free_bytes: None,
            media_reserved_bytes: 0,
            source: "live spark1 pre-media".into(),
        },
    ];
    let preweight = SparkPreweight::from_samples(preweight_samples)?;
    let (budgets, witnesses) = preweight.budgets_with_witness(2, &[], None, 0)?;

    // Verify ZERO double-deduction: rank 0 admitted free is `pre0 - asr_total` (NOT `pre0 - 2*asr_total`!).
    match budgets[0].baseline {
        Baseline::Sampled { free, phase, .. } => {
            assert_eq!(phase, Phase::Load);
            assert_eq!(free, pre0 - asr_total, "sidecar must be deducted once, never twice");
        }
        _ => panic!("expected sampled baseline"),
    }
    assert_eq!(witnesses[0].admitted_free_bytes, pre0 - asr_total);
    assert_eq!(witnesses[0].planned_vision_bytes, None);
    assert_eq!(witnesses[0].planned_sidecar_bytes, Some(asr_total));
    assert_eq!(witnesses[1].admitted_free_bytes, pre1);
    assert_eq!(witnesses[1].planned_sidecar_bytes, None);

    // 3. Even with `SIDECAR_PREWEIGHT_OWNERS` installed on rank 0, an RTX-only primary
    //    (`expert_ranks == 0`) succeeds cleanly with empty budgets & witnesses.
    let zero_experts = SparkPreweight::empty_for_zero_expert_ranks();
    let (empty_budgets, empty_witnesses) = zero_experts.budgets_with_witness(0, &[], None, 0)?;
    assert!(empty_budgets.is_empty());
    assert!(empty_witnesses.is_empty());

    Ok(())
}
