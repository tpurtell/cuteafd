//! Qwen4 MoE native FITQ 2.0 daemon preflight checks and Spark/RTX package contract
//! verification (#930).
//!
//! Enforces fail-closed before CUDA library load or allocation:
//! - Single quantized dense core (`fq6`), `rot_in = rot_out = 128`, NO MC views
//!   (`CORE_VIEW != original` refused).
//! - Validated `Qwen4Fitq2Catalog` (exact pair/half-step resolution, `<= 2` routed codes).
//! - Three-state `a8_block_size` + `#31367` Spark A16/A8 policy + `SPARK_PREFILL_REPLY_FORMAT=bf16`.
//! - Strict batch-invariant decode contract (`decode_rows == 64`, exact-row decode graphs,
//!   decode capacities `<= 128` strictly A16).
//! - Installed Spark (`1, 2, 4, 8` Sparks) and RTX (`1, 2` RTX) EXL3 program bank keys +
//!   `PROGRAMS.json` compact-core stages + dense `fq6` `fitq_srow_bytes=4` programs.
//! - Zero `"other"` arena bytes and an **arena/weight-and-workspace lower-bound estimate**
//!   (quantized core/routed arenas + `Kind::Exact` checkpoint tensors + listed workspaces;
//!   excludes KV-cache capacity and coordinator serving overhead, which remain gated on
//!   `#1061` and coordinator KV-pool admission).

use super::{engine, EngineArgs};
use anyhow::{ensure, Result};
use cuteafd_core::SparkReplyFormat;
use cuteafd_loader_placement::{
    placement::{attention, AttentionPlacement, Onboard},
    plan::checkpoint::{CheckpointView, CoreView},
};
use cuteafd_loader_qwen4::{
    families::qwen4::{
        config::Qwen4Architecture,
        fitq2::{
            verify_program_bank, ProgramBankVerification, Qwen4Fitq2Catalog,
            Qwen4Fitq2MemoryTable, Qwen4Fitq2Topology,
        },
        Qwen4Config,
    },
    placement::families::qwen4::moe_plan::MountMode,
};

/// Pure-CPU preflight validation and arena/weight-and-workspace lower-bound estimate inputs
/// for a Qwen4 MoE native FITQ 2.0 launch.
///
/// `rtx_budgets` and `spark_budgets` are checked against the weight-and-workspace lower-bound
/// estimate (including quantized core/routed arenas, `Kind::Exact` checkpoint tensors, and
/// listed workspaces); full KV-cache and coordinator serving admission remains gated on `#1061`.
pub struct Fitq2PreflightEstimateRequest<'a> {
    pub args: &'a EngineArgs,
    pub rtx_budgets: &'a [u64],
    pub spark_budgets: &'a [u64],
    pub spark_reply: SparkReplyFormat,
    pub mount_mode: MountMode,
    pub rank_sms: &'a [usize],
}

/// Validated preflight state and arena/weight-and-workspace lower-bound table produced
/// without touching CUDA.
#[derive(Debug)]
pub struct ValidatedFitq2PreflightEstimate {
    pub catalog: Qwen4Fitq2Catalog,
    pub topology: Qwen4Fitq2Topology,
    pub bank: ProgramBankVerification,
    pub memory: Qwen4Fitq2MemoryTable,
}

/// Validate CLI flags, `CORE_VIEW`, batch-invariant decode invariants, and the FITQ 2.0
/// checkpoint catalog + topology.
pub fn validate_qwen4_fitq2_cli_and_catalog(
    args: &EngineArgs,
    cfg: &Qwen4Config,
    view: &CheckpointView,
    mount_mode: MountMode,
) -> Result<(Qwen4Fitq2Catalog, Qwen4Fitq2Topology)> {
    ensure!(
        cfg.architecture == Qwen4Architecture::Moe,
        "expected Qwen4Architecture::Moe for native FITQ 2.0"
    );
    ensure!(
        args.core_view == CoreView::Original,
        "Qwen4 MoE FITQ 2.0 checkpoints have one quantized core; CORE_VIEW={} is not accepted (no MC views)",
        args.core_view.name()
    );
    ensure!(
        args.mtp == 0,
        "Qwen4 MoE native FITQ 2.0 checkpoints leave stored MTP weights inactive; set SPECULATOR=dflash2 or off"
    );
    ensure!(
        !args.shared_only && args.expert_window.is_none(),
        "Qwen4 MoE FITQ 2.0 requires admitted resident/Spark routed experts; --shared-only and --expert-window are unsupported"
    );
    ensure!(
        args.layers.is_none_or(|n| n == cfg.layers),
        "Qwen4 MoE FITQ 2.0 startup requires all {} layers",
        cfg.layers
    );
    ensure!(
        !args.fp8_decode && !args.fp8_prefill_w8a8 && !args.mtp_fp8_head,
        "Qwen4 MoE FITQ 2.0 uses its single native fq6 dense core; disable --fp8-decode / --mtp-fp8-head"
    );
    let requested_attn = attention::parse(&args.attention_placement).map_err(anyhow::Error::msg)?;
    ensure!(
        requested_attn.is_none() || requested_attn == Some(AttentionPlacement::Layers),
        "Qwen4 MoE FITQ 2.0 supports whole-layer attention only (ATTENTION_PLACEMENT=auto or layers)"
    );

    let mut devices = vec![args.device];
    if let Some(peer) = args.split_device {
        ensure!(peer != args.device, "Qwen4 MoE dual devices must differ");
        devices.push(peer);
    }
    let rtx = devices.len();
    let sparks = args
        .peers
        .as_deref()
        .map_or(0, |peers| peers.split(',').filter(|p| !p.is_empty()).count());
    ensure!(
        sparks > 0 || args.local_experts,
        "Qwen4 MoE FITQ 2.0 requires --peers (1, 2, 4 or 8 Spark ranks) or --local-experts"
    );

    // Strict batch-invariant decode contract: fixed 64-row decode slot, exact-row graphs
    // (trellis dense core does not use live-bucketed decode graphs).
    let decode_rows = args.resolved_decode_rows_for(cfg.family_id(), args.slots.max(1) as u64)?;
    ensure!(
        decode_rows == engine::DECODE_ROWS,
        "Qwen4 MoE FITQ 2.0 strict batch-invariant decode requires decode_rows={} (resolved {decode_rows})",
        engine::DECODE_ROWS
    );
    ensure!(
        args.decode_graph_buckets != crate::shared::decode_graph::DecodeGraphBuckets::On,
        "Qwen4 MoE FITQ 2.0 trellis core requires exact-row decode graphs (disable --decode-graph-buckets=on)"
    );

    let prefill = args.resolved_prefill_for(Qwen4Architecture::Moe)?;
    let onboard = match args.onboard.map(|s| s.resolve(cfg.layers)) {
        Some(Onboard::Layers(count)) => count,
        None | Some(Onboard::Auto) => {
            if sparks == 0 {
                cfg.layers
            } else {
                0
            }
        }
    };

    let catalog = Qwen4Fitq2Catalog::open(view)?;
    let topology = Qwen4Fitq2Topology::new(
        rtx,
        sparks,
        onboard,
        cfg.layers,
        usize::try_from(prefill.unit_rows)?,
        usize::try_from(prefill.waves)?,
        decode_rows,
        mount_mode,
    )?;
    Ok((catalog, topology))
}

/// Fail-closed pure-CPU preflight validation and **arena/weight-and-workspace lower-bound
/// estimate** for Qwen4 MoE native FITQ 2.0: validates `CORE_VIEW`, checkpoint catalog,
/// Spark/RTX topology (`1/2/4/8` Sparks, `1/2` RTX), `PROGRAMS.json` compact-core + dense
/// `fq6` (`fitq_srow_bytes=4`) + EXL3 program bank keys, `#31367` + `a8_block_size` prefill
/// policy, zero `"other"` arena bytes, and the RTX/Spark weight-and-workspace lower-bound
/// budget check (including `Kind::Exact` checkpoint tensors; NOT full physical KV-cache +
/// coordinator serving admission, which awaits `#1061` and coordinator KV-pool admission).
pub fn validate_qwen4_fitq2_preflight_estimate(
    req: &Fitq2PreflightEstimateRequest<'_>,
) -> Result<ValidatedFitq2PreflightEstimate> {
    ensure!(
        req.args.core_view == CoreView::Original,
        "Qwen4 MoE FITQ 2.0 checkpoints have one quantized core; CORE_VIEW={} is not accepted (no MC views)",
        req.args.core_view.name()
    );
    let cfg = Qwen4Config::read(&req.args.snapshot)?;
    let view = CheckpointView::select(&req.args.snapshot, req.args.core_view)?;
    let (catalog, topology) =
        validate_qwen4_fitq2_cli_and_catalog(req.args, &cfg, &view, req.mount_mode)?;
    let bank = verify_program_bank(
        &catalog,
        &topology,
        &req.args.manifest,
        req.args.fitq_prefill,
        req.spark_reply,
        req.rank_sms,
    )?;
    let memory = Qwen4Fitq2MemoryTable::build(
        &catalog,
        &topology,
        None,
        req.args.fitq_prefill,
        Some(&req.args.manifest),
        req.spark_reply,
    )?;
    for rank in &memory.rtx_ranks {
        ensure!(
            rank.other_bytes() == 0,
            "Qwen4 MoE FITQ 2.0 RTX rank {} has non-zero 'other' arena bytes ({})",
            rank.partition.rank,
            rank.other_bytes()
        );
    }
    for rank in &memory.spark_ranks {
        ensure!(
            rank.other_bytes() == 0,
            "Qwen4 MoE FITQ 2.0 Spark rank {} has non-zero 'other' arena bytes ({})",
            rank.partition.rank,
            rank.other_bytes()
        );
    }
    memory.check_weight_and_workspace_lower_bound_budgets(req.rtx_budgets, req.spark_budgets)?;
    Ok(ValidatedFitq2PreflightEstimate {
        catalog,
        topology,
        bank,
        memory,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use cuteafd_loader_io::formats::{
        exl3_storage::{FITQ_FQ2, FITQ_FQ3, FITQ_Q2K3P5, FITQ_Q3K2P5, FITQ_Q3K4P5},
        fitq2::{fixture::generate as generate_io_fitq2_fixture, A8Block, MANIFEST},
    };
    use cuteafd_loader_placement::plan::fitq_prefill::Policy;
    use cuteafd_loader_qwen4::families::qwen4::fitq2::{
        test_fixture::{
            install_fitq2_program_bank, write_qwen4_fitq2_snapshot, Qwen4Fitq2FixtureSpec,
        },
        QWEN4_FITQ2_3BPW_PAIR, QWEN4_FITQ2_3P25_PAIR, QWEN4_FITQ2_3P75_PAIR,
        QWEN4_FITQ2_4BPW_PAIR, QWEN4_FITQ2_FLAT_3P5_PAIR,
    };
    use std::fs;
    use std::path::Path;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        engine: EngineArgs,
    }

    fn make_args(snapshot: &Path, manifest: &Path, extra: &[&str]) -> Result<EngineArgs> {
        let mut argv = vec![
            "qwen".to_string(),
            "--snapshot".into(),
            snapshot.display().to_string(),
            "--native-lib".into(),
            "/missing/libcuteafd_native.so".into(),
            "--manifest".into(),
            manifest.display().to_string(),
        ];
        argv.extend(extra.iter().map(|s| (*s).to_string()));
        Ok(Cli::try_parse_from(argv)?.engine)
    }

    fn spark_peers(count: usize) -> String {
        (0..count)
            .map(|r| format!("10.0.0.{}:9870", r + 1))
            .collect::<Vec<_>>()
            .join(",")
    }

    #[test]
    fn io_fitq2_fixture_enforces_core_view_refusal_and_a8_block_size_states() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut manifest = generate_io_fitq2_fixture(dir.path(), true);
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        assert_eq!(view.fitq2().unwrap().a8, A8Block::Default);
        assert!(view.fitq2().unwrap().a8.require_a8().is_ok());

        for non_orig in [CoreView::K6Compact, CoreView::K8Compact, CoreView::Fp8Compact] {
            let err = CheckpointView::select(dir.path(), non_orig)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("CORE_VIEW") || err.contains("FITQ"),
                "expected CORE_VIEW refusal for {non_orig:?}, got: {err}"
            );
        }

        // WholeToken (`null`) refuses A8.
        manifest["meta"]["a8_block_size"] = serde_json::Value::Null;
        fs::write(dir.path().join(MANIFEST), serde_json::to_vec(&manifest)?)?;
        let view_null = CheckpointView::select(dir.path(), CoreView::Original)?;
        assert_eq!(view_null.fitq2().unwrap().a8, A8Block::WholeToken);
        assert!(view_null.fitq2().unwrap().a8.require_a8().is_err());

        // Block(64) refuses A8; Block(128) permits A8.
        manifest["meta"]["a8_block_size"] = serde_json::json!(64);
        fs::write(dir.path().join(MANIFEST), serde_json::to_vec(&manifest)?)?;
        assert!(CheckpointView::select(dir.path(), CoreView::Original)?
            .fitq2()
            .unwrap()
            .a8
            .require_a8()
            .is_err());

        manifest["meta"]["a8_block_size"] = serde_json::json!(128);
        fs::write(dir.path().join(MANIFEST), serde_json::to_vec(&manifest)?)?;
        assert!(CheckpointView::select(dir.path(), CoreView::Original)?
            .fitq2()
            .unwrap()
            .a8
            .require_a8()
            .is_ok());
        Ok(())
    }

    #[test]
    fn qwen4_fitq2_startup_1_2_4_8_sparks_and_1_2_rtx_across_all_target_pairs() -> Result<()> {
        // Test all required Ask #333 mixes, flat half-steps, and legacy Q pair.
        let cases: &[(&str, Qwen4Fitq2FixtureSpec, [usize; 2], bool, Policy)] = &[
            (
                "3bpw fq2p5+fq3p5",
                Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
                QWEN4_FITQ2_3BPW_PAIR,
                false,
                Policy::Exact, // #31367: general FITQ pair auto -> Spark A16
            ),
            (
                "4bpw fq3p5+fq4p5",
                Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_4BPW_PAIR),
                QWEN4_FITQ2_4BPW_PAIR,
                false,
                Policy::Exact,
            ),
            (
                "flat 3.5 fq3p5",
                Qwen4Fitq2FixtureSpec::for_flat(FITQ_Q2K3P5),
                QWEN4_FITQ2_FLAT_3P5_PAIR,
                false,
                Policy::Exact,
            ),
            (
                "3.25bpw fq3+fq3p5",
                Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3P25_PAIR),
                QWEN4_FITQ2_3P25_PAIR,
                false,
                Policy::Exact,
            ),
            (
                "3.75bpw fq3p5+fq4",
                Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3P75_PAIR),
                QWEN4_FITQ2_3P75_PAIR,
                false,
                Policy::Exact,
            ),
            (
                "legacy fq2+fq3",
                Qwen4Fitq2FixtureSpec::for_pair([FITQ_FQ2, FITQ_FQ3]),
                [FITQ_FQ2, FITQ_FQ3],
                true,
                Policy::Int8, // #31367: legacy Q pair preserves Spark A8 when shipped
            ),
        ];

        for (label, spec, expected_pair, spark_ship_a8, expected_spark_auto) in cases {
            let snap_dir = tempfile::tempdir()?;
            write_qwen4_fitq2_snapshot(snap_dir.path(), spec)?;
            let bank_dir = tempfile::tempdir()?;
            let manifest = install_fitq2_program_bank(
                bank_dir.path(),
                *expected_pair,
                true,
                *spark_ship_a8,
                4,
                true,
            )?;

            // 1x RTX & 2x RTX local (0 Sparks).
            for rtx in [1usize, 2] {
                let extra: Vec<&str> = if rtx == 1 {
                    vec!["--local-experts"]
                } else {
                    vec!["--local-experts", "--split-device", "1"]
                };
                let args = make_args(snap_dir.path(), &manifest, &extra)?;
                let validated = validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
                    args: &args,
                    rtx_budgets: &vec![96 << 30; rtx],
                    spark_budgets: &[],
                    spark_reply: SparkReplyFormat::Bf16,
                    mount_mode: MountMode::DirectMount,
                    rank_sms: &vec![188; rtx],
                })?;
                assert_eq!(validated.catalog.routed_pair, *expected_pair, "{label} {rtx}rtx");
                assert_eq!(validated.topology.decode_rows, 64, "{label} {rtx}rtx");
                assert_eq!(validated.memory.rtx_ranks.len(), rtx, "{label} {rtx}rtx");
                assert!(validated.memory.spark_ranks.is_empty(), "{label} {rtx}rtx");
                assert_eq!(validated.bank.resolved_prefill.core, Policy::Int8, "{label} {rtx}rtx");
                assert_eq!(validated.bank.resolved_prefill.rtx_routed, Policy::Int8, "{label} {rtx}rtx");
                assert_eq!(validated.bank.compact_stage_programs.len(), 7, "{label} {rtx}rtx");
                for r in &validated.memory.rtx_ranks {
                    assert_eq!(r.other_bytes(), 0, "{label} {rtx}rtx rank {}", r.partition.rank);
                }
            }

            // 1, 2, 4, 8 Sparks (with 1 RTX coordinator).
            for sparks in [1usize, 2, 4, 8] {
                let peers = spark_peers(sparks);
                let args = make_args(snap_dir.path(), &manifest, &["--peers", &peers])?;
                let validated = validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
                    args: &args,
                    rtx_budgets: &[96 << 30],
                    spark_budgets: &vec![128 << 30; sparks],
                    spark_reply: SparkReplyFormat::Bf16,
                    mount_mode: MountMode::DirectMount,
                    rank_sms: &[188],
                })?;
                assert_eq!(validated.catalog.routed_pair, *expected_pair, "{label} {sparks}sparks");
                assert_eq!(
                    validated.bank.resolved_prefill.spark_routed,
                    Some(*expected_spark_auto),
                    "{label} {sparks}sparks"
                );
                assert_eq!(validated.bank.spark_layouts.len(), sparks, "{label} {sparks}sparks");
                assert_eq!(validated.memory.spark_ranks.len(), sparks, "{label} {sparks}sparks");
                for s in &validated.memory.spark_ranks {
                    assert_eq!(s.other_bytes(), 0, "{label} {sparks}sparks rank {}", s.partition.rank);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn qwen4_fitq2_startup_refuses_forced_a8_core_view_missing_spark_keys_and_contract_violations(
    ) -> Result<()> {
        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let peers2 = spark_peers(2);
        let peers8 = spark_peers(8);

        // 1. #31367: forced EXL3_PREFILL=int8 refused on fq2p5+fq3p5 Sparks.
        let forced_a8 = make_args(
            snap_dir.path(),
            &manifest,
            &["--peers", &peers2, "--exl3-prefill", "int8"],
        )?;
        let err = validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &forced_a8,
            rtx_budgets: &[96 << 30],
            spark_budgets: &[128 << 30; 2],
            spark_reply: SparkReplyFormat::Bf16,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("A16") || err.contains("int8"), "{err}");

        // 2. Non-original CORE_VIEW refused (no MC-view fallback).
        for view_name in ["k6-compact", "k8-compact", "fp8-compact"] {
            let cv_args = make_args(
                snap_dir.path(),
                &manifest,
                &["--peers", &peers2, "--core-view", view_name],
            )?;
            let err = validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
                args: &cv_args,
                rtx_budgets: &[96 << 30],
                spark_budgets: &[128 << 30; 2],
                spark_reply: SparkReplyFormat::Bf16,
                mount_mode: MountMode::DirectMount,
                rank_sms: &[188],
            })
            .unwrap_err()
            .to_string();
            assert!(err.contains("CORE_VIEW") && err.contains("no MC views"), "{view_name}: {err}");
        }

        // 3. Uneven Spark worlds (3, 5, 6, 7) and 9 refused.
        for bad_sparks in [3usize, 5, 6, 7, 9] {
            let peers = spark_peers(bad_sparks);
            let args = make_args(snap_dir.path(), &manifest, &["--peers", &peers])?;
            assert!(
                validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
                    args: &args,
                    rtx_budgets: &[96 << 30],
                    spark_budgets: &vec![128 << 30; bad_sparks],
                    spark_reply: SparkReplyFormat::Bf16,
                    mount_mode: MountMode::DirectMount,
                    rank_sms: &[188],
                })
                .is_err(),
                "sparks={bad_sparks} must be refused"
            );
        }

        // 4. Strict batch-invariant decode: --decode-graph-buckets=on and --mtp=3 refused.
        let live_args = make_args(
            snap_dir.path(),
            &manifest,
            &["--peers", &peers2, "--decode-graph-buckets", "on"],
        )?;
        assert!(validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &live_args,
            rtx_budgets: &[96 << 30],
            spark_budgets: &[128 << 30; 2],
            spark_reply: SparkReplyFormat::Bf16,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })
        .is_err());

        let mtp_args = make_args(snap_dir.path(), &manifest, &["--peers", &peers2, "--mtp", "3"])?;
        assert!(validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &mtp_args,
            rtx_budgets: &[96 << 30],
            spark_budgets: &[128 << 30; 2],
            spark_reply: SparkReplyFormat::Bf16,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })
        .is_err());

        // 5. Compressed SparkReplyFormat::Fp8 refused for FITQ 2.0.
        let ok_args = make_args(snap_dir.path(), &manifest, &["--peers", &peers2])?;
        assert!(validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &ok_args,
            rtx_budgets: &[96 << 30],
            spark_budgets: &[128 << 30; 2],
            spark_reply: SparkReplyFormat::Fp8,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })
        .is_err());

        // 6. Insufficient Spark budget fails closed.
        assert!(validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &ok_args,
            rtx_budgets: &[96 << 30],
            spark_budgets: &[1 << 30; 2],
            spark_reply: SparkReplyFormat::Bf16,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })
        .is_err());

        // 7. Missing Spark program key for 8 Sparks (`tp8-rank7/m2752`) fails closed.
        let missing_dir = tempfile::tempdir()?;
        let missing_manifest = install_fitq2_program_bank(
            missing_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let pkg = cuteafd_loader_qwen4::families::qwen4::fitq2::package_name(QWEN4_FITQ2_3BPW_PAIR);
        fs::remove_dir_all(missing_dir.path().join("exl3").join(&pkg).join("tp8-rank7/m2752"))?;
        let args8 = make_args(snap_dir.path(), &missing_manifest, &["--peers", &peers8])?;
        let err = validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &args8,
            rtx_budgets: &[96 << 30],
            spark_budgets: &[128 << 30; 8],
            spark_reply: SparkReplyFormat::Bf16,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("tp8-rank7") && err.contains("m2752"), "{err}");

        // 8. Wrong experts=256 inside `tp8-rank0` (8 Sparks must use EP2xTP4 experts=128) fails closed.
        let bad_ep = tempfile::tempdir()?;
        let bad_ep_manifest = install_fitq2_program_bank(
            bad_ep.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let m1_path = bad_ep.path().join("exl3").join(&pkg).join("tp8-rank0/m1/v41_exl3.json");
        let mut m1: serde_json::Value = serde_json::from_slice(&fs::read(&m1_path)?)?;
        m1["experts"] = serde_json::json!(256);
        fs::write(&m1_path, serde_json::to_vec(&m1)?)?;
        let args8_bad = make_args(snap_dir.path(), &bad_ep_manifest, &["--peers", &peers8])?;
        assert!(validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &args8_bad,
            rtx_budgets: &[96 << 30],
            spark_budgets: &[128 << 30; 8],
            spark_reply: SparkReplyFormat::Bf16,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })
        .is_err());

        // 9. a8_block_size = null (WholeToken) refuses forced A8 even on legacy fq2+fq3,
        //    while auto downgrades cleanly to A16 for both dense core and Sparks.
        let legacy_null_dir = tempfile::tempdir()?;
        let mut null_spec = Qwen4Fitq2FixtureSpec::for_pair([FITQ_FQ2, FITQ_FQ3]);
        null_spec.a8_block_size = Some(None);
        write_qwen4_fitq2_snapshot(legacy_null_dir.path(), &null_spec)?;
        let legacy_bank = tempfile::tempdir()?;
        let legacy_manifest = install_fitq2_program_bank(
            legacy_bank.path(),
            [FITQ_FQ2, FITQ_FQ3],
            true,
            true,
            4,
            true,
        )?;
        let auto_null = make_args(legacy_null_dir.path(), &legacy_manifest, &["--peers", &peers2])?;
        let validated_null = validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &auto_null,
            rtx_budgets: &[96 << 30],
            spark_budgets: &[128 << 30; 2],
            spark_reply: SparkReplyFormat::Bf16,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })?;
        assert_eq!(validated_null.bank.resolved_prefill.core, Policy::Exact);
        assert_eq!(validated_null.bank.resolved_prefill.spark_routed, Some(Policy::Exact));

        let forced_null = make_args(
            legacy_null_dir.path(),
            &legacy_manifest,
            &["--peers", &peers2, "--exl3-prefill", "int8"],
        )?;
        let err = validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &forced_null,
            rtx_budgets: &[96 << 30],
            spark_budgets: &[128 << 30; 2],
            spark_reply: SparkReplyFormat::Bf16,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("a8_block_size=128"), "{err}");

        // 10. 3+ routed codes fail closed (#1053).
        let three_dir = tempfile::tempdir()?;
        let mut three_spec = Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR);
        three_spec.routed_codes = vec![FITQ_Q3K2P5, FITQ_Q2K3P5, FITQ_Q3K4P5];
        write_qwen4_fitq2_snapshot(three_dir.path(), &three_spec)?;
        let args_three = make_args(three_dir.path(), &manifest, &["--peers", &peers2])?;
        let err = validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &args_three,
            rtx_budgets: &[96 << 30],
            spark_budgets: &[128 << 30; 2],
            spark_reply: SparkReplyFormat::Bf16,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("#1053"), "{err}");
        Ok(())
    }

    /// Review #3727 Finding 2: `qwen4::open` on a native FITQ 2.0 checkpoint runs CLI/catalog
    /// and program-bank verification without entering HF/MC `Family::open`, and reports ONLY
    /// the checks that actually ran (narrowed diagnostic; no misleading "startup checks passed").
    #[test]
    fn qwen4_open_fitq2_reports_only_cli_catalog_and_program_bank_checks() -> Result<()> {
        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let peers2 = spark_peers(2);
        let args = make_args(snap_dir.path(), &manifest, &["--peers", &peers2])?;
        let err = match crate::families::qwen4::open(&args) {
            Ok(_) => anyhow::bail!("expected qwen4::open to remain gated on #1061 for native FITQ 2.0"),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("CLI/catalog")
                && err.contains("program-bank checks passed")
                && err.contains("memory-table admission")
                && err.contains("physical device budgets")
                && err.contains("#1061"),
            "expected narrowed CLI/catalog + program-bank diagnostic, got: {err}"
        );
        assert!(
            !err.contains("startup checks"),
            "diagnostic must not falsely claim full startup checks passed: {err}"
        );
        Ok(())
    }

    /// Review #3727 Findings 3 & 4: preflight lower-bound estimate accounts for `Kind::Exact`
    /// checkpoint tensors on RTX (rejecting a quantized-only RTX budget with an explicit
    /// lower-bound diagnostic) and handles asymmetric Spark A8 banks consistently in Auto mode.
    #[test]
    fn qwen4_fitq2_preflight_charges_exact_tensors_and_handles_asymmetric_spark_a8() -> Result<()> {
        // 1. Exact checkpoint tensors are charged on RTX; a quantized-only budget fails closed.
        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let peers2 = spark_peers(2);
        let args = make_args(snap_dir.path(), &manifest, &["--peers", &peers2])?;
        let baseline = validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &args,
            rtx_budgets: &[96 << 30],
            spark_budgets: &[128 << 30; 2],
            spark_reply: SparkReplyFormat::Bf16,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })?;
        let r0 = &baseline.memory.rtx_ranks[0];
        assert!(r0.exact_weight_bytes > 0);
        assert_eq!(r0.exact_weight_bytes, baseline.catalog.stored_exact_bytes);

        let quantized_only_budget =
            r0.weight_and_workspace_lower_bound_bytes() - r0.exact_weight_bytes;
        let err = validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &args,
            rtx_budgets: &[quantized_only_budget],
            spark_budgets: &[128 << 30; 2],
            spark_reply: SparkReplyFormat::Bf16,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("weight-and-workspace lower-bound estimate")
                && err.contains("exact checkpoint tensor bytes")
                && err.contains("excludes KV cache")
                && err.contains("#1061"),
            "expected explicit lower-bound diagnostic, got: {err}"
        );

        // Exact lower-bound budget passes the lower-bound preflight check.
        validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &args,
            rtx_budgets: &[r0.weight_and_workspace_lower_bound_bytes()],
            spark_budgets: &[128 << 30; 2],
            spark_reply: SparkReplyFormat::Bf16,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })?;

        // 2. Asymmetric Spark ranks (rank 0 ships A8 + A16, rank 1 ships A16-only) on legacy
        //    fq2+fq3 pass Auto mode consistently with A16 in both bank verification & memory sizing.
        let legacy_snap = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            legacy_snap.path(),
            &Qwen4Fitq2FixtureSpec::for_pair([FITQ_FQ2, FITQ_FQ3]),
        )?;
        let asym_bank = tempfile::tempdir()?;
        let asym_manifest = install_fitq2_program_bank(
            asym_bank.path(),
            [FITQ_FQ2, FITQ_FQ3],
            true,
            true,
            4,
            true,
        )?;
        let pkg = cuteafd_loader_qwen4::families::qwen4::fitq2::package_name([FITQ_FQ2, FITQ_FQ3]);
        let rank1_dir = asym_bank.path().join("exl3").join(&pkg).join("tp2-rank1");
        for entry in fs::read_dir(&rank1_dir)? {
            let entry = entry?;
            if entry
                .file_name()
                .to_str()
                .is_some_and(|n| n.ends_with("-a8"))
            {
                fs::remove_dir_all(entry.path())?;
            }
        }
        let asym_args = make_args(legacy_snap.path(), &asym_manifest, &["--peers", &peers2])?;
        let asym = validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &asym_args,
            rtx_budgets: &[96 << 30],
            spark_budgets: &[128 << 30; 2],
            spark_reply: SparkReplyFormat::Bf16,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })?;
        assert_eq!(asym.bank.resolved_prefill.spark_routed, Some(Policy::Exact));
        assert_eq!(asym.memory.resolved_prefill.spark_routed, Some(Policy::Exact));
        Ok(())
    }

    #[test]
    fn qwen4_open_fitq2_refuses_pre_c5_c6_program_banks_before_executor_gate() -> Result<()> {
        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let peers2 = spark_peers(2);

        // 1. Pre-C5/C6 dense `fitq_srow_bytes = 2` bank must fail in `verify_program_bank`
        //    BEFORE reaching the live C5/C6 executor gate.
        let old_dense_bank = tempfile::tempdir()?;
        let old_dense_manifest = install_fitq2_program_bank(
            old_dense_bank.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            2,
            true,
        )?;
        let args_old_dense = make_args(snap_dir.path(), &old_dense_manifest, &["--peers", &peers2])?;
        let err = match crate::families::qwen4::open(&args_old_dense) {
            Ok(_) => anyhow::bail!("pre-C5/C6 dense bank must fail closed"),
            Err(e) => format!("{e:#}"),
        };
        assert!(
            err.contains("row-scale width") && !err.contains("program-bank checks passed"),
            "expected pre-C5/C6 dense bank refusal, got: {err}"
        );

        // 2. Pre-C5/C6 routed `v41_exl3.json` with `fitq_srow_bytes = 2` must fail closed.
        let old_routed_bank = tempfile::tempdir()?;
        let old_routed_manifest = install_fitq2_program_bank(
            old_routed_bank.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let pkg = cuteafd_loader_qwen4::families::qwen4::fitq2::package_name(QWEN4_FITQ2_3BPW_PAIR);
        let routed_path = old_routed_bank
            .path()
            .join("exl3")
            .join(&pkg)
            .join("tp2-rank0/m128/v41_exl3.json");
        let mut doc: serde_json::Value = serde_json::from_slice(&fs::read(&routed_path)?)?;
        doc["fitq_srow_bytes"] = serde_json::json!(2);
        fs::write(&routed_path, serde_json::to_vec(&doc)?)?;
        let args_old_routed = make_args(snap_dir.path(), &old_routed_manifest, &["--peers", &peers2])?;
        let err = match crate::families::qwen4::open(&args_old_routed) {
            Ok(_) => anyhow::bail!("pre-C5/C6 routed bank must fail closed"),
            Err(e) => format!("{e:#}"),
        };
        assert!(
            err.contains("FitqF32") && !err.contains("program-bank checks passed"),
            "expected pre-C5/C6 routed bank refusal, got: {err}"
        );
        Ok(())
    }
}
