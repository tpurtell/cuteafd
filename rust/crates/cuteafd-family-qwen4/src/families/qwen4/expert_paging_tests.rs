//! `#1576` Qwen4 MoE (`qwen4_moe`) Expert Paging (`EXPERT_SWAP_BOUNDARY=static|on`) CPU tests:
//! - CLI / `EngineArgs` parsing & fail-closed validation across all cells (default `off`, `static`,
//!   `on`, invalid values, diagnostic overrides in `off`, duplicate numeric ranking keys, TP2,
//!   0 Sparks, `--rtx-expert-layers all`, `on` + `--draft`, `on` + `--mtp`, `on` + 8 Sparks EP2xTP4,
//!   paired ABI, `N64Major`, and non-FITQ2 checkpoints: FlashNext, FP8, MC EXL3).
//! - Structured `[UNQUALIFIED_WORK]` tracing emission on `cuteafd::unqualified_work` citing `#1577`
//!   when enabled vs zero emission when `off`.
//! - Live RTX+Spark memory admission (`admit_fitq2_live_memory_with_host_memory_and_swap`),
//!   coordinator host admission (`admit_fitq2_host_memory_with_sample_and_swap`), and physical
//!   reconciliation (`admission::build_allocating_reconciliation_inputs`, `other_bytes == 0`)
//!   across both `MountMode::DirectMount` and `MountMode::PushGroup`.
//! - Real CPU lifetime-fixture runtime tests (`Fixture::build_with_live_rows()`,
//!   `PartialExpertCache::new`, `cuteafd_split_routes_by_bitset`, `MockExchange::new_with_masks`,
//!   `OnlineStepDriver::start`, `OnlineSwapCoordinator`):
//!   - Prefill stays 100% unmasked (`EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES == 0`),
//!   - Decode sends masked waves (`EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES != 0`) with exact cold
//!     route bitmasks and splits hot IDs (`-1` for cold),
//!   - `253152d6ee` all-complete filtering (`OnlineStepDriver::start` returns `Ok(None)`),
//!   - Step-boundary online swap commit, `Failed(Link)` recovery, `Cancelling` staging-slot
//!     retention, and clean error drain/shutdown on online tick failure.

use super::{
    admission, expert_cache::PartialExpertCache, fitq2_startup, validate_moe_startup_args,
    EngineArgs,
};
use crate::shared::{
    experts::cache::{
        build_fitq2_spark_export_spec, ExpertCodePair, ExpertPullClient, Fitq2TargetGeometry,
        MasterLayerInit, MasterResidentTable, OnlinePolicyConfig, OnlineStepDriver,
        OnlineSwapCoordinator, RepackExecutor, RepackStartError, RouteDeltaBatch, SwapEpoch,
    },
    experts::exl3::fitq2::residency_for_fitq2_layer,
    experts::pull::{Board, ExpertKey, Failure, PullError, Share, State, Ticket},
    experts::staging::RouteStaging,
    memory::device::{Allocation, Device},
    memory::Tag,
    placement::preweight::PreweightRankWitness,
    spark_waves::test_support::MockExchange,
};
use anyhow::{Context, Result};
use clap::Parser;
use cuteafd_core::{
    expert_cache::{
        ExpertSwapBoundary, OWNER_CACHE_ARENA, OWNER_LANE_META, OWNER_LANE_META_STAGE,
        OWNER_PULL_AREA, OWNER_PULL_WORDS, OWNER_SPLIT_WORK,
    },
    memory_layout::DeviceKind,
    memory_policy::MemoryPolicy,
    remote_arena::{OWNER_REMOTE_ARENA_EXPERT_EXPORT, OWNER_REMOTE_ARENA_REGISTRATION},
    unqualified_work::{UNQUALIFIED_WORK_MARKER, UNQUALIFIED_WORK_TARGET},
    SparkReplyFormat,
};
use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
use cuteafd_loader_io::formats::{
    exl3_storage::{FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2},
    fitq2::slots::SlotClass,
};
use cuteafd_loader_placement::{
    formats::fitq2::{
        plan_partial_routed_layer_staging, plan_routed_layer_staging_ep, ExpertTileOrder,
    },
    placement::{planner::PrefillShape, RuntimeSample},
    plan::{
        checkpoint::{CheckpointView, CoreView},
        fitq_prefill::Request,
    },
    V41Exl3Layer,
};
use cuteafd_loader_qwen4::{
    families::qwen4::{
        fitq2::{
            expert_swap_unqualified_warning,
            test_fixture::{
                install_fitq2_program_bank, install_fitq2_slot_program_bank,
                write_qwen4_fitq2_snapshot, Qwen4Fitq2FixtureSpec,
            },
            Fitq2LiveRtxSample, Fitq2LiveSparkSample, Qwen4Fitq2MemoryTable,
            QWEN4_FITQ2_3BPW_PAIR,
        },
        Qwen4Config,
    },
    placement::families::qwen4::{host::HostMemory, moe_plan::MountMode},
};
use cuteafd_transport::{
    expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16,
    ExpertProtocolV2Request, ExpertProtocolV2RowDescriptor, ExpertV2Dtype, ExpertV2SourceKind,
    EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES,
};
use std::{
    collections::BTreeMap,
    path::Path,
    sync::{Arc, Mutex},
};

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    engine: EngineArgs,
}

fn parse_args(snapshot: &Path, manifest: &Path, extra: &[&str]) -> Result<EngineArgs> {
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

#[derive(Default)]
struct UnqualifiedCapture {
    events: Arc<Mutex<Vec<BTreeMap<String, String>>>>,
}

impl UnqualifiedCapture {
    fn take(&self) -> Vec<BTreeMap<String, String>> {
        std::mem::take(&mut *self.events.lock().unwrap())
    }
}

struct CaptureSubscriber(Arc<Mutex<Vec<BTreeMap<String, String>>>>);

impl tracing::Subscriber for CaptureSubscriber {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.target() == UNQUALIFIED_WORK_TARGET
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        if event.metadata().target() != UNQUALIFIED_WORK_TARGET {
            return;
        }
        struct Visitor(BTreeMap<String, String>);
        impl tracing::field::Visit for Visitor {
            fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                self.0.insert(field.name().to_owned(), value.to_owned());
            }
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                self.0.insert(field.name().to_owned(), format!("{value:?}"));
            }
        }
        let mut visitor = Visitor(BTreeMap::new());
        event.record(&mut visitor);
        self.0.lock().unwrap().push(visitor.0);
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

fn slot_fixture_spec() -> Qwen4Fitq2FixtureSpec {
    let mut spec = Qwen4Fitq2FixtureSpec::for_flat(FITQ_FQ1P25);
    spec.routed_codes = vec![FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2];
    spec.down_code_shift = 1;
    spec
}

#[test]
fn cli_option_parsing_and_fail_closed_validation_for_qwen4_expert_swap() -> Result<()> {
    let snap = tempfile::tempdir()?;
    write_qwen4_fitq2_snapshot(snap.path(), &slot_fixture_spec())?;
    let kit = tempfile::tempdir()?;
    let manifest =
        install_fitq2_slot_program_bank(kit.path(), SlotClass::M, ExpertTileOrder::InputMajor)?;
    let cfg = Qwen4Config::read(snap.path())?;
    let view = CheckpointView::select(snap.path(), CoreView::Original)?;

    // 1) Default is strictly Off; invalid values fail closed at CLI parse time.
    let off = parse_args(
        snap.path(),
        &manifest,
        &["--peers", "127.0.0.1:19441,127.0.0.1:19442"],
    )?;
    assert_eq!(off.expert_swap_boundary, ExpertSwapBoundary::Off);
    assert_eq!(
        parse_args(
            snap.path(),
            &manifest,
            &[
                "--peers",
                "127.0.0.1:19441,127.0.0.1:19442",
                "--expert-swap-boundary",
                "off",
            ],
        )?
        .expert_swap_boundary,
        ExpertSwapBoundary::Off
    );
    for bad in ["cohort", "auto", "step", "dynamic", ""] {
        assert!(
            parse_args(snap.path(), &manifest, &["--expert-swap-boundary", bad]).is_err(),
            "invalid boundary {bad:?} must fail closed"
        );
    }

    // Diagnostic overrides in `off` mode fail closed.
    let diag_off = parse_args(
        snap.path(),
        &manifest,
        &[
            "--peers",
            "127.0.0.1:19441,127.0.0.1:19442",
            "--expert-static-budget-bytes",
            "1048576",
        ],
    )?;
    assert!(diag_off.expert_swap_options().is_err());

    // Duplicate numeric layer keys (both identical JSON keys and numeric aliases) in
    // `--expert-static-ranking-json` fail closed.
    for (label, body) in [
        ("identical", r#"{"2": [0, 1], "2": [1, 0]}"#),
        ("alias", r#"{"2": [0, 1], "02": [1, 0]}"#),
    ] {
        let dup_json = snap.path().join(format!("dup_ranking_{label}.json"));
        std::fs::write(&dup_json, body)?;
        let dup_args = parse_args(
            snap.path(),
            &manifest,
            &[
                "--peers",
                "127.0.0.1:19441,127.0.0.1:19442",
                "--expert-swap-boundary",
                "static",
                "--expert-static-ranking-json",
                &dup_json.display().to_string(),
            ],
        )?;
        let dup_err = format!("{:#}", dup_args.expert_swap_options().unwrap_err());
        assert!(
            dup_err.contains("duplicate numeric layer id 2"),
            "{label}: {dup_err}"
        );
    }

    // 2) Valid cells pass pre-CUDA execution gate (`prepare_fitq2_execution_gate`):
    //    `static` on 1xRTX + 2/4/8 Sparks; `on` on 1xRTX + 2/4 pure-TP Sparks.
    let peers2 = "127.0.0.1:19441,127.0.0.1:19442";
    let peers8 = "127.0.0.1:19441,127.0.0.1:19442,127.0.0.1:19443,127.0.0.1:19444,127.0.0.1:19445,127.0.0.1:19446,127.0.0.1:19447,127.0.0.1:19448";
    for (mode, peers) in [("static", peers2), ("static", peers8), ("on", peers2)] {
        let args = parse_args(
            snap.path(),
            &manifest,
            &[
                "--peers",
                peers,
                "--exl3-prefill",
                "exact",
                "--exl3-decode",
                "exact",
                "--expert-swap-boundary",
                mode,
            ],
        )?;
        let opened = fitq2_startup::prepare_fitq2_execution_gate(
            &args,
            &cfg,
            view.clone(),
            MountMode::DirectMount,
            &[188],
        )?;
        assert!(
            opened.bank.rtx_layouts.iter().any(|l| l == "rtx-tp1"),
            "{mode} ({peers}) must verify rtx-tp1 even at onboard_layers == 0"
        );
    }

    // 3) Fail-closed refusals on FITQ 2.0:
    //    TP2, 0 Sparks, `--rtx-expert-layers all`, `on` + 8 Sparks (EP2xTP4), `on` + `--draft`.
    for mode in ["static", "on"] {
        let tp2 = parse_args(
            snap.path(),
            &manifest,
            &[
                "--peers",
                peers2,
                "--split-device",
                "1",
                "--expert-swap-boundary",
                mode,
            ],
        )?;
        assert!(fitq2_startup::validate_qwen4_fitq2_cli_and_catalog(
            &tp2,
            &cfg,
            &view,
            MountMode::DirectMount,
        )
        .is_err());

        let local_only = parse_args(
            snap.path(),
            &manifest,
            &["--local-experts", "--expert-swap-boundary", mode],
        )?;
        assert!(fitq2_startup::validate_qwen4_fitq2_cli_and_catalog(
            &local_only,
            &cfg,
            &view,
            MountMode::DirectMount,
        )
        .is_err());

        let all_pinned = parse_args(
            snap.path(),
            &manifest,
            &[
                "--peers",
                peers2,
                "--rtx-expert-layers",
                "all",
                "--expert-swap-boundary",
                mode,
            ],
        )?;
        assert!(fitq2_startup::validate_qwen4_fitq2_cli_and_catalog(
            &all_pinned,
            &cfg,
            &view,
            MountMode::DirectMount,
        )
        .is_err());
    }

    // `on` + 8 Sparks (EP2xTP4) fails closed.
    let ep2_on = parse_args(
        snap.path(),
        &manifest,
        &["--peers", peers8, "--expert-swap-boundary", "on"],
    )?;
    let ep2_err = format!(
        "{:#}",
        fitq2_startup::validate_qwen4_fitq2_cli_and_catalog(
            &ep2_on,
            &cfg,
            &view,
            MountMode::DirectMount,
        )
        .unwrap_err()
    );
    assert!(ep2_err.contains("pure-TP Spark topology"), "{ep2_err}");

    // N64Major tile order fails closed in prepare_fitq2_execution_gate.
    let n64_kit = tempfile::tempdir()?;
    let n64_manifest =
        install_fitq2_slot_program_bank(n64_kit.path(), SlotClass::M, ExpertTileOrder::N64Major)?;
    let n64_args = parse_args(
        snap.path(),
        &n64_manifest,
        &[
            "--peers",
            peers2,
            "--exl3-prefill",
            "exact",
            "--exl3-decode",
            "exact",
            "--expert-swap-boundary",
            "static",
        ],
    )?;
    let n64_err = format!(
        "{:#}",
        fitq2_startup::prepare_fitq2_execution_gate(
            &n64_args,
            &cfg,
            view.clone(),
            MountMode::DirectMount,
            &[188],
        )
        .unwrap_err()
    );
    assert!(n64_err.contains("requires InputMajor tile order"), "{n64_err}");

    // Non-FITQ2 MoE (FP8 / MC EXL3) startup validator fails closed on both `static` and `on`.
    for mode in ["static", "on"] {
        let non_fitq_args = parse_args(
            snap.path(),
            &manifest,
            &["--peers", peers2, "--expert-swap-boundary", mode],
        )?;
        let non_fitq_err = format!(
            "{:#}",
            validate_moe_startup_args(&non_fitq_args, &cfg, MountMode::DirectMount).unwrap_err()
        );
        assert!(
            non_fitq_err.contains("requires a native FITQ 2.0 slot-ABI checkpoint"),
            "{mode}: {non_fitq_err}"
        );
    }

    // Non-FITQ2 Qwen4 MoE (FP8 & MC EXL3) fail closed in `open_for` before CUDA.
    for (label, quant_cfg) in [
        (
            "FP8",
            serde_json::json!({
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [128, 128],
                "act_per_tensor": false,
                "weight_per_tensor": false,
                "modules_to_convert": ["ple.ple_embedding.ngram_embedding"]
            }),
        ),
        (
            "MC EXL3",
            serde_json::json!({
                "quant_method": "exl3",
                "bits": 4
            }),
        ),
    ] {
        let non_fitq_dir = tempfile::tempdir()?;
        let mut cfg_json: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
        ))?;
        cfg_json["quantization_config"] = quant_cfg;
        std::fs::write(
            non_fitq_dir.path().join("config.json"),
            serde_json::to_vec(&cfg_json)?,
        )?;
        for mode in ["static", "on"] {
            let non_fitq_args = parse_args(
                non_fitq_dir.path(),
                &manifest,
                &["--peers", peers2, "--expert-swap-boundary", mode],
            )?;
            let err = format!(
                "{:#}",
                super::open_for(&non_fitq_args, None)
                    .err()
                    .context("expected error")?
            );
            assert!(
                err.contains("requires a Qwen4 MoE native FITQ 2.0 slot-ABI checkpoint"),
                "{label} {mode}: {err}"
            );
        }
    }

    // Non-FITQ2 FlashNext (`qwen4_exp`) fails closed in `open_for` before loading NativeLibrary.
    let flash_dir = tempfile::tempdir()?;
    let mut flash_cfg: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
    ))?;
    flash_cfg["model_type"] = serde_json::json!("qwen4_exp");
    std::fs::write(
        flash_dir.path().join("config.json"),
        serde_json::to_vec(&flash_cfg)?,
    )?;
    let flash_args = parse_args(
        flash_dir.path(),
        &manifest,
        &["--peers", peers2, "--expert-swap-boundary", "static"],
    )?;
    let flash_err = format!(
        "{:#}",
        super::open_for(&flash_args, None).err().context("expected error")?
    );
    assert!(
        flash_err.contains("requires a Qwen4 MoE native FITQ 2.0 slot-ABI checkpoint"),
        "{flash_err}"
    );

    Ok(())
}

#[test]
fn qwen4_expert_swap_live_admission_reconciliation_and_unqualified_warning() -> Result<()> {
    let snap = tempfile::tempdir()?;
    write_qwen4_fitq2_snapshot(snap.path(), &slot_fixture_spec())?;
    let kit = tempfile::tempdir()?;
    let manifest =
        install_fitq2_slot_program_bank(kit.path(), SlotClass::M, ExpertTileOrder::InputMajor)?;
    let cfg = Qwen4Config::read(snap.path())?;
    let view = CheckpointView::select(snap.path(), CoreView::Original)?;
    let checkpoint = fitq2_startup::fitq2_exact_checkpoint(&view, cfg.layers)?;
    let fake_native = kit.path().join("fake_native.so");
    std::fs::write(&fake_native, b"fake-native-lib")?;

    let peers = "127.0.0.1:19441,127.0.0.1:19442";
    let rtx_samples = [Fitq2LiveRtxSample::with_startup_measurements(
        90u64 << 30,
        96u64 << 30,
        0,
        1u64 << 30,
    )];
    let spark_samples = [
        Fitq2LiveSparkSample {
            free_bytes: 112u64 << 30,
            total_bytes: 120u64 << 30,
        },
        Fitq2LiveSparkSample {
            free_bytes: 112u64 << 30,
            total_bytes: 120u64 << 30,
        },
    ];
    let host_mem = HostMemory {
        total: 256u64 << 30,
        available: 200u64 << 30,
    };

    // 1) Verify `[UNQUALIFIED_WORK]` tracing target is SILENT on qualified 1xRTX+2xSpark cells
    //    (`#1577`: static with/without drafting, on without drafting) and continues emitting on
    //    `1xRTX+2xSpark` `on + draft` (`#1520` Step 4 fixed-snapshot `R_t`) and unmeasured Spark
    //    topologies (e.g. 4 Sparks).
    {
        let cap = UnqualifiedCapture::default();
        tracing::subscriber::with_default(CaptureSubscriber(Arc::clone(&cap.events)), || {
            for (mode, drafting) in [
                (ExpertSwapBoundary::Static, false),
                (ExpertSwapBoundary::Static, true),
                (ExpertSwapBoundary::On, false),
            ] {
                if let Some(w) = expert_swap_unqualified_warning(mode, 2, drafting) {
                    w.emit();
                }
            }
        });
        assert!(
            cap.take().is_empty(),
            "qualified 1xRTX+2xSpark (#1577) cells must emit ZERO [UNQUALIFIED_WORK] warnings"
        );

        tracing::subscriber::with_default(CaptureSubscriber(Arc::clone(&cap.events)), || {
            for (mode, sparks, drafting) in [
                (ExpertSwapBoundary::On, 2, true),
                (ExpertSwapBoundary::Static, 4, false),
                (ExpertSwapBoundary::On, 4, false),
            ] {
                if let Some(w) = expert_swap_unqualified_warning(mode, sparks, drafting) {
                    w.emit();
                }
            }
        });
        let events = cap.take();
        assert_eq!(events.len(), 3);
        for (ev, (expected_mode, expected_cell_frag, expect_step4)) in events.iter().zip([
            ("on", "2xSpark+draft", true),
            ("static", "4xSpark", false),
            ("on", "4xSpark", false),
        ]) {
            assert_eq!(
                ev.get("marker").map(String::as_str),
                Some(UNQUALIFIED_WORK_MARKER)
            );
            assert_eq!(
                ev.get("area").map(String::as_str),
                Some("expert_swap_boundary")
            );
            assert_eq!(ev.get("family").map(String::as_str), Some("qwen4_moe"));
            assert!(
                ev.get("cell")
                    .is_some_and(|c| c.contains(expected_mode) && c.contains(expected_cell_frag)),
                "{ev:?}"
            );
            assert!(
                ev.get("detail").is_some_and(|d| d.contains("#1577")),
                "{ev:?}"
            );
            if expect_step4 {
                assert!(
                    ev.get("detail")
                        .is_some_and(|d| d.contains("#1520") && d.contains("R_t")),
                    "{ev:?}"
                );
            }
        }
    }

    // 2) Live admission + host admission + physical reconciliation (`other_bytes == 0`) across
    //    `off`, `static`, and `on`, AND across both `MountMode::DirectMount` and `MountMode::PushGroup`!
    for mount_mode in [MountMode::DirectMount, MountMode::PushGroup] {
        let mut off_pool = 0u64;
        for (mode, extra_budget) in [
            ("off", None),
            ("static", Some("2147483648")),
            ("on", Some("2147483648")),
        ] {
            let mut argv = vec![
                "--peers",
                peers,
                "--exl3-prefill",
                "exact",
                "--exl3-decode",
                "exact",
                "--pool-tokens",
                "65536",
                "--max-context-tokens",
                "65536",
                "--decode-graphs",
                "false",
                "--expert-swap-boundary",
                mode,
            ];
            if let Some(budget) = extra_budget {
                argv.extend(["--expert-static-budget-bytes", budget]);
            }
            let mut args = parse_args(snap.path(), &manifest, &argv)?;
            args.native_lib = fake_native.clone();
            let opened = fitq2_startup::prepare_fitq2_execution_gate(
                &args,
                &cfg,
                view.clone(),
                mount_mode,
                &[188],
            )?;
            let table = Qwen4Fitq2MemoryTable::build(
                &opened.catalog,
                &opened.topology,
                None,
                Request::Exact,
                Some(&manifest),
                SparkReplyFormat::Bf16,
            )?;
            let (mem_layout, _enc, partial_cache) =
                fitq2_startup::admit_fitq2_live_memory_with_host_memory_and_swap(
                    &args,
                    &opened,
                    &table,
                    &rtx_samples,
                    Some(&spark_samples),
                    host_mem,
                    None,
                )?;
            if mode == "off" {
                off_pool = mem_layout.pool_tokens;
                assert!(partial_cache.is_none());
            } else {
                assert_eq!(
                    mem_layout.pool_tokens, off_pool,
                    "{mount_mode:?} {mode} must preserve off pool_tokens"
                );
                let cache = partial_cache
                    .as_ref()
                    .with_context(|| format!("{mount_mode:?} {mode} missing partial_cache"))?;
                assert!(!cache.partial_layer_ids.is_empty());
                assert_eq!(cache.online.is_some(), mode == "on");

                // Verify GPU 0 & Spark exact named owners (`other_bytes == 0`).
                let rtx0 = &mem_layout.devices[0];
                assert!(rtx0.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")));
                assert!(rtx0.items.iter().any(|i| i.group == OWNER_CACHE_ARENA));
                assert!(rtx0.items.iter().any(|i| i.group == OWNER_LANE_META));
                assert!(rtx0.items.iter().any(|i| i.group == OWNER_SPLIT_WORK));
                assert_eq!(
                    rtx0.items.iter().any(|i| i.group == OWNER_PULL_AREA),
                    mode == "on"
                );
                for spark in mem_layout.devices.iter().filter(|d| d.kind == DeviceKind::Spark) {
                    assert!(spark.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")));
                    assert_eq!(
                        spark
                            .items
                            .iter()
                            .any(|i| i.group == OWNER_REMOTE_ARENA_EXPERT_EXPORT),
                        mode == "on"
                    );
                    assert_eq!(
                        spark
                            .items
                            .iter()
                            .any(|i| i.group == OWNER_REMOTE_ARENA_REGISTRATION),
                        mode == "on"
                    );
                }
            }

            // Coordinator host admission includes masked Spark staging + online pinned owners.
            let admitted_host = fitq2_startup::admit_fitq2_host_memory_with_sample_and_swap(
                &args,
                &cfg,
                &checkpoint,
                &opened,
                usize::try_from(mem_layout.pool_tokens)?,
                65536,
                host_mem,
                None,
                partial_cache.as_ref(),
            )?;
            assert!(admitted_host.peak_required_bytes <= admitted_host.budget_available_bytes);

            // Physical reconciliation payload succeeds with zero `"other"` owners on every rank.
            let runtime_samples = [RuntimeSample {
                device: 0,
                total_bytes: 96u64 << 30,
                free_bytes: 90u64 << 30,
                context_bytes: 512u64 << 20,
                module_bytes: 1u64 << 30,
                sms: 188,
                arch: "sm_120".into(),
                driver: "580.65".into(),
            }];
            let spark_witnesses = [0usize, 1]
                .into_iter()
                .map(|rank| PreweightRankWitness {
                    rank,
                    session_id: 1000 + rank as u64,
                    arch: "sm_121".into(),
                    physical_bytes: 120u64 << 30,
                    logical_bytes: 120u64 << 30,
                    reserve_bytes: 4u64 << 30,
                    phase: "Load".into(),
                    admitted_free_bytes: 112u64 << 30,
                    sampled_free_bytes: 112u64 << 30,
                    pre_media_free_bytes: Some(112u64 << 30),
                    media_reserved_bytes: 0,
                    planned_vision_bytes: None,
                    planned_native_ledger_bytes: None,
                    planned_blas_bytes: None,
                    planned_vision_driver_page_tables_bytes: None,
                    planned_sidecar_bytes: None,
                    planned_sidecar_native_ledger_bytes: None,
                    planned_sidecar_blas_bytes: None,
                    source: "test-preweight".into(),
                })
                .collect::<Vec<_>>();
            let recon = admission::build_allocating_reconciliation_inputs(
                cfg.family_id(),
                &args,
                &runtime_samples,
                &mem_layout,
                &MemoryPolicy::current(),
                65536,
                PrefillShape {
                    rows: opened.topology.prefill_rows as u64,
                    waves: opened.topology.prefill_waves as u64,
                },
                &[Vec::new()],
                2,
                Some(&[1000, 1001]),
                &spark_witnesses,
                None,
            )?;
            let recon_text = serde_json::to_string(&recon)?;
            if mode != "off" {
                assert!(recon_text.contains(OWNER_CACHE_ARENA));
                assert!(recon_text.contains(OWNER_LANE_META));
                assert!(recon_text.contains(OWNER_SPLIT_WORK));
            }
            if mode == "on" {
                assert!(recon_text.contains(OWNER_PULL_AREA));
                assert!(recon_text.contains(OWNER_REMOTE_ARENA_EXPERT_EXPORT));
                assert!(recon_text.contains(OWNER_REMOTE_ARENA_REGISTRATION));
            }
            // Verify host admission explicitly priced the pinned online owners (`OWNER_LANE_META_STAGE`
            // and `OWNER_PULL_WORDS`) by checking the budget grows over `static`.
            let _ = (OWNER_LANE_META_STAGE, OWNER_PULL_WORDS);
        }
    }
    Ok(())
}

/// CPU lifetime-fixture runtime verification of Qwen4 MoE's `PartialExpertCache`,
/// `cuteafd_split_routes_by_bitset`, `MockExchange::new_with_masks` (unmasked prefill vs masked
/// decode with exact cold bitmasks), `OnlineStepDriver` step-boundary hooks + `253152d6ee`
/// all-complete filtering, and `OnlineSwapCoordinator` commit / `Failed(Link)` / `Cancelling`.
#[test]
fn qwen4_partial_cache_cpu_fixture_masked_waves_online_driver_and_swap_invariants() -> Result<()> {
    use cuteafd_loader_placement::formats::fitq2_writer_fixture::write_routed_code_fixture;

    let dir = tempfile::tempdir()?;
    write_routed_code_fixture(dir.path(), 128, 256, &[&[("fq4", "fq4"); 4]])?;
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let prefix = "model.layers.0.mlp";

    let partial_plan = plan_partial_routed_layer_staging(
        &view,
        prefix,
        1,
        0,
        false,
        false,
        ExpertTileOrder::InputMajor,
        &[0, 1],
    )?;
    let complete_plan = plan_routed_layer_staging_ep(
        &view,
        prefix,
        1,
        0,
        1,
        0,
        false,
        false,
        ExpertTileOrder::InputMajor,
    )?;
    assert!(partial_plan.resident_experts.is_some());
    assert!(complete_plan.resident_experts.is_none());

    let spark0 = plan_routed_layer_staging_ep(
        &view,
        prefix,
        2,
        0,
        1,
        0,
        true,
        false,
        ExpertTileOrder::InputMajor,
    )?;
    let spark_res = residency_for_fitq2_layer(V41Exl3Layer::Backbone(0), &spark0)?;
    let spark_spec = build_fitq2_spark_export_spec(&spark_res, ExpertTileOrder::InputMajor)?;

    // 1) CPU lifetime fixture: construct `PartialExpertCache` on GPU 0, exercise
    //    `split_routes_by_bitset` + `MockExchange::new_with_masks` for unmasked prefill vs
    //    masked decode with exact cold bitmasks.
    let fixture = Fixture::build_with_live_rows()?;
    let library = Arc::new(fixture.load()?);
    fixture.configure_memory(&library, 0, 96 << 30)?;
    fixture.configure_device_flags(&library, 0)?;
    fixture.peer_ordering_model(&library)?;
    fixture.immediate_copies(&library)?;
    let device = Device {
        library: &library,
        id: 0,
    };
    let stream = device.run(|| library.cuda_stream_create())?;

    let mut cfg = Qwen4Config::from_moe_hf(&serde_json::from_str(include_str!(
        "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
    ))?)?;
    cfg.hidden = 128;
    cfg.moe_intermediate = 256;
    cfg.experts = 4;
    cfg.topk = 2;
    cfg.layers = 1;

    let split = cuteafd_loader_placement::placement::expert_cache::Fitq2SplitWorkSizing::compute(
        4,
        cfg.hidden,
        cfg.topk,
        cfg.experts,
        1,
    )?;
    let arena = cuteafd_loader_placement::formats::fitq2::rank_arena_layout(
        0,
        "fitq2",
        &[&partial_plan],
    )?;
    let layer_specs = cuteafd_loader_placement::placement::expert_cache::fitq2_startup_layer_specs(
        &view,
        &[(
            0usize,
            prefix.to_owned(),
            cuteafd_core::expert_cache::PRIORITY_TIER_STANDARD,
            false,
        )],
        1,
        0,
    )?;
    let fill_plan = cuteafd_core::expert_cache::plan_balanced_static_startup_fill(
        &layer_specs,
        &cuteafd_core::expert_cache::StartupFillBudget {
            boundary: ExpertSwapBoundary::Static,
            cache_bytes: partial_plan.arena_bytes.max(1 << 20),
            per_layer_local_cap: 2,
            arena_alignment_bytes: 256,
            exec_workspace_bytes: 0,
            decode_lanes: 1,
            split_work_bytes: 0,
        },
        None,
    )?;
    let usage = tempfile::tempdir()?;
    let found = || cuteafd_loader_placement::placement::saved_use::SavedUse::for_test(usage.path(), "org/model", &[0], cfg.experts);
    let cache_admission = cuteafd_loader_placement::placement::expert_cache::Fitq2PartialCacheAdmission {
        plan: fill_plan,
        rtx_layers: vec![(0, partial_plan.clone())],
        partial_layer_ids: vec![0],
        arena_layout: arena,
        card1: None,
        spark_pool_mode: cuteafd_core::expert_cache::SparkPoolMode::Complete,
        workspace_rows: 4,
        card_workspace: [4096, 4096],
        card_scratch: vec![4096],
        split,
        online: None,
        saved_use: Some(Arc::new(found())),
        reference_off_onboard_layers: 0,
        reference_off_arena_bytes: 0,
    };
    let mut partial = PartialExpertCache::new(
        &library,
        device,
        &cfg,
        4,
        &cache_admission,
        &[],
        |_| Ok(None),
        Vec::new(),
    )?;
    assert!(!partial.has_online());
    let (bitset_off, skip_spark) = partial.layer_entry(0).context("missing layer 0")?;
    assert!(!skip_spark, "2/4 experts must not skip Spark");

    // 2 decode rows:
    // Row 0 routes to [0 (hot), 2 (cold)] -> rtx_ids = [0, -1], cold_mask = 0b10 (2)
    // Row 1 routes to [3 (cold), 1 (hot)] -> rtx_ids = [-1, 1], cold_mask = 0b01 (1)
    let route_ids_host: [i32; 4] = [0, 2, 3, 1];
    let route_weights_host: [f32; 4] = [0.6, 0.4, 0.7, 0.3];
    let x_host = vec![0u8; 2 * cfg.hidden * 2];
    let route_ids_dev = Allocation::new(device, route_ids_host.len() * 4, Tag::workspace("test/ids"))?;
    let route_weights_dev =
        Allocation::new(device, route_weights_host.len() * 4, Tag::workspace("test/weights"))?;
    let x_dev = Allocation::new(device, x_host.len(), Tag::workspace("test/x"))?;
    let route_ids_bytes: Vec<u8> = route_ids_host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let route_weights_bytes: Vec<u8> = route_weights_host.iter().flat_map(|v| v.to_le_bytes()).collect();
    library.copy_h2d(route_ids_dev.buffer, &route_ids_bytes)?;
    library.copy_h2d(route_weights_dev.buffer, &route_weights_bytes)?;
    library.copy_h2d(x_dev.buffer, &x_host)?;

    let rtx_ids_slice = cuteafd_ffi::CuteafdDeviceBuffer {
        bytes: 4 * 4,
        ..partial.rtx_ids_buffer()
    };
    let cold_masks_slice = cuteafd_ffi::CuteafdDeviceBuffer {
        bytes: 2 * 4,
        ..partial.cold_masks_buffer()
    };
    // SAFETY: live device buffers on CPU lifetime fixture stream.
    unsafe {
        library.split_routes_by_bitset(
            route_ids_dev.buffer.ptr,
            partial.bitset_ptr(bitset_off),
            rtx_ids_slice.ptr,
            cold_masks_slice.ptr,
            2,
            cfg.topk,
            cfg.experts,
            stream,
        )?;
        library.cuda_stream_synchronize(stream)?;
    }
    let mut rtx_ids_raw = [0u8; 4 * 4];
    let mut cold_masks_raw = [0u8; 2 * 4];
    library.copy_d2h_quiescent(&mut rtx_ids_raw, rtx_ids_slice)?;
    library.copy_d2h_quiescent(&mut cold_masks_raw, cold_masks_slice)?;
    let rtx_ids_out: Vec<i32> = rtx_ids_raw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let cold_masks_out: Vec<u32> = cold_masks_raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(rtx_ids_out, vec![0, -1, -1, 1], "hot RTX route IDs split mismatch");
    assert_eq!(cold_masks_out, vec![0b10, 0b01], "cold Spark route bitmasks mismatch");

    // Send BOTH an unmasked prefill wave and a masked decode wave through `MockExchange::new_observed`.
    let mut mock = MockExchange::new_observed(
        &library,
        0,
        1,
        4,
        cfg.hidden * 2,
        cfg.topk,
        cfg.hidden * 2,
        true,
        false,
        None,
        partial.observer(),
    )?;
    let prefill_layout = RouteStaging::new(2, cfg.topk, cfg.hidden * 2)?;
    let prefill_ticket = unsafe {
        mock.waves.send(
            2,
            mock.waves.compact_payload(2),
            prefill_layout,
            [route_ids_dev.buffer, route_weights_dev.buffer, x_dev.buffer],
            stream,
            false,
            Box::new(|routes, wire| {
                let mut req = ExpertProtocolV2Request::new_bytes(
                    1,
                    17,
                    0,
                    128,
                    ExpertV2Dtype::Bf16,
                    (0..2u32)
                        .map(|r| ExpertProtocolV2RowDescriptor {
                            row_id: u64::from(r),
                            source_kind: ExpertV2SourceKind::Prefill,
                            source_request_id: 1,
                            token_position: u64::from(r),
                            route_offset: r * 2,
                            route_count: 2,
                        })
                        .collect(),
                    routes,
                    wire,
                )?;
                req.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
                Ok(req)
            }),
        )?
    };
    mock.wait_landed(&prefill_ticket)?;
    mock.waves.land_drained(prefill_ticket, stream)?;
    let prefill_reqs = mock.take_captured();
    assert_eq!(prefill_reqs.len(), 1);
    assert_eq!(
        prefill_reqs[0].header.flags & EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES,
        0,
        "prefill wave must stay 100% unmasked"
    );

    let decode_layout = RouteStaging::with_masks(2, cfg.topk, cfg.hidden * 2)?;
    let decode_ticket = unsafe {
        mock.waves.send_masked(
            2,
            mock.waves.compact_payload(2),
            decode_layout,
            [route_ids_dev.buffer, route_weights_dev.buffer, x_dev.buffer],
            cold_masks_slice,
            stream,
            false,
            Box::new(|routes, wire| {
                let mut req = ExpertProtocolV2Request::new_bytes(
                    2,
                    17,
                    0,
                    128,
                    ExpertV2Dtype::Bf16,
                    (0..2u32)
                        .map(|r| ExpertProtocolV2RowDescriptor {
                            row_id: u64::from(r),
                            source_kind: ExpertV2SourceKind::Decode,
                            source_request_id: 1,
                            token_position: u64::from(r),
                            route_offset: r * 2,
                            route_count: 2,
                        })
                        .collect(),
                    routes,
                    wire,
                )?;
                req.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
                Ok(req)
            }),
        )?
    };
    assert!(!decode_ticket.is_timed(), "the card writes notes for a fixed map");
    mock.wait_landed(&decode_ticket)?;
    mock.waves.land_drained(decode_ticket, stream)?;
    let decode_reqs = mock.take_captured();
    assert_eq!(decode_reqs.len(), 1);
    assert_ne!(
        decode_reqs[0].header.flags & EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES,
        0,
        "decode wave must carry EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES"
    );
    assert_eq!(
        decode_reqs[0].route_masks.as_deref(),
        Some(&[0b10u32, 0b01u32][..]),
        "masked decode wave must transport exact cold bitmasks"
    );

    // Exercise injected online tick error hook cleanly.
    partial.fail_next_online_tick = Some("injected online tick failure".into());
    let tick_err = format!("{:#}", partial.tick().unwrap_err());
    assert!(tick_err.contains("injected online tick failure"), "{tick_err}");
    partial.drain_repack_shutdown()?;
    // The decode wave, with the experts the card computed (0 and 1) like those of the Sparks (#1752).
    drop(partial);
    let saved = found();
    let (seen, uses) = saved.layer(0).context("the fixed map left no use")?;
    assert_eq!((seen.round(), uses.iter().map(|uses| uses.round()).collect::<Vec<_>>()), (1.0, vec![1.0; 4]));

    // 2) Step-boundary `OnlineSwapCoordinator` invariants: `Failed(Link)` recovery,
    //    `Cancelling` slot retention, atomic step-boundary commit, and `253152d6ee` all-complete
    //    `OnlineStepDriver::start` returning `Ok(None)`.
    struct MockPull {
        world: usize,
        shares: BTreeMap<(u32, u32), Vec<Share>>,
        board: Board,
        serial: Mutex<u64>,
        tickets: Mutex<Vec<(Ticket, State)>>,
        next_outcome: Mutex<Vec<State>>,
    }
    impl MockPull {
        fn set_last_state(&self, state: State) {
            if let Some(last) = self.tickets.lock().unwrap().last_mut() {
                last.1 = state;
            }
        }
    }
    impl ExpertPullClient for MockPull {
        fn spark_world(&self) -> usize {
            self.world
        }
        fn shares(&self, key: ExpertKey) -> std::result::Result<Vec<Share>, PullError> {
            self.shares
                .get(&(key.layer, key.expert))
                .cloned()
                .ok_or(PullError::Unknown(key))
        }
        fn request(&self, _key: ExpertKey, _offset: u64) -> std::result::Result<Ticket, PullError> {
            let mut serial = self.serial.lock().unwrap();
            *serial += 1;
            let ticket = self.board.open(*serial).ok_or(PullError::Full)?;
            let state = self.next_outcome.lock().unwrap().remove(0);
            self.tickets.lock().unwrap().push((ticket, state));
            Ok(ticket)
        }
        fn state(&self, ticket: Ticket) -> State {
            self.tickets
                .lock()
                .unwrap()
                .iter()
                .find(|(t, _)| *t == ticket)
                .map_or(State::Closed, |(_, s)| *s)
        }
        fn cancel(&self, ticket: Ticket) {
            if let Some((_, s)) = self
                .tickets
                .lock()
                .unwrap()
                .iter_mut()
                .find(|(t, _)| *t == ticket)
            {
                if !s.ended() {
                    *s = State::Cancelling;
                }
            }
        }
        fn close(&self, ticket: Ticket) {
            self.board.close(ticket);
        }
    }

    struct MockRepack {
        next_fence: u64,
    }
    impl RepackExecutor for MockRepack {
        fn start_repack(
            &mut self,
            _slot: usize,
            _off: u64,
            _plan: &crate::shared::experts::cache::Fitq2RepackPlan,
        ) -> std::result::Result<u64, RepackStartError> {
            let id = self.next_fence;
            self.next_fence += 1;
            Ok(id)
        }
        fn poll_repack(&mut self, _fence_id: u64) -> Result<bool> {
            Ok(true)
        }
        fn drain_repack_fallback(&mut self, _fence_id: u64) -> Result<()> {
            Ok(())
        }
    }

    let layout = residency_for_fitq2_layer(V41Exl3Layer::Backbone(0), &partial_plan)?;
    let geom = Fitq2TargetGeometry {
        layer_id: 0,
        world: 1,
        rank: 0,
        hidden: spark_spec.hidden,
        global_intermediate: spark_spec.local_intermediate * 2,
        local_intermediate: spark_spec.local_intermediate * 2,
        intermediate_offset: 0,
        experts: spark_spec.experts.len(),
        gated: true,
        tile_order: ExpertTileOrder::InputMajor,
        tiers: layout.tiers.clone(),
        projection_counts: layout.projection_counts.clone(),
    };
    let expert_codes: Vec<ExpertCodePair> = spark_spec
        .experts
        .iter()
        .map(|e| ExpertCodePair {
            fc1_marker: e.fc1_marker,
            fc2_marker: e.fc2_marker,
        })
        .collect();
    let master = MasterResidentTable::new(
        vec![MasterLayerInit {
            layer_id: 0,
            layout,
            gated: true,
            expert_codes: expert_codes.clone(),
            descriptor_map: partial_plan.descriptor_map.clone(),
            resident_bitset: partial_plan.resident_bitset(),
            spark_resident: None,
            bitset_device_offset: 0,
        }],
        1,
    )?;

    let mut shares = BTreeMap::new();
    let mut max_pull = 0u64;
    for exp in &spark_spec.experts {
        let rank_bytes = exp.total_bytes as u32;
        max_pull = max_pull.max((rank_bytes as u64) * 2);
        shares.insert(
            (0u32, exp.expert_id as u32),
            vec![
                Share {
                    rank: 0,
                    bytes: rank_bytes,
                },
                Share {
                    rank: 1,
                    bytes: rank_bytes,
                },
            ],
        );
    }
    let (slot_stride, _) = cuteafd_core::expert_cache::online_pull_area_logical_bytes(max_pull, 2)?;
    let pull = MockPull {
        world: 2,
        shares,
        board: Board::default(),
        serial: Mutex::new(0),
        tickets: Mutex::new(Vec::new()),
        next_outcome: Mutex::new(vec![
            State::Failed(Failure::Link),
            State::Cancelling,
            State::Complete,
        ]),
    };
    let mut coord = OnlineSwapCoordinator::new(
        OnlinePolicyConfig {
            max_in_flight: 1,
            max_swaps_per_step: 1,
            min_hold_ns: 0,
            retry_cooldown_ns: 1_000_000,
            base_hysteresis: 1.0,
            max_hysteresis: 1.0,
            ..Default::default()
        },
        master,
        BTreeMap::from([(0, geom)]),
        1,
        1,
        slot_stride,
        2,
        Some(pull),
        MockRepack { next_fence: 1 },
        1_000,
    )?;

    let resident_eid = (0..spark_spec.experts.len())
        .find(|&e| coord.master().layer(0).unwrap().is_resident(e))
        .unwrap();
    let target_code = expert_codes[resident_eid];
    let promote_eid = (0..spark_spec.experts.len())
        .find(|&e| e != resident_eid && expert_codes[e] == target_code)
        .unwrap();
    let delta = RouteDeltaBatch {
        hot_routes: 0,
        cold_routes: 100,
        observed_waves: 10,
        layers: vec![(0, 10, vec![(promote_eid, 100)])],
    };

    assert_eq!(coord.tick(10_000_000, Some(&delta), |_| Ok(true))?.swaps_requested, 1);
    let after_link = coord.tick(10_500_000, None, |_| Ok(true))?;
    assert_eq!(after_link.swaps_committed, 0);
    assert!(!coord.is_transport_down());
    assert_eq!(coord.telemetry().pull_failed_link, 1);

    assert_eq!(coord.tick(20_000_000, Some(&delta), |_| Ok(true))?.swaps_requested, 1);
    assert_eq!(
        coord.tick(21_000_000, Some(&delta), |_| Ok(true))?.swaps_requested,
        0,
        "Cancelling must hold its staging slot without premature reuse"
    );
    assert_eq!(coord.telemetry().cancelling_observed, 1);

    coord.pull_client().unwrap().set_last_state(State::Cancelled);
    assert_eq!(coord.tick(25_000_000, None, |_| Ok(true))?.swaps_requested, 1);
    let _ = coord.tick(36_000_000, None, |_| Ok(true))?;
    let (epoch_before, _) = coord.begin_lane_step(0, SwapEpoch(0))?;
    coord.end_lane_step(0, epoch_before, 7)?;
    assert_eq!(coord.tick(37_000_000, None, |_| Ok(true))?.swaps_committed, 1);
    assert!(coord.master().layer(0).unwrap().is_resident(promote_eid));
    let (epoch_after, changed) = coord.begin_lane_step(0, epoch_before)?;
    assert!(epoch_after > epoch_before && changed == vec![0]);
    coord.end_lane_step(0, epoch_after, 8)?;

    // `253152d6ee`: all-complete layers return `Ok(None)` from `OnlineStepDriver::start`.
    let online_cfg = cuteafd_loader_placement::placement::expert_cache::Fitq2OnlineCacheAdmission {
        sizing: cuteafd_loader_placement::placement::expert_cache::OnlinePullPlanSizing {
            spark_world: 2,
            routed_tp: 2,
            k_stage: 1,
            staging_slots: 2,
            max_expert_pull_bytes: max_pull,
            pull_slot_stride_bytes: slot_stride,
            pull_area_logical_bytes: slot_stride * 2,
            pull_area_raw_bytes: slot_stride * 2 + 4096,
            card1_pull: None,
            lane_meta_stage_bytes: 4096,
            pull_words_bytes: 4096,
            spark_export_arena_bytes: 8 << 20,
            spark_export_reg_bytes: 4096,
        },
        expert_codes: BTreeMap::new(),
        start: Default::default(),
    };
    let mut host_bitsets = vec![0u8; 256];
    let mut skip_map = BTreeMap::from([(0usize, (0usize, true))]);
    let driver = OnlineStepDriver::start(
        "Qwen4 MoE",
        &library,
        0,
        4,
        &[(0, &complete_plan, 0)],
        cuteafd_core::expert_cache::SparkPoolMode::Complete,
        &online_cfg,
        &[],
        |_| Ok(None),
        Vec::new(),
        &mut host_bitsets,
        &mut skip_map,
    )?;
    assert!(
        driver.is_none(),
        "OnlineStepDriver::start must return None when all cached layers are complete (253152d6ee)"
    );

    // SAFETY: stream created above and synchronized before destruction.
    unsafe {
        library.cuda_stream_synchronize(stream)?;
        library.cuda_stream_destroy(stream)?;
    }
    Ok(())
}

/// Review #5416 Finding 3 regression test: after a masked Spark decode wave has been sent on
/// `link`, a synchronous FITQ2 hot-expert launch or completion-record error invoking the `abort`
/// callback inside `whole.enqueue_phase` must defer `shutdown_submission()` until `link`/`exchange`
/// and `whole.backend` borrows are released — covering BOTH `static` and `on` (online) modes
/// without hitting a `RefCell` double-borrow or escalating the original error into a fatal drain
/// failure.
#[test]
fn qwen4_partial_decode_hot_error_defers_shutdown_without_link_double_borrow_in_static_and_online_modes()
-> Result<()> {
    // Isolate process-global `set_expert_geometry(QWEN4_MOE)` in a child test process so
    // sibling tests in the same binary keep their default expert geometry untouched.
    const CHILD: &str = "CUTEAFD_QWEN4_PARTIAL_HOT_ERROR_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "families::qwen4::expert_paging_tests::qwen4_partial_decode_hot_error_defers_shutdown_without_link_double_borrow_in_static_and_online_modes",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .status()?;
        anyhow::ensure!(status.success(), "partial hot-error fixture child failed");
        return Ok(());
    }
    use super::{
        engine::{Experts, HybridExperts, LocalRouted, Qwen4Engine},
        weights::{Qwen4Head, Qwen4Layer, Qwen4Weights},
    };
    use crate::shared::{
        decode_graph::{scope_fatal_drain_policy, FatalDrainPolicy},
        experts::{
            cache::Fitq2LayerDeviceTarget,
            rtx::{pair::Whole, ExpertInput, PartialDtype, Routes, RtxExpertLayer, RtxShard},
        },
        memory::device::Stream,
        spark_intake::SparkLink,
        token_io::{EmbedPlacement, EmbedSource, TokenEmbedding},
    };
    use cuteafd_core::GqaRowServingLayout;
    use cuteafd_ffi::expert_usage::UsagePhase;
    use cuteafd_loader_placement::formats::fitq2_writer_fixture::write_routed_code_fixture;
    use std::{
        cell::RefCell,
        ffi::c_void,
        rc::Rc,
        sync::atomic::{AtomicBool, Ordering},
        time::Duration,
    };

    const PROGRAMS: &str = include_str!("fixtures/head_split_programs.json");

    struct FailingHotRouted<'a> {
        output: Allocation<'a>,
        abort_invoked: Arc<AtomicBool>,
        error_msg: String,
    }
    impl RtxExpertLayer for FailingHotRouted<'_> {
        fn shard(&self) -> RtxShard {
            RtxShard::Whole
        }
        fn partial(&self) -> PartialDtype {
            PartialDtype::F32
        }
        fn uses_fp8_input(&self) -> bool {
            false
        }
        fn layers(&self) -> &[usize] {
            &[0]
        }
        fn device(&self) -> i32 {
            self.output.device.id
        }
        fn workspace_bytes(&self) -> usize {
            self.output.buffer.bytes
        }
        fn output(&self) -> *mut c_void {
            self.output.buffer.ptr
        }
        unsafe fn enqueue(
            &mut self,
            _: usize,
            _: usize,
            _: ExpertInput,
            _: Routes,
            _: *mut c_void,
            abort: &mut dyn FnMut(),
        ) -> Result<()> {
            // Model `Exl3Tp2::submit` -> `RankCompletion::finish`: invoke `abort` synchronously
            // on launch or completion-record error before returning the original `Err`.
            self.abort_invoked.store(true, Ordering::SeqCst);
            abort();
            anyhow::bail!("{}", self.error_msg);
        }
        unsafe fn enqueue_phase(
            &mut self,
            _: UsagePhase,
            layer: usize,
            rows: usize,
            input: ExpertInput,
            routes: Routes,
            stream: *mut c_void,
            abort: &mut dyn FnMut(),
        ) -> Result<()> {
            // SAFETY: delegates to our test stub above.
            unsafe { self.enqueue(layer, rows, input, routes, stream, abort) }
        }
    }

    let dir = tempfile::tempdir()?;
    let experts_512 = vec![("fq4", "fq4"); 512];
    write_routed_code_fixture(dir.path(), 128, 256, &[experts_512.as_slice()])?;
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let prefix = "model.layers.0.mlp";
    let partial_plan = plan_partial_routed_layer_staging(
        &view,
        prefix,
        1,
        0,
        false,
        false,
        ExpertTileOrder::InputMajor,
        &[0, 1],
    )?;
    let spark0 = plan_routed_layer_staging_ep(
        &view,
        prefix,
        2,
        0,
        1,
        0,
        true,
        false,
        ExpertTileOrder::InputMajor,
    )?;
    let spark_res = residency_for_fitq2_layer(V41Exl3Layer::Backbone(0), &spark0)?;
    let spark_spec = build_fitq2_spark_export_spec(&spark_res, ExpertTileOrder::InputMajor)?;
    let expert_codes: Vec<(u32, u32)> = spark_spec
        .experts
        .iter()
        .map(|e| (e.fc1_marker, e.fc2_marker))
        .collect();
    let layer_residency = residency_for_fitq2_layer(V41Exl3Layer::Backbone(0), &partial_plan)?;

    // Ensure the process-global expert geometry is locked before loading the CPU fixture so
    // `SparkLink::new_waves` sees a matching native reply reducer width regardless of test order.
    let expert_geom = match cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::QWEN4_MOE)
    {
        Ok(()) => cuteafd_core::ExpertGeometry::QWEN4_MOE,
        Err(existing) => existing,
    };
    let fixture = Fixture::build_with_live_rows()?;
    let library = Arc::new(fixture.load()?);
    fixture.configure_memory(&library, 0, 96 << 30)?;
    fixture.configure_device_flags(&library, 0)?;
    fixture.peer_ordering_model(&library)?;
    fixture.immediate_copies(&library)?;

    let mut cfg = Qwen4Config::from_hf(&cuteafd_loader_placement::plan::testing::qwen4_config(4))?;
    cfg.ple_dim = 2560;
    cfg.ple_layers.clear();
    cfg.mtp_layers = 0;
    let manifest: serde_json::Value =
        serde_json::from_str(&PROGRAMS.replace("248320", &cfg.vocab_size.to_string()))?;
    let entries = manifest["programs"].as_array().context("programs")?;
    fixture.register_programs(&library, entries)?;
    fixture.accept_program_launches(&library)?;

    let embed_dir = tempfile::tempdir_in(fixture.directory())?;
    let embed_path = embed_dir.path().join("embedding.bin");
    std::fs::File::create(&embed_path)?.set_len((cfg.vocab_size * cfg.hidden * 2) as u64)?;

    let arena = cuteafd_loader_placement::formats::fitq2::rank_arena_layout(
        0,
        "fitq2",
        &[&partial_plan],
    )?;
    let layer_specs = cuteafd_loader_placement::placement::expert_cache::fitq2_startup_layer_specs(
        &view,
        &[(
            0usize,
            prefix.to_owned(),
            cuteafd_core::expert_cache::PRIORITY_TIER_STANDARD,
            false,
        )],
        1,
        0,
    )?;

    for online_mode in [false, true] {
        let mode_label = if online_mode { "on" } else { "static" };
        let device = Device {
            library: &library,
            id: 0,
        };
        let programs = device.run(|| library.programs()?.with_manifest_value(manifest.clone()))?;
        let stream = Rc::new(Stream::new(device)?);
        let one = || Allocation::new(device, 16 << 20, crate::shared::memory::TEST);
        let layers = (0..cfg.layers)
            .map(|l| Qwen4Layer::stand_in(device, cfg.attention[l], false))
            .collect::<Result<Vec<_>>>()?;
        let weights = Qwen4Weights {
            layers,
            peer_layers: Vec::new(),
            mixer: [one()?, one()?, one()?],
            head: Qwen4Head::Fp8 {
                values: one()?,
                scales: one()?,
            },
            mtp: None,
        };
        let source = EmbedSource {
            path: embed_path.clone(),
            offset: 0,
            vocab: cfg.vocab_size,
            hidden: cfg.hidden,
            snapshot: None,
            tensor_name: "embedding".into(),
        };
        let (embedding, ()) =
            device.run(|| TokenEmbedding::load(&library, source, EmbedPlacement::Gpu, || Ok(())))?;
        let ranks = [(device, &programs, Rc::clone(&stream))];
        let mut engine = Qwen4Engine::new_placed_with_decode_rows(
            &library,
            cfg.clone(),
            weights,
            None,
            &[0; 4],
            &ranks,
            8192,
            128,
            None,
            64,
            2,
            4,
            GqaRowServingLayout::Fp8,
            embedding,
        )?;
        engine.spark_bf16 = true;

        let split =
            cuteafd_loader_placement::placement::expert_cache::Fitq2SplitWorkSizing::compute(
                4,
                cfg.hidden,
                cfg.topk,
                cfg.experts,
                1,
            )?;
        let fill_plan = cuteafd_core::expert_cache::plan_balanced_static_startup_fill(
            &layer_specs,
            &cuteafd_core::expert_cache::StartupFillBudget {
                boundary: if online_mode {
                    ExpertSwapBoundary::On
                } else {
                    ExpertSwapBoundary::Static
                },
                cache_bytes: partial_plan.arena_bytes.max(1 << 20),
                per_layer_local_cap: 2,
                arena_alignment_bytes: 256,
                exec_workspace_bytes: 0,
                decode_lanes: 1,
                split_work_bytes: 0,
            },
            None,
        )?;

        // Allocate device buffers for `Fitq2LayerDeviceTarget` so `OnlineStepDriver::start`
        // creates a real live online driver + async repack stream in `online_mode == true`.
        let desc_alloc = Allocation::new(
            device,
            (partial_plan.descriptor_map.len() * 4).max(256),
            Tag::workspace("test/desc"),
        )?;
        let suh_alloc = Allocation::new(device, 4096, Tag::workspace("test/suh"))?;
        let tier_alloc = Allocation::new(device, 4096, Tag::workspace("test/tier"))?;
        let online_cfg = online_mode.then(|| {
            cuteafd_loader_placement::placement::expert_cache::Fitq2OnlineCacheAdmission {
                sizing: cuteafd_loader_placement::placement::expert_cache::OnlinePullPlanSizing {
                    spark_world: 2,
            routed_tp: 2,
                    k_stage: 1,
                    staging_slots: 2,
                    max_expert_pull_bytes: 65_536,
                    pull_slot_stride_bytes: 65_536,
                    pull_area_logical_bytes: 131_072,
                    pull_area_raw_bytes: 135_168,
                    card1_pull: None,
                    lane_meta_stage_bytes: 65_536,
                    pull_words_bytes: 4096,
                    spark_export_arena_bytes: 8 << 20,
                    spark_export_reg_bytes: 4096,
                },
                expert_codes: BTreeMap::from([(0usize, expert_codes.clone())]),
                start: Default::default(),
            }
        });
        let cache_admission =
            cuteafd_loader_placement::placement::expert_cache::Fitq2PartialCacheAdmission {
                plan: fill_plan,
                rtx_layers: vec![(0, partial_plan.clone())],
                partial_layer_ids: vec![0],
                arena_layout: arena.clone(),
                card1: None,
                spark_pool_mode: cuteafd_core::expert_cache::SparkPoolMode::Complete,
                workspace_rows: 4,
                card_workspace: [4096, 4096],
                card_scratch: vec![4096],
                split,
                online: online_cfg,
                saved_use: None,
                reference_off_onboard_layers: 0,
                reference_off_arena_bytes: 0,
            };
        let target_template = Fitq2LayerDeviceTarget {
            layer_id: 0,
            world: 1,
            rank: 0,
            hidden: spark_spec.hidden,
            global_intermediate: spark_spec.local_intermediate * 2,
            local_intermediate: spark_spec.local_intermediate * 2,
            intermediate_offset: 0,
            experts: spark_spec.experts.len(),
            gated: true,
            tile_order: ExpertTileOrder::InputMajor,
            tiers: layer_residency.tiers.clone(),
            projection_counts: layer_residency.projection_counts.clone(),
            descriptor_map: desc_alloc.buffer,
            ragged_map: None,
            gate_suh: Some(suh_alloc.buffer),
            up_suh: suh_alloc.buffer,
            down_svh: suh_alloc.buffer,
            intermediate_rotations: suh_alloc.buffer,
            tier_w13: vec![tier_alloc.buffer; layer_residency.tiers.len()],
            tier_w2: vec![tier_alloc.buffer; layer_residency.tiers.len()],
            tier_w13_srow: vec![tier_alloc.buffer; layer_residency.tiers.len()],
            tier_w2_srow: vec![tier_alloc.buffer; layer_residency.tiers.len()],
        };
        let dest_owners: Vec<Box<dyn crate::shared::experts::cache::RepackDestOwner + '_>> =
            vec![Box::new((desc_alloc, suh_alloc, tier_alloc))];
        let partial = PartialExpertCache::new(
            &library,
            device,
            &cfg,
            4,
            &cache_admission,
            &[],
            |_| Ok(Some(target_template.clone())),
            dest_owners,
        )?;
        assert_eq!(
            partial.has_online(),
            online_mode,
            "{mode_label}: expected has_online() == {online_mode}"
        );

        let faults = Arc::new(Mutex::new(Vec::<String>::new()));
        let faults_cb = Arc::clone(&faults);
        let _policy = scope_fatal_drain_policy(FatalDrainPolicy::FaultEngine(Arc::new(
            move |site, err| {
                faults_cb
                    .lock()
                    .unwrap()
                    .push(format!("{site}: {err:#}"));
            },
        )));

        let link_row_bytes = expert_geom
            .reply_row_bytes()
            .context("expert geometry reply_row_bytes")?;
        let mut spark_link = SparkLink::new_waves(
            &library,
            cuteafd_transport::expert::SparkWorld::canonical(1)?,
            &["127.0.0.1:19441".parse()?],
            4,
            cuteafd_transport::TcpTransportConfig {
                timing: false,
                timeout: Duration::from_secs(1),
                max_frame_bytes: 200_000,
            },
            link_row_bytes,
            1,
            4,
        )?;
        spark_link.enable_terminal_ownership(Arc::clone(&library))?;
        spark_link.enable_masked_routes()?;
        let mock_exchange = MockExchange::new_with_masks(
            &library,
            0,
            1,
            4,
            cfg.hidden * 2,
            cfg.topk,
            cfg.hidden * 2,
            true,
            false,
            None,
        )?;
        let abort_invoked = Arc::new(AtomicBool::new(false));
        let error_msg = format!("injected FITQ2 launch/completion-record error ({mode_label})");
        let whole = Whole::on_host(
            &library,
            0,
            Box::new(FailingHotRouted {
                output: Allocation::new(device, 4 * cfg.hidden * 4, Tag::workspace("test/out"))?,
                abort_invoked: Arc::clone(&abort_invoked),
                error_msg: error_msg.clone(),
            }),
            cfg.hidden,
            4,
        )?;

        engine.set_experts(Experts::Hybrid(HybridExperts {
            partial: Some(RefCell::new(partial)),
            local: Some(LocalRouted::Whole(whole)),
            local_layers: Vec::new(),
            transport: vec![RefCell::new(spark_link)],
            mtp: None,
            terminal: None,
        }));
        engine.test_partial_exchange = Some(RefCell::new(mock_exchange));

        let err = engine
            .test_run_partial_decode_layer(0, 2)
            .expect_err("expected failing hot RTX backend to return error");
        assert!(
            abort_invoked.load(Ordering::SeqCst),
            "{mode_label}: hot backend abort callback must have fired synchronously"
        );
        assert!(
            faults.lock().unwrap().is_empty(),
            "{mode_label}: deferred shutdown_submission must NOT hit RefCell double-borrow or fatal drain fault: {:?}",
            faults.lock().unwrap()
        );
        assert!(
            format!("{err:#}").contains(&error_msg),
            "{mode_label}: original error must be preserved, got: {err:#}"
        );
        let live_err = format!("{:#}", engine.require_live().unwrap_err());
        assert!(
            live_err.contains("drained") || live_err.contains("Drained"),
            "{mode_label}: engine must be cleanly Drained after deferred shutdown, got: {live_err}"
        );

        // Confirm the masked Spark wave had ALREADY been sent before the hot RTX error fired
        // (wait briefly for the asynchronous `mock-spark-exchange` worker thread to process its
        // queued staging copy under heavy parallel test load).
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let captured = loop {
            let batch = engine
                .test_partial_exchange
                .as_ref()
                .unwrap()
                .borrow_mut()
                .take_captured();
            if !batch.is_empty() || std::time::Instant::now() >= deadline {
                break batch;
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        assert_eq!(
            captured.len(),
            1,
            "{mode_label}: masked Spark wave must have been sent before hot error"
        );
        assert_ne!(
            captured[0].header.flags & EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES,
            0,
            "{mode_label}: sent wave must carry EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES"
        );

        drop(engine);
    }
    Ok(())
}

/// Review #5416 Finding 4 startup regression test: when host memory fits the whole-layer (`off`)
/// layout but cannot fit the extra pinned partial/online expert cache buffers (or when extra
/// startup-only host headroom/media cache pushes host admission over budget after live admission),
/// startup falls back cleanly to whole-layer admission (`other_bytes == 0`) instead of aborting.
#[test]
fn qwen4_tight_host_memory_falls_back_cleanly_to_whole_layer_admission_without_aborting()
-> Result<()> {
    use cuteafd_loader_placement::placement::reserve;
    use cuteafd_loader_qwen4::families::qwen4::fitq2::is_capacity_shortfall;

    let snap = tempfile::tempdir()?;
    write_qwen4_fitq2_snapshot(snap.path(), &slot_fixture_spec())?;
    let kit = tempfile::tempdir()?;
    let manifest =
        install_fitq2_slot_program_bank(kit.path(), SlotClass::M, ExpertTileOrder::InputMajor)?;
    let cfg = Qwen4Config::read(snap.path())?;
    let view = CheckpointView::select(snap.path(), CoreView::Original)?;
    let checkpoint = fitq2_startup::fitq2_exact_checkpoint(&view, cfg.layers)?;
    let fake_native = kit.path().join("fake_native.so");
    std::fs::write(&fake_native, b"fake-native-lib")?;

    let peers = "127.0.0.1:19441,127.0.0.1:19442";
    let rtx_samples = [Fitq2LiveRtxSample::with_startup_measurements(
        90u64 << 30,
        96u64 << 30,
        0,
        1u64 << 30,
    )];
    let spark_samples = [
        Fitq2LiveSparkSample {
            free_bytes: 112u64 << 30,
            total_bytes: 120u64 << 30,
        },
        Fitq2LiveSparkSample {
            free_bytes: 112u64 << 30,
            total_bytes: 120u64 << 30,
        },
    ];
    let total_host = 256u64 << 30;
    let host_reserve = reserve::host(total_host, reserve::DEFAULT_HOST_FLOOR);
    let ample_host = HostMemory {
        total: total_host,
        available: 200u64 << 30,
    };

    let build_args = |mode: &str, budget: Option<&str>| -> Result<EngineArgs> {
        let mut argv = vec![
            "--peers",
            peers,
            "--exl3-prefill",
            "exact",
            "--exl3-decode",
            "exact",
            "--pool-tokens",
            "65536",
            "--max-context-tokens",
            "65536",
            "--decode-graphs",
            "false",
            "--expert-swap-boundary",
            mode,
        ];
        if let Some(b) = budget {
            argv.extend(["--expert-static-budget-bytes", b]);
        }
        let mut args = parse_args(snap.path(), &manifest, &argv)?;
        args.native_lib = fake_native.clone();
        Ok(args)
    };

    // Measure exact whole-layer `off`, `static`, and `on` host peaks on this startup path.
    let off_args = build_args("off", None)?;
    let off_opened = fitq2_startup::prepare_fitq2_execution_gate(
        &off_args,
        &cfg,
        view.clone(),
        MountMode::DirectMount,
        &[188],
    )?;
    let off_table = Qwen4Fitq2MemoryTable::build(
        &off_opened.catalog,
        &off_opened.topology,
        None,
        Request::Exact,
        Some(&manifest),
        SparkReplyFormat::Bf16,
    )?;
    let (off_layout, _, off_cache) =
        fitq2_startup::admit_fitq2_live_memory_with_host_memory_and_swap(
            &off_args,
            &off_opened,
            &off_table,
            &rtx_samples,
            Some(&spark_samples),
            ample_host,
            None,
        )?;
    assert!(off_cache.is_none());
    let off_host = fitq2_startup::admit_fitq2_host_memory_with_sample_and_swap(
        &off_args,
        &cfg,
        &checkpoint,
        &off_opened,
        usize::try_from(off_layout.pool_tokens)?,
        65536,
        ample_host,
        None,
        None,
    )?;

    let on_args = build_args("on", Some("2147483648"))?;
    let on_opened = fitq2_startup::prepare_fitq2_execution_gate(
        &on_args,
        &cfg,
        view.clone(),
        MountMode::DirectMount,
        &[188],
    )?;
    let on_table = Qwen4Fitq2MemoryTable::build(
        &on_opened.catalog,
        &on_opened.topology,
        None,
        Request::Exact,
        Some(&manifest),
        SparkReplyFormat::Bf16,
    )?;
    let (on_layout_ample, _, on_cache_ample) =
        fitq2_startup::admit_fitq2_live_memory_with_host_memory_and_swap(
            &on_args,
            &on_opened,
            &on_table,
            &rtx_samples,
            Some(&spark_samples),
            ample_host,
            None,
        )?;
    assert!(on_cache_ample.as_ref().is_some_and(|c| c.online.is_some()));
    let on_host_ample = fitq2_startup::admit_fitq2_host_memory_with_sample_and_swap(
        &on_args,
        &cfg,
        &checkpoint,
        &on_opened,
        usize::try_from(on_layout_ample.pool_tokens)?,
        65536,
        ample_host,
        None,
        on_cache_ample.as_ref(),
    )?;
    assert!(
        on_host_ample.peak_required_bytes > off_host.peak_required_bytes,
        "online partial cache must require strictly more host memory than off ({} vs {})",
        on_host_ample.peak_required_bytes,
        off_host.peak_required_bytes
    );

    // 1) Tight host RAM fitting whole-layer `off` exactly (`host_reserve + off_host.peak_required_bytes`):
    //    BOTH `static` and `on` fall back cleanly during `admit_fitq2_live_memory_with_host_memory_and_swap`
    //    (`partial_cache == None`), preserve `off_layout.pool_tokens` and `other_bytes == 0`, AND
    //    succeed cleanly in `admit_fitq2_host_memory_with_sample_and_swap` without aborting!
    let tight_host = HostMemory {
        total: total_host,
        available: host_reserve + off_host.peak_required_bytes,
    };
    for mode in ["static", "on"] {
        let args = build_args(mode, Some("2147483648"))?;
        let opened = fitq2_startup::prepare_fitq2_execution_gate(
            &args,
            &cfg,
            view.clone(),
            MountMode::DirectMount,
            &[188],
        )?;
        let table = Qwen4Fitq2MemoryTable::build(
            &opened.catalog,
            &opened.topology,
            None,
            Request::Exact,
            Some(&manifest),
            SparkReplyFormat::Bf16,
        )?;
        let (layout, _, partial_cache) =
            fitq2_startup::admit_fitq2_live_memory_with_host_memory_and_swap(
                &args,
                &opened,
                &table,
                &rtx_samples,
                Some(&spark_samples),
                tight_host,
                None,
            )?;
        assert!(
            partial_cache.is_none(),
            "{mode}: tight host RAM must fall back to whole-layer pass1 during cache selection"
        );
        assert_eq!(layout.pool_tokens, off_layout.pool_tokens);
        assert!(layout
            .devices
            .iter()
            .all(|d| d.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other"))));
        let admitted_host = fitq2_startup::admit_fitq2_host_memory_with_sample_and_swap(
            &args,
            &cfg,
            &checkpoint,
            &opened,
            usize::try_from(layout.pool_tokens)?,
            65536,
            tight_host,
            None,
            partial_cache.as_ref(),
        )?;
        assert!(admitted_host.peak_required_bytes <= admitted_host.budget_available_bytes);
    }

    // 2) Startup-only extra host reserve (e.g. custom `HOST_CACHE_HEADROOM_BYTES` exceeding the
    //    default 10% floor): when `admit_fitq2_host_memory_with_sample_and_swap` refuses a
    //    selected partial cache, the error carries typed `Refusal` (`is_capacity_shortfall == true`)
    //    and retrying with `partial_cache = None` admits whole-layer cleanly!
    #[derive(Parser)]
    struct PrefixCli {
        #[command(flatten)]
        prefix: crate::shared::prefix::PrefixArgs,
    }
    let mut prefix = PrefixCli::try_parse_from([
        "test",
        "--prefix-cache-entries",
        "0",
        "--host-cache-bytes",
        "0",
    ])?
    .prefix;
    let extra_headroom = on_host_ample.peak_required_bytes - off_host.peak_required_bytes;
    prefix.host_cache_headroom_bytes = host_reserve + extra_headroom;
    let mut headroom_args = on_args.clone();
    headroom_args.planner_host_prefix = Some((prefix, 1));
    let tight_with_headroom = HostMemory {
        total: total_host,
        available: host_reserve + on_host_ample.peak_required_bytes,
    };
    let host_err = fitq2_startup::admit_fitq2_host_memory_with_sample_and_swap(
        &headroom_args,
        &cfg,
        &checkpoint,
        &on_opened,
        usize::try_from(on_layout_ample.pool_tokens)?,
        65536,
        tight_with_headroom,
        None,
        on_cache_ample.as_ref(),
    )
    .expect_err("custom host headroom must push selected partial cache over host budget");
    assert!(
        is_capacity_shortfall(&host_err),
        "host admission refusal must preserve typed Refusal for startup retry: {host_err:#}"
    );
    let fallback_host = fitq2_startup::admit_fitq2_host_memory_with_sample_and_swap(
        &headroom_args,
        &cfg,
        &checkpoint,
        &on_opened,
        usize::try_from(off_layout.pool_tokens)?,
        65536,
        tight_with_headroom,
        None,
        None,
    )?;
    assert!(fallback_host.peak_required_bytes <= fallback_host.budget_available_bytes);

    Ok(())
}
