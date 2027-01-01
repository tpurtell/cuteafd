//! `#1570` Ling-3.3-flash Expert Paging (`EXPERT_SWAP_BOUNDARY=static|on`) end-to-end CPU tests:
//! - CLI / option validation (default `off`, `static`, `on`, invalid values, TP2, 0/3/6 Sparks,
//!   `--rtx-expert-layers all`, `on` + `--draft`, diagnostic overrides when `off`, duplicate numeric
//!   keys in `--expert-static-ranking-json`).
//! - `[UNQUALIFIED_WORK]` structured tracing emission when enabled (`#1571`) vs zero emission when `off`.
//! - Real CPU fixture (`Fixture::build_with_live_rows` + `MockExchange`) decode/prefill:
//!   - Prefill stays 100% unmasked (`EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES == 0`).
//!   - Decode sends masked waves (`EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES != 0`) with exact cold-route
//!     bitmasks for partial layers.
//!   - `verify_device(..., speculative=true)` fails closed when online expert cache is active.
//!   - `tick_online_expert_cache()` errors in BOTH `score_device` and `accept` route through
//!     `Backend::guarded(...)`, marking the backend failed (`"Ling-3.3 has stopped after an error"`)
//!     and draining cleanly.
//! - Exact `owners::check` (`planner::reconcile`, `other_bytes == 0`) with real `PartialExpertCache`
//!   and dual-activation-class workspace on 1×RTX + 2 Sparks (`EP1xTP2`) and 4 Sparks (`EP2xTP2`).
//! - SparkNest push group pricing (`group::admit_transfer` + `plan_transfer` + `experts::check_card_partial`)
//!   for `static` and `on` on 1×RTX + 2 Sparks and 4 Sparks (`EP2xTP2`), including `P == 0` (`decode_rows`).
use super::{
    experts::{self, tests::install_card_programs},
    host::Host,
    layers::Buf,
    options::EngineArgs,
    owners,
    scheduler::fixture::{on_cards, on_cards_drafting, Extra, Setup, MARKS},
    startup::{self, group, programs_dev_tests::{read, Build}, Machine, Planned},
    weights::Card,
    weights_push,
};
use crate::shared::{
    experts::cache::PartialExpertCache,
    experts::{
        cache::{Fitq2LayerDeviceTarget, OnlineStepDriver},
        exl3::fitq2::residency_for_fitq2_layer,
        rtx::{ExpertInput, PartialDtype, Routes, RtxExpertLayer, RtxShard},
    },
    memory::{
        device::{Allocation, Device, WeightArenaBacking},
        weight_arena::DeviceWeightArena,
        TEST,
    },
    prefix::view,
    qwen::scheduler::Backend as _,
    spark_waves::test_support::{bind_reply_reduce, reply_reduce_manifest_entry, MockExchange},
};
use anyhow::{ensure, Context, Result};
use clap::Parser;
use cuteafd_core::{
    expert_cache::ExpertSwapBoundary,
    memory_layout::{ArenaTag, MemoryKind},
    spark_reply::SparkReplyFormats,
    unqualified_work::{UNQUALIFIED_WORK_MARKER, UNQUALIFIED_WORK_TARGET},
    MlaKvLayout,
};
use cuteafd_ffi::{
    expert_usage::{ExpertUsage, UsageDevice},
    native_library_lifetime_fixture::Fixture,
    CuteafdDeviceBuffer as Buffer,
};
use cuteafd_loader_ling33::families::ling33::{
    admission::{self, Cards},
    testing,
};
use cuteafd_loader_placement::{
    formats::fitq2::{
        plan_partial_routed_layer_staging, plan_routed_layer_staging_ep, ExpertTileOrder,
    },
    placement::expert_cache::{
        Fitq2OnlineCacheAdmission, Fitq2PartialCacheAdmission, Fitq2SplitWorkSizing,
        OnlinePullPlanSizing,
    },
    plan::checkpoint::{CheckpointView, CoreView},
    V41Exl3Layer,
};
use cuteafd_transport::EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES;
use rustix::fs::{setxattr, XattrFlags};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::c_void,
    sync::{Arc, Mutex},
};

#[derive(Parser)]
struct Line {
    #[command(flatten)]
    args: EngineArgs,
}

fn parse_checked(flags: &[&str]) -> Result<EngineArgs> {
    let base = ["serve-ling33", "--snapshot", "/checkpoint", "--native-lib", "/native.so"];
    let mut args = Line::try_parse_from(base.iter().chain(flags))?.args;
    args.check()?;
    Ok(args)
}

/// Captures tracing events on `UNQUALIFIED_WORK_TARGET`.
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

#[test]
fn cli_and_option_validation_for_ling33_expert_swap_boundary() {
    // Default is strictly Off.
    assert_eq!(parse_checked(&[]).unwrap().expert_swap_boundary, ExpertSwapBoundary::Off);
    assert_eq!(
        parse_checked(&["--expert-swap-boundary", "off"]).unwrap().expert_swap_boundary,
        ExpertSwapBoundary::Off
    );

    // Static and On parse and pass check on 1xRTX + 1 to 8 Sparks.
    for peers in [
        "127.0.0.1:19441",
        "127.0.0.1:19441,127.0.0.1:19442",
        "127.0.0.1:19441,127.0.0.1:19442,127.0.0.1:19443,127.0.0.1:19444",
    ] {
        for (mode, expected) in [("static", ExpertSwapBoundary::Static), ("on", ExpertSwapBoundary::On)] {
            let args = parse_checked(&["--expert-swap-boundary", mode, "--peers", peers]).unwrap();
            assert_eq!(args.expert_swap_boundary, expected);
        }
    }

    // Both Static and On allow `--draft` (`#1520` Step 4 Option C3, Decision #455).
    for mode in ["static", "on"] {
        assert!(
            parse_checked(&[
                "--expert-swap-boundary",
                mode,
                "--peers",
                "127.0.0.1:19441,127.0.0.1:19442",
                "--draft",
                "/tmp/ling33-dspark",
            ])
            .is_ok(),
            "{mode} must permit --draft"
        );
    }

    // The split of prefill is off by default and needs paging (#1685).
    use cuteafd_core::expert_cache::ExpertPrefillOnCard;
    let peers = ["--peers", "127.0.0.1:19441,127.0.0.1:19442"];
    for mode in ["static", "on"] {
        let paged = [&["--expert-swap-boundary", mode][..], &peers].concat();
        assert_eq!(parse_checked(&paged).unwrap().expert_prefill_on_card, ExpertPrefillOnCard::None);
        for (value, expected) in [("none", ExpertPrefillOnCard::None), ("all", ExpertPrefillOnCard::All)] {
            let args = parse_checked(&[&paged[..], &["--expert-prefill-on-card", value]].concat()).unwrap();
            assert_eq!(args.expert_prefill_on_card, expected);
        }
        assert!(parse_checked(&[&paged[..], &["--expert-prefill-on-card", "half"]].concat()).is_err());
    }
    assert!(parse_checked(&[&peers[..], &["--expert-prefill-on-card", "none"]].concat()).is_ok());
    assert!(parse_checked(&[&peers[..], &["--expert-prefill-on-card", "all"]].concat()).is_err(), "split prefill without paging");

    // Both Static and On refuse 0 Sparks, TP2, > 8 Sparks, and `--rtx-expert-layers all`.
    for mode in ["static", "on"] {
        let no_peers_err = parse_checked(&["--expert-swap-boundary", mode]).unwrap_err().to_string();
        assert!(
            no_peers_err.contains("requires Spark --peers (1 to 8 Sparks)"),
            "{mode} without peers: {no_peers_err}"
        );
        assert!(
            parse_checked(&[
                "--expert-swap-boundary",
                mode,
                "--peers",
                "127.0.0.1:19441,127.0.0.1:19442",
                "--split-device",
                "1",
            ])
            .is_err(),
            "{mode} with TP2"
        );
        assert!(
            parse_checked(&[
                "--expert-swap-boundary",
                mode,
                "--peers",
                "127.0.0.1:19441,127.0.0.1:19442",
                "--rtx-expert-layers",
                "all",
            ])
            .is_err(),
            "{mode} with rtx-expert-layers all"
        );
        // #1505: 3, 6, and 8 Sparks are valid on Ling-3.3 FITQ 2.0 (interleaved EPxTP); > 8 fails closed.
        assert!(
            parse_checked(&[
                "--expert-swap-boundary",
                mode,
                "--peers",
                "127.0.0.1:19441,127.0.0.1:19442,127.0.0.1:19443",
            ])
            .is_ok(),
            "{mode} with 3 Sparks must succeed under #1505"
        );
        assert!(
            parse_checked(&[
                "--expert-swap-boundary",
                mode,
                "--peers",
                "127.0.0.1:19441,127.0.0.1:19442,127.0.0.1:19443,127.0.0.1:19444,127.0.0.1:19445,127.0.0.1:19446",
            ])
            .is_ok(),
            "{mode} with 6 Sparks must succeed under #1505"
        );
        assert!(
            parse_checked(&[
                "--expert-swap-boundary",
                mode,
                "--peers",
                "127.0.0.1:19441,127.0.0.1:19442,127.0.0.1:19443,127.0.0.1:19444,127.0.0.1:19445,127.0.0.1:19446,127.0.0.1:19447,127.0.0.1:19448,127.0.0.1:19449",
            ])
            .is_err(),
            "{mode} with 9 Sparks must fail closed"
        );
    }

    // Invalid enum values and diagnostic overrides in `off` mode fail closed.
    for bad in ["cohort", "auto", "step", "dynamic", ""] {
        assert!(parse_checked(&["--expert-swap-boundary", bad]).is_err(), "{bad:?}");
    }
    assert!(parse_checked(&["--expert-static-budget-bytes", "1048576"]).is_err());
    assert!(parse_checked(&["--expert-static-ranking-json", "/tmp/rank.json"]).is_err());
}

#[test]
fn load_expert_static_ranking_rejects_duplicate_numeric_layer_keys() -> Result<()> {
    let dir = tempfile::tempdir()?;
    for (filename, content) in [
        ("identical_dup_ranking.json", r#"{"4": [0, 1], "4": [1, 0]}"#),
        ("alias_dup_ranking.json", r#"{"4": [0, 1], "04": [1, 0]}"#),
    ] {
        let dup_path = dir.path().join(filename);
        std::fs::write(&dup_path, content)?;
        let args = parse_checked(&[
            "--expert-swap-boundary",
            "static",
            "--peers",
            "127.0.0.1:19441,127.0.0.1:19442",
            "--expert-static-ranking-json",
            &dup_path.display().to_string(),
        ])?;
        let err = args.load_expert_static_ranking().unwrap_err().to_string();
        assert!(
            err.contains("duplicate numeric layer id 4")
                && err.contains(&dup_path.display().to_string()),
            "{filename}: unexpected error: {err}"
        );
    }

    let ok_path = dir.path().join("valid_ranking.json");
    std::fs::write(&ok_path, r#"{"4": [0, 1], "64": [1, 0]}"#)?;
    let ok_args = parse_checked(&[
        "--expert-swap-boundary",
        "static",
        "--peers",
        "127.0.0.1:19441,127.0.0.1:19442",
        "--expert-static-ranking-json",
        &ok_path.display().to_string(),
    ])?;
    let loaded = ok_args.load_expert_static_ranking()?.expect("ranking loaded");
    assert_eq!(loaded.get(&4), Some(&vec![0, 1]));
    assert_eq!(loaded.get(&64), Some(&vec![1, 0]));
    Ok(())
}

/// Stub matching a unified partial/online expert cache arena + dual-package workspace on GPU 0.
struct PartialStub<'a> {
    layers: Vec<usize>,
    weights: (String, Buffer),
    output: Allocation<'a>,
    scratch: Vec<Allocation<'a>>,
}

impl<'a> PartialStub<'a> {
    fn new(device: Device<'a>, cache: &Fitq2PartialCacheAdmission) -> Result<Self> {
        let [scratch, output] = cache.card_workspace;
        let layers: Vec<usize> = cache.rtx_layers.iter().map(|(id, _)| *id).collect();
        let id = cache
            .arena_layout
            .id()
            .replace(".gpu.0.", &format!(".gpu.{}.", device.id));
        let weights = (
            id,
            Buffer {
                ptr: (1usize << 56) as *mut c_void,
                bytes: cache.arena_layout.bytes(),
                device_id: device.id,
                flags: 0,
            },
        );
        let scratch = [scratch as usize - 4096 - 64, 4096, 64]
            .into_iter()
            .map(|bytes| Allocation::new(device, bytes, TEST))
            .collect::<Result<_>>()?;
        Ok(Self {
            layers,
            weights,
            output: Allocation::new(device, output as usize, TEST)?,
            scratch,
        })
    }
}

impl RtxExpertLayer for PartialStub<'_> {
    fn allocation_receipts(
        &self,
        inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str,
    ) -> Result<()> {
        let (id, buffer) = &self.weights;
        for (n, layer) in self.layers.iter().enumerate() {
            inventory.weight_view(
                &format!("{name}.weight.{layer}.0"),
                view(*buffer, n * 64, 64)?,
                WeightArenaBacking {
                    id,
                    buffer: *buffer,
                    kind: MemoryKind::Experts,
                },
            )?;
        }
        for (n, own) in self.scratch[1..].iter().enumerate() {
            inventory.device(&format!("{name}.execution.{n}.storage.0"), own.buffer)?;
            inventory.backed_device(
                &format!("{name}.execution.{n}.shared.scratch"),
                self.scratch[0].buffer,
                self.scratch[0].buffer,
            )?;
        }
        inventory.device(&format!("{name}.output"), self.output.buffer)
    }
    fn shard(&self) -> RtxShard { RtxShard::Whole }
    fn partial(&self) -> PartialDtype { PartialDtype::F32 }
    fn uses_fp8_input(&self) -> bool { true }
    fn layers(&self) -> &[usize] { &self.layers }
    fn device(&self) -> i32 { self.output.device.id }
    fn workspace_bytes(&self) -> usize {
        self.output.buffer.bytes + self.scratch.iter().map(|p| p.buffer.bytes).sum::<usize>()
    }
    fn output(&self) -> *mut c_void { self.output.buffer.ptr }
    unsafe fn enqueue(
        &mut self,
        _: usize,
        _: usize,
        input: ExpertInput,
        _: Routes,
        _: *mut c_void,
        _: &mut dyn FnMut(),
    ) -> Result<()> {
        ensure!(matches!(input, ExpertInput::Fp8K32(_)), "expected FP8 K32 input");
        Ok(())
    }
}

fn solve_official_in(
    dir: &std::path::Path,
    programs: &std::path::Path,
    view: &CheckpointView,
    sparks: usize,
    extra_flags: &[&str],
) -> Result<(EngineArgs, Planned)> {
    let peers: String = (1..=sparks).map(|n| format!("192.0.2.{n}:19441")).collect::<Vec<_>>().join(",");
    let snapshot = dir.display().to_string();
    let manifest = programs.display().to_string();
    let base = [
        "serve-ling33",
        "--snapshot",
        &snapshot,
        "--native-lib",
        "/n.so",
        "--manifest",
        &manifest,
        "--max-context-tokens",
        "131072",
        "--pool-tokens",
        "262144",
        "--max-sequences",
        "4",
        "--vision",
        "off",
        "--peers",
        &peers,
    ];
    let mut args = Line::try_parse_from(base.iter().chain(extra_flags))?.args;
    args.check()?;
    let (launch, prefill) = startup::open(&args, view, &[188])?;
    let machine = Machine {
        cards: Cards::Planned(vec![96 << 30]),
        sparks: vec![120 << 30; sparks],
        host: (256 << 30, 240 << 30),
        sms: vec![188],
    };
    let planned = Planned::solve(&args, launch, prefill, machine, SparkReplyFormats::default())?;
    Ok((args, planned))
}

/// Verifies `Planned::publish` `[UNQUALIFIED_WORK]` emission (0 for `off` and qualified `#1571`
/// `1×RTX + 2×Sparks` `static`/`on` without `dSpark`; 1 for unmeasured `4×Sparks`),
/// `experts::check_card_partial` (dual activation packages, `workspace_rows == decode_rows` when
/// `P == 0`), and SparkNest push group pricing on BOTH 2 Sparks (`EP1xTP2`) and 4 Sparks (`EP2xTP2`).
#[test]
fn ling33_publish_warnings_check_card_partial_and_sparknest_push_on_2_and_4_sparks() -> Result<()> {
    startup::tests::registered();

    // Build the mounted and SparkNest-pushed fixtures once and reuse their parsed CheckpointViews
    // across all 9 layout combinations (identical behavior without rewriting 70k records 9 times).
    let make_pkg = |push: bool| -> Result<(tempfile::TempDir, std::path::PathBuf, CheckpointView)> {
        let dir = tempfile::tempdir()?;
        let programs = testing::write_planner_inputs(dir.path(), testing::dense_code_4bpw, testing::expert_code_4bpw);
        if push {
            setxattr(dir.path(), "user.sparknest.cluster", br#"{"me":"test"}"#, XattrFlags::empty())?;
            setxattr(dir.path().join("model.safetensors"), "user.sparknest.hosts", br#"["test"]"#, XattrFlags::empty())?;
        }
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        Ok((dir, programs, view))
    };
    let (mounted_dir, mounted_programs, mounted_view) = make_pkg(false)?;
    let (pushed_dir, pushed_programs, pushed_view) = make_pkg(true)?;
    let solve = |sparks: usize, extra_flags: &[&str], push: bool| -> Result<(EngineArgs, Planned)> {
        if push {
            solve_official_in(pushed_dir.path(), &pushed_programs, &pushed_view, sparks, extra_flags)
        } else {
            solve_official_in(mounted_dir.path(), &mounted_programs, &mounted_view, sparks, extra_flags)
        }
    };

    // 1) `off` emits zero `[UNQUALIFIED_WORK]` events.
    {
        let (args, planned) = solve(4, &[], false)?;
        let cap = UnqualifiedCapture::default();
        tracing::subscriber::with_default(CaptureSubscriber(Arc::clone(&cap.events)), || {
            planned.publish(&args);
        });
        assert!(cap.take().is_empty(), "off mode must not emit [UNQUALIFIED_WORK]");
    }

    // 2) `static` and `on`, mounted and pushed, on both 2 Sparks (EP1xTP2, auto P_min > 0 ->
    //    most_rows workspace, qualified under #1571 -> 0 warnings) and 4 Sparks (EP2xTP2,
    //    P == 0 -> decode_rows workspace, unmeasured -> 1 warning)!
    for (sparks, expected_tp, rtx_layers_flag) in [(2usize, 2usize, "auto"), (4usize, 2usize, "0")] {
        for mode in ["static", "on"] {
            for push in [false, true] {
                let (args, planned) = solve(
                    sparks,
                    &[
                        "--rtx-expert-layers",
                        rtx_layers_flag,
                        "--expert-swap-boundary",
                        mode,
                        "--expert-static-budget-bytes",
                        "2147483648",
                    ],
                    push,
                )?;
                let cap = UnqualifiedCapture::default();
                tracing::subscriber::with_default(CaptureSubscriber(Arc::clone(&cap.events)), || {
                    planned.publish(&args);
                });
                let events = cap.take();
                if sparks == 2 {
                    assert!(
                        events.is_empty(),
                        "qualified 1xRTX+2xSpark {mode} (without dSpark) push={push} must emit 0 [UNQUALIFIED_WORK] warnings: {events:?}"
                    );
                } else {
                    assert_eq!(events.len(), 1, "{sparks} Sparks {mode} push={push} must emit 1 warning");
                    assert_eq!(events[0].get("marker").map(String::as_str), Some(UNQUALIFIED_WORK_MARKER));
                    assert_eq!(events[0].get("area").map(String::as_str), Some("expert_swap_boundary"));
                    assert_eq!(events[0].get("family").map(String::as_str), Some("ling33"));
                    assert_eq!(
                        events[0].get("cell").map(String::as_str),
                        Some(format!("boundary={mode}/1xRTX+{sparks}xSpark").as_str())
                    );
                    assert!(
                        events[0].get("detail").is_some_and(|r| r.contains("#1571")),
                        "warning must track #1571: {:?}",
                        events[0]
                    );
                }

                let cache = planned
                    .admitted
                    .partial_expert_cache
                    .as_ref()
                    .with_context(|| format!("{sparks} Sparks {mode} push={push} missing partial_expert_cache"))?;
                if rtx_layers_flag == "0" {
                    assert_eq!(planned.admitted.placement.onboard_layers, 0);
                    assert_eq!(cache.workspace_rows, planned.launch.shape.decode_rows);
                } else {
                    assert!(planned.admitted.placement.onboard_layers > 0);
                    assert_eq!(cache.workspace_rows, planned.launch.shape.most_rows());
                }
                // #1659: a class with partial layers only binds its decode programs, and is charged for no others.
                let (bank, cfg) = (planned.launch.bank.fitq().unwrap(), &planned.launch.catalog.cfg);
                for package in bank.cache_packages(cfg, &cache.rtx_layers) {
                    let mut held = cache.rtx_layers.iter().filter(|(layer, _)| package.layers.contains(layer)).peekable();
                    assert_eq!(package.decode_only, held.peek().is_some() && held.all(|(_, plan)| plan.is_partial_residency()));
                }
                assert!(!cache.partial_layer_ids.is_empty());
                if mode == "on" {
                    let online = cache.online.as_ref().expect("on mode must populate online");
                    assert_eq!((online.sizing.spark_world, online.sizing.routed_tp), (sparks, expected_tp));
                } else {
                    assert!(cache.online.is_none());
                }
                assert_eq!(matches!(planned.transfer, Some(group::Transfer::Single(_))), push);

                // Verify `plan_transfer` preserves `partial_expert_cache` when pushed!
                if push {
                    let forecast = admission::plan_transfer(
                        &planned.launch,
                        &planned.inputs,
                        planned.admitted.clone(),
                    )?;
                    assert!(forecast.partial_expert_cache.is_some());
                    assert_eq!(
                        forecast.partial_expert_cache.as_ref().unwrap().arena_layout.bytes(),
                        cache.arena_layout.bytes()
                    );
                }

                // Verify `experts::check_card_partial` validates BOTH `Unclamped` and `Clamp10` packages
                // and exact decode-sized workspace against the admitted budget!
                let _modules = install_card_programs(planned.launch.bank.fitq().unwrap())?;
                let rtx_budget =
                    crate::shared::memory::budget::available(&planned.admitted.solved, "rtx", 1)?[0];
                let checked = experts::check_card_partial(
                    &planned.launch.view,
                    &planned.launch.catalog.cfg,
                    planned.launch.bank.fitq().unwrap(),
                    cache,
                    0,
                    rtx_budget,
                )?;
                assert_eq!(checked.check.packages.len(), 2, "must bind both Unclamped and Clamp10 packages");
                assert_eq!(checked.check.arena_bytes, cache.arena_layout.bytes());

                // Verify `PartialStub` + `PartialExpertCache` reconcile with `owners::check`
                // (`other_bytes == 0`) on a lightweight CPU fixture!
                if !push && sparks == 4 {
                    let _graphs = crate::shared::decode_graph::sections::testing::GRAPHS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    let fixture = Fixture::build_with_live_rows()?;
                    let library = Arc::new(fixture.load()?);
                    let dev = Device { library: &library, id: 0 };
                    let mut fake_allocs: Vec<Allocation<'_>> = Vec::new();
                    let mut targets: BTreeMap<usize, Fitq2LayerDeviceTarget> = BTreeMap::new();
                    if mode == "on" {
                        for &(layer_id, ref staging) in &cache.rtx_layers {
                            if staging.resident_experts.is_none() {
                                continue;
                            }
                            let layout = residency_for_fitq2_layer(V41Exl3Layer::Backbone(layer_id), staging)?;
                            let desc_bytes = staging.descriptor_map.len() * 4;
                            let desc = Allocation::new(dev, desc_bytes.max(256), TEST)?;
                            let dummy = Allocation::new(dev, 256, TEST)?;
                            let dummy_buf = Buffer { bytes: 1 << 20, ..dummy.buffer };
                            let num_tiers = layout.tiers.len();
                            targets.insert(
                                layer_id,
                                Fitq2LayerDeviceTarget {
                                    layer_id,
                                    world: 1,
                                    rank: 0,
                                    hidden: planned.launch.catalog.cfg.hidden,
                                    global_intermediate: planned.launch.catalog.cfg.moe_intermediate,
                                    local_intermediate: planned.launch.catalog.cfg.moe_intermediate,
                                    intermediate_offset: 0,
                                    experts: planned.launch.catalog.cfg.experts,
                                    gated: true,
                                    tile_order: ExpertTileOrder::InputMajor,
                                    tiers: layout.tiers.clone(),
                                    projection_counts: layout.projection_counts.clone(),
                                    descriptor_map: Buffer { bytes: desc_bytes, ..desc.buffer },
                                    ragged_map: None,
                                    gate_suh: Some(dummy_buf),
                                    up_suh: dummy_buf,
                                    down_svh: dummy_buf,
                                    intermediate_rotations: dummy_buf,
                                    tier_w13: vec![dummy_buf; num_tiers],
                                    tier_w2: vec![dummy_buf; num_tiers],
                                    tier_w13_srow: vec![dummy_buf; num_tiers],
                                    tier_w2_srow: vec![dummy_buf; num_tiers],
                                },
                            );
                            fake_allocs.push(desc);
                            fake_allocs.push(dummy);
                        }
                    }
                    let partial = PartialExpertCache::new(
                        "Ling-3.3",
                        &library,
                        dev,
                        planned.launch.catalog.cfg.experts,
                        planned.launch.shape.decode_rows,
                        cache,
                        &[], // CPU-only static fallback while OnlineStepDriver is fully live
                        |layer_id| Ok(targets.get(&layer_id).cloned()),
                        vec![Box::new(0u8)],
                    )?;
                    assert_eq!(partial.has_online(), mode == "on");
                    let stub = PartialStub::new(dev, cache)?;
                    let exp_owners = owners::experts(&[0], 0, |inv| stub.allocation_receipts(inv, "rank.0"))?;
                    // Confirm exact plan IDs for unified arena + decode-sized scratch/output.
                    assert!(exp_owners.iter().any(|o| o.id == "ling33.experts.0.scratch.0"));
                    assert!(exp_owners.iter().any(|o| o.id == "ling33.experts.0.output.0"));
                    assert!(exp_owners.iter().any(|o| o.id == cache.arena_layout.id()));
                    drop(partial);
                    drop(fake_allocs);
                }
            }
        }
    }
    Ok(())
}

/// `#1571`: verifies real `Planned::publish(&args)` startup `[UNQUALIFIED_WORK]` tracing emission
/// across qualified (`1×RTX + 2×Sparks`; `on+dSpark` since `#1651` with the 2-bit package, since `#1659` with the 4-bit
/// one) and still-unqualified (`1×RTX + 3×Sparks`, `1×RTX + 4×Sparks`) cells, keeping startup in exact parity with `cuteafd plan --layout`.
#[test]
fn ling33_publish_expert_swap_warnings_match_1571_qualification_matrix() -> Result<()> {
    startup::tests::registered();
    let draft_dir = tempfile::tempdir()?;
    super::draft::tests::snapshot(draft_dir.path())?;
    let draft_path = draft_dir.path().display().to_string();

    // Build each package (4bpw and 2bpw) once with both plain and draft-augmented manifests,
    // reusing their parsed CheckpointViews across all 15 qualification-matrix cells.
    let build_pkg = |two_bit: bool| -> Result<(tempfile::TempDir, std::path::PathBuf, std::path::PathBuf, CheckpointView)> {
        let dir = tempfile::tempdir()?;
        let programs = testing::write_planner_inputs(
            dir.path(),
            testing::dense_code_4bpw,
            if two_bit { testing::expert_code_2bpw } else { testing::expert_code_4bpw },
        );
        let draft_programs = programs.with_file_name("PROGRAMS.draft.json");
        let mut list: serde_json::Value = serde_json::from_slice(&std::fs::read(&programs)?)?;
        list["programs"]
            .as_array_mut()
            .context("programs")?
            .extend(cuteafd_ffi::ling33_draft::manifest_entries(MlaKvLayout::Fp8, 4096)?);
        std::fs::write(&draft_programs, serde_json::to_vec(&list)?)?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        Ok((dir, programs, draft_programs, view))
    };
    let pkg_4bpw = build_pkg(false)?;
    let pkg_2bpw = build_pkg(true)?;

    let run_publish_with = |two_bit: bool, sparks: usize, mode: &str, dspark: bool| -> Result<Vec<BTreeMap<String, String>>> {
        let (dir, programs, draft_programs, view) = if two_bit { &pkg_2bpw } else { &pkg_4bpw };
        let peers: String = (1..=sparks)
            .map(|n| format!("192.0.2.{n}:19441"))
            .collect::<Vec<_>>()
            .join(",");
        let snapshot = dir.path().display().to_string();
        let manifest = if dspark { draft_programs } else { programs }.display().to_string();
        let mut argv = vec![
            "serve-ling33",
            "--snapshot",
            &snapshot,
            "--native-lib",
            "/n.so",
            "--manifest",
            &manifest,
            "--max-context-tokens",
            "131072",
            "--pool-tokens",
            "262144",
            "--max-sequences",
            "4",
            "--vision",
            "off",
            "--peers",
            &peers,
            "--expert-swap-boundary",
            mode,
        ];
        if dspark {
            argv.extend(["--draft", &draft_path]);
        }
        let mut args = Line::try_parse_from(argv)?.args;
        args.check()?;
        let (launch, prefill) = startup::open(&args, view, &[188])?;
        let machine = Machine {
            cards: Cards::Planned(vec![96 << 30]),
            sparks: vec![120 << 30; sparks],
            host: (256 << 30, 240 << 30),
            sms: vec![188],
        };
        let planned = Planned::solve(&args, launch, prefill, machine, SparkReplyFormats::default())?;
        assert_eq!(planned.inputs.draft.is_some(), dspark);
        let cap = UnqualifiedCapture::default();
        tracing::subscriber::with_default(CaptureSubscriber(Arc::clone(&cap.events)), || {
            planned.publish(&args);
        });
        Ok(cap.take())
    };
    let run_publish = |sparks, mode, dspark| run_publish_with(false, sparks, mode, dspark);

    // Qualified 1xRTX+2xSpark cells: 0 events.
    for (mode, dspark) in [
        ("off", false),
        ("off", true),
        ("static", false),
        ("static", true),
        ("on", false),
    ] {
        let events = run_publish(2, mode, dspark)?;
        assert!(
            events.is_empty(),
            "qualified 1x2 {mode} dspark={dspark} must emit 0 [UNQUALIFIED_WORK] events: {events:?}"
        );
    }

    // 1xRTX+2xSpark `on + dSpark`: both packages have run.
    for two_bit in [true, false] {
        assert_eq!(run_publish_with(two_bit, 2, "on", true)?, [], "two_bit={two_bit}");
    }

    // Unmeasured Spark counts (`1x3` and `1x4`, with and without `dSpark`) emit `expert_swap_boundary`.
    for sparks in [3usize, 4] {
        for mode in ["static", "on"] {
            for dspark in [false, true] {
                let events = run_publish(sparks, mode, dspark)?;
                let swap_events: Vec<_> = events
                    .iter()
                    .filter(|e| e.get("area").map(String::as_str) == Some("expert_swap_boundary"))
                    .collect();
                assert_eq!(
                    swap_events.len(),
                    1,
                    "1x{sparks} {mode} dspark={dspark} must emit 1 expert_swap_boundary event: {events:?}"
                );
                assert_eq!(swap_events[0].get("marker").map(String::as_str), Some(UNQUALIFIED_WORK_MARKER));
                assert_eq!(swap_events[0].get("family").map(String::as_str), Some("ling33"));
                let expected_cell = format!(
                    "boundary={mode}/1xRTX+{sparks}xSpark{}",
                    if dspark { "+dspark" } else { "" }
                );
                assert_eq!(swap_events[0].get("cell").map(String::as_str), Some(expected_cell.as_str()));
                let detail = swap_events[0].get("detail").map(String::as_str).unwrap_or("");
                assert!(detail.contains("#1571") && detail.contains("#1651"), "{detail}");
                if sparks == 4 {
                    assert_eq!(events.len(), 1, "1x4 is an auto Spark world so only expert_swap_boundary emits: {events:?}");
                } else {
                    assert!(
                        events.iter().any(|e| e.get("area").map(String::as_str) == Some("fitq2_spark_world")),
                        "1x3 must keep fitq2_spark_world warning alongside expert_swap_boundary: {events:?}"
                    );
                }
            }
        }
    }
    Ok(())
}

/// Full official 72-layer Ling-3.3 `owners::check` (`planner::reconcile`, `other_bytes == 0`) on
/// `1×RTX + 4 Sparks (EP2xTP2)` for BOTH `EXPERT_SWAP_BOUNDARY=static` and `on`, including negative
/// assertions that removing any partial-cache owner fails reconciliation.
#[test]
fn ling33_official_owners_reconcile_partial_cache_on_4_sparks() -> Result<()> {
    let build = Build::new()?;
    let snapshot = build.dir.path().display().to_string();
    let manifest_path = build.programs.display().to_string();
    let peers = "192.0.2.1:19441,192.0.2.2:19441,192.0.2.3:19441,192.0.2.4:19441";

    for (mode, share) in [("static", "none"), ("on", "none"), ("static", "all"), ("on", "all")] {
        let mut args = Line::try_parse_from([
            "serve-ling33",
            "--snapshot",
            &snapshot,
            "--native-lib",
            "/n.so",
            "--manifest",
            &manifest_path,
            "--max-context-tokens",
            "131072",
            "--pool-tokens",
            "262144",
            "--max-sequences",
            "4",
            "--prefix-cache-entries",
            "0",
            "--vision",
            "off",
            "--rtx-expert-layers",
            "0",
            "--expert-swap-boundary",
            mode,
            "--expert-prefill-on-card",
            share,
            "--expert-static-budget-bytes",
            "2147483648",
            "--peers",
            peers,
        ])?
        .args;
        args.check()?;

        let _graphs = crate::shared::decode_graph::sections::testing::GRAPHS
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let fixture = Fixture::build_with_live_rows()?;
        let library = Arc::new(fixture.load()?);
        fixture.extent_only(&library)?;
        fixture.configure_memory(&library, 0, 96 << 30)?;
        fixture.configure_device_identity(&library, 188, 12, 0, "")?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.peer_ordering_model(&library)?;
        fixture.immediate_copies(&library)?;
        fixture.register_programs(
            &library,
            read(&args.manifest)?["programs"].as_array().context("programs")?,
        )?;
        fixture.accept_program_launches(&library)?;
        let device = Device { library: &library, id: 0 };
        let programs = device.run(|| library.programs()?.with_manifest_for_sms(&args.manifest, 188))?;

        let view = CheckpointView::select(build.dir.path(), CoreView::Original)?;
        let (launch, prefill) = startup::open(&args, &view, &[188])?;
        let _modules = install_card_programs(launch.bank.fitq().unwrap())?;
        let machine = Machine {
            cards: Cards::Planned(vec![96 << 30]),
            sparks: vec![120 << 30; 4],
            host: (256 << 30, 240 << 30),
            sms: vec![188],
        };
        let planned = Planned::solve(&args, launch, prefill, machine, SparkReplyFormats::default())?;
        let cache = planned
            .admitted
            .partial_expert_cache
            .as_ref()
            .with_context(|| format!("{mode}: expected admitted partial_expert_cache"))?;
        assert_eq!(planned.admitted.placement.onboard_layers, 0);

        let engine = planned.open_engine(&programs, &[device], |gpu, dev| {
            let card = Card::of(&planned.launch, gpu);
            weights_push::adopt(
                &card,
                &DeviceWeightArena::new(dev, card.arena.clone(), ArenaTag::weights("ling33/weights"))?,
            )
        })?;
        let sizes = planned.sizes()?;
        let mut host = Host::on_fixture(
            &programs,
            &engine,
            &planned.launch.dense.cards[0],
            sizes.prefill.logit_rows,
            &planned.on_sparks(),
        )?;
        host.usage = planned
            .inputs
            .expert_usage
            .clone()
            .map(|geometry| {
                ExpertUsage::new(
                    &library,
                    geometry,
                    &[UsageDevice { logical: 0, cuda: 0 }],
                    args.expert_usage_reader.clone(),
                )
            })
            .transpose()?;

        let mut fake_allocs: Vec<Allocation<'_>> = Vec::new();
        let mut targets: BTreeMap<usize, Fitq2LayerDeviceTarget> = BTreeMap::new();
        if mode == "on" {
            for &(layer_id, ref staging) in &cache.rtx_layers {
                if staging.resident_experts.is_none() {
                    continue;
                }
                let layout = residency_for_fitq2_layer(V41Exl3Layer::Backbone(layer_id), staging)?;
                let desc_bytes = staging.descriptor_map.len() * 4;
                let desc = Allocation::new(device, desc_bytes.max(256), TEST)?;
                let dummy = Allocation::new(device, 256, TEST)?;
                let dummy_buf = Buffer { bytes: 1 << 20, ..dummy.buffer };
                let num_tiers = layout.tiers.len();
                targets.insert(
                    layer_id,
                    Fitq2LayerDeviceTarget {
                        layer_id,
                        world: 1,
                        rank: 0,
                        hidden: planned.launch.catalog.cfg.hidden,
                        global_intermediate: planned.launch.catalog.cfg.moe_intermediate,
                        local_intermediate: planned.launch.catalog.cfg.moe_intermediate,
                        intermediate_offset: 0,
                        experts: planned.launch.catalog.cfg.experts,
                        gated: true,
                        tile_order: ExpertTileOrder::InputMajor,
                        tiers: layout.tiers.clone(),
                        projection_counts: layout.projection_counts.clone(),
                        descriptor_map: Buffer { bytes: desc_bytes, ..desc.buffer },
                        ragged_map: None,
                        gate_suh: Some(dummy_buf),
                        up_suh: dummy_buf,
                        down_svh: dummy_buf,
                        intermediate_rotations: dummy_buf,
                        tier_w13: vec![dummy_buf; num_tiers],
                        tier_w2: vec![dummy_buf; num_tiers],
                        tier_w13_srow: vec![dummy_buf; num_tiers],
                        tier_w2_srow: vec![dummy_buf; num_tiers],
                    },
                );
                fake_allocs.push(desc);
                fake_allocs.push(dummy);
            }
        }
        let partial = PartialExpertCache::new(
            "Ling-3.3",
            &library,
            device,
            planned.launch.catalog.cfg.experts,
            planned.launch.shape.decode_rows,
            cache,
            &[],
            |layer_id| Ok(targets.get(&layer_id).cloned()),
            vec![Box::new(0u8)],
        )?;
        assert_eq!(partial.has_online(), mode == "on");
        host.install_test_partial_cache(partial);

        let ids = [0i32];
        let stub = PartialStub::new(device, cache)?;
        let exp_owners = owners::experts(&ids, 0, |inv| stub.allocation_receipts(inv, "rank.0"))?;
        let all = [engine.owners()?, host.owners(), exp_owners].concat();
        owners::check(all.clone(), Vec::new(), &planned.admitted.solved, &ids)
            .with_context(|| format!("Ling-3.3 EXPERT_SWAP_BOUNDARY={mode} exact owner reconciliation"))?;

        // Negative check: removing any single partial-cache owner fails reconciliation!
        let mut required_ids = vec![
            "ling33.expert_cache.0.bitsets",
            "ling33.expert_cache.0.split_rtx_ids",
            "ling33.expert_cache.0.split_cold_masks",
            "ling33.expert_cache.0.split_hot_shared",
            "ling33.experts.0.scratch.0",
            "ling33.experts.0.output.0",
        ];
        if mode == "on" {
            required_ids.push("ling33.expert_cache.0.lane_meta_stage");
        }
        let split = ["ling33.expert_cache.0.prefill_rtx_ids", "ling33.expert_cache.0.prefill_cold_masks", "ling33.expert_cache.0.prefill_hot"];
        if share == "all" {
            required_ids.extend(split);
        } else {
            assert!(!all.iter().any(|owner| split.contains(&owner.id.as_str())), "{mode}: split prefill without the switch");
        }
        for id in required_ids {
            let trimmed: Vec<_> = all.iter().filter(|o| o.id != id).cloned().collect();
            assert_eq!(trimmed.len() + 1, all.len(), "{mode}: expected owner {id}");
            let err = format!(
                "{:#}",
                owners::check(trimmed, Vec::new(), &planned.admitted.solved, &ids).unwrap_err()
            );
            assert!(err.contains(id) || err.contains("Missing"), "{mode}: removing {id} -> {err}");
        }

        host.clear_test_partial_cache();
        drop(stub);
        drop(host);
        drop(engine);
        drop(fake_allocs);
    }
    Ok(())
}

/// End-to-end CPU fixture decode/prefill test for Ling-3.3 `EXPERT_SWAP_BOUNDARY=static|on`:
/// - Prefill stays 100% unmasked (`EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES == 0`).
/// - Decode sends masked Spark waves (`EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES != 0`) with exact
///   per-row cold-route bitmasks `[0x00, 0xFF]` computed by `cuteafd_split_routes_by_bitset`.
/// - `verify_device(..., speculative=true)` fails closed when online expert cache is active.
/// - `OnlineStepDriver::start` filters complete layers (`253152d6ee`).
/// - `tick_online_expert_cache()` errors in BOTH `score_device` and `accept` route through
///   `Backend::guarded(...)`, marking the backend failed and draining cleanly.
#[test]
fn ling33_cpu_fixture_partial_decode_masked_waves_spec_refusal_and_guarded_tick() -> Result<()> {
    use cuteafd_loader_placement::formats::fitq2_writer_fixture::write_routed_code_fixture;

    for mode in ["static", "on"] {
        let setup = Setup {
            gpus: 1,
            waves: 2,
            plan: |_, planned| planned,
            marks: MARKS,
            sparks: &[1, 2, 3],
            kv: MlaKvLayout::Fp8,
        };
        let extra = Extra {
            programs: vec![reply_reduce_manifest_entry(256)],
            ..Default::default()
        };
        on_cards_drafting(setup, extra, |rig| {
            let engine = rig.backend.engine();
            let cfg = &engine.cfg;
            let device = engine.lead().stream.device;

            let dir = tempfile::tempdir()?;
            let codes_row: Vec<(&str, &str)> = vec![("fq4", "fq4"); cfg.experts];
            write_routed_code_fixture(
                dir.path(),
                cfg.hidden,
                cfg.moe_intermediate,
                &[&codes_row, &codes_row, &codes_row, &codes_row],
            )?;
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            let partial_layers: Vec<usize> = engine
                .list
                .layers
                .iter()
                .filter(|l| l.routed)
                .map(|l| l.layer)
                .collect();
            ensure!(!partial_layers.is_empty(), "small fixture must have routed layers");
            let half = (cfg.experts / 2).max(1);
            let resident: Vec<usize> = (0..half).collect();

            let mut rtx_layers = Vec::new();
            let mut expert_codes = BTreeMap::new();
            for &layer_id in &partial_layers {
                let prefix = format!("model.layers.{layer_id}.mlp");
                let staged = plan_partial_routed_layer_staging(
                    &view,
                    &prefix,
                    1,
                    0,
                    false,
                    false,
                    ExpertTileOrder::InputMajor,
                    &resident,
                )?;
                rtx_layers.push((layer_id, staged));
                expert_codes.insert(layer_id, vec![(4u32, 4u32); cfg.experts]);
            }
            let refs: Vec<&_> = rtx_layers.iter().map(|(_, s)| s).collect();
            let arena_layout = cuteafd_loader_placement::formats::fitq2::rank_arena_layout(0, "fitq2", &refs)?;
            let split = Fitq2SplitWorkSizing::compute(
                engine.layout.decode_rows,
                cfg.hidden,
                cfg.topk,
                cfg.experts,
                partial_layers.len(),
            )?;
            let online = (mode == "on").then(|| {
                let sizing = OnlinePullPlanSizing::compute_with_tp(
                    &view,
                    cfg.hidden,
                    cfg.moe_intermediate,
                    cfg.experts,
                    true,
                    4,
                    2,
                    partial_layers.len(),
                )
                .unwrap();
                Fitq2OnlineCacheAdmission { sizing, expert_codes, start: Default::default() }
            });
            let specs = cuteafd_loader_placement::placement::expert_cache::fitq2_startup_layer_specs(
                &view,
                &partial_layers
                    .iter()
                    .map(|&l| (l, format!("model.layers.{l}.mlp"), 1u8, false))
                    .collect::<Vec<_>>(),
                1,
                0,
            )?;
            let plan = cuteafd_core::expert_cache::plan_balanced_static_startup_fill(
                &specs,
                &cuteafd_core::expert_cache::StartupFillBudget {
                    boundary: if mode == "on" {
                        ExpertSwapBoundary::On
                    } else {
                        ExpertSwapBoundary::Static
                    },
                    cache_bytes: 64 << 20,
                    per_layer_local_cap: cuteafd_core::expert_cache::V1_MAX_LOCAL_SLOTS_PER_LAYER,
                    arena_alignment_bytes: 256,
                    exec_workspace_bytes: 0,
                    decode_lanes: 1,
                    split_work_bytes: 0,
                },
                None,
            )?;
            let cache = Fitq2PartialCacheAdmission {
                plan,
                rtx_layers,
                partial_layer_ids: partial_layers.clone(),
                arena_layout,
                card1: None,
                spark_pool_mode: cuteafd_core::expert_cache::SparkPoolMode::Complete,
                workspace_rows: engine.layout.decode_rows,
                card_workspace: [4096, 4096],
                card_scratch: vec![4096],
                split,
                online,
                saved_use: None,
                reference_off_onboard_layers: 0,
                reference_off_arena_bytes: 0,
            };

            // Verify `OnlineStepDriver::start` filters complete layers (`253152d6ee`) cleanly!
            if mode == "on" {
                let complete = plan_routed_layer_staging_ep(
                    &view,
                    &format!("model.layers.{}.mlp", partial_layers[0]),
                    1,
                    0,
                    1,
                    0,
                    false,
                    false,
                    ExpertTileOrder::InputMajor,
                )?;
                let mut host_bits = vec![0u8; 256];
                let mut skip_map = BTreeMap::from([(partial_layers[0], (0usize, true))]);
                let driver = OnlineStepDriver::start(
                    "Ling-3.3",
                    rig.library_arc,
                    0,
                    cfg.experts,
                    &[(partial_layers[0], &complete, 0)],
                    cache.spark_pool_mode,
                    cache.online.as_ref().unwrap(),
                    &[],
                    |_| Ok(None),
                    Vec::new(),
                    &mut host_bits,
                    &mut skip_map,
                )?;
                assert!(
                    driver.is_none(),
                    "OnlineStepDriver::start must return None when all cached layers are complete (253152d6ee)"
                );
            }

            let mut fake_allocs: Vec<Allocation<'_>> = Vec::new();
            let mut targets: BTreeMap<usize, Fitq2LayerDeviceTarget> = BTreeMap::new();
            if mode == "on" {
                for &(layer_id, ref staging) in &cache.rtx_layers {
                    if staging.resident_experts.is_none() {
                        continue;
                    }
                    let layout = residency_for_fitq2_layer(V41Exl3Layer::Backbone(layer_id), staging)?;
                    let desc_bytes = staging.descriptor_map.len() * 4;
                    let desc = Allocation::new(device, desc_bytes.max(256), TEST)?;
                    let dummy = Allocation::new(device, 256, TEST)?;
                    let dummy_buf = Buffer { bytes: 1 << 20, ..dummy.buffer };
                    let num_tiers = layout.tiers.len();
                    targets.insert(
                        layer_id,
                        Fitq2LayerDeviceTarget {
                            layer_id,
                            world: 1,
                            rank: 0,
                            hidden: cfg.hidden,
                            global_intermediate: cfg.moe_intermediate,
                            local_intermediate: cfg.moe_intermediate,
                            intermediate_offset: 0,
                            experts: cfg.experts,
                            gated: true,
                            tile_order: ExpertTileOrder::InputMajor,
                            tiers: layout.tiers.clone(),
                            projection_counts: layout.projection_counts.clone(),
                            descriptor_map: Buffer { bytes: desc_bytes, ..desc.buffer },
                            ragged_map: None,
                            gate_suh: Some(dummy_buf),
                            up_suh: dummy_buf,
                            down_svh: dummy_buf,
                            intermediate_rotations: dummy_buf,
                            tier_w13: vec![dummy_buf; num_tiers],
                            tier_w2: vec![dummy_buf; num_tiers],
                            tier_w13_srow: vec![dummy_buf; num_tiers],
                            tier_w2_srow: vec![dummy_buf; num_tiers],
                        },
                    );
                    fake_allocs.push(desc);
                    fake_allocs.push(dummy);
                }
            }

            let partial = PartialExpertCache::new(
                "Ling-3.3",
                rig.library_arc,
                device,
                cfg.experts,
                engine.layout.decode_rows,
                &cache,
                &[],
                |layer_id| Ok(targets.get(&layer_id).cloned()),
                vec![Box::new(0u8)],
            )?;
            assert_eq!(partial.has_online(), mode == "on");
            rig.backend.host().recorded = None;
            rig.backend.host().onboard = BTreeSet::new();
            rig.backend.host().install_test_partial_cache(partial);

            // Seed route IDs `[0, 1, ..., experts-1]` on decode wave 0 & prefill wave 1:
            // with topk=8, experts=16, resident=0..8: row 0 is all hot (mask=0x00), row 1 is all cold (mask=0xFF)!
            let decode_ids_buf = engine.buffer(0, 0, Buf::RouteIds)?;
            let decode_w_buf = engine.buffer(0, 0, Buf::RouteWeights)?;
            let prefill_ids_buf = engine.buffer(0, 1, Buf::RouteIds)?;
            let prefill_w_buf = engine.buffer(0, 1, Buf::RouteWeights)?;
            let route_ids_bytes: Vec<u8> = (0..(decode_ids_buf.bytes / 4) as u32)
                .map(|i| i % cfg.experts as u32)
                .flat_map(u32::to_ne_bytes)
                .collect();
            let route_w_bytes: Vec<u8> = (0..(decode_w_buf.bytes / 4))
                .map(|_| 0.125f32)
                .flat_map(f32::to_ne_bytes)
                .collect();
            device.run(|| {
                device.library.copy_h2d(decode_ids_buf, &route_ids_bytes)?;
                device.library.copy_h2d(decode_w_buf, &route_w_bytes)?;
                device.library.copy_h2d(prefill_ids_buf, &route_ids_bytes)?;
                device.library.copy_h2d(prefill_w_buf, &route_w_bytes)?;
                Ok(())
            })?;

            let wire_row = cfg.hidden + cfg.hidden / 32;
            let reduce = bind_reply_reduce(rig.programs)?;
            let mock = MockExchange::new_with_masks(
                rig.library_arc,
                device.id,
                engine.waves(),
                engine.prefill_rows.max(engine.layout.decode_rows),
                cfg.hidden * 2,
                cfg.topk,
                wire_row,
                true,
                false,
                Some(reduce),
            )?;
            rig.backend.host().test_exchange = Some(mock);

            let mut pages = rig.pages;
            let alloc_pages = pages.alloc(4).map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut req = rig.backend.placement(alloc_pages, 0);

            // A) Prefill stays 100% UNMASKED.
            rig.backend.prefill_device(&mut req, &vec![10u32; 8], 1, &pages)?;
            let prefill_waves = rig.backend.host().test_exchange.as_ref().unwrap().take_captured();
            assert!(!prefill_waves.is_empty());
            assert!(
                prefill_waves
                    .iter()
                    .all(|w| (w.header.flags & EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES) == 0),
                "{mode}: prefill must stay 100% unmasked"
            );

            // B) Decode emits MASKED waves with exact cold bitmasks:
            //    - `static`: resident=0..8 -> row 0 [0..8] all hot (0x00), row 1 [8..16] all cold (0xFF).
            //    - `on`: `OnlineStepDriver::start` reserves `k_stage = 2` free slots from the top of
            //      `0..8` (unmapping experts 6, 7 in `host_bitsets`) -> row 0 has bits 6,7 cold (0xC0),
            //      row 1 all cold (0xFF)!
            rig.backend.score_device(&mut [(&mut req, &[11, 12])], &pages)?;
            let decode_waves = rig.backend.host().test_exchange.as_ref().unwrap().take_captured();
            assert!(!decode_waves.is_empty());
            let masked_count = decode_waves
                .iter()
                .filter(|w| (w.header.flags & EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES) != 0)
                .count();
            assert_eq!(masked_count, partial_layers.len());
            let expected_row0_mask = if mode == "on" {
                let k_stage = cache.online.as_ref().unwrap().sizing.k_stage;
                assert_eq!(k_stage, 2);
                ((1u32 << k_stage) - 1) << (half - k_stage)
            } else {
                0x00u32
            };
            for w in &decode_waves {
                let masks = w.route_masks.as_ref().expect("masked decode wave must carry route_masks");
                assert_eq!(masks.as_slice(), &[expected_row0_mask, 0xFFu32], "{mode}: exact hot/cold split masks");
            }

            // B2) A decode set (#1718) comes with the step behind the next boundary, only for the layer it was asked for, and
            //     a round holds the old one. Prefill keeps its whole waves.
            if mode == "on" {
                let mut decoded = |set: Option<u64>, row0: u32| -> Result<()> {
                    if let Some(set) = set {
                        rig.backend.host().online_expert_cache_mut().unwrap().set_decode_on_card(partial_layers[0], &[set])?;
                    }
                    // The boundary lies behind the step.
                    rig.backend.score_device(&mut [(&mut req, &[11, 12])], &pages)?;
                    let waves = rig.backend.host().test_exchange.as_ref().unwrap().take_captured();
                    assert_eq!(waves.len(), partial_layers.len());
                    for wave in waves {
                        let row0 = if wave.header.layer_id as usize == partial_layers[0] { row0 } else { expected_row0_mask };
                        assert_eq!(wave.route_masks.unwrap(), [row0, 0xFF], "asked for {set:?}, layer {}", wave.header.layer_id);
                    }
                    Ok(())
                };
                decoded(Some(0b0101), 0xC0)?;
                decoded(None, 0xFA)?;
                rig.backend.begin_expert_round()?;
                decoded(Some(0), 0xFA)?;
                decoded(None, 0xFA)?;
                rig.backend.end_expert_round();
                rig.backend.tick_experts()?;
                decoded(None, 0xFF)?;
                decoded(Some(u64::MAX), 0xFF)?;
                decoded(None, 0xC0)?;
                rig.backend.host().online_expert_cache_mut().unwrap().set_decode_on_card(partial_layers[0], &[0])?;
                rig.backend.tick_experts()?;
                let whole = rig.backend.prefill_device(&mut req, &[10u32; 8], 1, &pages).map(|_| ())
                    .and_then(|()| Ok(rig.backend.host().test_exchange.as_ref().unwrap().take_captured()))?;
                assert!(!whole.is_empty() && whole.iter().all(|wave| wave.route_masks.is_none()));
            } else {
                assert!(rig.backend.host().online_expert_cache_mut().is_none(), "the share of a fixed map is fixed too");
            }

            // C) Option C3 (`#1520` Step 4): `on` mode no longer refuses speculative verify because
            //    of online paging (only missing drafter refuses here), and round pin/pump/unpin work cleanly.
            if mode == "on" {
                rig.backend.begin_expert_round()?;
                rig.backend.pump_expert_transfers()?;
                rig.backend.end_expert_round();
                let err = rig
                    .backend
                    .verify_device(&mut [(&mut req, &[13])], true, &pages)
                    .unwrap_err()
                    .to_string();
                assert!(err.contains("has no drafter"), "{mode}: unexpected error {err}");
            }

            rig.backend.host().test_exchange = None;
            rig.backend.host().clear_test_partial_cache();
            drop(fake_allocs);
            Ok(())
        })?;
    }

    // Verify BOTH `begin_online_expert_step()` AND `tick_online_expert_cache()` errors in
    // `score_device` and `accept` route through `Backend::guarded(...)`, marking the backend failed
    // (`"Ling-3.3 has stopped after an error"`) and draining cleanly so the engine cannot be reused!
    for path in ["begin_step", "score_device", "accept"] {
        let setup = Setup {
            gpus: 1,
            waves: 1,
            plan: |_, planned| planned,
            marks: MARKS,
            sparks: &[],
            kv: MlaKvLayout::Fp8,
        };
        on_cards(setup, |rig| {
            rig.backend.require_live()?;
            let needle = format!("injected online cache failure in {path}");
            if path == "begin_step" {
                rig.backend.host().fail_next_online_begin = Some(needle.clone());
            } else {
                rig.backend.host().fail_next_online_tick = Some(needle.clone());
            }
            let err = if path == "begin_step" || path == "score_device" {
                let mut pages = rig.pages;
                let alloc = pages.alloc(2).map_err(|e| anyhow::anyhow!("{e}"))?;
                let mut req = rig.backend.placement(alloc, 0);
                rig.backend
                    .score_device(&mut [(&mut req, &[11])], &pages)
                    .unwrap_err()
                    .to_string()
            } else {
                rig.backend.accept(&mut [], false).unwrap_err().to_string()
            };
            assert!(err.contains(&needle), "{path}: unexpected error {err}");
            let dead = rig.backend.require_live().unwrap_err().to_string();
            assert!(
                dead.contains("Ling-3.3 has stopped after an error"),
                "{path}: backend must be marked failed after {path} error, got: {dead}"
            );
            Ok(())
        })?;
    }
    Ok(())
}

/// `#1571` live bug regression on Ling-3.3 (`pinned_layers > 0`, `workspace_rows = most_rows()`
/// binding `m256-a8` `fitq_ws_a8` across both `Unclamped` and `Clamp10` packages):
/// 1. Mixed `[Backbone(4) whole, Backbone(14) partial 0..60, Backbone(64) partial 0..60]` succeeds
///    through BOTH `experts::mount_card_partial` AND `experts::adopt_card_partial` (SparkNest push)
///    when resident experts `0..60` share one `sign_in` and uncached slots `60..511` are zeroed.
/// 2. Decode launches (`rows = 1, 64`) succeed on all three layers; `A8Prefill` (`rows = 256`)
///    succeeds on pinned whole `Backbone(4)` and fails closed on partial `Backbone(14)` and
///    `Backbone(64)`.
/// 3. Negative fail-closed check: when two *resident* experts on partial `Backbone(14)` have
///    differing SUH rows, `adopt_card_partial` fails closed with the `one-SUH` error.
#[test]
fn ling33_pinned_plus_partial_a8_prefill_bind_succeeds_for_uniform_and_fails_closed_for_ragged_residents()
-> Result<()> {
    use crate::shared::{
        experts::rtx::exl3::fitq2::RtxRoutedPreflight,
        memory::{
            device::Stream,
            push_fitq2::RoutedPush,
            weight_arena::{ArenaLayout, ExpectedCoverage, LoadingArena},
        },
    };
    use cuteafd_core::ExpertGeometry;
    use cuteafd_ffi::expert_usage::UsagePhase;
    use cuteafd_loader_ling33::families::ling33::{
        catalog::Catalog,
        routed::{GEOMETRY, RoutedBank, RoutedRequest},
    };
    use cuteafd_loader_placement::{
        formats::fitq2::{plan_routed_layer_staging, rank_arena_layout},
        plan::{fitq_decode, fitq_prefill},
        push_load::{
            builder::{Builder, test_helpers::land},
            namespace,
        },
    };

    const WS_ROWS: usize = 256;
    if let Err(set) = cuteafd_core::set_expert_geometry(GEOMETRY) {
        ensure!(set == GEOMETRY, "geometry {set:?}");
    }

    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.immediate_copies(&library)?;
    fixture.configure_memory(&library, 0, 96 << 30)?;
    let device = Device { library: &library, id: 0 };

    let pkg_dir = tempfile::tempdir_in(fixture.directory())?;
    testing::write_stock_package(pkg_dir.path(), testing::dense_code_4bpw, testing::expert_code_2bpw, |_| {});
    let view = CheckpointView::select(pkg_dir.path(), CoreView::Original)?;
    let catalog = Catalog::open(&view)?;
    let routed = catalog.routed_programs(&view)?;

    let build = tempfile::tempdir_in(fixture.directory())?;
    let programs = testing::write_routed_packages(build.path(), routed, &[1], &[2], true);
    let bank = RoutedBank::open(
        &view,
        &catalog,
        &RoutedRequest {
            programs: &programs,
            cards: 1,
            sparks: 0,
            rows: WS_ROWS,
            decode_rows: 64,
            prefill: fitq_prefill::Request::Auto,
            decode: fitq_decode::Request::AUTO,
        },
    )?;
    assert_eq!(bank.programs.prefill, fitq_prefill::Policy::Int8);
    let _modules = install_card_programs(&bank)?;

    // Build unified card staging: Backbone(4) pinned whole, Backbone(14) partial 0..60 (Unclamped),
    // Backbone(64) partial 0..60 (Clamp10 — all layers in Clamp10 package are partial!).
    let selected: Vec<usize> = (0..60).collect();
    let layer4 = plan_routed_layer_staging(
        &view,
        "model.layers.4.mlp",
        1,
        0,
        false,
        true,
        bank.tile_order,
    )?;
    let layer14 = plan_partial_routed_layer_staging(
        &view,
        "model.layers.14.mlp",
        1,
        0,
        false,
        true,
        bank.tile_order,
        &selected,
    )?;
    let layer64 = plan_partial_routed_layer_staging(
        &view,
        "model.layers.64.mlp",
        1,
        0,
        false,
        true,
        bank.tile_order,
        &selected,
    )?;
    assert!(!layer4.is_partial_residency());
    assert!(layer14.is_partial_residency() && layer64.is_partial_residency());

    let layers = vec![(4usize, layer4), (14, layer14), (64, layer64)];
    let packages = bank.card_packages(&catalog.cfg);
    let check = RtxRoutedPreflight::check_packages(
        &view,
        &packages,
        [0, 1],
        0,
        WS_ROWS,
        bank.programs,
        bank.tile_order,
        &layers,
        usize::MAX,
    )?;
    let card = experts::CardExperts { layers: layers.clone(), check };

    // 1) Direct mount path (`mount_card_partial`) must bind m256-a8 without crashing on row 60.
    let mut mounted_lane = experts::mount_card_partial(device, &view, &bank, card.clone(), WS_ROWS)?;
    let stream = Stream::new(device)?;
    let plane = |bytes: usize| Allocation::new(device, WS_ROWS * bytes, TEST);
    let (wire, ids, weights) = (
        plane(ExpertGeometry::LING33_UNCLAMPED.hidden as usize * 33 / 32)?,
        plane(32)?,
        plane(32)?,
    );
    let routes = Routes { ids: ids.buffer.ptr, weights: weights.buffer.ptr };
    // Decode succeeds on pinned whole layer 4 AND both partial layers 14 and 64.
    for layer in [4usize, 14, 64] {
        for rows in [1usize, 64] {
            // SAFETY: live device buffers covering `WS_ROWS` on idle startup stream.
            device.run(|| unsafe {
                mounted_lane.enqueue_phase(
                    UsagePhase::Decode,
                    layer,
                    rows,
                    ExpertInput::Fp8K32(wire.buffer.ptr),
                    routes,
                    stream.raw,
                    &mut || (),
                )
            })?;
            stream.drain()?;
        }
    }
    // Prefill (`m256-a8` `fitq_ws_a8`) succeeds on pinned whole layer 4.
    // SAFETY: live device buffers covering `WS_ROWS` on idle startup stream.
    device.run(|| unsafe {
        mounted_lane.enqueue_phase(
            UsagePhase::Prefill,
            4,
            WS_ROWS,
            ExpertInput::Fp8K32(wire.buffer.ptr),
            routes,
            stream.raw,
            &mut || (),
        )
    })?;
    stream.drain()?;
    // Prefill (`m256-a8` `fitq_ws_a8`) MUST fail closed on partial layers 14 and 64!
    for partial_layer in [14usize, 64] {
        // SAFETY: live device buffers covering `WS_ROWS` on idle startup stream.
        let err = device
            .run(|| unsafe {
                mounted_lane.enqueue_phase(
                    UsagePhase::Prefill,
                    partial_layer,
                    WS_ROWS,
                    ExpertInput::Fp8K32(wire.buffer.ptr),
                    routes,
                    stream.raw,
                    &mut || (),
                )
            })
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("FITQ WS A8 prefill cannot launch on partial-residency layer")
                && err.contains(&format!("Backbone({partial_layer})")),
            "layer {partial_layer}: unexpected error {err}"
        );
    }
    drop((wire, ids, weights, mounted_lane));

    // 2) SparkNest push path (`adopt_card_partial`, exact live `#1571` stack trace).
    let plan_vec: Vec<_> = layers.iter().map(|(_, p)| p.clone()).collect();
    let plan_refs: Vec<&_> = plan_vec.iter().collect();
    let push = RoutedPush::new(&plan_refs, 0)?;
    let (device_bytes, tail) = (push.device_bytes(), push.tail_bytes());
    let weight_layout = rank_arena_layout(device.id, "fitq2", &plan_refs)?;
    let named_layout = ArenaLayout::new([device_bytes], device_bytes)?
        .with_validation(tail, tail)?
        .with_weights(weight_layout.clone())?;
    crate::shared::placement::fitq2_fixture::mark_namespace(pkg_dir.path())?;
    let (root, _) = namespace(pkg_dir.path())?;
    let mut builder = Builder::new(&root, vec![(device_bytes + tail) as u64]);
    push.append(&mut builder, pkg_dir.path())?;
    let checked = builder.finish()?;
    let image = land(&checked, &root).pop().context("no rank")?;

    let build_ready_arena = || -> Result<crate::shared::memory::weight_arena::ReadyArena<'_>> {
        let mut arena = LoadingArena::new(
            device,
            named_layout.clone(),
            ExpectedCoverage::from_plan(&checked, 0)?,
            ArenaTag::experts("experts/rtx-onboard"),
        )?;
        // SAFETY: `image` and `arena` outlive the stream drain below.
        device.run(|| unsafe {
            library.copy_h2d_async(arena.destination(0, device_bytes)?, &image[..device_bytes], stream.raw)
        })?;
        stream.drain()?;
        for entry in &checked.plan.entries {
            let pattern = &checked.plan.patterns[entry.pattern as usize];
            for (_, dst) in pattern.runs() {
                let at = entry.dst_base + dst;
                if at < device_bytes as u64 {
                    arena.copied(at, pattern.run as u64)?;
                } else {
                    arena.copy_validation(at, &image[at as usize..at as usize + pattern.run as usize])?;
                }
            }
        }
        push.initialize(arena.done()?, push.pinned_bytes())
    };

    let ready = build_ready_arena()?;
    let adopted = experts::adopt_card_partial(device, &view, &bank, card.clone(), ready, WS_ROWS)?;
    assert_eq!(adopted.layers(), &[4, 14, 64]);
    drop(adopted);

    // 3) Negative fail-closed test: verify resident row 0 is populated (+1.0 = 0x3c00) and uncached
    //    row 60 is zeroed (0x0000), then flip resident expert 1's `gate_suh` row in partial layer 14
    //    to -1.0 (0xbc00), simulating mismatched per-expert `sign_in` between resident rows 0 and 1;
    //    `adopt_card_partial` MUST fail closed with the `one-SUH` error!
    let ragged_ready = build_ready_arena()?;
    let gate_suh_view = weight_layout
        .view("model.layers.14.mlp.gate_suh")
        .context("missing layer 14 gate_suh view")?;
    let row_bytes = catalog.cfg.hidden * 2;
    let base = ragged_ready.allocation_buffer();
    let read_u16 = |offset: usize| -> Result<u16> {
        let mut buf = [0u8; 2];
        let src = Buffer {
            // SAFETY: `offset..offset+2` lies within the live `gate_suh` view.
            ptr: unsafe { base.ptr.cast::<u8>().add(gate_suh_view.offset() + offset).cast() },
            bytes: 2,
            ..base
        };
        device.run(|| library.copy_d2h_quiescent(&mut buf, src))?;
        Ok(u16::from_le_bytes(buf))
    };
    let row0_val = read_u16(0)?;
    assert!(
        row0_val == 0x3c00 || row0_val == 0xbc00,
        "resident row 0 must hold unpacked F16 sign, got {row0_val:#06x}"
    );
    assert_eq!(read_u16(60 * row_bytes)?, 0x0000, "uncached row 60 must be zeroed");
    let flipped = if row0_val == 0x3c00 { 0xbc00u16 } else { 0x3c00u16 };
    let row1_dst = Buffer {
        // SAFETY: row 1 (`row_bytes..2*row_bytes`) lies within the live `gate_suh` view.
        ptr: unsafe { base.ptr.cast::<u8>().add(gate_suh_view.offset() + row_bytes).cast() },
        bytes: 2,
        ..base
    };
    device.run(|| library.copy_h2d(row1_dst, &flipped.to_le_bytes()))?;
    let err = format!(
        "{:#}",
        experts::adopt_card_partial(device, &view, &bank, card, ragged_ready, WS_ROWS)
            .err()
            .context("mismatched resident SUH rows on partial Backbone(14) must fail closed")?
    );
    assert!(
        err.contains("Backbone(14)")
            && err.contains("gate SUH row 1 differs from gate row 0")
            && err.contains("sign_in")
            && err.contains("EXL3_PREFILL=exact"),
        "unexpected error for ragged resident SUH: {err}"
    );
    Ok(())
}

/// `#1571` OCR Review `#5619` regression: `prime_programs` on a dual-package Ling-3.3 lane where
/// `Unclamped` mixes pinned whole (`Backbone(4)`) and partial (`Backbone(14)`) layers while
/// `Clamp10` (`Backbone(64)`) is **all-partial** (including with cold expert 0):
/// - Under `EXL3_PREFILL=auto` (FITQ WS A8):
///   - `Unclamped` selects whole `Backbone(4)` and primes EVERY decode AND FITQ WS A8 prefill
///     capacity.
///   - All-partial `Clamp10` selects partial `Backbone(64)` and primes EVERY decode capacity while
///     cleanly skipping FITQ WS A8 prefill capacities (zero native launches on `m256-a8`, no crash at
///     the `launch_rows_into` guard).
///   - When BOTH packages are all-partial (e.g. `[14 partial, 64 partial]` with cold expert 0),
///     `prime_programs` still primes decode on both packages and skips FITQ WS A8 prefill on both.
/// - Under `EXL3_PREFILL=exact` (A16 prefill):
///   - All-partial `Clamp10` has no FITQ WS A8 capacities, so `prime_programs` primes every decode
///     and A16 prefill capacity cleanly.
/// - With split prefill admitted for the partial layers (#1645) they prime FITQ WS A8 as well: every capacity.
#[test]
fn ling33_prime_programs_skips_ws_a8_prefill_on_all_partial_clamp10_package() -> Result<()> {
    use crate::shared::{
        experts::{
            exl3::execution::Exl3Prefill,
            rtx::{
                exl3::fitq2::{fixture::write_slot_programs, RtxRoutedPreflight},
                prime_programs,
            },
        },
        memory::device::Stream,
    };
    use cuteafd_core::{Exl3RowPolicy, ExpertGeometry};
    use cuteafd_ffi::expert_usage::UsagePhase;
    use cuteafd_loader_ling33::families::ling33::{
        catalog::Catalog,
        routed::{package_name, ActivationClass, GEOMETRY, RoutedBank, RoutedRequest},
    };
    use cuteafd_loader_placement::{
        formats::fitq2::plan_routed_layer_staging,
        plan::{fitq_decode, fitq_prefill},
    };

    const WS_ROWS: usize = 256;
    if let Err(set) = cuteafd_core::set_expert_geometry(GEOMETRY) {
        ensure!(set == GEOMETRY, "geometry {set:?}");
    }

    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.immediate_copies(&library)?;
    fixture.configure_memory(&library, 0, 96 << 30)?;
    let device = Device { library: &library, id: 0 };
    let stream = Stream::new(device)?;

    let pkg_dir = tempfile::tempdir_in(fixture.directory())?;
    testing::write_stock_package(
        pkg_dir.path(),
        testing::dense_code_4bpw,
        testing::expert_code_2bpw,
        |_| {},
    );
    let view = CheckpointView::select(pkg_dir.path(), CoreView::Original)?;
    let catalog = Catalog::open(&view)?;
    let routed = catalog.routed_programs(&view)?;

    let plane = |bytes: usize| Allocation::new(device, WS_ROWS * bytes, TEST);
    let (wire, ids, weights) = (
        plane(ExpertGeometry::LING33_UNCLAMPED.hidden as usize * 33 / 32)?,
        plane(32)?,
        plane(32)?,
    );
    let routes = Routes { ids: ids.buffer.ptr, weights: weights.buffer.ptr };

    // Use cold expert 0 on partial layers to prove priming never depends on resident row 0.
    let cold0_selected = [5usize, 17, 42];
    for (prefill_req, expect_ws_a8, split_prefill) in [
        (fitq_prefill::Request::Auto, true, false),
        (fitq_prefill::Request::Exact, false, false),
        (fitq_prefill::Request::Auto, true, true),
    ] {
        let build = tempfile::tempdir_in(fixture.directory())?;
        let programs = testing::write_routed_packages(build.path(), routed, &[1], &[2], true);
        if !expect_ws_a8 {
            // `write_routed_packages` seeds A8 prefill manifests; add exact A16 prefill manifests
            // so `EXL3_PREFILL=exact` resolves and exercises non-WS-A8 prefill priming.
            let exact_programs = fitq_decode::RoutedPrograms {
                prefill: fitq_prefill::Policy::Exact,
                decode: fitq_prefill::Policy::Int8,
                c6_decode: false,
            };
            for class in ActivationClass::ALL {
                let dir = build
                    .path()
                    .join("exl3")
                    .join(package_name(class, routed))
                    .join("rtx-tp1");
                write_slot_programs(
                    &dir,
                    class.geometry(),
                    1,
                    routed.class,
                    Default::default(),
                    exact_programs,
                    false,
                    WS_ROWS,
                )?;
                if class == ActivationClass::Clamp10 {
                    for cap in exact_programs
                        .capacities(Exl3RowPolicy::for_geometry(GEOMETRY), WS_ROWS)?
                    {
                        let record = dir.join(exact_programs.export(cap)).join("v41_exl3.json");
                        let mut manifest: serde_json::Value =
                            serde_json::from_slice(&std::fs::read(&record)?)?;
                        manifest["activation"] = "silu_post_clamp".into();
                        std::fs::write(&record, serde_json::to_vec(&manifest)?)?;
                    }
                }
            }
        }
        let bank = RoutedBank::open(
            &view,
            &catalog,
            &RoutedRequest {
                programs: &programs,
                cards: 1,
                sparks: 0,
                rows: WS_ROWS,
                decode_rows: 64,
                prefill: prefill_req,
                decode: fitq_decode::Request::AUTO,
            },
        )?;
        assert_eq!(bank.programs.prefill == fitq_prefill::Policy::Int8, expect_ws_a8);
        let capacities = bank
            .programs
            .capacities(Exl3RowPolicy::for_geometry(GEOMETRY), WS_ROWS)?;
        let decode_caps: Vec<u32> = capacities
            .iter()
            .copied()
            .filter(|&c| c <= Exl3Prefill::DECODE_ROWS)
            .collect();
        assert!(!decode_caps.is_empty());
        assert!(capacities.contains(&(WS_ROWS as u32)));
        let modules = install_card_programs(&bank)?;

        let layer4 = plan_routed_layer_staging(
            &view,
            "model.layers.4.mlp",
            1,
            0,
            false,
            true,
            bank.tile_order,
        )?;
        let mut layer14 = plan_partial_routed_layer_staging(
            &view,
            "model.layers.14.mlp",
            1,
            0,
            false,
            true,
            bank.tile_order,
            &cold0_selected,
        )?;
        let mut layer64 = plan_partial_routed_layer_staging(
            &view,
            "model.layers.64.mlp",
            1,
            0,
            false,
            true,
            bank.tile_order,
            &cold0_selected,
        )?;
        for layer in [&mut layer14, &mut layer64] {
            layer.layer_wide.as_mut().unwrap().split_prefill = split_prefill;
        }
        let skips_ws_a8 = expect_ws_a8 && !split_prefill;
        let packages = bank.card_packages(&catalog.cfg);

        // Case A: Unclamped mixes whole layer 4 + partial layer 14; Clamp10 is all-partial layer 64.
        let mixed_layers = vec![(4usize, layer4), (14, layer14.clone()), (64, layer64.clone())];
        let cache_layers = mixed_layers.clone();
        let mixed_check = RtxRoutedPreflight::check_packages(
            &view,
            &packages,
            [0, 1],
            0,
            WS_ROWS,
            bank.programs,
            bank.tile_order,
            &mixed_layers,
            usize::MAX,
        )?;
        let mut mixed_lane = experts::mount_card_partial(
            device,
            &view,
            &bank,
            experts::CardExperts { layers: mixed_layers, check: mixed_check },
            WS_ROWS,
        )?;
        assert_eq!(mixed_lane.prime_layers(), vec![4, 64]);
        let l4_steps = mixed_lane.prime_steps_for_layer(4, WS_ROWS);
        let l64_steps = mixed_lane.prime_steps_for_layer(64, WS_ROWS);
        assert!(l4_steps.iter().any(|&(phase, _)| phase == UsagePhase::Prefill));
        assert_eq!(
            l64_steps.iter().any(|&(phase, _)| phase == UsagePhase::Prefill),
            !skips_ws_a8,
            "prefill_req={prefill_req:?} split_prefill={split_prefill}: Clamp10 partial layer 64 prime_steps={l64_steps:?}"
        );
        for module in modules.iter().flatten() {
            Fixture::take_exl3_launches(module)?;
        }
        // SAFETY: live device buffers covering `WS_ROWS` on idle startup stream.
        device.run(|| unsafe {
            prime_programs(
                &mut mixed_lane,
                ExpertInput::Fp8K32(wire.buffer.ptr),
                routes,
                WS_ROWS,
                stream.raw,
            )
        })?;
        stream.drain()?;
        let launched = |pkg: usize| -> Result<Vec<u32>> {
            capacities
                .iter()
                .zip(&modules[pkg])
                .filter_map(|(&cap, module)| {
                    match Fixture::take_exl3_launches(module) {
                        Ok(records) => {
                            let core = records.iter().any(|l| l.kind == 'c');
                            let sum = records.iter().any(|l| l.kind == 's');
                            if core && sum {
                                Some(Ok(cap))
                            } else if records.is_empty() {
                                None
                            } else {
                                Some(Err(anyhow::anyhow!(
                                    "pkg {pkg} m{cap}: partial launches {records:?}"
                                )))
                            }
                        }
                        Err(e) => Some(Err(e)),
                    }
                })
                .collect()
        };
        assert_eq!(
            launched(0)?,
            capacities,
            "prefill_req={prefill_req:?}: Unclamped (whole layer 4) must prime every capacity"
        );
        assert_eq!(
            launched(1)?,
            if skips_ws_a8 { decode_caps.clone() } else { capacities.clone() },
            "prefill_req={prefill_req:?} split_prefill={split_prefill}: all-partial Clamp10 (layer 64) must prime decode, and WS A8 prefill only when split"
        );
        drop(mixed_lane);

        // Case A2 (#1659): the same layers as the expert cache binds them. Clamp10 comes without the programs it never
        // runs and without their workspace, in the plan and in the lane.
        let cache_packages = bank.cache_packages(&catalog.cfg, &cache_layers);
        assert_eq!(cache_packages.iter().map(|package| package.decode_only).collect::<Vec<_>>(), [false, skips_ws_a8]);
        let check = |packages: &[cuteafd_core::ExpertPackage]| RtxRoutedPreflight::check_packages(
            &view, packages, [0, 1], 0, WS_ROWS, bank.programs, bank.tile_order, &cache_layers, usize::MAX);
        let cache_check = check(&cache_packages)?;
        let classes = bank.card_classes(&catalog.cfg,
            cache_layers.iter().map(|(layer, plan)| (*layer, plan.runs_ws_a8_prefill())));
        assert_eq!(cache_check.workspace.requests, bank.card_workspace_for_rows(&classes, WS_ROWS)?);
        let every_program = bank.card_workspace_for(&ActivationClass::ALL)?;
        assert_eq!(cache_check.workspace.requests[1], every_program[1]);
        assert_eq!(cache_check.workspace.requests[0] < every_program[0], skips_ws_a8);
        let mut wrong = cache_packages.clone();
        wrong[0].decode_only = true;
        assert!(format!("{:#}", check(&wrong).unwrap_err()).contains("runs INT8 prefill on the card"));
        let mut cache_lane = experts::mount_card_partial(device, &view, &bank,
            experts::CardExperts { layers: cache_layers.clone(), check: cache_check }, WS_ROWS)?;
        assert_eq!(cache_lane.prime_steps(WS_ROWS).len(), capacities.len());
        cache_lane.group_rows(WS_ROWS)?;
        for module in modules.iter().flatten() {
            Fixture::take_exl3_launches(module)?;
        }
        // SAFETY: live device buffers covering `WS_ROWS` on idle startup stream.
        device.run(|| unsafe {
            prime_programs(&mut cache_lane, ExpertInput::Fp8K32(wire.buffer.ptr), routes, WS_ROWS, stream.raw)
        })?;
        stream.drain()?;
        assert_eq!(launched(0)?, capacities);
        assert_eq!(launched(1)?, if skips_ws_a8 { decode_caps.clone() } else { capacities.clone() });
        if skips_ws_a8 {
            // SAFETY: as above; the step is refused before it reads an operand.
            let refused = device.run(|| unsafe {
                cache_lane.enqueue_phase(UsagePhase::Prefill, 64, WS_ROWS, ExpertInput::Fp8K32(wire.buffer.ptr), routes,
                    stream.raw, &mut || {})
            });
            assert!(refused.is_err(), "a decode-only package has no program for {WS_ROWS} rows");
        }
        drop(cache_lane);

        // Case B: BOTH packages all-partial (`[14 partial, 64 partial]`, cold expert 0).
        if expect_ws_a8 {
            let partial_layers = vec![(14usize, layer14), (64, layer64)];
            let partial_check = RtxRoutedPreflight::check_packages(
                &view,
                &packages,
                [0, 1],
                0,
                WS_ROWS,
                bank.programs,
                bank.tile_order,
                &partial_layers,
                usize::MAX,
            )?;
            let mut partial_lane = experts::mount_card_partial(
                device,
                &view,
                &bank,
                experts::CardExperts { layers: partial_layers, check: partial_check },
                WS_ROWS,
            )?;
            assert_eq!(partial_lane.prime_layers(), vec![14, 64]);
            for module in modules.iter().flatten() {
                Fixture::take_exl3_launches(module)?;
            }
            // SAFETY: live device buffers covering `WS_ROWS` on idle startup stream.
            device.run(|| unsafe {
                prime_programs(
                    &mut partial_lane,
                    ExpertInput::Fp8K32(wire.buffer.ptr),
                    routes,
                    WS_ROWS,
                    stream.raw,
                )
            })?;
            stream.drain()?;
            let primed = if skips_ws_a8 { &decode_caps } else { &capacities };
            assert_eq!(launched(0)?, *primed, "all-partial Unclamped, split_prefill={split_prefill}");
            assert_eq!(launched(1)?, *primed, "all-partial Clamp10, split_prefill={split_prefill}");
            drop(partial_lane);
        }
        drop(modules);
    }
    Ok(())
}

/// Reusable CPU fixture attaching a single-Spark online `PartialExpertCache` (`#1518` ring +
/// `PullTransport` + `MockExchange`) onto a single-GPU `Rig`. Callers must clear
/// `rig.backend.host().test_exchange` and `clear_test_partial_cache()` before dropping this value.
struct SingleSparkOnlineFixture<'a> {
    obs: Arc<crate::shared::experts::cache::WaveRouteObserver>,
    first_layer: usize,
    cold_first: usize,
    cold_second: usize,
    hold_data: Arc<std::sync::atomic::AtomicBool>,
    data_seen: Arc<std::sync::atomic::AtomicBool>,
    data_done: Arc<std::sync::atomic::AtomicUsize>,
    _owned_allocs: Vec<Allocation<'a>>,
    _dir: tempfile::TempDir,
}

impl<'a> SingleSparkOnlineFixture<'a> {
    fn attach(rig: &super::scheduler::fixture::Rig<'a>) -> Result<Self> {
        use crate::shared::{
            experts::{
                cache::{build_fitq2_spark_export_spec, PullTransportClient},
                pull::{Link, Op, Stamps},
                pull_ring::{self, Catalog, Copier, Producer},
                pull_transport::{AreaMemory, PullTransport},
            },
            fitq2_staging::{stage_routed_layer, HostArenaSink},
        };
        use cuteafd_core::expert_cache::SparkPoolMode;
        use cuteafd_loader_placement::formats::fitq2_writer_fixture::write_routed_code_fixture;
        use cuteafd_loader_placement::placement::expert_cache::OnlinePullTopology;
        use std::sync::atomic::{
            AtomicBool, AtomicU64, AtomicUsize,
            Ordering::{Acquire, Release},
        };

        struct TestArena(Vec<AtomicU64>);
        impl TestArena {
            fn new() -> Self {
                Self((0..pull_ring::ARENA / 8).map(|_| AtomicU64::new(0)).collect())
            }
            fn base(&self) -> *mut u8 {
                self.0.as_ptr() as *mut u8
            }
            fn word(&self, page: usize, index: usize) -> &AtomicU64 {
                &self.0[page / 8 + index]
            }
            fn bytes(&self, offset: usize, bytes: usize) -> Vec<u8> {
                // SAFETY: CPU fixture arena bounds checked by caller and kept live for `PullTransport`.
                (0..bytes)
                    .map(|i| unsafe { self.base().add(offset + i).read_volatile() })
                    .collect()
            }
        }

        struct HostCopier {
            base: *mut u8,
            payloads: BTreeMap<(u32, u32), Vec<u8>>,
            queued: Vec<(u32, u32, usize, usize, usize)>,
            marked: usize,
        }
        // SAFETY: `base` points into the paired `Arc<TestArena>` retained in `SingleSparkLink`.
        unsafe impl Send for HostCopier {}
        impl Copier for HostCopier {
            fn copy(
                &mut self,
                layer: u32,
                expert: u32,
                from: usize,
                to: usize,
                bytes: usize,
            ) -> Result<()> {
                ensure!(to + bytes <= pull_ring::RING, "copy past ring");
                self.queued.push((layer, expert, from, to, bytes));
                Ok(())
            }
            fn mark(&mut self) -> Result<()> {
                self.marked = self.queued.len();
                Ok(())
            }
            fn done(&mut self) -> Result<bool> {
                for (layer, expert, from, to, bytes) in self.queued.drain(..self.marked) {
                    let src = &self.payloads[&(layer, expert)][from..from + bytes];
                    // SAFETY: `to + bytes <= pull_ring::RING` and `TestArena` stays live.
                    unsafe {
                        std::ptr::copy_nonoverlapping(src.as_ptr(), self.base.add(to), bytes);
                    }
                }
                self.marked = 0;
                Ok(true)
            }
        }

        struct SingleSparkLink {
            arena: Arc<TestArena>,
            producer: Producer<HostCopier>,
            heads: [u64; pull_ring::HEAD_WORDS],
            card_ptr: (*mut u8, usize),
            hold_data: Arc<AtomicBool>,
            data_seen: Arc<AtomicBool>,
            data_done: Arc<AtomicUsize>,
        }
        // SAFETY: `arena` stays owned in `self`, and `card_ptr` outlives `PullTransport` drop.
        unsafe impl Send for SingleSparkLink {}
        impl Link for SingleSparkLink {
            fn ranks(&self) -> usize {
                1
            }
            fn start(&mut self, _rank: usize, op: Op, _card: u8) -> Result<bool> {
                match op {
                    Op::Write { index, words, count } => {
                        for i in 0..count {
                            self.arena
                                .word(pull_ring::ORDERS, index + i)
                                .store(words[i], Release);
                        }
                        self.producer.step(pull_ring::BATCH)?;
                        self.producer.step(0)?;
                    }
                    Op::Head => {
                        self.producer.step(pull_ring::BATCH)?;
                        self.producer.step(0)?;
                        for i in 0..pull_ring::HEAD_WORDS {
                            self.heads[i] = self.arena.word(pull_ring::STATUS, i).load(Acquire);
                        }
                    }
                    Op::Data { slot, bytes, offset, .. } => {
                        self.data_seen.store(true, Release);
                        if self.hold_data.load(Acquire) {
                            return Ok(false);
                        }
                        let src = self.arena.bytes(slot * pull_ring::PIECE, bytes);
                        let off = usize::try_from(offset)?;
                        ensure!(off + bytes <= self.card_ptr.1, "pull data exceeds card area");
                        // SAFETY: `off + bytes <= card_ptr.1` and host-backed CPU allocation stays live.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                src.as_ptr(),
                                self.card_ptr.0.add(off),
                                bytes,
                            );
                        }
                        self.data_done.fetch_add(1, Release);
                    }
                }
                Ok(true)
            }
            fn done(&mut self, _rank: usize) -> Result<bool> {
                Ok(true)
            }
            fn head(&self, _rank: usize, index: usize) -> u64 {
                self.heads[index]
            }
            fn fail(&mut self, _reason: &str) -> bool {
                true
            }
        }

        struct DeviceAreaMemory<'a>(Allocation<'a>);
        impl AreaMemory for DeviceAreaMemory<'_> {
            fn buffer(&self) -> Buffer {
                self.0.buffer
            }
        }

        let engine = rig.backend.engine();
        let cfg = &engine.cfg;
        let device = engine.lead().stream.device;
        let dir = tempfile::tempdir()?;
        let codes_row: Vec<(&str, &str)> = vec![("fq4", "fq4"); cfg.experts];
        write_routed_code_fixture(
            dir.path(),
            cfg.hidden,
            cfg.moe_intermediate,
            &[&codes_row, &codes_row, &codes_row, &codes_row],
        )?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let partial_layers: Vec<usize> = engine
            .list
            .layers
            .iter()
            .filter(|l| l.routed)
            .map(|l| l.layer)
            .collect();
        ensure!(!partial_layers.is_empty(), "fixture must have routed layers");
        let half = (cfg.experts / 2).max(1);
        let resident: Vec<usize> = (0..half).collect();
        let first_layer = partial_layers[0];
        let cold_first = half;
        let cold_second = half + 1;

        let mut rtx_layers = Vec::new();
        let mut expert_codes = BTreeMap::new();
        let mut targets = BTreeMap::new();
        let mut owned_allocs: Vec<Allocation<'a>> = Vec::new();
        let mut catalog_layers = Vec::new();
        let mut payloads = BTreeMap::new();

        for &layer_id in &partial_layers {
            let prefix = format!("model.layers.{layer_id}.mlp");
            let staged = plan_partial_routed_layer_staging(
                &view,
                &prefix,
                1,
                0,
                false,
                false,
                ExpertTileOrder::InputMajor,
                &resident,
            )?;
            let layout = residency_for_fitq2_layer(V41Exl3Layer::Backbone(layer_id), &staged)?;
            let mut mk = |name: &str| -> Result<Buffer> {
                let bytes = staged
                    .arena_regions
                    .iter()
                    .find(|(region_name, _)| region_name == name)
                    .with_context(|| format!("missing arena region {name}"))?
                    .1;
                let alloc = Allocation::new(device, bytes.max(256), TEST)?;
                let buf = Buffer { bytes, ..alloc.buffer };
                owned_allocs.push(alloc);
                Ok(buf)
            };
            let descriptor_map = mk("descriptor_map")?;
            let gate_suh = staged.gated.then(|| mk("gate_suh")).transpose()?;
            let up_suh = mk("up_suh")?;
            let down_svh = mk("down_svh")?;
            let intermediate_rotations = mk("intermediate_rotations")?;
            let mut tier_w13 = Vec::new();
            let mut tier_w2 = Vec::new();
            let mut tier_w13_srow = Vec::new();
            let mut tier_w2_srow = Vec::new();
            for t in 0..layout.tiers.len() {
                tier_w13.push(mk(&format!("tier{t}_w13"))?);
                tier_w2.push(mk(&format!("tier{t}_w2"))?);
                tier_w13_srow.push(mk(&format!("tier{t}_w13_srow"))?);
                tier_w2_srow.push(mk(&format!("tier{t}_w2_srow"))?);
            }
            targets.insert(
                layer_id,
                Fitq2LayerDeviceTarget {
                    layer_id,
                    world: 1,
                    rank: 0,
                    hidden: cfg.hidden,
                    global_intermediate: cfg.moe_intermediate,
                    local_intermediate: cfg.moe_intermediate,
                    intermediate_offset: 0,
                    experts: cfg.experts,
                    gated: true,
                    tile_order: ExpertTileOrder::InputMajor,
                    tiers: layout.tiers.clone(),
                    projection_counts: layout.projection_counts.clone(),
                    descriptor_map,
                    ragged_map: None,
                    gate_suh,
                    up_suh,
                    down_svh,
                    intermediate_rotations,
                    tier_w13,
                    tier_w2,
                    tier_w13_srow,
                    tier_w2_srow,
                },
            );

            let sp_plan = plan_routed_layer_staging_ep(
                &view,
                &prefix,
                1,
                0,
                1,
                0,
                true,
                false,
                ExpertTileOrder::InputMajor,
            )?;
            let mut sink = HostArenaSink::new(
                cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(
                    format!("ling33-1743-spark-{layer_id}"),
                    sp_plan.arena_regions.clone(),
                )?,
            );
            stage_routed_layer(view.snapshot(), &sp_plan, &mut sink)?;
            let sp_res = residency_for_fitq2_layer(V41Exl3Layer::Backbone(layer_id), &sp_plan)?;
            let spec = build_fitq2_spark_export_spec(&sp_res, ExpertTileOrder::InputMajor)?;
            let mut sizes = Vec::with_capacity(spec.experts.len());
            for (eid, exp) in spec.experts.iter().enumerate() {
                let mut bytes = Vec::with_capacity(exp.total_bytes);
                for ext in &exp.extents {
                    let src = sink.view_bytes(&ext.buffer_name)?;
                    bytes.extend_from_slice(&src[ext.offset..ext.offset + ext.bytes]);
                }
                sizes.push(exp.total_bytes as u32);
                payloads.insert((layer_id as u32, eid as u32), bytes);
            }
            catalog_layers.push((layer_id as u32, sizes));
            rtx_layers.push((layer_id, staged));
            expert_codes.insert(layer_id, vec![(4u32, 4u32); cfg.experts]);
        }

        let refs: Vec<&_> = rtx_layers.iter().map(|(_, s)| s).collect();
        let arena_layout =
            cuteafd_loader_placement::formats::fitq2::rank_arena_layout(0, "fitq2", &refs)?;
        let split = Fitq2SplitWorkSizing::compute(
            engine.layout.decode_rows,
            cfg.hidden,
            cfg.topk,
            cfg.experts,
            partial_layers.len(),
        )?;
        let online_sizing = OnlinePullPlanSizing::compute_with_tp_for_cards(
            &view,
            cfg.hidden,
            cfg.moe_intermediate,
            cfg.experts,
            true,
            OnlinePullTopology {
                rtx_world: 1,
                spark_world: 1,
                routed_tp: 1,
            },
            partial_layers.len(),
        )?;
        let specs = cuteafd_loader_placement::placement::expert_cache::fitq2_startup_layer_specs(
            &view,
            &partial_layers
                .iter()
                .map(|&l| (l, format!("model.layers.{l}.mlp"), 1u8, false))
                .collect::<Vec<_>>(),
            1,
            0,
        )?;
        let plan = cuteafd_core::expert_cache::plan_balanced_static_startup_fill(
            &specs,
            &cuteafd_core::expert_cache::StartupFillBudget {
                boundary: ExpertSwapBoundary::On,
                cache_bytes: 64 << 20,
                per_layer_local_cap: cuteafd_core::expert_cache::V1_MAX_LOCAL_SLOTS_PER_LAYER,
                arena_alignment_bytes: 256,
                exec_workspace_bytes: 0,
                decode_lanes: 1,
                split_work_bytes: 0,
            },
            None,
        )?;
        let cache = Fitq2PartialCacheAdmission {
            plan,
            rtx_layers,
            partial_layer_ids: partial_layers.clone(),
            arena_layout,
            card1: None,
            spark_pool_mode: SparkPoolMode::Complete,
            workspace_rows: engine.layout.decode_rows,
            card_workspace: [4096, 4096],
            card_scratch: vec![4096],
            split,
            online: Some(Fitq2OnlineCacheAdmission {
                sizing: online_sizing.clone(),
                expert_codes,
                start: Default::default(),
            }),
            saved_use: None,
            reference_off_onboard_layers: 0,
            reference_off_arena_bytes: 0,
        };

        let area_bytes = usize::try_from(online_sizing.card_pull(0)?.pull_area_logical_bytes)?;
        let area = Allocation::new(device, area_bytes, TEST)?;
        let card_ptr = (area.buffer.ptr.cast::<u8>(), area.buffer.bytes);
        let catalog = Catalog::new(catalog_layers);
        let arena = Arc::new(TestArena::new());
        arena.word(pull_ring::ORDERS, pull_ring::EPOCH).store(1, Release);
        let copier = HostCopier {
            base: arena.base(),
            payloads,
            queued: Vec::new(),
            marked: 0,
        };
        // SAFETY: `arena` lives alongside `producer` inside `SingleSparkLink`.
        let mut producer = unsafe { Producer::new(arena.base(), copier, catalog.clone()) }?;
        producer.step(0)?;
        let hold_data = Arc::new(AtomicBool::new(true));
        let data_seen = Arc::new(AtomicBool::new(false));
        let data_done = Arc::new(AtomicUsize::new(0));
        let link = SingleSparkLink {
            arena,
            producer,
            heads: [0; pull_ring::HEAD_WORDS],
            card_ptr,
            hold_data: Arc::clone(&hold_data),
            data_seen: Arc::clone(&data_seen),
            data_done: Arc::clone(&data_done),
        };
        let stamps: &'static Stamps = Box::leak(Box::default());
        stamps.restart(0);
        let transport = PullTransport::start(
            link,
            vec![Box::new(DeviceAreaMemory(area))],
            &[catalog],
            stamps,
            |_, _| {},
        )?;
        let pull_client = PullTransportClient::new(transport, 0, 1)?;

        let partial = PartialExpertCache::new_with_pull_for_test(
            "Ling-3.3",
            rig.library_arc,
            &[device],
            0,
            cfg.experts,
            engine.layout.decode_rows,
            &cache,
            pull_client,
            |_, layer_id| Ok(targets.get(&layer_id).cloned()),
            vec![vec![Box::new(0u8)]],
        )?;
        let obs = partial.observer().context("online observer missing")?;
        rig.backend.host().recorded = None;
        rig.backend.host().onboard = BTreeSet::new();
        rig.backend.host().install_test_partial_cache(partial);

        let wire_row = cfg.hidden + cfg.hidden / 32;
        let reduce = bind_reply_reduce(rig.programs)?;
        let mock = MockExchange::new_with_masks(
            rig.library_arc,
            device.id,
            engine.waves(),
            engine.prefill_rows.max(engine.layout.decode_rows),
            cfg.hidden * 2,
            cfg.topk,
            wire_row,
            true,
            false,
            Some(reduce),
        )?;
        rig.backend.host().test_exchange = Some(mock);

        Ok(Self {
            obs,
            first_layer,
            cold_first,
            cold_second,
            hold_data,
            data_seen,
            data_done,
            _owned_allocs: owned_allocs,
            _dir: dir,
        })
    }
}

/// `#1743`: With `EXPERT_SWAP_BOUNDARY=on`, a Ling-3.3 server that only runs `max_tokens=1`
/// prefill requests (`prefill_device` or `prefill_packed`, never entering `decode_round` /
/// `accept`) must still land completed `#1518` pulls and free staging slots at the prefill
/// boundary without ordering new decode swaps (`#1649`) or breaking pinned rounds (Ask `#455`).
#[test]
fn ling33_prefill_only_lands_in_flight_transfers_without_ordering_new_swaps() -> Result<()> {
    use crate::shared::qwen::scheduler::PrefillSeq;
    use cuteafd_transport::ExpertProtocolV2RouteEntry;
    use std::sync::atomic::Ordering::{Acquire, Release};
    use std::time::{Duration, Instant};

    for mode in ["device", "packed", "device_pinned"] {
        let setup = Setup {
            gpus: 1,
            waves: 2,
            plan: |_, planned| planned,
            marks: MARKS,
            sparks: &[1, 2, 3],
            kv: MlaKvLayout::Fp8,
        };
        let extra = Extra {
            programs: vec![reply_reduce_manifest_entry(256)],
            ..Default::default()
        };
        on_cards_drafting(setup, extra, |rig| {
            let fixture = SingleSparkOnlineFixture::attach(&rig)?;
            let obs = &fixture.obs;
            let first_layer = fixture.first_layer;
            let cold_first = fixture.cold_first;
            let cold_second = fixture.cold_second;
            let hold_data = &fixture.hold_data;
            let data_seen = &fixture.data_seen;
            let data_done = &fixture.data_done;

            // Seed hot decode demand for `cold_first` and issue a pull via one decode tick while
            // holding `Op::Data` so the pull stays in flight across the boundary.
            let routes1 = [ExpertProtocolV2RouteEntry {
                row_index: 0,
                expert_id: cold_first as u32,
                gate_weight: 1.0,
            }];
            for _ in 0..8 {
                obs.record_masked_wave(first_layer, 1, &routes1, &[1]);
            }
            let t0 = rig.backend.tick_experts()?.context("online telemetry missing")?;
            assert_eq!(t0.swaps_requested, 1, "{mode}: expected initial pull");
            assert_eq!(t0.active_staging_slots, 1, "{mode}: staging slot must be occupied");
            assert_eq!(t0.swaps_committed, 0, "{mode}: pull still in flight");

            let deadline = Instant::now() + Duration::from_secs(5);
            while !data_seen.load(Acquire) {
                assert!(Instant::now() < deadline, "{mode}: pull thread never reached Op::Data");
                std::thread::yield_now();
            }
            // Release data delivery and let the pull thread publish `State::Complete`.
            hold_data.store(false, Release);
            while data_done.load(Acquire) == 0 {
                assert!(Instant::now() < deadline, "{mode}: pull thread never completed Op::Data");
                std::thread::yield_now();
            }
            std::thread::sleep(Duration::from_millis(50));

            // Queue strong decode demand for a second cold expert; prefill-only traffic must NOT
            // drain these decode deltas or order a second swap (#1649).
            let routes2 = [ExpertProtocolV2RouteEntry {
                row_index: 0,
                expert_id: cold_second as u32,
                gate_weight: 1.0,
            }];
            for _ in 0..8 {
                obs.record_masked_wave(first_layer, 1, &routes2, &[1]);
            }

            // Ordinary max_tokens=1 prefill-only requests: never enter decode_round / accept.
            // Because `land_transfers` is strictly non-blocking (zero `stream.drain()` stalls),
            // call 1 transitions the finished `#1518` pull into async repack (`repacks_started=1`)
            // and call 2 polls the finished repack fence, frees the staging slot, and commits
            // (or defers into `ready_commits` while a round pin is held).
            let mut pages = rig.pages;
            let alloc_pages = pages.alloc(4).map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut req = rig.backend.placement(alloc_pages, 0);
            let run_prefill = |req: &mut super::scheduler::Placement, count: usize| -> Result<()> {
                let tokens = vec![10u32; count];
                if mode == "device" || mode == "device_pinned" {
                    rig.backend.prefill_device(req, &tokens, 1, &pages)?;
                } else {
                    let start = req.len;
                    let mut seq_draft = super::scheduler::DraftState::default();
                    let mut seqs = [PrefillSeq {
                        placement: req,
                        tokens: &tokens,
                        start,
                        next: None,
                        draft: &mut seq_draft,
                        neural: false,
                    }];
                    let outcomes = rig.backend.prefill_packed(&mut seqs, &pages, &mut |_, _| Ok(Ok(())))?;
                    assert_eq!(outcomes.len(), 1);
                    outcomes.into_iter().next().unwrap()?;
                }
                Ok(())
            };
            if mode == "device_pinned" {
                rig.backend.begin_expert_round()?;
            }
            run_prefill(&mut req, 8)?;
            let t1 = rig
                .backend
                .host()
                .online_expert_cache_telemetry()
                .context("online telemetry missing after first prefill")?;
            assert_eq!(
                t1.repacks_started, 1,
                "{mode}: first prefill-only request must land completed pull and start async repack (telemetry={t1:?})"
            );
            assert_eq!(
                t1.swaps_requested, 1,
                "{mode}: first prefill-only landing must not order new decode swaps (#1649)"
            );
            assert_eq!(
                obs.buffered(first_layer, cold_second),
                8,
                "{mode}: first prefill-only landing must leave decode observer deltas untouched (#1649)"
            );

            run_prefill(&mut req, 4)?;
            let t2 = rig
                .backend
                .host()
                .online_expert_cache_telemetry()
                .context("online telemetry missing after second prefill")?;
            assert_eq!(
                t2.active_staging_slots, 0,
                "{mode}: second prefill-only request must poll completed repack and free staging slot (telemetry={t2:?})"
            );
            if mode == "device_pinned" {
                assert_eq!(
                    t2.ready_commits_pending, 1,
                    "{mode}: pinned round must hold completed repack in ready_commits (telemetry={t2:?})"
                );
                assert_eq!(
                    t2.swaps_committed, 0,
                    "{mode}: pinned round must not mutate resident map (telemetry={t2:?})"
                );
                assert_eq!(t2.current_epoch, 0, "{mode}: pinned round must not advance epoch");
                assert_eq!(t2.swaps_deferred_by_pin, 1, "{mode}: pin deferral must be counted");
                assert_eq!(
                    t2.swaps_requested, 1,
                    "{mode}: pinned prefill-only landing must not order new decode swaps (#1649)"
                );
                assert_eq!(
                    obs.buffered(first_layer, cold_second),
                    8,
                    "{mode}: pinned prefill-only landing must leave decode observer deltas untouched (#1649)"
                );

                // Unpin and run another prefill-only request: deferred commit now lands cleanly.
                rig.backend.end_expert_round();
                run_prefill(&mut req, 4)?;
                let t3 = rig
                    .backend
                    .host()
                    .online_expert_cache_telemetry()
                    .context("online telemetry missing after unpinned prefill")?;
                assert_eq!(t3.ready_commits_pending, 0, "{mode}: deferred commit must drain after unpin");
                assert_eq!(t3.swaps_committed, 1, "{mode}: unpinned prefill must commit deferred swap");
                assert_eq!(t3.current_epoch, 1, "{mode}: epoch must advance on deferred commit");
                assert_eq!(
                    t3.swaps_requested, 1,
                    "{mode}: unpinned follow-up prefill must not order new decode swaps (#1649)"
                );
                assert_eq!(
                    obs.buffered(first_layer, cold_second),
                    8,
                    "{mode}: unpinned follow-up prefill must leave decode observer deltas untouched (#1649)"
                );
            } else {
                assert_eq!(
                    t2.swaps_committed, 1,
                    "{mode}: unpinned prefill boundary must commit completed repack (telemetry={t2:?})"
                );
                assert_eq!(t2.current_epoch, 1, "{mode}: epoch must advance on commit");
                assert_eq!(
                    t2.swaps_requested, 1,
                    "{mode}: prefill-only landing must not order new decode swaps (#1649)"
                );
                assert_eq!(
                    obs.buffered(first_layer, cold_second),
                    8,
                    "{mode}: prefill-only landing must leave decode observer deltas untouched (#1649)"
                );
            }

            rig.backend.host().test_exchange = None;
            rig.backend.host().clear_test_partial_cache();
            drop(fixture);
            Ok(())
        })?;
    }
    Ok(())
}

/// `#1743`: `EXPERT_SWAP_BOUNDARY=off` (no partial cache) is a no-op on both `prefill_device` and
/// `prefill_packed`, and an error from `land_online_expert_transfers` routes through
/// `Backend::guarded(...)`, marking the backend failed so it cannot be reused.
#[test]
fn ling33_prefill_land_error_marks_backend_failed_and_off_is_noop() -> Result<()> {
    use crate::shared::qwen::scheduler::PrefillSeq;

    for mode in ["device", "packed"] {
        let setup = Setup {
            gpus: 1,
            waves: 1,
            plan: |_, planned| planned,
            marks: MARKS,
            sparks: &[],
            kv: MlaKvLayout::Fp8,
        };
        on_cards(setup, |rig| {
            rig.backend.require_live()?;
            assert!(
                rig.backend.host().online_expert_cache_telemetry().is_none(),
                "{mode}: off mode must not attach online expert cache"
            );
            let mut pages = rig.pages;
            let alloc = pages.alloc(2).map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut req = rig.backend.placement(alloc, 0);
            if mode == "device" {
                rig.backend.prefill_device(&mut req, &vec![11u32; 4], 1, &pages)?;
            } else {
                let mut seq_draft = super::scheduler::DraftState::default();
                let mut seqs = [PrefillSeq {
                    placement: &mut req,
                    tokens: &[11u32; 4],
                    start: 0,
                    next: None,
                    draft: &mut seq_draft,
                    neural: false,
                }];
                let outcomes = rig.backend.prefill_packed(&mut seqs, &pages, &mut |_, _| Ok(Ok(())))?;
                assert_eq!(outcomes.len(), 1);
                outcomes.into_iter().next().unwrap()?;
            }
            rig.backend.require_live()?;

            let needle = format!("injected online land failure in {mode}");
            rig.backend.host().fail_next_online_land = Some(needle.clone());
            let err = if mode == "device" {
                rig.backend
                    .prefill_device(&mut req, &vec![12u32; 2], 1, &pages)
                    .unwrap_err()
                    .to_string()
            } else {
                let start = req.len;
                let mut seq_draft = super::scheduler::DraftState::default();
                let mut seqs = [PrefillSeq {
                    placement: &mut req,
                    tokens: &[12u32; 2],
                    start,
                    next: None,
                    draft: &mut seq_draft,
                    neural: false,
                }];
                rig.backend
                    .prefill_packed(&mut seqs, &pages, &mut |_, _| Ok(Ok(())))
                    .unwrap_err()
                    .to_string()
            };
            assert!(err.contains(&needle), "{mode}: unexpected error {err}");
            let dead = rig.backend.require_live().unwrap_err().to_string();
            assert!(
                dead.contains("Ling-3.3 has stopped after an error"),
                "{mode}: backend must be marked failed after land error, got: {dead}"
            );
            Ok(())
        })?;
    }
    Ok(())
}
