//! `#1572` Hy4.1-flash (`hy4_flash`) FITQ 2.0 expert paging (`EXPERT_SWAP_BOUNDARY=static|on`) CPU tests:
//! - CLI / `ServeArgs` validation (default `off`, `static`, `on`, invalid values, TP2, 0 Sparks, 3 Sparks,
//!   `--rtx-expert-layers all`, `on` + `--dfly2` refused vs `static` + `--dfly2` allowed, diagnostic overrides
//!   in `off` mode, and duplicate numeric layer key rejection in `--expert-static-ranking-json`).
//! - Structured `[UNQUALIFIED_WORK]` tracing capture citing `#1573` (and zero events when `off`).
//! - Exact 1-to-1 `retained_owner` + `PartialExpertCache::inventory` reconciliation against solved
//!   `Hy4Inputs` admission (`other_bytes == 0`) for BOTH `static` and `on` (including negative drift checks).
//! - `fitq2::experts::check_card_partial` + SparkNest `fitq2::push::price` + `RtxSet::new` mount/push parity
//!   at both `P == 0` (`workspace_rows == 64`) and `P == 2` (`workspace_rows == 2048`).
//! - Hy4-flash latent-MoE (`E=512, H=1536, I=1536`) `build_fitq2_spark_export_spec` across TP1/TP2/TP4 +
//!   `OnlineSwapCoordinator` step-boundary commit / `Failed(Link)` recovery / `Cancelling` slot retention /
//!   `253152d6ee` complete-layer `OnlineStepDriver::start -> Ok(None)` filtering.

use super::fitq2::{
    experts::{check_card_partial, tests::write_expert_programs},
    push,
};
use super::partial_cache::PartialExpertCache;
use super::serve::{retained_owner, ServeArgs};
use crate::shared::{
    experts::cache::{
        build_fitq2_spark_export_spec, ExpertCodePair, ExpertPullClient, Fitq2LayerDeviceTarget,
        Fitq2RepackPlan, Fitq2TargetGeometry, MasterLayerInit, MasterResidentTable,
        OnlinePolicyConfig, OnlineStepDriver, OnlineSwapCoordinator, RepackExecutor,
        RepackStartError, RouteDeltaBatch, SwapEpoch,
    },
    experts::exl3::fitq2::residency_for_fitq2_layer,
    experts::pull::{Board, ExpertKey, Failure, PullError, Share, State, Ticket},
    memory::{
        device::{Allocation, Device},
        push_fitq2::{RoutedPush, RtxSet},
        receipts::Inventory,
        Tag,
    },
};
use anyhow::{Context, Result};
use clap::Parser;
use cuteafd_core::{
    expert_cache::ExpertSwapBoundary,
    memory_layout::Category,
    unqualified_work::{UNQUALIFIED_WORK_MARKER, UNQUALIFIED_WORK_TARGET},
    MlaKvLayout, SparkReplyFormat,
};
use cuteafd_ffi::{native_library_lifetime_fixture::Fixture, CuteafdDeviceBuffer};
use cuteafd_loader_hy4::{
    families::hy4_flash::{
        admission::{self, Coordinator, ExpertSwapOptions, Experts, FactsRequest},
        fitq2::{
            dense::DenseRows,
            fixture,
            launch::{Launch, LaunchRequest},
            routed::expert_swap_unqualified_warning,
            Catalog,
        },
    },
    placement::families::hy4_flash as hy4_place,
    plan::families::hy4_flash::Model,
};
use cuteafd_loader_placement::{
    formats::fitq2::{
        plan_partial_routed_layer_staging, plan_routed_layer_staging_ep, ExpertTileOrder,
    },
    placement::{
        expert_cache::Fitq2PartialCacheAdmission,
        planner::{CoordinatorDevices, Lifetime, Location, Phase, PrefillShape, Recipe},
        saved_use::SavedUse,
        AttentionPlacement, Onboard,
    },
    plan::{
        checkpoint::{Checkpoint, CheckpointView, CoreView},
        fitq_decode, fitq_prefill,
    },
    serving_capacity::decode_graph_buckets::BucketsMode,
    V41Exl3Layer,
};
use cuteafd_loader_plan::plan::MediaMode;
use cuteafd_transport::ExpertProtocolV2RouteEntry;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

const TEST: Tag = Tag::workspace("hy4_flash.expert_paging.test");

fn parse_serve(extra: &[&str]) -> Result<ServeArgs> {
    let mut argv = vec![
        "cuteafd".to_owned(),
        "serve-hy4f".to_owned(),
        "--snapshot".to_owned(),
        "/checkpoint".to_owned(),
        "--native-lib".to_owned(),
        "/native.so".to_owned(),
    ];
    argv.extend(extra.iter().map(|s| (*s).to_owned()));
    let cli = crate::cli::Cli::try_parse_from(argv)?;
    let crate::cli::Commands::ServeHy4f(args) = cli.command else {
        anyhow::bail!("expected serve-hy4f command");
    };
    args.validate_expert_swap_boundary()?;
    Ok(args)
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

#[test]
fn cli_and_option_validation_for_hy4_flash_expert_swap_boundary() -> Result<()> {
    // Default is strictly Off.
    let off = parse_serve(&[])?;
    assert_eq!(off.expert_swap_boundary, ExpertSwapBoundary::Off);
    assert_eq!(
        parse_serve(&["--expert-swap-boundary", "off"])?.expert_swap_boundary,
        ExpertSwapBoundary::Off
    );

    // Static and On accept valid Spark worlds 1, 2, 4.
    for (mode, expected) in [("static", ExpertSwapBoundary::Static), ("on", ExpertSwapBoundary::On)] {
        for peers in [
            "127.0.0.1:19441",
            "127.0.0.1:19441,127.0.0.1:19442",
            "127.0.0.1:19441,127.0.0.1:19442,127.0.0.1:19443,127.0.0.1:19444",
        ] {
            let parsed = parse_serve(&["--expert-swap-boundary", mode, "--peers", peers])?;
            assert_eq!(parsed.expert_swap_boundary, expected);
        }
    }

    // Both Static and On allow `--dfly2=true` (`#1520` Step 4 Option C3, Decision #455).
    for mode in ["static", "on"] {
        assert!(
            parse_serve(&[
                "--expert-swap-boundary",
                mode,
                "--peers",
                "127.0.0.1:19441,127.0.0.1:19442",
                "--dfly2=true",
            ])
            .is_ok(),
            "{mode} must permit --dfly2=true"
        );
    }

    // Both Static and On accept 1..=8 Sparks (#1505, e.g. 3 peers = EP1xTP3) and refuse
    // 0 Sparks, > 8 Sparks (9 peers), TP2 (`--split-device`), and `--rtx-expert-layers all`.
    for mode in ["static", "on"] {
        assert!(parse_serve(&["--expert-swap-boundary", mode]).is_err(), "{mode} without peers");
        assert!(
            parse_serve(&[
                "--expert-swap-boundary",
                mode,
                "--peers",
                "127.0.0.1:19441,127.0.0.1:19442,127.0.0.1:19443",
            ])
            .is_ok(),
            "{mode} with 3 peers must succeed under #1505 1..=8 Spark support"
        );
        assert!(
            parse_serve(&[
                "--expert-swap-boundary",
                mode,
                "--peers",
                "127.0.0.1:19441,127.0.0.1:19442,127.0.0.1:19443,127.0.0.1:19444,127.0.0.1:19445,127.0.0.1:19446,127.0.0.1:19447,127.0.0.1:19448,127.0.0.1:19449",
            ])
            .is_err(),
            "{mode} with 9 peers must fail closed"
        );
        assert!(
            parse_serve(&[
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
            parse_serve(&[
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
    }

    // Invalid enum values and diagnostic overrides in `off` mode fail closed.
    for bad in ["cohort", "auto", "step", "dynamic", ""] {
        assert!(parse_serve(&["--expert-swap-boundary", bad]).is_err(), "{bad:?}");
    }
    assert!(parse_serve(&["--expert-static-budget-bytes", "1048576"]).is_err());
    assert!(parse_serve(&["--expert-static-ranking-json", "/tmp/r.json"]).is_err());

    // Duplicate parsed numeric layer keys (`"1"` vs `"01"`) fail closed naming layer ID and path.
    let dir = tempfile::tempdir()?;
    let dup_path = dir.path().join("dup_ranking.json");
    std::fs::write(&dup_path, r#"{"1": [0, 1], "01": [1, 0]}"#)?;
    let dup_args = parse_serve(&[
        "--expert-swap-boundary",
        "static",
        "--peers",
        "127.0.0.1:19441,127.0.0.1:19442",
        "--expert-static-ranking-json",
        &dup_path.display().to_string(),
    ])?;
    let err = dup_args.load_expert_static_ranking().unwrap_err().to_string();
    assert!(
        err.contains("duplicate numeric layer id 1") && err.contains(&dup_path.display().to_string()),
        "expected duplicate layer id 1 and file path, got: {err}"
    );

    let ok_path = dir.path().join("valid_ranking.json");
    std::fs::write(&ok_path, r#"{"1": [0, 1], "2": [1, 0]}"#)?;
    let ok_args = parse_serve(&[
        "--expert-swap-boundary",
        "static",
        "--peers",
        "127.0.0.1:19441,127.0.0.1:19442",
        "--expert-static-ranking-json",
        &ok_path.display().to_string(),
    ])?;
    let loaded = ok_args.load_expert_static_ranking()?.expect("ranking loaded");
    assert_eq!(loaded.get(&1), Some(&vec![0, 1]));
    assert_eq!(loaded.get(&2), Some(&vec![1, 0]));
    Ok(())
}

#[test]
fn unqualified_work_warning_drops_qualified_1x2_and_keeps_unmeasured_cells() {
    let cap = UnqualifiedCapture::default();
    // Off and qualified 1xRTX+2xSpark cells (`#1573`: static with/without DFly2, on without DFly2)
    // must emit ZERO `[UNQUALIFIED_WORK]` warnings.
    tracing::subscriber::with_default(CaptureSubscriber(Arc::clone(&cap.events)), || {
        for (mode, sparks, dfly2) in [
            (ExpertSwapBoundary::Off, 2, false),
            (ExpertSwapBoundary::Off, 4, true),
            (ExpertSwapBoundary::Static, 2, false),
            (ExpertSwapBoundary::Static, 2, true),
            (ExpertSwapBoundary::On, 2, false),
        ] {
            if let Some(w) = expert_swap_unqualified_warning(mode, sparks, dfly2) {
                w.emit();
            }
        }
    });
    assert!(
        cap.take().is_empty(),
        "off and qualified 1xRTX+2xSpark (#1573) cells must not emit [UNQUALIFIED_WORK]"
    );

    // Untested Spark counts (1, 4) and `on + DFly2` continue emitting `[UNQUALIFIED_WORK]`.
    for (mode, sparks, dfly2) in [
        (ExpertSwapBoundary::Static, 1, false),
        (ExpertSwapBoundary::Static, 4, false),
        (ExpertSwapBoundary::On, 1, false),
        (ExpertSwapBoundary::On, 4, false),
        (ExpertSwapBoundary::On, 2, true),
    ] {
        tracing::subscriber::with_default(CaptureSubscriber(Arc::clone(&cap.events)), || {
            expert_swap_unqualified_warning(mode, sparks, dfly2)
                .expect("unmeasured cell must emit [UNQUALIFIED_WORK]")
                .emit();
        });
        let events = cap.take();
        assert_eq!(events.len(), 1, "mode={mode} sparks={sparks} dfly2={dfly2} must emit 1 event");
        assert_eq!(events[0].get("marker").map(String::as_str), Some(UNQUALIFIED_WORK_MARKER));
        assert_eq!(events[0].get("area").map(String::as_str), Some("expert_swap_boundary"));
        assert_eq!(events[0].get("family").map(String::as_str), Some("hy4_flash"));
        let detail = events[0].get("detail").map(String::as_str).unwrap_or("");
        assert!(detail.contains("#1573"), "missing #1573: {detail}");
        if mode.is_online() && dfly2 {
            assert!(
                detail.contains("#1520") && detail.contains("R_t"),
                "on + DFly2 must cite #1520 Step 4 fixed-snapshot R_t gate: {detail}"
            );
        }
    }
}

/// Real FITQ 2.0 `Hy4Inputs` admission + `PartialExpertCache::new` (CPU `Fixture`) + 1-to-1
/// `retained_owner` reconciliation (`other_bytes == 0`) for BOTH `static` and `on`, plus negative
/// drift checks (missing/wrong-sized/extra owner fails closed).
#[test]
fn partial_cache_inventory_reconciles_one_to_one_with_admitted_hy4_plan() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let installed = fixture::install(dir.path(), |_| None);
    let checkpoint = Checkpoint::open_view(&installed.view)?;
    let model = Model::open(&checkpoint)?;
    let catalog: Arc<Catalog> = model.fitq2.clone().expect("FITQ 2.0 catalog");
    let prefill = PrefillShape { rows: 2048, waves: 3 };
    let decode_rows = hy4_place::DECODE_ROWS;
    let replies = cuteafd_core::spark_reply::SparkReplyFormats::default();
    let launch = Launch::open(&checkpoint, catalog, &LaunchRequest {
        programs: &installed.programs,
        gpus: 1,
        attention: AttentionPlacement::Heads,
        sparks: 2,
        rows: DenseRows { prefill: 2048, decode: decode_rows as usize },
        prefill: fitq_prefill::Request::Auto,
        decode: fitq_decode::Request::default(),
        buckets: BucketsMode::Off,
        prefill_reply: SparkReplyFormat::Bf16,
    })?;
    let base_inputs = admission::gather(&FactsRequest {
        checkpoint: &checkpoint,
        experts: Experts::Fitq2(&launch),
        cfg: &model.cfg,
        model_core: &model.core,
        kv_format: MlaKvLayout::Fp8,
        swa_format: MlaKvLayout::Fp8,
        manifest_path: Some(&installed.programs),
        coordinator: Coordinator::Planned { rtx_bytes: vec![96 << 30] },
        attention: AttentionPlacement::Heads,
        spark_ranks: 2,
        spark_bytes: vec![120 << 30; 2],
        prefill,
        dfly2: false,
        tp2_dflash: false,
        decode_rows,
        context_tokens: 0,
        pool_tokens: Some(512 * 1024),
        target_pool_tokens: None,
        sequences: 16,
        host: (512 << 30, 400 << 30),
        host_cache_bytes: None,
        prefix_entries: 64,
        prefix_mark_budget: 2 << 30,
        prefix_slots: None,
        prefix_min_tokens: None,
        replies,
        decode_graphs: true,
        decode_graph_buckets: BucketsMode::Off,
        bf16_target_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
        expert_usage: false,
        resident_weight_limit: None,
        vision: MediaMode::Off,
        vision_replicas: 1,
        media_cache_bytes: None,
        kv_tier: Default::default(),
    })?;
    let fixture = Fixture::build_with_live_rows()?;
    let library = Arc::new(fixture.load()?);
    fixture.configure_memory(&library, 0, 96 << 30)?;
    fixture.configure_device_flags(&library, 0)?;
    fixture.immediate_copies(&library)?;
    let device = Device { library: &library, id: 0 };

    for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        let (inputs, admitted) = admission::admit_with_boundary(
            Experts::Fitq2(&launch),
            base_inputs.clone(),
            Onboard::Layers(0),
            Some(512 * 1024),
            replies,
            &ExpertSwapOptions { boundary, budget_bytes: Some(8 << 30), ranking: None, saved_use: None },
        )?;
        let cache = admitted
            .partial_expert_cache
            .as_ref()
            .with_context(|| format!("{boundary} must admit partial_expert_cache"))?;

        // Build synthetic Fitq2LayerDeviceTarget allocations for `on` mode so `OnlineStepDriver::start`
        // runs end-to-end on CPU (cleanly falling back to static residency when spark_peers is empty).
        let mut fake_allocs: Vec<Allocation<'_>> = Vec::new();
        let mut targets: BTreeMap<usize, Fitq2LayerDeviceTarget> = BTreeMap::new();
        if boundary.is_online() {
            for &(layer_id, ref staging) in &cache.rtx_layers {
                if staging.resident_experts.is_none() {
                    continue;
                }
                let layout = residency_for_fitq2_layer(V41Exl3Layer::Backbone(layer_id), staging)?;
                let desc_bytes = staging.descriptor_map.len() * 4;
                let desc = Allocation::new(device, desc_bytes.max(256), TEST)?;
                let dummy = Allocation::new(device, 256, TEST)?;
                let dummy_buf = CuteafdDeviceBuffer { bytes: 1 << 20, ..dummy.buffer };
                let num_tiers = layout.tiers.len();
                targets.insert(
                    layer_id,
                    Fitq2LayerDeviceTarget {
                        layer_id,
                        world: 1,
                        rank: 0,
                        hidden: model.cfg.routed_expert_hidden,
                        global_intermediate: model.cfg.moe_intermediate,
                        local_intermediate: model.cfg.moe_intermediate,
                        intermediate_offset: 0,
                        experts: model.cfg.experts,
                        gated: true,
                        tile_order: ExpertTileOrder::InputMajor,
                        tiers: layout.tiers.clone(),
                        projection_counts: layout.projection_counts.clone(),
                        descriptor_map: CuteafdDeviceBuffer { bytes: desc_bytes, ..desc.buffer },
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
            &library,
            device,
            &model.cfg,
            decode_rows as usize,
            cache,
            &[],
            |layer_id| Ok(targets.get(&layer_id).cloned()),
            vec![Box::new(0u8)],
        )?;
        assert_eq!(partial.has_online(), boundary.is_online());
        assert_eq!(partial.layer_ids().count(), cache.partial_layer_ids.len());
        // Both count what decode uses, and only `on` times the waves. Without a folder a fixed map doesn't count (#1752).
        assert_eq!(partial.observer().map(|observer| observer.is_timed()), boundary.is_online().then_some(true));
        if !boundary.is_online() {
            let usage = tempfile::tempdir()?;
            let found = || SavedUse::for_test(usage.path(), "org/model", &cache.partial_layer_ids, model.cfg.experts);
            let cache = Fitq2PartialCacheAdmission { saved_use: Some(Arc::new(found())), ..cache.clone() };
            let saving = PartialExpertCache::new(&library, device, &model.cfg, decode_rows as usize, &cache, &[], |_| Ok(None), Vec::new())?;
            let observer = saving.observer().context("nobody counts")?;
            assert!(!observer.is_timed() && !saving.has_online());
            assert_eq!(observer.layer_ids(), cache.partial_layer_ids);
            let layer = cache.partial_layer_ids[0];
            let route = ExpertProtocolV2RouteEntry { row_index: 0, expert_id: 3, gate_weight: 1.0 };
            observer.record_masked_wave(layer, 1, &[route], &[0]);
            drop(saving);
            assert_eq!(found().layer(layer).map(|(seen, uses)| (seen.round(), uses[3].round())), Some((1.0, 1.0)));
        }

        let coord = CoordinatorDevices::new(&[0])?;
        let mut retained_inv = Inventory::new(
            coord,
            "retained",
            Lifetime::TARGET,
            Category::Workspace,
            "Hy4-flash partial cache test",
        );
        partial.inventory(&mut retained_inv)?;

        // Collect admitted `hy4_flash.expert_cache.*` owners selected by `retained_owner(...)`.
        let contract = inputs.prepare(&admitted.solved.request)?;
        let planned_ec: BTreeMap<&str, (Location, u64)> = admitted
            .solved
            .facts
            .allocations
            .iter()
            .filter(|a| {
                a.view.is_none()
                    && a.id.starts_with("hy4_flash.expert_cache.")
                    && retained_owner(&a.id)
                    && a.lifetime.contains(Phase::Ready, contract.phase_order)
            })
            .map(|a| (a.id.as_str(), (a.location, a.bytes)))
            .collect();

        // Spark export owners (`hy4_flash.spark.*`) and external pull owners (`pull_area`, `pull_words`)
        // must NEVER leak into `retained_owner`.
        assert!(!retained_owner("hy4_flash.expert_cache.0.pull_area"));
        assert!(!retained_owner("hy4_flash.expert_cache.0.pull_words"));
        assert!(!retained_owner("hy4_flash.spark.0.expert_export.0"));
        assert!(!retained_owner("hy4_flash.spark.0.expert_export_reg.0"));

        let actual_ec: BTreeMap<&str, (Location, u64, u64)> = retained_inv
            .receipts
            .iter()
            .filter(|r| r.allocation.view.is_none() && r.allocation.location != Location::HOST)
            .map(|r| {
                let id = r.allocation.id.strip_prefix("retained.").unwrap_or(&r.allocation.id);
                (id, (r.allocation.location, r.allocation.bytes, r.address))
            })
            .collect();

        let expected_count = if boundary.is_online() { 5 } else { 4 };
        assert_eq!(planned_ec.len(), expected_count, "mode={boundary}: planned_ec={planned_ec:?}");
        assert_eq!(actual_ec.len(), expected_count, "mode={boundary}: actual_ec={actual_ec:?}");
        for (id, (exp_loc, exp_bytes)) in &planned_ec {
            let (act_loc, act_bytes, addr) = actual_ec
                .get(id)
                .with_context(|| format!("mode={boundary}: missing receipt {id}"))?;
            assert_ne!(*addr, 0, "mode={boundary}: zero address for {id}");
            assert_eq!(act_loc, exp_loc, "mode={boundary}: location mismatch for {id}");
            assert_eq!(act_bytes, exp_bytes, "mode={boundary}: byte mismatch for {id}");
        }

        // Verify `lane_meta_stage` sits on `Location::PINNED` in `on` mode and is absent in `static`.
        assert_eq!(
            actual_ec.get("hy4_flash.expert_cache.0.lane_meta_stage").map(|(loc, _, _)| *loc),
            boundary.is_online().then_some(Location::PINNED)
        );
        // Verify `split_hot_shared` exact latent size (`64 * 1536 * 2`).
        assert_eq!(
            actual_ec.get("hy4_flash.expert_cache.0.split_hot_shared").map(|(_, b, _)| *b),
            Some((decode_rows as u64) * (model.cfg.routed_expert_hidden as u64) * 2)
        );

        drop(partial);
        drop(fake_allocs);
    }
    Ok(())
}

/// Mount vs SparkNest push parity for Hy4-flash partial/online expert cache at BOTH `P == 0`
/// (`workspace_rows == 64`) and `P == 2` (`workspace_rows == 2048`):
/// - `check_card_partial` checks slot programs, `workspace_rows`, `arena_bytes`, and budget-1 refusal.
/// - `fitq2::push::price` + `RtxSet::new` succeeds and stays `<= launch.card_load_bytes(&inputs.targets)`
///   with SparkNest xattrs installed on the fixture snapshot.
#[test]
fn hy4_flash_check_card_partial_and_sparknest_push_parity() -> Result<()> {
    push::register_push_pricer();
    crate::shared::memory::push_fitq2::register_spark_receiver();
    let dir = tempfile::tempdir()?;
    let installed = fixture::install(dir.path(), |_| None);
    let checkpoint = Checkpoint::open_view(&installed.view)?;
    let model = Model::open(&checkpoint)?;
    let catalog: Arc<Catalog> = model.fitq2.clone().expect("FITQ 2.0 catalog");
    // Write full RTX + Spark slot program fixtures (matching `experts::tests::write_expert_programs`).
    let prog_dir = dir.path().join("rtx_programs");
    write_expert_programs(&prog_dir, catalog.routed_programs()?, true, 2048);
    let programs_json = prog_dir.join("PROGRAMS.json");
    std::fs::copy(&installed.programs, &programs_json)?;

    // Mark snapshot as a SparkNest namespace so `launch.card_load_bytes` prices via `push::price`.
    crate::shared::placement::fitq2_fixture::mark_namespace(installed.view.snapshot())?;

    let prefill = PrefillShape { rows: 2048, waves: 3 };
    let decode_rows = hy4_place::DECODE_ROWS;
    let replies = cuteafd_core::spark_reply::SparkReplyFormats::default();
    let launch = Launch::open(&checkpoint, catalog, &LaunchRequest {
        programs: &programs_json,
        gpus: 1,
        attention: AttentionPlacement::Heads,
        sparks: 2,
        rows: DenseRows { prefill: 2048, decode: decode_rows as usize },
        prefill: fitq_prefill::Request::Auto,
        decode: fitq_decode::Request::default(),
        buckets: BucketsMode::Off,
        prefill_reply: SparkReplyFormat::Bf16,
    })?;
    let base_inputs = admission::gather(&FactsRequest {
        checkpoint: &checkpoint,
        experts: Experts::Fitq2(&launch),
        cfg: &model.cfg,
        model_core: &model.core,
        kv_format: MlaKvLayout::Fp8,
        swa_format: MlaKvLayout::Fp8,
        manifest_path: Some(&programs_json),
        coordinator: Coordinator::Planned { rtx_bytes: vec![96 << 30] },
        attention: AttentionPlacement::Heads,
        spark_ranks: 2,
        spark_bytes: vec![120 << 30; 2],
        prefill,
        dfly2: false,
        tp2_dflash: false,
        decode_rows,
        context_tokens: 0,
        pool_tokens: Some(512 * 1024),
        target_pool_tokens: None,
        sequences: 16,
        host: (512 << 30, 400 << 30),
        host_cache_bytes: None,
        prefix_entries: 64,
        prefix_mark_budget: 2 << 30,
        prefix_slots: None,
        prefix_min_tokens: None,
        replies,
        decode_graphs: true,
        decode_graph_buckets: BucketsMode::Off,
        bf16_target_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
        expert_usage: false,
        resident_weight_limit: None,
        vision: MediaMode::Off,
        vision_replicas: 1,
        media_cache_bytes: None,
        kv_tier: Default::default(),
    })?;
    let admitted_push_budget = launch.card_load_bytes(&base_inputs.targets)?;
    assert_eq!(admitted_push_budget, base_inputs.target_mount_load.fitq2_lanes);

    for (boundary, pinned_p, expected_ws_rows) in [
        (ExpertSwapBoundary::Static, 0usize, decode_rows as usize),
        (ExpertSwapBoundary::On, 0usize, decode_rows as usize),
        (ExpertSwapBoundary::On, 2usize, 2048usize),
    ] {
        let (inputs, admitted) = admission::admit_with_boundary(
            Experts::Fitq2(&launch),
            base_inputs.clone(),
            Onboard::Layers(pinned_p),
            Some(512 * 1024),
            replies,
            &ExpertSwapOptions { boundary, budget_bytes: Some(8 << 30), ranking: None, saved_use: None },
        )?;
        let cache = admitted
            .partial_expert_cache
            .as_ref()
            .with_context(|| format!("{boundary} P={pinned_p} missing partial_expert_cache"))?;
        assert_eq!(cache.workspace_rows, expected_ws_rows);

        let gpu0_budget = usize::try_from(admitted.solved.budgets[0].available()?)?;
        let checked = check_card_partial(&launch.view, &launch.bank, cache, 0, gpu0_budget)?;
        assert_eq!(checked.check.workspace.rows, expected_ws_rows);
        assert_eq!(checked.check.arena_bytes, cache.arena_layout.bytes());
        assert_eq!(checked.layers.len(), cache.rtx_layers.len());

        // Tight budget - 1 must fail closed!
        assert!(
            check_card_partial(
                &launch.view,
                &launch.bank,
                cache,
                0,
                checked.check.required_budget_bytes - 1,
            )
            .is_err(),
            "{boundary} P={pinned_p}: budget-1 must fail closed"
        );

        // SparkNest push pricing and `RtxSet::new` construction must fit admitted budget!
        let plan_refs: Vec<_> = checked.layers.iter().map(|(_, p)| p).collect();
        let actual_push_price = push::price(
            &launch.view,
            &launch.dense,
            &inputs.targets,
            std::slice::from_ref(&plan_refs),
        )?;
        assert!(
            actual_push_price <= inputs.target_mount_load.fitq2_lanes,
            "{boundary} P={pinned_p}: partial push price {actual_push_price} > admitted {}",
            inputs.target_mount_load.fitq2_lanes
        );
        let rp = RoutedPush::new(&plan_refs, 0)?;
        let _rtx_set = RtxSet::new(
            launch.view.snapshot(),
            plan_refs.iter().copied().cloned().collect(),
            checked.check.arena_bytes,
            rp.tail_bytes(),
            rp.pinned_bytes(),
        )?;
    }
    Ok(())
}

/// Hy4-flash latent geometry (`E=512, H=1536, I=1536`) Spark export spec across TP1/TP2/TP4 plus
/// step-boundary online swap invariants (commit, `Failed(Link)` recovery, `Cancelling` slot
/// retention, and `253152d6ee` all-complete `OnlineStepDriver::start -> Ok(None)` filtering).
#[test]
fn hy4_flash_export_spec_and_online_swap_lifecycle_invariants() -> Result<()> {
    use cuteafd_loader_placement::formats::fitq2_writer_fixture::write_routed_code_fixture;

    // 1) Verify `build_fitq2_spark_export_spec` on real Hy4-flash 512-expert latent geometry (H=1536, I=1536)
    //    across all valid Hy4-flash Spark worlds [1, 2, 4].
    let hy4_dir = tempfile::tempdir()?;
    let installed = fixture::install(hy4_dir.path(), |_| None);
    let prefix = "model.layers.1.mlp";
    for world in [1usize, 2, 4] {
        let spark_plan = plan_routed_layer_staging_ep(
            &installed.view,
            prefix,
            world,
            0,
            1,
            0,
            true,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        let spark_res = residency_for_fitq2_layer(V41Exl3Layer::Backbone(1), &spark_plan)?;
        let spec = build_fitq2_spark_export_spec(&spark_res, ExpertTileOrder::InputMajor)?;
        assert_eq!(spec.hidden, 1536);
        assert_eq!(spec.local_intermediate, 1536 / world);
        assert_eq!(spec.experts.len(), 512);
        assert!(spec.experts.iter().map(|e| e.total_bytes).sum::<usize>() > 0);
    }

    // 2) Exercise `OnlineSwapCoordinator` step-boundary commit, `Failed(Link)` recovery,
    //    `Cancelling` slot retention, and `253152d6ee` complete-layer filtering.
    let dir = tempfile::tempdir()?;
    write_routed_code_fixture(dir.path(), 128, 256, &[&[("fq4", "fq4"); 4]])?;
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let prefix0 = "model.layers.0.mlp";

    let partial_plan = plan_partial_routed_layer_staging(
        &view, prefix0, 1, 0, false, false, ExpertTileOrder::InputMajor, &[0, 1],
    )?;
    let complete_plan = plan_routed_layer_staging_ep(
        &view, prefix0, 1, 0, 1, 0, false, false, ExpertTileOrder::InputMajor,
    )?;
    assert!(partial_plan.resident_experts.is_some());
    assert!(complete_plan.resident_experts.is_none());

    let spark0 = plan_routed_layer_staging_ep(
        &view, prefix0, 2, 0, 1, 0, true, false, ExpertTileOrder::InputMajor,
    )?;
    let spark_res = residency_for_fitq2_layer(V41Exl3Layer::Backbone(0), &spark0)?;
    let spark_spec = build_fitq2_spark_export_spec(&spark_res, ExpertTileOrder::InputMajor)?;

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
        fn spark_world(&self) -> usize { self.world }
        fn shares(&self, key: ExpertKey) -> std::result::Result<Vec<Share>, PullError> {
            self.shares.get(&(key.layer, key.expert)).cloned().ok_or(PullError::Unknown(key))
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
            if let Some((_, s)) = self.tickets.lock().unwrap().iter_mut().find(|(t, _)| *t == ticket) {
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
        fn start_repack(&mut self, _: usize, _: u64, _: &Fitq2RepackPlan) -> std::result::Result<u64, RepackStartError> {
            let id = self.next_fence;
            self.next_fence += 1;
            Ok(id)
        }
        fn poll_repack(&mut self, _: u64) -> Result<bool> { Ok(true) }
        fn drain_repack_fallback(&mut self, _: u64) -> Result<()> { Ok(()) }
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
        .map(|e| ExpertCodePair { fc1_marker: e.fc1_marker, fc2_marker: e.fc2_marker })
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
            vec![Share { rank: 0, bytes: rank_bytes }, Share { rank: 1, bytes: rank_bytes }],
        );
    }
    let (slot_stride, _) = cuteafd_core::expert_cache::online_pull_area_logical_bytes(max_pull, 2)?;
    let pull = MockPull {
        world: 2,
        shares,
        board: Board::default(),
        serial: Mutex::new(0),
        tickets: Mutex::new(Vec::new()),
        next_outcome: Mutex::new(vec![State::Failed(Failure::Link), State::Cancelling, State::Complete]),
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
    let promote_eid = (0..spark_spec.experts.len())
        .find(|&e| e != resident_eid && expert_codes[e] == expert_codes[resident_eid])
        .unwrap();
    let make_delta = |eid: usize| RouteDeltaBatch {
        hot_routes: 0,
        cold_routes: 100,
        observed_waves: 10,
        layers: vec![(0, 10, vec![(eid, 100)])],
    };

    // Failed(Link) keeps transport UP and frees staging slot.
    assert_eq!(coord.tick(10_000_000, Some(&make_delta(promote_eid)), |_| Ok(true))?.swaps_requested, 1);
    assert_eq!(coord.tick(10_500_000, None, |_| Ok(true))?.swaps_committed, 0);
    assert!(!coord.is_transport_down());
    assert_eq!(coord.telemetry().pull_failed_link, 1);
    assert_eq!(coord.staging().active_count(), 0);

    // Cancelling holds staging slot until terminal Cancelled, then schedules Complete and commits at step boundary.
    assert_eq!(coord.tick(20_000_000, Some(&make_delta(promote_eid)), |_| Ok(true))?.swaps_requested, 1);
    assert_eq!(coord.tick(21_000_000, Some(&make_delta(promote_eid)), |_| Ok(true))?.swaps_requested, 0);
    assert_eq!(coord.staging().active_count(), 1);
    coord.pull_client().unwrap().set_last_state(State::Cancelled);
    assert_eq!(coord.tick(25_000_000, None, |_| Ok(true))?.swaps_requested, 1);
    let _ = coord.tick(36_000_000, None, |_| Ok(true))?;
    let (epoch_before, _) = coord.begin_lane_step(0, SwapEpoch(0))?;
    coord.end_lane_step(0, epoch_before, 42)?;
    assert_eq!(coord.tick(37_000_000, None, |_| Ok(true))?.swaps_committed, 1);
    assert!(coord.master().layer(0).unwrap().is_resident(promote_eid));
    let (epoch_after, changed) = coord.begin_lane_step(0, epoch_before)?;
    assert!(epoch_after > epoch_before && changed == vec![0]);
    coord.end_lane_step(0, epoch_after, 43)?;

    // `253152d6ee`: OnlineStepDriver::start returns Ok(None) when all cached layers are complete.
    let fixture = Fixture::build_with_live_rows()?;
    let library = Arc::new(fixture.load()?);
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
        "Hy4-flash",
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
    assert!(driver.is_none(), "OnlineStepDriver::start must return None when all layers are complete");
    Ok(())
}

/// Review #5410 `[IMPORTANT]` #2 (`execution.rs:7007`): if `OnlineStepDriver::begin_step` fails
/// after reserving a ring slot, starting a lane epoch, and queueing earlier metadata copy chunks
/// on GPU 0's stream, `begin_online_step_or_terminate` must abandon any started graph cycle,
/// drain streams + repack shutdown via `terminate`, and mark the engine permanently terminal so
/// subsequent calls fail closed instead of reusing a half-open epoch / partially updated metadata.
#[test]
fn online_begin_step_error_terminates_drains_and_blocks_reuse() -> Result<()> {
    use super::execution::begin_online_step_or_terminate;
    use crate::shared::memory::device::Stream;

    let dir = tempfile::tempdir()?;
    let installed = fixture::install(dir.path(), |_| None);
    let checkpoint = Checkpoint::open_view(&installed.view)?;
    let model = Model::open(&checkpoint)?;
    let catalog: Arc<Catalog> = model.fitq2.clone().expect("FITQ 2.0 catalog");
    let prefill = PrefillShape { rows: 2048, waves: 3 };
    let decode_rows = hy4_place::DECODE_ROWS;
    let replies = cuteafd_core::spark_reply::SparkReplyFormats::default();
    let launch = Launch::open(&checkpoint, catalog, &LaunchRequest {
        programs: &installed.programs,
        gpus: 1,
        attention: AttentionPlacement::Heads,
        sparks: 2,
        rows: DenseRows { prefill: 2048, decode: decode_rows as usize },
        prefill: fitq_prefill::Request::Auto,
        decode: fitq_decode::Request::default(),
        buckets: BucketsMode::Off,
        prefill_reply: SparkReplyFormat::Bf16,
    })?;
    let base_inputs = admission::gather(&FactsRequest {
        checkpoint: &checkpoint,
        experts: Experts::Fitq2(&launch),
        cfg: &model.cfg,
        model_core: &model.core,
        kv_format: MlaKvLayout::Fp8,
        swa_format: MlaKvLayout::Fp8,
        manifest_path: Some(&installed.programs),
        coordinator: Coordinator::Planned { rtx_bytes: vec![96 << 30] },
        attention: AttentionPlacement::Heads,
        spark_ranks: 2,
        spark_bytes: vec![120 << 30; 2],
        prefill,
        dfly2: false,
        tp2_dflash: false,
        decode_rows,
        context_tokens: 0,
        pool_tokens: Some(512 * 1024),
        target_pool_tokens: None,
        sequences: 16,
        host: (512 << 30, 400 << 30),
        host_cache_bytes: None,
        prefix_entries: 64,
        prefix_mark_budget: 2 << 30,
        prefix_slots: None,
        prefix_min_tokens: None,
        replies,
        decode_graphs: true,
        decode_graph_buckets: BucketsMode::Off,
        bf16_target_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
        expert_usage: false,
        resident_weight_limit: None,
        vision: MediaMode::Off,
        vision_replicas: 1,
        media_cache_bytes: None,
        kv_tier: Default::default(),
    })?;
    let (_, admitted) = admission::admit_with_boundary(
        Experts::Fitq2(&launch),
        base_inputs,
        Onboard::Layers(0),
        Some(512 * 1024),
        replies,
        &ExpertSwapOptions {
            boundary: ExpertSwapBoundary::On,
            budget_bytes: Some(8 << 30),
            ranking: None,
            saved_use: None,
        },
    )?;
    let cache = admitted
        .partial_expert_cache
        .as_ref()
        .context("on mode must admit partial_expert_cache")?;

    let fixture = Fixture::build_with_live_rows()?;
    let library = Arc::new(fixture.load()?);
    fixture.configure_memory(&library, 0, 96 << 30)?;
    fixture.configure_device_flags(&library, 0)?;
    fixture.immediate_copies(&library)?;
    let device = Device { library: &library, id: 0 };

    for graph_cycle_started in [true, false] {
        let mut fake_allocs: Vec<Allocation<'_>> = Vec::new();
        let mut targets: BTreeMap<usize, Fitq2LayerDeviceTarget> = BTreeMap::new();
        for &(layer_id, ref staging) in &cache.rtx_layers {
            if staging.resident_experts.is_none() {
                continue;
            }
            let layout = residency_for_fitq2_layer(V41Exl3Layer::Backbone(layer_id), staging)?;
            let desc_bytes = staging.descriptor_map.len() * 4;
            let desc = Allocation::new(device, desc_bytes.max(256), TEST)?;
            let dummy = Allocation::new(device, 256, TEST)?;
            let dummy_buf = CuteafdDeviceBuffer { bytes: 1 << 20, ..dummy.buffer };
            let num_tiers = layout.tiers.len();
            targets.insert(
                layer_id,
                Fitq2LayerDeviceTarget {
                    layer_id,
                    world: 1,
                    rank: 0,
                    hidden: model.cfg.routed_expert_hidden,
                    global_intermediate: model.cfg.moe_intermediate,
                    local_intermediate: model.cfg.moe_intermediate,
                    intermediate_offset: 0,
                    experts: model.cfg.experts,
                    gated: true,
                    tile_order: ExpertTileOrder::InputMajor,
                    tiers: layout.tiers.clone(),
                    projection_counts: layout.projection_counts.clone(),
                    descriptor_map: CuteafdDeviceBuffer { bytes: desc_bytes, ..desc.buffer },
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

        let stream = Stream::new(device)?;
        let partial = PartialExpertCache::new(
            &library,
            device,
            &model.cfg,
            decode_rows as usize,
            cache,
            &[],
            |layer_id| Ok(targets.get(&layer_id).cloned()),
            vec![Box::new(0u8)],
        )?;
        assert!(partial.has_online());

        // Real host-staged metadata slice to simulate chunk-1 `sm_copy_regions` already queued
        // on GPU 0's stream before chunk-2 fails.
        let src_chunk = [0xA5u8; 64];
        let first_layer = *targets.keys().next().unwrap();
        let first_desc_ptr = targets[&first_layer].descriptor_map.ptr;

        struct EngineHarness<'a> {
            device: Device<'a>,
            stream: Stream<'a>,
            partial: PartialExpertCache<'a>,
            graph_cycle_active: bool,
            terminal: bool,
            events: Vec<&'static str>,
        }
        impl<'a> EngineHarness<'a> {
            fn require_live(&self) -> Result<()> {
                anyhow::ensure!(!self.terminal, "Hy4-flash execution is terminal");
                Ok(())
            }
            fn abandon_graph_cycle(&mut self) {
                self.graph_cycle_active = false;
                self.events.push("abandon_graph_cycle");
            }
            fn terminate(&mut self) {
                if self.terminal {
                    return;
                }
                self.terminal = true;
                self.events.push("terminate_begin");
                self.stream.drain().expect("stream drain during terminal cleanup");
                self.device
                    .run(|| self.partial.drain_repack_shutdown())
                    .expect("repack shutdown drain during terminal cleanup");
                self.events.push("terminate_drained");
            }
        }

        let mut harness = EngineHarness {
            device,
            stream,
            partial,
            graph_cycle_active: graph_cycle_started,
            terminal: false,
            events: Vec::new(),
        };

        // 1) Happy path: `begin_online_step_or_terminate` succeeds, neither abandons nor terminates,
        //    and pairs cleanly with `end_step`.
        let ok_token = begin_online_step_or_terminate(
            &mut harness,
            graph_cycle_started,
            |h| {
                h.require_live()?;
                let raw = h.stream.raw;
                h.device.run(|| unsafe { h.partial.begin_step(raw) })
            },
            |h| h.abandon_graph_cycle(),
            |h| h.terminate(),
        )?;
        assert!(ok_token.is_some());
        assert!(!harness.terminal);
        assert!(harness.events.is_empty());
        let raw = harness.stream.raw;
        harness.device.run(|| unsafe { harness.partial.end_step(ok_token, raw) })?;

        // 2) Failure mid-`begin_step`: a real ring slot is reserved and a real lane epoch is opened
        //    in `OnlineStepDriver`, chunk-1 `sm_copy_regions` is submitted on `stream.raw`, and
        //    chunk-2 fails. Cleanup must abandon the active graph cycle (if started), terminate
        //    and drain the stream + repack executor, and block any reuse via `require_live()`.
        let err = begin_online_step_or_terminate(
            &mut harness,
            graph_cycle_started,
            |h| -> Result<Option<(SwapEpoch, usize)>> {
                h.require_live()?;
                let raw = h.stream.raw;
                let reserved = h.device.run(|| unsafe { h.partial.begin_step(raw) })?;
                assert!(reserved.is_some(), "expected real ring slot + lane epoch reservation");
                // Queue an earlier metadata copy chunk on the live stream before chunk 2 fails.
                h.device.run(|| unsafe {
                    h.device.library.sm_copy_regions(
                        &[(first_desc_ptr, src_chunk.as_ptr().cast(), src_chunk.len() as u64)],
                        raw,
                    )
                })?;
                anyhow::bail!("injected sm_copy_regions chunk-2 failure after chunk-1 queued")
            },
            |h| h.abandon_graph_cycle(),
            |h| h.terminate(),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("chunk-2 failure"), "unexpected error: {err}");
        assert!(harness.terminal, "engine must be retired on begin_step failure");
        assert!(!harness.graph_cycle_active, "started graph cycle must be abandoned");
        let expected_events: Vec<&str> = if graph_cycle_started {
            vec!["abandon_graph_cycle", "terminate_begin", "terminate_drained"]
        } else {
            vec!["terminate_begin", "terminate_drained"]
        };
        assert_eq!(harness.events, expected_events);

        // Reuse MUST now fail closed (preventing execution against the half-open epoch / partially
        // updated device metadata).
        let reuse = harness.require_live().unwrap_err().to_string();
        assert!(reuse.contains("Hy4-flash execution is terminal"), "reuse not blocked: {reuse}");

        drop(harness);
        drop(fake_allocs);
    }
    Ok(())
}

/// `#1746`: the boundaries of Hy4-flash's `PartialExpertCache::online_mut` in `static` (no-op) and `on`
/// (pinned deferral Ask `#455`, unpinned commit without ordering new swaps or draining decode deltas).
/// Uses `OnlineStepDriver::start_multi_with_pull_for_test` directly.
#[test]
fn hy4_flash_partial_cache_land_transfers_covers_static_and_on() -> Result<()> {
    use crate::shared::experts::cache::{boundary, test_pull_harness::{assert_online_land_contract, build_single_card_driver}, Boundary};

    let fixture = Fixture::build_with_live_rows()?;
    let library = Arc::new(fixture.load()?);
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.configure_device_flags(&library, 0)?;
    fixture.peer_ordering_model(&library)?;
    fixture.immediate_copies(&library)?;
    let device = Device { library: &library, id: 0 };

    // `static`: `online: None` is a safe no-op, without a CUDA call: every bind fails here.
    let mut static_partial = PartialExpertCache::for_online_test(device, None)?;
    fixture.configure_bind_after(&library, 0)?;
    for at in [Boundary::Hold, Boundary::Pump, Boundary::Land, Boundary::Tick, Boundary::Idle, Boundary::Order] {
        assert!(static_partial.at_boundary(device, at)?.is_empty(), "{at:?}");
    }
    fixture.configure_bind_after(&library, -1)?;
    assert!(static_partial.telemetry().is_none());

    // `on`: live `OnlineStepDriver` via `start_multi_with_pull_for_test`.
    let snap = tempfile::tempdir()?;
    let (driver, _stream, data_done) = build_single_card_driver(&library, snap.path(), "hy4_flash")?;
    let observer = driver.observer();
    let mut partial = PartialExpertCache::for_online_test(device, Some(driver))?;
    // A hold needs no card, the others do.
    fixture.configure_bind_after(&library, 0)?;
    partial.at_boundary(device, Boundary::Hold)?;
    boundary::release(partial.online_mut());
    for at in [Boundary::Pump, Boundary::Land, Boundary::Tick, Boundary::Idle, Boundary::Order] { assert!(partial.at_boundary(device, at).is_err(), "{at:?}"); }
    fixture.configure_bind_after(&library, -1)?;
    let partial_cell = std::cell::RefCell::new(&mut partial);
    assert_online_land_contract(
        "hy4_flash",
        || partial_cell.borrow().telemetry().expect("online telemetry"),
        &observer,
        &data_done,
        |at| partial_cell.borrow_mut().at_boundary(device, at),
        || boundary::release(partial_cell.borrow_mut().online_mut()),
    )?;
    // Every error reaches `Hy4Engine::at_expert_boundary`, which ends the engine.
    for failing in [Boundary::Land, Boundary::Pump, Boundary::Tick, Boundary::Idle, Boundary::Order] {
        partial.online_mut().unwrap().fail_next = Some("injected failure".into());
        let error = partial.at_boundary(device, failing).unwrap_err();
        assert!(format!("{error:#}").contains("injected failure"), "{failing:?}: {error:#}");
    }
    Ok(())
}
