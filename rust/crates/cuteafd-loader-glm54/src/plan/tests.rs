//! `cuteafd plan --layout` over a package that has headers only.
use crate::families::glm54::{launch, placement::tests::package};
use cuteafd_core::MlaKvLayout;
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use cuteafd_loader_plan::plan::{layout::LayoutOptions, encoder::EncoderKind, testing::SimulatedHost, ExpertPlacement, MediaMode, PlanError, PlanInput, PlanOptions, PlanReport};

fn plan(gpus: usize, sparks: usize, edit: impl FnOnce(&mut PlanOptions)) -> PlanReport { try_plan("fq4", gpus, sparks, edit).unwrap() }

fn try_plan(code: &'static str, gpus: usize, sparks: usize, edit: impl FnOnce(&mut PlanOptions)) -> Result<PlanReport, PlanError> {
    let package = package(code);
    let input = PlanInput::from_checkpoint_with_families(
        Checkpoint::open_view(package.checkpoint.view.as_ref().unwrap()).unwrap(), crate::FAMILIES);
    let host = SimulatedHost::raptor();
    let mut options = PlanOptions { placement: ExpertPlacement::from_spark_ranks(sparks), vision: MediaMode::Off, layout: Some(LayoutOptions {
        rtx_bytes: vec![host.gpu_bytes; gpus], host_memory: Some(host.host_ram), workspace_manifest: Some(package.programs.clone()),
        glm5_drafter_snapshot: Some(package.drafter.clone()), ..Default::default() }), ..Default::default() };
    edit(&mut options);
    input.plan(&options)
}

fn refusal(report: &PlanReport) -> String {
    assert!(report.solver_placement.is_none());
    report.hints.iter().map(|hint| format!("{} {}", hint.what, hint.how)).collect::<Vec<_>>().join("; ")
}

/// The release launcher starts only what is executable, not what a build slot may try (#1730).
#[test]
fn a_release_image_may_start_every_card_layout() {
    use cuteafd_loader_plan::plan::family::{Family, RuntimeStatus};
    assert_eq!(super::GLM54.runtime(), RuntimeStatus::Serving);
    // Experts at 4 bits need four Sparks; two hold the narrower package.
    for (code, gpus, sparks) in [("fq3", 1, 2), ("fq3", 1, 4), ("fq3", 2, 4), ("fq4", 1, 4), ("fq4", 2, 4)] {
        let report = try_plan(code, gpus, sparks, |_| {}).unwrap();
        assert!(report.executable(), "{code}, {gpus} RTX + {sparks} Sparks: runtime {:?}, hints {:?}, components {:?}", report.runtime, report.hints,
            report.components.iter().map(|c| (c.component, c.status)).collect::<Vec<_>>());
    }
}

#[test]
fn glm_drafter_package_geometry() {
    // This fixture exports the target core only. Its two-card plan keeps the drafter whole.
    assert!(plan(2, 2, |_| {}).solver_placement.is_some());
    let error = refusal(&plan(2, 2, |options| options.layout.as_mut().unwrap().glm5_draft_bf16 = true));
    assert!(error.contains("drafter requires draft_bf16_"), "{error}");
}

#[test]
fn a_plan_reports_every_device_and_the_host() {
    // One card and two Sparks take the package with 3-bit experts, at the default settings.
    for (code, gpus, sparks) in [("fq4", 1, 4), ("fq4", 2, 2), ("fq3", 1, 2)] {
        let report = try_plan(code, gpus, sparks, |options| options.vision = MediaMode::Auto).unwrap();
        // The report names where the tower is, and nothing if it were left out.
        let home = report.encoder.as_ref().unwrap();
        assert_eq!((home.weights, home.scratch), (1_312_600_128, 955_753_216));
        assert_ne!(home.kind, EncoderKind::Off);
        assert!(report.config_error.is_none(), "{:?}", report.config_error);
        let hints = report.hints.iter().map(|hint| &hint.what).collect::<Vec<_>>();
        let memory = report.memory_layout.as_ref().unwrap_or_else(|| panic!("{hints:?}"));
        assert_eq!(memory.devices.len(), gpus + sparks, "{:?}", memory.notes);
        assert_eq!(report.solver_placement.as_ref().unwrap().pool_tokens, memory.pool_tokens);
        assert!(memory.devices.iter().all(|device| device.items.iter().map(|item| item.bytes).sum::<u64>() <= device.capacity_bytes));
        assert!(report.phase_ledger.is_some() && report.host_ledger.is_some());
        assert_eq!(report.decode_rows, 64);
        assert_eq!(report.fitq2.as_ref().unwrap().expert_tile_order.is_some(), true);
        // One code would fit a pair program, but GLM-5.4 has none.
    }
}

/// The counters of the routes are the shared ones, on the first card and on the host, and only there if they are asked for.
#[test]
fn a_plan_has_the_counters_of_the_routes_or_nothing_of_them() {
    let geometry = cuteafd_core::expert_usage::Geometry { layers: 78, experts: 256, topk: 8, routed_layers: (3..78).collect() };
    let (table, history) = (geometry.table_bytes().unwrap() as u64, geometry.host_bytes(1).unwrap() as u64);
    for (gpus, sparks) in [(1, 4), (2, 2)] {
        // The pool is given, so that the rest of the memory is the same.
        let report = |expert_usage| plan(gpus, sparks, |options| {
            let layout = options.layout.as_mut().unwrap();
            (layout.expert_usage, layout.context_tokens, layout.pool_tokens) = (expert_usage, 262_144, Some(524_288));
        });
        let bytes = |report: &PlanReport, group: &str| {
            let sum = |items: &[cuteafd_core::memory_layout::Item]| items.iter().filter(|item| item.group.contains(group)).map(|item| item.bytes).sum::<u64>();
            report.memory_layout.as_ref().unwrap().devices.iter().map(|device| sum(&device.items)).chain([sum(&report.host_ledger.as_ref().unwrap().items)]).collect::<Vec<_>>()
        };
        let (on, off) = (report(true), report(false));
        let mut wanted = vec![0; gpus + sparks + 1];
        assert_eq!(bytes(&off, "expert usage"), wanted);
        (wanted[0], wanted[gpus + sparks]) = (2 * table, table + history);
        assert_eq!(bytes(&on, "expert usage"), wanted);
        // Nothing else moves.
        assert_eq!(on.solver_placement.as_ref().unwrap().pool_tokens, off.solver_placement.as_ref().unwrap().pool_tokens);
        assert_eq!(on.solver_placement.as_ref().unwrap().onboard_layers, off.solver_placement.as_ref().unwrap().onboard_layers);
    }
}

/// The launcher hands the server this decision in place of `auto`.
#[test]
fn a_plan_names_the_activations_of_decode() {
    for (request, runs) in [("auto", "int8"), ("int8", "int8"), ("core:exact,rtx:int8", "core:exact,rtx:int8")] {
        let report = plan(1, 4, |options| options.layout.as_mut().unwrap().fitq_decode = request.parse().unwrap());
        let decision = report.exl3_decode.expect(request);
        assert_eq!((decision.decode.to_string().as_str(), decision.why_exact), (runs, None), "{request}");
    }
}

#[test]
fn what_cannot_run_is_refused_by_name() {
    for (gpus, sparks, reason) in [(1, 0, "rtx0 lacks"), (2, 0, "rtx1 lacks"), (1, 1, "spark0 lacks")] {
        let error = refusal(&plan(gpus, sparks, |_| {}));
        assert!(error.contains(reason), "{gpus}+{sparks}: {error}");
    }
    let error = refusal(&plan(1, 2, |_| {}));
    for part in ["spark0 lacks", "spark1 lacks", "package with 3-bit experts", "4 Sparks", "second RTX card"] {
        assert!(error.contains(part), "{part}: {error}");
    }
    println!("{error}");
    // The server refuses the same, with the same function.
    let error = refusal(&plan(1, 4, |options| options.layout.as_mut().unwrap().context_tokens = 1 << 21));
    assert!(error.contains("has 1048576 positions, not 2097152"), "{error}");
    assert!(launch::context(131072, 262144).is_err());
    assert_eq!([0, 1000, 131072].map(|asked| launch::context(131072, asked).unwrap()), [131072, 1000, 131072]);
    // All 1..=8 Spark counts plan cleanly (odd 3, 5, 6, 7 included); 9 Sparks fails closed (#1505).
    for (gpus, sparks) in [(2, 3), (1, 5), (1, 6), (1, 7), (1, 8)] {
        let report = try_plan("fq4", gpus, sparks, |options| {
            options.layout.as_mut().unwrap().spark_rank_bytes = vec![115 << 30; sparks];
        })
        .unwrap_or_else(|e| panic!("{gpus}+{sparks}: {e:#}"));
        assert!(
            report.fits && report.placement_supported && report.solver_placement.is_some() && report.wip_launchable(),
            "{gpus}+{sparks}: {:?}",
            report.hints
        );
        assert_eq!(report.fitq2.as_ref().unwrap().resident_accounting.as_ref().unwrap().other_bytes, 0);
    }
    let error = try_plan("fq4", 2, 9, |_| {}).unwrap_err().to_string();
    assert!(error.contains("invalid spark ranks: 9"), "{error}");
}

/// The experts take 65 to 128 decode rows as two launches, on the cards and on the Sparks.
#[test]
fn a_plan_takes_128_decode_rows_in_int8() {
    for (gpus, sparks) in [(1, 4), (2, 2)] {
        for rows in [65, 128] {
            let report = plan(gpus, sparks, |options| options.decode_rows = Some(rows));
            assert!(report.fits && report.solver_placement.is_some(), "{gpus}+{sparks}, {rows} rows: {:?}", report.hints);
            let decode = report.exl3_decode.unwrap();
            assert_eq!((report.decode_rows, decode.decode.to_string().as_str(), decode.why_exact), (rows, "int8", None));
        }
    }
}

/// With every layer pinned to the cards the launch has no Sparks, so more of them are no help before the pin is gone.
#[test]
fn a_pin_that_is_in_the_way_is_part_of_the_advice() {
    use cuteafd_loader_placement::placement::OnboardSetting;
    let pinned = |setting| refusal(&plan(1, 4, |options| options.layout.as_mut().unwrap().onboard = Some(setting)));
    let error = pinned(OnboardSetting::All);
    for part in ["0 Spark(s)", "75 expert layers on the cards, rtx0 lacks", "Sparks out of the launch: set it to auto", "add 4 Sparks"] {
        assert!(error.contains(part), "{part}: {error}");
    }
    let error = pinned(OnboardSetting::Layers(40));
    assert!(error.contains("RTX_EXPERT_LAYERS keeps 40 expert layers on the cards: set it to auto"), "{error}");
    assert!(!refusal(&plan(1, 2, |_| {})).contains("RTX_EXPERT_LAYERS"));
}

/// The explanation never takes the place of the refusal.
#[test]
fn the_refusal_itself_is_always_there() {
    let pool = |tokens| refusal(&plan(1, 4, |options| {
        let layout = options.layout.as_mut().unwrap();
        (layout.context_tokens, layout.pool_tokens) = (262_144, Some(tokens));
    }));
    let error = pool(1 << 23);
    assert!(error.contains("rtx0 lacks") && error.contains("exceeds the memory-derived bound"), "{error}");
    // No card is large enough to explain this one with. The limit in the message is still that of the real card.
    let bound = |error: &str| error.split_once("memory-derived bound of ").unwrap().1.split_once(' ').unwrap().0.to_owned();
    let absurd = pool(1 << 30);
    assert!(bound(&absurd) == bound(&error) && !absurd.contains("lacks"), "{absurd}");
    // Too small for the context: no memory is missing.
    let error = pool(4096);
    assert!(error.contains("cannot hold selected context") && !error.contains("lacks"), "{error}");
}

/// Programs of another record format than the installed ones are missing, and the plan says which.
#[test]
fn a_record_format_needs_its_programs() {
    let error = refusal(&plan(1, 4, |options| options.layout.as_mut().unwrap().mla_kv = MlaKvLayout::I8));
    assert!(error.contains("_kvi8"), "{error}");
}

/// With BMS records a prefill has one unit in flight, also when nobody says so, and a plan refuses what the engine cannot do.
#[test]
fn i4m_records_prefill_one_unit_at_a_time() {
    use cuteafd_loader_placement::serving_capacity::prefill_waves::{prefill_shape, PrefillOverrides};
    let waves = |kv| prefill_shape(4, launch::prefill_limits(kv, None).unwrap(), PrefillOverrides::default()).unwrap().waves;
    assert_eq!([MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8, MlaKvLayout::Fp8].map(waves), [1, 1, 3]);
    let with = |waves, graphs| refusal(&plan(1, 4, |options| {
        let layout = options.layout.as_mut().unwrap();
        (layout.mla_kv, layout.prefill_lanes, layout.decode_graphs) = (MlaKvLayout::I4m, waves, graphs);
    }));
    let error = with(3, false);
    assert!(error.contains("one unit at a time with i4m KV, not 3") && error.contains("PREFILL_WAVES=1"), "{error}");
    let error = with(0, true);
    assert!(error.contains("DECODE_GRAPHS=off"), "{error}");
    // Nothing else is in the way than the programs, which this package does not have.
    for waves in [0, 1] {
        let error = with(waves, false);
        assert!(error.contains("_kvi4m") && !error.contains("PREFILL_WAVES"), "{error}");
    }
}

const SAMPLE_37012_LOG: &str = concat!(
    "2026-12-26T03:41:21.637519Z  INFO cuteafd_daemon_shared::shared::inventory: runtime inventory device=0 family=\"glm54\" total_bytes=101973491712 free_bytes=101292703744 context_bytes=680787968 module_bytes=94371840 sms=188 arch=sm_120 driver=13.2 phase=PreWeight stage=\"after context and program modules, before weights\"\n",
    "2026-12-26T03:41:21.637572Z  INFO cuteafd_daemon_shared::shared::inventory: loaded code reserved beside admission device=0 family=\"glm54\" experts=\"fitq2\" loaded_code_bytes=117440512 untracked_bytes=680787968 basis=Formula pending_bytes=71303168\n",
);

/// Exact #37012 GLM-5.4 regression (post-Wave-146 with the 12 MiB late-driver charge):
/// sampled pre-weight card accepts 804,224 tokens and refuses 804,288 (and 804,736), while
/// offline planning tables accept both and emit no card_memory_sample JSON/notes bloat. `cuteafd plan`
/// still charges the typical card baseline separately. Its current text tables omit the historical
/// 68 MiB future library charge that is explicitly recorded in this old log.
#[test]
fn sample_from_earlier_start_reproduces_37012_boundary() {
    use cuteafd_loader_placement::placement::OnboardSetting;
    use cuteafd_loader_plan::plan::{card_memory::CardMemorySamples, render};

    const ACCEPTED: u64 = 804_224;
    const REFUSED: u64 = 804_288;
    let sample = CardMemorySamples::parse_log("/host/real-37012/coordinator.log", SAMPLE_37012_LOG).unwrap();
    let run = |pool_tokens: Option<u64>, samples: Option<CardMemorySamples>| {
        try_plan("fq3", 1, 2, |options| {
            let layout = options.layout.as_mut().unwrap();
            layout.rtx_bytes = vec![101_973_491_712];
            layout.onboard = Some(OnboardSetting::Layers(9));
            (layout.prefill_rows, layout.prefill_waves, layout.decode_graphs, layout.expert_usage) = (2752, 3, false, true);
            (layout.pool_tokens, layout.card_memory_samples) = (pool_tokens, samples);
        }).unwrap()
    };

    let ok = run(Some(ACCEPTED), Some(sample.clone()));
    assert!(ok.fits && ok.solver_placement.as_ref().unwrap().pool_tokens == ACCEPTED);
    let summary = ok.card_memory_sample.as_deref().unwrap();
    assert!(summary.contains("/host/real-37012/coordinator.log")
        && summary.contains("valid only for the same build, card and settings; total 101973491712, family glm54"), "{summary}");
    assert!(render(&ok).contains("card memory: measured from /host/real-37012/coordinator.log"));

    for over in [REFUSED, 804_736] {
        let fail = run(Some(over), Some(sample.clone()));
        assert!(!fail.fits && refusal(&fail).contains("rtx0 lacks"), "{over}: {}", refusal(&fail));
        let planned = run(Some(over), None);
        assert!(planned.fits && planned.solver_placement.as_ref().unwrap().pool_tokens == over);
        assert!(planned.card_memory_sample.is_none() && serde_json::to_value(&planned).unwrap().get("card_memory_sample").is_none());
        assert!(planned.memory_layout.as_ref().unwrap().notes.iter().all(|n| !n.contains("card memory:")));
        assert!(render(&planned).contains("card memory: planning tables\n"));
        let command = cuteafd_core::memory_policy::MemoryPolicy { unsampled_cards: true, ..Default::default() }.scoped(|| run(Some(over), None));
        assert!(command.fits, "{over}: {:?}", command.hints);
    }
    // The typical card adjustment continues to apply at the new text boundary.
    let over = 805_760;
    assert!(run(Some(over), None).fits);
    let command = cuteafd_core::memory_policy::MemoryPolicy { unsampled_cards: true, ..Default::default() }.scoped(|| run(Some(over), None));
    assert!(!command.fits && refusal(&command).contains("rtx0 lacks"), "{over}: {:?}", command.hints);
    assert!(render(&command).contains("68 MiB that a typical card holds beyond the tables"));

    // Cross-card check: raptor GPU 1 is 3 MiB smaller (101_970_345_984 vs 101_973_491_712), so
    // GPU 0's log must be refused by name when planning for GPU 1.
    const GPU1_TOTAL: u64 = 101_970_345_984;
    assert!(sample.check_selected_totals(&[101_973_491_712]).is_ok());
    let mismatch = sample.check_selected_totals(&[GPU1_TOTAL]).unwrap_err();
    assert!(matches!(mismatch, cuteafd_loader_plan::plan::card_memory::CardMemorySampleError::CardTotalMismatch {
        rank: 0, sampled: 101_973_491_712, selected: GPU1_TOTAL, ..
    }), "{mismatch}");
}

/// Feeding the exact same pre-weight sample through the server's admission inputs and through
/// the dry-run planner produces identical coordinator budgets, onboard layers, and KV pool.
#[test]
fn same_sample_through_server_inputs_and_dry_run_gives_same_budgets_and_pool() {
    use crate::families::glm54::{admission::{admit, gather, Cards, FactsRequest, MeasuredCard},
        draft::{DraftHome, DraftRequest}, launch::{Launch, LaunchRequest}, programs::Purpose, Catalog};
    use cuteafd_loader_placement::placement::{Onboard, OnboardSetting, ResidentWeights};
    use cuteafd_loader_plan::{draft_representation::serving_draft_context_slots, plan::card_memory::CardMemorySamples};
    use std::sync::Arc;

    let tp2_log = concat!(
        "2026-12-26T03:41:21Z INFO inv: runtime inventory device=0 family=\"glm54\" total_bytes=101973491712 free_bytes=101292703744 context_bytes=680787968 sms=188 arch=sm_120 driver=13.2 phase=PreWeight\n",
        "2026-12-26T03:41:21Z INFO inv: runtime inventory device=1 family=\"glm54\" total_bytes=101973491712 free_bytes=101100000000 context_bytes=873491712 sms=188 arch=sm_120 driver=13.2 phase=PreWeight\n",
        "2026-12-26T03:41:21Z INFO inv: loaded code reserved beside admission device=0 family=\"glm54\" pending_bytes=71303168\n",
        "2026-12-26T03:41:21Z INFO inv: loaded code reserved beside admission device=1 family=\"glm54\" pending_bytes=52428800\n",
    );
    for (code, gpus, sparks, log, onboard) in [
        ("fq3", 1usize, 2usize, SAMPLE_37012_LOG, Onboard::Layers(9)),
        ("fq4", 2usize, 2usize, tp2_log, Onboard::Auto),
    ] {
        let sample = CardMemorySamples::parse_log("server.log", log).unwrap();
        let dry = try_plan(code, gpus, sparks, |options| {
            let layout = options.layout.as_mut().unwrap();
            layout.rtx_bytes = vec![101_973_491_712; gpus];
            layout.onboard = Some(match onboard { Onboard::Auto => OnboardSetting::Auto, Onboard::Layers(n) => OnboardSetting::Layers(n) });
            (layout.prefill_rows, layout.prefill_waves, layout.decode_graphs, layout.expert_usage) = (2752, 3, false, true);
            layout.card_memory_samples = Some(sample.clone());
        }).unwrap();
        assert!(dry.fits, "{code} {gpus}+{sparks}: {:?}", dry.hints);

        let pkg = package(code);
        let view = pkg.checkpoint.view.as_ref().unwrap();
        let catalog = Arc::new(Catalog { cfg: pkg.catalog.cfg.clone().with_kv_cache(MlaKvLayout::Fp8), tensors: pkg.catalog.tensors.clone() });
        let launch = Launch::open(view, catalog, &LaunchRequest {
            purpose: Purpose::Serve, programs: &pkg.programs, sms: &vec![188; gpus], sparks,
            decode_rows: 64, prefill_rows: 2752, waves: 3, context: pkg.catalog.cfg.max_position_embeddings,
            sequences: 16, prefill: Default::default(), decode: Default::default(),
        }).unwrap();
        let dry_layout = LayoutOptions { rtx_bytes: vec![101_973_491_712; gpus], ..Default::default() };
        let draft_sequences = usize::try_from(dry_layout.glm_draft_sequences()).unwrap();
        let server_inputs = gather(&FactsRequest {
            checkpoint: &pkg.checkpoint, launch: &launch,
            cards: Cards::Measured(sample.gpus.iter().map(|g| MeasuredCard {
                physical: g.total_bytes, limit: g.total_bytes, free: g.free_bytes, pending_code: g.pending_code_bytes.unwrap(),
            }).collect()),
            sparks: (0..sparks).map(|r| dry_layout.spark_capacity(r)).collect(),
            explicit_context: false, pool_tokens: None, target_pool_tokens: None,
            draft: Some(DraftRequest {
                snapshot: &pkg.drafter, home: if gpus == 2 { DraftHome::Gpu1 } else { DraftHome::Gpu0 },
                context_slots: serving_draft_context_slots(draft_sequences, 16, None), sequences: draft_sequences,
                fp8: None, kv_cache: dry_layout.windowed_draft_format(), sms: 188,
            }),
            vision: MediaMode::Off, vision_replicas: 1, media_cache_bytes: None,
            host: SimulatedHost::raptor().host_ram, host_cache_bytes: None,
            prefix_entries: dry_layout.prefix_entries("glm54"), prefix_mark_budget: dry_layout.mimo_prefix_mark_bytes,
            prefix_slots: None, prefix_min_tokens: None, replies: Default::default(), decode_graphs: false, expert_usage: true,
            resident_weight_limit: Some(ResidentWeights(PlanOptions::default().coordinator_budget_bytes)),
            kv_tier: Default::default(),
        }).unwrap();
        let server = admit(&launch, &server_inputs, onboard, Default::default()).unwrap();

        let dry_placed = dry.solver_placement.as_ref().unwrap();
        assert_eq!(dry_placed.pool_tokens, server.placement.pool_tokens, "{code} {gpus}+{sparks} pool_tokens");
        assert_eq!(dry_placed.onboard_layers, server.placement.onboard_layers, "{code} {gpus}+{sparks} onboard_layers");
        let dry_rtx: Vec<_> = dry.memory_layout.as_ref().unwrap().devices.iter()
            .filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Rtx).collect();
        for gpu in 0..gpus {
            let (server_budget, dry_budget) = (&server.solved.budgets[gpu], &dry.phase_ledger.as_ref().unwrap().budgets[gpu]);
            assert_eq!(dry_rtx[gpu].capacity_bytes, server_budget.physical_bytes.min(server_budget.logical_bytes));
            assert_eq!(dry_budget, server_budget);
            assert_eq!(dry_budget.available().unwrap(), server_budget.available().unwrap());
        }
    }
}

/// `#1567` `cuteafd plan` with `EXPERT_SWAP_BOUNDARY=static|on` on GLM-5.4:
/// - Default `off` unchanged (zero `[UNQUALIFIED_WORK]` warnings for expert_swap_boundary).
/// - `static` fits with drafter, emits `[UNQUALIFIED_WORK]`, charges `other_bytes == 0`, and records notes.
/// - `on` fits without drafter, emits `[UNQUALIFIED_WORK]`, charges Spark export + pull + lane_meta_stage owners.
/// - Fail-closed refusals for `on` + active drafter, TP2 (`gpus=2`), 0 Sparks, and `RTX_EXPERT_LAYERS=all`.
#[test]
fn expert_swap_boundary_plan_static_on_warnings_and_refusals() {
    use cuteafd_core::expert_cache::{
        ExpertSwapBoundary, OWNER_LANE_META, OWNER_LANE_META_STAGE, OWNER_PULL_AREA,
        OWNER_SPLIT_WORK,
    };
    use cuteafd_core::remote_arena::OWNER_REMOTE_ARENA_EXPERT_EXPORT;
    use cuteafd_loader_placement::placement::OnboardSetting;

    // 1) Default `off` is unchanged and emits no expert_swap_boundary warning.
    let off = plan(1, 4, |options| {
        let layout = options.layout.as_mut().unwrap();
        assert_eq!(layout.expert_swap_boundary, ExpertSwapBoundary::Off);
        layout.pool_tokens = Some(524_288);
    });
    assert!(off.fits, "{:?}", off.hints);
    assert!(
        off.unqualified_work_warnings
            .iter()
            .all(|w| w.area != "expert_swap_boundary"),
        "off mode must not emit expert_swap_boundary unqualified warning"
    );

    // 1b) Unbounded `POOL_TOKENS=auto` on 1xRTX (where KV fills 100% of VRAM at ~1.41M tokens):
    //     never shrinks KV and explains the clean fallback in notes.
    let auto_off = plan(1, 4, |_| {});
    let auto_stat = plan(1, 4, |options| {
        options.layout.as_mut().unwrap().expert_swap_boundary = ExpertSwapBoundary::Static;
    });
    assert!(auto_stat.fits, "{:?}", auto_stat.hints);
    assert_eq!(
        auto_stat.solver_placement.as_ref().unwrap().pool_tokens,
        auto_off.solver_placement.as_ref().unwrap().pool_tokens
    );
    assert!(auto_stat
        .memory_layout
        .as_ref()
        .unwrap()
        .notes
        .iter()
        .any(|n| n.contains("EXPERT_SWAP_BOUNDARY=static: insufficient card VRAM above the")));

    // 2) `static` succeeds on 1xRTX + 4xSpark with `pool_tokens=524288` (including with drafter,
    //    `Onboard::Auto` -> `P_min = 0`), preserves `off`'s exact KV pool, emits `[UNQUALIFIED_WORK]`,
    //    charges exact `other_bytes == 0` owners, and records plan note.
    let stat = plan(1, 4, |options| {
        let layout = options.layout.as_mut().unwrap();
        layout.expert_swap_boundary = ExpertSwapBoundary::Static;
        layout.pool_tokens = Some(524_288);
    });
    assert!(stat.fits, "static must fit: {:?} {:?}", stat.config_error, stat.hints);
    assert_eq!(
        stat.solver_placement.as_ref().unwrap().pool_tokens,
        off.solver_placement.as_ref().unwrap().pool_tokens,
        "static must preserve off's exact KV pool_tokens"
    );
    assert_eq!(stat.solver_placement.as_ref().unwrap().onboard_layers, 0);
    assert!(
        stat.unqualified_work_warnings
            .iter()
            .any(|w| w.area == "expert_swap_boundary" && w.family == "glm54"),
        "static must emit [UNQUALIFIED_WORK] warning"
    );
    let stat_mem = stat.memory_layout.as_ref().unwrap();
    assert!(
        stat_mem.notes.iter().any(|n| n.contains("EXPERT_SWAP_BOUNDARY=static: pinned_layers=")),
        "expected static note, got: {:?}",
        stat_mem.notes
    );
    let stat_rtx0 = &stat_mem.devices[0];
    assert!(
        stat_rtx0.items.iter().all(|item| item.group != "other"),
        "static must have zero 'other' bytes"
    );
    assert!(
        stat_rtx0.items.iter().any(|item| item.group == OWNER_LANE_META),
        "static must charge {OWNER_LANE_META} on RTX 0"
    );
    assert!(
        stat_rtx0.items.iter().any(|item| item.group == OWNER_SPLIT_WORK),
        "static must charge {OWNER_SPLIT_WORK} on RTX 0"
    );

    // 3) `on` succeeds without drafter, emits `[UNQUALIFIED_WORK]`, and charges pull + lane_meta_stage + Spark export.
    let online = plan(1, 4, |options| {
        let layout = options.layout.as_mut().unwrap();
        layout.expert_swap_boundary = ExpertSwapBoundary::On;
        layout.pool_tokens = Some(524_288);
        layout.glm5_drafter_disabled = true;
    });
    assert!(online.fits, "on without drafter must fit: {:?} {:?}", online.config_error, online.hints);
    assert!(
        online
            .unqualified_work_warnings
            .iter()
            .any(|w| w.area == "expert_swap_boundary" && w.family == "glm54"),
        "on must emit [UNQUALIFIED_WORK] warning"
    );
    let on_mem = online.memory_layout.as_ref().unwrap();
    assert!(
        on_mem.notes.iter().any(|n| n.contains("EXPERT_SWAP_BOUNDARY=on: pinned_layers=")),
        "expected on note, got: {:?}",
        on_mem.notes
    );
    assert!(
        on_mem.devices[0]
            .items
            .iter()
            .any(|item| item.group == OWNER_PULL_AREA),
        "on must charge {OWNER_PULL_AREA} on RTX 0"
    );
    assert!(
        online
            .host_ledger
            .as_ref()
            .unwrap()
            .items
            .iter()
            .any(|item| item.group == OWNER_LANE_META_STAGE),
        "on must charge pinned {OWNER_LANE_META_STAGE} ring on host"
    );
    assert!(
        on_mem.devices[1..]
            .iter()
            .all(|d| d.items.iter().any(|item| item.group == OWNER_REMOTE_ARENA_EXPERT_EXPORT)),
        "on must charge {OWNER_REMOTE_ARENA_EXPERT_EXPORT} on every Spark rank"
    );

    // 4) Option C3 (`#1520` Step 4, Decision #455): `on` + active drafter fits cleanly with
    //    exact named online owners and zero `other_bytes`.
    let on_draft = plan(1, 4, |options| {
        let layout = options.layout.as_mut().unwrap();
        layout.expert_swap_boundary = ExpertSwapBoundary::On;
        layout.pool_tokens = Some(524_288);
    });
    assert!(on_draft.fits, "EXPERT_SWAP_BOUNDARY=on + drafter must fit cleanly: {:?}", on_draft.hints);
    let on_draft_mem = on_draft.memory_layout.as_ref().expect("on+draft memory layout");
    assert!(
        on_draft_mem.devices[0]
            .items
            .iter()
            .any(|item| item.group == OWNER_PULL_AREA),
        "on + drafter must charge {OWNER_PULL_AREA} on GPU 0"
    );
    assert!(
        on_draft_mem
            .devices
            .iter()
            .all(|d| d.items.iter().all(|item| item.group != "other")),
        "on + drafter must have zero 'other' bytes"
    );

    // 4b) #1685: `none` is no other plan than without the option, and `all` is noted and charged.
    use cuteafd_core::expert_cache::ExpertPrefillOnCard;
    for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        let shared = |share: Option<ExpertPrefillOnCard>| plan(1, 4, |options| {
            let layout = options.layout.as_mut().unwrap();
            (layout.expert_swap_boundary, layout.pool_tokens) = (boundary, Some(524_288));
            if let Some(share) = share { layout.expert_prefill_on_card = share; }
        });
        let [unset, none, all] = [None, Some(ExpertPrefillOnCard::None), Some(ExpertPrefillOnCard::All)].map(shared);
        assert_eq!(serde_json::to_string(&unset).unwrap(), serde_json::to_string(&none).unwrap(), "{boundary}");
        assert!(all.fits, "{boundary}: {:?}", all.hints);
        let noted = |report: &PlanReport| report.memory_layout.as_ref().unwrap().notes.iter().any(|note| note.contains("prefill_on_card=all"));
        assert!(!noted(&none) && noted(&all), "{boundary}");
        let split = |report: &PlanReport| report.memory_layout.as_ref().unwrap().devices[0].items.iter()
            .filter(|item| item.group == OWNER_SPLIT_WORK).map(|item| item.bytes).sum::<u64>();
        assert!(split(&all) > split(&none) + 3 * 2752 * 6144 * 2, "{boundary}: one result for each unit in flight");
        assert_eq!(all.solver_placement.as_ref().unwrap().pool_tokens, none.solver_placement.as_ref().unwrap().pool_tokens);
    }
    // Without partial layers there is nothing to split.
    let whole = plan(1, 4, |options| options.layout.as_mut().unwrap().expert_prefill_on_card = ExpertPrefillOnCard::All);
    assert!(refusal(&whole).contains("EXPERT_PREFILL_ON_CARD=all needs"), "{}", refusal(&whole));

    // 5) Remaining fail-closed topology refusals:
    //    a) TP2 (`gpus=2`)
    let tp2 = plan(2, 2, |options| {
        let layout = options.layout.as_mut().unwrap();
        layout.expert_swap_boundary = ExpertSwapBoundary::Static;
    });
    assert!(!tp2.fits);
    assert!(refusal(&tp2).contains("1 coordinator GPU"));

    //    c) 0 Sparks
    let no_sparks = plan(1, 0, |options| {
        let layout = options.layout.as_mut().unwrap();
        layout.expert_swap_boundary = ExpertSwapBoundary::Static;
    });
    assert!(!no_sparks.fits);
    assert!(refusal(&no_sparks).contains("active Sparks"));

    //    d) `RTX_EXPERT_LAYERS=all`
    let all_pinned = plan(1, 4, |options| {
        let layout = options.layout.as_mut().unwrap();
        layout.expert_swap_boundary = ExpertSwapBoundary::Static;
        layout.onboard = Some(OnboardSetting::All);
    });
    assert!(!all_pinned.fits);
    assert!(refusal(&all_pinned).contains("RTX_EXPERT_LAYERS="));

    //    e) `on` on EP>1 Spark worlds (3 -> EP3xTP1, 6 -> EP3xTP2) fails closed by name;
    //       `static` on 6 Sparks still fits without hitting the online EP refusal.
    for (sparks, expected_split) in [(3usize, "EP3xTP1"), (6, "EP3xTP2")] {
        let on_ep = plan(1, sparks, |options| {
            let layout = options.layout.as_mut().unwrap();
            layout.expert_swap_boundary = ExpertSwapBoundary::On;
            layout.pool_tokens = Some(524_288);
            layout.glm5_drafter_disabled = true;
        });
        assert!(!on_ep.fits, "{sparks} Sparks with EXPERT_SWAP_BOUNDARY=on must refuse");
        let msg = refusal(&on_ep);
        assert!(
            msg.contains("EXPERT_SWAP_BOUNDARY=on") && msg.contains(expected_split),
            "{sparks} Sparks unexpected refusal: {msg}"
        );
        assert!(
            on_ep.hints.iter().any(|h| h.how.contains("EXPERT_SWAP_BOUNDARY=static") && h.how.contains("EP1")),
            "{sparks} Sparks expected actionable online-swap remedy, got: {:?}",
            on_ep.hints
        );
    }
    let static_6s = plan(1, 6, |options| {
        let layout = options.layout.as_mut().unwrap();
        layout.expert_swap_boundary = ExpertSwapBoundary::Static;
        layout.pool_tokens = Some(524_288);
    });
    assert!(
        static_6s.fits,
        "6 Sparks with EXPERT_SWAP_BOUNDARY=static should fit: {:?} {:?}",
        static_6s.config_error,
        static_6s.hints
    );
}

/// Review #5391 `[IMPORTANT]` #2: When `EXPERT_SWAP_BOUNDARY=on` falls back to whole-layer `off`
/// because Sparks cannot fit online export allocations (`8 MiB` + registration overhead), the
/// `plan` note must attribute the fallback to Spark capacity and must NOT falsely suggest lowering
/// `POOL_TOKENS` or blame card VRAM.
#[test]
fn expert_swap_boundary_on_spark_shortfall_note_does_not_suggest_lowering_pool_tokens() {
    use cuteafd_core::expert_cache::ExpertSwapBoundary;
    use cuteafd_loader_placement::placement::OnboardSetting;

    // 1) Measure exact Spark peak + headroom needed by `off` at `onboard = Layers(0)` (all 75 on Sparks).
    let off = plan(1, 4, |options| {
        let layout = options.layout.as_mut().unwrap();
        layout.pool_tokens = Some(524_288);
        layout.onboard = Some(OnboardSetting::Layers(0));
        layout.glm5_drafter_disabled = true;
    });
    assert!(off.fits, "{:?}", off.hints);
    let ledger = off.phase_ledger.as_ref().unwrap();
    let max_spark_need = (0..4)
        .map(|rank| {
            let id = format!("spark{rank}");
            let headroom = ledger.budgets.iter().find(|b| b.id == id).unwrap().headroom;
            let peak = ledger
                .phases
                .iter()
                .filter(|p| p.budget == id)
                .map(|p| p.owned.saturating_add(p.opaque))
                .max()
                .unwrap();
            peak.saturating_add(headroom)
        })
        .max()
        .unwrap();

    // Give each Spark `max_spark_need + 2 MiB`: enough for `off`, strictly short of `on`'s 8 MiB export arena!
    let tight_spark = max_spark_need + (2 << 20);
    let online = plan(1, 4, |options| {
        let layout = options.layout.as_mut().unwrap();
        layout.expert_swap_boundary = ExpertSwapBoundary::On;
        layout.pool_tokens = Some(524_288);
        layout.onboard = Some(OnboardSetting::Layers(0));
        layout.glm5_drafter_disabled = true;
        layout.spark_bytes = tight_spark;
    });
    assert!(online.fits, "Spark-tight on must fall back cleanly to off: {:?}", online.hints);
    let notes = &online.memory_layout.as_ref().unwrap().notes;
    assert!(
        notes.iter().any(|n| n.contains("EXPERT_SWAP_BOUNDARY=on: Spark capacity could not fit online expert export allocations")),
        "expected Spark export fallback note, got: {notes:?}"
    );
    assert!(
        notes.iter().all(|n| !n.contains("POOL_TOKENS") && !n.contains("insufficient card VRAM")),
        "Spark shortfall note must NOT blame card VRAM or suggest lowering POOL_TOKENS: {notes:?}"
    );
}

/// #1505 R3 Point 2: automatic Spark count selection on GLM-5.4 stays within today's qualified
/// worlds `[2, 4]`, while explicit `SPARK_COUNT=3|5|6|7|8` succeeds and emits `[UNQUALIFIED_WORK]`.
#[test]
fn glm54_auto_spark_count_stays_qualified_and_explicit_uneven_emits_unqualified_work() {
    let package = package("fq4");
    let input = PlanInput::from_checkpoint_with_families(
        Checkpoint::open_view(package.checkpoint.view.as_ref().unwrap()).unwrap(),
        crate::FAMILIES,
    );
    let host = SimulatedHost::raptor();
    let base_options = || {
        let mut layout = LayoutOptions {
            rtx_bytes: vec![host.gpu_bytes],
            spark_bytes: 128 << 30,
            host_memory: Some(host.host_ram),
            workspace_manifest: Some(package.programs.clone()),
            glm5_drafter_disabled: true,
            ..Default::default()
        };
        layout.decode_graphs = false;
        PlanOptions {
            placement: ExpertPlacement::Local,
            vision: MediaMode::Off,
            spark_budget_bytes: Some(128 << 30),
            layout: Some(layout),
            ..Default::default()
        }
    };
    // Automatic selection (explicit=None): 8/6/5 -> 4 (warn), 4 -> 4 (no warn).
    for (available, want) in [(8usize, 4usize), (6, 4), (5, 4), (4, 4)] {
        let report = input.plan_spark_count(&base_options(), available, None).unwrap();
        assert!(report.fits && report.placement_supported, "auto {available}: {:?}", report.hints);
        assert_eq!(report.spark_ranks, want, "auto {available}");
        assert_eq!(report.spark_count_warning.is_some(), available != want, "auto {available}");
        assert!(
            report.unqualified_work_warnings.iter().all(|w| w.area != "fitq2_spark_world"),
            "auto {available} must not emit fitq2_spark_world: {:?}",
            report.unqualified_work_warnings
        );
    }
    // Explicit uneven/unmeasured Spark worlds succeed and emit structured [UNQUALIFIED_WORK].
    for sparks in [5usize, 6, 7, 8] {
        let report = input.plan_spark_count(&base_options(), 8, Some(sparks)).unwrap();
        assert!(report.fits && report.placement_supported, "explicit {sparks}: {:?}", report.hints);
        assert_eq!(report.spark_ranks, sparks, "explicit {sparks}");
        assert!(
            report.unqualified_work_warnings.iter().any(|w| w.area == "fitq2_spark_world" && w.family == "glm54"),
            "explicit {sparks} Sparks must emit fitq2_spark_world warning: {:?}",
            report.unqualified_work_warnings
        );
    }
}

#[test]
fn draft_context_slots_below_concurrency_is_refused_in_planner() {
    // Explicit DRAFT_CONTEXT_SLOTS below concurrency fails closed even when draft_sequences <= slots.
    for (concurrency, draft_sequences, slots, expected_min) in [
        (0u64, Some(8u64), 8u64, 16usize),
        (16, Some(8), 15, 16),
        (32, None, 20, 32),
        (16, None, 0, 16),
    ] {
        let report = plan(1, 4, |options| {
            let layout = options.layout.as_mut().unwrap();
            layout.concurrency = concurrency;
            layout.draft_sequences = draft_sequences;
            layout.draft_context_slots = Some(slots);
        });
        assert!(!report.fits, "concurrency={concurrency} slots={slots} must be refused");
        let err = refusal(&report);
        assert!(
            err.contains("DRAFT_CONTEXT_SLOTS")
                && err.contains("--draft-context-slots")
                && err.contains(&format!("is {slots}"))
                && err.contains(&format!("at least {expected_min}")),
            "concurrency={concurrency} slots={slots}: {err}"
        );
    }

    // Boundary acceptance (draft_context_slots == concurrency) and default sizing both pass cleanly.
    for (concurrency, draft_sequences, slots) in [
        (16u64, None, Some(16u64)),
        (32, None, Some(32)),
        (16, Some(8), Some(16)),
        (16, None, None),
        (32, None, None),
    ] {
        let report = plan(1, 4, |options| {
            let layout = options.layout.as_mut().unwrap();
            layout.concurrency = concurrency;
            layout.draft_sequences = draft_sequences;
            layout.draft_context_slots = slots;
        });
        assert!(
            report.fits && report.solver_placement.is_some(),
            "concurrency={concurrency} slots={slots:?}: {:?}",
            report.hints
        );
    }

    // With drafter disabled, a smaller DRAFT_CONTEXT_SLOTS is ignored and planning passes.
    let no_drafter = plan(1, 4, |options| {
        let layout = options.layout.as_mut().unwrap();
        layout.concurrency = 16;
        layout.draft_context_slots = Some(8);
        layout.glm5_drafter_disabled = true;
    });
    assert!(no_drafter.fits && no_drafter.solver_placement.is_some(), "{:?}", no_drafter.hints);

    // Shared `admission::gather` also refuses a caller that passes context_slots < launch.shape.sequences directly.
    use crate::families::glm54::{
        admission::{gather, Cards, FactsRequest},
        draft::{DraftHome, DraftRequest},
        launch::{Launch, LaunchRequest},
        programs::Purpose,
        Catalog,
    };
    use std::sync::Arc;
    let pkg = package("fq4");
    let view = pkg.checkpoint.view.as_ref().unwrap();
    let catalog = Arc::new(Catalog { cfg: pkg.catalog.cfg.clone().with_kv_cache(MlaKvLayout::Fp8), tensors: pkg.catalog.tensors.clone() });
    let launch = Launch::open(view, catalog, &LaunchRequest {
        purpose: Purpose::Serve, programs: &pkg.programs, sms: &[188], sparks: 4,
        decode_rows: 64, prefill_rows: 2752, waves: 3, context: pkg.catalog.cfg.max_position_embeddings,
        sequences: 16, prefill: Default::default(), decode: Default::default(),
    }).unwrap();
    let layout = LayoutOptions::default();
    let host = SimulatedHost::raptor();
    let gather_err = gather(&FactsRequest {
        checkpoint: &pkg.checkpoint, launch: &launch, cards: Cards::Planned(vec![host.gpu_bytes]),
        sparks: (0..4).map(|r| layout.spark_capacity(r)).collect(), explicit_context: false,
        pool_tokens: None, target_pool_tokens: None,
        draft: Some(DraftRequest {
            snapshot: &pkg.drafter, home: DraftHome::Gpu0, context_slots: 12, sequences: 8,
            fp8: None, kv_cache: layout.windowed_draft_format(), sms: 188,
        }),
        vision: MediaMode::Off, vision_replicas: 1, media_cache_bytes: None, host: host.host_ram,
        host_cache_bytes: None, prefix_entries: layout.prefix_entries("glm54"),
        prefix_mark_budget: layout.mimo_prefix_mark_bytes, prefix_slots: None,
        prefix_min_tokens: None,
        replies: Default::default(), decode_graphs: false, expert_usage: false,
        resident_weight_limit: None, kv_tier: Default::default(),
    }).unwrap_err();
    let msg = format!("{gather_err:#}");
    assert!(msg.contains("DRAFT_CONTEXT_SLOTS") && msg.contains("is 12") && msg.contains("at least 16"), "{msg}");
}
