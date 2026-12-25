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
        assert_eq!(serde_json::to_value(&report).unwrap()["fitq2"]["routed_abi"], "slots");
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
    for (gpus, sparks, reason) in [(1, 0, "rtx0 lacks"), (2, 0, "rtx1 lacks"), (1, 1, "do not fit on 1 Spark")] {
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
    // The shared inspection of the package comes before the family's own check, and says it too.
    let error = try_plan("fq4", 2, 3, |_| {}).unwrap_err().to_string();
    assert!(error.contains("for 3 Sparks"), "{error}");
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
