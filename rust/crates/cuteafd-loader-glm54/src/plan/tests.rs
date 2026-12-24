//! `cuteafd plan --layout` over a package that has headers only.
use crate::families::glm54::placement::tests::package;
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
    // The shared inspection of the package comes before the family's own check, and says it too.
    let error = try_plan("fq4", 2, 3, |_| {}).unwrap_err().to_string();
    assert!(error.contains("for 3 Sparks"), "{error}");
    let error = refusal(&plan(1, 4, |options| options.decode_rows = Some(128)));
    assert!(error.contains("DECODE_ROWS is 128") && error.contains("stop at 64"), "{error}");
}

/// Programs of another record format than the installed ones are missing, and the plan says which.
#[test]
fn a_record_format_needs_its_programs() {
    let error = refusal(&plan(1, 4, |options| options.layout.as_mut().unwrap().mla_kv = MlaKvLayout::I8));
    assert!(error.contains("_kvi8"), "{error}");
}
