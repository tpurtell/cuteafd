//! The path a launch with the drafter takes after its plan, in one go on the CPU fixture library: admission with the
//! drafter, the engine of one card, the drafter attached to it, and the engine's owners reconciled against the plan.
//! The snapshots are those the plan command's test plans (`cuteafd_loader_lfm3::families::lfm3::testing`): the
//! published target and drafter as headers over an all-zero payload.
use super::{admission, engine::Engine, serve::reconcile_runtime_inventory};
use crate::shared::{prefix::{budget::HostMemory, PrefixArgs}, token_io::SelectPlacement};
use anyhow::{Context, Result};
use clap::Parser;
use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
use cuteafd_loader_lfm3::families::lfm3::{cache::KvFormats, draft::{DraftRequest, Drafter}, programs, testing, Config};
use cuteafd_loader_placement::{placement, placement::planner as p, plan::Checkpoint};

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    prefix: PrefixArgs,
}

#[test]
fn the_engine_keeps_the_drafter_the_plan_admitted_owner_by_owner() -> Result<()> {
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.extent_only(&library)?;
    fixture.quiet_events(&library, true)?;
    fixture.configure_memory(&library, 0, 96usize << 30)?;
    fixture.configure_device_flags(&library, 0)?;
    let root = tempfile::tempdir_in(fixture.directory())?;
    let (target, snapshot) = (root.path().join("target"), root.path().join("drafter"));
    testing::write_target(&target);
    testing::write_drafter(&snapshot, &cuteafd_loader_plan::draft_physical::lfm3_drafter_config());
    let manifest = programs::synthetic_drafter_manifest(64, 4096);
    fixture.register_programs(&library, manifest["programs"].as_array().context("programs")?)?;
    fixture.accept_program_launches(&library)?;
    let scratch = manifest["programs"].as_array().context("programs")?.iter()
        .filter(|entry| entry["name"].as_str().is_some_and(|name| name.starts_with("lfm3_tp1_")))
        .filter_map(|entry| entry["scratch_bytes_at_capacity"]["scratch"].as_u64()).max().context("native scratch")? as usize;
    let programs = library.programs()?.with_manifest_value(manifest)?;

    let checkpoint = Checkpoint::open(&target)?;
    let cfg = Config::parse(&checkpoint)?;
    let formats = KvFormats::default();
    let drafter = Drafter::open_at(&cfg, &target, &DraftRequest { snapshot: &snapshot, ranks: 1, context_slots: 4,
        sequences: 4, fp8: None, kv_cache: cuteafd_core::GqaPlaneKvLayout::Fp8.into(), sms: library.sm_count()? })?;
    let mut prefix = Cli::try_parse_from(["lfm3", "--host-cache-bytes", "0", "--prefix-cache-entries", "4"])?.prefix;
    prefix.resolve_entries(4);
    let graphs = [placement::graph_reserve::disabled(0)];
    let admitted = cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| admission::solve(&checkpoint,
        admission::Settings { formats, context: p::Context::pinned(8192), pool: Some(32768), slots: 4, rows: 256,
            head_rows: 64, prefix: &prefix, selector: SelectPlacement::Device, graphs: &graphs, drafter: Some(&drafter) },
        &[(90 << 30, 96 << 30)], None, HostMemory { total: 128 << 30, available: 96 << 30 }, scratch))?;

    let mut engine = Engine::open(&programs, &checkpoint, &[0], formats, &admitted.capacity, false)?;
    // Recorded: the weights' payload is not read. A real load then runs the drafter once on zeros, which allocates
    // its workspace and the staging of its ordered uploads; the fixture computes nothing, so both are made directly.
    crate::shared::experts::rtx::dense::recording(|| engine.attach_drafter(&programs, &drafter, false))?;
    let lead = &engine.ranks[0];
    lead.stream.device.run(|| {
        let common = &lead.spec.as_ref().context("drafter attached")?.drafter;
        *common.workspace.borrow_mut() = Some(common.workspace(drafter.capacity.max_batch_sequences)?);
        common.prime_metadata()
    })?;
    let receipts = engine.inventory(&[0])?.receipts;
    let planned = &admitted.plan.facts.allocations;
    reconcile_runtime_inventory(planned, &receipts)?;

    // Not only the same owners: each drafter owner the engine keeps on the card has the plan's bytes, and together
    // they are the bulk of what the drafter adds.
    let kept: Vec<_> = receipts.iter().map(|receipt| &receipt.allocation)
        .filter(|owner| owner.view.is_none() && owner.location.domain == p::Domain::Device
            && (owner.id.starts_with("lfm3.draft.") || owner.id.starts_with("lfm3/draft/") || owner.id.contains("lfm3.r0.conv-")))
        .collect();
    assert!(kept.len() > 10, "{:?}", kept.iter().map(|owner| &owner.id).collect::<Vec<_>>());
    for owner in &kept {
        let id = owner.id.strip_prefix("lfm3.retained.").unwrap_or(&owner.id);
        let admitted = planned.iter().find(|planned| planned.id == id && planned.view.is_none())
            .with_context(|| format!("{id} is kept and not planned"))?;
        assert_eq!((admitted.bytes, admitted.location), (owner.bytes, owner.location), "{id}");
    }
    for name in ["lfm3/draft/0", "lfm3.draft.layer.0.k_ring", "lfm3.draft.taps", "lfm3.retained.lfm3.r0.conv-replay",
        "lfm3.retained.lfm3.r0.conv-commit"] {
        assert!(kept.iter().any(|owner| owner.id == name), "{name} in {:?}", kept.iter().map(|owner| &owner.id).collect::<Vec<_>>());
    }
    let bytes: u64 = kept.iter().map(|owner| owner.bytes).sum();
    assert!(bytes > drafter.weight_bytes(), "{bytes} against {} of weights", drafter.weight_bytes());

    // Drift is found in both directions and by bytes.
    let drift = |change: &dyn Fn(&mut Vec<p::Allocation>)| {
        let mut planned = planned.clone();
        change(&mut planned);
        reconcile_runtime_inventory(&planned, &receipts).unwrap_err().to_string()
    };
    let ring = "lfm3.draft.layer.0.k_ring";
    assert!(drift(&|plan| plan.retain(|owner| owner.id != ring)).contains(ring), "kept and not admitted");
    assert!(drift(&|plan| plan.iter_mut().filter(|owner| owner.id == ring).for_each(|owner| owner.bytes += 4096)).contains(ring));
    assert!(drift(&|plan| plan.iter_mut().filter(|owner| owner.id == "lfm3.r0.conv-replay").for_each(|owner| owner.bytes *= 2))
        .contains("conv-replay"));
    assert!(drift(&|plan| { let mut extra = plan.iter().find(|owner| owner.id == ring).unwrap().clone();
        extra.id = "lfm3.draft.layer.9.k_ring".into(); plan.push(extra); }).contains("layer.9.k_ring"), "admitted and not kept");
    Ok(())
}
