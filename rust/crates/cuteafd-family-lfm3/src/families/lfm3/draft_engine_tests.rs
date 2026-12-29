//! The path a launch with the drafter takes after its plan, in one go on the CPU fixture library: admission with the
//! drafter, the engine of one card, the drafter attached to it, and the engine's owners reconciled against the plan.
//! The snapshots are those the plan command's test plans (`cuteafd_loader_lfm3::families::lfm3::testing`): the
//! published target and drafter as headers over an all-zero payload.
use super::{admission, engine::Engine, serve::{drafter_report, reconcile_runtime_inventory, sidecar_owner_accounting}};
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

/// Every ring format `DRAFT_KV_CACHE` can name: the plan charges the format that is set and the engine allocates it,
/// ring by ring, and the formats differ in bytes, so one cannot stand in for another.
#[test]
fn the_engine_keeps_the_drafter_the_plan_admitted_owner_by_owner() -> Result<()> {
    use cuteafd_core::WindowedPlaneKvLayout as Ring;
    let rings = [Ring::Fp8, Ring::Bf16, Ring::I8].map(|format| Ok((format, planned_and_kept(format, 4, 64)?)))
        .into_iter().collect::<Result<Vec<_>>>()?;
    let bytes = |format: Ring| rings.iter().find(|(ring, _)| *ring == format).unwrap().1;
    assert!(bytes(Ring::Fp8) != bytes(Ring::Bf16) && bytes(Ring::I8) != bytes(Ring::Bf16)
        && bytes(Ring::I8) != bytes(Ring::Fp8), "{rings:?}");
    // #1542: 128 verify rows and CONCURRENCY=64 (32-sequence native draft batch) reconcile every owner byte-exact.
    let wide_rings = planned_and_kept(Ring::Fp8, 64, 128)?;
    assert_eq!(wide_rings, bytes(Ring::Fp8) * 16, "64 context slots scale the FP8 draft rings 16x from 4 slots");
    Ok(())
}

/// The server names the drafter it runs, with its card and its admitted bytes, and has nothing to warn about.
fn reports_the_drafter(plan: &p::ResolvedPlan, weights: u64) -> Result<()> {
    use crate::shared::draft::report::{resolve_serving, Kind, Placement, Rank};
    let layout = drafter_report(&[0], plan)?;
    assert_eq!((layout.kind, layout.placement, layout.lead), (Kind::Dflash2, Some(Placement::Whole), Some(Rank::CudaRank(0))));
    let owners: u64 = plan.facts.allocations.iter().filter(|owner| owner.view.is_none()
        && owner.category == cuteafd_core::memory_layout::Category::Drafter
        && owner.lifetime.contains(p::Phase::Ready, plan.facts.phase_order))
        .map(|owner| owner.bytes).sum();
    let [bytes] = layout.arena_bytes[..] else { anyhow::bail!("one card: {:?}", layout.arena_bytes) };
    assert!(owners > weights && (owners..owners + (32 << 20)).contains(&bytes), "{bytes} reported, {owners} admitted");
    let draft = cuteafd_bench::report::Setting { name: "draft".into(), value: Some("/hf/LFM3-1.7B-DFlash2".into()),
        default: None, source: "cli".into() };
    let mut context = cuteafd_bench::context::ServerContext { family: Some("lfm3".into()), settings: vec![draft],
        ..Default::default() };
    assert!(resolve_serving(&context, None).1.is_some(), "a start that publishes nothing is warned about");
    context.drafter = Some(layout.clone());
    assert_eq!(resolve_serving(&context, None), (layout, None));
    // The start itself publishes it.
    assert!(include_str!("serve.rs").split("mod tests {").next().unwrap()
        .contains("report::publish(drafter_report(&devices, &admitted.plan)?)"));
    Ok(())
}

/// Admission, engine, drafter and reconciliation with the drafter's rings stored as `kv_cache`; the bytes of its ten
/// rings, which are the same in the plan and on the card.
fn planned_and_kept(kv_cache: cuteafd_core::WindowedPlaneKvLayout, slots: usize, head_rows: usize) -> Result<u64> {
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
    let manifest = programs::synthetic_drafter_manifest(head_rows, 4096);
    fixture.register_programs(&library, manifest["programs"].as_array().context("programs")?)?;
    fixture.accept_program_launches(&library)?;
    let scratch = manifest["programs"].as_array().context("programs")?.iter()
        .filter(|entry| entry["name"].as_str().is_some_and(|name| name.starts_with("lfm3_tp1_")))
        .filter_map(|entry| entry["scratch_bytes_at_capacity"]["scratch"].as_u64()).max().context("native scratch")? as usize;
    let programs = library.programs()?.with_manifest_value(manifest)?;

    let checkpoint = Checkpoint::open(&target)?;
    let cfg = Config::parse(&checkpoint)?;
    let formats = KvFormats::default();
    let drafter = Drafter::open_at(&cfg, &target, &DraftRequest { snapshot: &snapshot, ranks: 1, context_slots: slots,
        sequences: cuteafd_loader_lfm3::families::lfm3::draft::batch_sequences(slots), fp8: None, kv_cache, sms: library.sm_count()? })?;
    let mut prefix = Cli::try_parse_from(["lfm3", "--host-cache-bytes", "0", "--prefix-cache-entries", &slots.to_string()])?.prefix;
    prefix.resolve_entries(slots);
    let graphs = [placement::graph_reserve::disabled(0)];
    let admitted = cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| admission::solve(&checkpoint,
        admission::Settings { formats, context: p::Context::pinned(8192), pool: Some(32768), slots, rows: 256,
            head_rows, prefix: &prefix, selector: SelectPlacement::Device, graphs: &graphs, drafter: Some(&drafter) },
        &[(90 << 30, 96 << 30)], None, HostMemory { total: 128 << 30, available: 96 << 30 }, scratch))?;

    reports_the_drafter(&admitted.plan, drafter.weight_bytes())?;

    let mut engine = Engine::open(&programs, &checkpoint, &[0], formats, &admitted.capacity, false)?;
    // Static sidecar admission must follow the actual vocabulary handle, even with graphs
    // disabled. Neither the plan nor attaching a recorded drafter initializes cuBLAS.
    let sidecar = |engine: &Engine<'_>| {
        sidecar_owner_accounting(&admitted.plan, &graphs, &engine.ranks[0], None, None)
    };
    assert!(!sidecar(&engine).pre_primary_cublas_initialized);
    // Recorded: the weights' payload is not read. A real load then runs the drafter once on zeros, which allocates
    // its workspace and the staging of its ordered uploads; the fixture computes nothing, so both are made directly.
    crate::shared::experts::rtx::dense::recording(|| engine.attach_drafter(&programs, &drafter, false))?;
    assert!(!sidecar(&engine).pre_primary_cublas_initialized);
    let lead = &engine.ranks[0];
    lead.stream.device.run(|| {
        let common = &lead.spec.as_ref().context("drafter attached")?.drafter;
        *common.workspace.borrow_mut() = Some(common.workspace(drafter.capacity.max_batch_sequences)?);
        common.prime_metadata()
    })?;
    let receipts = engine.inventory(&[0])?.receipts;
    let planned = &admitted.plan.facts.allocations;
    reconcile_runtime_inventory(planned, &receipts)?;
    let accounting = sidecar(&engine);
    assert!(accounting.pre_primary_cublas_initialized);
    assert_eq!((accounting.device, accounting.other_bytes), (0, 0));
    assert_eq!(accounting.pre_primary_baseline_bytes, accounting.total_bytes());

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
    let ring_bytes = |owners: &mut dyn Iterator<Item = &p::Allocation>| owners
        .filter(|owner| owner.view.is_none() && owner.id.starts_with("lfm3.draft.layer.") && owner.id.ends_with("_ring"))
        .map(|owner| owner.bytes).collect::<Vec<_>>();
    let (in_plan, on_card) = (ring_bytes(&mut planned.iter()), ring_bytes(&mut kept.iter().copied()));
    assert_eq!(in_plan.len(), 10, "K and V rings of five layers");
    assert_eq!(in_plan.iter().sum::<u64>(), on_card.iter().sum::<u64>());
    assert_eq!(on_card.len(), 10);
    Ok(in_plan.iter().sum())
}

/// 64 requests draft in batches of 32: every owner of the drafter is planned and kept with the same bytes, and the rings
/// are those of 64 slots.
#[test]
fn the_engine_keeps_what_the_plan_admitted_at_64_requests() -> Result<()> {
    let fp8 = cuteafd_core::WindowedPlaneKvLayout::Fp8;
    assert_eq!(planned_and_kept(fp8, 64, 64)?, planned_and_kept(fp8, 4, 64)? * 16);
    Ok(())
}
