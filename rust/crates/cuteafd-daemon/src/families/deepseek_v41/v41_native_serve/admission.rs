//! V4.1 pre-weight facts for the shared planner; execution consumes its one admission.
pub(crate) use crate::shared::memory::budget::LocalLayers;
use anyhow::{Context, Result, ensure};
use cuteafd_loader::placement::*;

fn spark_model(catalog: &cuteafd_loader::OfficialV41Catalog, capacity: u32, waves: u8, lanes: u8, decode: u32, bf16: bool, world: usize)
    -> Result<cuteafd_transport::worker_selection::ModelAdmission> {
    use cuteafd_core::{SparkEndpoint, SparkIngress};
    use cuteafd_loader::plan::spark_executions::{admit_family_lanes, SparkBackend};
    let ingress = if bf16 { SparkIngress::Bf16 } else { SparkIngress::Fp8K32 };
    // The shared ladder: the unit's covering export, `waves` units buffered,
    // one decode execution per resolved lane at `decode` rows.
    let executions = admit_family_lanes("deepseek_v41", &SparkBackend::for_catalog(catalog)?.exports_for_world(world, catalog.nvfp4().is_some(), decode)?,
        (decode != cuteafd_core::V41_VERIFY_ROWS as u32).then_some(decode),
        u64::from(capacity), u64::from(waves), lanes)?;
    // Each decode lane's link at the decode width and the one prefill link at
    // the unit (its `waves` units are the prefill owner's buffered units).
    let decode_link = SparkEndpoint { ring_depth: None, capacity: decode.min(capacity), ingress, partial_reply_bytes: None };
    let mut endpoints = vec![decode_link; usize::from(lanes)];
    endpoints.push(SparkEndpoint { ring_depth: None, capacity, ingress, partial_reply_bytes: None });
    let model = cuteafd_transport::worker_selection::ModelAdmission::new(endpoints,
        crate::shared::placement::spark_rings(64 << 20)?, executions)?;
    model.validate(cuteafd_core::ExpertGeometry::DEEPSEEK_V41)?;
    Ok(model)
}

/// The Spark admission (headers only), before any worker is contacted.
pub(super) fn plan_sparks(args: &crate::cli::NativeServeArgs,
    catalog: &cuteafd_loader::OfficialV41Catalog, local_layers: usize,
    capacity: u32, spark_engram_active: bool, spark_host_cache_active: bool)
    -> Result<Option<crate::shared::placement::SparkAdmission>> {
    let geometry = catalog.routed_experts().geometry()?;
    ensure!(local_layers <= geometry.layers as usize, "V4.1 local boundary exceeds checkpoint");
    let needs_sparks =
        local_layers < geometry.layers as usize || spark_engram_active || spark_host_cache_active;
    if !needs_sparks { return Ok(None); }
    if args.peers.is_empty() {
        ensure!(
            !needs_sparks,
            "V4.1 remote layers, Remote Engram, and HOST_CACHE_PLACEMENT=spark require Spark peers"
        );
        return Ok(None);
    }
    let slots = super::AdmittedPrefill::resolve(args)?.waves;
    let mut admission = spark_admission(&cuteafd_loader::plan::checkpoint::CheckpointView::select(
        &args.snapshot, cuteafd_loader::plan::checkpoint::CoreView::Original)?, catalog, local_layers, args.peers.len(), capacity, slots,
        args.resolved_decode_lanes(), args.resolved_decode_rows())?;
    if spark_engram_active {
        let engram_fill = crate::shared::memory::push_engram::EngramFillCoordinatorPlan::for_v41(
            &args.snapshot,
            catalog,
            args.peers.len(),
        )?;
        admission = admission.with_remote_engram(engram_fill)?;
    }
    Ok(Some(admission))
}

/// The Spark admission for `ranks` workers serving layers `local_layers..`,
/// the `lanes` decode lanes' and prefill link's endpoints at `capacity` (the
/// unit), `slots` prefill units buffered: what serve (and the GPU fixtures)
/// start before any transport connects.
#[allow(clippy::too_many_arguments)]
pub(crate) fn spark_admission(view: &cuteafd_loader::plan::checkpoint::CheckpointView, catalog: &cuteafd_loader::OfficialV41Catalog,
    local_layers: usize, ranks: usize, capacity: u32, slots: usize, lanes: u8, decode_rows: u32) -> Result<crate::shared::placement::SparkAdmission> {
    let geometry = catalog.routed_experts().geometry()?;
    let working = SparkWorkingSet { spark_layers: (local_layers..geometry.layers as usize).collect(),
        rtx_layers: (0..local_layers).collect(), spark_ranks: ranks, prefill_lanes: slots as u64 };
    crate::shared::placement::SparkAdmission::plan_view(view, geometry, Some(catalog), &working, ranks,
        spark_model(catalog, capacity, u8::try_from(slots)?, lanes, decode_rows, catalog.nvfp4().is_some(), ranks)?, None)
}

#[cfg(test)]
mod spark_tests {
    use super::*;

    #[test]
    fn planner_and_serve_admit_identical_spark_owners() -> Result<()> {
        let root = tempfile::tempdir()?;
        cuteafd_loader::plan::testing::write_v41_snapshot(root.path());
        let catalog = cuteafd_loader::read_expert_catalog(root.path())?;
        let backend = cuteafd_loader::plan::spark_executions::SparkBackend::for_catalog(&catalog)?;
        for live in [256u32, 2048, 4096] {
            for waves in [1u8, 2] {
                // The planner's resolved unit and waves, as serve admits them.
                let options = cuteafd_loader::plan::layout::LayoutOptions { prefill_unit_rows: Some(u64::from(live)),
                    prefill_waves: u64::from(waves), ..Default::default() };
                for lanes in [1u8, 2] {
                    for (world, decode) in (2..=8).flat_map(|world| [64u32, 128, 256].into_iter().map(move |decode| (world, decode))) {
                        let options = cuteafd_loader::plan::layout::LayoutOptions {
                            decode_lanes: lanes, decode_rows: decode, ..options.clone()
                        };
                        let served = spark_model(&catalog, live, waves, lanes, decode, false, world);
                        let planned = cuteafd_loader::plan::layout::planned_spark_executions_for_world(
                            "deepseek_v41", backend, None, &options, world, false);
                        if matches!(world, 4 | 6 | 8) && decode > cuteafd_core::V41_SPARK_MAX_DECODE_ROWS as u32 {
                            assert!(served.is_err() && planned.is_err());
                        } else {
                            let served = served?.executions;
                            assert_eq!(served, planned?);
                            assert_eq!(served.decode[0].compiled_capacity, if decode == 128 && !matches!(world, 4 | 6 | 8) { 256 } else { decode });
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The GPU fixture's admission (endpoints at the 64-row verify width, two
    /// 64-row prefill units) passes the same validation the workers run.
    #[test]
    fn the_fixture_admission_shape_validates() -> Result<()> {
        let root = tempfile::tempdir()?;
        cuteafd_loader::plan::testing::write_v41_snapshot(root.path());
        let catalog = cuteafd_loader::read_expert_catalog(root.path())?;
        let model = spark_model(&catalog, cuteafd_core::V41_VERIFY_ROWS as u32, 2, 2, cuteafd_core::V41_VERIFY_ROWS as u32, false, 4)?;
        model.validate(cuteafd_core::ExpertGeometry::DEEPSEEK_V41)?;
        assert!(spark_model(&catalog, 16, 2, 2, cuteafd_core::V41_VERIFY_ROWS as u32, false, 4).is_err(),
            "16-row endpoints cannot admit the 64-row decode owners");
        Ok(())
    }

    #[test]
    fn endpoint_contract_covers_the_decode_and_prefill_links() -> Result<()> {
        let root = tempfile::tempdir()?;
        cuteafd_loader::plan::testing::write_v41_snapshot(root.path());
        let catalog = cuteafd_loader::read_expert_catalog(root.path())?;
        for (live, compiled) in [(256, 256), (2048, 4096), (4096, 4096)] {
            for bf16 in [false, true] {
                let model = spark_model(&catalog, live, 2, 2, cuteafd_core::V41_VERIFY_ROWS as u32, bf16, 4)?;
                assert_eq!((model.capacity(), model.compiled_capacity()), (live, compiled));
                // Two decode lanes, one prefill owner holding the two units in flight.
                assert_eq!(model.executions.decode, [cuteafd_core::DecodeExecution {
                    capacity: cuteafd_core::V41_VERIFY_ROWS as u32, compiled_capacity: cuteafd_core::V41_VERIFY_ROWS as u32 }; 2]);
                assert_eq!(model.executions.prefill, cuteafd_core::PrefillExecution { capacity: live,
                    compiled_capacity: compiled, unit_rows: live, buffered_units: 2 });
                // The decode lanes' links at the decode width (P3), the prefill link at the unit.
                let ingress = if bf16 { cuteafd_core::SparkIngress::Bf16 } else { cuteafd_core::SparkIngress::Fp8K32 };
                assert_eq!(model.endpoints.iter().map(|e| (e.capacity, e.ingress)).collect::<Vec<_>>(),
                    [((cuteafd_core::V41_VERIFY_ROWS as u32).min(live), ingress), ((cuteafd_core::V41_VERIFY_ROWS as u32).min(live), ingress), (live, ingress)]);
                // One lane: one decode execution and its link, then the same prefill link.
                let one = spark_model(&catalog, live, 2, 1, cuteafd_core::V41_VERIFY_ROWS as u32, bf16, 4)?;
                assert_eq!(one.executions.decode, model.executions.decode[..1]);
                assert_eq!(one.executions.prefill, model.executions.prefill);
                assert_eq!(one.endpoints, [model.endpoints[0], model.endpoints[2]]);
            }
        }
        Ok(())
    }
}

pub(super) fn embedding_placement(
    explicit: Option<crate::shared::memory::EmbedPlacement>,
    total: usize,
) -> crate::shared::memory::EmbedPlacement {
    let placement = explicit.unwrap_or(if total <= 32usize << 30 {
        crate::shared::memory::EmbedPlacement::Host
    } else {
        crate::shared::memory::EmbedPlacement::Gpu
    });
    cuteafd_bench::context::set_resolved("embedding-placement", match placement {
        crate::shared::memory::EmbedPlacement::Host => "host",
        crate::shared::memory::EmbedPlacement::Gpu => "gpu",
    });
    placement
}

pub(super) fn measured_pool_memory(lib: &cuteafd_ffi::NativeLibrary) -> Result<(usize, usize)> {
    // The inventory is the raw CUDA observation. Graph/runtime growth and
    // allocator margins are explicit solver demands, not fabricated occupancy.
    Ok(lib.cuda_memory_info()?)
}

pub(super) fn startup_phase(
    lib: &cuteafd_ffi::NativeLibrary,
    phase: &str,
    device_total: usize,
) -> Result<()> {
    if std::env::var("CUTEAFD_STARTUP_MEMORY_PROBE").as_deref() == Ok("1") {
        crate::shared::inventory::startup_probe(lib, &[lib.cuda_get_device()?], phase, Default::default())?;
    }
    if device_total <= 32usize << 30 {
        let (free, total) = lib.cuda_memory_info()?;
        let device = lib.cuda_get_device()?;
        let ledger = cuteafd_ffi::memory_ledger::snapshot();
        let space = cuteafd_ffi::memory_ledger::Space::Device;
        tracing::info!(
            phase,
            occupied_bytes = total - free,
            tracked_live_bytes = ledger.total(space, device),
            tracked_peak_bytes = ledger.peak.get(&(space, device)).copied().unwrap_or(0),
            "V4.1 small-card startup phase high-water ledger"
        );
    }
    Ok(())
}

/// Runs `build` with its device allocations owned by `"{scope}/{component}"`
/// (ledger owner tag and default category). Category scopes nested inside
/// (`sampler`, `workspace/fp8-linear`) keep the owner, so the plan == runtime
/// check sums every byte the component allocates and reports each component.
pub(super) fn scoped<T>(scope: &str, component: &str, build: impl FnOnce() -> Result<T>) -> Result<T> {
    let label = format!("{scope}/{component}");
    let _owner = cuteafd_ffi::memory_ledger::owner(&label);
    let _scope = cuteafd_ffi::memory_ledger::scope_owned(&label);
    build()
}

/// Plan == runtime (WP6): the decode lanes' and prefill slots' device
/// allocations on each of `gpus` (their ledger owners) are exactly what the
/// planner charges (`NativePrograms::target`). A retained temporary or an
/// unmodelled owner fails startup instead of silently shrinking the pool.
#[allow(clippy::too_many_arguments)]
pub(super) fn verify_target_charges(lib: &cuteafd_ffi::NativeLibrary, native_lib: &std::path::Path, gpus: &[i32],
    decode_rows: u32, lanes: u8, reserve: u64, unit: u32, slots: usize, concurrency: u32) -> Result<()> {
    use cuteafd_ffi::memory_ledger::{snapshot, Space};
    let manifest = families::deepseek_v41::owners::native_manifest(native_lib, "V41_FP8_AOT.json")?;
    let programs = families::deepseek_v41::owners::NativePrograms::new(&manifest, u32::try_from(lib.sm_count()?)?)?;
    let head_mode = crate::families::deepseek_v41::v41_tensors::fp8_head();
    let window_batch = gpus.len() == 1 && super::BackboneExecution::window_batch_enabled();
    let ranks = gpus.len();
    let lanes = programs.decode_lanes(u64::from(decode_rows), lanes, ranks, head_mode, window_batch)?;
    let prefill = programs.prefill_slots(reserve, u64::from(unit), u64::from(decode_rows), ranks, slots, u64::from(concurrency),
        head_mode, window_batch)?;
    let ledger = snapshot();
    for (rank, &gpu) in gpus.iter().enumerate() {
        let owners = ledger.by_owner(Space::Device, gpu);
        for (scope, demands, prefix) in [(super::DECODE_LANES_SCOPE, &lanes, "lane "), (super::PREFILL_SLOTS_SCOPE, &prefill, "prefill slots ")] {
            // Live bytes per component (`scoped`), and the plan's per group
            // (decode lanes' groups summed over both lanes).
            let mut live = std::collections::BTreeMap::<String, u64>::new();
            // Engram rows and gates are charged apart but one owner allocates both on two RTX.
            let component = |name: &str| if name.starts_with("engram") { "engram".to_string() } else { name.to_string() };
            for (label, &bytes) in owners.iter().filter(|(label, _)| label.starts_with(scope)) {
                let name = label.strip_prefix(scope).unwrap_or(label).trim_start_matches('/');
                *live.entry(if name.is_empty() { "(unscoped)".into() } else { component(name) }).or_default() += bytes as u64;
            }
            let mut plan = std::collections::BTreeMap::<String, u64>::new();
            for demand in demands.iter().filter(|d| usize::from(d.gpu) == rank) {
                let group = demand.group.strip_prefix(prefix).unwrap_or(&demand.group);
                let group = if prefix == "lane " { group.split_once(' ').map_or(group, |(_, g)| g) } else { group };
                // The decode lanes' window batch table belongs to their producers.
                let group = if group == "window batch table" { "cache producers" } else { group };
                *plan.entry(component(group)).or_default() += demand.bytes;
            }
            let (live_total, plan_total) = (live.values().sum::<u64>(), plan.values().sum::<u64>());
            let differing: Vec<_> = live.keys().chain(plan.keys()).collect::<std::collections::BTreeSet<_>>().into_iter()
                .filter_map(|group| { let (l, p) = (live.get(group).copied().unwrap_or(0), plan.get(group).copied().unwrap_or(0));
                    (l != p).then(|| format!("{group}: live {l} plan {p} ({:+})", l as i64 - p as i64)) }).collect();
            tracing::info!(gpu, scope, live = live_total, plan = plan_total, ?differing, "V4.1 target owners: plan == runtime");
            ensure!(live_total == plan_total && differing.is_empty(),
                "V4.1 {scope} on GPU {gpu}: allocated {live_total} B, planned {plan_total} B ({:+} B); {}",
                live_total as i64 - plan_total as i64, differing.join("; "));
        }
    }
    Ok(())
}

/// Plan == runtime for the coordinator expert workspaces (WP6): the planner's
/// charge (`expert_inventory`: slot arenas at the unit, each of the `lanes`
/// decode lanes at its width) equals what serve admits and allocates
/// (`exact`, from the native library's own plans and the TP2 owner policy).
#[allow(clippy::too_many_arguments)]
pub(super) fn verify_expert_charges(catalog: &cuteafd_loader::OfficialV41Catalog, native_lib: &std::path::Path,
    sms: u32, ranks: usize, unit: u32, slots: usize, reserve: u64, decode_rows: u32, lanes: u8, exact: u64) -> Result<()> {
    let directory = native_lib.parent().context("native library has no directory")?;
    let programs = [directory.join("PROGRAMS.json"), directory.join("../share/PROGRAMS.json"),
        directory.join("../../share/PROGRAMS.json")].into_iter().find(|path| path.is_file())
        .context("missing PROGRAMS.json beside the native library or in its share directory")?;
    let (_, planned) = families::deepseek_v41::expert_inventory(catalog, &programs, u64::from(unit), ranks, sms,
        slots, reserve, u64::from(decode_rows), lanes)?;
    tracing::info!(planned, exact, ranks, unit, slots, reserve, "V4.1 expert workspaces: plan == runtime");
    ensure!(planned == exact, "V4.1 expert workspaces: planned {planned} B per GPU, serve admits {exact} B ({:+} B)",
        exact as i64 - planned as i64);
    Ok(())
}

/// Startup admission runs before any weight payload or device owner.
/// Loading-only owners are charged at their sequential phase, not retained in the KV ledger.
fn validate_owner_modes(args: &crate::cli::NativeServeArgs) -> Result<()> {
    for (enabled, mode, missing) in [
        (args.tp2_attention, "--tp2-attention", "replicated attention weights and per-lane workspaces"),
        (args.tp2_query_projection, "--tp2-query-projection", "query projection weights, load peaks and wave workspaces"),
        (args.tp2_output_projection, "--tp2-output-projection", "output projection weights, load peaks and wave workspaces"),
    ] {
        ensure!(!enabled, "unsupported V4.1 {mode}: pre-weight contract is missing owner facts for {missing}");
    }
    Ok(())
}

/// `preweight_context` is each rank's sampled context plus selected modules,
/// excluding ledger-tracked allocations. Module bytes are a subset, not additive.
pub(super) fn admit_startup(
    lib: &cuteafd_ffi::NativeLibrary,
    catalog: &cuteafd_loader::OfficialV41Catalog,
    args: &crate::cli::NativeServeArgs,
    preweight_context: &[u64],
) -> Result<Admitted> {
    use super::*;
    validate_owner_modes(args)?;
    let (_, total) = lib.cuda_memory_info()?;
    let ranks = args.rtx_gpus as usize;
    let capacity = cuteafd_core::coordinator_programs::v41_live_rows(args.prefill_batch_tokens)
        .context("invalid V4.1 prefill batch")?;
    use cuteafd_core::memory_layout::{Basis, Category};
    use families::deepseek_v41::{owners, resident};
    let config = serde_json::from_slice(&std::fs::read(catalog.snapshot().join("config.json"))?)?;
    // The checkpoint must still be a supported native backbone; its retained
    // device weights are charged as the exact arenas serving allocates.
    resident::resident_headers(&config, catalog.tensors().iter().map(|tensor| &tensor.metadata), ranks, false)
        .context("unsupported V4.1 native backbone residency")?;
    let gpu_embedding = embedding_placement(args.embedding_placement, total) == crate::shared::memory::EmbedPlacement::Gpu;
    let target_layout = crate::families::deepseek_v41::weight_layout::target_layout(catalog,
        (ranks == 2).then(crate::families::deepseek_v41::v41_backbone_cache::CachePlacement::encoder_decoder),
        gpu_embedding, crate::families::deepseek_v41::v41_tensors::fp8_head(),
        ranks == 2 && args.tp2_query_projection, ranks == 2 && args.tp2_output_projection)?;
    let weights = owners::target_arena_demands(&target_layout);
    let manifest = owners::native_manifest(&args.native_lib, "V41_FP8_AOT.json")?;
    let programs = owners::NativePrograms::new(&manifest, u32::try_from(lib.sm_count()?)?)?;
    // Every owner serve allocates: the resolved decode lanes, the prefill slots' storage.
    let shape = super::AdmittedPrefill::resolve(args)?;
    let passes = shape.waves;
    let lanes = args.resolved_decode_lanes();
    let decode_rows = args.resolved_decode_rows();
    let mut target = programs.target(u64::from(decode_rows), lanes, shape.reserve_rows() as u64,
        u64::from(capacity), ranks, passes, u64::from(args.concurrency),
        crate::families::deepseek_v41::v41_tensors::fp8_head(),
        ranks == 1 && BackboneExecution::window_batch_enabled())?;
    if ranks == 1 { validate_engram_rows(&target, shape.reserve_rows(), decode_rows as usize, lanes)?; }
    // Test builds retain the materialized query reference buffer; production
    // intentionally has no such owner.
    #[cfg(test)]
    for lane in 0..lanes {
        target.push(Demand::new(0, Category::Workspace,
            format!("lane {lane} test query reference"), u64::from(capacity) * 65536, Basis::Formula));
    }
    let mut startup = if ranks == 1 { vec![owners::vocabulary_load_phase(&target_layout.ranks[0],
        crate::families::deepseek_v41::v41_tensors::fp8_head())?] } else { Vec::new() };
    ensure!(args.resolved_prefix_entries() <= 128, "invalid retained-turn limit");
    let slots = super::prefix::Arenas::slots_for(args) as u64;
    let mut target_owners = owners::TargetOwners::new(weights, target, ranks,
        owners::transports_bytes(u64::from(decode_rows), u64::from(lanes), u64::from(capacity), args.peers.len(), passes, cuteafd_core::SparkReplyFormat::resolve(cuteafd_core::spark_reply::requested().prefill, false))?, slots)?;
    let draft = if args.dspark {
        let draft_marks = super::prefix::Arenas::draft_mark_bytes(usize::try_from(slots)?)?;
        let mut draft = if ranks == 1 {
            crate::families::deepseek_v41::v41_experts::dspark::DsparkWeights::single_inventory(
                lib, catalog, capacity, decode_rows, args.concurrency, lanes, cuteafd_core::MAX_DSPARK_PROPOSALS)?
        } else {
            crate::shared::memory::device::Device { library: lib, id: 1 }.run(||
                crate::families::deepseek_v41::v41_experts::dspark::DsparkWeights::distributed_inventory(
                    lib, catalog, capacity, decode_rows, args.concurrency, lanes, cuteafd_core::MAX_DSPARK_PROPOSALS,
                    args.tp2_dspark_experts, 64640, draft_marks))?
        };
        draft.marks = draft_marks as u64;
        startup.extend(target_owners.draft_load_phases(&draft)?);
        Some(draft)
    } else { None };
    let mut weight_arenas = target_layout.ranks.clone();
    if local_vision_owner(cuteafd_api::openai::vision_input_enabled(), args.vision_peers.is_some()) {
        // The tower's arena (root, logical claim, tail) and its execution
        // buffers are separate owners allocated together on its thread.
        let arena = cuteafd_loader::placement::families::deepseek_v41::weight_layout::vision_layout_from_headers(
            catalog.tensors().iter().map(|tensor| &tensor.metadata))?;
        let device = crate::families::deepseek_v41::v41_vision::VisionRuntime::device_bytes(catalog, 9216)? as u64;
        let scratch = device.checked_sub(arena.bytes() as u64).context("vision scratch underflow")?;
        target_owners.add_vision(owners::arena_demand(0, &arena))?;
        target_owners.add_vision(Demand::new(0, Category::Workspace, "vision scratch", scratch, Basis::Formula))?;
        weight_arenas.push(arena);
    }
    let fixed_demands = target_owners.fixed;
    let fixed = fixed_demands.iter().try_fold(0u64, |n, d|
        n.checked_add(d.bytes).context("startup fixed-owner overflow"))?;
    let expert_rows = cuteafd_core::coordinator_programs::v41_aot_rows(capacity)
        .context("invalid local expert capacity")?;
    let experts = expert_demands(lib, catalog, expert_rows, ranks)?;
    let workspace = if ranks == 1 { local_workspace(lib, catalog, args, expert_rows)? } else {
        let lane = |rows, unit| crate::families::deepseek_v41::v41_experts::tp2_ffn::Storage::storage_bytes(lib, rows, unit, catalog.nvfp4().is_some());
        (lane(shape.reserve_rows() as u32, capacity)? + usize::from(lanes) * lane(decode_rows, decode_rows)?) as u64
    };
    // Native geometry queries may initialize modules. Observe that CUDA cost
    // only after every query, still before payloads or retained device owners.
    let mut memory = Vec::new();
    for gpu in 0..ranks {
        lib.cuda_set_device(gpu as i32)?;
        memory.push(measured_pool_memory(lib)?);
    }
    lib.cuda_set_device(0)?;
    let pool = resolve_with_owners(args, &memory, experts, workspace, &vec![0; ranks], usize::from(ranks == 2),
        &fixed_demands, &weight_arenas, &startup, draft.as_ref(), preweight_context)
        .with_context(|| format!("V4.1 startup refused before weights: fixed owners {fixed}"))?;
    tracing::info!(fixed_owner_bytes=fixed, admitted_cache_bytes=?pool.cache_bytes,
        host_ledger=?pool.host_ledger, "V4.1 single allocation-owner startup admission before weight loads");
    Ok(pool)
}

/// The Engram upload planes are formula owners, separate from the gates:
/// the prefill slots' one shared row plane over the `reserve` rows (each
/// in-flight unit's rows a window of it, never unit scratch) and each of the
/// `lanes` decode lanes' private planes at `decode_rows`, all on the gate GPU (GPU0).
fn validate_engram_rows(target: &[Demand], reserve: usize, decode_rows: usize, lanes_expected: u8) -> Result<()> {
    use cuteafd_core::memory_layout::Basis;
    let row_bytes = cuteafd_loader::ENGRAM_DEVICE_ROW_BYTES as u64;
    let rows = target.iter().filter(|d| d.group.ends_with(" engram rows")).collect::<Vec<_>>();
    let slots = rows.iter().filter(|d| d.group == "prefill slots engram rows").collect::<Vec<_>>();
    let lanes = rows.iter().filter(|d| d.group.starts_with("lane ")).collect::<Vec<_>>();
    ensure!(rows.iter().all(|d| d.gpu == 0 && d.basis == Basis::Formula)
        && rows.len() == 1 + usize::from(lanes_expected) && slots.len() == 1 && lanes.len() == usize::from(lanes_expected)
        && slots[0].bytes == reserve as u64 * row_bytes
        && lanes.iter().all(|d| d.bytes == decode_rows as u64 * row_bytes),
        "V4.1 Engram upload admission differs from the reserve row plane and the decode lanes' rows: {:?}",
        rows.iter().map(|d| (d.group.as_str(), d.gpu, d.bytes)).collect::<Vec<_>>());
    Ok(())
}

// Remote vision reserves its tower on the Spark, never in the RTX startup bound.
fn local_vision_owner(enabled: bool, remote: bool) -> bool {
    enabled && !remote
}

#[cfg(test)]
mod startup_tests {
    use super::families::deepseek_v41::owners;
    /// The planner's own target list (decode lanes + prefill slot set) passes
    /// the Engram check at every pinned depth, and the check still refuses a
    /// missing, mis-sized or misplaced owner.
    #[test]
    fn engram_row_admission_matches_the_slot_set_and_decode_lanes() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let manifest = cuteafd_loader::plan::testing::write_v41_workspaces(dir.path());
        let fp8: serde_json::Value = serde_json::from_slice(&std::fs::read(
            manifest.parent().unwrap().join("V41_FP8_AOT.json"))?)?;
        let programs = super::families::deepseek_v41::owners::NativePrograms::new(&fp8, 188)?;
        for k in 2..=4u64 {
            let unit = cuteafd_loader::serving_capacity::prefill_waves::unit_rows(k);
            let reserve = (k * unit) as usize;
            let target = programs.target(owners::DECODE_LANE_ROWS, 2, reserve as u64, unit, 1, k as usize, 16,
                super::families::deepseek_v41::resident::Fp8Head::Off, true)?;
            super::validate_engram_rows(&target, reserve, owners::DECODE_LANE_ROWS as usize, 2)?;
            assert!(super::validate_engram_rows(&target, reserve - 64, owners::DECODE_LANE_ROWS as usize, 2).is_err(), "reserve mismatch");
            let missing: Vec<_> = target.iter().filter(|d| d.group != "lane 1 engram rows").cloned().collect();
            assert!(super::validate_engram_rows(&missing, reserve, owners::DECODE_LANE_ROWS as usize, 2).is_err(), "missing decode lane");
            let mut moved = target.clone();
            moved.iter_mut().find(|d| d.group == "prefill slots engram rows").unwrap().gpu = 1;
            assert!(super::validate_engram_rows(&moved, reserve, owners::DECODE_LANE_ROWS as usize, 2).is_err(), "off the gate GPU");
            // One lane: exactly lane 0's planes; a second lane's would be unplanned.
            let one = programs.target(owners::DECODE_LANE_ROWS, 1, reserve as u64, unit, 1, k as usize, 16,
                super::families::deepseek_v41::resident::Fp8Head::Off, true)?;
            super::validate_engram_rows(&one, reserve, owners::DECODE_LANE_ROWS as usize, 1)?;
            assert!(super::validate_engram_rows(&target, reserve, owners::DECODE_LANE_ROWS as usize, 1).is_err(), "second lane charged");
        }
        Ok(())
    }

    #[test]
    fn verifier_extent_matches_heads_sparse_admission_and_planner() -> anyhow::Result<()> {
        use crate::families::deepseek_v41::graph_policy;
        use crate::families::deepseek_v41::v41_target_head::{
            TargetHeadWave, distributed_target::DistributedTargetHead,
        };
        let rows = cuteafd_core::V41_VERIFY_ROWS;
        assert_eq!(rows, 64);
        assert_eq!(graph_policy::max_decode_rows() as usize, rows);
        assert_eq!(cuteafd_core::MAX_DSPARK_PROPOSALS, 7);
        let sparse_growth = cuteafd_ffi::V41SparseAttention::split_scratch_bytes(rows, 10)?
            + cuteafd_ffi::V41SparseAttention::batch_descriptor_bytes(rows)?
            - cuteafd_ffi::V41SparseAttention::split_scratch_bytes(48, 10)?
            - cuteafd_ffi::V41SparseAttention::batch_descriptor_bytes(48)?;
        let single = 2
            * (TargetHeadWave::device_bytes(rows)? - TargetHeadWave::device_bytes(48)?
                + sparse_growth);
        assert_eq!(
            single as u64,
            cuteafd_loader::placement::families::deepseek_v41::verify_workspace_growth(1, 0)
        );
        let wide = DistributedTargetHead::device_bytes(rows, 64640)?;
        let narrow = DistributedTargetHead::device_bytes(48, 64640)?;
        for rank in 0..2 {
            assert_eq!(
                (2 * (wide[rank] - narrow[rank] + sparse_growth)) as u64,
                cuteafd_loader::placement::families::deepseek_v41::verify_workspace_growth(2, rank)
            );
        }
        Ok(())
    }

    #[test]
    fn startup_vision_bound_only_charges_enabled_rtx_fallback() {
        assert!(super::local_vision_owner(true, false));
        assert!(!super::local_vision_owner(true, true));
        assert!(!super::local_vision_owner(false, false));
        assert!(!super::local_vision_owner(false, true));
    }
    #[test]
    fn embedding_profile_preserves_explicit_overrides_and_pro_default() {
        use crate::shared::memory::EmbedPlacement::{Gpu, Host};
        for total in [31usize << 30, 32usize << 30, 96usize << 30] {
            assert_eq!(super::embedding_placement(Some(Gpu), total), Gpu);
            assert_eq!(super::embedding_placement(Some(Host), total), Host);
            assert_eq!(
                super::embedding_placement(None, total),
                if total <= 32usize << 30 { Host } else { Gpu }
            );
        }
    }
}

/// One shared decision before cache or conditional routed weights are allocated.
/// `memory` is the context/module inventory less subsequent live owners.
pub(super) struct Admitted {
    pub served_context: u32,
    pub expert_usage: Option<cuteafd_core::expert_usage::Geometry>,
    pub pages: [usize; 4],
    pub cache_bytes: Vec<usize>,
    /// Per-GPU `dmabuf KV plane alignment` pad charged into the device ledger when
    /// `HOST_CACHE_PLACEMENT=spark` is active (`0` when local).
    pub dmabuf_kv_pad_bytes: Vec<usize>,
    pub global_bytes: usize,
    pub reservation_bytes: Vec<usize>,
    pub placement: Placement,
    pub host: families::deepseek_v41::admission::HostFacts,
    pub host_ledger: cuteafd_core::memory_layout::HostLayout,
    pub host_cache_decision: cuteafd_core::remote_arena::HostCachePlacementDecision,
    pub spark_kv_grant: Option<cuteafd_core::remote_arena::RemoteArenaGrant>,
    /// The admitted plan, kept so the Ready boundary can verify its predicted
    /// runtime-base owners against the device without re-solving.
    pub solved: cuteafd_loader::placement::planner::ResolvedPlan,
    /// The checkpoint header the plan was admitted from, kept for the pre-pool
    /// measurement's pool re-fit (never re-read from disk).
    pub config: serde_json::Value,
    /// The pool policy's ceiling, exactly the value `prepare` bounded the
    /// solve with.
    pub maximum_pool_tokens: u64,
}

impl Admitted {
    pub(super) fn spark_host_cache_active(&self) -> bool {
        self.host_cache_decision.resolved
            == cuteafd_core::remote_arena::ResolvedHostCachePlacement::Spark
    }

    /// Admitted per-GPU KV device budget (`cache_bytes[gpu] + dmabuf_kv_pad_bytes[gpu]`), derived
    /// strictly from the admitted device ledger so `BackboneCache::new_*_with_dmabuf`'s
    /// `needed <= budget` check genuinely enforces the reserved dma-buf alignment pad.
    pub(super) fn kv_device_budgets(&self) -> Result<Vec<usize>> {
        ensure!(
            self.cache_bytes.len() == self.dmabuf_kv_pad_bytes.len(),
            "V4.1 admitted cache_bytes ({}) and dmabuf_kv_pad_bytes ({}) length mismatch",
            self.cache_bytes.len(),
            self.dmabuf_kv_pad_bytes.len()
        );
        self.cache_bytes
            .iter()
            .zip(&self.dmabuf_kv_pad_bytes)
            .map(|(&cache, &pad)| {
                cache
                    .checked_add(pad)
                    .context("V4.1 admitted KV device budget overflow")
            })
            .collect()
    }
}

pub(super) fn local_workspace(
    lib: &cuteafd_ffi::NativeLibrary,
    catalog: &cuteafd_loader::OfficialV41Catalog,
    args: &crate::cli::NativeServeArgs,
    rows: u32,
) -> Result<u64> {
    if args.rtx_expert_layers == LocalLayers::Count(0) {
        return Ok(0);
    }
    use crate::families::deepseek_v41::v41_experts::local::LocalExpertWave;
    let lane = |rows: u32| LocalExpertWave::device_bytes_for(lib, rows, catalog.nvfp4().is_some());
    // One local expert wave per prefill slot at the unit, one per decode lane
    // at decode width.
    let slots = super::AdmittedPrefill::resolve(args)?.waves;
    let decode_cap = super::decode_expert_capacity(args.resolved_decode_rows())?;
    Ok((lane(rows)?.checked_mul(slots).context("local serving lanes overflow")?
        + usize::from(args.resolved_decode_lanes()) * lane(decode_cap)?) as u64)
}

/// With `draft`, the sample must precede all draft weights, runtime buffers and
/// the draft-mark arena. `None` is for samples that already contain those owners.
pub(super) fn resolve(
    args: &crate::cli::NativeServeArgs,
    memory: &[(usize, usize)],
    experts: Vec<ExpertCost>,
    workspace: u64,
    deferred: &[u64],
    minimum: usize,
    draft: Option<&families::deepseek_v41::DraftInventory>,
) -> Result<Admitted> {
    resolve_with_owners(args, memory, experts, workspace, deferred, minimum, &[], &[], &[], draft, &[])
}

/// `startup` contains full sequential peaks above `memory`, never staging-only
/// deltas. Draft owners supplied separately must not also appear in `owners`.
/// `preweight_context` holds the measured pre-weight occupancy per rank.
/// Empty uses the supplied availability sample, also as one named owner.
///
/// One typed request over the sampled owners: the same component contract the
/// offline planner admits decides the pool and the local expert prefix, and
/// execution consumes that placement without sampling memory again.
pub(super) fn resolve_with_owners(
    args: &crate::cli::NativeServeArgs,
    memory: &[(usize, usize)],
    experts: Vec<ExpertCost>,
    workspace: u64,
    deferred: &[u64],
    minimum: usize,
    owners: &[Demand],
    weight_arenas: &[cuteafd_loader::serving_capacity::WeightArenaLayout],
    startup: &[Demand],
    draft: Option<&families::deepseek_v41::DraftInventory>,
    preweight_context: &[u64],
) -> Result<Admitted> {
    #[cfg(not(test))]
    let host_memory = cuteafd_loader::formats::mapped_preload::host_memory_before_process()?;
    #[cfg(test)]
    let host_memory = (1u64 << 40, 1u64 << 40);
    // At startup admission time, always compute the real HostCache-first SparkRemoteArenaPlan
    // (`remote-arena/kv` FIRST, `remote-arena/engram` SECOND) against live per-rank Spark
    // capacities and routed-expert loads.
    // - Explicit `ENGRAM_PLACEMENT=spark` passes `Some(&RemoteArenaDecision::Commit)` so startup
    //   admits Remote Engram whenever both HostCache + Engram fit (driving SparkNest host-push or
    //   M2c RDMA_WRITE fill during Spark admission) and fails closed with the exact HostCache-first
    //   shortfall reason when remaining Spark RAM after HostCache is insufficient.
    // - `ENGRAM_PLACEMENT=auto` keeps `spark_engram_commit = None` until #407 attaches the live
    //   `ENGRAM_SERVING` RDMA reader factory into `EngramPipeline::new_admitted_with_placement`,
    //   preserving existing default V4.1 6-Spark launches (where `MAPPED_SCALE_PRELOAD_GIB`
    //   defaults to 0) while still computing and recording the HostCache-first `SparkRemoteArenaPlan`.
    let explicit_spark_commit = cuteafd_core::remote_arena::RemoteArenaDecision::Commit;
    let spark_engram_commit = (args.engram_placement.into_mode()
        == cuteafd_core::remote_arena::EngramPlacementMode::Spark)
        .then_some(&explicit_spark_commit);
    resolve_with_owners_for_host_with_catalog(
        args,
        memory,
        experts,
        workspace,
        deferred,
        minimum,
        owners,
        weight_arenas,
        startup,
        draft,
        preweight_context,
        host_memory,
        spark_engram_commit,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn resolve_with_owners_with_catalog(
    args: &crate::cli::NativeServeArgs,
    memory: &[(usize, usize)],
    experts: Vec<ExpertCost>,
    workspace: u64,
    deferred: &[u64],
    minimum: usize,
    owners: &[Demand],
    weight_arenas: &[cuteafd_loader::serving_capacity::WeightArenaLayout],
    startup: &[Demand],
    draft: Option<&families::deepseek_v41::DraftInventory>,
    preweight_context: &[u64],
    catalog: &cuteafd_loader::OfficialV41Catalog,
) -> Result<Admitted> {
    let host_memory = (1u64 << 40, 1u64 << 40);
    let explicit_spark_commit = cuteafd_core::remote_arena::RemoteArenaDecision::Commit;
    let spark_engram_commit = (args.engram_placement.into_mode()
        == cuteafd_core::remote_arena::EngramPlacementMode::Spark)
        .then_some(&explicit_spark_commit);
    resolve_with_owners_for_host_with_catalog(
        args,
        memory,
        experts,
        workspace,
        deferred,
        minimum,
        owners,
        weight_arenas,
        startup,
        draft,
        preweight_context,
        host_memory,
        spark_engram_commit,
        Some(catalog),
    )
}

#[allow(clippy::too_many_arguments)]
fn resolve_with_owners_for_host_with_catalog(
    args: &crate::cli::NativeServeArgs,
    memory: &[(usize, usize)],
    experts: Vec<ExpertCost>,
    workspace: u64,
    deferred: &[u64],
    minimum: usize,
    owners: &[Demand],
    weight_arenas: &[cuteafd_loader::serving_capacity::WeightArenaLayout],
    startup: &[Demand],
    draft: Option<&families::deepseek_v41::DraftInventory>,
    preweight_context: &[u64],
    host_memory: (u64, u64),
    spark_engram_commit: Option<&cuteafd_core::remote_arena::RemoteArenaDecision>,
    preloaded_catalog: Option<&cuteafd_loader::OfficialV41Catalog>,
) -> Result<Admitted> {
    use families::deepseek_v41::admission::{
        self, live_budgets, production_request, Owner, ProductionInput,
    };
    use cuteafd_core::memory_layout::Category;
    use cuteafd_loader::placement::planner::{Operation, PrefillShape};
    cuteafd_core::concurrency::validate("deepseek_v41", u64::from(args.concurrency))?;
    let ranks = memory.len();
    ensure!(
        matches!(ranks, 1 | 2) && deferred.len() == ranks && minimum <= experts.len()
            && (preweight_context.is_empty() || preweight_context.len() == ranks),
        "invalid V4.1 admission inventory"
    );
    ensure!(
        (0..=1_048_576).contains(&args.max_context_tokens),
        "invalid V4.1 context limit"
    );
    let onboard = args.rtx_expert_layers.onboard(experts.len());
    if let Onboard::Layers(count) = onboard {
        ensure!(
            count <= experts.len(),
            "explicit V4.1 prefix exceeds available expert inventory"
        );
    }
    // The sampled total is already the device cap (`GPU_MEMORY_CAP`, applied
    // by `cuda_memory_info`); the named reserve is kept free inside it.
    let mut ceilings = Vec::with_capacity(ranks);
    let mut cards = Vec::with_capacity(ranks);
    for (gpu, &(free, total)) in memory.iter().enumerate() {
        ensure!(total > 0 && free <= total, "invalid GPU {gpu} memory sample");
        ceilings.push(total);
        let free = if let Some(&context) = preweight_context.get(gpu) {
            (total as u64).checked_sub(context).context("V4.1 context sample exceeds physical capacity")?
        } else { free as u64 };
        cards.push((total as u64, total as u64, free));
    }
    let config: serde_json::Value = serde_json::from_slice(&std::fs::read(args.snapshot.join("config.json"))?)?;
    let maximum = cuteafd_loader::serving_capacity::checkpoint_context_limit(&config)?
        .context("V4.1 checkpoint lacks context capability")?;
    ensure!(u64::from(args.max_context_tokens) <= maximum, "V4.1 context exceeds checkpoint capability");
    let serving_context = cuteafd_loader::placement::planner::Context::resolve(
        if args.max_context_tokens == 0 { maximum } else { u64::from(args.max_context_tokens) },
        Some(u64::from(args.max_context_tokens)));
    let context = serving_context.maximum;
    let totals = memory.iter().map(|&(_, total)| total as u64).collect::<Vec<_>>();
    let tails = args.concurrency as u64 + 2 * args.resolved_prefix_entries() as u64;
    let requested = if let Some(bytes) = args.kv_pool_size.filter(|_| args.pool_tokens.is_none()) {
        let groups = bytes.0 as u64 / (5 * 256 * 356);
        ensure!(groups > tails && groups <= 131072,
            "explicit KV byte pool is outside physical/admission limits");
        Some((groups - tails) * 512)
    } else { args.pool_tokens };
    let mut facts = cuteafd_loader::placement::PoolFacts::new(serving_context, requested, 512);
    let geometry = cuteafd_loader::serving_capacity::deepseek_v41_cache_geometry(&config, ranks)?;
    facts.memory = geometry.ranks.iter().zip(&totals).map(|(rank, &available_bytes)|
        cuteafd_loader::placement::PoolMemory { available_bytes, bytes_per_unit: rank.persistent_unit_bytes }).collect();
    facts.encoding_limit = Some(131_072u64.saturating_sub(tails) * 512);
    let pool = cuteafd_loader::placement::prepare_pool(facts)?;
    // An explicit pool below the pinned context is the first typed refusal;
    // zero and an omitted pool both selected automatic admission above.
    pool.validate_explicit()?;
    // The family executor's shape: the live capacity the chunk rounds to and
    // the configured units in flight.
    let prefill = PrefillShape {
        rows: u64::from(
            cuteafd_core::coordinator_programs::v41_live_rows(args.prefill_batch_tokens)
                .context("invalid V4.1 prefill batch")?,
        ),
        waves: u64::from(args.prefill_waves),
    };
    // One graph arena per coordinator GPU, charged before KV sizing. The
    // daemon's bounded device cache spends it; a measured warmup never shrinks
    // or replaces the configured reserve.
    let mut allowances = Vec::new();
    for gpu in 0..memory.len() {
        allowances.push(admission::graph_allowance(memory.len(), gpu, args.resolved_decode_lanes(), args.resolved_decode_rows(),
            args.decode_graphs, args.decode_graph_buckets.into())?);
    }
    let mut retained = owners.iter().map(Owner::from_demand).collect::<Vec<_>>();
    for (gpu, &bytes) in deferred.iter().enumerate().filter(|(_, &bytes)| bytes > 0) {
        retained.push(Owner::charged(
            gpu as u8,
            Category::Transport,
            "deferred serving lanes and setup",
            bytes as u64,
        ));
    }
    let host_cache_mode = args.prefix.host_cache_placement.into_mode();
    let spark_host_cache_requested =
        host_cache_mode == cuteafd_core::remote_arena::HostCachePlacementMode::Spark;
    let dmabuf_kv_pad_bytes = if spark_host_cache_requested {
        ensure!(
            !args.peers.is_empty(),
            "HOST_CACHE_PLACEMENT=spark requires at least one Spark peer"
        );
        ensure!(
            args.prefix.host_cache_bytes.enabled() && args.resolved_prefix_entries() > 0,
            "HOST_CACHE_PLACEMENT=spark requires an enabled prefix host cache quota and nonzero prefix_cache_entries"
        );
        // Any single GPU can own up to all 4 compressed sources depending on `CachePlacement`
        // (TP1 owns all 4; TP2 `encoder_decoder()` places `[0, 0, 0, 1]` = 3 on GPU0). Derive the
        // exact worst-case per-GPU pad across all page residues directly from `BackboneCache` /
        // `SourceCache`'s real `dmabuf_overalloc_bytes` plane helpers.
        let dmabuf_pad = u64::try_from(
            crate::families::deepseek_v41::v41_backbone_cache::BackboneCache::max_dmabuf_pad_per_gpu()?,
        )?;
        for gpu in 0..ranks {
            retained.push(Owner::charged(
                gpu as u8,
                Category::Transport,
                "dmabuf KV plane alignment",
                dmabuf_pad,
            ));
        }
        vec![usize::try_from(dmabuf_pad)?; ranks]
    } else {
        vec![0usize; ranks]
    };
    let config = serde_json::from_slice(&std::fs::read(args.snapshot.join("config.json"))?)?;
    let limit = crate::shared::memory::budget::resident_weight_limit().0;
    let formats = cuteafd_core::spark_reply::requested();
    let sparks =
        cuteafd_loader::serving_capacity::spark_memory::runtime_bytes(&args.peers.iter().map(ToString::to_string).collect::<Vec<_>>())?;
    let engram_placement = args.engram_placement.into_mode();
    let owned_catalog;
    let catalog = match preloaded_catalog {
        Some(catalog) => catalog,
        None => {
            owned_catalog = cuteafd_loader::read_expert_catalog(&args.snapshot)?;
            &owned_catalog
        }
    };
    let headers = catalog.tensors().iter().map(|tensor| &tensor.metadata).collect::<Vec<_>>();
    let explicit_prefix = match args.prefix.host_cache_bytes {
        crate::shared::prefix::HostBudget::Auto => None,
        crate::shared::prefix::HostBudget::Bytes(bytes) => Some(bytes),
    };
    let prefix_enabled = args.prefix.host_cache_bytes.enabled() && args.resolved_prefix_entries() > 0;
    let host_chunk = crate::shared::prefix::PrefixArgs::host_chunk_bytes(super::prefix::layout(1, args.dspark));
    let preload_cap = cuteafd_loader::plan::mapped_scale_preload_bytes(args.mapped_scale_preload_gib)?;

    let total_routed_layers = catalog.routed_experts().layers;
    let compute_spark_leftovers = |onboard_layers: usize| -> Result<Vec<u64>> {
        if sparks.is_empty() {
            return Ok(Vec::new());
        }
        let spark_layers: Vec<usize> = (onboard_layers..total_routed_layers).collect();
        let spark_io_bytes = if spark_layers.is_empty() {
            0
        } else {
            let geometry = catalog.routed_experts().geometry()?;
            spark_model(
                &catalog,
                prefill.rows as u32,
                u8::try_from(prefill.waves)?,
                args.resolved_decode_lanes(),
                args.resolved_decode_rows(),
                catalog.nvfp4().is_some(),
                args.peers.len(),
            )?
            .ring_bytes(geometry)? as u64
        };
        admission::v41_spark_leftover_bytes(
            &catalog,
            &sparks,
            &spark_layers,
            prefill.waves,
            spark_io_bytes,
        )
    };

    let prepare_host = |leftovers: &[u64],
                        mode: cuteafd_core::remote_arena::EngramPlacementMode,
                        commit: Option<&cuteafd_core::remote_arena::RemoteArenaDecision>|
     -> Result<admission::HostFacts> {
        admission::HostFacts::prepare_with_spark_plan(
            &config,
            &headers,
            prefill,
            args.resolved_decode_lanes(),
            ranks,
            args.peers.len(),
            context,
            args.concurrency as u64,
            args.dspark,
            explicit_prefix,
            prefix_enabled,
            host_chunk,
            host_memory,
            preload_cap,
            None,
            mode,
            args.engram_warm,
            (!leftovers.is_empty()).then_some(leftovers),
            commit,
            None,
        )
    };

    let host_embedding_bytes =
        if embedding_placement(args.embedding_placement, memory[0].1) == crate::shared::memory::EmbedPlacement::Host {
            catalog
                .tensors()
                .iter()
                .filter(|tensor| tensor.metadata.name == "embed.weight")
                .map(|tensor| tensor.metadata.byte_length)
                .sum()
        } else {
            0
        };
    let mut blas = families::deepseek_v41::owners::blas_owners(
        ranks,
        crate::shared::target_head::TargetHead::configured().blas_head(
            !crate::families::deepseek_v41::v41_tensors::fp8_head().target(),
        ),
        draft.is_some(),
    )?;
    if local_vision_owner(cuteafd_api::openai::vision_input_enabled(), args.vision_peers.is_some()) {
        use cuteafd_loader::placement::planner::{Activation, Lifetime, Location, serving::BlasOwners};
        blas.push(BlasOwners {
            name: "V4.1 local vision".into(),
            process: "coordinator".into(),
            thread: "v41/blas/media".into(),
            location: Location::coordinator(0),
            gemm: true,
            lt: false,
            lifetime: Lifetime::RESIDENT,
            activation: Activation::always(),
        });
    }
    let mut budgets = live_budgets(&cards, &sparks)?;
    budgets.extend(
        admission::production_budgets(
            &cards.iter().map(|&(total, ceiling, _)| (total, ceiling)).collect::<Vec<_>>(),
            0,
            Some(host_memory),
            0,
            &[],
        )?
        .into_iter()
        .filter(|budget| budget.locations.contains(&cuteafd_loader::placement::planner::Location::HOST)),
    );
    let expert_usage = args.expert_usage_enabled()?;
    let request = production_request(
        serving_context,
        pool.requested(),
        onboard,
        prefill,
        Operation::Serving,
        limit,
        formats,
    );
    let startup_owners: Vec<Owner> = startup.iter().map(Owner::from_demand).collect();
    let solve_for = |host: &admission::HostFacts| -> Result<admission::AdmittedV41> {
        let mut owners_vec = retained.clone();
        if host_embedding_bytes > 0 {
            owners_vec.push(
                Owner::host(Category::Embedding, "embedding", host_embedding_bytes)
                    .at(cuteafd_loader::placement::planner::Location::PINNED),
            );
        }
        owners_vec.extend(host.owners.clone());
        let mut allowances_vec = allowances.clone();
        allowances_vec.extend(host.estimates.clone());
        let input = ProductionInput {
            blas: blas.clone(),
            expert_usage,
            config: &config,
            gpus: ranks,
            context,
            pool: pool.clone(),
            prefill,
            concurrency: args.concurrency as u64,
            retained_turns: args.resolved_prefix_entries() as u64,
            replicated: args.tp2_attention,
            spark_ranks: args.peers.len(),
            onboard_minimum: minimum,
            onboard_counts: None,
            experts: experts.clone(),
            workspace,
            owners: owners_vec,
            weight_arenas: weight_arenas.to_vec(),
            startup: startup_owners.clone(),
            allowances: allowances_vec,
            draft: draft.cloned(),
            encoders: Vec::new(),
            media_cache_bytes: 0,
            resident_weight_limit: limit,
            spark_reply_formats: formats,
            operation: Operation::Serving,
            budgets: budgets.clone(),
        };
        Ok(input.prepare()?.admit(request.clone())?)
    };

    // Initial Spark leftover computation uses the known local onboarding floor (`Count(n)` or
    // `minimum` for `Auto`). If `Auto` onboarding frees additional Spark RAM beyond `minimum`
    // and the conservative estimate left Engram tight, refine once using the exact solved
    // RTX onboarding count before deciding HostCache-first Spark Engram eligibility.
    let initial_onboard = match onboard {
        Onboard::Layers(count) => count,
        Onboard::Auto => minimum,
    };
    let initial_leftovers = compute_spark_leftovers(initial_onboard)?;
    let initial_host = prepare_host(&initial_leftovers, engram_placement, spark_engram_commit);
    let needs_auto_refinement = onboard == Onboard::Auto
        && !sparks.is_empty()
        && minimum < experts.len()
        && engram_placement != cuteafd_core::remote_arena::EngramPlacementMode::Local
        && match &initial_host {
            Err(_) => true,
            Ok(h) => h
                .spark_remote_arena_plan
                .as_ref()
                .is_some_and(|plan| !plan.engram_granted()),
        };
    let (host, admitted) = if needs_auto_refinement {
        // Solve RTX onboarding under Local host facts first to determine exact Spark layers.
        let probe_host = prepare_host(
            &initial_leftovers,
            cuteafd_core::remote_arena::EngramPlacementMode::Local,
            None,
        )?;
        let probe_admitted = solve_for(&probe_host)?;
        let solved_onboard = probe_admitted.placement.onboard_layers;
        if solved_onboard > initial_onboard {
            let refined_leftovers = compute_spark_leftovers(solved_onboard)?;
            let refined_host = prepare_host(&refined_leftovers, engram_placement, spark_engram_commit)?;
            let refined_admitted = solve_for(&refined_host)?;
            (refined_host, refined_admitted)
        } else {
            let host = initial_host?;
            let admitted = solve_for(&host)?;
            (host, admitted)
        }
    } else {
        let host = initial_host?;
        let admitted = solve_for(&host)?;
        (host, admitted)
    };
    let (host_cache_decision, spark_kv_grant) = match host_cache_mode {
        cuteafd_core::remote_arena::HostCachePlacementMode::Local => (
            cuteafd_core::remote_arena::HostCachePlacementDecision {
                requested: host_cache_mode,
                resolved: cuteafd_core::remote_arena::ResolvedHostCachePlacement::Local,
                reason: "explicit HOST_CACHE_PLACEMENT=local".into(),
            },
            None,
        ),
        cuteafd_core::remote_arena::HostCachePlacementMode::Auto => (
            cuteafd_core::remote_arena::HostCachePlacementDecision {
                requested: host_cache_mode,
                resolved: cuteafd_core::remote_arena::ResolvedHostCachePlacement::Local,
                reason: "HOST_CACHE_PLACEMENT=auto preserves local pinned host tier until hardware G2-G6 qualification".into(),
            },
            None,
        ),
        cuteafd_core::remote_arena::HostCachePlacementMode::Spark => {
            let spark_plan = host.spark_remote_arena_plan.as_ref().context(
                "HOST_CACHE_PLACEMENT=spark requires a Spark RemoteArena plan across live Spark peers",
            )?;
            let grant = spark_plan.kv.per_rank_grant.with_context(|| {
                format!(
                    "HOST_CACHE_PLACEMENT=spark refused: Spark cluster has insufficient leftover RAM for remote-arena/kv (requested={} B, granted={} B)",
                    spark_plan.kv.requested_cluster_bytes,
                    spark_plan.kv.granted_cluster_bytes,
                )
            })?;
            ensure!(
                grant.bytes > 0,
                "HOST_CACHE_PLACEMENT=spark refused: zero per-rank remote-arena/kv grant"
            );
            (
                cuteafd_core::remote_arena::HostCachePlacementDecision {
                    requested: host_cache_mode,
                    resolved: cuteafd_core::remote_arena::ResolvedHostCachePlacement::Spark,
                    reason: format!(
                        "explicit HOST_CACHE_PLACEMENT=spark granted {} B/rank ({} B cluster)",
                        grant.bytes, spark_plan.kv.granted_cluster_bytes
                    ),
                },
                Some(grant),
            )
        }
    };
    if let Some(spark_plan) = &host.spark_remote_arena_plan {
        tracing::info!(
            kv_requested_bytes = spark_plan.kv.requested_cluster_bytes,
            kv_granted_bytes = spark_plan.kv.granted_cluster_bytes,
            host_cache_resolved = %host_cache_decision.resolved,
            host_cache_reason = %host_cache_decision.reason,
            engram_granted = spark_plan.engram_granted(),
            engram_resolved = %host.engram_decision.resolved,
            engram_reason = %host.engram_decision.reason,
            "V4.1 HostCache-first Spark RemoteArena admission planned"
        );
    }
    cuteafd_loader::placement::reserve::log_plan(&admitted.solved, "deepseek_v41");
    let host_ledger = admitted.host_ledger(host.prefix_bytes)?;
    let placement = admitted.placement;
    cuteafd_bench::context::ResolvedSettings::placement(&placement).publish();
    let groups = usize::try_from(placement.pool_tokens.div_ceil(512) + tails)?;
    let exact = cuteafd_loader::serving_capacity::deepseek_v41_cache_bytes(
        &config,
        ranks,
        args.concurrency as u64,
        groups as u64,
        args.tp2_attention,
    )?;
    for (gpu, &bytes) in exact.iter().enumerate() {
        ensure!(
            placement.items[gpu]
                .iter()
                .filter(|i| i.category == Category::Kv)
                .map(|i| i.bytes)
                .sum::<u64>()
                == bytes,
            "shared V4.1 cache demand differs from allocator"
        );
    }
    cuteafd_bench::context::set_resolved("kv-pool-size", &(groups * (5 * 256 * 356)).to_string());
    Ok(Admitted {
        served_context: u32::try_from(admitted.solved.served_context())?,
        expert_usage: admitted.expert_usage,
        host, host_ledger,
        host_cache_decision,
        spark_kv_grant,
        pages: [groups, groups, groups, 2 * groups],
        cache_bytes: exact
            .into_iter()
            .map(usize::try_from)
            .collect::<std::result::Result<_, _>>()?,
        dmabuf_kv_pad_bytes,
        global_bytes: groups * (5 * 256 * 356),
        reservation_bytes: ceilings,
        placement,
        solved: admitted.solved,
        maximum_pool_tokens: pool.maximum_tokens(),
        config,
    })
}

/// Publish identity only after measured-pool adoption has finalized owners.
pub(super) fn publish_provenance(args: &crate::cli::NativeServeArgs,
    inventory: &crate::shared::inventory::RuntimeInventory, admitted: &Admitted) -> Result<()> {
    use sha2::{Digest, Sha256};
    let hash = |path: &std::path::Path| -> Result<String> {
        let mut file = std::fs::File::open(path)?;
        let mut digest = Sha256::new();
        std::io::copy(&mut file, &mut digest)?;
        Ok(format!("{:x}", digest.finalize()))
    };
    let manifest = families::deepseek_v41::owners::native_manifest(&args.native_lib, "PROGRAMS.json")?;
    let programs_hash = format!("{:x}", Sha256::digest(serde_json::to_vec(&manifest)?));
    cuteafd_loader::placement::reserve::log_plan(&admitted.solved, "deepseek_v41");
    cuteafd_ffi::memory_ledger::fault::set_inputs(serde_json::json!({
        "memory_reconciliation_provenance": {
            "schema_version": 1, "family": "deepseek_v41",
            "source_commit": env!("CUTEAFD_BUILD_COMMIT"), "source_dirty": env!("CUTEAFD_BUILD_DIRTY"),
            "toolchain": env!("CUTEAFD_BUILD_TOOLCHAIN"), "native_sha256": hash(&args.native_lib)?,
            "programs_sha256": programs_hash, "programs_hash_method": "sha256 canonical serde_json manifest",
            "layout": {"snapshot": args.snapshot, "ranks": inventory.gpus.len(), "concurrency": args.concurrency,
                "context": args.max_context_tokens, "prefill_rows": args.prefill_batch_tokens,
                "attention": format!("{:?}", args.tp2_attention), "dspark": args.dspark,
                "spark_world": args.peers.len()},
            "devices": inventory.gpus, "onboard_layers": admitted.solved.decisions.onboard_layers,
            "prefill": admitted.solved.decisions.prefill,
            "decode_graphs": args.decode_graphs,
            "graph_basis": "layout/rank measured step growth, split by estimate within shared steps"
        }
    }));
    Ok(())
}

/// Native info, not an independently rounded padding formula, determines every
/// resident pack. The checkpoint header supplies staging and EXL3 arena layout.
pub(super) fn expert_demands(
    lib: &cuteafd_ffi::NativeLibrary,
    catalog: &cuteafd_loader::OfficialV41Catalog,
    rows: u32,
    ranks: usize,
) -> Result<Vec<ExpertCost>> {
    let stored = {
        let info = match (ranks, catalog.nvfp4().is_some()) {
            (1, false) => lib.v41_local_expert_info(rows)?,
            (1, true) => lib.v41_nvfp4_local_expert_info(rows)?,
            (2, false) => lib.v41_tp2_expert_info(1)?,
            (2, true) => lib.v41_nvfp4_tp2_expert_info(1)?,
            _ => anyhow::bail!("invalid V4.1 expert owners"),
        };
        info.kernel_intermediate as u64
    };
    (0..40)
        .map(|layer| {
            let mut cost = ExpertCost {
                whole: Bytes2::default(),
                half: [Bytes2::default(); 2],
                tp2: ranks == 2,
                whole_supported: true, spark_ok: true,
            };
            if ranks == 1 {
                cost.whole = families::deepseek_v41::expert_cost(catalog, layer, 1, 0, stored)?;
            } else {
                for rank in 0..2 {
                    cost.half[rank] =
                        families::deepseek_v41::expert_cost(catalog, layer, 2, rank, stored)?;
                }
            }
            Ok(cost)
        })
        .collect()
}

/// The residual bar the memory campaign holds a plan to: a named-owner ledger
/// within this of the device at Ready needs no further attribution.
const RUNTIME_BASE_RESIDUAL_BAR: u64 = 50 << 20;

/// Compare the admitted pre-weight sample (including selected modules) with
/// the device at Ready. Verification only: the pool already exists, so a
/// residual reports later runtime growth without changing placement.
pub(super) fn log_runtime_base(lib: &cuteafd_ffi::NativeLibrary, admitted: &Admitted) -> Result<()> {
    use families::deepseek_v41::admission::{runtime_base_check, runtime_base_components};
    let ranks = admitted.placement.items.len();
    let current = lib.cuda_get_device()?;
    for gpu in 0..ranks {
        lib.cuda_set_device(gpu as i32)?;
        let (free, total) = lib.cuda_memory_info()?;
        let used = (total as u64).saturating_sub(free as u64);
        let components = runtime_base_components(&admitted.solved.facts, gpu as u8);
        let graph_arena = crate::shared::decode_graph::device::snapshots().into_iter()
            .find(|sample| sample.device == gpu as i32).map_or(0, |sample| sample.charged);
        let (predicted, measured) = runtime_base_check(&admitted.solved.facts, gpu as u8, used.saturating_sub(graph_arena))
            .with_context(|| format!("V4.1 runtime base verification on GPU {gpu}"))?;
        ensure!(components.total() == predicted,
            "V4.1 runtime base on GPU {gpu} reports {} charged bytes against a prediction of {predicted}",
            components.total());
        let residual = i128::from(measured) - i128::from(predicted);
        if residual.unsigned_abs() > u128::from(RUNTIME_BASE_RESIDUAL_BAR) {
            tracing::warn!(gpu, context_bytes = components.context_bytes,
                module_bytes = components.module_bytes, predicted_bytes = predicted,
                measured_bytes = measured, residual_bytes = %residual,
                bar_bytes = RUNTIME_BASE_RESIDUAL_BAR,
                "V4.1 predicted runtime base leaves a residual (device state beyond the CUDA context and module images)");
        } else {
            tracing::info!(gpu, context_bytes = components.context_bytes,
                module_bytes = components.module_bytes, predicted_bytes = predicted,
                measured_bytes = measured, residual_bytes = %residual, "V4.1 predicted runtime base");
        }
    }
    lib.cuda_set_device(current)?;
    Ok(())
}

/// Adopt the pre-pool device measurement into the admitted plan (#1634).
///
/// Called once, after the last loading owner and before the KV pool exists:
/// the device's occupancy at that point is exactly the plan's owners plus
/// what the plan cannot name — the driver's 2 MiB backing beyond each live
/// request, and any remaining device state. The measurement is charged as
/// named occupancy and the pool is re-fitted to what the budgets still hold,
/// so a budget-bound boot loses KV instead of discovering the bytes at Ready.
pub(super) fn adopt_measured_pool(
    lib: &cuteafd_ffi::NativeLibrary,
    args: &crate::cli::NativeServeArgs,
    admitted: &mut Admitted,
) -> Result<u32> {
    use cuteafd_ffi::memory_ledger::{Space, snapshot};
    use families::deepseek_v41::admission::{MeasuredOccupancy, adopt_measured, untracked_ready_owners, whole_gpu_reserve};
    // Explicit reserve overrides retain the sampled base but replace the
    // optional runtime-growth owners, so do not reintroduce them here.
    if whole_gpu_reserve() { return Ok(admitted.served_context); }
    let gpus = admitted.placement.items.len();
    let current = lib.cuda_get_device()?;
    let mut measured = Vec::with_capacity(gpus);
    for gpu in 0..gpus {
        lib.cuda_set_device(gpu as i32)?;
        let (free, total) = lib.cuda_memory_info()?;
        let used = (total as u64).saturating_sub(free as u64);
        let device = lib.cuda_get_device()?;
        let ledger = snapshot();
        let tracked = ledger.total(Space::Device, device) as u64;
        let rounding = ledger.granularity.get(&(Space::Device, device)).copied().unwrap_or_default();
        let backing = rounding.tail as u64;
        let named = untracked_ready_owners(&admitted.solved.facts, gpu as u8)?;
        let unattributed = used
            .saturating_sub(tracked)
            .saturating_sub(named)
            .saturating_sub(backing);
        tracing::info!(gpu, used_bytes = used, tracked_bytes = tracked,
            named_bytes = named, backing_bytes = backing,
            large_requests = rounding.large_requests, small_bytes = rounding.small_bytes,
            unattributed_bytes = unattributed,
            "V4.1 pre-pool device measurement");
        measured.push(MeasuredOccupancy { gpu: gpu as u8, backing, unattributed });
    }
    lib.cuda_set_device(current)?;
    let ranks = gpus;
    let slots = args.concurrency as u64;
    let retained = args.resolved_prefix_entries() as u64;
    let adopted = adopt_measured(&admitted.config, ranks, slots, retained,
        args.tp2_attention, admitted.maximum_pool_tokens, &mut admitted.solved, &measured)
        .context("V4.1 pre-pool measurement adoption")?;
    let exact = cuteafd_loader::serving_capacity::deepseek_v41_cache_bytes(
        &admitted.config, ranks, slots, adopted.groups, args.tp2_attention)?;
    ensure!(exact == adopted.bytes, "adopted V4.1 cache owners differ from allocator");
    let groups = usize::try_from(adopted.groups)?;
    // The runtime geometry follows the adopted plan exactly: the same page
    // array, per-GPU cache bytes and global extent the solve would have built.
    admitted.pages = [groups, groups, groups, 2 * groups];
    admitted.cache_bytes = exact.into_iter()
        .map(usize::try_from)
        .collect::<std::result::Result<_, _>>()?;
    admitted.global_bytes = groups * (5 * 256 * 356);
    admitted.placement.pool_tokens = admitted.solved.pool_tokens;
    admitted.placement.items = (0..ranks)
        .map(|rank| admitted.solved.items(
            cuteafd_loader::placement::planner::Location::coordinator(rank as u8)))
        .collect::<std::result::Result<_, _>>()?;
    admitted.served_context = u32::try_from(admitted.solved.served_context())?;
    cuteafd_loader::placement::reserve::log_plan(&admitted.solved, "deepseek_v41");
    tracing::info!(pages = adopted.pages, groups = adopted.groups,
        pool_tokens = admitted.placement.pool_tokens, cache_bytes = ?admitted.cache_bytes,
        served_context = admitted.served_context,
        "V4.1 pool re-fitted to the measured pre-pool device state");
    Ok(admitted.served_context)
}

/// Charge all occupancy arriving after the context/module inventory, including
/// lazy module growth, not just the tracked weight allocations.
/// Bind target modules before the inventory sample and first immutable weight upload.
pub(super) fn preload(
    lib: &cuteafd_ffi::NativeLibrary,
    rows: u32,
    ranks: usize,
    nvfp4: bool,
) -> Result<()> {
    use super::*;
    if !nvfp4 {
        let capacity = if ranks == 1 {
            cuteafd_core::coordinator_programs::v41_aot_rows(rows).context("expert capacity")?
        } else {
            rows
        };
        let infos = families::deepseek_v41::expert_capacities(capacity as u64, ranks == 1)?
            .into_iter()
            .map(|capacity| {
                match ranks {
                    1 => lib.v41_local_expert_info(capacity as u32),
                    2 => lib.v41_tp2_expert_info(capacity as u32),
                    _ => anyhow::bail!("invalid V4.1 expert owners"),
                }
                .with_context(|| format!("V4.1 MXFP4 {ranks}-GPU m{capacity} export"))
            })
            .collect::<Result<Vec<_>>>()?;
        crate::shared::experts::ExpertReductionPlan::native(lib, infos)?;
    }
    if ranks == 1 {
        BackboneLane::workspace_bytes(lib, rows)?;
    } else {
        BackboneLane::placed_workspace_bytes(lib, rows)?;
    }
    IndexLane::workspace_bytes(lib, rows)?;
    for &(k, n) in &[(5120, 1152), (1152, 5120)] {
        if ranks == 2 {
            lib.v41_fp8_matrix_plan(rows, k, n)?;
        }
    }
    {
        let capacity = if ranks == 1 {
            cuteafd_core::coordinator_programs::v41_aot_rows(rows).context("expert capacity")?
        } else {
            rows
        };
        for c in families::deepseek_v41::expert_capacities(capacity as u64, ranks == 1)? {
            match (ranks, nvfp4) {
                (1, false) => {
                    lib.v41_local_expert_kernel(c as u32)?;
                }
                (1, true) => {
                    lib.v41_nvfp4_local_expert_kernel(c as u32)?;
                }
                (2, false) => {
                    lib.v41_tp2_expert_kernel(c as u32)?;
                }
                (2, true) => {
                    lib.v41_nvfp4_tp2_expert_kernel(c as u32)?;
                }
                _ => unreachable!(),
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod admission_tests {

    /// The planner's transport charge is exactly what serve allocates: two
    /// decode lanes' linked waves, every prefill slot's reduce output (slot 0
    /// holds the link) and the one prefill link's intake over its slots.
    #[test]
    fn transport_charge_equals_serve_allocation() -> anyhow::Result<()> {
        use crate::families::deepseek_v41::v41_experts::coordinator::{NativeTp4Wave, V41Link};
        for (rows, ranks) in [(1024u32, 3usize), (1408, 3), (2752, 4), (2752, 6), (4096, 4)] {
            for slots in 1..=4usize {
                for format in [cuteafd_core::SparkReplyFormat::Bf16, cuteafd_core::SparkReplyFormat::Fp8,
                    cuteafd_core::SparkReplyFormat::Nvfp4] {
                    let reserve = slots as u64 * u64::from(rows);
                    let prefill = V41Link::prefill_device_bytes(reserve as usize, ranks, format)?;
                    assert_eq!(prefill as u64, ranks as u64
                        * cuteafd_core::serving_capacity::spark_intake_allocation_bytes(reserve * 5120 * 2)?);
                    let runtime = 2 * NativeTp4Wave::device_bytes_for(crate::families::deepseek_v41::v41_native_serve::DECODE_LANE_ROWS, ranks)?
                        + slots * rows as usize * 5120 * 2 + prefill;
                    assert_eq!(cuteafd_loader::placement::families::deepseek_v41::owners::transports_bytes(u64::from(crate::families::deepseek_v41::v41_native_serve::DECODE_LANE_ROWS), 2, u64::from(rows), ranks, slots, format)?, runtime as u64,
                        "{format}: {slots} x {rows} rows on {ranks} ranks");
                }
            }
        }
        Ok(())
    }
    use super::*;
    use clap::Parser;

    fn args(directory: &std::path::Path) -> crate::cli::NativeServeArgs {
        if !directory.join("model.safetensors.index.json").exists() {
            cuteafd_loader::plan::testing::write_v41_snapshot(directory);
        }
        let cli = crate::cli::Cli::try_parse_from([
            "cuteafd",
            "serve-native",
            "--snapshot",
            directory.to_str().unwrap(),
            "--native-lib",
            "/unused.so",
            "--peers",
            "10.55.0.1:19441",
        ])
        .unwrap();
        let crate::cli::Commands::ServeNative(args) = cli.command else {
            unreachable!()
        };
        args
    }

    /// Routed inventory for pool, owner and drafter tests: forty zero-cost
    /// layers, so only the pool, the retained owners and the cache are charged.
    fn no_experts() -> Vec<ExpertCost> {
        vec![ExpertCost {
            whole: Bytes2 { resident: 0, staging: 0 },
            half: [Bytes2 { resident: 0, staging: 0 }; 2],
            tp2: false,
            whole_supported: true,
            spark_ok: true,
        }; 40]
    }

    #[test]
    fn v41_admission_contract_synthetic_inventory() -> Result<()> {
        use cuteafd_core::memory_layout::{Basis, Category};
        use families::deepseek_v41::{owners, resident};
        for nvfp4 in [false, true] {
            let dir = tempfile::tempdir()?;
            if nvfp4 {
                cuteafd_loader::plan::testing::write_v41_nvfp4_snapshot(dir.path());
            } else {
                cuteafd_loader::plan::testing::write_v41_snapshot(dir.path());
            }
            let manifest = cuteafd_loader::plan::testing::write_v41_workspaces(dir.path());
            let fp8 = serde_json::from_slice(&std::fs::read(
                manifest.parent().unwrap().join("V41_FP8_AOT.json"))?)?;
            let programs = owners::NativePrograms::new(&fp8, 188)?;
            let catalog = cuteafd_loader::read_expert_catalog(dir.path())?;
            let config = serde_json::from_slice(&std::fs::read(dir.path().join("config.json"))?)?;
            for ranks in [if nvfp4 { 1 } else { 2 }] {
                let weights = resident::resident_headers(&config,
                    catalog.tensors().iter().map(|tensor| &tensor.metadata), ranks, false)
                    .context("synthetic native backbone residency")?;
                let weights = weights.into_iter().enumerate().flat_map(|(gpu, items)|
                    items.into_iter().map(move |item| Demand::new(gpu as u8, item.category,
                        item.group, item.bytes, item.basis).with_resident_weights(ResidentWeights(item.bytes))))
                    .collect::<Vec<_>>();
                let target = programs.target(owners::DECODE_LANE_ROWS, 2, 512, 256, ranks, 2, 16, resident::Fp8Head::All, ranks == 1)?;
                // The startup validators accept the planner's own target list.
                if ranks == 1 { validate_engram_rows(&target, 512, owners::DECODE_LANE_ROWS as usize, 2)?; }
                let fixed = owners::TargetOwners::new(weights, target, ranks,
                    2 * owners::transport_bytes(256, 4)?, 42)?.fixed;
                let (experts, workspace) = families::deepseek_v41::expert_inventory(
                    &catalog, &manifest, 256, ranks, 188, 2, 512, owners::DECODE_LANE_ROWS, 2)?;
                // Deliberately synthetic pre-weight inventory, independent of
                // planner output. This is not a CUDA sample or ready-parity gate.
                let memory = vec![(80usize << 30, 96usize << 30); ranks];
                for (onboard, pool_tokens, concurrency, turns) in [
                    (LocalLayers::Auto, None, 16, 20),
                    (LocalLayers::Count(3), Some(1 << 20), 1, 0),
                ] {
                    let mut args = args(dir.path());
                    args.peers = vec![args.peers[0].clone(); 4];
                    args.rtx_gpus = ranks as u32;
                    // Match the synthetic target owners' 256-row, two-wave prefill arena.
                    args.prefill_batch_tokens = 256;
                    args.prefill_waves = 2;
                    args.prefill_reserve_rows = 512;
                    args.max_context_tokens = 262_144;
                    args.pool_tokens = pool_tokens;
                    args.concurrency = concurrency;
                    args.prefix.prefix_cache_entries = turns as usize;
                    args.rtx_expert_layers = onboard;
                    let admitted = crate::commands::bench::assert_resolved_family_seam("deepseek_v41", &[], || {
                        super::super::normalize_serving(&mut args)?;
                        super::super::AdmittedPrefill::resolve(&args)?;
                        super::super::attention_plan(&args)?;
                        embedding_placement(args.embedding_placement, memory[0].1);
                        resolve_with_owners_with_catalog(&args, &memory, experts.clone(), workspace,
                            &vec![0; ranks], usize::from(ranks == 2), &fixed, &[], &[], None, &[], &catalog)
                    })?;
                    assert!(admitted.placement.pool_tokens >= 262_144);
                    if let Some(pool) = pool_tokens.filter(|&n| n > 0) {
                        assert_eq!(admitted.placement.pool_tokens, pool);
                    }
                    for owner in fixed.iter()
                        .filter(|d| d.lifetime == cuteafd_core::memory_layout::ItemLifetime::ReadyResident)
                    {
                        let expected = fixed.iter().filter(|d| d.gpu == owner.gpu
                            && d.category == owner.category && d.group == owner.group)
                            .map(|d| d.bytes).sum::<u64>();
                        let actual = admitted.placement.items[usize::from(owner.gpu)].iter()
                            .filter(|item| item.category == owner.category && item.group == owner.group)
                            .map(|item| item.bytes).sum::<u64>();
                        assert_eq!(actual, expected, "{owner:?}");
                        assert!(admitted.placement.items[usize::from(owner.gpu)].iter()
                            .filter(|item| item.category == owner.category && item.group == owner.group)
                            .all(|item| item.lifetime == owner.lifetime));
                    }
                    assert_eq!(admitted.placement.attention_placement,
                        if ranks == 2 { AttentionPlacement::Layers } else { AttentionPlacement::Heads });
                    assert_eq!(admitted.placement.layers.len(), 40);
                    for (layer, assigned) in admitted.placement.layers.iter().enumerate() {
                        assert_eq!(assigned.mode, LayerMode::Whole {
                            gpu: u8::from(ranks == 2 && layer >= 20), ffn: FfnMode::Owner });
                    }
                    let over = [Demand::new(0, Category::Staging, "synthetic load overflow",
                        (80 << 30) + 1, Basis::Exact)];
                    assert!(resolve_with_owners_with_catalog(&args, &memory, experts.clone(), workspace,
                        &vec![0; ranks], usize::from(ranks == 2), &fixed, &[], &over, None, &[], &catalog).is_err());
                    let mut missing_owner = fixed.clone();
                    missing_owner.push(Demand::new(0, Category::Workspace,
                        "synthetic owner overflow", 80 << 30, Basis::Exact));
                    assert!(resolve_with_owners_with_catalog(&args, &memory, experts.clone(), workspace,
                        &vec![0; ranks], usize::from(ranks == 2), &missing_owner, &[], &[], None, &[], &catalog).is_err());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn all_pins_every_routed_expert_layer_and_refuses_when_short() -> Result<()> {
        let dir = tempfile::tempdir()?;
        std::fs::write(dir.path().join("config.json"), include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"
        )))?;
        for ranks in [1, 2] {
            let mut args = args(dir.path());
            args.rtx_gpus = ranks as u32;
            args.max_context_tokens = 262144;
            args.rtx_expert_layers = "all".parse()?;
            let experts = vec![ExpertCost {
                whole: Bytes2 { resident: 1 << 30, staging: 64 << 20 },
                half: [Bytes2 { resident: 1 << 30, staging: 64 << 20 }; 2],
                tp2: ranks == 2,
                whole_supported: true, spark_ok: true,
            }; 40];
            let roomy = vec![(80usize << 30, 96usize << 30); ranks];
            let all = resolve(&args, &roomy, experts.clone(), 64 << 20,
                &vec![0; ranks], usize::from(ranks == 2), None)?;
            assert_eq!(all.placement.onboard_layers, 40);
            let short = vec![(8usize << 30, 96usize << 30); ranks];
            let refused = resolve(&args, &short, experts, 64 << 20,
                &vec![0; ranks], usize::from(ranks == 2), None).map(|_| ()).unwrap_err();
            assert!(matches!(
                refused.downcast_ref::<cuteafd_loader::placement::planner::Refusal>(),
                Some(cuteafd_loader::placement::planner::Refusal::FullContextShortfall {
                    context: 262_144, .. })), "{refused}");
        }
        Ok(())
    }

    #[test]
    fn pre_draft_admission_charges_weights_runtime_and_marks_once() -> Result<()> {
        use cuteafd_core::memory_layout::{Basis, Category};
        use families::deepseek_v41::DraftInventory;
        let dir = tempfile::tempdir()?;
        std::fs::write(dir.path().join("config.json"), include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"
        )))?;
        for ranks in [1, 2] {
            let mut args = args(dir.path());
            args.rtx_gpus = ranks as u32;
            args.max_context_tokens = 512;
            args.pool_tokens = Some(512);
            args.rtx_expert_layers = LocalLayers::Count(0);
            let home = (ranks - 1) as u8;
            let draft = DraftInventory {
                resident: 8 << 30,
                runtime: (0..ranks).map(|gpu| Demand::new(gpu as u8,
                    Category::Workspace, "draft runtime", 64 << 20, Basis::Exact)).collect(),
                marks: 32 << 20,
                peer_half: if ranks == 2 { 512 << 20 } else { 0 },
                // Staging is not a retained owner or a complete startup phase.
                staging: [100 << 30; 2],
                loading_experts: [0; 2],
                loader_peak: [0; 2],
                // No dense arena: every retained draft byte is routed experts.
                dense: None,
            };
            let memory = vec![(80usize << 30, 96usize << 30); ranks];
            let moved = resolve(&args, &memory, no_experts(), 0, &vec![0; ranks], 0, Some(&draft))?;
            assert_eq!(draft::home(&moved.placement), Some(home));
            let ids = &[7, 3][..ranks];
            let report = super::super::drafter_report(home, ids, &moved.solved)?;
            use crate::shared::draft::report::{Kind, Placement, Rank};
            assert_eq!((report.kind, report.placement, report.lead), (Kind::Dspark,
                Some(if ranks == 1 { Placement::Whole } else { Placement::Split }), Some(Rank::CudaRank(ids[usize::from(home)]))));
            assert_eq!(report.arena_bytes.len(), ranks);
            assert!(report.arena_bytes.iter().all(|&bytes| bytes >= 64 << 20));
            assert_eq!(moved.placement.items[home as usize].iter()
                .filter(|item| item.group == "dSpark experts").map(|item| item.bytes).sum::<u64>(), draft.resident);
            assert_eq!(moved.placement.items[home as usize].iter()
                .filter(|item| item.group == "dSpark marks").map(|item| item.bytes).sum::<u64>(), draft.marks);
            for gpu in 0..ranks {
                assert_eq!(moved.placement.items[gpu].iter().filter(|item| item.group == "draft runtime")
                    .map(|item| item.bytes).sum::<u64>(), 64 << 20);
            }
            // The same owners as an already-loaded inventory: retained draft
            // weights and marks on the home GPU, its peer half on GPU0, and the
            // request runtime lanes.
            let mut fixed = vec![
                Demand::new(home, Category::Drafter, "dSpark weights", draft.resident, Basis::Exact)
                    .with_resident_weights(ResidentWeights(draft.resident)),
                Demand::new(home, Category::Prefix, "dSpark marks", draft.marks, Basis::Exact),
            ];
            if draft.peer_half > 0 {
                fixed.push(Demand::new(0, Category::Drafter, "dSpark TP2 expert half",
                    draft.peer_half, Basis::Exact).with_resident_weights(
                    ResidentWeights(draft.peer_half)));
            }
            fixed.extend(draft.runtime.iter().cloned());
            // Its retained storage is in `fixed`, but the loaded drafter still
            // borrows the serving pool's Markov GEMM backend.
            let loaded_draft = DraftInventory::default();
            let original = resolve_with_owners(&args, &memory, no_experts(), 0, &vec![0; ranks], 0,
                &fixed, &[], &[], Some(&loaded_draft), &[])?;
            assert_eq!(moved.cache_bytes, original.cache_bytes);
            for gpu in 0..ranks {
                let total = |items: &[cuteafd_core::memory_layout::Item]| items.iter().map(|i| i.bytes).sum::<u64>();
                assert_eq!(total(&moved.placement.items[gpu]), total(&original.placement.items[gpu]));
            }
            // A pre-draft sample does not yet contain these bytes. Omitting
            // the movable would incorrectly admit this constrained inventory.
            let constrained = vec![(8usize << 30, 96usize << 30); ranks];
            assert!(resolve(&args, &constrained, no_experts(), 0, &vec![0; ranks], 0, None).is_ok());
            assert!(resolve(&args, &constrained, no_experts(), 0, &vec![0; ranks], 0, Some(&draft)).is_err());
            // Only the caller's full coexistence peak gates the load phase.
            let peak = [Demand::new(home, Category::Staging, "full draft load phase",
                81 << 30, Basis::Exact)];
            assert!(resolve_with_owners(&args, &memory, no_experts(), 0, &vec![0; ranks], 0,
                &[], &[], &peak, Some(&draft), &[]).is_err());
        }
        Ok(())
    }

    #[test]
    fn dspark_draft_marks_match_offline_plan_and_dmabuf_overalloc() -> Result<()> {
        use cuteafd_loader::placement::families::deepseek_v41::resident::draft_prefix_arena_bytes;
        use cuteafd_loader::plan::{layout::LayoutOptions, testing, ExpertPlacement, MediaMode, PlanOptions};
        let dir = tempfile::tempdir()?;
        testing::write_v41_snapshot(dir.path());
        let manifest = testing::write_v41_workspaces(dir.path());
        let input = testing::BudgetedPlanInput::open(dir.path())?;
        for slots in [0usize, 1, 2, 16, 42] {
            let daemon_marks = super::super::prefix::Arenas::draft_mark_bytes(slots)? as u64;
            let loader_marks = draft_prefix_arena_bytes(slots as u64)?;
            assert_eq!(daemon_marks, loader_marks, "slots={slots}: daemon Arenas::draft_mark_bytes != loader draft_prefix_arena_bytes");
            let options = PlanOptions {
                placement: ExpertPlacement::Sparks { ranks: 4 },
                vision: MediaMode::Off,
                audio: MediaMode::Off,
                layout: Some(LayoutOptions {
                    rtx_bytes: vec![96 << 30],
                    context_tokens: 262_144,
                    onboard: Some(OnboardSetting::Layers(0)),
                    host_cache_bytes: Some(0),
                    prefix_slots: Some(slots as u64),
                    mimo_prefix_entries: 0,
                    native_mtp_layers: 3,
                    workspace_manifest: Some(manifest.clone()),
                    host_memory: Some(testing::SimulatedHost::raptor().host_ram),
                    ..Default::default()
                }),
                ..Default::default()
            };
            let report = input.plan(&options)?;
            ensure!(report.fits, "slots={slots}: {}", cuteafd_loader::plan::render(&report));
            let planned_draft_marks: u64 = report
                .solver_placement
                .as_ref()
                .context("V4.1 solver placement")?
                .items[0]
                .iter()
                .filter(|item| item.group == "dSpark marks")
                .map(|item| item.bytes)
                .sum();
            assert_eq!(
                planned_draft_marks, daemon_marks,
                "slots={slots}: offline plan dSpark marks != daemon admission charge"
            );
        }
        Ok(())
    }

    #[test]
    fn sampled_preweight_base_replaces_context_and_module_predictions() -> Result<()> {
        use cuteafd_core::memory_policy::MemoryPolicy;
        use families::deepseek_v41::admission::{CONTEXT_OWNER, MODULE_OWNER};
        let dir = tempfile::tempdir()?;
        std::fs::write(dir.path().join("config.json"), include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"
        )))?;
        let mut args = args(dir.path());
        args.rtx_gpus = 2;
        args.rtx_expert_layers = LocalLayers::Count(0);
        let occupied = [682_885_120, 691_273_728];
        let memory = occupied.map(|bytes| (((96u64 << 30) - bytes) as usize, 96usize << 30));
        for reserve in [None, Some(0), Some(200 << 20)] {
            MemoryPolicy { gpu_reserve: reserve, ..Default::default() }.scoped(|| -> Result<()> {
                let sampled = resolve_with_owners(&args, &memory, no_experts(), 0, &[0; 2], 0,
                    &[], &[], &[], None, &[])?;
                let named = resolve_with_owners(&args, &memory, no_experts(), 0, &[0; 2], 0,
                    &[], &[], &[], None, &occupied)?;
                assert_eq!(sampled.solved.pool_tokens, named.solved.pool_tokens);
                assert_eq!(sampled.solved.decisions, named.solved.decisions);
                for gpu in 0..2usize {
                    let facts = &named.solved.facts;
                    assert!(facts.allocations.iter().all(|owner| owner.group != CONTEXT_OWNER && owner.group != MODULE_OWNER));
                    let owners = facts.allowances.iter().filter(|owner|
                        owner.location == cuteafd_loader::placement::planner::Location::coordinator(gpu as u8)
                            && cuteafd_loader::placement::sampled_baseline::is_source(&owner.source)).collect::<Vec<_>>();
                    assert_eq!(owners.len(), 1);
                    assert_eq!(owners[0].bytes, occupied[gpu]);
                    assert_eq!(families::deepseek_v41::admission::runtime_base_components(facts, gpu as u8).total(), occupied[gpu]);
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    #[test]
    fn explicit_byte_pool_must_cover_fixed_context_after_snapshot_tails() -> Result<()> {
        let dir = tempfile::tempdir()?;
        std::fs::write(dir.path().join("config.json"), include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"
        )))?;
        let mut args = args(dir.path());
        args.max_context_tokens = 131_072;
        args.rtx_expert_layers = LocalLayers::Count(0);
        let tails = args.concurrency as usize + 2 * args.resolved_prefix_entries() as usize;
        let memory = [(80usize << 30, 96usize << 30)];
        for tokens in [32_768, 131_072] {
            args.kv_pool_size = Some(crate::shared::memory::budget::ByteSize(
                (tokens / 512 + tails) * 5 * 256 * 356));
            let result = resolve(&args, &memory, no_experts(), 0, &[0], 0, None);
            if tokens < args.max_context_tokens as usize {
                let error = result.err().context("small explicit byte pool was admitted")?;
                assert_eq!(error.downcast_ref::<PlacementError>(), Some(&PlacementError::RequestedBelowContext {
                    requested: tokens as u64, floor: args.max_context_tokens as u64,
                }));
                assert!(error.to_string().contains("KV_POOL_SIZE"));
            } else {
                assert_eq!(result?.placement.pool_tokens, tokens as u64);
            }
        }
        Ok(())
    }

    #[test]
    fn public_plan_and_runtime_share_resolved_policy_before_and_after_growth() -> Result<()> {
        use cuteafd_core::memory_policy::MemoryPolicy;
        use cuteafd_loader::plan::{self, layout::LayoutOptions, testing, ExpertPlacement, MediaMode, PlanOptions};
        let dir = tempfile::tempdir()?;
        testing::write_v41_snapshot(dir.path());
        let manifest = testing::write_v41_workspaces(dir.path());
        let input = testing::BudgetedPlanInput::open(dir.path())?;
        let mut args = args(dir.path());
        args.max_context_tokens = 262_144;
        args.rtx_expert_layers = LocalLayers::Count(0);
        args.pool_tokens = None;
        args.concurrency = 16;
        args.prefix.prefix_cache_entries = 0;
        let options = PlanOptions { placement: ExpertPlacement::Sparks { ranks: 4 },
            vision: MediaMode::Off, audio: MediaMode::Off,
            layout: Some(LayoutOptions { rtx_bytes: vec![96 << 30], context_tokens: 262_144,
                onboard: Some(OnboardSetting::Layers(0)), host_cache_bytes: Some(0), prefix_slots: Some(0),
                mimo_prefix_entries: 0, workspace_manifest: Some(manifest),
                host_memory: Some(testing::SimulatedHost::raptor().host_ram), ..Default::default() }),
            ..Default::default() };
        let run = |max| MemoryPolicy { kv_max: Some(max), ..Default::default() }.scoped(|| -> Result<_> {
            let report = input.plan(&options)?;
            ensure!(report.fits, "{}", plan::render(&report));
            let runtime = resolve(&args, &[(80usize << 30, 96usize << 30)], no_experts(), 0, &[0], 0, None)?;
            assert_eq!(report.phase_ledger.as_ref().context("V4.1 planned policy")?.pool_policy,
                runtime.solved.pool_policy);
            Ok(runtime)
        });
        let before = run(2 << 20)?;
        let after = run(100_000_000)?;
        assert!(after.placement.pool_tokens > before.placement.pool_tokens);
        assert_eq!(after.placement.onboard_layers, before.placement.onboard_layers);
        Ok(())
    }

    #[test]
    fn logical_pool_excludes_snapshot_tails_and_charges_each_cache_owner() -> Result<()> {
        cuteafd_core::memory_policy::MemoryPolicy { kv_max: Some(2 << 20), ..Default::default() }.scoped(|| {
            let dir = tempfile::tempdir()?;
            std::fs::write(
                dir.path().join("config.json"),
                include_str!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"
                )),
            )?;
            for (ranks, replicas) in [(1, false), (2, false), (2, true)] {
                let mut args = args(dir.path());
                args.rtx_gpus = ranks as u32;
                args.tp2_attention = replicas;
                args.rtx_expert_layers = LocalLayers::Count(0);
                let memory = vec![(80usize << 30, 96usize << 30); ranks];
                let admitted = resolve(&args, &memory, no_experts(), 0, &vec![0; ranks], 0, None)?;
                assert_eq!(admitted.placement.pool_tokens, 2 << 20);
                assert_eq!(admitted.pages, [4152, 4152, 4152, 8304]);
                args.kv_pool_size = Some(crate::shared::memory::budget::ByteSize(
                    (4152 * 5 * 256 * 356) + 1,
                ));
                let exact = resolve(&args, &memory, no_experts(), 0, &vec![0; ranks], 0, None)?;
                assert_eq!(exact.pages, admitted.pages);
                assert_eq!(exact.cache_bytes, admitted.cache_bytes);
                args.kv_pool_size = None;
                args.pool_tokens = Some(67_108_864);
                assert!(resolve(&args, &memory, no_experts(), 0, &vec![0; ranks], 0, None).is_err());
                args.pool_tokens = Some(2 << 20);
                assert!(
                    resolve(
                        &args,
                        &vec![(1usize << 30, 96usize << 30); ranks],
                        vec![],
                        0,
                        &vec![0; ranks],
                        0, None
                    )
                    .is_err()
                );
            }
            Ok(())
                })
    }

    #[test]
    fn strict_pool_respects_each_owner_deferred_bytes_and_the_capped_sample() -> Result<()> {
        let dir = tempfile::tempdir()?;
        std::fs::write(
            dir.path().join("config.json"),
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"
            )),
        )?;
        // The sample is already capped (`GPU_MEMORY_CAP` via cuda_memory_info);
        // an odd byte cap checks that no rounding admits past it.
        let total = "80.000001GiB".parse::<crate::shared::memory::budget::ByteSize>()?.0;
        for (ranks, replicas, expert_usage) in [
            (1, false, true), (2, false, false), (2, true, true),
        ] {
            let mut args = args(dir.path());
            args.rtx_gpus = ranks as u32;
            args.tp2_attention = replicas;
            args.expert_usage = expert_usage;
            args.rtx_expert_layers = LocalLayers::Count(0);
            args.pool_tokens = Some(1 << 20);
            let deferred = vec![64u64 << 20; ranks];
            let roomy = vec![(64usize << 30, total); ranks];
            let admitted = resolve(&args, &roomy, no_experts(), 0, &deferred, 0, None)?;
            assert_eq!(admitted.expert_usage.is_some(), expert_usage);
            // Counters and the device snapshot are future GPU owners. Pinned
            // aggregates/history use host budgets, not the sampled GPU bytes.
            let usage_bytes = admitted.expert_usage.as_ref()
                .map_or(0, |geometry| 2 * geometry.table_bytes().unwrap());
            for items in &admitted.placement.items {
                assert_eq!(items.iter().filter(|item| item.group == "expert usage")
                    .map(|item| item.bytes).sum::<u64>(), usage_bytes as u64);
            }
            assert_eq!(admitted.placement.pool_tokens, args.pool_tokens.unwrap());
            assert_eq!(admitted.reservation_bytes, vec![total; ranks]);
            let graph_reserves = (0..ranks).map(|rank| graph_reserve_bytes(ranks, rank, args.resolved_decode_lanes(), args.resolved_decode_rows(),
                args.decode_graph_buckets)).collect::<Result<Vec<_>>>()?;
            let exact = admitted
                .cache_bytes
                .iter()
                .enumerate()
                .map(|(gpu, &bytes)| {
                    let reserve = cuteafd_loader::placement::reserve::gpu("deepseek_v41") as usize
                        + graph_reserves[gpu];
                    let blas = admitted.placement.items[gpu].iter().filter(|item|
                        item.group.starts_with("cuBLAS handles:")
                            || item.group.starts_with("BLAS device initialization"))
                        .map(|item| item.bytes).sum::<u64>() as usize;
                    let mappings = admitted.placement.items[gpu].iter()
                        .filter(|item| item.group == cuteafd_core::memory_layout::DRIVER_PAGE_TABLES_GROUP)
                        .map(|item| item.bytes as usize).sum::<usize>();
                    (bytes + reserve + deferred[gpu] as usize + usage_bytes + blas + mappings, total)
                })
                .collect::<Vec<_>>();
            assert_eq!(
                resolve(&args, &exact, no_experts(), 0, &deferred, 0, None)?.pages,
                admitted.pages
            );
            for gpu in 0..ranks {
                let mut short = exact.clone();
                short[gpu].0 -= 1;
                assert!(
                    resolve(&args, &short, no_experts(), 0, &deferred, 0, None).is_err(),
                    "rank {gpu} cannot borrow the other owner's free bytes"
                );
            }
            // Snapshot arenas are already live in the measured sample; they
            // reduce fit, never the logical-to-physical tail conversion.
            let occupied =
                50 * crate::families::deepseek_v41::v41_backbone_cache::BackboneMark::BYTES;
            let with_snapshots = roomy
                .iter()
                .map(|&(free, total)| (free - occupied, total))
                .collect::<Vec<_>>();
            assert_eq!(
                resolve(&args, &with_snapshots, no_experts(), 0, &deferred, 0, None)?.pages,
                admitted.pages
            );
            args.kv_pool_size = Some(crate::shared::memory::budget::ByteSize(1 << 20));
            args.pool_tokens = None;
            assert!(resolve(&args, &roomy, no_experts(), 0, &deferred, 0, None).is_err());
        }
        Ok(())
    }

    #[test]
    fn invalid_admission_shapes_and_explicit_prefixes_refuse() -> Result<()> {
        let dir = tempfile::tempdir()?;
        std::fs::write(
            dir.path().join("config.json"),
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"
            )),
        )?;
        let mut args = args(dir.path());
        args.rtx_expert_layers = LocalLayers::Count(3);
        let expert = ExpertCost {
            whole: Bytes2 {
                resident: 1 << 30,
                staging: 20 << 20,
            },
            half: [Bytes2::default(); 2],
            tp2: false,
            whole_supported: true, spark_ok: true,
        };
        let memory = [(80usize << 30, 96usize << 30)];
        let admitted = resolve(&args, &memory, vec![expert; 40], 600 << 20, &[0], 0, None)?;
        assert_eq!(admitted.placement.onboard_layers, 3);
        assert!(resolve(&args, &memory, vec![expert; 2], 600 << 20, &[0], 0, None).is_err());
        args.rtx_expert_layers = LocalLayers::Count(0);
        for context in [1_048_577, u32::MAX] {
            args.max_context_tokens = context;
            assert!(resolve(&args, &memory, no_experts(), 0, &[0], 0, None).is_err());
        }
        args.max_context_tokens = 262_144;
        for concurrency in [0, 65, u32::MAX] {
            args.concurrency = concurrency;
            assert!(resolve(&args, &memory, no_experts(), 0, &[0], 0, None).is_err());
        }
        for concurrency in [17, 32, 33, 64] {
            args.concurrency = concurrency;
            let admitted = resolve(&args, &memory, no_experts(), 0, &[0], 0, None)?;
            assert!(admitted.placement.pool_tokens >= args.max_context_tokens as u64);
        }
        args.concurrency = 16;
        args.prefix.prefix_cache_entries = 129;
        assert!(resolve(&args, &memory, no_experts(), 0, &[0], 0, None).is_err());
        args.prefix.prefix_cache_entries = 20;
        assert!(resolve(&args, &[(97usize << 30, 96usize << 30)], no_experts(), 0, &[0], 0, None).is_err());
        assert!(resolve(&args, &[(0, 0)], no_experts(), 0, &[0], 0, None).is_err());
        Ok(())
    }

    #[test]
    fn unsupported_tp2_modes_name_the_missing_preweight_owners() {
        let dir = tempfile::tempdir().unwrap();
        let mut args = args(dir.path());
        validate_owner_modes(&args).unwrap();
        for mode in ["--tp2-attention", "--tp2-query-projection", "--tp2-output-projection"] {
            args.tp2_attention = mode == "--tp2-attention";
            args.tp2_query_projection = mode == "--tp2-query-projection";
            args.tp2_output_projection = mode == "--tp2-output-projection";
            let error = validate_owner_modes(&args).unwrap_err().to_string();
            assert!(error.contains(mode) && error.contains("missing owner facts"), "{error}");
        }
    }

    #[test]
    fn omitted_and_zero_pool_consume_identical_live_admission() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut args = args(dir.path());
        args.rtx_expert_layers = LocalLayers::Count(0);
        args.max_context_tokens = 262_144;
        for ranks in [1, 2] {
            args.rtx_gpus = ranks as u32;
            let memory = vec![(80usize << 30, 96usize << 30); ranks];
            args.pool_tokens = None;
            let omitted = resolve(&args, &memory, no_experts(), 0, &vec![0; ranks], 0, None)?;
            args.pool_tokens = Some(0);
            let zero = resolve(&args, &memory, no_experts(), 0, &vec![0; ranks], 0, None)?;
            assert_eq!(omitted.placement, zero.placement);
            assert_eq!(omitted.reservation_bytes, zero.reservation_bytes);
            assert_eq!(zero.reservation_bytes, vec![96usize << 30; ranks]);
            assert_eq!(omitted.host_ledger, zero.host_ledger);
        }
        Ok(())
    }

    /// The same configured reserve admission charged, resolved through the
    /// shared `current_working_set` rule and `GPU_GRAPH_RESERVE` for the
    /// planned bucket mode, so a test cannot invent a third graph budget.
    fn graph_reserve_bytes(ranks: usize, rank: usize, lanes: u8, decode_rows: u32,
        mode: crate::shared::decode_graph::DecodeGraphBuckets) -> Result<usize> {
        use cuteafd_loader::placement::graph_reserve::{v41_buckets, v41_current};
        Ok(v41_current(ranks, rank, lanes, decode_rows, true, v41_buckets(mode.into(), true, decode_rows).map_err(anyhow::Error::msg)?)
            .map_err(anyhow::Error::msg)?.bytes as usize)
    }

    #[test]
    fn graph_reserves_and_uniform_layout_target_remain_distinct() -> Result<()> {
        use crate::shared::decode_graph::DecodeGraphBuckets;
        // Each physical rank owns its lane-scaled working-set reserve; card
        // size and logical KV target do not change that owner. The bucket
        // mode picks the bucketed or exact-row working set.
        for ranks in [1, 2] {
            for rank in 0..ranks {
                for lanes in [1u8, 2] {
                    for (mode, buckets) in [(DecodeGraphBuckets::Off, false), (DecodeGraphBuckets::Auto, true),
                        (DecodeGraphBuckets::On, true)] {
                        let measured = cuteafd_loader::placement::graph_reserve::v41_working_set(ranks, rank, lanes, 64, buckets).unwrap();
                        let expected = cuteafd_loader::placement::graph_reserve::resolve_working_set(None, None, None, rank, measured)?;
                        assert_eq!(graph_reserve_bytes(ranks, rank, lanes, 64, mode)?, expected.bytes as usize);
                    }
                }
                assert!(graph_reserve_bytes(ranks, rank, 2, 64, DecodeGraphBuckets::Auto)?
                    > graph_reserve_bytes(ranks, rank, 1, 64, DecodeGraphBuckets::Auto)?);
            }
        }
        assert_ne!(graph_reserve_bytes(2, 0, 2, 64, DecodeGraphBuckets::Auto)?,
            graph_reserve_bytes(2, 1, 2, 64, DecodeGraphBuckets::Auto)?);
        let dir = tempfile::tempdir()?;
        std::fs::write(
            dir.path().join("config.json"),
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"
            )),
        )?;
        let mut args = args(dir.path());
        args.rtx_expert_layers = LocalLayers::Count(0);
        args.max_context_tokens = 262_144;
        let admitted = resolve(&args, &[(30usize << 30, 32usize << 30)], no_experts(), 0, &[0], 0, None)?;
        assert_eq!(admitted.solved.pool_policy.unwrap().target(), 2 << 20);
        assert!(admitted.placement.pool_tokens > 2 << 20);
        assert_eq!(admitted.pages[0] as u64, admitted.placement.pool_tokens / 512 + 56);
        assert_eq!(admitted.reservation_bytes, vec![32usize << 30]);
        // A GPU_RESERVE that leaves no room for the pool refuses admission.
        let reserved = cuteafd_core::memory_policy::MemoryPolicy { gpu_reserve: Some(31 << 30), ..Default::default() }
            .scoped(|| resolve(&args, &[(30usize << 30, 32usize << 30)], no_experts(), 0, &[0], 0, None));
        assert!(reserved.is_err());
        Ok(())
    }

    /// Regression test for HostCache-first Spark RemoteArena admission wired into production
    /// `v41_native_serve::admission::resolve_with_owners` (Review #1280 Finding 4 + Decision #163 A2):
    /// - 6 spacious Sparks + `ENGRAM_PLACEMENT=spark` grants HostCache (`remote-arena/kv`) FIRST
    ///   (floored to whole uniform stripe sets <= quota) and `remote-arena/engram` SECOND cleanly.
    /// - 1 Spark (or tight 6 Sparks where HostCache squeezes Engram out) fails closed for
    ///   `ENGRAM_PLACEMENT=spark` with the exact HostCache-first shortfall reason, while zeroing
    ///   HostCache lets Engram fit and `ENGRAM_PLACEMENT=auto` falls back cleanly to `local`
    ///   without starving HostCache.
    /// - Existing defaults (`ENGRAM_PLACEMENT=auto` with preloaded host RAM, `local`, 0 Sparks,
    ///   `ENGRAM_WARM=on` conflict, and aborted two-phase commit) stay 100% preserved.
    #[test]
    fn resolve_wires_hostcache_first_spark_plan_with_spark_grant_refusal_and_auto_fallback() -> Result<()> {
        use crate::cli::EngramPlacementArg;
        use crate::shared::prefix::HostBudget;
        use cuteafd_core::remote_arena::{
            RemoteArenaDecision, RemoteArenaOwner, ResolvedEngramPlacement, SparkEngramPlan,
            OWNER_V41_ENGRAM_UNCACHED_SCRATCH, REMOTE_ARENA_STRIPE_BYTES,
        };

        let dir = tempfile::tempdir()?;
        let memory = [(80usize << 30, 96usize << 30)];
        let six_peers: Vec<std::net::SocketAddr> = (1..=6)
            .map(|i| format!("10.55.0.{i}:19441").parse().unwrap())
            .collect();

        // 1. 6 spacious Sparks (~121 GiB each) + explicit ENGRAM_PLACEMENT=spark -> BOTH
        //    remote-arena/kv (FIRST, floored <= quota) and remote-arena/engram (SECOND) fit!
        let mut spark6_args = args(dir.path());
        let catalog = cuteafd_loader::read_expert_catalog(dir.path())?;
        let resolve_cached = |a: &crate::cli::NativeServeArgs| {
            resolve_with_owners_with_catalog(a, &memory, no_experts(), 0, &[0], 0, &[], &[], &[], None, &[], &catalog)
        };
        spark6_args.peers = six_peers.clone();
        spark6_args.rtx_expert_layers = LocalLayers::Count(0);
        spark6_args.engram_placement = EngramPlacementArg::Spark;
        let admitted_spark = resolve_cached(&spark6_args)?;
        assert_eq!(admitted_spark.host.engram_decision.resolved, ResolvedEngramPlacement::Spark);
        assert!(admitted_spark.host.spark_engram_active);
        assert_eq!(admitted_spark.host.mapped.preloaded_bytes, 0);
        assert!(admitted_spark
            .host
            .owners
            .iter()
            .any(|o| o.group == OWNER_V41_ENGRAM_UNCACHED_SCRATCH));
        let plan = admitted_spark
            .host
            .spark_remote_arena_plan
            .as_ref()
            .expect("6-Spark admission must populate SparkRemoteArenaPlan");
        assert!(plan.engram_granted());
        assert!(plan.kv.granted_cluster_bytes <= plan.kv.requested_cluster_bytes);
        let grants = plan.two_phase_grants();
        assert_eq!(grants.len(), 2);
        assert_eq!(grants[0].owner, RemoteArenaOwner::Kv);
        assert_eq!(grants[1].owner, RemoteArenaOwner::Engram);
        assert_eq!(plan.total_per_rank_accounting.other_bytes(), 0);

        // 2. 1 Spark (~121 GiB) cannot hold 189 GiB FP8 Engram -> explicit Spark fails closed
        //    with exact HostCache-first shortfall reason.
        let mut spark1_args = args(dir.path());
        spark1_args.rtx_expert_layers = LocalLayers::Count(0);
        spark1_args.engram_placement = EngramPlacementArg::Spark;
        let err = resolve_cached(&spark1_args)
            .err()
            .expect("ENGRAM_PLACEMENT=spark on 1 Spark must fail closed");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("ENGRAM_PLACEMENT=spark refused") && msg.contains("HostCache"),
            "{msg}"
        );

        // 3. Tight 6 Sparks (`SPARK_MEMORY_CAP`) where HostCache (32 GiB) fits FIRST and leaves
        //    insufficient RAM for FP8 Engram (~31.5 GiB/rank):
        //    - Explicit `ENGRAM_PLACEMENT=spark` refuses with HostCache shortfall.
        //    - Explicit `HOST_CACHE_BYTES=0` on the EXACT same tight Spark cap grants Engram!
        //    - `ENGRAM_PLACEMENT=auto` on tight host RAM (tables un-preloaded) falls back cleanly
        //      to Local while preserving HostCache's full floored grant!
        let kv_32g = 32u64 << 30;
        let stripe_set = 6 * REMOTE_ARENA_STRIPE_BYTES as u64;
        let expected_kv_32g = (kv_32g / stripe_set) * stripe_set;
        let tight_cap = {
            // Compute exact per-rank used bytes on 6 Sparks + Engram cost + 2 GiB slack
            // (so Engram fits alone, yet 5.33 GiB/rank HostCache squeezes Engram out).
            let engram_cost = plan.total_per_rank_accounting.engram_bytes
                + cuteafd_core::remote_arena::registration_overhead_bytes(
                    plan.total_per_rank_accounting.engram_bytes,
                    4096,
                    REMOTE_ARENA_STRIPE_BYTES as u64,
                )?;
            let dummy = [128u64 << 30; 6];
            let spark_layers: Vec<usize> = (0..40).collect();
            let spark_io = spark_model(
                &catalog,
                cuteafd_core::coordinator_programs::v41_live_rows(spark6_args.prefill_batch_tokens)
                    .context("live prefill rows")?,
                spark6_args.prefill_waves,
                spark6_args.resolved_decode_lanes(),
                spark6_args.resolved_decode_rows(),
                false,
                spark6_args.peers.len(),
            )?
            .ring_bytes(catalog.routed_experts().geometry()?)? as u64;
            let leftovers = families::deepseek_v41::admission::v41_spark_leftover_bytes(
                &catalog,
                &dummy,
                &spark_layers,
                u64::from(spark6_args.prefill_waves),
                spark_io,
            )?;
            let used = dummy[0] - leftovers[0];
            used + engram_cost + (2u64 << 30)
        };
        let tight_policy = cuteafd_core::memory_policy::MemoryPolicy {
            spark_cap: Some(tight_cap),
            ..Default::default()
        };
        tight_policy.scoped(|| -> Result<()> {
            // Pin all 40 routed expert layers to Sparks so `tight_cap` reflects the exact
            // 40-layer Spark load (`used + engram_cost + 2 GiB`).
            let make_tight_spark = || {
                let mut a = args(dir.path());
                a.peers = six_peers.clone();
                a.rtx_expert_layers = LocalLayers::Count(0);
                a.engram_placement = EngramPlacementArg::Spark;
                a.prefix.host_cache_bytes = HostBudget::Bytes(kv_32g);
                a
            };
            let tight_spark = make_tight_spark();
            let err = resolve_cached(&tight_spark)
                .err()
                .expect("tight Spark cap after 32 GiB HostCache must refuse ENGRAM_PLACEMENT=spark");
            let msg = format!("{err:#}");
            assert!(
                msg.contains("ENGRAM_PLACEMENT=spark refused") && msg.contains("HostCache"),
                "{msg}"
            );

            // Allowing Auto onboarding frees Spark RAM as RTX onboards layers, so the same
            // tight cap can admit BOTH 32 GiB HostCache and Remote Engram after refinement.
            let mut auto_onboard_spark = make_tight_spark();
            auto_onboard_spark.rtx_expert_layers = LocalLayers::Auto;
            let refined = resolve_cached(&auto_onboard_spark)?;
            assert_eq!(refined.host.engram_decision.resolved, ResolvedEngramPlacement::Spark);
            assert!(refined.host.spark_engram_active);
            let refined_plan = refined.host.spark_remote_arena_plan.as_ref().unwrap();
            assert_eq!(refined_plan.kv.granted_cluster_bytes, expected_kv_32g);
            assert!(refined_plan.engram_granted());

            // Disabling HostCache on the exact same tight cap allows Engram to succeed!
            let mut zero_kv = make_tight_spark();
            zero_kv.prefix.host_cache_bytes = HostBudget::Bytes(0);
            let ok = resolve_cached(&zero_kv)?;
            assert_eq!(ok.host.engram_decision.resolved, ResolvedEngramPlacement::Spark);
            assert!(ok.host.spark_engram_active);
            let zero_plan = ok.host.spark_remote_arena_plan.as_ref().unwrap();
            assert_eq!(zero_plan.kv.granted_cluster_bytes, 0);
            assert!(zero_plan.engram_granted());

            // Auto on tight host RAM (128 GiB: cannot locally preload 189 GiB Engram) falls back
            // to Local while HostCache keeps its full floored 32 GiB grant!
            let mut tight_auto = tight_spark;
            tight_auto.engram_placement = EngramPlacementArg::Auto;
            let commit = RemoteArenaDecision::Commit;
            let auto_ok = resolve_with_owners_for_host_with_catalog(
                &tight_auto,
                &memory,
                no_experts(),
                0,
                &[0],
                0,
                &[],
                &[],
                &[],
                None,
                &[],
                (128u64 << 30, 120u64 << 30),
                Some(&commit),
                Some(&catalog),
            )?;
            assert_eq!(auto_ok.host.engram_decision.resolved, ResolvedEngramPlacement::Local);
            assert!(!auto_ok.host.spark_engram_active);
            assert!(
                auto_ok.host.engram_decision.reason.contains("HostCache"),
                "{}",
                auto_ok.host.engram_decision.reason
            );
            let auto_plan = auto_ok.host.spark_remote_arena_plan.as_ref().unwrap();
            assert_eq!(auto_plan.kv.granted_cluster_bytes, expected_kv_32g);
            assert!(matches!(auto_plan.engram, SparkEngramPlan::Insufficient { .. }));
            Ok(())
        })?;

        // 4. Aborted two-phase commit refuses explicit Spark even on 6 spacious Sparks.
        let aborted = RemoteArenaDecision::Abort {
            failed_ranks: vec![],
            missing_ranks: vec![2],
            duplicate_ranks: vec![],
            mismatched_ranks: vec![],
        };
        let abort_err = resolve_with_owners_for_host_with_catalog(
            &spark6_args,
            &memory,
            no_experts(),
            0,
            &[0],
            0,
            &[],
            &[],
            &[],
            None,
            &[],
            (1u64 << 40, 1u64 << 40),
            Some(&aborted),
            Some(&catalog),
        )
        .err()
        .expect("aborted two-phase commit must fail closed for ENGRAM_PLACEMENT=spark");
        assert!(
            format!("{abort_err:#}").contains("two-phase Spark arena admission aborted"),
            "{abort_err:#}"
        );

        // 5. Explicit Spark + ENGRAM_WARM=on refuses with the warm-conflict error.
        let mut warm_args = args(dir.path());
        warm_args.peers = six_peers.clone();
        warm_args.engram_placement = EngramPlacementArg::Spark;
        warm_args.engram_warm = true;
        let warm_err = resolve_cached(&warm_args)
            .err()
            .expect("ENGRAM_PLACEMENT=spark + ENGRAM_WARM=on must fail closed");
        assert!(warm_err.to_string().contains("ENGRAM_WARM=on"), "{warm_err:#}");

        // 6. Explicit Spark with 0 peers refuses with the peer requirement error.
        let mut zero_peer_args = spark6_args;
        zero_peer_args.peers.clear();
        let peer_err = resolve_cached(&zero_peer_args)
            .err()
            .expect("ENGRAM_PLACEMENT=spark with 0 peers must fail closed");
        assert!(peer_err.to_string().contains("at least one Spark rank"), "{peer_err:#}");

        // 7. Default Auto (both with MAPPED_SCALE_PRELOAD_GIB=0 and with 1 TiB host RAM
        //    preloading all tables) and explicit Local stay Local, while Auto with an active
        //    cluster commit resolves to Spark when un-preloaded and stays Local when preloaded.
        for (mode, preload_gib) in [
            (EngramPlacementArg::Auto, 0.0),
            (EngramPlacementArg::Auto, 256.0),
            (EngramPlacementArg::Local, 0.0),
        ] {
            let mut ok_args = args(dir.path());
            ok_args.peers = six_peers.clone();
            ok_args.rtx_expert_layers = LocalLayers::Count(0);
            ok_args.mapped_scale_preload_gib = preload_gib;
            ok_args.engram_placement = mode;
            let admitted = resolve_cached(&ok_args)?;
            assert_eq!(admitted.host.engram_decision.resolved, ResolvedEngramPlacement::Local);
            assert_eq!(
                admitted.host.spark_engram_active,
                admitted.host.engram_decision.resolved == ResolvedEngramPlacement::Spark
            );
            assert!(!admitted.host.spark_engram_active);
            assert!(admitted.host.spark_remote_arena_plan.is_some());
        }
        // With an active commit decision, Auto stays Local when 1 TiB host RAM preloads all
        // Engram bytes (`mapped_scale_preload_gib = 256`), and switches to Spark when un-preloaded.
        let commit = RemoteArenaDecision::Commit;
        let mut preloaded_auto = args(dir.path());
        preloaded_auto.peers = six_peers.clone();
        preloaded_auto.rtx_expert_layers = LocalLayers::Count(0);
        preloaded_auto.mapped_scale_preload_gib = 256.0;
        preloaded_auto.engram_placement = EngramPlacementArg::Auto;
        let preloaded_ok = resolve_with_owners_for_host_with_catalog(
            &preloaded_auto,
            &memory,
            no_experts(),
            0,
            &[0],
            0,
            &[],
            &[],
            &[],
            None,
            &[],
            (1u64 << 40, 1u64 << 40),
            Some(&commit),
            Some(&catalog),
        )?;
        assert_eq!(preloaded_ok.host.engram_decision.resolved, ResolvedEngramPlacement::Local);
        assert!(!preloaded_ok.host.spark_engram_active);
        assert!(
            preloaded_ok.host.engram_decision.reason.contains("preloaded"),
            "{}",
            preloaded_ok.host.engram_decision.reason
        );
        let mut unpreloaded_auto = args(dir.path());
        unpreloaded_auto.peers = six_peers;
        unpreloaded_auto.rtx_expert_layers = LocalLayers::Count(0);
        unpreloaded_auto.engram_placement = EngramPlacementArg::Auto;
        let unpreloaded_ok = resolve_with_owners_for_host_with_catalog(
            &unpreloaded_auto,
            &memory,
            no_experts(),
            0,
            &[0],
            0,
            &[],
            &[],
            &[],
            None,
            &[],
            (128u64 << 30, 120u64 << 30),
            Some(&commit),
            Some(&catalog),
        )?;
        assert_eq!(unpreloaded_ok.host.engram_decision.resolved, ResolvedEngramPlacement::Spark);
        assert!(unpreloaded_ok.host.spark_engram_active);

        // Non-SparkNest tempdir snapshot now plans the live CoordinatorRdmaWrite fallback
        // cleanly (since ENGRAM_FILL RDMA rank targets and registered staging are wired end-to-end).
        unpreloaded_auto.prefill_batch_tokens = 256;
        unpreloaded_auto.prefill_waves = 2;
        let planned = plan_sparks(&unpreloaded_auto, &catalog, 0, 256, true, false)?
            .expect("non-SparkNest Remote Engram snapshot must plan live CoordinatorRdmaWrite fallback");
        let (planned_layers, _) = planned.admitted();
        assert_eq!(planned_layers.len(), 40);

        // HOST_CACHE_PLACEMENT=spark with local_layers == 40 still initiates Spark admission,
        // admits a positive remote-arena/kv grant with peers, and refuses cleanly when peers are absent.
        let kv_only_plan = plan_sparks(&unpreloaded_auto, &catalog, 40, 256, false, true)?;
        assert!(kv_only_plan.is_some());
        let mut with_peer_kv = args(dir.path());
        with_peer_kv.prefix.host_cache_placement =
            crate::shared::prefix::HostCachePlacementArg::Spark;
        let admitted_spark_kv = resolve(&with_peer_kv, &memory, no_experts(), 0, &[0], 0, None)?;
        assert!(admitted_spark_kv.spark_host_cache_active());
        assert!(admitted_spark_kv.spark_kv_grant.is_some_and(|g| g.bytes > 0));

        let mut no_peer_kv = args(dir.path());
        no_peer_kv.peers.clear();
        no_peer_kv.prefix.host_cache_placement = crate::shared::prefix::HostCachePlacementArg::Spark;
        let kv_err = resolve(&no_peer_kv, &memory, no_experts(), 0, &[0], 0, None)
            .err()
            .expect("HOST_CACHE_PLACEMENT=spark without peers must fail closed");
        assert!(format!("{kv_err:#}").contains("HOST_CACHE_PLACEMENT=spark"));
        Ok(())
    }

    /// `HOST_CACHE_PLACEMENT=spark` must charge the exact worst-case `dmabuf KV plane alignment`
    /// ledger reserve per GPU across all 4 compressed sources, and `Admitted::kv_device_budgets()`
    /// must cover `BackboneCache::*_device_bytes_for(..., true)` across all 16 valid
    /// `CachePlacement` source bitmasks (distributed & replicated) and TP1 over the full mod-16
    /// page residue period (`1..=16`) as well as large and maximum (`262_141..=262_144`) page
    /// counts, anchored against an independent hand-computed 4 KiB plane-pad calculation.
    #[test]
    fn tp2_dmabuf_kv_pad_covers_asymmetric_encoder_decoder_sources_and_budget_check_is_non_tautological(
    ) -> Result<()> {
        use crate::families::deepseek_v41::v41_backbone_cache::{BackboneCache, CachePlacement};
        use crate::families::deepseek_v41::v41_compressor::{
            source_dmabuf_pad_for_pages, source_max_dmabuf_pad_bytes,
        };
        let dir = tempfile::tempdir()?;
        let memory_tp2 = [(90 << 30, 96 << 30), (90 << 30, 96 << 30)];
        let memory_tp1 = [(90 << 30, 96 << 30)];
        let align = crate::shared::prefix::remote_copy::dmabuf_export_align()?;
        let expected_pad = BackboneCache::max_dmabuf_pad_per_gpu()?;
        let per_source_max = source_max_dmabuf_pad_bytes(align)?;
        assert_eq!(
            expected_pad,
            4 * per_source_max,
            "per-GPU admitted pad ({expected_pad} B) must equal 4 * per-source worst-case ({per_source_max} B)"
        );

        // Independent hand-computed regression anchor for 1 page (256 rows) at 4 KiB alignment:
        // the four exported planes have row widths 64, 4, 256, and 32 B (logical byte sizes
        // 16_384, 1_024, 65_536, and 8_192 B). Applying `align_up(plane_bytes, 4096) - plane_bytes
        // + 4096` to each plane yields 4_096 + 7_168 + 4_096 + 4_096 = 19_456 B per source
        // (77_824 B for 4 sources on one GPU), preventing a shared plane-formula bug from passing
        // tautologically.
        const ALIGN_4K: usize = 4_096;
        let manual_plane_pad = |plane_bytes: usize| -> usize {
            let aligned = (plane_bytes + ALIGN_4K - 1) & !(ALIGN_4K - 1);
            (aligned - plane_bytes) + ALIGN_4K
        };
        let hand_computed_1page_source_pad = manual_plane_pad(256 * 64)
            + manual_plane_pad(256 * 4)
            + manual_plane_pad(256 * 256)
            + manual_plane_pad(256 * 32);
        assert_eq!(hand_computed_1page_source_pad, 7_168 + 3 * 4_096);
        assert_eq!(
            source_dmabuf_pad_for_pages(1, ALIGN_4K)?,
            hand_computed_1page_source_pad,
            "1-page 4 KiB dma-buf source pad must match independent plane formula"
        );
        assert_eq!(
            source_max_dmabuf_pad_bytes(ALIGN_4K)?,
            hand_computed_1page_source_pad,
            "4 KiB worst-case per-source pad must equal the 1-page residue (19_456 B)"
        );
        assert_eq!(
            expected_pad,
            4 * hand_computed_1page_source_pad,
            "4-source per-GPU admitted pad at pinned 4 KiB alignment must equal 77_824 B"
        );
        assert_eq!(
            BackboneCache::device_bytes_for(16, [1, 1, 1, 1], true)?
                - BackboneCache::device_bytes_for(16, [1, 1, 1, 1], false)?,
            4 * hand_computed_1page_source_pad,
            "TP1 1-page BackboneCache dma-buf delta must equal independent 4-source anchor"
        );

        // 1. TP2 distributed + replicated with HOST_CACHE_PLACEMENT=spark.
        for tp2_attention in [false, true] {
            let mut tp2_args = args(dir.path());
            tp2_args.rtx_gpus = 2;
            tp2_args.tp2_attention = tp2_attention;
            tp2_args.prefix.host_cache_placement =
                crate::shared::prefix::HostCachePlacementArg::Spark;
            let admitted = resolve(&tp2_args, &memory_tp2, no_experts(), 0, &[0, 0], 0, None)?;
            assert!(admitted.spark_host_cache_active());
            assert_eq!(admitted.dmabuf_kv_pad_bytes, vec![expected_pad, expected_pad]);
            for gpu in 0..2 {
                let charged: u64 = admitted.placement.items[gpu]
                    .iter()
                    .filter(|i| i.group == "dmabuf KV plane alignment")
                    .map(|i| i.bytes)
                    .sum();
                assert_eq!(charged, expected_pad as u64, "GPU {gpu} dmabuf pad ledger charge");
            }

            let budgets = admitted.kv_device_budgets()?;
            assert_eq!(budgets[0], admitted.cache_bytes[0] + expected_pad);
            assert_eq!(budgets[1], admitted.cache_bytes[1] + expected_pad);

            // Admitted `encoder_decoder()` layout (`[0, 0, 0, 1]`) fits strictly within budgets
            // while strictly exceeding unpadded `cache_bytes` (so zero pad fails closed).
            let map = CachePlacement::encoder_decoder();
            assert_eq!(map.sources(), [0, 0, 0, 1]);
            let slots = tp2_args.concurrency as usize;
            let needed = if tp2_attention {
                BackboneCache::replicated_device_bytes_for(map, slots, admitted.pages, true)?
            } else {
                BackboneCache::distributed_device_bytes_for(map, slots, admitted.pages, true)?
            };
            for gpu in 0..2 {
                assert!(
                    needed[gpu] <= budgets[gpu],
                    "GPU {gpu} needed {} B exceeds admitted dmabuf budget {} B (tp2_attention={tp2_attention})",
                    needed[gpu],
                    budgets[gpu]
                );
                assert!(
                    needed[gpu] > admitted.cache_bytes[gpu],
                    "GPU {gpu} dmabuf KV allocation ({} B) must exceed unpadded cache_bytes ({} B) so zero pad fails closed",
                    needed[gpu],
                    admitted.cache_bytes[gpu]
                );
            }
        }

        // 2. Exhaustive proof across ALL 16 valid `CachePlacement` source bitmasks (`0b0000..=0b1111`),
        //    both distributed and replicated, plus TP1, enumerating every mod-16 residue (`1..=16`)
        //    per source (the full period relied on by `max_dmabuf_pad_bytes`), plus large and
        //    maximum (`262_141..=262_144`) boundary page counts.
        let mut sample_pages: Vec<[usize; 4]> = Vec::with_capacity(16 * 2 + 4);
        for r in 1usize..=16 {
            assert_eq!(
                source_dmabuf_pad_for_pages(r, align)?,
                source_dmabuf_pad_for_pages(r + 16, align)?,
                "dma-buf source pad must be strictly periodic mod 16 at residue {r}"
            );
            sample_pages.push([r, r, r, r]);
            sample_pages.push([
                r,
                (r % 16) + 1,
                ((r + 1) % 16) + 1,
                ((r + 2) % 16) + 1,
            ]);
        }
        sample_pages.extend_from_slice(&[
            [17, 33, 65, 129],
            [1023, 1024, 1025, 2049],
            [262_141, 262_142, 262_143, 262_144],
            [262_141, 262_141, 262_141, 262_141],
        ]);
        let slots = 16usize;
        let mut observed_max_tp1 = 0usize;
        let mut observed_max_gpu = 0usize;

        for mask in 0usize..16 {
            let src_gpus = [
                mask & 1,
                (mask >> 1) & 1,
                (mask >> 2) & 1,
                (mask >> 3) & 1,
            ];
            let mut attention = [0usize; 40];
            for layer in 2..8 {
                attention[layer] = src_gpus[0];
            }
            for layer in 8..14 {
                attention[layer] = src_gpus[1];
            }
            for layer in 14..20 {
                attention[layer] = src_gpus[2];
            }
            for layer in 20..40 {
                attention[layer] = src_gpus[3];
            }
            let placement = CachePlacement::new(attention)?;
            assert_eq!(placement.sources(), src_gpus);

            for &pages in &sample_pages {
                let mut expected_gpu_delta = [0usize; 2];
                for (src_idx, &p) in pages.iter().enumerate() {
                    expected_gpu_delta[src_gpus[src_idx]] +=
                        source_dmabuf_pad_for_pages(p, align)?;
                }

                let base_dist =
                    BackboneCache::distributed_device_bytes_for(placement, slots, pages, false)?;
                let dmabuf_dist =
                    BackboneCache::distributed_device_bytes_for(placement, slots, pages, true)?;
                let base_rep =
                    BackboneCache::replicated_device_bytes_for(placement, slots, pages, false)?;
                let dmabuf_rep =
                    BackboneCache::replicated_device_bytes_for(placement, slots, pages, true)?;

                for gpu in 0..2 {
                    let dist_delta = dmabuf_dist[gpu] - base_dist[gpu];
                    let rep_delta = dmabuf_rep[gpu] - base_rep[gpu];
                    assert_eq!(
                        dist_delta, expected_gpu_delta[gpu],
                        "distributed dmabuf delta mismatch for sources={src_gpus:?} pages={pages:?} gpu={gpu}"
                    );
                    assert_eq!(
                        rep_delta, expected_gpu_delta[gpu],
                        "replicated dmabuf delta mismatch for sources={src_gpus:?} pages={pages:?} gpu={gpu}"
                    );
                    assert!(
                        dist_delta <= expected_pad,
                        "GPU {gpu} dmabuf delta {dist_delta} B exceeds admitted pad {expected_pad} B for sources={src_gpus:?} pages={pages:?}"
                    );
                    observed_max_gpu = observed_max_gpu.max(dist_delta);
                }
            }
        }

        for &pages in &sample_pages {
            let expected_tp1_delta: usize = pages
                .iter()
                .map(|&p| source_dmabuf_pad_for_pages(p, align))
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .sum();
            let tp1_delta = BackboneCache::device_bytes_for(slots, pages, true)?
                - BackboneCache::device_bytes_for(slots, pages, false)?;
            assert_eq!(
                tp1_delta, expected_tp1_delta,
                "TP1 dmabuf delta mismatch for pages={pages:?}"
            );
            assert!(
                tp1_delta <= expected_pad,
                "TP1 dmabuf delta {tp1_delta} B exceeds admitted pad {expected_pad} B for pages={pages:?}"
            );
            observed_max_tp1 = observed_max_tp1.max(tp1_delta);
        }
        // Tightness proof: the worst-case residue actually attains `expected_pad` (zero arbitrary slack).
        assert_eq!(
            observed_max_tp1, expected_pad,
            "worst-case TP1 page residue must attain exact admitted pad {expected_pad} B"
        );
        assert_eq!(
            observed_max_gpu, expected_pad,
            "worst-case 4-source GPU placement must attain exact admitted pad {expected_pad} B"
        );

        // 3. Single-GPU with HOST_CACHE_PLACEMENT=spark covers all 4 sources on GPU0; local keeps 0 pad.
        let mut tp1_spark = args(dir.path());
        tp1_spark.prefix.host_cache_placement =
            crate::shared::prefix::HostCachePlacementArg::Spark;
        let admitted_tp1 = resolve(&tp1_spark, &memory_tp1, no_experts(), 0, &[0], 0, None)?;
        assert_eq!(admitted_tp1.dmabuf_kv_pad_bytes, vec![expected_pad]);
        let needed_tp1 = BackboneCache::device_bytes_for(
            tp1_spark.concurrency as usize,
            admitted_tp1.pages,
            true,
        )?;
        let budget_tp1 = admitted_tp1.kv_device_budgets()?[0];
        assert!(needed_tp1 <= budget_tp1 && needed_tp1 > admitted_tp1.cache_bytes[0]);

        let tp1_local = resolve(&args(dir.path()), &memory_tp1, no_experts(), 0, &[0], 0, None)?;
        assert_eq!(tp1_local.dmabuf_kv_pad_bytes, vec![0]);
        assert_eq!(tp1_local.kv_device_budgets()?, tp1_local.cache_bytes);
        Ok(())
    }
}

#[cfg(test)]
mod plan_runtime_breakdown {
    /// Prints the decode lane's planner groups beside the runtime owners'
    /// own byte functions at decode width (CUTEAFD_NATIVE_LIB: a WIP or image
    /// library; no device work).
    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB"]
    fn decode_lane_groups_against_runtime_byte_functions() -> anyhow::Result<()> {
        use crate::families::deepseek_v41::*;
        let path = std::path::PathBuf::from(std::env::var("CUTEAFD_NATIVE_LIB")?);
        // SAFETY: trusted native library; only plan metadata is read.
        let lib = unsafe { cuteafd_ffi::NativeLibrary::load(&path)? };
        let manifest = super::families::deepseek_v41::owners::native_manifest(&path, "V41_FP8_AOT.json")?;
        let programs = super::families::deepseek_v41::owners::NativePrograms::new(&manifest, 188)?;
        let rows = cuteafd_core::V41_VERIFY_ROWS as u32;
        let plan = programs.decode_lanes(rows as u64, 1, 1, super::families::deepseek_v41::resident::Fp8Head::Off, true)?;
        for d in plan.iter().filter(|d| d.group.starts_with("lane 0 ")) { eprintln!("PLAN {} {}", d.group, d.bytes); }
        let r = rows as usize;
        let lane: usize = v41_backbone_lane::BackboneLane::workspace_bytes(&lib, rows)?.into_iter().sum();
        let index: usize = v41_index_lane::IndexLane::workspace_bytes(&lib, rows)?.into_iter().sum();
        let producers = v41_backbone_execution::BackboneExecution::workspace_bytes(&lib, rows)?;
        let gates = 2 * v41_engram::layer::EngramGate::device_bytes(&lib, r)?;
        let head = v41_target_head::TargetHeadWave::device_bytes(cuteafd_core::V41_VERIFY_ROWS)?;
        for (name, bytes) in [("backbone", lane), ("index", index), ("cache producers+batch", producers),
            ("embedding", v41_target_embedding::TargetEmbeddingWave::device_bytes(r)?),
            ("engram rows", v41_engram::EngramDeviceRows::device_bytes(r)?), ("engram gates", gates),
            ("target head", head), ("target taps", v41_target_pass::TargetTapWave::device_bytes(r)?)] {
            eprintln!("RUNTIME {name} {bytes}");
        }
        Ok(())
    }
}
