//! V4.1 pre-weight facts for the shared planner; execution consumes its one admission.
pub use crate::shared::memory::budget::LocalLayers;
use anyhow::{Context, Result, ensure};
use cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms;
use cuteafd_loader_placement::placement::*;
use cuteafd_loader_deepseek::placement::families;
pub(super) use families::deepseek_v41::admission::{SparkBootstrap, spark_expert_layers};
use crate::families::deepseek_v41::v41_core_matrix;

#[cfg(test)]
fn spark_model(catalog: &cuteafd_loader_placement::OfficialV41Catalog, capacity: u32, waves: u8, lanes: u8, decode: u32, bf16: bool, world: usize)
    -> Result<cuteafd_transport::worker_selection::ModelAdmission> {
    spark_model_for_links(catalog, capacity, waves, families::deepseek_v41::admission::V41SparkLinks {
        active: true, decode_lanes: lanes, decode_rows: decode, bf16 }, world, None)
}

fn spark_model_for_links(catalog: &cuteafd_loader_placement::OfficialV41Catalog, capacity: u32, waves: u8,
    links: families::deepseek_v41::admission::V41SparkLinks, world: usize, programs: Option<RoutedPrograms>)
    -> Result<cuteafd_transport::worker_selection::ModelAdmission> {
    let (lanes, decode) = (links.decode_lanes, links.decode_rows);
    use cuteafd_loader_plan::{plan::spark_executions::admit_family_lanes, plan::spark_executions::SparkBackend};
    // The shared ladder: the unit's covering export, `waves` units buffered,
    // one decode execution per resolved lane at `decode` rows.
    let exports = match programs {
        Some(programs) if programs.decode.routed() => RoutedPrograms::v41_int8_exports()?,
        _ => SparkBackend::for_catalog(catalog)?.exports_for_world(world, catalog.nvfp4().is_some(), decode)?,
    };
    let executions = admit_family_lanes("deepseek_v41", &exports,
        (decode != cuteafd_core::V41_VERIFY_ROWS as u32).then_some(decode),
        u64::from(capacity), u64::from(waves), lanes)?;
    // Each decode lane's link at the decode width and the one prefill link at
    // the unit (its `waves` units are the prefill owner's buffered units).
    let rings = if links.active { crate::shared::placement::spark_rings(64 << 20)? }
        else { cuteafd_loader_placement::serving_capacity::DEFAULT_SPARK_RINGS };
    // Host and offline admission use the same page size. Refuse transport drift
    // rather than registering spans with a different stride from the plan.
    ensure!(rings.alignment == cuteafd_loader_placement::serving_capacity::DEFAULT_SPARK_RINGS.alignment,
        "V4.1 Spark ring alignment differs from the planner");
    let model = cuteafd_transport::worker_selection::ModelAdmission::new(links.endpoints(capacity), rings, executions)?;
    model.validate(cuteafd_core::ExpertGeometry::DEEPSEEK_V41)?;
    Ok(model)
}

/// The checkpoint as the Spark workers open it: without an Engram source, which their identity must not name.
pub(super) fn worker_view(args: &crate::cli::NativeServeArgs) -> Result<cuteafd_loader_placement::plan::checkpoint::CheckpointView> {
    use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
    Ok(CheckpointView::select(&args.snapshot, CoreView::Original)?)
}

/// Refuses `EXL3_PREFILL=int8` on a number of Sparks without int8 kernels, as `cuteafd plan` does and through the same
/// `launch_prefill` that prices the lanes. A server started without a plan has to say so before it loads a weight.
fn check_spark_prefill(args: &crate::cli::NativeServeArgs, catalog: &cuteafd_loader_placement::OfficialV41Catalog) -> Result<()> {
    if catalog.exl3().is_none() { return Ok(()); }
    crate::families::deepseek_v41::v41_experts::launch_prefill(args, catalog, args.fitq_prefill).map(drop)
}

mod fitq2_sparks;

/// The Spark admission (headers only), before any worker is contacted.
pub(super) fn plan_sparks(args: &crate::cli::NativeServeArgs,
    catalog: &cuteafd_loader_placement::OfficialV41Catalog, local_layers: usize,
    capacity: u32, spark_engram_active: bool, spark_host_cache_active: bool)
    -> Result<Option<crate::shared::placement::SparkAdmission>> {
    plan_sparks_with_export(
        args,
        catalog,
        local_layers,
        capacity,
        spark_engram_active,
        spark_host_cache_active,
        0,
    )
}

/// Like [`plan_sparks`], deducting `online_export_per_rank_bytes` strictly from Spark
/// `available_bytes` (never display carveout) when `EXPERT_SWAP_BOUNDARY=on` has active
/// online expert swapping.
pub(super) fn plan_sparks_with_export(args: &crate::cli::NativeServeArgs,
    catalog: &cuteafd_loader_placement::OfficialV41Catalog, local_layers: usize,
    capacity: u32, spark_engram_active: bool, spark_host_cache_active: bool,
    online_export_per_rank_bytes: u64)
    -> Result<Option<crate::shared::placement::SparkAdmission>> {
    let geometry = catalog.routed_experts().geometry()?;
    ensure!(local_layers <= geometry.layers as usize, "V4.1 local boundary exceeds checkpoint");
    let needs_sparks =
        !spark_expert_layers(catalog, local_layers).is_empty() || spark_engram_active || spark_host_cache_active;
    if !needs_sparks { return Ok(None); }
    if args.peers.is_empty() {
        ensure!(
            !needs_sparks,
            "V4.1 remote layers, Remote Engram, and HOST_CACHE_PLACEMENT=spark require Spark peers"
        );
        return Ok(None);
    }
    check_spark_prefill(args, catalog)?;
    let slots = super::AdmittedPrefill::resolve(args)?.waves;
    let mut admission = if catalog.fitq2().is_some() {
        let programs = crate::families::deepseek_v41::v41_experts::routed_programs(args, catalog)?;
        let peers = args.peers.iter().map(ToString::to_string).collect::<Vec<_>>();
        let parts = cuteafd_loader_placement::serving_capacity::spark_memory::runtime_parts(&peers)?;
        let (working, model) = spark_layout(catalog, local_layers, peers.len(), capacity, slots,
            args.resolved_decode_lanes(), args.resolved_decode_rows(), Some(programs))?;
        fitq2_sparks::plan_with_export(
            catalog,
            &args.native_lib,
            &working,
            model,
            &parts,
            programs,
            online_export_per_rank_bytes,
        )?
    } else {
        let programs = crate::families::deepseek_v41::v41_experts::routed_programs(args, catalog)?;
        let admission = spark_admission(&worker_view(args)?, catalog, local_layers, args.peers.len(), capacity, slots,
            args.resolved_decode_lanes(), args.resolved_decode_rows(), Some(programs))?;
        if programs.decode.routed() { admission.with_routed_programs(programs)? }
        else { admission.with_fitq_prefill(Some(catalog), programs.prefill) }
    };
    if spark_engram_active {
        let engram_load = crate::shared::memory::push_engram::EngramLoadCoordinatorPlan::for_v41(
            &args.snapshot,
            catalog,
            args.peers.len(),
        )?;
        admission = admission.with_remote_engram(engram_load)?;
    }
    Ok(Some(admission))
}

/// The Spark admission for `ranks` workers serving layers `local_layers..`,
/// the `lanes` decode lanes' and prefill link's endpoints at `capacity` (the
/// unit), `slots` prefill units buffered: what serve (and the GPU fixtures)
/// start before any transport connects.
#[allow(clippy::too_many_arguments)]
pub fn spark_admission(view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView, catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    local_layers: usize, ranks: usize, capacity: u32, slots: usize, lanes: u8, decode_rows: u32,
    programs: Option<RoutedPrograms>) -> Result<crate::shared::placement::SparkAdmission> {
    let geometry = catalog.routed_experts().geometry()?;
    let (working, model) = spark_layout(catalog, local_layers, ranks, capacity, slots, lanes, decode_rows, programs)?;
    crate::shared::placement::SparkAdmission::plan_view(view, geometry, Some(catalog), &working, ranks, model)
}

fn spark_layout(catalog: &cuteafd_loader_placement::OfficialV41Catalog, local_layers: usize,
    ranks: usize, capacity: u32, slots: usize, lanes: u8, decode_rows: u32, programs: Option<RoutedPrograms>)
    -> Result<(SparkWorkingSet, cuteafd_transport::worker_selection::ModelAdmission)> {
    let working = SparkWorkingSet { spark_layers: spark_expert_layers(catalog, local_layers).collect(),
        rtx_layers: (0..local_layers).collect(), spark_ranks: ranks, prefill_lanes: slots as u64 };
    let links = families::deepseek_v41::admission::V41SparkLinks::for_placement(catalog, local_layers, lanes, decode_rows);
    Ok((working, spark_model_for_links(catalog, capacity, u8::try_from(slots)?, links, ranks, programs)?))
}

#[cfg(test)]
mod spark_tests {
    use super::*;

    #[test]
    fn rings_match_registered_spans_on_selected_expert_ranks() -> Result<()> {
        use families::deepseek_v41::admission::V41SparkLinks;
        let root = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_v41_snapshot(root.path());
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(
            root.path(), cuteafd_loader_deepseek::FAMILIES)?;
        let geometry = cuteafd_core::ExpertGeometry::DEEPSEEK_V41;
        let setting = |name, fallback| std::env::var(name).ok()
            .filter(|s| !s.trim().is_empty()).map_or(fallback, |s| s.parse::<usize>().unwrap());
        let depth = setting("CUTEAFD_VERBS_HOST_RING_DEPTH", 8);
        let slot = setting("CUTEAFD_VERBS_HOST_RING_SLOT_BYTES", 8 << 20);
        let stride = |n: usize| n.max(slot).min(64 << 20).next_multiple_of(4096);
        for (live, decode) in [(256, 64), (2752, 64), (2752, 128), (4096, 65)] {
            for lanes in [1, 2] {
                for bf16 in [false, true] {
                    let links = V41SparkLinks { active: true, decode_rows: decode, decode_lanes: lanes, bf16 };
                    let model = spark_model(&catalog, live, 2, lanes, decode, bf16, 4)?;
                    // Independent wire census: one row descriptor, six routes, aligned hidden
                    // payload and an indexed BF16 rank reply. Each direction owns a ring.
                    let span = |rows: usize| -> Result<usize> {
                        let request = (96 + rows * (40 + 6 * 12)).next_multiple_of(16)
                            + rows * if bf16 { 10240 } else { 5120 + 160 };
                        let reply = 96 + rows * (4 + 10240);
                        let bytes = cuteafd_transport::verbs_host_persistent_ring_bytes(
                            64 << 20, request, reply, slot, 4096, depth)?;
                        assert_eq!(bytes, (stride(request) + stride(reply)) * depth);
                        Ok(bytes)
                    };
                    let bytes = (span(decode as usize)? * usize::from(lanes) + span(live as usize)?) as u64;
                    assert_eq!(model.ring_bytes(geometry)? as u64, bytes);
                    if (live, lanes, bf16, depth, slot) == (2752, 1, false, 8, 8 << 20) {
                        // Flash 1214 and EXL3 minimum cards each opened one decode and
                        // one prefill link per rank, despite buffering three prefill units.
                        let (world, host) = if decode == 128 { (3, 1_435_435_008) } else { (2, 956_956_672) };
                        let historical = spark_model(&catalog, live, 3, lanes, decode, bf16, world)?;
                        assert_eq!(historical.ring_bytes(geometry)? * world, host);
                    }
                    assert_eq!(links.ring_bytes(live, model.rings)?, bytes);
                    for (world, layers) in [(4, vec![39]), (4, vec![]), (0, vec![])] {
                        let working = SparkWorkingSet { spark_layers: layers, spark_ranks: world,
                            rtx_layers: vec![], prefill_lanes: 2 };
                        for rank in 0..=world {
                            let io = working.rank_endpoints_io(rank, geometry, &model.endpoints, model.rings)?;
                            assert_eq!(io.mapped_rings, if rank < world && !working.spark_layers.is_empty() { bytes } else { 0 });
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn invalid_rings_only_reject_active_experts() -> Result<()> {
        // Isolate the process-wide overrides from other admissions in this test binary.
        const CHILD: &str = "CUTEAFD_V41_INVALID_RINGS_CHILD";
        let Ok(invalid) = std::env::var(CHILD) else {
            for (name, value) in [("CUTEAFD_VERBS_HOST_RING_DEPTH", "9"), ("CUTEAFD_VERBS_HOST_RING_SLOT_BYTES", "0")] {
                let output = std::process::Command::new(std::env::current_exe()?)
                    .arg("spark_tests::invalid_rings_only_reject_active_experts")
                    .env_remove("CUTEAFD_VERBS_HOST_RING_DEPTH")
                    .env_remove("CUTEAFD_VERBS_HOST_RING_SLOT_BYTES")
                    .env(CHILD, name).env(name, value).output()?;
                let stdout = String::from_utf8_lossy(&output.stdout);
                ensure!(output.status.success() && stdout.contains("1 passed"),
                    "{name} refusal failed: {stdout} {}", String::from_utf8_lossy(&output.stderr));
            }
            return Ok(());
        };
        let root = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_v41_snapshot(root.path());
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(
            root.path(), cuteafd_loader_deepseek::FAMILIES)?;
        let routed = catalog.routed_experts().layers;
        for lanes in [1, 2] {
            let links = |onboard| families::deepseek_v41::admission::V41SparkLinks::for_placement(
                &catalog, onboard, lanes, 64);
            // The same four peers may serve only Engram, or also the final expert layer.
            let idle = spark_model_for_links(&catalog, 256, 2, links(routed), 4, None)?;
            assert_eq!(idle.rings, cuteafd_loader_placement::serving_capacity::DEFAULT_SPARK_RINGS);
            let err = spark_model_for_links(&catalog, 256, 2, links(routed - 1), 4, None).unwrap_err();
            assert!(format!("{err:#}").contains(&invalid));
        }
        Ok(())
    }

    #[test]
    fn planner_and_serve_admit_identical_spark_owners() -> Result<()> {
        let root = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_v41_snapshot(root.path());
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(root.path(), cuteafd_loader_deepseek::FAMILIES)?;
        let backend = cuteafd_loader_plan::plan::spark_executions::SparkBackend::for_catalog(&catalog)?;
        for live in [256u32, 2048, 4096] {
            for waves in [1u8, 2] {
                // The planner's resolved unit and waves, as serve admits them.
                let options = cuteafd_loader_plan::plan::layout::LayoutOptions { prefill_unit_rows: Some(u64::from(live)),
                    prefill_waves: u64::from(waves), ..Default::default() };
                for lanes in [1u8, 2] {
                    for (world, decode) in (2..=8).flat_map(|world| [64u32, 65, 96, 128, 256].into_iter().map(move |decode| (world, decode))) {
                        let options = cuteafd_loader_plan::plan::layout::LayoutOptions {
                            decode_lanes: lanes, decode_rows: decode, ..options.clone()
                        };
                        let served = spark_model(&catalog, live, waves, lanes, decode, false, world);
                        let planned = cuteafd_loader_plan::plan::layout::planned_spark_executions_for_world(
                            "deepseek_v41", backend, None, &options, world, false);
                        if matches!(world, 4 | 6 | 8) && decode > cuteafd_core::V41_SPARK_MAX_DECODE_ROWS as u32 {
                            assert!(served.is_err() && planned.is_err());
                        } else {
                            let served = served?.executions;
                            assert_eq!(served, planned?);
                            assert_eq!(served.decode[0].capacity, decode);
                            let compiled = match (decode, matches!(world, 4 | 6 | 8)) {
                                (64, _) => 64,
                                (65..=128, true) => 128,
                                (65..=256, _) => 256,
                                _ => unreachable!(),
                            };
                            assert_eq!(served.decode[0].compiled_capacity, compiled);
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
        cuteafd_loader_placement::plan::testing::write_v41_snapshot(root.path());
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(root.path(), cuteafd_loader_deepseek::FAMILIES)?;
        let model = spark_model(&catalog, cuteafd_core::V41_VERIFY_ROWS as u32, 2, 2, cuteafd_core::V41_VERIFY_ROWS as u32, false, 4)?;
        model.validate(cuteafd_core::ExpertGeometry::DEEPSEEK_V41)?;
        assert!(spark_model(&catalog, 16, 2, 2, cuteafd_core::V41_VERIFY_ROWS as u32, false, 4).is_err(),
            "16-row endpoints cannot admit the 64-row decode owners");
        Ok(())
    }

    #[test]
    fn endpoint_contract_covers_the_decode_and_prefill_links() -> Result<()> {
        let root = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_v41_snapshot(root.path());
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(root.path(), cuteafd_loader_deepseek::FAMILIES)?;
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

pub(super) fn projections(args: &crate::cli::NativeServeArgs) -> families::deepseek_v41::owners::ProjectionSplit {
    families::deepseek_v41::owners::ProjectionSplit {
        query: args.tp2_query_projection,
        output: args.tp2_output_projection,
    }
}

/// Plan == runtime (WP6): the decode lanes' and prefill slots' device
/// allocations on each of `gpus` (their ledger owners) are exactly what the
/// planner charges (`NativePrograms::target`). A retained temporary or an
/// unmodelled owner fails startup instead of silently shrinking the pool.
#[allow(clippy::too_many_arguments)]
pub(super) fn verify_target_charges(lib: &cuteafd_ffi::NativeLibrary, catalog: &cuteafd_loader_placement::OfficialV41Catalog, args: &crate::cli::NativeServeArgs, gpus: &[i32],
    decode_rows: u32, lanes: u8, reserve: u64, unit: u32, slots: usize) -> Result<()> {
    use cuteafd_ffi::memory_ledger::{snapshot, Space};
    let manifest = families::deepseek_v41::owners::native_manifest(&args.native_lib, "V41_FP8_AOT.json")?;
    let programs = families::deepseek_v41::owners::NativePrograms::new(&manifest, u32::try_from(lib.sm_count()?)?)?
        .with_core(catalog.exl3_core(), false, u64::from(decode_rows))?
        .with_prefill_precision(v41_core_matrix::dense_prefill())
        .with_fitq_decode(v41_core_matrix::fitq_decode())
        .with_dual_attention(args.tp2_attention)
        .with_projections(projections(args));
    let head_mode = crate::families::deepseek_v41::v41_tensors::head_mode(catalog);
    let window_batch = gpus.len() == 1 && super::BackboneExecution::window_batch_enabled();
    let ranks = gpus.len();
    let lanes = programs.decode_lanes(u64::from(decode_rows), lanes, ranks, head_mode, window_batch)?;
    let prefill = programs.prefill_slots(reserve, u64::from(unit), u64::from(decode_rows), ranks, slots, u64::from(args.concurrency),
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
                let group = match group {
                    "window batch table" => "cache producers",
                    // The sink is transport allocated by the same dual storage.
                    "dual attention sink" => "dual attention",
                    other => other,
                };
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
/// Returns the allocations behind it.
#[allow(clippy::too_many_arguments)]
pub(super) fn verify_expert_charges(catalog: &cuteafd_loader_placement::OfficialV41Catalog, native_lib: &std::path::Path,
    sms: u32, ranks: usize, unit: u32, slots: usize, reserve: u64, decode_rows: u32, lanes: u8,
    prefill: cuteafd_loader_placement::plan::fitq_prefill::Request, decode_plan: families::deepseek_v41::owners::FitqDecode, exact: u64) -> Result<Vec<u64>> {
    let programs = families::deepseek_v41::owners::native_manifest_path(native_lib, "PROGRAMS.json")?;
    let (_, requests) = families::deepseek_v41::expert_inventory(catalog, &programs, u64::from(unit), ranks, sms,
        slots, reserve, u64::from(decode_rows), lanes, prefill, decode_plan).context("V4.1 expert workspaces of the plan")?;
    let planned = requests.iter().sum::<u64>();
    tracing::info!(planned, exact, ranks, unit, slots, reserve, "V4.1 expert workspaces: plan == runtime");
    ensure!(planned == exact, "V4.1 expert workspaces: planned {planned} B per GPU, serve admits {exact} B ({:+} B)",
        exact as i64 - planned as i64);
    Ok(requests)
}

/// Startup admission runs before any weight payload or device owner.
/// Loading-only owners are charged at their sequential phase, not retained in the KV ledger.
fn validate_owner_modes(args: &crate::cli::NativeServeArgs) -> Result<()> {
    for (enabled, mode, missing) in [
        (args.tp2_query_projection, "--tp2-query-projection", "query projection load peaks and live owner reconciliation"),
        (args.tp2_output_projection, "--tp2-output-projection", "output projection load peaks and live owner reconciliation"),
    ] {
        ensure!(!enabled, "unsupported V4.1 {mode}: pre-weight contract is missing owner facts for {missing}");
    }
    Ok(())
}

/// Freeze the active layout and both decode modes before sampling module
/// residency. Preload and admission consume the very same selection.
pub(super) struct Preweight {
    pub target_layout: families::deepseek_v41::weight_layout::TargetLayout,
    pub decode: families::deepseek_v41::owners::FitqDecode,
    fitq_package: Option<serde_json::Value>,
}

pub(super) fn prepare_preweight(
    lib: &cuteafd_ffi::NativeLibrary,
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    args: &crate::cli::NativeServeArgs,
) -> Result<Preweight> {
    use families::deepseek_v41::owners;
    validate_owner_modes(args)?;
    if args.tp2_attention {
        families::deepseek_v41::dual_attention_warning().emit();
    }
    let swap = args.expert_swap_options()?;
    families::deepseek_v41::expert_cache::validate_v41_expert_swap(
        catalog,
        args.rtx_gpus as usize,
        args.resolved_decode_lanes(),
        args.peers.len(),
        args.rtx_expert_layers.onboard(catalog.routed_experts().layers),
        &swap,
    )?;
    ensure!(!args.dspark || catalog.draft().fitq2().is_none(),
        cuteafd_loader_placement::families::deepseek_v41::v41_catalog::drafter::NOT_BUNDLED);
    let modes = crate::families::deepseek_v41::v41_experts::launch_decode(args, catalog)?;
    let (_, total) = lib.cuda_memory_info()?;
    let ranks = args.rtx_gpus as usize;
    let gpu_embedding = embedding_placement(args.embedding_placement, total) == crate::shared::memory::EmbedPlacement::Gpu;
    let target_layout = crate::families::deepseek_v41::weight_layout::target_layout(catalog,
        (ranks == 2).then(crate::families::deepseek_v41::v41_backbone_cache::CachePlacement::encoder_decoder),
        gpu_embedding, crate::families::deepseek_v41::v41_tensors::head_mode(catalog),
        ranks == 2 && args.tp2_query_projection, ranks == 2 && args.tp2_output_projection)?;
    let decode;
    let fitq_package = if catalog.fitq2().is_some() {
        let package = owners::native_manifest(&args.native_lib, "PROGRAMS.json")?;
        let launch = crate::families::deepseek_v41::v41_experts::launch_prefill(args, catalog, args.fitq_prefill)?;
        let rows = cuteafd_core::coordinator_programs::v41_live_rows(args.prefill_batch_tokens)
            .context("invalid V4.1 prefill batch")?;
        decode = owners::FitqDecode::resolve(catalog, args.fitq_decode, &package, &target_layout,
            args.resolved_decode_rows() as usize)?.with_prefill(families::deepseek_v41::dense_precision(launch),
                &package, &target_layout, catalog, rows as usize)?;
        Some(package)
    } else {
        if let Some(exl3) = catalog.exl3() {
            for warning in exl3.native_slot_warnings("deepseek_v41", args.dspark) {
                warning.emit();
            }
        }
        if modes.int8() {
            families::deepseek_v41::mul1_decode_warning().emit();
        }
        decode = owners::FitqDecode::routed_only(modes);
        None
    };
    v41_core_matrix::set_fitq_decode(decode.clone());
    Ok(Preweight { target_layout, decode, fitq_package })
}

/// `preweight_context` is each rank's sampled context plus selected modules,
/// excluding ledger-tracked allocations. Module bytes are a subset, not additive.
pub(super) fn admit_startup(
    lib: &cuteafd_ffi::NativeLibrary,
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    args: &crate::cli::NativeServeArgs,
    preweight_context: &[u64],
    preweight: Preweight,
) -> Result<Admitted> {
    use super::*;
    let Preweight { target_layout, decode, fitq_package } = preweight;
    let ranks = args.rtx_gpus as usize;
    let capacity = cuteafd_core::coordinator_programs::v41_live_rows(args.prefill_batch_tokens)
        .context("invalid V4.1 prefill batch")?;
    use cuteafd_core::memory_layout::{Basis, Category};
    use families::deepseek_v41::{owners, resident};
    let config = serde_json::from_slice(&std::fs::read(catalog.snapshot().join("config.json"))?)?;
    // The checkpoint must still be a supported native backbone; its retained
    // device weights are charged as the exact arenas serving allocates.
    resident::catalog_weights(catalog, &config, ranks, false).context("unsupported V4.1 native backbone residency")?;
    let weights = owners::target_arena_demands(&target_layout);
    let manifest = owners::native_manifest(&args.native_lib, "V41_FP8_AOT.json")?;
    let sms = u32::try_from(lib.sm_count()?)?;
    let launch = crate::families::deepseek_v41::v41_experts::launch_prefill(args, catalog, args.fitq_prefill)?;
    let precision = families::deepseek_v41::dense_precision(launch);
    let programs = owners::NativePrograms::new(&manifest, sms)?
        .with_core(catalog.exl3_core(), args.dspark, u64::from(args.resolved_decode_rows()))?
        .with_prefill_precision(precision);
    if let Some(fitq) = catalog.fitq2() {
        let package = fitq_package.context("missing V4.1 FITQ preweight package")?;
        programs.require_fitq2_target(&package, &target_layout, catalog.exl3_core(),
            capacity as usize, args.resolved_decode_rows() as usize)?;
        if local_vision_owner(cuteafd_api::openai::vision_input_enabled(), args.vision_peers.is_some())
            && !fitq.vision_fq6.is_empty() {
            owners::require_fitq2_vision_programs(&package, 9216)?;
        }
    } else if precision == cuteafd_loader_deepseek::serving_capacity::v41_routes::Precision::A8 {
        programs.require_trellis_programs(&owners::native_manifest(&args.native_lib, "PROGRAMS.json")?)?;
    }
    // One and two RTX workers both enter here before TP2 and dSpark size their owners.
    v41_core_matrix::set_dense_prefill(precision);
    let programs = programs.with_fitq_decode(decode).with_dual_attention(args.tp2_attention)
        .with_projections(projections(args));
    // The plan's recipes read the program list and what is installed beside it.
    let recipes = owners::native_manifest_path(&args.native_lib, "PROGRAMS.json")?;
    // Every owner serve allocates: the resolved decode lanes, the prefill slots' storage.
    let shape = super::AdmittedPrefill::resolve(args)?;
    let passes = shape.waves;
    let lanes = args.resolved_decode_lanes();
    let decode_rows = args.resolved_decode_rows();
    let mut target = programs.target(u64::from(decode_rows), lanes, shape.reserve_rows() as u64,
        u64::from(capacity), ranks, passes, u64::from(args.concurrency),
        crate::families::deepseek_v41::v41_tensors::head_mode(catalog),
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
        crate::families::deepseek_v41::v41_tensors::head_mode(catalog))?] } else { Vec::new() };
    ensure!(args.resolved_prefix_entries() <= 128, "invalid retained-turn limit");
    let slots = super::prefix::Arenas::slots_for(args) as u64;
    let mut target_owners = owners::TargetOwners::new(weights, target, ranks,
        owners::transports(u64::from(decode_rows), u64::from(lanes), u64::from(capacity), args.peers.len(), passes, cuteafd_core::SparkReplyFormat::resolve(cuteafd_core::spark_reply::requested().prefill, false))?, slots)?;
    let draft = if args.dspark {
        let draft_marks = super::prefix::Arenas::draft_mark_bytes(usize::try_from(slots)?)?;
        let mut draft = if ranks == 1 {
            crate::families::deepseek_v41::v41_experts::dspark::DsparkWeights::single_inventory(
                lib, catalog.draft(), capacity, decode_rows, args.concurrency, lanes, cuteafd_core::MAX_DSPARK_PROPOSALS)?
        } else {
            crate::shared::memory::device::Device { library: lib, id: 1 }.run(||
                crate::families::deepseek_v41::v41_experts::dspark::DsparkWeights::distributed_inventory(
                    lib, catalog.draft(), capacity, decode_rows, args.concurrency, lanes, cuteafd_core::MAX_DSPARK_PROPOSALS,
                    args.tp2_dspark_experts, 64640, draft_marks))?
        };
        draft.marks = draft_marks as u64;
        // The runtime prices the drafter's totals; the plan's recipe also knows every allocation behind them.
        let listed = families::deepseek_v41::draft_runtime(catalog.draft(), &programs, &recipes, u64::from(capacity),
            u64::from(decode_rows), u64::from(args.concurrency), u64::from(lanes), ranks,
            crate::families::deepseek_v41::v41_tensors::head_mode(catalog), args.tp2_dspark_experts)
            .context("V4.1 drafter allocations of the plan")?;
        let totals = |demands: &[Demand]| (0..ranks).map(|gpu| demands.iter()
            .filter(|demand| usize::from(demand.gpu) == gpu).map(|demand| demand.bytes).sum::<u64>()).collect::<Vec<_>>();
        let (planned, runtime) = (totals(&listed), totals(&draft.runtime));
        if planned == runtime { draft.runtime = listed; } else {
            tracing::warn!(?planned, ?runtime,
                "the plan's drafter differs from the runtime's; the rounding of its allocations is adopted after loading");
        }
        Some(draft)
    } else { None };
    let mut weight_arenas = target_layout.ranks.clone();
    if local_vision_owner(cuteafd_api::openai::vision_input_enabled(), args.vision_peers.is_some()) {
        // The tower's arena (root, logical claim, tail) and its execution
        // buffers are separate owners allocated together on its thread.
        let arena = cuteafd_loader_deepseek::placement::families::deepseek_v41::weight_layout::vision_layout_from_catalog(catalog)?;
        let device = crate::families::deepseek_v41::v41_vision::VisionRuntime::device_bytes(catalog, 9216)? as u64;
        let scratch = resident::vision_scratch_requests_for_catalog(catalog)?;
        ensure!(device.checked_sub(arena.bytes() as u64) == Some(scratch.iter().sum()), "vision scratch differs from its plan");
        target_owners.add_vision(owners::arena_demand(args.vision_gpu, &arena))?;
        target_owners.add_vision(Demand::listed(args.vision_gpu, Category::Workspace, "vision scratch", scratch, Basis::Formula))?;
        weight_arenas.push(arena);
    }
    // TP2 loads vision before dSpark. TP1 loads it afterwards, as tracked by TargetOwners.
    if let Some(draft) = &draft {
        startup.extend(target_owners.draft_load_phases(draft)?);
    }
    let fixed_demands = target_owners.fixed;
    let fixed = fixed_demands.iter().try_fold(0u64, |n, d|
        n.checked_add(d.bytes).context("startup fixed-owner overflow"))?;
    let expert_rows = if catalog.fitq2().is_some() { capacity } else {
        cuteafd_core::coordinator_programs::v41_aot_rows(capacity).context("invalid local expert capacity")?
    };
    let experts = expert_demands(lib, catalog, expert_rows, ranks)?;
    let workspace = if ranks == 1 { local_workspace(lib, catalog, args, expert_rows)? } else {
        use crate::families::deepseek_v41::v41_experts::{routed_package, tp2_ffn::Storage};
        let exl3 = routed_package(lib.artifact_root(), catalog, 2)?;
        let prefill = crate::families::deepseek_v41::v41_experts::routed_programs(args, catalog)?;
        let lane = |rows, unit, step| match &exl3 {
            Some(package) => Storage::exl3_storage_bytes(lib, catalog, package, rows, unit, step, prefill),
            None => Storage::storage_bytes(lib, rows, unit, catalog.nvfp4().is_some()),
        };
        (lane(shape.reserve_rows() as u32, capacity, Step::Prefill)? + usize::from(lanes) * lane(decode_rows, decode_rows, Step::Decode)?) as u64
    };
    let workspace = if workspace == 0 { Vec::new() } else {
        verify_expert_charges(catalog, &args.native_lib, sms, ranks, capacity, passes, shape.reserve_rows() as u64,
            decode_rows, lanes, launch, v41_core_matrix::fitq_decode(), workspace)?
    };
    // Native geometry queries may initialize modules. Observe that CUDA cost
    // only after every query, still before payloads or retained device owners.
    let mut memory = Vec::new();
    for gpu in 0..ranks {
        lib.cuda_set_device(gpu as i32)?;
        memory.push(measured_pool_memory(lib)?);
    }
    lib.cuda_set_device(0)?;
    let minimum = usize::from(
        ranks == 2 && !(catalog.fitq2().is_some() && args.expert_swap_boundary.is_enabled()),
    );
    let pool = {
        #[cfg(not(test))]
        {
            let host_memory =
                cuteafd_loader_io::formats::mapped_preload::host_memory_before_process()?;
            let gpu_ids: Vec<i32> = (0..ranks as i32).collect();
            resolve_with_owners_for_host_with_catalog_and_preflight_sms(
                args,
                &memory,
                experts,
                workspace,
                &vec![0; ranks],
                minimum,
                sms,
                &fixed_demands,
                &weight_arenas,
                &startup,
                draft.as_ref(),
                preweight_context,
                host_memory,
                SparkEngramCommitSelection::Policy,
                Some(catalog),
                crate::shared::remote_arena_session::resolve_coordinator_rdma_selection,
                |rdma| {
                    crate::shared::remote_arena_session::verify_gpu_landing_probes(
                        lib, rdma, &gpu_ids,
                    )
                    .map(|_| ())
                },
            )
        }
        #[cfg(test)]
        {
            resolve_with_owners_with_catalog(
                args,
                &memory,
                experts,
                workspace,
                &vec![0; ranks],
                minimum,
                &fixed_demands,
                &weight_arenas,
                &startup,
                draft.as_ref(),
                preweight_context,
                catalog,
            )
        }
    }
    .with_context(|| format!("V4.1 startup refused before weights: fixed owners {fixed}"))?;
    check_spark_prefill(args, catalog)?;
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
    let row_bytes = cuteafd_loader_placement::ENGRAM_DEVICE_ROW_BYTES as u64;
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
    use cuteafd_loader_deepseek::placement::families::deepseek_v41::owners;
    /// The planner's own target list (decode lanes + prefill slot set) passes
    /// the Engram check at every pinned depth, and the check still refuses a
    /// missing, mis-sized or misplaced owner.
    #[test]
    fn engram_row_admission_matches_the_slot_set_and_decode_lanes() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let manifest = cuteafd_loader_placement::plan::testing::write_v41_workspaces(dir.path());
        let fp8: serde_json::Value = serde_json::from_slice(&std::fs::read(
            manifest.parent().unwrap().join("V41_FP8_AOT.json"))?)?;
        let programs = cuteafd_loader_deepseek::placement::families::deepseek_v41::owners::NativePrograms::new(&fp8, 188)?;
        for k in 2..=4u64 {
            let unit = cuteafd_loader_placement::serving_capacity::prefill_waves::unit_rows(k);
            let reserve = (k * unit) as usize;
            let target = programs.target(owners::DECODE_LANE_ROWS, 2, reserve as u64, unit, 1, k as usize, 16,
                cuteafd_loader_deepseek::placement::families::deepseek_v41::resident::Fp8Head::Off, true)?;
            super::validate_engram_rows(&target, reserve, owners::DECODE_LANE_ROWS as usize, 2)?;
            assert!(super::validate_engram_rows(&target, reserve - 64, owners::DECODE_LANE_ROWS as usize, 2).is_err(), "reserve mismatch");
            let missing: Vec<_> = target.iter().filter(|d| d.group != "lane 1 engram rows").cloned().collect();
            assert!(super::validate_engram_rows(&missing, reserve, owners::DECODE_LANE_ROWS as usize, 2).is_err(), "missing decode lane");
            let mut moved = target.clone();
            moved.iter_mut().find(|d| d.group == "prefill slots engram rows").unwrap().gpu = 1;
            assert!(super::validate_engram_rows(&moved, reserve, owners::DECODE_LANE_ROWS as usize, 2).is_err(), "off the gate GPU");
            // One lane: exactly lane 0's planes; a second lane's would be unplanned.
            let one = programs.target(owners::DECODE_LANE_ROWS, 1, reserve as u64, unit, 1, k as usize, 16,
                cuteafd_loader_deepseek::placement::families::deepseek_v41::resident::Fp8Head::Off, true)?;
            super::validate_engram_rows(&one, reserve, owners::DECODE_LANE_ROWS as usize, 1)?;
            assert!(super::validate_engram_rows(&target, reserve, owners::DECODE_LANE_ROWS as usize, 1).is_err(), "second lane charged");
        }
        Ok(())
    }

    #[test]
    fn dual_sparse_replaces_full_storage_once_per_rank_and_lane() -> anyhow::Result<()> {
        use crate::families::deepseek_v41::{graph_policy, v41_sparse_attention::{
            SparseAttentionStorage, dual::DualAttentionStorage,
        }};
        use cuteafd_loader_deepseek::placement::families::deepseek_v41::resident::Fp8Head;
        let dir = tempfile::tempdir()?;
        let manifest = cuteafd_loader_placement::plan::testing::write_v41_workspaces(dir.path());
        let fp8 = serde_json::from_slice(&std::fs::read(manifest.parent().unwrap().join("V41_FP8_AOT.json"))?)?;
        let ordinary = owners::NativePrograms::new(&fp8, 188)?;
        let dual = owners::NativePrograms::new(&fp8, 188)?.with_dual_attention(true);
        assert!(dual.decode_lanes(64, 1, 1, Fp8Head::Off, false).is_err());
        for (rows, lanes, slots) in [(64u64, 1u8, 2usize), (80, 2, 4)] {
            let _server = graph_policy::server_rows_for_test(rows as u32);
            let unit = cuteafd_loader_placement::serving_capacity::prefill_waves::unit_rows(slots as u64);
            let target = |programs: &owners::NativePrograms<'_>| programs.target(
                rows, lanes, unit * slots as u64, unit, 2, slots, 16, Fp8Head::Off, false);
            let base = target(&ordinary)?;
            let split = target(&dual)?;
            for rank in 0..2 {
                let scopes = (0..lanes).map(|lane| (format!("lane {lane}"), "backbone", rows))
                    .chain(std::iter::once(("prefill slots".to_string(), "lane", unit)));
                let mut delta = 0;
                for (prefix, component, capacity) in scopes {
                    let capacity = capacity as usize;
                    let full = SparseAttentionStorage::<'_, 64>::storage_bytes(capacity)? as u64;
                    let [source, peer] = DualAttentionStorage::storage_bytes(capacity)?;
                    let both = (source + peer) as u64;
                    let group = format!("{prefix} {component}");
                    let old = base.iter().find(|d| d.gpu == rank && d.group == group).unwrap();
                    let new = split.iter().find(|d| d.gpu == rank && d.group == group).unwrap();
                    assert_eq!(old.bytes - new.bytes, full);
                    let workspace = split.iter().find(|d| d.gpu == rank && d.group == format!("{prefix} dual attention")).unwrap();
                    let sink = split.iter().find(|d| d.gpu == rank && d.group == format!("{prefix} dual attention sink")).unwrap();
                    assert_eq!(workspace.requests.len(), 24);
                    assert_eq!(sink.requests, [128]);
                    assert_eq!(workspace.bytes + sink.bytes, both);
                    delta += both - full;
                }
                let before: u64 = base.iter().filter(|d| d.gpu == rank).map(|d| d.bytes).sum();
                let after: u64 = split.iter().filter(|d| d.gpu == rank).map(|d| d.bytes).sum();
                assert_eq!(after, before + delta);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires sealed V4.1 FP8 projection plans and two GPUs"]
    fn projection_ledger_matches_each_shard_and_owner_gather() -> anyhow::Result<()> {
        use crate::families::deepseek_v41::v41_projection_tp2::Storage;
        use crate::shared::memory::device::Device;
        use cuteafd_ffi::memory_ledger::{AllocationAudit, AllocationEvent, snapshot, Space};
        use cuteafd_loader_deepseek::placement::families::deepseek_v41::resident::Fp8Head;
        let path = std::path::PathBuf::from(std::env::var("CUTEAFD_NATIVE_LIB")?);
        // SAFETY: the GPU runner supplies the matching sealed native library.
        let lib = unsafe { cuteafd_ffi::NativeLibrary::load(&path)? };
        lib.cuda_set_device(0)?;
        let devices = [Device { library: &lib, id: 0 }, Device { library: &lib, id: 1 }];
        let manifest = owners::native_manifest(&path, "V41_FP8_AOT.json")?;
        let split = owners::ProjectionSplit { query: true, output: true };
        let programs = owners::NativePrograms::new(&manifest, u32::try_from(lib.sm_count()?)?)?
            .with_dual_attention(true).with_projections(split);
        let scope = "v41/test/projections";
        // Same units as the server: 4096, 2752 and 2048 at two, three and four waves.
        for slots in [0, 2, 3, 4] {
            let (prefix, unit, plan) = if slots == 0 {
                ("lane 0", 64, programs.decode_lanes(64, 1, 2, Fp8Head::Off, false)?)
            } else {
                let rows = cuteafd_loader_placement::serving_capacity::prefill_waves::unit_rows(slots);
                let live = cuteafd_core::coordinator_programs::v41_live_rows(u32::try_from(rows)?).unwrap();
                assert_eq!(u64::from(live), rows);
                ("prefill slots", live, programs.prefill_slots(rows * slots, rows, 64, 2, slots as usize,
                    16, Fp8Head::Off, false)?)
            };
            for kind in split.enabled() {
                let label = format!("{scope}/{}", kind.group());
                let group = format!("{prefix} {}", kind.group());
                let audit = AllocationAudit::begin();
                let storage = super::scoped(scope, kind.group(), || Ok([
                    Storage::new(devices, kind, unit, 0)?, Storage::new(devices, kind, unit, 1)?,
                ]))?;
                let history = audit.finish();
                for gpu in 0..2 {
                    let demand = plan.iter().find(|d| i32::from(d.gpu) == gpu && d.group == group).unwrap();
                    let mut expected = demand.requests.clone();
                    let mut actual: Vec<_> = history.events.iter().filter_map(|event| match event {
                        AllocationEvent::Allocated(r) if r.key.space == Space::Device && r.key.device == gpu
                            && r.key.owner == Some(label.as_str()) => Some(r.bytes as u64),
                        _ => None,
                    }).collect();
                    actual.sort_unstable();
                    expected.sort_unstable();
                    assert_eq!(actual, expected, "GPU {gpu} {group}");
                    assert_eq!(snapshot().by_owner(Space::Device, gpu).get(label.as_str()),
                        Some(&(demand.bytes as usize)), "GPU {gpu} {group}");
                }
                drop(storage);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires compact sparse attention and two GPUs"]
    fn dual_sparse_ledger_counts_both_directions_once() -> anyhow::Result<()> {
        use crate::families::deepseek_v41::{v41_backbone_lane::LaneAttention,
            v41_sparse_attention::dual::DualAttentionStorage};
        use cuteafd_ffi::memory_ledger::{AllocationAudit, AllocationEvent};
        use crate::shared::memory::device::Device;
        use cuteafd_ffi::memory_ledger::{snapshot, Space};
        // SAFETY: the GPU runner supplies the matching sealed native library.
        let lib = unsafe { cuteafd_ffi::NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        lib.cuda_set_device(0)?;
        let devices = [Device { library: &lib, id: 0 }, Device { library: &lib, id: 1 }];
        let scope = "v41/test/dual-sparse";
        for (unit, slots) in [(64, 1), (2048, 4)] {
            let audit = AllocationAudit::begin();
            let waves = super::scoped(scope, "both", || {
                let mut waves = Vec::new();
                for pair in [devices, [devices[1], devices[0]]] {
                    let storage = DualAttentionStorage::new(pair, unit)?;
                    pair[0].run(|| {
                        let attention = LaneAttention::new(pair[0], unit, &[0, 1], Some(storage))?;
                        for _ in 0..slots {
                            let (full, dual) = attention.waves(pair[0], unit)?;
                            assert!(full.is_none());
                            waves.push(dual.expect("dual lane"));
                        }
                        Ok(())
                    })?;
                }
                Ok(waves)
            })?;
            let expected: usize = DualAttentionStorage::storage_bytes(unit)?.into_iter().sum();
            // A final snapshot alone misses a full-head allocation released
            // during construction. Check every device allocation as well.
            let history = audit.finish();
            for gpu in 0..2 {
                let allocated: usize = history.events.iter().filter_map(|event| match event {
                    AllocationEvent::Allocated(record) if record.key.space == Space::Device
                        && record.key.device == gpu && record.key.owner == Some("v41/test/dual-sparse/both")
                        => Some(record.bytes),
                    _ => None,
                }).sum();
                assert_eq!(allocated, expected, "transient allocation on GPU {gpu}, unit {unit}, slots {slots}");
                assert_eq!(snapshot().by_owner(Space::Device, gpu).get("v41/test/dual-sparse/both"),
                    Some(&expected), "GPU {gpu}, unit {unit}, slots {slots}");
            }
            drop(waves);
            for gpu in 0..2 {
                assert_eq!(snapshot().by_owner(Space::Device, gpu).get("v41/test/dual-sparse/both"), None);
            }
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
            cuteafd_loader_deepseek::placement::families::deepseek_v41::verify_workspace_growth(1, 0)
        );
        let wide = DistributedTargetHead::device_bytes(rows, 64640)?;
        let narrow = DistributedTargetHead::device_bytes(48, 64640)?;
        for rank in 0..2 {
            assert_eq!(
                (2 * (wide[rank] - narrow[rank] + sparse_growth)) as u64,
                cuteafd_loader_deepseek::placement::families::deepseek_v41::verify_workspace_growth(2, rank)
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
    /// Admitted device prefix mark arena slot count (host-off count when `HOST_CACHE_PLACEMENT=auto`
    /// promotes to `Spark` so live fallback to `Off` retains full host-off GPU prefix snapshots).
    pub prefix_mark_slots: usize,
    pub spark_kv_grant: Option<cuteafd_core::remote_arena::RemoteArenaGrant>,
    /// Per-rank Spark leftover bytes computed by the shared `v41_spark_leftover_bytes`.
    pub spark_leftover_bytes: Vec<u64>,
    /// The admitted plan, kept so the Ready boundary can verify its predicted
    /// runtime-base owners against the device without re-solving.
    pub solved: cuteafd_loader_placement::placement::planner::ResolvedPlan,
    /// The checkpoint header the plan was admitted from, kept for the pre-pool
    /// measurement's pool re-fit (never re-read from disk).
    pub config: serde_json::Value,
    /// The pool policy's ceiling, exactly the value `prepare` bounded the
    /// solve with.
    pub maximum_pool_tokens: u64,
    /// Admitted `#1579` FITQ 2.0 partial/online expert cache (`None` when `off` or after fallback).
    pub partial_expert_cache: Option<cuteafd_loader_placement::placement::expert_cache::Fitq2PartialCacheAdmission>,
    /// Structured reason if an enabled `EXPERT_SWAP_BOUNDARY` fell back to whole-layer placement.
    pub partial_cache_fallback: Option<cuteafd_loader_placement::placement::expert_cache::PartialCacheFallback>,
}

impl Admitted {
    /// Report the final logical pool. Physical groups also cover private
    /// request and snapshot tails, which count toward bytes but not capacity.
    pub(super) fn publish_capacity(&self, host_bytes: u64) {
        let tokens = self.placement.pool_tokens;
        let pages = tokens.div_ceil(self.solved.pool_page_rows);
        cuteafd_bench::context::set_kv(tokens, self.placement.max_pool_tokens_no_onboard, pages,
            "FP4 compressed (CSA/HCA) + FP8 window", host_bytes);
    }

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

    /// Re-emits the mapped-only local host owner plan and `host_ledger` after a confirmed
    /// recoverable pre-ready `ENGRAM_PLACEMENT=auto` Spark refusal while preserving accepted
    /// GPU/expert/KV grants verbatim (`#1712 I2`, `#1713 I1`).
    pub(super) fn apply_engram_auto_local_fallback(&mut self, decline_reason: &str) -> Result<()> {
        let host_ledger = families::deepseek_v41::admission::apply_engram_auto_local_fallback(
            &mut self.host,
            &mut self.solved,
            decline_reason,
        )?;
        let ranks = self.placement.items.len();
        self.placement.items = (0..ranks)
            .map(|rank| {
                self.solved
                    .items(cuteafd_loader_placement::placement::planner::Location::coordinator(
                        rank as u8,
                    ))
            })
            .collect::<std::result::Result<_, _>>()?;
        self.host_ledger = host_ledger;
        Ok(())
    }

    /// Applies graceful live fallback after a pre-Spark coordinator setup failure or confirmed-clean
    /// Spark `remote-arena/kv` attach failure under `HOST_CACHE_PLACEMENT=auto`:
    /// disables the host tier cleanly (`Off`), clears the Spark KV grant, and retains the full
    /// host-off GPU prefix mark arenas already admitted into `self.solved`.
    pub(super) fn apply_host_cache_auto_fallback(&mut self, decline_reason: &str) -> Result<()> {
        let host_ledger = families::deepseek_v41::admission::apply_host_cache_auto_fallback(
            &mut self.host,
            &self.solved,
            decline_reason,
        )?;
        self.host_cache_decision = self.host.host_cache_decision.clone();
        self.spark_kv_grant = None;
        self.host_ledger = host_ledger;
        Ok(())
    }
}

/// Publishes the resolved `engram-placement` runtime setting into `ResolvedSettings` so `/v1/`
/// telemetry and benchmark cards always reflect the effective served Engram placement (both on
/// initial admission and after any live `auto -> local` fallback before readiness).
pub(super) fn publish_engram_placement(
    decision: &cuteafd_core::remote_arena::EngramPlacementDecision,
) {
    cuteafd_bench::context::set_resolved("engram-placement", decision.resolved.as_str());
}

/// Publishes the resolved `host-cache-placement` runtime setting into `ResolvedSettings` so `/v1/`
/// telemetry and benchmark cards always reflect the effective served HostCache placement.
pub(super) fn publish_host_cache_placement(
    decision: &cuteafd_core::remote_arena::HostCachePlacementDecision,
) {
    cuteafd_bench::context::set_resolved("host-cache-placement", decision.resolved.as_str());
}

pub(super) fn local_workspace(
    lib: &cuteafd_ffi::NativeLibrary,
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    args: &crate::cli::NativeServeArgs,
    rows: u32,
) -> Result<u64> {
    if args.rtx_expert_layers == LocalLayers::Count(0) {
        return Ok(0);
    }
    use crate::families::deepseek_v41::v41_experts::local::LocalExpertWave;
    let exl3 = crate::families::deepseek_v41::v41_experts::routed_package(lib.artifact_root(), catalog, 1)?;
    let prefill = crate::families::deepseek_v41::v41_experts::routed_programs(args, catalog)?;
    let lane = |rows: u32| match &exl3 {
        Some(package) => LocalExpertWave::exl3_device_bytes(package, rows, prefill),
        None => LocalExpertWave::device_bytes_for(lib, rows, catalog.nvfp4().is_some()),
    };
    // One local expert wave per prefill slot at the unit, one per decode lane
    // at decode width.
    let slots = super::AdmittedPrefill::resolve(args)?.waves;
    let decode_cap = if catalog.fitq2().is_some() { args.resolved_decode_rows() }
        else { super::decode_expert_capacity(args.resolved_decode_rows(), prefill.decode)? };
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

pub(super) enum SparkEngramCommitSelection {
    Policy,
    #[cfg(test)]
    Explicit(Option<cuteafd_core::remote_arena::RemoteArenaDecision>),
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
    weight_arenas: &[cuteafd_loader_placement::serving_capacity::WeightArenaLayout],
    startup: &[Demand],
    draft: Option<&families::deepseek_v41::DraftInventory>,
    preweight_context: &[u64],
) -> Result<Admitted> {
    #[cfg(not(test))]
    let host_memory = cuteafd_loader_io::formats::mapped_preload::host_memory_before_process()?;
    #[cfg(test)]
    let host_memory = (1u64 << 40, 1u64 << 40);
    // At startup admission time, always compute the real SparkRemoteArenaPlan against live
    // per-rank Spark capacities and routed-expert loads. `remote-arena/kv` is reserved FIRST
    // (Decision #163 A2) ONLY when `HOST_CACHE_PLACEMENT` resolves to `spark`; when it resolves
    // to `local` (including `auto -> local`), `0` bytes are deducted for `remote-arena/kv` on
    // Sparks so 100% of Spark leftover RAM remains available for `remote-arena/engram` (#568).
    // `SparkEngramCommitSelection::Policy` routes `ENGRAM_PLACEMENT=auto` through the ONE shared
    // loader policy (`admission::evaluate_spark_engram_candidate`, shared with `plan/layout/v41.rs`).
    #[cfg(not(test))]
    let check_rdma_route = |peers: &[std::net::SocketAddr]| {
        crate::shared::remote_arena_session::resolve_coordinator_rdma_selection(peers).map(|_| ())
    };
    #[cfg(test)]
    let check_rdma_route = |_peers: &[std::net::SocketAddr]| Ok(());
    resolve_with_owners_for_host_with_catalog_policy_and_rdma(
        args,
        memory,
        experts,
        Some(workspace).filter(|&bytes| bytes > 0).into_iter().collect(),
        deferred,
        minimum,
        owners,
        weight_arenas,
        startup,
        draft,
        preweight_context,
        host_memory,
        SparkEngramCommitSelection::Policy,
        None,
        check_rdma_route,
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn resolve_with_owners_with_catalog(
    args: &crate::cli::NativeServeArgs,
    memory: &[(usize, usize)],
    experts: Vec<ExpertCost>,
    workspace: Vec<u64>,
    deferred: &[u64],
    minimum: usize,
    owners: &[Demand],
    weight_arenas: &[cuteafd_loader_placement::serving_capacity::WeightArenaLayout],
    startup: &[Demand],
    draft: Option<&families::deepseek_v41::DraftInventory>,
    preweight_context: &[u64],
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
) -> Result<Admitted> {
    let host_memory = (1u64 << 40, 1u64 << 40);
    resolve_with_owners_for_host_with_catalog_policy(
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
        SparkEngramCommitSelection::Policy,
        Some(catalog),
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(super) fn resolve_with_owners_for_host_with_catalog(
    args: &crate::cli::NativeServeArgs,
    memory: &[(usize, usize)],
    experts: Vec<ExpertCost>,
    workspace: Vec<u64>,
    deferred: &[u64],
    minimum: usize,
    owners: &[Demand],
    weight_arenas: &[cuteafd_loader_placement::serving_capacity::WeightArenaLayout],
    startup: &[Demand],
    draft: Option<&families::deepseek_v41::DraftInventory>,
    preweight_context: &[u64],
    host_memory: (u64, u64),
    spark_engram_commit: Option<&cuteafd_core::remote_arena::RemoteArenaDecision>,
    preloaded_catalog: Option<&cuteafd_loader_placement::OfficialV41Catalog>,
) -> Result<Admitted> {
    resolve_with_owners_for_host_with_catalog_policy(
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
        SparkEngramCommitSelection::Explicit(spark_engram_commit.cloned()),
        preloaded_catalog,
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(super) fn resolve_with_owners_for_host_with_catalog_policy(
    args: &crate::cli::NativeServeArgs,
    memory: &[(usize, usize)],
    experts: Vec<ExpertCost>,
    workspace: Vec<u64>,
    deferred: &[u64],
    minimum: usize,
    owners: &[Demand],
    weight_arenas: &[cuteafd_loader_placement::serving_capacity::WeightArenaLayout],
    startup: &[Demand],
    draft: Option<&families::deepseek_v41::DraftInventory>,
    preweight_context: &[u64],
    host_memory: (u64, u64),
    spark_engram_commit_selection: SparkEngramCommitSelection,
    preloaded_catalog: Option<&cuteafd_loader_placement::OfficialV41Catalog>,
) -> Result<Admitted> {
    resolve_with_owners_for_host_with_catalog_policy_and_rdma(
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
        spark_engram_commit_selection,
        preloaded_catalog,
        |_| Ok(()),
    )
}

#[allow(clippy::too_many_arguments)]
fn resolve_with_owners_for_host_with_catalog_policy_and_rdma(
    args: &crate::cli::NativeServeArgs,
    memory: &[(usize, usize)],
    experts: Vec<ExpertCost>,
    workspace: Vec<u64>,
    deferred: &[u64],
    minimum: usize,
    owners: &[Demand],
    weight_arenas: &[cuteafd_loader_placement::serving_capacity::WeightArenaLayout],
    startup: &[Demand],
    draft: Option<&families::deepseek_v41::DraftInventory>,
    preweight_context: &[u64],
    host_memory: (u64, u64),
    spark_engram_commit_selection: SparkEngramCommitSelection,
    preloaded_catalog: Option<&cuteafd_loader_placement::OfficialV41Catalog>,
    check_rdma_route: impl FnOnce(&[std::net::SocketAddr]) -> Result<()>,
) -> Result<Admitted> {
    let mut rdma_once = Some(check_rdma_route);
    resolve_with_owners_for_host_with_catalog_and_preflight_sms(
        args,
        memory,
        experts,
        workspace,
        deferred,
        minimum,
        188,
        owners,
        weight_arenas,
        startup,
        draft,
        preweight_context,
        host_memory,
        spark_engram_commit_selection,
        preloaded_catalog,
        move |peers| match rdma_once.take() {
            Some(f) => f(peers),
            None => Ok(()),
        },
        |_| Ok(()),
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn resolve_with_owners_for_host_with_catalog_and_preflight<R: Clone>(
    args: &crate::cli::NativeServeArgs,
    memory: &[(usize, usize)],
    experts: Vec<ExpertCost>,
    workspace: Vec<u64>,
    deferred: &[u64],
    minimum: usize,
    owners: &[Demand],
    weight_arenas: &[cuteafd_loader_placement::serving_capacity::WeightArenaLayout],
    startup: &[Demand],
    draft: Option<&families::deepseek_v41::DraftInventory>,
    preweight_context: &[u64],
    host_memory: (u64, u64),
    spark_engram_commit_selection: SparkEngramCommitSelection,
    preloaded_catalog: Option<&cuteafd_loader_placement::OfficialV41Catalog>,
    resolve_rdma_route: impl FnMut(&[std::net::SocketAddr]) -> Result<R>,
    check_gpu_landing: impl FnMut(&R) -> Result<()>,
) -> Result<Admitted> {
    resolve_with_owners_for_host_with_catalog_and_preflight_sms(
        args,
        memory,
        experts,
        workspace,
        deferred,
        minimum,
        188,
        owners,
        weight_arenas,
        startup,
        draft,
        preweight_context,
        host_memory,
        spark_engram_commit_selection,
        preloaded_catalog,
        resolve_rdma_route,
        check_gpu_landing,
    )
}

#[allow(clippy::too_many_arguments)]
fn resolve_with_owners_for_host_with_catalog_and_preflight_sms<R: Clone>(
    args: &crate::cli::NativeServeArgs,
    memory: &[(usize, usize)],
    experts: Vec<ExpertCost>,
    workspace: Vec<u64>,
    deferred: &[u64],
    minimum: usize,
    sms: u32,
    owners: &[Demand],
    weight_arenas: &[cuteafd_loader_placement::serving_capacity::WeightArenaLayout],
    startup: &[Demand],
    draft: Option<&families::deepseek_v41::DraftInventory>,
    preweight_context: &[u64],
    host_memory: (u64, u64),
    spark_engram_commit_selection: SparkEngramCommitSelection,
    preloaded_catalog: Option<&cuteafd_loader_placement::OfficialV41Catalog>,
    resolve_rdma_route: impl FnMut(&[std::net::SocketAddr]) -> Result<R>,
    check_gpu_landing: impl FnMut(&R) -> Result<()>,
) -> Result<Admitted> {
    use families::deepseek_v41::admission::{
        self, live_budgets, production_request, Owner, ProductionInput,
    };
    use cuteafd_core::memory_layout::Category;
    use cuteafd_loader_placement::{placement::planner::Operation, placement::planner::PrefillShape};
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
    let maximum = cuteafd_loader_placement::serving_capacity::checkpoint_context_limit(&config)?
        .context("V4.1 checkpoint lacks context capability")?;
    ensure!(u64::from(args.max_context_tokens) <= maximum, "V4.1 context exceeds checkpoint capability");
    let serving_context = cuteafd_loader_placement::placement::planner::Context::resolve(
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
    let mut facts = cuteafd_loader_placement::placement::PoolFacts::new(serving_context, requested, 512);
    let pool_memory = cuteafd_loader_deepseek::serving_capacity::deepseek_v41_pool_memory(&config, &totals, args.tp2_attention)?;
    facts.memory = pool_memory.clone();
    facts.encoding_limit = Some(131_072u64.saturating_sub(tails) * 512);
    let pool = cuteafd_loader_placement::placement::prepare_pool(facts)?;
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
    use crate::families::deepseek_v41::{graph_policy::DecodeLayout, v41_backbone_cache::CachePlacement};
    let layout = DecodeLayout { ranks, lanes: args.resolved_decode_lanes(),
        dual: args.tp2_attention.then(CachePlacement::encoder_decoder) };
    let rows = args.resolved_decode_rows();
    let buckets = cuteafd_loader_placement::placement::graph_reserve::v41_buckets(
        args.decode_graph_buckets.into(), args.decode_graphs, rows).map_err(anyhow::Error::msg)?;
    let mut allowances = Vec::new();
    for gpu in 0..ranks {
        allowances.push(admission::graph_owner(gpu, layout.reserve(gpu, rows, args.decode_graphs, buckets)?));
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
    let spark_host_cache_explicit =
        host_cache_mode == cuteafd_core::remote_arena::HostCachePlacementMode::Spark;
    if spark_host_cache_explicit {
        ensure!(
            !args.peers.is_empty(),
            "HOST_CACHE_PLACEMENT=spark requires at least one Spark peer"
        );
        ensure!(
            args.prefix.host_cache_bytes.enabled() && args.resolved_prefix_entries() > 0,
            "HOST_CACHE_PLACEMENT=spark requires an enabled prefix host cache quota and nonzero prefix_cache_entries"
        );
    }
    let config = serde_json::from_slice(&std::fs::read(args.snapshot.join("config.json"))?)?;
    let limit = crate::shared::memory::budget::resident_weight_limit().0;
    let formats = cuteafd_core::spark_reply::requested();
    let peer_strings = args.peers.iter().map(ToString::to_string).collect::<Vec<_>>();
    let spark_parts =
        cuteafd_loader_placement::serving_capacity::spark_memory::runtime_parts(&peer_strings)?;
    let sparks: Vec<u64> = spark_parts
        .iter()
        .map(|&(available, carveout)| available.saturating_add(carveout))
        .collect();
    let engram_placement = args.engram_placement.into_mode();
    let owned_catalog;
    let catalog = match preloaded_catalog {
        Some(catalog) => catalog,
        None => {
            owned_catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(&args.snapshot, cuteafd_loader_deepseek::FAMILIES)?;
            &owned_catalog
        }
    };
    let swap_options = args.expert_swap_options()?;
    families::deepseek_v41::expert_cache::validate_v41_expert_swap(
        catalog,
        ranks,
        args.resolved_decode_lanes(),
        args.peers.len(),
        onboard,
        &swap_options,
    )?;
    let headers = catalog.tensors().iter().map(|tensor| &tensor.metadata).collect::<Vec<_>>();
    let fallback_view = if catalog.selected_view().is_none()
        && cuteafd_loader_io::formats::fitq2::detected(&config)
    {
        Some(cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(
            &args.snapshot,
            cuteafd_loader_placement::plan::checkpoint::CoreView::Original,
        )?)
    } else {
        None
    };
    let fitq2_manifest = catalog
        .selected_view()
        .or(fallback_view.as_ref())
        .and_then(|view| view.fitq2());
    let engram_row_bytes = admission::engram_row_bytes_for_checkpoint(&headers, fitq2_manifest)?;
    let (mut policy_commit, mut spark_engram_unavailable_reason) =
        match spark_engram_commit_selection {
            SparkEngramCommitSelection::Policy => admission::evaluate_spark_engram_candidate(
                engram_placement,
                engram_row_bytes,
                catalog.exl3().is_some(),
                args.peers.len(),
            ),
            #[cfg(test)]
            SparkEngramCommitSelection::Explicit(explicit) => (explicit, None),
        };
    let explicit_prefix = match args.prefix.host_cache_bytes {
        crate::shared::prefix::HostBudget::Auto => None,
        crate::shared::prefix::HostBudget::Bytes(bytes) => Some(bytes),
    };
    let prefix_enabled = args.prefix.host_cache_bytes.enabled() && args.resolved_prefix_entries() > 0;
    let host_chunk = crate::shared::prefix::PrefixArgs::host_chunk_bytes(super::prefix::layout(1, args.dspark));
    let preload_policy = args.mapped_scale_preload_gib.to_policy()?;
    if engram_placement == cuteafd_core::remote_arena::EngramPlacementMode::Spark {
        if let Some(preload_cap_bytes) = preload_policy.explicit_nonzero_cap_bytes() {
            return Err(admission::SparkEngramPreloadConflict { preload_cap_bytes }.into());
        }
    }
    // Verify single-endpoint coordinator RDMA routing BEFORE selecting Spark Remote Engram
    // (Review #2940 I1) and cache the resolved route ONCE so `ENGRAM_PLACEMENT` and
    // `HOST_CACHE_PLACEMENT=auto`/`spark` (plus `GpuLandingProbe`) share one discovery result.
    let rdma_fn = std::cell::RefCell::new(resolve_rdma_route);
    let gpu_landing_fn = std::cell::RefCell::new(check_gpu_landing);
    let cached_rdma_check: std::cell::RefCell<Option<std::result::Result<R, String>>> =
        std::cell::RefCell::new(None);
    let cached_gpu_landing_check: std::cell::RefCell<Option<std::result::Result<(), String>>> =
        std::cell::RefCell::new(None);
    let run_rdma_check = |peers: &[std::net::SocketAddr]| -> std::result::Result<R, String> {
        if let Some(res) = cached_rdma_check.borrow().as_ref() {
            return res.clone();
        }
        let res = (rdma_fn.borrow_mut())(peers).map_err(|err| format!("{err:#}"));
        *cached_rdma_check.borrow_mut() = Some(res.clone());
        res
    };
    let run_spark_host_cache_preflight =
        |peers: &[std::net::SocketAddr]| -> std::result::Result<(), String> {
            let rdma = run_rdma_check(peers)?;
            if let Some(res) = cached_gpu_landing_check.borrow().as_ref() {
                return res.clone();
            }
            let res = (gpu_landing_fn.borrow_mut())(&rdma).map_err(|err| format!("{err:#}"));
            *cached_gpu_landing_check.borrow_mut() = Some(res.clone());
            res
        };
    if policy_commit.is_some() && !args.peers.is_empty() && !args.engram_warm {
        if let Err(err_msg) = run_rdma_check(&args.peers) {
            policy_commit = None;
            spark_engram_unavailable_reason = Some(match engram_placement {
                cuteafd_core::remote_arena::EngramPlacementMode::Auto => {
                    format!("ENGRAM_PLACEMENT=auto stays local: {err_msg}")
                }
                cuteafd_core::remote_arena::EngramPlacementMode::Spark
                | cuteafd_core::remote_arena::EngramPlacementMode::Local => err_msg,
            });
        }
    }
    let spark_engram_commit = policy_commit.as_ref();

    let spark_vision_ranks = if args.vision_peers.is_some() {
        ensure!(
            cuteafd_api::openai::vision_input_enabled(),
            "VISION=off refuses encoder peers"
        );
        admission::map_vision_peers_to_spark_ranks(&peer_strings, args.vision_peers.as_deref())?
    } else {
        Vec::new()
    };
    let mut spark_vision_per_rank = vec![0u64; spark_parts.len()];
    if !spark_vision_ranks.is_empty() {
        let vision_bytes = admission::v41_spark_vision_bytes_from_catalog(catalog)?;
        for rank in spark_vision_ranks {
            spark_vision_per_rank[rank] = vision_bytes;
        }
    }

    let links = |onboard| admission::V41SparkLinks::for_placement(
        catalog, onboard, args.resolved_decode_lanes(), args.resolved_decode_rows());
    let spark_io_for_onboard = |onboard_layers: usize| -> Result<u64> {
        let spark_layers: Vec<usize> = spark_expert_layers(catalog, onboard_layers).collect();
        if spark_layers.is_empty() {
            Ok(0)
        } else {
            let geometry = catalog.routed_experts().geometry()?;
            Ok(spark_model_for_links(
                catalog,
                prefill.rows as u32,
                u8::try_from(prefill.waves)?,
                links(onboard_layers),
                args.peers.len(),
                Some(crate::families::deepseek_v41::v41_experts::routed_programs(args, catalog)?),
            )?
            .ring_bytes(geometry)? as u64)
        }
    };
    let compute_spark_leftovers = |onboard_layers: usize| -> Result<Vec<u64>> {
        if spark_parts.is_empty() {
            return Ok(Vec::new());
        }
        let spark_layers: Vec<usize> = spark_expert_layers(catalog, onboard_layers).collect();
        let spark_io_bytes = spark_io_for_onboard(onboard_layers)?;
        admission::v41_spark_leftover_bytes(
            &catalog,
            &spark_parts,
            &spark_layers,
            prefill.waves,
            spark_io_bytes,
            &spark_vision_per_rank,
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
    let expert_usage = args.expert_usage_enabled()?;
    let extra_host_bytes = host_embedding_bytes.saturating_add(
        admission::v41_expert_usage_host_bytes(&config, ranks, expert_usage)?,
    );
    let min_rtx_bytes = totals.iter().copied().min().unwrap_or(0);
    let prepare_host = |onboard_layers: usize, leftovers: &[u64],
                        mode: cuteafd_core::remote_arena::EngramPlacementMode,
                        commit: Option<&cuteafd_core::remote_arena::RemoteArenaDecision>,
                        unavailable_reason: Option<&str>,
                        local_prefix_enabled: bool,
                        extra_delta: u64|
     -> Result<admission::HostFacts> {
        admission::HostFacts::prepare_with_spark_plan_and_preflight(
            &config,
            &headers,
            fitq2_manifest,
            prefill,
            links(onboard_layers),
            ranks,
            min_rtx_bytes,
            args.peers.len(),
            context,
            args.concurrency as u64,
            args.dspark,
            explicit_prefix,
            local_prefix_enabled,
            host_chunk,
            host_memory,
            preload_policy,
            None,
            extra_host_bytes.saturating_add(extra_delta),
            host_cache_mode,
            mode,
            args.engram_warm,
            (!leftovers.is_empty()).then_some(leftovers),
            commit,
            unavailable_reason,
            || run_spark_host_cache_preflight(&args.peers),
        )
    };
    let mut blas = families::deepseek_v41::owners::blas_owners(
        ranks,
        crate::shared::target_head::TargetHead::configured().blas_head(
            !crate::families::deepseek_v41::v41_tensors::head_mode(catalog).target(),
        ),
        draft.is_some(),
    )?;
    if local_vision_owner(cuteafd_api::openai::vision_input_enabled(), args.vision_peers.is_some()) {
        use cuteafd_loader_placement::{placement::planner::Activation, placement::planner::Lifetime, placement::planner::Location, placement::planner::serving::BlasOwners};
        blas.push(BlasOwners {
            name: "V4.1 local vision".into(),
            process: "coordinator".into(),
            thread: "v41/blas/media".into(),
            location: Location::coordinator(args.vision_gpu),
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
        .filter(|budget| budget.locations.contains(&cuteafd_loader_placement::placement::planner::Location::HOST)),
    );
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
    let base_prefix_slots = super::prefix::Arenas::slots_for(args) as u64;
    let dmabuf_pad_for_spark = || -> Result<u64> {
        // Any single GPU can own up to all 4 compressed sources depending on `CachePlacement`
        // (TP1 owns all 4; TP2 `encoder_decoder()` places `[0, 0, 0, 1]` = 3 on GPU0). Derive the
        // exact worst-case per-GPU pad across all page residues directly from `BackboneCache` /
        // `SourceCache`'s real `dmabuf_overalloc_bytes` plane helpers.
        Ok(u64::try_from(
            crate::families::deepseek_v41::v41_backbone_cache::BackboneCache::max_dmabuf_pad_per_gpu()?,
        )?)
    };
    let swap_view = if swap_options.boundary.is_enabled() {
        Some(
            catalog
                .selected_view()
                .or(fallback_view.as_ref())
                .context("V4.1 EXPERT_SWAP_BOUNDARY requires a FITQ 2.0 CheckpointView")?,
        )
    } else {
        None
    };
    let swap_workspaces = if swap_options.boundary.is_enabled() {
        let manifest_path =
            families::deepseek_v41::owners::native_manifest_path(&args.native_lib, "PROGRAMS.json")?;
        let launch_prefill =
            crate::families::deepseek_v41::v41_experts::launch_prefill(args, catalog, args.fitq_prefill)?;
        let decode_plan = v41_core_matrix::fitq_decode();
        let decode_rows_u64 = u64::from(args.resolved_decode_rows());
        let decode_lanes = args.resolved_decode_lanes();
        let prefill_admitted = super::AdmittedPrefill::resolve(args)?;
        let reserve_rows = prefill_admitted.reserve_rows() as u64;
        let slots = usize::try_from(prefill.waves)?;
        let zero_ws = families::deepseek_v41::expert_cache::v41_fitq2_partial_workspace_requests_for_gpus(
            catalog,
            &manifest_path,
            prefill.rows,
            reserve_rows,
            slots,
            decode_rows_u64,
            decode_lanes,
            0,
            ranks,
            sms,
            launch_prefill,
            &decode_plan,
        )?;
        let pos_ws = families::deepseek_v41::expert_cache::v41_fitq2_partial_workspace_requests_for_gpus(
            catalog,
            &manifest_path,
            prefill.rows,
            reserve_rows,
            slots,
            decode_rows_u64,
            decode_lanes,
            1,
            ranks,
            sms,
            launch_prefill,
            &decode_plan,
        )?;
        Some((zero_ws, pos_ws, decode_rows_u64))
    } else {
        None
    };
    let zero_partial_floor =
        if catalog.fitq2().is_some() && ranks == 2 && swap_options.boundary.is_enabled() {
            let view = swap_view.context("missing V4.1 FITQ 2.0 CheckpointView for partial floor")?;
            let (zero_ws, _, decode_rows_u64) = swap_workspaces.as_ref().expect("swap workspaces");
            families::deepseek_v41::expert_cache::v41_tp2_zero_partial_floor_contract(
                view,
                usize::try_from(*decode_rows_u64)?,
                args.peers.len(),
                &zero_ws.1,
                zero_ws.2,
                &swap_options,
            )?
            .map(|(contract, _)| contract)
        } else {
            None
        };
    if catalog.fitq2().is_some()
        && ranks == 2
        && swap_options.boundary.is_enabled()
        && matches!(onboard, Onboard::Layers(0))
        && zero_partial_floor.is_none()
    {
        anyhow::bail!(
            "V4.1 FITQ TP2 FFN execution with RTX_EXPERT_LAYERS=0 and EXPERT_SWAP_BOUNDARY={} \
             cannot fit even a single partial expert within the configured partial cache budget",
            swap_options.boundary
        );
    }
    let effective_minimum = if catalog.fitq2().is_some()
        && ranks == 2
        && swap_options.boundary.is_enabled()
        && zero_partial_floor.is_none()
        && onboard == Onboard::Auto
    {
        minimum.max(1)
    } else {
        minimum
    };
    let solve_for = |host: &admission::HostFacts,
                     dmabuf_pad: u64,
                     pool_override: Option<cuteafd_loader_placement::placement::PoolPolicy>,
                     onboard_minimum_override: Option<usize>,
                     onboard_override: Option<Vec<usize>>,
                     request_override: Option<cuteafd_loader_placement::placement::planner::Request>,
                     partial_contract: Option<&families::deepseek_v41::expert_cache::V41PartialCacheContract>,
                     use_zero_floor: bool|
     -> Result<admission::AdmittedV41> {
        let mut owners_vec = retained.clone();
        let mut startup_vec = startup_owners.clone();
        let mut draft_opt = draft.cloned();
        let target_prefix_slots =
            super::prefix::Arenas::slots_for_decision(args, &host.host_cache_decision) as u64;
        admission::upgrade_prefix_mark_owners(
            &mut owners_vec,
            &mut startup_vec,
            draft_opt.as_mut(),
            ranks,
            base_prefix_slots,
            target_prefix_slots,
        )?;
        if dmabuf_pad > 0 {
            for gpu in 0..ranks {
                owners_vec.push(Owner::charged(
                    gpu as u8,
                    Category::Transport,
                    admission::KV_PLANE_ALIGNMENT,
                    dmabuf_pad,
                ));
            }
        }
        if host_embedding_bytes > 0 {
            owners_vec.push(
                Owner::host(Category::Embedding, "embedding", host_embedding_bytes)
                    .at(cuteafd_loader_placement::placement::planner::Location::PINNED),
            );
        }
        owners_vec.extend(host.owners.clone());
        let mut allowances_vec = allowances.clone();
        allowances_vec.extend(host.estimates.clone());
        let lanes = u64::from(args.resolved_decode_lanes());
        let input = ProductionInput {
            blas: blas.clone(),
            expert_usage,
            config: &config,
            gpus: ranks,
            context,
            pool: pool_override.unwrap_or_else(|| pool.clone()),
            prefill,
            concurrency: args.concurrency as u64,
            retained_turns: args.resolved_prefix_entries() as u64,
            replicated: args.tp2_attention,
            spark_ranks: args.peers.len(),
            onboard_minimum: onboard_minimum_override.unwrap_or(effective_minimum),
            onboard_counts: onboard_override,
            experts: experts.clone(),
            workspace: workspace.clone(),
            owners: owners_vec,
            weight_arenas: weight_arenas.to_vec(),
            startup: startup_vec,
            allowances: allowances_vec,
            streams: Some(families::deepseek_v41::streams::ServingStreams {
                gpus: ranks, decode_lanes: lanes, prefill_slots: prefill.waves, sparks: !args.peers.is_empty(),
                draft_lanes: if draft_opt.is_some() { lanes.min(args.concurrency as u64) } else { 0 },
                draft_pair: args.tp2_dspark_experts, dual_attention: args.tp2_attention, projections: projections(args),
                vision: local_vision_owner(cuteafd_api::openai::vision_input_enabled(), args.vision_peers.is_some()).then_some(usize::from(args.vision_gpu)),
                host_cache: host.prefix_bytes > 0, expert_usage,
            }),
            draft: draft_opt,
            encoders: Vec::new(),
            media_cache_bytes: 0,
            resident_weight_limit: limit,
            spark_reply_formats: formats,
            operation: Operation::Serving,
            budgets: budgets.clone(),
        };
        let mut prepared = input.prepare()?;
        if let Some(contract) = partial_contract {
            prepared = prepared.with_partial_expert_cache(contract.clone());
        } else if use_zero_floor && zero_partial_floor.is_some() {
            prepared = prepared.with_zero_partial_floor(zero_partial_floor.clone());
        }
        Ok(prepared.admit(request_override.unwrap_or_else(|| request.clone()))?)
    };

    // Probe-then-refine (matching `plan/layout/v41.rs`):
    // - Under `Onboard::Auto` with Spark peers, solve RTX onboarding once under Local host facts,
    //   then compute exact per-rank Spark leftovers for the solved `spark_layers`, evaluate final
    //   RemoteArena `HostFacts` (which may promote `HOST_CACHE_PLACEMENT=auto` and/or
    //   `ENGRAM_PLACEMENT=auto` to Spark), bind exact `dmabuf KV plane alignment` pad only when
    //   Spark HostCache is active, and re-solve (with a single convergence pass if toggling
    //   dmabuf pad or local pinned HostCache crosses an onboarding cliff).
    // - Under fixed `Onboard::Layers(count)` (or 0 Sparks / fixed full onboarding), the Spark
    //   layer split is known up front, so compute leftovers, resolve HostFacts, bind dmabuf pad,
    //   and solve directly.
    let (pass1_leftovers, pass1_host, pass1_dmabuf_pad, pass1_admitted) =
        if onboard == Onboard::Auto && !spark_parts.is_empty() && effective_minimum < experts.len() {
            let probe_host = admission::HostFacts::prepare_onboarding_probe(
                &config,
                &headers,
                fitq2_manifest,
                prefill,
                links(0),
                ranks,
                args.peers.len(),
                context,
                args.concurrency as u64,
                args.dspark,
                explicit_prefix,
                prefix_enabled,
                host_chunk,
                host_memory,
                preload_policy,
                None,
                extra_host_bytes,
                host_cache_mode,
                engram_placement,
            )?;
            let probe_dmabuf_pad = if spark_host_cache_explicit {
                dmabuf_pad_for_spark()?
            } else {
                0
            };
            let probe_admitted = solve_for(&probe_host, probe_dmabuf_pad, None, None, None, None, None, true)?;
            let mut solved_onboard = probe_admitted.placement.onboard_layers;
            let mut refined_leftovers = compute_spark_leftovers(solved_onboard)?;
            let mut refined_host = prepare_host(solved_onboard,
                &refined_leftovers,
                engram_placement,
                spark_engram_commit,
                spark_engram_unavailable_reason.as_deref(),
                prefix_enabled,
                0,
            )?;
            let mut refined_dmabuf_pad = if refined_host.spark_host_cache_active {
                dmabuf_pad_for_spark()?
            } else {
                0
            };
            let mut refined_admitted = solve_for(&refined_host, refined_dmabuf_pad, None, None, None, None, None, true)?;
            if refined_admitted.placement.onboard_layers != solved_onboard {
                solved_onboard = refined_admitted.placement.onboard_layers;
                refined_leftovers = compute_spark_leftovers(solved_onboard)?;
                refined_host = prepare_host(solved_onboard,
                    &refined_leftovers,
                    engram_placement,
                    spark_engram_commit,
                    spark_engram_unavailable_reason.as_deref(),
                    prefix_enabled,
                    0,
                )?;
                refined_dmabuf_pad = if refined_host.spark_host_cache_active {
                    dmabuf_pad_for_spark()?
                } else {
                    0
                };
                refined_admitted = solve_for(&refined_host, refined_dmabuf_pad, None, None, None, None, None, true)?;
                ensure!(
                    refined_admitted.placement.onboard_layers == solved_onboard,
                    "V4.1 Spark leftover re-solve changed onboarding count ({solved_onboard} -> {})",
                    refined_admitted.placement.onboard_layers
                );
            }
            (
                refined_leftovers,
                refined_host,
                refined_dmabuf_pad,
                refined_admitted,
            )
        } else {
            let initial_onboard = match onboard {
                Onboard::Layers(count) => count,
                Onboard::Auto => effective_minimum,
            };
            let leftovers = compute_spark_leftovers(initial_onboard)?;
            let host = prepare_host(initial_onboard,
                &leftovers,
                engram_placement,
                spark_engram_commit,
                spark_engram_unavailable_reason.as_deref(),
                prefix_enabled,
                0,
            )?;
            let dmabuf_pad = if host.spark_host_cache_active {
                dmabuf_pad_for_spark()?
            } else {
                0
            };
            let admitted = solve_for(&host, dmabuf_pad, None, None, None, None, None, true)?;
            (leftovers, host, dmabuf_pad, admitted)
        };
    let (spark_leftover_bytes, host, dmabuf_pad_bytes, admitted, partial_expert_cache, partial_cache_fallback) =
        if swap_options.boundary.is_enabled() {
            let view = swap_view.context("V4.1 EXPERT_SWAP_BOUNDARY requires a FITQ 2.0 CheckpointView")?;
            let (zero_ws, pos_ws, decode_rows_u64) = swap_workspaces.expect("swap workspaces");
            let swap_ctx = families::deepseek_v41::expert_cache::V41ExpertSwapContext {
                catalog,
                view,
                gpus: ranks,
                spark_ranks: args.peers.len(),
                decode_rows: usize::try_from(decode_rows_u64)?,
                prefill_rows: usize::try_from(prefill.rows)?,
                onboard,
                onboard_minimum: effective_minimum,
                resident_weight_limit: limit,
                swap: &swap_options,
                zero_pinned_workspace: zero_ws,
                positive_pinned_workspace: pos_ws,
                spark_capacity_parts: &spark_parts,
                prefill_waves: prefill.waves,
                spark_io_for_onboard: &spark_io_for_onboard,
                spark_vision_per_rank: &spark_vision_per_rank,
            };
            let outcome = families::deepseek_v41::expert_cache::admit_v41_with_expert_swap_with_off_fallback(
                &swap_ctx,
                pass1_admitted,
                pass1_host,
                pass1_leftovers,
                |pinned_p, leftovers, extra_delta| {
                    prepare_host(
                        pinned_p,
                        leftovers,
                        engram_placement,
                        spark_engram_commit,
                        spark_engram_unavailable_reason.as_deref(),
                        prefix_enabled,
                        extra_delta,
                    )
                },
                |host, locked_pool_tokens, pinned_p, contract| {
                    let mut locked_facts = cuteafd_loader_placement::placement::PoolFacts::new(
                        serving_context,
                        Some(locked_pool_tokens),
                        512,
                    );
                    locked_facts.memory = pool_memory.clone();
                    locked_facts.target = Some(locked_pool_tokens);
                    locked_facts.encoding_limit = Some(131_072u64.saturating_sub(tails) * 512);
                    let locked_pool = cuteafd_loader_placement::placement::prepare_pool(locked_facts)?;
                    let locked_req = production_request(
                        serving_context,
                        Some(locked_pool_tokens),
                        Onboard::Layers(pinned_p),
                        prefill,
                        Operation::Serving,
                        limit,
                        formats,
                    );
                    let dmabuf_pad = if host.spark_host_cache_active {
                        dmabuf_pad_for_spark()?
                    } else {
                        0
                    };
                    solve_for(
                        host,
                        dmabuf_pad,
                        Some(locked_pool),
                        None,
                        Some(vec![pinned_p]),
                        Some(locked_req),
                        Some(contract),
                        false,
                    )
                },
                || {
                    let counts_min1: Vec<usize> = (1..=experts.len()).collect();
                    let off_probe_host = admission::HostFacts::prepare_onboarding_probe(
                        &config,
                        &headers,
                        fitq2_manifest,
                        prefill,
                        links(0),
                        ranks,
                        args.peers.len(),
                        context,
                        args.concurrency as u64,
                        args.dspark,
                        explicit_prefix,
                        prefix_enabled,
                        host_chunk,
                        host_memory,
                        preload_policy,
                        None,
                        extra_host_bytes,
                        host_cache_mode,
                        engram_placement,
                    )?;
                    let off_probe_dmabuf_pad = if spark_host_cache_explicit {
                        dmabuf_pad_for_spark()?
                    } else {
                        0
                    };
                    let off_probe = solve_for(
                        &off_probe_host,
                        off_probe_dmabuf_pad,
                        None,
                        Some(1),
                        Some(counts_min1.clone()),
                        None,
                        None,
                        false,
                    )?;
                    let mut off_onboard = off_probe.placement.onboard_layers;
                    let mut off_leftovers = compute_spark_leftovers(off_onboard)?;
                    let mut off_host = prepare_host(
                        off_onboard,
                        &off_leftovers,
                        engram_placement,
                        spark_engram_commit,
                        spark_engram_unavailable_reason.as_deref(),
                        prefix_enabled,
                        0,
                    )?;
                    let mut off_dmabuf_pad = if off_host.spark_host_cache_active {
                        dmabuf_pad_for_spark()?
                    } else {
                        0
                    };
                    let mut off_admitted = solve_for(
                        &off_host,
                        off_dmabuf_pad,
                        None,
                        Some(1),
                        Some(counts_min1.clone()),
                        None,
                        None,
                        false,
                    )?;
                    if off_admitted.placement.onboard_layers != off_onboard {
                        off_onboard = off_admitted.placement.onboard_layers;
                        off_leftovers = compute_spark_leftovers(off_onboard)?;
                        off_host = prepare_host(
                            off_onboard,
                            &off_leftovers,
                            engram_placement,
                            spark_engram_commit,
                            spark_engram_unavailable_reason.as_deref(),
                            prefix_enabled,
                            0,
                        )?;
                        off_dmabuf_pad = if off_host.spark_host_cache_active {
                            dmabuf_pad_for_spark()?
                        } else {
                            0
                        };
                        off_admitted = solve_for(
                            &off_host,
                            off_dmabuf_pad,
                            None,
                            Some(1),
                            Some(counts_min1),
                            None,
                            None,
                            false,
                        )?;
                        ensure!(
                            off_admitted.placement.onboard_layers == off_onboard,
                            "V4.1 Spark leftover re-solve changed onboarding count ({off_onboard} -> {})",
                            off_admitted.placement.onboard_layers
                        );
                    }
                    Ok((off_admitted, off_host, off_leftovers))
                },
            )?;
            let dmabuf_pad = if outcome.host.spark_host_cache_active {
                dmabuf_pad_for_spark()?
            } else {
                0
            };
            if let Some(note) = cuteafd_loader_placement::placement::expert_cache::partial_cache_note(
                outcome.partial_expert_cache.as_ref(),
                swap_options.boundary,
                outcome.partial_cache_fallback.as_ref(),
                outcome.admitted.placement.pool_tokens,
                outcome.admitted.placement.onboard_layers,
            ) {
                if outcome.partial_cache_fallback.is_some() {
                    tracing::warn!("{note}");
                } else {
                    tracing::info!("{note}");
                }
            }
            (
                outcome.spark_leftovers,
                outcome.host,
                dmabuf_pad,
                outcome.admitted,
                outcome.partial_expert_cache,
                outcome.partial_cache_fallback,
            )
        } else {
            (
                pass1_leftovers,
                pass1_host,
                pass1_dmabuf_pad,
                pass1_admitted,
                None,
                None,
            )
        };
    families::deepseek_v41::expert_cache::require_v41_tp2_local_or_partial(
        catalog.fitq2().is_some(),
        ranks,
        onboard,
        admitted.placement.onboard_layers,
        partial_expert_cache.is_some(),
        swap_options.boundary,
        partial_cache_fallback.as_ref(),
    )?;
    host.log_host_cache_decision(args.peers.len());
    let dmabuf_kv_pad_bytes = vec![usize::try_from(dmabuf_pad_bytes)?; ranks];
    let host_cache_decision = host.host_cache_decision.clone();
    let spark_kv_grant = match host_cache_decision.resolved {
        cuteafd_core::remote_arena::ResolvedHostCachePlacement::Local
        | cuteafd_core::remote_arena::ResolvedHostCachePlacement::Off => {
            if let Some(spark_plan) = &host.spark_remote_arena_plan {
                ensure!(
                    spark_plan.kv.per_rank_grant.is_none()
                        && spark_plan.kv.granted_cluster_bytes == 0,
                    "local HostCache resolution must not reserve Spark remote-arena/kv bytes"
                );
            }
            None
        }
        cuteafd_core::remote_arena::ResolvedHostCachePlacement::Spark => {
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
            Some(grant)
        }
    };
    if let Some(spark_plan) = &host.spark_remote_arena_plan {
        tracing::info!(
            spark_leftover_bytes = ?spark_leftover_bytes,
            kv_requested_bytes = spark_plan.kv.requested_cluster_bytes,
            kv_granted_bytes = spark_plan.kv.granted_cluster_bytes,
            local_host_cache_bytes = host.prefix_bytes,
            host_cache_resolved = %host_cache_decision.resolved,
            host_cache_reason = %host_cache_decision.reason,
            engram_granted = spark_plan.engram_granted(),
            engram_resolved = %host.engram_decision.resolved,
            engram_reason = %host.engram_decision.reason,
            "V4.1 Spark RemoteArena admission planned"
        );
    }
    cuteafd_loader_placement::placement::reserve::log_plan(&admitted.solved, "deepseek_v41");
    let host_ledger = admitted.host_ledger(host.prefix_bytes)?;
    let placement = admitted.placement;
    cuteafd_bench::context::ResolvedSettings::placement(&placement).publish();
    publish_host_cache_placement(&host_cache_decision);
    publish_engram_placement(&host.engram_decision);
    let groups = usize::try_from(placement.pool_tokens.div_ceil(512) + tails)?;
    let exact = cuteafd_loader_deepseek::serving_capacity::deepseek_v41_cache_bytes(
        &config,
        ranks,
        args.concurrency as u64,
        groups as u64,
        args.tp2_attention,
    )?;
    let requests = cuteafd_loader_deepseek::serving_capacity::deepseek_v41_cache_requests(
        ranks, args.concurrency as u64, args.tp2_attention);
    for (gpu, (requests, &bytes)) in requests.iter().zip(&exact).enumerate() {
        let charged = placement.items[gpu].iter().filter(|i| i.category == Category::Kv).map(|i| i.bytes).sum::<u64>();
        let planned = requests.iter().try_fold(0u64, |sum, request| Ok::<_, planner::Refusal>(sum + request.planned(groups as u64)?))?;
        ensure!(charged == planned && requests.iter().map(|r| r.count * r.at(groups as u64)).sum::<u64>() == bytes,
            "shared V4.1 cache demand differs from allocator");
    }
    cuteafd_bench::context::set_resolved("kv-pool-size", &(groups * (5 * 256 * 356)).to_string());
    let prefix_mark_slots = super::prefix::Arenas::slots_for_decision(args, &host_cache_decision);
    Ok(Admitted {
        served_context: u32::try_from(admitted.solved.served_context())?,
        expert_usage: admitted.expert_usage,
        host, host_ledger,
        host_cache_decision,
        prefix_mark_slots,
        spark_kv_grant,
        spark_leftover_bytes,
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
        partial_expert_cache,
        partial_cache_fallback,
    })
}

/// The served layout and the checkpoints it reads; `engram_source` only where the tables come from a second one.
pub(super) fn provenance_layout(args: &crate::cli::NativeServeArgs, catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    ranks: usize) -> serde_json::Value {
    let mut layout = serde_json::json!({"snapshot": args.snapshot, "ranks": ranks, "concurrency": args.concurrency,
        "context": args.max_context_tokens, "prefill_rows": args.prefill_batch_tokens,
        "attention": format!("{:?}", args.tp2_attention), "dspark": args.dspark,
        "spark_world": args.peers.len()});
    if let Some(source) = super::engram_source(catalog) { layout["engram_source"] = source.label().into(); }
    layout
}

/// Publish identity only after measured-pool adoption has finalized owners.
pub(super) fn publish_provenance(args: &crate::cli::NativeServeArgs, catalog: &cuteafd_loader_placement::OfficialV41Catalog,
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
    cuteafd_loader_placement::placement::reserve::log_plan(&admitted.solved, "deepseek_v41");
    cuteafd_ffi::memory_ledger::fault::set_inputs(serde_json::json!({
        "memory_reconciliation_provenance": {
            "schema_version": 1, "family": "deepseek_v41",
            "source_commit": cuteafd_core::build_identity().commit(), "source_dirty": cuteafd_core::build_identity().dirty(),
            "toolchain": crate::shared::BUILD_TOOLCHAIN, "native_sha256": hash(&args.native_lib)?,
            "programs_sha256": programs_hash, "programs_hash_method": "sha256 canonical serde_json manifest",
            "layout": provenance_layout(args, catalog, inventory.gpus.len()),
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
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    rows: u32,
    ranks: usize,
) -> Result<Vec<ExpertCost>> {
    // EXL3 and FITQ size from checkpoint payloads without a native staging slab.
    let stored = if catalog.exl3().is_some() || catalog.fitq2().is_some() { 0 } else {
        let info = match (ranks, catalog.nvfp4().is_some()) {
            (1, false) => lib.v41_local_expert_info(rows)?,
            (1, true) => lib.v41_nvfp4_local_expert_info(rows)?,
            (2, false) => lib.v41_tp2_expert_info(1)?,
            (2, true) => lib.v41_nvfp4_tp2_expert_info(1)?,
            _ => anyhow::bail!("invalid V4.1 expert owners"),
        };
        info.kernel_intermediate as u64
    };
    families::deepseek_v41::expert_costs(catalog, ranks, stored)
}

/// The residual bar the memory campaign holds a plan to: a named-owner ledger
/// within this of the device at Ready needs no further attribution.
const RUNTIME_BASE_RESIDUAL_BAR: u64 = 50 << 20;

/// Compare the admitted pre-weight sample (including selected modules) with
/// the device at Ready. Verification only: the pool already exists, so a
/// residual reports later runtime growth without changing placement.
pub(super) fn log_runtime_base(lib: &cuteafd_ffi::NativeLibrary, admitted: &Admitted) -> Result<()> {
    use cuteafd_loader_deepseek::placement::families::deepseek_v41::admission::{runtime_base_check, runtime_base_components};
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

pub(super) mod backing;
use crate::shared::prefix::cuda_copy::{StagedChunks, StagedCopyStreams};
use crate::families::deepseek_v41::v41_backbone_cache::{SnapshotStreams, StagedSnapshots};

#[derive(Default)]
pub(super) struct StagedPrefix<'a> {
    pub snapshots: Option<StagedSnapshots<'a>>,
    pub copies: Option<StagedCopyStreams<'a>>,
    pub slabs: Option<StagedChunks>,
}

impl<'a> StagedPrefix<'a> {
    fn open(lib: &'a cuteafd_ffi::NativeLibrary, gpus: usize, remote: bool,
        slabs: Option<StagedChunks>) -> Result<Self> {
        let mut staged = Self { slabs, ..Self::default() };
        if gpus == 2 && !remote {
            staged.snapshots = Some(SnapshotStreams::stage(lib)?);
            if staged.slabs.is_some() {
                staged.copies = Some(StagedCopyStreams::new(lib, &[0, 1])?);
            }
        }
        Ok(staged)
    }

    fn absorb_forecast(&self, allowances: &mut Vec<planner::Allowance>) {
        if self.snapshots.is_some() {
            use families::deepseek_v41::streams::{LATE_STREAM_SLABS, REPLICA_BANK_SLABS, REPLICA_PASS_SLABS};
            allowances.retain(|a| !a.source.starts_with(LATE_STREAM_SLABS)
                || a.source.starts_with(REPLICA_BANK_SLABS) || a.source.starts_with(REPLICA_PASS_SLABS));
        }
    }
}

#[test]
fn staged_prefix_streams_cover_only_the_local_dual_rank_measurement() -> Result<()> {
    use families::deepseek_v41::streams::{ServingStreams, Solved, LATE_STREAM_SLABS};
    let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
    let lib = std::sync::Arc::new(fixture.load()?);
    for id in [0, 1] { fixture.configure_memory(&lib, id, 1 << 20)?; }
    let recipe = ServingStreams { gpus: 2, decode_lanes: 2, prefill_slots: 1, sparks: false,
        draft_lanes: 2, draft_pair: true, dual_attention: false, projections: Default::default(), vision: Some(0), host_cache: true, expert_usage: true };
    let mut forecast: Vec<_> = recipe.allowances(Solved::new(40, 40, None))?.into_iter()
        .map(|a| planner::Allowance { location: a.location, source: a.source, bytes: a.bytes,
            lifetime: a.lifetime, assumed: false }).collect();
    let cold = forecast.clone();
    for unstaged in [StagedPrefix::default(), StagedPrefix::open(&lib, 1, false, None)?,
        StagedPrefix::open(&lib, 2, true, None)?] {
        unstaged.absorb_forecast(&mut forecast);
        assert_eq!(forecast, cold);
        assert!(unstaged.snapshots.is_none() && unstaged.copies.is_none());
    }
    lib.cuda_set_device(1)?;
    let disabled = StagedPrefix::open(&lib, 2, false, None)?;
    assert!(disabled.snapshots.is_some() && disabled.copies.is_none());
    drop(disabled);
    assert_eq!(lib.cuda_get_device()?, 1);
    let slabs = StagedChunks::new(lib.clone(), &[0, 1])?;
    let staged = StagedPrefix::open(&lib, 2, false, Some(slabs))?;
    assert!(staged.snapshots.is_some() && staged.copies.is_some());
    assert_eq!(forecast, cold);
    staged.absorb_forecast(&mut forecast);
    assert!(forecast.len() < cold.len());
    assert!(!forecast.iter().any(|a| a.source.starts_with(LATE_STREAM_SLABS)));
    assert!(forecast.iter().all(|a| cold.contains(a)));

    use families::deepseek_v41::streams::{REPLICA_BANK_SLABS, REPLICA_PASS_SLABS};
    let dual = ServingStreams { dual_attention: true, draft_lanes: 0, draft_pair: false, ..recipe };
    let mut replicas: Vec<_> = dual.allowances(Solved::new(40, 40, None))?.into_iter()
        .map(|a| planner::Allowance { location: a.location, source: a.source, bytes: a.bytes,
            lifetime: a.lifetime, assumed: false }).collect();
    let late = |owners: &[planner::Allowance], group: &str| [0, 1].map(|gpu| owners.iter()
        .filter(|a| a.location == planner::Location::coordinator(gpu) && a.source.starts_with(group))
        .map(|a| a.bytes >> 20).sum::<u64>());
    // 90/85 before staging, 95/87 with prefix, 116/110 with the bank, 179/179 at Ready.
    assert_eq!(late(&replicas, LATE_STREAM_SLABS), [44, 48]);
    staged.absorb_forecast(&mut replicas);
    assert_eq!(late(&replicas, REPLICA_BANK_SLABS), [10, 12]);
    assert_eq!(late(&replicas, REPLICA_PASS_SLABS), [32, 34]);
    assert_eq!(late(&replicas, LATE_STREAM_SLABS), [42, 46]);
    drop(staged);
    assert_eq!(lib.cuda_get_device()?, 1);
    let events = fixture.events()?;
    assert_eq!(events.matches('V').count(), events.matches('T').count());
    assert_eq!(fixture.stream_events(&lib)?.len(), events.matches('V').count());
    Ok(())
}

fn stage_prefix(lib: &std::sync::Arc<cuteafd_ffi::NativeLibrary>, args: &crate::cli::NativeServeArgs,
    admitted: &mut Admitted, draft: bool) -> Result<Option<StagedChunks>> {
    let prefix = &args.prefix;
    let bytes = admitted.host.prefix_bytes;
    if admitted.spark_host_cache_active() || bytes == 0 || !prefix.host_cache_bytes.enabled()
        || prefix.prefix_cache_entries == 0 { return Ok(None); }
    // The chunk size is independent of the final pool page count. The
    // scheduler verifies that geometry before consuming these same slabs.
    let layout = super::prefix::layout(admitted.pages[0], draft);
    let chunk = crate::shared::prefix::PrefixArgs::host_chunk_bytes(layout).min(bytes);
    ensure!(chunk > 0, "empty V4.1 host chunk");
    let count = usize::try_from(bytes / chunk)?;
    let devices = (0..admitted.placement.items.len() as i32).collect::<Vec<_>>();
    let mut slabs = StagedChunks::new(lib.clone(), &devices)?;
    slabs.retain_compatible(usize::try_from(chunk)?, count)?;
    let (_, costs) = slabs.fill(count)?.pop().context("missing V4.1 host mapping measurement")?;
    families::deepseek_v41::admission::adopt_prefix_mapping(&mut admitted.solved.facts, slabs.bytes(), &costs)?;
    slabs.seal(&costs)?;
    Ok(Some(slabs))
}

/// Adopt the pre-pool device measurement into the admitted plan (#1634).
///
/// Called once, after the last loading owner and before the KV pool exists:
/// the device's occupancy at that point is exactly the plan's owners plus
/// what the plan cannot name — the driver's 2 MiB backing beyond each live
/// request, and any remaining device state. The measurement is charged as
/// named occupancy and the pool is re-fitted to what the budgets still hold,
/// so a budget-bound boot loses KV instead of discovering the bytes at Ready.
pub(super) fn adopt_measured_pool<'a>(
    lib: &'a std::sync::Arc<cuteafd_ffi::NativeLibrary>,
    args: &crate::cli::NativeServeArgs,
    admitted: &mut Admitted,
    draft: bool,
    bootstrap: SparkBootstrap,
) -> Result<(u32, StagedPrefix<'a>)> {
    use cuteafd_ffi::memory_ledger::{Space, snapshot};
    use families::deepseek_v41::admission::{adopt_measured, untracked_ready_owners, whole_gpu_reserve};
    // Explicit reserve overrides retain the sampled base but replace the
    // optional runtime-growth owners, so do not reintroduce them here.
    if whole_gpu_reserve() { return Ok((admitted.served_context, StagedPrefix::default())); }
    let slabs = stage_prefix(lib, args, admitted, draft)?;
    let dmabuf = admitted.spark_host_cache_active();
    let gpus = admitted.placement.items.len();
    let staged = StagedPrefix::open(lib, gpus, dmabuf, slabs)?;
    let mut measured = Vec::with_capacity(gpus);
    for gpu in 0..gpus {
        let _scope = crate::shared::memory::device::Device { library: lib, id: gpu as i32 }.enter()?;
        let (free, total) = lib.cuda_memory_info()?;
        let used = (total as u64).saturating_sub(free as u64);
        let device = lib.cuda_get_device()?;
        let ledger = snapshot();
        let direct = ledger.total(Space::Device, device) as u64;
        let tracked = direct.checked_add(ledger.total(Space::Managed, device) as u64)
            .context("V4.1 tracked bytes overflow")?;
        let rounding = ledger.granularity.get(&(Space::Device, device)).copied().unwrap_or_default();
        let facts = &admitted.solved.facts;
        let arenas = families::deepseek_v41::admission::pre_pool_tails(facts, gpu as u8)?;
        let backing = backing::additional(rounding, arenas, &[])?;
        let named = untracked_ready_owners(facts, gpu as u8, bootstrap)?;
        let unattributed = used
            .saturating_sub(tracked)
            .saturating_sub(named)
            .saturating_sub(backing);
        tracing::info!(gpu, used_bytes = used, tracked_bytes = tracked, direct_bytes = direct,
            named_bytes = named, backing_bytes = backing, arena_tail_bytes = arenas,
            large_requests = rounding.large_requests, small_bytes = rounding.small_bytes,
            unattributed_bytes = unattributed,
            "V4.1 pre-pool device measurement");
        measured.push(backing::Sample { rounding, arenas, unattributed });
    }
    let ranks = gpus;
    let slots = args.concurrency as u64;
    let retained = args.resolved_prefix_entries() as u64;
    // Every local copy queue is now live in the same measurement as the
    // other stream slabs. Keep the cold forecast until this point. Do not
    // infer process ownership from cudaMemGetInfo differences.
    staged.absorb_forecast(&mut admitted.solved.facts.allowances);
    let adopted = adopt_measured(&admitted.config, ranks, slots, retained,
        args.tp2_attention, admitted.maximum_pool_tokens, &mut admitted.solved, |groups|
            backing::price(&measured, slots as usize, groups, args.tp2_attention, dmabuf))
        .context("V4.1 pre-pool measurement adoption")?;
    let exact = cuteafd_loader_deepseek::serving_capacity::deepseek_v41_cache_bytes(
        &admitted.config, ranks, slots, adopted.groups, args.tp2_attention)?;
    ensure!(exact == adopted.bytes, "adopted V4.1 cache owners differ from allocator");
    if dmabuf {
        for (gpu, pad) in admitted.dmabuf_kv_pad_bytes.iter_mut().enumerate() {
            let exact_pad = admitted.solved.facts.allocations.iter().find(|a|
                a.location == planner::Location::coordinator(gpu as u8)
                    && a.group == families::deepseek_v41::admission::KV_PLANE_ALIGNMENT)
                .context("missing adopted V4.1 source alignment")?;
            *pad = usize::try_from(exact_pad.bytes)?;
        }
    }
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
            cuteafd_loader_placement::placement::planner::Location::coordinator(rank as u8)))
        .collect::<std::result::Result<_, _>>()?;
    admitted.served_context = u32::try_from(admitted.solved.served_context())?;
    cuteafd_loader_placement::placement::reserve::log_plan(&admitted.solved, "deepseek_v41");
    tracing::info!(pages = adopted.pages, groups = adopted.groups,
        pool_tokens = admitted.placement.pool_tokens, cache_bytes = ?admitted.cache_bytes,
        served_context = admitted.served_context,
        "V4.1 pool re-fitted to the measured pre-pool device state");
    Ok((admitted.served_context, staged))
}

/// Charge all occupancy arriving after the context/module inventory, including
/// lazy module growth, not just the tracked weight allocations.
/// Bind target modules before the inventory sample and first immutable weight upload.
pub(super) fn preload(
    lib: &cuteafd_ffi::NativeLibrary,
    rows: u32,
    ranks: usize,
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
) -> Result<()> {
    use super::*;
    lib.v41_selector()?.preload()?;
    // FITQ owners bind their dense and routed packages in the same measured window.
    if catalog.fitq2().is_some() { return Ok(()); }
    let format = crate::families::deepseek_v41::v41_experts::routed_format(catalog);
    let nvfp4 = format.is_nvfp4();
    // EXL3 experts bind their own package when their owners are built.
    if !nvfp4 && !format.is_exl3() {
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
    if !format.is_exl3() {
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
                    assert_eq!(cuteafd_loader_deepseek::placement::families::deepseek_v41::owners::transports(u64::from(crate::families::deepseek_v41::v41_native_serve::DECODE_LANE_ROWS), 2, u64::from(rows), ranks, slots, format)?.iter().sum::<u64>(), runtime as u64,
                        "{format}: {slots} x {rows} rows on {ranks} ranks");
                }
            }
        }
        Ok(())
    }
    use super::*;
    use clap::Parser;

    #[test]
    fn native_vision_gpu_respects_local_topology_and_peers() -> anyhow::Result<()> {
        use cuteafd_loader_plan::plan::MediaMode;
        let dir = tempfile::tempdir()?;
        let mut args = args(dir.path());
        args.resolve_vision_gpu(MediaMode::Auto)?;
        assert_eq!(args.vision_gpu, 0);
        assert!(args.resolve_vision_gpu(MediaMode::Rtx(Some(1))).is_err());
        args.rtx_gpus = 2;
        args.resolve_vision_gpu(MediaMode::Rtx(Some(1)))?;
        assert_eq!(args.vision_gpu, 1);
        assert!(args.resolve_vision_gpu(MediaMode::Rtx(Some(2))).is_err());
        args.vision_peers = Some("10.55.0.1:19541".into());
        assert!(args.resolve_vision_gpu(MediaMode::Rtx(Some(1))).is_err());
        args.resolve_vision_gpu(MediaMode::Spark(None))?;
        Ok(())
    }

    fn args(directory: &std::path::Path) -> crate::cli::NativeServeArgs {
        if !directory.join("model.safetensors.index.json").exists() {
            cuteafd_loader_placement::plan::testing::write_v41_snapshot(directory);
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
    fn prefix_tables_bind_admitted_ranks_before_pool_refit() -> Result<()> {
        use families::deepseek_v41::admission::{adopt_prefix_mapping, adopt_measured,
            PREFIX_MAPPING, KV_PLANE_ALIGNMENT};
        let dir = tempfile::tempdir()?;
        for (ranks, remote) in [(1usize, false), (2, false), (1, true), (2, true)] {
            let mut a = args(dir.path());
            a.rtx_gpus = ranks as u32;
            a.rtx_expert_layers = LocalLayers::Count(10);
            a.peers = (1..=4).map(|i| format!("10.55.0.{i}:19441").parse().unwrap()).collect();
            use crate::shared::prefix::HostCachePlacementArg;
            a.prefix.host_cache_placement = if remote { HostCachePlacementArg::Spark } else { HostCachePlacementArg::Local };
            a.engram_placement = crate::cli::EngramPlacementArg::Local;
            let quota = 71 * (256_u64 << 20);
            a.prefix.host_cache_bytes = crate::shared::prefix::HostBudget::Bytes(quota);
            let memory = vec![(80usize << 30, 96usize << 30); ranks];
            let mut admitted = resolve(&a, &memory, no_experts(), 0, &vec![0; ranks],
                usize::from(ranks == 2), None).with_context(|| format!("admitting {ranks} ranks"))?;
            assert_eq!(admitted.host.prefix_bytes, if remote { 0 } else { quota });
            let costs = if remote { vec![] } else { vec![37_748_736; ranks] };
            let plan = &mut admitted.solved;
            if !remote { adopt_prefix_mapping(&mut plan.facts, quota, &costs)?; }
            let slots = a.concurrency as u64;
            let samples = vec![backing::Sample::default(); ranks];
            for wrong in [false, true] {
                let mut rejected = plan.clone();
                let result = adopt_measured(&admitted.config, ranks, slots,
                    a.resolved_prefix_entries() as u64, a.tp2_attention, admitted.maximum_pool_tokens,
                    &mut rejected, |groups| {
                        let mut measured = backing::price(&samples, slots as usize, groups,
                            a.tp2_attention, if wrong { !remote } else { remote })?;
                        if !wrong { measured.pop(); }
                        Ok(measured)
                    });
                let error = result.unwrap_err().to_string();
                assert!(error.contains(if wrong { "cache alignment" } else { "rank mismatch" }), "{error}");
            }
            let adopted = adopt_measured(&admitted.config, ranks, slots,
                a.resolved_prefix_entries() as u64, a.tp2_attention, admitted.maximum_pool_tokens,
                plan, |groups| backing::price(&samples, slots as usize,
                    groups, a.tp2_attention, remote))?;
            assert_eq!(adopted.bytes, cuteafd_loader_deepseek::serving_capacity::deepseek_v41_cache_bytes(
                &admitted.config, ranks, slots, adopted.groups, a.tp2_attention)?);
            let pending = backing::requests(ranks, slots as usize, adopted.groups as usize, a.tp2_attention, remote)?;
            for (gpu, requests) in pending.iter().enumerate() {
                let alignment = plan.facts.allocations.iter().filter(|a| a.group == KV_PLANE_ALIGNMENT
                    && a.location == planner::Location::coordinator(gpu as u8)).map(|a| a.bytes).sum::<u64>();
                assert_eq!(requests.iter().sum::<u64>(), adopted.bytes[gpu] + alignment);
                assert_eq!(alignment > 0, remote);
            }
            assert_eq!(plan.facts.allocations.iter().filter(|a| a.group == PREFIX_MAPPING)
                .map(|a| a.bytes).collect::<Vec<_>>(), costs);
        }
        Ok(())
    }

    #[test]
    fn v41_admission_contract_synthetic_inventory() -> Result<()> {
        use cuteafd_core::memory_layout::{Basis, Category};
        use families::deepseek_v41::{owners, resident};
        for nvfp4 in [false, true] {
            let dir = tempfile::tempdir()?;
            if nvfp4 {
                cuteafd_loader_placement::plan::testing::write_v41_nvfp4_snapshot(dir.path());
            } else {
                cuteafd_loader_placement::plan::testing::write_v41_snapshot(dir.path());
            }
            let manifest = cuteafd_loader_placement::plan::testing::write_v41_workspaces(dir.path());
            let fp8 = serde_json::from_slice(&std::fs::read(
                manifest.parent().unwrap().join("V41_FP8_AOT.json"))?)?;
            let programs = owners::NativePrograms::new(&fp8, 188)?;
            let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), cuteafd_loader_deepseek::FAMILIES)?;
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
                    vec![2 * owners::transport_bytes(256, 4)?], 42)?.fixed;
                let (experts, workspace) = families::deepseek_v41::expert_inventory(
                    &catalog, &manifest, 256, ranks, 188, 2, 512, owners::DECODE_LANE_ROWS, 2, Default::default(), Default::default())?;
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
                        resolve_with_owners_with_catalog(&args, &memory, experts.clone(), workspace.clone(),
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
                    assert!(resolve_with_owners_with_catalog(&args, &memory, experts.clone(), workspace.clone(),
                        &vec![0; ranks], usize::from(ranks == 2), &fixed, &[], &over, None, &[], &catalog).is_err());
                    let mut missing_owner = fixed.clone();
                    missing_owner.push(Demand::new(0, Category::Workspace,
                        "synthetic owner overflow", 80 << 30, Basis::Exact));
                    assert!(resolve_with_owners_with_catalog(&args, &memory, experts.clone(), workspace.clone(),
                        &vec![0; ranks], usize::from(ranks == 2), &missing_owner, &[], &[], None, &[], &catalog).is_err());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn all_pins_every_routed_expert_layer_and_refuses_when_short() -> Result<()> {
        let dir = tempfile::tempdir()?;
        std::fs::write(dir.path().join("config.json"), include_str!("../../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"))?;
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
                refused.downcast_ref::<cuteafd_loader_placement::placement::planner::Refusal>(),
                Some(cuteafd_loader_placement::placement::planner::Refusal::FullContextShortfall {
                    context: 262_144, .. })), "{refused}");
        }
        Ok(())
    }

    #[test]
    fn pre_draft_admission_charges_weights_runtime_and_marks_once() -> Result<()> {
        use cuteafd_core::memory_layout::{Basis, Category};
        use families::deepseek_v41::DraftInventory;
        let dir = tempfile::tempdir()?;
        std::fs::write(dir.path().join("config.json"), include_str!("../../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"))?;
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
                expert_arenas: 1,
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
            assert_eq!(cuteafd_loader_plan::placement::draft::home(&moved.placement), Some(home));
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
        use cuteafd_loader_deepseek::placement::families::deepseek_v41::resident::draft_prefix_arena_bytes;
        use cuteafd_loader::plan::testing;
        use cuteafd_loader_plan::{plan::layout::LayoutOptions, plan::ExpertPlacement, plan::MediaMode, plan::PlanOptions};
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
            ensure!(report.fits, "slots={slots}: {}", cuteafd_loader_plan::plan::render(&report));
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
        std::fs::write(dir.path().join("config.json"), include_str!("../../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"))?;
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
                        owner.location == cuteafd_loader_placement::placement::planner::Location::coordinator(gpu as u8)
                            && cuteafd_loader_placement::placement::sampled_baseline::is_source(&owner.source)).collect::<Vec<_>>();
                    assert_eq!(owners.len(), 1);
                    assert_eq!(owners[0].bytes, occupied[gpu]);
                    assert_eq!(families::deepseek_v41::admission::runtime_base_components(facts, gpu as u8).total(), occupied[gpu]);
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Regression for #801 Review #2864 I1: SM120 cuBLAS handle pools and BLAS
    /// initialization converted through `serving::blas_occupancy` must survive
    /// `GPU_RESERVE=0` and remain visible to `untracked_ready_owners` on every
    /// coordinator GPU.
    #[test]
    fn sm120_blas_occupancy_persists_under_gpu_reserve_override() -> Result<()> {
        use cuteafd_core::memory_policy::MemoryPolicy;
        use cuteafd_loader_placement::{placement::planner::Location, placement::planner::Phase, placement::planner::serving, placement::planner::serving::BLAS_INITIALIZATION_OWNER, placement::planner::serving::CUBLAS_HANDLE_OWNER};
        let dir = tempfile::tempdir()?;
        std::fs::write(
            dir.path().join("config.json"),
            include_str!("../../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"),
        )?;
        let mut args = args(dir.path());
        args.rtx_gpus = 2;
        args.rtx_expert_layers = LocalLayers::Count(0);
        let occupied = [682_885_120, 691_273_728];
        let memory = occupied.map(|bytes| (((96u64 << 30) - bytes) as usize, 96usize << 30));
        let draft = families::deepseek_v41::DraftInventory::default();

        let baseline = resolve_with_owners(&args, &memory, no_experts(), 0, &[0; 2], 0,
            &[], &[], &[], Some(&draft), &occupied)?;
        let blas_for = |facts: &cuteafd_loader_placement::placement::planner::Facts, gpu: u8| -> (u64, u64) {
            let loc = Location::coordinator(gpu);
            let live = facts.allocations.iter().filter(|a| a.location == loc
                && a.lifetime.contains(Phase::Ready, facts.phase_order)
                && serving::is_blas_occupancy(a));
            let handles = live.clone().filter(|a| a.group.starts_with(CUBLAS_HANDLE_OWNER)).map(|a| a.bytes).sum();
            let init = live.filter(|a| a.group.starts_with(BLAS_INITIALIZATION_OWNER)).map(|a| a.bytes).sum();
            (handles, init)
        };
        let (h0, i0) = blas_for(&baseline.solved.facts, 0);
        let (h1, i1) = blas_for(&baseline.solved.facts, 1);
        assert_eq!(i0, 2 << 20, "gpu0: expected 2 MiB BLAS initialization, got ({h0}, {i0})");
        assert!(h1 >= 64 << 20 && i1 == 2 << 20, "gpu1: expected >= 66 MiB dSpark cuBLAS handle + BLAS init, got ({h1}, {i1})");
        for reserve in [0u64, 200 << 20] {
            let overridden = MemoryPolicy { gpu_reserve: Some(reserve), ..Default::default() }
                .scoped(|| resolve_with_owners(&args, &memory, no_experts(), 0, &[0; 2], 0,
                    &[], &[], &[], Some(&draft), &occupied))?;
            for gpu in 0..2u8 {
                let expected = blas_for(&baseline.solved.facts, gpu);
                let actual = blas_for(&overridden.solved.facts, gpu);
                assert_eq!(actual, expected,
                    "gpu{gpu} GPU_RESERVE={reserve}: SM120 blas_occupancy must persist");
                let untracked = families::deepseek_v41::admission::untracked_ready_owners(
                    &overridden.solved.facts, gpu, SparkBootstrap::Complete)?;
                assert!(untracked >= occupied[gpu as usize] + expected.0 + expected.1,
                    "gpu{gpu} GPU_RESERVE={reserve}: untracked_ready_owners ({untracked}) must include sampled base + BLAS occupancy");
            }
        }
        Ok(())
    }

    #[test]
    fn published_pool_excludes_private_tails_on_single_and_dual_rtx() -> Result<()> {
        use cuteafd_bench::context;
        let dir = tempfile::tempdir()?;
        for ranks in [1usize, 2] {
            let mut args = args(dir.path());
            args.rtx_gpus = ranks as u32;
            args.rtx_expert_layers = LocalLayers::Count(10);
            args.concurrency = 16;
            args.prefix.prefix_cache_entries = 48;
            let memory = vec![(80usize << 30, 96usize << 30); ranks];
            for requested in [None, Some(2_220_031)] {
                args.pool_tokens = requested;
                let (pool, settings) = context::capture_resolved(|| -> Result<_> {
                    let pool = resolve(&args, &memory, no_experts(), 0, &vec![0; ranks], usize::from(ranks == 2), None)?;
                    pool.publish_capacity(pool.host.prefix_bytes);
                    Ok(pool)
                });
                let pool = pool?;
                let tokens = pool.placement.pool_tokens;
                if requested.is_some() {
                    // Round the explicit request once to 4336 pages, plus 112 physical tails.
                    assert_eq!(tokens, 2_220_032);
                    assert_eq!(pool.global_bytes, 2_026_864_640);
                }
                let pages = tokens / 512;
                assert_eq!(pool.pages[0] as u64, pages + 112);
                let mut status = context::ServerContext::default();
                settings.apply(&mut status);
                let value = |name: &str| status.settings.iter().find(|s| s.name == name).and_then(|s| s.value.clone());
                assert_eq!(value("pool-tokens"), Some(tokens.to_string()));
                assert_eq!(value("kv-pool-size"), Some(pool.global_bytes.to_string()));
                let kv = context::kv().context("missing KV capacity")?;
                assert_eq!((kv.tokens, kv.pages), (Some(tokens), Some(pages)));
                assert_eq!(kv.host_bytes, Some(pool.host.prefix_bytes));
                assert_eq!(kv.max_tokens, pool.placement.max_pool_tokens_no_onboard);
            }
        }
        Ok(())
    }

    #[test]
    fn explicit_byte_pool_must_cover_fixed_context_after_snapshot_tails() -> Result<()> {
        let dir = tempfile::tempdir()?;
        std::fs::write(dir.path().join("config.json"), include_str!("../../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"))?;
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
        use cuteafd_loader::plan::testing;
        use cuteafd_loader_plan::{plan, plan::layout::LayoutOptions, plan::ExpertPlacement, plan::MediaMode, plan::PlanOptions};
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
    fn explicit_heads_plans_two_compact_ranks_without_changing_auto() -> Result<()> {
        use cuteafd_loader::plan::testing;
        use cuteafd_loader_plan::{plan, plan::layout::LayoutOptions, plan::ExpertPlacement, plan::MediaMode, plan::PlanOptions};
        let dir = tempfile::tempdir()?;
        testing::write_v41_snapshot(dir.path());
        let manifest = testing::write_v41_workspaces(dir.path());
        let input = testing::BudgetedPlanInput::open(dir.path())?;
        for (requested, lanes) in [(None, 2), (Some(AttentionPlacement::Heads), 1), (Some(AttentionPlacement::Heads), 2)] {
            let report = input.plan(&PlanOptions {
                attention_placement: requested, placement: ExpertPlacement::Sparks { ranks: 4 },
                vision: MediaMode::Off, audio: MediaMode::Off,
                layout: Some(LayoutOptions { rtx_bytes: vec![96 << 30; 2], context_tokens: 262_144,
                    decode_lanes: lanes, onboard: Some(OnboardSetting::Layers(1)), host_cache_bytes: Some(0),
                    workspace_manifest: Some(manifest.clone()),
                    host_memory: Some(testing::SimulatedHost::raptor().host_ram), ..Default::default() }),
                ..Default::default()
            })?;
            ensure!(report.fits, "{}", plan::render(&report));
            assert_eq!(report.attention_placement, requested.unwrap_or(AttentionPlacement::Layers));
            assert_eq!(report.unqualified_work_warnings.iter().any(|w| w.cell == "tp2_heads"), requested.is_some());
            for rank in &report.memory_layout.as_ref().unwrap().devices[..2] {
                assert_eq!(rank.items.iter().any(|i| i.group.ends_with(" dual attention") && i.bytes > 0),
                    requested.is_some());
            }
        }
        Ok(())
    }

    #[test]
    fn logical_pool_excludes_snapshot_tails_and_charges_each_cache_owner() -> Result<()> {
        cuteafd_core::memory_policy::MemoryPolicy { kv_max: Some(2 << 20), ..Default::default() }.scoped(|| {
            let dir = tempfile::tempdir()?;
            std::fs::write(
                dir.path().join("config.json"),
                include_str!("../../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"),
            )?;
            for (ranks, replicas) in [(1, false), (2, false), (2, true)] {
                let mut args = args(dir.path());
                args.rtx_gpus = ranks as u32;
                args.tp2_attention = replicas;
                args.rtx_expert_layers = LocalLayers::Count(0);
                let memory = vec![(80usize << 30, 96usize << 30); ranks];
                let admitted = resolve(&args, &memory, no_experts(), 0, &vec![0; ranks], 0, None)?;
                assert_eq!(admitted.placement.pool_tokens, 2 << 20);
                assert_eq!(admitted.placement.attention_placement, if replicas || ranks == 1 {
                    AttentionPlacement::Heads
                } else { AttentionPlacement::Layers });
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
            include_str!("../../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"),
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
            let graph_reserves = (0..ranks).map(|rank| -> Result<usize> {
                let lanes = args.resolved_decode_lanes();
                let rows = args.resolved_decode_rows();
                if !replicas {
                    return graph_reserve_bytes(ranks, rank, lanes, rows, args.decode_graph_buckets);
                }
                use cuteafd_loader_placement::placement::graph_reserve;
                let buckets = graph_reserve::v41_buckets(args.decode_graph_buckets.into(), true, rows)
                    .map_err(anyhow::Error::msg)?;
                let mut expected = graph_reserve::v41_working_set(ranks, rank, lanes, rows, buckets).unwrap();
                expected.w1 += u64::from(lanes) * ((134 + 128) << 20);
                Ok(graph_reserve::current_working_set(rank, expected)?.bytes as usize)
            }).collect::<Result<Vec<_>>>()?;
            let exact = admitted
                .cache_bytes
                .iter()
                .enumerate()
                .map(|(gpu, &bytes)| {
                    use cuteafd_loader_placement::placement::planner::{ALLOCATION_GRANULARITY_GROUP, SUB_MIB_POOL_GROUP};
                    let items = &admitted.placement.items[gpu];
                    let kv = items.iter().filter(|item| item.category == cuteafd_core::memory_layout::Category::Kv).map(|item| item.bytes as usize).sum::<usize>();
                    assert!(kv >= bytes);
                    // The driver's rounding and stream slabs.
                    use cuteafd_loader_deepseek::placement::families::deepseek_v41::streams::{LATE_STREAM_SLABS, STREAM_SLABS};
                    let backing = items.iter().filter(|item| [ALLOCATION_GRANULARITY_GROUP, SUB_MIB_POOL_GROUP,
                        STREAM_SLABS, LATE_STREAM_SLABS].iter().any(|group| item.group.starts_with(group)))
                        .map(|item| item.bytes as usize).sum::<usize>();
                    let reserve = cuteafd_loader_placement::placement::reserve::gpu("deepseek_v41") as usize
                        + graph_reserves[gpu];
                    let blas = admitted.placement.items[gpu].iter().filter(|item|
                        item.group.starts_with("cuBLAS handles:")
                            || item.group.starts_with("BLAS device initialization"))
                        .map(|item| item.bytes).sum::<u64>() as usize;
                    let mappings = admitted.placement.items[gpu].iter()
                        .filter(|item| item.group == cuteafd_core::memory_layout::DRIVER_PAGE_TABLES_GROUP)
                        .map(|item| item.bytes as usize).sum::<usize>();
                    (kv + backing + reserve + deferred[gpu] as usize + usage_bytes + blas + mappings, total)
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
            include_str!("../../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"),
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
        args.rtx_gpus = 2;
        args.tp2_attention = true;
        validate_owner_modes(&args).unwrap();
        for mode in ["--tp2-query-projection", "--tp2-output-projection"] {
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
        use cuteafd_loader_placement::{placement::graph_reserve::v41_buckets, placement::graph_reserve::v41_current};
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
                        let measured = cuteafd_loader_placement::placement::graph_reserve::v41_working_set(ranks, rank, lanes, 64, buckets).unwrap();
                        let expected = cuteafd_loader_placement::placement::graph_reserve::resolve_working_set(None, None, None, rank, measured)?;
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
            include_str!("../../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"),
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
    /// `v41_native_serve::admission::resolve_with_owners` (Review #1280 Finding 4 + Decision #163 A2
    /// + Item #568):
    /// - 6 spacious Sparks + `HOST_CACHE_PLACEMENT=spark` + `ENGRAM_PLACEMENT=spark` grants
    ///   HostCache (`remote-arena/kv`) FIRST (floored to whole uniform stripe sets <= quota) and
    ///   `remote-arena/engram` SECOND cleanly (without double-charging coordinator host RAM),
    ///   while default `HOST_CACHE_PLACEMENT=auto` (`-> local`) grants ONLY `remote-arena/engram`
    ///   on Sparks and retains coordinator-local HostCache.
    /// - 1 Spark (or tight 6 Sparks with `HOST_CACHE_PLACEMENT=spark` where Spark KV squeezes
    ///   Engram out) fails closed for `ENGRAM_PLACEMENT=spark` with the exact HostCache-first
    ///   shortfall reason, while keeping HostCache local (`HOST_CACHE_PLACEMENT=auto|local`) or
    ///   zeroing HostCache lets Engram fit and `ENGRAM_PLACEMENT=auto` under `HOST_CACHE_PLACEMENT=spark`
    ///   falls back cleanly to `local` without starving HostCache.
    /// - Existing defaults (`ENGRAM_PLACEMENT=auto` with preloaded host RAM, `local`, 0 Sparks,
    ///   `ENGRAM_WARM=on` conflict, and aborted two-phase commit) stay 100% preserved.
    #[test]
    fn resolve_wires_hostcache_first_spark_plan_with_spark_grant_refusal_and_auto_fallback() -> Result<()> {
        use crate::cli::EngramPlacementArg;
        use crate::shared::prefix::{HostBudget, HostCachePlacementArg};
        use cuteafd_core::remote_arena::{
            RemoteArenaDecision, RemoteArenaOwner, ResolvedEngramPlacement,
            ResolvedHostCachePlacement, SparkEngramPlan, OWNER_V41_ENGRAM_UNCACHED_SCRATCH,
            REMOTE_ARENA_STRIPE_BYTES,
        };

        let dir = tempfile::tempdir()?;
        let memory = [(80usize << 30, 96usize << 30)];
        let six_peers: Vec<std::net::SocketAddr> = (1..=6)
            .map(|i| format!("10.55.0.{i}:19441").parse().unwrap())
            .collect();

        // 1a. 6 spacious Sparks (~121 GiB each) + default HOST_CACHE_PLACEMENT=auto (-> local) +
        //     explicit ENGRAM_PLACEMENT=spark -> ONLY remote-arena/engram is reserved on Sparks
        //     (zero Spark KV deduction), while coordinator keeps full local HostCache!
        let make_spark6 = || {
            let mut a = args(dir.path());
            a.peers = six_peers.clone();
            a.rtx_expert_layers = LocalLayers::Count(0);
            a.engram_placement = EngramPlacementArg::Spark;
            a
        };
        let spark6_args = make_spark6();
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), cuteafd_loader_deepseek::FAMILIES)?;
        let resolve_cached = |a: &crate::cli::NativeServeArgs| {
            resolve_with_owners_with_catalog(a, &memory, no_experts(), Vec::new(), &[0], 0, &[], &[], &[], None, &[], &catalog)
        };
        let admitted_local_hc = resolve_cached(&spark6_args)?;
        assert_eq!(admitted_local_hc.host.engram_decision.resolved, ResolvedEngramPlacement::Spark);
        assert!(admitted_local_hc.host.spark_engram_active);
        assert_eq!(admitted_local_hc.host_cache_decision.resolved, ResolvedHostCachePlacement::Local);
        assert!(!admitted_local_hc.spark_host_cache_active());
        assert_eq!(admitted_local_hc.spark_kv_grant, None);
        assert!(admitted_local_hc.host.prefix_bytes > 0);
        assert_eq!(admitted_local_hc.host_ledger.host_budget_bytes, admitted_local_hc.host.prefix_bytes);
        let local_hc_plan = admitted_local_hc
            .host
            .spark_remote_arena_plan
            .as_ref()
            .expect("6-Spark admission must populate SparkRemoteArenaPlan");
        assert!(local_hc_plan.engram_granted());
        assert_eq!(local_hc_plan.kv.requested_cluster_bytes, 0);
        assert_eq!(local_hc_plan.kv.granted_cluster_bytes, 0);
        assert_eq!(local_hc_plan.kv.per_rank_grant, None);
        let local_hc_grants = local_hc_plan.two_phase_grants();
        assert_eq!(local_hc_grants.len(), 1);
        assert_eq!(local_hc_grants[0].owner, RemoteArenaOwner::Engram);
        assert_eq!(local_hc_plan.total_per_rank_accounting.kv_bytes, 0);
        assert_eq!(local_hc_plan.total_per_rank_accounting.other_bytes(), 0);

        // 1b. 6 spacious Sparks + explicit HOST_CACHE_PLACEMENT=spark + ENGRAM_PLACEMENT=spark ->
        //     BOTH remote-arena/kv (FIRST, floored <= quota) and remote-arena/engram (SECOND) fit,
        //     with zero double-charge on coordinator host RAM!
        let mut spark6_kv_args = make_spark6();
        spark6_kv_args.prefix.host_cache_placement = HostCachePlacementArg::Spark;
        let admitted_spark = resolve_cached(&spark6_kv_args)?;
        assert_eq!(admitted_spark.host.engram_decision.resolved, ResolvedEngramPlacement::Spark);
        assert!(admitted_spark.host.spark_engram_active);
        assert!(admitted_spark.spark_host_cache_active());
        assert_eq!(admitted_spark.host.prefix_bytes, 0);
        assert_eq!(admitted_spark.host_ledger.host_budget_bytes, 0);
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
        assert!(plan.kv.granted_cluster_bytes > 0);
        assert!(plan.kv.granted_cluster_bytes <= plan.kv.requested_cluster_bytes);
        let grants = plan.two_phase_grants();
        assert_eq!(grants.len(), 2);
        assert_eq!(grants[0].owner, RemoteArenaOwner::Kv);
        assert_eq!(grants[1].owner, RemoteArenaOwner::Engram);
        assert_eq!(plan.total_per_rank_accounting.other_bytes(), 0);

        // 2. 1 Spark (~121 GiB) cannot hold 189 GiB FP8 Engram -> explicit Spark fails closed
        //    with exact shortfall reason.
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

        // 3. Tight 6 Sparks (`SPARK_MEMORY_CAP`) where Spark HostCache (32 GiB under
        //    HOST_CACHE_PLACEMENT=spark) fits FIRST and leaves insufficient RAM for FP8 Engram
        //    (~31.5 GiB/rank):
        //    - Explicit `HOST_CACHE_PLACEMENT=spark` + `ENGRAM_PLACEMENT=spark` refuses with HostCache shortfall.
        //    - `HOST_CACHE_PLACEMENT=auto|local` + `HOST_CACHE_BYTES=32 GiB` on the EXACT same tight
        //      Spark cap grants Engram (no shadow Spark KV deduction) while keeping 32 GiB local HostCache!
        //    - `HOST_CACHE_PLACEMENT=auto` + `HOST_CACHE_BYTES=0` also grants Engram cleanly.
        //    - `HOST_CACHE_PLACEMENT=spark` + `ENGRAM_PLACEMENT=auto` on tight host RAM (tables
        //      un-preloaded) falls back cleanly to Local while preserving HostCache's full floored grant!
        let kv_32g = 32u64 << 30;
        let stripe_set = 6 * REMOTE_ARENA_STRIPE_BYTES as u64;
        let expected_kv_32g = (kv_32g / stripe_set) * stripe_set;
        let tight_cap = {
            // Compute exact per-rank used bytes on 6 Sparks + Engram cost + 2 GiB slack
            // (so Engram fits alone, yet 5.33 GiB/rank Spark HostCache squeezes Engram out).
            let engram_cost = plan.total_per_rank_accounting.engram_bytes
                + cuteafd_core::remote_arena::registration_overhead_bytes(
                    plan.total_per_rank_accounting.engram_bytes,
                    4096,
                    REMOTE_ARENA_STRIPE_BYTES as u64,
                )?;
            let dummy = [(128u64 << 30, 0); 6];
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
                &[],
            )?;
            let used = dummy[0].0 - leftovers[0];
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
                a.prefix.host_cache_placement = HostCachePlacementArg::Spark;
                a.prefix.host_cache_bytes = HostBudget::Bytes(kv_32g);
                a
            };
            let tight_spark = make_tight_spark();
            let err = resolve_cached(&tight_spark)
                .err()
                .expect("tight Spark cap after 32 GiB Spark HostCache must refuse ENGRAM_PLACEMENT=spark");
            let msg = format!("{err:#}");
            assert!(
                msg.contains("ENGRAM_PLACEMENT=spark refused") && msg.contains("HostCache"),
                "{msg}"
            );

            // Allowing Auto onboarding frees Spark RAM as RTX onboards layers, so the same
            // tight cap can admit BOTH 32 GiB Spark HostCache and Remote Engram after refinement.
            let mut auto_onboard_spark = make_tight_spark();
            auto_onboard_spark.rtx_expert_layers = LocalLayers::Auto;
            let refined = resolve_cached(&auto_onboard_spark)?;
            assert_eq!(refined.host.engram_decision.resolved, ResolvedEngramPlacement::Spark);
            assert!(refined.host.spark_engram_active);
            assert!(refined.spark_host_cache_active());
            assert_eq!(refined.host.prefix_bytes, 0);
            let refined_plan = refined.host.spark_remote_arena_plan.as_ref().unwrap();
            assert_eq!(refined_plan.kv.granted_cluster_bytes, expected_kv_32g);
            assert!(refined_plan.engram_granted());

            // Keeping HostCache local (`auto` or `local`) with the SAME 32 GiB quota on the exact
            // same tight Spark cap grants Engram cleanly without shadow-deducting Spark RAM!
            for hc_mode in [HostCachePlacementArg::Auto, HostCachePlacementArg::Local] {
                let mut local_hc = make_tight_spark();
                local_hc.prefix.host_cache_placement = hc_mode;
                let ok = resolve_cached(&local_hc)?;
                assert_eq!(ok.host.engram_decision.resolved, ResolvedEngramPlacement::Spark);
                assert!(ok.host.spark_engram_active);
                assert!(!ok.spark_host_cache_active());
                assert_eq!(ok.spark_kv_grant, None);
                assert_eq!(ok.host.prefix_bytes, kv_32g);
                assert_eq!(ok.host_ledger.host_budget_bytes, kv_32g);
                let ok_plan = ok.host.spark_remote_arena_plan.as_ref().unwrap();
                assert_eq!(ok_plan.kv.granted_cluster_bytes, 0);
                assert_eq!(ok_plan.kv.per_rank_grant, None);
                assert!(ok_plan.engram_granted());
            }

            // Disabling HostCache (under local placement) on the exact same tight cap also grants Engram,
            // while `HOST_CACHE_PLACEMENT=spark` + `HOST_CACHE_BYTES=0` fails closed.
            let mut zero_kv = make_tight_spark();
            zero_kv.prefix.host_cache_placement = HostCachePlacementArg::Auto;
            zero_kv.prefix.host_cache_bytes = HostBudget::Bytes(0);
            let ok = resolve_cached(&zero_kv)?;
            assert_eq!(ok.host.engram_decision.resolved, ResolvedEngramPlacement::Spark);
            assert!(ok.host.spark_engram_active);
            let zero_plan = ok.host.spark_remote_arena_plan.as_ref().unwrap();
            assert_eq!(zero_plan.kv.granted_cluster_bytes, 0);
            assert!(zero_plan.engram_granted());

            let mut zero_spark_kv = make_tight_spark();
            zero_spark_kv.prefix.host_cache_bytes = HostBudget::Bytes(0);
            assert!(resolve_cached(&zero_spark_kv).is_err());

            // Auto Engram + explicit HOST_CACHE_PLACEMENT=spark on tight host RAM (128 GiB: cannot
            // locally preload 189 GiB Engram) falls back to Local while Spark HostCache keeps its
            // full floored 32 GiB grant!
            let mut tight_auto = tight_spark;
            tight_auto.engram_placement = EngramPlacementArg::Auto;
            let commit = RemoteArenaDecision::Commit;
            let auto_ok = resolve_with_owners_for_host_with_catalog(
                &tight_auto,
                &memory,
                no_experts(),
                Vec::new(),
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
            assert!(auto_ok.spark_host_cache_active());
            assert_eq!(auto_ok.host.prefix_bytes, 0);
            assert_eq!(auto_ok.host_ledger.host_budget_bytes, 0);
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
            Vec::new(),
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

        // 7. Under fit-driven ENGRAM_PLACEMENT=auto (Item #810):
        //    - Un-preloaded 1xRTX+6xSpark (`Auto`, `preload_gib = 0.0`) promotes to Spark (with
        //      structured `[UNQUALIFIED_WORK]` warning because 1xRTX+6xSpark is unverified).
        //    - Full-table preloaded 1 TiB host RAM (`Auto`, `preload_gib = 256.0`) stays Local
        //      with zero `[UNQUALIFIED_WORK]` warning.
        //    - Explicit `Local` always stays Local with zero `[UNQUALIFIED_WORK]` warning.
        for (mode, preload_setting, expected) in [
            (EngramPlacementArg::Auto, cuteafd_loader_plan::plan::ScalePreloadSetting::Auto, ResolvedEngramPlacement::Spark),
            (EngramPlacementArg::Auto, cuteafd_loader_plan::plan::ScalePreloadSetting::Gib(0.0), ResolvedEngramPlacement::Spark),
            (EngramPlacementArg::Auto, cuteafd_loader_plan::plan::ScalePreloadSetting::Gib(256.0), ResolvedEngramPlacement::Local),
            (EngramPlacementArg::Local, cuteafd_loader_plan::plan::ScalePreloadSetting::Gib(0.0), ResolvedEngramPlacement::Local),
        ] {
            let mut ok_args = args(dir.path());
            ok_args.peers = six_peers.clone();
            ok_args.rtx_expert_layers = LocalLayers::Count(0);
            ok_args.mapped_scale_preload_gib = preload_setting;
            ok_args.engram_placement = mode;
            let admitted = resolve_cached(&ok_args)?;
            assert_eq!(admitted.host.engram_decision.resolved, expected);
            assert_eq!(
                admitted.host.spark_engram_active,
                expected == ResolvedEngramPlacement::Spark
            );
            assert_eq!(
                admitted.host.engram_unqualified_warning.is_some(),
                mode == EngramPlacementArg::Auto && expected == ResolvedEngramPlacement::Spark
            );
            assert!(admitted.host.spark_remote_arena_plan.is_some());
        }
        // With an active commit decision, Auto stays Local when 1 TiB host RAM preloads all
        // Engram bytes (`mapped_scale_preload_gib = 256`), and switches to Spark when un-preloaded.
        let commit = RemoteArenaDecision::Commit;
        let mut preloaded_auto = args(dir.path());
        preloaded_auto.peers = six_peers.clone();
        preloaded_auto.rtx_expert_layers = LocalLayers::Count(0);
        preloaded_auto.mapped_scale_preload_gib = cuteafd_loader_plan::plan::ScalePreloadSetting::Gib(256.0);
        preloaded_auto.engram_placement = EngramPlacementArg::Auto;
        let preloaded_ok = resolve_with_owners_for_host_with_catalog(
            &preloaded_auto,
            &memory,
            no_experts(),
            Vec::new(),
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
            Vec::new(),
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

        // Non-SparkNest tempdir snapshot plans the Spark-local parallel mount read route cleanly
        // (zero coordinator data-plane involvement; each Spark reads its own Engram columns).
        unpreloaded_auto.prefill_batch_tokens = 256;
        unpreloaded_auto.prefill_waves = 2;
        let planned = plan_sparks(&unpreloaded_auto, &catalog, 0, 256, true, false)?
            .expect("non-SparkNest Remote Engram snapshot must plan Spark-local parallel mount read");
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

    /// Item #568 regression test: 1×96 GiB RTX + 4×Spark host with `< 256 GiB` coordinator RAM
    /// (`128 GiB`) and tight Spark leftovers (`49 GiB/Spark`) running official FP8 Engram
    /// (`~47.25 GiB/Spark`) with `HOST_CACHE_BYTES=auto` (`32 GiB` = `8 GiB/Spark` on 4 Sparks):
    /// - `HOST_CACHE_PLACEMENT=auto` (`-> local`) + `ENGRAM_PLACEMENT=auto|spark`:
    ///   zero `remote-arena/kv` deduction on Sparks (`granted_cluster_bytes == 0`,
    ///   `per_rank_grant == None`, `two_phase_grants() == [Engram]`), `engram_granted() == true`,
    ///   `engram_decision.resolved == Spark`, AND `host.prefix_bytes == 32 GiB` (local coordinator
    ///   HostCache intact, `host_ledger.host_budget_bytes == 32 GiB`).
    /// - `HOST_CACHE_PLACEMENT=local` + `ENGRAM_PLACEMENT=auto|spark`: identical clean behavior.
    /// - `HOST_CACHE_PLACEMENT=spark` + `HOST_CACHE_BYTES=auto` (`32 GiB` = `8 GiB/Spark`):
    ///   Decision #163 A2 preserved (`remote-arena/kv` gets `8 GiB/Spark` FIRST leaving
    ///   `~41 GiB/Spark < 47.25 GiB/Spark`, so `ENGRAM_PLACEMENT=auto` falls back to `local` with
    ///   the HostCache-shortfall reason and `ENGRAM_PLACEMENT=spark` refuses fail-closed), with
    ///   zero coordinator host double-charge (`host.prefix_bytes == 0`).
    /// - `HOST_CACHE_PLACEMENT=auto` with `>= 256 GiB` coordinator RAM (full local Engram preload):
    ///   `ENGRAM_PLACEMENT=auto` stays `local` as before.
    #[test]
    fn v41_local_host_cache_does_not_deduct_spark_leftovers_for_4_spark_engram() -> Result<()> {
        use crate::cli::EngramPlacementArg;
        use crate::shared::prefix::{HostBudget, HostCachePlacementArg};
        use cuteafd_core::remote_arena::{
            EngramColumnMap, RemoteArenaAccounting, RemoteArenaDecision, RemoteArenaOwner,
            ResolvedEngramPlacement, ResolvedHostCachePlacement, SparkEngramPlan,
            ENGRAM_FP8_ROW_BYTES,
        };

        let dir = tempfile::tempdir()?;
        let memory = [(80usize << 30, 96usize << 30)];
        let four_peers: Vec<std::net::SocketAddr> = (1..=4)
            .map(|i| format!("10.55.0.{i}:19441").parse().unwrap())
            .collect();
        let make_base = || {
            let mut a = args(dir.path());
            a.peers = four_peers.clone();
            a.rtx_expert_layers = LocalLayers::Count(10);
            // Checkpoint max context (1_048_576) + concurrency 64 hits the 32 GiB auto HostCache
            // cap on 128 GiB host RAM (`min(required, min(128 GiB / 4, 32 GiB)) = 32 GiB`).
            a.max_context_tokens = 0;
            a.concurrency = 64;
            a.prefix.host_cache_bytes = HostBudget::Auto;
            a
        };
        let base = make_base();
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), cuteafd_loader_deepseek::FAMILIES)?;
        let fp8_4_map = EngramColumnMap::for_v41(ENGRAM_FP8_ROW_BYTES, 4)?;
        let engram_per_rank = fp8_4_map.per_rank_accounting(4096)?.total_bytes();
        let target_leftover = 49u64 << 30;
        assert!(target_leftover > engram_per_rank, "49 GiB/Spark must fit FP8 Engram (~47.25 GiB/Spark)");
        assert!(
            target_leftover - (8u64 << 30) < engram_per_rank,
            "deducting 8 GiB/Spark HostCache from 49 GiB/Spark must drop below FP8 Engram (~47.25 GiB/Spark)"
        );

        let spark_cap_49g_leftover = {
            let dummy = [(128u64 << 30, 0); 4];
            let spark_layers: Vec<usize> = (10..40).collect();
            let spark_io = spark_model(
                &catalog,
                cuteafd_core::coordinator_programs::v41_live_rows(base.prefill_batch_tokens)
                    .context("live prefill rows")?,
                base.prefill_waves,
                base.resolved_decode_lanes(),
                base.resolved_decode_rows(),
                false,
                base.peers.len(),
            )?
            .ring_bytes(catalog.routed_experts().geometry()?)? as u64;
            let leftovers = families::deepseek_v41::admission::v41_spark_leftover_bytes(
                &catalog,
                &dummy,
                &spark_layers,
                u64::from(base.prefill_waves),
                spark_io,
                &[],
            )?;
            let used = dummy[0].0 - leftovers[0];
            used + target_leftover
        };

        let host_128g = (128u64 << 30, 120u64 << 30);
        let commit = RemoteArenaDecision::Commit;
        let policy = cuteafd_core::memory_policy::MemoryPolicy {
            spark_cap: Some(spark_cap_49g_leftover),
            ..Default::default()
        };
        policy.scoped(|| -> Result<()> {
            // 1 & 2. HOST_CACHE_PLACEMENT=auto (-> local) and explicit local with HOST_CACHE_BYTES=auto (32 GiB):
            //        both ENGRAM_PLACEMENT=auto (with Commit) and ENGRAM_PLACEMENT=spark admit Spark Engram
            //        with ZERO Spark KV deduction and full 32 GiB coordinator-local HostCache intact!
            for hc_mode in [HostCachePlacementArg::Auto, HostCachePlacementArg::Local] {
                for engram_mode in [EngramPlacementArg::Auto, EngramPlacementArg::Spark] {
                    let mut a = make_base();
                    a.prefix.host_cache_placement = hc_mode;
                    a.engram_placement = engram_mode;
                    let admitted = resolve_with_owners_for_host_with_catalog(
                        &a,
                        &memory,
                        no_experts(),
                        Vec::new(),
                        &[0],
                        0,
                        &[],
                        &[],
                        &[],
                        None,
                        &[],
                        host_128g,
                        Some(&commit),
                        Some(&catalog),
                    )?;
                    assert_eq!(admitted.host_cache_decision.resolved, ResolvedHostCachePlacement::Local);
                    assert!(!admitted.spark_host_cache_active());
                    assert_eq!(admitted.spark_kv_grant, None);
                    assert_eq!(admitted.dmabuf_kv_pad_bytes, vec![0]);
                    assert_eq!(admitted.host.prefix_bytes, 32u64 << 30);
                    assert_eq!(admitted.host_ledger.host_budget_bytes, 32u64 << 30);
                    assert_eq!(admitted.host.engram_decision.resolved, ResolvedEngramPlacement::Spark);
                    assert!(admitted.host.spark_engram_active);

                    let plan = admitted
                        .host
                        .spark_remote_arena_plan
                        .as_ref()
                        .expect("4-Spark admission must populate SparkRemoteArenaPlan");
                    assert_eq!(plan.kv.requested_cluster_bytes, 0);
                    assert_eq!(plan.kv.granted_cluster_bytes, 0);
                    assert_eq!(plan.kv.per_rank_grant, None);
                    assert_eq!(plan.kv.per_rank_accounting, RemoteArenaAccounting::default());
                    assert_eq!(plan.kv.per_rank_remaining_bytes, vec![target_leftover; 4]);
                    assert!(plan.engram_granted());
                    assert_eq!(plan.two_phase_grants(), vec![fp8_4_map.per_rank_grant()]);
                    assert_eq!(plan.total_per_rank_accounting.kv_bytes, 0);
                    assert_eq!(plan.total_per_rank_accounting.other_bytes(), 0);
                }
            }

            // 3. HOST_CACHE_PLACEMENT=spark + HOST_CACHE_BYTES=auto (32 GiB = 8 GiB/Spark):
            //    Decision #163 A2 preserved: remote-arena/kv takes 8 GiB/Spark FIRST leaving ~41 GiB/Spark
            //    (< 47.25 GiB/Spark), so ENGRAM_PLACEMENT=auto falls back to local with HostCache reason
            //    and ENGRAM_PLACEMENT=spark refuses fail-closed, with zero coordinator host double-charge!
            let mut spark_hc_auto = make_base();
            spark_hc_auto.prefix.host_cache_placement = HostCachePlacementArg::Spark;
            spark_hc_auto.engram_placement = EngramPlacementArg::Auto;
            let admitted_spark_hc = resolve_with_owners_for_host_with_catalog(
                &spark_hc_auto,
                &memory,
                no_experts(),
                Vec::new(),
                &[0],
                0,
                &[],
                &[],
                &[],
                None,
                &[],
                host_128g,
                Some(&commit),
                Some(&catalog),
            )?;
            assert_eq!(admitted_spark_hc.host_cache_decision.resolved, ResolvedHostCachePlacement::Spark);
            assert!(admitted_spark_hc.spark_host_cache_active());
            let kv_grant = admitted_spark_hc
                .spark_kv_grant
                .expect("HOST_CACHE_PLACEMENT=spark must admit 8 GiB/Spark remote-arena/kv grant");
            assert_eq!(kv_grant.owner, RemoteArenaOwner::Kv);
            assert_eq!(kv_grant.bytes, 8usize << 30);
            assert_eq!(admitted_spark_hc.host.prefix_bytes, 0, "no coordinator double-charge");
            assert_eq!(admitted_spark_hc.host_ledger.host_budget_bytes, 0);
            assert!(admitted_spark_hc.host.owners.iter().all(|o| o.group != "host prefix cache"));
            assert_eq!(admitted_spark_hc.host.engram_decision.resolved, ResolvedEngramPlacement::Local);
            assert!(!admitted_spark_hc.host.spark_engram_active);
            assert!(
                admitted_spark_hc.host.engram_decision.reason.contains("HostCache"),
                "{}",
                admitted_spark_hc.host.engram_decision.reason
            );
            let spark_plan = admitted_spark_hc.host.spark_remote_arena_plan.as_ref().unwrap();
            assert_eq!(spark_plan.kv.requested_cluster_bytes, 32u64 << 30);
            assert_eq!(spark_plan.kv.granted_cluster_bytes, 32u64 << 30);
            assert!(matches!(spark_plan.engram, SparkEngramPlan::Insufficient { .. }));
            assert_eq!(spark_plan.two_phase_grants(), vec![kv_grant]);

            let mut spark_hc_explicit = spark_hc_auto;
            spark_hc_explicit.engram_placement = EngramPlacementArg::Spark;
            let refused = resolve_with_owners_for_host_with_catalog(
                &spark_hc_explicit,
                &memory,
                no_experts(),
                Vec::new(),
                &[0],
                0,
                &[],
                &[],
                &[],
                None,
                &[],
                host_128g,
                Some(&commit),
                Some(&catalog),
            )
            .err()
            .expect("HOST_CACHE_PLACEMENT=spark + ENGRAM_PLACEMENT=spark on 49 GiB/Spark must fail closed");
            let refused_msg = format!("{refused:#}");
            assert!(
                refused_msg.contains("ENGRAM_PLACEMENT=spark refused") && refused_msg.contains("HostCache"),
                "{refused_msg}"
            );

            // 4. HOST_CACHE_PLACEMENT=auto with >= 256 GiB coordinator RAM (full local Engram preload):
            //    ENGRAM_PLACEMENT=auto stays local as before, while local HostCache keeps 32 GiB and
            //    Spark KV stays 0.
            let mut preloaded_auto = make_base();
            preloaded_auto.prefix.host_cache_placement = HostCachePlacementArg::Auto;
            preloaded_auto.engram_placement = EngramPlacementArg::Auto;
            preloaded_auto.mapped_scale_preload_gib = cuteafd_loader_plan::plan::ScalePreloadSetting::Gib(256.0);
            let preloaded = resolve_with_owners_for_host_with_catalog(
                &preloaded_auto,
                &memory,
                no_experts(),
                Vec::new(),
                &[0],
                0,
                &[],
                &[],
                &[],
                None,
                &[],
                (512u64 << 30, 480u64 << 30),
                Some(&commit),
                Some(&catalog),
            )?;
            assert_eq!(preloaded.host_cache_decision.resolved, ResolvedHostCachePlacement::Local);
            assert_eq!(preloaded.host.prefix_bytes, 32u64 << 30);
            assert_eq!(preloaded.host_ledger.host_budget_bytes, 32u64 << 30);
            assert_eq!(preloaded.host.engram_decision.resolved, ResolvedEngramPlacement::Local);
            assert!(!preloaded.host.spark_engram_active);
            assert!(
                preloaded.host.engram_decision.reason.contains("preloaded"),
                "{}",
                preloaded.host.engram_decision.reason
            );
            let preloaded_plan = preloaded.host.spark_remote_arena_plan.as_ref().unwrap();
            assert_eq!(preloaded_plan.kv.granted_cluster_bytes, 0);
            assert_eq!(preloaded_plan.kv.per_rank_grant, None);
            assert!(preloaded_plan.engram_granted());

            // 5. `plan_sparks` does not initiate Spark admission when local layers cover all 40
            //    layers and both Spark Engram and Spark HostCache are inactive.
            let mut local_only = make_base();
            local_only.prefill_batch_tokens = 256;
            local_only.prefill_waves = 2;
            assert!(plan_sparks(&local_only, &catalog, 40, 256, false, false)?.is_none());
            Ok(())
        })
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

    /// Review #1714 condition #3 + RFC #425 R2 §5: offline `cuteafd plan` and live daemon
    /// admission share the ONE `v41_spark_leftover_bytes` path and two-step probe-then-refine
    /// structure (without touching `loader/placement/solve.rs`) and MUST agree on BOTH the
    /// resolved Engram decision AND the exact host owners (`host_ledger`) across:
    /// 1. 4 Sparks + `VISION=spark:0` (Lane B `10.55.1.1:19541` -> rank 0) + `ENGRAM_PLACEMENT=spark`
    ///    (`cuteafd plan` marks `spark (pending live commit)`),
    /// 2. Cell 1 (`1xRTX + 4xSpark`, FP8) + `VISION=spark:0` + `ENGRAM_PLACEMENT=auto` (PR 2
    ///    promotes qualified Cell 1 to `Spark` in BOTH `cuteafd plan` and `cuteafd-daemon`!),
    /// 3. Tight and ample 4-Spark `#568` `HOST_CACHE_PLACEMENT=spark` ordering (`remote-arena/kv`
    ///    strictly first; tight cap falls back `auto` to `Local` with HostCache reason and refuses
    ///    explicit `spark`; ample cap admits BOTH `remote-arena/kv` first and `remote-arena/engram`
    ///    second under `auto`),
    /// 4. Tight Spark vision boundary where placing vision on rank 0 flips `ENGRAM_PLACEMENT=spark`
    ///    from ADMIT (vision off / idle non-expert Spark) to REFUSE in BOTH plan and daemon,
    /// 5. `Onboard::Auto` parity (`rtx_expert_layers = auto` solves the same `onboard_layers`,
    ///    `spark_leftover_bytes`, Engram decision, and host owners in both plan and daemon under
    ///    both explicit `spark` and `auto`).
    #[test]
    fn v41_spark_leftover_daemon_and_plan_parity() -> Result<()> {
        use crate::cli::EngramPlacementArg;
        use crate::shared::prefix::HostCachePlacementArg;
        use cuteafd_core::remote_arena::{
            EngramColumnMap, EngramPlacementMode, HostCachePlacementMode,
            ResolvedEngramPlacement, ENGRAM_FP8_ROW_BYTES, OWNER_V41_ENGRAM_ROW_CACHE,
            OWNER_V41_ENGRAM_UNCACHED_SCRATCH,
        };
        use cuteafd_loader_placement::placement::OnboardSetting;
        use cuteafd_loader::plan::plan as run_plan;
        use cuteafd_loader_plan::{plan::decode_rows::DecodeRowsSetting, plan::layout::LayoutOptions, plan::render as render_plan, plan::ExpertPlacement, plan::MediaMode, plan::PlanOptions};

        let dir = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_v41_snapshot(dir.path());
        let manifest = cuteafd_loader_placement::plan::testing::write_v41_workspaces(dir.path());
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), cuteafd_loader_deepseek::FAMILIES)?;
        let headers: Vec<&cuteafd_loader_io::SafetensorsTensorMetadata> =
            catalog.tensors().iter().map(|t| &t.metadata).collect();
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.path().join("config.json"))?)?;
        let fp8: serde_json::Value =
            serde_json::from_slice(&std::fs::read(manifest.parent().unwrap().join("V41_FP8_AOT.json"))?)?;
        let programs = families::deepseek_v41::owners::NativePrograms::new(&fp8, 188)?;

        // Shared 1x RTX (96 GiB) + 4 Sparks (`ostrich`, `dodo`, `emu`, `kiwi`) + 128 GiB host.
        let host_128g = (128u64 << 30, 120u64 << 30);
        let prefill_rows = 2048u32;
        let prefill_waves = 2u8;
        let decode_lanes = 1u8;
        let decode_rows = 64u32;
        let concurrency = 16u32;
        let prefix_entries = 20usize;
        let rtx_total = 96usize << 30;
        let spark_peers: Vec<std::net::SocketAddr> = [
            "10.55.0.1:19441",
            "10.55.0.2:19441",
            "10.55.0.3:19441",
            "10.55.0.4:19441",
        ]
        .into_iter()
        .map(|s| s.parse().unwrap())
        .collect();

        // Build exact coordinator owners matching `plan/layout/v41.rs` so `Onboard::Auto` solves
        // the exact same RTX onboarding count in both daemon and `cuteafd plan`.
        let mode = families::deepseek_v41::resident::Fp8Head::configured();
        let target_layout = families::deepseek_v41::weight_layout::TargetLayout::from_headers(
            headers.iter().copied(),
            &Default::default(),
            None,
            true,
            mode,
            false,
            false,
        )?;
        let target = programs.target(
            u64::from(decode_rows),
            decode_lanes,
            u64::from(prefill_waves) * u64::from(prefill_rows),
            u64::from(prefill_rows),
            1,
            usize::from(prefill_waves),
            u64::from(concurrency),
            mode,
            true,
        )?;
        let transport = families::deepseek_v41::owners::transports(
            u64::from(decode_rows),
            u64::from(decode_lanes),
            u64::from(prefill_rows),
            4,
            usize::from(prefill_waves),
            cuteafd_core::SparkReplyFormat::Bf16,
        )?;
        let marks = cuteafd_core::prefix::mark_slots_with_host(
            u64::from(concurrency),
            prefix_entries as u64,
            families::deepseek_v41::resident::prefix_mark_bytes(false),
            LayoutOptions::default().mimo_prefix_mark_bytes,
            true,
        );
        let fixed_weights = families::deepseek_v41::owners::target_arena_demands(&target_layout);
        let target_owners =
            families::deepseek_v41::owners::TargetOwners::new(fixed_weights, target, 1, transport, marks)?;
        let startup = vec![families::deepseek_v41::owners::vocabulary_load_phase(
            &target_layout.ranks[0],
            mode,
        )?];
        let (experts, workspace) = families::deepseek_v41::expert_inventory(
            &catalog,
            &manifest,
            u64::from(prefill_rows),
            1,
            188,
            usize::from(prefill_waves),
            u64::from(prefill_waves) * u64::from(prefill_rows),
            u64::from(decode_rows),
            decode_lanes,
            Default::default(), Default::default())?;
        let arch_ctx = cuteafd_loader_placement::placement::ArchContext::coordinator(rtx_total as u64, None).context_bytes;
        let mod_bytes = families::deepseek_v41::admission::MODULE_BYTES;
        let preweight_used = arch_ctx + mod_bytes + cuteafd_loader_placement::placement::reserve::gpu("deepseek_v41");
        let memory = vec![(rtx_total - usize::try_from(preweight_used)?, rtx_total)];

        let canonical_host_owners = |ledger: &cuteafd_core::memory_layout::HostLayout| -> Vec<(String, u64)> {
            let mut entries: Vec<(String, u64)> = ledger
                .items
                .iter()
                .map(|i| (format!("{:?}:{}", i.category, i.group), i.bytes))
                .collect();
            entries.sort();
            entries
        };

        let run_pair = |engram_mode: EngramPlacementMode,
                        hc_mode: HostCachePlacementMode,
                        host_cache_bytes: Option<u64>,
                        vision_mode: MediaMode,
                        vision_peers: Option<&str>,
                        onboard: LocalLayers,
                        spark_cap: Option<u64>|
         -> Result<(Result<cuteafd_loader_plan::plan::PlanReport>, Result<Admitted>)> {
            let plan_opts = PlanOptions {
                vision: vision_mode,
                audio: MediaMode::Off,
                placement: ExpertPlacement::from_spark_ranks(4),
                spark_budget_bytes: spark_cap,
                coordinator_gpu_budget_bytes: rtx_total as u64,
                inventory_host_memory: Some(host_128g),
                layout: Some(LayoutOptions {
                    host_memory: Some(host_128g),
                    host_cache_bytes,
                    rtx_bytes: vec![rtx_total as u64],
                    spark_allocation_budget_bytes: spark_cap,
                    spark_rank_parts: if spark_cap.is_some() {
                        Vec::new()
                    } else {
                        cuteafd_loader_placement::serving_capacity::spark_memory::serving_parts_for(4)
                    },
                    spark_rank_bytes: if spark_cap.is_some() {
                        Vec::new()
                    } else {
                        cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes_for(4)
                    },
                    host_cache_placement: hc_mode,
                    engram_placement: engram_mode,
                    onboard: Some(match onboard {
                        LocalLayers::Auto => OnboardSetting::Auto,
                        LocalLayers::All => OnboardSetting::All,
                        LocalLayers::Count(n) => OnboardSetting::Layers(n),
                    }),
                    prefill_rows: u64::from(prefill_rows),
                    prefill_waves: u64::from(prefill_waves),
                    prefill_lanes: u64::from(prefill_waves),
                    decode_lanes,
                    decode_rows,
                    context_tokens: 262_144,
                    concurrency: u64::from(concurrency),
                    mimo_prefix_entries: prefix_entries as u64,
                    expert_usage: true,
                    native_mtp_layers: 0,
                    physical_sms: Some(188),
                    workspace_manifest: Some(manifest.clone()),
                    ..Default::default()
                }),
                ..Default::default()
            };

            let mut daemon_args = args(dir.path());
            daemon_args.peers = spark_peers.clone();
            daemon_args.rtx_gpus = 1;
            daemon_args.dspark = false;
            daemon_args.prefill_batch_tokens = prefill_rows;
            daemon_args.prefill_waves = prefill_waves;
            daemon_args.prefill_reserve_rows = u32::from(prefill_waves) * prefill_rows;
            daemon_args.decode_lanes = Some(decode_lanes);
            daemon_args.decode_rows = DecodeRowsSetting::explicit(decode_rows);
            daemon_args.concurrency = concurrency;
            daemon_args.max_context_tokens = 262_144;
            daemon_args.prefix.prefix_cache_entries = prefix_entries;
            daemon_args.prefix.host_cache_bytes = match host_cache_bytes {
                None => crate::shared::prefix::HostBudget::Auto,
                Some(bytes) => crate::shared::prefix::HostBudget::Bytes(bytes),
            };
            daemon_args.prefix.host_cache_placement = match hc_mode {
                HostCachePlacementMode::Auto => HostCachePlacementArg::Auto,
                HostCachePlacementMode::Local => HostCachePlacementArg::Local,
                HostCachePlacementMode::Spark => HostCachePlacementArg::Spark,
            };
            daemon_args.engram_placement = match engram_mode {
                EngramPlacementMode::Auto => EngramPlacementArg::Auto,
                EngramPlacementMode::Local => EngramPlacementArg::Local,
                EngramPlacementMode::Spark => EngramPlacementArg::Spark,
            };
            daemon_args.rtx_expert_layers = onboard;
            daemon_args.vision_peers = vision_peers.map(str::to_owned);
            daemon_args.mapped_scale_preload_gib = cuteafd_loader_plan::plan::ScalePreloadSetting::Auto;

            let policy = cuteafd_core::memory_policy::MemoryPolicy {
                spark_cap,
                ..Default::default()
            };
            let plan_res = policy.scoped(|| run_plan(dir.path(), &plan_opts)).map_err(anyhow::Error::from);
            let daemon_res = policy.scoped(|| {
                resolve_with_owners_for_host_with_catalog_policy(
                    &daemon_args,
                    &memory,
                    experts.clone(),
                    workspace.clone(),
                    &[0],
                    0,
                    &target_owners.fixed,
                    &target_layout.ranks,
                    &startup,
                    None,
                    &[preweight_used],
                    host_128g,
                    SparkEngramCommitSelection::Policy,
                    Some(&catalog),
                )
            });
            Ok((plan_res, daemon_res))
        };

        let assert_parity = |label: &str,
                             plan_report: &cuteafd_loader_plan::plan::PlanReport,
                             daemon: &Admitted,
                             expected_resolved: ResolvedEngramPlacement| {
            assert_eq!(
                plan_report.spark_leftover_bytes.as_deref(),
                Some(daemon.spark_leftover_bytes.as_slice()),
                "{label}: spark_leftover_bytes must match byte-for-byte"
            );
            assert_eq!(
                plan_report.spark_remote_arena_plan,
                daemon.host.spark_remote_arena_plan,
                "{label}: SparkRemoteArenaPlan must match exactly"
            );
            let planned_engram = plan_report
                .engram_placement
                .as_ref()
                .expect("V4.1 PlanReport must populate engram_placement");
            assert_eq!(planned_engram.requested, daemon.host.engram_decision.requested, "{label}");
            assert_eq!(planned_engram.resolved, expected_resolved, "{label}");
            assert_eq!(daemon.host.engram_decision.resolved, expected_resolved, "{label}");
            assert_eq!(
                planned_engram.pending_live_commit,
                expected_resolved == ResolvedEngramPlacement::Spark,
                "{label}"
            );
            assert_eq!(
                planned_engram.status,
                if expected_resolved == ResolvedEngramPlacement::Spark {
                    "spark (pending live commit)"
                } else {
                    "local"
                },
                "{label}"
            );
            let rendered = render_plan(plan_report);
            assert!(
                rendered.contains(&format!("engram     {}", planned_engram.status)),
                "{label}: rendered plan missing engram status line:\n{rendered}"
            );
            // Review #1714 (3): assert parity on BOTH Engram decision AND host owners!
            let plan_host = plan_report
                .host_ledger
                .as_ref()
                .expect("V4.1 PlanReport must populate host_ledger");
            let model = spark_model(&catalog, prefill_rows, prefill_waves, decode_lanes,
                decode_rows, catalog.nvfp4().is_some(), daemon.spark_leftover_bytes.len()).unwrap();
            let ring = model.ring_bytes(cuteafd_core::ExpertGeometry::DEEPSEEK_V41).unwrap() as u64;
            let spark_devices = plan_report.memory_layout.as_ref().unwrap().devices.iter()
                .filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Spark);
            let mut active = 0;
            for device in spark_devices {
                let rings = device.items.iter().filter(|i| i.group == "rdma rings").map(|i| i.bytes).collect::<Vec<_>>();
                assert_eq!(rings, [ring], "{label}: rank {}", device.index);
                active += 1;
            }
            assert_eq!(active, daemon.spark_leftover_bytes.len());
            assert_eq!(plan_host.items.iter().filter(|i| i.group == "transport/rdma-rings")
                .map(|i| i.bytes).collect::<Vec<_>>(), [ring * active as u64], "{label}");
            assert_eq!(
                plan_host.host_budget_bytes, daemon.host_ledger.host_budget_bytes,
                "{label}: host_budget_bytes mismatch"
            );
            assert_eq!(
                canonical_host_owners(plan_host),
                canonical_host_owners(&daemon.host_ledger),
                "{label}: host owners mismatch"
            );
            assert_eq!(
                plan_report.solver_placement.as_ref().unwrap().onboard_layers,
                daemon.placement.onboard_layers,
                "{label}: onboard_layers mismatch"
            );
        };

        let plan_refusal = |label: &str, res: Result<cuteafd_loader_plan::plan::PlanReport>| -> String {
            match res {
                Err(err) => format!("{err:#}"),
                Ok(report) => {
                    assert!(
                        !report.fits && !report.placement_supported,
                        "{label}: expected plan refusal, got fits={} placement_supported={}",
                        report.fits,
                        report.placement_supported
                    );
                    report
                        .hints
                        .iter()
                        .map(|h| h.what.as_str())
                        .collect::<Vec<_>>()
                        .join("; ")
                }
            }
        };

        // 1a. Real census 4 Sparks (`ostrich..kiwi`) + VISION=spark:0 + 0 RTX onboarding +
        //     ENGRAM_PLACEMENT=spark: deducting the ~2.67 GB vision tower on rank 0 leaves
        //     ostrich ~325 MB below the 4-Spark Engram demand, so BOTH plan and daemon refuse
        //     with the exact same byte shortfall (protecting against the real-world vision OOM).
        let (plan_zero_onboard, daemon_zero_onboard) = run_pair(
            EngramPlacementMode::Spark,
            HostCachePlacementMode::Auto,
            None,
            MediaMode::Spark(Some(0)),
            Some("10.55.1.1:19541"),
            LocalLayers::Count(0),
            None,
        )?;
        let plan_zero_err = plan_refusal("case1a-zero-onboard", plan_zero_onboard);
        let daemon_zero_err = format!("{:#}", daemon_zero_onboard.err().unwrap());
        assert!(
            plan_zero_err.contains(&daemon_zero_err)
                && daemon_zero_err.contains("ENGRAM_PLACEMENT=spark refused")
                && daemon_zero_err.contains("Spark rank 0"),
            "plan err: {plan_zero_err}\ndaemon err: {daemon_zero_err}"
        );

        // 1b. Real census 4 Sparks + VISION=spark:0 (Lane B 10.55.1.1:19541 -> rank 0) +
        //     4 onboarded layers + ENGRAM_PLACEMENT=spark + HOST_CACHE_PLACEMENT=auto:
        //     BOTH admit with identical leftovers, RemoteArena plan, Engram decision, and host owners!
        let (plan_spark, daemon_spark) = run_pair(
            EngramPlacementMode::Spark,
            HostCachePlacementMode::Auto,
            None,
            MediaMode::Spark(Some(0)),
            Some("10.55.1.1:19541"),
            LocalLayers::Count(4),
            None,
        )?;
        let plan_spark = plan_spark?;
        let daemon_spark = daemon_spark?;
        assert_parity("case1-spark-vision-rank0", &plan_spark, &daemon_spark, ResolvedEngramPlacement::Spark);
        let plan_host_items = &plan_spark.host_ledger.as_ref().unwrap().items;
        assert!(plan_host_items.iter().any(|i| i.group == OWNER_V41_ENGRAM_ROW_CACHE));
        assert!(plan_host_items.iter().any(|i| i.group == OWNER_V41_ENGRAM_UNCACHED_SCRATCH));
        assert!(daemon_spark.spark_leftover_bytes[0] < daemon_spark.spark_leftover_bytes[1]);

        // 2. Qualified Cell 1 (1xRTX + 4xSpark FP8) + VISION=spark:0 + 4 onboarded layers +
        //    ENGRAM_PLACEMENT=auto: PR 2 promotes auto -> Spark in BOTH plan and daemon with
        //    identical leftovers, RemoteArena plan, Engram decision, and pinned host owners!
        let (plan_auto, daemon_auto) = run_pair(
            EngramPlacementMode::Auto,
            HostCachePlacementMode::Auto,
            None,
            MediaMode::Spark(Some(0)),
            Some("10.55.1.1:19541"),
            LocalLayers::Count(4),
            None,
        )?;
        let plan_auto = plan_auto?;
        let daemon_auto = daemon_auto?;
        assert_parity("case2-auto-cell1-promotes-spark", &plan_auto, &daemon_auto, ResolvedEngramPlacement::Spark);
        assert_eq!(plan_auto.spark_leftover_bytes, plan_spark.spark_leftover_bytes);
        assert_eq!(plan_auto.mapped_placement.preloaded_bytes, 0);
        assert_eq!(daemon_auto.host.mapped.preloaded_bytes, 0);

        // 3. Tight 4-Spark cap giving 49 GiB/Spark leftover: HOST_CACHE_PLACEMENT=spark reserves
        //    8 GiB/Spark FIRST (#568), leaving 41 GiB/Spark (< ~47.25 GiB/Spark Engram demand):
        //    - ENGRAM_PLACEMENT=auto falls back to Local with HostCache reason & host_budget_bytes == 0;
        //    - ENGRAM_PLACEMENT=spark refuses fail-closed in BOTH plan and daemon!
        let fp8_4_map = EngramColumnMap::for_v41(ENGRAM_FP8_ROW_BYTES, 4)?;
        let engram_need = fp8_4_map.per_rank_accounting(4096)?.total_bytes();
        let vision_bytes = families::deepseek_v41::admission::v41_spark_vision_bytes_from_headers(
            headers.iter().copied(),
        )?;
        let rings = crate::shared::placement::spark_rings(64 << 20)?;
        let io_bytes = families::deepseek_v41::admission::V41SparkLinks {
            active: true, decode_lanes, decode_rows, bf16: catalog.nvfp4().is_some() }.ring_bytes(prefill_rows, rings)?;
        let all_layers: Vec<usize> = (0..40).collect();
        let dummy_cap = 200u64 << 30;
        let dummy_left = families::deepseek_v41::admission::v41_spark_leftover_bytes(
            &catalog,
            &[(dummy_cap, 0); 4],
            &all_layers,
            u64::from(prefill_waves),
            io_bytes,
            &[],
        )?;
        let used_per_rank = dummy_cap - dummy_left[0];
        let cap_49g_leftover = used_per_rank + (49u64 << 30);

        let (plan_hc_auto, daemon_hc_auto) = run_pair(
            EngramPlacementMode::Auto,
            HostCachePlacementMode::Spark,
            Some(32u64 << 30),
            MediaMode::Off,
            None,
            LocalLayers::Count(0),
            Some(cap_49g_leftover),
        )?;
        let plan_hc_auto = plan_hc_auto?;
        let daemon_hc_auto = daemon_hc_auto?;
        assert_parity("case3-hc-spark-auto", &plan_hc_auto, &daemon_hc_auto, ResolvedEngramPlacement::Local);
        assert_eq!(plan_hc_auto.host_ledger.as_ref().unwrap().host_budget_bytes, 0);
        assert_eq!(daemon_hc_auto.host_ledger.host_budget_bytes, 0);
        assert!(
            daemon_hc_auto.host.engram_decision.reason.contains("HostCache"),
            "expected HostCache shortfall reason: {}",
            daemon_hc_auto.host.engram_decision.reason
        );
        assert_eq!(
            daemon_hc_auto.host.spark_remote_arena_plan.as_ref().unwrap().kv.granted_cluster_bytes,
            32u64 << 30
        );

        // 3b. Ample 4-Spark cap giving 60 GiB/Spark leftover: HOST_CACHE_PLACEMENT=spark reserves
        //     8 GiB/Spark FIRST (Decision #163 A2), leaving 52 GiB/Spark >= ~47.25 GiB/Spark, so
        //     BOTH plan and daemon grant remote-arena/kv (32 GiB) FIRST AND remote-arena/engram
        //     SECOND under ENGRAM_PLACEMENT=auto!
        let cap_60g_leftover = used_per_rank + (60u64 << 30);
        let (plan_hc_ample, daemon_hc_ample) = run_pair(
            EngramPlacementMode::Auto,
            HostCachePlacementMode::Spark,
            Some(32u64 << 30),
            MediaMode::Off,
            None,
            LocalLayers::Count(0),
            Some(cap_60g_leftover),
        )?;
        let plan_hc_ample = plan_hc_ample?;
        let daemon_hc_ample = daemon_hc_ample?;
        assert_parity(
            "case3b-hc-spark-ample-admits-kv-then-engram",
            &plan_hc_ample,
            &daemon_hc_ample,
            ResolvedEngramPlacement::Spark,
        );
        assert_eq!(
            daemon_hc_ample.host.spark_remote_arena_plan.as_ref().unwrap().kv.granted_cluster_bytes,
            32u64 << 30
        );
        assert_eq!(daemon_hc_ample.host_ledger.host_budget_bytes, 0);

        let (plan_hc_spark, daemon_hc_spark) = run_pair(
            EngramPlacementMode::Spark,
            HostCachePlacementMode::Spark,
            Some(32u64 << 30),
            MediaMode::Off,
            None,
            LocalLayers::Count(0),
            Some(cap_49g_leftover),
        )?;
        let plan_hc_err = plan_refusal("case3-hc-spark", plan_hc_spark);
        let daemon_hc_err = format!("{:#}", daemon_hc_spark.err().unwrap());
        assert!(
            plan_hc_err.contains(&daemon_hc_err)
                && daemon_hc_err.contains("ENGRAM_PLACEMENT=spark refused")
                && daemon_hc_err.contains("HostCache"),
            "plan err: {plan_hc_err}\ndaemon err: {daemon_hc_err}"
        );

        // 4. Tight Spark vision boundary: leftover without vision is `engram_need + 1 GiB` (admits
        //    ENGRAM_PLACEMENT=spark), while deducting vision (> 2 GiB) on rank 0 drops rank 0 below
        //    `engram_need` so BOTH plan and daemon refuse fail-closed!
        let cap_vision_boundary = used_per_rank + engram_need + (1u64 << 30);
        assert!(vision_bytes > (1u64 << 30));
        let (plan_no_vis, daemon_no_vis) = run_pair(
            EngramPlacementMode::Spark,
            HostCachePlacementMode::Auto,
            None,
            MediaMode::Off,
            Some("rhea:19541"), // idle 5th Spark outside 4 expert ranks -> 0 deduction on ranks 0..4
            LocalLayers::Count(0),
            Some(cap_vision_boundary),
        )?;
        assert_parity(
            "case4a-vision-off-or-idle-admits",
            &plan_no_vis?,
            &daemon_no_vis?,
            ResolvedEngramPlacement::Spark,
        );
        let (plan_vis_refuse, daemon_vis_refuse) = run_pair(
            EngramPlacementMode::Spark,
            HostCachePlacementMode::Auto,
            None,
            MediaMode::Spark(Some(0)),
            Some("10.55.1.1:19541"),
            LocalLayers::Count(0),
            Some(cap_vision_boundary),
        )?;
        let plan_vis_err = plan_refusal("case4b-vis-refuse", plan_vis_refuse);
        let daemon_vis_err = format!("{:#}", daemon_vis_refuse.err().unwrap());
        assert!(
            plan_vis_err.contains(&daemon_vis_err)
                && daemon_vis_err.contains("ENGRAM_PLACEMENT=spark refused"),
            "plan err: {plan_vis_err}\ndaemon err: {daemon_vis_err}"
        );

        // 5. Onboard::Auto parity: both solve identical onboard_layers > 0, identical leftovers
        //    for `solved_onboard..40`, identical Engram decision, and identical host owners under
        //    both explicit `spark` and promoted `auto`!
        for (label, mode) in [
            ("case5a-onboard-auto-explicit-spark", EngramPlacementMode::Spark),
            ("case5b-onboard-auto-engram-auto", EngramPlacementMode::Auto),
        ] {
            let (plan_onboard_auto, daemon_onboard_auto) = run_pair(
                mode,
                HostCachePlacementMode::Auto,
                None,
                MediaMode::Spark(Some(0)),
                Some("ostrich:19541"),
                LocalLayers::Auto,
                None,
            )?;
            let plan_onboard_auto = plan_onboard_auto?;
            let daemon_onboard_auto = daemon_onboard_auto?;
            assert!(daemon_onboard_auto.placement.onboard_layers > 0);
            assert_parity(
                label,
                &plan_onboard_auto,
                &daemon_onboard_auto,
                ResolvedEngramPlacement::Spark,
            );
        }
        let _ = config;
        Ok(())
    }

    #[test]
    fn explicit_spark_engram_refuses_nonzero_mapped_scale_preload_gib_in_daemon() -> Result<()> {
        let dir = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_v41_snapshot(dir.path());
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), cuteafd_loader_deepseek::FAMILIES)?;
        let mut a = args(dir.path());
        a.peers = vec!["10.55.0.1:19441".parse().unwrap(); 4];
        a.engram_placement = crate::cli::EngramPlacementArg::Spark;
        a.mapped_scale_preload_gib = cuteafd_loader_plan::plan::ScalePreloadSetting::Gib(6.0);
        let memory = vec![(80usize << 30, 96usize << 30)];
        let commit = cuteafd_core::remote_arena::RemoteArenaDecision::Commit;
        let err = resolve_with_owners_for_host_with_catalog(
            &a,
            &memory,
            no_experts(),
            Vec::new(),
            &[0],
            0,
            &[],
            &[],
            &[],
            None,
            &[],
            (512u64 << 30, 480u64 << 30),
            Some(&commit),
            Some(&catalog),
        )
        .err()
        .expect("explicit ENGRAM_PLACEMENT=spark + nonzero mapped_scale_preload_gib must refuse");
        assert_eq!(
            err.downcast_ref::<families::deepseek_v41::admission::SparkEngramPreloadConflict>(),
            Some(&families::deepseek_v41::admission::SparkEngramPreloadConflict {
                preload_cap_bytes: 6u64 << 30,
            })
        );
        Ok(())
    }

    fn write_v41_strided_snapshot(dir: &std::path::Path) -> Result<()> {
        use std::collections::BTreeSet;
        use std::io::{Read, Write};

        cuteafd_loader_placement::plan::testing::write_v41_snapshot(dir);

        let config_path = dir.join("config.json");
        let mut config: serde_json::Value = serde_json::from_slice(&std::fs::read(&config_path)?)?;
        config["engram_storage"] = serde_json::json!({
            "layout": "fp8_row_interleaved_v1",
            "weight_bytes": 256,
            "scale_bytes": 8,
            "tensor_suffix": "strided",
            "parts": {
                "1": [
                    {"tensor": "layers.1.engram.embed.strided_00000", "rows": 128_002_056u64},
                    {"tensor": "layers.1.engram.embed.strided_00001", "rows": 128_002_056u64},
                    {"tensor": "layers.1.engram.embed.strided_00002", "rows": 128_002_056u64}
                ],
                "14": [
                    {"tensor": "layers.14.engram.embed.strided_00000", "rows": 128_005_561u64},
                    {"tensor": "layers.14.engram.embed.strided_00001", "rows": 128_005_561u64},
                    {"tensor": "layers.14.engram.embed.strided_00002", "rows": 128_005_560u64}
                ]
            }
        });
        std::fs::remove_file(&config_path)?;
        std::fs::write(&config_path, serde_json::to_vec(&config)?)?;

        let index_path = dir.join("model.safetensors.index.json");
        let mut index: serde_json::Value = serde_json::from_slice(&std::fs::read(&index_path)?)?;
        let weight_map = index["weight_map"]
            .as_object_mut()
            .context("index weight_map object")?;
        let removed_names = [
            "layers.1.engram.embed.weight",
            "layers.1.engram.embed.scale",
            "layers.14.engram.embed.weight",
            "layers.14.engram.embed.scale",
        ];
        let mut touched_shards = BTreeSet::new();
        for name in removed_names {
            if let Some(shard) = weight_map.remove(name).and_then(|v| v.as_str().map(str::to_owned)) {
                touched_shards.insert(shard);
            }
        }
        // Rewrite only the touched shard headers onto fresh files (never mutate hardlinked template cache).
        for shard in touched_shards {
            let shard_path = dir.join(&shard);
            let mut f = std::fs::File::open(&shard_path)?;
            let mut len_buf = [0u8; 8];
            f.read_exact(&mut len_buf)?;
            let header_len = u64::from_le_bytes(len_buf) as usize;
            let mut header_bytes = vec![0u8; header_len];
            f.read_exact(&mut header_bytes)?;
            drop(f);
            let mut header: serde_json::Map<String, serde_json::Value> =
                serde_json::from_slice(&header_bytes)?;
            for name in removed_names {
                header.remove(name);
            }
            let mut cursor = 0u64;
            for (k, v) in &mut header {
                if k == "__metadata__" {
                    continue;
                }
                let obj = v.as_object_mut().context("tensor header object")?;
                let offsets = obj["data_offsets"].as_array().context("data_offsets")?;
                let len = offsets[1].as_u64().unwrap() - offsets[0].as_u64().unwrap();
                obj.insert(
                    "data_offsets".into(),
                    serde_json::json!([cursor, cursor + len]),
                );
                cursor += len;
            }
            let new_header = serde_json::to_vec(&header)?;
            std::fs::remove_file(&shard_path)?;
            let mut out = std::fs::File::create(&shard_path)?;
            out.write_all(&(new_header.len() as u64).to_le_bytes())?;
            out.write_all(&new_header)?;
            out.set_len(8 + new_header.len() as u64 + cursor)?;
        }

        for (layer, rows_list) in [
            (1usize, [128_002_056u64, 128_002_056, 128_002_056]),
            (14usize, [128_005_561u64, 128_005_561, 128_005_560]),
        ] {
            for (part_idx, rows) in rows_list.into_iter().enumerate() {
                let tensor_name = format!("layers.{layer}.engram.embed.strided_{part_idx:05}");
                let shard = format!("engram-{layer:02}-part-{part_idx:05}.safetensors");
                let bytes = rows * 264;
                let header = serde_json::to_vec(&serde_json::json!({
                    tensor_name.clone(): {
                        "dtype": "U8",
                        "shape": [rows, 264],
                        "data_offsets": [0u64, bytes],
                    }
                }))?;
                let mut out = std::fs::File::create(dir.join(&shard))?;
                out.write_all(&(header.len() as u64).to_le_bytes())?;
                out.write_all(&header)?;
                out.set_len(8 + header.len() as u64 + bytes)?;
                weight_map.insert(tensor_name, serde_json::json!(shard));
            }
        }
        std::fs::remove_file(&index_path)?;
        std::fs::write(&index_path, serde_json::to_vec(&index)?)?;
        Ok(())
    }

    #[test]
    fn explicit_spark_decline_fails_startup_closed() -> Result<()> {
        use crate::shared::remote_arena_session::SparkEngramAttachOutcome;
        use cuteafd_core::remote_arena::{RemoteArenaDecision, ResolvedEngramPlacement};
        use cuteafd_transport::remote_arena::MockRemoteArenaBackend;

        let dir = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_v41_snapshot(dir.path());
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), cuteafd_loader_deepseek::FAMILIES)?;
        let mut a = args(dir.path());
        a.peers = (1..=4)
            .map(|i| format!("10.55.0.{i}:19441").parse().unwrap())
            .collect();
        a.rtx_expert_layers = LocalLayers::Count(10);
        a.engram_placement = crate::cli::EngramPlacementArg::Spark;
        a.mapped_scale_preload_gib = cuteafd_loader_plan::plan::ScalePreloadSetting::Gib(0.0);
        let memory = vec![(80usize << 30, 96usize << 30)];
        let commit = RemoteArenaDecision::Commit;
        let mut pool = resolve_with_owners_for_host_with_catalog(
            &a,
            &memory,
            no_experts(),
            Vec::new(),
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
        assert!(pool.host.spark_engram_active);
        assert_eq!(pool.host.engram_decision.resolved, ResolvedEngramPlacement::Spark);

        let err = super::super::resolve_live_spark_engram_outcome::<MockRemoteArenaBackend>(
            &mut pool,
            SparkEngramAttachOutcome::DeclinedAndReleased {
                reason: "rank 2 THP mmap ENOMEM".into(),
            },
        )
        .err()
        .expect("explicit ENGRAM_PLACEMENT=spark must fail closed on live decline");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("ENGRAM_PLACEMENT=spark refused") && msg.contains("rank 2 THP mmap ENOMEM"),
            "unexpected explicit-spark error: {msg}"
        );
        // Must NOT have silently mutated pool into local fallback.
        assert!(pool.host.spark_engram_active);
        assert_eq!(pool.host.engram_decision.resolved, ResolvedEngramPlacement::Spark);
        Ok(())
    }

    #[test]
    fn auto_incomplete_release_fails_startup_closed() -> Result<()> {
        use crate::shared::remote_arena_session::SparkEngramAttachOutcome;
        use cuteafd_core::remote_arena::{RemoteArenaDecision, ResolvedEngramPlacement};
        use cuteafd_transport::remote_arena::MockRemoteArenaBackend;

        let dir = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_v41_snapshot(dir.path());
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), cuteafd_loader_deepseek::FAMILIES)?;
        let mut a = args(dir.path());
        a.peers = (1..=4)
            .map(|i| format!("10.55.0.{i}:19441").parse().unwrap())
            .collect();
        a.rtx_expert_layers = LocalLayers::Count(10);
        a.engram_placement = crate::cli::EngramPlacementArg::Auto;
        a.mapped_scale_preload_gib = cuteafd_loader_plan::plan::ScalePreloadSetting::Gib(8.0);
        let memory = vec![(80usize << 30, 96usize << 30)];
        let commit = RemoteArenaDecision::Commit;
        let mut pool = resolve_with_owners_for_host_with_catalog(
            &a,
            &memory,
            no_experts(),
            Vec::new(),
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
        assert!(pool.host.spark_engram_active);

        // Both incomplete release and 1,024-row spot-check mismatch arrive as `Fatal` and MUST
        // ALWAYS fail startup closed under `ENGRAM_PLACEMENT=auto` (never fall back to local!).
        for fatal_reason in [
            "incomplete Spark Engram discard_prepopulated release: rank 3 ack timed out",
            "Spark Engram spot-check mismatch at layer 1 row 42",
        ] {
            let err = super::super::resolve_live_spark_engram_outcome::<MockRemoteArenaBackend>(
                &mut pool,
                SparkEngramAttachOutcome::Fatal(anyhow::anyhow!("{fatal_reason}")),
            )
            .err()
            .expect("Fatal Spark Engram outcome must fail startup closed under ENGRAM_PLACEMENT=auto");
            assert!(format!("{err:#}").contains(fatal_reason), "{err:#}");
            assert!(pool.host.spark_engram_active);
            assert_eq!(pool.host.engram_decision.resolved, ResolvedEngramPlacement::Spark);
        }
        Ok(())
    }

    #[test]
    fn auto_fallback_preserves_mapped_only_and_republishes_resolved_settings() -> Result<()> {
        use crate::shared::remote_arena_session::SparkEngramAttachOutcome;
        use cuteafd_core::remote_arena::{
            RemoteArenaDecision, ResolvedEngramPlacement, OWNER_V41_ENGRAM_ROW_CACHE,
            OWNER_V41_ENGRAM_UNCACHED_SCRATCH,
        };
        use cuteafd_loader_placement::placement::planner::Location;
        use cuteafd_transport::remote_arena::MockRemoteArenaBackend;

        let dir = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_v41_snapshot(dir.path());
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), cuteafd_loader_deepseek::FAMILIES)?;
        let commit = RemoteArenaDecision::Commit;
        let host_128g = (128u64 << 30, 120u64 << 30);
        let decline_reason = "Spark rank 1 THP mmap ENOMEM during SparkNestPush";

        // Cover BOTH 1x RTX (fallback runs AFTER `adopt_measured`) AND 2x RTX (fallback runs
        // BEFORE `adopt_measured`, followed by `adopt_measured` matching `distributed.rs`)!
        for rtx_gpus in [1usize, 2usize] {
            let mut a = args(dir.path());
            a.rtx_gpus = rtx_gpus as u32;
            a.peers = (1..=4)
                .map(|i| format!("10.55.0.{i}:19441").parse().unwrap())
                .collect();
            a.rtx_expert_layers = LocalLayers::Count(10);
            a.engram_placement = crate::cli::EngramPlacementArg::Auto;
            // Nonzero scale preload cap (8 GiB > 5.72 GiB FP8 scale size) proves fallback stays
            // strictly mapped-only (`preloaded_bytes == 0`) instead of reviving uncharged preload.
            a.mapped_scale_preload_gib = cuteafd_loader_plan::plan::ScalePreloadSetting::Gib(8.0);
            let memory = vec![(80usize << 30, 96usize << 30); rtx_gpus];
            let deferred = vec![0u64; rtx_gpus];

            let (mut pool, initial_facts) = cuteafd_bench::context::capture_resolved(|| {
                resolve_with_owners_for_host_with_catalog(
                    &a,
                    &memory,
                    no_experts(),
                    Vec::new(),
                    &deferred,
                    usize::from(rtx_gpus == 2),
                    &[],
                    &[],
                    &[],
                    None,
                    &[],
                    host_128g,
                    Some(&commit),
                    Some(&catalog),
                )
            });
            let mut pool = pool?;
            let mut ctx = cuteafd_bench::context::ServerContext::default();
            ctx.require_resolved("engram-placement");
            initial_facts.apply(&mut ctx);
            assert_eq!(
                ctx.settings
                    .iter()
                    .find(|s| s.name == "engram-placement")
                    .and_then(|s| s.value.as_deref()),
                Some("spark"),
                "rtx_gpus={rtx_gpus}: initial ResolvedSettings must report spark"
            );
            assert!(pool.host.spark_engram_active);
            assert_eq!(pool.host.mapped.preloaded_bytes, 0);
            let spark_cache_bytes = pool
                .host_ledger
                .items
                .iter()
                .find(|i| i.group == OWNER_V41_ENGRAM_ROW_CACHE)
                .expect("Spark Engram RowCache item")
                .bytes;
            let spark_resident_before = pool.host_ledger.resident_bytes;
            assert!(pool
                .host_ledger
                .items
                .iter()
                .any(|i| i.group == OWNER_V41_ENGRAM_UNCACHED_SCRATCH));

            let measured = vec![backing::Sample {
                rounding: cuteafd_ffi::memory_ledger::Granularity { tail: 64 << 20, ..Default::default() },
                arenas: 0,
                unattributed: 32 << 20,
            }; rtx_gpus];
            let dmabuf = pool.spark_host_cache_active();
            let slots = a.concurrency as u64;
            let retained = a.resolved_prefix_entries() as u64;

            if rtx_gpus == 1 {
                // 1x RTX: `adopt_measured_pool` runs BEFORE `resolve_live_spark_engram_outcome`.
                let adopted = families::deepseek_v41::admission::adopt_measured(
                    &pool.config,
                    rtx_gpus,
                    slots,
                    retained,
                    a.tp2_attention,
                    pool.maximum_pool_tokens,
                    &mut pool.solved,
                    |groups| backing::price(&measured, slots as usize, groups, a.tp2_attention, dmabuf),
                )?;
                let groups = usize::try_from(adopted.groups)?;
                pool.pages = [groups, groups, groups, 2 * groups];
                pool.cache_bytes = adopted
                    .bytes
                    .iter()
                    .map(|&b| usize::try_from(b).unwrap())
                    .collect();
                pool.placement.pool_tokens = pool.solved.pool_tokens;
            }

            let pages_before = pool.pages;
            let cache_bytes_before = pool.cache_bytes.clone();
            let global_bytes_before = pool.global_bytes;
            let pool_tokens_before = pool.placement.pool_tokens;
            let onboard_before = pool.placement.onboard_layers;
            let expert_ranges_before = pool.placement.expert_ranges.clone();
            let spark_kv_grant_before = pool.spark_kv_grant;
            let dmabuf_pad_before = pool.dmabuf_kv_pad_bytes.clone();
            let host_budget_before = pool.host_ledger.host_budget_bytes;

            let (session_res, fallback_facts) = cuteafd_bench::context::capture_resolved(|| {
                super::super::resolve_live_spark_engram_outcome::<MockRemoteArenaBackend>(
                    &mut pool,
                    SparkEngramAttachOutcome::DeclinedAndReleased {
                        reason: decline_reason.into(),
                    },
                )
            });
            assert!(
                session_res?.is_none(),
                "rtx_gpus={rtx_gpus}: auto fallback must return Ok(None) local session"
            );

            // 1. Mapped-only invariants (`preloaded_bytes == 0`, fallback reason recorded).
            assert_eq!(pool.host.mapped.preloaded, 0);
            assert_eq!(pool.host.mapped.preloaded_bytes, 0);
            assert!(
                pool.host.mapped.reason.contains(decline_reason),
                "rtx_gpus={rtx_gpus}: mapped.reason={}",
                pool.host.mapped.reason
            );
            assert!(!pool.host.spark_engram_active);
            assert_eq!(pool.host.engram_decision.resolved, ResolvedEngramPlacement::Local);
            assert!(pool.host.engram_decision.reason.contains(decline_reason));

            // 2. Exact `host_ledger` invariants (`other_bytes == 0`, scratch dropped, local
            //    unpinned RowCache <= Spark THP RowCache, resident_bytes strictly reduced).
            assert!(
                !pool
                    .host_ledger
                    .items
                    .iter()
                    .any(|i| i.group == OWNER_V41_ENGRAM_UNCACHED_SCRATCH),
                "rtx_gpus={rtx_gpus}: pinned scratch owner must be dropped on fallback"
            );
            assert!(
                pool.host_ledger
                    .items
                    .iter()
                    .all(|i| !i.group.eq_ignore_ascii_case("other")),
                "rtx_gpus={rtx_gpus}: host_ledger must have zero 'other' owner"
            );
            let local_cache_item = pool
                .host_ledger
                .items
                .iter()
                .find(|i| i.group == OWNER_V41_ENGRAM_ROW_CACHE)
                .expect("local fallback must retain RowCache owner");
            assert!(
                local_cache_item.bytes <= spark_cache_bytes,
                "rtx_gpus={rtx_gpus}: local RowCache {} B must be <= Spark RowCache {} B",
                local_cache_item.bytes,
                spark_cache_bytes
            );
            let row_cache_owner = pool
                .host
                .owners
                .iter()
                .find(|o| o.group == OWNER_V41_ENGRAM_ROW_CACHE)
                .expect("host.owners RowCache");
            assert_eq!(row_cache_owner.location, Location::HOST);
            assert_eq!(row_cache_owner.bytes, local_cache_item.bytes);
            assert!(pool.host_ledger.resident_bytes < spark_resident_before);
            assert_eq!(pool.host_ledger.shortfall_bytes, 0);
            assert_eq!(pool.host_ledger.host_budget_bytes, host_budget_before);

            // 3. Accepted GPU/expert/KV grants stay 100% fixed!
            assert_eq!(pool.pages, pages_before);
            assert_eq!(pool.cache_bytes, cache_bytes_before);
            assert_eq!(pool.global_bytes, global_bytes_before);
            assert_eq!(pool.placement.pool_tokens, pool_tokens_before);
            assert_eq!(pool.placement.onboard_layers, onboard_before);
            assert_eq!(pool.placement.expert_ranges, expert_ranges_before);
            assert_eq!(pool.spark_kv_grant, spark_kv_grant_before);
            assert_eq!(pool.dmabuf_kv_pad_bytes, dmabuf_pad_before);

            // 4. `ResolvedSettings` republished `engram-placement = local` before readiness!
            fallback_facts.apply(&mut ctx);
            assert_eq!(ctx.validate_resolved(), Ok(()));
            let resolved_engram = ctx
                .settings
                .iter()
                .find(|s| s.name == "engram-placement")
                .expect("engram-placement resolved setting");
            assert_eq!(resolved_engram.source, "resolved");
            assert_eq!(resolved_engram.value.as_deref(), Some("local"));

            if rtx_gpus == 2 {
                // 2x RTX: `adopt_measured_pool` runs AFTER `resolve_live_spark_engram_outcome`
                // (`distributed.rs:556`) and must re-evaluate the fallback facts cleanly!
                let adopted = families::deepseek_v41::admission::adopt_measured(
                    &pool.config,
                    rtx_gpus,
                    slots,
                    retained,
                    a.tp2_attention,
                    pool.maximum_pool_tokens,
                    &mut pool.solved,
                    |groups| backing::price(&measured, slots as usize, groups, a.tp2_attention, dmabuf),
                )?;
                assert!(adopted.pages > 0);
            }
        }
        Ok(())
    }

    #[test]
    fn engram_warm_planner_and_daemon_admission_parity_on_1xrtx_4xspark() -> Result<()> {
        use cuteafd_core::remote_arena::{EngramPlacementMode, ResolvedEngramPlacement};
        use cuteafd_loader_placement::placement::OnboardSetting;
        use cuteafd_loader_plan::{plan::layout::LayoutOptions, plan::ExpertPlacement, plan::MediaMode, plan::PlanInput, plan::PlanOptions};

        let dir = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_v41_snapshot(dir.path());
        let manifest = cuteafd_loader_placement::plan::testing::write_v41_workspaces(dir.path());
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), cuteafd_loader_deepseek::FAMILIES)?;
        let host_128g = (128u64 << 30, 120u64 << 30);

        let mut a = args(dir.path());
        a.peers = (1..=4)
            .map(|i| format!("10.55.0.{i}:19441").parse().unwrap())
            .collect();
        a.rtx_expert_layers = LocalLayers::Count(4);
        a.engram_placement = crate::cli::EngramPlacementArg::Auto;
        a.engram_warm = true;

        // 1. Daemon admission under `ENGRAM_PLACEMENT=auto` + `ENGRAM_WARM=on`:
        //    must keep Engram local with the exact ENGRAM_WARM reason.
        let memory = vec![(80usize << 30, 96usize << 30)];
        let commit = cuteafd_core::remote_arena::RemoteArenaDecision::Commit;
        let admitted = resolve_with_owners_for_host_with_catalog(
            &a,
            &memory,
            no_experts(),
            Vec::new(),
            &[0],
            0,
            &[],
            &[],
            &[],
            None,
            &[],
            host_128g,
            Some(&commit),
            Some(&catalog),
        )?;
        assert_eq!(admitted.host.engram_decision.requested, EngramPlacementMode::Auto);
        assert_eq!(admitted.host.engram_decision.resolved, ResolvedEngramPlacement::Local);
        assert!(!admitted.host.spark_engram_active);
        assert!(
            admitted.host.engram_decision.reason.contains("ENGRAM_WARM=on"),
            "unexpected daemon reason: {}",
            admitted.host.engram_decision.reason
        );

        let build_plan = |engram_mode: EngramPlacementMode, engram_warm: bool| {
            let opts = PlanOptions {
                vision: MediaMode::Off,
                audio: MediaMode::Off,
                placement: ExpertPlacement::from_spark_ranks(4),
                coordinator_gpu_budget_bytes: 96u64 << 30,
                inventory_host_memory: Some(host_128g),
                layout: Some(LayoutOptions {
                    host_memory: Some(host_128g),
                    rtx_bytes: vec![96u64 << 30],
                    spark_rank_parts:
                        cuteafd_loader_placement::serving_capacity::spark_memory::serving_parts_for(4),
                    spark_rank_bytes:
                        cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes_for(4),
                    engram_placement: engram_mode,
                    engram_warm,
                    onboard: Some(OnboardSetting::Layers(4)),
                    prefill_rows: 2048,
                    prefill_waves: 2,
                    prefill_lanes: 2,
                    decode_lanes: 1,
                    decode_rows: 64,
                    context_tokens: 262_144,
                    concurrency: 16,
                    mimo_prefix_entries: 20,
                    expert_usage: true,
                    native_mtp_layers: 0,
                    physical_sms: Some(188),
                    workspace_manifest: Some(manifest.clone()),
                    ..Default::default()
                }),
                ..Default::default()
            };
            cuteafd_loader::plan::plan(dir.path(), &opts)
        };

        // 2. `cuteafd plan` layout with `engram_warm: true` on the identical 1xRTX + 4xSpark
        //    FP8 topology MUST agree identically with the serving daemon (`Local`, same reason,
        //    not pending Spark Engram live commit), whereas `engram_warm: false` resolves to `Spark`!
        let planned_warm = build_plan(EngramPlacementMode::Auto, true)?;
        let planned_warm_decision = planned_warm
            .engram_placement
            .as_ref()
            .expect("V4.1 plan must carry engram_placement decision");
        assert_eq!(planned_warm_decision.resolved, admitted.host.engram_decision.resolved);
        assert_eq!(planned_warm_decision.reason, admitted.host.engram_decision.reason);
        assert!(!planned_warm_decision.pending_live_commit);
        assert_eq!(planned_warm_decision.status, "local");

        let planned_cold = build_plan(EngramPlacementMode::Auto, false)?;
        let planned_cold_decision = planned_cold
            .engram_placement
            .as_ref()
            .expect("V4.1 plan must carry engram_placement decision");
        assert_eq!(planned_cold_decision.resolved, ResolvedEngramPlacement::Spark);
        assert!(planned_cold_decision.pending_live_commit);
        assert_eq!(planned_cold_decision.status, "spark (pending live commit)");

        // 3. Explicit `ENGRAM_PLACEMENT=spark` + `ENGRAM_WARM=on` refuses placement in BOTH planner & daemon.
        let conflict_plan = build_plan(EngramPlacementMode::Spark, true)?;
        assert!(!conflict_plan.fits);
        assert!(!conflict_plan.placement_supported);
        assert!(
            conflict_plan.hints.iter().any(|h| {
                h.what
                    .contains("ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on")
            }),
            "expected ENGRAM_WARM conflict refusal hint, got: {:?}",
            conflict_plan.hints
        );
        let mut conflict_args = a;
        conflict_args.engram_placement = crate::cli::EngramPlacementArg::Spark;
        assert!(resolve_with_owners_for_host_with_catalog(
            &conflict_args,
            &memory,
            no_experts(),
            Vec::new(),
            &[0],
            0,
            &[],
            &[],
            &[],
            None,
            &[],
            host_128g,
            Some(&commit),
            Some(&catalog),
        )
        .is_err());
        Ok(())
    }

    #[test]
    fn engram_auto_promotes_feasible_cells_and_warns_on_unverified_topologies() -> Result<()> {
        use cuteafd_core::remote_arena::{
            EngramPlacementMode, ResolvedEngramPlacement, SparkEngramPlan,
            OWNER_V41_ENGRAM_ROW_CACHE, OWNER_V41_ENGRAM_UNCACHED_SCRATCH,
        };
        use cuteafd_core::unqualified_work::{
            format_unqualified_work, UNQUALIFIED_WORK_MARKER, UNQUALIFIED_WORK_TARGET,
        };
        use cuteafd_loader_deepseek::placement::families::deepseek_v41::admission::UNVERIFIED_AUTO_ENGRAM_DETAIL;
        use cuteafd_loader_placement::placement::OnboardSetting;
        use cuteafd_loader_plan::{plan::layout::LayoutOptions, plan::ExpertPlacement, plan::MediaMode, plan::PlanInput, plan::PlanOptions};
        use std::collections::BTreeMap;
        use std::sync::{Arc, Mutex};
        use tracing::field::{Field, Visit};
        use tracing::span::{Attributes, Id, Record};
        use tracing::{Event, Level, Metadata, Subscriber};

        #[derive(Debug)]
        struct RecordedEvent {
            level: Level,
            fields: BTreeMap<String, String>,
        }
        struct Recorder<'a>(&'a mut BTreeMap<String, String>);
        impl Visit for Recorder<'_> {
            fn record_str(&mut self, field: &Field, value: &str) {
                self.0.insert(field.name().to_owned(), value.to_owned());
            }
            fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                self.0
                    .insert(field.name().to_owned(), format!("{value:?}"));
            }
        }
        struct Capture(Arc<Mutex<Vec<RecordedEvent>>>);
        impl Subscriber for Capture {
            fn enabled(&self, metadata: &Metadata<'_>) -> bool {
                metadata.target() == UNQUALIFIED_WORK_TARGET
            }
            fn new_span(&self, _: &Attributes<'_>) -> Id {
                Id::from_u64(1)
            }
            fn record(&self, _: &Id, _: &Record<'_>) {}
            fn record_follows_from(&self, _: &Id, _: &Id) {}
            fn event(&self, event: &Event<'_>) {
                if event.metadata().target() != UNQUALIFIED_WORK_TARGET {
                    return;
                }
                let mut fields = BTreeMap::new();
                event.record(&mut Recorder(&mut fields));
                self.0.lock().unwrap().push(RecordedEvent {
                    level: *event.metadata().level(),
                    fields,
                });
            }
            fn enter(&self, _: &Id) {}
            fn exit(&self, _: &Id) {}
        }

        // Hold a single shared multi-dispatcher helper for tracing capture.
        let capture = |f: &mut dyn FnMut()| -> Vec<RecordedEvent> {
            let events = Arc::new(Mutex::new(Vec::new()));
            cuteafd_core::test_tracing::with_default(Capture(Arc::clone(&events)), || {
                f();
            });
            let seen = std::mem::take(&mut *events.lock().unwrap());
            seen
        };

        let fp8_dir = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_v41_snapshot(fp8_dir.path());
        let fp8_manifest = cuteafd_loader_placement::plan::testing::write_v41_workspaces(fp8_dir.path());
        let fp8_catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(fp8_dir.path(), cuteafd_loader_deepseek::FAMILIES)?;
        let fp8_plan_input = cuteafd_loader::plan::open(fp8_dir.path())?;

        let strided_dir = tempfile::tempdir()?;
        write_v41_strided_snapshot(strided_dir.path())?;
        let strided_manifest = cuteafd_loader_placement::plan::testing::write_v41_workspaces(strided_dir.path());
        let strided_catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(strided_dir.path(), cuteafd_loader_deepseek::FAMILIES)?;
        assert!(strided_catalog.config().strided_engram());
        let strided_plan_input = cuteafd_loader::plan::open(strided_dir.path())?;

        let nvfp4_dir = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_v41_nvfp4_snapshot(nvfp4_dir.path());
        let nvfp4_manifest = cuteafd_loader_placement::plan::testing::write_v41_workspaces(nvfp4_dir.path());
        let nvfp4_catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(nvfp4_dir.path(), cuteafd_loader_deepseek::FAMILIES)?;
        let nvfp4_plan_input = cuteafd_loader::plan::open(nvfp4_dir.path())?;
        // Prove the real Spark Remote Engram load-plan & worker catalog path works on ModelOpt NVFP4
        // checkpoints (which store standard paired 264 B/row FP8 Engram tables).
        let nvfp4_worker_engram_catalog =
            cuteafd_loader_placement::read_official_v41_engram_catalog(nvfp4_dir.path())?;
        assert_eq!(nvfp4_worker_engram_catalog.engram_row_bytes()?, 264);
        let nvfp4_load_plan = crate::shared::memory::push_engram::EngramLoadCoordinatorPlan::for_v41(
            nvfp4_dir.path(),
            &nvfp4_catalog,
            6,
        )?;
        assert_eq!(nvfp4_load_plan.column_map.num_ranks(), 6);
        assert_eq!(nvfp4_load_plan.column_map.row_bytes(), 264);

        let host_128g = (128u64 << 30, 120u64 << 30);
        let host_512g = (512u64 << 30, 480u64 << 30);

        let run_daemon_auto = |label: &str,
                               snapshot: &std::path::Path,
                               catalog: &cuteafd_loader_placement::OfficialV41Catalog,
                               rtx_gpus: usize,
                               rtx_card_bytes: usize,
                               spark_ranks: usize,
                               host_memory: (u64, u64),
                               preload_setting: cuteafd_loader_plan::plan::ScalePreloadSetting,
                               spark_cap: Option<u64>|
         -> Result<(Admitted, Vec<RecordedEvent>)> {
            let mut a = args(snapshot);
            a.rtx_gpus = rtx_gpus as u32;
            a.peers = (1..=spark_ranks)
                .map(|i| format!("10.55.0.{i}:19441").parse().unwrap())
                .collect();
            a.rtx_expert_layers = if spark_ranks == 0 {
                LocalLayers::All
            } else if rtx_card_bytes <= (32usize << 30) {
                LocalLayers::Count(0)
            } else {
                LocalLayers::Count(4)
            };
            a.prefill_batch_tokens = 2048;
            a.prefill_waves = 2;
            a.decode_lanes = Some(1);
            a.decode_rows = cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting::explicit(64);
            a.engram_placement = crate::cli::EngramPlacementArg::Auto;
            a.mapped_scale_preload_gib = preload_setting;
            let free = rtx_card_bytes.saturating_sub(4usize << 30);
            let memory = vec![(free, rtx_card_bytes); rtx_gpus];
            let deferred = vec![0u64; rtx_gpus];
            let policy = cuteafd_core::memory_policy::MemoryPolicy {
                spark_cap,
                ..Default::default()
            };
            let mut out = None;
            let events = capture(&mut || {
                out = Some(
                    policy
                        .scoped(|| {
                            resolve_with_owners_for_host_with_catalog_policy(
                                &a,
                                &memory,
                                no_experts(),
                                Vec::new(),
                                &deferred,
                                0,
                                &[],
                                &[],
                                &[],
                                None,
                                &[],
                                host_memory,
                                SparkEngramCommitSelection::Policy,
                                Some(catalog),
                            )
                        })
                        .with_context(|| {
                            format!("auto policy cell {label} ({rtx_gpus}xRTX+{spark_ranks}xSpark)")
                        }),
                );
            });
            Ok((out.unwrap()?, events))
        };

        let run_plan_auto = |plan_input: &PlanInput,
                             manifest: &std::path::Path,
                             rtx_gpus: usize,
                             rtx_card_bytes: u64,
                             spark_ranks: usize,
                             preload_policy: cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy,
                             engram_mode: EngramPlacementMode,
                             spark_cap: Option<u64>|
         -> Result<(cuteafd_loader_plan::plan::PlanReport, Vec<RecordedEvent>)> {
            let opts = PlanOptions {
                vision: MediaMode::Off,
                audio: MediaMode::Off,
                placement: ExpertPlacement::from_spark_ranks(spark_ranks),
                spark_budget_bytes: spark_cap,
                coordinator_gpu_budget_bytes: rtx_card_bytes,
                inventory_host_memory: Some(host_128g),
                mapped_scale_preload: preload_policy,
                layout: Some(LayoutOptions {
                    host_memory: Some(host_128g),
                    rtx_bytes: vec![rtx_card_bytes; rtx_gpus],
                    spark_allocation_budget_bytes: spark_cap,
                    spark_rank_parts: if spark_cap.is_some() {
                        Vec::new()
                    } else {
                        cuteafd_loader_placement::serving_capacity::spark_memory::serving_parts_for(spark_ranks)
                    },
                    spark_rank_bytes: if spark_cap.is_some() {
                        Vec::new()
                    } else {
                        cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes_for(spark_ranks)
                    },
                    engram_placement: engram_mode,
                    onboard: Some(if spark_ranks == 0 {
                        OnboardSetting::All
                    } else if rtx_card_bytes <= (32u64 << 30) {
                        OnboardSetting::Layers(0)
                    } else {
                        OnboardSetting::Layers(4)
                    }),
                    prefill_rows: 2048,
                    prefill_waves: 2,
                    prefill_lanes: 2,
                    decode_lanes: 1,
                    decode_rows: 64,
                    context_tokens: 262_144,
                    concurrency: 16,
                    mimo_prefix_entries: 20,
                    expert_usage: true,
                    native_mtp_layers: 0,
                    physical_sms: Some(if rtx_card_bytes <= (32u64 << 30) { 170 } else { 188 }),
                    workspace_manifest: Some(manifest.to_path_buf()),
                    ..Default::default()
                }),
                ..Default::default()
            };
            let policy = cuteafd_core::memory_policy::MemoryPolicy {
                spark_cap,
                ..Default::default()
            };
            let mut out = None;
            let events = capture(&mut || {
                out = Some(policy.scoped(|| plan_input.plan(&opts)));
            });
            Ok((out.unwrap()?, events))
        };

        let card_96g = 96usize << 30;
        let card_32g = 32usize << 30;
        let preload_auto = cuteafd_loader_plan::plan::ScalePreloadSetting::Auto;
        let preload_policy_auto = cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::Auto;

        // 1. Hardware-verified Cell 1 (1xRTX 96 GB + 4xSpark, FP8 and StridedPLE): default build
        //    promotes ENGRAM_PLACEMENT=auto -> Spark silently (0 [UNQUALIFIED_WORK] warnings) in
        //    BOTH daemon and offline `cuteafd plan`!
        for (label, dir, manifest, catalog, plan_input) in [
            ("cell1-fp8-1x4", fp8_dir.path(), fp8_manifest.as_path(), &fp8_catalog, &fp8_plan_input),
            ("cell1-strided-1x4", strided_dir.path(), strided_manifest.as_path(), &strided_catalog, &strided_plan_input),
        ] {
            let (daemon, daemon_evs) =
                run_daemon_auto(label, dir, catalog, 1, card_96g, 4, host_128g, preload_auto, None)?;
            assert_eq!(
                daemon.host.engram_decision.resolved,
                ResolvedEngramPlacement::Spark,
                "default build must promote ENGRAM_PLACEMENT=auto to Spark on {label}: {}",
                daemon.host.engram_decision.reason
            );
            assert!(daemon.host.spark_engram_active, "{label}");
            assert_eq!(daemon.host.mapped.preloaded_bytes, 0, "{label}");
            assert!(daemon.host.engram_unqualified_warning.is_none(), "{label}");
            assert!(daemon_evs.is_empty(), "{label} must emit 0 warnings: {daemon_evs:?}");
            assert!(daemon.host_ledger.items.iter().any(|i| i.group == OWNER_V41_ENGRAM_ROW_CACHE));
            assert!(daemon.host_ledger.items.iter().any(|i| i.group == OWNER_V41_ENGRAM_UNCACHED_SCRATCH));

            let (plan_report, plan_evs) =
                run_plan_auto(plan_input, manifest, 1, card_96g as u64, 4, preload_policy_auto, EngramPlacementMode::Auto, None)?;
            let planned = plan_report
                .engram_placement
                .as_ref()
                .unwrap_or_else(|| panic!("{label}: missing planned engram; hints={:?}", plan_report.hints));
            assert_eq!(planned.resolved, ResolvedEngramPlacement::Spark, "{label} plan");
            assert_eq!(planned.status, "spark (pending live commit)", "{label} plan");
            assert!(planned.pending_live_commit, "{label} plan");
            assert!(plan_evs.is_empty(), "{label} plan must emit 0 speculative warnings: {plan_evs:?}");
            assert!(plan_report.unqualified_work_warnings.is_empty(), "{label} plan warnings");
            let emitted = capture(&mut || plan_report.emit_unqualified_work_warnings());
            assert!(emitted.is_empty(), "{label} verified plan emit must produce 0 warnings: {emitted:?}");
            assert!(
                !plan_report
                    .memory_layout
                    .as_ref()
                    .unwrap()
                    .notes
                    .iter()
                    .any(|n| n.contains("[UNQUALIFIED_WORK]")),
                "{label} plan must not emit [UNQUALIFIED_WORK] note"
            );
        }

        // 2. All other feasible topologies/card classes (2x4, 1x6, 2x6 max on real 121 GiB Sparks;
        //    1x3 with spacious 170 GiB synthetic Sparks; ModelOpt NVFP4 on 1x4@140G and 2x6 real
        //    121G; and 32 GB card class on 1x4 with --vision off) ALSO promote
        //    ENGRAM_PLACEMENT=auto -> Spark in BOTH daemon and `cuteafd plan`, carrying a
        //    structured [UNQUALIFIED_WORK] warning emitted ONLY by the final caller (0 speculative
        //    events during admission/planning, 1 event when emitted)!
        for (label, dir, manifest, catalog, plan_input, rtx, card_bytes, sparks, spark_cap, expected_cell) in [
            ("fp8-2x4", fp8_dir.path(), fp8_manifest.as_path(), &fp8_catalog, &fp8_plan_input, 2, card_96g, 4, None, "2xRTX+4xSpark/fp8"),
            ("strided-2x4", strided_dir.path(), strided_manifest.as_path(), &strided_catalog, &strided_plan_input, 2, card_96g, 4, None, "2xRTX+4xSpark/strided-ple"),
            ("fp8-1x6", fp8_dir.path(), fp8_manifest.as_path(), &fp8_catalog, &fp8_plan_input, 1, card_96g, 6, None, "1xRTX+6xSpark/fp8"),
            ("fp8-2x6-max", fp8_dir.path(), fp8_manifest.as_path(), &fp8_catalog, &fp8_plan_input, 2, card_96g, 6, None, "2xRTX+6xSpark/fp8"),
            ("strided-2x6-max", strided_dir.path(), strided_manifest.as_path(), &strided_catalog, &strided_plan_input, 2, card_96g, 6, None, "2xRTX+6xSpark/strided-ple"),
            ("fp8-1x3-spacious", fp8_dir.path(), fp8_manifest.as_path(), &fp8_catalog, &fp8_plan_input, 1, card_96g, 3, Some(170u64 << 30), "1xRTX+3xSpark/fp8"),
            ("nvfp4-1x4-spacious", nvfp4_dir.path(), nvfp4_manifest.as_path(), &nvfp4_catalog, &nvfp4_plan_input, 1, card_96g, 4, Some(140u64 << 30), "1xRTX+4xSpark/nvfp4"),
            ("nvfp4-2x6-real", nvfp4_dir.path(), nvfp4_manifest.as_path(), &nvfp4_catalog, &nvfp4_plan_input, 2, card_96g, 6, None, "2xRTX+6xSpark/nvfp4"),
            ("fp8-1x4-32gb", fp8_dir.path(), fp8_manifest.as_path(), &fp8_catalog, &fp8_plan_input, 1, card_32g, 4, None, "1xRTX-32gb+4xSpark/fp8"),
        ] {
            let expected_msg = format_unqualified_work(
                "engram_placement",
                "deepseek_v41",
                expected_cell,
                UNVERIFIED_AUTO_ENGRAM_DETAIL,
            );

            let (daemon, daemon_speculative_evs) =
                run_daemon_auto(label, dir, catalog, rtx, card_bytes, sparks, host_128g, preload_auto, spark_cap)?;
            assert_eq!(
                daemon.host.engram_decision.resolved,
                ResolvedEngramPlacement::Spark,
                "{label} daemon reason: {}",
                daemon.host.engram_decision.reason
            );
            assert!(daemon.host.spark_engram_active, "{label}");
            assert_eq!(daemon.host.mapped.preloaded_bytes, 0, "{label}");
            assert!(
                daemon_speculative_evs.is_empty(),
                "{label} daemon admission must defer tracing warn until live attach: {daemon_speculative_evs:?}"
            );
            let daemon_warn = daemon
                .host
                .engram_unqualified_warning
                .as_ref()
                .unwrap_or_else(|| panic!("{label}: missing daemon unqualified warning"));
            assert_eq!(daemon_warn.cell, expected_cell, "{label}");
            assert_eq!(daemon_warn.format(), expected_msg, "{label}");

            let (plan_report, plan_speculative_evs) =
                run_plan_auto(plan_input, manifest, rtx, card_bytes as u64, sparks, preload_policy_auto, EngramPlacementMode::Auto, spark_cap)?;
            let planned = plan_report
                .engram_placement
                .as_ref()
                .unwrap_or_else(|| panic!("{label}: missing planned engram; hints={:?}", plan_report.hints));
            assert_eq!(planned.resolved, ResolvedEngramPlacement::Spark, "{label} plan");
            assert_eq!(planned.status, "spark (pending live commit)", "{label} plan");
            assert!(planned.pending_live_commit, "{label} plan");
            assert_eq!(planned.reason, daemon.host.engram_decision.reason, "{label} reason parity");
            assert!(
                plan_speculative_evs.is_empty(),
                "{label} plan layout must not emit tracing warn inside speculative solve: {plan_speculative_evs:?}"
            );
            assert_eq!(plan_report.unqualified_work_warnings, vec![daemon_warn.clone()], "{label}");
            let plan_evs = capture(&mut || plan_report.emit_unqualified_work_warnings());
            assert_eq!(plan_evs.len(), 1, "{label} plan emit warnings: {plan_evs:?}");
            assert_eq!(plan_evs[0].level, Level::WARN);
            assert_eq!(plan_evs[0].fields.get("marker").map(String::as_str), Some(UNQUALIFIED_WORK_MARKER));
            assert_eq!(plan_evs[0].fields.get("area").map(String::as_str), Some("engram_placement"));
            assert_eq!(plan_evs[0].fields.get("family").map(String::as_str), Some("deepseek_v41"));
            assert_eq!(plan_evs[0].fields.get("cell").map(String::as_str), Some(expected_cell));
            assert_eq!(plan_evs[0].fields.get("message").map(String::as_str), Some(expected_msg.as_str()));
            assert!(
                plan_report
                    .memory_layout
                    .as_ref()
                    .unwrap()
                    .notes
                    .iter()
                    .any(|n| n == &expected_msg),
                "{label} plan notes missing {expected_msg:?}"
            );
        }

        // 3. Insufficient Spark RAM cells naturally stay Local (`SparkEngramPlan::Insufficient`)
        //    in BOTH daemon & plan with ZERO [UNQUALIFIED_WORK] warnings:
        //    - `1xRTX + 3xSpark` (`min`, FP8) on real 121 GiB Sparks (3-way Engram ~62.95 GiB/Spark
        //      does not fit alongside 36 routed MXFP4 layers).
        //    - `1xRTX + 4xSpark` (ModelOpt NVFP4) on real 121 GiB Sparks (36 NVFP4 routed layers
        //      leave < 47.21 GiB/Spark).
        for (label, dir, manifest, catalog, plan_input, rtx, sparks) in [
            ("fp8-1x3-min", fp8_dir.path(), fp8_manifest.as_path(), &fp8_catalog, &fp8_plan_input, 1, 3),
            ("nvfp4-1x4-tight", nvfp4_dir.path(), nvfp4_manifest.as_path(), &nvfp4_catalog, &nvfp4_plan_input, 1, 4),
        ] {
            let (daemon, daemon_evs) =
                run_daemon_auto(label, dir, catalog, rtx, card_96g, sparks, host_128g, preload_auto, None)?;
            assert_eq!(daemon.host.engram_decision.resolved, ResolvedEngramPlacement::Local, "{label}");
            assert!(!daemon.host.spark_engram_active, "{label}");
            assert!(daemon.host.mapped.preloaded_bytes > 0, "{label} auto local scale preload on 128 GiB host");
            assert!(!daemon.host.mapped.tables_preloaded(), "{label}");
            assert!(
                matches!(
                    daemon.host.spark_remote_arena_plan.as_ref().map(|p| &p.engram),
                    Some(SparkEngramPlan::Insufficient { .. })
                ),
                "{label} must stay local due to Insufficient Spark RAM, got: {:?}",
                daemon.host.spark_remote_arena_plan
            );
            assert!(daemon.host.engram_unqualified_warning.is_none(), "{label}");
            assert!(daemon_evs.is_empty(), "{label} Local shortfall must emit 0 warnings: {daemon_evs:?}");

            let (plan_report, plan_evs) =
                run_plan_auto(plan_input, manifest, rtx, card_96g as u64, sparks, preload_policy_auto, EngramPlacementMode::Auto, None)?;
            assert_eq!(plan_report.mapped_placement, daemon.host.mapped, "{label} mapped_placement parity");
            let planned = plan_report
                .engram_placement
                .as_ref()
                .unwrap_or_else(|| panic!("{label}: missing planned engram; hints={:?}", plan_report.hints));
            assert_eq!(planned.resolved, ResolvedEngramPlacement::Local, "{label} plan");
            assert_eq!(planned.status, "local", "{label} plan");
            assert!(!planned.pending_live_commit, "{label} plan");
            assert_eq!(planned.reason, daemon.host.engram_decision.reason, "{label} reason parity");
            assert!(plan_evs.is_empty(), "{label} plan shortfall must emit 0 warnings: {plan_evs:?}");
            assert!(plan_report.unqualified_work_warnings.is_empty(), "{label} plan warnings");
        }

        // 4. 0 Sparks stays Local with "no Spark ranks available" and 0 warnings, and auto-preloads scales on 128 GiB host.
        let (fp8_0, fp8_0_evs) =
            run_daemon_auto("fp8-1x0", fp8_dir.path(), &fp8_catalog, 1, card_96g, 0, host_128g, preload_auto, None)?;
        assert_eq!(fp8_0.host.engram_decision.resolved, ResolvedEngramPlacement::Local);
        assert!(!fp8_0.host.spark_engram_active);
        assert!(fp8_0.host.mapped.preloaded_bytes > 0);
        assert!(!fp8_0.host.mapped.tables_preloaded());
        assert!(fp8_0.host.engram_unqualified_warning.is_none());
        assert!(fp8_0_evs.is_empty());

        // 5. Locked operator #16840 & #1684 MAPPED_SCALE_PRELOAD_GIB rules:
        //    (a) Feasible Spark promotion (`1x4` verified & `2x4` unverified) + scale cap (8 GiB):
        //        Spark offload wins and forces preloaded_bytes == 0.
        let gib = cuteafd_loader_plan::plan::ScalePreloadSetting::Gib;
        let (cell1_scale_cap, cell1_scale_evs) =
            run_daemon_auto("cell1-fp8-scale-cap", fp8_dir.path(), &fp8_catalog, 1, card_96g, 4, host_128g, gib(8.0), None)?;
        assert_eq!(cell1_scale_cap.host.engram_decision.resolved, ResolvedEngramPlacement::Spark);
        assert_eq!(cell1_scale_cap.host.mapped.preloaded_bytes, 0);
        assert!(cell1_scale_cap.host.engram_unqualified_warning.is_none());
        assert!(cell1_scale_evs.is_empty());

        let (fp8_2x4_scale_cap, fp8_2x4_scale_evs) =
            run_daemon_auto("fp8-2x4-scale-cap", fp8_dir.path(), &fp8_catalog, 2, card_96g, 4, host_128g, gib(8.0), None)?;
        assert_eq!(fp8_2x4_scale_cap.host.engram_decision.resolved, ResolvedEngramPlacement::Spark);
        assert_eq!(fp8_2x4_scale_cap.host.mapped.preloaded_bytes, 0);
        assert!(fp8_2x4_scale_cap.host.engram_unqualified_warning.is_some());
        assert!(fp8_2x4_scale_evs.is_empty());

        //    (b) Non-strided naturally staying Local (`1x3` min on real 121 GiB Sparks) + scale cap
        //        (8 GiB): honors local scale preload with 0 [UNQUALIFIED_WORK] warnings!
        let (local_non_strided_scale, local_non_strided_evs) =
            run_daemon_auto("fp8-1x3-scale-cap", fp8_dir.path(), &fp8_catalog, 1, card_96g, 3, host_128g, gib(8.0), None)?;
        assert_eq!(local_non_strided_scale.host.engram_decision.resolved, ResolvedEngramPlacement::Local);
        assert!(local_non_strided_scale.host.mapped.preloaded_bytes > 0);
        assert!(!local_non_strided_scale.host.mapped.tables_preloaded());
        assert!(local_non_strided_evs.is_empty());

        //    (c) Strided naturally staying Local (`1x3` min on real 121 GiB Sparks) + scale cap
        //        (8 GiB) or `auto`: scale-only preload stays 0 with 0 [UNQUALIFIED_WORK] warnings!
        for setting in [gib(8.0), preload_auto] {
            let (local_strided_scale, local_strided_evs) =
                run_daemon_auto("strided-1x3-scale-cap", strided_dir.path(), &strided_catalog, 1, card_96g, 3, host_128g, setting, None)?;
            assert_eq!(local_strided_scale.host.engram_decision.resolved, ResolvedEngramPlacement::Local);
            assert_eq!(local_strided_scale.host.mapped.preloaded_bytes, 0);
            assert!(local_strided_evs.is_empty());
        }

        //    (d) Full-table preload (>= 189 GiB on ample 512 GiB host RAM) keeps auto Local on both
        //        FP8 and StridedPLE (tables_preloaded() == true) with 0 warnings; whereas `auto`
        //        on 512 GiB host NEVER promotes full row tables (only scales when local, Spark wins when Sparks fit).
        for (label, dir, catalog) in [
            ("cell1-fp8-full-preload", fp8_dir.path(), &fp8_catalog),
            ("cell1-strided-full-preload", strided_dir.path(), &strided_catalog),
            ("unverified-2x6-full-preload", fp8_dir.path(), &fp8_catalog),
        ] {
            let sparks = if label.contains("2x6") { 6 } else { 4 };
            let rtx = if label.contains("2x6") { 2 } else { 1 };
            let (full, full_evs) =
                run_daemon_auto(label, dir, catalog, rtx, card_96g, sparks, host_512g, gib(200.0), None)?;
            assert_eq!(full.host.engram_decision.resolved, ResolvedEngramPlacement::Local, "{label}");
            assert!(!full.host.spark_engram_active, "{label}");
            assert!(full.host.mapped.tables_preloaded(), "{label}");
            assert!(full.host.engram_unqualified_warning.is_none(), "{label}");
            assert!(full_evs.is_empty(), "{label} full preload must emit 0 warnings");
        }
        //    (d2) Item #1684 (Review #5781): 48 GiB / 59.9 GiB off vs 60 GiB / 62.5 GiB (real 64 GB
        //         machine) / 63.9 GiB / 512 GiB on, explicit =0 off on 512 GiB, and 512 GiB `auto`
        //         local preloads ONLY scales (never 189 GiB full row tables)!
        let host_48g = (48u64 << 30, 46u64 << 30);
        let host_59_9g = ((60u64 << 30) - (100 << 20), (60u64 << 30) - (200 << 20));
        let host_60g = (60u64 << 30, 56u64 << 30);
        let host_62_5g = ((62u64 << 30) + (512 << 20), 58u64 << 30);
        let host_63_9g = ((64u64 << 30) - (100 << 20), 58u64 << 30);
        let expected_fp8_scales = (cuteafd_core::ENGRAM_ROWS[0] + cuteafd_core::ENGRAM_ROWS[1]) * 8;
        for (lbl, h) in [("fp8-1x3-48g", host_48g), ("fp8-1x3-59.9g", host_59_9g)] {
            let (below_60g, _) =
                run_daemon_auto(lbl, fp8_dir.path(), &fp8_catalog, 1, card_96g, 3, h, preload_auto, None)?;
            assert_eq!(below_60g.host.engram_decision.resolved, ResolvedEngramPlacement::Local, "{lbl}");
            assert_eq!(below_60g.host.mapped.preloaded_bytes, 0, "{lbl}");
            assert!(below_60g.host.mapped.reason.contains("60 GiB"), "{lbl}: {}", below_60g.host.mapped.reason);
        }
        for (lbl, h) in [
            ("fp8-1x3-60g", host_60g),
            ("fp8-1x3-62.5g", host_62_5g),
            ("fp8-1x3-63.9g", host_63_9g),
            ("fp8-1x3-512g", host_512g),
        ] {
            let (admitted, _) =
                run_daemon_auto(lbl, fp8_dir.path(), &fp8_catalog, 1, card_96g, 3, h, preload_auto, None)?;
            assert_eq!(admitted.host.engram_decision.resolved, ResolvedEngramPlacement::Local, "{lbl}");
            assert_eq!(admitted.host.mapped.preloaded, 2, "{lbl}");
            assert_eq!(admitted.host.mapped.preloaded_bytes, expected_fp8_scales, "{lbl}");
            assert_eq!(
                admitted.host.mapped.cap_bytes,
                cuteafd_loader_io::formats::mapped_preload::AUTO_SCALE_PRELOAD_CAP_BYTES,
                "{lbl}"
            );
            assert!(!admitted.host.mapped.tables_preloaded(), "{lbl}: auto must never preload full tables");
            assert_eq!(
                admitted
                    .host_ledger
                    .items
                    .iter()
                    .find(|i| i.group == "mapped-tables/preloaded (coordinator local)")
                    .expect("host_ledger must charge preloaded scale tensors")
                    .bytes,
                expected_fp8_scales,
                "{lbl}"
            );
        }
        let (explicit_zero_512g, _) =
            run_daemon_auto("fp8-1x3-zero-512g", fp8_dir.path(), &fp8_catalog, 1, card_96g, 3, host_512g, gib(0.0), None)?;
        assert_eq!(explicit_zero_512g.host.engram_decision.resolved, ResolvedEngramPlacement::Local);
        assert_eq!(explicit_zero_512g.host.mapped.preloaded_bytes, 0);

        //    (e) Explicit ENGRAM_PLACEMENT=spark + ScalePreloadPolicy::Auto succeeds with preloaded_bytes == 0,
        //        while explicit ENGRAM_PLACEMENT=spark + explicit nonzero MAPPED_SCALE_PRELOAD_GIB refuses in `cuteafd plan`!
        let (plan_spark_auto, _) = run_plan_auto(
            &fp8_plan_input,
            fp8_manifest.as_path(),
            1,
            card_96g as u64,
            4,
            preload_policy_auto,
            EngramPlacementMode::Spark,
            None,
        )?;
        assert!(plan_spark_auto.fits && plan_spark_auto.placement_supported);
        assert_eq!(plan_spark_auto.mapped_placement.preloaded_bytes, 0);
        let (plan_conflict, _) = run_plan_auto(
            &fp8_plan_input,
            fp8_manifest.as_path(),
            1,
            card_96g as u64,
            4,
            cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(6u64 << 30),
            EngramPlacementMode::Spark,
            None,
        )?;
        assert!(!plan_conflict.fits && !plan_conflict.placement_supported);
        let expected_conflict = families::deepseek_v41::admission::SparkEngramPreloadConflict {
            preload_cap_bytes: 6u64 << 30,
        }
        .to_string();
        assert!(
            plan_conflict
                .hints
                .iter()
                .any(|h| h.what.contains(&expected_conflict)),
            "expected SparkEngramPreloadConflict in plan hints, got: {:?}",
            plan_conflict.hints
        );
        Ok(())
    }

    /// Review #2940 I1: single-endpoint coordinator RDMA routing precheck before selecting Spark.
    ///
    /// - When all 6 Spark peers share one coordinator RDMA `(device, port, gid_index)`, both
    ///   `ENGRAM_PLACEMENT=auto` and explicit `ENGRAM_PLACEMENT=spark` promote/admit Spark.
    /// - When peers split across two ports of a dual-port NIC, `ENGRAM_PLACEMENT=auto` stays
    ///   cleanly `Local` with the exact routing reason, preserves local scale preload, and records
    ///   0 `[UNQUALIFIED_WORK]` warnings (avoiding a 31–63 GiB arena fill and late `Fatal`), while
    ///   explicit `ENGRAM_PLACEMENT=spark` refuses fail-closed with the exact routing error.
    #[test]
    fn engram_auto_stays_local_and_spark_refuses_on_split_nic_rdma_routing() -> Result<()> {
        use crate::shared::remote_arena_session::resolve_coordinator_rdma_selection_with;
        use cuteafd_core::remote_arena::ResolvedEngramPlacement;
        use cuteafd_transport::fabric::RdmaSelection;

        let dir = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_v41_snapshot(dir.path());
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), cuteafd_loader_deepseek::FAMILIES)?;
        let peers: Vec<std::net::SocketAddr> = (1..=6)
            .map(|i| format!("10.55.0.{i}:19441").parse().unwrap())
            .collect();
        let memory = vec![(80usize << 30, 96usize << 30); 2];
        let host_128g = (128u64 << 30, 120u64 << 30);
        let sel_port1 = RdmaSelection {
            device: "mlx5_0".into(),
            port: 1,
            gid_index: 3,
        };
        let sel_port2 = RdmaSelection {
            device: "mlx5_0".into(),
            port: 2,
            gid_index: 3,
        };

        let make_args = |mode: crate::cli::EngramPlacementArg, preload_setting: cuteafd_loader_plan::plan::ScalePreloadSetting| {
            let mut a = args(dir.path());
            a.rtx_gpus = 2;
            a.peers = peers.clone();
            a.rtx_expert_layers = LocalLayers::Count(4);
            a.prefill_batch_tokens = 2048;
            a.prefill_waves = 2;
            a.decode_lanes = Some(2);
            a.decode_rows = cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting::explicit(64);
            a.engram_placement = mode;
            a.mapped_scale_preload_gib = preload_setting;
            a
        };

        // 1. Single-endpoint fabric: both `auto` and explicit `spark` resolve to Spark (with `Auto` scale preload!).
        let single_endpoint = |ps: &[std::net::SocketAddr]| {
            resolve_coordinator_rdma_selection_with(ps, |_| Ok(sel_port1.clone())).map(|_| ())
        };
        let auto_ok = resolve_with_owners_for_host_with_catalog_policy_and_rdma(
            &make_args(crate::cli::EngramPlacementArg::Auto, cuteafd_loader_plan::plan::ScalePreloadSetting::Auto),
            &memory,
            no_experts(),
            Vec::new(),
            &[0, 0],
            0,
            &[],
            &[],
            &[],
            None,
            &[],
            host_128g,
            SparkEngramCommitSelection::Policy,
            Some(&catalog),
            single_endpoint,
        )?;
        assert_eq!(auto_ok.host.engram_decision.resolved, ResolvedEngramPlacement::Spark);
        assert!(auto_ok.host.spark_engram_active);
        assert_eq!(auto_ok.host.mapped.preloaded_bytes, 0);
        assert!(auto_ok.host.engram_unqualified_warning.is_some());

        let spark_ok = resolve_with_owners_for_host_with_catalog_policy_and_rdma(
            &make_args(crate::cli::EngramPlacementArg::Spark, cuteafd_loader_plan::plan::ScalePreloadSetting::Auto),
            &memory,
            no_experts(),
            Vec::new(),
            &[0, 0],
            0,
            &[],
            &[],
            &[],
            None,
            &[],
            host_128g,
            SparkEngramCommitSelection::Policy,
            Some(&catalog),
            single_endpoint,
        )?;
        assert_eq!(spark_ok.host.engram_decision.resolved, ResolvedEngramPlacement::Spark);
        assert!(spark_ok.host.spark_engram_active);
        assert_eq!(spark_ok.host.mapped.preloaded_bytes, 0);
        assert!(spark_ok.host.engram_unqualified_warning.is_none());

        // 2. Split dual-port NIC (ranks 0..3 on port 1, ranks 3..6 on port 2):
        let split_nic = |ps: &[std::net::SocketAddr]| {
            resolve_coordinator_rdma_selection_with(ps, |peer| {
                if matches!(peer.ip().to_string().as_str(), "10.55.0.1" | "10.55.0.2" | "10.55.0.3") {
                    Ok(sel_port1.clone())
                } else {
                    Ok(sel_port2.clone())
                }
            })
            .map(|_| ())
        };
        // Under `auto`: stays cleanly `Local`, preserves local scale preload (both `Auto` and explicit 8 GiB), zero unqualified warnings!
        for setting in [
            cuteafd_loader_plan::plan::ScalePreloadSetting::Auto,
            cuteafd_loader_plan::plan::ScalePreloadSetting::Gib(8.0),
        ] {
            let auto_local = resolve_with_owners_for_host_with_catalog_policy_and_rdma(
                &make_args(crate::cli::EngramPlacementArg::Auto, setting),
                &memory,
                no_experts(),
                Vec::new(),
                &[0, 0],
                0,
                &[],
                &[],
                &[],
                None,
                &[],
                host_128g,
                SparkEngramCommitSelection::Policy,
                Some(&catalog),
                split_nic,
            )?;
            assert_eq!(auto_local.host.engram_decision.resolved, ResolvedEngramPlacement::Local);
            assert!(!auto_local.host.spark_engram_active);
            assert!(auto_local.host.engram_unqualified_warning.is_none());
            assert!(
                auto_local.host.mapped.preloaded_bytes > 0,
                "local fallback on split-NIC RDMA must preserve non-strided scale preload"
            );
            assert!(
                auto_local
                    .host
                    .engram_decision
                    .reason
                    .contains("RemoteArena requires every Spark peer to share one coordinator RDMA endpoint"),
                "unexpected reason: {}",
                auto_local.host.engram_decision.reason
            );
        }

        // Under explicit `spark`: refuses fail-closed at admission with the exact routing error!
        let spark_err = resolve_with_owners_for_host_with_catalog_policy_and_rdma(
            &make_args(crate::cli::EngramPlacementArg::Spark, cuteafd_loader_plan::plan::ScalePreloadSetting::Auto),
            &memory,
            no_experts(),
            Vec::new(),
            &[0, 0],
            0,
            &[],
            &[],
            &[],
            None,
            &[],
            host_128g,
            SparkEngramCommitSelection::Policy,
            Some(&catalog),
            split_nic,
        )
        .err()
        .expect("explicit ENGRAM_PLACEMENT=spark must refuse split-NIC RDMA routing");
        let err_msg = format!("{spark_err:#}");
        assert!(
            err_msg.contains("ENGRAM_PLACEMENT=spark refused:")
                && err_msg.contains("RemoteArena requires every Spark peer to share one coordinator RDMA endpoint"),
            "unexpected explicit spark refusal: {err_msg}"
        );
        Ok(())
    }

    /// Review #2940 N3: daemon `[UNQUALIFIED_WORK]` warning emits ONLY on live `Attached` (never
    /// during admission or on a declined Spark launch that falls back to `Local`).
    #[test]
    fn engram_unqualified_warning_emits_only_on_attached_not_on_declined_fallback() -> Result<()> {
        use crate::shared::placement::CompletedEngramAdmission;
        use crate::shared::remote_arena_session::{SparkEngramAttachOutcome, SparkEngramServingSession};
        use cuteafd_core::remote_arena::{
            EngramColumnMap, RemoteArenaOwner, ResolvedEngramPlacement, ENGRAM_FP8_ROW_BYTES,
        };
        use cuteafd_core::unqualified_work::{UNQUALIFIED_WORK_MARKER, UNQUALIFIED_WORK_TARGET};
        use cuteafd_ffi::thp_arena::ThpHostArena;
        use cuteafd_transport::remote_arena::control::test_fabric::{
            LoopbackSparkControlServer, MockControlFabric, SyntheticThpSystem,
        };
        use cuteafd_transport::remote_arena::{
            MockRemoteArenaBackend, SparkControlPeer, SparkRemoteArenaHost,
        };
        use std::collections::BTreeMap;
        use std::sync::{Arc, Mutex};
        use tracing::field::{Field, Visit};
        use tracing::span::{Attributes, Id, Record};
        use tracing::{Event, Level, Metadata, Subscriber};

        #[derive(Debug)]
        struct RecordedEvent {
            level: Level,
            fields: BTreeMap<String, String>,
        }
        struct Visitor<'a>(&'a mut BTreeMap<String, String>);
        impl Visit for Visitor<'_> {
            fn record_str(&mut self, field: &Field, value: &str) {
                self.0.insert(field.name().to_owned(), value.to_owned());
            }
            fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                self.0.insert(field.name().to_owned(), format!("{value:?}"));
            }
        }
        struct Capture(Arc<Mutex<Vec<RecordedEvent>>>);
        impl Subscriber for Capture {
            fn enabled(&self, meta: &Metadata<'_>) -> bool {
                meta.target() == UNQUALIFIED_WORK_TARGET
            }
            fn new_span(&self, _: &Attributes<'_>) -> Id {
                Id::from_u64(1)
            }
            fn record(&self, _: &Id, _: &Record<'_>) {}
            fn record_follows_from(&self, _: &Id, _: &Id) {}
            fn event(&self, event: &Event<'_>) {
                if event.metadata().target() != UNQUALIFIED_WORK_TARGET {
                    return;
                }
                let mut fields = BTreeMap::new();
                event.record(&mut Visitor(&mut fields));
                self.0.lock().unwrap().push(RecordedEvent {
                    level: *event.metadata().level(),
                    fields,
                });
            }
            fn enter(&self, _: &Id) {}
            fn exit(&self, _: &Id) {}
        }

        let capture = |f: &mut dyn FnMut()| -> Vec<RecordedEvent> {
            let events = Arc::new(Mutex::new(Vec::new()));
            cuteafd_core::test_tracing::with_default(Capture(Arc::clone(&events)), || {
                f();
            });
            let seen = std::mem::take(&mut *events.lock().unwrap());
            seen
        };

        let dir = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_v41_snapshot(dir.path());
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), cuteafd_loader_deepseek::FAMILIES)?;
        let admit_pool = |rtx: usize, sparks: usize| -> Result<(Admitted, Vec<RecordedEvent>)> {
            let mut a = args(dir.path());
            a.rtx_gpus = rtx as u32;
            a.peers = (1..=sparks)
                .map(|i| format!("10.55.0.{i}:19441").parse().unwrap())
                .collect();
            a.rtx_expert_layers = LocalLayers::Count(4);
            a.engram_placement = crate::cli::EngramPlacementArg::Auto;
            let memory = vec![(80usize << 30, 96usize << 30); rtx];
            let deferred = vec![0u64; rtx];
            let mut out = None;
            let evs = capture(&mut || {
                out = Some(resolve_with_owners_for_host_with_catalog_policy(
                    &a,
                    &memory,
                    no_experts(),
                    Vec::new(),
                    &deferred,
                    0,
                    &[],
                    &[],
                    &[],
                    None,
                    &[],
                    (128u64 << 30, 120u64 << 30),
                    SparkEngramCommitSelection::Policy,
                    Some(&catalog),
                ));
            });
            Ok((out.unwrap()?, evs))
        };

        // 1. Unverified 2x6 cell + DeclinedAndReleased -> 0 warnings during BOTH admission and fallback!
        let (mut declined_pool, admit_evs) = admit_pool(2, 6)?;
        assert!(admit_evs.is_empty(), "admission must emit 0 warnings: {admit_evs:?}");
        assert!(declined_pool.host.spark_engram_active);
        assert_eq!(
            declined_pool.host.engram_unqualified_warning.as_ref().map(|w| w.cell.as_str()),
            Some("2xRTX+6xSpark/fp8")
        );
        let mut decline_res = None;
        let decline_evs = capture(&mut || {
            decline_res = Some(super::super::resolve_live_spark_engram_outcome::<
                MockRemoteArenaBackend,
            >(
                &mut declined_pool,
                SparkEngramAttachOutcome::DeclinedAndReleased {
                    reason: "rank 5 refused RemoteArenaStart".into(),
                },
            ));
        });
        assert!(decline_res.unwrap()?.is_none());
        assert_eq!(declined_pool.host.engram_decision.resolved, ResolvedEngramPlacement::Local);
        assert!(declined_pool.host.engram_unqualified_warning.is_none());
        assert!(
            decline_evs.is_empty(),
            "declined launch falling back to Local must emit 0 [UNQUALIFIED_WORK] warnings: {decline_evs:?}"
        );

        // Helper to attach a real loopback MockControlFabric session across `world` ranks.
        let attach_session = |world: usize| {
            let layer_cols = [1200u64; 6];
            let column_map = EngramColumnMap::from_layer_columns(
                &[&layer_cols[..], &layer_cols[..]],
                ENGRAM_FP8_ROW_BYTES,
                world,
            )?;
            let rank_bytes = column_map.per_rank_arena_bytes();
            let fabric = MockControlFabric::new();
            let mut servers = Vec::with_capacity(world);
            let mut control_peers = Vec::with_capacity(world);
            for rank in 0..world {
                let session_id = 0x8100 + rank as u64;
                let prepop = ThpHostArena::allocate_with_system(
                    RemoteArenaOwner::Engram.tag(),
                    rank_bytes,
                    &SyntheticThpSystem,
                )?;
                let host = Arc::new(SparkRemoteArenaHost::new(
                    rank,
                    session_id,
                    fabric.responder_driver(rank, false),
                    Some(prepop),
                ));
                let server = LoopbackSparkControlServer::spawn(host);
                control_peers.push(SparkControlPeer {
                    rank,
                    addr: server.addr,
                    worker_session_id: session_id,
                });
                servers.push(server);
            }
            let initiator = fabric.initiator_driver();
            let outcome = SparkEngramServingSession::attach_with_driver_outcome(
                Arc::clone(&initiator),
                Arc::clone(&initiator),
                None,
                &control_peers,
                CompletedEngramAdmission::SparkPrepopulated { column_map },
                std::time::Duration::from_secs(5),
            );
            Ok::<_, anyhow::Error>((outcome, servers))
        };

        // 2. Unverified 2x6 cell + live Attached -> emits EXACTLY 1 structured [UNQUALIFIED_WORK] warning!
        let (mut attached_pool, admit_evs2) = admit_pool(2, 6)?;
        assert!(admit_evs2.is_empty());
        let (attached_outcome, _servers_6) = attach_session(6)?;
        assert!(matches!(attached_outcome, SparkEngramAttachOutcome::Attached(_)));
        let mut attached_outcome = Some(attached_outcome);
        let mut attach_res = None;
        let attach_evs = capture(&mut || {
            attach_res = Some(super::super::resolve_live_spark_engram_outcome(
                &mut attached_pool,
                attached_outcome.take().unwrap(),
            ));
        });
        assert!(attach_res.unwrap()?.is_some());
        assert_eq!(
            attach_evs.len(),
            1,
            "live Attached on unverified 2x6 must emit exactly 1 warning: {attach_evs:?}"
        );
        assert_eq!(attach_evs[0].level, Level::WARN);
        assert_eq!(
            attach_evs[0].fields.get("marker").map(String::as_str),
            Some(UNQUALIFIED_WORK_MARKER)
        );
        assert_eq!(
            attach_evs[0].fields.get("cell").map(String::as_str),
            Some("2xRTX+6xSpark/fp8")
        );

        // 3. Verified Cell 1 (1x4 96 GB) + live Attached -> emits 0 [UNQUALIFIED_WORK] warnings!
        let (mut verified_pool, admit_evs3) = admit_pool(1, 4)?;
        assert!(admit_evs3.is_empty());
        assert!(verified_pool.host.engram_unqualified_warning.is_none());
        let (verified_outcome, _servers_4) = attach_session(4)?;
        let mut verified_outcome = Some(verified_outcome);
        let mut verified_res = None;
        let verified_evs = capture(&mut || {
            verified_res = Some(super::super::resolve_live_spark_engram_outcome(
                &mut verified_pool,
                verified_outcome.take().unwrap(),
            ));
        });
        assert!(verified_res.unwrap()?.is_some());
        assert!(
            verified_evs.is_empty(),
            "verified Cell 1 Attached must emit 0 warnings: {verified_evs:?}"
        );
        Ok(())
    }

    /// Review #2940 N4: speculative multi-world planner sweeps (`spark_ranges`, refused
    /// `plan --rtx 2 --spark-ranks 2`) emit ZERO `[UNQUALIFIED_WORK]` warnings; only an admitted
    /// final `PlanReport` emits its warning once via `emit_unqualified_work_warnings()`.
    #[test]
    fn plan_spark_ranges_and_refused_plan_emit_zero_unqualified_work_warnings() -> Result<()> {
        use cuteafd_core::remote_arena::EngramPlacementMode;
        use cuteafd_core::unqualified_work::UNQUALIFIED_WORK_TARGET;
        use cuteafd_loader_plan::plan::layout::LayoutOptions;
        use cuteafd_loader_plan::{plan::ExpertPlacement, plan::MediaMode, plan::PlanInput, plan::PlanOptions};
        use std::sync::{Arc, Mutex};
        use tracing::field::{Field, Visit};
        use tracing::span::{Attributes, Id, Record};
        use tracing::{Event, Metadata, Subscriber};

        struct CountVisitor(Option<String>);
        impl Visit for CountVisitor {
            fn record_str(&mut self, field: &Field, value: &str) {
                if field.name() == "cell" {
                    self.0 = Some(value.to_owned());
                }
            }
            fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                if field.name() == "cell" {
                    self.0 = Some(format!("{value:?}"));
                }
            }
        }
        struct Capture(Arc<Mutex<Vec<String>>>);
        impl Subscriber for Capture {
            fn enabled(&self, meta: &Metadata<'_>) -> bool {
                meta.target() == UNQUALIFIED_WORK_TARGET
            }
            fn new_span(&self, _: &Attributes<'_>) -> Id {
                Id::from_u64(1)
            }
            fn record(&self, _: &Id, _: &Record<'_>) {}
            fn record_follows_from(&self, _: &Id, _: &Id) {}
            fn event(&self, event: &Event<'_>) {
                if event.metadata().target() != UNQUALIFIED_WORK_TARGET {
                    return;
                }
                let mut v = CountVisitor(None);
                event.record(&mut v);
                self.0.lock().unwrap().push(v.0.unwrap_or_default());
            }
            fn enter(&self, _: &Id) {}
            fn exit(&self, _: &Id) {}
        }

        let capture = |f: &mut dyn FnMut()| -> Vec<String> {
            let cells = Arc::new(Mutex::new(Vec::new()));
            cuteafd_core::test_tracing::with_default(Capture(Arc::clone(&cells)), || {
                f();
            });
            let seen = std::mem::take(&mut *cells.lock().unwrap());
            seen
        };

        let dir = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_v41_snapshot(dir.path());
        let manifest = cuteafd_loader_placement::plan::testing::write_v41_workspaces(dir.path());
        let host_128g = (128u64 << 30, 120u64 << 30);
        let input = cuteafd_loader_plan::plan::PlanInput::open_with_families(dir.path(), cuteafd_loader_deepseek::FAMILIES)?;
        let pro_bytes = cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES;
        let base_opts = PlanOptions {
            vision: MediaMode::Spark(None),
            audio: MediaMode::Off,
            placement: ExpertPlacement::from_spark_ranks(2),
            coordinator_gpu_budget_bytes: pro_bytes,
            inventory_host_memory: Some(host_128g),
            layout: Some(LayoutOptions {
                host_memory: Some(host_128g),
                rtx_bytes: vec![pro_bytes; 2],
                spark_rank_parts: cuteafd_loader_placement::serving_capacity::spark_memory::serving_parts_for(6),
                spark_rank_bytes: cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes_for(6),
                engram_placement: EngramPlacementMode::Auto,
                prefill_rows: 2048,
                prefill_waves: 2,
                prefill_lanes: 2,
                decode_lanes: 2,
                decode_rows: 64,
                context_tokens: 262_144,
                concurrency: 16,
                mimo_prefix_entries: 20,
                expert_usage: true,
                native_mtp_layers: 3,
                physical_sms: Some(188),
                workspace_manifest: Some(manifest),
                ..Default::default()
            }),
            ..Default::default()
        };

        // 1. `spark_ranges` evaluates multiple Spark worlds -> ZERO [UNQUALIFIED_WORK] warnings!
        let mut ranges_res = None;
        let range_cells = capture(&mut || {
            ranges_res = Some(input.spark_ranges(&base_opts));
        });
        let columns = ranges_res.unwrap()?;
        assert!(!columns.is_empty());
        assert!(
            range_cells.is_empty(),
            "spark_ranges must emit 0 [UNQUALIFIED_WORK] warnings, got: {range_cells:?}"
        );

        // 2. Refused `plan --rtx 2 --spark-ranks 2` probes working worlds (3/4/5/6) to report
        //    `counts that work:` -> ZERO [UNQUALIFIED_WORK] warnings (both during planning and on emit)!
        let mut refused_res = None;
        let refused_cells = capture(&mut || {
            refused_res = Some(input.plan_spark_count(&base_opts, 6, Some(2)));
            if let Some(Ok(report)) = &refused_res {
                report.emit_unqualified_work_warnings();
            }
        });
        let refused = refused_res.unwrap()?;
        assert!(!refused.wip_launchable(), "2x2 V4.1 with dSpark + Spark vision must be refused");
        assert!(
            refused.hints.iter().any(|h| h.what.contains("counts that work:")),
            "refused 2x2 plan must have scanned alternative Spark worlds, hints={:?}",
            refused.hints
        );
        assert!(
            refused_cells.is_empty(),
            "refused plan --rtx 2 --spark-ranks 2 must emit 0 warnings, got: {refused_cells:?}"
        );

        // 3. Admitted `plan --rtx 2 --spark-ranks 6` emits 0 during plan_spark_count and EXACTLY 1
        //    when the CLI calls `emit_unqualified_work_warnings()`.
        let mut ok_res = None;
        let plan_only_cells = capture(&mut || {
            ok_res = Some(input.plan_spark_count(&base_opts, 6, Some(6)));
        });
        let ok_report = ok_res.unwrap()?;
        assert!(ok_report.placement_supported);
        assert!(plan_only_cells.is_empty());
        let emitted_cells = capture(&mut || ok_report.emit_unqualified_work_warnings());
        assert_eq!(emitted_cells, vec!["2xRTX+6xSpark/fp8"]);
        Ok(())
    }

    /// Review #2940 N7: max-card defaults parity (`2x RTX + 6x Spark`, `decode_lanes = 2`,
    /// `VISION = spark` on rank 0, `RTX_EXPERT_LAYERS = auto`) between offline `cuteafd plan` and
    /// live daemon startup admission.
    #[test]
    fn v41_max_card_defaults_2x6_engram_auto_parity() -> Result<()> {
        check_max_card_parity(false, 2, crate::shared::decode_graph::DecodeGraphBuckets::Auto)
    }

    #[test]
    fn tp2_heads_plan_and_serve_match_both_graph_modes_and_lanes() -> Result<()> {
        use crate::shared::decode_graph::DecodeGraphBuckets;
        for lanes in [1, 2] {
            for buckets in [DecodeGraphBuckets::Auto, DecodeGraphBuckets::Off] {
                check_max_card_parity(true, lanes, buckets)?;
            }
        }
        Ok(())
    }

    fn check_max_card_parity(dual: bool, decode_lanes: u8,
        buckets: crate::shared::decode_graph::DecodeGraphBuckets) -> Result<()> {
        use cuteafd_core::remote_arena::{
            EngramPlacementMode, HostCachePlacementMode, ResolvedEngramPlacement,
        };
        use cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting;
        use cuteafd_loader_plan::plan::layout::LayoutOptions;
        use cuteafd_loader::plan::plan as run_plan;
        use cuteafd_loader_plan::{plan::ExpertPlacement, plan::MediaMode, plan::PlanOptions};
        use cuteafd_loader_placement::placement::OnboardSetting;

        let dir = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_v41_snapshot(dir.path());
        let manifest = cuteafd_loader_placement::plan::testing::write_v41_workspaces(dir.path());
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), cuteafd_loader_deepseek::FAMILIES)?;
        let headers: Vec<&cuteafd_loader_io::SafetensorsTensorMetadata> =
            catalog.tensors().iter().map(|t| &t.metadata).collect();
        let fp8_manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(
            manifest.parent().unwrap().join("V41_FP8_AOT.json"),
        )?)?;
        let programs = families::deepseek_v41::owners::NativePrograms::new(&fp8_manifest, 188)?.with_dual_attention(dual);

        let host_128g = (128u64 << 30, 120u64 << 30);
        let prefill_rows = 2048u32;
        let prefill_waves = 2u8;
        let decode_rows = 64u32;
        let concurrency = 16u32;
        let prefix_entries = 20usize;
        let rtx_total = usize::try_from(cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES)?;
        let spark_peers: Vec<std::net::SocketAddr> = (1..=6)
            .map(|i| format!("10.55.0.{i}:19441").parse().unwrap())
            .collect();

        let mode = families::deepseek_v41::resident::Fp8Head::configured();
        let target_layout = families::deepseek_v41::weight_layout::TargetLayout::from_headers(
            headers.iter().copied(),
            &Default::default(),
            Some(std::array::from_fn(|layer| usize::from(layer >= 20))),
            true,
            mode,
            false,
            false,
        )?;
        let target = programs.target(
            u64::from(decode_rows),
            decode_lanes,
            u64::from(prefill_waves) * u64::from(prefill_rows),
            u64::from(prefill_rows),
            2,
            usize::from(prefill_waves),
            u64::from(concurrency),
            mode,
            false,
        )?;
        let transport = families::deepseek_v41::owners::transports(
            u64::from(decode_rows),
            u64::from(decode_lanes),
            u64::from(prefill_rows),
            6,
            usize::from(prefill_waves),
            cuteafd_core::SparkReplyFormat::Bf16,
        )?;
        let marks = cuteafd_core::prefix::mark_slots_with_host(
            u64::from(concurrency),
            prefix_entries as u64,
            families::deepseek_v41::resident::prefix_mark_bytes(false),
            LayoutOptions::default().mimo_prefix_mark_bytes,
            true,
        );
        let fixed_weights = families::deepseek_v41::owners::target_arena_demands(&target_layout);
        let target_owners =
            families::deepseek_v41::owners::TargetOwners::new(fixed_weights, target, 2, transport, marks)?;
        let (experts, workspace) = families::deepseek_v41::expert_inventory(
            &catalog,
            &manifest,
            u64::from(prefill_rows),
            2,
            188,
            usize::from(prefill_waves),
            u64::from(prefill_waves) * u64::from(prefill_rows),
            u64::from(decode_rows),
            decode_lanes,
            Default::default(), Default::default())?;
        let arch_ctx =
            cuteafd_loader_placement::placement::ArchContext::coordinator(rtx_total as u64, None).context_bytes;
        // Only resident code and context are sampled. Both live_budgets and
        // production_budgets add the policy reserve separately as headroom.
        let preweight_used = [arch_ctx + families::deepseek_v41::admission::MODULE_BYTES; 2];
        let memory: Vec<(usize, usize)> = preweight_used
            .iter()
            .map(|&used| (rtx_total - usize::try_from(used).unwrap(), rtx_total))
            .collect();

        let plan_opts = PlanOptions {
            attention_placement: dual.then_some(AttentionPlacement::Heads),
            decode_lanes: Some(decode_lanes),
            decode_rows: Some(decode_rows),
            vision: MediaMode::Spark(Some(0)),
            audio: MediaMode::Off,
            placement: ExpertPlacement::from_spark_ranks(6),
            coordinator_gpu_budget_bytes: rtx_total as u64,
            inventory_host_memory: Some(host_128g),
            layout: Some(LayoutOptions {
                host_memory: Some(host_128g),
                rtx_bytes: vec![rtx_total as u64; 2],
                spark_rank_parts: cuteafd_loader_placement::serving_capacity::spark_memory::serving_parts_for(6),
                spark_rank_bytes: cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes_for(6),
                host_cache_placement: HostCachePlacementMode::Auto,
                engram_placement: EngramPlacementMode::Auto,
                onboard: Some(OnboardSetting::Auto),
                prefill_rows: u64::from(prefill_rows),
                prefill_waves: u64::from(prefill_waves),
                prefill_lanes: u64::from(prefill_waves),
                decode_lanes,
                decode_rows,
                decode_graph_buckets: buckets.into(),
                context_tokens: 262_144,
                concurrency: u64::from(concurrency),
                mimo_prefix_entries: prefix_entries as u64,
                expert_usage: true,
                native_mtp_layers: 0,
                physical_sms: Some(188),
                workspace_manifest: Some(manifest),
                ..Default::default()
            }),
            ..Default::default()
        };

        let mut daemon_args = args(dir.path());
        daemon_args.peers = spark_peers;
        daemon_args.rtx_gpus = 2;
        daemon_args.tp2_attention = dual;
        daemon_args.decode_graph_buckets = buckets;
        daemon_args.dspark = false;
        daemon_args.prefill_batch_tokens = prefill_rows;
        daemon_args.prefill_waves = prefill_waves;
        daemon_args.prefill_reserve_rows = u32::from(prefill_waves) * prefill_rows;
        daemon_args.decode_lanes = Some(decode_lanes);
        daemon_args.decode_rows = DecodeRowsSetting::explicit(decode_rows);
        daemon_args.concurrency = concurrency;
        daemon_args.max_context_tokens = 262_144;
        daemon_args.prefix.prefix_cache_entries = prefix_entries;
        daemon_args.prefix.host_cache_bytes = crate::shared::prefix::HostBudget::Auto;
        daemon_args.prefix.host_cache_placement = crate::shared::prefix::HostCachePlacementArg::Auto;
        daemon_args.engram_placement = crate::cli::EngramPlacementArg::Auto;
        daemon_args.rtx_expert_layers = LocalLayers::Auto;
        daemon_args.vision_peers = Some("10.55.0.1:19541".into());
        daemon_args.mapped_scale_preload_gib = cuteafd_loader_plan::plan::ScalePreloadSetting::Auto;

        let plan_report = run_plan(dir.path(), &plan_opts)?;
        let daemon = resolve_with_owners_for_host_with_catalog_policy(
            &daemon_args,
            &memory,
            experts,
            workspace.clone(),
            &[0, 0],
            1,
            &target_owners.fixed,
            &target_layout.ranks,
            &[],
            None,
            &preweight_used,
            host_128g,
            SparkEngramCommitSelection::Policy,
            Some(&catalog),
        )?;

        assert_eq!(plan_report.onboard_layers, Some(daemon.placement.onboard_layers));
        assert!((1..40).contains(&daemon.placement.onboard_layers));
        if dual {
            use cuteafd_loader_placement::placement::graph_reserve;
            let plan = plan_report.memory_layout.as_ref().unwrap();
            assert_eq!(plan_report.attention_placement, AttentionPlacement::Heads);
            assert_eq!(plan_report.phase_ledger.as_ref().unwrap().pool_policy, daemon.solved.pool_policy);
            let bucketed = graph_reserve::v41_buckets(buckets.into(), true, decode_rows).map_err(anyhow::Error::msg)?;
            for rank in 0..2 {
                let mut measured = graph_reserve::v41_working_set(2, rank, decode_lanes, decode_rows, bucketed).unwrap();
                measured.w1 += u64::from(decode_lanes) * ((134 + 128) << 20);
                let expected = graph_reserve::current_working_set(rank, measured)?;
                let planned = &plan.devices[rank].items;
                let live = &daemon.placement.items[rank];
                for items in [planned, live] {
                    let graphs: Vec<_> = items.iter().filter(|i| i.group.starts_with("graph reserve"))
                        .map(|i| i.bytes).collect();
                    assert_eq!(graphs, [expected.bytes]);
                }
                // The solver combines target and expert arenas under one
                // physical group. Setup headroom is a post-ready reserve.
                let fixed = |items: &[cuteafd_core::memory_layout::Item]| {
                    let mut owners = std::collections::BTreeMap::new();
                    for item in items {
                        if item.group == "weight arena" || target_owners.fixed.iter().any(|d|
                            usize::from(d.gpu) == rank && d.category == item.category && d.group == item.group)
                        {
                            *owners.entry((item.category, item.group.clone())).or_insert(0u64) += item.bytes;
                        }
                    }
                    owners
                };
                let planned_owners = fixed(planned);
                assert_eq!(planned_owners, fixed(live), "rank {rank}, {decode_lanes} lanes, {buckets:?}");
                assert!(planned_owners.keys().any(|(_, group)| group == "weight arena"));
                assert_eq!(planned_owners.keys().filter(|(_, group)| group.ends_with(" dual attention")).count(),
                    usize::from(decode_lanes) + 1);
                assert_eq!(plan_report.unqualified_work_warnings.iter().any(|w| w.area == "graph_reserve"
                    && w.cell.starts_with(&format!("dual GPU {rank},"))), decode_lanes == 2);
            }
            assert_eq!(plan.pool_tokens, daemon.placement.pool_tokens, "{decode_lanes} lanes, {buckets:?}");
            return Ok(());
        }
        // Count actual FP8 request/reply spans, independently of V41SparkLinks
        // and the planner's DualDecode arm. Both prefill waves share one link.
        let rings = crate::shared::placement::spark_rings(64 << 20)?;
        let span = |rows: usize| {
            let request = (96 + rows * (40 + 6 * 12)).next_multiple_of(16) + rows * (5120 + 160);
            let reply = 96 + rows * (4 + 10240);
            cuteafd_transport::verbs_host_persistent_ring_bytes(
                64 << 20, request, reply, rings.slot_bytes, 4096, rings.depth)
        };
        let expected = (2 * span(decode_rows as usize)? + span(prefill_rows as usize)?) as u64;
        let workers = plan_report.memory_layout.as_ref().unwrap().devices.iter()
            .filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Spark)
            .flat_map(|d| d.items.iter().filter(|i| i.group == "rdma rings").map(|i| i.bytes))
            .collect::<Vec<_>>();
        assert_eq!(workers, [expected; 6]);
        assert_eq!(daemon.host_ledger.items.iter().filter(|i| i.group == "transport/rdma-rings")
            .map(|i| i.bytes).collect::<Vec<_>>(), [6 * expected]);
        assert_eq!(
            plan_report.spark_leftover_bytes.as_deref(),
            Some(daemon.spark_leftover_bytes.as_slice()),
            "2x6 max-card defaults: spark_leftover_bytes must match byte-for-byte"
        );
        assert_eq!(
            plan_report.spark_remote_arena_plan,
            daemon.host.spark_remote_arena_plan,
            "2x6 max-card defaults: spark_remote_arena_plan must match"
        );
        let planned = plan_report
            .engram_placement
            .as_ref()
            .expect("2x6 plan must populate engram_placement");
        assert_eq!(planned.resolved, ResolvedEngramPlacement::Spark);
        assert_eq!(daemon.host.engram_decision.resolved, ResolvedEngramPlacement::Spark);
        assert_eq!(planned.reason, daemon.host.engram_decision.reason);
        assert_eq!(plan_report.host_ledger.as_ref(), Some(&daemon.host_ledger));
        let warning = daemon
            .host
            .engram_unqualified_warning
            .as_ref()
            .expect("2x6 max-card auto must carry [UNQUALIFIED_WORK] warning");
        assert_eq!(warning.cell, "2xRTX+6xSpark/fp8");
        assert_eq!(plan_report.unqualified_work_warnings, vec![warning.clone()]);
        Ok(())
    }

    /// G5(b) end-to-end default-build CPU proof (RFC #570 PR 2, Review `#1715`):
    /// Under default build `ENGRAM_PLACEMENT=auto` on Cell 1 (`1xRTX + 4xSpark`, FP8,
    /// `SparkEngramCommitSelection::Policy` with zero feature flags or test-only overrides):
    /// 1. Candidate genuinely selects Spark initially (`spark_engram_active == true`,
    ///    `ResolvedSettings` = `"spark"`, `preloaded_bytes == 0`),
    /// 2. Target Spark rank 3 declines on `MockControlFabric` (exercising prepopulated
    ///    `SparkPrepopulated` attach rollback with `discard_prepopulated=true`),
    /// 3. All 4 Spark ranks confirm full arena release (`!has_committed_engram`,
    ///    `!has_prepopulated_engram`, `live_remote_mr_count == 0`),
    /// 4. Coordinator falls back cleanly to mapped-only Local (`preloaded_bytes == 0`,
    ///    `other_bytes == 0`, `v41/engram-uncached-scratch` dropped, `ResolvedSettings`
    ///    republished to `"local"`, GPU/KV/expert grants untouched).
    #[test]
    fn g5b_default_auto_cell1_decline_cleans_all_ranks_and_falls_back_local() -> Result<()> {
        use crate::shared::placement::CompletedEngramAdmission;
        use crate::shared::remote_arena_session::{SparkEngramAttachOutcome, SparkEngramServingSession};
        use cuteafd_core::remote_arena::{
            EngramColumnMap, RemoteArenaOwner, ResolvedEngramPlacement, ENGRAM_FP8_ROW_BYTES,
            OWNER_V41_ENGRAM_ROW_CACHE, OWNER_V41_ENGRAM_UNCACHED_SCRATCH,
        };
        use cuteafd_ffi::thp_arena::ThpHostArena;
        use cuteafd_transport::remote_arena::control::test_fabric::{
            LoopbackSparkControlServer, MockControlFabric, SyntheticThpSystem,
        };
        use cuteafd_transport::remote_arena::{SparkControlPeer, SparkRemoteArenaHost};

        let _telemetry_lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        let dir = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_v41_snapshot(dir.path());
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), cuteafd_loader_deepseek::FAMILIES)?;
        let mut a = args(dir.path());
        a.rtx_gpus = 1;
        a.peers = (1..=4)
            .map(|i| format!("10.55.0.{i}:19441").parse().unwrap())
            .collect();
        a.rtx_expert_layers = LocalLayers::Count(10);
        a.engram_placement = crate::cli::EngramPlacementArg::Auto;
        // Default `Auto` scale preload (which would preload 5.72 GiB if Local on 128 GiB host)
        // proves fallback stays strictly mapped-only (`preloaded_bytes == 0`, #1684 / #1712 I2).
        a.mapped_scale_preload_gib = cuteafd_loader_plan::plan::ScalePreloadSetting::Auto;
        let memory = vec![(80usize << 30, 96usize << 30)];

        // Transition 1: Default build `SparkEngramCommitSelection::Policy` selects Spark on Cell 1!
        let (pool_res, initial_facts) = cuteafd_bench::context::capture_resolved(|| {
            resolve_with_owners_for_host_with_catalog_policy(
                &a,
                &memory,
                no_experts(),
                Vec::new(),
                &[0],
                0,
                &[],
                &[],
                &[],
                None,
                &[],
                (128u64 << 30, 120u64 << 30),
                SparkEngramCommitSelection::Policy,
                Some(&catalog),
            )
        });
        let mut pool = pool_res?;
        assert!(pool.host.spark_engram_active);
        assert_eq!(pool.host.engram_decision.resolved, ResolvedEngramPlacement::Spark);
        assert_eq!(pool.host.mapped.preloaded_bytes, 0);
        let mut ctx = cuteafd_bench::context::ServerContext::default();
        ctx.require_resolved("engram-placement");
        initial_facts.apply(&mut ctx);
        assert_eq!(
            ctx.settings
                .iter()
                .find(|s| s.name == "engram-placement")
                .and_then(|s| s.value.as_deref()),
            Some("spark")
        );

        let pages_before = pool.pages;
        let cache_bytes_before = pool.cache_bytes.clone();
        let onboard_before = pool.placement.onboard_layers;

        // Transition 2 & 3: 4-rank SparkPrepopulated attach where rank 3 refuses; rollback guard
        // issues `discard_prepopulated=true` across ALL 4 ranks and unmaps every sibling arena!
        let layer_cols = [1200u64; 4];
        let column_map = EngramColumnMap::from_layer_columns(
            &[&layer_cols[..], &layer_cols[..]],
            ENGRAM_FP8_ROW_BYTES,
            4,
        )?;
        let rank_bytes = column_map.per_rank_arena_bytes();
        let fabric = MockControlFabric::new();
        let mut servers = Vec::new();
        let mut control_peers = Vec::new();
        for rank in 0..4usize {
            let session_id = 0x5720 + rank as u64;
            // Ranks 0..3 hold prepopulated SparkNest THP arenas; rank 3 omits its prepopulated
            // arena so `RemoteArenaStart(SparkNestPush)` genuinely declines with `Refused` and
            // triggers `discard_prepopulated=true` cleanup across ALL 4 ranks!
            let prepop = if rank == 3 {
                None
            } else {
                Some(ThpHostArena::allocate_with_system(
                    RemoteArenaOwner::Engram.tag(),
                    rank_bytes,
                    &SyntheticThpSystem,
                )?)
            };
            let host = std::sync::Arc::new(SparkRemoteArenaHost::new(
                rank,
                session_id,
                fabric.responder_driver(rank, false),
                prepop,
            ));
            assert_eq!(
                host.has_prepopulated_engram(),
                rank != 3,
                "rank {rank} pre-attach prepopulated arena"
            );
            let server = LoopbackSparkControlServer::spawn(host);
            control_peers.push(SparkControlPeer {
                rank,
                addr: server.addr,
                worker_session_id: session_id,
            });
            servers.push(server);
        }

        let initiator = fabric.initiator_driver();
        let outcome = SparkEngramServingSession::attach_with_driver_outcome(
            std::sync::Arc::clone(&initiator),
            std::sync::Arc::clone(&initiator),
            None,
            &control_peers,
            CompletedEngramAdmission::SparkPrepopulated { column_map },
            std::time::Duration::from_secs(5),
        );
        assert!(
            matches!(outcome, SparkEngramAttachOutcome::DeclinedAndReleased { .. }),
            "rank 3 decline with confirmed all-rank cleanup must return DeclinedAndReleased"
        );
        for (rank, server) in servers.iter().enumerate() {
            assert!(!server.host.has_committed_engram(), "rank {rank} committed Engram leaked");
            assert!(!server.host.has_prepopulated_engram(), "rank {rank} prepopulated Engram leaked");
        }
        fabric.settle(|f| f.live_remote_mr_count() == 0);
        assert_eq!(fabric.live_remote_mr_count(), 0);
        drop(servers);

        // Transition 4: Clean mapped-only local fallback + ResolvedSettings republish!
        let (session_res, fallback_facts) = cuteafd_bench::context::capture_resolved(|| {
            super::super::resolve_live_spark_engram_outcome(&mut pool, outcome)
        });
        assert!(session_res?.is_none());
        assert!(!pool.host.spark_engram_active);
        assert_eq!(pool.host.engram_decision.resolved, ResolvedEngramPlacement::Local);
        assert_eq!(pool.host.mapped.preloaded_bytes, 0);
        assert!(!pool.host_ledger.items.iter().any(|i| i.group == OWNER_V41_ENGRAM_UNCACHED_SCRATCH));
        assert!(pool.host_ledger.items.iter().any(|i| i.group == OWNER_V41_ENGRAM_ROW_CACHE));
        assert!(pool.host_ledger.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")));
        assert_eq!(pool.pages, pages_before);
        assert_eq!(pool.cache_bytes, cache_bytes_before);
        assert_eq!(pool.placement.onboard_layers, onboard_before);

        fallback_facts.apply(&mut ctx);
        assert_eq!(ctx.validate_resolved(), Ok(()));
        assert_eq!(
            ctx.settings
                .iter()
                .find(|s| s.name == "engram-placement")
                .and_then(|s| s.value.as_deref()),
            Some("local")
        );
        Ok(())
    }

    /// Item #821 + Review #3043: End-to-end V4.1 daemon admission + `PlanReport` + `ResolvedSettings`
    /// parity for `HOST_CACHE_PLACEMENT=auto`:
    /// 1. Spacious coordinator RAM -> `Local`, zero `dmabuf_kv_pad_bytes`, `PlanReport` &
    ///    `ResolvedSettings` publish `local`.
    /// 2. Exact boundary (`quota == headroom` stays `Local`, `quota == headroom + 1` promotes to
    ///    `Spark`) + former 18 GiB mismatch band (`(64 GiB, 38 GiB, 32 GiB)` and raptor
    ///    `(192 GiB, 38 GiB, auto)`) stays `Local` in both daemon admission and `cuteafd plan`.
    /// 3. Coordinator host RAM overflow on spacious 2x6 Sparks (both `Onboard::Auto` refine AND
    ///    fixed `Onboard::Layers`) -> promotes `auto -> Spark`, binds exact `dmabuf_kv_pad_bytes`,
    ///    emits `[UNQUALIFIED_WORK]` & exactly ONE structured resolution log (zero probe logs).
    /// 4. Exact Spark attic boundary on 1x4 (`Engram + 32 GiB KV` promotes both; one 2 MiB stripe
    ///    less protects `ENGRAM_PLACEMENT=auto` while explicit `spark` stays KV-first).
    /// 5. RDMA / `GpuLandingProbe` preflight behavior under `auto` vs explicit `spark`.
    #[test]
    fn v41_host_cache_auto_budget_boundaries_dmabuf_pad_non_starvation_and_plan_parity() -> Result<()> {
        use crate::cli::EngramPlacementArg;
        use crate::shared::prefix::{HostBudget, HostCachePlacementArg};
        use cuteafd_core::remote_arena::{
            plan_spark_kv_arena, EngramColumnMap, EngramPlacementMode, HostCachePlacementMode,
            ResolvedEngramPlacement, ResolvedHostCachePlacement, ENGRAM_FP8_ROW_BYTES,
            REMOTE_ARENA_DMABUF_ALIGN, REMOTE_ARENA_STRIPE_BYTES,
        };
        use cuteafd_core::unqualified_work::{UNQUALIFIED_WORK_MARKER, UNQUALIFIED_WORK_TARGET};
        use cuteafd_loader_placement::placement::OnboardSetting;
        use cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting;
        use cuteafd_loader_plan::plan::layout::LayoutOptions;
        use cuteafd_loader_plan::plan::{ExpertPlacement, MediaMode, PlanOptions};
        use cuteafd_loader::plan::plan as run_plan;
        use std::collections::BTreeMap;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Mutex};
        use tracing::field::{Field, Visit};
        use tracing::span::{Attributes, Id, Record};
        use tracing::{Event, Level, Metadata, Subscriber};

        #[derive(Debug, Default)]
        struct Captured {
            target: String,
            level: Option<Level>,
            fields: BTreeMap<String, String>,
        }
        struct Rec<'a>(&'a mut BTreeMap<String, String>);
        impl Visit for Rec<'_> {
            fn record_str(&mut self, field: &Field, value: &str) {
                self.0.insert(field.name().to_owned(), value.to_owned());
            }
            fn record_u64(&mut self, field: &Field, value: u64) {
                self.0.insert(field.name().to_owned(), value.to_string());
            }
            fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                self.0.insert(field.name().to_owned(), format!("{value:?}"));
            }
        }
        struct Capture {
            target_filter: Option<&'static str>,
            events: Arc<Mutex<Vec<Captured>>>,
        }
        impl Subscriber for Capture {
            fn enabled(&self, metadata: &Metadata<'_>) -> bool {
                self.target_filter.is_none_or(|t| metadata.target() == t)
            }
            fn new_span(&self, _: &Attributes<'_>) -> Id { Id::from_u64(1) }
            fn record(&self, _: &Id, _: &Record<'_>) {}
            fn record_follows_from(&self, _: &Id, _: &Id) {}
            fn event(&self, event: &Event<'_>) {
                if self.target_filter.is_some_and(|t| event.metadata().target() != t) {
                    return;
                }
                let mut fields = BTreeMap::new();
                event.record(&mut Rec(&mut fields));
                self.events.lock().unwrap().push(Captured {
                    target: event.metadata().target().to_owned(),
                    level: Some(*event.metadata().level()),
                    fields,
                });
            }
            fn enter(&self, _: &Id) {}
            fn exit(&self, _: &Id) {}
        }

        let dir = tempfile::tempdir()?;
        cuteafd_loader::plan::testing::write_v41_snapshot(dir.path());
        let manifest = cuteafd_loader::plan::testing::write_v41_workspaces(dir.path());
        let catalog = cuteafd_loader::read_expert_catalog(dir.path())?;
        let rtx_total = usize::try_from(cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES)?;
        let expected_dmabuf_pad =
            crate::families::deepseek_v41::v41_backbone_cache::BackboneCache::max_dmabuf_pad_per_gpu()?;
        assert!(expected_dmabuf_pad > 0);

        let make_6spark_args = |onboard: LocalLayers, hc_bytes: HostBudget| {
            let mut a = args(dir.path());
            a.peers = (1..=6)
                .map(|i| format!("10.55.0.{i}:19441").parse().unwrap())
                .collect();
            a.rtx_gpus = 2;
            a.dspark = false;
            a.prefill_batch_tokens = 2048;
            a.prefill_waves = 2;
            a.decode_lanes = Some(2);
            a.decode_rows = DecodeRowsSetting::explicit(64);
            a.max_context_tokens = 262_144;
            a.concurrency = 16;
            a.rtx_expert_layers = onboard;
            a.prefix.prefix_cache_entries = 20;
            a.prefix.host_cache_bytes = hc_bytes;
            a.prefix.host_cache_placement = HostCachePlacementArg::Auto;
            a.engram_placement = EngramPlacementArg::Auto;
            a
        };
        let make_6spark_plan_opts = |host_mem: (u64, u64),
                                     onboard: OnboardSetting,
                                     hc_bytes: Option<u64>,
                                     hc_mode: HostCachePlacementMode| PlanOptions {
            vision: MediaMode::Off,
            audio: MediaMode::Off,
            placement: ExpertPlacement::from_spark_ranks(6),
            coordinator_gpu_budget_bytes: rtx_total as u64,
            inventory_host_memory: Some(host_mem),
            layout: Some(LayoutOptions {
                host_memory: Some(host_mem),
                rtx_bytes: vec![rtx_total as u64; 2],
                spark_rank_parts: vec![(120u64 << 30, 0); 6],
                spark_rank_bytes: vec![120u64 << 30; 6],
                host_cache_bytes: hc_bytes,
                host_cache_placement: hc_mode,
                engram_placement: EngramPlacementMode::Auto,
                onboard: Some(onboard),
                prefill_rows: 2048,
                prefill_waves: 2,
                prefill_lanes: 2,
                decode_lanes: 2,
                decode_rows: 64,
                context_tokens: 262_144,
                concurrency: 16,
                mimo_prefix_entries: 20,
                expert_usage: true,
                native_mtp_layers: 0,
                physical_sms: Some(188),
                workspace_manifest: Some(manifest.clone()),
                ..Default::default()
            }),
            ..Default::default()
        };

        let memory_2rtx = [(80usize << 30, rtx_total), (80usize << 30, rtx_total)];
        let host_192g = (192u64 << 30, 184u64 << 30);
        let host_overflow = (48u64 << 30, 26u64 << 30);
        let spacious_policy = cuteafd_core::memory_policy::MemoryPolicy {
            spark_cap: Some(120u64 << 30),
            ..Default::default()
        };

        // 1. Spacious coordinator RAM (192 GiB) -> auto stays Local, zero dmabuf pad,
        //    PlanReport parity, and ResolvedSettings publishes `local`.
        let fixed_2x6 = spacious_policy.scoped(|| -> Result<u64> {
            let a = make_6spark_args(LocalLayers::Count(0), HostBudget::Auto);
            let (admitted_res, facts) = cuteafd_bench::context::capture_resolved(|| {
                resolve_with_owners_for_host_with_catalog_and_preflight(
                    &a,
                    &memory_2rtx,
                    no_experts(),
                    Vec::new(),
                    &[0, 0],
                    0,
                    &[],
                    &[],
                    &[],
                    None,
                    &[],
                    host_192g,
                    SparkEngramCommitSelection::Policy,
                    Some(&catalog),
                    |_| Ok(()),
                    |_| Ok(()),
                )
            });
            let admitted = admitted_res?;
            assert_eq!(admitted.host_cache_decision.resolved, ResolvedHostCachePlacement::Local);
            assert!(!admitted.spark_host_cache_active());
            assert_eq!(admitted.dmabuf_kv_pad_bytes, vec![0, 0]);
            assert_eq!(admitted.spark_kv_grant, None);
            assert!(admitted.host.host_cache_unqualified_warning.is_none());
            assert_eq!(
                admitted.host.host_budget.fixed_owners,
                admitted.host_ledger.resident_bytes,
                "auto fit fixed_owners must equal solver host_ledger.resident_bytes byte-for-byte"
            );
            let reason_lc = admitted.host_cache_decision.reason.to_ascii_lowercase();
            assert!(!reason_lc.contains("g2") && !reason_lc.contains("g6") && !reason_lc.contains("qualification"));
            assert!(reason_lc.contains("host budget"), "{}", admitted.host_cache_decision.reason);
            let mut ctx = cuteafd_bench::context::ServerContext::default();
            ctx.require_resolved("host-cache-placement");
            ctx.require_resolved("engram-placement");
            facts.apply(&mut ctx);
            assert_eq!(ctx.validate_resolved(), Ok(()));
            assert_eq!(
                ctx.settings.iter().find(|s| s.name == "host-cache-placement").and_then(|s| s.value.as_deref()),
                Some("local")
            );
            assert_eq!(
                ctx.settings.iter().find(|s| s.name == "engram-placement").and_then(|s| s.value.as_deref()),
                Some("spark")
            );

            let report = run_plan(
                dir.path(),
                &make_6spark_plan_opts(host_192g, OnboardSetting::Layers(0), None, HostCachePlacementMode::Auto),
            )?;
            let planned_hc = report
                .host_cache_placement
                .as_ref()
                .expect("V4.1 PlanReport must expose host_cache_placement");
            assert_eq!(planned_hc.resolved, ResolvedHostCachePlacement::Local);
            assert!(!planned_hc.pending_live_commit);
            assert_eq!(planned_hc.status, "local");
            let rendered = cuteafd_loader_plan::plan::render(&report);
            assert!(rendered.contains("host cache local (requested auto;"), "{rendered}");
            assert!(
                report.unqualified_work_warnings.iter().all(|w| w.area != "host_cache_placement"),
                "local host cache must not add host_cache_placement warning"
            );
            Ok(admitted.host_ledger.resident_bytes)
        })?;

        // 2. Exact boundary (`quota == headroom` stays Local; `quota == headroom + 1` promotes to
        //    Spark while explicit Local refuses) + Former 18 GiB mismatch band (`64 GiB / 38 GiB /
        //    32 GiB` and raptor `192 GiB / 38 GiB / auto`) stays Local even with spacious Sparks!
        spacious_policy.scoped(|| -> Result<()> {
            let quota_32g = 32u64 << 30;
            let host_exact = (128u64 << 30, fixed_2x6 + quota_32g);
            let host_short_1 = (128u64 << 30, fixed_2x6 + quota_32g - 1);
            let a_32g = make_6spark_args(LocalLayers::Count(0), HostBudget::Bytes(quota_32g));

            let landing_calls = AtomicUsize::new(0);
            let exact = resolve_with_owners_for_host_with_catalog_and_preflight(
                &a_32g,
                &memory_2rtx,
                no_experts(),
                Vec::new(),
                &[0, 0],
                0,
                &[],
                &[],
                &[],
                None,
                &[],
                host_exact,
                SparkEngramCommitSelection::Policy,
                Some(&catalog),
                |_| Ok(()),
                |_| {
                    landing_calls.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                },
            )?;
            assert_eq!(landing_calls.load(Ordering::Relaxed), 0);
            assert_eq!(exact.host_cache_decision.resolved, ResolvedHostCachePlacement::Local);
            assert_eq!(exact.host_ledger.headroom_bytes, 0);
            assert_eq!(exact.host.prefix_bytes, quota_32g);
            assert_eq!(exact.dmabuf_kv_pad_bytes, vec![0, 0]);

            // One byte less: explicit Local fails host admission, Auto promotes to Spark cleanly!
            let mut local_short = make_6spark_args(LocalLayers::Count(0), HostBudget::Bytes(quota_32g));
            local_short.prefix.host_cache_placement = HostCachePlacementArg::Local;
            assert!(
                resolve_with_owners_for_host_with_catalog_and_preflight(
                    &local_short,
                    &memory_2rtx,
                    no_experts(),
                    Vec::new(),
                    &[0, 0],
                    0,
                    &[],
                    &[],
                    &[],
                    None,
                    &[],
                    host_short_1,
                    SparkEngramCommitSelection::Policy,
                    Some(&catalog),
                    |_| Ok(()),
                    |_| Ok(()),
                )
                .is_err(),
                "explicit Local must refuse `available = fixed + quota - 1`"
            );
            let promoted_1b = resolve_with_owners_for_host_with_catalog_and_preflight(
                &a_32g,
                &memory_2rtx,
                no_experts(),
                Vec::new(),
                &[0, 0],
                0,
                &[],
                &[],
                &[],
                None,
                &[],
                host_short_1,
                SparkEngramCommitSelection::Policy,
                Some(&catalog),
                |_| Ok(()),
                |_| {
                    landing_calls.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                },
            )?;
            assert_eq!(landing_calls.load(Ordering::Relaxed), 1);
            assert_eq!(promoted_1b.host_cache_decision.resolved, ResolvedHostCachePlacement::Spark);
            assert_eq!(promoted_1b.dmabuf_kv_pad_bytes, vec![expected_dmabuf_pad, expected_dmabuf_pad]);

            // Former 18 GiB mismatch band: (64 GiB, 38 GiB, 32 GiB) & raptor (192 GiB, 38 GiB, auto)
            // MUST stay Local in BOTH daemon admission AND offline `cuteafd plan`!
            let a_raptor_band = make_6spark_args(LocalLayers::Count(0), HostBudget::Auto);
            let raptor_band = (192u64 << 30, 38u64 << 30);
            let band_daemon = resolve_with_owners_for_host_with_catalog_and_preflight(
                &a_raptor_band,
                &memory_2rtx,
                no_experts(),
                Vec::new(),
                &[0, 0],
                0,
                &[],
                &[],
                &[],
                None,
                &[],
                raptor_band,
                SparkEngramCommitSelection::Policy,
                Some(&catalog),
                |_| Ok(()),
                |_| {
                    landing_calls.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                },
            )?;
            assert_eq!(landing_calls.load(Ordering::Relaxed), 1, "mismatch band must not touch Spark KV landing probe");
            assert_eq!(band_daemon.host_cache_decision.resolved, ResolvedHostCachePlacement::Local);
            assert_eq!(band_daemon.dmabuf_kv_pad_bytes, vec![0, 0]);
            assert_eq!(band_daemon.host.engram_decision.resolved, ResolvedEngramPlacement::Spark);
            let band_plan = run_plan(
                dir.path(),
                &make_6spark_plan_opts(raptor_band, OnboardSetting::Layers(0), None, HostCachePlacementMode::Auto),
            )?;
            assert_eq!(
                band_plan.host_cache_placement.as_ref().map(|p| p.resolved),
                Some(ResolvedHostCachePlacement::Local)
            );
            Ok(())
        })?;

        // 3. Host RAM overflow (`32 GiB` HostCache on `26 GiB` available RAM) on spacious 2x6 Sparks:
        //    test BOTH `Onboard::Auto` (probe-then-refine) AND fixed `Onboard::Layers(0)`.
        //    Also verifies Nit 6: `"V4.1 HostCache placement resolved"` is logged EXACTLY ONCE
        //    with `requested="auto"` and structured budget fields (never `"requested=local"` during probe).
        let (experts_2rtx, workspace_2rtx) = families::deepseek_v41::expert_inventory(
            &catalog,
            &manifest,
            2048,
            2,
            188,
            2,
            4096,
            64,
            2,
            Default::default(), Default::default())?;
        spacious_policy.scoped(|| -> Result<()> {
            for (label, onboard, experts, workspace) in [
                ("fixed-onboard", LocalLayers::Count(0), no_experts(), Vec::new()),
                ("auto-onboard-refine", LocalLayers::Auto, experts_2rtx.clone(), workspace_2rtx),
            ] {
                let a = make_6spark_args(onboard, HostBudget::Bytes(32u64 << 30));
                let all_logs = Arc::new(Mutex::new(Vec::new()));
                let (admitted_res, facts) = cuteafd_core::test_tracing::with_default(
                    Capture {
                        target_filter: None,
                        events: Arc::clone(&all_logs),
                    },
                    || {
                        cuteafd_bench::context::capture_resolved(|| {
                            resolve_with_owners_for_host_with_catalog_and_preflight(
                                &a,
                                &memory_2rtx,
                                experts,
                                workspace.clone(),
                                &[0, 0],
                                0,
                                &[],
                                &[],
                                &[],
                                None,
                                &[],
                                host_overflow,
                                SparkEngramCommitSelection::Policy,
                                Some(&catalog),
                                |_| Ok(()),
                                |_| Ok(()),
                            )
                        })
                    },
                );
                let admitted = admitted_res.with_context(|| format!("{label} must promote auto -> Spark"))?;
                let hc_logs: Vec<_> = all_logs
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|ev| {
                        ev.fields
                            .get("message")
                            .is_some_and(|m| m.contains("V4.1 HostCache placement resolved"))
                    })
                    .map(|ev| ev.fields.clone())
                    .collect();
                assert_eq!(
                    hc_logs.len(),
                    1,
                    "{label}: must log V4.1 HostCache placement resolved ONCE (no probe log): {hc_logs:?}"
                );
                assert_eq!(hc_logs[0].get("requested").map(String::as_str), Some("auto"), "{label}");
                assert_eq!(hc_logs[0].get("resolved").map(String::as_str), Some("spark"), "{label}");
                assert_eq!(
                    hc_logs[0].get("available").map(String::as_str),
                    Some(host_overflow.1.to_string().as_str()),
                    "{label}"
                );
                assert!(hc_logs[0].get("reserve").is_none(), "{label}");
                assert!(hc_logs[0].contains_key("fixed_owners"), "{label}");
                assert_eq!(
                    hc_logs[0].get("quota").map(String::as_str),
                    Some((32u64 << 30).to_string().as_str()),
                    "{label}"
                );

                assert_eq!(admitted.host_cache_decision.resolved, ResolvedHostCachePlacement::Spark, "{label}");
                assert!(admitted.spark_host_cache_active(), "{label}");
                assert_eq!(
                    admitted.prefix_mark_slots, 42,
                    "{label}: auto -> Spark must reserve full host-off mark slot count (42 at C16/20 entries)"
                );
                assert!(admitted.spark_kv_grant.is_some(), "{label}");
                assert_eq!(admitted.host.prefix_bytes, 0, "{label}: zero coordinator double-charge");
                assert_eq!(admitted.host_ledger.host_budget_bytes, 0, "{label}");
                assert_eq!(
                    admitted.dmabuf_kv_pad_bytes,
                    vec![expected_dmabuf_pad, expected_dmabuf_pad],
                    "{label}: auto-promoted Spark HostCache must bind exact dmabuf_kv_pad_bytes after refine"
                );
                for gpu in 0..2 {
                    assert!(
                        admitted.placement.items[gpu].iter().any(|item| {
                            item.group == "dmabuf KV plane alignment"
                                && item.bytes == expected_dmabuf_pad as u64
                        }),
                        "{label}: GPU {gpu} device ledger missing dmabuf KV plane alignment owner"
                    );
                }
                assert_eq!(admitted.host.engram_decision.resolved, ResolvedEngramPlacement::Spark, "{label}");
                let warn = admitted
                    .host
                    .host_cache_unqualified_warning
                    .as_ref()
                    .expect("auto -> Spark must record [UNQUALIFIED_WORK] warning");
                assert_eq!(warn.area, "host_cache_placement");
                assert_eq!(warn.cell, "2xRTX+6xSpark/spark-kv");

                let mut ctx = cuteafd_bench::context::ServerContext::default();
                ctx.require_resolved("host-cache-placement");
                facts.apply(&mut ctx);
                assert_eq!(ctx.validate_resolved(), Ok(()));
                assert_eq!(
                    ctx.settings.iter().find(|s| s.name == "host-cache-placement").and_then(|s| s.value.as_deref()),
                    Some("spark"),
                    "{label}"
                );
            }

            let report = run_plan(
                dir.path(),
                &make_6spark_plan_opts(
                    host_overflow,
                    OnboardSetting::Auto,
                    Some(32u64 << 30),
                    HostCachePlacementMode::Auto,
                ),
            )?;
            let planned_hc = report
                .host_cache_placement
                .as_ref()
                .expect("V4.1 overflow PlanReport must expose host_cache_placement");
            assert_eq!(planned_hc.resolved, ResolvedHostCachePlacement::Spark);
            assert!(planned_hc.pending_live_commit);
            assert_eq!(planned_hc.status, "spark (pending live commit)");
            let expected_target_marks_42 =
                families::deepseek_v41::resident::prefix_arena_bytes(42, false, 2)?[0];
            assert!(
                report
                    .memory_layout
                    .as_ref()
                    .expect("PlanReport must include memory_layout")
                    .devices[0]
                    .items
                    .iter()
                    .any(|item| {
                        item.group == "target snapshot arenas" && item.bytes == expected_target_marks_42
                    }),
                "PlanReport GPU0 must charge 42-slot host-off target snapshot arenas on auto -> Spark"
            );
            let rendered = cuteafd_loader_plan::plan::render(&report);
            assert!(
                rendered.contains("host cache spark (pending live commit) (requested auto;"),
                "{rendered}"
            );
            let emitted = Arc::new(Mutex::new(Vec::new()));
            cuteafd_core::test_tracing::with_default(
                Capture {
                    target_filter: Some(UNQUALIFIED_WORK_TARGET),
                    events: Arc::clone(&emitted),
                },
                || {
                    report.emit_unqualified_work_warnings();
                },
            );
            let evs = emitted.lock().unwrap();
            assert!(
                evs.iter().any(|ev| {
                    ev.target == UNQUALIFIED_WORK_TARGET
                        && ev.level == Some(Level::WARN)
                        && ev.fields.get("marker").map(String::as_str) == Some(UNQUALIFIED_WORK_MARKER)
                        && ev.fields.get("area").map(String::as_str) == Some("host_cache_placement")
                        && ev.fields.get("cell").map(String::as_str) == Some("2xRTX+6xSpark/spark-kv")
                }),
                "PlanReport::emit_unqualified_work_warnings must emit host_cache_placement warning: {evs:?}"
            );
            Ok(())
        })?;

        // 4. Exact Spark attic boundary + former mismatch band on 1x4:
        //    - Former mismatch band `(64 GiB total, 38 GiB available, 32 GiB quota)` with spacious
        //      Sparks stays `Local` (admissible locally!) while `ENGRAM_PLACEMENT=auto` stays `Spark`.
        //    - Under host overflow (`48 GiB / 26 GiB`, `32 GiB` quota):
        //      * Exact `Engram + 32 GiB KV` Spark attic promotes BOTH to `Spark`.
        //      * One 2 MiB stripe less keeps `ENGRAM_PLACEMENT=auto` on Sparks and refuses auto KV
        //        promotion (causing host admission to refuse the 26 GiB host shortfall instead of
        //        starving Engram), while explicit `spark` STILL reserves KV first!
        let four_peers: Vec<std::net::SocketAddr> = (1..=4)
            .map(|i| format!("10.55.0.{i}:19441").parse().unwrap())
            .collect();
        let make_1x4_base = || {
            let mut a = args(dir.path());
            a.peers = four_peers.clone();
            a.rtx_gpus = 1;
            a.dspark = false;
            a.rtx_expert_layers = LocalLayers::Count(10);
            a.max_context_tokens = 262_144;
            a.concurrency = 16;
            a.prefix.host_cache_bytes = HostBudget::Bytes(32u64 << 30);
            a.engram_placement = EngramPlacementArg::Auto;
            a
        };
        let base_1x4 = make_1x4_base();
        let fp8_4_map = EngramColumnMap::for_v41(ENGRAM_FP8_ROW_BYTES, 4)?;
        let engram_4_req =
            fp8_4_map.per_rank_accounting(REMOTE_ARENA_DMABUF_ALIGN as u64)?.total_bytes();
        let kv_4_req = plan_spark_kv_arena(
            &[u64::MAX; 4],
            32u64 << 30,
            REMOTE_ARENA_DMABUF_ALIGN as u64,
        )?
        .per_rank_accounting
        .total_bytes();
        let spark_used_1x4 = {
            let dummy = [(128u64 << 30, 0); 4];
            let spark_layers: Vec<usize> = (10..40).collect();
            let spark_io = spark_model(
                &catalog,
                cuteafd_core::coordinator_programs::v41_live_rows(base_1x4.prefill_batch_tokens)
                    .context("live prefill rows")?,
                base_1x4.prefill_waves,
                base_1x4.resolved_decode_lanes(),
                base_1x4.resolved_decode_rows(),
                false,
                4,
            )?
            .ring_bytes(catalog.routed_experts().geometry()?)? as u64;
            let leftovers = families::deepseek_v41::admission::v41_spark_leftover_bytes(
                &catalog,
                &dummy,
                &spark_layers,
                u64::from(base_1x4.prefill_waves),
                spark_io,
                &[],
            )?;
            dummy[0].0 - leftovers[0]
        };
        let memory_1rtx = [(80usize << 30, rtx_total)];
        let exact_both_policy = cuteafd_core::memory_policy::MemoryPolicy {
            spark_cap: Some(spark_used_1x4 + engram_4_req + kv_4_req),
            ..Default::default()
        };
        exact_both_policy.scoped(|| -> Result<()> {
            // Former 18 GiB mismatch band `(64 GiB, 38 GiB, 32 GiB)` stays Local even when Sparks
            // fit both Engram and 32 GiB KV!
            let mut band_1x4 = make_1x4_base();
            band_1x4.prefix.host_cache_placement = HostCachePlacementArg::Auto;
            let admitted_band = resolve_with_owners_for_host_with_catalog_and_preflight(
                &band_1x4,
                &memory_1rtx,
                no_experts(),
                Vec::new(),
                &[0],
                0,
                &[],
                &[],
                &[],
                None,
                &[],
                (64u64 << 30, 38u64 << 30),
                SparkEngramCommitSelection::Policy,
                Some(&catalog),
                |_| Ok(()),
                |_| unreachable!("local fit in former mismatch band must skip landing probe"),
            )?;
            assert_eq!(admitted_band.host_cache_decision.resolved, ResolvedHostCachePlacement::Local);
            assert_eq!(admitted_band.dmabuf_kv_pad_bytes, vec![0]);
            assert_eq!(admitted_band.host.engram_decision.resolved, ResolvedEngramPlacement::Spark);

            // Host overflow with exact `Engram + KV` Spark attic promotes BOTH to Spark!
            let admitted_both = resolve_with_owners_for_host_with_catalog_and_preflight(
                &band_1x4,
                &memory_1rtx,
                no_experts(),
                Vec::new(),
                &[0],
                0,
                &[],
                &[],
                &[],
                None,
                &[],
                host_overflow,
                SparkEngramCommitSelection::Policy,
                Some(&catalog),
                |_| Ok(()),
                |_| Ok(()),
            )?;
            assert_eq!(admitted_both.host_cache_decision.resolved, ResolvedHostCachePlacement::Spark);
            assert_eq!(admitted_both.host.engram_decision.resolved, ResolvedEngramPlacement::Spark);
            assert_eq!(admitted_both.dmabuf_kv_pad_bytes, vec![expected_dmabuf_pad]);
            Ok(())
        })?;

        let one_stripe_short_policy = cuteafd_core::memory_policy::MemoryPolicy {
            spark_cap: Some(spark_used_1x4 + engram_4_req + kv_4_req - REMOTE_ARENA_STRIPE_BYTES as u64),
            ..Default::default()
        };
        one_stripe_short_policy.scoped(|| -> Result<()> {
            // One 2 MiB stripe short on Sparks + host overflow: auto refuses to starve Engram
            // (stays Local and refuses the 26 GiB coordinator host RAM shortfall).
            let mut auto_1x4 = make_1x4_base();
            auto_1x4.prefix.host_cache_placement = HostCachePlacementArg::Auto;
            assert!(
                resolve_with_owners_for_host_with_catalog_and_preflight(
                    &auto_1x4,
                    &memory_1rtx,
                    no_experts(),
                    Vec::new(),
                    &[0],
                    0,
                    &[],
                    &[],
                    &[],
                    None,
                    &[],
                    host_overflow,
                    SparkEngramCommitSelection::Policy,
                    Some(&catalog),
                    |_| Ok(()),
                    |_| unreachable!("non-starvation guard must reject before landing probe"),
                )
                .is_err(),
                "auto must not starve ENGRAM_PLACEMENT=auto off Sparks when one stripe short"
            );

            // Explicit HOST_CACHE_PLACEMENT=spark on the exact same one-stripe-short attic STILL
            // reserves KV first (`SPARK_ADMISSION_ORDER`) and moves Engram to Local!
            let mut explicit_1x4 = make_1x4_base();
            explicit_1x4.prefix.host_cache_placement = HostCachePlacementArg::Spark;
            let admitted_explicit = resolve_with_owners_for_host_with_catalog_and_preflight(
                &explicit_1x4,
                &memory_1rtx,
                no_experts(),
                Vec::new(),
                &[0],
                0,
                &[],
                &[],
                &[],
                None,
                &[],
                host_overflow,
                SparkEngramCommitSelection::Policy,
                Some(&catalog),
                |_| Ok(()),
                |_| Ok(()),
            )?;
            assert_eq!(admitted_explicit.host_cache_decision.resolved, ResolvedHostCachePlacement::Spark);
            assert_eq!(admitted_explicit.dmabuf_kv_pad_bytes, vec![expected_dmabuf_pad]);
            assert_eq!(admitted_explicit.host.engram_decision.resolved, ResolvedEngramPlacement::Local);
            assert!(admitted_explicit.host.host_cache_unqualified_warning.is_none());
            Ok(())
        })?;

        // 5. RDMA / GpuLandingProbe preflight failures under HOST_CACHE_PLACEMENT=auto vs spark:
        //    - When local fits: RDMA OK + GpuLandingProbe FAIL keeps HostCache Local (skipping
        //      landing probe) while ENGRAM_PLACEMENT=auto STILL promotes to Spark; RDMA FAIL keeps
        //      BOTH Local cleanly.
        //    - On host overflow: GpuLandingProbe FAIL prevents auto from promoting to Spark.
        //    - Explicit HOST_CACHE_PLACEMENT=spark + GpuLandingProbe FAIL refuses fail-closed.
        spacious_policy.scoped(|| -> Result<()> {
            let a = make_6spark_args(LocalLayers::Count(0), HostBudget::Bytes(32u64 << 30));
            let (probe_ok_local, facts) = cuteafd_bench::context::capture_resolved(|| {
                resolve_with_owners_for_host_with_catalog_and_preflight(
                    &a,
                    &memory_2rtx,
                    no_experts(),
                    Vec::new(),
                    &[0, 0],
                    0,
                    &[],
                    &[],
                    &[],
                    None,
                    &[],
                    host_192g,
                    SparkEngramCommitSelection::Policy,
                    Some(&catalog),
                    |_| Ok(()),
                    |_| anyhow::bail!("GPU 0 failed RemoteArena GPUDirect dma-buf landing probe"),
                )
            });
            let local_ok = probe_ok_local?;
            assert_eq!(local_ok.host_cache_decision.resolved, ResolvedHostCachePlacement::Local);
            assert_eq!(local_ok.dmabuf_kv_pad_bytes, vec![0, 0]);
            assert_eq!(local_ok.host.engram_decision.resolved, ResolvedEngramPlacement::Spark);
            let mut ctx = cuteafd_bench::context::ServerContext::default();
            ctx.require_resolved("host-cache-placement");
            ctx.require_resolved("engram-placement");
            facts.apply(&mut ctx);
            assert_eq!(ctx.validate_resolved(), Ok(()));
            assert_eq!(
                ctx.settings.iter().find(|s| s.name == "host-cache-placement").and_then(|s| s.value.as_deref()),
                Some("local")
            );
            assert_eq!(
                ctx.settings.iter().find(|s| s.name == "engram-placement").and_then(|s| s.value.as_deref()),
                Some("spark")
            );

            let rdma_fail = resolve_with_owners_for_host_with_catalog_and_preflight(
                &a,
                &memory_2rtx,
                no_experts(),
                Vec::new(),
                &[0, 0],
                0,
                &[],
                &[],
                &[],
                None,
                &[],
                host_192g,
                SparkEngramCommitSelection::Policy,
                Some(&catalog),
                |_| anyhow::bail!("Spark rank 1 routes via mlx5_1 which differs from rank 0 route mlx5_0"),
                |_: &()| unreachable!("GpuLandingProbe must not run after RDMA route failure"),
            )?;
            assert_eq!(rdma_fail.host_cache_decision.resolved, ResolvedHostCachePlacement::Local);
            assert_eq!(rdma_fail.host.engram_decision.resolved, ResolvedEngramPlacement::Local);
            assert_eq!(rdma_fail.dmabuf_kv_pad_bytes, vec![0, 0]);

            // On genuine host overflow, failing GpuLandingProbe prevents auto->spark promotion.
            assert!(
                resolve_with_owners_for_host_with_catalog_and_preflight(
                    &a,
                    &memory_2rtx,
                    no_experts(),
                    Vec::new(),
                    &[0, 0],
                    0,
                    &[],
                    &[],
                    &[],
                    None,
                    &[],
                    host_overflow,
                    SparkEngramCommitSelection::Policy,
                    Some(&catalog),
                    |_| Ok(()),
                    |_| anyhow::bail!("GPU 0 failed RemoteArena GPUDirect dma-buf landing probe"),
                )
                .is_err()
            );

            let mut explicit_spark = a;
            explicit_spark.prefix.host_cache_placement = HostCachePlacementArg::Spark;
            let err = resolve_with_owners_for_host_with_catalog_and_preflight(
                &explicit_spark,
                &memory_2rtx,
                no_experts(),
                Vec::new(),
                &[0, 0],
                0,
                &[],
                &[],
                &[],
                None,
                &[],
                host_192g,
                SparkEngramCommitSelection::Policy,
                Some(&catalog),
                |_| Ok(()),
                |_| anyhow::bail!("GPU 0 failed RemoteArena GPUDirect dma-buf landing probe"),
            )
            .err()
            .expect("explicit HOST_CACHE_PLACEMENT=spark must fail closed on GpuLandingProbe error");
            assert!(format!("{err:#}").contains("HOST_CACHE_PLACEMENT=spark refused:"));
            Ok(())
        })?;

        Ok(())
    }

    /// Review #3043 `[IMPORTANT] 2` + Review #3048 `[IMPORTANT] 1` & `[NIT] 2, 4`: Live Spark
    /// `remote-arena/kv` setup/attach failure under a real `MockControlFabric` /
    /// `LoopbackSparkControlServer` driver:
    /// 1. `HOST_CACHE_PLACEMENT=auto` on Spark refusal -> confirmed all-rank cleanup, falls back
    ///    cleanly to `Off` (republishing `host-cache-placement = off`), keeps the full 42-slot
    ///    host-off GPU prefix mark arena reserved at admission, and a real `PrefixCache` built via
    ///    `scheduler::prefix_config_for` retains > 2 (5) distinct prompts with 0 evictions.
    /// 2. Coordinator-side pre-Spark setup error (unusable `GpuLandingProbe`) -> `DeclinedAndReleased`:
    ///    `auto` falls back cleanly to `Off`, while explicit `spark` (2 staging slots) fails closed.
    /// 3. Explicit `HOST_CACHE_PLACEMENT=spark` on the refusing Spark rank -> fails closed.
    /// 4. Unconfirmed Spark cleanup (unreachable peer -> `Fatal`) -> fails closed even under `auto`.
    #[test]
    fn v41_live_spark_kv_attach_failure_auto_fallbacks_and_explicit_spark_fails_closed() -> Result<()> {
        use crate::cli::EngramPlacementArg;
        use crate::shared::prefix::remote_copy::RegisteredDeviceRegion;
        use crate::shared::prefix::{HostBudget, HostCachePlacementArg, HostTier};
        use cuteafd_core::memory_layout::{Basis, Category};
        use cuteafd_core::prefix::SnapshotKind;
        use cuteafd_core::remote_arena::{ResolvedHostCachePlacement, REMOTE_ARENA_THP_BYTES};
        use cuteafd_engine::prefix::{
            After, BoxError, FamilyLayout, MarkSlot, PrefixCache as EnginePrefixCache,
            PrefixFamily, TailCopy,
        };
        use cuteafd_ffi::CuteafdDeviceBuffer;
        use cuteafd_hostcache::copy::{DeviceRange, StubCopyEngine};
        use cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting;
        use cuteafd_transport::remote_arena::control::test_fabric::{
            LoopbackSparkControlServer, MockControlFabric,
        };
        use cuteafd_transport::remote_arena::{SparkControlPeer, SparkRemoteArenaHost};
        use cuteafd_transport::GpuLandingProbe;
        use std::sync::Arc;

        struct CpuV41Family(FamilyLayout);
        struct CpuPlacement {
            pages: Vec<u32>,
            len: usize,
        }
        impl PrefixFamily<()> for CpuV41Family {
            type Placement = CpuPlacement;
            fn layout(&self) -> FamilyLayout { self.0 }
            fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
                cuteafd_engine::prefix::FamilyKvTierSpec::test_only(
                    "deepseek_v41_cpu_test",
                    self.0.page_rows,
                    self.0.mark_bytes > 0,
                    self.0.page_owners == cuteafd_engine::prefix::PageOwners::Parity,
                    self.0.draft_bytes > 0 || self.0.draft_page_bytes > 0,
                )
            }
            fn pages<'p>(&self, p: &'p CpuPlacement) -> &'p [u32] { &p.pages }
            fn commit_point(&self, p: &CpuPlacement) -> usize { p.len }
            fn capture(&self, _: MarkSlot, _: &CpuPlacement, _: usize) -> std::result::Result<(), BoxError> { Ok(()) }
            fn restore(&self, _: Option<MarkSlot>, p: &mut CpuPlacement, len: usize) -> std::result::Result<(), BoxError> {
                p.len = len;
                Ok(())
            }
            fn copy_rows(&self, _: TailCopy) -> std::result::Result<(), BoxError> { Ok(()) }
            fn drain(&self) -> std::result::Result<(), BoxError> { Ok(()) }
            fn page_segments(&self, _: u32) -> Vec<DeviceRange> { Vec::new() }
            fn mark_segments(&self, _: MarkSlot) -> Vec<DeviceRange> { Vec::new() }
        }

        let _telemetry_lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        let dir = tempfile::tempdir()?;
        cuteafd_loader::plan::testing::write_v41_snapshot(dir.path());
        let catalog = cuteafd_loader::read_expert_catalog(dir.path())?;
        let rtx_total = usize::try_from(cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES)?;
        let memory_2rtx = [(80usize << 30, rtx_total), (80usize << 30, rtx_total)];
        let spacious_policy = cuteafd_core::memory_policy::MemoryPolicy {
            spark_cap: Some(120u64 << 30),
            ..Default::default()
        };

        let make_args = |hc_mode: HostCachePlacementArg, hc_bytes: u64| {
            let mut a = args(dir.path());
            a.peers = (1..=6)
                .map(|i| format!("10.55.0.{i}:19441").parse().unwrap())
                .collect();
            a.rtx_gpus = 2;
            a.dspark = true;
            a.prefill_batch_tokens = 2048;
            a.prefill_waves = 2;
            a.decode_lanes = Some(2);
            a.decode_rows = DecodeRowsSetting::explicit(64);
            a.max_context_tokens = 262_144;
            a.concurrency = 16;
            a.rtx_expert_layers = LocalLayers::Count(0);
            a.prefix.prefix_cache_entries = 20;
            a.prefix.host_cache_bytes = HostBudget::Bytes(hc_bytes);
            a.prefix.host_cache_placement = hc_mode;
            a.engram_placement = EngramPlacementArg::Auto;
            a
        };

        let fabric = MockControlFabric::new();
        let s0 = LoopbackSparkControlServer::spawn_serial(Arc::new(SparkRemoteArenaHost::new(
            0,
            7401,
            fabric.responder_driver(0, false),
            None,
        )));
        let s1_refuse = LoopbackSparkControlServer::spawn_serial(Arc::new(
            SparkRemoteArenaHost::new(1, 7402, fabric.responder_driver(1, true), None),
        ));
        let initiator = fabric.initiator_driver();
        let refuse_peers = vec![
            SparkControlPeer { rank: 0, addr: s0.addr, worker_session_id: 7401 },
            SparkControlPeer { rank: 1, addr: s1_refuse.addr, worker_session_id: 7402 },
        ];
        let make_probe = |registered: bool| GpuLandingProbe {
            rdma_device: "mlx5_mock".into(),
            cuda_device: 0,
            dma_buf: true,
            gpudirect_rdma: true,
            writes_ordering: 100,
            can_flush_remote_writes: false,
            flush_writes_options: 0,
            same_root_complex: true,
            rdma_root_bus: "pci0000:00".into(),
            gpu_root_bus: "pci0000:00".into(),
            registered,
            gpu_gbps: 45.0,
            host_gbps: 50.0,
            status: if registered { "ok" } else { "error" }.into(),
            error: (!registered).then(|| "simulated dma-buf landing probe failure".into()),
        };
        let ok_probes = [make_probe(true)];
        let bad_probes = [make_probe(false)];
        let dev_region = RegisteredDeviceRegion {
            buffer: CuteafdDeviceBuffer {
                ptr: 0x50_0000 as *mut std::ffi::c_void,
                bytes: 256 * 1024,
                device_id: 0,
                flags: 0,
            },
            read_landing_region: 1,
            write_source_region: 1,
        };
        let layout = super::super::prefix::layout(64, true);
        assert_eq!(
            layout.mark_bytes, 2_922_816,
            "standard V4.1 dSpark mark must include backbone + 3 drafter rings (~2.9 MB)"
        );
        let base_target_marks = families::deepseek_v41::resident::prefix_arena_bytes(2, false, 2)?[0];
        let host_off_target_marks =
            families::deepseek_v41::resident::prefix_arena_bytes(42, false, 2)?[0];
        let base_draft_marks = families::deepseek_v41::resident::draft_prefix_arena_bytes(2)?;
        let host_off_draft_marks = families::deepseek_v41::resident::draft_prefix_arena_bytes(42)?;
        let base_mark_owner = [Demand::new(
            0,
            Category::Prefix,
            "target snapshot arenas",
            base_target_marks,
            Basis::Formula,
        )];
        let base_tp2_load_phase = 4u64 << 30;
        let base_startup = [Demand::new(
            0,
            Category::Staging,
            "dSpark TP2 load phase",
            base_tp2_load_phase,
            Basis::Exact,
        )];
        let base_draft = families::deepseek_v41::DraftInventory {
            marks: base_draft_marks,
            ..Default::default()
        };

        spacious_policy.scoped(|| -> Result<()> {
            let quota_32g = 32u64 << 30;
            let a_32g = make_args(HostCachePlacementArg::Auto, quota_32g);
            let spark_cfg_32g = a_32g.prefix.host_config_for_placement(
                layout,
                a_32g.max_context_tokens as usize,
                quota_32g,
                true,
            )?;

            // --- Case 1: HOST_CACHE_PLACEMENT=auto -> Off on Spark refusal + full host-off GPU retention ---
            let mut admitted_off_fb = resolve_with_owners_for_host_with_catalog_and_preflight(
                &a_32g,
                &memory_2rtx,
                no_experts(),
                Vec::new(),
                &[0, 0],
                0,
                &base_mark_owner,
                &[],
                &base_startup,
                Some(&base_draft),
                &[],
                (48u64 << 30, 26u64 << 30),
                SparkEngramCommitSelection::Policy,
                Some(&catalog),
                |_| Ok(()),
                |_| Ok(()),
            )?;
            assert_eq!(admitted_off_fb.host_cache_decision.resolved, ResolvedHostCachePlacement::Spark);
            assert_eq!(admitted_off_fb.prefix_mark_slots, 42);
            assert!(
                admitted_off_fb.placement.items[0].iter().any(|item| {
                    item.group == "target snapshot arenas" && item.bytes == host_off_target_marks
                }),
                "auto -> Spark admission must upgrade GPU0 target snapshot arenas to 42 host-off slots"
            );
            assert!(
                admitted_off_fb.placement.items[1].iter().any(|item| {
                    item.group == "dSpark marks" && item.bytes == host_off_draft_marks
                }),
                "auto -> Spark admission with dSpark must upgrade GPU1 dSpark marks to 42 host-off slots"
            );
            let gpu0 = cuteafd_loader_placement::placement::planner::Location::coordinator(0);
            let load_phase = cuteafd_loader_placement::placement::planner::Phase::Load;
            let gpu0_load_base_auto: u64 = admitted_off_fb
                .solved
                .facts
                .allocations
                .iter()
                .filter(|a| a.location == gpu0 && a.lifetime.first == load_phase)
                .map(|a| a.bytes)
                .sum();
            let tp2_load_delta_auto = admitted_off_fb
                .solved
                .facts
                .sequential
                .iter()
                .flat_map(|s| &s.members)
                .find(|m| m.location == gpu0 && m.group == "dSpark TP2 load phase")
                .map(|m| m.bytes)
                .expect("auto -> Spark admission must keep GPU0 dSpark TP2 load phase sequential peak");
            assert_eq!(
                tp2_load_delta_auto,
                base_tp2_load_phase
                    - base_target_marks
                    - admitted_off_fb.dmabuf_kv_pad_bytes[0] as u64,
                "auto -> Spark admission with dSpark must upgrade TP2 load-phase coexistence by delta_target so staging headroom is not shrunk"
            );
            let outcome_1 = HostTier::build_spark_outcome_with_probe_and_driver(
                &ok_probes,
                &refuse_peers,
                REMOTE_ARENA_THP_BYTES,
                Arc::clone(&initiator),
                vec![dev_region],
            );
            let (res_1, facts_1) = cuteafd_bench::context::capture_resolved(|| {
                super::super::scheduler::resolve_live_spark_host_tier(
                    &mut admitted_off_fb,
                    spark_cfg_32g.clone(),
                    outcome_1,
                    |_| "remote-engine",
                )
            });
            assert!(res_1?.is_none(), "auto fallback must disable host tier (`Off`) on Spark refusal");
            assert_eq!(admitted_off_fb.host_cache_decision.resolved, ResolvedHostCachePlacement::Off);
            assert!(!admitted_off_fb.spark_host_cache_active());
            assert_eq!(admitted_off_fb.spark_kv_grant, None);
            assert_eq!(admitted_off_fb.host.prefix_bytes, 0);
            assert_eq!(admitted_off_fb.host_ledger.host_budget_bytes, 0);
            assert!(!s0.host.has_committed_kv() && !s1_refuse.host.has_committed_kv());
            let mut ctx_1 = cuteafd_bench::context::ServerContext::default();
            ctx_1.require_resolved("host-cache-placement");
            facts_1.apply(&mut ctx_1);
            assert_eq!(ctx_1.validate_resolved(), Ok(()));
            assert_eq!(
                ctx_1.settings.iter().find(|s| s.name == "host-cache-placement").and_then(|s| s.value.as_deref()),
                Some("off")
            );

            // Real PrefixCache exercise after Off fallback: must retain > 2 (5) distinct prompts
            // without evicting on snapshot 3 (Review #3048 [IMPORTANT] 1).
            let prefix_cfg = super::super::scheduler::prefix_config_for(
                &a_32g,
                &admitted_off_fb,
                admitted_off_fb.prefix_mark_slots,
            )?;
            assert_eq!(prefix_cfg.mark_slots, 42);
            let family = CpuV41Family(layout);
            let mut cache = EnginePrefixCache::<StubCopyEngine, ()>::new(layout, prefix_cfg, None)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let prompts: Vec<Vec<u32>> = (0u32..5)
                .map(|i| (0u32..128).map(|t| 10_000 + i * 1_000 + t).collect())
                .collect();
            for prompt in &prompts {
                let adm = cache
                    .admit(&family, prompt, prompt.len(), false, |pages| CpuPlacement {
                        pages,
                        len: prompt.len(),
                    })
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                let captured = cache
                    .capture(
                        &family,
                        SnapshotKind::Prompt,
                        prompt,
                        &adm.placement,
                        After { greedy: Some(1), logits: None },
                    )
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                assert!(captured, "Off fallback must capture all 5 prompts without skipping");
                cache
                    .release(&family, &adm.placement.pages)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
            }
            let stats = cache.stats();
            assert_eq!(stats.mark_slots, 42);
            assert_eq!(stats.entries_prompt, 5, "all 5 prompts must stay retained after Off fallback");
            assert_eq!(stats.marks_in_use, 5);
            assert_eq!(stats.evictions, 0, "must not evict at snapshot 3 after Off fallback");
            assert_eq!(stats.capture_skips, 0);
            for prompt in &prompts {
                assert_eq!(cache.peek(prompt, false), 128, "every retained prompt must still hit");
            }

            // --- Case 2: Coordinator pre-Spark setup error -> auto falls back to Off, explicit spark fails closed ---
            let mut admitted_pre_auto = resolve_with_owners_for_host_with_catalog_and_preflight(
                &a_32g,
                &memory_2rtx,
                no_experts(),
                Vec::new(),
                &[0, 0],
                0,
                &base_mark_owner,
                &[],
                &base_startup,
                Some(&base_draft),
                &[],
                (48u64 << 30, 26u64 << 30),
                SparkEngramCommitSelection::Policy,
                Some(&catalog),
                |_| Ok(()),
                |_| Ok(()),
            )?;
            let pre_outcome_auto = HostTier::build_spark_outcome_with_probe_and_driver(
                &bad_probes,
                &refuse_peers,
                REMOTE_ARENA_THP_BYTES,
                Arc::clone(&initiator),
                vec![dev_region],
            );
            let (res_pre, facts_pre) = cuteafd_bench::context::capture_resolved(|| {
                super::super::scheduler::resolve_live_spark_host_tier(
                    &mut admitted_pre_auto,
                    spark_cfg_32g.clone(),
                    pre_outcome_auto,
                    |_| "remote-engine",
                )
            });
            assert!(res_pre?.is_none(), "pre-Spark coordinator setup error under auto must fall back cleanly to Off");
            assert_eq!(admitted_pre_auto.host_cache_decision.resolved, ResolvedHostCachePlacement::Off);
            assert_eq!(
                super::super::scheduler::prefix_config_for(
                    &a_32g,
                    &admitted_pre_auto,
                    admitted_pre_auto.prefix_mark_slots,
                )?
                .mark_slots,
                42
            );
            let mut ctx_pre = cuteafd_bench::context::ServerContext::default();
            ctx_pre.require_resolved("host-cache-placement");
            facts_pre.apply(&mut ctx_pre);
            assert_eq!(
                ctx_pre.settings.iter().find(|s| s.name == "host-cache-placement").and_then(|s| s.value.as_deref()),
                Some("off")
            );

            // --- Case 3: Explicit HOST_CACHE_PLACEMENT=spark keeps 2 staging slots and fails closed ---
            let a_explicit = make_args(HostCachePlacementArg::Spark, quota_32g);
            let mut admitted_explicit = resolve_with_owners_for_host_with_catalog_and_preflight(
                &a_explicit,
                &memory_2rtx,
                no_experts(),
                Vec::new(),
                &[0, 0],
                0,
                &base_mark_owner,
                &[],
                &base_startup,
                Some(&base_draft),
                &[],
                (192u64 << 30, 184u64 << 30),
                SparkEngramCommitSelection::Policy,
                Some(&catalog),
                |_| Ok(()),
                |_| Ok(()),
            )?;
            assert_eq!(admitted_explicit.prefix_mark_slots, 2, "explicit spark keeps 2 staging slots");
            assert!(
                admitted_explicit.placement.items[0].iter().any(|item| {
                    item.group == "target snapshot arenas" && item.bytes == base_target_marks
                }),
                "explicit spark must not pay host-off mark arena overhead"
            );
            assert!(
                admitted_explicit.placement.items[1].iter().any(|item| {
                    item.group == "dSpark marks" && item.bytes == base_draft_marks
                }),
                "explicit spark with dSpark must keep 2-slot GPU1 dSpark staging marks"
            );
            let gpu0_load_base_explicit: u64 = admitted_explicit
                .solved
                .facts
                .allocations
                .iter()
                .filter(|a| a.location == gpu0 && a.lifetime.first == load_phase)
                .map(|a| a.bytes)
                .sum();
            let tp2_load_delta_explicit = admitted_explicit
                .solved
                .facts
                .sequential
                .iter()
                .flat_map(|s| &s.members)
                .find(|m| m.location == gpu0 && m.group == "dSpark TP2 load phase")
                .map(|m| m.bytes)
                .expect("explicit spark admission must keep GPU0 dSpark TP2 load phase sequential peak");
            assert_eq!(
                tp2_load_delta_explicit,
                base_tp2_load_phase
                    - base_target_marks
                    - admitted_explicit.dmabuf_kv_pad_bytes[0] as u64,
                "explicit spark must keep base GPU0 dSpark TP2 load phase"
            );
            assert_eq!(
                (gpu0_load_base_auto + tp2_load_delta_auto)
                    - (gpu0_load_base_explicit + tp2_load_delta_explicit),
                host_off_target_marks - base_target_marks,
                "auto -> Spark GPU0 Load coexistence peak must exceed explicit spark by exact target mark delta"
            );
            for (label, probes) in [("pre-spark-setup", &bad_probes), ("spark-refuse", &ok_probes)] {
                let outcome = HostTier::build_spark_outcome_with_probe_and_driver(
                    probes,
                    &refuse_peers,
                    REMOTE_ARENA_THP_BYTES,
                    Arc::clone(&initiator),
                    vec![dev_region],
                );
                let err = super::super::scheduler::resolve_live_spark_host_tier(
                    &mut admitted_explicit,
                    spark_cfg_32g.clone(),
                    outcome,
                    |_| "remote-engine",
                )
                .err()
                .with_context(|| format!("explicit spark must fail closed on {label}"))?;
                assert!(
                    format!("{err:#}").contains("HOST_CACHE_PLACEMENT=spark refused during live Spark KV attach"),
                    "{label}: {err:#}"
                );
            }

            // --- Case 4: Unconfirmed Spark cleanup (`Fatal`) fails closed even under `auto` ---
            let dead_addr = {
                let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
                listener.local_addr()?
            };
            let dead_peers = vec![
                SparkControlPeer { rank: 0, addr: s0.addr, worker_session_id: 7401 },
                SparkControlPeer { rank: 1, addr: dead_addr, worker_session_id: 7403 },
            ];
            let mut admitted_fatal = resolve_with_owners_for_host_with_catalog_and_preflight(
                &a_32g,
                &memory_2rtx,
                no_experts(),
                Vec::new(),
                &[0, 0],
                0,
                &base_mark_owner,
                &[],
                &[],
                None,
                &[],
                (48u64 << 30, 26u64 << 30),
                SparkEngramCommitSelection::Policy,
                Some(&catalog),
                |_| Ok(()),
                |_| Ok(()),
            )?;
            let outcome_4 = HostTier::build_spark_outcome_with_probe_and_driver(
                &ok_probes,
                &dead_peers,
                REMOTE_ARENA_THP_BYTES,
                Arc::clone(&initiator),
                vec![dev_region],
            );
            let err_4 = super::super::scheduler::resolve_live_spark_host_tier(
                &mut admitted_fatal,
                spark_cfg_32g,
                outcome_4,
                |_| "remote-engine",
            )
            .err()
            .expect("unconfirmed Spark cleanup must fail closed even under auto");
            assert!(
                format!("{err_4:#}").contains("incomplete Spark KV cleanup confirmation"),
                "{err_4:#}"
            );
            Ok(())
        })?;

        drop(s0);
        drop(s1_refuse);
        Ok(())
    }

    /// Review #3053 Nits 1 & 2: Tiny `PREFIX_CACHE_MARK_MIB` budgets (`<= 5` MiB, e.g. `0`, `1`,
    /// `4`, `5` MiB with standard `dspark = true` ~2.9 MB/mark) under `HOST_CACHE_PLACEMENT=auto`
    /// promoting to `Spark` (and on live fallback to `Off`) MUST clamp to at least 2 staging slots
    /// (never 0 or 1), keeping daemon admission, offline `cuteafd plan`, runtime
    /// `Arenas::slots_for_decision`, and `scheduler::prefix_config_for` 100% identical across
    /// every budget value.
    #[test]
    fn v41_auto_spark_tiny_prefix_mark_budget_clamps_to_two_staging_slots_with_dspark() -> Result<()> {
        use crate::cli::EngramPlacementArg;
        use crate::shared::prefix::{HostBudget, HostCachePlacementArg};
        use cuteafd_core::memory_layout::{Basis, Category};
        use cuteafd_core::remote_arena::{
            EngramPlacementMode, HostCachePlacementMode, ResolvedHostCachePlacement,
        };
        use cuteafd_loader_placement::placement::OnboardSetting;
        use cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting;
        use cuteafd_loader_plan::plan::layout::LayoutOptions;
        use cuteafd_loader_plan::plan::{ExpertPlacement, MediaMode, PlanOptions};
        use cuteafd_loader::plan::plan as run_plan;

        let dir = tempfile::tempdir()?;
        cuteafd_loader::plan::testing::write_v41_snapshot(dir.path());
        let manifest = cuteafd_loader::plan::testing::write_v41_workspaces(dir.path());
        let catalog = cuteafd_loader::read_expert_catalog(dir.path())?;
        let rtx_total = usize::try_from(cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES)?;
        let memory_2rtx = [(80usize << 30, rtx_total), (80usize << 30, rtx_total)];
        let host_overflow = (48u64 << 30, 26u64 << 30);
        let quota_32g = 32u64 << 30;
        let spacious_policy = cuteafd_core::memory_policy::MemoryPolicy {
            spark_cap: Some(120u64 << 30),
            ..Default::default()
        };

        assert_eq!(super::super::prefix::mark_bytes(true), 2_922_816);

        spacious_policy.scoped(|| -> Result<()> {
            for (mark_mib, expected_slots) in [
                (0usize, 2usize),
                (1, 2),
                (4, 2),
                (5, 2),
                (6, 2),
                (9, 3),
                (2048, 42),
            ] {
                let mut a = args(dir.path());
                a.peers = (1..=6)
                    .map(|i| format!("10.55.0.{i}:19441").parse().unwrap())
                    .collect();
                a.rtx_gpus = 2;
                a.dspark = true;
                a.prefill_batch_tokens = 2048;
                a.prefill_waves = 2;
                a.decode_lanes = Some(2);
                a.decode_rows = DecodeRowsSetting::explicit(64);
                a.max_context_tokens = 262_144;
                a.concurrency = 16;
                a.rtx_expert_layers = LocalLayers::Count(0);
                a.prefix.prefix_cache_entries = 20;
                a.prefix.prefix_cache_mark_mib = mark_mib;
                a.prefix.host_cache_bytes = HostBudget::Bytes(quota_32g);
                a.prefix.host_cache_placement = HostCachePlacementArg::Auto;
                a.engram_placement = EngramPlacementArg::Auto;

                let base_slots = super::super::prefix::Arenas::slots_for(&a) as u64;
                assert_eq!(base_slots, 2, "mark_mib={mark_mib}: host-enabled base slots must be 2");
                let base_target_marks =
                    families::deepseek_v41::resident::prefix_arena_bytes(base_slots, false, 2)?[0];
                let base_draft_marks =
                    families::deepseek_v41::resident::draft_prefix_arena_bytes(base_slots)?;
                let expected_target_marks = families::deepseek_v41::resident::prefix_arena_bytes(
                    expected_slots as u64,
                    false,
                    2,
                )?[0];
                let expected_draft_marks = families::deepseek_v41::resident::draft_prefix_arena_bytes(
                    expected_slots as u64,
                )?;
                let base_mark_owner = [Demand::new(
                    0,
                    Category::Prefix,
                    "target snapshot arenas",
                    base_target_marks,
                    Basis::Formula,
                )];
                let base_draft = families::deepseek_v41::DraftInventory {
                    marks: base_draft_marks,
                    ..Default::default()
                };

                // 1. Daemon admission + runtime slot rule + PrefixConfig (before & after live Off fallback).
                let mut admitted = resolve_with_owners_for_host_with_catalog_and_preflight(
                    &a,
                    &memory_2rtx,
                    no_experts(),
                    Vec::new(),
                    &[0, 0],
                    0,
                    &base_mark_owner,
                    &[],
                    &[],
                    Some(&base_draft),
                    &[],
                    host_overflow,
                    SparkEngramCommitSelection::Policy,
                    Some(&catalog),
                    |_| Ok(()),
                    |_| Ok(()),
                )?;
                assert_eq!(
                    admitted.host_cache_decision.resolved,
                    ResolvedHostCachePlacement::Spark,
                    "mark_mib={mark_mib}"
                );
                assert_eq!(
                    admitted.prefix_mark_slots, expected_slots,
                    "mark_mib={mark_mib}: admitted prefix_mark_slots must be >= 2 and match expected"
                );
                assert_eq!(
                    super::super::prefix::Arenas::slots_for_decision(&a, &admitted.host_cache_decision),
                    expected_slots,
                    "mark_mib={mark_mib}: runtime Arenas::slots_for_decision must match admission"
                );
                assert!(
                    admitted.placement.items[0].iter().any(|item| {
                        item.group == "target snapshot arenas" && item.bytes == expected_target_marks
                    }),
                    "mark_mib={mark_mib}: daemon GPU0 target snapshot arenas must charge {expected_slots} slots"
                );
                assert!(
                    admitted.placement.items[1].iter().any(|item| {
                        item.group == "dSpark marks" && item.bytes == expected_draft_marks
                    }),
                    "mark_mib={mark_mib}: daemon GPU1 dSpark marks must charge {expected_slots} slots"
                );
                let cfg_spark = super::super::scheduler::prefix_config_for(
                    &a,
                    &admitted,
                    admitted.prefix_mark_slots,
                )?;
                assert_eq!(cfg_spark.mark_slots, expected_slots);

                admitted.apply_host_cache_auto_fallback("simulated Spark KV decline")?;
                assert_eq!(
                    admitted.host_cache_decision.resolved,
                    ResolvedHostCachePlacement::Off
                );
                assert_eq!(
                    super::super::prefix::Arenas::slots_for_decision(&a, &admitted.host_cache_decision),
                    expected_slots,
                    "mark_mib={mark_mib}: live Off fallback must keep identical mark_slots"
                );
                let cfg_off = super::super::scheduler::prefix_config_for(
                    &a,
                    &admitted,
                    admitted.prefix_mark_slots,
                )?;
                assert_eq!(cfg_off.mark_slots, expected_slots);

                // 2. Offline `cuteafd plan` parity with `native_mtp_layers = 3` (dSpark on).
                let plan_opts = PlanOptions {
                    vision: MediaMode::Off,
                    audio: MediaMode::Off,
                    placement: ExpertPlacement::from_spark_ranks(6),
                    coordinator_gpu_budget_bytes: rtx_total as u64,
                    inventory_host_memory: Some(host_overflow),
                    layout: Some(LayoutOptions {
                        host_memory: Some(host_overflow),
                        rtx_bytes: vec![rtx_total as u64; 2],
                        spark_rank_parts: vec![(120u64 << 30, 0); 6],
                        spark_rank_bytes: vec![120u64 << 30; 6],
                        host_cache_bytes: Some(quota_32g),
                        host_cache_placement: HostCachePlacementMode::Auto,
                        engram_placement: EngramPlacementMode::Auto,
                        onboard: Some(OnboardSetting::Layers(0)),
                        prefill_rows: 2048,
                        prefill_waves: 2,
                        prefill_lanes: 2,
                        decode_lanes: 2,
                        decode_rows: 64,
                        context_tokens: 262_144,
                        concurrency: 16,
                        mimo_prefix_entries: 20,
                        mimo_prefix_mark_bytes: (mark_mib as u64) << 20,
                        expert_usage: true,
                        native_mtp_layers: 3,
                        physical_sms: Some(188),
                        workspace_manifest: Some(manifest.clone()),
                        ..Default::default()
                    }),
                    ..Default::default()
                };
                let report = run_plan(dir.path(), &plan_opts)?;
                assert!(report.fits, "mark_mib={mark_mib}: {}", cuteafd_loader_plan::plan::render(&report));
                assert_eq!(
                    report.host_cache_placement.as_ref().map(|p| p.resolved),
                    Some(ResolvedHostCachePlacement::Spark),
                    "mark_mib={mark_mib}"
                );
                let mem = report.memory_layout.as_ref().context("PlanReport memory_layout")?;
                assert!(
                    mem.devices[0].items.iter().any(|item| {
                        item.group == "target snapshot arenas" && item.bytes == expected_target_marks
                    }),
                    "mark_mib={mark_mib}: PlanReport GPU0 target snapshot arenas must charge {expected_slots} slots"
                );
                assert!(
                    mem.devices[1].items.iter().any(|item| {
                        item.group == "dSpark marks" && item.bytes == expected_draft_marks
                    }),
                    "mark_mib={mark_mib}: PlanReport GPU1 dSpark marks must charge {expected_slots} slots"
                );
            }
            Ok(())
        })?;

        Ok(())
    }

    /// OCR #5283 I2 regression: native serving admission must receive the FITQ 2.0 manifest from
    /// `catalog.selected_view()` (retained by `open_v41_catalog` even for non-EXL3 checkpoints)
    /// and admit both `int8row` (258 B/row) and `packedrow (fq6)` (194 B/row) checkpoints whose
    /// physical safetensors part names are opaque (no `.engram.embed.` header names) in both Local
    /// and Spark modes with exact `other_bytes == 0` accounting.
    #[test]
    fn v41_native_serve_admission_admits_fitq2_opaque_engram_manifest_local_and_spark() -> Result<()> {
        use crate::cli::EngramPlacementArg;
        use crate::shared::prefix::{HostBudget, HostCachePlacementArg};
        use cuteafd_core::remote_arena::{
            EngramColumnMap, ResolvedEngramPlacement, ENGRAM_FQ6_ROW_BYTES,
            ENGRAM_INT8ROW_ROW_BYTES, OWNER_V41_ENGRAM_ROW_CACHE,
            OWNER_V41_ENGRAM_UNCACHED_SCRATCH,
        };
        use cuteafd_core::ENGRAM_ROWS;
        use cuteafd_loader_io::formats::fitq2::{
            Forms, FITQ2_FQ6_UNIT_BITS, INDEX as FITQ2_INDEX, MANIFEST as FITQ2_MANIFEST,
        };
        use cuteafd_loader_placement::families::deepseek_v41::v41_catalog::{
            OfficialV41Catalog, V41Tensor, V41TensorPlacement,
        };
        use cuteafd_loader_placement::plan::checkpoint::CheckpointView;
        use serde_json::json;
        use std::io::Write;

        // 1. Non-EXL3 `open_v41_catalog` retains its selected `CheckpointView`.
        let official_dir = tempfile::tempdir()?;
        cuteafd_loader::plan::testing::write_v41_snapshot(official_dir.path());
        let official_catalog =
            cuteafd_loader_placement::families::deepseek_v41::v41_catalog::open_v41_catalog(
                official_dir.path(),
                None,
            )?;
        assert!(
            official_catalog.selected_view().is_some(),
            "open_v41_catalog must retain selected_view for non-EXL3 checkpoints"
        );
        let routed_shape = *official_catalog.routed_experts();

        // 2. Real-scale sparse FITQ 2.0 snapshots with opaque physical part names
        //    (`opaque_d0`, `opaque_s0`, `opaque_d1`, `opaque_s1` — zero `.engram.embed.` keys).
        let r0 = ENGRAM_ROWS[0];
        let r1 = ENGRAM_ROWS[1];
        let mut base_config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(official_dir.path().join("config.json"))?)?;
        base_config["quantization_config"] = json!({
            "quant_method": "fitq",
            "version": "2.0.1",
            "manifest": FITQ2_MANIFEST,
            "tile_order": "input_major",
        });
        let rtx_total = usize::try_from(cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES)?;
        let memory_1rtx = [(80usize << 30, rtx_total)];
        let host_192g = (192u64 << 30, 140u64 << 30);
        let spark_policy = cuteafd_core::memory_policy::MemoryPolicy {
            spark_cap: Some(128u64 << 30),
            ..Default::default()
        };

        for (label, is_fq6, field, dtype_str, data_cols, data_w, expected_row_bytes) in [
            ("opaque_int8row", false, "u8", "U8", 256usize, 256u64, ENGRAM_INT8ROW_ROW_BYTES),
            ("opaque_fq6", true, "streams", "U32", 48usize, 192u64, ENGRAM_FQ6_ROW_BYTES),
        ] {
            let dir = tempfile::tempdir()?;
            let shard = "model.safetensors";
            let mut header = json!({
                "__metadata__": {
                    "format": "fitq",
                    "version": "2.0.1",
                    "tile_order": "input_major",
                    "manifest": FITQ2_MANIFEST,
                }
            });
            let mut index = serde_json::Map::new();
            let mut tensors_json = serde_json::Map::new();
            let mut end: u64 = 0;
            let mut pads: usize = 0;
            let mut append_entry = |name: &str, dt: &str, shape: &[u64], byte_len: u64| -> (u64, u64) {
                let pad = end.next_multiple_of(256) - end;
                if pad > 0 {
                    header[format!("__fitq_pad_{pads}")] = json!({
                        "dtype": "U8",
                        "shape": [pad],
                        "data_offsets": [end, end + pad],
                    });
                    end += pad;
                    pads += 1;
                }
                let start = end;
                end += byte_len;
                header[name] = json!({
                    "dtype": dt,
                    "shape": shape,
                    "data_offsets": [start, end],
                });
                (start, byte_len)
            };

            for (idx, (layer, rows)) in [(1i64, r0), (14i64, r1)].into_iter().enumerate() {
                let d_name = format!("opaque_d{idx}");
                let s_name = format!("opaque_s{idx}");
                let _ = append_entry(&d_name, dtype_str, &[rows, data_cols as u64], rows * data_w);
                let _ = append_entry(&s_name, "F16", &[rows], rows * 2);
                index.insert(d_name.clone(), json!(shard));
                index.insert(s_name.clone(), json!(shard));
                let rec = if is_fq6 {
                    json!({
                        "kind": "packedrow",
                        "role": "table",
                        "shape": [rows, 256],
                        "code": "fq6",
                        "effort": "1x",
                        "unit": f32::from_bits(FITQ2_FQ6_UNIT_BITS) as f64,
                        "layer": layer,
                        "shard": 0,
                        "parts": { field: d_name, "scale": s_name },
                    })
                } else {
                    json!({
                        "kind": "int8row",
                        "role": "table",
                        "shape": [rows, 256],
                        "layer": layer,
                        "shard": 0,
                        "parts": { field: d_name, "scale": s_name },
                    })
                };
                tensors_json.insert(format!("layers.{layer}.engram.embed.weight"), rec);
            }

            // Write valid aligned safetensors header into a sparse shard file (zero disk blocks).
            let mut data_offset = ((serde_json::to_vec(&header)?.len() as u64) + 8).next_multiple_of(256);
            let (shard_bytes, mut raw_hdr) = loop {
                let total = (end + data_offset).next_multiple_of(16384);
                if total > end + data_offset {
                    let rem = total - end - data_offset;
                    header["__fitq_shard_pad"] = json!({
                        "dtype": "U8",
                        "shape": [rem],
                        "data_offsets": [end, end + rem],
                    });
                } else {
                    header.as_object_mut().unwrap().remove("__fitq_shard_pad");
                }
                let raw = serde_json::to_vec(&header)?;
                if (raw.len() as u64) + 8 <= data_offset {
                    break (total, raw);
                }
                data_offset += 256;
            };
            if data_offset - 8 - (raw_hdr.len() as u64) >= 256 {
                raw_hdr.pop();
                raw_hdr.resize((data_offset - 9) as usize, b' ');
                raw_hdr.push(b'}');
            }
            raw_hdr.resize((data_offset - 8) as usize, b' ');
            let mut shard_file = std::fs::File::create(dir.path().join(shard))?;
            shard_file.write_all(&(raw_hdr.len() as u64).to_le_bytes())?;
            shard_file.write_all(&raw_hdr)?;
            shard_file.set_len(shard_bytes)?;

            let manifest_json = json!({
                "format": "FITQ",
                "version": 2,
                "tile_order": "input_major",
                "tensors": tensors_json,
                "meta": {
                    "snapshot": "2.0.1",
                    "partial": null,
                    "names": {
                        "embedding": "embed.weight",
                        "head": "head.weight",
                        "layers": "layers.",
                        "experts": "ffn.experts",
                    },
                    "weights_sha256": "v41-opaque-test",
                    "shards": [{
                        "file": shard,
                        "bytes": shard_bytes,
                        "data_offset": data_offset,
                        "sha256": "0".repeat(64),
                    }],
                },
            });
            std::fs::write(dir.path().join(FITQ2_MANIFEST), serde_json::to_vec(&manifest_json)?)?;
            std::fs::write(
                dir.path().join(FITQ2_INDEX),
                serde_json::to_vec(&json!({ "metadata": {}, "weight_map": index }))?,
            )?;
            std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&base_config)?)?;

            let view = CheckpointView::select_with_forms(
                dir.path(),
                Forms { mapped_tables: true, ..Forms::default() },
            )?;
            let manifest = view.fitq2().expect("validated FITQ 2.0 manifest");
            let mut opaque_tensors: Vec<V41Tensor> = official_catalog
                .tensors()
                .iter()
                .filter(|t| !t.metadata.name.contains(".engram.embed."))
                .cloned()
                .chain(manifest.records.values().flat_map(|rec| {
                    rec.parts.values().map(|meta| V41Tensor {
                        shard: rec.shard.clone(),
                        metadata: meta.clone(),
                        placement: V41TensorPlacement::HostMappedEngram,
                    })
                }))
                .collect();
            opaque_tensors.sort_by(|a, b| a.metadata.name.cmp(&b.metadata.name));
            assert!(
                opaque_tensors.iter().all(|t| !t.metadata.name.contains(".engram.embed.")),
                "{label}: test fixture must use opaque physical part names"
            );
            let mut catalog =
                OfficialV41Catalog::from_native_tensors(dir.path(), routed_shape, opaque_tensors);
            catalog.set_selected_source(view);
            assert_eq!(catalog.engram_row_bytes()?, expected_row_bytes, "{label}");

            // Local serving admission (0 Sparks) succeeds with manifest-derived row width & accounting.
            let make_args = |spark_ranks: usize| {
                let mut a = args(dir.path());
                a.peers = (1..=spark_ranks)
                    .map(|i| format!("10.55.0.{i}:19441").parse().unwrap())
                    .collect();
                a.rtx_gpus = 1;
                a.dspark = false;
                a.prefill_batch_tokens = 2048;
                a.prefill_waves = 2;
                a.decode_lanes = Some(1);
                a.decode_rows = cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting::explicit(64);
                a.max_context_tokens = 131_072;
                a.concurrency = 16;
                a.rtx_expert_layers = if spark_ranks == 0 {
                    LocalLayers::All
                } else {
                    LocalLayers::Count(0)
                };
                a.prefix.host_cache_bytes = HostBudget::Bytes(0);
                a.prefix.host_cache_placement = HostCachePlacementArg::Local;
                a.engram_placement = if spark_ranks == 0 {
                    EngramPlacementArg::Local
                } else {
                    EngramPlacementArg::Auto
                };
                a
            };
            let local_args = make_args(0);
            let expected_f16_scales = (r0 + r1) * 2;
            let host_48g = (48u64 << 30, 46u64 << 30);
            let host_59_9g = ((60u64 << 30) - (100 << 20), (60u64 << 30) - (200 << 20));
            let host_60g = (60u64 << 30, 56u64 << 30);
            let host_62_5g = ((62u64 << 30) + (512 << 20), 58u64 << 30);
            let host_63_9g = ((64u64 << 30) - (100 << 20), 58u64 << 30);

            // Below 60 GiB (48 GiB / 59.9 GiB): `auto` keeps FITQ 2.0 scales mapped-only (preloaded_bytes == 0).
            for (h_label, host_below) in [("48g", host_48g), ("59.9g", host_59_9g)] {
                let admitted_local_small = resolve_with_owners_for_host_with_catalog_and_preflight(
                    &local_args,
                    &memory_1rtx,
                    no_experts(),
                    Vec::new(),
                    &[0],
                    0,
                    &[],
                    &[],
                    &[],
                    None,
                    &[],
                    host_below,
                    SparkEngramCommitSelection::Policy,
                    Some(&catalog),
                    |_| Ok(()),
                    |_| Ok(()),
                )?;
                assert_eq!(admitted_local_small.host.mapped.preloaded, 0, "{label}/{h_label} <60 GiB");
                assert_eq!(admitted_local_small.host.mapped.preloaded_bytes, 0, "{label}/{h_label} <60 GiB");
                assert!(admitted_local_small.host.mapped.reason.contains("60 GiB"), "{label}/{h_label}");
            }

            // At 60 GiB, real 64 GB host (~62.5 GiB), 63.9 GiB, and 192 GiB: `auto` preloads ONLY
            // the ~1.43 GiB F16 separate scale tensors.
            for (h_label, host_mem) in [
                ("60g", host_60g),
                ("62.5g", host_62_5g),
                ("63.9g", host_63_9g),
                ("192g", host_192g),
            ] {
                let admitted_local = resolve_with_owners_for_host_with_catalog_and_preflight(
                    &local_args,
                    &memory_1rtx,
                    no_experts(),
                    Vec::new(),
                    &[0],
                    0,
                    &[],
                    &[],
                    &[],
                    None,
                    &[],
                    host_mem,
                    SparkEngramCommitSelection::Policy,
                    Some(&catalog),
                    |_| Ok(()),
                    |_| Ok(()),
                )?;
                assert_eq!(admitted_local.host.engram_row_bytes, expected_row_bytes, "{label}/{h_label}");
                assert_eq!(
                    admitted_local.host.engram_decision.resolved,
                    ResolvedEngramPlacement::Local,
                    "{label}/{h_label}"
                );
                assert_eq!(
                    admitted_local.host.mapped.table_bytes,
                    (r0 + r1) * expected_row_bytes as u64,
                    "{label}/{h_label}"
                );
                assert_eq!(admitted_local.host.mapped.scale_bytes, expected_f16_scales, "{label}/{h_label}");
                assert_eq!(admitted_local.host.mapped.preloaded, 2, "{label}/{h_label}");
                assert_eq!(admitted_local.host.mapped.preloaded_bytes, expected_f16_scales, "{label}/{h_label}");
                assert!(!admitted_local.host.mapped.tables_preloaded(), "{label}/{h_label}");
                assert_eq!(
                    admitted_local
                        .host_ledger
                        .items
                        .iter()
                        .find(|i| i.group == "mapped-tables/preloaded (coordinator local)")
                        .expect("host_ledger must charge FITQ 2.0 auto preloaded scales")
                        .bytes,
                    expected_f16_scales,
                    "{label}/{h_label}"
                );
                assert!(
                    admitted_local
                        .host
                        .owners
                        .iter()
                        .any(|o| o.group == OWNER_V41_ENGRAM_ROW_CACHE
                            && o.bytes == admitted_local.host.engram_shape.cache_bytes(expected_row_bytes) as u64),
                    "{label}/{h_label}: expected exact local RowCache host owner"
                );
            }

            // Spark Auto serving admission (4 Sparks) promotes with exact 258/194 widths, zero other_bytes,
            // and suppresses auto local scale preload to 0.
            spark_policy.scoped(|| -> Result<()> {
                let spark_args = make_args(4);
                let admitted_spark = resolve_with_owners_for_host_with_catalog_and_preflight(
                    &spark_args,
                    &memory_1rtx,
                    no_experts(),
                    Vec::new(),
                    &[0],
                    0,
                    &[],
                    &[],
                    &[],
                    None,
                    &[],
                    host_192g,
                    SparkEngramCommitSelection::Policy,
                    Some(&catalog),
                    |_| Ok(()),
                    |_| Ok(()),
                )?;
                assert_eq!(admitted_spark.host.engram_row_bytes, expected_row_bytes, "{label}");
                assert_eq!(
                    admitted_spark.host.engram_decision.resolved,
                    ResolvedEngramPlacement::Spark,
                    "{label}"
                );
                assert_eq!(admitted_spark.host.mapped.preloaded_bytes, 0, "{label} spark suppresses auto preload");
                assert!(
                    admitted_spark
                        .host_ledger
                        .items
                        .iter()
                        .all(|i| i.group != "mapped-tables/preloaded (coordinator local)"),
                    "{label}: spark offload must not charge local preloaded scales"
                );
                let plan = admitted_spark
                    .host
                    .spark_remote_arena_plan
                    .as_ref()
                    .expect("Spark RemoteArena plan");
                assert!(plan.engram_granted(), "{label}");
                assert_eq!(plan.total_per_rank_accounting.other_bytes(), 0, "{label}");
                assert_eq!(
                    plan.total_per_rank_accounting.engram_bytes,
                    EngramColumnMap::for_v41(expected_row_bytes, 4)?.per_rank_arena_bytes() as u64,
                    "{label}"
                );
                assert!(
                    admitted_spark
                        .host
                        .owners
                        .iter()
                        .any(|o| o.group == OWNER_V41_ENGRAM_UNCACHED_SCRATCH
                            && o.bytes
                                == admitted_spark
                                    .host
                                    .engram_shape
                                    .total_uncached_scratch_bytes(expected_row_bytes)
                                    as u64),
                    "{label}: expected exact Spark uncached scratch owner"
                );
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Review #5781 [IMPORTANT #1 & #2]: end-to-end `cuteafd plan` + `serve-native` daemon parity
    /// verifying that `MAPPED_SCALE_PRELOAD_GIB=auto` on hosts with >= 64 GB installed RAM
    /// (`MemTotal >= 60 GiB`, including real `62.5 GiB` and `96 GiB` hosts):
    /// 1. With explicit `HOST_CACHE_BYTES` leaving `3 GiB` after fixed owners + local host cache
    ///    and `HOST_CACHE_PLACEMENT=local` (or `0` Sparks): SUCCEEDS cleanly with mapped scales
    ///    (`preloaded_bytes == 0`) and full local host cache intact (never refused!).
    /// 2. With `3 GiB` spare + `HOST_CACHE_PLACEMENT=auto` + `1x3` Sparks (where Engram stays
    ///    Local and Sparks have ample room for KV): KEEPS HOST CACHE LOCAL (NOT pushed to Sparks!)
    ///    with `preloaded_bytes == 0` and zero Spark KV preflight calls.
    /// 3. With `8 GiB` spare (>= 5.72 GiB official scales): PRELOADS scales (`preloaded_bytes ==
    ///    scale_bytes`) AND keeps local host cache intact in BOTH `plan` and `serve-native` (1-RTX
    ///    and 2-RTX).
    /// 4. With explicit numeric `MAPPED_SCALE_PRELOAD_GIB=8` on the tight `3 GiB`-spare host:
    ///    preserves today's explicit-cap behavior unchanged (refused on `local` / `0` Sparks;
    ///    pushes HostCache to Sparks on `auto` + `1x3`).
    #[test]
    fn auto_scale_preload_respects_fixed_owners_and_host_cache_in_plan_and_daemon() -> Result<()> {
        use crate::cli::EngramPlacementArg;
        use crate::shared::prefix::{HostBudget, HostCachePlacementArg};
        use cuteafd_core::remote_arena::{
            EngramPlacementMode, HostCachePlacementMode, ResolvedEngramPlacement,
            ResolvedHostCachePlacement,
        };
        use cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy;
        use cuteafd_loader_placement::placement::OnboardSetting;
        use cuteafd_loader_plan::plan::{
            ExpertPlacement, MediaMode, PlanInput, PlanOptions, ScalePreloadSetting,
            decode_rows::DecodeRowsSetting, layout::LayoutOptions,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};

        let dir = tempfile::tempdir()?;
        cuteafd_loader::plan::testing::write_v41_snapshot(dir.path());
        let manifest = cuteafd_loader::plan::testing::write_v41_workspaces(dir.path());
        let catalog = cuteafd_loader::read_expert_catalog(dir.path())?;
        let plan_input = PlanInput::open_with_families(dir.path(), cuteafd_loader_deepseek::FAMILIES)?;
        let expected_fp8_scales = (cuteafd_core::ENGRAM_ROWS[0] + cuteafd_core::ENGRAM_ROWS[1]) * 8;
        let pro_bytes = cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES;
        let chunk = 256u64 << 20;

        let run_daemon = |rtx_gpus: usize,
                          card_bytes: u64,
                          sparks: usize,
                          host_mem: (u64, u64),
                          onboard: LocalLayers,
                          experts: Vec<ExpertCost>,
                          hc_bytes: HostBudget,
                          hc_mode: HostCachePlacementArg,
                          preload: ScalePreloadSetting,
                          preflight_calls: &AtomicUsize|
         -> Result<Admitted> {
            let mut a = args(dir.path());
            a.rtx_gpus = rtx_gpus as u32;
            a.peers = (1..=sparks)
                .map(|i| format!("10.55.0.{i}:19441").parse().unwrap())
                .collect();
            a.dspark = false;
            a.prefill_batch_tokens = 2048;
            a.prefill_waves = 2;
            a.decode_lanes = Some(if rtx_gpus == 2 { 2 } else { 1 });
            a.decode_rows = DecodeRowsSetting::explicit(64);
            a.max_context_tokens = 262_144;
            a.concurrency = 16;
            a.rtx_expert_layers = onboard;
            a.prefix.prefix_cache_entries = 20;
            a.prefix.host_cache_bytes = hc_bytes;
            a.prefix.host_cache_placement = hc_mode;
            a.engram_placement = EngramPlacementArg::Auto;
            a.mapped_scale_preload_gib = preload;
            let card_usize = usize::try_from(card_bytes)?;
            let memory = vec![(card_usize.saturating_sub(4usize << 30), card_usize); rtx_gpus];
            let deferred = vec![0u64; rtx_gpus];
            resolve_with_owners_for_host_with_catalog_and_preflight(
                &a,
                &memory,
                experts,
                Vec::new(),
                &deferred,
                0,
                &[],
                &[],
                &[],
                None,
                &[],
                host_mem,
                SparkEngramCommitSelection::Policy,
                Some(&catalog),
                |_| Ok(()),
                |_| {
                    preflight_calls.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                },
            )
        };

        let run_plan_case = |rtx_gpus: usize,
                             card_bytes: u64,
                             sparks: usize,
                             host_mem: (u64, u64),
                             onboard: Option<OnboardSetting>,
                             hc_bytes: Option<u64>,
                             hc_mode: HostCachePlacementMode,
                             preload: ScalePreloadPolicy|
         -> Result<cuteafd_loader_plan::plan::PlanReport> {
            let opts = PlanOptions {
                vision: MediaMode::Off,
                audio: MediaMode::Off,
                placement: ExpertPlacement::from_spark_ranks(sparks),
                coordinator_budget_bytes: card_bytes,
                coordinator_gpu_budget_bytes: card_bytes,
                inventory_host_memory: Some(host_mem),
                mapped_scale_preload: preload,
                layout: Some(LayoutOptions {
                    host_memory: Some(host_mem),
                    rtx_bytes: vec![card_bytes; rtx_gpus],
                    spark_rank_parts: cuteafd_loader_placement::serving_capacity::spark_memory::serving_parts_for(sparks),
                    spark_rank_bytes: cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes_for(sparks),
                    host_cache_bytes: hc_bytes,
                    host_cache_placement: hc_mode,
                    engram_placement: EngramPlacementMode::Auto,
                    onboard,
                    prefill_rows: 2048,
                    prefill_waves: 2,
                    prefill_lanes: 2,
                    decode_lanes: if rtx_gpus == 2 { 2 } else { 1 },
                    decode_rows: 64,
                    context_tokens: 262_144,
                    concurrency: 16,
                    mimo_prefix_entries: 20,
                    expert_usage: true,
                    native_mtp_layers: 0,
                    physical_sms: Some(188),
                    workspace_manifest: Some(manifest.clone()),
                    ..Default::default()
                }),
                ..Default::default()
            };
            Ok(plan_input.plan(&opts)?)
        };

        let assert_plan_daemon_parity = |label: &str,
                                         report: &cuteafd_loader_plan::plan::PlanReport,
                                         admitted: &Admitted| {
            assert!(report.fits && report.placement_supported, "{label}: plan refused: {:?}", report.hints);
            let plan_host = report.host_ledger.as_ref().expect("plan host_ledger");
            assert_eq!(plan_host.shortfall_bytes, 0, "{label}: plan shortfall");
            assert_eq!(admitted.host_ledger.shortfall_bytes, 0, "{label}: daemon shortfall");
            assert_eq!(report.mapped_placement, admitted.host.mapped, "{label}: mapped_placement parity");
            assert_eq!(plan_host.host_budget_bytes, admitted.host_ledger.host_budget_bytes, "{label}: host_budget_bytes parity");
            assert_eq!(plan_host.resident_bytes, admitted.host_ledger.resident_bytes, "{label}: resident_bytes parity");
            assert_eq!(plan_host.headroom_bytes, admitted.host_ledger.headroom_bytes, "{label}: headroom_bytes parity");
            assert_eq!(
                admitted.host.host_budget.fixed_owners,
                admitted.host_ledger.resident_bytes,
                "{label}: fixed_owners == resident_bytes"
            );
            assert_eq!(
                report.host_cache_placement.as_ref().expect("plan host_cache").resolved,
                admitted.host_cache_decision.resolved,
                "{label}: host_cache_placement parity"
            );
            assert_eq!(
                report.engram_placement.as_ref().expect("plan engram").resolved,
                admitted.host.engram_decision.resolved,
                "{label}: engram_placement parity"
            );
        };

        let real_64gb = ((62u64 << 30) + (512 << 20), 58u64 << 30);
        let host_96gb = (96u64 << 30, 90u64 << 30);
        let card_512g = 512u64 << 30;
        let card_256g = 256u64 << 30;
        let real_1rtx_experts = families::deepseek_v41::expert_costs(&catalog, 1, 0)?;

        for (host_label, host_mem) in [("64gb-real", real_64gb), ("96gb", host_96gb)] {
            let calls = AtomicUsize::new(0);

            // Baseline fixed host owners (without scale preload) for 1x0, 2x0, and 1x3 (fixed 4 layers + Auto probe).
            let base_1x0 = run_daemon(
                1, card_512g, 0, host_mem, LocalLayers::All, no_experts(), HostBudget::Bytes(0),
                HostCachePlacementArg::Local, ScalePreloadSetting::Gib(0.0), &calls,
            )?;
            let base_2x0 = run_daemon(
                2, card_256g, 0, host_mem, LocalLayers::All, no_experts(), HostBudget::Bytes(0),
                HostCachePlacementArg::Local, ScalePreloadSetting::Gib(0.0), &calls,
            )?;
            let base_1x3 = run_daemon(
                1, pro_bytes, 3, host_mem, LocalLayers::Count(4), no_experts(), HostBudget::Bytes(0),
                HostCachePlacementArg::Auto, ScalePreloadSetting::Gib(0.0), &calls,
            )?;
            assert_eq!(base_1x3.host.engram_decision.resolved, ResolvedEngramPlacement::Local);

            let quota_for = |fixed: u64, spare_gib: u64| {
                ((host_mem.1 - fixed - (spare_gib << 30)) / chunk) * chunk
            };

            // 1. Tight 3 GiB headroom + 0 Sparks (1-RTX & 2-RTX) + HOST_CACHE_PLACEMENT=local/auto:
            //    BOTH plan AND daemon MUST SUCCEED with preloaded_bytes == 0 and full local HostCache!
            for (topo, rtx, card, fixed) in [
                ("1x0", 1usize, card_512g, base_1x0.host_ledger.resident_bytes),
                ("2x0", 2usize, card_256g, base_2x0.host_ledger.resident_bytes),
            ] {
                let q_3g = quota_for(fixed, 3);
                let q_8g = quota_for(fixed, 8);
                for (hc_arg, hc_mode) in [
                    (HostCachePlacementArg::Local, HostCachePlacementMode::Local),
                    (HostCachePlacementArg::Auto, HostCachePlacementMode::Auto),
                ] {
                    let lbl = format!("{host_label}-{topo}-3g-{hc_mode}-auto");
                    let daemon = run_daemon(
                        rtx, card, 0, host_mem, LocalLayers::All, no_experts(), HostBudget::Bytes(q_3g),
                        hc_arg, ScalePreloadSetting::Auto, &calls,
                    )?;
                    let plan = run_plan_case(
                        rtx, card, 0, host_mem, Some(OnboardSetting::All), Some(q_3g),
                        hc_mode, ScalePreloadPolicy::Auto,
                    )?;
                    assert_plan_daemon_parity(&lbl, &plan, &daemon);
                    assert_eq!(daemon.host_cache_decision.resolved, ResolvedHostCachePlacement::Local, "{lbl}");
                    assert_eq!(daemon.host_ledger.host_budget_bytes, q_3g, "{lbl}");
                    assert_eq!(daemon.host.mapped.preloaded, 0, "{lbl}");
                    assert_eq!(daemon.host.mapped.preloaded_bytes, 0, "{lbl}");
                    assert!(
                        daemon.host.mapped.reason.contains("insufficient host RAM after fixed owners and host cache"),
                        "{lbl}: {}",
                        daemon.host.mapped.reason
                    );
                    assert!(
                        plan.bytes_by_owner.get("host-preloaded").is_none(),
                        "{lbl}: suppressed auto preload must not remain in bytes_by_owner"
                    );
                }

                // 3. Ample 8 GiB headroom + 0 Sparks (1-RTX & 2-RTX) + Auto:
                //    BOTH plan AND daemon MUST PRELOAD SCALES and keep local HostCache intact!
                let lbl_8g = format!("{host_label}-{topo}-8g-local-auto");
                let daemon_8g = run_daemon(
                    rtx, card, 0, host_mem, LocalLayers::All, no_experts(), HostBudget::Bytes(q_8g),
                    HostCachePlacementArg::Local, ScalePreloadSetting::Auto, &calls,
                )?;
                let plan_8g = run_plan_case(
                    rtx, card, 0, host_mem, Some(OnboardSetting::All), Some(q_8g),
                    HostCachePlacementMode::Local, ScalePreloadPolicy::Auto,
                )?;
                assert_plan_daemon_parity(&lbl_8g, &plan_8g, &daemon_8g);
                assert_eq!(daemon_8g.host_ledger.host_budget_bytes, q_8g, "{lbl_8g}");
                assert_eq!(daemon_8g.host.mapped.preloaded, 2, "{lbl_8g}");
                assert_eq!(daemon_8g.host.mapped.preloaded_bytes, expected_fp8_scales, "{lbl_8g}");
                assert_eq!(
                    plan_8g.bytes_by_owner.get("host-preloaded").copied(),
                    Some(expected_fp8_scales),
                    "{lbl_8g}"
                );

                // 4a. Explicit numeric MAPPED_SCALE_PRELOAD_GIB=8 on tight 3 GiB 0-Spark host:
                //     preserves today's explicit-cap refusal in BOTH plan AND daemon!
                let lbl_exp = format!("{host_label}-{topo}-3g-explicit8");
                let daemon_exp = run_daemon(
                    rtx, card, 0, host_mem, LocalLayers::All, no_experts(), HostBudget::Bytes(q_3g),
                    HostCachePlacementArg::Local, ScalePreloadSetting::Gib(8.0), &calls,
                );
                assert!(daemon_exp.is_err(), "{lbl_exp}: explicit 8 GiB cap must still refuse tight host in daemon");
                let plan_exp = run_plan_case(
                    rtx, card, 0, host_mem, Some(OnboardSetting::All), Some(q_3g),
                    HostCachePlacementMode::Local, ScalePreloadPolicy::CapBytes(8u64 << 30),
                )?;
                assert!(!plan_exp.fits, "{lbl_exp}: explicit 8 GiB cap must still refuse tight host in plan");
            }

            // 2. Tight 3 GiB headroom + 1x3 Sparks (Engram stays Local; Sparks have room for KV):
            //    Exercise BOTH fixed `Layers(4)` AND `Onboard::Auto` (onboarding-probe path)!
            //    - HOST_CACHE_PLACEMENT=local + Auto -> SUCCEEDS, local HostCache, preloaded_bytes == 0.
            //    - HOST_CACHE_PLACEMENT=auto  + Auto -> KEEPS HOST CACHE LOCAL (NOT pushed to Sparks!),
            //      preloaded_bytes == 0, 0 preflight calls, 0 [UNQUALIFIED_WORK] warnings!
            //    - Ample 8 GiB headroom + HOST_CACHE_PLACEMENT=auto + Auto -> PRELOADS SCALES + local HostCache!
            //    - Explicit MAPPED_SCALE_PRELOAD_GIB=8 + 3 GiB headroom + HOST_CACHE_PLACEMENT=auto ->
            //      preserves today's explicit-cap behavior (preloads scales, pushes HostCache to Sparks)!
            let q3_1x3 = quota_for(base_1x3.host_ledger.resident_bytes, 3);
            let q8_1x3 = quota_for(base_1x3.host_ledger.resident_bytes, 8);

            for (onboard_lbl, d_onboard, d_experts, p_onboard) in [
                ("fixed4", LocalLayers::Count(4), no_experts(), Some(OnboardSetting::Layers(4))),
                ("auto-probe", LocalLayers::Auto, real_1rtx_experts.clone(), None),
            ] {
                for (hc_arg, hc_mode) in [
                    (HostCachePlacementArg::Local, HostCachePlacementMode::Local),
                    (HostCachePlacementArg::Auto, HostCachePlacementMode::Auto),
                ] {
                    let lbl = format!("{host_label}-1x3-{onboard_lbl}-3g-{hc_mode}-auto");
                    let calls_before = calls.load(Ordering::Relaxed);
                    let daemon = run_daemon(
                        1, pro_bytes, 3, host_mem, d_onboard, d_experts.clone(), HostBudget::Bytes(q3_1x3),
                        hc_arg, ScalePreloadSetting::Auto, &calls,
                    )?;
                    let plan = run_plan_case(
                        1, pro_bytes, 3, host_mem, p_onboard, Some(q3_1x3),
                        hc_mode, ScalePreloadPolicy::Auto,
                    )?;
                    assert_plan_daemon_parity(&lbl, &plan, &daemon);
                    assert_eq!(calls.load(Ordering::Relaxed), calls_before, "{lbl}: Spark KV preflight must NOT run");
                    assert_eq!(daemon.host_cache_decision.resolved, ResolvedHostCachePlacement::Local, "{lbl}: HostCache must stay local");
                    assert!(!daemon.spark_host_cache_active(), "{lbl}");
                    assert_eq!(daemon.spark_kv_grant, None, "{lbl}");
                    assert_eq!(daemon.dmabuf_kv_pad_bytes, vec![0], "{lbl}");
                    assert!(daemon.host.host_cache_unqualified_warning.is_none(), "{lbl}");
                    assert_eq!(daemon.host_ledger.host_budget_bytes, q3_1x3, "{lbl}");
                    assert_eq!(daemon.host.mapped.preloaded, 0, "{lbl}");
                    assert_eq!(daemon.host.mapped.preloaded_bytes, 0, "{lbl}");
                    assert!(
                        daemon.host.mapped.reason.contains("insufficient host RAM after fixed owners and host cache"),
                        "{lbl}: {}",
                        daemon.host.mapped.reason
                    );
                }

                let lbl_1x3_8g = format!("{host_label}-1x3-{onboard_lbl}-8g-auto-auto");
                let daemon_1x3_8g = run_daemon(
                    1, pro_bytes, 3, host_mem, d_onboard, d_experts.clone(), HostBudget::Bytes(q8_1x3),
                    HostCachePlacementArg::Auto, ScalePreloadSetting::Auto, &calls,
                )?;
                let plan_1x3_8g = run_plan_case(
                    1, pro_bytes, 3, host_mem, p_onboard, Some(q8_1x3),
                    HostCachePlacementMode::Auto, ScalePreloadPolicy::Auto,
                )?;
                assert_plan_daemon_parity(&lbl_1x3_8g, &plan_1x3_8g, &daemon_1x3_8g);
                assert_eq!(daemon_1x3_8g.host_cache_decision.resolved, ResolvedHostCachePlacement::Local, "{lbl_1x3_8g}");
                assert_eq!(daemon_1x3_8g.host_ledger.host_budget_bytes, q8_1x3, "{lbl_1x3_8g}");
                assert_eq!(daemon_1x3_8g.host.mapped.preloaded, 2, "{lbl_1x3_8g}");
                assert_eq!(daemon_1x3_8g.host.mapped.preloaded_bytes, expected_fp8_scales, "{lbl_1x3_8g}");

                let lbl_1x3_exp = format!("{host_label}-1x3-{onboard_lbl}-3g-auto-explicit8");
                let daemon_1x3_exp = run_daemon(
                    1, pro_bytes, 3, host_mem, d_onboard, d_experts, HostBudget::Bytes(q3_1x3),
                    HostCachePlacementArg::Auto, ScalePreloadSetting::Gib(8.0), &calls,
                )?;
                let plan_1x3_exp = run_plan_case(
                    1, pro_bytes, 3, host_mem, p_onboard, Some(q3_1x3),
                    HostCachePlacementMode::Auto, ScalePreloadPolicy::CapBytes(8u64 << 30),
                )?;
                assert_plan_daemon_parity(&lbl_1x3_exp, &plan_1x3_exp, &daemon_1x3_exp);
                assert_eq!(daemon_1x3_exp.host.mapped.preloaded_bytes, expected_fp8_scales, "{lbl_1x3_exp}");
                assert_eq!(
                    daemon_1x3_exp.host_cache_decision.resolved,
                    ResolvedHostCachePlacement::Spark,
                    "{lbl_1x3_exp}: explicit 8 GiB cap must preserve overflow to Spark"
                );
                assert_eq!(daemon_1x3_exp.host_ledger.host_budget_bytes, 0, "{lbl_1x3_exp}");
            }
        }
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
        let manifest = cuteafd_loader_deepseek::placement::families::deepseek_v41::owners::native_manifest(&path, "V41_FP8_AOT.json")?;
        let programs = cuteafd_loader_deepseek::placement::families::deepseek_v41::owners::NativePrograms::new(&manifest, 188)?;
        let rows = cuteafd_core::V41_VERIFY_ROWS as u32;
        let plan = programs.decode_lanes(rows as u64, 1, 1, cuteafd_loader_deepseek::placement::families::deepseek_v41::resident::Fp8Head::Off, true)?;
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
