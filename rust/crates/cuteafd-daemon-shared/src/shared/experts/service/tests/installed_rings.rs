//! Compare the selected checkpoint's planner owners with the service admission
//! and the transport allocator. Run each family alone (global expert geometry).
use super::*;
use cuteafd_loader::plan::testing::BudgetedPlanInput;
use cuteafd_core::{memory_layout::DeviceKind, ExpertGeometry, SparkEndpoint, SparkIngress};
use cuteafd_loader_plan::plan::{layout::LayoutOptions, spec::DraftOwnership,
    ExpertPlacement, MediaMode, PlanOptions};
use cuteafd_loader_placement::placement::{SparkAssignment, SparkWorkingSet};
use cuteafd_loader_plan::plan::{layout::planned_spark_executions_for_world, spark_executions::SparkBackend};
use cuteafd_transport::worker_selection::ModelAdmission;

#[test]
#[ignore = "requires installed GLM Flash FP8 or Qwen FlashNext NVFP4 and the matched deployment manifest"]
fn installed_small_worker_rings() -> Result<()> { compare_small_worker_rings(true) }

#[test]
#[ignore = "requires installed GLM Flash FP8 or Qwen FlashNext NVFP4"]
fn installed_endpoint_rings() -> Result<()> { compare_small_worker_rings(false) }

fn compare_small_worker_rings(full: bool) -> Result<()> {
    let (family, geometry, bf16, snapshot, world) = match std::env::var("CUTEAFD_TEST_RING_FAMILY")?.as_str() {
        "glm5_flash" => ("glm5_flash", ExpertGeometry::GLM5_FLASH, false,
            "models--zai-org--GLM-5.3-Flash/snapshots/eb9eb208eb0d988989d07a6a12d0fdeb5f52574a", 4),
        "qwen4" => ("qwen4", ExpertGeometry::QWEN4, true,
            "models--nvidia--Qwen3.8-Flash-Next-NVFP4/snapshots/2061e0b0c5d92bdf7c8fbd4241bbc2af239d7e2d", 1),
        other => anyhow::bail!("unknown installed ring case {other}"),
    };
    let hub = PathBuf::from(std::env::var("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")?).join("hub");
    let input = BudgetedPlanInput::open(&hub.join(snapshot))?;
    assert_eq!(input.expert_catalog()?.routed_experts().geometry()?, geometry);
    assert_eq!(input.checkpoint().spark_input_is_bf16(), bf16);
    cuteafd_core::set_expert_geometry(geometry).map_err(|_| anyhow::anyhow!("run alone"))?;
    let shape = input.expert_catalog()?.routed_experts();
    let working = SparkWorkingSet { spark_ranks: world, prefill_lanes: 1,
        spark_layers: (shape.first_layer..shape.layers).collect(), ..Default::default() };
    let backend = SparkBackend::for_catalog(input.expert_catalog()?)?;
    let rings = crate::shared::placement::spark_rings(64 << 20)?;
    for (unit, decode, capacity) in [(64, 64, 64), (64, 96, 128), (64, 128, 128), (128, 64, 128), (256, 128, 256)] {
        let options = LayoutOptions {
            decode_rows: decode, spark_capacity_rows: unit, prefill_unit_rows: Some(unit),
            prefill_rows: unit, prefill_waves: 1, prefill_lanes: 1, decode_lanes: 1,
            ..Default::default()
        };
        let devices = if full {
            let report = input.plan(&PlanOptions {
                placement: ExpertPlacement::from_spark_ranks(world), decode_rows: Some(decode),
                vision: MediaMode::Off, audio: MediaMode::Off, draft_ownership: Some(DraftOwnership::None),
                layout: Some(LayoutOptions {
                    workspace_manifest: Some(std::env::var("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?.into()),
                    glmf_drafter_disabled: true,
                    onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)),
                    rtx_bytes: vec![96 << 30], spark_rank_bytes: vec![110 << 30; world],
                    pool_tokens: Some(262_144), context_tokens: 262_144,
                    // FlashNext admits four verify rows per concurrent request.
                    concurrency: if family == "qwen4" { 32 } else { 16 },
                    host_cache_bytes: Some(0), ..options.clone()
                }), ..Default::default()
            })?;
            ensure!(report.wip_launchable(), "{family} {unit}/{decode}: {:?}", report.hints);
            assert_eq!((report.prefill_unit_rows, report.decode_rows), (Some(unit), decode));
            let layout = report.memory_layout.context("missing installed layout")?;
            let devices = layout.devices.into_iter().filter(|d| d.kind == DeviceKind::Spark).collect::<Vec<_>>();
            assert_eq!(devices.len(), world);
            devices
        } else { vec![] };
        let ingress = if bf16 { SparkIngress::Bf16 } else { SparkIngress::Fp8K32 };
        let endpoint = SparkEndpoint { capacity, ingress, ring_depth: None, partial_reply_bytes: None };
        let execution = planned_spark_executions_for_world(family, backend, Some(decode), &options, world, bf16)?;
        let model = ModelAdmission::for_clients(geometry, endpoint, rings, 1, execution)?;
        let (request, reply) = cuteafd_transport::protocol_v2::compact_expert_wire_bytes(geometry, capacity, bf16)?;
        let span = cuteafd_transport::verbs_host_persistent_ring_bytes(rings.max_frame_bytes,
            request, reply, rings.slot_bytes, rings.alignment, rings.depth)?;
        for rank in 0..world {
            let io = working.rank_endpoints_io(rank, geometry, &[endpoint], rings)?;
            let mut worker = config(world, rank);
            worker.model_admission = Some(model.clone());
            worker.capacity = capacity;
            worker.rdma_endpoints = 1;
            worker.bf16_ingress = bf16;
            let budget = worker_ring_budget(&worker, geometry)?;
            assert_eq!(budget.limit(), span);
            assert!(budget.reserve(span + 1).is_err());
            let lease = budget.reserve(span)?;
            assert!(budget.reserve(1).is_err());
            drop(lease);
            assert_eq!((budget.used(), budget.peak()), (0, span));
            let (exchange, indices) = worker_host_exchange(&worker)?;
            let host = (exchange.ids.capacity() + exchange.routing.capacity()) * 4 + exchange.partials.capacity();
            let prefix = endpoint.response_prefix_bytes().unwrap();
            assert_eq!((io.mapped_rings, io.row_indices, io.host_exchange, io.endpoint_staging),
                (span as u64, (indices.capacity() * 4) as u64, host as u64, prefix as u64));
            if full {
                let device = devices.iter().find(|d| d.index as usize == rank).context("missing Spark rank")?;
                for (name, bytes) in [("rdma rings", span), ("expert row indices", indices.capacity() * 4),
                    ("host expert exchange", host), ("endpoint response prefixes", prefix)] {
                    let owners = device.items.iter().filter(|i| i.group == name).map(|i| i.bytes).collect::<Vec<_>>();
                    assert_eq!(owners, [bytes as u64], "{family} {unit}/{decode} {name}");
                }
                assert!(device.items.iter().all(|i| i.group != "expert intake"));
            }
            println!("{family} {ingress:?} rank={rank} unit={unit} decode={decode} capacity={capacity} request={request} reply={reply} span={span}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "manual archive check, install retired Kimi-K3.1-Pro-MC-EXLR8-K1P5-PMUL1X-F16@958dfca181; needs native SM121 PMUL worker PROGRAMS.json"]
fn installed_pmul_worker_rings() -> Result<()> {
    use cuteafd_ffi::pmul1x::Role;
    use cuteafd_loader_kimi_k3::families::kimi_k3::{pmul, spark};
    use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
    let snapshot = PathBuf::from(std::env::var("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")?)
        .join("hub/models--wrldsuksgo2mars--Kimi-K3.1-Pro-MC-EXLR8-K1P5-PMUL1X-F16/snapshots/958dfca181066f3e63873bba2b96c2e8b70cb2c2");
    let view = CheckpointView::select(&snapshot, CoreView::K8Compact)?;
    let catalog = cuteafd_loader::read_expert_catalog_view(&view)?;
    let source = catalog.pmul1x().context("missing PMUL source")?;
    let manifest = PathBuf::from(std::env::var("CUTEAFD_TEST_PMUL_WORKER")?);
    let programs = pmul::programs(&manifest, Role::Spark)?;
    assert!(pmul::programs(&manifest, Role::Rtx).is_err());
    let geometry = catalog.routed_experts().geometry()?;
    assert_eq!(geometry, ExpertGeometry::KIMI_K3);
    cuteafd_core::set_expert_geometry(geometry).map_err(|_| anyhow::anyhow!("run alone"))?;
    let layers = (catalog.routed_experts().first_layer..catalog.routed_experts().layers).collect::<Vec<_>>();
    let rings = crate::shared::placement::spark_rings(64 << 20)?;
    println!("PMUL worker seal={}", programs.seal());
    for world in [5, 6] {
        let working = SparkWorkingSet { spark_ranks: world, prefill_lanes: 1,
            spark_layers: layers.clone(), ..Default::default() };
        for rank in 0..world {
            let selected = pmul::spark_rank_source(source, &programs, &layers, world, rank, pmul::uses_push(&snapshot)?)?;
            for (unit, waves) in [(64, 1), (128, 1), (2752, 3)] {
                let executions = spark::pmul_executions(waves, unit, 128)?;
                let capacity = unit as u32;
                let endpoint = SparkEndpoint { capacity, ingress: SparkIngress::Fp8K32,
                    ring_depth: None, partial_reply_bytes: None };
                let assignment = SparkAssignment::from_pmul1x(source, &working, world, rank, &[endpoint], rings, &programs)?;
                let options = LayoutOptions { decode_lanes: 1, prefill_waves: waves,
                    prefill_unit_rows: Some(unit), ..Default::default() };
                assert_eq!(executions, planned_spark_executions_for_world("kimi_k3",
                    SparkBackend::for_catalog(&catalog)?, Some(128), &options, world, false)?);
                let model = ModelAdmission::for_clients(geometry, endpoint, rings, 1, executions)?;
                model.validate_pmul1x()?;
                let mut wrong = model.clone();
                wrong.endpoints[0].ingress = SparkIngress::Bf16;
                assert!(wrong.validate_pmul1x().is_err());
                let bytes = model.executions.workspace_bytes(|extent|
                    spark::pmul_owner_bytes(extent, selected.unit_limit))?.context("workspace overflow")?;
                let mut worker = config(world, rank);
                worker.capacity = capacity;
                worker.rdma_endpoints = 1;
                worker.model_admission = Some(model);
                let (request, reply) = cuteafd_transport::protocol_v2::compact_expert_wire_bytes(geometry, capacity, false)?;
                let span = cuteafd_transport::verbs_host_persistent_ring_bytes(rings.max_frame_bytes,
                    request, reply, rings.slot_bytes, rings.alignment, rings.depth)?;
                let budget = worker_ring_budget(&worker, geometry)?;
                assert_eq!(assignment.io.mapped_rings, span as u64);
                assert_eq!(budget.limit(), span);
                assert!(budget.reserve(span + 1).is_err());
                drop(budget.reserve(span)?);
                println!("PMUL world={world} rank={rank} unit={unit} waves={waves} request={request} reply={reply} span={span} execution={} staging={}",
                    bytes.device_bytes, bytes.pinned_bytes);
            }
        }
    }
    Ok(())
}

/// Use the real CLI solve for this card and ring setting. Run in a dedicated
/// process per solve because the transport caches its immutable settings.
#[test]
#[ignore = "requires installed GLM, MiMo or Step-5, CLI deployment JSON and matching ring environment"]
fn installed_profiled_deployment_rings() -> Result<()> {
    let reserve = std::env::var("CUTEAFD_TEST_RING_RESERVE").ok().map(|s| s.parse()).transpose()?;
    cuteafd_core::memory_policy::MemoryPolicy { spark_reserve: reserve, ..Default::default() }
        .scoped(check_profiled_deployment)
}

fn check_profiled_deployment() -> Result<()> {
    let path = std::env::var("CUTEAFD_TEST_RING_DEPLOYMENT")?;
    use sha2::{Digest, Sha256};
    let payload = std::fs::read(path)?;
    let plan: serde_json::Value = serde_json::from_slice(&payload)?;
    let programs = PathBuf::from(std::env::var("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?);
    let coordinator = std::fs::read(&programs)?;
    let spark = std::fs::read(programs.with_file_name("PROGRAMS.spark.json"))?;
    let target: serde_json::Value = serde_json::from_slice(&coordinator)?;
    let worker_programs: serde_json::Value = serde_json::from_slice(&spark)?;
    assert_eq!(target["capability"], serde_json::json!([12, 0]));
    assert_eq!(worker_programs["capability"], serde_json::json!([12, 1]));
    assert_eq!(target["sparkinfer_revision"], worker_programs["sparkinfer_revision"]);
    assert_eq!(plan["wip_launchable"], true);
    let family = plan["family"].as_str().context("family")?;
    let unit = u32::try_from(plan["prefill_unit_rows"].as_u64().context("prefill")?)?;
    let (geometry, world, capacities) = match family {
        "glm5" => (ExpertGeometry::GLM5, 4, vec![64, unit]),
        "glm5_flash" => (ExpertGeometry::GLM5_FLASH, 2, vec![unit]),
        "mimo_v2" => (ExpertGeometry::MIMO_V2_FLASH, 2, vec![64, 2752]),
        "step5" => (ExpertGeometry::STEP5, 3, vec![2752]),
        _ => anyhow::bail!("unexpected deployment {family}"),
    };
    let snapshot = PathBuf::from(plan["snapshot"].as_str().context("snapshot")?);
    let input = BudgetedPlanInput::open(&snapshot)?;
    let catalog = input.expert_catalog()?;
    assert_eq!(catalog.routed_experts().geometry()?, geometry);
    assert!(!input.checkpoint().spark_input_is_bf16());
    cuteafd_core::set_expert_geometry(geometry).map_err(|_| anyhow::anyhow!("run alone"))?;
    assert_eq!(plan["spark_expert_world"], world);
    assert_eq!(plan["decode_lanes"], 1);
    assert!(unit == 2752 || (unit == 64 && matches!(family, "glm5" | "glm5_flash")));
    let decode = u32::try_from(plan["decode_rows"].as_u64().context("decode")?)?;
    assert_eq!(decode, 64);
    let options = LayoutOptions {
        prefill_unit_rows: Some(u64::from(unit)), decode_lanes: 1,
        prefill_waves: plan["prefill_waves"].as_u64().context("waves")?.try_into()?,
        ..Default::default()
    };
    let backend = SparkBackend::for_catalog(catalog)?;
    match family {
        "mimo_v2" => assert_eq!(backend, SparkBackend::Fp8),
        _ => assert!(matches!(backend, SparkBackend::Exl3(_))),
    }
    let executions = if matches!(family, "mimo_v2" | "step5") {
        // Both serve paths take the decode owner from the family policy.
        cuteafd_loader_plan::plan::spark_executions::admit_family(
            family, &backend.exports(), None, 2752, options.prefill_waves)?
    } else {
        planned_spark_executions_for_world(family, backend, Some(decode), &options, world, false)?
    };
    let rings = crate::shared::placement::spark_rings(64 << 20)?;
    let endpoints = if family == "mimo_v2" {
        use cuteafd_loader_mimo_v2::families::mimo_v2::admission::{spark_endpoints, MimoDecodeCapacity};
        spark_endpoints(2752, options.mimo_expert_input, MimoDecodeCapacity::for_rows(decode as usize)?)?.to_vec()
    } else {
        capacities.into_iter().map(|capacity| SparkEndpoint {
            capacity, ingress: SparkIngress::Fp8K32, ring_depth: None, partial_reply_bytes: None,
        }).collect::<Vec<_>>()
    };
    let model = ModelAdmission::new(endpoints, rings, executions)?;
    model.validate(geometry)?;
    let per = model.ring_bytes(geometry)?;
    let sparks = plan["memory_layout"]["devices"].as_array().context("devices")?
        .iter().filter(|device| device["kind"] == "spark").collect::<Vec<_>>();
    assert_eq!(sparks.len(), world);
    let mut peaks = Vec::new();
    let mut arenas = Vec::new();
    for (rank, device) in sparks.iter().enumerate() {
        assert_eq!(device["index"], rank);
        let owners = device["items"].as_array().context("items")?.iter()
            .filter(|item| item["group"] == "rdma rings").map(|item| item["bytes"].as_u64())
            .collect::<Vec<_>>();
        assert_eq!(owners, [Some(per as u64)]);
        let mut worker = config(world, rank);
        worker.snapshot = snapshot.clone();
        worker.model_admission = Some(model.clone());
        worker.capacity = model.capacity();
        worker.rdma_endpoints = model.endpoints.len();
        worker.bf16_ingress = false;
        {
            let working = SparkWorkingSet { spark_ranks: world, prefill_lanes: 3,
                spark_layers: serde_json::from_value(plan["spark_roles"][rank]["layers"].clone())?,
                ..Default::default() };
            let bytes = model.executions.workspace_bytes(|extent|
                cuteafd_loader_plan::plan::layout::spark_slots::catalog_owner_bytes(
                    catalog, family, &working, rank, extent))?.context("workspace overflow")?;
            let io = selected_spark_io(&worker, geometry, worker_ring_geometry(&worker)?)?;
            let items = device["items"].as_array().context("items")?;
            assert!(items.iter().all(|i| i["group"] != "expert intake" && i["group"] != "expert waves"));
            for (name, expected) in [("execution owners", bytes.device_bytes), ("execution staging", bytes.pinned_bytes),
                ("host expert exchange", io.host_exchange), ("expert row indices", io.row_indices),
                ("endpoint response prefixes", io.endpoint_staging)] {
                assert_eq!(items.iter().filter(|i| i["group"] == name)
                    .map(|i| i["bytes"].as_u64().unwrap()).collect::<Vec<_>>(), [expected], "{name}");
            }

            // Header-only mount load, using the same per-layer plans and
            // maximum staging lifetimes as load_fp8 and load_exl3.
            let (mut staging, mut pinned, mut scratch) = (0, 0, 0);
            let mut resident = 0;
            if let Some(tensors) = catalog.fp8() {
                let recipe = cuteafd_loader_placement::plan::experts_core::spark_recipe(
                    "mimof:fp8", geometry.intermediate as usize, world)?;
                for &layer in &working.spark_layers {
                    let load = tensors.for_layer_metadata(layer)?.layer_load(layer, world, rank, recipe.slicing)?;
                    resident += load.resident;
                    pinned = pinned.max(load.pinned);
                    scratch = scratch.max(load.host);
                }
            } else {
                for &layer in &working.spark_layers {
                    let load = crate::shared::experts::exl3::Exl3Weights::plan(catalog, worker.exl3_selection(layer)?)?;
                    resident += load.resident_bytes;
                    staging = staging.max(load.device_staging_bytes);
                    pinned = pinned.max(load.pinned_host_bytes);
                    scratch = scratch.max(load.read_scratch_bytes);
                }
            }
            let weights = items.iter().filter(|i| i["group"] == "routed_expert" || i["group"] == "routed expert arena")
                .map(|i| i["bytes"].as_u64().unwrap()).sum::<u64>();
            assert_eq!(weights, resident as u64);
            let peak = spark_admission_budget_for_geometry(&worker, geometry, resident, staging, pinned, scratch,
                bytes.total().context("workspace total")?.try_into()?)?;
            assert_eq!(peak.serve_owners as u64, io.serve_owners(bytes)?);
            let exact = peak.load_peak.max(peak.serve_peak);
            check_worker_peaks(rank, LoadPath::Mount, peak.load_peak, peak.serve_peak, exact)?;
            assert!(check_worker_peaks(rank, LoadPath::Mount, peak.load_peak, peak.serve_peak, exact - 1).is_err());
            // Only the default census was already paid before the worker
            // sampled availability. An explicit reserve stays in both peaks.
            use cuteafd_core::memory_layout::{spark_runtime_reserve_group, SPARK_WORKER_PROCESS_RESIDENT_BYTES,
                SPARK_WORKER_PROCESS_RESIDENT_GROUP};
            let reserve = cuteafd_core::memory_policy::MemoryPolicy::current().spark_reserve;
            let process = if reserve.is_none() { SPARK_WORKER_PROCESS_RESIDENT_BYTES } else { 0 };
            let runtime = items.iter().filter(|i| i["group"] == SPARK_WORKER_PROCESS_RESIDENT_GROUP
                || i["group"] == "SPARK_RESERVE" || i["group"] == "context+modules")
                .map(|i| (i["group"].as_str().unwrap(), i["bytes"].as_u64().unwrap())).collect::<Vec<_>>();
            assert_eq!(runtime, [(spark_runtime_reserve_group(), reserve.unwrap_or(process))]);
            let total = items.iter().map(|i| i["bytes"].as_u64().unwrap()).sum::<u64>();
            assert!(total <= device["worker_budget_bytes"].as_u64().context("worker budget")?);
            let planned = total.checked_sub(process).context("missing process owner")?;
            let excess = items.iter().filter(|i| i["group"] == "MiMo mount staging above serve"
                || i["group"] == "GLM mount staging above serve")
                .map(|i| i["bytes"].as_u64().unwrap()).sum::<u64>();
            assert_eq!(excess, peak.load_peak.saturating_sub(peak.serve_peak) as u64);
            if unit == 64 { assert!(excess > 0, "small GLM mount must dominate serve"); }
            assert_eq!(planned - excess, peak.serve_peak as u64);
            assert_eq!(planned, exact as u64, "{family} rank={rank} load={} serve={} staging={staging} pinned={pinned} scratch={scratch}",
                peak.load_peak, peak.serve_peak);
            if family == "step5" {
                use crate::shared::{experts::{exl3, weight_layout}, memory::push_exl3::RankPlan};
                // Follow load_exl3 through its final rank allocation, then compare
                // the alternative push plan. A matching sum can hide swapped views.
                assert_eq!(plan["spark_roles"][rank]["rank"], rank);
                worker.selected_layers = Some(working.spark_layers.clone());
                let layers = worker.resident_layers(catalog.routed_experts().layers)?;
                let selected = layers.iter().map(|&layer| worker.exl3_selection(layer)).collect::<Result<Vec<_>>>()?;
                let regions = exl3::regions(catalog, selected)?;
                let layout = weight_layout::layout(0, "exl3", regions.clone())?;
                assert_eq!(layout.bytes(), resident);
                assert_eq!(layout.views().len(), layers.len());
                weight_layout::admit(&layout, 0, 0, resident)?;
                assert!(weight_layout::admit(&layout, 0, 0, resident - 1).is_err());

                let push_plan = RankPlan::new(catalog, &layers, world, rank, resident)?;
                assert_eq!(push_plan.layout.backing_bytes(), resident);
                for (index, (name, size)) in regions.iter().enumerate() {
                    let view = layout.view(name).context("missing mounted layer")?;
                    let pushed = push_plan.layout.region(index)?;
                    assert_eq!((view.offset(), view.bytes()), (pushed.start, pushed.len()));
                    assert_eq!(*size, pushed.len());
                }
                let validation = push_plan.validation.bytes();
                let headroom = spark_runtime_headroom(&worker, geometry, push_plan.layout.bytes())?;
                let push_load = push::load_peak(resident, validation, scratch, headroom)?
                    .max(peak.startup_peak_for(resident, headroom)?);
                let push_serve = peak.serve_peak_for(resident, headroom)?;
                assert_eq!(push_serve, peak.serve_peak);
                check_worker_peaks(rank, LoadPath::Push, push_load, push_serve, planned.try_into()?)?;
                let required = push_load.max(push_serve);
                assert!(check_worker_peaks(rank, LoadPath::Push, push_load, push_serve, required - 1).is_err());
                arenas.push(serde_json::json!({"rank":rank,"id":layout.id(),"regions":regions,
                    "backing":push_plan.layout.backing_bytes(),"validation":validation,"push_load":push_load}));
            }
            peaks.push(serde_json::json!({"rank":rank, "process":process, "load":peak.load_peak, "serve":peak.serve_peak,
                "resident":resident, "staging":staging, "pinned":pinned, "scratch":scratch, "headroom":peak.headroom}));
        }
        let budget = worker_ring_budget(&worker, geometry)?;
        assert_eq!(budget.limit(), per);
        assert!(budget.reserve(per + 1).is_err());
        let all = budget.reserve(per)?;
        assert!(budget.reserve(1).is_err());
        drop(all);
        assert_eq!((budget.used(), budget.peak()), (0, per));
    }
    println!("installed_profiled_worker {}", serde_json::json!({
        "family": family, "world": world, "model": model, "per_rank": per, "peaks": peaks, "arenas": arenas,
        "deployment": format!("{:x}", Sha256::digest(payload)),
        "coordinator_programs": format!("{:x}", Sha256::digest(coordinator)),
        "spark_programs": format!("{:x}", Sha256::digest(spark)),
    }));
    Ok(())
}

#[test]
#[ignore = "requires installed V4 Pro EXL3 snapshot (or manual archive install of retired Mistral-Large-4-EXL3-K4@9c354cee78) and PROGRAMS.json"]
fn installed_v4_pro_and_ml4_exl3_worker_intake_parity() -> Result<()> {
    check_exl3_worker_parity(true)
}

#[test]
#[ignore = "requires installed EXL3 snapshot (manual archive install for retired Mistral-Large-4-EXL3-K4@9c354cee78) and PROGRAMS.json, independent of SM121 exports"]
fn installed_v4_pro_and_ml4_exl3_worker_arena_parity() -> Result<()> {
    check_exl3_worker_parity(false)
}

fn check_exl3_worker_parity(check_workspace: bool) -> Result<()> {
    use crate::shared::experts::{exl3, weight_layout};
    use crate::shared::experts::exl3::execution::{Exl3Epilogue, Exl3InputFormat};
    use crate::shared::experts::exl3::worker::Exl3Worker;
    use cuteafd_loader_placement::placement::OnboardSetting;
    use cuteafd_loader_plan::plan::layout::spark_slots;

    let family = std::env::var("CUTEAFD_TEST_INTAKE_FAMILY")?;
    let (geometry, snapshot, worlds, sm121_dir): (_, _, &[usize], Option<&str>) = match family.as_str() {
        "deepseek_v4" => (
            ExpertGeometry::DEEPSEEK_V4_PRO,
            "models--wrldsuksgo2mars--DeepSeek-V4-Pro-0813-EXL3-K2-calibrated-v1/snapshots/7a63f24905223aff19212d65226be708950823ac",
            &[4, 5, 6, 7, 8],
            Some("batch36-compare-sm/sm121-r2/exl3-dsv4p-k23-spark/candidate"),
        ),
        "mistral_large4" => (
            ExpertGeometry::MISTRAL_LARGE4,
            "models--wrldsuksgo2mars--Mistral-Large-4-EXL3-K4/snapshots/9c354cee78cd6feddb057549b8edde6e3b319822",
            &[4, 5, 6, 7, 8],
            None,
        ),
        other => anyhow::bail!("unknown intake parity family {other}"),
    };
    let hub = PathBuf::from(std::env::var("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")?).join("hub");
    let programs = PathBuf::from(std::env::var("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?);
    let artifacts = std::env::var("CUTEAFD_DEV_ARTIFACTS").ok().map(PathBuf::from);
    let snap_path = hub.join(snapshot);
    let input = BudgetedPlanInput::open(&snap_path)?;
    let catalog = input.expert_catalog()?;
    assert_eq!(catalog.routed_experts().geometry()?, geometry);
    assert!(catalog.exl3().is_some());
    assert!(!input.checkpoint().spark_input_is_bf16());
    assert_eq!(Exl3Epilogue::for_catalog(catalog), Exl3Epilogue::Sum);
    cuteafd_core::set_expert_geometry(geometry).map_err(|_| anyhow::anyhow!("run alone"))?;
    let backend = SparkBackend::for_catalog(catalog)?;
    let rings = crate::shared::placement::spark_rings(64 << 20)?;
    let shape = catalog.routed_experts();
    let all_routed: Vec<usize> = (shape.first_layer..shape.layers).collect();
    let input_row = u64::from(geometry.hidden) + u64::from(geometry.hidden) / 32;
    let intake_per_row = cuteafd_core::spark_worker_intake_row_bytes(geometry, input_row, false);

    for &world in worlds {
        let first_auto = if family == "deepseek_v4" { 4 } else { 5 };
        let mut cases: Vec<(usize, u32, u64, u32, Option<OnboardSetting>)> = vec![
            (if world == first_auto { 1 } else { 2 }, 2752, 3, 64, None),
            (1, 2752, 3, 64, Some(OnboardSetting::Layers(0))),
            (1, 4096, 1, 64, Some(OnboardSetting::Layers(0))),
            (1, 64, 1, 64, Some(OnboardSetting::Layers(0))),
        ];
        if family == "mistral_large4" {
            // ML4 already uses SparkLinks::Split([decode, prefill]); verify decode > prefill_unit too.
            cases.push((1, 64, 1, 128, Some(OnboardSetting::Layers(0))));
        }
        if world == 6 {
            cases.push((1, 2752, 3, 128, Some(OnboardSetting::Layers(0))));
        }
        // TP4 has no ML4 execution census. Still check every resident
        // backing in the refused plan without claiming executable admission.
        let missing = family == "mistral_large4" && world == 4;
        if missing {
            cases.retain(|&(_, unit, _, decode, _)| unit == 64 && decode == 64);
        }
        for (rtx, unit, waves, decode, onboard) in cases {
            let report = input.plan(&PlanOptions {
                placement: ExpertPlacement::from_spark_ranks(world),
                decode_rows: Some(decode),
                vision: MediaMode::Off,
                audio: MediaMode::Off,
                draft_ownership: Some(DraftOwnership::None),
                layout: Some(LayoutOptions {
                    workspace_manifest: Some(programs.clone()),
                    glm5_drafter_disabled: true,
                    onboard,
                    head_split: rtx == 2,
                    physical_sms: Some(188),
                    rtx_bytes: vec![96 << 30; rtx],
                    spark_rank_bytes: vec![121 << 30; world],
                    pool_tokens: Some(262_144),
                    context_tokens: 262_144,
                    concurrency: 16,
                    host_cache_bytes: Some(0),
                    decode_rows: decode,
                    spark_capacity_rows: u64::from(unit),
                    prefill_unit_rows: Some(u64::from(unit)),
                    prefill_rows: u64::from(unit),
                    prefill_waves: waves,
                    prefill_lanes: waves,
                    decode_lanes: 1,
                    ..Default::default()
                }),
                ..Default::default()
            })?;
            ensure!(report.prefill_unit_rows == Some(u64::from(unit)) && report.prefill_waves == Some(waves),
                "{family} tp{world}: expected {unit}x{waves}, got {:?}x{:?} hints={:?}",
                report.prefill_unit_rows, report.prefill_waves, report.hints);
            let layout = report.memory_layout.as_ref().context("missing memory_layout")?;
            let sparks: Vec<_> = layout.devices.iter().filter(|d| d.kind == DeviceKind::Spark).collect();
            assert_eq!(sparks.len(), world, "{family} tp{world} {unit}x{waves}/d{decode}");
            let spark_layers: Vec<usize> = report.solver_placement.as_ref()
                .map(|p| p.layers.iter().enumerate()
                    .filter_map(|(l, h)| (h.experts == cuteafd_loader_placement::placement::ExpertHome::Spark).then_some(l))
                    .collect())
                .unwrap_or_else(|| all_routed.clone());
            assert!(!spark_layers.is_empty());
            let working = SparkWorkingSet {
                spark_ranks: world,
                prefill_lanes: waves,
                spark_layers: spark_layers.clone(),
                ..Default::default()
            };
            let exec_options = LayoutOptions {
                decode_rows: decode,
                spark_capacity_rows: u64::from(unit),
                prefill_unit_rows: Some(u64::from(unit)),
                prefill_waves: waves,
                prefill_lanes: waves,
                decode_lanes: 1,
                ..Default::default()
            };
            let executions = planned_spark_executions_for_world(&family, backend, Some(decode), &exec_options, world, false)?;
            assert_eq!(executions.prefill.buffered_units, waves as u8);
            let prefill_link = if family == "mistral_large4" { unit } else { unit.max(decode) };
            let endpoints = vec![
                SparkEndpoint { capacity: decode, ingress: SparkIngress::Fp8K32, ring_depth: None, partial_reply_bytes: None },
                SparkEndpoint { capacity: prefill_link, ingress: SparkIngress::Fp8K32, ring_depth: None, partial_reply_bytes: None },
            ];
            let model = ModelAdmission::new(endpoints, rings, executions.clone())?;
            model.validate(geometry)?;

            for rank in 0..world {
                let device = sparks.iter().find(|d| d.index as usize == rank).context("missing spark rank")?;
                let get = |g: &str| device.items.iter().filter(|i| i.group == g).map(|i| i.bytes).sum::<u64>();
                let mut worker = config(world, rank);
                worker.snapshot = snap_path.clone();
                worker.model_admission = Some(model.clone());
                worker.capacity = model.capacity();
                worker.rdma_endpoints = model.endpoints.len();
                worker.selected_layers = Some(spark_layers.clone());

                let selected: Vec<_> = spark_layers.iter().map(|&l| worker.exl3_selection(l)).collect::<Result<_>>()?;
                let plans: Vec<_> = selected.iter().map(|&s| exl3::Exl3Weights::plan(catalog, s)).collect::<Result<_>>()?;
                let staging = plans.iter().map(|p| p.device_staging_bytes).max().unwrap_or(0);
                let pinned = plans.iter().map(|p| p.pinned_host_bytes).max().unwrap_or(0);
                let scratch = plans.iter().map(|p| p.read_scratch_bytes).max().unwrap_or(0);
                let regions = exl3::regions(catalog, selected)?;
                let worker_resident = weight_layout::layout(0, "exl3", regions)?.bytes();

                assert_eq!(worker_resident, plans.iter().map(|plan| plan.resident_bytes).sum::<usize>());
                if matches!(onboard, Some(OnboardSetting::Layers(0))) {
                    assert_eq!(spark_layers, all_routed);
                }
                let mut owners = device.items.iter().filter(|i| i.group == "routed_expert");
                let owner = owners.next().context("missing Spark weight owner")?;
                assert!(owners.next().is_none());
                assert_eq!(owner.basis, cuteafd_core::memory_layout::Basis::Exact);
                assert_eq!(owner.bytes, worker_resident as u64, "{family} tp{world} rank={rank} {onboard:?}");
                if missing {
                    assert!(!report.placement_supported);
                    assert!(report.hints.iter().any(|h| h.what.contains("no Mistral Large 4 TP4 EXL3 allocation census")),
                        "unexpected refusal: {:?}", report.hints);
                    println!("RESIDENT_ONLY {family} {world} {rank} {worker_resident} refused missing census");
                    continue;
                }
                assert!(device.items.iter().all(|i| i.group != "expert intake"),
                    "{family} tp{world} rank={rank} {unit}x{waves}/d{decode}: duplicate expert intake present");
                assert!(device.items.iter().all(|i| i.group != "other"),
                    "{family} tp{world} rank={rank}: unexpected 'other' ledger item");
                assert!(get("expert waves") > 0, "{family} tp{world} rank={rank}: expert waves must be retained");

                let owner_fn = spark_slots::owner_bytes(input.raw(), &working, &family, rank)?;
                let planned_ws = executions.workspace_bytes(&owner_fn)?.context("planned ws overflow")?;
                let prefill_owner = owner_fn(executions.owners().last().unwrap())?;
                let plan_waves = get("expert waves");
                let plan_exec = get("execution owners");
                let plan_stg = get("execution staging");
                assert_eq!(plan_exec, planned_ws.device_bytes - plan_waves.min(prefill_owner.scratch + prefill_owner.io),
                    "{family} tp{world} rank={rank} {unit}x{waves}/d{decode} execution owners credit");
                assert_eq!(plan_stg, planned_ws.pinned_bytes,
                    "{family} tp{world} rank={rank} {unit}x{waves}/d{decode} execution staging");
                assert!(plan_waves + plan_exec >= planned_ws.device_bytes);

                let serving = plan_waves + plan_exec + plan_stg + get("host expert exchange")
                    + get("expert row indices") + get("rdma rings") + get("endpoint response prefixes");
                let excess = ((staging + pinned + scratch) as u64).saturating_sub(serving);
                let charges = device.items.iter().filter(|i| i.group == "EXL3 mount staging above serve")
                    .map(|i| i.bytes).collect::<Vec<_>>();
                assert_eq!(charges, if excess == 0 { vec![] } else { vec![excess] });
                println!("ARENA {family} {world} {rank} {unit} {waves} {decode} {onboard:?} {worker_resident} {} {excess}",
                    device.used_bytes());
                if !check_workspace { continue; }

                let worker_ws = if family == "deepseek_v4" {
                    let art = artifacts.as_ref().context("CUTEAFD_DEV_ARTIFACTS required for V4 Pro SM121 manifest check")?;
                    let rel = sm121_dir.context("missing sm121_dir")?;
                    let first_plan = exl3::planned_residency(catalog, worker.exl3_selection(spark_layers[0])?)?;
                    let pkg_dir = art.join(rel).join(format!("tp{}-width{}", world, first_plan.intermediate));
                    ensure!(pkg_dir.is_dir(), "missing SM121 V4 Pro manifest dir {}", pkg_dir.display());
                    let exports = crate::shared::experts::exl3::execution::Exl3Exports::default();
                    let seg = if first_plan.unit_map.is_none() {
                        Exl3Worker::segments_directory_for_input(&pkg_dir, Exl3Epilogue::Sum, Exl3InputFormat::Fp8K32, exports.prefill)
                    } else { None };
                    let ws = spark_execution_workspace(&worker, |cap, _, staging_rows, ext| {
                        let dev = Exl3Worker::plan_for_extent(&pkg_dir, cap, exports, Exl3Epilogue::Sum, Exl3InputFormat::Fp8K32, seg.as_ref().map(|_| ext))?;
                        let stg = staging_rows as usize * geometry.topk as usize * 8;
                        let desc = if seg.is_some() && ext.segment_rows().is_some() && ext.staged_rows().is_some() {
                            crate::shared::experts::execution::waves::WaveStaging::pinned_bytes(ext)
                        } else {
                            0
                        };
                        Ok((dev, 0, stg + desc))
                    })?;
                    assert!(planned_ws.device_bytes >= ws.device_bytes,
                        "v4p tp{world} {unit}x{waves}/d{decode}: planned {} < worker {}", planned_ws.device_bytes, ws.device_bytes);
                    assert_eq!(planned_ws.pinned_bytes, ws.pinned_bytes,
                        "v4p tp{world} {unit}x{waves}/d{decode}: pinned mismatch");
                    ws
                } else {
                    let census = spark_slots::exl3_census();
                    let row = census.iter().find(|r| r["family"] == "mistral_large4" && r["format"] == "exl3" && r["world"] == world)
                        .context("ml4 census")?;
                    let installed = row["manifests"].as_array().context("ml4 manifests")?;
                    let ws = spark_execution_workspace(&worker, |cap, _, staging_rows, ext| {
                        let caps = cuteafd_core::Exl3RowPolicy::for_geometry(geometry).capacities(cap as usize)?;
                        let ms: Vec<_> = caps.iter().map(|&c| installed.iter().find(|m| m["capacity"] == c).cloned().unwrap()).collect();
                        let layout = cuteafd_loader_placement::serving_capacity::Exl3WorkspaceLayout::from_manifests(
                            &ms, true, Exl3Epilogue::Sum)?;
                        let input_row = geometry.hidden as usize + geometry.hidden as usize / 32;
                        let route_io = cap as usize * geometry.topk as usize * 8;
                        let stg = staging_rows as usize * geometry.topk as usize * 8;
                        let (dev, w_pin) = if let (Some(width), Some(seg_rows), Some(staged)) = (
                            spark_slots::exl3_segment_width(geometry, world),
                            ext.segment_rows(),
                            ext.staged_rows(),
                        ) {
                            let seg = cuteafd_core::spark_executions::Exl3SegmentGeometry::for_spark(
                                geometry.hidden, width, geometry.topk, geometry.experts);
                            let (seg_layout, seg_total) = seg.named_layout(seg_rows).context("ml4 segment layout")?;
                            let combined = usize::try_from(layout.combined_with_segment(&seg_layout, seg_total)?)?
                                + usize::try_from(cuteafd_core::spark_executions::Exl3SegmentGeometry::LUT_BYTES)?;
                            let input_io = (staged.max(cap) as usize) * input_row;
                            let tables = (seg_rows as usize) * (16 + 8 * geometry.topk as usize);
                            let desc = crate::shared::experts::execution::waves::WaveStaging::pinned_bytes(ext);
                            (combined + input_io + route_io + tables, desc)
                        } else {
                            let arena = usize::try_from(layout.bytes()?)?;
                            (arena + cap as usize * input_row + route_io, 0)
                        };
                        Ok((dev, 0, stg + w_pin))
                    })?;
                    assert_eq!(planned_ws, ws, "ml4 tp{world} {unit}x{waves}/d{decode}: worker workspace mismatch");
                    ws
                };

                let io = selected_spark_io(&worker, geometry, worker_ring_geometry(&worker)?)?;
                assert_eq!(io.intake, u64::from(unit.max(decode)) * intake_per_row);
                io.validate_workspace(worker_ws)?;
                let peak = spark_admission_budget_for_geometry(
                    &worker, geometry, worker_resident, staging, pinned, scratch,
                    worker_ws.total().context("worker ws total")?.try_into()?,
                )?;
                assert_eq!(peak.serve_owners as u64, io.serve_owners(worker_ws)?);
                assert_eq!(get("host expert exchange"), peak.exchange as u64);
                assert_eq!(get("expert row indices"), peak.row_indices as u64);
                if family == "mistral_large4" {
                    assert_eq!(get("rdma rings"), peak.rings as u64);
                    assert_eq!(get("endpoint response prefixes"), peak.endpoint_staging as u64);
                } else {
                    assert!(get("rdma rings") >= peak.rings as u64);
                    assert!(get("endpoint response prefixes") >= peak.endpoint_staging as u64);
                }
                // The worker starts after the process reserve is resident.
                // Exclude it when checking both future peaks.
                use cuteafd_core::memory_layout::{SPARK_WORKER_PROCESS_RESIDENT_GROUP, SPARK_WORKER_PROCESS_RESIDENT_BYTES};
                let process = get(SPARK_WORKER_PROCESS_RESIDENT_GROUP);
                assert_eq!(process, SPARK_WORKER_PROCESS_RESIDENT_BYTES);
                let future = usize::try_from(device.used_bytes() - process)?;
                let required = peak.load_peak.max(peak.serve_peak);
                check_worker_peaks(rank, LoadPath::Mount, peak.load_peak, peak.serve_peak, future)?;
                check_worker_peaks(rank, LoadPath::Mount, peak.load_peak, peak.serve_peak, required)?;
                assert!(check_worker_peaks(rank, LoadPath::Mount, peak.load_peak, peak.serve_peak, required - 1).is_err());
                println!(
                    "PARITY {family} tp{world} rtx{rtx} rank={rank} {unit}x{waves}/d{decode} onboard={onboard:?}: \
                     intake_removed={} plan_waves={plan_waves} plan_exec={plan_exec} planned_ws_dev={} worker_ws_dev={} \
                     pin={} serve_owners={} worker_exact={}",
                    io.intake, planned_ws.device_bytes, worker_ws.device_bytes,
                    worker_ws.pinned_bytes, peak.serve_owners, peak.load_peak.max(peak.serve_peak),
                );
            }
        }
    }
    Ok(())
}
