//! Target-only worker admission over the existing SparkLink, EXL3 package
//! selection and shared execution-owner ladder. No separate worker protocol.
use anyhow::{ensure, Context, Result};
use cuteafd_core::ExpertGeometry;
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_placement::{OfficialV41Catalog, placement::PreparedSparkLink, plan::checkpoint::CheckpointView};
use cuteafd_transport::{TcpTransportConfig, ExpertV2Dtype, SparkSessionShape,
    expert::{SparkWorld, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16},
    worker_selection::ModelAdmission};
use crate::shared::{placement::SparkAdmission, spark_intake::SparkLink};
use std::{net::SocketAddr, path::Path, sync::Arc};
use crate::shared::{experts::rtx::{exl3::Exl3Tp2, RtxSelectionPolicy, RtxExpertLayer,
    RtxShard, PartialDtype, PartialLayout, ExpertInput, Routes},
    memory::device::{Device, Stream}};
use super::forward::RouteViews;
use crate::shared::experts::exl3::execution::Exl3Modules;
use cuteafd_loader_ernie55_flash::families::ernie55_flash::fit::ResidentExpertRank;

/// Compare every physical expert allocation after startup. Shared buffers
/// observed through additional capacity bindings are views of the first owner.
fn reconcile(lane: &Exl3Tp2<'_>, admission: &ResidentExpertRank) -> Result<()> {
    reconcile_arena(lane, admission, cuteafd_core::memory_layout::Category::Experts, admission.weights)
}

/// The draft arena also owns dense tensors. Its one physical backing is larger
/// than the three expert regions retained by the execution lane.
pub(super) fn reconcile_arena(lane: &Exl3Tp2<'_>, admission: &ResidentExpertRank,
    category: cuteafd_core::memory_layout::Category, arena_bytes: u64) -> Result<()> {
    use std::collections::BTreeMap;
    use cuteafd_core::memory_layout::Category;
    use cuteafd_loader_placement::{placement::planner::CoordinatorDevices, placement::planner::Lifetime};
    use cuteafd_loader_placement::serving_capacity::Exl3WorkspaceLayout;
    let shard = match (admission.ranks, admission.rank) {
        (1, 0) => RtxShard::Whole,
        (2, rank @ 0..=1) => RtxShard::Tp2 { rank: rank as u8 },
        _ => anyhow::bail!("ERNIE invalid resident expert rank"),
    };
    ensure!(lane.shard() == shard && lane.layers() == admission.layers.as_slice(),
        "ERNIE loaded expert shard or layer set differs from admission");
    let devices = [lane.device()];
    let mut inventory = crate::shared::memory::receipts::Inventory::new(
        CoordinatorDevices::new(&devices)?, "target", Lifetime::RESIDENT, Category::Workspace, "expert workspace");
    lane.allocation_receipts(&mut inventory, "experts")?;
    let capacities = cuteafd_core::Exl3RowPolicy::for_geometry(ExpertGeometry::ERNIE55_FLASH)
        .capacities(admission.rows)?;
    let expected = Exl3WorkspaceLayout::rtx_receipts(
        admission.workspace.iter().map(|(name, bytes)| (name.as_str(), *bytes)), &capacities)?;
    let expected = expected.into_iter().collect::<BTreeMap<_, _>>();
    ensure!(expected.len() == admission.workspace.len(), "ERNIE duplicate planned expert owner");
    let mut weights = Vec::new();
    let mut actual = BTreeMap::new();
    for receipt in inventory.receipts.into_iter().filter(|r| r.allocation.view.is_none()) {
        let a = receipt.allocation;
        if a.group == "weight arena" && a.category == category {
            weights.push(a.bytes);
        } else {
            let name = a.id.strip_prefix("target.experts.").context("ERNIE unexpected expert backing")?;
            ensure!(actual.insert(name.to_owned(), a.bytes).is_none(), "ERNIE duplicate expert owner {name}");
        }
    }
    ensure!(weights.as_slice() == [arena_bytes] && lane.resident_bytes() as u64 == admission.weights,
        "ERNIE rank {} expert weight arena differs: {weights:?} vs {}", admission.rank, admission.weights);
    ensure!(actual == expected, "ERNIE rank {} expert workspace differs: {actual:?} vs {expected:?}", admission.rank);
    Ok(())
}

/// Selected EXL3 code owner, retained from the measured pre-weight window
/// through the exact allocating shape. The private fields prevent a caller
/// substituting an unmeasured or differently sized module vector.
pub struct PreloadedExpertModules<'a> {
    device: i32,
    package: std::path::PathBuf,
    rows: usize,
    ranks: usize,
    modules: Vec<Exl3Modules<'a>>,
}

impl<'a> PreloadedExpertModules<'a> {
    pub fn into_modules(self, device: Device<'a>, package: &Path,
        rows: usize, ranks: usize) -> Result<Vec<Exl3Modules<'a>>> {
        ensure!(self.device == device.id && self.package == package && self.rows == rows
            && self.ranks == ranks && !self.modules.is_empty(),
            "ERNIE measured EXL3 preweight module shape differs from the allocating owner");
        Ok(self.modules)
    }
}

/// Selected EXL3 code owners, loaded in the pre-weight measurement window and
/// transferred to the exact target/draft execution lane. No weight payload.
pub fn preload_local_modules<'a>(device: Device<'a>, package: &Path,
    rows: usize, ranks: usize) -> Result<PreloadedExpertModules<'a>> {
    let selection = RtxSelectionPolicy::CanonicalDecode;
    let modules = match ranks {
        1 => Exl3Tp2::preload_whole_modules(device, package, rows, ExpertGeometry::ERNIE55_FLASH, selection)?,
        2 => Exl3Tp2::preload_tp2_modules(device, package, rows, ExpertGeometry::ERNIE55_FLASH, selection)?,
        _ => anyhow::bail!("ERNIE resident EXL3 rank count"),
    };
    Ok(PreloadedExpertModules { device: device.id, package: package.to_path_buf(), rows, ranks, modules })
}

/// Whole resident routed layers use the existing EXL3 package/arena owner.
/// The native producer consumes BF16 latent rows and writes FP32 token sums.
/// Package and weight footprint verification happens before the lane is built.
pub fn load_resident<'a>(device: Device<'a>, catalog: &OfficialV41Catalog,
    package: &Path, admission: &ResidentExpertRank, modules: PreloadedExpertModules<'a>) -> Result<Exl3Tp2<'a>> {
    ensure!(cuteafd_core::expert_geometry() == ExpertGeometry::ERNIE55_FLASH
        && catalog.routed_experts().geometry()? == ExpertGeometry::ERNIE55_FLASH,
        "ERNIE resident expert geometry");
    ensure!((admission.rank, admission.ranks) == (0, 1), "ERNIE whole expert placement");
    let selection = RtxSelectionPolicy::CanonicalDecode;
    let modules = modules.into_modules(device, package, admission.rows, 1)?;
    let weights = Exl3Tp2::load_whole_weights(device, catalog, package, admission.layers.clone(),
        admission.rows, admission.budget()?, selection)?;
    let lane = weights.execution_with_modules(Some(modules))?;
    reconcile(&lane, admission)?;
    Ok(lane)
}

/// Device-scoped native modules verified before the first target weight read.
/// The execution lanes consume these same handles after their arenas are loaded.
pub struct PreparedPairExperts<'a, 'p> {
    devices: [Device<'a>; 2],
    catalog: &'p OfficialV41Catalog,
    packages: [&'p Path; 2],
    admissions: [&'p ResidentExpertRank; 2],
    modules: [Vec<Exl3Modules<'a>>; 2],
}

impl<'a, 'p> PreparedPairExperts<'a, 'p> {
    pub fn new(devices: [Device<'a>; 2], catalog: &'p OfficialV41Catalog,
        packages: [&'p Path; 2], admissions: [&'p ResidentExpertRank; 2], modules: [PreloadedExpertModules<'a>; 2]) -> Result<Self> {
        let geometry = ExpertGeometry::ERNIE55_FLASH;
        ensure!(cuteafd_core::expert_geometry() == geometry && catalog.routed_experts().geometry()? == geometry,
            "ERNIE TP2 resident expert geometry");
        let [a, b] = admissions;
        ensure!(devices[0].id != devices[1].id && std::ptr::eq(devices[0].library, devices[1].library)
            && (a.rank, b.rank, a.ranks, b.ranks) == (0, 1, 2, 2) && a.layers == b.layers && a.rows == b.rows,
            "ERNIE expert pair placement differs");
        let [first, second] = modules;
        let modules = [first.into_modules(devices[0], packages[0], a.rows, 2)?,
            second.into_modules(devices[1], packages[1], b.rows, 2)?];
        Ok(Self { devices, catalog, packages, admissions, modules })
    }

    pub fn load(self) -> Result<[Exl3Tp2<'a>; 2]> {
        let [a, b] = self.admissions;
        let [left, right] = Exl3Tp2::load_pair_weights(self.devices, self.catalog, ExpertGeometry::ERNIE55_FLASH,
            self.packages, a.layers.clone(), a.rows, [a.budget()?, b.budget()?], RtxSelectionPolicy::CanonicalDecode, crate::shared::experts::exl3::execution::Exl3Prefill::A16)?;
        let [first, second] = self.modules;
        let pair = [left.execution_with_modules(Some(first))?, right.execution_with_modules(Some(second))?];
        reconcile(&pair[0], a)?;
        reconcile(&pair[1], b)?;
        Ok(pair)
    }
}

/// Validate the resident producer against the actual device/submodel shard.
pub(super) fn validate_resident(experts: &Exl3Tp2<'_>, layer: usize, rows: usize, route: &RouteViews,
    stream: &Stream<'_>, shard: RtxShard) -> Result<()> {
    ensure!(experts.shard() == shard && !experts.uses_fp8_input()
        && experts.partial() == PartialDtype::F32
        && experts.partial_layout(rows)? == PartialLayout::Tokens
        && experts.device() == stream.device.id && experts.layers().contains(&layer),
        "ERNIE local routed owner must contain the admitted shard with BF16 input and FP32 token sums");
    let geometry = ExpertGeometry::ERNIE55_FLASH;
    ensure!(rows > 0 && [route.latent, route.ids, route.weights, route.sum].into_iter()
        .zip([geometry.hidden as usize * 2, geometry.topk as usize * 4,
            geometry.topk as usize * 4, geometry.hidden as usize * 4])
        .all(|(view, stride)| view.device_id == stream.device.id && !view.ptr.is_null()
            && rows.checked_mul(stride).is_some_and(|bytes| bytes <= view.bytes)),
        "ERNIE local routed views differ from admitted geometry");
    Ok(())
}

unsafe fn enqueue_resident_shard(experts: &mut Exl3Tp2<'_>, shard: RtxShard, layer: usize,
    rows: usize, route: RouteViews, stream: &Stream<'_>, abort: &mut dyn FnMut()) -> Result<()> {
    validate_resident(experts, layer, rows, &route, stream, shard)?;
    // SAFETY: caller owns rank-local views on this stream through drain/abort.
    unsafe { experts.enqueue_sum_into(layer, rows, ExpertInput::Bf16(route.latent.ptr),
        Routes { ids: route.ids.ptr, weights: route.weights.ptr }, route.sum, stream.raw, abort) }
}

/// # Safety
/// The exclusive target lane retains its routed operands on this stream,
/// and drains before any expert or target storage can retire.
pub unsafe fn enqueue_resident(experts: &mut Exl3Tp2<'_>, layer: usize,
    rows: usize, route: RouteViews, stream: &Stream<'_>) -> Result<()> {
    // SAFETY: complete local owner on target stream without peer waits.
    unsafe { enqueue_resident_shard(experts, RtxShard::Whole, layer, rows, route, stream, &mut || {}) }
}

/// Enqueue one TP2 half on its rank stream inside a rank-local graph section.
///
/// # Safety
/// Calling pair owner retains both streams, peer abort words, and terminal drain.
pub unsafe fn enqueue_resident_half(experts: &mut Exl3Tp2<'_>, rank: usize, layer: usize,
    rows: usize, route: RouteViews, stream: &Stream<'_>, abort: &mut dyn FnMut()) -> Result<()> {
    unsafe { enqueue_resident_shard(experts, RtxShard::Tp2 { rank: rank as u8 }, layer, rows, route, stream, abort) }
}

/// # Safety
/// The pair's containing terminal owner aborts and drains both ranks on
/// error, before either expert completion event, scratch or target is retired.
/// Both producer inputs and partial outputs stay live through their meet.
pub unsafe fn enqueue_resident_pair(experts: &mut [Exl3Tp2<'_>; 2], layer: usize,
    rows: usize, route: [RouteViews; 2], streams: [&Stream<'_>; 2],
    abort: &mut dyn FnMut()) -> Result<()> {
    for rank in 0..2 {
        validate_resident(&experts[rank], layer, rows, &route[rank], streams[rank],
            RtxShard::Tp2 { rank: rank as u8 })?;
    }
    for (rank, route) in route.into_iter().enumerate() {
        // SAFETY: exclusive rank-local half; caller orders the FP32 meet
        // before any latent normalization and retains the terminal owner.
        unsafe { enqueue_resident_half(&mut experts[rank], rank, layer, rows, route, streams[rank], abort)?; }
    }
    Ok(())
}

/// Prepare the same remote assignment and endpoint charged before KV sizing.
pub fn admit(view: &CheckpointView, catalog: &OfficialV41Catalog,
    fit: &cuteafd_loader_ernie55_flash::families::ernie55_flash::fit::Fit) -> Result<(SparkAdmission, PreparedSparkLink)> {
    let spark = fit.spark.as_ref().context("ERNIE fit has no Spark workers")?;
    let working = &spark.working;
    let geometry = ExpertGeometry::ERNIE55_FLASH;
    ensure!(catalog.routed_experts().geometry()? == geometry && matches!(fit.target_ranks.len(), 1 | 2)
        && !working.spark_layers.is_empty(), "ERNIE Spark target requires one or two coordinators and remote experts");
    ensure!(fit.devices.iter().all(|device| device.used_bytes() <= device.capacity_bytes),
        "ERNIE Spark placement exceeds a device budget");
    let world = crate::shared::spark_topology::world(working.spark_ranks)?;
    crate::shared::spark_topology::require_wire(world, catalog)?;
    let link = spark.link()?;
    let endpoints = link.geometry().endpoints;
    let model = ModelAdmission::for_clients(geometry, endpoints.endpoint, endpoints.rings, 1, spark.executions.clone())?;
    let admission = SparkAdmission::plan_view(view, geometry, Some(catalog), working,
        working.spark_ranks, model)?;
    let owners = fit.devices.iter().filter(|device| device.kind == cuteafd_core::memory_layout::DeviceKind::Spark)
        .enumerate().map(|(rank, device)| -> Result<_> {
            ensure!(usize::try_from(device.index)? == rank, "ERNIE Spark owner rank order");
            let bytes = |name: &str| -> Result<u64> {
                let mut items = device.items.iter().filter(|item| item.group == name);
                let item = items.next().with_context(|| format!("missing ERNIE Spark {name} owner"))?;
                ensure!(items.next().is_none(), "duplicate ERNIE Spark {name} owner");
                Ok(item.bytes)
            };
            Ok(cuteafd_core::expert_geometry::SparkWorkspaceBytes {
                device_bytes: bytes("execution owners")?, pinned_bytes: bytes("execution staging")? })
        }).collect::<Result<Vec<_>>>()?;
    Ok((admission.with_execution_owners(owners)?, link))
}

/// Select the admitted checkpoint view and layers before bootstrapping its
/// endpoint on the coordinator device. Only a complete target fit can open it.
pub fn open<'a>(library: &'a Arc<NativeLibrary>, device: i32, peers: &[SocketAddr],
    input: &cuteafd_loader_plan::plan::PlanInput, fit: &cuteafd_loader_ernie55_flash::families::ernie55_flash::fit::Fit,
) -> Result<crate::shared::memory::device::DeviceOwner<'a, SparkLink<'a>>> {
    let view = input.checkpoint().view.as_ref().context("ERNIE Spark startup requires a selected view")?;
    let (admission, geometry) = admit(view, input.expert_catalog()?, fit)?;
    ensure!(geometry.geometry().endpoints.ranks == peers.len(), "ERNIE fitted Spark world differs from peers");
    let device = Device { library, id: device };
    device.own(|| {
        admission.select(peers)?;
        bootstrap(library, peers, geometry)
    })
}

fn bootstrap<'a>(library: &'a Arc<NativeLibrary>, peers: &[SocketAddr],
    geometry: PreparedSparkLink) -> Result<SparkLink<'a>> {
    let capacity = geometry.geometry().endpoints.endpoint.capacity;
    let mut link = SparkLink::prepared(library, SparkWorld::canonical(peers.len())?,
        peers, TcpTransportConfig::default(), geometry)?;
    link.enable_terminal_ownership(Arc::clone(library))?;
    let mut shape = SparkSessionShape::for_geometry(capacity, cuteafd_core::ExpertGeometry::ERNIE55_FLASH, ExpertV2Dtype::Bf16)?;
    shape.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
    link.bootstrap(&shape)?;
    Ok(link)
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::experts::exl3::{execution::Exl3InputFormat, worker::Exl3Worker};

    #[test]
    #[ignore = "two RTX GPUs, installed real ERNIE checkpoint and matching linked TP2 expert package"]
    fn installed_pair_expert_owner_receipts_match_selected_native_storage() -> Result<()> {
        installed_pair(1, 1)
    }

    #[test]
    #[ignore = "two RTX GPUs, installed ERNIE checkpoint, all eight linked TP2 expert capacities"]
    fn installed_pair_full_expert_workspace_has_one_backing_per_rank_across_layers() -> Result<()> {
        installed_pair(4096, 2)
    }

    #[test]
    #[ignore = "two RTX GPUs, all installed target expert shards and every linked TP2 capacity"]
    fn installed_pair_all_resident_experts_match_the_published_fit() -> Result<()> {
        use cuteafd_core::memory_layout::{Category, DeviceKind};
        use cuteafd_loader::plan::testing::BudgetedPlanInput;
        use cuteafd_loader_placement::{plan::checkpoint::Checkpoint, plan::checkpoint::CoreView};
        use cuteafd_loader_plan::plan::testing::SimCluster;
        let snapshot = std::path::PathBuf::from(std::env::var("CUTEAFD_SNAPSHOT")?);
        let manifest = std::path::PathBuf::from(std::env::var("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?);
        let view = CheckpointView::select(&snapshot, CoreView::Original)?;
        let input = BudgetedPlanInput::from_checkpoint(Checkpoint::open_view(&view)?);
        let mut options = SimCluster::rtx_pro(2, 0).host_gib(256, 256).plan_options();
        let options_layout = options.layout.as_mut().context("ERNIE RTX-pair layout options")?;
        options_layout.workspace_manifest = Some(manifest.clone());
        options_layout.host_cache_bytes = Some(0);
        options_layout.decode_graphs = false;
        options_layout.native_mtp_layers = 0;
        let report = input.plan(&options)?;
        let layout = report.memory_layout.context("ERNIE published fit has no memory layout")?;
        let catalog = input.expert_catalog()?;
        let shape = catalog.routed_experts();
        let layers: Vec<_> = (shape.first_layer..shape.layers).collect();
        ensure!(report.onboard_layers == Some(layers.len()) && layers.len() == 42
            && layout.pool_tokens >= 2 << 20 && layout.devices.len() == 2,
            "ERNIE ordinary TP2 fit lost full expert residency or the original 2M pool");
        let rank_plan = |rank: usize| -> Result<ResidentExpertRank> {
            let device = &layout.devices[rank];
            ensure!(device.kind == DeviceKind::Rtx && usize::try_from(device.index)? == rank,
                "ERNIE fit rank order");
            let weights: Vec<_> = device.items.iter().filter(|item| item.category == Category::Experts).collect();
            let [weight] = weights.as_slice() else { anyhow::bail!("expected one ERNIE expert weight arena"); };
            let workspace = device.items.iter().filter_map(|item| {
                item.group.strip_prefix("target EXL3 ").map(|name| (name.to_owned(), item.bytes))
            }).collect();
            Ok(ResidentExpertRank { rank, ranks: 2, rows: 4096, layers: layers.clone(), weights: weight.bytes, workspace })
        };
        let package = cuteafd_loader_placement::placement::rtx_onboard::exl3_rank_package(catalog, Some(&manifest), 2)?;
        check_installed_pair(catalog, &package, [rank_plan(0)?, rank_plan(1)?])
    }

    fn installed_pair(rows: usize, layer_count: usize) -> Result<()> {
        use cuteafd_loader_placement::{serving_capacity::exl3_rtx_output_bytes, serving_capacity::Exl3Epilogue, serving_capacity::Exl3WorkspaceLayout};
        let snapshot = std::env::var("CUTEAFD_SNAPSHOT")?;
        let package = std::path::PathBuf::from(std::env::var("CUTEAFD_ERNIE_EXPERT_PACKAGE")?);
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(Path::new(&snapshot), cuteafd_loader_ernie55_flash::FAMILIES)?;
        let geometry = ExpertGeometry::ERNIE55_FLASH;
        let capacities = cuteafd_core::Exl3RowPolicy::for_geometry(geometry).capacities(rows)?;
        let manifests = capacities.iter().map(|capacity| -> Result<serde_json::Value> {
            let path = package.join(format!("m{capacity}/v41_exl3.json"));
            Ok(serde_json::from_slice(&std::fs::read(path)?)?)
        }).collect::<Result<Vec<_>>>()?;
        let mut workspace = Exl3WorkspaceLayout::from_manifests(&manifests, false, Exl3Epilogue::Sum)?
            .owners.into_iter().map(|owner| (owner.name, owner.bytes)).collect::<Vec<_>>();
        workspace.push(("output".into(), exl3_rtx_output_bytes(rows as u64, u64::from(geometry.hidden))?));
        let first = catalog.routed_experts().first_layer;
        let layers: Vec<_> = (first..first + layer_count).collect();
        let exl3 = catalog.exl3().context("ERNIE EXL3 catalog")?;
        let read = |rank| -> Result<ResidentExpertRank> {
            let mut weights = 0u64;
            for &layer in &layers {
                let bytes = exl3.resident_arena_bytes(cuteafd_loader_placement::V41Exl3Layer::Backbone(layer), 2, rank, false)?;
                weights = weights.checked_add(bytes).context("ERNIE loaded rank byte sum")?;
            }
            Ok(ResidentExpertRank { rank, ranks: 2, rows, layers: layers.clone(), weights,
                workspace: workspace.clone() })
        };
        check_installed_pair(&catalog, &package, [read(0)?, read(1)?])
    }

    fn check_installed_pair(catalog: &OfficialV41Catalog, package: &Path, admissions: [ResidentExpertRank; 2]) -> Result<()> {
        let rows = admissions[0].rows;
        let layers = &admissions[0].layers;
        cuteafd_core::set_expert_geometry(ExpertGeometry::ERNIE55_FLASH)
            .map_err(|_| anyhow::anyhow!("expert geometry already set"))?;
        // SAFETY: this opt-in test selects the operator's installed native library.
        let library = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let devices = [0,1].map(|id| Device { id, library: &library });
        let modules = [preload_local_modules(devices[0], package, rows, 2)?,
            preload_local_modules(devices[1], package, rows, 2)?];
        let pair = PreparedPairExperts::new(devices, catalog, [package; 2], [&admissions[0], &admissions[1]], modules)?.load()?;
        for (rank, lane) in pair.iter().enumerate() {
            eprintln!("ERNIE TP2 m{rows} rank {rank} layers {layers:?}: {} verified arena, {} verified workspace",
                lane.resident_bytes(), lane.workspace_bytes());
            let mut wrong = admissions[rank].clone();
            let (_, bytes) = wrong.workspace.iter_mut().find(|(name, _)| name == "output").unwrap();
            *bytes += 1;
            assert!(reconcile(lane, &wrong).is_err(), "unadmitted FP32 output accepted");
        }
        Ok(())
    }

    #[test]
    fn ordinary_target_worker_admits_bf16_latent_without_wire_requantization() -> Result<()> {
        let exports = [1, 16, 80, 256, 1024, 2048, 2752, 4096];
        let executions = cuteafd_loader_plan::plan::spark_executions::admit_family("ernie55_flash", &exports, Some(64), 4096, 2)?;
        let plan = cuteafd_loader_ernie55_flash::families::ernie55_flash::fit::TargetSpark {
            working: cuteafd_loader_placement::placement::SparkWorkingSet { spark_ranks: 2, prefill_lanes: 2,
                ..Default::default() }, executions: executions.clone(),
        };
        let link = plan.link()?;
        assert_eq!(link.geometry().endpoints.endpoint.capacity, executions.capacity());
        assert_eq!(link.geometry().intake.waves, usize::from(executions.prefill.buffered_units));
        assert!(link.envelope()[&cuteafd_loader_placement::placement::planner::Location::coordinator(0)] > 0);
        let endpoint = link.geometry().endpoints;
        let model = ModelAdmission::for_clients(ExpertGeometry::ERNIE55_FLASH, endpoint.endpoint,
            endpoint.rings, 1, executions)?;
        assert!(Exl3Worker::input_format(Some(&model))? == Exl3InputFormat::Bf16);
        let mut previous = model;
        previous.endpoints[0].ingress = cuteafd_core::SparkIngress::Fp8K32;
        assert!(Exl3Worker::input_format(Some(&previous))? == Exl3InputFormat::Fp8K32);
        Ok(())
    }
}
