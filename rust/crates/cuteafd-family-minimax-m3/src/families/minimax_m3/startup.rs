//! Whole-rank and FP32 split startup on shared admission, cache and expert owners.
//! The API/readiness edge is attached only after serving qualification.
use super::{admission::serve_admission::{self, Sample}, cache::RequestStreams,
    engine::{RoutedBinding, ServingPrefill}, experts::Dispatcher, layer::Kernels,
    owners::{LoadedRank, Owners}, weights::push};
use crate::shared::{experts::{fp8, rtx::{push::PushedExperts, whole::Whole, fp8moe::Fp8MoeTp2, owner_tp2::OwnerTp2}},
    inventory::{InventoryPhase, RuntimeInventory}, memory::device::{Device, Stream},
    placement::{spark_rings, SparkAdmission}, prefill_pipeline::FfnRoute,
    prefix::{budget::HostBudget, PrefixArgs}, spark_intake::SparkLink};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{expert_usage::Reader, ExpertGeometry, SparkEndpoint, SparkIngress};
use cuteafd_engine::prefix::PrefixFamily;
use cuteafd_ffi::programs::Programs;
use cuteafd_loader_minimax_m3::{families::minimax_m3::admission::Coordinator, families::minimax_m3::admission::FactsRequest, families::minimax_m3::execution::ForwardPrograms, families::minimax_m3::execution::MsaPrograms, families::minimax_m3::execution::ProducerPrograms, families::minimax_m3::weight_layout::CoordinatorWeights, families::minimax_m3::MiniMaxM3Config, placement::families::minimax_m3::AdmittedMiniMax, placement::families::minimax_m3::LocalPackage, placement::families::minimax_m3::MiniMaxInputs, placement::families::minimax_m3::RequestCapacity};
use cuteafd_loader_placement::{placement::planner::PrefillShape, placement::Onboard, placement::ResidentWeights, placement::SparkWorkingSet, plan::checkpoint::CheckpointView, plan::Checkpoint};
use cuteafd_transport::{expert::{SparkWorld, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16},
    worker_selection::ModelAdmission, ExpertV2Dtype, SparkSessionShape, TcpTransportConfig};
use std::{collections::BTreeSet, net::SocketAddr, path::Path, rc::Rc, sync::Arc};

pub struct Options<'a> {
    pub media: &'a crate::shared::vision::still::Options,
    pub kv_layout: cuteafd_ffi::minimax_m3::KvLayout,
    pub device: i32,
    pub split_device: Option<i32>,
    pub peers: &'a [SocketAddr],
    pub native_lib: &'a Path,
    pub manifest_path: &'a Path,
    pub split_wire: super::dense::PartialPrecision,
    pub attention_placement: cuteafd_loader_placement::placement::AttentionPlacement,
    pub prefill: PrefillShape,
    pub decode_rows: u32,
    pub sequences: u64,
    pub context_tokens: u64,
    pub pool_tokens: Option<u64>,
    pub onboard: Onboard,
    pub prefix: &'a PrefixArgs,
    pub decode_graphs: bool,
    pub decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets,
    pub expert_usage: bool,
    pub usage_reader: Reader,
    pub resident_weights: ResidentWeights,
    pub draft: bool,
    pub draft_kv_cache: cuteafd_core::GqaPlaneKvLayout,
}

/// The executor drops first: it terminally drains links before storage retires.
/// Readiness remains the shared scheduler's responsibility, after its selector
/// and prefix cache have been constructed and reconciled.
pub struct Loaded<'a> {
    pub media: crate::shared::vision::still::Ready,
    pub execution: ServingPrefill<'a>,
    pub owners: Owners<'a>,
    pub inputs: MiniMaxInputs,
    pub admitted: AdmittedMiniMax,
    pub admission_free: Vec<u64>,
    pub host_prefix: Option<cuteafd_hostcache::config::Config>,
    pub host_quota_bytes: u64,
    pub spark_kv_tier: Option<crate::shared::prefix::SparkKvTierSpec>,
}

fn fix_geometry() -> Result<()> {
    cuteafd_core::set_expert_geometry(ExpertGeometry::MINIMAX_M3)
        .map_err(|previous| anyhow::anyhow!("MiniMax serving needs an isolated process: expert geometry already fixed to {previous:?}"))
}

fn validate(options: &Options<'_>, cfg: &MiniMaxM3Config) -> Result<()> {
    super::require_serving_kv(options.kv_layout)?;
    let decode_cap = if options.decode_rows == 0 { 64 } else { options.decode_rows };
    super::validate_bms_decode_rows(options.kv_layout, Some(decode_cap))?;
    validate_devices(options.device, options.split_device)?;
    validate_wire(options.split_device, options.split_wire)?;
    cuteafd_core::concurrency::validate("minimax_m3", options.sequences)?;
    serve_admission::validate_prefill(options.prefill)?;
    ensure!(options.context_tokens == 0 || options.context_tokens <= cfg.max_position as u64,
        "MiniMax served context exceeds checkpoint extent");
    ensure!(options.peers.iter().copied().collect::<BTreeSet<_>>().len() == options.peers.len(),
        "MiniMax Spark endpoints must be distinct");
    validate_spark_world(options.peers.len(), cfg.moe_intermediate)?;
    ensure!(options.prefix.prefix_partial == crate::shared::prefix::Toggle::Off,
        "MiniMax serving requires exact prefix restores");
    let kv_tier = options.prefix.kv_tier.into_mode();
    if kv_tier.is_enabled() {
        ensure!(
            options.kv_layout.bms().is_none(),
            "KV_TIER={} is not supported for MiniMax BMS open-page launches; family mark-vault KV-tier wiring is not yet implemented for minimax_m3 BMS (#1521)",
            kv_tier.label()
        );
        ensure!(
            !options.draft,
            "KV_TIER={} on MiniMax requires SPECULATOR=off (dSpark drafter carries positional window marks; #1521)",
            kv_tier.label()
        );
        if kv_tier.uses_spark() {
            ensure!(
                !options.peers.is_empty(),
                "KV_TIER={} on MiniMax requires at least one Spark peer for #1519 Spark KV vaults (got 0 peers; #1521)",
                kv_tier.label()
            );
        }
        if kv_tier.uses_host_ddr5() {
            ensure!(
                options.prefix.host_cache_bytes.enabled(),
                "KV_TIER={} on MiniMax requires a positive HOST_CACHE_BYTES allowance (got 0; #1521)",
                kv_tier.label()
            );
        }
    }
    Ok(())
}

fn validate_devices(device: i32, peer: Option<i32>) -> Result<()> {
    ensure!(device >= 0 && peer.is_none_or(|peer| peer >= 0 && peer != device),
        "MiniMax serving requires one device or two distinct nonnegative devices");
    Ok(())
}

fn validate_wire(peer: Option<i32>, wire: super::dense::PartialPrecision) -> Result<()> {
    ensure!(peer.is_none() || wire == super::dense::PartialPrecision::F32,
        "MiniMax split serving requires qualified FP32 partials; BF16 is golden-only");
    Ok(())
}

/// Do not replace the planner's minimum with a private four-Spark golden pin.
/// Every installed native recipe in N_min..N_max uses the same startup path.
fn validate_spark_world(world: usize, intermediate: usize) -> Result<()> {
    ensure!(world <= cuteafd_core::MAX_SPARK_WORLD, "MiniMax Spark world exceeds eight ranks");
    if world > 0 {
        cuteafd_loader_placement::plan::experts_core::spark_recipe("minimax:nvfp4a4", intermediate, world)
            .context("MiniMax serving Spark count has no native NVFP4 package recipe")?;
    }
    Ok(())
}

pub(super) fn program_names(cfg: &MiniMaxM3Config, target: &CoordinatorWeights,
    manifest: &serde_json::Value, capacity: RequestCapacity, context: u32, heads: bool,
    kv_layout: cuteafd_ffi::minimax_m3::KvLayout) -> Result<BTreeSet<String>> {
    let (_, msa) = MsaPrograms::resolve_with_layout(cfg, manifest, capacity.decode.rows, capacity.prefill.rows, context, heads, kv_layout)?;
    let (_, producers) = if heads { ProducerPrograms::resolve_heads(manifest, capacity.execution_rows())? }
        else if target.layers.len() < cfg.layers { ProducerPrograms::resolve_split(manifest, capacity.execution_rows())? }
        else { ProducerPrograms::resolve(manifest, capacity.execution_rows())? };
    let (_, forward) = ForwardPrograms::resolve_with_layout(manifest, capacity.execution_rows(), heads, kv_layout)?;
    let dense = target.resolve_dense_programs(manifest, capacity.execution_rows())?;
    Ok(msa.iter().chain(&producers).chain(&forward).chain(&dense)
        .map(|program| program.name.clone())
        .chain(std::iter::once("minimax_index_cache_gather".to_owned())).collect())
}

pub fn load<'a>(library: &'a Arc<cuteafd_ffi::NativeLibrary>, programs: &'a Programs<'a>,
    view: &CheckpointView, checkpoint: &Checkpoint, cfg: &MiniMaxM3Config,
    options: Options<'_>) -> Result<Loaded<'a>> {
    validate(&options, cfg)?;
    cfg.release_geometry()?;
    fix_geometry()?;
    ensure!(checkpoint.snapshot == view.snapshot(), "MiniMax startup checkpoint view differs");
    let manifest = Arc::new(serde_json::from_slice(&std::fs::read(options.manifest_path)?)?);
    let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(view, cuteafd_loader_minimax_m3::FAMILIES)?;
    let physical = std::iter::once(options.device).chain(options.split_device).collect::<Vec<_>>();
    let gpus = physical.len();
    if let Some(peer) = options.split_device {
        ensure!(crate::shared::peer_split::probed_device(library, options.device, Some(peer))? == Some(peer),
            "MiniMax split serving requires bidirectional peer access");
    }
    let heads = gpus == 2 && options.attention_placement == cuteafd_loader_placement::placement::AttentionPlacement::Heads;
    let owners = cuteafd_loader_minimax_m3::placement::families::minimax_m3::layer_owners(cfg.layers, gpus);
    let targets = if heads {
        cuteafd_loader_minimax_m3::families::minimax_m3::weight_layout::HeadsWeights::plan(checkpoint, cfg,
            cuteafd_loader_placement::placement::planner::EmbeddingHome::Device(0))?
            .into_iter().map(|rank| rank.target).collect::<Vec<_>>()
    } else if gpus == 2 {
        cuteafd_loader_minimax_m3::families::minimax_m3::weight_layout::SplitFfnWeights::plan(checkpoint, cfg,
            &owners.iter().map(|&gpu| usize::from(gpu)).collect::<Vec<_>>(),
            cuteafd_loader_placement::placement::planner::EmbeddingHome::Device(0))?
            .into_iter().map(|rank| rank.target).collect::<Vec<_>>()
    } else { CoordinatorWeights::plan(checkpoint, cfg, 1, &vec![0; cfg.layers])? };
    let decode_cap = if options.decode_rows == 0 { 64 } else { options.decode_rows };
    let queries = if options.draft {
        let draft = cuteafd_loader_plan::formats::block_dspark::BlockDsparkConfig::read(&checkpoint.snapshot.join("dspark"))?;
        options.sequences.checked_mul((draft.block + 1) as u64).context("MiniMax query rows overflow")?.min(u64::from(decode_cap))
    } else if decode_cap > 64 { options.sequences.max(u64::from(decode_cap)) }
    else { options.sequences };
    let capacity = RequestCapacity::with_queries(options.sequences, options.prefill.rows, queries)?;
    let context = if options.context_tokens == 0 { cfg.max_position as u64 } else { options.context_tokens };
    // A BMS layout fails closed here, before any program loads or allocation, unless the
    // manifest exports its writer, readers and seal.
    super::bms::require_kernels(options.kv_layout, heads, capacity.decode.rows, |name| programs.contains(name))?;
    let mut names = targets.iter().map(|target| program_names(cfg, target, &manifest, capacity, u32::try_from(context)?, heads, options.kv_layout))
        .collect::<Result<Vec<_>>>()?.into_iter().flatten().collect::<BTreeSet<_>>();
    // The exact NVFP4 wire quantizer is loaded wherever the manifest carries
    // it; admission below decides from the checkpoint headers whether it runs.
    let wire_program = manifest["programs"].as_array().is_some_and(|programs| programs.iter()
        .any(|entry| entry["name"] == cuteafd_ffi::minimax_m3::wire::NAME));
    if wire_program && !options.peers.is_empty() { names.insert(cuteafd_ffi::minimax_m3::wire::NAME.to_owned()); }
    let devices = physical.iter().map(|&id| Device { library, id }).collect::<Vec<_>>();
    let device = devices[0];
    let package = fp8::package_directory(options.native_lib, gpus,
        catalog.fp8().context("MiniMax requires native NVFP4 experts")?.format());
    let routed = cfg.moe.iter().enumerate().filter_map(|(layer, moe)| moe.then_some(layer)).collect::<Vec<_>>();
    let may_onboard = options.onboard.layers(routed.len()) != Some(0);
    let local = cuteafd_loader_minimax_m3::families::minimax_m3::admission::local_package(
        &catalog, options.manifest_path, capacity, gpus);
    let mut native = Vec::new();
    let mut expert_modules = Vec::new();
    let runtime = RuntimeInventory::measure(library, &physical, InventoryPhase::PreWeight, |id| {
        let gpu = physical.iter().position(|&device| device == id).context("MiniMax sampled rank missing")?;
        let device = devices[gpu];
        programs.load_matching(|name| names.contains(name))?;
        native.push(Kernels::bind_role(device, programs, &manifest, cfg, &targets[gpu],
            capacity.decode.rows, capacity.execution_rows(), u32::try_from(context)?, gpus == 2, heads, options.kv_layout)?);
        if gpus == 2 { library.peer_exchange_initialize()?; library.peer_abort_initialize()?; }
        if may_onboard && matches!(local, LocalPackage::Installed { .. }) {
            expert_modules.push(fp8::Fp8Modules::load(&package, None, &cuteafd_loader_plan::plan::fp8_prefill::Policy::from_env().map_err(anyhow::Error::msg)?)?);
        }
        if !options.peers.is_empty() {
            library.v41_compact_reducer()?.require_plane_reduction(options.peers.len() as u32)?;
        }
        Ok(())
    })?;
    let policy = cuteafd_core::memory_policy::MemoryPolicy::current();
    let samples = runtime.gpus.iter().map(|sample| Sample { total: sample.total_bytes,
        cap: policy.gpu_cap_bytes(sample.total_bytes), free: sample.free_bytes, pending_code: 0 }).collect::<Vec<_>>();
    let usage_enabled = options.usage_reader.configure(options.expert_usage, false).map_err(anyhow::Error::msg)?;
    let kv_tier_mode = options.prefix.kv_tier.into_mode();
    let host = cuteafd_loader_io::formats::mapped_preload::host_memory_before_process()?;
    let host_cache_bytes = if kv_tier_mode == crate::shared::kv_paging::KvTierMode::Spark {
        Some(0)
    } else {
        match options.prefix.host_cache_bytes {
            HostBudget::Auto => None, HostBudget::Bytes(bytes) => Some(bytes),
        }
    };
    let gathered_checkpoint = if options.media.vision != cuteafd_loader_plan::plan::MediaMode::Off {
        Some(Checkpoint::open_view_for_role(view, "MiniMax target and still tower", |name|
            checkpoint.has_header(name) || cuteafd_loader_io::media::vision_contracts::minimax::VisionContract::is_tensor(name))?)
    }else{None};
    let replies = cuteafd_core::spark_reply::requested();
    fp8::validate_reply_formats(catalog.fp8().context("MiniMax expert catalog")?.format(), replies)?;
    let (inputs, admitted) = serve_admission::prepare_with_dmabuf_kv(FactsRequest { kv_layout: options.kv_layout, target_pool_tokens: None,
        vision: options.media.vision, vision_replicas: options.media.vision_replicas,
        media_cache_bytes: options.media.media_cache_bytes,
        spark_rank_bytes: cuteafd_loader_placement::serving_capacity::spark_memory::runtime_bytes(&options.peers.iter().map(ToString::to_string).collect::<Vec<_>>())?,
        checkpoint: gathered_checkpoint.as_ref().unwrap_or(checkpoint), cfg,
        catalog: &catalog, manifest_path: options.manifest_path, manifest: Arc::clone(&manifest),
        coordinator: Coordinator::Measured { samples: vec![], loaded_code: vec![] },
        attention: Some(options.attention_placement), split_wire: Some(options.split_wire), physical_devices: &physical,
        spark_ranks: options.peers.len(), spark_bytes: cuteafd_loader_placement::serving_capacity::spark_memory::runtime_bytes(&options.peers.iter().map(ToString::to_string).collect::<Vec<_>>())?.into_iter().max().unwrap_or(0),
        prefill: options.prefill, decode_rows: decode_cap, context_tokens: options.context_tokens, pool_tokens: options.pool_tokens,
        sequences: options.sequences, host, host_cache_bytes,
        prefix_entries: options.prefix.prefix_cache_entries as u64,
        prefix_mark_budget: options.prefix.prefix_cache_mark_mib as u64 * (1 << 20),
        drafter: if options.draft { Some(cuteafd_loader_plan::formats::block_dspark::NativeDsparkLayout::new_with_decode_rows(
            &checkpoint.snapshot.join("dspark"),options.sequences as usize,options.prefill.rows as usize,
            options.prefill.waves as usize,library.sm_count()? as usize,options.prefix.prefix_cache_entries,
            options.prefix.prefix_cache_mark_mib as u64 * (1 << 20),
            cuteafd_loader_minimax_m3::families::minimax_m3::admission::host_tier_active(
                cfg, options.kv_layout,
                options.attention_placement == cuteafd_loader_placement::placement::AttentionPlacement::Heads,
                physical.len(), host_cache_bytes, options.prefix.prefix_cache_entries as u64, host.0,
            ),
            decode_cap as usize, options.draft_kv_cache)?) } else { None }, replies,
        head: crate::shared::target_head::TargetHead::configured().blas_head(true),
        decode_graphs: options.decode_graphs, expert_usage: usage_enabled, resident_weight_limit: options.resident_weights }, &samples, options.onboard, kv_tier_mode.uses_spark())?;
    if kv_tier_mode.uses_host_ddr5() {
        ensure!(
            inputs.host_prefix.quota_bytes > 0,
            "MiniMax KV_TIER={} requires a positive admitted HOST_CACHE_BYTES quota (resolved to 0 B)",
            kv_tier_mode.label()
        );
    }
    let spark_kv_tier = if kv_tier_mode.uses_spark() {
        let components = inputs
            .spark_kv_components()
            .map_err(|e| anyhow::anyhow!("MiniMax Spark KV-tier component layout failed: {e}"))?;
        let spark_kv_plan = cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
            &admitted.solved,
            options.peers.len(),
            cuteafd_loader_minimax_m3::placement::families::minimax_m3::PAGE_ROWS as u16,
            &components,
            None,
        )?;
        Some(crate::shared::prefix::SparkKvTierSpec {
            library: Arc::clone(library),
            peers: options.peers.to_vec(),
            per_rank_arena_bytes: usize::try_from(spark_kv_plan.per_rank_arena_bytes)?,
            gpu_ids: physical.clone(),
            shared_ctx: None,
            timeout: std::time::Duration::from_secs(30),
        })
    } else {
        None
    };
    cuteafd_bench::context::ResolvedSettings::placement(&admitted.placement).publish();
    cuteafd_bench::context::set_resolved("max-context-tokens", &admitted.solved.served_context().to_string());
    publish_deployment(options.device, options.split_device, options.peers);
    let config = TcpTransportConfig::default();
    let ingress = inputs.spark_ingress.ingress;
    ensure!(matches!(ingress, SparkIngress::Bf16 | SparkIngress::Nvfp4), "MiniMax Spark ingress {ingress:?}");
    let endpoint = SparkEndpoint { ring_depth: None, capacity: capacity.prefill.rows,
        ingress, partial_reply_bytes: None };
    let working = SparkWorkingSet { rtx_layers: inputs.routed[..admitted.onboard].to_vec(),
        spark_layers: inputs.routed[admitted.onboard..].to_vec(),
        spark_ranks: options.peers.len(), prefill_lanes: 1 };
    let spark = if options.peers.is_empty() { None } else {
        let model = ModelAdmission::for_clients(ExpertGeometry::MINIMAX_M3, endpoint,
            spark_rings(config.max_frame_bytes)?, 1,
            cuteafd_loader_minimax_m3::placement::families::minimax_m3::spark_executions_for_rows(options.prefill,
                inputs.drafter.as_ref().map(|draft| u32::try_from(draft.native.verify_rows))
                    .transpose()?.unwrap_or(cuteafd_loader_minimax_m3::placement::families::minimax_m3::spark_verify_rows(options.sequences,0)?))?)?;
        Some(SparkAdmission::plan_view(view, ExpertGeometry::MINIMAX_M3, Some(&catalog),
            &working, options.peers.len(), model)?)
    };
    let placement = inputs.vision.as_ref().and_then(|vision|vision.admitted(&admitted.solved));
    let cache_bytes = inputs.vision.as_ref().map_or(0,|vision|vision.media_cache);
    let mut media = crate::shared::vision::still::Ready::load(options.media, &checkpoint.snapshot,
        options.native_lib, library, &physical, placement, cuteafd_loader_io::media::ImageFamily::MiniMax, cache_bytes)?;
    let (pending, membership) = push::prepare_serving(view, &catalog, checkpoint, &devices, &inputs, &admitted)?;
    let pending=pending.with_media(view.snapshot(),std::mem::take(&mut media.push))?;
    let spark = spark.map(|spark| spark.start_with(options.peers, membership)).transpose()?;
    let push::ServingWeights { targets, embedding, mut expert_sets } = pending.finish(&catalog, spark)?;
    let loaded = targets.into_iter().zip(&devices).map(|(weights, &device)| {
        let stream = Rc::new(Stream::new(device)?);
        Ok(LoadedRank { weights, streams: RequestStreams { decode: Rc::clone(&stream),
            prefill: (0..options.prefill.waves).map(|_| Rc::clone(&stream)).collect() } })
    }).collect::<Result<Vec<_>>>()?;
    let owners = Owners::with_usage_reader(&inputs, &admitted, programs, loaded, embedding,
        options.usage_reader.clone())?;
    let mut dispatchers = Vec::new();
    let mut bindings = vec![None; cfg.layers];
    if admitted.onboard > 0 {
        ensure!(expert_sets.len() == 1, "MiniMax selected expert set missing");
        let set = expert_sets.pop().context("MiniMax expert set missing")?;
        ensure!(set.ranks.len() == gpus && set.backings == admitted.expert_backings,
            "MiniMax local expert set differs from admitted rank backings");
        let pushed = set.ranks.into_iter().map(|rank| match rank {
            PushedExperts::Fp8(layers) => Ok(layers),
            _ => anyhow::bail!("MiniMax expert set is not native NVFP4"),
        }).collect::<Result<Vec<_>>>()?;
        let LocalPackage::Installed { scratch, output } = inputs.local else {
            anyhow::bail!("MiniMax admitted local experts without installed workspace");
        };
        let budgets = admitted.expert_backings.iter().map(|backing| backing.arena.bytes()
            .checked_add(usize::try_from(scratch)?).and_then(|bytes| bytes.checked_add(usize::try_from(output).ok()?))
            .context("MiniMax expert owner budget overflow")).collect::<Result<Vec<_>>>()?;
        for &layer in &working.rtx_layers {
            bindings[layer] = Some(RoutedBinding { dispatcher: dispatchers.len(), route: FfnRoute::Local });
        }
        if gpus == 1 {
            let layers = pushed.into_iter().next().context("MiniMax whole pushed rank missing")?;
            let experts = Whole::from_pushed(device, catalog.fp8().context("MiniMax native experts")?,
                &package, working.rtx_layers.clone(), capacity.execution_rows() as usize, budgets[0], layers)?;
            dispatchers.push(Dispatcher::whole(Box::new(experts))?);
        } else {
            let pair = [devices[0], devices[1]];
            let pushed = pushed.try_into().map_err(|_| anyhow::anyhow!("MiniMax pushed TP2 rank count"))?;
            let experts = Fp8MoeTp2::pushed_pair(pair, catalog.fp8().context("MiniMax native experts")?,
                &package, working.rtx_layers.clone(), capacity.execution_rows() as usize,
                [budgets[0], budgets[1]], pushed)?;
            let endpoints = [0, 1].map(|gpu| crate::shared::peer_split::RankDevice {
                device: devices[gpu].id, stream: owners.storage.ranks[gpu].decode.borrow().stream.raw });
            let [left, right] = experts;
            let executor = OwnerTp2::new(library, endpoints, [Box::new(left), Box::new(right)], cfg.hidden,
                cfg.topk, capacity.execution_rows() as usize, capacity.decode.rows as usize, false, "minimax")?;
            dispatchers.push(Dispatcher::tp2(0, executor)?);
        }
    } else { ensure!(expert_sets.is_empty(), "MiniMax received unselected expert sets"); }
    if !working.spark_layers.is_empty() {
        let layout = inputs.links.first().context("MiniMax admitted Spark link missing")?.clone();
        let mut link = device.run(|| SparkLink::prepared(library, SparkWorld::canonical(options.peers.len())?,
            options.peers, config, layout))?;
        link.enable_terminal_ownership(Arc::clone(library))?;
        let nvfp4 = ingress == SparkIngress::Nvfp4;
        let mut shape = SparkSessionShape::new(capacity.prefill.rows, 6144, 4,
            if nvfp4 { ExpertV2Dtype::Nvfp4E2m1E4m3K16Amax } else { ExpertV2Dtype::Bf16 })?;
        shape.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
        device.run(|| link.bootstrap(&shape))?;
        for &layer in &working.spark_layers {
            bindings[layer] = Some(RoutedBinding { dispatcher: dispatchers.len(), route: FfnRoute::Spark });
        }
        let wire = nvfp4.then(|| device.run(|| {
            let quantizer = cuteafd_ffi::minimax_m3::wire::WireQuantizer::bind(programs)?;
            ensure!(quantizer.layout.rows >= capacity.prefill.rows, "MiniMax NVFP4 wire quantizer capacity {} below unit {}",
                quantizer.layout.rows, capacity.prefill.rows);
            Ok(super::experts::Nvfp4Wire::new(quantizer, inputs.spark_ingress.scales.clone()))
        })).transpose()?;
        tracing::info!(ingress = ?ingress, row_bytes = ingress.request_row_bytes(6144), "MiniMax Spark expert ingress");
        dispatchers.push(Dispatcher::spark(link, wire)?);
    }
    let execution = ServingPrefill::new(cfg, dispatchers, bindings, 1)?;
    // Resolve the bucket switch before any bank captures (`live_rows::resolve`).
    owners.configure_buckets(options.decode_graph_buckets, options.decode_graphs)?;
    let prewarm = crate::shared::memory::load_timing::Split::start();
    if inputs.graph_reserve.iter().any(|&bytes| bytes > 0) { owners.prewarm(cfg)?; }
    prewarm.log("MiniMax graph prewarm");
    let quota = inputs.host_prefix.quota_bytes;
    let host_prefix = (quota > 0).then(|| options.prefix.host_config_for(owners.storage.prefix.layout(),
        admitted.solved.served_context() as usize, quota)).transpose()?;
    // These module pins cover the measured baseline until final owner binding.
    drop(expert_modules);
    drop(native);
    crate::shared::memory_report::release_load_staging(library)?;
    publish_provenance(options.native_lib, options.manifest_path, &runtime, &admitted,
        options.peers.len(), options.sequences, options.decode_graphs)?;
    Ok(Loaded { media, execution, owners, inputs, admitted,
        admission_free: samples.iter().map(|sample| sample.free).collect(), host_prefix,
        host_quota_bytes: quota, spark_kv_tier })
}

fn publish_deployment(device: i32, peer: Option<i32>, peers: &[SocketAddr]) {
    // Hardware reporting reads the admitted endpoint order, not launch inventory
    // or a hidden command's absent public-family argument capture.
    cuteafd_bench::context::ResolvedSettings::default()
        .value("peers", peers.iter().map(ToString::to_string).collect::<Vec<_>>().join(","))
        .value("device", device).value("split-device", peer.map_or_else(|| "none".to_owned(), |id| id.to_string())).publish();
}

fn publish_provenance(native_lib: &Path, manifest: &Path, runtime: &RuntimeInventory,
    admitted: &AdmittedMiniMax, spark_world: usize, sequences: u64, decode_graphs: bool) -> Result<()> {
    use sha2::{Digest, Sha256};
    let hash = |path: &Path| -> Result<String> {
        let mut file = std::fs::File::open(path)?;
        let mut digest = Sha256::new();
        std::io::copy(&mut file, &mut digest)?;
        Ok(format!("{:x}", digest.finalize()))
    };
    cuteafd_ffi::memory_ledger::fault::set_inputs(serde_json::json!({
        "memory_reconciliation_provenance": {
            "schema_version": 1, "family": "minimax_m3",
            "source_commit": cuteafd_core::build_identity().commit(),
            "source_dirty": cuteafd_core::build_identity().dirty(), "toolchain": crate::shared::BUILD_TOOLCHAIN,
            "native_sha256": hash(native_lib)?, "programs_sha256": hash(manifest)?,
            "layout": format!("{} RTX/{spark_world} Sparks; {}; context/{}; slots/{}",
                runtime.gpus.len(), if runtime.gpus.len() == 2 { "split-fp32" } else { "whole" },
                admitted.solved.served_context(), sequences),
            "devices": runtime.gpus, "spark_world": spark_world,
            "onboard_layers": admitted.onboard, "decode_graphs": decode_graphs,
            "graph_basis": "uncalibrated MiniMax byte fallback"
        }
    }));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admitted_peer_order_reaches_benchmark_hardware_metadata() -> Result<()> {
        let peers = ["192.0.2.3:19441".parse()?, "192.0.2.1:19441".parse()?, "192.0.2.2:19441".parse()?];
        let (_, settings) = cuteafd_bench::context::capture_resolved(|| publish_deployment(1, None, &peers));
        let mut context = cuteafd_bench::context::ServerContext::default();
        settings.apply(&mut context);
        let hardware = cuteafd_bench::server::hardware(&context.settings);
        assert_eq!(hardware.sparks.len(), peers.len());
        for (rank, spark) in hardware.sparks.iter().enumerate() {
            assert_eq!(spark.rank as usize, rank);
            assert_eq!(spark.address, peers[rank].ip().to_string());
        }
        assert!(context.settings.iter().any(|setting| setting.name == "device"
            && setting.value.as_deref() == Some("1") && setting.source == "resolved"));
        Ok(())
    }

    #[test]
    fn split_device_inventory_is_distinct_and_never_synthesizes_a_peer() -> Result<()> {
        validate_devices(1, None)?;
        validate_devices(1, Some(0))?;
        validate_wire(None, super::super::dense::PartialPrecision::Bf16)?;
        validate_wire(Some(0), super::super::dense::PartialPrecision::F32)?;
        assert!(validate_wire(Some(0), super::super::dense::PartialPrecision::Bf16).is_err());
        for (device, peer) in [(-1, None), (0, Some(0)), (0, Some(-1))] {
            assert!(validate_devices(device, peer).is_err());
        }
        let source = include_str!("startup.rs").split_once("pub fn load<'a>").unwrap().1
            .split_once("#[cfg(test)]").unwrap().0;
        assert!(source.contains("SplitFfnWeights::plan("));
        assert!(source.contains("Fp8MoeTp2::pushed_pair("));
        assert!(source.contains("OwnerTp2::new("));
        assert!(source.contains("physical_devices: &physical"));
        Ok(())
    }

    #[test]
    fn process_geometry_refuses_a_conflicting_family_without_replacement() -> Result<()> {
        const CHILD: &str = "CUTEAFD_MINIMAX_GEOMETRY_CHILD";
        if let Ok(order) = std::env::var(CHILD) {
            if order == "prior" {
                cuteafd_core::set_expert_geometry(ExpertGeometry::KIMI_K3).unwrap();
                let error = fix_geometry().unwrap_err();
                assert!(error.to_string().contains("isolated process: expert geometry already fixed"));
                assert_eq!(cuteafd_core::expert_geometry(), ExpertGeometry::KIMI_K3);
            } else {
                fix_geometry()?;
                assert_eq!(cuteafd_core::set_expert_geometry(ExpertGeometry::KIMI_K3), Err(ExpertGeometry::MINIMAX_M3));
                assert_eq!(cuteafd_core::expert_geometry(), ExpertGeometry::MINIMAX_M3);
            }
            return Ok(());
        }
        for order in ["prior", "after"] {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "families::minimax_m3::startup::tests::process_geometry_refuses_a_conflicting_family_without_replacement", "--nocapture"])
                .env(CHILD, order).output()?;
            ensure!(output.status.success(), "MiniMax isolated geometry child failed: {order}; child status={}\nstdout:\n{}\nstderr:\n{}", output.status, String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        }
        let source = include_str!("startup.rs");
        let constructor = source.split("pub fn load<'a>").nth(1).unwrap().split("#[cfg(test)]").next().unwrap();
        assert_eq!(constructor.matches("fix_geometry()?").count(), 1);
        assert!(constructor.find("fix_geometry()?").unwrap() < constructor.find("fp8::package_directory(").unwrap());
        Ok(())
    }

    #[test]
    fn native_spark_range_is_not_the_golden_four_rank_pin() -> Result<()> {
        validate_spark_world(0, 3072)?;
        for world in 2..=8 { validate_spark_world(world, 3072)?; }
        for world in [1, 9] {
            let error = validate_spark_world(world, 3072).unwrap_err();
            assert!(error.to_string().contains(if world == 1 { "native NVFP4 package recipe" } else { "eight ranks" }));
        }
        Ok(())
    }

    #[test]
    fn constructor_orders_admission_before_push_and_releases_staging() {
        let source = include_str!("startup.rs");
        let constructor = source.split("pub fn load<'a>").nth(1).unwrap().split("#[cfg(test)]").next().unwrap();
        let admission = constructor.find("serve_admission::prepare_with_dmabuf_kv(").unwrap();
        let push = constructor.find("push::prepare_serving(").unwrap();
        let owners = constructor.find("Owners::with_usage_reader(").unwrap();
        let release = constructor.find("release_load_staging(library)?").unwrap();
        assert!(admission < push && push < owners && owners < release);
        assert!(!constructor.contains("ready()"));
    }
}
