//! Native startup facts on the same shared solver as `cuteafd plan`.
//! Weight delivery stays unpublished until its admitted push transaction lands.
use super::layers::Kernels;
use crate::shared::{inventory::{InventoryPhase, RuntimeInventory}, prefix::{budget::HostBudget, PrefixArgs}};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::{chat::inkling2::InklingEncoding, ModelEncoding};
use cuteafd_ffi::{programs::Programs, NativeLibrary};
use cuteafd_loader_inkling2::{families::inkling2::admission::gather_with_weights, families::inkling2::admission::Coordinator, families::inkling2::admission::FactsRequest, families::inkling2::admission::SelectedWeights, families::inkling2::Inkling2Config, placement::families::inkling2, placement::families::inkling2::AdmittedInkling, placement::families::inkling2::InklingInputs};
use cuteafd_loader_placement::{placement::planner::PrefillShape, placement::AttentionPlacement, placement::Onboard, placement::ResidentWeights, plan::Checkpoint};
use std::{net::SocketAddr, path::Path, sync::Arc};

#[derive(Clone, Copy)]
pub struct Options<'a> {
    pub(super) bms_oracle: Option<super::golden::BmsOracle>,
    pub device: i32,
    pub split_device: Option<i32>,
    pub peers: &'a [SocketAddr],
    pub manifest: &'a Path,
    pub native_lib: &'a Path,
    pub prefill: PrefillShape,
    pub decode_rows: u32,
    pub sequences: u64,
    pub context_tokens: u64,
    pub pool_tokens: Option<u64>,
    pub kv_format: cuteafd_core::GqaRowServingLayout,
    pub swa_format: cuteafd_core::GqaRowServingLayout,
    pub drafter:Option<cuteafd_core::GqaPlaneKvLayout>,
    pub onboard: Onboard,
    pub prefix: &'a PrefixArgs,
    pub resident_weights: ResidentWeights,
    pub expert_usage: bool,
    pub vision: &'a crate::shared::vision::still::Options,
    /// `--decode-graphs` (default on): off charges no graph reserve and never captures.
    pub decode_graphs: bool,
    /// `--decode-graph-buckets` (#650): `on` binds the `*_live` twins before any module
    /// loads and keys decode sections on zero-waste buckets, failing closed when it cannot;
    /// a qualified `auto` ([`super::live::QUALIFIED`]) does the same but keeps exact rows instead.
    pub decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets,
}

/// Prepared owner facts, not readiness. No target/cache/transport allocation
/// escapes this edge, and no measured sample is taken after loading weights.
pub struct Prepared<'a> {
    pub kernels: Vec<Kernels<'a>>,
    pub encoding: ModelEncoding,
    pub eos: Vec<u32>,
    pub inputs: InklingInputs,
    pub admitted: AdmittedInkling,
    pub runtime: RuntimeInventory,
    /// Expert code belongs to the sampled baseline until its runtime binds.
    pub module_pins: Vec<cuteafd_ffi::fp8_moe::Fp8MoeModule>,
    pub exl3_modules: Vec<crate::shared::experts::exl3::execution::Exl3Modules<'a>>,
    /// Whether this launch bound the `*_live` twins (#650); the placed execution resolves it again.
    pub bucketed: bool,
}

fn validate(options: &Options<'_>, cfg: &Inkling2Config) -> Result<()> {
    cuteafd_core::require_p3d_row_serving("inkling2", options.kv_format, Some(options.swa_format))?;
    ensure!(options.device >= 0 && (2..=8).contains(&options.peers.len()),
        "Inkling distributed startup requires 2..8 Spark endpoints");
    ensure!(options.peers.iter().collect::<std::collections::BTreeSet<_>>().len() == options.peers.len(),
        "Inkling Spark endpoints must be distinct");
    cuteafd_core::concurrency::validate("inkling2", options.sequences)?;
    let ring = cuteafd_loader_inkling2::families::inkling2::execution::SequenceLayout::new(cfg, true, 1)?.ring_rows;
    cuteafd_loader_inkling2::families::inkling2::verify::verify_ring(cfg.window, ring, inkling2::DECODE_ROWS as usize)?;
    ensure!(options.context_tokens == 0 || options.context_tokens <= cfg.max_position as u64,
        "Inkling context exceeds checkpoint");
    ensure!(options.prefill.rows > 0 && options.prefill.rows <= 4096 && options.prefill.rows % 64 == 0
        && (1..=3).contains(&options.prefill.waves), "Inkling prefill differs from shared export/wave capacity");
    ensure!((1..=inkling2::MAX_DECODE_ROWS).contains(&options.decode_rows),
        "Inkling decode_rows {} exceeds supported 1..={}", options.decode_rows, inkling2::MAX_DECODE_ROWS);
    ensure!(options.prefix.prefix_partial == crate::shared::prefix::Toggle::Off,
        "Inkling requires exact captured SWA/convolution frontiers");
    Ok(())
}

pub fn prepare<'a>(library: &'a NativeLibrary, programs: &'a Programs<'a>, checkpoint: &Checkpoint,
    cfg: &Inkling2Config, options: Options<'_>) -> Result<Prepared<'a>> {
    Ok(prepare_target(library,programs,checkpoint,cfg,options,None)?.0)
}

/// Opt-in eager golden preparation, never reached by the serving launcher.
/// Retains native module handles and exact solve through request-owner bind.
pub struct PreparedBms<'a> {
    prepared:Prepared<'a>,
    programs:&'a Programs<'a>,
    owners_started:bool,
    solved:cuteafd_loader_inkling2::families::inkling2::bms_plan::SolvedSmall,
}
impl<'a> PreparedBms<'a> {
    pub fn request_owners(&mut self,streams:&[std::rc::Rc<crate::shared::memory::device::Stream<'a>>])
        ->Result<(super::owners::RequestOwners<'a>, Option<super::owners::RequestOwners<'a>>)> {
        ensure!(!self.owners_started,"Inkling BMS request owners already started");
        let programs=self.programs;
        ensure!(streams.iter().all(|s| std::ptr::eq(s.device.library, programs.library())),
            "Inkling BMS stream belongs to a different native library");
        let sampled = self.prepared.runtime.gpus.iter().map(|g| g.device).collect::<Vec<_>>();
        let physical = streams.iter().map(|s| s.device.id).collect::<Vec<_>>();
        let (lead, peer) = self.solved.request_ranks(&sampled, &physical)?;
        // Preflight every linked rank and solved owner before allocating any.
        for rank in 0..streams.len() {super::owners::RequestOwners::validate_bms(programs,&self.solved,rank)?;}
        self.owners_started=true;
        let bind = |rank: usize| super::owners::RequestOwners::rank_bms(
            programs, streams[rank].clone(), &self.solved, rank);
        Ok((bind(lead)?, peer.map(bind).transpose()?))
    }
}
fn prepare_bms_candidate<'a>(library:&'a NativeLibrary,programs:&'a Programs<'a>,checkpoint:&Checkpoint,
    cfg:&Inkling2Config,options:Options<'_>)->Result<PreparedBms<'a>> {
    let revision=cuteafd_loader_inkling2::families::inkling2::bms_plan::pinned_revision()?;
    let (prepared,solved)=prepare_target(library,programs,checkpoint,cfg,options,Some(&revision))?;
    Ok(PreparedBms {prepared,programs,owners_started:false,solved:solved.context("private BMS solve absent")?})
}
fn prepare_target<'a>(library:&'a NativeLibrary,programs:&'a Programs<'a>,checkpoint:&Checkpoint,
    cfg:&Inkling2Config,options:Options<'_>,bms_revision:Option<&str>)
    ->Result<(Prepared<'a>,Option<cuteafd_loader_inkling2::families::inkling2::bms_plan::SolvedSmall>)> {
    use cuteafd_loader_inkling2::{families::inkling2::bms_admission::CandidateAdmission, families::inkling2::bms_plan};
    let bms_layout=bms_revision.map(|_|bms_plan::guard(options.kv_format,options.decode_graphs,
        options.drafter,options.vision.vision)).transpose()?;
    if let Some(layout)=bms_layout {
        ensure!(std::ptr::eq(library,programs.library()),"Inkling BMS library/program role mismatch");
        validate(&Options{kv_format:bms_plan::base_format(layout)?,..options},cfg)?;
    } else {validate(&options,cfg)?;}
    cfg.release_geometry()?;
    // Checkpoint-native chat resolution happens before CUDA or target loading.
    let encoding = ModelEncoding::Inkling(Arc::new(InklingEncoding::from_snapshot(&checkpoint.snapshot)?));
    let eos = encoding.eos_token_ids();
    ensure!(eos == [200006], "Inkling checkpoint EOS differs from its native sampling-end marker");
    cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::INKLING2)
        .map_err(|geometry| anyhow::anyhow!("Inkling requires isolated process geometry, found {geometry:?}"))?;
    let catalog = match &checkpoint.view {
        Some(view) => cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(view, cuteafd_loader_inkling2::FAMILIES)?,
        None => cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(&checkpoint.snapshot, cuteafd_loader_inkling2::FAMILIES)?,
    };
    let manifest = Arc::new(serde_json::from_slice(&std::fs::read(options.manifest)?)?);
    let mut module_pins = Vec::new();
    let mut exl3_modules = Vec::new();
    let peers = options.split_device.map(|peer| {
        crate::shared::peer_split::probed_device(library, options.device, Some(peer))?.context("Inkling heads split requires bidirectional GPU peer access")
    }).transpose()?;
    let devices = std::iter::once(options.device).chain(peers).collect::<Vec<_>>();
    let gpus = devices.len();
    let bms_prototype=bms_layout.map(|layout|CandidateAdmission::small(cfg,gpus,layout,options.swa_format,
        bms_plan::shape(options.sequences,if options.context_tokens==0 {cfg.max_position as u64} else {options.context_tokens},
            options.decode_rows,options.prefill,0,1)?)).transpose()?;
    if let Some(prototype)=&bms_prototype {
        bms_plan::validate_manifest(prototype,Some(&manifest),bms_revision.expect("BMS revision"))?;
        for rank in &prototype.ranks {rank.require_linked_programs(programs)?;}
    }
    let selected_weights = SelectedWeights::new(checkpoint, cfg, gpus, AttentionPlacement::Heads, options.drafter.is_some())?;
    // #650: resolve before any module loads, so the twins a bucketed launch binds are part of
    // the sampled pre-weight code; `decide` publishes the decision once they bound.
    let mut live_facts = {
        // Graph state only reads whether a reserve is charged; the exact-row census decides it.
        let policies = (0..gpus).map(|rank| cuteafd_loader_inkling2::serving_capacity::inkling2_graphs::policy(
            rank, gpus, options.decode_graphs, false)).collect::<std::result::Result<Vec<_>, _>>()?;
        super::live::facts(crate::shared::decode_graph::DecodeGraphState::effective(options.decode_graphs, policies),
            &manifest, &selected_weights.targets, options.kv_format, options.swa_format, options.decode_rows as usize)
    };
    live_facts.missing.extend(super::live::missing_abi(library));
    let bind_live = super::live::resolve(options.decode_graph_buckets, &live_facts)?.active();
    let recurrent = selected_weights.drafter.as_ref().zip(options.drafter).map(|((cfg, _, _), format)|
        (format, cfg.transformer.kv_heads / gpus));
    let body_rows = options.prefill.rows.max(u64::from(options.decode_rows)) as usize;
    let replay_cap = cuteafd_loader_inkling2::families::inkling2::execution::replay_capacity(options.decode_rows as usize);
    let fir_commit = if replay_cap == 64 { "fir_history_commit" } else { "fir_history_commit_m128" };
    let compact_programs = (0..gpus).map(|rank|
        selected_weights.compact_programs(&manifest, rank, body_rows, options.decode_rows as usize))
        .collect::<Result<Vec<_>>>()?;
    let mut kernels = Vec::with_capacity(gpus);
    let runtime = RuntimeInventory::measure(library, &devices, InventoryPhase::PreWeight, |id| {
        // Static load finish is explicitly checked before any push owner exists.
        // Missing pin/export is a named startup error, never a host fallback.
        programs.program("inkling2_padded_transpose_bf16_r16_c1024_p64", &["source", "output"])?;
        let rank = devices.iter().position(|&device| device == id).context("Inkling rank not in the prepared device list")?;
        if let Some(prototype)=&bms_prototype {
            let plan=&prototype.ranks[rank];
            kernels.push(Kernels::bind_bms_candidate(programs,plan)?);
            let names=cuteafd_loader_inkling2::families::inkling2::bms_target_names(false,gpus,options.decode_rows as usize,plan.layout)?;
            let (loaded,_)=programs.load_matching(|name|names.iter().any(|n|n==name))?;
            ensure!(loaded==names.len(),"Inkling private BMS selected code not fully loaded before sample");
        } else {
            kernels.push(Kernels::bind_rank_formats(programs, options.kv_format, options.swa_format, gpus, options.decode_rows as usize)?);
            if bind_live {
                live_facts.missing.extend(kernels.last_mut().context("Inkling rank kernels absent")?.bind_live(programs));
            }
        }
        let names = &compact_programs[rank];
        let (loaded, _) = programs.load_matching(|name| names.contains(name))?;
        ensure!(loaded == names.len(), "Inkling compact pre-weight program inventory differs from manifest");
        if bind_live {
            // The compact projections' exported twins load with their exact programs; the
            // placed execution binds the ones its sections launch.
            if let Err(error) = programs.load_matching(|name| name.strip_suffix("_live").is_some_and(|exact| names.contains(exact))) {
                live_facts.missing.push(format!("compact projection twins: {error:#}"));
            }
        }
        if options.drafter.is_some(){
            programs.load_matching(|name|cuteafd_loader_inkling2::families::inkling2::selected_draft_program(name, recurrent)
                || name.starts_with("draft_bf16_") || name == fir_commit)?;
        }
        if let Some(tensors) = catalog.fp8() {
            let layers = (0..cfg.layers).collect::<Vec<_>>();
            for (view, _) in tensors.homogeneous_layers(&layers)? {
                let directory = crate::shared::experts::fp8::package_directory(options.native_lib, gpus, view.format());
                // SAFETY: trusted installed static expert package; retained
                // across sampling and final backend binding, no weight storage.
                module_pins.push(unsafe { cuteafd_ffi::fp8_moe::Fp8MoeModule::load(&directory)? });
            }
        } else if let Some(exl3) = catalog.exl3() {
            let directory = options.native_lib.parent().context("Inkling native library directory absent")?
                .join("exl3").join(exl3.package_name("inkling2")).join(format!("rtx-tp{gpus}"));
            let preload = if gpus == 2 { crate::shared::experts::rtx::exl3::Exl3Tp2::preload_tp2_modules }
                else { crate::shared::experts::rtx::exl3::Exl3Tp2::preload_whole_modules };
            exl3_modules.extend(preload(
                crate::shared::memory::device::Device { library, id }, &directory,
                body_rows, cuteafd_core::ExpertGeometry::INKLING2,
                crate::shared::experts::rtx::RtxSelectionPolicy::CanonicalDecode)?);
        }
        Ok(())
    })?;
    // Settled before admission fixes the graph reserve: `auto` falls back here, `on` refuses.
    let bucketed = super::live::decide(options.decode_graph_buckets, &live_facts)?;
    let policy = cuteafd_core::memory_policy::MemoryPolicy::current();
    let samples = runtime.gpus.iter().map(|sample| (sample.total_bytes,
        policy.gpu_cap_bytes(sample.total_bytes), sample.free_bytes)).collect();
    let host = cuteafd_loader_io::formats::mapped_preload::host_memory_before_process()?;
    let host_cache_bytes = match options.prefix.host_cache_bytes {
        HostBudget::Auto => None, HostBudget::Bytes(bytes) => Some(bytes),
    };
    let request = FactsRequest { target_pool_tokens: None, vision: options.vision.vision,
        vision_replicas: options.vision.vision_replicas,
        media_cache_bytes: options.vision.media_cache_bytes, kv_format: options.kv_format, swa_format: options.swa_format, drafter: options.drafter.map(|kv_cache|cuteafd_loader_inkling2::families::inkling2::draft::Selection{
        kv_cache,sms:library.sm_count().unwrap_or(1) as usize}), checkpoint, catalog: &catalog, cfg, manifest_path: Some(options.manifest), manifest: Some(manifest),
        coordinator: Coordinator::Measured { samples, loaded_code: vec![0; gpus] }, attention: AttentionPlacement::Heads,
        spark_ranks: options.peers.len(), spark_bytes: cuteafd_loader_placement::serving_capacity::spark_memory::runtime_bytes(&options.peers.iter().map(ToString::to_string).collect::<Vec<_>>())?.into_iter().max().unwrap_or(0),
        prefill: options.prefill, decode_graphs: options.decode_graphs, decode_graph_buckets: bucketed, decode_rows: options.decode_rows, context_tokens: options.context_tokens, pool_tokens: options.pool_tokens,
        sequences: options.sequences, host, host_cache_bytes,
        prefix_entries: options.prefix.prefix_cache_entries as u64,
        prefix_mark_budget: options.prefix.prefix_cache_mark_mib as u64 * (1 << 20),
        replies: cuteafd_core::spark_reply::requested(),
        head: crate::shared::target_head::TargetHead::configured().blas_head(true),
        expert_usage: options.expert_usage, resident_weight_limit: options.resident_weights };
    let spark_bytes=cuteafd_loader_placement::serving_capacity::spark_memory::runtime_bytes(
        &options.peers.iter().map(ToString::to_string).collect::<Vec<_>>())?;
    let (inputs,admitted,private)=if let Some(revision)=bms_revision {
        let mut candidate=cuteafd_loader_inkling2::families::inkling2::admission::gather_bms_with_weights(&request,selected_weights,revision)?;
        candidate.apply_spark_budgets(&spark_bytes)?;
        let req=inkling2::request(candidate.inputs().context,options.pool_tokens,options.onboard,
            options.prefill,cuteafd_loader_placement::placement::planner::Operation::Serving,
            candidate.inputs().resident_weight_limit,request.replies);
        let solved=candidate.admit(req)?;
        (solved.inputs().clone(),solved.admitted().clone(),Some(solved))
    } else {
        let mut inputs = gather_with_weights(&request, selected_weights)?;
        cuteafd_loader_placement::serving_capacity::spark_memory::apply_rank_budgets(&mut inputs.budgets,&spark_bytes)?;
        let admitted = inputs.admit(inkling2::request(inputs.context, options.pool_tokens, options.onboard,
            options.prefill, cuteafd_loader_placement::placement::planner::Operation::Serving,
            inputs.resident_weight_limit, request.replies))?;
        (inputs,admitted,None)
    };
    let sampled_free = runtime.gpus.iter().map(|gpu| gpu.free_bytes).collect::<Vec<_>>();
    for (rank, sample) in runtime.gpus.iter().enumerate() {
        // Both admissions charge the pre-weight sample (context plus every selected module)
        // once, as one named owner (`sampled_baseline::charge_once`, 8cc96a3c58): the budget is
        // `Forecast { occupied: 0 }`, never still `Sampled` (#671).
        ensure!(inputs.code[rank]==0 && cuteafd_loader_placement::placement::sampled_baseline::charged_once(&admitted.solved,
            cuteafd_loader_placement::placement::planner::Location::coordinator(rank as u8), sample.total_bytes, sample.free_bytes),
            "Inkling admission must charge rank {rank}'s pre-weight sample (preloaded code) exactly once");
        tracing::info!(rank, selected = compact_programs[rank].len(), sampled_free = sample.free_bytes,
            module_bytes = sample.module_bytes, "Inkling compact programs included in admitted pre-weight sample");
    }
    runtime.record("inkling2", &sampled_free);
    if private.is_none() {
        cuteafd_bench::context::ResolvedSettings::placement(&admitted.placement).publish();
        cuteafd_bench::context::set_resolved("max-context-tokens", &admitted.solved.served_context().to_string());
        cuteafd_bench::context::set_resolved("decode-rows", &options.decode_rows.to_string());
        cuteafd_bench::context::set_resolved("decode-graph-buckets", if bucketed { "on" } else { "off" });
    }
    Ok((Prepared { kernels, encoding, eos, inputs, admitted, runtime, module_pins, exl3_modules, bucketed },private))
}

/// Admitted grouped delivery entry, still not a public serving executor. The
/// endpoint is selected before target allocation and native views remain private
/// until both push participants and Spark workers commit their exact assignment.
pub fn deliver<'a>(library: &'a NativeLibrary,
    view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView, checkpoint: &Checkpoint,
    prepared: &Prepared<'a>, options: &Options<'_>, media: crate::shared::vision::push::Contribution)
    -> Result<(Vec<super::weights::TargetWeights<'a>>, Vec<Vec<crate::shared::experts::rtx::push::PushedExperts<'a>>>,
        Vec<crate::shared::speculation::recurrent_weights::Weights<'a>>)> {
    use crate::shared::{memory::device::Device, placement::{spark_rings, SparkAdmission}};
    use cuteafd_core::{ExpertGeometry, SparkEndpoint};
    use cuteafd_loader_placement::placement::SparkWorkingSet;
    use cuteafd_transport::{worker_selection::ModelAdmission, TcpTransportConfig};
    let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(view, cuteafd_loader_inkling2::FAMILIES)?;
    let inputs = &prepared.inputs;
    let admitted = &prepared.admitted;
    let working = SparkWorkingSet { rtx_layers: inputs.routed[..admitted.onboard].to_vec(),
        spark_layers: inputs.routed[admitted.onboard..].to_vec(), spark_ranks: inputs.spark_ranks,
        prefill_lanes: inkling2::LANES };
    let ingress = inkling2::ingress(inputs.experts.first().and_then(|layer| layer.storage));
    let ingress = if inputs.experts.iter().all(|layer| inkling2::ingress(layer.storage) == ingress) { ingress }
        else { cuteafd_core::SparkIngress::Native };
    let endpoint = SparkEndpoint { ring_depth: None, capacity: u32::try_from(inputs.prefill.rows)?,
        ingress, partial_reply_bytes: None };
    let config = TcpTransportConfig::default();
    let model = ModelAdmission::for_clients(ExpertGeometry::INKLING2, endpoint,
        spark_rings(config.max_frame_bytes)?, 1,
        inkling2::spark_executions_for_rows(inputs.prefill, catalog.exl3().is_some(), inputs.decode_rows)?)?;
    let spark = SparkAdmission::plan_view(view, ExpertGeometry::INKLING2, Some(&catalog),
        &working, inputs.spark_ranks, model, None)?;
    let devices = std::iter::once(options.device).chain(options.split_device).map(|id| Device { library, id }).collect();
    let (target, membership) = super::weights::PendingTarget::prepare(devices,
        view, checkpoint, &catalog, inputs, admitted, media)?;
    let pending = spark.start_with(options.peers, Some(membership))?;
    target.finish(&catalog, pending)
}

/// Construct the execution after exact shared admission and grouped delivery.
pub fn whole<'a>(library: &'a Arc<NativeLibrary>, programs: &'a Programs<'a>,
    view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView, checkpoint: &Checkpoint,
    cfg: &Inkling2Config, options: Options<'_>) -> Result<(super::engine::Execution<'a>, InklingInputs, AdmittedInkling, ModelEncoding, crate::shared::vision::still::Ready)> {
    use crate::shared::{memory::device::{Device, Stream}, spark_intake::SparkLink};
    use cuteafd_transport::{expert::{SparkWorld, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16},
        ExpertV2Dtype, SparkSessionShape, TcpTransportConfig};
    let phase = crate::shared::memory::load_timing::Split::start();
    let decode_graphs = options.decode_graphs;
    let candidate = if options.bms_oracle.is_some() {
        ensure!(view.is_mc() && view.mode() == cuteafd_loader_placement::plan::checkpoint::CoreView::Original,
            "Small BMS commit verification requires the original MC view");
        Some(prepare_bms_candidate(library, programs, checkpoint, cfg, options)?)
    } else { None };
    let mut ordinary = None;
    let prepared = if let Some(candidate) = &candidate {
        &candidate.prepared
    } else {
        ordinary.insert(prepare(library, programs, checkpoint, cfg, options)?)
    };
    // Use the allocating solve, including all Spark owners. The shared READY and
    // first-retirement captures index the pre-weight samples by coordinator rank.
    let solved = &prepared.admitted.solved;
    cuteafd_loader_placement::placement::reserve::log_plan(solved, "inkling2");
    let mut provenance = reconciliation_provenance(&prepared.runtime, prepared.inputs.spark_ranks,
        options.sequences, options.decode_rows, solved.pool_tokens);
    provenance["native_sha256"] = crate::shared::memory_report::ready::hash_file(library.loaded_path())?.into();
    provenance["programs_sha256"] = crate::shared::memory_report::ready::hash_file(options.manifest)?.into();
    provenance["layout"] = format!("{}; {} RTX + {} Sparks", checkpoint.core_view().name(),
        prepared.runtime.gpus.len(), prepared.inputs.spark_ranks).into();
    cuteafd_ffi::memory_ledger::fault::set_inputs(serde_json::json!({
        "memory_reconciliation_provenance": provenance
    }));
    phase.log("inkling2 code and admission");
    cuteafd_bench::context::phase("Inkling code and admission");
    let phase = crate::shared::memory::load_timing::Split::start();
    let physical = std::iter::once(options.device).chain(options.split_device).collect::<Vec<_>>();
    let mut media = crate::shared::vision::still::Ready::load(options.vision, &checkpoint.snapshot,
        options.native_lib, library, &physical, prepared.inputs.vision.as_ref()
            .and_then(|vision| vision.admitted(&prepared.admitted.solved)),
        cuteafd_loader_io::media::ImageFamily::Inkling2, prepared.inputs.vision.as_ref().map_or(0, |vision| vision.media_cache))?;
    let (targets, pushed, draft_weights) = deliver(library, view, checkpoint, prepared, &options, std::mem::take(&mut media.push))?;
    phase.log("inkling2 grouped weight delivery");
    cuteafd_bench::context::phase("Inkling grouped weight delivery");
    let phase = crate::shared::memory::load_timing::Split::start();
    let device = Device { library, id: options.device };
    let stream = std::rc::Rc::new(Stream::new(device)?);
    let create_peer = || options.split_device.map(|id| Stream::new(Device { library, id }).map(std::rc::Rc::new)).transpose();
    let (prepared, requests, bms, bms_peer) = if let Some(mut candidate) = candidate {
        let streams = std::iter::once(stream.clone()).chain(create_peer()?).collect::<Vec<_>>();
        let (lead, peer) = candidate.request_owners(&streams)?;
        ensure!(peer.is_some() == options.split_device.is_some(), "Small BMS split owner count differs");
        (candidate.prepared, lead, Some(candidate.solved), peer)
    } else {
        let prepared = ordinary.context("Small admission missing")?;
        let requests = super::owners::RequestOwners::rank(stream.clone(), &prepared.inputs, &prepared.admitted, 0)?;
        (prepared, requests, None, None)
    };
    let Prepared { kernels, encoding, inputs, admitted, module_pins, exl3_modules, bucketed, .. } = prepared;
    let layout = &inputs.targets[0];

    let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(view, cuteafd_loader_inkling2::FAMILIES)?;
    let backings = match &inputs.local {
        inkling2::LocalPackage::Installed { backings } => backings[admitted.onboard].as_slice(),
        _ if admitted.onboard == 0 => &[],
        _ => anyhow::bail!("Inkling admitted resident backend absent"),
    };
    let decode_rows = inputs.decode_rows as usize;
    let body_rows = usize::try_from(inputs.prefill.rows.max(u64::from(inputs.decode_rows)))?;
    // BMS preflight already bound both streams. Keep ordinary startup ordering.
    let peer_stream = if bms.is_some() {
        bms_peer.as_ref().map(|owner| owner.decode.stream.clone())
    } else { create_peer()? };
    let head = if let Some(peer) = &peer_stream {
        super::head::Head::pair(stream.clone(),peer.clone(),cfg,decode_rows,[layout.stored_head(), inputs.targets[1].stored_head()], !draft_weights.is_empty())?
    } else { super::head::Head::new(stream.clone(),cfg,decode_rows,layout.stored_head())? };
    let local = super::experts::serving_dispatchers(stream.clone(), peer_stream.clone(), &catalog,
        options.native_lib, backings, body_rows, pushed, cfg, &admitted.solved)?;
    ensure!(local.len() == admitted.onboard, "Inkling resident layer handle count differs");
    let geometry = inputs.links.first().context("Inkling admitted Spark link absent")?.clone();
    let mut link = device.run(|| SparkLink::prepared(library, SparkWorld::canonical(options.peers.len())?,
        options.peers, TcpTransportConfig::default(), geometry))?;
    link.enable_terminal_ownership(Arc::clone(library))?;
    let mut session = SparkSessionShape::new(u32::try_from(inputs.prefill.rows)?, u32::try_from(cfg.hidden)?, u32::try_from(cfg.topk)?,
        if inputs.experts.iter().all(|layer| inkling2::ingress(layer.storage) == cuteafd_core::SparkIngress::Fp8K32) {
            ExpertV2Dtype::Fp8E4m3Ue8m0K32
        } else { ExpertV2Dtype::Bf16 })?;
    session.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
    device.run(|| link.bootstrap(&session))?;
    let mut targets = targets.into_iter();
    let mut kernels = kernels.into_iter();
    let mut lead_kernels = kernels.next().context("Inkling lead kernels absent")?;
    lead_kernels.bind_compact(programs, stream.clone(), layout, body_rows, decode_rows, inputs.target_fp8_scratch[0])?;
    if peer_stream.is_some() && !draft_weights.is_empty() && layout.stored_head().is_none() {
        let width = cuteafd_loader_io::shared::vocabulary::shard(cfg.vocab_size,128,0)?.len();
        lead_kernels.draft_head=Some(device.run(|| Ok(cuteafd_ffi::draft_projection::DraftProjections::load(programs,&[(cfg.hidden,width)],64)?))?);
    }
    let mut execution = super::engine::Execution::new(link, requests, head,
        targets.next().context("Inkling lead target absent")?, lead_kernels,
        local, cfg.clone(),
        inputs.experts.iter().map(|layer| inkling2::ingress(layer.storage)).collect())?;
    if let Some(peer_stream) = &peer_stream {
        use crate::shared::peer_split::{PeerExchange, RankDevice};
        let ranks = [&stream, peer_stream].map(|stream| RankDevice { device: stream.device.id, stream: stream.raw });
        let requests = if bms.is_some() {
            bms_peer.context("Small BMS peer owner missing")?
        } else {
            super::owners::RequestOwners::rank(peer_stream.clone(), &inputs, &admitted, 1)?
        };
        let exchange = PeerExchange::new_abortable(library, ranks, 1,
            body_rows * cfg.hidden * 4, decode_rows * cfg.hidden * 4)?;
        let mut peer_kernels = kernels.next().context("Inkling peer kernels absent")?;
        peer_kernels.bind_compact(programs, peer_stream.clone(), &inputs.targets[1],
            body_rows, decode_rows, inputs.target_fp8_scratch[1])?;
        if !draft_weights.is_empty() && inputs.targets[1].stored_head().is_none() {
            let width = cuteafd_loader_io::shared::vocabulary::shard(cfg.vocab_size,128,1)?.len();
            peer_kernels.draft_head=Some(peer_stream.device.run(|| Ok(cuteafd_ffi::draft_projection::DraftProjections::load(programs,&[(cfg.hidden,width)],64)?))?);
        }
        execution.peer = Some(super::engine::Peer { graphs: None, exchange, requests,
            target: targets.next().context("Inkling peer target absent")?, kernels: peer_kernels });
    }
    ensure!(targets.next().is_none() && kernels.next().is_none(), "Inkling rank inventory not fully bound");
    if !draft_weights.is_empty() {
        let facts=inputs.drafter.as_ref().context("delivered drafter has no admission facts")?;
        let mut layout=facts.layout.clone();
        for rank in &mut layout.runtime{
            let projection = rank.buffers.iter().filter(|(name, _)| matches!(name.as_str(), "projection.trellis" | "projection.fp8" | "step.partial_f32")).cloned().collect::<Vec<_>>();
            *rank=cuteafd_loader_inkling2::families::inkling2::recurrent_draft::runtime::RecurrentRuntimeLayout::new(&layout.config,
                rank.slots,rank.sequences,rank.context_rows,usize::try_from(inputs.context.maximum)?,
                usize::try_from(admitted.solved.pool_tokens)?,library.sm_count()? as usize,rank.kv_cache,
                rank.rank.rank,rank.rank.ranks,rank.rank.lead)?;
            rank.buffers.extend(projection);
        }
        let shape = layout.runtime.first().context("Inkling admitted draft ranks")?.rank;
        crate::shared::draft::report::publish(drafter_report(shape.ranks, shape.lead, &physical, &admitted.solved)?);
        let streams=std::iter::once(stream.clone()).chain(peer_stream.clone()).collect();
        execution.draft=Some(std::rc::Rc::new(super::draft::Binding::new(programs,streams,draft_weights,layout,
            &admitted.solved,execution.target.projection("model.llm.unembed.weight")?,
            &execution.head, &execution.kernels, execution.peer.as_ref().map(|peer| super::head::PeerHead { kernels: &peer.kernels, target: &peer.target }),
            usize::try_from(inputs.prefill.rows)?,usize::try_from(inputs.prefill.waves)?,decode_rows,inputs.prefix_mark_slots)?));
    }
    let devices = cuteafd_loader_placement::placement::planner::CoordinatorDevices::new(&physical)?;
    let mut weights = crate::shared::memory::receipts::Inventory::new(devices, "inkling_target",
        cuteafd_loader_placement::placement::planner::Lifetime::RESIDENT, cuteafd_core::memory_layout::Category::Weights, "Inkling target");
    execution.target.inventory(&mut weights, "lead")?;
    if let Some(peer) = &execution.peer { peer.target.inventory(&mut weights, "peer")?; }
    for receipt in weights.receipts.iter().filter(|receipt| receipt.allocation.view.is_none()) {
        let actual = &receipt.allocation;
        let planned = admitted.solved.facts.allocations.iter().find(|owner| owner.id == actual.id)
            .context("Inkling target arena backing not admitted")?;
        ensure!(actual.bytes == planned.bytes && actual.location == planned.location,
            "Inkling target arena backing differs: {}", actual.id);
    }
    ensure!(weights.receipts.iter().filter(|receipt| receipt.allocation.view.is_none()).count() == inputs.gpus,
        "Inkling one target arena per physical rank differs");
    let mut inventory = crate::shared::memory::receipts::Inventory::new(devices, "retained",
        cuteafd_loader_placement::placement::planner::Lifetime::TARGET, cuteafd_core::memory_layout::Category::Workspace, "Inkling requests");
    let mut census = crate::shared::memory::receipts::Census::default();
    execution.requests.allocation_receipts(&mut inventory, &mut census, devices)?;
    execution.head.inventory(&mut inventory, "inkling2.head")?;
    execution.kernels.compact_inventory(&mut inventory, "inkling2.target.0")?;
    if let Some(peer) = &execution.peer {
        peer.requests.allocation_receipts(&mut inventory, &mut census, devices)?;
        peer.kernels.compact_inventory(&mut inventory, "inkling2.target.1")?;
        for (rank, name, buffer) in peer.exchange.allocation_buffers() {
            inventory.device(&format!("inkling2.attention.{rank}.{name}"), buffer)?;
        }
    }
    super::admission::reconcile_requests(&admitted.solved, &inputs, &inventory.receipts, bms.as_ref())?;
    // Attach after every persistent target/draft owner is resident, so the
    // graph controller starts from the same non-graph allocation baseline.
    use super::graphs::DecodeGraphs;
    use cuteafd_loader_inkling2::serving_capacity::inkling2_graphs;
    let policies = (0..inputs.gpus).map(|rank| inkling2_graphs::policy(rank, inputs.gpus, decode_graphs, bucketed))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let attach = |rank: usize, stream: &crate::shared::memory::device::Stream<'a>| {
        let policy = policies[rank];
        ensure!(inputs.graph_reserve[rank] == policy.bytes, "Inkling graph cache disagrees with admission");
        DecodeGraphs::new(stream, rank, policy)
    };
    execution.graphs = attach(0, &execution.requests.decode.stream)?;
    if let Some(peer) = &mut execution.peer { peer.graphs = attach(1, &peer.requests.decode.stream)?; }
    if bucketed { execution.bind_buckets(programs, &inputs.targets)?; }
    execution.enable_graph_cycles()?;
    // Runtime backends now retain the same code sampled before weights.
    drop(module_pins); drop(exl3_modules);
    phase.log("inkling2 request owners and transport bootstrap");
    cuteafd_bench::context::phase("Inkling request owners and transport bootstrap");
    Ok((execution, inputs, admitted, encoding, media))
}

#[cfg(test)]
mod tests {
    #[test]
    fn startup_uses_native_chat_and_preweight_shared_fact_gather_without_readiness() {
        let source = include_str!("startup.rs").split("#[cfg(test)]").next().unwrap();
        assert!(source.contains("InklingEncoding::from_snapshot(&checkpoint.snapshot)"));
        assert!(source.contains("eos == [200006]"));
        assert!(source.contains("InventoryPhase::PreWeight"));
        assert!(source.contains("RtxSelectionPolicy::CanonicalDecode"));
        assert!(!source.contains("RtxSelectionPolicy::FirstCapacity"));
        let resident=include_str!("experts.rs").split("#[cfg(test)]").next().unwrap();
        assert!(resident.contains("RtxSelectionPolicy::CanonicalDecode"));
        assert!(!resident.contains("RtxSelectionPolicy::FirstCapacity"));
        assert!(source.contains("Coordinator::Measured"));
        assert_eq!(source.matches("SelectedWeights::new(").count(), 1);
        assert!(source.contains("gather_with_weights(&request, selected_weights)"));
        assert!(source.find("programs.load_matching(|name| names.contains(name))").unwrap()
            < source.find("Coordinator::Measured { samples").unwrap());
        assert!(source.contains("inputs.admit(inkling2::request("));
        assert!(!source.contains("ready_tx"));
        assert!(!source.contains("TargetWeights::load"));
        assert!(source.contains("SparkAdmission::plan_view("));
        assert!(source.contains("PendingTarget::prepare("));
        assert!(source.contains("spark.start_with(options.peers, Some(membership))"));
        assert!(source.contains("target.finish(&catalog, pending)"));
    }
}

fn drafter_report(ranks: usize, lead: usize, devices: &[i32], plan: &cuteafd_loader_placement::placement::planner::ResolvedPlan) -> Result<crate::shared::draft::report::DrafterLayout> {
    use crate::shared::draft::report::{self, Kind, Placement};
    let placement = if ranks == 1 { Placement::Whole } else { Placement::Split };
    report::admitted(Kind::Dspark, placement, u8::try_from(lead)?, devices, plan)
}

#[cfg(test)]
#[test]
fn inkling_reports_recurrent_draft_rank_shape() -> Result<()> {
    use crate::shared::draft::report::{Kind, Placement, Rank, tests::{owner, plan}};
    let admitted = plan(vec![owner(0, 2048), owner(1, 1024)]);
    let split = drafter_report(2, 0, &[4, 6], &admitted)?;
    assert_eq!((split.kind, split.placement, split.lead), (Kind::Dspark, Some(Placement::Split), Some(Rank::CudaRank(4))));
    assert_eq!(split.arena_bytes, [2048, 1024]);
    assert_eq!(drafter_report(1, 0, &[4], &admitted)?.placement, Some(Placement::Whole));
    Ok(())
}

fn reconciliation_provenance(runtime: &RuntimeInventory, spark_world: usize, sequences: u64,
    decode_rows: u32, pool_tokens: u64) -> serde_json::Value {
    serde_json::json!({
        "schema_version": 1, "family": "inkling2",
        "source_commit": cuteafd_core::build_identity().commit(), "source_dirty": cuteafd_core::build_identity().dirty(),
        "toolchain": crate::shared::BUILD_TOOLCHAIN,
        "devices": runtime.gpus, "device_sample_phase": "after native preload before weight allocation",
        "spark_world": spark_world, "sequences": sequences, "decode_rows": decode_rows, "pool_tokens": pool_tokens,
    })
}

#[test]
fn allocating_samples_reach_ready_and_first_retirement_in_rank_order() {
    use crate::shared::memory_report::reconcile::capture_and_qualify_with;
    use cuteafd_core::memory_policy::DeviceKind;
    use serde_json::json;
    let runtime = RuntimeInventory { gpus: [3, 1].map(|device| cuteafd_core::RuntimeSample {
        device, total_bytes: 1000, free_bytes: 900, context_bytes: 70, module_bytes: 30,
        sms: 188, arch: "sm_120".into(), driver: "test".into(),
    }).to_vec() };
    let mut inputs = json!({"memory_reconciliation_provenance":
        reconciliation_provenance(&runtime, 1, 64, 128, 2194944)});
    for (name, kind) in [("rtx0", DeviceKind::Gpu), ("rtx1", DeviceKind::Gpu), ("spark0", DeviceKind::Spark)] {
        inputs[format!("device.{name}")] = json!(cuteafd_loader_placement::placement::reserve::breakdown(name, kind, 1000, 0, &[]));
    }
    let mut out = json!({});
    for stage in ["ready", "first_request"] {
        capture_and_qualify_with(&mut out, stage, &inputs, &Default::default(),
            &|device| Ok(Some((100 * device as usize, 1000, 0))), &|_, _| None);
        let rows = out[stage]["devices"].as_array().unwrap();
        assert_eq!(rows.len(), 3);
        for (id, used) in [("rtx0", 700), ("rtx1", 900)] {
            let row = rows.iter().find(|r| r["device"] == id).unwrap();
            assert_eq!(row["measured_bytes"], used);
            let p = &row["provenance"];
            assert_eq!(p["sequences"], 64);
            assert_eq!(p["decode_rows"], 128);
            assert_eq!(p["pool_tokens"], 2194944);
        }
        let worker = rows.iter().find(|r| r["device"] == "spark0").unwrap();
        assert!(worker["measured_bytes"].is_null());
    }
}
