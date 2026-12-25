//! From the options to a running engine, for the server and the golden check.
//!
//! [`Planned`] is the one place that decides. It opens the same launch and gathers the same facts as `cuteafd plan --layout`,
//! and everything that is built afterwards takes its sizes, formats and activations from it, never from the options.
use super::{
    backend::{Backend, Memory, Sizes},
    draft::Drafter,
    engine::Engine,
    experts,
    host::Host,
    media::{self, Vision},
    options::EngineArgs,
    prefill::Limits,
};
use crate::shared::{
    draft::report,
    experts::rtx::push,
    inventory::{pending_code, InventoryPhase, RuntimeInventory},
    memory::{budget, device::Device},
    memory_report,
    peer_split::probed_device,
    placement::{load_while_admitting, spark_rings},
    prefix::{budget::HostBudget, PrefixArgs},
    qwen::{scheduler::Prompt, Encoder},
    selection_dump,
    spark_intake::SparkLink,
    vision::glm54::Glm54Images,
};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::media::MediaPreparer;
use cuteafd_bench::context::{set_resolved_with_default, ResolvedSettings};
use cuteafd_core::{memory_policy::MemoryPolicy, spark_reply::{self, SparkReplyFormats}, SparkEndpoint, SparkIngress};
use cuteafd_engine::media::MediaAdmission;
use cuteafd_ffi::{expert_usage::{ExpertUsage, UsageDevice}, NativeLibrary};
use cuteafd_loader_glm54::{families::glm54::{
    admission::{self, Cards, FactsRequest, MeasuredCard, TooSmall}, draft::{DraftHome, DraftRequest}, launch::{self, LaunchRequest}, placement::{Admitted, Draft, Glm54Inputs},
    programs::Purpose, routed, Catalog, Launch}, plan::ID};
use cuteafd_loader_io::formats::mapped_preload;
use cuteafd_loader_plan::draft_representation::GlmDraftRepresentation;
use cuteafd_loader_placement::{
    placement::{reserve, SparkWorkingSet},
    plan::{checkpoint::{Checkpoint, CheckpointView}, fitq_decode::Decode, fitq_prefill::{self, Policy}},
    serving_capacity::{prefill_waves::PrefillPlan, spark_memory},
};
use cuteafd_transport::{
    expert::{SparkWorld, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16},
    worker_selection::ModelAdmission, ExpertV2Dtype, SparkSessionShape, TcpTransportConfig,
};
use std::sync::{atomic::AtomicBool, Arc};

/// What the plan needs to know of the machine, measured before the first weight.
pub struct Machine {
    pub cards: Cards,
    /// Bytes of each Spark.
    pub sparks: Vec<u64>,
    /// Total and available bytes of the host.
    pub host: (u64, u64),
}

/// The launch as the memory plan has settled it.
pub struct Planned {
    pub launch: Launch,
    pub inputs: Glm54Inputs,
    pub admitted: Admitted,
    pub prefill: PrefillPlan,
}

/// Checks the package and every program of the launch from their files. `sms` are the SMs of each card.
pub fn open(args: &EngineArgs, view: &CheckpointView, sms: &[u32]) -> Result<(Launch, PrefillPlan)> {
    open_catalog(args, view, Catalog::open(view)?, sms)
}

pub(super) fn open_catalog(args: &EngineArgs, view: &CheckpointView, catalog: Catalog, sms: &[u32]) -> Result<(Launch, PrefillPlan)> {
    let catalog = Catalog { cfg: catalog.cfg.with_kv_cache(args.mla_kv_cache), tensors: catalog.tensors };
    let codebook = fitq_prefill::declared_codebook(&view.config()?);
    args.exl3_prefill.check_checkpoint(&args.snapshot, ID, codebook)?;
    args.exl3_decode.check_checkpoint(&args.snapshot, ID, codebook)?;
    let cfg = &catalog.cfg;
    let (_, sparks) = args.onboard((0..cfg.layers).filter(|&layer| cfg.is_moe(layer)).count());
    let prefill = args.prefill(sparks)?;
    let context = launch::context(cfg.max_position_embeddings, args.max_context)?;
    let request = LaunchRequest { purpose: Purpose::Serve, programs: &args.manifest, sms, sparks, decode_rows: args.resolved_decode_rows()?,
        prefill_rows: prefill.unit_rows.try_into()?, waves: prefill.waves.try_into()?,
        context, sequences: args.max_sequences,
        prefill: args.exl3_prefill, decode: args.exl3_decode };
    Ok((Launch::open(view, Arc::new(catalog), &request)?, prefill))
}

impl Planned {
    pub fn solve(args: &EngineArgs, launch: Launch, prefill: PrefillPlan, sms: &[u32], machine: Machine, replies: SparkReplyFormats) -> Result<Self> {
        let checkpoint = Checkpoint::open_view(&launch.view)?;
        // Card 0 already has the embedding, the head and the exchange with the Sparks.
        let home = if launch.shape.gpus == 2 { DraftHome::Gpu1 } else { DraftHome::Gpu0 };
        let draft = args.draft.as_deref().map(|snapshot| Ok::<_, anyhow::Error>(DraftRequest { snapshot, home, context_slots: args.context_slots(),
            sequences: args.draft_sequences, fp8: args.draft_fp8, kv_cache: args.draft_kv_cache, sms: *sms.last().context("a card")? as usize })).transpose()?;
        let inputs = admission::gather(&FactsRequest { checkpoint: &checkpoint, launch: &launch, cards: machine.cards, sparks: machine.sparks,
            explicit_context: args.max_context > 0, pool_tokens: args.pool_tokens, target_pool_tokens: None, draft, vision: args.media.vision,
            vision_replicas: args.media.vision_replicas, media_cache_bytes: args.media.media_cache_bytes, host: machine.host,
            host_cache_bytes: args.host_cache_bytes(), prefix_entries: args.prefix.prefix_cache_entries as u64,
            prefix_mark_budget: args.mark_budget()?, prefix_slots: None, replies, decode_graphs: args.decode_graphs,
            expert_usage: args.expert_usage_reader.configure(args.expert_usage, false).map_err(anyhow::Error::msg)?,
            resident_weight_limit: Some(budget::resident_weight_limit()) })?;
        let (onboard, _) = args.onboard(inputs.routed.len());
        let admitted = admission::admit(&launch, &inputs, onboard, replies).map_err(|error| match error.downcast::<TooSmall>() {
            Ok(small) => anyhow::anyhow!("GLM-5.4 does not fit: {small}. {}", small.remedy),
            Err(error) => error,
        })?;
        Ok(Self { launch, inputs, admitted, prefill })
    }

    fn layers(&self, on_cards: bool) -> Vec<usize> {
        let (cards, sparks) = self.inputs.routed.split_at(self.admitted.placement.onboard_layers);
        let mut layers = if on_cards { cards } else { sparks }.to_vec();
        layers.sort_unstable();
        layers
    }

    /// Physical layers whose experts are on the cards.
    pub fn on_cards(&self) -> Vec<usize> { self.layers(true) }
    pub fn on_sparks(&self) -> Vec<usize> { self.layers(false) }

    fn prepare_transfer(&mut self, policy: push::PushPolicy, ids: &[i32]) -> Result<Option<group::Transfer>> {
        Ok(policy.plan(|| {
            ensure!(!self.on_sparks().is_empty(), "GLM-5.4 SparkNest push requires routed layers on Sparks");
            match ids {
                &[id] => self.admit_transfer([id]).map(group::Transfer::Single),
                &[a, b] => self.admit_transfer([a, b]).map(group::Transfer::Pair),
                _ => anyhow::bail!("GLM-5.4 requires one or two RTX devices"),
            }
        })?)
    }

    /// Pages of every bank on each card.
    pub fn pages(&self) -> Result<usize> { Ok(usize::try_from(self.admitted.placement.pool_tokens / self.inputs.page_rows())?) }

    /// The boundaries at which the drafter reads the target.
    pub fn taps(&self) -> &[usize] { self.inputs.draft.as_ref().map_or(&[], |draft| draft.drafter.taps.boundaries()) }

    /// Tokens the drafter offers for a step.
    pub fn drafts(&self) -> Option<usize> { self.inputs.draft.as_ref().map(|draft| draft.drafter.config.drafts()) }

    pub fn sizes(&self) -> Result<Sizes> {
        let shape = &self.launch.shape;
        Ok(Sizes { slots: shape.sequences, decode_rows: shape.decode_rows, context: self.admitted.solved.served_context().try_into()?,
            prefill: Limits { rows: shape.prefill_rows, waves: shape.waves, logit_rows: shape.logit_rows() }, marks: self.inputs.mark_slots })
    }

    /// The options of the prefix cache with the memory that the plan gave it.
    pub fn prefix(&self, args: &PrefixArgs) -> PrefixArgs {
        PrefixArgs { host_cache_bytes: HostBudget::Bytes(self.inputs.host_prefix.quota_bytes), ..args.clone() }
    }

    /// The engine as planned, on `devices`. Loads the dense weights.
    pub fn engine<'a>(&self, programs: &'a cuteafd_ffi::programs::Programs<'a>, devices: &[Device<'a>]) -> Result<Engine<'a>> {
        Engine::open(programs, devices, &self.launch, self.pages()?, self.taps())
    }

    /// The counters of the routes, if the plan has room for them. Card 0 routes for both.
    pub fn usage<'a>(&self, args: &EngineArgs, library: &'a NativeLibrary) -> Result<Option<ExpertUsage<'a>>> {
        self.inputs.expert_usage.clone().map(|geometry| ExpertUsage::new(library, geometry, &[UsageDevice { logical: 0, cuda: args.device }],
            args.expert_usage_reader.clone())).transpose()
    }

    /// Says what this launch runs, and records it for the server's reports.
    pub fn publish(&self, args: &EngineArgs) {
        let (shape, placement) = (&self.launch.shape, &self.admitted.placement);
        for (phase, Decode { core, routed }) in self.launch.activations() {
            let bits = |policy: Policy| if policy.is_int8() { "INT8" } else { "16 bits, as asked for" };
            tracing::info!(phase, core = %core, experts = %routed, "GLM-5.4 activations in {phase}: dense core {}, routed experts {}; LM head 16 bits",
                bits(core), bits(routed));
        }
        tracing::info!(cards = ?self.on_cards(), sparks = ?self.on_sparks(), pool_tokens = placement.pool_tokens, context = self.admitted.solved.served_context(),
            kv = %self.launch.catalog.cfg.kv_cache, decode_rows = shape.decode_rows, prefill_rows = shape.prefill_rows, prefill_waves = shape.waves,
            decode_graphs = args.decode_graphs, drafts = ?self.drafts(), "GLM-5.4 launch");
        ResolvedSettings::prefill(self.prefill)
            .value("decode-rows", shape.decode_rows)
            .value("decode-graphs", args.decode_graphs)
            .value("max-context-tokens", self.admitted.solved.served_context())
            .value("mla-kv-cache", self.launch.catalog.cfg.kv_cache)
            .value("speculator", if args.draft.is_some() { "dflash2" } else { "off" })
            .publish();
        ResolvedSettings::placement(placement).publish();
        cuteafd_bench::context::set_kv(placement.pool_tokens, placement.max_pool_tokens_no_onboard, placement.pool_tokens / self.inputs.page_rows(),
            &self.launch.catalog.cfg.kv_cache.to_string(), self.inputs.host_prefix.quota_bytes);
        let draft = match &self.inputs.draft {
            Some(Draft { drafter, .. }) => ResolvedSettings::default().value("draft-kv-cache", drafter.kv_cache.label())
                .value("draft-fp8", drafter.representation == GlmDraftRepresentation::Fp8Only),
            None => ResolvedSettings::default().value("draft-fp8", "unused"),
        };
        draft.value("draft-context-slots", args.context_slots()).publish();
        for (name, (_, runs)) in ["exl3-prefill", "exl3-decode"].into_iter().zip(self.launch.activations()) {
            set_resolved_with_default(name, &runs.to_string(), &Policy::Int8.to_string());
        }
    }

    /// What the coordinator asks of every Spark.
    fn spark_model(&self) -> Result<ModelAdmission> {
        let shape = &self.launch.shape;
        ModelAdmission::for_clients(routed::GEOMETRY, SparkEndpoint { ring_depth: None, capacity: shape.most_rows().try_into()?, ingress: SparkIngress::Fp8K32,
            partial_reply_bytes: None }, spark_rings(TcpTransportConfig::default().max_frame_bytes)?, 1,
            routed::spark_executions(shape.prefill_rows, shape.decode_rows, shape.waves)?)
    }

    fn budgets(&self, id: &str, count: usize) -> Result<Vec<usize>> {
        (0..count).map(|n| {
            let id = format!("{id}{n}");
            let budget = self.admitted.solved.budgets.iter().find(|budget| budget.id == id).with_context(|| format!("the plan has no budget {id}"))?;
            Ok(usize::try_from(budget.available()?)?)
        }).collect()
    }

    /// The link to the Sparks, whose experts are loaded.
    fn link<'a>(&self, args: &EngineArgs, library: &'a Arc<NativeLibrary>, device: Device<'a>) -> Result<SparkLink<'a>> {
        let cfg = &self.launch.catalog.cfg;
        let link = self.inputs.links.first().context("the plan has no link to the Sparks")?.clone();
        let mut link = device.run(|| SparkLink::prepared(library, SparkWorld::canonical(args.peers.len())?, &args.peers, TcpTransportConfig::default(), link))?;
        link.enable_terminal_ownership(library.clone())?;
        let mut session = SparkSessionShape::new(self.launch.shape.most_rows().try_into()?, cfg.hidden.try_into()?, cfg.topk.try_into()?, ExpertV2Dtype::Fp8E4m3Ue8m0K32)?;
        session.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
        device.run(|| link.bootstrap(&session))?;
        Ok(link)
    }
}

/// A launch that is ready to run.
pub struct Runtime<'r, 'a> {
    pub planned: &'r Planned,
    pub backend: Backend<'a, Glm54Images>,
    pub media: MediaAdmission<Prompt, Encoder>,
    pub preparer: Option<Arc<MediaPreparer>>,
    /// Whether the tower still answers.
    pub health: Option<Arc<AtomicBool>>,
    /// Compares the memory in use with the plan.
    pub check_usage: &'r dyn Fn() -> Result<()>,
}

// The shared FITQ group commits all coordinator ranks and the active Spark ranks together.
fn main_snapshot(snapshot: &std::path::Path, devices: &[i32], peers: usize) -> Result<push::PushPolicy> {
    let policy = push::PushPolicy::for_snapshot(snapshot)?;
    if policy == push::PushPolicy::Required {
        ensure!(matches!(devices.len(), 1 | 2) && peers > 0,
            "GLM-5.4 main snapshot {} requires SparkNest push with one or two RTX devices and active Sparks", snapshot.display());
    }
    Ok(policy)
}

/// Plans the launch, loads it and hands it to `run`.
pub fn with_runtime<T>(args: &EngineArgs, run: impl for<'r, 'a> FnOnce(Runtime<'r, 'a>) -> Result<T>) -> Result<T> {
    // Refused before anything is loaded.
    let selections = selection_dump::shared(ID)?;
    if selections.is_some() && args.decode_graphs { return Err(super::selection::no_graphs()); }
    let view = args.attention.selected_view.clone().map_or_else(|| args.attention.select(&args.snapshot), Ok)?;
    let ids = args.devices();
    let main = main_snapshot(view.snapshot(), &ids, args.peers.len())?;
    args.attention.validate_view(&view)?;
    crate::cli::publish_core_view(&view);
    cuteafd_bench::context::set_family(ID);
    if let Err(other) = cuteafd_core::set_expert_geometry(routed::GEOMETRY) {
        ensure!(other == routed::GEOMETRY, "this process already runs experts of {other:?}");
    }
    let host = mapped_preload::host_memory_before_process()?;
    // SAFETY: the build's own library. It is dropped after everything that was made with it.
    let library = Arc::new(unsafe { NativeLibrary::load(&args.native_lib)? });
    let devices = ids.iter().map(|&id| Device { library: &library, id }).collect::<Vec<_>>();
    let sms = devices.iter().map(|device| device.run(|| Ok(u32::try_from(library.sm_count()?)?))).collect::<Result<Vec<_>>>()?;
    if let [first, second] = ids[..] {
        ensure!(probed_device(&library, first, Some(second))? == Some(second), "GLM-5.4 on two cards needs peer access between cards {first} and {second}");
    }
    let (launch, prefill) = open(args, &view, &sms)?;
    let programs = devices[0].run(|| Ok(library.programs()?.with_manifest_for_sms(&args.manifest, sms[0] as usize)?))?;
    let wanted = launch.program_set();
    let inventory = RuntimeInventory::measure(&library, &ids, InventoryPhase::PreWeight, |id| {
        let (loaded, skipped) = programs.load_matching(|name| wanted.names.iter().any(|wanted| wanted == name))?;
        tracing::info!(device = id, loaded, skipped, "GLM-5.4 programs loaded");
        if ids.len() == 2 { library.peer_exchange_initialize()?; }
        Ok(())
    })?;
    let policy = MemoryPolicy::current();
    let cards = inventory.gpus.iter().enumerate().map(|(rank, gpu)| Ok(MeasuredCard { physical: gpu.total_bytes, limit: policy.gpu_cap_bytes(gpu.total_bytes),
        free: gpu.free_bytes, pending_code: pending_code(&library, gpu.device, rank, ids.len() == 2, ID, "fitq2", &wanted)? })).collect::<Result<_>>()?;
    let sparks = match launch.bank.sparks { 0 => Vec::new(), _ => spark_memory::runtime_bytes(&args.peers.iter().map(ToString::to_string).collect::<Vec<_>>())? };
    let mut planned = Planned::solve(args, launch, prefill, &sms, Machine { cards: Cards::Measured(cards), sparks, host }, spark_reply::requested())?;
    let transfer = planned.prepare_transfer(main, &ids)?;
    let solved = &planned.admitted.solved;
    planned.publish(args);
    reserve::log_plan(solved, ID);
    record(args, &inventory, &planned)?;

    let working = SparkWorkingSet { rtx_layers: planned.on_cards(), spark_layers: planned.on_sparks(),
        spark_ranks: args.peers.len(), prefill_lanes: 1 };
    let remote = !working.spark_layers.is_empty();
    let admission = remote.then(|| experts::admit_sparks(&view, &planned.launch.bank, &working,
        planned.spark_model()?, &planned.budgets("spark", args.peers.len())?)).transpose()?;
    let start_media = || -> Result<_> {
        let Vision { images, admission: media, preparer, push: tower } =
            media::start(&args.media, &view, &args.native_lib, &library, &ids, &planned.inputs, solved)?;
        if matches!(media.encoder(), Encoder::Local(_)) { push::load_alone_with_media(view.snapshot(), &devices, tower, || Ok(()))?; }
        Ok((images, media, preparer))
    };
    let ((images, media, preparer), (mut engine, mounted)) = match transfer {
        Some(transfer) => {
            // The group starts the Sparks itself, with coordinator streams attached.
            let admission = admission.context("GLM-5.4 push requires Spark admission")?;
            let media = start_media()?;
            let owners = match transfer {
                group::Transfer::Single(rx) => planned.push_engine(rx, admission, &programs, devices.as_slice().try_into()?, &args.peers)?,
                group::Transfer::Pair(rx) => planned.push_engine(rx, admission, &programs, devices.as_slice().try_into()?, &args.peers)?,
            };
            (media, owners)
        }
        None => {
            let checked = experts::check_cards(&view, &planned.launch.bank, &working.rtx_layers, &ids, &planned.budgets("rtx", ids.len())?)?;
            let pending = admission.map(|a| a.start(&args.peers)).transpose()?;
            load_while_admitting(pending, || {
                let media = start_media()?;
                let engine = planned.engine(&programs, &devices)?;
                Ok((media, (engine, experts::mount_cards(&devices, &view, &planned.launch.bank, checked)?)))
            })?
        }
    };
    let health = media.encoder().health_handle();
    let link = remote.then(|| planned.link(args, &library, devices[0])).transpose()?;
    let sizes = planned.sizes()?;
    let mut host = Host::new(&programs, &engine, &planned.launch.dense.cards[0], sizes.prefill.logit_rows, mounted, link)?;
    host.usage = planned.usage(args, &library)?;
    if let Some(draft) = &planned.inputs.draft {
        let drafter = Drafter::start(&library, &programs, &draft.drafter, &engine, &host, |load| push::load_alone(&draft.drafter.snapshot, &devices, load))?;
        host.drafter = Some(drafter);
        let lead = u8::from(draft.drafter.home == DraftHome::Gpu1);
        let placed = if lead == 1 { report::Placement::Remote } else { report::Placement::Whole };
        report::publish(report::admitted(report::Kind::Dflash2, placed, lead, &ids, solved)?);
    }
    memory_report::release_load_staging(&library)?;
    if let Some(dump) = selections { engine.attach_selection_dump(dump)?; }
    if args.decode_graphs {
        engine.record_graphs(&planned.inputs.graph_reserve, Some((planned.launch.bank.sparks, planned.admitted.placement.onboard_layers)))?;
    }
    let window = engine.window_pool(sizes.slots)?;
    let backend = Backend::new(engine, host, window, images, sizes, Memory { plan: solved.clone(), devices: ids.clone() }, args.prefill_packing);
    library.cuda_set_device(ids[0])?;
    run(Runtime { planned: &planned, backend, media, preparer, health, check_usage: &|| memory_report::ready::check_usage(&library, &ids, solved) })
}

/// What a memory report needs to know of this launch.
fn record(args: &EngineArgs, inventory: &RuntimeInventory, planned: &Planned) -> Result<()> {
    use memory_report::ready::hash_file;
    let (shape, solved) = (&planned.launch.shape, &planned.admitted.solved);
    inventory.record(ID, &inventory.gpus.iter().map(|gpu| gpu.free_bytes).collect::<Vec<_>>());
    cuteafd_ffi::memory_ledger::fault::set_inputs(serde_json::json!({ "memory_reconciliation_provenance": {
        "schema_version": 1,
        "family": ID,
        "source_commit": cuteafd_core::build_identity().commit(),
        "source_dirty": cuteafd_core::build_identity().dirty(),
        "toolchain": crate::shared::BUILD_TOOLCHAIN,
        "native_sha256": hash_file(&args.native_lib)?,
        "programs_sha256": hash_file(&args.manifest)?,
        "layout": format!("{} RTX/{} Sparks; context/{}; C{}; pool/{}", shape.gpus, planned.launch.bank.sparks, solved.served_context(), shape.sequences, solved.pool_tokens),
        "devices": inventory.gpus,
        "spark_world": planned.launch.bank.sparks,
        "onboard_layers": planned.admitted.placement.onboard_layers,
        "prefill": solved.decisions.prefill,
        "kv_cache": planned.launch.catalog.cfg.kv_cache.to_string(),
        "graph_basis": { "basis": "bytes", "enabled": args.decode_graphs, "reserve_policy": planned.inputs.graph_reserve },
    }}));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustix::fs::{setxattr, XattrFlags};

    #[test]
    fn all_local_placement_can_mount_but_cannot_form_a_push_group() -> Result<()> {
        use crate::families::glm54::fixture_tests::Deployment;
        use cuteafd_loader_plan::plan::MediaMode;
        let mut deployment = Deployment::new(2, MediaMode::Off)?;
        let planned = &mut deployment.planned;
        assert!(planned.prepare_transfer(push::PushPolicy::Mount, &[0, 1])?.is_none());
        let err = planned.prepare_transfer(push::PushPolicy::Required, &[0, 1]).err().context("accepted all-local push")?;
        assert!(err.to_string().contains("requires routed layers on Sparks"), "{err:#}");
        Ok(())
    }

    #[test]
    fn main_snapshot_requires_cards_and_sparks_only_in_namespace() -> Result<()> {
        let root = tempfile::tempdir()?;
        let snapshot = root.path().join("model");
        std::fs::create_dir(&snapshot)?;
        assert_eq!(main_snapshot(&snapshot, &[0], 0)?, push::PushPolicy::Mount);

        let identity = "user.sparknest.cluster";
        setxattr(root.path(), identity, br#"{"me":"test"}"#, XattrFlags::empty())?;
        assert_eq!(main_snapshot(&snapshot, &[0, 1], 2)?, push::PushPolicy::Required);
        assert!(main_snapshot(&snapshot, &[0, 1], 0).is_err());
        assert_eq!(main_snapshot(&snapshot, &[1], 2)?, push::PushPolicy::Required);
        assert_eq!(main_snapshot(&snapshot, &[0], 4)?, push::PushPolicy::Required);
        assert!(main_snapshot(&snapshot, &[0], 0).is_err());
        let error = main_snapshot(&snapshot, &[0, 1, 2], 2).unwrap_err();
        assert!(error.to_string().contains("requires SparkNest push"), "{error:#}");

        setxattr(root.path(), identity, b"broken", XattrFlags::empty())?;
        let error = main_snapshot(&snapshot, &[0, 1], 2).unwrap_err();
        assert!(matches!(error.downcast_ref(), Some(push::PushStartupError::Namespace { .. })));
        Ok(())
    }
}

mod group;
pub use group::register_push_planner;
