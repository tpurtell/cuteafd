//! From the options to a planned launch, its weights and the check of its memory, for the server and the golden check.
//!
//! [`Planned`] is the one place that decides. It opens the same launch and gathers the same facts as `cuteafd plan --layout`,
//! and everything that is built afterwards takes its sizes, formats and activations from it, never from the options.
use super::{
    draft::Drafter,
    engine::Engine,
    experts::{self, Checked, OnCards},
    host::Host,
    options::EngineArgs,
    owners,
    prefill::Limits,
    prefix::Keep,
    scheduler::{Backend, Media, Memory, Sizes, Snapshots, RequestProcessor},
    weights::{Card, Weights},
    weights_push::{Peers, Routed},
};
use crate::shared::{
    draft::report,
    experts::rtx::push,
    qwen::{scheduler::Prompt, Encoder},
    vision::still::Ready,
    inventory::{pending_code, InventoryPhase, RuntimeInventory},
    experts::rtx::push::PushPolicy,
    memory::{budget, device::Device, weight_arena::DeviceWeightArena},
    memory_report,
    peer_split::probed_device,
    placement::{load_while_admitting, SparkAdmission},
    prefix::{budget::HostBudget, PrefixArgs},
    qwen::scheduler::Backend as _,
    spark_intake::SparkLink,
    spark_start,
};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::media::MediaPreparer;
use cuteafd_engine::media::{EmbeddingCache, MediaAdmission};
use cuteafd_bench::context::{set_resolved_with_default, ResolvedSettings};
use cuteafd_core::{memory_layout::ArenaTag, memory_policy::MemoryPolicy, spark_reply::{self, SparkReplyFormats}};
use cuteafd_ffi::{expert_usage::{ExpertUsage, UsageDevice}, programs::Programs, NativeLibrary};
use cuteafd_loader_io::formats::mapped_preload;
use cuteafd_loader_ling33::{families::ling33::{
    admission::{self, Cards, DraftFacts, FactsRequest, MeasuredCard, TooSmall}, cache::PAGE_ROWS, catalog::{Catalog, Format}, draft::DraftHome, launch::{self, Bank, Launch, LaunchRequest},
    placement::{Admitted, Ling33Inputs}, programs::Purpose, routed, Ling33Config}, plan::ID};
use cuteafd_loader_placement::{
    placement::{reserve, SparkWorkingSet},
    plan::{checkpoint::{Checkpoint, CheckpointView}, fitq_decode::Decode, fitq_prefill::{self, Policy}},
    serving_capacity::{prefill_waves::PrefillPlan, spark_memory},
};
use cuteafd_transport::worker_selection::ModelAdmission;
use std::{net::SocketAddr, sync::Arc};

pub mod group;
pub use group::register_push_planner;
use group::{Pushed, Transfer};

/// What the plan needs to know of the machine, measured before the first weight.
pub struct Machine {
    pub cards: Cards,
    /// Bytes of each Spark.
    pub sparks: Vec<u64>,
    /// Total and available bytes of the host.
    pub host: (u64, u64),
    /// SMs of each card.
    pub sms: Vec<u32>,
}

/// The launch as the memory plan has settled it.
pub struct Planned {
    pub launch: Launch,
    pub inputs: Ling33Inputs,
    pub admitted: Admitted,
    pub prefill: PrefillPlan,
    /// The receivers of the weights, if the snapshot is pushed. Whoever loads takes them.
    pub transfer: Option<Transfer>,
}

/// Checks the package and every program of the launch from their files. `sms` are the SMs of each card.
pub fn open(args: &EngineArgs, view: &CheckpointView, sms: &[u32]) -> Result<(Launch, PrefillPlan)> {
    let catalog = Catalog::open(view)?;
    let codebook = fitq_prefill::declared_codebook(&view.config()?);
    args.exl3_prefill.check_checkpoint(&args.snapshot, ID, codebook)?;
    args.exl3_decode.check_checkpoint(&args.snapshot, ID, codebook)?;
    let (_, sparks) = args.onboard(catalog.cfg.routed_layers().len());
    let prefill = args.prefill(sparks)?;
    let request = LaunchRequest { purpose: Purpose::Serve, programs: &args.manifest, sms, sparks, drafts: args.draft.is_some(), decode_rows: args.resolved_decode_rows()?,
        prefill_rows: prefill.unit_rows.try_into()?, waves: prefill.waves.try_into()?,
        context: launch::context(catalog.cfg.max_position, args.max_context)?, sequences: args.max_sequences,
        kv_cache: args.mla_kv_cache, kda_state: args.kda_state, prefill: args.exl3_prefill, decode: args.exl3_decode };
    Ok((Launch::open(view, Arc::new(catalog), &request)?, prefill))
}

impl Planned {
    /// Admits the launch on `machine`. A snapshot that SparkNest pushes is admitted with the receivers of the push, and an
    /// error on that way ends the start: nothing falls back to the mount.
    pub fn solve(args: &EngineArgs, launch: Launch, prefill: PrefillPlan, machine: Machine, replies: SparkReplyFormats) -> Result<Self> {
        let checkpoint = Checkpoint::open_view(&launch.view)?;
        let inputs = admission::gather(&FactsRequest { checkpoint: &checkpoint, launch: &launch, cards: machine.cards, sparks: machine.sparks,
            explicit_context: args.max_context > 0, pool_tokens: args.pool_tokens, target_pool_tokens: None, vision: args.media.vision,
            vision_replicas: args.media.vision_replicas, media_cache_bytes: args.media.media_cache_bytes, host: machine.host,
            host_cache_bytes: args.host_cache_bytes(), prefix_entries: args.prefix.prefix_cache_entries as u64,
            prefix_mark_budget: args.mark_budget()?, prefix_slots: None, replies, decode_graphs: args.decode_graphs,
            expert_usage: args.expert_usage_reader.configure(args.expert_usage, false).map_err(anyhow::Error::msg)?,
            resident_weight_limit: Some(budget::resident_weight_limit()),
            // Only a launch that names a drafter has one in its plan.
            draft: args.draft.as_deref().map(|snapshot| DraftFacts { snapshot, kv_cache: args.draft_kv_cache, sms: &machine.sms,
                programs: &args.manifest })  })?;
        let (onboard, _) = args.onboard(inputs.routed.len());
        let policy = group::route(launch.view.snapshot(), launch.shape.gpus)?;
        // A push replaces the reader of the mount, so a pushed launch need not fit with that.
        let inputs = if policy == PushPolicy::Required { inputs.without_reader() } else { inputs };
        let admitted = admission::admit(&launch, &inputs, onboard, replies).map_err(|error| match error.downcast::<TooSmall>() {
            Ok(small) => anyhow::anyhow!("Ling-3.3 does not fit: {small}. {}", small.remedy),
            Err(error) => error,
        })?;
        let (inputs, admitted, transfer) = match group::admit_transfer(policy, &launch, &inputs, &admitted)? {
            Some(Pushed { inputs, admitted, transfer }) => (inputs, admitted, Some(transfer)),
            None => (inputs, admitted, None),
        };
        Ok(Self { launch, inputs, admitted, prefill, transfer })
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

    /// The boundaries at which the drafter reads the target.
    pub fn taps(&self) -> &[usize] { self.inputs.draft.as_ref().map_or(&[], |draft| draft.drafter.taps.boundaries()) }

    /// Tokens the drafter offers for a step.
    pub fn drafts(&self) -> Option<usize> { self.inputs.draft.as_ref().map(|draft| draft.drafter.config.drafts_per_proposal()) }

    /// Record pages of every MLA layer.
    pub fn pages(&self) -> Result<usize> { Ok(usize::try_from(self.admitted.placement.pool_tokens)? / PAGE_ROWS) }

    pub fn sizes(&self) -> Result<Sizes> {
        let shape = &self.launch.shape;
        Ok(Sizes { slots: shape.sequences, decode_rows: shape.decode_rows, context: self.admitted.solved.served_context().try_into()?,
            prefill: Limits { rows: shape.prefill_rows, waves: shape.waves, logit_rows: shape.logit_rows() }, marks: self.inputs.mark_slots,
            host_bytes: self.inputs.host_prefix.quota_bytes })
    }

    /// The options of the prefix cache with the memory that the plan gave it.
    pub fn prefix(&self, args: &PrefixArgs) -> PrefixArgs {
        PrefixArgs { host_cache_bytes: HostBudget::Bytes(self.inputs.host_prefix.quota_bytes), ..args.clone() }
    }

    fn open_engine<'a>(&self, programs: &'a Programs<'a>, devices: &[Device<'a>],
        load: impl FnMut(usize, Device<'a>) -> Result<Weights<'a>>) -> Result<Engine<'a>> {
        let (sizes, mut load) = (self.sizes()?, load);
        Engine::open(programs, devices, &self.launch, self.pages()?, sizes.slots, sizes.marks, self.taps(), |gpu, device, _| load(gpu, device))
    }

    /// The engine as planned on `devices`, with the dense weights read through the mount.
    pub fn mounted<'a>(&self, programs: &'a Programs<'a>, devices: &[Device<'a>]) -> Result<Engine<'a>> {
        ensure!(self.transfer.is_none(), "Ling-3.3's plan is for pushed weights");
        let admitted = self.launch.card_staging_bytes()?;
        self.open_engine(programs, devices, |gpu, device| {
            let card = Card::of(&self.launch, gpu);
            let arena = DeviceWeightArena::new(device, card.arena.clone(), ArenaTag::weights("ling33/weights"))?;
            Weights::load(device, &card, &arena, admitted)
        })
    }

    /// The engine as planned on `devices`, with everything pushed in one group: the dense weights, and the experts of the
    /// cards and of `peers`. Returns each card's experts as they arrived.
    pub fn pushed<'a, const N: usize>(&self, receivers: group::Receivers<N>, peers: Peers, programs: &'a Programs<'a>,
        devices: [Device<'a>; N]) -> Result<(Engine<'a>, Vec<Routed<'a>>)> {
        let mut delivered = receivers.deliver(&self.launch, peers, devices)?.into_iter();
        let mut experts = Vec::new();
        let engine = self.open_engine(programs, &devices, |gpu, _| {
            let card = delivered.next().with_context(|| format!("Ling-3.3's push has nothing for card {gpu}"))?;
            experts.push(card.routed);
            Ok(card.weights)
        })?;
        Ok((engine, experts))
    }

    /// What the coordinator asks of every Spark: the calls and executions that the plan charged them for.
    fn spark_model(&self) -> Result<ModelAdmission> {
        let shape = &self.launch.shape;
        spark_start::model(routed::GEOMETRY, shape.most_rows(),
            self.launch.spark_executions()?)
    }

    /// The admission of `peers` for the layers the plan left to them, from the package's headers. None if it left none.
    pub fn admit_sparks(&self, peers: &[SocketAddr]) -> Result<Option<SparkAdmission>> {
        let working = SparkWorkingSet { rtx_layers: self.on_cards(), spark_layers: self.on_sparks(), spark_ranks: peers.len(), prefill_lanes: 1 };
        if working.spark_layers.is_empty() { return Ok(None); }
        ensure!(!peers.is_empty(), "Ling-3.3's plan leaves layers {:?} to Sparks that this launch does not have", working.spark_layers);
        let launch = &self.launch;
        let budgets = budget::available(&self.admitted.solved, "spark", peers.len())?;
        match &launch.bank {
            Bank::Fitq(bank) => experts::admit_sparks(&launch.view, &launch.catalog.cfg, bank, &working, self.spark_model()?, &budgets),
            Bank::Fp8(bank) => experts::fp8::admit_sparks(&launch.view, bank, &working, self.spark_model()?, &budgets),
        }.map(Some)
    }

    /// The link to `peers`, whose experts are loaded, on the first card.
    fn link<'a>(&self, peers: &[SocketAddr], library: &'a Arc<NativeLibrary>, device: Device<'a>) -> Result<SparkLink<'a>> {
        let cfg = &self.launch.catalog.cfg;
        let link = self.inputs.links.first().context("Ling-3.3's plan has no link to the Sparks")?.clone();
        spark_start::link(library, device, peers, link, self.launch.shape.most_rows(), cfg.hidden, cfg.topk)
    }

    /// The loaded launch, ready for its first step. `experts`: by card what is on it, `link`: to the Sparks with the rest.
    fn backend<'a>(&self, args: &EngineArgs, library: &'a NativeLibrary, programs: &'a Programs<'a>, engine: Engine<'a>,
        experts: OnCards<'a>, link: Option<SparkLink<'a>>, still: Option<super::media::StillProcessor>) -> Result<Backend<'a, RequestProcessor, Keep>> {
        let (sizes, cfg) = (self.sizes()?, &self.launch.catalog.cfg);
        let mut host = Host::new(programs, &engine, &self.launch.dense.cards[0], sizes.prefill.logit_rows, experts, link)?;
        // Card 0 routes for both.
        host.usage = self.inputs.expert_usage.clone().map(|geometry| ExpertUsage::new(library, geometry,
            &[UsageDevice { logical: 0, cuda: args.device }], args.expert_usage_reader.clone())).transpose()?;
        memory_report::release_load_staging(library)?;
        let table = engine.index_table()?;
        let media = RequestProcessor { still, vocab: cfg.vocab.try_into()?, hidden: cfg.hidden };
        let memory = Memory { plan: self.admitted.solved.clone(), devices: args.devices() };
        // After the target's upload bank is gone: the drafter's mounted load grows the one that stays.
        let devices = engine.gpus.iter().map(|gpu| gpu.stream.device).collect::<Vec<_>>();
        let drafter = self.inputs.draft.as_ref().map(|draft| Drafter::start(library, programs, &draft.drafter, &engine, &host,
            |load| push::load_alone(&draft.drafter.snapshot, &devices, load))).transpose().context("Ling-3.3's drafter")?;
        let mut backend = Backend::new(engine, host, table, media, Keep, sizes, memory, args.prefill_packing);
        if let (Some(drafter), Some(draft)) = (drafter, &self.inputs.draft) {
            backend.attach_drafter(drafter);
            let (lead, placed) = match draft.drafter.home { DraftHome::Gpu0 => (0, report::Placement::Whole), DraftHome::Gpu1 => (1, report::Placement::Remote) };
            report::publish(report::admitted(report::Kind::Dspark, placed, lead, &args.devices(), &self.admitted.solved)?);
        }
        if args.decode_graphs { backend.record_graphs(&self.inputs.graph_reserve)?; }
        Ok(backend)
    }

    /// Says what this launch runs, and records it for the server's reports.
    pub fn publish(&self, args: &EngineArgs) {
        let (shape, placement) = (&self.launch.shape, &self.admitted.placement);
        for (phase, Decode { core, routed }) in self.launch.activations().into_iter().flatten() {
            let bits = |policy: Policy| if policy.is_int8() { "INT8" } else { "16 bits, as asked for" };
            tracing::info!(phase, core = %core, experts = %routed, "Ling-3.3 activations in {phase}: dense core {}, routed experts {}; LM head 16 bits",
                bits(core), bits(routed));
        }
        if self.launch.bank.fp8().is_some() {
            tracing::info!("Ling-3.3 runs the FP8 weights of the vendor's checkpoint as they are stored");
        }
        tracing::info!(cards = ?self.on_cards(), sparks = ?self.on_sparks(), pool_tokens = placement.pool_tokens, context = self.admitted.solved.served_context(),
            kv = %self.launch.kv_cache, kda_state = self.launch.kda_state.label(), decode_rows = shape.decode_rows, prefill_rows = shape.prefill_rows,
            prefill_waves = shape.waves, decode_graphs = args.decode_graphs, pushed = self.transfer.is_some(), "Ling-3.3 launch");
        ResolvedSettings::prefill(self.prefill)
            .value("decode-rows", shape.decode_rows)
            .value("decode-graphs", args.decode_graphs)
            .value("max-context-tokens", self.admitted.solved.served_context())
            .value("mla-kv-cache", self.launch.kv_cache)
            .value("kda-state", self.launch.kda_state.label())
            .value("speculator", if self.inputs.draft.is_some() { "dspark" } else { "off" })
            .value("prefix-cache-entries", args.prefix.prefix_cache_entries)
            .publish();
        ResolvedSettings::placement(placement).publish();
        cuteafd_bench::context::set_kv(placement.pool_tokens, placement.max_pool_tokens_no_onboard, placement.pool_tokens / PAGE_ROWS as u64,
            &self.launch.kv_cache.to_string(), self.inputs.host_prefix.quota_bytes);
        for (name, (_, runs)) in ["exl3-prefill", "exl3-decode"].into_iter().zip(self.launch.activations().into_iter().flatten()) {
            set_resolved_with_default(name, &runs.to_string(), &Policy::Int8.to_string());
        }
    }

    /// What a memory report needs to know of this launch.
    pub fn record(&self, args: &EngineArgs, inventory: &RuntimeInventory) -> Result<()> {
        use memory_report::ready::hash_file;
        let (shape, solved) = (&self.launch.shape, &self.admitted.solved);
        inventory.record(ID, &inventory.gpus.iter().map(|gpu| gpu.free_bytes).collect::<Vec<_>>());
        cuteafd_ffi::memory_ledger::fault::set_inputs(serde_json::json!({ "memory_reconciliation_provenance": {
            "schema_version": 1,
            "family": ID,
            "source_commit": cuteafd_core::build_identity().commit(),
            "source_dirty": cuteafd_core::build_identity().dirty(),
            "toolchain": crate::shared::BUILD_TOOLCHAIN,
            "native_sha256": hash_file(&args.native_lib)?,
            "programs_sha256": hash_file(&args.manifest)?,
            "layout": format!("{} RTX/{} Sparks; context/{}; C{}; pool/{}", shape.gpus, self.launch.bank.sparks(), solved.served_context(), shape.sequences, solved.pool_tokens),
            "devices": inventory.gpus,
            "spark_world": self.launch.bank.sparks(),
            "onboard_layers": self.admitted.placement.onboard_layers,
            "weights": if self.transfer.is_some() { "push" } else { "mount" },
            "prefill": solved.decisions.prefill,
            "kv_cache": self.launch.kv_cache.to_string(),
            "kda_state": self.launch.kda_state.label(),
            "graph_basis": { "basis": "bytes", "enabled": args.decode_graphs, "reserve_policy": self.inputs.graph_reserve },
        }}));
        Ok(())
    }
}

/// Runs a first step, after which everything a step allocates is there, and compares what the launch holds with its plan:
/// nothing missing, nothing more, every size as planned. `held` layers have their experts on the cards.
pub fn check_memory<'a, M: Media, X: Snapshots<'a>>(backend: &Backend<'a, M, X>, held: usize) -> Result<()> {
    backend.engine().at_start(|| backend.first_step()).context("Ling-3.3's first step")?;
    let memory = backend.memory();
    let experts = owners::experts(&memory.devices, held, |inventory| backend.host().card_receipts(inventory))?;
    owners::check([backend.owners()?, experts].concat(), backend.draft_receipts()?, &memory.plan, &memory.devices)
}

/// A launch that is ready to run.
pub struct Runtime<'r, 'a> {
    pub planned: &'r Planned,
    pub backend: Backend<'a, RequestProcessor, Keep>,
    pub media: MediaAdmission<Prompt, super::media::ClipEncoder>,
    pub preparer: Option<Arc<MediaPreparer>>,
    /// Compares the memory in use on the cards with the plan.
    pub(super) check_usage: &'r dyn Fn() -> Result<()>,
}

impl Planned {
    // Serving lends the scheduler the media queue mutably, so its ready callback
    // and the golden checks share this gate without borrowing the entire runtime.
    pub(super) fn check_ready(&self, backend: &Backend<'_, RequestProcessor, Keep>, check_usage: &dyn Fn() -> Result<()>) -> Result<()> {
        check_memory(backend, self.on_cards().len())?;
        check_usage()
    }
}

impl Runtime<'_, '_> {
    /// What has to hold before the first request: a first step runs, the launch holds exactly what was planned, and the
    /// cards have no more in use than that.
    pub fn check_ready(&self) -> Result<()> {
        self.planned.check_ready(&self.backend, self.check_usage)
    }

    /// As [`Self::check_ready`], for a run without the scheduler. That one has opened the prefix cache before it checks, and
    /// the plan has the cache's marks on the cards.
    pub fn check_ready_alone(&self, prefix: &PrefixArgs) -> Result<()> {
        // The cache goes before the family it is over.
        let (_family, _cache) = self.backend.prefix_cache(&self.planned.prefix(prefix), self.backend.sizes().slots)?;
        self.check_ready()
    }
}

/// Sends the admission to `peers`. A Spark that can't be reached ends the start here, before the cards load the text model. The vision tower may already be loaded.
fn start_sparks(admission: SparkAdmission, peers: &[SocketAddr]) -> Result<crate::shared::placement::PendingSparkAdmission> {
    // Every Spark is connected before the first request goes out, and a worker whose coordinator goes stops loading.
    admission.start(peers).with_context(|| format!("Ling-3.3 could not start its Sparks {peers:?}. The cards have not started loading the text model, \
        and no Spark goes on loading for this start"))
}

/// Loads the cards through the mount while the Sparks, if `admission` has any, read their layers through their own.
/// The cards' weights stay with `load`'s result until every Spark has reported what was planned.
fn mounted_with_sparks<T>(admission: Option<SparkAdmission>, peers: &[SocketAddr], load: impl FnOnce() -> Result<T>) -> Result<T> {
    let Some(admission) = admission else { return load() };
    let pending = start_sparks(admission, peers)?;
    load_while_admitting(Some(pending), load).context("Ling-3.3 failed while its cards and Sparks were loading. The cards are released. \
        A Spark that was still loading stops and its worker ends; one that was ready keeps its layers until it is stopped (./stop.sh)")
}

/// The engine with pushed weights, and each card's experts out of what arrived for them.
fn pushed<'a, const N: usize>(planned: &Planned, receivers: group::Receivers<N>, peers: Peers, programs: &'a Programs<'a>, devices: &[Device<'a>],
    checked: Checked) -> Result<(Engine<'a>, OnCards<'a>)> {
    let (engine, routed) = planned.pushed(receivers, peers, programs, devices.try_into()?)?;
    Ok((engine, experts::adopt(devices, &planned.launch.view, &planned.launch.bank, checked, routed)?))
}

/// Every refusal that needs no card, before the library is loaded and a card is touched. Returns the Sparks that count,
/// those that can hold expert layers, with the bytes of each: peers of a launch with every layer on the cards are not started.
fn check_on_host<'p>(args: &'p EngineArgs, view: &CheckpointView, replies: SparkReplyFormats) -> Result<(&'p [SocketAddr], Vec<u64>)> {
    let cfg = Ling33Config::from_hf(&view.config()?)?;
    let (_, sparks) = args.onboard(cfg.routed_layers().len());
    // The vendor's FP8 checkpoint has replies in every format.
    let format = Format::of(view);
    Bank::check_sparks(format, sparks)?;
    if format == Format::Fitq2 { routed::check_replies(sparks, args.exl3_prefill, replies)?; }
    group::route(view.snapshot(), args.devices().len())?;
    if sparks == 0 {
        if !args.peers.is_empty() {
            tracing::info!(peers = ?args.peers, "Ling-3.3 starts without its Sparks: RTX_EXPERT_LAYERS puts every expert layer on the cards");
        }
        return Ok((&[], Vec::new()));
    }
    let bytes = spark_memory::runtime_bytes(&args.peers.iter().map(ToString::to_string).collect::<Vec<_>>())
        .context("Ling-3.3 needs the memory of every Spark before it plans")?;
    Ok((&args.peers, bytes))
}

/// Plans the launch, loads it by the snapshot's route and hands it to `run`.
pub fn with_runtime<T>(args: &EngineArgs, run: impl for<'r, 'a> FnOnce(Runtime<'r, 'a>) -> Result<T>) -> Result<T> {
    let view = args.attention.selected_view.clone().map_or_else(|| args.attention.select(&args.snapshot), Ok)?;
    args.attention.validate_view(&view)?;
    crate::cli::publish_core_view(&view);
    cuteafd_bench::context::set_family(ID);
    // Both activations have experts of one size, so the process's geometry is that of either.
    if let Err(other) = cuteafd_core::set_expert_geometry(routed::GEOMETRY) {
        ensure!(other == routed::GEOMETRY, "this process already runs experts of {other:?}");
    }
    let replies = spark_reply::requested();
    let (peers, sparks) = check_on_host(args, &view, replies)?;
    let ids = args.devices();
    let host = mapped_preload::host_memory_before_process()?;
    // SAFETY: the build's own library. It is dropped after everything that was made with it.
    let library = Arc::new(unsafe { NativeLibrary::load(&args.native_lib)? });
    let devices = ids.iter().map(|&id| Device { library: &library, id }).collect::<Vec<_>>();
    let sms = devices.iter().map(|device| device.run(|| Ok(u32::try_from(library.sm_count()?)?))).collect::<Result<Vec<_>>>()?;
    if let [first, second] = ids[..] {
        ensure!(probed_device(&library, first, Some(second))? == Some(second), "Ling-3.3 on two cards needs peer access between cards {first} and {second}");
    }
    let (launch, prefill) = open(args, &view, &sms)?;
    let programs = devices[0].run(|| Ok(library.programs()?.with_manifest_for_sms(&args.manifest, sms[0] as usize)?))?;
    // By card: the drafter's programs are code of its home card.
    let rings = args.draft.as_ref().map(|_| args.draft_kv_cache);
    // The library's own entries of the drafter, before a weight is read: `load_matching` passes over a missing one.
    if let Some(rings) = rings { cuteafd_ffi::ling33_draft::Ling33Draft::validate(&programs, rings).context("the drafter's programs")?; }
    let wanted = (0..ids.len()).map(|gpu| launch.program_set_on(gpu, rings)).collect::<Result<Vec<_>>>()?;
    let inventory = RuntimeInventory::measure(&library, &ids, InventoryPhase::PreWeight, |id| {
        let wanted = &ids.iter().zip(&wanted).find(|(&card, _)| card == id).context("programs for a card that is not the launch's")?.1.names;
        let (loaded, skipped) = programs.load_matching(|name| wanted.iter().any(|wanted| wanted == name))?;
        tracing::info!(device = id, loaded, skipped, "Ling-3.3 programs loaded");
        if ids.len() == 2 { library.peer_exchange_initialize()?; }
        Ok(())
    })?;
    let policy = MemoryPolicy::current();
    let cards = inventory.gpus.iter().enumerate().map(|(rank, gpu)| Ok(MeasuredCard { physical: gpu.total_bytes, limit: policy.gpu_cap_bytes(gpu.total_bytes),
        free: gpu.free_bytes, pending_code: pending_code(&library, gpu.device, rank, ids.len() == 2, ID, launch.bank.label(), &wanted[rank])? })).collect::<Result<_>>()?;
    let mut planned = Planned::solve(args, launch, prefill, Machine { cards: Cards::Measured(cards), sparks, host, sms }, replies)?;
    let solved = planned.admitted.solved.clone();
    planned.publish(args);
    reserve::log_plan(&solved, ID);
    planned.record(args, &inventory)?;

    let held = planned.on_cards();
    // Both from headers only: nothing is loaded anywhere before every card and every Spark has been checked.
    let checked = experts::check(&view, &planned.launch.catalog.cfg, &planned.launch.bank, &held, &ids, &budget::available(&solved, "rtx", ids.len())?)?;
    let admission = planned.admit_sparks(peers)?;
    let remote = admission.is_some();
    if !remote && !peers.is_empty() {
        tracing::info!(?peers, "Ling-3.3 starts without its Sparks: the plan has room for every expert layer on the cards");
    }
    let transfer = planned.transfer.take();
    let to_sparks = |admission: Option<SparkAdmission>| admission.map_or(Peers::None, |admission| Peers::Sparks { admission, peers });
    // Check the vision peers and start the admitted tower before asking any Spark to load
    // experts. Its push staging is sequential with the engine's, as charged by group::price.
    let tower = planned.inputs.vision.as_ref();
    let Ready { push: contribution, encoder, preparer, cache_bytes } = Ready::load(
        &args.media, view.snapshot(), &args.native_lib, &library, &ids, tower.and_then(|t| t.admitted(&solved)),
        cuteafd_loader_io::media::ImageFamily::LingStill, tower.map_or(0, |t| t.media_cache))
        .context("Ling-3.3 vision setup before loading experts (for text only use --vision off)")?;
    // Only a local encoder contributes receivers. A remote encoder loads its own snapshot,
    // and disabled vision has no weights, so both return an empty contribution.
    if matches!(encoder, Encoder::Local(_)) {
        push::load_alone_with_media(view.snapshot(), &devices, contribution, || Ok(()))?;
    }
    let still = preparer.map(|p| super::media::StillProcessor::bind_shared(view.snapshot(), p)).transpose()?;
    let encoder = super::media::ClipEncoder::new(encoder, still.as_ref());
    let mut media = MediaAdmission::new(EmbeddingCache::new(cache_bytes), encoder, args.max_sequences);
    media.set_encode_limits(cuteafd_loader_io::V41_MAX_IMAGES, usize::MAX);
    media.set_temporal_limit(super::media::VideoPolicy::Flash33.max_frames() / 2);
    let (engine, experts) = match transfer {
        Some(group::Transfer::Single(receivers)) => pushed(&planned, receivers, to_sparks(admission), &programs, &devices, checked)?,
        Some(group::Transfer::Pair(receivers)) => pushed(&planned, receivers, to_sparks(admission), &programs, &devices, checked)?,
        None => mounted_with_sparks(admission, peers, || {
            let engine = planned.mounted(&programs, &devices)?;
            Ok((engine, experts::mount(&devices, &view, &planned.launch.bank, checked)?))
        })?,
    };
    let preparer = still.as_ref().map(|processor| processor.preparer());
    // Its sessions open on workers that have their experts, so it comes after the admission.
    let link = remote.then(|| planned.link(peers, &library, devices[0])).transpose()?;
    let backend = planned.backend(args, &library, &programs, engine, experts, link, still)?;
    library.cuda_set_device(ids[0])?;
    run(Runtime { planned: &planned, backend, media, preparer, check_usage: &|| memory_report::ready::check_usage(&library, &ids, &solved) })
}

#[cfg(test)]
#[path = "startup_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "startup/memory_tests.rs"]
mod memory_tests;

#[cfg(test)]
#[path = "startup/sparks_tests.rs"]
mod sparks_tests;

#[cfg(test)]
#[path = "startup/fp8_tests.rs"]
mod fp8_tests;

#[cfg(test)]
#[path = "startup/programs_dev_tests.rs"]
mod programs_dev_tests;
