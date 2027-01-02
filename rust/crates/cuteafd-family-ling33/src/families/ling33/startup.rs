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
    experts::cache::PartialExpertCache,
    draft::report,
    experts::rtx::push,
    qwen::{scheduler::Prompt, Encoder},
    vision::still::Ready,
    experts::rtx::push::PushPolicy,
    fitq2, inventory::RuntimeInventory,
    memory::{budget, device::Device, weight_arena::DeviceWeightArena},
    memory_report,
    placement::{load_while_admitting, SparkAdmission},
    prefix::{budget::HostBudget, PrefixArgs},
    qwen::scheduler::Backend as _,
    spark_intake::SparkLink,
    spark_start,
};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::media::MediaPreparer;
use cuteafd_engine::media::{EmbeddingCache, MediaAdmission};
use cuteafd_bench::context::ResolvedSettings;
use cuteafd_core::{memory_layout::ArenaTag, spark_reply::{self, SparkReplyFormats}};
use cuteafd_ffi::{expert_usage::{ExpertUsage, UsageDevice}, programs::Programs, NativeLibrary};
use cuteafd_loader_ling33::{families::ling33::{
    admission::{self, Cards, DraftFacts, FactsRequest, TooSmall}, cache::PAGE_ROWS, catalog::{Catalog, Format}, draft::DraftHome, launch::{self, Bank, Launch, LaunchRequest},
    placement::{Admitted, Ling33Inputs}, programs::Purpose, routed, Ling33Config}, plan::ID};
use cuteafd_loader_placement::{
    placement::{reserve, SparkWorkingSet},
    plan::{checkpoint::{Checkpoint, CheckpointView}, fitq_prefill},
    serving_capacity::{prefill_waves::PrefillPlan, spark_memory},
};
use cuteafd_transport::worker_selection::ModelAdmission;
use std::{net::SocketAddr, sync::Arc};

pub mod group;
pub use group::register_push_planner;
use group::{Pushed, Transfer};

/// What the plan needs to know of the machine, measured before the first weight.
#[derive(Clone)]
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
    /// Finalized `#1519` Spark KV-tier vault plan converged with `inputs.kv_tier_host` and
    /// `admitted.solved` BEFORE publishing or allocation (`None` when `KV_TIER` does not use Spark).
    pub spark_kv_plan: Option<cuteafd_core::remote_arena::SparkKvTierPlan>,
}

/// Checks the package and every program of the launch from their files. `sms` are the SMs of each card.
pub fn open(args: &EngineArgs, view: &CheckpointView, sms: &[u32]) -> Result<(Launch, PrefillPlan)> {
    let checkpoint = (view.fitq2().is_none()).then(|| Checkpoint::open_view(view)).transpose()?;
    let catalog = Arc::new(match &checkpoint {
        Some(cp) => Catalog::of(cp)?,
        None => Catalog::open(view)?,
    });
    open_with_opened(args, view, checkpoint.as_ref(), None, catalog, sms)
}

pub(super) fn open_with_opened(
    args: &EngineArgs,
    view: &CheckpointView,
    checkpoint: Option<&Checkpoint>,
    fp8_tensors: Option<&cuteafd_loader_placement::formats::fp8_experts::Fp8ExpertTensors>,
    catalog: Arc<Catalog>,
    sms: &[u32],
) -> Result<(Launch, PrefillPlan)> {
    let codebook = fitq_prefill::declared_codebook(&view.config()?);
    args.exl3_prefill.check_checkpoint(&args.snapshot, ID, codebook)?;
    args.exl3_decode.check_checkpoint(&args.snapshot, ID, codebook)?;
    let (_, sparks) = args.onboard(catalog.cfg.routed_layers().len());
    let prefill = args.prefill(sparks)?;
    let request = LaunchRequest { purpose: Purpose::Serve, programs: &args.manifest, sms, sparks, drafts: args.draft.is_some(), decode_rows: args.resolved_decode_rows()?,
        prefill_rows: prefill.unit_rows.try_into()?, waves: prefill.waves.try_into()?,
        context: launch::context(catalog.cfg.max_position, args.max_context)?, sequences: args.max_sequences,
        kv_cache: args.mla_kv_cache, kda_state: args.kda_state, prefill: args.exl3_prefill, decode: args.exl3_decode };
    Ok((Launch::open_with_checkpoint_and_fp8(view, checkpoint, fp8_tensors, catalog, &request)?, prefill))
}

impl Planned {
    /// Admits the launch on `machine`. A snapshot that SparkNest pushes is admitted with the receivers of the push, and an
    /// error on that way ends the start: nothing falls back to the mount.
    pub fn solve(args: &EngineArgs, launch: Launch, prefill: PrefillPlan, machine: Machine, replies: SparkReplyFormats) -> Result<Self> {
        Self::solve_with_checkpoint(args, launch, prefill, machine, replies, None, None)
    }

    pub(super) fn solve_with_checkpoint(
        args: &EngineArgs,
        launch: Launch,
        prefill: PrefillPlan,
        machine: Machine,
        replies: SparkReplyFormats,
        checkpoint: Option<&Checkpoint>,
        fp8_tensors: Option<&cuteafd_loader_placement::formats::fp8_experts::Fp8ExpertTensors>,
    ) -> Result<Self> {
        let without_drafter = args.draft.is_some().then(|| (launch.view.clone(), Arc::clone(&launch.catalog), machine.clone()));
        Self::settle(args, launch, prefill, machine, replies, checkpoint).map_err(|error| {
            let error = admission::name_the_way_out(error, || {
                without_drafter.is_some_and(|(view, catalog, machine)| {
                    Self::without_drafter_with_opened(args, &view, checkpoint, fp8_tensors, catalog, machine, replies).is_ok()
                })
            });
            match error.downcast::<TooSmall>() {
                Ok(small) => anyhow::anyhow!("Ling-3.3 does not fit: {small}. {}", small.remedy),
                Err(error) => error,
            }
        })
    }

    /// The launch as `SPECULATOR=off` plans it. The cards were measured with the drafter's programs on them, which take a little.
    #[cfg(test)]
    fn without_drafter(args: &EngineArgs, view: &CheckpointView, machine: Machine, replies: SparkReplyFormats) -> Result<Self> {
        let checkpoint = (view.fitq2().is_none()).then(|| Checkpoint::open_view(view)).transpose()?;
        let catalog = Arc::new(match &checkpoint {
            Some(cp) => Catalog::of(cp)?,
            None => Catalog::open(view)?,
        });
        Self::without_drafter_with_opened(args, view, checkpoint.as_ref(), None, catalog, machine, replies)
    }

    fn without_drafter_with_opened(
        args: &EngineArgs,
        view: &CheckpointView,
        checkpoint: Option<&Checkpoint>,
        fp8_tensors: Option<&cuteafd_loader_placement::formats::fp8_experts::Fp8ExpertTensors>,
        catalog: Arc<Catalog>,
        machine: Machine,
        replies: SparkReplyFormats,
    ) -> Result<Self> {
        let args = EngineArgs { draft: None, ..args.clone() };
        let (launch, prefill) = open_with_opened(&args, view, checkpoint, fp8_tensors, catalog, &machine.sms)?;
        Self::settle(&args, launch, prefill, machine, replies, checkpoint)
    }

    fn settle(
        args: &EngineArgs,
        launch: Launch,
        prefill: PrefillPlan,
        machine: Machine,
        replies: SparkReplyFormats,
        checkpoint: Option<&Checkpoint>,
    ) -> Result<Self> {
        let owned_checkpoint;
        let checkpoint = match checkpoint {
            Some(cp) => cp,
            None => {
                owned_checkpoint = Checkpoint::open_view(&launch.view)?;
                &owned_checkpoint
            }
        };
        let kv_tier_mode = args.prefix.kv_tier.into_plan_mode();
        let explicit_host_budget = matches!(args.prefix.host_cache_bytes, HostBudget::Bytes(_));
        let inputs = admission::gather(&FactsRequest { checkpoint: &checkpoint, launch: &launch, cards: machine.cards, sparks: machine.sparks,
            explicit_context: args.max_context > 0, pool_tokens: args.pool_tokens, target_pool_tokens: None, vision: args.media.vision,
            vision_replicas: args.media.vision_replicas, media_cache_bytes: args.media.media_cache_bytes, host: machine.host,
            host_cache_bytes: args.host_cache_bytes(), prefix_entries: args.prefix.prefix_cache_entries as u64,
            prefix_mark_budget: args.mark_budget()?, prefix_slots: None,
            prefix_min_tokens: Some(args.prefix.prefix_cache_min_tokens as u64), replies, decode_graphs: args.decode_graphs,
            expert_usage: args.expert_usage_reader.configure(args.expert_usage, false).map_err(anyhow::Error::msg)?,
            resident_weight_limit: Some(budget::resident_weight_limit()),
            // Only a launch that names a drafter has one in its plan.
            draft: args.draft.as_deref().map(|snapshot| DraftFacts { snapshot, kv_cache: args.draft_kv_cache, sms: &machine.sms,
                programs: &args.manifest }),
            kv_tier: kv_tier_mode })?;
        let (onboard, _) = args.onboard(inputs.routed.len());
        let policy = group::route(launch.view.snapshot(), launch.shape.gpus)?;
        // A push replaces the reader of the mount, so a pushed launch need not fit with that.
        let base_inputs = if policy == PushPolicy::Required { inputs.without_reader() } else { inputs };
        let swap = admission::ExpertSwapOptions {
            boundary: args.expert_swap_boundary,
            budget_bytes: args.expert_static_budget_bytes,
            ranking: args.load_expert_static_ranking()?,
            saved_use: args.saved_use.clone(),
            prefill_on_card: args.expert_prefill_on_card,
        };
        let run_admit = |refined: Ling33Inputs| -> Result<(Ling33Inputs, Admitted, Option<Transfer>)> {
            // Reset any prior push-priced or partial-cache-mutated fields on refinement so
            // `admit_with_boundary` and `admit_transfer` always solve from clean base inputs.
            let mut candidate = base_inputs.clone();
            candidate.kv_tier_host = refined.kv_tier_host;
            candidate.host_prefix.quota_bytes = refined.host_prefix.quota_bytes;
            candidate.push = None;
            let (inputs, admitted) = admission::admit_with_boundary(&launch, candidate, onboard, replies, &swap)?;
            match group::admit_transfer(policy, &launch, &inputs, &admitted)? {
                Some(Pushed { inputs, admitted, transfer }) => Ok((inputs, admitted, Some(transfer))),
                None => Ok((inputs, admitted, None)),
            }
        };
        let (inputs, admitted, transfer) = run_admit(base_inputs.clone())?;
        let (inputs, admitted, transfer, spark_kv_plan) = admission::finalize_kv_tier_host_with_readmit(
            inputs,
            admitted,
            transfer,
            kv_tier_mode,
            explicit_host_budget,
            None,
            run_admit,
        )?;
        Ok(Self { launch, inputs, admitted, prefill, transfer, spark_kv_plan })
    }

    /// Physical layers whose experts are on the cards.
    pub fn on_cards(&self) -> Vec<usize> { fitq2::layers(&self.inputs.routed, self.admitted.placement.onboard_layers, true) }
    pub fn on_sparks(&self) -> Vec<usize> { fitq2::layers(&self.inputs.routed, self.admitted.placement.onboard_layers, false) }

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
            host_bytes: self.inputs.raw_host_quota_bytes })
    }

    /// The options of the prefix cache with the memory that the plan gave it.
    pub fn prefix(&self, args: &PrefixArgs) -> PrefixArgs {
        PrefixArgs { host_cache_bytes: HostBudget::Bytes(self.inputs.raw_host_quota_bytes), ..args.clone() }
    }

    pub(super) fn open_engine<'a>(&self, programs: &'a Programs<'a>, devices: &[Device<'a>],
        load: impl FnMut(usize, Device<'a>) -> Result<Weights<'a>>) -> Result<Engine<'a>> {
        let (sizes, mut load) = (self.sizes()?, load);
        Engine::open_with_dmabuf(programs, devices, &self.launch, self.pages()?, sizes.slots, sizes.marks, self.taps(), self.inputs.dmabuf_kv, |gpu, device, _| load(gpu, device))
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
    fn link<'a>(
        &self,
        peers: &[SocketAddr],
        library: &'a Arc<NativeLibrary>,
        device: Device<'a>,
        masked_routes: bool,
        route_observer: Option<Arc<crate::shared::experts::cache::WaveRouteObserver>>,
    ) -> Result<SparkLink<'a>> {
        let cfg = &self.launch.catalog.cfg;
        let link = self.inputs.links.first().context("Ling-3.3's plan has no link to the Sparks")?.clone();
        spark_start::link_with_cache(
            library,
            device,
            peers,
            link,
            self.launch.shape.most_rows(),
            cfg.hidden,
            cfg.topk,
            masked_routes,
            route_observer,
        )
    }

    /// The loaded launch, ready for its first step. `experts`: by card what is on it, `link`: to the Sparks with the rest.
    #[cfg(test)]
    fn backend<'a>(&self, args: &EngineArgs, library: &'a NativeLibrary, programs: &'a Programs<'a>, engine: Engine<'a>,
        experts: OnCards<'a>, link: Option<SparkLink<'a>>, still: Option<super::media::StillProcessor>) -> Result<Backend<'a, RequestProcessor, Keep>> {
        self.backend_with_partial(args, library, programs, engine, experts, None, None, link, still)
    }

    #[allow(clippy::too_many_arguments)]
    fn backend_with_partial<'a>(
        &self,
        args: &EngineArgs,
        library: &'a NativeLibrary,
        programs: &'a Programs<'a>,
        engine: Engine<'a>,
        experts: OnCards<'a>,
        explicit_onboard: Option<std::collections::BTreeSet<usize>>,
        partial: Option<PartialExpertCache<'a>>,
        link: Option<SparkLink<'a>>,
        still: Option<super::media::StillProcessor>,
    ) -> Result<Backend<'a, RequestProcessor, Keep>> {
        let (sizes, cfg) = (self.sizes()?, &self.launch.catalog.cfg);
        let mut host = Host::new_with_partial(
            programs,
            &engine,
            &self.launch.dense.cards[0],
            sizes.prefill.logit_rows,
            experts,
            explicit_onboard,
            partial,
            link,
        )?;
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
        match self.launch.activations() {
            Some(phases) => fitq2::publish_activations("Ling-3.3", phases),
            None => tracing::info!("Ling-3.3 runs the FP8 weights of the vendor's checkpoint as they are stored"),
        }
        tracing::info!(cards = ?self.on_cards(), sparks = ?self.on_sparks(), pool_tokens = placement.pool_tokens, context = self.admitted.solved.served_context(),
            kv = %self.launch.kv_cache, kda_state = self.launch.kda_state.label(), decode_rows = shape.decode_rows, prefill_rows = shape.prefill_rows,
            prefill_waves = shape.waves, decode_graphs = args.decode_graphs, pushed = self.transfer.is_some(),
            expert_swap_boundary = %args.expert_swap_boundary,
            expert_prefill_on_card = if self.admitted.partial_expert_cache.as_ref().is_some_and(|c| c.split.prefill.is_some()) { "all" } else { "none" },
            partial_layers = self.admitted.partial_expert_cache.as_ref().map_or(0, |c| c.partial_layer_ids.len()),
            fitq2_native_non128 = self.launch.catalog.has_native_non128(),
            "Ling-3.3 launch");
        if let Some(cache) = &self.admitted.partial_expert_cache {
            tracing::info!("Ling-3.3 {}", cuteafd_loader_placement::placement::expert_cache::workspace_note(cache, shape.decode_rows));
        }
        if let Some(warning) = routed::expert_swap_unqualified_warning(
            args.expert_swap_boundary,
            shape.gpus,
            self.inputs.sparks,
            self.inputs.draft.is_some(),
        ) {
            warning.emit();
        }
        if self.launch.catalog.has_native_non128() {
            cuteafd_core::unqualified_work::warn_unqualified_work(
                "fitq2_native_non128",
                ID,
                &format!("gpus={} sparks={}", shape.gpus, self.launch.bank.sparks()),
                "opt-in #1405 native packed plain8 rot_out=64 kv_a + fq6 vision path awaiting live end-to-end serving verification",
            );
        }
        if self.launch.catalog.format == Format::Fitq2 && !self.on_sparks().is_empty() {
            if let Some(warning) = cuteafd_core::tp_units::fitq_unqualified_spark_world_warning(
                ID,
                routed::GEOMETRY.intermediate as usize,
                self.inputs.sparks,
            ) {
                warning.emit();
            }
        }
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
    }

    /// What a memory report needs to know of this launch.
    pub fn record(&self, args: &EngineArgs, inventory: &RuntimeInventory) -> Result<()> {
        fitq2::record(inventory, ID, &args.native_lib, &args.manifest, &self.admitted.solved,
            (self.launch.shape.gpus, self.launch.shape.sequences, self.launch.bank.sparks()), |data| {
                data["onboard_layers"] = serde_json::json!(self.admitted.placement.onboard_layers);
                data["weights"] = serde_json::json!(if self.transfer.is_some() { "push" } else { "mount" });
                data["kv_cache"] = serde_json::json!(self.launch.kv_cache.to_string());
                data["kda_state"] = serde_json::json!(self.launch.kda_state.label());
                data["graph_basis"] = serde_json::json!({ "basis": "bytes", "enabled": args.decode_graphs, "reserve_policy": self.inputs.graph_reserve });
            })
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

/// Like [`pushed`] for `#1570` unified whole-pinned + partial-cached experts on single GPU 0.
fn pushed_partial<'a>(
    planned: &Planned,
    receivers: group::Receivers<1>,
    peers: Peers,
    programs: &'a Programs<'a>,
    devices: &[Device<'a>],
    checked: Checked,
    workspace_rows: usize,
) -> Result<(Engine<'a>, OnCards<'a>)> {
    let Bank::Fitq(bank) = &planned.launch.bank else {
        anyhow::bail!("Ling-3.3 partial expert cache requires a FITQ 2.0 checkpoint");
    };
    let Checked::Fitq(checked) = checked else {
        anyhow::bail!("Ling-3.3 partial expert cache checked non-FITQ experts");
    };
    let (engine, routed) = planned.pushed(receivers, peers, programs, devices.try_into()?)?;
    let mut arenas = routed.into_iter().flat_map(|card| match card {
        super::weights_push::Routed::Fitq(sets) => sets,
        super::weights_push::Routed::Fp8(_) => Vec::new(),
    });
    let arena = arenas.next().context("missing pushed partial expert arena on card 0")?;
    ensure!(arenas.next().is_none(), "unexpected extra pushed partial expert arena");
    let mut checked = checked.into_iter();
    let card = checked.next().context("missing checked partial card 0")?;
    ensure!(checked.next().is_none(), "unexpected extra checked partial card");
    let lane = experts::adopt_card_partial(devices[0], &planned.launch.view, bank, card, arena, workspace_rows)?;
    Ok((engine, OnCards::Fitq(vec![lane])))
}

/// Every refusal that needs no card, before the library is loaded and a card is touched. Returns the Sparks that count,
/// those that can hold expert layers, with the bytes of each: peers of a launch with every layer on the cards are not started.
fn check_on_host<'p>(args: &'p EngineArgs, view: &CheckpointView, replies: SparkReplyFormats) -> Result<(&'p [SocketAddr], Vec<u64>)> {
    let cfg = Ling33Config::from_hf(&view.config()?)?;
    let routed_count = cfg.routed_layers().len();
    let (onboard, sparks) = args.onboard(routed_count);
    args.prefix.check_kv_tier(
        crate::shared::prefix::FamilyPrefixCapabilities::for_family("ling33"),
        "ling33",
        "Ling-3.3-flash",
    )?;
    let kv_tier = args.prefix.kv_tier.into_mode();
    if kv_tier.uses_spark() {
        ensure!(
            sparks > 0,
            "Ling-3.3-flash KV_TIER={} requires active Spark peers (got 0; check --peers and RTX_EXPERT_LAYERS; #1521)",
            kv_tier.label()
        );
    }
    // The vendor's FP8 checkpoint has replies in every format.
    let format = Format::of(view);
    if args.expert_swap_boundary.is_enabled() {
        let mode = args.expert_swap_boundary;
        ensure!(
            format == Format::Fitq2,
            "Ling-3.3 EXPERT_SWAP_BOUNDARY={mode} requires a FITQ 2.0 checkpoint"
        );
        ensure!(
            sparks > 0 && onboard != cuteafd_loader_placement::placement::Onboard::Layers(routed_count),
            "Ling-3.3 EXPERT_SWAP_BOUNDARY={mode} requires at least one Spark-backed remote layer"
        );
    }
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
    let fitq2::Probe { host, library, sms } = fitq2::probe(&args.native_lib, &ids, "Ling-3.3")?;
    let devices = ids.iter().map(|&id| Device { library: &library, id }).collect::<Vec<_>>();
    let (launch, prefill) = open(args, &view, &sms)?;
    let programs = devices[0].run(|| Ok(library.programs()?.with_manifest_for_sms(&args.manifest, sms[0] as usize)?))?;
    // By card: the drafter's programs are code of its home card.
    let rings = args.draft.as_ref().map(|_| args.draft_kv_cache);
    // The library's own entries of the drafter, before a weight is read: `load_matching` passes over a missing one.
    if let Some(rings) = rings { cuteafd_ffi::ling33_draft::Ling33Draft::validate(&programs, rings).context("the drafter's programs")?; }
    let wanted = (0..ids.len()).map(|gpu| launch.program_set_on(gpu, rings)).collect::<Result<Vec<_>>>()?;
    let (inventory, cards) = fitq2::measure(&library, &ids, &programs, ID, launch.bank.label(), |rank| &wanted[rank])?;
    let mut planned = Planned::solve(args, launch, prefill, Machine { cards, sparks, host, sms }, replies)?;
    let solved = planned.admitted.solved.clone();
    planned.publish(args);
    reserve::log_plan(&solved, ID);
    planned.record(args, &inventory)?;

    // Both from headers only: nothing is loaded anywhere before every card and every Spark has been checked.
    let (checked, partial_workspace_rows) = if let Some(cache) = &planned.admitted.partial_expert_cache {
        let Bank::Fitq(bank) = &planned.launch.bank else {
            anyhow::bail!("Ling-3.3 partial expert cache requires a FITQ 2.0 checkpoint");
        };
        let card = experts::check_card_partial(
            &view,
            &planned.launch.catalog.cfg,
            bank,
            cache,
            ids[0],
            budget::available(&solved, "rtx", 1)?[0],
        )?;
        (Checked::Fitq(vec![card]), Some(cache.workspace_rows))
    } else {
        let held = planned.on_cards();
        let checked = experts::check(
            &view,
            &planned.launch.catalog.cfg,
            &planned.launch.bank,
            &held,
            &ids,
            &budget::available(&solved, "rtx", ids.len())?,
        )?;
        (checked, None)
    };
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
    let Ready { push: contribution, encoder, preparer, cache_bytes } = Ready::load_view(
        &args.media, &view, &args.native_lib, &library, &ids, tower.and_then(|t| t.admitted(&solved)),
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
    let (engine, experts) = match (transfer, partial_workspace_rows) {
        (Some(group::Transfer::Single(receivers)), Some(ws_rows)) => {
            pushed_partial(&planned, receivers, to_sparks(admission), &programs, &devices, checked, ws_rows)?
        }
        (Some(group::Transfer::Single(receivers)), None) => {
            pushed(&planned, receivers, to_sparks(admission), &programs, &devices, checked)?
        }
        (Some(group::Transfer::Pair(_)), Some(_)) => {
            anyhow::bail!("Ling-3.3 partial expert cache requires 1 coordinator GPU")
        }
        (Some(group::Transfer::Pair(receivers)), None) => {
            pushed(&planned, receivers, to_sparks(admission), &programs, &devices, checked)?
        }
        (None, Some(ws_rows)) => mounted_with_sparks(admission, peers, || {
            let Bank::Fitq(bank) = &planned.launch.bank else {
                anyhow::bail!("Ling-3.3 partial expert cache requires a FITQ 2.0 checkpoint");
            };
            let Checked::Fitq(checked) = checked else {
                anyhow::bail!("Ling-3.3 partial expert cache checked non-FITQ experts");
            };
            let engine = planned.mounted(&programs, &devices)?;
            let card = checked.into_iter().next().context("missing checked partial card")?;
            let lane = experts::mount_card_partial(devices[0], &view, bank, card, ws_rows)?;
            Ok((engine, OnCards::Fitq(vec![lane])))
        })?,
        (None, None) => mounted_with_sparks(admission, peers, || {
            let engine = planned.mounted(&programs, &devices)?;
            Ok((engine, experts::mount(&devices, &view, &planned.launch.bank, checked)?))
        })?,
    };
    let preparer = still.as_ref().map(|processor| processor.preparer());
    let partial = if let Some(cache) = &planned.admitted.partial_expert_cache {
        let OnCards::Fitq(ref lanes) = experts else {
            anyhow::bail!("Ling-3.3 partial expert cache requires FITQ 2.0 experts on GPU 0");
        };
        let lane = lanes
            .first()
            .context("Ling-3.3 partial expert cache requires mounted RTX expert lane on GPU 0")?;
        let weights_owner = lane.immutable_weights();
        Some(PartialExpertCache::new(
            "Ling-3.3",
            &library,
            devices[0],
            planned.launch.catalog.cfg.experts,
            planned.launch.shape.decode_rows,
            cache,
            peers,
            |layer_id| {
                use crate::shared::experts::rtx::RtxExpertLayer as _;
                lane.fitq2_swap_target(layer_id)
            },
            vec![Box::new(weights_owner)],
        )?)
    } else {
        None
    };
    let masked_routes = partial.is_some();
    let route_observer = partial.as_ref().and_then(PartialExpertCache::observer);
    // Its sessions open on workers that have their experts, so it comes after the admission.
    let link = remote
        .then(|| planned.link(peers, &library, devices[0], masked_routes, route_observer))
        .transpose()?;
    let explicit_onboard = partial
        .is_some()
        .then(|| planned.on_cards().into_iter().collect());
    let mut backend = planned.backend_with_partial(
        args,
        &library,
        &programs,
        engine,
        experts,
        explicit_onboard,
        partial,
        link,
        still,
    )?;
    let kv_tier_mode = args.prefix.kv_tier.into_mode();
    let explicit_host_budget = matches!(
        args.prefix.host_cache_bytes,
        crate::shared::prefix::budget::HostBudget::Bytes(_)
    );
    if kv_tier_mode.uses_spark() {
        let spark_kv_plan = planned
            .spark_kv_plan
            .as_ref()
            .context("Ling-3.3-flash KV_TIER=spark|spark-ddr5 missing finalized SparkKvTierPlan from admission")?;
        let planned_host_vault = planned
            .inputs
            .kv_tier_host
            .context("Ling-3.3-flash KV_TIER=spark|spark-ddr5 missing finalized KvTierHostVaultPlan from admission")?;
        backend = backend.with_spark_kv_tier(
            crate::shared::prefix::SparkKvTierSpec {
                library: Arc::clone(&library),
                peers: peers.to_vec(),
                per_rank_arena_bytes: usize::try_from(spark_kv_plan.per_rank_arena_bytes)?,
                gpu_ids: ids.clone(),
                shared_ctx: None,
                timeout: std::time::Duration::from_secs(30),
            },
            format!("{}xRTX+{}xSpark", ids.len(), peers.len()),
            planned.inputs.raw_host_quota_bytes,
            explicit_host_budget,
            Some(planned_host_vault),
        );
    } else if kv_tier_mode.is_enabled() {
        let planned_host_vault = planned
            .inputs
            .kv_tier_host
            .context("Ling-3.3-flash KV_TIER=host-ddr5 missing finalized KvTierHostVaultPlan from admission")?;
        backend = backend.with_planned_kv_tier_host(planned_host_vault);
    }
    library.cuda_set_device(ids[0])?;
    run(Runtime { planned: &planned, backend, media, preparer, check_usage: &|| memory_report::ready::check_usage(&library, &ids, &solved) })
}

#[cfg(test)]
#[path = "startup_tests.rs"]
pub(super) mod tests;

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
pub(super) mod programs_dev_tests;
