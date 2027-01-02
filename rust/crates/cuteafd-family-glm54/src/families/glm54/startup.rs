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
    experts::cache::PartialExpertCache,
    draft::report,
    experts::rtx::push,
    fitq2, inventory::RuntimeInventory,
    memory::{budget, device::Device},
    memory_report,
    placement::{load_while_admitting, preweight::SparkPreweight},
    prefix::{budget::HostBudget, PrefixArgs},
    qwen::{scheduler::Prompt, Encoder},
    selection_dump,
    spark_intake::SparkLink,
    spark_start,
    vision::glm54::Glm54Images,
};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::media::MediaPreparer;
use cuteafd_bench::context::ResolvedSettings;
use cuteafd_core::spark_reply::{self, SparkReplyFormats};
use cuteafd_engine::media::MediaAdmission;
use cuteafd_ffi::{expert_usage::{ExpertUsage, UsageDevice}, NativeLibrary};
use cuteafd_loader_glm54::{families::glm54::{
    admission::{self, Cards, FactsRequest, TooSmall}, draft::{self, DraftHome, DraftRequest}, launch::{self, LaunchRequest}, placement::{Admitted, Draft, Glm54Inputs},
    programs::Purpose, routed, Catalog, Launch}, plan::ID};
use cuteafd_loader_plan::draft_representation::GlmDraftRepresentation;
use cuteafd_loader_placement::{
    placement::{reserve, SparkWorkingSet},
    plan::{checkpoint::{Checkpoint, CheckpointView}, fitq_prefill},
    serving_capacity::prefill_waves::PrefillPlan,
};
use cuteafd_transport::worker_selection::ModelAdmission;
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
    /// Finalized `#1519` Spark KV-tier vault plan converged with `inputs.kv_tier_host` and
    /// `admitted.solved` BEFORE publishing or allocation (`None` when `KV_TIER` does not use Spark).
    pub spark_kv_plan: Option<cuteafd_core::remote_arena::SparkKvTierPlan>,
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
    #[cfg(test)]
    pub fn solve(args: &EngineArgs, launch: Launch, prefill: PrefillPlan, sms: &[u32], machine: Machine, replies: SparkReplyFormats) -> Result<Self> {
        let inputs = Self::gather(args, &launch, sms, machine, replies)?;
        Self::admit(args, launch, prefill, inputs, replies)
    }

    /// Explicit family entry for record landing qualification. Serving still
    /// gathers unmodified inputs and never selects a paged attention graph.
    pub fn solve_with_record_scratch(args: &EngineArgs, launch: Launch, prefill: PrefillPlan, sms: &[u32], machine: Machine, replies: SparkReplyFormats) -> Result<Self> {
        let mut inputs = Self::gather(args, &launch, sms, machine, replies)?;
        inputs.plan_record_scratch()?;
        Self::admit(args, launch, prefill, inputs, replies)
    }

    fn gather(args: &EngineArgs, launch: &Launch, sms: &[u32], machine: Machine, replies: SparkReplyFormats) -> Result<Glm54Inputs> {
        let checkpoint = Checkpoint::open_view(&launch.view)?;
        // Card 0 already has the embedding, the head and the exchange with the Sparks.
        let home = if launch.shape.gpus == 2 { DraftHome::Gpu1 } else { DraftHome::Gpu0 };
        let draft = args.draft.as_deref().map(|snapshot| Ok::<_, anyhow::Error>(DraftRequest { snapshot, home,
            context_slots: draft::resolve_context_slots(args.draft_sequences, args.max_sequences, args.draft_context_slots)?,
            sequences: args.draft_sequences, fp8: args.draft_fp8, kv_cache: args.draft_kv_cache, sms: *sms.last().context("a card")? as usize })).transpose()?;
        let request = FactsRequest { checkpoint: &checkpoint, launch, cards: machine.cards, sparks: machine.sparks,
            explicit_context: args.max_context > 0, pool_tokens: args.pool_tokens, target_pool_tokens: None, draft, vision: args.media.vision,
            vision_replicas: args.media.vision_replicas, media_cache_bytes: args.media.media_cache_bytes, host: machine.host,
            host_cache_bytes: args.host_cache_bytes(), prefix_entries: args.prefix.prefix_cache_entries as u64,
            prefix_mark_budget: args.mark_budget()?, prefix_slots: None,
            prefix_min_tokens: Some(args.prefix.prefix_cache_min_tokens as u64), replies, decode_graphs: args.decode_graphs,
            expert_usage: args.expert_usage_reader.configure(args.expert_usage, false).map_err(anyhow::Error::msg)?,
            resident_weight_limit: Some(budget::resident_weight_limit()),
            kv_tier: args.prefix.kv_tier.into_plan_mode() };
        match args.native_depth() {
            Some(depth) => admission::gather_mtp(&request, depth),
            None => admission::gather(&request),
        }
    }

    fn admit(args: &EngineArgs, launch: Launch, prefill: PrefillPlan, inputs: Glm54Inputs, replies: SparkReplyFormats) -> Result<Self> {
        let kv_tier_mode = args.prefix.kv_tier.into_plan_mode();
        let explicit_host_budget = matches!(args.prefix.host_cache_bytes, HostBudget::Bytes(_));
        let (onboard, _) = args.onboard(inputs.routed.len());
        let swap = admission::ExpertSwapOptions {
            boundary: args.expert_swap_boundary,
            budget_bytes: args.expert_static_budget_bytes,
            ranking: args.load_expert_static_ranking()?,
            saved_use: args.saved_use.clone(),
            prefill_on_card: args.expert_prefill_on_card,
        };
        let base_inputs = inputs;
        let run_admit = |refined: Glm54Inputs| {
            let mut candidate = base_inputs.clone();
            candidate.kv_tier_host = refined.kv_tier_host;
            candidate.host_prefix.quota_bytes = refined.host_prefix.quota_bytes;
            admission::admit_with_boundary(&launch, candidate, onboard, replies, &swap).map_err(|error| match error.downcast::<TooSmall>() {
                Ok(small) => anyhow::anyhow!("GLM-5.4 does not fit: {small}. {}", small.remedy),
                Err(error) => error,
            })
        };
        let (inputs, admitted) = run_admit(base_inputs.clone())?;
        let (inputs, admitted, spark_kv_plan) = admission::finalize_kv_tier_host_with_readmit(
            inputs,
            admitted,
            kv_tier_mode,
            explicit_host_budget,
            None,
            run_admit,
        )?;
        Ok(Self { launch, inputs, admitted, prefill, spark_kv_plan })
    }

    /// Physical layers whose experts are on the cards.
    pub fn on_cards(&self) -> Vec<usize> { fitq2::layers(&self.inputs.routed, self.admitted.placement.onboard_layers, true) }
    pub fn on_sparks(&self) -> Vec<usize> { fitq2::layers(&self.inputs.routed, self.admitted.placement.onboard_layers, false) }

    pub(crate) fn finalize_transfer_kv_tier_host<T>(
        &mut self,
        kv_tier_mode: cuteafd_core::prefix::KvTierPlanMode,
        explicit_host_budget: bool,
        mut transfer: T,
        mut readmit_transfer: impl FnMut(&mut Self) -> Result<T>,
    ) -> Result<T> {
        if !kv_tier_mode.uses_spark() {
            return Ok(transfer);
        }
        for pass in 0..=3 {
            let components = self.inputs.spark_kv_components()?;
            let spark_kv_plan = cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
                &self.admitted.solved,
                self.inputs.sparks,
                cuteafd_loader_glm54::families::glm54::window::PAGE_ROWS as u16,
                &components,
                None,
            )?;
            let exact_host = self.inputs.exact_kv_tier_host_plan(
                kv_tier_mode,
                explicit_host_budget,
                spark_kv_plan.runtime_capacity_units()?,
            )?;
            if self.inputs.kv_tier_host == exact_host {
                self.spark_kv_plan = Some(spark_kv_plan);
                return Ok(transfer);
            }
            if pass == 3 {
                break;
            }
            self.inputs.kv_tier_host = exact_host;
            if let Some(plan) = exact_host {
                self.inputs.host_prefix.quota_bytes = plan.total_pinned_bytes;
            }
            transfer = readmit_transfer(self)?;
        }
        anyhow::bail!(
            "GLM-5.4 KV_TIER={} push transfer host vault admission failed to converge within 3 passes",
            kv_tier_mode.label()
        );
    }

    fn prepare_transfer(&mut self, args: &EngineArgs, policy: push::PushPolicy, ids: &[i32]) -> Result<Option<group::Transfer>> {
        let kv_tier_mode = args.prefix.kv_tier.into_plan_mode();
        let explicit_host_budget = matches!(args.prefix.host_cache_bytes, HostBudget::Bytes(_));
        Ok(policy.plan(|| {
            ensure!(!self.on_sparks().is_empty(), "GLM-5.4 SparkNest push requires routed layers on Sparks");
            let transfer = match ids {
                &[id] => self.admit_transfer([id]).map(group::Transfer::Single),
                &[a, b] => self.admit_transfer([a, b]).map(group::Transfer::Pair),
                _ => anyhow::bail!("GLM-5.4 requires one or two RTX devices"),
            }?;
            self.finalize_transfer_kv_tier_host(kv_tier_mode, explicit_host_budget, transfer, |this| {
                match ids {
                    &[id] => this.admit_transfer([id]).map(group::Transfer::Single),
                    &[a, b] => this.admit_transfer([a, b]).map(group::Transfer::Pair),
                    _ => anyhow::bail!("GLM-5.4 requires one or two RTX devices"),
                }
            })
        })?)
    }

    /// Pages of every bank on each card.
    pub fn pages(&self) -> Result<usize> { Ok(usize::try_from(self.admitted.placement.pool_tokens / self.inputs.page_rows())?) }

    /// The boundaries at which the drafter reads the target.
    pub fn taps(&self) -> &[usize] { self.inputs.draft.as_ref().map_or(&[], |draft| draft.drafter.taps.boundaries()) }

    /// Tokens the drafter offers for a step.
    pub fn drafts(&self) -> Option<usize> { self.inputs.native_draft().map(|mtp| mtp.depth).or_else(|| self.inputs.draft.as_ref().map(|draft| draft.drafter.config.drafts())) }

    pub fn sizes(&self) -> Result<Sizes> {
        let shape = &self.launch.shape;
        Ok(Sizes { slots: shape.sequences, decode_rows: shape.decode_rows, context: self.admitted.solved.served_context().try_into()?,
            prefill: Limits { rows: shape.prefill_rows, waves: shape.waves, logit_rows: shape.logit_rows() }, marks: self.inputs.mark_slots })
    }

    /// The options of the prefix cache with the memory that the plan gave it.
    pub fn prefix(&self, args: &PrefixArgs) -> PrefixArgs {
        PrefixArgs { host_cache_bytes: HostBudget::Bytes(self.inputs.raw_host_quota_bytes), ..args.clone() }
    }

    /// The engine as planned, on `devices`. Loads the dense weights.
    pub fn engine<'a>(&self, programs: &'a cuteafd_ffi::programs::Programs<'a>, devices: &[Device<'a>]) -> Result<Engine<'a>> {
        self.provision_record_scratch(Engine::open_with_dmabuf(programs, devices, &self.launch, self.pages()?, self.taps(), self.inputs.dmabuf_kv)?)
    }

    /// The counters of the routes, if the plan has room for them. Card 0 routes for both.
    pub fn usage<'a>(&self, args: &EngineArgs, library: &'a NativeLibrary) -> Result<Option<ExpertUsage<'a>>> {
        self.inputs.expert_usage.clone().map(|geometry| ExpertUsage::new(library, geometry, &[UsageDevice { logical: 0, cuda: args.device }],
            args.expert_usage_reader.clone())).transpose()
    }

    /// Says what this launch runs, and records it for the server's reports.
    pub fn publish(&self, args: &EngineArgs) {
        let (shape, placement) = (&self.launch.shape, &self.admitted.placement);
        fitq2::publish_activations("GLM-5.4", self.launch.activations());
        tracing::info!(cards = ?self.on_cards(), sparks = ?self.on_sparks(), pool_tokens = placement.pool_tokens, context = self.admitted.solved.served_context(),
            kv = %self.launch.catalog.cfg.kv_cache, decode_rows = shape.decode_rows, prefill_rows = shape.prefill_rows, prefill_waves = shape.waves,
            decode_graphs = args.decode_graphs, drafts = ?self.drafts(), expert_swap_boundary = %args.expert_swap_boundary,
            expert_prefill_on_card = if self.admitted.partial_expert_cache.as_ref().is_some_and(|c| c.split.prefill.is_some()) { "all" } else { "none" },
            partial_layers = self.admitted.partial_expert_cache.as_ref().map_or(0, |c| c.partial_layer_ids.len()),
            fitq2_native_non128 = self.launch.catalog.has_native_non128(),
            "GLM-5.4 launch");
        if let Some(cache) = &self.admitted.partial_expert_cache {
            tracing::info!("GLM-5.4 {}", cuteafd_loader_placement::placement::expert_cache::workspace_note(cache, shape.decode_rows));
        }
        if let Some(fallback) = &self.admitted.partial_cache_fallback {
            tracing::warn!("GLM-5.4 {}", cuteafd_loader_placement::placement::expert_cache::format_partial_cache_fallback_note(
                args.expert_swap_boundary, Some(fallback), placement.pool_tokens, placement.onboard_layers));
        }
        if args.expert_swap_boundary.is_enabled() {
            routed::expert_swap_unqualified_warning(args.expert_swap_boundary, self.inputs.sparks).emit();
        }
        if let Some(mtp) = self.inputs.native_draft() {
            cuteafd_core::unqualified_work::warn_unqualified_work(
                "glm54_native_mtp", ID,
                &format!("gpus={} sparks={} kv={} depth={} graphs={}", shape.gpus, self.inputs.sparks,
                    self.launch.catalog.cfg.kv_cache, mtp.depth, args.decode_graphs),
                "native NextN awaits live memory, graph replay and lossless qualification (#1216)",
            );
        }
        if self.launch.catalog.has_native_non128() {
            cuteafd_core::unqualified_work::warn_unqualified_work(
                "fitq2_native_non128",
                ID,
                &format!("gpus={} sparks={}", shape.gpus, self.inputs.sparks),
                "opt-in #1405 native packed plain8 rot_out=64 kv_a + fq6 vision path awaiting live end-to-end serving verification",
            );
        }
        if !self.on_sparks().is_empty() {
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
            .value("mla-kv-cache", self.launch.catalog.cfg.kv_cache)
            .value("speculator", if self.inputs.native_draft().is_some() { "mtp" } else if args.draft.is_some() { "dflash2" } else { "off" })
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
    }

    /// What the coordinator asks of every Spark.
    fn spark_model(&self) -> Result<ModelAdmission> {
        let shape = &self.launch.shape;
        spark_start::model(routed::GEOMETRY, shape.most_rows(), routed::spark_executions(shape.prefill_rows, shape.decode_rows, shape.waves)?)
    }

    fn budgets(&self, kind: &str, count: usize) -> Result<Vec<usize>> { budget::available(&self.admitted.solved, kind, count) }

    /// The link to the Sparks, whose experts are loaded.
    fn link<'a>(
        &self,
        args: &EngineArgs,
        library: &'a Arc<NativeLibrary>,
        device: Device<'a>,
        masked_routes: bool,
        route_observer: Option<Arc<crate::shared::experts::cache::WaveRouteObserver>>,
    ) -> Result<SparkLink<'a>> {
        let cfg = &self.launch.catalog.cfg;
        let link = self.inputs.links.first().context("the plan has no link to the Sparks")?.clone();
        spark_start::link_with_cache(
            library,
            device,
            &args.peers,
            link,
            self.launch.shape.most_rows(),
            cfg.hidden,
            cfg.topk,
            masked_routes,
            route_observer,
        )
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
    let fitq2::Probe { host, library, sms } = fitq2::probe(&args.native_lib, &ids, "GLM-5.4")?;
    let devices = ids.iter().map(|&id| Device { library: &library, id }).collect::<Vec<_>>();
    let (launch, prefill) = open(args, &view, &sms)?;
    let programs = devices[0].run(|| Ok(library.programs()?.with_manifest_for_sms(&args.manifest, sms[0] as usize)?))?;
    let wanted = if args.native_depth().is_some() { launch.program_set_with_mtp()? } else { launch.program_set() };
    let (inventory, cards) = fitq2::measure(&library, &ids, &programs, ID, "fitq2", |_| &wanted)?;
    let preweight = if launch.bank.sparks == 0 {
        SparkPreweight::empty_for_zero_expert_ranks()
    } else {
        SparkPreweight::probe(&args.peers.iter().map(ToString::to_string).collect::<Vec<_>>(), std::time::Duration::from_secs(30))?
    };
    let replies = spark_reply::requested();
    let machine = Machine { cards, sparks: preweight.physical_bytes(), host };
    let mut inputs = Planned::gather(args, &launch, &sms, machine, replies)?;
    let workers = workers::Measured::install(args, &mut inputs, &preweight, cuteafd_core::memory_policy::MemoryPolicy::current().spark_cap)?;
    let mut planned = Planned::admit(args, launch, prefill, inputs, replies)?;
    let transfer = planned.prepare_transfer(args, main, &ids)?;
    let solved = &planned.admitted.solved;
    planned.publish(args);
    reserve::log_plan(solved, ID);

    let working = SparkWorkingSet { rtx_layers: planned.on_cards(), spark_layers: planned.on_sparks(),
        spark_ranks: args.peers.len(), prefill_lanes: 1 };
    let remote = !working.spark_layers.is_empty();
    let admission = remote.then(|| experts::admit_sparks(&view, &planned.launch.bank, &working,
        planned.spark_model()?, &workers.expert_budgets)?.with_expected_worker_sessions(workers.sessions.clone())).transpose()?;
    record(args, &inventory, &planned, &workers)?;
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
            if let Some(cache) = &planned.admitted.partial_expert_cache {
                let checked = experts::check_card_partial(&view, &planned.launch.bank, cache, ids[0], planned.budgets("rtx", 1)?[0])?;
                let pending = admission.map(|a| a.start(&args.peers)).transpose()?;
                load_while_admitting(pending, || {
                    let media = start_media()?;
                    let engine = planned.engine(&programs, &devices)?;
                    let lane = experts::mount_card_partial(devices[0], &view, &planned.launch.bank, checked, cache.workspace_rows)?;
                    Ok((media, (engine, vec![Some(lane)])))
                })?
            } else {
                let checked = experts::check_cards(&view, &planned.launch.bank, &working.rtx_layers, &ids, &planned.budgets("rtx", ids.len())?)?;
                let pending = admission.map(|a| a.start(&args.peers)).transpose()?;
                load_while_admitting(pending, || {
                    let media = start_media()?;
                    let engine = planned.engine(&programs, &devices)?;
                    Ok((media, (engine, experts::mount_cards(&devices, &view, &planned.launch.bank, checked)?)))
                })?
            }
        }
    };
    let health = media.encoder().health_handle();
    let partial = if let Some(cache) = &planned.admitted.partial_expert_cache {
        let lane = mounted
            .first()
            .and_then(Option::as_ref)
            .context("GLM-5.4 partial expert cache requires mounted RTX expert lane on GPU 0")?;
        let weights_owner = lane.immutable_weights();
        Some(PartialExpertCache::new(
            "GLM-5.4",
            &library,
            devices[0],
            planned.launch.catalog.cfg.experts,
            planned.launch.shape.decode_rows,
            cache,
            &args.peers,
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
    let link = remote
        .then(|| planned.link(args, &library, devices[0], masked_routes, route_observer))
        .transpose()?;
    let sizes = planned.sizes()?;
    let explicit_onboard = partial
        .is_some()
        .then(|| planned.on_cards().into_iter().collect());
    let mut host = Host::new_with_partial(
        &programs,
        &engine,
        &planned.launch.dense.cards[0],
        sizes.prefill.logit_rows,
        mounted,
        explicit_onboard,
        partial,
        link,
    )?;
    host.usage = planned.usage(args, &library)?;
    if planned.inputs.native_draft().is_some() {
        engine.load_mtp(&programs, &planned.launch, &planned.inputs, solved, args.draft_length)?;
        let placed = if ids.len() == 2 { report::Placement::Split } else { report::Placement::Whole };
        report::publish(report::from_plan(report::Kind::Mtp, placed, 0, &ids, solved, |a| a.id.starts_with("glm54.mtp."))?);
    }
    if let Some(draft) = &planned.inputs.draft {
        let drafter = Drafter::start(&library, &programs, &draft.drafter, &engine, &host, args.decode_graphs, |load| push::load_alone(&draft.drafter.snapshot, &devices, load))?;
        host.drafter = Some(drafter);
        let lead = u8::from(draft.drafter.home == DraftHome::Gpu1);
        let placed = if lead == 1 { report::Placement::Remote } else { report::Placement::Whole };
        report::publish(report::admitted(report::Kind::Dflash2, placed, lead, &ids, solved)?);
    }
    memory_report::release_load_staging(&library)?;
    if let Some(dump) = selections { engine.attach_selection_dump(dump)?; }
    let window = engine.window_pool(sizes.slots)?;
    let mut backend = Backend::new(engine, host, window, images, sizes, Memory { plan: solved.clone(), devices: ids.clone() }, args.prefill_packing);
    let kv_tier_mode = args.prefix.kv_tier.into_mode();
    let explicit_host_budget = matches!(
        args.prefix.host_cache_bytes,
        crate::shared::prefix::budget::HostBudget::Bytes(_)
    );
    if kv_tier_mode.uses_spark() {
        let spark_kv_plan = planned
            .spark_kv_plan
            .as_ref()
            .context("GLM-5.4 KV_TIER=spark|spark-ddr5 missing finalized SparkKvTierPlan from admission")?;
        let planned_host_vault = planned
            .inputs
            .kv_tier_host
            .context("GLM-5.4 KV_TIER=spark|spark-ddr5 missing finalized KvTierHostVaultPlan from admission")?;
        backend = backend.with_spark_kv_tier(
            crate::shared::prefix::SparkKvTierSpec {
                library: Arc::clone(&library),
                peers: args.peers.clone(),
                per_rank_arena_bytes: usize::try_from(spark_kv_plan.per_rank_arena_bytes)?,
                gpu_ids: ids.clone(),
                shared_ctx: None,
                timeout: std::time::Duration::from_secs(30),
            },
            format!("{}xRTX+{}xSpark", ids.len(), args.peers.len()),
            planned.inputs.raw_host_quota_bytes,
            explicit_host_budget,
            Some(planned_host_vault),
        );
    } else if kv_tier_mode.is_enabled() {
        let planned_host_vault = planned
            .inputs
            .kv_tier_host
            .context("GLM-5.4 KV_TIER=host-ddr5 missing finalized KvTierHostVaultPlan from admission")?;
        backend = backend.with_planned_kv_tier_host(planned_host_vault);
    }
    if args.decode_graphs {
        backend.record_graphs(&planned.inputs.graph_reserve, Some((planned.launch.bank.sparks, planned.admitted.placement.onboard_layers)))?;
    }
    library.cuda_set_device(ids[0])?;
    run(Runtime { planned: &planned, backend, media, preparer, health, check_usage: &|| memory_report::ready::check_usage(&library, &ids, solved) })
}

mod workers;

/// What a memory report needs to know of this launch.
fn record(args: &EngineArgs, inventory: &RuntimeInventory, planned: &Planned, workers: &workers::Measured) -> Result<()> {
    fitq2::record(inventory, ID, &args.native_lib, &args.manifest, &planned.admitted.solved,
        (planned.launch.shape.gpus, planned.launch.shape.sequences, planned.launch.bank.sparks), |data| {
            workers.record(planned, data);
            data["onboard_layers"] = serde_json::json!(planned.admitted.placement.onboard_layers);
            data["kv_cache"] = serde_json::json!(planned.launch.catalog.cfg.kv_cache.to_string());
            data["graph_basis"] = serde_json::json!({ "basis": "bytes", "enabled": args.decode_graphs, "reserve_policy": planned.inputs.graph_reserve });
        })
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
        assert!(planned.prepare_transfer(&deployment.args, push::PushPolicy::Mount, &[0, 1])?.is_none());
        let err = planned.prepare_transfer(&deployment.args, push::PushPolicy::Required, &[0, 1]).err().context("accepted all-local push")?;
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
