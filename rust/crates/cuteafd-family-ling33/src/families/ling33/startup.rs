//! From the options to a planned launch, its weights and the check of its memory, for the server and the golden check.
//!
//! [`Planned`] is the one place that decides. It opens the same launch and gathers the same facts as `cuteafd plan --layout`,
//! and everything that is built afterwards takes its sizes, formats and activations from it, never from the options.
use super::{
    engine::Engine,
    options::EngineArgs,
    owners,
    prefill::Limits,
    scheduler::{Backend, Media, Sizes, Snapshots},
    weights::{Card, Weights},
    weights_push::Peers,
};
use crate::shared::{
    experts::rtx::dense::HostStaging,
    inventory::RuntimeInventory,
    memory::{budget, device::Device, weight_arena::{DeviceWeightArena, ReadyArena}},
    memory_report,
    prefix::{budget::HostBudget, PrefixArgs},
};
use anyhow::{ensure, Context, Result};
use cuteafd_bench::context::{set_resolved_with_default, ResolvedSettings};
use cuteafd_core::{memory_layout::ArenaTag, spark_reply::SparkReplyFormats};
use cuteafd_loader_ling33::{families::ling33::{
    admission::{self, Cards, FactsRequest, TooSmall}, cache::PAGE_ROWS, catalog::Catalog, launch::{self, Launch, LaunchRequest},
    placement::{Admitted, Ling33Inputs}, programs::Purpose}, plan::ID};
use cuteafd_loader_placement::{
    plan::{checkpoint::{Checkpoint, CheckpointView}, fitq_decode::Decode, fitq_prefill::{self, Policy}},
    serving_capacity::prefill_waves::PrefillPlan,
};
use std::sync::Arc;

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

/// What the push of the vision tower takes on the host. This server has no tower.
fn tower_staging() -> Option<HostStaging> { None }

/// Checks the package and every program of the launch from their files. `sms` are the SMs of each card.
pub fn open(args: &EngineArgs, view: &CheckpointView, sms: &[u32]) -> Result<(Launch, PrefillPlan)> {
    let catalog = Catalog::open(view)?;
    let codebook = fitq_prefill::declared_codebook(&view.config()?);
    args.exl3_prefill.check_checkpoint(&args.snapshot, ID, codebook)?;
    args.exl3_decode.check_checkpoint(&args.snapshot, ID, codebook)?;
    let (_, sparks) = args.onboard(catalog.cfg.routed_layers().len());
    let prefill = args.prefill(sparks)?;
    let request = LaunchRequest { purpose: Purpose::Serve, programs: &args.manifest, sms, sparks, decode_rows: args.resolved_decode_rows()?,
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
            resident_weight_limit: Some(budget::resident_weight_limit()) })?;
        let (onboard, _) = args.onboard(inputs.routed.len());
        let admitted = admission::admit(&launch, &inputs, onboard, replies).map_err(|error| match error.downcast::<TooSmall>() {
            Ok(small) => anyhow::anyhow!("Ling-3.3 does not fit: {small}. {}", small.remedy),
            Err(error) => error,
        })?;
        let policy = group::route(launch.view.snapshot(), launch.shape.gpus)?;
        let (inputs, admitted, transfer) = match group::admit_transfer(policy, &launch, &inputs, &admitted, tower_staging())? {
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

    /// Record pages of every MLA layer.
    pub fn pages(&self) -> Result<usize> { Ok(usize::try_from(self.admitted.placement.pool_tokens)? / PAGE_ROWS) }

    pub fn sizes(&self) -> Result<Sizes> {
        let shape = &self.launch.shape;
        Ok(Sizes { slots: shape.sequences, decode_rows: shape.decode_rows, context: self.admitted.solved.served_context().try_into()?,
            prefill: Limits { rows: shape.prefill_rows, waves: shape.waves, logit_rows: shape.logit_rows() }, marks: self.inputs.mark_slots })
    }

    /// The options of the prefix cache with the memory that the plan gave it.
    pub fn prefix(&self, args: &PrefixArgs) -> PrefixArgs {
        PrefixArgs { host_cache_bytes: HostBudget::Bytes(self.inputs.host_prefix.quota_bytes), ..args.clone() }
    }

    fn open_engine<'a>(&self, programs: &'a cuteafd_ffi::programs::Programs<'a>, devices: &[Device<'a>],
        load: impl FnMut(usize, Device<'a>) -> Result<Weights<'a>>) -> Result<Engine<'a>> {
        let (sizes, mut load) = (self.sizes()?, load);
        Engine::open(programs, devices, &self.launch, self.pages()?, sizes.slots, sizes.marks, &[], |gpu, device, _| load(gpu, device))
    }

    /// The engine as planned on `devices`, with the dense weights read through the mount.
    pub fn mounted<'a>(&self, programs: &'a cuteafd_ffi::programs::Programs<'a>, devices: &[Device<'a>]) -> Result<Engine<'a>> {
        ensure!(self.transfer.is_none(), "Ling-3.3's plan is for pushed weights");
        let admitted = self.launch.card_staging_bytes()?;
        self.open_engine(programs, devices, |gpu, device| {
            let card = Card::of(&self.launch, gpu);
            let arena = DeviceWeightArena::new(device, card.arena.clone(), ArenaTag::weights("ling33/weights"))?;
            Weights::load(device, &card, &arena, admitted)
        })
    }

    /// The engine as planned on `devices`, with everything pushed in one group: the dense weights, and the experts of the
    /// cards and of `peers`. Returns each card's experts as they arrived, one arena per set.
    pub fn pushed<'a, const N: usize>(&self, receivers: group::Receivers<N>, peers: Peers, programs: &'a cuteafd_ffi::programs::Programs<'a>,
        devices: [Device<'a>; N]) -> Result<(Engine<'a>, Vec<Vec<ReadyArena<'a>>>)> {
        let mut delivered = receivers.deliver(&self.launch, peers, devices)?.into_iter();
        let mut experts = Vec::new();
        let engine = self.open_engine(programs, &devices, |gpu, _| {
            let card = delivered.next().with_context(|| format!("Ling-3.3's push has nothing for card {gpu}"))?;
            experts.push(card.routed);
            Ok(card.weights)
        })?;
        Ok((engine, experts))
    }

    /// Says what this launch runs, and records it for the server's reports.
    pub fn publish(&self, args: &EngineArgs) {
        let (shape, placement) = (&self.launch.shape, &self.admitted.placement);
        for (phase, Decode { core, routed }) in self.launch.activations() {
            let bits = |policy: Policy| if policy.is_int8() { "INT8" } else { "16 bits, as asked for" };
            tracing::info!(phase, core = %core, experts = %routed, "Ling-3.3 activations in {phase}: dense core {}, routed experts {}; LM head 16 bits",
                bits(core), bits(routed));
        }
        tracing::info!(cards = ?self.on_cards(), sparks = ?self.on_sparks(), pool_tokens = placement.pool_tokens, context = self.admitted.solved.served_context(),
            kv = %self.launch.kv_cache, kda_state = self.launch.kda_state.label(), decode_rows = shape.decode_rows, prefill_rows = shape.prefill_rows,
            prefill_waves = shape.waves, decode_graphs = args.decode_graphs, pushed = self.transfer.is_some(), "Ling-3.3 launch");
        tracing::info!("Ling-3.3 has no prefix cache yet (#1399): every request is computed in full");
        ResolvedSettings::prefill(self.prefill)
            .value("decode-rows", shape.decode_rows)
            .value("decode-graphs", args.decode_graphs)
            .value("max-context-tokens", self.admitted.solved.served_context())
            .value("mla-kv-cache", self.launch.kv_cache)
            .value("kda-state", self.launch.kda_state.label())
            .value("speculator", "off")
            .value("prefix-cache-entries", 0)
            .publish();
        ResolvedSettings::placement(placement).publish();
        cuteafd_bench::context::set_kv(placement.pool_tokens, placement.max_pool_tokens_no_onboard, placement.pool_tokens / PAGE_ROWS as u64,
            &self.launch.kv_cache.to_string(), self.inputs.host_prefix.quota_bytes);
        for (name, (_, runs)) in ["exl3-prefill", "exl3-decode"].into_iter().zip(self.launch.activations()) {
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
            "layout": format!("{} RTX/{} Sparks; context/{}; C{}; pool/{}", shape.gpus, self.launch.bank.sparks, solved.served_context(), shape.sequences, solved.pool_tokens),
            "devices": inventory.gpus,
            "spark_world": self.launch.bank.sparks,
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
    backend.first_step().context("Ling-3.3's first step")?;
    let memory = backend.memory();
    let experts = owners::experts(&memory.devices, held, |inventory| backend.host().card_receipts(inventory))?;
    owners::check([backend.owners()?, experts].concat(), Vec::new(), &memory.plan, &memory.devices)
}

#[cfg(test)]
#[path = "startup_tests.rs"]
mod tests;
