//! Native FITQ target alternatives for the GLM Flash physical solver.
use super::*;
mod spark;
use crate::plan::families::glm5_flash::fitq2::{
    DenseRank, EMBEDDING, routed_layers, routed_programs,
};
use anyhow::{Context, Result, bail, ensure};
use cuteafd_loader_io::formats::fitq2::Kind;
use cuteafd_loader_plan::plan::encoder::EncoderPlacement;
use cuteafd_loader_placement::{
    formats::fitq2::{
        ExpertTileOrder, fitq2_layer_codes, plan_routed_staging_abi, rank_arena_layout, routed_slices,
        verify_fitq2_ep_expert_block,
    },
    plan::checkpoint::CheckpointView,
    plan::fitq_decode::{self, RoutedPrograms},
    plan::fitq_prefill::Policy,
    serving_capacity::WeightArenaLayout,
};
pub use spark::{admit_workers, admit_workers_with_decode_rtx, pinned_prefix};
pub(crate) use spark::plan_workers;
use std::{collections::BTreeMap, rc::Rc};

/// Logical ranks index placement. Physical CUDA ordinals identify arena receipts.
#[derive(Clone)]
pub struct Rtx<'a> {
    pub devices: &'a [i32],
    pub policy: RoutedPrograms,
    /// Physical scratch owners and FP32 output, named by the RTX executor.
    pub requests: Vec<(String, usize)>,
    /// The expert codes that the installed INT8 decode programs were asked about and decode
    /// ([`RoutedPrograms::check_codes`]). Admission takes fq5 and fq5p5 at INT8 only from here.
    pub int8_codes: Vec<usize>,
}

/// The default is a card without expert layers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RoutedReceiver {
    pub tail: usize,
    pub coverage: usize,
    pub pinned: usize,
}

/// The daemon owns receiver recipes. The loader owns placement and the load ledger.
pub trait PushPricing {
    fn receivers(&self, attention: AttentionPlacement, plans: &[DenseRank<'_>],
        routed: &[RoutedReceiver]) -> Result<Vec<p::Allocation>>;
    fn routed(&self, layers: &[&cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging]) -> Result<RoutedReceiver>;
    /// What a Spark holds besides its arena while it receives `layers`.
    fn spark(&self, layers: &[&cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging]) -> Result<u64>;
}

/// Prices the push group of a view, with the one encoder placement or none.
pub type PushPricer = for<'v> fn(&'v CheckpointView, &[EncoderPlacement]) -> Result<Box<dyn PushPricing + 'v>>;
static PUSH_PRICER: std::sync::OnceLock<PushPricer> = std::sync::OnceLock::new();

/// The receivers live in the serving crate, which depends on this loader. The daemon installs their pricer at startup.
pub fn register_push_pricer(pricer: PushPricer) {
    PUSH_PRICER.set(pricer).expect("GLM Flash push pricer already registered");
}

#[derive(Default)]
struct Prefix {
    layouts: Vec<WeightArenaLayout>,
    staging: u64,
    receivers: Vec<RoutedReceiver>,
}

#[derive(Clone, Copy)]
pub(super) struct OnlinePullOwners {
    pub(super) pull_area_raw_bytes: u64,
    pub(super) lane_meta_stage_bytes: u64,
    pub(super) pull_words_bytes: u64,
}

#[derive(Clone, Copy)]
pub(super) struct StaticSplitOwners {
    pub(super) bitset_bytes: u64,
    pub(super) split_rtx_ids_bytes: u64,
    pub(super) split_cold_masks_bytes: u64,
    pub(super) split_hot_shared_bytes: u64,
    pub(super) online: Option<OnlinePullOwners>,
}

pub(super) struct StaticExpertOverride {
    /// Unified RTX arena layout covering whole-pinned + partial-cached layers (`None` during dry-run).
    pub(super) arena_layout: Option<WeightArenaLayout>,
    pub(super) staging: u64,
    pub(super) receiver: Option<RoutedReceiver>,
    pub(super) split: StaticSplitOwners,
    pub(super) workspace_rows: usize,
}

struct Routed {
    spark: Rc<BTreeMap<usize, Vec<spark::Rank>>>,
    prefixes: BTreeMap<usize, Prefix>,
    requests: Vec<(String, usize)>,
    static_split: Option<StaticSplitOwners>,
}

/// Build the same physical TP shard for a planner inventory, an onboard
/// prefix, or a Spark suffix. GLM Flash retains the full expert set per rank.
pub(crate) fn routed_arena(
    layers: &[&cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging],
    experts: usize,
    spark: bool,
    ranks: usize,
    rank: usize,
    device: i32,
) -> Result<WeightArenaLayout> {
    ensure!(rank < ranks, "invalid FITQ routed rank");
    for layer in layers {
        verify_fitq2_ep_expert_block(layer, 0, 1, experts)?;
        ensure!(
            layer.spark == spark
                && layer.world == ranks
                && layer.rank == rank
                && layer.global_intermediate % ranks == 0
                && layer.local_intermediate == layer.global_intermediate / ranks
                && layer.intermediate_start == rank * layer.local_intermediate,
            "wrong FITQ routed shard at {} rank {rank}/{ranks}",
            layer.layer_prefix
        );
    }
    rank_arena_layout(device, if spark { "spark-fitq2" } else { "fitq2" }, layers)
}

impl Routed {
    #[cfg(test)]
    fn new(
        view: &CheckpointView,
        input: &mut GlmfInputs<'_>,
        rtx: Rtx<'_>,
        push: Option<&dyn PushPricing>,
    ) -> Result<Self> {
        Self::new_with_static(view, input, rtx, push, None)
    }

    fn new_with_static(
        view: &CheckpointView,
        input: &mut GlmfInputs<'_>,
        rtx: Rtx<'_>,
        push: Option<&dyn PushPricing>,
        static_override: Option<StaticExpertOverride>,
    ) -> Result<Self> {
        let ranks = input.gpus.len();
        ensure!(
            rtx.devices.len() == ranks
                && rtx.devices.iter().all(|&id| id >= 0)
                && (ranks == 1 || rtx.devices[0] != rtx.devices[1]),
            "GLM Flash FITQ needs a distinct local RTX device for each rank"
        );
        ensure!(
            input.expert_workspace == 0 && input.tp2_workspace == [0; 2],
            "legacy expert workspace conflicts with FITQ package requests"
        );

        input.experts = input
            .cfg
            .dense
            .iter()
            .filter(|&&d| !d)
            .map(|_| ExpertCost {
                whole: Bytes2::default(),
                half: [Bytes2::default(); 2],
                tp2: ranks == 2,
                whole_supported: ranks == 1,
                spark_ok: input.spark_ranks > 0,
            })
            .collect();
        let count = match (input.spark_ranks, input.onboard) {
            (_, Onboard::Auto) => input.experts.len(),
            (0, Onboard::Layers(n)) if n == input.experts.len() => n,
            (_, Onboard::Layers(n)) if input.spark_ranks > 0 && n < input.experts.len() => n,
            _ => anyhow::bail!("invalid FITQ expert split"),
        };
        let automatic = input.spark_ranks > 0 && input.onboard == Onboard::Auto;
        let first = if automatic { 0 } else { count };
        let mut prefixes: BTreeMap<_, _> =
            (first..=count).map(|n| (n, Prefix::default())).collect();

        if let Some(ov) = static_override {
            ensure!(
                ranks == 1 && !automatic,
                "GLM Flash static expert cache override requires 1 coordinator GPU and resolved P"
            );
            let mut names = std::collections::BTreeSet::new();
            for (name, bytes) in &rtx.requests {
                ensure!(
                    !name.is_empty() && *bytes > 0 && names.insert(name.as_str()),
                    "invalid or duplicate FITQ workspace request {name}"
                );
            }
            ensure!(
                names.len() > 1 && names.contains("output"),
                "missing FITQ workspace request for static partial cache"
            );
            let prefix = prefixes.get_mut(&count).context("missing FITQ static prefix")?;
            prefix.staging = ov.staging;
            if let Some(layout) = ov.arena_layout {
                prefix.layouts.push(layout);
            }
            if let Some(receiver) = ov.receiver {
                prefix.receivers.push(receiver);
            }
            return Ok(Self {
                spark: Rc::default(),
                prefixes,
                requests: rtx.requests,
                static_split: Some(ov.split),
            });
        }

        if count == 0 {
            ensure!(
                rtx.requests.is_empty(),
                "unexpected RTX workspace without local layers"
            );
            return Ok(Self {
                spark: Rc::default(),
                prefixes,
                requests: vec![],
                static_split: None,
            });
        }
        let mut names = std::collections::BTreeSet::new();
        for (name, bytes) in &rtx.requests {
            ensure!(
                !name.is_empty() && *bytes > 0 && names.insert(name.as_str()),
                "invalid or duplicate FITQ workspace request {name}"
            );
        }
        ensure!(
            names.len() > 1 && names.contains("output"),
            "missing FITQ workspace request"
        );
        // Independent manifest inventory used by the executable planner for EP1.
        let programs =
            routed_programs(view)?.context("missing GLM Flash FITQ routed layers")?;
        let (_, inventory) = routed_slices(view, ranks, false, rtx.policy.staging_policy().routed())?;
        for (rank, &device) in rtx.devices.iter().enumerate() {
            let routed = plan_routed_staging_abi(
                view,
                ranks,
                rank,
                false,
                rtx.policy.staging_policy().routed(),
                ExpertTileOrder::InputMajor,
                programs.abi(),
            )?;
            let layers = routed_layers(input.cfg, &routed, &inventory, programs)?
                .context("missing GLM Flash FITQ routed layers")?;
            let layers = &layers[..count];
            let layout = routed_arena(layers, input.cfg.experts, false, ranks, rank, device)?;
            if let Some(price) = push {
                prefixes.get_mut(&count).context("missing FITQ push prefix")?
                    .receivers.push(price.routed(layers)?);
            }
            let mut end = 0;
            let mut staging = 0;
            for (index, (layer, cost)) in layers.iter().zip(&mut input.experts).enumerate() {
                staging = staging.max(layer.transient_expert_staging_bytes);
                // Attribute the gap before this layer to its prefix increment.
                let (last, _) = layer
                    .arena_regions
                    .last()
                    .context("empty FITQ expert layer")?;
                let last = layout
                    .view(&format!("{}.{last}", layer.layer_prefix))
                    .context("missing FITQ arena view")?;
                let next = last.offset() + last.bytes();
                let part = if ranks == 1 {
                    &mut cost.whole
                } else {
                    &mut cost.half[rank]
                };
                part.resident = (next - end) as u64;
                end = next;
                let n = index + 1;
                if let Some(prefix) = prefixes.get_mut(&n) {
                    prefix.staging = prefix.staging.max(staging);
                    if n < count {
                        // The prefix has the same offsets and no trailing alignment.
                        let selected = rank_arena_layout(device, "fitq2", &layers[..n])?;
                        ensure!(selected.bytes() == end, "FITQ prefix arena extent mismatch");
                        prefix.layouts.push(selected);
                    }
                }
            }
            ensure!(layout.bytes() == end, "incomplete FITQ expert arena");
            prefixes
                .get_mut(&count)
                .context("missing FITQ prefix")?
                .layouts
                .push(layout);
        }
        Ok(Self {
            spark: Rc::default(),
            prefixes,
            requests: rtx.requests,
            static_split: None,
        })
    }
}

pub(super) struct Profile<'a> {
    routed: Rc<Routed>,
    modes: Vec<LayerMode>,
    homes: Vec<Vec<DenseRank<'a>>>,
    receivers: Option<Vec<Vec<p::Allocation>>>,
}

impl<'a> Profile<'a> {
    fn new(view: &'a CheckpointView, input: &GlmfInputs<'_>, routed: Rc<Routed>, push: Option<&dyn PushPricing>) -> Result<Self> {
        let ranks = input.gpus.len();
        let modes = modes(input);
        let owners = (input.attention.mode == AttentionPlacement::Layers).then(|| {
            modes
                .iter()
                .map(|mode| match mode {
                    LayerMode::Whole { gpu, .. } => *gpu,
                    _ => 0, // KDA stays split.
                })
                .collect::<Vec<_>>()
        });
        let mut homes = Vec::new();
        for home in 0..ranks {
            let mut plans = Vec::new();
            for rank in 0..ranks {
                let plan = DenseRank::prepared(view, rank, ranks, owners.as_deref(), home)?
                    .context("missing GLM Flash FITQ dense rank")?;
                ensure!(
                    plan.layout().view(EMBEDDING).is_some() == (home == rank),
                    "missing or misplaced GLM Flash FITQ embedding"
                );
                plans.push(plan);
            }
            homes.push(plans);
        }
        let receivers = push.map(|price| {
            // Each alternative here selects only the embedding home, every card still receives. If the split with the
            // Sparks is open, every candidate is charged for the most layers the cards may take.
            let (count, prefix) = routed.prefixes.last_key_value().context("missing FITQ push prefix")?;
            let experts = if *count == 0 && prefix.receivers.is_empty() {
                vec![RoutedReceiver::default(); ranks]
            } else {
                prefix.receivers.clone()
            };
            homes.iter().map(|plans| price.receivers(input.attention.mode, plans, &experts))
                .collect::<Result<Vec<_>>>()
        }).transpose()?;
        Ok(Self {
            receivers,
            modes,
            homes,
            routed,
        })
    }

    pub(super) fn add_experts(
        &self,
        contract: &mut p::Contract,
        rank: usize,
        count: usize,
        activation: &p::Activation,
    ) -> Result<u64, p::Refusal> {
        if rank == 0 && !self.routed.spark.is_empty() {
            let workers = self
                .routed
                .spark
                .get(&count)
                .ok_or_else(|| invalid("missing FITQ Spark candidate"))?;
            for worker in workers {
                worker.add(contract, activation);
            }
        }
        if let Some(split) = self.routed.static_split {
            let mut arena_bytes = 0u64;
            if let Some(layout) = self.routed.prefixes.get(&count).and_then(|p| p.layouts.get(rank)) {
                add_arena(
                    contract,
                    layout,
                    rank,
                    p::Lifetime::RESIDENT,
                    activation,
                    cuteafd_core::memory_layout::MemoryKind::Experts,
                )?;
                arena_bytes = layout.bytes() as u64;
            }
            let mut workspace = 0u64;
            for (name, bytes) in &self.routed.requests {
                let bytes = *bytes as u64;
                workspace = workspace
                    .checked_add(bytes)
                    .ok_or(p::Refusal::Overflow("FITQ workspace"))?;
                add_demand(
                    contract,
                    &Demand::new(
                        rank as u8,
                        Category::Workspace,
                        "FITQ RTX workspace",
                        bytes,
                        Basis::Exact,
                    ),
                    &[bytes],
                    format!("glmf.fitq2.workspace.{rank}.{name}"),
                    activation.clone(),
                )?;
            }
            for (suffix, group, bytes) in [
                ("bitsets", cuteafd_core::expert_cache::OWNER_LANE_META, split.bitset_bytes),
                ("split_rtx_ids", cuteafd_core::expert_cache::OWNER_SPLIT_WORK, split.split_rtx_ids_bytes),
                ("split_cold_masks", cuteafd_core::expert_cache::OWNER_SPLIT_WORK, split.split_cold_masks_bytes),
                ("split_hot_shared", cuteafd_core::expert_cache::OWNER_SPLIT_WORK, split.split_hot_shared_bytes),
            ] {
                add_demand(
                    contract,
                    &Demand::new(rank as u8, Category::Workspace, group, bytes, Basis::Exact),
                    &[bytes],
                    format!("glmf.expert_cache.{rank}.{suffix}"),
                    activation.clone(),
                )?;
            }
            if let Some(online) = split.online {
                // Card-side registered dma-buf pull staging area (`experts/pull-area`).
                add_demand(
                    contract,
                    &Demand::new(
                        rank as u8,
                        Category::Experts,
                        cuteafd_core::expert_cache::OWNER_PULL_AREA,
                        online.pull_area_raw_bytes,
                        Basis::Exact,
                    ),
                    &[online.pull_area_raw_bytes],
                    format!("glmf.expert_cache.{rank}.pull_area"),
                    activation.clone(),
                )?;
                // Host-pinned complete-layer staging mirror (`experts/lane-meta-stage`) and
                // `#1518` registered status words (`experts/pull-words`).
                let maximum = contract.maximum_pages;
                for (suffix, category, group, bytes) in [
                    (
                        "lane_meta_stage",
                        Category::Staging,
                        cuteafd_core::expert_cache::OWNER_LANE_META_STAGE,
                        online.lane_meta_stage_bytes,
                    ),
                    (
                        "pull_words",
                        Category::Transport,
                        cuteafd_core::expert_cache::OWNER_PULL_WORDS,
                        online.pull_words_bytes,
                    ),
                ] {
                    if bytes == 0 {
                        continue;
                    }
                    let owner = p::Allocation::buffer(
                        format!("glmf.expert_cache.{rank}.{suffix}"),
                        p::Location::PINNED,
                        bytes,
                        p::Lifetime::TARGET,
                        category,
                        group,
                    );
                    let mut comp = p::Component::allocation(
                        owner,
                        p::ByteCurve::fixed(bytes, maximum),
                        false,
                        maximum,
                    );
                    comp.activation = activation.clone();
                    contract.components.push(comp);
                }
            }
            return workspace
                .checked_add(arena_bytes)
                .ok_or(p::Refusal::Overflow("FITQ static expert cache budget"));
        }
        if count == 0 {
            return Ok(0);
        }
        let layout = self
            .routed
            .prefixes
            .get(&count)
            .and_then(|p| p.layouts.get(rank))
            .ok_or_else(|| invalid("missing FITQ RTX candidate"))?;
        add_arena(
            contract,
            layout,
            rank,
            p::Lifetime::RESIDENT,
            activation,
            cuteafd_core::memory_layout::MemoryKind::Experts,
        )?;
        let mut workspace = 0u64;
        for (name, bytes) in &self.routed.requests {
            let bytes = *bytes as u64;
            workspace = workspace
                .checked_add(bytes)
                .ok_or(p::Refusal::Overflow("FITQ workspace"))?;
            add_demand(
                contract,
                &Demand::new(
                    rank as u8,
                    Category::Workspace,
                    "FITQ RTX workspace",
                    bytes,
                    Basis::Exact,
                ),
                &[bytes],
                format!("glmf.fitq2.workspace.{rank}.{name}"),
                activation.clone(),
            )?;
        }
        workspace
            .checked_add(layout.bytes() as u64)
            .ok_or(p::Refusal::Overflow("FITQ RTX budget"))
    }

    fn layouts(&self) -> Vec<Vec<WeightArenaLayout>> {
        self.homes
            .iter()
            .map(|plans| plans.iter().map(|plan| plan.layout().clone()).collect())
            .collect()
    }

    // This inventory declares the movable embedding. Only the solver's selected
    // arena backings charge device memory, including their internal padding.
    fn resident(&self) -> Vec<GlmfResidentRank> {
        self.homes[0]
            .iter()
            .map(|plan| {
                let layout = plan.layout();
                let embedding = layout.view(EMBEDDING).map_or(0, |v| v.bytes() as u64);
                GlmfResidentRank {
                    embedding,
                    weights: layout.bytes() as u64 - embedding,
                }
            })
            .collect()
    }

    // The serial mount reuses host RAM across ranks and between ordinary
    // transform scratch and the pinned MLA reader. Charge only the highest use.
    pub(super) fn staging(
        &self,
        home: usize,
        count: usize,
        maximum: u64,
        activation: &p::Activation,
    ) -> Result<Vec<p::Component>, p::Refusal> {
        let component = |owner: p::Allocation| {
            let curve = p::ByteCurve::fixed(owner.bytes, maximum);
            let mut component = p::Component::allocation(owner, curve, false, maximum);
            component.activation = activation.clone();
            component
        };
        let prefix = self.routed.prefixes.get(&count)
            .ok_or_else(|| invalid("missing FITQ staging candidate"))?;
        if let Some(receivers) = &self.receivers {
            // No mounted reader, mount transient or MLA absorb buffer is created.
            return Ok(receivers[home].iter().cloned().map(component).collect());
        }
        let plans = &self.homes[home];
        let bytes = plans
            .iter()
            .map(DenseRank::peak_transient_bytes)
            .max()
            .unwrap()
            .max(prefix.staging);
        let pinned = plans
            .iter()
            .flat_map(|plan| plan.absorptions())
            .map(|a| a.pinned as u64)
            .max()
            .unwrap_or(0);
        // The shared host budget counts both pieces. Only the pinned extent
        // creates portable mappings on every GPU. The pageable portion is
        // the excess of the serial peak, never a second full scratch request.
        Ok([
            ("glmf.fitq2.dense.mla", p::Location::PINNED, pinned),
            ("glmf.fitq2.target.load", p::Location::HOST, bytes - pinned),
        ]
        .into_iter()
        .filter(|(_, _, size)| *size != 0)
        .map(move |(id, location, size)| {
            let owner = p::Allocation::buffer(
                id,
                location,
                size,
                p::Lifetime {
                    first: p::Phase::Load,
                    last: p::Phase::Load,
                },
                Category::Staging,
                "FITQ target reader",
            );
            component(owner)
        }).collect())
    }
}

/// Mount dense and routed ranks serially to reuse host staging. The selected
/// expert budget includes execution workspace, excluding the driver tail.
pub fn admit_rtx<'a>(
    view: &'a CheckpointView,
    input: GlmfInputs<'_>,
    sms: usize,
    rtx: Rtx<'_>,
    process: ProcessOwners,
) -> Result<(AdmittedGlmf, Vec<DenseRank<'a>>)> {
    admit_target(view, input, sms, rtx, process, Rc::default(), None)
}

/// Required delivery of one complete target group. No mounted readers. The drafter loads after it in a group of its
/// own, or from a mount, and is charged as for a mounted target.
pub fn admit_rtx_push<'a>(
    view: &'a CheckpointView,
    input: GlmfInputs<'_>,
    sms: usize,
    rtx: Rtx<'_>,
    process: ProcessOwners,
    price: &dyn PushPricing,
) -> Result<(AdmittedGlmf, Vec<DenseRank<'a>>)> {
    ensure!(input.spark_ranks == 0 && input.cfg.dense.iter().any(|&dense| !dense),
        "GLM Flash FITQ push loading without Sparks requires a local target with routed experts");
    admit_target(view, input, sms, rtx, process, Rc::default(), Some(price))
}

/// An admission with push receivers for `cuteafd plan`, whose vision encoder may still have several candidate homes. The
/// receivers depend on the chosen one, so it is solved first and then priced alone, as the start does.
pub fn plan_push<'i>(
    view: &CheckpointView,
    input: GlmfInputs<'i>,
    mut process: ProcessOwners,
    admit: impl Fn(GlmfInputs<'i>, ProcessOwners, &dyn PushPricing) -> Result<AdmittedGlmf>,
) -> Result<AdmittedGlmf> {
    let pricer = PUSH_PRICER.get().context("GLM Flash FITQ push loading requires the daemon's planner")?;
    if process.encoders.len() > 1 {
        let price = pricer(view, &[])?;
        let chosen = admit(input.clone(), process.clone(), &*price)?;
        process.encoders = chosen.encoder.into_iter().collect();
    }
    let price = pricer(view, &process.encoders)?;
    admit(input, process, &*price)
}

/// Admit a local RTX target and a whole, separately mounted native prediction
/// layer on the vocabulary-head rank. This plans weights and load staging only.
/// load_local_with_mtp retires target readers before DraftLoad. Execution scratch
/// and draft KV still require a serving executor before launch can be enabled.
pub fn admit_rtx_with_mtp<'a>(
    view: &'a CheckpointView,
    mut input: GlmfInputs<'_>,
    sms: usize,
    rtx: Rtx<'_>,
    mut process: ProcessOwners,
) -> Result<(AdmittedGlmf, Vec<DenseRank<'a>>, DenseRank<'a>)> {
    ensure!(
        input.drafter_bytes == 0
            && input.drafter_weights.0 == 0
            && input.drafter_scratch.iter().all(|&n| n == 0)
            && input.drafter_requests.is_none()
            && input.drafter_bridge.is_none()
            && process.draft_arenas.is_empty()
            && process.draft_tp2.is_empty()
            && process.draft_push.is_none(),
        "conflicting GLM Flash FITQ MTP owners"
    );
    let draft = DenseRank::mtp(view, ExpertTileOrder::InputMajor)?;
    let layout = draft.layout();
    input.drafter_bytes = layout.bytes() as u64;
    input.drafter_weights = ResidentWeights(input.drafter_bytes);
    // The shared recipe indexes candidate layouts by logical rank. With no
    // remote bridge only rank zero is selectable, even for a TP2 target.
    process.draft_arenas = vec![layout.clone(); input.gpus.len()];

    let pinned = draft
        .absorptions()
        .iter()
        .map(|a| a.pinned as u64)
        .max()
        .unwrap_or(0);
    let pageable = draft
        .peak_transient_bytes()
        .checked_sub(pinned)
        .context("GLM Flash FITQ MTP reader peak below pinned extent")?;
    for (id, location, bytes) in [
        ("glmf.fitq2.mtp.mla", p::Location::PINNED, pinned),
        ("glmf.fitq2.mtp.load", p::Location::HOST, pageable),
    ] {
        if bytes > 0 {
            process.allocations.push(p::Allocation::buffer(
                id,
                location,
                bytes,
                p::Lifetime {
                    first: p::Phase::DraftLoad,
                    last: p::Phase::DraftLoad,
                },
                Category::Staging,
                "FITQ MTP reader",
            ));
        }
    }
    let (admitted, plans) = admit_rtx(view, input, sms, rtx, process)?;
    Ok((admitted, plans, draft))
}

/// Refuses INT8 decode for expert codes without a program body, by name. [`admit_target`] asks it for every admission.
/// Only slot class X's program has bodies for fq5 and fq5p5 (#1193), so these need an answer from the installed
/// programs: `installed` holds the codes those decode. The mount asks it for a paired package before reading that: such a
/// package holds no INT8 programs for these codes, and the refusal would otherwise name a missing file. The drafter's
/// experts are not asked about: its bank checks its own codes.
pub fn check_decode_codes(view: &CheckpointView, decode: Policy, installed: &[usize]) -> Result<()> {
    if decode == Policy::Exact {
        return Ok(());
    }
    view.fitq2().context("GLM Flash FITQ 2.0 manifest missing")?.a8.require_a8()?;
    let decode = fitq_decode::Decode {
        core: Policy::Exact,
        routed: decode,
    };
    // A slot package's `bits` are its class menu, so ask about the checkpoint's own codes.
    for codes in fitq2_layer_codes(view)?.values() {
        decode.check_tiers(&codes.iter().copied().filter(|code| !installed.contains(code)).collect::<Vec<_>>())?;
    }
    Ok(())
}

fn admit_target<'a>(
    view: &'a CheckpointView,
    input: GlmfInputs<'_>,
    sms: usize,
    rtx: Rtx<'_>,
    process: ProcessOwners,
    spark: Rc<BTreeMap<usize, Vec<spark::Rank>>>,
    push: Option<&dyn PushPricing>,
) -> Result<(AdmittedGlmf, Vec<DenseRank<'a>>)> {
    admit_target_with_static(view, input, sms, rtx, process, spark, push, None)
}

#[allow(clippy::too_many_arguments)]
fn admit_target_with_static<'a>(
    view: &'a CheckpointView,
    mut input: GlmfInputs<'_>,
    sms: usize,
    rtx: Rtx<'_>,
    mut process: ProcessOwners,
    spark: Rc<BTreeMap<usize, Vec<spark::Rank>>>,
    push: Option<&dyn PushPricing>,
    static_override: Option<StaticExpertOverride>,
) -> Result<(AdmittedGlmf, Vec<DenseRank<'a>>)> {
    let ranks = input.gpus.len();
    let mut cfg = GlmNextConfig::from_hf(&view.config()?)?;
    cfg.kv_cache = input.cfg.kv_cache;
    ensure!(
        (1..=2).contains(&ranks) && input.layers == input.cfg.layers && *input.cfg == cfg,
        "invalid GLM Flash FITQ target geometry"
    );
    ensure!(
        process.target_arenas.is_empty()
            && process.alternate_target_arenas.is_empty()
            && process.alternate_resident.is_none()
            && process.mount_load.is_none()
            && process.push_required == push.is_some(),
        "conflicting GLM Flash target owners"
    );
    ensure!(
        !input.representation.kda_fp8
            && !input.representation.output_shard
            && input.representation.head
                == cuteafd_loader_placement::family_options::GlmfHeadFormat::Auto,
        "GLM Flash FITQ dense admission requires the native core and vocabulary head"
    );
    let bf16_head = crate::plan::families::glm5_flash::fitq2::bf16_head(view);
    ensure!(
        input.blas_head.bf16() == bf16_head,
        "GLM Flash FITQ: the BLAS head route goes with a BF16 head, which this package {}",
        if bf16_head { "has" } else { "does not have" }
    );
    // Apply the same two-GPU contract as the launch planner before building
    // either whole-MLA profile. TP1 uses Heads with whole tensors.
    resolve_attention(Some(input.attention.mode), ranks, Some(input.attention))?;
    let programs = routed_programs(view)?;
    if rtx.policy.decode == Policy::Int8 {
        fitq_decode::Decode {
            core: Policy::Exact,
            routed: Policy::Int8,
        }
        .check_routed_rows(usize::try_from(input.decode_rows)?)?;
        check_decode_codes(view, rtx.policy.decode, &rtx.int8_codes)?;
    }
    let routed_policy = programs.map_or(rtx.policy, |p| p.rtx(rtx.policy.prefill, rtx.policy.decode));
    let has_static_override = static_override.is_some();
    let workspace_rows = static_override
        .as_ref()
        .map_or_else(
            || {
                usize::try_from(crate::serving_capacity::glmf_expert_rows(
                    input.prefill_rows,
                    input.decode_rows,
                ))
            },
            |ov| Ok(ov.workspace_rows),
        )?;
    let workspace = cuteafd_loader_placement::formats::fitq2::RtxWorkspace {
        rows: workspace_rows,
        policy: routed_policy,
        requests: rtx.requests.iter().try_fold(
            [0usize; 2],
            |mut totals, (name, bytes)| -> Result<_> {
                let slot = usize::from(name == "output");
                totals[slot] = totals[slot]
                    .checked_add(*bytes)
                    .context("FITQ workspace overflow")?;
                Ok(totals)
            },
        )?,
    };
    // Preserve typed geometry errors before checking the worker inventory.
    ensure!(
        spark.is_empty() == (input.spark_ranks == 0) && process.spark_candidates.is_empty(),
        "conflicting Spark inventory"
    );
    let mut routed = Routed::new_with_static(view, &mut input, rtx, push, static_override)?;
    routed.spark = spark;
    let routed = Rc::new(routed);
    let primary = Profile::new(view, &input, routed.clone(), push)?;
    input.resident = primary.resident();
    process.target_arenas = primary.layouts();
    let mut profiles = vec![primary];
    if input.attention.mode == AttentionPlacement::Layers
        && input.cfg.attention.contains(&GlmNextAttention::Mla)
    {
        let mut alternate = input.clone();
        alternate.attention.first_owner ^= 1;
        let profile = Profile::new(view, &alternate, routed, push)?;
        process.alternate_resident = Some(profile.resident());
        process.alternate_target_arenas = profile.layouts();
        profiles.push(profile);
    }
    if push.is_none() && view
        .fitq2()
        .and_then(|m| m.records.get(EMBEDDING))
        .is_some_and(|r| r.kind == Kind::Int8Row)
    {
        // Only mounted_fitq2 keeps a host row decoder and its FP32 scales.
        // Push decodes once using the load-time tables, then pushed_bf16
        // gathers directly from the committed device table (DeviceOnly).
        process.allocations.push(p::Allocation::buffer(
            "glmf.fitq2.embedding.scales",
            p::Location::HOST,
            (cfg.vocab_size * size_of::<f32>()) as u64,
            p::Lifetime::TARGET,
            Category::Embedding,
            "FITQ host embedding scales",
        ));
    }
    let mut admitted = prepare_targets(&input, sms, true, process, Some(&profiles))?.admit()?;
    admitted.fitq2_workspace =
        (!admitted.working.rtx_layers.is_empty() || has_static_override).then_some(workspace);
    let placement = &admitted.placement;
    let home = usize::from(embedding_home(placement));
    let profile = profiles
        .into_iter()
        .find(|profile| {
            profile
                .modes
                .iter()
                .copied()
                .eq(placement.layers.iter().map(|layer| layer.mode))
        })
        .context("unsolved GLM Flash FITQ layer ownership")?;
    let plans = profile
        .homes
        .into_iter()
        .nth(home)
        .context("invalid solved embedding rank")?;
    ensure!(
        admitted.solved.decisions.embedding == Some(p::EmbeddingHome::Device(home as u8)),
        "GLM Flash FITQ embedding alias disagrees with solver"
    );
    Ok((admitted, plans))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        placement::families::glm5_flash::fixture::inputs,
        plan::families::glm5_flash::fitq2::generate_with_geometry,
    };
    use cuteafd_loader_plan::plan::PlanInput;

    #[test]
    fn glmf_fitq2_tp1_layers_requires_two_coordinators() -> Result<()> {
        let dir = tempfile::tempdir()?;
        generate_with_geometry(dir.path(), 512, 256)?;
        let source = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let view = source.checkpoint().view.as_ref().unwrap();
        let cfg = GlmNextConfig::from_hf(&view.config()?)?;
        let mut input = inputs(&cfg, 1, inventory::PRO_TOTAL_BYTES);
        input.attention.mode = AttentionPlacement::Layers;
        let process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30);
        let err = admit_rtx(
            view,
            input,
            188,
            Rtx {
                devices: &[0],
                policy: Policy::Exact.into(),
                requests: vec![("scratch".into(), 1), ("output".into(), 1)],
                int8_codes: vec![],
            },
            process,
        )
        .err()
        .context("accepted TP1 Layers")?;
        assert!(matches!(
            err.downcast_ref::<PlacementError>(),
            Some(PlacementError::AttentionPlacement {
                mode: AttentionPlacement::Layers,
                ..
            })
        ));
        Ok(())
    }

    #[test]
    fn glmf_fitq2_rejects_duplicate_devices() -> Result<()> {
        let dir = tempfile::tempdir()?;
        generate_with_geometry(dir.path(), 512, 256)?;
        let source = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let view = source.checkpoint().view.as_ref().unwrap();
        let cfg = GlmNextConfig::from_hf(&view.config()?)?;
        let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        input.spark_ranks = 0;
        let err = Routed::new(
            view,
            &mut input,
            Rtx {
                devices: &[1, 1],
                policy: Policy::Exact.into(),
                requests: vec![("scratch".into(), 3 << 20), ("output".into(), 2 << 20)],
                int8_codes: vec![],
            },
            None,
        )
        .err()
        .context("accepted duplicate physical devices")?;
        assert!(err.to_string().contains("distinct local RTX device"));
        Ok(())
    }

    #[test]
    fn glmf_fitq2_rejects_inventory_drift_and_legacy_workspace() -> Result<()> {
        let dir = tempfile::tempdir()?;
        generate_with_geometry(dir.path(), 512, 256)?;
        let source = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let view = source.checkpoint().view.as_ref().unwrap();
        let cfg = GlmNextConfig::from_hf(&view.config()?)?;
        let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        input.spark_ranks = 0;
        let err = Routed::new(
            view,
            &mut input,
            Rtx {
                devices: &[0, 1],
                policy: Policy::Exact.into(),
                requests: vec![("scratch".into(), 256), ("output".into(), 256)],
                int8_codes: vec![],
            },
            None,
        )
        .err()
        .context("accepted legacy workspace")?;
        assert!(err.to_string().contains("legacy expert workspace"));

        let programs = routed_programs(view)?.unwrap();
        let (_, mut inventory) = routed_slices(view, 2, false, false)?;
        let routed = plan_routed_staging_abi(
            view,
            2,
            1,
            false,
            false,
            ExpertTileOrder::InputMajor,
            programs.abi(),
        )?;
        let shards = routed_layers(&cfg, &routed, &inventory, programs)?.unwrap();
        routed_arena(&shards, cfg.experts, false, 2, 1, 0)?;
        assert!(routed_arena(&shards, cfg.experts, false, 2, 0, 0).is_err());
        assert!(routed_arena(&shards, cfg.experts, true, 2, 1, 0).is_err());
        // Preserve the rank total but move payload between layers.
        let mut layers = inventory.values_mut();
        layers.next().unwrap().tiles += 256;
        layers.next().unwrap().tiles -= 256;
        let err = routed_layers(&cfg, &routed, &inventory, programs).unwrap_err();
        assert!(err.to_string().contains("disagrees with inventory"));
        Ok(())
    }

    #[test]
    fn glmf_fitq2_dense_only_reader_follows_embedding_without_onboarding() -> Result<()> {
        use crate::plan::families::glm5_flash::fitq2::generate_with_dense_prefix;
        use cuteafd_loader_plan::plan::encoder::{EncoderKind, EncoderPlacement};
        let dir = tempfile::tempdir()?;
        generate_with_dense_prefix(dir.path(), 512, 8192, 2)?;
        let source = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let view = source.checkpoint().view.as_ref().unwrap();
        let cfg = GlmNextConfig::from_hf(&view.config()?)?;
        assert!(cfg.dense.iter().all(|&dense| dense));
        // Without an encoder the next variable index is out of bounds. With one,
        // force option 1 so an accidental dependency on option 0 loses the reader.
        for encoder in [false, true] {
            let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
            input.spark_ranks = 0;
            input.prefill_lanes = 1;
            input.drafter_bytes = 0;
            input.drafter_weights = ResidentWeights(0);
            input.expert_workspace = 0;
            input.tp2_workspace = [0; 2];
            let mut process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30);
            if encoder {
                process.encoders = [EncoderKind::Rtx { gpu: 0 }, EncoderKind::Off]
                    .into_iter()
                    .map(|kind| EncoderPlacement {
                        kind,
                        weights: 128 << 30,
                        scratch: 4096,
                        replicas: vec![],
                        reason: "dense-only test".into(),
                        shortfall: 0,
                    })
                    .collect();
            }
            let (admitted, plans) = admit_rtx(
                view,
                input,
                188,
                Rtx {
                    devices: &[1, 0],
                    policy: Policy::Exact.into(),
                    requests: vec![],
                    int8_codes: vec![],
                },
                process,
            )?;
            assert_eq!(admitted.solved.decisions.encoder, encoder.then_some(1));
            assert!(admitted.fitq2_workspace.is_none());
            let facts = &admitted.solved.facts;
            let readers: Vec<_> = facts
                .allocations
                .iter()
                .filter(|a| a.group == "FITQ target reader")
                .collect();
            assert_eq!(readers.len(), 2);
            assert_eq!(
                readers.iter().map(|a| a.bytes).sum::<u64>(),
                plans
                    .iter()
                    .map(DenseRank::peak_transient_bytes)
                    .max()
                    .unwrap()
            );
            let pinned = readers
                .iter()
                .find(|r| r.location == p::Location::PINNED)
                .unwrap();
            for rank in 0..2 {
                assert!(
                    facts
                        .driver_page_tables
                        .iter()
                        .any(|m| m.backing == pinned.id
                            && m.model == p::DriverPageTableModel::Sm120Portable
                            && m.mapped_bytes == pinned.bytes
                            && m.location == p::Location::coordinator(rank))
                );
            }
        }
        Ok(())
    }

    #[test]
    fn glmf_fitq2_mtp_admission() -> Result<()> {
        for code in [
            "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75",
            "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6", "plain8", "bf16",
        ] {
            check_mtp_admission(code)?;
        }
        Ok(())
    }

    fn check_mtp_admission(code: &str) -> Result<()> {
        use crate::plan::families::glm5_flash::fitq2::generate_fixture;
        let dir = tempfile::tempdir()?;
        generate_fixture(dir.path(), 512, 256, 0, Some(code))?;
        let source = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let view = source.checkpoint().view.as_ref().unwrap();
        let cfg = GlmNextConfig::from_hf(&view.config()?)?;
        for ranks in 1..=2 {
            let mut input = inputs(&cfg, ranks, inventory::PRO_TOTAL_BYTES);
            input.spark_ranks = 0;
            input.prefill_lanes = 1;
            input.expert_workspace = 0;
            input.tp2_workspace = [0; 2];
            let process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30);
            let rtx = || Rtx {
                devices: &[3, 1][..ranks],
                policy: Policy::Exact.into(),
                requests: vec![("scratch".into(), 3 << 20), ("output".into(), 2 << 20)],
                int8_codes: vec![],
            };
            assert!(admit_rtx_with_mtp(view, input.clone(), 188, rtx(), process.clone()).is_err());
            input.drafter_bytes = 0;
            input.drafter_weights = ResidentWeights(0);
            let (target, _) = admit_rtx(view, input.clone(), 188, rtx(), process.clone())?;
            let (admitted, plans, draft) = admit_rtx_with_mtp(view, input, 188, rtx(), process)?;
            assert!(plans.iter().all(|plan| plan.mtp_routed().is_none()));
            assert_eq!(target.solved.decisions.draft_home, None);
            assert_eq!(admitted.solved.decisions.draft_home, Some(0));
            let layout = draft.layout();
            assert!(
                !target
                    .solved
                    .facts
                    .allocations
                    .iter()
                    .any(|a| a.id == layout.id() || a.group == "FITQ MTP reader")
            );
            let facts = &admitted.solved.facts;
            let roots: Vec<_> = facts
                .allocations
                .iter()
                .filter(|a| a.id == layout.id())
                .collect();
            assert_eq!(roots.len(), 1);
            assert_eq!(roots[0].location, p::Location::coordinator(0));
            assert_eq!(roots[0].bytes, layout.bytes() as u64);
            assert_eq!(
                roots[0].lifetime,
                p::Lifetime {
                    first: p::Phase::DraftLoad,
                    last: p::Phase::Growth
                }
            );
            assert_eq!(
                facts
                    .resident_weights
                    .iter()
                    .filter(|w| w.id == layout.id())
                    .map(|w| w.weights.0)
                    .collect::<Vec<_>>(),
                [layout.bytes() as u64]
            );
            let readers: Vec<_> = facts
                .allocations
                .iter()
                .filter(|a| a.group == "FITQ MTP reader")
                .collect();
            let load = p::Lifetime {
                first: p::Phase::DraftLoad,
                last: p::Phase::DraftLoad,
            };
            assert!(readers.iter().all(|a| a.lifetime == load));
            assert_eq!(
                readers.iter().map(|a| a.bytes).sum::<u64>(),
                draft.peak_transient_bytes()
            );
            let pinned = readers
                .iter()
                .find(|a| a.location == p::Location::PINNED)
                .unwrap();
            assert_eq!(pinned.bytes, draft.absorptions()[0].pinned as u64);
            assert_eq!(
                facts
                    .driver_page_tables
                    .iter()
                    .filter(|m| m.backing == pinned.id
                        && m.mapped_bytes == pinned.bytes
                        && m.lifetime == load)
                    .count(),
                ranks
            );
        }
        Ok(())
    }

    #[test]
    fn glmf_fitq2_local_admission() -> Result<()> {
        let dir = tempfile::tempdir()?;
        generate_with_geometry(dir.path(), 512, 8192)?;
        let source = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let view = source.checkpoint().view.as_ref().unwrap();
        let cfg = GlmNextConfig::from_hf(&view.config()?)?;
        let mut whole = 0;
        for (ranks, mode, expected) in [
            (1, AttentionPlacement::Heads, 0),
            (2, AttentionPlacement::Heads, 1),
            (2, AttentionPlacement::Layers, 0),
            (2, AttentionPlacement::Layers, 1),
        ] {
            let mut input = inputs(&cfg, ranks, inventory::PRO_TOTAL_BYTES);
            input.attention.mode = mode;
            if ranks == 2 {
                let Baseline::Planned { loaded_bytes, .. } = &mut input.gpus[1 - expected].1 else {
                    unreachable!()
                };
                *loaded_bytes += 8 << 30;
            }
            input.spark_ranks = 0;
            input.prefill_lanes = 1;
            input.drafter_bytes = 0;
            input.drafter_weights = ResidentWeights(0);
            let process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30);
            let devices = &[3, 1][..ranks];
            let requests = [3 << 20, 2 << 20];
            let policy = if expected == 1 {
                Policy::Int8
            } else {
                Policy::Exact
            };
            input.experts.clear();
            input.expert_workspace = 0;
            input.tp2_workspace = [0; 2];
            let (admitted, plans) = admit_rtx(
                view,
                input,
                188,
                Rtx {
                    devices,
                    policy: policy.into(),
                    requests: vec![
                        ("scratch".into(), requests[0]),
                        ("output".into(), requests[1]),
                    ],
                    int8_codes: vec![],
                },
                process,
            )?;
            let home = usize::from(embedding_home(&admitted.placement));
            assert_eq!(home, expected);
            let facts = &admitted.solved.facts;
            let aliases = facts
                .allocations
                .iter()
                .filter(|a| a.category == Category::Embedding)
                .collect::<Vec<_>>();
            assert_eq!(aliases.len(), 1);
            assert_eq!(
                aliases[0].view.as_ref().unwrap().backing,
                plans[home].layout().id()
            );
            assert!(
                admitted
                    .placement
                    .items
                    .iter()
                    .flatten()
                    .all(|item| item.category != Category::Embedding || item.bytes == 0)
            );
            let staging = facts
                .allocations
                .iter()
                .filter(|a| a.group == "FITQ target reader")
                .collect::<Vec<_>>();
            let peak = plans
                .iter()
                .map(DenseRank::peak_transient_bytes)
                .max()
                .unwrap();
            let pinned = plans
                .iter()
                .flat_map(|plan| plan.absorptions())
                .map(|a| a.pinned as u64)
                .max()
                .unwrap();
            assert!(pinned > 0 && pinned < peak);
            assert_eq!(staging.len(), 2);
            assert_eq!(staging.iter().map(|a| a.bytes).sum::<u64>(), peak);
            let load = p::Lifetime {
                first: p::Phase::Load,
                last: p::Phase::Load,
            };
            assert!(staging.iter().all(|a| a.lifetime == load));
            let reader = staging
                .iter()
                .find(|a| a.location == p::Location::PINNED)
                .unwrap();
            assert_eq!(reader.bytes, pinned);
            let mappings = facts
                .driver_page_tables
                .iter()
                .filter(|m| m.backing == reader.id)
                .collect::<Vec<_>>();
            assert_eq!(mappings.len(), ranks);
            for rank in 0..ranks {
                assert!(
                    mappings
                        .iter()
                        .any(|m| m.location == p::Location::coordinator(rank as u8)
                            && m.mapped_bytes == pinned
                            && m.lifetime == load)
                );
            }
            assert!(
                !facts.allocations.iter().any(|a| a.group == "target weights"
                    || a.group
                        == cuteafd_loader_placement::shared::dense_read::DEVICE_STAGING_OWNER)
            );
            let mut combined = 0;
            for (rank, plan) in plans.iter().enumerate() {
                // Two layers, each with one Q2 and one Q3 expert, three matrices each.
                // F16 rotations have four slots (two experts x two tiers).
                let h = 256u64;
                let i = 256 / ranks as u64;
                let tiles = 3 * h * i * (2 + 3) / 8;
                let scales = 2 * (2 * i + h) * 4;
                let rotations = 4 * 3 * (h + i) * 2;
                // Four separately aligned descriptor, map, dummy and unit tables.
                // Each of four scale views has a 16-byte header. Seven gaps of
                // 240 bytes include one between layers. The final view has no tail.
                let bytes = 2 * (tiles + scales + rotations + 4 * 256 + 4 * 16) + 7 * (256 - 16);
                let location = p::Location::coordinator(rank as u8);
                let weights = facts
                    .allocations
                    .iter()
                    .filter(|a| a.location == location && a.category == Category::Experts)
                    .collect::<Vec<_>>();
                assert_eq!(weights.len(), 1);
                assert!(
                    weights[0]
                        .id
                        .starts_with(&format!("experts.fitq2.gpu.{}.", devices[rank]))
                );

                assert_eq!(weights[0].bytes, bytes);
                // Only intermediate-axis storage splits. Hidden-axis down scales,
                // hidden rotations, descriptors, headers and gaps are replicated.
                let replicated =
                    2 * (2 * h * 4 + 4 * 3 * h * 2 + 4 * 256 + 4 * 16) + 7 * (256 - 16);
                combined += weights[0].bytes - replicated;
                assert_eq!(
                    facts
                        .resident_weights
                        .iter()
                        .filter(|w| w.id == weights[0].id)
                        .map(|w| (w.location, w.weights.0))
                        .collect::<Vec<_>>(),
                    [(location, bytes)]
                );
                let workspace = facts
                    .allocations
                    .iter()
                    .filter(|a| a.location == location && a.group == "FITQ RTX workspace")
                    .collect::<Vec<_>>();
                assert_eq!(workspace.len(), 2);
                for (name, bytes) in ["scratch", "output"].into_iter().zip(requests) {
                    let id = format!("glmf.fitq2.workspace.{rank}.{name}");
                    assert_eq!(
                        workspace.iter().find(|a| a.id == id).unwrap().bytes,
                        bytes as u64
                    );
                    assert!(!facts.resident_weights.iter().any(|w| w.id == id));
                }
                let peak = if ranks == 1 {
                    admitted.placement.expert_ranges[rank].peak_bytes
                } else {
                    admitted.placement.tp2.as_ref().unwrap().peak_bytes[rank]
                };
                assert_eq!(
                    peak,
                    weights[0].bytes + requests.iter().sum::<usize>() as u64
                );
                let layout = plan.layout();
                let roots = facts
                    .allocations
                    .iter()
                    .filter(|a| a.id == layout.id())
                    .collect::<Vec<_>>();
                assert_eq!(roots.len(), 1);
                assert_eq!(roots[0].bytes, layout.bytes() as u64);
                assert_eq!(roots[0].location, p::Location::coordinator(rank as u8));
                assert_eq!(layout.view(EMBEDDING).is_some(), rank == home);
                let owns_mla = match admitted.placement.layers[1].mode {
                    LayerMode::Whole { gpu, .. } => usize::from(gpu) == rank,
                    _ => true,
                };
                assert_eq!(plan.absorptions().len(), usize::from(owns_mla));
            }
            if ranks == 1 {
                whole = combined;
            } else {
                assert_eq!(combined, whole);
            }
        }
        Ok(())
    }

    /// The vision tower is counted once, on the card of the encoder, and nowhere with vision off.
    #[test]
    fn glmf_fitq2_tower_is_admitted_once_on_its_card() -> Result<()> {
        use crate::plan::families::glm5_flash::fitq2::add_tower;
        use cuteafd_loader_plan::plan::encoder::{EncoderKind, EncoderPlacement};
        const TOWER: u64 = 3 << 20;
        let dirs = [tempfile::tempdir()?, tempfile::tempdir()?];
        for dir in &dirs {
            generate_with_geometry(dir.path(), 512, 8192)?;
        }
        add_tower(dirs[1].path());
        for (ranks, card) in [(1, None), (1, Some(0)), (2, None), (2, Some(0)), (2, Some(1))] {
            let admit = |dir: &std::path::Path| -> Result<_> {
                let source = PlanInput::open_with_families(dir, crate::FAMILIES)?;
                let view = source.checkpoint().view.as_ref().unwrap();
                let cfg = GlmNextConfig::from_hf(&view.config()?)?;
                let mut input = inputs(&cfg, ranks, inventory::PRO_TOTAL_BYTES);
                input.spark_ranks = 0;
                input.prefill_lanes = 1;
                input.drafter_bytes = 0;
                input.drafter_weights = ResidentWeights(0);
                input.experts.clear();
                input.expert_workspace = 0;
                input.tp2_workspace = [0; 2];
                let rtx = Rtx {
                    devices: &[0, 1][..ranks],
                    policy: Policy::Exact.into(),
                    requests: vec![("scratch".into(), 3 << 20), ("output".into(), 2 << 20)],
                    int8_codes: vec![],
                };
                let mut process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30);
                process.encoders = vec![EncoderPlacement {
                    kind: card.map_or(EncoderKind::Off, |gpu| EncoderKind::Rtx { gpu }),
                    weights: if card.is_some() { TOWER } else { 0 },
                    scratch: if card.is_some() { 4096 } else { 0 },
                    replicas: vec![],
                    reason: "test".into(),
                    shortfall: 0,
                }];
                let (admitted, _) = admit_rtx(view, input, 188, rtx, process)?;
                Ok(admitted)
            };
            let [without, with] = [admit(dirs[0].path())?, admit(dirs[1].path())?];
            assert_eq!(without.solved.decisions, with.solved.decisions);
            let all = |admitted: &AdmittedGlmf| {
                admitted.solved.facts.allocations.iter()
                    .map(|a| (a.id.clone(), a.bytes, format!("{:?}", a.location))).collect::<Vec<_>>()
            };
            assert_eq!(all(&without), all(&with), "{ranks} cards, tower on {card:?}");
            let tower = with.solved.facts.allocations.iter()
                .filter(|a| a.id.starts_with("glmf.encoder.") && a.id.ends_with(".weights"))
                .map(|a| (a.location, a.bytes)).collect::<Vec<_>>();
            let want = card.map(|gpu| (p::Location::coordinator(gpu as u8), TOWER));
            assert_eq!(tower, want.into_iter().collect::<Vec<_>>());
        }
        Ok(())
    }

    /// The solver sees a head without output rotation as a BF16 one, with the BLAS head route. The route and the head
    /// must go together.
    #[test]
    fn glmf_fitq2_head_without_output_rotation_is_admitted_as_bf16() -> Result<()> {
        use crate::plan::families::glm5_flash::fitq2::store_head;
        use p::serving::BlasHead;
        let dirs = [tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?];
        for dir in &dirs {
            generate_with_geometry(dir.path(), 512, 8192)?;
        }
        store_head(dirs[0].path(), false);
        store_head(dirs[1].path(), true);
        for ranks in [1, 2] {
            let admit = |dir: &std::path::Path, route: BlasHead| -> Result<_> {
                let source = PlanInput::open_with_families(dir, crate::FAMILIES)?;
                let view = source.checkpoint().view.as_ref().unwrap();
                let cfg = GlmNextConfig::from_hf(&view.config()?)?;
                let mut input = inputs(&cfg, ranks, inventory::PRO_TOTAL_BYTES);
                input.blas_head = route;
                input.spark_ranks = 0;
                input.prefill_lanes = 1;
                input.drafter_bytes = 0;
                input.drafter_weights = ResidentWeights(0);
                input.experts.clear();
                input.expert_workspace = 0;
                input.tp2_workspace = [0; 2];
                let rtx = Rtx {
                    devices: &[0, 1][..ranks],
                    policy: Policy::Exact.into(),
                    requests: vec![("scratch".into(), 3 << 20), ("output".into(), 2 << 20)],
                    int8_codes: vec![],
                };
                let process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30);
                Ok(admit_rtx(view, input, 188, rtx, process)?.0)
            };
            let [bf16, plain] = [admit(dirs[0].path(), BlasHead::TensorLt)?, admit(dirs[1].path(), BlasHead::TensorLt)?];
            assert_eq!(bf16.solved.decisions, plain.solved.decisions);
            let on_cards = |admitted: &AdmittedGlmf| {
                admitted.solved.facts.allocations.iter()
                    .filter(|a| matches!(a.location.device, p::Device::Coordinator(_)))
                    .map(|a| (a.id.clone(), a.bytes, format!("{:?}", a.location))).collect::<Vec<_>>()
            };
            assert_eq!(on_cards(&bf16), on_cards(&plain));
            for (dir, route) in [(&dirs[0], BlasHead::Native), (&dirs[1], BlasHead::Native), (&dirs[2], BlasHead::TensorLt)] {
                let error = admit(dir.path(), route).err().context("admitted a head on the wrong route")?;
                assert!(format!("{error:#}").contains("the BLAS head route goes with a BF16 head"), "{error:#}");
            }
        }
        Ok(())
    }

    /// The BF16 table stays on one card. Only `int8row` retains scales for host gathers.
    #[test]
    fn glmf_fitq2_int8row_embedding_is_admitted_as_bf16() -> Result<()> {
        use crate::plan::families::glm5_flash::fitq2::store_embedding;
        use cuteafd_loader_io::formats::fitq2::Bf16Rows;
        const VOCAB: usize = 8192;
        let dirs = [tempfile::tempdir()?, tempfile::tempdir()?];
        for (dir, int8row) in dirs.iter().zip([false, true]) {
            generate_with_geometry(dir.path(), 512, VOCAB)?;
            store_embedding(dir.path(), int8row);
        }
        let open = |dir: &tempfile::TempDir| PlanInput::open_with_families(dir.path(), crate::FAMILIES);
        let sources = [open(&dirs[0])?, open(&dirs[1])?];
        let [exact, quantized] = sources.each_ref().map(|source| source.checkpoint().view.as_ref().unwrap());
        let reader = Bf16Rows::open(quantized.snapshot(), quantized.fitq2().unwrap(), EMBEDDING)?;
        let retained = reader.retained_scale_bytes() as u64;
        assert_eq!(retained, VOCAB as u64 * 4);
        let mut homes = std::collections::BTreeSet::new();
        for (ranks, loaded) in [(1, 0), (2, 0), (2, 1)] {
            let admit = |view: &CheckpointView| -> Result<_> {
                let cfg = GlmNextConfig::from_hf(&view.config()?)?;
                let mut input = inputs(&cfg, ranks, inventory::PRO_TOTAL_BYTES);
                if ranks == 2 {
                    let Baseline::Planned { loaded_bytes, .. } = &mut input.gpus[loaded].1 else { unreachable!() };
                    *loaded_bytes += 8 << 30;
                }
                input.spark_ranks = 0;
                input.prefill_lanes = 1;
                input.drafter_bytes = 0;
                input.drafter_weights = ResidentWeights(0);
                input.experts.clear();
                input.expert_workspace = 0;
                input.tp2_workspace = [0; 2];
                let rtx = Rtx {
                    devices: &[0, 1][..ranks],
                    policy: Policy::Exact.into(),
                    requests: vec![("scratch".into(), 3 << 20), ("output".into(), 2 << 20)],
                    int8_codes: vec![],
                };
                let process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30);
                let (admitted, plans) = admit_rtx(view, input, 188, rtx, process)?;
                let decoded = plans.iter().map(|plan| plan.decoded().len()).collect::<Vec<_>>();
                Ok((admitted, decoded))
            };
            let [(bf16, none), (int8, decoded)] = [admit(exact)?, admit(quantized)?];
            let home = usize::from(embedding_home(&int8.placement));
            homes.insert((ranks, home));
            assert!(none.iter().all(|&n| n == 0));
            assert_eq!(decoded, (0..ranks).map(|rank| usize::from(rank == home)).collect::<Vec<_>>());
            assert_eq!(bf16.solved.decisions, int8.solved.decisions);
            let on_cards = |admitted: &AdmittedGlmf| {
                admitted.solved.facts.allocations.iter()
                    .filter(|a| matches!(a.location.device, p::Device::Coordinator(_)))
                    .map(|a| (a.id.clone(), a.bytes, format!("{:?}", a.location))).collect::<Vec<_>>()
            };
            assert_eq!(on_cards(&bf16), on_cards(&int8));
            for (admitted, int8row) in [(&bf16, false), (&int8, true)] {
                let (table, scales): (Vec<_>, Vec<_>) = admitted.solved.facts.allocations.iter()
                    .filter(|a| a.category == Category::Embedding)
                    .partition(|a| a.view.is_some());
                assert_eq!(table.len(), 1);
                assert_eq!(table[0].location, p::Location::coordinator(home as u8));
                assert_eq!(table[0].bytes, VOCAB as u64 * 512);
                assert_eq!(scales.len(), usize::from(int8row));
                if let Some(owner) = scales.first() {
                    assert_eq!(owner.id, "glmf.fitq2.embedding.scales");
                    assert_eq!(owner.location, p::Location::HOST);
                    assert_eq!(owner.lifetime, p::Lifetime::TARGET);
                    assert_eq!(owner.bytes, retained);
                }
            }
        }
        assert_eq!(homes.into_iter().collect::<Vec<_>>(), [(1, 0), (2, 0), (2, 1)]);
        Ok(())
    }

    #[test]
    fn glmf_fitq2_admit_rtx_routed_int8_decode_policy_and_decode_rows_cap() -> Result<()> {
        let dir = tempfile::tempdir()?;
        generate_with_geometry(dir.path(), 512, 8192)?;
        let source = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let view = source.checkpoint().view.as_ref().unwrap();
        let cfg = GlmNextConfig::from_hf(&view.config()?)?;
        let int8 = RoutedPrograms {
            prefill: Policy::Exact,
            decode: Policy::Int8,
            c6_decode: false,
        };
        let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        input.spark_ranks = 0;
        input.prefill_lanes = 1;
        input.decode_rows = 64;
        input.drafter_bytes = 0;
        input.drafter_weights = ResidentWeights(0);
        input.experts.clear();
        input.expert_workspace = 0;
        input.tp2_workspace = [0; 2];
        let process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30);
        let admit = |view: &CheckpointView| admit_rtx(
            view,
            input.clone(),
            188,
            Rtx {
                devices: &[0, 1],
                policy: int8,
                requests: vec![("scratch".into(), 3 << 20), ("output".into(), 2 << 20)],
                int8_codes: vec![],
            },
            process.clone(),
        ).map(|(admitted, _)| admitted);
        let admitted = admit(view)?;
        assert_eq!(admitted.fitq2_workspace.unwrap().policy, int8);

        // With exact prefill, decode alone requires the 128-column activation contract.
        let path = dir.path().join(cuteafd_loader_io::formats::fitq2::MANIFEST);
        let mut manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        for block in [64.into(), serde_json::Value::Null] {
            manifest["meta"]["a8_block_size"] = block;
            std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
            let other = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
            let err = admit(other.checkpoint().view.as_ref().unwrap()).err().context("accepted incompatible INT8")?;
            assert!(err.to_string().contains("a8_block_size=128"), "{err:#}");
        }

        // Two launches take 128 rows, and nothing takes more.
        let mut wide = |rows| {
            input.decode_rows = rows;
            admit_rtx(
                view,
                input.clone(),
                188,
                Rtx {
                    devices: &[0, 1],
                    policy: int8,
                    requests: vec![("scratch".into(), 3 << 20), ("output".into(), 2 << 20)],
                    int8_codes: vec![],
                },
                process.clone(),
            )
        };
        wide(128)?;
        let err = wide(129).err().context("accepted decode_rows=129 with routed INT8 decode")?;
        assert!(err.to_string().contains("DECODE_ROWS is 129"), "{err:#}");
        Ok(())
    }

    /// Callers of the admission that never went through the mount get the same refusal, with and without the drafter.
    #[test]
    fn glmf_fitq2_admission_refuses_int8_decode_of_codes_without_a_body() -> Result<()> {
        use crate::plan::families::glm5_flash::fitq2::generate_fixture_with_codes;
        use cuteafd_loader_io::formats::{exl3_storage::{FITQ_Q3K5, FITQ_Q3K5P5}, fitq2::slots::{SlotClass, SlotKernel}};
        for (codes, unasked) in [
            (&["fq4", "fq4p5", "fq6"][..], &[][..]),
            (&["fq4", "fq4p5", "fq5"][..], &[FITQ_Q3K5][..]),
            (&["fq5", "fq5p5", "fq6"][..], &[FITQ_Q3K5, FITQ_Q3K5P5][..]),
        ] {
            let dir = tempfile::tempdir()?;
            // Only the second layer has the codes in question, so every layer has to be asked about.
            generate_fixture_with_codes(dir.path(), 512, 8192, 0, Some("fq6"), &[&["fq4"], codes], &["fq2", "fq3"])?;
            let source = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
            let view = source.checkpoint().view.as_ref().unwrap();
            let cfg = GlmNextConfig::from_hf(&view.config()?)?;
            for ranks in 1..=2 {
                let mut input = inputs(&cfg, ranks, inventory::PRO_TOTAL_BYTES);
                input.spark_ranks = 0;
                input.prefill_lanes = 1;
                input.decode_rows = 64;
                input.drafter_bytes = 0;
                input.drafter_weights = ResidentWeights(0);
                input.experts.clear();
                input.expert_workspace = 0;
                input.tp2_workspace = [0; 2];
                let process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30);
                let class = |class| SlotKernel::A8Decode.menu(class).to_vec();
                // What the installed INT8 programs decode: nothing is known, class H's program, class X's.
                for (decode, int8_codes) in [(Policy::Exact, vec![]), (Policy::Int8, vec![]), (Policy::Int8, class(SlotClass::H)),
                    (Policy::Int8, class(SlotClass::X))] {
                    let int8 = unasked.iter().all(|code| int8_codes.contains(code));
                    let rtx = || Rtx {
                        int8_codes: int8_codes.clone(),
                        devices: &[3, 1][..ranks],
                        policy: RoutedPrograms { prefill: Policy::Exact, decode, c6_decode: false },
                        requests: vec![("scratch".into(), 4 << 20), ("output".into(), 2 << 20)],
                    };
                    for (path, admitted) in [
                        ("admit_rtx", admit_rtx(view, input.clone(), 188, rtx(), process.clone()).map(|_| ())),
                        ("admit_rtx_with_mtp", admit_rtx_with_mtp(view, input.clone(), 188, rtx(), process.clone()).map(|_| ())),
                    ] {
                        let label = format!("{path} {codes:?} at {decode:?} with programs for {int8_codes:?}, {ranks} RTX");
                        if int8 || decode == Policy::Exact {
                            admitted.context(label)?;
                            continue;
                        }
                        let error = admitted.err().with_context(|| format!("accepted {label}"))?;
                        assert!(error.is::<fitq_decode::NoInt8>() && error.to_string().contains("no fq5 or fq5p5 form"),
                            "{label}: {error:#}");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn glmf_fitq2_slot_local_admission_exact_arena_bytes() -> Result<()> {
        use crate::plan::families::glm5_flash::fitq2::generate_fixture_with_codes;
        use cuteafd_loader_io::formats::exl3_storage::{
            FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2, FITQ_FQ3, FITQ_Q3K2P5, FITQ_Q3K4P5, FITQ_Q3K5, tile_bytes,
        };
        use cuteafd_loader_placement::formats::fitq2::Fitq2RoutedAbi;

        // Include the widest routed triple from the GLM Flash Fisher allocation.
        for (label, layer0_codes, layer0_markers, expected_c6) in [
            (
                "slots-L-c6",
                &["fq1p25", "fq1p75", "fq2"][..],
                &[FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2][..],
                true,
            ),
            (
                "slots-H-generic",
                &["fq4", "fq4p5", "fq5"][..],
                &[4, FITQ_Q3K4P5, FITQ_Q3K5][..],
                false,
            ),
            (
                "slots-M-generic",
                &["fq2", "fq2p5", "fq3"][..],
                &[FITQ_FQ2, FITQ_Q3K2P5, FITQ_FQ3][..],
                false,
            ),
        ] {
            let dir = tempfile::tempdir()?;
            generate_fixture_with_codes(
                dir.path(),
                512,
                8192,
                0,
                None,
                &[layer0_codes, &["fq2"]],
                &[],
            )?;
            let source = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
            let view = source.checkpoint().view.as_ref().unwrap();
            let cfg = GlmNextConfig::from_hf(&view.config()?)?;
            assert_eq!(cfg.experts, 3);
            let programs = routed_programs(view)?.unwrap();
            assert_eq!(programs.abi(), Fitq2RoutedAbi::Slots, "{label}");

            for ranks in 1..=2 {
                let mut input = inputs(&cfg, ranks, inventory::PRO_TOTAL_BYTES);
                input.spark_ranks = 0;
                input.prefill_lanes = 1;
                input.drafter_bytes = 0;
                input.drafter_weights = ResidentWeights(0);
                input.experts.clear();
                input.expert_workspace = 0;
                input.tp2_workspace = [0; 2];
                let process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30);
                let requests = [4 << 20, 2 << 20];
                let (admitted, _) = admit_rtx(
                    view,
                    input,
                    188,
                    Rtx {
                        devices: &[3, 1][..ranks],
                        policy: Policy::Exact.into(),
                        requests: vec![
                            ("scratch".into(), requests[0]),
                            ("output".into(), requests[1]),
                        ],
                        int8_codes: vec![],
                    },
                    process,
                )?;
                let ws = admitted.fitq2_workspace.expect(label);
                assert_eq!(ws.policy.c6_decode, expected_c6, "{label} ranks={ranks}");

                // Independently hand-compute exact slot-ABI arena bytes on one rank:
                // - H = 256, I_local = 256 / ranks, E = 3 experts
                // - Slot ABI has ONE E-row rotation set (not E x T!), 3 x E descriptors (36 B -> padded to 256 B),
                //   E global_to_combined (12 B -> padded to 256 B), plus per-slot tiles + 16 B srow header + srow
                //   (no dummy weight buffer, no separate unit table: each Q slot carries its 16 B srow header).
                let h = 256u64;
                let i = 256u64 / ranks as u64;
                let tiles_for = |marker: usize| -> u64 {
                    let tb = tile_bytes(marker) as u64;
                    // gate_proj [I, H] + up_proj [I, H] + down_proj [H, I] = 3 * (I/16)*(H/16) tiles
                    3 * (i / 16) * (h / 16) * tb
                };
                let align256 = |n: u64| n.next_multiple_of(256);
                // Layer 0: 3 slots (1 expert each); Layer 1: 1 slot (all 3 experts = fq2).
                let staged = plan_routed_staging_abi(
                    view,
                    ranks,
                    0,
                    false,
                    false,
                    ExpertTileOrder::InputMajor,
                    Fitq2RoutedAbi::Slots,
                )?;
                let l0 = &staged["model.layers.0.mlp"];
                let l1 = &staged["model.language_model.layers.1.mlp"];
                assert_eq!(l0.tiers.len(), 3);
                assert_eq!(l1.tiers.len(), 1);
                // Verify exact tile bytes match hand formula for every slot.
                let l0_tiles: u64 = layer0_markers.iter().map(|&m| tiles_for(m)).sum();
                let l1_tiles: u64 = 3 * tiles_for(FITQ_FQ2);
                assert_eq!(l0.matrix_bytes.tiles, l0_tiles, "{label}");
                assert_eq!(l1.matrix_bytes.tiles, l1_tiles, "{label}");
                // Verify exact single-E rotation set (3 * E * (H + I) * 2 bytes, independent of slot count!).
                let rot_bytes = 3 * 3 * (h + i) * 2;
                assert_eq!(
                    l0.matrix_bytes.input_signs + l0.matrix_bytes.output_signs,
                    rot_bytes,
                    "{label}"
                );
                assert_eq!(
                    l1.matrix_bytes.input_signs + l1.matrix_bytes.output_signs,
                    rot_bytes,
                    "{label}"
                );
                // Independently walk every arena region across both layers (256-byte aligned except no tail pad).
                let all_regions: Vec<u64> = l0
                    .arena_regions
                    .iter()
                    .chain(&l1.arena_regions)
                    .map(|(_, bytes)| *bytes as u64)
                    .collect();
                let mut expected_arena = 0u64;
                for (idx, &sz) in all_regions.iter().enumerate() {
                    if idx + 1 < all_regions.len() {
                        expected_arena += align256(sz);
                    } else {
                        expected_arena += sz;
                    }
                }
                let options = cuteafd_loader_plan::plan::PlanOptions {
                    placement: cuteafd_loader_plan::plan::ExpertPlacement::Local,
                    layout: Some(cuteafd_loader_plan::plan::layout::LayoutOptions {
                        rtx_bytes: vec![inventory::PRO_TOTAL_BYTES; ranks],
                        ..Default::default()
                    }),
                    inventory_host_memory: Some((16 << 30, 8 << 30)),
                    ..Default::default()
                };
                let report = source.plan(&options)?;
                assert!(!report.fits && !report.placement_supported && !report.executable());
                let a = report.fitq2.unwrap().resident_accounting.unwrap();
                let planned = a.total_resident_bytes
                    - a.exact_bytes
                    - a.dense_matrix_bytes.total()?
                    - a.dense_arena_alignment_bytes;
                assert_eq!(planned, expected_arena, "{label} ranks={ranks}");
                let facts = &admitted.solved.facts;
                for rank in 0..ranks {
                    let loc = p::Location::coordinator(rank as u8);
                    let weights: Vec<_> = facts
                        .allocations
                        .iter()
                        .filter(|a| a.location == loc && a.category == Category::Experts)
                        .collect();
                    assert_eq!(weights.len(), 1);
                    assert_eq!(weights[0].bytes, expected_arena, "{label} rank={rank}");
                }
            }
        }
        Ok(())
    }

    /// #1520 Step 2: opt-in GLM-5-Flash bottom-up static startup fill & partial FITQ 2.0 staging.
    #[test]
    fn glm5_flash_opt_in_static_startup_fill_fills_bottom_up_and_charges_p0_workspace() -> Result<()> {
        use cuteafd_core::expert_cache::{
            ExpertSwapBoundary, StartupFillBudget, V1_MAX_LOCAL_SLOTS_PER_LAYER,
        };
        use cuteafd_loader_placement::{
            formats::fitq2_writer_fixture::materialize_fitq2_writer_3code,
            plan::checkpoint::CoreView,
        };

        let dir = tempfile::tempdir()?;
        materialize_fitq2_writer_3code(dir.path())?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let routed_ids = vec![0usize, 1, 2];
        let exec_ws = 1u64 << 20;
        let budget = StartupFillBudget {
            boundary: ExpertSwapBoundary::Static,
            cache_bytes: 4 << 20,
            per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
            arena_alignment_bytes: 4096,
            exec_workspace_bytes: exec_ws,
            decode_lanes: 1,
            split_work_bytes: 4096,
        };
        let (plan, staged) = plan_static_startup_fill(
            &view,
            &routed_ids,
            0,
            &budget,
            1,
            0,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        assert_eq!(plan.fill_order, vec![0, 1, 2]);
        assert!(plan.ledger.charges_exec_workspace);
        assert_eq!(plan.ledger.exec_workspace_bytes, exec_ws);
        assert_eq!(plan.ledger.other_bytes, 0);
        assert!(!staged.is_empty());
        for (_, layer) in &staged {
            layer.verify_accounting()?;
        }

        // Default `Off` leaves every remote layer empty and charges zero workspace/cache bytes!
        let (off_plan, off_staged) = plan_static_startup_fill(
            &view,
            &routed_ids,
            0,
            &StartupFillBudget {
                boundary: ExpertSwapBoundary::Off,
                ..budget
            },
            1,
            0,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        assert!(off_staged.is_empty());
        assert_eq!(off_plan.ledger.total_card_bytes, 0);
        assert!(!off_plan.ledger.charges_exec_workspace);
        Ok(())
    }

    #[test]
    fn glm5_flash_static_startup_fill_resolves_long_form_layer_prefixes() -> Result<()> {
        use cuteafd_core::expert_cache::{
            ExpertSwapBoundary, StartupFillBudget, V1_MAX_LOCAL_SLOTS_PER_LAYER,
        };
        use cuteafd_loader_placement::{
            formats::fitq2_writer_fixture::materialize_fitq2_writer_3code,
            plan::checkpoint::CoreView,
        };

        let dir = tempfile::tempdir()?;
        materialize_fitq2_writer_3code(dir.path())?;

        // Rewrite `model.layers.` -> `model.language_model.layers.` in metadata and shard headers.
        let rewrite = |s: &str| s.replace("model.layers.", "model.language_model.layers.");
        for name in ["model.safetensors.index.json", "cuteafd.json"] {
            let path = dir.path().join(name);
            let text = std::fs::read_to_string(&path)?;
            std::fs::write(&path, rewrite(&text))?;
        }
        let manifest_path = dir.path().join("fitq_manifest.json");
        let mut manifest: serde_json::Value =
            serde_json::from_str(&rewrite(&std::fs::read_to_string(&manifest_path)?))?;
        if let Some(shards) = manifest["meta"]["shards"].as_array_mut() {
            for shard in shards {
                let file = shard["file"].as_str().unwrap().to_owned();
                let shard_path = dir.path().join(&file);
                let raw = std::fs::read(&shard_path)?;
                let old_hlen = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
                let old_header = std::str::from_utf8(&raw[8..8 + old_hlen])?;
                let mut header_val: serde_json::Value =
                    serde_json::from_str(&rewrite(old_header.trim_end_matches(' ')))?;
                let payload = &raw[8 + old_hlen..];
                let serialize_header = |val: &serde_json::Value| -> Result<String> {
                    let obj = val.as_object().context("FITQ shard header is not an object")?;
                    let mut entries: Vec<(&String, &serde_json::Value)> = obj.iter().collect();
                    entries.sort_by_key(|(k, v)| {
                        if k.as_str() == "__metadata__" {
                            (0u8, 0u64)
                        } else {
                            (1u8, v["data_offsets"][0].as_u64().unwrap_or(0))
                        }
                    });
                    let mut out = String::from("{");
                    for (idx, (k, v)) in entries.into_iter().enumerate() {
                        if idx > 0 {
                            out.push(',');
                        }
                        out.push_str(&serde_json::to_string(k)?);
                        out.push(':');
                        out.push_str(&serde_json::to_string(v)?);
                    }
                    out.push('}');
                    Ok(out)
                };
                let (new_data_offset, new_total, json) = if let Some(pad_entry) = header_val
                    .get("__fitq_shard_pad")
                    .cloned()
                {
                    let pad_start = pad_entry["data_offsets"][0].as_u64().unwrap() as usize;
                    let mut data_off = (8 + serialize_header(&header_val)?.len()).next_multiple_of(256);
                    let mut attempts = 0usize;
                    loop {
                        attempts += 1;
                        ensure!(attempts <= 16, "FITQ shard padding fixpoint did not converge");
                        let total = (data_off + pad_start).next_multiple_of(16384);
                        let new_pad_len = total - data_off - pad_start;
                        let obj = header_val.as_object_mut().unwrap();
                        if new_pad_len == 0 {
                            obj.remove("__fitq_shard_pad");
                        } else {
                            let mut entry = pad_entry.clone();
                            entry["data_offsets"] =
                                serde_json::json!([pad_start as u64, (pad_start + new_pad_len) as u64]);
                            entry["shape"] = serde_json::json!([new_pad_len as u64]);
                            obj.insert("__fitq_shard_pad".into(), entry);
                        }
                        let s = serialize_header(&header_val)?;
                        let next_off = (8 + s.len()).next_multiple_of(256);
                        if next_off == data_off {
                            break (data_off, total, s);
                        }
                        data_off = next_off;
                    }
                } else {
                    let s = serialize_header(&header_val)?;
                    let data_off = (8 + s.len()).next_multiple_of(256);
                    let total = (data_off + payload.len()).next_multiple_of(16384);
                    (data_off, total, s)
                };
                let new_hlen = new_data_offset - 8;
                let mut rebuilt = Vec::with_capacity(new_total);
                rebuilt.extend_from_slice(&(new_hlen as u64).to_le_bytes());
                rebuilt.extend_from_slice(json.as_bytes());
                rebuilt.resize(new_data_offset, b' ');
                let copy_len = payload.len().min(new_total - new_data_offset);
                rebuilt.extend_from_slice(&payload[..copy_len]);
                rebuilt.resize(new_total, 0);
                std::fs::write(&shard_path, &rebuilt)?;
                shard["data_offset"] = serde_json::json!(new_data_offset as u64);
                shard["bytes"] = serde_json::json!(new_total as u64);
            }
        }
        std::fs::write(&manifest_path, serde_json::to_vec(&manifest)?)?;

        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let budget = StartupFillBudget {
            boundary: ExpertSwapBoundary::Static,
            cache_bytes: 4 << 20,
            per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
            arena_alignment_bytes: 256,
            exec_workspace_bytes: 1 << 20,
            decode_lanes: 1,
            split_work_bytes: 4096,
        };
        let (plan, staged) = plan_static_startup_fill(
            &view,
            &[0, 1, 2],
            0,
            &budget,
            1,
            0,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        assert_eq!(plan.fill_order, vec![0, 1, 2]);
        assert!(!staged.is_empty());
        let staged_bytes: u64 = staged.iter().map(|(_, p)| p.arena_bytes).sum();
        assert!(
            staged_bytes <= plan.ledger.cache_arena_bytes + plan.ledger.rotations_bytes,
            "staged_bytes ({staged_bytes}) exceeded ledger charge"
        );
        for (_, layer) in &staged {
            assert!(
                layer.layer_prefix.starts_with("model.language_model.layers."),
                "expected long-form prefix, got {}",
                layer.layer_prefix
            );
            layer.verify_accounting()?;
        }

        // Requesting a layer absent under both long-form and short-form prefixes fails explicitly.
        let missing_err = plan_static_startup_fill(
            &view,
            &[99],
            0,
            &budget,
            1,
            0,
            false,
            ExpertTileOrder::InputMajor,
        )
        .unwrap_err()
        .to_string();
        assert!(
            missing_err.contains("has no expert records for layer 99"),
            "unexpected error: {missing_err}"
        );
        Ok(())
    }
}

/// Library-only `#1520` Step 2a deterministic static startup fill helper for GLM-5-Flash.
///
/// `EXPERT_SWAP_BOUNDARY` is not yet parsed or wired into serving/CLI (waits for Gate 0 + serving
/// hookup). Keeps the first `pinned_layers` routed layers whole-pinned in `P` and fills remaining
/// routed layers bottom-up inside `budget.cache_bytes`, charging `budget.exec_workspace_bytes`
/// cleanly whenever `P == 0 && S > 0`. When `budget.boundary == ExpertSwapBoundary::Off`, returns
/// an empty staged list and zero cache charge (leaving v10 default admission 100% untouched).
#[allow(clippy::too_many_arguments)]
pub fn plan_static_startup_fill(
    view: &CheckpointView,
    routed_layer_ids: &[usize],
    pinned_layers: usize,
    budget: &cuteafd_core::expert_cache::StartupFillBudget,
    world: usize,
    rank: usize,
    a8: bool,
    tile_order: ExpertTileOrder,
) -> Result<(
    cuteafd_core::expert_cache::StartupFillPlan,
    Vec<(usize, cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging)>,
)> {
    use cuteafd_core::expert_cache::{PRIORITY_TIER_STANDARD, plan_deterministic_startup_fill};
    use cuteafd_loader_placement::{
        formats::fitq2::plan_fitq2_static_startup_fill,
        placement::expert_cache::fitq2_startup_layer_specs,
    };

    ensure!(
        pinned_layers <= routed_layer_ids.len(),
        "GLM-5-Flash static startup fill pinned_layers {pinned_layers} > routed layers {}",
        routed_layer_ids.len()
    );
    let mut sorted_ids = routed_layer_ids.to_vec();
    sorted_ids.sort_unstable();
    sorted_ids.dedup();
    ensure!(
        sorted_ids.len() == routed_layer_ids.len(),
        "GLM-5-Flash static startup fill routed_layer_ids must be distinct"
    );

    let mut long_layers = std::collections::BTreeSet::new();
    let mut short_layers = std::collections::BTreeSet::new();
    let manifest = view.fitq2().context("missing FITQ 2.0 manifest")?;
    for name in manifest.records.keys() {
        for (head, set) in [
            ("model.language_model.layers.", &mut long_layers),
            ("model.layers.", &mut short_layers),
        ] {
            if let Some((id_str, tail)) = name.strip_prefix(head).and_then(|rest| rest.split_once('.')) {
                if tail.starts_with("mlp.experts.") {
                    if let Ok(id) = id_str.parse::<usize>() {
                        set.insert(id);
                        break;
                    }
                }
            }
        }
    }
    let mut layer_specs_input = Vec::with_capacity(sorted_ids.len());
    for (idx, &layer_id) in sorted_ids.iter().enumerate() {
        let prefix = if long_layers.contains(&layer_id) {
            format!("model.language_model.layers.{layer_id}.mlp")
        } else if short_layers.contains(&layer_id) {
            format!("model.layers.{layer_id}.mlp")
        } else {
            bail!(
                "GLM-5-Flash FITQ 2.0 manifest has no expert records for layer {layer_id} under either \
                 `model.language_model.layers.{layer_id}.mlp.experts.` or `model.layers.{layer_id}.mlp.experts.`"
            );
        };
        layer_specs_input.push((layer_id, prefix, PRIORITY_TIER_STANDARD, idx < pinned_layers));
    }
    let specs = fitq2_startup_layer_specs(view, &layer_specs_input, world, rank)?;
    let plan = plan_deterministic_startup_fill(&specs, budget)?;
    let prefixes: BTreeMap<usize, String> = layer_specs_input
        .into_iter()
        .map(|(id, prefix, _, _)| (id, prefix))
        .collect();
    let staged =
        plan_fitq2_static_startup_fill(view, &plan, &prefixes, world, rank, a8, tile_order)?;
    Ok((plan, staged))
}

/// Balanced deterministic `#1520` Step 2b startup fill helper for GLM-5-Flash.
///
/// Spreads `budget.cache_bytes` evenly across all `L - P` non-pinned routed layers
/// (round-robin in bottom-up order) so every remote layer gets parallel RTX+Spark overlap,
/// optionally honoring a validated custom per-layer expert permutation `expert_order`.
#[allow(clippy::too_many_arguments)]
pub fn plan_balanced_static_startup_fill(
    view: &CheckpointView,
    routed_layer_ids: &[usize],
    pinned_layers: usize,
    budget: &cuteafd_core::expert_cache::StartupFillBudget,
    world: usize,
    rank: usize,
    a8: bool,
    tile_order: ExpertTileOrder,
    expert_order: Option<&BTreeMap<usize, Vec<usize>>>,
) -> Result<(
    cuteafd_core::expert_cache::StartupFillPlan,
    Vec<(usize, cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging)>,
)> {
    let (plan, staged, _) = plan_balanced_startup_fill_with_specs(
        view,
        routed_layer_ids,
        pinned_layers,
        budget,
        world,
        rank,
        a8,
        tile_order,
        expert_order,
    )?;
    Ok((plan, staged))
}

/// Like [`plan_balanced_static_startup_fill`], also returning the parsed per-layer
/// [`StartupLayerSpec`]s so Step 3 online admission can extract exact per-expert planar code
/// markers and pull share bounds without re-scanning the FITQ 2.0 manifest.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_balanced_startup_fill_with_specs(
    view: &CheckpointView,
    routed_layer_ids: &[usize],
    pinned_layers: usize,
    budget: &cuteafd_core::expert_cache::StartupFillBudget,
    world: usize,
    rank: usize,
    a8: bool,
    tile_order: ExpertTileOrder,
    expert_order: Option<&BTreeMap<usize, Vec<usize>>>,
) -> Result<(
    cuteafd_core::expert_cache::StartupFillPlan,
    Vec<(usize, cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging)>,
    Vec<cuteafd_core::expert_cache::StartupLayerSpec>,
)> {
    use cuteafd_core::expert_cache::{
        PRIORITY_TIER_STANDARD, plan_balanced_static_startup_fill as plan_balanced_core,
    };
    use cuteafd_loader_placement::{
        formats::fitq2::plan_fitq2_static_startup_fill,
        placement::expert_cache::fitq2_startup_layer_specs,
    };

    ensure!(
        pinned_layers <= routed_layer_ids.len(),
        "GLM-5-Flash static startup fill pinned_layers {pinned_layers} > routed layers {}",
        routed_layer_ids.len()
    );
    let mut sorted_ids = routed_layer_ids.to_vec();
    sorted_ids.sort_unstable();
    sorted_ids.dedup();
    ensure!(
        sorted_ids.len() == routed_layer_ids.len(),
        "GLM-5-Flash static startup fill routed_layer_ids must be distinct"
    );

    let mut long_layers = std::collections::BTreeSet::new();
    let mut short_layers = std::collections::BTreeSet::new();
    let manifest = view.fitq2().context("missing FITQ 2.0 manifest")?;
    for name in manifest.records.keys() {
        for (head, set) in [
            ("model.language_model.layers.", &mut long_layers),
            ("model.layers.", &mut short_layers),
        ] {
            if let Some((id_str, tail)) = name.strip_prefix(head).and_then(|rest| rest.split_once('.')) {
                if tail.starts_with("mlp.experts.") {
                    if let Ok(id) = id_str.parse::<usize>() {
                        set.insert(id);
                        break;
                    }
                }
            }
        }
    }
    let mut layer_specs_input = Vec::with_capacity(sorted_ids.len());
    for (idx, &layer_id) in sorted_ids.iter().enumerate() {
        let prefix = if long_layers.contains(&layer_id) {
            format!("model.language_model.layers.{layer_id}.mlp")
        } else if short_layers.contains(&layer_id) {
            format!("model.layers.{layer_id}.mlp")
        } else {
            bail!(
                "GLM-5-Flash FITQ 2.0 manifest has no expert records for layer {layer_id} under either \
                 `model.language_model.layers.{layer_id}.mlp.experts.` or `model.layers.{layer_id}.mlp.experts.`"
            );
        };
        layer_specs_input.push((layer_id, prefix, PRIORITY_TIER_STANDARD, idx < pinned_layers));
    }
    let specs = fitq2_startup_layer_specs(view, &layer_specs_input, world, rank)?;
    let plan = plan_balanced_core(&specs, budget, expert_order)?;
    let prefixes: BTreeMap<usize, String> = layer_specs_input
        .into_iter()
        .map(|(id, prefix, _, _)| (id, prefix))
        .collect();
    let staged =
        plan_fitq2_static_startup_fill(view, &plan, &prefixes, world, rank, a8, tile_order)?;
    Ok((plan, staged, specs))
}
