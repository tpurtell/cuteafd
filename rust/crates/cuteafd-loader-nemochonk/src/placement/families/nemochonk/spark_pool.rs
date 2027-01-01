//! Spark expert pool sizing for NemoChonk FITQ 2.0. Only the complete
//! inventory is executable. A capped proposal cannot change the serving mask.
use super::{p, spark_weights, Category, Inventory, Lifetime, NemoChonkConfig, WeightArenaLayout};
use crate::families::nemochonk::weights::{spark_slot_bytes, Packed};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{
    expert_cache::{PlanarPoolKey, PlanarProjectionKind, StartupFillPlan, StartupLayerSpec},
    memory_layout::spark_arena_driver_overhead_bytes,
    tp_units::{fitq_expert_group, fitq_spark_split},
};
use cuteafd_loader_io::formats::exl3_storage::fitq_srow_header_bytes;
use cuteafd_loader_placement::{
    formats::fitq2::{fitq2_slot_tiers, spark_pool_layout, ExpertTileOrder, SparkPoolLayout},
    placement::expert_cache::fitq2_spark_share_bytes_for_codes,
    plan::checkpoint::CheckpointView,
    push_load::{fitq2_pool_push_load, Fitq2SparkLoad},
};
pub use cuteafd_loader_placement::placement::expert_cache::Writeback;
use cuteafd_loader_plan::plan::encoder::EncoderPlacement;
use std::collections::{BTreeMap, BTreeSet};

mod handoff;
use cuteafd_loader_placement::placement::expert_cache::handoff::Backing;

type Expert = (usize, usize); // sublayer, global expert
type Pair = [PlanarPoolKey; 2];

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plane {
    pub slot_bytes: u64,
    pub resident: usize,
    pub overlap: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Rank {
    /// Fixed compact residents by projection, marker and local H128 count.
    /// They cannot supply overlap for the full-width planes.
    pub compact: BTreeMap<(PlanarPoolKey, usize), usize>,
    pub planes: BTreeMap<PlanarPoolKey, Plane>,
    /// Resident views, including full expert-indexed rotations and metadata.
    pub logical_bytes: u64,
    /// One attic carveout for the resident views alone.
    pub backing_bytes: u64,
    pub driver_bytes: u64,
    pub writeback: Option<Writeback>,
}

impl Rank {
    fn price(&mut self) -> Result<()> {
        self.backing_bytes = WeightArenaLayout::spark_backing_bytes(self.logical_bytes)?;
        self.driver_bytes = spark_arena_driver_overhead_bytes(self.backing_bytes);
        Ok(())
    }
}

#[derive(Debug, Clone, Default)]
struct Group {
    ranks: Vec<Rank>,
    repack: BTreeMap<Pair, u64>,
    // The compiled layer keeps its original tier bindings even if it loses
    // every resident of one format. Track each plane's own empty transition.
    counts: BTreeMap<(usize, PlanarPoolKey), usize>,
    last_scale: Option<(usize, PlanarPoolKey)>,
    classes: BTreeMap<(usize, Pair), BTreeSet<usize>>,
    candidates: BTreeMap<usize, Vec<(usize, Pair)>>,
}

impl Group {
    fn writeback(&self) -> Result<Writeback> {
        let largest_image = self.repack.values().copied().max()
            .filter(|&bytes| bytes > 0)
            .context("missing Spark writeback image for card-only membership")?;
        // Serialize writebacks on one credit per participating rank.
        Writeback::price(largest_image, 1)
    }
}

#[derive(Debug, Clone)]
pub struct SparkPool {
    view: CheckpointView,
    tile_order: ExpertTileOrder,
    experts: usize,
    layers: Vec<usize>,
    hidden: usize,
    intermediate: usize,
    cards: usize,
    tp: usize,
    groups: Vec<Group>,
}

/// A placement proposal only. Card-only membership requires confirmed inverse
/// transfer and mandatory masked prefill before it can become a serving epoch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Proposal {
    pub ranks: Vec<Rank>,
    pub card_only: BTreeSet<Expert>,
}

fn complete_owners(
    facts: &p::Facts,
    rank: usize,
    pinned: usize,
    backing: u64,
) -> Result<(usize, usize)> {
    let id = format!("nemochonk.spark{rank}.experts.{pinned}");
    let location = super::Location {
        device: super::Device::Spark(rank as u8),
        domain: super::Domain::Managed,
    };
    let (ai, allocation) = facts
        .allocations
        .iter()
        .enumerate()
        .find(|(_, a)| a.id == id && a.location == location)
        .with_context(|| format!("missing {id}"))?;
    let (ti, table) = facts
        .driver_page_tables
        .iter()
        .enumerate()
        .find(|(_, t)| t.backing == id && t.location == location)
        .with_context(|| format!("missing driver mapping for {id}"))?;
    let driver = spark_arena_driver_overhead_bytes(backing);
    ensure!(
        allocation.bytes == backing
            && allocation.view.is_none()
            && allocation.category == Category::Experts
            && allocation.lifetime == Lifetime::RESIDENT
            && table.lifetime == Lifetime::RESIDENT
            && table.mapped_bytes == backing
            && table.model == super::DriverPageTableModel::Sm121Arena
            && table.bytes() == driver,
        "{id}: expected backing {backing} bytes and Sm121Arena driver tables {driver} bytes, \
             expected resident Experts without a view and resident tables, got allocation {} bytes, \
             category {:?}, view {:?}, lifetime {:?}, mapped {} bytes, {:?} driver tables {} bytes, lifetime {:?}",
        allocation.bytes,
        allocation.category,
        allocation.view,
        allocation.lifetime,
        table.mapped_bytes,
        table.model,
        table.bytes(),
        table.lifetime
    );
    Ok((ai, ti))
}

/// Memory feasibility at the admitted card placement and KV extent. This cannot
/// be passed to execution as a resolved plan or change any resident mask.
#[derive(Debug)]
pub struct PoolEstimate {
    /// Physical handoff after phase admission. This does not publish residency.
    pub backing: Backing,
    /// Populated only after every capped rank passes the physical preflight.
    pub physical: Vec<PhysicalRank>,
    pub pinned_layers: usize,
    pub pool_tokens: u64,
    pub proposal: Proposal,
    pub facts: p::Facts,
    pub phases: Vec<p::PhaseBudget>,
}

#[derive(Debug, thiserror::Error)]
enum PoolShortfall {
    #[error("Spark rank {rank} needs at least {min} resident arena bytes, cap {cap}")]
    Arena { rank: usize, min: u64, cap: u64 },
    #[error("no admitted Spark pool: {0:?}")]
    Cache(super::PartialCacheFallback),
}

/// Use the ordinary automatic whole-layer solve to lock KV and bound the
/// prefix search. Complete Spark storage is deferred only for discovery.
/// Try the shortest prefix first, as in partial cache admission. Membership,
/// writeback credits and the set of compact programs can change at each boundary, so
/// neither cap feasibility nor the physical peak is assumed monotone.
#[allow(clippy::too_many_arguments)]
pub fn estimate(
    cfg: &NemoChonkConfig,
    catalog: &crate::families::nemochonk::fitq2::Fitq2Catalog,
    view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    inv: &Inventory,
    mut settings: super::Settings,
    budgets: &[p::Budget],
    tile_order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder,
    swap: &super::ExpertSwapOptions,
    caps: &[u64],
    rtx_workspace_for: impl Fn(usize, bool) -> Result<super::workspace::RtxExpertWorkspace>,
) -> Result<PoolEstimate> {
    let try_pin = |settings| {
        estimate_pinned(
            cfg,
            catalog,
            view,
            inv,
            settings,
            budgets,
            tile_order,
            swap,
            caps,
            &rtx_workspace_for,
        )
    };
    if settings.onboard != p::Pin::Auto {
        return try_pin(settings);
    }
    ensure!(
        swap.boundary.is_enabled(),
        "Spark pool estimate requires expert paging"
    );
    ensure!(caps.len() == inv.sparks, "expected one cap per Spark");
    let vision = super::build_still_encoder(inv, &settings, budgets)?;
    let discovery = discovery_budgets(inv, 0, budgets)?;
    let (solved, no_onboard, _) =
        super::solve_inner(cfg, inv, &settings, discovery, vision.as_ref(), None)?;
    let reference = super::execution(cfg, inv, &settings, &solved, no_onboard)?;
    if reference.onboard_layers >= inv.routed.len() {
        return Err(PoolShortfall::Cache(super::PartialCacheFallback::AllLayersOnCards).into());
    }
    settings.pool = Some(reference.pool_tokens);
    let mut last = None;
    for pinned in 0..=reference.onboard_layers {
        settings.onboard = p::Pin::Exact(pinned as u64);
        match try_pin(settings.clone()) {
            Ok(estimate) => return Ok(estimate),
            Err(err) => {
                match err.downcast_ref::<PoolShortfall>() {
                    Some(PoolShortfall::Cache(super::PartialCacheFallback::OnlyCompactLayers)) => {
                        return Err(err);
                    }
                    Some(_) => {}
                    None if super::is_capacity_shortfall(&err) => {}
                    None => return Err(err),
                }
                last = Some(err);
            }
        }
    }
    Err(last.expect("prefix search includes zero")).with_context(|| {
        format!(
            "no capped Spark pool fits RTX prefixes 0..={} at {} KV tokens",
            reference.onboard_layers, reference.pool_tokens
        )
    })
}

fn discovery_budgets(
    inv: &Inventory,
    pinned: usize,
    budgets: &[p::Budget],
) -> Result<Vec<p::Budget>> {
    let remote = &inv.routed[pinned..];
    ensure!(
        remote.iter().all(|layer| layer.spark.len() == inv.sparks),
        "Spark layer inventory does not match rank count"
    );
    let mut discovery = budgets.to_vec();
    // A cap on one TP rank can also reduce its uncapped peers' arenas.
    for rank in 0..inv.sparks {
        let backing = WeightArenaLayout::spark_backing_bytes(spark_weights(remote, rank).bytes())?;
        let id = format!("spark{rank}");
        let budget = discovery
            .iter_mut()
            .find(|b| b.id == id)
            .with_context(|| format!("missing {id} budget"))?;
        budget.available()?;
        let credit = backing
            .checked_add(spark_arena_driver_overhead_bytes(backing))
            .context("Spark arena and mapping overflow")?;
        // Preserve sampled occupancy as well as the logical/physical cap gap.
        let extend = |n: &mut u64| -> Result<()> {
            *n = n
                .checked_add(credit)
                .context("Spark discovery budget overflow")?;
            Ok(())
        };
        extend(&mut budget.logical_bytes)?;
        extend(&mut budget.physical_bytes)?;
        if let p::Baseline::Sampled { free, .. } = &mut budget.baseline {
            extend(free)?;
        }
    }
    Ok(discovery)
}

/// Estimate a pinned placement without requiring room for a complete Spark copy.
/// Discovery needs the RTX fill before we know which Spark slots can be removed.
/// Defer just the remote arena and its mapping in the discovery budgets, then
/// evaluate every phase with the original Spark budgets. No executable plan
/// leaves this function.
#[allow(clippy::too_many_arguments)]
pub fn estimate_pinned(
    cfg: &NemoChonkConfig,
    catalog: &crate::families::nemochonk::fitq2::Fitq2Catalog,
    view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    inv: &Inventory,
    settings: super::Settings,
    budgets: &[p::Budget],
    tile_order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder,
    swap: &super::ExpertSwapOptions,
    caps: &[u64],
    rtx_workspace_for: impl Fn(usize, bool) -> Result<super::workspace::RtxExpertWorkspace>,
) -> Result<PoolEstimate> {
    let p::Pin::Exact(pin) = settings.onboard else {
        anyhow::bail!("Spark pool estimate requires an explicit RTX layer pin");
    };
    let pinned = usize::try_from(pin)?;
    ensure!(pinned < inv.routed.len(), "no remote layers at pin {pin}");
    ensure!(caps.len() == inv.sparks, "expected one cap per Spark");
    let mut vision = super::build_still_encoder(inv, &settings, budgets)?;
    let discovery = discovery_budgets(inv, pinned, budgets)?;
    loop {
        let candidate = super::admit_with_encoder(
            cfg,
            catalog,
            view,
            inv,
            settings.clone(),
            discovery.clone(),
            vision.as_ref(),
            tile_order,
            swap,
            crate::families::nemochonk::fitq2::PAGE_COMPACT,
            &rtx_workspace_for,
        )?;
        // Keep the solved coordinator budgets: charge_once has moved any sampled
        // RTX baseline into the facts. Spark samples remain in their budgets.
        let mut actual = candidate.solved.budgets.clone();
        for rank in 0..inv.sparks {
            let id = format!("spark{rank}");
            let original = budgets
                .iter()
                .find(|b| b.id == id)
                .with_context(|| format!("missing {id} budget"))?;
            let solved = actual
                .iter_mut()
                .find(|b| b.id == id)
                .with_context(|| format!("missing solved {id} budget"))?;
            solved.clone_from(original);
        }
        let err = match candidate.estimate_with_budgets(caps, &actual) {
            Err(err) if super::is_spark_capacity_shortfall(&err) => err,
            result => return result,
        };
        let Some(encoder) = vision.as_mut().filter(|v| v.candidates.len() > 1) else {
            return Err(err);
        };
        let Some(selected) = candidate.solved.decisions.encoder else {
            return Err(err);
        };
        let rejected = encoder.candidates.remove(selected);
        if let Some(p::Refusal::Capacity { budget, .. }) = err.downcast_ref() {
            prune_replicas(&mut encoder.candidates, &rejected, budget);
        }
        if encoder.candidates.is_empty() {
            return Err(err);
        }
    }
}

// All Spark-only replica sets share the same RTX fill. Every set
// using the failed rank would pay the same tower charge there. If
// even the bare rank failed, moving replicas cannot help at all.
// Keep RTX alternatives: their card fill can change the Spark peak.
fn prune_replicas(
    candidates: &mut Vec<EncoderPlacement>,
    rejected: &EncoderPlacement,
    budget: &str,
) {
    let ranks = rejected.spark_ranks();
    if ranks.is_empty() {
        return;
    }
    let failed = ranks.iter().find(|rank| budget == format!("spark{rank}"));
    candidates.retain(|other| {
        let peers = other.spark_ranks();
        peers.is_empty() || failed.is_some_and(|rank| !peers.contains(rank))
    });
}

#[test]
fn spark_refusal_prunes_replica_sets_by_rank() {
    use cuteafd_loader_plan::plan::{encoder, MediaMode};
    let hardware = encoder::EncoderHardware {
        v41: false,
        gpus: vec![encoder::EncoderGpuBudget {
            free_bytes: 1 << 30,
            kv_target_bytes: 0,
        }],
        sparks: (0..8)
            .map(|rank| encoder::EncoderSparkBudget {
                rank,
                host: format!("spark{rank}"),
                idle: false,
                expert_bytes: 0,
                free_bytes: 1 << 30,
            })
            .collect(),
    };
    let request = encoder::EncoderRequest {
        mode: MediaMode::Auto,
        weights: 1 << 20,
        scratch: 1 << 20,
        copies: 4,
    };
    let mut candidates = encoder::candidates_or_off(&request, &hardware);
    let rejected = candidates.remove(0);
    assert_eq!(rejected.spark_ranks(), [0, 1, 2, 3]);
    let alternatives = candidates
        .iter()
        .filter(|c| c.spark_ranks().is_empty())
        .cloned()
        .collect::<Vec<_>>();
    assert_eq!(candidates.len() + 1, 70 + alternatives.len());
    prune_replicas(&mut candidates, &rejected, "spark2");
    assert_eq!(candidates.len(), 35 + alternatives.len());
    assert!(candidates.iter().all(|c| !c.spark_ranks().contains(&2)));
    let rejected = candidates.remove(0);
    prune_replicas(&mut candidates, &rejected, "spark2");
    assert_eq!(candidates, alternatives);
}

impl super::AdmittedFitq2Boundary {
    /// Reprice the actual pass-two owners, including any online export and
    /// registration allocations. Caps apply only to the physical expert arena.
    pub fn estimate_spark_pool(&self, caps: &[u64]) -> Result<PoolEstimate> {
        self.estimate_with_budgets(caps, &self.solved.budgets)
    }

    fn estimate_with_budgets(&self, caps: &[u64], budgets: &[p::Budget]) -> Result<PoolEstimate> {
        let pool = self
            .spark_pool
            .as_ref()
            .ok_or_else(|| match &self.partial_cache_fallback {
                Some(reason) => anyhow::Error::new(PoolShortfall::Cache(reason.clone())),
                None => anyhow::anyhow!("no admitted Spark pool"),
            })?;
        let pinned = self
            .settings
            .partial_expert_cache
            .as_ref()
            .context("missing partial cache contract")?
            .pinned_layers;
        let proposal = pool.propose(caps)?;
        let physical = pool.physical(&proposal, pinned)?;
        // Keep complete loading owner prices until capped activation is supported.
        let mut facts = self.solved.facts.clone();
        let complete = pool.groups.iter().flat_map(|group| &group.ranks);
        for (rank, (before, after)) in complete.zip(&proposal.ranks).enumerate() {
            let (ai, ti) = complete_owners(&facts, rank, pinned, before.backing_bytes)?;
            if after.writeback.is_none() {
                continue;
            }
            let arena = &mut facts.allocations[ai];
            let layout = &physical[rank];
            arena.bytes = WeightArenaLayout::spark_backing_bytes(layout.resident.arena().bytes() as u64)?;
            arena.shape = vec![arena.bytes];
            facts.driver_page_tables[ti].mapped_bytes = arena.bytes;
            let location = arena.location;
            facts.allocations.extend_from_slice(&layout.migration);
            facts.driver_page_tables.push(p::DriverPageTable {
                model: super::DriverPageTableModel::Sm121Arena,
                location,
                lifetime: Lifetime::RESIDENT,
                backing: layout.repack.id().to_owned(),
                mapped_bytes: layout.repack.bytes() as u64,
            });
        }
        if !proposal.card_only.is_empty() {
            facts.allocations.extend(pool.outbound_allocations()?);
        }
        let phases = p::evaluate(&facts, budgets)?;
        let cache = self.partial_expert_cache.as_ref().context("missing RTX slot inventory")?;
        let backing = pool.backing(cache, &proposal, &physical)?;
        Ok(PoolEstimate {
            backing,
            physical,
            pinned_layers: pinned,
            pool_tokens: self.solved.pool_tokens,
            proposal,
            facts,
            phases,
        })
    }
}

/// Use the physical pinned prefix and each rank's own widths, regardless of
/// whether compact layers appear in the card fill plan.
pub(crate) fn reconcile_complete(
    inv: &Inventory,
    pinned: usize,
    facts: &super::p::Facts,
    pool: &SparkPool,
) -> Result<cuteafd_core::expert_cache::SparkPoolMode> {
    let mut caps = Vec::with_capacity(inv.sparks);
    for rank in 0..inv.sparks {
        let packed = spark_weights(&inv.routed[pinned..], rank);
        let backing = WeightArenaLayout::spark_backing_bytes(packed.bytes())?;
        complete_owners(facts, rank, pinned, backing)?;
        caps.push(backing);
    }
    let complete = pool.propose(&caps)?;
    ensure!(
        complete.card_only.is_empty() && complete.ranks.iter().map(|r| r.backing_bytes).eq(caps),
        "NemoChonk Spark pool must retain complete residency"
    );
    pool.verify_complete(&complete)?;
    Ok(cuteafd_core::expert_cache::SparkPoolMode::Complete)
}

/// Separate immutable expert and writable workspace layouts. No worker
/// assignment, execution handles or DMA destinations are issued by the solver.
#[derive(Debug, PartialEq, Eq)]
pub struct PhysicalRank {
    pub resident: SparkPoolLayout,
    pub repack: WeightArenaLayout,
    /// The writeback roots and views consumed by the phase planner.
    pub migration: Vec<p::Allocation>,
    /// Checked receiver footprint on SparkNest. `None` selects mounted loading,
    /// which must still charge the rank's peak mount staging scratch.
    /// Activation remains complete-only.
    pub push_load: Option<Fitq2SparkLoad>,
}

impl SparkPool {
    /// Bind coordinator selection to the checkpoint and layout used to price this pool.
    pub fn source(&self) -> (&CheckpointView, ExpertTileOrder) {
        (&self.view, self.tile_order)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn complete(
        view: &CheckpointView,
        tile_order: ExpertTileOrder,
        cfg: &NemoChonkConfig,
        inv: &Inventory,
        pinned: usize,
        plan: &StartupFillPlan,
        specs: &[StartupLayerSpec],
        ranking: Option<&BTreeMap<usize, Vec<usize>>>,
    ) -> Result<Self> {
        let h = cfg.moe.expert_latent_dim;
        let i = cfg.moe.expert_hidden_dim;
        let split = fitq_spark_split(inv.sparks, i).context("Spark pool geometry")?;
        // The card plan covers either the uniform subsequence (#1646) or all layers (#1647).
        let all = specs.len() == inv.routed.len();
        let included = inv.routed.iter().enumerate().filter(|(_, l)| all || !l.is_ragged);
        ensure!(
            pinned < inv.routed.len()
                && inv.routed.iter().all(|l| l.spark.len() == inv.sparks)
                && specs.len() == included.clone().count()
                && specs.len() == plan.layers.len()
                && plan.pinned_layer_count
                    == included.clone().take_while(|(idx, _)| *idx < pinned).count(),
            "Spark pool layer count mismatch"
        );
        let remote = &inv.routed[pinned..];
        for (((idx, routed), spec), layer) in included.clone().zip(specs).zip(&plan.layers) {
            ensure!(
                routed.sublayer == spec.layer_id
                    && layer.layer_id == spec.layer_id
                    && layer.pinned_whole == (idx < pinned)
                    && layer.pinned_whole == spec.pinned_whole
                    && !spec.gated
                    && spec.experts.len() == layer.total_experts
                    && layer.total_experts == cfg.moe.num_experts,
                "Spark pool inventory mismatch at routed layer {idx}"
            );
        }
        let mut groups = vec![Group::default(); split.ep];
        for (ep, group) in groups.iter_mut().enumerate() {
            for peer in ep * split.tp..(ep + 1) * split.tp {
                let mut rank = Rank::default();
                let mut packed = Packed::default();
                for layer in remote {
                    let staged = layer.spark[peer];
                    if !layer.is_ragged {
                        ensure!(
                            staged == layer.spark[ep * split.tp],
                            "asymmetric uniform Spark pool on rank {peer} layer {}",
                            layer.sublayer
                        );
                        packed.extend(staged);
                        continue;
                    }
                    let slots = layer
                        .compact_spark
                        .get(peer)
                        .context("missing compact Spark classes")?;
                    // Planner self-check only. Startup compares against the
                    // worker assignment in verify_assignment_bytes.
                    let bytes = slots.bytes(h)?;
                    ensure!(
                        bytes == staged.bytes(),
                        "Spark {peer} layer {}: compact slot charges {bytes} bytes, staged {} bytes",
                        layer.sublayer, staged.bytes()
                    );
                    // Class pricing includes internal alignment but excludes
                    // trailing padding, just like the packed layer's bytes().
                    packed.push(bytes);
                    for (&class, &count) in &slots.counts {
                        *rank.compact.entry(class).or_default() += count;
                    }
                }
                rank.logical_bytes = packed.bytes();
                rank.price()?;
                group.ranks.push(rank);
            }
        }
        let first = plan.pinned_layer_count;
        let remote_specs = specs[first..].iter().zip(&plan.layers[first..]);
        for ((_, routed), (spec, layer)) in included.skip(first).zip(remote_specs) {
            // Compact shards were priced per rank above. Keep their complete Spark
            // backing even when an expert also resides in a padded RTX slot.
            if routed.is_ragged {
                continue;
            }
            let id = spec.layer_id;
            let order = ranking.and_then(|r| r.get(&id));
            if let Some(order) = order {
                let mut seen = vec![false; layer.total_experts];
                ensure!(
                    order.len() == seen.len()
                        && order
                            .iter()
                            .all(|&e| e < seen.len() && !std::mem::replace(&mut seen[e], true)),
                    "invalid Spark pool ranking for layer {id}"
                );
            }
            // All overlap goes to the hottest residents. Without statistics
            // the startup fill order is the priority order.
            for index in (0..spec.experts.len()).rev() {
                let e = order.map_or(index, |o| o[index]);
                let ep = fitq_expert_group(e, layer.total_experts, split.ep)?.ep_rank;
                let group = &mut groups[ep];
                let overlap = layer.resident_experts.binary_search(&e).is_ok();
                let [up, down] = spec.experts[e].projections.as_slice() else {
                    anyhow::bail!("expected ungated Spark expert in layer {id}")
                };
                ensure!(
                    spec.experts[e].expert_id == e
                        && up.projection == PlanarProjectionKind::Up
                        && down.projection == PlanarProjectionKind::Down,
                    "invalid Spark expert {id}/{e}"
                );
                let pair = [up, down].map(|p| PlanarPoolKey {
                    projection: p.projection,
                    code_marker: p.code_marker,
                });
                group.classes.entry((id, pair)).or_default().insert(e);
                for key in pair {
                    let plane = group.ranks[0].planes.entry(key).or_default();
                    if plane.resident == 0 {
                        // The card's own spec may already be TP-sharded. Use only
                        // its marker and the Spark rank's actual H128 width.
                        plane.slot_bytes = spark_slot_bytes(key, h, split.width)?;
                        ensure!(
                            plane.slot_bytes > 0 && plane.slot_bytes % 256 == 0,
                            "unaligned Spark slot"
                        );
                    }
                    *group.counts.entry((id, key)).or_default() += 1;
                    plane.resident += 1;
                    plane.overlap += usize::from(overlap);
                }
                if overlap {
                    group.candidates.entry(id).or_default().push((e, pair));
                    if let std::collections::btree_map::Entry::Vacant(entry) =
                        group.repack.entry(pair)
                    {
                        entry.insert(fitq2_spark_share_bytes_for_codes(
                            h,
                            i,
                            split.tp,
                            false,
                            up.code_marker,
                            down.code_marker,
                        )?);
                    }
                }
            }
        }
        let last = remote.last().context("missing remote layer")?;
        for group in &mut groups {
            // Uniform shards share slot geometry and removals, even when
            // compact residents make their complete arena sizes different.
            let (leader, peers) = group.ranks.split_first_mut().context("empty Spark group")?;
            for peer in peers {
                peer.planes.clone_from(&leader.planes);
            }
            if last.is_ragged {
                // All movable scale regions then have a padded tail.
                continue;
            }
            let last = last.sublayer;
            let codes = group
                .counts
                .keys()
                .filter_map(|&(id, key)| (id == last).then_some(key.code_marker as usize))
                .collect();
            let marker = *fitq2_slot_tiers(&codes)?
                .last()
                .context("missing final tier")?;
            group.last_scale = Some((
                last,
                PlanarPoolKey {
                    projection: PlanarProjectionKind::Down,
                    code_marker: marker as u32,
                },
            ));
        }
        Ok(Self {
            view: view.clone(),
            tile_order,
            experts: cfg.moe.num_experts,
            layers: remote.iter().map(|l| l.sublayer).collect(),
            hidden: h,
            intermediate: i,
            cards: inv.gpus,
            tp: split.tp,
            groups,
        })
    }

    /// One serialized inverse slot per card across all eligible uniform
    /// victims, including duplicates that can later lose Spark coverage.
    fn outbound_allocations(&self) -> Result<Vec<p::Allocation>> {
        use cuteafd_core::expert_cache::{
            online_pull_area_logical_bytes, online_pull_area_raw_bytes, OWNER_WRITEBACK_AREA,
        };
        use cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN;
        use cuteafd_loader_placement::placement::expert_cache::fitq2_card_writeback_bytes_for_codes;

        let [group] = self.groups.as_slice() else {
            anyhow::bail!("capped Spark writeback requires EP1");
        };
        let page = REMOTE_ARENA_DMABUF_ALIGN as u64;
        let mut allocations = Vec::new();
        for card in 0..self.cards {
            let mut maximum = 0;
            for [up, down] in group.repack.keys() {
                maximum = maximum.max(fitq2_card_writeback_bytes_for_codes(
                    self.hidden,
                    self.intermediate,
                    self.cards,
                    card,
                    self.tp,
                    false,
                    up.code_marker,
                    down.code_marker,
                )?);
            }
            let (_, logical) = online_pull_area_logical_bytes(maximum, 1)?;
            allocations.push(p::Allocation::buffer(
                format!("nemochonk.expert_cache.{card}.writeback_area"),
                p::Location::coordinator(u8::try_from(card)?),
                online_pull_area_raw_bytes(logical, page)?,
                Lifetime::RESIDENT,
                Category::Experts,
                OWNER_WRITEBACK_AREA,
            ));
        }
        // pull_attach uses one initiator port and PD across all cards and
        // ranks. A single pinned page holds one readback word per rank.
        // MR overhead must be measured separately at attach.
        allocations.push(cuteafd_loader_placement::placement::expert_cache::Writeback::readback_allocation(
            "nemochonk.expert_cache.writeback_words",
        ));
        Ok(allocations)
    }

    /// Reconstruct named regions from the checkpoint only after the candidate
    /// fits. A late rank error discards all earlier plans before any repricing.
    pub(crate) fn physical(&self, proposal: &Proposal, pinned: usize) -> Result<Vec<PhysicalRank>> {
        if proposal.card_only.is_empty() {
            ensure!(proposal.ranks.iter().all(|r| r.writeback.is_none()),
                "unexpected complete Spark writeback");
            return Ok(Vec::new());
        }
        let [group] = self.groups.as_slice() else {
            anyhow::bail!("capped Spark layout requires EP1");
        };
        ensure!(proposal.ranks.len() == self.tp && proposal.card_only.iter().all(|&(id, e)| {
            group.candidates.get(&id).is_some_and(|set| set.iter().any(|&(expert, _)| expert == e))
        }), "Spark layout differs from admitted card membership");
        let expected = group.writeback()?;
        proposal.ranks.iter().enumerate().map(|(rank, priced)| {
            let w = priced.writeback.as_ref().context("missing Spark workspace")?;
            ensure!(*w == expected, "Spark rank {rank} writeback differs from admitted image");
            let (repack, migration) = w.layout(
                &format!("nemochonk.spark{rank}.experts.{pinned}.migration"),
                rank,
            )?;
            let resident = spark_pool_layout(
                &self.view, self.tp, rank, self.tile_order, self.experts, &self.layers, &proposal.card_only,
            )?;
            // A byte total alone cannot detect an up/down marker swap.
            let mut counts = BTreeMap::new();
            for layer in resident.layers().values().filter(|l| !l.is_ragged()) {
                for tier in layer.tiers() {
                    for (projection, slots, tiles, scales) in [
                        (PlanarProjectionKind::Up, tier.up_count, tier.w13_logical_bytes, tier.w13_srow_logical_bytes),
                        (PlanarProjectionKind::Down, tier.down_count, tier.w2_logical_bytes, tier.w2_srow_logical_bytes),
                    ] {
                        let key = PlanarPoolKey { projection, code_marker: tier.marker };
                        let payload = tiles.checked_add(scales).and_then(|n| n.checked_sub(tier.srow_header_bytes))
                            .context("Spark plane extent overflow")?;
                        if slots > 0 {
                            let plane = priced.planes.get(&key).context("unpriced Spark plane")?;
                            ensure!(plane.slot_bytes.checked_mul(slots as u64) == Some(payload as u64),
                                "Spark rank {rank} {key:?} slot width differs from admission");
                            *counts.entry(key).or_insert(0usize) += slots;
                        }
                    }
                }
            }
            ensure!(priced.planes.iter().all(|(key, plane)| {
                counts.get(key).copied().unwrap_or_default() == plane.resident
            }), "Spark rank {rank} slot counts differ from admission");
            let logical = resident.arena().bytes() as u64;
            ensure!(logical == priced.logical_bytes
                && WeightArenaLayout::spark_backing_bytes(logical)? == priced.backing_bytes
                && repack.bytes() as u64 == w.repack_bytes,
                "Spark rank {rank} physical layout differs from admission");
            let push_load = fitq2_pool_push_load(&resident)?;
            Ok(PhysicalRank { resident, repack, migration, push_load })
        }).collect()
    }

    /// Caps are physical expert arena bytes per Spark (driver tables charged
    /// separately). All TP shards must fit before any membership is returned.
    pub fn propose(&self, caps: &[u64]) -> Result<Proposal> {
        ensure!(
            caps.len() == self.tp * self.groups.len(),
            "expected one cap per Spark"
        );
        let mut result = Proposal {
            ranks: Vec::new(),
            card_only: BTreeSet::new(),
        };
        for (ep, (group, limits)) in self
            .groups
            .iter()
            .zip(caps.chunks_exact(self.tp))
            .enumerate()
        {
            // Start from the complete Spark inventory on every call. A card
            // resident is a duplicate until this proposal actually removes it.
            let mut ranks = group.ranks.clone();
            let prior_removals = result.card_only.len();
            let fits = |ranks: &[Rank]| {
                ranks
                    .iter()
                    .zip(limits)
                    .all(|(r, &cap)| r.backing_bytes <= cap)
            };

            if !fits(&ranks) {
                ensure!(
                    self.groups.len() == 1,
                    "capped Spark EP > 1 requires validated expert group identity in the swap pool key"
                );
                let mut counts = group.counts.clone();
                // Remove equal quotas round-robin, skipping exhausted layers.
                // Only RTX residents can leave, never an uncovered expert.
                for offset in 0..group.candidates.values().map(Vec::len).max().unwrap_or(0) {
                    for (&id, experts) in &group.candidates {
                        let Some(&(e, pair)) = experts.get(offset) else {
                            continue;
                        };
                        result.card_only.insert((id, e));
                        for key in pair {
                            let count = counts.get_mut(&(id, key)).unwrap();
                            *count -= 1;
                            let guard = if *count == 0 {
                                empty_plane_delta(key, group.last_scale == Some((id, key)))
                            } else {
                                0
                            };
                            for rank in &mut ranks {
                                let plane = rank.planes.get_mut(&key).unwrap();
                                plane.resident -= 1;
                                plane.overlap -= 1;
                                rank.logical_bytes = rank
                                    .logical_bytes
                                    .checked_sub(plane.slot_bytes)
                                    .and_then(|n| n.checked_add(guard))
                                    .context("Spark pool underflow")?;
                            }
                        }
                        for rank in &mut ranks {
                            rank.price()?;
                        }
                        if fits(&ranks) {
                            break;
                        }
                    }
                    if fits(&ranks) {
                        break;
                    }
                }
                for (tp, (rank, &cap)) in ranks.iter().zip(limits).enumerate() {
                    let min = rank.backing_bytes;
                    ensure!(
                        min <= cap,
                        PoolShortfall::Arena {
                            rank: ep * self.tp + tp,
                            min,
                            cap
                        }
                    );
                }
            }
            if result.card_only.len() != prior_removals {
                // Every uniform RTX pool can supply a victim. A surviving
                // duplicate skips writeback only after generation confirmation.
                // Same-key swaps preserve the image size for future victims.
                let credit = group.writeback()?;
                for rank in &mut ranks {
                    rank.writeback = Some(credit.clone());
                }
            }
            result.ranks.extend(ranks);
        }
        Ok(result)
    }
}

// Both the tile and scale buffers keep a 16 B guard when emptied. Their
// nonempty payloads are multiples of 256 B. A scale header can absorb
// the guard in its padding, except on the final unpadded scale region.
fn empty_plane_delta(key: PlanarPoolKey, last_scale: bool) -> u64 {
    let header = fitq_srow_header_bytes(key.code_marker as usize) as u64;
    let extent = |n: u64| {
        if last_scale {
            n
        } else {
            n.next_multiple_of(256)
        }
    };
    256 + extent(header + 16) - extent(header)
}
