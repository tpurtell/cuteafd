//! Header-derived EXL3 rank plans shared by startup admission and consumers.
#[cfg(test)]
#[path = "push_exl3/tests.rs"]
pub mod tests;
use super::{load_timing::step, weight_arena::ArenaLayout, weight_validation::ValidationLayout};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_placement::{push_load::builder::Builder, push_load::builder::CheckedPlan, push_load::builder::Destination, push_load::PushClient, push_load::PushGroup, OfficialV41Catalog, V41Exl3Layer, V41Exl3Residency};
use cuteafd_transport::worker_selection::push::{Offer, Placement};
use sha2::{Digest, Sha256};
use std::path::Path;

pub struct RankPlan {
    pub residencies: Vec<V41Exl3Residency>,
    pub layout: ArenaLayout,
    pub validation: ValidationLayout,
    pub placement: Vec<Placement>,
}

impl RankPlan {
    pub fn new(catalog: &OfficialV41Catalog, layers: &[usize], world: usize, rank: usize,
        admitted: usize) -> Result<Self> {
        let manifest = catalog.exl3().context("push requires EXL3 checkpoint headers")?;
        let residencies = layers.iter().map(|&layer|
            manifest.balanced_residency(V41Exl3Layer::Backbone(layer), world, rank))
            .collect::<Result<Vec<_>>>()?;
        let sizes = residencies.iter().map(|r| r.device_arena_layout().map(|(_, bytes)| bytes))
            .collect::<Result<Vec<_>, _>>()?;
        let layout = ArenaLayout::new(sizes, admitted)?;
        let validation = ValidationLayout::exl3(&residencies, layout.bytes() as u64, usize::MAX)?;
        let layout = layout.with_validation(validation.bytes(), validation.bytes())?;
        let placement = residencies.iter().map(|r| {
            let slice = crate::shared::experts::exl3::fitq2::spark_slice_from_residency(r)?;
            // Include the source-unit seal: the public residency JSON omits it.
            let fingerprint = format!("{:x}", Sha256::digest(serde_json::to_vec(&(r, &slice))?));
            Ok(Placement { slice: slice.into(), fingerprint })
        }).collect::<Result<Vec<_>>>()?;
        Ok(Self { residencies, layout, validation, placement })
    }

    pub fn append(&self, builder: &mut Builder, catalog: &OfficialV41Catalog, rank: u32) -> Result<()> {
        for (index, residency) in self.residencies.iter().enumerate() {
            let range = self.layout.region(index)?;
            let (offsets, _) = residency.device_arena_layout()?;
            builder.exl3_residency(catalog, residency, &offsets, Destination {
                rank, offset: range.start as u64, bytes: range.len() as u64 })?;
        }
        self.validation.append(builder, catalog, rank)?;
        Ok(())
    }

    pub fn checked(&self, catalog: &OfficialV41Catalog, root: &Path, world: usize, rank: usize) -> Result<CheckedPlan> {
        let mut arenas = vec![0; world];
        arenas[rank] = self.layout.logical_bytes() as u64;
        let mut builder = Builder::new(root, arenas);
        self.append(&mut builder, catalog, u32::try_from(rank)?)?;
        Ok(builder.finish()?)
    }
}

fn rank_plans(catalog: &OfficialV41Catalog, layers: &[usize],
    assignments: &[cuteafd_loader_placement::placement::SparkAssignment], offers: &[Offer]) -> Result<Vec<RankPlan>> {
    ensure!(offers.len() == assignments.len(), "push offer world differs from admission");
    let mut plans = Vec::with_capacity(offers.len());
    // Bound CPU/memory concurrency and join in rank order so plan IDs stay deterministic.
    for start in (0..offers.len()).step_by(8) {
        std::thread::scope(|scope| -> Result<()> {
            let jobs: Vec<_> = (start..offers.len().min(start + 8)).map(|rank| scope.spawn(move || {
                let assignment = &assignments[rank];
                let plan = RankPlan::new(catalog, layers, offers.len(), rank,
                    usize::try_from(assignment.resident_bytes)?)?;
                validate_offer(&offers[rank], rank, assignment, &plan.placement,
                    plan.layout.logical_bytes() as u64)?;
                Ok::<_, anyhow::Error>(plan)
            })).collect();
            for job in jobs {
                plans.push(job.join().map_err(|_| anyhow::anyhow!("push rank planner panicked"))??);
            }
            Ok(())
        })?;
    }
    Ok(plans)
}

/// Offers past the Spark assignments are coordinator ranks; `coordinator`
/// appends their entries (it receives the group's root and those offers).
pub fn prepare(snapshot: &Path, catalog: &OfficialV41Catalog, layers: &[usize],
    assignments: &[cuteafd_loader_placement::placement::SparkAssignment], offers: &[Offer],
    coordinator: Option<&CoordinatorRanks>) -> Result<PushGroup> {
    let started = std::time::Instant::now();
    let (root, _) = cuteafd_loader_placement::push_load::namespace(snapshot)?;
    let sparks = assignments.len();
    ensure!(offers.len() == sparks + coordinator.map_or(0, |c| c.ranks), "push offer world differs from admission");
    let plans = rank_plans(catalog, layers, assignments, &offers[..sparks])?;
    let planned = started.elapsed();
    // Only validated, worker-reported placements become source/destination plans.
    let mut builder = Builder::new(&root, offers.iter().map(|o| o.arena_bytes).collect());
    for (rank, plan) in plans.iter().enumerate() { plan.append(&mut builder, catalog, u32::try_from(rank)?)?; }
    if let Some(coordinator) = coordinator { (coordinator.append)(&mut builder, Some(catalog), &offers[sparks..])?; }
    let appended = started.elapsed();
    let checked = builder.finish()?;
    let checked_at = started.elapsed();
    ensure!(checked.plan.files.iter().all(|file| cuteafd_loader_placement::push_load::is_push_shard(&root.join(file))),
        "push source is not a SparkNest shard");
    let ranks = offers.iter().map(|offer| Ok(cuteafd_loader_placement::push_load::proto::RankSpec {
        rank: u32::try_from(offer.rank)?, host: offer.host.clone(), arena_bytes: offer.arena_bytes,
    })).collect::<Result<Vec<_>>>()?;
    let source_checked = started.elapsed();
    let group = PushClient::default().create(ranks, &checked.plan)?;
    let created = started.elapsed();
    tracing::info!(ranks = offers.len(), rank_plan_ms = planned.as_millis(),
        append_ms = (appended - planned).as_millis(), check_ms = (checked_at - appended).as_millis(),
        source_check_ms = (source_checked - checked_at).as_millis(),
        create_upload_ms = (created - source_checked).as_millis(), groups = group.groups(),
        "Spark EXL3 push group prepared");
    Ok(group)
}

/// In-process coordinator-GPU ranks of a Spark push group.
pub struct CoordinatorRanks {
    /// Additional coordinator host payload and configured headroom after every
    /// checked rank plan exists and before SparkNest grants group membership.
    pub pmul_future_host_bytes: Option<u64>,
    pub ranks: usize,
    pub append: Box<dyn Fn(&mut Builder, Option<&OfficialV41Catalog>, &[Offer]) -> Result<()> + Send>,
}

/// A push group of coordinator ranks alone (no Spark peers): every offer is a
/// coordinator GPU and `coordinator` appends all of their entries.
pub fn prepare_coordinator(snapshot: &Path, catalog: Option<&OfficialV41Catalog>, offers: &[Offer],
    coordinator: &CoordinatorRanks, client: &PushClient) -> Result<PushGroup> {
    let (root, _) = cuteafd_loader_placement::push_load::namespace(snapshot)?;
    ensure!(offers.len() == coordinator.ranks, "coordinator push offers differ from its ranks");
    let mut builder = Builder::new(&root, offers.iter().map(|o| o.arena_bytes).collect());
    step(None, "group: plan the cards", 0, || (coordinator.append)(&mut builder, catalog, offers))?;
    let checked = step(None, "group: check the plan", 0, || builder.finish())?;
    ensure!(checked.plan.files.iter().all(|file| cuteafd_loader_placement::push_load::is_push_shard(&root.join(file))),
        "coordinator push source is not a SparkNest shard");
    let ranks = offers.iter().map(|offer| Ok(cuteafd_loader_placement::push_load::proto::RankSpec {
        rank: u32::try_from(offer.rank)?, host: offer.host.clone(), arena_bytes: offer.arena_bytes,
    })).collect::<Result<Vec<_>>>()?;
    if catalog.is_some_and(|catalog| catalog.pmul1x().is_some()) {
        return super::push_pmul1x::create_group(client, Some(coordinator), ranks, checked);
    }
    let group = step(None, "group: hand the plan to SparkNest", 0, || client.create(ranks, &checked.plan))?;
    Ok(group)
}

pub fn validate_offer(offer: &Offer, rank: usize,
    assignment: &cuteafd_loader_placement::placement::SparkAssignment, expected: &[Placement], logical: u64) -> Result<()> {
    ensure!(offer.rank == rank && assignment.rank as usize == rank && !offer.host.is_empty()
        && offer.arena_bytes == logical && offer.placement == expected
        && offer.placement.iter().map(|p| &p.slice).eq(assignment.slices.iter()),
        "worker-reported push placement differs from admitted balanced residency");
    Ok(())
}

/// Catalog-free native FITQ 2.0 Spark rank residency plan, exact single rank-wide
/// [`WeightArenaLayout`], and deterministic per-layer [`Placement`] seals.
///
/// Built strictly from `#1061` [`RoutedLayerStaging`] plans via
/// [`crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer`] with zero
/// legacy `Exl3Catalog` dependency and verified `other_bytes == 0`.
pub struct Fitq2RankPlan {
    pub residencies: Vec<V41Exl3Residency>,
    pub arena: cuteafd_loader_placement::serving_capacity::WeightArenaLayout,
    pub placement: Vec<Placement>,
    pub tile_order: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder,
    pub routed_tp: usize,
    pub ep_groups: usize,
    pub resident_bytes: u64,
    pub transient_staging_bytes: u64,
}

impl Fitq2RankPlan {
    /// Plan and verify one Spark rank's FITQ 2.0 residency across `plans`
    /// (`(absolute_layer_id, &RoutedLayerStaging)` pairs in ascending layer order).
    ///
    /// Supports both pure-TP (`routed_tp == world`, `ep_groups == 1`) and `EP × TP`
    /// (`routed_tp` divides `world`, `ep_groups = world / routed_tp >= 1`,
    /// `plan.rank == rank % routed_tp`), and cross-checks `first.experts * ep_groups`
    /// against `expected_total_experts` from checkpoint/model geometry so a uniformly
    /// short plan set fails closed.
    pub fn new(
        plans: &[(usize, &cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging)],
        world: usize,
        rank: usize,
        expected_total_experts: usize,
        admitted: usize,
    ) -> Result<Self> {
        use crate::shared::experts::exl3::fitq2;
        use cuteafd_loader_placement::formats::fitq2::{resident_accounting, Fitq2RoutedAbi};

        ensure!(
            !plans.is_empty(),
            "FITQ 2.0 Spark rank plan requires at least one layer"
        );
        ensure!(
            (1..=cuteafd_core::MAX_SPARK_WORLD).contains(&world) && rank < world,
            "FITQ 2.0 Spark rank {rank} outside supported world {world}"
        );
        ensure!(
            plans.windows(2).all(|pair| pair[0].0 < pair[1].0),
            "FITQ 2.0 Spark rank layers must be strictly ascending and unique"
        );

        let first = plans[0].1;
        let routed_tp = first.world;
        ensure!(
            routed_tp > 0 && world % routed_tp == 0,
            "{}: FITQ 2.0 Spark routed_tp {routed_tp} must evenly divide world {world}",
            first.layer_prefix
        );
        let ep_groups = world / routed_tp;
        let ep_rank = rank / routed_tp;
        let expected_tp_rank = rank % routed_tp;
        ensure!(
            expected_total_experts > 0 && expected_total_experts % ep_groups == 0,
            "{}: FITQ 2.0 Spark ep_groups {ep_groups} must evenly divide expected_total_experts {expected_total_experts}",
            first.layer_prefix
        );
        let derived_total_experts = first
            .experts
            .checked_mul(ep_groups)
            .context("FITQ 2.0 Spark total expert count overflow")?;
        ensure!(
            derived_total_experts == expected_total_experts,
            "{}: FITQ 2.0 Spark rank {rank} plan covers {derived_total_experts} total experts \
             ({} local x {ep_groups} EP groups), expected {expected_total_experts}",
            first.layer_prefix,
            first.experts
        );
        let tile_order = first.tile_order;
        let mut residencies = Vec::with_capacity(plans.len());
        let mut plan_refs = Vec::with_capacity(plans.len());
        for &(layer, plan) in plans {
            ensure!(
                plan.spark,
                "{}: FITQ 2.0 Spark rank plan requires spark=true staging plan",
                plan.layer_prefix
            );
            ensure!(
                plan.world == routed_tp && plan.rank == expected_tp_rank,
                "{}: FITQ 2.0 plan TP rank {}/{} disagrees with Spark rank {rank}/{world} \
                 (expected {expected_tp_rank}/{routed_tp})",
                plan.layer_prefix,
                plan.rank,
                plan.world
            );
            ensure!(
                plan.tile_order == tile_order
                    && plan.experts == first.experts
                    && plan.hidden == first.hidden
                    && plan.global_intermediate == first.global_intermediate
                    && plan.local_intermediate == first.local_intermediate
                    && plan.intermediate_start == first.intermediate_start
                    && plan.gated == first.gated
                    && plan.abi == first.abi
                    // Slot-ABI layers keep their own codes (DESIGN-1053 D10); legacy layers share tiers.
                    && (plan.abi == Fitq2RoutedAbi::Slots
                        || plan
                            .tiers
                            .iter()
                            .map(|t| t.marker)
                            .eq(first.tiers.iter().map(|t| t.marker))),
                "{}: FITQ 2.0 Spark rank layers must share routed ABI, tile order, geometry, gatedness, and \
                 (paired layouts) tiers",
                plan.layer_prefix
            );
            fitq2::verify_fitq2_layer_identity(V41Exl3Layer::Backbone(layer), plan, None)?;
            fitq2::verify_fitq2_ep_expert_block(plan, ep_rank, ep_groups, expected_total_experts)?;
            residencies.push(fitq2::residency_for_fitq2_layer(
                V41Exl3Layer::Backbone(layer),
                plan,
            )?);
            plan_refs.push(plan);
        }

        // Enforce exact named accounting with zero unattributed `other_bytes`.
        let acc = resident_accounting(&[], &[], &plan_refs)?;
        ensure!(
            acc.other_bytes == 0,
            "FITQ 2.0 Spark rank {rank} forbids non-zero other_bytes ({})",
            acc.other_bytes
        );
        let named_payload = acc
            .total_resident_bytes
            .checked_sub(acc.routed_arena_alignment_bytes)
            .context("FITQ 2.0 Spark named payload underflow")?;

        let arena = fitq2::rank_arena_layout(0, "spark-fitq2", &plan_refs)?;
        ensure!(
            arena.payload_bytes() as u64 == named_payload,
            "FITQ 2.0 Spark rank {rank} arena payload ({}) differs from named accounting ({named_payload})",
            arena.payload_bytes()
        );
        ensure!(
            arena.bytes() <= admitted,
            "FITQ 2.0 Spark rank {rank} arena needs {} bytes, admitted {admitted}",
            arena.bytes()
        );

        let mut placement = Vec::with_capacity(plans.len());
        for ((_, plan), residency) in plans.iter().zip(&residencies) {
            let slice = fitq2::spark_slice_for_fitq2(residency)?;
            let mut hash = Sha256::new();
            hash.update(serde_json::to_vec(&(
                residency,
                &slice,
                tile_order,
                world,
                rank,
                routed_tp,
                ep_groups,
            ))?);
            for proj in &plan.projections {
                hash.update(proj.record_name.as_bytes());
                hash.update(b":");
                hash.update(proj.expert.to_le_bytes());
                hash.update(b";");
            }
            for (name, bytes) in &plan.arena_regions {
                let key = format!("{}.{name}", plan.layer_prefix);
                let view = arena
                    .view(&key)
                    .with_context(|| format!("missing FITQ 2.0 Spark arena view {key}"))?;
                ensure!(
                    view.bytes() == *bytes,
                    "{key}: FITQ 2.0 Spark arena view extent mismatch"
                );
                hash.update(format!("{key}:{}+{};", view.offset(), view.bytes()));
            }
            placement.push(Placement {
                slice: slice.into(),
                fingerprint: format!("{:x}", hash.finalize()),
            });
        }

        Ok(Self {
            residencies,
            resident_bytes: u64::try_from(arena.bytes())?,
            arena,
            placement,
            tile_order,
            routed_tp,
            ep_groups,
            transient_staging_bytes: acc.peak_transient_staging_bytes,
        })
    }

    /// Build the exact [`SparkAssignment`] for `rank` combining this plan's
    /// verified arena residency, per-layer slices, and endpoint transport I/O.
    pub fn spark_assignment(
        &self,
        rank: usize,
        io: cuteafd_loader_placement::placement::SparkIoBytes,
    ) -> Result<cuteafd_loader_placement::placement::SparkAssignment> {
        Ok(cuteafd_loader_placement::placement::SparkAssignment {
            rank: u32::try_from(rank)?,
            resident_bytes: self.resident_bytes,
            slices: self.placement.iter().map(|p| p.slice.clone()).collect(),
            io,
        })
    }
}
