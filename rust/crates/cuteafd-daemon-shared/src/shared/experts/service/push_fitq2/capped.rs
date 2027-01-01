//! A capped group consumes the exact ranks used to seal the worker selection.
//! Never send full-layer offsets into a compact arena.
use super::{
    checked_shards, namespace, Builder, CheckedPlan, CheckpointView, Fitq2SparkSource, Offer,
    Placement, RoutedPush,
};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_placement::formats::fitq2::{RoutedPushSource, SparkPoolLayout};
use cuteafd_transport::{
    expert::SparkWorld,
    worker_selection::{
        pool::{PoolPush, RankLayout},
        WorkerIdentity, WorkerSelection,
    },
};
use sha2::{Digest, Sha256};

pub(super) fn placement(
    pool: &SparkPoolLayout,
    rank: usize,
    selection_digest: &str,
) -> Result<Vec<Placement>> {
    // The selection covers all rank layouts and sessions. Also bind the actual
    // snapshot-relative source ranges, transforms and compact destinations.
    let mut encoded = Vec::new();
    pool.layers()
        .iter()
        .map(|(&id, layer)| {
            let slice = layer.spark_slice(id)?;
            let mut hash = Sha256::new();
            hash.update(b"fitq-spark-pool-push-v1\0");
            hash.update(serde_json::to_vec(&(selection_digest, rank, &slice))?);
            for projection in layer.mount().projections() {
                encoded.clear();
                serde_json::to_writer(&mut encoded, projection)?;
                hash.update(&encoded);
            }
            Ok(Placement {
                slice,
                fingerprint: format!("{:x}", hash.finalize()),
            })
        })
        .collect()
}

/// Validate the Spark-only push transaction before opening any group. This
/// does not grant execution, allocate a receiver or start a transfer.
pub fn checked_pool_push(
    view: &CheckpointView,
    selection: &WorkerSelection,
    ranks: &[RankLayout<'_>],
    live_sessions: &[u64],
    offers: &[Offer],
) -> Result<CheckedPlan> {
    let world = ranks.len();
    ensure!(
        world > 0
            && selection.push_weights()
            && offers.len() == world
            && live_sessions.len() == world,
        "expected one capped push offer and session per Spark"
    );
    let source = Fitq2SparkSource::open(view, "nemochonk")?;
    let identity = WorkerIdentity::from_view(view, source.geometry, SparkWorld::canonical(world)?)?;
    ensure!(
        selection.identity() == &identity,
        "Spark pool push identity mismatch"
    );
    let seal = selection.fitq_pool().context("missing Spark pool seal")?;
    ensure!(
        source
            .layer_prefixes
            .keys()
            .copied()
            .skip(seal.pinned_layers())
            .eq(ranks[0].resident.layers().keys().copied()),
        "Spark pool push must cover the routed suffix"
    );
    let snapshot = view.snapshot();
    let (root, _) = namespace(snapshot)?;
    let digest = selection.digest()?;
    let mut builder = Builder::new(
        &root,
        offers.iter().map(|offer| offer.arena_bytes).collect(),
    );
    let mut routed = Vec::with_capacity(world);
    for (rank, (&layout, offer)) in ranks.iter().zip(offers).enumerate() {
        let pool = layout.resident;
        ensure!(
            pool.snapshot() == snapshot,
            "Spark pool push snapshot changed"
        );
        selection.verify_pool_rank(rank, live_sessions[rank], layout)?;
        let push = RoutedPush::from_source(RoutedPushSource::pool(pool), rank.try_into()?)?;
        let logical = pool
            .arena()
            .bytes()
            .checked_add(push.tail_bytes())
            .context("Spark pool push overflow")?;
        ensure!(
            offer.rank == rank
                && !offer.host.is_empty()
                && offer.arena_bytes == u64::try_from(logical)?
                && offer.placement == placement(pool, rank, &digest)?,
            "Spark pool push offer mismatch at rank {rank}"
        );
        push.append(&mut builder, snapshot)?;
        routed.push(push);
    }
    let checked = checked_shards(builder, &root)?;
    for (rank, push) in routed.iter().enumerate() {
        let coverage = super::ExpectedCoverage::from_plan(&checked, rank.try_into()?)?;
        let bytes = ranks[rank].resident.arena().bytes();
        let tail = usize::try_from(checked.arenas[rank])?
            .checked_sub(bytes)
            .context("Spark pool push extent smaller than resident arena")?;
        push.verify_delivery(&coverage, bytes, tail)?;
    }
    Ok(checked)
}

/// Drive the weight phase on the pending admission's bounded bootstrap
/// streams. Check the sealed selection against the independent live probe.
/// A successful commit grants no serving authority.
pub fn drive_pool_push(
    pending: PoolPush<'_>,
    view: &CheckpointView,
    ranks: &[RankLayout<'_>],
    preweight: &crate::shared::placement::preweight::SparkPreweight,
    client: &super::PushClient,
) -> Result<()> {
    use crate::shared::experts::rtx::push::PushStartupError;
    use cuteafd_core::push_outcome::Outcome;

    let sessions = preweight.sessions();
    let outcome = pending
        .coordinate(|selection, offers| {
            super::push::catch_startup("pool push planning", || {
                let checked = checked_pool_push(view, selection, ranks, &sessions, offers)?;
                // A fully cold suffix still needs every worker to initialize
                // its descriptor maps and participate in the commit barrier.
                super::open_group(offers, checked, client)
            })
        })
        .map_err(PushStartupError::Delivery)?;
    match outcome {
        Outcome::Committed { .. } => Ok(()),
        Outcome::Fallback { failures, .. } => {
            let cause = failures
                .into_iter()
                .map(|(rank, reason)| match rank {
                    Some(rank) => format!("rank {rank}: {reason}"),
                    None => reason,
                })
                .collect::<Vec<_>>()
                .join("; ");
            Err(PushStartupError::Uncommitted(Some(cause)).into())
        }
    }
}
