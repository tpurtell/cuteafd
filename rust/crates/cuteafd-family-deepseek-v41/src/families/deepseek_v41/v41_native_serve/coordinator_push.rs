//! V4.1 coordinator ranks receive device-resident dense operands and onboarded
//! experts in one committed group. Namespace launches require push; planning or
//! delivery failure never permits a mounted reread. Host embeddings land in
//! their resident pinned owner; random-access Engram tables stay mapped.
use crate::shared::experts::rtx::{dense::{self, Records}, push::{CoordinatorExperts, CoordinatorPush, PushedExperts, PushPolicy}};
use crate::shared::memory::device::Device;
use anyhow::{Context, Result};
use cuteafd_loader_placement::OfficialV41Catalog;

/// Record coordinator operands when namespace identity requires push.
/// Nonnamespace checkpoints retain the ordinary mounted loader.
pub(super) fn wanted(args: &crate::cli::NativeServeArgs, _catalog: &OfficialV41Catalog) -> Result<bool> {
    Ok(PushPolicy::for_snapshot(&args.snapshot)? == PushPolicy::Required)
}

/// The coordinator ranks the Spark admission starts with, or none (the
/// coordinator then fills its records through the mount): planned from the
/// recorded dense operands and the admitted TP2 halves, before membership.
pub(super) struct Planned<'a> {
    push: CoordinatorPush,
    dense: Option<(Vec<crate::shared::experts::rtx::push::DensePlan>, Vec<dense::DenseArena<'a>>)>,
    sparks: usize,
}

#[allow(clippy::type_complexity)]
pub(super) fn plan<'a>(snapshot: &std::path::Path, catalog: &OfficialV41Catalog, devices: [Device<'a>; 2],
    records: &Records, tp2_layers: usize, tp2_budgets: [usize; 2], draft_expert_bytes: usize, sparks: usize, fitq: Option<CoordinatorExperts>)
    -> Result<(Planned<'a>, Option<(Vec<std::net::TcpStream>, crate::shared::memory::push_exl3::CoordinatorRanks)>)> {
    let dense = dense::plan_records(snapshot, records.clone(), &devices, sparks)?;
    use crate::shared::experts::{layer::ExpertLayer, rtx::push::WholeOwner};
    let owners = (0..2).map(|rank| {
        let mut selections = (0..tp2_layers).map(|layer| ExpertLayer::BackboneTp2 { layer, rank }).collect::<Vec<_>>();
        if draft_expert_bytes > 0 { selections.extend((0..3).map(|stage| ExpertLayer::DsparkTp2 { stage, rank })); }
        Ok(WholeOwner { rank, selections, budget: tp2_budgets[rank].checked_add(draft_expert_bytes)
            .context("V4.1 mixed expert admission overflow")? })
    }).collect::<Result<Vec<_>>>()?;
    anyhow::ensure!(fitq.is_none() || (tp2_layers == 0 && draft_expert_bytes == 0),
        "V4.1 FITQ and native TP2 experts cannot share a rank");
    let experts = if fitq.is_some() { fitq } else if draft_expert_bytes > 0 { Some(CoordinatorExperts::Native { owners }) }
        else if tp2_layers > 0 { Some(CoordinatorExperts::Tp2 {
            layers: (0..tp2_layers).collect(), budgets: tp2_budgets.to_vec(),
        }) } else { None };
    let (push, ranks) = if sparks == 0 {
        (CoordinatorPush::prepare_alone(snapshot, Some(catalog), 2, experts)?, None)
    } else {
        let (push, streams, ranks) = CoordinatorPush::prepare(snapshot, Some(catalog), 2, experts)?;
        (push, Some((streams, ranks)))
    };
    Ok((Planned { push, dense: Some(dense), sparks }, ranks))
}

impl<'a> Planned<'a> {
    /// Receives both GPUs' ranks (dense and TP2 halves) while the Sparks load.
    /// A namespace launch only publishes after the whole group commits.
    pub(super) fn receive(self, devices: [Device<'a>; 2], catalog: &OfficialV41Catalog)
        -> Result<Option<[PushedExperts<'a>; 2]>> {
        let Self { push, dense, sparks } = self;
        let started = std::time::Instant::now();
        let (pushed, ()) = push.receive_with(devices.to_vec(), Some(catalog), sparks, dense.map(Ok), || ());
        let pushed = PushPolicy::Required.committed(pushed)?;
        tracing::info!(pushed = pushed.is_some(), elapsed_ms = started.elapsed().as_millis(),
            "V4.1 coordinator push ranks received");
        pushed.map(|ranks| <[_; 2]>::try_from(ranks).map_err(|_| anyhow::anyhow!("two coordinator GPUs"))).transpose()
    }
}

/// A drafter checkpoint's TP2 halves and the dense operands of `prepared`, as a group of the two cards alone.
/// The target's group holds slot packages, which cannot share a rank with native halves.
pub(super) fn draft_halves<'a>(drafter: &OfficialV41Catalog, devices: [Device<'a>; 2], records: &Records,
    expert_bytes: usize) -> Result<[Vec<crate::shared::experts::layer::ExpertWeights<'a>>; 2]> {
    use crate::shared::experts::{layer::ExpertLayer, rtx::push::WholeOwner};
    let snapshot = drafter.snapshot();
    let dense = dense::plan_records(snapshot, records.clone(), &devices, 0)?;
    let owners = (0..2).map(|rank| WholeOwner { rank, budget: expert_bytes,
        selections: (0..3).map(|stage| ExpertLayer::DsparkTp2 { stage, rank }).collect() }).collect();
    let path = snapshot.to_path_buf();
    let push = CoordinatorPush::prepare_alone_reopened(snapshot, Some(drafter), 2,
        Some(CoordinatorExperts::Native { owners }), None,
        move || cuteafd_loader_placement::families::deepseek_v41::v41_catalog::drafter::open(&path))?;
    let [left, right] = Planned { push, dense: Some(dense), sparks: 0 }.receive(devices, drafter)?
        .context("V4.1 TP2 dSpark requires committed push")?;
    let stages = [left.native()?, right.native()?];
    anyhow::ensure!(stages.iter().all(|rank| rank.len() == 3), "the drafter's group did not deliver three stages");
    Ok(stages)
}

/// One GPU's dense and whole-layer payload; with no Sparks this owns the driver.
pub(super) struct Whole<'a> {
    push: CoordinatorPush,
    dense: (Vec<crate::shared::experts::rtx::push::DensePlan>, Vec<dense::DenseArena<'a>>),
    sparks: usize,
}

#[allow(clippy::type_complexity)]
pub(super) fn plan_whole<'a>(snapshot: &std::path::Path, catalog: &OfficialV41Catalog,
    device: Device<'a>, records: &Records,
    selected: &[(crate::shared::experts::layer::ExpertLayer, usize)], sparks: usize, fitq: Option<CoordinatorExperts>)
    -> Result<(Whole<'a>, Option<(Vec<std::net::TcpStream>, crate::shared::memory::push_exl3::CoordinatorRanks)>)> {
    let dense = dense::plan_records(snapshot, records.clone(), &[device], sparks)?;
    let budget = selected.iter().try_fold(0usize, |sum, (_, bytes)| sum.checked_add(*bytes))
        .context("V4.1 whole expert resident bytes overflow")?;
    anyhow::ensure!(fitq.is_none() || selected.is_empty(), "V4.1 FITQ and native whole experts cannot share a rank");
    let experts = fitq.or_else(|| (!selected.is_empty()).then(|| CoordinatorExperts::Whole {
        owners: vec![crate::shared::experts::rtx::push::WholeOwner { rank: 0,
            selections: selected.iter().map(|(selection, _)| *selection).collect(), budget }],
    }));
    let (push, ranks) = if sparks == 0 {
        (CoordinatorPush::prepare_alone(snapshot, Some(catalog), 1, experts)?, None)
    } else {
        let (push, streams, ranks) = CoordinatorPush::prepare(snapshot, Some(catalog), 1, experts)?;
        (push, Some((streams, ranks)))
    };
    Ok((Whole { push, dense, sparks }, ranks))
}

impl<'a> Whole<'a> {
    pub(super) fn receive(self, device: Device<'a>, catalog: &OfficialV41Catalog) -> Result<PushedExperts<'a>> {
        let Self { push, dense, sparks } = self;
        let (received, ()) = push.receive_with(vec![device], Some(catalog), sparks, Some(Ok(dense)), || ());
        let mut ranks = PushPolicy::Required.committed(received)?
            .context("V4.1 required whole payload")?;
        anyhow::ensure!(ranks.len() == 1, "V4.1 whole payload requires one coordinator rank");
        Ok(ranks.remove(0))
    }
}

/// Fills `records` through the mount on their GPUs (default streams).
pub(super) fn fill(library: &cuteafd_ffi::NativeLibrary, records: &Records) -> Result<()> {
    let started = std::time::Instant::now();
    dense::fill_records_by_mount(library, records, |_| std::ptr::null_mut())
        .context("V4.1 coordinator dense mount fill")?;
    let (bytes, operands, staged, steps, largest, finishes) = records.summary();
    tracing::info!(bytes, operands, staged, steps, largest, finishes, elapsed_ms = started.elapsed().as_millis(),
        "V4.1 coordinator dense records filled through the mount");
    Ok(())
}
