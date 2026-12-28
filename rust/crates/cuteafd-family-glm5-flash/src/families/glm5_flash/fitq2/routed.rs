//! One serialized RTX execution per selected coordinator. No public launch hook.
use super::*;
use crate::shared::{
    experts::rtx::{
        RtxExpertLayer, RtxShard,
        exl3::{Exl3Tp2, Exl3Tp2Weights, fitq2, glmf_fitq2},
    },
    memory::receipts::Inventory,
};
use cuteafd_core::{ExpertGeometry, memory_layout::Category};
use cuteafd_loader_placement::{
    formats::fitq2::RtxWorkspace,
    placement::{ExpertHome, planner as p},
    plan::fitq_decode::RoutedPrograms,
};
use std::path::Path;

pub(super) struct Package {
    pub owners: Vec<(String, usize)>,
    workspace: RtxWorkspace,
}

pub(super) fn requests(
    package: &Path,
    tp: usize,
    rows: usize,
    policy: impl Into<RoutedPrograms>,
) -> Result<Package> {
    let policy = policy.into();
    let selection = fitq2::selection(policy);
    let [scratch, output] = glmf_fitq2::workspace_requests(package, tp, rows, policy)?;
    let owners = Exl3Tp2::allocation_layout_for_selection(
        package,
        rows,
        ExpertGeometry::GLM5_FLASH,
        selection,
        policy.prefill.into(),
    )?;
    let ((key, bytes), buffers) = owners.split_last().context("missing FITQ output")?;
    ensure!(
        key == "output"
            && *bytes == output
            && buffers
                .iter()
                .try_fold(0usize, |sum, (_, n)| sum.checked_add(*n))
                == Some(scratch),
        "FITQ scratch or output differs from package"
    );
    Ok(Package {
        owners,
        workspace: RtxWorkspace {
            rows,
            policy,
            requests: [scratch, output],
        },
    })
}

pub(super) struct Rank {
    shard: RtxShard,
    budget: usize,
    location: p::Location,
    owners: BTreeMap<String, (Category, u64)>,
}

impl Rank {
    pub(super) fn delivery<'v>(
        &self,
        view: &'v CheckpointView,
        device: i32,
        package: &Path,
        layers: &[usize],
        workspace: RtxWorkspace,
    ) -> Result<glmf_fitq2::RoutedDelivery<'v>> {
        glmf_fitq2::RoutedDelivery::prepare(
            view,
            device,
            package,
            self.shard,
            layers,
            workspace,
            self.budget,
        )
    }

    pub(super) fn delivery_plans<'v>(
        &self,
        view: &'v CheckpointView,
        device: i32,
        package: &Path,
        layers: Vec<(usize, cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging)>,
        workspace: RtxWorkspace,
    ) -> Result<glmf_fitq2::RoutedDelivery<'v>> {
        glmf_fitq2::RoutedDelivery::prepare_plans(
            view,
            device,
            package,
            layers,
            workspace,
            self.budget,
        )
    }

    pub(super) fn bind<'a>(
        &self,
        weights: Exl3Tp2Weights<'a>,
        mapping: p::CoordinatorDevices<'_>,
        rank: usize,
    ) -> Result<Exl3Tp2<'a>> {
        let lane = weights.execution()?;
        let mut inventory = Inventory::new(
            mapping,
            "glmf.fitq2.workspace",
            p::Lifetime::TARGET,
            Category::Workspace,
            "FITQ RTX workspace",
        );
        lane.allocation_receipts(&mut inventory, &rank.to_string())?;
        self.verify(inventory.receipts.into_iter().map(|r| r.allocation))?;
        Ok(lane)
    }

    pub(super) fn verify(
        &self,
        allocations: impl IntoIterator<Item = p::Allocation>,
    ) -> Result<()> {
        let mut missing = self.owners.clone();
        for a in allocations {
            ensure!(a.location == self.location, "wrong FITQ rank for {}", a.id);
            if a.view.is_none() {
                ensure!(
                    missing.remove(&a.id) == Some((a.category, a.bytes)),
                    "unexpected or changed FITQ allocation {}",
                    a.id
                );
            }
        }
        ensure!(missing.is_empty(), "missing FITQ allocations {missing:?}");
        Ok(())
    }
}

/// Validate all ranks before creating the first device allocation.
pub(super) fn prepare(
    admitted: &AdmittedGlmf,
    devices: &[i32],
    package: &Path,
) -> Result<(RtxWorkspace, Vec<Rank>)> {
    p::CoordinatorDevices::new(devices)?;
    let placement = &admitted.placement;
    let tp = devices.len();
    let workspace = admitted
        .fitq2_workspace
        .context("no admitted FITQ RTX workspace")?;
    if let Some(cache) = &admitted.static_expert_cache {
        ensure!(
            tp == 1 && !cache.rtx_layers.is_empty() && placement.tp2.is_none(),
            "FITQ static expert cache requires single-card coordinator and nonempty RTX layers"
        );
        let package = requests(package, 1, workspace.rows, workspace.policy)?;
        ensure!(
            workspace == package.workspace,
            "FITQ static package workspace changed after admission"
        );
        let device = devices[0];
        let location = p::Location::coordinator(0);
        let mut expected: BTreeMap<_, _> = package
            .owners
            .iter()
            .map(|(name, bytes)| {
                (
                    format!("glmf.fitq2.workspace.0.{name}"),
                    (Category::Workspace, *bytes as u64),
                )
            })
            .collect();
        let ledger = admitted.solved.facts.allocations.iter().filter(|a| {
            a.location == location
                && ((a.category == Category::Experts
                    && a.group != cuteafd_core::expert_cache::OWNER_PULL_AREA)
                    || a.group == "FITQ RTX workspace")
        });
        let arena = ledger
            .clone()
            .find(|a| a.category == Category::Experts && a.view.is_none())
            .context("missing FITQ static RTX arena")?;
        ensure!(
            arena
                .id
                .starts_with(&format!("experts.fitq2.gpu.{device}."))
                && arena.bytes == cache.arena_layout.bytes() as u64,
            "FITQ static RTX arena device or size differs from admission"
        );
        expected.insert(arena.id.clone(), (Category::Experts, arena.bytes));
        let budget = expected
            .values()
            .try_fold(0u64, |sum, (_, n)| sum.checked_add(*n))
            .context("FITQ static rank overflow")?;
        if placement.onboard_layers > 0 {
            ensure!(
                placement
                    .expert_ranges
                    .first()
                    .is_some_and(|range| range.peak_bytes == budget),
                "FITQ static RTX peak differs from placement"
            );
        }
        let spec = Rank {
            shard: RtxShard::Whole,
            budget: budget.try_into()?,
            location,
            owners: expected,
        };
        spec.verify(ledger.cloned())?;
        return Ok((workspace, vec![spec]));
    }
    let layers = &admitted.working.rtx_layers;
    let home = if tp == 1 {
        ExpertHome::RtxWhole { gpu: 0 }
    } else {
        ExpertHome::RtxTp2
    };
    ensure!(
        !layers.is_empty()
            && placement.onboard_layers == layers.len()
            && placement.expert_ranges.len() == tp
            && placement.tp2.is_some() == (tp == 2)
            && placement
                .layers
                .iter()
                .enumerate()
                .all(|(i, l)| if layers.contains(&i) {
                    l.experts == home
                } else {
                    matches!(l.experts, ExpertHome::Dense | ExpertHome::Spark)
                })
            && layers.windows(2).all(|pair| pair[0] < pair[1])
            && layers.iter().all(|&i| i < placement.layers.len()),
        "FITQ RTX layer assignment differs from admission"
    );
    let package = requests(package, tp, workspace.rows, workspace.policy)?;
    ensure!(
        workspace == package.workspace,
        "FITQ package workspace changed after admission"
    );
    let mut ranks = Vec::new();
    for (rank, device) in devices.iter().enumerate() {
        let (shard, first, count, peak) = if let Some(pair) = &placement.tp2 {
            (
                RtxShard::Tp2 { rank: rank as u8 },
                pair.first,
                pair.layers,
                pair.peak_bytes[rank],
            )
        } else {
            let range = placement.expert_ranges[0];
            (RtxShard::Whole, range.first, range.layers, range.peak_bytes)
        };
        // Counts index routed layers. Dense MLPs may separate their absolute
        // IDs, which the RTX lane looks up with resident_index.
        ensure!(
            first == layers[0] && count == layers.len(),
            "FITQ expert range changed"
        );
        let location = p::Location::coordinator(rank as u8);
        let mut expected: BTreeMap<_, _> = package
            .owners
            .iter()
            .map(|(name, bytes)| {
                (
                    format!("glmf.fitq2.workspace.{rank}.{name}"),
                    (Category::Workspace, *bytes as u64),
                )
            })
            .collect();
        let ledger = admitted.solved.facts.allocations.iter().filter(|a| {
            a.location == location
                && ((a.category == Category::Experts
                    && a.group != cuteafd_core::expert_cache::OWNER_PULL_AREA)
                    || a.group == "FITQ RTX workspace")
        });
        let arena = ledger
            .clone()
            .find(|a| a.category == Category::Experts && a.view.is_none())
            .context("missing FITQ RTX arena")?;
        ensure!(
            arena
                .id
                .starts_with(&format!("experts.fitq2.gpu.{device}.")),
            "wrong FITQ RTX arena device"
        );
        expected.insert(arena.id.clone(), (Category::Experts, arena.bytes));
        let budget = expected
            .values()
            .try_fold(0u64, |sum, (_, n)| sum.checked_add(*n))
            .context("FITQ rank overflow")?;
        ensure!(budget == peak, "FITQ RTX peak differs from placement");
        let spec = Rank {
            shard,
            budget: budget.try_into()?,
            location,
            owners: expected,
        };
        spec.verify(ledger.cloned())?;
        ranks.push(spec);
    }
    Ok((workspace, ranks))
}

/// Mount a nonempty admitted RTX prefix. The caller retains one lane per
/// logical rank and serializes this upload with the target reader.
pub fn load_routed<'a>(
    view: &CheckpointView,
    admitted: &AdmittedGlmf,
    devices: &[Device<'a>],
    package: &Path,
) -> Result<Vec<Exl3Tp2<'a>>> {
    let ordinals = devices.iter().map(|d| d.id).collect::<Vec<_>>();
    let (workspace, ranks) = prepare(admitted, &ordinals, package)?;
    let mapping = p::CoordinatorDevices::new(&ordinals)?;
    devices
        .iter()
        .copied()
        .zip(ranks)
        .enumerate()
        .map(|(rank, (device, spec))| {
            let weights = if let Some(cache) = &admitted.static_expert_cache {
                Exl3Tp2Weights::load_glmf_fitq2_plans(
                    device,
                    view,
                    package,
                    spec.shard,
                    cache.rtx_layers.clone(),
                    workspace,
                    spec.budget,
                )?
            } else {
                Exl3Tp2Weights::load_glmf_fitq2(
                    device,
                    view,
                    package,
                    spec.shard,
                    admitted.working.rtx_layers.clone(),
                    workspace,
                    spec.budget,
                )?
            };
            spec.bind(weights, mapping, rank)
        })
        .collect()
}
