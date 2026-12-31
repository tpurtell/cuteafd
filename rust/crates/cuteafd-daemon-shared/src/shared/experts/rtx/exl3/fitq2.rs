//! Generalized native FITQ 2.0 RTX coordinator rank loader (`Whole` and `Tp2`).
//!
//! Binds preplanned `#1061` [`RoutedLayerStaging`] descriptors directly into one
//! admitted rank-wide [`DeviceWeightArena`] with zero legacy `Exl3Catalog`, zero
//! repacking, and explicit Option-C + `fitq_abi == 1` manifest enforcement.
//!
//! Shared across gated (Qwen4 MoE, GLM Flash, etc.) and ungated (NemoChonk trunk
//! & MTP) geometries, both `InputMajor` and `N64Major` tile layouts, and both
//! `Exact` (A16) and `Int8` (WS-A8 prefill) routed policies.
use super::{Exl3Tp2, Exl3Tp2Weights, LanePackage, PackageExports, RtxSelectionPolicy, RtxShard, validate_layers};
use crate::shared::{
    experts::exl3::{
        execution::{Exl3Execution, Exl3Prefill, Exl3ReductionPlan, Exl3RowPolicy, Exl3WorkspaceAlign},
        fitq2 as staging,
    },
    memory::device::Device,
};
use anyhow::{Context, Result, bail, ensure};
use cuteafd_core::{ExpertGeometry, ExpertPackage, expert_geometry};
use cuteafd_loader_io::Exl3Codebook;
use cuteafd_loader_placement::{
    V41Exl3Layer,
    formats::fitq2::{ExpertTileOrder, RoutedLayerStaging, RtxWorkspace},
    placement::{expert_cache::Fitq2PartialCacheAdmission, rtx_onboard::routed_capacity_manifest_for},
    plan::{checkpoint::CheckpointView, fitq_decode::RoutedPrograms, fitq_prefill::Policy},
};
use std::{path::{Path, PathBuf}, rc::Rc};

/// Validate every required capacity manifest in `package` against `(geometry, tp,
/// policy, tile_order)` (SM120, FP32 sums, Option-C `fitq2_routed_layout`,
/// `fitq_abi == 1`, canonical decode reduction) and return the aligned RTX
/// workspace byte budget.
pub fn fitq2_rtx_workspace_bytes(
    geometry: ExpertGeometry,
    package: &Path,
    tp: usize,
    rows: usize,
    policy: impl Into<RoutedPrograms>,
    tile_order: ExpertTileOrder,
) -> Result<usize> {
    let [scratch, output] = fitq2_rtx_workspace_requests(geometry, package, tp, rows, policy, tile_order)?;
    scratch.checked_add(output).context("FITQ 2.0 RTX workspace overflow")
}

/// Physical requests for aligned execution scratch and the FP32 token output.
pub fn fitq2_rtx_workspace_requests(
    geometry: ExpertGeometry,
    package: &Path,
    tp: usize,
    rows: usize,
    policy: impl Into<RoutedPrograms>,
    tile_order: ExpertTileOrder,
) -> Result<[usize; 2]> {
    packages_workspace_requests(&[(geometry, package, PackageExports::default())], tp, rows, policy.into(), tile_order)
}

/// [`fitq2_rtx_workspace_requests`] of a rank that binds the programs of several packages, chosen by layer: the
/// scratch all of them share once, the private storage of each, and one output. `entries` are the ones with a layer on
/// the rank. An entry without one binds no program there and must be left out.
pub fn fitq2_rtx_packages_workspace_requests(
    entries: &[ExpertPackage],
    tp: usize,
    rows: usize,
    policy: impl Into<RoutedPrograms>,
    tile_order: ExpertTileOrder,
) -> Result<[usize; 2]> {
    lane_geometry(entries)?;
    let packages: Vec<_> = entries
        .iter()
        .map(|entry| (entry.geometry, entry.package.as_path(), entry.into()))
        .collect();
    packages_workspace_requests(&packages, tp, rows, policy.into(), tile_order)
}

/// The geometry a rank reads its row sizes, capacities, input rows and alignment from. `entries` may differ in their
/// activation, but in nothing a lane derives from the geometry once for all its layers.
pub fn lane_geometry(entries: &[ExpertPackage]) -> Result<ExpertGeometry> {
    ExpertPackage::check(entries)?;
    let first = entries[0].geometry;
    let derived = |geometry: ExpertGeometry| (Exl3RowPolicy::for_geometry(geometry), geometry.exl3_bf16_input(),
        Exl3WorkspaceAlign::for_rtx_geometry(geometry), geometry.activation.is_gated(), geometry.partial_replies());
    for entry in entries {
        ensure!(derived(entry.geometry) == derived(first),
            "expert package {} ({:?}) cannot share a rank with {} ({:?}): their capacities, input rows, alignment, \
             gate or replies differ", entry.package.display(), entry.geometry.activation, entries[0].package.display(),
            first.activation);
    }
    Ok(first)
}

fn packages_workspace_requests(
    packages: &[(ExpertGeometry, &Path, PackageExports)],
    tp: usize,
    rows: usize,
    policy: RoutedPrograms,
    tile_order: ExpertTileOrder,
) -> Result<[usize; 2]> {
    let (geometry, _, _) = *packages.first().context("FITQ 2.0 RTX rank without an expert package")?;
    let row_policy = Exl3RowPolicy::for_geometry(geometry);
    for &(geometry, package, exports) in packages {
        check_package_exports(geometry, package, tp, rows, policy, tile_order, exports)?;
    }
    let directories: Vec<_> = packages.iter().map(|&(_, package, exports)| (package, exports)).collect();
    Exl3Tp2::allocation_sizes_for_package_specs(
        &directories,
        geometry.hidden as usize,
        rows,
        row_policy,
        selection(policy),
        Exl3Tp2::input_format_for(geometry),
        Exl3Prefill::from(policy.prefill),
        Exl3WorkspaceAlign::for_rtx_geometry(geometry),
    )
}

/// Refuses a package marked decode-only that has a layer for which the card may run WS A8 prefill.
fn check_decode_only<'l>(held: &[LanePackage], layer: impl Fn(usize) -> &'l RoutedLayerStaging) -> Result<()> {
    for package in held.iter().filter(|package| package.exports.decode_only) {
        if let Some(plan) = package.members.iter().map(|&member| layer(member)).find(|plan| plan.runs_ws_a8_prefill()) {
            bail!("{}: runs INT8 prefill on the card, and {} binds its decode programs only", plan.layer_prefix,
                package.package.display());
        }
    }
    Ok(())
}

/// Every capacity record of one package against its own geometry, activation, and ragged mode.
fn check_package_exports(
    geometry: ExpertGeometry,
    package: &Path,
    tp: usize,
    rows: usize,
    policy: RoutedPrograms,
    tile_order: ExpertTileOrder,
    exports: PackageExports,
) -> Result<()> {
    let ragged = exports.ragged;
    ensure!(
        matches!(tp, 1 | 2) && (geometry.intermediate as usize) % tp == 0,
        "RTX FITQ 2.0 routed package requires TP1 or TP2 dividing intermediate {}",
        geometry.intermediate
    );
    let row_policy = Exl3RowPolicy::for_geometry(geometry);
    let mut paths = Vec::new();
    for capacity in policy.package_capacities(row_policy, rows, exports.decode_only)? {
        let meta = routed_capacity_manifest_for(package, Exl3Codebook::FitqF32, capacity, policy, ragged)?;
        if geometry == ExpertGeometry::GLM5_FLASH {
            ensure!(tile_order == ExpertTileOrder::InputMajor, "GLM Flash requires input-major FITQ");
            Exl3Execution::validate_glmf_fitq2(meta, capacity, tp)?;
        } else {
            Exl3Execution::validate_fitq2_manifest(&meta, geometry, capacity, tp, 1, tile_order, [12, 0])
                .with_context(|| format!("FITQ 2.0 RTX TP{tp} {} routed program", policy.export_for(capacity, ragged)))?;
            ensure!(
                meta.get("output_dtype").and_then(serde_json::Value::as_str) == Some("fp32"),
                "RTX FITQ 2.0 {} {} TP{tp} requires SM120 non-segment FP32-output Option-C export",
                geometry.key(),
                policy.export_for(capacity, ragged)
            );
        }
        paths.push(package.join(policy.export_for(capacity, ragged)));
    }
    Exl3ReductionPlan::new(&paths)?;
    Ok(())
}

/// Staging can be exact even when the same weights decode in INT8. Recheck the
/// resolved policy against the mounted package before reading any programs.
pub(super) fn check_activation_blocks(view: &CheckpointView, policy: RoutedPrograms) -> Result<()> {
    if policy.prefill.routed() || policy.decode.routed() {
        view.fitq2().context("missing FITQ 2.0 manifest")?.a8.require_a8()?;
    }
    Ok(())
}

/// One RTX rank's routed experts, checked against its installed programs before any GPU allocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RtxRoutedPreflight {
    pub tp: usize,
    pub rank: usize,
    /// The deployment's packages, with the layers of each; the rank binds those with a layer of its own.
    pub packages: Vec<ExpertPackage>,
    pub arena_bytes: usize,
    pub workspace: RtxWorkspace,
    pub required_budget_bytes: usize,
    pub layer_ids: Vec<usize>,
}

/// The checked experts of one card.
#[derive(Debug, Clone)]
pub struct CardExperts {
    pub layers: Vec<(usize, RoutedLayerStaging)>,
    pub check: RtxRoutedPreflight,
}

impl CardExperts {
    /// Check a single card's whole-pinned and partial layers together, using the cache's
    /// admitted row count. The family selects the activation packages for those layers.
    pub fn check_partial(family: &str, cards: usize, cache: &Fitq2PartialCacheAdmission,
        preflight: impl FnOnce(usize, &[(usize, RoutedLayerStaging)]) -> Result<RtxRoutedPreflight>) -> Result<Self> {
        ensure!(cards == 1 && !cache.rtx_layers.is_empty(),
            "{family} partial expert cache requires 1 coordinator GPU and nonempty RTX layers");
        let [scratch, output] = cache.card_workspace;
        let planned = [usize::try_from(scratch)?, usize::try_from(output)?];
        let layers = cache.rtx_layers.clone();
        let check = preflight(cache.workspace_rows, &layers)?;
        let card = Self { layers, check };
        card.check_workspace(0, planned)?;
        Ok(card)
    }

    /// Compare the bound scratch and output requests with the family's placement plan.
    pub fn check_workspace(&self, rank: usize, planned: [usize; 2]) -> Result<()> {
        ensure!(self.check.workspace.requests == planned,
            "card {rank} binds a workspace of {:?} bytes, and the plan counted {planned:?}", self.check.workspace.requests);
        Ok(())
    }

    /// Recheck the actual staged layer order before mounting or adopting pushed weights.
    pub fn verify_mount(&self, rank: usize, rows: usize, programs: RoutedPrograms) -> Result<()> {
        let ids: Vec<_> = self.layers.iter().map(|(layer, _)| *layer).collect();
        self.check.verify_mount(rank, rows, programs, &ids)
    }
}

/// How a mounted backbone rank selects programs from its preflight.
#[derive(Clone, Copy)]
pub enum CardPackages {
    /// Every layer shares the family's single package and geometry.
    Single(ExpertGeometry),
    /// Each layer uses its checked activation package.
    ByLayer,
}

impl CardPackages {
    /// Mount in rank order. A Spark-only placement still needs one empty entry per device.
    pub fn mount_cards<'a>(self, devices: &[Device<'a>], view: &CheckpointView, world: usize,
        rows: usize, programs: RoutedPrograms, cards: Vec<CardExperts>) -> Result<Vec<Option<Exl3Tp2<'a>>>> {
        ensure!(devices.len() == world, "{} cards for expert programs of {}", devices.len(), world);
        if cards.is_empty() { return Ok(devices.iter().map(|_| None).collect()); }
        ensure!(cards.len() == world, "{} checked cards of {}", cards.len(), world);
        devices.iter().zip(cards).enumerate().map(|(rank, (&device, card))| {
            self.mount_rank(device, view, [rank, world], rows, programs, card).map(Some)
        }).collect()
    }

    /// Partial caches mount a whole rank with their own admitted workspace row count.
    pub fn mount_whole<'a>(self, device: Device<'a>, view: &CheckpointView, rows: usize,
        programs: RoutedPrograms, card: CardExperts) -> Result<Exl3Tp2<'a>> {
        self.mount_rank(device, view, [0, 1], rows, programs, card)
    }

    fn mount_rank<'a>(self, device: Device<'a>, view: &CheckpointView, [rank, world]: [usize; 2],
        rows: usize, programs: RoutedPrograms, card: CardExperts) -> Result<Exl3Tp2<'a>> {
        card.verify_mount(rank, rows, programs)?;
        let CardExperts { layers, check } = card;
        let plans = layers.into_iter().map(|(layer, plan)| (V41Exl3Layer::Backbone(layer), plan)).collect();
        let shard = if world == 1 { RtxShard::Whole } else { RtxShard::Tp2 { rank: rank as u8 } };
        let packages = match self {
            Self::Single(geometry) => Packages::One(geometry, check.package()?),
            Self::ByLayer => Packages::Checked(&check.packages),
        };
        Exl3Tp2Weights::load_fitq2_tagged(device, packages, view, shard, plans, check.workspace,
            check.required_budget_bytes, target_tag(), None)?.execution()
    }
}

impl RtxRoutedPreflight {
    /// The directory of a deployment with one package.
    pub fn package(&self) -> Result<&Path> {
        ensure!(self.packages.len() == 1, "rank {} was checked with {} expert packages, and its caller takes one",
            self.rank, self.packages.len());
        Ok(&self.packages[0].package)
    }

    /// `rank` of `tp` cards holds `layers` and binds up to `rows` rows of `package` (the rank layout's directory),
    /// inside `budget`.
    #[allow(clippy::too_many_arguments)]
    pub fn check(
        view: &CheckpointView,
        geometry: ExpertGeometry,
        [rank, tp]: [usize; 2],
        device: i32,
        package: PathBuf,
        rows: usize,
        policy: RoutedPrograms,
        tile_order: ExpertTileOrder,
        layers: &[(usize, RoutedLayerStaging)],
        budget: usize,
    ) -> Result<Self> {
        let entry = ExpertPackage {
            geometry,
            package,
            layers: layers.iter().map(|(layer, _)| *layer).collect(),
            ragged: false,
            decode_only: false,
        };
        Self::check_packages(view, &[entry], [rank, tp], device, rows, policy, tile_order, layers, budget)
    }

    /// [`Self::check`] for a deployment with several packages, `entries`, whose layers differ in their activation: the
    /// rank binds the programs of every entry that has one of `layers`, over one arena and one shared scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn check_packages(
        view: &CheckpointView,
        entries: &[ExpertPackage],
        [rank, tp]: [usize; 2],
        device: i32,
        rows: usize,
        policy: RoutedPrograms,
        tile_order: ExpertTileOrder,
        layers: &[(usize, RoutedLayerStaging)],
        budget: usize,
    ) -> Result<Self> {
        check_activation_blocks(view, policy)?;
        let geometry = lane_geometry(entries)?;
        let family = geometry.key();
        let ids: Vec<usize> = layers.iter().map(|(layer, _)| *layer).collect();
        ExpertPackage::check_cover(entries, &ids)?;
        let held = LanePackage::held(entries, &ids);
        check_decode_only(&held, |member| &layers[member].1)?;
        let requests = packages_workspace_requests(
            &held
                .iter()
                .map(|package| (package.geometry, package.package.as_path(), package.exports))
                .collect::<Vec<_>>(),
            tp,
            rows,
            policy,
            tile_order,
        )?;
        let workspace_bytes = requests[0].checked_add(requests[1]).context("FITQ 2.0 RTX workspace overflow")?;
        let mut residencies = Vec::with_capacity(layers.len());
        for (layer, plan) in layers {
            ensure!(ExpertPackage::of(entries, *layer)?.ragged == plan.is_ragged(),
                "{family} FITQ 2.0 RTX rank {rank} layer {layer} storage disagrees with package");
            ensure!(
                !plan.spark && plan.world == tp && plan.rank == rank,
                "{family} FITQ 2.0 RTX rank {rank} layer {layer} ({}) requires matching RTX TP{tp} staging plan",
                plan.layer_prefix
            );
            staging::verify_fitq2_layer_identity(V41Exl3Layer::Backbone(*layer), plan, Some(view))?;
            residencies.push(staging::residency_for_fitq2_layer(V41Exl3Layer::Backbone(*layer), plan)?);
        }
        let plans: Vec<&_> = layers.iter().map(|(_, plan)| plan).collect();
        let arena_bytes = staging::rank_arena_layout(device, "fitq2", &plans)?.bytes();
        for package in &held {
            let residencies: Vec<&_> = package.members.iter().map(|&member| &residencies[member]).collect();
            for capacity in policy.package_capacities(Exl3RowPolicy::for_geometry(geometry), rows, package.exports.decode_only)? {
                Exl3Execution::validate_planned_residencies(
                    &package.package.join(policy.export_for(capacity, package.exports.ragged)),
                    &residencies,
                    package.geometry,
                )
                .with_context(|| {
                    format!(
                        "{family} FITQ 2.0 RTX rank {rank} {} routed program",
                        policy.export_for(capacity, package.exports.ragged)
                    )
                })?;
            }
        }
        let required_budget_bytes = arena_bytes.checked_add(workspace_bytes).context("FITQ 2.0 RTX routed budget overflow")?;
        ensure!(
            required_budget_bytes <= budget,
            "{family} FITQ 2.0 RTX rank {rank} routed arena ({arena_bytes}) + workspace ({workspace_bytes}) = \
             {required_budget_bytes} bytes exceeds admitted budget {budget} bytes"
        );
        Ok(Self {
            rank,
            tp,
            packages: entries.to_vec(),
            arena_bytes,
            workspace: RtxWorkspace { rows, policy, requests },
            required_budget_bytes,
            layer_ids: layers.iter().map(|(layer, _)| *layer).collect(),
        })
    }

    /// A mount binds exactly what this check saw.
    pub fn verify_mount(&self, rank: usize, rows: usize, policy: RoutedPrograms, layers: &[usize]) -> Result<()> {
        ensure!(
            self.rank == rank && self.workspace.rows == rows
                && self.workspace.policy == policy && self.layer_ids == layers,
            "FITQ 2.0 RTX rank {rank} mount differs from preflight rank, rows, policy or layers"
        );
        Ok(())
    }
}

/// Preload every Option-C FITQ 2.0 routed-expert capacity module on `device` inside
/// `PreWeight` so its CUDA driver code residency is measured in the pre-weight sample
/// with zero late module loads during weight mounting.
pub fn preload_fitq2_modules<'a>(
    device: Device<'a>,
    geometry: ExpertGeometry,
    package: &Path,
    tp: usize,
    rows: usize,
    policy: impl Into<RoutedPrograms>,
    tile_order: ExpertTileOrder,
) -> Result<Vec<crate::shared::experts::exl3::execution::Exl3Modules<'a>>> {
    let policy = policy.into();
    fitq2_rtx_workspace_requests(geometry, package, tp, rows, policy, tile_order)?;
    let row_policy = Exl3RowPolicy::for_geometry(geometry);
    Exl3Tp2::preload_selected_modules(
        device,
        package,
        rows,
        row_policy,
        selection(policy),
        Exl3Tp2::input_format_for(geometry),
        Exl3Prefill::from(policy.prefill),
    )
}

/// Preload every Option-C FITQ 2.0 routed-expert capacity module across one or more
/// [`ExpertPackage`] entries (e.g. uniform + ragged hybrid entries) on `device` inside
/// `PreWeight`, in exact `initialize_lane_with_serial` package order.
pub fn preload_fitq2_packages_modules<'a>(
    device: Device<'a>,
    entries: &[ExpertPackage],
    tp: usize,
    rows: usize,
    policy: impl Into<RoutedPrograms>,
    tile_order: ExpertTileOrder,
) -> Result<Vec<crate::shared::experts::exl3::execution::Exl3Modules<'a>>> {
    let policy = policy.into();
    let geometry = lane_geometry(entries)?;
    fitq2_rtx_packages_workspace_requests(entries, tp, rows, policy, tile_order)?;
    let row_policy = Exl3RowPolicy::for_geometry(geometry);
    let format = Exl3Tp2::input_format_for(geometry);
    let prefill = Exl3Prefill::from(policy.prefill);
    let mut loaded = Vec::new();
    for entry in entries {
        loaded.extend(Exl3Tp2::preload_selected_modules_for(
            device,
            &entry.package,
            rows,
            row_policy,
            selection(policy),
            format,
            prefill,
            entry.into(),
        )?);
    }
    Ok(loaded)
}

/// How a lane picks its exports: INT8 decode, C6 decode, or canonical 16-bit decode.
pub fn selection(programs: RoutedPrograms) -> RtxSelectionPolicy {
    if programs.decode == Policy::Int8 { RtxSelectionPolicy::Int8Decode }
    else if programs.c6_decode { RtxSelectionPolicy::C6Decode }
    else { RtxSelectionPolicy::CanonicalDecode }
}

fn extract_rtx_layer_ids(
    geometry: ExpertGeometry,
    plans: &[(V41Exl3Layer, RoutedLayerStaging)],
    rank: u8,
) -> Result<Vec<usize>> {
    let first = plans
        .first()
        .context("FITQ 2.0 RTX routed load requires at least one layer")?;
    let mapped_layers = match first.0 {
        V41Exl3Layer::Backbone(_) => {
            let mut layers = Vec::with_capacity(plans.len());
            for (layer, _) in plans {
                let V41Exl3Layer::Backbone(id) = *layer else {
                    anyhow::bail!(
                        "FITQ 2.0 RTX routed mount cannot mix backbone and draft/MTP layers in one arena"
                    );
                };
                ensure!(
                    id < geometry.layers as usize,
                    "FITQ 2.0 RTX backbone layer {id} outside geometry ({} layers)",
                    geometry.layers
                );
                layers.push(id);
            }
            layers
        }
        V41Exl3Layer::Dspark(_) => {
            let mut mapped = Vec::with_capacity(plans.len());
            for (layer, _) in plans {
                let V41Exl3Layer::Dspark(stage) = *layer else {
                    anyhow::bail!(
                        "FITQ 2.0 RTX routed mount cannot mix draft/MTP and backbone layers in one arena"
                    );
                };
                let abs = (geometry.layers as usize)
                    .checked_add(stage)
                    .context("FITQ 2.0 draft/MTP layer ID overflow")?;
                mapped.push(abs);
            }
            mapped
        }
    };
    validate_layers(&mapped_layers, rank)?;
    Ok(mapped_layers)
}

/// What a rank's programs come from.
#[derive(Clone, Copy)]
enum Packages<'p> {
    /// One package for every layer, of the process's geometry.
    One(ExpertGeometry, &'p Path),
    /// A deployment's entries, of which the rank binds those with one of its layers.
    Checked(&'p [ExpertPackage]),
}

pub(crate) fn target_tag() -> cuteafd_core::memory_layout::ArenaTag<cuteafd_core::memory_layout::arena_class::Immutable> {
    cuteafd_core::memory_layout::ArenaTag::experts("experts/rtx-onboard")
}

impl<'a> Exl3Tp2Weights<'a> {
    /// Consume a committed RTX target owner through the same checks as a mounted rank.
    pub fn adopt_fitq2(
        device: Device<'a>,
        geometry: ExpertGeometry,
        view: &CheckpointView,
        preflight: &RtxRoutedPreflight,
        layers: &[(usize, RoutedLayerStaging)],
        owner: crate::shared::memory::weight_arena::ReadyArena<'a>,
    ) -> Result<Self> {
        ensure!(layers.iter().map(|(id, _)| *id).eq(preflight.layer_ids.iter().copied())
            && owner.allocation_buffer().bytes == preflight.arena_bytes
            && preflight.packages.first().is_some_and(|package| package.geometry == geometry),
            "FITQ committed layers, extent or geometry differ from preflight");
        let plans = layers.iter().map(|(id, p)| (V41Exl3Layer::Backbone(*id), p.clone())).collect();
        let shard = match (preflight.tp, preflight.rank) {
            (1, 0) => RtxShard::Whole,
            (2, rank @ 0..=1) => RtxShard::Tp2 { rank: rank as u8 },
            _ => anyhow::bail!("invalid FITQ preflight rank"),
        };
        Self::load_fitq2_tagged(device, Packages::Checked(&preflight.packages), view, shard, plans,
            preflight.workspace, preflight.required_budget_bytes, target_tag(), Some(owner))
    }

    /// Load a selected RTX rank (`Whole` or `Tp2 { rank }`) directly from preplanned
    /// `#1061` FITQ 2.0 [`RoutedLayerStaging`] descriptors into one admitted rank-wide
    /// `DeviceWeightArena` (zero legacy `Exl3Catalog`, zero repacking).
    ///
    /// Supports both gated (Qwen4 MoE, GLM Flash, etc.) and ungated (NemoChonk trunk
    /// & MTP) geometries, both `InputMajor` and `N64Major` Option-C layouts, and
    /// both `Exact` and `Int8` prefill policies.
    #[allow(clippy::too_many_arguments)]
    pub fn load_fitq2(
        device: Device<'a>,
        geometry: ExpertGeometry,
        view: &CheckpointView,
        package: &Path,
        shard: RtxShard,
        plans: Vec<(V41Exl3Layer, RoutedLayerStaging)>,
        workspace: RtxWorkspace,
        budget: usize,
    ) -> Result<Self> {
        Self::load_fitq2_tagged(device, Packages::One(geometry, package), view, shard, plans, workspace, budget,
            target_tag(), None)
    }

    /// [`Self::load_fitq2`] for a deployment with several packages, as [`RtxRoutedPreflight::check_packages`] checks
    /// it: one arena with all of `plans`, one scratch, and the programs of every entry that has one of the layers.
    #[allow(clippy::too_many_arguments)]
    pub fn load_fitq2_packages(
        device: Device<'a>,
        view: &CheckpointView,
        entries: &[ExpertPackage],
        shard: RtxShard,
        plans: Vec<(V41Exl3Layer, RoutedLayerStaging)>,
        workspace: RtxWorkspace,
        budget: usize,
    ) -> Result<Self> {
        Self::load_fitq2_tagged(device, Packages::Checked(entries), view, shard, plans, workspace, budget,
            target_tag(), None)
    }

    /// A single NextN layer immediately following the physical backbone, already staged
    /// in the same weight arena as its input, attention, shared expert and head norm.
    pub fn appended_draft(device: Device<'a>, view: &CheckpointView, package: &Path, plan: &RoutedLayerStaging,
        staged: crate::shared::fitq2_staging::StagedRoutedLayer<'a>, workspace: RtxWorkspace) -> Result<Self> {
        let geometry = expert_geometry();
        let RtxWorkspace { rows, policy, requests } = workspace;
        check_activation_blocks(view, policy)?;
        let shard = match (plan.world, plan.rank) {
            (1, 0) => RtxShard::Whole,
            (2, rank @ 0..=1) => RtxShard::Tp2 { rank: rank as u8 },
            _ => anyhow::bail!("invalid appended draft rank"),
        };
        let layer = cuteafd_loader_placement::formats::fitq2::layers(view)?;
        ensure!(layer == geometry.layers as usize && plan.hidden == geometry.hidden as usize
            && plan.global_intermediate == geometry.intermediate as usize && plan.gated == geometry.activation.is_gated(),
            "appended draft geometry mismatch");
        staging::verify_fitq2_ep_expert_block(plan, 0, 1, geometry.experts as usize)?;
        ensure!(requests == fitq2_rtx_workspace_requests(geometry, package, plan.world, rows, policy, plan.tile_order)?,
            "appended draft workspace changed after admission");
        let weight = staging::bind_appended_draft(device, view, plan, staged)?;
        let row_policy = Exl3RowPolicy::for_geometry(geometry);
        for capacity in policy.capacities(row_policy, rows)? {
            Exl3Execution::validate_planned_residencies(&package.join(policy.export(capacity)), &[&weight.layout], geometry)?;
        }
        Ok(Self { device, rank: plan.rank as u8, shard, layers: vec![layer], geometry, row_policy,
            selection: selection(policy), packages: LanePackage::only(geometry, package, 1), prefill: Exl3Prefill::from(policy.prefill),
            max_rows: rows, workspace_bytes: requests[0].checked_add(requests[1]).context("draft workspace overflow")?,
            weights: Rc::new(device.own(|| Ok(Rc::new(vec![weight])))?) })
    }

    /// A separately retired, full-width draft stage. Keep the target loader's
    /// manifest checks and canonical decode reduction, with a draft ledger owner.
    #[allow(clippy::too_many_arguments)]
    pub fn load_fitq2_draft(
        device: Device<'a>,
        geometry: ExpertGeometry,
        view: &CheckpointView,
        package: &Path,
        stage: usize,
        plan: RoutedLayerStaging,
        workspace: RtxWorkspace,
        budget: usize,
    ) -> Result<Self> {
        Self::load_fitq2_tagged(device, Packages::One(geometry, package), view, RtxShard::Whole,
            vec![(V41Exl3Layer::Dspark(stage), plan)], workspace, budget,
            cuteafd_core::memory_layout::ArenaTag::drafter_weights("experts/rtx-draft"), None)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_fitq2_tagged(
        device: Device<'a>,
        packages: Packages<'_>,
        view: &CheckpointView,
        shard: RtxShard,
        plans: Vec<(V41Exl3Layer, RoutedLayerStaging)>,
        workspace: RtxWorkspace,
        budget: usize,
        tag: cuteafd_core::memory_layout::ArenaTag<cuteafd_core::memory_layout::arena_class::Immutable>,
        committed: Option<crate::shared::memory::weight_arena::ReadyArena<'a>>,
    ) -> Result<Self> {
        let RtxWorkspace { rows: max_rows, policy, requests } = workspace;
        check_activation_blocks(view, policy)?;
        let geometry = match packages {
            Packages::One(geometry, _) => {
                ensure!(
                    geometry == expert_geometry(),
                    "FITQ 2.0 routed geometry {} differs from native process geometry {}",
                    geometry.key(),
                    expert_geometry().key()
                );
                geometry
            }
            Packages::Checked(entries) => {
                ExpertPackage::check_process(entries, expert_geometry())?;
                lane_geometry(entries)?
            }
        };
        let (world, rank) = match shard {
            RtxShard::Whole => (1usize, 0u8),
            RtxShard::Tp2 { rank } => (2usize, rank),
        };
        ensure!(
            (rank as usize) < world,
            "invalid RTX FITQ 2.0 rank {rank} for world {world}"
        );
        let layers = extract_rtx_layer_ids(geometry, &plans, rank)?;
        let tile_order = plans[0].1.tile_order;
        let held = match packages {
            Packages::One(geometry, package) => LanePackage::only(geometry, package, layers.len()),
            Packages::Checked(entries) => {
                ExpertPackage::check_cover(entries, &layers)?;
                LanePackage::held(entries, &layers)
            }
        };

        let mut staged = Vec::with_capacity(plans.len());
        for (layer, plan) in plans {
            ensure!(
                !plan.spark,
                "{}: RTX FITQ 2.0 loader rejects spark=true staging plan",
                plan.layer_prefix
            );
            staging::verify_fitq2_layer_identity(layer, &plan, Some(view))?;
            staging::verify_fitq2_ep_expert_block(&plan, 0, 1, geometry.experts as usize)?;
            ensure!(
                plan.world == world && plan.rank == rank as usize,
                "{}: FITQ 2.0 plan rank {}/{} differs from requested RTX shard {rank}/{world}",
                plan.layer_prefix,
                plan.rank,
                plan.world
            );
            ensure!(
                plan.tile_order == tile_order,
                "{}: FITQ 2.0 plan tile order {:?} differs from rank tile order {:?}",
                plan.layer_prefix,
                plan.tile_order,
                tile_order
            );
            ensure!(
                plan.hidden == geometry.hidden as usize
                    && plan.experts == geometry.experts as usize
                    && plan.global_intermediate == geometry.intermediate as usize
                    && plan.gated == geometry.activation.is_gated(),
                "{}: FITQ 2.0 plan geometry/gatedness disagrees with {}",
                plan.layer_prefix,
                geometry.key()
            );
            let residency = staging::residency_for_fitq2_layer(layer, &plan)?;
            staged.push((plan, residency));
        }

        check_decode_only(&held, |member| &staged[member].0)?;
        let row_policy = Exl3RowPolicy::for_geometry(geometry);
        let actual = packages_workspace_requests(
            &held
                .iter()
                .map(|package| (package.geometry, package.package.as_path(), package.exports))
                .collect::<Vec<_>>(),
            world,
            max_rows,
            policy,
            tile_order,
        )?;
        ensure!(actual == requests, "FITQ RTX package workspace changed after admission");
        let workspace_bytes = requests[0].checked_add(requests[1]).context("FITQ 2.0 RTX workspace overflow")?;
        for package in &held {
            ensure!(package.members.iter().all(|&member| staged[member].0.is_ragged() == package.exports.ragged),
                "FITQ 2.0 RTX rank {rank} staged storage differs from bound package");
            let residencies: Vec<&_> = package.members.iter().map(|&member| &staged[member].1).collect();
            for capacity in policy.package_capacities(row_policy, max_rows, package.exports.decode_only)? {
                Exl3Execution::validate_planned_residencies(
                    &package.package.join(policy.export_for(capacity, package.exports.ragged)),
                    &residencies,
                    package.geometry,
                )?;
            }
        }
        let weights = device.own(|| {
            Ok(Rc::new(staging::load_fitq2_layers(
                device,
                view,
                "fitq2",
                tag,
                staged,
                workspace_bytes,
                budget,
                committed,
            )?))
        })?;
        Ok(Self {
            device,
            rank,
            shard,
            layers,
            geometry,
            row_policy,
            selection: selection(policy),
            packages: held,
            prefill: Exl3Prefill::from(policy.prefill),
            max_rows,
            workspace_bytes,
            weights: Rc::new(weights),
        })
    }
}

#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub mod fixture {
    use super::*;
    /// Build a single FITQ 2.0 slot export manifest (`v41_exl3.json`) matching
    /// SparkInfer `f59acd76fc8f` buffer sizes, aliasing, and slot ABI contracts
    /// down to the exact byte (for both SM120 RTX and SM121 Spark).
    #[allow(clippy::too_many_arguments)]
    pub fn slot_export_manifest(
        geometry: ExpertGeometry,
        routed_tp: usize,
        ep_groups: usize,
        class: cuteafd_loader_io::formats::fitq2::slots::SlotClass,
        kernel: cuteafd_loader_io::formats::fitq2::slots::SlotKernel,
        tile_order: ExpertTileOrder,
        compute: [u32; 2],
        output_dtype: &str,
        cap: u32,
    ) -> serde_json::Value {
        use cuteafd_loader_io::formats::fitq2::slots::{SLOT_ABI_VERSION, SLOT_COUNT};
        let spark = compute == [12, 1];
        let sms: u64 = if spark { 48 } else { 188 };
        let hidden = geometry.hidden as u64;
        let width = (geometry.intermediate as usize / routed_tp) as u64;
        let experts = cuteafd_core::tp_units::fitq_ep_compiled_experts(
            geometry.experts as usize,
            ep_groups,
        )
        .expect("valid EP group count") as u64;
        let topk = geometry.topk as u64;
        let gated = geometry.activation.is_gated();
        let activation = match geometry.activation() {
            cuteafd_core::FfnActivation::ClampedRelu2 { .. } => "clamped_relu2",
            _ => "silu",
        };
        let prefill = kernel.prefill();
        let a8_prefill = kernel == cuteafd_loader_io::formats::fitq2::slots::SlotKernel::A8Prefill;
        let a8_decode = kernel == cuteafd_loader_io::formats::fitq2::slots::SlotKernel::A8Decode;
        let block: u64 = if prefill { 64 } else { 8 };
        let rows = u64::from(cap);
        let routes = rows * topk;
        let max_packed = |numel: u64| -> u64 {
            let mx = numel + experts * (block - 1);
            if numel < experts {
                (numel * block).min(mx)
            } else {
                mx
            }
        };
        let route_slots_actual = max_packed(routes);
        let route_slots_meta = max_packed(rows.next_power_of_two() * topk);
        let route_blocks_meta = route_slots_meta.div_ceil(block);
        let out_bytes = rows * hidden * if output_dtype == "fp32" { 4 } else { 2 };
        let out_dtype_str = if output_dtype == "fp32" {
            "torch.float32"
        } else {
            "torch.bfloat16"
        };

        let mut buffers = serde_json::Map::new();
        let mut add = |name: &str, bytes: u64, dtype: &str, allocation: &str| {
            buffers.insert(
                name.into(),
                serde_json::json!({
                    "bytes": bytes,
                    "dtype": dtype,
                    "allocation": allocation,
                    "zero_on_create": name == "workspace",
                }),
            );
        };
        add("output", out_bytes, out_dtype_str, "output");
        add("packed_route_indices", route_slots_meta * 4, "torch.int32", "packed_route_indices");
        add("block_expert_ids", route_blocks_meta * 4, "torch.int32", "block_expert_ids");
        add("packed_route_count", 4, "torch.int32", "packed_route_count");
        add("expert_offsets", (experts + 1) * 4, "torch.int32", "expert_offsets");
        add("expert_counts", experts * 4, "torch.int32", "expert_counts");

        let mut ws_a8_record = None;
        if a8_prefill {
            let projs = if spark || !gated { 1 } else { 2 };
            let rot_bytes = rows * hidden * projs;
            let act_stride = (width + width / 16 + 15) & !15;
            let tile_fc2 = if hidden.is_multiple_of(256) { 256 } else { 128 };
            let fc2_n_tiles = hidden / tile_fc2;
            let (ring_slots, fc2_slice_halves) = if spark {
                let mut req_nt_grp = if width <= 256 { 1 } else { 2 }.min(fc2_n_tiles).max(1);
                while !fc2_n_tiles.is_multiple_of(req_nt_grp) {
                    req_nt_grp -= 1;
                }
                let fc2_n_slices = fc2_n_tiles / req_nt_grp;
                let halves = req_nt_grp * (tile_fc2 / 128);
                let req_ring = if req_nt_grp == 1 { 2 } else { 1 };
                (req_ring.min(fc2_n_slices).max(1), halves)
            } else {
                (1, hidden / 128)
            };
            let accum_bytes = ring_slots * rows * fc2_slice_halves * 128 * 4;
            let tok_exp_off = 1536 + ((accum_bytes + 255) & !255);
            let ws_words = ((tok_exp_off + ((rows * 4 + 255) & !255)) / 4).max(4 * sms + 256);
            add("rotation_gate", rot_bytes, "torch.float16", "rotation_gate");
            add("rotation_up", rot_bytes, "torch.float16", "rotation_gate");
            add("fc1", rot_bytes / 16, "torch.float16", "fc1");
            add("activated", routes * act_stride, "torch.float16", "activated");
            add("fc2", 16, "torch.float16", "fc2");
            add("fc1_scratch", 16, "torch.float32", "fc1_scratch");
            add("fc2_scratch", 16, "torch.float32", "fc2_scratch");
            add("workspace", ws_words * 4, "torch.int32", "workspace");
            ws_a8_record = Some(serde_json::json!({
                "abi_version": 315,
                "schedule": "fused",
                "accum_bits": 32,
                "workspace_words": ws_words,
                "tok_exp_off": tok_exp_off,
                "in_kernel_finalize": spark,
                "activated_stride_bytes": act_stride,
                "sum_input": if spark {
                    serde_json::json!({ "buffer": "fc2", "offset_bytes": 0 })
                } else {
                    serde_json::json!({ "buffer": "workspace", "offset_bytes": 1536 })
                },
                "zero_initialized": true,
                "exclusive_owner": true,
                "prefill_only": true,
                "prerotate": true,
                // An export records the one form of its FC1 rows: its own row per matrix, or on a Spark one row for
                // the gate and the up matrix. Ungated experts have one matrix and no shared row.
                "broadcast_suh": !(spark && gated),
                "shared_fc1_rotation": spark && gated
            }));
        } else {
            let rot_bytes = routes * hidden * 2;
            let in_tile_rot = if prefill {
                if spark {
                    true
                } else {
                    let prerot_pair = routes * hidden * if gated { 4 } else { 2 };
                    let q_long = rows >= 1024 && (hidden, width, topk) == (2048, 512, 8);
                    if q_long {
                        prerot_pair >= (128 << 20)
                    } else if (hidden, width, topk) == (4096, 2048, 8) {
                        false
                    } else {
                        prerot_pair > (128 << 20)
                    }
                }
            } else {
                false
            };
            let fc1_cols = (if gated { 2 } else { 1 }) * width;
            let gemm_scratch = |size_n: u64| -> u64 {
                let mut elems = (size_n * route_slots_actual).min(sms * 4 * block * 256);
                if block == 8 {
                    elems *= 2;
                }
                elems.max(1) * 4
            };
            add("rotation_gate", rot_bytes, "torch.float16", "rotation_gate");
            add(
                "rotation_up",
                rot_bytes,
                "torch.float16",
                if !gated || in_tile_rot {
                    "rotation_gate"
                } else {
                    "rotation_up"
                },
            );
            add("fc1", routes * fc1_cols * 2, "torch.float16", "fc1");
            add("activated", routes * width * 2, "torch.float16", "activated");
            add("fc2", rot_bytes, "torch.float16", "rotation_gate");
            add("fc1_scratch", gemm_scratch(fc1_cols), "torch.float32", "fc1_scratch");
            add("fc2_scratch", gemm_scratch(hidden), "torch.float32", "fc2_scratch");
            add("workspace", (sms * 4 + 2) * 4, "torch.int32", "workspace");
        }

        let mut core_ptrs: Vec<String> = vec![
            "rotation_input_ptr".into(),
            "rotation_gate".into(),
            "rotation_up".into(),
        ];
        for s in 0..SLOT_COUNT {
            for part in ["w13", "w2", "w13_scales", "w2_scales", "w13_global", "w2_global"] {
                core_ptrs.push(format!("t{s}_{part}_ptr"));
            }
        }
        core_ptrs.extend(
            [
                "fc1", "activated", "fc2", "packed_route_indices", "raw_topk_ids",
                "block_expert_ids", "packed_route_count", "descriptor_map_ptr",
                "global_to_combined_ptr", "topk_weights_ptr", "fc1_scratch", "fc2_scratch",
                "workspace", "intermediate_rotations_ptr", "gate_suh_ptr", "up_suh_ptr",
                "trellis_lut_ptr",
            ]
            .into_iter()
            .map(str::to_owned),
        );
        let mut core_scalars: Vec<String> = vec![
            "total_experts".into(),
            "active_m".into(),
            "grid_x".into(),
        ];
        for part in ["code", "gate_experts", "up_experts", "fc2_experts"] {
            for s in 0..SLOT_COUNT {
                core_scalars.push(format!("tier{s}_{part}"));
            }
        }
        core_scalars.push("route_num_experts".into());
        let sum_ptrs = vec![
            "fc2_ptr",
            "output_ptr",
            "topk_weights_ptr",
            "route_expert_ids_ptr",
            "expert_map_ptr",
            "svh_ptr",
        ];
        let mut sum_scalars = vec!["weight_num_experts", "route_num_experts", "active_m"];
        if a8_prefill {
            core_ptrs.push("down_svh_ptr".into());
            core_ptrs.push("output_ptr".into());
            core_scalars.push("accum_shift".into());
            sum_scalars.push("accum_shift");
        }
        let tile_n = if width.is_multiple_of(256) && hidden.is_multiple_of(256) {
            256
        } else {
            128
        };
        let mut fitq2_slots = serde_json::json!({
            "abi_version": SLOT_ABI_VERSION,
            "slot_count": SLOT_COUNT,
            "slot_class": class.name(),
            "menu": kernel.menu(class),
            "fitq_code_menu": kernel.menu_mask(class),
            "tile_order": match tile_order {
                ExpertTileOrder::InputMajor => "input_major",
                ExpertTileOrder::N64Major => "n64_major",
            },
            "path": kernel.path(),
        });
        if let Some(name) = kernel.kernel() {
            fitq2_slots["kernel"] = serde_json::json!(name);
        }
        let mut doc = serde_json::json!({
            "schema": "cuteafd.v41-exl3-aot.v1",
            "sparkinfer_revision": "test-rev",
            "compute": compute,
            "sms": sms,
            "capacity": cap,
            "decode_capacity": !prefill,
            "hidden": hidden,
            "intermediate": width,
            "experts": experts,
            "top_k": topk,
            "output_dtype": output_dtype,
            "activation": activation,
            "codebook": "fitq",
            "fitq_abi": 1,
            "fitq2_routed_layout": staging::routed_layout_name(tile_order),
            "native_info_version": cuteafd_ffi::SLOT_NATIVE_INFO_VERSION,
            "bits": class.menu(),
            "fitq2_slots": fitq2_slots,
            "swiglu_limit": geometry.swiglu_limit(),
            "direct": false,
            "route_slots": route_slots_meta,
            "route_blocks": route_blocks_meta,
            "tile": [64, tile_n, 64, tile_n],
            "blocks_per_sm": 1,
            "requires_route_preparation": true,
            "trellis_lut": { "file": "trellis_lut.bin", "bytes": 4096, "sha256": "00" },
            "objects": [
                {
                    "label": "v41_exl3_core",
                    "pointer_slots": core_ptrs,
                    "scalar_slots": core_scalars
                },
                {
                    "label": "v41_exl3_sum",
                    "pointer_slots": sum_ptrs,
                    "scalar_slots": sum_scalars
                }
            ],
            "buffers": buffers,
        });
        if prefill {
            doc["route_block"] = serde_json::json!(64);
            doc["warp_specialized"] = serde_json::json!(true);
            doc["ws_dynamic_tiles"] = serde_json::json!(true);
        } else if !a8_decode {
            doc["route_block"] = serde_json::json!(8);
        }
        if a8_prefill || a8_decode {
            doc["activations"] = serde_json::json!("a8");
        }
        if a8_decode {
            doc["a8_decode"] = serde_json::json!(true);
        }
        if let Some(contract) = ws_a8_record {
            doc["fitq_ws_a8"] = contract;
        }
        if experts > 512 {
            doc["descriptor_bits"] = serde_json::json!(10);
        }
        doc
    }

    /// Write the exports `programs` run for steps of up to `rows` rows into `root`, for one card or Spark of `world`.
    pub fn write_slot_programs(
        root: &Path,
        geometry: ExpertGeometry,
        world: usize,
        class: cuteafd_loader_io::formats::fitq2::slots::SlotClass,
        tile_order: ExpertTileOrder,
        programs: RoutedPrograms,
        spark: bool,
        rows: usize,
    ) -> Result<()> {
        let (compute, output) = if spark { ([12, 1], "bf16") } else { ([12, 0], "fp32") };
        for capacity in programs.capacities(Exl3RowPolicy::for_geometry(geometry), rows)? {
            let doc = slot_export_manifest(geometry, world, 1, class, programs.slot_kernel(capacity), tile_order,
                compute, output, capacity);
            let dir = root.join(programs.export(capacity));
            std::fs::create_dir_all(&dir)?;
            std::fs::write(dir.join("v41_exl3.json"), serde_json::to_vec(&doc)?)?;
        }
        Ok(())
    }

    /// Write the `-ragged` sibling of every export `programs` run for steps of up to `rows` rows.
    pub fn write_ragged_siblings(root: &Path, geometry: ExpertGeometry, programs: RoutedPrograms, rows: usize) -> Result<()> {
        for capacity in programs.capacities(Exl3RowPolicy::for_geometry(geometry), rows)? {
            let uniform = std::fs::read(root.join(programs.export_for(capacity, false)).join("v41_exl3.json"))?;
            let mut doc: serde_json::Value = serde_json::from_slice(&uniform)?;
            doc["ragged"] = true.into();
            if capacity <= Exl3Prefill::DECODE_ROWS {
                doc["tile"] = serde_json::json!([64, 128, 64, 128]);
            }
            doc["objects"][0]["pointer_slots"].as_array_mut().context("pointer_slots")?.push("ragged_map_ptr".into());
            let dir = root.join(programs.export_for(capacity, true));
            std::fs::create_dir_all(&dir)?;
            std::fs::write(dir.join("v41_exl3.json"), serde_json::to_vec(&doc)?)?;
        }
        Ok(())
    }

    /// Write a full FITQ 2.0 slot package (`m<c>`, optional `m<c>-c6`, optional `m<c>-a8`)
    /// using SparkInfer `f59acd76fc8f`-exact buffer sizes.
    #[allow(clippy::too_many_arguments)]
    pub fn write_rtx_slot_package(
        root: &Path,
        geometry: ExpertGeometry,
        tp: usize,
        class: cuteafd_loader_io::formats::fitq2::slots::SlotClass,
        tile_order: ExpertTileOrder,
        compute: [u32; 2],
        output_dtype: &str,
        capacities: &[u32],
        with_c6: bool,
        with_a8: bool,
    ) -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::slots::{C6_MAX_ROWS, SlotKernel};
        for &cap in capacities {
            let prefill = cap > Exl3Prefill::DECODE_ROWS;
            let main_kernel = if prefill {
                SlotKernel::A16Prefill
            } else {
                SlotKernel::A16Decode
            };
            let dir = root.join(format!("m{cap}"));
            std::fs::create_dir_all(&dir)?;
            let doc = slot_export_manifest(
                geometry, tp, 1, class, main_kernel, tile_order, compute, output_dtype, cap,
            );
            std::fs::write(dir.join("v41_exl3.json"), serde_json::to_vec_pretty(&doc)?)?;
            if with_c6 && SlotKernel::C6Decode.serves(class) && !prefill && cap <= C6_MAX_ROWS
                && geometry.activation.is_gated() && compute == [12, 0] {
                let c6_dir = root.join(format!("m{cap}-c6"));
                std::fs::create_dir_all(&c6_dir)?;
                let c6_doc = slot_export_manifest(
                    geometry, tp, 1, class, SlotKernel::C6Decode, tile_order, compute, output_dtype, cap,
                );
                std::fs::write(c6_dir.join("v41_exl3.json"), serde_json::to_vec_pretty(&c6_doc)?)?;
            }
            if with_a8 && prefill && geometry.activation.is_gated() {
                let a8_dir = root.join(format!("m{cap}-a8"));
                std::fs::create_dir_all(&a8_dir)?;
                let a8_doc = slot_export_manifest(
                    geometry, tp, 1, class, SlotKernel::A8Prefill, tile_order, compute, output_dtype, cap,
                );
                std::fs::write(a8_dir.join("v41_exl3.json"), serde_json::to_vec_pretty(&a8_doc)?)?;
            }
        }
        Ok(())
    }

    /// Add the INT8 decode programs (`m<c>-a8-decode`) to a rank's layout of the slot package of `class`.
    pub fn write_slot_a8_decode(
        root: &Path,
        geometry: ExpertGeometry,
        tp: usize,
        class: cuteafd_loader_io::formats::fitq2::slots::SlotClass,
        tile_order: ExpertTileOrder,
        spark: bool,
    ) -> Result<()> {
        write_slot_a8_decode_ep(root, geometry, tp, 1, class, tile_order, spark)
    }

    /// Add the INT8 decode programs (`m<c>-a8-decode`) for an `(routed_tp, ep_groups)` layout of `class`.
    pub fn write_slot_a8_decode_ep(
        root: &Path,
        geometry: ExpertGeometry,
        tp: usize,
        ep_groups: usize,
        class: cuteafd_loader_io::formats::fitq2::slots::SlotClass,
        tile_order: ExpertTileOrder,
        spark: bool,
    ) -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::slots::SlotKernel;
        let (compute, output) = if spark { ([12, 1], "bf16") } else { ([12, 0], "fp32") };
        for cap in cuteafd_loader_placement::plan::fitq_decode::ROUTED_CAPACITIES {
            let doc = slot_export_manifest(
                geometry, tp, ep_groups, class, SlotKernel::A8Decode, tile_order, compute, output, cap,
            );
            let dir = root.join(format!("m{cap}-a8-decode"));
            std::fs::create_dir_all(&dir)?;
            std::fs::write(dir.join("v41_exl3.json"), serde_json::to_vec_pretty(&doc)?)?;
        }
        Ok(())
    }

    /// Put a CPU module that computes nothing beside the record of each slot export in `directories`. The packages load as
    /// long as the returned handles live, and [`Fixture::take_exl3_launches`] tells what each module launched.
    ///
    /// [`Fixture::take_exl3_launches`]: cuteafd_ffi::native_library_lifetime_fixture::Fixture::take_exl3_launches
    pub fn install_cpu_slot_modules(
        directories: &[PathBuf],
        geometry: ExpertGeometry,
        world: usize,
        class: cuteafd_loader_io::formats::fitq2::slots::SlotClass,
        element_bytes: u32,
    ) -> Result<Vec<cuteafd_ffi::NativeLibrary>> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_io::formats::fitq2::slots::{SLOT_ABI_VERSION, SLOT_COUNT};
        use sha2::{Digest, Sha256};
        let lock: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"), "/../../../third_party/sparkinfer.lock.json")))?;
        directories.iter().map(|directory| {
            let manifest = directory.join("v41_exl3.json");
            let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest)?)?;
            let lut = [0u8; 4096];
            std::fs::write(directory.join("trellis_lut.bin"), lut)?;
            doc["trellis_lut"]["sha256"] = format!("{:x}", Sha256::digest(lut)).into();
            doc["sparkinfer_revision"] = lock["revision"].clone();
            let routes = directory.join("routes");
            std::fs::create_dir_all(&routes)?;
            std::fs::write(routes.join("v41_exl3_routes.json"), b"{}")?;
            doc["route_preparation"] = serde_json::json!({
                "manifest": "routes/v41_exl3_routes.json",
                "sha256": format!("{:x}", Sha256::digest(b"{}")),
            });
            std::fs::write(&manifest, serde_json::to_vec(&doc)?)?;
            let slots = |object: usize, kind: &str| doc["objects"][object][kind].as_array().map_or(0, |slots| slots.len() as u32);
            let module = Fixture::build_for_tests()?;
            let handle = module.load()?;
            module.configure_exl3(&handle, &[
                cuteafd_ffi::SLOT_NATIVE_INFO_VERSION,
                geometry.hidden,
                geometry.intermediate / world as u32,
                geometry.experts,
                doc["capacity"].as_u64().context("capacity")? as u32,
                geometry.topk,
                SLOT_COUNT as u32,
                slots(0, "pointer_slots"),
                slots(0, "scalar_slots"),
                slots(1, "pointer_slots"),
                slots(1, "scalar_slots"),
                class.id(),
                doc["fitq2_slots"]["fitq_code_menu"].as_u64().context("fitq_code_menu")? as u32,
                0, // InputMajor
                SLOT_ABI_VERSION,
                element_bytes,
            ])?;
            for link in [directory.join("libcuteafd_exl3.so"), routes.join("libv41_exl3_routes.so")] {
                if link.exists() { std::fs::remove_file(&link)?; }
                std::os::unix::fs::symlink(module.module_path(), link)?;
            }
            Ok(handle)
        }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_io::formats::fitq2::slots::{SlotClass, SlotKernel};

    use super::fixture::{slot_export_manifest, write_rtx_slot_package, write_slot_a8_decode, write_slot_programs};

    /// Under INT8 decode every launch up to 64 rows runs an `m<capacity>-a8-decode` export and every wider one a prefill
    /// export, never a 16-bit decode one; all three share one reduction, so a row's bits don't depend on the wave.
    #[test]
    fn int8_decode_replaces_the_decode_capacities_and_keeps_one_reduction() -> Result<()> {
        use crate::shared::experts::exl3::execution::Exl3ReductionPlan;
        let geom = ExpertGeometry::QWEN4_MOE;
        let order = ExpertTileOrder::InputMajor;
        let tmp = tempfile::tempdir()?;
        let ladder = Exl3RowPolicy::for_geometry(geom).capacities(1024)?;
        write_rtx_slot_package(tmp.path(), geom, 1, SlotClass::M, order, [12, 0], "fp32", &ladder, false, false)?;
        let int8 = RoutedPrograms { decode: Policy::Int8, ..Policy::Exact.into() };
        assert!(fitq2_rtx_workspace_requests(geom, tmp.path(), 1, 1024, int8, order).is_err(), "no INT8 programs yet");
        let write = |cap: u32, edit: &dyn Fn(&mut serde_json::Value)| -> Result<()> {
            let mut doc = slot_export_manifest(geom, 1, 1, SlotClass::M, SlotKernel::A8Decode, order, [12, 0], "fp32", cap);
            edit(&mut doc);
            let dir = tmp.path().join(format!("m{cap}-a8-decode"));
            std::fs::create_dir_all(&dir)?;
            Ok(std::fs::write(dir.join("v41_exl3.json"), serde_json::to_vec(&doc)?)?)
        };
        for cap in [1, 16, 64] { write(cap, &|_| ())?; }
        let requests = |rows, programs: RoutedPrograms| fitq2_rtx_workspace_requests(geom, tmp.path(), 1, rows, programs, order);
        let (narrow, wide) = (requests(1024, int8)?, requests(1024, Policy::Exact.into())?);
        assert!(narrow[1] == wide[1] && narrow[0] <= wide[0], "{narrow:?} against {wide:?}");
        assert!(requests(64, int8)?[0] < requests(64, Policy::Exact.into())?[0], "m64 against the ladder's m80");
        // An executor of 65 to 128 rows binds m256: that program's scratch, and the replies of its own rows.
        for rows in [65, 100, 128] {
            let [scratch, output] = requests(rows, int8)?;
            assert_eq!(scratch, requests(256, int8)?[0], "{rows} rows");
            assert_eq!(output, requests(rows, Policy::Exact.into())?[1], "{rows} rows");
        }
        let capacities = int8.capacities(Exl3RowPolicy::for_geometry(geom), 1024)?;
        assert_eq!(capacities, [1, 16, 64, 256, 1024]);
        let plan = Exl3ReductionPlan::new(&capacities.iter().map(|&c| tmp.path().join(int8.export(c))).collect::<Vec<_>>())?;
        for (rows, capacity) in [(1, 1), (2, 16), (16, 16), (17, 64), (64, 64), (65, 256), (128, 256), (257, 1024)] {
            let index = RtxSelectionPolicy::Int8Decode.execution_index(rows, rows, capacities.iter().map(|&c| c as usize),
                || plan.execution_index(rows, rows, capacities.iter().map(|&c| c as usize)))?;
            assert_eq!(capacities[index], capacity, "{rows} rows");
        }
        for (key, value) in [("a8_decode", serde_json::json!(false)), ("activations", "a16".into()), ("fitq_abi", 2.into()),
            ("route_block", 64.into()), ("objects", serde_json::json!([{"label": "v41_exl3_core"}]))] {
            write(16, &|doc| doc[key] = value.clone())?;
            assert!(requests(1024, int8).is_err(), "{key}");
        }
        Ok(())
    }

    /// GLM 5.3 Flash (`GlmFlashK64`) and NemoChonk Nano/Flash (`NemoChonk`) INT8 decode replace
    /// the 16-bit decode ladder with `m{1,16,64}-a8-decode`: `ExpertReductionPlan::execution_index`
    /// selects decode steps up to 64 by live rows (so 2..=16 rows run `m16-a8-decode`), while
    /// `RoutedPrograms::required_capacity` keeps capacity-lookup callers (`group_rows`) consistent
    /// with the INT8 decode ladder where `m80` is absent.
    #[test]
    fn int8_decode_covers_glmf_and_nemochonk_geometries_and_glmf_m16_dispatch() -> Result<()> {
        use crate::shared::experts::exl3::execution::Exl3ReductionPlan;
        let order = ExpertTileOrder::InputMajor;
        let int8 = RoutedPrograms { decode: Policy::Int8, ..Policy::Exact.into() };
        for (geom, tp) in [
            (ExpertGeometry::GLM5_FLASH, 1),
            (ExpertGeometry::GLM5_FLASH, 2),
            (ExpertGeometry::NEMOCHONK_NANO, 1),
            (ExpertGeometry::NEMOCHONK_NANO, 2),
            (ExpertGeometry::NEMOCHONK_FLASH, 1),
            (ExpertGeometry::NEMOCHONK_FLASH, 2),
        ] {
            let tmp = tempfile::tempdir()?;
            write_rtx_slot_package(tmp.path(), geom, tp, SlotClass::M, order, [12, 0], "fp32",
                &Exl3RowPolicy::for_geometry(geom).capacities(1024)?, false, false)?;
            assert!(fitq2_rtx_workspace_requests(geom, tmp.path(), tp, 1024, int8, order).is_err());
            write_slot_a8_decode(tmp.path(), geom, tp, SlotClass::M, order, false)?;
            let exact_64 = fitq2_rtx_workspace_requests(geom, tmp.path(), tp, 64, Policy::Exact, order)?;
            let int8_64 = fitq2_rtx_workspace_requests(geom, tmp.path(), tp, 64, int8, order)?;
            assert_eq!(int8_64[1], exact_64[1]);
            assert!(int8_64[0] < exact_64[0], "{geom:?} tp{tp}: m64 < m80");

            let exact_1024 = fitq2_rtx_workspace_requests(geom, tmp.path(), tp, 1024, Policy::Exact, order)?;
            let int8_1024 = fitq2_rtx_workspace_requests(geom, tmp.path(), tp, 1024, int8, order)?;
            assert_eq!(int8_1024[1], exact_1024[1]);
            assert!(int8_1024[0] <= exact_1024[0], "{geom:?} tp{tp}: a8 decode <= a16 decode");

            let ladder = Exl3RowPolicy::for_geometry(geom);
            let capacities = int8.capacities(ladder, 1024)?;
            assert_eq!(capacities, [1, 16, 64, 256, 1024], "{geom:?}");
            let plan = Exl3ReductionPlan::new(
                &capacities.iter().map(|&c| tmp.path().join(int8.export(c))).collect::<Vec<_>>(),
            )?;
            for (rows, expected_cap) in [(1, 1), (2, 16), (8, 16), (16, 16), (17, 64), (64, 64), (65, 256), (257, 1024)] {
                let required = int8.required_capacity(ladder, rows);
                assert_eq!(required, rows, "{geom:?} rows={rows}");
                let index = RtxSelectionPolicy::Int8Decode.execution_index(
                    rows,
                    required,
                    capacities.iter().map(|&c| c as usize),
                    || plan.execution_index(rows, required, capacities.iter().map(|&c| c as usize)),
                )?;
                assert_eq!(capacities[index], expected_cap, "{geom:?} tp{tp} rows={rows}");
            }
        }
        Ok(())
    }

    /// A step runs the programs of its phase. Only where decode is INT8 and prefill is not does the phase change what
    /// the row count picks: short prefill steps then stay at 16 bits.
    #[test]
    fn a_familys_prefill_steps_run_at_the_precision_of_its_prefill() -> Result<()> {
        use super::super::launch_index;
        use cuteafd_ffi::expert_usage::UsagePhase;
        for (launch, geom, prefill, decode) in [
            ("GLM-5.4", ExpertGeometry::GLM5, Policy::Int8, Policy::Int8),
            ("Hy4-flash", ExpertGeometry::HY4_FLASH, Policy::Int8, Policy::Int8),
            ("Hy4-flash without INT8 prefill", ExpertGeometry::HY4_FLASH, Policy::Exact, Policy::Int8),
            ("NemoChonk", ExpertGeometry::NEMOCHONK_NANO, Policy::Exact, Policy::Exact),
            ("NemoChonk, EXL3_DECODE=int8", ExpertGeometry::NEMOCHONK_NANO, Policy::Exact, Policy::Int8),
            ("GLM Flash", ExpertGeometry::GLM5_FLASH, Policy::Int8, Policy::Exact),
            ("GLM Flash, EXL3_DECODE=int8", ExpertGeometry::GLM5_FLASH, Policy::Int8, Policy::Int8),
        ] {
            let tmp = tempfile::tempdir()?;
            let programs = RoutedPrograms { prefill, decode, c6_decode: false };
            write_slot_programs(tmp.path(), geom, 1, SlotClass::M, ExpertTileOrder::InputMajor, programs, false, 1024)?;
            let ladder = Exl3RowPolicy::for_geometry(geom);
            let capacities = programs.capacities(ladder, 1024)?;
            let plan = Exl3ReductionPlan::new(&capacities.iter().map(|&c| tmp.path().join(programs.export(c))).collect::<Vec<_>>())?;
            let export = |phase, rows| launch_index(capacities.iter().map(|&c| c as usize), Some(&plan), selection(programs),
                Exl3Prefill::from(prefill), ladder, phase, rows).map(|index| programs.export(capacities[index]));
            let wide = |capacity| format!("m{capacity}{}", if prefill == Policy::Int8 { "-a8" } else { "" });
            for rows in 1..=1024 {
                let by_rows = match (decode, rows) {
                    (Policy::Int8, 1) => "m1-a8-decode".into(),
                    (Policy::Int8, 2..=16) => "m16-a8-decode".into(),
                    (Policy::Int8, 17..=64) => "m64-a8-decode".into(),
                    (Policy::Exact, 1) => "m1".into(),
                    (Policy::Exact, 2..=16) if ladder == Exl3RowPolicy::Nearest => "m16".into(),
                    (Policy::Exact, 2..=80) => "m80".into(),
                    (Policy::Exact, 81..=128) => "m128".into(),
                    (_, ..=256) => wide(256),
                    _ => wide(1024),
                };
                let short = decode == Policy::Int8 && prefill == Policy::Exact && rows <= 64;
                assert_eq!(export(UsagePhase::Prefill, rows)?, if short { "m256".into() } else { by_rows.clone() }, "{launch}: {rows} rows");
                assert_eq!(export(UsagePhase::Decode, rows)?, by_rows, "{launch}: {rows} rows");
            }
        }
        Ok(())
    }

    #[test]
    fn v41_tp1_and_tp2_short_prefill_uses_one_launch_and_decode_stripes() -> Result<()> {
        use super::super::launch_index;
        use cuteafd_ffi::expert_usage::UsagePhase;
        let geometry = ExpertGeometry::DEEPSEEK_V41;
        let ladder = Exl3RowPolicy::for_geometry(geometry);
        for tp in [1, 2] {
            for prefill in [Policy::Exact, Policy::Int8] {
                let programs = RoutedPrograms { prefill, decode: Policy::Int8, c6_decode: false };
                let tmp = tempfile::tempdir()?;
                write_slot_programs(tmp.path(), geometry, tp, SlotClass::M, ExpertTileOrder::InputMajor, programs, false, 256)?;
                let caps = programs.capacities(ladder, 256)?;
                let dirs = caps.iter().map(|&cap| tmp.path().join(programs.export(cap))).collect::<Vec<_>>();
                let plan = Exl3ReductionPlan::new(&dirs)?;
                let exports = |phase, rows| programs.launches(phase == UsagePhase::Prefill, rows).map(|launch| {
                    launch_index(caps.iter().map(|&cap| cap as usize), Some(&plan), selection(programs),
                        Exl3Prefill::from(prefill), ladder, phase, launch.len()).map(|index| programs.export(caps[index]))
                }).collect::<Result<Vec<_>>>();
                let (one, tail) = if prefill == Policy::Exact { ("m256", "m256") } else { ("m1-a8-decode", "m256-a8") };
                assert_eq!(exports(UsagePhase::Prefill, 1)?, [one], "TP{tp}");
                assert_eq!(exports(UsagePhase::Prefill, 65)?, [tail], "TP{tp}");
                assert_eq!(exports(UsagePhase::Decode, 1)?, ["m1-a8-decode"], "TP{tp}");
                assert_eq!(exports(UsagePhase::Decode, 65)?, ["m64-a8-decode", "m1-a8-decode"], "TP{tp}");
            }
        }
        Ok(())
    }

    #[test]
    fn fitq2_rtx_workspace_validates_qwen4_nemochonk_glmf_and_rejects_mismatches() -> Result<()> {
        // The exports of a gated geometry's package may include the INT8 prefill ones.
        for (geom, tp, class, order, with_a8) in [
            (ExpertGeometry::QWEN4_MOE, 1, SlotClass::X, ExpertTileOrder::InputMajor, false),
            (ExpertGeometry::QWEN4_MOE, 2, SlotClass::X, ExpertTileOrder::N64Major, false),
            (ExpertGeometry::GLM5_FLASH, 2, SlotClass::M, ExpertTileOrder::InputMajor, true),
            (ExpertGeometry::NEMOCHONK_FLASH, 2, SlotClass::M, ExpertTileOrder::InputMajor, false),
            (ExpertGeometry::NEMOCHONK_NANO, 1, SlotClass::M, ExpertTileOrder::N64Major, false),
        ] {
            let tmp = tempfile::tempdir()?;
            write_rtx_slot_package(tmp.path(), geom, tp, class, order, [12, 0], "fp32",
                &Exl3RowPolicy::for_geometry(geom).capacities(1024)?, false, with_a8)?;
            let exact = fitq2_rtx_workspace_bytes(geom, tmp.path(), tp, 1024, Policy::Exact, order)?;
            assert!(exact > 0);
            if with_a8 {
                let a8 = fitq2_rtx_workspace_bytes(geom, tmp.path(), tp, 1024, Policy::Int8, order)?;
                assert!(a8 > 0);
                // Decode-only capacity (<= 128) selects identical A16 exports under both policies.
                assert_eq!(
                    fitq2_rtx_workspace_bytes(geom, tmp.path(), tp, 128, Policy::Exact, order)?,
                    fitq2_rtx_workspace_bytes(geom, tmp.path(), tp, 128, Policy::Int8, order)?
                );
            }
            // Wrong TP or wrong tile order fails closed.
            assert!(fitq2_rtx_workspace_bytes(geom, tmp.path(), 3 - tp, 1024, Policy::Exact, order).is_err());
            let other = match order {
                ExpertTileOrder::InputMajor => ExpertTileOrder::N64Major,
                ExpertTileOrder::N64Major => ExpertTileOrder::InputMajor,
            };
            assert!(fitq2_rtx_workspace_bytes(geom, tmp.path(), tp, 1024, Policy::Exact, other).is_err());
        }

        // SM121 BF16 Spark package must be rejected by RTX coordinator workspace planner.
        let spark_tmp = tempfile::tempdir()?;
        write_rtx_slot_package(
            spark_tmp.path(),
            ExpertGeometry::QWEN4_MOE,
            2,
            SlotClass::X,
            ExpertTileOrder::InputMajor,
            [12, 1],
            "bf16",
            &Exl3RowPolicy::for_geometry(ExpertGeometry::QWEN4_MOE).capacities(1024)?,
            false,
            false,
        )?;
        assert!(
            fitq2_rtx_workspace_bytes(
                ExpertGeometry::QWEN4_MOE,
                spark_tmp.path(),
                2,
                1024,
                Policy::Exact,
                ExpertTileOrder::InputMajor,
            )
            .is_err()
        );
        Ok(())
    }

    /// Exact SparkInfer `f59acd76fc8f` scratch & sentinel byte verification for GLM Flash
    /// FITQ 2.0 slot packages on SM120 (`rtx-tp1` width=2048, `rtx-tp2` width=1024),
    /// including the `#1053(e)` +70.55..+70.56 MiB WS A16 prefill scratch delta over
    /// cooperative A16, `rtx-tp2` in-tile rotation above 1024, C6 vs generic decode
    /// selection, and fail-closed checks on missing/mismatched slot exports.
    #[test]
    fn glmf_fitq2_slot_workspace_exact_sparkinfer_bytes_and_fail_closed() -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::slots::SLOT_SENTINEL_BYTES;
        use cuteafd_loader_placement::serving_capacity::{Exl3Epilogue, Exl3WorkspaceLayout};

        let geom = ExpertGeometry::GLM5_FLASH;
        let order = ExpertTileOrder::InputMajor;
        let caps = [1, 80, 128, 256, 1024, 2048, 2752, 4096];

        // 1. Verify exact SparkInfer f59acd76fc8f single-capacity WS A16 vs paired cooperative A16
        //    scratch delta (+70.55..+70.56 MiB on SM120 rtx-tp1; in-tile savings on rtx-tp2 >= 2048).
        let coop_scratch_bytes = |width: u64, cap: u64| -> u64 {
            let (h, e, topk, sms, block) = (4096u64, 288u64, 8u64, 188u64, 8u64);
            let routes = cap * topk;
            let max_packed = |n: u64| {
                let mx = n + e * (block - 1);
                if n < e { (n * block).min(mx) } else { mx }
            };
            let slots_actual = max_packed(routes);
            let slots_meta = max_packed(cap.next_power_of_two() * topk);
            let blocks_meta = slots_meta.div_ceil(block);
            let gemm = |cols: u64| (cols * slots_actual).min(sms * 4 * block * 256) * 8;
            let rot = routes * h * 2;
            rot * 2
                + routes * (2 * width) * 2
                + routes * width * 2
                + slots_meta * 4
                + blocks_meta * 4
                + 4
                + (e + 1) * 4
                + e * 4
                + gemm(2 * width)
                + gemm(h)
                + (sms * 4 + 2) * 4
        };
        for (tp, width, expected_deltas) in [
            (
                1usize,
                2048u64,
                &[
                    (256u32, 73_988_352i64),  // +70.56 MiB (+35.25 MiB fc1 + 35.25 MiB fc2 + route meta)
                    (1024, 73_985_664),        // +70.56 MiB
                    (2048, 73_982_080),        // +70.55 MiB
                    (2752, 73_974_912),        // +70.55 MiB (route packer buckets 2752 -> 4096)
                    (4096, 73_974_912),        // +70.55 MiB
                ][..],
            ),
            (
                2usize,
                1024u64,
                &[
                    (256u32, 73_988_352i64),   // +70.56 MiB (prerotate=True)
                    (1024, 73_985_664),        // +70.56 MiB (prerotate=True)
                    (2048, -60_235_648),       // -57.45 MiB (in_tile=True drops 128 MiB rotation_up)
                    (2752, -106_380_160),      // -101.45 MiB (in_tile=True drops 172 MiB rotation_up)
                    (4096, -194_460_544),      // -185.45 MiB (in_tile=True drops 256 MiB rotation_up)
                ][..],
            ),
        ] {
            for &(cap, expected_delta) in expected_deltas {
                let doc = fixture::slot_export_manifest(
                    geom, tp, 1, SlotClass::M, SlotKernel::A16Prefill, order, [12, 0], "fp32", cap,
                );
                let slot_buffers = doc["buffers"].as_object().unwrap();
                let slot_scratch: u64 = slot_buffers
                    .iter()
                    .filter(|(k, v)| k.as_str() != "output" && v["allocation"].as_str() == Some(k.as_str()))
                    .map(|(_, v)| v["bytes"].as_u64().unwrap())
                    .sum();
                let delta = slot_scratch as i64 - coop_scratch_bytes(width, u64::from(cap)) as i64;
                assert_eq!(delta, expected_delta, "SM120 TP{tp} m{cap} WS A16 vs coop scratch delta");
                // Exl3WorkspaceLayout charges exact slot buffers + 4096 B LUT + 64 B slot_sentinel.
                let layout = Exl3WorkspaceLayout::from_manifests(&[doc], false, Exl3Epilogue::Sum)?;
                assert!(
                    layout.owners.iter().any(|o| o.name == format!("capacity.{cap}.slot_sentinel")
                        && o.bytes == SLOT_SENTINEL_BYTES as u64),
                    "missing slot_sentinel owner for m{cap}"
                );
                // Minimum floor 16 B turns packed_route_count (4 B) into 16 B (+12 B); Sum epilogue also owns FP32 output.
                let output_bytes = u64::from(cap) * 4096 * 4;
                assert_eq!(
                    layout.bytes()?,
                    slot_scratch + output_bytes + 12 + 4096 + SLOT_SENTINEL_BYTES as u64
                );
            }
        }

        // 2. End-to-end workspace requests across TP1/TP2, C6 vs generic, Exact vs Int8, plus fail-closed checks.
        for tp in [1usize, 2] {
            let tmp = tempfile::tempdir()?;
            fixture::write_rtx_slot_package(
                tmp.path(), geom, tp, SlotClass::M, order, [12, 0], "fp32", &caps, true, true,
            )?;
            for c6_decode in [false, true] {
                for prefill in [Policy::Exact, Policy::Int8] {
                    let programs = RoutedPrograms { prefill, decode: Policy::Exact, c6_decode };
                    for rows in [128usize, 1024, 4096] {
                        let [scratch, output] =
                            fitq2_rtx_workspace_requests(geom, tmp.path(), tp, rows, programs, order)?;
                        assert_eq!(output, rows * 4096 * 4);
                        let selected = programs.capacities(Exl3RowPolicy::for_geometry(geom), rows)?;
                        let manifests: Vec<serde_json::Value> = selected
                            .iter()
                            .map(|&c| {
                                let p = tmp.path().join(programs.export(c)).join("v41_exl3.json");
                                serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
                            })
                            .collect();
                        let expected_layout = Exl3WorkspaceLayout::from_manifests_with_align(
                            &manifests,
                            true,
                            Exl3Epilogue::Sum,
                            Exl3WorkspaceAlign::for_rtx_geometry(geom),
                        )?;
                        assert_eq!(scratch as u64, expected_layout.bytes()?);
                        assert_eq!(
                            expected_layout
                                .owners
                                .iter()
                                .filter(|o| o.name.ends_with(".slot_sentinel"))
                                .count(),
                            selected.len()
                        );
                    }
                }
            }
            // Fail closed when C6 decode is required but m80-c6 is absent.
            let c6_only = RoutedPrograms { prefill: Policy::Exact, decode: Policy::Exact, c6_decode: true };
            std::fs::remove_dir_all(tmp.path().join("m80-c6"))?;
            assert!(fitq2_rtx_workspace_requests(geom, tmp.path(), tp, 1024, c6_only, order).is_err());
            // Fail closed when m80-c6 holds the generic kernel instead of c6.
            std::fs::create_dir_all(tmp.path().join("m80-c6"))?;
            let wrong_kernel = fixture::slot_export_manifest(
                geom, tp, 1, SlotClass::M, SlotKernel::A16Decode, order, [12, 0], "fp32", 80,
            );
            std::fs::write(
                tmp.path().join("m80-c6/v41_exl3.json"),
                serde_json::to_vec(&wrong_kernel)?,
            )?;
            assert!(fitq2_rtx_workspace_requests(geom, tmp.path(), tp, 1024, c6_only, order).is_err());
            // Fail closed when A8 prefill is requested but m256-a8 is absent.
            std::fs::remove_dir_all(tmp.path().join("m256-a8"))?;
            let a8 = RoutedPrograms { prefill: Policy::Int8, decode: Policy::Exact, c6_decode: false };
            assert!(fitq2_rtx_workspace_requests(geom, tmp.path(), tp, 1024, a8, order).is_err());
        }
        Ok(())
    }

    #[test]
    fn extract_rtx_layer_ids_handles_backbone_mtp_and_rejects_mixed() -> Result<()> {
        const CHILD: &str = "CUTEAFD_FITQ2_RTX_STAGE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args([
                    "--exact",
                    "shared::experts::rtx::exl3::fitq2::tests::extract_rtx_layer_ids_handles_backbone_mtp_and_rejects_mixed",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .output()?;
            ensure!(
                output.status.success(),
                "extract_rtx_layer_ids child failed: status={}\nstdout:\n{}\nstderr:\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return Ok(());
        }

        use cuteafd_loader_io::formats::fitq2::fixture::{FixtureLinearSpec, generate_custom_checkpoint};
        use cuteafd_loader_placement::formats::fitq2::plan_routed_layer_staging;
        use cuteafd_loader_placement::plan::checkpoint::CoreView;

        let nemo = ExpertGeometry::NEMOCHONK_NANO;
        cuteafd_core::set_expert_geometry(nemo).map_err(|_| anyhow::anyhow!("geometry set"))?;

        let dir = tempfile::tempdir()?;
        let signs = [
            ("L0.in", 128usize, 0i64, 0usize),
            ("L0.d", 128, 0, 0),
            ("M0.in", 128, 1, 0),
            ("M0.d", 128, 1, 0),
            ("M1.in", 128, 2, 0),
            ("M1.d", 128, 2, 0),
            ("M2.in", 128, 3, 0),
            ("M2.d", 128, 3, 0),
        ];
        let linears = vec![
            FixtureLinearSpec {
                record_name: "layers.0.experts.0.up_proj.weight".into(),
                layer: 0,
                role: "up".into(),
                shape: [128, 128],
                code: "fq2p5".into(),
                sign_in: "L0.in".into(),
                shard: 0,
            },
            FixtureLinearSpec {
                record_name: "layers.0.experts.0.down_proj.weight".into(),
                layer: 0,
                role: "down".into(),
                shape: [128, 128],
                code: "fq2p5".into(),
                sign_in: "L0.d".into(),
                shard: 0,
            },
            FixtureLinearSpec {
                record_name: "mtp_layers.0.experts.0.w1.weight".into(),
                layer: 1,
                role: "w1".into(),
                shape: [128, 128],
                code: "fq2p5".into(),
                sign_in: "M0.in".into(),
                shard: 0,
            },
            FixtureLinearSpec {
                record_name: "mtp_layers.0.experts.0.w2.weight".into(),
                layer: 1,
                role: "w2".into(),
                shape: [128, 128],
                code: "fq2p5".into(),
                sign_in: "M0.d".into(),
                shard: 0,
            },
            FixtureLinearSpec {
                record_name: "mtp_layers.1.experts.0.w1.weight".into(),
                layer: 2,
                role: "w1".into(),
                shape: [128, 128],
                code: "fq2p5".into(),
                sign_in: "M1.in".into(),
                shard: 0,
            },
            FixtureLinearSpec {
                record_name: "mtp_layers.1.experts.0.w2.weight".into(),
                layer: 2,
                role: "w2".into(),
                shape: [128, 128],
                code: "fq2p5".into(),
                sign_in: "M1.d".into(),
                shard: 0,
            },
            FixtureLinearSpec {
                record_name: "mtp_layers.2.experts.0.w1.weight".into(),
                layer: 3,
                role: "w1".into(),
                shape: [128, 128],
                code: "fq2p5".into(),
                sign_in: "M2.in".into(),
                shard: 0,
            },
            FixtureLinearSpec {
                record_name: "mtp_layers.2.experts.0.w2.weight".into(),
                layer: 3,
                role: "w2".into(),
                shape: [128, 128],
                code: "fq2p5".into(),
                sign_in: "M2.d".into(),
                shard: 0,
            },
        ];
        generate_custom_checkpoint(dir.path(), 1, 1, Some(Some(128)), &signs, &linears, &[]);
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let p_b0 = plan_routed_layer_staging(&view, "layers.0", 1, 0, false, false, ExpertTileOrder::InputMajor)?;
        let p_m0 = plan_routed_layer_staging(&view, "mtp_layers.0", 1, 0, false, false, ExpertTileOrder::InputMajor)?;
        let p_m1 = plan_routed_layer_staging(&view, "mtp_layers.1", 1, 0, false, false, ExpertTileOrder::InputMajor)?;
        let p_m2 = plan_routed_layer_staging(&view, "mtp_layers.2", 1, 0, false, false, ExpertTileOrder::InputMajor)?;

        // Backbone passes before stage inventory registration; unregistered Dspark(0) MUST fail closed!
        assert_eq!(
            extract_rtx_layer_ids(nemo, &[(V41Exl3Layer::Backbone(0), p_b0.clone())], 0)?,
            vec![0]
        );
        assert!(
            extract_rtx_layer_ids(nemo, &[(V41Exl3Layer::Dspark(0), p_m0.clone())], 0).is_err(),
            "unregistered Dspark stage must fail closed against rtx/native stage inventory"
        );

        // Register 2 MTP stages for nemochonk_nano -> stages 0 and 1 are admitted, stage 2 fails closed!
        crate::shared::experts::rtx::native::register_stage_inventory(&["nemochonk_nano"], 2)?;
        assert_eq!(
            extract_rtx_layer_ids(nemo, &[(V41Exl3Layer::Dspark(0), p_m0.clone())], 0)?,
            vec![nemo.layers as usize]
        );
        assert_eq!(
            extract_rtx_layer_ids(
                nemo,
                &[
                    (V41Exl3Layer::Dspark(0), p_m0.clone()),
                    (V41Exl3Layer::Dspark(1), p_m1.clone()),
                ],
                0,
            )?,
            vec![nemo.layers as usize, nemo.layers as usize + 1]
        );
        assert!(
            extract_rtx_layer_ids(nemo, &[(V41Exl3Layer::Dspark(2), p_m2)], 0).is_err(),
            "Dspark stage beyond registered stage inventory must fail closed"
        );
        // Non-ascending stages fail closed.
        assert!(
            extract_rtx_layer_ids(
                nemo,
                &[
                    (V41Exl3Layer::Dspark(1), p_m1),
                    (V41Exl3Layer::Dspark(0), p_m0.clone()),
                ],
                0,
            )
            .is_err()
        );
        // Mixing Backbone and Dspark in one arena fails closed.
        assert!(
            extract_rtx_layer_ids(
                nemo,
                &[
                    (V41Exl3Layer::Backbone(0), p_b0),
                    (V41Exl3Layer::Dspark(0), p_m0),
                ],
                0,
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn load_fitq2_and_glmf_delegation_mount_real_weights_via_cpu_lifetime_fixture() -> Result<()> {
        const CHILD: &str = "CUTEAFD_FITQ2_RTX_LOAD_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args([
                    "--exact",
                    "shared::experts::rtx::exl3::fitq2::tests::load_fitq2_and_glmf_delegation_mount_real_weights_via_cpu_lifetime_fixture",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .output()?;
            ensure!(
                output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
                "load_fitq2 child failed: status={}\nstdout:\n{}\nstderr:\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return Ok(());
        }

        use cuteafd_loader_placement::plan::checkpoint::CoreView;
        use std::io::Write;

        let geom = ExpertGeometry::GLM5_FLASH;
        cuteafd_core::set_expert_geometry(geom).map_err(|_| anyhow::anyhow!("geometry set"))?;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        fixture.strict_device_free(&library, true)?;
        let device = Device {
            library: &library,
            id: 0,
        };

        // Write a minimal 2-layer sparse GLM5_FLASH FITQ 2.0 snapshot (layers 1 & 2, fq2+fq3).
        let snap = tempfile::tempdir_in(fixture.directory())?;
        let hidden = geom.hidden as usize;
        let inter = geom.intermediate as usize;
        let experts = geom.experts as usize;
        let mut st_header = serde_json::Map::new();
        let mut weight_map = serde_json::Map::new();
        let mut manifest_tensors = serde_json::Map::new();
        let mut cursor = 0u64;
        let mut pad_idx = 0usize;
        let shard_name = "model.safetensors";
        let mut push_part = |key: String, dtype: &str, shape: Vec<usize>, align: bool| {
            let elem: u64 = if dtype == "U8" { 1 } else { 4 };
            let len = shape.iter().fold(elem, |acc, &d| acc * d as u64);
            if (align || len >= 256) && cursor % 256 != 0 {
                let pad = 256 - (cursor % 256);
                st_header.insert(
                    format!("__fitq_pad_{pad_idx}"),
                    serde_json::json!({ "dtype": "U8", "shape": [pad], "data_offsets": [cursor, cursor + pad] }),
                );
                pad_idx += 1;
                cursor += pad;
            }
            let start = cursor;
            cursor += len;
            st_header.insert(
                key.clone(),
                serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, cursor] }),
            );
            weight_map.insert(key, serde_json::json!(shard_name));
        };
        for layer in [1usize, 2usize] {
            let s_in_key = format!("l{layer}_s_in");
            let s_dn_key = format!("l{layer}_s_dn");
            let s_in_name = format!("L{layer}.in");
            let s_dn_name = format!("L{layer}.dn");
            push_part(s_in_key.clone(), "U32", vec![hidden / 32], false);
            manifest_tensors.insert(
                s_in_name.clone(),
                serde_json::json!({
                    "kind": "signs", "block": 128, "n": hidden, "shape": [hidden],
                    "layer": layer as i64, "role": "in_signs", "shard": 0, "parts": { "bits": s_in_key }
                }),
            );
            push_part(s_dn_key.clone(), "U32", vec![inter / 32], false);
            manifest_tensors.insert(
                s_dn_name.clone(),
                serde_json::json!({
                    "kind": "signs", "block": 128, "n": inter, "shape": [inter],
                    "layer": layer as i64, "role": "down_in_signs", "shard": 0, "parts": { "bits": s_dn_key }
                }),
            );
            for e in 0..experts {
                let (c, words, unit_bits) = if e % 2 == 0 {
                    ("fq2", 16usize, 0x3e004030u32)
                } else {
                    ("fq3", 24usize, 0x3e18a01cu32)
                };
                for (leaf, [n, k], sin) in [
                    ("gate_proj", [inter, hidden], s_in_name.as_str()),
                    ("up_proj", [inter, hidden], s_in_name.as_str()),
                    ("down_proj", [hidden, inter], s_dn_name.as_str()),
                ] {
                    let sk = format!("l{layer}_e{e}_{leaf}_s");
                    let rk = format!("l{layer}_e{e}_{leaf}_r");
                    let ok = format!("l{layer}_e{e}_{leaf}_o");
                    push_part(sk.clone(), "U32", vec![k / 16, n / 16, words], true);
                    push_part(rk.clone(), "F32", vec![n], true);
                    push_part(ok.clone(), "U32", vec![n / 32], false);
                    manifest_tensors.insert(
                        format!("model.layers.{layer}.mlp.experts.{e}.{leaf}.weight"),
                        serde_json::json!({
                            "kind": "packed", "code": c, "shape": [n, k], "layer": layer as i64, "role": leaf,
                            "shard": 0, "rot_in": 128, "rot_out": 128, "sign_in": sin,
                            "tile_order": "input_major", "effort": "default",
                            "unit": f32::from_bits(unit_bits) as f64,
                            "parts": { "streams": sk, "s_row": rk, "out_signs": ok }
                        }),
                    );
                }
            }
        }
        st_header.insert(
            "__metadata__".into(),
            serde_json::json!({
                "format": "fitq", "version": "2.0", "tile_order": "input_major",
                "manifest": "fitq_manifest.json"
            }),
        );
        let base_hdr = serde_json::to_vec(&st_header)?;
        let data_offset = ((8 + base_hdr.len() + 128) as u64).next_multiple_of(256);
        let total_bytes = (data_offset + cursor).next_multiple_of(16384);
        let final_pad = total_bytes - data_offset - cursor;
        if final_pad > 0 {
            st_header.insert(
                "__fitq_shard_pad".into(),
                serde_json::json!({ "dtype": "U8", "shape": [final_pad], "data_offsets": [cursor, cursor + final_pad] }),
            );
        }
        let mut hdr = serde_json::to_vec(&st_header)?;
        hdr.resize(data_offset as usize - 8, b' ');
        let mut f = std::fs::File::create(snap.path().join(shard_name))?;
        f.write_all(&(hdr.len() as u64).to_le_bytes())?;
        f.write_all(&hdr)?;
        f.set_len(total_bytes)?;
        std::fs::write(
            snap.path().join("fitq_manifest.json"),
            serde_json::to_vec(&serde_json::json!({
                "format": "FITQ", "version": 2, "tile_order": "input_major",
                "meta": {
                    "snapshot": "test-glmf", "partial": null, "trim": null,
                    "names": { "embedding": "e", "experts": "x", "head": "h", "layers": "l" },
                    "weights_sha256": "0".repeat(64),
                    "shards": [{ "file": shard_name, "bytes": total_bytes, "data_offset": data_offset }]
                },
                "tensors": manifest_tensors
            }))?,
        )?;
        std::fs::write(
            snap.path().join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({ "weight_map": weight_map }))?,
        )?;
        std::fs::write(
            snap.path().join("config.json"),
            serde_json::to_vec(&serde_json::json!({
                "num_hidden_layers": geom.layers,
                "quantization_config": {
                    "quant_method": "fitq", "version": "2.0",
                    "tile_order": "input_major", "manifest": "fitq_manifest.json"
                }
            }))?,
        )?;

        let pkg = tempfile::tempdir_in(fixture.directory())?;
        write_rtx_slot_package(
            pkg.path(),
            geom,
            2,
            SlotClass::M,
            ExpertTileOrder::InputMajor,
            [12, 0],
            "fp32",
            &Exl3RowPolicy::for_geometry(geom).capacities(1024)?,
            true,
            true,
        )?;
        let view = CheckpointView::select(snap.path(), CoreView::Original)?;
        // fq2 and fq3 have C6 bodies, so the checkpoint decodes with C6.
        let policy = RoutedPrograms { c6_decode: true, ..Policy::Exact.into() };
        // 0. BLOCKER 1 & IMPORTANT 3: spark=true plan AND swapped layer plans fail closed before any alloc.
        let allocs_before = fixture.events()?.matches('D').count();
        let workspace = |rows| -> Result<RtxWorkspace> {
            Ok(RtxWorkspace { rows, policy,
                requests: fitq2_rtx_workspace_requests(geom, pkg.path(), 2, rows, policy, ExpertTileOrder::InputMajor)? })
        };
        let spark_plan = cuteafd_loader_placement::formats::fitq2::plan_routed_layer_staging(
            &view,
            "model.layers.1.mlp",
            2,
            0,
            true,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        assert!(
            Exl3Tp2Weights::load_fitq2(
                device,
                geom,
                &view,
                pkg.path(),
                RtxShard::Tp2 { rank: 0 },
                vec![(V41Exl3Layer::Backbone(1), spark_plan)],
                workspace(128)?,
                2 << 30,
            )
            .is_err(),
            "Exl3Tp2Weights::load_fitq2 must reject spark=true plans fail-closed"
        );
        let p_l1 = cuteafd_loader_placement::formats::fitq2::plan_routed_layer_staging(
            &view,
            "model.layers.1.mlp",
            2,
            0,
            false,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        let p_l2 = cuteafd_loader_placement::formats::fitq2::plan_routed_layer_staging(
            &view,
            "model.layers.2.mlp",
            2,
            0,
            false,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        assert!(
            Exl3Tp2Weights::load_fitq2(
                device,
                geom,
                &view,
                pkg.path(),
                RtxShard::Tp2 { rank: 0 },
                vec![
                    (V41Exl3Layer::Backbone(1), p_l2),
                    (V41Exl3Layer::Backbone(2), p_l1),
                ],
                workspace(128)?,
                4 << 30,
            )
            .is_err(),
            "Exl3Tp2Weights::load_fitq2 must reject swapped layer plans fail-closed"
        );
        assert_eq!(fixture.events()?.matches('D').count(), allocs_before);

        // A16 staging is valid for these packages. Both mounts and preflight must
        // independently reject INT8 decode before even looking for its exports.
        let path = snap.path().join("fitq_manifest.json");
        let original = std::fs::read(&path)?;
        let mut manifest: serde_json::Value = serde_json::from_slice(&original)?;
        for block in [64.into(), serde_json::Value::Null] {
            manifest["meta"]["a8_block_size"] = block;
            std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
            let other = CheckpointView::select(snap.path(), CoreView::Original)?;
            let order = ExpertTileOrder::InputMajor;
            let plan = cuteafd_loader_placement::formats::fitq2::plan_routed_layer_staging(
                &other, "model.layers.1.mlp", 2, 0, false, false, order,
            )?;
            let exact = workspace(64)?;
            for policy in [RoutedPrograms { decode: Policy::Int8, ..exact.policy }, Policy::Int8.into()] {
                let requested = RtxWorkspace { policy, ..exact };
                let preflight = RtxRoutedPreflight::check(
                    &other, geom, [0, 2], 0, pkg.path().to_owned(), 64, policy, order, &[(1, plan.clone())], 2 << 30,
                );
                let mount = Exl3Tp2Weights::load_fitq2(
                    device, geom, &other, pkg.path(), RtxShard::Tp2 { rank: 0 },
                    vec![(V41Exl3Layer::Backbone(1), plan.clone())], requested, 2 << 30,
                );
                let glmf = Exl3Tp2Weights::load_glmf_fitq2(
                    device, &other, pkg.path(), RtxShard::Tp2 { rank: 0 }, vec![1], requested, 2 << 30,
                );
                for error in [preflight.err(), mount.err(), glmf.err()] {
                    let error = error.context("accepted incompatible activation blocks")?;
                    assert!(error.to_string().contains("a8_block_size=128"), "{policy:?}: {error:#}");
                }
            }
            assert_eq!(fixture.events()?.matches('D').count(), allocs_before);
        }
        std::fs::write(&path, original)?;

        // Matching totals cannot hide changed individual CUDA requests.
        let mut stale = workspace(128)?;
        stale.requests[0] += 256;
        stale.requests[1] -= 256;
        let err = Exl3Tp2Weights::load_glmf_fitq2(
            device, &view, pkg.path(), RtxShard::Tp2 { rank: 0 }, vec![1], stale, 2 << 30,
        ).err().context("accepted changed FITQ workspace")?;
        assert!(err.to_string().contains("workspace changed after admission"));
        assert_eq!(fixture.events()?.matches('D').count(), allocs_before);

        // Push must use the same geometry, exact workspace and matched TP2
        // layers, even before the first arena allocation.
        use crate::shared::experts::rtx::exl3::glmf_fitq2::RoutedDelivery;
        let delivery = |rank: u8, ws, budget| RoutedDelivery::prepare(
            &view, i32::from(rank), pkg.path(), RtxShard::Tp2 { rank }, &[1], ws, budget,
        );
        assert!(delivery(0, stale, 2 << 30).is_err());
        assert!(delivery(0, workspace(128)?, 1 << 30).is_err());
        let left = delivery(0, workspace(128)?, 2 << 30)?;
        let right = delivery(1, workspace(128)?, 2 << 30)?;
        assert!(left.set(0, 0).is_err());
        let a = left.set(2 << 30, 2 << 30)?;
        let b = right.set(2 << 30, 2 << 30)?;
        a.check_pair(&b)?;
        assert!(a.check_pair(&a).is_err());
        assert_eq!(fixture.events()?.matches('D').count(), allocs_before);

        // 1. Undersized budget fails closed inside `load_fitq2` admission BEFORE any CUDA alloc.
        let budget_err = Exl3Tp2Weights::load_glmf_fitq2(
            device,
            &view,
            pkg.path(),
            RtxShard::Tp2 { rank: 0 },
            vec![1],
            workspace(1024)?,
            1 << 30,
        )
        .err()
        .expect("1 GiB budget must reject 1.15 GiB GLM Flash TP2 layer before allocation")
        .to_string();
        assert!(budget_err.contains("resident"), "{budget_err}");
        assert_eq!(fixture.events()?.matches('D').count(), allocs_before);

        // 2. Full budget mounts GLM Flash TP2 cleanly through `load_glmf_fitq2 -> load_fitq2`.
        fixture.configure_memory(&library, 0, 2 << 30)?;
        let weights = Exl3Tp2Weights::load_glmf_fitq2(
            device,
            &view,
            pkg.path(),
            RtxShard::Tp2 { rank: 0 },
            vec![1],
            workspace(128)?,
            2 << 30,
        )?;
        assert_eq!(weights.layers(), &[1]);
        assert_eq!(weights.max_rows(), 128);
        assert_eq!(weights.prefill(), Exl3Prefill::A16);
        assert_eq!(fixture.events()?.matches('D').count() - allocs_before, 1);
        drop(weights);
        assert_eq!(fixture.device_free_mismatch(&library)?.0, 0);
        Ok(())
    }

    /// Two packages whose layers differ in their activation, on one rank: one arena, one scratch, and each layer runs
    /// the programs of its own package on its own weights. The modules compute nothing; they record what they launch.
    #[test]
    fn a_rank_runs_each_layer_on_the_programs_of_its_package() -> Result<()> {
        const CHILD: &str = "CUTEAFD_FITQ2_RTX_PACKAGES_CHILD";
        const RAN: &str = "each layer ran on the programs of its package";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "shared::experts::rtx::exl3::fitq2::tests::a_rank_runs_each_layer_on_the_programs_of_its_package",
                    "--nocapture"])
                .env(CHILD, "1").output()?;
            // A filter that matches no test also exits with 0.
            ensure!(output.status.success() && String::from_utf8_lossy(&output.stdout).contains(RAN),
                "child failed: status={}\nstdout:\n{}\nstderr:\n{}", output.status,
                String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
            return Ok(());
        }
        use super::fixture::{install_cpu_slot_modules, write_slot_programs};
        use crate::shared::experts::rtx::{ExpertInput, Routes, RtxExpertLayer};
        use crate::shared::memory::{device::{Allocation, Stream}, TEST};
        use cuteafd_ffi::{expert_usage::UsagePhase, native_library_lifetime_fixture::Fixture};
        use cuteafd_loader_glm54::families::glm54::{live, routed::{RoutedBank, RoutedRequest, PROGRAMS}, testing, Catalog};
        use cuteafd_loader_placement::plan::{checkpoint::CoreView, fitq_decode, fitq_prefill::Request};
        use std::collections::BTreeSet;

        // GLM-5.4's experts, and the same sizes with a clamp of 10: two activations, nothing else differs.
        let (plain, clamped) = (ExpertGeometry::GLM5, ExpertGeometry::HY4);
        cuteafd_core::set_expert_geometry(plain).map_err(|_| anyhow::anyhow!("geometry set"))?;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        fixture.configure_memory(&library, 0, 96 << 30)?;
        let device = Device { library: &library, id: 0 };
        let dir = tempfile::tempdir_in(fixture.directory())?;
        // Half of each layer, as the first of two cards holds it: the fixture keeps the weights in host memory.
        testing::write_live(dir.path(), &[], live::three_bits);
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let catalog = Catalog::open(&view)?;
        let routed = catalog.routed_programs(&view)?;
        let rows = 256;
        let bank = RoutedBank::open(&view, &catalog, &RoutedRequest { programs: &testing::write_programs(dir.path(), routed, &[2], &[]),
            cards: 2, sparks: 0, rows, decode_rows: 64, prefill: Request::Auto, decode: fitq_decode::Request::AUTO })?;
        let order = bank.tile_order;
        let capacities = PROGRAMS.capacities(Exl3RowPolicy::for_geometry(plain), rows)?;
        let install = |name: &str, geometry: ExpertGeometry| -> Result<(PathBuf, Vec<cuteafd_ffi::NativeLibrary>)> {
            let package = dir.path().join("packages").join(name);
            write_slot_programs(&package, geometry, 2, routed.class, order, PROGRAMS, false, rows)?;
            let directories: Vec<_> = capacities.iter().map(|&capacity| package.join(PROGRAMS.export(capacity))).collect();
            let modules = install_cpu_slot_modules(&directories, geometry, 2, routed.class, 4)?;
            Ok((package, modules))
        };
        let (plain_dir, plain_modules) = install("plain", plain)?;
        let (clamped_dir, clamped_modules) = install("clamped", clamped)?;
        let entry = |geometry, package: &Path, layers: &[usize]| ExpertPackage {
            geometry,
            package: package.to_owned(),
            layers: layers.to_vec(),
            ragged: false,
            decode_only: false,
        };
        // The deployment's packages: the clamp starts at layer 54.
        let entries = [entry(plain, &plain_dir, &(3..54).collect::<Vec<_>>()), entry(clamped, &clamped_dir, &(54..78).collect::<Vec<_>>())];
        let ids = [25usize, 26, 54];
        let layers = bank.card_layers(&view, 0, &ids)?;
        let check = |entries: &[ExpertPackage], layers: &[(usize, RoutedLayerStaging)]|
            RtxRoutedPreflight::check_packages(&view, entries, [0, 2], 0, rows, PROGRAMS, order, layers, usize::MAX);
        let single = |geometry, package: &Path| fitq2_rtx_workspace_requests(geometry, package, 2, rows, PROGRAMS, order);

        // One entry is the check and the sizes of one package, as before there were entries.
        let all = [entry(plain, &plain_dir, &ids)];
        let before = RtxRoutedPreflight::check(&view, plain, [0, 2], 0, plain_dir.clone(), rows, PROGRAMS, order, &layers, usize::MAX)?;
        assert_eq!(check(&all, &layers)?, before);
        assert_eq!(before.workspace.requests, single(plain, &plain_dir)?);
        assert_eq!(fitq2_rtx_packages_workspace_requests(&all, 2, rows, PROGRAMS, order)?, before.workspace.requests);
        // A rank with layers of one package binds that package only, whatever the deployment has.
        assert_eq!(check(&entries, &layers[..2])?.workspace, before.workspace);

        // Both: the scratch once at its widest, the private storage of each package, one output.
        let manifests = |package: &Path| -> Result<Vec<serde_json::Value>> {
            capacities.iter().map(|&capacity| Ok(serde_json::from_slice(&std::fs::read(
                package.join(PROGRAMS.export(capacity)).join("v41_exl3.json"))?)?)).collect()
        };
        let layout = |packages: &[&[serde_json::Value]]| cuteafd_loader_placement::serving_capacity::Exl3WorkspaceLayout::from_packages_with_align(
            packages, true, crate::shared::experts::exl3::execution::Exl3Epilogue::Sum, Exl3WorkspaceAlign::Standard);
        let (first, second) = (manifests(&plain_dir)?, manifests(&clamped_dir)?);
        let private = layout(&[&second])?.private_bytes()? as usize;
        assert!(private > 0);
        let checked = check(&entries, &layers)?;
        let [scratch, output] = checked.workspace.requests;
        assert_eq!([scratch, output], [before.workspace.requests[0] + private, before.workspace.requests[1]]);
        assert_eq!(scratch as u64, layout(&[&first, &second])?.bytes()?);
        assert_eq!((checked.arena_bytes, &checked.layer_ids, &checked.packages[..]), (check(&all, &layers)?.arena_bytes, &ids.to_vec(), &entries[..]));

        // Refused by name, before anything is allocated.
        let allocations = || -> Result<usize> { Ok(fixture.events()?.matches('D').count()) };
        let allocated = allocations()?;
        let plans = || layers.iter().map(|(layer, plan)| (V41Exl3Layer::Backbone(*layer), plan.clone())).collect::<Vec<_>>();
        let mount = |entries: &[ExpertPackage], workspace: RtxWorkspace| Exl3Tp2Weights::load_fitq2_packages(device, &view, entries,
            RtxShard::Tp2 { rank: 0 }, plans(), workspace, checked.required_budget_bytes);
        let refused = |entries: &[ExpertPackage], want: &str| -> Result<()> {
            for error in [check(entries, &layers).err(), mount(entries, checked.workspace).err()] {
                let error = format!("{:#}", error.context("accepted")?);
                ensure!(error.contains(want), "{error}");
            }
            Ok(())
        };
        refused(&[entries[0].clone()], "no expert package covers layer 54")?;
        refused(&[entries[0].clone(), entry(clamped, &clamped_dir, &[26, 54])], "both cover layer 26")?;
        let wider = ExpertGeometry { intermediate: 4096, ..clamped };
        refused(&[entries[0].clone(), entry(wider, &clamped_dir, &[54])], "in more than its activation")?;
        let ungated = ExpertGeometry { activation: cuteafd_core::ExpertActivation::Relu2, ..clamped };
        refused(&[entries[0].clone(), entry(ungated, &clamped_dir, &[54])], "cannot share a rank")?;
        refused(&[], "no expert package was given")?;
        // A package whose programs have another activation than its entry says.
        refused(&[entries[0].clone(), entry(clamped, &plain_dir, &[54])], "disagrees with")?;
        // The process's geometry is none of the entries'. Only a mount knows the process.
        let other = [entry(clamped, &clamped_dir, &ids)];
        let error = format!("{:#}", mount(&other, check(&other, &layers)?.workspace).err().context("accepted")?);
        assert!(error.contains("which is none of its expert packages"), "{error}");
        // The workspace of one package is not that of two.
        let error = format!("{:#}", mount(&entries, before.workspace).err().context("accepted")?);
        assert!(error.contains("workspace changed after admission"), "{error}");
        assert_eq!(allocations()?, allocated);

        // One load: one arena with all three layers.
        let weights = mount(&entries, checked.workspace)?;
        assert_eq!(allocations()? - allocated, 1);
        assert_eq!((weights.layers(), weights.expert_packages()), (&ids[..], 2));
        assert_eq!(RtxExpertLayer::workspace_bytes(&weights.execution()?), scratch + output);
        let mut lane = weights.execution()?;
        assert_eq!(lane.prime_layers(), [25, 54]);
        let output = lane.output() as usize;
        let stream = Stream::new(device)?;
        let plane = |bytes: usize| Allocation::new(device, rows * bytes, TEST);
        let hidden = plain.hidden as usize;
        let (wire, route_ids, route_weights) = (plane(hidden * 33 / 32)?, plane(32)?, plane(32)?);
        for modules in [&plain_modules, &clamped_modules] { for module in modules { Fixture::take_exl3_launches(module)?; } }
        // What each package's modules launched for one call, by capacity, and every pointer they were given.
        let mut call = |phase, layer: usize, rows: usize| -> Result<[(Vec<u32>, BTreeSet<usize>); 2]> {
            let routes = Routes { ids: route_ids.buffer.ptr, weights: route_weights.buffer.ptr };
            // SAFETY: the planes hold `rows` rows and stay until the stream drains; no peer waits exist.
            device.run(|| unsafe { lane.enqueue_phase(phase, layer, rows, ExpertInput::Fp8K32(wire.buffer.ptr), routes, stream.raw, &mut || ()) })?;
            stream.drain()?;
            let mut took = [(Vec::new(), BTreeSet::new()), (Vec::new(), BTreeSet::new())];
            for (package, modules) in [&plain_modules, &clamped_modules].into_iter().enumerate() {
                for (&capacity, module) in capacities.iter().zip(modules) {
                    let launches = Fixture::take_exl3_launches(module)?;
                    if launches.iter().any(|launch| launch.kind == 'c') { took[package].0.push(capacity); }
                    took[package].1.extend(launches.into_iter().flat_map(|launch| launch.ptrs));
                }
            }
            Ok(took)
        };
        let capacity = |rows: usize| *capacities.iter().find(|&&capacity| capacity as usize >= rows).unwrap();
        for (phase, rows) in [(UsagePhase::Decode, 1), (UsagePhase::Decode, 64), (UsagePhase::Prefill, 65), (UsagePhase::Prefill, 256)] {
            let [low, next, high] = [call(phase, 25, rows)?, call(phase, 26, rows)?, call(phase, 54, rows)?];
            let label = format!("{rows} rows in {phase:?}");
            // Layers 25 and 26 run the plain package's program of this row count, layer 54 the clamped one's.
            for plain in [&low, &next] {
                assert_eq!((&plain[0].0, &plain[1].0, plain[1].1.len()), (&vec![capacity(rows)], &Vec::new(), 0), "{label}");
            }
            assert_eq!((&high[0].0, high[0].1.len(), &high[1].0), (&Vec::new(), 0, &vec![capacity(rows)]), "{label}");
            // Each on its own weights: what only layer 25 was given is its weights, and no other layer gets them.
            let own: BTreeSet<_> = low[0].1.difference(&next[0].1).copied().collect();
            assert!(!own.is_empty(), "{label}");
            assert!(own.is_disjoint(&high[1].1), "{label}: layer 54 ran on the weights of layer 25");
            // The scratch and the output are the same memory for both packages.
            assert!(low[0].1.intersection(&high[1].1).count() >= 4, "{label}");
            assert!(high[1].1.contains(&output) && low[0].1.contains(&output), "{label}");
        }
        assert!(call(UsagePhase::Decode, 53, 1).is_err(), "a layer the rank does not hold");
        // Startup begins with the lane's first layer, whichever package the deployment lists first.
        let turned = [entries[1].clone(), entries[0].clone()];
        let turned = mount(&turned, check(&turned, &layers)?.workspace)?;
        assert_eq!(turned.execution()?.prime_layers(), [25, 54]);
        println!("{RAN}");
        Ok(())
    }

    #[test]
    fn selection_prefers_int8_over_c6_and_canonical() {
        for prefill in [Policy::Exact, Policy::Int8] {
            assert_eq!(
                selection(RoutedPrograms { prefill, decode: Policy::Exact, c6_decode: false }),
                RtxSelectionPolicy::CanonicalDecode
            );
            assert_eq!(
                selection(RoutedPrograms { prefill, decode: Policy::Exact, c6_decode: true }),
                RtxSelectionPolicy::C6Decode
            );
            assert_eq!(
                selection(RoutedPrograms { prefill, decode: Policy::Int8, c6_decode: false }),
                RtxSelectionPolicy::Int8Decode
            );
            assert_eq!(
                selection(RoutedPrograms { prefill, decode: Policy::Int8, c6_decode: true }),
                RtxSelectionPolicy::Int8Decode
            );
        }
    }

    #[test]
    fn hybrid_uniform_and_ragged_packages_share_scratch_and_fail_closed_when_missing_ragged() -> Result<()> {
        use cuteafd_core::ExpertPackage;
        use cuteafd_loader_placement::serving_capacity::{Exl3Epilogue, Exl3WorkspaceAlign, Exl3WorkspaceLayout};

        let geom = ExpertGeometry::NEMOCHONK_FLASH;
        let order = ExpertTileOrder::InputMajor;
        let programs = RoutedPrograms { prefill: Policy::Exact, decode: Policy::Exact, c6_decode: false };
        let caps = programs.capacities(Exl3RowPolicy::for_geometry(geom), 1024)?;

        let tmp = tempfile::tempdir()?;
        fixture::write_rtx_slot_package(
            tmp.path(), geom, 2, SlotClass::M, order, [12, 0], "fp32", &caps, false, false,
        )?;
        // Emit sibling `-ragged` manifests alongside the uniform exports in the same package dir.
        fixture::write_ragged_siblings(tmp.path(), geom, programs, 1024)?;
        let docs = |ragged: bool| caps.iter().map(|&cap| {
            Ok(serde_json::from_slice(&std::fs::read(tmp.path().join(programs.export_for(cap, ragged)).join("v41_exl3.json"))?)?)
        }).collect::<Result<Vec<serde_json::Value>>>();
        let (uniform_docs, ragged_docs) = (docs(false)?, docs(true)?);

        let entries = [
            ExpertPackage { geometry: geom, package: tmp.path().to_path_buf(), layers: vec![2, 4], ragged: false, decode_only: false },
            ExpertPackage { geometry: geom, package: tmp.path().to_path_buf(), layers: vec![5, 7], ragged: true, decode_only: false },
        ];
        let single_uniform = fitq2_rtx_packages_workspace_requests(&entries[..1], 2, 1024, programs, order)?;
        let hybrid = fitq2_rtx_packages_workspace_requests(&entries, 2, 1024, programs, order)?;
        let expected_layout = Exl3WorkspaceLayout::from_packages_with_align(
            &[uniform_docs.as_slice(), ragged_docs.as_slice()],
            !geom.exl3_bf16_input(),
            Exl3Epilogue::Sum,
            Exl3WorkspaceAlign::for_rtx_geometry(geom),
        )?;
        let ragged_private = Exl3WorkspaceLayout::from_packages_with_align(
            &[ragged_docs.as_slice()],
            !geom.exl3_bf16_input(),
            Exl3Epilogue::Sum,
            Exl3WorkspaceAlign::for_rtx_geometry(geom),
        )?
        .private_bytes()? as usize;
        assert!(ragged_private > 0);
        assert_eq!(hybrid[0] as u64, expected_layout.bytes()?);
        assert_eq!(expected_layout.private_bytes()? as usize, 2 * ragged_private);
        assert_eq!(hybrid[0], single_uniform[0] + ragged_private);
        assert_eq!(hybrid[1], single_uniform[1]);

        // Removing a required `-ragged` export must fail closed!
        std::fs::remove_file(tmp.path().join(programs.export_for(caps[0], true)).join("v41_exl3.json"))?;
        assert!(fitq2_rtx_packages_workspace_requests(&entries, 2, 1024, programs, order).is_err());
        // Uniform-only package still succeeds cleanly.
        assert_eq!(
            fitq2_rtx_packages_workspace_requests(&entries[..1], 2, 1024, programs, order)?,
            single_uniform
        );
        Ok(())
    }
}
