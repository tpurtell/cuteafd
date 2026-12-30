//! Which installed FITQ 2.0 slot programs run Ling-3.3-flash's routed experts, on cards and on Sparks,
//! and what they allocate.
//!
//! Ling-3.3-flash has 68 routed MoE layers (`L4..71`, `E=512, top_k=8, I=1280`):
//! - `L4..63` (60 layers): [`ActivationClass::Unclamped`] (`ExpertGeometry::LING33_UNCLAMPED`, `silu`)
//! - `L64..71` (8 layers): [`ActivationClass::Clamp10`] (`ExpertGeometry::LING33_CLAMP10`, `silu_post_clamp(10.0)`)
//!
//! Supported FITQ 2.0 topologies:
//! - **0 Sparks (`2x RTX PRO 6000` for 2bpw, or `1x RTX`)**: `EP1 x TP{cards}` (`I=1280` or `I=640`, `E=512`)
//! - **1..=8 Sparks**: universal `tp = gcd(N, 10)`, `ep = N / tp` with contiguous halves for
//!   `ep == 2` and interleaved `e % ep` groups for `ep >= 3`
//!   (e.g. 1S `EP1xTP1`, 2S `EP1xTP2`, 3S `EP3xTP1`, 4S `EP2xTP2`, 5S `EP1xTP5`, 6S `EP3xTP2`,
//!   7S `EP7xTP1`, 8S `EP4xTP2`)
//!
//! INT8 decode caps at `FITQ_A8_DECODE_MAX_ROWS = 64` (`65..=128` runs as two 64-row launches;
//! NO `m128` INT8 decode programs are ever required).
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use cuteafd_core::{
    expert_geometry::SparkWorkspaceBytes, Exl3RowPolicy, ExpertGeometry, ExpertPackage, FfnActivation,
    SparkExecutions,
};
use cuteafd_loader_io::formats::{
    exl3_storage::Exl3Codebook,
    fitq2::slots::{SlotClass, SlotKernel},
};
use cuteafd_loader_placement::formats::fitq2::{
    plan_routed_layer_staging_ep, ExpertTileOrder, SlotPrograms,
    RoutedLayerStaging,
};
use cuteafd_loader_placement::plan::checkpoint::CheckpointView;
use cuteafd_loader_placement::plan::fitq_decode::{self, NoInt8, RoutedPrograms};
use cuteafd_loader_placement::plan::fitq_prefill::{self, Policy, Request};
use cuteafd_loader_placement::serving_capacity::{
    exl3_rtx_output_bytes, Exl3Epilogue, Exl3WorkspaceAlign, Exl3WorkspaceLayout,
};
use cuteafd_loader_plan::plan::{
    fitq_bank::{
        load_installed_manifests, offline_capacity_manifest, package_root_beside,
        pkg_root_has_spark_layouts, spark_packages_workspace_bound, RoutedLayout,
        TileOrder,
    },
    spark_executions::admit_family,
};

use super::{catalog::{self, Catalog}, Ling33Config};

/// Canonical routed expert geometry (`H=4096, E=512, K=8, I=1280, L=72`, unclamped `L4..63`).
pub const GEOMETRY: ExpertGeometry = ExpertGeometry::LING33_UNCLAMPED;
/// Post-SiLU clamped routed expert geometry (`L64..71`, `silu_post_clamp(10.0)`).
pub const GEOMETRY_CLAMP10: ExpertGeometry = ExpertGeometry::LING33_CLAMP10;

/// Supported Spark worlds for Ling-3.3-flash FITQ 2.0 routed experts (`1..=8`, via `tp = gcd(N, U)`).
pub const SPARK_WORLDS: [usize; 8] = cuteafd_core::tp_units::FITQ_SPARK_WORLDS;

/// Default shipping routed program policy (INT8 prefill + 64-row-max INT8 decode, no C6).
pub const PROGRAMS: RoutedPrograms = RoutedPrograms {
    prefill: Policy::Int8,
    decode: Policy::Int8,
    c6_decode: false,
};

/// The two routed FFN activation classes present in every Ling-3.3-flash checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ActivationClass {
    /// Layers 4..64 (`silu`, `swiglu_limit = None`).
    Unclamped = 0,
    /// Layers 64..72 (`silu_post_clamp`, `swiglu_limit = Some(10.0)`).
    Clamp10 = 1,
}

impl ActivationClass {
    pub const ALL: [Self; 2] = [Self::Unclamped, Self::Clamp10];

    pub const fn geometry(self) -> ExpertGeometry {
        match self {
            Self::Unclamped => GEOMETRY,
            Self::Clamp10 => GEOMETRY_CLAMP10,
        }
    }

    pub const fn package_family(self) -> &'static str {
        match self {
            Self::Unclamped => "ling33_unclamped",
            Self::Clamp10 => "ling33_clamp10",
        }
    }

    pub fn for_layer(cfg: &Ling33Config, layer: usize) -> Option<Self> {
        cfg.is_moe(layer).then(|| {
            if cfg.routed_limits[layer] == 0.0 {
                Self::Unclamped
            } else {
                Self::Clamp10
            }
        })
    }
}

/// Routed FFN activation of `layer`, or `None` for dense layers `0..4`.
pub fn activation(cfg: &Ling33Config, layer: usize) -> Option<FfnActivation> {
    cfg.activation(layer, false)
}

/// Distinct activation classes needed by `layers` (in [`ActivationClass::ALL`] order).
/// A rank binds only the packages that actually cover at least one of its layers.
pub fn classes_for_layers(cfg: &Ling33Config, layers: &[usize]) -> Vec<ActivationClass> {
    ActivationClass::ALL
        .into_iter()
        .filter(|&class| layers.iter().any(|&layer| ActivationClass::for_layer(cfg, layer) == Some(class)))
        .collect()
}

/// What CUDA takes from the card at once for program code.
const CODE_BLOCK_BYTES: u64 = 2 << 20;

/// `classes` with all of their programs.
fn all_programs(classes: &[ActivationClass]) -> Vec<CardClass> {
    classes.iter().map(|&class| CardClass { class, decode_only: false }).collect()
}

/// A class of programs a card binds, and which of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CardClass {
    pub class: ActivationClass,
    /// Without the FITQ WS A8 prefill programs (#1659): no layer of the class on the card runs them.
    pub decode_only: bool,
}

/// `(ep_groups, routed_tp)` for `sparks` Spark ranks (`1..=8`), via the universal `tp = gcd(N, U)` rule.
pub fn ep_tp(sparks: usize) -> Result<(usize, usize)> {
    let split = cuteafd_core::tp_units::fitq_spark_split(sparks, GEOMETRY.intermediate as usize)
        .map_err(|_| anyhow::anyhow!(
            "Ling-3.3-flash FITQ 2.0 routed experts run on 0 Sparks (local RTX) or 1..=8 Sparks, not on {sparks}"
        ))?;
    Ok((split.ep, split.tp))
}

/// `(ep_groups, ep_rank, routed_tp, tp_rank)` for Spark `rank` in `sparks` ranks
/// (`ep_rank = rank / routed_tp`, `tp_rank = rank % routed_tp`, matching `experts/service.rs:1009-1010`).
pub fn spark_rank_partition(sparks: usize, rank: usize) -> Result<(usize, usize, usize, usize)> {
    let (ep_groups, routed_tp) = ep_tp(sparks)?;
    ensure!(rank < sparks, "Spark rank {rank} out of bounds for world={sparks}");
    Ok((ep_groups, rank / routed_tp, routed_tp, rank % routed_tp))
}

/// Refuses unsupported Spark counts. `0` is valid (all 68 layers local on cards, e.g. 2x RTX 2bpw).
pub fn check_sparks(sparks: usize) -> Result<()> {
    if sparks == 0 {
        return Ok(());
    }
    let _ = ep_tp(sparks)?;
    Ok(())
}

/// What a launch asks of the installed routed expert programs.
#[derive(Debug, Clone, Copy)]
pub struct RoutedRequest<'a> {
    /// `PROGRAMS.json`; the `exl3/` routed packages lie beside it.
    pub programs: &'a Path,
    /// Coordinator cards sharing onboarded layers: `1` or `2`.
    pub cards: usize,
    /// Sparks sharing offboarded layers: `0`, `1`, `2`, or `4`.
    pub sparks: usize,
    /// Maximum rows in one expert batch (`max(decode_rows, prefill_rows)`).
    pub rows: usize,
    pub decode_rows: usize,
    pub prefill: Request,
    pub decode: fitq_decode::Request,
}

/// The verified FITQ 2.0 routed expert packages of a Ling-3.3-flash launch (both `Unclamped` and `Clamp10`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoutedBank {
    /// `[Unclamped, Clamp10]` routed package roots under `exl3/`.
    pub packages: [PathBuf; 2],
    pub routed: SlotPrograms,
    /// Resolved routed execution policy (prefill & decode).
    pub programs: RoutedPrograms,
    pub cards: usize,
    pub sparks: usize,
    pub rows: usize,
    pub tile_order: ExpertTileOrder,
    /// True if this build holds the SM121 Spark layouts for `sparks` alongside `PROGRAMS.json`.
    pub sparks_installed: bool,
}

impl RoutedBank {
    /// Open using the default INT8 routed policy (`PROGRAMS`).
    pub fn open(view: &CheckpointView, catalog: &Catalog, launch: &RoutedRequest<'_>) -> Result<Self> {
        let manifest = view.fitq2().context("Ling-3.3-flash needs a FITQ 2.0 manifest")?;
        let prefill_req = launch.prefill.for_a8_block(manifest.a8)?;
        let decode_req = launch.decode.for_a8_block(manifest.a8)?;
        let prefill_policy = if prefill_req.routed() == Request::Exact {
            Policy::Exact
        } else {
            Policy::Int8
        };
        let (bank, _) = decode_req.resolve(|decode| {
            Self::open_with_policies(
                view,
                catalog,
                launch,
                RoutedPrograms {
                    prefill: prefill_policy,
                    decode: decode.routed,
                    c6_decode: false,
                },
            )
        })?;
        Ok(bank)
    }

    /// Open for an explicit resolved [`RoutedPrograms`] (used by [`Launch::open`] inside `Request::resolve`).
    pub fn open_with_policies(
        view: &CheckpointView,
        catalog: &Catalog,
        launch: &RoutedRequest<'_>,
        programs: RoutedPrograms,
    ) -> Result<Self> {
        let RoutedRequest { cards, sparks, rows, decode_rows, .. } = *launch;
        ensure!(
            matches!(cards, 1 | 2),
            "Ling-3.3-flash routed experts run on 1 or 2 cards, not on {cards}"
        );
        check_sparks(sparks)?;
        ensure!(
            (1..=rows).contains(&decode_rows),
            "{decode_rows} decode rows do not fit expert batches of {rows} rows"
        );
        if programs.decode == Policy::Int8 {
            fitq_decode::Decode { core: Policy::Exact, routed: Policy::Int8 }
                .check_routed_rows(decode_rows)?;
        }
        let manifest = view.fitq2().context("Ling-3.3-flash needs a FITQ 2.0 manifest")?;
        if programs.prefill == Policy::Int8 || programs.decode == Policy::Int8 {
            manifest
                .a8
                .require_a8()
                .context("Ling-3.3-flash INT8 routed experts require a8_block_size=128")?;
        }
        let routed = catalog.routed_programs(view)?;

        let capacities = programs.capacities(Exl3RowPolicy::for_geometry(GEOMETRY), rows)?;
        let mut packages = Vec::with_capacity(2);
        let mut order = TileOrder::default();
        let mut sparks_installed_all = sparks > 0;

        for class in ActivationClass::ALL {
            let name = package_name(class, routed);
            let pkg_root = package_root_beside(launch.programs, &name)?;
            ensure!(
                pkg_root.is_dir(),
                "this build has no expert programs {name} for Ling-3.3-flash: {} is missing",
                pkg_root.display()
            );
            let card_dir = pkg_root.join(card_layout(cards));
            check_layout_with_int8_fallback(
                layout(class, routed, 1, cards, false),
                &card_dir,
                &capacities,
                programs,
                &mut order,
            )?;
            let has_sparks = pkg_root_has_spark_layouts(&pkg_root, sparks)?;
            if sparks > 0 && has_sparks {
                let (ep_groups, routed_tp) = ep_tp(sparks)?;
                for rank in 0..sparks {
                    check_layout_with_int8_fallback(
                        layout(class, routed, ep_groups, routed_tp, true),
                        &pkg_root.join(spark_layout(sparks, rank)),
                        &capacities,
                        programs,
                        &mut order,
                    )?;
                }
            }
            sparks_installed_all &= has_sparks;
            packages.push(pkg_root);
        }

        let tile_order = order.get().context("no Ling-3.3-flash routed expert program was checked")?;
        Ok(Self {
            packages: [packages.remove(0), packages.remove(0)],
            routed,
            programs,
            cards,
            sparks,
            rows,
            tile_order,
            sparks_installed: sparks_installed_all,
        })
    }

    pub fn package(&self, class: ActivationClass) -> &Path {
        &self.packages[class as usize]
    }

    pub fn card_dir(&self, class: ActivationClass) -> PathBuf {
        self.package(class).join(card_layout(self.cards))
    }

    pub fn spark_dir(&self, class: ActivationClass, rank: usize) -> PathBuf {
        self.package(class).join(spark_layout(self.sparks, rank))
    }

    /// The deployment's full list of card [`ExpertPackage`] entries (`[Unclamped(4..64), Clamp10(64..72)]`).
    pub fn card_packages(&self, cfg: &Ling33Config) -> Vec<ExpertPackage> {
        ActivationClass::ALL
            .into_iter()
            .map(|class| ExpertPackage {
                geometry: class.geometry(),
                package: self.card_dir(class),
                layers: cfg
                    .routed_layers()
                    .into_iter()
                    .filter(|&layer| ActivationClass::for_layer(cfg, layer) == Some(class))
                    .collect(),
                ragged: false,
                decode_only: false,
            })
            .collect()
    }

    /// The classes a card binds for `layers`, each given with whether the card may run WS A8 prefill on it
    /// ([`RoutedLayerStaging::runs_ws_a8_prefill`]). The plan counts the workspace of these programs and the start binds
    /// them. An expert cache whose layers of one class are all partial needs that class for decode only, since the
    /// Sparks prefill them.
    pub fn card_classes(&self, cfg: &Ling33Config, layers: impl Iterator<Item = (usize, bool)>) -> Vec<CardClass> {
        let prefills: std::collections::BTreeMap<usize, bool> = layers.collect();
        ActivationClass::ALL.into_iter().filter_map(|class| {
            let mut held = prefills.iter().filter(|(&layer, _)| ActivationClass::for_layer(cfg, layer) == Some(class)).peekable();
            held.peek()?;
            // Programs of 16-bit prefill may run on a partial layer, so with them a package is always complete.
            Some(CardClass { class, decode_only: self.programs.prefill.routed() && !held.any(|(_, &prefills)| prefills) })
        }).collect()
    }

    /// [`Self::card_packages`] of a card with an expert cache that holds the staged `layers`.
    pub fn cache_packages(&self, cfg: &Ling33Config, layers: &[(usize, RoutedLayerStaging)]) -> Vec<ExpertPackage> {
        let classes = self.card_classes(cfg, layers.iter().map(|(layer, plan)| (*layer, plan.runs_ws_a8_prefill())));
        let mut packages = self.card_packages(cfg);
        for (package, class) in packages.iter_mut().zip(ActivationClass::ALL) {
            package.decode_only = classes.iter().any(|bound| bound.class == class && bound.decode_only);
        }
        packages
    }

    /// The card memory for the code of the expert packages beyond the largest one, which `ling33/driver-after-sample` was
    /// measured with. CUDA loads a package's programs when they are created and takes 2 MiB blocks for them, so this is
    /// the size of their libraries, rounded up for each package: 14 MiB for a complete package at 4 bits, where 12 were
    /// measured, and 2 MiB for one that only decodes, which took no block of its own (#1659).
    pub fn further_code_bytes(&self, classes: &[CardClass], rows: usize) -> Result<u64> {
        let sizes = classes.iter().map(|bound| {
            let capacities =
                self.programs.package_capacities(Exl3RowPolicy::for_geometry(GEOMETRY), rows, bound.decode_only)?;
            let libraries = capacities.iter().try_fold(0u64, |sum, &capacity| {
                let library = self.card_dir(bound.class).join(self.programs.export(capacity)).join("libcuteafd_exl3.so");
                let size = std::fs::metadata(&library)
                    .with_context(|| format!("missing expert program library {}", library.display()))?.len();
                anyhow::Ok(sum + size)
            })?;
            Ok(libraries.next_multiple_of(CODE_BLOCK_BYTES))
        }).collect::<Result<Vec<_>>>()?;
        Ok(sizes.iter().sum::<u64>() - sizes.iter().max().copied().unwrap_or(0))
    }

    /// The deployment's full list of Spark [`ExpertPackage`] entries for `rank` (`[Unclamped(4..64), Clamp10(64..72)]`).
    pub fn spark_packages(&self, cfg: &Ling33Config, rank: usize) -> Vec<ExpertPackage> {
        ActivationClass::ALL
            .into_iter()
            .map(|class| ExpertPackage {
                geometry: class.geometry(),
                package: self.spark_dir(class, rank),
                layers: cfg
                    .routed_layers()
                    .into_iter()
                    .filter(|&layer| ActivationClass::for_layer(cfg, layer) == Some(class))
                    .collect(),
                ragged: false,
                decode_only: false,
            })
            .collect()
    }

    /// What one Spark rank's executions allocate when binding `classes`: shared scratch once
    /// (widest class) plus the private allocations of every bound class via
    /// [`Exl3WorkspaceLayout::from_packages_with_align`].
    pub fn spark_workspace_for(
        &self,
        rank: usize,
        executions: &SparkExecutions,
        classes: &[ActivationClass],
    ) -> Result<SparkWorkspaceBytes> {
        ensure!(!classes.is_empty(), "Spark workspace requires at least one bound activation class");
        let (ep_groups, _, routed_tp, _) = spark_rank_partition(self.sparks, rank)?;
        spark_packages_workspace_bound(GEOMETRY, executions, self.programs, |capacities| {
            classes
                .iter()
                .map(|&class| {
                    if self.sparks_installed {
                        return load_installed_manifests(&self.spark_dir(class, rank), capacities, self.programs);
                    }
                    let geom = class.geometry();
                    let rank_layout = layout(class, self.routed, ep_groups, routed_tp, true);
                    Ok(capacities
                        .iter()
                        .map(|&capacity| {
                            offline_capacity_manifest(
                                geom,
                                true,
                                rank_layout.width,
                                rank_layout.experts,
                                capacity,
                                self.programs.slot_kernel(capacity) == SlotKernel::A8Prefill,
                            )
                        })
                        .collect())
                })
                .collect()
        })
    }

    /// What one card's expert programs allocate when binding `classes`: `[scratch, output]`.
    /// Empty `classes` returns `[0, 0]`.
    pub fn card_workspace_for(&self, classes: &[ActivationClass]) -> Result<[usize; 2]> {
        self.card_workspace_for_rows(&all_programs(classes), self.rows)
    }

    /// What one card's expert programs allocate when binding `classes` for batches of up to `rows`
    /// rows: `[scratch, output]`. Empty `classes` returns `[0, 0]`.
    pub fn card_workspace_for_rows(
        &self,
        classes: &[CardClass],
        rows: usize,
    ) -> Result<[usize; 2]> {
        if classes.is_empty() {
            return Ok([0, 0]);
        }
        let scratch = self
            .card_scratch_for_rows(classes, rows)?
            .iter()
            .try_fold(0u64, |sum, &bytes| sum.checked_add(bytes))
            .context("Ling-3.3-flash expert scratch overflow")?;
        Ok([
            scratch.try_into()?,
            exl3_rtx_output_bytes(rows as u64, GEOMETRY.hidden.into())?.try_into()?,
        ])
    }

    /// Individual scratch allocations on one card when binding `classes`: shared scratch once
    /// (widest class) plus private allocations of every bound class via
    /// [`Exl3WorkspaceLayout::from_packages_with_align`].
    pub fn card_scratch_for(&self, classes: &[ActivationClass]) -> Result<Vec<u64>> {
        self.card_scratch_for_rows(&all_programs(classes), self.rows)
    }

    /// Individual scratch allocations on one card when binding `classes` for batches of up to
    /// `rows` rows.
    pub fn card_scratch_for_rows(
        &self,
        classes: &[CardClass],
        rows: usize,
    ) -> Result<Vec<u64>> {
        if classes.is_empty() {
            return Ok(Vec::new());
        }
        ensure!(
            (1..=self.rows).contains(&rows),
            "Ling-3.3-flash card expert rows {rows} outside 1..={}",
            self.rows
        );
        let align = Exl3WorkspaceAlign::for_rtx_geometry(GEOMETRY);
        let packages: Vec<Vec<serde_json::Value>> = classes
            .iter()
            .map(|bound| {
                let capacities =
                    self.programs.package_capacities(Exl3RowPolicy::for_geometry(GEOMETRY), rows, bound.decode_only)?;
                load_installed_manifests(&self.card_dir(bound.class), &capacities, self.programs)
            })
            .collect::<Result<_>>()?;
        let refs: Vec<&[serde_json::Value]> = packages.iter().map(Vec::as_slice).collect();
        Ok(Exl3WorkspaceLayout::from_packages_with_align(&refs, true, Exl3Epilogue::Sum, align)?.requests())
    }

    /// Balanced `#1520` / `#1570` startup fill across Ling-3.3-flash's non-pinned routed layers
    /// (`L4..71`, `E = 512`), then staging their exact FITQ 2.0 partial descriptors on card 0.
    pub fn plan_balanced_partial_fill(
        &self,
        view: &CheckpointView,
        catalog: &Catalog,
        pinned_whole: &std::collections::BTreeSet<usize>,
        budget: &cuteafd_core::expert_cache::StartupFillBudget,
        expert_order: Option<&std::collections::BTreeMap<usize, Vec<usize>>>,
    ) -> Result<(
        cuteafd_core::expert_cache::StartupFillPlan,
        Vec<(usize, RoutedLayerStaging)>,
        Vec<cuteafd_core::expert_cache::StartupLayerSpec>,
    )> {
        let specs = startup_fill_specs(view, catalog, pinned_whole, self.cards, 0)?;
        let fill_plan =
            cuteafd_core::expert_cache::plan_balanced_static_startup_fill(&specs, budget, expert_order)?;
        let prefixes: std::collections::BTreeMap<usize, String> = catalog
            .cfg
            .routed_layers()
            .into_iter()
            .map(|layer| (layer, catalog::routed_prefix(layer)))
            .collect();
        let a8 = self.programs.staging_policy().routed();
        let staged = cuteafd_loader_placement::formats::fitq2::plan_fitq2_static_startup_fill(
            view,
            &fill_plan,
            &prefixes,
            self.cards,
            0,
            a8,
            self.tile_order,
        )?;
        Ok((fill_plan, staged, specs))
    }

    /// Staged routed experts of `layers` on card `rank` (`EP1 x TP{cards}`).
    pub fn card_layers(
        &self,
        view: &CheckpointView,
        rank: usize,
        layers: &[usize],
    ) -> Result<Vec<(usize, RoutedLayerStaging)>> {
        ensure!(rank < self.cards, "card rank {rank} >= {}", self.cards);
        let a8 = self.programs.staging_policy().routed();
        layers
            .iter()
            .map(|&layer| {
                Ok((
                    layer,
                    plan_routed_layer_staging_ep(
                        view,
                        &catalog::routed_prefix(layer),
                        self.cards,
                        rank,
                        1,
                        0,
                        false,
                        a8,
                        self.tile_order,
                    )?,
                ))
            })
            .collect()
    }

    /// Staged routed experts of `layers` on Spark `rank` across any 1..=8 Spark `EPxTP` world.
    pub fn spark_layers(
        &self,
        view: &CheckpointView,
        rank: usize,
        layers: &[usize],
    ) -> Result<Vec<(usize, RoutedLayerStaging)>> {
        let (ep_groups, ep_rank, routed_tp, tp_rank) = spark_rank_partition(self.sparks, rank)?;
        let a8 = self.programs.staging_policy().routed();
        layers
            .iter()
            .map(|&layer| {
                Ok((
                    layer,
                    plan_routed_layer_staging_ep(
                        view,
                        &catalog::routed_prefix(layer),
                        routed_tp,
                        tp_rank,
                        ep_groups,
                        ep_rank,
                        true,
                        a8,
                        self.tile_order,
                    )?,
                ))
            })
            .collect()
    }
}

fn check_layout_with_int8_fallback(
    layout: RoutedLayout,
    dir: &Path,
    capacities: &[u32],
    programs: RoutedPrograms,
    order: &mut TileOrder,
) -> Result<()> {
    for &capacity in capacities {
        let export = programs.export(capacity);
        let kernel = programs.slot_kernel(capacity);
        let manifest_path = dir.join(&export).join("v41_exl3.json");
        if kernel == SlotKernel::A8Decode && !manifest_path.is_file() {
            return Err(NoInt8(format!(
                "missing routed INT8 decode export {}",
                manifest_path.display()
            ))
            .into());
        }
        layout.check_installed(dir, &export, capacity, kernel, order)?;
    }
    Ok(())
}

/// Spark executions admitted for `decode_rows`, `prefill_rows`, and `waves`.
pub fn spark_executions(
    rows: usize,
    decode_rows: usize,
    waves: usize,
    programs: RoutedPrograms,
) -> Result<SparkExecutions> {
    let exports = programs.capacities(Exl3RowPolicy::for_geometry(GEOMETRY), 4096)?;
    let executions = admit_family(
        crate::plan::ID,
        &exports,
        Some(decode_rows.try_into()?),
        rows as u64,
        waves as u64,
    )?;
    programs.check_spark_executions(&executions)?;
    Ok(executions)
}

/// Refuses compressed Spark prefill replies when routed prefill runs INT8 (matching `glm54`).
pub fn check_replies(
    sparks: usize,
    prefill: Request,
    replies: cuteafd_core::spark_reply::SparkReplyFormats,
) -> Result<()> {
    fitq_prefill::check_spark_replies(
        prefill,
        Some(Exl3Codebook::FitqF32),
        sparks > 0,
        replies.prefill(false),
    )
}

/// Physical routed layers (`4..72`) in onboarding order.
pub fn onboard_order(catalog: &Catalog) -> Vec<usize> {
    catalog.cfg.routed_layers()
}

/// Deterministic startup fill specs for Ling-3.3-flash (`#1520` / `#1570`): all 68 routed layers
/// (`L4..71`, `E = 512`) receive [`PRIORITY_TIER_STANDARD`] in ascending order. Header-only (zero
/// weight reads).
pub fn startup_fill_specs(
    view: &CheckpointView,
    catalog: &Catalog,
    pinned_whole: &std::collections::BTreeSet<usize>,
    world: usize,
    rank: usize,
) -> Result<Vec<cuteafd_core::expert_cache::StartupLayerSpec>> {
    use cuteafd_core::expert_cache::PRIORITY_TIER_STANDARD;
    let layers: Vec<(usize, String, u8, bool)> = catalog
        .cfg
        .routed_layers()
        .into_iter()
        .map(|layer| {
            (
                layer,
                catalog::routed_prefix(layer),
                PRIORITY_TIER_STANDARD,
                pinned_whole.contains(&layer),
            )
        })
        .collect();
    cuteafd_loader_placement::placement::expert_cache::fitq2_startup_layer_specs(
        view, &layers, world, rank,
    )
}

/// Structured `[UNQUALIFIED_WORK]` warning emitted whenever `EXPERT_SWAP_BOUNDARY != off` on
/// Ling-3.3-flash in a combination that has not run.
///
/// `1×RTX + 2×Sparks` ran `static` with and without `dSpark` and `on` without it in `#1571`. `on + dSpark` ran in `#1651`
/// with the 2-bit package, whose expert programs are of `class` `M`: every kept row of a verify step had the bits of
/// serial decode on the expert map of that step. The 4-bit package (`X`) waits for `#1659`.
pub fn expert_swap_unqualified_warning(
    boundary: cuteafd_core::expert_cache::ExpertSwapBoundary,
    gpus: usize,
    sparks: usize,
    dspark: bool,
    class: Option<SlotClass>,
) -> Option<cuteafd_core::unqualified_work::UnqualifiedWorkWarning> {
    if !boundary.is_enabled() {
        return None;
    }
    let detail = match gpus == 1 && sparks == 2 {
        true if boundary.is_online() && dspark && class != Some(SlotClass::M) =>
            "Ling-3.3-flash EXPERT_SWAP_BOUNDARY=on + dSpark is qualified on 1xRTX+2xSpark with the 2-bit package only (#1651); the 4-bit package waits for #1659",
        true => return None,
        false => "Ling-3.3-flash EXPERT_SWAP_BOUNDARY is qualified on 1xRTX+2xSpark only (#1571, #1651); this topology is unmeasured",
    };
    let suffix = if dspark { "+dspark" } else { "" };
    Some(cuteafd_core::unqualified_work::UnqualifiedWorkWarning::new(
        "expert_swap_boundary",
        crate::plan::ID,
        format!("boundary={boundary}/{gpus}xRTX+{sparks}xSpark{suffix}"),
        detail,
    ))
}

/// Installed `exl3/` package directory name for one activation class and slot class.
pub fn package_name(class: ActivationClass, routed: SlotPrograms) -> String {
    Exl3Codebook::FitqF32.package_name(class.package_family(), routed.class.menu())
}

fn card_layout(cards: usize) -> String {
    format!("rtx-tp{cards}")
}

fn spark_layout(sparks: usize, rank: usize) -> String {
    format!("tp{sparks}-rank{rank}")
}

fn layout(
    class: ActivationClass,
    routed: SlotPrograms,
    ep_groups: usize,
    routed_tp: usize,
    spark: bool,
) -> RoutedLayout {
    let geometry = class.geometry();
    let experts = cuteafd_core::tp_units::fitq_ep_compiled_experts(geometry.experts as usize, ep_groups)
        .expect("validated Ling-3.3-flash EP group count");
    RoutedLayout {
        geometry,
        width: geometry.intermediate as usize / routed_tp,
        experts,
        routed,
        spark,
    }
}
