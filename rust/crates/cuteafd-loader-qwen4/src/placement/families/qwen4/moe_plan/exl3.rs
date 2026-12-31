//! MC EXL3 routed experts on the `QwenMoe` recipe (#610, #614, #691, #726, #830): an MC quant's
//! K4 routed experts run the shared EXL3 whole (1 RTX) and TP2 (2 RTX)
//! executor on the coordinators' onboarded prefix and, with Spark ranks at an even world
//! (1, 2 or 4; no compact storage), the shared EXL3 Spark worker on the remaining routed suffix.
//!
//! Coordinator ranks price one packed weight arena over `0..prefix` and the `rtx-tp{1,2}`
//! package workspace with its FP32 routed output. Spark ranks price, over `prefix..layers`,
//! one packed weight arena per rank (`PackedWeightRegions` / `WeightArenaLayout`), arena
//! driver overhead, load-phase mount or push staging (`Phase::Load`), decode + prefill
//! execution owners (`scratch`, BF16 ingress I/O, and per-unit route staging, sized from
//! installed `tp<world>-rank<r>` SM121 manifests when present beside `PROGRAMS.json` or the
//! sealed SM121 census, including `m<c>-a8` siblings under `EXL3_PREFILL=int8`), and worker
//! RDMA transport (`SparkWorkingSet::rank_endpoints_io`).
use super::super::experts::ExpertCandidate;
use super::{MountMode, PUSH_RING_STAGING_BYTES};
use cuteafd_loader_placement::placement::inventory::SparkLoadInventory;
use cuteafd_loader_placement::{placement::planner::Activation, placement::planner::Allocation, placement::planner::ByteCurve, placement::planner::Component, placement::planner::ComponentKind, placement::planner::Contract, placement::planner::Device, placement::planner::Domain, placement::planner::DriverPageTableModel, placement::planner::Lifetime, placement::planner::Location, placement::planner::Phase, placement::planner::ResolvedPlan};
use cuteafd_loader_placement::{placement::SparkIoBytes, placement::SparkWorkingSet};
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
use anyhow::{Context as _, Result, ensure};
use cuteafd_core::expert_geometry::SparkWorkspaceBytes;
use cuteafd_core::memory_layout::{Category, MemoryKind};
use std::collections::BTreeMap;

/// One coordinator rank's EXL3 routed owners: each routed layer's packed region and the
/// package workspace a nonempty prefix binds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exl3Rank {
    /// `(region name, bytes)` of every routed layer, in layer order.
    pub regions: Vec<(String, usize)>,
    /// The package's physical workspace requests, the FP32 routed output last.
    pub workspace: Vec<(String, u64)>,
}

impl Exl3Rank {
    /// The packed weight arena of the onboarded `prefix` (layers `0..prefix`).
    pub fn arena(&self, rank: usize, prefix: usize) -> Result<WeightArenaLayout> {
        ensure!(
            (1..=self.regions.len()).contains(&prefix),
            "Qwen4 MoE EXL3 prefix {prefix} outside 1..={}",
            self.regions.len()
        );
        let regions = self.regions[..prefix].to_vec();
        WeightArenaLayout::new(
            cuteafd_loader_placement::serving_capacity::expert_weight_arena_id("exl3", rank as i32, &regions)?,
            regions,
        )
    }
}

/// One Spark rank's per-layer EXL3 arena extent and load-phase staging facts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exl3SparkLayer {
    pub name: String,
    pub arena_bytes: usize,
    pub mount_pinned_bytes: u64,
    pub mount_read_scratch_bytes: u64,
    pub push_validation_bytes: u64,
}

/// One Spark execution owner (`decode` or `prefill`) priced from SM121 manifests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exl3SparkOwner {
    pub label: String,
    pub scratch_bytes: u64,
    pub io_bytes: u64,
    /// Total pinned route staging across all buffered units of this owner.
    pub route_staging_bytes: u64,
}

/// One Spark rank's EXL3 routed owners over the checkpoint's routed layers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exl3SparkRank {
    pub width: u32,
    pub layers: Vec<Exl3SparkLayer>,
    pub owners: Vec<Exl3SparkOwner>,
    pub workspace: SparkWorkspaceBytes,
    /// The routed prefill `workspace` is priced at.
    pub fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Policy,
}

impl Exl3SparkRank {
    /// Packed weight arena of the Spark suffix `prefix..layers`, identical to
    /// `SparkAssignment::resident_from_catalog` (`PackedWeightRegions`).
    pub fn arena(&self, rank: usize, prefix: usize) -> Result<WeightArenaLayout> {
        ensure!(
            prefix < self.layers.len(),
            "Qwen4 MoE EXL3 Spark suffix {prefix}..{} is empty",
            self.layers.len()
        );
        let regions: Vec<(String, usize)> = self.layers[prefix..]
            .iter()
            .map(|layer| (layer.name.clone(), layer.arena_bytes))
            .collect();
        WeightArenaLayout::new(format!("qwen4moe:exl3.spark{rank}.weights"), regions)
    }

    fn mount_staging(&self, prefix: usize) -> (u64, u64) {
        self.layers[prefix..].iter().fold((0u64, 0u64), |(pinned, scratch), layer| {
            (pinned.max(layer.mount_pinned_bytes), scratch.max(layer.mount_read_scratch_bytes))
        })
    }

    fn push_validation(&self, prefix: usize) -> Result<u64> {
        self.layers[prefix..].iter().try_fold(0u64, |sum, layer| {
            sum.checked_add(layer.push_validation_bytes)
                .context("Qwen4 MoE EXL3 Spark push validation overflow")
        })
    }
}

/// Priced Spark-side EXL3 routed owners across all ranks of an even Spark world (`1, 2, 4`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exl3Spark {
    pub prefill_rows: usize,
    pub prefill_waves: usize,
    pub decode_rows: usize,
    pub mount_mode: MountMode,
    pub io: SparkIoBytes,
    pub ranks: Vec<Exl3SparkRank>,
}

/// One admitted Spark rank's EXL3 routed owners extracted fail-closed from `ResolvedPlan`,
/// reconciled 1-to-1 against `SparkAdmission` and live `ModelAdmissionResponse`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmittedSparkExl3 {
    pub rank: usize,
    pub arena_id: String,
    pub resident_bytes: u64,
    pub layers: Vec<usize>,
    pub workspace: SparkWorkspaceBytes,
    /// The routed prefill `workspace` is priced at, sealed into the workers' selection.
    pub fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Policy,
    pub io: SparkIoBytes,
    pub driver_overhead_bytes: u64,
    pub load_staging_bytes: u64,
}

/// The EXL3 routed owners of every coordinator rank (and optional Spark world) at one
/// bound row capacity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exl3Experts {
    pub codebook: cuteafd_loader_io::Exl3Codebook,
    /// The decoder tiers the catalog resolved (K4/K5 or K2/K3, MCG or MUL1):
    /// with the codebook they name the exl3-qwen4moe package ([`Self::package`]).
    pub tiers: Vec<usize>,
    /// The routed prefill policy the coordinator experts run: the requested one when the
    /// installed package ships A8 prefill programs, else exact (`rtx_onboard::exl3_routed_prefill`).
    pub fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Policy,
    /// The bound capacity: `max(prefill unit rows, decode rows)`.
    pub rows: usize,
    pub layers: usize,
    pub ranks: Vec<Exl3Rank>,
    /// Priced Spark-side EXL3 owners when `sparks > 0`; `None` for RTX-only layouts.
    pub spark: Option<Exl3Spark>,
    /// Native MTP's whole routed owner on rank 0 (draft stage 0: one region, rank 0's arena).
    pub mtp: Option<Exl3Rank>,
}

/// The admitted native MTP routed owner: its whole draft-stage arena and the backend
/// budget the shared executor admits (arena plus the `rtx-tp1` A16 workspace).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exl3MtpOwner {
    pub arena: WeightArenaLayout,
    pub budget: u64,
}

fn spark_location(rank: usize) -> Location {
    Location {
        device: Device::Spark(rank as u8),
        domain: Domain::Managed,
    }
}

fn owner_label(owner: cuteafd_core::ExecutionOwner) -> String {
    match owner {
        cuteafd_core::ExecutionOwner::Decode(0) => "decode".into(),
        cuteafd_core::ExecutionOwner::Decode(lane) => format!("decode{lane}"),
        cuteafd_core::ExecutionOwner::Prefill => "prefill".into(),
    }
}

impl Exl3Experts {
    /// The owners `gpus` coordinators hold for any onboarded prefix of `layers` routed layers of
    /// `catalog`'s EXL3 experts, sized from the package installed beside `manifest` (PROGRAMS.json).
    pub fn read(
        catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        manifest: Option<&std::path::Path>,
        layers: usize,
        gpus: usize,
        rows: usize,
        requested_fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Request,
    ) -> Result<Self> {
        let exl3 = catalog.exl3().context("Qwen4 MoE MC routed experts need EXL3 headers")?;
        let shape = catalog.routed_experts();
        ensure!(
            shape.geometry()?.same_shape(&cuteafd_core::ExpertGeometry::QWEN4_MOE),
            "Qwen4 MoE EXL3 experts must have the qwen4moe routed geometry"
        );
        ensure!(
            (1..=2).contains(&gpus) && layers > 0 && shape.first_layer == 0 && layers <= shape.layers,
            "Qwen4 MoE EXL3 experts need 1 or 2 RTX ranks over the routed prefix"
        );
        let fitq_prefill = cuteafd_loader_placement::placement::rtx_onboard::exl3_routed_prefill(
            catalog,
            manifest,
            gpus,
            requested_fitq_prefill,
        )?;
        let ranks = (0..gpus)
            .map(|rank| -> Result<Exl3Rank> {
                let regions = (0..layers)
                    .map(|layer| -> Result<(String, usize)> {
                        let name = if gpus == 1 {
                            format!("BackboneFull {{ layer: {layer} }}.0")
                        } else {
                            format!("BackboneTp2 {{ layer: {layer}, rank: {rank} }}.0")
                        };
                        Ok((
                            name,
                            exl3.residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(layer), gpus, rank)?
                                .device_arena_layout()?
                                .1,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let workspace = cuteafd_loader_placement::placement::rtx_onboard::exl3_workspace(
                    catalog,
                    manifest,
                    rows as u64,
                    gpus,
                    requested_fitq_prefill,
                )?;
                Ok(Exl3Rank { regions, workspace })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            codebook: exl3.codebook(),
            tiers: exl3.decoder_tiers().to_vec(),
            fitq_prefill,
            rows,
            layers,
            ranks,
            spark: None,
            mtp: None,
        })
    }

    /// Only the target chooses the decoder package. A compact view may also contain
    /// the MTP layer's EXL3 experts, always run whole on rank 0 using the A16 path.
    pub fn with_mtp(
        mut self,
        catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        manifest: Option<&std::path::Path>,
        enabled: bool,
    ) -> Result<Self> {
        if !enabled {
            return Ok(self);
        }
        let draft = catalog.exl3().context("missing Qwen4 MoE EXL3 catalog")?;
        ensure!(
            self.layers == catalog.routed_experts().layers
                && self.codebook == draft.codebook()
                && self.tiers == draft.decoder_tiers(),
            "Qwen4 MoE MTP catalog disagrees with target package"
        );
        let shape = catalog.routed_experts();
        ensure!(shape.draft_stages == 1 && shape.draft_experts == shape.experts,
            "Qwen4 MoE native MTP requires one full EXL3 draft stage; BF16 fused stacks require DFlash2 or off");
        for p in draft
            .projections
            .values()
            .filter(|p| p.name.starts_with("mtp.layers.0."))
        {
            ensure!(
                self.tiers.contains(&p.bits),
                "Qwen4 MoE MTP {} width t{} is not in {}",
                p.name,
                cuteafd_loader_io::formats::exl3_storage::bits_tag(p.bits),
                self.package()
            );
        }
        let residency = draft.residency(cuteafd_loader_placement::V41Exl3Layer::Dspark(0), 1, 0).context(
            "Qwen4 MoE native MTP needs compact EXL3 draft experts; BF16 fused stacks require DFlash2 or off")?;
        self.mtp = Some(Exl3Rank {
            regions: vec![(
                "Dspark { stage: 0 }.0".to_owned(),
                residency.device_arena_layout()?.1,
            )],
            workspace: cuteafd_loader_placement::placement::rtx_onboard::exl3_workspace_exact(
                catalog,
                manifest,
                self.rows as u64,
                1,
            )?,
        });
        Ok(self)
    }

    /// Price Spark-side EXL3 routed owners across `sparks` GB10 ranks at an even world (1, 2 or 4).
    /// When `sparks == 0`, leaves Spark owners unset. Refuses K2/K3 packages (#630) and uneven
    /// worlds (TP3) by name via `spark_serving_recipe`.
    #[allow(clippy::too_many_arguments)]
    pub fn with_sparks(
        mut self,
        catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        manifest: Option<&std::path::Path>,
        sparks: usize,
        prefill_rows: usize,
        prefill_waves: usize,
        decode_rows: usize,
        mount_mode: MountMode,
        requested_fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Request,
    ) -> Result<Self> {
        if sparks == 0 {
            self.spark = None;
            return Ok(self);
        }
        let shape = catalog.routed_experts();
        let geometry = shape.geometry()?;
        ensure!(
            geometry.same_shape(&cuteafd_core::ExpertGeometry::QWEN4_MOE),
            "Qwen4 MoE EXL3 Spark experts must have the qwen4moe routed geometry"
        );
        let package = self.package();
        let recipe = cuteafd_loader_placement::plan::experts_core::spark_serving_recipe(&package, shape.intermediate, sparks)
            .map_err(|refusal| anyhow::anyhow!("Qwen4 MoE MC Spark experts: {refusal}"))?;
        ensure!(
            recipe.stored_widths.len() == sparks
                && recipe.rule == cuteafd_core::tp_units::UnitRule::Contiguous,
            "Qwen4 MoE MC Spark experts require even contiguous worlds"
        );
        let bound_rows = prefill_rows.max(decode_rows);
        ensure!(
            bound_rows == self.rows,
            "Qwen4 MoE EXL3 Spark bound rows ({bound_rows}) differ from coordinator rows ({})",
            self.rows
        );
        let backend = cuteafd_loader_plan::plan::spark_executions::SparkBackend::Exl3(
            cuteafd_core::Exl3RowPolicy::for_geometry(geometry),
        );
        let executions = cuteafd_loader_plan::plan::spark_executions::admit_family(
            "qwen4_moe",
            &backend.exports(),
            Some(u32::try_from(decode_rows)?),
            u64::try_from(bound_rows)?,
            u64::try_from(prefill_waves)?,
        )?;
        let endpoint = cuteafd_core::SparkEndpoint {
            ring_depth: None,
            capacity: u32::try_from(bound_rows)?,
            ingress: cuteafd_core::SparkIngress::Bf16,
            partial_reply_bytes: None,
        };
        let core_rings = cuteafd_loader_plan::plan::layout::configured_spark_rings()?;
        let probe_working = SparkWorkingSet {
            rtx_layers: Vec::new(),
            spark_layers: vec![0],
            spark_ranks: sparks,
            prefill_lanes: 1,
        };
        let io = probe_working.rank_endpoints_io(0, geometry, &[endpoint], core_rings)?;

        let mut spark_ranks = Vec::with_capacity(sparks);
        for rank in 0..sparks {
            let width = u32::try_from(
                *recipe
                    .stored_widths
                    .get(rank)
                    .context("Qwen4 MoE EXL3 Spark rank outside recipe")?,
            )?;
            let mut layer_entries = Vec::with_capacity(self.layers);
            for layer in 0..self.layers {
                let plan = catalog.exl3_spark_residency(
                    cuteafd_loader_placement::V41Exl3Layer::Backbone(layer),
                    sparks,
                    rank,
                )?;
                ensure!(
                    plan.intermediate == width as usize && plan.unit_map.is_none(),
                    "Qwen4 MoE EXL3 Spark layer {layer} rank {rank} residency width ({}) differs from TP{sparks} width {width}",
                    plan.intermediate
                );
                let arena_bytes = plan.device_arena_layout()?.1;
                let load = SparkLoadInventory::exl3(catalog, std::slice::from_ref(&plan))?;
                let marker_count = plan
                    .loads
                    .iter()
                    .filter_map(|job| plan.trellis_marker(job).transpose())
                    .collect::<Result<Vec<_>>>()?
                    .len();
                let push_validation_bytes = u64::try_from(marker_count)?
                    .checked_mul(4)
                    .context("Qwen4 MoE EXL3 Spark validation bytes overflow")?;
                let name = if sparks == 1 {
                    format!("BackboneFull {{ layer: {layer} }}.0")
                } else {
                    format!("BackboneTp{sparks} {{ layer: {layer}, rank: {rank} }}.0")
                };
                layer_entries.push(Exl3SparkLayer {
                    name,
                    arena_bytes,
                    mount_pinned_bytes: load.pinned_staging_bytes(),
                    mount_read_scratch_bytes: load.host_read_scratch_bytes(),
                    push_validation_bytes,
                });
            }
            let mut owners = Vec::new();
            let mut fitq_prefill = None;
            let workspace = executions
                .workspace_bytes(|extent| -> Result<cuteafd_core::OwnerBytes> {
                    let (bytes, resolved) = cuteafd_loader_plan::plan::layout::spark_slots::catalog_owner_bytes_with(
                        catalog,
                        "qwen4_moe",
                        &probe_working,
                        rank,
                        extent,
                        requested_fitq_prefill,
                        manifest,
                    )?;
                    ensure!(
                        *fitq_prefill.get_or_insert(resolved) == resolved,
                        "Qwen4 MoE EXL3 Spark rank {rank} owners resolve different routed prefills"
                    );
                    let route_staging_bytes = bytes
                        .pinned_staging
                        .checked_mul(u64::from(extent.buffered_units))
                        .context("Qwen4 MoE EXL3 Spark route staging overflow")?;
                    owners.push(Exl3SparkOwner {
                        label: owner_label(extent.owner),
                        scratch_bytes: bytes.scratch,
                        io_bytes: bytes.io,
                        route_staging_bytes,
                    });
                    Ok(bytes)
                })?
                .context("Qwen4 MoE EXL3 Spark workspace overflow")?;
            spark_ranks.push(Exl3SparkRank {
                width,
                layers: layer_entries,
                owners,
                workspace,
                fitq_prefill: fitq_prefill.context("Qwen4 MoE EXL3 Spark rank has no execution owner")?,
            });
        }
        self.spark = Some(Exl3Spark {
            prefill_rows,
            prefill_waves,
            decode_rows,
            mount_mode,
            io,
            ranks: spark_ranks,
        });
        Ok(self)
    }

    /// The routed package these experts run, as the planner names it (`qwen4moe:exl3-k<tiers>[-mul1]`):
    /// the codebook and the routed width together, so K2/K3 never resolve to a K4 package.
    pub fn package(&self) -> String {
        self.codebook
            .package_name("qwen4moe", &self.tiers)
            .replacen("exl3-qwen4moe-", "qwen4moe:exl3-", 1)
    }

    fn workspace_id(rank: usize, name: &str) -> String {
        format!("qwen4moe:exl3.rtx{rank}.{name}")
    }

    fn workspace_allocations(&self, rank: usize) -> Vec<Allocation> {
        self.ranks[rank]
            .workspace
            .iter()
            .map(|(name, bytes)| {
                Allocation::buffer(
                    Self::workspace_id(rank, name),
                    Location::coordinator(rank as u8),
                    *bytes,
                    Lifetime::RESIDENT,
                    Category::Experts,
                    "EXL3 routed workspace",
                )
            })
            .collect()
    }

    fn mtp_workspace_allocations(mtp: &Exl3Rank) -> Vec<Allocation> {
        mtp.workspace
            .iter()
            .map(|(name, bytes)| {
                Allocation::buffer(
                    format!("qwen4moe:exl3.rtx0.mtp.{name}"),
                    Location::coordinator(0),
                    *bytes,
                    super::DRAFT,
                    Category::Drafter,
                    "EXL3 MTP workspace",
                )
            })
            .collect()
    }

    fn coordinator_components(&self, prefix: usize, maximum: u64) -> Result<Vec<Component>> {
        let mut owners = Vec::new();
        for (rank, owner) in self.ranks.iter().enumerate().filter(|_| prefix > 0) {
            owners.extend(cuteafd_loader_placement::placement::planner::weight_arena_components(
                &owner.arena(rank, prefix)?,
                Location::coordinator(rank as u8),
                Lifetime::RESIDENT,
                maximum,
                MemoryKind::Experts,
            )?);
            owners.extend(
                self.workspace_allocations(rank)
                    .into_iter()
                    .map(|allocation| {
                        let bytes = allocation.bytes;
                        Component::allocation(
                            allocation,
                            ByteCurve::fixed(bytes, maximum),
                            false,
                            maximum,
                        )
                    }),
            );
        }
        if let Some(mtp) = &self.mtp {
            owners.extend(cuteafd_loader_placement::placement::planner::weight_arena_components(
                &mtp.arena(0, 1)?,
                Location::coordinator(0),
                super::DRAFT,
                maximum,
                MemoryKind::DrafterWeights,
            )?);
            owners.extend(
                Self::mtp_workspace_allocations(mtp)
                    .into_iter()
                    .map(|allocation| {
                        let bytes = allocation.bytes;
                        Component::allocation(
                            allocation,
                            ByteCurve::fixed(bytes, maximum),
                            false,
                            maximum,
                        )
                    }),
            );
        }
        cuteafd_loader_placement::placement::planner::fixed_request_tails(&mut owners, maximum, &[])?;
        Ok(owners)
    }

    pub(super) fn extend(&self, c: &mut Contract, act: &Activation, prefix: usize) -> Result<()> {
        let maximum = c.maximum_pages;
        for mut owner in self.coordinator_components(prefix, maximum)? {
            owner.activation = act.clone();
            c.components.push(owner);
        }

        let Some(spark) = &self.spark else {
            return Ok(());
        };
        if prefix >= self.layers {
            return Ok(());
        }
        let load_life = Lifetime { first: Phase::Load, last: Phase::Load };
        for (rank, owner) in spark.ranks.iter().enumerate() {
            let location = spark_location(rank);
            let arena = owner.arena(rank, prefix)?;
            let arena_bytes = u64::try_from(arena.bytes())?;
            let push_alloc = |c: &mut Contract,
                              id: String,
                              group: &str,
                              category: Category,
                              lifetime: Lifetime,
                              bytes: u64| {
                if bytes == 0 {
                    return;
                }
                let alloc = Allocation::buffer(id, location, bytes, lifetime, category, group);
                let mut comp =
                    Component::allocation(alloc, ByteCurve::fixed(bytes, maximum), false, maximum);
                comp.activation = act.clone();
                c.components.push(comp);
            };
            // 1. Packed EXL3 weight arena (`Lifetime::RESIDENT`, Load..Growth).
            push_alloc(
                c,
                arena.id().to_owned(),
                "weight arena",
                Category::Experts,
                Lifetime::RESIDENT,
                arena_bytes,
            );
            // 2. Arena driver page tables (`Lifetime::RESIDENT`, `Sm121Arena` 48 B / 4 KiB page,
            // matching worker `spark_runtime_headroom` and preventing duplicate legacy rows in
            // `charge_spark_runtime`).
            if arena_bytes > 0 {
                c.components.push(Component {
                    activation: act.clone(),
                    bytes: ByteCurve::fixed(arena_bytes, maximum),
                    kind: ComponentKind::DriverPageTables {
                        model: DriverPageTableModel::Sm121Arena,
                        location,
                        lifetime: Lifetime::RESIDENT,
                        backing: arena.id().to_owned(),
                    },
                });
            }
            // 3. Load-phase staging (`Phase::Load` only; retired before serving).
            match spark.mount_mode {
                MountMode::DirectMount => {
                    let (pinned, read_scratch) = owner.mount_staging(prefix);
                    push_alloc(
                        c,
                        format!("qwen4moe:exl3.mount.target.spark{rank}.pinned"),
                        "EXL3 Spark mount pinned staging",
                        Category::Staging,
                        load_life,
                        pinned,
                    );
                    push_alloc(
                        c,
                        format!("qwen4moe:exl3.mount.target.spark{rank}.read_scratch"),
                        "EXL3 Spark mount read scratch",
                        Category::Staging,
                        load_life,
                        read_scratch,
                    );
                }
                MountMode::PushGroup => {
                    let validation = owner.push_validation(prefix)?;
                    push_alloc(
                        c,
                        format!("qwen4moe:exl3.push.target.spark{rank}.ring"),
                        "expert push receive ring",
                        Category::Staging,
                        load_life,
                        PUSH_RING_STAGING_BYTES,
                    );
                    push_alloc(
                        c,
                        format!("qwen4moe:exl3.push.target.spark{rank}.validation"),
                        "expert push validation",
                        Category::Staging,
                        load_life,
                        validation,
                    );
                }
            }
            // 4. Serving execution owners (`Lifetime::TARGET`, PostTargetKv..Growth).
            for slot in &owner.owners {
                push_alloc(
                    c,
                    format!("qwen4moe:exl3.spark{rank}.{}.scratch", slot.label),
                    "EXL3 Spark execution workspace",
                    Category::Workspace,
                    Lifetime::TARGET,
                    slot.scratch_bytes,
                );
                push_alloc(
                    c,
                    format!("qwen4moe:exl3.spark{rank}.{}.io", slot.label),
                    "EXL3 Spark execution I/O",
                    Category::Transport,
                    Lifetime::TARGET,
                    slot.io_bytes,
                );
                push_alloc(
                    c,
                    format!("qwen4moe:exl3.spark{rank}.{}.route_staging", slot.label),
                    "EXL3 Spark route staging",
                    Category::Staging,
                    Lifetime::TARGET,
                    slot.route_staging_bytes,
                );
            }
            // 5. Serving worker transport (`Lifetime::TARGET`, PostTargetKv..Growth).
            for (suffix, group, bytes) in [
                ("rdma-rings", "EXL3 Spark RDMA rings", spark.io.mapped_rings),
                ("host-exchange", "EXL3 Spark host exchange", spark.io.host_exchange),
                ("row-indices", "EXL3 Spark row indices", spark.io.row_indices),
                ("endpoint-staging", "EXL3 Spark endpoint staging", spark.io.endpoint_staging),
            ] {
                push_alloc(
                    c,
                    format!("qwen4moe:exl3.spark{rank}.{suffix}"),
                    group,
                    Category::Transport,
                    Lifetime::TARGET,
                    bytes,
                );
            }
        }
        Ok(())
    }

    /// Compare physical requests separately from payload allocations. A tail may
    /// have zero measured padding and still needs the exact backing and request list.
    fn check_ledger(&self, facts: &cuteafd_loader_placement::placement::planner::Facts, prefix: usize) -> Result<()> {
        let owned =
            |id: &str| id.starts_with("experts.exl3.") || id.starts_with("qwen4moe:exl3.rtx");
        let mut allocations = BTreeMap::new();
        let mut tails = BTreeMap::new();
        for component in self.coordinator_components(prefix, 1)? {
            match component.kind {
                ComponentKind::Allocation { template: a, .. } if a.view.is_none() => {
                    ensure!(
                        allocations
                            .insert((a.location, a.id), (a.bytes, a.lifetime, a.category))
                            .is_none(),
                        "duplicate EXL3 request"
                    );
                }
                ComponentKind::AllocationGranularity(g) => {
                    ensure!(
                        tails.insert((g.location, g.id.clone()), g).is_none(),
                        "duplicate EXL3 physical tail"
                    );
                }
                _ => {}
            }
        }
        for a in facts
            .allocations
            .iter()
            .filter(|a| a.view.is_none() && owned(&a.id))
        {
            ensure!(
                allocations.remove(&(a.location, a.id.clone()))
                    == Some((a.bytes, a.lifetime, a.category)),
                "Qwen4 MoE solved ledger carries unexpected EXL3 owner {} at {:?}",
                a.id,
                a.location
            );
        }
        ensure!(
            allocations.is_empty(),
            "missing EXL3 owners: {:?}",
            allocations.keys()
        );
        for g in facts
            .allocation_granularity
            .iter()
            .filter(|g| owned(&g.id) || g.backings.iter().any(|b| owned(&b.backing)))
        {
            ensure!(
                tails.remove(&(g.location, g.id.clone())).as_ref() == Some(g),
                "Qwen4 MoE solved ledger carries unexpected EXL3 physical tail {}",
                g.id
            );
        }
        ensure!(
            tails.is_empty(),
            "missing EXL3 physical tails: {:?}",
            tails.keys()
        );
        Ok(())
    }

    pub(super) fn admitted(
        &self,
        solved: &ResolvedPlan,
        prefix: usize,
    ) -> Result<(ExpertCandidate, Option<Exl3MtpOwner>)> {
        ensure!(
            prefix <= self.layers,
            "Qwen4 MoE EXL3 prefix {prefix} exceeds the {} routed layers",
            self.layers
        );
        self.check_ledger(&solved.facts, prefix)?;
        let mtp = self
            .mtp
            .as_ref()
            .map(|mtp| -> Result<Exl3MtpOwner> {
                let arena = mtp.arena(0, 1)?;
                let budget = Self::mtp_workspace_allocations(mtp)
                    .iter()
                    .try_fold(arena.bytes() as u64, |sum, allocation| {
                        sum.checked_add(allocation.bytes)
                    })
                    .context("Qwen4 MoE EXL3 MTP backend overflow")?;
                Ok(Exl3MtpOwner { arena, budget })
            })
            .transpose()?;
        if prefix == 0 {
            return Ok((
                ExpertCandidate {
                    layers: Vec::new(),
                    arenas: Vec::new(),
                    workspace: Vec::new(),
                    backend_bytes: vec![0; self.ranks.len()],
                },
                mtp,
            ));
        }
        let mut arenas = Vec::with_capacity(self.ranks.len());
        let mut backend_bytes = Vec::with_capacity(self.ranks.len());
        let mut workspace = Vec::new();
        for (rank, owner) in self.ranks.iter().enumerate() {
            let arena = owner.arena(rank, prefix)?;
            let mut bytes = arena.bytes() as u64;
            for allocation in self.workspace_allocations(rank) {
                bytes = bytes
                    .checked_add(allocation.bytes)
                    .context("Qwen4 MoE EXL3 backend overflow")?;
                workspace.push(allocation);
            }
            backend_bytes.push(bytes);
            arenas.push((rank, arena));
        }
        Ok((
            ExpertCandidate {
                layers: (0..prefix).collect(),
                arenas,
                workspace,
                backend_bytes,
            },
            mtp,
        ))
    }

    /// Fail-closed: verify every Spark rank's EXL3 weight arena, driver overhead, load staging,
    /// execution owners (`decode` + `prefill`), and worker transport against the solved `facts`.
    pub(super) fn admitted_spark(
        &self,
        facts: &cuteafd_loader_placement::placement::planner::Facts,
        prefix: usize,
    ) -> Result<Vec<AdmittedSparkExl3>> {
        ensure!(
            prefix <= self.layers,
            "Qwen4 MoE EXL3 prefix {prefix} exceeds the {} routed layers",
            self.layers
        );
        let Some(spark) = &self.spark else {
            return Ok(Vec::new());
        };
        if prefix == self.layers {
            let leaked = facts
                .allocations
                .iter()
                .filter(|a| {
                    a.view.is_none()
                        && matches!(a.location.device, Device::Spark(_))
                        && a.id.starts_with("qwen4moe:exl3.")
                })
                .count();
            let leaked_tables = facts
                .driver_page_tables
                .iter()
                .filter(|m| {
                    matches!(m.location.device, Device::Spark(_))
                        && m.backing.starts_with("qwen4moe:exl3.")
                })
                .count();
            ensure!(
                leaked == 0 && leaked_tables == 0,
                "Qwen4 MoE EXL3 fully-onboarded ledger unexpectedly retains {leaked} Spark owners and {leaked_tables} driver page tables"
            );
            return Ok(Vec::new());
        }
        let find_unique = |id: &str, location: Location, lifetime: Lifetime| -> Result<u64> {
            let matches: Vec<_> = facts
                .allocations
                .iter()
                .filter(|a| {
                    a.view.is_none() && a.id == id && a.location == location && a.lifetime == lifetime
                })
                .collect();
            ensure!(
                matches.len() == 1,
                "Qwen4 MoE solved ledger expected 1 Spark EXL3 owner for {id} at {location:?}/{lifetime:?}, found {}",
                matches.len()
            );
            Ok(matches[0].bytes)
        };
        let load_life = Lifetime { first: Phase::Load, last: Phase::Load };
        let mut admitted = Vec::with_capacity(spark.ranks.len());
        for (rank, owner) in spark.ranks.iter().enumerate() {
            let location = spark_location(rank);
            let arena = owner.arena(rank, prefix)?;
            let expected_resident = u64::try_from(arena.bytes())?;
            let resident_bytes = find_unique(arena.id(), location, Lifetime::RESIDENT)?;
            ensure!(
                resident_bytes == expected_resident,
                "Qwen4 MoE EXL3 Spark rank {rank} arena bytes ({resident_bytes}) differ from {expected_resident}"
            );
            let expected_overhead =
                cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(expected_resident);
            if expected_resident > 0 {
                let tables: Vec<_> = facts
                    .driver_page_tables
                    .iter()
                    .filter(|m| {
                        m.location == location
                            && m.lifetime == Lifetime::RESIDENT
                            && m.model == DriverPageTableModel::Sm121Arena
                            && m.backing == arena.id()
                    })
                    .collect();
                ensure!(
                    tables.len() == 1
                        && tables[0].mapped_bytes == expected_resident
                        && tables[0].bytes() == expected_overhead,
                    "Qwen4 MoE EXL3 Spark rank {rank} driver page tables differ from admitted ledger"
                );
            }
            let load_staging_bytes = match spark.mount_mode {
                MountMode::DirectMount => {
                    let (expected_pinned, expected_scratch) = owner.mount_staging(prefix);
                    let pinned = if expected_pinned > 0 {
                        find_unique(
                            &format!("qwen4moe:exl3.mount.target.spark{rank}.pinned"),
                            location,
                            load_life,
                        )?
                    } else {
                        0
                    };
                    let scratch = if expected_scratch > 0 {
                        find_unique(
                            &format!("qwen4moe:exl3.mount.target.spark{rank}.read_scratch"),
                            location,
                            load_life,
                        )?
                    } else {
                        0
                    };
                    ensure!(
                        pinned == expected_pinned && scratch == expected_scratch,
                        "Qwen4 MoE EXL3 Spark rank {rank} mount staging differs from admission"
                    );
                    pinned
                        .checked_add(scratch)
                        .context("Qwen4 MoE EXL3 Spark mount staging overflow")?
                }
                MountMode::PushGroup => {
                    let expected_validation = owner.push_validation(prefix)?;
                    let ring = find_unique(
                        &format!("qwen4moe:exl3.push.target.spark{rank}.ring"),
                        location,
                        load_life,
                    )?;
                    let validation = if expected_validation > 0 {
                        find_unique(
                            &format!("qwen4moe:exl3.push.target.spark{rank}.validation"),
                            location,
                            load_life,
                        )?
                    } else {
                        0
                    };
                    ensure!(
                        ring == PUSH_RING_STAGING_BYTES && validation == expected_validation,
                        "Qwen4 MoE EXL3 Spark rank {rank} push staging differs from admission"
                    );
                    ring.checked_add(validation)
                        .context("Qwen4 MoE EXL3 Spark push staging overflow")?
                }
            };
            let mut device_bytes = 0u64;
            let mut pinned_bytes = 0u64;
            for slot in &owner.owners {
                let scratch = find_unique(
                    &format!("qwen4moe:exl3.spark{rank}.{}.scratch", slot.label),
                    location,
                    Lifetime::TARGET,
                )?;
                let io = find_unique(
                    &format!("qwen4moe:exl3.spark{rank}.{}.io", slot.label),
                    location,
                    Lifetime::TARGET,
                )?;
                let staging = find_unique(
                    &format!("qwen4moe:exl3.spark{rank}.{}.route_staging", slot.label),
                    location,
                    Lifetime::TARGET,
                )?;
                ensure!(
                    scratch == slot.scratch_bytes
                        && io == slot.io_bytes
                        && staging == slot.route_staging_bytes,
                    "Qwen4 MoE EXL3 Spark rank {rank} {} owner differs from admission",
                    slot.label
                );
                device_bytes = device_bytes
                    .checked_add(scratch)
                    .and_then(|sum| sum.checked_add(io))
                    .context("Qwen4 MoE EXL3 Spark workspace overflow")?;
                pinned_bytes = pinned_bytes
                    .checked_add(staging)
                    .context("Qwen4 MoE EXL3 Spark route staging overflow")?;
            }
            ensure!(
                device_bytes == owner.workspace.device_bytes
                    && pinned_bytes == owner.workspace.pinned_bytes,
                "Qwen4 MoE EXL3 Spark rank {rank} admitted execution owners ({device_bytes}, {pinned_bytes}) differ from priced ({}, {})",
                owner.workspace.device_bytes,
                owner.workspace.pinned_bytes
            );
            for (suffix, expected) in [
                ("rdma-rings", spark.io.mapped_rings),
                ("host-exchange", spark.io.host_exchange),
                ("row-indices", spark.io.row_indices),
                ("endpoint-staging", spark.io.endpoint_staging),
            ] {
                if expected == 0 {
                    continue;
                }
                let actual = find_unique(
                    &format!("qwen4moe:exl3.spark{rank}.{suffix}"),
                    location,
                    Lifetime::TARGET,
                )?;
                ensure!(
                    actual == expected,
                    "Qwen4 MoE EXL3 Spark rank {rank} {suffix} ({actual}) differs from {expected}"
                );
            }
            admitted.push(AdmittedSparkExl3 {
                rank,
                arena_id: arena.id().to_owned(),
                resident_bytes,
                layers: (prefix..self.layers).collect(),
                workspace: owner.workspace,
                fitq_prefill: owner.fitq_prefill,
                io: spark.io,
                driver_overhead_bytes: expected_overhead,
                load_staging_bytes,
            });
        }
        Ok(admitted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::{placement::planner::PhaseOrder, placement::planner::PrefillShape, placement::planner::Variable};
    use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};

    #[test]
    fn qwen4_moe_mtp_refuses_mixed_package() -> Result<()> {
        let dir = tempfile::tempdir()?;
        crate::plan::testing::write_qwen4_moe_mc_snapshot_uncached(dir.path(), "mcg", 2, Some(4));
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(&CheckpointView::select(
            dir.path(),
            CoreView::K8Compact,
        )?, crate::FAMILIES)?;
        let kit = tempfile::tempdir()?;
        let manifest = kit.path().join("PROGRAMS.json");
        crate::plan::testing::install_qwen4_moe_exl3_rtx_package(&manifest, "mcg", [2, 3]);
        let mut target = Exl3Experts::read(&catalog, Some(&manifest), 40, 1, 2048, Default::default())?;
        let err = target.clone().with_mtp(&catalog, Some(&manifest), true).unwrap_err();
        assert!(err.to_string().contains("width t4 is not in qwen4moe:exl3-k23"), "{err}");
        target.codebook = cuteafd_loader_io::Exl3Codebook::Mul1;
        let err = target.with_mtp(&catalog, Some(&manifest), true).unwrap_err();
        assert!(err.to_string().contains("catalog disagrees with target package"), "{err}");
        Ok(())
    }

    #[test]
    fn qwen4_moe_mtp_stays_local_with_spark_suffix() -> Result<()> {
        let dir = tempfile::tempdir()?;
        crate::plan::testing::write_qwen4_moe_mc_snapshot_with_drafter(dir.path(), "mcg", 4);
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(&CheckpointView::select(
            dir.path(),
            CoreView::K8Compact,
        )?, crate::FAMILIES)?;
        let kit = tempfile::tempdir()?;
        let manifest = kit.path().join("PROGRAMS.json");
        crate::plan::testing::install_qwen4_moe_exl3_rtx_package(&manifest, "mcg", [4, 5]);
        let both = Exl3Experts::read(&catalog, Some(&manifest), 40, 2, 2048, Default::default())?
            .with_mtp(&catalog, Some(&manifest), true)?
            .with_sparks(&catalog, Some(&manifest), 2, 2048, 1, 64, MountMode::DirectMount, Default::default())?;
        for prefix in [0, 20] {
            let mut contract = Contract {
                phase_order: PhaseOrder::TARGET_THEN_DRAFT,
                spark_reply_formats: None,
                resident_weight_limit: None,
                page_rows: 256,
                pool_page_multiple: 1,
                maximum_pages: 16,
                gpus: 2,
                variables: vec![
                    Variable::Prefill(vec![PrefillShape { rows: 2048, waves: 1 }]),
                    Variable::Lanes(vec![1]),
                ],
                requires: vec![],
                components: vec![],
            };
            both.extend(&mut contract, &Activation::always(), prefix)?;
            let facts = contract.facts(&[0, 0], 8)?;
            both.check_ledger(&facts, prefix)?;
            assert!(facts.allocations.iter().any(|a| a.category == Category::Drafter));
            for a in &facts.allocations {
                if a.category == Category::Drafter || a.id.contains(".mtp.") {
                    assert_eq!(a.location.device, Device::Coordinator(0), "{}", a.id);
                }
            }
            for rank in 0..2 {
                assert!(facts.allocations.iter().any(|a| a.location == spark_location(rank)
                    && a.category == Category::Experts && a.bytes > 0));
            }
        }
        Ok(())
    }

    /// The rank list a launch seals its selection from (#830) carries the prefill mode each rank was
    /// priced at, beside that mode's workspace.
    #[test]
    fn admitted_spark_ranks_carry_the_prefill_they_were_priced_at() -> Result<()> {
        use cuteafd_loader_placement::plan::fitq_prefill::{Policy, Request};
        let dir = tempfile::tempdir()?;
        crate::plan::testing::write_qwen4_moe_mc_snapshot(dir.path(), "mul1", 4);
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(
            &CheckpointView::select(dir.path(), CoreView::Original)?, crate::FAMILIES)?;
        let kit = tempfile::tempdir()?;
        let manifest = kit.path().join("PROGRAMS.json");
        // Install only TP1 locally. TP2 must resolve both A16 and INT8 from the Spark census.
        crate::plan::testing::install_qwen4_moe_exl3_exports(
            &manifest, cuteafd_loader_io::Exl3Codebook::Mul1, [4, 5], true);
        let requested = "rtx:int8".parse::<Request>().map_err(anyhow::Error::msg)?;
        requested.check_checkpoint(dir.path(), "qwen4_moe", Some(cuteafd_loader_io::Exl3Codebook::Mul1))?;
        let mut workspaces = Vec::new();
        for (request, policy) in [(Request::Auto, Policy::Exact), (Request::Exact, Policy::Exact), (requested, Policy::Int8)] {
            let experts = Exl3Experts::read(&catalog, Some(&manifest), 40, 1, 2048, request)?
                .with_sparks(&catalog, Some(&manifest), 2, 2048, 1, 64, MountMode::DirectMount, request)?;
            let mut contract = Contract {
                phase_order: PhaseOrder::TARGET_THEN_DRAFT,
                spark_reply_formats: None,
                resident_weight_limit: None,
                page_rows: 256,
                pool_page_multiple: 1,
                maximum_pages: 16,
                gpus: 1,
                variables: vec![
                    Variable::Prefill(vec![PrefillShape { rows: 2048, waves: 1 }]),
                    Variable::Lanes(vec![1]),
                ],
                requires: vec![],
                components: vec![],
            };
            experts.extend(&mut contract, &Activation::always(), 0)?;
            let ranks = experts.admitted_spark(&contract.facts(&[0, 0], 8)?, 0)?;
            assert_eq!(ranks.iter().map(|rank| rank.fitq_prefill).collect::<Vec<_>>(), [policy; 2]);
            workspaces.push(ranks.iter().map(|rank| rank.workspace.device_bytes).collect::<Vec<_>>());
        }
        // The native INT8 and A16 programs leave the same FP16 FC2 rows for the sum.
        assert_eq!(workspaces[0], workspaces[1]);
        assert_eq!(workspaces[0], workspaces[2]);

        // Keep the installed RTX programs, but force Spark planning through the SM121 census
        // even for TP1, which has a local package in this fixture.
        for (world, width) in [(1, 512), (4, 128)] {
            let experts = Exl3Experts::read(&catalog, Some(&manifest), 40, 1, 2048, requested)?
                .with_sparks(&catalog, None, world, 2048, 1, 64, MountMode::DirectMount, requested)?;
            let ranks = &experts.spark.as_ref().unwrap().ranks;
            assert_eq!(ranks.len(), world);
            for rank in ranks {
                assert_eq!(rank.width, width);
                assert_eq!(rank.fitq_prefill, Policy::Int8);
            }
        }

        // Missing installed programs must still fail, even when a matching INT8 census exists.
        let rank = kit.path().join("exl3/exl3-qwen4moe-k45-mul1/tp1-rank0");
        for entry in std::fs::read_dir(rank)? {
            let entry = entry?;
            if entry.file_name().to_string_lossy().ends_with("-a8") {
                std::fs::remove_dir_all(entry.path())?;
            }
        }
        let rtx = Exl3Experts::read(&catalog, Some(&manifest), 40, 1, 2048, requested)?;
        let error = rtx.with_sparks(&catalog, Some(&manifest), 1, 2048, 1, 64, MountMode::DirectMount, requested)
            .err().expect("accepted Spark MUL1 INT8 prefill without programs");
        let reason = format!("{error:#}");
        assert!(reason.contains(&catalog.model_name()) && reason.contains("the MUL1 expert package this layout runs has none"),
            "{reason}");
        Ok(())
    }

    #[test]
    fn qwen4_moe_mtp_checks_payloads_and_physical_requests() -> Result<()> {
        let dir = tempfile::tempdir()?;
        crate::plan::testing::write_qwen4_moe_mc_snapshot_with_drafter(dir.path(), "mcg", 2);
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(&CheckpointView::select(
            dir.path(),
            CoreView::K8Compact,
        )?, crate::FAMILIES)?;
        let kit = tempfile::tempdir()?;
        let manifest = kit.path().join("PROGRAMS.json");
        crate::plan::testing::install_qwen4_moe_exl3_rtx_package(&manifest, "mcg", [2, 3]);
        for gpus in [1, 2] {
            let target = Exl3Experts::read(
                &catalog,
                Some(&manifest),
                40,
                gpus,
                2048,
                Default::default(),
            )?;
            let both = target.clone().with_mtp(&catalog, Some(&manifest), true)?;
            let id = both.mtp.as_ref().unwrap().arena(0, 1)?.id().to_owned();
            let contract = Contract {
                phase_order: PhaseOrder::TARGET_THEN_DRAFT,
                spark_reply_formats: None,
                resident_weight_limit: None,
                page_rows: 256,
                pool_page_multiple: 1,
                maximum_pages: 16,
                gpus,
                variables: vec![
                    Variable::Prefill(vec![PrefillShape { rows: 2048, waves: 1 }]),
                    Variable::Lanes(vec![1]),
                ],
                requires: vec![],
                components: both.coordinator_components(40, 16)?,
            };
            let facts = contract.facts(&[0, 0], 8)?;
            both.check_ledger(&facts, 40)?;
            assert!(target.check_ledger(&facts, 40).is_err());
            assert!(both.check_ledger(&facts, 39).is_err());
            let index = facts
                .allocation_granularity
                .iter()
                .position(|g| g.id == format!("{id}.tail"))
                .unwrap();
            for mutation in 0..9 {
                let mut bad = facts.clone();
                let tails = &mut bad.allocation_granularity;
                match mutation {
                    0 => {
                        tails.remove(index);
                    }
                    1 => tails.push(tails[index].clone()),
                    2 => tails[index].location = Location::coordinator(1),
                    3 => tails[index].lifetime = Lifetime::RESIDENT,
                    4 => tails[index].backings[0].requests[0] -= 1,
                    5 => tails[index].backings[0].backing.push_str(".foreign"),
                    6 => tails[index].id.push_str(".foreign"),
                    7 => bad.allocations.retain(|a| a.id != id),
                    _ => {
                        bad.allocations
                            .iter_mut()
                            .find(|a| a.id == id)
                            .unwrap()
                            .bytes -= 1
                    }
                }
                assert!(both.check_ledger(&bad, 40).is_err(), "mutation {mutation}");
            }
        }
        Ok(())
    }
}
