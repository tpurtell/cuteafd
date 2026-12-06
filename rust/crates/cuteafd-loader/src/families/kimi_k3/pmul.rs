//! Source-bound role programs and the rank-specific Kimi PMUL1x memory owners.
use crate::{
    placement::{Bytes2, SparkBudgetInventory, SparkLoadOwners, SparkWorkingSet},
    plan::exlr8::{pmul1x::Pmul1xCatalog, residency::pmul1x::PmulRankData},
    OfficialV41Catalog,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{ExpertGeometry, SparkEndpoint, SparkRings};
use cuteafd_ffi::pmul1x::{Role, RolePrograms, Schedule, Workspace};
use std::path::Path;

/// The coordinator package stores the worker's actual union beside its own.
/// Workers validate their local SM121 union directly and report its seal.
pub fn programs(path: &Path, role: Role) -> Result<RolePrograms> {
    let primary = crate::plan::checkpoint::read_json(path)?;
    let manifest = if role == Role::Spark && primary["capability"] == serde_json::json!([12, 0]) {
        crate::plan::checkpoint::read_json(&path.with_file_name("PROGRAMS.spark.json"))?
    } else {
        primary
    };
    let programs = RolePrograms::from_manifest(&manifest, role)?;
    if role == Role::Rtx {
        super::validate_expert_frontend(&manifest)?;
    }
    Ok(programs)
}

/// Identity of the validated SM120 coordinator and its exact SM121 companion.
#[derive(Clone, Debug, serde::Serialize)]
pub struct DeploymentRoles {
    pub coordinator_seal: String,
    pub spark_seal: String,
    pub spark_manifest_sha256: String,
}

pub(crate) fn deployment_programs(path: &Path) -> Result<(RolePrograms, RolePrograms, DeploymentRoles)> {
    use sha2::{Digest, Sha256};
    let coordinator = programs(path, Role::Rtx)?;
    let companion = path.with_file_name("PROGRAMS.spark.json");
    let bytes = std::fs::read(&companion).with_context(|| format!("reading {}", companion.display()))?;
    let worker = RolePrograms::from_manifest(&serde_json::from_slice(&bytes)?, Role::Spark)?;
    let roles = DeploymentRoles {
        coordinator_seal: coordinator.seal().to_owned(),
        spark_seal: worker.seal().to_owned(),
        spark_manifest_sha256: format!("{:x}", Sha256::digest(&bytes)),
    };
    Ok((coordinator, worker, roles))
}

/// Three distinct device allocations retained by each active local expert lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RtxBuffers {
    pub decode: usize,
    pub prefill: usize,
    pub output: usize,
}
impl RtxBuffers {
    pub fn new(unit_limit: usize, prefill_rows: usize, decode_rows: usize) -> Result<Self> {
        ensure!(
            (1..=4096).contains(&prefill_rows) && (1..=128).contains(&decode_rows),
            "PMUL1x RTX caller row extent outside ABI"
        );
        Ok(Self {
            decode: Workspace::new(Schedule::Decode, unit_limit)?.bytes,
            prefill: Workspace::new(Schedule::Prefill, unit_limit)?.bytes,
            output: prefill_rows
                .max(decode_rows)
                .checked_mul(Role::Rtx.output_row_bytes())
                .context("PMUL1x RTX output overflow")?,
        })
    }
    pub fn bytes(self) -> Result<usize> {
        self.decode
            .checked_add(self.prefill)
            .and_then(|sum| sum.checked_add(self.output))
            .context("PMUL1x RTX lane workspace overflow")
    }
    pub fn owners(self) -> [(&'static str, usize); 3] {
        [
            ("decode scratch", self.decode),
            ("prefill scratch", self.prefill),
            ("F32 token partials", self.output),
        ]
    }
}

pub fn rtx_workspace(unit_limit: usize, prefill_rows: usize, decode_rows: usize) -> Result<usize> {
    RtxBuffers::new(unit_limit, prefill_rows, decode_rows)?.bytes()
}

pub fn rtx_costs(
    catalog: &OfficialV41Catalog,
    layers: usize,
    ranks: usize,
) -> Result<Vec<Vec<Bytes2>>> {
    ensure!(
        catalog.pmul1x().is_some() && matches!(ranks, 1 | 2),
        "Kimi PMUL1x RTX census requires native TP1/TP2"
    );
    let shape = catalog.routed_experts();
    ensure!(
        layers <= shape.layers && layers > shape.first_layer,
        "PMUL1x RTX layer prefix outside catalog"
    );
    (0..layers)
        .map(|layer| {
            (0..ranks)
                .map(|rank| {
                    if layer < shape.first_layer {
                        return Ok(Bytes2::default());
                    }
                    let layout = PmulRankData::layout(layer, ranks, rank)?;
                    Ok(Bytes2 {
                        resident: u64::try_from(layout.resident_bytes())?,
                        staging: 0,
                    })
                })
                .collect()
        })
        .collect()
}

/// Source metadata on the ready Spark consists of the local program seal and
/// the three string payloads in its published rank slice.
fn layer_host_owners(
    source: &Pmul1xCatalog,
    programs: &RolePrograms,
    layout: &crate::plan::exlr8::residency::pmul1x::PmulRankLayout,
) -> Result<(usize, usize)> {
    ensure!(
        programs.role() == Role::Spark,
        "PMUL1x Spark source census requires worker programs"
    );
    let retained = programs.seal().len() * 2
        + source.identity().len()
        + layout.unit_map().fingerprint().capacity();
    Ok((retained, source.mount_budget(layout)?.host_peak()?))
}

fn mount_owners(layers: &[(usize, usize)], rank: usize) -> Result<SparkLoadOwners> {
    if layers.is_empty() {
        return Ok(SparkLoadOwners::default());
    }
    let mut peak = 0usize;
    let mut retained = 0usize;
    for index in crate::push_load::rank_load_order(layers.len(), rank) {
        let (ready, load) = layers[index];
        peak = peak.max(
            retained
                .checked_add(load)
                .context("PMUL1x mounted source peak overflow")?,
        );
        retained = retained
            .checked_add(ready)
            .context("PMUL1x retained metadata overflow")?;
    }
    Ok(SparkLoadOwners {
        metadata: retained.try_into()?,
        load_peak: peak.max(retained).try_into()?,
        source: "PMUL1x mount index, rank descriptors and upload buffers",
    })
}

/// One selected worker's image and source high-water marks, shared by the
/// placement solver and physical preflight before that worker allocates.
pub struct SparkRankSource {
    pub images: Vec<u64>,
    pub unit_limit: usize,
    pub suffixes: Vec<SparkLoadOwners>,
}

pub fn spark_rank_source(
    source: &Pmul1xCatalog,
    programs: &RolePrograms,
    layers: &[usize],
    world: usize,
    rank: usize,
    push: bool,
) -> Result<SparkRankSource> {
    let mut unit_limit = 0;
    let mut host = Vec::with_capacity(layers.len());
    let mut images = Vec::with_capacity(layers.len());
    for &layer in layers {
        let layout = PmulRankData::layout(layer, world, rank)?;
        host.push(layer_host_owners(source, programs, &layout)?);
        unit_limit = unit_limit.max(layout.unit_limit());
        images.push(u64::try_from(layout.resident_bytes())?);
    }
    let suffixes = if push {
        let peaks = crate::push_load::builder::pmul_rank_push_peaks(source, layers, world, rank)?;
        ensure!(
            peaks.len() == host.len() + 1 && peaks.last() == Some(&0),
            "PMUL1x push census misses a suffix"
        );
        let mut retained = 0usize;
        let mut owners = vec![SparkLoadOwners::default(); peaks.len()];
        for index in (0..host.len()).rev() {
            retained = retained
                .checked_add(host[index].0)
                .context("PMUL1x retained metadata overflow")?;
            owners[index] = SparkLoadOwners {
                metadata: retained.try_into()?,
                load_peak: peaks[index].max(retained).try_into()?,
                source: "PMUL1x SparkNest rank plan, receive ring and relocation",
            };
        }
        owners
    } else {
        (0..=host.len())
            .map(|start| mount_owners(&host[start..], rank))
            .collect::<Result<_>>()?
    };
    Ok(SparkRankSource {
        images,
        unit_limit,
        suffixes,
    })
}

pub fn uses_push(snapshot: &Path) -> Result<bool> {
    Ok(
        crate::push_load::required_namespace(snapshot, crate::push_load::namespace(snapshot))?
            .is_some(),
    )
}

/// Host owners for each local routed prefix. Direct mount constructs one
/// rank at a time. The SparkNest receiver's registered ring shares its rank
/// with the core, while post-Done descriptor relocation reuses its lifetime.
/// Recorded core transforms and producer plans are checked at group creation.
pub fn coordinator_host(
    catalog: &OfficialV41Catalog,
    ranks: usize,
    layers: &[usize],
) -> Result<Vec<SparkLoadOwners>> {
    use cuteafd_ffi::push_ring::{DEFAULT_SLOTS, DEFAULT_SLOT_BYTES};
    let source = catalog
        .pmul1x()
        .context("PMUL1x coordinator source census")?;
    ensure!(matches!(ranks, 1 | 2), "PMUL1x coordinator rank count");
    let push = uses_push(catalog.snapshot())?;
    let mut result = vec![SparkLoadOwners::default(); layers.len() + 1];
    for rank in 0..ranks {
        let ring = DEFAULT_SLOTS * DEFAULT_SLOT_BYTES;
        let mut loads = Vec::new();
        let mut tables = 0usize;
        let mut relocation = 0usize;
        for count in 0..=layers.len() {
            if count > 0 {
                let layout = PmulRankData::layout(layers[count - 1], ranks, rank)?;
                // The local ready weight retains only the qualified (SHA256) program seal.
                loads.push((
                    source.identity().len(),
                    source.mount_budget(&layout)?.host_peak()?,
                ));
                tables = tables
                    .checked_add(layout.table_host_bytes(source.identity().len())?)
                    .context("PMUL1x coordinator table overflow")?;
                relocation = relocation.max(
                    layout
                        .descriptor_host_bytes()?
                        .checked_add(layout.pointers().len())
                        .context("PMUL1x coordinator relocation overflow")?,
                );
            }
            let owned = &mut result[count];
            let mounted = mount_owners(&loads, rank)?;
            if push {
                let coverage = crate::push_load::builder::pmul_coverage_bytes(count)?;
                owned.load_peak = owned
                    .load_peak
                    .checked_add(u64::try_from(tables + coverage + ring.max(relocation))?)
                    .context("PMUL1x host push owners overflow")?;
                owned.source = "PMUL1x coordinator receive rings, rank tables and coverage";
            } else {
                owned.load_peak = owned.load_peak.max(
                    owned
                        .metadata
                        .checked_add(mounted.load_peak)
                        .context("PMUL1x coordinator mount overflow")?,
                );
                owned.source = "PMUL1x coordinator mounted index, descriptors and upload buffers";
            }
            owned.metadata = owned
                .metadata
                .checked_add(mounted.metadata)
                .context("PMUL1x coordinator ready metadata overflow")?;
        }
    }
    Ok(result)
}

pub fn spark_budget(
    catalog: &OfficialV41Catalog,
    programs: &RolePrograms,
    working: &SparkWorkingSet,
    endpoints: &[SparkEndpoint],
    rings: SparkRings,
    budget: u64,
    unit_rows: u64,
    waves: u64,
    decode_rows: u64,
) -> Result<SparkBudgetInventory> {
    let source = catalog
        .pmul1x()
        .context("Kimi native Spark budget requires the selected v4 catalog")?;
    let push = uses_push(catalog.snapshot())?;
    let shape = catalog.routed_experts();
    ensure!(
        working
            .spark_layers
            .windows(2)
            .all(|pair| pair[0] < pair[1])
            && working
                .spark_layers
                .iter()
                .all(|&layer| (shape.first_layer..shape.layers).contains(&layer)),
        "PMUL1x Spark working set outside the selected catalog"
    );
    let executions = super::spark::pmul_executions(waves, unit_rows, decode_rows)?;
    let mut resident = Vec::new();
    let mut overhead = Vec::new();
    let mut load_owners = Vec::new();
    for rank in 0..working.spark_ranks {
        let SparkRankSource {
            images,
            unit_limit,
            suffixes,
        } = spark_rank_source(
            source,
            programs,
            &working.spark_layers,
            working.spark_ranks,
            rank,
            push,
        )?;
        load_owners.push(suffixes);
        resident.push(images);
        if unit_limit == 0 {
            overhead.push(0);
            continue;
        }
        let bytes = executions
            .workspace_bytes(|extent| super::spark::pmul_owner_bytes(extent, unit_limit))?
            .and_then(|bytes| bytes.total())
            .context("PMUL1x Spark execution owners overflow")?;
        let io = working.rank_endpoints_io(rank, ExpertGeometry::KIMI_K3, endpoints, rings)?;
        let runtime = cuteafd_core::memory_layout::spark_runtime_reserve_bytes(0)
            .context("Spark runtime reserve overflow")?;
        overhead.push(
            [
                bytes,
                io.host_exchange,
                io.row_indices,
                io.mapped_rings,
                io.endpoint_staging,
                runtime,
            ]
            .into_iter()
            .try_fold(0u64, |total, n| {
                total
                    .checked_add(n)
                    .context("PMUL1x Spark owner sum overflow")
            })?,
        );
    }
    Ok(SparkBudgetInventory {
        load_owners,
        layers: working.spark_layers.clone(),
        resident,
        overhead,
        budget,
        rank_budgets: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pmul_mount_and_serve_choose_the_larger_phase_at_the_last_byte() -> Result<()> {
        let costs = [(256, 8192), (256, 4096), (256, 4096)];
        let order = crate::push_load::rank_load_order(costs.len(), 1);
        let expensive = order.iter().position(|&i| i == 0).unwrap();
        let stage = mount_owners(&costs, 1)?;
        assert_eq!(stage.metadata, 768);
        assert_eq!(stage.load_peak, 8192 + 256 * expensive as u64);
        cuteafd_core::memory_policy::MemoryPolicy {
            spark_reserve: Some(1),
            ..Default::default()
        }
        .scoped(|| -> Result<()> {
            let resident = 12288;
            let growth = cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(resident);
            let peak = resident + growth + 1 + stage.load_peak;
            let mut budget = SparkBudgetInventory {
                layers: vec![1, 2, 3],
                resident: vec![vec![4096; 3]],
                overhead: vec![4097],
                load_owners: vec![(0..=3)
                    .map(|n| mount_owners(&costs[n..], 1))
                    .collect::<Result<_>>()?],
                budget: peak,
                rank_budgets: Vec::new(),
            };
            assert_eq!(budget.rank_bytes(0, 0)?, peak);
            assert_eq!(budget.minimum_rtx_layers()?, 0);
            budget.budget -= 1;
            assert!(budget.minimum_rtx_layers()? > 0);
            budget.overhead[0] = 1 + stage.load_peak;
            assert_eq!(budget.rank_bytes(0, 0)?, peak + stage.metadata);
            assert_eq!(budget.rank_bytes(0, 3)?, 0);
            Ok(())
        })
    }

    #[test]
    fn pmul_role_owners_keep_one_decode_arena_and_separate_token_output() -> Result<()> {
        let local = RtxBuffers::new(12, 1, 128)?;
        assert_eq!(local.decode, Workspace::new(Schedule::Decode, 12)?.bytes);
        assert_eq!(local.prefill, Workspace::new(Schedule::Prefill, 12)?.bytes);
        assert_eq!(local.output, 128 * 3584 * 4);
        assert_eq!(
            local
                .owners()
                .into_iter()
                .map(|(_, bytes)| bytes)
                .sum::<usize>(),
            local.bytes()?
        );
        for rows in [1, 64, 65, 127, 128] {
            let plan = super::super::spark::pmul_executions(1, 1, rows)?;
            assert_eq!(plan.decode.len(), 1);
            assert_eq!(plan.decode[0].capacity, u32::try_from(rows.min(64))?);
            assert_eq!(plan.prefill.compiled_capacity, 4096);
            for owner in plan.owners() {
                let bytes = super::super::spark::pmul_owner_bytes(owner, 4)?;
                let schedule = match owner.owner {
                    cuteafd_core::ExecutionOwner::Decode(_) => Schedule::Decode,
                    cuteafd_core::ExecutionOwner::Prefill => Schedule::Prefill,
                };
                assert_eq!(bytes.scratch, Workspace::new(schedule, 4)?.bytes as u64);
            }
        }
        let wave = super::super::spark::pmul_executions(2, 4096, 128)?;
        let prefill = wave.owners().last().unwrap();
        assert_eq!(prefill.segment_rows(), Some(8192));
        assert_eq!(
            super::super::spark::pmul_owner_bytes(prefill, 4)?.scratch,
            (Workspace::new(Schedule::Prefill, 4)?.bytes
                + Workspace::new(Schedule::Segments, 4)?.bytes) as u64
        );
        assert!(super::super::spark::pmul_executions(1, 4097, 64).is_err());
        assert!(super::super::spark::pmul_executions(1, 64, 129).is_err());
        Ok(())
    }
}
