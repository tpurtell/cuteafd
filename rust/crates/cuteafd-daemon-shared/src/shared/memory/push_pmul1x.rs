//! Kimi K1.5 Spark and local-RTX push use the same projection-major rank image as mount.
use super::{
    push_exl3::{CoordinatorRanks, validate_offer},
    weight_arena::{ArenaLayout, DeliveredArena, ReadyArena},
};
use crate::shared::experts::pmul1x::weights::initialize_tables;
use anyhow::{Context, Result, ensure};
use cuteafd_core::expert_geometry::{Pmul1xSlice, RoutedSparkSlice};
use cuteafd_loader::{
    OfficialV41Catalog,
    placement::SparkAssignment,
    plan::exlr8::{
        pmul1x::Pmul1xCatalog,
        residency::pmul1x::{PmulRankData, PmulRankTables},
    },
    push_load::{
        self, PushClient, PushGroup,
        builder::{Builder, CheckedPlan, Destination, PmulSources},
    },
};
use cuteafd_transport::worker_selection::push::{Offer, Placement};
use sha2::{Digest, Sha256};
use std::path::Path;

pub struct RankPlan {
    pub tables: Vec<PmulRankTables>,
    sources: Vec<PmulSources>,
    pub layout: ArenaLayout,
}

impl RankPlan {
    /// Each layer's native index is opened once for every requested rank together. Drop it
    /// before opening the next layer. No per-unit host source vectors survive planning.
    pub fn new_many(
        catalog: &Pmul1xCatalog,
        layers: &[usize],
        world: usize,
        ranks: &[(usize, usize)],
    ) -> Result<Vec<Self>> {
        ensure!(
            !layers.is_empty() && layers.windows(2).all(|ids| ids[0] < ids[1]),
            "invalid PMUL push layers"
        );
        let mut images: Vec<_> = ranks
            .iter()
            .map(|_| {
                (
                    Vec::with_capacity(layers.len()),
                    Vec::with_capacity(layers.len()),
                )
            })
            .collect();
        for &layer in layers {
            let native = catalog.layer(layer)?;
            let sources = PmulSources::from_layer(&native)?;
            for (&(rank, _), (tables, paths)) in ranks.iter().zip(&mut images) {
                let layout = PmulRankData::layout(layer, world, rank)?;
                let predicted = layout.table_host_bytes(catalog.identity().len())?;
                let table = catalog.rank_tables_from_layer(layout, &native)?;
                ensure!(
                    table.host_bytes() == predicted,
                    "PMUL push table heap differs from admission"
                );
                tables.push(table);
                paths.push(sources.clone());
            }
        }
        ranks
            .iter()
            .zip(images)
            .map(|(&(_, budget), (tables, sources))| {
                let layout =
                    ArenaLayout::new(tables.iter().map(|t| t.layout.resident_bytes()), budget)?;
                Ok(Self {
                    tables,
                    sources,
                    layout,
                })
            })
            .collect()
    }

    pub fn one(
        catalog: &Pmul1xCatalog,
        layers: &[usize],
        world: usize,
        rank: usize,
        admitted: usize,
    ) -> Result<Self> {
        Self::new_many(catalog, layers, world, &[(rank, admitted)])?
            .pop()
            .context("missing PMUL rank plan")
    }

    pub fn placement(&self, source: &str, program: &str) -> Result<Vec<Placement>> {
        self.tables
            .iter()
            .map(|table| {
                let layout = &table.layout;
                let map = layout.unit_map();
                let slice = Pmul1xSlice::for_rank(source, program, map.layer, map.world, map.rank)?;
                let offsets = [
                    layout.projection_offsets(0)?,
                    layout.projection_offsets(1)?,
                    layout.projection_offsets(2)?,
                ];
                let fingerprint = format!(
                    "{:x}",
                    Sha256::digest(serde_json::to_vec(&(
                        "cuteafd.pmul1x-push.v1",
                        &slice,
                        offsets,
                        layout.block_stride(),
                        layout.signs_offsets(),
                        layout.pointers(),
                        layout.counts(),
                        layout.mapping(),
                        layout.resident_bytes()
                    ))?)
                );
                Ok(Placement {
                    slice: RoutedSparkSlice::Pmul1x(slice),
                    fingerprint,
                })
            })
            .collect()
    }

    pub fn append(&self, builder: &mut Builder, rank: u32, base: u64) -> Result<()> {
        for (index, (table, source)) in self.tables.iter().zip(&self.sources).enumerate() {
            let region = self.layout.region(index)?;
            source.append(
                builder,
                &table.layout,
                Destination {
                    rank,
                    offset: base
                        .checked_add(region.start as u64)
                        .context("PMUL arena base overflow")?,
                    bytes: region.len() as u64,
                },
            )?;
        }
        Ok(())
    }

    pub fn checked(&self, root: &Path, world: usize, rank: usize) -> Result<CheckedPlan> {
        let mut arenas = vec![0; world];
        *arenas.get_mut(rank).context("PMUL rank outside group")? =
            self.layout.logical_bytes() as u64;
        let mut builder = Builder::new(root, arenas);
        self.append(&mut builder, u32::try_from(rank)?, 0)?;
        Ok(builder.finish()?)
    }

    /// The relocation's pageable descriptor vectors and pinned upload window coexist.
    pub fn relocation_bytes(&self) -> Result<usize> {
        self.tables.iter().try_fold(0, |peak, t| {
            Ok(peak.max(
                t.layout
                    .descriptor_host_bytes()?
                    .checked_add(t.layout.pointers().len())
                    .context("PMUL relocation host overflow")?,
            ))
        })
    }

    pub fn planning_bytes(&self) -> Result<usize> {
        let allocations = [
            (self.tables.capacity(), size_of::<PmulRankTables>()),
            (self.sources.capacity(), size_of::<PmulSources>()),
            (self.tables.len(), size_of::<std::ops::Range<usize>>()),
        ];
        let mut bytes = allocations.into_iter().try_fold(0usize, |sum, (count, size)| {
            sum.checked_add(count.checked_mul(size)?)
        }).context("PMUL plan heap overflow")?;
        for (table, source) in self.tables.iter().zip(&self.sources) {
            bytes = bytes
                .checked_add(table.host_bytes())
                .and_then(|n| n.checked_add(source.heap_bytes()))
                .context("PMUL plan heap overflow")?;
        }
        Ok(bytes)
    }

    pub fn initialize<'a>(&self, delivered: DeliveredArena<'a>) -> Result<ReadyArena<'a>> {
        initialize(&self.tables, delivered)
    }

    pub fn into_receiver(self) -> (Vec<PmulRankTables>, ArenaLayout) {
        (self.tables, self.layout)
    }
}

pub fn initialize<'a>(
    tables: &[PmulRankTables],
    delivered: DeliveredArena<'a>,
) -> Result<ReadyArena<'a>> {
    delivered.initialize(|arena| {
        arena.zero_padding()?;
        arena.device().run(|| {
            for (region, table) in tables.iter().enumerate() {
                initialize_tables(arena.device().library, arena.region(region)?, table)?;
            }
            Ok(())
        })
    })
}

pub fn prepare(
    client: &PushClient,
    snapshot: &Path,
    catalog: &OfficialV41Catalog,
    layers: &[usize],
    assignments: &[SparkAssignment],
    offers: &[Offer],
    coordinator: Option<&CoordinatorRanks>,
) -> Result<PushGroup> {
    let source = catalog
        .pmul1x()
        .context("PMUL push requires selected hybrid source")?;
    let world = assignments.len();
    ensure!(
        world > 0 && offers.len() == world + coordinator.map_or(0, |c| c.ranks),
        "PMUL push offer world differs"
    );
    let (root, _) = push_load::namespace(snapshot)?;
    let ranks = assignments
        .iter()
        .enumerate()
        .map(|(rank, a)| Ok((rank, usize::try_from(a.resident_bytes)?)))
        .collect::<Result<Vec<_>>>()?;
    let mut builder = Builder::new(&root, offers.iter().map(|o| o.arena_bytes).collect());
    let plans = RankPlan::new_many(source, layers, world, &ranks)?;
    for (rank, (plan, assignment)) in plans.iter().zip(assignments).enumerate() {
        // This selection is the coordinator's role-qualified admission, independent of the worker offer.
        let Some(RoutedSparkSlice::Pmul1x(slice)) = assignment.slices.first() else {
            anyhow::bail!("PMUL push requires a typed Spark slice");
        };
        let placement = plan.placement(source.identity(), &slice.program_sha256)?;
        validate_offer(
            &offers[rank],
            rank,
            assignment,
            &placement,
            plan.layout.logical_bytes() as u64,
        )?;
        plan.append(&mut builder, u32::try_from(rank)?, 0)?;
    }
    drop(plans);
    if let Some(c) = coordinator {
        (c.append)(&mut builder, Some(catalog), &offers[world..])?;
    }
    let checked = builder.finish()?;
    ensure!(
        checked
            .plan
            .files
            .iter()
            .all(|p| push_load::is_push_shard(&root.join(p))),
        "PMUL push source outside SparkNest"
    );
    let ranks = offers
        .iter()
        .map(|offer| {
            Ok(push_load::proto::RankSpec {
                rank: u32::try_from(offer.rank)?,
                host: offer.host.clone(),
                arena_bytes: offer.arena_bytes,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    create_group(client, coordinator, ranks, checked)
}

/// At this point the producer has resolved the real dense and routed plan, and
/// all local receivers have submitted their offers. Live MemAvailable includes
/// those existing rank plans. Charge only storage still to be allocated.
pub(super) fn create_group(
    client: &PushClient,
    coordinator: Option<&CoordinatorRanks>,
    ranks: Vec<push_load::proto::RankSpec>,
    checked: CheckedPlan,
) -> Result<PushGroup> {
    if let Some(local) = coordinator {
        let future = local
            .pmul_future_host_bytes
            .context("PMUL local push host admission is missing")?;
        let (_, available) = cuteafd_loader::formats::mapped_preload::host_memory()?;
        ensure!(
            future <= available,
            "PMUL local push ranks require {future} additional host bytes with {available} available"
        );
    }
    let group = client.create_owned(ranks, checked.plan)?;
    Ok(group)
}
