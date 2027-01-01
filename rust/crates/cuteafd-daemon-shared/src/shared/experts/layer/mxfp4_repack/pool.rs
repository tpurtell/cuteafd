//! Physical plane admission for one V4.1 backbone layer, one Spark TP group.
//! The planner counts complete expert images. The indexed kernels consume four
//! planes, each compact across residents and unpublished spare slots.
use super::{ExpertFormat, ExpertLayer, ExpertWeights, OfficialV41Catalog, Shard};
use crate::shared::{
    experts::{
        layer::{ExpertLoadBudget, RawScales},
        weight_layout,
    },
    memory::{weight_arena::DeviceWeightArena, DeviceAllocation},
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{
    expert_cache::backing::{SlotClass, SlotCounts, SlotPool, SlotShape, SolvedSlots},
    ExpertGeometry, MAX_SPARK_WORLD,
};

const V41: ExpertGeometry = ExpertGeometry::DEEPSEEK_V41;

fn shard(layer: usize, world: usize, rank: usize) -> Result<Shard> {
    Shard::new(
        V41.hidden as usize,
        V41.intermediate as usize,
        layer,
        world,
        rank,
    )
}

fn shapes(layer: usize, world: usize) -> Result<Vec<SlotShape>> {
    (0..world)
        .map(|rank| {
            let s = shard(layer, world, rank)?;
            // Version fixes the native tile selection by exact width, unpadded
            // storage and the W13/S13/W2/S2 order. Offsets are in the wire image.
            let mut layout = vec![
                u64::from_le_bytes(*b"MX41COD1"),
                V41.hidden.into(),
                s.first as u64,
                s.width as u64,
            ];
            let mut bytes = 0;
            for stride in s.bytes {
                layout.extend([bytes, stride as u64]);
                bytes += stride as u64;
            }
            Ok(SlotShape {
                bytes,
                alignment: 16,
                layout,
            })
        })
        .collect()
}

/// Generate the shared planner key in physical TP order, including rotations.
pub fn slot_pool(
    catalog: &OfficialV41Catalog,
    layer: usize,
    cards: usize,
    sparks: usize,
) -> Result<SlotPool> {
    validate_catalog(catalog, layer)?;
    key(layer, cards, sparks)
}

fn validate_catalog(catalog: &OfficialV41Catalog, layer: usize) -> Result<()> {
    let shape = catalog.routed_experts();
    ensure!(
        catalog.mxfp4_scale_codes()
            && ExpertFormat::of(catalog) == ExpertFormat::Native
            && shape.geometry()? == V41
            && (shape.first_layer..shape.layers).contains(&layer),
        "expected a coded native V4.1 backbone layer"
    );
    Ok(())
}

pub(super) fn key(layer: usize, cards: usize, sparks: usize) -> Result<SlotPool> {
    ensure!(
        cards <= 2 && sparks <= MAX_SPARK_WORLD && cards + sparks > 0,
        "invalid MXFP4 TP topology"
    );
    Ok(SlotPool {
        layer,
        group: 0,
        class: SlotClass {
            cards: shapes(layer, cards)?,
            sparks: shapes(layer, sparks)?,
        },
    })
}

pub struct ResidentPlan {
    target: ExpertLayer,
    slots: usize,
    sizes: [usize; 4],
}

impl ResidentPlan {
    /// Consume exact solved counts. Physical membership, spare policy and
    /// inverse workspace remain the responsibility of the shared handoff.
    pub fn new(
        catalog: &OfficialV41Catalog,
        solved: &SolvedSlots,
        target: ExpertLayer,
    ) -> Result<Option<Self>> {
        validate_catalog(catalog, target.layer())?;
        Self::from_solved(solved, target)
    }

    fn from_solved(solved: &SolvedSlots, target: ExpertLayer) -> Result<Option<Self>> {
        let mut pools = solved
            .pools
            .iter()
            .filter(|(p, _)| p.layer == target.layer());
        let (pool, counts) = pools.next().context("missing MXFP4 layer")?;
        let expected = key(
            target.layer(),
            pool.class.cards.len(),
            pool.class.sparks.len(),
        )?;
        ensure!(
            pools.next().is_none() && pool == &expected,
            "expected one matching native MXFP4 TP group"
        );
        Self::rank(target, &pool.class, *counts)
    }

    pub(super) fn rank(
        target: ExpertLayer,
        class: &SlotClass,
        counts: SlotCounts,
    ) -> Result<Option<Self>> {
        use ExpertLayer::*;
        let (card, world, rank) = match target {
            BackboneFull { .. } => (true, 1, 0),
            BackboneTp2 { rank, .. } => (true, 2, rank),
            Backbone { rank, .. } => (false, 4, rank),
            BackboneSparkTp { world, rank, .. } => (false, world, rank),
            _ => anyhow::bail!("expected native MXFP4 backbone target"),
        };
        ensure!(
            counts.experts == V41.experts as usize && counts.missing() == 0,
            "invalid MXFP4 coverage"
        );
        let capacity = |n: usize, spare: usize, ranks: usize| -> Result<usize> {
            let total = n.checked_add(spare).context("MXFP4 capacity overflow")?;
            ensure!(
                total <= counts.experts && (total == 0 || ranks > 0),
                "invalid MXFP4 slot count"
            );
            Ok(total)
        };
        let cards = capacity(counts.cards, counts.free_on_cards, class.cards.len())?;
        let sparks = capacity(counts.sparks, counts.free_on_sparks, class.sparks.len())?;
        let (slots, ranks) = if card {
            (cards, class.cards.len())
        } else {
            (sparks, class.sparks.len())
        };
        ensure!(world == ranks && rank < world, "MXFP4 target TP mismatch");
        if slots == 0 {
            return Ok(None);
        }
        let s = shard(target.layer(), world, rank)?;
        // Bounded by the fixed V4.1 backbone and the logical expert count.
        Ok(Some(Self {
            target,
            slots,
            sizes: s.bytes.map(|n| n * slots),
        }))
    }

    /// Append all layers' regions to the same rank weight arena before admission.
    pub fn regions(&self) -> impl Iterator<Item = (String, usize)> + '_ {
        self.sizes.into_iter().enumerate().map(|(i, n)| {
            (
                format!("mxfp4-pool.{}", weight_layout::name(self.target, i)),
                n,
            )
        })
    }

    /// Bind unpublished destinations for repack and indexed execution. Only
    /// publish initialized slots after the shared handoff and move checks.
    pub fn bind<'a>(&self, arena: &DeviceWeightArena<'a>) -> Result<ExpertWeights<'a>> {
        ensure!(
            cuteafd_core::expert_geometry() == V41,
            "MXFP4 runtime geometry mismatch"
        );
        let mut buffers = Vec::with_capacity(4);
        for (name, bytes) in self.regions() {
            buffers.push(DeviceAllocation::from_allocation(arena.view(&name, bytes)?).into());
        }
        Ok(ExpertWeights {
            buffers: buffers.try_into().ok().expect("four coded planes"),
            layer: self.target,
            experts: self.slots,
            budget: ExpertLoadBudget {
                resident_bytes: self.sizes.iter().sum(),
                device_staging_bytes: 0,
                pinned_host_bytes: 0,
                read_scratch_bytes: 0,
            },
            nvfp4: None,
            format: ExpertFormat::Native,
            raw_scales: RawScales::none(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::experts::layer::mxfp4_repack::Mxfp4RepackPlan;
    use cuteafd_loader_placement::push_load::native::NativePlanes;

    #[test]
    fn compact_arena_matches_wire_and_indexed_planes() -> Result<()> {
        let experts = V41.experts as usize;
        let counts = SlotCounts {
            experts,
            cards: 17,
            free_on_cards: 1,
            sparks: experts - 17,
            free_on_sparks: 0,
        };
        for cards in 1..=2 {
            for sparks in 1..=MAX_SPARK_WORLD {
                for layer in 0..sparks {
                    let pool = key(layer, cards, sparks)?;
                    let mut solved = SolvedSlots::default();
                    solved.pools.insert(pool.clone(), counts);
                    let targets = (0..cards)
                        .map(|rank| {
                            if cards == 1 {
                                ExpertLayer::BackboneFull { layer }
                            } else {
                                ExpertLayer::BackboneTp2 { layer, rank }
                            }
                        })
                        .chain((0..sparks).map(|rank| ExpertLayer::BackboneSparkTp {
                            layer,
                            world: sparks,
                            rank,
                        }));
                    for (target, shape) in
                        targets.zip(pool.class.cards.iter().chain(&pool.class.sparks))
                    {
                        let resident = ResidentPlan::from_solved(&solved, target)?.unwrap();
                        let spark = matches!(target, ExpertLayer::BackboneSparkTp { .. });
                        assert_eq!(resident.slots, if spark { experts - 17 } else { 18 });
                        let plan = Mxfp4RepackPlan::build(
                            5120,
                            2304,
                            target,
                            if spark { cards } else { sparks },
                        )?;
                        let width = target.native_shard()?.width;
                        assert_eq!(shape.layout[2], target.native_shard()?.first as u64);
                        let planes = NativePlanes::with_scale_codes(
                            5120,
                            width,
                            width,
                            resident.slots,
                            false,
                            true,
                        )?;
                        let layout = weight_layout::layout(0, "mxfp4", resident.regions())?;
                        assert_eq!(layout.bytes(), planes.bytes);
                        assert_eq!(
                            layout.payload_bytes() as u64,
                            shape.bytes * resident.slots as u64
                        );
                        for (i, (name, bytes)) in resident.regions().enumerate() {
                            assert_eq!(bytes, plan.dest.bytes[i] * resident.slots);
                            assert_eq!(
                                (layout.view(&name).unwrap().offset(), bytes),
                                planes.planes[i]
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn swapped_equal_width_shards_are_not_interchangeable() -> Result<()> {
        let mut pool = key(1, 2, 6)?;
        let target = ExpertLayer::BackboneSparkTp {
            layer: 1,
            world: 6,
            rank: 0,
        };
        let experts = V41.experts as usize;
        let counts = SlotCounts {
            experts,
            sparks: experts,
            ..Default::default()
        };
        let mut solved = SolvedSlots::default();
        assert_eq!(pool.class.sparks[0].bytes, pool.class.sparks[1].bytes);
        pool.class.sparks.swap(0, 1);
        solved.pools.insert(pool, counts);
        assert!(ResidentPlan::from_solved(&solved, target).is_err());
        Ok(())
    }

    #[test]
    fn empty_side_and_invalid_capacity() -> Result<()> {
        let pool = key(1, 1, 5)?;
        let target = ExpertLayer::BackboneFull { layer: 1 };
        let plan = |counts| ResidentPlan::rank(target, &pool.class, counts);
        let experts = V41.experts as usize;
        let all = SlotCounts {
            experts,
            sparks: experts,
            ..Default::default()
        };
        assert!(plan(all)?.is_none());
        assert!(plan(SlotCounts {
            sparks: experts - 1,
            ..all
        })
        .is_err());
        assert!(plan(SlotCounts {
            cards: experts,
            free_on_cards: 1,
            ..all
        })
        .is_err());
        assert!(plan(SlotCounts {
            cards: 1,
            free_on_cards: usize::MAX,
            ..all
        })
        .is_err());
        assert!(ResidentPlan::rank(
            ExpertLayer::BackboneTp2 { layer: 1, rank: 0 },
            &pool.class,
            all
        )
        .is_err());
        Ok(())
    }
}
