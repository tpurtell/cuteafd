//! Translate the existing FITQ header fill and physical tier layouts to the
//! shared handoff. Compact planes are fixed, checked separately in complete().
use super::*;
use cuteafd_core::expert_cache::backing::{
    SlotClass, SlotCounts, SlotPool, SlotShape, SolvedSlots,
};
use cuteafd_loader_placement::{
    formats::fitq2::{
        routed_shard, RoutedProjectionKind, RoutedProjectionSource, RoutedWordTransform,
    },
    placement::expert_cache::{
        handoff::{select, PhysicalPool},
        Fitq2PartialCacheAdmission,
    },
};

// Read the actual projection records. A matching bitset or aggregate byte
// total alone would not detect exchanged markers or half an expert.
fn members(
    ids: &BTreeSet<usize>,
    shape: &SlotShape,
    projections: &[RoutedProjectionSource],
) -> Result<BTreeSet<usize>> {
    let &[_, order, hidden, _, width, up, up_stride, up_tiles, down, down_stride, down_tiles] =
        shape.layout.as_slice()
    else {
        anyhow::bail!("invalid FITQ2 UD layout")
    };
    let expected = [(up, up_stride, up_tiles), (down, down_stride, down_tiles)];
    let mut planes = [BTreeSet::new(), BTreeSet::new()];
    for p in projections.iter().filter(|p| ids.contains(&p.expert)) {
        let i = match p.kind {
            RoutedProjectionKind::Up => 0,
            RoutedProjectionKind::Down => 1,
            RoutedProjectionKind::Gate => anyhow::bail!("unexpected gate in FITQ2 UD slot"),
        };
        let (marker, stride, tiles) = expected[i];
        ensure!(
            u64::from(p.marker) == marker
                && p.word_transform == RoutedWordTransform::from_marker(p.marker)?
                && p.tile_order as u64 == order
                && p.local_shape[i] as u64 == width
                && p.local_shape[1 - i] as u64 == hidden
                && p.tiles_bytes as u64 == tiles
                && p.tiles_bytes
                    .checked_add(p.row_scales_bytes)
                    .map(|b| b as u64)
                    == Some(stride)
                && planes[i].insert(p.expert),
            "expert {} wrong FITQ slot geometry or duplicate plane",
            p.expert
        );
    }
    let [up, down] = planes;
    ensure!(up == down, "mismatched FITQ Up/Down residency");
    Ok(up)
}

impl SparkPool {
    fn shapes(&self, pair: Pair, world: usize) -> Result<Vec<SlotShape>> {
        (0..world)
            .map(|rank| {
                let shard = routed_shard(self.intermediate, world, rank)?;
                // Ordered FITQ2 Up,Down planes. Signs and srow headers are fixed,
                // not part of the reusable tiles + FP32 scales.
                let mut layout = vec![
                    u64::from_le_bytes(*b"FITQ2UD\0"),
                    self.tile_order as u64,
                    self.hidden as u64,
                    shard.first as u64,
                    shard.width as u64,
                ];
                let mut bytes = 0u64;
                for key in pair {
                    let stride = spark_slot_bytes(key, self.hidden, shard.width)?;
                    let rows = if key.projection == PlanarProjectionKind::Up {
                        shard.width
                    } else {
                        self.hidden
                    };
                    layout.extend([u64::from(key.code_marker), stride, stride - 4 * rows as u64]);
                    bytes = bytes.checked_add(stride).context("FITQ slot overflow")?;
                }
                Ok(SlotShape {
                    bytes,
                    alignment: 256,
                    layout,
                })
            })
            .collect()
    }

    // Check physical rank counts by plane even if the byte totals matched.
    // Compact ranks keep their original inventory including zero-width shards.
    pub(super) fn verify_complete(&self, proposal: &Proposal) -> Result<()> {
        ensure!(
            proposal.card_only.is_empty() && proposal.ranks.len() == self.groups.len() * self.tp,
            "incomplete Spark inventory"
        );
        for (ep, group) in self.groups.iter().enumerate() {
            let mut expected = BTreeMap::<_, usize>::new();
            for ((_, pair), ids) in &group.classes {
                for key in pair {
                    *expected.entry(*key).or_default() += ids.len();
                }
            }
            for (tp, before) in group.ranks.iter().enumerate() {
                let index = ep * self.tp + tp;
                let rank = &proposal.ranks[index];
                ensure!(
                    rank == before
                        && rank.writeback.is_none()
                        && rank.planes.len() == expected.len(),
                    "Spark rank {index} changed complete inventory"
                );
                for (key, count) in &expected {
                    ensure!(
                        rank.planes
                            .get(key)
                            .is_some_and(|p| p.resident == *count && p.overlap <= *count),
                        "Spark rank {index} missing full {key:?} coverage"
                    );
                }
            }
        }
        Ok(())
    }

    pub(super) fn backing(
        &self,
        cache: &Fitq2PartialCacheAdmission,
        proposal: &Proposal,
        physical: &[PhysicalRank],
    ) -> Result<Backing> {
        // The complete path already reconciled the full packed owners. Do
        // not build a second copy of the arena or allocate migration credits.
        if proposal.card_only.is_empty() {
            ensure!(
                physical.is_empty(),
                "complete backing has migration layouts"
            );
            self.verify_complete(proposal)?;
            return Ok(if cache.plan.has_cached_experts() {
                Backing::Complete
            } else {
                Backing::SparkOnly
            });
        }
        let [group] = self.groups.as_slice() else {
            anyhow::bail!("capped Spark layout requires EP1")
        };
        ensure!(
            physical.len() == self.tp && cache.rtx_world() == self.cards,
            "wrong FITQ rank count"
        );
        let mut solved = SolvedSlots {
            repack_bytes: proposal
                .ranks
                .iter()
                .map(|r| r.writeback.as_ref().map_or(0, |w| w.repack_bytes))
                .collect(),
            ..Default::default()
        };
        let repack = physical
            .iter()
            .map(|r| r.repack.bytes() as u64)
            .collect::<Vec<_>>();
        let mut actual = BTreeMap::new();
        for (&(layer, pair), ids) in &group.classes {
            let fill = cache.plan.layer(layer).context("missing FITQ card fill")?;
            let cards = ids
                .iter()
                .filter(|e| fill.resident_experts.binary_search(e).is_ok())
                .count();
            let sparks = ids
                .iter()
                .filter(|&&e| !proposal.card_only.contains(&(layer, e)))
                .count();
            let staging = usize::from(cards < ids.len() && sparks < ids.len());
            let key = SlotPool {
                layer,
                group: 0,
                class: SlotClass {
                    cards: self.shapes(pair, self.cards)?,
                    sparks: self.shapes(pair, self.tp)?,
                },
            };
            let mut pool = PhysicalPool {
                experts: ids.clone(),
                ..Default::default()
            };
            for (tp, rank) in physical.iter().enumerate() {
                let staged = rank
                    .resident
                    .layers()
                    .get(&layer)
                    .context("missing Spark layer")?;
                let residents = members(ids, &key.class.sparks[tp], staged.mount().projections())?;
                ensure!(
                    ids.iter().all(
                        |&e| residents.contains(&e) != proposal.card_only.contains(&(layer, e))
                    ),
                    "Spark layer {layer} mask differs from proposal"
                );
                pool.sparks.push(residents);
                pool.free_on_sparks.push(0);
            }
            // One complete duplicate can donate a destination after startup.
            // Model that reservation only, without changing a serving map.
            for card in 0..self.cards {
                let staged = cache
                    .card_rtx_layers(card)?
                    .iter()
                    .find(|(id, _)| *id == layer);
                let mut residents = match staged {
                    Some((_, stage)) => members(ids, &key.class.cards[card], &stage.projections)?,
                    None => BTreeSet::new(),
                };
                ensure!(
                    ids.iter()
                        .all(|e| residents.contains(e)
                            == fill.resident_experts.binary_search(e).is_ok()),
                    "card {card} layer {layer} mask differs from proposal"
                );
                let donor = residents
                    .intersection(&pool.sparks[0])
                    .last()
                    .copied()
                    .filter(|_| staging != 0);
                if let Some(id) = donor {
                    residents.remove(&id);
                }
                pool.free_on_cards.push(usize::from(donor.is_some()));
                pool.cards.push(residents);
            }
            if staging != 0 {
                let image = *group
                    .repack
                    .get(&pair)
                    .context("missing FITQ inverse image")?;
                pool.inverse = vec![Writeback::price(image, 1)?.repack_bytes; self.tp];
            }
            let counts = SlotCounts {
                experts: ids.len(),
                cards: cards.saturating_sub(staging),
                sparks,
                free_on_cards: staging,
                free_on_sparks: 0,
            };
            ensure!(
                solved.pools.insert(key.clone(), counts).is_none(),
                "aliased FITQ slot class"
            );
            actual.insert(key, pool);
        }
        select(&solved, &actual, &repack)
    }
}
