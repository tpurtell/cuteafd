//! Verify physical ownership before choosing the expert transfer path.
//! No byte budgets or knobs here. Solved counts are exact, even on a short TP rank.
use anyhow::{ensure, Context, Result};
use cuteafd_core::expert_cache::backing::{SlotCounts, SlotPool, SlotShape, SolvedSlots};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backing {
    CardOnly,
    SparkOnly,
    /// All Spark copies exist. Clean card duplicates may be discarded.
    Complete,
    /// Never discard the last copy. Requires the writeback protocol.
    Capped,
}

/// Global expert IDs from the physical descriptors, grouped by the actual
/// packing class. A spare must be a complete, unused destination on every card.
#[derive(Debug, Default)]
pub struct PhysicalPool {
    pub experts: BTreeSet<usize>,
    pub cards: Vec<BTreeSet<usize>>,
    pub sparks: Vec<BTreeSet<usize>>,
    pub free_on_cards: Vec<usize>,
    pub free_on_sparks: Vec<usize>,
    /// Aligned inverse image bytes required on each local Spark TP rank.
    pub inverse: Vec<u64>,
}

fn check_side(
    shapes: &[SlotShape],
    members: &[BTreeSet<usize>],
    expected: usize,
    side: &str,
) -> Result<()> {
    ensure!(
        shapes.len() == members.len() && (expected == 0 || !shapes.is_empty()),
        "{side} rank count mismatch"
    );
    for (rank, (shape, ids)) in shapes.iter().zip(members).enumerate() {
        ensure!(
            shape.bytes > 0
                && shape.alignment.is_power_of_two()
                && shape.bytes % shape.alignment == 0
                && !shape.layout.is_empty(),
            "{side} rank {rank} invalid slot shape"
        );
        ensure!(
            ids.len() == expected,
            "{side} rank {rank} has {} residents, expected {expected}, missing {} bytes",
            ids.len(),
            expected.saturating_sub(ids.len()) as u128 * shape.bytes as u128
        );
        ensure!(ids == &members[0], "{side} rank {rank} split TP membership");
    }
    Ok(())
}

fn verify_pool(
    pool: &SlotPool,
    counts: &SlotCounts,
    slots: &PhysicalPool,
    solved: &SolvedSlots,
) -> Result<()> {
    let class = &pool.class;
    ensure!(
        counts.experts != 0 && counts.experts == slots.experts.len(),
        "wrong expert count"
    );
    check_side(&class.cards, &slots.cards, counts.cards, "card")?;
    check_side(&class.sparks, &slots.sparks, counts.sparks, "Spark")?;
    let residents: BTreeSet<_> = slots
        .cards
        .first()
        .into_iter()
        .chain(slots.sparks.first())
        .flatten()
        .copied()
        .collect();
    let uncovered = slots.experts.difference(&residents).count();
    ensure!(
        residents == slots.experts,
        "uncovered or foreign expert, missing {uncovered} slots (Spark bytes by rank {:?})",
        class
            .sparks
            .iter()
            .map(|s| uncovered as u128 * s.bytes as u128)
            .collect::<Vec<_>>()
    );
    let movable = counts.cards < counts.experts && counts.sparks < counts.experts;
    // The serialized swap promotes into one free card slot. Once drained,
    // its previous Spark slot can receive the victim without a second spare.
    for (side, shapes, available, reserved, minimum) in [
        (
            "card",
            &class.cards,
            &slots.free_on_cards,
            counts.free_on_cards,
            usize::from(movable),
        ),
        (
            "Spark",
            &class.sparks,
            &slots.free_on_sparks,
            counts.free_on_sparks,
            0,
        ),
    ] {
        ensure!(
            available.len() == shapes.len() && (reserved == 0 || !shapes.is_empty()),
            "missing {side} spare ranks"
        );
        for (rank, (&have, shape)) in available.iter().zip(shapes).enumerate() {
            let need = reserved.max(minimum);
            ensure!(
                have == reserved && have >= minimum,
                "{side} rank {rank} has {have} spare slots, expected {need}, missing {} bytes",
                need.saturating_sub(have) as u128 * shape.bytes as u128
            );
        }
    }
    if movable {
        let group = pool.group;
        let tp = class.sparks.len();
        ensure!(slots.inverse.len() == tp, "missing inverse image geometry");
        for (local, &image) in slots.inverse.iter().enumerate() {
            let rank = group
                .checked_mul(tp)
                .and_then(|r| r.checked_add(local))
                .context("Spark rank overflow")?;
            let reserved = *solved
                .repack_bytes
                .get(rank)
                .context("missing repack rank")?;
            ensure!(
                image > 0 && reserved >= image,
                "Spark rank {rank} inverse image {image}, missing {} bytes",
                image.saturating_sub(reserved)
            );
        }
    }
    Ok(())
}

/// Validate all pools before selecting one path. Per-rank repack storage
/// is reused serially across classes, never across ranks.
pub fn select(
    solved: &SolvedSlots,
    physical: &BTreeMap<SlotPool, PhysicalPool>,
    repack: &[u64],
) -> Result<Backing> {
    ensure!(!solved.pools.is_empty(), "empty expert inventory");
    ensure!(
        repack.len() == solved.repack_bytes.len(),
        "inverse workspace rank count mismatch"
    );
    let mut seen = BTreeSet::new();
    let all_spark = solved.pools.values().all(|c| c.sparks == c.experts);
    let mut shared = BTreeMap::new();
    let mut any_card = false;
    let mut any_spark = false;
    for (pool, counts) in &solved.pools {
        let slots = physical
            .get(pool)
            .with_context(|| format!("missing physical pool {pool:?}"))?;
        let mut local = *counts;
        if all_spark {
            // Only the card side can borrow across EP groups, and only when
            // every Spark shard is present. Each group must still agree on IDs.
            local.cards = slots.cards.first().map_or(0, BTreeSet::len);
            local.free_on_cards = slots.free_on_cards.first().copied().unwrap_or_default();
            let sums = shared
                .entry((pool.layer, &pool.class))
                .or_insert([0u128; 4]);
            for (sum, value) in sums.iter_mut().zip([
                counts.cards,
                local.cards,
                counts.free_on_cards,
                local.free_on_cards,
            ]) {
                *sum += value as u128;
            }
        }
        verify_pool(pool, &local, slots, solved)
            .map_err(|error| anyhow::anyhow!("expert pool {pool:?}: {error}"))?;
        for &id in &slots.experts {
            ensure!(
                seen.insert((pool.layer, id)),
                "duplicate expert {}/{id}",
                pool.layer
            );
        }
        any_card |= counts.cards > 0;
        any_spark |= counts.sparks > 0;
    }
    for ((layer, class), [cards, have, spare, free]) in shared {
        ensure!(
            cards == have && spare == free,
            "layer {layer} {class:?} shared cards {have}/{cards}, spare {free}/{spare}"
        );
    }
    ensure!(
        physical.len() == solved.pools.len(),
        "unplanned physical class"
    );
    for (rank, (&have, &need)) in repack.iter().zip(&solved.repack_bytes).enumerate() {
        ensure!(
            have == need,
            "Spark rank {rank} repack {have}, expected {need}, missing {} bytes",
            need.saturating_sub(have)
        );
    }
    if !any_card || !any_spark {
        ensure!(
            repack.iter().all(|&n| n == 0)
                && solved
                    .pools
                    .values()
                    .all(|c| c.free_on_cards == 0 && c.free_on_sparks == 0),
            "single-side endpoint has migration storage"
        );
        return Ok(if any_card {
            Backing::CardOnly
        } else {
            Backing::SparkOnly
        });
    }
    if all_spark {
        ensure!(
            repack.iter().all(|&n| n == 0),
            "complete backing has inverse storage"
        );
        Ok(Backing::Complete)
    } else {
        Ok(Backing::Capped)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::expert_cache::backing::SlotClass;

    fn example(
        cards: &[usize],
        sparks: &[usize],
        staging: usize,
        inverse: u64,
    ) -> (SolvedSlots, BTreeMap<SlotPool, PhysicalPool>) {
        let shape = |width: u64| SlotShape {
            bytes: width * 256,
            alignment: 256,
            layout: vec![1, width],
        };
        let key = SlotPool {
            layer: 3,
            group: 0,
            class: SlotClass {
                cards: vec![shape(4), shape(2)],
                sparks: vec![shape(3), shape(1)],
            },
        };
        let counts = SlotCounts {
            experts: 4,
            cards: cards.len(),
            sparks: sparks.len(),
            free_on_cards: staging,
            free_on_sparks: 0,
        };
        let physical = PhysicalPool {
            experts: (0..4).collect(),
            cards: vec![cards.iter().copied().collect(); 2],
            sparks: vec![sparks.iter().copied().collect(); 2],
            free_on_cards: vec![staging; 2],
            free_on_sparks: vec![0; 2],
            inverse: vec![inverse; 2],
        };
        (
            SolvedSlots {
                pools: [(key.clone(), counts)].into(),
                repack_bytes: vec![inverse; 2],
            },
            [(key, physical)].into(),
        )
    }

    #[test]
    fn selects_only_after_all_shards_agree() {
        let all = &[0, 1, 2, 3];
        for (cards, sparks, expected) in [
            (&[][..], &all[..], Backing::SparkOnly),
            (all, &[], Backing::CardOnly),
            (&[0, 2], all, Backing::Complete),
        ] {
            let (s, p) = example(cards, sparks, 0, 0);
            assert_eq!(select(&s, &p, &[0, 0]).unwrap(), expected);
        }
        let (s, mut p) = example(&[0, 1], &[1, 2, 3], 1, 4096);
        let run = |p: &_| select(&s, p, &[4096; 2]);
        assert_eq!(run(&p).unwrap(), Backing::Capped);
        assert!(format!("{:#}", select(&s, &p, &[8192, 4095]).unwrap_err()).contains("rank 0"));
        assert!(
            format!("{:#}", select(&s, &p, &[4096, 4095]).unwrap_err()).contains("missing 1 bytes")
        );
        p.values_mut().next().unwrap().free_on_cards[1] = 0;
        assert!(format!("{:#}", run(&p).unwrap_err()).contains("missing 512 bytes"));
        p.values_mut().next().unwrap().free_on_cards[1] = 1;
        p.values_mut().next().unwrap().sparks[1].remove(&1);
        assert!(format!("{:#}", run(&p).unwrap_err()).contains("missing 256 bytes"));
        p.values_mut().next().unwrap().sparks[1].insert(0);
        assert!(format!("{:#}", run(&p).unwrap_err()).contains("split TP"));
    }

    #[test]
    fn no_borrowing_from_duplicates_or_other_layouts() {
        let (s, p) = example(&[0, 1], &[0, 1, 2], 1, 4096);
        assert!(format!("{:#}", select(&s, &p, &[4096; 2]).unwrap_err()).contains("uncovered"));
        let (s, p) = example(&[0, 1], &[1, 2, 3], 0, 4096);
        assert!(select(&s, &p, &[4096; 2]).is_err());
        let (s, p) = example(&[0, 1], &[1, 2, 3], 1, 0);
        assert!(select(&s, &p, &[0; 2]).is_err());
        let (s, mut p) = example(&[0, 1], &[1, 2, 3], 1, 4096);
        let (mut key, pool) = p.pop_first().unwrap();
        key.class.sparks[1].layout.push(1);
        p.insert(key, pool);
        assert!(select(&s, &p, &[4096; 2]).is_err());
    }

    #[test]
    fn serialized_images_are_rank_local_and_free_slots_do_not_cover_experts() {
        let (mut s, mut p) = example(&[0, 1], &[1, 2, 3], 1, 4096);
        let (mut key, mut pool) = p.pop_first().unwrap();
        let mut counts = s.pools.remove(&key).unwrap();
        key.group = 1;
        counts.free_on_sparks = 1;
        pool.free_on_sparks = vec![1, 1];
        pool.inverse[1] = 8192;
        s.pools.insert(key.clone(), counts);
        p.insert(key.clone(), pool);
        s.repack_bytes = vec![8192, 8192, 4096, 4096];
        let err = select(&s, &p, &s.repack_bytes).unwrap_err();
        assert!(format!("{err:#}").contains("Spark rank 3 inverse image 8192, missing 4096 bytes"));
        s.repack_bytes[3] = 8192;
        assert_eq!(select(&s, &p, &s.repack_bytes).unwrap(), Backing::Capped);
        p.get_mut(&key).unwrap().free_on_sparks[1] = 0;
        assert!(
            format!("{:#}", select(&s, &p, &s.repack_bytes).unwrap_err())
                .contains("missing 256 bytes")
        );
    }

    #[test]
    fn complete_sparks_share_only_card_capacity_across_groups() {
        let (mut s, mut p) = example(&[0, 1], &[0, 1, 2, 3], 0, 0);
        let mut key = s.pools.keys().next().unwrap().clone();
        let counts = s.pools[&key];
        key.group = 1;
        let (_, mut other) = example(&[4, 5, 6], &[4, 5, 6, 7], 0, 0);
        let (_, mut pool) = other.pop_first().unwrap();
        pool.experts = (4..8).collect();
        for rank in &mut p.values_mut().next().unwrap().cards {
            rank.remove(&1);
        }
        s.pools.insert(key.clone(), counts);
        p.insert(key.clone(), pool);
        s.repack_bytes = vec![0; 4];
        assert_eq!(select(&s, &p, &[0; 4]).unwrap(), Backing::Complete);
        p.get_mut(&key).unwrap().sparks[1].remove(&4);
        assert!(select(&s, &p, &[0; 4]).is_err());
    }
}
