//! Spark expert pool sizing for uniform NemoChonk FITQ 2.0. Only the complete
//! inventory is executable. A capped proposal cannot change the serving mask.
use super::{spark_weights, Inventory, NemoChonkConfig, WeightArenaLayout};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{
    expert_cache::{PlanarPoolKey, PlanarProjectionKind, StartupFillPlan, StartupLayerSpec},
    memory_layout::spark_arena_driver_overhead_bytes,
    tp_units::{fitq_expert_group, fitq_spark_split},
};
use cuteafd_loader_io::formats::{
    exl3_storage::fitq_srow_header_bytes, fitq2::fitq2_marker_tile_bytes,
};
use cuteafd_loader_placement::{
    formats::fitq2::fitq2_slot_tiers, placement::expert_cache::fitq2_spark_share_bytes_for_codes,
};
use std::collections::{BTreeMap, BTreeSet};

type Expert = (usize, usize); // sublayer, global expert
type Pair = [PlanarPoolKey; 2];

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plane {
    pub slot_bytes: u64,
    pub resident: usize,
    pub overlap: usize,
    pub staging: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Rank {
    pub planes: BTreeMap<PlanarPoolKey, Plane>,
    /// Resident views, including full expert-indexed rotations and metadata.
    pub logical_bytes: u64,
    /// One serialized destination per movable plane and one canonical wire image.
    pub staging_bytes: u64,
    pub repack_bytes: u64,
    /// One attic carveout, including alignment and the two reservations above.
    pub backing_bytes: u64,
    pub driver_bytes: u64,
}

impl Rank {
    fn price(&mut self) -> Result<()> {
        let bytes = if self.staging_bytes == 0 {
            self.logical_bytes
        } else {
            self.logical_bytes
                .checked_next_multiple_of(256)
                .and_then(|v| v.checked_add(self.staging_bytes))
                .and_then(|v| v.checked_add(self.repack_bytes))
                .context("Spark expert staging overflow")?
        };
        self.backing_bytes = WeightArenaLayout::spark_backing_bytes(bytes)?;
        self.driver_bytes = spark_arena_driver_overhead_bytes(self.backing_bytes);
        Ok(())
    }
}

#[derive(Debug, Clone, Default)]
struct Group {
    rank: Rank,
    repack: BTreeMap<Pair, u64>,
    // The compiled layer keeps its original tier bindings even if it loses
    // every resident of one format. Track each plane's own empty transition.
    counts: BTreeMap<(usize, PlanarPoolKey), usize>,
    last_scale: Option<(usize, PlanarPoolKey)>,
    candidates: BTreeMap<usize, Vec<(usize, Pair)>>,
}

#[derive(Debug, Clone)]
pub struct SparkPool {
    tp: usize,
    groups: Vec<Group>,
}

/// A placement proposal only. Card-only membership requires confirmed inverse
/// transfer and mandatory masked prefill before it can become a serving epoch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Proposal {
    pub ranks: Vec<Rank>,
    pub card_only: BTreeSet<Expert>,
}

impl SparkPool {
    pub(crate) fn complete(
        cfg: &NemoChonkConfig,
        inv: &Inventory,
        plan: &StartupFillPlan,
        specs: &[StartupLayerSpec],
        ranking: Option<&BTreeMap<usize, Vec<usize>>>,
    ) -> Result<Self> {
        let h = cfg.moe.expert_latent_dim;
        let i = cfg.moe.expert_hidden_dim;
        let split = fitq_spark_split(inv.sparks, i).context("Spark pool geometry")?;
        let pinned = plan.pinned_layer_count;
        ensure!(
            pinned < inv.routed.len()
                && specs.len() == inv.routed.len()
                && specs.len() == plan.layers.len(),
            "Spark pool layer count mismatch"
        );
        let remote = &inv.routed[pinned..];
        for (idx, ((routed, spec), layer)) in
            inv.routed.iter().zip(specs).zip(&plan.layers).enumerate()
        {
            ensure!(
                routed.sublayer == spec.layer_id
                    && layer.layer_id == spec.layer_id
                    && layer.pinned_whole == (idx < pinned)
                    && layer.pinned_whole == spec.pinned_whole
                    && !routed.is_ragged
                    && !spec.gated
                    && routed.spark.len() == inv.sparks
                    && spec.experts.len() == layer.total_experts
                    && layer.total_experts == cfg.moe.num_experts,
                "Spark pool inventory mismatch at routed layer {idx}"
            );
        }
        let mut groups = vec![Group::default(); split.ep];
        for (ep, group) in groups.iter_mut().enumerate() {
            // Equal H128 slices within this TP group, distinct expert sets across EP.
            let start = ep * split.tp;
            let rank = &mut group.rank;
            rank.logical_bytes = spark_weights(remote, start).bytes();
            for peer in start + 1..start + split.tp {
                ensure!(
                    spark_weights(remote, peer).bytes() == rank.logical_bytes,
                    "asymmetric uniform Spark pool on rank {peer}"
                );
            }
            rank.price()?;
        }
        for (spec, layer) in specs[pinned..].iter().zip(&plan.layers[pinned..]) {
            let id = spec.layer_id;
            let order = ranking.and_then(|r| r.get(&id));
            if let Some(order) = order {
                let mut seen = vec![false; layer.total_experts];
                ensure!(
                    order.len() == seen.len()
                        && order
                            .iter()
                            .all(|&e| e < seen.len() && !std::mem::replace(&mut seen[e], true)),
                    "invalid Spark pool ranking for layer {id}"
                );
            }
            // All overlap goes to the hottest residents. Without statistics
            // the startup fill order is the priority order.
            for index in (0..spec.experts.len()).rev() {
                let e = order.map_or(index, |o| o[index]);
                let ep = fitq_expert_group(e, layer.total_experts, split.ep)?.ep_rank;
                let group = &mut groups[ep];
                let overlap = layer.resident_experts.binary_search(&e).is_ok();
                let [up, down] = spec.experts[e].projections.as_slice() else {
                    anyhow::bail!("expected ungated Spark expert in layer {id}")
                };
                ensure!(
                    spec.experts[e].expert_id == e
                        && up.projection == PlanarProjectionKind::Up
                        && down.projection == PlanarProjectionKind::Down,
                    "invalid Spark expert {id}/{e}"
                );
                let pair = [up, down].map(|p| PlanarPoolKey {
                    projection: p.projection,
                    code_marker: p.code_marker,
                });
                for key in pair {
                    let plane = group.rank.planes.entry(key).or_default();
                    if plane.resident == 0 {
                        // The card's own spec may already be TP-sharded. Use only
                        // its marker and the Spark rank's actual H128 width.
                        let tile = fitq2_marker_tile_bytes(key.code_marker)
                            .context("unknown Spark code")?;
                        let rows = if key.projection == PlanarProjectionKind::Down {
                            h
                        } else {
                            split.width
                        };
                        let bytes = (h / 16)
                            .checked_mul(split.width / 16)
                            .and_then(|v| v.checked_mul(tile))
                            .and_then(|v| v.checked_add(rows.checked_mul(4)?))
                            .context("Spark slot overflow")?;
                        ensure!(bytes > 0 && bytes % 256 == 0, "unaligned Spark slot");
                        plane.slot_bytes = bytes as u64;
                    }
                    *group.counts.entry((id, key)).or_default() += 1;
                    plane.resident += 1;
                    plane.overlap += usize::from(overlap);
                }
                if overlap {
                    group.candidates.entry(id).or_default().push((e, pair));
                    if let std::collections::btree_map::Entry::Vacant(entry) =
                        group.repack.entry(pair)
                    {
                        entry.insert(fitq2_spark_share_bytes_for_codes(
                            h,
                            i,
                            split.tp,
                            false,
                            up.code_marker,
                            down.code_marker,
                        )?);
                    }
                }
            }
        }
        let last = remote.last().context("missing remote layer")?.sublayer;
        for group in &mut groups {
            let codes = group
                .counts
                .keys()
                .filter_map(|&(id, key)| (id == last).then_some(key.code_marker as usize))
                .collect();
            let marker = *fitq2_slot_tiers(&codes)?
                .last()
                .context("missing final tier")?;
            group.last_scale = Some((
                last,
                PlanarPoolKey {
                    projection: PlanarProjectionKind::Down,
                    code_marker: marker as u32,
                },
            ));
        }
        Ok(Self {
            tp: split.tp,
            groups,
        })
    }

    /// Caps are physical expert arena bytes per Spark (driver tables charged
    /// separately). All TP shards must fit before any membership is returned.
    pub fn propose(&self, caps: &[u64]) -> Result<Proposal> {
        ensure!(
            caps.len() == self.tp * self.groups.len(),
            "expected one cap per Spark"
        );
        let mut result = Proposal {
            ranks: Vec::new(),
            card_only: BTreeSet::new(),
        };
        for (ep, (group, limits)) in self
            .groups
            .iter()
            .zip(caps.chunks_exact(self.tp))
            .enumerate()
        {
            let cap = *limits.iter().min().unwrap();
            let mut rank = group.rank.clone();

            if cap < rank.backing_bytes {
                let mut counts = group.counts.clone();
                // First use of a code can raise the footprint. Track the minimum
                // over all balanced prefixes, including complete residency.
                let mut minimum = rank.backing_bytes;
                // Remove equal quotas round-robin, skipping exhausted layers.
                // Only RTX residents can leave, never an uncovered expert.
                for offset in 0..group.candidates.values().map(Vec::len).max().unwrap_or(0) {
                    for (&id, experts) in &group.candidates {
                        let Some(&(e, pair)) = experts.get(offset) else {
                            continue;
                        };
                        result.card_only.insert((id, e));
                        rank.repack_bytes = rank.repack_bytes.max(group.repack[&pair]);
                        for key in pair {
                            let plane = rank.planes.get_mut(&key).unwrap();
                            if plane.staging == 0 {
                                plane.staging = 1;
                                rank.staging_bytes = rank
                                    .staging_bytes
                                    .checked_add(plane.slot_bytes)
                                    .context("Spark staging overflow")?;
                            }
                            plane.resident -= 1;
                            plane.overlap -= 1;
                            let count = counts.get_mut(&(id, key)).unwrap();
                            *count -= 1;
                            let guard = if *count == 0 {
                                empty_plane_delta(key, group.last_scale == Some((id, key)))
                            } else {
                                0
                            };
                            rank.logical_bytes = rank
                                .logical_bytes
                                .checked_sub(plane.slot_bytes)
                                .and_then(|n| n.checked_add(guard))
                                .context("Spark pool underflow")?;
                        }
                        rank.price()?;
                        minimum = minimum.min(rank.backing_bytes);
                        if rank.backing_bytes <= cap {
                            break;
                        }
                    }
                    if rank.backing_bytes <= cap {
                        break;
                    }
                }
                ensure!(
                    rank.backing_bytes <= cap,
                    "Spark rank {} needs at least {} bytes including staging and repack, cap {cap}",
                    ep * self.tp + limits.iter().position(|&v| v == cap).unwrap(),
                    minimum
                );
            }
            result.ranks.extend(std::iter::repeat_n(rank, self.tp));
        }
        Ok(result)
    }
}

// Both the tile and scale buffers keep a 16 B guard when emptied. Their
// nonempty payloads are multiples of 256 B. A scale header can absorb
// the guard in its padding, except on the final unpadded scale region.
fn empty_plane_delta(key: PlanarPoolKey, last_scale: bool) -> u64 {
    let header = fitq_srow_header_bytes(key.code_marker as usize) as u64;
    let extent = |n: u64| {
        if last_scale {
            n
        } else {
            n.next_multiple_of(256)
        }
    };
    256 + extent(header + 16) - extent(header)
}
