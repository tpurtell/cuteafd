//! Memory reporting for FITQ 2.0 families with cumulative routed weight arenas.
use crate::plan::layout::LayoutOptions;
use anyhow::{Context, Result};
use cuteafd_core::memory_layout::{DeviceKind, DeviceLayout};
use cuteafd_loader_placement::{
    placement::{
        fitq2_admission::{Cards, MeasuredCard, SparkCharge},
        planner::{serving::spark_location, Budget, ResolvedPlan},
        reserve, Placement,
    },
    serving_capacity::WeightArenaLayout,
};

pub fn cards(options: &LayoutOptions, family: &str) -> Result<Cards> {
    Ok(match options.measured_cards(family)? {
        Some(sampled) => Cards::Measured(
            sampled
                .iter()
                .map(|card| MeasuredCard {
                    physical: card.physical_bytes,
                    limit: card.logical_bytes,
                    free: card.free_bytes,
                    pending_code: card.pending_code(),
                })
                .collect(),
        ),
        None => Cards::Planned(options.rtx_bytes.clone()),
    })
}

#[derive(Debug, PartialEq, Eq)]
pub struct ExpertBytes {
    pub total: u64,
    pub widest: u64,
}

impl ExpertBytes {
    /// No routed weights means no Spark share, including all-empty plans.
    pub fn spark_rank_share(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.widest as f64 / self.total as f64
        }
    }
}

/// Card arenas start at one held layer. Spark charges include the zero-held case.
pub fn expert_bytes(
    held: usize,
    cards: &[Vec<WeightArenaLayout>],
    sparks: &[Vec<SparkCharge>],
) -> Result<ExpertBytes> {
    let ranks = sparks
        .get(held)
        .context("held layer count has no Spark charges")?;
    let mut total = 0u64;
    if held > 0 {
        for arenas in cards {
            let arena = arenas
                .get(held - 1)
                .context("held layer count has no card arena")?;
            total = total
                .checked_add(arena.bytes() as u64)
                .context("card expert byte total overflow")?;
        }
    }
    let mut widest = 0;
    for rank in ranks {
        total = total
            .checked_add(rank.experts)
            .context("routed expert byte total overflow")?;
        widest = widest.max(rank.experts);
    }
    Ok(ExpertBytes { total, widest })
}

pub fn devices(
    family: &str,
    placed: &Placement,
    solved: &ResolvedPlan,
    budgets: &[Budget],
    spark_capacities: impl Iterator<Item = u64>,
    dense_bytes: impl Fn(usize) -> usize,
    notes: &mut Vec<String>,
) -> Result<Vec<DeviceLayout>> {
    let mut devices = Vec::new();
    for (gpu, items) in placed.items.iter().enumerate() {
        let mut items = items.clone();
        items.extend(reserve::gpu_item(family));
        notes.push(format!(
            "rtx{gpu}: dense weights {:.2} GiB",
            dense_bytes(gpu) as f64 / (1u64 << 30) as f64
        ));
        devices.push(DeviceLayout {
            kind: DeviceKind::Rtx,
            index: gpu as u32,
            capacity_bytes: budgets[gpu].physical_bytes.min(budgets[gpu].logical_bytes),
            worker_budget_bytes: 0,
            items,
            kv_tokens: placed.pool_tokens,
        });
    }
    for (rank, capacity) in spark_capacities.enumerate() {
        devices.push(DeviceLayout {
            kind: DeviceKind::Spark,
            index: rank as u32,
            capacity_bytes: capacity,
            worker_budget_bytes: capacity,
            items: solved.items(spark_location(rank))?,
            kv_tokens: 0,
        });
    }
    Ok(devices)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampled_card_keeps_physical_and_logical_limits_and_pending_code() -> Result<()> {
        use crate::plan::card_memory::{CardMemorySample, CardMemorySamples};
        let mut options = LayoutOptions::default();
        options.rtx_bytes = vec![80 << 30];
        assert!(
            matches!(cards(&options, "ling33")?, Cards::Planned(bytes) if bytes == options.rtx_bytes)
        );
        options.card_memory_samples = Some(CardMemorySamples {
            origin: "startup".into(),
            family: Some("ling33".into()),
            gpus: vec![CardMemorySample {
                device: 1,
                total_bytes: 96 << 30,
                free_bytes: 92 << 30,
                context_bytes: 1 << 30,
                pending_code_bytes: Some(64 << 20),
                sms: None,
            }],
        });
        assert!(cards(&options, "glm54").is_err());
        let Cards::Measured(sampled) = cards(&options, "ling33")? else {
            panic!("expected measured card")
        };
        let card = sampled[0];
        assert_eq!((card.physical, card.limit), (96 << 30, 80 << 30));
        assert_eq!((card.free, card.pending_code), (92 << 30, 64 << 20));
        Ok(())
    }

    #[test]
    fn routed_totals_select_one_cumulative_arena_per_card_and_exclude_worker_overhead() -> Result<()>
    {
        let arena = |bytes| WeightArenaLayout::new("card", [("weight".into(), bytes)]);
        let cards = [
            vec![arena(256)?, arena(768)?],
            vec![arena(512)?, arena(1024)?],
        ];
        let rank = |experts| SparkCharge {
            experts,
            owners: 64,
            runtime: 128,
            load: Ok(0),
        };
        let sparks = [
            vec![rank(1024), rank(768)],
            vec![rank(256), rank(768)],
            vec![],
        ];
        assert_eq!(
            expert_bytes(0, &cards, &sparks)?,
            ExpertBytes {
                total: 1792,
                widest: 1024
            }
        );
        let mixed = expert_bytes(1, &cards, &sparks)?;
        assert_eq!(
            mixed,
            ExpertBytes {
                total: 1792,
                widest: 768
            }
        );
        assert_eq!(mixed.spark_rank_share(), 768.0 / 1792.0);
        assert_eq!(
            expert_bytes(2, &cards, &sparks)?,
            ExpertBytes {
                total: 1792,
                widest: 0
            }
        );
        Ok(())
    }

    #[test]
    fn empty_routing_has_zero_share_and_invalid_charges_fail() -> Result<()> {
        assert_eq!(expert_bytes(0, &[], &[vec![]])?.spark_rank_share(), 0.0);
        assert!(expert_bytes(1, &[], &[vec![]]).is_err());
        assert!(expert_bytes(1, &[vec![]], &[vec![], vec![]]).is_err());
        let rank = |experts| SparkCharge {
            experts,
            owners: 0,
            runtime: 0,
            load: Ok(0),
        };
        assert!(expert_bytes(0, &[], &[vec![rank(u64::MAX), rank(1)]]).is_err());
        Ok(())
    }
}
