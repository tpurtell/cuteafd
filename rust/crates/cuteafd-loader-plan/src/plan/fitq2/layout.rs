//! Memory reporting for FITQ 2.0 families with cumulative routed weight arenas.
use crate::plan::layout::LayoutOptions;
use anyhow::Result;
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

/// Total routed weight bytes and the largest single Spark's share in bytes.
/// Card arenas start at one held layer. Spark charges include the zero-held case.
pub fn expert_bytes(
    held: usize,
    cards: &[Vec<WeightArenaLayout>],
    sparks: &[Vec<SparkCharge>],
) -> (u64, u64) {
    let local = match held {
        0 => 0,
        n => cards
            .iter()
            .map(|arenas| arenas[n - 1].bytes() as u64)
            .sum(),
    };
    let ranks = &sparks[held];
    let widest = ranks.iter().map(|rank| rank.experts).max().unwrap_or(0);
    (
        local + ranks.iter().map(|rank| rank.experts).sum::<u64>(),
        widest,
    )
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
        };
        let sparks = [
            vec![rank(1024), rank(768)],
            vec![rank(256), rank(768)],
            vec![],
        ];
        assert_eq!(expert_bytes(0, &cards, &sparks), (1792, 1024));
        assert_eq!(expert_bytes(1, &cards, &sparks), (1792, 768));
        assert_eq!(expert_bytes(2, &cards, &sparks), (1792, 0));
        Ok(())
    }
}
