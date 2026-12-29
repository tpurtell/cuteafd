//! Physical budgets for FITQ 2.0 launches with SM120 coordinators and optional Spark workers.
use crate::{
    formats::fitq2::{
        rank_arena_layout, resident_accounting, DenseProjectionStaging, Plain8Rot64Staging,
        ResidentAccounting, RoutedLayerStaging,
    },
    serving_capacity::WeightArenaLayout,
};
use anyhow::{Context, Result};
use super::{
    SparkWorkingSet,
    inventory::loaded_code_allowance,
    planner::{serving::spark_location, Baseline, Budget, Location, Phase, Refusal},
    reserve, ArchContext, ProgramSet,
};

#[derive(Debug, Clone)]
pub enum Cards {
    /// Bytes of each planned card.
    Planned(Vec<u64>),
    Measured(Vec<MeasuredCard>),
}

/// One card before any weight is on it.
#[derive(Debug, Clone, Copy)]
pub struct MeasuredCard {
    pub physical: u64,
    pub limit: u64,
    pub free: u64,
    /// Program code that is not loaded yet.
    pub pending_code: u64,
}

impl Cards {
    pub fn capacities(&self) -> Vec<u64> {
        match self {
            Self::Planned(cards) => cards.clone(),
            Self::Measured(cards) => cards.iter().map(|card| card.physical.min(card.limit)).collect(),
        }
    }
}

fn budget(id: String, locations: Vec<Location>, physical: u64, limit: u64, headroom: u64, baseline: Baseline) -> Budget {
    Budget { id, locations, physical_bytes: physical, logical_bytes: limit, headroom, baseline }
}

fn forecast(occupied: u64, source: &str, assumed: bool) -> Baseline {
    Baseline::Forecast { occupied, source: source.into(), assumed }
}

/// Return budgets in card, Spark, host order and unloaded program bytes per card.
/// Measured free memory already accounts for the CUDA context and loaded programs.
pub fn budgets_and_code(family: &str, display: &str, cards_by_gpu: &Cards, sparks: &[u64],
    (host_total, host_available): (u64, u64), programs: &[ProgramSet]) -> (Vec<Budget>, Vec<u64>) {
    let gpus = match cards_by_gpu {
        Cards::Planned(cards) => cards.len(),
        Cards::Measured(cards) => cards.len(),
    };
    let (mut budgets, mut code) = (Vec::new(), Vec::new());
    for gpu in 0..gpus {
        let location = vec![Location::coordinator(gpu as u8)];
        let headroom = reserve::gpu(family);
        match cards_by_gpu {
            Cards::Planned(cards) => {
                let arch = ArchContext::for_device("sm_120", cards[gpu]);
                code.push(loaded_code_allowance(family, "fitq2", gpus == 2, gpu as u8, arch, Some(&programs[gpu])).bytes);
                budgets.push(budget(format!("rtx{gpu}"), location, cards[gpu], cards[gpu], headroom,
                    forecast(arch.context_bytes, "CUDA context of the card", true)));
            }
            Cards::Measured(cards) => {
                let card = cards[gpu];
                code.push(card.pending_code);
                budgets.push(budget(format!("rtx{gpu}"), location, card.physical, card.limit, headroom,
                    Baseline::Sampled { free: card.free, phase: Phase::Load, source: format!("{display} sample before weights") }));
            }
        }
    }
    budgets.extend(sparks.iter().enumerate().map(|(rank, &bytes)| budget(format!("spark{rank}"), vec![spark_location(rank)],
        bytes, bytes, reserve::spark(), forecast(0, "Spark worker owned by the serving process", false))));
    budgets.push(budget("host".into(), vec![Location::HOST, Location::PINNED], host_total, host_total,
        reserve::host(host_total, reserve::DEFAULT_HOST_FLOOR),
        forecast(host_total.saturating_sub(host_available), "host memory in use outside CuteAFD", false)));
    (budgets, code)
}

/// Whether more memory could change the answer.
pub fn lacks_memory(refusal: &Refusal) -> bool {
    matches!(refusal, Refusal::Capacity { .. } | Refusal::PoolExceedsMemoryBound { .. } | Refusal::FullContextShortfall { .. }
        | Refusal::ResidentWeightLimit { .. })
}

/// What one Spark allocates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparkCharge {
    pub experts: u64,
    pub owners: u64,
    /// Loader memory released before allocating the serving owners, or why this suffix cannot load.
    pub load: Result<u64, String>,
    pub runtime: u64,
}

fn sorted(layers: &[usize]) -> Vec<usize> {
    let mut layers = layers.to_vec();
    layers.sort_unstable();
    layers
}

/// An arena holds its layers in rising order, whichever went first.
pub fn rising(staged: &[(usize, RoutedLayerStaging)]) -> Vec<&RoutedLayerStaging> {
    let mut staged = staged.iter().collect::<Vec<_>>();
    staged.sort_by_key(|(layer, _)| *layer);
    staged.into_iter().map(|(_, plan)| plan).collect()
}

/// The first held layers live on the cards. Each device packs its layers in model order.
pub fn working_set(order: &[usize], held: usize, sparks: usize) -> SparkWorkingSet {
    SparkWorkingSet { rtx_layers: sorted(&order[..held]), spark_layers: sorted(&order[held..]),
        spark_ranks: sparks, prefill_lanes: 1 }
}

/// One physical layout for each nonempty prefix in onboarding order.
pub fn card_arenas(gpu: usize, staged: &[(usize, RoutedLayerStaging)]) -> Result<Vec<WeightArenaLayout>> {
    (1..=staged.len()).map(|held| rank_arena_layout(gpu as i32, "fitq2", &rising(&staged[..held]))).collect()
}

/// Average bits per routed weight in the three projections, excluding signs and scales.
pub fn expert_bits(staged: &[(usize, RoutedLayerStaging)], cards: usize, experts: usize,
    hidden: usize, intermediate: usize) -> Result<f64> {
    let tiles = resident_accounting(&[], &[], &rising(staged))?.routed_matrix_bytes.tiles * cards as u64;
    Ok((tiles * 8) as f64 / (staged.len() * experts * 3 * hidden * intermediate) as f64)
}

/// Use the packed arena's actual payload and padding, including the unencoded dense weights.
pub fn card_accounting(arena: &WeightArenaLayout, dense: &[DenseProjectionStaging],
    staged: &[(usize, RoutedLayerStaging)], undersized: &'static str) -> Result<ResidentAccounting> {
    card_accounting_with_plain8_rot64(arena, dense, &[], staged, undersized)
}

/// Like [`card_accounting`], charging native `#1405` `plain8` (`rot_in=128, rot_out=64`) dense
/// matrices under `dense_matrix_bytes` instead of `exact_bytes` so `other_bytes == 0` and packed
/// storage is accounted explicitly.
pub fn card_accounting_with_plain8_rot64(
    arena: &WeightArenaLayout,
    dense: &[DenseProjectionStaging],
    plain8_rot64: &[Plain8Rot64Staging],
    staged: &[(usize, RoutedLayerStaging)],
    undersized: &'static str,
) -> Result<ResidentAccounting> {
    let mut accounting = resident_accounting(&[], dense, &rising(staged))?;
    for matrix in plain8_rot64 {
        let mb = matrix.matrix_bytes();
        accounting.dense_matrix_bytes.tiles += mb.tiles;
        accounting.dense_matrix_bytes.row_scales += mb.row_scales;
        accounting.dense_matrix_bytes.input_signs += mb.input_signs;
        accounting.dense_matrix_bytes.output_signs += mb.output_signs;
        accounting.total_resident_bytes += mb.total()?;
    }
    let plain = (arena.payload_bytes() as u64).checked_sub(accounting.dense_matrix_bytes.total()?)
        .context(undersized)?;
    let padding = arena.padding_bytes() as u64;
    accounting.total_resident_bytes += plain + padding - accounting.dense_arena_alignment_bytes;
    accounting.exact_bytes = plain;
    accounting.dense_arena_alignment_bytes = padding;
    accounting.peak_transient_staging_bytes = accounting
        .peak_transient_staging_bytes
        .max(crate::formats::fitq2::plain8_rot64_peak_transient_bytes(plain8_rot64));
    accounting.validate()?;
    Ok(accounting)
}
