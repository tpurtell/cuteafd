//! Physical budgets for FITQ 2.0 launches with SM120 coordinators and optional Spark workers.
use super::{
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
    (host_total, host_available): (u64, u64), programs: &ProgramSet) -> (Vec<Budget>, Vec<u64>) {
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
                code.push(loaded_code_allowance(family, "fitq2", gpus == 2, gpu as u8, arch, Some(programs)).bytes);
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
