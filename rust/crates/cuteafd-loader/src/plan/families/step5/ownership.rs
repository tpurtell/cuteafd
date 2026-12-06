//! Pre-allocation binding of the shared layer plan to native Step-5 owners.
use super::Config;
use crate::placement::{AttentionPlacement, ExpertHome, FfnMode, HopSpec, LayerAssignment,
    LayerExecutionPlan, LayerMode, Placement, PoolLimits, RoutedReplication, plan_hops,
    residual_homes};
use anyhow::{ensure, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerRank {
    pub query_heads: usize,
    pub kv_heads: usize,
    /// Whole native FFN replicas, not unqualified tensor-parallel halves.
    pub ffn: bool,
    /// Dispatches and reduces the single Spark wave. A head-split peer keeps
    /// its native shared FFN but only receives the BF16 routed result.
    pub routed_wave: bool,
}

#[derive(Debug, Clone)]
pub struct ExecutionOwnership {
    ranks: usize,
    execution: LayerExecutionPlan,
    full: Vec<bool>,
    moe: Vec<bool>,
    /// Onboarded routed layers: whole on the one GPU, or TP2 halves over two.
    onboarded: Vec<usize>,
}

impl ExecutionOwnership {
    pub fn new(cfg: &Config, ranks: usize, execution: LayerExecutionPlan) -> Result<Self> {
        ensure!(matches!(ranks, 1 | 2) && execution.modes().len() == cfg.layers,
            "Step-5 execution rank or layer count");
        ensure!((cfg.layers, cfg.heads, cfg.groups, cfg.dim, cfg.hidden, cfg.window)
            == (92, 64, 4, 192, 4096, 512)
            && cfg.full.len() == cfg.layers + cfg.mtp && cfg.moe.len() == cfg.full.len()
            && cfg.full.iter().enumerate().all(|(l, &full)| full == (l < 92 && l % 4 == 3))
            && cfg.moe[..cfg.layers].iter().enumerate().all(|(l, &moe)| moe == (3..91).contains(&l)),
            "Step-5 execution native geometry");
        ensure!(execution.spec().entry_gpu < ranks as u8 && execution.spec().head_gpu < ranks as u8,
            "Step-5 execution entry/head rank");
        ensure!(execution.spec().row_bytes == 4096 * 4 && execution.spec().rows <= 4096,
            "Step-5 residual hop geometry");
        // One execution lane; with prefill units in flight each unit slot owns
        // its hop receive slots (a hop lane per slot), so no unit's hop lands
        // in a slot another unit has not yet consumed.
        ensure!((1..=4).contains(&execution.spec().lanes), "Step-5 hop lanes are one per prefill wave (1..=4)");
        for (layer, mode) in execution.modes().iter().enumerate() {
            match mode {
                LayerMode::Whole { gpu, ffn: FfnMode::Owner } =>
                    ensure!((*gpu as usize) < ranks, "Step-5 layer {layer} owner rank"),
                LayerMode::HeadSplit => ensure!(ranks == 2 && !cfg.full[layer],
                    "Step-5 head split requires two ranks and SWA, layer {layer}"),
                LayerMode::ContextSplit => anyhow::bail!("Step-5 context split has no native cache binding"),
                LayerMode::Whole { ffn: FfnMode::Split, .. } =>
                    anyhow::bail!("Step-5 split FFN has no qualified native half-width executor"),
            }
        }
        let owners = Self { ranks, execution, full: cfg.full.clone(), moe: cfg.moe.clone(), onboarded: vec![] };
        owners.execution.validate_routed_replications(&owners.routed_replications()?)?;
        Ok(owners)
    }

    /// Binds a fixed layer ownership before any solve. The family's facts
    /// choose the modes; the executor still validates every one of them.
    pub fn for_modes(cfg: &Config, ranks: usize, modes: &[LayerMode], spec: HopSpec) -> Result<Self> {
        ensure!(modes.len() == cfg.layers, "Step-5 CSA owner extent");
        let placement = Placement {
            pool_tokens: 0, pool_limits: PoolLimits(vec![]),
            attention_placement: AttentionPlacement::Heads, attention_by_kind: vec![],
            peer_row_bytes: 0, onboard_layers: 0, max_pool_tokens_no_onboard: None,
            layers: modes.iter().enumerate().map(|(layer, &mode)| LayerAssignment { mode,
                experts: if cfg.moe[layer] { ExpertHome::Spark } else { ExpertHome::Dense } }).collect(),
            movables: vec![], expert_ranges: vec![], residual: residual_homes(modes, &spec)?,
            hops: plan_hops(modes, &spec)?, tp2: None, draft_experts: None, items: vec![],
        };
        Self::new(cfg, ranks, LayerExecutionPlan::new(&placement, spec)?)
    }

    /// Routed replies use the entry GPU intake and existing peer publication.
    /// Head exchanges between layers order reuse of the reply receive planes.
    /// TP2-onboarded layers need none: the pair's combine leaves the routed sum
    /// on every rank that holds the layer's FFN.
    pub fn routed_replications(&self) -> Result<Vec<Option<RoutedReplication>>> {
        let entry = self.execution.spec().entry_gpu;
        Ok(self.execution.modes().iter().enumerate().map(|(layer, mode)| {
            if !self.moe[layer] || self.ranks == 1 || self.onboarded(layer) { return None; }
            let slot = match mode {
                LayerMode::HeadSplit => 4,
                LayerMode::Whole { gpu, .. } if *gpu != entry => 5,
                _ => return None,
            };
            Some(RoutedReplication { source: entry, slot, storage: 1 + layer })
        }).collect())
    }

    pub fn ranks(&self) -> usize { self.ranks }

    /// Binds the solved onboarded routed layers (whole on one GPU, TP2 over two).
    pub fn with_onboarded(mut self, layers: Vec<usize>) -> Result<Self> {
        ensure!(layers.windows(2).all(|p| p[0] < p[1]) && layers.iter().all(|&l| self.moe.get(l) == Some(&true)),
            "Step-5 onboarded layers must be sorted routed target layers");
        self.onboarded = layers;
        self.execution.validate_routed_replications(&self.routed_replications()?)?;
        // Two RTX: each direction of the TP2 partial exchange reuses its
        // receive plane and flag under the same head-exchange ordering a
        // routed replication needs (slot 4 head split, slot 5 to a whole owner).
        if self.ranks == 2 {
            for from in 0..2u8 {
                let copies = self.execution.modes().iter().enumerate().map(|(layer, mode)| {
                    if !self.onboarded(layer) { return Ok(None); }
                    Ok(match (mode, self.routed_source(layer)?) {
                        (LayerMode::HeadSplit, None) => Some(RoutedReplication { source: from, slot: 4, storage: 1 }),
                        (_, Some(owner)) if usize::from(from) != owner =>
                            Some(RoutedReplication { source: from, slot: 5, storage: 2 }),
                        _ => None,
                    })
                }).collect::<Result<Vec<_>>>()?;
                self.execution.validate_routed_replications(&copies)?;
            }
        }
        Ok(self)
    }
    /// The rank whose router, routes and wire rows a TP2-onboarded layer
    /// broadcasts (a whole-owned layer's owner), or None when every FFN rank
    /// routes itself (head split).
    pub fn routed_source(&self, layer: usize) -> Result<Option<usize>> {
        Ok(match self.execution.mode(layer)? {
            LayerMode::Whole { gpu, .. } if self.ranks == 2 => Some(usize::from(gpu)),
            _ => None,
        })
    }
    pub fn onboarded(&self, layer: usize) -> bool { self.onboarded.binary_search(&layer).is_ok() }
    pub fn onboarded_layers(&self) -> &[usize] { &self.onboarded }
    pub fn execution(&self) -> &LayerExecutionPlan { &self.execution }

    pub fn validate_config(&self, cfg: &Config) -> Result<()> {
        ensure!((cfg.layers, cfg.heads, cfg.groups, cfg.dim, cfg.hidden, cfg.window)
            == (92, 64, 4, 192, 4096, 512) && cfg.full == self.full && cfg.moe == self.moe,
            "Step-5 ownership/checkpoint geometry differs");
        Ok(())
    }

    /// The engine owns one Spark-world transport, with intake on its entry GPU.
    pub fn routed_endpoints(&self) -> Result<usize> { Ok(1) }

    pub fn layer(&self, layer: usize, rank: usize) -> Result<LayerRank> {
        ensure!(rank < self.ranks, "Step-5 execution rank");
        Ok(match self.execution.mode(layer)? {
            LayerMode::Whole { gpu, .. } => {
                let owns = rank == usize::from(gpu);
                LayerRank { query_heads: if owns { 64 } else { 0 },
                    kv_heads: if owns { 4 } else { 0 }, ffn: owns,
                    routed_wave: owns && self.moe[layer] }
            }
            LayerMode::HeadSplit => LayerRank { query_heads: 32, kv_heads: 2, ffn: true,
                routed_wave: rank == 0 && self.moe[layer] },
            LayerMode::ContextSplit => unreachable!("validated modes"),
        })
    }
}

#[cfg(test)]
pub(crate) fn plan(modes: &[LayerMode], entry: u8, head: u8) -> LayerExecutionPlan {
    use crate::placement::*;
    let spec = HopSpec { storage: HopStorage::ReceiveSlots, row_bytes: 4096 * 4,
        rows: 64, lanes: 1, entry_gpu: entry, head_gpu: head,
        terminal: if matches!(modes.last(), Some(LayerMode::Whole { ffn: FfnMode::Owner, .. })) {
            TerminalHome::AttentionOwner
        } else { TerminalHome::Replicated } };
    let placement = Placement { pool_tokens: 0, pool_limits: PoolLimits(vec![]),
        attention_placement: AttentionPlacement::Layers, attention_by_kind: vec![],
        peer_row_bytes: 0, onboard_layers: 0, max_pool_tokens_no_onboard: None,
        layers: modes.iter().map(|&mode| LayerAssignment { mode, experts: ExpertHome::Spark }).collect(),
        movables: vec![], expert_ranges: vec![], residual: residual_homes(modes, &spec).unwrap(),
        hops: plan_hops(modes, &spec).unwrap(), tp2: None, draft_experts: None, items: vec![] };
    LayerExecutionPlan::new(&placement, spec).unwrap()
}
