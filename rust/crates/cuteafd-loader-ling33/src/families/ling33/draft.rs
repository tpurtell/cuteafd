//! The dSpark drafter of Ling-3.3-flash (`inclusionAI/Ling-3.3-flash-dspark`): which states of the target it reads, and
//! what it allocates.
//!
//! The drafter names a state by the layer it comes out of: 55, 63 and 71. The launch list names it by the boundary
//! before the next layer: 56, 64 and 72, where 72 is the stream after the last add and before the final norm. It is a
//! kind of the shared MLA drafter and whole on one card: on GPU 0 with one card, on GPU 1 behind the shared bridge with
//! two. A Spark never holds a part of it.
use super::Ling33Config;
use anyhow::{ensure, Context, Result};
use cuteafd_core::MlaKvLayout;
use cuteafd_loader_placement::placement::Demand;
use cuteafd_loader_plan::{
    draft_representation::GlmDraftCapacity,
    formats::{dflash::MlaDraftRuntimeLayout, ling33_dspark::Ling33DsparkConfig},
    placement::draft::remote_dflash_bridge_demands,
};
use std::path::{Path, PathBuf};

pub const MODEL: &str = "inclusionAI/Ling-3.3-flash-dspark";
/// The revision that a launch takes unless it names another.
pub const REVISION: &str = "75169994ab632375fed7c84011b090390ab04abc";
/// The first upload of the weights. They load and draft almost nothing (about one accepted token in ten rounds); the
/// authors replaced the file a day later, with the config and the tensor list unchanged, so only the name tells them apart.
pub const WITHDRAWN_REVISION: &str = "209b980dcb8f20f130dabf04f279fdb4ecfe6f0c";
/// What `SPECULATOR=auto` means: no drafter until a run on the cards has shown what it gains (#1396). The launcher
/// has the same line (`ling33_auto_speculator`), and a test of the plan command holds the two together.
pub const AUTO_SPECULATOR: &str = "off";
pub const WEIGHTS: &str = "draft_model.safetensors";

/// The states the drafter reads, by boundary of the launch list and in the order it concatenates them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftTaps {
    boundaries: Vec<usize>,
}

impl DraftTaps {
    pub fn new(target: &Ling33Config, drafter: &Ling33DsparkConfig) -> Result<Self> {
        let boundaries: Vec<usize> = drafter.taps.iter().map(|&layer| layer + 1).collect();
        ensure!(!boundaries.is_empty() && boundaries.windows(2).all(|pair| pair[0] < pair[1])
            && boundaries.iter().all(|&boundary| boundary <= target.layers),
            "the drafter reads the states after layers {:?}, in rising order, and Ling-3.3-flash runs {} layers",
            drafter.taps, target.layers);
        Ok(Self { boundaries })
    }

    pub fn boundaries(&self) -> &[usize] { &self.boundaries }

    /// The layer the shared drafter calls the state at `boundary` by, if the drafter reads it.
    pub fn at(&self, boundary: usize) -> Option<usize> {
        self.boundaries.contains(&boundary).then(|| boundary - 1)
    }
}

/// The GPU that runs the drafter. The target's head and embedding are on GPU 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftHome { Gpu0, Gpu1 }

impl DraftHome {
    /// With two cards the drafter is whole on the second.
    pub fn of(gpus: usize) -> Self { if gpus > 1 { Self::Gpu1 } else { Self::Gpu0 } }
    pub fn gpu(self) -> u8 { u8::from(self == Self::Gpu1) }
}

#[derive(Debug, Clone, Copy)]
pub struct DraftRequest<'a> {
    pub snapshot: &'a Path,
    pub home: DraftHome,
    /// Requests that keep a context, and the most that draft in one round.
    pub context_slots: usize,
    pub sequences: usize,
    /// `DRAFT_KV_CACHE`: the format of the drafter's rings, which is not the target's.
    pub kv_cache: MlaKvLayout,
    /// The longest context a request has.
    pub context: usize,
    /// SMs of the GPU that runs the drafter.
    pub sms: usize,
}

/// A checked drafter with everything it allocates. The plan counts it and the start binds it.
#[derive(Debug, Clone)]
pub struct Ling33Drafter {
    pub snapshot: PathBuf,
    pub config: Ling33DsparkConfig,
    pub taps: DraftTaps,
    pub home: DraftHome,
    pub capacity: GlmDraftCapacity,
    pub kv_cache: MlaKvLayout,
    /// On the drafter's GPU. The target's embedding and head are not in it.
    pub layout: MlaDraftRuntimeLayout,
    /// The one arena of its weights.
    pub weights: Vec<(String, usize)>,
    /// What a drafter on GPU 1 adds on both GPUs to exchange tokens, states and logits; else empty.
    pub bridge: Vec<Demand>,
    /// Bytes of [`WEIGHTS`].
    pub file_bytes: u64,
}

impl Ling33Drafter {
    pub fn open(target: &Ling33Config, request: &DraftRequest<'_>) -> Result<Self> {
        ensure!(request.snapshot.file_name().is_none_or(|name| name != WITHDRAWN_REVISION),
            "{MODEL} revision {WITHDRAWN_REVISION} has the withdrawn weights, which do not draft; use {REVISION}");
        let config = Ling33DsparkConfig::read(request.snapshot)
            .with_context(|| format!("{} is not {MODEL}", request.snapshot.display()))?;
        Self::check_target(target, &config)?;
        let taps = DraftTaps::new(target, &config)?;
        config.validate_checkpoint_headers(request.snapshot)?;
        let file = request.snapshot.join(WEIGHTS);
        let file_bytes = std::fs::metadata(&file).with_context(|| format!("the drafter's weights {}", file.display()))?.len();
        let capacity = GlmDraftCapacity::new(request.context_slots, request.sequences, config.block_size)?;
        let layout = MlaDraftRuntimeLayout::ling33(&config, capacity, request.context, request.context, request.sms,
            request.kv_cache)?;
        let weights = layout.immutable_arena_requests();
        let bridge = match request.home {
            DraftHome::Gpu0 => Vec::new(),
            DraftHome::Gpu1 => remote_dflash_bridge_demands(config.hidden as u64, config.vocab_size as u64,
                config.taps.len() as u64, capacity.block_rows as u64, 0)?.demands,
        };
        Ok(Self { snapshot: request.snapshot.into(), config, taps, home: request.home, capacity,
            kv_cache: request.kv_cache, layout, weights, bridge, file_bytes })
    }

    /// The drafter embeds with the target's table and scores with the target's head, so width, vocabulary and depth must
    /// be the target's.
    fn check_target(target: &Ling33Config, drafter: &Ling33DsparkConfig) -> Result<()> {
        ensure!(drafter.hidden == target.hidden && drafter.vocab_size == target.vocab
            && (drafter.mask_token_id as usize) < target.vocab && drafter.num_target_layers == target.layers,
            "the drafter has hidden size {}, {} tokens, mask token {} and a target of {} layers, and Ling-3.3-flash has \
             {}, {} and {}", drafter.hidden, drafter.vocab_size, drafter.mask_token_id, drafter.num_target_layers,
            target.hidden, target.vocab, target.layers);
        Ok(())
    }

    /// The drafter's part of one prefix mark: a header and one request's rings.
    pub fn mark_bytes(&self) -> Result<usize> { Ok(self.layout.prefix_mark_bytes()?) }
}

#[cfg(test)]
mod tests;
