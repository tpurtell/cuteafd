//! The DFlash2 drafter of GLM-5.4: which states of the target it reads, and what it allocates.
//!
//! A tap at boundary `b` is the residual stream before logical layer `b`, complete: whatever the engine still adds
//! later is in it. Boundary 106 is the stream before the final norm. Where a cycle of the loop ends, the damp gate
//! blends the stream before anything reads it, taps included. So the tap at boundary 82 is not the output of logical
//! layer 81. The sources are in `CONTRACT.md` of #1198, "Drafter".
use super::{config, GlmLoopConfig, LayerPlan};
use anyhow::{ensure, Context, Result};
use cuteafd_core::WindowedPlaneKvLayout;
use cuteafd_loader_placement::{placement::Demand, plan::checkpoint::read_json};
use cuteafd_loader_plan::{
    draft_physical::{gqa_checkpoint_arena_requests_with_config, GlmDflashConfig},
    draft_physical_layout::GlmDflashPhysicalLayout,
    draft_representation::{GlmDraftCapacity, GlmDraftRepresentation},
    placement::draft::remote_dflash_bridge_demands,
};
use std::path::{Path, PathBuf};

pub const MODEL: &str = "Inferact/GLM-5.4-DFlash2";
pub const REVISION: &str = "428b793910c9be5b32fe2113d88fd7c65943a44d";

/// The states a drafter reads, by logical boundary and in the order it concatenates them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftTaps {
    boundaries: Vec<usize>,
}

impl DraftTaps {
    pub fn new(plan: &LayerPlan, drafter: &GlmDflashConfig) -> Result<Self> {
        // The shared drafter names a state by the layer before it.
        let boundaries: Vec<usize> = drafter.taps.iter().map(|&layer| layer + 1).collect();
        ensure!(!boundaries.is_empty() && boundaries.windows(2).all(|pair| pair[0] < pair[1])
            && boundaries.iter().all(|&boundary| boundary <= plan.layers.len()),
            "the drafter reads the states before layers {boundaries:?}, and GLM-5.4 runs {} layers, in rising order",
            plan.layers.len());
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

/// GLM-5.4 uses each concurrent request's scheduler state slot (`0..concurrency`) as its
/// drafter ring slot, so an active drafter needs at least `concurrency` context slots.
pub fn check_context_slots(context_slots: usize, concurrency: usize) -> Result<usize> {
    ensure!(
        context_slots >= concurrency,
        "GLM-5.4 DRAFT_CONTEXT_SLOTS (--draft-context-slots) is {context_slots}, which is below concurrency {concurrency}: \
         each concurrent request uses its own state slot as its drafter ring slot; set DRAFT_CONTEXT_SLOTS to at least {concurrency} or leave it unset"
    );
    Ok(context_slots)
}

/// Resolves GLM-5.4 drafter context slots (`max(20, sequences, ceil(5/4 * concurrency))`
/// by default) and refuses explicit values below `concurrency`.
pub fn resolve_context_slots(sequences: usize, concurrency: usize, explicit: Option<usize>) -> Result<usize> {
    let slots = cuteafd_loader_plan::draft_representation::serving_draft_context_slots(
        sequences,
        concurrency,
        explicit,
    );
    check_context_slots(slots, concurrency)
}

#[derive(Debug, Clone, Copy)]
pub struct DraftRequest<'a> {
    pub snapshot: &'a Path,
    pub home: DraftHome,
    /// Sequences that keep a context, and the most that draft in one batch.
    pub context_slots: usize,
    pub sequences: usize,
    /// `DRAFT_FP8`: FP8 unless it says no.
    pub fp8: Option<bool>,
    pub kv_cache: WindowedPlaneKvLayout,
    /// SMs of the GPU that runs the drafter.
    pub sms: usize,
}

/// A checked drafter with everything it allocates. The plan counts it and the start binds it.
#[derive(Debug, Clone)]
pub struct LoopDrafter {
    pub snapshot: PathBuf,
    pub config: GlmDflashConfig,
    pub taps: DraftTaps,
    pub home: DraftHome,
    pub capacity: GlmDraftCapacity,
    pub representation: GlmDraftRepresentation,
    pub kv_cache: WindowedPlaneKvLayout,
    /// On the drafter's GPU. The target's embedding and head are not in it.
    pub layout: GlmDflashPhysicalLayout,
    /// The one arena of its weights.
    pub weights: Vec<(String, usize)>,
    /// What a drafter on GPU 1 adds on both GPUs to exchange tokens, states and logits; else empty.
    pub bridge: Vec<Demand>,
}

impl LoopDrafter {
    pub fn open(target: &GlmLoopConfig, plan: &LayerPlan, request: &DraftRequest<'_>) -> Result<Self> {
        let raw = read_json(&request.snapshot.join("config.json"))?;
        Self::check_target(&raw, plan)?;
        let config = GlmDflashConfig::from_value(&raw)?;
        ensure!(config.hidden == target.hidden && config.vocab == target.vocab_size
            && (config.mask_token as usize) < target.vocab_size,
            "the drafter has hidden size {}, {} tokens and mask token {}, and GLM-5.4 has {} and {}",
            config.hidden, config.vocab, config.mask_token, target.hidden, target.vocab_size);
        let taps = DraftTaps::new(plan, &config)?;
        // Holds even if a config names the wrong target: no GLM model without the loop has a layer this deep.
        let stored = plan.layers.iter().map(|layer| layer.physical + 1).max().unwrap_or(0);
        ensure!(taps.boundaries.last().is_some_and(|&last| last > stored),
            "the drafter reads the states before layers {:?}, which a target of {stored} layers without a loop has too; \
             GLM-5.4 drafts with {MODEL}", taps.boundaries);
        let representation = GlmDraftRepresentation::resolve_from_config(&raw, request.fp8)?;
        let capacity = GlmDraftCapacity::new(request.context_slots, request.sequences, config.block)?;
        // `Fp8Rows::W8a16` (mode 0), matching `cuteafd-family-glm54/src/families/glm54/draft.rs`.
        let layout = GlmDflashPhysicalLayout::read_tp_with_config(request.snapshot, &config, representation, capacity,
            request.sms, 0, request.kv_cache, 0, 1)?;
        let weights = gqa_checkpoint_arena_requests_with_config(request.snapshot, &config, representation, 0, 1)?;
        let bridge = match request.home {
            DraftHome::Gpu0 => Vec::new(),
            DraftHome::Gpu1 => remote_dflash_bridge_demands(config.hidden as u64, config.vocab as u64,
                config.taps.len() as u64, capacity.block_rows as u64, 0)?.demands,
        };
        Ok(Self { snapshot: request.snapshot.into(), config, taps, home: request.home, capacity, representation,
            kv_cache: request.kv_cache, layout, weights, bridge })
    }

    /// GLM-5.3's drafter has the same width, vocabulary and mask token. It counts 78 target layers and names no target.
    fn check_target(drafter: &serde_json::Value, plan: &LayerPlan) -> Result<()> {
        let layers = &drafter["num_target_layers"];
        ensure!(layers.is_null() || *layers == plan.layers.len(),
            "the drafter was trained for a target of {layers} layers, and GLM-5.4 runs {}; GLM-5.4 drafts with {MODEL}",
            plan.layers.len());
        let named = drafter["speculators_config"]["verifier"]["architectures"].as_array()
            .with_context(|| format!("the drafter does not name its target; GLM-5.4 drafts with {MODEL}"))?;
        ensure!(named.iter().any(|name| name == config::ARCHITECTURE),
            "the drafter was trained for {named:?}, not for {}; GLM-5.4 drafts with {MODEL}", config::ARCHITECTURE);
        ensure!(drafter["speculators_model_type"] == "dflash2",
            "GLM-5.4 runs DFlash2 drafters, not {}", drafter["speculators_model_type"]);
        Ok(())
    }
}

/// What a step does to the residual stream, in the order it does it.
#[cfg(any(test, feature = "test-support"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamStep {
    /// The attention and FFN of a logical layer, both added.
    Layer(usize),
    /// `glm54_loop_boundary` before this logical layer.
    Boundary(usize),
    /// A tap at this boundary.
    Tap(usize),
    FinalNorm,
}

/// Checks a step against the reference: that every layer and boundary runs once in order, and that every tap is
/// taken when the stream is the one the drafter was trained on. For the test of a schedule.
#[cfg(any(test, feature = "test-support"))]
pub fn check_stream(plan: &LayerPlan, taps: &DraftTaps, steps: &[StreamStep]) -> Result<()> {
    let mut expected = Vec::new();
    for boundary in 0..=plan.layers.len() {
        if plan.cycles.iter().any(|cycle| [cycle.logical.start, cycle.logical.end].contains(&boundary)) {
            expected.push(StreamStep::Boundary(boundary));
        }
        if taps.boundaries.contains(&boundary) { expected.push(StreamStep::Tap(boundary)); }
        expected.push(if boundary < plan.layers.len() { StreamStep::Layer(boundary) } else { StreamStep::FinalNorm });
    }
    for (at, pair) in expected.iter().zip(steps).enumerate() {
        ensure!(pair.0 == pair.1, "step {at} of the stream is {:?}, and the reference has {:?}", pair.1, pair.0);
    }
    ensure!(expected.len() == steps.len(), "{} steps of the stream, and the reference has {}", steps.len(), expected.len());
    Ok(())
}

#[cfg(test)]
mod tests;
