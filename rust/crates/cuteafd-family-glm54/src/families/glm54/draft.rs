//! The DFlash2 drafter: loaded on its card, and fed the states of the target it was trained on.
//!
//! [`LoopDrafter`] has checked the drafter against the target and counted what it allocates. It runs in the shared
//! executor on GPU 0, or on GPU 1 behind the shared bridge. Nothing switches it off.
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::ArenaTag;
use cuteafd_ffi::{programs::Programs, NativeLibrary};
use cuteafd_loader_glm54::families::glm54::draft::{DraftHome, DraftTaps, LoopDrafter};
use cuteafd_loader_placement::{placement::{graph_reserve::Resolved, planner::{CoordinatorDevices, Receipt}}, serving_capacity::WeightArenaLayout};
use std::ffi::c_void;

use super::{engine::Engine, host::Host, weights::Loaded};
use crate::shared::{
    decode_graph::{sections::warm_with_retry, sites},
    draft::{glm_drafter::GlmDrafter, home::{self, Far, Home}},
    experts::rtx::dense::is_recording,
    fp8_linear::{Fp8Rows, Fp8Scales},
    memory::weight_arena::DeviceWeightArena,
    speculation::dflash::{prefetch, DflashDrafter, DraftGraphs},
    token_io::draft_mask_row,
};

pub use crate::shared::draft::home::Target;

// This checks the family policy. With LaneSupport::One the scheduler uses
// lane 0 on both TP1 and TP2, leaving clock 1 free on the drafter's GPU.
// If the policy ever allows two lanes, keep every layout eager until we
// can check the resolved lane count or give the drafter its own clock.
pub(super) fn draft_clock_available() -> bool {
    cuteafd_loader_plan::plan::family_policy::family_policy(cuteafd_loader_glm54::plan::ID)
        .is_some_and(|policy| policy.decode_lanes.max_lanes() == 1)
}

pub struct Drafter<'a> {
    /// Must retire before common releases the workspace and bridge stream.
    pub(super) graphs: Option<DraftGraphs<'a>>,
    pub taps: DraftTaps,
    pub common: GlmDrafter<'a>,
}

impl<'a> Drafter<'a> {
    /// The drafter of a loaded target, ready to draft. `land` runs the load it is given and returns when the weights are on
    /// the card.
    ///
    /// Pushed weights are only there once their group is complete, so a drafter that loads them prepares nothing itself;
    /// [`home::prepare`] does it after `land`.
    pub fn start(library: &'a NativeLibrary, programs: &'a Programs<'a>, admitted: &LoopDrafter, engine: &Engine<'a>, host: &Host<'a>,
        graphs: bool, land: impl FnOnce(Box<dyn FnOnce() -> Result<Self> + '_>) -> Result<Self>) -> Result<Self> {
        let lead = engine.lead();
        let target = Target { embedding: lead.weights.embedding()?, bf16_head: matches!(lead.weights.head()?, Loaded::Bf16(_)),
            gpu0: lead.rank_device(), gpu1: engine.gpus.get(1).map(|gpu| gpu.rank_device()) };
        let drafter = land(Box::new(|| Self::load(library, programs, admitted, &target, Fp8Scales::Amax, graphs)))?;
        home::prepare(&drafter.common, lead.stream.device, &target, || host.target_head(engine))?;
        Ok(drafter)
    }

    pub fn load(library: &'a NativeLibrary, programs: &'a Programs<'a>, admitted: &LoopDrafter, target: &Target<'_, 'a>,
        scales: Fp8Scales, graphs: bool) -> Result<Self> {
        let config = &admitted.config;
        let far = (admitted.home == DraftHome::Gpu1)
            .then_some(Far { block_rows: admitted.capacity.block_rows, hidden: config.hidden, vocab: config.vocab });
        let home = Home::open(library, target, far)?;
        let (device, stream) = (home.device, home.stream);
        let mask = draft_mask_row(target.embedding, config.mask_token)?;
        let file = if is_recording() { Vec::new() } else {
            prefetch(&admitted.snapshot).join().map_err(|_| anyhow::anyhow!("reading the drafter panicked"))??
        };
        let common = device.own(|| {
            let arena = DeviceWeightArena::new(device,
                WeightArenaLayout::new(format!("glm54/draft/{}", device.id), admitted.weights.clone())?,
                ArenaTag::drafter_weights("glm54/draft"))?;
            let mut drafter = DflashDrafter::load_with_config(library, programs, home.projection(), &admitted.snapshot, config, file, stream,
                admitted.capacity.context_slots, admitted.capacity.max_batch_sequences, mask, false, admitted.representation,
                scales, Fp8Rows::W8a16, admitted.kv_cache, |id, name, bytes| {
                    ensure!(id == device.id, "the drafter's weights belong on device {}, not on {id}", device.id);
                    arena.view(name, bytes)
                })?;
            if graphs && draft_clock_available() {
                drafter.enable_gqa_graphs(usize::from(admitted.home == DraftHome::Gpu1));
            } else if graphs {
                tracing::warn!("GLM-5.4 decode lane policy does not guarantee a spare graph clock, drafting eagerly");
            }
            if !is_recording() { drafter.prepare_workspace()?; }
            Ok(drafter)
        })?.into_inner();
        let common = home.settle(common, &admitted.bridge)?;
        Ok(Self { graphs: None, taps: admitted.taps.clone(), common })
    }

    pub(super) fn attach_graphs(&mut self, engine: &Engine<'a>, reserves: &[Resolved]) -> Result<()> {
        ensure!(self.graphs.is_none(), "GLM-5.4 draft graphs already attached");
        let rank = usize::from(self.common.is_remote());
        let stream = self.common.graph_stream(&engine.lead().stream);
        let reserve = *reserves.get(rank).context("missing draft home graph reserve")?;
        self.graphs = self.common.attach_gqa_graphs(super::graphs::draft_names(), stream, reserve, 1)?;
        Ok(())
    }

    pub(super) fn warm_graphs(&self, engine: &Engine<'a>, placement: Option<(usize, usize)>) -> Result<()> {
        let Some(graphs) = &self.graphs else { return Ok(()) };
        let Some(_startup) = sites::startup(false) else { return Ok(()) };
        let stream = self.common.graph_stream(&engine.lead().stream);
        let keys = super::prewarm::draft_plan(engine.gpus.len(), placement, graphs.profile)?;
        graphs.bank.prewarm(|| warm_with_retry(keys, |key| graphs.warm(&self.common, stream, key),
            |key| tracing::warn!(?key, "GLM-5.4 draft graph prewarm incomplete after retry")))
    }

    /// Actual physical allocations of the drafter and, when remote, its bridge.
    pub fn allocation_receipts(&self, devices: CoordinatorDevices<'_>) -> Result<Vec<Receipt>> {
        self.common.allocation_receipts(devices, "glm54.draft")
    }

    /// Copies rows `[first, first + n)` of the stream at logical `boundary` to rows `to..` of the drafter's input. For
    /// `Op::Tap`, and only for the boundaries of [`Self::taps`].
    pub fn tap(&self, boundary: usize, hidden: *const c_void, first: usize, n: usize, to: usize) -> Result<()> {
        self.common.tap_at(layer(&self.taps, boundary)?, hidden, first, n, to)
    }
}

/// The shared drafter ignores a layer that it does not tap, so a wrong boundary must not reach it.
fn layer(taps: &DraftTaps, boundary: usize) -> Result<usize> {
    taps.at(boundary).with_context(|| format!("the drafter reads the states at boundaries {:?}, not at {boundary}",
        taps.boundaries()))
}

#[cfg(test)]
mod tests;
