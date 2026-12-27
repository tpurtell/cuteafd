//! The DFlash2 drafter: loaded on its card, and fed the states of the target it was trained on.
//!
//! [`LoopDrafter`] has checked the drafter against the target and counted what it allocates. It runs in the shared
//! executor on GPU 0, or on GPU 1 behind the shared bridge. Nothing switches it off.
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::ArenaTag;
use cuteafd_ffi::{programs::Programs, NativeLibrary};
use cuteafd_loader_glm54::families::glm54::draft::{DraftHome, DraftTaps, LoopDrafter};
use cuteafd_loader_placement::{placement::planner::{CoordinatorDevices, Receipt}, serving_capacity::WeightArenaLayout};
use std::ffi::c_void;

use super::{engine::Engine, host::Host, weights::Loaded};
use crate::shared::{
    draft::{glm_drafter::GlmDrafter, home::{self, Far, Home}},
    experts::rtx::dense::is_recording,
    fp8_linear::{Fp8Rows, Fp8Scales},
    memory::weight_arena::DeviceWeightArena,
    speculation::dflash::{prefetch, DflashDrafter},
    token_io::draft_mask_row,
};

pub use crate::shared::draft::home::Target;

pub struct Drafter<'a> {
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
        land: impl FnOnce(Box<dyn FnOnce() -> Result<Self> + '_>) -> Result<Self>) -> Result<Self> {
        let lead = engine.lead();
        let target = Target { embedding: lead.weights.embedding()?, bf16_head: matches!(lead.weights.head()?, Loaded::Bf16(_)),
            gpu0: lead.rank_device(), gpu1: engine.gpus.get(1).map(|gpu| gpu.rank_device()) };
        let drafter = land(Box::new(|| Self::load(library, programs, admitted, &target, Fp8Scales::Amax)))?;
        home::prepare(&drafter.common, lead.stream.device, &target, || host.target_head(engine))?;
        Ok(drafter)
    }

    pub fn load(library: &'a NativeLibrary, programs: &'a Programs<'a>, admitted: &LoopDrafter, target: &Target<'_, 'a>,
        scales: Fp8Scales) -> Result<Self> {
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
            let drafter = DflashDrafter::load_with_config(library, programs, home.projection(), &admitted.snapshot, config, file, stream,
                admitted.capacity.context_slots, admitted.capacity.max_batch_sequences, mask, false, admitted.representation,
                scales, Fp8Rows::W8a16, admitted.kv_cache, |id, name, bytes| {
                    ensure!(id == device.id, "the drafter's weights belong on device {}, not on {id}", device.id);
                    arena.view(name, bytes)
                })?;
            if !is_recording() { drafter.prepare_workspace()?; }
            Ok(drafter)
        })?.into_inner();
        let common = home.settle(common, &admitted.bridge)?;
        Ok(Self { taps: admitted.taps.clone(), common })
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
