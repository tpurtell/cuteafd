//! The DFlash2 drafter: loaded on its card, and fed the states of the target it was trained on.
//!
//! [`LoopDrafter`] has checked the drafter against the target and counted what it allocates. It runs in the shared
//! executor on GPU 0, or on GPU 1 behind the shared bridge. Nothing switches it off.
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::ArenaTag;
use cuteafd_ffi::{programs::Programs, NativeLibrary};
use cuteafd_loader_glm54::families::glm54::draft::{DraftHome, DraftTaps, LoopDrafter};
use cuteafd_loader_placement::{placement::planner::{CoordinatorDevices, Receipt}, serving_capacity::WeightArenaLayout};
use cuteafd_loader_plan::placement::draft::remote_dflash_bridge_demands;
use std::ffi::c_void;

use super::{engine::Engine, host::Host, weights::Loaded};
use crate::shared::{
    draft::{glm_drafter::{self, GlmDrafter}, remote, remote_dflash::RemoteDflash},
    experts::rtx::dense::is_recording,
    fp8_linear::{Fp8Rows, Fp8Scales},
    memory::{device::Device, weight_arena::DeviceWeightArena},
    peer_split::RankDevice,
    speculation::dflash::{prefetch, DflashDrafter, TargetProjection},
    token_io::{draft_mask_row, TokenEmbedding},
};

/// What the drafter shares with the target.
pub struct Target<'e, 'a> {
    pub embedding: &'e TokenEmbedding<'a>,
    /// The head is stored in BF16; the drafter then launches it itself. An encoded head brings its own launch.
    pub bf16_head: bool,
    /// The stream of GPU 0 that writes the states.
    pub gpu0: RankDevice,
    /// The target's stream on GPU 1, for a drafter that runs there.
    pub gpu1: Option<RankDevice>,
}

pub struct Drafter<'a> {
    pub taps: DraftTaps,
    pub common: GlmDrafter<'a>,
}

impl<'a> Drafter<'a> {
    /// The drafter of a loaded target, ready to draft. `land` runs the load it is given and returns when the weights are on
    /// the card.
    ///
    /// Pushed weights are only there once their group is complete, so a drafter that loads them prepares nothing itself.
    /// Without the two steps after `land`, the first draft would allocate the drafter's workspace, after the check of the
    /// memory at the start.
    pub fn start(library: &'a NativeLibrary, programs: &'a Programs<'a>, admitted: &LoopDrafter, engine: &Engine<'a>, host: &Host<'a>,
        land: impl FnOnce(Box<dyn FnOnce() -> Result<Self> + '_>) -> Result<Self>) -> Result<Self> {
        let lead = engine.lead();
        let target = Target { embedding: lead.weights.embedding()?, bf16_head: matches!(lead.weights.head()?, Loaded::Bf16(_)),
            gpu0: lead.rank_device(), gpu1: engine.gpus.get(1).map(|gpu| gpu.rank_device()) };
        let drafter = land(Box::new(|| Self::load(library, programs, admitted, &target, Fp8Scales::Amax)))?;
        lead.stream.device.run(|| {
            drafter.common.prepare_workspace()?;
            // On GPU 1 it borrows the embedding and the head of GPU 0, which also run once before anything waits for them.
            target.gpu1.map_or(Ok(()), |gpu1| drafter.common.bind_target(gpu1, target.embedding, host.target_head(engine)))
        })?;
        Ok(drafter)
    }

    pub fn load(library: &'a NativeLibrary, programs: &'a Programs<'a>, admitted: &LoopDrafter, target: &Target<'_, 'a>,
        scales: Fp8Scales) -> Result<Self> {
        let projection = TargetProjection::from_bf16(target.bf16_head);
        let config = &admitted.config;
        let bridge = match admitted.home {
            DraftHome::Gpu0 => None,
            DraftHome::Gpu1 => {
                let gpu1 = target.gpu1.context("the drafter runs on GPU 1, and the target does not")?;
                let extent = remote::decode_extent(admitted.capacity.block_rows, config.hidden, config.vocab, 0)?;
                Some(remote::Prepared::new(library, target.gpu0, gpu1, 0, glm_drafter::IDENTITY, extent)?)
            }
        };
        let (device, stream) = bridge.as_ref()
            .map_or((target.gpu0.device, target.gpu0.stream), |bridge| (bridge.stream.device.id, bridge.stream.raw));
        let device = Device { library, id: device };
        let mask = draft_mask_row(target.embedding, config.mask_token)?;
        let file = if is_recording() { Vec::new() } else {
            prefetch(&admitted.snapshot).join().map_err(|_| anyhow::anyhow!("reading the drafter panicked"))??
        };
        let common = device.own(|| {
            let arena = DeviceWeightArena::new(device,
                WeightArenaLayout::new(format!("glm54/draft/{}", device.id), admitted.weights.clone())?,
                ArenaTag::drafter_weights("glm54/draft"))?;
            // Behind the bridge the head stays on GPU 0, so the drafter projects nothing itself.
            let own = if bridge.is_some() { TargetProjection::Native } else { projection };
            let drafter = DflashDrafter::load_with_config(library, programs, own, &admitted.snapshot, config, file, stream,
                admitted.capacity.context_slots, admitted.capacity.max_batch_sequences, mask, false, admitted.representation,
                scales, Fp8Rows::W8a16, admitted.kv_cache, |id, name, bytes| {
                    ensure!(id == device.id, "the drafter's weights belong on device {}, not on {id}", device.id);
                    arena.view(name, bytes)
                })?;
            if !is_recording() { drafter.prepare_workspace()?; }
            Ok(drafter)
        })?.into_inner();
        let common = match bridge {
            None => GlmDrafter::Local(common),
            Some(bridge) => {
                let built = remote_dflash_bridge_demands(config.hidden as u64, config.vocab as u64, config.taps.len() as u64,
                    (common.max_batch_sequences() * common.cfg.block) as u64, 0)?.demands;
                ensure!(built == admitted.bridge, "the drafter's bridge differs from the one the plan counted");
                GlmDrafter::Remote(RemoteDflash::new(device.own(|| Ok(common))?, bridge, projection)?)
            }
        };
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
