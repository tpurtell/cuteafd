//! Where the one copy of a shared drafter runs: beside the target on GPU 0, or whole on GPU 1 behind the shared bridge
//! ([`super::remote_dflash`]). The embedding and the head stay with the target on GPU 0.
use super::{glm_drafter::{self, GlmDrafter}, remote, remote_dflash::RemoteDflash};
use crate::shared::{
    memory::device::Device,
    peer_split::RankDevice,
    speculation::dflash::{DflashDrafter, TargetHead, TargetProjection},
    token_io::TokenEmbedding,
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_placement::placement::Demand;
use cuteafd_loader_plan::placement::draft::remote_dflash_bridge_demands;
use std::ffi::c_void;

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

/// What the bridge of a drafter on GPU 1 carries in one draft.
#[derive(Debug, Clone, Copy)]
pub struct Far {
    pub block_rows: usize,
    pub hidden: usize,
    pub vocab: usize,
}

/// The card and the stream a drafter is loaded on, and its bridge if that is GPU 1.
pub struct Home<'a> {
    pub device: Device<'a>,
    pub stream: *mut c_void,
    bridge: Option<remote::Prepared<'a>>,
    projection: TargetProjection,
}

impl<'a> Home<'a> {
    /// `far`: the drafter runs on GPU 1.
    pub fn open(library: &'a NativeLibrary, target: &Target<'_, 'a>, far: Option<Far>) -> Result<Self> {
        let bridge = far.map(|far| {
            let gpu1 = target.gpu1.context("the drafter runs on GPU 1, and the target does not")?;
            let extent = remote::decode_extent(far.block_rows, far.hidden, far.vocab, 0)?;
            remote::Prepared::new(library, target.gpu0, gpu1, 0, glm_drafter::IDENTITY, extent)
        }).transpose()?;
        let (device, stream) = bridge.as_ref()
            .map_or((target.gpu0.device, target.gpu0.stream), |bridge| (bridge.stream.device.id, bridge.stream.raw));
        Ok(Self { device: Device { library, id: device }, stream, bridge, projection: TargetProjection::from_bf16(target.bf16_head) })
    }

    /// How the drafter itself gets logits. Behind the bridge the head stays on GPU 0, so it projects nothing.
    pub fn projection(&self) -> TargetProjection {
        if self.bridge.is_some() { TargetProjection::Native } else { self.projection }
    }

    /// The drafter that was loaded here, as its users call it. `planned`: what the plan counted for the bridge.
    pub fn settle(self, common: DflashDrafter<'a>, planned: &[Demand]) -> Result<GlmDrafter<'a>> {
        let Some(bridge) = self.bridge else { return Ok(GlmDrafter::Local(common)) };
        let config = &common.cfg;
        let built = remote_dflash_bridge_demands(config.hidden as u64, config.vocab as u64, config.taps.len() as u64,
            (common.max_batch_sequences() * config.block) as u64, 0)?.demands;
        ensure!(built == planned, "the drafter's bridge differs from the one the plan counted");
        Ok(GlmDrafter::Remote(RemoteDflash::new(self.device.own(|| Ok(common))?, bridge, self.projection)?))
    }
}

/// After the weights are on the card and before anything is checked or served: the first draft would otherwise allocate
/// the drafter's workspace, after the check of the memory at the start. On GPU 1 the drafter borrows the embedding and
/// the head of GPU 0, which also run once before anything waits for them. `lead`: the target's first card.
pub fn prepare<'h>(drafter: &GlmDrafter<'_>, lead: Device<'_>, target: &Target<'_, '_>, head: impl FnOnce() -> TargetHead<'h>)
    -> Result<()> {
    lead.run(|| {
        drafter.prepare_workspace()?;
        target.gpu1.map_or(Ok(()), |gpu1| drafter.bind_target(gpu1, target.embedding, head()))
    })
}
