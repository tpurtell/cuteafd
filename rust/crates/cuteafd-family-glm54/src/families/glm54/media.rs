//! The images of GLM-5.4: what the scheduler asks of them, and the start of their tower.
use super::backend::Media;
use crate::shared::{
    qwen::{scheduler::Prompt, Encoder},
    vision::{glm54::Glm54Images, push::Contribution, still::{Options, Ready}},
};
use anyhow::Result;
use cuteafd_api::openai::{media::MediaPreparer, NativeRequest};
use cuteafd_engine::media::{EmbeddingCache, EncodeJob, MediaAdmission, RequestMedia};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_glm54::families::glm54::placement::Glm54Inputs;
use cuteafd_loader_io::{media::{rope::RopePositions, ImageFamily}, V41_MAX_IMAGES};
use cuteafd_loader_placement::{placement::planner::ResolvedPlan, plan::checkpoint::CheckpointView};
use std::{path::Path, sync::Arc};

impl Media for Glm54Images {
    fn prepare(&self, job: NativeRequest, tokens: Vec<u32>, context: usize) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
        Glm54Images::prepare(self, job, tokens, context)
    }
    fn rope(&self, tokens: &[u32], job: &NativeRequest, media: &RequestMedia) -> Result<RopePositions> {
        Glm54Images::rope(self, tokens, job, media)
    }
}

/// Everything a server needs for images.
pub struct Vision {
    /// For [`Backend::new`](super::backend::Backend::new), also without a tower.
    pub images: Glm54Images,
    /// For the scheduler. Without a tower it has no encoder, and requests with images are refused.
    pub admission: MediaAdmission<Prompt, Encoder>,
    /// For `ModelProfile::with_loaded_vision`, if there is a tower.
    pub preparer: Option<Arc<MediaPreparer>>,
    /// The tower's weights, which a local tower loads together with the target's. It encodes only after their commit.
    pub push: Contribution,
}

/// Starts the tower on the card, or connects to the Sparks, where the memory plan has put it. `devices` are the cards in
/// the plan's order.
pub fn start(options: &Options, view: &CheckpointView, native_lib: &Path, library: &NativeLibrary, devices: &[i32],
    inputs: &Glm54Inputs, solved: &ResolvedPlan) -> Result<Vision> {
    // First what needs no card.
    let images = images(view, inputs.cfg.vocab_size)?;
    let tower = inputs.vision.as_ref();
    let ready = Ready::load(options, view.snapshot(), native_lib, library, devices, tower.and_then(|tower| tower.admitted(solved)),
        ImageFamily::Glm54, tower.map_or(0, |tower| tower.media_cache))?;
    Ok(Vision::new(images, ready))
}

/// The package's image tokens.
pub(super) fn images(view: &CheckpointView, vocabulary: usize) -> Result<Glm54Images> {
    Glm54Images::from_config(&view.config()?, u32::try_from(vocabulary)?)
}

impl Vision {
    pub(super) fn new(images: Glm54Images, ready: Ready) -> Self {
        let mut admission = MediaAdmission::new(EmbeddingCache::new(ready.cache_bytes), ready.encoder, 16);
        // Five of the largest images are more than the default allows. The context and the cache still limit them.
        admission.set_encode_limits(V41_MAX_IMAGES, usize::MAX);
        Self { images, admission, preparer: ready.preparer, push: ready.push }
    }
}
