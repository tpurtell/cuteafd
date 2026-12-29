//! The images of GLM-5.4: what the scheduler asks of them, and the start of their tower.
use super::backend::Media;
use crate::shared::{
    qwen::{scheduler::Prompt, Encoder},
    vision::{glm54::Glm54Images, push::Contribution, still::{Options, Ready}},
};
use anyhow::{Context, Result};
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
        #[cfg(feature = "dev-glm54-video")]
        let images = if let Some(preparer) = &ready.preparer {
            images.configure_video(&mut admission);
            images.with_video_processor(preparer.config())
        } else { images };
        Self { images, admission, preparer: ready.preparer, push: ready.push }
    }
}

const ROOT_REVISION: &str = "a546af7b525aac32187222e5fcff6a67ed960a08";
const MODELING_REVISION: &str = "253bd4a79290501c0b8872347e2ce5a15a237566";

/// Mirrors python/reference/glm54_media.py::snapshot_identity. The reference runs on the BF16
/// root. FITQ rewrites the config and replaces the weight index, but copies the two media assets.
pub(super) fn snapshot_identity(snapshot: &Path) -> Result<serde_json::Value> {
    use cuteafd_loader_io::formats::fitq2::ADDENDUM;
    use cuteafd_loader_placement::plan::checkpoint::{mc::MC_MANIFEST, read_json, CoreView};
    use sha2::{Digest, Sha256};
    for file in [ADDENDUM, MC_MANIFEST] {
        let path = snapshot.join(file);
        if !path.try_exists()? { continue; }
        let manifest = read_json(&path)?;
        let source = manifest.get("source").with_context(|| format!("{file} missing source"))?
            .as_object().with_context(|| format!("{file} source must be an object"))?;
        let field = |name: &str| -> Result<&str> {
            source.get(name).with_context(|| format!("{file} missing source.{name}"))?
                .as_str().filter(|s| !s.trim().is_empty())
                .with_context(|| format!("{file} source.{name} must be a nonempty string"))
        };
        let (repo, revision) = (field("repo")?, field("revision")?);
        anyhow::ensure!(repo == "zai-org/GLM-5.4-BF16" && revision == ROOT_REVISION,
            "{file} source differs from the GLM-5.4 BF16 reference");
    }
    let mut config = CheckpointView::select_config(snapshot, CoreView::Original)?;
    for pointer in ["", "/text_config"] {
        if let Some(object) = config.pointer_mut(pointer).and_then(serde_json::Value::as_object_mut) {
            object.remove("quantization_config");
        }
    }
    let source = cuteafd_loader_glm54::families::glm54::config::BF16_CONFIG;
    anyhow::ensure!(config == serde_json::from_slice::<serde_json::Value>(source)?, "GLM-5.4 reference config differs");
    let digest = |name: &str| -> Result<String> {
        Ok(format!("{:x}", Sha256::digest(std::fs::read(snapshot.join(name))?)))
    };
    Ok(serde_json::json!({
        "snapshot_revision": ROOT_REVISION,
        "config_sha256": format!("{:x}", Sha256::digest(source)),
        "index_sha256": "a5bf1d80e3bd13d0d3009512c8757010d05adf0cd8573247d2d38d59c5d49b15",
        "tokenizer_sha256": digest("tokenizer.json")?,
        "preprocessor_sha256": digest("processor_config.json")?,
        "transformers": "5.28.0.dev0",
        "transformers_revision": MODELING_REVISION,
        "modeling_glm_loop_sha256": "2d5160fcabc47d26b7e97d932111cf12a40b8d9313cbbb87d2f096cf7063b413",
        "configuration_glm_loop_sha256": "fd5b9aae0e58d90fd347cfbc15c729f95091c8c93171c1cafdc3942b5aecc5b2",
        "masking_utils_sha256": "02b57054f1090f847466869d7e7d4d73b2a43ed7ac36c4d97dd4bc52ac70bce3",
        "modeling_rope_utils_sha256": "5b3fbc516d1448db9d8b4bc0539377e07729b4c9c2fd58a1a7dde2a54284bcca",
        "activations_sha256": "898ec4040e653ba829a6d7503b165b41355eca51eace036ac22c2e5e8f40e09b",
        "latent_attention_sha256": "55c08f929cd85a5f82eff2a0395d2fc87691eef2bccfe8a45e6585b1b4ebd4fb",
        "image_processing_pil_glm5_next_sha256": "018845c70e948be10d8d140e738a4e72afc7fa1553dc88819439998c9babacf2",
        "vision_utils_sha256": "bcecd5a92b3266b9926272a549d2b1a0f1fe7646c698c0fa19bd96f976085356",
        "sdpa_attention_sha256": "3459958b5609c45a835ea44224d816281807b375a89f9d6e8dee693136fdd782",
        "reference_adapter_sha256": format!("{:x}", Sha256::digest(include_bytes!("../../../../../../python/reference/families/glm54/model.py"))),
        "cast_ledger_sha256": format!("{:x}", Sha256::digest(include_bytes!("../../../../../../python/reference/families/glm54/f32-cast-ledger.json"))),
        "media_adapter_sha256": format!("{:x}", Sha256::digest(include_bytes!("../../../../../../python/reference/glm54_media.py"))),
        "tower_helpers_sha256": format!("{:x}", Sha256::digest(include_bytes!("../../../../../../python/reference/glm_flash_media.py"))),
    }))
}

pub(super) fn probe_features(prompt: &Prompt, media: &mut RequestMedia, cache: &mut EmbeddingCache,
    snapshot: &Path, root: Option<&Path>) -> Result<()> {
    let Some(probe) = prompt.job.probe.as_ref().filter(|p| p.spec.score_from.is_some() && !p.spec.media.is_empty()) else {
        return Ok(());
    };
    let Some(root) = root else { return Ok(()); };
    anyhow::ensure!(probe.spec.feature_scoring(), "reference features require a cold, speculation-free scoring probe with fixtures");
    probe.spec.validate_media_geometry(ImageFamily::Glm54.token_geometry())?;
    crate::shared::probe::features::apply_probe_features(&prompt.job, media, cache, root,
        &snapshot_identity(snapshot)?, MODELING_REVISION)
}
