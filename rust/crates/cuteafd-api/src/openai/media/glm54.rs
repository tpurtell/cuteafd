//! Decode GLM-5.4 as ordered temporal pairs. Each pair has one spatial
//! grid and is followed by its first frame's timestamp in the prompt.
use super::{MediaPreparer, PreparedImage, video::VideoReader};
use anyhow::{Context, Result};
use cuteafd_loader_io::media::ImageFamily;
use cuteafd_loader_io::media::{ImageGrid, RgbImage, glm_video::Clip};
use std::sync::Arc;

const RGB_PAIR_BYTES_PER_CELL: usize = 14 * 14 * 3 * 2;

pub(crate) fn validate_processor(snapshot: &std::path::Path) -> Result<()> {
    use anyhow::ensure;
    let doc: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(snapshot.join("processor_config.json"))?)?;
    let video = &doc["video_processor"];
    ensure!(
        doc["processor_class"] == "Glm5NextProcessor"
            && video["video_processor_type"] == "Glm5NextVideoProcessor"
            && video["fps"].as_f64() == Some(2.0)
            && video["min_image_tokens"] == 16
            && video["max_image_tokens"] == 240000
            && video["patch_size"] == 14
            && video["temporal_patch_size"] == 2
            && video["merge_size"] == 2
            && video["patch_expand_factor"] == 1
            && video["do_rescale"] == true,
        "unsupported GLM-5.4 video processor"
    );
    for key in [
        "image_mean",
        "image_std",
        "rescale_factor",
        "resample",
        "do_normalize",
        "do_resize",
    ] {
        ensure!(
            video[key] == doc["image_processor"][key],
            "GLM-5.4 image and video processors disagree on {key}"
        );
    }
    for (key, value) in [("max_frames", 2048), ("max_duration", 0)] {
        ensure!(
            video.get(key).is_none_or(|v| v == value),
            "unsupported GLM-5.4 video {key}"
        );
    }
    Ok(())
}

/// Streams pairs to the caller without keeping the whole movie in memory.
/// Publish the collected jobs only after the decoder has checked the tail.
pub fn decode_pairs(
    reader: VideoReader,
    mut emit: impl FnMut(ImageGrid, [RgbImage; 2], String) -> Result<()>,
) -> Result<()> {
    let plan = Clip::plan(
        reader.dimensions(),
        reader.frames(),
        reader.fps().context("GLM video needs a frame rate")?,
    )?;
    let grid = plan.grid();
    let bytes = (grid.h as usize * grid.w as usize)
        .checked_mul(RGB_PAIR_BYTES_PER_CELL * plan.pairs().len())
        .context("GLM video pair size overflow")?;
    anyhow::ensure!(
        bytes <= reader.decoded_budget(),
        "GLM video pairs exceed decode budget"
    );
    reader.decode_bounded(
        plan.indices(),
        cuteafd_loader_io::media::glm_video::MAX_SAMPLES,
        |read| {
            for ([a, b], timestamp) in plan.pairs() {
                let first = plan.frame(read()?)?;
                let second = if a == b {
                    first.clone()
                } else {
                    plan.frame(read()?)?
                };
                emit(plan.grid(), [first, second], timestamp)?;
            }
            Ok(())
        },
    )
}

impl MediaPreparer {
    /// Build the replacement for a rendered GLM video placeholder. The caller
    /// retains the outer video markers. Image row expansion happens in the scheduler.
    pub fn glm54_clip(
        &self,
        reader: VideoReader,
        used: &mut usize,
    ) -> Result<(String, Vec<Arc<PreparedImage>>)> {
        let cfg = self.config();
        anyhow::ensure!(
            cfg.family == ImageFamily::Glm54
                && cfg.patch == 14
                && cfg.temporal == 2
                && cfg.merge == 2,
            "GLM-5.4 clip needs its own tower"
        );
        let mut prompt = String::new();
        let mut pairs = Vec::new();
        let mut cost = *used;
        decode_pairs(reader, |grid, [first, second], stamp| {
            cost = cost
                .checked_add(first.data.len() * 2)
                .filter(|&n| n <= self.limits.decoded_bytes)
                .context("GLM video pairs exceed request budget")?;
            let rgb8 = self
                .video_rgb
                .lock()
                .map_err(|_| anyhow::anyhow!("video RGB ledger unavailable"))?
                .retain_pair(
                    [first.data, second.data].concat(),
                    self.limits.decoded_bytes,
                )?;
            pairs.push(Arc::new(cfg.glm54_pair(self.encoder(), grid, rgb8)?));
            prompt.push_str("<|begin_of_image|><|image|><|end_of_image|>");
            prompt.push_str(&stamp);
            Ok(())
        })?;
        *used = cost;
        Ok((prompt, pairs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::media::MediaLimits;
    use std::time::{Duration, Instant};

    #[test]
    #[ignore = "GLM54_SNAPSHOT, CUTEAFD_GLM54_VIDEO and pinned Glm5NextProcessor + GlmLoopModel chat oracle"]
    fn glm_video_checkpoint_chat() -> Result<()> {
        use crate::openai::{
            ModelEncoding, ModelProfile, Rejection, build, chat::glm5::GlmEncoding,
            media::ImageUrlFetch,
        };
        use base64::{Engine, engine::general_purpose::STANDARD};
        use cuteafd_loader_io::media::{EncoderId, ProcessorConfig};
        use serde_json::{Value, json};
        let snapshot = std::path::PathBuf::from(std::env::var("GLM54_SNAPSHOT")?);
        let oracle: Value =
            serde_json::from_reader(std::fs::File::open(std::env::var("CUTEAFD_GLM54_CHAT")?)?)?;
        let config = ProcessorConfig::from_snapshot(&snapshot, ImageFamily::Glm54)?;
        let mut preparer = MediaPreparer::new(config, EncoderId([1; 32]), ImageUrlFetch::Off, 1)?;
        preparer.limits.decoded_bytes = 17 * 224 * 168 * 6;
        let preparer = Arc::new(preparer);
        let profile = ModelProfile::new(
            "glm54",
            ModelEncoding::Glm(Arc::new(GlmEncoding::from_snapshot(&snapshot)?)),
        )
        .with_tokenizer(&snapshot)?
        .with_loaded_vision(preparer.clone())
        .with_glm54_video(&snapshot)?;
        let url = format!(
            "data:video/mp4;base64,{}",
            STANDARD.encode(std::fs::read(std::env::var("CUTEAFD_GLM54_VIDEO")?)?)
        );
        let body = json!({"model":"glm54","messages":[{"role":"user","content":[
            {"type":"video_url","video_url":{"url":url}}, {"type":"text","text":"Describe the clip."}]}]});
        let built = build(&profile, Default::default(), &Default::default(), body)
            .map_err(|err| anyhow::anyhow!(err.message))?;
        assert_eq!(built.work.videos, [0]);
        assert_eq!(built.prompt, oracle["prompt"].as_str().unwrap());
        let decode = || preparer.prepare_visual(&built.work.media, &[], &built.work.videos);
        let (prepared, prompts) = decode()?;
        assert_eq!(prepared.image_tokens, 17 * 48);
        assert_eq!(prompts.len(), 1);
        assert_eq!(
            prompts[0].replace("<|image|>", &"<|image|>".repeat(48)),
            oracle["replacement"].as_str().unwrap()
        );
        let (text, literals) = super::super::glimmer::expand_marker(
            built.prompt,
            built.literal_spans,
            &prompts,
            "<|video|>",
        )?;
        let ids = cuteafd_loader_io::encode_tokenizer_prompt(&snapshot, &text, &literals)?;
        let images: Vec<_> = prepared.images.iter().map(|p| (**p).clone()).collect();
        let cfg = serde_json::from_reader(std::fs::File::open(snapshot.join("config.json"))?)?;
        let expanded = cuteafd_loader_io::media::SpanExpander::from_config(&cfg, 154880)?
            .expand(&ids, &images, 4096)?;
        assert_eq!(json!(expanded.tokens), oracle["ids"]);
        let busy = Rejection::visual_media(
            decode()
                .err()
                .context("second request must exceed live RGB budget")?,
        );
        assert_eq!(busy.status.as_u16(), 503);
        assert!(busy.retry);
        drop(images);
        drop(prepared);
        assert_eq!(decode()?.0.images.len(), 17);
        Ok(())
    }

    #[test]
    #[ignore = "requires FFmpeg and CUTEAFD_GLM54_LONG_VIDEO (4096 frames, 4 fps, 28x28)"]
    fn glm_video_full_sample_bound() -> Result<()> {
        let bytes = std::fs::read(std::env::var("CUTEAFD_GLM54_LONG_VIDEO")?)?;
        let open = |decoded_bytes| {
            VideoReader::open(
                bytes.clone(),
                &MediaLimits {
                    decoded_bytes,
                    ..Default::default()
                },
                Instant::now() + Duration::from_secs(30),
            )
        };
        let total = 28 * 28 * 3 * 2048;
        let err = decode_pairs(open(total - 1)?, |_, _, _| panic!()).unwrap_err();
        assert!(err.to_string().contains("exceed decode budget"));
        let mut pairs = 0;
        decode_pairs(open(total)?, |_, _, stamp| {
            assert_eq!(stamp, format!("{pairs}.0 seconds"));
            pairs += 1;
            Ok(())
        })?;
        assert_eq!(pairs, 1024);
        Ok(())
    }

    #[test]
    #[ignore = "requires FFmpeg and CUTEAFD_GLM54_VIDEO (66 frames, 4 fps, 224x168)"]
    fn glm_video_selected_pixels_match_full_decode() -> Result<()> {
        let bytes = std::fs::read(std::env::var("CUTEAFD_GLM54_VIDEO")?)?;
        let open = || {
            VideoReader::open(
                bytes.clone(),
                &MediaLimits::default(),
                Instant::now() + Duration::from_secs(30),
            )
        };
        let frames = open()?.decode(&(0..66).collect::<Vec<_>>(), |read| {
            (0..66).map(|_| read()).collect::<Result<Vec<_>>>()
        })?;
        let mut count = 0;
        decode_pairs(open()?, |grid, [first, second], stamp| {
            assert_eq!(grid, ImageGrid { t: 1, h: 12, w: 16 });
            let sample = |i: usize| i.min(32) * 62 / 32;
            let a = sample(count * 2);
            assert_eq!(first, frames[a]);
            assert_eq!(second, frames[sample(count * 2 + 1)]);
            assert_eq!(stamp, format!("{:.1} seconds", a as f64 / 4.));
            count += 1;
            Ok(())
        })?;
        assert_eq!(count, 17);
        Ok(())
    }
}
