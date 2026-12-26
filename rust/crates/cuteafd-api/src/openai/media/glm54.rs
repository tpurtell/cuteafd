//! Decode GLM-5.4 as ordered temporal pairs. Each pair has one spatial
//! grid and is followed by its first frame's timestamp in the prompt.
use super::{MediaPreparer, PreparedImage, PreprocessId, video::VideoReader};
use anyhow::{Context, Result};
use cuteafd_core::media::ImagePixels;
use cuteafd_loader_io::media::ImageFamily;
use cuteafd_loader_io::media::{ImageGrid, RgbImage, glm_video::Clip};
use sha2::{Digest, Sha256};
use std::sync::Arc;

const RGB_PAIR_BYTES_PER_CELL: usize = 14 * 14 * 3 * 2;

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
        let mut hash = Sha256::new();
        hash.update(b"cuteafd-glm54-temporal-pair-v1");
        hash.update(cfg.id().0);
        let processor = PreprocessId(hash.finalize().into());
        let mut prompt = String::new();
        let mut pairs = Vec::new();
        let mut cost = *used;
        decode_pairs(reader, |grid, [first, second], stamp| {
            let tokens = grid.h as usize * grid.w as usize / 4;
            // The current still owner's canvas allowance covers both RGB planes.
            anyhow::ensure!(
                tokens * 2 <= cfg.max_image_tokens,
                "GLM video pair exceeds tower canvas"
            );
            cost = cost
                .checked_add(first.data.len() * 2)
                .filter(|&n| n <= self.limits.decoded_bytes)
                .context("GLM video pairs exceed request budget")?;
            let pixels = ImagePixels::full(first.width, first.height * 2);
            let rgb8: Arc<[u8]> = [first.data, second.data].concat().into();
            let encoder = self.encoder();
            let key = PreparedImage::key_for_pixels(encoder, processor, grid, &rgb8, pixels)?;
            pairs.push(Arc::new(PreparedImage {
                key,
                encoder,
                processor,
                grid,
                rgb8,
                pixels,
                tokens,
            }));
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
