//! Decode GLM-5.4 as ordered temporal pairs. Each pair has one spatial
//! grid and is followed by its first frame's timestamp in the prompt.
use super::video::VideoReader;
use anyhow::{Context, Result};
use cuteafd_loader_io::media::{ImageGrid, RgbImage, glm_video::Clip};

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
        .checked_mul(14 * 14 * 6 * plan.pairs().len())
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
