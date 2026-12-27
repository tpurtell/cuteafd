//! GLM-5.4 temporal sampling and shared clip geometry. Transformers 253bd4a7,
//! Glm5NextVideoProcessor.sample_frames, smart_resize and replace_frame_token_id.
use super::{GLM54_MAX_IMAGE_TOKENS, ImageGrid, Result, RgbImage, glm_canvas, glm_resize, invalid};

use super::{EncoderId, ImageFamily, PreparedImage, PreprocessId, ProcessorConfig};
use cuteafd_core::media::ImagePixels;
use sha2::{Digest, Sha256};
use std::sync::Arc;

pub const MAX_SAMPLES: usize = 2048;
const FACTOR: u32 = 28;
const MIN_AREA: u64 = 16 * 28 * 28;

impl ProcessorConfig {
    /// Explicit layout discriminator carried by PreparedImage and its cache key.
    /// The same grid with one RGB plane uses the ordinary still processor ID.
    pub(super) fn glm54_pair_id(&self) -> PreprocessId {
        let mut hash = Sha256::new();
        hash.update(b"cuteafd-glm54-temporal-pair-v1");
        hash.update(self.id().0);
        PreprocessId(hash.finalize().into())
    }

    /// Two consecutive, complete RGB rasters for one temporal patch.
    pub fn glm54_pair(
        &self,
        encoder: EncoderId,
        grid: ImageGrid,
        rgb8: Arc<[u8]>,
    ) -> Result<PreparedImage> {
        let [width, height] = pair_canvas(grid)?;
        let tokens = grid.h as usize * grid.w as usize / 4;
        if self.family != ImageFamily::Glm54
            || self.temporal != 2
            || self.patch != 14
            || self.merge != 2
            || tokens * 2 > self.max_image_tokens
        {
            return Err(invalid("GLM video pair exceeds or mismatches tower canvas"));
        }
        let pixels = ImagePixels::full(width, height);
        let processor = self.glm54_pair_id();
        let key = PreparedImage::key_for_pixels(encoder, processor, grid, &rgb8, pixels)?;
        Ok(PreparedImage {
            key,
            encoder,
            processor,
            grid,
            rgb8,
            pixels,
            tokens,
        })
    }
}

pub(super) fn pair_canvas(grid: ImageGrid) -> Result<[u32; 2]> {
    if grid.t != 1 || grid.h == 0 || grid.w == 0 || grid.h % 2 != 0 || grid.w % 2 != 0 {
        return Err(invalid("invalid GLM video pair grid"));
    }
    let width = grid
        .w
        .checked_mul(14)
        .ok_or_else(|| invalid("GLM video pair width overflow"))?;
    let height = grid
        .h
        .checked_mul(28)
        .ok_or_else(|| invalid("GLM video pair height overflow"))?;
    Ok([width, height])
}

/// One visual grid per consecutive pair, as in GlmLoopModel.get_video_features.
/// The final source frame may be reused for the second half of an odd tail.
pub struct Clip {
    source: [u32; 2],
    canvas: [u32; 2],
    indices: Vec<usize>,
    fps: f64,
}

impl Clip {
    pub fn plan([width, height]: [u32; 2], frames: usize, fps: f64) -> Result<Self> {
        if !(1..=1_000_000).contains(&frames)
            || !fps.is_finite()
            || fps <= 0.
            || !(1..=64 << 20).contains(&(u64::from(width) * u64::from(height)))
        {
            return Err(invalid("invalid GLM video metadata"));
        }
        let duration = frames as f64 / fps;
        let count = ((duration * 2.) as usize).min(MAX_SAMPLES);
        if count == 0 || !duration.is_finite() || !fps.recip().is_finite() {
            return Err(invalid("GLM video has no usable half-second samples"));
        }
        let mut indices = Vec::with_capacity(count);
        if frames >= count {
            // Sampling stops at the integer duration. A fractional tail can
            // make the reference re-space *all* indices over the sampled range.
            for i in 0..frames {
                if i as f64 * fps.recip() >= indices.len() as f64 * 0.5 {
                    indices.push(i);
                    if indices.len() as f64 * 0.5 >= duration.floor() || indices.len() > count {
                        break;
                    }
                }
            }
        }
        if indices.len() != count {
            let last = if indices.len() > count {
                frames - 1
            } else {
                indices.last().copied().unwrap_or(frames - 1)
            };
            let step = last as f64 / (count - 1).max(1) as f64;
            indices = (0..count)
                .map(|i| {
                    if i != 0 && i + 1 == count {
                        last
                    } else {
                        (i as f64 * step).floor() as usize
                    }
                })
                .collect();
            indices.dedup();
        }
        let pairs = indices.len().div_ceil(2) as u64;
        let (h, w) = glm_resize(height, width, FACTOR, 16, 240_000, pairs)?;
        if u64::from(h / FACTOR) * u64::from(w / FACTOR) > GLM54_MAX_IMAGE_TOKENS as u64 {
            return Err(invalid(
                "GLM video pair exceeds the admitted tower geometry",
            ));
        }
        Ok(Self {
            source: [width, height],
            canvas: [w, h],
            indices,
            fps,
        })
    }

    /// Unique, strictly increasing indices for the streaming decoder.
    pub fn indices(&self) -> &[usize] {
        &self.indices
    }

    pub fn grid(&self) -> ImageGrid {
        ImageGrid {
            t: 1,
            h: self.canvas[1] / 14,
            w: self.canvas[0] / 14,
        }
    }

    pub fn pairs(&self) -> impl ExactSizeIterator<Item = ([usize; 2], String)> + '_ {
        self.indices.chunks(2).map(|p| {
            (
                [p[0], *p.last().unwrap()],
                format!("{:.1} seconds", p[0] as f64 / self.fps),
            )
        })
    }

    pub fn frame(&self, image: RgbImage) -> Result<RgbImage> {
        if [image.width, image.height] != self.source
            || image.data.len() != image.width as usize * image.height as usize * 3
        {
            return Err(invalid("GLM video frame differs from clip geometry"));
        }
        if self.source == self.canvas {
            return Ok(image);
        }
        let pairs = self.indices.len().div_ceil(2) as u64;
        Ok(glm_canvas(
            &image,
            self.canvas[0],
            self.canvas[1],
            MIN_AREA.div_ceil(pairs),
            super::resize::torch_bicubic,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glm_video_rejects_overflowing_pair_canvas() {
        assert!(
            pair_canvas(ImageGrid {
                t: 1,
                h: u32::MAX - 1,
                w: 2
            })
            .is_err()
        );
        assert!(
            pair_canvas(ImageGrid {
                t: 1,
                h: 2,
                w: u32::MAX - 1
            })
            .is_err()
        );
    }

    #[test]
    fn glm_video_torch_resize_goldens() -> Result<()> {
        use sha2::{Digest, Sha256};
        // Reuse resize::pillow_goldens' RGB sequence. Digests from pinned
        // Glm5NextVideoProcessor.resize on two identical frames, HWC RGB8.
        // For 1000 pairs, one pair's effective maximum is 240 tokens.
        for (width, height, frames, expected) in [
            (
                32,
                24,
                2,
                "f9d037b6f0b14c2f37801e0c4306b6533a0afc600f398862fc7d3d86245b8bae",
            ),
            (
                640,
                480,
                2000,
                "c006922c564c17f90850a2de713d7e02ac3a20d06b43d322d01e59266fd0872d",
            ),
        ] {
            let plan = Clip::plan([width, height], frames, 2.)?;
            let data = (0..width as usize * height as usize * 3)
                .map(|i| ((i * 73 + i / 7 * 19) % 256) as u8)
                .collect();
            let frame = plan.frame(RgbImage {
                width,
                height,
                data,
            })?;
            assert_eq!(format!("{:x}", Sha256::digest(frame.data)), expected);
        }
        Ok(())
    }

    #[test]
    #[ignore = "CUTEAFD_GLM54_RESIZE holds RGB24 pairs and Glm5NextVideoProcessor.resize outputs"]
    fn glm_video_vendor_resize() -> Result<()> {
        let d = std::path::PathBuf::from(std::env::var("CUTEAFD_GLM54_RESIZE").unwrap());
        // 1000 pairs gives the same upper pixel budget as 240 tokens for one pair.
        for (width, height, n) in [(32, 24, 2), (223, 167, 2), (224, 168, 2), (640, 480, 2000)] {
            let input = std::fs::read(d.join(format!("{width}.rgb"))).unwrap();
            let expected = std::fs::read(d.join(format!("{width}.oracle"))).unwrap();
            let plan = Clip::plan([width, height], n, 2.)?;
            let mut actual = Vec::new();
            for frame in input.chunks_exact(width as usize * height as usize * 3) {
                actual.extend(
                    plan.frame(RgbImage {
                        width,
                        height,
                        data: frame.to_vec(),
                    })?
                    .data,
                );
            }
            assert_eq!(actual.len(), expected.len());
            let errors = actual
                .iter()
                .zip(&expected)
                .map(|(a, b)| a.abs_diff(*b))
                .collect::<Vec<_>>();
            let max = *errors.iter().max().unwrap();
            let changed = errors.iter().filter(|&&e| e != 0).count();
            println!(
                "{width}x{height}: {changed}/{} bytes differ, max {max}",
                actual.len()
            );
            assert_eq!(max, 0);
        }
        Ok(())
    }

    #[test]
    fn glm_video_processor_examples() -> Result<()> {
        // From the pinned processor at 253bd4a7. The 66-frame COCO clip has
        // 33 unique samples and repeats the last one for the 17th grid.
        let clip = Clip::plan([224, 168], 66, 4.)?;
        assert_eq!(
            clip.indices(),
            &[
                0, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 32, 34, 36, 38, 40,
                42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62
            ]
        );
        assert_eq!(clip.pairs().last(), Some(([62, 62], "15.5 seconds".into())));
        for (size, n, fps, unique, last, canvas) in [
            ([456, 640], 15, 1., 15, [14, 14], [476, 644]),
            ([1920, 1080], 1200, 29.97, 80, [1169, 1184], [1932, 1092]),
            ([30, 20], 5, 7., 1, [0, 0], [140, 112]),
            ([1920, 1080], 5000, 1., 2048, [4996, 4999], [560, 308]),
        ] {
            let plan = Clip::plan(size, n, fps)?;
            assert_eq!(plan.indices().len(), unique);
            assert_eq!(plan.pairs().last().unwrap().0, last);
            assert_eq!(plan.canvas, canvas);
        }
        assert!(Clip::plan([224, 168], 1, 30.).is_err());
        assert!(Clip::plan([224, 168], 30, 0.).is_err());
        assert!(Clip::plan([3840, 2160], 60, 30.).is_err());
        Ok(())
    }
}
