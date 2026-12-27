//! GLM-5.4 temporal sampling and shared clip geometry. Transformers 253bd4a7,
//! Glm5NextVideoProcessor.sample_frames, smart_resize and replace_frame_token_id.
use super::{
    GLM54_MAX_IMAGE_TOKENS, ImageGrid, Resample, Result, RgbImage, glm_canvas, glm_resize, invalid,
};

pub const MAX_SAMPLES: usize = 2048;
const FACTOR: u32 = 28;
const MIN_AREA: u64 = 16 * 28 * 28;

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
            Resample::Bicubic,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
