//! Bailing V1 file video sampling and resize.
use super::{DecodedClip, VideoPolicy, VideoSampling};
use anyhow::{Context, Result, ensure};
use cuteafd_api::openai::media::{MediaLimits, video::VideoReader};
use cuteafd_loader_io::media::resize_video_cubic;
use std::time::Instant;

/// Owned unpadded frames for StillProcessor::submit_video.
pub struct SampledClip {
    sample: VideoSampling,
    policy: VideoPolicy,
    rgb: std::sync::Arc<Vec<u8>>,
    hw: [usize; 2],
}

// v1_fetch_video uses the total pixel budget per temporal pair. Its
// floating-point maximum and minimum one-cell rounding differ from stills.
fn canvas(policy: VideoPolicy, [width, height]: [u32; 2], frames: usize) -> Result<[u32; 2]> {
    ensure!(
        width > 0 && height > 0 && frames > 0,
        "empty Ling video canvas"
    );
    let w = f64::from(width);
    let h = f64::from(height);
    ensure!(
        w.max(h) / w.min(h) <= 200.0,
        "invalid Ling video aspect ratio"
    );
    let (min, total): (f64, f64) = match policy {
        VideoPolicy::Flash33 => (131_072., 33_554_432.),
    };
    // v1_fetch_video uses the temporal budget with a 5% floor. The
    // checkpoint's VIDEO_MAX_PIXELS is not applied by this code path.
    let max = (total / frames as f64 * 2.).max((min * 1.05).trunc());
    let rounded = [w, h].map(|n| (n / 32.).round_ties_even().max(1.) * 32.);
    let pixels = rounded[0] * rounded[1];
    let shape = if pixels > max {
        let beta = (w * h / max).sqrt();
        [w, h].map(|n| (n / beta / 32.).floor() * 32.)
    } else if pixels < min {
        let beta = (min / (w * h)).sqrt();
        [w, h].map(|n| (n * beta / 32.).ceil() * 32.)
    } else {
        rounded
    };
    ensure!(shape[0] > 0. && shape[1] > 0., "empty Ling video canvas");
    Ok(shape.map(|n| n as u32))
}

fn admitted_canvas(
    policy: VideoPolicy,
    dimensions: [u32; 2],
    frames: usize,
    rows: usize,
) -> Result<[u32; 2]> {
    let [w, h] = canvas(policy, dimensions, frames)?;
    ensure!(
        u64::from(w / 32) * u64::from(h / 32) <= rows as u64,
        "Ling video grid exceeds admitted tower rows"
    );
    Ok([w, h])
}

impl VideoPolicy {
    /// Bound the retained THWC output independently of the original decoder
    /// frame. 3.3 has 128 cells of 32x32 at minimum. Rounding each edge up
    /// after a minimum resize costs at most 256 cells: for short edge j>=2
    /// the other is at most ceil(128/(j-1)), and for j=1 aspect <=200 gives
    /// at most 160. The total-pixel arm is smaller (2*33,554,432 pixels).
    pub fn video_limits(self) -> MediaLimits {
        let mut limits = MediaLimits::default();
        if self == VideoPolicy::Flash33 {
            limits.decoded_bytes = cuteafd_loader_io::media::LING33_VIDEO_RGB_BYTES;
        }
        limits
    }
}

impl super::StillProcessor {
    pub fn video_limits(&self) -> MediaLimits {
        self.policy.video_limits()
    }

    /// Use the sampling and resize policy of this exact checkpoint.
    pub fn decode_video(
        &self,
        bytes: Vec<u8>,
        limits: &MediaLimits,
        deadline: Instant,
    ) -> Result<SampledClip> {
        SampledClip::decode_bounded(
            self.policy,
            bytes,
            limits,
            deadline,
            self.preparer.config().max_image_tokens,
        )
    }
}

impl SampledClip {
    pub fn decode_for(
        policy: VideoPolicy,
        bytes: Vec<u8>,
        limits: &MediaLimits,
        deadline: Instant,
    ) -> Result<Self> {
        Self::decode_bounded(
            policy,
            bytes,
            limits,
            deadline,
            cuteafd_loader_placement::media::ling::MAX_MERGED_ROWS,
        )
    }

    fn decode_bounded(
        policy: VideoPolicy,
        bytes: Vec<u8>,
        limits: &MediaLimits,
        deadline: Instant,
        rows: usize,
    ) -> Result<Self> {
        let mut rgb = Vec::new();
        let (sample, hw) = Self::frames(policy, bytes, limits, deadline, rows,
            |_, _, _, frame| { rgb.try_reserve(frame.len())?; rgb.extend_from_slice(frame); Ok(()) })?;
        Ok(Self { sample, policy, rgb: rgb.into(), hw })
    }

    pub(super) fn frames(
        policy: VideoPolicy,
        bytes: Vec<u8>,
        limits: &MediaLimits,
        deadline: Instant,
        rows: usize,
        mut consume: impl FnMut(usize, u32, u32, &[u8]) -> Result<()>,
    ) -> Result<(VideoSampling, [usize; 2])> {
        // A larger sampled sequence does not allow larger individual input frames.
        let mut source = limits.clone();
        if policy == VideoPolicy::Flash33 {
            source.decoded_bytes = source
                .decoded_bytes
                .min(MediaLimits::default().decoded_bytes);
        }
        let mut reader = VideoReader::open(bytes, &source, deadline)?;
        if policy == VideoPolicy::Flash33 {
            reader.orient_for_display()?;
        }
        let sample = VideoSampling::sample(
            policy,
            reader.frames(),
            reader.fps().context("Ling video requires a frame rate")?,
        )?;
        let frames = sample.indices().len();
        let [w, h] = admitted_canvas(policy, reader.dimensions(), frames, rows)?;
        let _extent = (w as usize)
            .checked_mul(h as usize)
            .and_then(|n| n.checked_mul(frames * 3))
            .filter(|&n| n <= limits.decoded_bytes)
            .context("Ling clip exceeds decode budget")?;
        reader.decode(sample.indices(), |next| {
            for i in 0..frames {
                let frame = next()?;
                consume(i, w, h, &resize_video_cubic(&frame, w, h)?.data)?;
                ensure!(Instant::now() < deadline, "video preparation timed out");
            }
            Ok(())
        })?;
        Ok((sample, [h as usize, w as usize]))
    }

    /// Submit via the planner-selected local or remote encoder.
    pub fn submit_on(
        &self,
        processor: &super::StillProcessor,
        encoder: &mut crate::shared::vision::encoder::Encoder,
        template: &[u32],
        context: usize,
    ) -> Result<super::PendingClip> {
        use crate::shared::vision::encoder::Encoder;
        match encoder {
            Encoder::Local(client) => self.submit(processor, &client.service, template, context),
            Encoder::Off => anyhow::bail!("Ling vision is disabled"),
            Encoder::Remote(client) => {
                ensure!(
                    self.policy == processor.policy,
                    "Ling clip sampled for a different checkpoint"
                );
                let (shape, mut encoded) = processor.plan_video(template, self.clip()?, context)?;
                let ticket = client.submit_ling_clip(
                    self.rgb.clone(),
                    shape,
                    std::mem::take(&mut encoded.features),
                )?;
                Ok(super::PendingClip {
                    ticket,
                    encoded: Some(encoded),
                })
            }
        }
    }

    /// Share the decoded buffer so queue pressure can be retried without decoding again.
    pub fn submit(
        &self,
        processor: &super::StillProcessor,
        service: &super::EncoderService,
        template: &[u32],
        context: usize,
    ) -> Result<super::PendingClip> {
        ensure!(
            self.policy == processor.policy,
            "Ling clip sampled for a different checkpoint"
        );
        let frames_hw = self.clip()?.frames_hw;
        processor.submit_video(
            service,
            template,
            self.rgb.clone(),
            frames_hw,
            &self.sample.timestamps,
            context,
        )
    }

    pub fn clip(&self) -> Result<DecodedClip<'_>> {
        self.sample.clip(&self.rgb, self.hw)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ling33_refuses_empty_or_oversize_canvas_before_decode() {
        let p = VideoPolicy::Flash33;
        assert!(canvas(p, [201, 1], 2).is_err());
        assert!(canvas(p, [0, 0], 2).is_err());
        assert!(canvas(p, [320, 180], 0).is_err());
        assert!(admitted_canvas(p, [2048, 2048], 2, 4096).is_ok());
        assert!(admitted_canvas(p, [2080, 2048], 2, 4096).is_err());
    }

    #[test]
    fn ling33_sequence_and_temporal_budget() -> Result<()> {
        let p = VideoPolicy::Flash33;
        let sample = VideoSampling::sample(p, 9000, 30.)?;
        assert_eq!(sample.indices().len(), 512);
        assert_eq!(sample.indices()[511], 8999);
        assert_eq!(canvas(p, [1920, 1080], 512)?, [480, 256]);
        assert_eq!(canvas(p, [320, 180], 512)?, [512, 288]);
        assert_eq!(canvas(p, [127, 1], 512)?, [4096, 64]);
        assert_eq!(p.video_limits().decoded_bytes, 512 * 4096 * 64 * 3);
        Ok(())
    }
}
