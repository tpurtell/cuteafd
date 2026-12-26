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
        VideoPolicy::Flash32 => (43_008., 4_718_592.),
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
    /// Use the stream's measured average FPS. Don't substitute a playback
    /// default, since it would change both sample indices and timestamps.
    pub fn decode(bytes: Vec<u8>, limits: &MediaLimits, deadline: Instant) -> Result<Self> {
        Self::decode_for(VideoPolicy::Flash32, bytes, limits, deadline)
    }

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
            cuteafd_loader_ling3::families::ling3::vision::MAX_MERGED_ROWS,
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
    use sha2::{Digest, Sha256};
    use std::{path::Path, process::Command, time::Duration};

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
        assert_eq!(
            VideoPolicy::Flash32.video_limits().decoded_bytes,
            MediaLimits::default().decoded_bytes
        );
        assert_eq!(VideoSampling::new(9000, 30.)?.indices().len(), 32);
        Ok(())
    }

    #[test]
    #[ignore = "dev-tier: FFmpeg 6.1.1 and pinned Transformers COCO photos"]
    fn ling_file_clip_matches_v1() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../third_party/transformers/tests/fixtures/tests_samples/COCO");
        // qualify-glimmer-video.py COCO pans. Reference: independently
        // decode all RGB24 frames, index in V1 order, resize with OpenCV
        // 5.1 IPP INTER_CUBIC, hash THWC before temporal padding.
        for (name, count, indices, digest) in [
            (
                "000000004016.png",
                "8",
                &[0, 2, 4, 7][..],
                "c542ea758661130c66e9e326a02803ea875967ad65370a80ec1057a88886ca8d",
            ),
            (
                "000000039769.png",
                "3",
                &[0][..],
                "72f1a794a521aa9ee79f5000360eb53f49d2687decbcd91e1b751aa4f7026994",
            ),
            (
                "apple.jpg",
                "6",
                &[0, 2, 5][..],
                "9625ad2f3600cd9c99748b4ffd2dd705a1b41665dcb6d9f63ead572909234f45",
            ),
        ] {
            let file = tempfile::NamedTempFile::new()?;
            let status = Command::new("ffmpeg")
                .args(["-y", "-v", "error", "-loop", "1", "-framerate", "4", "-i"])
                .arg(root.join(name))
                .args([
                    "-vf",
                    "scale=168:84,crop=112:84:6*n:0",
                    "-frames:v",
                    count,
                    "-c:v",
                    "mpeg4",
                    "-f",
                    "mp4",
                ])
                .arg(file.path())
                .status()?;
            ensure!(status.success(), "COCO pan generation failed");
            let bytes = std::fs::read(file.path())?;
            let deadline = Instant::now() + Duration::from_secs(10);
            let mut limits = MediaLimits::default();
            let extent = indices.len() * 192 * 256 * 3;
            // MPEG4 scratch also obeys -max_pixels. A singleton RGB
            // budget is smaller than that scratch on FFmpeg 6.1.1.
            if indices.len() > 1 {
                limits.decoded_bytes = extent;
            }
            let sampled = SampledClip::decode(bytes.clone(), &limits, deadline)?;
            assert_eq!(sampled.sample.indices(), indices);
            let clip = sampled.clip()?;
            assert_eq!(clip.frames_hw, [indices.len(), 192, 256]);
            assert_eq!(clip.timestamps, &[0., 0.5, 1., 1.5][..indices.len()]);
            assert_eq!(format!("{:x}", Sha256::digest(clip.rgb)), digest, "{name}");
            if let Some(snapshot) = std::env::var_os("CUTEAFD_LING_VISION_SNAPSHOT") {
                let root = Path::new(&snapshot);
                let revision = root.file_name().unwrap().to_str().unwrap();
                let (processor, _) = super::super::StillProcessor::load(root, revision, 120, 64)?;
                let template = cuteafd_loader_io::cached_tokenizer(root)?
                    .encode_ids("<|video_start|><|video_pad|><|video_end|>")?;
                let (service, reply) = super::super::EncoderService::clip_queue_for_test();
                let pending = sampled.submit(&processor, &service, &template, 256)?;
                drop(pending);
                let (queued, cancelled) = reply(Err(crate::shared::vision::VisionError::Cancelled));
                assert!(cancelled && std::sync::Arc::ptr_eq(&queued, &sampled.rgb));
            }
            limits.decoded_bytes = extent - 1;
            let refused = SampledClip::decode(bytes, &limits, deadline)
                .err()
                .context("over-budget clip accepted")?;
            assert!(refused.to_string().contains("clip exceeds decode budget"));
        }
        Ok(())
    }
}
