//! One job per temporal pair. Keep timestamps as text and use the same
//! prefix spans, waiter reservations and embedding cache as still images.
use super::{SampledClip, VideoPolicy};
use crate::shared::{
    qwen::{scheduler, Encoder},
    vision::{EncoderTicket as Pending, VisionError},
};
use anyhow::{ensure, Result};
use cuteafd_api::openai::media::MediaPreparer;
use cuteafd_core::media::ImagePixels;
use cuteafd_engine::media::{
    EncodeJob, EncodeOutput, EncoderClient, EncoderTicket, MediaError, MediaKey,
};
use cuteafd_loader_io::media::{ImageGrid, PreparedImage, PreprocessId, ProcessorConfig};
use sha2::{Digest, Sha256};
use std::{sync::Arc, time::Instant};

pub(super) fn pair_id(config: &ProcessorConfig) -> PreprocessId {
    let mut hash = Sha256::new();
    hash.update(b"cuteafd-ling33-video-pair-v1");
    hash.update(config.id().0);
    PreprocessId(hash.finalize().into())
}

pub fn prepare_clip(
    preparer: &MediaPreparer,
    bytes: Vec<u8>,
    deadline: Instant,
) -> Result<(String, Vec<Arc<PreparedImage>>)> {
    let config = preparer.config();
    ensure!(
        config.patch == 16 && config.temporal == 2,
        "invalid Ling video processor"
    );
    let processor = pair_id(config);
    let encoder = preparer.encoder();
    let policy = VideoPolicy::Flash33;
    let mut pairs = Vec::new();
    let mut first = Vec::new();
    let (sample, [h, w]) = SampledClip::frames(
        policy,
        bytes,
        &policy.video_limits(),
        deadline,
        config.max_image_tokens,
        |index, _, _, frame| {
            first.extend_from_slice(frame);
            if index % 2 == 1 {
                pairs.push(preparer.retain_ling_pair(std::mem::take(&mut first))?);
            }
            Ok(())
        },
    )?;
    if !first.is_empty() {
        first.extend_from_within(..);
        pairs.push(preparer.retain_ling_pair(first)?);
    }
    let grid = ImageGrid {
        t: 1,
        h: (h / 16) as u32,
        w: (w / 16) as u32,
    };
    let pixels = ImagePixels::full(w as u32, (h * 2) as u32);
    let mut prompt = String::new();
    let mut images = Vec::with_capacity(pairs.len());
    for (rgb, times) in pairs.into_iter().zip(sample.timestamps.chunks(2)) {
        let seconds = (times[0] + times[times.len() - 1]) / 2.;
        ensure!(seconds.is_finite(), "Ling timestamp overflow");
        prompt.push_str(&format!(
            "<{seconds:.1} seconds><|vision_start|><|video_pad|><|vision_end|>"
        ));
        let key = PreparedImage::key_for_pixels(encoder, processor, grid, &rgb, pixels)?;
        images.push(Arc::new(PreparedImage {
            encoder,
            processor,
            key,
            grid,
            pixels,
            rgb8: rgb,
            tokens: w * h / 1024,
        }));
    }
    Ok((prompt, images))
}

/// Route temporal jobs through the Ling clip wire, never through a still-only
/// kernel. A full owner returns QueueFull to the ordinary admission queue.
pub struct ClipEncoder {
    pub inner: Encoder,
    lut: Option<Box<[f32; 768]>>,
    running: Option<(MediaKey, Pending)>,
}

impl ClipEncoder {
    pub fn new(inner: Encoder, processor: Option<&super::StillProcessor>) -> Self {
        Self {
            inner,
            lut: processor.map(|p| Box::new(p.preparer.config().normalization_parameters())),
            running: None,
        }
    }
}

impl scheduler::Encoder for ClipEncoder {
    fn available(&self) -> bool {
        self.inner.available()
    }
    fn gpu_turn(&self) -> Option<Arc<crate::shared::gpu_turn::GpuTurn>> {
        self.inner.gpu_turn()
    }
}

const PAIR: EncoderTicket = EncoderTicket(u64::MAX);

impl EncoderClient for ClipEncoder {
    fn submit(&mut self, job: EncodeJob) -> Result<EncoderTicket, MediaError> {
        let ([frames, h, w], rgb) = job.image_input()?;
        if frames == 1 {
            let id = self.inner.submit(job)?;
            if id == PAIR {
                self.inner.cancel(id);
                return Err(MediaError::QueueFull);
            }
            return Ok(id);
        }
        if self.running.is_some() {
            return Err(MediaError::QueueFull);
        }
        job.validate()?;
        let shape = [2, h as usize, w as usize];
        if frames != 2
            || h % 2 != 0
            || w % 2 != 0
            || job.hidden_width != 4096
            || (h as usize).checked_mul(w as usize) != job.tokens.checked_mul(4)
            || job.tokens.checked_mul(6144) != Some(rgb.len())
        {
            return Err(MediaError::Features);
        }
        let out = vec![0; job.tokens * job.hidden_width];
        let rgb = Arc::new(rgb.to_vec());
        let pending = match &mut self.inner {
            Encoder::Local(owner) => owner
                .service
                .submit_ling_clip(
                    rgb,
                    shape,
                    **self.lut.as_ref().ok_or(MediaError::Features)?,
                    out,
                )
                .map_err(|e| match e {
                    VisionError::QueueFull => MediaError::QueueFull,
                    _ => MediaError::Encoder(e.to_string()),
                })?,
            Encoder::Remote(owner) => owner.submit_ling_clip(rgb, shape, out)?,
            _ => return Err(MediaError::Features),
        };
        self.running = Some((job.key, pending));
        Ok(PAIR)
    }

    fn poll(&mut self, ticket: EncoderTicket) -> Option<Result<EncodeOutput, MediaError>> {
        if ticket != PAIR {
            return self.inner.poll(ticket);
        }
        let (key, pending) = self.running.as_ref()?;
        let result = match pending.poll() {
            Ok(None) => return None,
            Err(e) => Err(MediaError::Encoder(e.to_string())),
            Ok(Some(rows)) => Ok(EncodeOutput {
                key: *key,
                elapsed_ms: pending.encode_ms(),
                features: rows
                    .into_iter()
                    .flat_map(u16::to_le_bytes)
                    .collect::<Vec<_>>()
                    .into(),
            }),
        };
        self.running = None;
        Some(result)
    }

    fn cancel(&mut self, ticket: EncoderTicket) {
        if ticket == PAIR {
            self.running = None;
        } else {
            self.inner.cancel(ticket);
        }
    }
}

#[test]
fn pair_queue_cancels_between_pairs_then_restores_at_pair_boundary() {
    use crate::shared::vision::{local::LocalEncoder, EncoderService};
    use cuteafd_engine::media::{
        EmbeddingCache, ImageKey, MediaAdmission, MediaPoll, MediaSpan, MediaWaiter, RequestMedia,
    };
    use cuteafd_loader_io::media::ImageFamily;

    let (service, reply) = EncoderService::clip_queue_for_test();
    let config = ProcessorConfig::for_family(ImageFamily::LingStill);
    let encoder = ClipEncoder {
        inner: Encoder::Local(LocalEncoder::new(service, &config, 4096, 4096)),
        lut: Some(Box::new(config.normalization_parameters())),
        running: None,
    };
    let mut queue = MediaAdmission::new(EmbeddingCache::new(32768), encoder, 2);
    queue.set_temporal_limit(256);
    let pair = |id: u8| {
        let rgb: Vec<u8> = (0..6144).map(|v| (v as u8).wrapping_add(id)).collect();
        EncodeJob::image(ImageKey([id; 32]), [2, 2, 2], rgb.into(), 1, 4096)
    };
    let request = |id, resume| {
        let jobs = vec![pair(1), pair(2), pair(3)];
        let spans = jobs.iter().enumerate().map(|(start, job)| MediaSpan {
            start, len: 1, key: job.key,
        }).collect();
        MediaWaiter::new(id, RequestMedia::new(spans, 4096, 3).unwrap(), jobs, resume).unwrap()
    };
    queue.enqueue(request(1, 0)).unwrap();
    let finish = |id, cancelled| {
        let (pixels, dropped) = reply(Ok((0..4096u16).collect()));
        assert_eq!(pixels.as_slice(), pair(id).image_input().unwrap().1.as_ref());
        assert_eq!(dropped, cancelled);
    };
    finish(1, false);
    queue.progress_temporal(|_| false);
    queue.progress_temporal(|id| *id == 1);
    finish(2, true);
    queue.enqueue(request(2, 2)).unwrap();
    finish(3, false);
    let MediaPoll::Ready(ready) = queue.poll(|_| false) else { panic!("missing restored clip") };
    assert_eq!(*ready.job(), 2);
    assert!(ready.media().ready(2, 3));
    assert_eq!(queue.stats(0, 0).encodes, 3);
}
