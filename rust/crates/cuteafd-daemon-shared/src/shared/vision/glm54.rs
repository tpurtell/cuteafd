//! GLM-5.4 images in the prompt: marker expansion, prefix identities, encoder jobs
//! and rotary positions.
use crate::shared::qwen::scheduler::Prompt;
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::NativeRequest;
use cuteafd_engine::media::{EncodeJob, MediaKeys, RequestMedia};
use cuteafd_loader_io::{media::rope::ImageSpan, media::rope::RopePositions, media::SpanExpander};

/// The checkpoint's image and video tokens.
#[derive(Clone, Copy, Debug)]
pub struct Glm54Images {
    images: SpanExpander,
    /// Begin, placeholder, end. The reference fills a video span with the image token.
    video: [u32; 3],
    pair_processor: cuteafd_loader_io::media::PreprocessId,
    merge: usize,
    hidden: usize,
}

impl Glm54Images {
    pub fn from_config(config: &serde_json::Value, vocabulary: u32) -> Result<Self> {
        let id = |name: &str| config[name].as_u64().and_then(|id| u32::try_from(id).ok())
            .with_context(|| format!("GLM-5.4 config needs {name}"));
        let number = |path: &str| config.pointer(path).and_then(|v| v.as_u64())
            .with_context(|| format!("GLM-5.4 config needs {path}"));
        Ok(Self {
            images: SpanExpander::from_config(config, vocabulary)?,
            pair_processor: cuteafd_loader_io::media::ProcessorConfig::for_family(
                cuteafd_loader_io::media::ImageFamily::Glm54).glm54_pair_id(),
            video: [id("video_start_token_id")?, id("video_token_id")?, id("video_end_token_id")?],
            merge: number("/vision_config/spatial_merge_size")? as usize,
            hidden: number("/vision_config/out_hidden_size")? as usize,
        })
    }

    /// Use the actual loaded processor, including startup span overrides.
    pub fn with_video_processor(mut self, processor: &cuteafd_loader_io::media::ProcessorConfig) -> Self {
        self.pair_processor = processor.glm54_pair_id();
        self
    }

    /// The wire grid counts temporal *patches*, unlike a frame-counted grid.
    /// prepare() validated both complete rasters against this grid already.
    pub fn configure_video<T, C: cuteafd_engine::media::EncoderClient>(
        &self, admission: &mut cuteafd_engine::media::MediaAdmission<T, C>,
    ) {
        admission.set_temporal_layout(cuteafd_loader_io::media::glm_video::MAX_SAMPLES / 2, Self::is_pair);
    }

    pub(super) fn is_pair(job: &EncodeJob) -> bool {
        matches!(&job.input, cuteafd_engine::media::EncodeInput::Image {
            grid: [1, h, w], pixels: Some(pixels), ..
        } if h.checked_mul(28) == Some(pixels.canvas[1]) && w.checked_mul(14) == Some(pixels.canvas[0]))
    }

    // Only prepared two-raster jobs can occupy a video span. A literal marker
    // in text or an unexpanded placeholder must never reinterpret a still.
    fn check_video(&self, tokens: &[u32], job: &NativeRequest) -> Result<bool> {
        let [begin, placeholder, end] = self.video;
        let mut inside = false;
        let mut pairs = 0;
        let mut any = false;
        let mut images = job.media.iter();
        for &id in tokens {
            if id == begin {
                ensure!(!inside && job.probe.is_none(), "video input is not supported for probes or nested clips");
                inside = true;
                pairs = 0;
            } else if id == end {
                ensure!(inside && pairs > 0, "video input is not supported without frame pairs");
                inside = false;
            } else if id == placeholder {
                anyhow::bail!("video input is not supported without frame preparation");
            } else if id == self.images.placeholder {
                let image = images.next().context("missing image for placeholder")?;
                let stacked = image.processor == self.pair_processor;
                ensure!(stacked == inside, "video input is not supported without matching frame pairs");
                if inside {
                    ensure!(image.grid.t == 1 && image.grid.h.checked_mul(28) == Some(image.pixels.canvas[1])
                        && image.grid.w.checked_mul(14) == Some(image.pixels.canvas[0])
                        && image.pixels.valid() && !image.pixels.padded()
                        && image.tokens <= cuteafd_loader_io::media::GLM54_MAX_IMAGE_TOKENS / 2
                        && u64::from(image.grid.w) * u64::from(image.grid.h) == image.tokens as u64 * 4
                        && image.rgb8.len() == image.tokens * 28 * 28 * 3 * 2,
                        "invalid GLM video pair");
                    pairs += 1;
                    any = true;
                }
            }
        }
        ensure!(!inside, "unterminated GLM video");
        Ok(any)
    }

    /// Expands the images. `tokens` is the rendered prompt with one placeholder per image, or a probe's already
    /// expanded ids. The returned prompt has one image token per row that the tower replaces.
    pub fn prepare(&self, mut job: NativeRequest, tokens: Vec<u32>, max_context: usize) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
        ensure!(job.audio.is_empty(), "GLM-5.4 has no audio tower");
        ensure!(job.media.iter().all(|image| !image.rgb8.is_empty()),
            "cannot re-encode a GLM prompt after RGB release; retry with the retained encode jobs");
        let has_video = tokens.iter().any(|id| self.video.contains(id))
            || job.media.iter().any(|i| i.processor == self.pair_processor);
        ensure!(job.media.iter().all(|i| i.processor == self.pair_processor
            || i.grid.h.checked_mul(28) != Some(i.pixels.canvas[1])), "GLM video pair processor differs from tower");
        let video = has_video && self.check_video(&tokens, &job)?;
        let images = job.media.iter().map(|image| image.as_ref().clone()).collect::<Vec<_>>();
        let probe = job.probe.as_ref().filter(|p| p.spec.prompt_ids.is_some() && !images.is_empty());
        let (tokens, spans) = if let Some(probe) = probe {
            let spans = crate::shared::probe::image_spans(&probe.spec, &tokens, &images,
                crate::shared::probe::ImageMarkers::Bounded(self.images), max_context)?;
            (tokens, spans)
        } else {
            let expanded = self.images.expand(&tokens, &images, max_context)?;
            (expanded.tokens, expanded.media)
        };
        crate::shared::probe::image_echo(&job, &spans)?;
        let keys = MediaKeys::new(&tokens, self.images.vocabulary, &spans)?;
        let media = RequestMedia::new(spans, self.hidden, tokens.len())?;
        let jobs = images.iter().map(|image| EncodeJob::image_with_pixels(image.key, [image.grid.t, image.grid.h, image.grid.w],
            image.rgb8.clone(), image.pixels, image.tokens, self.hidden)).collect();
        if video {
            // Prompt retains only keys and geometry for rope() after prefix restore.
            // MediaWaiter owns the EncodeJobs through cache reconciliation and
            // any retry. Never rebuild them from this stripped prompt.
            for image in &mut job.media {
                std::sync::Arc::make_mut(image).rgb8 = Default::default();
            }
        }
        Ok((Prompt { job, tokens, keys }, media, jobs))
    }

    /// T, H, W for the rows of the prompt and of everything generated after it, from what [`Self::prepare`] returned.
    /// Computed for every request, also after a prefix hit, and never part of a snapshot.
    pub fn rope(&self, tokens: &[u32], job: &NativeRequest, media: &RequestMedia) -> Result<RopePositions> {
        let spans = media.spans();
        ensure!(spans.len() == job.media.len() && spans.iter().zip(&job.media).all(|(span, image)| span.key == image.key.into()),
            "the images of the prompt are not those of the request");
        let images = spans.iter().zip(&job.media).map(|(span, image)| ImageSpan { start: span.start,
            grid: [image.grid.t, image.grid.h, image.grid.w].map(|extent| extent as usize) }).collect::<Vec<_>>();
        Ok(RopePositions::new(tokens, &images, self.images.placeholder, self.merge)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_engine::media::{round_frontier, verify_media, EmbeddingCache, MediaChunk};
    use cuteafd_core::media::ImagePixels;
    use cuteafd_loader_io::{media::EncoderId, media::ImageFamily, media::ImageGrid, media::PreparedImage, media::ProcessorConfig};
    use std::sync::Arc;

    const BEGIN: u32 = 154830;
    const IMAGE: u32 = 154854;
    const END: u32 = 154831;
    const VOCABULARY: u32 = 154880;

    #[derive(Debug)]
    struct Bound { tokens: Vec<u32>, keys: MediaKeys, media: RequestMedia, jobs: Vec<EncodeJob>, rope: RopePositions }
    impl Glm54Images {
        fn bind(&self, job: NativeRequest, tokens: Vec<u32>, max_context: usize) -> Result<Bound> {
            let (Prompt { job, tokens, keys }, media, jobs) = self.prepare(job, tokens, max_context)?;
            let rope = self.rope(&tokens, &job, &media)?;
            Ok(Bound { tokens, keys, media, jobs, rope })
        }
    }
    fn binder(hidden: usize) -> Glm54Images {
        Glm54Images::from_config(&serde_json::json!({
            "image_token_id":IMAGE,"image_start_token_id":BEGIN,"image_end_token_id":END,
            "video_token_id":154855,"video_start_token_id":154832,"video_end_token_id":154833,
            "vision_config":{"spatial_merge_size":2,"out_hidden_size":hidden}}), VOCABULARY).unwrap()
    }
    fn request(media: Vec<Arc<PreparedImage>>) -> NativeRequest {
        NativeRequest { ignore_eos: false, min_tokens: 0, prefill_timing: None, image_groups: Vec::new(),
            prefix_cache_source: Default::default(), finish_detail: Default::default(), literal_spans: Vec::new(),
            prompt: String::new(), constraint: None, images: Vec::new(), media, audio: Vec::new(), max_tokens: 8,
            sampling: Default::default(), stop_token_ids: Vec::new(), events: tokio::sync::mpsc::unbounded_channel().0,
            usage: None, probe: None }
    }
    /// A flat picture of `h * 28` by `w * 28` pixels, `h x w` tokens, under its real identity.
    fn prepared(shade: u8, h: u32, w: u32, config: &ProcessorConfig, encoder: u8) -> PreparedImage {
        let (width, height) = (w * 28, h * 28);
        assert_eq!(config.resize_shape(width, height).unwrap(), (width, height));
        let rgb8: Arc<[u8]> = vec![shade; (width * height * 3) as usize].into();
        let (encoder, processor) = (EncoderId([encoder; 32]), config.id());
        let (grid, pixels) = (ImageGrid { t: 1, h: 2 * h, w: 2 * w }, ImagePixels::full(width, height));
        let key = PreparedImage::key_for_pixels(encoder, processor, grid, &rgb8, pixels).unwrap();
        PreparedImage { key, encoder, processor, grid, rgb8, pixels, tokens: (h * w) as usize }
    }
    fn picture(shade: u8, h: u32, w: u32) -> Arc<PreparedImage> {
        Arc::new(prepared(shade, h, w, &ProcessorConfig::for_family(ImageFamily::Glm54), 5))
    }

    #[test]
    fn several_images_at_every_place_expand_and_position_like_the_reference() {
        let binder = binder(6144);
        // Image first, two next to each other, image last; no text around them.
        let tokens = vec![BEGIN, IMAGE, END, BEGIN, IMAGE, END, 7, BEGIN, IMAGE, END];
        let job = || request(vec![picture(1, 4, 6), picture(2, 5, 4), picture(3, 4, 4)]);
        let bound = binder.bind(job(), tokens.clone(), 4096).unwrap();
        assert_eq!(bound.tokens.len(), 10 - 3 + 24 + 20 + 16);
        assert_eq!(bound.media.spans().iter().map(|s| (s.start, s.len)).collect::<Vec<_>>(), [(1, 24), (27, 20), (50, 16)]);
        for span in bound.media.spans() {
            assert_eq!((bound.tokens[span.start - 1], bound.tokens[span.start + span.len]), (BEGIN, END));
            assert!(bound.tokens[span.start..span.start + span.len].iter().all(|&id| id == IMAGE));
        }
        assert_eq!(bound.jobs.len(), 3);
        // Begin 0; image at 1; end 1+6; begin 8; image at 9; end 9+5; text 15; begin 16; image 17; end 17+4.
        for (row, at) in [(0, [0; 3]), (1, [1; 3]), (24, [1, 4, 6]), (25, [7; 3]), (26, [8; 3]), (27, [9; 3]),
            (46, [9, 13, 12]), (47, [14; 3]), (48, [15; 3]), (49, [16; 3]), (65, [17, 20, 20]), (66, [21; 3]),
            (67, [22; 3]), (99, [54; 3])] {
            assert_eq!(bound.rope.at(row).unwrap(), at, "row {row}");
        }
        for (wrong, limit) in [
            (tokens.clone(), 66),                                   // context
            (tokens[..9].to_vec(), 4096),                           // last image has no end marker
            (tokens[1..].to_vec(), 4096),                           // first image has no begin marker
            ([&tokens[..], &[BEGIN, IMAGE, END]].concat(), 4096),   // four placeholders, three images
            (vec![7], 4096),                                        // images without a placeholder
        ] {
            assert!(binder.bind(job(), wrong, limit).is_err());
        }
    }

    #[test]
    fn positions_need_the_images_of_their_prompt() {
        let binder = binder(6144);
        let tokens = vec![BEGIN, IMAGE, END, BEGIN, IMAGE, END];
        // As many rows in both, so that only the identity tells them apart.
        let (wide, tall) = (picture(1, 3, 8), picture(2, 6, 4));
        let (prompt, media, _) = binder.prepare(request(vec![wide.clone(), tall.clone()]), tokens, 4096).unwrap();
        assert!(binder.rope(&prompt.tokens, &prompt.job, &media).is_ok());
        for others in [vec![tall.clone(), wide.clone()], vec![wide.clone()], vec![wide.clone(), tall, wide], vec![]] {
            assert!(binder.rope(&prompt.tokens, &request(others), &media).is_err());
        }
    }

    #[test]
    fn text_alone_keeps_one_dimensional_positions_and_native_keys() {
        let tokens: Vec<u32> = (100..400).collect();
        let bound = binder(6144).bind(request(vec![]), tokens.clone(), 4096).unwrap();
        assert_eq!((bound.keys.tokens(), &bound.tokens), (&tokens[..], &tokens));
        assert!(bound.jobs.is_empty() && bound.media.spans().is_empty());
        for row in [0, 1, 299, 300, 1_000_000] { assert_eq!(bound.rope.at(row).unwrap(), [row as i32; 3]); }
    }

    #[test]
    fn prefix_keys_tell_images_apart_by_pixels_and_by_shape() {
        let binder = binder(6144);
        let tokens = vec![9, BEGIN, IMAGE, END, 8];
        let bind = |image| binder.bind(request(vec![image]), tokens.clone(), 4096).unwrap();
        let base = bind(picture(1, 4, 6));
        assert_eq!(bind(picture(1, 4, 6)).keys.tokens(), base.keys.tokens());
        for other in [bind(picture(2, 4, 6)), bind(picture(1, 6, 4)), bind(picture(1, 3, 8))] {
            // Same native ids, so only the keys can separate them, from the image's first row on.
            assert_eq!(other.tokens, base.tokens);
            assert_eq!(other.keys.tokens()[..2], base.keys.tokens()[..2]);
            assert!(other.keys.tokens()[2..26].iter().zip(&base.keys.tokens()[2..26]).all(|(a, b)| a != b));
            assert!(verify_media(2, base.media.spans(), other.media.spans()));
            assert!(!verify_media(26, base.media.spans(), other.media.spans()));
        }
        assert!(base.keys.tokens()[2..26].iter().all(|&id| id >= 1 << 31), "image rows never look like text");
        // Another tower or preprocessing is another key.
        let mut processor = ProcessorConfig::for_family(ImageFamily::Glm54);
        processor.max_image_tokens = 4096;
        let key = |config: &ProcessorConfig, encoder| prepared(1, 4, 6, config, encoder).key;
        let standard = ProcessorConfig::for_family(ImageFamily::Glm54);
        assert_eq!(key(&standard, 5), picture(1, 4, 6).key);
        assert_ne!(key(&standard, 6), key(&standard, 5));
        assert_ne!(key(&processor, 5), key(&standard, 5));
    }

    /// The largest image is about two default prefill units. Every unit must take
    /// exactly its own rows and positions, and no snapshot may end inside.
    #[test]
    fn an_image_larger_than_a_prefill_unit_crosses_unit_boundaries() {
        use cuteafd_engine::prefix::{plan_media_points, PointPolicy};
        const HIDDEN: usize = 2;
        let mut tokens = vec![3; 700];
        tokens.extend([BEGIN, IMAGE, END]);
        tokens.extend([4; 900]);
        let image = picture(9, 80, 100);
        let mut bound = binder(HIDDEN).bind(request(vec![image.clone()]), tokens, 1 << 20).unwrap();
        let (len, rows) = (bound.tokens.len(), 8000);
        assert_eq!(len, 700 + 2 + rows + 900);
        let features: Vec<u8> = (0..rows * HIDDEN).flat_map(|v| (v as u16).to_le_bytes()).collect();
        let mut cache = EmbeddingCache::new(features.len());
        let pin = cache.reserve(image.key, features.len()).unwrap();
        bound.media.attach(cache.complete(image.key, Arc::from(features.clone())).unwrap()).unwrap();
        drop(pin);
        for unit in [512, 4096, 5000] {
            let plan = plan_media_points(0, len, unit, &[4500], unit, 1,
                PointPolicy { gap: 2048, boundaries: 1, per_request: 8 }, bound.media.spans());
            assert_eq!(plan.chunks.last(), Some(&len));
            assert!(plan.chunks.iter().any(|&end| end > 701 && end < 8701), "some unit ends inside the image");
            assert!(plan.points.iter().all(|&(_, p)| round_frontier(p, bound.media.spans()) == p));
            let (mut start, mut chunk, mut seen, mut replaced) = (0, MediaChunk::default(), Vec::new(), 0);
            for &end in &plan.chunks {
                assert!(end - start <= unit);
                bound.media.write_chunk(start, end, &mut chunk).unwrap();
                seen.extend_from_slice(&chunk.features);
                for &index in &chunk.indices {
                    let row = start + index as usize;
                    assert_eq!(bound.tokens[row], IMAGE);
                    let k = (row - 701) as i32;
                    assert_eq!(bound.rope.at(row).unwrap(), [701, 701 + k / 100, 701 + k % 100]);
                }
                replaced += chunk.indices.len();
                start = end;
            }
            assert_eq!((replaced, &seen), (rows, &features), "unit {unit}");
        }
        // Text resumes 100 after the image began, not 8000.
        assert_eq!(bound.rope.at(8701).unwrap(), [801; 3]);
        assert_eq!(bound.rope.at(len).unwrap(), [(len - 7900) as i32; 3]);
    }

    #[test]
    #[ignore = "requires FFmpeg and CUTEAFD_GLM54_VIDEO (66 frames, 4 fps, 224x168)"]
    fn glm_video_pairs_reach_the_scheduler() -> Result<()> {
        use cuteafd_api::openai::media::{MediaPreparer, ImageUrlFetch, video::VideoReader};
        use std::time::{Duration, Instant};
        let cfg = ProcessorConfig::for_family(ImageFamily::Glm54);
        let preparer = MediaPreparer::new(cfg.clone(), EncoderId([1; 32]), ImageUrlFetch::Off, 1)?;
        let clip = std::fs::read(std::env::var("CUTEAFD_GLM54_VIDEO")?)?;
        let reader = VideoReader::open(clip, &preparer.limits, Instant::now() + Duration::from_secs(30))?;
        let mut used = 0;
        let (text, pairs) = preparer.glm54_clip(reader, &mut used)?;
        assert_eq!(used, 17 * 2 * 224 * 168 * 3);
        assert!(text.ends_with("<|end_of_image|>15.5 seconds"));
        assert_eq!(text.matches("<|image|>").count(), 17);
        let mut tokens = vec![154832];
        for _ in &pairs { tokens.extend([BEGIN, IMAGE, END, 1]); }
        tokens.push(154833);
        let binder = binder(6144);
        assert!(binder.bind(request(pairs.clone()), tokens[1..tokens.len()-1].to_vec(), 4096).is_err());
        let (prompt, media, jobs) = binder.prepare(request(pairs.clone()), tokens.clone(), 4096)?;
        assert!(prompt.job.media.iter().all(|image| image.rgb8.is_empty()));
        assert!(jobs.iter().all(|job| job.validate().is_ok()));
        binder.rope(&prompt.tokens, &prompt.job, &media)?;
        let retry = binder.prepare(prompt.job, tokens.clone(), 4096).err().context("stripped prompt was re-encoded")?;
        assert!(retry.to_string().contains("after RGB release"));
        let mut mislabeled = (*pairs[0]).clone();
        mislabeled.processor = cfg.id();
        assert!(mislabeled.patches(&cfg).is_err());
        assert!(binder.prepare(request(vec![Arc::new(mislabeled)]), vec![BEGIN, IMAGE, END], 4096).is_err());
        let bound = binder.bind(request(pairs.clone()), tokens, 4096)?;
        assert_eq!(bound.jobs.len(), 17);
        assert_eq!(bound.media.spans().len(), 17);
        for (job, pair) in bound.jobs.iter().zip(&pairs) {
            job.validate()?;
            assert_eq!(job.tokens, 48);
            let patches = pair.patches(&cfg)?;
            for (channel, table) in cfg.normalization_parameters().chunks(256).enumerate() {
                for frame in 0..2 {
                    let pixel = pair.rgb8[frame * 224 * 168 * 3 + channel] as usize;
                    assert_eq!(patches[(2 * channel + frame) * 196], table[pixel]);
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "FFmpeg, CUTEAFD_GLM54_VIDEO, pinned GlmLoopModel CUTEAFD_GLM54_CHAT"]
    fn glm_video_rope_admission_cancel_and_restore() -> Result<()> {
        use cuteafd_api::openai::media::{ImageUrlFetch, MediaPreparer, video::VideoReader};
        use cuteafd_engine::media::{FakeEncoder, MediaAdmission, MediaPoll, MediaWaiter};
        use std::time::{Duration, Instant};
        let oracle: serde_json::Value = serde_json::from_reader(std::fs::File::open(std::env::var("CUTEAFD_GLM54_CHAT")?)?)?;
        let reference: Vec<u32> = serde_json::from_value(oracle["ids"].clone())?;
        let positions: Vec<[i32;3]> = serde_json::from_value(oracle["rope"].clone())?;
        let mut input = reference.clone();
        input.dedup_by(|a,b| *a == IMAGE && *b == IMAGE);
        let preparer = MediaPreparer::new(ProcessorConfig::for_family(ImageFamily::Glm54),
            EncoderId([1; 32]), ImageUrlFetch::Off, 1)?;
        let bytes = std::fs::read(std::env::var("CUTEAFD_GLM54_VIDEO")?)?;
        let reader = VideoReader::open(bytes, &preparer.limits, Instant::now() + Duration::from_secs(30))?;
        let (_, pairs) = preparer.glm54_clip(reader, &mut 0)?;
        let binder = binder(6144);
        assert!(binder.prepare(request(pairs.clone()), input.clone(), reference.len() - 1).is_err());
        let (prompt, media, jobs) = binder.prepare(request(pairs), input, reference.len())?;
        assert_eq!(prompt.tokens, reference);
        let rope = binder.rope(&reference, &prompt.job, &media)?;
        assert_eq!(positions.len(), reference.len());
        for (row, position) in positions.iter().enumerate() {
            assert_eq!(&rope.at(row)?, position);
        }
        let next = reference.len() as i32 + oracle["delta"].as_i64().unwrap() as i32;
        assert_eq!(rope.at(reference.len())?, [next;3]);
        let mut queue = MediaAdmission::new(EmbeddingCache::new(16 << 20), FakeEncoder::default(), 2);
        binder.configure_video(&mut queue);
        queue.encoder_mut().delay_polls = 1;
        // A full restore must skip every encode. If the prefix disappears
        // before assignment, retained jobs can still supply every raster.
        let waiter = MediaWaiter::new((), media, jobs, reference.len())?;
        queue.enqueue(waiter).unwrap();
        let MediaPoll::Ready(restored) = queue.poll(|_| false) else { panic!("full prefix missed") };
        assert_eq!(queue.encoder().submitted, 0);
        assert_eq!(restored.resume(), reference.len());
        let waiter = restored.reconcile(0).err().context("evicted prefix must request missing features")?;
        queue.enqueue(waiter).unwrap();
        let submitted = queue.encoder().submitted;
        assert!(submitted > 0);
        assert!(matches!(queue.poll(|_| true), MediaPoll::Empty));
        assert_eq!(queue.encoder().cancelled, submitted);
        assert_eq!(queue.encoder().pending(), 0);
        assert_eq!(queue.cache.bytes(), 0);
        Ok(())
    }

    #[test]
    fn video_without_prepared_pairs_is_refused_in_every_spelling() {
        let binder = binder(6144);
        let job = || request(vec![picture(1, 4, 4)]);
        for tokens in [
            vec![154832, IMAGE, 154833],             // the reference's own expansion
            vec![154832, 154855, 154833],
            vec![154832, BEGIN, IMAGE, END, 154833],
            vec![1, 154855, BEGIN, IMAGE, END],
        ] {
            let error = binder.bind(job(), tokens, 4096).unwrap_err().to_string();
            assert!(error.contains("video input is not supported"), "{error}");
        }
    }
}
