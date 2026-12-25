//! Private Ling vision qualification. Public startup and the LM adapter
//! remain text-only until feature injection and device admission are qualified.
mod video;
pub use video::SampledClip;

use crate::shared::{
    probe,
    qwen::scheduler::Prompt,
    vision::{EncoderService, EncoderTicket, TowerSpec},
};
use anyhow::{Context, Result, ensure};
use cuteafd_api::openai::{NativeRequest, media::MediaPreparer};
use cuteafd_engine::media::{EncodeJob, MediaKeys, RequestMedia};
use cuteafd_loader_io::media::{ExpandedMediaPrompt, SpanExpander};
use cuteafd_loader_ling3::families::ling3::Ling3Config;
use std::{path::Path, sync::Arc};

pub struct StillProcessor {
    preparer: Arc<MediaPreparer>,
    markers: SpanExpander,
    hidden: usize,
    video: [u32; 3],
    snapshot: std::path::PathBuf,
}

/// One sampled clip, already resized to a common canvas. RGB8 is tightly
/// packed THWC with no temporal padding. Dimensions are pixels, not patches.
#[derive(Clone, Copy)]
pub struct DecodedClip<'a> {
    pub rgb: &'a [u8],
    pub frames_hw: [usize; 3],
    pub timestamps: &'a [f64],
}

/// Default sequence sampling for file inputs in e3042e5f
/// bailingmm_utils_video.py (v1). FPS is the reader's effective source
/// rate, after any backend-specific metadata correction.
pub struct VideoSampling {
    indices: Vec<usize>,
    timestamps: Vec<f64>,
}

impl VideoSampling {
    pub fn new(source_frames: usize, fps: f64) -> Result<Self> {
        ensure!(
            source_frames > 0 && fps.is_finite() && fps > 0.0,
            "invalid Ling source frame count or rate"
        );
        // v1_smart_nframes rounds the ceiling down to a pair, but truncates
        // the requested 2 fps count independently. Odd samples are legal.
        let ceiling = (source_frames.min(32) / 2 * 2).max(1);
        let count = (source_frames as f64 / fps * 2.0).clamp(1.0, ceiling as f64) as usize;
        let sampled_fps = count as f64 / source_frames as f64 * fps;
        ensure!(sampled_fps > 0.0, "Ling sample rate underflow");
        // np.linspace(..., dtype=int) floors and fixes the final endpoint.
        let last = source_frames - 1;
        let step = last as f64 / (count - 1).max(1) as f64;
        let indices = (0..count)
            .map(|i| {
                if i > 0 && i == count - 1 {
                    last
                } else {
                    (i as f64 * step) as usize
                }
            })
            .collect();
        // The vendor timestamps use sample order, not rounded source indices.
        let timestamps: Vec<_> = (0..count).map(|i| i as f64 / sampled_fps).collect();
        ensure!(
            timestamps[count - 1].is_finite(),
            "Ling sample time overflow"
        );
        Ok(Self {
            indices,
            timestamps,
        })
    }

    /// Decode these frames in order. Leave the last singleton unpadded for
    /// submit_video, which repeats its RGB and timestamp together.
    pub fn indices(&self) -> &[usize] {
        &self.indices
    }

    /// Bind the reader's resized THWC output to its sampling clock.
    pub fn clip<'a>(
        &'a self,
        rgb: &'a [u8],
        [height, width]: [usize; 2],
    ) -> Result<DecodedClip<'a>> {
        let clip = DecodedClip {
            rgb,
            frames_hw: [self.indices.len(), height, width],
            timestamps: &self.timestamps,
        };
        clip.validate_rgb()?;
        Ok(clip)
    }
}

impl DecodedClip<'_> {
    fn validate_rgb(&self) -> Result<()> {
        let [frames, height, width] = self.frames_hw;
        ensure!(
            !self.rgb.is_empty()
                && height
                    .checked_mul(width)
                    .and_then(|n| n.checked_mul(3))
                    .and_then(|n| n.checked_mul(frames))
                    == Some(self.rgb.len()),
            "Ling clip requires complete tightly packed RGB8 frames"
        );
        Ok(())
    }
}

/// Complete private qualification result. No still cache identities.
pub struct EncodedClip {
    tokens: Vec<u32>,
    positions: Positions,
    hidden: usize,
    features: Vec<u16>,
    grid_elements: usize,
}

/// Dropping the ticket cancels unpublished work. The queue owns both
/// buffers until CUDA drains, even when the request is cancelled.
pub struct PendingClip {
    ticket: EncoderTicket,
    encoded: Option<EncodedClip>,
}

impl PendingClip {
    pub fn poll(&mut self) -> Result<Option<EncodedClip>> {
        ensure!(self.encoded.is_some(), "clip already consumed");
        let result = match self.ticket.poll() {
            Ok(None) => return Ok(None),
            Ok(Some(features)) => Ok(features),
            Err(error) => Err(error),
        };
        let clip = self.encoded.take().context("clip already consumed")?;
        clip.complete(result?).map(Some)
    }

    /// Offline qualification only. Serving must poll.
    pub fn wait(self) -> Result<EncodedClip> {
        let clip = self.encoded.context("clip already consumed")?;
        clip.complete(self.ticket.wait()?)
    }
}

impl EncodedClip {
    fn complete(mut self, features: Vec<u16>) -> Result<Self> {
        ensure!(
            self.grid_elements.checked_mul(self.positions.0.len()) == Some(features.len()),
            "Ling clip feature extent mismatch"
        );
        self.features = features;
        Ok(self)
    }

    pub fn prompt(&self) -> (&[u32], &Positions) {
        (&self.tokens, &self.positions)
    }

    /// Stage an already projected clip for private, cold singleton prefill.
    /// Charge each grid against the caller's ephemeral lease budget. No
    /// lookup or retention in the still cache, even for a repeated frame.
    pub fn into_prefill(
        mut self,
        cache: &mut cuteafd_engine::media::EmbeddingCache,
    ) -> Result<(Vec<u32>, Positions, RequestMedia)> {
        use cuteafd_engine::media::{ImageKey, MediaSpan};
        use sha2::{Digest, Sha256};

        ensure!(cache.capacity() == 0, "Ling clips require ephemeral leases");
        let mut spans = Vec::with_capacity(self.positions.0.len());
        let mut leases = Vec::with_capacity(self.positions.0.len());
        for (grid, rows) in self
            .positions
            .0
            .iter_mut()
            .zip(self.features.chunks_exact(self.grid_elements))
        {
            // Shared visual keys identify the exact BF16 replacement and
            // spatial coordinates. Separate temporal grids from stills.
            let mut hash = Sha256::new();
            hash.update(b"cuteafd.ling3.clip.grid.v1");
            for value in [grid.start, grid.width, self.hidden] {
                hash.update((value as u64).to_le_bytes());
            }
            let bytes: Vec<u8> = rows.iter().copied().flat_map(u16::to_le_bytes).collect();
            hash.update(&bytes);
            let key = ImageKey(hash.finalize().into()).into();
            let _pin = cache.reserve(key, bytes.len())?;
            leases.push(cache.complete(key, bytes.into())?);
            grid.key = Some(key);
            spans.push(MediaSpan {
                key,
                start: grid.start,
                len: grid.end - grid.start,
            });
        }
        let mut media = RequestMedia::new(spans, self.hidden, self.tokens.len())?;
        for lease in leases {
            media.attach(lease)?;
        }
        Ok((self.tokens, self.positions, media))
    }

    /// Each BF16 grid replaces exactly the indicated prompt rows, skipping
    /// interleaved timestamp text and wrappers.
    pub fn grids(&self) -> impl ExactSizeIterator<Item = (std::ops::Range<usize>, &[u16])> {
        self.positions
            .0
            .iter()
            .map(|g| g.start..g.end)
            .zip(self.features.chunks_exact(self.grid_elements))
    }
}

impl StillProcessor {
    /// Construct both owners from one snapshot and one admitted output cap.
    pub fn load(
        snapshot: &Path,
        revision: &str,
        sm: u32,
        rows: usize,
    ) -> Result<(Self, TowerSpec)> {
        let tower = TowerSpec::ling_still(snapshot, rows)?;
        let processor = tower.processor_from_snapshot(snapshot)?;
        let id = tower.encoder_id(revision, sm);
        let owner = Self::bind(
            snapshot,
            MediaPreparer::for_loaded_encoder(processor, id, 4)?,
        )?;
        ensure!(
            owner.hidden == tower.native.output_width as usize,
            "Ling projector width mismatch"
        );
        Ok((owner, tower))
    }

    fn bind(snapshot: &Path, preparer: MediaPreparer) -> Result<Self> {
        let config = cuteafd_loader_io::read_json_file(&snapshot.join("config.json"))?;
        let cfg = Ling3Config::from_hf(&config)?;
        let markers = SpanExpander::from_config(&config, cfg.vocab.try_into()?)?;
        let video_id = |name: &str| -> Result<u32> {
            Ok(config[name]
                .as_u64()
                .with_context(|| format!("missing Ling {name}"))?
                .try_into()?)
        };
        let video = [
            video_id("video_token_id")?,
            video_id("video_start_token_id")?,
            video_id("video_end_token_id")?,
        ];
        Ok(Self {
            preparer: Arc::new(preparer),
            markers,
            hidden: cfg.hidden,
            video,
            snapshot: snapshot.to_owned(),
        })
    }

    pub fn preparer(&self) -> Arc<MediaPreparer> {
        self.preparer.clone()
    }

    /// Submit one unpadded THWC clip to the admitted tower. Validate prompt,
    /// temporal layout and context before occupying the bounded owner queue.
    pub fn submit_video(
        &self,
        service: &EncoderService,
        template: &[u32],
        rgb: Arc<Vec<u8>>,
        frames_hw: [usize; 3],
        timestamps: &[f64],
        context: usize,
    ) -> Result<PendingClip> {
        ensure!(
            (1..=32).contains(&frames_hw[0]),
            "Ling V1 requires 1..=32 frames"
        );
        let clip = DecodedClip {
            rgb: &rgb,
            frames_hw,
            timestamps,
        };
        let (shape, mut encoded) = self.plan_video(template, clip, context)?;
        let ticket = service.submit_ling_clip(
            rgb,
            shape,
            self.preparer.config().normalization_parameters(),
            std::mem::take(&mut encoded.features),
        )?;
        Ok(PendingClip {
            ticket,
            encoded: Some(encoded),
        })
    }

    #[cfg(test)]
    fn encode_video_with(
        &self,
        template: &[u32],
        clip: DecodedClip<'_>,
        context: usize,
        encode: impl FnOnce([usize; 3], &mut [u16]) -> Result<()>,
    ) -> Result<EncodedClip> {
        let (shape, mut encoded) = self.plan_video(template, clip, context)?;
        encode(shape, &mut encoded.features)?;
        Ok(encoded)
    }

    fn plan_video(
        &self,
        template: &[u32],
        clip: DecodedClip<'_>,
        context: usize,
    ) -> Result<([usize; 3], EncodedClip)> {
        let [frames, height, width] = clip.frames_hw;
        let patch = self.preparer.config().patch as usize;
        clip.validate_rgb()?;
        ensure!(
            height % patch == 0 && width % patch == 0,
            "Ling video canvas must be patch aligned"
        );
        let shape = [frames, height / patch, width / patch];
        let (tokens, positions) = self.expand_video(template, clip.timestamps, shape, context)?;
        let grid = positions.0.first().context("missing Ling video grid")?;
        let grid_elements = (grid.end - grid.start)
            .checked_mul(self.hidden)
            .context("Ling video grid stride")?;
        let elements = grid_elements
            .checked_mul(positions.0.len())
            .context("Ling video feature extent")?;
        let mut features = Vec::new();
        features.try_reserve_exact(elements)?;
        features.resize(elements, 0);
        Ok((
            shape,
            EncodedClip {
                tokens,
                positions,
                features,
                hidden: self.hidden,
                grid_elements,
            },
        ))
    }

    /// Private qualification only. The e3042e5f chat template emits one
    /// video_start / video_pad / video_end triple. Supply one timestamp per
    /// sampled RGB frame before temporal padding, plus original frame count and pre-merge patch H/W.
    pub fn expand_video(
        &self,
        template: &[u32],
        timestamps: &[f64],
        shape: [usize; 3],
        context: usize,
    ) -> Result<(Vec<u32>, Positions)> {
        let [pad, start, end] = self.video;
        let at = template
            .windows(3)
            .position(|w| w == [start, pad, end])
            .context("missing wrapped Ling video placeholder")?;
        let suffix = &template[at + 3..];
        let markers = self.markers;
        ensure!(
            template[..at]
                .iter()
                .chain(suffix)
                .all(|&id| id < markers.vocabulary
                    && !self.video.contains(&id)
                    && ![markers.placeholder, markers.start, markers.end].contains(&id)),
            "expected exactly one Ling clip without images"
        );
        ensure!(
            timestamps.len() == shape[0],
            "Ling frame count and timestamps disagree"
        );
        let (_, _, len) = self.video_grid(shape)?;
        ensure!(
            timestamps.iter().all(|&t| t.is_finite() && t >= 0.0)
                && timestamps.windows(2).all(|pair| pair[0] <= pair[1]),
            "invalid Ling frame timestamps"
        );
        let config: serde_json::Value =
            cuteafd_loader_io::read_json_file(&self.snapshot.join("preprocessor_config.json"))?;
        ensure!(
            config["use_interleaved_frame_timestamp"] == true
                && self.preparer.config().temporal == 2,
            "expected interleaved Ling video pairs"
        );
        let tokenizer = cuteafd_loader_io::cached_tokenizer(&self.snapshot)?;
        ensure!(
            tokenizer.added_token_ids(&[
                "<|video_start|>",
                "<|video_pad|>",
                "<|video_end|>",
                "<|vision_start|>",
                "<|vision_end|>"
            ]) == [start, pad, end, markers.start, markers.end],
            "Ling video tokenizer and config disagree"
        );
        let mut remaining = context
            .checked_sub(template.len() - 1)
            .context("Ling video exceeds context")?;
        let mut tokens = template[..at + 1].to_vec();
        for pair in timestamps.chunks(2) {
            // The native odd tail repeats its last frame, including its time.
            let seconds = (pair[0] + pair[pair.len() - 1]) / 2.0;
            ensure!(seconds.is_finite(), "Ling pair timestamp overflow");
            let ids = tokenizer.encode_ids(&format!("<{seconds:.1} seconds>"))?;
            remaining = remaining
                .checked_sub(ids.len() + 2)
                .and_then(|n| n.checked_sub(len))
                .context("Ling video exceeds context")?;
            tokens.extend(ids);
            tokens.push(markers.start);
            tokens.extend(std::iter::repeat_n(pad, len));
            tokens.push(markers.end);
        }
        tokens.extend_from_slice(&template[at + 2..]);
        let positions = self.video_positions(&tokens, shape)?;
        Ok((tokens, positions))
    }

    fn video_grid(&self, [frames, h, w]: [usize; 3]) -> Result<(usize, usize, usize)> {
        let config = self.preparer.config();
        let (height, width, len) = config
            .token_geometry()
            .extent([1, h.try_into()?, w.try_into()?])
            .context("Ling video grid")?;
        ensure!(
            frames > 0 && len <= config.max_image_tokens,
            "invalid Ling video extent"
        );
        Ok((height, width, len))
    }

    /// Position-only qualification of one clip in a fully expanded prompt.
    /// As in encode_ling_video_grid_into, H/W count patches before spatial merge.
    /// Bailing e3042e5f _expand_video_tokens wraps each temporal pair in its
    /// own vision markers. Timestamps and wrappers are ordinary text rows.
    pub fn video_positions(&self, tokens: &[u32], [frames, h, w]: [usize; 3]) -> Result<Positions> {
        let config = self.preparer.config();
        let (height, width, len) = self.video_grid([frames, h, w])?;
        let mut positions = Positions::default();
        let mut offset = 0;
        let pad = self.video[0];
        for run in tokens.chunk_by(|a, b| (*a == pad) == (*b == pad)) {
            let end = offset + run.len();
            if run[0] == pad {
                ensure!(
                    run.len() == len
                        && offset > 0
                        && tokens[offset - 1] == self.markers.start
                        && tokens.get(end) == Some(&self.markers.end),
                    "Ling video grid does not match expanded tokens"
                );
                positions.push_grid(None, offset, end, height, width);
            } else {
                ensure!(
                    !run.contains(&self.markers.placeholder),
                    "unexpected Ling image"
                );
            }
            offset = end;
        }
        // The last unpaired frame is repeated within its pair.
        ensure!(
            positions.0.len() == frames.div_ceil(config.temporal as usize),
            "Ling video temporal group count mismatch"
        );
        Ok(positions)
    }

    /// Input is the tokenized template, including its text separators. Only
    /// the enclosed image pad expands. Probe ids are already expanded.
    pub fn prepare(
        &self,
        job: NativeRequest,
        tokens: Vec<u32>,
        context: usize,
    ) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
        ensure!(
            job.audio.is_empty()
                && job.images.is_empty()
                && job.image_groups.is_empty()
                && !tokens.iter().any(|token| self.video.contains(token)),
            "Ling accepts only independent still images"
        );
        let config = self.preparer.config();
        let normal = config.id();
        let low = config.with_detail(true);
        let low_id = low.id();
        let mut jobs = Vec::with_capacity(job.media.len());
        for image in &job.media {
            let grid = [image.grid.t, image.grid.h, image.grid.w];
            let (_, _, rows) = config
                .token_geometry()
                .extent(grid)
                .context("Ling still grid")?;
            ensure!(
                image.encoder == self.preparer.encoder()
                    && (image.processor == normal
                        || (image.processor == low_id && rows <= low.max_image_tokens))
                    && image.tokens == rows
                    && rows <= config.max_image_tokens
                    && image.pixels.canvas
                        == [
                            grid[2].checked_mul(config.patch).context("width")?,
                            grid[1].checked_mul(config.patch).context("height")?
                        ],
                "Ling image does not match the loaded encoder or processor"
            );
            jobs.push(EncodeJob::image_with_pixels(
                image.key,
                grid,
                image.rgb8.clone(),
                image.pixels,
                rows,
                self.hidden,
            ));
        }
        let images = job
            .media
            .iter()
            .map(|i| i.as_ref().clone())
            .collect::<Vec<_>>();
        let ExpandedMediaPrompt {
            tokens,
            media: spans,
        } = if let Some(p) = job.probe.as_ref().filter(|p| p.spec.prompt_ids.is_some()) {
            let media = probe::image_spans(
                &p.spec,
                &tokens,
                &images,
                probe::ImageMarkers::Bounded(self.markers),
                context,
            )?;
            ExpandedMediaPrompt { tokens, media }
        } else {
            for marker in [self.markers.start, self.markers.end] {
                ensure!(
                    tokens.iter().filter(|&&id| id == marker).count() == images.len(),
                    "unbound Ling vision marker"
                );
            }
            self.markers.expand(&tokens, &images, context)?
        };
        let keys = MediaKeys::new(&tokens, self.markers.vocabulary, &spans)?;
        let media = RequestMedia::new(spans, self.hidden, tokens.len())?;
        probe::image_echo(&job, media.spans())?;
        Ok((Prompt { job, tokens, keys }, media, jobs))
    }
}

impl Positions {
    /// Called at the shared scheduler's ready boundary, after the async waiter
    /// has reconciled prefix coverage. Restored spans still shift later rows.
    pub fn from_request(
        tokens: &[u32],
        job: &NativeRequest,
        media: &RequestMedia,
    ) -> Result<Positions> {
        ensure!(
            tokens.len() == media.prompt_len() && job.media.len() == media.spans().len(),
            "Ling image count or prompt length mismatch"
        );
        let mut positions = Positions::default();
        for (span, image) in media.spans().iter().zip(&job.media) {
            let (height, width, len) = cuteafd_core::media::ImageTokenGeometry::MERGED
                .extent([image.grid.t, image.grid.h, image.grid.w])
                .context("Ling still grid")?;
            ensure!(
                span.len == len && span.key == image.key.into(),
                "Ling image order or extent mismatch"
            );
            positions.push_grid(
                Some(span.key),
                span.start,
                span.checked_end().context("image end")?,
                height,
                width,
            );
        }
        Ok(positions)
    }
}

/// Sparse Bailing get_rope_index. Each grid advances the text cursor by the
/// longer merged edge. KV slots always use the uncompressed token offset.
#[derive(Clone, Default, Debug)]
pub struct Positions(Vec<Grid>);

#[derive(Clone, Debug)]
struct Grid {
    // Position-only video grids have no cache identity and cannot bind as stills.
    key: Option<cuteafd_core::media::MediaKey>,
    start: usize,
    end: usize,
    base: usize,
    width: usize,
    skipped: usize,
}

impl Positions {
    fn push_grid(
        &mut self,
        key: Option<cuteafd_core::media::MediaKey>,
        start: usize,
        end: usize,
        height: usize,
        width: usize,
    ) {
        let skipped = self.0.last().map_or(0, |grid| grid.skipped);
        self.0.push(Grid {
            key,
            start,
            end,
            base: start - skipped,
            width,
            skipped: skipped + (end - start - height.max(width)),
        });
    }

    pub(super) fn matches(&self, media: &RequestMedia) -> bool {
        self.0.len() == media.spans().len()
            && self.0.iter().zip(media.spans()).all(|(grid, span)| {
                grid.key == Some(span.key)
                    && grid.start == span.start
                    && Some(grid.end) == span.checked_end()
            })
    }

    /// Signed row-major (T,H,W) for any prefill slice or continuation.
    pub fn rows(&self, start: usize, rows: usize) -> Result<Vec<i64>> {
        let end = start.checked_add(rows).context("Ling position range")?;
        i64::try_from(end)?;
        let mut result = Vec::new();
        result.try_reserve_exact(rows.checked_mul(3).context("Ling coordinate count")?)?;
        let mut index = self.0.partition_point(|g| g.end <= start);
        for row in start..end {
            if self.0.get(index).is_some_and(|g| row >= g.end) {
                index += 1;
            }
            let xyz = if let Some(g) = self.0.get(index).filter(|g| row >= g.start) {
                let cell = row - g.start;
                [g.base, g.base + cell / g.width, g.base + cell % g.width]
            } else {
                let skipped = if index == 0 {
                    0
                } else {
                    self.0[index - 1].skipped
                };
                [row - skipped; 3]
            };
            result.extend(xyz.map(|value| value as i64));
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_engine::media::{
        EmbeddingCache, FakeEncoder, MediaAdmission, MediaChunk, MediaPoll, MediaWaiter,
    };
    use cuteafd_loader_io::media::{ImageProcessor, PreparedImage, RgbImage};

    fn request(images: Vec<Arc<PreparedImage>>) -> NativeRequest {
        NativeRequest {
            ignore_eos: false,
            min_tokens: 0,
            prefill_timing: None,
            image_groups: Vec::new(),
            prefix_cache_source: Default::default(),
            finish_detail: Default::default(),
            literal_spans: Vec::new(),
            prompt: String::new(),
            constraint: None,
            images: Vec::new(),
            media: images,
            audio: Vec::new(),
            max_tokens: 4,
            sampling: Default::default(),
            stop_token_ids: Vec::new(),
            events: tokio::sync::mpsc::unbounded_channel().0,
            usage: None,
            probe: None,
        }
    }

    #[test]
    #[ignore = "requires CUTEAFD_LING_VISION_SNAPSHOT, no GPU"]
    fn ling_async_still_uses_admitted_official_tower() -> Result<()> {
        let root = std::path::PathBuf::from(std::env::var("CUTEAFD_LING_VISION_SNAPSHOT")?);
        let (processor, tower) =
            StillProcessor::load(&root, root.file_name().unwrap().to_str().unwrap(), 120, 64)?;
        let prep = processor.preparer();
        assert_eq!(prep.config().max_image_tokens, 64);
        assert_eq!(tower.native.max_tokens, 64);
        exercise_async(processor)
    }

    #[test]
    fn ling_async_still_reuses_features_and_keeps_absolute_coordinates() -> Result<()> {
        exercise_async(fixture_processor()?)
    }

    fn fixture_processor() -> Result<StillProcessor> {
        use cuteafd_loader_io::media::{EncoderId, ImageFamily, ProcessorConfig};
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../cuteafd-loader/src/families/ling3/fixtures");
        let headers =
            cuteafd_loader_io::read_json_file(&fixture.join("official-vision-headers.json"))?;
        let id = EncoderId::derive("ling3", "fixture", &headers, 1, 120);
        let processor = ProcessorConfig::from_snapshot(&fixture, ImageFamily::LingStill)?;
        let prep = MediaPreparer::new(
            processor,
            id,
            cuteafd_api::openai::media::ImageUrlFetch::Off,
            1,
        )?;
        StillProcessor::bind(&fixture, prep)
    }

    #[test]
    #[ignore = "requires saved Ling vendor clip and official snapshot, CPU only"]
    fn vendor_clip_prefill() -> Result<()> {
        use super::super::{execution::Tables, prefix::Placement};
        use std::{env, fs, path::PathBuf};
        let root = PathBuf::from(env::var("CUTEAFD_LING_VISION_SNAPSHOT")?);
        let dir = PathBuf::from(env::var("CUTEAFD_LING_CLIP_ORACLE")?);
        let r: serde_json::Value = cuteafd_loader_io::read_json_file(&dir.join("clip.json"))?;
        let revision = r["revision"].as_str().unwrap();
        ensure!(root.ends_with(revision));
        let (processor, _) = StillProcessor::load(&root, revision, 120, 64)?;
        let template = cuteafd_loader_io::cached_tokenizer(&root)?
            .encode_ids(r["prompt"].as_str().unwrap())?;
        use crate::shared::vision::VisionError;
        let rgb = Arc::new(fs::read(dir.join("clip.rgb"))?);
        let data = fs::read(dir.join("projected.bf16"))?;
        let features = || {
            data.chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect::<Vec<_>>()
        };
        let times: Vec<f64> = serde_json::from_value(r["timestamps"].clone())?;
        let frames_hw = serde_json::from_value(r["frames_hw"].clone())?;
        let tokens: Vec<u32> = serde_json::from_value(r["tokens"].clone())?;
        let positions: Vec<i64> = serde_json::from_value(r["positions"].clone())?;
        let (service, reply) = EncoderService::clip_queue_for_test();
        let submit = || {
            processor.submit_video(
                &service,
                &template,
                rgb.clone(),
                frames_hw,
                &times,
                tokens.len(),
            )
        };
        assert!(
            processor
                .submit_video(
                    &service,
                    &template,
                    rgb.clone(),
                    frames_hw,
                    &times,
                    tokens.len() - 1
                )
                .is_err()
        );
        let queued = submit()?;
        let mut pending = submit()?;
        assert!(pending.poll()?.is_none());
        let full = submit().err().context("expected backpressure")?;
        assert!(matches!(
            full.downcast_ref::<VisionError>(),
            Some(VisionError::QueueFull)
        ));
        drop(queued);
        assert!(reply(Err(VisionError::Cancelled)).1);
        let retry = submit()?;
        assert!(Arc::ptr_eq(&reply(Ok(features())).0, &rgb));
        let ready = pending.poll()?.context("missing projected grids")?;
        assert_eq!(ready.prompt().0, tokens);
        assert_eq!(
            pending.poll().err().unwrap().to_string(),
            "clip already consumed"
        );
        assert!(Arc::ptr_eq(&reply(Ok(features())).0, &rgb));
        assert_eq!(retry.wait()?.prompt().0, tokens);
        for result in [Err(VisionError::Cancelled), Ok(features()[1..].to_vec())] {
            let mut failed = submit()?;
            reply(result);
            assert!(failed.poll().is_err());
            assert_eq!(
                failed.poll().err().unwrap().to_string(),
                "clip already consumed"
            );
        }
        let replay = || -> Result<EncodedClip> {
            let ticket = submit()?;
            reply(Ok(features()));
            ticket.wait()
        };
        let mut short = EmbeddingCache::new(0).with_ephemeral_limit(data.len() - 1);
        assert!(replay()?.into_prefill(&mut short).is_err());
        assert_eq!(short.ephemeral_bytes(), 0);
        let mut cache = EmbeddingCache::new(0).with_ephemeral_limit(data.len());
        let (native, coords, media) = replay()?.into_prefill(&mut cache)?;
        assert_eq!(native, tokens);
        assert_eq!(cache.ephemeral_bytes(), data.len());
        let mut p = Placement {
            pages: vec![0],
            ..Default::default()
        };
        p.bind(coords, media, tokens.len(), 0)?;
        // Split both grids. The middle unit crosses the timestamp and wrappers.
        let mut recovered = vec![];
        for (start, end) in [(0, 15), (15, 34), (34, tokens.len())] {
            let unit = Tables::for_unit(&p, start, end - start)?;
            assert_eq!(unit.positions, positions[3 * start..3 * end]);
            let chunk = unit.image.unwrap();
            let expected: Vec<_> = tokens[start..end]
                .iter()
                .enumerate()
                .filter_map(|(i, &t)| (t == r["video_token"]).then_some(i as u32))
                .collect();
            assert_eq!(chunk.indices, expected);
            recovered.extend_from_slice(&chunk.features);
        }
        assert_eq!(recovered, data);
        drop(p);
        assert_eq!(cache.ephemeral_bytes(), 0);
        Ok(())
    }

    #[test]
    fn ling_sequence_sampling_uses_the_v1_clock() -> Result<()> {
        assert_eq!(VideoSampling::new(1, 30.)?.indices(), [0]);
        assert_eq!(VideoSampling::new(3, 1.)?.indices(), [0, 2]);
        let capped = VideoSampling::new(600, 30.)?;
        assert_eq!(capped.indices().len(), 32);
        assert_eq!(capped.indices()[1], 19);
        assert_eq!(capped.indices()[31], 599);
        assert_eq!(capped.timestamps[31], 19.375);
        for (count, fps) in [
            (0, 2.),
            (1, 0.),
            (1, -1.),
            (2, f64::NAN),
            (2, f64::INFINITY),
        ] {
            assert!(VideoSampling::new(count, fps).is_err());
        }
        Ok(())
    }

    const VIDEO_ORACLE: [u32; 30] = [
        157160, 27, 15, 13, 20, 10118, 29, 157158, 156909, 156909, 156909, 156909, 156909, 156909,
        157159, 27, 17, 13, 15, 10118, 29, 157158, 156909, 156909, 156909, 156909, 156909, 156909,
        157159, 157161,
    ];

    #[test]
    #[ignore = "requires CUTEAFD_LING_VISION_SNAPSHOT, no GPU"]
    fn ling_clip_expansion_matches_official_processor() -> Result<()> {
        let root = std::path::PathBuf::from(std::env::var("CUTEAFD_LING_VISION_SNAPSHOT")?);
        let (processor, _) =
            StillProcessor::load(&root, root.file_name().unwrap().to_str().unwrap(), 120, 64)?;
        let tokenizer = cuteafd_loader_io::cached_tokenizer(&root)?;
        let clip = "<|video_start|><|video_pad|><|video_end|>";
        let template = tokenizer.encode_ids(clip)?;
        let image = fixture_image(&processor)?;
        let rgb = image.rgb8.repeat(4);
        let sampling = VideoSampling::new(45, 30.)?;
        assert_eq!(sampling.indices(), [0, 22, 44]);
        assert!(sampling.clip(&rgb, [64, 96]).is_err()); // already padded
        let sampled = sampling.clip(&rgb[..3 * image.rgb8.len()], [64, 96])?;
        assert_eq!(sampled.timestamps, [0., 0.5, 1.]);
        let encoded = processor.encode_video_with(&template, sampled, 30, |shape, _| {
            assert_eq!(shape, [3, 4, 6]);
            Ok(())
        })?;
        // Python formats the first pair's midpoint 0.25 to one decimal
        // with ties to even. The final singleton repeats at 1.0 seconds.
        let mut expected = VIDEO_ORACLE;
        expected[4] = tokenizer.encode_ids("2")?[0];
        expected[16] = tokenizer.encode_ids("1")?[0];
        assert_eq!(encoded.tokens, expected);
        assert_eq!(encoded.positions.rows(30, 1)?, [24; 3]);
        let clip_input = DecodedClip {
            rgb: &rgb,
            frames_hw: [4, 64, 96],
            timestamps: &[0., 1., 1.5, 2.5],
        };
        for bad in [
            DecodedClip {
                rgb: &rgb[..3 * image.rgb8.len()],
                ..clip_input
            },
            DecodedClip {
                timestamps: &[0., 1., 2.],
                ..clip_input
            },
            DecodedClip {
                frames_hw: [4, 48, 128],
                ..clip_input
            },
            DecodedClip {
                frames_hw: [4, 64, usize::MAX - 15],
                ..clip_input
            },
        ] {
            assert!(
                processor
                    .encode_video_with(&template, bad, 30, |_, _| unreachable!())
                    .is_err()
            );
        }
        let failed = processor.encode_video_with(&template, clip_input, 30, |_, dst| {
            dst[..6 * processor.hidden].fill(1);
            anyhow::bail!("second grid failed")
        });
        assert_eq!(failed.err().unwrap().to_string(), "second grid failed");
        for times in [&[0., 1., 2.][..], &[0., 1., 1.5, 2.5]] {
            let input = DecodedClip {
                rgb: &rgb[..times.len() * image.rgb8.len()],
                frames_hw: [times.len(), 64, 96],
                timestamps: times,
            };
            let result = processor.encode_video_with(&template, input, 30, |shape, dst| {
                assert_eq!(shape, [times.len(), 4, 6]);
                assert_eq!(dst.len(), 12 * processor.hidden);
                Ok(())
            })?;
            assert_eq!(
                result
                    .grids()
                    .map(|(span, grid)| (span, grid.len()))
                    .collect::<Vec<_>>(),
                [
                    (8..14, 6 * processor.hidden),
                    (22..28, 6 * processor.hidden)
                ]
            );
            assert_eq!(result.tokens, VIDEO_ORACLE);
            assert_eq!(result.positions.rows(30, 1)?, [24; 3]);
            assert!(
                processor
                    .encode_video_with(&template, input, 29, |_, _| unreachable!())
                    .is_err()
            );
            assert!(
                processor
                    .prepare(request(vec![]), result.tokens, 64)
                    .is_err()
            );
        }
        assert!(
            processor
                .expand_video(&template, &[0., 1., 2.], [4, 4, 6], 64)
                .is_err()
        );
        let wrapped = tokenizer.encode_ids(&format!("Before{clip}After"))?;
        let (tokens, _) = processor.expand_video(&wrapped, &[0., 1., 2.], [3, 4, 6], 64)?;
        let expected = [
            tokenizer.encode_ids("Before")?,
            VIDEO_ORACLE.to_vec(),
            tokenizer.encode_ids("After")?,
        ]
        .concat();
        assert_eq!(tokens, expected);
        for bad in [
            "<|video_pad|>",
            "<|vision_start|><|video_pad|><|vision_end|>",
            &format!("{clip}{clip}"),
            &format!("{clip}<|image_pad|>"),
        ] {
            assert!(
                processor
                    .expand_video(&tokenizer.encode_ids(bad)?, &[0.], [1, 4, 6], 64)
                    .is_err()
            );
        }
        for times in [&[][..], &[f64::NAN], &[-1.], &[1., 0.]] {
            assert!(
                processor
                    .expand_video(&template, times, [times.len(), 4, 6], 64)
                    .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn ling_video_positions_match_interleaved_bailing_grids() -> Result<()> {
        let processor = fixture_processor()?;
        // inclusionAI/Ling-3.2-flash e3042e5f, _expand_video_tokens + tokenizer.json
        // + get_rope_index for [2,4,6] with pair timestamps 0.5 and 2.0 seconds.
        let tokens = VIDEO_ORACLE;
        let axes: [[i64; 30]; 3] = [
            [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 8, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 19,
                19, 19, 19, 19, 22, 23,
            ],
            [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 9, 9, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 19,
                19, 20, 20, 20, 22, 23,
            ],
            [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
                21, 19, 20, 21, 22, 23,
            ],
        ];
        let expected: Vec<_> = (0..30).flat_map(|i| axes.map(|axis| axis[i])).collect();
        for frames in [3, 4] {
            let positions = processor.video_positions(&tokens, [frames, 4, 6])?;
            assert_eq!(positions.rows(0, tokens.len())?, expected);
            assert_eq!(positions.rows(10, 15)?, expected[30..75]);
            assert_eq!(positions.rows(tokens.len(), 1)?, [24; 3]); // rope delta -6
        }
        for shape in [[0, 4, 6], [2, 4, 6], [5, 4, 6], [3, 3, 6], [3, 4, 4]] {
            assert!(processor.video_positions(&tokens, shape).is_err());
        }
        assert!(
            processor
                .prepare(request(vec![]), tokens.to_vec(), 64)
                .is_err()
        );
        let mut broken = tokens;
        broken[14] = tokens[1];
        assert!(processor.video_positions(&broken, [3, 4, 6]).is_err());
        Ok(())
    }

    fn fixture_image(processor: &StillProcessor) -> Result<PreparedImage> {
        let prep = processor.preparer();
        let rgb = RgbImage {
            width: 95,
            height: 65,
            data: (0..95 * 65 * 3).map(|i| (i % 251) as u8).collect(),
        };
        Ok(prep.config().prepare_rgb(rgb, prep.encoder())?)
    }

    fn exercise_async(processor: StillProcessor) -> Result<()> {
        let image = Arc::new(fixture_image(&processor)?);
        let SpanExpander {
            start,
            placeholder: pad,
            end,
            ..
        } = processor.markers;
        let raw = vec![start, pad, end, 42, start, pad, end, 43];
        let job = || request(vec![image.clone(), image.clone()]);
        assert!(processor.prepare(job(), raw.clone(), 17).is_err());
        assert!(processor.prepare(job(), vec![pad, pad], 18).is_err());
        let mut video = raw.clone();
        video[3] = processor.video[0];
        assert!(processor.prepare(job(), video, 18).is_err());
        let mut foreign = job();
        Arc::make_mut(&mut foreign.media[0]).encoder.0[0] ^= 1;
        assert!(processor.prepare(foreign, raw.clone(), 18).is_err());

        let (prompt, media, jobs) = processor.prepare(job(), raw, 18)?;
        assert_eq!(prompt.tokens.len(), 18);
        assert_eq!(
            media
                .spans()
                .iter()
                .map(|s| (s.start, s.len))
                .collect::<Vec<_>>(),
            [(1, 6), (10, 6)]
        );
        let waiter = MediaWaiter::new(prompt, media, jobs, 4)?;
        let mut fake = FakeEncoder::default();
        fake.delay_polls = 1;
        let mut queue = MediaAdmission::new(EmbeddingCache::new(1 << 20), fake, 1);
        queue.enqueue(waiter).map_err(|(_, e)| e)?;
        assert!(matches!(queue.poll(|_| false), MediaPoll::Pending));
        let MediaPoll::Ready(ready) = queue.poll(|_| false) else {
            anyhow::bail!("expected encoded images")
        };
        assert_eq!(ready.resume(), 1);
        assert_eq!(queue.encoder().submitted, 1);
        let (prompt, media) = ready.into_parts();
        let mut chunk = MediaChunk::default();
        media.write_chunk(5, 12, &mut chunk)?;
        assert_eq!(chunk.indices, [0, 1, 5, 6]);
        let positions = Positions::from_request(&prompt.tokens, &prompt.job, &media)?;
        assert_eq!(
            positions.rows(5, 7)?,
            [
                1, 2, 2, 1, 2, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, 7, 7, 8
            ]
        );
        assert_eq!(positions.rows(18, 2)?, [12, 12, 12, 13, 13, 13]);
        assert_eq!(
            positions.rows(0, 20)?,
            [
                positions.rows(0, 5)?,
                positions.rows(5, 7)?,
                positions.rows(12, 8)?
            ]
            .concat()
        );

        use super::super::{execution::Tables, prefix::Placement};
        let mut placed = Placement {
            slot: 2,
            pages: vec![3],
            len: 4,
            ..Default::default()
        };
        // Prefix reuse cannot stop inside an image. Unit boundaries can.
        assert!(
            placed
                .bind(positions.clone(), media.clone(), 18, 4)
                .is_err()
        );
        placed.len = 1;
        placed.bind(positions.clone(), media.clone(), 18, 1)?;
        use super::super::scatter::check_prefill;
        assert!(check_prefill(&placed, 18, false, false).is_err());
        assert!(check_prefill(&placed, 18, true, true).is_err());
        check_prefill(&placed, 18, true, false)?;
        let unit = Tables::for_unit(&placed, 4, 7)?;
        assert_eq!(unit.positions, positions.rows(5, 7)?);
        assert_eq!(unit.image.as_deref(), Some(&chunk));
        assert_eq!(unit.seqlens, [12]);
        assert_eq!(unit.mla_slots, (197..204).collect::<Vec<_>>());
        let restored = RequestMedia::new(media.spans().to_vec(), processor.hidden, 18)?;
        placed.len = 16;
        assert!(
            placed
                .bind(Positions::default(), restored.clone(), 18, 16)
                .is_err()
        );
        placed.bind(positions, restored, 18, 16)?;
        check_prefill(&placed, 18, false, false)?;
        let tail = Tables::for_unit(&placed, 0, 2)?;
        assert_eq!(tail.positions, [10, 10, 10, 11, 11, 11]);
        assert!(tail.image.is_none());
        assert_eq!(tail.seqlens, [18]);
        placed.len = 18;
        let mut text = Placement {
            slot: 0,
            pages: vec![4],
            len: 18,
            ..Default::default()
        };
        let decoded = Tables::for_verify(&[(&mut text, &[10]), (&mut placed, &[11, 12])], 8, 8)?;
        assert_eq!(decoded.positions, [18, 18, 18, 12, 12, 12, 13, 13, 13]);
        assert_eq!(decoded.seqlens, [19, 19, 20]);
        assert_eq!(decoded.mla_slots, [274, 210, 211]);
        let padded = decoded.padded(4)?;
        assert_eq!(&padded.positions[..9], decoded.positions.as_slice());
        assert_eq!(&padded.positions[9..], &[-1, -1, -1]);
        Ok(())
    }
}
