//! Bailing image spans, temporal grids and absolute 3D positions for Ling-3.2 and Ling-3.3.
mod video;
mod serving;
pub use serving::{prepare_clip, ClipEncoder};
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
use cuteafd_loader_ling3::families::ling3::vision::LingMediaConfig;
use cuteafd_loader_placement::plan::checkpoint::header_policy::LingModel;
use std::{path::Path, sync::Arc};

pub struct StillProcessor {
    preparer: Arc<MediaPreparer>,
    markers: SpanExpander,
    hidden: usize,
    video: [u32; 3],
    policy: VideoPolicy,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoPolicy {
    Flash32,
    Flash33,
}

impl VideoPolicy {
    pub fn max_frames(self) -> usize {
        match self {
            Self::Flash32 => 32,
            Self::Flash33 => 512,
        }
    }
}

impl VideoSampling {
    pub fn new(source_frames: usize, fps: f64) -> Result<Self> {
        Self::sample(VideoPolicy::Flash32, source_frames, fps)
    }

    pub fn timestamps(&self) -> &[f64] {
        &self.timestamps
    }

    pub fn sample(policy: VideoPolicy, source_frames: usize, fps: f64) -> Result<Self> {
        ensure!(
            source_frames > 0 && fps.is_finite() && fps > 0.0,
            "invalid Ling source frame count or rate"
        );
        // v1_smart_nframes rounds the ceiling down to a pair, but truncates
        // the requested 2 fps count independently. Odd samples are legal.
        let ceiling = (source_frames.min(policy.max_frames()) / 2 * 2).max(1);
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

    pub fn hidden(&self) -> usize {
        self.hidden
    }
    pub fn markers(&self) -> SpanExpander {
        self.markers
    }
    pub fn video_markers(&self) -> [u32; 3] {
        self.video
    }

    pub fn bind(snapshot: &Path, preparer: MediaPreparer) -> Result<Self> {
        Self::bind_shared(snapshot, Arc::new(preparer))
    }

    pub fn bind_shared(snapshot: &Path, preparer: Arc<MediaPreparer>) -> Result<Self> {
        let config = cuteafd_loader_io::read_json_file(&snapshot.join("config.json"))?;
        let cfg = LingMediaConfig::from_hf(&config)?;
        // dc830a57 get_rope_index repeats each video grid by T and replaces
        // T with one iff interleaved. Each pair then has a timestamp and
        // wrappers. Never silently apply this cursor to a temporal stack.
        if cfg.model == LingModel::Flash33 {
            ensure!(
                config["text_config"]["use_interleaved_frame_timestamp"] == true,
                "Ling-3.3 requires interleaved temporal grids"
            );
        }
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
            preparer,
            markers,
            hidden: cfg.hidden,
            policy: if cfg.model == LingModel::Flash33 {
                VideoPolicy::Flash33
            } else {
                VideoPolicy::Flash32
            },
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
            (1..=self.policy.max_frames()).contains(&frames_hw[0]),
            "Ling V1 frame count outside checkpoint limits"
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

    #[cfg(feature = "test-support")]
    pub fn encode_video_with(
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
            (1..=self.policy.max_frames()).contains(&frames) && len <= config.max_image_tokens,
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
                positions.push_grid(self.policy, None, offset, end, height, width);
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
        mut job: NativeRequest,
        tokens: Vec<u32>,
        context: usize,
    ) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
        let video = self.policy == VideoPolicy::Flash33 && !job.media.is_empty()
            && job.media[0].processor == serving::pair_id(self.preparer.config());
        let mut markers = self.markers;
        if video {
            let [pad, start, end] = self.video;
            ensure!(job.probe.is_none() && job.media.len() <= self.policy.max_frames().div_ceil(2)
                && !tokens.contains(&markers.placeholder)
                && [start, end].iter().all(|id| tokens.iter().filter(|x| *x == id).count() == 1),
                "expected one Ling clip without images or probes");
            markers.placeholder = pad;
        }
        ensure!(
            job.audio.is_empty()
                && job.images.is_empty()
                && job.image_groups.is_empty()
                && (video || !tokens.iter().any(|token| self.video.contains(token))),
            "unsupported Ling media combination"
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
                    && (if video { image.processor == serving::pair_id(config) } else {
                        image.processor == normal || (image.processor == low_id && rows <= low.max_image_tokens)
                    })
                    && image.tokens == rows
                    && rows <= config.max_image_tokens
                    && image.pixels.canvas
                        == [
                            grid[2].checked_mul(config.patch).context("width")?,
                            grid[1].checked_mul(config.patch).and_then(|h| h.checked_mul(if video { 2 } else { 1 })).context("height")?
                        ],
                "Ling image does not match the loaded encoder or processor"
            );
            jobs.push(EncodeJob::image_with_pixels(
                image.key,
                if video { [2, grid[1], grid[2]] } else { grid },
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
            markers.expand(&tokens, &images, context)?
        };
        let keys = MediaKeys::new(&tokens, self.markers.vocabulary, &spans)?;
        let media = RequestMedia::new(spans, self.hidden, tokens.len())?;
        probe::image_echo(&job, media.spans())?;
        if video {
            // EncodeJob keeps pixels through any prefix reconciliation retries.
            // Once admission consumes the waiter, only grid metadata and keys
            // are needed for M-RoPE and the rest of the answer.
            for image in &mut job.media {
                Arc::make_mut(image).rgb8 = Arc::default();
            }
        }
        Ok((Prompt { job, tokens, keys }, media, jobs))
    }
}

impl StillProcessor {
    /// Select the position policy from the loaded checkpoint for stills.
    pub fn positions(
        &self,
        tokens: &[u32],
        job: &NativeRequest,
        media: &RequestMedia,
    ) -> Result<Positions> {
        Positions::from_request_for(self.policy, tokens, job, media)
    }
}

impl Positions {
    /// Ling-3.2 only. For 3.3 use StillProcessor::positions.
    /// Called at the shared scheduler's ready boundary, after the async waiter
    /// has reconciled prefix coverage. Restored spans still shift later rows.
    pub fn from_request(
        tokens: &[u32],
        job: &NativeRequest,
        media: &RequestMedia,
    ) -> Result<Positions> {
        Self::from_request_for(VideoPolicy::Flash32, tokens, job, media)
    }

    pub fn from_request_for(
        policy: VideoPolicy,
        tokens: &[u32],
        job: &NativeRequest,
        media: &RequestMedia,
    ) -> Result<Self> {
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
                policy,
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

/// Sparse Bailing get_rope_index. The 3.2 cursor advances by the longer
/// merged edge. In 3.3 each temporal grid advances it by one and H/W are
/// centered on T. KV slots always use the uncompressed token offset.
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
    center: [i64; 2],
}

impl Positions {
    fn push_grid(
        &mut self,
        policy: VideoPolicy,
        key: Option<cuteafd_core::media::MediaKey>,
        start: usize,
        end: usize,
        height: usize,
        width: usize,
    ) {
        let skipped = self.0.last().map_or(0, |grid| grid.skipped);
        let (advance, center) = match policy {
            VideoPolicy::Flash32 => (height.max(width), [0, 0]),
            VideoPolicy::Flash33 => (1, [height, width].map(|n| ((n - 1) / 2) as i64)),
        };
        self.0.push(Grid {
            center,
            key,
            start,
            end,
            base: start - skipped,
            width,
            skipped: skipped + (end - start - advance),
        });
    }

    pub fn matches(&self, media: &RequestMedia) -> bool {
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
                let t = g.base as i64;
                [
                    t,
                    t + (cell / g.width) as i64 - g.center[0],
                    t + (cell % g.width) as i64 - g.center[1],
                ]
            } else {
                let skipped = if index == 0 {
                    0
                } else {
                    self.0[index - 1].skipped
                };
                [(row - skipped) as i64; 3]
            };
            result.extend(xyz);
        }
        Ok(result)
    }
}

#[test]
fn ling33_centered_grid_and_block_zero_positions() -> Result<()> {
    let mut p = Positions::default();
    p.push_grid(VideoPolicy::Flash33, None, 1, 25, 4, 6);
    p.push_grid(VideoPolicy::Flash33, None, 29, 53, 4, 6);
    assert_eq!(p.rows(0, 2)?, [0, 0, 0, 1, 0, -1]);
    assert_eq!(p.rows(24, 2)?, [1, 3, 4, 2, 2, 2]);
    assert_eq!(p.rows(29, 1)?, [6, 5, 4]);
    assert_eq!(p.rows(53, 2)?, [7, 7, 7, 8, 8, 8]);
    // CSA compressor uses the first THW row of each physical block. A
    // chunked prefill must produce the same coordinates at block boundaries.
    let full = p.rows(0, 55)?;
    for row in (0..55).step_by(4) {
        assert_eq!(p.rows(row, 1)?, full[3 * row..3 * row + 3]);
    }
    Ok(())
}

#[test]
fn ling33_bind_requires_interleaved_target() -> Result<()> {
    use cuteafd_loader_io::media::{EncoderId, ImageFamily, ProcessorConfig};
    let fixtures: Vec<serde_json::Value> = serde_json::from_str(include_str!(
        "../../../../cuteafd-loader/tests/fixtures/launch-families.json"
    ))?;
    let mut cfg = fixtures
        .into_iter()
        .find(|f| f["name"].as_str().unwrap().starts_with("Ling-3.3-flash @"))
        .context("missing pinned Ling-3.3 config")?["config"]
        .take();
    assert!(LingMediaConfig::from_hf(&cfg)?.model == LingModel::Flash33);
    let dir = tempfile::tempdir()?;
    let bind = |cfg: &serde_json::Value| -> Result<StillProcessor> {
        std::fs::write(dir.path().join("config.json"), serde_json::to_vec(cfg)?)?;
        StillProcessor::bind(
            dir.path(),
            MediaPreparer::for_loaded_encoder(
                ProcessorConfig::for_family(ImageFamily::LingStill),
                EncoderId([7; 32]),
                4,
            )?,
        )
    };
    assert_eq!(bind(&cfg)?.policy, VideoPolicy::Flash33);
    cfg["text_config"]["use_interleaved_frame_timestamp"] = false.into();
    assert!(
        bind(&cfg)
            .err()
            .context("accepted non-interleaved clip")?
            .to_string()
            .contains("requires interleaved")
    );
    cfg["dspark_config"] = serde_json::json!({});
    assert!(LingMediaConfig::from_hf(&cfg).is_err());
    Ok(())
}
