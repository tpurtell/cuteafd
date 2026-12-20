//! Explicit Ling still-image qualification. Public startup and the LM adapter
//! remain text-only until feature injection and device admission are qualified.
use crate::shared::{probe, qwen::scheduler::Prompt, vision::TowerSpec};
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
        })
    }

    pub fn preparer(&self) -> Arc<MediaPreparer> {
        self.preparer.clone()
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
        let mut skipped = 0;
        for (span, image) in media.spans().iter().zip(&job.media) {
            let (height, width, len) = cuteafd_core::media::ImageTokenGeometry::MERGED
                .extent([image.grid.t, image.grid.h, image.grid.w])
                .context("Ling still grid")?;
            ensure!(
                span.len == len && span.key == image.key.into(),
                "Ling image order or extent mismatch"
            );
            let base = span.start - skipped;
            skipped += span.len - height.max(width);
            positions.0.push(Grid {
                key: span.key,
                start: span.start,
                end: span.checked_end().context("image end")?,
                base,
                width,
                skipped,
            });
        }
        Ok(positions)
    }
}

/// Sparse Bailing get_rope_index. A still advances the text cursor by the
/// longer merged edge. KV slots always use the uncompressed token offset.
#[derive(Clone, Default, Debug)]
pub struct Positions(Vec<Grid>);

#[derive(Clone, Debug)]
struct Grid {
    key: cuteafd_core::media::MediaKey,
    start: usize,
    end: usize,
    base: usize,
    width: usize,
    skipped: usize,
}

impl Positions {
    pub(super) fn matches(&self, media: &RequestMedia) -> bool {
        self.0.len() == media.spans().len()
            && self.0.iter().zip(media.spans()).all(|(grid, span)| {
                grid.key == span.key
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
        exercise_async(StillProcessor::bind(&fixture, prep)?)
    }

    fn exercise_async(processor: StillProcessor) -> Result<()> {
        let prep = processor.preparer();
        let rgb = RgbImage {
            width: 95,
            height: 65,
            data: (0..95 * 65 * 3).map(|i| (i % 251) as u8).collect(),
        };
        let image = Arc::new(prep.config().prepare_rgb(rgb, prep.encoder())?);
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
