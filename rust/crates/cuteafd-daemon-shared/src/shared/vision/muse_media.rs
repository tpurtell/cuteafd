//! Muse towers share LM row binding. Temporal pairs use the image tower but
//! retain the processor's timestamps and frame boundaries.
use crate::shared::{probe::image_echo, qwen::scheduler::Prompt};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::NativeRequest;
use cuteafd_core::{
    media::{AudioTokenGeometry, ImageTokenGeometry},
    MediaKey, MediaSpan,
};
use cuteafd_engine::media::{EncodeJob, MediaKeys, RequestMedia};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Kind {
    Image,
    Audio,
    Pair,
}

#[derive(Clone, Copy, Debug)]
pub struct Markers {
    pub kind: Kind,
    pub placeholder: u32,
    pub start: u32,
    pub end: u32,
}

pub enum Layout {
    Spark {
        video: Option<u32>,
    },
    Glimmer {
        placeholder: u32,
        start: u32,
        separator: u32,
        end: u32,
        width: usize,
    },
}

pub struct Binding<'a> {
    pub markers: &'a [Markers],
    pub layout: Layout,
}

impl Binding<'_> {
    fn check_video(&self, tokens: &[u32]) -> Result<()> {
        if let Layout::Spark { video: Some(id) } = self.layout {
            ensure!(!tokens.contains(&id), "Muse video input is not supported");
        }
        Ok(())
    }

    pub fn expand(
        &self,
        tokens: &[u32],
        inputs: &[(Kind, usize, MediaKey)],
        vocabulary: usize,
        context: usize,
    ) -> Result<(Vec<u32>, Vec<MediaSpan>)> {
        ensure!(
            vocabulary > 0
                && vocabulary < 1 << 31
                && tokens.iter().all(|&id| (id as usize) < vocabulary),
            "Muse token outside vocabulary"
        );
        self.check_video(tokens)?;
        // The whole expanded length first, so a refusal reports it.
        let mut extent = tokens.len();
        for &(kind, len, _) in inputs {
            ensure!(len > 0, "Muse media has no rows");
            let markers = if self.markers.iter().any(|m| m.kind == kind) { 2 } else { 0 };
            extent = extent
                .checked_add(len - 1)
                .and_then(|n| n.checked_add(markers))
                .context("Muse media extent overflow")?;
        }
        ensure!(
            extent <= context,
            cuteafd_core::PromptTooLong::new(extent, context.saturating_sub(1),
                "expanded Muse media prompt exceeds context limit")
        );
        // Images and pairs are a single ordered queue. Audio is supplied in a
        // separate array even when it appears first in the rendered template.
        let mut images = inputs.iter().filter(|i| i.0 != Kind::Audio);
        let mut audio = inputs.iter().filter(|i| i.0 == Kind::Audio);
        let mut output = Vec::with_capacity(extent);
        let mut spans = Vec::with_capacity(inputs.len());
        for &token in tokens {
            let marker = self.markers.iter().find(|m| m.placeholder == token);
            let kind = if let Some(m) = marker {
                m.kind
            } else if matches!(self.layout, Layout::Glimmer { placeholder, .. } if token == placeholder)
            {
                Kind::Pair
            } else {
                ensure!(
                    !self
                        .markers
                        .iter()
                        .any(|m| token == m.start || token == m.end),
                    "unexpected Muse media boundary in unexpanded prompt"
                );
                output.push(token);
                continue;
            };
            let &(actual, len, key) = if kind == Kind::Audio {
                audio.next()
            } else {
                images.next()
            }
            .context("unbound Muse media placeholder")?;
            ensure!(
                actual == kind && key.is_audio() == (kind == Kind::Audio),
                "Muse media order or kind differs"
            );
            if let Some(m) = marker {
                output.push(m.start);
            }
            spans.push(MediaSpan {
                start: output.len(),
                len,
                key,
            });
            output.extend(std::iter::repeat_n(token, len));
            if let Some(m) = marker {
                output.push(m.end);
            }
        }
        ensure!(
            images.next().is_none() && audio.next().is_none(),
            "missing Muse media placeholder"
        );
        Ok((output, spans))
    }

    pub fn coordinates(&self, tokens: &[u32], media: &RequestMedia) -> Result<()> {
        ensure!(
            tokens.len() == media.prompt_len(),
            "Muse media prompt length differs"
        );
        if let Layout::Glimmer { width, .. } = self.layout {
            ensure!(
                media.row_bytes() == width * 2,
                "Glimmer media geometry differs"
            );
        }
        let mut spans = media.spans().iter();
        let mut in_video = false;
        let mut i = 0;
        while i < tokens.len() {
            let token = tokens[i];
            if let Layout::Glimmer {
                placeholder,
                start,
                separator,
                end,
                ..
            } = self.layout
            {
                if token == start {
                    ensure!(!in_video, "nested Glimmer video");
                    in_video = true;
                    i += 1;
                    continue;
                }
                if token == placeholder {
                    ensure!(in_video, "misplaced Glimmer feature group");
                    i = feature_end(tokens, i, spans.next(), placeholder, false)?;
                    ensure!(
                        tokens[i] == separator || tokens[i] == end,
                        "missing video boundary"
                    );
                    in_video = tokens[i] == separator;
                    i += 1;
                    continue;
                }
                ensure!(
                    token != separator && token != end,
                    "unbound Glimmer video boundary"
                );
            }
            // Spark probes require every feature row to be bound but can
            // contain standalone delimiters. Glimmer reserves all delimiters.
            let strict = matches!(self.layout, Layout::Glimmer { .. });
            if let Some(m) = self.markers.iter().find(|m| {
                m.start == token
                    && (strict || spans.as_slice().first().is_some_and(|s| s.start == i + 1))
            }) {
                ensure!(!in_video, "misplaced Muse feature group");
                i = feature_end(
                    tokens,
                    i + 1,
                    spans.next(),
                    m.placeholder,
                    m.kind == Kind::Audio,
                )?;
                ensure!(tokens[i] == m.end, "missing Muse media boundary");
            } else {
                ensure!(
                    !self
                        .markers
                        .iter()
                        .any(|m| token == m.placeholder || (strict && token == m.end)),
                    "unbound Muse media marker"
                );
            }
            i += 1;
        }
        ensure!(
            !in_video && spans.next().is_none(),
            "incomplete Muse media prompt"
        );
        Ok(())
    }
    pub fn prepare(
        &self,
        job: NativeRequest,
        tokens: Vec<u32>,
        vocabulary: usize,
        hidden: usize,
        context: usize,
    ) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
        if let Layout::Glimmer { width, .. } = self.layout {
            ensure!(
                job.audio.is_empty() && hidden == width,
                "invalid Glimmer media modality or width"
            );
        }
        let policy = AudioTokenGeometry::PcmPatches {
            samples_per_token: 1920,
        };
        let mut inputs = Vec::new();
        let mut jobs = Vec::new();
        for image in &job.media {
            let grid = [image.grid.t, image.grid.h, image.grid.w];
            ensure!(
                ImageTokenGeometry::MERGED
                    .extent(grid)
                    .is_some_and(|(_, _, rows)| rows == image.tokens),
                "Muse image grid/token count differs"
            );
            let kind = if matches!(self.layout, Layout::Glimmer { .. }) {
                let grid = image.grid;
                ensure!(image.tokens <= 4096, "invalid Glimmer patch grid");
                let pair = image.pixels.canvas[1] == grid.h * 28;
                ensure!(
                    !image.pixels.padded()
                        && image.pixels.canvas
                            == [grid.w * 14, grid.h * if pair { 28 } else { 14 }]
                        && (!pair || image.tokens <= 256),
                    "invalid Glimmer frame canvas"
                );
                if pair {
                    Kind::Pair
                } else {
                    Kind::Image
                }
            } else {
                Kind::Image
            };
            inputs.push((kind, image.tokens, image.key.into()));
            jobs.push(EncodeJob::image_with_pixels(
                image.key,
                grid,
                image.rgb8.clone(),
                image.pixels,
                image.tokens,
                hidden,
            ));
        }
        for clip in &job.audio {
            ensure!(
                clip.geometry.policy == policy
                    && policy.tokens(clip.pcm.len()) == Some(clip.geometry.tokens),
                "Muse audio needs canonical 24 kHz PCM with ceil(samples/1920) rows"
            );
            inputs.push((Kind::Audio, clip.geometry.tokens, clip.key.into()));
            jobs.push(EncodeJob::audio_with_geometry(
                clip.key,
                clip.pcm.clone(),
                clip.geometry.tokens,
                hidden,
                policy,
            ));
        }
        for encode in &jobs {
            encode.validate()?;
        }
        // Expanded diagnostic prompts must be validated against prepared media,
        // never expanded a second time. Mixed image/audio probes use final offsets.
        let (tokens, spans) =
            if let Some(probe) = job.probe.as_ref().filter(|p| p.spec.prompt_ids.is_some()) {
                ensure!(
                    tokens.len() <= context && tokens.iter().all(|&id| (id as usize) < vocabulary),
                    "Muse probe context/vocabulary"
                );
                self.check_video(&tokens)?;
                ensure!(
                    probe.spec.media.len() == job.media.len()
                        && probe.spec.audio.len() == job.audio.len(),
                    "Muse probe media count"
                );
                let mut spans = Vec::new();
                for (span, image) in probe.spec.media.iter().zip(&job.media) {
                    span.verify_image(image)?;
                    spans.push(MediaSpan {
                        start: span.start,
                        len: span.len,
                        key: image.key.into(),
                    });
                }
                for (span, clip) in probe.spec.audio.iter().zip(&job.audio) {
                    ensure!(
                        span.len == clip.geometry.tokens
                            && span.samples == clip.pcm.len()
                            && span.key == key_hex(clip.key.into())
                            && span.pcm_sha256 == pcm_hash(&clip.pcm),
                        "Muse audio probe identity differs"
                    );
                    spans.push(MediaSpan {
                        start: span.start,
                        len: span.len,
                        key: clip.key.into(),
                    });
                }
                if matches!(self.layout, Layout::Spark { .. }) {
                    spans.sort_by_key(|span| span.start);
                }
                (tokens, spans)
            } else {
                self.expand(&tokens, &inputs, vocabulary, context)?
            };
        let keys = MediaKeys::new(&tokens, u32::try_from(vocabulary)?, &spans)?;
        let media = RequestMedia::new(spans, hidden, tokens.len())?;
        self.coordinates(&tokens, &media)?;
        if let Some(probe) = &job.probe {
            let spans = media.spans();
            if job.audio.is_empty() {
                image_echo(&job, spans)?;
            } else {
                let images = spans
                    .iter()
                    .copied()
                    .filter(|s| !s.key.is_audio())
                    .collect::<Vec<_>>();
                image_echo(&job, &images)?;
            }
            if matches!(self.layout, Layout::Spark { .. }) {
                probe.audio(
                    spans
                        .iter()
                        .filter(|s| s.key.is_audio())
                        .zip(&job.audio)
                        .map(|(span, clip)| cuteafd_api::openai::probe::ProbeAudio {
                            start: span.start,
                            len: span.len,
                            key: key_hex(span.key),
                            samples: clip.pcm.len(),
                            pcm_sha256: pcm_hash(&clip.pcm),
                        })
                        .collect(),
                );
            }
        }
        Ok((Prompt { job, tokens, keys }, media, jobs))
    }
}

pub fn key_hex(key: MediaKey) -> String {
    key.bytes()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}
pub fn pcm_hash(pcm: &[f32]) -> String {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    for value in pcm {
        hash.update(value.to_le_bytes());
    }
    format!("{:x}", hash.finalize())
}

fn feature_end(
    tokens: &[u32],
    start: usize,
    span: Option<&MediaSpan>,
    placeholder: u32,
    audio: bool,
) -> Result<usize> {
    let span = span.context("missing Muse span")?;
    let end = span.checked_end().context("Muse span overflow")?;
    ensure!(
        span.start == start
            && span.key.is_audio() == audio
            && end < tokens.len()
            && tokens[start..end].iter().all(|&id| id == placeholder),
        "invalid Muse feature rows"
    );
    Ok(end)
}
