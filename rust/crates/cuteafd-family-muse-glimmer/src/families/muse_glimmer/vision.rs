//! Each still has one independent attention sequence. The
//! shared Muse tower returns weightless RMS-normalized BF16 replacement rows.
use crate::shared::qwen::scheduler::Prompt;
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::NativeRequest;
use cuteafd_core::{MediaKey, MediaSpan};
use cuteafd_engine::media::{EncodeJob, MediaKeys, RequestMedia};
use cuteafd_loader_placement::plan::checkpoint::CheckpointView;

const WIDTH: usize = 6656;

pub struct Binding {
    image: u32,
    start: u32,
    end: u32,
    video: u32,
    video_start: u32,
    separator: u32,
    video_end: u32,
}

impl Binding {
    pub fn from_view(view: &CheckpointView, vocabulary: usize) -> Result<Self> {
        let config = view.config()?;
        // Glimmer only records the added-token ids in tokenizer.json.
        let tokenizer: serde_json::Value =
            serde_json::from_slice(&std::fs::read(view.snapshot().join("tokenizer.json"))?)?;
        let added = tokenizer["added_tokens"]
            .as_array()
            .context("Glimmer added tokens")?;
        let marker = |name: &str| -> Result<u32> {
            let mut matching = added
                .iter()
                .filter(|t| t["content"] == name && t["special"] == true);
            let id = matching
                .next()
                .and_then(|t| t["id"].as_u64())
                .with_context(|| format!("missing Glimmer marker {name}"))?;
            ensure!(
                matching.next().is_none() && id < vocabulary as u64,
                "invalid Glimmer marker {name}"
            );
            Ok(id.try_into()?)
        };
        let result = Self {
            image: marker("<|patch|>")?,
            start: marker("<|image_start|>")?,
            end: marker("<|image_end|>")?,
            video: marker("<|video|>")?,
            video_start: marker("<|vid_start|>")?,
            separator: marker("<|vid_frame_separator|>")?,
            video_end: marker("<|vid_end|>")?,
        };
        let mut ids = [
            result.image,
            result.start,
            result.end,
            result.video,
            result.video_start,
            result.separator,
            result.video_end,
        ];
        ids.sort_unstable();
        ensure!(
            ids.windows(2).all(|pair| pair[0] != pair[1])
                && config["image_token_id"] == result.image
                && config["video_token_id"] == result.video,
            "Glimmer media markers differ from checkpoint"
        );
        Ok(result)
    }

    fn expand(
        &self,
        tokens: Vec<u32>,
        inputs: &[(usize, MediaKey)],
        context: usize,
    ) -> Result<(Vec<u32>, Vec<MediaSpan>)> {
        ensure!(tokens.len() <= context, "Glimmer prompt exceeds context");
        if inputs.is_empty() {
            return Ok((tokens, Vec::new()));
        }
        let mut output = Vec::with_capacity(tokens.len());
        let mut spans = Vec::with_capacity(inputs.len());
        let mut remaining = inputs.iter();
        for token in tokens {
            if token == self.image {
                let &(len, key) = remaining
                    .next()
                    .context("unbound Glimmer media placeholder")?;
                output.push(self.start);
                ensure!(
                    len > 0 && len <= context.saturating_sub(output.len()),
                    "Glimmer feature span exceeds context"
                );
                spans.push(MediaSpan {
                    start: output.len(),
                    len,
                    key,
                });
                output.extend(std::iter::repeat_n(token, len));
                output.push(self.end);
            } else {
                output.push(token);
            }
            ensure!(
                output.len() <= context,
                "expanded Glimmer prompt exceeds context"
            );
        }
        ensure!(
            remaining.next().is_none(),
            "missing Glimmer media placeholder"
        );
        Ok((output, spans))
    }

    pub fn coordinates(&self, tokens: &[u32], media: &RequestMedia) -> Result<()> {
        ensure!(
            tokens.len() == media.prompt_len() && media.row_bytes() == WIDTH * 2,
            "Glimmer media geometry differs"
        );
        // Check delimiters as well as row counts, including after a prefix hit.
        let mut spans = media.spans().iter();
        let mut i = 0;
        while i < tokens.len() {
            let t = tokens[i];
            if t == self.start {
                let span = spans.next().context("missing Glimmer span")?;
                let end = span.checked_end().context("Glimmer span overflow")?;
                ensure!(
                    span.start == i + 1
                        && !span.key.is_audio()
                        && end < tokens.len()
                        && tokens[i + 1..end].iter().all(|&token| token == self.image)
                        && tokens[end] == self.end,
                    "invalid Glimmer feature rows or boundaries"
                );
                i = end;
            } else {
                ensure!(
                    ![self.video, self.video_start, self.video_end, self.separator].contains(&t),
                    "Glimmer video input is not supported"
                );
                ensure!(
                    t != self.image && t != self.end,
                    "unbound Glimmer image marker"
                );
            }
            i += 1;
        }
        ensure!(spans.next().is_none(), "incomplete Glimmer media prompt");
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
        ensure!(
            job.audio.is_empty() && hidden == WIDTH,
            "invalid Glimmer media modality or width"
        );
        let mut inputs = Vec::with_capacity(job.media.len());
        let mut jobs = Vec::with_capacity(job.media.len());
        for item in &job.media {
            let grid = item.grid;
            let patches = u64::from(grid.h) * u64::from(grid.w);
            ensure!(
                grid.t == 1
                    && grid.h > 0
                    && grid.w > 0
                    && grid.h % 2 == 0
                    && grid.w % 2 == 0
                    && patches <= 4096 * 4
                    && item.tokens == (patches / 4) as usize,
                "invalid Glimmer patch grid"
            );
            ensure!(
                !item.pixels.padded() && item.pixels.canvas == [grid.w * 14, grid.h * 14],
                "invalid Glimmer frame canvas"
            );
            let encode = EncodeJob::image_with_pixels(
                item.key,
                [1, grid.h, grid.w],
                item.rgb8.clone(),
                item.pixels,
                item.tokens,
                hidden,
            );
            encode.validate()?;
            inputs.push((item.tokens, encode.key));
            jobs.push(encode);
        }
        let (tokens, spans) =
            if let Some(probe) = job.probe.as_ref().filter(|p| p.spec.prompt_ids.is_some()) {
                ensure!(
                    tokens.len() <= context && probe.spec.media.len() == job.media.len(),
                    "invalid Glimmer probe extent"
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
                (tokens, spans)
            } else {
                self.expand(tokens, &inputs, context)?
            };
        let keys = MediaKeys::new(&tokens, vocabulary.try_into()?, &spans)?;
        let media = RequestMedia::new(spans, hidden, tokens.len())?;
        self.coordinates(&tokens, &media)?;
        crate::shared::probe::image_echo(&job, media.spans())?;
        Ok((Prompt { job, tokens, keys }, media, jobs))
    }
}

#[cfg(test)]
#[path = "vision_dev_tests.rs"]
mod vision_dev_tests;

#[cfg(test)]
mod tests {
    use super::*;
    // Token ids in the official 4bc2b405 tokenizer.
    const MARKERS: Binding = Binding {
        image: 200092,
        start: 200080,
        end: 200081,
        video: 200091,
        video_start: 200082,
        separator: 200087,
        video_end: 200083,
    };

    #[test]
    fn image_rows_bind_once_at_final_offsets() -> Result<()> {
        let m = MARKERS;
        let key = cuteafd_core::ImageKey([1; 32]).into();
        let inputs = [(2, key), (2, key)];
        let source = vec![m.image, 42, m.image];
        assert!(m.expand(source.clone(), &inputs, 8).is_err());
        let (tokens, spans) = m.expand(source, &inputs, 9)?;
        assert_eq!(
            tokens,
            [m.start, m.image, m.image, m.end, 42, m.start, m.image, m.image, m.end]
        );
        assert_eq!([spans[0].start, spans[1].start], [1, 6]);
        let media = RequestMedia::new(spans, WIDTH, tokens.len())?;
        m.coordinates(&tokens, &media)?;
        let mut corrupt = tokens;
        corrupt[7] = 42;
        assert!(m.coordinates(&corrupt, &media).is_err());
        Ok(())
    }

    #[test]
    fn reject_unbound_video_and_image_tokens() -> Result<()> {
        let m = MARKERS;
        let media = RequestMedia::new(Vec::new(), WIDTH, 1)?;
        for t in [
            m.image,
            m.start,
            m.end,
            m.video,
            m.video_start,
            m.video_end,
            m.separator,
        ] {
            assert!(m.coordinates(&[t], &media).is_err());
        }
        Ok(())
    }
}
