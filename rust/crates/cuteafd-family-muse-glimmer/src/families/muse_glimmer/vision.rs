//! Each still or temporal pair has one independent attention sequence. The
//! shared Muse tower returns weightless RMS-normalized BF16 replacement rows.
use crate::shared::qwen::scheduler::Prompt;
use crate::shared::vision::muse_media::{self, Kind, Layout, Markers};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::NativeRequest;
use cuteafd_engine::media::{EncodeJob, RequestMedia};
use cuteafd_loader_placement::plan::checkpoint::CheckpointView;

const WIDTH: usize = 6656;

pub struct Binding {
    image_markers: Markers,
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
            image_markers: Markers {
                kind: Kind::Image,
                placeholder: marker("<|patch|>")?,
                start: marker("<|image_start|>")?,
                end: marker("<|image_end|>")?,
            },
            video: marker("<|video|>")?,
            video_start: marker("<|vid_start|>")?,
            separator: marker("<|vid_frame_separator|>")?,
            video_end: marker("<|vid_end|>")?,
        };
        let mut ids = [
            result.image_markers.placeholder,
            result.image_markers.start,
            result.image_markers.end,
            result.video,
            result.video_start,
            result.separator,
            result.video_end,
        ];
        ids.sort_unstable();
        ensure!(
            ids.windows(2).all(|pair| pair[0] != pair[1])
                && config["image_token_id"] == result.image_markers.placeholder
                && config["video_token_id"] == result.video,
            "Glimmer media markers differ from checkpoint"
        );
        Ok(result)
    }

    fn shared(&self) -> muse_media::Binding<'_> {
        muse_media::Binding {
            markers: std::slice::from_ref(&self.image_markers),
            layout: Layout::Glimmer {
                placeholder: self.video,
                start: self.video_start,
                separator: self.separator,
                end: self.video_end,
                width: WIDTH,
            },
        }
    }
    pub fn coordinates(&self, tokens: &[u32], media: &RequestMedia) -> Result<()> {
        self.shared().coordinates(tokens, media)
    }
    pub fn prepare(
        &self,
        job: NativeRequest,
        tokens: Vec<u32>,
        vocabulary: usize,
        hidden: usize,
        context: usize,
    ) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
        self.shared()
            .prepare(job, tokens, vocabulary, hidden, context)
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
        image_markers: Markers {
            kind: Kind::Image,
            placeholder: 200092,
            start: 200080,
            end: 200081,
        },
        video: 200091,
        video_start: 200082,
        separator: 200087,
        video_end: 200083,
    };

    #[test]
    fn image_rows_bind_once_at_final_offsets() -> Result<()> {
        let m = MARKERS;
        let key = cuteafd_core::ImageKey([1; 32]).into();
        let inputs = [(Kind::Image, 2, key), (Kind::Image, 2, key)];
        let source = vec![m.image_markers.placeholder, 42, m.image_markers.placeholder];
        assert!(m.shared().expand(&source, &inputs, 202048, 8).is_err());
        let (tokens, spans) = m.shared().expand(&source, &inputs, 202048, 9)?;
        assert_eq!(
            tokens,
            [
                m.image_markers.start,
                m.image_markers.placeholder,
                m.image_markers.placeholder,
                m.image_markers.end,
                42,
                m.image_markers.start,
                m.image_markers.placeholder,
                m.image_markers.placeholder,
                m.image_markers.end
            ]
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
            m.image_markers.placeholder,
            m.image_markers.start,
            m.image_markers.end,
            m.video,
            m.video_start,
            m.video_end,
            m.separator,
        ] {
            assert!(m.coordinates(&[t], &media).is_err());
        }
        Ok(())
    }

    #[test]
    fn mixed_image_and_video_preserve_group_timestamps_and_offsets() -> Result<()> {
        let m = MARKERS;
        let image = cuteafd_core::ImageKey([1; 32]).into();
        let pair = cuteafd_core::ImageKey([2; 32]).into();
        let inputs = [
            (Kind::Pair, 2, pair),
            (Kind::Pair, 2, pair),
            (Kind::Image, 1, image),
        ];
        let source = vec![
            m.video_start,
            41,
            m.video,
            m.separator,
            42,
            m.video,
            m.video_end,
            m.image_markers.placeholder,
        ];
        assert!(m.shared().expand(&source, &inputs, 202048, 11).is_err());
        assert!(m
            .shared()
            .expand(&source, &inputs[2..], 202048, 12)
            .is_err());
        let (tokens, spans) = m.shared().expand(&source, &inputs, 202048, 12)?;
        assert_eq!(
            tokens,
            [
                m.video_start,
                41,
                m.video,
                m.video,
                m.separator,
                42,
                m.video,
                m.video,
                m.video_end,
                m.image_markers.start,
                m.image_markers.placeholder,
                m.image_markers.end
            ]
        );
        assert_eq!([spans[0].start, spans[1].start, spans[2].start], [2, 6, 10]);
        let media = RequestMedia::new(spans, WIDTH, tokens.len())?;
        m.coordinates(&tokens, &media)?;
        assert!(m
            .coordinates(
                &tokens,
                &RequestMedia::new(media.spans().to_vec(), WIDTH / 2, tokens.len())?
            )
            .is_err());
        let mut corrupt = tokens;
        corrupt[4] = m.video_end;
        assert!(m.coordinates(&corrupt, &media).is_err());
        Ok(())
    }
}
