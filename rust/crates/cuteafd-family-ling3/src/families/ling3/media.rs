pub use crate::shared::vision::ling_media::*;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::vision::EncoderService;
    use anyhow::{Context, Result, ensure};
    use cuteafd_api::openai::{NativeRequest, media::MediaPreparer};
    use cuteafd_engine::media::RequestMedia;
    use cuteafd_engine::media::{
        EmbeddingCache, FakeEncoder, MediaAdmission, MediaChunk, MediaPoll, MediaWaiter,
    };
    use cuteafd_loader_io::media::SpanExpander;
    use cuteafd_loader_io::media::{ImageProcessor, PreparedImage, RgbImage};
    use std::{path::Path, sync::Arc};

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
        assert_eq!(capped.timestamps()[31], 19.375);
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
        assert_eq!(encoded.prompt().0, expected);
        assert_eq!(encoded.prompt().1.rows(30, 1)?, [24; 3]);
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
            dst[..6 * processor.hidden()].fill(1);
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
                assert_eq!(dst.len(), 12 * processor.hidden());
                Ok(())
            })?;
            assert_eq!(
                result
                    .grids()
                    .map(|(span, grid)| (span, grid.len()))
                    .collect::<Vec<_>>(),
                [
                    (8..14, 6 * processor.hidden()),
                    (22..28, 6 * processor.hidden())
                ]
            );
            assert_eq!(result.prompt().0, VIDEO_ORACLE);
            assert_eq!(result.prompt().1.rows(30, 1)?, [24; 3]);
            assert!(
                processor
                    .encode_video_with(&template, input, 29, |_, _| unreachable!())
                    .is_err()
            );
            assert!(
                processor
                    .prepare(request(vec![]), result.prompt().0.to_vec(), 64)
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
        } = processor.markers();
        let raw = vec![start, pad, end, 42, start, pad, end, 43];
        let job = || request(vec![image.clone(), image.clone()]);
        assert!(processor.prepare(job(), raw.clone(), 17).is_err());
        assert!(processor.prepare(job(), vec![pad, pad], 18).is_err());
        let mut video = raw.clone();
        video[3] = processor.video_markers()[0];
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
        let restored = RequestMedia::new(media.spans().to_vec(), processor.hidden(), 18)?;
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
