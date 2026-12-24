//! Muse-Glimmer video input. Keep template order, with one encoder job per
//! temporal patch and one timestamp for its first frame (processing_muse_glimmer.py).
use super::{MediaPreparer, PreparedImage, PreprocessId};
use anyhow::{ensure, Context, Result};
use cuteafd_core::media::ImagePixels;
use cuteafd_loader_io::{
    media::{DecodedPixels, ImageProcessor, RgbImage},
    LiteralSpans,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Seek, Write},
    process::{Command, ExitStatus, Stdio},
    sync::Arc,
    time::Instant,
};

pub(crate) fn strip_adapter_video(body: &mut Value) {
    for msg in body["messages"].as_array_mut().into_iter().flatten() {
        for part in msg
            .get_mut("content")
            .and_then(Value::as_array_mut)
            .into_iter()
            .flatten()
        {
            if part["type"] == "video_url" {
                *part = json!({"type":"text","text":" "});
            }
        }
    }
}

pub(crate) fn expand(
    mut prompt: String,
    mut literals: LiteralSpans,
    videos: &[String],
) -> Result<(String, LiteralSpans)> {
    if videos.is_empty() {
        return Ok((prompt, literals));
    }
    let offsets = prompt
        .match_indices("<|video|>")
        .map(|(i, token)| i..i + token.len())
        .filter(|r| {
            !literals
                .iter()
                .any(|span| span.start < r.end && r.start < span.end)
        })
        .collect::<Vec<_>>();
    ensure!(
        offsets.len() == videos.len(),
        "video markers differ from video sources"
    );
    for (range, replacement) in offsets.into_iter().zip(videos).rev() {
        for span in &mut literals {
            if span.start >= range.end {
                span.start += replacement.len() - range.len();
                span.end += replacement.len() - range.len();
            }
        }
        prompt.replace_range(range, replacement);
    }
    Ok((prompt, literals))
}

// processor_config.json at 4bc2b405 overrides the Transformers class defaults.
const FRAME_CAP: usize = 600;
const TOKEN_CAP: usize = 256;
const TARGET_FPS: f64 = 2.0;

pub(crate) fn validate_processor(snapshot: &std::path::Path) -> Result<()> {
    let document: Value =
        serde_json::from_reader(File::open(snapshot.join("processor_config.json"))?)?;
    let config = &document["video_processor"];
    ensure!(
        config["video_processor_type"] == "MuseGlimmerVideoProcessor"
            && config["fps"].as_f64() == Some(TARGET_FPS)
            && config["max_video_frame_tokens"] == TOKEN_CAP
            && config["num_frames"] == FRAME_CAP
            && config["video_compression_ratio"] == 4
            && config["do_sample_frames"] == true,
        "unsupported Muse-Glimmer video sampling configuration"
    );
    for field in [
        "patch_size",
        "merge_size",
        "temporal_patch_size",
        "resample",
        "image_mean",
        "image_std",
        "rescale_factor",
        "do_resize",
        "do_normalize",
        "do_rescale",
        "do_convert_rgb",
    ] {
        ensure!(
            !config[field].is_null() && config[field] == document["image_processor"][field],
            "Muse-Glimmer video and image processors disagree on {field}"
        );
    }
    Ok(())
}

fn sample(total: usize, fps: f64) -> Vec<usize> {
    let count = ((total as f64 * TARGET_FPS / fps) as usize)
        .min(FRAME_CAP)
        .min(total);
    let count = (count / 2 * 2).max(2).min(total);
    if count == 1 {
        return vec![0];
    }
    // torch.linspace(...).long() uses float32 and computes from the closer endpoint.
    let step = (total - 1) as f32 / (count - 1) as f32;
    (0..count)
        .map(|i| {
            if i < count / 2 {
                (step * i as f32) as usize
            } else {
                (-step).mul_add((count - 1 - i) as f32, (total - 1) as f32) as usize
            }
        })
        .collect()
}

#[derive(Debug, thiserror::Error)]
#[error("video processing unavailable: cannot run {0}")]
pub(in crate::openai) struct DecoderUnavailable(&'static str);

// GNU timeout reserves these codes for the wrapper and exec failures.
// Check them before propagating a short read from an empty decoder pipe.
fn check_launcher(status: ExitStatus, tool: &'static str) -> Result<()> {
    match status.code() {
        Some(124) => anyhow::bail!("video preparation timed out"),
        Some(125) => Err(DecoderUnavailable("timeout").into()),
        Some(126 | 127) => Err(DecoderUnavailable(tool).into()),
        _ => Ok(()),
    }
}

// Use an anonymous seekable file so MP4s with trailing moov atoms work too.
// Never pass an incoming URL to a demuxer. Only local, self-contained formats
// are enabled. Both subprocesses share the API's original wall clock deadline.
fn decoder(
    tool: &str,
    file: &File,
    deadline: Instant,
    decoded_bytes: usize,
    matroska: bool,
) -> Result<Command> {
    let left = deadline
        .checked_duration_since(Instant::now())
        .context("video preparation timed out")?;
    let mut cmd = Command::new("timeout");
    cmd.args([
        "-k",
        "1",
        &format!("{:.3}", left.as_secs_f64().max(0.001)),
        tool,
        "-v",
        "error",
        "-max_pixels",
        &(decoded_bytes / 3).to_string(),
        "-max_alloc",
        "134217728",
        "-threads",
        "1",
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm",
    ])
    .stdin(file.try_clone()?)
    .stderr(Stdio::null());
    // Pin the demuxer so EBML inputs never receive MOV-only options, and
    // MOV can never be selected without the external-reference restriction.
    if matroska {
        cmd.args(["-f", "matroska"]);
    } else {
        cmd.args(["-f", "mov", "-enable_drefs", "0", "-ignore_editlist", "0"]);
    }
    Ok(cmd)
}

fn probe(
    file: &mut File,
    deadline: Instant,
    decoded_bytes: usize,
    matroska: bool,
) -> Result<(u32, u32, usize, f64)> {
    let mut count = matroska;
    let metadata = loop {
        file.rewind()?;
        let mut cmd = decoder("ffprobe", file, deadline, decoded_bytes, matroska)?;
        if count {
            cmd.arg("-count_frames");
        }
        let out = cmd
            .args([
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,nb_frames,nb_read_frames,avg_frame_rate",
                "-of",
                "json",
                "/proc/self/fd/0",
            ])
            .output()
            .context(DecoderUnavailable("timeout"))?;
        check_launcher(out.status, "ffprobe")?;
        ensure!(out.status.success(), "cannot read MP4/WebM video");
        let metadata: Value = serde_json::from_slice(&out.stdout)?;
        // Matroska normally omits nb_frames. Also count fragmented MOVs when
        // absent, but never estimate frame indices from duration.
        if count || metadata["streams"][0].get("nb_frames").is_some() {
            break metadata;
        }
        count = true;
    };
    let stream = &metadata["streams"][0];
    let dimension = |key: &str| {
        stream[key]
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n > 0)
            .context("invalid video dimensions")
    };
    let frames = stream[if count { "nb_read_frames" } else { "nb_frames" }]
        .as_str()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|n| (1..=1_000_000).contains(n))
        .context("invalid video frame count")?;
    let fps = stream["avg_frame_rate"]
        .as_str()
        .and_then(|v| v.split_once('/'))
        .and_then(|(n, d)| Some(n.parse::<f64>().ok()? / d.parse::<f64>().ok()?))
        .filter(|fps| fps.is_finite() && *fps > 0.)
        .unwrap_or(24.);
    Ok((dimension("width")?, dimension("height")?, frames, fps))
}

impl MediaPreparer {
    pub(super) fn prepare_video(
        &self,
        url: &str,
        deadline: Instant,
        used: &mut usize,
    ) -> Result<(String, Vec<Arc<PreparedImage>>)> {
        let bytes = if url.starts_with("data:") {
            super::super::images::media_data_url_bytes(url, self.limits.encoded_bytes, "video/")?
        } else {
            self.source_bytes(url, deadline)?
        };
        let matroska = bytes.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]);
        let mut file = tempfile::tempfile()?;
        file.write_all(&bytes)?;
        drop(bytes);
        let (width, height, total, fps) =
            probe(&mut file, deadline, self.limits.decoded_bytes, matroska)?;
        let frame_bytes = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(3))
            .filter(|&n| n <= self.limits.decoded_bytes)
            .context("video frame exceeds decode budget")?;
        let indices = sample(total, fps);
        let mut config = self.config().clone();
        config.max_image_tokens = config.max_image_tokens.min(TOKEN_CAP);
        config.max_pixels = TOKEN_CAP as u64;
        let (h, w) = config.resize_shape(height, width)?;
        let extent = (w as usize * h as usize)
            .checked_mul(6 * indices.len().div_ceil(2))
            .context("video size overflow")?;
        *used = used
            .checked_add(extent)
            .filter(|&n| n <= self.limits.decoded_bytes)
            .context("video pairs exceed request decode budget")?;
        let mut hash = Sha256::new();
        hash.update(b"cuteafd-muse-glimmer-video-pair-v1");
        hash.update(config.id().0);
        let processor = PreprocessId(hash.finalize().into());
        // Sampling always includes total-1. A short stream fails read_exact,
        // and selecting every surplus frame makes an undercount fail the
        // trailing-byte check without buffering any extra frames.
        let select = indices
            .iter()
            .map(|&i| {
                if i == total - 1 {
                    format!("gte(n,{i})")
                } else {
                    format!("eq(n,{i})")
                }
            })
            .collect::<Vec<_>>()
            .join("+");
        file.rewind()?;
        let mut child = decoder(
            "ffmpeg",
            &file,
            deadline,
            self.limits.decoded_bytes,
            matroska,
        )?
        .args([
            "-nostdin",
            "-noautorotate",
            "-i",
            "/proc/self/fd/0",
            "-map",
            "0:v:0",
            "-filter_threads",
            "1",
            "-vf",
            &format!("select='{select}'"),
            "-fps_mode",
            "passthrough",
            "-threads",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .spawn()
        .context(DecoderUnavailable("timeout"))?;
        let result = (|| {
            let mut reader = child
                .stdout
                .take()
                .context("video decoder output unavailable")?;
            let mut read = || -> Result<PreparedImage> {
                ensure!(Instant::now() < deadline, "video preparation timed out");
                let mut data = vec![0; frame_bytes];
                reader
                    .read_exact(&mut data)
                    .context("missing sampled video frame")?;
                Ok(config.prepare_pixels(
                    DecodedPixels::Rgb(RgbImage {
                        width,
                        height,
                        data,
                    }),
                    self.encoder(),
                )?)
            };
            let mut pairs = Vec::new();
            let mut prompt = String::from("<|vid_start|>");
            for group in indices.chunks(2) {
                let mut first = read()?;
                let second = if group.len() == 1 {
                    first.clone()
                } else {
                    read()?
                };
                first.rgb8 = [first.rgb8.as_ref(), second.rgb8.as_ref()].concat().into();
                first.pixels = ImagePixels::full(w, 2 * h);
                first.processor = processor;
                first.key = PreparedImage::key_for_pixels(
                    self.encoder(),
                    processor,
                    first.grid,
                    &first.rgb8,
                    first.pixels,
                )?;
                if !pairs.is_empty() {
                    prompt.push_str("<|vid_frame_separator|>");
                }
                prompt.push_str(&format!("Time: {:.1}s<|video|>", group[0] as f64 / fps));
                pairs.push(Arc::new(first));
            }
            ensure!(reader.read(&mut [0])? == 0, "unexpected video frame extent");
            prompt.push_str("<|vid_end|>");
            Ok((prompt, pairs))
        })();
        // Dropping the reader closes the pipe on early errors. Let timeout
        // reap its decoder even then, so no orphan outlives the request.
        let status = child.wait().context(DecoderUnavailable("timeout"))?;
        check_launcher(status, "ffmpeg")?;
        let prepared = result?;
        ensure!(status.success(), "video decode failed or timed out");
        Ok(prepared)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::{
        build, chat::muse::MuseEncoding, media::ImageUrlFetch, ModelEncoding, ModelProfile,
    };
    use base64::{engine::general_purpose::STANDARD, Engine};
    use cuteafd_loader_io::media::{EncoderId, ImageFamily, ProcessorConfig};
    use std::path::{Path, PathBuf};

    #[test]
    fn unavailable_video_tools_are_server_errors() -> Result<()> {
        use crate::openai::Rejection;
        use axum::http::StatusCode;

        let dir = tempfile::tempdir()?;
        for tool in ["ffprobe", "ffmpeg"] {
            let path = dir.path().join(tool);
            for code in [127, 126] {
                if code == 126 {
                    File::create(&path)?;
                }
                let status = Command::new("timeout")
                    .arg("1")
                    .arg(&path)
                    .stderr(Stdio::null())
                    .status()?;
                assert_eq!(status.code(), Some(code));
                let rejection = Rejection::visual_media(check_launcher(status, tool).unwrap_err());
                assert_eq!(rejection.status, StatusCode::SERVICE_UNAVAILABLE);
                assert_eq!(
                    rejection.message,
                    format!("video processing unavailable: cannot run {tool}")
                );
            }
        }
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn video_deadline_and_bad_media_are_client_errors() {
        use crate::openai::Rejection;
        use axum::http::StatusCode;
        use std::os::unix::process::ExitStatusExt;

        let deadline = check_launcher(ExitStatus::from_raw(124 << 8), "ffmpeg").unwrap_err();
        let rejection = Rejection::visual_media(deadline);
        assert_eq!(rejection.status, StatusCode::BAD_REQUEST);
        assert_eq!(rejection.message, "video preparation timed out");
        check_launcher(ExitStatus::from_raw(1 << 8), "ffprobe").unwrap();
        let bad = Rejection::visual_media(anyhow::anyhow!("cannot read MP4/WebM video"));
        assert_eq!(bad.status, StatusCode::BAD_REQUEST);
    }

    #[test]
    fn glimmer_video_sampling_and_literal_offsets() {
        assert_eq!(sample(1, 24.), [0]);
        assert_eq!(sample(24, 24.), [0, 23]);
        assert_eq!(sample(60, 24.), [0, 19, 39, 59]);
        assert_eq!(sample(15000, 24.).len(), 600);
        let text = "<|video|> hi <|video|>";
        let marker = text.rfind('<').unwrap();
        let (rendered, spans) = expand(
            text.into(),
            vec![marker..text.len()],
            &["<|vid_start|>Time: 0.0s<|video|><|vid_end|>".into()],
        )
        .unwrap();
        assert_eq!(&rendered[spans[0].clone()], "<|video|>");
        assert_eq!(spans[0].end, rendered.len());
        assert!(expand("missing".into(), vec![], &["video".into()]).is_err());
    }

    #[test]
    fn muse_spark_cannot_enable_video() -> Result<()> {
        let preparer = MediaPreparer::new(
            ProcessorConfig::for_family(ImageFamily::Muse),
            EncoderId([1; 32]),
            ImageUrlFetch::Off,
            1,
        )?;
        let spark = ModelProfile::new(
            "spark",
            ModelEncoding::Muse(Arc::new(crate::openai::chat::muse::fixtures::encoding())),
        )
        .with_loaded_vision(Arc::new(preparer));
        let error = spark
            .with_glimmer_video(Path::new("."))
            .err()
            .expect("Muse Spark must reject video");
        assert!(error.to_string().contains("requires a loaded Muse-Glimmer"));
        Ok(())
    }

    #[test]
    #[ignore = "dev-tier: requires GLIMMER_SNAPSHOT, pinned Transformers fixtures and FFmpeg"]
    fn glimmer_video_checkpoint_mixed_media() -> Result<()> {
        let snapshot = PathBuf::from(std::env::var("GLIMMER_SNAPSHOT")?);
        let snapshot = snapshot.as_path();
        let photo = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../third_party/transformers/tests/fixtures/tests_samples/COCO/apple.jpg");
        let video = tempfile::NamedTempFile::new()?;
        let status = Command::new("ffmpeg")
            .args([
                "-y",
                "-loglevel",
                "error",
                "-loop",
                "1",
                "-framerate",
                "4",
                "-i",
            ])
            .arg(&photo)
            .args([
                "-vf",
                "scale=168:84,crop=112:84:6*n:0",
                "-frames:v",
                "8",
                "-c:v",
                "mpeg4",
                "-f",
                "mp4",
            ])
            .arg(video.path())
            .status()?;
        ensure!(status.success(), "encode COCO fixture");
        let config = ProcessorConfig::from_snapshot(snapshot, ImageFamily::Muse)?;
        let preparer = Arc::new(MediaPreparer::new(
            config,
            EncoderId([1; 32]),
            ImageUrlFetch::Off,
            1,
        )?);
        let profile = ModelProfile::new(
            "glimmer",
            ModelEncoding::Muse(Arc::new(MuseEncoding::from_snapshot(snapshot)?)),
        )
        .with_tokenizer(snapshot)?
        .with_loaded_vision(preparer.clone());
        let image = format!(
            "data:image/jpeg;base64,{}",
            STANDARD.encode(std::fs::read(photo)?)
        );
        let clip = format!(
            "data:video/mp4;base64,{}",
            STANDARD.encode(std::fs::read(video.path())?)
        );
        let body = json!({"model":"glimmer","messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":image}},
            {"type":"video_url","video_url":{"url":clip}},
            {"type":"text","text":"Describe both."}]}]});
        let rejected = build(
            &profile,
            Default::default(),
            &Default::default(),
            body.clone(),
        )
        .err()
        .expect("image-only profile must reject video");
        assert_eq!(rejected.message, "video input is not supported");
        let profile = profile.with_glimmer_video(snapshot)?;
        let built = build(&profile, Default::default(), &Default::default(), body)
            .map_err(|e| anyhow::anyhow!(e.message))?;
        assert_eq!(built.work.videos, [1]);
        let mut used = preparer.limits.decoded_bytes - 1;
        let refused = preparer
            .prepare_video(
                &built.work.media[1].url,
                Instant::now() + std::time::Duration::from_secs(10),
                &mut used,
            )
            .err()
            .expect("pairs must fit the remaining request budget");
        assert!(refused
            .to_string()
            .contains("pairs exceed request decode budget"));
        let (media, prompts) =
            preparer.prepare_visual(&built.work.media, &[], &built.work.videos)?;
        assert_eq!(media.images.len(), 3);
        assert_ne!(media.images[0].processor, media.images[1].processor);
        for pair in &media.images[1..] {
            assert_eq!(pair.grid.t, 1);
            assert_eq!(pair.pixels.canvas, [112, 168]);
            assert_eq!(pair.tokens, 12);
            assert_eq!(pair.rgb8.len(), 112 * 168 * 3);
        }
        // Decode all frames independently and compare both temporal halves with
        // the frame indices selected by the pinned processor for this clip.
        let raw = Command::new("ffmpeg")
            .args(["-v", "error", "-threads", "1", "-i"])
            .arg(video.path())
            .args([
                "-filter_threads",
                "1",
                "-threads",
                "1",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "pipe:1",
            ])
            .output()?;
        ensure!(raw.status.success(), "decode COCO fixture");
        let frames: Vec<_> = raw.stdout.chunks_exact(112 * 84 * 3).collect();
        assert_eq!(frames.len(), 8);
        assert_ne!(frames[0], frames[2]);
        assert_eq!(&*media.images[1].rgb8, [frames[0], frames[2]].concat());
        assert_eq!(&*media.images[2].rgb8, [frames[4], frames[7]].concat());
        assert_ne!(media.images[1].key, media.images[2].key);
        // Exercise both EBML formats and the MOV fallback with no frame
        // count in the initial metadata. Keep the same real COCO motion.
        for (format, codec) in [("webm", "libvpx"), ("matroska", "mpeg4"), ("mp4", "mpeg4")] {
            let mut encode = Command::new("ffmpeg");
            encode
                .args(["-v", "error", "-i"])
                .arg(video.path())
                .args(["-threads", "1", "-c:v", codec, "-f", format]);
            if format == "mp4" {
                encode.args(["-movflags", "frag_keyframe+empty_moov"]);
            }
            let encoded = encode.arg("pipe:1").output()?;
            ensure!(encoded.status.success(), "encode {format} COCO fixture");
            let url = format!(
                "data:video/{format};base64,{}",
                STANDARD.encode(encoded.stdout)
            );
            let (prompt, pairs) = preparer
                .prepare_video(
                    &url,
                    Instant::now() + std::time::Duration::from_secs(10),
                    &mut 0,
                )
                .with_context(|| format!("prepare {format}"))?;
            assert_eq!(pairs.len(), 2);
            assert_eq!(prompt, prompts[0]);
        }
        let (prompt, _) = expand(built.prompt, built.literal_spans, &prompts)?;
        assert!(prompt.contains("<|vid_start|>Time: 0.0s<|video|><|vid_frame_separator|>Time: 1.0s<|video|><|vid_end|>"), "{prompt}");
        Ok(())
    }
}
