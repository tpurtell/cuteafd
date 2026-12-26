//! Bounded, presentation-order RGB24 decoding. Sampling, resize, padding
//! and the output budget belong to the family processor.
use super::MediaLimits;
use anyhow::{ensure, Context, Result};
use cuteafd_loader_io::media::RgbImage;
use serde_json::Value;
use std::{
    fs::File,
    io::{Read, Seek, Write},
    process::{Command, ExitStatus, Stdio},
    time::Instant,
};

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
) -> Result<(u32, u32, usize, Option<f64>, i64)> {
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
                "stream=width,height,nb_frames,nb_read_frames,avg_frame_rate:stream_side_data=rotation",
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
        .filter(|fps| fps.is_finite() && *fps > 0.);
    let rotation = stream["side_data_list"].as_array()
        .and_then(|entries| entries.iter().find_map(|entry| entry["rotation"].as_i64()))
        .unwrap_or_default();
    Ok((dimension("width")?, dimension("height")?, frames, fps, rotation))
}

pub struct VideoReader {
    file: File,
    deadline: Instant,
    decoded_bytes: usize,
    matroska: bool,
    frame_bytes: usize,
    dimensions: [u32; 2],
    frames: usize,
    fps: Option<f64>,
    rotation: i64,
    autorotate: bool,
}

impl VideoReader {
    pub fn open(bytes: Vec<u8>, limits: &MediaLimits, deadline: Instant) -> Result<Self> {
        ensure!(
            bytes.len() <= limits.encoded_bytes,
            "video exceeds encoded budget"
        );
        let matroska = bytes.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]);
        let mut file = tempfile::tempfile()?;
        file.write_all(&bytes)?;
        drop(bytes);
        let (width, height, total, fps, rotation) =
            probe(&mut file, deadline, limits.decoded_bytes, matroska)?;
        let frame_bytes = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(3))
            .filter(|&n| n <= limits.decoded_bytes)
            .context("video frame exceeds decode budget")?;

        Ok(Self {
            file,
            deadline,
            decoded_bytes: limits.decoded_bytes,
            matroska,
            frame_bytes,
            dimensions: [width, height],
            frames: total,
            fps,
            rotation,
            autorotate: false,
        })
    }

    /// Apply the container display matrix before choosing a resize canvas.
    /// Quarter turns preserve the probed frame byte count.
    pub fn orient_for_display(&mut self) -> Result<()> {
        ensure!(self.rotation % 90 == 0, "unsupported video rotation");
        if !self.autorotate && self.rotation % 180 != 0 {
            self.dimensions.swap(0, 1);
        }
        self.autorotate = true;
        Ok(())
    }

    pub fn dimensions(&self) -> [u32; 2] {
        self.dimensions
    }
    pub fn frames(&self) -> usize {
        self.frames
    }
    /// Average source rate, or `None` for an unknown or invalid rate.
    /// The family chooses whether to substitute a default or reject the clip.
    pub fn fps(&self) -> Option<f64> {
        self.fps
    }

    /// Read exactly one frame per index. On any error the pipe closes and
    /// the child is reaped before control returns to the caller.
    pub fn decode<T>(
        self,
        indices: &[usize],
        consume: impl FnOnce(&mut dyn FnMut() -> Result<RgbImage>) -> Result<T>,
    ) -> Result<T> {
        let Self {
            mut file,
            deadline,
            decoded_bytes,
            matroska,
            frame_bytes,
            dimensions: [width, height],
            frames: total,
            autorotate,
            ..
        } = self;
        ensure!(
            (1..=600).contains(&indices.len())
                && indices.windows(2).all(|p| p[0] < p[1])
                && indices[indices.len() - 1] < total,
            "invalid sampled video indices"
        );
        // Always emit the declared last frame and any surplus. For a
        // first-frame-only sample drain the last frame as a length check.
        let last = total - 1;
        let sampled_last = indices.last() == Some(&last);
        let mut select = indices
            .iter()
            .take_while(|&&i| i < last)
            .map(|i| format!("eq(n,{i})"))
            .collect::<Vec<_>>();
        select.push(format!("gte(n,{last})"));
        let select = select.join("+");
        file.rewind()?;
        let mut cmd = decoder("ffmpeg", &file, deadline, decoded_bytes, matroska)?;
        if !autorotate {
            cmd.arg("-noautorotate");
        }
        let mut child = cmd.args([
                "-nostdin",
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
            let mut remaining = indices.len();
            let mut read = || -> Result<RgbImage> {
                ensure!(remaining > 0, "too many video frames requested");
                remaining -= 1;
                ensure!(Instant::now() < deadline, "video preparation timed out");
                let mut data = vec![0; frame_bytes];
                reader
                    .read_exact(&mut data)
                    .context("missing sampled video frame")?;

                Ok(RgbImage {
                    width,
                    height,
                    data,
                })
            };
            let output = consume(&mut read)?;
            ensure!(remaining == 0, "unconsumed sampled video frames");
            if !sampled_last {
                let bytes = std::io::copy(
                    &mut reader.by_ref().take(frame_bytes as u64),
                    &mut std::io::sink(),
                )?;
                ensure!(bytes == frame_bytes as u64, "missing final video frame");
            }
            ensure!(reader.read(&mut [0])? == 0, "unexpected video frame extent");
            Ok(output)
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
}
