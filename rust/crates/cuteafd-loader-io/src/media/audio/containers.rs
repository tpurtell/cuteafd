//! Decode the first audio stream without exposing upload filenames to FFmpeg.
use super::{AudioDecodeLimits, AudioError, AudioFormat, Pcm, Result, decode_error, invalid};
use std::{
    io::{BufReader, Read, Seek, Write},
    process::{Command, Stdio},
};

pub(super) fn decode(
    encoded: &[u8],
    format: AudioFormat,
    limits: AudioDecodeLimits,
) -> Result<Pcm> {
    if encoded.is_empty() || encoded.len() > limits.encoded_bytes {
        return Err(invalid("encoded audio is empty or exceeds byte limit"));
    }
    // As in video preparation, trailing MP4 moov atoms require seekable input.
    let mut file = tempfile::tempfile().map_err(|_| AudioError::DecoderUnavailable)?;
    file.write_all(encoded)
        .map_err(|_| AudioError::DecoderUnavailable)?;
    file.rewind().map_err(|_| AudioError::DecoderUnavailable)?;
    let mut cmd = Command::new("timeout");
    cmd.args([
        "-k",
        "1",
        "30",
        "prlimit",
        "--as=1610612736",
        "--",
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-max_alloc",
        "134217728",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,ogg",
    ]);
    match format {
        AudioFormat::Mp4 => cmd.args(["-f", "mov", "-enable_drefs", "0"]),
        AudioFormat::WebM => cmd.args(["-f", "matroska"]),
        AudioFormat::Ogg => cmd.args(["-f", "ogg"]),
        _ => return Err(invalid("unsupported audio container")),
    };
    let mut child = cmd
        .args([
            "-i",
            "/proc/self/fd/0",
            "-map",
            "0:a:0",
            "-map_metadata",
            "-1",
            "-threads",
            "1",
            "-c:a",
            "pcm_f32be",
            "-f",
            "au",
            "pipe:1",
        ])
        .stdin(file)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|_| AudioError::DecoderUnavailable)?;
    // Closing the pipe on the first excess sample stops the producer. Reap
    // even on malformed output, with timeout bounding an unresponsive child.
    let pcm = read_au(BufReader::new(child.stdout.take().unwrap()), limits);
    let status = child.wait().map_err(|_| AudioError::DecoderUnavailable)?;
    if matches!(status.code(), Some(125..=127)) {
        return Err(AudioError::DecoderUnavailable);
    }
    // Early pipe closure on a PCM limit also causes a nonzero exit. Keep
    // those errors, but prefer decoder failure over a short AU read.
    match pcm {
        Ok(_) | Err(AudioError::Decode(_)) if !status.success() => {
            Err(invalid("audio container decoding failed or timed out"))
        }
        other => other,
    }
}

// FFmpeg writes streaming AU with unknown length. Retain source rate and
// channels so Pcm enforces the same pre-resampling budget as native decoders.
fn read_au(mut reader: impl Read, limits: AudioDecodeLimits) -> Result<Pcm> {
    let mut header = [0u8; 24];
    reader.read_exact(&mut header).map_err(decode_error)?;
    let word = |i: usize| u32::from_be_bytes(header[i..i + 4].try_into().unwrap());
    let offset = word(4);
    if &header[..4] != b".snd" || word(12) != 6 || !(24..=4096).contains(&offset) {
        return Err(invalid("unexpected decoder PCM header"));
    }
    let mut pcm = Pcm::new(word(16), word(20) as usize, None, limits, super::ASR_MAX_UPLOAD_SECONDS)?;
    reader
        .read_exact(&mut [0u8; 4096][..offset as usize - 24])
        .map_err(decode_error)?;
    let mut bytes = [0u8; 4];
    while reader.read(&mut bytes[..1]).map_err(decode_error)? != 0 {
        reader.read_exact(&mut bytes[1..]).map_err(decode_error)?;
        pcm.push(f32::from_be_bytes(bytes))?;
    }
    Ok(pcm)
}
