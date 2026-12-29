//! Shared `M2CP` v1 binary/JSON IPC client connecting `magi2-serve` to the isolated
//! `magi2-companion` worker (Spark 0/1 residency over TCP or UNIX domain socket).

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::os::unix::net::UnixStream;
use std::path::Path;

pub const M2CP_MAGIC: [u8; 4] = *b"M2CP";
pub const M2CP_VERSION: u16 = 1;
pub const M2CP_HEADER_BYTES: usize = 20;
pub const M2CP_MAX_JSON_BYTES: u32 = 16 * 1024 * 1024;

pub const KIND_PING: u16 = 1;
pub const KIND_ENCODE: u16 = 2;
pub const KIND_DECODE: u16 = 3;
pub const KIND_SHUTDOWN: u16 = 4;
pub const KIND_REPLY_FLAG: u16 = 0x8000;
pub const KIND_ERROR: u16 = 0xFFFF;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct M2cpEncodeRequest {
    pub prompt: String,
    pub mode: String,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub seconds: f64,
    #[serde(default)]
    pub first_frame_path: Option<String>,
    #[serde(default)]
    pub ref_image_paths: Vec<String>,
    #[serde(default)]
    pub ref_video_paths: Vec<String>,
    #[serde(default)]
    pub ref_audio_paths: Vec<String>,
    #[serde(default)]
    pub source_video_path: Option<String>,
    #[serde(default)]
    pub source_audio_path: Option<String>,
    #[serde(default)]
    pub video_noise_mask_json: Option<String>,
    #[serde(default)]
    pub audio_noise_mask_json: Option<String>,
    #[serde(default)]
    pub edit_feather_px: u32,
    #[serde(default)]
    pub edit_region: Option<[u32; 4]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct M2cpEncodeResponse {
    pub text_tokens: usize,
    pub text_dim: usize,
    pub has_first_frame: bool,
    pub has_edit_video: bool,
    pub has_edit_audio: bool,
    pub video_latent_shape: [usize; 4],
    pub audio_latent_shape: [usize; 2],
    pub section_byte_lengths: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct M2cpDecodeRequest {
    pub output_mp4_path: String,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub video_latent_shape: [usize; 4],
    pub audio_latent_shape: [usize; 2],
    pub video_bytes: usize,
    pub audio_bytes: usize,
    #[serde(default)]
    pub source_video_path: Option<String>,
    #[serde(default)]
    pub source_audio_path: Option<String>,
    #[serde(default)]
    pub video_noise_mask_json: Option<String>,
    #[serde(default)]
    pub audio_noise_mask_json: Option<String>,
    #[serde(default)]
    pub edit_feather_px: u32,
    #[serde(default)]
    pub edit_region: Option<[u32; 4]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct M2cpDecodeResponse {
    pub output_mp4_path: String,
    pub decoded_frames: u32,
    pub output_frames: u32,
    pub duration_s: f64,
    pub bytes_written: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ErrorReply {
    error: String,
}

pub fn encode_m2cp_frame(kind: u16, json_bytes: &[u8], payload: &[u8]) -> Result<Vec<u8>> {
    let json_len = u32::try_from(json_bytes.len()).context("M2CP JSON exceeds u32")?;
    if json_len > M2CP_MAX_JSON_BYTES {
        bail!("M2CP JSON length {json_len} exceeds cap");
    }
    let payload_len = payload.len() as u64;
    let mut out = Vec::with_capacity(M2CP_HEADER_BYTES + json_bytes.len() + payload.len());
    out.extend_from_slice(&M2CP_MAGIC);
    out.extend_from_slice(&M2CP_VERSION.to_le_bytes());
    out.extend_from_slice(&kind.to_le_bytes());
    out.extend_from_slice(&json_len.to_le_bytes());
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(json_bytes);
    out.extend_from_slice(payload);
    Ok(out)
}

pub fn read_m2cp_frame<R: Read>(reader: &mut R) -> Result<(u16, Vec<u8>, Vec<u8>)> {
    let mut hdr = [0u8; M2CP_HEADER_BYTES];
    reader.read_exact(&mut hdr)?;
    if hdr[0..4] != M2CP_MAGIC {
        bail!("bad M2CP magic {:?}", &hdr[0..4]);
    }
    let version = u16::from_le_bytes(hdr[4..6].try_into().unwrap());
    if version != M2CP_VERSION {
        bail!("unsupported M2CP version {version}");
    }
    let kind = u16::from_le_bytes(hdr[6..8].try_into().unwrap());
    let json_len = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
    if json_len > M2CP_MAX_JSON_BYTES {
        bail!("M2CP json_len {json_len} exceeds cap");
    }
    let payload_len = u64::from_le_bytes(hdr[12..20].try_into().unwrap());
    let mut json_buf = vec![0u8; json_len as usize];
    reader.read_exact(&mut json_buf)?;
    let mut payload_buf = vec![0u8; usize::try_from(payload_len).context("payload overflow")?];
    reader.read_exact(&mut payload_buf)?;
    Ok((kind, json_buf, payload_buf))
}

enum TransportStream {
    Unix(UnixStream),
    Tcp(TcpStream),
}

impl Read for TransportStream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Unix(s) => s.read(buf),
            Self::Tcp(s) => s.read(buf),
        }
    }
}

impl Write for TransportStream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::Unix(s) => s.write(buf),
            Self::Tcp(s) => s.write(buf),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Unix(s) => s.flush(),
            Self::Tcp(s) => s.flush(),
        }
    }
}

pub struct M2cpClient {
    stream: TransportStream,
}

impl M2cpClient {
    pub fn connect(endpoint: &str) -> Result<Self> {
        if let Some(path) = endpoint.strip_prefix("unix://") {
            let s = UnixStream::connect(Path::new(path))
                .with_context(|| format!("connect M2CP unix socket {path}"))?;
            Ok(Self {
                stream: TransportStream::Unix(s),
            })
        } else if let Some(addr) = endpoint.strip_prefix("tcp://") {
            let s = TcpStream::connect(addr)
                .with_context(|| format!("connect M2CP tcp {addr}"))?;
            Ok(Self {
                stream: TransportStream::Tcp(s),
            })
        } else if endpoint.starts_with('/') {
            let s = UnixStream::connect(Path::new(endpoint))
                .with_context(|| format!("connect M2CP unix socket {endpoint}"))?;
            Ok(Self {
                stream: TransportStream::Unix(s),
            })
        } else {
            let s = TcpStream::connect(endpoint)
                .with_context(|| format!("connect M2CP tcp {endpoint}"))?;
            Ok(Self {
                stream: TransportStream::Tcp(s),
            })
        }
    }

    fn rpc<Req: Serialize, Rep: for<'de> Deserialize<'de>>(
        &mut self,
        kind: u16,
        req: &Req,
        payload: &[u8],
    ) -> Result<(Rep, Vec<u8>)> {
        let json_bytes = serde_json::to_vec(req)?;
        let frame = encode_m2cp_frame(kind, &json_bytes, payload)?;
        self.stream.write_all(&frame)?;
        self.stream.flush()?;
        let (rep_kind, rep_json, rep_payload) = read_m2cp_frame(&mut self.stream)?;
        if rep_kind == KIND_ERROR {
            let err: ErrorReply = serde_json::from_slice(&rep_json).unwrap_or(ErrorReply {
                error: String::from_utf8_lossy(&rep_json).into_owned(),
            });
            bail!("M2CP companion error: {}", err.error);
        }
        if rep_kind != (kind | KIND_REPLY_FLAG) {
            bail!("unexpected M2CP reply kind 0x{rep_kind:04x}");
        }
        let parsed: Rep = serde_json::from_slice(&rep_json)?;
        Ok((parsed, rep_payload))
    }

    pub fn ping(&mut self) -> Result<serde_json::Value> {
        let (v, _) = self.rpc(KIND_PING, &serde_json::json!({}), &[])?;
        Ok(v)
    }

    pub fn encode(&mut self, req: &M2cpEncodeRequest) -> Result<(M2cpEncodeResponse, Vec<u8>)> {
        self.rpc(KIND_ENCODE, req, &[])
    }

    pub fn decode(
        &mut self,
        req: &M2cpDecodeRequest,
        video_f32: &[f32],
        audio_f32: &[f32],
    ) -> Result<M2cpDecodeResponse> {
        let mut payload = Vec::with_capacity((video_f32.len() + audio_f32.len()) * 4);
        for &v in video_f32 {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        for &a in audio_f32 {
            payload.extend_from_slice(&a.to_le_bytes());
        }
        let (rep, _) = self.rpc(KIND_DECODE, req, &payload)?;
        Ok(rep)
    }
}

/// Decoded FP32 tensor sections returned by `M2CP KIND_ENCODE`:
/// `[text_embeds, first_frame, edit_video_clean, edit_video_mask, edit_audio_clean, edit_audio_mask]`.
#[derive(Debug, Clone, Default)]
pub struct DecodedM2cpEncodeSections {
    pub text_embeds_f32: Vec<f32>,
    pub first_frame_f32: Option<Vec<f32>>,
    pub edit_video_clean_f32: Option<Vec<f32>>,
    pub edit_video_mask_f32: Option<Vec<f32>>,
    pub edit_audio_clean_f32: Option<Vec<f32>>,
    pub edit_audio_mask_f32: Option<Vec<f32>>,
}

fn decode_f32_le(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() % 4 != 0 {
        bail!("M2CP FP32 section length {} not multiple of 4", bytes.len());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// Splits the raw binary payload returned by `M2cpClient::encode` according to
/// `rep.section_byte_lengths` into validated FP32 slices.
pub fn decode_m2cp_encode_sections(
    rep: &M2cpEncodeResponse,
    payload: &[u8],
) -> Result<DecodedM2cpEncodeSections> {
    let total: usize = rep.section_byte_lengths.iter().sum();
    if total > payload.len() {
        bail!(
            "M2CP encode payload truncated: {} B < sum(section_byte_lengths)={} B",
            payload.len(),
            total
        );
    }
    let mut cursor = 0usize;
    let mut take_opt = |idx: usize| -> Result<Option<Vec<f32>>> {
        let len = rep.section_byte_lengths.get(idx).copied().unwrap_or(0);
        if len == 0 {
            return Ok(None);
        }
        let end = cursor + len;
        let v = decode_f32_le(&payload[cursor..end])?;
        cursor = end;
        Ok(Some(v))
    };
    let text_embeds_f32 = take_opt(0)?.unwrap_or_default();
    let first_frame_f32 = take_opt(1)?;
    let edit_video_clean_f32 = take_opt(2)?;
    let edit_video_mask_f32 = take_opt(3)?;
    let edit_audio_clean_f32 = take_opt(4)?;
    let edit_audio_mask_f32 = take_opt(5)?;
    Ok(DecodedM2cpEncodeSections {
        text_embeds_f32,
        first_frame_f32,
        edit_video_clean_f32,
        edit_video_mask_f32,
        edit_audio_clean_f32,
        edit_audio_mask_f32,
    })
}
