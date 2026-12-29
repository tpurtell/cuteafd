//! Binary/JSON IPC client (`M2CP` v1 framing) connecting `cuteafd-magi2` coordinator to the
//! isolated `magi2-companion` worker (Spark 0/1 residency over TCP or local UNIX domain socket).
//!
//! Wire frame layout (little-endian, matches `exp/magi2/companion/magi2_companion/protocol.py`):
//! - `0..4`:   magic `b"M2CP"`
//! - `4..6`:   `u16 version = 1`
//! - `6..8`:   `u16 msg_kind` (1=Ping, 2=Encode, 3=Decode, 4=Shutdown, 0x8000|k = Reply, 0xFFFF = Error)
//! - `8..12`:  `u32 json_len`
//! - `12..20`: `u64 payload_len`
//! - `20..20+json_len`: UTF-8 JSON header
//! - `20+json_len..`: raw binary tensor/media payload (zero base64 overhead!)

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

#[allow(dead_code)]
pub const KIND_PING: u16 = 1;
pub const KIND_ENCODE: u16 = 2;
pub const KIND_DECODE: u16 = 3;
#[allow(dead_code)]
pub const KIND_SHUTDOWN: u16 = 4;
pub const KIND_REPLY_FLAG: u16 = 0x8000;
pub const KIND_ERROR: u16 = 0xFFFF;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EncodeRequest {
    pub prompt: String,
    pub mode: String, // "t2v" | "i2v" | "r2v" | "edit"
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
pub struct EncodeResponse {
    pub text_tokens: usize,
    pub text_dim: usize,
    pub has_first_frame: bool,
    pub has_edit_video: bool,
    pub has_edit_audio: bool,
    pub video_latent_shape: [usize; 4], // [C, T, H, W]
    pub audio_latent_shape: [usize; 2], // [A, C]
    /// Byte lengths of concatenated FP32 buffers inside the binary payload:
    /// `[text_embeds_f32, first_frame_f32, edit_video_clean_f32, edit_video_mask_f32, edit_audio_clean_f32, edit_audio_mask_f32]`
    pub section_byte_lengths: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecodeRequest {
    pub output_mp4_path: String,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub video_latent_shape: [usize; 4], // [C, T, H, W]
    pub audio_latent_shape: [usize; 2], // [A, C]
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
pub struct DecodeResponse {
    pub output_mp4_path: String,
    pub decoded_frames: u32,
    pub output_frames: u32,
    pub duration_s: f64,
    pub bytes_written: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErrorReply {
    pub error: String,
}

pub fn encode_frame(kind: u16, json_bytes: &[u8], payload: &[u8]) -> Result<Vec<u8>> {
    let json_len = u32::try_from(json_bytes.len()).context("JSON metadata exceeds u32")?;
    if json_len > M2CP_MAX_JSON_BYTES {
        bail!("JSON metadata length {json_len} exceeds cap {M2CP_MAX_JSON_BYTES}");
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

pub fn read_frame<R: Read>(reader: &mut R) -> Result<(u16, Vec<u8>, Vec<u8>)> {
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

pub struct CompanionClient {
    stream: TransportStream,
}

impl CompanionClient {
    /// Connects to either `unix:///path/to/sock` (or bare path starting with `/`) or `tcp://host:port`.
    pub fn connect(endpoint: &str) -> Result<Self> {
        if let Some(path) = endpoint.strip_prefix("unix://") {
            let s = UnixStream::connect(Path::new(path))
                .with_context(|| format!("connect companion unix socket {path}"))?;
            Ok(Self {
                stream: TransportStream::Unix(s),
            })
        } else if let Some(addr) = endpoint.strip_prefix("tcp://") {
            let s = TcpStream::connect(addr)
                .with_context(|| format!("connect companion tcp {addr}"))?;
            Ok(Self {
                stream: TransportStream::Tcp(s),
            })
        } else if endpoint.starts_with('/') {
            let s = UnixStream::connect(Path::new(endpoint))
                .with_context(|| format!("connect companion unix socket {endpoint}"))?;
            Ok(Self {
                stream: TransportStream::Unix(s),
            })
        } else {
            let s = TcpStream::connect(endpoint)
                .with_context(|| format!("connect companion tcp {endpoint}"))?;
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
        let frame = encode_frame(kind, &json_bytes, payload)?;
        self.stream.write_all(&frame)?;
        self.stream.flush()?;

        let (rep_kind, rep_json, rep_payload) = read_frame(&mut self.stream)?;
        if rep_kind == KIND_ERROR {
            let err: ErrorReply = serde_json::from_slice(&rep_json)
                .unwrap_or(ErrorReply {
                    error: String::from_utf8_lossy(&rep_json).into_owned(),
                });
            bail!("magi2-companion returned error: {}", err.error);
        }
        if rep_kind != (kind | KIND_REPLY_FLAG) {
            bail!("unexpected M2CP reply kind 0x{rep_kind:04x} for request kind 0x{kind:04x}");
        }
        let parsed: Rep = serde_json::from_slice(&rep_json)?;
        Ok((parsed, rep_payload))
    }

    #[allow(dead_code)]
    pub fn ping(&mut self) -> Result<serde_json::Value> {
        let (val, _): (serde_json::Value, Vec<u8>) =
            self.rpc(KIND_PING, &serde_json::json!({}), &[])?;
        Ok(val)
    }

    pub fn encode(&mut self, req: &EncodeRequest) -> Result<(EncodeResponse, Vec<u8>)> {
        self.rpc(KIND_ENCODE, req, &[])
    }

    pub fn decode(
        &mut self,
        req: &DecodeRequest,
        video_f32: &[f32],
        audio_f32: &[f32],
    ) -> Result<DecodeResponse> {
        let mut payload = Vec::with_capacity((video_f32.len() + audio_f32.len()) * 4);
        for &v in video_f32 {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        for &a in audio_f32 {
            payload.extend_from_slice(&a.to_le_bytes());
        }
        let (rep, _): (DecodeResponse, Vec<u8>) = self.rpc(KIND_DECODE, req, &payload)?;
        Ok(rep)
    }
}

pub fn decode_f32_le_slice(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() % 4 != 0 {
        bail!("f32 payload len {} not multiple of 4", bytes.len());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn m2cp_frame_roundtrip_matches_header_contract() {
        let json = br#"{"hello":"world"}"#;
        let payload = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
        let encoded = encode_frame(KIND_ENCODE, json, &payload).unwrap();
        assert_eq!(&encoded[0..4], b"M2CP");
        let (kind, out_json, out_payload) = read_frame(&mut Cursor::new(&encoded)).unwrap();
        assert_eq!(kind, KIND_ENCODE);
        assert_eq!(out_json, json);
        assert_eq!(out_payload, payload);
    }
}
