//! In-process `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` sidecar engine (`#1293` PR 1).
//!
//! Pure native CUDA/Rust: zero Python, Torch, or Triton in the serving path.
//! Shares the primary engine's CUDA context, HTTP listener, auth, and single
//! usage accounting while maintaining strict `EngineHealth`, console, and
//! memory-owner isolation (`sidecar/qwen3-tts/*`, `other_bytes == 0`).

pub mod config;
pub mod serve;
pub mod spark;
pub mod speaker;
pub mod splitter;
pub mod tokenizer;
pub mod weights;
