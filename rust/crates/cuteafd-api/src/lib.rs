pub mod audio_transcriptions;
pub mod shutdown;
pub mod usage_log;
pub mod console_gate;
pub mod usage;
pub mod gateway;
pub mod openai;
pub mod sidecar;
pub mod speech;
// Old module path, kept for one release (naming pass).
pub use openai as native_v41;

mod error;
mod schema;

#[cfg(test)]
mod tests;
