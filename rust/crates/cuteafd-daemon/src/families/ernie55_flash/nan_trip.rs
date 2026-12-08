//! #492 WIP-only NaN tripwire, enabled by `CUTEAFD_DIAG_ERNIE_NAN_TRIP=1`.
//!
//! After every pair prefill stage (attention, FFN) and every eager step stage,
//! one read-only kernel per rank scans the unit's two residual banks for
//! Inf/NaN and records the first tripping (layer, stage, bank, slot) in a
//! sticky per-rank device word. Nothing syncs on the hot path: the word is
//! read once per prefill submission, after its publish drained both rank
//! streams. A trip is logged (target `cuteafd::nan_trip`) and fails every
//! member of that submission. Graphed decode/verify is not instrumented.
use crate::shared::memory::{Tag, device::{Allocation, Device, Stream}};
use anyhow::Result;
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;

pub(super) fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("CUTEAFD_DIAG_ERNIE_NAN_TRIP").is_ok_and(|v| matches!(v.as_str(), "1" | "on" | "true")))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stage { PrefillAttention = 1, PrefillFfn = 2, StepAttention = 3, StepFfn = 4 }

/// Residual banks every stage checks: `residual` and `residual_next`.
pub(super) const BANKS: [&str; 2] = ["residual", "residual_next"];
/// BF16 values per row of one residual bank: four mHC streams of 4096.
pub(super) const ROW_VALUES: usize = 4 * 4096;

pub(super) fn code(layer: usize, stage: Stage, bank: usize, slot: usize) -> u32 {
    0x8000_0000 | ((layer as u32 & 0xff) << 16) | ((stage as u32) << 8) | ((bank as u32 & 0xf) << 4) | (slot as u32 & 0xf)
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Trip { pub rank: usize, pub code: u32, pub index: u64 }
impl std::fmt::Display for Trip {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let stage = match (self.code >> 8) & 0xff { 1 => "prefill-attention", 2 => "prefill-ffn",
            3 => "step-attention", 4 => "step-ffn", _ => "unknown" };
        let bank = BANKS.get(((self.code >> 4) & 0xf) as usize).copied().unwrap_or("unknown");
        let row = self.index / ROW_VALUES as u64;
        let within = self.index % ROW_VALUES as u64;
        write!(f, "rank {} layer {} stage {stage} bank {bank} slot {} element {} (row-major: unit row {row}, mHC stream {}, column {})",
            self.rank, (self.code >> 16) & 0xff, self.code & 0xf, self.index, within / 4096, within % 4096)
    }
}

/// One rank's sticky word: {u32 code, u32 pad, u64 element index}.
pub(super) struct Word<'a> { word: Allocation<'a> }
impl<'a> Word<'a> {
    pub fn new(device: Device<'a>, stream: &Stream<'a>) -> Result<Self> {
        let word = Allocation::new(device, 16, Tag::workspace("ernie55_flash/nan-trip"))?;
        let this = Self { word };
        this.clear(stream)?;
        Ok(this)
    }
    fn clear(&self, stream: &Stream<'a>) -> Result<()> {
        let zeros = [0u8; 16];
        // SAFETY: `zeros` outlives the copy: the stream drains before return.
        stream.device.run(|| unsafe { stream.device.library.copy_h2d_async(self.word.buffer, &zeros, stream.raw) })?;
        stream.drain()
    }
    /// # Safety
    /// `bank` holds `values` BF16 values written by work already queued on `stream`.
    pub unsafe fn check(&self, stream: &Stream<'a>, bank: Buffer, values: usize, code: u32) -> Result<()> {
        stream.device.run(|| unsafe {
            stream.device.library.ernie_nan_trip_bf16(Buffer { bytes: values * 2, ..bank }, values, code, self.word.buffer, stream.raw)
        })
    }
    /// Read (stream-ordered) and clear the word.
    pub fn take(&self, rank: usize, stream: &Stream<'a>) -> Result<Option<Trip>> {
        let mut bytes = [0u8; 16];
        stream.copy_d2h(&mut bytes, self.word.buffer)?;
        let code = u32::from_ne_bytes(bytes[..4].try_into()?);
        if code == 0 { return Ok(None); }
        self.clear(stream)?;
        Ok(Some(Trip { rank, code, index: u64::from_ne_bytes(bytes[8..].try_into()?) }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn trip_codes_round_trip_into_the_report() {
        let trip = Trip { rank: 1, code: code(41, Stage::PrefillAttention, 1, 3), index: 2 * ROW_VALUES as u64 + 4096 + 7 };
        assert_eq!(trip.to_string(), "rank 1 layer 41 stage prefill-attention bank residual_next slot 3 element 36871 \
            (row-major: unit row 2, mHC stream 1, column 7)");
        assert_ne!(code(0, Stage::PrefillFfn, 0, 0), 0);
    }
}
