//! Width-seven ERNIE draft attention up to 16-member waves on a physical RTX.
use super::check;
use crate::{CuteafdDeviceBuffer as Buffer, NativeLibrary};
use anyhow::{ensure, Result};
use std::ffi::c_void;

pub const MEMBERS: usize = 16;
pub const WIDTH: usize = 7;
pub const SLOTS: usize = 64;
const RING: usize = 128;
const RECORD: usize = 528;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftWindow {
    slot: i32,
    first_row: u32,
    valid_rows: u32,
}
const _: [(); 12] = [(); std::mem::size_of::<DraftWindow>()];

impl DraftWindow {
    pub const MASKED: Self = Self { slot: -1, first_row: 0, valid_rows: 0 };

    /// Three native I32 words in the exact C descriptor order.
    pub fn words(self) -> [i32; 3] { [self.slot, self.first_row as i32, self.valid_rows as i32] }
    /// A ring holding committed positions [end.saturating_sub(128), end).
    pub fn committed(slot: usize, end: u64) -> Result<Self> {
        ensure!(slot < SLOTS, "ERNIE draft slot exceeds capacity");
        Ok(Self {
            slot: slot as i32,
            first_row: (end.saturating_sub(RING as u64) % RING as u64) as u32,
            valid_rows: end.min(RING as u64) as u32,
        })
    }
    /// Form one launch descriptor array from (physical slot, committed frontier) pairs.
    pub fn wave(slots: &[(usize, u64)]) -> Result<[Self; MEMBERS]> {
        ensure!((1..=MEMBERS).contains(&slots.len()), "ERNIE draft wave extent");
        let mut seen = 0u64;
        let mut wave = [Self::MASKED; MEMBERS];
        for (dst, &(slot, end)) in wave.iter_mut().zip(slots) {
            *dst = Self::committed(slot, end)?;
            let bit = 1u64 << slot;
            ensure!(seen & bit == 0, "duplicate ERNIE draft slot {slot}");
            seen |= bit;
        }
        Ok(wave)
    }
}

type Attend = unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const c_void,
    *const DraftWindow, *mut c_void, i32, i32, i32, *mut c_void) -> i32;
type Kv = unsafe extern "C" fn(*const c_void, *const c_void, *const i32, *const f32,
    *mut c_void, i32, i32, *mut c_void) -> i32;

pub struct DraftAttention<'a> {
    lib: &'a NativeLibrary,
    heads: usize,
    attend: Attend,
    kv: Kv,
}

impl NativeLibrary {
    /// Transpose complete BF16 source rows directly into the final vocabulary lookup.
    ///
    /// # Safety
    /// The source is mapped pinned or device memory, disjoint from the output.
    /// Both remain live on the output device until the given stream drains.
    pub unsafe fn ernie_markov_transpose(&self, src: *const u8, bytes: usize, dst: Buffer,
        first: usize, rows: usize, stream: *mut c_void) -> Result<()> {
        const VOCAB: usize = 201216;
        ensure!(!src.is_null() && first < 256 && rows > 0 && rows <= 256 - first
            && bytes == rows * VOCAB * 2 && dst.bytes == 256 * VOCAB * 2, "ERNIE Markov transpose extent");
        type Transpose = unsafe extern "C" fn(*const u8, *mut c_void, i32, i32, *mut c_void) -> i32;
        // SAFETY: ABI is fixed in draft_kv.cu. The caller retains the mapped source and final destination.
        let status = unsafe { self.lib.get::<Transpose>(b"cuteafd_ernie55_markov_transpose")?(
            src, dst.ptr, first as i32, rows as i32, stream) };
        self.status_to_result("ERNIE Markov transpose", status)
    }

    /// Call with the destination device current, before any graph capture.
    pub fn ernie_draft_attention(&self, heads: usize) -> Result<DraftAttention<'_>> {
        ensure!(matches!(heads, 32 | 64), "ERNIE draft attention needs 32 or 64 local heads");
        // SAFETY: these are the fixed C ABIs in draft_kv.cu and cuteafd_v41_dspark_attention.h.
        unsafe {
            let init = self.lib.get::<unsafe extern "C" fn(i32) -> i32>(
                b"cuteafd_ernie55_draft_attention_initialize")?;
            let attend = *self.lib.get(b"cuteafd_ernie55_draft_attention")?;
            let kv = *self.lib.get(b"cuteafd_ernie55_draft_kv")?;
            self.status_to_result("ERNIE draft attention initialization", init(heads as i32))?;
            Ok(DraftAttention { lib: self, heads, attend, kv })
        }
    }
}

impl DraftAttention<'_> {
    /// # Safety
    /// All operands stay live on the initialized stream device through drain or graph retirement.
    /// Active positions index the supplied plain 8M cosine/sine table. Padding uses -1.
    pub unsafe fn kv(&self, projection: Buffer, weight: Buffer, positions: Buffer, phase: Buffer,
        out: Buffer, rows: usize, phase_rows: usize, stream: *mut c_void) -> Result<()> {
        ensure!((1..=4096).contains(&rows) && (1..=1_048_576).contains(&phase_rows),
            "ERNIE draft KV extent");
        let bytes = rows * 512 * 2;
        check(rows, out, bytes, &[(projection, bytes), (weight, 512 * 2),
            (positions, rows * 4), (phase, phase_rows * 64 * 4)])?;
        // SAFETY: extents and output disjointness are checked; caller retains device storage.
        let status = unsafe { (self.kv)(projection.ptr, weight.ptr, positions.ptr.cast(),
            phase.ptr.cast(), out.ptr, rows as i32, phase_rows as i32, stream) };
        self.lib.status_to_result("ERNIE draft KV", status)
    }

    /// # Safety
    /// Window descriptors `[0..members)` name initialized slots or MASKED, and live
    /// ring rows contain E4M3/E8M0 records. Q and `members * 7` private KV positions
    /// are normalized and rotated BF16. Buffers and the stream belong to the
    /// initialized device through drain.
    pub unsafe fn attend(&self, query: Buffer, ring: Buffer, draft: Buffer, sink: Buffer,
        windows: Buffer, out: Buffer, members: usize, slots: usize, stream: *mut c_void) -> Result<()> {
        ensure!((1..=MEMBERS).contains(&members) && (1..=SLOTS).contains(&slots),
            "ERNIE draft wave/ring extent");
        let rows = members * WIDTH;
        let q_bytes = rows * self.heads * 512 * 2;
        check(members, out, q_bytes, &[(query, q_bytes), (ring, slots * RING * RECORD),
            (draft, rows * 512 * 2), (sink, self.heads * 4),
            (windows, members * std::mem::size_of::<DraftWindow>())])?;
        // SAFETY: native launch additionally checks alignment. Caller owns access through drain.
        let status = unsafe { (self.attend)(query.ptr, ring.ptr, draft.ptr, sink.ptr,
            windows.ptr.cast(), out.ptr, members as i32, slots as i32, self.heads as i32, stream) };
        self.lib.status_to_result("ERNIE draft attention", status)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ernie_draft_windows_wrap_in_absolute_order_and_mask_wave_tails() -> Result<()> {
        for end in [0, 1, 127, 128, 129, 255, 256, 257, u32::MAX as u64 + 129, u64::MAX] {
            let w = DraftWindow::committed(63, end)?;
            let expected = end.saturating_sub(128)..end;
            let actual = (0..w.valid_rows).map(|i| (w.first_row + i) % 128);
            assert!(actual.eq(expected.map(|p| (p % 128) as u32)));
        }
        assert!(DraftWindow::committed(64, 1).is_err());
        assert!(DraftWindow::wave(&[]).is_err());
        assert!(DraftWindow::wave(&[(0, 0); MEMBERS + 1]).is_err());
        assert!(DraftWindow::wave(&[(0, 0), (0, 5)]).is_err());
        for requests in [1usize, 8, 16, 17, 32, 33, 64] {
            let slots = (0..requests).map(|slot| (slot, 129)).collect::<Vec<_>>();
            let waves = slots.chunks(MEMBERS).map(DraftWindow::wave).collect::<Result<Vec<_>>>()?;
            let active = waves.iter().flatten().filter(|w| w.slot >= 0);
            assert!(active.map(|w| w.slot as usize).eq(0..requests));
            assert_eq!(waves.len(), requests.div_ceil(MEMBERS));
            if requests <= 16 {
                assert_eq!(waves.len(), 1);
            }
        }
        Ok(())
    }
}
