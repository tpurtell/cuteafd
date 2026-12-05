//! Shared 16-byte device step header (`native/shared/include/cuteafd_decode_step.h`)
//! uploaded once per bucketed decode/verify step before CUDA graph replay.
//!
//! `live_rows` is fixed at byte offset 0 so the header's device address doubles as
//! `const uint32_t* live_rows_ptr` for every zero-waste CUDA and b12x AOT kernel.

/// `flags` bit set on speculative verify steps (`CUTEAFD_DECODE_STEP_FLAG_SPEC`).
pub const DECODE_STEP_FLAG_SPEC: u32 = 1;

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecodeStepHeader {
    pub live_rows: u32,
    pub bucket_rows: u32,
    pub flags: u32,
    pub reserved: u32,
}

impl DecodeStepHeader {
    pub fn new(live_rows: usize, bucket_rows: usize, spec: bool) -> anyhow::Result<Self> {
        anyhow::ensure!(
            live_rows > 0 && live_rows <= bucket_rows,
            "invalid decode step header extent {live_rows}/{bucket_rows}"
        );
        Ok(Self {
            live_rows: u32::try_from(live_rows)?,
            bucket_rows: u32::try_from(bucket_rows)?,
            flags: if spec { DECODE_STEP_FLAG_SPEC } else { 0 },
            reserved: 0,
        })
    }

    pub fn as_bytes(&self) -> &[u8; 16] {
        // SAFETY: `DecodeStepHeader` is 16-byte `#[repr(C, align(16))]` POD of four `u32`s with no padding.
        unsafe { &*(self as *const Self).cast::<[u8; 16]>() }
    }
}

impl crate::NativeLibrary {
    /// Whether the loaded native library exports the zero-waste `*live_rows_ptr`
    /// decode kernel ABI (`cuteafd_router_select_live`, etc.).
    pub fn has_live_decode_abi(&self) -> bool {
        const SYMBOLS: [&[u8]; 7] = [
            b"cuteafd_router_select_live",
            b"cuteafd_cuda_embed_gather_bf16_live_async",
            b"cuteafd_add_tp2_shared_live_async",
            b"cuteafd_rtx_tp2_partial_live_async",
            b"cuteafd_peer_add_bf16_live_async",
            b"cuteafd_load_narrow_f32_bf16_live",
            b"cuteafd_bf16_f32_add_live_async",
        ];
        SYMBOLS.iter().all(|sym| {
            // SAFETY: symbol lookup only checks pointer presence without calling it.
            unsafe { self.lib.get::<*const std::ffi::c_void>(sym).is_ok() }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn decode_step_header_matches_c_abi() {
        assert_eq!(size_of::<DecodeStepHeader>(), 16);
        assert_eq!(align_of::<DecodeStepHeader>(), 16);
        assert_eq!(offset_of!(DecodeStepHeader, live_rows), 0);
        assert_eq!(offset_of!(DecodeStepHeader, bucket_rows), 4);
        assert_eq!(offset_of!(DecodeStepHeader, flags), 8);
        assert_eq!(offset_of!(DecodeStepHeader, reserved), 12);
        let h = DecodeStepHeader::new(5, 8, true).unwrap();
        assert_eq!((h.live_rows, h.bucket_rows, h.flags, h.reserved), (5, 8, DECODE_STEP_FLAG_SPEC, 0));
        assert_eq!(&h.as_bytes()[0..4], &5u32.to_le_bytes());
        assert!(DecodeStepHeader::new(0, 8, false).is_err());
        assert!(DecodeStepHeader::new(9, 8, false).is_err());
    }
}
