//! Ledger-exact 64 KiB device buffer alignment primitives (#898 / #28352).
//!
//! SM120 decode kernels (`trellis_linear` and EXL3 GEMVs at 13-16 rows) show a 9-16% runtime
//! shift depending on the input activation buffer's address offset modulo 64 KiB. Raw
//! `cudaMalloc` only guarantees 256-byte alignment (and sub-1 MiB allocations share 2 MiB
//! driver slabs at arbitrary 256-byte offsets).
//!
//! Over-allocating by one 64 KiB stride (`DEVICE_ALIGN_64K_PAD = 65_536`) guarantees an
//! interior slice `[interior_ptr, interior_ptr + logical_bytes)` with `interior_ptr % 65_536 == 0`
//! strictly inside the raw allocation, regardless of the underlying allocator's base alignment
//! (CUDA 256-byte, CPU fixture `malloc` 16-byte, or page-aligned). Every allocated byte
//! (including alignment padding) is charged once to the named owner in `memory_ledger`
//! (`other_bytes == 0`), and `Drop` frees the full raw backing.

use thiserror::Error;

/// Required 64 KiB device pointer alignment for SM120 decode hot activation/workspace buffers.
pub const DEVICE_ALIGN_64K: usize = 65_536;
/// Same 64 KiB alignment constant as `u64` for planner/admission byte math.
pub const DEVICE_ALIGN_64K_U64: u64 = DEVICE_ALIGN_64K as u64;
/// Exact over-allocation padding added to every standalone 64 KiB-aligned device allocation.
///
/// Using a full 64 KiB stride guarantees `[align_up(raw_ptr, 64 KiB), +logical_bytes)` fits
/// strictly inside `[raw_ptr, +logical_bytes + 64 KiB)` for any non-null raw pointer alignment.
pub const DEVICE_ALIGN_64K_PAD: usize = DEVICE_ALIGN_64K;
/// Same over-allocation padding as `u64` for planner/admission byte math.
pub const DEVICE_ALIGN_64K_PAD_U64: u64 = DEVICE_ALIGN_64K_PAD as u64;

const _: () = assert!(DEVICE_ALIGN_64K.is_power_of_two() && DEVICE_ALIGN_64K >= 256);

/// Checked errors for 64 KiB interior device alignment arithmetic.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum AlignedDeviceError {
    #[error("64 KiB aligned device allocation requires a non-null raw pointer")]
    NullPointer,
    #[error("64 KiB aligned device allocation requires a non-zero byte length")]
    ZeroLength,
    #[error("64 KiB aligned device allocation byte arithmetic overflow")]
    Overflow,
    #[error(
        "64 KiB aligned interior [{aligned_ptr:#x}, +{logical_bytes}) (offset {offset}) exceeds raw backing [{raw_ptr:#x}, +{raw_bytes})"
    )]
    InsufficientSlack {
        raw_ptr: usize,
        raw_bytes: usize,
        aligned_ptr: usize,
        logical_bytes: usize,
        offset: usize,
    },
}

/// Verified 64 KiB-aligned interior range strictly inside a raw physical device backing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlignedDeviceInterior {
    pub raw_ptr: usize,
    pub raw_bytes: usize,
    pub interior_ptr: usize,
    pub interior_offset: usize,
    pub logical_bytes: usize,
}

fn align_up_usize(value: usize, align: usize) -> Result<usize, AlignedDeviceError> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    value
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or(AlignedDeviceError::Overflow)
}

/// Exact raw physical allocation bytes (`logical_bytes + 65_536`) charged to the owner for one
/// standalone 64 KiB-aligned device buffer.
pub fn aligned_64k_raw_bytes(logical_bytes: usize) -> Result<usize, AlignedDeviceError> {
    if logical_bytes == 0 {
        return Err(AlignedDeviceError::ZeroLength);
    }
    logical_bytes
        .checked_add(DEVICE_ALIGN_64K_PAD)
        .ok_or(AlignedDeviceError::Overflow)
}

/// Exact raw physical allocation bytes as `u64` for planner/admission calculations.
pub fn aligned_64k_raw_bytes_u64(logical_bytes: u64) -> Result<u64, AlignedDeviceError> {
    if logical_bytes == 0 {
        return Err(AlignedDeviceError::ZeroLength);
    }
    logical_bytes
        .checked_add(DEVICE_ALIGN_64K_PAD_U64)
        .ok_or(AlignedDeviceError::Overflow)
}

/// Computes the 64 KiB-aligned interior range `[interior_ptr, interior_ptr + logical_bytes)`
/// strictly contained inside `[raw_ptr, raw_ptr + raw_bytes)`.
pub fn aligned_64k_interior(
    raw_ptr: usize,
    raw_bytes: usize,
    logical_bytes: usize,
) -> Result<AlignedDeviceInterior, AlignedDeviceError> {
    if raw_ptr == 0 {
        return Err(AlignedDeviceError::NullPointer);
    }
    if logical_bytes == 0 || raw_bytes == 0 {
        return Err(AlignedDeviceError::ZeroLength);
    }
    let interior_ptr = align_up_usize(raw_ptr, DEVICE_ALIGN_64K)?;
    let interior_offset = interior_ptr - raw_ptr;
    let end_offset = interior_offset
        .checked_add(logical_bytes)
        .ok_or(AlignedDeviceError::Overflow)?;
    if end_offset > raw_bytes {
        return Err(AlignedDeviceError::InsufficientSlack {
            raw_ptr,
            raw_bytes,
            aligned_ptr: interior_ptr,
            logical_bytes,
            offset: interior_offset,
        });
    }
    interior_ptr
        .checked_add(logical_bytes)
        .ok_or(AlignedDeviceError::Overflow)?;
    Ok(AlignedDeviceInterior {
        raw_ptr,
        raw_bytes,
        interior_ptr,
        interior_offset,
        logical_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_bytes_adds_exact_64k_padding_and_checks_bounds() {
        assert_eq!(aligned_64k_raw_bytes(1).unwrap(), 1 + DEVICE_ALIGN_64K_PAD);
        assert_eq!(
            aligned_64k_raw_bytes(655_360).unwrap(),
            655_360 + DEVICE_ALIGN_64K_PAD
        );
        assert_eq!(
            aligned_64k_raw_bytes_u64(655_360).unwrap(),
            655_360 + DEVICE_ALIGN_64K_PAD_U64
        );
        assert_eq!(aligned_64k_raw_bytes(0), Err(AlignedDeviceError::ZeroLength));
        assert_eq!(
            aligned_64k_raw_bytes_u64(0),
            Err(AlignedDeviceError::ZeroLength)
        );
        assert_eq!(
            aligned_64k_raw_bytes(usize::MAX),
            Err(AlignedDeviceError::Overflow)
        );
        assert_eq!(
            aligned_64k_raw_bytes_u64(u64::MAX),
            Err(AlignedDeviceError::Overflow)
        );
    }

    #[test]
    fn interior_is_64k_aligned_for_every_raw_offset_and_rejects_short_backing() {
        let base = 0x10_0000usize;
        for logical in [1usize, 256, 10_240, 65_536, 655_360] {
            let raw_bytes = aligned_64k_raw_bytes(logical).unwrap();
            for offset in [0usize, 1, 16, 256, 4096, 32_768, 65_280, 65_535] {
                let raw_ptr = base + offset;
                let interior = aligned_64k_interior(raw_ptr, raw_bytes, logical).unwrap();
                assert_eq!(interior.interior_ptr % DEVICE_ALIGN_64K, 0);
                assert_eq!(interior.logical_bytes, logical);
                assert_eq!(interior.interior_offset, interior.interior_ptr - raw_ptr);
                assert!(interior.interior_offset < DEVICE_ALIGN_64K);
                assert!(interior.interior_ptr >= raw_ptr);
                assert!(interior.interior_ptr + logical <= raw_ptr + raw_bytes);
            }
        }
        assert_eq!(
            aligned_64k_interior(0, 65_536 + 256, 256),
            Err(AlignedDeviceError::NullPointer)
        );
        assert_eq!(
            aligned_64k_interior(base + 256, 65_536 + 256, 0),
            Err(AlignedDeviceError::ZeroLength)
        );
        assert_eq!(
            aligned_64k_interior(base + 256, 0, 256),
            Err(AlignedDeviceError::ZeroLength)
        );
        assert!(matches!(
            aligned_64k_interior(base + 256, 65_280, 256),
            Err(AlignedDeviceError::InsufficientSlack { .. })
        ));
    }
}
