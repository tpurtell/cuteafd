//! Default Spark exchange boundary: device ids/weights/wire to one pinned arena.
//! Callers retain ownership and choose the existing stream/event completion point.
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, CuteafdHostBuffer, NativeLibrary};
use cuteafd_transport::ExpertProtocolV2RouteEntry;
use std::ffi::c_void;

#[derive(Clone, Copy, Debug)]
pub struct RouteStaging {
    rows: usize,
    topk: usize,
    pub route_bytes: usize,
    /// Per-row `u32` cold-route bitmask bytes (`0` when unmasked, `rows * 4` when masked).
    pub mask_bytes: usize,
    /// Alignment padding (`0..15` bytes) immediately after `masks` so the masked `wire` offset
    /// (`route_meta_bytes()`) stays 16-byte aligned relative to the slot base for
    /// `cuteafd_sm_copy_regions` on every row/top-k count (`0` when unmasked).
    ///
    /// Unmasked layouts remain unpadded (8-byte aligned when `rows * topk` is odd).
    pub mask_pad_bytes: usize,
    pub wire_bytes: usize,
    pub bytes: usize,
}

impl RouteStaging {
    pub fn new(rows: usize, topk: usize, row_bytes: usize) -> Result<Self> {
        Self::new_inner(rows, topk, row_bytes, false)
    }

    /// Staging layout carrying an extra `rows * 4`-byte per-row `u32` cold-route mask
    /// buffer immediately after `(route_ids, route_weights)` and padded up to a 16-byte
    /// boundary before `wire` so `wire` stays vector-copy aligned (#1520 §5.4).
    pub fn with_masks(rows: usize, topk: usize, row_bytes: usize) -> Result<Self> {
        Self::new_inner(rows, topk, row_bytes, true)
    }

    fn new_inner(rows: usize, topk: usize, row_bytes: usize, masked: bool) -> Result<Self> {
        let size = cuteafd_core::RouteStagingSize::compute(
            rows as u64,
            topk as u64,
            row_bytes as u64,
            masked,
        )?;
        let route_bytes = usize::try_from(size.route_bytes).context("Spark staging route size overflow")?;
        let mask_bytes = usize::try_from(size.mask_bytes).context("Spark staging mask size overflow")?;
        let mask_pad_bytes = usize::try_from(size.mask_pad_bytes).context("Spark staging mask pad overflow")?;
        let wire_bytes = usize::try_from(size.wire_bytes).context("Spark staging wire size overflow")?;
        let bytes = usize::try_from(size.bytes).context("Spark staging size overflow")?;
        Ok(Self { rows, topk, route_bytes, mask_bytes, mask_pad_bytes, wire_bytes, bytes })
    }

    /// Bytes of staged routing metadata before `wire` (`2 * route_bytes + mask_bytes + mask_pad_bytes`).
    pub fn route_meta_bytes(&self) -> usize {
        2 * self.route_bytes + self.mask_bytes + self.mask_pad_bytes
    }

    /// Whether this staging layout carries per-row cold-route bitmasks.
    pub fn has_masks(&self) -> bool {
        self.mask_bytes > 0
    }

    fn regions(&self, host: CuteafdHostBuffer, sources: [CuteafdDeviceBuffer; 3])
        -> Result<[(CuteafdHostBuffer, CuteafdDeviceBuffer, usize); 3]> {
        ensure!(!self.has_masks(), "masked RouteStaging requires a mask source buffer");
        ensure!(!host.ptr.is_null() && host.bytes >= self.bytes, "Spark pinned staging is short or null");
        ensure!((host.ptr as usize).checked_add(self.bytes).is_some(), "Spark staging address overflow");
        let device = sources[0].device_id;
        let sizes = [self.route_bytes, self.route_bytes, self.wire_bytes];
        for (source, bytes) in sources.iter().zip(sizes) {
            ensure!(device >= 0 && source.device_id == device, "Spark staging sources must share a device");
            ensure!(!source.ptr.is_null() && source.bytes >= bytes, "Spark staging source is short or null");
            ensure!((source.ptr as usize).checked_add(bytes).is_some(), "Spark source address overflow");
        }
        let offsets = [0, self.route_bytes, 2 * self.route_bytes];
        Ok(std::array::from_fn(|i| (CuteafdHostBuffer {
            ptr: host.ptr.cast::<u8>().wrapping_add(offsets[i]).cast(),
            bytes: host.bytes - offsets[i],
            ..host
        }, sources[i], sizes[i])))
    }

    /// Enqueue ids, weights, then wire, without synchronizing or recording events.
    ///
    /// # Safety
    /// All handles name live allocations on the stream's current device. The
    /// pinned arena remains exclusively owned until the caller's completion
    /// point, and all storage survives queued work, including a partial failure.
    pub unsafe fn enqueue(&self, library: &NativeLibrary, host: CuteafdHostBuffer,
        sources: [CuteafdDeviceBuffer; 3], stream: *mut c_void) -> Result<()> {
        let regions = self.regions(host, sources)?;
        for (destination, source, bytes) in regions {
            // SAFETY: regions validates all extents before the first enqueue;
            // allocation liveness and stream ordering are the caller's contract.
            unsafe { library.copy_d2h_host_buffer_async(destination, source, bytes, stream)?; }
        }
        Ok(())
    }

    /// The route entries in the staging's first `2 * route_bytes` bytes.
    pub fn routes(&self, staged: &[u8]) -> Result<Vec<ExpertProtocolV2RouteEntry>> {
        ensure!(staged.len() >= 2 * self.route_bytes, "staged routes are short");
        let word = |offset: usize, i: usize| u32::from_le_bytes(staged[offset + i * 4..][..4].try_into().unwrap());
        Ok((0..self.rows * self.topk).map(|i| ExpertProtocolV2RouteEntry {
            row_index: (i / self.topk) as u32,
            expert_id: word(0, i),
            gate_weight: f32::from_bits(word(self.route_bytes, i)),
        }).collect())
    }

    /// Per-row `u32` cold-route bitmasks at `2 * route_bytes .. 2 * route_bytes + mask_bytes`,
    /// or `Ok(None)` when this layout is unmasked.
    pub fn masks(&self, staged: &[u8]) -> Result<Option<Vec<u32>>> {
        if self.mask_bytes == 0 {
            return Ok(None);
        }
        let start = 2 * self.route_bytes;
        let end = start + self.mask_bytes;
        ensure!(staged.len() >= end, "staged route masks are short");
        Ok(Some(
            (0..self.rows)
                .map(|row| u32::from_le_bytes(staged[start + row * 4..][..4].try_into().unwrap()))
                .collect(),
        ))
    }

    pub fn wire<'a>(&self, staged: &'a [u8]) -> Result<&'a [u8]> {
        ensure!(staged.len() >= self.bytes, "staged routes and wire rows are short");
        Ok(&staged[self.route_meta_bytes()..self.bytes])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step5_k32_prefill_unit_uses_wire_bytes_not_bf16() -> Result<()> {
        let rows = 2752;
        let wire = 4096 + 4096 / 32;
        let unit = RouteStaging::new(rows, 8, wire)?;
        assert_eq!(unit.bytes, 11_800_576);
        assert_eq!(3 * unit.bytes, 35_401_728);
        assert_eq!(RouteStaging::new(rows, 8, 4096 * 2)?.bytes, 22_720_512);
        assert!(unit.bytes <= 11_998_816, "registered per-slot egress arena");
        Ok(())
    }

    #[test]
    fn arena_offsets_copy_order_and_route_bits_are_preserved() -> Result<()> {
        for (hidden, topk) in [(7168, 8), (3584, 16)] {
            for rows in [1, 16] {
                for row_bytes in [hidden + hidden / 32, hidden * 2] {
                    let layout = RouteStaging::new(rows, topk, row_bytes)?;
                    let host = CuteafdHostBuffer { ptr: 0x1000usize as *mut c_void, bytes: layout.bytes + 64, flags: 7 };
                    let sources = std::array::from_fn(|i| CuteafdDeviceBuffer {
                        ptr: (0x2000usize + i * 0x1000) as *mut c_void,
                        bytes: if i < 2 { rows * topk * 4 } else { rows * row_bytes },
                        device_id: 1, flags: 0,
                    });
                    let regions = layout.regions(host, sources)?;
                    for i in 0..3 {
                        let offset = i * rows * topk * 4;
                        assert_eq!(regions[i].0.ptr as usize, host.ptr as usize + offset);
                        assert_eq!(regions[i].0.bytes, host.bytes - offset);
                        assert_eq!(regions[i].0.flags, host.flags);
                        assert_eq!(regions[i].1.ptr, sources[i].ptr);
                        assert_eq!(regions[i].2, sources[i].bytes);
                    }
                    let mut bytes = Vec::new();
                    for i in 0..rows * topk { bytes.extend_from_slice(&((i % 896) as u32).to_le_bytes()); }
                    for i in 0..rows * topk {
                        // Preserve signed zero and payload bits as well as ordinary weights.
                        bytes.extend_from_slice(&[0x80000000u32, 0x3f000000, 0x7fc00001][i % 3].to_le_bytes());
                    }
                    let wire: Vec<_> = (0..rows * row_bytes).map(|i| i as u8).collect();
                    bytes.extend_from_slice(&wire);
                    let routes = layout.routes(&bytes)?;
                    for (i, route) in routes.iter().enumerate() {
                        assert_eq!(route.row_index, (i / topk) as u32);
                        assert_eq!(route.expert_id, (i % 896) as u32);
                        assert_eq!(route.gate_weight.to_bits(), [0x80000000, 0x3f000000, 0x7fc00001][i % 3]);
                    }
                    assert_eq!(layout.wire(&bytes)?, wire);
                    // The routes need only their own prefix (an in-place wave stages no rows),
                    // and nothing shorter than it.
                    let prefix = 2 * rows * topk * 4;
                    let bits = |routes: &[ExpertProtocolV2RouteEntry]| routes.iter()
                        .map(|route| (route.row_index, route.expert_id, route.gate_weight.to_bits())).collect::<Vec<_>>();
                    assert_eq!(bits(&layout.routes(&bytes[..prefix])?), bits(&routes));
                    assert!(layout.routes(&bytes[..prefix - 1]).is_err());
                    assert!(layout.wire(&bytes[..bytes.len() - 1]).is_err());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn all_copy_extents_are_checked_before_enqueue() -> Result<()> {
        for geometry in [(0, 8, 4), (1, 0, 4), (1, 8, 0), (usize::MAX, 8, 4),
            (u32::MAX as usize, 2, 4), (1, 8, usize::MAX)] {
            assert!(RouteStaging::new(geometry.0, geometry.1, geometry.2).is_err());
        }
        let layout = RouteStaging::new(16, 16, 3696)?;
        let host = CuteafdHostBuffer { ptr: 0x1000usize as *mut c_void, bytes: layout.bytes, flags: 0 };
        let sources = std::array::from_fn(|i| CuteafdDeviceBuffer {
            ptr: (0x2000usize + i * 0x1000) as *mut c_void,
            bytes: if i < 2 { layout.route_bytes } else { layout.wire_bytes }, device_id: 0, flags: 0,
        });
        assert!(layout.regions(CuteafdHostBuffer { bytes: layout.bytes - 1, ..host }, sources).is_err());
        assert!(layout.regions(CuteafdHostBuffer { ptr: std::ptr::null_mut(), ..host }, sources).is_err());
        assert!(layout.regions(CuteafdHostBuffer { ptr: usize::MAX as *mut c_void, ..host }, sources).is_err());
        for i in 0..3 {
            for invalid in [CuteafdDeviceBuffer { bytes: sources[i].bytes - 1, ..sources[i] },
                CuteafdDeviceBuffer { ptr: std::ptr::null_mut(), ..sources[i] },
                CuteafdDeviceBuffer { device_id: 1, ..sources[i] },
                CuteafdDeviceBuffer { ptr: usize::MAX as *mut c_void, ..sources[i] }] {
                let mut bad = sources;
                bad[i] = invalid;
                assert!(layout.regions(host, bad).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn masked_route_staging_packs_masks_between_routes_and_wire() -> Result<()> {
        let rows = 4;
        let topk = 8;
        let row_bytes = 64;
        let unmasked = RouteStaging::new(rows, topk, row_bytes)?;
        let masked = RouteStaging::with_masks(rows, topk, row_bytes)?;
        assert!(!unmasked.has_masks() && unmasked.mask_bytes == 0);
        assert!(masked.has_masks() && masked.mask_bytes == rows * 4);
        assert_eq!(masked.route_meta_bytes(), 2 * masked.route_bytes + rows * 4);
        assert_eq!(masked.bytes, unmasked.bytes + rows * 4);

        let mut staged = Vec::new();
        for i in 0..(rows * topk) as u32 {
            staged.extend_from_slice(&(i % 64).to_le_bytes());
        }
        for i in 0..(rows * topk) {
            staged.extend_from_slice(&((i as f32 + 1.0) * 0.125).to_le_bytes());
        }
        let masks = [0u32, 0b1010_0101, 0xff, 0b0000_0001];
        for m in masks {
            staged.extend_from_slice(&m.to_le_bytes());
        }
        let wire: Vec<u8> = (0..rows * row_bytes).map(|i| (i * 7 % 251) as u8).collect();
        staged.extend_from_slice(&wire);

        assert_eq!(masked.masks(&staged)?, Some(masks.to_vec()));
        assert_eq!(masked.masks(&staged[..masked.route_meta_bytes()])?, Some(masks.to_vec()));
        assert!(masked.masks(&staged[..masked.route_meta_bytes() - 1]).is_err());
        assert_eq!(masked.wire(&staged)?, wire.as_slice());
        assert_eq!(unmasked.masks(&staged)?, None);
        Ok(())
    }

    #[test]
    fn masked_route_staging_keeps_wire_offset_and_stride_16_byte_aligned() -> Result<()> {
        // Production does not round `slot_bytes` to 256B: standalone slots are separate
        // `StagingArena::new(staging_bytes.max(256))` allocations (`spark_intake.rs`), while
        // registered egress allocates `EgressBuffer` slots of `compact_wire_bytes_for(...).0`
        // (16B-aligned prefix + `rows * row_bytes`). For 16B-multiple `row_bytes`, both the
        // relative `wire_off = route_meta_bytes()` and the unrounded `bytes` / `bytes.max(256)`
        // slot sizes stay 16B-aligned for `cuteafd_sm_copy_regions`.
        for row_bytes in [16usize, 32, 64, 4096] {
            for topk in [7usize, 8] {
                for rows in [1usize, 2, 3, 4, 8, 63, 64] {
                    let unmasked = RouteStaging::new(rows, topk, row_bytes)?;
                    let masked = RouteStaging::with_masks(rows, topk, row_bytes)?;
                    assert_eq!(unmasked.mask_bytes, 0);
                    assert_eq!(unmasked.mask_pad_bytes, 0);
                    assert_eq!(masked.mask_bytes, rows * 4);
                    let wire_off = masked.route_meta_bytes();
                    assert_eq!(
                        wire_off % 16,
                        0,
                        "relative wire offset must stay 16B aligned for rows={rows}, topk={topk}, row_bytes={row_bytes}"
                    );
                    assert_eq!(
                        masked.bytes % 16,
                        0,
                        "unrounded staging bytes must stay 16B aligned for rows={rows}, topk={topk}, row_bytes={row_bytes}"
                    );
                    assert_eq!(
                        masked.bytes.max(256) % 16,
                        0,
                        "standalone slot bytes (bytes.max(256)) must stay 16B aligned for rows={rows}, topk={topk}, row_bytes={row_bytes}"
                    );
                    let mask_end = 2 * masked.route_bytes + masked.mask_bytes;
                    assert_eq!(wire_off, mask_end.next_multiple_of(16));
                    assert_eq!(masked.mask_pad_bytes, wire_off - mask_end);
                    assert_eq!(masked.bytes, wire_off + masked.wire_bytes);
                    assert_eq!(masked.bytes, unmasked.bytes + masked.mask_bytes + masked.mask_pad_bytes);

                    if row_bytes == 64 {
                        let mut staged = vec![0u8; masked.bytes];
                        let masks: Vec<u32> = (0..rows).map(|r| 0x100u32 + r as u32).collect();
                        for (r, &m) in masks.iter().enumerate() {
                            let off = 2 * masked.route_bytes + r * 4;
                            staged[off..off + 4].copy_from_slice(&m.to_le_bytes());
                        }
                        let wire: Vec<u8> = (0..rows * row_bytes).map(|i| (i * 13 % 251) as u8).collect();
                        staged[wire_off..].copy_from_slice(&wire);

                        assert_eq!(masked.masks(&staged[..mask_end])?, Some(masks.clone()));
                        assert!(masked.masks(&staged[..mask_end - 1]).is_err());
                        assert_eq!(masked.wire(&staged)?, wire.as_slice());
                    }
                }
            }
        }
        // Non-16-byte-aligned wire rows (e.g. hidden=768 FP8-K32 = 792B) must be rejected fail-closed
        // when masked routes are enabled while unmasked staging stays unchanged.
        for unaligned in [8usize, 24, 40, 768 + 768 / 32] {
            assert!(RouteStaging::new(1, 8, unaligned).is_ok());
            assert!(
                RouteStaging::with_masks(1, 8, unaligned).is_err(),
                "masked staging must reject unaligned wire row_bytes={unaligned}"
            );
        }
        Ok(())
    }
}
