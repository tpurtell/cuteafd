//! Translate a pinned per-layer route map once, before the native expert program.
//! Both the weight and scale indices then use the same physical slot.
use crate::{CuteafdDeviceBuffer, NativeLibrary};
use anyhow::{ensure, Result};
use std::ffi::c_void;

type MapFn = unsafe extern "C" fn(
    *const i32,
    *const i32,
    *mut i32,
    *mut u32,
    i32,
    i32,
    i32,
    i32,
    *mut c_void,
) -> i32;

/// Device views. All lengths are in bytes, except the physical slot count.
#[derive(Clone, Copy, Debug)]
pub struct SlotRoutes {
    /// Already partitioned logical IDs in [row, top-k] order. -1 masks a route.
    pub logical: CuteafdDeviceBuffer,
    /// One i32 per logical expert. The epoch owner guarantees distinct resident
    /// slots. -1 is nonresident and must not be selected by an unmasked route.
    pub map: CuteafdDeviceBuffer,
    /// Private [rows, top-k] i32 workspace. Preserves original route order.
    pub physical: CuteafdDeviceBuffer,
    /// Sticky u32. Zero on stream before first use. Reject all results from
    /// this batch if bit 0 is set at completion (invalid or missing route).
    pub error: CuteafdDeviceBuffer,
    /// Number of complete expert images addressable in each plane.
    pub slots: usize,
}

impl SlotRoutes {
    pub fn validate(&self, rows: usize, topk: usize, experts: usize) -> Result<()> {
        ensure!(
            (1..=65536).contains(&rows)
                && (1..=1024).contains(&experts)
                && (1..=16.min(experts)).contains(&topk)
                && (1..=experts).contains(&self.slots),
            "invalid indexed expert geometry rows={rows} topk={topk} experts={experts} slots={}",
            self.slots
        );
        let pairs = rows * topk;
        for (plane, count) in [
            (self.logical, pairs),
            (self.map, experts),
            (self.physical, pairs),
            (self.error, 1),
        ] {
            ensure!(
                plane.device_id >= 0
                    && plane.device_id == self.logical.device_id
                    && plane.bytes >= count * 4
                    && !plane.ptr.is_null()
                    && (plane.ptr as usize) % 4 == 0
                    && (plane.ptr as usize).checked_add(count * 4).is_some(),
                "invalid indexed expert device view for {count} words"
            );
        }
        // Native launch repeats these checks. Check the consumed spans here
        // too, before a caller begins any part of a multi-launch operation.
        let range = |view: CuteafdDeviceBuffer, words: usize| {
            let start = view.ptr as usize;
            start..start + 4 * words
        };
        let logical = range(self.logical, pairs);
        let map = range(self.map, experts);
        let physical = range(self.physical, pairs);
        let error = range(self.error, 1);
        for (a, b) in [
            (&physical, &logical),
            (&physical, &map),
            (&error, &logical),
            (&error, &map),
            (&error, &physical),
        ] {
            ensure!(
                a.end <= b.start || b.end <= a.start,
                "expert slot mapping overlaps a writable view"
            );
        }
        Ok(())
    }
}

/// Resolve at startup, before graph capture. A library without indexing is
/// still usable for ordinary resident layers.
pub struct ExpertSlotMapper<'a> {
    _library: &'a NativeLibrary,
    launch: MapFn,
}

impl<'a> ExpertSlotMapper<'a> {
    pub fn load(library: &'a NativeLibrary) -> Result<Self> {
        // SAFETY: signature matches cuteafd_router.h and the library is retained.
        let launch = unsafe { *library.lib.get::<MapFn>(b"cuteafd_expert_slots")? };
        Ok(Self {
            _library: library,
            launch,
        })
    }

    /// # Safety
    /// The stream and all device views must belong to the current device.
    /// Keep the epoch and its map pinned through the consuming launches. Keep
    /// the library, stream, and all buffers live until stream completion, even
    /// on error. Order producers and consumers on stream, including graph
    /// replays. Check the sticky error before accepting any output.
    pub unsafe fn enqueue(
        &self,
        routes: SlotRoutes,
        rows: usize,
        topk: usize,
        experts: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        routes.validate(rows, topk, experts)?;
        // SAFETY: bounded above, native code checks disjointness before launch,
        // and the caller retains all views and owns the stream.
        let status = unsafe {
            (self.launch)(
                routes.logical.ptr.cast(),
                routes.map.ptr.cast(),
                routes.physical.ptr.cast(),
                routes.error.ptr.cast(),
                rows as i32,
                topk as i32,
                experts as i32,
                routes.slots as i32,
                stream,
            )
        };
        ensure!(status == 0, "expert slot mapping launch failed ({status})");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_writes_must_be_disjoint_before_enqueue() {
        // Adjacent descriptor ranges, with unused tails extending past each view.
        let words = [0i32; 25];
        let at = |offset| CuteafdDeviceBuffer {
            ptr: words.as_ptr().wrapping_add(offset).cast_mut().cast(),
            bytes: (words.len() - offset) * 4,
            device_id: 0,
            flags: 0,
        };
        let routes = SlotRoutes {
            logical: at(0),
            map: at(8),
            physical: at(16),
            error: at(24),
            slots: 3,
        };
        let valid = |r: SlotRoutes| r.validate(2, 4, 8).is_ok();
        assert!(valid(routes));
        for offset in [7, 15] {
            assert!(!valid(SlotRoutes {
                physical: at(offset),
                ..routes
            }));
        }
        for offset in [7, 15, 23] {
            assert!(!valid(SlotRoutes {
                error: at(offset),
                ..routes
            }));
        }
    }
}
