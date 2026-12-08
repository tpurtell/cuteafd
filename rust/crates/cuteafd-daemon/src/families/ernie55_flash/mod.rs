//! ERNIE 5.5 Flash target components. No serve registration until the complete
//! target attention inventory and shared scheduler backend are available.
#[allow(dead_code)]
pub(crate) mod cache;
mod context;
#[allow(dead_code)]
pub(crate) mod experts;
#[allow(dead_code)]
pub(crate) mod draft;
#[allow(dead_code)]
pub(crate) mod draft_context;
#[allow(dead_code)]
pub(crate) mod deferred;
#[allow(dead_code)]
pub(crate) mod proposal;
#[allow(dead_code)]
pub(crate) mod programs;
#[allow(dead_code)]
pub(crate) mod projections;
#[allow(dead_code)]
pub(crate) mod forward;
#[allow(dead_code)]
pub(crate) mod block;
#[allow(dead_code)]
pub(crate) mod stage;
#[allow(dead_code)]
pub(crate) mod wave;
#[allow(dead_code)]
pub(crate) mod native;
#[allow(dead_code)]
pub(crate) mod graphs;
#[allow(dead_code)]
pub(crate) mod mla;
#[allow(dead_code)]
pub(crate) mod executor;
mod nan_trip;
mod attribution;
#[allow(dead_code)]
pub(crate) mod request;

// Hidden direct HTTP qualification only; no public family dispatch.
pub(crate) mod serve;
pub(crate) mod draft_qualification;

#[cfg(test)]
mod catalog_tests;

/// Explicit execution phase for selecting bitwise-invariant decode/verify kernels
/// (`*_m128` when `decode_rows > 64`) versus prefill kernels. Never infer phase
/// from row count or buffer capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StepPhase {
    Decode,
    Prefill,
}

impl StepPhase {
    #[inline]
    pub(crate) const fn from_prefill(prefill: bool) -> Self {
        if prefill {
            Self::Prefill
        } else {
            Self::Decode
        }
    }
}

/// Tracks one asynchronous H2D upload from a pinned host staging buffer via a
/// device ordering event, so the host only waits if an earlier upload is still
/// in flight when the host staging buffer is next reused.
pub(super) struct UploadFence<'a> {
    event: crate::shared::memory::device::Event<'a>,
    pending: bool,
}

impl<'a> UploadFence<'a> {
    pub(super) fn new(device: crate::shared::memory::device::Device<'a>) -> anyhow::Result<Self> {
        Ok(Self {
            event: crate::shared::memory::device::Event::new(device)?,
            pending: false,
        })
    }

    pub(super) fn wait_before_reuse(&mut self) -> anyhow::Result<()> {
        if !self.pending {
            return Ok(());
        }
        let device = self.event.device;
        device.run(|| unsafe {
            if !device.library.cuda_event_query(self.event.raw)? {
                device.library.cuda_event_synchronize(self.event.raw)?;
            }
            Ok::<_, anyhow::Error>(())
        })?;
        self.pending = false;
        Ok(())
    }

    pub(super) fn record(&mut self, stream: &crate::shared::memory::device::Stream<'_>) -> anyhow::Result<()> {
        let device = self.event.device;
        anyhow::ensure!(
            device.id == stream.device.id && std::ptr::eq(device.library, stream.device.library),
            "event producer device mismatch"
        );
        device.run(|| unsafe { device.library.cuda_event_record(self.event.raw, stream.raw) })?;
        self.pending = true;
        Ok(())
    }

    pub(super) fn clear(&mut self) {
        self.pending = false;
    }

    #[cfg(test)]
    pub(super) fn is_pending(&self) -> bool {
        self.pending
    }
}

#[cfg(test)]
mod upload_fence_tests {
    use super::UploadFence;
    use crate::shared::memory::{HostAllocation, Tag, device::{Allocation, Device, Stream}};
    use anyhow::Result;
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;

    #[test]
    fn upload_fence_synchronizes_deferred_h2d_before_reuse_and_skips_sync_when_ready() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let dst = Allocation::new(device, 64, Tag::staging("ernie55_flash/test-fence"))?;
        let mut host = HostAllocation::new(&library, 64, Tag::staging("ernie55_flash/test-fence-host"))?;
        let mut fence = UploadFence::new(device)?;

        // Deferred uploads remain in flight until event sync; WaitBeforeReuse syncs event ('SL'), not stream.drain().
        let base_s = fixture.events()?.matches('S').count();
        let base_l = fixture.events()?.matches('L').count();
        for pass in 0..3u8 {
            fence.wait_before_reuse()?;
            assert!(!fence.is_pending());
            if pass == 0 {
                assert_eq!(fixture.events()?.matches('S').count(), base_s);
            }
            let expected = vec![0x20 + pass; 64];
            host.bytes_mut().copy_from_slice(&expected);
            device.run(|| unsafe {
                library.copy_h2d_async(dst.buffer, host.bytes(), stream.raw)?;
                fence.record(&stream)
            })?;
            assert!(fence.is_pending());
        }
        fence.wait_before_reuse()?;
        assert!(!fence.is_pending());
        assert_eq!(fixture.events()?.matches('S').count(), base_s + 3);
        assert_eq!(fixture.events()?.matches('L').count(), base_l + 3,
            "pending deferred uploads must retire via event sync ('L'), never stream.drain()");
        let mut actual = vec![0u8; 64];
        library.copy_d2h_quiescent(&mut actual, dst.buffer)?;
        assert_eq!(actual, vec![0x22u8; 64]);

        // Once H2D is already complete when queried, wait_before_reuse never calls event/stream sync.
        fixture.immediate_copies(&library)?;
        let ready_s = fixture.events()?.matches('S').count();
        for pass in 0..3u8 {
            fence.wait_before_reuse()?;
            let expected = vec![0x40 + pass; 64];
            host.bytes_mut().copy_from_slice(&expected);
            device.run(|| unsafe {
                library.copy_h2d_async(dst.buffer, host.bytes(), stream.raw)?;
                fence.record(&stream)
            })?;
        }
        fence.wait_before_reuse()?;
        assert_eq!(fixture.events()?.matches('S').count(), ready_s);
        library.copy_d2h_quiescent(&mut actual, dst.buffer)?;
        assert_eq!(actual, vec![0x42u8; 64]);
        Ok(())
    }
}
