use crate::shared::memory::device::Allocation;
use crate::shared::prefix::cuda_copy::SnapshotOwner;
use crate::shared::prefix::remote_copy::*;
use anyhow::Result;
use cuteafd_daemon_shared::shared::prefix::remote_copy::tests::make_mock_cluster_with_retained;
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_hostcache::copy::{CopyEngine as _, DeviceRange, Stream};
use cuteafd_hostcache::pool::{HostRange, PinnedMemory as _};
use cuteafd_transport::remote_arena::{MockFault, MockRemoteArenaBackend};
use std::rc::Rc;
use std::sync::Arc;

    /// Review #1305 Finding 1: V4.1 `BackboneCache::source_buffer_owners()` exposes strong
    /// `Rc<Allocation>` handles for all 16 source planes (`packed`, `scales`, `kv_values`,
    /// `kv_scales` across 4 sources), and `RemoteArenaCopyEngine::drop` MUST quarantine BOTH
    /// `owners` and `retained` (`SnapshotOwner`) on unproven DMA drain AND on QP `destroy_set()`
    /// failure even after the caller drops `BackboneCache` on error unwind, while dropping every
    /// backing owner cleanly on normal quiescent teardown.
    #[test]
    fn v41_source_owners_and_retained_quarantine_on_unproven_drain_and_qp_destroy_failure(
    ) -> Result<()> {
        use crate::families::deepseek_v41::v41_backbone_cache::BackboneCache;
        use std::sync::atomic::{AtomicBool, Ordering};

        struct DropSentinelOwner {
            dropped: Arc<AtomicBool>,
        }
        impl SnapshotOwner for DropSentinelOwner {
            fn snapshot_buffers(&self) -> Result<Vec<CuteafdDeviceBuffer>> {
                Ok(Vec::new())
            }
        }
        impl Drop for DropSentinelOwner {
            fn drop(&mut self) {
                self.dropped.store(true, Ordering::Release);
            }
        }

        let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;

        let build_case = || -> Result<(
            BackboneCache<'_>,
            Vec<std::rc::Weak<Allocation<'_>>>,
            Arc<AtomicBool>,
            RemoteArenaCopyEngine<'_, MockRemoteArenaBackend>,
        )> {
            let bank = BackboneCache::new_with_dmabuf(&library, 1, [1, 1, 1, 2], usize::MAX, true)?;
            let owners = bank.source_buffer_owners();
            let raw_buffers = bank.source_buffers();
            assert_eq!(owners.len(), 16, "4 V4.1 sources × 4 planes must each have an owner");
            assert_eq!(owners.len(), raw_buffers.len());
            for (owner, raw) in owners.iter().zip(&raw_buffers) {
                assert_eq!(owner.buffer.ptr, raw.ptr);
                assert_eq!(owner.buffer.bytes, raw.bytes);
                assert_eq!(owner.buffer.device_id, raw.device_id);
                validate_dmabuf_export_buffer(owner.buffer)?;
            }
            let weaks: Vec<_> = owners.iter().map(Rc::downgrade).collect();
            let specs: Vec<(u64, usize, i32, bool)> = owners
                .iter()
                .map(|o| (o.buffer.ptr as u64, o.buffer.bytes, o.buffer.device_id, false))
                .collect();
            let sentinel_dropped = Arc::new(AtomicBool::new(false));
            let sentinel: Rc<dyn SnapshotOwner> = Rc::new(DropSentinelOwner {
                dropped: Arc::clone(&sentinel_dropped),
            });
            let (copy, _shared, _failures) = make_mock_cluster_with_retained(
                2,
                2 << 20,
                &specs,
                owners,
                vec![sentinel],
                None,
            )?;
            Ok((bank, weaks, sentinel_dropped, copy))
        };

        // Case A: Unproven DMA quiescence (`PartialPost` + `DropMarkerFlush`) ->
        // dropping `copy` AND then dropping `bank` (simulating error unwind) MUST keep every
        // V4.1 source backing allocation and `SnapshotOwner` alive (`dropped == false`).
        {
            let (bank, weaks, sentinel_dropped, mut copy) = build_case()?;
            copy.rank_engine_mut(0)
                .backend_mut()
                .push_fault(MockFault::PartialPost {
                    qp_idx: 0,
                    posted: 0,
                });
            copy.rank_engine_mut(1)
                .backend_mut()
                .push_fault(MockFault::DropMarkerFlush { qp_idx: 0 });
            let chunk = copy.allocate_chunk(2 << 20)?;
            let first_ptr = weaks[0].upgrade().unwrap().buffer.ptr as u64;
            assert!(copy
                .d2h(
                    Stream::Store,
                    DeviceRange {
                        addr: first_ptr,
                        bytes: 4096,
                    },
                    HostRange {
                        chunk: chunk.id,
                        offset: 0,
                        bytes: 4096,
                    },
                )
                .is_err());
            assert!(!copy.is_drain_quiescent());
            drop(copy);
            drop(bank);
            assert!(
                weaks.iter().all(|w| w.upgrade().is_some()),
                "unproven DMA drain must keep all 16 V4.1 source backing allocations quarantined even after BackboneCache drops"
            );
            assert!(
                !sentinel_dropped.load(Ordering::Acquire),
                "unproven DMA drain must quarantine SnapshotOwner sentinel"
            );
        }

        // Case B: QP `destroy_set()` failure during drop ->
        // dropping `copy` AND then dropping `bank` MUST keep every V4.1 source backing
        // allocation and `SnapshotOwner` alive (`dropped == false`).
        {
            let (bank, weaks, sentinel_dropped, mut copy) = build_case()?;
            copy.rank_engine_mut(1)
                .backend_mut()
                .push_fault(MockFault::FailDestroySet);
            drop(copy);
            drop(bank);
            assert!(
                weaks.iter().all(|w| w.upgrade().is_some()),
                "QP destroy_set() failure must keep all 16 V4.1 source backing allocations quarantined even after BackboneCache drops"
            );
            assert!(
                !sentinel_dropped.load(Ordering::Acquire),
                "QP destroy_set() failure must quarantine SnapshotOwner sentinel"
            );
        }

        // Case C: Clean quiescent teardown ->
        // dropping `copy` AND then dropping `bank` MUST drop all 16 V4.1 source backing
        // allocations and the `SnapshotOwner` sentinel cleanly (`dropped == true`).
        {
            let (bank, weaks, sentinel_dropped, copy) = build_case()?;
            drop(copy);
            assert!(
                sentinel_dropped.load(Ordering::Acquire),
                "clean teardown must drop SnapshotOwner sentinel immediately on engine drop"
            );
            assert!(
                weaks.iter().all(|w| w.upgrade().is_some()),
                "BackboneCache still holds its own Rc references while live"
            );
            drop(bank);
            assert!(
                weaks.iter().all(|w| w.upgrade().is_none()),
                "clean teardown must release every V4.1 source backing allocation once BackboneCache drops"
            );
        }

        Ok(())
    }
