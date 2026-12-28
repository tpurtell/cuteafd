use super::*;

#[test]
fn actual_owner_uses_launch_order_not_cuda_ordinal() -> Result<()> {
    for physical in [[0, 1], [1, 0]] {
        let devices = CoordinatorDevices::new(&physical)?;
        for rank in 0..2 {
            let mut census = Census { prefix: "actual".into(), receipts: Vec::new(),
                devices, rank: rank as u8 };
            let buffer = cuteafd_ffi::CuteafdDeviceBuffer {
                ptr: std::ptr::without_provenance_mut(0x1000 + rank * 0x1000),
                bytes: 768 + rank * 256, device_id: physical[rank], flags: 0,
            };
            census.record("owner", buffer, Lifetime::TARGET, Category::Workspace, "fixture")?;
            assert_eq!(census.receipts[0].allocation.location, devices.location(physical[rank])?);
            assert_eq!(census.receipts[0].allocation.bytes, buffer.bytes as u64);
            assert_eq!(census.receipts[0].address, buffer.ptr as u64);
            assert!(census.record("wrong-device", cuteafd_ffi::CuteafdDeviceBuffer {
                device_id: physical[1 - rank], ..buffer
            }, Lifetime::TARGET, Category::Workspace, "fixture").is_err());
            assert_eq!(census.receipts.len(), 1);
        }
    }
    Ok(())
}

#[test]
fn null_and_empty_owners_are_not_manufactured_receipts() -> Result<()> {
    let physical = [1];
    let mut census = Census { prefix: "actual".into(), receipts: Vec::new(),
        devices: CoordinatorDevices::new(&physical)?, rank: 0 };
    for (ptr, bytes) in [(std::ptr::null_mut(), 256),
        (std::ptr::without_provenance_mut(0x1000), 0)] {
        assert!(census.record("absent", cuteafd_ffi::CuteafdDeviceBuffer {
            ptr, bytes, device_id: 1, flags: 0,
        }, Lifetime::TARGET, Category::Workspace, "fixture").is_err());
    }
    assert!(census.receipts.is_empty());
    Ok(())
}

#[test]
fn vault_only_prefix_engine_is_not_mislabeled_as_host_cache_in_census() -> Result<()> {
    use cuteafd_core::prefix::{OpenPageRows, ReuseRule};
    use cuteafd_engine::prefix::{FamilyLayout, MarkStore, PageOwners, PrefixCache, PrefixConfig};
    use cuteafd_hostcache::config::Config as HostConfig;
    use cuteafd_hostcache::copy::{CopyEngine, CopyModel, DeviceRange, Event, Stream, StubCopyEngine};
    use cuteafd_hostcache::pool::{HostChunk, HostRange, PinnedMemory};

    struct VaultStub {
        inner: StubCopyEngine,
        vault: bool,
    }
    impl PinnedMemory for VaultStub {
        fn allocate_chunk(&mut self, bytes: usize) -> Result<HostChunk> { self.inner.allocate_chunk(bytes) }
        fn release_chunk(&mut self, chunk: HostChunk) -> Result<()> { self.inner.release_chunk(chunk) }
    }
    impl CopyEngine for VaultStub {
        fn d2h(&mut self, stream: Stream, src: DeviceRange, dst: HostRange) -> Result<()> { self.inner.d2h(stream, src, dst) }
        fn h2d(&mut self, stream: Stream, src: HostRange, dst: DeviceRange) -> Result<()> { self.inner.h2d(stream, src, dst) }
        fn record(&mut self, stream: Stream) -> Result<Event> { self.inner.record(stream) }
        fn completed(&mut self, event: Event) -> Result<bool> { self.inner.completed(event) }
        fn wait(&mut self, event: Event, budget_ns: u64) -> Result<bool> { self.inner.wait(event, budget_ns) }
        fn now_ns(&self) -> u64 { self.inner.now_ns() }
        fn has_vault(&self) -> bool { self.vault }
    }

    let layout = FamilyLayout {
        open_page: OpenPageRows::NoBmsPages,
        page_rows: 64,
        pages: 8,
        page_bytes: 4096,
        mark_bytes: 0,
        draft_bytes: 0,
        rule: ReuseRule::EXACT,
        mark_store: MarkStore::Arena,
        page_owners: PageOwners::Uniform,
        draft_page_bytes: 0,
    };
    let cfg = PrefixConfig { entries: 4, min_tokens: 64, mark_slots: 0, keep_logits: false };

    // Vault-only engine with disabled host prefix pool (`bytes == 0`): retained via `host_engine()`,
    // `host_config()` is `None`, and census MUST NOT mislabel it as `"host_cache"`.
    let vault_only: PrefixCache<VaultStub> = PrefixCache::new(
        layout,
        cfg,
        Some((
            HostConfig { bytes: 0, ..HostConfig::default() },
            VaultStub { inner: StubCopyEngine::new(CopyModel::default(), 65536, 0), vault: true },
        )),
    )?;
    assert!(vault_only.host_engine().is_some());
    assert!(vault_only.host_config().is_none());
    assert_eq!(host_engine_census_label(&vault_only), "remote_arena_vault");

    // Host-enabled prefix cache keeps `"host_cache"` census label.
    let host_on: PrefixCache<VaultStub> = PrefixCache::new(
        layout,
        cfg,
        Some((
            HostConfig { bytes: 1 << 20, chunk_bytes: 256 << 10, ..HostConfig::default() },
            VaultStub { inner: StubCopyEngine::new(CopyModel::default(), 65536, 2 << 20), vault: true },
        )),
    )?;
    assert!(host_on.host_engine().is_some());
    assert!(host_on.host_config().is_some());
    assert_eq!(host_engine_census_label(&host_on), "host_cache");
    Ok(())
}
