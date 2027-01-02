// Included as a unit module so the fixture can exercise the real private
// staging owner without adding production test hooks. These directed tests
// build a tiny CPU-only DSO and require an explicitly allocated build slot:
// CUTEAFD_NATIVE_LIFETIME_FIXTURE_DIR=$TASK/fixtures cargo test -p cuteafd-ffi \
//   --lib native_library_lifetime -- --ignored --nocapture
use super::*;
use crate::native_library_lifetime_fixture::Fixture;

#[test]
#[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
fn rdma_ring_ledger_uses_native_backing_and_retires_only_after_destroy() -> Result<()> {
    let _ledger = memory_ledger::test_guard();
    use memory_ledger::{AllocationAudit, AllocationEvent, Space};
    let fixture = Fixture::build()?;
    let library = fixture.load()?;
    let owner = memory_ledger::owner("fixture.rdma.rings");
    let audit = AllocationAudit::begin();
    for (flags, space) in [(CUTEAFD_HOST_BUFFER_FLAG_PINNED | CUTEAFD_HOST_BUFFER_FLAG_MAPPED,
        Space::Pinned), (CUTEAFD_HOST_BUFFER_FLAG_NONE, Space::Host)] {
        let info = library.rdma_rc_endpoint_create_on_gid_with_buffer_flags(
            "fixture", 1, 0, 17, 64, 64, 512, 768, 2, 2, 1, flags)?;
        let views = [library.rdma_rc_endpoint_buffer_view(info.handle, false)?,
            library.rdma_rc_endpoint_buffer_view(info.handle, true)?];
        let records = memory_ledger::allocations().into_iter()
            .filter(|record| record.endpoint == Some(info.handle as usize)).collect::<Vec<_>>();
        assert_eq!(records.len(), 2);
        for view in views {
            let record = records.iter().find(|r| r.address == view.host_ptr as usize).unwrap();
            assert_eq!(record.bytes, view.bytes);
            assert_eq!(record.key.space, space);
            assert_eq!(record.key.owner, Some("fixture.rdma.rings"));
            assert_ne!(record.address, info.handle as usize);
        }
        fixture.configure_endpoint_failures(&library, 0, 1)?;
        assert!(library.rdma_rc_endpoint_destroy(info.handle).is_err());
        assert!(records.iter().all(|record| memory_ledger::allocations().contains(record)));
        fixture.configure_endpoint_failures(&library, 0, 0)?;
        library.rdma_rc_endpoint_destroy(info.handle)?;
        assert!(memory_ledger::allocations().iter().all(|r| r.endpoint != Some(info.handle as usize)));
    }
    fixture.configure_endpoint_failures(&library, 1, 0)?;
    let before = fixture.events()?;
    assert!(library.rdma_rc_endpoint_create_on_gid_with_buffer_flags(
        "fixture", 1, 0, 17, 64, 64, 512, 768, 2, 2, 1, 0).is_err());
    assert_eq!(fixture.events()?, format!("{before}X"));
    drop(owner);
    let events = audit.finish().events.into_iter().filter(|event| match event {
        AllocationEvent::Allocated(r) | AllocationEvent::Freed(r) | AllocationEvent::Enriched(r) | AllocationEvent::UnobservedRelease(r) =>
            r.key.owner == Some("fixture.rdma.rings"),
    }).collect::<Vec<_>>();
    assert_eq!(events.len(), 8);
    assert_eq!(events.iter().filter(|e| matches!(e, AllocationEvent::Allocated(_))).count(), 4);
    assert_eq!(events.iter().filter(|e| matches!(e, AllocationEvent::Freed(_))).count(), 4);
    Ok(())
}

#[test]
#[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
fn symbols_resolve_once_and_optional_exports_stay_lazy() -> Result<()> {
    let fixture = Fixture::build()?;
    let library = fixture.load()?;
    assert!(library.symbols.cuteafd_cuda_stream_query.get().is_none());
    assert!(library.symbols.cuteafd_xgrammar_compile.get().is_none());
    let first = library.cuteafd_cuda_stream_query()?;
    let second = library.cuteafd_cuda_stream_query()?;
    assert_eq!(first as usize, second as usize);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            let library = &library;
            scope.spawn(move || assert_eq!(
                library.cuteafd_cuda_stream_query().unwrap() as usize, first as usize));
        }
    });
    // SAFETY: the CPU fixture accepts a null synthetic stream and writes ready.
    assert!(!unsafe { library.cuda_stream_query(std::ptr::null_mut())? });
    assert!(library.cuteafd_xgrammar_compile().is_err());
    let first_error = library.symbols.cuteafd_xgrammar_compile.get().unwrap().as_ref().unwrap_err();
    let error = library.cuteafd_xgrammar_compile().unwrap_err();
    let cached_error = error.downcast_ref::<Arc<libloading::Error>>().unwrap();
    assert!(Arc::ptr_eq(first_error, cached_error), "missing exports are cached too");
    assert!(error.to_string().contains("cuteafd_xgrammar_compile"));
    drop(library);
    assert!(!fixture.resident()?, "the cache must not retain a healthy module");
    Ok(())
}

#[test]
#[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
fn cached_k6_wire_owners_match_diagnostic_rounding() -> Result<()> {
    let fixture = Fixture::build()?;
    let library = fixture.load()?;
    let narrow = library.f32_bf16_narrow()?;
    let add = library.bf16_f32_add()?;
    let source = [f32::from_bits(0x3f808000), f32::from_bits(0x3f818000), f32::INFINITY, f32::NEG_INFINITY];
    let mut rank0 = [0u16; 4];
    let rank1 = [0xbf80u16, 0xbf80, 0x7f80, 0xff80];
    let mut output = [0f32; 4];
    let view = |ptr, bytes| CuteafdDeviceBuffer { ptr, bytes, device_id: 0, flags: 0 };
    // SAFETY: the fixture uses live, disjoint host arrays and a synthetic stream.
    unsafe {
        narrow.launch(source.as_ptr().cast(), rank0.as_mut_ptr().cast(), 4, std::ptr::null_mut())?;
        add.launch(view(rank0.as_mut_ptr().cast(), 8), view(rank1.as_ptr().cast_mut().cast(), 8),
            view(output.as_mut_ptr().cast(), 16), 4, std::ptr::null_mut())?;
    }
    assert_eq!(rank0, [0x3f80, 0x3f82, 0x7f80, 0xff80]);
    assert_eq!(output.map(f32::to_bits), [0, 0x3c800000, 0x7f800000, 0xff800000]);
    assert!(library.symbols.cuteafd_load_narrow_f32_bf16.get().unwrap().is_ok());
    assert!(library.symbols.cuteafd_bf16_f32_add_async.get().unwrap().is_ok());
    Ok(())
}

#[test]
#[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
fn staging_census_getters_preserve_absence_backing_and_native_history() -> Result<()> {
    let _ledger = memory_ledger::test_guard();
    let fixture = Fixture::build()?;
    let library = fixture.load()?;
    let mut dst = library.alloc_device_buffer(32, crate::memory_ledger::TEST)?;
    let stream = 1usize as *mut c_void;
    let audit = memory_ledger::AllocationAudit::begin();
    let before = fixture.events()?;
    assert!(library.sync_h2d_staging_buffer()?.is_none());
    assert!(library.ordered_h2d_staging_buffer(dst, stream)?.is_none());
    assert_eq!(audit.checkpoint(), 0);
    assert_eq!(fixture.events()?, before);
    fixture.stage(&library)?;
    fixture.reserve_ordered_upload(&library, dst, stream as usize)?;
    let position = audit.checkpoint();
    let before = fixture.events()?;
    let sync = library.sync_h2d_staging_buffer()?.unwrap();
    let ordered = library.ordered_h2d_staging_buffer(dst, stream)?.unwrap();
    assert_eq!(sync.bytes, 64);
    assert_eq!(ordered.bytes, dst.bytes);
    assert_ne!(sync.ptr, ordered.ptr);
    assert!(library.ordered_h2d_staging_buffer(dst, 2usize as *mut c_void)?.is_none());
    assert!(library.ordered_h2d_staging_buffer(CuteafdDeviceBuffer { device_id: 1, ..dst }, stream)?.is_none());
    assert_eq!(library.sync_h2d_staging_buffer()?.unwrap().ptr, sync.ptr);
    assert_eq!(library.ordered_h2d_staging_buffer(dst, stream)?.unwrap().ptr, ordered.ptr);
    assert_eq!(audit.checkpoint(), position);
    assert_eq!(fixture.events()?, before, "getters never allocate, copy, fence or free");
    assert_eq!(library.cuda_get_device()?, 0);
    library.release_ordered_h2d_staging()?;
    library.release_sync_h2d_staging()?;
    assert!(library.sync_h2d_staging_buffer()?.is_none());
    assert!(library.ordered_h2d_staging_buffer(dst, stream)?.is_none());
    library.free_device_buffer(&mut dst)?;
    Ok(())
}

#[test]
fn host_copy_batch_preserves_order_at_stack_boundary() -> Result<()> {
    let _ledger = memory_ledger::test_guard();
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.immediate_copies(&library)?;
    let input: Vec<u8> = (1..=40).collect();
    let mut source = library.alloc_host_buffer(input.len(), memory_ledger::TEST)?;
    let mut target = library.alloc_device_buffer(input.len(), memory_ledger::TEST)?;
    // SAFETY: the fixture allocated a live pinned region of input.len() bytes.
    unsafe { std::ptr::copy_nonoverlapping(input.as_ptr(), source.ptr.cast(), input.len()); }
    // 17 and 40 are past HOST_TO_DEVICE_BATCH_MAX_COPIES: one ordered single copy per entry.
    for count in [1, 12, 13, 16, 17, 40] {
        let srcs: Vec<_> = (0..count).map(|i| CuteafdHostBuffer {
            ptr: source.ptr.wrapping_byte_add(count - i - 1), bytes: 1, ..source
        }).collect();
        let dsts: Vec<_> = (0..count).map(|i| CuteafdDeviceBuffer {
            ptr: target.ptr.wrapping_byte_add(i), bytes: 1, ..target
        }).collect();
        // SAFETY: the fake copies synchronously using exclusively owned, disjoint views.
        unsafe { library.copy_host_buffers_h2d_batch_async(&dsts, &srcs, &vec![1; count], 1usize as *mut c_void)?; }
        let mut actual = vec![0; count];
        assert!(
            // SAFETY: testing null-stream rejection on a live buffer.
            unsafe { library.copy_d2h(&mut actual, target, std::ptr::null_mut()) }.is_err(),
            "stream-ordered copy_d2h must reject a null stream"
        );
        // SAFETY: the fake stream handle produced `target`.
        unsafe { library.copy_d2h(&mut actual, target, 1usize as *mut c_void)?; }
        assert!(actual.iter().copied().eq(input[..count].iter().rev().copied()));
    }
    library.free_device_buffer(&mut target)?;
    library.free_host_buffer(&mut source)?;
    Ok(())
}

#[test]
fn sm_copy_regions_batches_up_to_max_regions_in_one_launch() -> Result<()> {
    let _ledger = memory_ledger::test_guard();
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.immediate_copies(&library)?;
    let max_regions = crate::shared::peer_exchange::SM_COPY_MAX_REGIONS;
    assert_eq!(max_regions, 64);
    let stride = 24usize;
    let total = max_regions * stride;
    let mut source = library.alloc_device_buffer(total, memory_ledger::TEST)?;
    let mut target = library.alloc_device_buffer(total, memory_ledger::TEST)?;
    let input: Vec<u8> = (0..total).map(|i| ((i * 37 + 11) & 0xff) as u8).collect();
    let stream = 1usize as *mut c_void;
    // SAFETY: fixture owns source/target device buffers of `total` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(input.as_ptr(), source.ptr.cast(), total);
        std::ptr::write_bytes(target.ptr.cast::<u8>(), 0, total);
    }
    // Reject empty and >64 batches cleanly before issuing any native call.
    // SAFETY: empty/oversized slices are rejected before dereferencing pointers.
    assert!(unsafe { library.sm_copy_regions(&[], stream) }.is_err());
    let oversized: Vec<_> = (0..=max_regions)
        .map(|_| (target.ptr, source.ptr.cast_const(), 1u64))
        .collect();
    // SAFETY: oversized slice is rejected before calling native.
    assert!(unsafe { library.sm_copy_regions(&oversized, stream) }.is_err());

    // Copy all 64 disjoint regions in reversed order in ONE native launch (1 'C' event).
    let regions: Vec<_> = (0..max_regions)
        .map(|i| {
            let src_idx = max_regions - 1 - i;
            let len = if i % 3 == 0 { 16 } else { 19 };
            (
                target.ptr.wrapping_byte_add(i * stride),
                source.ptr.wrapping_byte_add(src_idx * stride).cast_const(),
                len as u64,
            )
        })
        .collect();
    let before = fixture.events()?;
    // SAFETY: all 64 regions are disjoint live views inside source and target.
    unsafe { library.sm_copy_regions(&regions, stream)?; }
    let after = fixture.events()?;
    assert_eq!(
        after.strip_prefix(before.as_str()),
        Some("C"),
        "all 64 regions must execute in exactly one cuteafd_sm_copy_regions launch"
    );
    // SAFETY: fixture completed immediate copies into target.
    let actual = unsafe { std::slice::from_raw_parts(target.ptr.cast::<u8>(), total) };
    for i in 0..max_regions {
        let src_idx = max_regions - 1 - i;
        let len = if i % 3 == 0 { 16 } else { 19 };
        assert_eq!(
            &actual[i * stride..i * stride + len],
            &input[src_idx * stride..src_idx * stride + len],
            "region {i} byte mismatch"
        );
        assert!(
            actual[i * stride + len..(i + 1) * stride].iter().all(|&b| b == 0),
            "region {i} overwrote trailing bytes"
        );
    }
    library.free_device_buffer(&mut target)?;
    library.free_device_buffer(&mut source)?;
    Ok(())
}

/// #2544: a reservation-only upload into an unreserved destination is refused
/// with the typed error before any event, staging or copy; after the startup
/// reservation it uploads into exactly the reserved staging, never a new one.
#[test]
fn reserved_upload_refuses_unreserved_destinations_without_allocating() -> Result<()> {
    // AllocationAudit observes process-global ledger events; isolate from sibling
    // tests under `cargo test` that allocate without holding memory_ledger::test_guard().
    const CHILD: &str = "CUTEAFD_RESERVED_UPLOAD_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe()?)
            .args([
                "native_library_lifetime::reserved_upload_refuses_unreserved_destinations_without_allocating",
                "--exact",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        anyhow::ensure!(
            output.status.success() && stdout.contains("1 passed; 0 failed"),
            "isolated reserved upload audit failed: {stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return Ok(());
    }
    let _ledger = memory_ledger::test_guard();
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    let mut dst = library.alloc_device_buffer(16, crate::memory_ledger::TEST)?;
    let stream = 1usize as *mut c_void;
    let audit = memory_ledger::AllocationAudit::begin();
    let before = fixture.events()?;
    // SAFETY: the CPU fixture owns the destination and accepts a synthetic stream.
    let error = unsafe { library.copy_h2d_reserved(dst, &[1, 2, 3, 4], stream) }.unwrap_err();
    let refused = error.downcast_ref::<crate::UnreservedOrderedH2D>().copied().expect("typed refusal");
    assert_eq!((refused.device, refused.stream, refused.ptr), (0, 1, dst.ptr as usize));
    assert!(library.ordered_h2d_staging_buffer(dst, stream)?.is_none());
    assert_eq!(audit.checkpoint(), 0, "a refusal allocates nothing");
    assert_eq!(fixture.events()?, before, "a refusal creates no event and queues no copy");
    fixture.reserve_ordered_upload(&library, dst, stream as usize)?;
    let reserved = library.ordered_h2d_staging_buffer(dst, stream)?.unwrap();
    let position = audit.checkpoint();
    // SAFETY: as above, after the startup reservation on this stream.
    unsafe { library.copy_h2d_reserved(dst, &[1, 2, 3, 4], stream)?; }
    assert_eq!(library.ordered_h2d_staging_buffer(dst, stream)?.unwrap().ptr, reserved.ptr);
    assert_eq!(audit.checkpoint(), position, "a reserved upload allocates nothing");
    // A different stream is a different destination key.
    assert!(unsafe { library.copy_h2d_reserved(dst, &[1], 2usize as *mut c_void) }.unwrap_err()
        .downcast_ref::<crate::UnreservedOrderedH2D>().is_some());
    library.release_ordered_h2d_staging()?;
    // SAFETY: the completed fixture upload initialized these live bytes.
    unsafe { assert_eq!(std::slice::from_raw_parts(dst.ptr.cast::<u8>(), 4), &[1, 2, 3, 4]); }
    library.free_device_buffer(&mut dst)?;
    Ok(())
}

#[test]
#[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
fn ordered_upload_retains_each_source_until_its_copy_event() -> Result<()> {
    let _ledger = memory_ledger::test_guard();
    let fixture = Fixture::build()?;
    let library = fixture.load()?;
    let mut a = library.alloc_device_buffer(4, crate::memory_ledger::TEST)?;
    let mut b = library.alloc_device_buffer(4, crate::memory_ledger::TEST)?;
    let stream = 1usize as *mut c_void;
    // SAFETY: the CPU fixture owns both buffers and accepts a synthetic stream.
    unsafe {
        library.copy_h2d_ordered(a, &[1, 2, 3, 4], stream)?;
        library.copy_h2d_ordered(b, &[5, 6, 7, 8], stream)?;
        library.copy_h2d_ordered(a, &[9, 10, 11, 12], stream)?;
        assert_eq!(std::slice::from_raw_parts(a.ptr.cast::<u8>(), 4), &[1, 2, 3, 4],
            "reuse waits only through the previous upload before replacing its source");
    }
    library.release_ordered_h2d_staging()?;
    // SAFETY: the completed fixture uploads initialized these live four-byte buffers.
    unsafe {
        assert_eq!(std::slice::from_raw_parts(a.ptr.cast::<u8>(), 4), &[9, 10, 11, 12]);
        assert_eq!(std::slice::from_raw_parts(b.ptr.cast::<u8>(), 4), &[5, 6, 7, 8]);
    }
    assert!(fixture.events()?.contains("CAQR"));
    library.free_device_buffer(&mut a)?;
    library.free_device_buffer(&mut b)?;
    Ok(())
}

#[test]
#[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
fn ordered_upload_sizes_staging_once_and_refuses_growth() -> Result<()> {
    let _ledger = memory_ledger::test_guard();
    // Pinned staging is created once per destination at the destination's whole
    // extent. A later upload never frees/reallocates it: cudaFreeHost would
    // synchronize the device while a peer wait may be queued (slot reuse).
    let fixture = Fixture::build()?;
    let library = fixture.load()?;
    let mut a = library.alloc_device_buffer(16, crate::memory_ledger::TEST)?;
    let mut b = library.alloc_device_buffer(16, crate::memory_ledger::TEST)?;
    let stream = 1usize as *mut c_void;
    let allocations = |events: &str| events.matches('A').count();
    // SAFETY: the CPU fixture owns both buffers and accepts a synthetic stream.
    unsafe {
        let before = allocations(&fixture.events()?);
        library.copy_h2d_ordered(a, &[1; 4], stream)?;
        let first = allocations(&fixture.events()?);
        assert_eq!(first, before + 1, "first upload creates the destination's staging");
        library.copy_h2d_ordered(a, &[2; 16], stream)?;
        assert_eq!(allocations(&fixture.events()?), first, "a longer source reuses whole-extent staging");
        // A view narrowed below the first source's extent shares the key but not the size.
        let narrow = CuteafdDeviceBuffer { bytes: 4, ..b };
        library.copy_h2d_ordered(narrow, &[3; 4], stream)?;
        let events = fixture.events()?;
        let error = library.copy_h2d_ordered(b, &[4; 16], stream).unwrap_err().to_string();
        assert!(error.contains("exceeds the 4-byte staging"), "{error}");
        assert_eq!(fixture.events()?, events, "a refused grow neither frees nor allocates host memory");
        // Reservation before readiness sizes the staging with no copy.
        let mut c = library.alloc_device_buffer(32, crate::memory_ledger::TEST)?;
        library.reserve_h2d_ordered(c, stream)?;
        let reserved = fixture.events()?;
        library.reserve_h2d_ordered(c, stream)?;
        library.copy_h2d_ordered(CuteafdDeviceBuffer { bytes: 8, ..c }, &[5; 8], stream)?;
        library.copy_h2d_ordered(c, &[6; 32], stream)?;
        assert_eq!(allocations(&fixture.events()?), allocations(&reserved), "reserved staging is never replaced");
        assert!(!fixture.events()?[reserved.len()..].contains('F'));
        library.release_ordered_h2d_staging()?;
        assert_eq!(std::slice::from_raw_parts(c.ptr.cast::<u8>(), 32), &[6; 32]);
        library.free_device_buffer(&mut c)?;
    }
    library.free_device_buffer(&mut a)?;
    library.free_device_buffer(&mut b)?;
    Ok(())
}

#[test]
fn ordered_upload_retirement_allows_destination_address_reuse() -> Result<()> {
    let _ledger = memory_ledger::test_guard();
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    // SAFETY: this private fixture mode returns one deterministic 256-byte backing.
    unsafe { library.lib.get::<unsafe extern "C" fn()>(b"fixture_reuse_device_storage")?(); }
    let stream = 1usize as *mut c_void;
    let mut first = library.alloc_device_buffer(8, crate::memory_ledger::TEST)?;
    let old = first;
    // SAFETY: the fixture-owned destination stays live until free drains its copy.
    unsafe { library.copy_h2d_ordered(first, &[1; 8], stream)?; }
    let before = fixture.events()?;
    library.free_device_buffer(&mut first)?;
    assert_eq!(&fixture.events()?[before.len()..], "SLEFd",
        "complete upload, destroy its event, release source, then free destination");
    assert!(library.ordered_h2d_staging_buffer(old, stream)?.is_none());
    let mut second = library.alloc_device_buffer(256, crate::memory_ledger::TEST)?;
    assert_eq!(second.ptr, old.ptr);
    // SAFETY: a new owner at the retired address has its own full-extent staging.
    unsafe {
        library.reserve_h2d_ordered(second, stream)?;
        library.copy_h2d_ordered(second, &[2; 256], stream)?;
    }
    assert_eq!(library.ordered_h2d_staging_buffer(second, stream)?.unwrap().bytes, 256);
    let saved = second.ptr;
    library.free_device_buffer(&mut second)?;
    // SAFETY: this fixture's static storage remains live after logical device free.
    assert_eq!(unsafe { std::slice::from_raw_parts(saved.cast::<u8>(), 256) }, &[2; 256]);
    assert!(library.ordered_h2d_staging.lock().unwrap().is_empty());
    Ok(())
}

#[test]
fn ordered_upload_retirement_covers_interior_views_and_all_streams_only_on_owner_device() -> Result<()> {
    let _ledger = memory_ledger::test_guard();
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    let mut root = library.alloc_device_buffer(64, crate::memory_ledger::TEST)?;
    let mut other = library.alloc_device_buffer(8, crate::memory_ledger::TEST)?;
    let a = 1usize as *mut c_void;
    let b = 2usize as *mut c_void;
    let slot = CuteafdDeviceBuffer { ptr: root.ptr.wrapping_byte_add(16), bytes: 8, ..root };
    // SAFETY: root/slot/other are disjoint live destinations on retained fixture streams.
    unsafe {
        library.copy_h2d_ordered(CuteafdDeviceBuffer { bytes: 8, ..root }, &[1; 8], a)?;
        library.copy_h2d_ordered(slot, &[2; 8], b)?;
        library.copy_h2d_ordered(other, &[3; 8], a)?;
    }
    library.cuda_set_device(1)?;
    // SAFETY: the fixture permits the same synthetic address on another device;
    // this reservation has no pending copy and must not be retired with device 0.
    unsafe { library.reserve_h2d_ordered(CuteafdDeviceBuffer { device_id: 1, ..slot }, b)?; }
    library.cuda_set_device(0)?;
    let before = fixture.events()?;
    library.free_device_buffer(&mut root)?;
    assert_eq!(&fixture.events()?[before.len()..], "SLSLEFEFd",
        "both streams drain before either source or the root is freed");
    assert!(library.ordered_h2d_staging_buffer(slot, b)?.is_none());
    assert!(library.ordered_h2d_staging_buffer(other, a)?.is_some());
    assert!(library.ordered_h2d_staging_buffer(CuteafdDeviceBuffer { device_id: 1, ..slot }, b)?.is_some());
    assert_eq!(library.cuda_get_device()?, 0);
    library.free_device_buffer(&mut other)?;
    library.release_ordered_h2d_staging()?;
    Ok(())
}

#[test]
fn ordered_upload_retirement_failed_drain_keeps_destination_sources_and_module() -> Result<()> {
    let _ledger = memory_ledger::test_guard();
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    let mut dst = library.alloc_device_buffer(8, crate::memory_ledger::TEST)?;
    let original = dst;
    let stream = 1usize as *mut c_void;
    // SAFETY: the fixture destination and synthetic stream remain retained on failure.
    unsafe { library.copy_h2d_ordered(dst, &[1; 8], stream)?; }
    fixture.configure_pack(&library, 0, 1)?;
    let before = fixture.events()?;
    assert!(library.free_device_buffer(&mut dst).is_err());
    assert_eq!((dst.ptr, dst.bytes), (original.ptr, original.bytes));
    assert_eq!(&fixture.events()?[before.len()..], "S");
    assert!(library.is_quarantined_after_failed_drain());
    assert!(library.ordered_h2d_staging_buffer(dst, stream)?.is_some());
    let before = fixture.events()?;
    drop(library);
    assert_eq!(fixture.events()?, before, "failed free retains destination, source, event and module");
    assert!(fixture.resident()?);
    Ok(())
}

#[test]
#[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
fn ordered_upload_failed_fence_retains_sources_and_module() -> Result<()> {
    let _ledger = memory_ledger::test_guard();
    let fixture = Fixture::build()?;
    let library = fixture.load()?;
    let a = library.alloc_device_buffer(4, crate::memory_ledger::TEST)?;
    // SAFETY: fixture-owned buffer and synthetic stream stay live for this test.
    unsafe { library.copy_h2d_ordered(a, &[1, 2, 3, 4], 1usize as *mut c_void)?; }
    fixture.configure_pack(&library, 0, 1)?;
    // SAFETY: same fixture stream and destination as above.
    assert!(unsafe { library.copy_h2d_ordered(a, &[9; 4], 1usize as *mut c_void) }.is_err());
    assert!(library.is_quarantined_after_failed_drain());
    let before = fixture.events()?;
    drop(library);
    assert_eq!(fixture.events()?, before, "failed fence retains pinned source and module");
    assert!(fixture.resident()?);
    Ok(())
}

#[test]
#[ignore = "CPU-only budget fixture; requires an explicit NVMe fixture directory"]
fn coordinator_budget_refuses_before_allocating_and_checks_untracked_graphs() -> Result<()> {
    let _ledger = memory_ledger::test_guard();
    // The process-wide ceiling is immutable; isolate this test from the other
    // unit tests rather than changing production configuration back and forth.
    if std::env::var_os("CUTEAFD_BUDGET_FIXTURE_CHILD").is_none() {
        let output = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", "native_library_lifetime::coordinator_budget_refuses_before_allocating_and_checks_untracked_graphs",
                "--ignored", "--nocapture"])
            .env("CUTEAFD_BUDGET_FIXTURE_CHILD", "1").output()?;
        anyhow::ensure!(output.status.success(), "CPU budget fixture child failed; child status={}\nstdout:\n{}\nstderr:\n{}", output.status, String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return Ok(());
    }
    let fixture = Fixture::build()?;
    let library = fixture.load()?;
    std::fs::write(fixture.directory().join("events"), "")?;
    // SAFETY: the fixture's control export accepts only synthetic byte counts;
    // no GPU or CUDA runtime is present in this DSO.
    unsafe {
        let configure: Symbol<unsafe extern "C" fn(i32, usize, usize, usize)> =
            library.lib.get(b"fixture_configure_memory")?;
        configure(0, 4096, 100, 400);
        configure(1, 512, 100, 400);
    }
    assert_eq!(library.cuda_memory_info()?, (3996, 4096), "no budget preserves the physical sample");
    set_coordinator_gpu_budget(1024)?;
    assert!(fixture.events()?.is_empty(), "installing a ceiling allocates no physical guard");
    assert_eq!(library.cuda_physical_memory_info()?, (3996, 4096));
    assert_eq!(library.cuda_memory_info()?, (924, 1024));
    let mut weights = library.alloc_device_buffer(300, crate::memory_ledger::TEST)?;
    let mut draft = library.alloc_managed_device_buffer(200, crate::memory_ledger::TEST)?;
    assert_eq!(library.cuda_physical_memory_info()?, (3696, 4096), "managed fixture pages stay on host");
    assert_eq!(library.cuda_memory_info()?, (424, 1024));
    let events = fixture.events()?;
    let error = library.alloc_device_buffer(425, crate::memory_ledger::TEST).unwrap_err().to_string();
    assert!(error.contains("shortfall 1 bytes"), "{error}");
    assert_eq!(fixture.events()?, events, "refused before the native allocator");
    // SAFETY: the CPU graph fixture accepts a null stream and returns an
    // unlaunched executable owned by this test.
    let graph = unsafe { library.cuda_graph_end_capture(std::ptr::null_mut())? };
    assert_eq!(library.cuda_memory_info()?, (24, 1024));
    // SAFETY: graph belongs to this fixture and has never launched.
    let error = unsafe { library.cuda_graph_end_capture(std::ptr::null_mut()) }.unwrap_err();
    assert!(format!("{error:#}").contains("shortfall 376 bytes"), "{error:#}");
    assert_eq!(library.cuda_memory_info()?, (24, 1024), "over-budget graph destroyed before publishing");
    // SAFETY: the retained graph has never launched.
    unsafe { library.cuda_graph_exec_destroy(graph)? };
    library.free_device_buffer(&mut draft)?;
    library.free_device_buffer(&mut weights)?;
    library.cuda_set_device(1)?;
    assert_eq!(library.cuda_memory_info()?, (412, 512), "budget never enlarges a physical device");
    let error = library.alloc_device_buffer(413, crate::memory_ledger::TEST).unwrap_err().to_string();
    assert!(error.contains("GPU 1") && error.contains("shortfall 1 bytes"), "{error}");
    Ok(())
}

/// Two coordinators sharing one card through CUDA MPS: the second one's 45 GiB
/// cap was charged the first one's 45 GiB because `cudaMemGetInfo` is card-wide. An MPS
/// client spends its cap on its own bytes only; the physical sample still
/// bounds it. Without MPS the card-wide charge is unchanged.
#[test]
fn mps_client_budget_charges_only_its_own_memory() -> Result<()> {
    const NAME: &str = "native_library_lifetime::mps_client_budget_charges_only_its_own_memory";
    const GIB: usize = 1 << 30;
    let Some(mode) = std::env::var_os("CUTEAFD_MPS_BUDGET_CHILD") else {
        // The ceiling and the MPS marker are process-wide: one child per mode.
        for mode in ["mps", "plain"] {
            let mut child = std::process::Command::new(std::env::current_exe()?);
            child.args(["--exact", NAME, "--nocapture"]).env("CUTEAFD_MPS_BUDGET_CHILD", mode)
                .env_remove("CUDA_MPS_PIPE_DIRECTORY");
            if mode == "mps" { child.env("CUDA_MPS_PIPE_DIRECTORY", "/nonexistent/cuteafd-mps-fixture"); }
            let output = child.output()?;
            anyhow::ensure!(output.status.success(), "{mode} child failed; status={}\nstdout:\n{}\nstderr:\n{}",
                output.status, String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        }
        return Ok(());
    };
    let _ledger = memory_ledger::test_guard();
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    let configure = |device: i32, total: usize, used: usize, graph: usize| -> Result<()> {
        // SAFETY: the CPU fixture's control export takes synthetic byte counts only.
        unsafe {
            let configure: Symbol<unsafe extern "C" fn(i32, usize, usize, usize)> =
                library.lib.get(b"fixture_configure_memory")?;
            configure(device, total, used, graph);
        }
        Ok(())
    };
    // A peer replica holds 45 GiB of a 100 GiB card; device 1's peer leaves 20 GiB physical.
    configure(0, 100 * GIB, 45 * GIB, 0)?;
    configure(1, 100 * GIB, 80 * GIB, 0)?;
    set_coordinator_gpu_budget(45 * GIB as u64)?;
    let budget = 45 * GIB;
    if mode == "plain" {
        // Non-MPS: every byte on the card is charged, exactly as before.
        assert_eq!(library.cuda_memory_info()?, (0, budget));
        let error = format!("{:#}", library.admit_gpu_allocation(1).unwrap_err());
        assert!(error.contains("shortfall 1 bytes"), "{error}");
        library.cuda_set_device(1)?;
        let error = format!("{:#}", library.cuda_memory_info().unwrap_err());
        assert!(error.contains("shortfall"), "{error}");
        return Ok(());
    }
    // This client's runtime base: the peer-free card would show its real
    // context; a peer-held card is bounded by the probe-measured SM120 CUDA
    // context (`cuteafd-loader` ARCH_CONTEXTS, cuda-context-probe 2026-10-10).
    let own = budget - 586_416_128;
    assert_eq!(library.cuda_memory_info()?, (own, budget), "the peer's 45 GiB is not this client's");
    drop(library.admit_gpu_allocation(40 * GIB)?);
    // Peer growth after this client sampled is still the peer's.
    configure(0, 100 * GIB, 50 * GIB, GIB)?;
    assert_eq!(library.cuda_memory_info()?, (own, budget), "peer growth is not charged");
    // This client's own allocations and graph executables are.
    let mut weights = library.alloc_device_buffer(64 << 20, crate::memory_ledger::TEST)?;
    assert_eq!(library.cuda_memory_info()?, (own - (64 << 20), budget));
    // SAFETY: the CPU graph fixture accepts a null stream; the executable never launches.
    let graph = unsafe { library.cuda_graph_end_capture(std::ptr::null_mut())? };
    assert_eq!(library.cuda_memory_info()?, (own - (64 << 20) - GIB, budget), "own graph bytes are charged");
    // SAFETY: the graph above never launched.
    unsafe { library.cuda_graph_exec_destroy(graph)? };
    assert_eq!(library.cuda_memory_info()?, (own - (64 << 20), budget), "a destroyed graph is released");
    library.free_device_buffer(&mut weights)?;
    assert_eq!(library.cuda_memory_info()?, (own, budget));
    let error = format!("{:#}", library.admit_gpu_allocation(own + 1).unwrap_err());
    assert!(error.contains("shortfall 1 bytes"), "the cap still binds this client: {error}");
    // The physical sample still bounds an MPS client.
    library.cuda_set_device(1)?;
    assert_eq!(library.cuda_memory_info()?, (20 * GIB, budget), "physical free clamps the client");
    Ok(())
}

#[test]
#[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
fn normal_drop_frees_pinned_staging_before_unloading_module() -> Result<()> {
    let _ledger = memory_ledger::test_guard();
    let fixture = Fixture::build()?;
    let library = fixture.load()?;
    library
        .sync_h2d_staging
        .lock()
        .unwrap()
        .ensure(&library, 64)?;
    assert!(fixture.resident()?);
    assert_eq!(fixture.events()?, "A");
    drop(library);
    assert_eq!(fixture.events()?, "AFU");
    assert!(
        !fixture.resident()?,
        "ordinary Drop must unload the actual module"
    );
    Ok(())
}

#[test]
#[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
fn failed_drain_marker_retains_module_and_pinned_staging() -> Result<()> {
    let _ledger = memory_ledger::test_guard();
    let fixture = Fixture::build()?;
    let library = fixture.load()?;
    library
        .sync_h2d_staging
        .lock()
        .unwrap()
        .ensure(&library, 64)?;
    library.quarantine_module_after_failed_drain();
    library.quarantine_module_after_failed_drain(); // Repeated caller drains are harmless.
    assert!(library.is_quarantined_after_failed_drain());
    drop(library);
    assert_eq!(
        fixture.events()?,
        "A",
        "quarantine must neither free pinned staging nor unload the module"
    );
    assert!(
        fixture.resident()?,
        "the actual DSO must remain mapped after owner Drop"
    );

    // The failure is local to one NativeLibrary, not a global cleanup switch.
    let healthy = Fixture::build()?;
    let library = healthy.load()?;
    assert!(!library.is_quarantined_after_failed_drain());
    library
        .sync_h2d_staging
        .lock()
        .unwrap()
        .ensure(&library, 64)?;
    drop(library);
    assert_eq!(healthy.events()?, "AFU");
    assert!(!healthy.resident()?);
    assert!(fixture.resident()?);
    Ok(())
}

#[test]
#[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
fn event_waiters_retain_module_until_workers_join() -> Result<()> {
    let fixture = Fixture::build()?;
    let library = fixture.load()?;
    let event = library.cuda_event_create()?;
    let destroy = library.cuteafd_cuda_event_destroy()?;
    // SAFETY: the fixture event is live and the fixture accepts a null stream.
    unsafe { library.cuda_event_record(event, std::ptr::null_mut())?; }
    let mut waiters = crate::event_waiters::EventWaiters::new(&library, 0, 4)?;
    drop(library);
    assert!(fixture.resident()?, "idle workers must retain their function pointers' DSO");
    // SAFETY: workers retain the DSO; the recorded event stays live until completion.
    unsafe { waiters.submit(0, event, 37)?; }
    assert_eq!(waiters.complete()?, 37);
    assert!(fixture.resident()?);
    assert!(!fixture.events()?.contains('U'));
    // SAFETY: successful completion drained this event and workers retain destroy's DSO.
    assert_eq!(unsafe { destroy(event) }, 0);
    waiters.join()?;
    assert!(!fixture.resident()?, "joined workers must release the healthy DSO");
    assert!(fixture.events()?.ends_with("EU"));
    Ok(())
}


/// A failed allocation records nothing, but native still reports the tag it
/// was asked for; an untagged request is refused before any allocation.
#[test]
fn failed_allocations_keep_the_attempted_tag_and_untagged_requests_are_refused() -> Result<()> {
    let _ledger = memory_ledger::test_guard();
    let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
    let library = fixture.load()?;
    let before = memory_ledger::snapshot().total(memory_ledger::Space::Device, 0);
    let tag = memory_ledger::Tag::kv("test/oversized-kv");
    assert!(library.alloc_device_buffer(usize::MAX / 2, tag).is_err());
    assert_eq!(memory_ledger::snapshot().total(memory_ledger::Space::Device, 0), before);
    assert_eq!(library.last_allocation_tag()?, Some(tag));
    // SAFETY: fixture export with the native ABI; null owner is refused before allocation.
    let allocate = unsafe { *library.lib.get::<unsafe extern "C" fn(usize, *mut CuteafdDeviceBuffer, u32, *const c_char) -> i32>(
        b"cuteafd_alloc_device_buffer")? };
    let mut buffer = CuteafdDeviceBuffer::default();
    for (kind, owner) in [(0u32, c"test/x".as_ptr()), (13, c"test/x".as_ptr()), (9, c"".as_ptr()), (9, std::ptr::null())] {
        assert_ne!(unsafe { allocate(64, &mut buffer, kind, owner) }, 0);
        assert!(buffer.ptr.is_null());
    }
    // An owner of any length round-trips whole: the API sizes, then reads.
    let long = format!("test/{}", "o".repeat(400));
    let long_tag = memory_ledger::tag(memory_ledger::MemoryKind::Workspace, &long);
    let mut buffer = library.alloc_device_buffer(64, long_tag)?;
    assert_eq!(library.last_allocation_tag()?, Some(long_tag));
    library.free_device_buffer(&mut buffer)?;
    let mut host = library.alloc_host_buffer(64, memory_ledger::Tag::staging("test/host"))?;
    assert_eq!(memory_ledger::tag_of(host.ptr as usize), Some(memory_ledger::Tag::staging("test/host")));
    library.free_host_buffer(&mut host)?;
    Ok(())
}

#[test]
fn synchronous_upload_chunks_preserve_bytes_odd_tails_and_fixed_peak_staging() -> Result<()> {
    let _ledger = memory_ledger::test_guard();
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.immediate_copies(&library)?;
    let capacity = 2 * SYNC_H2D_CHUNK_BYTES + 19;
    let mut dst = library.alloc_device_buffer(capacity, memory_ledger::TEST)?;
    // Exact period of `((index * 17 + index / 251) % 256) as u8` is 251 * 256 = 64,256 bytes.
    const PERIOD: usize = 251 * 256;
    let tile: Vec<u8> = (0..PERIOD).map(|index| ((index * 17 + index / 251) % 256) as u8).collect();
    let mut source = vec![0u8; capacity];
    for chunk in source.chunks_mut(PERIOD) {
        chunk.copy_from_slice(&tile[..chunk.len()]);
    }
    let mut output = vec![0; capacity];
    let mut peak = 0;
    for bytes in [1, SYNC_H2D_CHUNK_BYTES - 1, SYNC_H2D_CHUNK_BYTES,
        SYNC_H2D_CHUNK_BYTES + 1, capacity] {
        library.copy_h2d(dst, &source[..bytes])?;
        library.copy_d2h_quiescent(&mut output[..bytes], dst)?;
        assert_eq!(&output[..bytes], &source[..bytes], "{bytes} byte upload");
        peak = peak.max(bytes.min(SYNC_H2D_CHUNK_BYTES));
        assert_eq!(library.sync_h2d_staging_buffer()?.unwrap().bytes, peak);
    }
    let staging = library.sync_h2d_staging_buffer()?.unwrap();
    let before = fixture.events()?;
    let short = [0x93; 17];
    library.copy_h2d(dst, &short)?;
    library.copy_d2h_quiescent(&mut output, dst)?;
    assert_eq!(&output[..short.len()], &short);
    assert_eq!(&output[short.len()..], &source[short.len()..]);
    assert_eq!(library.sync_h2d_staging_buffer()?.unwrap().ptr, staging.ptr);
    assert_eq!(fixture.events()?.matches('A').count(), before.matches('A').count());
    assert_eq!(library.release_sync_h2d_staging()?, SYNC_H2D_CHUNK_BYTES);
    assert!(library.sync_h2d_staging_buffer()?.is_none());
    library.copy_h2d(dst, &short)?;
    assert_eq!(library.sync_h2d_staging_buffer()?.unwrap().bytes, short.len());
    library.release_sync_h2d_staging()?;
    library.free_device_buffer(&mut dst)?;
    Ok(())
}

#[test]
fn sealed_synchronous_uploads_cannot_regrow_but_ordered_uploads_remain_valid() -> Result<()> {
    let _ledger = memory_ledger::test_guard();
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.immediate_copies(&library)?;
    let mut dst = library.alloc_device_buffer(8, memory_ledger::TEST)?;
    assert!(library.copy_h2d(CuteafdDeviceBuffer { bytes: 1, ..dst }, &[1, 2]).is_err());
    assert!(library.sync_h2d_staging_buffer()?.is_none());
    library.copy_h2d(dst, &[1; 8])?;
    assert_eq!(library.seal_sync_h2d_staging()?, 8);
    assert!(library.sync_h2d_staging_buffer()?.is_none());
    assert!(library.copy_h2d(dst, &[2]).unwrap_err().to_string().contains("sealed after startup"));
    assert!(library.sync_h2d_staging_buffer()?.is_none());
    assert_eq!(library.release_sync_h2d_staging()?, 0);
    assert!(library.copy_h2d(dst, &[3]).is_err());
    library.copy_h2d(dst, &[])?;
    let stream = 1usize as *mut c_void;
    // SAFETY: CPU fixture owns the destination and accepts this synthetic stream.
    unsafe { library.copy_h2d_ordered(dst, &[4; 8], stream)?; }
    library.release_ordered_h2d_staging()?;
    let mut output = [0; 8];
    library.copy_d2h_quiescent(&mut output, dst)?;
    assert_eq!(output, [4; 8]);
    library.free_device_buffer(&mut dst)?;
    Ok(())
}

#[test]
fn small_graph_capture_is_typed_and_keeps_native_node_count() -> Result<()> {
    let fixture = native_library_lifetime_fixture::Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_capture(&library, CUTEAFD_STATUS_GRAPH_TOO_SMALL)?;
    // SAFETY: the CPU fake has no stream or device work.
    let error = unsafe { library.cuda_graph_end_capture_topology(std::ptr::null_mut()) }.unwrap_err();
    assert_eq!(error.downcast_ref::<SmallGraphCapture>(), Some(&SmallGraphCapture { nodes: 2 }));
    assert!(is_small_graph(&error));
    assert!(error.downcast_ref::<NativeStatusError>().is_none());
    Ok(())
}

#[test]
fn explicit_unsafe_build_root_override_is_refused() -> Result<()> {
    const CHILD: &str = "CUTEAFD_UNSAFE_BUILD_ROOT_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let empty_home = tempfile::tempdir_in("/tmp")?;
        let output = std::process::Command::new(std::env::current_exe()?)
            .args([
                "native_library_lifetime::explicit_unsafe_build_root_override_is_refused",
                "--exact",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("HOME", empty_home.path())
            .env("CUTEAFD_BUILD_ROOT", "/mnt/scratch")
            .env_remove("CUTEAFD_CACHE_ROOT")
            .env_remove("PEERSWARM_CACHES")
            .output()?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        anyhow::ensure!(
            output.status.success() && stdout.contains("1 passed; 0 failed"),
            "isolated unsafe-override check failed: {stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return Ok(());
    }
    assert!(
        cuteafd_core::paths::allowed_build_roots().is_empty(),
        "explicit CUTEAFD_BUILD_ROOT=/mnt/scratch must be excluded from allowed_build_roots"
    );
    let error = Fixture::build_in(std::path::Path::new("/mnt/scratch/fixture-override"))
        .err()
        .context("CUTEAFD_BUILD_ROOT=/mnt/scratch must fail closed")?;
    assert!(error.to_string().contains("no existing safe CuteAFD builds root found"), "{error:#}");
    Ok(())
}

#[test]
fn carveout_device_buffer_rounds_range_tracks_ledger_and_frees_whole_slices() -> Result<()> {
    // Reads process-wide `memory_ledger::snapshot().total(Space::Device, 0)` and `carveout_pad(0)`;
    // isolate from sibling tests under `cargo test` that allocate without holding `memory_ledger::test_guard()`.
    const CHILD: &str = "CUTEAFD_CARVEOUT_ROUNDING_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe()?)
            .args([
                "native_library_lifetime::carveout_device_buffer_rounds_range_tracks_ledger_and_frees_whole_slices",
                "--exact",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        anyhow::ensure!(
            output.status.success() && stdout.contains("1 passed; 0 failed"),
            "isolated carveout rounding check failed: {stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return Ok(());
    }
    use std::os::fd::{FromRawFd, OwnedFd};
    let _ledger_guard = memory_ledger::test_guard();
    let _attic_guard = attic::test_guard();
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    let tag = memory_ledger::tag(memory_ledger::MemoryKind::Experts, "experts/spark-test");
    let slice = attic::SLICE_BYTES as usize;

    let make_lease = |parts: &[u64]| -> Result<attic::Lease> {
        let mut fds = [0i32; 2];
        // SAFETY: socketpair writes two fresh descriptors.
        anyhow::ensure!(unsafe { libc::socketpair(libc::AF_UNIX, libc::SOCK_SEQPACKET, 0, fds.as_mut_ptr()) } == 0);
        // SAFETY: both descriptors are fresh and owned here.
        let (client_fd, _peer) = unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) };
        let client = attic::Client::from_socket(client_fd, "attic_0123456789abcdef01234567".into())?;
        let parts = parts.iter().map(|&bytes| -> Result<_> {
            Ok((OwnedFd::from(std::fs::File::open("/dev/null")?), bytes))
        }).collect::<Result<Vec<_>>>()?;
        Ok(attic::lease_for_test(client, "0.1.7", parts))
    };

    // 1. Half-slice Spark arena (37,443,600,384 B = 17,854.5 slices, 1 MiB remainder) split across
    //    carveout + ordinary tail: native reserves/maps/frees rounded range while caller sees logical bytes.
    let before = memory_ledger::snapshot();
    let arena = 37_443_600_384usize;
    let expected_range = 37_444_648_960usize;
    let expected_pad = expected_range - arena;
    let carveout = 2_143_289_344usize;
    let lease = make_lease(&[carveout as u64])?;
    let (mut buf, tail) = library.alloc_carveout_device_buffer(arena, &lease, tag)?;
    assert_eq!(buf.bytes, arena);
    assert_eq!(buf.flags & DEVICE_BUFFER_FLAG_CARVEOUT, DEVICE_BUFFER_FLAG_CARVEOUT);
    assert_eq!(tail, expected_range - carveout);
    assert_eq!(fixture.carveout_stats(&library)?, (expected_range, carveout, tail, 0, 1));
    let during = memory_ledger::snapshot();
    assert_eq!(during.total(memory_ledger::Space::Carveout, 0) - before.total(memory_ledger::Space::Carveout, 0), carveout);
    assert_eq!(during.total(memory_ledger::Space::Device, 0) - before.total(memory_ledger::Space::Device, 0), tail);
    assert_eq!(during.carveout_pad(0) - before.carveout_pad(0), expected_pad);
    // Contiguous layout in ledger: carveout at base, tail immediately at base + carveout.
    let base = buf.ptr as usize;
    let live = memory_ledger::allocations();
    assert!(live.iter().any(|r| r.key.space == memory_ledger::Space::Carveout && r.address == base && r.bytes == carveout));
    assert!(live.iter().any(|r| r.key.space == memory_ledger::Space::Device && r.address == base + carveout && r.bytes == tail && r.key.tag == tag));
    // Failed free must NOT prematurely drop CARVEOUT_TAILS or ledger entries; retry frees everything.
    fixture.configure_carveout(&library, 0, 1, false)?;
    assert!(library.free_device_buffer(&mut buf).is_err());
    assert_eq!(fixture.carveout_stats(&library)?.4, 1);
    assert_eq!(memory_ledger::snapshot().total(memory_ledger::Space::Device, 0) - before.total(memory_ledger::Space::Device, 0), tail);
    assert_eq!(memory_ledger::snapshot().carveout_pad(0) - before.carveout_pad(0), expected_pad);
    library.free_device_buffer(&mut buf)?;
    assert_eq!(fixture.carveout_stats(&library)?, (expected_range, carveout, tail, expected_range, 0));
    let after = memory_ledger::snapshot();
    assert_eq!(after.total(memory_ledger::Space::Carveout, 0), before.total(memory_ledger::Space::Carveout, 0));
    assert_eq!(after.total(memory_ledger::Space::Device, 0), before.total(memory_ledger::Space::Device, 0));
    assert_eq!(after.carveout_pad(0), before.carveout_pad(0));

    // 2. Exact 2 MiB-aligned arena (79,974,891,520 B): zero pad, no double rounding.
    let aligned = 79_974_891_520usize;
    let (mut buf, tail) = library.alloc_carveout_device_buffer(aligned, &lease, tag)?;
    assert_eq!(buf.bytes, aligned);
    assert_eq!(tail, aligned - carveout);
    assert_eq!(memory_ledger::snapshot().carveout_pad(0) - before.carveout_pad(0), 0);
    library.free_device_buffer(&mut buf)?;
    assert_eq!(fixture.carveout_stats(&library)?, (aligned, carveout, aligned - carveout, aligned, 0));

    // 3. Tail rounds up past carveout_available (arena = carveout + 1 B -> range = carveout + 2 MiB, tail = 2 MiB).
    let (mut buf, tail) = library.alloc_carveout_device_buffer(carveout + 1, &lease, tag)?;
    assert_eq!(buf.bytes, carveout + 1);
    assert_eq!(tail, slice);
    assert_eq!(memory_ledger::snapshot().carveout_pad(0) - before.carveout_pad(0), slice - 1);
    library.free_device_buffer(&mut buf)?;
    assert_eq!(fixture.carveout_stats(&library)?.3, carveout + slice);

    // 4. Exact full carveout (tail == 0, pad == 0) AND rounded full carveout (bytes = carveout - 1 MiB, tail == 0, pad == 1 MiB).
    for (bytes, expected_pad) in [(carveout, 0usize), (carveout - (1 << 20), 1 << 20)] {
        let (mut buf, tail) = library.alloc_carveout_device_buffer(bytes, &lease, tag)?;
        assert_eq!((buf.bytes, tail), (bytes, 0));
        let snap = memory_ledger::snapshot();
        assert_eq!(snap.total(memory_ledger::Space::Carveout, 0) - before.total(memory_ledger::Space::Carveout, 0), carveout);
        assert_eq!(snap.total(memory_ledger::Space::Device, 0), before.total(memory_ledger::Space::Device, 0));
        assert_eq!(snap.carveout_pad(0) - before.carveout_pad(0), expected_pad);
        library.free_device_buffer(&mut buf)?;
        assert_eq!(fixture.carveout_stats(&library)?.3, carveout);
        assert_eq!(memory_ledger::snapshot().carveout_pad(0), before.carveout_pad(0));
    }

    // 5. Sub-2 MiB arena: fits 1-slice (2 MiB) lease with tail == 0, pad == 1 MiB; rejects 4 MiB lease.
    let one_slice = make_lease(&[slice as u64])?;
    let two_slices = make_lease(&[(2 * slice) as u64])?;
    let (mut buf, tail) = library.alloc_carveout_device_buffer(1 << 20, &one_slice, tag)?;
    assert_eq!((buf.bytes, tail), (1 << 20, 0));
    assert_eq!(memory_ledger::snapshot().carveout_pad(0) - before.carveout_pad(0), 1 << 20);
    library.free_device_buffer(&mut buf)?;
    assert!(library.alloc_carveout_device_buffer(1 << 20, &two_slices, tag).is_err());

    // 6. Zero size, empty lease, unaligned part, usize::MAX overflow, and bad native tail return all fail cleanly with zero leaks.
    assert!(library.alloc_carveout_device_buffer(0, &one_slice, tag).is_err());
    assert!(library.alloc_carveout_device_buffer(usize::MAX, &one_slice, tag).is_err());
    let empty_lease = make_lease(&[])?;
    assert!(library.alloc_carveout_device_buffer(slice, &empty_lease, tag).is_err());
    let unaligned_lease = make_lease(&[1 << 20])?;
    assert!(library.alloc_carveout_device_buffer(slice, &unaligned_lease, tag).is_err());
    fixture.configure_carveout(&library, 0, 0, true)?;
    assert!(library.alloc_carveout_device_buffer(2 * slice, &one_slice, tag).is_err());
    fixture.configure_carveout(&library, 0, 0, false)?;
    assert_eq!(fixture.carveout_stats(&library)?.4, 0, "bad native reply must be freed without leak");
    let final_snap = memory_ledger::snapshot();
    assert_eq!(final_snap.total(memory_ledger::Space::Carveout, 0), before.total(memory_ledger::Space::Carveout, 0));
    assert_eq!(final_snap.total(memory_ledger::Space::Device, 0), before.total(memory_ledger::Space::Device, 0));
    assert_eq!(final_snap.carveout_pad(0), before.carveout_pad(0));
    Ok(())
}

#[test]
fn free_device_buffer_preserves_recycled_address_and_restores_on_failure() -> Result<()> {
    let _ledger = memory_ledger::test_guard();
    use memory_ledger::{AllocationAudit, AllocationEvent, FailureSnapshot, Space, Tag};
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    // SAFETY: private CPU fixture symbol enabling single-slot address recycling.
    unsafe { library.lib.get::<unsafe extern "C" fn()>(b"fixture_reuse_device_storage")?(); }
    let tag_old = Tag::workspace("fixture/dev-race-old");
    let tag_new = Tag::weights("fixture/dev-race-new");
    let before = memory_ledger::snapshot().total(Space::Device, 0);
    let audit = AllocationAudit::begin();

    let mut old_buf = library.alloc_device_buffer(64, tag_old)?;
    let addr = old_buf.ptr as usize;
    assert_eq!(memory_ledger::snapshot().total(Space::Device, 0), before + 64);

    // 1. Failed native free must restore the ledger entry (including in FailureSnapshot)
    //    without spending a detailed OOM report spool.
    fixture.configure_free_hooks(&library, 1, 0, None, std::ptr::null_mut())?;
    let err = library.free_device_buffer(&mut old_buf).unwrap_err();
    assert_eq!(err.downcast_ref::<NativeStatusError>().unwrap().status, CUTEAFD_STATUS_INTERNAL_ERROR);
    let failed_snap = err.downcast_ref::<FailureSnapshot>().expect("FailureSnapshot attached");
    assert!(failed_snap.report.is_none(), "free failure must not spend a detailed OOM report spool");
    assert_eq!(failed_snap.ledger.total(Space::Device, 0), before + 64);
    assert_eq!(memory_ledger::snapshot().total(Space::Device, 0), before + 64);
    assert_eq!(memory_ledger::tag_of(addr), Some(tag_old));

    // 2. While `free_device_buffer` is inside native free (after backing released, before
    //    return), another allocation grabs the exact same address via `alloc_device_buffer`.
    struct HookCtx<'a> {
        library: &'a NativeLibrary,
        tag_new: Tag,
        new_buf: Option<CuteafdDeviceBuffer>,
    }
    unsafe extern "C" fn allocate_same_device_addr(freed: usize, ctx: *mut c_void) {
        // SAFETY: ctx points to live local HookCtx during synchronous free_device_buffer().
        let ctx = unsafe { &mut *(ctx as *mut HookCtx<'_>) };
        let recycled = ctx.library.alloc_device_buffer(192, ctx.tag_new)
            .expect("recycled alloc_device_buffer must succeed once backing is released");
        assert_eq!(recycled.ptr as usize, freed, "fixture must recycle the exact freed address");
        ctx.new_buf = Some(recycled);
    }
    let mut ctx = HookCtx { library: &library, tag_new, new_buf: None };
    fixture.configure_free_hooks(
        &library,
        0,
        0,
        Some(allocate_same_device_addr),
        (&mut ctx as *mut HookCtx<'_>).cast(),
    )?;
    library.free_device_buffer(&mut old_buf)?;
    fixture.configure_free_hooks(&library, 0, 0, None, std::ptr::null_mut())?;

    let mut new_buf = ctx.new_buf.expect("free hook must have allocated recycled buffer");
    assert_eq!(new_buf.ptr as usize, addr);
    assert_eq!(memory_ledger::snapshot().total(Space::Device, 0), before + 192);
    assert_eq!(memory_ledger::tag_of(addr), Some(tag_new));

    library.free_device_buffer(&mut new_buf)?;
    assert_eq!(memory_ledger::snapshot().total(Space::Device, 0), before);

    let history = audit.finish();
    let events = history.events.into_iter().filter(|e| match e {
        AllocationEvent::Allocated(r)
        | AllocationEvent::Freed(r)
        | AllocationEvent::Enriched(r)
        | AllocationEvent::UnobservedRelease(r) => r.address == addr,
    }).collect::<Vec<_>>();
    assert!(!events.iter().any(|e| matches!(e, AllocationEvent::UnobservedRelease(_))));
    let summary = events.iter().map(|e| match e {
        AllocationEvent::Allocated(r) => ("alloc", r.bytes, r.key.tag),
        AllocationEvent::Freed(r) => ("free", r.bytes, r.key.tag),
        AllocationEvent::Enriched(r) => ("enrich", r.bytes, r.key.tag),
        AllocationEvent::UnobservedRelease(r) => ("unobserved", r.bytes, r.key.tag),
    }).collect::<Vec<_>>();
    assert_eq!(
        summary,
        vec![
            ("alloc", 64, tag_old),
            ("free", 64, tag_old),
            ("alloc", 192, tag_new),
            ("free", 192, tag_new),
        ]
    );
    Ok(())
}

#[test]
fn free_host_buffer_preserves_recycled_address_and_restores_on_failure() -> Result<()> {
    let _ledger = memory_ledger::test_guard();
    use memory_ledger::{AllocationAudit, AllocationEvent, FailureSnapshot, Space, Tag};
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    let tag_old = Tag::staging("fixture/host-race-old");
    let tag_new = Tag::staging("fixture/host-race-new");
    let before = memory_ledger::current_bytes(Space::Pinned, -1);
    let audit = AllocationAudit::begin();

    let mut host = library.alloc_host_buffer(512, tag_old)?;
    let addr = host.ptr as usize;
    assert_eq!(memory_ledger::current_bytes(Space::Pinned, -1), before + 512);

    // 1. Failed host free restores the ledger entry and attaches accurate FailureSnapshot
    //    without spending a detailed OOM report spool.
    fixture.configure_free_hooks(&library, 0, 1, None, std::ptr::null_mut())?;
    let err = library.free_host_buffer(&mut host).unwrap_err();
    assert_eq!(err.downcast_ref::<NativeStatusError>().unwrap().status, CUTEAFD_STATUS_INTERNAL_ERROR);
    let failed_snap = err.downcast_ref::<FailureSnapshot>().expect("FailureSnapshot attached");
    assert!(failed_snap.report.is_none(), "free failure must not spend a detailed OOM report spool");
    assert_eq!(failed_snap.ledger.total(Space::Pinned, -1), before + 512);
    assert_eq!(memory_ledger::current_bytes(Space::Pinned, -1), before + 512);
    assert_eq!(memory_ledger::tag_of(addr), Some(tag_old));

    // 2. Inject a live allocation at the exact same address during native host free.
    struct HostHookCtx {
        tag_new: Tag,
        recycled_addr: usize,
    }
    unsafe extern "C" fn recycle_host_addr(freed: usize, ctx: *mut c_void) {
        // SAFETY: ctx points to live local HostHookCtx during synchronous free_host_buffer().
        let ctx = unsafe { &mut *(ctx as *mut HostHookCtx) };
        memory_ledger::record_tagged(Space::Pinned, -1, freed, 1536, ctx.tag_new);
        ctx.recycled_addr = freed;
    }
    let mut ctx = HostHookCtx { tag_new, recycled_addr: 0 };
    fixture.configure_free_hooks(
        &library,
        0,
        0,
        Some(recycle_host_addr),
        (&mut ctx as *mut HostHookCtx).cast(),
    )?;
    library.free_host_buffer(&mut host)?;
    fixture.configure_free_hooks(&library, 0, 0, None, std::ptr::null_mut())?;

    assert_eq!(ctx.recycled_addr, addr);
    assert_eq!(memory_ledger::current_bytes(Space::Pinned, -1), before + 1536);
    assert_eq!(memory_ledger::tag_of(addr), Some(tag_new));

    memory_ledger::record_released(addr);
    assert_eq!(memory_ledger::current_bytes(Space::Pinned, -1), before);

    let history = audit.finish();
    let events = history.events.into_iter().filter(|e| match e {
        AllocationEvent::Allocated(r)
        | AllocationEvent::Freed(r)
        | AllocationEvent::Enriched(r)
        | AllocationEvent::UnobservedRelease(r) => r.address == addr,
    }).collect::<Vec<_>>();
    assert!(!events.iter().any(|e| matches!(e, AllocationEvent::UnobservedRelease(_))));
    assert_eq!(events.len(), 4);
    Ok(())
}

#[test]
fn rdma_rc_endpoint_destroy_preserves_recycled_ring_address_and_restores_on_failure() -> Result<()> {
    let _ledger = memory_ledger::test_guard();
    use memory_ledger::{Space, Tag};
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    let info = library.rdma_rc_endpoint_create_on_gid_with_buffer_flags(
        "fixture", 1, 0, 17, 64, 64, 512, 768, 2, 2, 1,
        CUTEAFD_HOST_BUFFER_FLAG_NONE,
    )?;
    let send_view = library.rdma_rc_endpoint_buffer_view(info.handle, false)?;
    let send_addr = send_view.host_ptr as usize;

    // 1. Failed destroy keeps both endpoint rings in the ledger.
    fixture.configure_endpoint_failures(&library, 0, 1)?;
    assert!(library.rdma_rc_endpoint_destroy(info.handle).is_err());
    assert_eq!(
        memory_ledger::allocations().iter().filter(|r| r.endpoint == Some(info.handle as usize)).count(),
        2
    );
    fixture.configure_endpoint_failures(&library, 0, 0)?;

    // 2. While destroy is releasing the endpoint, inject a new live allocation at
    //    the recycled send-ring address under the same handle (modeling handle + ring reuse).
    struct EndpointRecycleCtx {
        handle: usize,
        recycled_addr: usize,
    }
    unsafe extern "C" fn recycle_endpoint_ring(freed_send: usize, ctx: *mut c_void) {
        // SAFETY: ctx points to live local EndpointRecycleCtx during synchronous destroy().
        let ctx = unsafe { &mut *(ctx as *mut EndpointRecycleCtx) };
        memory_ledger::record_endpoint_alloc(
            Space::Host,
            freed_send,
            2048,
            ctx.handle,
            Tag::transport("fixture/recycled-ring"),
        );
        ctx.recycled_addr = freed_send;
    }
    let mut ctx = EndpointRecycleCtx { handle: info.handle as usize, recycled_addr: 0 };
    fixture.configure_free_hooks(
        &library,
        0,
        0,
        Some(recycle_endpoint_ring),
        (&mut ctx as *mut EndpointRecycleCtx).cast(),
    )?;
    library.rdma_rc_endpoint_destroy(info.handle)?;
    fixture.configure_free_hooks(&library, 0, 0, None, std::ptr::null_mut())?;

    assert_eq!(ctx.recycled_addr, send_addr);
    let live_recycled = memory_ledger::allocations().into_iter()
        .find(|r| r.address == send_addr)
        .expect("recycled ring entry must survive endpoint destroy");
    assert_eq!(live_recycled.bytes, 2048);
    assert_eq!(live_recycled.endpoint, Some(info.handle as usize));
    memory_ledger::record_endpoint_free(info.handle as usize);
    assert!(!memory_ledger::allocations().iter().any(|r| r.address == send_addr));
    Ok(())
}

#[test]
fn native_tracked_free_and_host_free_preserve_recycled_address_and_restore_on_failure() -> Result<()> {
    let _ledger = memory_ledger::test_guard();
    use memory_ledger::{AllocationAudit, AllocationEvent, Space, Tag};
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    type TrackedAllocFn = unsafe extern "C" fn(usize, i32, *mut *mut c_void) -> i32;
    type TrackedFreeFn = unsafe extern "C" fn(
        *mut c_void,
        i32,
        Option<unsafe extern "C" fn(usize, *mut c_void)>,
        *mut c_void,
    ) -> i32;
    type TrackedMallocFn = unsafe extern "C" fn(usize) -> *mut c_void;
    type TrackedHostFreeFn = unsafe extern "C" fn(*mut c_void);

    // SAFETY: CPU fixture exports exercising the real C++ memory_failure.h macros.
    let (alloc_ptr, free_ptr, malloc_ptr, host_free_ptr) = unsafe {
        (
            *library.lib.get::<TrackedAllocFn>(b"fixture_tracked_alloc_ptr")?,
            *library.lib.get::<TrackedFreeFn>(b"fixture_tracked_free_ptr")?,
            *library.lib.get::<TrackedMallocFn>(b"fixture_tracked_malloc_ptr")?,
            *library.lib.get::<TrackedHostFreeFn>(b"fixture_tracked_host_free_ptr")?,
        )
    };

    let audit = AllocationAudit::begin();
    let mut raw_ptr: *mut c_void = std::ptr::null_mut();
    // Space 1 == Space::Pinned (device = -1, works cleanly without CUDA runtime queries).
    let status = unsafe { alloc_ptr(512, 1, &mut raw_ptr) };
    assert_eq!(status, 0);
    let addr = raw_ptr as usize;
    assert_ne!(addr, 0);
    let before = memory_ledger::current_bytes(Space::Pinned, -1);
    assert_eq!(memory_ledger::tag_of(addr), Some(Tag::workspace("fixture/native-tracked")));

    // 1. Failing CUTEAFD_TRACK_FREE restores the ledger entry with zero Freed events.
    let fail_status = unsafe { free_ptr(raw_ptr, 1, None, std::ptr::null_mut()) };
    assert_eq!(fail_status, 1);
    assert_eq!(memory_ledger::current_bytes(Space::Pinned, -1), before);
    assert_eq!(memory_ledger::tag_of(addr), Some(Tag::workspace("fixture/native-tracked")));

    // 2. Succeeding CUTEAFD_TRACK_FREE with a recycled allocation injected inside `call()`
    //    preserves the recycled allocation intact and keeps causal audit ordering.
    let tag_recycled = Tag::workspace("fixture/native-tracked-recycled");
    unsafe extern "C" fn recycle_native_addr(freed: usize, ctx: *mut c_void) {
        // SAFETY: ctx points to live Tag local during synchronous fixture_tracked_free_ptr().
        let tag = unsafe { *(ctx as *const Tag) };
        memory_ledger::record_tagged(Space::Pinned, -1, freed, 2048, tag);
    }
    let mut tag_ctx = tag_recycled;
    let ok_status = unsafe {
        free_ptr(raw_ptr, 0, Some(recycle_native_addr), (&mut tag_ctx as *mut Tag).cast())
    };
    assert_eq!(ok_status, 0);
    assert_eq!(memory_ledger::current_bytes(Space::Pinned, -1), before - 512 + 2048);
    assert_eq!(memory_ledger::tag_of(addr), Some(tag_recycled));

    memory_ledger::record_released(addr);
    assert_eq!(memory_ledger::current_bytes(Space::Pinned, -1), before - 512);

    // 3. CUTEAFD_TRACK_MALLOC + CUTEAFD_HOST_FREE tracks and retires cleanly.
    let host_before = memory_ledger::current_bytes(Space::Host, -1);
    let host_ptr = unsafe { malloc_ptr(256) };
    assert!(!host_ptr.is_null());
    let host_addr = host_ptr as usize;
    assert_eq!(memory_ledger::current_bytes(Space::Host, -1), host_before + 256);
    assert_eq!(memory_ledger::tag_of(host_addr), Some(Tag::transport("fixture/native-host")));
    unsafe { host_free_ptr(host_ptr); }
    assert_eq!(memory_ledger::current_bytes(Space::Host, -1), host_before);
    assert_eq!(memory_ledger::tag_of(host_addr), None);

    let history = audit.finish();
    let tracked_events = history.events.into_iter().filter(|e| match e {
        AllocationEvent::Allocated(r)
        | AllocationEvent::Freed(r)
        | AllocationEvent::Enriched(r)
        | AllocationEvent::UnobservedRelease(r) => r.address == addr,
    }).collect::<Vec<_>>();
    assert!(!tracked_events.iter().any(|e| matches!(e, AllocationEvent::UnobservedRelease(_))));
    let summary = tracked_events.iter().map(|e| match e {
        AllocationEvent::Allocated(r) => ("alloc", r.bytes),
        AllocationEvent::Freed(r) => ("free", r.bytes),
        AllocationEvent::Enriched(r) => ("enrich", r.bytes),
        AllocationEvent::UnobservedRelease(r) => ("unobserved", r.bytes),
    }).collect::<Vec<_>>();
    assert_eq!(summary, vec![("alloc", 512), ("free", 512), ("alloc", 2048), ("free", 2048)]);
    Ok(())
}

#[test]
fn free_carveout_buffer_preserves_recycled_base_and_tail_and_restores_on_failure() -> Result<()> {
    use std::os::fd::{FromRawFd, OwnedFd};
    use memory_ledger::{AllocationAudit, AllocationEvent, FailureSnapshot, MemoryKind, Space, Tag};
    let _ledger = memory_ledger::test_guard();
    let _attic = attic::test_guard();
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;

    let slice = attic::SLICE_BYTES as usize;
    let carveout = slice;
    let arena = slice + (1 << 20);
    let expected_range = 2 * slice;
    let expected_tail = expected_range - carveout;
    let expected_pad = expected_range - arena;

    let mut fds = [0i32; 2];
    // SAFETY: socketpair writes two fresh descriptors.
    anyhow::ensure!(unsafe { libc::socketpair(libc::AF_UNIX, libc::SOCK_SEQPACKET, 0, fds.as_mut_ptr()) } == 0);
    // SAFETY: both descriptors are fresh and owned here.
    let (client_fd, _peer) = unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) };
    let client = attic::Client::from_socket(client_fd, "attic_0123456789abcdef01234567".into())?;
    let lease = attic::lease_for_test(
        client,
        "0.1.7",
        vec![(OwnedFd::from(std::fs::File::open("/dev/null")?), carveout as u64)],
    );

    let tag_old_tail = memory_ledger::tag(MemoryKind::Experts, "fixture/carveout-tail-old");
    let tag_carveout = memory_ledger::tag(MemoryKind::Experts, "experts/spark-carveout");
    let tag_new_base = Tag::workspace("fixture/carveout-base-recycled");
    let tag_new_tail = Tag::workspace("fixture/carveout-tail-recycled");
    let before_carveout = memory_ledger::current_bytes(Space::Carveout, 0);
    let before_device = memory_ledger::current_bytes(Space::Device, 0);
    let before_pad = memory_ledger::snapshot().carveout_pad(0);
    let audit = AllocationAudit::begin();

    let (mut buf, tail) = library.alloc_carveout_device_buffer(arena, &lease, tag_old_tail)?;
    assert_eq!(tail, expected_tail);
    let base = buf.ptr as usize;
    let tail_addr = base + carveout;
    assert_eq!(memory_ledger::current_bytes(Space::Carveout, 0), before_carveout + carveout);
    assert_eq!(memory_ledger::current_bytes(Space::Device, 0), before_device + expected_tail);
    assert_eq!(memory_ledger::snapshot().carveout_pad(0), before_pad + expected_pad);
    assert_eq!(memory_ledger::tag_of(base), Some(tag_carveout));
    assert_eq!(memory_ledger::tag_of(tail_addr), Some(tag_old_tail));

    // 1. Failed carveout free must restore base, tail, carveout pad, and CARVEOUT_TAILS
    //    without spending a detailed OOM report spool.
    fixture.configure_carveout(&library, 0, 1, false)?;
    let err = library.free_device_buffer(&mut buf).unwrap_err();
    assert_eq!(err.downcast_ref::<NativeStatusError>().unwrap().status, CUTEAFD_STATUS_INTERNAL_ERROR);
    let failed_snap = err.downcast_ref::<FailureSnapshot>().expect("FailureSnapshot attached");
    assert!(failed_snap.report.is_none(), "free failure must not spend a detailed OOM report spool");
    assert_eq!(failed_snap.ledger.total(Space::Carveout, 0), before_carveout + carveout);
    assert_eq!(failed_snap.ledger.total(Space::Device, 0), before_device + expected_tail);
    assert_eq!(failed_snap.ledger.carveout_pad(0), before_pad + expected_pad);
    assert_eq!(memory_ledger::current_bytes(Space::Carveout, 0), before_carveout + carveout);
    assert_eq!(memory_ledger::current_bytes(Space::Device, 0), before_device + expected_tail);
    assert_eq!(memory_ledger::snapshot().carveout_pad(0), before_pad + expected_pad);
    assert_eq!(memory_ledger::tag_of(base), Some(tag_carveout));
    assert_eq!(memory_ledger::tag_of(tail_addr), Some(tag_old_tail));

    // 2. While native carveout free is in flight, verify totals/pad stay counted until reuse,
    //    then recycle BOTH `base` and `tail_addr` and confirm both recycled entries survive.
    struct CarveoutHookCtx {
        carveout: usize,
        tail: usize,
        pad: usize,
        before_carveout: usize,
        before_device: usize,
        before_pad: usize,
        tag_new_base: Tag,
        tag_new_tail: Tag,
        recycled_base_bytes: usize,
        recycled_tail_bytes: usize,
        hook_ran: bool,
    }
    unsafe extern "C" fn recycle_carveout_base_and_tail(freed_base: usize, ctx: *mut c_void) {
        // SAFETY: ctx points to live local CarveoutHookCtx during synchronous free_device_buffer().
        let ctx = unsafe { &mut *(ctx as *mut CarveoutHookCtx) };
        assert_eq!(memory_ledger::current_bytes(Space::Carveout, 0), ctx.before_carveout + ctx.carveout);
        assert_eq!(memory_ledger::current_bytes(Space::Device, 0), ctx.before_device + ctx.tail);
        assert_eq!(memory_ledger::snapshot().carveout_pad(0), ctx.before_pad + ctx.pad);
        memory_ledger::record_tagged(Space::Device, 0, freed_base, ctx.recycled_base_bytes, ctx.tag_new_base);
        memory_ledger::record_tagged(
            Space::Device,
            0,
            freed_base + ctx.carveout,
            ctx.recycled_tail_bytes,
            ctx.tag_new_tail,
        );
        ctx.hook_ran = true;
    }
    let recycled_base_bytes = 128 << 10;
    let recycled_tail_bytes = 256 << 10;
    let mut ctx = CarveoutHookCtx {
        carveout,
        tail: expected_tail,
        pad: expected_pad,
        before_carveout,
        before_device,
        before_pad,
        tag_new_base,
        tag_new_tail,
        recycled_base_bytes,
        recycled_tail_bytes,
        hook_ran: false,
    };
    fixture.configure_free_hooks(
        &library,
        0,
        0,
        Some(recycle_carveout_base_and_tail),
        (&mut ctx as *mut CarveoutHookCtx).cast(),
    )?;
    library.free_device_buffer(&mut buf)?;
    fixture.configure_free_hooks(&library, 0, 0, None, std::ptr::null_mut())?;

    assert!(ctx.hook_ran);
    assert_eq!(memory_ledger::current_bytes(Space::Carveout, 0), before_carveout);
    assert_eq!(memory_ledger::snapshot().carveout_pad(0), before_pad);
    assert_eq!(
        memory_ledger::current_bytes(Space::Device, 0),
        before_device + recycled_base_bytes + recycled_tail_bytes
    );
    assert_eq!(memory_ledger::tag_of(base), Some(tag_new_base));
    assert_eq!(memory_ledger::tag_of(tail_addr), Some(tag_new_tail));

    memory_ledger::record_released(base);
    memory_ledger::record_released(tail_addr);
    assert_eq!(memory_ledger::current_bytes(Space::Device, 0), before_device);

    let history = audit.finish();
    let summarize = |addr: usize| {
        history.events.iter().filter_map(|e| match e {
            AllocationEvent::Allocated(r) if r.address == addr => Some(("alloc", r.bytes, r.key.tag)),
            AllocationEvent::Freed(r) if r.address == addr => Some(("free", r.bytes, r.key.tag)),
            AllocationEvent::Enriched(r) if r.address == addr => Some(("enrich", r.bytes, r.key.tag)),
            AllocationEvent::UnobservedRelease(r) if r.address == addr => Some(("unobserved", r.bytes, r.key.tag)),
            _ => None,
        }).collect::<Vec<_>>()
    };
    assert_eq!(
        summarize(base),
        vec![
            ("alloc", carveout, tag_carveout),
            ("free", carveout, tag_carveout),
            ("alloc", recycled_base_bytes, tag_new_base),
            ("free", recycled_base_bytes, tag_new_base),
        ]
    );
    assert_eq!(
        summarize(tail_addr),
        vec![
            ("alloc", expected_tail, tag_old_tail),
            ("free", expected_tail, tag_old_tail),
            ("alloc", recycled_tail_bytes, tag_new_tail),
            ("free", recycled_tail_bytes, tag_new_tail),
        ]
    );
    Ok(())
}

/// A C++ `thread_local` owner (such as `LinearBlas`) that releases tracked memory
/// inside its `__cxa_thread_atexit_impl` destructor after an earlier tracked free
/// on the same thread, tested on both Rust and raw `pthread_create` threads.
#[test]
fn native_tracked_free_succeeds_in_thread_local_destructor() -> Result<()> {
    use memory_ledger::{AllocationAudit, AllocationEvent, Space};
    let _ledger = memory_ledger::test_guard();
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    type Alloc = unsafe extern "C" fn(usize, i32, *mut *mut c_void) -> i32;
    type Free = unsafe extern "C" fn(
        *mut c_void,
        i32,
        Option<unsafe extern "C" fn(usize, *mut c_void)>,
        *mut c_void,
    ) -> i32;
    struct Owned {
        free: Free,
        ptr: *mut c_void,
    }
    unsafe extern "C" fn destroy(owned: *mut c_void) {
        // SAFETY: registered once per thread via `__cxa_thread_atexit_impl` with a Box::into_raw pointer.
        let owned = unsafe { Box::from_raw(owned.cast::<Owned>()) };
        // SAFETY: `owned.ptr` is still live until this destructor releases it.
        let status = unsafe { (owned.free)(owned.ptr, 0, None, std::ptr::null_mut()) };
        assert_eq!(status, 0);
    }
    unsafe extern "C" {
        fn __cxa_thread_atexit_impl(
            dtor: unsafe extern "C" fn(*mut c_void),
            obj: *mut c_void,
            dso: *mut c_void,
        ) -> i32;
        static mut __dso_handle: *mut c_void;
    }
    // SAFETY: CPU fixture exports exercising the real C++ memory_failure.h macros.
    let (alloc, free) = unsafe {
        (
            *library.lib.get::<Alloc>(b"fixture_tracked_alloc_ptr")?,
            *library.lib.get::<Free>(b"fixture_tracked_free_ptr")?,
        )
    };
    let before = memory_ledger::current_bytes(Space::Pinned, -1);
    let body = move || {
        let new = || {
            let mut ptr = std::ptr::null_mut();
            // SAFETY: valid output pointer for Space::Pinned allocation on the CPU fixture.
            assert_eq!(unsafe { alloc(512, 1, &mut ptr) }, 0);
            ptr
        };
        let held = new();
        let owned = Box::into_raw(Box::new(Owned { free, ptr: held }));
        // SAFETY: registers `destroy` to run on thread exit with our owned `Owned` allocation.
        let rc = unsafe {
            __cxa_thread_atexit_impl(destroy, owned.cast(), std::ptr::addr_of_mut!(__dso_handle).cast())
        };
        assert_eq!(rc, 0);
        // The thread's first tracked free happens AFTER registering the C++ owner:
        // a destructor-bearing Rust TLS would tear down first under LIFO.
        // SAFETY: releases a newly allocated tracked pointer on the CPU fixture.
        assert_eq!(unsafe { free(new(), 0, None, std::ptr::null_mut()) }, 0);
        held as usize
    };
    let assert_balanced = |audit: AllocationAudit, held: usize, label: &str| {
        assert_eq!(memory_ledger::tag_of(held), None, "{label}: live entry leaked");
        assert!(
            !memory_ledger::allocations().iter().any(|r| r.address == held),
            "{label}: pending entry leaked"
        );
        assert_eq!(memory_ledger::current_bytes(Space::Pinned, -1), before, "{label}: bytes leaked");
        let history = audit.finish();
        let events = history.events.iter().filter(|e| match e {
            AllocationEvent::Allocated(r)
            | AllocationEvent::Freed(r)
            | AllocationEvent::Enriched(r)
            | AllocationEvent::UnobservedRelease(r) => r.address == held,
        }).collect::<Vec<_>>();
        assert!(!events.iter().any(|e| matches!(e, AllocationEvent::UnobservedRelease(_))));
        let allocs = events.iter().filter(|e| matches!(e, AllocationEvent::Allocated(_))).count();
        let frees = events.iter().filter(|e| matches!(e, AllocationEvent::Freed(_))).count();
        assert_eq!((allocs, frees), (1, 1), "{label}: TLS destructor must balance alloc/free for {held:#x}");
    };

    // 1. Rust-spawned thread.
    let audit_rust = AllocationAudit::begin();
    let held_rust = std::thread::spawn(body).join().unwrap();
    assert_balanced(audit_rust, held_rust, "rust thread");

    // 2. Native pthread not started by Rust's thread runtime.
    extern "C" fn raw_thread(arg: *mut c_void) -> *mut c_void {
        // SAFETY: `arg` was created via `Box::into_raw` below and is consumed once here.
        let body = unsafe { Box::from_raw(arg.cast::<Box<dyn FnOnce() -> usize>>()) };
        body() as *mut c_void
    }
    let audit_raw = AllocationAudit::begin();
    let arg = Box::into_raw(Box::new(Box::new(body) as Box<dyn FnOnce() -> usize>));
    let (mut thread, mut out) = (0 as libc::pthread_t, std::ptr::null_mut());
    // SAFETY: `thread` and `out` are valid stack locals; `raw_thread` consumes `arg`.
    unsafe {
        assert_eq!(libc::pthread_create(&mut thread, std::ptr::null(), raw_thread, arg.cast()), 0);
        assert_eq!(libc::pthread_join(thread, &mut out), 0);
    }
    assert_balanced(audit_raw, out as usize, "raw pthread");
    Ok(())
}

#[test]
fn native_tracked_host_free_preserves_recycled_address() -> Result<()> {
    use memory_ledger::{AllocationAudit, AllocationEvent, Space, Tag};
    let _ledger = memory_ledger::test_guard();
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    type TrackedMallocFn = unsafe extern "C" fn(usize) -> *mut c_void;
    type TrackedHostFreeHookFn = unsafe extern "C" fn(
        *mut c_void,
        Option<unsafe extern "C" fn(usize, *mut c_void)>,
        *mut c_void,
    );
    // SAFETY: CPU fixture exports exercising cuteafd_tracked_malloc and cuteafd_tracked_host_free_with.
    let (malloc_ptr, host_free_hook) = unsafe {
        (
            *library.lib.get::<TrackedMallocFn>(b"fixture_tracked_malloc_ptr")?,
            *library.lib.get::<TrackedHostFreeHookFn>(b"fixture_tracked_host_free_with_hook")?,
        )
    };
    let tag_old = Tag::transport("fixture/native-host");
    let tag_new = Tag::transport("fixture/native-host-recycled");
    let before = memory_ledger::current_bytes(Space::Host, -1);
    let audit = AllocationAudit::begin();

    let ptr = unsafe { malloc_ptr(256) };
    assert!(!ptr.is_null());
    let addr = ptr as usize;
    assert_eq!(memory_ledger::current_bytes(Space::Host, -1), before + 256);
    assert_eq!(memory_ledger::tag_of(addr), Some(tag_old));

    struct HostRecycleCtx {
        tag_new: Tag,
        before: usize,
        hook_ran: bool,
    }
    unsafe extern "C" fn recycle_host_ptr(freed: usize, ctx: *mut c_void) {
        // SAFETY: ctx points to live local HostRecycleCtx during synchronous host_free_hook().
        let ctx = unsafe { &mut *(ctx as *mut HostRecycleCtx) };
        // RELEASED must have already fired BEFORE ::free(ptr) made `freed` recyclable.
        assert_eq!(memory_ledger::tag_of(freed), None);
        assert_eq!(memory_ledger::current_bytes(Space::Host, -1), ctx.before);
        memory_ledger::record_tagged(Space::Host, -1, freed, 1024, ctx.tag_new);
        ctx.hook_ran = true;
    }
    let mut ctx = HostRecycleCtx { tag_new, before, hook_ran: false };
    // SAFETY: `ptr` was allocated by `fixture_tracked_malloc_ptr`; `ctx` lives through the call.
    unsafe { host_free_hook(ptr, Some(recycle_host_ptr), (&mut ctx as *mut HostRecycleCtx).cast()); }

    assert!(ctx.hook_ran);
    assert_eq!(memory_ledger::current_bytes(Space::Host, -1), before + 1024);
    assert_eq!(memory_ledger::tag_of(addr), Some(tag_new));

    memory_ledger::record_released(addr);
    assert_eq!(memory_ledger::current_bytes(Space::Host, -1), before);

    let history = audit.finish();
    let summary = history.events.iter().filter_map(|e| match e {
        AllocationEvent::Allocated(r) if r.address == addr => Some(("alloc", r.bytes, r.key.tag)),
        AllocationEvent::Freed(r) if r.address == addr => Some(("free", r.bytes, r.key.tag)),
        AllocationEvent::Enriched(r) if r.address == addr => Some(("enrich", r.bytes, r.key.tag)),
        AllocationEvent::UnobservedRelease(r) if r.address == addr => Some(("unobserved", r.bytes, r.key.tag)),
        _ => None,
    }).collect::<Vec<_>>();
    assert_eq!(
        summary,
        vec![
            ("alloc", 256, tag_old),
            ("free", 256, tag_old),
            ("alloc", 1024, tag_new),
            ("free", 1024, tag_new),
        ]
    );
    Ok(())
}

#[test]
fn sync_h2d_staging_release_preserves_recycled_address_and_restores_on_failure() -> Result<()> {
    use memory_ledger::{AllocationAudit, AllocationEvent, MemoryKind, Space, Tag};
    let _ledger = memory_ledger::test_guard();
    let fixture = Fixture::build_for_tests()?;
    let staging_tag = Tag::new(MemoryKind::Staging, "staging/sync-h2d");
    let tag_new = Tag::staging("fixture/sync-h2d-recycled");
    let before = memory_ledger::current_bytes(Space::Pinned, -1);

    // 1. Failed host free during SyncH2DStagingBuffer::release_with_library restores the ledger entry.
    {
        let library = fixture.load()?;
        let mut raw_buf = library.sync_h2d_staging.lock().unwrap().ensure(&library, 512)?;
        let addr = raw_buf.ptr as usize;
        assert_eq!(memory_ledger::current_bytes(Space::Pinned, -1), before + 512);
        assert_eq!(memory_ledger::tag_of(addr), Some(staging_tag));

        fixture.configure_free_hooks(&library, 0, 1, None, std::ptr::null_mut())?;
        library.sync_h2d_staging.lock().unwrap().release_with_library(&library);
        assert_eq!(memory_ledger::current_bytes(Space::Pinned, -1), before + 512);
        assert_eq!(memory_ledger::tag_of(addr), Some(staging_tag));

        // Clean up the retained backing before dropping `library`.
        library.free_host_buffer(&mut raw_buf)?;
        assert_eq!(memory_ledger::current_bytes(Space::Pinned, -1), before);
    }

    // 2. Successful release via Drop preserves an address recycled while native free is in flight.
    let audit = AllocationAudit::begin();
    let library = fixture.load()?;
    let buf = library.sync_h2d_staging.lock().unwrap().ensure(&library, 512)?;
    let addr = buf.ptr as usize;
    assert_eq!(memory_ledger::current_bytes(Space::Pinned, -1), before + 512);
    assert_eq!(memory_ledger::tag_of(addr), Some(staging_tag));

    struct StagingRecycleCtx {
        before: usize,
        tag_new: Tag,
        recycled_addr: usize,
    }
    unsafe extern "C" fn recycle_staging_addr(freed: usize, ctx: *mut c_void) {
        // SAFETY: ctx outlives `drop(library)` below.
        let ctx = unsafe { &mut *(ctx as *mut StagingRecycleCtx) };
        assert_eq!(memory_ledger::current_bytes(Space::Pinned, -1), ctx.before + 512);
        memory_ledger::record_tagged(Space::Pinned, -1, freed, 1024, ctx.tag_new);
        ctx.recycled_addr = freed;
    }
    let mut ctx = StagingRecycleCtx { before, tag_new, recycled_addr: 0 };
    fixture.configure_free_hooks(
        &library,
        0,
        0,
        Some(recycle_staging_addr),
        (&mut ctx as *mut StagingRecycleCtx).cast(),
    )?;
    drop(library);

    assert_eq!(ctx.recycled_addr, addr);
    assert_eq!(memory_ledger::current_bytes(Space::Pinned, -1), before + 1024);
    assert_eq!(memory_ledger::tag_of(addr), Some(tag_new));

    memory_ledger::record_released(addr);
    assert_eq!(memory_ledger::current_bytes(Space::Pinned, -1), before);

    let history = audit.finish();
    let summary = history.events.iter().filter_map(|e| match e {
        AllocationEvent::Allocated(r) if r.address == addr => Some(("alloc", r.bytes, r.key.tag)),
        AllocationEvent::Freed(r) if r.address == addr => Some(("free", r.bytes, r.key.tag)),
        AllocationEvent::Enriched(r) if r.address == addr => Some(("enrich", r.bytes, r.key.tag)),
        AllocationEvent::UnobservedRelease(r) if r.address == addr => Some(("unobserved", r.bytes, r.key.tag)),
        _ => None,
    }).collect::<Vec<_>>();
    assert_eq!(
        summary,
        vec![
            ("alloc", 512, staging_tag),
            ("free", 512, staging_tag),
            ("alloc", 1024, tag_new),
            ("free", 1024, tag_new),
        ]
    );
    Ok(())
}

#[test]
fn pitched_copies_validate_before_writing_or_queueing() -> Result<()> {
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    let copy = library.cuteafd_copy_d2d_2d_async()?;
    let stream = std::ptr::null_mut();
    for queued in [false, true] {
        if queued {
            fixture.queued_experts(&library)?;
        }
        let mut source = [1u8, 2, 3, 4, 5, 6, 7];
        let mut target = [0xa5u8; 9];
        let src = CuteafdDeviceBuffer { ptr: source.as_mut_ptr().cast(), bytes: source.len(), ..Default::default() };
        let dst = CuteafdDeviceBuffer { ptr: target.as_mut_ptr().cast(), bytes: target.len(), ..Default::default() };
        let null = CuteafdDeviceBuffer { ptr: stream, ..dst };
        let submit = |d, dp, s, sp, width, rows| {
            // SAFETY: the CPU fixture accepts malformed descriptors for validation.
            // Both backing arrays live through the explicit queue advance below.
            unsafe { copy(d, dp, s, sp, width, rows, stream) }
        };
        assert_eq!(submit(null, 0, null, 0, 0, 2), CUTEAFD_STATUS_OK);
        assert_eq!(submit(null, 0, null, 0, 3, 0), CUTEAFD_STATUS_OK);
        for (d, dp, s, sp) in [
            (null, 6, src, 4), (dst, 6, null, 4),
            (dst, 2, src, 4), (dst, 6, src, 2),
            (CuteafdDeviceBuffer { bytes: 2, ..dst }, 6, src, 4),
            (dst, 6, CuteafdDeviceBuffer { bytes: 2, ..src }, 4),
            (CuteafdDeviceBuffer { bytes: 8, ..dst }, 6, src, 4),
            (dst, 6, CuteafdDeviceBuffer { bytes: 6, ..src }, 4),
            (dst, usize::MAX, src, 4), (dst, 6, src, usize::MAX),
        ] {
            assert_ne!(submit(d, dp, s, sp, 3, 2), CUTEAFD_STATUS_OK);
        }
        assert_eq!(target, [0xa5; 9]);
        // SAFETY: disjoint live buffers cover both rows exactly. The fixture
        // uses the default stream and runs queued work only on advance.
        unsafe { library.copy_d2d_2d_async(dst, 6, src, 4, 3, 2, stream)?; }
        if queued {
            assert_eq!(target, [0xa5; 9]);
            // No rejected or empty copy may consume the first queue entry.
            fixture.advance_queued_experts(&library, 1)?;
        }
        assert_eq!(target, [1, 2, 3, 0xa5, 0xa5, 0xa5, 5, 6, 7]);
    }
    Ok(())
}

#[test]
fn pitched_zero_rejects_null_before_native_dispatch() -> Result<()> {
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    let mut target = [0xa5u8; 7];
    let dst = CuteafdDeviceBuffer { ptr: target.as_mut_ptr().cast(), bytes: target.len(), ..Default::default() };
    let stream = std::ptr::null_mut();
    // SAFETY: the CPU fixture rejects null and out-of-bounds descriptors
    // without dereferencing them and completes valid zeroes synchronously.
    unsafe {
        let null = CuteafdDeviceBuffer { ptr: stream, ..dst };
        let err = library.zero_pitched_async(null, 4, 3, 2, stream).unwrap_err();
        assert!(err.to_string().contains("destination device buffer is null"), "{err:#}");
        for (pitch, width, rows) in [(2, 3, 2), (5, 3, 2), (usize::MAX, 3, 2), (4, 0, 2), (4, 3, 0)] {
            assert!(library.zero_pitched_async(dst, pitch, width, rows, stream).is_err());
        }
        assert_eq!(target, [0xa5; 7]);
        library.zero_pitched_async(dst, 4, 3, 2, stream)?;
    }
    assert_eq!(target, [0, 0, 0, 0xa5, 0, 0, 0]);
    Ok(())
}

/// Regression test for `#1789`: under `queued_experts`, `cuda_stream_write_value32` must queue
/// behind prior `sm_copy_regions` operations (matching `CU_STREAM_WRITE_VALUE_DEFAULT`) and
/// `cuda_stream_synchronize` must flush queued ops even when `peer_ordering_model` is also active.
#[test]
fn queued_stream_write_value32_fences_behind_sm_copy_regions_and_drains_with_peer_model() -> Result<()> {
    let _ledger = memory_ledger::test_guard();
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.peer_ordering_model(&library)?;
    fixture.queued_experts(&library)?;
    let stream = library.cuda_stream_create()?;

    let mut src = library.alloc_device_buffer(16, memory_ledger::TEST)?;
    let mut dst = library.alloc_host_buffer(16, memory_ledger::TEST)?;
    let mut flag = library.alloc_host_buffer(8, memory_ledger::TEST)?;
    let expected = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 9, 10, 11, 12, 13, 14, 15, 16];
    let dst_alias = library.cuda_host_buffer_device_alias(dst)?;
    // SAFETY: live owned fixture buffers; initialized before queuing copies.
    unsafe {
        std::ptr::copy_nonoverlapping(expected.as_ptr(), src.ptr.cast(), expected.len());
        std::ptr::write_bytes(dst.ptr.cast::<u8>(), 0xFF, expected.len());
        std::ptr::write_bytes(flag.ptr.cast::<u8>(), 0, flag.bytes);
    }

    let word = flag.ptr.cast::<std::sync::atomic::AtomicU32>();
    // 1. Stepping op-by-op proves `sm_copy_regions` runs strictly before `write_value32`.
    // SAFETY: live buffers and stream owned by this test until freed below.
    unsafe {
        library.sm_copy_regions(&[(dst_alias.ptr, src.ptr.cast_const(), expected.len() as u64)], stream)?;
        library.cuda_stream_write_value32(stream, flag.ptr.cast(), 1)?;
    }
    // SAFETY: `flag` is an aligned, live 8-byte host buffer.
    assert_eq!(
        unsafe { (*word).load(std::sync::atomic::Ordering::Acquire) },
        0,
        "queued write_value32 must not publish before prior sm_copy_regions executes"
    );
    fixture.advance_queued_experts(&library, 1)?;
    // SAFETY: first queued op wrote `dst`, second op (`write_value32`) has not run yet.
    assert_eq!(
        unsafe { std::slice::from_raw_parts(dst.ptr.cast::<u8>(), expected.len()) },
        &expected
    );
    assert_eq!(
        unsafe { (*word).load(std::sync::atomic::Ordering::Acquire) },
        0,
        "write_value32 must wait for its own FIFO slot after sm_copy_regions"
    );
    fixture.advance_queued_experts(&library, 1)?;
    assert_eq!(
        unsafe { (*word).load(std::sync::atomic::Ordering::Acquire) },
        1,
        "write_value32 must publish once its queued op executes"
    );

    // 2. With BOTH `peer_ordering_model` and `queued_experts`, `cuda_stream_synchronize` flushes both.
    let expected2 = [0xA5u8; 16];
    // SAFETY: live fixture buffers.
    unsafe {
        std::ptr::copy_nonoverlapping(expected2.as_ptr(), src.ptr.cast(), expected2.len());
        std::ptr::write_bytes(dst.ptr.cast::<u8>(), 0x00, expected2.len());
        library.sm_copy_regions(&[(dst_alias.ptr, src.ptr.cast_const(), expected2.len() as u64)], stream)?;
        library.cuda_stream_write_value32(stream, flag.ptr.cast(), 2)?;
    }
    assert_eq!(unsafe { (*word).load(std::sync::atomic::Ordering::Acquire) }, 1);
    // SAFETY: live fixture stream.
    unsafe { library.cuda_stream_synchronize(stream)? };
    assert_eq!(unsafe { (*word).load(std::sync::atomic::Ordering::Acquire) }, 2);
    assert_eq!(
        unsafe { std::slice::from_raw_parts(dst.ptr.cast::<u8>(), expected2.len()) },
        &expected2
    );

    // SAFETY: stream drained above.
    unsafe { library.cuda_stream_destroy(stream)? };
    library.free_host_buffer(&mut flag)?;
    library.free_host_buffer(&mut dst)?;
    library.free_device_buffer(&mut src)?;
    Ok(())
}
