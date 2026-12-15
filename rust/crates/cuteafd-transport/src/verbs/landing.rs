//! GPU landing: response payloads received straight into device memory.
//!
//! A session given a [`DeviceLanding`] registers that device range with its
//! NIC protection domain over dma-buf (`cuMemGetHandleForAddressRange` +
//! `ibv_reg_dmabuf_mr`; nvidia-peermem is not needed) and posts every response
//! receive as two scatter entries: the fixed response header into the host
//! slot and the payload into the device range. Native compact-BF16 workers
//! answer each request with one unindexed frame whose payload directly follows
//! the header, so a rank's rows land at the start of its range in row order
//! with no host copy and no upload; workers are unchanged. Selected device
//! landing must register successfully or the session fails before posting receives.
use super::*;

/// A device range one rank's response payloads land in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceLanding {
    /// Device address, carried as an integer so a landing can cross threads.
    pub ptr: usize,
    pub bytes: usize,
    pub slot_bytes: usize,
    /// Every request names its own [`LandingSlice`] of the range, and its
    /// receive is posted with that request: no receive is posted ahead and
    /// there is no rotation, so the wave geometry inside the range may change
    /// between waves and a session may (re)open at any wave slot.
    pub placed: bool,
}

/// Where one wave's payload lands inside a placed [`DeviceLanding`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LandingSlice {
    /// Byte offset from the start of the rank's landing range.
    pub offset: usize,
    /// Payload bytes the receive accepts there.
    pub bytes: usize,
}

impl DeviceLanding {
    pub fn new(buffer: CuteafdDeviceBuffer) -> Self {
        Self { ptr: buffer.ptr as usize, bytes: buffer.bytes, slot_bytes: buffer.bytes, placed: false }
    }
    pub fn with_slots(buffer: CuteafdDeviceBuffer, slots: usize) -> Result<Self> {
        anyhow::ensure!((1..=4).contains(&slots) && buffer.bytes > 0 && buffer.bytes % slots == 0,
            "GPU landing requires equally sized slots");
        Ok(Self { slot_bytes: buffer.bytes / slots, ..Self::new(buffer) })
    }
    /// The whole range, registered once; each wave lands at the slice its
    /// request names ([`LandingSlice`]).
    pub fn placed(buffer: CuteafdDeviceBuffer) -> Result<Self> {
        anyhow::ensure!(buffer.bytes > 0, "GPU landing range is empty");
        Ok(Self { placed: true, ..Self::new(buffer) })
    }
    /// Whether `slice` lies inside the range.
    pub fn holds(&self, slice: LandingSlice) -> bool {
        slice.bytes > 0 && slice.offset.checked_add(slice.bytes).is_some_and(|end| end <= self.bytes)
    }
    fn buffer(self) -> CuteafdDeviceBuffer {
        CuteafdDeviceBuffer { ptr: self.ptr as *mut c_void, bytes: self.bytes, ..Default::default() }
    }
}

/// A selected rank allocation could not be registered for GPU landing.
#[derive(Debug, thiserror::Error)]
#[error("GPU landing allocation for peer {addr} at {ptr:#x} ({bytes} bytes) failed registration: {source:#}")]
pub struct GpuLandingRegistrationError {
    pub addr: SocketAddr,
    pub ptr: usize,
    pub bytes: usize,
    #[source]
    pub source: anyhow::Error,
}

fn registered(landing: DeviceLanding, addr: SocketAddr, result: Result<()>)
    -> std::result::Result<(), GpuLandingRegistrationError> {
    result.map_err(|source| GpuLandingRegistrationError { addr, ptr: landing.ptr, bytes: landing.bytes, source })
}

/// Registers the selected range before any receive is posted. Failure is
/// terminal for startup, never an implicit switch to host receives.
pub(super) fn attach(endpoint: &NativeRdmaEndpoint, landing: DeviceLanding, addr: SocketAddr)
    -> std::result::Result<(), GpuLandingRegistrationError> {
    registered(landing, addr, cuteafd_core::serving_capacity::validate_spark_intake_export(
        landing.ptr as u64, landing.bytes as u64).map_err(Into::into))?;
    // A placed range is one slot: its receives name their own slices.
    let slot_bytes = if landing.placed { landing.bytes } else { landing.slot_bytes };
    // SAFETY: `SparkExperts::set_gpu_landing`'s contract makes its caller keep
    // the range allocated, and unread while a receive may write it, for as
    // long as this endpoint (owned by the session) exists.
    let attached = unsafe {
        endpoint.library.rdma_rc_endpoint_set_recv_landing(endpoint.info.handle, Some(landing.buffer()),
            EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN, slot_bytes)
    };
    registered(landing, addr, attached)?;
    tracing::debug!(%addr, bytes = landing.bytes, "response payloads land in GPU memory (dma-buf)");
    Ok(())
}

impl ProtocolV2ResponseChunkAssembler {
    /// A whole-plane response whose payload landed in device memory.
    pub(super) fn accept_landed(&mut self, request: &ExpertProtocolV2Request, header: &ExpertProtocolV2ResponseHeader)
        -> Result<()> {
        anyhow::ensure!(!self.final_chunk_received, "ProtocolV2 response chunk arrived after the final chunk");
        validate_response_matches_request(header, request)?;
        anyhow::ensure!(!self.stream_frame && self.partial_output_payload.is_none(),
            "GPU landing takes only streamed whole-plane responses");
        anyhow::ensure!(header.row_count as usize == self.request_row_count,
            "GPU-landed response carries {} of {} request rows", header.row_count, self.request_row_count);
        self.completed_rows.iter_mut().for_each(|row| *row = true);
        self.completed_row_count = self.request_row_count;
        self.header = Some(header.clone());
        self.debug_checksum_enabled = Some(false);
        self.final_chunk_received = true;
        Ok(())
    }
}

impl VerbsHostProtocolV2PersistentClientSession {
    /// [`Self::accept_chunk_response_frame`] for a session whose payloads land
    /// in device memory: only the header is in the host slot.
    pub(super) fn accept_landed_chunk_frame(
        &mut self,
        pending: &mut VecDeque<VerbsHostProtocolV2PendingChunkRoundtrip>,
        header_bytes: &[u8],
        recv_offset: usize,
        recv_slot: usize,
        config: &TcpTransportConfig,
    ) -> Result<()> {
        let header = ExpertProtocolV2ResponseView::parse_landed_header(header_bytes)
            .context("validating a GPU-landed ProtocolV2 response header")?;
        let wire_bytes = EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN + header.output_payload_bytes as usize;
        anyhow::ensure!(wire_bytes <= config.max_frame_bytes,
            "GPU-landed response of {wire_bytes} bytes exceeds the frame budget");
        self.endpoint.traffic.received(wire_bytes);
        // Native posts rotate the N landing slots in request order. The owner
        // fences a slot's consumer before posting its replacement request.
        // A placed landing posts each receive with its own request instead.
        if !self.placed_landing {
            self.endpoint.post_recv_at(recv_offset, self.response_ring.slot_capacity_bytes,
                VERBS_HOST_RECV_WR_ID + recv_slot as u64)?;
        }
        self.response_recv_sequence = self.response_recv_sequence.wrapping_add(1);
        let mut completed = pending.pop_front()
            .context("persistent verbs-host response arrived without a pending request")?;
        completed.assembler.accept_landed(&completed.request, &header)?;
        trace_arrival(config.timing, self.execution_lane, completed.stream_id, &header);
        completed.chunk_tx.send(VerbsHostProtocolV2ResponseChunk {
            stream_id: completed.stream_id,
            header,
            row_indices: None,
            partial_output_payload: VerbsHostProtocolV2ResponsePayload::from_owned(Vec::new()),
            wire_bytes,
            landed: true,
        }).context("forwarding a GPU-landed ProtocolV2 response")?;
        completed.response_frames += 1;
        completed.response_wire_bytes += wire_bytes;
        let response_executor_id = completed.assembler.finish_validation()?.executor_id;
        let _ = completed.response_tx.send(Ok(VerbsHostProtocolV2ResponseStreamStats {
            response_frames: completed.response_frames,
            response_wire_bytes: completed.response_wire_bytes,
            response_executor_id,
        }));
        Ok(())
    }
}

fn trace_arrival(timing: bool, lane: u32, rank: usize, header: &ExpertProtocolV2ResponseHeader) {
    if timing {
        // This is host-observed CQ readiness, not the NIC's wire timestamp.
        tracing::info!(target: "cuteafd::timing", request_id = header.request_id,
            layer_id = header.layer_id, execution_lane = lane, rank, rows = header.row_count,
            payload_bytes = header.output_payload_bytes, landing = "device",
            "spark exchange rank arrived");
    }
}

/// What the startup probe found about landing responses in device memory.
#[derive(Debug, Clone, Serialize)]
pub struct GpuLandingProbe {
    pub rdma_device: String,
    pub cuda_device: i32,
    pub dma_buf: bool,
    pub gpudirect_rdma: bool,
    /// `CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING`; 100 (owner) or
    /// more lets kernels launched after a completion read the landed bytes.
    pub writes_ordering: i32,
    /// `CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES`.
    pub can_flush_remote_writes: bool,
    /// `CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS` bitmask.
    pub flush_writes_options: i32,
    /// True only when both RDMA and CUDA sysfs PCIe root-complex bus prefixes
    /// resolve and match; false (fail-closed) when cross-RC or indeterminate.
    pub same_root_complex: bool,
    /// Resolved sysfs PCIe root-complex bus prefix (`pciDDDD:BB`) for the RDMA device.
    pub rdma_root_bus: String,
    /// Resolved sysfs PCIe root-complex bus prefix (`pciDDDD:BB`) for the CUDA device.
    pub gpu_root_bus: String,
    pub registered: bool,
    /// Loopback SEND rate landing in device memory, GB/s.
    pub gpu_gbps: f64,
    /// Loopback SEND rate landing in pinned host memory, GB/s.
    pub host_gbps: f64,
    pub status: String,
    pub error: Option<String>,
}

impl GpuLandingProbe {
    /// Landing verified end to end and ordered for this device's kernels.
    pub fn usable(&self) -> bool {
        self.error.is_none() && self.registered && self.writes_ordering >= 100
    }
}

/// Probes dma-buf landing on the current CUDA device with a loopback QP pair
/// on `rdma` (the device, port and source GID that reach the transport's
/// peers, [`crate::fabric::select_rdma_route`]), timing `bytes` sends into
/// device and into pinned host memory.
pub fn gpu_landing_probe(library: &NativeLibrary, rdma: &crate::fabric::RdmaSelection, bytes: usize,
    iterations: u32) -> Result<GpuLandingProbe> {
    let (probe, error) = library.rdma_gpu_landing_probe(&rdma.device, rdma.port, rdma.gid_index, bytes, iterations)?;
    let rdma_root_bus = c_char_array_to_string(&probe.rdma_root_bus);
    let gpu_root_bus = c_char_array_to_string(&probe.gpu_root_bus);
    let same_root_complex = probe.same_root_complex != 0
        && !rdma_root_bus.is_empty()
        && rdma_root_bus == gpu_root_bus;
    Ok(GpuLandingProbe {
        rdma_device: c_char_array_to_string(&probe.device_name),
        cuda_device: probe.cuda_device,
        dma_buf: probe.dma_buf_supported != 0,
        gpudirect_rdma: probe.gpudirect_rdma_supported != 0,
        writes_ordering: probe.writes_ordering,
        can_flush_remote_writes: probe.can_flush_remote_writes != 0,
        flush_writes_options: probe.flush_writes_options,
        same_root_complex,
        rdma_root_bus,
        gpu_root_bus,
        registered: probe.registered != 0,
        gpu_gbps: probe.gpu_gbps,
        host_gbps: probe.host_gbps,
        status: c_char_array_to_string(&probe.status),
        error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_arrival_timing_emits_join_keys_only_when_enabled() {
        use std::sync::{Arc, Mutex};
        struct Writer(Arc<Mutex<Vec<u8>>>);
        impl std::io::Write for Writer {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
        }
        let header = ExpertProtocolV2ResponseHeader {
            request_id: 42, placement_version: 1, layer_id: 7, row_count: 16,
            output_dim: 4, output_dtype: ExpertV2Dtype::Bf16, output_row_stride_bytes: 8,
            output_payload_bytes: 128, status: ExpertProtocolV2Status::Ok,
            flags: 0, executor_id: 0, pace: None,
        };
        for timing in [false, true] {
            let bytes = Arc::new(Mutex::new(Vec::new()));
            let writer = bytes.clone();
            let subscriber = tracing_subscriber::fmt().with_ansi(false).without_time()
                .with_writer(move || Writer(writer.clone())).finish();
            cuteafd_core::test_tracing::with_default(subscriber, || trace_arrival(timing, 3, 2, &header));
            let output = String::from_utf8(bytes.lock().unwrap().clone()).unwrap();
            if timing {
                for field in ["spark exchange rank arrived", "request_id=42", "layer_id=7",
                    "execution_lane=3", "rank=2", "rows=16", "payload_bytes=128"] {
                    assert!(output.contains(field), "missing {field}: {output}");
                }
            } else { assert!(output.is_empty(), "{output}"); }
        }
    }

    #[test]
    fn selected_gpu_registration_failure_is_typed_and_never_becomes_pinned() {
        let addr = "127.0.0.1:21960".parse().unwrap();
        let landing = DeviceLanding::new(CuteafdDeviceBuffer {
            ptr: 4096usize as *mut c_void, bytes: 289_406_976, ..Default::default()
        });
        let error: anyhow::Error = registered(landing, addr,
            Err(anyhow::anyhow!("DMA_BUF export CUDA 1 CUDA_ERROR_INVALID_VALUE")))
            .unwrap_err().into();
        let error = error.context("opening Spark rank 2 session");
        let typed = error.downcast_ref::<GpuLandingRegistrationError>().unwrap();
        assert_eq!((typed.addr, typed.ptr, typed.bytes), (addr, landing.ptr, landing.bytes));
        let message = format!("{error:#}");
        for detail in ["rank 2", "289406976", "0x1000", "CUDA 1", "CUDA_ERROR_INVALID_VALUE"] {
            assert!(message.contains(detail), "missing {detail}: {message}");
        }
        assert!(registered(landing, addr, Ok(())).is_ok());
    }

    #[test]
    fn subpage_bases_and_partial_page_lengths_preserve_typed_refusal() {
        let addr = "127.0.0.1:21960".parse().unwrap();
        for (ptr, bytes) in [(4608, 655_360), (4096, 287_837_184)] {
            let landing = DeviceLanding::new(CuteafdDeviceBuffer {
                ptr: ptr as *mut c_void, bytes, ..Default::default()
            });
            let source = cuteafd_core::serving_capacity::validate_spark_intake_export(
                ptr as u64, bytes as u64).map_err(Into::into);
            let error = registered(landing, addr, source).unwrap_err();
            assert_eq!((error.ptr, error.bytes), (ptr, bytes));
            assert!(error.source.downcast_ref::<cuteafd_core::serving_capacity::SparkIntakeAllocationError>().is_some());
        }
    }

    #[test]
    #[ignore = "requires a CUDA/RDMA container and an exclusive hardware lease"]
    fn cuda_malloc_dma_buf_landing_probe() -> Result<()> {
        let library = load_verbs_host_native_library()?;
        let peer = std::env::var("CUTEAFD_LANDING_PROBE_PEER")
            .context("set CUTEAFD_LANDING_PROBE_PEER to a Spark worker address (host:port)")?;
        let peer = peer.to_socket_addrs()?.next().context("landing probe peer resolved no address")?;
        let rdma = crate::fabric::select_rdma_route(&crate::fabric::discover()?.ports, peer)?;
        let probe = gpu_landing_probe(&library, &rdma, 64 << 20, 8)?;
        println!("GPU landing probe: {}", serde_json::to_string(&probe)?);
        anyhow::ensure!(probe.usable(), "CUDA-allocated RDMA landing unavailable: {probe:?}");
        Ok(())
    }

    #[test]
    fn placed_landing_registers_the_whole_range_and_checks_slices() {
        let range = CuteafdDeviceBuffer { ptr: 4096usize as *mut c_void, bytes: 8256 * 128, ..Default::default() };
        let landing = DeviceLanding::placed(range).unwrap();
        assert!(landing.placed && landing.slot_bytes == landing.bytes);
        // 3×2752 and 4×2048 and 2×4096 slots all fit one reserve range.
        for (waves, rows) in [(3usize, 2752usize), (4, 2048), (2, 4096), (1, 4096)] {
            for slot in 0..waves {
                assert!(landing.holds(LandingSlice { offset: slot * rows * 128, bytes: rows * 128 }));
            }
        }
        assert!(!landing.holds(LandingSlice { offset: 8256 * 128 - 64, bytes: 128 }));
        assert!(!landing.holds(LandingSlice { offset: 0, bytes: 0 }));
        assert!(!landing.holds(LandingSlice { offset: usize::MAX, bytes: 2 }));
        assert!(DeviceLanding::placed(CuteafdDeviceBuffer::default()).is_err());
    }

    #[test]
    fn landing_slots_partition_the_rank_allocation() {
        for slots in [1, 2, 3, 4] {
            let range = CuteafdDeviceBuffer { ptr: 4096usize as *mut c_void,
                bytes: slots * 12288, ..Default::default() };
            let landing = DeviceLanding::with_slots(range, slots).unwrap();
            assert_eq!(landing.slot_bytes, 12288);
            assert_eq!(landing.bytes, slots * 12288);
        }
        for (bytes, slots) in [(0, 2), (4096, 0), (4096, 3), (4096, 5)] {
            assert!(DeviceLanding::with_slots(CuteafdDeviceBuffer { bytes, ..Default::default() }, slots).is_err());
        }
    }

    #[test]
    fn gpu_landing_probe_propagates_ordering_topology_and_fail_closed_rc() -> Result<()> {
        fn copy_fixed<const N: usize>(value: &str) -> [std::ffi::c_char; N] {
            let mut out = [0 as std::ffi::c_char; N];
            for (dst, &src) in out.iter_mut().zip(value.as_bytes()).take(N - 1) {
                *dst = src as std::ffi::c_char;
            }
            out
        }
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let rdma = crate::fabric::RdmaSelection { device: "mlx5_0".into(), port: 1, gid_index: 3 };

        // Cross-RC with writes_ordering=100, no remote flush -> usable() remains true.
        let mut raw = cuteafd_ffi::CuteafdRdmaGpuLandingProbe {
            cuda_device: 0,
            dma_buf_supported: 1,
            gpudirect_rdma_supported: 1,
            writes_ordering: 100,
            registered: 1,
            gpu_gbps: 19.6,
            host_gbps: 52.4,
            device_name: copy_fixed("mlx5_0"),
            status: copy_fixed("dma-buf landing verified"),
            can_flush_remote_writes: 0,
            flush_writes_options: 0,
            same_root_complex: 0,
            rdma_root_bus: copy_fixed("pci0000:00"),
            gpu_root_bus: copy_fixed("pci0000:10"),
        };
        fixture.configure_gpu_landing_probe(&library, 0, Some(&raw), cuteafd_ffi::CUTEAFD_STATUS_OK)?;
        library.cuda_set_device(0)?;
        let probe = gpu_landing_probe(&library, &rdma, 64 << 20, 8)?;
        assert!(probe.usable());
        assert_eq!(probe.cuda_device, 0);
        assert_eq!(probe.writes_ordering, 100);
        assert!(!probe.can_flush_remote_writes);
        assert_eq!(probe.flush_writes_options, 0);
        assert!(!probe.same_root_complex);
        assert_eq!(probe.rdma_root_bus, "pci0000:00");
        assert_eq!(probe.gpu_root_bus, "pci0000:10");

        // Same-RC with flush support.
        raw.cuda_device = 1;
        raw.writes_ordering = 200;
        raw.can_flush_remote_writes = 1;
        raw.flush_writes_options = 3;
        raw.same_root_complex = 1;
        raw.gpu_root_bus = copy_fixed("pci0000:00");
        fixture.configure_gpu_landing_probe(&library, 1, Some(&raw), cuteafd_ffi::CUTEAFD_STATUS_OK)?;
        library.cuda_set_device(1)?;
        let same = gpu_landing_probe(&library, &rdma, 64 << 20, 8)?;
        assert!(same.usable());
        assert!(same.can_flush_remote_writes);
        assert_eq!(same.flush_writes_options, 3);
        assert!(same.same_root_complex);
        assert_eq!(same.rdma_root_bus, "pci0000:00");
        assert_eq!(same.gpu_root_bus, "pci0000:00");

        // Fail-closed: empty or mismatched root buses cannot yield same_root_complex = true.
        raw.same_root_complex = 1;
        raw.gpu_root_bus = copy_fixed("");
        raw.writes_ordering = 0;
        fixture.configure_gpu_landing_probe(&library, 2, Some(&raw), cuteafd_ffi::CUTEAFD_STATUS_OK)?;
        library.cuda_set_device(2)?;
        let indeterminate = gpu_landing_probe(&library, &rdma, 64 << 20, 8)?;
        assert!(!indeterminate.same_root_complex);
        assert!(!indeterminate.usable(), "writes_ordering < 100 must remain unusable");
        Ok(())
    }
}
