mod registered_response;
mod send_queue;
mod landing;
pub use landing::{gpu_landing_probe, DeviceLanding, GpuLandingProbe, GpuLandingRegistrationError, LandingSlice};
use registered_response::{RegisteredResponseFrame, RegisteredResponseRing};
mod egress;
pub use egress::StagingArena;
mod flows;
mod local;
mod local_client;
pub use flows::FlowProbesOnly;
pub(crate) use local_client::LocalTp4Client;
pub use local::{LocalVerbsExpertConnection, RingBudget, RingReservation};
use anyhow::{bail, Context, Result};
use cuteafd_core::{ExpertRequest, ExpertResponse};
use cuteafd_ffi::{c_char_array_to_string, CuteafdDeviceBuffer, CuteafdHostBuffer, CuteafdRdmaRcCompletionStats, CuteafdRdmaRcEndpointBufferView, CuteafdRdmaRcEndpointInfo, NativeLibrary, CUTEAFD_DEVICE_BUFFER_FLAG_MAPPED_HOST, CUTEAFD_HOST_BUFFER_FLAG_MAPPED, CUTEAFD_HOST_BUFFER_FLAG_PINNED};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::env;
use std::ffi::c_void;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::synthetic::{expert_response_from_protocol_v2_response, protocol_v2_request_from_expert_request, ProtocolV2ExecutorResponseRef, ProtocolV2ExpertExecutor, ProtocolV2RequestDevicePayload, SyntheticRouteExecutor};
use crate::{is_connection_closed, verbs_host_preflight, ExpertProtocolV2FrameBuffer, ExpertProtocolV2Request, ExpertProtocolV2RequestView, ExpertProtocolV2Response, ExpertProtocolV2ResponseHeader, ExpertProtocolV2ResponseView, ExpertProtocolV2Status, ExpertV2Dtype, TcpTransportConfig, EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN, EXPERT_PROTOCOL_V2_RESPONSE_DEBUG_HEADER_LEN, EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN};

/// Actual retained transport storage; mapped addresses are aliases, not owners.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransportHostAllocation {
    pub owner: String,
    pub address: u64,
    pub bytes: u64,
    pub flags: u64,
    pub mapped: Option<TransportDeviceAlias>,
    pub audit_owner: Option<String>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransportDeviceAlias {
    pub address: u64,
    pub device: i32,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnclassifiedTransportOwner {
    pub owner: String,
    pub reason: String,
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TransportAllocationCensus {
    pub host: Vec<TransportHostAllocation>,
    pub unclassified: Vec<UnclassifiedTransportOwner>,
    pub pinned_frame_audits: Vec<PinnedFrameAudit>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PinnedFrameAudit {
    pub owner: String,
    pub records: Vec<cuteafd_ffi::memory_ledger::AllocationRecord>,
}
impl PinnedFrameAudit {
    fn observe(owner: &str) -> Self {
        Self { owner: owner.into(), records: cuteafd_ffi::memory_ledger::allocations().into_iter().filter(|record|
            record.key.space == cuteafd_ffi::memory_ledger::Space::Pinned
                && record.key.owner == Some(owner)).collect() }
    }
}
impl TransportAllocationCensus {
    pub fn unavailable(owner: impl Into<String>, reason: impl Into<String>) -> Self {
        Self { host: Vec::new(), unclassified: vec![UnclassifiedTransportOwner {
            owner: owner.into(), reason: reason.into(),
        }], pinned_frame_audits: Vec::new() }
    }
    pub fn extend(&mut self, other: Self) {
        self.host.extend(other.host);
        self.unclassified.extend(other.unclassified);
        self.pinned_frame_audits.extend(other.pinned_frame_audits);
    }
    /// Resolve only exact attributed native records, after pool and held-frame
    /// census are combined. This never receives from the recycle channel.
    pub fn resolve_recycled_frames(&mut self) {
        use std::collections::BTreeSet;
        let mut owners = BTreeSet::new();
        for audit in std::mem::take(&mut self.pinned_frame_audits) {
            if !owners.insert(audit.owner.clone()) { continue; }
            if audit.records.iter().any(|record| record.key.space != cuteafd_ffi::memory_ledger::Space::Pinned
                || record.key.owner != Some(audit.owner.as_str()) || record.address == 0 || record.bytes == 0)
                || audit.records.iter().map(|record| record.address).collect::<BTreeSet<_>>().len() != audit.records.len() {
                self.unclassified.push(UnclassifiedTransportOwner { owner: audit.owner,
                    reason: "pinned frame audit contains invalid or foreign worker allocation records".into() });
                continue;
            }
            let visible: BTreeSet<_> = self.host.iter().filter(|frame|
                frame.audit_owner.as_deref() == Some(audit.owner.as_str()))
                .map(|frame| (frame.address, frame.bytes)).collect();
            if visible.iter().any(|frame| !audit.records.iter().any(|record|
                (record.address as u64, record.bytes as u64) == *frame)) {
                self.unclassified.push(UnclassifiedTransportOwner { owner: audit.owner,
                    reason: "pinned frame audit cannot attribute every visible allocation to this worker".into() });
                continue;
            }
            for record in &audit.records {
                if visible.contains(&(record.address as u64, record.bytes as u64)) { continue; }
                self.host.push(TransportHostAllocation {
                    owner: format!("{}.pinned frames in recycle queues (audit-derived).{:x}", audit.owner, record.address),
                    address: record.address as u64, bytes: record.bytes as u64,
                    flags: CUTEAFD_HOST_BUFFER_FLAG_PINNED, mapped: None, audit_owner: Some(audit.owner.clone()),
                });
            }
        }
    }
    fn host_buffer(&mut self, owner: String, buffer: CuteafdHostBuffer) {
        if buffer.bytes == 0 { return; }
        if buffer.ptr.is_null() {
            self.unclassified.push(UnclassifiedTransportOwner { owner, reason: "null retained host backing".into() });
            return;
        }
        self.host.push(TransportHostAllocation { owner, address: buffer.ptr as u64,
            bytes: buffer.bytes as u64, flags: buffer.flags, mapped: None, audit_owner: None });
    }
    fn endpoint_view(&mut self, owner: String, view: Result<CuteafdRdmaRcEndpointBufferView>) {
        let view = match view {
            Ok(view) => view,
            Err(error) => {
                self.unclassified.push(UnclassifiedTransportOwner { owner, reason: format!("buffer view unavailable: {error:#}") });
                return;
            }
        };
        if view.host_ptr.is_null() || view.bytes == 0 {
            self.unclassified.push(UnclassifiedTransportOwner { owner, reason: "empty retained endpoint backing".into() });
            return;
        }
        let mapped = if view.host_flags & CUTEAFD_HOST_BUFFER_FLAG_MAPPED != 0 {
            if view.device_ptr.is_null() || view.device_id < 0 {
                self.unclassified.push(UnclassifiedTransportOwner { owner: owner.clone(),
                    reason: "mapped endpoint alias unavailable".into() });
                None
            } else { Some(TransportDeviceAlias { address: view.device_ptr as u64, device: view.device_id }) }
        } else { None };
        self.host.push(TransportHostAllocation { owner, address: view.host_ptr as u64,
            bytes: view.bytes as u64, flags: view.host_flags, mapped, audit_owner: None });
    }
}

const PERSISTENT_CONTROL_VERSION: u32 = 9;
const PERSISTENT_CONTROL_LIMIT: usize = 64 * 1024;

fn decode_persistent_control<T: DeserializeOwned>(value: serde_json::Value) -> Result<T> {
    let version = value.get("wire_version").and_then(serde_json::Value::as_u64);
    anyhow::ensure!(version == Some(u64::from(PERSISTENT_CONTROL_VERSION)),
        "persistent expert bootstrap version mismatch: expected {}, received {}; rebuild coordinator and workers together",
        PERSISTENT_CONTROL_VERSION, version.map_or_else(|| "legacy (missing)".into(), |v| v.to_string()));
    Ok(serde_json::from_value(value)?)
}

const VERBS_HOST_RECV_WR_ID: u64 = 0x7256_1001;
/// Request payloads above this size are staged by several threads. V4.1's
/// ~11 MB prefill requests stay single-threaded: the serial copy spaces the
/// ranks' sends, and eight-thread staging cost 4-5% of its 8K prefill (p9
/// cut, 0.953 / 0.962 of p8); MiMo V2.6 Pro's 26 MB waves still gain.
const PARALLEL_REQUEST_COPY_BYTES: usize = 16 << 20;

/// `dst.copy_from_slice(src)` split over eight pieces on the persistent
/// copy pool ([`copy_pool`]): no thread is spawned per copy.
fn copy_threads(dst: &mut [u8], src: &[u8]) {
    copy_pool_parallel(dst, src, 8);
}

/// Eight long-lived threads for large pinned copies, made on first use.
pub fn copy_pool() -> &'static rayon::ThreadPool {
    static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| rayon::ThreadPoolBuilder::new().num_threads(8)
        .thread_name(|index| format!("pinned-copy-{index}")).build()
        .expect("building the pinned copy pool"))
}

/// `dst.copy_from_slice(src)` in `pieces` page-aligned pieces on [`copy_pool`].
pub fn copy_pool_parallel(dst: &mut [u8], src: &[u8], pieces: usize) {
    assert_eq!(dst.len(), src.len(), "copy extents differ");
    let chunk = src.len().div_ceil(pieces.max(1)).next_multiple_of(4096).max(4096);
    copy_pool().scope(|scope| {
        for (d, s) in dst.chunks_mut(chunk).zip(src.chunks(chunk)) {
            scope.spawn(move |_| d.copy_from_slice(s));
        }
    });
}
const VERBS_HOST_SEND_WR_ID: u64 = 0x7256_1002;
const VERBS_HOST_RDMA_RING_DEPTH: usize = 8;
const VERBS_HOST_MAPPED_RDMA_RING_MAX_DEPTH: usize = 32;
const VERBS_HOST_RDMA_RING_SLOT_BYTES: usize = 8 * 1024 * 1024;
const PROTOCOL_V2_TCP_TIMING_ENV: &str = "CUTEAFD_PROTOCOL_V2_TCP_TIMING";
const VERBS_HOST_RDMA_DEVICE_MAP_ENV: &str = "CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP";
static VERBS_HOST_PSN_COUNTER: AtomicU32 = AtomicU32::new(1);

fn parse_verbs_host_rdma_device_map(raw: &str, local_ip: IpAddr) -> Result<Option<String>> {
    let mut selected = None;
    let mut configured_ips = Vec::new();
    for entry in raw
        .split(',')
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
    {
        let (raw_ip, raw_device) = entry.split_once('=').with_context(|| {
            format!(
                "invalid {VERBS_HOST_RDMA_DEVICE_MAP_ENV} entry {entry:?}; expected local-ip=device"
            )
        })?;
        let ip = raw_ip.trim().parse::<IpAddr>().with_context(|| {
            format!("invalid local IP in {VERBS_HOST_RDMA_DEVICE_MAP_ENV} entry {entry:?}")
        })?;
        let device = raw_device.trim();
        anyhow::ensure!(
            !device.is_empty(),
            "empty RDMA device in {VERBS_HOST_RDMA_DEVICE_MAP_ENV} entry {entry:?}"
        );
        anyhow::ensure!(
            !configured_ips.contains(&ip),
            "duplicate local IP {ip} in {VERBS_HOST_RDMA_DEVICE_MAP_ENV}"
        );
        configured_ips.push(ip);
        if ip == local_ip {
            selected = Some(device.to_owned());
        }
    }
    Ok(selected)
}

fn verbs_host_rdma_device_for_local_ip(
    peer: SocketAddr,
    local_ip: IpAddr,
    message: &'static str,
) -> Result<crate::fabric::RdmaSelection> {
    let device_override = env::var(VERBS_HOST_RDMA_DEVICE_MAP_ENV).ok()
        .map(|raw| parse_verbs_host_rdma_device_map(&raw, local_ip)).transpose()?.flatten();
    let selection = crate::fabric::select_rdma_address(&crate::fabric::discover()?.ports,
        local_ip, device_override.as_deref())?;
    tracing::info!(peer = %peer, local = %local_ip,
        device = %selection.device, port = selection.port, gid_index = selection.gid_index,
        "{message}");
    flows::monitor_bond(&selection, local_ip);
    Ok(selection)
}

fn verbs_host_rdma_device_for_stream(stream: &TcpStream) -> Result<Option<crate::fabric::RdmaSelection>> {
    let local_addr = stream.local_addr().context("reading verbs-host control connection local address")?;
    let peer_addr = stream.peer_addr().context("reading verbs-host control connection peer address")?;
    Ok(Some(verbs_host_rdma_device_for_local_ip(
        peer_addr,
        local_addr.ip(),
        "expert RoCE endpoint selected from control address",
    )?))
}

fn verbs_host_rdma_device_for_peer(peer: SocketAddr) -> Result<(crate::fabric::RdmaSelection, IpAddr)> {
    let local_ip = crate::fabric::route_source(peer)
        .with_context(|| format!("routing verbs-host control plane to {peer}"))?;
    let selection = verbs_host_rdma_device_for_local_ip(
        peer,
        local_ip,
        "expert RoCE endpoint selected from peer route",
    )?;
    Ok((selection, local_ip))
}

fn ensure_control_local_ip_matches_route(
    peer: SocketAddr,
    routed_local_ip: IpAddr,
    stream: &TcpStream,
) -> Result<()> {
    let actual = stream.local_addr().with_context(|| {
        format!("reading verbs-host control connection local address for {peer}")
    })?;
    anyhow::ensure!(
        actual.ip() == routed_local_ip,
        "verbs-host control TCP socket for {peer} bound local IP {} but RDMA endpoint was created for pre-connect route {}; retry connection",
        actual.ip(),
        routed_local_ip
    );
    Ok(())
}

struct VerbsHostCudaStream {
    library: Arc<NativeLibrary>,
    raw: *mut c_void,
}

impl VerbsHostCudaStream {
    fn create(library: Arc<NativeLibrary>) -> Result<Self> {
        let raw = library.cuda_stream_create()?;
        Ok(Self { library, raw })
    }
}

impl Drop for VerbsHostCudaStream {
    fn drop(&mut self) {
        let _ = unsafe { self.library.cuda_stream_destroy(self.raw) };
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct VerbsHostProtocolV2EndpointPlan {
    pub protocol: String,
    pub data_plane: String,
    pub control_plane: String,
    pub memory: String,
    pub polling: String,
    pub request_frame_bytes: usize,
    pub response_frame_bytes: usize,
    pub request_logical_payload_bytes: usize,
    pub response_logical_payload_bytes: usize,
    pub request_rows: usize,
    pub response_rows: usize,
    pub registration_alignment_bytes: usize,
    pub request_registered_span_bytes: usize,
    pub response_registered_span_bytes: usize,
    pub total_registered_span_bytes: usize,
    pub request_registration_slack_bytes: usize,
    pub response_registration_slack_bytes: usize,
    pub request_registered_span_aligned: bool,
    pub response_registered_span_aligned: bool,
    pub queue_pairs_per_peer: usize,
    pub send_work_requests_per_roundtrip: usize,
    pub recv_work_requests_per_roundtrip: usize,
    pub scatter_gather_entries_per_message: usize,
    pub requires_peer_qp_num: bool,
    pub requires_peer_psn: bool,
    pub requires_peer_gid: bool,
    pub requires_registered_host_buffers: bool,
    pub app_transport_implemented: bool,
    pub app_transport_blocker: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct VerbsHostProtocolV2HandshakeContract {
    pub protocol: String,
    pub control_plane: String,
    pub descriptor_fields: Vec<String>,
    pub client_role: String,
    pub server_role: String,
    pub client_send_frame_bytes: usize,
    pub client_recv_frame_bytes: usize,
    pub server_send_frame_bytes: usize,
    pub server_recv_frame_bytes: usize,
    pub client_send_registered_span_bytes: usize,
    pub client_recv_registered_span_bytes: usize,
    pub server_send_registered_span_bytes: usize,
    pub server_recv_registered_span_bytes: usize,
    pub requires_peer_qp_num: bool,
    pub requires_peer_psn: bool,
    pub requires_peer_gid: bool,
    pub requires_registered_host_buffers: bool,
    pub descriptor_validation_available: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerbsHostRcEndpointDescriptor {
    pub role: String,
    pub host: String,
    pub port_num: u32,
    pub qp_num: u32,
    pub psn: u32,
    pub gid_hex: String,
    pub send_frame_bytes: usize,
    pub recv_frame_bytes: usize,
    pub send_registered_span_bytes: usize,
    pub recv_registered_span_bytes: usize,
    pub max_send_wr: u32,
    pub max_recv_wr: u32,
    pub max_sge: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerbsHostNativeEndpointDescriptor {
    pub port_num: u32,
    pub qp_num: u32,
    pub psn: u32,
    pub lid: u32,
    pub active_mtu: u32,
    pub gid_hex: String,
    pub send_frame_bytes: usize,
    pub recv_frame_bytes: usize,
    pub send_registered_span_bytes: usize,
    pub recv_registered_span_bytes: usize,
    pub max_send_wr: u32,
    pub max_recv_wr: u32,
    pub max_sge: u32,
    pub device_name: String,
    pub status: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct VerbsHostProtocolV2HandshakeValidation {
    pub protocol: String,
    pub control_plane: String,
    pub client_host: String,
    pub server_host: String,
    pub client_sends_request: bool,
    pub server_sends_response: bool,
    pub peer_qp_num_present: bool,
    pub peer_psn_present: bool,
    pub peer_gid_present: bool,
    pub registered_spans_match_endpoint_plan: bool,
    pub validated: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct VerbsHostProtocolV2RoundTripPlan {
    pub protocol: String,
    pub data_plane: String,
    pub control_plane: String,
    pub memory: String,
    pub polling: String,
    pub client_host: String,
    pub server_host: String,
    pub request_id: u64,
    pub placement_version: u64,
    pub layer_id: u32,
    pub request_frame_bytes: usize,
    pub response_frame_bytes: usize,
    pub request_logical_payload_bytes: usize,
    pub response_logical_payload_bytes: usize,
    pub request_rows: usize,
    pub response_rows: usize,
    pub request_registered_span_bytes: usize,
    pub response_registered_span_bytes: usize,
    pub client_send_frame_bytes: usize,
    pub client_recv_frame_bytes: usize,
    pub server_send_frame_bytes: usize,
    pub server_recv_frame_bytes: usize,
    pub client_send_registered_span_bytes: usize,
    pub client_recv_registered_span_bytes: usize,
    pub server_send_registered_span_bytes: usize,
    pub server_recv_registered_span_bytes: usize,
    pub client_send_work_requests: usize,
    pub client_recv_work_requests: usize,
    pub server_send_work_requests: usize,
    pub server_recv_work_requests: usize,
    pub total_work_requests: usize,
    pub scatter_gather_entries_per_message: usize,
    pub request_frame_fits_registered_span: bool,
    pub response_frame_fits_registered_span: bool,
    pub request_response_headers_match: bool,
    pub endpoints_validated: bool,
    pub registered_spans_match_endpoint_plan: bool,
    pub app_transport_implemented: bool,
    pub app_transport_blocker: String,
}

pub fn verbs_host_protocol_v2_endpoint_plan(
    request_frame: &[u8],
    response_frame: &[u8],
    registration_alignment_bytes: usize,
) -> Result<VerbsHostProtocolV2EndpointPlan> {
    if registration_alignment_bytes == 0 {
        bail!("verbs-host ProtocolV2 endpoint registration alignment must be non-zero");
    }
    let request_view = ExpertProtocolV2RequestView::parse(request_frame)
        .context("verbs-host endpoint plan request frame is not valid ProtocolV2")?;
    let response_view = ExpertProtocolV2ResponseView::parse(response_frame)
        .context("verbs-host endpoint plan response frame is not valid ProtocolV2")?;
    let request_frame_bytes = request_view.wire_stats().wire_bytes;
    let response_frame_bytes = response_view.wire_stats().wire_bytes;
    let request_registered_span_bytes =
        align_up(request_frame_bytes, registration_alignment_bytes)?;
    let response_registered_span_bytes =
        align_up(response_frame_bytes, registration_alignment_bytes)?;

    let capabilities = crate::verbs_host_capabilities();

    Ok(VerbsHostProtocolV2EndpointPlan {
        protocol: "ExpertProtocolV2".to_owned(),
        data_plane: "rc-qp-send-recv".to_owned(),
        control_plane: "tcp-qp-gid-psn-handshake".to_owned(),
        memory: "registered-host-frame-arenas".to_owned(),
        polling: "busy-poll-cq".to_owned(),
        request_frame_bytes,
        response_frame_bytes,
        request_logical_payload_bytes: request_view.wire_stats().logical_payload_bytes,
        response_logical_payload_bytes: response_view.wire_stats().logical_payload_bytes,
        request_rows: request_view.header.row_count as usize,
        response_rows: response_view.header.row_count as usize,
        registration_alignment_bytes,
        request_registered_span_bytes,
        response_registered_span_bytes,
        total_registered_span_bytes: request_registered_span_bytes
            .checked_add(response_registered_span_bytes)
            .context("verbs-host ProtocolV2 endpoint registered span overflow")?,
        request_registration_slack_bytes: request_registered_span_bytes
            .checked_sub(request_frame_bytes)
            .context("verbs-host request registered span smaller than frame")?,
        response_registration_slack_bytes: response_registered_span_bytes
            .checked_sub(response_frame_bytes)
            .context("verbs-host response registered span smaller than frame")?,
        request_registered_span_aligned: request_registered_span_bytes
            % registration_alignment_bytes
            == 0,
        response_registered_span_aligned: response_registered_span_bytes
            % registration_alignment_bytes
            == 0,
        queue_pairs_per_peer: 1,
        send_work_requests_per_roundtrip: 2,
        recv_work_requests_per_roundtrip: 2,
        scatter_gather_entries_per_message: 1,
        requires_peer_qp_num: true,
        requires_peer_psn: true,
        requires_peer_gid: true,
        requires_registered_host_buffers: true,
        app_transport_implemented: capabilities.app_transport_implemented,
        app_transport_blocker: capabilities.app_transport_status,
    })
}

pub fn verbs_host_protocol_v2_round_trip_plan(
    endpoint_plan: &VerbsHostProtocolV2EndpointPlan,
    handshake_validation: &VerbsHostProtocolV2HandshakeValidation,
    request_frame: &[u8],
    response_frame: &[u8],
) -> Result<VerbsHostProtocolV2RoundTripPlan> {
    if !handshake_validation.validated {
        bail!("verbs-host ProtocolV2 round trip requires a validated handshake");
    }
    if handshake_validation.protocol != endpoint_plan.protocol {
        bail!(
            "verbs-host ProtocolV2 round trip handshake protocol {} does not match endpoint plan {}",
            handshake_validation.protocol,
            endpoint_plan.protocol
        );
    }
    if handshake_validation.control_plane != endpoint_plan.control_plane {
        bail!(
            "verbs-host ProtocolV2 round trip handshake control_plane {} does not match endpoint plan {}",
            handshake_validation.control_plane,
            endpoint_plan.control_plane
        );
    }
    if !handshake_validation.client_sends_request {
        bail!("verbs-host ProtocolV2 round trip requires client_sends_request");
    }
    if !handshake_validation.server_sends_response {
        bail!("verbs-host ProtocolV2 round trip requires server_sends_response");
    }
    if !handshake_validation.peer_qp_num_present {
        bail!("verbs-host ProtocolV2 round trip requires peer qp_num descriptors");
    }
    if !handshake_validation.peer_psn_present {
        bail!("verbs-host ProtocolV2 round trip requires peer psn descriptors");
    }
    if !handshake_validation.peer_gid_present {
        bail!("verbs-host ProtocolV2 round trip requires peer gid descriptors");
    }
    if !handshake_validation.registered_spans_match_endpoint_plan {
        bail!("verbs-host ProtocolV2 round trip requires registered spans to match endpoint plan");
    }
    if endpoint_plan.send_work_requests_per_roundtrip != 2 {
        bail!(
            "verbs-host ProtocolV2 round trip endpoint plan send_work_requests_per_roundtrip {} does not match required request+response sends",
            endpoint_plan.send_work_requests_per_roundtrip
        );
    }
    if endpoint_plan.recv_work_requests_per_roundtrip != 2 {
        bail!(
            "verbs-host ProtocolV2 round trip endpoint plan recv_work_requests_per_roundtrip {} does not match required request+response receives",
            endpoint_plan.recv_work_requests_per_roundtrip
        );
    }
    if endpoint_plan.scatter_gather_entries_per_message != 1 {
        bail!(
            "verbs-host ProtocolV2 round trip currently requires one SGE per frame, got {}",
            endpoint_plan.scatter_gather_entries_per_message
        );
    }

    let request_view = ExpertProtocolV2RequestView::parse(request_frame)
        .context("verbs-host round trip request frame is not valid ProtocolV2")?;
    let response_view = ExpertProtocolV2ResponseView::parse(response_frame)
        .context("verbs-host round trip response frame is not valid ProtocolV2")?;
    let request_stats = request_view.wire_stats();
    let response_stats = response_view.wire_stats();

    validate_round_trip_usize(
        "request frame bytes",
        request_stats.wire_bytes,
        endpoint_plan.request_frame_bytes,
    )?;
    validate_round_trip_usize(
        "response frame bytes",
        response_stats.wire_bytes,
        endpoint_plan.response_frame_bytes,
    )?;
    validate_round_trip_usize(
        "request logical payload bytes",
        request_stats.logical_payload_bytes,
        endpoint_plan.request_logical_payload_bytes,
    )?;
    validate_round_trip_usize(
        "response logical payload bytes",
        response_stats.logical_payload_bytes,
        endpoint_plan.response_logical_payload_bytes,
    )?;
    validate_round_trip_usize(
        "request rows",
        request_view.header.row_count as usize,
        endpoint_plan.request_rows,
    )?;
    validate_round_trip_usize(
        "response rows",
        response_view.header.row_count as usize,
        endpoint_plan.response_rows,
    )?;

    if response_view.header.request_id != request_view.header.request_id {
        bail!(
            "verbs-host ProtocolV2 round trip response request_id {} does not match request {}",
            response_view.header.request_id,
            request_view.header.request_id
        );
    }
    if response_view.header.placement_version != request_view.header.placement_version {
        bail!(
            "verbs-host ProtocolV2 round trip response placement_version {} does not match request {}",
            response_view.header.placement_version,
            request_view.header.placement_version
        );
    }
    if response_view.header.layer_id != request_view.header.layer_id {
        bail!(
            "verbs-host ProtocolV2 round trip response layer_id {} does not match request {}",
            response_view.header.layer_id,
            request_view.header.layer_id
        );
    }
    if response_view.header.row_count != request_view.header.row_count {
        bail!(
            "verbs-host ProtocolV2 round trip response row_count {} does not match request {}",
            response_view.header.row_count,
            request_view.header.row_count
        );
    }

    let request_frame_fits_registered_span =
        request_stats.wire_bytes <= endpoint_plan.request_registered_span_bytes;
    if !request_frame_fits_registered_span {
        bail!(
            "verbs-host ProtocolV2 round trip request frame bytes {} exceed registered span {}",
            request_stats.wire_bytes,
            endpoint_plan.request_registered_span_bytes
        );
    }
    let response_frame_fits_registered_span =
        response_stats.wire_bytes <= endpoint_plan.response_registered_span_bytes;
    if !response_frame_fits_registered_span {
        bail!(
            "verbs-host ProtocolV2 round trip response frame bytes {} exceed registered span {}",
            response_stats.wire_bytes,
            endpoint_plan.response_registered_span_bytes
        );
    }

    Ok(VerbsHostProtocolV2RoundTripPlan {
        protocol: endpoint_plan.protocol.clone(),
        data_plane: endpoint_plan.data_plane.clone(),
        control_plane: endpoint_plan.control_plane.clone(),
        memory: endpoint_plan.memory.clone(),
        polling: endpoint_plan.polling.clone(),
        client_host: handshake_validation.client_host.clone(),
        server_host: handshake_validation.server_host.clone(),
        request_id: request_view.header.request_id,
        placement_version: request_view.header.placement_version,
        layer_id: request_view.header.layer_id,
        request_frame_bytes: request_stats.wire_bytes,
        response_frame_bytes: response_stats.wire_bytes,
        request_logical_payload_bytes: request_stats.logical_payload_bytes,
        response_logical_payload_bytes: response_stats.logical_payload_bytes,
        request_rows: request_view.header.row_count as usize,
        response_rows: response_view.header.row_count as usize,
        request_registered_span_bytes: endpoint_plan.request_registered_span_bytes,
        response_registered_span_bytes: endpoint_plan.response_registered_span_bytes,
        client_send_frame_bytes: endpoint_plan.request_frame_bytes,
        client_recv_frame_bytes: endpoint_plan.response_frame_bytes,
        server_send_frame_bytes: endpoint_plan.response_frame_bytes,
        server_recv_frame_bytes: endpoint_plan.request_frame_bytes,
        client_send_registered_span_bytes: endpoint_plan.request_registered_span_bytes,
        client_recv_registered_span_bytes: endpoint_plan.response_registered_span_bytes,
        server_send_registered_span_bytes: endpoint_plan.response_registered_span_bytes,
        server_recv_registered_span_bytes: endpoint_plan.request_registered_span_bytes,
        client_send_work_requests: 1,
        client_recv_work_requests: 1,
        server_send_work_requests: 1,
        server_recv_work_requests: 1,
        total_work_requests: 4,
        scatter_gather_entries_per_message: endpoint_plan.scatter_gather_entries_per_message,
        request_frame_fits_registered_span,
        response_frame_fits_registered_span,
        request_response_headers_match: true,
        endpoints_validated: handshake_validation.validated,
        registered_spans_match_endpoint_plan: handshake_validation
            .registered_spans_match_endpoint_plan,
        app_transport_implemented: endpoint_plan.app_transport_implemented,
        app_transport_blocker: endpoint_plan.app_transport_blocker.clone(),
    })
}

pub fn verbs_host_protocol_v2_handshake_contract(
    endpoint_plan: &VerbsHostProtocolV2EndpointPlan,
) -> VerbsHostProtocolV2HandshakeContract {
    VerbsHostProtocolV2HandshakeContract {
        protocol: endpoint_plan.protocol.clone(),
        control_plane: endpoint_plan.control_plane.clone(),
        descriptor_fields: [
            "role",
            "host",
            "port_num",
            "qp_num",
            "psn",
            "gid_hex",
            "send_frame_bytes",
            "recv_frame_bytes",
            "send_registered_span_bytes",
            "recv_registered_span_bytes",
            "max_send_wr",
            "max_recv_wr",
            "max_sge",
        ]
        .iter()
        .map(|field| (*field).to_owned())
        .collect(),
        client_role: "client".to_owned(),
        server_role: "server".to_owned(),
        client_send_frame_bytes: endpoint_plan.request_frame_bytes,
        client_recv_frame_bytes: endpoint_plan.response_frame_bytes,
        server_send_frame_bytes: endpoint_plan.response_frame_bytes,
        server_recv_frame_bytes: endpoint_plan.request_frame_bytes,
        client_send_registered_span_bytes: endpoint_plan.request_registered_span_bytes,
        client_recv_registered_span_bytes: endpoint_plan.response_registered_span_bytes,
        server_send_registered_span_bytes: endpoint_plan.response_registered_span_bytes,
        server_recv_registered_span_bytes: endpoint_plan.request_registered_span_bytes,
        requires_peer_qp_num: endpoint_plan.requires_peer_qp_num,
        requires_peer_psn: endpoint_plan.requires_peer_psn,
        requires_peer_gid: endpoint_plan.requires_peer_gid,
        requires_registered_host_buffers: endpoint_plan.requires_registered_host_buffers,
        descriptor_validation_available: true,
    }
}

pub fn verbs_host_validate_protocol_v2_handshake(
    endpoint_plan: &VerbsHostProtocolV2EndpointPlan,
    client: &VerbsHostRcEndpointDescriptor,
    server: &VerbsHostRcEndpointDescriptor,
) -> Result<VerbsHostProtocolV2HandshakeValidation> {
    validate_endpoint_descriptor(endpoint_plan, client, "client")?;
    validate_endpoint_descriptor(endpoint_plan, server, "server")?;
    if client.host == server.host {
        bail!("verbs-host ProtocolV2 handshake client/server hosts must differ");
    }

    validate_endpoint_direction(
        endpoint_plan,
        client,
        endpoint_plan.request_frame_bytes,
        endpoint_plan.response_frame_bytes,
        endpoint_plan.request_registered_span_bytes,
        endpoint_plan.response_registered_span_bytes,
        "client",
    )?;
    validate_endpoint_direction(
        endpoint_plan,
        server,
        endpoint_plan.response_frame_bytes,
        endpoint_plan.request_frame_bytes,
        endpoint_plan.response_registered_span_bytes,
        endpoint_plan.request_registered_span_bytes,
        "server",
    )?;

    Ok(VerbsHostProtocolV2HandshakeValidation {
        protocol: endpoint_plan.protocol.clone(),
        control_plane: endpoint_plan.control_plane.clone(),
        client_host: client.host.clone(),
        server_host: server.host.clone(),
        client_sends_request: true,
        server_sends_response: true,
        peer_qp_num_present: endpoint_plan.requires_peer_qp_num
            && client.qp_num != 0
            && server.qp_num != 0,
        peer_psn_present: endpoint_plan.requires_peer_psn
            && client.psn <= 0x00ff_ffff
            && server.psn <= 0x00ff_ffff,
        peer_gid_present: endpoint_plan.requires_peer_gid
            && valid_gid_hex(&client.gid_hex)
            && valid_gid_hex(&server.gid_hex),
        registered_spans_match_endpoint_plan: true,
        validated: true,
    })
}

pub async fn verbs_host_protocol_v2_expert_request_roundtrip(
    addr: SocketAddr,
    request: &ExpertRequest,
    config: TcpTransportConfig,
) -> Result<ExpertResponse> {
    let protocol_v2_request = protocol_v2_request_from_expert_request(request)?;
    let protocol_v2_response =
        verbs_host_protocol_v2_roundtrip(addr, &protocol_v2_request, config).await?;
    expert_response_from_protocol_v2_response(request, &protocol_v2_response)
}

pub async fn verbs_host_protocol_v2_roundtrip(
    addr: SocketAddr,
    request: &ExpertProtocolV2Request,
    config: TcpTransportConfig,
) -> Result<ExpertProtocolV2Response> {
    let request = request.clone();
    tokio::task::spawn_blocking(move || {
        verbs_host_protocol_v2_roundtrip_blocking(addr, request, config)
    })
    .await
    .context("verbs-host ProtocolV2 roundtrip worker panicked")?
}

enum VerbsHostProtocolV2PersistentCommand {
    Roundtrip {
        request: ExpertProtocolV2Request,
        response_tx: tokio::sync::oneshot::Sender<Result<Vec<u8>>>,
    },
    RoundtripChunks {
        request: ExpertProtocolV2Request,
        stream_id: usize,
        chunk_tx: tokio::sync::mpsc::UnboundedSender<VerbsHostProtocolV2ResponseChunk>,
        response_tx: tokio::sync::oneshot::Sender<Result<VerbsHostProtocolV2ResponseStreamStats>>,
    },
    Reset,
    Shutdown,
}

struct VerbsHostProtocolV2CqPollRequest {
    library: Arc<NativeLibrary>,
    endpoint_handle: usize,
    max_send_completions: u32,
    max_recv_completions: u32,
    completed_send_completions: u32,
    poll_iterations: u32,
    deadline: Instant,
    response_tx: mpsc::SyncSender<Result<CuteafdRdmaRcCompletionStats>>,
}

struct VerbsHostProtocolV2CqWaiter {
    response_tx: mpsc::SyncSender<Result<CuteafdRdmaRcCompletionStats>>,
    response_rx: mpsc::Receiver<Result<CuteafdRdmaRcCompletionStats>>,
}

impl VerbsHostProtocolV2CqWaiter {
    fn new() -> Self {
        let (response_tx, response_rx) = mpsc::sync_channel(1);
        Self {
            response_tx,
            response_rx,
        }
    }
}

enum VerbsHostProtocolV2CqHarvesterCommand {
    Poll(VerbsHostProtocolV2CqPollRequest),
    Shutdown,
}

pub(crate) struct VerbsHostProtocolV2CqHarvester {
    execution_lane: u32,
    tx: mpsc::Sender<VerbsHostProtocolV2CqHarvesterCommand>,
    join: Mutex<Option<thread::JoinHandle<()>>>,
}

impl VerbsHostProtocolV2CqHarvester {
    fn wait_for_response(
        &self,
        endpoint: &NativeRdmaEndpoint,
        waiter: &VerbsHostProtocolV2CqWaiter,
        max_send_completions: u32,
        max_recv_completions: u32,
        timeout: Duration,
    ) -> Result<CuteafdRdmaRcCompletionStats> {
        anyhow::ensure!(
            max_recv_completions > 0,
            "verbs-host CQ harvester requires a receive completion target"
        );
        let deadline = Instant::now()
            .checked_add(timeout)
            .context("verbs-host CQ harvester deadline overflow")?;
        self.tx
            .send(VerbsHostProtocolV2CqHarvesterCommand::Poll(
                VerbsHostProtocolV2CqPollRequest {
                    library: Arc::clone(&endpoint.library),
                    endpoint_handle: endpoint.info.handle as usize,
                    max_send_completions,
                    max_recv_completions,
                    completed_send_completions: 0,
                    poll_iterations: 0,
                    deadline,
                    response_tx: waiter.response_tx.clone(),
                },
            ))
            .with_context(|| {
                format!(
                    "submitting verbs-host CQ poll to lane {} harvester",
                    self.execution_lane
                )
            })?;
        waiter.response_rx.recv().with_context(|| {
            format!(
                "receiving verbs-host CQ poll result from lane {} harvester",
                self.execution_lane
            )
        })?
    }
}

impl Drop for VerbsHostProtocolV2CqHarvester {
    fn drop(&mut self) {
        let _ = self
            .tx
            .send(VerbsHostProtocolV2CqHarvesterCommand::Shutdown);
        let Some(join) = self.join.get_mut().ok().and_then(Option::take) else {
            return;
        };
        if thread::current().id() != join.thread().id() {
            let _ = join.join();
        }
    }
}


struct VerbsHostProtocolV2PinnedResponseFrame {
    library: Arc<NativeLibrary>,
    buffer: CuteafdHostBuffer,
    len: usize,
    audit_owner: String,
}

// The native allocation is portable CUDA-pinned host storage. Ownership of a
// completed response frame moves from the verbs worker to the scheduler and
// back through the recycle channel, but the pointer is never accessed after
// the frame is recycled.
unsafe impl Send for VerbsHostProtocolV2PinnedResponseFrame {}
// A completed frame is immutable while it is exposed through a payload. Drop
// requires unique ownership before the allocation can return to the pool.
unsafe impl Sync for VerbsHostProtocolV2PinnedResponseFrame {}

impl VerbsHostProtocolV2PinnedResponseFrame {
    fn new(library: Arc<NativeLibrary>, len: usize, audit_owner: &str) -> Result<Self> {
        let _owner = cuteafd_ffi::memory_ledger::owner(audit_owner);
        let buffer = library
            .alloc_host_buffer(len, cuteafd_ffi::memory_ledger::tag(cuteafd_ffi::memory_ledger::MemoryKind::Transport, audit_owner))
            .context("allocating pinned verbs-host response frame")?;
        Ok(Self {
            library,
            buffer,
            len,
            audit_owner: audit_owner.into(),
        })
    }

    fn resize(&mut self, len: usize) -> Result<()> {
        anyhow::ensure!(
            len <= self.buffer.bytes,
            "pinned verbs-host response frame bytes {len} exceed capacity {}",
            self.buffer.bytes
        );
        self.len = len;
        Ok(())
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.buffer.ptr.cast::<u8>(), self.len) }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.buffer.ptr.cast::<u8>(), self.len) }
    }

    fn payload_host_buffer(&self, start: usize, end: usize) -> Option<CuteafdHostBuffer> {
        if self.buffer.flags & CUTEAFD_HOST_BUFFER_FLAG_PINNED == 0 {
            return None;
        }
        Some(CuteafdHostBuffer {
            ptr: unsafe { self.buffer.ptr.cast::<u8>().add(start).cast() },
            bytes: end - start,
            flags: self.buffer.flags,
        })
    }
}

impl Drop for VerbsHostProtocolV2PinnedResponseFrame {
    fn drop(&mut self) {
        if self.buffer.ptr.is_null() {
            return;
        }
        let _ = self.library.free_host_buffer(&mut self.buffer);
        self.buffer = CuteafdHostBuffer::default();
    }
}

enum VerbsHostProtocolV2ResponseFrame {
    Bytes(Vec<u8>),
    Pinned(VerbsHostProtocolV2PinnedResponseFrame),
    Registered(RegisteredResponseFrame),
}

impl AsRef<[u8]> for VerbsHostProtocolV2ResponseFrame {
    fn as_ref(&self) -> &[u8] {
        match self {
            Self::Bytes(bytes) => bytes,
            Self::Pinned(frame) => frame.as_slice(),
            Self::Registered(frame) => frame.as_slice(),
        }
    }
}

impl AsMut<[u8]> for VerbsHostProtocolV2ResponseFrame {
    fn as_mut(&mut self) -> &mut [u8] {
        match self {
            Self::Bytes(bytes) => bytes,
            Self::Pinned(frame) => frame.as_mut_slice(),
            Self::Registered(frame) => frame.as_mut_slice(),
        }
    }
}

pub struct VerbsHostProtocolV2ResponsePayload {
    bytes: Option<Vec<u8>>,
    pinned_frame: Option<VerbsHostProtocolV2PinnedResponseFrame>,
    registered_frame: Option<RegisteredResponseFrame>,
    payload_start: usize,
    payload_end: usize,
    recycle_tx: Option<mpsc::Sender<Vec<u8>>>,
    pinned_recycle_tx: Option<mpsc::Sender<VerbsHostProtocolV2PinnedResponseFrame>>,
}

impl VerbsHostProtocolV2ResponsePayload {
    #[cfg(test)]
    fn from_frame(
        bytes: Vec<u8>,
        payload_start: usize,
        payload_end: usize,
        recycle_tx: mpsc::Sender<Vec<u8>>,
    ) -> Result<Self> {
        if payload_start > payload_end || payload_end > bytes.len() {
            bail!(
                "ProtocolV2 response payload range {payload_start}..{payload_end} exceeds frame bytes {}",
                bytes.len()
            );
        }
        Ok(Self {
            bytes: Some(bytes),
            pinned_frame: None,
            registered_frame: None,
            payload_start,
            payload_end,
            recycle_tx: Some(recycle_tx),
            pinned_recycle_tx: None,
        })
    }

    fn from_response_frame(
        frame: VerbsHostProtocolV2ResponseFrame,
        payload_start: usize,
        payload_end: usize,
        recycle_tx: mpsc::Sender<Vec<u8>>,
        pinned_recycle_tx: mpsc::Sender<VerbsHostProtocolV2PinnedResponseFrame>,
    ) -> Result<Self> {
        let frame_len = frame.as_ref().len();
        if payload_start > payload_end || payload_end > frame_len {
            bail!(
                "ProtocolV2 response payload range {payload_start}..{payload_end} exceeds frame bytes {frame_len}"
            );
        }
        Ok(match frame {
            VerbsHostProtocolV2ResponseFrame::Bytes(bytes) => Self {
                bytes: Some(bytes),
                pinned_frame: None,
                registered_frame: None,
                payload_start,
                payload_end,
                recycle_tx: Some(recycle_tx),
                pinned_recycle_tx: None,
            },
            VerbsHostProtocolV2ResponseFrame::Pinned(frame) => Self {
                bytes: None,
                pinned_frame: Some(frame),
                registered_frame: None,
                payload_start,
                payload_end,
                recycle_tx: None,
                pinned_recycle_tx: Some(pinned_recycle_tx),
            },
            VerbsHostProtocolV2ResponseFrame::Registered(frame) => Self {
                bytes: None, pinned_frame: None, registered_frame: Some(frame),
                payload_start, payload_end, recycle_tx: None, pinned_recycle_tx: None,
            },
        })
    }

    pub fn from_owned(bytes: Vec<u8>) -> Self {
        let payload_end = bytes.len();
        Self {
            bytes: Some(bytes),
            pinned_frame: None,
            registered_frame: None,
            payload_start: 0,
            payload_end,
            recycle_tx: None,
            pinned_recycle_tx: None,
        }
    }

    /// Return the exact payload subview when the streamed response frame is
    /// backed by CUDA-pinned host storage (a copied frame or an owned receive
    /// slot). The view remains valid only while this payload object is alive.
    pub fn pinned_host_buffer(&self) -> Option<CuteafdHostBuffer> {
        if let Some(frame) = &self.registered_frame {
            return Some(frame.payload_host_buffer(self.payload_start, self.payload_end));
        }
        self.pinned_frame
            .as_ref()?
            .payload_host_buffer(self.payload_start, self.payload_end)
    }

    /// Passive startup/test inventory. A receive slot keeps its whole endpoint
    /// alive; the aggregate deduplicates that backing against the live session.
    pub fn allocation_census(&self, owner: &str) -> TransportAllocationCensus {
        let mut census = TransportAllocationCensus::default();
        if let Some(frame) = &self.pinned_frame {
            census.host_buffer(format!("{owner}.copy"), frame.buffer);
            if let Some(receipt) = census.host.last_mut() { receipt.audit_owner = Some(frame.audit_owner.clone()); }
            census.pinned_frame_audits.push(PinnedFrameAudit::observe(&frame.audit_owner));
        }
        if let Some(frame) = &self.registered_frame {
            census.extend(frame.allocation_census(owner));
        }
        census
    }

    /// True when this owner retains an unposted receive slot, rather than a
    /// copied response frame. Releasing it permits the next local dispatch.
    pub fn retains_receive_slot(&self) -> bool { self.registered_frame.is_some() }

    pub fn into_vec(mut self) -> Vec<u8> {
        if self.recycle_tx.is_none()
            && self.payload_start == 0
            && self.payload_end == self.bytes.as_ref().map_or(0, Vec::len)
        {
            return self.bytes.take().unwrap_or_default();
        }
        self.as_ref().to_vec()
    }
}

impl AsRef<[u8]> for VerbsHostProtocolV2ResponsePayload {
    fn as_ref(&self) -> &[u8] {
        if let Some(bytes) = self.bytes.as_deref() {
            &bytes[self.payload_start..self.payload_end]
        } else if let Some(frame) = self.pinned_frame.as_ref() {
            &frame.as_slice()[self.payload_start..self.payload_end]
        } else if let Some(frame) = &self.registered_frame {
            &frame.as_slice()[self.payload_start..self.payload_end]
        } else {
            &[]
        }
    }
}

impl std::fmt::Debug for VerbsHostProtocolV2ResponsePayload {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("VerbsHostProtocolV2ResponsePayload")
            .field("bytes", &self.as_ref().len())
            .field("frame_backed", &self.recycle_tx.is_some())
            .finish()
    }
}

impl PartialEq for VerbsHostProtocolV2ResponsePayload {
    fn eq(&self, other: &Self) -> bool {
        self.as_ref() == other.as_ref()
    }
}

impl Eq for VerbsHostProtocolV2ResponsePayload {}

impl Drop for VerbsHostProtocolV2ResponsePayload {
    fn drop(&mut self) {
        if let Some(mut bytes) = self.bytes.take() {
            if let Some(recycle_tx) = &self.recycle_tx {
                bytes.clear();
                let _ = recycle_tx.send(bytes);
            }
        }
        if let Some(frame) = self.pinned_frame.take() {
            if let Some(recycle_tx) = &self.pinned_recycle_tx {
                let _ = recycle_tx.send(frame);
            }
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn transport_census_observes_native_pinned_recycle_queue_without_consuming_it() -> Result<()> {
    let root = cuteafd_core::paths::builds_root().context("CuteAFD builds root unavailable")?;
    cuteafd_core::paths::assert_safe_build_filesystem(&root).map_err(anyhow::Error::msg)?;
    std::fs::create_dir_all(&root)?;
    let directory = tempfile::Builder::new().prefix("transport-census-").tempdir_in(root)?;
    let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_in(directory.path())?;
    let library = Arc::new(fixture.load()?);
    let owner = format!("fixture.{}.pinned_frames", directory.path().display());
    let frame = VerbsHostProtocolV2PinnedResponseFrame::new(library, 1024, &owner)?;
    let actual = (frame.buffer.ptr as u64, frame.buffer.bytes as u64);
    let (bytes_tx, _bytes_rx) = mpsc::channel();
    let (pinned_tx, pinned_rx) = mpsc::channel();
    let payload = VerbsHostProtocolV2ResponsePayload::from_response_frame(
        VerbsHostProtocolV2ResponseFrame::Pinned(frame), 16, 128, bytes_tx, pinned_tx.clone())?;
    let before = fixture.events()?;
    let mut held = payload.allocation_census("held");
    held.resolve_recycled_frames();
    assert!(held.unclassified.is_empty());
    assert_eq!(held.host.len(), 1, "held payload charges the whole actual allocation, not only its subview");
    assert_eq!((held.host[0].address, held.host[0].bytes), actual);
    assert_eq!(fixture.events()?, before);
    drop(payload);
    let before = fixture.events()?;
    let mut recycled = TransportAllocationCensus::default();
    recycled.pinned_frame_audits.push(PinnedFrameAudit::observe(&owner));
    recycled.resolve_recycled_frames();
    assert!(recycled.unclassified.is_empty());
    assert_eq!(recycled.host.len(), 1);
    assert_eq!((recycled.host[0].address, recycled.host[0].bytes), actual);
    assert!(recycled.host[0].owner.contains("pinned frames in recycle queues (audit-derived)"));
    assert_eq!(fixture.events()?, before);
    let frame = pinned_rx.try_recv().context("census consumed the recycle queue")?;
    assert_eq!((frame.buffer.ptr as u64, frame.buffer.bytes as u64), actual);
    assert!(matches!(pinned_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
    Ok(())
}

#[cfg(test)]
#[test]
fn transport_census_resolves_only_worker_attributed_recycle_frames() {
    use cuteafd_ffi::memory_ledger::{AllocationRecord, Key, Space};
    let record = |address, bytes, owner| AllocationRecord { address, bytes, endpoint: None,
        key: Key { space: Space::Pinned, device: -1, tag: cuteafd_ffi::memory_ledger::Tag::staging("test/transport-fixture"), scope: "fixture", owner: Some(owner), tensor: None, format: None } };
    let visible = TransportHostAllocation { owner: "visible".into(), address: 0x1000, bytes: 512,
        flags: CUTEAFD_HOST_BUFFER_FLAG_PINNED, mapped: None, audit_owner: Some("worker.a".into()) };
    let mut census = TransportAllocationCensus { host: vec![visible.clone()], unclassified: Vec::new(),
        pinned_frame_audits: vec![PinnedFrameAudit { owner: "worker.a".into(),
            records: vec![record(0x1000, 512, "worker.a"), record(0x2000, 768, "worker.a")] }] };
    census.resolve_recycled_frames();
    assert!(census.unclassified.is_empty());
    assert_eq!(census.host.len(), 2);
    assert_eq!(census.host[1].address, 0x2000);
    assert_eq!(census.host[1].bytes, 768);
    assert!(census.host[1].owner.contains("pinned frames in recycle queues (audit-derived)"));
    assert_eq!(census.host.iter().map(|frame| frame.bytes).sum::<u64>(), 1280);
    census.resolve_recycled_frames();
    assert_eq!(census.host.len(), 2);
    let mut missing = TransportAllocationCensus { host: vec![visible], unclassified: Vec::new(),
        pinned_frame_audits: vec![PinnedFrameAudit { owner: "worker.a".into(), records: Vec::new() }] };
    missing.resolve_recycled_frames();
    assert_eq!(missing.host.len(), 1);
    assert!(missing.unclassified[0].reason.contains("cannot attribute"));
}

#[cfg(test)]
#[test]
fn transport_census_preserves_exact_endpoint_views_and_unavailable_reason() {
    let view = CuteafdRdmaRcEndpointBufferView {
        host_ptr: std::ptr::without_provenance_mut(0x1000),
        device_ptr: std::ptr::without_provenance_mut(0x9000),
        bytes: 12288, device_id: 1,
        host_flags: CUTEAFD_HOST_BUFFER_FLAG_PINNED | CUTEAFD_HOST_BUFFER_FLAG_MAPPED,
    };
    let mut census = TransportAllocationCensus::default();
    census.endpoint_view("rank.0.receive".into(), Ok(view));
    assert_eq!(census.host, [TransportHostAllocation { owner: "rank.0.receive".into(),
        address: view.host_ptr as u64, bytes: view.bytes as u64, flags: view.host_flags,
        mapped: Some(TransportDeviceAlias { address: view.device_ptr as u64, device: view.device_id }), audit_owner: None }]);
    assert!(census.unclassified.is_empty());
    census.endpoint_view("rank.0.send".into(), Err(anyhow::anyhow!("getter unavailable")));
    assert_eq!(census.host.len(), 1);
    assert_eq!(census.unclassified.len(), 1);
    assert_eq!(census.unclassified[0].owner, "rank.0.send");
    assert!(census.unclassified[0].reason.contains("getter unavailable"));
    // An absent ordinary/pinned copied frame is not a manufactured owner.
    assert!(VerbsHostProtocolV2ResponsePayload::from_owned(vec![1, 2]).allocation_census("copy").host.is_empty());
}

#[cfg(test)]
#[test]
fn verbs_response_payload_recycles_frame_storage() -> Result<()> {
    let (recycle_tx, recycle_rx) = mpsc::channel();
    let payload =
        VerbsHostProtocolV2ResponsePayload::from_frame(vec![9_u8, 1, 2, 3, 8], 1, 4, recycle_tx)?;
    assert_eq!(payload.as_ref(), &[1, 2, 3]);
    drop(payload);
    let recycled = recycle_rx.recv()?;
    assert!(recycled.is_empty());
    assert!(recycled.capacity() >= 5);

    let owned = VerbsHostProtocolV2ResponsePayload::from_owned(vec![4, 5, 6]);
    assert_eq!(owned.into_vec(), vec![4, 5, 6]);
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires CUDA native library"]
fn verbs_response_payload_exposes_and_recycles_pinned_subview() -> Result<()> {
    let library = load_verbs_host_native_library()?;
    let mut frame = VerbsHostProtocolV2PinnedResponseFrame::new(library, 5, "fixture.pinned_frames")?;
    frame.as_mut_slice().copy_from_slice(&[9, 1, 2, 3, 8]);
    let frame_ptr = frame.buffer.ptr;
    let (bytes_recycle_tx, _bytes_recycle_rx) = mpsc::channel();
    let (pinned_recycle_tx, pinned_recycle_rx) = mpsc::channel();
    let payload = VerbsHostProtocolV2ResponsePayload::from_response_frame(
        VerbsHostProtocolV2ResponseFrame::Pinned(frame),
        1,
        4,
        bytes_recycle_tx,
        pinned_recycle_tx,
    )?;
    assert_eq!(payload.as_ref(), &[1, 2, 3]);
    let pinned = payload
        .pinned_host_buffer()
        .context("pinned response payload did not expose a host buffer")?;
    assert_eq!(pinned.ptr, unsafe { frame_ptr.cast::<u8>().add(1).cast() });
    assert_eq!(pinned.bytes, 3);
    assert_ne!(pinned.flags & CUTEAFD_HOST_BUFFER_FLAG_PINNED, 0);
    drop(payload);
    let recycled = pinned_recycle_rx.recv()?;
    assert_eq!(recycled.buffer.ptr, frame_ptr);
    assert_eq!(recycled.as_slice(), &[9, 1, 2, 3, 8]);
    Ok(())
}

#[derive(Debug)]
pub struct VerbsHostProtocolV2ResponseChunk {
    pub stream_id: usize,
    pub header: ExpertProtocolV2ResponseHeader,
    pub row_indices: Option<Vec<u32>>,
    pub partial_output_payload: VerbsHostProtocolV2ResponsePayload,
    pub wire_bytes: usize,
    /// The payload was received straight into the session's device landing
    /// range (see [`DeviceLanding`]); `partial_output_payload` is empty.
    pub landed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerbsHostProtocolV2ResponseStreamStats {
    pub response_frames: usize,
    pub response_wire_bytes: usize,
    pub response_executor_id: u64,
}







#[derive(Clone)]
pub struct VerbsHostProtocolV2PersistentClient {
    inner: Arc<VerbsHostProtocolV2PersistentClientInner>,
}

pub struct VerbsHostProtocolV2PendingResponse {
    addr: SocketAddr,
    response_rx: tokio::sync::oneshot::Receiver<Result<Vec<u8>>>,
}

impl VerbsHostProtocolV2PendingResponse {
    pub fn wait_response_frame(self) -> Result<Vec<u8>> {
        self.response_rx.blocking_recv().with_context(|| {
            format!(
                "receiving blocking verbs-host ProtocolV2 persistent response from {}",
                self.addr
            )
        })?
    }

    pub fn wait(self) -> Result<ExpertProtocolV2Response> {
        let frame = self.wait_response_frame()?;
        ExpertProtocolV2Response::decode(&frame)
            .context("decoding blocking persistent verbs-host ProtocolV2 response frame")
    }

    async fn receive_response_frame(self) -> Result<Vec<u8>> {
        self.response_rx.await.with_context(|| {
            format!(
                "receiving verbs-host ProtocolV2 persistent roundtrip response from {}",
                self.addr
            )
        })?
    }
}

struct VerbsHostProtocolV2PersistentClientInner {
    addr: SocketAddr,
    execution_lane: u32,
    tx: mpsc::Sender<VerbsHostProtocolV2PersistentCommand>,
    chunk_sequence_lock: tokio::sync::Mutex<()>,
    join: Mutex<Option<thread::JoinHandle<()>>>,
}

impl VerbsHostProtocolV2PersistentClient {
    pub fn new(addr: SocketAddr, config: TcpTransportConfig) -> Result<Self> {
        Self::new_with_execution_lane(addr, config, 0)
    }

    pub fn new_with_execution_lane(
        addr: SocketAddr,
        config: TcpTransportConfig,
        execution_lane: u32,
    ) -> Result<Self> {
        Self::new_with_execution_lane_and_cq_harvester(addr, config, execution_lane, None)
    }

    pub(crate) fn new_with_execution_lane_and_cq_harvester(
        addr: SocketAddr,
        config: TcpTransportConfig,
        execution_lane: u32,
        cq_harvester: Option<Arc<VerbsHostProtocolV2CqHarvester>>,
    ) -> Result<Self> {
        let (tx, rx) = mpsc::channel();
        let join = thread::Builder::new()
            .name(format!("verbs-v2-client-{addr}-lane-{execution_lane}"))
            .spawn(move || {
                verbs_host_protocol_v2_persistent_client_worker(
                    addr,
                    config,
                    execution_lane,
                    cq_harvester,
                    rx,
                )
            })
            .with_context(|| {
                format!(
                    "spawning verbs-host ProtocolV2 persistent client {addr} lane {execution_lane}"
                )
            })?;
        Ok(Self {
            inner: Arc::new(VerbsHostProtocolV2PersistentClientInner {
                addr,
                execution_lane,
                tx,
                chunk_sequence_lock: tokio::sync::Mutex::new(()),
                join: Mutex::new(Some(join)),
            }),
        })
    }

    pub async fn roundtrip(
        &self,
        request: &ExpertProtocolV2Request,
    ) -> Result<ExpertProtocolV2Response> {
        let frame = self.roundtrip_response_frame(request).await?;
        ExpertProtocolV2Response::decode(&frame)
            .context("decoding persistent verbs-host ProtocolV2 response frame")
    }

    pub async fn roundtrip_response_frame(
        &self,
        request: &ExpertProtocolV2Request,
    ) -> Result<Vec<u8>> {
        let timing_enabled = protocol_v2_transport_timing_enabled();
        let total_started = timing_enabled.then(Instant::now);
        let enqueue_started = timing_enabled.then(Instant::now);
        let pending = self.enqueue_roundtrip(request.clone())?;
        let enqueue_ms = elapsed_ms_optional(enqueue_started);
        let await_started = timing_enabled.then(Instant::now);
        let response = pending.receive_response_frame().await?;
        let await_ms = elapsed_ms_optional(await_started);
        if timing_enabled {
            eprintln!(
                "protocol_v2_verbs_persistent_client_command_timing addr={} execution_lane={} request_id={} layer_id={} rows={} routes={} response_wire_bytes={} enqueue_ms={:.3} await_ms={:.3} total_ms={:.3}",
                self.inner.addr,
                self.inner.execution_lane,
                request.header.request_id,
                request.header.layer_id,
                request.header.row_count,
                request.header.route_count,
                response.len(),
                enqueue_ms,
                await_ms,
                elapsed_ms_optional(total_started)
            );
        }
        Ok(response)
    }

    pub fn enqueue_roundtrip(
        &self,
        request: ExpertProtocolV2Request,
    ) -> Result<VerbsHostProtocolV2PendingResponse> {
        let (response_tx, response_rx) = tokio::sync::oneshot::channel();
        self.inner
            .tx
            .send(VerbsHostProtocolV2PersistentCommand::Roundtrip {
                request,
                response_tx,
            })
            .with_context(|| {
                format!(
                    "sending verbs-host ProtocolV2 persistent roundtrip command to {}",
                    self.inner.addr
                )
            })?;
        Ok(VerbsHostProtocolV2PendingResponse {
            addr: self.inner.addr,
            response_rx,
        })
    }

    pub async fn roundtrip_response_chunks(
        &self,
        request: ExpertProtocolV2Request,
        stream_id: usize,
        chunk_tx: tokio::sync::mpsc::UnboundedSender<VerbsHostProtocolV2ResponseChunk>,
    ) -> Result<VerbsHostProtocolV2ResponseStreamStats> {
        let response_rx = self.enqueue_response_chunks(request, stream_id, chunk_tx)?;
        response_rx.await.with_context(|| {
            format!(
                "receiving verbs-host ProtocolV2 persistent streaming completion from {}",
                self.inner.addr
            )
        })?
    }

    pub async fn roundtrip_response_chunk_sequence(
        &self,
        requests: Vec<ExpertProtocolV2Request>,
        stream_id: usize,
        chunk_tx: tokio::sync::mpsc::UnboundedSender<VerbsHostProtocolV2ResponseChunk>,
    ) -> Result<VerbsHostProtocolV2ResponseStreamStats> {
        anyhow::ensure!(
            !requests.is_empty(),
            "verbs-host ProtocolV2 streamed-ingress sequence must contain requests"
        );
        let response_receivers = {
            let _sequence = self.inner.chunk_sequence_lock.lock().await;
            let mut response_receivers = Vec::with_capacity(requests.len());
            for request in requests {
                response_receivers.push(self.enqueue_response_chunks(
                    request,
                    stream_id,
                    chunk_tx.clone(),
                )?);
            }
            response_receivers
        };

        let mut response_frames = 0_usize;
        let mut response_wire_bytes = 0_usize;
        let mut response_executor_id = None;
        for response_rx in response_receivers {
            let stats = response_rx.await.with_context(|| {
                format!(
                    "receiving verbs-host ProtocolV2 persistent streamed-ingress completion from {}",
                    self.inner.addr
                )
            })??;
            response_frames = response_frames
                .checked_add(stats.response_frames)
                .context("streamed-ingress response frame count overflow")?;
            response_wire_bytes = response_wire_bytes
                .checked_add(stats.response_wire_bytes)
                .context("streamed-ingress response byte count overflow")?;
            if let Some(expected) = response_executor_id {
                anyhow::ensure!(
                    stats.response_executor_id == expected,
                    "streamed-ingress response executor changed from {expected} to {}",
                    stats.response_executor_id
                );
            } else {
                response_executor_id = Some(stats.response_executor_id);
            }
        }
        Ok(VerbsHostProtocolV2ResponseStreamStats {
            response_frames,
            response_wire_bytes,
            response_executor_id: response_executor_id
                .context("streamed-ingress sequence returned no executor identity")?,
        })
    }

    pub(crate) fn enqueue_response_chunks(
        &self,
        request: ExpertProtocolV2Request,
        stream_id: usize,
        chunk_tx: tokio::sync::mpsc::UnboundedSender<VerbsHostProtocolV2ResponseChunk>,
    ) -> Result<tokio::sync::oneshot::Receiver<Result<VerbsHostProtocolV2ResponseStreamStats>>>
    {
        let (response_tx, response_rx) = tokio::sync::oneshot::channel();
        self.inner
            .tx
            .send(VerbsHostProtocolV2PersistentCommand::RoundtripChunks {
                request,
                stream_id,
                chunk_tx,
                response_tx,
            })
            .with_context(|| {
                format!(
                    "sending verbs-host ProtocolV2 persistent streaming roundtrip command to {}",
                    self.inner.addr
                )
            })?;
        Ok(response_rx)
    }

    pub fn reset(&self) {
        let _ = self
            .inner
            .tx
            .send(VerbsHostProtocolV2PersistentCommand::Reset);
    }
}

impl Drop for VerbsHostProtocolV2PersistentClientInner {
    fn drop(&mut self) {
        let _ = self.tx.send(VerbsHostProtocolV2PersistentCommand::Shutdown);
        let Some(join) = self.join.get_mut().ok().and_then(Option::take) else {
            return;
        };
        if thread::current().id() != join.thread().id() {
            let _ = join.join();
        }
    }
}





fn verbs_host_protocol_v2_persistent_client_worker(
    addr: SocketAddr,
    config: TcpTransportConfig,
    execution_lane: u32,
    cq_harvester: Option<Arc<VerbsHostProtocolV2CqHarvester>>,
    rx: mpsc::Receiver<VerbsHostProtocolV2PersistentCommand>,
) {
    let mut session = None;
    let mut deferred = None;
    loop {
        let command = match deferred.take() {
            Some(command) => command,
            None => match rx.recv() {
                Ok(command) => command,
                Err(_) => break,
            },
        };
        match command {
            VerbsHostProtocolV2PersistentCommand::Roundtrip {
                request,
                response_tx,
            } => {
                let result = verbs_host_protocol_v2_persistent_client_roundtrip(
                    addr,
                    &config,
                    execution_lane,
                    cq_harvester.as_ref(),
                    &mut session,
                    &request,
                );
                if result.is_err() {
                    session = None;
                }
                let _ = response_tx.send(result);
            }
            VerbsHostProtocolV2PersistentCommand::RoundtripChunks {
                request,
                stream_id,
                chunk_tx,
                response_tx,
            } => {
                let exit = verbs_host_protocol_v2_persistent_client_chunk_pipeline(
                    addr,
                    &config,
                    execution_lane,
                    cq_harvester.as_ref(),
                    &mut session,
                    VerbsHostProtocolV2QueuedChunkCommand {
                        request,
                        stream_id,
                        chunk_tx,
                        response_tx,
                    },
                    &rx,
                );
                match exit {
                    VerbsHostProtocolV2ChunkPipelineExit::Deferred(command) => {
                        deferred = Some(command);
                    }
                    VerbsHostProtocolV2ChunkPipelineExit::Idle => {}
                    VerbsHostProtocolV2ChunkPipelineExit::Disconnected => break,
                }
            }
            VerbsHostProtocolV2PersistentCommand::Reset => {
                session = None;
            }
            VerbsHostProtocolV2PersistentCommand::Shutdown => break,
        }
    }
}

struct VerbsHostProtocolV2QueuedChunkCommand {
    request: ExpertProtocolV2Request,
    stream_id: usize,
    chunk_tx: tokio::sync::mpsc::UnboundedSender<VerbsHostProtocolV2ResponseChunk>,
    response_tx: tokio::sync::oneshot::Sender<Result<VerbsHostProtocolV2ResponseStreamStats>>,
}

enum VerbsHostProtocolV2ChunkPipelineExit {
    Deferred(VerbsHostProtocolV2PersistentCommand),
    Idle,
    Disconnected,
}

struct VerbsHostProtocolV2PendingChunkRoundtrip {
    request: ExpertProtocolV2Request,
    stream_id: usize,
    chunk_tx: tokio::sync::mpsc::UnboundedSender<VerbsHostProtocolV2ResponseChunk>,
    response_tx: tokio::sync::oneshot::Sender<Result<VerbsHostProtocolV2ResponseStreamStats>>,
    assembler: ProtocolV2ResponseChunkAssembler,
    response_frames: usize,
    response_wire_bytes: usize,
    total_started: Option<Instant>,
    encode_ms: f64,
    expected_response_ms: f64,
    send_ms: f64,
    poll_ms: f64,
    copy_recv_ms: f64,
    post_recv_ms: f64,
    parse_ms: f64,
}

struct VerbsHostProtocolV2ChunkSubmissionTiming {
    total_started: Option<Instant>,
    encode_ms: f64,
    expected_response_ms: f64,
    send_ms: f64,
}

impl VerbsHostProtocolV2PendingChunkRoundtrip {
    fn new(
        command: VerbsHostProtocolV2QueuedChunkCommand,
        timing: VerbsHostProtocolV2ChunkSubmissionTiming,
    ) -> Self {
        let assembler = ProtocolV2ResponseChunkAssembler::validation_only(&command.request);
        Self {
            request: command.request,
            stream_id: command.stream_id,
            chunk_tx: command.chunk_tx,
            response_tx: command.response_tx,
            assembler,
            response_frames: 0,
            response_wire_bytes: 0,
            total_started: timing.total_started,
            encode_ms: timing.encode_ms,
            expected_response_ms: timing.expected_response_ms,
            send_ms: timing.send_ms,
            poll_ms: 0.0,
            copy_recv_ms: 0.0,
            post_recv_ms: 0.0,
            parse_ms: 0.0,
        }
    }

    fn fail(self, message: &str) {
        let _ = self
            .response_tx
            .send(Err(anyhow::anyhow!(message.to_owned())));
    }
}

fn verbs_host_protocol_v2_persistent_client_chunk_pipeline(
    addr: SocketAddr,
    config: &TcpTransportConfig,
    execution_lane: u32,
    cq_harvester: Option<&Arc<VerbsHostProtocolV2CqHarvester>>,
    session: &mut Option<VerbsHostProtocolV2PersistentClientSession>,
    first: VerbsHostProtocolV2QueuedChunkCommand,
    rx: &mpsc::Receiver<VerbsHostProtocolV2PersistentCommand>,
) -> VerbsHostProtocolV2ChunkPipelineExit {
    let mut queued = VecDeque::from([first]);
    let mut pending = VecDeque::<VerbsHostProtocolV2PendingChunkRoundtrip>::new();
    let mut deferred = None;
    let mut disconnected = false;

    loop {
        while deferred.is_none() && !disconnected {
            match rx.try_recv() {
                Ok(VerbsHostProtocolV2PersistentCommand::RoundtripChunks {
                    request,
                    stream_id,
                    chunk_tx,
                    response_tx,
                }) => queued.push_back(VerbsHostProtocolV2QueuedChunkCommand {
                    request,
                    stream_id,
                    chunk_tx,
                    response_tx,
                }),
                Ok(command) => deferred = Some(command),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => disconnected = true,
            }
        }

        while let Some(command) = queued.front() {
            if session.is_none() {
                match VerbsHostProtocolV2PersistentClientSession::connect(
                    addr,
                    config,
                    &command.request,
                    execution_lane,
                    cq_harvester.cloned(),
                ) {
                    Ok(connected) => *session = Some(connected),
                    Err(error) => {
                        let command = queued.pop_front().expect("queued command is present");
                        let _ = command.response_tx.send(Err(error));
                        continue;
                    }
                }
            }
            let current = session
                .as_ref()
                .expect("persistent verbs-host session connected above");
            match current.fits(&command.request) {
                Ok(true) => {}
                Ok(false) if pending.is_empty() => {
                    *session = None;
                    continue;
                }
                Ok(false) => break,
                Err(error) => {
                    let command = queued.pop_front().expect("queued command is present");
                    let _ = command.response_tx.send(Err(error));
                    continue;
                }
            }
            if pending.len()
                == session
                    .as_ref()
                    .expect("persistent verbs-host session exists")
                    .request_ring
                    .depth
            {
                break;
            }
            let command = queued.pop_front().expect("queued command is present");
            let submission = session
                .as_mut()
                .expect("persistent verbs-host session exists")
                .post_request(&command.request, config, None);
            match submission {
                Ok(timing) => {
                    pending.push_back(VerbsHostProtocolV2PendingChunkRoundtrip::new(
                        command, timing,
                    ));
                }
                Err(error) => {
                    let message = format!("{error:#}");
                    let _ = command.response_tx.send(Err(error));
                    fail_verbs_host_chunk_pipeline_pending(&mut pending, &message);
                    *session = None;
                    break;
                }
            }
        }

        if pending.is_empty() {
            if !queued.is_empty() {
                continue;
            }
            return match deferred {
                Some(command) => VerbsHostProtocolV2ChunkPipelineExit::Deferred(command),
                None if disconnected => VerbsHostProtocolV2ChunkPipelineExit::Disconnected,
                None => VerbsHostProtocolV2ChunkPipelineExit::Idle,
            };
        }

        let progress = session
            .as_mut()
            .expect("persistent verbs-host session exists while requests are pending")
            .try_progress_chunk_requests(&mut pending, config);
        match progress {
            Ok(true) => {}
            Ok(false) => {
                let progress = session
                    .as_mut()
                    .expect("persistent verbs-host session exists while requests are pending")
                    .wait_progress_chunk_requests(&mut pending, config);
                if let Err(error) = progress {
                    let message = format!("{error:#}");
                    fail_verbs_host_chunk_pipeline_pending(&mut pending, &message);
                    *session = None;
                }
            }
            Err(error) => {
                let message = format!("{error:#}");
                fail_verbs_host_chunk_pipeline_pending(&mut pending, &message);
                *session = None;
            }
        }
    }
}

fn fail_verbs_host_chunk_pipeline_pending(
    pending: &mut VecDeque<VerbsHostProtocolV2PendingChunkRoundtrip>,
    message: &str,
) {
    while let Some(request) = pending.pop_front() {
        request.fail(message);
    }
}

fn verbs_host_protocol_v2_persistent_client_roundtrip(
    addr: SocketAddr,
    config: &TcpTransportConfig,
    execution_lane: u32,
    cq_harvester: Option<&Arc<VerbsHostProtocolV2CqHarvester>>,
    session: &mut Option<VerbsHostProtocolV2PersistentClientSession>,
    request: &ExpertProtocolV2Request,
) -> Result<Vec<u8>> {
    match verbs_host_protocol_v2_persistent_client_roundtrip_once(
        addr,
        config,
        execution_lane,
        cq_harvester,
        session,
        request,
    ) {
        Ok(frame) => Ok(frame),
        Err(error) if is_verbs_host_protocol_v2_persistent_retryable_error(&error) => {
            if config.timing {
                eprintln!(
                    "protocol_v2_verbs_persistent_client_retry addr={} request_id={} layer_id={} rows={} routes={} error={:#}",
                    addr,
                    request.header.request_id,
                    request.header.layer_id,
                    request.header.row_count,
                    request.header.route_count,
                    error
                );
            }
            tracing::warn!(
                addr = %addr,
                error = %error,
                "verbs-host ProtocolV2 persistent client reconnecting after stale session"
            );
            *session = None;
            verbs_host_protocol_v2_persistent_client_roundtrip_once(
                addr,
                config,
                execution_lane,
                cq_harvester,
                session,
                request,
            )
        }
        Err(error) => Err(error),
    }
}

fn verbs_host_protocol_v2_persistent_client_roundtrip_once(
    addr: SocketAddr,
    config: &TcpTransportConfig,
    execution_lane: u32,
    cq_harvester: Option<&Arc<VerbsHostProtocolV2CqHarvester>>,
    session: &mut Option<VerbsHostProtocolV2PersistentClientSession>,
    request: &ExpertProtocolV2Request,
) -> Result<Vec<u8>> {
    let timing_enabled = config.timing;
    let total_started = timing_enabled.then(Instant::now);
    if session
        .as_ref()
        .map(|session| session.fits(request))
        .transpose()?
        == Some(false)
    {
        *session = None;
    }
    let had_session = session.is_some();
    let mut connect_ms = 0.0_f64;
    if session.is_none() {
        let connect_started = timing_enabled.then(Instant::now);
        *session = Some(VerbsHostProtocolV2PersistentClientSession::connect(
            addr,
            config,
            request,
            execution_lane,
            cq_harvester.cloned(),
        )?);
        connect_ms = elapsed_ms_optional(connect_started);
    }
    let frame = session
        .as_mut()
        .expect("persistent verbs-host session is initialized above")
        .roundtrip_response_frame(request, config)?;
    if timing_enabled {
        eprintln!(
            "protocol_v2_verbs_persistent_client_session_timing addr={} execution_lane={} request_id={} layer_id={} rows={} routes={} had_session={} connect_ms={:.3} total_ms={:.3}",
            addr,
            execution_lane,
            request.header.request_id,
            request.header.layer_id,
            request.header.row_count,
            request.header.route_count,
            had_session,
            connect_ms,
            elapsed_ms_optional(total_started)
        );
    }
    Ok(frame)
}

fn is_verbs_host_protocol_v2_persistent_retryable_error(error: &anyhow::Error) -> bool {
    is_connection_closed(error)
        || is_verbs_host_control_plane_closed(error)
        || is_protocol_v2_response_request_id_mismatch(error)
        || is_verbs_host_rdma_completion_error(error)
}

fn is_verbs_host_control_plane_closed(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause
            .to_string()
            .contains("verbs-host ProtocolV2 control plane closed")
    })
}

fn is_protocol_v2_response_request_id_mismatch(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        let message = cause.to_string();
        message.starts_with("ProtocolV2 response request_id ")
            && message.contains(" did not match request_id ")
    })
}

fn is_verbs_host_rdma_completion_error(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        let message = cause.to_string();
        message.contains("cuteafd_rdma_rc_endpoint_poll returned status")
            || message.contains("RDMA RC endpoint completion returned non-success status")
    })
}

fn is_verbs_host_rdma_poll_timeout(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause
            .to_string()
            .contains("RDMA RC endpoint timed out waiting for completions")
    })
}

struct VerbsHostProtocolV2PersistentClientSession {
    _stream: TcpStream,
    expert_grouping: Option<crate::worker_selection::InstalledExpertGrouping>,
    addr: SocketAddr,
    execution_lane: u32,
    endpoint: Arc<NativeRdmaEndpoint>,
    retained_response_ring: Option<RegisteredResponseRing>,
    cq_harvester: Option<Arc<VerbsHostProtocolV2CqHarvester>>,
    cq_waiter: Option<VerbsHostProtocolV2CqWaiter>,
    request_capacity_wire_bytes: usize,
    response_capacity_wire_bytes: usize,
    request_ring: VerbsHostRdmaRing,
    response_ring: VerbsHostRdmaRing,
    request_send_sequence: usize,
    /// Request SENDs posted and not yet completed.
    request_sends: send_queue::SendQueue,
    response_recv_sequence: usize,
    request_frame: ExpertProtocolV2FrameBuffer,
    response_frame_pool: Vec<Vec<u8>>,
    response_frame_recycle_tx: mpsc::Sender<Vec<u8>>,
    response_frame_recycle_rx: mpsc::Receiver<Vec<u8>>,
    pinned_response_frame_pool: Vec<VerbsHostProtocolV2PinnedResponseFrame>,
    pinned_frame_audit_owner: String,
    pinned_response_frame_recycle_tx: mpsc::Sender<VerbsHostProtocolV2PinnedResponseFrame>,
    pinned_response_frame_recycle_rx: mpsc::Receiver<VerbsHostProtocolV2PinnedResponseFrame>,
    /// Response payloads land in device memory; only headers reach the host.
    gpu_landing: bool,
    /// The landing is placed: each request posts its own receive at the
    /// slice it names; none is posted ahead or reposted on completion.
    placed_landing: bool,
    /// Placed receives posted so far (their header slots follow the ring).
    response_post_sequence: usize,
    /// Zero-copy egress: the shared request buffer and its region on this
    /// endpoint. Declared after `endpoint`, so the registration goes first.
    egress: Option<(Arc<egress::EgressBuffer>, u32)>,
    /// Device planes this session registered to send request payloads from:
    /// (address, bytes, region).
    device_planes: Vec<(u64, usize, u32)>,
}

struct ProtocolV2ResponseChunkAssembler {
    request_row_count: usize,
    stream_frame: bool,
    row_sharded_reduction: bool,
    header: Option<ExpertProtocolV2ResponseHeader>,
    debug_checksum_enabled: Option<bool>,
    partial_output_payload: Option<Vec<u8>>,
    completed_rows: Vec<bool>,
    stream_completed_rows: Vec<usize>,
    completed_row_count: usize,
    final_chunk_received: bool,
}

impl ProtocolV2ResponseChunkAssembler {
    fn new(request: &ExpertProtocolV2Request) -> Self {
        Self::with_payload_assembly(request, true)
    }

    fn validation_only(request: &ExpertProtocolV2Request) -> Self {
        Self::with_payload_assembly(request, false)
    }

    fn with_payload_assembly(request: &ExpertProtocolV2Request, assemble_payload: bool) -> Self {
        let request_row_count = request.header.row_count as usize;
        let stream_frame = request.stream_plan_enabled() || request.stream_data_enabled();
        Self {
            request_row_count,
            stream_frame,
            row_sharded_reduction: request.spark_row_sharded_reduction_enabled(),
            header: None,
            debug_checksum_enabled: None,
            partial_output_payload: assemble_payload.then(Vec::new),
            completed_rows: if stream_frame {
                Vec::new()
            } else {
                vec![false; request_row_count]
            },
            stream_completed_rows: Vec::new(),
            completed_row_count: 0,
            final_chunk_received: false,
        }
    }

    fn accept(
        &mut self,
        request: &ExpertProtocolV2Request,
        chunk: &ExpertProtocolV2ResponseView<'_>,
    ) -> Result<()> {
        if self.final_chunk_received {
            bail!("ProtocolV2 response chunk arrived after the final chunk");
        }
        validate_response_matches_request(&chunk.header, request)?;
        if chunk.debug_checksum_enabled() {
            chunk.verify_checksum()?;
        }
        if self.stream_frame {
            return self.accept_stream_frame(chunk);
        }
        if chunk.header.row_count == 0 {
            anyhow::ensure!(
                request.spark_reduction_enabled(),
                "ProtocolV2 response chunk must contain at least one row"
            );
            anyhow::ensure!(
                self.partial_output_payload.is_none(),
                "Spark reduction follower acknowledgements require streaming response validation"
            );
            anyhow::ensure!(
                !chunk.more_chunks(),
                "Spark reduction follower acknowledgement cannot mark more chunks"
            );
            self.validate_or_initialize_metadata(chunk)?;
            self.final_chunk_received = true;
            return Ok(());
        }
        if !chunk.row_indexed() && chunk.header.row_count as usize != self.request_row_count {
            bail!(
                "ProtocolV2 non-indexed response row count {} did not match request row count {}",
                chunk.header.row_count,
                self.request_row_count
            );
        }

        self.validate_or_initialize_metadata(chunk)?;
        for chunk_row in 0..chunk.header.row_count as usize {
            let request_row = chunk.request_row_index(chunk_row)? as usize;
            if request_row >= self.request_row_count {
                bail!(
                    "ProtocolV2 response request row index {request_row} exceeded request row count {}",
                    self.request_row_count
                );
            }
            if self.completed_rows[request_row] {
                bail!("ProtocolV2 response request row index {request_row} was emitted twice");
            }
            let stride = chunk.header.output_row_stride_bytes as usize;
            let output_start = request_row
                .checked_mul(stride)
                .context("ProtocolV2 assembled response row offset overflow")?;
            let output_end = output_start
                .checked_add(stride)
                .context("ProtocolV2 assembled response row range overflow")?;
            if let Some(partial_output_payload) = &mut self.partial_output_payload {
                partial_output_payload[output_start..output_end]
                    .copy_from_slice(chunk.partial_output_row_payload(chunk_row)?);
            }
            self.completed_rows[request_row] = true;
            self.completed_row_count += 1;
        }

        if chunk.more_chunks() {
            if self.completed_row_count == self.request_row_count {
                bail!("ProtocolV2 response marked more chunks after completing every request row");
            }
        } else {
            self.final_chunk_received = true;
            if self.completed_row_count != self.request_row_count && !self.row_sharded_reduction {
                bail!(
                    "ProtocolV2 final response chunk completed {} of {} request rows",
                    self.completed_row_count,
                    self.request_row_count
                );
            }
            if self.row_sharded_reduction && self.completed_row_count == 0 {
                bail!("ProtocolV2 row-sharded reduction returned no rows");
            }
        }
        Ok(())
    }

    fn accept_stream_frame(&mut self, chunk: &ExpertProtocolV2ResponseView<'_>) -> Result<()> {
        if self.partial_output_payload.is_some() {
            bail!("ProtocolV2 streamed-ingress frames only support response validation");
        }
        if chunk.header.row_count > 0 && !chunk.row_indexed() {
            bail!("ProtocolV2 streamed-ingress response rows must carry logical row indices");
        }
        if chunk.header.row_count == 0 && chunk.more_chunks() {
            bail!("ProtocolV2 streamed-ingress zero-row acknowledgement cannot mark more chunks");
        }
        self.validate_or_initialize_metadata(chunk)?;
        for chunk_row in 0..chunk.header.row_count as usize {
            let request_row = chunk.request_row_index(chunk_row)? as usize;
            if self.stream_completed_rows.contains(&request_row) {
                bail!(
                    "ProtocolV2 streamed-ingress response row index {request_row} was emitted twice in one frame"
                );
            }
            self.stream_completed_rows.push(request_row);
            self.completed_row_count += 1;
        }
        if !chunk.more_chunks() {
            self.final_chunk_received = true;
        }
        Ok(())
    }

    fn validate_or_initialize_metadata(
        &mut self,
        chunk: &ExpertProtocolV2ResponseView<'_>,
    ) -> Result<()> {
        let debug_checksum_enabled = chunk.debug_checksum_enabled();
        let Some(header) = &self.header else {
            let payload_bytes = self
                .request_row_count
                .checked_mul(chunk.header.output_row_stride_bytes as usize)
                .context("ProtocolV2 assembled response payload byte count overflow")?;
            if let Some(partial_output_payload) = &mut self.partial_output_payload {
                partial_output_payload.resize(payload_bytes, 0);
            }
            self.header = Some(chunk.header.clone());
            self.debug_checksum_enabled = Some(debug_checksum_enabled);
            return Ok(());
        };

        if header.output_dim != chunk.header.output_dim
            || header.output_dtype != chunk.header.output_dtype
            || header.output_row_stride_bytes != chunk.header.output_row_stride_bytes
            || header.status != chunk.header.status
            || header.executor_id != chunk.header.executor_id
            || self.debug_checksum_enabled != Some(debug_checksum_enabled)
        {
            bail!("ProtocolV2 response chunk metadata changed within one request");
        }
        Ok(())
    }

    fn finish(self) -> Result<ExpertProtocolV2Response> {
        if self.stream_frame {
            bail!("ProtocolV2 streamed-ingress frames cannot be assembled as monolithic responses");
        }
        let partial_output_payload = self
            .partial_output_payload
            .context("ProtocolV2 response assembler was configured for validation only")?;
        if !self.final_chunk_received {
            bail!("ProtocolV2 response ended without a final chunk");
        }
        let header = self
            .header
            .context("ProtocolV2 response ended without any chunks")?;
        let response = ExpertProtocolV2Response::new_with_output_stride(
            header.request_id,
            header.placement_version,
            header.layer_id,
            self.request_row_count as u32,
            header.output_dim,
            header.output_dtype,
            header.output_row_stride_bytes,
            header.status,
            partial_output_payload,
        )?
        .with_executor_id(header.executor_id);
        Ok(if self.debug_checksum_enabled == Some(true) {
            response.with_debug_checksum()
        } else {
            response
        })
    }

    fn finish_validation(self) -> Result<ExpertProtocolV2ResponseHeader> {
        if !self.final_chunk_received {
            bail!("ProtocolV2 response ended without a final chunk");
        }
        self.header
            .context("ProtocolV2 response ended without any chunks")
    }
}

impl VerbsHostProtocolV2PersistentClientSession {
    fn connect(
        addr: SocketAddr,
        config: &TcpTransportConfig,
        request: &ExpertProtocolV2Request,
        execution_lane: u32,
        cq_harvester: Option<Arc<VerbsHostProtocolV2CqHarvester>>,
    ) -> Result<Self> {
        Self::connect_impl(addr, config, &crate::SparkSessionShape::from_request(request)?, execution_lane, cq_harvester, false, None, false, None, 0, None, None)
    }

    /// `flow_label`: both QPs' RoCE v2 flow label (0: the kernel's own).
    #[allow(clippy::too_many_arguments)]
    fn connect_local(addr: SocketAddr, config: &TcpTransportConfig,
                     shape: &crate::SparkSessionShape, execution_lane: u32, landing: Option<DeviceLanding>,
                     egress: Option<&Arc<egress::EgressBuffer>>,
                     terminal_owner: Option<Arc<AtomicBool>>, flow_label: u32, capacity: Option<u32>,
                     model_endpoint: Option<u32>) -> Result<Self> {
        let mut session = Self::connect_impl(addr, config, shape, execution_lane, None, true, landing, egress.is_some(),
            terminal_owner, flow_label, capacity, model_endpoint)?;
        if let Some(buffer) = egress {
            let host = buffer.host();
            // SAFETY: the buffer is pinned host memory kept alive by the Arc
            // stored next to the endpoint, which drops (deregistering it) first.
            let region = unsafe {
                session.endpoint.library.rdma_rc_endpoint_register_region(session.endpoint.info.handle,
                    host.ptr, host.bytes)?
            };
            session.egress = Some((Arc::clone(buffer), region));
        }
        Ok(session)
    }

    #[allow(clippy::too_many_arguments)]
    fn connect_impl(addr: SocketAddr, config: &TcpTransportConfig,
                    shape: &crate::SparkSessionShape, execution_lane: u32,
                    cq_harvester: Option<Arc<VerbsHostProtocolV2CqHarvester>>,
                    retain_final_response: bool, landing: Option<DeviceLanding>, gathered_sends: bool,
                    terminal_owner: Option<Arc<AtomicBool>>,
                    flow_label: u32, capacity: Option<u32>, model_endpoint: Option<u32>) -> Result<Self> {
        let admitted = crate::worker_selection::reserve_peer_endpoint(addr, shape, capacity, model_endpoint)?;
        verbs_host_preflight()?;
        let native_path = verbs_host_native_library_path().context(
            "native library not found; set CUTEAFD_NATIVE_LIB or build native/libcuteafd_native.so with RDMA",
        )?;
        let library = Arc::new(unsafe { NativeLibrary::load(&native_path) }?);
        let request_wire_bytes = shape.request_wire_bytes;
        let expected_response_wire_bytes = shape.response_wire_bytes;
        let (request_wire_bytes, expected_response_wire_bytes) = match capacity {
            Some(rows) => {
                let ingress = match shape.hidden_dtype {
                    ExpertV2Dtype::Bf16 => cuteafd_core::SparkIngress::Bf16,
                    ExpertV2Dtype::Nvfp4E2m1E4m3K16Amax => cuteafd_core::SparkIngress::Nvfp4,
                    _ => cuteafd_core::SparkIngress::Fp8K32,
                };
                let (max_request, max_response) = cuteafd_core::SparkEndpoint { ring_depth: None, capacity: rows, ingress, partial_reply_bytes: None }
                    .wire_bytes(cuteafd_core::expert_geometry()).context("invalid expert endpoint wire geometry")?;
                (request_wire_bytes.max(max_request), expected_response_wire_bytes.max(max_response))
            }
            None => (request_wire_bytes, expected_response_wire_bytes),
        };
        let (request_ring, response_ring) = if let Some(lease) = &admitted {
            let (spec, rings) = lease.contract();
            let (request, response) = spec.wire_bytes(cuteafd_core::expert_geometry())
                .context("invalid sealed endpoint wire geometry")?;
            anyhow::ensure!(rings.max_frame_bytes <= config.max_frame_bytes,
                "ModelAdmission frame budget exceeds transport configuration");
            persistent_ring_geometry(rings.max_frame_bytes, request, response,
                rings.slot_bytes, rings.alignment, rings.depth)?
        } else {
            verbs_host_persistent_rings(config, request_wire_bytes, expected_response_wire_bytes)?
        };
        let request_capacity_wire_bytes = request_ring.slot_capacity_bytes;
        let response_capacity_wire_bytes = response_ring.slot_capacity_bytes;
        let request_registered_span_bytes = request_ring.registered_span_bytes;
        let response_registered_span_bytes = response_ring.registered_span_bytes;
        let peer = addr.to_string();
        let control_timeout = bootstrap_control_timeout(config.timeout);
        let (rdma_device, routed_local_ip) = verbs_host_rdma_device_for_peer(addr)?;
        let (endpoint, stream, mut reader, start) = open_verbs_control_after_local_prepare(
            addr,
            &peer,
            Some(routed_local_ip),
            config.timeout,
            control_timeout,
            || {
                let mut endpoint = if retain_final_response {
                    NativeRdmaEndpoint::create_from_wire_bytes_mapped_for_ring_on_device(
                        Arc::clone(&library), "client", request_capacity_wire_bytes,
                        response_capacity_wire_bytes, request_registered_span_bytes,
                        response_registered_span_bytes, next_local_psn("client"), response_ring.depth, Some(&rdma_device),
                        // A landing receive scatters header and payload, a gathered
                        // send gathers them (two entries each).
                        if landing.is_some() || gathered_sends { 2 } else { 1 },
                    )?
                } else {
                    NativeRdmaEndpoint::create_from_wire_bytes_on_device(
                        Arc::clone(&library), "client", request_capacity_wire_bytes,
                        response_capacity_wire_bytes, request_registered_span_bytes,
                        response_registered_span_bytes, next_local_psn("client"), Some(&rdma_device),
                    )?
                };
                // Publish the external-owner witness before landing registration or
                // any fallible bootstrap work (including TCP connect) can drop this
                // temporary endpoint.
                endpoint.terminal_owner = terminal_owner;
                endpoint.credits.endpoint = admitted;
                Ok(endpoint)
            },
            |endpoint| {
                let model_endpoint = endpoint.credits.endpoint.as_ref().map(|lease| lease.index());
                let (client_host, _server_host) =
                    distinct_endpoint_hosts(local_control_host("client"), peer.clone());
                Ok(VerbsHostProtocolV2PersistentStart {
                    message: "protocol_v2_persistent_start".to_owned(),
                    wire_version: PERSISTENT_CONTROL_VERSION,
                    execution_lane,
                    request_capacity_wire_bytes,
                    response_capacity_wire_bytes,
                    request_registered_span_bytes,
                    response_registered_span_bytes,
                    ring_depth: request_ring.depth,
                    request_slot_stride_bytes: request_ring.slot_stride_bytes,
                    response_slot_stride_bytes: response_ring.slot_stride_bytes,
                    client_endpoint: endpoint.verbs_descriptor("client", &client_host),
                    client_native_endpoint: endpoint.native_descriptor(),
                    flow_label,
                    worker_selection_digest: crate::worker_selection::peer_selection_digest(addr)?,
                    model_endpoint,
                })
            },
        )?;
        let ready: VerbsHostProtocolV2PersistentReady = decode_persistent_control(
            read_control_value(&mut reader)
                .with_context(|| format!("waiting for protocol_v2_persistent_ready from {peer}"))?,
        )?;
        if ready.message != "protocol_v2_persistent_ready" {
            bail!(
                "verbs-host ProtocolV2 persistent client received invalid ready message {}",
                ready.message
            );
        }
        if ready.flow_label != flow_label {
            // An older worker connected its QP with the kernel's label, so its
            // responses' bond member is not the placed one.
            tracing::warn!(peer = %addr, flow_label, server_flow_label = ready.flow_label,
                "expert worker did not apply the RDMA flow label");
        }
        validate_persistent_endpoint_capacity(
            &start.client_endpoint,
            "client",
            request_capacity_wire_bytes,
            response_capacity_wire_bytes,
            request_registered_span_bytes,
            response_registered_span_bytes,
            request_ring.depth,
        )?;
        validate_persistent_endpoint_capacity(
            &ready.server_endpoint,
            "server",
            response_capacity_wire_bytes,
            request_capacity_wire_bytes,
            response_registered_span_bytes,
            request_registered_span_bytes,
            response_ring.depth,
        )?;
        if config.timing {
            let client_native = endpoint.native_descriptor();
            eprintln!(
                "protocol_v2_verbs_persistent_client_connect addr={} ring_depth={} request_capacity={} request_stride={} request_span={} response_capacity={} response_stride={} response_span={} client_device={} client_gid={} client_status=\"{}\" server_device={} server_gid={} server_status=\"{}\"",
                addr,
                request_ring.depth,
                request_capacity_wire_bytes,
                request_ring.slot_stride_bytes,
                request_ring.registered_span_bytes,
                response_capacity_wire_bytes,
                response_ring.slot_stride_bytes,
                response_ring.registered_span_bytes,
                client_native.device_name,
                client_native.gid_hex,
                client_native.status,
                ready.server_native_endpoint.device_name,
                ready.server_native_endpoint.gid_hex,
                ready.server_native_endpoint.status
            );
        }
        endpoint.connect_with_flow_label(&ready.server_native_endpoint, flow_label)?;
        // Before any receive is posted, so every response slot scatters alike.
        let gpu_landing = if let Some(landing) = landing {
            landing::attach(&endpoint, landing, addr)?;
            true
        } else { false };
        // A placed landing posts each receive with its request (at that
        // wave's slice); everything else keeps the whole ring posted.
        let placed_landing = gpu_landing && landing.is_some_and(|landing| landing.placed);
        for slot in 0..if placed_landing { 0 } else { response_ring.depth } {
            endpoint.post_recv_at(
                response_ring.slot_offset(slot),
                response_ring.slot_capacity_bytes,
                VERBS_HOST_RECV_WR_ID + slot as u64,
            )?;
        }
        let (response_frame_recycle_tx, response_frame_recycle_rx) = mpsc::channel();
        let (pinned_response_frame_recycle_tx, pinned_response_frame_recycle_rx) = mpsc::channel();
        // Landed payloads are not in the host slot, so there is nothing to retain.
        let retained_response_ring = if retain_final_response && !gpu_landing {
            Some(RegisteredResponseRing::new(&endpoint, response_ring)?)
        } else { None };
        // Both descriptors have passed capacity checks, the QP is connected
        // and initial receive posting has succeeded. Emit one joined record.
        if let Some((index, admission)) = start.ring_admission(addr, config.timing) {
            eprintln!("spark_ring_connected {}", serde_json::json!({
                "peer": addr, "endpoint": index, "admission": admission,
                "request": request_ring, "response": response_ring,
            }));
        }
        static NEXT_AUDIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let pinned_frame_audit_owner = format!("transport.endpoint.{}.pinned_frames",
            NEXT_AUDIT.fetch_add(1, Ordering::Relaxed));
        Ok(Self {
            _stream: stream,
            expert_grouping: ready.expert_grouping,
            addr,
            execution_lane,
            endpoint: Arc::new(endpoint),
            retained_response_ring,
            cq_waiter: cq_harvester
                .as_ref()
                .map(|_| VerbsHostProtocolV2CqWaiter::new()),
            cq_harvester,
            request_capacity_wire_bytes,
            response_capacity_wire_bytes,
            request_ring,
            response_ring,
            request_send_sequence: 0,
            request_sends: Default::default(),
            response_recv_sequence: 0,
            request_frame: ExpertProtocolV2FrameBuffer::with_capacity(request_capacity_wire_bytes),
            response_frame_pool: vec![Vec::new()],
            response_frame_recycle_tx,
            response_frame_recycle_rx,
            pinned_response_frame_pool: Vec::new(),
            pinned_frame_audit_owner,
            pinned_response_frame_recycle_tx,
            pinned_response_frame_recycle_rx,
            gpu_landing,
            placed_landing,
            response_post_sequence: 0,
            egress: None,
            device_planes: Vec::new(),
        })
    }

    fn allocation_census(&self, owner: &str) -> TransportAllocationCensus {
        let mut census = TransportAllocationCensus::default();
        census.endpoint_view(format!("{owner}.send"), self.endpoint.send_buffer_view());
        census.endpoint_view(format!("{owner}.receive"), self.endpoint.recv_buffer_view());
        for (index, frame) in self.pinned_response_frame_pool.iter().enumerate() {
            census.host_buffer(format!("{owner}.response_copy.{index}"), frame.buffer);
            if let Some(receipt) = census.host.last_mut() { receipt.audit_owner = Some(frame.audit_owner.clone()); }
        }
        census.pinned_frame_audits.push(PinnedFrameAudit::observe(&self.pinned_frame_audit_owner));
        census.unclassified.push(UnclassifiedTransportOwner { owner: format!("{owner}.driver"),
            reason: "QP/CQ/MR driver storage requires an owner-labelled startup memory delta".into() });
        census
    }

    /// Final reply frames this session can leave with consumers at once.
    pub(crate) fn retained_reply_slots(&self) -> usize {
        if self.retained_response_ring.is_some() { self.response_ring.depth } else { 0 }
    }

    fn take_response_frame(
        &mut self,
        response_wire_bytes: usize,
        pinned: bool,
    ) -> Result<VerbsHostProtocolV2ResponseFrame> {
        if pinned {
            self.pinned_response_frame_pool
                .extend(self.pinned_response_frame_recycle_rx.try_iter());
            if let Some(index) = self
                .pinned_response_frame_pool
                .iter()
                .position(|frame| frame.buffer.bytes >= response_wire_bytes)
            {
                let mut frame = self.pinned_response_frame_pool.swap_remove(index);
                frame.resize(response_wire_bytes)?;
                return Ok(VerbsHostProtocolV2ResponseFrame::Pinned(frame));
            }
            // Replace one undersized recycled frame instead of retaining an
            // allocation for every response size encountered over process
            // lifetime. Concurrent in-flight frames still determine the
            // stable high-water mark.
            drop(self.pinned_response_frame_pool.pop());
            return Ok(VerbsHostProtocolV2ResponseFrame::Pinned(
                VerbsHostProtocolV2PinnedResponseFrame::new(
                    Arc::clone(&self.endpoint.library),
                    response_wire_bytes,
                    &self.pinned_frame_audit_owner,
                )?,
            ));
        }
        self.response_frame_pool
            .extend(self.response_frame_recycle_rx.try_iter());
        let mut response_frame = self.response_frame_pool.pop().unwrap_or_default();
        response_frame.resize(response_wire_bytes, 0);
        Ok(VerbsHostProtocolV2ResponseFrame::Bytes(response_frame))
    }

    fn recycle_response_frame(&mut self, response_frame: VerbsHostProtocolV2ResponseFrame) {
        match response_frame {
            VerbsHostProtocolV2ResponseFrame::Bytes(mut response_frame) => {
                response_frame.clear();
                self.response_frame_pool.push(response_frame);
            }
            VerbsHostProtocolV2ResponseFrame::Pinned(response_frame) => {
                self.pinned_response_frame_pool.push(response_frame);
            }
            VerbsHostProtocolV2ResponseFrame::Registered(frame) => drop(frame),
        }
    }

    fn fits(&self, request: &ExpertProtocolV2Request) -> Result<bool> {
        if let Some(lease) = &self.endpoint.credits.endpoint { lease.validate_request(&request.header)?; }
        let request_wire_bytes = request.wire_stats().wire_bytes;
        let response_wire_bytes = verbs_host_expected_response_wire_bytes(request)?;
        Ok(request_wire_bytes <= self.request_capacity_wire_bytes
            && response_wire_bytes <= self.response_capacity_wire_bytes)
    }

    /// Waits until no request of this session still reads egress `slot`, so
    /// that slot may be rewritten. Later waves' sends (other slots) keep going.
    fn drain_egress_reads(&mut self, slot: usize, config: &TcpTransportConfig) -> Result<()> {
        let started = Instant::now();
        self.try_reap_request_sends()?;
        while self.request_sends.reads_egress(slot) {
            self.wait_request_send(config.timeout)?;
            anyhow::ensure!(started.elapsed() < config.timeout, "request sends never completed");
        }
        Ok(())
    }

    /// Checks whether this rank's persistent TCP control connection closed (peer
    /// crash/kill/EOF/RST) without consuming any bytes or blocking.
    fn ensure_peer_alive(&self, rank: usize) -> Result<()> {
        anyhow::ensure!(
            !verbs_host_control_plane_closed(&self._stream)?,
            "verbs-host ProtocolV2 control plane closed: Spark rank {rank} ({}) disconnected while wave pending",
            self.addr
        );
        Ok(())
    }

    fn try_progress_chunk_requests(
        &mut self,
        pending: &mut VecDeque<VerbsHostProtocolV2PendingChunkRoundtrip>,
        config: &TcpTransportConfig,
    ) -> Result<bool> {
        self.try_progress_chunk_requests_with_timing(
            pending,
            config,
            config.timing,
        )
    }

    fn try_progress_chunk_requests_with_timing(
        &mut self,
        pending: &mut VecDeque<VerbsHostProtocolV2PendingChunkRoundtrip>,
        config: &TcpTransportConfig,
        timing_enabled: bool,
    ) -> Result<bool> {
        if let Some(ring) = &mut self.retained_response_ring {
            ring.drain(&self.endpoint, self.response_ring)?;
        }
        let poll_started = timing_enabled.then(Instant::now);
        let stats = self.endpoint.try_poll(
            self.request_sends.in_flight() as u32,
            self.response_ring.depth as u32,
        )?;
        if let Some(front) = pending.front_mut() {
            front.poll_ms += elapsed_ms_optional(poll_started);
        }
        let progressed = stats.send_completions > 0 || stats.recv_completions > 0;
        self.apply_chunk_completion_stats(pending, config, stats)?;
        Ok(progressed)
    }

    fn wait_progress_chunk_requests(
        &mut self,
        pending: &mut VecDeque<VerbsHostProtocolV2PendingChunkRoundtrip>,
        config: &TcpTransportConfig,
    ) -> Result<()> {
        let timing_enabled = config.timing;
        if let (Some(harvester), Some(waiter)) = (&self.cq_harvester, &self.cq_waiter) {
            let poll_started = timing_enabled.then(Instant::now);
            let stats = harvester.wait_for_response(
                &self.endpoint,
                waiter,
                self.request_sends.in_flight() as u32,
                self.response_ring.depth as u32,
                config.timeout,
            )?;
            if let Some(front) = pending.front_mut() {
                front.poll_ms += elapsed_ms_optional(poll_started);
            }
            self.apply_chunk_completion_stats(pending, config, stats)?;
            return Ok(());
        }
        let started = Instant::now();
        loop {
            if self.try_progress_chunk_requests_with_timing(pending, config, timing_enabled)? {
                return Ok(());
            }
            if started.elapsed() >= config.timeout {
                bail!(
                    "persistent verbs-host active request timed out after {:?} with {} requests pending",
                    config.timeout,
                    pending.len()
                );
            }
            std::hint::spin_loop();
        }
    }

    fn apply_chunk_completion_stats(
        &mut self,
        pending: &mut VecDeque<VerbsHostProtocolV2PendingChunkRoundtrip>,
        config: &TcpTransportConfig,
        stats: CuteafdRdmaRcCompletionStats,
    ) -> Result<()> {
        self.request_sends.completed(stats.send_completions as usize)?;
        for _ in 0..stats.recv_completions {
            self.accept_chunk_response_frame(pending, config)?;
        }
        Ok(())
    }

    fn accept_chunk_response_frame(
        &mut self,
        pending: &mut VecDeque<VerbsHostProtocolV2PendingChunkRoundtrip>,
        config: &TcpTransportConfig,
    ) -> Result<()> {
        let timing_enabled = config.timing;
        let response_recv_slot = self.response_recv_sequence % self.response_ring.depth;
        let response_recv_offset = self.response_ring.slot_offset(self.response_recv_sequence);
        let copy_started = timing_enabled.then(Instant::now);
        let mut response_header = [0_u8; EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN];
        self.endpoint.copy_recv_at(
            &mut response_header,
            response_recv_offset,
            EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN,
        )?;
        if self.gpu_landing {
            return self.accept_landed_chunk_frame(pending, &response_header, response_recv_offset,
                response_recv_slot, config);
        }
        let response_wire_bytes =
            ExpertProtocolV2Response::wire_bytes_from_header(&response_header)?;
        if response_wire_bytes > config.max_frame_bytes
            || response_wire_bytes > self.response_capacity_wire_bytes
        {
            bail!(
                "persistent verbs-host ProtocolV2 response chunk length {} exceeds capacity {}",
                response_wire_bytes,
                self.response_capacity_wire_bytes
                    .min(config.max_frame_bytes)
            );
        }
        self.endpoint.traffic.received(response_wire_bytes);
        let retained = match &mut self.retained_response_ring {
            Some(ring) => ring.try_retain_final(&self.endpoint, self.response_ring,
                                              self.response_recv_sequence, response_wire_bytes)?,
            None => None,
        };
        let response_frame = if let Some(frame) = retained {
            VerbsHostProtocolV2ResponseFrame::Registered(frame)
        } else {
            let mut frame = self.take_response_frame(response_wire_bytes, true)?;
            self.endpoint.copy_recv_at(frame.as_mut(), response_recv_offset, response_wire_bytes)?;
            frame
        };
        let copy_recv_ms = elapsed_ms_optional(copy_started);
        let post_recv_started = timing_enabled.then(Instant::now);
        if !matches!(&response_frame, VerbsHostProtocolV2ResponseFrame::Registered(_)) {
            match &mut self.retained_response_ring {
                Some(ring) => ring.copied(&self.endpoint, self.response_ring, response_recv_slot)?,
                None => self.endpoint.post_recv_at(response_recv_offset, self.response_ring.slot_capacity_bytes,
                    VERBS_HOST_RECV_WR_ID + response_recv_slot as u64)?,
            }
        }
        self.response_recv_sequence = self.response_recv_sequence.wrapping_add(1);
        let post_recv_ms = elapsed_ms_optional(post_recv_started);

        let parse_started = timing_enabled.then(Instant::now);
        let view = ExpertProtocolV2ResponseView::parse(response_frame.as_ref())
            .context("validating pipelined persistent verbs-host ProtocolV2 response chunk")?;
        let more_chunks = view.more_chunks();
        let front = pending
            .front_mut()
            .context("persistent verbs-host response arrived without a pending request")?;
        front.assembler.accept(&front.request, &view)?;
        let (header, row_indices, payload_start, payload_end) =
            response_chunk_metadata_from_view(&view, response_frame.as_ref())?;
        let partial_output_payload = VerbsHostProtocolV2ResponsePayload::from_response_frame(
            response_frame,
            payload_start,
            payload_end,
            self.response_frame_recycle_tx.clone(),
            self.pinned_response_frame_recycle_tx.clone(),
        )?;
        front
            .chunk_tx
            .send(VerbsHostProtocolV2ResponseChunk {
                stream_id: front.stream_id,
                header,
                row_indices,
                partial_output_payload,
                wire_bytes: response_wire_bytes,
                landed: false,
            })
            .context("forwarding pipelined persistent verbs-host ProtocolV2 response chunk")?;
        front.response_frames += 1;
        front.response_wire_bytes = front
            .response_wire_bytes
            .checked_add(response_wire_bytes)
            .context("persistent verbs-host received response byte count overflow")?;
        front.copy_recv_ms += copy_recv_ms;
        front.post_recv_ms += post_recv_ms;
        front.parse_ms += elapsed_ms_optional(parse_started);
        if more_chunks {
            return Ok(());
        }

        let completed = pending
            .pop_front()
            .expect("persistent verbs-host pending request is present");
        let response_executor_id = completed.assembler.finish_validation()?.executor_id;
        if timing_enabled {
            eprintln!(
                "protocol_v2_verbs_persistent_client_roundtrip_timing addr={} request_id={} layer_id={} rows={} routes={} request_wire_bytes={} response_frames={} received_wire_bytes={} assembled_wire_bytes=0 encode_ms={:.3} expected_response_ms={:.3} post_recv_ms={:.3} send_ms={:.3} poll_ms={:.3} copy_recv_ms={:.3} parse_ms={:.3} assemble_ms=0.000 total_ms={:.3} pipelined=true",
                self.addr,
                completed.request.header.request_id,
                completed.request.header.layer_id,
                completed.request.header.row_count,
                completed.request.header.route_count,
                completed.request.wire_stats().wire_bytes,
                completed.response_frames,
                completed.response_wire_bytes,
                completed.encode_ms,
                completed.expected_response_ms,
                completed.post_recv_ms,
                completed.send_ms,
                completed.poll_ms,
                completed.copy_recv_ms,
                completed.parse_ms,
                elapsed_ms_optional(completed.total_started)
            );
        }
        let _ = completed
            .response_tx
            .send(Ok(VerbsHostProtocolV2ResponseStreamStats {
                response_frames: completed.response_frames,
                response_wire_bytes: completed.response_wire_bytes,
                response_executor_id,
            }));
        Ok(())
    }

    fn roundtrip_response_frame(
        &mut self,
        request: &ExpertProtocolV2Request,
        config: &TcpTransportConfig,
    ) -> Result<Vec<u8>> {
        let (response, _) = self.roundtrip_response_frames(request, config, None)?;
        response.context("persistent verbs-host ProtocolV2 response assembly was disabled")
    }

    fn roundtrip_response_frames(
        &mut self,
        request: &ExpertProtocolV2Request,
        config: &TcpTransportConfig,
        mut stream: Option<(
            usize,
            &tokio::sync::mpsc::UnboundedSender<VerbsHostProtocolV2ResponseChunk>,
            &mut usize,
        )>,
    ) -> Result<(Option<Vec<u8>>, VerbsHostProtocolV2ResponseStreamStats)> {
        let timing_enabled = config.timing;
        let streaming = stream.is_some();
        let total_started = timing_enabled.then(Instant::now);
        let encode_started = timing_enabled.then(Instant::now);
        let request_prefix = self.request_frame.encode_request_prefix(request)?;
        let request_wire_bytes = request_prefix
            .len()
            .checked_add(request.hidden_payload.len())
            .context("persistent verbs-host ProtocolV2 request byte count overflow")?;
        let encode_ms = elapsed_ms_optional(encode_started);
        let expected_started = timing_enabled.then(Instant::now);
        let expected_response_wire_bytes = verbs_host_expected_response_wire_bytes(request)?;
        let expected_response_ms = elapsed_ms_optional(expected_started);
        if request_wire_bytes > config.max_frame_bytes {
            bail!(
                "persistent verbs-host ProtocolV2 request frame length {} exceeds max frame bytes {}",
                request_wire_bytes,
                config.max_frame_bytes
            );
        }
        if expected_response_wire_bytes > config.max_frame_bytes {
            bail!(
                "persistent verbs-host ProtocolV2 expected response frame length {} exceeds max frame bytes {}",
                expected_response_wire_bytes,
                config.max_frame_bytes
            );
        }
        if request_wire_bytes > self.request_capacity_wire_bytes {
            bail!(
                "persistent verbs-host ProtocolV2 request frame length {} exceeds endpoint request capacity {}",
                request_wire_bytes,
                self.request_capacity_wire_bytes
            );
        }
        if expected_response_wire_bytes > self.response_capacity_wire_bytes {
            bail!(
                "persistent verbs-host ProtocolV2 response frame length {} exceeds endpoint response capacity {}",
                expected_response_wire_bytes,
                self.response_capacity_wire_bytes
            );
        }
        let request_frame_bytes = request_wire_bytes;
        let mut post_recv_ms = 0.0_f64;
        let send_started = timing_enabled.then(Instant::now);
        self.post_request(request, config, None)?;
        let send_ms = elapsed_ms_optional(send_started);
        let mut poll_ms = 0.0_f64;
        let mut copy_recv_ms = 0.0_f64;
        let mut parse_ms = 0.0_f64;
        let mut response_frames = 0_usize;
        let mut received_wire_bytes = 0_usize;
        let mut assembler = if streaming {
            ProtocolV2ResponseChunkAssembler::validation_only(request)
        } else {
            ProtocolV2ResponseChunkAssembler::new(request)
        };
        loop {
            let poll_started = timing_enabled.then(Instant::now);
            let stats = self.endpoint.poll_stats(0, 1, config.timeout)?;
            anyhow::ensure!(stats.recv_completions == 1, "persistent verbs-host response poll returned no response");
            poll_ms += elapsed_ms_optional(poll_started);

            let copy_started = timing_enabled.then(Instant::now);
            let response_recv_slot = self.response_recv_sequence % self.response_ring.depth;
            let response_recv_offset = self.response_ring.slot_offset(self.response_recv_sequence);
            let mut response_header = [0_u8; EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN];
            self.endpoint.copy_recv_at(
                &mut response_header,
                response_recv_offset,
                EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN,
            )?;
            let response_wire_bytes =
                ExpertProtocolV2Response::wire_bytes_from_header(&response_header)?;
            if response_wire_bytes > config.max_frame_bytes
                || response_wire_bytes > self.response_capacity_wire_bytes
            {
                bail!(
                    "persistent verbs-host ProtocolV2 response chunk length {} exceeds capacity {}",
                    response_wire_bytes,
                    self.response_capacity_wire_bytes
                        .min(config.max_frame_bytes)
                );
            }
            self.endpoint.traffic.received(response_wire_bytes);
            let mut response_frame = self.take_response_frame(response_wire_bytes, streaming)?;
            self.endpoint.copy_recv_at(
                response_frame.as_mut(),
                response_recv_offset,
                response_wire_bytes,
            )?;
            copy_recv_ms += elapsed_ms_optional(copy_started);
            let post_recv_started = timing_enabled.then(Instant::now);
            self.endpoint.post_recv_at(
                response_recv_offset,
                self.response_ring.slot_capacity_bytes,
                VERBS_HOST_RECV_WR_ID + response_recv_slot as u64,
            )?;
            self.response_recv_sequence = self.response_recv_sequence.wrapping_add(1);
            post_recv_ms += elapsed_ms_optional(post_recv_started);

            let parse_started = timing_enabled.then(Instant::now);
            let view = ExpertProtocolV2ResponseView::parse(response_frame.as_ref())
                .context("validating persistent verbs-host ProtocolV2 response chunk")?;
            let more_chunks = view.more_chunks();
            assembler.accept(request, &view)?;
            if let Some((stream_id, chunk_tx, emitted_frames)) = stream.as_mut() {
                let (header, row_indices, payload_start, payload_end) =
                    response_chunk_metadata_from_view(&view, response_frame.as_ref())?;
                let partial_output_payload =
                    VerbsHostProtocolV2ResponsePayload::from_response_frame(
                        response_frame,
                        payload_start,
                        payload_end,
                        self.response_frame_recycle_tx.clone(),
                        self.pinned_response_frame_recycle_tx.clone(),
                    )?;
                chunk_tx
                    .send(VerbsHostProtocolV2ResponseChunk {
                        stream_id: *stream_id,
                        header,
                        row_indices,
                        partial_output_payload,
                        wire_bytes: response_wire_bytes,
                        landed: false,
                    })
                    .context("forwarding persistent verbs-host ProtocolV2 response chunk")?;
                **emitted_frames += 1;
            } else {
                self.recycle_response_frame(response_frame);
            }
            parse_ms += elapsed_ms_optional(parse_started);
            response_frames += 1;
            received_wire_bytes = received_wire_bytes
                .checked_add(response_wire_bytes)
                .context("persistent verbs-host received response byte count overflow")?;
            if !more_chunks {
                break;
            }
        }
        // This path never reaps send completions while it waits for responses.
        while self.request_sends.in_flight() > 0 { self.wait_request_send(config.timeout)?; }
        let assemble_started = timing_enabled.then(Instant::now);
        let (response, response_executor_id) = if streaming {
            (None, assembler.finish_validation()?.executor_id)
        } else {
            let response = assembler.finish()?.encode()?;
            let executor_id = ExpertProtocolV2ResponseView::parse(&response)?
                .header
                .executor_id;
            (Some(response), executor_id)
        };
        let assemble_ms = elapsed_ms_optional(assemble_started);
        if timing_enabled {
            eprintln!(
                "protocol_v2_verbs_persistent_client_roundtrip_timing addr={} request_id={} layer_id={} rows={} routes={} request_wire_bytes={} response_frames={} received_wire_bytes={} assembled_wire_bytes={} encode_ms={:.3} expected_response_ms={:.3} post_recv_ms={:.3} send_ms={:.3} poll_ms={:.3} copy_recv_ms={:.3} parse_ms={:.3} assemble_ms={:.3} total_ms={:.3}",
                self.addr,
                request.header.request_id,
                request.header.layer_id,
                request.header.row_count,
                request.header.route_count,
                request_frame_bytes,
                response_frames,
                received_wire_bytes,
                response.as_ref().map_or(0, Vec::len),
                encode_ms,
                expected_response_ms,
                post_recv_ms,
                send_ms,
                poll_ms,
                copy_recv_ms,
                parse_ms,
                assemble_ms,
                elapsed_ms_optional(total_started)
            );
        }
        Ok((
            response,
            VerbsHostProtocolV2ResponseStreamStats {
                response_frames,
                response_wire_bytes: received_wire_bytes,
                response_executor_id,
            },
        ))
    }
}

fn response_chunk_metadata_from_view(
    view: &ExpertProtocolV2ResponseView<'_>,
    response_frame: &[u8],
) -> Result<(
    ExpertProtocolV2ResponseHeader,
    Option<Vec<u32>>,
    usize,
    usize,
)> {
    let row_indices = if view.row_indexed() {
        Some(
            (0..view.header.row_count as usize)
                .map(|row_index| view.request_row_index(row_index))
                .collect::<Result<Vec<_>>>()?,
        )
    } else {
        None
    };
    let frame_start = response_frame.as_ptr() as usize;
    let payload = view.partial_output_payload();
    let payload_start = (payload.as_ptr() as usize)
        .checked_sub(frame_start)
        .context("ProtocolV2 response payload starts before its frame")?;
    let payload_end = payload_start
        .checked_add(payload.len())
        .context("ProtocolV2 response payload range overflows usize")?;
    anyhow::ensure!(
        payload_end <= response_frame.len(),
        "ProtocolV2 response payload range {payload_start}..{payload_end} exceeds frame bytes {}",
        response_frame.len()
    );
    Ok((view.header.clone(), row_indices, payload_start, payload_end))
}

pub async fn serve_synthetic_verbs_host(addr: &str) -> Result<()> {
    serve_protocol_v2_verbs_host_with_executor(addr, Arc::new(SyntheticRouteExecutor)).await
}

pub async fn serve_protocol_v2_verbs_host_with_executor(
    addr: &str,
    executor: Arc<dyn ProtocolV2ExpertExecutor>,
) -> Result<()> {
    let addr = addr.to_owned();
    tokio::task::spawn_blocking(move || serve_protocol_v2_verbs_host_blocking(&addr, executor))
        .await
        .context("verbs-host ProtocolV2 server worker panicked")?
}

fn verbs_host_protocol_v2_roundtrip_blocking(
    addr: SocketAddr,
    request: ExpertProtocolV2Request,
    config: TcpTransportConfig,
) -> Result<ExpertProtocolV2Response> {
    verbs_host_preflight()?;
    let native_path = verbs_host_native_library_path().context(
        "native library not found; set CUTEAFD_NATIVE_LIB or build native/libcuteafd_native.so with RDMA",
    )?;
    let library = Arc::new(unsafe { NativeLibrary::load(&native_path) }?);
    let expected_response = verbs_host_expected_response_for_request(&request)?;
    let request_frame = request.encode()?;
    let expected_response_frame = expected_response.encode()?;
    if request_frame.len() > config.max_frame_bytes {
        bail!(
            "verbs-host ProtocolV2 request frame length {} exceeds max frame bytes {}",
            request_frame.len(),
            config.max_frame_bytes
        );
    }
    if expected_response_frame.len() > config.max_frame_bytes {
        bail!(
            "verbs-host ProtocolV2 expected response frame length {} exceeds max frame bytes {}",
            expected_response_frame.len(),
            config.max_frame_bytes
        );
    }
    let endpoint_plan = verbs_host_protocol_v2_endpoint_plan(
        &request_frame,
        &expected_response_frame,
        crate::verbs_host_capabilities().preferred_alignment,
    )?;
    let peer = addr.to_string();
    let control_timeout = bootstrap_control_timeout(config.timeout);
    let (rdma_device, routed_local_ip) = verbs_host_rdma_device_for_peer(addr)?;
    let (endpoint, _stream, mut reader, start) = open_verbs_control_after_local_prepare(
        addr,
        &peer,
        Some(routed_local_ip),
        config.timeout,
        control_timeout,
        || {
            NativeRdmaEndpoint::create_from_wire_bytes_on_device(
                Arc::clone(&library),
                "client",
                endpoint_plan.request_frame_bytes,
                endpoint_plan.response_frame_bytes,
                endpoint_plan.request_registered_span_bytes,
                endpoint_plan.response_registered_span_bytes,
                next_local_psn("client"),
                Some(&rdma_device),
            )
        },
        |endpoint| {
            let (client_host, _server_host) =
                distinct_endpoint_hosts(local_control_host("client"), peer.clone());
            Ok(VerbsHostProtocolV2RunStart {
                message: "protocol_v2_run_start".to_owned(),
                request_id: request.header.request_id,
                request_wire_bytes: endpoint_plan.request_frame_bytes,
                response_wire_bytes: endpoint_plan.response_frame_bytes,
                request_registered_span_bytes: endpoint_plan.request_registered_span_bytes,
                response_registered_span_bytes: endpoint_plan.response_registered_span_bytes,
                client_endpoint: endpoint.verbs_descriptor("client", &client_host),
                client_native_endpoint: endpoint.native_descriptor(),
            })
        },
    )?;
    let ready: VerbsHostProtocolV2RunReady = read_control(&mut reader)
        .with_context(|| format!("waiting for protocol_v2_run_ready from {peer}"))?;
    if ready.message != "protocol_v2_run_ready" || ready.request_id != request.header.request_id {
        bail!("verbs-host ProtocolV2 client received invalid run_ready message");
    }
    let validation = verbs_host_validate_protocol_v2_handshake(
        &endpoint_plan,
        &start.client_endpoint,
        &ready.server_endpoint,
    )?;
    let _roundtrip = verbs_host_protocol_v2_round_trip_plan(
        &endpoint_plan,
        &validation,
        &request_frame,
        &expected_response_frame,
    )?;
    endpoint.connect(&ready.server_native_endpoint)?;
    let recv_ready: VerbsHostProtocolV2RecvReady = read_control(&mut reader)
        .with_context(|| format!("waiting for protocol_v2_recv_ready from {peer}"))?;
    if recv_ready.message != "protocol_v2_recv_ready"
        || recv_ready.request_id != request.header.request_id
    {
        bail!("verbs-host ProtocolV2 client received invalid recv_ready message");
    }
    endpoint.post_recv(endpoint_plan.response_frame_bytes)?;
    endpoint.send(&request_frame)?;
    endpoint.poll(1, 1, config.timeout)?;
    let mut response_frame = vec![0_u8; endpoint_plan.response_frame_bytes];
    endpoint.copy_recv(&mut response_frame, endpoint_plan.response_frame_bytes)?;
    endpoint.traffic.received(endpoint_plan.response_frame_bytes);
    let response = ExpertProtocolV2Response::decode(&response_frame)
        .context("decoding verbs-host ProtocolV2 response frame")?;
    validate_response_matches_request(&response.header, &request)?;
    Ok(response)
}

fn serve_protocol_v2_verbs_host_blocking(
    addr: &str,
    executor: Arc<dyn ProtocolV2ExpertExecutor>,
) -> Result<()> {
    verbs_host_preflight()?;
    let native_path = verbs_host_native_library_path().context(
        "native library not found; set CUTEAFD_NATIVE_LIB or build native/libcuteafd_native.so with RDMA",
    )?;
    let library = Arc::new(unsafe { NativeLibrary::load(&native_path) }?);
    let bind_addr = if addr.contains(':') {
        addr.to_owned()
    } else {
        format!("{addr}:9100")
    };
    let listener = TcpListener::bind(&bind_addr)
        .with_context(|| format!("binding verbs-host ProtocolV2 expert service to {bind_addr}"))?;
    tracing::info!(
        addr = %bind_addr,
        executor = executor.name(),
        "verbs-host ProtocolV2 expert service listening"
    );
    for accepted in listener.incoming() {
        let stream = accepted.context("accepting verbs-host ProtocolV2 control connection")?;
        let executor = Arc::clone(&executor);
        let library = Arc::clone(&library);
        thread::spawn(move || {
            if let Err(error) = handle_verbs_host_protocol_v2_connection(stream, executor, library)
            {
                eprintln!("verbs-host ProtocolV2 expert connection closed with error: {error:#}");
                tracing::warn!(
                    error = %error,
                    "verbs-host ProtocolV2 expert connection closed with error"
                );
            }
        });
    }
    Ok(())
}

fn handle_verbs_host_protocol_v2_connection(
    mut stream: TcpStream,
    executor: Arc<dyn ProtocolV2ExpertExecutor>,
    library: Arc<NativeLibrary>,
) -> Result<()> {
    configure_control_stream(&stream, default_control_timeout())?;
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut pending = None;
    loop {
        let value = match pending.take().map_or_else(|| read_control_value(&mut reader), Ok) {
            Ok(value) => value,
            Err(error) if error.to_string().contains("control plane closed") => return Ok(()),
            Err(error) => return Err(error),
        };
        if flows::is_flow_probe_start(&value) {
            match flows::serve_flow_probes(&mut stream, &mut reader, &library, value)? {
                Some(next) => {
                    pending = Some(next);
                    continue;
                }
                None => return Ok(()),
            }
        }
        let message = control_message(&value)?;
        if message == "fabric_traffic" {
            crate::traffic::control_phase(&value);
            write_control(&mut stream, &serde_json::json!({"message": "fabric_traffic", "sample": crate::traffic::local()}))?;
            return Ok(());
        }
        if message == "mapped_rdma_ring_start" {
            let start: VerbsHostMappedRdmaRingStart = serde_json::from_value(value)
                .context("decoding mapped RDMA ring start control message")?;
            return handle_mapped_protocol_v2_ring_connection(stream, executor, library, start);
        }
        if message == "protocol_v2_persistent_start" {
            let start: VerbsHostProtocolV2PersistentStart = decode_persistent_control(value)
                .context("decoding verbs-host ProtocolV2 persistent start control message")?;
            return handle_verbs_host_protocol_v2_persistent_connection(
                stream, reader, executor, library, start,
            );
        }
        if message != "protocol_v2_run_start" {
            bail!("verbs-host ProtocolV2 server expected protocol_v2_run_start, got {message}");
        }
        let start: VerbsHostProtocolV2RunStart = serde_json::from_value(value)
            .context("decoding verbs-host ProtocolV2 run start control message")?;
        let rdma_device = verbs_host_rdma_device_for_stream(&stream)?;
        let endpoint = NativeRdmaEndpoint::create_from_wire_bytes_on_device(
            Arc::clone(&library),
            "server",
            start.request_wire_bytes,
            start.response_wire_bytes,
            start.request_registered_span_bytes,
            start.response_registered_span_bytes,
            next_local_psn("server"),
            rdma_device.as_ref(),
        )?;
        let (_client_host, server_host) = distinct_endpoint_hosts(
            start.client_endpoint.host.clone(),
            local_control_host("server"),
        );
        let server_endpoint = endpoint.verbs_descriptor("server", &server_host);
        validate_control_endpoint_metadata(&start.client_endpoint, "client")?;
        validate_control_endpoint_metadata(&server_endpoint, "server")?;
        let ready = VerbsHostProtocolV2RunReady {
            message: "protocol_v2_run_ready".to_owned(),
            request_id: start.request_id,
            server_endpoint,
            server_native_endpoint: endpoint.native_descriptor(),
        };
        write_control(&mut stream, &ready)?;
        endpoint.connect(&start.client_native_endpoint)?;
        endpoint.post_recv(start.request_wire_bytes)?;
        write_control(
            &mut stream,
            &VerbsHostProtocolV2RecvReady {
                message: "protocol_v2_recv_ready".to_owned(),
                request_id: start.request_id,
            },
        )?;
        endpoint.poll(0, 1, default_control_timeout())?;
        let mut request_frame = vec![0_u8; start.request_wire_bytes];
        endpoint.copy_recv(&mut request_frame, start.request_wire_bytes)?;
        endpoint.traffic.received(start.request_wire_bytes);
        let request = ExpertProtocolV2RequestView::parse(&request_frame)
            .context("parsing verbs-host ProtocolV2 request frame")?;
        if request.header.request_id != start.request_id {
            bail!(
                "verbs-host ProtocolV2 request_id {} did not match control request_id {}",
                request.header.request_id,
                start.request_id
            );
        }
        let response = executor.execute_with_identity(&request)?;
        let mut response_frame = ExpertProtocolV2FrameBuffer::new();
        let response_prefix = response_frame.encode_response_prefix(&response)?;
        let response_wire_bytes = response_prefix
            .len()
            .checked_add(response.partial_output_payload.len())
            .context("verbs-host ProtocolV2 response byte count overflow")?;
        if response_wire_bytes != start.response_wire_bytes {
            bail!(
                "verbs-host ProtocolV2 executor response frame bytes {} did not match registered response frame bytes {}; dynamic response sizing is not supported by this RDMA handshake",
                response_wire_bytes,
                start.response_wire_bytes
            );
        }
        endpoint.send_parts_at(
            response_prefix,
            &response.partial_output_payload,
            0,
            VERBS_HOST_SEND_WR_ID,
        )?;
        endpoint.poll(1, 0, default_control_timeout())?;
    }
}

fn handle_mapped_protocol_v2_ring_connection(
    stream: TcpStream,
    executor: Arc<dyn ProtocolV2ExpertExecutor>,
    library: Arc<NativeLibrary>,
    start: VerbsHostMappedRdmaRingStart,
) -> Result<()> {
    let transport = TcpTransportConfig::default();
    let response_library = Arc::clone(&library);
    let mut ring = VerbsHostMappedRdmaRing::accept_started(stream, &transport, start, library)?;
    let mut response_frame = ExpertProtocolV2FrameBuffer::new();
    loop {
        let request_slot = match ring.wait_recv_slot() {
            Ok(slot) => slot,
            Err(error) if is_verbs_host_rdma_poll_timeout(&error) => continue,
            Err(error) => return Err(error),
        };
        let request_capacity = request_slot.capacity_bytes;
        let request_storage = unsafe {
            std::slice::from_raw_parts(request_slot.host_ptr.cast_const(), request_capacity)
        };
        let request_wire_bytes = persistent_protocol_v2_request_wire_bytes_from_header(
            &request_storage[..EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN],
            request_capacity,
        )?;
        ring.endpoint.traffic.received(request_wire_bytes);
        let request = ExpertProtocolV2RequestView::parse(&request_storage[..request_wire_bytes])
            .context("parsing mapped RDMA ring ProtocolV2 request")?;
        let device_payload = protocol_v2_request_device_payload(
            &request_storage[..request_wire_bytes],
            &request,
            request_slot.device_buffer,
            None,
            0,
        )?;
        let mut emitted = 0_usize;
        executor.execute_streaming_device_payload_with_identity(
            &request,
            device_payload,
            &mut |response| {
                let response_slot = ring.reserve_send_slot()?;
                let response_wire_bytes = match response {
                    ProtocolV2ExecutorResponseRef::Host(response) => {
                        let response_prefix =
                            response_frame.encode_borrowed_response_prefix(&response)?;
                        let wire_bytes = response_prefix
                            .len()
                            .checked_add(response.partial_output_payload.len())
                            .context("mapped RDMA ring response byte count overflow")?;
                        anyhow::ensure!(
                            wire_bytes <= response_slot.capacity_bytes,
                            "mapped RDMA ring response bytes {wire_bytes} exceed capacity {}",
                            response_slot.capacity_bytes
                        );
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                response_prefix.as_ptr(),
                                response_slot.host_ptr,
                                response_prefix.len(),
                            );
                            std::ptr::copy_nonoverlapping(
                                response.partial_output_payload.as_ptr(),
                                response_slot.host_ptr.add(response_prefix.len()),
                                response.partial_output_payload.len(),
                            );
                        }
                        wire_bytes
                    }
                    ProtocolV2ExecutorResponseRef::Device(response) => {
                        let response_prefix =
                            response_frame.encode_device_response_prefix(&response)?;
                        let wire_bytes = response_prefix
                            .len()
                            .checked_add(response.partial_output_payload.bytes)
                            .context("mapped RDMA ring device response byte count overflow")?;
                        anyhow::ensure!(
                            wire_bytes <= response_slot.capacity_bytes,
                            "mapped RDMA ring device response bytes {wire_bytes} exceed capacity {}",
                            response_slot.capacity_bytes
                        );
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                response_prefix.as_ptr(),
                                response_slot.host_ptr,
                                response_prefix.len(),
                            );
                        }
                        let destination = protocol_v2_device_buffer_slice(
                            response_slot.device_buffer,
                            response_prefix.len(),
                            response.partial_output_payload.bytes,
                            "mapped RDMA ring response payload",
                        )?;
                        response_library.copy_d2d(
                            destination,
                            response.partial_output_payload,
                            response.partial_output_payload.bytes,
                        )?;
                        wire_bytes
                    }
                };
                ring.post_reserved_send(response_wire_bytes)?;
                emitted = emitted
                    .checked_add(1)
                    .context("mapped RDMA ring emitted response count overflow")?;
                Ok(())
            },
        )?;
        anyhow::ensure!(emitted > 0, "mapped RDMA ring executor emitted no response");
        ring.release_recv_slot(request_slot.sequence)?;
    }
}

fn protocol_v2_request_device_payload(
    request_storage: &[u8],
    request: &ExpertProtocolV2RequestView<'_>,
    frame: CuteafdDeviceBuffer,
    response_slot: Option<CuteafdDeviceBuffer>,
    execution_lane: u32,
) -> Result<ProtocolV2RequestDevicePayload> {
    let storage_start = request_storage.as_ptr() as usize;
    let mapped = |bytes: &[u8], label: &str| -> Result<CuteafdDeviceBuffer> {
        let offset = (bytes.as_ptr() as usize).checked_sub(storage_start)
            .with_context(|| format!("ProtocolV2 {label} starts before its mapped frame"))?;
        let end = offset.checked_add(bytes.len())
            .context("ProtocolV2 mapped payload end overflow")?;
        anyhow::ensure!(end <= request_storage.len(),
            "ProtocolV2 mapped {label} exceeds host frame bytes");
        protocol_v2_device_buffer_slice(frame, offset, bytes.len(), label)
    };
    Ok(ProtocolV2RequestDevicePayload {
        execution_lane,
        response_slot,
        hidden_payload: mapped(request.hidden_payload(), "hidden payload")?,
    })
}

fn protocol_v2_device_buffer_slice(
    buffer: CuteafdDeviceBuffer,
    offset_bytes: usize,
    bytes: usize,
    label: &str,
) -> Result<CuteafdDeviceBuffer> {
    let end = offset_bytes
        .checked_add(bytes)
        .with_context(|| format!("{label} end overflow"))?;
    anyhow::ensure!(
        end <= buffer.bytes,
        "{label} [{offset_bytes}, {end}) exceeds {} bytes",
        buffer.bytes
    );
    Ok(CuteafdDeviceBuffer {
        ptr: unsafe { buffer.ptr.cast::<u8>().add(offset_bytes).cast() },
        bytes,
        device_id: buffer.device_id,
        flags: buffer.flags,
    })
}

fn device_buffers_match(left: CuteafdDeviceBuffer, right: CuteafdDeviceBuffer) -> bool {
    left.ptr == right.ptr
        && left.bytes == right.bytes
        && left.device_id == right.device_id
        && left.flags == right.flags
}

fn handle_verbs_host_protocol_v2_persistent_connection(
    stream: TcpStream,
    _reader: BufReader<TcpStream>,
    executor: Arc<dyn ProtocolV2ExpertExecutor>,
    library: Arc<NativeLibrary>,
    start: VerbsHostProtocolV2PersistentStart,
) -> Result<()> {
    let mut connection = LocalVerbsExpertConnection::initialize(
        stream,
        library,
        start,
        crate::protocol_v2_timing_from_env(),
    )?;
    loop {
        if !connection.poll(None, |request, payload, emit| {
            executor.execute_streaming_device_payload_with_identity(request, payload, emit)
        })? { std::hint::spin_loop(); }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct VerbsHostProtocolV2RunStart {
    message: String,
    request_id: u64,
    request_wire_bytes: usize,
    response_wire_bytes: usize,
    request_registered_span_bytes: usize,
    response_registered_span_bytes: usize,
    client_endpoint: VerbsHostRcEndpointDescriptor,
    client_native_endpoint: VerbsHostNativeEndpointDescriptor,
}

#[derive(Debug, Serialize, Deserialize)]
struct VerbsHostProtocolV2RunReady {
    message: String,
    request_id: u64,
    server_endpoint: VerbsHostRcEndpointDescriptor,
    server_native_endpoint: VerbsHostNativeEndpointDescriptor,
}

#[derive(Debug, Serialize, Deserialize)]
struct VerbsHostProtocolV2PersistentStart {
    message: String,
    wire_version: u32,
    #[serde(default)]
    execution_lane: u32,
    request_capacity_wire_bytes: usize,
    response_capacity_wire_bytes: usize,
    request_registered_span_bytes: usize,
    response_registered_span_bytes: usize,
    ring_depth: usize,
    request_slot_stride_bytes: usize,
    response_slot_stride_bytes: usize,
    client_endpoint: VerbsHostRcEndpointDescriptor,
    client_native_endpoint: VerbsHostNativeEndpointDescriptor,
    /// RoCE v2 flow label both QPs connect with (`CUTEAFD_RDMA_BOND_BALANCE`);
    /// absent or 0: the kernel derives one from the QP numbers.
    #[serde(default, skip_serializing_if = "is_zero_label")]
    flow_label: u32,
    /// Immutable coordinator selection established before worker allocation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    worker_selection_digest: Option<String>,
    /// Index in the coordinator's sealed endpoint set; not an execution lane.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    model_endpoint: Option<u32>,
}

impl VerbsHostProtocolV2PersistentStart {
    // Automatic selection leaves the caller's endpoint hint empty. The
    // handshake carries the actual lease for both automatic and bound clients.
    fn ring_admission(&self, peer: SocketAddr, timing: bool) -> Option<(u32, serde_json::Value)> {
        let index = self.model_endpoint.filter(|_| timing)?;
        Some((index, crate::worker_selection::peer_ring_admission(peer)?))
    }
}

fn is_zero_label(label: &u32) -> bool {
    *label == 0
}

#[derive(Debug, Serialize, Deserialize)]
struct VerbsHostProtocolV2PersistentReady {
    message: String,
    wire_version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    expert_grouping: Option<crate::worker_selection::InstalledExpertGrouping>,
    server_endpoint: VerbsHostRcEndpointDescriptor,
    server_native_endpoint: VerbsHostNativeEndpointDescriptor,
    /// The start's flow label, echoed by a server that connected with it.
    #[serde(default, skip_serializing_if = "is_zero_label")]
    flow_label: u32,
}

#[derive(Debug, Serialize, Deserialize)]
struct VerbsHostProtocolV2RecvReady {
    message: String,
    request_id: u64,
}

/// Once attached to native memory, credit returns only after confirmed teardown.
#[derive(Default)]
struct EndpointCredits {
    rings: Option<RingReservation>,
    endpoint: Option<crate::worker_selection::EndpointReservation>,
}

impl EndpointCredits {
    fn retire(&mut self, cleanup: impl FnOnce() -> Result<()>) -> Result<()> {
        cleanup()?;
        self.rings.take();
        self.endpoint.take();
        Ok(())
    }
}

impl Drop for EndpointCredits {
    fn drop(&mut self) {
        // A failed quiesce retains registered memory, so keep its charge too.
        std::mem::forget(self.rings.take());
        std::mem::forget(self.endpoint.take());
    }
}

struct NativeRdmaEndpoint {
    library: Arc<NativeLibrary>,
    info: CuteafdRdmaRcEndpointInfo,
    terminal_owner: Option<Arc<AtomicBool>>,
    traffic: Arc<crate::traffic::WireCounter>,
    credits: EndpointCredits,
}

// SAFETY: the endpoint is a native RC QP/CQ/MR handle set. ibverbs objects
// are thread-safe and carry no thread affinity; every mutating operation goes
// through the owning session (`&mut`), so one thread drives a QP at a time.
// Shared `Arc` owners (retained response frames) only keep the handle alive
// and never operate on it. This lets a prefill transport worker own a link's
// sessions for a call while the engine thread queues GPU work.
unsafe impl Send for NativeRdmaEndpoint {}
// SAFETY: as above; `&NativeRdmaEndpoint` exposes no operation that mutates
// QP state concurrently with the owning session.
unsafe impl Sync for NativeRdmaEndpoint {}

impl NativeRdmaEndpoint {
    #[allow(clippy::too_many_arguments)]
    fn create_from_wire_bytes_on_device(
        library: Arc<NativeLibrary>,
        role: &str,
        request_frame_bytes: usize,
        response_frame_bytes: usize,
        request_registered_span_bytes: usize,
        response_registered_span_bytes: usize,
        local_psn: u32,
        rdma_device: Option<&crate::fabric::RdmaSelection>,
    ) -> Result<Self> {
        Self::create_from_wire_bytes_with_buffer_flags(
            library,
            role,
            request_frame_bytes,
            response_frame_bytes,
            request_registered_span_bytes,
            response_registered_span_bytes,
            local_psn,
            0,
            VERBS_HOST_RDMA_RING_DEPTH as u32,
            rdma_device,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn create_from_wire_bytes_mapped_on_device(
        library: Arc<NativeLibrary>,
        role: &str,
        request_frame_bytes: usize,
        response_frame_bytes: usize,
        request_registered_span_bytes: usize,
        response_registered_span_bytes: usize,
        local_psn: u32,
        rdma_device: Option<&crate::fabric::RdmaSelection>,
    ) -> Result<Self> {
        Self::create_from_wire_bytes_with_buffer_flags(
            library,
            role,
            request_frame_bytes,
            response_frame_bytes,
            request_registered_span_bytes,
            response_registered_span_bytes,
            local_psn,
            CUTEAFD_HOST_BUFFER_FLAG_PINNED | CUTEAFD_HOST_BUFFER_FLAG_MAPPED,
            8,
            rdma_device,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn create_from_wire_bytes_mapped_for_ring_on_device(
        library: Arc<NativeLibrary>,
        role: &str,
        request_frame_bytes: usize,
        response_frame_bytes: usize,
        request_registered_span_bytes: usize,
        response_registered_span_bytes: usize,
        local_psn: u32,
        ring_depth: usize,
        rdma_device: Option<&crate::fabric::RdmaSelection>,
        max_sge: u32,
    ) -> Result<Self> {
        let queue_depth = u32::try_from(ring_depth.max(VERBS_HOST_RDMA_RING_DEPTH))
            .context("mapped RDMA ring depth exceeds u32")?;
        Self::create_from_wire_bytes_with_buffer_flags(
            library,
            role,
            request_frame_bytes,
            response_frame_bytes,
            request_registered_span_bytes,
            response_registered_span_bytes,
            local_psn,
            CUTEAFD_HOST_BUFFER_FLAG_PINNED | CUTEAFD_HOST_BUFFER_FLAG_MAPPED,
            queue_depth,
            rdma_device,
            max_sge,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn create_from_wire_bytes_with_buffer_flags(
        library: Arc<NativeLibrary>,
        role: &str,
        request_frame_bytes: usize,
        response_frame_bytes: usize,
        request_registered_span_bytes: usize,
        response_registered_span_bytes: usize,
        local_psn: u32,
        host_buffer_flags: u64,
        queue_depth: u32,
        rdma_device: Option<&crate::fabric::RdmaSelection>,
        max_sge: u32,
    ) -> Result<Self> {
        let (send_frame_bytes, recv_frame_bytes, send_span, recv_span) = match role {
            "client" => (
                request_frame_bytes,
                response_frame_bytes,
                request_registered_span_bytes,
                response_registered_span_bytes,
            ),
            "server" => (
                response_frame_bytes,
                request_frame_bytes,
                response_registered_span_bytes,
                request_registered_span_bytes,
            ),
            other => bail!("unsupported verbs-host RDMA endpoint role: {other}"),
        };
        let rdma_device = rdma_device.context("RDMA endpoint requires an address-selected device/port/GID")?;
        let info = library.rdma_rc_endpoint_create_on_gid_with_buffer_flags(
            &rdma_device.device, rdma_device.port, rdma_device.gid_index, local_psn,
            send_frame_bytes, recv_frame_bytes, send_span, recv_span,
            queue_depth, queue_depth, max_sge, host_buffer_flags,
        )?;
        Ok(Self { library, info, terminal_owner: None, credits: EndpointCredits::default(),
            traffic: crate::traffic::register(&rdma_device.device, rdma_device.port, "", c_char_array_to_string(&info.gid_hex), info.active_mtu) })
    }

    fn send_buffer_view(&self) -> Result<CuteafdRdmaRcEndpointBufferView> {
        self.library
            .rdma_rc_endpoint_buffer_view(self.info.handle, false)
    }

    fn recv_buffer_view(&self) -> Result<CuteafdRdmaRcEndpointBufferView> {
        self.library
            .rdma_rc_endpoint_buffer_view(self.info.handle, true)
    }

    fn native_descriptor(&self) -> VerbsHostNativeEndpointDescriptor {
        VerbsHostNativeEndpointDescriptor {
            port_num: self.info.port_num,
            qp_num: self.info.qp_num,
            psn: self.info.psn,
            lid: self.info.lid,
            active_mtu: self.info.active_mtu,
            gid_hex: c_char_array_to_string(&self.info.gid_hex),
            send_frame_bytes: self.info.send_frame_bytes,
            recv_frame_bytes: self.info.recv_frame_bytes,
            send_registered_span_bytes: self.info.send_registered_span_bytes,
            recv_registered_span_bytes: self.info.recv_registered_span_bytes,
            max_send_wr: self.info.max_send_wr,
            max_recv_wr: self.info.max_recv_wr,
            max_sge: self.info.max_sge,
            device_name: c_char_array_to_string(&self.info.device_name),
            status: c_char_array_to_string(&self.info.status),
        }
    }

    fn verbs_descriptor(&self, role: &str, host: &str) -> VerbsHostRcEndpointDescriptor {
        VerbsHostRcEndpointDescriptor {
            role: role.to_owned(),
            host: host.to_owned(),
            port_num: self.info.port_num,
            qp_num: self.info.qp_num,
            psn: self.info.psn,
            gid_hex: c_char_array_to_string(&self.info.gid_hex),
            send_frame_bytes: self.info.send_frame_bytes,
            recv_frame_bytes: self.info.recv_frame_bytes,
            send_registered_span_bytes: self.info.send_registered_span_bytes,
            recv_registered_span_bytes: self.info.recv_registered_span_bytes,
            max_send_wr: self.info.max_send_wr,
            max_recv_wr: self.info.max_recv_wr,
            max_sge: self.info.max_sge,
        }
    }

    fn connect(&self, peer: &VerbsHostNativeEndpointDescriptor) -> Result<()> {
        self.traffic.peer(&peer.gid_hex);
        self.library.rdma_rc_endpoint_connect(
            self.info.handle,
            peer.qp_num,
            peer.psn,
            peer.lid,
            &peer.gid_hex,
        )
    }

    /// [`Self::connect`] with an explicit RoCE v2 flow label (fixing this QP's
    /// UDP source port); label 0 is exactly [`Self::connect`].
    fn connect_with_flow_label(&self, peer: &VerbsHostNativeEndpointDescriptor, flow_label: u32) -> Result<()> {
        if flow_label == 0 {
            return self.connect(peer);
        }
        self.traffic.peer(&peer.gid_hex);
        self.library.rdma_rc_endpoint_connect_flow_label(
            self.info.handle,
            peer.qp_num,
            peer.psn,
            peer.lid,
            &peer.gid_hex,
            flow_label,
        )
    }

    fn post_recv(&self, bytes: usize) -> Result<()> {
        self.post_recv_at(0, bytes, VERBS_HOST_RECV_WR_ID)
    }

    fn post_recv_at(&self, offset_bytes: usize, bytes: usize, wr_id: u64) -> Result<()> {
        self.library
            .rdma_rc_endpoint_post_recv_at(self.info.handle, offset_bytes, bytes, wr_id)
    }

    fn send(&self, frame: &[u8]) -> Result<()> {
        self.send_at(frame, 0, VERBS_HOST_SEND_WR_ID)
    }

    fn send_at(&self, frame: &[u8], offset_bytes: usize, wr_id: u64) -> Result<()> {
        self.library
            .rdma_rc_endpoint_send_at(self.info.handle, frame, offset_bytes, wr_id)?;
        self.traffic.sent(frame.len());
        Ok(())
    }

    fn post_send_at(&self, offset_bytes: usize, bytes: usize, wr_id: u64) -> Result<()> {
        self.library
            .rdma_rc_endpoint_post_send_at(self.info.handle, offset_bytes, bytes, wr_id)?;
        self.traffic.sent(bytes);
        Ok(())
    }

    fn send_parts_at(
        &self,
        prefix: &[u8],
        payload: &[u8],
        offset_bytes: usize,
        wr_id: u64,
    ) -> Result<()> {
        self.library.rdma_rc_endpoint_send_parts_at(
            self.info.handle,
            prefix,
            payload,
            offset_bytes,
            wr_id,
        )?;
        self.traffic.sent(prefix.len() + payload.len());
        Ok(())
    }

    fn poll(&self, send: u32, recv: u32, active_timeout: Duration) -> Result<()> {
        self.poll_stats(send, recv, active_timeout)?;
        Ok(())
    }

    fn poll_stats(
        &self,
        send: u32,
        recv: u32,
        active_timeout: Duration,
    ) -> Result<CuteafdRdmaRcCompletionStats> {
        self.library.rdma_rc_endpoint_poll(
            self.info.handle,
            send,
            recv,
            u32::MAX,
            active_poll_timeout_ms(active_timeout),
        )
    }

    /// [`Self::poll_stats`] for an idle owner: the completion-event wait ends
    /// after `window` at the latest, and a window without a completion is the
    /// native timeout error (`is_verbs_host_rdma_poll_timeout`). `poll_stats`
    /// raises every timeout to at least 30 s, which suits an exchange in
    /// flight and would hold an owner of several connections on one of them.
    fn wait_stats(
        &self,
        send: u32,
        recv: u32,
        window: Duration,
    ) -> Result<CuteafdRdmaRcCompletionStats> {
        self.library.rdma_rc_endpoint_poll(
            self.info.handle,
            send,
            recv,
            u32::MAX,
            idle_wait_timeout_ms(window),
        )
    }

    fn try_poll(&self, send: u32, recv: u32) -> Result<CuteafdRdmaRcCompletionStats> {
        self.library
            .rdma_rc_endpoint_try_poll(self.info.handle, send, recv)
    }

    fn copy_recv(&self, out: &mut [u8], bytes: usize) -> Result<()> {
        self.copy_recv_at(out, 0, bytes)
    }

    fn copy_recv_at(&self, out: &mut [u8], offset_bytes: usize, bytes: usize) -> Result<()> {
        self.library
            .rdma_rc_endpoint_copy_recv_at(self.info.handle, out, offset_bytes, bytes)
    }

    fn terminal_quiesce(&self) -> Result<()> {
        let result = self.library.rdma_rc_endpoint_quiesce(self.info.handle);
        if result.is_err() {
            if let Some(owner) = &self.terminal_owner { owner.store(true, Ordering::Release); }
        }
        result
    }
}

impl Drop for NativeRdmaEndpoint {
    fn drop(&mut self) {
        let needs_quiesce = self.terminal_owner.is_some() || self.credits.rings.is_some() || self.credits.endpoint.is_some();
        let mut credits = std::mem::take(&mut self.credits);
        let result = credits.retire(|| {
            if !self.info.handle.is_null() {
                if needs_quiesce { self.terminal_quiesce()?; }
                self.library.rdma_rc_endpoint_destroy(self.info.handle)?;
                self.info.handle = std::ptr::null_mut();
            }
            Ok(())
        });
        if let Err(error) = result {
            // Registered memory (and its admission credit) is still live.
            std::mem::forget(self.library.clone());
            tracing::error!(%error, "retaining terminal RDMA endpoint and credit after failed teardown");
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerbsHostMappedRdmaRingConfig {
    pub slot_capacity_bytes: usize,
    pub depth: usize,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct VerbsHostMappedRdmaPollStats {
    pub send_completions: usize,
    pub recv_completions: usize,
    pub poll_iterations: u64,
}

impl VerbsHostMappedRdmaPollStats {
    fn from_native(stats: CuteafdRdmaRcCompletionStats) -> Self {
        Self {
            send_completions: stats.send_completions as usize,
            recv_completions: stats.recv_completions as usize,
            poll_iterations: stats.poll_iterations as u64,
        }
    }

    fn merge(&mut self, other: Self) {
        self.send_completions += other.send_completions;
        self.recv_completions += other.recv_completions;
        self.poll_iterations += other.poll_iterations;
    }
}

impl VerbsHostMappedRdmaRingConfig {
    pub fn new(slot_capacity_bytes: usize, depth: usize) -> Result<Self> {
        let alignment = crate::verbs_host_capabilities().preferred_alignment;
        VerbsHostRdmaRing::new_with_max_depth(
            slot_capacity_bytes,
            alignment,
            depth,
            VERBS_HOST_MAPPED_RDMA_RING_MAX_DEPTH,
        )?;
        Ok(Self {
            slot_capacity_bytes,
            depth,
        })
    }

    fn layout(self) -> Result<VerbsHostRdmaRing> {
        VerbsHostRdmaRing::new_with_max_depth(
            self.slot_capacity_bytes,
            crate::verbs_host_capabilities().preferred_alignment,
            self.depth,
            VERBS_HOST_MAPPED_RDMA_RING_MAX_DEPTH,
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub struct VerbsHostMappedRdmaSlot {
    pub sequence: u64,
    pub slot_index: usize,
    pub capacity_bytes: usize,
    pub host_ptr: *mut u8,
    pub device_buffer: CuteafdDeviceBuffer,
}

// The endpoint owns the mapped allocation. Slots are borrowed addresses and may
// move between worker threads, but they must not outlive their ring.
unsafe impl Send for VerbsHostMappedRdmaSlot {}

#[derive(Debug, Serialize, Deserialize)]
struct VerbsHostMappedRdmaRingStart {
    message: String,
    slot_capacity_bytes: usize,
    slot_stride_bytes: usize,
    ring_depth: usize,
    registered_span_bytes: usize,
    client_native_endpoint: VerbsHostNativeEndpointDescriptor,
}

#[derive(Debug, Serialize, Deserialize)]
struct VerbsHostMappedRdmaRingReady {
    message: String,
    server_native_endpoint: VerbsHostNativeEndpointDescriptor,
}

pub struct VerbsHostMappedRdmaRing {
    _control_stream: TcpStream,
    endpoint: NativeRdmaEndpoint,
    layout: VerbsHostRdmaRing,
    send_view: CuteafdRdmaRcEndpointBufferView,
    recv_view: CuteafdRdmaRcEndpointBufferView,
    send_sequence: u64,
    send_in_flight: usize,
    reserved_send_sequence: Option<u64>,
    recv_completion_sequence: u64,
    recv_release_sequence: u64,
    benchmark_payload: Option<BenchmarkSendPayload>,
}

struct BenchmarkSendPayload {
    allocation: Option<CuteafdDeviceBuffer>,
    region: u32,
    header_bytes: usize,
    payload_bytes: usize,
}

// All endpoint operations require `&mut self`; the native QP and borrowed views
// therefore retain single-threaded ownership when the ring moves to a worker.
unsafe impl Send for VerbsHostMappedRdmaRing {}

impl Drop for VerbsHostMappedRdmaRing {
    fn drop(&mut self) {
        if let Some(mut raw) = self.benchmark_payload.as_mut().and_then(|payload| payload.allocation.take()) {
            let retired = self.endpoint.terminal_quiesce().and_then(|()|
                self.endpoint.library.rdma_rc_endpoint_destroy(self.endpoint.info.handle));
            match retired {
                Ok(()) => {
                    self.endpoint.info.handle = std::ptr::null_mut();
                    if let Err(error) = self.endpoint.library.free_device_buffer(&mut raw) {
                        tracing::error!(%error, "failed to free retired diagnostic device SEND ring");
                    }
                }
                Err(error) => {
                    // DMA may still read this allocation; leak it and its library.
                    std::mem::forget(self.endpoint.library.clone());
                    tracing::error!(%error, "retaining diagnostic device SEND storage after failed drain");
                }
            }
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
#[test]
#[ignore = "requires explicit NVMe native fixture directory"]
fn device_send_registration_failure_uses_pinned_payload_without_reallocation() -> Result<()> {
    let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build()?;
    let library = Arc::new(fixture.load()?);
    let config = VerbsHostMappedRdmaRingConfig::new(32768, 2)?;
    let layout = config.layout()?;
    let mut storage = vec![0u8; layout.registered_span_bytes];
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let stream = TcpStream::connect(listener.local_addr()?)?;
    let (_peer, _) = listener.accept()?;
    let endpoint = NativeRdmaEndpoint {
        library, info: CuteafdRdmaRcEndpointInfo { handle: 1usize as *mut c_void, ..Default::default() },
        terminal_owner: None, credits: EndpointCredits::default(),
        traffic: crate::traffic::register("fixture", 1, "fixture", String::new(), 1024),
    };
    let view = CuteafdRdmaRcEndpointBufferView { host_ptr: storage.as_mut_ptr().cast(),
        device_ptr: storage.as_mut_ptr().cast(), bytes: storage.len(), ..Default::default() };
    let mut ring = VerbsHostMappedRdmaRing {
        _control_stream: stream, endpoint, layout, send_view: view, recv_view: view,
        send_sequence: 0, send_in_flight: 0, reserved_send_sequence: None,
        recv_completion_sequence: 0, recv_release_sequence: 0, benchmark_payload: None,
    };
    let payload = vec![0xA7; 32768 - 8];
    let fallback = ring.initialize_benchmark_payload(8, &payload, true)?;
    assert!(fallback.unwrap().contains("injected CPU fixture failure"));
    let selected = ring.benchmark_payload.as_ref().unwrap();
    assert!(selected.allocation.is_none());
    assert_eq!(selected.region, 7);
    for slot in 0..layout.depth {
        let offset = layout.slot_offset(slot) + 8;
        assert_eq!(&storage[offset..offset + payload.len()], payload);
    }
    assert_eq!(fixture.events()?, "DGdH", "allocate, failed device MR, free, pinned MR");
    drop(ring);
    assert_eq!(fixture.events()?, "DGdHXU");
    Ok(())
}

impl VerbsHostMappedRdmaRing {
    pub fn connect(
        peer: &str,
        transport: &TcpTransportConfig,
        config: VerbsHostMappedRdmaRingConfig,
    ) -> Result<Self> {
        Self::connect_inner(peer, transport, config, None)
    }


    fn connect_inner(
        peer: &str,
        transport: &TcpTransportConfig,
        config: VerbsHostMappedRdmaRingConfig,
        rdma_device: Option<&crate::fabric::RdmaSelection>,
    ) -> Result<Self> {
        verbs_host_preflight()?;
        anyhow::ensure!(
            config.slot_capacity_bytes <= transport.max_frame_bytes,
            "mapped RDMA ring slot capacity {} exceeds transport maximum {}",
            config.slot_capacity_bytes,
            transport.max_frame_bytes
        );
        let layout = config.layout()?;
        let library = load_verbs_host_native_library()?;
        let peer_addr = resolve_control_peer(peer)?;
        let (selected_device, routed_local_ip) = match rdma_device {
            Some(device) => (device.clone(), None),
            None => {
                let (device, local_ip) = verbs_host_rdma_device_for_peer(peer_addr)?;
                (device, Some(local_ip))
            }
        };
        let control_timeout = bootstrap_control_timeout(transport.timeout);
        let (endpoint, stream, mut reader, _start) = open_verbs_control_after_local_prepare(
            peer_addr,
            peer,
            routed_local_ip,
            transport.timeout,
            control_timeout,
            || {
                NativeRdmaEndpoint::create_from_wire_bytes_mapped_for_ring_on_device(
                    Arc::clone(&library),
                    "client",
                    layout.slot_capacity_bytes,
                    layout.slot_capacity_bytes,
                    layout.registered_span_bytes,
                    layout.registered_span_bytes,
                    next_local_psn("client"),
                    layout.depth,
                    Some(&selected_device),
                    2,
                )
            },
            |endpoint| {
                Ok(VerbsHostMappedRdmaRingStart {
                    message: "mapped_rdma_ring_start".to_owned(),
                    slot_capacity_bytes: layout.slot_capacity_bytes,
                    slot_stride_bytes: layout.slot_stride_bytes,
                    ring_depth: layout.depth,
                    registered_span_bytes: layout.registered_span_bytes,
                    client_native_endpoint: endpoint.native_descriptor(),
                })
            },
        )?;
        let ready: VerbsHostMappedRdmaRingReady = read_control(&mut reader)
            .with_context(|| format!("waiting for mapped_rdma_ring_ready from {peer}"))?;
        anyhow::ensure!(
            ready.message == "mapped_rdma_ring_ready",
            "mapped RDMA ring client received unexpected ready message {}",
            ready.message
        );
        validate_mapped_ring_endpoint(&ready.server_native_endpoint, layout, "server")?;
        endpoint.connect(&ready.server_native_endpoint)?;
        Self::finish(stream, endpoint, layout)
    }

    pub fn accept(stream: TcpStream, transport: &TcpTransportConfig) -> Result<Self> {
        verbs_host_preflight()?;
        configure_control_stream(&stream, bootstrap_control_timeout(transport.timeout))?;
        let mut reader = BufReader::new(stream.try_clone()?);
        let start: VerbsHostMappedRdmaRingStart = read_control(&mut reader)?;
        let library = load_verbs_host_native_library()?;
        Self::accept_started(stream, transport, start, library)
    }

    fn accept_started(
        mut stream: TcpStream,
        transport: &TcpTransportConfig,
        start: VerbsHostMappedRdmaRingStart,
        library: Arc<NativeLibrary>,
    ) -> Result<Self> {
        let rdma_device = verbs_host_rdma_device_for_stream(&stream)?;
        anyhow::ensure!(
            start.message == "mapped_rdma_ring_start",
            "mapped RDMA ring server received unexpected start message {}",
            start.message
        );
        anyhow::ensure!(
            start.slot_capacity_bytes <= transport.max_frame_bytes,
            "mapped RDMA ring slot capacity {} exceeds transport maximum {}",
            start.slot_capacity_bytes,
            transport.max_frame_bytes
        );
        let layout = VerbsHostRdmaRing::from_wire_with_max_depth(
            start.slot_capacity_bytes,
            start.slot_stride_bytes,
            start.ring_depth,
            start.registered_span_bytes,
            VERBS_HOST_MAPPED_RDMA_RING_MAX_DEPTH,
        )?;
        validate_mapped_ring_endpoint(&start.client_native_endpoint, layout, "client")?;
        let endpoint = NativeRdmaEndpoint::create_from_wire_bytes_mapped_for_ring_on_device(
            library,
            "server",
            layout.slot_capacity_bytes,
            layout.slot_capacity_bytes,
            layout.registered_span_bytes,
            layout.registered_span_bytes,
            next_local_psn("server"),
            layout.depth,
            rdma_device.as_ref(), 2,
        )?;
        endpoint.connect(&start.client_native_endpoint)?;
        for slot in 0..layout.depth {
            endpoint.post_recv_at(
                layout.slot_offset(slot),
                layout.slot_capacity_bytes,
                VERBS_HOST_RECV_WR_ID + slot as u64,
            )?;
        }
        write_control(
            &mut stream,
            &VerbsHostMappedRdmaRingReady {
                message: "mapped_rdma_ring_ready".to_owned(),
                server_native_endpoint: endpoint.native_descriptor(),
            },
        )?;
        Self::from_initialized(stream, endpoint, layout)
    }

    fn finish(
        stream: TcpStream,
        endpoint: NativeRdmaEndpoint,
        layout: VerbsHostRdmaRing,
    ) -> Result<Self> {
        for slot in 0..layout.depth {
            endpoint.post_recv_at(
                layout.slot_offset(slot),
                layout.slot_capacity_bytes,
                VERBS_HOST_RECV_WR_ID + slot as u64,
            )?;
        }
        Self::from_initialized(stream, endpoint, layout)
    }

    fn from_initialized(
        stream: TcpStream,
        endpoint: NativeRdmaEndpoint,
        layout: VerbsHostRdmaRing,
    ) -> Result<Self> {
        let send_view = endpoint.send_buffer_view()?;
        let recv_view = endpoint.recv_buffer_view()?;
        validate_mapped_endpoint_buffer_view(send_view, layout, "send")?;
        validate_mapped_endpoint_buffer_view(recv_view, layout, "receive")?;
        Ok(Self {
            _control_stream: stream,
            endpoint,
            layout,
            send_view,
            recv_view,
            send_sequence: 0,
            send_in_flight: 0,
            reserved_send_sequence: None,
            recv_completion_sequence: 0,
            recv_release_sequence: 0,
            benchmark_payload: None,
        })
    }

    /// Preinitializes immutable diagnostic payloads, outside all timed phases.
    /// Returns a registration failure when a requested device ring fell back to
    /// the existing pinned slots. Allocation/upload failures remain fatal.
    pub fn initialize_benchmark_payload(
        &mut self, header_bytes: usize, payload: &[u8], device: bool,
    ) -> Result<Option<String>> {
        anyhow::ensure!(self.send_sequence == 0 && self.benchmark_payload.is_none(),
            "benchmark payload must be selected before sending");
        anyhow::ensure!(header_bytes > 0 && !payload.is_empty()
            && header_bytes.checked_add(payload.len()).is_some_and(|bytes| bytes <= self.layout.slot_capacity_bytes),
            "benchmark header and payload must fit the slot");
        let mut fallback = None;
        if device {
            // Export one whole allocation, not an interior suballocation. CUDA's
            // recommended granularity also avoids small-allocation pooling on GB10.
            let alignment = self.endpoint.library.dmabuf_allocation_granularity()?;
            let bytes = self.layout.registered_span_bytes.checked_next_multiple_of(alignment)
                .context("device SEND ring alignment overflow")?;
            let mut raw = self.endpoint.library.alloc_device_buffer(bytes,
                cuteafd_ffi::memory_ledger::Tag::new(cuteafd_ffi::memory_ledger::MemoryKind::Transport, "transport/rdma-device-send-ring"))?;
            let view = raw;
            tracing::info!(allocation_bytes = bytes, allocation_granularity = alignment,
                "allocated whole device SEND ring");
            // SAFETY: this ring retains raw storage through endpoint destruction.
            let registered = unsafe { self.endpoint.library.rdma_rc_endpoint_register_device_region(
                self.endpoint.info.handle, view.ptr, view.bytes) };
            match registered {
                Ok(value) => {
                    // Retain ownership before any fallible upload.
                    self.benchmark_payload = Some(BenchmarkSendPayload {
                        allocation: Some(raw), region: value, header_bytes, payload_bytes: payload.len(),
                    });
                    for slot in 0..self.layout.depth {
                        let offset = self.layout.slot_offset(slot) + header_bytes;
                        // SAFETY: slot geometry bounds this slice inside view.
                        let target = CuteafdDeviceBuffer { ptr: unsafe { view.ptr.cast::<u8>().add(offset).cast() },
                            bytes: payload.len(), ..view };
                        self.endpoint.library.copy_h2d(target, payload)?;
                    }
                    return Ok(None);
                }
                Err(error) => {
                    self.endpoint.library.free_device_buffer(&mut raw)?;
                    fallback = Some(error.to_string());
                    tracing::warn!(%error, "device SEND registration failed; using pinned-host payloads");
                }
            }
        }
        for slot in 0..self.layout.depth {
            // SAFETY: initialization precedes all SENDs and geometry bounds the slot.
            unsafe { std::ptr::copy_nonoverlapping(payload.as_ptr(),
                self.send_view.host_ptr.cast::<u8>().add(self.layout.slot_offset(slot) + header_bytes), payload.len()); }
        }
        // SAFETY: endpoint-owned pinned send storage outlives all registered regions.
        let region = unsafe { self.endpoint.library.rdma_rc_endpoint_register_region(
            self.endpoint.info.handle, self.send_view.host_ptr, self.send_view.bytes)? };
        self.benchmark_payload = Some(BenchmarkSendPayload { allocation: None,
            region, header_bytes, payload_bytes: payload.len() });
        Ok(fallback)
    }

    /// Posts the reserved host header and its preinitialized payload as two SGEs.
    pub fn post_reserved_benchmark_payload(&mut self) -> Result<()> {
        let sequence = self.reserved_send_sequence.context("no reserved benchmark send slot")?;
        let payload = self.benchmark_payload.as_ref().context("benchmark payload is uninitialized")?;
        let offset = self.layout.slot_offset(sequence as usize);
        self.endpoint.library.rdma_rc_endpoint_post_send_slot_region(
            self.endpoint.info.handle, offset, payload.header_bytes, payload.region,
            offset + payload.header_bytes, payload.payload_bytes,
            VERBS_HOST_SEND_WR_ID + sequence % self.layout.depth as u64)?;
        self.endpoint.traffic.sent(payload.header_bytes + payload.payload_bytes);
        self.reserved_send_sequence = None;
        self.send_sequence = self.send_sequence.wrapping_add(1);
        self.send_in_flight += 1;
        Ok(())
    }

    pub fn config(&self) -> VerbsHostMappedRdmaRingConfig {
        VerbsHostMappedRdmaRingConfig {
            slot_capacity_bytes: self.layout.slot_capacity_bytes,
            depth: self.layout.depth,
        }
    }

    pub fn reserve_send_slot(&mut self) -> Result<VerbsHostMappedRdmaSlot> {
        self.reserve_send_slot_with_stats().map(|(slot, _)| slot)
    }

    pub fn reserve_send_slot_with_stats(
        &mut self,
    ) -> Result<(VerbsHostMappedRdmaSlot, VerbsHostMappedRdmaPollStats)> {
        anyhow::ensure!(
            self.reserved_send_sequence.is_none(),
            "mapped RDMA ring already has a reserved send slot"
        );
        let mut poll_stats = self.reclaim_send_completions_with_stats()?;
        if self.send_in_flight == self.layout.depth {
            let stats = self.endpoint.poll_stats(1, 0, default_control_timeout())?;
            poll_stats.merge(VerbsHostMappedRdmaPollStats::from_native(stats));
            self.send_in_flight -= 1;
        }
        let sequence = self.send_sequence;
        self.reserved_send_sequence = Some(sequence);
        Ok((
            mapped_ring_slot(self.send_view, self.layout, sequence)?,
            poll_stats,
        ))
    }

    pub fn post_reserved_send(&mut self, bytes: usize) -> Result<()> {
        let sequence = *self
            .reserved_send_sequence
            .as_ref()
            .context("mapped RDMA ring has no reserved send slot")?;
        anyhow::ensure!(
            bytes > 0 && bytes <= self.layout.slot_capacity_bytes,
            "mapped RDMA ring send bytes {bytes} must be in 1..={}",
            self.layout.slot_capacity_bytes
        );
        self.reserved_send_sequence = None;
        let slot_index = sequence as usize % self.layout.depth;
        self.endpoint.post_send_at(
            self.layout.slot_offset(sequence as usize),
            bytes,
            VERBS_HOST_SEND_WR_ID + slot_index as u64,
        )?;
        self.send_sequence = self.send_sequence.wrapping_add(1);
        self.send_in_flight += 1;
        Ok(())
    }



    pub fn reclaim_send_completions_with_stats(&mut self) -> Result<VerbsHostMappedRdmaPollStats> {
        if self.send_in_flight == 0 {
            return Ok(VerbsHostMappedRdmaPollStats::default());
        }
        let stats = self.endpoint.try_poll(self.send_in_flight as u32, 0)?;
        let completed = stats.send_completions as usize;
        anyhow::ensure!(
            completed <= self.send_in_flight,
            "mapped RDMA ring reclaimed {completed} sends with only {} in flight",
            self.send_in_flight
        );
        self.send_in_flight -= completed;
        Ok(VerbsHostMappedRdmaPollStats::from_native(stats))
    }

    pub fn flush_sends(&mut self) -> Result<()> {
        self.flush_sends_with_stats().map(|_| ())
    }

    pub fn flush_sends_with_stats(&mut self) -> Result<VerbsHostMappedRdmaPollStats> {
        anyhow::ensure!(
            self.reserved_send_sequence.is_none(),
            "mapped RDMA ring cannot flush while a send slot is reserved"
        );
        let mut poll_stats = VerbsHostMappedRdmaPollStats::default();
        while self.send_in_flight > 0 {
            let stats = self.endpoint.poll_stats(1, 0, default_control_timeout())?;
            poll_stats.merge(VerbsHostMappedRdmaPollStats::from_native(stats));
            self.send_in_flight -= 1;
        }
        Ok(poll_stats)
    }


    pub fn try_recv_slot_with_stats(
        &mut self,
    ) -> Result<(
        Option<VerbsHostMappedRdmaSlot>,
        VerbsHostMappedRdmaPollStats,
    )> {
        self.ensure_recv_capacity()?;
        let stats = self.endpoint.try_poll(0, 1)?;
        let poll_stats = VerbsHostMappedRdmaPollStats::from_native(stats);
        if stats.recv_completions == 0 {
            return Ok((None, poll_stats));
        }
        Ok((Some(self.take_completed_recv_slot()?), poll_stats))
    }

    pub fn wait_recv_slot(&mut self) -> Result<VerbsHostMappedRdmaSlot> {
        self.wait_recv_slot_with_stats().map(|(slot, _)| slot)
    }

    pub fn wait_recv_slot_with_stats(
        &mut self,
    ) -> Result<(VerbsHostMappedRdmaSlot, VerbsHostMappedRdmaPollStats)> {
        self.wait_recv_slot_with_timeout_and_stats(Duration::from_secs(1))
    }


    pub fn wait_recv_slot_with_timeout_and_stats(
        &mut self,
        timeout: Duration,
    ) -> Result<(VerbsHostMappedRdmaSlot, VerbsHostMappedRdmaPollStats)> {
        anyhow::ensure!(
            !timeout.is_zero(),
            "mapped RDMA receive timeout must be positive"
        );
        self.ensure_recv_capacity()?;
        let stats = self.endpoint.poll_stats(0, 1, timeout)?;
        Ok((
            self.take_completed_recv_slot()?,
            VerbsHostMappedRdmaPollStats::from_native(stats),
        ))
    }

    fn ensure_recv_capacity(&self) -> Result<()> {
        let outstanding = self
            .recv_completion_sequence
            .wrapping_sub(self.recv_release_sequence);
        anyhow::ensure!(
            outstanding < self.layout.depth as u64,
            "mapped RDMA ring has {} unreleased receive slots",
            outstanding
        );
        Ok(())
    }

    fn take_completed_recv_slot(&mut self) -> Result<VerbsHostMappedRdmaSlot> {
        let sequence = self.recv_completion_sequence;
        self.recv_completion_sequence = self.recv_completion_sequence.wrapping_add(1);
        mapped_ring_slot(self.recv_view, self.layout, sequence)
    }

    /// Account a consumed frame using its protocol length, never slot capacity.
    pub fn record_received_bytes(&self, bytes: usize) { self.endpoint.traffic.received(bytes); }

    pub fn release_recv_slot(&mut self, sequence: u64) -> Result<()> {
        anyhow::ensure!(
            sequence == self.recv_release_sequence,
            "mapped RDMA ring receive slot {sequence} released out of order; expected {}",
            self.recv_release_sequence
        );
        anyhow::ensure!(
            sequence != self.recv_completion_sequence,
            "mapped RDMA ring receive slot {sequence} has not completed"
        );
        let slot_index = sequence as usize % self.layout.depth;
        self.endpoint.post_recv_at(
            self.layout.slot_offset(sequence as usize),
            self.layout.slot_capacity_bytes,
            VERBS_HOST_RECV_WR_ID + slot_index as u64,
        )?;
        self.recv_release_sequence = self.recv_release_sequence.wrapping_add(1);
        Ok(())
    }
}

pub fn load_verbs_host_native_library() -> Result<Arc<NativeLibrary>> {
    let native_path = verbs_host_native_library_path().context(
        "native library not found; set CUTEAFD_NATIVE_LIB or build native/libcuteafd_native.so with RDMA",
    )?;
    Ok(Arc::new(unsafe { NativeLibrary::load(&native_path) }?))
}

fn validate_mapped_ring_endpoint(
    endpoint: &VerbsHostNativeEndpointDescriptor,
    layout: VerbsHostRdmaRing,
    role: &str,
) -> Result<()> {
    anyhow::ensure!(
        endpoint.send_frame_bytes == layout.slot_capacity_bytes
            && endpoint.recv_frame_bytes == layout.slot_capacity_bytes,
        "mapped RDMA ring {role} endpoint frame capacities do not match the ring"
    );
    anyhow::ensure!(
        endpoint.send_registered_span_bytes == layout.registered_span_bytes
            && endpoint.recv_registered_span_bytes == layout.registered_span_bytes,
        "mapped RDMA ring {role} endpoint registered spans do not match the ring"
    );
    anyhow::ensure!(
        endpoint.max_send_wr as usize >= layout.depth
            && endpoint.max_recv_wr as usize >= layout.depth,
        "mapped RDMA ring {role} endpoint work-request capacity is below depth {}",
        layout.depth
    );
    Ok(())
}

fn validate_mapped_endpoint_buffer_view(
    view: CuteafdRdmaRcEndpointBufferView,
    layout: VerbsHostRdmaRing,
    label: &str,
) -> Result<()> {
    anyhow::ensure!(
        !view.host_ptr.is_null() && !view.device_ptr.is_null(),
        "mapped RDMA ring {label} buffer has no host or CUDA address"
    );
    anyhow::ensure!(
        view.bytes == layout.registered_span_bytes,
        "mapped RDMA ring {label} buffer bytes {} do not match span {}",
        view.bytes,
        layout.registered_span_bytes
    );
    let expected_flags = CUTEAFD_HOST_BUFFER_FLAG_PINNED | CUTEAFD_HOST_BUFFER_FLAG_MAPPED;
    anyhow::ensure!(
        view.host_flags & expected_flags == expected_flags,
        "mapped RDMA ring {label} buffer flags {:#x} are not pinned and mapped",
        view.host_flags
    );
    Ok(())
}

fn mapped_ring_slot(
    view: CuteafdRdmaRcEndpointBufferView,
    layout: VerbsHostRdmaRing,
    sequence: u64,
) -> Result<VerbsHostMappedRdmaSlot> {
    let slot_index = sequence as usize % layout.depth;
    let offset = layout.slot_offset(sequence as usize);
    anyhow::ensure!(
        offset <= view.bytes && layout.slot_capacity_bytes <= view.bytes - offset,
        "mapped RDMA ring slot {slot_index} exceeds its registered buffer"
    );
    Ok(VerbsHostMappedRdmaSlot {
        sequence,
        slot_index,
        capacity_bytes: layout.slot_capacity_bytes,
        host_ptr: unsafe { view.host_ptr.cast::<u8>().add(offset) },
        device_buffer: CuteafdDeviceBuffer {
            ptr: unsafe { view.device_ptr.cast::<u8>().add(offset).cast() },
            bytes: layout.slot_capacity_bytes,
            device_id: view.device_id,
            flags: CUTEAFD_DEVICE_BUFFER_FLAG_MAPPED_HOST,
        },
    })
}

fn verbs_host_expected_response_for_request(
    request: &ExpertProtocolV2Request,
) -> Result<ExpertProtocolV2Response> {
    let output_payload_bytes = (request.header.row_count as usize)
        .checked_mul(request.header.hidden_row_stride_bytes as usize)
        .context("verbs-host expected response payload byte count overflow")?;
    let response = ExpertProtocolV2Response::new_with_output_stride(
        request.header.request_id,
        request.header.placement_version,
        request.header.layer_id,
        request.header.row_count,
        request.header.hidden_dim,
        request.header.hidden_dtype,
        request.header.hidden_row_stride_bytes,
        ExpertProtocolV2Status::Ok,
        vec![0_u8; output_payload_bytes],
    )?;
    Ok(if request.debug_checksum_enabled() {
        response.with_debug_checksum()
    } else {
        response
    })
}

pub(crate) fn verbs_host_expected_response_wire_bytes(request: &ExpertProtocolV2Request) -> Result<usize> {
    if let Some(plan) = &request.partial {
        // A partial reply is its header and the request's own region payload, never row-indexed.
        let rows = request.header.row_count as usize;
        anyhow::ensure!(rows > 0 && request.header.route_count as usize % rows == 0,
            "verbs-host partial reply needs a uniform top-k per row");
        let topk = request.header.route_count as usize / rows;
        let header = if request.debug_checksum_enabled() { EXPERT_PROTOCOL_V2_RESPONSE_DEBUG_HEADER_LEN }
            else { EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN };
        return header.checked_add(plan.layout_with(topk, request.header.hidden_dim as usize, request.partial_reference())?.total)
            .context("verbs-host partial reply wire byte count overflow");
    }
    let hidden_dim = request.header.hidden_dim as usize;
    let reply_row_bytes = if cuteafd_core::expert_geometry().fp32_combined_reply() {
        ExpertV2Dtype::F32.row_bytes(hidden_dim)?
    } else { ExpertV2Dtype::Bf16.row_bytes(hidden_dim)? };
    let negotiated_row_bytes = if request.nvfp4_e2m1_fp8_e4m3_response_enabled() {
        ExpertV2Dtype::Nvfp4E2m1Fp8E4m3.row_bytes(hidden_dim)?
    } else if request.header.flags & crate::EXPERT_PROTOCOL_V2_FLAG_RESPONSE_FP8_E4M3_UE8M0_K32 != 0 {
        ExpertV2Dtype::Fp8E4m3Ue8m0K32.row_bytes(hidden_dim)?
    } else if request.fp8_e4m3_row_scaled_response_enabled() {
        ExpertV2Dtype::Fp8E4m3RowScaled.row_bytes(hidden_dim)?
    } else {
        request.header.hidden_row_stride_bytes as usize
    };
    // Executors may promote packed ingress to BF16 output. Capacity planning is
    // conservative so a session negotiated by a stream-plan frame can carry
    // any later completion slice.
    let output_row_bytes = negotiated_row_bytes
        .max(request.header.hidden_row_stride_bytes as usize)
        .max(reply_row_bytes);
    let output_payload_bytes = (request.header.row_count as usize)
        .checked_mul(output_row_bytes)
        .context("verbs-host expected response payload byte count overflow")?;
    let row_index_bytes = (request.header.row_count as usize)
        .checked_mul(std::mem::size_of::<u32>())
        .context("verbs-host expected response row-index byte count overflow")?;
    let header_bytes = if request.debug_checksum_enabled() {
        EXPERT_PROTOCOL_V2_RESPONSE_DEBUG_HEADER_LEN
    } else {
        EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN
    };
    header_bytes
        // Persistent CUDA executors may complete a request as one row-indexed device response.
        // Reserve that prefix even when the request itself does not carry a streaming flag.
        .checked_add(row_index_bytes)
        .context("verbs-host expected response prefix byte count overflow")?
        .checked_add(output_payload_bytes)
        .context("verbs-host expected response wire byte count overflow")
}

fn validate_response_matches_request(
    response: &ExpertProtocolV2ResponseHeader,
    request: &ExpertProtocolV2Request,
) -> Result<()> {
    if response.request_id != request.header.request_id {
        bail!(
            "verbs-host ProtocolV2 response request_id {} did not match request_id {}",
            response.request_id,
            request.header.request_id
        );
    }
    if response.placement_version != request.header.placement_version {
        bail!(
            "verbs-host ProtocolV2 response placement_version {} did not match request placement_version {}",
            response.placement_version,
            request.header.placement_version
        );
    }
    if response.layer_id != request.header.layer_id {
        bail!(
            "verbs-host ProtocolV2 response layer_id {} did not match request layer_id {}",
            response.layer_id,
            request.header.layer_id
        );
    }
    response.ensure_success(request.header.row_count)
}

fn validate_control_endpoint_metadata(
    endpoint: &VerbsHostRcEndpointDescriptor,
    expected_role: &str,
) -> Result<()> {
    if endpoint.role != expected_role {
        bail!(
            "verbs-host ProtocolV2 control endpoint role {} did not match expected {expected_role}",
            endpoint.role
        );
    }
    if endpoint.qp_num == 0 {
        bail!("verbs-host ProtocolV2 control endpoint qp_num must be non-zero");
    }
    if endpoint.psn > 0x00ff_ffff {
        bail!("verbs-host ProtocolV2 control endpoint psn exceeds 24 bits");
    }
    if !valid_gid_hex(&endpoint.gid_hex) {
        bail!("verbs-host ProtocolV2 control endpoint gid_hex must be 32 hex characters");
    }
    Ok(())
}

fn resolve_control_peer(peer: &str) -> Result<SocketAddr> {
    let mut addrs = peer
        .to_socket_addrs()
        .with_context(|| format!("resolving verbs-host ProtocolV2 peer {peer}"))?;
    addrs
        .next()
        .with_context(|| format!("verbs-host ProtocolV2 peer {peer} resolved no addresses"))
}

fn connect_control_stream_addr(
    addr: SocketAddr,
    peer_label: &str,
    timeout: Duration,
) -> Result<TcpStream> {
    let stream = TcpStream::connect_timeout(&addr, timeout)
        .with_context(|| format!("connecting verbs-host ProtocolV2 control plane to {peer_label}"))?;
    crate::traffic::observe_peers(&[addr]);
    Ok(stream)
}

/// Prepare local RDMA resources FIRST, then open and configure the TCP control
/// stream and immediately transmit the start message.
///
/// Deferring `TcpStream::connect_timeout` until after `prepare_local` finishes
/// guarantees the Spark worker's control-plane classifier never accepts an idle
/// TCP socket while the coordinator is pinning/registering large RDMA rings.
///
/// `connect_timeout` bounds only the TCP connect handshake (`config.timeout`, e.g.
/// 5 s default so unreachable peers fail fast), while `control_timeout` sets
/// post-connect `read_timeout` / `write_timeout` (e.g.
/// [`bootstrap_control_timeout`] with a 60 s floor for `Ready`).
fn open_verbs_control_after_local_prepare<T, M, F, B>(
    peer_addr: SocketAddr,
    peer_label: &str,
    routed_local_ip: Option<IpAddr>,
    connect_timeout: Duration,
    control_timeout: Duration,
    prepare_local: F,
    build_start: B,
) -> Result<(T, TcpStream, BufReader<TcpStream>, M)>
where
    F: FnOnce() -> Result<T>,
    B: FnOnce(&T) -> Result<M>,
    M: Serialize,
{
    let local = prepare_local()?;
    let start = build_start(&local)?;
    let mut stream = connect_control_stream_addr(peer_addr, peer_label, connect_timeout)?;
    configure_control_stream(&stream, control_timeout)?;
    if let Some(expected_local_ip) = routed_local_ip {
        ensure_control_local_ip_matches_route(peer_addr, expected_local_ip, &stream)?;
    }
    let reader = BufReader::new(stream.try_clone()?);
    write_control(&mut stream, &start)?;
    Ok((local, stream, reader, start))
}

fn configure_control_stream(stream: &TcpStream, timeout: Duration) -> Result<()> {
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    Ok(())
}

fn verbs_host_control_plane_closed(stream: &TcpStream) -> Result<bool> {
    stream.set_nonblocking(true)
        .context("setting verbs-host control-plane nonblocking peek")?;
    let mut byte = [0_u8; 1];
    let peek_result = stream.peek(&mut byte);
    stream.set_nonblocking(false)
        .context("restoring verbs-host control-plane blocking mode")?;
    match peek_result {
        Ok(0) => Ok(true),
        Ok(_) => Ok(false),
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::WouldBlock
                    | std::io::ErrorKind::TimedOut
                    | std::io::ErrorKind::Interrupted
            ) =>
        {
            Ok(false)
        }
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::ConnectionReset
                    | std::io::ErrorKind::ConnectionAborted
                    | std::io::ErrorKind::BrokenPipe
                    | std::io::ErrorKind::NotConnected
            ) =>
        {
            Ok(true)
        }
        Err(error) => Err(error).context("peeking verbs-host control-plane liveness"),
    }
}

fn write_control<T: Serialize>(stream: &mut TcpStream, value: &T) -> Result<()> {
    serde_json::to_writer(&mut *stream, value)?;
    stream.write_all(b"\n")?;
    stream.flush()?;
    Ok(())
}

fn read_control<T: DeserializeOwned>(reader: &mut BufReader<TcpStream>) -> Result<T> {
    Ok(serde_json::from_value(read_control_value(reader)?)?)
}

fn read_control_value(reader: &mut BufReader<TcpStream>) -> Result<serde_json::Value> {
    let mut line = Vec::new();
    let bytes = std::io::Read::by_ref(reader).take((PERSISTENT_CONTROL_LIMIT + 1) as u64).read_until(b'\n', &mut line)?;
    if bytes == 0 {
        bail!("verbs-host ProtocolV2 control plane closed");
    }
    anyhow::ensure!(bytes <= PERSISTENT_CONTROL_LIMIT && line.last() == Some(&b'\n'),
        "invalid or oversized verbs-host bootstrap control frame");
    let value: serde_json::Value = serde_json::from_slice(&line)?;
    if value.get("message").and_then(serde_json::Value::as_str) == Some("protocol_v2_bootstrap_error") {
        bail!("verbs-host ProtocolV2 bootstrap rejected: {}",
            value.get("error").and_then(serde_json::Value::as_str).unwrap_or("unspecified peer error"));
    }
    Ok(value)
}

fn control_message(value: &serde_json::Value) -> Result<&str> {
    value
        .get("message")
        .and_then(serde_json::Value::as_str)
        .context("verbs-host ProtocolV2 control message missing string message field")
}

fn distinct_endpoint_hosts(mut client_host: String, mut server_host: String) -> (String, String) {
    if client_host == server_host {
        client_host.push_str("-client");
        server_host.push_str("-server");
    }
    (client_host, server_host)
}

fn local_control_host(role: &str) -> String {
    env::var("HOSTNAME")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| format!("local-{role}"))
}

fn next_local_psn(role: &str) -> u32 {
    let base = match role {
        "client" => 0x110000,
        "server" => 0x220000,
        _ => 0x330000,
    };
    let offset = VERBS_HOST_PSN_COUNTER.fetch_add(1, Ordering::Relaxed) & 0x0fff;
    base + offset
}

static VERBS_NATIVE_LIBRARY: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// Install the resolved CLI native library before any expert transports start.
pub fn set_verbs_host_native_library_path(path: PathBuf) -> Result<()> {
    if let Some(existing) = VERBS_NATIVE_LIBRARY.get() {
        anyhow::ensure!(existing == &path, "verbs native library already configured as {}", existing.display());
        return Ok(());
    }
    VERBS_NATIVE_LIBRARY.set(path).map_err(|_| anyhow::anyhow!("verbs native library configuration raced"))
}

fn verbs_host_native_library_path() -> Option<PathBuf> {
    if let Ok(path) = env::var("CUTEAFD_NATIVE_LIB") {
        return Some(PathBuf::from(path));
    }
    if let Some(path) = VERBS_NATIVE_LIBRARY.get() { return Some(path.clone()); }
    for candidate in [
        "native/build-cuda-sm120/libcuteafd_native.so",
        "native/build-cuda/libcuteafd_native.so",
        "native/build/libcuteafd_native.so",
    ] {
        let path = PathBuf::from(candidate);
        if path.exists() {
            return Some(path);
        }
    }
    None
}

fn protocol_v2_transport_timing_enabled() -> bool {
    env::var(PROTOCOL_V2_TCP_TIMING_ENV)
        .map(|value| {
            matches!(
                value.to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn elapsed_ms(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1000.0
}

fn elapsed_ms_optional(started: Option<Instant>) -> f64 {
    started.map(elapsed_ms).unwrap_or(0.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
struct VerbsHostRdmaRing {
    slot_capacity_bytes: usize,
    slot_stride_bytes: usize,
    depth: usize,
    registered_span_bytes: usize,
}

impl VerbsHostRdmaRing {
    fn new(slot_capacity_bytes: usize, alignment: usize, depth: usize) -> Result<Self> {
        Self::new_with_max_depth(
            slot_capacity_bytes,
            alignment,
            depth,
            VERBS_HOST_RDMA_RING_DEPTH,
        )
    }

    fn new_with_max_depth(
        slot_capacity_bytes: usize,
        alignment: usize,
        depth: usize,
        max_depth: usize,
    ) -> Result<Self> {
        if slot_capacity_bytes == 0 {
            bail!("persistent verbs-host RDMA ring slot capacity must be non-zero");
        }
        if depth == 0 || depth > max_depth {
            bail!("persistent verbs-host RDMA ring depth {depth} must be in 1..={max_depth}");
        }
        let slot_stride_bytes = align_up(slot_capacity_bytes, alignment)?;
        let registered_span_bytes = slot_stride_bytes
            .checked_mul(depth)
            .context("persistent verbs-host RDMA ring registered span overflow")?;
        Ok(Self {
            slot_capacity_bytes,
            slot_stride_bytes,
            depth,
            registered_span_bytes,
        })
    }

    fn slot_offset(self, sequence: usize) -> usize {
        (sequence % self.depth) * self.slot_stride_bytes
    }

    fn from_wire(
        slot_capacity_bytes: usize,
        slot_stride_bytes: usize,
        depth: usize,
        registered_span_bytes: usize,
    ) -> Result<Self> {
        Self::from_wire_with_max_depth(
            slot_capacity_bytes,
            slot_stride_bytes,
            depth,
            registered_span_bytes,
            VERBS_HOST_RDMA_RING_DEPTH,
        )
    }

    fn from_wire_with_max_depth(
        slot_capacity_bytes: usize,
        slot_stride_bytes: usize,
        depth: usize,
        registered_span_bytes: usize,
        max_depth: usize,
    ) -> Result<Self> {
        let expected = Self::new_with_max_depth(
            slot_capacity_bytes,
            crate::verbs_host_capabilities().preferred_alignment,
            depth,
            max_depth,
        )?;
        anyhow::ensure!(
            slot_stride_bytes == expected.slot_stride_bytes,
            "persistent verbs-host RDMA ring slot stride {slot_stride_bytes} did not match expected {}",
            expected.slot_stride_bytes
        );
        anyhow::ensure!(
            registered_span_bytes == expected.registered_span_bytes,
            "persistent verbs-host RDMA ring registered span {registered_span_bytes} did not match expected {}",
            expected.registered_span_bytes
        );
        Ok(expected)
    }
}

fn verbs_host_persistent_rings(
    config: &TcpTransportConfig,
    minimum_request_wire_bytes: usize,
    minimum_response_wire_bytes: usize,
) -> Result<(VerbsHostRdmaRing, VerbsHostRdmaRing)> {
    persistent_ring_geometry(config.max_frame_bytes, minimum_request_wire_bytes,
        minimum_response_wire_bytes,
        parse_env_usize("CUTEAFD_VERBS_HOST_RING_SLOT_BYTES", VERBS_HOST_RDMA_RING_SLOT_BYTES)?,
        crate::verbs_host_capabilities().preferred_alignment,
        parse_env_usize("CUTEAFD_VERBS_HOST_RING_DEPTH", VERBS_HOST_RDMA_RING_DEPTH)?)
}

fn persistent_ring_geometry(max_frame_bytes: usize, request_wire_bytes: usize,
    response_wire_bytes: usize, slot_bytes: usize, alignment: usize, depth: usize)
    -> Result<(VerbsHostRdmaRing, VerbsHostRdmaRing)> {
    anyhow::ensure!(max_frame_bytes > 0,
        "persistent verbs-host ProtocolV2 max frame bytes must be non-zero");
    anyhow::ensure!(request_wire_bytes <= max_frame_bytes,
        "persistent verbs-host ProtocolV2 request frame length {request_wire_bytes} exceeds max frame bytes {max_frame_bytes}");
    anyhow::ensure!(response_wire_bytes <= max_frame_bytes,
        "persistent verbs-host ProtocolV2 expected response frame length {response_wire_bytes} exceeds max frame bytes {max_frame_bytes}");
    Ok((
        VerbsHostRdmaRing::new(slot_bytes.max(request_wire_bytes).min(max_frame_bytes), alignment, depth)?,
        VerbsHostRdmaRing::new(slot_bytes.max(response_wire_bytes).min(max_frame_bytes), alignment, depth)?,
    ))
}

/// Registered request/response spans for one endpoint, using the allocation path's sizing.
pub fn verbs_host_persistent_ring_bytes(max_frame_bytes: usize, request_wire_bytes: usize,
    response_wire_bytes: usize, slot_bytes: usize, alignment: usize, depth: usize)
    -> Result<usize> {
    let (request, response) = persistent_ring_geometry(max_frame_bytes, request_wire_bytes,
        response_wire_bytes, slot_bytes, alignment, depth)?;
    request.registered_span_bytes.checked_add(response.registered_span_bytes)
        .context("persistent verbs-host RDMA endpoint span overflow")
}

fn default_control_timeout() -> Duration {
    Duration::from_secs(60)
}

/// Post-connect control-plane bootstrap timeout floor (`read_timeout` /
/// `write_timeout` for the `Ready` handshake): gives the remote Spark worker at
/// least `default_control_timeout()` (60 s) to allocate/pin/register its own
/// RDMA rings even when the caller uses `TcpTransportConfig::default()` (`5 s`),
/// while honoring longer explicit timeouts (e.g. 120 s). TCP connect itself uses
/// the caller's `config.timeout` directly.
fn bootstrap_control_timeout(requested: Duration) -> Duration {
    requested.max(default_control_timeout())
}

/// Native event-wait timeout of an exchange in flight: the caller's timeout,
/// never less than 30 s.
fn active_poll_timeout_ms(timeout: Duration) -> u32 {
    let requested = timeout.as_millis().max(1);
    let default = u128::from(30_000_u32);
    requested.max(default).min(u128::from(u32::MAX)) as u32
}

/// Native event-wait timeout of an idle wait: the caller's window in whole
/// milliseconds, never more than it asked for; at least 1 ms (the native
/// floor) and at most `u32::MAX`.
fn idle_wait_timeout_ms(window: Duration) -> u32 {
    u32::try_from(window.as_millis().max(1)).unwrap_or(u32::MAX)
}

fn parse_env_usize(name: &str, default: usize) -> Result<usize> {
    match env::var(name) {
        Ok(value) if !value.trim().is_empty() => value
            .parse::<usize>()
            .with_context(|| format!("invalid {name} value {value}")),
        _ => Ok(default),
    }
}

fn align_up(value: usize, alignment: usize) -> Result<usize> {
    let remainder = value % alignment;
    if remainder == 0 {
        return Ok(value);
    }
    value
        .checked_add(alignment - remainder)
        .context("verbs-host ProtocolV2 endpoint aligned span overflow")
}

fn validate_endpoint_descriptor(
    endpoint_plan: &VerbsHostProtocolV2EndpointPlan,
    endpoint: &VerbsHostRcEndpointDescriptor,
    expected_role: &str,
) -> Result<()> {
    if endpoint.role != expected_role {
        bail!(
            "verbs-host ProtocolV2 handshake endpoint role {} does not match expected {expected_role}",
            endpoint.role
        );
    }
    if endpoint.host.trim().is_empty() {
        bail!("verbs-host ProtocolV2 handshake endpoint host is empty");
    }
    if endpoint.port_num == 0 {
        bail!("verbs-host ProtocolV2 handshake endpoint port_num must be non-zero");
    }
    if endpoint.qp_num == 0 {
        bail!("verbs-host ProtocolV2 handshake endpoint qp_num must be non-zero");
    }
    if endpoint.psn > 0x00ff_ffff {
        bail!("verbs-host ProtocolV2 handshake endpoint psn exceeds 24 bits");
    }
    if !valid_gid_hex(&endpoint.gid_hex) {
        bail!("verbs-host ProtocolV2 handshake endpoint gid_hex must be 32 hex characters");
    }
    if endpoint.max_send_wr == 0 {
        bail!("verbs-host ProtocolV2 handshake endpoint max_send_wr must be non-zero");
    }
    if endpoint.max_recv_wr == 0 {
        bail!("verbs-host ProtocolV2 handshake endpoint max_recv_wr must be non-zero");
    }
    if endpoint.max_sge < endpoint_plan.scatter_gather_entries_per_message as u32 {
        bail!(
            "verbs-host ProtocolV2 handshake endpoint max_sge {} is smaller than required {}",
            endpoint.max_sge,
            endpoint_plan.scatter_gather_entries_per_message
        );
    }
    Ok(())
}

fn validate_endpoint_direction(
    _endpoint_plan: &VerbsHostProtocolV2EndpointPlan,
    endpoint: &VerbsHostRcEndpointDescriptor,
    expected_send_frame_bytes: usize,
    expected_recv_frame_bytes: usize,
    expected_send_registered_span_bytes: usize,
    expected_recv_registered_span_bytes: usize,
    role: &str,
) -> Result<()> {
    if endpoint.send_frame_bytes != expected_send_frame_bytes {
        bail!(
            "verbs-host ProtocolV2 handshake {role} send_frame_bytes {} does not match expected {expected_send_frame_bytes}",
            endpoint.send_frame_bytes
        );
    }
    if endpoint.recv_frame_bytes != expected_recv_frame_bytes {
        bail!(
            "verbs-host ProtocolV2 handshake {role} recv_frame_bytes {} does not match expected {expected_recv_frame_bytes}",
            endpoint.recv_frame_bytes
        );
    }
    if endpoint.send_registered_span_bytes != expected_send_registered_span_bytes {
        bail!(
            "verbs-host ProtocolV2 handshake {role} send_registered_span_bytes {} does not match expected {expected_send_registered_span_bytes}",
            endpoint.send_registered_span_bytes
        );
    }
    if endpoint.recv_registered_span_bytes != expected_recv_registered_span_bytes {
        bail!(
            "verbs-host ProtocolV2 handshake {role} recv_registered_span_bytes {} does not match expected {expected_recv_registered_span_bytes}",
            endpoint.recv_registered_span_bytes
        );
    }
    Ok(())
}

fn validate_persistent_endpoint_capacity(
    endpoint: &VerbsHostRcEndpointDescriptor,
    expected_role: &str,
    expected_send_frame_bytes: usize,
    expected_recv_frame_bytes: usize,
    expected_send_registered_span_bytes: usize,
    expected_recv_registered_span_bytes: usize,
    expected_ring_depth: usize,
) -> Result<()> {
    validate_control_endpoint_metadata(endpoint, expected_role)?;
    if endpoint.send_frame_bytes != expected_send_frame_bytes {
        bail!(
            "persistent verbs-host ProtocolV2 {expected_role} send_frame_bytes {} did not match expected {expected_send_frame_bytes}",
            endpoint.send_frame_bytes
        );
    }
    if endpoint.recv_frame_bytes != expected_recv_frame_bytes {
        bail!(
            "persistent verbs-host ProtocolV2 {expected_role} recv_frame_bytes {} did not match expected {expected_recv_frame_bytes}",
            endpoint.recv_frame_bytes
        );
    }
    if endpoint.send_registered_span_bytes != expected_send_registered_span_bytes {
        bail!(
            "persistent verbs-host ProtocolV2 {expected_role} send_registered_span_bytes {} did not match expected {expected_send_registered_span_bytes}",
            endpoint.send_registered_span_bytes
        );
    }
    if endpoint.recv_registered_span_bytes != expected_recv_registered_span_bytes {
        bail!(
            "persistent verbs-host ProtocolV2 {expected_role} recv_registered_span_bytes {} did not match expected {expected_recv_registered_span_bytes}",
            endpoint.recv_registered_span_bytes
        );
    }
    if endpoint.send_frame_bytes > endpoint.send_registered_span_bytes {
        bail!(
            "persistent verbs-host ProtocolV2 {expected_role} send frame capacity exceeds registered span"
        );
    }
    if endpoint.recv_frame_bytes > endpoint.recv_registered_span_bytes {
        bail!(
            "persistent verbs-host ProtocolV2 {expected_role} recv frame capacity exceeds registered span"
        );
    }
    if endpoint.max_send_wr < expected_ring_depth as u32 {
        bail!(
            "persistent verbs-host ProtocolV2 {expected_role} max_send_wr {} is smaller than ring depth {expected_ring_depth}",
            endpoint.max_send_wr
        );
    }
    if endpoint.max_recv_wr < expected_ring_depth as u32 {
        bail!(
            "persistent verbs-host ProtocolV2 {expected_role} max_recv_wr {} is smaller than ring depth {expected_ring_depth}",
            endpoint.max_recv_wr
        );
    }
    Ok(())
}

fn persistent_protocol_v2_request_wire_bytes_from_header(
    header: &[u8],
    request_capacity_wire_bytes: usize,
) -> Result<usize> {
    if header.len() < EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN {
        bail!(
            "persistent verbs-host ProtocolV2 request header too short: {}",
            header.len()
        );
    }
    let wire_bytes = u64::from_le_bytes(
        header[76..84]
            .try_into()
            .expect("wire bytes slice length is fixed"),
    );
    let wire_bytes = usize::try_from(wire_bytes)
        .context("persistent verbs-host ProtocolV2 request wire bytes overflowed usize")?;
    if wire_bytes < EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN {
        bail!(
            "persistent verbs-host ProtocolV2 request wire bytes {} shorter than header {}",
            wire_bytes,
            EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN
        );
    }
    if wire_bytes > request_capacity_wire_bytes {
        bail!(
            "persistent verbs-host ProtocolV2 request wire bytes {} exceeded capacity {}",
            wire_bytes,
            request_capacity_wire_bytes
        );
    }
    Ok(wire_bytes)
}

fn validate_round_trip_usize(name: &str, actual: usize, expected: usize) -> Result<()> {
    if actual != expected {
        bail!(
            "verbs-host ProtocolV2 round trip {name} {actual} did not match endpoint plan {expected}"
        );
    }
    Ok(())
}

fn valid_gid_hex(value: &str) -> bool {
    value.len() == 32 && value.as_bytes().iter().all(u8::is_ascii_hexdigit)
}

#[cfg(test)]
mod persistent_tests {
    use super::*;
    use crate::{ExpertProtocolV2RowDescriptor, ExpertV2Dtype, ExpertV2SourceKind};


    #[test]
    fn layer_free_sessions_refuse_old_persistent_control_versions() {
        for version in [serde_json::Value::Null, serde_json::json!(8)] {
            let error = decode_persistent_control::<serde_json::Value>(serde_json::json!({"wire_version": version}))
                .unwrap_err().to_string();
            assert!(error.contains("bootstrap version mismatch") && error.contains("rebuild coordinator and workers together"));
        }
        assert!(decode_persistent_control::<serde_json::Value>(serde_json::json!({"wire_version": 9})).is_ok());
    }

    #[test]
    fn rdma_device_map_selects_device_by_control_destination_ip() {
        let raw = "10.55.0.2=rocep1s0f0,10.55.0.252=roceP2p1s0f0";

        assert_eq!(
            parse_verbs_host_rdma_device_map(raw, "10.55.0.2".parse().unwrap()).unwrap(),
            Some("rocep1s0f0".to_owned())
        );
        assert_eq!(
            parse_verbs_host_rdma_device_map(raw, "10.55.0.252".parse().unwrap()).unwrap(),
            Some("roceP2p1s0f0".to_owned())
        );
        assert_eq!(
            parse_verbs_host_rdma_device_map(raw, "127.0.0.1".parse().unwrap()).unwrap(),
            None
        );
    }

    #[test]
    fn rdma_device_map_rejects_duplicate_local_ips() {
        let error = parse_verbs_host_rdma_device_map(
            "10.55.0.2=rail0,10.55.0.2=rail1",
            "10.55.0.2".parse().unwrap(),
        )
        .unwrap_err()
        .to_string();

        assert!(error.contains("duplicate local IP"));
    }

    #[test]
    fn persistent_control_plane_liveness_distinguishes_idle_and_closed_sockets() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();

        assert!(!verbs_host_control_plane_closed(&server).unwrap());
        client.shutdown(std::net::Shutdown::Both).unwrap();
        assert!(verbs_host_control_plane_closed(&server).unwrap());
    }

    #[test]
    fn deferred_control_connect_completes_local_prepare_before_tcp_syn() -> Result<()> {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        listener.set_nonblocking(true)?;
        let peer_addr = listener.local_addr()?;
        let (prep_started_tx, prep_started_rx) = mpsc::channel();
        let (release_prep_tx, release_prep_rx) = mpsc::channel();

        let client_join = thread::spawn(move || -> Result<()> {
            let (local, _stream, _reader, start) = open_verbs_control_after_local_prepare(
                peer_addr,
                &peer_addr.to_string(),
                Some(crate::fabric::route_source(peer_addr)?),
                Duration::from_secs(5),
                bootstrap_control_timeout(Duration::from_secs(5)),
                || {
                    prep_started_tx.send(()).unwrap();
                    release_prep_rx.recv().unwrap();
                    Ok(42usize)
                },
                |val| Ok(serde_json::json!({ "message": "protocol_v2_persistent_start", "token": val })),
            )?;
            assert_eq!(local, 42);
            assert_eq!(start["token"], 42);
            Ok(())
        });

        // Hold `prepare_local` longer than the server's tight 60 ms peek timeout:
        // no TCP connection may arrive while local RDMA ring registration is running.
        prep_started_rx.recv_timeout(Duration::from_secs(5))?;
        let hold_until = Instant::now() + Duration::from_millis(120);
        while Instant::now() < hold_until {
            match listener.accept() {
                Ok(_) => bail!("TCP control connection opened before local RDMA preparation completed"),
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(err) => return Err(err.into()),
            }
        }

        // Release `prepare_local`: TCP opens now and the JSON start frame arrives immediately.
        // The 120 ms hold above already proves no TCP SYN occurs before `prepare_local` returns;
        // use a generous peek timeout here so scheduling jitter on a loaded host cannot flake.
        release_prep_tx.send(()).unwrap();
        let accept_deadline = Instant::now() + Duration::from_secs(5);
        let server_stream = loop {
            match listener.accept() {
                Ok((stream, _)) => break stream,
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < accept_deadline => {
                    thread::sleep(Duration::from_millis(2));
                }
                Err(err) => return Err(err.into()),
            }
        };
        server_stream.set_nonblocking(false)?;
        assert!(
            !crate::remote_arena::peek_is_remote_arena_control_with_timeout(
                &server_stream,
                Duration::from_secs(5),
            )?
        );
        let mut server_reader = BufReader::new(server_stream);
        let received = read_control_value(&mut server_reader)?;
        assert_eq!(received["message"], "protocol_v2_persistent_start");
        assert_eq!(received["token"], 42);
        client_join.join().unwrap()?;
        Ok(())
    }

    #[test]
    fn deferred_control_connect_skips_tcp_when_local_prepare_fails() -> Result<()> {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        listener.set_nonblocking(true)?;
        let peer_addr = listener.local_addr()?;

        let err = open_verbs_control_after_local_prepare::<(), serde_json::Value, _, _>(
            peer_addr,
            &peer_addr.to_string(),
            None,
            Duration::from_secs(5),
            bootstrap_control_timeout(Duration::from_secs(5)),
            || bail!("injected local ring registration failure"),
            |_| unreachable!("start builder must not run when prepare_local fails"),
        )
        .unwrap_err();
        assert!(err.to_string().contains("injected local ring registration failure"));
        match listener.accept() {
            Err(io_err) if io_err.kind() == std::io::ErrorKind::WouldBlock => Ok(()),
            Ok(_) => bail!("TCP connect occurred even though local prepare failed"),
            Err(io_err) => Err(io_err.into()),
        }
    }

    #[test]
    fn deferred_control_connect_drops_local_resource_when_tcp_connect_fails() -> Result<()> {
        #[derive(Debug)]
        struct DropWitness(Arc<AtomicBool>);
        impl Drop for DropWitness {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let closed_addr = {
            let listener = TcpListener::bind(("127.0.0.1", 0))?;
            listener.local_addr()?
        };
        let dropped = Arc::new(AtomicBool::new(false));
        let dropped_for_prepare = Arc::clone(&dropped);

        let err = open_verbs_control_after_local_prepare(
            closed_addr,
            &closed_addr.to_string(),
            None,
            Duration::from_secs(2),
            bootstrap_control_timeout(Duration::from_secs(2)),
            move || Ok(DropWitness(dropped_for_prepare)),
            |_| Ok(serde_json::json!({ "message": "protocol_v2_persistent_start" })),
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("connecting verbs-host ProtocolV2 control plane"),
            "unexpected error: {err:#}"
        );
        assert!(
            dropped.load(Ordering::Acquire),
            "local RDMA endpoint resource must drop cleanly when deferred TCP connect fails"
        );
        Ok(())
    }

    #[test]
    fn resolve_control_peer_parses_without_opening_tcp() -> Result<()> {
        let closed_addr = {
            let listener = TcpListener::bind(("127.0.0.1", 0))?;
            listener.local_addr()?
        };
        let resolved = resolve_control_peer(&closed_addr.to_string())?;
        assert_eq!(resolved, closed_addr);
        assert_eq!(crate::fabric::route_source(resolved)?, closed_addr.ip());
        Ok(())
    }

    #[test]
    fn bootstrap_control_timeout_enforces_60s_floor_and_preserves_longer_timeouts() {
        assert_eq!(TcpTransportConfig::default().timeout, Duration::from_secs(5));
        assert_eq!(
            bootstrap_control_timeout(TcpTransportConfig::default().timeout),
            Duration::from_secs(60)
        );
        assert_eq!(
            bootstrap_control_timeout(Duration::from_secs(5)),
            Duration::from_secs(60)
        );
        assert_eq!(
            bootstrap_control_timeout(Duration::from_millis(100)),
            Duration::from_secs(60)
        );
        assert_eq!(
            bootstrap_control_timeout(Duration::from_secs(120)),
            Duration::from_secs(120)
        );
    }

    #[cfg(target_os = "linux")]
    fn bind_stalled_loopback_listener() -> Result<(socket2::Socket, TcpStream, SocketAddr)> {
        // Keep Linux's single listen(0) accept slot full so the next TCP connect stalls
        // and exercises `connect_timeout` without touching any external network.
        let socket = socket2::Socket::new(socket2::Domain::IPV4, socket2::Type::STREAM, None)?;
        socket.bind(&"127.0.0.1:0".parse::<SocketAddr>()?.into())?;
        socket.listen(0)?;
        let addr = socket
            .local_addr()?
            .as_socket()
            .context("stalled loopback listener address")?;
        let queued = TcpStream::connect_timeout(&addr, Duration::from_secs(1))?;
        Ok((socket, queued, addr))
    }

    fn assert_fast_tcp_connect_timeout(started: Instant, error: &anyhow::Error) {
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "TCP connect waited {:?}; expected fast connect timeout instead of 60s bootstrap floor: {error:#}",
            started.elapsed()
        );
        assert!(
            error
                .chain()
                .filter_map(|cause| cause.downcast_ref::<std::io::Error>())
                .any(|io_err| io_err.kind() == std::io::ErrorKind::TimedOut),
            "expected TimedOut in TCP connect error chain, got: {error:#}"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn open_verbs_control_separates_tcp_connect_timeout_from_bootstrap_ready_floor() -> Result<()> {
        // 1. Stalled TCP connect must obey `connect_timeout` (150 ms) rather than the 60 s control floor.
        let (_stalled_sock, _queued, stalled_addr) = bind_stalled_loopback_listener()?;
        let connect_timeout = Duration::from_millis(150);
        let control_timeout = bootstrap_control_timeout(connect_timeout);
        assert_eq!(control_timeout, Duration::from_secs(60));
        let started = Instant::now();
        let err = open_verbs_control_after_local_prepare(
            stalled_addr,
            &stalled_addr.to_string(),
            None,
            connect_timeout,
            control_timeout,
            || Ok(()),
            |_| Ok(serde_json::json!({ "message": "protocol_v2_persistent_start" })),
        )
        .unwrap_err();
        assert_fast_tcp_connect_timeout(started, &err);

        // 2. Once TCP connects, read/write timeouts must keep the 60 s floor (surviving a 150 ms Ready delay > 50 ms connect timeout).
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let peer_addr = listener.local_addr()?;
        let server_join = thread::spawn(move || -> Result<()> {
            let (mut server, _) = listener.accept()?;
            configure_control_stream(&server, Duration::from_secs(5))?;
            let mut reader = BufReader::new(server.try_clone()?);
            let start = read_control_value(&mut reader)?;
            assert_eq!(start["message"], "protocol_v2_persistent_start");
            thread::sleep(Duration::from_millis(150));
            write_control(&mut server, &serde_json::json!({ "message": "protocol_v2_persistent_ready" }))?;
            Ok(())
        });
        let short_connect = Duration::from_millis(50);
        let ((), stream, mut reader, _) = open_verbs_control_after_local_prepare(
            peer_addr,
            &peer_addr.to_string(),
            None,
            short_connect,
            bootstrap_control_timeout(short_connect),
            || Ok(()),
            |_| Ok(serde_json::json!({ "message": "protocol_v2_persistent_start" })),
        )?;
        assert_eq!(stream.read_timeout()?, Some(Duration::from_secs(60)));
        assert_eq!(stream.write_timeout()?, Some(Duration::from_secs(60)));
        let ready = read_control_value(&mut reader)?;
        assert_eq!(ready["message"], "protocol_v2_persistent_ready");
        drop(reader);
        drop(stream);
        server_join.join().unwrap()?;

        // 3. Explicit longer timeout (120 s) must be preserved for post-connect I/O too.
        let listener_long = TcpListener::bind(("127.0.0.1", 0))?;
        let long_addr = listener_long.local_addr()?;
        let long_join = thread::spawn(move || -> Result<()> {
            let (server, _) = listener_long.accept()?;
            configure_control_stream(&server, Duration::from_secs(5))?;
            let mut reader = BufReader::new(server);
            let _ = read_control_value(&mut reader)?;
            Ok(())
        });
        let long_timeout = Duration::from_secs(120);
        let ((), long_stream, _, _) = open_verbs_control_after_local_prepare(
            long_addr,
            &long_addr.to_string(),
            None,
            long_timeout,
            bootstrap_control_timeout(long_timeout),
            || Ok(()),
            |_| Ok(serde_json::json!({ "message": "protocol_v2_persistent_start" })),
        )?;
        assert_eq!(long_stream.read_timeout()?, Some(Duration::from_secs(120)));
        assert_eq!(long_stream.write_timeout()?, Some(Duration::from_secs(120)));
        drop(long_stream);
        long_join.join().unwrap()?;
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn bootstrap_paths_use_config_timeout_for_tcp_connect_and_60s_floor_for_ready() -> Result<()> {
        const CHILD: &str = "CUTEAFD_BOOTSTRAP_TIMEOUT_SPLIT_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args([
                    "--exact",
                    "verbs::persistent_tests::bootstrap_paths_use_config_timeout_for_tcp_connect_and_60s_floor_for_ready",
                    "--nocapture",
                ])
                .env("CUTEAFD_RDMA_BOND_BALANCE", "off")
                .env(CHILD, "1")
                .output()?;
            let stdout = String::from_utf8_lossy(&output.stdout);
            anyhow::ensure!(
                output.status.success() && stdout.contains("1 passed"),
                "child test failed ({}):\nstdout:\n{}\nstderr:\n{}",
                output.status,
                stdout,
                String::from_utf8_lossy(&output.stderr)
            );
            return Ok(());
        }

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = Arc::new(fixture.load()?);
        fixture.configure_qp_faults(&library, 0, 0)?;
        set_verbs_host_native_library_path(fixture.module_path().to_path_buf())?;
        crate::fabric::install_loopback_fixture_port("fixture", std::net::Ipv4Addr::LOCALHOST);

        let fast_config = TcpTransportConfig {
            timeout: Duration::from_millis(150),
            max_frame_bytes: 64 << 20,
            timing: false,
        };
        let shape = crate::SparkSessionShape::new(64, 6144, 8, ExpertV2Dtype::Bf16)?;

        // 1. VerbsHostProtocolV2PersistentClientSession::connect_local must fail fast on TCP connect timeout.
        let (_s1, _q1, stalled_addr1) = bind_stalled_loopback_listener()?;
        crate::worker_selection::seal_test_single_endpoint(stalled_addr1)?;
        let terminal_owner = Arc::new(AtomicBool::new(false));
        let started = Instant::now();
        let err = match VerbsHostProtocolV2PersistentClientSession::connect_local(
            stalled_addr1,
            &fast_config,
            &shape,
            0,
            None,
            None,
            Some(Arc::clone(&terminal_owner)),
            0,
            Some(64),
            Some(0),
        ) {
            Ok(_) => bail!("connect_local against stalled socket unexpectedly succeeded"),
            Err(err) => err,
        };
        assert_fast_tcp_connect_timeout(started, &err);
        assert!(
            !terminal_owner.load(Ordering::Acquire),
            "clean teardown on connect timeout must not mark terminal_owner failed"
        );
        let reacquired = crate::worker_selection::reserve_peer_endpoint(
            stalled_addr1,
            &shape,
            Some(64),
            Some(0),
        )?
        .context("expected sealed endpoint 0 credit to be returned after connect timeout")?;
        assert_eq!(reacquired.index(), 0);
        drop(reacquired);

        // 2. verbs_host_protocol_v2_roundtrip_blocking must fail fast on TCP connect timeout.
        let (_s2, _q2, stalled_addr2) = bind_stalled_loopback_listener()?;
        let started = Instant::now();
        let err = verbs_host_protocol_v2_roundtrip_blocking(
            stalled_addr2,
            persistent_chunk_request(1),
            fast_config.clone(),
        )
        .unwrap_err();
        assert_fast_tcp_connect_timeout(started, &err);

        // 3. VerbsHostMappedRdmaRing::connect must fail fast on TCP connect timeout.
        let (_s3, _q3, stalled_addr3) = bind_stalled_loopback_listener()?;
        let started = Instant::now();
        let err = match VerbsHostMappedRdmaRing::connect(
            &stalled_addr3.to_string(),
            &fast_config,
            VerbsHostMappedRdmaRingConfig::new(8192, 2)?,
        ) {
            Ok(_) => bail!("mapped ring connect against stalled socket unexpectedly succeeded"),
            Err(err) => err,
        };
        assert_fast_tcp_connect_timeout(started, &err);

        // 4. connect_local must still enforce the 60 s floor when waiting for Ready after TCP connects.
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let delayed_addr = listener.local_addr()?;
        crate::worker_selection::seal_test_single_endpoint(delayed_addr)?;
        let server_join = thread::spawn(move || -> Result<()> {
            let (mut server, _) = listener.accept()?;
            configure_control_stream(&server, Duration::from_secs(5))?;
            let mut reader = BufReader::new(server.try_clone()?);
            let start = read_control_value(&mut reader)?;
            assert_eq!(start["message"], "protocol_v2_persistent_start");
            let start: VerbsHostProtocolV2PersistentStart = decode_persistent_control(start)?;
            assert!(start.ring_admission(delayed_addr, false).is_none());
            let (index, admission) = start.ring_admission(delayed_addr, true)
                .context("automatic reservation missing from timed handshake")?;
            assert_eq!(index, 0);
            assert_eq!(admission["rank"], 0);
            thread::sleep(Duration::from_millis(300));
            write_control(
                &mut server,
                &serde_json::json!({
                    "message": "protocol_v2_bootstrap_error",
                    "error": "delayed ready floor verified"
                }),
            )?;
            Ok(())
        });
        let err = match VerbsHostProtocolV2PersistentClientSession::connect_local(
            delayed_addr,
            &fast_config,
            &shape,
            0,
            None,
            None,
            None,
            0,
            Some(64),
            None, // automatically reserve the sealed endpoint
        ) {
            Ok(_) => bail!("connect_local unexpectedly succeeded after bootstrap error frame"),
            Err(err) => err,
        };
        let err_msg = format!("{err:#}");
        assert!(
            err_msg.contains("waiting for protocol_v2_persistent_ready")
                && err_msg.contains("delayed ready floor verified"),
            "expected Ready wait to survive 300 ms (> 150 ms connect timeout) under 60 s floor, got: {err_msg}"
        );
        server_join.join().unwrap()?;
        Ok(())
    }

    #[test]
    fn deferred_control_connect_fails_closed_when_route_local_ip_changes() -> Result<()> {
        #[derive(Debug)]
        struct DropWitness(Arc<AtomicBool>);
        impl Drop for DropWitness {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let peer_addr = listener.local_addr()?;
        let dropped = Arc::new(AtomicBool::new(false));
        let dropped_for_prepare = Arc::clone(&dropped);
        let stale_route: IpAddr = "192.0.2.1".parse().unwrap();

        let accept_join = thread::spawn(move || -> Result<usize> {
            let (mut server, _) = listener.accept()?;
            server.set_read_timeout(Some(Duration::from_secs(5)))?;
            let mut bytes = Vec::new();
            std::io::Read::read_to_end(&mut server, &mut bytes)?;
            Ok(bytes.len())
        });

        let err = open_verbs_control_after_local_prepare(
            peer_addr,
            &peer_addr.to_string(),
            Some(stale_route),
            Duration::from_secs(5),
            bootstrap_control_timeout(Duration::from_secs(5)),
            move || Ok(DropWitness(dropped_for_prepare)),
            |_| Ok(serde_json::json!({ "message": "protocol_v2_persistent_start" })),
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("bound local IP 127.0.0.1")
                && err.to_string().contains("192.0.2.1"),
            "unexpected error: {err:#}"
        );
        assert!(
            dropped.load(Ordering::Acquire),
            "local RDMA endpoint must drop cleanly on route mismatch"
        );
        assert_eq!(
            accept_join.join().unwrap()?,
            0,
            "start frame must not be transmitted when TCP local IP disagrees with RDMA route"
        );
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn connect_local_against_closed_port_quiesces_destroys_and_returns_endpoint_credit() -> Result<()> {
        const CHILD: &str = "CUTEAFD_CONNECT_LOCAL_CLOSED_PORT_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args([
                    "--exact",
                    "verbs::persistent_tests::connect_local_against_closed_port_quiesces_destroys_and_returns_endpoint_credit",
                    "--nocapture",
                ])
                .env("CUTEAFD_RDMA_BOND_BALANCE", "off")
                .env(CHILD, "1")
                .output()?;
            anyhow::ensure!(
                output.status.success(),
                "child test failed ({}):\nstdout:\n{}\nstderr:\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return Ok(());
        }

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = Arc::new(fixture.load()?);
        fixture.configure_qp_faults(&library, 0, 0)?;
        set_verbs_host_native_library_path(fixture.module_path().to_path_buf())?;
        crate::fabric::install_loopback_fixture_port("fixture", std::net::Ipv4Addr::LOCALHOST);

        let closed_addr = {
            let listener = TcpListener::bind(("127.0.0.1", 0))?;
            listener.local_addr()?
        };
        crate::worker_selection::seal_test_single_endpoint(closed_addr)?;
        let shape = crate::SparkSessionShape::new(64, 6144, 8, ExpertV2Dtype::Bf16)?;
        let terminal_owner = Arc::new(AtomicBool::new(false));
        let config = TcpTransportConfig {
            max_frame_bytes: 64 << 20,
            ..Default::default()
        };

        let err = match VerbsHostProtocolV2PersistentClientSession::connect_local(
            closed_addr,
            &config,
            &shape,
            0,
            None,
            None,
            Some(Arc::clone(&terminal_owner)),
            0,
            Some(64),
            Some(0),
        ) {
            Ok(_) => bail!("connect_local against closed port unexpectedly succeeded"),
            Err(err) => err,
        };
        assert!(
            err.to_string()
                .contains("connecting verbs-host ProtocolV2 control plane"),
            "unexpected connect_local error: {err:#}"
        );
        assert!(
            !terminal_owner.load(Ordering::Acquire),
            "clean teardown on connect failure must not mark terminal_owner failed"
        );
        let events = fixture.events()?;
        assert!(
            events.ends_with("QX"),
            "expected QP quiesce ('Q') followed by endpoint destroy/deregister ('X'), got {events:?}"
        );

        // Endpoint credit 0 must have been returned after teardown and be re-acquirable.
        let reacquired = crate::worker_selection::reserve_peer_endpoint(
            closed_addr,
            &shape,
            Some(64),
            Some(0),
        )?
        .context("expected sealed endpoint 0 credit to be returned after failed connect_local")?;
        assert_eq!(reacquired.index(), 0);
        drop(reacquired);
        Ok(())
    }

    #[test]
    fn persistent_endpoint_capacity_accepts_fixed_registered_arena() {
        let endpoint = persistent_endpoint_descriptor("client", 64 * 1024 * 1024);

        validate_persistent_endpoint_capacity(
            &endpoint,
            "client",
            64 * 1024 * 1024,
            64 * 1024 * 1024,
            64 * 1024 * 1024,
            64 * 1024 * 1024,
            8,
        )
        .unwrap();
    }

    #[test]
    fn persistent_endpoint_capacity_rejects_frame_larger_than_registered_span() {
        let mut endpoint = persistent_endpoint_descriptor("server", 64 * 1024 * 1024);
        endpoint.send_registered_span_bytes = 1024;

        let err = validate_persistent_endpoint_capacity(
            &endpoint,
            "server",
            64 * 1024 * 1024,
            64 * 1024 * 1024,
            1024,
            64 * 1024 * 1024,
            8,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("send frame capacity exceeds registered span"));
    }

    #[test]
    fn persistent_ring_reuses_the_old_arena_as_eight_slots() {
        let ring = VerbsHostRdmaRing::new(8 * 1024 * 1024, 4096, 8).unwrap();

        assert_eq!(ring.slot_stride_bytes, 8 * 1024 * 1024);
        assert_eq!(ring.registered_span_bytes, 64 * 1024 * 1024);
        assert_eq!(ring.slot_offset(0), 0);
        assert_eq!(ring.slot_offset(7), 56 * 1024 * 1024);
        assert_eq!(ring.slot_offset(8), 0);
    }

    #[test]
    fn mapped_ring_allows_benchmark_depth_thirty_two_only() {
        let config = VerbsHostMappedRdmaRingConfig::new(8192, 32).unwrap();
        assert_eq!(config.layout().unwrap().depth, 32);

        let err = VerbsHostMappedRdmaRingConfig::new(8192, 33)
            .unwrap_err()
            .to_string();
        assert!(err.contains("1..=32"));

        let err = VerbsHostRdmaRing::new(8192, 4096, 9)
            .unwrap_err()
            .to_string();
        assert!(err.contains("1..=8"));
    }

    #[test]
    fn persistent_ring_rejects_wire_stride_mismatch() {
        let err = VerbsHostRdmaRing::from_wire(8192, 12_288, 8, 98_304)
            .unwrap_err()
            .to_string();

        assert!(err.contains("slot stride"));
    }

    #[test]
    fn persistent_retryable_error_detects_closed_control_plane() {
        let err = anyhow::anyhow!("verbs-host ProtocolV2 control plane closed")
            .context("reading persistent verbs-host control message");

        assert!(is_verbs_host_protocol_v2_persistent_retryable_error(&err));
    }

    #[test]
    fn persistent_retryable_error_detects_connection_loss() {
        let err = anyhow::Error::new(std::io::Error::new(
            std::io::ErrorKind::BrokenPipe,
            "socket closed",
        ))
        .context("writing persistent verbs-host control message");

        assert!(is_verbs_host_protocol_v2_persistent_retryable_error(&err));
    }

    #[test]
    fn persistent_retryable_error_detects_stale_response_request_id() {
        let err = anyhow::anyhow!("ProtocolV2 response request_id 41 did not match request_id 42")
            .context("validating persistent verbs-host response");

        assert!(is_verbs_host_protocol_v2_persistent_retryable_error(&err));
    }

    #[test]
    fn persistent_retryable_error_detects_rdma_completion_failure() {
        let err = anyhow::anyhow!(
            "cuteafd_rdma_rc_endpoint_poll returned status 7: RDMA RC endpoint completion returned non-success status"
        )
        .context("finishing scheduler sparse routed ProtocolV2 TCP BF16 payload batch");

        assert!(is_verbs_host_protocol_v2_persistent_retryable_error(&err));
    }

    #[test]
    fn an_idle_wait_keeps_its_window_and_an_active_poll_its_floor() {
        // The Spark worker's idle wait: 100 ms is 100 ms, not the active floor.
        assert_eq!(idle_wait_timeout_ms(Duration::from_millis(100)), 100);
        assert_eq!(idle_wait_timeout_ms(Duration::from_millis(10)), 10);
        assert_eq!(idle_wait_timeout_ms(Duration::from_secs(45)), 45_000);
        // Whole milliseconds, never longer than asked; the native floor is 1 ms.
        assert_eq!(idle_wait_timeout_ms(Duration::from_micros(100_999)), 100);
        assert_eq!(idle_wait_timeout_ms(Duration::from_micros(999)), 1);
        assert_eq!(idle_wait_timeout_ms(Duration::ZERO), 1);
        assert_eq!(idle_wait_timeout_ms(Duration::from_millis(u64::from(u32::MAX))), u32::MAX);
        assert_eq!(idle_wait_timeout_ms(Duration::from_millis(u64::from(u32::MAX) + 1)), u32::MAX);
        assert_eq!(idle_wait_timeout_ms(Duration::MAX), u32::MAX);
        // An exchange in flight still waits at least 30 s, whatever its caller's timeout.
        assert_eq!(active_poll_timeout_ms(Duration::ZERO), 30_000);
        assert_eq!(active_poll_timeout_ms(Duration::from_millis(100)), 30_000);
        assert_eq!(active_poll_timeout_ms(Duration::from_secs(1)), 30_000);
        assert_eq!(active_poll_timeout_ms(Duration::from_secs(30)), 30_000);
        assert_eq!(active_poll_timeout_ms(default_control_timeout()), 60_000);
        assert_eq!(active_poll_timeout_ms(Duration::from_secs(120)), 120_000);
        assert_eq!(active_poll_timeout_ms(Duration::MAX), u32::MAX);
    }

    #[test]
    fn a_window_without_a_completion_is_a_poll_timeout_and_not_a_completion_failure() {
        // The native wording, as the FFI reports it, for an idle window that ended.
        let quiet = anyhow::anyhow!(
            "cuteafd_rdma_rc_endpoint_poll_with_timeout returned status 7: RDMA RC endpoint timed out waiting for completions send=0/0 recv=0/1 poll_iterations=4096"
        )
        .context("polling an idle connection");
        assert!(is_verbs_host_rdma_poll_timeout(&quiet));
        // A failed completion in the same call must still remove the peer.
        let failed = anyhow::anyhow!(
            "cuteafd_rdma_rc_endpoint_poll_with_timeout returned status 7: RDMA RC endpoint recv completion returned non-success status status=12 (transport retry counter exceeded) opcode=128 wr_id=1 vendor_err=129"
        );
        assert!(!is_verbs_host_rdma_poll_timeout(&failed));
    }

    #[test]
    fn persistent_retryable_error_rejects_capacity_error() {
        let err = anyhow::anyhow!(
            "persistent verbs-host ProtocolV2 request frame length 1025 exceeds endpoint request capacity 1024"
        );

        assert!(!is_verbs_host_protocol_v2_persistent_retryable_error(&err));
    }

    #[test]
    fn persistent_request_wire_bytes_reads_protocol_v2_header() {
        let mut header = vec![0_u8; EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN];
        header[76..84].copy_from_slice(&(4096_u64).to_le_bytes());

        let wire_bytes =
            persistent_protocol_v2_request_wire_bytes_from_header(&header, 8192).unwrap();

        assert_eq!(wire_bytes, 4096);
    }

    #[test]
    fn persistent_request_wire_bytes_rejects_capacity_overrun() {
        let mut header = vec![0_u8; EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN];
        header[76..84].copy_from_slice(&(8193_u64).to_le_bytes());

        let err = persistent_protocol_v2_request_wire_bytes_from_header(&header, 8192)
            .unwrap_err()
            .to_string();

        assert!(err.contains("exceeded capacity"));
    }

    #[test]
    fn persistent_request_wire_bytes_rejects_short_frame() {
        let mut header = vec![0_u8; EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN];
        header[76..84]
            .copy_from_slice(&((EXPERT_PROTOCOL_V2_REQUEST_HEADER_LEN - 1) as u64).to_le_bytes());

        let err = persistent_protocol_v2_request_wire_bytes_from_header(&header, 8192)
            .unwrap_err()
            .to_string();

        assert!(err.contains("shorter than header"));
    }

    #[test]
    fn persistent_response_chunk_assembler_restores_request_row_order() {
        let request = persistent_chunk_request(3);
        let first = persistent_response_chunk(&request, vec![2], vec![9, 10, 11, 12], true);
        let final_chunk =
            persistent_response_chunk(&request, vec![0, 1], vec![1, 2, 3, 4, 5, 6, 7, 8], false);
        let first_frame = first.encode().unwrap();
        let final_frame = final_chunk.encode().unwrap();
        let mut assembler = ProtocolV2ResponseChunkAssembler::new(&request);

        assembler
            .accept(
                &request,
                &ExpertProtocolV2ResponseView::parse(&first_frame).unwrap(),
            )
            .unwrap();
        assembler
            .accept(
                &request,
                &ExpertProtocolV2ResponseView::parse(&final_frame).unwrap(),
            )
            .unwrap();
        let response = assembler.finish().unwrap();

        assert!(!response.row_indexed());
        assert_eq!(response.header.row_count, 3);
        assert_eq!(response.header.executor_id, 77);
        assert_eq!(
            response.partial_output_payload,
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        );
    }

    #[test]
    fn capacity_rejection_precedes_host_and_gpu_row_coverage_checks() {
        let request = persistent_chunk_request(128);
        let response = crate::ExpertProtocolV2ResponseRef::row_capacity_error(&request.header, 80, 99).unwrap();
        let mut frame = ExpertProtocolV2FrameBuffer::default();
        let encoded = frame.encode_borrowed_response_prefix(&response).unwrap();
        let view = ExpertProtocolV2ResponseView::parse(encoded).unwrap();
        let expected = "expert worker rejected 128 rows: capacity 80";
        for validate_only in [false, true] {
            let mut assembler = if validate_only { ProtocolV2ResponseChunkAssembler::validation_only(&request) }
                else { ProtocolV2ResponseChunkAssembler::new(&request) };
            assert_eq!(assembler.accept(&request, &view).unwrap_err().to_string(), expected);
        }
        let landed = ExpertProtocolV2ResponseView::parse_landed_header(encoded).unwrap();
        let mut assembler = ProtocolV2ResponseChunkAssembler::validation_only(&request);
        assert_eq!(assembler.accept_landed(&request, &landed).unwrap_err().to_string(), expected);
        let mut stale = response.header;
        stale.request_id += 1;
        assert!(validate_response_matches_request(&stale, &request).unwrap_err().to_string().contains("request_id"));
    }

    #[test]
    fn persistent_response_chunk_assembler_rejects_duplicate_rows() {
        let request = persistent_chunk_request(2);
        let first = persistent_response_chunk(&request, vec![0], vec![1, 2, 3, 4], true);
        let duplicate = persistent_response_chunk(&request, vec![0], vec![5, 6, 7, 8], false);
        let first_frame = first.encode().unwrap();
        let duplicate_frame = duplicate.encode().unwrap();
        let mut assembler = ProtocolV2ResponseChunkAssembler::new(&request);

        assembler
            .accept(
                &request,
                &ExpertProtocolV2ResponseView::parse(&first_frame).unwrap(),
            )
            .unwrap();
        let error = assembler
            .accept(
                &request,
                &ExpertProtocolV2ResponseView::parse(&duplicate_frame).unwrap(),
            )
            .unwrap_err()
            .to_string();

        assert!(error.contains("emitted twice"));
    }

    #[test]
    fn persistent_response_chunk_assembler_rejects_incomplete_final_chunk() {
        let request = persistent_chunk_request(2);
        let final_chunk = persistent_response_chunk(&request, vec![1], vec![5, 6, 7, 8], false);
        let final_frame = final_chunk.encode().unwrap();
        let mut assembler = ProtocolV2ResponseChunkAssembler::new(&request);

        let error = assembler
            .accept(
                &request,
                &ExpertProtocolV2ResponseView::parse(&final_frame).unwrap(),
            )
            .unwrap_err()
            .to_string();

        assert!(error.contains("completed 1 of 2"));
    }

    #[test]
    fn row_sharded_response_validation_accepts_an_indexed_partition() {
        let request = persistent_chunk_request(10).with_spark_row_sharded_reduction();
        let partition = persistent_response_chunk(
            &request,
            vec![3, 4, 5],
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            false,
        );
        let frame = partition.encode().unwrap();
        let mut assembler = ProtocolV2ResponseChunkAssembler::validation_only(&request);

        assembler
            .accept(
                &request,
                &ExpertProtocolV2ResponseView::parse(&frame).unwrap(),
            )
            .unwrap();
        assert_eq!(assembler.finish_validation().unwrap().row_count, 3);
    }

    #[test]
    fn persistent_response_chunk_validation_does_not_assemble_payload() {
        let request = persistent_chunk_request(2);
        let first = persistent_response_chunk(&request, vec![1], vec![5, 6, 7, 8], true);
        let final_chunk = persistent_response_chunk(&request, vec![0], vec![1, 2, 3, 4], false);
        let first_frame = first.encode().unwrap();
        let final_frame = final_chunk.encode().unwrap();
        let mut assembler = ProtocolV2ResponseChunkAssembler::validation_only(&request);

        assembler
            .accept(
                &request,
                &ExpertProtocolV2ResponseView::parse(&first_frame).unwrap(),
            )
            .unwrap();
        assembler
            .accept(
                &request,
                &ExpertProtocolV2ResponseView::parse(&final_frame).unwrap(),
            )
            .unwrap();
        let header = assembler.finish_validation().unwrap();

        assert_eq!(header.row_count, 1);
        assert_eq!(header.executor_id, 77);
    }

    #[test]
    fn streamed_ingress_plan_accepts_zero_row_acknowledgement() {
        let base = persistent_chunk_request(3);
        let request = ExpertProtocolV2Request::new_stream_plan_with_hidden_stride(
            base.header.request_id,
            base.header.placement_version,
            base.header.layer_id,
            base.header.hidden_dim,
            base.header.hidden_dtype,
            base.header.hidden_row_stride_bytes,
            base.rows,
            base.routes,
            vec![1],
        )
        .unwrap();
        let acknowledgement = ExpertProtocolV2Response::new_with_output_stride(
            request.header.request_id,
            request.header.placement_version,
            request.header.layer_id,
            0,
            request.header.hidden_dim,
            ExpertV2Dtype::Bf16,
            4,
            ExpertProtocolV2Status::Ok,
            Vec::new(),
        )
        .unwrap()
        .with_executor_id(77);
        let frame = acknowledgement.encode().unwrap();
        let mut assembler = ProtocolV2ResponseChunkAssembler::validation_only(&request);

        assembler
            .accept(
                &request,
                &ExpertProtocolV2ResponseView::parse(&frame).unwrap(),
            )
            .unwrap();
        assert_eq!(assembler.finish_validation().unwrap().row_count, 0);
    }

    #[test]
    fn regular_spark_reduction_accepts_follower_acknowledgement_for_streaming_dispatch() {
        let request = persistent_chunk_request(1).with_spark_reduction();
        let acknowledgement = ExpertProtocolV2Response::new_with_output_stride(
            request.header.request_id,
            request.header.placement_version,
            request.header.layer_id,
            0,
            request.header.hidden_dim,
            ExpertV2Dtype::Bf16,
            4,
            ExpertProtocolV2Status::Ok,
            Vec::new(),
        )
        .unwrap()
        .with_executor_id(77);
        let frame = acknowledgement.encode().unwrap();
        let mut assembler = ProtocolV2ResponseChunkAssembler::validation_only(&request);

        assembler
            .accept(
                &request,
                &ExpertProtocolV2ResponseView::parse(&frame).unwrap(),
            )
            .unwrap();
        assert_eq!(assembler.finish_validation().unwrap().row_count, 0);
    }

    #[test]
    fn streamed_ingress_data_accepts_completed_logical_rows_outside_chunk() {
        let request = ExpertProtocolV2Request::new_stream_data(
            42,
            7,
            13,
            2,
            ExpertV2Dtype::Bf16,
            4,
            4,
            2,
            vec![0; 8],
            true,
        )
        .unwrap();
        let response = persistent_response_chunk(&request, vec![9], vec![1, 2, 3, 4], false);
        let frame = response.encode().unwrap();
        let mut assembler = ProtocolV2ResponseChunkAssembler::validation_only(&request);

        assembler
            .accept(
                &request,
                &ExpertProtocolV2ResponseView::parse(&frame).unwrap(),
            )
            .unwrap();
        assert_eq!(assembler.finish_validation().unwrap().row_count, 1);
    }

    /// A partial reply is bounded by its own region plan (never the compact
    /// plane, never row-indexed), with or without the debug header.
    #[test]
    fn expected_partial_response_is_the_request_plan() -> Result<()> {
        use crate::{ExpertProtocolV2RouteEntry, PartialReplyPlan, PartialWire};
        let (rows, topk, width) = (5usize, 8usize, 4096usize);
        let descriptors: Vec<ExpertProtocolV2RowDescriptor> = (0..rows).map(|row| ExpertProtocolV2RowDescriptor { row_id: row as u64,
            source_kind: ExpertV2SourceKind::Prefill, source_request_id: 1, token_position: row as u64,
            route_offset: (row * topk) as u32, route_count: topk as u32 }).collect();
        let routes: Vec<ExpertProtocolV2RouteEntry> = (0..rows * topk).map(|i| ExpertProtocolV2RouteEntry { row_index: (i / topk) as u32,
            expert_id: i as u32 % 256, gate_weight: 0.125 }).collect();
        for (wide, regions) in [(PartialWire::Nvfp4, vec![0, 0, 1, 1, 1]), (PartialWire::Fp8, vec![1; 5]),
            (PartialWire::Nvfp4, vec![0; 5])] {
            let plan = PartialReplyPlan { wide, regions };
            let request = ExpertProtocolV2Request::new_bytes(3, 17, 1, width as u32, ExpertV2Dtype::Fp8E4m3Ue8m0K32,
                descriptors.clone(), routes.clone(), bytes::Bytes::from(vec![0; rows * (width + width / 32)]))?
                .with_partial_replies(plan.clone())?;
            let payload = plan.payload(topk, width)?.3;
            assert_eq!(verbs_host_expected_response_wire_bytes(&request)?, EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN + payload);
            assert_eq!(verbs_host_expected_response_wire_bytes(&request.clone().with_debug_checksum())?,
                EXPERT_PROTOCOL_V2_RESPONSE_DEBUG_HEADER_LEN + payload);
        }
        Ok(())
    }

    #[test]
    fn expected_response_wire_bytes_cover_row_indexed_device_output() {
        let request = persistent_chunk_request(3);
        for request in [request.clone(), request.with_debug_checksum()] {
            let row_indices = (0..request.header.row_count).collect::<Vec<_>>();
            let expected = verbs_host_expected_response_for_request(&request)
                .unwrap()
                .with_row_indices(row_indices, false)
                .unwrap();
            assert_eq!(
                verbs_host_expected_response_wire_bytes(&request).unwrap(),
                expected.wire_stats().wire_bytes
            );
        }
    }

    #[test]
    fn expected_native_response_wire_bytes_cover_bf16_at_each_capacity() -> Result<()> {
        let geometry = cuteafd_core::ExpertGeometry::GLM5;
        for capacity in [1, 64, 4096] {
            let mut request = persistent_chunk_request(1);
            // Only the header is used by this size calculation; no large allocation.
            request.header.row_count = capacity;
            request.header.hidden_dim = geometry.hidden;
            request.header.hidden_dtype = ExpertV2Dtype::Fp8E4m3Ue8m0K32;
            request.header.hidden_row_stride_bytes = geometry.hidden + geometry.hidden / 32;
            request.header.flags = crate::expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
            let endpoint = cuteafd_core::SparkEndpoint { ring_depth: None, capacity,
                ingress: cuteafd_core::SparkIngress::Fp8K32, partial_reply_bytes: None };
            let (_, response) = endpoint.wire_bytes(geometry).unwrap();
            for debug in [false, true] {
                if debug { request.header.flags |= crate::EXPERT_PROTOCOL_V2_FLAG_DEBUG_CHECKSUM; }
                let expected = response + if debug { 32 } else { 0 };
                assert_eq!(verbs_host_expected_response_wire_bytes(&request)?, expected);
                let budget = crate::expert::native_frame_budget(geometry, capacity)?;
                assert!(expected <= budget);
                let (_, ring) = persistent_ring_geometry(budget, 128, expected, 8 << 20, 4096, 8)?;
                assert!(ring.slot_capacity_bytes >= expected);
                assert!(persistent_ring_geometry(expected - 1, 128, expected, 8 << 20, 4096, 8).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn mapped_request_device_payload_preserves_hidden_offset() {
        let frame = persistent_chunk_request(3).encode().unwrap();
        let request = ExpertProtocolV2RequestView::parse(&frame).unwrap();
        let hidden_offset = request.hidden_payload().as_ptr() as usize - frame.as_ptr() as usize;
        let device_base = 0x10_0000_usize;

        let payload = protocol_v2_request_device_payload(
            &frame,
            &request,
            CuteafdDeviceBuffer {
                ptr: device_base as *mut std::ffi::c_void,
                bytes: frame.len(),
                device_id: 3,
                flags: CUTEAFD_DEVICE_BUFFER_FLAG_MAPPED_HOST,
            },
            None,
            7,
        )
        .unwrap();

        assert_eq!(
            payload.hidden_payload.ptr as usize,
            device_base + hidden_offset
        );
        assert_eq!(payload.hidden_payload.bytes, request.hidden_payload().len());
        assert_eq!(payload.hidden_payload.device_id, 3);
        assert!(payload.response_slot.is_none());
        assert_eq!(payload.execution_lane, 7);
        assert_eq!(
            payload.hidden_payload.flags,
            CUTEAFD_DEVICE_BUFFER_FLAG_MAPPED_HOST
        );
    }

    #[test]
    fn mapped_request_device_payload_preserves_hidden_and_refuses_short_frames() {
        let mut owned = persistent_chunk_request(3);
        owned.routes = (0..3).map(|row| crate::ExpertProtocolV2RouteEntry {
            row_index: row, expert_id: row + 7, gate_weight: 0.125 * (row + 1) as f32,
        }).collect();
        for (row, descriptor) in owned.rows.iter_mut().enumerate() {
            descriptor.route_offset = row as u32;
            descriptor.route_count = 1;
        }
        owned.header.route_count = 3;
        owned.header.route_bytes = 36;
        let frame = owned.encode().unwrap();
        let request = ExpertProtocolV2RequestView::parse(&frame).unwrap();
        let offset = request.route_bytes().as_ptr() as usize - frame.as_ptr() as usize;
        let buffer = CuteafdDeviceBuffer {
            ptr: 0x100000_usize as *mut std::ffi::c_void, bytes: frame.len(), device_id: 2,
            flags: CUTEAFD_DEVICE_BUFFER_FLAG_MAPPED_HOST,
        };
        let mapped = protocol_v2_request_device_payload(&frame, &request, buffer, None, 0).unwrap();
        let hidden_offset = request.hidden_payload().as_ptr() as usize - frame.as_ptr() as usize;
        assert_eq!(mapped.hidden_payload.ptr as usize, 0x100000 + hidden_offset);
        assert_eq!(mapped.hidden_payload.bytes, request.hidden_payload().len());
        assert_eq!(mapped.hidden_payload.device_id, 2);
        assert_eq!(mapped.hidden_payload.flags, CUTEAFD_DEVICE_BUFFER_FLAG_MAPPED_HOST);
        for bytes in [offset + 35, frame.len() - 1] {
            assert!(protocol_v2_request_device_payload(&frame, &request,
                CuteafdDeviceBuffer { bytes, ..buffer }, None, 0).is_err());
        }
        assert!(protocol_v2_request_device_payload(&frame[..offset + 35], &request,
            buffer, None, 0).is_err());
    }

    fn persistent_chunk_request(row_count: usize) -> ExpertProtocolV2Request {
        ExpertProtocolV2Request::new(
            42,
            7,
            13,
            2,
            ExpertV2Dtype::Bf16,
            (0..row_count)
                .map(|row| ExpertProtocolV2RowDescriptor {
                    row_id: row as u64,
                    source_kind: ExpertV2SourceKind::Prefill,
                    source_request_id: 100,
                    token_position: row as u64,
                    route_offset: 0,
                    route_count: 0,
                })
                .collect(),
            Vec::new(),
            vec![0; row_count * 4],
        )
        .unwrap()
    }

    fn persistent_response_chunk(
        request: &ExpertProtocolV2Request,
        row_indices: Vec<u32>,
        payload: Vec<u8>,
        more_chunks: bool,
    ) -> ExpertProtocolV2Response {
        ExpertProtocolV2Response::new_with_output_stride(
            request.header.request_id,
            request.header.placement_version,
            request.header.layer_id,
            row_indices.len() as u32,
            2,
            ExpertV2Dtype::Bf16,
            4,
            ExpertProtocolV2Status::Ok,
            payload,
        )
        .unwrap()
        .with_row_indices(row_indices, more_chunks)
        .unwrap()
        .with_executor_id(77)
    }

    fn persistent_endpoint_descriptor(
        role: &str,
        capacity: usize,
    ) -> VerbsHostRcEndpointDescriptor {
        VerbsHostRcEndpointDescriptor {
            role: role.to_owned(),
            host: "test-host".to_owned(),
            port_num: 1,
            qp_num: 0x1234,
            psn: 0x010203,
            gid_hex: "00000000000000000000ffff0a000001".to_owned(),
            send_frame_bytes: capacity,
            recv_frame_bytes: capacity,
            send_registered_span_bytes: capacity,
            recv_registered_span_bytes: capacity,
            max_send_wr: 8,
            max_recv_wr: 8,
            max_sge: 1,
        }
    }
}

#[cfg(test)]
mod installed_ring_receipts {
    use super::*;
    use cuteafd_core::{ExpertGeometry as G, SparkEndpoint, SparkIngress};
    use cuteafd_loader_placement::plan::checkpoint::{identity::CheckpointIdentity, CheckpointView, CoreView};

    /// Produce CPU controls from the same packed wire geometry and selected
    /// checkpoint identities as the coordinator. Never tag a control as a connection.
    #[test]
    #[ignore = "requires deployed snapshot metadata for the Spark qualification cards"]
    fn installed_spark_ring_controls() -> Result<()> {
        let hub = std::path::PathBuf::from(std::env::var("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")?).join("hub");
        for (name, geometry, world, view, config) in [
            ("glm5", G::GLM5, 4, CoreView::Original, include_str!("../../../../examples/configs/glm53-exl3-k4-mc-min.config")),
            ("glm5_flash", G::GLM5_FLASH, 2, CoreView::Original, include_str!("../../../../examples/configs/glm53-flash-exl3-k4-mc-min.config")),
            ("mimo_v2", G::MIMO_V2_FLASH, 2, CoreView::Original, include_str!("../../../../examples/configs/mimo-v26-flash-mxfp4-min.config")),
            ("step5", G::STEP5, 3, CoreView::Original, include_str!("../../../../examples/configs/step5-exl3-k4-mc-min.config")),
            ("qwen4_moe", G::QWEN4_MOE, 1, CoreView::K6Compact, include_str!("../../../../examples/configs/qwen4-35b-a3b-exl3-k4-mc-mul1-1rtx-1spark.config")),
            ("qwen4_moe_fp8", G::QWEN4_MOE, 1, CoreView::Original, include_str!("../../../../examples/configs/qwen4-35b-a3b-fp8-1rtx-1spark.config")),
        ] {
            let setting = |prefix: &str| config.lines().find_map(|s| s.strip_prefix(prefix)).unwrap();
            let snapshot = hub.join(format!("models--{}", setting("MODEL_ID=").replace('/', "--")))
                .join("snapshots").join(setting("MODEL_REVISION="));
            let selected = CheckpointView::select_with_manifest(&snapshot, view, None)?;
            let checkpoint = CheckpointIdentity::from_view(&selected, None)?.fingerprint;
            let split = matches!(name, "glm5" | "mimo_v2");
            let ingress = if matches!(name, "qwen4_moe" | "qwen4_moe_fp8") { SparkIngress::Bf16 } else { SparkIngress::Fp8K32 };
            let mut endpoints = Vec::new();
            if split {
                endpoints.push(SparkEndpoint { capacity: 64, ingress,
                    ring_depth: (name == "mimo_v2").then_some(1), partial_reply_bytes: None });
            }
            endpoints.push(SparkEndpoint { capacity: 2752, ingress, ring_depth: None, partial_reply_bytes: None });
            let wide = (name == "qwen4_moe_fp8").then_some((3, 33554432));
            for (depth, slot_bytes) in [(8, 8388608), (2, 4097), (3, 16777216)].into_iter().chain(wide) {
                let rings = cuteafd_core::SparkRings { max_frame_bytes: 64 << 20, depth, slot_bytes, alignment: 4096 };
                let mut links = vec![];
                for spec in &endpoints {
                    let (request, response) = spec.wire_bytes(geometry).unwrap();
                    let pair = persistent_ring_geometry(rings.max_frame_bytes, request, response,
                        slot_bytes, rings.alignment, spec.ring_depth.unwrap_or(depth))?;
                    assert_eq!(pair.0.registered_span_bytes + pair.1.registered_span_bytes,
                        spec.ring_bytes(geometry, rings).unwrap());
                    links.push(pair);
                }
                eprintln!("spark_ring_cpu {}", serde_json::json!({
                    "name": name, "world": world, "checkpoint": checkpoint, "rings": rings,
                    "geometry": [geometry.hidden, geometry.experts, geometry.topk, geometry.intermediate, geometry.layers],
                    "endpoints": endpoints, "links": links,
                }));
            }
        }
        Ok(())
    }
}
