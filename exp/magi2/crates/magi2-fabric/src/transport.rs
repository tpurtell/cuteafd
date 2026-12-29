//! Fabric transport abstraction, exact `M2AF` FIFO wire verification, telemetry accounting,
//! deterministic CPU `MockFabricTransport`, and fail-closed `FailClosedHardwareFabric`.

use crate::topology::FabricError;
use crate::wire_codec::WirePacket;
use magi2_core::config::MOE_HEAD_DIM;
use magi2_core::extent_plan::DeviceRank;
use magi2_core::m2af::{
    M2afFifoValidator, M2afFrameKind, M2afHeader, M2afTrailer, M2AF_FRAMING_BYTES,
    M2AF_RING_DEPTH,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Mutex;

/// Exact wave wire metadata for Spark-routed MoE transfers:
/// uses frozen 64-byte `M2afHeader` + 16-byte `M2afTrailer` whenever `head_dim == 512`, and
/// preserves exact slot/seq/mask invariants for compact unit-test geometries (`head_dim != 512`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaveWireHeader {
    pub session: u64,
    pub seq: u64,
    pub step: u16,
    pub layer: u16,
    pub origin_rtx: u8,
    pub owner_spark: u8,
    pub slot: u8,
    pub head_mask: u16,
    pub row_start: u32,
    pub live_rows: u32,
    pub head_dim: usize,
    pub plan_tag: u64,
    pub request_id: u64,
}

impl WaveWireHeader {
    pub fn to_m2af_request(&self) -> Result<Option<(M2afHeader, M2afTrailer)>, FabricError> {
        if self.head_dim != MOE_HEAD_DIM {
            return Ok(None);
        }
        let hdr = M2afHeader::new(
            M2afFrameKind::Request,
            self.session,
            self.seq,
            self.step,
            self.layer,
            self.origin_rtx,
            self.owner_spark,
            self.head_mask,
            self.row_start,
            self.live_rows,
            self.plan_tag,
            self.request_id,
        )?;
        Ok(Some((hdr, M2afTrailer::new(self.seq))))
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FabricTelemetry {
    pub p2p_attn_wire_bytes: u64,
    pub p2p_attn_raw_bf16_bytes: u64,
    pub p2p_attn_packets: u64,
    pub rdma_attn_wire_bytes: u64,
    pub rdma_attn_raw_bf16_bytes: u64,
    pub rdma_attn_packets: u64,
    pub p2p_moe_bytes: u64,
    pub p2p_moe_packets: u64,
    pub rdma_moe_bytes: u64,
    pub rdma_moe_frames: u64,
    pub m2af_verified_frames: u64,
    pub depth3_slot_counts: [u64; 3],
    pub per_rank_moe_waves: BTreeMap<DeviceRank, u64>,
    pub per_rank_attn_calls: BTreeMap<DeviceRank, u64>,
}

/// Transport interface connecting `2× RTX` PCIe P2P and `6× Sparks` RoCEv2 links.
pub trait FabricTransport: Send + Sync {
    /// Transfers a quantized/BF16 attention tensor packet over RTX-to-RTX PCIe P2P.
    fn transfer_p2p_attn(
        &self,
        src_rtx: u8,
        dst_rtx: u8,
        packet: WirePacket,
    ) -> Result<WirePacket, FabricError>;

    /// Transfers a quantized/BF16 attention tensor packet between an RTX rank and a Spark over RoCEv2.
    fn transfer_rdma_attn(
        &self,
        rtx_rank: u8,
        spark_rank: u8,
        packet: WirePacket,
    ) -> Result<WirePacket, FabricError>;

    /// Transfers a BF16 MoE activation/output slice over RTX-to-RTX PCIe P2P for local-head ownership.
    fn transfer_p2p_moe(
        &self,
        src_rtx: u8,
        dst_rtx: u8,
        payload_bf16: Vec<u16>,
    ) -> Result<Vec<u16>, FabricError>;

    /// Validates & accounts an RDMA MoE wave frame (including full 64B `M2afHeader` + 16B
    /// `M2afTrailer` FIFO encode/decode when `head_dim == 512`), returning payload to the owner.
    fn transport_rdma_moe_request(
        &self,
        header: &WaveWireHeader,
        payload_bf16: Vec<u16>,
    ) -> Result<Vec<u16>, FabricError>;

    /// Validates & accounts the matching RDMA MoE reply frame back to `origin_rtx`.
    fn transport_rdma_moe_reply(
        &self,
        header: &WaveWireHeader,
        payload_bf16: Vec<u16>,
    ) -> Result<Vec<u16>, FabricError>;

    fn record_rank_moe_wave(&self, rank: DeviceRank);
    fn record_rank_attn_call(&self, rank: DeviceRank);
    fn telemetry(&self) -> FabricTelemetry;
}

/// Deterministic CPU in-memory fabric exercising exact wire codecs, `M2AF` 64B header + 16B
/// trailer FIFO validation (`slot == seq % 3`), and per-rank P2P/RDMA byte accounting.
pub struct MockFabricTransport {
    state: Mutex<MockFabricState>,
}

struct MockFabricState {
    telemetry: FabricTelemetry,
    /// Per `(origin_rtx, owner_spark)` FIFO validator for full-width `M2AF` frames.
    req_fifos: BTreeMap<(u8, u8), M2afFifoValidator>,
    rep_fifos: BTreeMap<(u8, u8), M2afFifoValidator>,
}

impl Default for MockFabricTransport {
    fn default() -> Self {
        Self::new()
    }
}

impl MockFabricTransport {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(MockFabricState {
                telemetry: FabricTelemetry::default(),
                req_fifos: BTreeMap::new(),
                rep_fifos: BTreeMap::new(),
            }),
        }
    }
}

impl FabricTransport for MockFabricTransport {
    fn transfer_p2p_attn(
        &self,
        src_rtx: u8,
        dst_rtx: u8,
        packet: WirePacket,
    ) -> Result<WirePacket, FabricError> {
        if src_rtx == dst_rtx {
            return Err(FabricError::Transport(
                "P2P attention transfer requires distinct RTX ranks".into(),
            ));
        }
        let mut st = self.state.lock().unwrap();
        st.telemetry.p2p_attn_wire_bytes += packet.wire_bytes();
        st.telemetry.p2p_attn_raw_bf16_bytes += packet.raw_bf16_bytes();
        st.telemetry.p2p_attn_packets += 1;
        Ok(packet)
    }

    fn transfer_rdma_attn(
        &self,
        _rtx_rank: u8,
        _spark_rank: u8,
        packet: WirePacket,
    ) -> Result<WirePacket, FabricError> {
        let mut st = self.state.lock().unwrap();
        st.telemetry.rdma_attn_wire_bytes += packet.wire_bytes();
        st.telemetry.rdma_attn_raw_bf16_bytes += packet.raw_bf16_bytes();
        st.telemetry.rdma_attn_packets += 1;
        Ok(packet)
    }

    fn transfer_p2p_moe(
        &self,
        src_rtx: u8,
        dst_rtx: u8,
        payload_bf16: Vec<u16>,
    ) -> Result<Vec<u16>, FabricError> {
        if src_rtx == dst_rtx {
            return Err(FabricError::Transport(
                "P2P MoE transfer requires distinct RTX ranks".into(),
            ));
        }
        let mut st = self.state.lock().unwrap();
        st.telemetry.p2p_moe_bytes += (payload_bf16.len() * 2) as u64;
        st.telemetry.p2p_moe_packets += 1;
        Ok(payload_bf16)
    }

    fn transport_rdma_moe_request(
        &self,
        header: &WaveWireHeader,
        payload_bf16: Vec<u16>,
    ) -> Result<Vec<u16>, FabricError> {
        let expected_slot = (header.seq % (M2AF_RING_DEPTH as u64)) as u8;
        if header.slot != expected_slot {
            return Err(FabricError::Transport(format!(
                "bad M2AF slot {} for seq {}",
                header.slot, header.seq
            )));
        }
        let expected_elems =
            (header.live_rows as usize) * (header.head_mask.count_ones() as usize) * header.head_dim;
        if payload_bf16.len() != expected_elems {
            return Err(FabricError::Transport(format!(
                "RDMA MoE request payload len {} != {expected_elems}",
                payload_bf16.len()
            )));
        }

        let mut st = self.state.lock().unwrap();
        if let Some((m2_hdr, m2_tr)) = header.to_m2af_request()? {
            let key = (header.origin_rtx, header.owner_spark);
            let fifo = st
                .req_fifos
                .entry(key)
                .or_insert_with(|| M2afFifoValidator::new(128 * 1024 * 1024));
            fifo.push_expected(m2_hdr)?;
            let got = fifo.validate_next(
                &m2_hdr.encode(),
                &m2_tr.encode(),
                m2_hdr.total_wire_bytes(),
            )?;
            debug_assert_eq!(got, m2_hdr);
            st.telemetry.m2af_verified_frames += 1;
        }
        st.telemetry.rdma_moe_bytes += (payload_bf16.len() * 2) as u64 + M2AF_FRAMING_BYTES;
        st.telemetry.rdma_moe_frames += 1;
        st.telemetry.depth3_slot_counts[header.slot as usize] += 1;
        Ok(payload_bf16)
    }

    fn transport_rdma_moe_reply(
        &self,
        header: &WaveWireHeader,
        payload_bf16: Vec<u16>,
    ) -> Result<Vec<u16>, FabricError> {
        let mut st = self.state.lock().unwrap();
        if let Some((m2_req, m2_tr)) = header.to_m2af_request()? {
            let m2_rep = m2_req.into_reply();
            let key = (header.origin_rtx, header.owner_spark);
            let fifo = st
                .rep_fifos
                .entry(key)
                .or_insert_with(|| M2afFifoValidator::new(128 * 1024 * 1024));
            fifo.push_expected(m2_rep)?;
            let got = fifo.validate_next(
                &m2_rep.encode(),
                &m2_tr.encode(),
                m2_rep.total_wire_bytes(),
            )?;
            debug_assert_eq!(got, m2_rep);
            st.telemetry.m2af_verified_frames += 1;
        }
        st.telemetry.rdma_moe_bytes += (payload_bf16.len() * 2) as u64 + M2AF_FRAMING_BYTES;
        st.telemetry.rdma_moe_frames += 1;
        Ok(payload_bf16)
    }

    fn record_rank_moe_wave(&self, rank: DeviceRank) {
        let mut st = self.state.lock().unwrap();
        *st.telemetry.per_rank_moe_waves.entry(rank).or_insert(0) += 1;
    }

    fn record_rank_attn_call(&self, rank: DeviceRank) {
        let mut st = self.state.lock().unwrap();
        *st.telemetry.per_rank_attn_calls.entry(rank).or_insert(0) += 1;
    }

    fn telemetry(&self) -> FabricTelemetry {
        self.state.lock().unwrap().telemetry.clone()
    }
}

/// Fail-closed hardware fabric stub used in production mode when CUDA P2P / RoCEv2 endpoints
/// have not been initialized (NEVER silently falls back to CPU simulation!).
#[derive(Debug, Clone)]
pub struct FailClosedHardwareFabric {
    pub reason: String,
}

impl FailClosedHardwareFabric {
    pub fn new(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
        }
    }
}

impl FabricTransport for FailClosedHardwareFabric {
    fn transfer_p2p_attn(&self, _: u8, _: u8, _: WirePacket) -> Result<WirePacket, FabricError> {
        Err(FabricError::HardwareUnavailable(self.reason.clone()))
    }
    fn transfer_rdma_attn(&self, _: u8, _: u8, _: WirePacket) -> Result<WirePacket, FabricError> {
        Err(FabricError::HardwareUnavailable(self.reason.clone()))
    }
    fn transfer_p2p_moe(&self, _: u8, _: u8, _: Vec<u16>) -> Result<Vec<u16>, FabricError> {
        Err(FabricError::HardwareUnavailable(self.reason.clone()))
    }
    fn transport_rdma_moe_request(
        &self,
        _: &WaveWireHeader,
        _: Vec<u16>,
    ) -> Result<Vec<u16>, FabricError> {
        Err(FabricError::HardwareUnavailable(self.reason.clone()))
    }
    fn transport_rdma_moe_reply(
        &self,
        _: &WaveWireHeader,
        _: Vec<u16>,
    ) -> Result<Vec<u16>, FabricError> {
        Err(FabricError::HardwareUnavailable(self.reason.clone()))
    }
    fn record_rank_moe_wave(&self, _: DeviceRank) {}
    fn record_rank_attn_call(&self, _: DeviceRank) {}
    fn telemetry(&self) -> FabricTelemetry {
        FabricTelemetry::default()
    }
}
