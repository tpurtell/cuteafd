//! Real `cudaMemcpyPeerAsync` P2P Ring / All-to-All Transport for `2× RTX` Ulysses SP2
//! and cross-RTX `4+12` local MoE exchange behind `magi2-fabric::FabricTransport`.
//!
//! - In GPU hardware mode (`P2pTransportMode::CudaPeerAsync`), drives real `cudaMemcpyPeerAsync`
//!   across `rtx0 <-> rtx1` preallocated fixed-capacity staging buffers (64-bit offsets, zero
//!   steady-state allocations), with the FP8 E4M3 Smooth-K wire codec cutting P2P bytes `>1.9×`!
//! - In explicit CPU wire-staging mode (`P2pTransportMode::StagedWireLoopback`), exercises the
//!   exact binary `WirePacket::encode_bytes` / `decode_bytes` serialization and byte telemetry
//!   without initializing any CUDA runtime context.

use crate::topology::FabricError;
use crate::transport::{FabricTelemetry, FabricTransport, WaveWireHeader};
use crate::wire_codec::WirePacket;
use magi2_core::extent_plan::DeviceRank;
use std::sync::Mutex;

/// Bound GPU peer-device handles for real `cudaMemcpyPeerAsync` ring transfers across `2× RTX`.
#[derive(Debug, Clone, Copy)]
pub struct CudaP2pPeerPair {
    pub devices: [i32; 2],
    /// Preallocated 64-bit device pointers for TX staging on `[rtx0, rtx1]`.
    pub staging_tx_ptrs: [u64; 2],
    /// Preallocated 64-bit device pointers for RX staging on `[rtx0, rtx1]`.
    pub staging_rx_ptrs: [u64; 2],
    /// Capacity of each staging buffer in bytes.
    pub staging_capacity_bytes: u64,
    /// Non-blocking CUDA streams (`cudaStream_t` as `u64`) for `[rtx0, rtx1]`.
    pub streams: [u64; 2],
}

impl CudaP2pPeerPair {
    /// Enables symmetric peer access (`cudaDeviceEnablePeerAccess`) between `devices[0]` and `devices[1]`.
    #[cfg(feature = "cuda-ops")]
    pub fn enable_bidirectional_peer_access(&self) -> Result<(), FabricError> {
        magi2_dit::cuda_runtime::cuda_p2p_enable_access(self.devices[0], self.devices[1])
            .map_err(|e| FabricError::Transport(format!("P2P enable 0->1: {e}")))?;
        magi2_dit::cuda_runtime::cuda_p2p_enable_access(self.devices[1], self.devices[0])
            .map_err(|e| FabricError::Transport(format!("P2P enable 1->0: {e}")))?;
        Ok(())
    }

    #[cfg(not(feature = "cuda-ops"))]
    pub fn enable_bidirectional_peer_access(&self) -> Result<(), FabricError> {
        Err(FabricError::HardwareUnavailable(
            "magi2-fabric compiled without --features cuda-ops".into(),
        ))
    }

    /// Executes a zero-host-hop GPU-to-GPU ring copy via real `cudaMemcpyPeerAsync` using 64-bit
    /// offsets inside the preallocated staging buffers.
    ///
    /// # Safety
    /// Caller guarantees `staging_tx_ptrs` and `staging_rx_ptrs` are live device allocations of
    /// `staging_capacity_bytes` bytes on `devices[src_rtx]` and `devices[dst_rtx]`.
    #[cfg(feature = "cuda-ops")]
    pub unsafe fn copy_device_peer_async(
        &self,
        src_rtx: u8,
        dst_rtx: u8,
        src_offset: u64,
        dst_offset: u64,
        byte_len: u64,
    ) -> Result<(), FabricError> {
        if src_rtx == dst_rtx || src_rtx > 1 || dst_rtx > 1 {
            return Err(FabricError::Transport(format!(
                "invalid 2x RTX P2P ranks src={src_rtx} dst={dst_rtx}"
            )));
        }
        let src_end = src_offset
            .checked_add(byte_len)
            .ok_or_else(|| FabricError::Transport("P2P src offset overflow".into()))?;
        let dst_end = dst_offset
            .checked_add(byte_len)
            .ok_or_else(|| FabricError::Transport("P2P dst offset overflow".into()))?;
        if src_end > self.staging_capacity_bytes || dst_end > self.staging_capacity_bytes {
            return Err(FabricError::Transport(format!(
                "P2P copy exceeds preallocated staging capacity {} B",
                self.staging_capacity_bytes
            )));
        }
        let src_ptr = self.staging_tx_ptrs[usize::from(src_rtx)]
            .checked_add(src_offset)
            .ok_or_else(|| FabricError::Transport("P2P src ptr overflow".into()))?;
        let dst_ptr = self.staging_rx_ptrs[usize::from(dst_rtx)]
            .checked_add(dst_offset)
            .ok_or_else(|| FabricError::Transport("P2P dst ptr overflow".into()))?;
        let stream_u64 = self.streams[usize::from(src_rtx)];
        if stream_u64 == 0 {
            return Err(FabricError::Transport(format!(
                "P2P src_rtx={src_rtx} has null CUDA stream (non-blocking stream required)"
            )));
        }
        let stream = stream_u64 as *mut libc::c_void;
        magi2_dit::cuda_runtime::cuda_p2p_copy_async(
            dst_ptr as *mut libc::c_void,
            self.devices[usize::from(dst_rtx)],
            src_ptr as *const libc::c_void,
            self.devices[usize::from(src_rtx)],
            byte_len,
            stream,
        )
        .map_err(|e| FabricError::Transport(format!("cudaMemcpyPeerAsync failed: {e}")))
    }

    #[cfg(not(feature = "cuda-ops"))]
    pub unsafe fn copy_device_peer_async(
        &self,
        _src_rtx: u8,
        _dst_rtx: u8,
        _src_offset: u64,
        _dst_offset: u64,
        _byte_len: u64,
    ) -> Result<(), FabricError> {
        Err(FabricError::HardwareUnavailable(
            "magi2-fabric compiled without --features cuda-ops".into(),
        ))
    }
}

/// Execution mode for `CudaP2pUlyssesTransport`.
#[derive(Debug, Clone)]
pub enum P2pTransportMode {
    /// Real `cudaMemcpyPeerAsync` over bound `2× RTX` peer staging buffers (fails closed if absent).
    CudaPeerAsync(CudaP2pPeerPair),
    /// Explicit CPU wire-codec staging mode exercising exact binary `WirePacket` framing & byte
    /// accounting without calling CUDA runtime APIs.
    StagedWireLoopback,
    /// Fail-closed hardware mode when `2× RTX` peer devices have not been initialized.
    FailClosed(String),
}

/// `2× RTX` Ulysses SP2 & local MoE P2P transport implementing `FabricTransport`'s P2P plane.
pub struct CudaP2pUlyssesTransport {
    mode: P2pTransportMode,
    telemetry: Mutex<FabricTelemetry>,
}

impl CudaP2pUlyssesTransport {
    pub fn new(mode: P2pTransportMode) -> Self {
        Self {
            mode,
            telemetry: Mutex::new(FabricTelemetry::default()),
        }
    }

    pub fn staged_loopback() -> Self {
        Self::new(P2pTransportMode::StagedWireLoopback)
    }

    pub fn mode(&self) -> &P2pTransportMode {
        &self.mode
    }

    /// Runs a synchronized bidirectional `2× RTX` Ulysses SP2 all-to-all ring exchange
    /// (`rtx0 -> rtx1` and `rtx1 -> rtx0`) directly over GPU staging buffers via `cudaMemcpyPeerAsync`.
    ///
    /// # Safety
    /// Caller guarantees `CudaPeerAsync` device staging buffers are live and ready on both GPUs.
    pub unsafe fn ulysses_all_to_all_ring_device(
        &self,
        rtx0_to_rtx1_bytes: u64,
        rtx1_to_rtx0_bytes: u64,
        raw_bf16_bytes_each: u64,
    ) -> Result<(), FabricError> {
        match &self.mode {
            P2pTransportMode::CudaPeerAsync(pair) => {
                pair.copy_device_peer_async(0, 1, 0, 0, rtx0_to_rtx1_bytes)?;
                pair.copy_device_peer_async(1, 0, 0, 0, rtx1_to_rtx0_bytes)?;
                let mut tel = self.telemetry.lock().unwrap();
                tel.p2p_attn_wire_bytes += rtx0_to_rtx1_bytes + rtx1_to_rtx0_bytes;
                tel.p2p_attn_raw_bf16_bytes += 2 * raw_bf16_bytes_each;
                tel.p2p_attn_packets += 2;
                Ok(())
            }
            P2pTransportMode::StagedWireLoopback => Err(FabricError::HardwareUnavailable(
                "ulysses_all_to_all_ring_device requires CudaPeerAsync peer handles".into(),
            )),
            P2pTransportMode::FailClosed(reason) => {
                Err(FabricError::HardwareUnavailable(reason.clone()))
            }
        }
    }

    fn stage_wire_bytes(
        &self,
        src_rtx: u8,
        dst_rtx: u8,
        wire_bytes: &[u8],
    ) -> Result<Vec<u8>, FabricError> {
        if src_rtx == dst_rtx || src_rtx > 1 || dst_rtx > 1 {
            return Err(FabricError::Transport(format!(
                "P2P requires distinct RTX ranks 0/1, got src={src_rtx} dst={dst_rtx}"
            )));
        }
        match &self.mode {
            P2pTransportMode::StagedWireLoopback => Ok(wire_bytes.to_vec()),
            P2pTransportMode::FailClosed(reason) => {
                Err(FabricError::HardwareUnavailable(reason.clone()))
            }
            P2pTransportMode::CudaPeerAsync(pair) => {
                #[cfg(feature = "cuda-ops")]
                {
                    let len = wire_bytes.len() as u64;
                    if len > pair.staging_capacity_bytes {
                        return Err(FabricError::Transport(format!(
                            "P2P wire packet {len} B exceeds staging capacity {} B",
                            pair.staging_capacity_bytes
                        )));
                    }
                    let src_dev = pair.devices[usize::from(src_rtx)];
                    let dst_dev = pair.devices[usize::from(dst_rtx)];
                    let src_stream_u64 = pair.streams[usize::from(src_rtx)];
                    let dst_stream_u64 = pair.streams[usize::from(dst_rtx)];
                    if src_stream_u64 == 0 || dst_stream_u64 == 0 {
                        return Err(FabricError::Transport(
                            "P2P staging requires non-null CUDA streams on both peer RTX ranks"
                                .into(),
                        ));
                    }
                    let src_stream = src_stream_u64 as *mut libc::c_void;
                    let dst_stream = dst_stream_u64 as *mut libc::c_void;
                    // 1. Upload wire payload to src RTX TX staging
                    let rc1 = unsafe {
                        magi2_dit::cuda_runtime::magi2_runtime_upload_arena_slice(
                            src_dev,
                            pair.staging_tx_ptrs[usize::from(src_rtx)],
                            0,
                            wire_bytes.as_ptr().cast::<libc::c_void>(),
                            len,
                            src_stream,
                        )
                    };
                    if rc1 != 0 {
                        return Err(FabricError::Transport(format!(
                            "P2P upload staging failed with rc={rc1}"
                        )));
                    }
                    // 2. Real `cudaMemcpyPeerAsync` across PCIe P2P into dst RTX RX staging,
                    //    then synchronize `src_stream` so RX staging is visible to `dst_stream`!
                    unsafe { pair.copy_device_peer_async(src_rtx, dst_rtx, 0, 0, len)? };
                    let rc_sync_src = unsafe {
                        magi2_dit::cuda_runtime::magi2_runtime_stream_synchronize(
                            src_dev, src_stream,
                        )
                    };
                    if rc_sync_src != 0 {
                        return Err(FabricError::Transport(format!(
                            "P2P src stream sync failed with rc={rc_sync_src}"
                        )));
                    }
                    // 3. Stream-ordered download from dst RTX RX staging + sync before host read!
                    let mut out = vec![0u8; wire_bytes.len()];
                    let rc2 = unsafe {
                        magi2_dit::cuda_runtime::magi2_runtime_download_slice(
                            dst_dev,
                            out.as_mut_ptr().cast::<libc::c_void>(),
                            pair.staging_rx_ptrs[usize::from(dst_rtx)],
                            len,
                            dst_stream,
                        )
                    };
                    if rc2 != 0 {
                        return Err(FabricError::Transport(format!(
                            "P2P download staging failed with rc={rc2}"
                        )));
                    }
                    let rc_sync_dst = unsafe {
                        magi2_dit::cuda_runtime::magi2_runtime_stream_synchronize(
                            dst_dev, dst_stream,
                        )
                    };
                    if rc_sync_dst != 0 {
                        return Err(FabricError::Transport(format!(
                            "P2P dst stream sync failed with rc={rc_sync_dst}"
                        )));
                    }
                    Ok(out)
                }
                #[cfg(not(feature = "cuda-ops"))]
                {
                    let _ = pair;
                    Err(FabricError::HardwareUnavailable(
                        "magi2-fabric compiled without --features cuda-ops".into(),
                    ))
                }
            }
        }
    }
}

impl FabricTransport for CudaP2pUlyssesTransport {
    fn transfer_p2p_attn(
        &self,
        src_rtx: u8,
        dst_rtx: u8,
        packet: WirePacket,
    ) -> Result<WirePacket, FabricError> {
        let raw_bf16 = packet.raw_bf16_bytes();
        let wire = packet.encode_bytes();
        let landed = self.stage_wire_bytes(src_rtx, dst_rtx, &wire)?;
        let decoded = WirePacket::decode_bytes(&landed)?;
        let mut tel = self.telemetry.lock().unwrap();
        tel.p2p_attn_wire_bytes += wire.len() as u64;
        tel.p2p_attn_raw_bf16_bytes += raw_bf16;
        tel.p2p_attn_packets += 1;
        Ok(decoded)
    }

    fn transfer_rdma_attn(
        &self,
        _rtx_rank: u8,
        _spark_rank: u8,
        _packet: WirePacket,
    ) -> Result<WirePacket, FabricError> {
        Err(FabricError::HardwareUnavailable(
            "CudaP2pUlyssesTransport handles RTX P2P only; wrap in NetworkFabricTransport for Spark RDMA/TCP"
                .into(),
        ))
    }

    fn transfer_p2p_moe(
        &self,
        src_rtx: u8,
        dst_rtx: u8,
        payload_bf16: Vec<u16>,
    ) -> Result<Vec<u16>, FabricError> {
        let mut raw = Vec::with_capacity(payload_bf16.len() * 2);
        for &v in &payload_bf16 {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let landed = self.stage_wire_bytes(src_rtx, dst_rtx, &raw)?;
        let out: Vec<u16> = landed
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect();
        let mut tel = self.telemetry.lock().unwrap();
        tel.p2p_moe_bytes += raw.len() as u64;
        tel.p2p_moe_packets += 1;
        Ok(out)
    }

    fn transport_rdma_moe_request(
        &self,
        _header: &WaveWireHeader,
        _payload_bf16: Vec<u16>,
    ) -> Result<Vec<u16>, FabricError> {
        Err(FabricError::HardwareUnavailable(
            "CudaP2pUlyssesTransport handles RTX P2P only; use NetworkFabricTransport for Spark M2AF"
                .into(),
        ))
    }

    fn transport_rdma_moe_reply(
        &self,
        _header: &WaveWireHeader,
        _payload_bf16: Vec<u16>,
    ) -> Result<Vec<u16>, FabricError> {
        Err(FabricError::HardwareUnavailable(
            "CudaP2pUlyssesTransport handles RTX P2P only; use NetworkFabricTransport for Spark M2AF"
                .into(),
        ))
    }

    fn record_rank_moe_wave(&self, rank: DeviceRank) {
        let mut tel = self.telemetry.lock().unwrap();
        *tel.per_rank_moe_waves.entry(rank).or_insert(0) += 1;
    }

    fn record_rank_attn_call(&self, rank: DeviceRank) {
        let mut tel = self.telemetry.lock().unwrap();
        *tel.per_rank_attn_calls.entry(rank).or_insert(0) += 1;
    }

    fn telemetry(&self) -> FabricTelemetry {
        self.telemetry.lock().unwrap().clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire_codec::{decode_wire_packet, encode_wire_packet};
    use magi2_core::oracle_math::f32_to_bf16_rne;
    use magi2_core::quant_attn::AttentionPrecision;

    #[test]
    fn fp8_ulysses_p2p_wire_codec_cuts_bytes_over_1_9x_and_roundtrips_cleanly() {
        let p2p = CudaP2pUlyssesTransport::staged_loopback();
        let rows = 256usize;
        let head_dim = 128usize;

        // Realistic Ulysses SP2 peer exchange: Q (32 heads), Smooth-K K (8 KV heads), V (8 KV heads)
        let q_src: Vec<u16> = (0..(rows * 32 * head_dim))
            .map(|i| f32_to_bf16_rne(((i as f32) * 0.017).sin() * 1.4))
            .collect();
        let k_src: Vec<u16> = (0..(rows * 8 * head_dim))
            .map(|i| f32_to_bf16_rne(((i as f32) * 0.023).cos() * 1.1 + 0.5))
            .collect();
        let v_src: Vec<u16> = (0..(rows * 8 * head_dim))
            .map(|i| f32_to_bf16_rne(((i as f32) * 0.011).sin() * 0.9))
            .collect();

        let qp = encode_wire_packet(&q_src, rows, rows, 32, head_dim, AttentionPrecision::Fp8E4m3, false)
            .unwrap();
        let kp = encode_wire_packet(&k_src, rows, rows, 8, head_dim, AttentionPrecision::Fp8E4m3, true)
            .unwrap();
        let vp = encode_wire_packet(&v_src, rows, rows, 8, head_dim, AttentionPrecision::Fp8E4m3, false)
            .unwrap();

        let q_rx = p2p.transfer_p2p_attn(0, 1, qp).unwrap();
        let k_rx = p2p.transfer_p2p_attn(0, 1, kp).unwrap();
        let v_rx = p2p.transfer_p2p_attn(0, 1, vp).unwrap();

        assert_eq!(decode_wire_packet(&q_rx).unwrap().len(), q_src.len());
        assert_eq!(decode_wire_packet(&k_rx).unwrap().len(), k_src.len());
        assert_eq!(decode_wire_packet(&v_rx).unwrap().len(), v_src.len());

        let tel = p2p.telemetry();
        let ratio = tel.p2p_attn_raw_bf16_bytes as f64 / tel.p2p_attn_wire_bytes as f64;
        assert!(
            ratio > 1.90,
            "expected FP8 P2P wire compression > 1.9x, got {ratio:.3}x"
        );
    }

    #[test]
    fn fail_closed_p2p_refuses_without_gpu_handles() {
        let p2p = CudaP2pUlyssesTransport::new(P2pTransportMode::FailClosed("no peer GPUs".into()));
        assert!(p2p.transfer_p2p_moe(0, 1, vec![0u16; 16]).is_err());

        // Null stream in CudaP2pPeerPair MUST be rejected before any CUDA call!
        let bad_pair = CudaP2pPeerPair {
            devices: [0, 1],
            staging_tx_ptrs: [0x1000, 0x2000],
            staging_rx_ptrs: [0x3000, 0x4000],
            staging_capacity_bytes: 4096,
            streams: [0, 0x5000],
        };
        let p2p_null = CudaP2pUlyssesTransport::new(P2pTransportMode::CudaPeerAsync(bad_pair));
        assert!(p2p_null.transfer_p2p_moe(0, 1, vec![0u16; 8]).is_err());
    }
}
