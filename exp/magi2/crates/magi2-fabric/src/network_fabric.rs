//! Live Networked Fabric Transport (`CudaP2pUlyssesTransport` + Framed TCP / RoCE `M2AF`)
//! connecting a `2× RTX` Coordinator to 6 live `magi2-sparkd` worker sockets!
//!
//! - RTX <-> RTX Ulysses SP2 & local MoE P2P use `CudaP2pUlyssesTransport` (with FP8 wire codec
//!   cutting P2P bytes `>1.9×`).
//! - Coordinator <-> 6× Sparks MoE waves cross real TCP sockets using exact frozen 64-byte `M2AF`
//!   headers + BF16 payload + 16-byte `0xA5` trailers (`M2AX` for compact test geometries), fanned
//!   out concurrently across all 6 Spark workers!
//! - Optional Spark-distributed attention offload (`spark_attn_heads > 0`) crosses live `M2AT`
//!   frames carrying quantized `WirePacket`s.

use crate::p2p::{CudaP2pUlyssesTransport, P2pTransportMode};
use crate::runtime::OwnedMoEHeadBank;
use crate::topology::{ExecutionPlan, FabricError};
use crate::transport::{FabricTelemetry, FabricTransport, WaveWireHeader};
use crate::wire_codec::{decode_wire_packet, encode_wire_packet, WirePacket};
use anyhow::{ensure, Context, Result};
use magi2_core::extent_plan::DeviceRank;
use magi2_core::m2af::{M2AF_FRAMING_BYTES, M2AF_RING_DEPTH};
use magi2_core::quant_attn::AttentionPrecision;
use magi2_dit::attention::{
    AttentionCall, BidirectionalAttentionExecutor, ReferenceCpuAttentionExecutor, SinkMode,
};
use magi2_dit::cuda_dit::CudaClusterFabricCallbacks;
use magi2_dit::moe::{MoEExecutor, ReferenceCpuMoEExecutor};
use magi2_dit::DitError;
use magi2_transport::{
    M2afSparkHandler, M2afTransportMode, MoeWaveRequest, RoceDeviceConfig, SparkAttentionRequest,
    SparkWorkerInfo, TcpM2afClient,
};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Wire envelope carried inside `M2AT` for Spark-distributed attention offload (`spark_attn_heads > 0`).
#[derive(Debug, Clone)]
pub struct SparkAttentionWireEnvelope {
    pub total_rows: u32,
    pub valid_rows: u32,
    pub num_heads_q: u32,
    pub num_heads_kv: u32,
    pub head_dim: u32,
    pub precision_code: u8,
    pub sinks_f32: Vec<f32>,
    pub q_packet_bytes: Vec<u8>,
    pub k_packet_bytes: Vec<u8>,
    pub v_packet_bytes: Vec<u8>,
}

impl SparkAttentionWireEnvelope {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            40 + self.sinks_f32.len() * 4
                + self.q_packet_bytes.len()
                + self.k_packet_bytes.len()
                + self.v_packet_bytes.len(),
        );
        out.extend_from_slice(b"M2SA");
        out.extend_from_slice(&self.total_rows.to_le_bytes());
        out.extend_from_slice(&self.valid_rows.to_le_bytes());
        out.extend_from_slice(&self.num_heads_q.to_le_bytes());
        out.extend_from_slice(&self.num_heads_kv.to_le_bytes());
        out.extend_from_slice(&self.head_dim.to_le_bytes());
        out.push(self.precision_code);
        out.extend_from_slice(&[0u8; 3]);
        out.extend_from_slice(&(self.sinks_f32.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.q_packet_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.k_packet_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.v_packet_bytes.len() as u32).to_le_bytes());
        for &s in &self.sinks_f32 {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out.extend_from_slice(&self.q_packet_bytes);
        out.extend_from_slice(&self.k_packet_bytes);
        out.extend_from_slice(&self.v_packet_bytes);
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        ensure!(bytes.len() >= 44 && &bytes[0..4] == b"M2SA", "bad M2SA envelope");
        let total_rows = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let valid_rows = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let num_heads_q = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        let num_heads_kv = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
        let head_dim = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
        let precision_code = bytes[24];
        let sinks_len = u32::from_le_bytes(bytes[28..32].try_into().unwrap()) as usize;
        let q_len = u32::from_le_bytes(bytes[32..36].try_into().unwrap()) as usize;
        let k_len = u32::from_le_bytes(bytes[36..40].try_into().unwrap()) as usize;
        let v_len = u32::from_le_bytes(bytes[40..44].try_into().unwrap()) as usize;

        let mut c = 44usize;
        let mut take = |n: usize| -> Result<&[u8]> {
            let end = c.checked_add(n).context("M2SA slice overflow")?;
            ensure!(end <= bytes.len(), "M2SA envelope truncated");
            let s = &bytes[c..end];
            c = end;
            Ok(s)
        };
        let sinks_raw = take(sinks_len * 4)?;
        let sinks_f32: Vec<f32> = sinks_raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let q_packet_bytes = take(q_len)?.to_vec();
        let k_packet_bytes = take(k_len)?.to_vec();
        let v_packet_bytes = take(v_len)?.to_vec();

        Ok(Self {
            total_rows,
            valid_rows,
            num_heads_q,
            num_heads_kv,
            head_dim,
            precision_code,
            sinks_f32,
            q_packet_bytes,
            k_packet_bytes,
            v_packet_bytes,
        })
    }
}

/// Executes an incoming `M2AT` Spark attention request payload on a Spark worker and returns a
/// serialized `WirePacket` reply payload.
pub fn execute_spark_attention_wire_request(
    req_payload: &[u8],
    sink_mode: SinkMode,
) -> Result<Vec<u8>> {
    let env = SparkAttentionWireEnvelope::decode(req_payload)?;
    let q_pkt = WirePacket::decode_bytes(&env.q_packet_bytes)?;
    let k_pkt = WirePacket::decode_bytes(&env.k_packet_bytes)?;
    let v_pkt = WirePacket::decode_bytes(&env.v_packet_bytes)?;
    let wire_prec = q_pkt.precision();
    let q_bf16 = decode_wire_packet(&q_pkt)?;
    let k_bf16 = decode_wire_packet(&k_pkt)?;
    let v_bf16 = decode_wire_packet(&v_pkt)?;

    let exec = ReferenceCpuAttentionExecutor { sink_mode };
    let out_bf16 = exec.run_bidirectional_gqa(&AttentionCall {
        q_seq_bf16: &q_bf16,
        k_seq_bf16: &k_bf16,
        v_seq_bf16: &v_bf16,
        sinks_f32: &env.sinks_f32,
        total_rows: env.total_rows as usize,
        valid_rows: env.valid_rows as usize,
        num_heads_q: env.num_heads_q as usize,
        num_heads_kv: env.num_heads_kv as usize,
        head_dim: env.head_dim as usize,
        kv_cache_k_bf16: None,
        kv_cache_v_bf16: None,
        kv_cache_rows: 0,
        precision: AttentionPrecision::Bf16,
    })?;

    let out_pkt = encode_wire_packet(
        &out_bf16,
        env.total_rows as usize,
        env.valid_rows as usize,
        env.num_heads_q as usize,
        env.head_dim as usize,
        wire_prec,
        false,
    )?;
    Ok(out_pkt.encode_bytes())
}

/// Mock-compute Spark worker handler implementing `M2afSparkHandler` for `magi2-sparkd --mock-compute`
/// and real loopback TCP integration tests! Executes ONLY this Spark's assigned MoE heads and
/// optional Spark attention heads.
pub struct MockComputeSparkHandler {
    pub info: SparkWorkerInfo,
    pub bank: OwnedMoEHeadBank,
    pub sink_mode: SinkMode,
}

impl MockComputeSparkHandler {
    pub fn new(
        rank: u8,
        world: u8,
        owned_heads: Vec<u8>,
        owned_attn_q_heads: Vec<usize>,
        owned_attn_kv_heads: Vec<usize>,
        reference: Arc<ReferenceCpuMoEExecutor>,
    ) -> Self {
        let head_mask = owned_heads.iter().fold(0u16, |m, &h| m | (1u16 << h));
        Self {
            info: SparkWorkerInfo {
                rank,
                world,
                head_mask,
                owned_heads: owned_heads.clone(),
                owned_attn_q_heads,
                owned_attn_kv_heads,
                backend_name: "mock_compute_sparkd".into(),
                transport_mode: M2afTransportMode::Tcp,
            },
            bank: OwnedMoEHeadBank {
                rank: DeviceRank::Spark(rank),
                owned_heads,
                reference,
            },
            sink_mode: SinkMode::OnlineFused,
        }
    }
}

impl M2afSparkHandler for MockComputeSparkHandler {
    fn worker_info(&self) -> SparkWorkerInfo {
        self.info.clone()
    }

    fn handle_moe_wave(&self, req: &MoeWaveRequest) -> Result<Vec<u16>> {
        ensure!(
            req.head_mask == self.info.head_mask,
            "spark{} head_mask mismatch: got 0x{:04x}, expected 0x{:04x}",
            self.info.rank,
            req.head_mask,
            self.info.head_mask
        );
        self.bank
            .execute_owned_heads(
                req.layer,
                &req.payload_bf16,
                req.live_rows as usize,
                req.head_dim as usize,
            )
            .map_err(|e| anyhow::anyhow!("{e}"))
    }

    fn handle_attention(&self, req: &SparkAttentionRequest) -> Result<Vec<u8>> {
        ensure!(
            !self.info.owned_attn_q_heads.is_empty(),
            "spark{} has no attention heads assigned",
            self.info.rank
        );
        execute_spark_attention_wire_request(&req.payload, self.sink_mode)
    }
}

/// Real networked fabric combining `CudaP2pUlyssesTransport` (2× RTX P2P) + live TCP/RoCE `M2AF`
/// clients to all 6 `magi2-sparkd` workers!
pub struct NetworkFabricTransport {
    pub transport_mode: M2afTransportMode,
    pub p2p: CudaP2pUlyssesTransport,
    /// Connected TCP `M2AF` clients keyed by Spark rank (`0..6`).
    pub spark_clients: BTreeMap<u8, Arc<TcpM2afClient>>,
    telemetry: Mutex<FabricTelemetry>,
}

impl NetworkFabricTransport {
    pub fn connect_tcp(
        p2p_mode: P2pTransportMode,
        spark_endpoints: &BTreeMap<u8, String>,
    ) -> Result<Self, FabricError> {
        Self::connect_with_mode(p2p_mode, spark_endpoints, M2afTransportMode::Tcp, None)
    }

    /// Connects to all `magi2-sparkd` workers using the selected `M2afTransportMode`
    /// (`Tcp`, `RoceIbverbs`, or `Auto` with clean fallback to TCP when RDMA is absent).
    pub fn connect_with_mode(
        p2p_mode: P2pTransportMode,
        spark_endpoints: &BTreeMap<u8, String>,
        mode: M2afTransportMode,
        roce_cfg: Option<RoceDeviceConfig>,
    ) -> Result<Self, FabricError> {
        let mut spark_clients = BTreeMap::new();
        let mut effective_mode = mode;
        for (&rank, ep) in spark_endpoints {
            let client = TcpM2afClient::connect_with_mode(
                ep.clone(),
                rank,
                mode,
                roce_cfg.clone(),
            )
            .map_err(|e| FabricError::Transport(e.to_string()))?;
            effective_mode = client.active_transport_mode();
            spark_clients.insert(rank, Arc::new(client));
        }
        Ok(Self {
            transport_mode: effective_mode,
            p2p: CudaP2pUlyssesTransport::new(p2p_mode),
            spark_clients,
            telemetry: Mutex::new(FabricTelemetry::default()),
        })
    }

    /// Broadcasts `M2AC CancelSession` to every connected Spark worker.
    pub fn cancel_session_all(&self, session: u64, reason: &str) -> Result<(), FabricError> {
        for client in self.spark_clients.values() {
            client
                .cancel_session(session, reason)
                .map_err(|e| FabricError::Transport(e.to_string()))?;
        }
        Ok(())
    }

    /// Executes a real full round-trip MoE wave over live TCP `M2AF`/`M2AX` to `owner_spark`.
    pub fn exchange_moe_wave_live(
        &self,
        req: &MoeWaveRequest,
    ) -> Result<Vec<u16>, FabricError> {
        let client = self.spark_clients.get(&req.owner).ok_or_else(|| {
            FabricError::Transport(format!("no TCP M2AF client for spark{}", req.owner))
        })?;
        let rep = client
            .exchange_moe_wave(req)
            .map_err(|e| FabricError::Transport(e.to_string()))?;
        let wire_bytes_one_dir = (req.payload_bf16.len() * 2) as u64 + M2AF_FRAMING_BYTES;
        let mut tel = self.telemetry.lock().unwrap();
        tel.rdma_moe_bytes += 2 * wire_bytes_one_dir;
        tel.rdma_moe_frames += 2;
        if rep.m2af_strict_64b_verified {
            tel.m2af_verified_frames += 2;
        }
        tel.depth3_slot_counts[req.slot() as usize] += 1;
        *tel.per_rank_moe_waves
            .entry(DeviceRank::Spark(req.owner))
            .or_insert(0) += 1;
        Ok(rep.payload_bf16)
    }

    /// Executes a real round-trip Spark-distributed attention call over live TCP `M2AT`.
    pub fn exchange_spark_attention_live(
        &self,
        req: &SparkAttentionRequest,
        raw_bf16_bytes: u64,
    ) -> Result<Vec<u8>, FabricError> {
        let client = self.spark_clients.get(&req.spark_rank).ok_or_else(|| {
            FabricError::Transport(format!("no TCP M2AT client for spark{}", req.spark_rank))
        })?;
        let out = client
            .exchange_attention(req)
            .map_err(|e| FabricError::Transport(e.to_string()))?;
        let mut tel = self.telemetry.lock().unwrap();
        tel.rdma_attn_wire_bytes += (req.payload.len() + out.len()) as u64;
        tel.rdma_attn_raw_bf16_bytes += raw_bf16_bytes;
        tel.rdma_attn_packets += 2;
        *tel.per_rank_attn_calls
            .entry(DeviceRank::Spark(req.spark_rank))
            .or_insert(0) += 1;
        Ok(out)
    }
}

impl FabricTransport for NetworkFabricTransport {
    fn transfer_p2p_attn(
        &self,
        src_rtx: u8,
        dst_rtx: u8,
        packet: WirePacket,
    ) -> Result<WirePacket, FabricError> {
        self.p2p.transfer_p2p_attn(src_rtx, dst_rtx, packet)
    }

    fn transfer_rdma_attn(
        &self,
        _rtx_rank: u8,
        spark_rank: u8,
        packet: WirePacket,
    ) -> Result<WirePacket, FabricError> {
        if !self.spark_clients.contains_key(&spark_rank) {
            return Err(FabricError::Transport(format!(
                "no client for spark{spark_rank}"
            )));
        }
        let raw = packet.raw_bf16_bytes();
        let wire = packet.encode_bytes();
        let dec = WirePacket::decode_bytes(&wire)?;
        let mut tel = self.telemetry.lock().unwrap();
        tel.rdma_attn_wire_bytes += wire.len() as u64;
        tel.rdma_attn_raw_bf16_bytes += raw;
        tel.rdma_attn_packets += 1;
        Ok(dec)
    }

    fn transfer_p2p_moe(
        &self,
        src_rtx: u8,
        dst_rtx: u8,
        payload_bf16: Vec<u16>,
    ) -> Result<Vec<u16>, FabricError> {
        self.p2p.transfer_p2p_moe(src_rtx, dst_rtx, payload_bf16)
    }

    fn transport_rdma_moe_request(
        &self,
        header: &WaveWireHeader,
        payload_bf16: Vec<u16>,
    ) -> Result<Vec<u16>, FabricError> {
        let req = MoeWaveRequest {
            session: header.session,
            seq: header.seq,
            step: header.step,
            layer: header.layer,
            origin: header.origin_rtx,
            owner: header.owner_spark,
            head_mask: header.head_mask,
            row_start: header.row_start,
            live_rows: header.live_rows,
            head_dim: header.head_dim as u16,
            plan_tag: header.plan_tag,
            request_id: header.request_id,
            payload_bf16,
        };
        self.exchange_moe_wave_live(&req)
    }

    fn transport_rdma_moe_reply(
        &self,
        _header: &WaveWireHeader,
        payload_bf16: Vec<u16>,
    ) -> Result<Vec<u16>, FabricError> {
        // Reply already received and validated by `exchange_moe_wave_live`!
        Ok(payload_bf16)
    }

    fn record_rank_moe_wave(&self, rank: DeviceRank) {
        self.p2p.record_rank_moe_wave(rank);
    }

    fn record_rank_attn_call(&self, rank: DeviceRank) {
        self.p2p.record_rank_attn_call(rank);
    }

    fn telemetry(&self) -> FabricTelemetry {
        let mut combined = self.p2p.telemetry();
        let net = self.telemetry.lock().unwrap();
        combined.rdma_attn_wire_bytes += net.rdma_attn_wire_bytes;
        combined.rdma_attn_raw_bf16_bytes += net.rdma_attn_raw_bf16_bytes;
        combined.rdma_attn_packets += net.rdma_attn_packets;
        combined.rdma_moe_bytes += net.rdma_moe_bytes;
        combined.rdma_moe_frames += net.rdma_moe_frames;
        combined.m2af_verified_frames += net.m2af_verified_frames;
        for i in 0..3 {
            combined.depth3_slot_counts[i] += net.depth3_slot_counts[i];
        }
        for (&r, &c) in &net.per_rank_moe_waves {
            *combined.per_rank_moe_waves.entry(r).or_insert(0) += c;
        }
        for (&r, &c) in &net.per_rank_attn_calls {
            *combined.per_rank_attn_calls.entry(r).or_insert(0) += c;
        }
        combined
    }
}

fn extract_heads(
    src: &[u16],
    row_start: usize,
    row_count: usize,
    total_heads: usize,
    head_dim: usize,
    heads: &[usize],
) -> Vec<u16> {
    let mut out = vec![0u16; row_count * heads.len() * head_dim];
    for r in 0..row_count {
        let sr = row_start + r;
        for (lh, &gh) in heads.iter().enumerate() {
            let s = (sr * total_heads + gh) * head_dim;
            let d = (r * heads.len() + lh) * head_dim;
            out[d..d + head_dim].copy_from_slice(&src[s..s + head_dim]);
        }
    }
    out
}

fn scatter_heads(
    dst: &mut [u16],
    src: &[u16],
    row_start: usize,
    row_count: usize,
    total_heads: usize,
    head_dim: usize,
    heads: &[usize],
) {
    for r in 0..row_count {
        let dr = row_start + r;
        for (lh, &gh) in heads.iter().enumerate() {
            let s = (r * heads.len() + lh) * head_dim;
            let d = (dr * total_heads + gh) * head_dim;
            dst[d..d + head_dim].copy_from_slice(&src[s..s + head_dim]);
        }
    }
}

/// Real networked `MoEExecutor` executing RTX-owned local heads over `CudaP2pUlyssesTransport`
/// AND fanning out Spark-owned remote heads **concurrently across all 6 live TCP/RoCE `magi2-sparkd`
/// sockets** using exact `M2AF` 64B header + 16B trailer framing!
///
/// When `overlap_local_and_remote` is enabled (the default), Spark worker threads for remote heads
/// (`4..15`) are dispatched FIRST and run **concurrently** with RTX local heads (`0..3`), then
/// joined and scattered into disjoint head slots for bitwise-identical results.
pub struct NetworkedSparkMoEExecutor {
    pub plan: ExecutionPlan,
    pub transport: Arc<NetworkFabricTransport>,
    pub local_rtx_banks: BTreeMap<DeviceRank, OwnedMoEHeadBank>,
    pub session_id: u64,
    pub plan_tag: u64,
    pub request_id: u64,
    pub overlap_local_and_remote: bool,
    link_seqs: Mutex<BTreeMap<(u8, u8), u64>>,
    step_counter: AtomicU64,
}

impl NetworkedSparkMoEExecutor {
    pub fn new(
        plan: ExecutionPlan,
        transport: Arc<NetworkFabricTransport>,
        local_rtx_reference: Option<Arc<ReferenceCpuMoEExecutor>>,
        session_id: u64,
        plan_tag: u64,
        request_id: u64,
    ) -> Self {
        let mut local_rtx_banks = BTreeMap::new();
        if let Some(ref_moe) = local_rtx_reference {
            for (&rank, heads) in &plan.moe_assignment.rank_heads {
                if matches!(rank, DeviceRank::Rtx(_)) && !heads.is_empty() {
                    local_rtx_banks.insert(
                        rank,
                        OwnedMoEHeadBank {
                            rank,
                            owned_heads: heads.clone(),
                            reference: Arc::clone(&ref_moe),
                        },
                    );
                }
            }
        }
        Self {
            plan,
            transport,
            local_rtx_banks,
            session_id,
            plan_tag,
            request_id,
            overlap_local_and_remote: true,
            link_seqs: Mutex::new(BTreeMap::new()),
            step_counter: AtomicU64::new(0),
        }
    }

    pub fn with_overlap_local_and_remote(mut self, enabled: bool) -> Self {
        self.overlap_local_and_remote = enabled;
        self
    }

    pub fn advance_step(&self) {
        self.step_counter.fetch_add(1, Ordering::Relaxed);
    }

    fn next_seq(&self, origin: u8, spark: u8) -> u64 {
        let mut m = self.link_seqs.lock().unwrap();
        let e = m.entry((origin, spark)).or_insert(0);
        let seq = *e;
        *e += 1;
        seq
    }

    fn execute_local_rtx_heads_for_wave(
        &self,
        layer_idx: u16,
        split_bf16: &[u16],
        wave: &magi2_core::memory_ledger::WaveSlice,
        padded_per_rank: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<Vec<(Vec<usize>, Vec<(Vec<u16>, usize, usize)>)>, DitError> {
        let rtx_count = self.plan.topology.rtx_count;
        let mut local_outputs = Vec::new();
        for owner_r in 0..rtx_count {
            let rank = DeviceRank::Rtx(owner_r);
            let bank = match self.local_rtx_banks.get(&rank) {
                Some(b) => b,
                None => continue,
            };
            let owned_usize: Vec<usize> =
                bank.owned_heads.iter().map(|&h| usize::from(h)).collect();
            let mut agg_in = Vec::new();
            let mut spans = Vec::new();
            for origin_r in 0..rtx_count {
                let n_rows = wave.per_rtx_rows[usize::from(origin_r)] as usize;
                if n_rows == 0 {
                    continue;
                }
                let global_start = usize::from(origin_r) * padded_per_rank
                    + wave.per_rtx_starts[usize::from(origin_r)] as usize;
                let packed = extract_heads(
                    split_bf16,
                    global_start,
                    n_rows,
                    num_heads,
                    head_dim,
                    &owned_usize,
                );
                let landed = if origin_r == owner_r {
                    packed
                } else {
                    self.transport
                        .transfer_p2p_moe(origin_r, owner_r, packed)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?
                };
                agg_in.extend_from_slice(&landed);
                spans.push((origin_r, global_start, n_rows));
            }
            let total_rows: usize = spans.iter().map(|s| s.2).sum();
            if total_rows == 0 {
                continue;
            }
            self.transport.record_rank_moe_wave(rank);
            let agg_out =
                bank.execute_owned_heads(layer_idx, &agg_in, total_rows, head_dim)?;
            let mut off = 0usize;
            let mut slices = Vec::with_capacity(spans.len());
            for (origin_r, global_start, n_rows) in spans {
                let elems = n_rows * owned_usize.len() * head_dim;
                let slice = agg_out[off..off + elems].to_vec();
                off += elems;
                let returned = if origin_r == owner_r {
                    slice
                } else {
                    self.transport
                        .transfer_p2p_moe(owner_r, origin_r, slice)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?
                };
                slices.push((returned, global_start, n_rows));
            }
            local_outputs.push((owned_usize, slices));
        }
        Ok(local_outputs)
    }
}

impl MoEExecutor for NetworkedSparkMoEExecutor {
    fn execute_layer(
        &self,
        layer_idx: u16,
        split_bf16: &[u16],
        live_rows: usize,
        num_heads: usize,
        head_dim: usize,
        wave_cap: usize,
    ) -> Result<Vec<u16>, DitError> {
        if split_bf16.len() != live_rows * num_heads * head_dim {
            return Err(DitError::ShapeMismatch(
                "NetworkedSparkMoEExecutor split_bf16 len mismatch".into(),
            ));
        }
        let mut out_bf16 = vec![0u16; split_bf16.len()];
        if live_rows == 0 {
            return Ok(out_bf16);
        }

        let rtx_count = self.plan.topology.rtx_count;
        let cap = (wave_cap.max(1) as u32).min(self.plan.topology.wave_cap.max(1));
        let waves = magi2_core::memory_ledger::plan_waves(live_rows as u64, rtx_count, cap)
            .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
        let padded_per_rank = (live_rows as u64).div_ceil(u64::from(rtx_count)) as usize;
        let step_idx = self.step_counter.load(Ordering::Relaxed) as u16;

        for wave in &waves.slices {
            // Prepare all 6 Spark wave jobs up-front so we can issue them FIRST and overlap
            // RTX local MoE (heads 0..3) concurrently with 6xSpark RoCE/TCP execution (heads 4..15)!
            let mut spark_jobs: Vec<(u8, Vec<usize>, Vec<(MoeWaveRequest, usize, usize)>)> =
                Vec::new();
            for owner_s in 0..self.plan.topology.spark_count {
                let rank = DeviceRank::Spark(owner_s);
                let owned = match self.plan.moe_assignment.rank_heads.get(&rank) {
                    Some(hs) if !hs.is_empty() => hs,
                    _ => continue,
                };
                let head_mask = self.plan.moe_assignment.head_mask_for(rank);
                let owned_usize: Vec<usize> = owned.iter().map(|&h| usize::from(h)).collect();
                let mut per_origin_reqs = Vec::new();
                for origin_r in 0..rtx_count {
                    let n_rows = wave.per_rtx_rows[usize::from(origin_r)] as usize;
                    if n_rows == 0 {
                        continue;
                    }
                    let local_start = wave.per_rtx_starts[usize::from(origin_r)];
                    let global_start =
                        usize::from(origin_r) * padded_per_rank + local_start as usize;
                    let packed = extract_heads(
                        split_bf16,
                        global_start,
                        n_rows,
                        num_heads,
                        head_dim,
                        &owned_usize,
                    );
                    let seq = self.next_seq(origin_r, owner_s);
                    let req = MoeWaveRequest {
                        session: self.session_id,
                        seq,
                        step: step_idx,
                        layer: layer_idx,
                        origin: origin_r,
                        owner: owner_s,
                        head_mask,
                        row_start: local_start,
                        live_rows: n_rows as u32,
                        head_dim: head_dim as u16,
                        plan_tag: self.plan_tag,
                        request_id: self.request_id,
                        payload_bf16: packed,
                    };
                    per_origin_reqs.push((req, global_start, n_rows));
                }
                if !per_origin_reqs.is_empty() {
                    spark_jobs.push((owner_s, owned_usize, per_origin_reqs));
                }
            }

            let transport = &self.transport;
            let (local_res, spark_results): (
                Result<Vec<(Vec<usize>, Vec<(Vec<u16>, usize, usize)>)>, DitError>,
                Vec<Result<(Vec<usize>, Vec<(Vec<u16>, usize, usize)>), DitError>>,
            ) = if self.overlap_local_and_remote {
                std::thread::scope(|scope| {
                    // Launch all 6 Spark RoCE/TCP dispatches FIRST
                    let handles: Vec<_> = spark_jobs
                        .into_iter()
                        .map(|(_owner_s, owned_usize, reqs)| {
                            scope.spawn(move || {
                                let mut out_slices = Vec::with_capacity(reqs.len());
                                for (req, global_start, n_rows) in reqs {
                                    let reply = transport
                                        .exchange_moe_wave_live(&req)
                                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                                    out_slices.push((reply, global_start, n_rows));
                                }
                                Ok((owned_usize, out_slices))
                            })
                        })
                        .collect();
                    // Execute RTX local heads (0..3) CONCURRENTLY while Sparks run heads (4..15)!
                    let loc = self.execute_local_rtx_heads_for_wave(
                        layer_idx,
                        split_bf16,
                        wave,
                        padded_per_rank,
                        num_heads,
                        head_dim,
                    );
                    let rem = handles.into_iter().map(|h| h.join().unwrap()).collect();
                    (loc, rem)
                })
            } else {
                let loc = self.execute_local_rtx_heads_for_wave(
                    layer_idx,
                    split_bf16,
                    wave,
                    padded_per_rank,
                    num_heads,
                    head_dim,
                );
                let rem = std::thread::scope(|scope| {
                    let handles: Vec<_> = spark_jobs
                        .into_iter()
                        .map(|(_owner_s, owned_usize, reqs)| {
                            scope.spawn(move || {
                                let mut out_slices = Vec::with_capacity(reqs.len());
                                for (req, global_start, n_rows) in reqs {
                                    let reply = transport
                                        .exchange_moe_wave_live(&req)
                                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                                    out_slices.push((reply, global_start, n_rows));
                                }
                                Ok((owned_usize, out_slices))
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                (loc, rem)
            };

            for (owned_usize, out_slices) in local_res? {
                for (returned, global_start, n_rows) in out_slices {
                    scatter_heads(
                        &mut out_bf16,
                        &returned,
                        global_start,
                        n_rows,
                        num_heads,
                        head_dim,
                        &owned_usize,
                    );
                }
            }
            for res in spark_results {
                let (owned_usize, out_slices) = res?;
                for (returned, global_start, n_rows) in out_slices {
                    scatter_heads(
                        &mut out_bf16,
                        &returned,
                        global_start,
                        n_rows,
                        num_heads,
                        head_dim,
                        &owned_usize,
                    );
                }
            }
        }

        let _ = M2AF_RING_DEPTH;
        Ok(out_bf16)
    }
}

/// Real networked `BidirectionalAttentionExecutor` using:
/// - `CudaP2pUlyssesTransport` (with FP8 wire codec >1.9× byte cut) for `2× RTX` Ulysses SP2, AND
/// - Live TCP `M2AT` RPCs to Spark workers when `spark_attn_heads > 0`!
pub struct NetworkedSparkAttentionExecutor {
    pub plan: ExecutionPlan,
    pub transport: Arc<NetworkFabricTransport>,
    pub sink_mode: SinkMode,
    attn_seq: AtomicU64,
}

impl NetworkedSparkAttentionExecutor {
    pub fn new(
        plan: ExecutionPlan,
        transport: Arc<NetworkFabricTransport>,
        sink_mode: SinkMode,
    ) -> Self {
        Self {
            plan,
            transport,
            sink_mode,
            attn_seq: AtomicU64::new(0),
        }
    }
}

impl BidirectionalAttentionExecutor for NetworkedSparkAttentionExecutor {
    fn run_bidirectional_gqa(&self, call: &AttentionCall<'_>) -> Result<Vec<u16>, DitError> {
        let rows = call.total_rows;
        let valid = call.valid_rows;
        let hq = call.num_heads_q;
        let hkv = call.num_heads_kv;
        let d = call.head_dim;
        let rtx_count = usize::from(self.plan.topology.rtx_count);
        if rows % rtx_count != 0 {
            return Err(DitError::ShapeMismatch(format!(
                "total_rows={rows} not divisible by rtx_count={rtx_count}"
            )));
        }
        let s_local = rows / rtx_count;
        let wire_prec = if call.precision != AttentionPrecision::Bf16 {
            call.precision
        } else {
            self.plan.topology.attention_precision
        };
        let mut rtx_out_by_rank: Vec<Vec<u16>> = vec![vec![0u16; s_local * hq * d]; rtx_count];
        let inner = ReferenceCpuAttentionExecutor {
            sink_mode: self.sink_mode,
        };

        // 1. 2x RTX Ulysses SP2 over `CudaP2pUlyssesTransport` (FP8 wire codec cuts P2P bytes >1.9x!)
        for r in 0..rtx_count {
            let rank = DeviceRank::Rtx(r as u8);
            let q_heads = &self.plan.attn_assignment.rank_q_heads[&rank];
            let kv_heads = &self.plan.attn_assignment.rank_kv_heads[&rank];
            if q_heads.is_empty() {
                continue;
            }
            self.transport.record_rank_attn_call(rank);

            let mut q_full = vec![0u16; rows * q_heads.len() * d];
            let mut k_full = vec![0u16; rows * kv_heads.len() * d];
            let mut v_full = vec![0u16; rows * kv_heads.len() * d];

            for src_r in 0..rtx_count {
                let row_start = src_r * s_local;
                let local_valid = valid.saturating_sub(row_start).min(s_local);
                let qc = extract_heads(call.q_seq_bf16, row_start, s_local, hq, d, q_heads);
                let kc = extract_heads(call.k_seq_bf16, row_start, s_local, hkv, d, kv_heads);
                let vc = extract_heads(call.v_seq_bf16, row_start, s_local, hkv, d, kv_heads);

                let (ql, kl, vl) = if src_r == r {
                    (qc, kc, vc)
                } else {
                    let qp = encode_wire_packet(&qc, s_local, local_valid, q_heads.len(), d, wire_prec, false)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    let kp = encode_wire_packet(&kc, s_local, local_valid, kv_heads.len(), d, wire_prec, true)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    let vp = encode_wire_packet(&vc, s_local, local_valid, kv_heads.len(), d, wire_prec, false)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    let qr = self
                        .transport
                        .transfer_p2p_attn(src_r as u8, r as u8, qp)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    let kr = self
                        .transport
                        .transfer_p2p_attn(src_r as u8, r as u8, kp)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    let vr = self
                        .transport
                        .transfer_p2p_attn(src_r as u8, r as u8, vp)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    (
                        decode_wire_packet(&qr)
                            .map_err(|e| DitError::InvalidArgument(e.to_string()))?,
                        decode_wire_packet(&kr)
                            .map_err(|e| DitError::InvalidArgument(e.to_string()))?,
                        decode_wire_packet(&vr)
                            .map_err(|e| DitError::InvalidArgument(e.to_string()))?,
                    )
                };

                let q_off = row_start * q_heads.len() * d;
                q_full[q_off..q_off + ql.len()].copy_from_slice(&ql);
                let kv_off = row_start * kv_heads.len() * d;
                k_full[kv_off..kv_off + kl.len()].copy_from_slice(&kl);
                v_full[kv_off..kv_off + vl.len()].copy_from_slice(&vl);
            }

            let sinks_sub: Vec<f32> = q_heads.iter().map(|&h| call.sinks_f32[h]).collect();
            let head_out = inner.run_bidirectional_gqa(&AttentionCall {
                q_seq_bf16: &q_full,
                k_seq_bf16: &k_full,
                v_seq_bf16: &v_full,
                sinks_f32: &sinks_sub,
                total_rows: rows,
                valid_rows: valid,
                num_heads_q: q_heads.len(),
                num_heads_kv: kv_heads.len(),
                head_dim: d,
                kv_cache_k_bf16: None,
                kv_cache_v_bf16: None,
                kv_cache_rows: 0,
                precision: if rtx_count == 1 { wire_prec } else { call.precision },
            })?;

            for dst_r in 0..rtx_count {
                let row_start = dst_r * s_local;
                let local_valid = valid.saturating_sub(row_start).min(s_local);
                let slice = head_out
                    [row_start * q_heads.len() * d..(row_start + s_local) * q_heads.len() * d]
                    .to_vec();
                let landed = if dst_r == r {
                    slice
                } else {
                    let op = encode_wire_packet(
                        &slice,
                        s_local,
                        local_valid,
                        q_heads.len(),
                        d,
                        wire_prec,
                        false,
                    )
                    .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    let orx = self
                        .transport
                        .transfer_p2p_attn(r as u8, dst_r as u8, op)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    decode_wire_packet(&orx)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?
                };
                scatter_heads(
                    &mut rtx_out_by_rank[dst_r],
                    &landed,
                    0,
                    s_local,
                    hq,
                    d,
                    q_heads,
                );
            }
        }

        // 2. Live TCP `M2AT` Spark-Distributed Attention Offload (`spark_attn_heads > 0`)
        for s in 0..self.plan.topology.spark_count {
            let rank = DeviceRank::Spark(s);
            let q_heads = match self.plan.attn_assignment.rank_q_heads.get(&rank) {
                Some(h) if !h.is_empty() => h,
                _ => continue,
            };
            let kv_heads = &self.plan.attn_assignment.rank_kv_heads[&rank];

            let q_sub = extract_heads(call.q_seq_bf16, 0, rows, hq, d, q_heads);
            let k_sub = extract_heads(call.k_seq_bf16, 0, rows, hkv, d, kv_heads);
            let v_sub = extract_heads(call.v_seq_bf16, 0, rows, hkv, d, kv_heads);
            let qp = encode_wire_packet(&q_sub, rows, valid, q_heads.len(), d, wire_prec, false)
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
            let kp = encode_wire_packet(&k_sub, rows, valid, kv_heads.len(), d, wire_prec, true)
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
            let vp = encode_wire_packet(&v_sub, rows, valid, kv_heads.len(), d, wire_prec, false)
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;

            let raw_bf16_rt = ((q_sub.len() * 2 + k_sub.len() + v_sub.len()) * 2) as u64;
            let sinks_sub: Vec<f32> = q_heads.iter().map(|&h| call.sinks_f32[h]).collect();
            let env = SparkAttentionWireEnvelope {
                total_rows: rows as u32,
                valid_rows: valid as u32,
                num_heads_q: q_heads.len() as u32,
                num_heads_kv: kv_heads.len() as u32,
                head_dim: d as u32,
                precision_code: match wire_prec {
                    AttentionPrecision::Bf16 => 0,
                    AttentionPrecision::Fp8E4m3 => 1,
                    AttentionPrecision::Nvfp4 => 2,
                },
                sinks_f32: sinks_sub,
                q_packet_bytes: qp.encode_bytes(),
                k_packet_bytes: kp.encode_bytes(),
                v_packet_bytes: vp.encode_bytes(),
            };
            let seq = self.attn_seq.fetch_add(1, Ordering::Relaxed);
            let rep_bytes = self
                .transport
                .exchange_spark_attention_live(
                    &SparkAttentionRequest {
                        rtx_rank: 0,
                        spark_rank: s,
                        layer: 0,
                        step: 0,
                        seq,
                        payload: env.encode(),
                    },
                    raw_bf16_rt,
                )
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
            let out_pkt = WirePacket::decode_bytes(&rep_bytes)
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
            let spark_out = decode_wire_packet(&out_pkt)
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;

            for dst_r in 0..rtx_count {
                let row_start = dst_r * s_local;
                let slice =
                    &spark_out[row_start * q_heads.len() * d..(row_start + s_local) * q_heads.len() * d];
                scatter_heads(
                    &mut rtx_out_by_rank[dst_r],
                    slice,
                    0,
                    s_local,
                    hq,
                    d,
                    q_heads,
                );
            }
        }

        let mut combined_out = vec![0u16; rows * hq * d];
        for r in 0..rtx_count {
            let off = r * s_local * hq * d;
            combined_out[off..off + rtx_out_by_rank[r].len()].copy_from_slice(&rtx_out_by_rank[r]);
        }
        if valid < rows {
            combined_out[valid * hq * d..].fill(0);
        }
        Ok(combined_out)
    }
}

/// Bridge connecting `magi2_dit::cuda_dit::CudaDitSession` directly to live 6×Spark `M2AF`
/// (RoCE `ibverbs` or framed TCP) + optional `M2AT` Spark-distributed attention + `M2AC` cancel!
pub struct NetworkedCudaFabricBridge {
    pub plan: ExecutionPlan,
    pub transport: Arc<NetworkFabricTransport>,
    pub attn_exec: NetworkedSparkAttentionExecutor,
    pub origin_rtx: u8,
    pub session_id: u64,
    pub plan_tag: u64,
    pub request_id: u64,
    link_seqs: Mutex<BTreeMap<u8, u64>>,
}

impl NetworkedCudaFabricBridge {
    pub fn new(
        plan: ExecutionPlan,
        transport: Arc<NetworkFabricTransport>,
        origin_rtx: u8,
        session_id: u64,
        plan_tag: u64,
        request_id: u64,
    ) -> Self {
        let attn_exec = NetworkedSparkAttentionExecutor::new(
            plan.clone(),
            Arc::clone(&transport),
            SinkMode::OnlineFused,
        );
        Self {
            plan,
            transport,
            attn_exec,
            origin_rtx,
            session_id,
            plan_tag,
            request_id,
            link_seqs: Mutex::new(BTreeMap::new()),
        }
    }

    fn next_seq(&self, spark_rank: u8) -> u64 {
        let mut m = self.link_seqs.lock().unwrap();
        let entry = m.entry(spark_rank).or_insert(0);
        let s = *entry;
        *entry += 1;
        s
    }
}

impl CudaClusterFabricCallbacks for NetworkedCudaFabricBridge {
    fn dispatch_remote_moe_wave(
        &self,
        step: u16,
        layer_idx: u16,
        row_start: u32,
        live_rows: u32,
        split_wave_bf16: &[u16],
        merged_wave_bf16: &mut [u16],
    ) -> Result<(), DitError> {
        let rows = live_rows as usize;
        let num_heads = self.plan.num_moe_heads;
        let head_dim = magi2_core::config::MOE_HEAD_DIM;
        if split_wave_bf16.len() != rows * num_heads * head_dim
            || merged_wave_bf16.len() != split_wave_bf16.len()
        {
            return Err(DitError::ShapeMismatch(
                "NetworkedCudaFabricBridge wave buffer shape mismatch".into(),
            ));
        }

        let mut spark_jobs: Vec<(Vec<usize>, MoeWaveRequest)> = Vec::new();
        for owner_s in 0..self.plan.topology.spark_count {
            let rank = DeviceRank::Spark(owner_s);
            let owned = match self.plan.moe_assignment.rank_heads.get(&rank) {
                Some(hs) if !hs.is_empty() => hs,
                _ => continue,
            };
            let owned_usize: Vec<usize> = owned.iter().map(|&h| usize::from(h)).collect();
            let head_mask = self.plan.moe_assignment.head_mask_for(rank);
            let packed = extract_heads(split_wave_bf16, 0, rows, num_heads, head_dim, &owned_usize);
            let seq = self.next_seq(owner_s);
            spark_jobs.push((
                owned_usize,
                MoeWaveRequest {
                    session: self.session_id,
                    seq,
                    step,
                    layer: layer_idx,
                    origin: self.origin_rtx,
                    owner: owner_s,
                    head_mask,
                    row_start,
                    live_rows,
                    head_dim: head_dim as u16,
                    plan_tag: self.plan_tag,
                    request_id: self.request_id,
                    payload_bf16: packed,
                },
            ));
        }

        let transport = &self.transport;
        let results: Vec<Result<(Vec<usize>, Vec<u16>), DitError>> =
            std::thread::scope(|scope| {
                let handles: Vec<_> = spark_jobs
                    .into_iter()
                    .map(|(owned_usize, req)| {
                        scope.spawn(move || {
                            let rep = transport
                                .exchange_moe_wave_live(&req)
                                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                            Ok((owned_usize, rep))
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

        for res in results {
            let (owned_usize, returned) = res?;
            scatter_heads(
                merged_wave_bf16,
                &returned,
                0,
                rows,
                num_heads,
                head_dim,
                &owned_usize,
            );
        }
        Ok(())
    }

    fn dispatch_remote_moe_wave_packed(
        &self,
        step: u16,
        layer_idx: u16,
        row_start: u32,
        live_rows: u32,
        remote_head_mask: u16,
        packed_remote_in: &[u16],
        packed_remote_out: &mut [u16],
    ) -> Result<(), DitError> {
        let rows = live_rows as usize;
        let remote_heads = remote_head_mask.count_ones() as usize;
        if rows == 0 || remote_heads == 0 {
            return Ok(());
        }
        let head_dim = magi2_core::config::MOE_HEAD_DIM;
        let expected = rows * remote_heads * head_dim;
        if packed_remote_in.len() != expected || packed_remote_out.len() != expected {
            return Err(DitError::ShapeMismatch(format!(
                "NetworkedCudaFabricBridge packed wave len {}/{} != expected {expected}",
                packed_remote_in.len(),
                packed_remote_out.len()
            )));
        }

        // Map global head id (0..16) -> compact slot index inside `packed_remote_{in,out}`.
        let mut global_to_packed = [None::<usize>; 16];
        let mut slot = 0usize;
        for h in 0..16usize {
            if ((remote_head_mask >> h) & 1) != 0 {
                global_to_packed[h] = Some(slot);
                slot += 1;
            }
        }

        let mut spark_jobs: Vec<(Vec<usize>, MoeWaveRequest)> = Vec::new();
        for owner_s in 0..self.plan.topology.spark_count {
            let rank = DeviceRank::Spark(owner_s);
            let owned = match self.plan.moe_assignment.rank_heads.get(&rank) {
                Some(hs) if !hs.is_empty() => hs,
                _ => continue,
            };
            let mut packed_slots = Vec::with_capacity(owned.len());
            for &gh in owned {
                let Some(local_slot) = global_to_packed.get(usize::from(gh)).and_then(|&x| x) else {
                    return Err(DitError::InvalidArgument(format!(
                        "spark{owner_s} owns head {gh} missing from remote_head_mask=0x{remote_head_mask:04x}"
                    )));
                };
                packed_slots.push(local_slot);
            }
            let head_mask = self.plan.moe_assignment.head_mask_for(rank);
            let packed = extract_heads(
                packed_remote_in,
                0,
                rows,
                remote_heads,
                head_dim,
                &packed_slots,
            );
            let seq = self.next_seq(owner_s);
            spark_jobs.push((
                packed_slots,
                MoeWaveRequest {
                    session: self.session_id,
                    seq,
                    step,
                    layer: layer_idx,
                    origin: self.origin_rtx,
                    owner: owner_s,
                    head_mask,
                    row_start,
                    live_rows,
                    head_dim: head_dim as u16,
                    plan_tag: self.plan_tag,
                    request_id: self.request_id,
                    payload_bf16: packed,
                },
            ));
        }

        let transport = &self.transport;
        let results: Vec<Result<(Vec<usize>, Vec<u16>), DitError>> =
            std::thread::scope(|scope| {
                let handles: Vec<_> = spark_jobs
                    .into_iter()
                    .map(|(packed_slots, req)| {
                        scope.spawn(move || {
                            let rep = transport
                                .exchange_moe_wave_live(&req)
                                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                            Ok((packed_slots, rep))
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

        for res in results {
            let (packed_slots, returned) = res?;
            scatter_heads(
                packed_remote_out,
                &returned,
                0,
                rows,
                remote_heads,
                head_dim,
                &packed_slots,
            );
        }
        Ok(())
    }

    fn dispatch_distributed_attention(
        &self,
        _step: u16,
        _layer_idx: u16,
        q_bf16: &[u16],
        k_bf16: &[u16],
        v_bf16: &[u16],
        sinks_f32: &[f32],
        total_rows: usize,
        valid_rows: usize,
        precision: AttentionPrecision,
        out_bf16: &mut [u16],
    ) -> Result<bool, DitError> {
        if self.plan.attn_assignment.spark_q_heads == 0 {
            return Ok(false);
        }
        let res = self.attn_exec.run_bidirectional_gqa(&AttentionCall {
            q_seq_bf16: q_bf16,
            k_seq_bf16: k_bf16,
            v_seq_bf16: v_bf16,
            sinks_f32,
            total_rows,
            valid_rows,
            num_heads_q: self.plan.attn_assignment.num_heads_q,
            num_heads_kv: self.plan.attn_assignment.num_heads_kv,
            head_dim: self.plan.head_dim,
            kv_cache_k_bf16: None,
            kv_cache_v_bf16: None,
            kv_cache_rows: 0,
            precision,
        })?;
        if res.len() != out_bf16.len() {
            return Err(DitError::ShapeMismatch(
                "distributed attention output length mismatch".into(),
            ));
        }
        out_bf16.copy_from_slice(&res);
        Ok(true)
    }

    fn cancel_session(&self, reason: &str) {
        let _ = self.transport.cancel_session_all(self.session_id, reason);
    }
}
