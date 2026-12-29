//! `2× RTX` Ulysses SP2 (`cudaMemcpyPeerAsync` P2P) + `4+12` / `0+16` Static Whole-Head Ownership
//! + Live Framed TCP / RoCE `M2AF` Spark Workers + Optional Spark-Distributed Attention Offload
//! (`spark_attn_heads > 0`) & Quantized Wire Fabric (`Bf16 | Fp8E4m3 | Nvfp4`).
//!
//! Strictly isolated under `exp/magi2/crates/magi2-fabric/`.

pub mod cluster_spec;
pub mod network_fabric;
pub mod p2p;
pub mod runtime;
pub mod topology;
pub mod transport;
pub mod wire_codec;

pub use cluster_spec::{ClusterSpec, RtxNodeSpec, SparkNodeSpec};
pub use network_fabric::{
    execute_spark_attention_wire_request, MockComputeSparkHandler, NetworkFabricTransport,
    NetworkedCudaFabricBridge, NetworkedSparkAttentionExecutor, NetworkedSparkMoEExecutor,
    SparkAttentionWireEnvelope,
};
pub use p2p::{CudaP2pPeerPair, CudaP2pUlyssesTransport, P2pTransportMode};
pub use runtime::{
    DistributedAttentionExecutor, DistributedMoEExecutor, OwnedMoEHeadBank,
};
pub use topology::{
    AttentionHeadAssignment, ClusterTopology, ExecutionPlan, FabricError, WireTrafficSummary,
};
pub use transport::{
    FabricTelemetry, FabricTransport, FailClosedHardwareFabric, MockFabricTransport,
    WaveWireHeader,
};
pub use wire_codec::{
    decode_wire_packet, decode_wire_packet_smooth_k, encode_wire_packet, WirePacket,
};
