//! `2× RTX` Ulysses SP2 + `4+12` / `0+16` Static Whole-Head Ownership + Optional Spark-Distributed
//! Attention Offload (`spark_attn_heads > 0`) & Quantized Wire Fabric (`Bf16 | Fp8E4m3 | Nvfp4`).
//!
//! Strictly isolated under `exp/magi2/crates/magi2-fabric/`.

pub mod runtime;
pub mod topology;
pub mod transport;
pub mod wire_codec;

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
