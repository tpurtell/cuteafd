//! `4+12` (2× RTX + 6 Sparks) and `0+16` (1× RTX + 6 Sparks) cluster execution plans,
//! static whole-head MoE ownership, optional Spark-distributed GQA attention head partitioning
//! (`spark_attn_heads > 0` per RFC §1.4 / §3), and quantized P2P/RDMA wire traffic budgeting.

use magi2_core::config::{NUM_HEADS_KV, NUM_HEADS_Q, NUM_MOE_HEADS};
use magi2_core::extent_plan::{DeviceRank, HeadAssignment};
use magi2_core::memory_ledger::{plan_waves, WaveSchedule, DEFAULT_WAVE_CAP};
use magi2_core::quant_attn::{AttentionPrecision, FP8_DEFAULT_BLOCK_SIZE};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum FabricError {
    #[error("invalid fabric topology: {0}")]
    InvalidTopology(String),
    #[error("fabric transport error: {0}")]
    Transport(String),
    #[error("fabric hardware unavailable (fail-closed): {0}")]
    HardwareUnavailable(String),
    #[error("extent/head assignment error: {0}")]
    Extent(#[from] magi2_core::ExtentPlanError),
    #[error("plan error: {0}")]
    Plan(#[from] magi2_core::PlanError),
    #[error("M2AF error: {0}")]
    M2af(#[from] magi2_core::M2afError),
    #[error("quantized attention error: {0}")]
    QuantAttn(#[from] magi2_core::QuantAttnError),
}

/// Complete runtime-configurable cluster topology for MAGI-2 AFD execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterTopology {
    /// Number of coordinator RTX GPUs (`1` or `2`). `2` enables Ulysses SP2 sequence parallelism.
    pub rtx_count: u8,
    /// Number of resident GB10 Spark workers (default `6`).
    pub spark_count: u8,
    /// Number of MoE heads statically owned on RTX (`4` for `4+12`, `0` for `0+16`).
    pub heads_rtx: u8,
    /// Optional number of attention Q heads offloaded to Sparks (must be a multiple of GQA group
    /// size `num_heads_q / num_heads_kv`, e.g. `0`, `16`, `24`, `32`, `48` for 64Q/8KV!).
    pub spark_attn_heads: u8,
    /// Runtime-configurable Q/K/V transport & attention precision (`Bf16 | Fp8E4m3 | Nvfp4`).
    pub attention_precision: AttentionPrecision,
    /// Aggregate MoE wave row cap `B` (default `8192`).
    pub wave_cap: u32,
}

impl ClusterTopology {
    /// Canonical `4+12` (`2× RTX + 6 Sparks`):
    /// - 4 MoE heads on `2× RTX` (2 heads/RTX: `part_0` on RTX0, `part_1` on RTX1)
    /// - 12 MoE heads on `6× Sparks` (2 heads/Spark: `part_2..part_7`, zero half-part split!)
    /// - Ulysses SP2 across `2× RTX`, plus optional Spark-distributed attention offload.
    pub fn rtx2_spark6_4plus12(
        attention_precision: AttentionPrecision,
        spark_attn_heads: u8,
    ) -> Self {
        Self {
            rtx_count: 2,
            spark_count: 6,
            heads_rtx: 4,
            spark_attn_heads,
            attention_precision,
            wave_cap: DEFAULT_WAVE_CAP,
        }
    }

    /// Canonical `0+16` (`1× RTX + 6 Sparks`):
    /// - 0 MoE heads on RTX, all 16 MoE heads on `6× Sparks` (`[3, 3, 3, 3, 2, 2]`)
    /// - Single-RTX sequence rank, plus optional Spark-distributed attention offload.
    pub fn rtx1_spark6_0plus16(
        attention_precision: AttentionPrecision,
        spark_attn_heads: u8,
    ) -> Self {
        Self {
            rtx_count: 1,
            spark_count: 6,
            heads_rtx: 0,
            spark_attn_heads,
            attention_precision,
            wave_cap: DEFAULT_WAVE_CAP,
        }
    }
}

/// Complete, disjoint assignment of all `num_heads_q` Q heads and `num_heads_kv` KV heads across
/// `Rtx(0..rtx_count)` (Ulysses SP2 head-sharded) and `Spark(0..spark_count)` (when `spark_attn_heads > 0`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttentionHeadAssignment {
    pub num_heads_q: usize,
    pub num_heads_kv: usize,
    pub rtx_q_heads: usize,
    pub spark_q_heads: usize,
    pub rank_q_heads: BTreeMap<DeviceRank, Vec<usize>>,
    pub rank_kv_heads: BTreeMap<DeviceRank, Vec<usize>>,
}

impl AttentionHeadAssignment {
    pub fn build(
        num_heads_q: usize,
        num_heads_kv: usize,
        rtx_count: u8,
        spark_count: u8,
        spark_attn_heads: u8,
    ) -> Result<Self, FabricError> {
        if !(1..=2).contains(&rtx_count) {
            return Err(FabricError::InvalidTopology(format!(
                "rtx_count={rtx_count} unsupported (expected 1 or 2)"
            )));
        }
        if num_heads_kv == 0 || num_heads_q == 0 || num_heads_q % num_heads_kv != 0 {
            return Err(FabricError::InvalidTopology(format!(
                "invalid GQA head counts q={num_heads_q}, kv={num_heads_kv}"
            )));
        }
        let group_size = num_heads_q / num_heads_kv;
        let spark_q = spark_attn_heads as usize;
        if spark_q > num_heads_q {
            return Err(FabricError::InvalidTopology(format!(
                "spark_attn_heads={spark_q} exceeds num_heads_q={num_heads_q}"
            )));
        }
        if spark_q % group_size != 0 {
            return Err(FabricError::InvalidTopology(format!(
                "spark_attn_heads={spark_q} must be a multiple of GQA group size {group_size}"
            )));
        }
        if spark_q > 0 && spark_count == 0 {
            return Err(FabricError::InvalidTopology(
                "spark_attn_heads > 0 requires spark_count >= 1".into(),
            ));
        }

        let rtx_q = num_heads_q - spark_q;
        let rtx_kv = rtx_q / group_size;
        let spark_kv = spark_q / group_size;

        if rtx_count == 2 && (rtx_kv % 2 != 0) {
            return Err(FabricError::InvalidTopology(format!(
                "remaining RTX KV groups ({rtx_kv}) must be even for 2x RTX Ulysses SP2 (spark_attn_heads={spark_q})"
            )));
        }

        let mut rank_q_heads: BTreeMap<DeviceRank, Vec<usize>> = BTreeMap::new();
        let mut rank_kv_heads: BTreeMap<DeviceRank, Vec<usize>> = BTreeMap::new();

        // Assign RTX GQA groups `[0..rtx_kv)` evenly across `Rtx(0..rtx_count)`
        let kv_per_rtx = rtx_kv / (rtx_count as usize);
        let mut kv_cursor = 0usize;
        for r in 0..rtx_count {
            let kvs: Vec<usize> = (kv_cursor..kv_cursor + kv_per_rtx).collect();
            let qs: Vec<usize> = kvs
                .iter()
                .flat_map(|&kv| kv * group_size..(kv + 1) * group_size)
                .collect();
            kv_cursor += kv_per_rtx;
            rank_kv_heads.insert(DeviceRank::Rtx(r), kvs);
            rank_q_heads.insert(DeviceRank::Rtx(r), qs);
        }

        // Assign Spark GQA groups `[rtx_kv..num_heads_kv)` by balanced quotient+remainder across Sparks
        if spark_count > 0 {
            let base = spark_kv / (spark_count as usize);
            let rem = spark_kv % (spark_count as usize);
            for s in 0..spark_count {
                let take = base + usize::from((s as usize) < rem);
                let kvs: Vec<usize> = (kv_cursor..kv_cursor + take).collect();
                let qs: Vec<usize> = kvs
                    .iter()
                    .flat_map(|&kv| kv * group_size..(kv + 1) * group_size)
                    .collect();
                kv_cursor += take;
                rank_kv_heads.insert(DeviceRank::Spark(s), kvs);
                rank_q_heads.insert(DeviceRank::Spark(s), qs);
            }
        }

        let plan = Self {
            num_heads_q,
            num_heads_kv,
            rtx_q_heads: rtx_q,
            spark_q_heads: spark_q,
            rank_q_heads,
            rank_kv_heads,
        };
        plan.validate()?;
        Ok(plan)
    }

    pub fn validate(&self) -> Result<(), FabricError> {
        let mut seen_q = BTreeSet::new();
        let mut seen_kv = BTreeSet::new();
        for qs in self.rank_q_heads.values() {
            for &q in qs {
                if q >= self.num_heads_q || !seen_q.insert(q) {
                    return Err(FabricError::InvalidTopology(format!(
                        "invalid or duplicate Q head {q}"
                    )));
                }
            }
        }
        for kvs in self.rank_kv_heads.values() {
            for &kv in kvs {
                if kv >= self.num_heads_kv || !seen_kv.insert(kv) {
                    return Err(FabricError::InvalidTopology(format!(
                        "invalid or duplicate KV head {kv}"
                    )));
                }
            }
        }
        if seen_q.len() != self.num_heads_q || seen_kv.len() != self.num_heads_kv {
            return Err(FabricError::InvalidTopology(format!(
                "incomplete attention coverage: got {}/{} Q and {}/{} KV",
                seen_q.len(),
                self.num_heads_q,
                seen_kv.len(),
                self.num_heads_kv
            )));
        }
        Ok(())
    }
}

/// Wire traffic summary for one layer under the chosen `AttentionPrecision` & head split.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireTrafficSummary {
    pub ulysses_p2p_bf16_bytes_per_layer: u64,
    pub ulysses_p2p_wire_bytes_per_layer: u64,
    pub spark_attn_rdma_bf16_bytes_per_layer: u64,
    pub spark_attn_rdma_wire_bytes_per_layer: u64,
    pub moe_roce_bytes_per_dir_per_layer: u64,
    pub moe_local_p2p_bytes_per_dir_per_layer: u64,
    pub attn_wire_compression_ratio: f64,
}

/// Complete validated execution plan combining Ulysses SP2 sequence/head sharding,
/// static whole-head MoE ownership (`4+12` / `0+16`), Spark-distributed attention offload,
/// and balanced wave scheduling.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionPlan {
    pub topology: ClusterTopology,
    pub num_moe_heads: usize,
    pub moe_assignment: HeadAssignment,
    pub attn_assignment: AttentionHeadAssignment,
    pub waves: WaveSchedule,
    pub valid_rows: usize,
    pub total_rows: usize,
    pub local_rows_per_rtx: usize,
    pub head_dim: usize,
    pub wire_summary: WireTrafficSummary,
}

impl ExecutionPlan {
    /// Builds a production `64Q/8KV`, `head_dim=128`, `16`-head MoE execution plan.
    pub fn build_full_magi2(
        topology: ClusterTopology,
        valid_rows: usize,
    ) -> Result<Self, FabricError> {
        Self::build(
            topology,
            valid_rows,
            NUM_HEADS_Q,
            NUM_HEADS_KV,
            128,
            NUM_MOE_HEADS,
        )
    }

    /// Builds a generalized execution plan supporting both full 482B (`64Q/8KV, 16 MoE heads`)
    /// and compact test geometries while preserving every `4+12` / `0+16` & SP2 invariant.
    pub fn build(
        topology: ClusterTopology,
        valid_rows: usize,
        num_heads_q: usize,
        num_heads_kv: usize,
        head_dim: usize,
        num_moe_heads: usize,
    ) -> Result<Self, FabricError> {
        if valid_rows == 0 {
            return Err(FabricError::InvalidTopology("valid_rows must be > 0".into()));
        }
        if num_moe_heads != NUM_MOE_HEADS {
            return Err(FabricError::InvalidTopology(format!(
                "ExecutionPlan requires {NUM_MOE_HEADS} global MoE heads (got {num_moe_heads})"
            )));
        }
        let moe_assignment = HeadAssignment::heterogeneous(
            topology.rtx_count,
            topology.heads_rtx,
            topology.spark_count,
        )?;
        let attn_assignment = AttentionHeadAssignment::build(
            num_heads_q,
            num_heads_kv,
            topology.rtx_count,
            topology.spark_count,
            topology.spark_attn_heads,
        )?;
        let waves = plan_waves(valid_rows as u64, topology.rtx_count, topology.wave_cap)?;
        let r = topology.rtx_count as usize;
        let total_rows = valid_rows.div_ceil(r) * r;
        let local_rows_per_rtx = total_rows / r;

        let fp8_blk = if head_dim % FP8_DEFAULT_BLOCK_SIZE == 0 {
            FP8_DEFAULT_BLOCK_SIZE
        } else {
            head_dim
        };

        // Ulysses SP2 P2P per layer (both RTX ranks exchange S/2 rows of peer's RTX Q/K/V + output):
        let (ulysses_bf16, ulysses_wire) = if topology.rtx_count == 2 && attn_assignment.rtx_q_heads > 0
        {
            let q_peer = attn_assignment.rtx_q_heads / 2;
            let kv_peer = (attn_assignment.rtx_q_heads / (num_heads_q / num_heads_kv)) / 2;
            // Forward sends Q_peer + K_peer + V_peer; inverse returns O_peer (q_peer heads), across 2 ranks:
            let heads_exchanged = 2 * (q_peer + 2 * kv_peer + q_peer);
            let bf16 = AttentionPrecision::Bf16.wire_bytes(
                local_rows_per_rtx,
                heads_exchanged,
                head_dim,
                fp8_blk,
            )?;
            let wire = topology.attention_precision.wire_bytes(
                local_rows_per_rtx,
                heads_exchanged,
                head_dim,
                fp8_blk,
            )?;
            (bf16, wire)
        } else {
            (0, 0)
        };

        // Spark-distributed attention RDMA per layer (Q + K + V out + O back for Spark-owned heads):
        let (spark_attn_bf16, spark_attn_wire) = if attn_assignment.spark_q_heads > 0 {
            let sq = attn_assignment.spark_q_heads;
            let skv = sq / (num_heads_q / num_heads_kv);
            let heads_rt = sq + 2 * skv + sq;
            let bf16 = AttentionPrecision::Bf16.wire_bytes(valid_rows, heads_rt, head_dim, fp8_blk)?;
            let wire = topology
                .attention_precision
                .wire_bytes(valid_rows, heads_rt, head_dim, fp8_blk)?;
            (bf16, wire)
        } else {
            (0, 0)
        };

        let moe_roce_bytes_per_dir_per_layer =
            (valid_rows as u64) * (moe_assignment.heads_spark as u64) * 1024;
        let moe_local_p2p_bytes_per_dir_per_layer = if topology.rtx_count == 2 {
            (valid_rows as u64) * (moe_assignment.heads_rtx as u64) * 512
        } else {
            0
        };
        let attn_wire_compression_ratio = topology
            .attention_precision
            .compression_vs_bf16(head_dim, fp8_blk);

        Ok(Self {
            topology,
            num_moe_heads,
            moe_assignment,
            attn_assignment,
            waves,
            valid_rows,
            total_rows,
            local_rows_per_rtx,
            head_dim,
            wire_summary: WireTrafficSummary {
                ulysses_p2p_bf16_bytes_per_layer: ulysses_bf16,
                ulysses_p2p_wire_bytes_per_layer: ulysses_wire,
                spark_attn_rdma_bf16_bytes_per_layer: spark_attn_bf16,
                spark_attn_rdma_wire_bytes_per_layer: spark_attn_wire,
                moe_roce_bytes_per_dir_per_layer,
                moe_local_p2p_bytes_per_dir_per_layer,
                attn_wire_compression_ratio,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_4plus12_and_0plus16_plans_and_spark_attn_offload() {
        // 1. 4+12 (2x RTX + 6 Sparks) with FP8 attention and 32 Spark-offloaded Q heads (4 KV groups)
        let topo_412 = ClusterTopology::rtx2_spark6_4plus12(AttentionPrecision::Fp8E4m3, 32);
        let plan_412 = ExecutionPlan::build_full_magi2(topo_412, 227_743).unwrap();
        assert_eq!(plan_412.moe_assignment.heads_rtx, 4);
        assert_eq!(plan_412.moe_assignment.heads_spark, 12);
        assert!(plan_412.moe_assignment.is_whole_part_aligned());
        assert_eq!(plan_412.moe_assignment.rank_heads[&DeviceRank::Rtx(0)], vec![0, 1]);
        assert_eq!(plan_412.moe_assignment.rank_heads[&DeviceRank::Rtx(1)], vec![2, 3]);
        for s in 0..6 {
            assert_eq!(plan_412.moe_assignment.rank_heads[&DeviceRank::Spark(s)].len(), 2);
        }
        // Attention: 32Q/4KV on 2x RTX (16Q/2KV per RTX) + 32Q/4KV on Sparks 0..3 (8Q/1KV each)
        assert_eq!(plan_412.attn_assignment.rank_q_heads[&DeviceRank::Rtx(0)].len(), 16);
        assert_eq!(plan_412.attn_assignment.rank_q_heads[&DeviceRank::Rtx(1)].len(), 16);
        assert_eq!(plan_412.attn_assignment.spark_q_heads, 32);
        // FP8 cuts Ulysses P2P & Spark RDMA attention volume nearly 2x!
        assert!(plan_412.wire_summary.attn_wire_compression_ratio > 1.93);
        assert!(
            plan_412.wire_summary.ulysses_p2p_wire_bytes_per_layer * 19
                < plan_412.wire_summary.ulysses_p2p_bf16_bytes_per_layer * 10
        );

        // 2. 0+16 (1x RTX + 6 Sparks) with NVFP4 attention and 48 Spark-offloaded Q heads (6 KV groups -> 1/Spark!)
        let topo_016 = ClusterTopology::rtx1_spark6_0plus16(AttentionPrecision::Nvfp4, 48);
        let plan_016 = ExecutionPlan::build_full_magi2(topo_016, 58_287).unwrap();
        assert_eq!(plan_016.moe_assignment.heads_rtx, 0);
        assert_eq!(plan_016.moe_assignment.heads_spark, 16);
        assert_eq!(plan_016.attn_assignment.rank_q_heads[&DeviceRank::Rtx(0)].len(), 16);
        for s in 0..6 {
            assert_eq!(plan_016.attn_assignment.rank_q_heads[&DeviceRank::Spark(s)].len(), 8);
            assert_eq!(plan_016.attn_assignment.rank_kv_heads[&DeviceRank::Spark(s)].len(), 1);
        }
        assert!(plan_016.wire_summary.attn_wire_compression_ratio > 3.35);
    }
}
