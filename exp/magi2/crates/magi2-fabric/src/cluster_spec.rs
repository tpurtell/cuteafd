//! Cluster specification (`--cluster-spec`) for `raptor` (`2× RTX PRO 6000` + `6× GB10 Sparks`)
//! and custom MAGI-2 AFD topologies.

use crate::topology::{ClusterTopology, FabricError};
use magi2_core::memory_ledger::{
    CompanionMode, WorkloadSpec, DEFAULT_RTX_USABLE_BYTES, DEFAULT_SPARK_USABLE_BYTES,
    DEFAULT_WAVE_CAP, GIB,
};
use magi2_core::quant_attn::AttentionPrecision;
use magi2_dit::cuda_runtime::CudaMagi2BackendConfig;
use magi2_dit::weight_arena::{ClusterArenaRequest, DEFAULT_HF_MAGI2_HUB_DIR};
use magi2_transport::M2afTransportMode;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RtxNodeSpec {
    pub rank: u8,
    pub host: String,
    pub device_id: i32,
    #[serde(default = "default_rtx_usable_gib")]
    pub usable_gib: u64,
    #[serde(default = "default_rtx_sm")]
    pub target_sm: i32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparkNodeSpec {
    pub rank: u8,
    pub host: String,
    /// `host:port` endpoint where `magi2-sparkd` listens for `M2AF`/`M2AT`/`M2AC`.
    pub endpoint: String,
    #[serde(default)]
    pub rdma_device: Option<String>,
    #[serde(default)]
    pub device_id: i32,
    #[serde(default = "default_spark_usable_gib")]
    pub usable_gib: u64,
    #[serde(default = "default_spark_sm")]
    pub target_sm: i32,
}

fn default_rtx_usable_gib() -> u64 {
    DEFAULT_RTX_USABLE_BYTES / GIB
}
fn default_spark_usable_gib() -> u64 {
    DEFAULT_SPARK_USABLE_BYTES / GIB
}
fn default_rtx_sm() -> i32 {
    120
}
fn default_spark_sm() -> i32 {
    121
}
fn default_heads_rtx() -> u8 {
    4
}
fn default_wave_cap() -> u32 {
    DEFAULT_WAVE_CAP
}
fn default_transport_mode() -> M2afTransportMode {
    M2afTransportMode::Auto
}
fn default_attention_precision() -> AttentionPrecision {
    AttentionPrecision::Bf16
}
fn default_companion_mode() -> CompanionMode {
    CompanionMode::Spark0And1
}

/// Complete declarative cluster configuration loaded via `--cluster-spec <path.json>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterSpec {
    pub name: String,
    pub model_dir: PathBuf,
    #[serde(default)]
    pub programs_dir: Option<PathBuf>,
    #[serde(default)]
    pub companion_endpoint: Option<String>,
    #[serde(default = "default_companion_mode")]
    pub companion_mode: CompanionMode,
    #[serde(default = "default_transport_mode")]
    pub transport_mode: M2afTransportMode,
    #[serde(default = "default_heads_rtx")]
    pub heads_rtx: u8,
    #[serde(default)]
    pub spark_attn_heads: u8,
    #[serde(default = "default_attention_precision")]
    pub attention_precision: AttentionPrecision,
    #[serde(default = "default_wave_cap")]
    pub wave_cap: u32,
    #[serde(default)]
    pub omit_unused_rtx_routers: bool,
    pub rtx_nodes: Vec<RtxNodeSpec>,
    pub spark_nodes: Vec<SparkNodeSpec>,
}

impl ClusterSpec {
    /// Canonical `raptor` cluster preset: `2× RTX PRO 6000 (96 GiB, SM120)` +
    /// `6× GB10 Sparks (121 GiB, SM121)` with `4+12` whole-part NVFP4 MoE ownership and
    /// `M2CP` companion on `spark0:7799`.
    pub fn raptor_default() -> Self {
        Self {
            name: "raptor-2rtx-6sparks-4plus12".into(),
            model_dir: PathBuf::from(DEFAULT_HF_MAGI2_HUB_DIR),
            programs_dir: None,
            companion_endpoint: Some("tcp://spark0:7799".into()),
            companion_mode: CompanionMode::Spark0And1,
            transport_mode: M2afTransportMode::Auto,
            heads_rtx: 4,
            spark_attn_heads: 0,
            attention_precision: AttentionPrecision::Bf16,
            wave_cap: DEFAULT_WAVE_CAP,
            omit_unused_rtx_routers: false,
            rtx_nodes: vec![
                RtxNodeSpec {
                    rank: 0,
                    host: "raptor".into(),
                    device_id: 0,
                    usable_gib: 96,
                    target_sm: 120,
                },
                RtxNodeSpec {
                    rank: 1,
                    host: "raptor".into(),
                    device_id: 1,
                    usable_gib: 96,
                    target_sm: 120,
                },
            ],
            spark_nodes: (0..6u8)
                .map(|s| SparkNodeSpec {
                    rank: s,
                    host: format!("spark{s}"),
                    endpoint: format!("spark{s}:{}", 9100 + u16::from(s)),
                    rdma_device: Some("mlx5_0".into()),
                    device_id: 0,
                    usable_gib: 121,
                    target_sm: 121,
                })
                .collect(),
        }
    }

    pub fn from_json_file(path: &Path) -> Result<Self, FabricError> {
        let raw = fs::read_to_string(path).map_err(|e| {
            FabricError::InvalidTopology(format!("read cluster spec {}: {e}", path.display()))
        })?;
        let spec: Self = serde_json::from_str(&raw).map_err(|e| {
            FabricError::InvalidTopology(format!("parse cluster spec {}: {e}", path.display()))
        })?;
        spec.validate()?;
        Ok(spec)
    }

    pub fn validate(&self) -> Result<(), FabricError> {
        if !(1..=2).contains(&self.rtx_nodes.len()) {
            return Err(FabricError::InvalidTopology(format!(
                "cluster spec rtx_nodes len {} unsupported (expected 1 or 2)",
                self.rtx_nodes.len()
            )));
        }
        let mut rtx_ranks = BTreeSet::new();
        for n in &self.rtx_nodes {
            if usize::from(n.rank) >= self.rtx_nodes.len() || !rtx_ranks.insert(n.rank) {
                return Err(FabricError::InvalidTopology(format!(
                    "invalid or duplicate rtx rank {}",
                    n.rank
                )));
            }
        }
        let mut spark_ranks = BTreeSet::new();
        for s in &self.spark_nodes {
            if usize::from(s.rank) >= self.spark_nodes.len() || !spark_ranks.insert(s.rank) {
                return Err(FabricError::InvalidTopology(format!(
                    "invalid or duplicate spark rank {}",
                    s.rank
                )));
            }
            if s.endpoint.trim().is_empty() {
                return Err(FabricError::InvalidTopology(format!(
                    "spark{} has empty endpoint",
                    s.rank
                )));
            }
        }
        if self.wave_cap == 0 || self.wave_cap > 16_384 {
            return Err(FabricError::InvalidTopology(format!(
                "wave_cap {} outside 1..=16384",
                self.wave_cap
            )));
        }
        // Validate head & attention assignment invariants early!
        let _ = magi2_core::extent_plan::HeadAssignment::heterogeneous(
            self.rtx_nodes.len() as u8,
            self.heads_rtx,
            self.spark_nodes.len() as u8,
        )?;
        let _ = crate::topology::AttentionHeadAssignment::build(
            64,
            8,
            self.rtx_nodes.len() as u8,
            self.spark_nodes.len() as u8,
            self.spark_attn_heads,
        )?;
        Ok(())
    }

    pub fn to_topology(&self) -> ClusterTopology {
        ClusterTopology {
            rtx_count: self.rtx_nodes.len() as u8,
            spark_count: self.spark_nodes.len() as u8,
            heads_rtx: self.heads_rtx,
            spark_attn_heads: self.spark_attn_heads,
            attention_precision: self.attention_precision,
            wave_cap: self.wave_cap,
        }
    }

    pub fn to_arena_request(&self, workload: WorkloadSpec) -> ClusterArenaRequest {
        let min_rtx_bytes = self
            .rtx_nodes
            .iter()
            .map(|n| n.usable_gib * GIB)
            .min()
            .unwrap_or(DEFAULT_RTX_USABLE_BYTES);
        let min_spark_bytes = self
            .spark_nodes
            .iter()
            .map(|n| n.usable_gib * GIB)
            .min()
            .unwrap_or(DEFAULT_SPARK_USABLE_BYTES);
        ClusterArenaRequest {
            rtx_count: self.rtx_nodes.len() as u8,
            spark_count: self.spark_nodes.len() as u8,
            heads_rtx: self.heads_rtx,
            spark_attn_heads: self.spark_attn_heads,
            omit_unused_rtx_routers: self.omit_unused_rtx_routers,
            companion_mode: self.companion_mode,
            workload,
            wave_cap: self.wave_cap,
            rtx_usable_bytes: min_rtx_bytes,
            spark_usable_bytes: min_spark_bytes,
        }
    }

    pub fn rtx_device_ids(&self) -> Vec<i32> {
        let mut nodes = self.rtx_nodes.clone();
        nodes.sort_by_key(|n| n.rank);
        nodes.into_iter().map(|n| n.device_id).collect()
    }

    pub fn spark_endpoint_map(&self) -> BTreeMap<u8, String> {
        self.spark_nodes
            .iter()
            .map(|s| (s.rank, s.endpoint.clone()))
            .collect()
    }

    pub fn spark_endpoints_ordered(&self) -> Vec<String> {
        self.spark_endpoint_map().into_values().collect()
    }

    pub fn to_cuda_backend_config(&self) -> Result<CudaMagi2BackendConfig, FabricError> {
        self.validate()?;
        let programs_dir = self.programs_dir.clone().ok_or_else(|| {
            FabricError::HardwareUnavailable(
                "cluster spec programs_dir is required for CUDA MoE cubin execution".into(),
            )
        })?;
        let target_sm = self.rtx_nodes.first().map(|n| n.target_sm).unwrap_or(120);
        Ok(CudaMagi2BackendConfig {
            model_dir: self.model_dir.clone(),
            programs_dir,
            rtx_devices: self.rtx_device_ids(),
            spark_endpoints: self.spark_endpoints_ordered(),
            rtx_count: self.rtx_nodes.len() as u8,
            spark_count: self.spark_nodes.len() as u8,
            heads_rtx: self.heads_rtx,
            spark_attn_heads: self.spark_attn_heads,
            attention_precision: self.attention_precision,
            wave_cap: self.wave_cap,
            target_sm,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raptor_default_cluster_spec_roundtrips_json_and_validates() {
        let spec = ClusterSpec::raptor_default();
        spec.validate().unwrap();
        assert_eq!(spec.rtx_nodes.len(), 2);
        assert_eq!(spec.spark_nodes.len(), 6);
        assert_eq!(spec.heads_rtx, 4);
        assert_eq!(spec.attention_precision, AttentionPrecision::Bf16);
        assert_eq!(spec.rtx_device_ids(), vec![0, 1]);
        assert_eq!(spec.spark_endpoints_ordered().len(), 6);

        let json = serde_json::to_string_pretty(&spec).unwrap();
        let tmp = tempfile::NamedTempFile::new().unwrap();
        fs::write(tmp.path(), &json).unwrap();
        let loaded = ClusterSpec::from_json_file(tmp.path()).unwrap();
        assert_eq!(loaded, spec);
    }
}
