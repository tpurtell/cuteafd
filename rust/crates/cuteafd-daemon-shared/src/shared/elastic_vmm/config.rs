//! Opt-in elastic VMM launch configuration (`#1290` Track 5, RFC §4).
//!
//! Default `enabled == false` (`ELASTIC_VMM=off`): zero overhead, Track 1 static carveout
//! unchanged, and `RefPagePool` keeps its unmodified LIFO behavior.

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const DEFAULT_ELASTIC_VMM_SLAB_MIB: usize = 16;
pub const MIN_ELASTIC_VMM_SLAB_MIB: usize = 16;
pub const DEFAULT_SIDECAR_PREFIX_FLOOR: f64 = 0.25;
pub const MIN_SIDECAR_PREFIX_FLOOR: f64 = 0.05;
pub const MAX_SIDECAR_PREFIX_FLOOR: f64 = 0.80;
pub const DEFAULT_SIDECAR_STAGE_TIMEOUT_MS: u64 = 2_000;
pub const DEFAULT_VOICE_STAGE_TIMEOUT_MS: u64 = 500;
pub const MIN_SIDECAR_STAGE_TIMEOUT_MS: u64 = 50;
pub const MAX_SIDECAR_STAGE_TIMEOUT_MS: u64 = 30_000;
pub const DEFAULT_ELASTIC_VMM_MIN_DWELL_MS: u64 = 5_000;
pub const MIN_ELASTIC_VMM_MIN_DWELL_MS: u64 = 500;
pub const MAX_ELASTIC_VMM_MIN_DWELL_MS: u64 = 300_000;
pub const DEFAULT_ELASTIC_VMM_IDLE_EVICT_MS: u64 = 60_000;
pub const MIN_NONZERO_ELASTIC_VMM_IDLE_EVICT_MS: u64 = 1_000;

#[derive(Debug, Error, Clone, PartialEq)]
pub enum ElasticVmmConfigError {
    #[error("ELASTIC_VMM_SLAB_MIB={0} refused: minimum supported slab size is 16 MiB (Track 2 proved 2 MiB is 6-8x slower) and must be a multiple of 16 MiB")]
    InvalidSlabMib(usize),
    #[error("SIDECAR_PREFIX_FLOOR={0} must be finite and within 0.05..=0.80")]
    InvalidPrefixFloor(f64),
    #[error("SIDECAR_STAGE_TIMEOUT_MS={0} must be within 50..=30000 ms")]
    InvalidStageTimeoutMs(u64),
    #[error("SIDECAR_VOICE_STAGE_TIMEOUT_MS={0} must be within 50..=30000 ms")]
    InvalidVoiceStageTimeoutMs(u64),
    #[error("ELASTIC_VMM_MIN_DWELL_MS={0} must be within 500..=300000 ms")]
    InvalidMinDwellMs(u64),
    #[error("ELASTIC_VMM_IDLE_EVICT_MS={0} must be 0 (hold) or >= 1000 ms")]
    InvalidIdleEvictMs(u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ElasticVmmConfig {
    /// Opt-in master toggle (`ELASTIC_VMM=off` by default).
    pub enabled: bool,
    /// Physical slab & dummy handle size in MiB (16 default; refuses < 16).
    pub slab_mib: usize,
    /// Minimum primary KV pool fraction protected from cold prefix eviction during sidecar wake.
    pub prefix_floor: f64,
    /// Bounded wait for `LFM3` cold wake before fail-closed HTTP `503`.
    pub stage_timeout_ms: u64,
    /// Bounded wait for realtime voice (`ASR`/`TTS`) cold wake before `sidecar_busy`.
    pub voice_stage_timeout_ms: u64,
    /// Minimum dwell time before idle/LRU eviction (always overridden by urgent primary KV).
    pub min_dwell_ms: u64,
    /// Idle timeout before proactively returning slabs to primary KV (`0` = hold).
    pub idle_evict_ms: u64,
}

impl Default for ElasticVmmConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            slab_mib: DEFAULT_ELASTIC_VMM_SLAB_MIB,
            prefix_floor: DEFAULT_SIDECAR_PREFIX_FLOOR,
            stage_timeout_ms: DEFAULT_SIDECAR_STAGE_TIMEOUT_MS,
            voice_stage_timeout_ms: DEFAULT_VOICE_STAGE_TIMEOUT_MS,
            min_dwell_ms: DEFAULT_ELASTIC_VMM_MIN_DWELL_MS,
            idle_evict_ms: DEFAULT_ELASTIC_VMM_IDLE_EVICT_MS,
        }
    }
}

impl ElasticVmmConfig {
    pub fn slab_bytes(&self) -> usize {
        self.slab_mib.saturating_mul(1 << 20)
    }

    pub fn validate(&self) -> Result<(), ElasticVmmConfigError> {
        if !self.enabled {
            return Ok(());
        }
        if self.slab_mib < MIN_ELASTIC_VMM_SLAB_MIB
            || self.slab_mib % MIN_ELASTIC_VMM_SLAB_MIB != 0
        {
            return Err(ElasticVmmConfigError::InvalidSlabMib(self.slab_mib));
        }
        if !self.prefix_floor.is_finite()
            || !(MIN_SIDECAR_PREFIX_FLOOR..=MAX_SIDECAR_PREFIX_FLOOR).contains(&self.prefix_floor)
        {
            return Err(ElasticVmmConfigError::InvalidPrefixFloor(self.prefix_floor));
        }
        if !(MIN_SIDECAR_STAGE_TIMEOUT_MS..=MAX_SIDECAR_STAGE_TIMEOUT_MS)
            .contains(&self.stage_timeout_ms)
        {
            return Err(ElasticVmmConfigError::InvalidStageTimeoutMs(
                self.stage_timeout_ms,
            ));
        }
        if !(MIN_SIDECAR_STAGE_TIMEOUT_MS..=MAX_SIDECAR_STAGE_TIMEOUT_MS)
            .contains(&self.voice_stage_timeout_ms)
        {
            return Err(ElasticVmmConfigError::InvalidVoiceStageTimeoutMs(
                self.voice_stage_timeout_ms,
            ));
        }
        if !(MIN_ELASTIC_VMM_MIN_DWELL_MS..=MAX_ELASTIC_VMM_MIN_DWELL_MS)
            .contains(&self.min_dwell_ms)
        {
            return Err(ElasticVmmConfigError::InvalidMinDwellMs(self.min_dwell_ms));
        }
        if self.idle_evict_ms != 0 && self.idle_evict_ms < MIN_NONZERO_ELASTIC_VMM_IDLE_EVICT_MS {
            return Err(ElasticVmmConfigError::InvalidIdleEvictMs(
                self.idle_evict_ms,
            ));
        }
        Ok(())
    }
}
