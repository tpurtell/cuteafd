//! Typed physical device measurements and attestation receipts for `QwenMoe` admission.
//!
//! Every receipt is bound fail-closed to the exact `Shape`, physical device location,
//! sampled pre-weight `Budget`, and verified `ProgramKit` role `manifest_sha256` /
//! `library_sha256`. Absent, mismatched, zero, or forecast receipts never discharge an
//! `Unqualified` gap, keeping `Study::into_admission()` fail-closed on unmeasured hardware.
use super::{expert::RoleIdentity, MountMode, Shape};
use crate::placement::{
    graph_reserve::WorkingSet,
    planner::{Baseline, Budget, Location, Phase},
};
use std::collections::{BTreeMap, BTreeSet};

/// Measured pre-weight context and loaded-module occupancy on one coordinator RTX GPU.
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct DeviceResidencyReceipt {
    pub physical_bytes: u64,
    pub free_before_weights_bytes: u64,
    pub occupied_context_and_modules_bytes: u64,
    /// Additional module code not yet reflected in `free_before_weights_bytes`, if any.
    #[serde(default)]
    pub pending_code_bytes: u64,
    pub sm: u32,
    pub manifest_sha256: String,
    pub library_sha256: String,
}

impl DeviceResidencyReceipt {
    pub fn validates_coordinator(&self, budget: Option<&Budget>, role: &RoleIdentity) -> bool {
        let Some(budget) = budget else { return false };
        let Baseline::Sampled { free, phase: Phase::Load, .. } = budget.baseline else {
            return false;
        };
        self.sm == 120
            && self.physical_bytes > 0
            && self.occupied_context_and_modules_bytes > 0
            && self.free_before_weights_bytes <= self.physical_bytes
            && self.physical_bytes.checked_sub(self.free_before_weights_bytes)
                == Some(self.occupied_context_and_modules_bytes)
            && budget.physical_bytes == self.physical_bytes
            && free == self.free_before_weights_bytes
            && self.manifest_sha256 == role.manifest_sha256
            && self.library_sha256 == role.library_sha256
    }
}

/// Measured load-phase upload staging peak on one coordinator RTX GPU.
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct UploadStagingReceipt {
    pub mount_mode: MountMode,
    pub measured_pinned_bytes: u64,
    #[serde(default)]
    pub measured_device_bytes: u64,
    pub manifest_sha256: String,
    pub library_sha256: String,
}

impl UploadStagingReceipt {
    pub fn validates(&self, mode: MountMode, budget_pinned_bound: u64, role: &RoleIdentity) -> bool {
        self.mount_mode == mode
            && self.measured_pinned_bytes > 0
            && self.measured_pinned_bytes <= budget_pinned_bound
            && self.manifest_sha256 == role.manifest_sha256
            && self.library_sha256 == role.library_sha256
    }
}

/// Measured physical slot schedule and per-rank step/router/activation workspace peak.
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct SlotScheduleReceipt {
    pub rtx: usize,
    pub sparks: usize,
    pub prefill_rows: usize,
    pub separate_prefill_slot: bool,
    pub mtp: bool,
    /// Measured peak workspace bytes per RTX rank (`0..rtx`), reconciled against the recipe's
    /// typed slot planes + scratch owners.
    pub measured_workspace_bytes: BTreeMap<usize, u64>,
    pub verified_router_sampler_ranks: BTreeSet<usize>,
    pub verified_activation_workspace_ranks: BTreeSet<usize>,
    pub mtp_verified: bool,
    pub manifest_sha256: String,
    pub library_sha256: String,
    pub core_receipt_sha256: String,
}

impl SlotScheduleReceipt {
    pub fn matches_shape(
        &self,
        shape: &Shape,
        role: &RoleIdentity,
        core_receipt_sha256: &str,
        expected_rank_workspace_bounds: &BTreeMap<usize, u64>,
    ) -> bool {
        if self.rtx != shape.rtx
            || self.sparks != shape.sparks
            || self.prefill_rows != shape.prefill_rows
            || self.separate_prefill_slot != shape.separate_prefill_slot
            || self.mtp != shape.mtp
            || self.manifest_sha256 != role.manifest_sha256
            || self.library_sha256 != role.library_sha256
            || self.core_receipt_sha256 != core_receipt_sha256
        {
            return false;
        }
        (0..shape.rtx).all(|rank| {
            let Some(&measured) = self.measured_workspace_bytes.get(&rank) else {
                return false;
            };
            let Some(&bound) = expected_rank_workspace_bounds.get(&rank) else {
                return false;
            };
            measured > 0 && measured <= bound
        })
    }
}

/// Measured mount/push staging concurrency across coordinator host and active Spark ranks.
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct MountConcurrencyReceipt {
    pub mount_mode: MountMode,
    pub rtx: usize,
    pub sparks: usize,
    pub max_concurrent_mounts: usize,
    pub measured_host_staging_bytes: u64,
    pub measured_pinned_staging_bytes: u64,
    pub manifest_sha256: String,
}

impl MountConcurrencyReceipt {
    pub fn validates(
        &self,
        shape: &Shape,
        host_bound: u64,
        pinned_bound: u64,
        role: &RoleIdentity,
    ) -> bool {
        self.mount_mode == shape.mount_mode
            && self.rtx == shape.rtx
            && self.sparks == shape.sparks
            && self.max_concurrent_mounts >= 1
            && self.measured_host_staging_bytes <= host_bound
            && self.measured_pinned_staging_bytes <= pinned_bound
            && (host_bound == 0 || self.measured_host_staging_bytes > 0)
            && (pinned_bound == 0 || self.measured_pinned_staging_bytes > 0)
            && self.manifest_sha256 == role.manifest_sha256
    }
}

/// Measured graph working set on one device (consumed by the shared `graph_reserve` rule).
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct GraphWorkingSetReceipt {
    pub rtx: usize,
    pub sparks: usize,
    pub prefill_rows: usize,
    pub mtp: bool,
    pub w1_bytes: u64,
    pub step_growth_bytes: u64,
    pub capture_growth_bytes: u64,
    pub manifest_sha256: String,
    pub library_sha256: String,
}

impl GraphWorkingSetReceipt {
    pub fn working_set(&self) -> WorkingSet {
        WorkingSet {
            w1: self.w1_bytes,
            step_growth: self.step_growth_bytes,
            capture_growth: self.capture_growth_bytes,
        }
    }

    pub fn validates(&self, shape: &Shape, role: &RoleIdentity) -> bool {
        self.rtx == shape.rtx
            && self.sparks == shape.sparks
            && self.prefill_rows == shape.prefill_rows
            && self.mtp == shape.mtp
            && self.w1_bytes > 0
            && self.capture_growth_bytes > 0
            && self.manifest_sha256 == role.manifest_sha256
            && self.library_sha256 == role.library_sha256
    }
}

/// Measured device-side transfer slot & completion bytes on one location.
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct TransferReceipt {
    pub rtx: usize,
    pub sparks: usize,
    pub prefill_rows: usize,
    pub measured_bytes: u64,
    pub manifest_sha256: String,
    pub library_sha256: String,
}

impl TransferReceipt {
    pub fn validates(&self, shape: &Shape, contract_bound: u64, role: &RoleIdentity) -> bool {
        self.rtx == shape.rtx
            && self.sparks == shape.sparks
            && self.prefill_rows == shape.prefill_rows
            && self.measured_bytes > 0
            && self.measured_bytes <= contract_bound
            && self.manifest_sha256 == role.manifest_sha256
            && self.library_sha256 == role.library_sha256
    }
}

/// Physical attestation and pre-weight residency measurement of one Spark rank.
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct SparkRankReceipt {
    pub rank: usize,
    pub world: usize,
    pub sm: u32,
    pub physical_bytes: u64,
    pub free_before_weights_bytes: u64,
    pub occupied_context_and_modules_bytes: u64,
    pub manifest_sha256: String,
    pub library_sha256: String,
}

impl SparkRankReceipt {
    pub fn validates(
        &self,
        expected_rank: usize,
        expected_world: usize,
        budget: Option<&Budget>,
        spark_role: Option<&RoleIdentity>,
    ) -> bool {
        let (Some(budget), Some(role)) = (budget, spark_role) else {
            return false;
        };
        let Baseline::Sampled { free, phase: Phase::Load, .. } = budget.baseline else {
            return false;
        };
        self.rank == expected_rank
            && self.world == expected_world
            && self.sm == 121
            && self.physical_bytes > 0
            && self.occupied_context_and_modules_bytes > 0
            && self.free_before_weights_bytes <= self.physical_bytes
            && self.physical_bytes.checked_sub(self.free_before_weights_bytes)
                == Some(self.occupied_context_and_modules_bytes)
            && budget.physical_bytes == self.physical_bytes
            && free == self.free_before_weights_bytes
            && self.manifest_sha256 == role.manifest_sha256
            && self.library_sha256 == role.library_sha256
    }
}

/// Device-measured qualification receipt for the bundled 2048-width Qwen4 MoE vision tower (#779).
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct VisionQualificationReceipt {
    pub location: Location,
    pub output_width: usize,
    pub measured_weights_bytes: u64,
    pub measured_scratch_bytes: u64,
    pub merger_and_positions_verified: bool,
    pub library_sha256: String,
}

impl VisionQualificationReceipt {
    pub fn validates(
        &self,
        expected_location: Location,
        expected_weights: u64,
        expected_scratch: u64,
        owner_role: Option<&RoleIdentity>,
    ) -> bool {
        let Some(role) = owner_role else { return false };
        self.location == expected_location
            && self.output_width == 2048
            && self.measured_weights_bytes == expected_weights
            && self.measured_scratch_bytes == expected_scratch
            && self.merger_and_positions_verified
            && self.library_sha256 == role.library_sha256
    }
}

/// Complete set of optional physical device measurements supplied to `QwenMoe`.
///
/// The default (`PhysicalReceipts::unmeasured()`) contains zero measurements and causes
/// `QwenMoe::admit()` to report every physical gap in `Study::unqualified()` and refuse
/// `Study::into_admission()`.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct PhysicalReceipts {
    #[serde(default)]
    pub coordinator_residency: BTreeMap<usize, DeviceResidencyReceipt>,
    #[serde(default)]
    pub coordinator_upload_staging: BTreeMap<usize, UploadStagingReceipt>,
    #[serde(default)]
    pub slot_schedule: Option<SlotScheduleReceipt>,
    #[serde(default)]
    pub mount_concurrency: Option<MountConcurrencyReceipt>,
    #[serde(default)]
    pub graph_working_sets: BTreeMap<Location, GraphWorkingSetReceipt>,
    #[serde(default)]
    pub transfers: BTreeMap<Location, TransferReceipt>,
    #[serde(default)]
    pub spark_attestations: BTreeMap<usize, SparkRankReceipt>,
    #[serde(default)]
    pub vision: Option<VisionQualificationReceipt>,
}

impl PhysicalReceipts {
    pub fn unmeasured() -> Self {
        Self::default()
    }
}
