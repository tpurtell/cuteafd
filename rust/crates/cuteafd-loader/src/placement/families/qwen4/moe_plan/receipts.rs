//! Typed physical device measurements and attestation receipts for `QwenMoe` admission.
//!
//! Every receipt is bound fail-closed to the exact `Shape` (including `kv_format` and
//! `decode_rows`), physical device location, sampled pre-weight `Phase::Load` `Budget`,
//! verified `ProgramKit` role `manifest_sha256` / `library_sha256` / `receipt_sha256` /
//! `core_receipt_sha256`, non-empty hardware provenance, and a canonical `content_sha256`
//! digest (`qwen4moe.physical-receipts.v1`). Absent, mismatched, tampered, zero, or
//! forecast receipts never discharge an `Unqualified` gap, keeping `Study::into_admission()`
//! fail-closed on unmeasured hardware.
use super::{
    core::CorePrograms,
    expert::{ExpertPrograms, RoleIdentity},
    MountMode, Shape, DECODE_ROWS,
};
use crate::placement::{
    graph_reserve::WorkingSet,
    planner::{Baseline, Budget, Device, Domain, Location, Phase},
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::GqaRowServingLayout;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

/// Versioned wire schema for source-bound Qwen4 MoE physical measurement receipts.
pub const PHYSICAL_RECEIPTS_SCHEMA_V1: &str = "qwen4moe.physical-receipts.v1";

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
    pub decode_rows: usize,
    pub separate_prefill_slot: bool,
    pub mtp: bool,
    pub kv_format: GqaRowServingLayout,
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
            || self.decode_rows != shape.decode_rows
            || self.separate_prefill_slot != shape.separate_prefill_slot
            || self.mtp != shape.mtp
            || self.kv_format != shape.kv_format
            || self.measured_workspace_bytes.len() != shape.rtx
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
    pub decode_rows: usize,
    pub mtp: bool,
    pub kv_format: GqaRowServingLayout,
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
            && self.decode_rows == shape.decode_rows
            && self.mtp == shape.mtp
            && self.kv_format == shape.kv_format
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
    pub decode_rows: usize,
    pub measured_bytes: u64,
    pub manifest_sha256: String,
    pub library_sha256: String,
}

impl TransferReceipt {
    pub fn validates(&self, shape: &Shape, contract_bound: u64, role: &RoleIdentity) -> bool {
        self.rtx == shape.rtx
            && self.sparks == shape.sparks
            && self.prefill_rows == shape.prefill_rows
            && self.decode_rows == shape.decode_rows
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

/// Hardware provenance recorded alongside a physical measurement witness.
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct MeasurementProvenance {
    /// Canonical 40-hex lowercase git commit SHA of the engine that produced this witness.
    pub engine_commit_sha: String,
    /// Fingerprint of the exact checkpoint view opened by the measuring engine.
    pub checkpoint_fingerprint: String,
    /// Physical coordinator GPU device identifiers/UUIDs in rank order (`0..shape.rtx`).
    pub coordinator_device_uuids: Vec<String>,
    /// Physical Spark device identifiers/UUIDs in rank order (`0..shape.sparks`).
    #[serde(default)]
    pub spark_device_uuids: Vec<String>,
    /// RFC-3339 timestamp when hardware qualification captured this witness.
    pub measured_at: String,
    /// Non-empty, non-placeholder measurement session identifier.
    pub session_id: String,
}

impl MeasurementProvenance {
    /// Compare against independent live runtime identity, not fields copied back
    /// from a receipt file. Physical load baselines are session-local; a new
    /// process must measure its own pre-weight budgets and owner evidence.
    pub fn validate_runtime(&self, actual: &Self) -> Result<()> {
        ensure!(self.engine_commit_sha == actual.engine_commit_sha, "physical receipts engine source mismatch");
        ensure!(self.checkpoint_fingerprint == actual.checkpoint_fingerprint, "physical receipts checkpoint identity mismatch");
        ensure!(self.coordinator_device_uuids == actual.coordinator_device_uuids, "physical receipts coordinator rank identity mismatch");
        ensure!(self.spark_device_uuids == actual.spark_device_uuids, "physical receipts Spark rank identity mismatch");
        ensure!(self.session_id == actual.session_id, "physical receipts belong to a different measurement session");
        Ok(())
    }

    pub fn validate(&self, rtx: usize, sparks: usize) -> Result<()> {
        verify_git_commit_sha(&self.engine_commit_sha, "provenance.engine_commit_sha")?;
        verify_hex_sha256(&self.checkpoint_fingerprint, "provenance.checkpoint_fingerprint")?;
        ensure!(
            self.coordinator_device_uuids.len() == rtx,
            "provenance.coordinator_device_uuids count ({}) differs from shape.rtx ({rtx})",
            self.coordinator_device_uuids.len()
        );
        ensure!(
            self.spark_device_uuids.len() == sparks,
            "provenance.spark_device_uuids count ({}) differs from shape.sparks ({sparks})",
            self.spark_device_uuids.len()
        );
        let mut seen = BTreeSet::new();
        for (rank, uuid) in self.coordinator_device_uuids.iter().enumerate() {
            validate_device_uuid(uuid, &format!("provenance.coordinator_device_uuids[{rank}]"))?;
            ensure!(
                seen.insert(uuid.as_str()),
                "provenance.coordinator_device_uuids[{rank}]: duplicate physical device id {uuid:?}"
            );
        }
        for (rank, uuid) in self.spark_device_uuids.iter().enumerate() {
            validate_device_uuid(uuid, &format!("provenance.spark_device_uuids[{rank}]"))?;
            ensure!(
                seen.insert(uuid.as_str()),
                "provenance.spark_device_uuids[{rank}]: duplicate or colliding physical device id {uuid:?}"
            );
        }
        validate_rfc3339_timestamp(&self.measured_at, "provenance.measured_at")?;
        validate_session_id(&self.session_id, "provenance.session_id")?;
        Ok(())
    }
}

/// Cryptographic digest binding for one `ProgramKit` role (`coordinator` SM120 or `spark` SM121).
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct RoleDigestBinding {
    pub sm: u32,
    pub manifest_sha256: String,
    pub library_sha256: String,
    pub receipt_sha256: String,
}

impl RoleDigestBinding {
    pub fn from_identity(identity: &RoleIdentity) -> Self {
        Self {
            sm: identity.sm,
            manifest_sha256: identity.manifest_sha256.clone(),
            library_sha256: identity.library_sha256.clone(),
            receipt_sha256: identity.receipt_sha256.clone(),
        }
    }

    fn validate_format(&self, expected_sm: u32, label: &str) -> Result<()> {
        ensure!(self.sm == expected_sm, "{label}.sm must be {expected_sm}, found {}", self.sm);
        verify_hex_sha256(&self.manifest_sha256, &format!("{label}.manifest_sha256"))?;
        verify_hex_sha256(&self.library_sha256, &format!("{label}.library_sha256"))?;
        verify_hex_sha256(&self.receipt_sha256, &format!("{label}.receipt_sha256"))?;
        Ok(())
    }

    fn matches_identity(&self, identity: &RoleIdentity, label: &str) -> Result<()> {
        ensure!(
            self.sm == identity.sm
                && self.manifest_sha256 == identity.manifest_sha256
                && self.library_sha256 == identity.library_sha256
                && self.receipt_sha256 == identity.receipt_sha256,
            "{label} ProgramKit role digest mismatch"
        );
        Ok(())
    }
}

/// Bound `ProgramKit` role & core receipt hashes for a physical measurement witness.
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct ProgramKitBinding {
    pub coordinator: RoleDigestBinding,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spark: Option<RoleDigestBinding>,
    pub core_receipt_sha256: String,
}

impl ProgramKitBinding {
    pub fn from_programs(expert: &ExpertPrograms, core: &CorePrograms, sparks: usize) -> Result<Self> {
        let coordinator = RoleDigestBinding::from_identity(expert.coordinator_identity());
        let spark = if sparks > 0 {
            let sid = expert
                .spark_identity()
                .context("Spark-enabled receipt requires Spark role identity in ProgramKit")?;
            Some(RoleDigestBinding::from_identity(sid))
        } else {
            None
        };
        let binding = Self {
            coordinator,
            spark,
            core_receipt_sha256: core.receipt_sha256().to_owned(),
        };
        binding.validate_format(sparks)?;
        Ok(binding)
    }

    fn validate_format(&self, sparks: usize) -> Result<()> {
        self.coordinator.validate_format(120, "roles.coordinator")?;
        verify_hex_sha256(&self.core_receipt_sha256, "roles.core_receipt_sha256")?;
        if sparks > 0 {
            let spark = self
                .spark
                .as_ref()
                .context("Spark-enabled receipt missing roles.spark binding")?;
            spark.validate_format(121, "roles.spark")?;
        } else {
            ensure!(
                self.spark.is_none(),
                "0-Spark receipt must not carry a Spark role binding"
            );
        }
        Ok(())
    }

    fn validate_against(&self, expert: &ExpertPrograms, core: &CorePrograms, sparks: usize) -> Result<()> {
        self.validate_format(sparks)?;
        self.coordinator.matches_identity(expert.coordinator_identity(), "coordinator")?;
        ensure!(
            self.core_receipt_sha256 == core.receipt_sha256(),
            "roles.core_receipt_sha256 differs from opened ProgramKit core receipt"
        );
        if sparks > 0 {
            let expected_spark = expert
                .spark_identity()
                .context("opened ProgramKit lacks Spark role identity required by Spark receipt")?;
            let actual_spark = self
                .spark
                .as_ref()
                .context("receipt missing roles.spark binding")?;
            actual_spark.matches_identity(expected_spark, "spark")?;
        }
        Ok(())
    }
}

/// Recorded pre-weight `Phase::Load` sampled memory baseline for one coordinator or Spark rank.
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct MeasuredBudgetSample {
    pub id: String,
    pub physical_bytes: u64,
    pub free_before_weights_bytes: u64,
}

impl MeasuredBudgetSample {
    fn validate_bounds(&self, label: &str) -> Result<()> {
        ensure!(
            !self.id.trim().is_empty() && self.id.trim() == self.id,
            "{label}.id must be non-empty"
        );
        ensure!(
            self.physical_bytes > 0
                && self.free_before_weights_bytes > 0
                && self.free_before_weights_bytes <= self.physical_bytes,
            "{label}: invalid sampled physical/free bytes ({}, {})",
            self.physical_bytes,
            self.free_before_weights_bytes
        );
        Ok(())
    }
}

/// Typed per-owner physical device measurements captured for one `Shape`.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct MeasuredOwners {
    #[serde(default)]
    pub coordinator_residency: BTreeMap<usize, DeviceResidencyReceipt>,
    #[serde(default)]
    pub coordinator_upload_staging: BTreeMap<usize, UploadStagingReceipt>,
    #[serde(default)]
    pub slot_schedule: Option<SlotScheduleReceipt>,
    #[serde(default)]
    pub mount_concurrency: Option<MountConcurrencyReceipt>,
    #[serde(default, with = "location_map")]
    pub graph_working_sets: BTreeMap<Location, GraphWorkingSetReceipt>,
    #[serde(default, with = "location_map")]
    pub transfers: BTreeMap<Location, TransferReceipt>,
    #[serde(default)]
    pub spark_attestations: BTreeMap<usize, SparkRankReceipt>,
    #[serde(default)]
    pub vision: Option<VisionQualificationReceipt>,
}

/// Canonical digest-covered payload of a `qwen4moe.physical-receipts.v1` file.
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct PhysicalReceiptsPayload {
    pub provenance: MeasurementProvenance,
    pub shape: Shape,
    pub roles: ProgramKitBinding,
    pub coordinator_budgets: BTreeMap<usize, MeasuredBudgetSample>,
    #[serde(default)]
    pub spark_budgets: BTreeMap<usize, MeasuredBudgetSample>,
    pub measurements: MeasuredOwners,
}

/// Versioned on-disk JSON witness (`qwen4moe.physical-receipts.v1`) with self-binding digest.
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct PhysicalReceiptsDocument {
    pub schema: String,
    pub content_sha256: String,
    pub payload: PhysicalReceiptsPayload,
}

/// Opaque outer witness binding held inside a validated `PhysicalReceipts`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReceiptBinding {
    pub provenance: MeasurementProvenance,
    pub shape: Shape,
    pub roles: ProgramKitBinding,
    pub coordinator_budgets: BTreeMap<usize, MeasuredBudgetSample>,
    pub spark_budgets: BTreeMap<usize, MeasuredBudgetSample>,
    pub content_sha256: String,
}

/// Complete set of optional physical device measurements supplied to `QwenMoe`.
///
/// The default (`PhysicalReceipts::unmeasured()`) contains no outer binding and zero
/// measurements, causing `QwenMoe::admit()` to report every physical gap in
/// `Study::unqualified()` and refuse `Study::into_admission()`.
///
/// Measured instances can ONLY be constructed via [`PhysicalReceipts::record_measured`]
/// or read from a digest-verified `qwen4moe.physical-receipts.v1` JSON document via
/// [`PhysicalReceipts::read_json`] / [`PhysicalReceipts::from_json_str`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PhysicalReceipts {
    binding: Option<ReceiptBinding>,
    pub coordinator_residency: BTreeMap<usize, DeviceResidencyReceipt>,
    pub coordinator_upload_staging: BTreeMap<usize, UploadStagingReceipt>,
    pub slot_schedule: Option<SlotScheduleReceipt>,
    pub mount_concurrency: Option<MountConcurrencyReceipt>,
    pub graph_working_sets: BTreeMap<Location, GraphWorkingSetReceipt>,
    pub transfers: BTreeMap<Location, TransferReceipt>,
    pub spark_attestations: BTreeMap<usize, SparkRankReceipt>,
    pub vision: Option<VisionQualificationReceipt>,
}

impl PhysicalReceipts {
    pub fn unmeasured() -> Self {
        Self::default()
    }

    pub fn is_measured(&self) -> bool {
        self.binding.is_some()
    }

    pub fn binding(&self) -> Option<&ReceiptBinding> {
        self.binding.as_ref()
    }

    pub fn content_sha256(&self) -> Option<&str> {
        self.binding.as_ref().map(|b| b.content_sha256.as_str())
    }

    /// Structured capture/builder helper for post-v8 hardware qualification.
    ///
    /// Validates hardware provenance, `Shape` (including `kv_format` and `decode_rows`),
    /// opened `ProgramKit` role/core hashes, and live sampled `Phase::Load` coordinator &
    /// Spark budgets (refusing `Baseline::Forecast`), then seals the witness with a
    /// canonical `content_sha256` digest.
    pub fn record_measured(
        provenance: MeasurementProvenance,
        shape: Shape,
        expert: &ExpertPrograms,
        core: &CorePrograms,
        budgets: &[Budget],
        measurements: MeasuredOwners,
    ) -> Result<Self> {
        validate_shape_envelope(&shape)?;
        provenance.validate(shape.rtx, shape.sparks)?;
        let roles = ProgramKitBinding::from_programs(expert, core, shape.sparks)?;
        let (coordinator_budgets, spark_budgets) = extract_sampled_budgets(&shape, budgets)?;
        let payload = PhysicalReceiptsPayload {
            provenance,
            shape,
            roles,
            coordinator_budgets,
            spark_budgets,
            measurements,
        };
        let content_sha256 = compute_content_sha256(PHYSICAL_RECEIPTS_SCHEMA_V1, &payload)?;
        Ok(Self::from_verified_payload(payload, content_sha256))
    }

    /// Build the versioned `qwen4moe.physical-receipts.v1` JSON document for a sealed
    /// witness. Refuses unmeasured receipts or receipts mutated after sealing.
    pub fn to_document(&self) -> Result<PhysicalReceiptsDocument> {
        let binding = self
            .binding
            .as_ref()
            .context("cannot serialize unmeasured PhysicalReceipts")?;
        let payload = self.payload_from_binding(binding);
        let expected_sha = compute_content_sha256(PHYSICAL_RECEIPTS_SCHEMA_V1, &payload)?;
        ensure!(
            binding.content_sha256 == expected_sha,
            "PhysicalReceipts content_sha256 disagrees with current measurements (mutated after sealing)"
        );
        Ok(PhysicalReceiptsDocument {
            schema: PHYSICAL_RECEIPTS_SCHEMA_V1.to_owned(),
            content_sha256: expected_sha,
            payload,
        })
    }

    /// Serialize this sealed physical witness as pretty-printed `qwen4moe.physical-receipts.v1` JSON.
    pub fn to_json_pretty(&self) -> Result<String> {
        let doc = self.to_document()?;
        serde_json::to_string_pretty(&doc).context("serialize Qwen4 MoE physical receipts JSON")
    }

    /// Write this sealed physical witness to `path` as `qwen4moe.physical-receipts.v1` JSON.
    pub fn write_json(&self, path: &Path) -> Result<()> {
        let json = self.to_json_pretty()?;
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)
                .with_context(|| format!("create parent directory {}", parent.display()))?;
        }
        fs::write(path, format!("{json}\n"))
            .with_context(|| format!("write Qwen4 MoE physical receipts to {}", path.display()))
    }

    /// Parse and verify a `qwen4moe.physical-receipts.v1` JSON string fail-closed.
    ///
    /// Rejects unknown schema versions, unknown fields, missing explicit `shape.kv_format`
    /// or `shape.decode_rows`, tampered `content_sha256`, invalid/placeholder provenance,
    /// malformed role SHAs, and invalid budget counts/bounds.
    pub fn from_json_str(text: &str) -> Result<Self> {
        let raw: serde_json::Value =
            serde_json::from_str(text).context("parse Qwen4 MoE physical receipts JSON")?;
        let raw_shape = raw
            .get("payload")
            .and_then(|p| p.get("shape"))
            .and_then(serde_json::Value::as_object)
            .context("physical receipts JSON missing payload.shape object")?;
        ensure!(
            raw_shape.get("kv_format").is_some(),
            "physical receipts JSON missing explicit payload.shape.kv_format"
        );
        ensure!(
            raw_shape.get("decode_rows").is_some(),
            "physical receipts JSON missing explicit payload.shape.decode_rows"
        );
        let doc: PhysicalReceiptsDocument =
            serde_json::from_str(text).context("decode qwen4moe.physical-receipts.v1 document")?;
        ensure!(
            doc.schema == PHYSICAL_RECEIPTS_SCHEMA_V1,
            "unsupported Qwen4 MoE physical receipts schema {:?} (expected {PHYSICAL_RECEIPTS_SCHEMA_V1:?})",
            doc.schema
        );
        verify_hex_sha256(&doc.content_sha256, "content_sha256")?;
        let expected_sha = compute_content_sha256(&doc.schema, &doc.payload)?;
        ensure!(
            doc.content_sha256 == expected_sha,
            "Qwen4 MoE physical receipts content_sha256 mismatch (file tampered)"
        );
        validate_shape_envelope(&doc.payload.shape)?;
        doc.payload
            .provenance
            .validate(doc.payload.shape.rtx, doc.payload.shape.sparks)?;
        doc.payload.roles.validate_format(doc.payload.shape.sparks)?;
        validate_budget_map_structure(
            &doc.payload.coordinator_budgets,
            doc.payload.shape.rtx,
            "coordinator_budgets",
        )?;
        validate_budget_map_structure(
            &doc.payload.spark_budgets,
            doc.payload.shape.sparks,
            "spark_budgets",
        )?;
        Ok(Self::from_verified_payload(doc.payload, doc.content_sha256))
    }

    /// Read and verify a `qwen4moe.physical-receipts.v1` JSON witness file fail-closed.
    pub fn read_json(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("read Qwen4 MoE physical receipts {}", path.display()))?;
        Self::from_json_str(&text)
            .with_context(|| format!("verify Qwen4 MoE physical receipts {}", path.display()))
    }

    /// Validate the outer receipt envelope fail-closed against the live `Shape`, live
    /// sampled `Phase::Load` budgets, and opened `ProgramKit` (`expert` + `core`).
    pub fn validate_binding(
        &self,
        shape: &Shape,
        budgets: &[Budget],
        expert: &ExpertPrograms,
        core: &CorePrograms,
    ) -> Result<()> {
        let binding = self
            .binding
            .as_ref()
            .context("unmeasured physical receipts (no verified qwen4moe.physical-receipts.v1 witness)")?;
        let payload = self.payload_from_binding(binding);
        let expected_sha = compute_content_sha256(PHYSICAL_RECEIPTS_SCHEMA_V1, &payload)?;
        ensure!(
            binding.content_sha256 == expected_sha,
            "physical receipts digest mismatch (mutated after verification)"
        );
        validate_shape_envelope(shape)?;
        ensure!(
            binding.shape == *shape,
            "physical receipts shape mismatch (bound kv_format={}, rtx={}, sparks={}, onboard={:?}, prefill_rows={}, decode_rows={}, mtp={}, vision={}; requested kv_format={}, rtx={}, sparks={}, onboard={:?}, prefill_rows={}, decode_rows={}, mtp={}, vision={})",
            binding.shape.kv_format,
            binding.shape.rtx,
            binding.shape.sparks,
            binding.shape.onboard,
            binding.shape.prefill_rows,
            binding.shape.decode_rows,
            binding.shape.mtp,
            binding.shape.vision,
            shape.kv_format,
            shape.rtx,
            shape.sparks,
            shape.onboard,
            shape.prefill_rows,
            shape.decode_rows,
            shape.mtp,
            shape.vision,
        );
        binding.provenance.validate(shape.rtx, shape.sparks)?;
        binding.roles.validate_against(expert, core, shape.sparks)?;
        validate_sampled_budgets(
            shape,
            budgets,
            &binding.coordinator_budgets,
            &binding.spark_budgets,
        )?;
        Ok(())
    }

    fn from_verified_payload(payload: PhysicalReceiptsPayload, content_sha256: String) -> Self {
        let binding = ReceiptBinding {
            provenance: payload.provenance,
            shape: payload.shape,
            roles: payload.roles,
            coordinator_budgets: payload.coordinator_budgets,
            spark_budgets: payload.spark_budgets,
            content_sha256,
        };
        let m = payload.measurements;
        Self {
            binding: Some(binding),
            coordinator_residency: m.coordinator_residency,
            coordinator_upload_staging: m.coordinator_upload_staging,
            slot_schedule: m.slot_schedule,
            mount_concurrency: m.mount_concurrency,
            graph_working_sets: m.graph_working_sets,
            transfers: m.transfers,
            spark_attestations: m.spark_attestations,
            vision: m.vision,
        }
    }

    fn payload_from_binding(&self, binding: &ReceiptBinding) -> PhysicalReceiptsPayload {
        PhysicalReceiptsPayload {
            provenance: binding.provenance.clone(),
            shape: binding.shape.clone(),
            roles: binding.roles.clone(),
            coordinator_budgets: binding.coordinator_budgets.clone(),
            spark_budgets: binding.spark_budgets.clone(),
            measurements: MeasuredOwners {
                coordinator_residency: self.coordinator_residency.clone(),
                coordinator_upload_staging: self.coordinator_upload_staging.clone(),
                slot_schedule: self.slot_schedule.clone(),
                mount_concurrency: self.mount_concurrency.clone(),
                graph_working_sets: self.graph_working_sets.clone(),
                transfers: self.transfers.clone(),
                spark_attestations: self.spark_attestations.clone(),
                vision: self.vision.clone(),
            },
        }
    }
}

fn validate_shape_envelope(shape: &Shape) -> Result<()> {
    ensure!(
        (1..=2).contains(&shape.rtx)
            && shape.sparks <= 8
            && shape.sequences > 0
            && (!shape.mtp_on_sparks || shape.mtp && shape.sparks > 0)
            && matches!(shape.prefill_rows, 64 | 128 | 4096)
            && shape.decode_rows == DECODE_ROWS,
        "unsupported Qwen4 MoE receipt shape"
    );
    cuteafd_core::require_p3d_row_serving("qwen4_moe", shape.kv_format, None)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok(())
}

fn compute_content_sha256(schema: &str, payload: &PhysicalReceiptsPayload) -> Result<String> {
    let bytes = serde_json::to_vec(&(schema, payload))
        .context("canonicalize Qwen4 MoE physical receipts payload for digest")?;
    Ok(format!("{:x}", Sha256::digest(&bytes)))
}

fn verify_hex_sha256(value: &str, label: &str) -> Result<()> {
    ensure!(
        value.len() == 64
            && value.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            && value.bytes().any(|b| b != b'0'),
        "{label}: expected non-zero canonical 64-hex SHA-256"
    );
    Ok(())
}

fn verify_git_commit_sha(value: &str, label: &str) -> Result<()> {
    ensure!(
        value.len() == 40
            && value.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            && value.bytes().any(|b| b != b'0'),
        "{label}: expected non-zero canonical 40-hex git commit SHA"
    );
    Ok(())
}

fn is_placeholder_value(value: &str) -> bool {
    const FORBIDDEN: [&str; 17] = [
        "unknown",
        "none",
        "null",
        "na",
        "n/a",
        "tbd",
        "todo",
        "placeholder",
        "fake",
        "mock",
        "dummy",
        "synthetic",
        "unmeasured",
        "unset",
        "changeme",
        "example",
        "dirty",
    ];
    let lower = value.to_ascii_lowercase();
    if FORBIDDEN.contains(&lower.as_str()) {
        return true;
    }
    if lower
        .split(|c: char| matches!(c, '-' | '_' | ' ' | ':' | '/' | '.'))
        .any(|tok| !tok.is_empty() && FORBIDDEN.contains(&tok))
    {
        return true;
    }
    // Reject all-zero/separator strings such as 00000000-0000-0000-0000-000000000000.
    !lower.bytes().any(|b| b.is_ascii_alphanumeric() && b != b'0')
}

fn validate_device_uuid(value: &str, label: &str) -> Result<()> {
    ensure!(
        value.len() >= 4
            && value.trim() == value
            && value.bytes().all(|b| b.is_ascii_graphic())
            && !is_placeholder_value(value),
        "{label}: expected non-empty, non-placeholder physical device id/UUID, found {value:?}"
    );
    Ok(())
}

fn validate_session_id(value: &str, label: &str) -> Result<()> {
    ensure!(
        value.len() >= 4
            && value.trim() == value
            && !value.chars().any(char::is_control)
            && !is_placeholder_value(value),
        "{label}: expected non-empty, non-placeholder session id, found {value:?}"
    );
    Ok(())
}

fn is_leap_year(year: u32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

fn validate_rfc3339_timestamp(value: &str, label: &str) -> Result<()> {
    ensure!(
        value.trim() == value && value.is_ascii() && value.len() >= 20 && !is_placeholder_value(value),
        "{label}: expected RFC-3339 timestamp, found {value:?}"
    );
    let b = value.as_bytes();
    let digits = |range: std::ops::Range<usize>| -> Result<u32> {
        let slice = value.get(range).context("timestamp too short")?;
        ensure!(slice.bytes().all(|c| c.is_ascii_digit()), "{label}: invalid timestamp digits");
        slice.parse::<u32>().context("parse timestamp field")
    };
    ensure!(
        b.get(4) == Some(&b'-')
            && b.get(7) == Some(&b'-')
            && matches!(b.get(10), Some(b'T' | b't'))
            && b.get(13) == Some(&b':')
            && b.get(16) == Some(&b':'),
        "{label}: expected RFC-3339 YYYY-MM-DDTHH:MM:SS format, found {value:?}"
    );
    let year = digits(0..4)?;
    let month = digits(5..7)?;
    let day = digits(8..10)?;
    let hour = digits(11..13)?;
    let minute = digits(14..16)?;
    let second = digits(17..19)?;
    ensure!(
        (2020..=2100).contains(&year) && (1..=12).contains(&month),
        "{label}: timestamp year/month out of valid range"
    );
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => if is_leap_year(year) { 29 } else { 28 },
        _ => unreachable!(),
    };
    ensure!(
        (1..=max_day).contains(&day) && hour <= 23 && minute <= 59 && second <= 60,
        "{label}: timestamp day/time out of valid range"
    );
    let mut rest = &value[19..];
    if let Some(after_dot) = rest.strip_prefix('.') {
        let frac_len = after_dot.bytes().take_while(u8::is_ascii_digit).count();
        ensure!(
            (1..=9).contains(&frac_len),
            "{label}: invalid fractional seconds in timestamp"
        );
        rest = &after_dot[frac_len..];
    }
    if rest == "Z" || rest == "z" {
        return Ok(());
    }
    ensure!(
        rest.len() == 6 && matches!(rest.as_bytes()[0], b'+' | b'-') && rest.as_bytes()[3] == b':',
        "{label}: expected Z or ±HH:MM timezone offset in timestamp, found {value:?}"
    );
    let off_h: u32 = rest[1..3].parse().with_context(|| format!("{label}: invalid tz hour"))?;
    let off_m: u32 = rest[4..6].parse().with_context(|| format!("{label}: invalid tz minute"))?;
    ensure!(off_h <= 23 && off_m <= 59, "{label}: timezone offset out of range");
    Ok(())
}

fn validate_budget_map_structure(
    samples: &BTreeMap<usize, MeasuredBudgetSample>,
    expected_count: usize,
    label: &str,
) -> Result<()> {
    ensure!(
        samples.len() == expected_count,
        "{label}: expected {expected_count} rank budgets, found {}",
        samples.len()
    );
    for rank in 0..expected_count {
        let sample = samples
            .get(&rank)
            .with_context(|| format!("{label}: missing rank {rank}"))?;
        sample.validate_bounds(&format!("{label}[{rank}]"))?;
    }
    Ok(())
}

fn extract_sampled_budgets(
    shape: &Shape,
    budgets: &[Budget],
) -> Result<(BTreeMap<usize, MeasuredBudgetSample>, BTreeMap<usize, MeasuredBudgetSample>)> {
    let mut coordinator = BTreeMap::new();
    for rank in 0..shape.rtx {
        let loc = Location::coordinator(rank as u8);
        let budget = budgets
            .iter()
            .find(|b| b.locations.contains(&loc))
            .with_context(|| format!("missing sampled budget for coordinator rtx{rank}"))?;
        let Baseline::Sampled { free, phase: Phase::Load, .. } = budget.baseline else {
            anyhow::bail!("coordinator rtx{rank} budget must be Baseline::Sampled(Phase::Load), not forecast");
        };
        let sample = MeasuredBudgetSample {
            id: budget.id.clone(),
            physical_bytes: budget.physical_bytes,
            free_before_weights_bytes: free,
        };
        sample.validate_bounds(&format!("coordinator_budgets[{rank}]"))?;
        coordinator.insert(rank, sample);
    }
    let mut spark = BTreeMap::new();
    for rank in 0..shape.sparks {
        let loc = Location { device: Device::Spark(rank as u8), domain: Domain::Managed };
        let budget = budgets
            .iter()
            .find(|b| b.locations.contains(&loc))
            .with_context(|| format!("missing sampled budget for spark{rank}"))?;
        let Baseline::Sampled { free, phase: Phase::Load, .. } = budget.baseline else {
            anyhow::bail!("spark{rank} budget must be Baseline::Sampled(Phase::Load), not forecast");
        };
        let sample = MeasuredBudgetSample {
            id: budget.id.clone(),
            physical_bytes: budget.physical_bytes,
            free_before_weights_bytes: free,
        };
        sample.validate_bounds(&format!("spark_budgets[{rank}]"))?;
        spark.insert(rank, sample);
    }
    Ok((coordinator, spark))
}

fn validate_sampled_budgets(
    shape: &Shape,
    budgets: &[Budget],
    expected_coord: &BTreeMap<usize, MeasuredBudgetSample>,
    expected_spark: &BTreeMap<usize, MeasuredBudgetSample>,
) -> Result<()> {
    let (live_coord, live_spark) = extract_sampled_budgets(shape, budgets)?;
    validate_budget_map_structure(expected_coord, shape.rtx, "coordinator_budgets")?;
    validate_budget_map_structure(expected_spark, shape.sparks, "spark_budgets")?;
    for rank in 0..shape.rtx {
        let bound = &expected_coord[&rank];
        let live = &live_coord[&rank];
        ensure!(
            bound.physical_bytes == live.physical_bytes
                && bound.free_before_weights_bytes == live.free_before_weights_bytes,
            "coordinator rtx{rank} sampled Phase::Load budget differs from physical receipt (bound {}/{}, live {}/{})",
            bound.free_before_weights_bytes,
            bound.physical_bytes,
            live.free_before_weights_bytes,
            live.physical_bytes,
        );
    }
    for rank in 0..shape.sparks {
        let bound = &expected_spark[&rank];
        let live = &live_spark[&rank];
        ensure!(
            bound.physical_bytes == live.physical_bytes
                && bound.free_before_weights_bytes == live.free_before_weights_bytes,
            "spark{rank} sampled Phase::Load budget differs from physical receipt (bound {}/{}, live {}/{})",
            bound.free_before_weights_bytes,
            bound.physical_bytes,
            live.free_before_weights_bytes,
            live.physical_bytes,
        );
    }
    Ok(())
}

/// Deterministic JSON map codec for `BTreeMap<Location, T>` using canonical location strings
/// (`"coordinator:<rank>:<domain>"`, `"spark:<rank>:<domain>"`, `"host:<domain>"`).
mod location_map {
    use crate::placement::planner::{Device, Domain, Location};
    use serde::{
        de::{self, MapAccess, Visitor},
        ser::SerializeMap,
        Deserialize, Deserializer, Serialize, Serializer,
    };
    use std::{collections::BTreeMap, fmt, marker::PhantomData};

    fn format_domain(domain: Domain) -> &'static str {
        match domain {
            Domain::Device => "device",
            Domain::Managed => "managed",
            Domain::Host => "host",
            Domain::Pinned => "pinned",
        }
    }

    fn parse_domain(text: &str) -> Result<Domain, String> {
        match text {
            "device" => Ok(Domain::Device),
            "managed" => Ok(Domain::Managed),
            "host" => Ok(Domain::Host),
            "pinned" => Ok(Domain::Pinned),
            other => Err(format!("unknown location domain {other:?}")),
        }
    }

    fn format_location(loc: Location) -> String {
        let domain = format_domain(loc.domain);
        match loc.device {
            Device::Coordinator(rank) => format!("coordinator:{rank}:{domain}"),
            Device::Spark(rank) => format!("spark:{rank}:{domain}"),
            Device::Host => format!("host:{domain}"),
        }
    }

    fn parse_location(text: &str) -> Result<Location, String> {
        let parts: Vec<&str> = text.split(':').collect();
        match parts.as_slice() {
            ["coordinator", rank, domain] => {
                let rank = rank.parse::<u8>().map_err(|_| format!("invalid coordinator rank {rank:?}"))?;
                Ok(Location { device: Device::Coordinator(rank), domain: parse_domain(domain)? })
            }
            ["spark", rank, domain] => {
                let rank = rank.parse::<u8>().map_err(|_| format!("invalid spark rank {rank:?}"))?;
                Ok(Location { device: Device::Spark(rank), domain: parse_domain(domain)? })
            }
            ["host", domain] => Ok(Location { device: Device::Host, domain: parse_domain(domain)? }),
            _ => Err(format!("invalid canonical location key {text:?}")),
        }
    }

    pub fn serialize<S, V>(map: &BTreeMap<Location, V>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
        V: Serialize,
    {
        let mut out = serializer.serialize_map(Some(map.len()))?;
        for (&loc, value) in map {
            out.serialize_entry(&format_location(loc), value)?;
        }
        out.end()
    }

    pub fn deserialize<'de, D, V>(deserializer: D) -> Result<BTreeMap<Location, V>, D::Error>
    where
        D: Deserializer<'de>,
        V: Deserialize<'de>,
    {
        struct LocationMapVisitor<V>(PhantomData<V>);

        impl<'de, V: Deserialize<'de>> Visitor<'de> for LocationMapVisitor<V> {
            type Value = BTreeMap<Location, V>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a map keyed by canonical Location strings")
            }

            fn visit_map<M>(self, mut access: M) -> Result<Self::Value, M::Error>
            where
                M: MapAccess<'de>,
            {
                let mut map = BTreeMap::new();
                while let Some((key, value)) = access.next_entry::<String, V>()? {
                    let loc = parse_location(&key).map_err(de::Error::custom)?;
                    if map.insert(loc, value).is_some() {
                        return Err(de::Error::custom(format!("duplicate location key {key:?}")));
                    }
                }
                Ok(map)
            }
        }

        deserializer.deserialize_map(LocationMapVisitor(PhantomData))
    }
}
