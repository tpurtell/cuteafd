//! The one way to choose a launch's coordinator programs. Planning uses [`launch_manifest`] and
//! the daemon's loaded programs use `Programs::for_launch` with its result, so both choose the
//! same programs: the MLA record, then attention precision (FP8 only, since every other record
//! has one reader per route), then the attention plan's scratch. Planning takes each card's plans
//! after the record and precision. Loaded programs keep every card's plans, and the record
//! selection checks the raw geometry and all of them. No other production code may select a record.
//!
//! For planning, the types make that order a compile-time rule. [`RawManifest`] only comes from the manifest
//! file's bytes, [`SelectedManifest`] only from a raw manifest, and [`CardManifest`] only from a
//! selected one. Each step works on its own copy, so a failed step leaves nothing to use and a
//! shared raw manifest never changes:
//!
//! ```
//! use cuteafd_core::{attention::AttentionPrecision, MlaKvLayout};
//! use cuteafd_core::coordinator_programs::launch::{launch_manifest, LaunchPrograms, RawManifest};
//! let raw = RawManifest::parse(br#"{"programs": []}"#).unwrap();
//! let launch = LaunchPrograms { family: "glm5_flash", record: MlaKvLayout::Fp8, precision: AttentionPrecision::Fp8 };
//! let card = launch_manifest(&raw, launch).unwrap().for_card(188).unwrap();
//! assert!(card.manifest()["programs"].as_array().unwrap().is_empty());
//! ```
//!
//! An edited manifest is not a raw one:
//! ```compile_fail
//! use cuteafd_core::coordinator_programs::launch::RawManifest;
//! let raw = RawManifest(serde_json::json!({"programs": []}));
//! ```
//! ```compile_fail
//! use cuteafd_core::{attention::AttentionPrecision, MlaKvLayout};
//! use cuteafd_core::coordinator_programs::launch::{launch_manifest, LaunchPrograms};
//! let launch = LaunchPrograms { family: "glm5_flash", record: MlaKvLayout::Fp8, precision: AttentionPrecision::Fp8 };
//! launch_manifest(&serde_json::json!({"programs": []}), launch).unwrap();
//! ```
//!
//! The card comes after the record and precision, never before:
//! ```compile_fail
//! use cuteafd_core::coordinator_programs::launch::RawManifest;
//! RawManifest::parse(br#"{"programs": []}"#).unwrap().for_card(188).unwrap();
//! ```
//!
//! **Limit:** code that writes an edited manifest back to bytes and parses them can still get
//! past the types. [`RawManifest::parse`] refuses what a record selection leaves behind, but
//! precision selection and card selection leave nothing that it could recognise.
use super::mla_record::{select_mla_record_manifest, MlaRecordError, EXPORT_NAME, SELECTED};
use super::{select_card_plans, select_core_view_plans, AttentionReductionPlan, AttentionScratchError, CardPlanError};
use crate::attention::{select_sparse_mla_manifest, AttentionPrecision};
use crate::MlaKvLayout;
use serde_json::Value;
use std::sync::Arc;

#[derive(Debug, thiserror::Error)]
pub enum LaunchProgramsError {
    #[error("reading the program manifest: {0}")]
    Json(#[from] serde_json::Error),
    #[error("a launch starts from the raw program manifest, but this one was already selected (it has `{0}`)")]
    AlreadySelected(&'static str),
    #[error("a launch's programs start from a newly loaded set, before any manifest is attached or anything is selected")]
    NotFresh,
    #[error(transparent)]
    Record(#[from] MlaRecordError),
    #[error(transparent)]
    CardPlan(#[from] CardPlanError),
    #[error(transparent)]
    AttentionPlan(#[from] AttentionScratchError),
}

/// What one launch runs, decided once from its arguments. Only FP8 records use `precision`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchPrograms<'a> {
    /// The model family id, such as `glm5_flash`.
    pub family: &'a str,
    pub record: MlaKvLayout,
    pub precision: AttentionPrecision,
}

/// A program manifest exactly as its file holds it. It is never edited, so launches can share it.
#[derive(Debug)]
pub struct RawManifest(Arc<Value>);

impl RawManifest {
    pub fn parse(bytes: &[u8]) -> Result<Self, LaunchProgramsError> {
        let manifest: Value = serde_json::from_slice(bytes)?;
        if manifest.get(SELECTED).is_some() { return Err(LaunchProgramsError::AlreadySelected(SELECTED)); }
        if manifest["programs"].as_array().into_iter().flatten().any(|entry| entry.get(EXPORT_NAME).is_some()) {
            return Err(LaunchProgramsError::AlreadySelected(EXPORT_NAME));
        }
        Ok(Self(Arc::new(manifest)))
    }
}

/// One launch's own copy, with its record (and, for FP8, its precision) selected and no card
/// chosen. It never changes: every program keeps all its card plans, and each card's copy is made
/// from this one. It also keeps the raw manifest it came from, which the daemon's programs attach.
#[derive(Debug)]
pub struct SelectedManifest {
    raw: Arc<Value>,
    manifest: Value,
    family: String,
    record: MlaKvLayout,
    precision: AttentionPrecision,
}

/// Selects `launch`'s programs on a new copy of `raw`; `raw` never changes.
pub fn launch_manifest(raw: &RawManifest, launch: LaunchPrograms<'_>) -> Result<SelectedManifest, LaunchProgramsError> {
    let mut manifest = Value::clone(&raw.0);
    select_mla_record_manifest(&mut manifest, launch.family, launch.record)?;
    if launch.record == MlaKvLayout::Fp8 { select_sparse_mla_manifest(&mut manifest, launch.precision); }
    Ok(SelectedManifest { raw: raw.0.clone(), manifest, family: launch.family.to_owned(),
        record: launch.record, precision: launch.precision })
}

impl SelectedManifest {
    pub fn manifest(&self) -> &Value { &self.manifest }

    /// The manifest this was selected from, unchanged.
    pub fn raw(&self) -> &Value { &self.raw }

    pub fn launch(&self) -> LaunchPrograms<'_> {
        LaunchPrograms { family: &self.family, record: self.record, precision: self.precision }
    }

    /// A new copy with the plans of a card with `sms` SMs; each card starts from this manifest.
    pub fn for_card(&self, sms: u32) -> Result<CardManifest, LaunchProgramsError> {
        let mut manifest = self.manifest.clone();
        select_card_plans(&mut manifest, sms)?;
        Ok(CardManifest(manifest))
    }
}

/// One card's copy of a [`SelectedManifest`].
#[derive(Debug)]
pub struct CardManifest(Value);

impl CardManifest {
    pub fn manifest(&self) -> &Value { &self.0 }

    /// Sets the scratch of the programs `keep` accepts, by normal name, to what `plan` needs.
    pub fn with_attention_plan(mut self, plan: AttentionReductionPlan, keep: impl Fn(&str) -> bool)
        -> Result<Self, LaunchProgramsError> {
        select_core_view_plans(&mut self.0, plan, keep)?;
        Ok(self)
    }
}

#[cfg(test)]
mod source_check;
