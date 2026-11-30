//! The one way to choose a launch's coordinator programs. Planning uses [`launch_manifest`] and
//! the daemon's loaded programs use `Programs::for_launch` with its result, so both choose the
//! same programs: the MLA record, then attention precision (FP8 only, since every other record
//! has one reader per route), then the attention plan's scratch. Planning takes each card's plans
//! after the record and precision. Loaded programs keep every card's plans, and the record
//! selection checks the raw geometry and all of them. No other production code may select a record.
//!
//! For planning, the types make that order a compile-time rule. [`RawManifest`] only comes from one of its two
//! constructors, [`SelectedManifest`] only from a raw manifest, and [`CardManifest`] only from a
//! selected one. Each step works on its own copy, so a failed step leaves nothing to use and a
//! shared raw manifest never changes:
//!
//! ```
//! use cuteafd_core::{attention::AttentionPrecision, MlaKvLayout};
//! use cuteafd_core::coordinator_programs::launch::{launch_manifest, LaunchPrograms, RawManifest};
//! let raw = RawManifest::from_manifest_bytes(br#"{"programs": []}"#).unwrap();
//! let launch = LaunchPrograms { family: "glm5_flash", record: MlaKvLayout::Fp8, precision: AttentionPrecision::Fp8 };
//! let card = launch_manifest(&raw, launch).unwrap().for_card(188).unwrap();
//! assert!(card.manifest()["programs"].as_array().unwrap().is_empty());
//! ```
//!
//! An edited manifest is not a raw one:
//! ```compile_fail
//! use cuteafd_core::coordinator_programs::launch::RawManifest;
//! let manifest = std::sync::Arc::new(serde_json::json!({"programs": []}));
//! let raw = RawManifest { manifest, sha256: String::new() };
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
//! RawManifest::from_manifest_bytes(br#"{"programs": []}"#).unwrap().for_card(188).unwrap();
//! ```
//!
//! **Limit:** the types can't tell whether a constructor's input was edited first. Both refuse
//! what a record selection leaves behind, but precision and card selection leave nothing to
//! recognise. `source_check` therefore lists every production use of each constructor.
use super::mla_record::{check_selection, select_mla_record_manifest, MlaRecordError, MlaRecordSelection, EXPORT_NAME, SELECTED};
use super::{select_card_plans, select_core_view_plans, AttentionReductionPlan, AttentionScratchError, CardPlanError};
use crate::attention::{select_sparse_mla_manifest, AttentionPrecision};
use crate::MlaKvLayout;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::sync::Arc;

#[derive(Debug, thiserror::Error)]
pub enum LaunchProgramsError {
    #[error("reading the program manifest: {0}")]
    Json(#[from] serde_json::Error),
    #[error("a launch starts from the raw program manifest, but this one was already selected (it has `{0}`)")]
    AlreadySelected(&'static str),
    #[error("a launch's programs start from a set with no manifest attached and nothing selected")]
    NotFresh,
    #[error("a manifest can be attached only to a set with none attached and nothing selected")]
    AttachNotFresh,
    #[error("a launch's programs are final: their precision and attention plan can't change")]
    Launched,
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

/// A program manifest before any selection, and its hash. It is read-only, so launches can share it.
#[derive(Debug)]
pub struct RawManifest {
    manifest: Arc<Value>,
    sha256: String,
}

impl RawManifest {
    /// From the manifest file, which each launch reads once.
    pub fn from_manifest_bytes(bytes: &[u8]) -> Result<Self, LaunchProgramsError> {
        Self::from_planner_manifest(Arc::new(serde_json::from_slice(bytes)?))
    }

    /// From the manifest the planner already parsed and has not changed. It must be an object with
    /// a `programs` list, and each program must have its own name. Attaching one checks only the
    /// number of programs and that each name exists, so a repeated name could hide another program.
    pub fn from_planner_manifest(manifest: Arc<Value>) -> Result<Self, LaunchProgramsError> {
        if manifest.get(SELECTED).is_some() { return Err(LaunchProgramsError::AlreadySelected(SELECTED)); }
        let programs = manifest.get("programs").and_then(Value::as_array).ok_or(MlaRecordError::Manifest)?;
        if programs.iter().any(|entry| entry.get(EXPORT_NAME).is_some()) {
            return Err(LaunchProgramsError::AlreadySelected(EXPORT_NAME));
        }
        let mut names = BTreeSet::new();
        for entry in programs {
            let name = entry.get("name").and_then(Value::as_str).ok_or(MlaRecordError::Manifest)?;
            if !names.insert(name) { return Err(MlaRecordError::Duplicate(name.into()).into()); }
        }
        let sha256 = format!("{:x}", Sha256::digest(serde_json::to_vec(&*manifest)?));
        Ok(Self { manifest, sha256 })
    }

    /// SHA-256 of the parsed manifest written back as compact JSON. Both constructors give the
    /// same hash for the same content in the same key order; it is not the file's own SHA-256.
    pub fn sha256(&self) -> &str { &self.sha256 }
}

/// One launch's own copy, with its record (and, for FP8, its precision) selected and no card
/// chosen. It never changes: every program keeps all its card plans, and each card's copy is made
/// from this one. It also keeps the raw manifest it came from, which the daemon's programs attach.
#[derive(Debug)]
pub struct SelectedManifest {
    raw: Arc<Value>,
    manifest: Value,
    selection: Option<MlaRecordSelection>,
    family: String,
    record: MlaKvLayout,
    precision: AttentionPrecision,
}

/// Selects `launch`'s programs on a new copy of `raw`; `raw` never changes.
pub fn launch_manifest(raw: &RawManifest, launch: LaunchPrograms<'_>) -> Result<SelectedManifest, LaunchProgramsError> {
    let mut manifest = Value::clone(&raw.manifest);
    let selection = select_mla_record_manifest(&mut manifest, launch.family, launch.record)?;
    if launch.record == MlaKvLayout::Fp8 { select_sparse_mla_manifest(&mut manifest, launch.precision); }
    Ok(SelectedManifest { raw: raw.manifest.clone(), manifest, selection, family: launch.family.to_owned(),
        record: launch.record, precision: launch.precision })
}

impl SelectedManifest {
    pub fn manifest(&self) -> &Value { &self.manifest }

    /// The manifest this was selected from, unchanged.
    pub fn raw(&self) -> &Value { &self.raw }

    /// What the loaded programs must do for this launch's record: its one selection, checked
    /// against their `attached` names first. `None` for FP8, which doesn't read them.
    pub fn selection(&self, attached: &BTreeSet<&str>) -> Result<Option<&MlaRecordSelection>, MlaRecordError> {
        check_selection(self.selection.as_ref(), self.record, attached)?;
        Ok(self.selection.as_ref())
    }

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
#[cfg(test)]
mod tests;
