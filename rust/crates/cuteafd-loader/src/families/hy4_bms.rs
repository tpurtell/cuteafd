//! Design B BMS KV pages (`MLA_KV_CACHE=i4m`, `i4m:i8`; RFC #402) for Hy4 and Hy4-flash: the
//! programs a BMS launch loads beside its record programs, and the device owners one GPU
//! holding BMS layers adds. Hy4 stores BMS pages on all 78 DSA layers; Hy4-flash on its
//! full-history DSA layers only (its SWA-512 rings keep their `SWA_KV_CACHE` record: no SWA BMS).
//! Planner and daemon size every owner here, so the two never disagree.
//!
//! A BMS writer is two launches: the family's pre-pass (`{prefix}_mla_bms_latent`, the K1 rank
//! pack's normalization and RoPE leaving BF16 latent and RoPE rows) and the shared MLA open-page
//! writer; pages seal with the shared MLA seals ([`cuteafd_core::MlaBmsProgram`], Option (a)):
//! from the request's staged open page, or, for a page a prefill unit holds whole, from the
//! pre-pass's latent rows of that launch.

use anyhow::{Context, Result};
use cuteafd_core::{BmsSealList, BmsStaging, MlaBmsNames, MlaKvLayout, MlaSealOwner, KV_BMS_MLA_CHANNELS, MLA_ROPE_DIMS};

use crate::serving_capacity::WeightArenaLayout;

/// The pre-pass's operands: the rank pack's inputs, then the launch's BF16 latent `[rows, 512]`
/// and RoPE key `[rows, 64]` in place of the record.
pub const LATENT_POINTERS: &[&str] = &["q_a", "kv_a", "q_norm", "kv_norm", "positions", "inv_freq", "q_resid", "latent", "rope"];

/// Stem of the record-independent pre-pass.
pub const LATENT_STEM: &str = "mla_bms_latent";

/// The programs of a BMS launch of target `prefix`; `None` for every other record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BmsPrograms {
    pub latent: String,
    /// The latent pages every BMS layer owns (each carries a RoPE key).
    pub owner: MlaSealOwner,
    /// The shared open-page writer, staging seal and launch-row seal
    /// ([`cuteafd_core::MlaBmsProgram::ALL`]).
    pub shared: [String; 3],
}

impl BmsPrograms {
    pub fn new(prefix: &str, layout: MlaKvLayout) -> Option<Self> {
        let owner = MlaSealOwner::new(layout, true)?;
        Some(Self { latent: format!("{prefix}_{LATENT_STEM}"), owner, shared: owner.names(prefix, MlaBmsNames::Tag) })
    }

    pub fn names(&self) -> [&String; 4] { let [open_write, seal, seal_from] = &self.shared; [&self.latent, open_write, seal, seal_from] }
}

/// One GPU's BMS device owners (RFC #402 C4, C8):
/// - the open-page staging of every BMS layer it holds: one open page per request slot;
/// - the seal list (`kv bms seal list`), reserved for ordered uploads;
/// - one packed operand arena: the writers' BF16 latent and RoPE rows of one launch (the latent
///   rows are also the launch rows a launch-row seal reads) and each wave slot's per-row
///   staging slot (`slots.{wave}`);
/// - the pinned host source of the uploaded staging slots.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BmsOwners {
    pub staging: BmsStaging,
    pub seals: BmsSealList,
    pub operands: WeightArenaLayout,
    pub uploads: WeightArenaLayout,
    /// Request slots: the staging slots.
    pub sequences: usize,
    pub rows: usize,
    pub waves: usize,
}

impl BmsOwners {
    /// The owners of `gpu` holding `layers` BMS layers for `sequences` request slots, launches
    /// of at most `rows` rows (prefill units and decode alike) in `waves` wave slots.
    pub fn new(family: &str, gpu: usize, layers: usize, sequences: usize, decode_rows: usize, rows: usize,
        waves: usize) -> Result<Self> {
        let staging = BmsStaging::new(sequences, layers, KV_BMS_MLA_CHANNELS, decode_rows)?;
        let seals = BmsSealList::new(sequences, rows)?;
        let slot_bytes = rows.checked_mul(4).context("BMS staging slots overflow")?;
        let uploaded = (0..waves).map(|wave| (format!("slots.{wave}"), slot_bytes)).collect::<Vec<_>>();
        let latent = rows.checked_mul(KV_BMS_MLA_CHANNELS * 2).context("BMS writer rows overflow")?;
        let rope = rows.checked_mul(MLA_ROPE_DIMS * 2).context("BMS writer rows overflow")?;
        let operands = WeightArenaLayout::new(Self::operands_id(family, gpu),
            [("latent".to_owned(), latent), ("rope".to_owned(), rope)].into_iter().chain(uploaded.iter().cloned()))?;
        let uploads = WeightArenaLayout::new(Self::uploads_id(family, gpu), uploaded)?;
        Ok(Self { staging, seals, operands, uploads, sequences, rows, waves })
    }

    /// The staging owner's ID (its group is [`cuteafd_core::KV_BMS_STAGING_OWNER`]).
    pub fn staging_id(family: &str, gpu: usize) -> String { format!("{family}.cache.{gpu}.bms_staging") }

    /// The seal list's ID (its group is [`cuteafd_core::KV_BMS_SEAL_LIST_OWNER`]) and the ID of
    /// its pinned ordered-upload staging.
    pub fn seal_list_id(family: &str, gpu: usize) -> String { format!("{family}.bms.{gpu}.seal_list") }

    pub fn seal_upload_id(family: &str, gpu: usize) -> String { format!("{family}.bms.{gpu}.seal_list.upload") }

    /// A ContextSplit rank's second seal list, over its gathered-prefill staging (#483), and its
    /// pinned ordered-upload staging: [`Self::seal_bytes`] each.
    pub fn gathered_seal_list_id(family: &str, gpu: usize) -> String { format!("{family}.bms.{gpu}.gathered_seal_list") }

    pub fn gathered_seal_upload_id(family: &str, gpu: usize) -> String { format!("{family}.bms.{gpu}.gathered_seal_list.upload") }

    pub fn operands_id(family: &str, gpu: usize) -> String { format!("{family}.bms.{gpu}.operands") }

    pub fn uploads_id(family: &str, gpu: usize) -> String { format!("{family}.bms.{gpu}.uploads") }

    /// Bytes of the staging buffer.
    pub fn staging_bytes(&self) -> Result<u64> { Ok(self.staging.bytes()?) }

    /// Bytes of the seal list (device) and of its pinned upload staging alike.
    pub fn seal_bytes(&self) -> Result<u64> { Ok(self.seals.bytes()?) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::{PhysicalKvLayout, KV_BMS_SEAL_LIST_OWNER, KV_BMS_STAGING_OWNER};

    #[test]
    fn only_bms_records_load_the_bms_programs() {
        for &layout in MlaKvLayout::ALL { assert_eq!(BmsPrograms::new("hy4", layout), None, "{layout:?}"); }
        let programs = BmsPrograms::new("hy4f2", MlaKvLayout::I4mRopeI8).unwrap();
        assert_eq!(programs.names(), ["hy4f2_mla_bms_latent", "hy4f2_mla_bms_open_write_i4m_i8", "hy4f2_mla_bms_seal_i4m_i8",
            "hy4f2_mla_bms_seal_from_i4m_i8"]);
        assert_eq!(programs.owner.page().stride(), 23_616);
    }

    #[test]
    fn owners_are_sized_from_the_shared_staging_and_launch_extents() {
        // Hy4: 78 BMS layers, 8 slots, 8192-row units in two waves: one open page per slot and
        // layer, and a seal list of 8 + 8192 / 64 entries of 16 B.
        let owners = BmsOwners::new("hy4", 1, 78, 8, 64, 8192, 2).unwrap();
        assert_eq!(owners.staging_bytes().unwrap(), 8 * 78 * 64 * 512 * 2);
        assert_eq!(owners.staging.owner().unwrap().name, KV_BMS_STAGING_OWNER);
        assert_eq!(owners.seals.owner().unwrap(), cuteafd_core::memory_policy::ReserveComponent {
            name: KV_BMS_SEAL_LIST_OWNER.into(), bytes: (8 + 128) * 16 });
        assert_eq!(owners.seal_bytes().unwrap(), (8 + 128) * 16);
        assert_eq!(owners.operands.view("latent").unwrap().bytes(), 8192 * 512 * 2);
        assert_eq!(owners.operands.view("rope").unwrap().bytes(), 8192 * 64 * 2);
        for name in ["slots.0", "slots.1"] {
            assert_eq!(owners.operands.view(name).map(|view| view.bytes()), owners.uploads.view(name).map(|view| view.bytes()), "{name}");
        }
        assert_eq!(owners.uploads.view("slots.1").unwrap().bytes(), 8192 * 4);
        assert_eq!((owners.operands.id(), owners.uploads.id()), ("hy4.bms.1.operands", "hy4.bms.1.uploads"));
        assert_eq!(BmsOwners::staging_id("hy4_flash", 0), "hy4_flash.cache.0.bms_staging");
        // A verify window never crosses a page end, so DECODE_ROWS above 64 is refused.
        assert!(BmsOwners::new("hy4", 0, 78, 8, 65, 8192, 1).is_err());
    }
}
