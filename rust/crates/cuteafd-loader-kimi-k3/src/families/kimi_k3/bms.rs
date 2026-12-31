//! Kimi BMS candidate admission geometry. The fused rank-norm writes the
//! BMS launch rows itself: no separate latent/RoPE pre-pass arena is needed.
//! Private prefill binds these exact owners. Public BMS admission remains disabled.
use anyhow::{ensure, Context, Result};
use cuteafd_core::{BmsLaunchRows, BmsMarkSegment, BmsSealList, BmsStaging, MlaKvLayout,
    KV_BMS_LAUNCH_ROWS_OWNER, KV_BMS_MLA_CHANNELS, KV_BMS_SEAL_LIST_OWNER,
    KV_BMS_SEAL_ROWS, KV_BMS_STAGING_OWNER};
use cuteafd_loader_placement::{placement::planner::Allocation, placement::planner::Lifetime, placement::planner::Location};
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
use cuteafd_core::memory_layout::Category;

/// Candidate rank-local owners for one execution lane. ContextSplit keeps a
/// full open-page staging slot per request and resident MLA layer on BOTH
/// ranks; only a request's current page owner stages live rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KimiBmsOwners {
    pub layout: MlaKvLayout,
    pub rank: usize,
    pub layers: Vec<usize>,
    pub staging: BmsStaging,
    pub launch_rows: BmsLaunchRows,
    pub seals: BmsSealList,
    pub metadata_banks: usize,
    pub metadata: WeightArenaLayout,
    pub uploads: WeightArenaLayout,
    pub marks: usize,
    pub commit_entries: usize,
}

impl KimiBmsOwners {
    #[allow(clippy::too_many_arguments)]
    pub fn new(layout: MlaKvLayout, rank: usize, layers: Vec<usize>, sequences: usize,
        marks: usize, decode_rows: usize, unit_rows: usize, metadata_banks: usize,
        context_split: bool) -> Result<Option<Self>> {
        if !layout.is_bms() || layers.is_empty() { return Ok(None); }
        ensure!(rank < 2 && sequences > 0 && (1..=64).contains(&decode_rows)
            && (64..=4096).contains(&unit_rows) && unit_rows >= decode_rows
            && metadata_banks > 0 && layers.windows(2).all(|pair| pair[0] < pair[1]),
            "invalid Kimi BMS candidate owner geometry");
        let rows = unit_rows.max(decode_rows);
        let staging = BmsStaging::new(sequences, layers.len(), KV_BMS_MLA_CHANNELS, decode_rows)?;
        let launch_rows = BmsLaunchRows { rows, channels: KV_BMS_MLA_CHANNELS };
        let seals = BmsSealList::new(sequences, rows)?;
        // A resumed unit ends within its first page. Aligned units touch at most ceil(rows / 64).
        // At most ceil(touched pages / 2) belong to a physical parity rank.
        let commit_entries = if context_split { rows.div_ceil(KV_BMS_SEAL_ROWS).div_ceil(2) } else { 0 };
        let slots = rows.checked_mul(4).context("Kimi BMS metadata slot bytes overflow")?;
        let commit = commit_entries.checked_mul(4).context("Kimi BMS commit metadata overflow")?;
        let mut operands = Vec::new();
        for bank in 0..metadata_banks {
            operands.push((format!("staging_slots.{bank}"), slots));
            if context_split {
                // Before- and after-attention page commits must keep distinct
                // immutable lists while their kernels are queued. Each phase
                // can reference at most commit_entries local pages.
                for phase in ["before", "after"] {
                    for part in ["logical", "physical"] {
                        // A packed decode has one independent writable page
                        // per row. The paired writer indexes bank zero by first row.
                        let extent = if bank == 0 && phase == "after" { commit.max(decode_rows * 4) }
                            else { commit };
                        operands.push((format!("commit.{phase}.{part}.{bank}"), extent));
                    }
                }
            }
        }
        let metadata = WeightArenaLayout::new(format!("kimi_k3.bms.{rank}.metadata"), operands.iter().cloned())?;
        let uploads = WeightArenaLayout::new(format!("kimi_k3.bms.{rank}.uploads"), operands)?;
        let value = Self { layout, rank, layers, staging, launch_rows, seals, metadata_banks, metadata, uploads, marks, commit_entries };
        value.mark_bytes()?;
        value.launch_rows.bytes()?;
        value.seals.bytes()?;
        Ok(Some(value))
    }

    pub fn mark_segment(&self) -> BmsMarkSegment { self.staging.mark_segment() }

    pub fn mark_bytes(&self) -> Result<u64> {
        let bytes = self.mark_segment().checked_bytes().context("Kimi BMS mark segment overflow")?;
        Ok(u64::try_from(bytes.checked_mul(self.marks).context("Kimi BMS mark backing overflow")?)?)
    }

    pub fn layer_ordinal(&self, layer: usize) -> Option<usize> { self.layers.binary_search(&layer).ok() }

    /// One outstanding verify batch of at most 64 rows. Each rank can own
    /// every proposal. Closed-page headers are produced only at acceptance.
    pub fn provisional_bytes(&self) -> Result<usize> {
        self.layers.len().checked_mul(self.layout.record_bytes() * KV_BMS_SEAL_ROWS)
            .context("Kimi BMS provisional page bytes overflow")
    }

    /// Every independently named backing, exactly once. These are declared
    /// allocation extents, never measured receipts or synthetic addresses.
    pub fn allocations(&self) -> Result<Vec<Allocation>> {
        let rank = self.rank;
        let gpu = Location::coordinator(u8::try_from(rank)?);
        let p = |id: String, loc, bytes, category, group: &str| {
            Allocation::buffer(id, loc, bytes, Lifetime::TARGET, category, group)
        };
        let mut out = vec![
            p(format!("kimi_k3.cache.{rank}.bms_staging"), gpu, self.staging.bytes()?,
                Category::Kv, KV_BMS_STAGING_OWNER),
            p(format!("kimi_k3.bms.{rank}.launch_rows"), gpu, self.launch_rows.bytes()?,
                Category::Workspace, KV_BMS_LAUNCH_ROWS_OWNER),
            p(format!("kimi_k3.bms.{rank}.seal_list"), gpu, self.seals.bytes()?,
                Category::Kv, KV_BMS_SEAL_LIST_OWNER),
            p(format!("kimi_k3.bms.{rank}.seal_list.upload"), Location::PINNED, self.seals.bytes()?,
                Category::Staging, "BMS seal list upload"),
            p(self.metadata.id().into(), gpu, self.metadata.bytes() as u64, Category::Workspace, cuteafd_core::KV_BMS_STAGING_SLOTS_OWNER),
            p(self.uploads.id().into(), Location::PINNED, self.uploads.bytes() as u64, Category::Staging, "BMS metadata uploads"),
        ];
        if self.commit_entries > 0 {
            out.push(p(format!("kimi_k3.bms.{rank}.provisional"), gpu, self.provisional_bytes()? as u64,
                Category::Workspace, KV_BMS_STAGING_OWNER));
        }
        if self.marks > 0 {
            out.push(p(format!("kimi_k3.cache.{rank}.bms_marks"), gpu, self.mark_bytes()?,
                Category::Prefix, "exact retained BMS open-page prefix marks"));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    #[test]
    fn fused_owner_plan_charges_each_rank_once_with_no_rope_prepass() -> Result<()> {
        let cfg = super::super::config::KimiK3Config::from_hf(&super::super::config::tests::release_config())?;
        let layers = cfg.attention.iter().enumerate().filter_map(|(layer, kind)|
            (*kind == super::super::config::KimiAttention::Mla).then_some(layer)).collect::<Vec<_>>();
        for layout in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8] {
        let left = KimiBmsOwners::new(layout, 0, layers.clone(), 8, 3, 64, 4096, 2, true)?.unwrap();
        let right = KimiBmsOwners::new(layout, 1, layers.clone(), 8, 3, 64, 4096, 2, true)?.unwrap();
        let mut ids = BTreeSet::new();
        for o in [&left, &right] {
            assert_eq!(o.staging.bytes()?, 8 * 24 * 65536);
            assert_eq!(o.mark_bytes()?, 3 * 24 * 65536);
            assert_eq!(o.launch_rows.bytes()?, 4096 * 1024);
            assert_eq!(o.seals.bytes()?, (8 + 64) * 16);
            assert_eq!(o.commit_entries, 32);
            assert_eq!(o.provisional_bytes()?, 24 * 64 * layout.record_bytes());
            let allocations = o.allocations()?;
            let provisional = allocations.iter().find(|a| a.id.ends_with(".provisional")).unwrap();
            assert_eq!(provisional.bytes, o.provisional_bytes()? as u64);
            assert_eq!(provisional.category, Category::Workspace);
            assert_eq!(provisional.group, KV_BMS_STAGING_OWNER);
            assert_eq!(allocations.iter().filter(|a| a.group == KV_BMS_STAGING_OWNER).map(|a| a.bytes).sum::<u64>(),
                o.staging.bytes()? + o.provisional_bytes()? as u64);
            assert_eq!(o.layer_ordinal(7), Some(1));
            assert_eq!(o.layer_ordinal(4), None);
            assert!(o.metadata.view("rope").is_none() && o.metadata.view("latent").is_none());
            assert_eq!(o.metadata.view("staging_slots.1").unwrap().bytes(), 4096 * 4);
            assert_eq!(o.metadata.view("commit.before.logical.1").unwrap().bytes(), 32 * 4);
            assert_eq!(o.metadata.view("commit.after.physical.0").unwrap().bytes(), 64 * 4);
            assert_eq!(o.metadata.views(), o.uploads.views());
            for a in allocations {
                assert!(a.bytes > 0 && a.view.is_none() && ids.insert(a.id.clone()));
                assert_ne!(a.group, "other");
            }
        }
        }
        assert!(KimiBmsOwners::new(MlaKvLayout::Fp8, 0, vec![3], 8, 3, 64, 4096, 2, true)?.is_none());
        assert!(KimiBmsOwners::new(MlaKvLayout::I4m, 0, vec![3], 8, 3, 128, 4096, 2, true).is_err());
        let one = KimiBmsOwners::new(MlaKvLayout::I4m, 0, vec![3], 8, 0, 64, 64, 1, false)?.unwrap();
        assert_eq!(one.commit_entries, 0);
        assert_eq!(one.allocations()?.len(), 6);
        assert_eq!(one.metadata.views().len(), 1);
        Ok(())
    }
}
