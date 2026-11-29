//! Target runtime geometry shared by cache allocation and admission.
//! These are E2's actual layouts, not an alternate attention implementation.
use super::{kv, Ernie55FlashConfig, KvAdmission, KvFormats};
use anyhow::{ensure, Result};

/// One logical prefix page is shared by every coordinator rank. MLA layers are
/// owned per layer, whereas each rank holds a copy of every HCA page.
#[derive(Debug, Clone, Copy)]
pub struct TargetCacheGeometry {
    pub pages: usize,
    pub slots: usize,
    pub marks: usize,
    pub kv: KvAdmission,
}

impl TargetCacheGeometry {
    pub fn new(cfg: &Ernie55FlashConfig, rank: usize, ranks: usize, pages: usize,
        slots: usize, marks: usize, formats: KvFormats) -> Result<Self> {
        ensure!(matches!(ranks, 1 | 2) && rank < ranks, "ERNIE target rank geometry");
        ensure!(pages > 0 && slots > 0 && slots <= kv::SLOT_CAPACITY as usize,
            "ERNIE target cache capacity");
        Ok(Self { pages, slots, marks, kv: KvAdmission::new(cfg, rank, ranks, false, formats) })
    }

    pub fn page_bytes(self) -> u64 { self.kv.unit_bytes() }

    /// Both complete pending planes are preserved: E2's circular state has
    /// 256 rows, not the 128 source rows in one compression group.
    pub fn mark_bytes(self) -> u64 { self.kv.swa_ring_bytes() + self.kv.pending_bytes() }

    pub fn pool_bytes(self) -> u64 { self.pages as u64 * self.page_bytes() }
    pub fn live_state_bytes(self) -> u64 { self.slots as u64 * self.mark_bytes() }
    pub fn snapshot_bytes(self) -> u64 { self.marks as u64 * self.mark_bytes() }

    /// One temporary SWA bank per HCA layer, reused only after attention and
    /// ring commit on its owning stream.
    pub fn swa_stage_bytes(self, rows: usize) -> u64 {
        (rows * kv::HCA_RECORD_BYTES * self.kv.hca_layers) as u64
    }

    /// Copy a prefix tail's completed HCA records. E2 stores the two 576-byte
    /// payloads first, then two 8-byte scales, then page padding.
    pub fn hca_tail_segments(rows: usize) -> [(usize, usize); 2] {
        let complete = rows.min(kv::HCA_SOURCE_PAGE) / super::config::HCA_RATIO as usize;
        [(0, complete * kv::HCA_PAYLOAD_BYTES),
         (2 * kv::HCA_PAYLOAD_BYTES, complete * kv::HCA_SCALE_BYTES)]
    }

    /// The first incomplete compression group's source position.
    pub fn pending_start(len: usize) -> usize {
        len / super::config::HCA_RATIO as usize * super::config::HCA_RATIO as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_pages_and_marks_match_admission() {
        let cfg = Ernie55FlashConfig::from_hf(&serde_json::from_str(
            include_str!("fixtures/config.json")).unwrap()).unwrap();
        for mla in [cuteafd_core::MlaKvLayout::Bf16, cuteafd_core::MlaKvLayout::Fp8] {
            let formats = KvFormats { mla, ..KvFormats::DEFAULT };
            let one = TargetCacheGeometry::new(&cfg, 0, 1, 1024, 64, 2, formats).unwrap();
            let pair = [0, 1].map(|rank|
                TargetCacheGeometry::new(&cfg, rank, 2, 1024, 64, 2, formats).unwrap());
            assert_eq!(pair[0].page_bytes(), pair[1].page_bytes());
            assert_eq!(pair[0].page_bytes() + pair[1].page_bytes(),
                one.page_bytes() + one.kv.hca_bytes(kv::UNIT_TOKENS));
            assert_eq!(one.mark_bytes(), 37 * (128 * 584 + 2 * 256 * 512 * 4));
            assert_eq!(one.snapshot_bytes(), 2 * one.mark_bytes());
            assert_eq!(one.pool_bytes(), one.kv.pool_bytes(1024 * kv::UNIT_TOKENS));
        }
    }

    #[test]
    fn tail_copies_only_completed_groups_and_their_scales() {
        for (len, segments, pending) in [
            (127, [(0, 0), (1152, 0)], 0),
            (128, [(0, 576), (1152, 8)], 128),
            (129, [(0, 576), (1152, 8)], 128),
            (255, [(0, 576), (1152, 8)], 128),
            (256, [(0, 1152), (1152, 16)], 256),
        ] {
            assert_eq!(TargetCacheGeometry::hca_tail_segments(len), segments);
            assert_eq!(TargetCacheGeometry::pending_start(len), pending);
        }
    }
}
