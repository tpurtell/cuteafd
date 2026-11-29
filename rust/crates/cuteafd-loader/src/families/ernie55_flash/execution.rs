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

/// One ordinary target unit's rowwise workspaces. Rank-local, and distinct
/// from the static weight arena, projection route scratch, cache, global
/// phase table, and expert-transport owners. DSA scratch is not claimed here.
pub fn ordinary_unit_layout(rows: usize, ranks: usize) -> Result<crate::serving_capacity::WeightArenaLayout> {
    ensure!((1..=4096).contains(&rows) && matches!(ranks,1|2), "ERNIE ordinary unit geometry");
    let bf = |width:usize| rows*width*2;
    let fp = |width:usize| rows*width*4;
    let local_heads=64/ranks;
    let local_groups=8/ranks;
    let partial=if ranks==2 {4} else {2};
    let planes=[
        ("residual",bf(4*4096)),("residual_next",bf(4*4096)),("normalized",bf(4096)),
        ("post",fp(4)),("comb",fp(16)),("mhc_scratch",fp(64*25)),
        ("q_down",bf(1024)),("q_latent",bf(1024)),("q_raw",bf(local_heads*512)),
        ("query",bf(local_heads*512)),("kv",bf(512)),("compress_kv",bf(512)),("compress_gate",bf(512)),
        ("attention",bf(local_heads*512)),("lse",fp(local_heads)),("vha_partial",fp(16*512)),
        ("vha_sum",fp(16*512)),("mixed",bf(local_heads*512)),
        ("group_in",bf(4096)),("group_out",bf(1024)),("grouped",bf(local_groups*1024)),
        ("gate_logits",bf(local_groups*1024)),("gated",bf(local_groups*1024)),
        ("ffn_gate",bf(14336/ranks)),("ffn_up",bf(14336/ranks)),("ffn_activated",bf(14336/ranks)),
        ("partial",rows*4096*partial),("sum",fp(4096)),("delta",bf(4096)),
        ("route_ids",fp(10)),("route_weights",fp(10)),("router_scratch",rows*4096),
        ("latent",bf(2048)),("latent_partial",fp(2048)),("latent_sum",fp(2048)),
        ("latent_norm",bf(2048)),("latent_output",bf(4096)),
    ];
    crate::serving_capacity::WeightArenaLayout::new("ernie55_flash.ordinary_unit",planes.into_iter().map(|(n,b)|(n.into(),b)))
}

#[test]
fn ordinary_unit_views_match_target_geometry() -> Result<()> {
    for rows in [1,64,2752,4096] {
        for ranks in [1,2] {
            let plan=ordinary_unit_layout(rows,ranks)?;
            assert_eq!(plan.view("vha_partial").unwrap().bytes(),rows*16*512*4);
            assert_eq!(plan.view("query").unwrap().bytes(),rows*64/ranks*512*2);
            assert_eq!(plan.view("group_in").unwrap().bytes(),rows*4096*2);
            assert_eq!(plan.view("latent_sum").unwrap().bytes(),rows*2048*4);
            assert_eq!(plan.view("ffn_activated").unwrap().bytes(),rows*14336/ranks*2);
            assert_eq!(plan.view("partial").unwrap().bytes(),rows*4096*if ranks==1 {2}else{4});
            assert_eq!(plan.payload_bytes()+plan.padding_bytes(),plan.bytes());
        }
    }
    Ok(())
}
