//! Target runtime geometry shared by cache allocation and admission.
//! These are E2's actual layouts, not an alternate attention implementation.
mod section_scratch;
use section_scratch::SectionScratch;

use super::{kv, Ernie55FlashConfig, KvAdmission, KvFormats};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;

/// One prefix page spans all coordinator ranks. MLA records partition by
/// layer or by physical page parity; each rank retains every HCA page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetCacheGeometry {
    pub pages: usize,
    pub slots: usize,
    pub marks: usize,
    pub kv: KvAdmission,
}

impl TargetCacheGeometry {
    pub fn new(cfg: &Ernie55FlashConfig, rank: usize, ranks: usize, pages: usize,
        slots: usize, marks: usize, draft: bool, formats: KvFormats) -> Result<Self> {
        Self::for_rank(cfg, rank, ranks, pages, slots, marks, draft, formats, false)
    }

    pub fn for_rank(cfg: &Ernie55FlashConfig, rank: usize, ranks: usize, pages: usize,
        slots: usize, marks: usize, draft: bool, formats: KvFormats, context: bool) -> Result<Self> {
        ensure!(matches!(ranks, 1 | 2) && rank < ranks && (!context || ranks == 2), "ERNIE target rank geometry");
        ensure!(pages > 0 && slots > 0 && slots <= kv::SLOT_CAPACITY as usize,
            "ERNIE target cache capacity");
        Ok(Self { pages, slots, marks, kv: KvAdmission::for_rank(cfg, rank, ranks, draft, formats, context) })
    }

    pub fn mla_pages(self) -> usize {
        match self.kv.context_rank {
            Some(0) => self.pages.div_ceil(2),
            Some(_) => self.pages / 2,
            None => self.pages,
        }
    }

    pub fn page_bytes_for(self, page: usize) -> u64 { self.kv.page_bytes(page) }

    /// Both complete pending planes are preserved: E2's circular state has
    /// 256 rows, not the 128 source rows in one compression group. BMS pages
    /// add the open-page segment of every owned MLA layer after them.
    pub fn mark_bytes(self) -> u64 { Self::kv_mark_bytes(&self.kv) }

    fn kv_mark_bytes(kv: &KvAdmission) -> u64 {
        let base = kv.swa_ring_bytes() + kv.pending_bytes();
        match kv.bms_mark_segment() {
            Some(segment) => segment.extend(base as usize).expect("ERNIE BMS mark segment fits").1 as u64,
            None => base,
        }
    }

    /// Offset of the BMS open-page segment in a mark (`None` without BMS pages).
    pub fn bms_mark_offset(self) -> Option<usize> {
        let base = (self.kv.swa_ring_bytes() + self.kv.pending_bytes()) as usize;
        Some(self.kv.bms_mark_segment()?.extend(base)?.0)
    }

    /// The open-page staging of this rank (RFC #402 C4): one open page per state slot and owned
    /// MLA layer; a page a prefill unit holds whole seals from the launch's own latent rows and
    /// is never staged. ERNIE verifies at most 64 rows a step ([`super::fit::FitRequest`] refuses
    /// more), so no window spans two pages.
    pub fn bms_staging(self) -> Result<Option<cuteafd_core::BmsStaging>> {
        Ok(self.kv.bms_staging(self.slots, cuteafd_core::KV_BMS_SEAL_ROWS)?)
    }

    /// The seal list of a BMS launch of at most `rows` rows on this rank (RFC #402 C4), its own
    /// named owner; `None` without BMS pages. A rank holds [`Self::bms_seal_lists`] of them.
    pub fn bms_seal_list(self, rows: usize) -> Result<Option<cuteafd_core::BmsSealList>> {
        if self.kv.bms_mark_segment().is_none() { return Ok(None); }
        Ok(Some(cuteafd_core::BmsSealList::new(self.slots, rows)?))
    }

    /// The seal lists of this rank: one per bank its seals write. Under ContextSplit a layer's
    /// owner seals its pages in both parity banks, each through its own list.
    pub fn bms_seal_lists(self) -> usize { bms_seal_lists(self.kv.context_rank.is_some()) }

    /// Bytes of every [`Self::bms_seal_list`] of this rank (0 without BMS pages).
    pub fn bms_seal_list_bytes(self, rows: usize) -> Result<u64> {
        Ok(match self.bms_seal_list(rows)? { Some(list) => list.bytes()? * self.bms_seal_lists() as u64, None => 0 })
    }

    /// Bytes of [`Self::bms_staging`] (0 without BMS pages).
    pub fn bms_staging_bytes(self) -> Result<u64> {
        Ok(match self.bms_staging()? { Some(staging) => staging.bytes()?, None => 0 })
    }

    /// Shared absolute end (u64), valid length and physical write cursor (u32 each).
    pub const DRAFT_CURSOR_BYTES: usize = cuteafd_core::DsparkRingKvLayout::CURSOR_BYTES;
    pub fn draft_mark_bytes(self) -> u64 {
        self.kv.formats.draft.mark_bytes(self.kv.dspark_stages).expect("validated ERNIE stage count") as u64
    }
    /// A single retained frontier holds the HCA and enabled draft state on every coordinator.
    pub fn total_mark_bytes(cfg: &Ernie55FlashConfig, ranks: usize, draft: bool, formats: KvFormats) -> u64 {
        (0..ranks).map(|rank| Self::rank_mark_bytes(cfg, rank, ranks, draft, formats)).sum()
    }

    /// The bytes one retained frontier charges against the mark budget. Every
    /// coordinator holds a full replica of the mark state (HCA rings, both
    /// pending planes and the draft rings), so a two-rank frontier retains no
    /// more state than a one-rank one: the budget counts one replica, and each
    /// device's arena holds the admitted slots of its own replica. Counting
    /// every replica would halve the slots on two RTX below the lane floor.
    pub fn budget_mark_bytes(cfg: &Ernie55FlashConfig, ranks: usize, draft: bool, formats: KvFormats) -> u64 {
        (0..ranks).map(|rank| Self::rank_mark_bytes(cfg, rank, ranks, draft, formats)).max().unwrap_or(0)
    }

    fn rank_mark_bytes(cfg: &Ernie55FlashConfig, rank: usize, ranks: usize, draft: bool, formats: KvFormats) -> u64 {
        let kv = KvAdmission::new(cfg, rank, ranks, draft, formats);
        Self::kv_mark_bytes(&kv) + formats.draft.mark_bytes(kv.dspark_stages)
            .expect("validated ERNIE stage count") as u64
    }

    /// Exact four slab classes of the shared host tier. The MLA layers
    /// partition across TP2; HCA records and all mark state are retained on
    /// each rank. The draft cursor travels with its own three ring images,
    /// not the target mark or an independently paged draft context.
    pub fn host_geometry_for_ranks(ranks: &[Self]) -> Result<cuteafd_core::prefix::HostCacheGeometry> {
        let first = ranks.first().context("ERNIE host geometry needs a coordinator")?;
        ensure!(matches!(ranks.len(), 1 | 2) && ranks.iter().all(|r|
            r.pages == first.pages && r.slots == first.slots && r.marks == first.marks
            && r.kv.formats == first.kv.formats
            && (r.kv.dspark_stages == 0 || r.kv.dspark_stages == first.kv.dspark_stages)),
            "ERNIE host snapshot rank geometry differs");
        let sum = |bytes: fn(Self) -> u64| ranks.iter().try_fold(0u64, |n, &r|
            n.checked_add(bytes(r))).context("ERNIE host snapshot slab bytes overflow");
        let context = first.kv.context_rank.is_some();
        ensure!(ranks.iter().enumerate().all(|(i, rank)| rank.kv.context_rank == context.then_some(i))
            && (!context || ranks.len() == 2), "ERNIE retained host MLA rank ownership differs");
        let page_bytes = ranks.iter().map(|r| r.page_bytes_for(0)).sum();
        ensure!(ranks.iter().map(|r| r.page_bytes_for(1)).sum::<u64>() == page_bytes,
            "ERNIE retained host page bytes depend on parity");
        Ok(cuteafd_core::prefix::HostCacheGeometry {
            unit_rows: kv::UNIT_TOKENS,
            page_bytes,
            mark_bytes: sum(Self::mark_bytes)?,
            draft_bytes: sum(Self::draft_mark_bytes)?,
            draft_page_bytes: 0,
        })
    }

    /// CPU-only layout from selected checkpoint and rank ownership; independent
    /// of physical pool length. Runtime uses the same slab sum over real ranks.
    pub fn host_geometry(cfg: &Ernie55FlashConfig, ranks: usize, draft: bool, formats: KvFormats)
        -> Result<cuteafd_core::prefix::HostCacheGeometry> {
        Self::host_geometry_with_draft_world(cfg, ranks, if draft { ranks } else { 0 }, formats)
    }

    pub fn host_geometry_with_draft_world(cfg: &Ernie55FlashConfig, ranks: usize, draft_world: usize, formats: KvFormats)
        -> Result<cuteafd_core::prefix::HostCacheGeometry> {
        ensure!(draft_world <= ranks, "ERNIE draft host geometry");
        let owners = (0..ranks).map(|rank| Self::new(cfg, rank, ranks, 1, 1, 1, rank < draft_world, formats))
            .collect::<Result<Vec<_>>>()?;
        Self::host_geometry_for_ranks(&owners)
    }

    /// Fail closed before admitting a quota unable to retain even one
    /// conversation (one target extent, two marks, optional draft ring).
    /// Delegates to the shared [`HostCacheGeometry::validate_quota`] check so
    /// every family reports the same minimum size and `0` disable hint.
    pub fn validate_host_quota(geometry: cuteafd_core::prefix::HostCacheGeometry,
        bytes: u64, min_tokens: u64) -> Result<()> {
        let chunk = geometry.chunk_bytes();
        ensure!(min_tokens > 0 && bytes > 0,
            "ERNIE host quota {bytes} B cannot retain its smallest exact conversation");
        geometry.validate_quota(bytes, chunk)?;
        ensure!(geometry.conversations(bytes, min_tokens, chunk) >= 1,
            "a host prefix cache of {} can store nothing at {min_tokens} tokens; set HOST_CACHE_BYTES higher, or to 0 to turn it off",
            cuteafd_core::prefix::format_host_cache_bytes(bytes));
        Ok(())
    }

    pub fn pool_bytes(self) -> u64 { self.kv.pool_bytes(self.pages as u64 * kv::UNIT_TOKENS) }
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
    fn context_pages_partition_mla_and_preserve_complete_host_slabs() -> Result<()> {
        let cfg = Ernie55FlashConfig::from_hf(&super::super::tests::published())?;
        for &mla in <cuteafd_core::MlaKvLayout as cuteafd_core::PhysicalKvLayout>::ALL {
            let formats = KvFormats { mla, ..KvFormats::DEFAULT };
            for pages in [1, 2, 3, 8192, 8193] {
                let make = |context| (0..2).map(|rank|
                    TargetCacheGeometry::for_rank(&cfg, rank, 2, pages, 4, 2, rank == 0, formats, context)
                ).collect::<Result<Vec<_>>>();
                let (layers, split) = (make(false)?, make(true)?);
                assert_eq!(TargetCacheGeometry::host_geometry_for_ranks(&split)?, TargetCacheGeometry::host_geometry_for_ranks(&layers)?);
                assert_eq!(split[0].mla_pages() + split[1].mla_pages(), pages);
                let tokens = pages as u64 * kv::UNIT_TOKENS;
                let bytes = |ranks: &[TargetCacheGeometry]| ranks.iter().map(|r| r.pool_bytes()).sum::<u64>();
                assert_eq!(bytes(&split), bytes(&layers));
                for (rank, geometry) in split.iter().enumerate() {
                    let k = geometry.kv;
                    let rows = geometry.mla_pages() as u64 * kv::UNIT_TOKENS;
                    assert_eq!(k.owned_mla_layers, 6);
                    assert_eq!(k.mla_bytes(tokens), 6 * rows * mla.record_bytes() as u64);
                    assert_eq!(k.indexer_bytes(tokens), 6 * rows * kv::INDEXER_KEY_BYTES as u64);
                    assert_eq!(k.hca_bytes(tokens), layers[rank].kv.hca_bytes(tokens));
                    assert_eq!(k.pool_tokens_in(k.pool_bytes(tokens)), tokens);
                    assert_eq!(k.pool_tokens_in(k.pool_bytes(tokens) - 1), tokens - kv::UNIT_TOKENS);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn retained_host_slabs_preserve_each_physical_rank_and_draft_state() -> Result<()> {
        let cfg = Ernie55FlashConfig::from_hf(&serde_json::from_str(
            include_str!("../../../../cuteafd-loader/src/families/ernie55_flash/fixtures/config.json"))?)?;
        for &mla in <cuteafd_core::MlaKvLayout as cuteafd_core::PhysicalKvLayout>::ALL {
            let formats = KvFormats { mla, ..KvFormats::DEFAULT };
            for ranks in [1, 2] {
                for draft in [false, true] {
                    let actual = (0..ranks).map(|r| TargetCacheGeometry::new(
                        &cfg, r, ranks, 8, 4, 7, draft, formats)).collect::<Result<Vec<_>>>()?;
                    let host = TargetCacheGeometry::host_geometry(&cfg, ranks, draft, formats)?;
                    assert_eq!(host, TargetCacheGeometry::host_geometry_for_ranks(&actual)?);
                    assert_eq!(host.unit_rows, 256);
                    // HCA has complete replicated pages, even though each rank
                    // owns only its own HCA heads in compute.
                    assert_eq!(host.page_bytes, 6 * (mla.record_bytes() as u64 + 132) * 256
                        + ranks as u64 * 37 * 1728);
                    assert_eq!(host.mark_bytes, actual.iter().map(|r| r.mark_bytes()).sum::<u64>());
                    assert_eq!(host.draft_bytes, if draft { ranks as u64 * (202752 + 16) } else { 0 });
                    assert_eq!(host.mark_bytes + host.draft_bytes,
                        TargetCacheGeometry::total_mark_bytes(&cfg, ranks, draft, formats));
                    assert_eq!(host.draft_page_bytes, 0);
                    let chunk = host.chunk_bytes();
                    assert!(host.required_bytes(32768, 8, chunk).is_some());
                    assert!(TargetCacheGeometry::validate_host_quota(host, 1, 256).is_err());
                    TargetCacheGeometry::validate_host_quota(host, 4 * chunk, 256)?;
                    assert_eq!(host.eviction_headroom_bytes(256).unwrap(),
                        [host.page_bytes, host.mark_bytes, host.draft_bytes, 0]);
                }
            }
        }
        assert!(TargetCacheGeometry::host_geometry(&cfg, 0, false, KvFormats::DEFAULT).is_err());
        assert!(TargetCacheGeometry::host_geometry(&cfg, 3, false, KvFormats::DEFAULT).is_err());
        Ok(())
    }

    #[test]
    fn typed_draft_ring_host_geometry_matches_owning_rank() -> Result<()> {
        use cuteafd_core::DsparkRingKvLayout::{Fp8, Bf16};
        let cfg = Ernie55FlashConfig::from_hf(&serde_json::from_str(include_str!("../../../../cuteafd-loader/src/families/ernie55_flash/fixtures/config.json"))?)?;
        for (draft, ring_bytes, mark_bytes) in [(Fp8, 12_976_128, 202_768), (Bf16, 25_165_824, 393_232)] {
            let formats = KvFormats { draft, ..KvFormats::DEFAULT };
            for (ranks, world) in [(1,0), (1,1), (2,0), (2,1), (2,2)] {
                let actual = (0..ranks).map(|r| TargetCacheGeometry::new(&cfg, r, ranks, 8, 64, 7,
                    r < world, formats)).collect::<Result<Vec<_>>>()?;
                let host = TargetCacheGeometry::host_geometry_with_draft_world(&cfg, ranks, world, formats)?;
                assert_eq!(host, TargetCacheGeometry::host_geometry_for_ranks(&actual)?);
                assert_eq!(host.draft_bytes, world as u64 * mark_bytes);
                assert_eq!(host.draft_page_bytes, 0);
                for (rank, geometry) in actual.iter().enumerate() {
                    assert_eq!(geometry.draft_mark_bytes(), if rank < world { mark_bytes } else { 0 });
                    assert_eq!(64 * geometry.kv.dspark_ring_bytes(), if rank < world { ring_bytes } else { 0 });
                    if rank < world {
                        for slots in [1, 4, 16, 17, 32, 64] {
                            assert_eq!(super::super::fit::draft_ring_arena(rank, slots, draft)?.bytes() as u64,
                                slots as u64 * ring_bytes / 64);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn target_pages_and_marks_match_admission() {
        let cfg = Ernie55FlashConfig::from_hf(&serde_json::from_str(
            include_str!("../../../../cuteafd-loader/src/families/ernie55_flash/fixtures/config.json")).unwrap()).unwrap();
        for &mla in <cuteafd_core::MlaKvLayout as cuteafd_core::PhysicalKvLayout>::ALL {
            let formats = KvFormats { mla, ..KvFormats::DEFAULT };
            let one = TargetCacheGeometry::new(&cfg, 0, 1, 1024, 64, 2, false, formats).unwrap();
            let pair = [0, 1].map(|rank|
                TargetCacheGeometry::new(&cfg, rank, 2, 1024, 64, 2, false, formats).unwrap());
            assert_eq!(one.page_bytes_for(0), 6 * (mla.record_bytes() as u64 + 132) * 256 + 37 * 1728);
            assert_eq!(pair[0].page_bytes_for(0), 3 * (mla.record_bytes() as u64 + 132) * 256 + 37 * 1728);
            assert_eq!(pair[0].page_bytes_for(0), pair[1].page_bytes_for(0));
            assert_eq!(pair[0].page_bytes_for(0) + pair[1].page_bytes_for(0),
                one.page_bytes_for(0) + one.kv.hca_bytes(kv::UNIT_TOKENS));
            assert_eq!(one.mark_bytes(), 37 * (128 * 584 + 2 * 256 * 512 * 4));
            assert_eq!(TargetCacheGeometry::total_mark_bytes(&cfg, 2, false, formats),
                pair.iter().map(|rank| rank.mark_bytes()).sum::<u64>());
            let draft = TargetCacheGeometry::new(&cfg, 0, 2, 1024, 64, 2, true, formats).unwrap();
            assert_eq!(draft.draft_mark_bytes(), 202752 + 16);
            assert_eq!(TargetCacheGeometry::total_mark_bytes(&cfg, 2, true, formats),
                pair.iter().map(|r| r.mark_bytes()).sum::<u64>() + 2 * draft.draft_mark_bytes());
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

/// Physical workspace owners of one ordinary resident rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkspaceAdmission {
    pub ordinary: usize,
    pub ordinary_slots: usize,
    pub attention: usize,
    pub projection: usize,
    pub mul1_prefill: Option<[(&'static str, usize); 2]>,
    pub phases: usize,
    pub head: usize,
    pub vocabulary_workspace: usize,
}

impl WorkspaceAdmission {
    pub fn new(rows: usize, head_rows: usize, rank: usize, ranks: usize, context: usize,
        mla_stride: usize, projection: usize, ordinary_slots: usize, state_slots: usize, context_mla: Option<cuteafd_core::MlaKvLayout>,
        bms: bool) -> Result<Self> {
        ensure!((1..=rows).contains(&head_rows), "ERNIE selected head capacity");
        ensure!((1..=cuteafd_loader_placement::serving_capacity::prefill_waves::MAX_WAVES as usize).contains(&ordinary_slots),
            "ERNIE ordinary prefill slot count");
        Ok(Self {
            ordinary_slots,
            ordinary: ordinary_unit_layout(rows, ranks)?.bytes(),
            attention: SectionLayout::for_placement(rows, context, mla_stride, ranks, state_slots, context_mla.map(|format| (format, head_rows)), bms)?.backing.bytes(),
            projection,
            mul1_prefill: None,
            phases: target_phase_bytes(context),
            head: target_head_layout(head_rows, rank, ranks)?.bytes(),
            vocabulary_workspace: cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE,
        })
    }
}

#[test]
fn admitted_waves_only_replicate_ordinary_slot_storage() -> Result<()> {
    let workspace = |slots| WorkspaceAdmission::new(64, 16, 0, 2, 4096, 576, 0, slots, 64, None, false);
    let mut baseline = workspace(1)?;
    let max = cuteafd_loader_placement::serving_capacity::prefill_waves::MAX_WAVES as usize;
    for waves in 1..=max {
        baseline.ordinary_slots = waves;
        assert_eq!(workspace(waves)?, baseline);
    }
    assert!(workspace(0).is_err());
    assert!(workspace(max + 1).is_err());
    Ok(())
}

/// One ordinary target unit's rowwise workspaces. Rank-local, and distinct
/// from the static weight arena, projection route scratch, cache, global
/// phase table, and expert-transport owners. Transient HCA/MLA/FFN planes share the serialized section workspace.
pub fn ordinary_unit_layout(rows: usize, ranks: usize) -> Result<cuteafd_loader_placement::serving_capacity::WeightArenaLayout> {
    ensure!((1..=4096).contains(&rows) && matches!(ranks,1|2), "ERNIE ordinary unit geometry");
    let bf = |width:usize| rows*width*2;
    let fp = |width:usize| rows*width*4;
    let partial=if ranks==2 {4} else {2};
    let planes=[
        ("tokens",fp(1)),("residual",bf(4*4096)),("residual_next",bf(4*4096)),("normalized",bf(4096)),
        ("post",fp(4)),("comb",fp(16)),("mhc_scratch",fp(64*25)),
        ("partial",rows*4096*partial),("sum",fp(4096)),("delta",bf(4096)),
        ("route_ids",fp(10)),("route_weights",fp(10)),("router_scratch",rows*4096),
        ("latent",bf(2048)),("latent_partial",fp(2048)),("latent_sum",fp(2048)),
        ("latent_norm",bf(2048)),("latent_output",bf(4096)),("shared_output",bf(4096)),
    ];
    cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new("ernie55_flash.ordinary_unit",planes.into_iter().map(|(n,b)|(n.into(),b)))
}

#[test]
fn ordinary_unit_views_match_target_geometry() -> Result<()> {
    for rows in [1,64,2752,4096] {
        for ranks in [1,2] {
            let plan=ordinary_unit_layout(rows,ranks)?;
            let section = SectionLayout::new(rows, 4096, 640, ranks, 64)?;
            assert_eq!(section.hca.view("vha_partial").unwrap().len(),rows*16*512*4);
            assert_eq!(section.hca.view("query").unwrap().len(),rows*64/ranks*512*2);
            assert_eq!(section.hca.view("group_in").unwrap().len(),rows*4096*2);
            assert_eq!(plan.view("latent_sum").unwrap().bytes(),rows*2048*4);
            assert_eq!(section.ffn.view("ffn_activated").unwrap().bytes(),rows*14336/ranks*2);
            assert_eq!(plan.view("partial").unwrap().bytes(),rows*4096*if ranks==1 {2}else{4});
            let compute = section.backing.view("compute").unwrap();
            assert_eq!(compute.bytes(), section.mla.bytes().max(section.hca.bytes()).max(section.ffn.bytes()));
            for (phase, ops) in [(&section.mla, section_scratch::MLA), (&section.hca, section_scratch::HCA)] {
                for op in ops {
                    for (i, name) in op.iter().enumerate() {
                        let span = phase.view(name).unwrap();
                        assert!(span.end <= compute.bytes() && span.start % 256 == 0);
                        for other in &op[i+1..] {
                            let other = phase.view(other).unwrap();
                            assert!(span.end <= other.start || other.end <= span.start);
                        }
                    }
                }
            }
            assert!(section.backing.view("pages").unwrap().offset() >= compute.bytes());
            assert!(section.ffn.views().keys().all(|name| plan.view(name).is_none()));
            assert_eq!(plan.payload_bytes()+plan.padding_bytes(),plan.bytes());
        }
    }
    Ok(())
}

#[test]
fn tp2_routed_ordinary_meet_uses_disjoint_native_precision_planes() -> Result<()> {
    use cuteafd_loader_placement::formats::trellis_core::CoreSplit;
    use super::weights::core_split;
    assert_eq!(core_split("model.layers.1.block_sparse_moe.shared_experts.w2"), CoreSplit::Input);
    assert_eq!(core_split("model.layers.1.block_sparse_moe.fc1_latent_proj"), CoreSplit::Whole);
    assert_eq!(core_split("model.layers.1.block_sparse_moe.fc2_latent_proj"), CoreSplit::Whole);
    for rows in [1, 64, 2048, 4096] {
        let plan = ordinary_unit_layout(rows, 2)?;
        let planes = [("partial", 4096 * 4), ("sum", 4096 * 4), ("shared_output", 4096 * 2),
            ("latent_partial", 2048 * 4), ("latent_sum", 2048 * 4), ("latent_norm", 2048 * 2)];
        let mut spans = Vec::new();
        for (name, row_bytes) in planes {
            let v = plan.view(name).expect("native routed plane");
            assert_eq!(v.bytes(), rows * row_bytes);
            spans.push(v.offset()..v.offset() + v.bytes());
        }
        for (i, a) in spans.iter().enumerate() {
            assert!(spans[i+1..].iter().all(|b| a.end <= b.start || b.end <= a.start));
        }
    }
    Ok(())
}

/// Three retained receive planes on each rank of one serialized ordinary
/// pair. Entry BF16 column halves use the OUTPUT plane (the draft wave's entry
/// uses VHA). Every reuse of a plane is ordered after its previous reader on
/// the other rank, by a device wait or, where none orders it, by a bilateral
/// fence (the daemon's ERNIE `executor::receive` ledger).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PairTransportAdmission {
    pub receive: [usize; 3],
    pub control: usize,
    pub progress: usize,
    pub abort: usize,
    pub decode_lane_bytes: usize,
}

impl PairTransportAdmission {
    pub const VHA: usize = 0;
    pub const OUTPUT: usize = 1;
    pub const LATENT: usize = 2;

    pub fn new(rows: usize, decode_rows: usize, diagnostics: bool) -> Result<Self> {
        ensure!((1..=4096).contains(&rows) && (1..=rows).contains(&decode_rows), "ERNIE TP2 ordinary exchange rows");
        let receive = [rows * 16 * 512 * 4, rows * 4096 * 4, rows * 2048 * 4];
        let storage = cuteafd_loader_placement::serving_capacity::PeerStorageLayout::new(receive.len(), receive[0], diagnostics)?;
        Ok(Self { receive, control: storage.control_bytes, progress: storage.progress_bytes,
            abort: 256, decode_lane_bytes: decode_rows * 4 * 4096 * 2 })
    }

    pub fn bytes_per_rank(self) -> usize {
        self.receive.iter().sum::<usize>() + self.control + self.progress + self.abort
    }
}

#[test]
fn ordinary_pair_transport_owns_each_receive_plane_once() -> Result<()> {
    for rows in [64, 2048, 4096] {
        let p = PairTransportAdmission::new(rows, 64, false)?;
        let ordinary = ordinary_unit_layout(rows, 2)?;
        assert_eq!(p.receive[PairTransportAdmission::VHA], ordinary.view("residual").unwrap().bytes());
        assert_eq!(p.receive[PairTransportAdmission::VHA], SectionLayout::new(rows, 4096, 640, 2, 64)?.hca.view("vha_partial").unwrap().len());
        assert_eq!(p.receive[PairTransportAdmission::OUTPUT], ordinary.view("partial").unwrap().bytes());
        assert_eq!(p.receive[PairTransportAdmission::LATENT], ordinary.view("latent_partial").unwrap().bytes());
        assert_eq!(p.bytes_per_rank(), rows * (32768 + 16384 + 8192) + 512);
        let diag = PairTransportAdmission::new(rows, 64, true)?;
        assert!(diag.progress > 0);
        assert_eq!(diag.bytes_per_rank(), p.bytes_per_rank() + diag.progress);
    }
    assert!(PairTransportAdmission::new(32, 64, false).is_err());
    Ok(())
}

/// E3 selector scratch, in ABI order. All six disjoint planes have fixed
/// row stride, independent of context or the live scan width.
pub const SELECTOR_SCRATCH: [(&str, usize); 6] = [
    ("logits", 2048 * 4), ("prefix", 4), ("values", 2048 * 4),
    ("indices", 2048 * 4), ("values_alt", 2048 * 4), ("indices_alt", 2048 * 4),
];

/// Split-K scratch stride (bytes per row) for ERNIE 5.5 Flash MLA-DSA and HCA.
pub const MLA_ATTENTION_SCRATCH_PER_ROW: usize = 528_384;
/// Four splits per head, each storing 512 FP32 accumulators and two FP32 softmax statistics.
pub const HCA_ATTENTION_SCRATCH_PER_ROW_TP1: usize = 526_336;
pub const HCA_ATTENTION_SCRATCH_PER_ROW_TP2: usize = 263_168;

pub fn hca_attention_scratch_per_row(ranks: usize) -> Result<usize> {
    match ranks {
        1 => Ok(HCA_ATTENTION_SCRATCH_PER_ROW_TP1),
        2 => Ok(HCA_ATTENTION_SCRATCH_PER_ROW_TP2),
        _ => anyhow::bail!("ERNIE HCA rank geometry"),
    }
}

/// The ordinary rank executes MLA, HCA and FFN sections in sequence on one
/// stream. TP2 fences both ranks at section boundaries. Each section owns a
/// disjoint set of operands while running, at offset zero of the same backing.
pub struct SectionLayout {
    pub backing: WeightArenaLayout,
    pub mla: SectionScratch,
    pub hca: SectionScratch,
    pub ffn: WeightArenaLayout,
}

impl SectionLayout {
    pub fn new(rows: usize, context: usize, kv_a_stride: usize, ranks: usize, state_slots: usize) -> Result<Self> {
        Self::for_placement(rows, context, kv_a_stride, ranks, state_slots, None, false)
    }

    /// `bms`: the MLA records are BMS pages (`i4m`, `i4m:i8`), whose pre-pass leaves each row's
    /// BF16 latent and RoPE key for the open-page writer, which takes each row's `i64` physical
    /// slot and staging slot ([`BMS_H2D_PLANES`]).
    pub fn for_placement(rows: usize, context: usize, kv_a_stride: usize, ranks: usize,
        state_slots: usize, context_mla: Option<(cuteafd_core::MlaKvLayout, usize)>, bms: bool) -> Result<Self> {
        ensure!(context_mla.is_none_or(|(_, decode)| ranks == 2 && (1..=128).contains(&decode) && decode <= rows), "ERNIE context scratch requires TP2");
        ensure!((1..=4096).contains(&rows) && (1..=1048576).contains(&context)
            && matches!(kv_a_stride,576|640) && matches!(ranks, 1|2), "ERNIE section geometry");
        super::fit::validate_state_slots(state_slots)?;
        let layout = |id, planes: Vec<(&str, usize)>| WeightArenaLayout::new(id,
            planes.into_iter().map(|(name, bytes)| (String::from(name), bytes)));
        let bf = |width: usize| rows * width * 2;
        let fp = |width: usize| rows * width * 4;
        let mla_planes = [
            ("q_a", bf(1024)), ("kv_a", bf(kv_a_stride)), ("q_b", bf(64*256)),
            ("iq", bf(64*128)), ("ik", bf(128)), ("iw", bf(64)),
            ("index_query", bf(64*128)), ("index_weights", fp(64)),
            ("lse", fp(64)), ("uv", bf(64*256)), ("vha", fp(16*256)),
            ("mixed", bf(64*256)), ("gate_logits", bf(64*256)), ("gated", bf(64*256)),
            ("q_c", bf(1024)), ("query", bf(64*576)), ("selected", fp(2176)), ("lengths", fp(1)),
            ("latent", bf(64*512)), ("attn_scratch", rows * MLA_ATTENTION_SCRATCH_PER_ROW),
        ].into_iter().chain(SELECTOR_SCRATCH.map(|(n, b)| (n, b * rows)));
        let mla = if let Some((format, _)) = context_mla {
            SectionScratch::new(mla_planes.chain([
                ("packed_mla", rows * format.record_bytes()), ("packed_index", rows * kv::INDEXER_KEY_BYTES),
            ]), section_scratch::CONTEXT_MLA)?
        } else {
            SectionScratch::new(mla_planes, section_scratch::MLA)?
        };
        let local_heads = 64/ranks;
        let local_groups = 8/ranks;
        let hca_scratch = rows * hca_attention_scratch_per_row(ranks)?;
        let hca = SectionScratch::new([
            ("q_down",bf(1024)),("q_latent",bf(1024)),("q_raw",bf(local_heads*512)),
            ("query",bf(local_heads*512)),("kv",bf(512)),("compress_kv",bf(512)),("compress_gate",bf(512)),
            ("attention",bf(local_heads*512)),("lse",fp(local_heads)),("attn_scratch", hca_scratch),
            ("vha_partial",fp(16*512)),
            ("vha_sum",fp(16*512)),("mixed",bf(local_heads*512)),
            ("group_in",bf(4096)),("group_out",bf(1024)),("grouped",bf(local_groups*1024)),
            ("gate_logits",bf(local_groups*1024)),("gated",bf(local_groups*1024)),
        ], section_scratch::HCA)?;
        let ffn = layout("ernie55_flash.ffn", vec![
            ("ffn_gate",bf(14336/ranks)),("ffn_up",bf(14336/ranks)),("ffn_activated",bf(14336/ranks)),
        ])?;
        // Metadata survives across section dispatches and has reserved H2D staging.
        let mut backing_planes = vec![
            ("compute", mla.bytes().max(hca.bytes()).max(ffn.bytes())),
            ("positions", fp(1)), ("slots", fp(1)), ("sequence_ids", fp(1)),
            ("decode_step_header", 16),
            ("compressor", fp(5)), ("swa_write_slots", fp(1)), ("swa_read_slots", fp(128)),
            ("pages", rows.min(state_slots) * context.div_ceil(kv::HCA_SOURCE_PAGE) * 4),
        ];
        if let Some((format, decode)) = context_mla {
            let stage_pages = context.div_ceil(kv::HCA_SOURCE_PAGE);
            let stage_tokens = stage_pages * kv::HCA_SOURCE_PAGE;
            backing_planes.extend([
                ("pack_slots", fp(1)), ("gather_pages", stage_pages * 4),
                // The gather copies whole units: a BMS unit's four pages with their headers.
                ("staged_mla", stage_tokens * kv::mla_token_bytes(format)),
                ("staged_index", stage_tokens * kv::INDEXER_KEY_BYTES),
                ("merged", bf(64*512)),
                ("peer_query", decode*64*576*2), ("peer_index_query", decode*64*128*2),
                ("peer_index_weights", decode*64*4), ("local_selected", decode*2176*4),
                ("local_lengths", decode*4), ("peer_latent", decode*64*512*2),
                ("peer_lse", decode*64*4), ("tile_bounds", decode*128*4),
            ]);
        }
        if bms {
            // Under ContextSplit the owner writes each row into its page's parity bank: one `i64`
            // physical slot plane per bank ([`bms_seal_lists`] banks).
            backing_planes.extend([("bms_latent", bf(512)), ("bms_rope", bf(64)),
                ("bms_slots", rows * 8 * bms_seal_lists(context_mla.is_some())), ("staging_slots", fp(1))]);
        }
        let backing = layout("ernie55_flash.section", backing_planes)?;
        Ok(Self { backing, mla, hca, ffn })
    }

    /// Byte range within the physical section's compute view.
    pub fn mla_operand(&self, name: &str) -> Option<std::ops::Range<usize>> {
        self.mla.view(name)
    }

}

/// The exact retained H2D staging destinations. Runtime reserves these same
/// views on its exclusive rank stream; no generic row/hidden host estimate.
pub const SECTION_H2D_PLANES: &[&str] = &[
    "decode_step_header",
    "positions", "slots", "sequence_ids", "pages", "compressor",
    "swa_write_slots", "swa_read_slots",
];

/// The H2D staging destinations a BMS launch adds: each row's physical and staging slot.
pub const BMS_H2D_PLANES: &[&str] = &["bms_slots", "staging_slots"];

/// The H2D staging destinations of a section.
pub fn section_h2d_planes(bms: bool) -> impl Iterator<Item = &'static str> {
    SECTION_H2D_PLANES.iter().chain(if bms { BMS_H2D_PLANES } else { &[] }).copied()
}

/// The banks one BMS rank writes and seals: both parity banks under ContextSplit (`split`),
/// otherwise its own.
pub const fn bms_seal_lists(split: bool) -> usize { if split { 2 } else { 1 } }

/// The pinned staging of every ordered H2D destination a rank reserves: the token staging of
/// its ordinary slots, the section's planes (the same [`SectionLayout`] the rank builds:
/// `context_mla` is a ContextSplit rank's record and decode rows, which adds `gather_pages` and,
/// on BMS pages, a physical slot plane per parity bank) and, on BMS pages, its seal lists
/// ([`bms_seal_lists`]).
pub fn ordered_h2d_pinned_bytes(rows: usize, context: usize, mla_stride: usize, ranks: usize, ordinary_slots: usize,
    state_slots: usize, bms: bool, context_mla: Option<(cuteafd_core::MlaKvLayout, usize)>) -> Result<u64> {
    let ordinary = ordinary_unit_layout(rows, ranks)?;
    let token_bytes = ordinary.view("tokens").context("ERNIE token staging view")?.bytes()
        .checked_mul(ordinary_slots).context("ERNIE ordinary token staging overflow")?;
    let section = SectionLayout::for_placement(rows, context, mla_stride, ranks, state_slots, context_mla, bms)?;
    let bytes = section_h2d_planes(bms).chain(context_mla.map(|_| "gather_pages")).try_fold(token_bytes, |sum, name| {
        let bytes = section.backing.view(name).with_context(|| format!("ERNIE {name} staging view"))?.bytes();
        sum.checked_add(bytes).context("ERNIE ordered H2D staging overflow")
    })?;
    let lists = bms_seal_lists(context_mla.is_some()) as u64;
    let seals = if bms { cuteafd_core::BmsSealList::new(state_slots, rows)?.bytes()? * lists } else { 0 };
    u64::try_from(bytes)?.checked_add(seals).context("ERNIE ordered H2D staging overflow")
}

#[test]
fn state_slots_size_only_section_page_table_and_staging() -> Result<()> {
    let rows = 128;
    let context = 32768;
    let base = SectionLayout::new(rows, context, 576, 2, 64)?;
    let old_pinned = ordered_h2d_pinned_bytes(rows, context, 576, 2, 3, 64, false, None)?;
    for slots in [1,4,16,17,32,64] {
        let section = SectionLayout::new(rows, context, 576, 2, slots)?;
        let delta = (64-slots) * context.div_ceil(kv::HCA_SOURCE_PAGE) * 4;
        assert_eq!(base.backing.bytes() - section.backing.bytes(), delta);
        assert_eq!(old_pinned - ordered_h2d_pinned_bytes(rows, context, 576, 2, 3, slots, false, None)?, delta as u64);
        assert_eq!(section.backing.view("pages").unwrap().bytes(), slots * context.div_ceil(kv::HCA_SOURCE_PAGE) * 4);
        for name in SECTION_H2D_PLANES.iter().copied().filter(|&name| name != "pages") {
            assert_eq!(base.backing.view(name), section.backing.view(name));
        }
    }
    for slots in [0,65] { assert!(SectionLayout::new(rows, context, 576, 2, slots).is_err()); }
    Ok(())
}

#[test]
fn ordered_h2d_pinned_inventory_uses_only_reserved_destinations() -> Result<()> {
    for ranks in [1, 2] {
        for rows in [64, 128, 4096] {
            let context = 32768;
            let state_slots = 64;
            let bytes = |slots| ordered_h2d_pinned_bytes(rows, context, 576, ranks, slots, state_slots, false, None);
            let token_bytes = rows as u64 * 4;
            // One 16-byte decode header per rank section (not per ordinary slot),
            // three scalar row fields, 5 compressor words, 1 SWA slot,
            // 128 SWA read slots and one fixed covering page table.
            let section_bytes = 16 + rows as u64 * (3 + 5 + 1 + 128) * 4
                + rows.min(state_slots) as u64 * context.div_ceil(kv::HCA_SOURCE_PAGE) as u64 * 4;
            assert_eq!(bytes(1)?, section_bytes + token_bytes);
            assert_eq!(bytes(2)?, section_bytes + 2 * token_bytes);
        }
    }
    Ok(())
}

pub fn target_phase_bytes(context: usize) -> usize { 2 * context * 64 * 4 }

#[test]
fn mla_unit_has_fixed_selector_scratch() -> Result<()> {
    for (rows, context) in [(1,4096), (64,8192)] {
        let layout = SectionLayout::new(rows, context, 640, 2, 64)?;
        let wider = SectionLayout::new(rows, context*2, 640, 2, 64)?;
        let original = SectionLayout::new(rows, context, 576, 2, 64)?;
        assert_eq!(original.mla_operand("kv_a").unwrap().len(), rows * 576 * 2);
        let mut total = 0;

        for (name, per_row) in SELECTOR_SCRATCH {
            let view = layout.mla_operand(name).unwrap();
            assert_eq!(view.len(), rows * per_row);
            assert_eq!(wider.mla_operand(name).unwrap().len(), view.len());

            total += view.len();
        }
        let query = layout.mla_operand("query").unwrap();
        let latent = layout.mla_operand("latent").unwrap();
        let attn_scratch = layout.mla_operand("attn_scratch").unwrap();
        assert!(query.end <= latent.start || latent.end <= query.start);
        assert!(attn_scratch.end <= query.start || query.end <= attn_scratch.start);
        // Across the ordered attention boundary the same backing becomes the UV projection.
        let uv = layout.mla_operand("uv").unwrap();
        assert!(attn_scratch.start < uv.end && uv.start < attn_scratch.end);
        assert_eq!(total, rows * 40964);
        assert_eq!(target_phase_bytes(context), context * 64 * 4 * 2);
        assert_eq!(layout.mla_operand("kv_a").unwrap().len(), rows * 640 * 2);
        assert_eq!(layout.mla_operand("selected").unwrap().len(), rows * 2176 * 4);
        assert_eq!(attn_scratch.len(), rows * MLA_ATTENTION_SCRATCH_PER_ROW);
        let q_c = layout.mla_operand("q_c").unwrap();
        assert!(q_c.end <= attn_scratch.start || attn_scratch.end <= q_c.start);
        assert_eq!(layout.hca.view("attn_scratch").unwrap().len(), rows * hca_attention_scratch_per_row(2)?);
        let q_latent = layout.hca.view("q_latent").unwrap();
        let hca_scratch = layout.hca.view("attn_scratch").unwrap();
        assert!(q_latent.end <= hca_scratch.start || hca_scratch.end <= q_latent.start);
    }
    Ok(())
}

/// Head rows are selected by the scheduler, independently of the forward-unit
/// row capacity. Only the entry rank owns full vocabulary/multimax storage.
pub fn target_head_layout(rows: usize, rank: usize, ranks: usize) -> Result<cuteafd_loader_placement::serving_capacity::WeightArenaLayout> {
    ensure!((1..=4096).contains(&rows) && matches!(ranks, 1 | 2) && rank < ranks,
        "ERNIE head workspace geometry");
    let mut planes = vec![("features", rows * 4096 * 2), ("logits", rows * (201216 / ranks) * 4)];
    if rank == 0 {
        planes.extend([("residual", rows * 4 * 4096 * 2), ("collapsed", rows * 4096 * 2),
            ("transformed", rows * 201216 * 4)]);
        if ranks == 2 { planes.push(("full", rows * 201216 * 4)); }
    }
    cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new("ernie55_flash.head_unit",
        planes.into_iter().map(|(name, bytes)| (name.into(), bytes)))
}

#[test]
fn target_head_workspace_tracks_selected_rows_and_rank_ownership() -> Result<()> {
    let one = target_head_layout(3, 0, 1)?;
    let lead = target_head_layout(3, 0, 2)?;
    let peer = target_head_layout(3, 1, 2)?;
    assert_eq!(one.view("logits").unwrap().bytes(), 3 * 201216 * 4);
    assert_eq!(lead.view("logits").unwrap().bytes(), 3 * 100608 * 4);
    assert_eq!(peer.view("logits").unwrap().bytes(), 3 * 100608 * 4);
    assert_eq!(lead.view("full").unwrap().bytes(), 3 * 201216 * 4);
    assert!(one.view("full").is_none());
    assert!(peer.view("transformed").is_none());
    assert!(peer.view("residual").is_none());
    Ok(())
}

#[test]
fn target_head_admits_full_65_and_128_rows_without_truncation() -> Result<()> {
    for rows in [65usize, 128] {
        let one = target_head_layout(rows, 0, 1)?;
        let lead = target_head_layout(rows, 0, 2)?;
        let peer = target_head_layout(rows, 1, 2)?;
        assert_eq!(one.view("logits").unwrap().bytes(), rows * 201216 * 4);
        assert_eq!(lead.view("logits").unwrap().bytes(), rows * 100608 * 4);
        assert_eq!(peer.view("logits").unwrap().bytes(), rows * 100608 * 4);
        assert_eq!(lead.view("full").unwrap().bytes(), rows * 201216 * 4);
        assert_eq!(one.view("transformed").unwrap().bytes(), rows * 201216 * 4);
        assert_eq!(lead.view("transformed").unwrap().bytes(), rows * 201216 * 4);
        assert_eq!(one.view("features").unwrap().bytes(), rows * 4096 * 2);
        assert_eq!(lead.view("features").unwrap().bytes(), rows * 4096 * 2);
        assert!(peer.view("full").is_none());
    }
    Ok(())
}

#[test]
fn whole_lead_draft_has_one_ring_mark_with_both_target_marks() -> Result<()> {
    let cfg = Ernie55FlashConfig::from_hf(&super::tests::published())?;
    let whole = TargetCacheGeometry::host_geometry_with_draft_world(&cfg, 2, 1, KvFormats::DEFAULT)?;
    let split = TargetCacheGeometry::host_geometry_with_draft_world(&cfg, 2, 2, KvFormats::DEFAULT)?;
    assert_eq!(whole.page_bytes, split.page_bytes);
    assert_eq!(whole.mark_bytes, split.mark_bytes);
    assert_eq!(whole.draft_bytes * 2, split.draft_bytes);
    assert!(whole.draft_bytes > 0);
    Ok(())
}


#[test]
fn context_staging_and_exchange_match_their_live_geometry() -> Result<()> {
    let (rows, decode, context) = (4096, 32, 65537usize);
    let layout = SectionLayout::for_placement(rows, context, 640, 2, 16, Some((cuteafd_core::MlaKvLayout::Fp8, decode)), false)?;
    let required = |name: &str| layout.backing.view(name).unwrap().bytes();
    let stage_tokens = context.div_ceil(kv::HCA_SOURCE_PAGE) * kv::HCA_SOURCE_PAGE;
    assert_eq!(required("staged_mla"), stage_tokens * 656);
    assert_eq!(required("staged_index"), stage_tokens * kv::INDEXER_KEY_BYTES);
    assert_eq!(required("peer_query"), decode*64*576*2);
    assert_eq!(required("peer_latent"), decode*64*512*2);
    assert_eq!(required("tile_bounds"), decode*128*4);
    let latent = layout.mla_operand("latent").unwrap();
    let uv = layout.mla_operand("uv").unwrap();
    assert!(latent.end <= uv.start || uv.end <= latent.start, "single-group prefill UV reads latent while writing its output");
    Ok(())
}

/// #482 (review #1404 I1): the ContextSplit gather stages whole 256-row units, so `staged_mla`
/// holds each staged unit's complete pages: BMS pages with their four 272 B block headers
/// (`page_stride_bytes`), plain records as before.
#[test]
fn context_staged_mla_holds_whole_units_with_their_bms_headers() -> Result<()> {
    use cuteafd_core::{KV_BMS_SEAL_ROWS, MLA_ROPE_DIMS, MlaKvLayout, PhysicalKvLayout};
    let (rows, decode) = (128, 64);
    for context in [4096, 65537usize] {
        let units = context.div_ceil(kv::HCA_SOURCE_PAGE);
        for &mla in MlaKvLayout::ALL {
            let layout = SectionLayout::for_placement(rows, context, 640, 2, 16, Some((mla, decode)), mla.is_bms())?;
            let staged = layout.backing.view("staged_mla").unwrap().bytes();
            let pages = units * kv::HCA_SOURCE_PAGE / KV_BMS_SEAL_ROWS;
            assert_eq!(staged, pages * mla.page_bytes(MLA_ROPE_DIMS, KV_BMS_SEAL_ROWS), "{mla:?}");
            match mla.bms_page(MLA_ROPE_DIMS, KV_BMS_SEAL_ROWS) {
                Some(page) => assert_eq!(staged, units * 4 * page.stride(), "{mla:?}"),
                None => assert_eq!(staged, units * kv::HCA_SOURCE_PAGE * mla.record_bytes(), "{mla:?}"),
            }
        }
        for (mla, unit_stride) in [(MlaKvLayout::I4m, 110_848), (MlaKvLayout::I4mRopeI8, 94_464)] {
            let layout = SectionLayout::for_placement(rows, context, 640, 2, 16, Some((mla, decode)), true)?;
            assert_eq!(layout.backing.view("staged_mla").unwrap().bytes(), units * unit_stride);
        }
    }
    Ok(())
}

/// #482: under ContextSplit both RTX hold every MLA layer's bank (half its pages), but only a
/// layer's owner (`ordinal % 2`) stages its open pages, so each rank stages its three layers and
/// its marks carry three layers' segments, the same bytes as the two-RTX layer split the mark
/// budget counts. Each rank seals both parity banks, through two seal lists; its BMS section
/// holds a physical slot plane per bank, and the ordered H2D staging prices exactly the views
/// the rank reserves (the section's slot planes, `gather_pages` and both lists). Records without
/// BMS pages price what they did (the record section's planes plus `gather_pages`).
#[test]
fn context_split_bms_stages_owner_layers_and_prices_both_parity_banks() -> Result<()> {
    use cuteafd_core::{MlaKvLayout, PhysicalKvLayout};
    let cfg = Ernie55FlashConfig::from_hf(&super::tests::published())?;
    let formats = |mla| KvFormats { mla, ..KvFormats::DEFAULT };
    let swa_pending = 37 * (128 * 584 + 2 * 256 * 512 * 4);
    let (rows, context, slots, decode) = (128, 4096, 16, 64);
    let planes = |section: &SectionLayout, bms: bool, split: bool| section_h2d_planes(bms)
        .chain(split.then_some("gather_pages")).map(|name| section.backing.view(name).unwrap().bytes() as u64).sum::<u64>();
    let tokens = ordinary_unit_layout(rows, 2)?.view("tokens").unwrap().bytes() as u64;
    for mla in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8] {
        let list = cuteafd_core::BmsSealList::new(slots, rows)?.bytes()?;
        for rank in 0..2 {
            let geometry = TargetCacheGeometry::for_rank(&cfg, rank, 2, 8, slots, 2, false, formats(mla), true)?;
            let kv = geometry.kv;
            assert_eq!((kv.owned_mla_layers, kv.staged_mla_layers()), (6, 3));
            assert_eq!((0..6).map(|layer| kv.staged_layer(layer)).collect::<Vec<_>>(),
                (0..6).map(|layer| (layer % 2 == rank).then_some(layer / 2)).collect::<Vec<_>>());
            assert_eq!(kv.staged_layer(6), None);
            assert_eq!(geometry.bms_staging_bytes()?, (slots * 3 * 64 * 1024) as u64);
            assert_eq!(geometry.mark_bytes(), swa_pending + 3 * 64 * 1024);
            assert_eq!(geometry.mark_bytes(), TargetCacheGeometry::new(&cfg, rank, 2, 8, slots, 2, false, formats(mla))?.mark_bytes());
            assert_eq!((geometry.bms_seal_lists(), geometry.bms_seal_list_bytes(rows)?), (2, 2 * list));
        }
        let split = SectionLayout::for_placement(rows, context, 640, 2, slots, Some((mla, decode)), true)?;
        assert_eq!(split.backing.view("bms_slots").unwrap().bytes(), 2 * rows * 8);
        assert_eq!(ordered_h2d_pinned_bytes(rows, context, 640, 2, 1, slots, true, Some((mla, decode)))?,
            tokens + planes(&split, true, true) + 2 * list);
        let layers = SectionLayout::for_placement(rows, context, 640, 2, slots, None, true)?;
        assert_eq!(layers.backing.view("bms_slots").unwrap().bytes(), rows * 8);
        assert_eq!(ordered_h2d_pinned_bytes(rows, context, 640, 2, 1, slots, true, None)?,
            tokens + planes(&layers, true, false) + list);
    }
    for &mla in MlaKvLayout::ALL.iter().filter(|mla| !mla.is_bms()) {
        let geometry = TargetCacheGeometry::for_rank(&cfg, 1, 2, 8, slots, 2, false, formats(mla), true)?;
        assert_eq!((geometry.kv.staged_mla_layers(), geometry.bms_seal_list_bytes(rows)?, geometry.bms_staging_bytes()?), (3, 0, 0));
        let record = SectionLayout::for_placement(rows, context, 640, 2, slots, None, false)?;
        assert_eq!(ordered_h2d_pinned_bytes(rows, context, 640, 2, 1, slots, false, Some((mla, decode)))?,
            ordered_h2d_pinned_bytes(rows, context, 640, 2, 1, slots, false, None)? + (context / 256 * 4) as u64);
        assert_eq!(ordered_h2d_pinned_bytes(rows, context, 640, 2, 1, slots, false, None)?, tokens + planes(&record, false, false));
    }
    Ok(())
}

#[test]
fn bms_pages_size_the_banks_staging_and_marks_and_leave_other_records_unchanged() -> Result<()> {
    use cuteafd_core::{MlaKvLayout, PhysicalKvLayout};
    let cfg = Ernie55FlashConfig::from_hf(&super::tests::published())?;
    let formats = |mla| KvFormats { mla, ..KvFormats::DEFAULT };
    let swa_pending = 37 * (128 * 584 + 2 * 256 * 512 * 4);
    // Inert: every existing record keeps its bank bytes, marks, sections, H2D staging and tails.
    for &mla in MlaKvLayout::ALL {
        let geometry = TargetCacheGeometry::new(&cfg, 0, 1, 8, 16, 2, false, formats(mla))?;
        assert_eq!(kv::mla_token_bytes(mla), mla.record_bytes());
        assert_eq!(geometry.kv.mla_bytes(256), 6 * 256 * mla.record_bytes() as u64);
        assert_eq!((geometry.mark_bytes(), geometry.bms_mark_offset()), (swa_pending, None));
        assert_eq!((geometry.bms_staging()?, geometry.bms_staging_bytes()?), (None, 0));
        assert_eq!(geometry.bms_seal_list(2048)?, None);
        assert_eq!(kv::mla_tail_segments(mla, 100), [(0, 100 * mla.record_bytes())]);
    }
    assert_eq!(SectionLayout::for_placement(128, 4096, 640, 1, 16, None, false)?.backing,
        SectionLayout::new(128, 4096, 640, 1, 16)?.backing);
    // BMS pages: 64 records then four 272 B headers per 64 tokens.
    for (mla, record, stride) in [(MlaKvLayout::I4m, 416, 27_712), (MlaKvLayout::I4mRopeI8, 352, 23_616)] {
        assert_eq!(kv::mla_token_bytes(mla), stride / 64);
        for (ranks, layers) in [(1, 6), (2, 3)] {
            let geometry = TargetCacheGeometry::new(&cfg, 0, ranks, 8, 16, 2, false, formats(mla))?;
            assert_eq!(geometry.kv.owned_mla_layers, layers);
            // A 256-token pool page holds four BMS pages per owned layer.
            assert_eq!(geometry.kv.mla_bytes(256), (layers * 4 * stride) as u64);
            assert_eq!(geometry.kv.page_bytes(0) - geometry.kv.hca_bytes(256), (layers * 256 * (stride / 64 + 132)) as u64);
            // The staging owner: one open page per state slot x owned layers x 64 rows x 512
            // BF16 (Option (a): no launch scratch slots), and each mark's segment.
            let staging = geometry.bms_staging()?.unwrap();
            assert_eq!(staging.slots, 16);
            assert_eq!(geometry.bms_staging_bytes()?, (16 * layers * 64 * 1024) as u64);
            assert_eq!(staging.owner()?.name, cuteafd_core::KV_BMS_STAGING_OWNER);
            assert_eq!(geometry.bms_mark_offset(), Some(swa_pending as usize));
            assert_eq!(geometry.mark_bytes(), swa_pending + (layers * 64 * 1024) as u64);
            assert_eq!(geometry.snapshot_bytes(), 2 * geometry.mark_bytes());
        }
        let host = TargetCacheGeometry::host_geometry(&cfg, 2, false, formats(mla))?;
        assert_eq!(host.mark_bytes, 2 * (swa_pending + 3 * 64 * 1024));
        // COW tails: whole pages, then the partial page's records and its four headers.
        let header = 64 * record;
        assert_eq!(kv::mla_tail_segments(mla, 64), [(0, stride)]);
        assert_eq!(kv::mla_tail_segments(mla, 65), [(0, stride), (stride, record), (stride + header, 4 * 272)]);
        assert_eq!(kv::mla_tail_segments(mla, 37), [(0, 37 * record), (header, 4 * 272)]);
        assert_eq!(kv::mla_tail_segments(mla, 255), [(0, 3 * stride), (3 * stride, 63 * record), (3 * stride + header, 4 * 272)]);
        // A BMS section adds each row's BF16 latent and RoPE key, i64 physical slot and staging
        // slot; its H2D staging adds the two slot planes and the seal list (16 slots + 128 / 64
        // pages of 16 B entries, as every family's).
        let plain = SectionLayout::new(128, 4096, 640, 1, 16)?;
        let bms = SectionLayout::for_placement(128, 4096, 640, 1, 16, None, true)?;
        assert_eq!(bms.backing.view("staging_slots").unwrap().bytes(), 128 * 4);
        assert_eq!(bms.backing.view("bms_slots").unwrap().bytes(), 128 * 8);
        assert_eq!(bms.backing.bytes() - plain.backing.bytes(), 128 * (1024 + 128 + 8 + 4));
        assert_eq!(ordered_h2d_pinned_bytes(128, 4096, 640, 1, 1, 16, true, None)? - ordered_h2d_pinned_bytes(128, 4096, 640, 1, 1, 16, false, None)?,
            (128 * 12 + (16 + 2) * 16) as u64);
        // The seal list: its own owner, sized by the unit width and state slots.
        let geometry = TargetCacheGeometry::new(&cfg, 0, 1, 8, 16, 2, false, formats(mla))?;
        let list = geometry.bms_seal_list(2048)?.unwrap();
        assert_eq!(list.owner()?, cuteafd_core::memory_policy::ReserveComponent {
            name: cuteafd_core::KV_BMS_SEAL_LIST_OWNER.into(), bytes: (16 + 32) * 16 });
    }
    Ok(())
}

#[test]
fn decode_step_header_has_one_aligned_section_owner_and_ordered_staging() -> Result<()> {
    for ranks in [1, 2] {
        let section = SectionLayout::new(64, 32768, 576, ranks, 16)?;
        let header = section.backing.view("decode_step_header").unwrap();
        assert_eq!(header.bytes(), 16);
        assert_eq!(header.offset() % 16, 0);
        assert_eq!(SECTION_H2D_PLANES.iter().filter(|&&n| n == "decode_step_header").count(), 1);
        let pinned = ordinary_unit_layout(64, ranks)?.view("tokens").unwrap().bytes()
            + SECTION_H2D_PLANES.iter().map(|name| section.backing.view(name).unwrap().bytes()).sum::<usize>();
        assert_eq!(ordered_h2d_pinned_bytes(64, 32768, 576, ranks, 1, 16, false, None)?, pinned as u64);
    }
    Ok(())
}
