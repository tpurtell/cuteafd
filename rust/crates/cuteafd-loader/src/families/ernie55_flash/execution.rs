//! Target runtime geometry shared by cache allocation and admission.
//! These are E2's actual layouts, not an alternate attention implementation.
mod section_scratch;
use section_scratch::SectionScratch;

use super::{kv, Ernie55FlashConfig, KvAdmission, KvFormats};
use anyhow::{ensure, Result};
use crate::serving_capacity::WeightArenaLayout;

/// One logical prefix page is shared by every coordinator rank. MLA layers are
/// owned per layer, whereas each rank holds a copy of every HCA page.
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
        ensure!(matches!(ranks, 1 | 2) && rank < ranks, "ERNIE target rank geometry");
        ensure!(pages > 0 && slots > 0 && slots <= kv::SLOT_CAPACITY as usize,
            "ERNIE target cache capacity");
        Ok(Self { pages, slots, marks, kv: KvAdmission::new(cfg, rank, ranks, draft, formats) })
    }

    pub fn page_bytes(self) -> u64 { self.kv.unit_bytes() }

    /// Both complete pending planes are preserved: E2's circular state has
    /// 256 rows, not the 128 source rows in one compression group.
    pub fn mark_bytes(self) -> u64 { self.kv.swa_ring_bytes() + self.kv.pending_bytes() }

    /// Shared absolute end (u64), valid length and physical write cursor (u32 each).
    pub const DRAFT_CURSOR_BYTES: usize = 16;
    pub fn draft_mark_bytes(self) -> u64 {
        self.kv.dspark_ring_bytes() + if self.kv.dspark_stages == 0 { 0 } else { Self::DRAFT_CURSOR_BYTES as u64 }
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
        KvAdmission::new(cfg, rank, ranks, draft, formats).slot_bytes()
            + if draft { Self::DRAFT_CURSOR_BYTES as u64 } else { 0 }
    }

    /// Exact four slab classes of the shared host tier. The MLA layers
    /// partition across TP2; HCA records and all mark state are retained on
    /// each rank. The draft cursor travels with its own three ring images,
    /// not the target mark or an independently paged draft context.
    pub fn host_geometry_for_ranks(ranks: &[Self]) -> Result<cuteafd_core::prefix::HostCacheGeometry> {
        use anyhow::Context;
        let first = ranks.first().context("ERNIE host geometry needs a coordinator")?;
        ensure!(matches!(ranks.len(), 1 | 2) && ranks.iter().all(|r|
            r.pages == first.pages && r.slots == first.slots && r.marks == first.marks
            && r.kv.formats == first.kv.formats && r.kv.dspark_stages == first.kv.dspark_stages),
            "ERNIE host snapshot rank geometry differs");
        let sum = |bytes: fn(Self) -> u64| ranks.iter().try_fold(0u64, |n, &r|
            n.checked_add(bytes(r))).context("ERNIE host snapshot slab bytes overflow");
        Ok(cuteafd_core::prefix::HostCacheGeometry {
            unit_rows: kv::UNIT_TOKENS,
            page_bytes: sum(Self::page_bytes)?,
            mark_bytes: sum(Self::mark_bytes)?,
            draft_bytes: sum(Self::draft_mark_bytes)?,
            draft_page_bytes: 0,
        })
    }

    /// CPU-only layout from selected checkpoint and rank ownership; independent
    /// of physical pool length. Runtime uses the same slab sum over real ranks.
    pub fn host_geometry(cfg: &Ernie55FlashConfig, ranks: usize, draft: bool, formats: KvFormats)
        -> Result<cuteafd_core::prefix::HostCacheGeometry> {
        let owners = (0..ranks).map(|rank| Self::new(cfg, rank, ranks, 1, 1, 1, draft, formats))
            .collect::<Result<Vec<_>>>()?;
        Self::host_geometry_for_ranks(&owners)
    }

    /// Fail closed before admitting a quota unable to retain even one
    /// conversation (one target extent, two marks, optional draft ring).
    /// The standard slab allocator supplies the exact chunk arithmetic.
    pub fn validate_host_quota(geometry: cuteafd_core::prefix::HostCacheGeometry,
        bytes: u64, min_tokens: u64) -> Result<()> {
        ensure!(min_tokens > 0 && bytes > 0
            && geometry.conversations(bytes, min_tokens, geometry.chunk_bytes().min(bytes)) >= 1,
            "ERNIE host quota {bytes} B cannot retain its smallest exact conversation");
        Ok(())
    }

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
    fn retained_host_slabs_preserve_each_physical_rank_and_draft_state() -> Result<()> {
        let cfg = Ernie55FlashConfig::from_hf(&serde_json::from_str(
            include_str!("fixtures/config.json"))?)?;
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
    fn target_pages_and_marks_match_admission() {
        let cfg = Ernie55FlashConfig::from_hf(&serde_json::from_str(
            include_str!("fixtures/config.json")).unwrap()).unwrap();
        for &mla in <cuteafd_core::MlaKvLayout as cuteafd_core::PhysicalKvLayout>::ALL {
            let formats = KvFormats { mla, ..KvFormats::DEFAULT };
            let one = TargetCacheGeometry::new(&cfg, 0, 1, 1024, 64, 2, false, formats).unwrap();
            let pair = [0, 1].map(|rank|
                TargetCacheGeometry::new(&cfg, rank, 2, 1024, 64, 2, false, formats).unwrap());
            assert_eq!(one.page_bytes(), 6 * (mla.record_bytes() as u64 + 132) * 256 + 37 * 1728);
            assert_eq!(pair[0].page_bytes(), 3 * (mla.record_bytes() as u64 + 132) * 256 + 37 * 1728);
            assert_eq!(pair[0].page_bytes(), pair[1].page_bytes());
            assert_eq!(pair[0].page_bytes() + pair[1].page_bytes(),
                one.page_bytes() + one.kv.hca_bytes(kv::UNIT_TOKENS));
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
    pub phases: usize,
    pub head: usize,
    pub vocabulary_workspace: usize,
}

impl WorkspaceAdmission {
    pub fn new(rows: usize, head_rows: usize, rank: usize, ranks: usize, context: usize,
        mla_stride: usize, projection: usize, ordinary_slots: usize) -> Result<Self> {
        ensure!((1..=rows).contains(&head_rows), "ERNIE selected head capacity");
        ensure!((1..=crate::serving_capacity::prefill_waves::MAX_WAVES as usize).contains(&ordinary_slots),
            "ERNIE ordinary prefill slot count");
        Ok(Self {
            ordinary_slots,
            ordinary: ordinary_unit_layout(rows, ranks)?.bytes(),
            attention: SectionLayout::new(rows, context, mla_stride, ranks)?.backing.bytes(),
            projection,
            phases: target_phase_bytes(context),
            head: target_head_layout(head_rows, rank, ranks)?.bytes(),
            vocabulary_workspace: cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE,
        })
    }
}

#[test]
fn admitted_waves_only_replicate_ordinary_slot_storage() -> Result<()> {
    let workspace = |slots| WorkspaceAdmission::new(64, 16, 0, 2, 4096, 576, 0, slots);
    let mut baseline = workspace(1)?;
    let max = crate::serving_capacity::prefill_waves::MAX_WAVES as usize;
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
pub fn ordinary_unit_layout(rows: usize, ranks: usize) -> Result<crate::serving_capacity::WeightArenaLayout> {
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
    crate::serving_capacity::WeightArenaLayout::new("ernie55_flash.ordinary_unit",planes.into_iter().map(|(n,b)|(n.into(),b)))
}

#[test]
fn ordinary_unit_views_match_target_geometry() -> Result<()> {
    for rows in [1,64,2752,4096] {
        for ranks in [1,2] {
            let plan=ordinary_unit_layout(rows,ranks)?;
            let section = SectionLayout::new(rows, 4096, 640, ranks)?;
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
    use crate::formats::trellis_core::CoreSplit;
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
        let storage = crate::serving_capacity::PeerStorageLayout::new(receive.len(), receive[0], diagnostics)?;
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
        assert_eq!(p.receive[PairTransportAdmission::VHA], SectionLayout::new(rows, 4096, 640, 2)?.hca.view("vha_partial").unwrap().len());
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
pub const HCA_ATTENTION_SCRATCH_PER_ROW_TP1: usize = 264_192;
pub const HCA_ATTENTION_SCRATCH_PER_ROW_TP2: usize = 132_096;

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
    pub fn new(rows: usize, context: usize, kv_a_stride: usize, ranks: usize) -> Result<Self> {
        ensure!((1..=4096).contains(&rows) && (1..=1048576).contains(&context)
            && matches!(kv_a_stride,576|640) && matches!(ranks, 1|2), "ERNIE section geometry");
        let layout = |id, planes: Vec<(&str, usize)>| WeightArenaLayout::new(id,
            planes.into_iter().map(|(name, bytes)| (String::from(name), bytes)));
        let bf = |width: usize| rows * width * 2;
        let fp = |width: usize| rows * width * 4;
        let mla = SectionScratch::new([
            ("q_a", bf(1024)), ("kv_a", bf(kv_a_stride)), ("q_b", bf(64*256)),
            ("iq", bf(64*128)), ("ik", bf(128)), ("iw", bf(64)),
            ("index_query", bf(64*128)), ("index_weights", fp(64)),
            ("lse", fp(64)), ("uv", bf(64*256)), ("vha", fp(16*256)),
            ("mixed", bf(64*256)), ("gate_logits", bf(64*256)), ("gated", bf(64*256)),
            ("q_c", bf(1024)), ("query", bf(64*576)), ("selected", fp(2176)), ("lengths", fp(1)),
            ("latent", bf(64*512)), ("attn_scratch", rows * MLA_ATTENTION_SCRATCH_PER_ROW),
        ].into_iter().chain(SELECTOR_SCRATCH.map(|(n, b)| (n, b * rows))), section_scratch::MLA)?;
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
        let backing = layout("ernie55_flash.section", vec![
            ("compute", mla.bytes().max(hca.bytes()).max(ffn.bytes())),
            ("positions", fp(1)), ("slots", fp(1)), ("sequence_ids", fp(1)),
            ("compressor", fp(5)), ("swa_write_slots", fp(1)), ("swa_read_slots", fp(128)),
            ("pages", rows.min(kv::SLOT_CAPACITY as usize) * context.div_ceil(kv::HCA_SOURCE_PAGE) * 4),
        ])?;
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
    "positions", "slots", "sequence_ids", "pages", "compressor",
    "swa_write_slots", "swa_read_slots",
];

pub fn ordered_h2d_pinned_bytes(rows: usize, context: usize, mla_stride: usize,
    ranks: usize, ordinary_slots: usize) -> Result<u64> {
    use anyhow::Context;
    let ordinary = ordinary_unit_layout(rows, ranks)?;
    let token_bytes = ordinary.view("tokens").context("ERNIE token staging view")?.bytes()
        .checked_mul(ordinary_slots).context("ERNIE ordinary token staging overflow")?;
    let section = SectionLayout::new(rows, context, mla_stride, ranks)?;
    let bytes = SECTION_H2D_PLANES.iter().try_fold(token_bytes, |sum, name| {
        let bytes = section.backing.view(name).with_context(|| format!("ERNIE {name} staging view"))?.bytes();
        sum.checked_add(bytes).context("ERNIE ordered H2D staging overflow")
    })?;
    Ok(u64::try_from(bytes)?)
}

#[test]
fn ordered_h2d_pinned_inventory_uses_only_reserved_destinations() -> Result<()> {
    for ranks in [1, 2] {
        for rows in [64, 128, 4096] {
            let context = 32768;
            let bytes = |slots| ordered_h2d_pinned_bytes(rows, context, 576, ranks, slots);
            let token_bytes = rows as u64 * 4;
            // Three scalar row fields, 5 compressor words, 1 SWA slot,
            // 128 SWA read slots and one fixed covering page table.
            let section_bytes = rows as u64 * (3 + 5 + 1 + 128) * 4
                + rows.min(kv::SLOT_CAPACITY as usize) as u64 * context.div_ceil(kv::HCA_SOURCE_PAGE) as u64 * 4;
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
        let layout = SectionLayout::new(rows, context, 640, 2)?;
        let wider = SectionLayout::new(rows, context*2, 640, 2)?;
        let original = SectionLayout::new(rows, context, 576, 2)?;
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
pub fn target_head_layout(rows: usize, rank: usize, ranks: usize) -> Result<crate::serving_capacity::WeightArenaLayout> {
    ensure!((1..=4096).contains(&rows) && matches!(ranks, 1 | 2) && rank < ranks,
        "ERNIE head workspace geometry");
    let mut planes = vec![("features", rows * 4096 * 2), ("logits", rows * (201216 / ranks) * 4)];
    if rank == 0 {
        planes.extend([("residual", rows * 4 * 4096 * 2), ("collapsed", rows * 4096 * 2),
            ("transformed", rows * 201216 * 4)]);
        if ranks == 2 { planes.push(("full", rows * 201216 * 4)); }
    }
    crate::serving_capacity::WeightArenaLayout::new("ernie55_flash.head_unit",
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
