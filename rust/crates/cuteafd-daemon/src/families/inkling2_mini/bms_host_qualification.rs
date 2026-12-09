//! Private G9 host-cache qualification contracts. No public scheduler/serve
//! path, role publication, hardware entry or fabricated numerical reference.
use super::{cache::MiniPrefix, startup::PrivateRuntime};
use crate::shared::{prefix::{HostCopyEngine, PrefixArgs}, memory::receipts::Inventory};
use anyhow::{Context, Result, ensure};
use cuteafd_core::memory_layout::Category;
use cuteafd_engine::prefix::{
    FamilyLayout, MarkStore, OpenPageRows, PrefixCache, PrefixConfig, PrefixFamily, PrefixStats, ReuseRule, Source, SnapshotKind,
};
use cuteafd_ffi::memory_ledger::{MeasuredOwner, Snapshot, Space};
use cuteafd_hostcache::config::{Config, StoreMode};
use cuteafd_loader::placement::planner::{
    Allocation, CoordinatorDevices, Location, Receipt, serving::{HostPrefixOwners, ServingOwners},
};
use std::collections::{BTreeMap, BTreeSet};

const CONTEXT: usize = 2048;
const PAGE_ROWS: usize = 64;
const POOL_PAGES: usize = 64;
const PLANE_BYTES: usize = 74880;
const K1_ROW_BYTES: usize = 1104;
const PLANES: usize = 8;
const MARK_BYTES: usize = 99_237_888;

pub(super) struct PageBytes {
    pub physical: u32,
    pub planes: Vec<Vec<u8>>,
}

pub(super) enum Observation {
    Mark { restored: bool, slot: usize, len: usize, bytes: Vec<u8>, pages: Vec<PageBytes> },
    // Actual H2D targets, before fork or COW, even for the partial-page probe.
    HostRestored(Vec<PageBytes>),
}

pub(super) fn semantic_bytes(cut: usize, logical: usize) -> Result<usize> {
    ensure!(cut > 0 && cut <= CONTEXT && logical < cut.div_ceil(PAGE_ROWS),
        "G9 logical page outside committed prefix");
    Ok(if logical < cut / PAGE_ROWS { PLANE_BYTES } else { cut % PAGE_ROWS * K1_ROW_BYTES })
}

pub(super) fn geometry(layout: FamilyLayout) -> Result<()> {
    ensure!(layout.pages == POOL_PAGES && layout.page_rows == PAGE_ROWS
        && layout.page_bytes == PLANES * PLANE_BYTES && layout.mark_bytes == MARK_BYTES
        && layout.draft_bytes == 0 && layout.draft_page_bytes == 0
        && layout.open_page == OpenPageRows::CarriedByMark
        && layout.mark_store == MarkStore::Arena && layout.rule == ReuseRule::EXACT,
        "G9 actual private layout differs from reviewed context/pool/page/mark");
    Ok(())
}

pub(super) fn restore_bytes(layout: FamilyLayout, cut: usize) -> Result<u64> {
    geometry(layout)?;
    ensure!([1536,1537,1599].contains(&cut), "G9 unreviewed capture cut");
    Ok((cut.div_ceil(layout.page_rows) * layout.page_bytes + layout.mark_bytes) as u64)
}

pub(super) fn budget(layout: FamilyLayout, config: &Config, owners: HostPrefixOwners) -> Result<Vec<Allocation>> {
    geometry(layout)?;
    config.validate()?;
    let g = layout.host_geometry();
    ensure!(config.bytes > 0 && config.bytes == owners.quota_bytes
        && config.chunk_bytes == owners.chunk_bytes
        && config.chunk_bytes == g.chunk_bytes()
        && config.max_tokens as usize == CONTEXT && config.min_tokens <= 1536
        && config.store == StoreMode::OnRetain && config.kinds.prompt && config.kinds.turn
        && config.copy_budget_ns > 0 && config.restore_budget_ns > 0
        && g.conversations(config.bytes, CONTEXT as u64, config.chunk_bytes) >= 4,
        "G9 unsatisfied fresh host slab budget/config");
    let allocations = owners.allocations("host.prefix", ServingOwners::LIFETIME)?;
    ensure!(allocations.len() as u64 == config.bytes / config.chunk_bytes
        && !allocations.is_empty(), "G9 host chunk plan differs");
    Ok(allocations)
}

/// W32's actual shared copy registration guard, exercised on every physical
/// target page and both arena mark slots before any host store. The ranges
/// originate from this very MiniPrefix, not guessed pointer arithmetic.
pub(super) fn check_registered_snapshots(family: &MiniPrefix<'_>, engine: &HostCopyEngine<'_>,
    mark_slots: usize) -> Result<serde_json::Value> {
    use cuteafd_engine::prefix::MarkSlot;
    use cuteafd_hostcache::copy::CopyEngine;
    let layout = family.layout();
    geometry(layout)?;
    ensure!(mark_slots == 2, "G9 actual mark slots differ");
    let mut page_ranges = 0usize;
    let mut mark_ranges = 0usize;
    for page in 0..layout.pages as u32 {
        let ranges = family.page_segments(page);
        ensure!(ranges.len() == PLANES && ranges.iter().all(|r| r.bytes == PLANE_BYTES),
            "G9 actual registered page planes differ");
        engine.check_registered(&ranges)?;
        page_ranges += ranges.len();
    }
    for slot in 0..mark_slots as u32 {
        let ranges = family.mark_segments(MarkSlot(slot));
        ensure!(ranges.len() == 1 && ranges[0].bytes == layout.mark_bytes,
            "G9 actual registered mark extent differs");
        engine.check_registered(&ranges)?;
        mark_ranges += ranges.len();
    }
    Ok(serde_json::json!({"page_ranges":page_ranges,"mark_ranges":mark_ranges,
        "page_bytes":layout.pages*layout.page_bytes,"mark_bytes":mark_slots*layout.mark_bytes,
        "registered_by_actual_copy_engine":true}))
}

/// Use precisely the same retained registration constructor as MiniBackend,
/// but only after the fresh private runtime's solved 4096-pool admission.
pub(super) fn cache_for<'a>(runtime: &PrivateRuntime<'a>, family: &MiniPrefix<'a>,
    args: &PrefixArgs, host: bool) -> Result<PrefixCache<HostCopyEngine<'a>>> {
    let layout = family.layout();
    geometry(layout)?;
    let input = runtime.solved.inputs();
    let slots = runtime.execution.requests.cache.mark_slots();
    ensure!(runtime.solved.solved().pool_tokens == 4096 && input.context.maximum == CONTEXT as u64
        && input.sequences == 4 && input.drafter.is_none()
        && slots == input.prefix_mark_slots && slots == 2
        && args.prefix_cache_entries == 8 && args.prefix_cache_min_tokens <= 1536,
        "G9 private admission/cache sizing differs");
    let host = if host {
        let config = args.host_config_for(layout, CONTEXT, input.host_prefix.quota_bytes)?;
        budget(layout, &config, input.host_prefix)?;
        Some((config, HostCopyEngine::registered_retained(
            runtime.execution.requests.decode.stream.device.library, vec![], family.snapshot_owners())?))
    } else { None };
    Ok(PrefixCache::new(layout, PrefixConfig {
        entries: 8, mark_slots: slots, keep_logits: true, min_tokens: args.prefix_cache_min_tokens,
    }, host)?)
}

fn pinned_bijection(planned: &[Allocation], actual: &[Receipt]) -> Result<Vec<Receipt>> {
    let mut exact = Vec::new();
    let mut extents = BTreeMap::new();
    let found = actual.iter().filter(|r| r.allocation.location == Location::PINNED).collect::<Vec<_>>();
    ensure!(found.len() == planned.len(), "G9 eager pinned chunk count differs");
    for (index, expected) in planned.iter().enumerate() {
        let id = format!("g9.host.cache.chunk.{index}");
        let candidates = found.iter().filter(|r| r.allocation.id == id).collect::<Vec<_>>();
        ensure!(candidates.len() == 1 && expected.id == format!("host.prefix.{index}"),
            "G9 chunk mapping missing or duplicate");
        let r = *candidates[0];
        ensure!(r.allocation.location == expected.location && r.allocation.view.is_none()
            && r.allocation.bytes == expected.bytes && r.allocation.lifetime == expected.lifetime
            && r.address > 0, "G9 chunk receipt incompatible");
        let end = r.address.checked_add(r.allocation.bytes).context("G9 chunk address overflow")?;
        ensure!(extents.insert(r.address,end).is_none(), "G9 duplicate pinned backing");
        exact.push(Receipt { allocation: expected.clone(), address: r.address });
    }
    ensure!(extents.iter().zip(extents.iter().skip(1)).all(|((_,end),(start,_))| end <= start),
        "G9 overlapping pinned backings");
    Ok(exact)
}

pub(super) fn pinned_receipts<'a>(runtime: &PrivateRuntime<'a>, cache: &PrefixCache<HostCopyEngine<'a>>)
    -> Result<Vec<Receipt>> {
    let config = cache.host_config().context("G9 host config absent")?;
    let planned = budget(cache.layout(), config, runtime.solved.inputs().host_prefix)?;
    let physical = [runtime.execution.requests.decode.stream.device.id];
    let devices = CoordinatorDevices::new(&physical)?;
    let mut inventory = Inventory::new(devices, "g9.host", ServingOwners::LIFETIME,
        Category::Prefix, "retained host prefix chunk");
    cache.host_engine().context("G9 real host engine absent")?.allocation_receipts(&mut inventory, "cache")?;
    pinned_bijection(&planned, &inventory.receipts)
}

/// Device-side mapping overhead is *measured*, never inferred from pinned
/// payload or admitted as ordinary weights. Caller snapshots before constructor,
/// immediately after eager construction, and after explicit cache drop/drain.
pub(super) fn mapping_bytes(before: &Snapshot, after: &Snapshot, device: i32, chunks: usize) -> Result<usize> {
    let label = MeasuredOwner::PinnedHostMapping { chunks }.label();
    let mut a = before.by_unclaimed(Space::Device, device);
    let mut b = after.by_unclaimed(Space::Device, device);
    ensure!(a.remove(label).is_none(), "G9 mapping already live");
    let bytes = b.remove(label).context("G9 missing measured pinned mapping owner")?;
    ensure!(a == b, "G9 unrelated measured device owners changed");
    Ok(bytes)
}

pub(super) fn mapping_retired(before: &Snapshot, after_drop: &Snapshot, device: i32) -> Result<()> {
    ensure!(before.by_unclaimed(Space::Device, device) == after_drop.by_unclaimed(Space::Device, device),
        "G9 mapped device owner failed retirement");
    Ok(())
}

pub(super) fn clean_host_delta(before: &PrefixStats, after: &PrefixStats) -> Result<()> {
    let a = before.host.context("G9 host metrics missing before")?;
    let b = after.host.context("G9 host metrics missing after")?;
    ensure!(after.marks_lost == 0 && after.host_store_skips == before.host_store_skips
        && after.restore_failures == before.restore_failures && after.quarantined == before.quarantined
        && b.stores_failed == a.stores_failed && b.stores_skipped == a.stores_skipped
        && b.store_drain_timeouts == a.store_drain_timeouts && b.restore_timeouts == a.restore_timeouts
        && b.restore_failures == a.restore_failures && b.evict_drops_uncached == a.evict_drops_uncached,
        "G9 host store/restore/retirement failure");
    Ok(())
}

pub(super) fn store_committed(before: &PrefixStats, after: &PrefixStats, target_resident: bool) -> Result<()> {
    clean_host_delta(before, after)?;
    let a = before.host.unwrap();
    let b = after.host.unwrap();
    ensure!(target_resident && b.stores_completed == a.stores_completed + 1
        && after.marks_in_use == 0 && after.marks_on_host == after.entries_prompt + after.entries_turn,
        "G9 store not landed/target missing/mark slot not returned");
    Ok(())
}

pub(super) fn full_promotion(layout: FamilyLayout, cut: usize, session: &str, resume: usize,
    source: Option<&Source>, before: &PrefixStats, after: &PrefixStats,
    device_entry_absent: bool, target_resident: bool) -> Result<()> {
    clean_host_delta(before, after)?;
    let source = source.context("G9 cold fallback/no source")?;
    let a = before.host.unwrap();
    let b = after.host.unwrap();
    ensure!(device_entry_absent && target_resident && resume == cut
        && source.session.as_deref() == Some(session) && source.kind == SnapshotKind::Prompt
        && source.host && !source.partial && source.frontier == cut
        && source.plan.exact() && source.plan.restores_mark() && source.plan.resume() == cut
        && source.approximate_from.is_none()
        && after.host_promotions == before.host_promotions + 1
        && after.mark_promotions == before.mark_promotions
        && after.hit_tokens == before.hit_tokens + cut as u64
        && b.restores == a.restores + 1 && b.restore_bytes.checked_sub(a.restore_bytes) == Some(restore_bytes(layout, cut)?),
        "G9 not exact full host promotion");
    Ok(())
}

fn plane<'a>(page: &'a PageBytes, visit: usize, bytes: usize) -> Result<&'a [u8]> {
    ensure!(page.planes.len() == PLANES && page.planes[visit].len() == PLANE_BYTES,
        "G9 plane extent differs");
    Ok(&page.planes[visit][..bytes])
}

/// Compare actual *semantic* bytes on every H2D target, including live K1 in
/// page24. The pre-copy observation must be taken after completed fillers and
/// before admission; the H2D observation is the pre-COW host_restored hook.
/// Failing to prove every destination clobbered is a failed test, not a hit.
pub(super) fn prove_promoted_pages(cut: usize, cold: &[PageBytes], promoted: &[PageBytes],
    before: &[PageBytes], filler_written: &BTreeSet<u32>) -> Result<()> {
    ensure!(cold.len() == cut.div_ceil(PAGE_ROWS) && promoted.len() == cold.len(),
        "G9 promoted page count differs");
    let index: BTreeMap<_,_> = before.iter().map(|p|(p.physical,p)).collect();
    ensure!(index.len() == before.len() && index.len() == POOL_PAGES,
        "G9 incomplete pre-admission physical page evidence");
    let mut seen = BTreeSet::new();
    for (logical,(expected,dest)) in cold.iter().zip(promoted).enumerate() {
        ensure!(seen.insert(dest.physical) && filler_written.contains(&dest.physical),
            "G9 destination not uniquely filler-overwritten: {}", dest.physical);
        let prior = index.get(&dest.physical).context("G9 pre-copy destination missing")?;
        let bytes = semantic_bytes(cut,logical)?;
        for visit in 0..PLANES {
            let reference = plane(expected,visit,bytes)?;
            ensure!(plane(prior,visit,bytes)? != reference,
                "G9 stale pre-copy destination could mask missing H2D: page {} visit {visit}",dest.physical);
            ensure!(plane(dest,visit,bytes)? == reference,
                "G9 host replay semantic bytes differ: logical {logical} visit {visit}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_engine::prefix::{LaggedState, RestoreFidelity, RestorePlan};
    use cuteafd_hostcache::metrics::Snapshot as HostStats;
    fn layout() -> FamilyLayout {
        FamilyLayout { pages:POOL_PAGES,page_rows:PAGE_ROWS,page_bytes:PLANES*PLANE_BYTES,
            mark_bytes:MARK_BYTES,draft_bytes:0,draft_page_bytes:0,rule:ReuseRule::EXACT,
            mark_store:MarkStore::Arena,page_owners:Default::default(),open_page:OpenPageRows::CarriedByMark }
    }
    #[test]
    fn g9_live_k1_and_exact_restore_extent() -> Result<()> {
        let l=layout();
        assert_eq!(semantic_bytes(1536,23)?,74880);
        assert!(semantic_bytes(1536,24).is_err());
        for (cut,bytes,restore) in [(1537,1104,114213888),(1599,69552,114213888)] {
            assert_eq!(semantic_bytes(cut,24)?,bytes);
            assert_eq!(restore_bytes(l,cut)?,restore);
        }
        assert_eq!(restore_bytes(l,1536)?,113614848);
        assert!(restore_bytes(l,1538).is_err());
        let mut wrong=l;wrong.pages=128;
        assert!(geometry(wrong).is_err());
        Ok(())
    }
    #[test]
    fn g9_budget_derives_fresh_whole_chunks_and_rejects_undersized() -> Result<()> {
        let l=layout();let g=l.host_geometry();
        let chunk=g.chunk_bytes();
        let quota=g.required_bytes(CONTEXT as u64, 4, chunk).context("test geometry")?;
        let mut cfg=Config {bytes:quota,chunk_bytes:chunk,max_tokens:CONTEXT as u32,..Default::default()};
        let plan=budget(l,&cfg,HostPrefixOwners{quota_bytes:quota,chunk_bytes:chunk})?;
        assert_eq!(plan.len() as u64,quota/chunk);
        let actual=plan.iter().enumerate().map(|(i,p)| {
            let mut a=p.clone();a.id=format!("g9.host.cache.chunk.{i}");
            Receipt{allocation:a,address:chunk*(i as u64+1)}
        }).collect::<Vec<_>>();
        assert_eq!(pinned_bijection(&plan,&actual)?.len(),plan.len());
        let mut overlap=actual.clone();overlap[1].address=overlap[0].address;
        assert!(pinned_bijection(&plan,&overlap).is_err());
        cfg.bytes=chunk;
        assert!(budget(l,&cfg,HostPrefixOwners{quota_bytes:chunk,chunk_bytes:chunk}).is_err());
        Ok(())
    }
    #[test]
    fn g9_rejects_mark_only_short_missing_and_wrong_bytes() -> Result<()> {
        let cut=1537;
        let source=Source{session:Some("a06".into()),kind:SnapshotKind::Prompt,frontier:cut,
            host:true,partial:false,approximate_from:None,plan:RestorePlan {snapshot_end:cut,
            target_end:2040,lag:LaggedState{source_end:cut,replay_start:cut},fidelity:RestoreFidelity::Exact}};
        let before=PrefixStats {host:Some(HostStats::default()),..Default::default()};
        let mut after=PrefixStats {host_promotions:1,hit_tokens:cut as u64,
            host:Some(HostStats {restores:1,restore_bytes:restore_bytes(layout(),cut)?,..Default::default()}),
            ..Default::default()};
        let verify=|a:&PrefixStats,src:Option<&Source>,resume| full_promotion(layout(),cut,"a06",resume,src,&before,a,true,true);
        verify(&after,Some(&source),cut)?;
        assert!(verify(&after,None,cut).is_err());
        assert!(verify(&after,Some(&source),1536).is_err());
        after.mark_promotions=1;assert!(verify(&after,Some(&source),cut).is_err());
        after.mark_promotions=0;after.host.as_mut().unwrap().restore_bytes-=1;
        assert!(verify(&after,Some(&source),cut).is_err());
        Ok(())
    }
    #[test]
    fn g9_store_needs_completed_copy_and_returned_slot() -> Result<()> {
        let before=PrefixStats{host:Some(HostStats::default()),..Default::default()};
        let mut after=PrefixStats{host:Some(HostStats{stores_completed:1,..Default::default()}),
            marks_on_host:1,entries_prompt:1,..Default::default()};
        store_committed(&before,&after,true)?;
        assert!(store_committed(&before,&after,false).is_err());
        after.marks_in_use=1;assert!(store_committed(&before,&after,true).is_err());
        after.marks_in_use=0;after.host.as_mut().unwrap().stores_completed=0;
        assert!(store_committed(&before,&after,true).is_err());
        Ok(())
    }
    #[test]
    fn g9_destination_witness_rejects_stale_open_k1_and_missing_overwrite() -> Result<()> {
        // These are byte-extent sentinels only, never a model/numerical reference.
        let make=|physical,value| PageBytes{physical,planes:(0..PLANES).map(|_|vec![value;PLANE_BYTES]).collect()};
        let cut=1537;
        let cold=(0..25).map(|p|make(p,1)).collect::<Vec<_>>();
        let before=(0..64).map(|p|make(p,2)).collect::<Vec<_>>();
        let mut promoted=(25..50).map(|p|make(p,1)).collect::<Vec<_>>();
        let mut written=(25..50).collect::<BTreeSet<_>>();
        prove_promoted_pages(cut,&cold,&promoted,&before,&written)?;
        // Unwritten open-tail bytes are not semantic, but written K1 is.
        promoted[24].planes[0][1104]=9;
        prove_promoted_pages(cut,&cold,&promoted,&before,&written)?;
        promoted[24].planes[0][1103]=9;
        assert!(prove_promoted_pages(cut,&cold,&promoted,&before,&written).is_err());
        promoted[24].planes[0][1103]=1;
        written.remove(&49);
        assert!(prove_promoted_pages(cut,&cold,&promoted,&before,&written).is_err());
        written.insert(49);
        let mut stale=before;stale[49].planes[0][..1104].fill(1);
        assert!(prove_promoted_pages(cut,&cold,&promoted,&stale,&written).is_err());
        Ok(())
    }
}
