//! Real-scheduler end-to-end pure-CPU tests for mark-bearing `#1521` KV tiering (`#52431` +
//! `#53219` R3 follow-ups):
//!
//! 1. Full mark-bearing vaulted restore through real `shared::qwen::scheduler::schedule`:
//!    `Ready` -> `apply_ready_restore` (staging GPU `MarkSlot` + `PrefixFamily::restore_with`) ->
//!    `bind_request` -> `prefill_device` -> `verify_device`, across BOTH non-BMS (`NoBmsPages`)
//!    and BMS (`CarriedByMark`) layouts with bit-for-bit KV + positional-mark verification and
//!    strict `family.drain()`-before-DMA ordering assertions.
//! 2. Client disconnect right at `RestoreCompletion::Ready` (`scheduler.rs` `discard_ready_restore_mark`):
//!    zero leaked host mark slots, GPU `MarkArena` slots, KV pages, or state slots, followed by a
//!    healthy subsequent conversation.
//! 3. Media re-queue at `RestoreCompletion::Ready` (`MediaReady::reconcile(resume) -> Err(waiter)`):
//!    reclaims the ready restore's host mark handle, frees GPU pages/slot, re-encodes the uncached
//!    image via `FakeEncoder`, and finishes the request cleanly.
//! 4. Real scheduler shutdown WITH genuinely parked restores in `in_flight_restores` (both
//!    quiescent drain and non-quiescent quarantine), PLUS parked `pending_ready_mark_restores`
//!    alongside a parked delayed eviction store (`active_eviction.inflight_tx.is_some()`).
//! 5. Full-bank multi-page conversations (`6 units > max_evict_units_per_step = 4`), mid-prefill
//!    prompt checkpoint points (`finish_point`), cancelled-prefill `park_media`, AND delayed
//!    async stores (`12 > 8` polls) interleaved with concurrent active decodes: zero
//!    `turns_without_mark`, zero unvaulted drops of sole-owner turns/prompts (only shared-prefix
//!    clean drops counted in `card_clean_drops`), zero restarts from unit 0, exact `hit == 385`
//!    turn restores!
//! 6. Startup `verify_startup_allocation_receipts` (`plan == runtime`) directly through the
//!    production `HostDdr5`, `Spark`, and `SparkDdr5` factory/sizing helpers, plus fail-closed
//!    `mark_segments` vs `layout.mark_bytes` startup mismatch guard (`#1583`).

use super::*;
use crate::shared::loop_abort::LoopAbortConfig;
use crate::shared::memory::device::{Allocation, Device, Stream as DeviceStream};
use crate::shared::prefill_share::DecodeShareArgs;
use crate::shared::prefix::budget::HostBudget;
use crate::shared::prefix::remote_copy::tests::make_mock_cluster_with_retained;
use crate::shared::prefix::remote_copy::VaultStatus;
use crate::shared::prefix::{CudaCopyEngine, HostCopyEngine, KvTierModeArg, PrefixArgs};
use crate::shared::qwen::scheduler::{
    schedule,
    testing::{byte_tokenizer, native_request},
    Backend, DraftSeq, DraftState, DraftTiming, Drafts, Geometry, Placement, Prompt, Verified,
};
use crate::shared::token_io::{DeviceLogits, SelectPlacement, TokenSelector};
use cuteafd_api::openai::{InferenceChunk, NativeFailure, NativeRequest};
use cuteafd_core::media::ImageKey;
use cuteafd_core::memory_layout::Tag;
use cuteafd_core::prefix::{OpenPageRows, ReuseRule, SnapshotKind};
use cuteafd_core::remote_arena::{KvBankPage, KvVaultLayout, REMOTE_ARENA_THP_BYTES};
use cuteafd_engine::media::{
    EmbeddingCache, EncodeJob, FakeEncoder, MediaAdmission, MediaKeys, MediaSpan, MediaWaiter,
    RequestMedia,
};
use cuteafd_engine::prefix::{
    BoxError, FamilyLayout, Mark, MarkSlot, MarkStore, PageOwners, PrefixCache, PrefixConfig,
    PrefixFamily, RefPagePool, RestoreCandidate, RestoreContext, RestorePlan, TailCopy,
};
use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_hostcache::copy::DeviceRange;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;

mod random;

const PAGE_ROWS: usize = 64;
const LATENT_ROW_BYTES: usize = 32;
const INDEX_ROW_BYTES: usize = 16;
const LATENT_PAGE_BYTES: usize = PAGE_ROWS * LATENT_ROW_BYTES; // 2,048 B
const INDEX_PAGE_BYTES: usize = PAGE_ROWS * INDEX_ROW_BYTES; // 1,024 B
const PAGE_STRIDE: usize = 4096;
const MARK_BYTES: usize = 512;
const MARK_ARENA_BASE: u64 = 0x8000_0000;
const TEST_VOCAB: usize = 256;

fn plain_page(records: u64, width: u64) -> KvBankPage {
    KvBankPage {
        page_bytes: records * width,
        records_per_page: records,
        record_bytes: width,
        format_version: 1,
        bms: None,
    }
}

fn exact_byte_tokenizer() -> tempfile::TempDir {
    let dir = byte_tokenizer();
    let path = dir.path().join("tokenizer.json");
    let mut json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    json["pre_tokenizer"] = serde_json::json!({
        "type": "Split",
        "pattern": { "Regex": "." },
        "behavior": "Isolated",
        "invert": false
    });
    std::fs::write(&path, json.to_string()).unwrap();
    dir
}

fn make_prompt(tag: u8, len: usize) -> String {
    let mut s = String::with_capacity(len);
    for pos in 0..len {
        let idx = ((tag as usize).wrapping_mul(17) + pos) % 52;
        let ch = if idx < 26 {
            (b'A' + idx as u8) as char
        } else {
            (b'a' + (idx - 26) as u8) as char
        };
        s.push(ch);
    }
    s
}

fn expected_latent_row(token: u32, pos: usize) -> [u8; LATENT_ROW_BYTES] {
    let mut out = [0u8; LATENT_ROW_BYTES];
    for (j, byte) in out.iter_mut().enumerate() {
        *byte = ((token.wrapping_mul(31) as usize)
            .wrapping_add(pos.wrapping_mul(13))
            .wrapping_add(j.wrapping_mul(7))
            .wrapping_add(0x5A)) as u8;
    }
    out
}

fn expected_index_row(token: u32, pos: usize) -> [u8; INDEX_ROW_BYTES] {
    let mut out = [0u8; INDEX_ROW_BYTES];
    for (j, byte) in out.iter_mut().enumerate() {
        *byte = ((token.wrapping_mul(19) as usize)
            .wrapping_add(pos.wrapping_mul(29))
            .wrapping_add(j.wrapping_mul(11))
            .wrapping_add(0xA5)) as u8;
    }
    out
}

/// Deterministic positional mark payload uniquely encoding the entire token prefix `tokens`.
fn expected_mark_bytes(tokens: &[u32]) -> Vec<u8> {
    let mut hash = 0x9E37_79B9_7F4A_7C15u64;
    for (i, &t) in tokens.iter().enumerate() {
        hash ^= (u64::from(t).wrapping_add((i as u64).wrapping_mul(131)))
            .wrapping_mul(0xBF58_476D_1CE4_E5B9);
        hash = hash.rotate_left(17).wrapping_mul(0x94D0_49BB_1331_11EB);
    }
    let mut out = vec![0u8; MARK_BYTES];
    let len_bytes = (tokens.len() as u64).to_le_bytes();
    out[..8].copy_from_slice(&len_bytes);
    out[8..16].copy_from_slice(&hash.to_le_bytes());
    for (i, b) in out[16..].iter_mut().enumerate() {
        *b = ((hash.rotate_left((i % 61) as u32) as usize).wrapping_add(i * 11)) as u8;
    }
    out
}

fn latent_page_offset(page: u32) -> usize {
    (page as usize) * PAGE_STRIDE
}

fn index_page_offset(page: u32) -> usize {
    (page as usize) * PAGE_STRIDE + LATENT_PAGE_BYTES
}

#[derive(Clone, Default)]
struct MarkPlacement {
    len: usize,
    slot: i32,
    pages: Vec<u32>,
    spans: Vec<MediaSpan>,
    verified_tokens: Vec<u32>,
    restored_from_mark: bool,
}

impl Placement for MarkPlacement {
    fn len(&self) -> usize {
        self.len
    }
    fn set_len(&mut self, len: usize) {
        self.len = len;
    }
    fn units(&self) -> &[u32] {
        &self.pages
    }
    fn slot(&self) -> i32 {
        self.slot
    }
    fn spans(&self) -> &[MediaSpan] {
        &self.spans
    }
}

#[derive(Default)]
struct NoopDraft;
impl DraftState for NoopDraft {
    fn pending_rows(&self) -> usize {
        0
    }
    fn close(&mut self, _: u32) {}
}

struct MarkSimState {
    /// Simulated GPU KV page pool bytes (`pages * PAGE_STRIDE`).
    kv_mem: Arc<Mutex<Vec<u8>>>,
    /// Simulated GPU `MarkArena` bytes (`mark_slots * MARK_BYTES`).
    mark_arena_mem: Arc<Mutex<Vec<u8>>>,
    /// Simulated GPU live per-request positional-state slot bytes (`slots * MARK_BYTES`).
    live_slot_marks: Arc<Mutex<Vec<Vec<u8>>>>,
    /// Pages with GPU writes not yet synchronized by `PrefixFamily::drain()`.
    dirty_pages: Arc<Mutex<BTreeSet<u32>>>,
    /// `MarkArena` slots with GPU writes not yet synchronized by `PrefixFamily::drain()`.
    dirty_mark_slots: Arc<Mutex<BTreeSet<u32>>>,
    drain_calls: AtomicUsize,
    mark_captures: AtomicUsize,
    mark_restores: AtomicUsize,
}

impl MarkSimState {
    fn new(pages: usize, mark_slots: usize, slots: usize) -> Arc<Self> {
        Arc::new(Self {
            kv_mem: Arc::new(Mutex::new(vec![0u8; pages * PAGE_STRIDE])),
            mark_arena_mem: Arc::new(Mutex::new(vec![0u8; mark_slots * MARK_BYTES])),
            live_slot_marks: Arc::new(Mutex::new(vec![vec![0u8; MARK_BYTES]; slots])),
            dirty_pages: Arc::new(Mutex::new(BTreeSet::new())),
            dirty_mark_slots: Arc::new(Mutex::new(BTreeSet::new())),
            drain_calls: AtomicUsize::new(0),
            mark_captures: AtomicUsize::new(0),
            mark_restores: AtomicUsize::new(0),
        })
    }

    fn mark_page_dirty(&self, page: u32) {
        self.dirty_pages.lock().unwrap().insert(page);
    }

    fn mark_slot_dirty(&self, slot: u32) {
        self.dirty_mark_slots.lock().unwrap().insert(slot);
    }

    fn assert_page_drained(&self, page: u32, op: &str) {
        assert!(
            !self.dirty_pages.lock().unwrap().contains(&page),
            "ordering violation ({op}): page {page} accessed by DMA before PrefixFamily::drain()"
        );
    }

    fn record_drain(&self) {
        self.dirty_pages.lock().unwrap().clear();
        self.dirty_mark_slots.lock().unwrap().clear();
        self.drain_calls.fetch_add(1, Ordering::SeqCst);
    }

    fn poison_all_gpu_memory(&self) {
        self.kv_mem.lock().unwrap().fill(0xCC);
        self.mark_arena_mem.lock().unwrap().fill(0xDD);
        for slot_buf in self.live_slot_marks.lock().unwrap().iter_mut() {
            slot_buf.fill(0xEE);
        }
    }

    fn make_mark_vault(&self, capacity_slots: usize) -> InMemoryMarkSideVault {
        let arena_r = Arc::clone(&self.mark_arena_mem);
        let arena_w = Arc::clone(&self.mark_arena_mem);
        let dirty_r = Arc::clone(&self.dirty_mark_slots);
        let dirty_w = Arc::clone(&self.dirty_mark_slots);
        InMemoryMarkSideVault::new(
            MARK_BYTES,
            (capacity_slots * MARK_BYTES) as u64,
            move |range| {
                let off = range
                    .addr
                    .checked_sub(MARK_ARENA_BASE)
                    .ok_or_else(|| KvPagingError::Rejected("mark addr below base".into()))?
                    as usize;
                let slot = (off / MARK_BYTES) as u32;
                assert!(
                    !dirty_r.lock().unwrap().contains(&slot),
                    "ordering violation (capture_mark): MarkSlot {slot} read before PrefixFamily::drain()"
                );
                let mem = arena_r.lock().unwrap();
                Ok(mem[off..off + range.bytes].to_vec())
            },
            move |range, data| {
                let off = range
                    .addr
                    .checked_sub(MARK_ARENA_BASE)
                    .ok_or_else(|| KvPagingError::Rejected("mark addr below base".into()))?
                    as usize;
                let slot = (off / MARK_BYTES) as u32;
                assert!(
                    !dirty_w.lock().unwrap().contains(&slot),
                    "ordering violation (restore_mark): MarkSlot {slot} written before PrefixFamily::drain()"
                );
                let mut mem = arena_w.lock().unwrap();
                mem[off..off + range.bytes].copy_from_slice(data);
                Ok(())
            },
        )
        .expect("InMemoryMarkSideVault init")
    }
}

struct MarkSimFamily {
    layout: FamilyLayout,
    sim: Arc<MarkSimState>,
}

impl MarkSimFamily {
    fn new(pages: usize, open_page: OpenPageRows, sim: Arc<MarkSimState>) -> Self {
        Self {
            layout: FamilyLayout {
                open_page,
                page_rows: PAGE_ROWS,
                pages,
                page_bytes: LATENT_PAGE_BYTES + INDEX_PAGE_BYTES,
                mark_bytes: MARK_BYTES,
                draft_bytes: 0,
                rule: ReuseRule::EXACT,
                mark_store: MarkStore::Arena,
                page_owners: PageOwners::Uniform,
                draft_page_bytes: 0,
            },
            sim,
        }
    }

    /// The same storage as a family whose pages are its whole state (no marks, page-aligned reuse).
    fn paged(pages: usize, sim: Arc<MarkSimState>) -> Self {
        let mut family = Self::new(pages, OpenPageRows::NoBmsPages, sim);
        family.layout.mark_bytes = 0;
        family.layout.rule = ReuseRule::paged(PAGE_ROWS);
        family
    }
}

impl PrefixFamily<()> for MarkSimFamily {
    type Placement = MarkPlacement;

    fn layout(&self) -> FamilyLayout {
        self.layout
    }

    fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
        if self.layout.mark_bytes == 0 {
            return cuteafd_engine::prefix::FamilyKvTierSpec::supported_host_ddr5(
                "hy4_sched_sim",
                cuteafd_core::prefix::KvTierPageKind::MlaPagedKv,
                PAGE_ROWS as u16,
                false,
                false,
            );
        }
        cuteafd_engine::prefix::FamilyKvTierSpec::supported_with_marks_host_ddr5(
            "glm54_mark_sched_sim",
            cuteafd_core::prefix::KvTierPageKind::MlaHybridWithMarks,
            PAGE_ROWS as u16,
            false,
            false,
        )
    }

    fn pages<'p>(&self, p: &'p MarkPlacement) -> &'p [u32] {
        &p.pages
    }

    fn extend_pages(&self, p: &mut MarkPlacement, pages: &[u32]) -> Result<(), BoxError> {
        p.pages.extend_from_slice(pages);
        Ok(())
    }

    fn commit_point(&self, p: &MarkPlacement) -> usize {
        p.len
    }

    fn write_frontier(&self, len: usize) -> usize {
        if self.layout.open_page == OpenPageRows::CarriedByMark {
            cuteafd_core::bms_write_frontier(len)
        } else {
            len
        }
    }

    fn capture(&self, slot: MarkSlot, placement: &MarkPlacement, _len: usize) -> Result<(), BoxError> {
        let live = self.sim.live_slot_marks.lock().unwrap()[placement.slot as usize].clone();
        let off = slot.0 as usize * MARK_BYTES;
        self.sim.mark_arena_mem.lock().unwrap()[off..off + MARK_BYTES].copy_from_slice(&live);
        self.sim.mark_slot_dirty(slot.0);
        self.sim.mark_captures.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn restore(
        &self,
        mark: Option<MarkSlot>,
        placement: &mut MarkPlacement,
        len: usize,
    ) -> Result<(), BoxError> {
        let slot = mark.ok_or("mark-bearing restore requires a MarkSlot")?;
        let off = slot.0 as usize * MARK_BYTES;
        let bytes = self.sim.mark_arena_mem.lock().unwrap()[off..off + MARK_BYTES].to_vec();
        self.sim.live_slot_marks.lock().unwrap()[placement.slot as usize].copy_from_slice(&bytes);
        placement.len = len;
        placement.restored_from_mark = true;
        self.sim.mark_restores.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn plan_restore(&self, candidate: RestoreCandidate<'_>) -> RestorePlan {
        RestorePlan::under(self.layout.reuse(), candidate)
    }

    fn restore_with(
        &self,
        mark: Option<&Mark>,
        _meta: Option<&()>,
        placement: &mut MarkPlacement,
        plan: &RestorePlan,
        context: &RestoreContext<'_>,
    ) -> Result<(), BoxError> {
        if self.layout.mark_bytes == 0 {
            // Pages are the whole state: the simulated positional state follows from the tokens.
            let resume = plan.resume();
            placement.len = resume;
            placement.verified_tokens = context.native_tokens[..resume].to_vec();
            self.sim.live_slot_marks.lock().unwrap()[placement.slot as usize]
                .copy_from_slice(&expected_mark_bytes(&placement.verified_tokens));
            return Ok(());
        }
        let Some(Mark::Slot(slot)) = mark else {
            return Err("mark-bearing restore_with missing Mark::Slot".into());
        };
        let resume = plan.resume();
        self.restore(Some(*slot), placement, resume)?;
        placement.verified_tokens = context.native_tokens[..resume].to_vec();
        Ok(())
    }

    fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError> {
        let mut mem = self.sim.kv_mem.lock().unwrap();
        let src_lat = latent_page_offset(copy.from);
        let dst_lat = latent_page_offset(copy.to);
        let lat_bytes = copy.rows * LATENT_ROW_BYTES;
        let tmp_lat = mem[src_lat..src_lat + lat_bytes].to_vec();
        mem[dst_lat..dst_lat + lat_bytes].copy_from_slice(&tmp_lat);

        let src_idx = index_page_offset(copy.from);
        let dst_idx = index_page_offset(copy.to);
        let idx_bytes = copy.rows * INDEX_ROW_BYTES;
        let tmp_idx = mem[src_idx..src_idx + idx_bytes].to_vec();
        mem[dst_idx..dst_idx + idx_bytes].copy_from_slice(&tmp_idx);
        drop(mem);
        self.sim.mark_page_dirty(copy.to);
        Ok(())
    }

    fn drain(&self) -> Result<(), BoxError> {
        self.sim.record_drain();
        Ok(())
    }

    fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
        vec![
            DeviceRange {
                addr: latent_page_offset(page) as u64,
                bytes: LATENT_PAGE_BYTES,
            },
            DeviceRange {
                addr: index_page_offset(page) as u64,
                bytes: INDEX_PAGE_BYTES,
            },
        ]
    }

    fn mark_segments(&self, slot: MarkSlot) -> Vec<DeviceRange> {
        vec![DeviceRange {
            addr: MARK_ARENA_BASE + (slot.0 as u64) * (MARK_BYTES as u64),
            bytes: MARK_BYTES,
        }]
    }
}

struct MarkDualBankMapper {
    specs: Vec<tx::StoreLegSpec>,
}

impl MarkDualBankMapper {
    fn new() -> Self {
        Self {
            specs: vec![
                tx::StoreLegSpec {
                    vault_id: 0,
                    owner_rank: 0,
                    format_tag: 1,
                    subpage_rows: PAGE_ROWS as u16,
                },
                tx::StoreLegSpec {
                    vault_id: 1,
                    owner_rank: 0,
                    format_tag: 2,
                    subpage_rows: PAGE_ROWS as u16,
                },
            ],
        }
    }
}

impl KvTierPageMapper for MarkDualBankMapper {
    fn store_leg_specs(&self, _tier: BackingTier) -> &[tx::StoreLegSpec] {
        &self.specs
    }

    fn build_store_reqs(
        &mut self,
        _tier: BackingTier,
        unit_pages: &[u32],
        legs: &[ComponentLeg],
    ) -> Vec<VaultStoreReq> {
        assert_eq!(unit_pages.len(), 1);
        let page = unit_pages[0];
        vec![
            VaultStoreReq {
                vault_id: legs[0].vault_id,
                slot: legs[0].slot,
                generation: legs[0].generation,
                bank_ranges: vec![DeviceRange {
                    addr: latent_page_offset(page) as u64,
                    bytes: LATENT_PAGE_BYTES,
                }],
                producer_ready_token: 0,
                device_id: 0,
            },
            VaultStoreReq {
                vault_id: legs[1].vault_id,
                slot: legs[1].slot,
                generation: legs[1].generation,
                bank_ranges: vec![DeviceRange {
                    addr: index_page_offset(page) as u64,
                    bytes: INDEX_PAGE_BYTES,
                }],
                producer_ready_token: 0,
                device_id: 0,
            },
        ]
    }

    fn build_fetch_reqs(
        &mut self,
        _tier: BackingTier,
        _unit_idx: usize,
        frames: &[(u32, u64)],
        legs: &[ComponentLeg],
    ) -> Vec<VaultFetchReq> {
        assert_eq!(frames.len(), 1);
        let page = frames[0].0;
        vec![
            VaultFetchReq {
                vault_id: legs[0].vault_id,
                slot: legs[0].slot,
                generation: legs[0].generation,
                dst_ranges: vec![(
                    0,
                    DeviceRange {
                        addr: latent_page_offset(page) as u64,
                        bytes: LATENT_PAGE_BYTES,
                    },
                )],
                device_id: 0,
            },
            VaultFetchReq {
                vault_id: legs[1].vault_id,
                slot: legs[1].slot,
                generation: legs[1].generation,
                dst_ranges: vec![(
                    0,
                    DeviceRange {
                        addr: index_page_offset(page) as u64,
                        bytes: INDEX_PAGE_BYTES,
                    },
                )],
                device_id: 0,
            },
        ]
    }
}

/// Shared control surface for [`DelayedMarkVault`] supporting delayed async stores (`> 8` polls),
/// held fetches/stores, exact submission counters, and `PrefixFamily::drain()` ordering checks.
#[derive(Clone)]
struct VaultControl {
    hold_fetches: Arc<AtomicBool>,
    /// Opens the fetch gate at the n-th `drive()` from now (0: the gate stays as it is).
    open_fetches_in_drives: Arc<AtomicUsize>,
    hold_seals: Arc<AtomicBool>,
    fail_seals: Arc<AtomicBool>,
    seal_delay_drives: Arc<AtomicUsize>,
    fetch_submits: Arc<AtomicUsize>,
    seal_submits: Arc<AtomicUsize>,
    in_flight_seals: Arc<AtomicUsize>,
    on_fetch_ready: Arc<Mutex<Option<Box<dyn FnOnce() + Send>>>>,
}

impl Default for VaultControl {
    fn default() -> Self {
        Self {
            hold_fetches: Arc::new(AtomicBool::new(false)),
            open_fetches_in_drives: Arc::new(AtomicUsize::new(0)),
            hold_seals: Arc::new(AtomicBool::new(false)),
            fail_seals: Arc::new(AtomicBool::new(false)),
            seal_delay_drives: Arc::new(AtomicUsize::new(0)),
            fetch_submits: Arc::new(AtomicUsize::new(0)),
            seal_submits: Arc::new(AtomicUsize::new(0)),
            in_flight_seals: Arc::new(AtomicUsize::new(0)),
            on_fetch_ready: Arc::new(Mutex::new(None)),
        }
    }
}

/// Controllable `HostDdr5Vault` wrapper enforcing `PrefixFamily::drain()`-before-DMA ordering on
/// every seal and fetch and supporting both delayed stores (`seal_delay_drives`) and gated
/// fetches/stores (`hold_fetches` / `hold_seals`).
struct DelayedMarkVault {
    inner: HostDdr5Vault,
    sim: Arc<MarkSimState>,
    ctrl: VaultControl,
    pending_fetches: BTreeMap<u64, BackingTicket>,
    pending_seals: BTreeMap<u64, (BackingTicket, usize)>,
    next_gated_id: u64,
}

impl DelayedMarkVault {
    fn new(inner: HostDdr5Vault, sim: Arc<MarkSimState>, ctrl: VaultControl) -> Self {
        Self {
            inner,
            sim,
            ctrl,
            pending_fetches: BTreeMap::new(),
            pending_seals: BTreeMap::new(),
            next_gated_id: 1_000_000,
        }
    }
}

impl BackingVault for DelayedMarkVault {
    fn tier(&self) -> BackingTier {
        self.inner.tier()
    }
    fn health(&self) -> &TierHealth {
        self.inner.health()
    }
    fn vault_count(&self) -> usize {
        self.inner.vault_count()
    }
    fn vault_layout(&self, vault_id: u32) -> Result<KvVaultLayout, KvPagingError> {
        self.inner.vault_layout(vault_id)
    }
    fn vault_geometry(&self, vault_id: u32) -> Result<VaultComponentGeometry, KvPagingError> {
        self.inner.vault_geometry(vault_id)
    }
    fn vault_capacity(&self, vault_id: u32) -> Result<u32, KvPagingError> {
        self.inner.vault_capacity(vault_id)
    }
    fn vault_free_slots(&self, vault_id: u32) -> Result<u32, KvPagingError> {
        self.inner.vault_free_slots(vault_id)
    }
    fn destination_address_space(&self, device_id: u32) -> u64 {
        self.inner.destination_address_space(device_id)
    }
    fn reserve_slot(&mut self, vault_id: u32) -> Result<(u32, u64), KvPagingError> {
        self.inner.reserve_slot(vault_id)
    }
    fn release_slot(
        &mut self,
        vault_id: u32,
        slot: u32,
        generation: u64,
    ) -> Result<(), KvPagingError> {
        self.inner.release_slot(vault_id, slot, generation)
    }
    fn submit_seal(&mut self, req: &VaultStoreReq) -> Result<BackingTicket, KvPagingError> {
        for range in &req.bank_ranges {
            let page = (range.addr as usize / PAGE_STRIDE) as u32;
            self.sim.assert_page_drained(page, "submit_seal");
        }
        if self.ctrl.fail_seals.load(Ordering::Acquire) {
            self.ctrl.seal_submits.fetch_add(1, Ordering::SeqCst);
            return Err(KvPagingError::Rejected("injected persistent seal failure".into()));
        }
        let inner_ticket = self.inner.submit_seal(req)?;
        self.ctrl.seal_submits.fetch_add(1, Ordering::SeqCst);
        let delay = self.ctrl.seal_delay_drives.load(Ordering::Acquire);
        if delay > 0 || self.ctrl.hold_seals.load(Ordering::Acquire) {
            let id = self.next_gated_id;
            self.next_gated_id += 1;
            self.pending_seals.insert(id, (inner_ticket, delay));
            self.ctrl
                .in_flight_seals
                .store(self.pending_seals.len(), Ordering::Release);
            return Ok(BackingTicket::Host(id));
        }
        Ok(inner_ticket)
    }
    fn submit_fetch(&mut self, req: &VaultFetchReq) -> Result<BackingTicket, KvPagingError> {
        for &(_, range) in &req.dst_ranges {
            let page = (range.addr as usize / PAGE_STRIDE) as u32;
            self.sim.assert_page_drained(page, "submit_fetch");
        }
        let inner_ticket = self.inner.submit_fetch(req)?;
        self.ctrl.fetch_submits.fetch_add(1, Ordering::SeqCst);
        let id = self.next_gated_id;
        self.next_gated_id += 1;
        self.pending_fetches.insert(id, inner_ticket);
        Ok(BackingTicket::Host(id))
    }
    fn drive(&mut self) -> Result<(), KvPagingError> {
        let drives = self.ctrl.open_fetches_in_drives.load(Ordering::Acquire);
        if drives > 0 {
            self.ctrl.open_fetches_in_drives.store(drives - 1, Ordering::Release);
            if drives == 1 {
                self.ctrl.hold_fetches.store(false, Ordering::Release);
            }
        }
        for (_, remaining) in self.pending_seals.values_mut() {
            if *remaining > 0 {
                *remaining -= 1;
            }
        }
        self.inner.drive()
    }
    fn poll_ticket(&mut self, ticket: BackingTicket) -> VaultStatus {
        if let BackingTicket::Host(id) = ticket {
            if let Some(&(_, remaining)) = self.pending_seals.get(&id) {
                if self.ctrl.hold_seals.load(Ordering::Acquire) || remaining > 0 {
                    return VaultStatus::Pending;
                }
                let (inner_ticket, _) = self.pending_seals.remove(&id).unwrap();
                self.ctrl
                    .in_flight_seals
                    .store(self.pending_seals.len(), Ordering::Release);
                return self.inner.poll_ticket(inner_ticket);
            }
            if self.pending_fetches.contains_key(&id) {
                if self.ctrl.hold_fetches.load(Ordering::Acquire) {
                    return VaultStatus::Pending;
                }
                let inner_ticket = self.pending_fetches.remove(&id).unwrap();
                let status = self.inner.poll_ticket(inner_ticket);
                if matches!(status, VaultStatus::CompleteGpuVisible)
                    && self.pending_fetches.is_empty()
                {
                    if let Some(cb) = self.ctrl.on_fetch_ready.lock().unwrap().take() {
                        cb();
                    }
                }
                return status;
            }
        }
        self.inner.poll_ticket(ticket)
    }
    fn has_pending_work(&self) -> bool {
        !self.pending_fetches.is_empty()
            || !self.pending_seals.is_empty()
            || self.inner.has_pending_work()
    }
    fn mark_down(&mut self, quiescent: bool, reason: String) {
        self.inner.mark_down(quiescent, reason);
    }
}

struct DelayedServingVault {
    vault: DelayedMarkVault,
}

impl<E: cuteafd_hostcache::copy::CopyEngine, M> ServingVault<E, M> for DelayedServingVault {
    fn backing_tier(&self) -> BackingTier {
        self.vault.tier()
    }
    fn access_vault(
        &mut self,
        _cache: &mut PrefixCache<E, M>,
        f: &mut dyn FnMut(&mut dyn BackingVault),
    ) -> Result<(), KvPagingError> {
        f(&mut self.vault);
        Ok(())
    }
}

/// Shared factory helper building a mark-bearing `KvTierRuntime` backed by [`DelayedMarkVault`]
/// + [`InMemoryMarkSideVault`] (eliminating repeated per-test runtime builder boilerplate).
struct MarkRuntimeSpec {
    vault_slots: u64,
    mark_vault_slots: usize,
    max_restore_units_per_step: usize,
    max_evict_units_per_step: usize,
    max_poll_rounds_per_step: usize,
}

impl Default for MarkRuntimeSpec {
    fn default() -> Self {
        Self {
            vault_slots: 16,
            mark_vault_slots: 16,
            max_restore_units_per_step: 4,
            max_evict_units_per_step: 4,
            max_poll_rounds_per_step: 8,
        }
    }
}

fn build_test_mark_runtime<'a>(
    sim: Arc<MarkSimState>,
    spec: &MarkRuntimeSpec,
    ctrl: VaultControl,
    telemetry: Option<Arc<Mutex<KvTierServingStats>>>,
) -> anyhow::Result<KvTierRuntime<'a, HostCopyEngine<'a>, ()>> {
    let layouts = [
        KvVaultLayout::new(
            spec.vault_slots,
            1,
            plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64),
            1,
        )?,
        KvVaultLayout::new(
            spec.vault_slots,
            1,
            plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64),
            1,
        )?,
    ];
    let host_vault = HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&sim.kv_mem)))?;
    let vault = DelayedMarkVault::new(host_vault, Arc::clone(&sim), ctrl);
    let mark_vault = sim.make_mark_vault(spec.mark_vault_slots);
    let mut rt = KvTierRuntime::new(
        KvTierConfig {
            mode: KvTierMode::HostDdr5,
            native_unit_rows: PAGE_ROWS as u16,
            max_restore_units_per_step: spec.max_restore_units_per_step,
            max_evict_units_per_step: spec.max_evict_units_per_step,
        },
        Box::new(DelayedServingVault { vault }),
        None,
        Box::new(MarkDualBankMapper::new()),
        None,
        WakeSignal::new(),
        Arc::new(tokio::sync::Notify::new()),
        Arc::new(AtomicBool::new(false)),
    )?
    .with_max_poll_rounds_per_step(spec.max_poll_rounds_per_step)
    .with_mark_vault(Box::new(mark_vault));
    if let Some(obs) = telemetry {
        rt = rt.with_telemetry_observer(obs);
    }
    Ok(rt)
}

type MarkRuntimeBuilder<'a> = Box<
    dyn Fn(
            &PrefixArgs,
            &MarkSimFamily,
            &mut PrefixCache<HostCopyEngine<'a>, ()>,
        ) -> anyhow::Result<Option<KvTierRuntime<'a, HostCopyEngine<'a>, ()>>>
        + 'a,
>;

fn make_mark_runtime_builder<'a>(
    sim: Arc<MarkSimState>,
    spec: MarkRuntimeSpec,
    ctrl: VaultControl,
    telemetry: Arc<Mutex<KvTierServingStats>>,
) -> MarkRuntimeBuilder<'a> {
    Box::new(move |_, _, _| {
        Ok(Some(build_test_mark_runtime(
            Arc::clone(&sim),
            &spec,
            ctrl.clone(),
            Some(Arc::clone(&telemetry)),
        )?))
    })
}

struct MarkSchedulerBackend<'a> {
    library: &'a NativeLibrary,
    head: CuteafdDeviceBuffer,
    stream: *mut std::ffi::c_void,
    pool_pages: usize,
    mark_slots: usize,
    max_context: usize,
    prefill_rows: usize,
    slots: usize,
    open_page: OpenPageRows,
    sim: Arc<MarkSimState>,
    profile: RefCell<[f64; 2]>,
    runtime_builder: MarkRuntimeBuilder<'a>,
    verified_mark_restores: Arc<AtomicUsize>,
    bound_media_spans: Arc<AtomicUsize>,
    decode_steps_during_inflight_seal: Arc<AtomicUsize>,
    vault_ctrl: Option<VaultControl>,
    stop_signal: Option<(Arc<AtomicBool>, Arc<tokio::sync::Notify>)>,
    on_before_prefill: Option<Arc<dyn Fn(&MarkPlacement) + Send + Sync>>,
    /// Pages are the whole state ([`MarkSimFamily::paged`]).
    paged: bool,
    /// Check every byte of a request's KV on each decode step, or only every n-th row.
    decode_check_rows: usize,
    /// Runs on the scheduler thread at the start of every tick.
    on_tick: Option<TickHook<'a>>,
    /// Runs on the scheduler thread before it sleeps until the next request.
    on_idle: Option<Rc<dyn Fn() + 'a>>,
    fail_restore_once: Cell<bool>,
    /// Runs on the scheduler thread when it cancels a placement, before the KV tier cancels its restore.
    on_cancel: Option<Rc<dyn Fn() + 'a>>,
    /// Runs after the KV tier has shut down, before the cache is dropped.
    on_shutdown: Option<TickHook<'a>>,
}

type TickHook<'a> = Rc<
    dyn Fn(&mut PrefixCache<HostCopyEngine<'a>, ()>, &MarkSimFamily) -> anyhow::Result<()> + 'a,
>;

impl<'a> MarkSchedulerBackend<'a> {
    fn verify_prefix_kv_and_mark(&self, placement: &MarkPlacement, phase: &str) {
        let n = placement.len;
        assert_eq!(
            placement.verified_tokens.len(),
            n,
            "{phase}: verified_tokens len ({}) != placement.len ({n})",
            placement.verified_tokens.len()
        );
        {
            let mem = self.sim.kv_mem.lock().unwrap();
            for pos in 0..n {
                let page = placement.pages[pos / PAGE_ROWS];
                let row = pos % PAGE_ROWS;
                let token = placement.verified_tokens[pos];
                let lat_off = latent_page_offset(page) + row * LATENT_ROW_BYTES;
                assert_eq!(
                    &mem[lat_off..lat_off + LATENT_ROW_BYTES],
                    &expected_latent_row(token, pos),
                    "{phase}: latent KV mismatch at pos={pos} page={page}"
                );
                let idx_off = index_page_offset(page) + row * INDEX_ROW_BYTES;
                assert_eq!(
                    &mem[idx_off..idx_off + INDEX_ROW_BYTES],
                    &expected_index_row(token, pos),
                    "{phase}: index KV mismatch at pos={pos} page={page}"
                );
            }
        }
        if n > 0 {
            let live_mark =
                self.sim.live_slot_marks.lock().unwrap()[placement.slot as usize].clone();
            let want_mark = expected_mark_bytes(&placement.verified_tokens);
            assert_eq!(
                live_mark, want_mark,
                "{phase}: positional mark bytes mismatch at len={n} slot={}",
                placement.slot
            );
            if placement.restored_from_mark {
                self.verified_mark_restores.fetch_add(1, Ordering::SeqCst);
            }
        }
    }

    fn write_kv_and_update_mark(&self, placement: &mut MarkPlacement, tokens: &[u32]) {
        let start = placement.len;
        let mut touched_pages = Vec::new();
        {
            let mut mem = self.sim.kv_mem.lock().unwrap();
            for (i, &token) in tokens.iter().enumerate() {
                let pos = start + i;
                let page = placement.pages[pos / PAGE_ROWS];
                let row = pos % PAGE_ROWS;
                let lat_off = latent_page_offset(page) + row * LATENT_ROW_BYTES;
                mem[lat_off..lat_off + LATENT_ROW_BYTES]
                    .copy_from_slice(&expected_latent_row(token, pos));
                let idx_off = index_page_offset(page) + row * INDEX_ROW_BYTES;
                mem[idx_off..idx_off + INDEX_ROW_BYTES]
                    .copy_from_slice(&expected_index_row(token, pos));
                placement.verified_tokens.push(token);
                touched_pages.push(page);
            }
        }
        for page in touched_pages {
            self.sim.mark_page_dirty(page);
        }
        placement.len = start + tokens.len();
        let updated_mark = expected_mark_bytes(&placement.verified_tokens);
        self.sim.live_slot_marks.lock().unwrap()[placement.slot as usize]
            .copy_from_slice(&updated_mark);
    }

    fn write_logits(&self, winners: &[u32]) -> anyhow::Result<DeviceLogits> {
        let mut bytes = Vec::with_capacity(winners.len() * TEST_VOCAB * 4);
        for &winner in winners {
            for v in 0..TEST_VOCAB {
                let score = if v == winner as usize { 10.0f32 } else { 0.0f32 };
                bytes.extend_from_slice(&score.to_le_bytes());
            }
        }
        self.library.copy_h2d(self.head, &bytes)?;
        Ok(DeviceLogits {
            ptr: self.head.ptr,
            rows: winners.len(),
            vocab: TEST_VOCAB,
            stride: TEST_VOCAB,
            stream: self.stream,
            greedy: None,
        })
    }
}

impl<'a> Backend<'a> for MarkSchedulerBackend<'a> {
    type Placement = MarkPlacement;
    type Draft = NoopDraft;
    type History = ();
    type Coordinates = ();
    type Encoder = crate::shared::qwen::Encoder;
    type Meta = ();
    type Prefix = MarkSimFamily;

    fn geometry(&self) -> Geometry {
        Geometry {
            family: "glm54",
            vocab_size: TEST_VOCAB,
            max_context: self.max_context,
            slots: self.slots,
            prefill_rows: self.prefill_rows,
            decode_rows: self.slots,
        }
    }

    fn library(&self) -> &'a NativeLibrary {
        self.library
    }

    fn profile(&self) -> &RefCell<[f64; 2]> {
        &self.profile
    }

    fn elastic_sidecar_stop_signal(
        &self,
    ) -> Option<(Arc<AtomicBool>, Arc<tokio::sync::Notify>)> {
        self.stop_signal.clone()
    }

    fn prefix_cache(
        &self,
        args: &PrefixArgs,
        _lanes: usize,
    ) -> anyhow::Result<(Self::Prefix, PrefixCache<HostCopyEngine<'a>, ()>)> {
        let family = if self.paged {
            MarkSimFamily::paged(self.pool_pages, Arc::clone(&self.sim))
        } else {
            MarkSimFamily::new(self.pool_pages, self.open_page, Arc::clone(&self.sim))
        };
        let cache = PrefixCache::new(
            family.layout(),
            PrefixConfig {
                entries: args.prefix_cache_entries,
                mark_slots: self.mark_slots,
                keep_logits: true,
                min_tokens: 1,
            },
            None,
        )?;
        Ok((family, cache))
    }

    fn poll_idle(&self) -> anyhow::Result<()> {
        if let Some(hook) = &self.on_idle {
            hook();
        }
        Ok(())
    }

    fn poll_elastic_vmm(
        &self,
        cache: &mut PrefixCache<HostCopyEngine<'a>, ()>,
        family: &MarkSimFamily,
    ) -> anyhow::Result<()> {
        self.on_tick.as_ref().map_or(Ok(()), |hook| hook(cache, family))
    }

    fn cancel(&self, _: &MarkPlacement) -> anyhow::Result<()> {
        if let Some(hook) = &self.on_cancel {
            hook();
        }
        Ok(())
    }

    fn shutdown_elastic_vmm(
        &self,
        cache: &mut PrefixCache<HostCopyEngine<'a>, ()>,
        family: &MarkSimFamily,
    ) -> anyhow::Result<()> {
        self.on_shutdown.as_ref().map_or(Ok(()), |hook| hook(cache, family))
    }

    fn build_kv_tier_runtime(
        &self,
        args: &PrefixArgs,
        family: &Self::Prefix,
        cache: &mut PrefixCache<HostCopyEngine<'a>, ()>,
    ) -> anyhow::Result<Option<KvTierRuntime<'a, HostCopyEngine<'a>, ()>>> {
        (self.runtime_builder)(args, family, cache)
    }

    fn prepare(
        &self,
        job: NativeRequest,
        tokens: Vec<u32>,
    ) -> anyhow::Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
        let keys = MediaKeys::new(&tokens, TEST_VOCAB as u32, &[])?;
        let req_media = RequestMedia::new(Vec::new(), 8, tokens.len())?;
        Ok((Prompt { job, tokens, keys }, req_media, Vec::new()))
    }

    fn probe_features(
        &self,
        _: &Prompt,
        _: &mut RequestMedia,
        _: &mut EmbeddingCache,
        _: &Path,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    fn coordinates(&self, _: &[u32], _: &NativeRequest, _: &RequestMedia) -> anyhow::Result<()> {
        Ok(())
    }

    fn placement(&self, pages: Vec<u32>, slot: i32) -> MarkPlacement {
        MarkPlacement {
            len: 0,
            slot,
            pages,
            spans: Vec::new(),
            verified_tokens: Vec::new(),
            restored_from_mark: false,
        }
    }

    fn bind_request(
        &self,
        placement: &mut MarkPlacement,
        _: (),
        media: RequestMedia,
        _tokens: &[u32],
        resume: usize,
    ) -> anyhow::Result<()> {
        if placement.restored_from_mark && self.fail_restore_once.replace(false) {
            anyhow::bail!("injected vaulted bind failure");
        }
        placement.spans = media.spans().to_vec();
        if !media.spans().is_empty() {
            assert!(
                media.ready(resume, media.prompt_len()),
                "bind_request received unencoded media span for resume={resume}"
            );
            self.bound_media_spans
                .fetch_add(media.spans().len(), Ordering::SeqCst);
        }
        Ok(())
    }

    fn history(&self, _: &MarkPlacement) {}

    fn require_live(&self) -> anyhow::Result<()> {
        Ok(())
    }

    fn prefill_device(
        &self,
        placement: &mut MarkPlacement,
        tokens: &[u32],
        _: usize,
        _: &RefPagePool,
    ) -> anyhow::Result<Option<DeviceLogits>> {
        if let Some(cb) = &self.on_before_prefill {
            cb(placement);
        }
        self.verify_prefix_kv_and_mark(placement, "prefill");
        self.write_kv_and_update_mark(placement, tokens);
        let winner = 65 + (placement.len as u32 % 26);
        Ok(Some(self.write_logits(&[winner])?))
    }

    fn verify_device(
        &self,
        requests: &mut [(&mut MarkPlacement, &[u32])],
        _speculative: bool,
        _: &RefPagePool,
    ) -> anyhow::Result<Option<DeviceLogits>> {
        if self
            .vault_ctrl
            .as_ref()
            .is_some_and(|c| c.in_flight_seals.load(Ordering::Acquire) > 0)
        {
            self.decode_steps_during_inflight_seal
                .fetch_add(1, Ordering::SeqCst);
        }
        let mut winners = Vec::with_capacity(requests.len());
        for (placement, tokens) in requests.iter_mut() {
            if placement.len % self.decode_check_rows == 0 {
                self.verify_prefix_kv_and_mark(placement, "decode");
            }
            self.write_kv_and_update_mark(placement, tokens);
            winners.push(97 + (placement.len as u32 % 26));
        }
        Ok(Some(self.write_logits(&winners)?))
    }

    fn score_device(
        &self,
        requests: &mut [(&mut MarkPlacement, &[u32])],
        pool: &RefPagePool,
    ) -> anyhow::Result<Option<DeviceLogits>> {
        self.verify_device(requests, false, pool)
    }

    fn verify_bucket_rows(&self, rows: usize, _: bool) -> usize {
        rows
    }

    fn verify_attention_trace(
        &self,
        _: &[Vec<usize>],
        _: usize,
    ) -> crate::shared::speculation_trace::Deferred {
        crate::shared::speculation_trace::Deferred::new(|| serde_json::Value::Null)
    }

    fn prefill_draft(
        &self,
        _: &MarkPlacement,
        _: usize,
        _: &[u32],
        _: Option<u32>,
        _: &mut NoopDraft,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    fn draft(
        &self,
        _: &mut [DraftSeq<'_, MarkPlacement, NoopDraft>],
        _: &mut DraftTiming,
        _: &mut TokenSelector<'_>,
    ) -> anyhow::Result<Vec<Vec<u32>>> {
        unreachable!("neural draft disabled in test")
    }

    fn accept(
        &self,
        _: &mut [Verified<'_, MarkPlacement, NoopDraft, ()>],
        _: bool,
    ) -> anyhow::Result<()> {
        Ok(())
    }
}

#[derive(Debug)]
struct RequestOutcome {
    prompt_tokens: usize,
    prompt_cache_hit_tokens: usize,
    generated_text: String,
    finished: bool,
    error: Option<NativeFailure>,
}

fn collect_request(
    mut rx: mpsc::UnboundedReceiver<std::result::Result<InferenceChunk, NativeFailure>>,
) -> RequestOutcome {
    let mut out = RequestOutcome {
        prompt_tokens: 0,
        prompt_cache_hit_tokens: 0,
        generated_text: String::new(),
        finished: false,
        error: None,
    };
    while let Some(item) = rx.blocking_recv() {
        match item {
            Ok(InferenceChunk::Ready { prompt_usage, .. }) => {
                out.prompt_tokens = prompt_usage.prompt_tokens;
                out.prompt_cache_hit_tokens = prompt_usage.prompt_cache_hit_tokens;
            }
            Ok(InferenceChunk::Text { content, .. }) => out.generated_text.push_str(&content),
            Ok(InferenceChunk::Finish { .. }) => out.finished = true,
            Ok(InferenceChunk::Token { .. }) => {}
            Err(err) => {
                out.error = Some(err);
                break;
            }
        }
    }
    out
}

/// Waker that holds the sending thread inside its `send`: the channel wakes its receiver on that
/// thread, after it has queued the item.
struct HoldSender {
    receiver: std::thread::ThreadId,
    sending: std::sync::mpsc::SyncSender<()>,
    resume: Mutex<std::sync::mpsc::Receiver<()>>,
}

impl std::task::Wake for HoldSender {
    fn wake(self: Arc<Self>) {
        // Registering can wake the receiver itself; a receiver that has gone holds nobody.
        if std::thread::current().id() != self.receiver && self.sending.send(()).is_ok() {
            let _ = self.resume.lock().unwrap().recv();
        }
    }
}

/// [`collect_request`] that runs `at_error` while the sender of the request's error is still held in
/// that `send`, so `at_error` sees what was true when the client was told, not what became true
/// until it ran. `waiting` runs once the receiver waits; an error sent before that is a failure.
fn collect_request_at_error(
    mut rx: mpsc::UnboundedReceiver<std::result::Result<InferenceChunk, NativeFailure>>,
    waiting: impl FnOnce(),
    at_error: impl FnOnce(),
) -> RequestOutcome {
    let (sending, held) = std::sync::mpsc::sync_channel(0);
    // Dropped on return and on a panic, which lets the sender go.
    let (resume, resumed) = std::sync::mpsc::channel();
    let waker = std::task::Waker::from(Arc::new(HoldSender {
        receiver: std::thread::current().id(),
        sending,
        resume: Mutex::new(resumed),
    }));
    let mut cx = std::task::Context::from_waker(&waker);
    let (relay, items) = mpsc::unbounded_channel();
    let mut waiting = Some(waiting);
    // After the first wait this polls only while it holds the sender, so no send goes unseen.
    loop {
        match rx.poll_recv(&mut cx) {
            std::task::Poll::Ready(Some(item)) => {
                let failed = item.is_err();
                relay.send(item).unwrap();
                if failed {
                    assert!(waiting.is_none(), "the request failed before its client waited");
                    at_error();
                    break;
                }
            }
            std::task::Poll::Ready(None) => break,
            std::task::Poll::Pending => {
                match waiting.take() {
                    Some(waiting) => waiting(),
                    None => resume.send(()).unwrap(),
                }
                held.recv().unwrap();
            }
        }
    }
    drop(relay);
    collect_request(items)
}

fn make_prefix_args(entries: usize, kv_tier: KvTierModeArg) -> PrefixArgs {
    let mut args = PrefixArgs::sidecar_device_only(entries);
    args.prefix_cache_entries = entries;
    args.kv_tier = kv_tier;
    args.host_cache_bytes = HostBudget::Bytes(64 << 20);
    args
}

/// Shared helper launching `shared::qwen::scheduler::schedule` with standard pure-CPU test
/// defaults (eliminating repeated `schedule(...)` boilerplate across tests).
fn run_mark_scheduler<'a>(
    backend: &MarkSchedulerBackend<'a>,
    snapshot_dir: &Path,
    rx: &mut mpsc::Receiver<NativeRequest>,
    stats: &Mutex<serde_json::Value>,
    max_sequences: usize,
    prefix: &PrefixArgs,
    media: Option<&mut MediaAdmission<Prompt, crate::shared::qwen::Encoder>>,
) -> anyhow::Result<()> {
    let mut default_media = MediaAdmission::new(
        EmbeddingCache::new(0),
        crate::shared::qwen::Encoder::Off,
        4,
    );
    let media_ref = media.unwrap_or(&mut default_media);
    schedule(
        backend,
        snapshot_dir,
        rx,
        stats,
        max_sequences,
        Drafts::None,
        Default::default(),
        Vec::new(),
        DecodeShareArgs { decode_share: 0.2 },
        prefix,
        LoopAbortConfig::default(),
        SelectPlacement::Host,
        media_ref,
        None,
        None,
        || Ok(()),
    )
}

#[allow(clippy::too_many_arguments)]
fn make_backend<'a>(
    library: &'a NativeLibrary,
    head: CuteafdDeviceBuffer,
    stream: *mut std::ffi::c_void,
    pool_pages: usize,
    mark_slots: usize,
    max_context: usize,
    prefill_rows: usize,
    slots: usize,
    open_page: OpenPageRows,
    sim: Arc<MarkSimState>,
    runtime_builder: MarkRuntimeBuilder<'a>,
) -> MarkSchedulerBackend<'a> {
    MarkSchedulerBackend {
        library,
        head,
        stream,
        pool_pages,
        mark_slots,
        max_context,
        prefill_rows,
        slots,
        open_page,
        sim,
        profile: RefCell::new([0.0; 2]),
        runtime_builder,
        verified_mark_restores: Arc::new(AtomicUsize::new(0)),
        bound_media_spans: Arc::new(AtomicUsize::new(0)),
        decode_steps_during_inflight_seal: Arc::new(AtomicUsize::new(0)),
        vault_ctrl: None,
        stop_signal: None,
        on_before_prefill: None,
        paged: false,
        decode_check_rows: 1,
        on_tick: None,
        on_idle: None,
        fail_restore_once: Cell::new(false),
        on_cancel: None,
        on_shutdown: None,
    }
}

/// `#52431` `[IMPORTANT] #4` (1/4): Real `shared::qwen::scheduler::schedule` mark-bearing vaulted
/// restore E2E across BOTH non-BMS (`NoBmsPages`) and BMS (`CarriedByMark`):
/// `Ready` -> `apply_ready_restore` (GPU staging `MarkSlot` upload + `restore_with`) ->
/// `bind_request` -> `prefill_device` -> `verify_device` with bit-for-bit KV + mark parity and
/// strict `PrefixFamily::drain()`-before-DMA ordering verification!
#[test]
fn real_scheduler_mark_vaulted_ready_bind_prefill_and_exact_roundtrip() -> anyhow::Result<()> {
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let device = Device { library: &library, id: 0 };
    let stream = DeviceStream::new(device)?;
    let head = Allocation::new(device, 4 * TEST_VOCAB * 4, Tag::workspace("test/mark-sched-head"))?;
    let dir = exact_byte_tokenizer();

    for (open_page, fail_bind) in [
        (OpenPageRows::NoBmsPages, false),
        (OpenPageRows::CarriedByMark, false),
        (OpenPageRows::NoBmsPages, true),
    ] {
        // 4-page card pool (256 tokens): A (128/140 tok) + B (128 tok) + C (128 tok)
        // forces exclusive eviction of A's KV pages AND positional mark to the backing vaults!
        let sim = MarkSimState::new(4, 4, 4);
        let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
        let mut backend = make_backend(
            &library,
            head.buffer,
            stream.raw,
            4,
            4,
            256,
            256,
            4,
            open_page,
            Arc::clone(&sim),
            make_mark_runtime_builder(
                Arc::clone(&sim),
                MarkRuntimeSpec::default(),
                VaultControl::default(),
                Arc::clone(&telemetry),
            ),
        );
        let released_hot = Rc::new(Cell::new(None));
        if fail_bind {
            backend.fail_restore_once.set(true);
            let observed = Rc::clone(&released_hot);
            let live = Arc::clone(&telemetry);
            backend.on_idle = Some(Rc::new(move || {
                let acc = live.lock().unwrap().accounting;
                if acc.restores_completed > 0 && observed.get().is_none() {
                    observed.set(Some(acc.hot_card_units));
                }
            }));
        }
        let verified_mark_restores = Arc::clone(&backend.verified_mark_restores);

        let (tx, mut rx) = mpsc::channel(8);
        let stats = Arc::new(Mutex::new(serde_json::Value::Null));
        let prefix = make_prefix_args(8, KvTierModeArg::HostDdr5);
        // Include partial open-page tokens (140 = 2 full pages + 12 open-page rows) for BMS CarriedByMark!
        let prompt_a_len = if open_page == OpenPageRows::CarriedByMark { 140 } else { 128 };
        let prompt_a = make_prompt(1, prompt_a_len);
        let prompt_b = make_prompt(2, 128);
        let prompt_c = make_prompt(3, 128);
        let sim_poison = Arc::clone(&sim);

        std::thread::scope(|scope| {
            let client = scope.spawn(move || {
                // 1. Seed A (turn captured at prompt_a_len + 1 with unique mark bytes).
                let (req_a, ev_a) = native_request(&prompt_a, 2);
                tx.blocking_send(req_a).unwrap();
                let oa = collect_request(ev_a);
                assert!(oa.finished && oa.error.is_none());
                assert_eq!(oa.prompt_cache_hit_tokens, 0);
                let turn_a_text = format!("{prompt_a}{}", oa.generated_text);

                // 2. Run B and C to fill card KV pool and force exclusive eviction of A (KV + mark).
                for p in [&prompt_b, &prompt_c] {
                    let (req, ev) = native_request(p, 1);
                    tx.blocking_send(req).unwrap();
                    let o = collect_request(ev);
                    assert!(o.finished && o.error.is_none());
                }

                // Poison ALL GPU memory so returning A2 can ONLY pass verification if BOTH KV pages
                // AND positional mark bytes are restored bit-for-bit from the vaults!
                sim_poison.poison_all_gpu_memory();

                // 3. Returning A2 extends A's exact turn frontier (prompt_a_len + 1 + 8 new tokens).
                let prompt_a2 = format!("{turn_a_text}{}", make_prompt(9, 8));
                let (req_a2, ev_a2) = native_request(&prompt_a2, 2);
                tx.blocking_send(req_a2).unwrap();
                let oa2 = collect_request(ev_a2);
                if fail_bind {
                    assert!(!oa2.finished);
                    assert!(matches!(oa2.error, Some(NativeFailure::Worker(ref e))
                        if e.contains("injected vaulted bind failure")));
                    return;
                }
                assert!(
                    oa2.finished && oa2.error.is_none(),
                    "open_page={open_page:?}: returning mark-bearing A2 failed: {:?}",
                    oa2.error
                );
                assert_eq!(
                    oa2.prompt_cache_hit_tokens,
                    prompt_a_len + 1,
                    "open_page={open_page:?}: expected exact vaulted turn mark restore hit == {}",
                    prompt_a_len + 1
                );
                drop(tx);
            });

            run_mark_scheduler(&backend, dir.path(), &mut rx, &stats, 4, &prefix, None).unwrap();
            client.join().unwrap();
        });

        assert!(
            sim.drain_calls.load(Ordering::SeqCst) >= 2,
            "PrefixFamily::drain() must have run before seals/mark captures and restores"
        );
        if fail_bind {
            // The three-page A2 placement evicted both two-page residents. Once
            // binding fails, no hot pages should remain even before shutdown.
            assert!(!backend.fail_restore_once.get());
            assert_eq!(released_hot.get(), Some(0));
        } else {
            assert!(
                verified_mark_restores.load(Ordering::SeqCst) >= 1,
                "open_page={open_page:?}: prefill/decode must have verified restored positional mark bytes"
            );
        }
        let fin = telemetry.lock().unwrap().clone();
        assert!(fin.shutdown_completed);
        assert!(fin.accounting.restores_completed >= 1);
        assert!(fin.accounting.vault_copies_deleted_after_restore >= 1);
        let marks = fin.marks.expect("mark vault telemetry present");
        assert!(marks.captures >= 1, "open_page={open_page:?}: mark must be captured on eviction");
        assert!(marks.restores >= 1, "open_page={open_page:?}: mark must be restored on hit");
        assert!(marks.releases >= marks.captures, "every captured mark must be released cleanly");
        assert_eq!(marks.used_slots, 0, "zero leaked mark slots after clean exit");
        assert_eq!(marks.quarantined_slots, 0);
        assert_eq!(fin.quarantined_frames, 0);
    }
    Ok(())
}

/// `#52431` `[IMPORTANT] #4` (2/4): Client disconnects RIGHT as a vaulted mark-bearing restore
/// completes (`RestoreCompletion::Ready`), hitting `scheduler.rs`'s `discard_ready_restore_mark`
/// path! Verifies zero leaked host mark slots, GPU `MarkArena` slots, KV pages, or state slots,
/// and that a subsequent conversation runs cleanly.
#[test]
fn real_scheduler_mark_restore_client_disconnect_at_ready_leaks_zero_pages_or_marks()
-> anyhow::Result<()> {
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let device = Device { library: &library, id: 0 };
    let stream = DeviceStream::new(device)?;
    let head = Allocation::new(device, 4 * TEST_VOCAB * 4, Tag::workspace("test/mark-disc-head"))?;
    let dir = exact_byte_tokenizer();

    let sim = MarkSimState::new(4, 4, 2);
    let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
    let ctrl = VaultControl::default();
    let backend = make_backend(
        &library,
        head.buffer,
        stream.raw,
        4,
        4,
        256,
        256,
        2,
        OpenPageRows::NoBmsPages,
        Arc::clone(&sim),
        make_mark_runtime_builder(
            Arc::clone(&sim),
            MarkRuntimeSpec::default(),
            ctrl.clone(),
            Arc::clone(&telemetry),
        ),
    );

    let (tx, mut rx) = mpsc::channel(8);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let prefix = make_prefix_args(8, KvTierModeArg::HostDdr5);
    let prompt_a = make_prompt(11, 128);
    let prompt_b = make_prompt(12, 128);
    let prompt_c = make_prompt(13, 128);
    let prompt_d = make_prompt(14, 128);
    let disconnected_at_ready = Arc::new(AtomicBool::new(false));
    let disc_flag = Arc::clone(&disconnected_at_ready);
    let cb_slot = Arc::clone(&ctrl.on_fetch_ready);

    std::thread::scope(|scope| {
        let client = scope.spawn(move || {
            for p in [&prompt_a, &prompt_b, &prompt_c] {
                let (req, ev) = native_request(p, 1);
                tx.blocking_send(req).unwrap();
                let o = collect_request(ev);
                assert!(o.finished && o.error.is_none());
            }

            // Drop `ev_a2` RIGHT as the final fetch ticket completes inside `poll_and_step`,
            // guaranteeing Step 3 observes `RestoreCompletion::Ready` with `events.is_closed() == true`!
            let prompt_a2 = format!("{prompt_a}{}", make_prompt(19, 8));
            let (req_a2, ev_a2) = native_request(&prompt_a2, 2);
            *cb_slot.lock().unwrap() = Some(Box::new(move || {
                drop(ev_a2);
                disc_flag.store(true, Ordering::Release);
            }));
            tx.blocking_send(req_a2).unwrap();

            // Subsequent healthy Conversation D must succeed with zero leaked pages/slots/marks!
            let (req_d, ev_d) = native_request(&prompt_d, 2);
            tx.blocking_send(req_d).unwrap();
            let od = collect_request(ev_d);
            assert!(
                od.finished && od.error.is_none(),
                "healthy conversation after Ready disconnect failed: {:?}",
                od.error
            );
            drop(tx);
        });

        run_mark_scheduler(&backend, dir.path(), &mut rx, &stats, 2, &prefix, None).unwrap();
        client.join().unwrap();
    });

    assert!(
        disconnected_at_ready.load(Ordering::Acquire),
        "test must have fired disconnect right at RestoreCompletion::Ready"
    );
    let fin = telemetry.lock().unwrap().clone();
    let marks = fin.marks.expect("mark telemetry");
    assert_eq!(marks.used_slots, 0, "disconnect at Ready must leak 0 host mark slots");
    assert_eq!(marks.quarantined_slots, 0);
    assert_eq!(fin.quarantined_frames, 0);
    assert!(fin.shutdown_completed);
    Ok(())
}

/// `#52431` `[IMPORTANT] #4` (3/4): Media re-queue at `RestoreCompletion::Ready`
/// (`pending.ready.reconcile(resume) -> Err(waiter)`):
/// A media-bearing request enters `MediaAdmission` with optimistic `resume = 128` (skipping image
/// encode for span `64..128`), then hits a vaulted mark-bearing 64-token prefix (`resume = 64`).
/// When `RestoreCompletion::Ready { resume: 64 }` arrives, `reconcile(64)` fails -> `progress_kv_tier`
/// calls `discard_ready_restore_mark`, releases GPU pages/slot, and re-enqueues the request into
/// `MediaAdmission` where `FakeEncoder` encodes the image and the request finishes cleanly!
#[test]
fn real_scheduler_mark_restore_with_media_requeue_reclaims_mark_and_completes()
-> anyhow::Result<()> {
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let device = Device { library: &library, id: 0 };
    let stream = DeviceStream::new(device)?;
    let head = Allocation::new(device, 4 * TEST_VOCAB * 4, Tag::workspace("test/mark-media-head"))?;
    let dir = exact_byte_tokenizer();
    let tok = cuteafd_loader_io::LoadedTokenizer::from_snapshot(dir.path())?;

    let sim = MarkSimState::new(4, 4, 2);
    let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));

    // Build a 64-token base prompt A_64 (pre-vaulted with its positional mark before `schedule`
    // begins), then a 144-token media prompt C starting with A_64 plus an image span at [64..128]
    // and 16 tail tokens [128..144].
    let prompt_a64 = make_prompt(21, 64);
    let prompt_b = make_prompt(22, 128);
    let prompt_c_text = format!("{prompt_a64}{}", make_prompt(23, 80));
    let c_tokens = tok.encode_ids(&prompt_c_text)?;
    assert_eq!(c_tokens.len(), 144);
    let img_key = ImageKey([0x42; 32]);
    let img_span = MediaSpan {
        start: 64,
        len: 64,
        key: img_key.into(),
    };
    let c_keys = MediaKeys::new(&c_tokens, TEST_VOCAB as u32, &[img_span])?;
    let c_req_media = RequestMedia::new(vec![img_span], 64, 144)?;
    let c_encode_job = EncodeJob::image(img_key, [1, 8, 8], Arc::from(vec![7u8; 64]), 64, 64);

    let a64_tokens = tok.encode_ids(&prompt_a64)?;
    assert_eq!(a64_tokens.len(), 64);
    let a64_tokens_for_build = a64_tokens.clone();
    let sim_pre = Arc::clone(&sim);
    let telemetry_pre = Arc::clone(&telemetry);

    let backend = make_backend(
        &library,
        head.buffer,
        stream.raw,
        4,
        4,
        256,
        256,
        2,
        OpenPageRows::NoBmsPages,
        Arc::clone(&sim),
        Box::new(move |_, family, cache| {
            let mut rt = build_test_mark_runtime(
                Arc::clone(&sim_pre),
                &MarkRuntimeSpec::default(),
                VaultControl::default(),
                Some(Arc::clone(&telemetry_pre)),
            )?;
            // Seed A_64 (1 page + exact positional mark) onto card and immediately vault it!
            let mut p = cache
                .admit_cold(family, 64, 64, |pages| MarkPlacement {
                    len: 0,
                    slot: 0,
                    pages,
                    spans: Vec::new(),
                    verified_tokens: Vec::new(),
                    restored_from_mark: false,
                })?
                .placement;
            {
                let mut mem = sim_pre.kv_mem.lock().unwrap();
                for (pos, &t) in a64_tokens_for_build.iter().enumerate() {
                    let page = p.pages[0];
                    let lat_off = latent_page_offset(page) + pos * LATENT_ROW_BYTES;
                    mem[lat_off..lat_off + LATENT_ROW_BYTES]
                        .copy_from_slice(&expected_latent_row(t, pos));
                    let idx_off = index_page_offset(page) + pos * INDEX_ROW_BYTES;
                    mem[idx_off..idx_off + INDEX_ROW_BYTES]
                        .copy_from_slice(&expected_index_row(t, pos));
                }
            }
            sim_pre.mark_page_dirty(p.pages[0]);
            p.len = 64;
            sim_pre.live_slot_marks.lock().unwrap()[0]
                .copy_from_slice(&expected_mark_bytes(&a64_tokens_for_build));
            assert!(cache.capture(
                family,
                SnapshotKind::Prompt,
                &a64_tokens_for_build,
                &p,
                cuteafd_engine::prefix::After::default(),
            )?);
            cache.release(family, &p.pages)?;
            assert_eq!(
                rt.ensure_free_pages(cache, family, 4, None)?,
                EvictStepResult::Sufficient
            );
            assert_eq!(rt.coordinator().vaulted_snapshots().len(), 1);
            assert_eq!(rt.mark_vault_stats().unwrap().used_slots, 1);
            Ok(Some(rt))
        }),
    );
    let bound_media_spans = Arc::clone(&backend.bound_media_spans);

    let (tx, mut rx) = mpsc::channel(8);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let prefix = make_prefix_args(8, KvTierModeArg::HostDdr5);
    let (req_c, ev_c) = native_request(&prompt_c_text, 2);
    let mut media = MediaAdmission::new(
        EmbeddingCache::new(64 << 10),
        crate::shared::qwen::Encoder::Fixture(
            FakeEncoder::default(),
            Arc::new(AtomicBool::new(true)),
        ),
        4,
    );
    // Enqueue Request C with optimistic `resume = 128` (skipping image span [64..128]). When it
    // matches vaulted A_64 (`resume = 64`), `reconcile(64)` returns `Err(waiter)`, reclaims the
    // vaulted mark, re-queues into `media`, encodes the image via `FakeEncoder`, and completes!
    media
        .enqueue(MediaWaiter::new(
            Prompt {
                job: req_c,
                tokens: c_tokens,
                keys: c_keys,
            },
            c_req_media,
            vec![c_encode_job],
            128,
        )?)
        .map_err(|(_, e)| anyhow::anyhow!("media enqueue failed: {e:?}"))?;
    assert_eq!(media.stats(0, 0).encodes, 0);

    let (req_b, ev_b) = native_request(&prompt_b, 1);
    tx.blocking_send(req_b)?;
    drop(tx);

    let outcome_c = std::thread::scope(|scope| {
        let reader = scope.spawn(move || (collect_request(ev_c), collect_request(ev_b)));
        run_mark_scheduler(
            &backend,
            dir.path(),
            &mut rx,
            &stats,
            2,
            &prefix,
            Some(&mut media),
        )
        .unwrap();
        reader.join().unwrap()
    });

    assert!(
        outcome_c.0.finished && outcome_c.0.error.is_none(),
        "re-queued media request C failed: {:?}",
        outcome_c.0.error
    );
    assert!(
        outcome_c.1.finished && outcome_c.1.error.is_none(),
        "subsequent request B failed: {:?}",
        outcome_c.1.error
    );
    let mstats = media.stats(0, 0);
    assert!(
        mstats.encodes >= 1,
        "reconcile(64) re-queue must have encoded the previously skipped image span (encodes={})",
        mstats.encodes
    );
    assert!(
        bound_media_spans.load(Ordering::SeqCst) >= 1,
        "bind_request must have bound the encoded media span after re-queue"
    );
    let fin = telemetry.lock().unwrap().clone();
    let marks = fin.marks.expect("mark telemetry");
    assert_eq!(marks.used_slots, 0, "media re-queue must reclaim ready restore mark (0 leaks)");
    assert!(marks.releases >= 1);
    assert_eq!(marks.quarantined_slots, 0);
    assert_eq!(fin.quarantined_frames, 0);
    assert!(fin.shutdown_completed);
    Ok(())
}

/// `#52431` `[IMPORTANT] #4` (4/4) + `#53219` `[NIT] #7`: Real scheduler shutdown WITH genuinely
/// parked restores and parked eviction stores in flight:
/// - Subcase A1 (quiescent): triggers real scheduler exit via `elastic_sidecar_stop_signal` WHILE
///   A2 is parked inside `in_flight_restores` (gated fetch), proving `shutdown_kv_tier` actually
///   cancelled A2 (client receives `Worker("scheduler shutting down during KV tier restore")`,
///   NEVER `finished`) and drained cleanly (`pending_cleanup == 0`, `marks.used_slots == 0`,
///   `quarantined_frames == 0`).
/// - Subcase A2 (non-quiescent): triggers real scheduler exit WHILE A2's fetch stays permanently
///   stuck (`hold_fetches == true` throughout shutdown), proving `shutdown_kv_tier` returns `Err`
///   and the scheduler quarantines GPU owners before notifying the client of that same failure.
/// - Subcase B: direct `rt.shutdown(...)` WITH BOTH a completed restore parked in
///   `pending_ready_mark_restores` (`mark_arena_free() == 0`) AND a delayed store parked in
///   `active_eviction.inflight_tx` (`seal_delay_drives = 12 > 8` polls), verifying clean cancel +
///   drain with zero leaked marks, vault slots, or pages.
#[test]
fn real_scheduler_mark_shutdown_with_parked_restores_and_evictions_drains_cleanly()
-> anyhow::Result<()> {
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let device = Device { library: &library, id: 0 };
    let stream = DeviceStream::new(device)?;
    let head = Allocation::new(device, 4 * TEST_VOCAB * 4, Tag::workspace("test/mark-shut-head"))?;
    let dir = exact_byte_tokenizer();

    // Subcase A1 (quiescent) & Subcase A2 (non-quiescent): real scheduler shutdown with A2
    // genuinely parked inside `in_flight_restores`! Scope engine health on this thread so the
    // intentional non-quiescent shutdown error never poisons process-wide health for sibling tests.
    for release_gate_before_shutdown in [true, false] {
        let _health_guard =
            crate::shared::api::scope_engine_health(crate::shared::api::EngineHealth::new());
        let sim = MarkSimState::new(4, 4, 2);
        let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
        let ctrl = VaultControl::default();
        ctrl.hold_fetches.store(true, Ordering::Release);
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_notify = Arc::new(tokio::sync::Notify::new());

        let mut backend = make_backend(
            &library,
            head.buffer,
            stream.raw,
            4,
            4,
            256,
            256,
            2,
            OpenPageRows::NoBmsPages,
            Arc::clone(&sim),
            make_mark_runtime_builder(
                Arc::clone(&sim),
                MarkRuntimeSpec {
                    max_restore_units_per_step: 1,
                    ..MarkRuntimeSpec::default()
                },
                ctrl.clone(),
                Arc::clone(&telemetry),
            ),
        );
        backend.stop_signal = Some((Arc::clone(&stop_flag), Arc::clone(&stop_notify)));
        if release_gate_before_shutdown {
            // After the stop only the shutdown cancels a placement: A2's, right before the tier
            // cancels its restore. Open the gate in the third of that cancel's 8 poll rounds, so
            // it always meets a pending fetch and always drains it. Never open it by time: the
            // whole cancel takes microseconds, the scheduler sees the stop up to a tick later.
            let (ctrl, stop_flag) = (ctrl.clone(), Arc::clone(&stop_flag));
            backend.on_cancel = Some(Rc::new(move || {
                if stop_flag.load(Ordering::Acquire) {
                    ctrl.open_fetches_in_drives.store(3, Ordering::Release);
                }
            }));
        }

        let (tx, mut rx) = mpsc::channel(8);
        let stats = Arc::new(Mutex::new(serde_json::Value::Null));
        let prefix = make_prefix_args(8, KvTierModeArg::HostDdr5);
        let prompt_a = make_prompt(31, 128);
        let prompt_b = make_prompt(32, 128);
        let prompt_c = make_prompt(33, 128);
        let fetch_submits = Arc::clone(&ctrl.fetch_submits);
        let stop_flag_c = Arc::clone(&stop_flag);
        let stop_notify_c = Arc::clone(&stop_notify);
        let telemetry_c = Arc::clone(&telemetry);
        let client_library = &library;

        let (sched_res, a2_outcome) = std::thread::scope(|scope| {
            let client = scope.spawn(move || {
                for p in [&prompt_a, &prompt_b, &prompt_c] {
                    let (req, ev) = native_request(p, 1);
                    tx.blocking_send(req).unwrap();
                    let o = collect_request(ev);
                    assert!(o.finished && o.error.is_none());
                }
                // Submit returning A2 whose fetch stays Pending on DelayedMarkVault.
                let prompt_a2 = format!("{prompt_a}{}", make_prompt(39, 8));
                let (req_a2, ev_a2) = native_request(&prompt_a2, 2);
                tx.blocking_send(req_a2).unwrap();
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                while fetch_submits.load(Ordering::Acquire) == 0 {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "timed out waiting for vaulted restore fetch to park in_flight_restores"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                // Trigger immediate scheduler exit WHILE A2 is genuinely parked in
                // `in_flight_restores`! Keep `tx` alive until after stop fires so channel close
                // cannot drain first. The gate opens within the cancel (`on_cancel` above) or stays
                // closed throughout shutdown -> non-quiescent quarantine!
                let stop = || {
                    stop_flag_c.store(true, Ordering::Release);
                    stop_notify_c.notify_one();
                };
                let out = collect_request_at_error(ev_a2, stop, || {
                    let tier = telemetry_c.lock().unwrap().clone();
                    assert_eq!(
                        (
                            tier.shutdown_completed,
                            tier.pending_cleanup == 0,
                            client_library.is_quarantined_after_failed_drain(),
                        ),
                        (true, release_gate_before_shutdown, !release_gate_before_shutdown),
                        "shutdown must establish drain or quarantine before waking the parked client"
                    );
                });
                drop(tx);
                out
            });

            let res = run_mark_scheduler(&backend, dir.path(), &mut rx, &stats, 2, &prefix, None);
            (res, client.join().unwrap())
        });

        assert!(
            !a2_outcome.finished,
            "release_gate={release_gate_before_shutdown}: parked restore MUST be cancelled by shutdown, not finish normally"
        );
        let Some(NativeFailure::Worker(message)) = a2_outcome.error else {
            panic!("expected parked restore shutdown Worker error, got {:?}", a2_outcome.error);
        };
        let fin = telemetry.lock().unwrap().clone();
        assert!(fin.shutdown_completed);
        let marks = fin.marks.expect("mark telemetry");
        assert_eq!(marks.used_slots, 0, "shutdown must release all host mark slots");
        if release_gate_before_shutdown {
            assert!(sched_res.is_ok(), "quiescent parked-restore shutdown must return Ok: {sched_res:?}");
            assert_eq!(message, "scheduler shutting down during KV tier restore");
            assert_eq!(fin.pending_cleanup, 0);
            assert_eq!(fin.quarantined_frames, 0);
        } else {
            let error = sched_res.expect_err("stuck parked restore must fail shutdown");
            assert!(message.starts_with("kv_tier shutdown non-quiescent"), "{message}");
            assert_eq!(message, format!("{error:#}"));
            assert!(fin.pending_cleanup >= 1);
            // Release gate after verifying quarantine so nothing blocks drop.
            ctrl.hold_fetches.store(false, Ordering::Release);
        }
    }

    // Subcase B: direct `rt.shutdown(...)` with BOTH a completed restore parked in
    // `pending_ready_mark_restores` (`mark_arena_free() == 0`) AND a delayed eviction store
    // parked in `active_eviction.inflight_tx` (`seal_delay_drives = 12 > 8` polls)!
    {
        let sim = MarkSimState::new(6, 1, 2);
        let family = MarkSimFamily::new(6, OpenPageRows::NoBmsPages, Arc::clone(&sim));
        let mut cache: PrefixCache<HostCopyEngine<'_>, ()> = PrefixCache::new(
            family.layout(),
            PrefixConfig {
                entries: 4,
                mark_slots: 1,
                keep_logits: true,
                min_tokens: 1,
            },
            None,
        )?;
        let ctrl = VaultControl::default();
        let mut rt = build_test_mark_runtime(
            Arc::clone(&sim),
            &MarkRuntimeSpec {
                vault_slots: 8,
                mark_vault_slots: 8,
                max_restore_units_per_step: 4,
                max_evict_units_per_step: 1,
                max_poll_rounds_per_step: 8,
            },
            ctrl.clone(),
            None,
        )?;

        // Capture A (1 page) -> vault A synchronously (frees the lone GPU mark slot).
        let tok_a: Vec<u32> = (10..74).collect();
        let mut pa = cache
            .admit_cold(&family, 64, 64, |pages| MarkPlacement {
                len: 64,
                slot: 0,
                pages,
                ..Default::default()
            })?
            .placement;
        pa.verified_tokens = tok_a.clone();
        sim.live_slot_marks.lock().unwrap()[0].copy_from_slice(&expected_mark_bytes(&tok_a));
        assert!(cache.capture(&family, SnapshotKind::Turn, &tok_a, &pa, Default::default())?);
        cache.release(&family, &pa.pages)?;
        assert_eq!(rt.ensure_free_pages(&mut cache, &family, 6, None)?, EvictStepResult::Sufficient);
        assert_eq!(cache.mark_arena_free(), 1);

        // Capture inactive 3-page B holding the lone GPU mark slot, and delay B's store by 12
        // polls (> 8) so B parks `active_eviction.inflight_tx = Some(tx)`!
        let tok_b: Vec<u32> = (200..392).collect();
        let pb = cache
            .admit_cold(&family, 192, 192, |pages| MarkPlacement {
                len: 192,
                slot: 1,
                pages,
                ..Default::default()
            })?
            .placement;
        assert!(cache.capture(&family, SnapshotKind::Turn, &tok_b, &pb, Default::default())?);
        cache.release(&family, &pb.pages)?;
        assert_eq!(cache.mark_arena_free(), 0);
        ctrl.seal_delay_drives.store(12, Ordering::Release);

        // Admit restore for vaulted A -> KV fetch finishes in 1 tick while Step 2 parks B's
        // delayed store (`inflight_tx.is_some()`), keeping A parked in `pending_ready_mark_restores`!
        let mut q = tok_a.clone();
        q.push(999);
        let hit = rt
            .match_vaulted_prefix(&q, &[], true, &family.record_format(), None)
            .unwrap();
        let mut reserve = cuteafd_engine::reserve::KvReserve::new(
            cuteafd_engine::reserve::ReserveConfig::new(PAGE_ROWS, 0, -1, 384).unwrap(),
            PAGE_ROWS,
        );
        let lease = reserve.lease(q.len(), 4, 1, 384).unwrap();
        let BeginRestoreOutcome::Admitted {
            conversation_id,
            card_pages,
            ..
        } = rt.begin_vaulted_restore(
            &mut cache,
            &family,
            &mut reserve,
            &[],
            &lease,
            None,
            false,
            hit.snapshot_id,
            |pages| MarkPlacement {
                len: 0,
                slot: 0,
                pages,
                ..Default::default()
            },
        )?
        else {
            anyhow::bail!("expected Admitted restore");
        };
        let rep = rt.poll_and_step(&mut cache, &family)?;
        assert!(rep.completions.is_empty());
        assert_eq!(rt.pending_ready_mark_restore_count(), 1);
        assert!(
            rt.coordinator()
                .active_eviction()
                .is_some_and(|a| a.inflight_tx.is_some()),
            "B's delayed store (> 8 polls) must be parked on active_eviction.inflight_tx"
        );

        // Shutdown with BOTH parked `pending_ready_mark_restores` AND parked delayed eviction!
        let shut = rt.shutdown(&mut cache, &family, vec![(conversation_id, card_pages)])?;
        assert_eq!(shut.pending_cleanup_remaining, 0);
        assert_eq!(rt.mark_vault_stats().unwrap().used_slots, 0);
        assert_eq!(rt.stats_snapshot().quarantined_frames, 0);
        assert_eq!(cache.pool().free(), 6 - 3, "B stays intact on card while A's restore pages freed");
    }

    Ok(())
}

/// `#53219` `[IMPORTANT] #1, #2, #4` + `[NIT] #6`: Full-bank multi-page conversations (`6 units >
/// max_evict_units_per_step = 4`), mid-prefill prompt checkpoints (`finish_point`), cancelled
/// prefill `park_media`, AND delayed async stores (`12 > 8` polls) interleaved with concurrent
/// active decodes!
///
/// Verifies:
/// - **Exact** `turns_without_mark` field absence (NO `.unwrap_or(0)`!), `captures_turn == expected_turns`.
/// - **Exact** `hit == 385` (turn length, NOT prompt length `>= 384`!).
/// - **Exact** `card_clean_drops`: `1` in Part A (shared `P2@192` checkpoint), `card_clean_drops +
///   prompt_captures_skipped_blocked == expected_turns` (`<= 5` clean drops of shared Prompts in
///   sync Part B; `<= expected_turns` in delayed Part B — zero unvaulted drops of sole-owner
///   turns/prompts!), and `1` in Part C (shared `p_cancel@128` after `q_parked` extends it).
/// - **Exact** `max_eviction_steps_per_tick <= 1` across every part.
/// - Delayed stores (`12 > 8` polls) park on `ActiveEviction { inflight_tx: Some(_) }`, return
///   `InProgress`, resume without restarting from unit 0 (`seal_submits == exact` and zero extra
///   mark copies or redundant drains), AND concurrent active decodes keep stepping between ticks!
/// - Cancelled prefill `park_media` requests capture room and vaults the oldest Prompt snapshot
///   rather than dropping it unvaulted.
#[test]
fn real_scheduler_full_bank_long_conversations_delayed_stores_and_prefill_points_lose_zero_snapshots()
-> anyhow::Result<()> {
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let device = Device { library: &library, id: 0 };
    let stream = DeviceStream::new(device)?;
    let head = Allocation::new(device, 4 * TEST_VOCAB * 4, Tag::workspace("test/mark-fullbank-head"))?;
    let dir = exact_byte_tokenizer();

    // Part A: `finish_point` (mid-prefill prompt checkpoint) vaults an existing sole-owner Prompt
    // snapshot when the 2-entry Prompt bank is full instead of dropping it unvaulted!
    {
        let sim = MarkSimState::new(32, 6, 4);
        let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
        let backend = make_backend(
            &library,
            head.buffer,
            stream.raw,
            32,
            6,
            512,
            192, // 384-tok prompt -> chunk 0 at 192 triggers `finish_point`!
            4,
            OpenPageRows::NoBmsPages,
            Arc::clone(&sim),
            make_mark_runtime_builder(
                Arc::clone(&sim),
                MarkRuntimeSpec {
                    vault_slots: 128,
                    mark_vault_slots: 64,
                    ..MarkRuntimeSpec::default()
                },
                VaultControl::default(),
                Arc::clone(&telemetry),
            ),
        );
        let verified_mark_restores = Arc::clone(&backend.verified_mark_restores);

        let (tx, mut rx) = mpsc::channel(16);
        let stats = Arc::new(Mutex::new(serde_json::Value::Null));
        let mut prefix = make_prefix_args(2, KvTierModeArg::HostDdr5);
        prefix.prefix_point_gap = 192;

        let p0 = make_prompt(61, 128);
        let p1 = make_prompt(62, 128);
        let p2 = make_prompt(63, 384);

        std::thread::scope(|scope| {
            let client = scope.spawn(move || {
                for p in [&p0, &p1, &p2] {
                    let (req, ev) = native_request(p, 1);
                    tx.blocking_send(req).unwrap();
                    let o = collect_request(ev);
                    assert!(o.finished && o.error.is_none());
                }
                let q0 = format!("{p0}{}", make_prompt(69, 8));
                let (req0, ev0) = native_request(&q0, 1);
                tx.blocking_send(req0).unwrap();
                let o0 = collect_request(ev0);
                assert!(o0.finished && o0.error.is_none());
                assert_eq!(
                    o0.prompt_cache_hit_tokens, 128,
                    "P0 must have been vaulted by finish_point instead of dropped unvaulted"
                );
                drop(tx);
            });
            run_mark_scheduler(&backend, dir.path(), &mut rx, &stats, 2, &prefix, None).unwrap();
            client.join().unwrap();
        });

        let fin = telemetry.lock().unwrap().clone();
        // P0 and P1 were BOTH vaulted cleanly; only P2@192 (which shares pages 0..3 with P2@384)
        // is dropped cleanly on card when q0 captures into the 2-entry Prompt bank.
        assert_eq!(fin.accounting.card_clean_drops, 1);
        assert!(fin.accounting.restores_completed >= 1);
        assert!(verified_mark_restores.load(Ordering::SeqCst) >= 1);
        assert_eq!(fin.marks.unwrap().used_slots, 0);
        assert!(fin.shutdown_completed);
    }

    // Part B: 5 long 384-token (6-unit > `max_evict_units_per_step = 4`) conversations on a tiny
    // 2-entry bank, run BOTH with synchronous stores (delay = 0) AND with async delayed stores
    // taking `12 > 8` polls per unit while a concurrent active decoding request steps across ticks!
    for (label, seal_delay_drives) in [("sync_store", 0usize), ("delayed_12_polls_gt_8", 12usize)] {
        let sim = MarkSimState::new(48, 8, 4);
        let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
        let ctrl = VaultControl::default();
        ctrl.seal_delay_drives
            .store(seal_delay_drives, Ordering::Release);
        let mut backend = make_backend(
            &library,
            head.buffer,
            stream.raw,
            48,
            8,
            512,
            512,
            4,
            OpenPageRows::NoBmsPages,
            Arc::clone(&sim),
            make_mark_runtime_builder(
                Arc::clone(&sim),
                MarkRuntimeSpec {
                    vault_slots: 128,
                    mark_vault_slots: 64,
                    max_restore_units_per_step: 4,
                    max_evict_units_per_step: 4, // strictly < 6-unit conversation length!
                    max_poll_rounds_per_step: 8, // strictly < 12-poll delayed store!
                },
                ctrl.clone(),
                Arc::clone(&telemetry),
            ),
        );
        backend.vault_ctrl = Some(ctrl.clone());
        let verified_mark_restores = Arc::clone(&backend.verified_mark_restores);
        let decode_during_seal = Arc::clone(&backend.decode_steps_during_inflight_seal);

        let (tx, mut rx) = mpsc::channel(16);
        let stats = Arc::new(Mutex::new(serde_json::Value::Null));
        let prefix = make_prefix_args(2, KvTierModeArg::HostDdr5);
        let prompts: Vec<String> = (41u8..46u8).map(|tag| make_prompt(tag, 384)).collect();
        let bg_prompt = make_prompt(88, 64);

        let telemetry_client = Arc::clone(&telemetry);

        std::thread::scope(|scope| {
            let client = scope.spawn(move || {
                let mut turn_texts = Vec::new();
                // Launch a long-running concurrent decoding request alongside Conv 3 (after Conv 2
                // has finished) when testing delayed stores so we prove active decodes keep
                // stepping while delayed evictions are parked on `ActiveEviction.inflight_tx`.
                // Launching at `i == 3` (instead of `i == 2`) guarantees that `P0`, `P1`, and `P2`
                // are always retired from the 2-entry Prompt bank before `T0`, `T1`, and `T2` are
                // evicted from the 2-entry Turn bank regardless of client/scheduler scheduling
                // jitter — preventing `T_bg` finishing early from pushing `T2` out as a `#1622`
                // weak suffix anchored to still-resident `P2` (which would later be orphaned when
                // `P2` vaults).
                let mut bg_ev = None;
                for (i, p) in prompts.iter().enumerate() {
                    if seal_delay_drives > 0 && i == 3 {
                        let (req_bg, ev_bg) = native_request(&bg_prompt, 24);
                        tx.blocking_send(req_bg).unwrap();
                        bg_ev = Some(ev_bg);
                    }
                    let (req, ev) = native_request(p, 2);
                    tx.blocking_send(req).unwrap();
                    let o = collect_request(ev);
                    assert!(o.finished && o.error.is_none(), "{label}: conv {i} failed");
                    turn_texts.push(format!("{p}{}", o.generated_text));
                }
                if let Some(ev_bg) = bg_ev {
                    let obg = collect_request(ev_bg);
                    assert!(obg.finished && obg.error.is_none(), "{label}: bg decode failed");
                }
                // Wait deterministically for delayed evictions from the 5 (or 6 with bg) turns to
                // settle into the 2-entry Turn bank so turns 0, 1, and 2 are all vaulted before we
                // query them.
                let expected_vaulted = if seal_delay_drives > 0 { 4 } else { 3 };
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                while telemetry_client.lock().unwrap().vaulted_snapshots < expected_vaulted {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "{label}: timed out waiting for evicted turns to finish vaulting (vaulted={})",
                        telemetry_client.lock().unwrap().vaulted_snapshots
                    );
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                // Evicted 6-unit turns 0, 1, and 2 (each 385 tokens = 384 prompt + 1 committed
                // generated token!) MUST ALL have been captured, vaulted (zero skipped, zero
                // unvaulted drops), and restore at EXACT `hit == 385`!
                for idx in [0usize, 1, 2] {
                    let query = format!("{}{}", turn_texts[idx], make_prompt(90 + idx as u8, 8));
                    let (req, ev) = native_request(&query, 1);
                    tx.blocking_send(req).unwrap();
                    let o = collect_request(ev);
                    assert!(o.finished && o.error.is_none(), "{label}: restore {idx} failed");
                    assert_eq!(
                        o.prompt_cache_hit_tokens, 385,
                        "{label}: 6-unit conversation {idx} turn must restore at exact 385 tokens (not prompt 384!)"
                    );
                }
                drop(tx);
            });
            run_mark_scheduler(&backend, dir.path(), &mut rx, &stats, 4, &prefix, None).unwrap();
            client.join().unwrap();
        });

        let stats_json = stats.lock().unwrap().clone();
        let prefix_cache = stats_json
            .get("prefix_cache")
            .expect("prefix_cache stats object present");
        // Exact field name is `turns_without_mark` (omitted iff empty via skip_serializing_if) —
        // NEVER `.unwrap_or(0)` on a misspelled key!
        assert!(
            prefix_cache.get("turns_without_mark").is_none(),
            "{label}: full-bank 6-unit turns must have ZERO turns_without_mark (got {:?})",
            prefix_cache.get("turns_without_mark")
        );
        let captures_turn = prefix_cache
            .get("captures_turn")
            .and_then(|v| v.as_u64())
            .expect("captures_turn u64 present");
        let expected_turns = if seal_delay_drives > 0 { 6 } else { 5 };
        assert_eq!(
            captures_turn, expected_turns,
            "{label}: every decoding conversation must capture its turn snapshot"
        );
        let fin = telemetry.lock().unwrap().clone();
        // Every decoding conversation captures both a 384-tok Prompt snapshot (unless blocked by
        // an in-flight eviction under the 1-step-per-tick budget, which is explicitly counted in
        // `prompt_captures_skipped_blocked`) and a 385-tok Turn snapshot sharing pages 0..6; when
        // a shared Prompt is evicted from the Prompt bank ahead of its own Turn, it drops cleanly
        // (`card_clean_drops + prompt_captures_skipped_blocked == expected_turns` in sync_store;
        // `card_clean_drops <= expected_turns` in delayed), while ALL sole-owner 385-tok Turns
        // (7 pages each) vault cleanly with zero unvaulted Turn drops!
        if seal_delay_drives == 0 {
            assert_eq!(
                fin.accounting.card_clean_drops + fin.prompt_captures_skipped_blocked,
                expected_turns,
                "{label}: every Conv prompt must be either cleanly dropped as shared or counted in prompt_captures_skipped_blocked (fin={fin:?}, prefix_cache={prefix_cache})"
            );
            assert!(fin.accounting.card_clean_drops <= expected_turns);
        } else {
            assert!(
                fin.accounting.card_clean_drops <= expected_turns,
                "{label}: card_clean_drops ({}) must not exceed shared Prompt count ({expected_turns})",
                fin.accounting.card_clean_drops
            );
        }
        assert!(
            fin.max_eviction_steps_per_tick <= 1,
            "{label}: per-tick eviction step budget must stay <= 1 (got {})",
            fin.max_eviction_steps_per_tick
        );
        assert!(
            fin.accounting.vault_writes_submitted >= 3 * 7,
            "{label}: all three 7-page (385-tok) evicted turns must be vaulted (writes={})",
            fin.accounting.vault_writes_submitted
        );
        assert!(
            fin.accounting.restores_completed >= 3,
            "{label}: all 3 vaulted 6-unit turns must restore (got {})",
            fin.accounting.restores_completed
        );
        assert!(verified_mark_restores.load(Ordering::SeqCst) >= 3);
        let marks = fin.marks.expect("mark telemetry");
        assert_eq!(marks.used_slots, 0);
        // Zero restarts from unit 0: each submitted unit writes 2 component legs (latent + index),
        // so `seal_submits == 2 * vault_writes_submitted`, and every vaulted snapshot captured its
        // mark strictly once (no re-capture per tick)!
        assert_eq!(
            ctrl.seal_submits.load(Ordering::SeqCst) as u64,
            fin.accounting.vault_writes_submitted * 2,
            "{label}: delayed stores must resume parked inflight_tx without resubmitting units"
        );
        if seal_delay_drives > 0 {
            assert!(
                decode_during_seal.load(Ordering::SeqCst) >= 1,
                "{label}: active decodes must continue stepping while a >8-poll delayed store is parked!"
            );
        }
        assert!(fin.shutdown_completed);
    }

    // Part C (`#53219` `[NIT] #6`): Cancelled prefill `park_media` under a full Prompt bank asks
    // `ensure_capture_room(Prompt)` and vaults the oldest Prompt snapshot (even with a 12-poll
    // delayed store!) instead of dropping it unvaulted!
    {
        let sim = MarkSimState::new(32, 6, 4);
        let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
        let ctrl = VaultControl::default();
        ctrl.seal_delay_drives.store(12, Ordering::Release);
        let cancelled_after_chunk0 = Arc::new(AtomicBool::new(false));
        let cancel_handle: Arc<
            Mutex<Option<mpsc::UnboundedReceiver<std::result::Result<InferenceChunk, NativeFailure>>>>,
        > = Arc::new(Mutex::new(None));
        let cancel_handle_cb = Arc::clone(&cancel_handle);
        let cancel_flag_cb = Arc::clone(&cancelled_after_chunk0);

        let mut backend = make_backend(
            &library,
            head.buffer,
            stream.raw,
            32,
            6,
            512,
            128, // 256-tok prompt splits into two 128-tok chunks
            4,
            OpenPageRows::NoBmsPages,
            Arc::clone(&sim),
            make_mark_runtime_builder(
                Arc::clone(&sim),
                MarkRuntimeSpec {
                    vault_slots: 64,
                    mark_vault_slots: 32,
                    ..MarkRuntimeSpec::default()
                },
                ctrl.clone(),
                Arc::clone(&telemetry),
            ),
        );
        // Disconnect the client of the 256-tok prompt right during chunk 0 so `commit_chunk` sets
        // `PrefillFailure::Cancelled` with `done == 128 > resume == 0` and triggers `park_media`!
        backend.on_before_prefill = Some(Arc::new(move |_placement| {
            if let Some(rx) = cancel_handle_cb.lock().unwrap().take() {
                drop(rx);
                cancel_flag_cb.store(true, Ordering::Release);
            }
        }));

        let (tx, mut rx) = mpsc::channel(16);
        let stats = Arc::new(Mutex::new(serde_json::Value::Null));
        let prefix = make_prefix_args(2, KvTierModeArg::HostDdr5);
        let p0 = make_prompt(71, 128);
        let p1 = make_prompt(72, 128);
        let p_cancel = make_prompt(73, 256);
        let cancelled_watch = Arc::clone(&cancelled_after_chunk0);
        let telemetry_watch = Arc::clone(&telemetry);

        std::thread::scope(|scope| {
            let client = scope.spawn(move || {
                // Fill the 2-entry Prompt bank with [P0, P1].
                for p in [&p0, &p1] {
                    let (req, ev) = native_request(p, 1);
                    tx.blocking_send(req).unwrap();
                    let o = collect_request(ev);
                    assert!(o.finished && o.error.is_none());
                }
                // Send 256-tok prompt whose receiver is dropped inside chunk 0 -> `park_media`!
                let (req_c, ev_c) = native_request(&p_cancel, 1);
                *cancel_handle.lock().unwrap() = Some(ev_c);
                tx.blocking_send(req_c).unwrap();

                // Wait until chunk 0 fired cancellation AND `park_media`'s 12-poll delayed store
                // vaulted P0 before sending q0 (avoiding shortest-first reordering ahead of req_c!).
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                while !cancelled_watch.load(Ordering::Acquire)
                    || telemetry_watch.lock().unwrap().vaulted_snapshots == 0
                {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "timed out waiting for cancelled prefill park_media to vault P0"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }

                // Query P0: MUST restore from vault (`hit == 128`), proving `park_media` vaulted
                // P0 (even across a 12-poll delayed store!) instead of dropping P0 unvaulted!
                let q0 = format!("{p0}{}", make_prompt(79, 8));
                let (req0, ev0) = native_request(&q0, 1);
                tx.blocking_send(req0).unwrap();
                let o0 = collect_request(ev0);
                assert!(o0.finished && o0.error.is_none());
                assert_eq!(
                    o0.prompt_cache_hit_tokens, 128,
                    "cancelled prefill park_media must vault P0 instead of dropping it unvaulted"
                );
                assert_eq!(
                    telemetry_watch.lock().unwrap().accounting.card_clean_drops,
                    0,
                    "park_media and q0 must vault P0 and P1 cleanly with zero unvaulted drops"
                );
                // Query the parked cancelled prefill's first 128 tokens -> MUST also hit!
                let q_parked = format!("{}{}", &p_cancel[..128], make_prompt(80, 8));
                let (req_pk, ev_pk) = native_request(&q_parked, 1);
                tx.blocking_send(req_pk).unwrap();
                let opk = collect_request(ev_pk);
                assert!(opk.finished && opk.error.is_none());
                assert_eq!(
                    opk.prompt_cache_hit_tokens, 128,
                    "cancelled prefill must still park its 128-token prefix once deferred capture runs"
                );
                drop(tx);
            });
            run_mark_scheduler(&backend, dir.path(), &mut rx, &stats, 2, &prefix, None).unwrap();
            client.join().unwrap();
        });

        assert!(cancelled_after_chunk0.load(Ordering::Acquire));
        let stats_json = stats.lock().unwrap().clone();
        assert!(
            stats_json["prefix_cache"]["parked"].as_u64().expect("parked count") >= 1,
            "cancelled prefill must increment prefix_cache.parked"
        );
        let fin = telemetry.lock().unwrap().clone();
        // `q_parked` (136 tok) extends `p_cancel@128` on card; capturing `q_parked` into the
        // 2-entry Prompt bank `[p_cancel@128, q0]` cleanly drops the superseded `p_cancel@128`
        // (1 clean drop), while `P0` and `P1` were vaulted cleanly above (0 unvaulted drops).
        assert_eq!(fin.accounting.card_clean_drops, 1);
        assert!(fin.accounting.restores_completed >= 1);
        assert_eq!(fin.marks.unwrap().used_slots, 0);
        assert!(fin.shutdown_completed);
    }

    Ok(())
}

/// `#52431` `[IMPORTANT] #3` + `[NIT]` + `#53219` `[NIT] #8` + `#1583` guard:
/// Exercises the ACTUAL production `HostDdr5`, `Spark`, and `SparkDdr5` factories/sizing helpers
/// (`build_shared_kv_tier_runtime` and `build_spark_kv_tier_runtime_with_host_engines`, which run
/// `build_spark_host_and_mark_vaults` + `verify_startup_allocation_receipts`) instead of repeating
/// factory sizing formulas by hand, verifying proportional mark sizing, zero double-counting on
/// shared `Rc<RefCell<CudaCopyEngine>>`, fail-closed drift detection, AND fail-closed startup
/// rejection if `mark_segments` disagrees with `layout.mark_bytes` (`#1583`).
#[test]
fn startup_allocation_receipts_enforces_plan_equals_runtime_and_fails_closed_on_drift()
-> anyhow::Result<()> {
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let device = Device { library: &library, id: 0 };

    const POOL_PAGES: usize = 8;
    const MARK_SLOTS: usize = 4;
    let kv_alloc = Rc::new(Allocation::new(
        device,
        POOL_PAGES * PAGE_STRIDE + 4096,
        Tag::kv("test/receipts-kv"),
    )?);
    let kv_aligned_base = ((kv_alloc.buffer.ptr as u64) + 4095) & !4095u64;
    let mark_alloc = Rc::new(Allocation::new(
        device,
        MARK_SLOTS * MARK_BYTES,
        Tag::prefix("test/receipts-marks"),
    )?);

    struct RealAllocMarkFamily<'a> {
        kv_base: u64,
        marks: Rc<Allocation<'a>>,
        extra_declared_mark_bytes: usize,
    }
    impl PrefixFamily<()> for RealAllocMarkFamily<'_> {
        type Placement = MarkPlacement;
        fn layout(&self) -> FamilyLayout {
            FamilyLayout {
                open_page: OpenPageRows::NoBmsPages,
                page_rows: PAGE_ROWS,
                pages: POOL_PAGES,
                page_bytes: LATENT_PAGE_BYTES + INDEX_PAGE_BYTES,
                mark_bytes: MARK_BYTES + self.extra_declared_mark_bytes,
                draft_bytes: 0,
                rule: ReuseRule::EXACT,
                mark_store: MarkStore::Arena,
                page_owners: PageOwners::Uniform,
                draft_page_bytes: 0,
            }
        }
        fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
            cuteafd_engine::prefix::FamilyKvTierSpec::supported_with_marks_spark_and_host_ddr5(
                "glm54",
                cuteafd_core::prefix::KvTierPageKind::MlaHybridWithMarks,
                PAGE_ROWS as u16,
                false,
                false,
            )
        }
        fn pages<'p>(&self, p: &'p MarkPlacement) -> &'p [u32] {
            &p.pages
        }
        fn commit_point(&self, p: &MarkPlacement) -> usize {
            p.len
        }
        fn capture(&self, _: MarkSlot, _: &MarkPlacement, _: usize) -> Result<(), BoxError> {
            Ok(())
        }
        fn restore(
            &self,
            _: Option<MarkSlot>,
            _: &mut MarkPlacement,
            _: usize,
        ) -> Result<(), BoxError> {
            Ok(())
        }
        fn copy_rows(&self, _: TailCopy) -> Result<(), BoxError> {
            Ok(())
        }
        fn drain(&self) -> Result<(), BoxError> {
            Ok(())
        }
        fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
            let base = self.kv_base;
            vec![
                DeviceRange {
                    addr: base + latent_page_offset(page) as u64,
                    bytes: LATENT_PAGE_BYTES,
                },
                DeviceRange {
                    addr: base + index_page_offset(page) as u64,
                    bytes: INDEX_PAGE_BYTES,
                },
            ]
        }
        fn mark_segments(&self, slot: MarkSlot) -> Vec<DeviceRange> {
            vec![DeviceRange {
                addr: self.marks.buffer.ptr as u64 + (slot.0 as u64) * (MARK_BYTES as u64),
                bytes: MARK_BYTES,
            }]
        }
    }

    let family = RealAllocMarkFamily {
        kv_base: kv_aligned_base,
        marks: Rc::clone(&mark_alloc),
        extra_declared_mark_bytes: 0,
    };

    // 1. HostDdr5 factory (`build_shared_kv_tier_runtime` runs sizing + startup receipt check
    //    internally!): scales mark slots past 40, and 1-byte drift / quota overrun fail closed!
    {
        let quota = 16u64 << 20;
        let mut args = make_prefix_args(20, KvTierModeArg::HostDdr5);
        args.host_cache_bytes = HostBudget::Bytes(quota);
        let mut host_cfg = cuteafd_hostcache::config::Config::default();
        host_cfg.bytes = quota;
        let host_engine = HostCopyEngine::registered_owned(
            &library,
            vec![Rc::clone(&kv_alloc), Rc::clone(&mark_alloc)],
        )?;
        let host = HostCopyEngine::prepare_for_kv_tier(args.kv_tier, Some((host_cfg.clone(), host_engine)))?;
        let mut cache: PrefixCache<HostCopyEngine<'_>, ()> = PrefixCache::new(
            family.layout(),
            PrefixConfig {
                entries: 20,
                mark_slots: MARK_SLOTS,
                keep_logits: true,
                min_tokens: 64,
            },
            host,
        )?;
        let page_bytes = LATENT_PAGE_BYTES + INDEX_PAGE_BYTES;
        let expected_plan = plan_kv_tier_host_vault(KvTierHostVaultRequest {
            mode: cuteafd_core::prefix::KvTierPlanMode::HostDdr5,
            host_quota_bytes: quota,
            explicit_host_budget: true,
            spark_vault_units: 0,
            native_unit_rows: PAGE_ROWS as u16,
            min_tokens: 64,
            page_bytes: page_bytes as u64,
            mark_bytes: MARK_BYTES as u64,
            cache_max_entries: 20,
        })?;
        let rt = build_shared_kv_tier_runtime_with_plan(&args, &family, &mut cache, Some(expected_plan))?
            .expect("HostDdr5 runtime");
        let mstats = rt.mark_vault_stats().expect("HostDdr5 mark stats");
        assert!(
            mstats.capacity_slots > 40,
            "HostDdr5 16 MiB vault must scale mark capacity past old 40 cap (got {})",
            mstats.capacity_slots
        );
        // Non-tautological plan == runtime check against the shared `cuteafd-core` plan!
        assert_eq!(mstats.budget_bytes, expected_plan.mark_quota_bytes);
        assert_eq!(mstats.capacity_slots, expected_plan.mark_slots());
        let report =
            verify_startup_allocation_receipts_against_plan(&rt, &cache, &[0], &expected_plan)?;
        assert_eq!(report.pinned_chunk_bytes, expected_plan.total_pinned_bytes);
        assert_eq!(report.pinned_chunk_count, expected_plan.total_chunk_count());
        assert!(report.pinned_chunk_count >= 2);
        // Deliberately drifted plan (total_pinned_bytes + 1) must fail closed!
        let mut drifted_plan = expected_plan;
        drifted_plan.total_pinned_bytes += 1;
        assert!(
            verify_startup_allocation_receipts_against_plan(&rt, &cache, &[0], &drifted_plan)
                .is_err(),
            "1-byte pinned receipt drift against plan must fail closed"
        );
        assert!(
            verify_startup_allocation_receipts(
                &rt,
                &cache,
                &[0],
                expected_plan.total_pinned_bytes,
                expected_plan.total_pinned_bytes - 1,
            )
            .is_err(),
            "quota overrun must fail closed"
        );

        // Passing a mismatched planner plan directly to `build_shared_kv_tier_runtime_with_plan`
        // must fail closed BEFORE allocating chunks (non-tautological admission parity!).
        let host_engine_bad = HostCopyEngine::registered_owned(
            &library,
            vec![Rc::clone(&kv_alloc), Rc::clone(&mark_alloc)],
        )?;
        let host_bad = HostCopyEngine::prepare_for_kv_tier(
            args.kv_tier,
            Some((host_cfg.clone(), host_engine_bad)),
        )?;
        let mut cache_bad: PrefixCache<HostCopyEngine<'_>, ()> = PrefixCache::new(
            family.layout(),
            PrefixConfig {
                entries: 20,
                mark_slots: MARK_SLOTS,
                keep_logits: true,
                min_tokens: 64,
            },
            host_bad,
        )?;
        let mut wrong_plan = expected_plan;
        wrong_plan.total_pinned_bytes = expected_plan.total_pinned_bytes.saturating_sub(MARK_BYTES as u64);
        assert!(
            build_shared_kv_tier_runtime_with_plan(&args, &family, &mut cache_bad, Some(wrong_plan))
                .is_err(),
            "admission plan != runtime plan mismatch must fail closed at startup"
        );
    }

    // 1b. `#1583` guard: if `layout.mark_bytes` grows (e.g. drafter rings added to marks) without
    //     `mark_segments` covering them, startup MUST fail closed instead of failing every eviction!
    {
        let bad_family = RealAllocMarkFamily {
            kv_base: kv_aligned_base,
            marks: Rc::clone(&mark_alloc),
            extra_declared_mark_bytes: 256,
        };
        let quota = 16u64 << 20;
        let mut args = make_prefix_args(20, KvTierModeArg::HostDdr5);
        args.host_cache_bytes = HostBudget::Bytes(quota);
        let mut host_cfg = cuteafd_hostcache::config::Config::default();
        host_cfg.bytes = quota;
        let host_engine = HostCopyEngine::registered_owned(
            &library,
            vec![Rc::clone(&kv_alloc), Rc::clone(&mark_alloc)],
        )?;
        let host = HostCopyEngine::prepare_for_kv_tier(args.kv_tier, Some((host_cfg.clone(), host_engine)))?;
        let mut cache: PrefixCache<HostCopyEngine<'_>, ()> = PrefixCache::new(
            bad_family.layout(),
            PrefixConfig {
                entries: 20,
                mark_slots: MARK_SLOTS,
                keep_logits: true,
                min_tokens: 64,
            },
            host,
        )?;
        let err = match build_shared_kv_tier_runtime(&args, &bad_family, &mut cache) {
            Ok(_) => panic!("mismatched mark_segments vs layout.mark_bytes must fail closed at startup"),
            Err(err) => err,
        };
        assert!(
            format!("{err:#}").contains("mark_segments sum"),
            "unexpected error: {err:#}"
        );
    }

    // 2. Spark-only mode (`KV_TIER=spark`) via the ACTUAL shared factory helper
    //    `build_spark_kv_tier_runtime_with_host_engines` (invoking `build_spark_host_and_mark_vaults`
    //    + `verify_startup_allocation_receipts_against_plan` internally!): verifies `auto`,
    //    `explicit_intermediate`, and `explicit_full` sizing and non-tautological plan parity!
    {
        let spark_arena_bytes = 4 * REMOTE_ARENA_THP_BYTES; // 8 MiB per rank
        let auto_host_quota = 64u64 << 20;
        let page_bytes = LATENT_PAGE_BYTES + INDEX_PAGE_BYTES;

        for (label, host_quota, explicit, min_tokens) in [
            ("auto", auto_host_quota, false, 512usize),
            ("explicit_intermediate", 160 * 1024u64, true, 512usize),
            ("explicit_full", auto_host_quota, true, 512usize),
        ] {
            let (mut engine, _mem, _failures) = make_mock_cluster_with_retained(
                2,
                spark_arena_bytes,
                &[(kv_aligned_base, POOL_PAGES * PAGE_STRIDE, 0, true)],
                Vec::new(),
                Vec::new(),
                None,
            )?;
            engine.set_owner_landing_verified_for_test(true);
            for r in 0..2 {
                engine
                    .rank_engine_mut(r)
                    .backend_mut()
                    .set_rdma_port(&format!("test-pr9-spark-receipts-{label}"), 1);
            }
            let mut cache: PrefixCache<HostCopyEngine<'_>, ()> = PrefixCache::new(
                family.layout(),
                PrefixConfig {
                    entries: 20,
                    mark_slots: MARK_SLOTS,
                    keep_logits: true,
                    min_tokens,
                },
                None,
            )?;
            let mark_cuda =
                CudaCopyEngine::registered_owned(&library, vec![Rc::clone(&mark_alloc)])?;
            let (mut rt, report, host_plan, spark_units) =
                super::serve::build_spark_kv_tier_runtime_with_host_engines(
                    KvTierMode::Spark,
                    &library,
                    &family,
                    &cache,
                    engine,
                    None,
                    Some((mark_cuda, host_quota)),
                    explicit,
                    None,
                    "test_1x2",
                    "fp8",
                )?;

            let mstats = rt.mark_vault_stats().expect("Spark mark stats");
            let expected_plan = plan_kv_tier_host_vault(KvTierHostVaultRequest {
                mode: cuteafd_core::prefix::KvTierPlanMode::Spark,
                host_quota_bytes: host_quota,
                explicit_host_budget: explicit,
                spark_vault_units: spark_units,
                native_unit_rows: PAGE_ROWS as u16,
                min_tokens: min_tokens as u64,
                page_bytes: page_bytes as u64,
                mark_bytes: MARK_BYTES as u64,
                cache_max_entries: cache.max_entries() as u64,
            })?;
            assert_eq!(host_plan, expected_plan, "{label}");
            assert_eq!(mstats.budget_bytes, expected_plan.mark_quota_bytes, "{label}");
            assert_eq!(report.pinned_chunk_bytes, expected_plan.total_pinned_bytes, "{label}");
            assert_eq!(report.pinned_chunk_count, expected_plan.total_chunk_count(), "{label}");
            let auto_budget = size_spark_mark_budget(
                auto_host_quota,
                spark_units,
                PAGE_ROWS as u16,
                min_tokens,
                page_bytes,
                MARK_BYTES,
                cache.max_entries(),
                false,
            )?;
            match label {
                "auto" => assert!(
                    mstats.budget_bytes < auto_host_quota / 16,
                    "KV_TIER=spark auto must NOT pin full 64 MiB HOST_CACHE_BYTES for marks (got {} B)",
                    mstats.budget_bytes
                ),
                "explicit_intermediate" => {
                    assert_eq!(mstats.budget_bytes, host_quota);
                    assert!(mstats.budget_bytes > auto_budget);
                }
                "explicit_full" => {
                    assert!(mstats.budget_bytes > auto_budget);
                    assert!(mstats.budget_bytes < auto_host_quota);
                }
                _ => unreachable!(),
            }
            let mut bad_plan = expected_plan;
            bad_plan.total_pinned_bytes += 1;
            assert!(
                verify_startup_allocation_receipts_against_plan(&rt, &cache, &[0], &bad_plan)
                    .is_err(),
                "Spark mark receipt drift must fail closed ({label})"
            );
            let _ = rt.shutdown(&mut cache, &family, Vec::new())?;

            // Also verify passing a mismatched admission plan fails closed BEFORE allocation!
            if label == "auto" {
                let (mut engine2, _mem2, _failures2) = make_mock_cluster_with_retained(
                    2,
                    spark_arena_bytes,
                    &[(kv_aligned_base, POOL_PAGES * PAGE_STRIDE, 0, true)],
                    Vec::new(),
                    Vec::new(),
                    None,
                )?;
                engine2.set_owner_landing_verified_for_test(true);
                for r in 0..2 {
                    engine2
                        .rank_engine_mut(r)
                        .backend_mut()
                        .set_rdma_port("test-pr9-spark-receipts-mismatch", 1);
                }
                let mark_cuda2 =
                    CudaCopyEngine::registered_owned(&library, vec![Rc::clone(&mark_alloc)])?;
                assert!(
                    super::serve::build_spark_kv_tier_runtime_with_host_engines(
                        KvTierMode::Spark,
                        &library,
                        &family,
                        &cache,
                        engine2,
                        None,
                        Some((mark_cuda2, host_quota)),
                        explicit,
                        Some(bad_plan),
                        "test_1x2",
                        "fp8",
                    )
                    .is_err(),
                    "Spark mismatched planned_host_vault must fail closed at startup"
                );
            }
        }
    }

    // 3. SparkDdr5 mode via the ACTUAL shared factory helper: scales marks past 40 AND counts the
    //    shared `Rc<RefCell<CudaCopyEngine>>` chunks ONCE with exact plan == runtime parity!
    {
        let spark_arena_bytes = 4 * REMOTE_ARENA_THP_BYTES;
        let fb_quota = 16u64 << 20;
        let (mut engine, _mem, _failures) = make_mock_cluster_with_retained(
            2,
            spark_arena_bytes,
            &[(kv_aligned_base, POOL_PAGES * PAGE_STRIDE, 0, true)],
            Vec::new(),
            Vec::new(),
            None,
        )?;
        engine.set_owner_landing_verified_for_test(true);
        for r in 0..2 {
            engine
                .rank_engine_mut(r)
                .backend_mut()
                .set_rdma_port("test-pr9-spark-ddr5-receipts", 1);
        }
        let mut cache: PrefixCache<HostCopyEngine<'_>, ()> = PrefixCache::new(
            family.layout(),
            PrefixConfig {
                entries: 20,
                mark_slots: MARK_SLOTS,
                keep_logits: true,
                min_tokens: 64,
            },
            None,
        )?;
        let fb_cuda = CudaCopyEngine::registered_owned(
            &library,
            vec![Rc::clone(&kv_alloc), Rc::clone(&mark_alloc)],
        )?;
        let (mut rt, report, host_plan, _spark_units) =
            super::serve::build_spark_kv_tier_runtime_with_host_engines(
                KvTierMode::SparkDdr5,
                &library,
                &family,
                &cache,
                engine,
                Some((fb_cuda, fb_quota)),
                None,
                true,
                None,
                "test_1x2",
                "fp8",
            )?;

        let mstats = rt.mark_vault_stats().expect("SparkDdr5 mark stats");
        assert!(
            mstats.capacity_slots > 40,
            "SparkDdr5 must scale mark capacity past old 40 cap (got {})",
            mstats.capacity_slots
        );
        assert_eq!(report.pinned_chunk_bytes, host_plan.total_pinned_bytes);
        assert_eq!(report.pinned_chunk_count, host_plan.total_chunk_count());
        assert!(report.pinned_chunk_bytes <= fb_quota);
        assert!(report.pinned_chunk_bytes > mstats.budget_bytes);
        let mut bad_plan = host_plan;
        bad_plan.total_pinned_bytes += 1;
        assert!(
            verify_startup_allocation_receipts_against_plan(&rt, &cache, &[0], &bad_plan)
                .is_err(),
            "SparkDdr5 receipt drift must fail closed"
        );
        let _ = rt.shutdown(&mut cache, &family, Vec::new())?;
    }

    Ok(())
}

/// Shared scheduler runner with loop-abort disabled for long deterministic replies (fixture repeats
/// every 26 tokens). Used by Claude's `#53410` regression probes below.
fn run_mark_scheduler_no_loop_abort<'a>(
    backend: &MarkSchedulerBackend<'a>,
    dir: &Path,
    rx: &mut mpsc::Receiver<NativeRequest>,
    stats: &Mutex<serde_json::Value>,
    sequences: usize,
    prefix: &PrefixArgs,
) -> anyhow::Result<()> {
    let mut media = MediaAdmission::new(EmbeddingCache::new(0), crate::shared::qwen::Encoder::Off, 4);
    let off = LoopAbortConfig {
        run: 0,
        copies: 8,
        fast_span: 0,
        fast_copies: 8,
    };
    schedule(
        backend,
        dir,
        rx,
        stats,
        sequences,
        Drafts::None,
        Default::default(),
        Vec::new(),
        DecodeShareArgs { decode_share: 0.2 },
        prefix,
        off,
        SelectPlacement::Host,
        &mut media,
        None,
        None,
        || Ok(()),
    )
}

/// Claude `#53410` `[BLOCKER] #1` repro: two requests share a tight 40-page pool while the full
/// Turn bank's oldest snapshot is stored slowly. The request that finishes first (and parks in
/// `deferred_captures`) MUST NOT cause `KvReserve::round` to deadlock-break the other request
/// early with `finish_reason=length`; under genuine page pressure the oldest deferred capture is
/// dropped instead so the live request finishes every requested token with `deadlock_breaks == 0`.
fn run_deferred_turn_two_requests(
    seal_delay: usize,
) -> anyhow::Result<(usize, usize, serde_json::Value, KvTierServingStats)> {
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let device = Device {
        library: &library,
        id: 0,
    };
    let stream = DeviceStream::new(device)?;
    let head = Allocation::new(
        device,
        4 * TEST_VOCAB * 4,
        Tag::workspace("test/probe-deferred-head"),
    )?;
    let dir = exact_byte_tokenizer();
    let (pages, marks) = (40, 8);
    let sim = MarkSimState::new(pages, marks, 2);
    let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
    let ctrl = VaultControl::default();
    ctrl.seal_delay_drives.store(seal_delay, Ordering::Release);
    let backend = make_backend(
        &library,
        head.buffer,
        stream.raw,
        pages,
        marks,
        2048,
        512,
        2,
        OpenPageRows::NoBmsPages,
        Arc::clone(&sim),
        make_mark_runtime_builder(
            Arc::clone(&sim),
            MarkRuntimeSpec {
                vault_slots: 128,
                mark_vault_slots: 64,
                ..MarkRuntimeSpec::default()
            },
            ctrl.clone(),
            Arc::clone(&telemetry),
        ),
    );
    let (tx, mut rx) = mpsc::channel(16);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let mut prefix = make_prefix_args(1, KvTierModeArg::HostDdr5);
    prefix.reserve.kv_decode_reserve_chunk = 64;
    let mut out = (0, 0);
    std::thread::scope(|scope| {
        let client = scope.spawn(move || {
            let (x, ev) = native_request(&make_prompt(41, 64), 2);
            tx.blocking_send(x).unwrap();
            assert!(collect_request(ev).finished);
            let (a, ev_a) = native_request(&make_prompt(43, 128), 640);
            let (b, ev_b) = native_request(&make_prompt(45, 128), 1760);
            tx.blocking_send(a).unwrap();
            tx.blocking_send(b).unwrap();
            let (a, b) = (collect_request(ev_a), collect_request(ev_b));
            assert!(a.finished && a.error.is_none() && b.finished && b.error.is_none());
            drop(tx);
            (a.generated_text.len(), b.generated_text.len())
        });
        run_mark_scheduler_no_loop_abort(&backend, dir.path(), &mut rx, &stats, 2, &prefix)
            .unwrap();
        out = client.join().unwrap();
    });
    let json = stats.lock().unwrap().clone();
    let fin = telemetry.lock().unwrap().clone();
    Ok((out.0, out.1, json, fin))
}

#[test]
fn real_scheduler_deferred_turn_does_not_truncate_other_reply_fast_store() -> anyhow::Result<()> {
    let (a, b, json, fin) = run_deferred_turn_two_requests(0)?;
    assert_eq!((a, b), (640, 1760));
    assert_eq!(json["kv_reserve"]["deadlock_breaks"].as_u64(), Some(0));
    assert!(fin.max_eviction_steps_per_tick <= 1);
    assert!(fin.shutdown_completed);
    Ok(())
}

#[test]
fn real_scheduler_deferred_turn_does_not_truncate_other_reply_slow_store() -> anyhow::Result<()> {
    // Claude `#53988` `[NIT] 3` / OCR `#5593` #2: while a slow async store is actively freeing
    // pages (`defer_card_eviction == true`), the scheduler MUST NOT needlessly drop the deferred
    // Turn capture — it waits for the active store to complete AND still never truncates sibling
    // request B (`deadlock_breaks == 0`, full 1760 tokens)!
    let (a, b, json, fin) = run_deferred_turn_two_requests(200)?;
    assert_eq!(
        (a, b),
        (640, 1760),
        "slow store on deferred Turn capture must never truncate sibling request B"
    );
    assert_eq!(
        json["kv_reserve"]["deadlock_breaks"].as_u64(),
        Some(0),
        "deadlock_breaks must remain 0"
    );
    assert_eq!(
        fin.deferred_captures_dropped_pressure, 0,
        "must not drop deferred capture while an async store is actively freeing pages (got {})",
        fin.deferred_captures_dropped_pressure
    );
    assert!(
        fin.max_eviction_steps_per_tick <= 1,
        "per-tick eviction step budget must stay <= 1 (got {})",
        fin.max_eviction_steps_per_tick
    );
    assert!(fin.shutdown_completed);
    Ok(())
}

/// Claude `#53410` `[IMPORTANT] #2` repro: page pressure from a growing request while an inactive
/// 7-page conversation is mid-eviction MUST NOT drop that conversation from the card unvaulted —
/// it must finish vaulting and come back with all 385/385 tokens intact!
fn run_growth_keeps_conversation_being_stored(seal_delay: usize) -> anyhow::Result<()> {
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let device = Device {
        library: &library,
        id: 0,
    };
    let stream = DeviceStream::new(device)?;
    let head = Allocation::new(
        device,
        4 * TEST_VOCAB * 4,
        Tag::workspace("test/probe-growth-head"),
    )?;
    let dir = exact_byte_tokenizer();
    let (pages, marks) = (24, 16);
    let sim = MarkSimState::new(pages, marks, 2);
    let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
    let ctrl = VaultControl::default();
    ctrl.seal_delay_drives.store(seal_delay, Ordering::Release);
    let backend = make_backend(
        &library,
        head.buffer,
        stream.raw,
        pages,
        marks,
        2048,
        512,
        2,
        OpenPageRows::NoBmsPages,
        Arc::clone(&sim),
        make_mark_runtime_builder(
            Arc::clone(&sim),
            MarkRuntimeSpec {
                vault_slots: 128,
                mark_vault_slots: 64,
                ..MarkRuntimeSpec::default()
            },
            ctrl.clone(),
            Arc::clone(&telemetry),
        ),
    );
    let (tx, mut rx) = mpsc::channel(16);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let mut prefix = make_prefix_args(8, KvTierModeArg::HostDdr5);
    prefix.reserve.kv_decode_reserve_chunk = 64;
    let mut hit = 0;
    std::thread::scope(|scope| {
        let client = scope.spawn(move || {
            let p = make_prompt(41, 384);
            let (x, ev) = native_request(&p, 2);
            tx.blocking_send(x).unwrap();
            let x = collect_request(ev);
            assert!(x.finished);
            let (a, ev) = native_request(&make_prompt(43, 128), 1150);
            tx.blocking_send(a).unwrap();
            assert!(collect_request(ev).finished);
            let (q, ev) =
                native_request(&format!("{p}{}{}", x.generated_text, make_prompt(90, 8)), 1);
            tx.blocking_send(q).unwrap();
            let q = collect_request(ev);
            assert!(q.finished && q.error.is_none());
            drop(tx);
            q.prompt_cache_hit_tokens
        });
        run_mark_scheduler_no_loop_abort(&backend, dir.path(), &mut rx, &stats, 2, &prefix)
            .unwrap();
        hit = client.join().unwrap();
    });
    let json = stats.lock().unwrap().clone();
    let fin = telemetry.lock().unwrap().clone();
    assert_eq!(
        hit, 385,
        "delay={seal_delay}: 7-page conversation being stored under growth pressure must restore all 385/385 tokens"
    );
    assert_eq!(json["kv_reserve"]["deadlock_breaks"].as_u64(), Some(0));
    assert!(fin.max_eviction_steps_per_tick <= 1);
    assert!(fin.shutdown_completed);
    Ok(())
}

#[test]
fn real_scheduler_growth_keeps_conversation_being_stored_fast_store() -> anyhow::Result<()> {
    run_growth_keeps_conversation_being_stored(0)
}

#[test]
fn real_scheduler_growth_keeps_conversation_being_stored_12_polls() -> anyhow::Result<()> {
    run_growth_keeps_conversation_being_stored(12)
}

/// `#53410` `[IMPORTANT] #4`, `[NIT] #6`, `[NIT] #7`:
/// 1. Non-head-of-line `deferred_capture_waiters`: when request A finishes and parks in
///    `deferred_captures` behind a held store (`hold_seals = true`), a matching follow-up A2
///    queued FIRST parks without blocking an unrelated prompt C queued SECOND — C completes while
///    `hold_seals` is STILL `true`, and once `hold_seals` releases, A2 wakes and hits A's exact
///    Turn frontier!
/// 2. Blocked Prompt capture on a continuing decode request (`capture_reach == 0`) is explicitly
///    counted (`prefix_cache.capture_skips >= 1`, `kv_tier.prompt_captures_skipped_blocked >= 1`)
///    and logged instead of being silently dropped; AND a blocked mid-prefill checkpoint
///    (`pending_points`) retries cleanly between chunks once eviction drains.
/// 3. Across bursts of concurrent completions, checkpoints, and admissions, `max_eviction_steps_per_tick`
///    remains strictly `<= 1`!
#[test]
fn real_scheduler_non_blocking_deferred_followup_continuing_prompt_tracking_and_one_step_budget()
-> anyhow::Result<()> {
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let device = Device {
        library: &library,
        id: 0,
    };
    let stream = DeviceStream::new(device)?;
    let head = Allocation::new(
        device,
        4 * TEST_VOCAB * 4,
        Tag::workspace("test/non-hol-head"),
    )?;
    let dir = exact_byte_tokenizer();

    // Part 1: Non-head-of-line unrelated admission during deferred-capture follow-up wait (#7)
    //         + continuing-request blocked prompt capture accounting (#4) + 1-step-per-tick (#6)!
    {
        let sim = MarkSimState::new(32, 8, 4);
        let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
        let ctrl = VaultControl::default();
        let backend = make_backend(
            &library,
            head.buffer,
            stream.raw,
            32,
            8,
            512,
            512,
            4,
            OpenPageRows::NoBmsPages,
            Arc::clone(&sim),
            make_mark_runtime_builder(
                Arc::clone(&sim),
                MarkRuntimeSpec {
                    vault_slots: 64,
                    mark_vault_slots: 32,
                    max_evict_units_per_step: 4,
                    max_poll_rounds_per_step: 4,
                    ..MarkRuntimeSpec::default()
                },
                ctrl.clone(),
                Arc::clone(&telemetry),
            ),
        );
        let (tx, mut rx) = mpsc::channel(16);
        let stats = Arc::new(Mutex::new(serde_json::Value::Null));
        let prefix = make_prefix_args(1, KvTierModeArg::HostDdr5); // 1-entry Prompt & Turn banks!
        let ctrl_client = ctrl.clone();

        std::thread::scope(|scope| {
            let client = scope.spawn(move || {
                // Step 1: Fill the 1-entry Turn bank (and 1-entry Prompt bank) with X (128 tok, 2 out).
                let px = make_prompt(10, 128);
                let (rx_req, ev_x) = native_request(&px, 2);
                tx.blocking_send(rx_req).unwrap();
                let ox = collect_request(ev_x);
                assert!(ox.finished && ox.error.is_none());

                // Step 2: Freeze vault stores (`hold_seals = true`), then run A (128 tok, 2 out).
                // - A's Prompt bank is full with X_p (shared with X_t -> clean drop on proactive
                //   headroom), freeing Prompt bank for A_p; THEN when A finishes its Turn, Turn
                //   bank is full with sole-owner X_t, so X_t starts vaulting under `hold_seals`,
                //   staying `InProgress` -> A's Turn capture parks in `deferred_captures`!
                ctrl_client.hold_seals.store(true, Ordering::Release);
                let pa = make_prompt(20, 128);
                let (ra, ev_a) = native_request(&pa, 2);
                tx.blocking_send(ra).unwrap();
                let oa = collect_request(ev_a);
                assert!(oa.finished && oa.error.is_none());

                // Wait deterministically until X_t's seal is in flight (confirming A is parked in
                // `deferred_captures` behind X_t's held store!).
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                while ctrl_client.in_flight_seals.load(Ordering::Acquire) == 0 {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "expected X_t's store to be in flight while hold_seals=true"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }

                // Step 3: Queue A's follow-up A2 FIRST (matches parked A in `deferred_captures` ->
                // parks in `deferred_capture_waiters`), THEN queue unrelated prompt S (`max_tokens = 1`
                // -> replaces pinned A_p in the 1-entry Prompt bank with sole-owner S_p!) AND
                // continuing decode request C (`max_tokens = 3` -> Prompt bank now holds vaultable
                // sole-owner S_p while `X_t` is still frozen in `active_eviction`, so C's Prompt
                // capture MUST defer/expire and be explicitly counted in `capture_skips` +
                // `prompt_captures_skipped_blocked` without dropping S_p unvaulted!).
                let a2_prompt = format!("{pa}{}{}", oa.generated_text, make_prompt(21, 8));
                let (ra2, ev_a2) = native_request(&a2_prompt, 1);
                let ps = make_prompt(29, 128);
                let (rs, ev_s) = native_request(&ps, 1);
                let pc = make_prompt(30, 128);
                let (rc, ev_c) = native_request(&pc, 3);
                tx.blocking_send(ra2).unwrap();
                tx.blocking_send(rs).unwrap();
                let os = collect_request(ev_s);
                assert!(
                    os.finished && os.error.is_none(),
                    "unrelated prompt S must admit and finish while A2 waits on deferred capture"
                );
                tx.blocking_send(rc).unwrap();

                // C MUST also finish while `hold_seals` is STILL `true` (proving zero head-of-line
                // blocking behind A2!), AND C's blocked Prompt capture on a continuing decode
                // request must be counted instead of silently dropped!
                let oc = collect_request(ev_c);
                assert!(
                    oc.finished && oc.error.is_none(),
                    "unrelated prompt C must admit and finish while A2 waits on deferred capture"
                );
                assert!(
                    ctrl_client.hold_seals.load(Ordering::Acquire),
                    "S and C must complete BEFORE hold_seals is released"
                );

                // Step 4: Release `hold_seals` -> X_t finishes vaulting, A's deferred Turn
                // publishes, A2 wakes up and gets an EXACT prefix hit on A (129 tokens)!
                ctrl_client.hold_seals.store(false, Ordering::Release);
                let oa2 = collect_request(ev_a2);
                assert!(oa2.finished && oa2.error.is_none());
                assert_eq!(
                    oa2.prompt_cache_hit_tokens, 129,
                    "follow-up A2 must wake after A's deferred Turn publishes and hit exact 129 tokens"
                );
                drop(tx);
            });
            run_mark_scheduler(&backend, dir.path(), &mut rx, &stats, 4, &prefix, None).unwrap();
            client.join().unwrap();
        });

        let stats_json = stats.lock().unwrap().clone();
        let fin = telemetry.lock().unwrap().clone();
        assert!(
            fin.prompt_captures_skipped_blocked >= 1,
            "blocked Prompt capture on continuing decode C must be counted (got {})",
            fin.prompt_captures_skipped_blocked
        );
        assert!(
            stats_json["prefix_cache"]["capture_skips"].as_u64().unwrap_or(0) >= 1,
            "prefix_cache.capture_skips must reflect the blocked continuing Prompt capture"
        );
        assert!(
            fin.max_eviction_steps_per_tick <= 1,
            "scheduler must execute at most 1 bounded eviction step per tick (got {})",
            fin.max_eviction_steps_per_tick
        );
        assert!(fin.shutdown_completed);
    }

    // Part 2: Mid-prefill checkpoint (`finish_point`) deferred into `pending_points` retries
    //         between prefill chunks once bounded eviction drains, and bursts of concurrent
    //         finishing requests still uphold `max_eviction_steps_per_tick <= 1`!
    {
        let sim = MarkSimState::new(48, 8, 4);
        let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
        let ctrl = VaultControl::default();
        ctrl.seal_delay_drives.store(6, Ordering::Release);
        let backend = make_backend(
            &library,
            head.buffer,
            stream.raw,
            48,
            8,
            512,
            192, // 2-chunk prefill at 192 -> triggers `finish_point`!
            4,
            OpenPageRows::NoBmsPages,
            Arc::clone(&sim),
            make_mark_runtime_builder(
                Arc::clone(&sim),
                MarkRuntimeSpec {
                    vault_slots: 128,
                    mark_vault_slots: 64,
                    max_evict_units_per_step: 2,
                    max_poll_rounds_per_step: 2,
                    ..MarkRuntimeSpec::default()
                },
                ctrl.clone(),
                Arc::clone(&telemetry),
            ),
        );
        let (tx, mut rx) = mpsc::channel(16);
        let stats = Arc::new(Mutex::new(serde_json::Value::Null));
        let mut prefix = make_prefix_args(1, KvTierModeArg::HostDdr5);
        prefix.prefix_point_gap = 192;

        std::thread::scope(|scope| {
            let client = scope.spawn(move || {
                // Burst 4 concurrent requests so multiple finish/checkpoint events collide on the
                // 1-entry banks under delayed multi-step stores!
                let mut handles = Vec::new();
                for tag in [71u8, 72, 73, 74] {
                    let p = make_prompt(tag, 384);
                    let (req, ev) = native_request(&p, 3);
                    tx.blocking_send(req).unwrap();
                    handles.push(ev);
                }
                for ev in handles {
                    let o = collect_request(ev);
                    assert!(o.finished && o.error.is_none());
                }
                drop(tx);
            });
            run_mark_scheduler(&backend, dir.path(), &mut rx, &stats, 4, &prefix, None).unwrap();
            client.join().unwrap();
        });

        let fin = telemetry.lock().unwrap().clone();
        assert!(
            fin.max_eviction_steps_per_tick <= 1,
            "burst of concurrent checkpoints & finishes must never exceed 1 eviction step per tick (got {})",
            fin.max_eviction_steps_per_tick
        );
        assert!(fin.accounting.vault_writes_submitted > 0);
        assert!(fin.shutdown_completed);
    }

    Ok(())
}

/// Claude `#53988` `[NIT] 6`: when vault stores keep failing while the vault remains `Active`,
/// the bounded retry limit (`MAX_EVICT_STORE_FAILURES`) cleanly drops blocked inactive card
/// snapshots instead of leaving waiting requests stuck forever, with zero short replies and zero
/// leaked pages/marks.
#[test]
fn real_scheduler_persistent_store_failures_fall_back_and_complete() -> anyhow::Result<()> {
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let device = Device {
        library: &library,
        id: 0,
    };
    let stream = DeviceStream::new(device)?;
    let head = Allocation::new(
        device,
        4 * TEST_VOCAB * 4,
        Tag::workspace("test/persistent-store-fail-head"),
    )?;
    let dir = exact_byte_tokenizer();
    let (pages, marks) = (16, 4);
    let sim = MarkSimState::new(pages, marks, 2);
    let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
    let ctrl = VaultControl::default();
    ctrl.fail_seals.store(true, Ordering::Release);
    let backend = make_backend(
        &library,
        head.buffer,
        stream.raw,
        pages,
        marks,
        1024,
        256,
        2,
        OpenPageRows::NoBmsPages,
        Arc::clone(&sim),
        make_mark_runtime_builder(
            Arc::clone(&sim),
            MarkRuntimeSpec {
                vault_slots: 64,
                mark_vault_slots: 32,
                ..MarkRuntimeSpec::default()
            },
            ctrl.clone(),
            Arc::clone(&telemetry),
        ),
    );
    let (tx, mut rx) = mpsc::channel(16);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let mut prefix = make_prefix_args(1, KvTierModeArg::HostDdr5);
    prefix.reserve.kv_decode_reserve_chunk = 64;

    std::thread::scope(|scope| {
        let client = scope.spawn(move || {
            for tag in [61u8, 62, 63, 64] {
                let (req, ev) = native_request(&make_prompt(tag, 384), 8);
                tx.blocking_send(req).unwrap();
                let out = collect_request(ev);
                assert!(
                    out.finished && out.error.is_none(),
                    "request tag={tag} must complete even under persistent store failures: {out:?}"
                );
                assert_eq!(out.generated_text.len(), 8);
            }
            drop(tx);
        });
        run_mark_scheduler_no_loop_abort(&backend, dir.path(), &mut rx, &stats, 2, &prefix)
            .unwrap();
        client.join().unwrap();
    });

    let fin = telemetry.lock().unwrap().clone();
    assert!(fin.primary_active, "vault stayed Active throughout persistent store rejections");
    assert!(
        ctrl.seal_submits.load(Ordering::Acquire) > 0,
        "eviction must have attempted vault stores before falling back"
    );
    assert!(
        fin.accounting.card_clean_drops > 0,
        "persistent store failures must fall back to clean card drops"
    );
    assert!(fin.shutdown_completed);
    Ok(())
}

/// Claude `#53988` `[NIT] 4` / OCR `#5593` #3: flooding more matching follow-up prompts than
/// `admit_cap` while a deferred capture is parked MUST backpressure via `admit_cap` (bounding
/// `deferred_capture_waiters`) and wake/complete every queued request cleanly once the deferred
/// capture finishes.
#[test]
fn real_scheduler_deferred_capture_waiters_backpressure_and_complete() -> anyhow::Result<()> {
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let device = Device {
        library: &library,
        id: 0,
    };
    let stream = DeviceStream::new(device)?;
    let head = Allocation::new(
        device,
        4 * TEST_VOCAB * 4,
        Tag::workspace("test/waiter-cap-head"),
    )?;
    let dir = exact_byte_tokenizer();
    let (pages, marks) = (32, 8);
    let sim = MarkSimState::new(pages, marks, 2);
    let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
    let ctrl = VaultControl::default();
    let ctrl_client = ctrl.clone();
    let backend = make_backend(
        &library,
        head.buffer,
        stream.raw,
        pages,
        marks,
        1024,
        256,
        2,
        OpenPageRows::NoBmsPages,
        Arc::clone(&sim),
        make_mark_runtime_builder(
            Arc::clone(&sim),
            MarkRuntimeSpec {
                vault_slots: 64,
                mark_vault_slots: 32,
                ..MarkRuntimeSpec::default()
            },
            ctrl,
            Arc::clone(&telemetry),
        ),
    );
    let (tx, mut rx) = mpsc::channel(16);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let prefix = make_prefix_args(1, KvTierModeArg::HostDdr5);

    std::thread::scope(|scope| {
        let client = scope.spawn(move || {
            // Seed sole-owner X in Turn bank.
            let (rx1, ev_x) = native_request(&make_prompt(80, 128), 2);
            tx.blocking_send(rx1).unwrap();
            assert!(collect_request(ev_x).finished);
            let (ry, ev_y) = native_request(&make_prompt(81, 128), 1);
            tx.blocking_send(ry).unwrap();
            assert!(collect_request(ev_y).finished);

            // Freeze stores and finish A so A parks in `deferred_captures` behind X's held store.
            ctrl_client.hold_seals.store(true, Ordering::Release);
            let pa = make_prompt(82, 128);
            let (ra, ev_a) = native_request(&pa, 2);
            tx.blocking_send(ra).unwrap();
            let oa = collect_request(ev_a);
            assert!(oa.finished && oa.error.is_none());

            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while ctrl_client.in_flight_seals.load(Ordering::Acquire) == 0 {
                assert!(std::time::Instant::now() < deadline);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }

            // Send 6 follow-up prompts extending A while `max_sequences = 2`: `deferred_capture_waiters`
            // is bounded to `admit_cap - deferred_captures.len() = 1`, leaving the remaining 5 in
            // the bounded input channel until A publishes!
            let mut waiters = Vec::new();
            for i in 0..6u8 {
                let prompt = format!("{pa}{}{}", oa.generated_text, make_prompt(90 + i, 8));
                let (req, ev) = native_request(&prompt, 1);
                tx.blocking_send(req).unwrap();
                waiters.push(ev);
            }
            // Give the scheduler a moment to drain up to `admit_cap`, then release `hold_seals`.
            std::thread::sleep(std::time::Duration::from_millis(15));
            ctrl_client.hold_seals.store(false, Ordering::Release);

            for (i, ev) in waiters.into_iter().enumerate() {
                let out = collect_request(ev);
                assert!(out.finished && out.error.is_none(), "waiter {i} failed: {out:?}");
                assert_eq!(out.prompt_cache_hit_tokens, 129, "waiter {i} must hit published Turn A");
            }
            drop(tx);
        });
        run_mark_scheduler(&backend, dir.path(), &mut rx, &stats, 2, &prefix, None).unwrap();
        client.join().unwrap();
    });

    assert!(telemetry.lock().unwrap().shutdown_completed);
    Ok(())
}

/// Claude `#5651` `[IMPORTANT]` (`scheduler.rs:3287`): reproduces the exact 4-step hang sequence
/// when `|| !deferred_capture_waiters.is_empty()` was included in `busy`:
/// 1. Waiter `W` waits in `deferred_capture_waiters` for deferred capture `C`; request `B` sits in
///    `kv_waiter`.
/// 2. `C` finishes (`deferred_captures` empty), `B` wakes, starts a multi-unit eviction of `C`'s
///    turn (unit 0 commits, `active_eviction` parks with `next_unit_idx = 1`), and `B` parks again
///    in `kv_waiter` with the current `release_epoch`.
/// 3. At the next tick start, that in-progress eviction rolls back/aborts quiescently with ZERO
///    card pages released (`release_epoch` strictly unchanged).
/// 4. `kv_waiter` MUST NOT stay `Blocked` forever behind `W`: `B` wakes, retries, and completes,
///    and `W` then wakes from `deferred_capture_waiters` and completes cleanly!
#[test]
fn real_scheduler_kv_waiter_does_not_hang_behind_deferred_capture_waiter_after_rollback(
) -> anyhow::Result<()> {
    struct TickStartRollbackVault {
        inner: DelayedMarkVault,
        ctrl: VaultControl,
        trigger_at_submits: usize,
        injected: Arc<AtomicBool>,
        rollback_epoch: Arc<std::sync::atomic::AtomicU64>,
    }

    impl<E: cuteafd_hostcache::copy::CopyEngine, M: Clone + Default> ServingVault<E, M>
        for TickStartRollbackVault
    {
        fn backing_tier(&self) -> BackingTier {
            self.inner.tier()
        }

        fn access_vault(
            &mut self,
            cache: &mut PrefixCache<E, M>,
            f: &mut dyn FnMut(&mut dyn BackingVault),
        ) -> Result<(), KvPagingError> {
            if self.ctrl.seal_submits.load(Ordering::Acquire) >= self.trigger_at_submits
                && !self.injected.swap(true, Ordering::AcqRel)
            {
                self.rollback_epoch
                    .store(cache.pool().release_epoch(), Ordering::Release);
                return Err(KvPagingError::Transport {
                    quiescent: true,
                    reason: "injected quiescent eviction rollback at next tick start".into(),
                });
            }
            f(&mut self.inner);
            Ok(())
        }
    }

    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let device = Device {
        library: &library,
        id: 0,
    };
    let stream = DeviceStream::new(device)?;
    let head = Allocation::new(
        device,
        4 * TEST_VOCAB * 4,
        Tag::workspace("test/kv-waiter-deferred-waiter-hang-head"),
    )?;
    let dir = exact_byte_tokenizer();
    let (pages, marks, slots) = (8, 4, 4);
    let sim = MarkSimState::new(pages, marks, slots);
    let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
    let ctrl = VaultControl::default();
    let ctrl_client = ctrl.clone();
    let injected = Arc::new(AtomicBool::new(false));
    let injected_tick = Arc::clone(&injected);
    let injected_verify = Arc::clone(&injected);
    let rollback_epoch = Arc::new(std::sync::atomic::AtomicU64::new(u64::MAX));
    let rollback_epoch_tick = Arc::clone(&rollback_epoch);
    let ticks = Arc::new(AtomicUsize::new(0));
    let ticks_client = Arc::clone(&ticks);
    let ticks_since_rollback = Arc::new(AtomicUsize::new(0));
    let ticks_since_rollback_tick = Arc::clone(&ticks_since_rollback);

    let sim_builder = Arc::clone(&sim);
    let ctrl_builder = ctrl.clone();
    let telemetry_builder = Arc::clone(&telemetry);
    let injected_builder = Arc::clone(&injected);
    let rollback_epoch_builder = Arc::clone(&rollback_epoch);
    let runtime_builder: MarkRuntimeBuilder<'_> = Box::new(move |prefix, _family, _cache| {
        if prefix.kv_tier == KvTierModeArg::Off {
            return Ok(None);
        }
        let layouts = [
            KvVaultLayout::new(
                64,
                1,
                plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64),
                1,
            )?,
            KvVaultLayout::new(
                64,
                1,
                plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64),
                1,
            )?,
        ];
        let host_vault =
            HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&sim_builder.kv_mem)))?;
        let delayed =
            DelayedMarkVault::new(host_vault, Arc::clone(&sim_builder), ctrl_builder.clone());
        // Exact store submits before B's eviction of Turn C parks after unit 0:
        // Prompt Y (2 units * 2 legs = 4) + Turn X (3 units * 2 legs = 6)
        // + Turn C unit 0 (1 unit * 2 legs = 2) == 12 submits!
        let vault = TickStartRollbackVault {
            inner: delayed,
            ctrl: ctrl_builder.clone(),
            trigger_at_submits: 12,
            injected: Arc::clone(&injected_builder),
            rollback_epoch: Arc::clone(&rollback_epoch_builder),
        };
        let mark_vault = sim_builder.make_mark_vault(32);
        let rt = KvTierRuntime::new(
            KvTierConfig {
                mode: KvTierMode::HostDdr5,
                native_unit_rows: PAGE_ROWS as u16,
                max_restore_units_per_step: 4,
                max_evict_units_per_step: 1,
            },
            Box::new(vault),
            None,
            Box::new(MarkDualBankMapper::new()),
            None,
            WakeSignal::new(),
            Arc::new(tokio::sync::Notify::new()),
            Arc::new(AtomicBool::new(false)),
        )?
        .with_max_poll_rounds_per_step(8)
        .with_mark_vault(Box::new(mark_vault))
        .with_telemetry_observer(Arc::clone(&telemetry_builder));
        Ok(Some(rt))
    });

    let mut backend = make_backend(
        &library,
        head.buffer,
        stream.raw,
        pages,
        marks,
        1024,
        256,
        slots,
        OpenPageRows::NoBmsPages,
        Arc::clone(&sim),
        runtime_builder,
    );
    backend.on_tick = Some(Rc::new(move |cache, _family| {
        ticks.fetch_add(1, Ordering::SeqCst);
        if injected_tick.load(Ordering::Acquire) {
            let post = ticks_since_rollback_tick.fetch_add(1, Ordering::SeqCst) + 1;
            let rb_ep = rollback_epoch_tick.load(Ordering::Acquire);
            if post > 200 {
                anyhow::bail!(
                    "scheduler livelocked: kv_waiter stayed Blocked behind deferred_capture_waiters for {post} ticks after rollback at release_epoch={rb_ep} (current={})",
                    cache.pool().release_epoch()
                );
            }
        }
        Ok(())
    }));

    let (tx, mut rx) = mpsc::channel(16);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let mut prefix = make_prefix_args(1, KvTierModeArg::HostDdr5);
    prefix.reserve.kv_decode_reserve_chunk = PAGE_ROWS;

    let sched_res = std::thread::scope(|scope| {
        let client = scope.spawn(move || {
            // Seed sole-owner Prompt Y (2p) and Turn X (3p) on card (free = 3p of 8p).
            let (rx1, ev_x) = native_request(&make_prompt(80, 128), 2);
            tx.blocking_send(rx1).unwrap();
            assert!(collect_request(ev_x).finished);
            let (ry, ev_y) = native_request(&make_prompt(81, 128), 1);
            tx.blocking_send(ry).unwrap();
            assert!(collect_request(ev_y).finished);

            // Step 1: Freeze stores and finish C (3p) so C parks in `deferred_captures` behind
            // Prompt Y's held store (free = 0p, available room = 8 - 3 = 5p).
            ctrl_client.hold_seals.store(true, Ordering::Release);
            let pc = make_prompt(82, 128);
            let (rc, ev_c) = native_request(&pc, 2);
            tx.blocking_send(rc).unwrap();
            let oc = collect_request(ev_c);
            assert!(oc.finished && oc.error.is_none());

            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while ctrl_client.in_flight_seals.load(Ordering::Acquire) == 0 {
                assert!(std::time::Instant::now() < deadline);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }

            // Enqueue waiter W (extends C -> parks in `deferred_capture_waiters`) and request B
            // (320 prompt tokens + 1 output -> needs 6p > 5p available room -> parks in
            // `kv_waiter`).
            let pw = format!("{pc}{}{}", oc.generated_text, make_prompt(95, 8));
            let (rw, ev_w) = native_request(&pw, 1);
            let (rb, ev_b) = native_request(&make_prompt(83, 320), 1);
            tx.blocking_send(rw).unwrap();
            tx.blocking_send(rb).unwrap();

            // Wait until the scheduler has ticked and dequeued both W and B before releasing stores.
            let t0 = ticks_client.load(Ordering::Acquire);
            while ticks_client.load(Ordering::Acquire) < t0 + 8 {
                assert!(std::time::Instant::now() < deadline);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }

            // Step 2 & 3: Release stores -> Y vaults, X vaults, C finishes (`deferred_captures`
            // empty), B wakes and starts evicting Turn C (unit 0 commits, B re-parks in
            // `kv_waiter` with current `release_epoch`), and the next tick start aborts Turn C's
            // eviction with zero pages released (`release_epoch` unchanged).
            ctrl_client.hold_seals.store(false, Ordering::Release);

            // Step 4: Both B and W MUST wake and complete cleanly (no hang)!
            let ob = collect_request(ev_b);
            let ow = collect_request(ev_w);
            drop(tx);
            (ob, ow)
        });
        let sched = run_mark_scheduler_no_loop_abort(
            &backend,
            dir.path(),
            &mut rx,
            &stats,
            slots,
            &prefix,
        );
        let (ob, ow) = client.join().unwrap();
        (sched, ob, ow)
    });

    let (sched, ob, ow) = sched_res;
    sched?;
    assert!(
        injected_verify.load(Ordering::Acquire),
        "test must have exercised the tick-start eviction rollback after B re-parked in kv_waiter"
    );
    assert!(
        ob.finished && ob.error.is_none() && ob.generated_text.len() == 1,
        "request B must wake from kv_waiter and complete cleanly: {ob:?}"
    );
    assert!(
        ow.finished && ow.error.is_none() && ow.generated_text.len() == 1,
        "waiter W must wake from deferred_capture_waiters and complete cleanly: {ow:?}"
    );
    assert!(telemetry.lock().unwrap().shutdown_completed);
    Ok(())
}
