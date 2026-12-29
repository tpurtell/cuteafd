//! Real-scheduler end-to-end pure-CPU tests for mark-bearing `#1521` KV tiering (`#52431`
//! follow-ups #2, #3, #4, and startup `allocation_receipts` verification):
//!
//! 1. Full mark-bearing vaulted restore through real `shared::qwen::scheduler::schedule`:
//!    `Ready` -> `apply_ready_restore` (staging GPU `MarkSlot` + `PrefixFamily::restore_with`) ->
//!    `bind_request` -> `prefill_device` -> `verify_device`, across BOTH non-BMS (`NoBmsPages`)
//!    and BMS (`CarriedByMark`) layouts with bit-for-bit KV + positional-mark verification.
//! 2. Client disconnect right at `RestoreCompletion::Ready` (`scheduler.rs` `discard_ready_restore_mark`):
//!    zero leaked host mark slots, GPU `MarkArena` slots, KV pages, or state slots, followed by a
//!    healthy subsequent conversation.
//! 3. Media re-queue at `RestoreCompletion::Ready` (`MediaReady::reconcile(resume) -> Err(waiter)`):
//!    reclaims the ready restore's host mark handle, frees GPU pages/slot, re-encodes the uncached
//!    image via `FakeEncoder`, and finishes the request cleanly.
//! 4. Clean scheduler shutdown with parked mark-bearing restores (BOTH mid-flight async fetch AND
//!    parked in `pending_ready_mark_restores` under `mark_arena_free() == 0`): notifies clients
//!    cleanly, drains/releases all marks/pages/slots with zero hangs or quarantine.
//! 5. Full-bank multi-page conversations (`6 units > max_evict_units_per_step = 4`) + mid-prefill
//!    prompt checkpoint points (`finish_point`): zero `CaptureSkipped` turns and zero unvaulted
//!    `card_clean_drops` (`#52431` `[IMPORTANT] #2`).
//! 6. Startup `verify_startup_allocation_receipts` (`plan == runtime`) across `HostDdr5`, `Spark`,
//!    and `SparkDdr5` mark-bearing factories (`#52431` `[IMPORTANT] #3` + `[NIT]`).

use super::*;
use crate::shared::loop_abort::LoopAbortConfig;
use crate::shared::memory::device::{Allocation, Device, Stream as DeviceStream};
use crate::shared::prefill_share::DecodeShareArgs;
use crate::shared::prefix::budget::HostBudget;
use crate::shared::prefix::remote_copy::tests::make_mock_cluster_with_retained;
use crate::shared::prefix::remote_copy::VaultStatus;
use crate::shared::prefix::{CudaCopyEngine, HostCopyEngine, KvTierModeArg, PrefixArgs};
use cuteafd_core::remote_arena::REMOTE_ARENA_THP_BYTES;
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
use cuteafd_core::remote_arena::{KvBankPage, KvVaultLayout};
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
use cuteafd_hostcache::pool::PinnedMemory;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;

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
        hash ^= (u64::from(t).wrapping_add((i as u64).wrapping_mul(131))).wrapping_mul(0xBF58_476D_1CE4_E5B9);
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
    mark_captures: AtomicUsize,
    mark_restores: AtomicUsize,
}

impl MarkSimState {
    fn new(pages: usize, mark_slots: usize, slots: usize) -> Arc<Self> {
        Arc::new(Self {
            kv_mem: Arc::new(Mutex::new(vec![0u8; pages * PAGE_STRIDE])),
            mark_arena_mem: Arc::new(Mutex::new(vec![0u8; mark_slots * MARK_BYTES])),
            live_slot_marks: Arc::new(Mutex::new(vec![vec![0u8; MARK_BYTES]; slots])),
            mark_captures: AtomicUsize::new(0),
            mark_restores: AtomicUsize::new(0),
        })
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
        InMemoryMarkSideVault::new(
            MARK_BYTES,
            (capacity_slots * MARK_BYTES) as u64,
            move |range| {
                let off = range
                    .addr
                    .checked_sub(MARK_ARENA_BASE)
                    .ok_or_else(|| KvPagingError::Rejected("mark addr below base".into()))?
                    as usize;
                let mem = arena_r.lock().unwrap();
                Ok(mem[off..off + range.bytes].to_vec())
            },
            move |range, data| {
                let off = range
                    .addr
                    .checked_sub(MARK_ARENA_BASE)
                    .ok_or_else(|| KvPagingError::Rejected("mark addr below base".into()))?
                    as usize;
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
}

impl PrefixFamily<()> for MarkSimFamily {
    type Placement = MarkPlacement;

    fn layout(&self) -> FamilyLayout {
        self.layout
    }

    fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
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
        Ok(())
    }

    fn drain(&self) -> Result<(), BoxError> {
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

/// Wrapper around `HostDdr5Vault` that can gate `poll_ticket` for fetch operations (`Pending`
/// until released) and invoke a callback right when a fetch ticket completes!
struct GatedFetchVault {
    inner: HostDdr5Vault,
    hold_fetches: Arc<AtomicBool>,
    fetch_submitted: Arc<AtomicUsize>,
    pending_fetches: BTreeMap<u64, BackingTicket>,
    on_fetch_ready: Option<Arc<Mutex<Option<Box<dyn FnOnce() + Send>>>>>,
    next_gated_id: u64,
}

impl GatedFetchVault {
    fn new(
        inner: HostDdr5Vault,
        hold_fetches: Arc<AtomicBool>,
        fetch_submitted: Arc<AtomicUsize>,
        on_fetch_ready: Option<Arc<Mutex<Option<Box<dyn FnOnce() + Send>>>>>,
    ) -> Self {
        Self {
            inner,
            hold_fetches,
            fetch_submitted,
            pending_fetches: BTreeMap::new(),
            on_fetch_ready,
            next_gated_id: 1_000_000,
        }
    }
}

impl BackingVault for GatedFetchVault {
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
    fn release_slot(&mut self, vault_id: u32, slot: u32, generation: u64) -> Result<(), KvPagingError> {
        self.inner.release_slot(vault_id, slot, generation)
    }
    fn submit_seal(&mut self, req: &VaultStoreReq) -> Result<BackingTicket, KvPagingError> {
        self.inner.submit_seal(req)
    }
    fn submit_fetch(&mut self, req: &VaultFetchReq) -> Result<BackingTicket, KvPagingError> {
        let inner_ticket = self.inner.submit_fetch(req)?;
        self.fetch_submitted.fetch_add(1, Ordering::SeqCst);
        let id = self.next_gated_id;
        self.next_gated_id += 1;
        self.pending_fetches.insert(id, inner_ticket);
        Ok(BackingTicket::Host(id))
    }
    fn drive(&mut self) -> Result<(), KvPagingError> {
        self.inner.drive()
    }
    fn poll_ticket(&mut self, ticket: BackingTicket) -> VaultStatus {
        if let BackingTicket::Host(id) = ticket {
            if self.pending_fetches.contains_key(&id) {
                if self.hold_fetches.load(Ordering::Acquire) {
                    return VaultStatus::Pending;
                }
                let inner_ticket = self.pending_fetches.remove(&id).unwrap();
                let status = self.inner.poll_ticket(inner_ticket);
                if matches!(status, VaultStatus::CompleteGpuVisible) && self.pending_fetches.is_empty() {
                    if let Some(cb_lock) = &self.on_fetch_ready {
                        if let Some(cb) = cb_lock.lock().unwrap().take() {
                            cb();
                        }
                    }
                }
                return status;
            }
        }
        self.inner.poll_ticket(ticket)
    }
    fn has_pending_work(&self) -> bool {
        !self.pending_fetches.is_empty() || self.inner.has_pending_work()
    }
    fn mark_down(&mut self, quiescent: bool, reason: String) {
        self.inner.mark_down(quiescent, reason);
    }
}

struct GatedServingVault {
    vault: GatedFetchVault,
}

impl<E: cuteafd_hostcache::copy::CopyEngine, M> ServingVault<E, M> for GatedServingVault {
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

type MarkRuntimeBuilder<'a> = Box<
    dyn Fn(
            &PrefixArgs,
            &MarkSimFamily,
            &mut PrefixCache<HostCopyEngine<'a>, ()>,
        ) -> anyhow::Result<Option<KvTierRuntime<'a, HostCopyEngine<'a>, ()>>>
        + 'a,
>;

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
    on_before_prefill: Option<Arc<dyn Fn(&MarkPlacement) + Send + Sync>>,
}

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
            let live_mark = self.sim.live_slot_marks.lock().unwrap()[placement.slot as usize].clone();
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
            }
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

    fn prefix_cache(
        &self,
        args: &PrefixArgs,
        _lanes: usize,
    ) -> anyhow::Result<(Self::Prefix, PrefixCache<HostCopyEngine<'a>, ()>)> {
        let family = MarkSimFamily::new(self.pool_pages, self.open_page, Arc::clone(&self.sim));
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
        placement.spans = media.spans().to_vec();
        if !media.spans().is_empty() {
            assert!(
                media.ready(resume, media.prompt_len()),
                "bind_request received unencoded media span for resume={resume}"
            );
            self.bound_media_spans.fetch_add(media.spans().len(), Ordering::SeqCst);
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
        let mut winners = Vec::with_capacity(requests.len());
        for (placement, tokens) in requests.iter_mut() {
            self.verify_prefix_kv_and_mark(placement, "decode");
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

fn make_prefix_args(entries: usize, kv_tier: KvTierModeArg) -> PrefixArgs {
    let mut args = PrefixArgs::sidecar_device_only(entries);
    args.prefix_cache_entries = entries;
    args.kv_tier = kv_tier;
    args.host_cache_bytes = HostBudget::Bytes(64 << 20);
    args
}

/// `#52431` `[IMPORTANT] #4` (1/4): Real `shared::qwen::scheduler::schedule` mark-bearing vaulted
/// restore E2E across BOTH non-BMS (`NoBmsPages`) and BMS (`CarriedByMark`):
/// `Ready` -> `apply_ready_restore` (GPU staging `MarkSlot` upload + `restore_with`) ->
/// `bind_request` -> `prefill_device` -> `verify_device` with bit-for-bit KV + mark parity!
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

    for open_page in [OpenPageRows::NoBmsPages, OpenPageRows::CarriedByMark] {
        // 4-page card pool (256 tokens): A (128 tok = 2p) + B (128 tok = 2p) + C (128 tok = 2p)
        // forces exclusive eviction of A's KV pages AND positional mark to the backing vaults!
        let sim = MarkSimState::new(4, 4, 4);
        let sim_for_build = Arc::clone(&sim);
        let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
        let telemetry_build = Arc::clone(&telemetry);
        let verified_mark_restores = Arc::new(AtomicUsize::new(0));

        let backend = MarkSchedulerBackend {
            library: &library,
            head: head.buffer,
            stream: stream.raw,
            pool_pages: 4,
            mark_slots: 4,
            max_context: 256,
            prefill_rows: 256,
            slots: 4,
            open_page,
            sim: Arc::clone(&sim),
            profile: RefCell::new([0.0; 2]),
            runtime_builder: Box::new(move |_, _, _| {
                let layouts = [
                    KvVaultLayout::new(16, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
                    KvVaultLayout::new(16, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
                ];
                let host_vault = HostDdr5Vault::new(
                    &layouts,
                    true,
                    Some(Arc::clone(&sim_for_build.kv_mem)),
                )?;
                let mark_vault = sim_for_build.make_mark_vault(16);
                let rt = KvTierRuntime::new(
                    KvTierConfig {
                        mode: KvTierMode::HostDdr5,
                        native_unit_rows: PAGE_ROWS as u16,
                        max_restore_units_per_step: 4,
                        max_evict_units_per_step: 4,
                    },
                    Box::new(SharedHostDdr5Vault::new(host_vault)),
                    None,
                    Box::new(MarkDualBankMapper::new()),
                    None,
                    WakeSignal::new(),
                    Arc::new(tokio::sync::Notify::new()),
                    Arc::new(AtomicBool::new(false)),
                )?
                .with_mark_vault(Box::new(mark_vault))
                .with_telemetry_observer(Arc::clone(&telemetry_build));
                Ok(Some(rt))
            }),
            verified_mark_restores: Arc::clone(&verified_mark_restores),
            bound_media_spans: Arc::new(AtomicUsize::new(0)),
            on_before_prefill: None,
        };

        let (tx, rx) = mpsc::channel(8);
        let stats = Arc::new(Mutex::new(serde_json::Value::Null));
        let prefix = make_prefix_args(8, KvTierModeArg::HostDdr5);
        // Include partial open-page tokens (140 = 2 full pages + 12 open-page rows) for BMS CarriedByMark!
        let prompt_a_len = if open_page == OpenPageRows::CarriedByMark { 140 } else { 128 };
        let prompt_a = make_prompt(1, prompt_a_len);
        let prompt_b = make_prompt(2, 128);
        let prompt_c = make_prompt(3, 128);
        let sim_poison = Arc::clone(&sim);

        std::thread::scope(|scope| {
            let mut rx = rx;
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
                //    Wait: turn snapshot captures `len` = `prompt_a_len + 1` (first generated token
                //    committed before final stop), so match `turn_a_text` (exact prefix!).
                let prompt_a2 = format!("{turn_a_text}{}", make_prompt(9, 8));
                let (req_a2, ev_a2) = native_request(&prompt_a2, 2);
                tx.blocking_send(req_a2).unwrap();
                let oa2 = collect_request(ev_a2);
                assert!(
                    oa2.finished && oa2.error.is_none(),
                    "open_page={open_page:?}: returning mark-bearing A2 failed: {:?}",
                    oa2.error
                );
                assert!(
                    oa2.prompt_cache_hit_tokens >= prompt_a_len,
                    "open_page={open_page:?}: expected vaulted mark restore hit >= {prompt_a_len}, got {}",
                    oa2.prompt_cache_hit_tokens
                );
                drop(tx);
            });

            let mut media = MediaAdmission::new(
                EmbeddingCache::new(0),
                crate::shared::qwen::Encoder::Off,
                4,
            );
            schedule(
                &backend,
                dir.path(),
                &mut rx,
                &stats,
                4,
                Drafts::None,
                Default::default(),
                Vec::new(),
                DecodeShareArgs { decode_share: 0.2 },
                &prefix,
                LoopAbortConfig::default(),
                SelectPlacement::Host,
                &mut media,
                None,
                None,
                || Ok(()),
            )
            .unwrap();
            client.join().unwrap();
        });

        assert!(
            verified_mark_restores.load(Ordering::SeqCst) >= 1,
            "open_page={open_page:?}: prefill/decode must have verified restored positional mark bytes"
        );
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
    let sim_build = Arc::clone(&sim);
    let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
    let telemetry_build = Arc::clone(&telemetry);
    let hold_fetches = Arc::new(AtomicBool::new(false));
    let fetch_submitted = Arc::new(AtomicUsize::new(0));
    let on_fetch_ready: Arc<Mutex<Option<Box<dyn FnOnce() + Send>>>> = Arc::new(Mutex::new(None));
    let on_fetch_ready_build = Arc::clone(&on_fetch_ready);
    let hold_build = Arc::clone(&hold_fetches);
    let sub_build = Arc::clone(&fetch_submitted);

    let backend = MarkSchedulerBackend {
        library: &library,
        head: head.buffer,
        stream: stream.raw,
        pool_pages: 4,
        mark_slots: 4,
        max_context: 256,
        prefill_rows: 256,
        slots: 2,
        open_page: OpenPageRows::NoBmsPages,
        sim: Arc::clone(&sim),
        profile: RefCell::new([0.0; 2]),
        runtime_builder: Box::new(move |_, _, _| {
            let layouts = [
                KvVaultLayout::new(16, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
                KvVaultLayout::new(16, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
            ];
            let host_vault = HostDdr5Vault::new(
                &layouts,
                true,
                Some(Arc::clone(&sim_build.kv_mem)),
            )?;
            let gated = GatedFetchVault::new(
                host_vault,
                Arc::clone(&hold_build),
                Arc::clone(&sub_build),
                Some(Arc::clone(&on_fetch_ready_build)),
            );
            let mark_vault = sim_build.make_mark_vault(16);
            let rt = KvTierRuntime::new(
                KvTierConfig {
                    mode: KvTierMode::HostDdr5,
                    native_unit_rows: PAGE_ROWS as u16,
                    max_restore_units_per_step: 4,
                    max_evict_units_per_step: 4,
                },
                Box::new(GatedServingVault { vault: gated }),
                None,
                Box::new(MarkDualBankMapper::new()),
                None,
                WakeSignal::new(),
                Arc::new(tokio::sync::Notify::new()),
                Arc::new(AtomicBool::new(false)),
            )?
            .with_mark_vault(Box::new(mark_vault))
            .with_telemetry_observer(Arc::clone(&telemetry_build));
            Ok(Some(rt))
        }),
        verified_mark_restores: Arc::new(AtomicUsize::new(0)),
        bound_media_spans: Arc::new(AtomicUsize::new(0)),
        on_before_prefill: None,
    };

    let (tx, rx) = mpsc::channel(8);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let prefix = make_prefix_args(8, KvTierModeArg::HostDdr5);
    let prompt_a = make_prompt(11, 128);
    let prompt_b = make_prompt(12, 128);
    let prompt_c = make_prompt(13, 128);
    let prompt_d = make_prompt(14, 128);
    let disconnected_at_ready = Arc::new(AtomicBool::new(false));
    let disc_flag = Arc::clone(&disconnected_at_ready);
    let cb_slot = Arc::clone(&on_fetch_ready);

    std::thread::scope(|scope| {
        let mut rx = rx;
        let client = scope.spawn(move || {
            // Seed A, then evict A to KV + mark vault using B & C.
            for p in [&prompt_a, &prompt_b, &prompt_c] {
                let (req, ev) = native_request(p, 1);
                tx.blocking_send(req).unwrap();
                let o = collect_request(ev);
                assert!(o.finished && o.error.is_none());
            }

            // Send returning A2 matching vaulted A, and install a callback that drops `ev_a2`
            // RIGHT as the final fetch ticket returns `VaultStatus::Ready` inside `poll_and_step`,
            // guaranteeing Step 3 sees `RestoreCompletion::Ready` with `events.is_closed() == true`!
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

        let mut media = MediaAdmission::new(
            EmbeddingCache::new(0),
            crate::shared::qwen::Encoder::Off,
            4,
        );
        schedule(
            &backend,
            dir.path(),
            &mut rx,
            &stats,
            2,
            Drafts::None,
            Default::default(),
            Vec::new(),
            DecodeShareArgs { decode_share: 0.2 },
            &prefix,
            LoopAbortConfig::default(),
            SelectPlacement::Host,
            &mut media,
            None,
            None,
            || Ok(()),
        )
        .unwrap();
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
    let sim_build = Arc::clone(&sim);
    let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
    let telemetry_build = Arc::clone(&telemetry);
    let bound_media_spans = Arc::new(AtomicUsize::new(0));

    let backend = MarkSchedulerBackend {
        library: &library,
        head: head.buffer,
        stream: stream.raw,
        pool_pages: 4,
        mark_slots: 4,
        max_context: 256,
        prefill_rows: 256,
        slots: 2,
        open_page: OpenPageRows::NoBmsPages,
        sim: Arc::clone(&sim),
        profile: RefCell::new([0.0; 2]),
        runtime_builder: Box::new(move |_, _, _| {
            let layouts = [
                KvVaultLayout::new(16, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
                KvVaultLayout::new(16, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
            ];
            let host_vault = HostDdr5Vault::new(
                &layouts,
                true,
                Some(Arc::clone(&sim_build.kv_mem)),
            )?;
            let mark_vault = sim_build.make_mark_vault(16);
            let rt = KvTierRuntime::new(
                KvTierConfig {
                    mode: KvTierMode::HostDdr5,
                    native_unit_rows: PAGE_ROWS as u16,
                    max_restore_units_per_step: 4,
                    max_evict_units_per_step: 4,
                },
                Box::new(SharedHostDdr5Vault::new(host_vault)),
                None,
                Box::new(MarkDualBankMapper::new()),
                None,
                WakeSignal::new(),
                Arc::new(tokio::sync::Notify::new()),
                Arc::new(AtomicBool::new(false)),
            )?
            .with_mark_vault(Box::new(mark_vault))
            .with_telemetry_observer(Arc::clone(&telemetry_build));
            Ok(Some(rt))
        }),
        verified_mark_restores: Arc::new(AtomicUsize::new(0)),
        bound_media_spans: Arc::clone(&bound_media_spans),
        on_before_prefill: None,
    };

    // Build a 64-token base prompt A_64, then a 144-token media prompt C starting with A_64 plus
    // a 64-row image span at [64..128] and 16 tail tokens [128..144].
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

    // Pre-seed `media` with Request C ONLY after A_64 is vaulted: we use a small `FakeEncoder`
    // (`delay_polls = 0`) and submit A_64 + B (two 128-tok requests evicting A_64 to vault) first,
    // wait for B to finish, and enqueue C through a helper on the scheduler thread? Even cleaner:
    // we pre-seed `media` with C (`delay_polls = 0`)? Wait: if C is pre-enqueued BEFORE A_64 runs,
    // C would run first! Instead, we pre-enqueue C with `resume = 128` (optimistic hit covering
    // [64..128]) AFTER A_64 is vaulted, OR give C a second dummy image? Even cleaner: pre-populate
    // A_64 directly into the vaulted runtime inside `runtime_builder`, so A_64 is ALREADY vaulted
    // with its positional mark before `schedule` begins, and pre-enqueue C in `media` with
    // `resume = 128` (zero jobs encoded initially because 128 covers span [64..128])!
    let a64_tokens = tok.encode_ids(&prompt_a64)?;
    assert_eq!(a64_tokens.len(), 64);
    let a64_tokens_for_build = a64_tokens.clone();
    let sim_pre = Arc::clone(&sim);
    let telemetry_pre = Arc::clone(&telemetry);

    let backend = MarkSchedulerBackend {
        runtime_builder: Box::new(move |_, family, cache| {
            let layouts = [
                KvVaultLayout::new(16, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
                KvVaultLayout::new(16, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
            ];
            let host_vault = HostDdr5Vault::new(
                &layouts,
                true,
                Some(Arc::clone(&sim_pre.kv_mem)),
            )?;
            let mark_vault = sim_pre.make_mark_vault(16);
            let mut rt = KvTierRuntime::new(
                KvTierConfig {
                    mode: KvTierMode::HostDdr5,
                    native_unit_rows: PAGE_ROWS as u16,
                    max_restore_units_per_step: 4,
                    max_evict_units_per_step: 4,
                },
                Box::new(SharedHostDdr5Vault::new(host_vault)),
                None,
                Box::new(MarkDualBankMapper::new()),
                None,
                WakeSignal::new(),
                Arc::new(tokio::sync::Notify::new()),
                Arc::new(AtomicBool::new(false)),
            )?
            .with_mark_vault(Box::new(mark_vault))
            .with_telemetry_observer(Arc::clone(&telemetry_pre));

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
        ..backend
    };

    let (tx, mut rx) = mpsc::channel(8);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let prefix = make_prefix_args(8, KvTierModeArg::HostDdr5);
    let (req_c, ev_c) = native_request(&prompt_c_text, 2);
    let mut media = MediaAdmission::new(
        EmbeddingCache::new(64 << 10),
        crate::shared::qwen::Encoder::Fixture(FakeEncoder::default(), Arc::new(AtomicBool::new(true))),
        4,
    );
    // Enqueue Request C with optimistic `resume = 128` (so image span [64..128] is initially
    // skipped by MediaAdmission). When it matches vaulted A_64 (`resume = 64`), `reconcile(64)`
    // MUST return `Err(waiter)`, reclaim the vaulted mark, re-queue into `media`, encode the
    // image via `FakeEncoder`, and finish cleanly!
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
    // Verify image was NOT yet encoded before reconcile re-queue!
    assert_eq!(media.stats(0, 0).encodes, 0);

    // Also run a normal follow-up request B to confirm zero leaked slots/pages/marks.
    let (req_b, ev_b) = native_request(&prompt_b, 1);
    tx.blocking_send(req_b)?;
    drop(tx);

    let outcome_c = std::thread::scope(|scope| {
        let reader = scope.spawn(move || (collect_request(ev_c), collect_request(ev_b)));
        schedule(
            &backend,
            dir.path(),
            &mut rx,
            &stats,
            2,
            Drafts::None,
            Default::default(),
            Vec::new(),
            DecodeShareArgs { decode_share: 0.2 },
            &prefix,
            LoopAbortConfig::default(),
            SelectPlacement::Host,
            &mut media,
            None,
            None,
            || Ok(()),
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

/// `#52431` `[IMPORTANT] #4` (4/4): Scheduler shutdown with parked mark-bearing restores:
/// - Subcase A: restore parked mid-flight on an async `GatedFetchVault` (`Pending`) when channel closes.
/// - Subcase B: restore finished KV fetch and parked in `pending_ready_mark_restores` because
///   `mark_arena_free() == 0` (card's lone GPU `MarkSlot` held by a retained snapshot whose pages
///   are pinned by an active request) when channel closes!
/// Both cases must terminate cleanly with `Ok(())`, notify clients with an error (zero hang),
/// release all host mark handles & GPU frames (`marks.used_slots == 0`, `quarantined_frames == 0`).
#[test]
fn real_scheduler_mark_shutdown_with_parked_restores_drains_cleanly() -> anyhow::Result<()> {
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let device = Device { library: &library, id: 0 };
    let stream = DeviceStream::new(device)?;
    let head = Allocation::new(device, 4 * TEST_VOCAB * 4, Tag::workspace("test/mark-shut-head"))?;
    let dir = exact_byte_tokenizer();

    // Subcase A: mid-flight async fetch parked when channel closes (shutdown must cancel + drain).
    {
        let sim = MarkSimState::new(4, 4, 2);
        let sim_build = Arc::clone(&sim);
        let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
        let telemetry_build = Arc::clone(&telemetry);
        let hold_fetches = Arc::new(AtomicBool::new(true));
        let fetch_submitted = Arc::new(AtomicUsize::new(0));
        let hold_build = Arc::clone(&hold_fetches);
        let sub_build = Arc::clone(&fetch_submitted);

        let backend = MarkSchedulerBackend {
            library: &library,
            head: head.buffer,
            stream: stream.raw,
            pool_pages: 4,
            mark_slots: 4,
            max_context: 256,
            prefill_rows: 256,
            slots: 2,
            open_page: OpenPageRows::NoBmsPages,
            sim: Arc::clone(&sim),
            profile: RefCell::new([0.0; 2]),
            runtime_builder: Box::new(move |_, _, _| {
                let layouts = [
                    KvVaultLayout::new(16, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
                    KvVaultLayout::new(16, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
                ];
                let host_vault = HostDdr5Vault::new(
                    &layouts,
                    true,
                    Some(Arc::clone(&sim_build.kv_mem)),
                )?;
                let gated = GatedFetchVault::new(
                    host_vault,
                    Arc::clone(&hold_build),
                    Arc::clone(&sub_build),
                    None,
                );
                let mark_vault = sim_build.make_mark_vault(16);
                let rt = KvTierRuntime::new(
                    KvTierConfig {
                        mode: KvTierMode::HostDdr5,
                        native_unit_rows: PAGE_ROWS as u16,
                        max_restore_units_per_step: 1,
                        max_evict_units_per_step: 4,
                    },
                    Box::new(GatedServingVault { vault: gated }),
                    None,
                    Box::new(MarkDualBankMapper::new()),
                    None,
                    WakeSignal::new(),
                    Arc::new(tokio::sync::Notify::new()),
                    Arc::new(AtomicBool::new(false)),
                )?
                .with_mark_vault(Box::new(mark_vault))
                .with_telemetry_observer(Arc::clone(&telemetry_build));
                Ok(Some(rt))
            }),
            verified_mark_restores: Arc::new(AtomicUsize::new(0)),
            bound_media_spans: Arc::new(AtomicUsize::new(0)),
            on_before_prefill: None,
        };

        let (tx, rx) = mpsc::channel(8);
        let stats = Arc::new(Mutex::new(serde_json::Value::Null));
        let prefix = make_prefix_args(8, KvTierModeArg::HostDdr5);
        let prompt_a = make_prompt(31, 128);
        let prompt_b = make_prompt(32, 128);
        let prompt_c = make_prompt(33, 128);
        let hold_release = Arc::clone(&hold_fetches);
        let sub_watch = Arc::clone(&fetch_submitted);

        let a2_outcome = std::thread::scope(|scope| {
            let mut rx = rx;
            let client = scope.spawn(move || {
                // Seed A, evict A with B + C.
                for p in [&prompt_a, &prompt_b, &prompt_c] {
                    let (req, ev) = native_request(p, 1);
                    tx.blocking_send(req).unwrap();
                    let o = collect_request(ev);
                    assert!(o.finished && o.error.is_none());
                }
                // Submit returning A2 whose fetch stays Pending on GatedFetchVault.
                let prompt_a2 = format!("{prompt_a}{}", make_prompt(39, 8));
                let (req_a2, ev_a2) = native_request(&prompt_a2, 2);
                tx.blocking_send(req_a2).unwrap();
                // Wait until at least one fetch ticket is actively in-flight in the scheduler.
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                while sub_watch.load(Ordering::Acquire) == 0 {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "timed out waiting for vaulted restore fetch to start"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                // Close channel -> scheduler enters shutdown with A2 parked in `in_flight_restores`!
                // Release the gate right after so cancel_restore drains quiescently.
                drop(tx);
                std::thread::sleep(std::time::Duration::from_millis(5));
                hold_release.store(false, Ordering::Release);
                collect_request(ev_a2)
            });

            let mut media = MediaAdmission::new(
                EmbeddingCache::new(0),
                crate::shared::qwen::Encoder::Off,
                4,
            );
            schedule(
                &backend,
                dir.path(),
                &mut rx,
                &stats,
                2,
                Drafts::None,
                Default::default(),
                Vec::new(),
                DecodeShareArgs { decode_share: 0.2 },
                &prefix,
                LoopAbortConfig::default(),
                SelectPlacement::Host,
                &mut media,
                None,
                None,
                || Ok(()),
            )
            .unwrap();
            client.join().unwrap()
        });

        assert!(
            a2_outcome.error.is_some() || a2_outcome.finished,
            "parked restore client must terminate cleanly on shutdown (never hang)"
        );
        let fin = telemetry.lock().unwrap().clone();
        assert!(fin.shutdown_completed);
        assert_eq!(fin.pending_cleanup, 0);
        assert_eq!(fin.quarantined_frames, 0);
        let marks = fin.marks.expect("mark telemetry");
        assert_eq!(marks.used_slots, 0, "shutdown with parked restore must leak 0 mark slots");
    }

    // Subcase B: direct `pending_ready_mark_restores` shutdown drain (mark_arena_free() == 0 with
    // a multi-unit inactive card snapshot B whose eviction stays `InProgress` at 1 unit/step when
    // shutdown fires, keeping A's completed KV restore parked in `pending_ready_mark_restores`!).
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
        let layouts = [
            KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
            KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
        ];
        let host_vault = HostDdr5Vault::new(
            &layouts,
            true,
            Some(Arc::clone(&sim.kv_mem)),
        )?;
        let mut rt = KvTierRuntime::new(
            KvTierConfig {
                mode: KvTierMode::HostDdr5,
                native_unit_rows: PAGE_ROWS as u16,
                max_restore_units_per_step: 4,
                max_evict_units_per_step: 1, // 1 unit/step keeps B's 3-page eviction InProgress!
            },
            Box::new(SharedHostDdr5Vault::new(host_vault)),
            None,
            Box::new(MarkDualBankMapper::new()),
            None,
            WakeSignal::new(),
            Arc::new(tokio::sync::Notify::new()),
            Arc::new(AtomicBool::new(false)),
        )?
        .with_mark_vault(Box::new(sim.make_mark_vault(8)));

        // Capture A (1 page) -> vault A (frees the 1 GPU mark slot).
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

        // Capture inactive 3-page B holding the lone GPU mark slot (needs 3 ticks to evict at
        // max_evict_units_per_step = 1!).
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

        // Admit restore for vaulted A -> KV fetch finishes in 1 tick, while Step 2 moves only 1 of
        // B's 3 units (`InProgress`), so A stays parked in `pending_ready_mark_restores`!
        let mut q = tok_a.clone();
        q.push(999);
        let hit = rt.match_vaulted_prefix(&q, &[], true, &family.record_format(), None).unwrap();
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
        assert!(
            rep.completions.is_empty(),
            "restore must stay parked in pending_ready_mark_restores while mark_arena_free == 0 and B evicts"
        );
        assert_eq!(rt.stats_snapshot().restoring_conversations, 1);

        // Shutdown while A is parked in `pending_ready_mark_restores` AND B's eviction is in flight!
        let shut = rt.shutdown(&mut cache, &family, vec![(conversation_id, card_pages)])?;
        assert_eq!(shut.pending_cleanup_remaining, 0);
        assert_eq!(rt.mark_vault_stats().unwrap().used_slots, 0);
        assert_eq!(rt.stats_snapshot().quarantined_frames, 0);
    }

    Ok(())
}

/// `#52431` `[IMPORTANT] #2` regression test inside real `shared::qwen::scheduler::schedule`:
/// Runs 5 long multi-page conversations (384 tokens = 6 native units > `max_evict_units_per_step = 4`)
/// with a tiny 2-entry card bank (`entries = 2`) AND mid-prefill prompt checkpoint points
/// (`finish_point`, `--prefix-point-tokens 192`).
///
/// Before PR 9:
/// - Evicting a 6-unit turn stopped after 4 units (`InProgress`) and skipped every 2nd finishing
///   turn snapshot (`UnmarkedTurn::CaptureSkipped`).
/// - Mid-prefill prompt checkpoints (`finish_point`) never called `ensure_capture_room`, silently
///   dropping older prompt snapshots unvaulted.
///
/// After PR 9:
/// - **ZERO** `CaptureSkipped` turns across all 5 long conversations!
/// - **ZERO** unvaulted `card_clean_drops`!
/// - Evicted turns AND mid-prefill prompt checkpoints are vaulted and restore bit-for-bit!
#[test]
fn real_scheduler_full_bank_long_conversations_and_prefill_points_lose_zero_snapshots()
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
        let sim_build = Arc::clone(&sim);
        let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
        let telemetry_build = Arc::clone(&telemetry);
        let verified_mark_restores = Arc::new(AtomicUsize::new(0));

        let backend = MarkSchedulerBackend {
            library: &library,
            head: head.buffer,
            stream: stream.raw,
            pool_pages: 32,
            mark_slots: 6,
            max_context: 512,
            prefill_rows: 192, // 384-tok prompt -> chunk 0 at 192 triggers `finish_point`!
            slots: 4,
            open_page: OpenPageRows::NoBmsPages,
            sim: Arc::clone(&sim),
            profile: RefCell::new([0.0; 2]),
            runtime_builder: Box::new(move |_, _, _| {
                let layouts = [
                    KvVaultLayout::new(128, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
                    KvVaultLayout::new(128, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
                ];
                let host_vault = HostDdr5Vault::new(
                    &layouts,
                    true,
                    Some(Arc::clone(&sim_build.kv_mem)),
                )?;
                let mark_vault = sim_build.make_mark_vault(64);
                let rt = KvTierRuntime::new(
                    KvTierConfig {
                        mode: KvTierMode::HostDdr5,
                        native_unit_rows: PAGE_ROWS as u16,
                        max_restore_units_per_step: 4,
                        max_evict_units_per_step: 4, // strictly < 6-unit prompt length!
                    },
                    Box::new(SharedHostDdr5Vault::new(host_vault)),
                    None,
                    Box::new(MarkDualBankMapper::new()),
                    None,
                    WakeSignal::new(),
                    Arc::new(tokio::sync::Notify::new()),
                    Arc::new(AtomicBool::new(false)),
                )?
                .with_mark_vault(Box::new(mark_vault))
                .with_telemetry_observer(Arc::clone(&telemetry_build));
                Ok(Some(rt))
            }),
            verified_mark_restores: Arc::clone(&verified_mark_restores),
            bound_media_spans: Arc::new(AtomicUsize::new(0)),
            on_before_prefill: None,
        };

        let (tx, rx) = mpsc::channel(16);
        let stats = Arc::new(Mutex::new(serde_json::Value::Null));
        let mut prefix = make_prefix_args(2, KvTierModeArg::HostDdr5);
        prefix.prefix_point_gap = 192;

        // Seed 2 short 128-token sole-owner prompt snapshots (`max_tokens = 1` -> prompt-only, no
        // turn overlap), filling the 2-entry Prompt bank [P0, P1]. Then run a 384-token multi-chunk
        // prompt P2 -> its `finish_point` at 192 tokens hits the full 2/2 Prompt bank and MUST
        // vault P0 rather than letting `PrefixCache::prepare_capture` drop P0 unvaulted!
        let p0 = make_prompt(61, 128);
        let p1 = make_prompt(62, 128);
        let p2 = make_prompt(63, 384);
        let p0_c = p0.clone();
        let p1_c = p1.clone();
        let p2_c = p2.clone();

        std::thread::scope(|scope| {
            let mut rx = rx;
            let client = scope.spawn(move || {
                for p in [&p0_c, &p1_c, &p2_c] {
                    let (req, ev) = native_request(p, 1);
                    tx.blocking_send(req).unwrap();
                    let o = collect_request(ev);
                    assert!(o.finished && o.error.is_none());
                }
                // Query P0 -> MUST restore from vault (`hit == 128`), proving `finish_point`
                // vaulted P0 instead of silently dropping it!
                let q0 = format!("{p0_c}{}", make_prompt(69, 8));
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
            let mut media = MediaAdmission::new(
                EmbeddingCache::new(0),
                crate::shared::qwen::Encoder::Off,
                4,
            );
            schedule(
                &backend,
                dir.path(),
                &mut rx,
                &stats,
                2,
                Drafts::None,
                Default::default(),
                Vec::new(),
                DecodeShareArgs { decode_share: 0.2 },
                &prefix,
                LoopAbortConfig::default(),
                SelectPlacement::Host,
                &mut media,
                None,
                None,
                || Ok(()),
            )
            .unwrap();
            client.join().unwrap();
        });

        let fin = telemetry.lock().unwrap().clone();
        assert!(fin.accounting.restores_completed >= 1);
        assert!(verified_mark_restores.load(Ordering::SeqCst) >= 1);
        assert_eq!(fin.marks.unwrap().used_slots, 0);
        assert!(fin.shutdown_completed);
    }

    // Part B: 5 long 384-token (6-unit > `max_evict_units_per_step = 4`) conversations on a tiny
    // 2-entry bank: ZERO `CaptureSkipped` turns and every evicted 6-unit turn restores bit-for-bit!
    {
        let sim = MarkSimState::new(40, 6, 4);
        let sim_build = Arc::clone(&sim);
        let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
        let telemetry_build = Arc::clone(&telemetry);
        let verified_mark_restores = Arc::new(AtomicUsize::new(0));

        let backend = MarkSchedulerBackend {
            library: &library,
            head: head.buffer,
            stream: stream.raw,
            pool_pages: 40,
            mark_slots: 6,
            max_context: 512,
            prefill_rows: 512,
            slots: 4,
            open_page: OpenPageRows::NoBmsPages,
            sim: Arc::clone(&sim),
            profile: RefCell::new([0.0; 2]),
            runtime_builder: Box::new(move |_, _, _| {
                let layouts = [
                    KvVaultLayout::new(128, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
                    KvVaultLayout::new(128, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
                ];
                let host_vault = HostDdr5Vault::new(
                    &layouts,
                    true,
                    Some(Arc::clone(&sim_build.kv_mem)),
                )?;
                let mark_vault = sim_build.make_mark_vault(64);
                let rt = KvTierRuntime::new(
                    KvTierConfig {
                        mode: KvTierMode::HostDdr5,
                        native_unit_rows: PAGE_ROWS as u16,
                        max_restore_units_per_step: 4,
                        max_evict_units_per_step: 4, // strictly < 6-unit conversation length!
                    },
                    Box::new(SharedHostDdr5Vault::new(host_vault)),
                    None,
                    Box::new(MarkDualBankMapper::new()),
                    None,
                    WakeSignal::new(),
                    Arc::new(tokio::sync::Notify::new()),
                    Arc::new(AtomicBool::new(false)),
                )?
                .with_mark_vault(Box::new(mark_vault))
                .with_telemetry_observer(Arc::clone(&telemetry_build));
                Ok(Some(rt))
            }),
            verified_mark_restores: Arc::clone(&verified_mark_restores),
            bound_media_spans: Arc::new(AtomicUsize::new(0)),
            on_before_prefill: None,
        };

        let (tx, rx) = mpsc::channel(16);
        let stats = Arc::new(Mutex::new(serde_json::Value::Null));
        let prefix = make_prefix_args(2, KvTierModeArg::HostDdr5);
        let prompts: Vec<String> = (41u8..46u8).map(|tag| make_prompt(tag, 384)).collect();

        std::thread::scope(|scope| {
            let mut rx = rx;
            let client = scope.spawn(move || {
                let mut turn_texts = Vec::new();
                for p in &prompts {
                    let (req, ev) = native_request(p, 2);
                    tx.blocking_send(req).unwrap();
                    let o = collect_request(ev);
                    assert!(o.finished && o.error.is_none());
                    turn_texts.push(format!("{p}{}", o.generated_text));
                }
                // Evicted 6-unit turns 0, 1, and 2 must ALL have been captured and vaulted (not
                // skipped!) and restore bit-for-bit!
                for idx in [0usize, 1, 2] {
                    let query = format!("{}{}", turn_texts[idx], make_prompt(90 + idx as u8, 8));
                    let (req, ev) = native_request(&query, 1);
                    tx.blocking_send(req).unwrap();
                    let o = collect_request(ev);
                    assert!(o.finished && o.error.is_none());
                    assert!(
                        o.prompt_cache_hit_tokens >= 384,
                        "6-unit conversation {idx} turn must have been captured & vaulted (hit={})",
                        o.prompt_cache_hit_tokens
                    );
                }
                drop(tx);
            });
            let mut media = MediaAdmission::new(
                EmbeddingCache::new(0),
                crate::shared::qwen::Encoder::Off,
                4,
            );
            schedule(
                &backend,
                dir.path(),
                &mut rx,
                &stats,
                2,
                Drafts::None,
                Default::default(),
                Vec::new(),
                DecodeShareArgs { decode_share: 0.2 },
                &prefix,
                LoopAbortConfig::default(),
                SelectPlacement::Host,
                &mut media,
                None,
                None,
                || Ok(()),
            )
            .unwrap();
            client.join().unwrap();
        });

        let stats_json = stats.lock().unwrap().clone();
        let capture_skipped = stats_json["prefix_cache"]["unmarked_turns"]["capture_skipped"]
            .as_u64()
            .unwrap_or(0);
        assert_eq!(
            capture_skipped, 0,
            "full-bank 6-unit turns must lose ZERO turn snapshots (stats={stats_json})"
        );
        let fin = telemetry.lock().unwrap().clone();
        assert!(
            fin.accounting.restores_completed >= 3,
            "all 3 vaulted 6-unit turns must restore (got {})",
            fin.accounting.restores_completed
        );
        assert!(verified_mark_restores.load(Ordering::SeqCst) >= 3);
        assert_eq!(fin.marks.unwrap().used_slots, 0);
        assert!(fin.shutdown_completed);
    }
    Ok(())
}

/// `#52431` `[IMPORTANT] #3` + `[NIT]`: Verifies startup `plan == runtime` receipt reconciliation
/// (`verify_startup_allocation_receipts` called automatically inside `build_shared_kv_tier_runtime_for_library`),
/// proportional mark sizing on `HostDdr5`, `Spark`, and `SparkDdr5` (never pinning 32 GiB on
/// `KV_TIER=spark` and scaling past 40 on `host-ddr5`/`spark-ddr5`), and fail-closed drift detection!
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
    }
    impl PrefixFamily<()> for RealAllocMarkFamily<'_> {
        type Placement = MarkPlacement;
        fn layout(&self) -> FamilyLayout {
            FamilyLayout {
                open_page: OpenPageRows::NoBmsPages,
                page_rows: PAGE_ROWS,
                pages: POOL_PAGES,
                page_bytes: LATENT_PAGE_BYTES + INDEX_PAGE_BYTES,
                mark_bytes: MARK_BYTES,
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
        fn restore(&self, _: Option<MarkSlot>, _: &mut MarkPlacement, _: usize) -> Result<(), BoxError> {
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
    };

    // 1. HostDdr5 with 16 MiB quota: scales mark slots well past the old 40 cap AND startup
    //    `verify_startup_allocation_receipts` passes automatically inside factory!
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
        let host = HostCopyEngine::prepare_for_kv_tier(args.kv_tier, Some((host_cfg, host_engine)))?;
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
        let rt = build_shared_kv_tier_runtime(&args, &family, &mut cache)?
            .expect("HostDdr5 runtime");
        let mstats = rt.mark_vault_stats().expect("HostDdr5 mark stats");
        assert!(
            mstats.capacity_slots > 40,
            "HostDdr5 16 MiB vault must scale mark capacity past old 40 cap (got {})",
            mstats.capacity_slots
        );
        let report = verify_startup_allocation_receipts(
            &rt,
            &cache,
            &[0],
            quota - (quota - mstats.budget_bytes) % (LATENT_PAGE_BYTES + INDEX_PAGE_BYTES) as u64,
            quota,
        )?;
        assert!(report.pinned_chunk_bytes <= quota);
        assert!(report.pinned_chunk_count >= 2);
        // 1-byte drift fails closed!
        assert!(
            verify_startup_allocation_receipts(
                &rt,
                &cache,
                &[0],
                report.pinned_chunk_bytes + 1,
                quota,
            )
            .is_err(),
            "1-byte pinned receipt drift must fail closed"
        );
        assert!(
            verify_startup_allocation_receipts(
                &rt,
                &cache,
                &[0],
                report.pinned_chunk_bytes,
                report.pinned_chunk_bytes - 1,
            )
            .is_err(),
            "quota overrun must fail closed"
        );
    }

    // 2. Spark-only mode (`KV_TIER=spark`) with large 64 MiB `HOST_CACHE_BYTES` and 8 MiB Spark
    //    vault: verifies BOTH `auto` (proportional `DEFAULT_MARK_SIZING_TOKENS=2048` cap, NOT
    //    64 MiB!) AND explicit `HOST_CACHE_BYTES` (no premature 2048/4096-token cap; honors
    //    explicit budget up to physical `min_tokens` ceiling), with exact startup pinned
    //    receipt reconciliation (`other_bytes == 0`) in every case!
    {
        let spark_arena_bytes = 4 * REMOTE_ARENA_THP_BYTES; // 8 MiB per rank
        let auto_host_quota = 64u64 << 20;
        let kv_base = kv_aligned_base;
        let page_bytes = (LATENT_PAGE_BYTES + INDEX_PAGE_BYTES) as u64;
        let expected_spark_units = (2 * spark_arena_bytes as u64) / page_bytes;

        for (label, host_quota, explicit, min_tokens) in [
            ("auto", auto_host_quota, false, 512usize),
            ("explicit_intermediate", 160 * 1024u64, true, 512usize),
            ("explicit_full", auto_host_quota, true, 512usize),
        ] {
            let (mut engine, _mem, _failures) = make_mock_cluster_with_retained(
                2,
                spark_arena_bytes,
                &[(kv_base, POOL_PAGES * PAGE_STRIDE, 0, true)],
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
            let mut rt = build_spark_kv_tier_runtime_with_engine(
                KvTierMode::Spark,
                &library,
                &family,
                engine,
                None,
                0,
                0,
                None,
                "test_1x2",
                "fp8",
            )?
            .expect("Spark runtime");
            let spark_units = (rt.stats_snapshot().accounting.exclusive_vault_units as u64)
                .max(expected_spark_units);
            let effective_mark_quota = size_spark_mark_budget(
                host_quota,
                spark_units,
                PAGE_ROWS as u16,
                cache.min_tokens(),
                MARK_BYTES,
                cache.max_entries(),
                explicit,
            )?;
            let mark_cuda =
                CudaCopyEngine::registered_owned(&library, vec![Rc::clone(&mark_alloc)])?;
            let mv = OwnedCudaMarkSideVault::new(mark_cuda, MARK_BYTES, effective_mark_quota)?;
            let expected_pinned = mv.total_pinned_bytes();
            rt = rt.with_mark_vault(Box::new(mv));

            let mstats = rt.mark_vault_stats().expect("Spark mark stats");
            let auto_slots = (spark_units / (DEFAULT_MARK_SIZING_TOKENS / PAGE_ROWS as u64)) as u32;
            let hard_cap_slots = (spark_units / (min_tokens as u64 / PAGE_ROWS as u64)) as u32;
            match label {
                "auto" => {
                    assert_eq!(mstats.capacity_slots, auto_slots);
                    assert!(
                        mstats.budget_bytes < auto_host_quota / 16,
                        "KV_TIER=spark auto must NOT pin full 64 MiB HOST_CACHE_BYTES for marks (got {} B)",
                        mstats.budget_bytes
                    );
                }
                "explicit_intermediate" => {
                    assert_eq!(
                        mstats.capacity_slots,
                        (host_quota / MARK_BYTES as u64) as u32
                    );
                    assert!(mstats.capacity_slots > auto_slots);
                    assert!(mstats.capacity_slots < hard_cap_slots);
                }
                "explicit_full" => {
                    assert_eq!(mstats.capacity_slots, hard_cap_slots);
                    assert!(mstats.capacity_slots > auto_slots);
                }
                _ => unreachable!(),
            }
            let report = verify_startup_allocation_receipts(
                &rt,
                &cache,
                &[0],
                expected_pinned,
                effective_mark_quota,
            )?;
            assert_eq!(report.pinned_chunk_bytes, expected_pinned);
            assert!(report.pinned_chunk_count >= 1);
            assert!(
                verify_startup_allocation_receipts(
                    &rt,
                    &cache,
                    &[0],
                    expected_pinned + 1,
                    host_quota,
                )
                .is_err(),
                "Spark mark receipt drift must fail closed ({label})"
            );
            let _ = rt.shutdown(&mut cache, &family, Vec::new())?;
        }
    }

    // 3. SparkDdr5 mode: scales marks past 40 AND startup receipts count the shared
    //    `Rc<RefCell<CudaCopyEngine>>` chunks ONCE with zero double-counting!
    {
        let spark_arena_bytes = 4 * REMOTE_ARENA_THP_BYTES;
        let fb_quota = 16u64 << 20;
        let kv_base = kv_aligned_base;
        let (mut engine, _mem, _failures) = make_mock_cluster_with_retained(
            2,
            spark_arena_bytes,
            &[(kv_base, POOL_PAGES * PAGE_STRIDE, 0, true)],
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
        let mapper = PrefixFamilyPageMapper::from_family_with_devices(&family, |r| {
            fb_cuda
                .device_id_for_range(r)
                .map_err(|e| KvPagingError::Rejected(format!("{e:#}")))
        })?;
        let components = mapper.component_specs();
        let page_bytes = mapper.page_bytes();
        let spark_units = (2 * spark_arena_bytes as u64) / page_bytes as u64;
        let desired_marks = desired_mark_slots_for_host_budget(
            fb_quota,
            spark_units,
            PAGE_ROWS as u16,
            cache.min_tokens(),
            page_bytes,
            MARK_BYTES,
            cache.max_entries(),
        );
        let (kv_quota, mark_quota) =
            partition_host_budget_with_marks(fb_quota, page_bytes, MARK_BYTES, desired_marks)?;
        let shared_cuda = Rc::new(RefCell::new(fb_cuda));
        let fb_vault = super::serve::RcCudaPrefixHostVault::new_unreserved(
            Rc::clone(&shared_cuda),
            &components,
            page_bytes,
            kv_quota,
        )?;
        let mv = super::marks::RcCudaMarkSideVault::new_unreserved(
            Rc::clone(&shared_cuda),
            MARK_BYTES,
            mark_quota,
        )?;
        let expected_pinned = fb_vault.total_pinned_bytes() + mv.total_pinned_bytes();
        shared_cuda
            .borrow_mut()
            .chunks_reserved(fb_vault.chunk_count() + mv.chunk_count())?;

        let mut rt = build_spark_kv_tier_runtime_with_engine(
            KvTierMode::SparkDdr5,
            &library,
            &family,
            engine,
            Some(Box::new(fb_vault)),
            0,
            0,
            None,
            "test_1x2",
            "fp8",
        )?
        .expect("SparkDdr5 runtime")
        .with_mark_vault(Box::new(mv));

        let mstats = rt.mark_vault_stats().expect("SparkDdr5 mark stats");
        assert!(
            mstats.capacity_slots > 40,
            "SparkDdr5 must scale mark capacity past old 40 cap (got {})",
            mstats.capacity_slots
        );
        // Shared Rc<RefCell<CudaCopyEngine>> must report combined chunks ONCE (zero double-count)!
        let report =
            verify_startup_allocation_receipts(&rt, &cache, &[0], expected_pinned, fb_quota)?;
        assert_eq!(report.pinned_chunk_bytes, expected_pinned);
        assert!(report.pinned_chunk_bytes <= fb_quota);
        let _ = rt.shutdown(&mut cache, &family, Vec::new())?;
    }

    Ok(())
}
