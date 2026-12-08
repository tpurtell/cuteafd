//! A bounded host cache of table rows, filled as early as their ids are known
//! and read by the gathers that fill the pinned upload staging.
//!
//! Rows live in one fixed anonymous mapping of `capacity` slots. A short mutex
//! guards the index and slot metadata only: callers reserve under it, read or
//! copy row bytes outside it, then publish. Every operation is O(1) per row.
//!
//! - A slot is `Filling` from its reservation until its single filler
//!   publishes it (`Ready`) or drops without publishing (`Failed`, which wakes
//!   waiters so they read the row themselves).
//! - Pins keep a slot from eviction. Every pinned slot is charged to one class
//!   (prefill look-ahead and gathers, or decode); a class reserves new slots
//!   only below its share, and the shares sum to the capacity, so the prefill
//!   look-ahead can never take the decode share. Pinning a slot that already
//!   holds the row needs no new capacity and is always allowed.
//! - Unpinned `Ready` slots form one list, evicted from the head. A slot joins
//!   at the tail when it is published or its last pin drops, so eviction takes
//!   the row least recently added or re-added.
use super::{invalid, ResidentBytes, Result, TableStats};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

const NIL: u32 = u32::MAX;

/// Who a pin is charged to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowClass { Prefill = 0, Decode = 1 }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State { Free, Filling, Ready, Failed }

#[derive(Clone, Copy)]
struct Slot { row: u64, state: State, pins: [u32; 2], owner: u8, prev: u32, next: u32, listed: bool, dma_held: bool }

const _: () = assert!(std::mem::size_of::<Slot>() == 32);

/// Row ids are already hash values; one multiply spreads their high bits.
#[derive(Default)]
struct RowHasher(u64);
impl Hasher for RowHasher {
    fn finish(&self) -> u64 { self.0 }
    fn write(&mut self, bytes: &[u8]) { for &b in bytes { self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x9E37_79B9_7F4A_7C15); } }
    fn write_u64(&mut self, value: u64) { self.0 = value.wrapping_mul(0x9E37_79B9_7F4A_7C15); }
    fn write_u32(&mut self, value: u32) { self.write_u64(u64::from(value)); }
}
type SlotSet = std::collections::HashSet<u32, BuildHasherDefault<RowHasher>>;

struct Inner {
    index: HashMap<u64, u32, BuildHasherDefault<RowHasher>>,
    slots: Vec<Slot>,
    free: Vec<u32>,
    head: u32,
    tail: u32,
    /// Pinned slots charged to each class.
    held: [usize; 2],
    /// Slots currently owned by a live [`DmaHold`] (in-flight RDMA READ landing).
    dma_held_count: usize,
    /// Unpinned `Failed` slots quarantined until their [`DmaHold`] drops after CQE or `#408` drain.
    dma_quarantined: usize,
}

/// What a reserving caller does with one requested row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lookup {
    /// Published: copy it now.
    Ready(u32),
    /// Another filler owns it: wait for it, then copy (or read it on failure).
    Wait(u32),
    /// Reserved for this caller: read it, then publish it.
    Fill(u32),
    /// The class's share is full: read it privately, not cached.
    Uncached,
}

pub struct RowCache {
    width: usize,
    capacity: usize,
    shares: [usize; 2],
    bytes: ResidentBytes,
    inner: Mutex<Inner>,
    published: Condvar,
    stats: Arc<TableStats>,
    #[cfg(test)]
    lock_acquisitions: std::sync::atomic::AtomicUsize,
}

// SAFETY: slot bytes are written only by the single owner of a `Filling` slot
// (CPU write or one-sided RDMA READ under a `DmaHold`) and read only through pins
// of `Ready` slots, which are never reassigned while pinned or DMA-held; the mutex
// orders publication before every read.
unsafe impl Sync for RowCache {}

impl RowCache {
    /// Host bytes a cache of `capacity` slots of `width` holds: rows plus index and slot metadata.
    pub fn host_bytes_for_capacity(width: usize, capacity: usize) -> usize {
        capacity * width + capacity * (std::mem::size_of::<Slot>() + 4) + capacity * 2 * 17
    }

    /// Host bytes a cache of these shares (`capacity == shares[0] + shares[1]`) holds:
    /// rows plus index and slot metadata.
    pub fn host_bytes(width: usize, shares: [usize; 2]) -> usize {
        Self::host_bytes_for_capacity(width, shares[0] + shares[1])
    }

    /// Host bytes a 2 MiB THP-backed cache of `capacity` slots holds: 2 MiB-aligned row backing
    /// plus index and slot metadata (RFC #425 R2 §2, §4c, I6).
    pub fn host_bytes_thp(width: usize, capacity: usize) -> usize {
        let thp = cuteafd_core::remote_arena::REMOTE_ARENA_THP_BYTES;
        let raw_data = capacity * width;
        let aligned_data = raw_data.div_ceil(thp) * thp;
        aligned_data + capacity * (std::mem::size_of::<Slot>() + 4) + capacity * 2 * 17
    }

    /// `shares` are the prefill and decode slot counts (`capacity == shares[0] + shares[1]`);
    /// `stats` receives the cache counters.
    pub fn new(width: usize, shares: [usize; 2], stats: Arc<TableStats>) -> Result<Arc<Self>> {
        let capacity = shares[0].checked_add(shares[1]).ok_or_else(|| invalid("row cache size overflow"))?;
        Self::with_capacity(width, capacity, shares, stats)
    }

    /// Builds a cache with explicit `capacity >= shares[0] + shares[1]` on plain anonymous memory
    /// (RFC #425 R2 §4c).
    pub fn with_capacity(width: usize, capacity: usize, shares: [usize; 2], stats: Arc<TableStats>) -> Result<Arc<Self>> {
        let data_bytes = Self::validate_geometry(width, capacity, shares)?;
        let bytes = ResidentBytes::new(data_bytes)?;
        Ok(Self::from_backing(width, capacity, shares, bytes, stats))
    }

    /// Opt-in best-effort 2 MiB THP-backed `RowCache` for RDMA-registered coordinator Remote
    /// Engram landings (RFC #425 R2 §4c, I6). Uses `MADV_HUGEPAGE` + best-effort `MADV_COLLAPSE`
    /// with clean 4 KiB fallback on fragmented hosts while preserving 2 MiB alignment,
    /// `MADV_DONTFORK`, `RLIMIT_MEMLOCK` admission, and exact `memory_ledger` accounting.
    pub fn with_thp_backing(
        width: usize,
        capacity: usize,
        shares: [usize; 2],
        stats: Arc<TableStats>,
        tag: cuteafd_ffi::memory_ledger::Tag,
    ) -> Result<Arc<Self>> {
        let data_bytes = Self::validate_geometry(width, capacity, shares)?;
        let bytes = ResidentBytes::new_thp(data_bytes, tag)?;
        Ok(Self::from_backing(width, capacity, shares, bytes, stats))
    }

    /// Opt-in best-effort 2 MiB THP-backed `RowCache` with an injectable [`ThpSystem`] probe for
    /// deterministic CPU tests.
    pub fn with_thp_backing_system(
        width: usize,
        capacity: usize,
        shares: [usize; 2],
        stats: Arc<TableStats>,
        tag: cuteafd_ffi::memory_ledger::Tag,
        sys: &dyn cuteafd_ffi::thp_arena::ThpSystem,
    ) -> Result<Arc<Self>> {
        let data_bytes = Self::validate_geometry(width, capacity, shares)?;
        let bytes = ResidentBytes::new_thp_with_system(data_bytes, tag, sys)?;
        Ok(Self::from_backing(width, capacity, shares, bytes, stats))
    }

    fn validate_geometry(width: usize, capacity: usize, shares: [usize; 2]) -> Result<usize> {
        let min_capacity = shares[0].checked_add(shares[1]).ok_or_else(|| invalid("row cache size overflow"))?;
        if width == 0 || shares.contains(&0) || capacity < min_capacity || capacity >= NIL as usize {
            return Err(invalid("invalid row cache geometry"));
        }
        capacity.checked_mul(width).ok_or_else(|| invalid("row cache size overflow"))
    }

    fn from_backing(
        width: usize,
        capacity: usize,
        shares: [usize; 2],
        bytes: ResidentBytes,
        stats: Arc<TableStats>,
    ) -> Arc<Self> {
        let empty = Slot { row: 0, state: State::Free, pins: [0; 2], owner: 0, prev: NIL, next: NIL, listed: false, dma_held: false };
        let mut index = HashMap::with_capacity_and_hasher(capacity, Default::default());
        index.reserve(capacity);
        let inner = Inner {
            index,
            slots: vec![empty; capacity],
            free: (0..capacity as u32).rev().collect(),
            head: NIL,
            tail: NIL,
            held: [0; 2],
            dma_held_count: 0,
            dma_quarantined: 0,
        };
        Arc::new(Self {
            width,
            capacity,
            shares,
            bytes,
            inner: Mutex::new(inner),
            published: Condvar::new(),
            stats,
            #[cfg(test)]
            lock_acquisitions: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// Extents of the *constructed* row-cache backings, not RSS/working-set
    /// measurements. HashMap occupancy does not expose its allocator extent;
    /// anonymous mmap reservation does not establish physical commitment.
    pub fn diagnostic_backing_extents(&self) -> serde_json::Value {
        let inner = self.lock();
        serde_json::json!({
            "anonymous_mmap_extent_bytes": self.bytes.backing_len(),
            "slot_vec_capacity_bytes": inner.slots.capacity().checked_mul(std::mem::size_of::<Slot>()),
            "free_vec_capacity_bytes": inner.free.capacity().checked_mul(std::mem::size_of::<u32>()),
            "hash_index_capacity_entries": inner.index.capacity(),
            "hash_index_backing_bytes": null,
            "physical_commit_bytes": null,
            "thp_backed": self.bytes.is_thp(),
            "rdma_arena_backed": self.bytes.is_arena_backed(),
        })
    }

    pub fn width(&self) -> usize { self.width }
    /// Base pointer of the contiguous slot backing (`base + slot * width`), for RDMA MR registration.
    pub fn backing_ptr(&self) -> *mut u8 { self.bytes.as_mut_ptr_raw() }
    /// Total allocated byte extent of the slot backing (2 MiB-aligned when arena-backed).
    pub fn backing_bytes(&self) -> usize { self.bytes.backing_len() }
    /// Logical byte extent (`capacity * width`).
    pub fn logical_bytes(&self) -> usize { self.bytes.len() }
    /// True when backed by certified 100% 2 MiB transparent huge pages (`ThpHostArena`).
    pub fn is_thp(&self) -> bool { self.bytes.is_thp() }
    /// True when backed by a guard-isolated `MADV_DONTFORK` `ThpHostArena` (either certified
    /// 2 MiB THP or clean 4 KiB fallback on a fragmented coordinator host).
    pub fn is_rdma_arena_backed(&self) -> bool { self.bytes.is_arena_backed() }
    /// Updates `ThpHostArena` MR registration accounting when the backing is registered/deregistered.
    pub fn set_mr_registered(&self, registered: bool) { self.bytes.set_mr_registered(registered); }
    /// Byte offset of `slot` from [`Self::backing_ptr`].
    pub fn slot_offset(&self, slot: u32) -> usize { slot as usize * self.width }
    /// Count of slots currently held by a live [`DmaHold`].
    pub fn dma_held_slots(&self) -> usize { self.lock().dma_held_count }
    /// Count of unpinned `Failed` slots currently quarantined waiting for their [`DmaHold`] to drop.
    pub fn dma_quarantined_slots(&self) -> usize { self.lock().dma_quarantined }
    /// New slots `class` could reserve now.
    pub fn room(&self, class: RowClass) -> usize {
        let inner = self.lock();
        let c = class as usize;
        let unavailable = inner.held[0] + inner.held[1] + inner.dma_quarantined;
        self.shares[c].saturating_sub(inner.held[c]).min(self.capacity.saturating_sub(unavailable))
    }
    pub fn capacity(&self) -> usize { self.capacity }
    /// Slots `class` may hold.
    pub fn share(&self, class: RowClass) -> usize { self.shares[class as usize] }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        #[cfg(test)]
        self.lock_acquisitions.fetch_add(1, Ordering::Relaxed);
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Pin every row in `rows` (distinct) for `class`, reserving absent ones
    /// while the class's share allows. The returned lookups follow `rows`.
    pub fn acquire(self: &Arc<Self>, rows: &[u64], class: RowClass) -> (Pins, Vec<Lookup>) {
        let mut pins = Pins { cache: Arc::clone(self), class, slots: Vec::with_capacity(rows.len()),
            filling: SlotSet::default(), dma_ever_held: false };
        let mut lookups = Vec::with_capacity(rows.len());
        let (mut hits, mut waits, mut denied, mut evicted) = (0u64, 0u64, 0u64, 0u64);
        // Bounded critical sections: other fillers publish between chunks.
        for chunk in rows.chunks(2048) {
            let mut inner = self.lock();
            for &row in chunk {
                let lookup = match inner.index.get(&row).copied() {
                    Some(slot) => {
                        inner.pin(slot, class);
                        pins.slots.push(slot);
                        match inner.slots[slot as usize].state {
                            State::Ready => { hits += 1; Lookup::Ready(slot) },
                            _ => { waits += 1; Lookup::Wait(slot) },
                        }
                    }
                    None => match inner.reserve(row, class, self.capacity, self.shares, &mut evicted) {
                        Some(slot) => { pins.slots.push(slot); pins.filling.insert(slot); Lookup::Fill(slot) },
                        None => { denied += 1; Lookup::Uncached },
                    },
                };
                lookups.push(lookup);
            }
        }
        let stats = &self.stats;
        stats.distinct_rows.fetch_add(rows.len() as u64, Ordering::Relaxed);
        stats.cache_hit_rows.fetch_add(hits, Ordering::Relaxed);
        stats.cache_wait_rows.fetch_add(waits, Ordering::Relaxed);
        stats.cache_denied_rows.fetch_add(denied, Ordering::Relaxed);
        stats.cache_evictions.fetch_add(evicted, Ordering::Relaxed);
        (pins, lookups)
    }

    /// `acquire` for a DEMAND gather: the same lookups, plus the demand-only
    /// counters so `demand_hit_rows / demand_rows` is a rate over demand alone.
    pub fn acquire_demand(self: &Arc<Self>, rows: &[u64], class: RowClass) -> (Pins, Vec<Lookup>) {
        let (pins, lookups) = self.acquire(rows, class);
        let hits = lookups.iter().filter(|lookup| matches!(lookup, Lookup::Ready(_))).count();
        self.stats.record_demand(rows.len(), hits);
        (pins, lookups)
    }

    /// # Safety
    /// The caller holds a pin on `slot`, which is `Ready`.
    unsafe fn row(&self, slot: u32) -> &[u8] {
        // SAFETY: slot < capacity; a pinned Ready slot is never written again.
        unsafe { std::slice::from_raw_parts(self.bytes.as_mut_ptr_raw().add(slot as usize * self.width), self.width) }
    }

    /// # Safety
    /// The caller is the single filler of the `Filling` slot `slot`.
    unsafe fn write(&self, slot: u32, parts: &[&[u8]]) {
        let mut at = slot as usize * self.width;
        for part in parts {
            // SAFETY: the parts total `width` bytes (checked by the caller) inside
            // this slot, which no reader touches before publication.
            unsafe { std::ptr::copy_nonoverlapping(part.as_ptr(), self.bytes.as_mut_ptr_raw().add(at), part.len()) };
            at += part.len();
        }
    }
}

impl Inner {
    fn unlink(&mut self, slot: u32) {
        let Slot { prev, next, listed, .. } = self.slots[slot as usize];
        if !listed { return; }
        if prev == NIL { self.head = next; } else { self.slots[prev as usize].next = next; }
        if next == NIL { self.tail = prev; } else { self.slots[next as usize].prev = prev; }
        let entry = &mut self.slots[slot as usize];
        (entry.prev, entry.next, entry.listed) = (NIL, NIL, false);
    }
    fn push_tail(&mut self, slot: u32) {
        let tail = self.tail;
        {
            let entry = &mut self.slots[slot as usize];
            (entry.prev, entry.next, entry.listed) = (tail, NIL, true);
        }
        if tail == NIL { self.head = slot; } else { self.slots[tail as usize].next = slot; }
        self.tail = slot;
    }
    fn pin(&mut self, slot: u32, class: RowClass) {
        let c = class as usize;
        let entry = &mut self.slots[slot as usize];
        if entry.pins == [0, 0] {
            entry.owner = class as u8;
            self.held[c] += 1;
            self.unlink(slot);
        }
        self.slots[slot as usize].pins[c] += 1;
    }
    /// Charge a new slot to `class` when its share and the available capacity allow.
    fn reserve(&mut self, row: u64, class: RowClass, capacity: usize, shares: [usize; 2], evicted: &mut u64) -> Option<u32> {
        let c = class as usize;
        if self.held[c] >= shares[c] || self.held[0] + self.held[1] + self.dma_quarantined >= capacity { return None; }
        let slot = match self.free.pop() {
            Some(slot) => slot,
            None => {
                // Every unpinned slot that is neither free nor DMA-quarantined is Ready and listed.
                let victim = self.head;
                debug_assert_ne!(victim, NIL, "an unpinned slot exists below capacity");
                if victim == NIL { return None; }
                self.unlink(victim);
                let old = self.slots[victim as usize].row;
                self.index.remove(&old);
                *evicted += 1;
                victim
            }
        };
        debug_assert!(!self.slots[slot as usize].dma_held, "reusing a DMA-held slot");
        self.index.insert(row, slot);
        self.slots[slot as usize] = Slot { row, state: State::Filling, pins: [0; 2], owner: class as u8,
            prev: NIL, next: NIL, listed: false, dma_held: false };
        self.pin(slot, class);
        Some(slot)
    }
    /// Drop one pin of `class`; the slot's charge moves to the other class
    /// while it still pins, and the slot becomes evictable (or free / DMA-quarantined) at zero.
    fn unpin(&mut self, slot: u32, class: RowClass) {
        let c = class as usize;
        let entry = &mut self.slots[slot as usize];
        debug_assert!(entry.pins[c] > 0);
        entry.pins[c] -= 1;
        if entry.pins[c] > 0 || entry.owner as usize != c { return; }
        let other = 1 - c;
        self.held[c] -= 1;
        if entry.pins[other] > 0 {
            entry.owner = other as u8;
            self.held[other] += 1;
            return;
        }
        match entry.state {
            State::Ready => self.push_tail(slot),
            State::Failed | State::Free => {
                if entry.dma_held {
                    // RFC #425 R2 B1 & §4c: keep failed slot unreusable until `DmaHold::drop`
                    // proves DMA quiescence (CQE completion or `#408` drain).
                    entry.state = State::Failed;
                    self.dma_quarantined += 1;
                } else {
                    entry.state = State::Free;
                    self.free.push(slot);
                }
            }
            State::Filling => unreachable!("a filling slot keeps its filler's pin"),
        }
    }
}

/// DMA lifetime guard for `RowCache` slots receiving direct one-sided RDMA READs
/// (`base + slot * width`, RFC #425 R2 B1 & §4c).
///
/// Implements `Send + 'static` so it passes straight into `RemoteArenaEngine::submit` as a
/// `TransferHold` (`Box<dyn Send>`). If the caller drops [`Pins`] while DMA is still in flight,
/// `Pins::drop` marks these slots `Failed` and unindexes them (waking waiters immediately)
/// WITHOUT returning them to `free`; only `DmaHold::drop` (after CQE or `#408` drain) frees them.
pub struct DmaHold {
    cache: Arc<RowCache>,
    slots: Vec<u32>,
}

impl DmaHold {
    pub fn slots(&self) -> &[u32] { &self.slots }
    pub fn cache(&self) -> &Arc<RowCache> { &self.cache }
    pub fn slot_offset(&self, slot: u32) -> usize { self.cache.slot_offset(slot) }
}

impl Drop for DmaHold {
    fn drop(&mut self) {
        if self.slots.is_empty() { return; }
        let mut guard = self.cache.lock();
        let inner = &mut *guard;
        for &slot in &self.slots {
            let entry = &mut inner.slots[slot as usize];
            debug_assert!(entry.dma_held, "DmaHold released slot {slot} that was not dma_held");
            entry.dma_held = false;
            let free_now = entry.pins == [0, 0] && matches!(entry.state, State::Failed | State::Free);
            if free_now {
                entry.state = State::Free;
            }
            inner.dma_held_count -= 1;
            if free_now {
                debug_assert!(inner.dma_quarantined > 0);
                inner.dma_quarantined -= 1;
                inner.free.push(slot);
            }
        }
    }
}

/// One caller's pins (and the slots it must fill). Dropping it fails every
/// reserved slot it did not publish, waking their waiters, then unpins.
pub struct Pins {
    cache: Arc<RowCache>,
    class: RowClass,
    slots: Vec<u32>,
    filling: SlotSet,
    /// True once `hold_for_dma` has ever been called on this `Pins`. Because only the single
    /// filler `Pins` can set `slot.dma_held = true` for slots in `self.filling`, `false` proves
    /// zero slots in `self.filling` are DMA-held without taking the cache mutex on the hot path.
    dma_ever_held: bool,
}

impl Pins {
    pub fn class(&self) -> RowClass { self.class }

    /// Acquire a [`DmaHold`] over reserved `Filling` slots before posting one-sided RDMA READs
    /// into `base + slot * width` (RFC #425 R2 B1 & §4c).
    pub fn hold_for_dma(&mut self, slots: &[u32]) -> Result<DmaHold> {
        if slots.is_empty() {
            return Ok(DmaHold { cache: Arc::clone(&self.cache), slots: Vec::new() });
        }
        let mut seen = SlotSet::default();
        seen.reserve(slots.len());
        let mut inner = self.cache.lock();
        for &slot in slots {
            if !self.filling.contains(&slot) {
                return Err(invalid("holding an unreserved row slot for DMA"));
            }
            if !seen.insert(slot) {
                return Err(invalid("duplicate row slot in DMA hold"));
            }
            if inner.slots[slot as usize].dma_held {
                return Err(invalid("row slot already held for DMA"));
            }
        }
        for &slot in slots {
            inner.slots[slot as usize].dma_held = true;
            inner.dma_held_count += 1;
        }
        self.dma_ever_held = true;
        Ok(DmaHold { cache: Arc::clone(&self.cache), slots: slots.to_vec() })
    }

    /// True if `slot` currently has an active [`DmaHold`].
    pub fn is_dma_held(&self, slot: u32) -> bool {
        self.cache.lock().slots.get(slot as usize).is_some_and(|s| s.dma_held)
    }

    /// Flip reserved slots whose bytes were landed directly via DMA (`base + slot * width`)
    /// from `Filling` to `Ready` with zero copying (RFC #425 R2 §4c).
    ///
    /// Fails closed if any slot is unreserved, duplicated, or still has an active [`DmaHold`].
    pub fn publish_landed(&mut self, slots: &[u32]) -> Result<usize> {
        if slots.is_empty() { return Ok(0); }
        let mut seen = SlotSet::default();
        seen.reserve(slots.len());
        {
            let mut inner = self.cache.lock();
            for &slot in slots {
                if !self.filling.contains(&slot) {
                    return Err(invalid("publishing an unreserved landed row"));
                }
                if !seen.insert(slot) {
                    return Err(invalid("duplicate row slot in publish_landed"));
                }
                if inner.slots[slot as usize].dma_held {
                    return Err(invalid("cannot publish row slot while DmaHold is still active"));
                }
            }
            for &slot in slots {
                inner.slots[slot as usize].state = State::Ready;
            }
        }
        for &slot in slots { self.filling.remove(&slot); }
        self.cache.published.notify_all();
        Ok(slots.len())
    }

    /// Write a reserved slot's row (`parts` total the cache width) and publish it under one lock
    /// on the non-DMA hot path (or one pre-check + one publish lock if this `Pins` held a `DmaHold`).
    pub fn publish(&mut self, slot: u32, parts: &[&[u8]]) -> Result<()> {
        if !self.filling.contains(&slot) { return Err(invalid("publishing an unreserved row")); }
        if parts.iter().map(|p| p.len()).sum::<usize>() != self.cache.width {
            return Err(invalid("published row width differs from the cache"));
        }
        if self.dma_ever_held && self.cache.lock().slots[slot as usize].dma_held {
            return Err(invalid("cannot CPU-publish row slot while DmaHold is still active"));
        }
        // SAFETY: `slot` is reserved by these pins, not DMA-held, and not yet published.
        unsafe { self.cache.write(slot, parts) };
        {
            let mut inner = self.cache.lock();
            debug_assert!(!inner.slots[slot as usize].dma_held, "cannot CPU-publish a DMA-held row slot");
            inner.slots[slot as usize].state = State::Ready;
        }
        self.filling.remove(&slot);
        self.cache.published.notify_all();
        Ok(())
    }

    /// Publish many reserved slots under one lock (rows written first).
    ///
    /// On the non-DMA hot path (`!self.dma_ever_held`), writes every row outside the lock and
    /// acquires the cache mutex strictly once to publish the entire batch. If this `Pins` ever
    /// acquired a [`DmaHold`], validates all slots' `filling`, width, and `!dma_held` under a
    /// single locked pre-pass before writing any bytes, then publishes under one final lock.
    pub fn publish_all<'a>(&mut self, rows: impl Iterator<Item = (u32, [&'a [u8]; 2])>) -> Result<usize> {
        let mut written = Vec::new();
        if self.dma_ever_held {
            let rows: Vec<_> = rows.collect();
            if rows.is_empty() { return Ok(0); }
            {
                let inner = self.cache.lock();
                for &(slot, parts) in &rows {
                    if !self.filling.contains(&slot) { return Err(invalid("publishing an unreserved row")); }
                    if parts[0].len() + parts[1].len() != self.cache.width {
                        return Err(invalid("published row width differs from the cache"));
                    }
                    if inner.slots[slot as usize].dma_held {
                        return Err(invalid("cannot CPU-publish row slot while DmaHold is still active"));
                    }
                }
            }
            written.reserve(rows.len());
            for (slot, parts) in rows {
                // SAFETY: `slot` is reserved by these pins, verified `!dma_held`, and not yet published.
                unsafe { self.cache.write(slot, &parts) };
                written.push(slot);
            }
        } else {
            for (slot, parts) in rows {
                if !self.filling.contains(&slot) { return Err(invalid("publishing an unreserved row")); }
                if parts[0].len() + parts[1].len() != self.cache.width {
                    return Err(invalid("published row width differs from the cache"));
                }
                // SAFETY: `slot` is reserved by these pins, never DMA-held, and not yet published.
                unsafe { self.cache.write(slot, &parts) };
                written.push(slot);
            }
            if written.is_empty() { return Ok(0); }
        }
        {
            let mut inner = self.cache.lock();
            for &slot in &written {
                debug_assert!(!inner.slots[slot as usize].dma_held, "cannot CPU-publish a DMA-held row slot");
                inner.slots[slot as usize].state = State::Ready;
            }
        }
        for slot in &written { self.filling.remove(slot); }
        self.cache.published.notify_all();
        Ok(written.len())
    }

    /// Wait until `slot` (pinned here) is published; false when its filler failed.
    pub fn wait(&self, slot: u32) -> bool {
        let mut inner = self.cache.lock();
        loop {
            match inner.slots[slot as usize].state {
                State::Ready => return true,
                State::Failed | State::Free => return false,
                State::Filling => inner = self.cache.published.wait(inner).unwrap_or_else(|p| p.into_inner()),
            }
        }
    }

    /// No pinned row is still being filled (each is published, or its filler failed).
    pub fn settled(&self) -> bool {
        let inner = self.cache.lock();
        self.slots.iter().all(|&slot| inner.slots[slot as usize].state != State::Filling)
    }

    /// A published row pinned here.
    pub fn row(&self, slot: u32) -> &[u8] {
        debug_assert!(self.slots.contains(&slot));
        // SAFETY: pinned by `self`; callers read only slots reported or waited Ready.
        unsafe { self.cache.row(slot) }
    }
}

impl Drop for Pins {
    fn drop(&mut self) {
        let mut inner = self.cache.lock();
        for &slot in &self.filling {
            let entry = &mut inner.slots[slot as usize];
            entry.state = State::Failed;
            let row = entry.row;
            if inner.index.get(&row) == Some(&slot) { inner.index.remove(&row); }
        }
        for &slot in &self.slots { inner.unpin(slot, self.class); }
        drop(inner);
        if !self.filling.is_empty() { self.cache.published.notify_all(); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cache(shares: [usize; 2]) -> Arc<RowCache> {
        RowCache::new(4, shares, Arc::new(TableStats::default())).unwrap()
    }
    fn fill(pins: &mut Pins, lookups: &[Lookup], rows: &[u64]) {
        for (lookup, &row) in lookups.iter().zip(rows) {
            if let Lookup::Fill(slot) = *lookup { pins.publish(slot, &[&(row as u32).to_le_bytes()]).unwrap(); }
        }
    }

    #[test]
    fn qwen4_ple_backing_extents_are_actual_not_physical_claims() {
        let cache = cache([3, 1]);
        let report = cache.diagnostic_backing_extents();
        let inner = cache.lock();
        assert_eq!(report["anonymous_mmap_extent_bytes"], cache.bytes.len());
        assert_eq!(report["slot_vec_capacity_bytes"], inner.slots.capacity()*std::mem::size_of::<Slot>());
        assert_eq!(report["free_vec_capacity_bytes"], inner.free.capacity()*std::mem::size_of::<u32>());
        assert_eq!(report["hash_index_capacity_entries"],inner.index.capacity());
        assert!(report["hash_index_backing_bytes"].is_null());
        assert!(report["physical_commit_bytes"].is_null());
    }

    #[test]
    fn reserve_publish_hit_and_evict_least_recently_added() {
        let cache = cache([3, 1]);
        let (mut a, lookups) = cache.acquire(&[10, 11, 12], RowClass::Prefill);
        assert!(lookups.iter().all(|l| matches!(l, Lookup::Fill(_))));
        fill(&mut a, &lookups, &[10, 11, 12]);
        // The prefill share is full while pinned: a fourth row is uncached.
        let (b, more) = cache.acquire(&[13], RowClass::Prefill);
        assert_eq!(more, [Lookup::Uncached]);
        drop(b);
        drop(a);
        // A repeat hits; re-adding 10 moves it behind 11 and 12.
        let (again, hits) = cache.acquire(&[10], RowClass::Prefill);
        let Lookup::Ready(slot) = hits[0] else { panic!("expected a hit") };
        assert_eq!(again.row(slot), 10u32.to_le_bytes());
        drop(again);
        let (mut c, new) = cache.acquire(&[20, 21], RowClass::Prefill);
        fill(&mut c, &new, &[20, 21]);
        drop(c);
        let (d, probe) = cache.acquire(&[10, 11, 12], RowClass::Prefill);
        assert!(matches!(probe[0], Lookup::Ready(_)), "10 was re-added last and survives");
        assert_eq!(&probe[1..], [Lookup::Fill(probe_slot(&probe[1])), Lookup::Fill(probe_slot(&probe[2]))]);
        drop(d);
        // 21 evicted 11; then 11 evicted 12 and 12 evicted 20 (10 stays pinned).
        assert_eq!(cache.stats.cache_evictions.load(Ordering::Relaxed), 3);
    }
    fn probe_slot(lookup: &Lookup) -> u32 { match *lookup { Lookup::Fill(s) | Lookup::Ready(s) | Lookup::Wait(s) => s, Lookup::Uncached => NIL } }

    #[test]
    fn decode_share_survives_a_full_prefill_look_ahead() {
        let cache = cache([4, 2]);
        let (_ahead, lookups) = cache.acquire(&[1, 2, 3, 4, 5], RowClass::Prefill);
        assert_eq!(lookups.iter().filter(|l| **l == Lookup::Uncached).count(), 1);
        let (_decode, rows) = cache.acquire(&[7, 8, 9], RowClass::Decode);
        assert_eq!(rows.iter().filter(|l| matches!(l, Lookup::Fill(_))).count(), 2);
        assert_eq!(rows[2], Lookup::Uncached);
    }

    #[test]
    fn a_failed_filler_wakes_waiters_and_frees_the_row() {
        let cache = cache([2, 1]);
        let (filler, lookups) = cache.acquire(&[5], RowClass::Prefill);
        assert!(matches!(lookups[0], Lookup::Fill(_)));
        let (waiter, wait) = cache.acquire(&[5], RowClass::Decode);
        let Lookup::Wait(slot) = wait[0] else { panic!("expected a wait") };
        let handle = std::thread::spawn(move || waiter.wait(slot));
        std::thread::sleep(std::time::Duration::from_millis(20));
        drop(filler);
        assert!(!handle.join().unwrap());
        // The failed slot left the index: the next caller reserves the row again.
        let (_again, again) = cache.acquire(&[5], RowClass::Prefill);
        assert!(matches!(again[0], Lookup::Fill(_)));
        let inner = cache.lock();
        assert_eq!(inner.held, [1, 0]);
    }

    #[test]
    fn waiters_see_published_rows_and_charges_move_between_classes() {
        let cache = cache([1, 1]);
        let (mut filler, lookups) = cache.acquire(&[9], RowClass::Prefill);
        let (waiter, wait) = cache.acquire(&[9], RowClass::Decode);
        let Lookup::Wait(slot) = wait[0] else { panic!("expected a wait") };
        fill(&mut filler, &lookups, &[9]);
        assert!(waiter.wait(slot));
        assert_eq!(waiter.row(slot), 9u32.to_le_bytes());
        drop(filler);
        // The decode pin now carries the slot: prefill may reserve again.
        assert_eq!(cache.lock().held, [0, 1]);
        let (_p, more) = cache.acquire(&[3], RowClass::Prefill);
        assert!(matches!(more[0], Lookup::Fill(_)));
        drop(waiter);
        assert_eq!(cache.lock().held, [1, 0]);
    }

    #[test]
    fn publish_rejects_foreign_slots_and_wrong_widths() {
        let cache = cache([2, 1]);
        let (mut pins, lookups) = cache.acquire(&[1], RowClass::Prefill);
        let Lookup::Fill(slot) = lookups[0] else { panic!() };
        assert!(pins.publish(slot, &[&[0; 3]]).is_err());
        assert!(pins.publish(slot + 1, &[&[0; 4]]).is_err());
        assert_eq!(pins.publish_all([(slot, [&[1u8, 2][..], &[3u8, 4][..]])].into_iter()).unwrap(), 1);
        assert_eq!(pins.row(slot), [1, 2, 3, 4]);
    }

    /// The published hit rate is a rate: its denominator counts the same lookups
    /// its numerator counts, so it can never exceed 100 %. `rows` (the engram
    /// gather's tokens x 24 slots) is NOT that denominator — it counts duplicate
    /// and image slots and only the engram gather, while `cache_hit_rows` counts
    /// every acquire site. Live 2026-11-15 that read 122 %.
    #[test]
    fn the_published_hit_rate_never_exceeds_one() {
        let stats = Arc::new(TableStats::default());
        let cache = RowCache::new(4, [8, 4], Arc::clone(&stats)).unwrap();
        // 6 distinct rows, filled by a demand gather.
        let (mut pins, lookups) = cache.acquire_demand(&[1, 2, 3, 4, 5, 6], RowClass::Prefill);
        fill(&mut pins, &lookups, &[1, 2, 3, 4, 5, 6]);
        drop(pins);
        // Ten look-ahead acquires of the same 6: 60 more hits, 60 more lookups.
        // (The look-ahead is the site whose hits the old denominator never counted.)
        for _ in 0..10 {
            let (ahead, _) = cache.acquire(&[1, 2, 3, 4, 5, 6], RowClass::Prefill);
            drop(ahead);
        }
        // A demand gather of 4 of them: 4 hits, 4 lookups.
        let (again, _) = cache.acquire_demand(&[1, 2, 3, 4], RowClass::Prefill);
        drop(again);
        // Read the SERIALIZED snapshot: at base `distinct_rows` is absent and this
        // fails on the expect, not on a missing symbol.
        let json = serde_json::to_value(stats.snapshot()).unwrap();
        let hits = json["cache_hit_rows"].as_u64().unwrap();
        let distinct = json["distinct_rows"].as_u64().expect("distinct_rows is published");
        let demand = json["demand_rows"].as_u64().expect("demand_rows is published");
        let demand_hits = json["demand_hit_rows"].as_u64().expect("demand_hit_rows is published");
        // 64 hits over 70 lookups. Demand alone: the first gather was 6 Fills
        // (0 hits), the second 4 hits -> 4/10, not 64/70.
        assert_eq!((hits, distinct, demand, demand_hits), (64, 70, 10, 4));
        assert!(hits <= distinct, "the published rate is {hits}/{distinct} > 100 %");
        assert!(demand_hits <= demand, "the demand rate is {demand_hits}/{demand} > 100 %");
        assert_eq!(hits as f64 / distinct as f64, 64.0 / 70.0);
        // The old denominator is a slot count, not a lookup count: 2 tokens x 24
        // slots = 48. Over it the SAME hits read 133 %, which is the live defect
        // (42,794,906 / 35,077,416 = 122 %); over the lookups they read 91 %.
        let rows = 2 * 24;
        assert!(hits > rows, "the old denominator reproduces the >100 % shape");
        assert!(100 * hits / rows > 100, "the old ratio reads {} %", 100 * hits / rows);
        assert!(100 * hits / distinct <= 100, "the new ratio cannot exceed 100 %");
    }

    /// RFC #425 R2 B1 & §4c: dropping `Pins` while a `DmaHold` is still alive MUST mark the
    /// slots `Failed`, unindex them, and wake waiters immediately WITHOUT pushing them to `free`;
    /// the slots stay strictly unreusable until `DmaHold::drop` runs after CQE or `#408` drain.
    #[test]
    fn dma_hold_keeps_failed_slots_unreusable_when_pins_drop_first() {
        let cache = RowCache::with_capacity(4, 3, [2, 1], Arc::new(TableStats::default())).unwrap();
        let (mut filler, lookups) = cache.acquire(&[100, 101], RowClass::Prefill);
        let Lookup::Fill(s0) = lookups[0] else { panic!() };
        let Lookup::Fill(s1) = lookups[1] else { panic!() };
        let hold = filler.hold_for_dma(&[s0, s1]).unwrap();
        // DmaHold is `Send + 'static` (can pass straight into `RemoteArenaEngine::submit`).
        fn assert_transfer_hold<T: Send + 'static>(_: &T) {}
        assert_transfer_hold(&hold);

        // A waiter joins slot s0 while DMA is in flight.
        let (waiter, wait_lookups) = cache.acquire(&[100], RowClass::Decode);
        assert_eq!(wait_lookups, [Lookup::Wait(s0)]);
        let handle = std::thread::spawn(move || {
            let ok = waiter.wait(s0);
            drop(waiter);
            ok
        });
        std::thread::sleep(std::time::Duration::from_millis(10));

        // Drop `Pins` BEFORE `DmaHold`!
        drop(filler);

        // Waiter wakes immediately with `false` (slot Failed) and drops its pin.
        assert!(!handle.join().unwrap());

        // Both s0 and s1 are unindexed and DMA-quarantined — NOT in `free`!
        assert_eq!(cache.dma_held_slots(), 2);
        assert_eq!(cache.dma_quarantined_slots(), 2);
        assert_eq!(cache.room(RowClass::Prefill), 1); // only 1 of 3 slots remains usable!

        // Reserving row 100 again MUST NOT reuse s0 or s1; it takes the single remaining slot s2,
        // and a second row gets `Uncached` because s0 and s1 are quarantined until `DmaHold` drops!
        let (mut other, other_lookups) = cache.acquire(&[100, 200], RowClass::Prefill);
        let Lookup::Fill(s2) = other_lookups[0] else { panic!("expected Fill for remaining slot") };
        assert_ne!(s2, s0);
        assert_ne!(s2, s1);
        assert_eq!(other_lookups[1], Lookup::Uncached, "quarantined DMA slots must stay unreusable");
        other.publish(s2, &[&99u32.to_le_bytes()]).unwrap();
        drop(other);

        // Even with s2 evictable, trying to reserve 2 rows simultaneously can only take s2;
        // s0 and s1 remain quarantined while `hold` is alive!
        let (probe, probe_lookups) = cache.acquire(&[300, 301], RowClass::Prefill);
        assert_eq!(probe_lookups[0], Lookup::Fill(s2));
        assert_eq!(probe_lookups[1], Lookup::Uncached);
        drop(probe);

        // Now CQE / `#408` drain completes and drops `DmaHold`: s0 and s1 return cleanly to `free`.
        drop(hold);
        assert_eq!(cache.dma_held_slots(), 0);
        assert_eq!(cache.dma_quarantined_slots(), 0);
        assert_eq!(cache.room(RowClass::Prefill), 2);
        let (after, after_lookups) = cache.acquire(&[400, 401], RowClass::Prefill);
        assert!(matches!(after_lookups[0], Lookup::Fill(_)));
        assert!(matches!(after_lookups[1], Lookup::Fill(_)));
        drop(after);
    }

    /// Waiter outliving `DmaHold`: slot must NOT be freed while waiter still holds a pin,
    /// and must be freed cleanly once waiter finally drops.
    #[test]
    fn dma_hold_dropped_before_waiter_unpins_frees_slot_once_on_waiter_drop() {
        let cache = RowCache::with_capacity(4, 2, [1, 1], Arc::new(TableStats::default())).unwrap();
        let (mut filler, lookups) = cache.acquire(&[77], RowClass::Prefill);
        let Lookup::Fill(s0) = lookups[0] else { panic!() };
        let hold = filler.hold_for_dma(&[s0]).unwrap();
        let (waiter, wait_lookups) = cache.acquire(&[77], RowClass::Decode);
        assert_eq!(wait_lookups, [Lookup::Wait(s0)]);

        drop(filler);
        assert!(!waiter.wait(s0));
        // Waiter still holds pin -> not quarantined yet (still pinned by Decode).
        assert_eq!(cache.dma_quarantined_slots(), 0);
        assert_eq!(cache.dma_held_slots(), 1);

        // Drop DmaHold while waiter still pinned: slot must stay pinned (not pushed to free).
        drop(hold);
        assert_eq!(cache.dma_held_slots(), 0);
        assert_eq!(cache.lock().held, [0, 1]);
        assert_eq!(cache.lock().free.len(), 1);

        // Now waiter drops -> slot freed exactly once!
        drop(waiter);
        assert_eq!(cache.lock().held, [0, 0]);
        assert_eq!(cache.lock().free.len(), 2);
    }

    #[test]
    fn publish_landed_flips_state_zero_copy_and_refuses_active_dma_hold() {
        let cache = RowCache::with_capacity(8, 4, [2, 2], Arc::new(TableStats::default())).unwrap();
        let (mut pins, lookups) = cache.acquire(&[10, 11], RowClass::Prefill);
        let Lookup::Fill(s0) = lookups[0] else { panic!() };
        let Lookup::Fill(s1) = lookups[1] else { panic!() };
        let hold = pins.hold_for_dma(&[s0, s1]).unwrap();

        // Simulate HCA DMA writing directly into `base + slot * width`.
        let p0 = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let p1 = [9u8, 10, 11, 12, 13, 14, 15, 16];
        unsafe {
            std::ptr::copy_nonoverlapping(p0.as_ptr(), cache.backing_ptr().add(cache.slot_offset(s0)), 8);
            std::ptr::copy_nonoverlapping(p1.as_ptr(), cache.backing_ptr().add(cache.slot_offset(s1)), 8);
        }

        // Cannot publish while `DmaHold` is still alive!
        assert!(pins.publish_landed(&[s0, s1]).is_err());
        assert!(pins.publish(s0, &[&p0]).is_err());

        // CQE arrives -> `DmaHold` drops -> zero-copy `publish_landed` flips state to Ready!
        drop(hold);
        assert_eq!(pins.publish_landed(&[s0, s1]).unwrap(), 2);
        assert_eq!(pins.row(s0), &p0);
        assert_eq!(pins.row(s1), &p1);
        drop(pins);

        // Subsequent reader hits zero-copy landed bytes.
        let (hit_pins, hits) = cache.acquire(&[10, 11], RowClass::Decode);
        assert_eq!(hits, [Lookup::Ready(s0), Lookup::Ready(s1)]);
        assert_eq!(hit_pins.row(s0), &p0);
        assert_eq!(hit_pins.row(s1), &p1);
    }

    #[test]
    fn capacity_must_be_at_least_sum_of_shares_and_extra_capacity_retains_more_rows() {
        let stats = Arc::new(TableStats::default());
        assert!(RowCache::with_capacity(4, 3, [2, 2], Arc::clone(&stats)).is_err());
        let cache = RowCache::with_capacity(4, 6, [2, 2], Arc::clone(&stats)).unwrap();
        assert_eq!(cache.capacity(), 6);
        assert_eq!(cache.share(RowClass::Prefill), 2);
        assert_eq!(cache.share(RowClass::Decode), 2);
        // Fill 6 distinct rows in 3 waves of 2 (within prefill share 2): zero evictions!
        for base in [0u64, 2, 4] {
            let (mut p, l) = cache.acquire(&[base, base + 1], RowClass::Prefill);
            fill(&mut p, &l, &[base, base + 1]);
        }
        assert_eq!(stats.cache_evictions.load(Ordering::Relaxed), 0);
        let (p, hits) = cache.acquire(&[0, 1, 2, 3, 4, 5], RowClass::Prefill);
        assert!(hits.iter().all(|h| matches!(h, Lookup::Ready(_))));
        drop(p);
    }

    #[test]
    fn thp_backing_opt_in_falls_back_cleanly_on_enomem_while_strict_spark_arena_fails_closed() {
        use cuteafd_core::remote_arena::{RemoteArenaOwner, REMOTE_ARENA_THP_BYTES};
        use cuteafd_ffi::memory_ledger::{self, Space};
        use cuteafd_ffi::thp_arena::{ThpArenaError, ThpHostArena, ThpSystem};
        use std::ffi::c_void;

        struct MockThp {
            enabled: String,
            huge_smaps: bool,
            collapse_err: Option<String>,
            memlock: Option<u64>,
        }
        impl ThpSystem for MockThp {
            fn base_page_size(&self) -> std::result::Result<usize, ThpArenaError> { Ok(4096) }
            fn read_thp_enabled(&self) -> std::result::Result<String, ThpArenaError> { Ok(self.enabled.clone()) }
            fn read_hpage_pmd_size(&self) -> std::result::Result<u64, ThpArenaError> { Ok(REMOTE_ARENA_THP_BYTES as u64) }
            fn read_meminfo(&self) -> std::result::Result<String, ThpArenaError> {
                Ok("MemTotal: 196608000 kB\nMemFree: 100000000 kB\nMemAvailable: 120000000 kB\nInactive(file): 30000000 kB\nCommitLimit: 200000000 kB\nCommitted_AS: 1000000 kB\n".into())
            }
            fn read_zoneinfo(&self) -> std::result::Result<String, ThpArenaError> {
                Ok("Node 0, zone Normal\n  pages free 10000\n        low 100\n        high 200\n".into())
            }
            fn read_overcommit_memory(&self) -> std::result::Result<i32, ThpArenaError> { Ok(0) }
            fn memlock_limit_bytes(&self) -> std::result::Result<Option<u64>, ThpArenaError> { Ok(self.memlock) }
            fn read_self_smaps(&self) -> std::result::Result<String, ThpArenaError> { Ok(String::new()) }
            fn read_self_smaps_for(&self, start: usize, bytes: usize) -> std::result::Result<String, ThpArenaError> {
                let kib = bytes / 1024;
                let huge_kib = if self.huge_smaps { kib } else { 0 };
                Ok(format!("{start:x}-{:x} rw-p 00000000 00:00 0\nSize: {kib} kB\nKernelPageSize: 4 kB\nMMUPageSize: 4 kB\nRss: {kib} kB\nAnonHugePages: {huge_kib} kB\nVmFlags: rd wr mr mw me ac hg\n", start + bytes))
            }
            unsafe fn collapse_huge_pages(&self, _: *mut c_void, _: usize) -> std::result::Result<(), ThpArenaError> {
                if let Some(detail) = &self.collapse_err {
                    return Err(ThpArenaError::SyscallFailed {
                        op: "madvise(MADV_COLLAPSE)",
                        detail: detail.clone(),
                    });
                }
                Ok(())
            }
        }

        let tag = cuteafd_core::remote_arena::engram_row_cache_owner_tag();

        // 1. Healthy THP -> allocates certified 2 MiB THP-backed RowCache.
        let healthy = MockThp {
            enabled: "always [madvise] never\n".into(),
            huge_smaps: true,
            collapse_err: None,
            memlock: None,
        };
        let cache = RowCache::with_thp_backing_system(264, 64, [32, 32], Arc::new(TableStats::default()), tag, &healthy).unwrap();
        assert!(cache.is_thp());
        assert!(cache.is_rdma_arena_backed());
        assert_eq!(cache.backing_ptr() as usize % REMOTE_ARENA_THP_BYTES, 0);
        assert_eq!(cache.backing_bytes(), REMOTE_ARENA_THP_BYTES);
        assert_eq!(cache.logical_bytes(), 64 * 264);
        assert_eq!(memory_ledger::tag_of(cache.backing_ptr() as usize), Some(tag));
        cache.set_mr_registered(true);
        cache.set_mr_registered(false);
        drop(cache);

        // 2. Fragmented coordinator host (MADV_COLLAPSE ENOMEM, 0% AnonHugePages):
        //    - Strict Spark RemoteArena MUST still fail closed!
        //    - Coordinator RowCache MUST fall back cleanly to 4 KiB pages with exact ledger charge!
        let fragmented = MockThp {
            enabled: "always [madvise] never\n".into(),
            huge_smaps: false,
            collapse_err: Some("Cannot allocate memory (os error 12)".into()),
            memlock: None,
        };
        assert!(
            ThpHostArena::allocate_with_system(RemoteArenaOwner::Engram.tag(), REMOTE_ARENA_THP_BYTES, &fragmented).is_err(),
            "strict Spark remote arena must still fail closed on MADV_COLLAPSE ENOMEM"
        );
        let fallback = RowCache::with_thp_backing_system(
            264,
            64,
            [32, 32],
            Arc::new(TableStats::default()),
            tag,
            &fragmented,
        )
        .expect("coordinator RowCache must fall back cleanly to 4 KiB pages on THP ENOMEM");
        assert!(!fallback.is_thp());
        assert!(fallback.is_rdma_arena_backed());
        assert_eq!(fallback.backing_ptr() as usize % REMOTE_ARENA_THP_BYTES, 0);
        assert_eq!(fallback.backing_bytes(), REMOTE_ARENA_THP_BYTES);
        assert_eq!(fallback.logical_bytes(), 64 * 264);
        let ptr = fallback.backing_ptr() as usize;
        assert_eq!(memory_ledger::tag_of(ptr), Some(tag));
        let rec = memory_ledger::allocations()
            .into_iter()
            .find(|r| r.address == ptr)
            .expect("RowCache 4 KiB fallback backing must be recorded in memory_ledger");
        assert_eq!(rec.key.space, Space::Pinned);
        assert_eq!(rec.key.tag, tag);
        assert_eq!(rec.bytes, REMOTE_ARENA_THP_BYTES);
        let diag = fallback.diagnostic_backing_extents();
        assert_eq!(diag["thp_backed"], false);
        assert_eq!(diag["rdma_arena_backed"], true);
        assert_eq!(diag["anonymous_mmap_extent_bytes"], REMOTE_ARENA_THP_BYTES);
        // Verify row publish/read works normally on the 4 KiB fallback backing.
        let (mut pins, lookups) = fallback.acquire(&[77], RowClass::Decode);
        let Lookup::Fill(slot) = lookups[0] else { panic!("expected Fill") };
        let payload = vec![0xABu8; 264];
        pins.publish(slot, &[&payload]).unwrap();
        assert_eq!(pins.row(slot), payload.as_slice());
        drop(pins);
        drop(fallback);
        assert_eq!(memory_ledger::tag_of(ptr), None);

        // 3. THP disabled ([never]): RowCache still falls back cleanly; strict Spark arena fails.
        let disabled = MockThp {
            enabled: "always madvise [never]\n".into(),
            huge_smaps: false,
            collapse_err: None,
            memlock: None,
        };
        assert!(ThpHostArena::allocate_with_system(RemoteArenaOwner::Kv.tag(), REMOTE_ARENA_THP_BYTES, &disabled).is_err());
        let disabled_cache = RowCache::with_thp_backing_system(264, 64, [32, 32], Arc::new(TableStats::default()), tag, &disabled)
            .expect("RowCache must fall back cleanly when THP is [never]");
        assert!(!disabled_cache.is_thp());
        assert!(disabled_cache.is_rdma_arena_backed());
        drop(disabled_cache);

        // 4. Insufficient RLIMIT_MEMLOCK STILL fails closed for RowCache too.
        let low_memlock = MockThp {
            enabled: "always [madvise] never\n".into(),
            huge_smaps: true,
            collapse_err: None,
            memlock: Some(1024 * 1024),
        };
        assert!(
            RowCache::with_thp_backing_system(264, 64, [32, 32], Arc::new(TableStats::default()), tag, &low_memlock).is_err(),
            "RowCache must still fail closed on insufficient RLIMIT_MEMLOCK"
        );
    }

    /// Regression test for Review #1233 [IMPORTANT #3]:
    /// `Pins::publish` and `Pins::publish_all` must NEVER lock the shared cache mutex once per row.
    /// - Non-DMA hot path: strictly 1 lock acquisition for `publish` and 1 lock acquisition for a
    ///   64-row `publish_all` batch.
    /// - Post-`DmaHold` path: strictly O(1) (1 locked pre-check + 1 final publish lock), refusing
    ///   any active `DmaHold` atomically without publishing partial rows or writing DMA-held bytes.
    #[test]
    fn publish_and_publish_all_use_constant_lock_acquisitions_and_refuse_dma_held_slots() {
        let cache = RowCache::with_capacity(4, 128, [96, 32], Arc::new(TableStats::default())).unwrap();

        // 1. Non-DMA `publish`: strictly 1 lock acquisition.
        let (mut p_one, l_one) = cache.acquire(&[999], RowClass::Prefill);
        let Lookup::Fill(s_one) = l_one[0] else { panic!() };
        let before = cache.lock_acquisitions.load(Ordering::Relaxed);
        p_one.publish(s_one, &[&999u32.to_le_bytes()]).unwrap();
        let after = cache.lock_acquisitions.load(Ordering::Relaxed);
        assert_eq!(after - before, 1, "non-DMA publish must acquire cache mutex exactly once");
        assert_eq!(p_one.row(s_one), 999u32.to_le_bytes());
        drop(p_one);

        // 2. Non-DMA `publish_all` across 64 rows: strictly 1 lock acquisition total!
        let rows: Vec<u64> = (1000..1064).collect();
        let (mut p_batch, l_batch) = cache.acquire(&rows, RowClass::Prefill);
        let slots: Vec<u32> = l_batch.iter().map(|l| match *l { Lookup::Fill(s) => s, other => panic!("{other:?}") }).collect();
        let payloads: Vec<[u8; 4]> = rows.iter().map(|&r| (r as u32).to_le_bytes()).collect();
        let before = cache.lock_acquisitions.load(Ordering::Relaxed);
        let count = p_batch
            .publish_all(slots.iter().zip(&payloads).map(|(&s, p)| (s, [&p[..2], &p[2..]])))
            .unwrap();
        let after = cache.lock_acquisitions.load(Ordering::Relaxed);
        assert_eq!(count, 64);
        assert_eq!(after - before, 1, "non-DMA publish_all over 64 rows must acquire cache mutex exactly once");
        for (&s, p) in slots.iter().zip(&payloads) {
            assert_eq!(p_batch.row(s), p);
        }
        drop(p_batch);

        // 3. `Pins` that acquired a `DmaHold`: refuses active hold atomically on later slot, then
        //    succeeds after `DmaHold` drops using O(1) locks (2 total, never O(N)).
        let dma_rows: Vec<u64> = (2000..2016).collect();
        let (mut p_dma, l_dma) = cache.acquire(&dma_rows, RowClass::Prefill);
        let dma_slots: Vec<u32> = l_dma.iter().map(|l| match *l { Lookup::Fill(s) => s, other => panic!("{other:?}") }).collect();
        let dma_payloads: Vec<[u8; 4]> = dma_rows.iter().map(|&r| (r as u32).to_le_bytes()).collect();
        let hold_last = p_dma.hold_for_dma(&[dma_slots[15]]).unwrap();

        // While the last slot is still DMA-held, `publish_all` MUST fail closed in 1 lock without
        // publishing any earlier slot!
        let before = cache.lock_acquisitions.load(Ordering::Relaxed);
        let err = p_dma.publish_all(dma_slots.iter().zip(&dma_payloads).map(|(&s, p)| (s, [&p[..2], &p[2..]])));
        let after = cache.lock_acquisitions.load(Ordering::Relaxed);
        assert!(err.is_err(), "publish_all must fail closed when any slot is DMA-held");
        assert_eq!(after - before, 1, "pre-pass check must take strictly 1 lock");
        assert!(!p_dma.settled(), "no slot should have been published when pre-pass failed");

        // Drop `DmaHold` -> now `publish_all` over all 16 slots succeeds in exactly 2 locks (not 17).
        drop(hold_last);
        let before = cache.lock_acquisitions.load(Ordering::Relaxed);
        let count = p_dma
            .publish_all(dma_slots.iter().zip(&dma_payloads).map(|(&s, p)| (s, [&p[..2], &p[2..]])))
            .unwrap();
        let after = cache.lock_acquisitions.load(Ordering::Relaxed);
        assert_eq!(count, 16);
        assert_eq!(after - before, 2, "post-DMA publish_all over 16 rows must take exactly 2 locks");
        for (&s, p) in dma_slots.iter().zip(&dma_payloads) {
            assert_eq!(p_dma.row(s), p);
        }
        drop(p_dma);
    }
}
