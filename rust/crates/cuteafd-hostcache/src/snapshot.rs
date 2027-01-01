//! Host snapshots (packet HC-2): what the cache holds and how it finds it. A host snapshot is
//! the four parts of a retained snapshot in pinned slabs plus its key-space tokens, frontier and
//! kind. Pages are shared exactly as the device shares them: while a device page is allocated,
//! its identity maps to at most one host page, so a page is copied once however many snapshots
//! reference it; a page restored into several device pages stays one host page for all of them. The identity map is filled at commit, so a page whose copy is still in flight
//! is never shared: a concurrent plan copies it into its own slab and the later commit releases
//! the duplicate in favour of a reference. Lookups use the engine's own `Retention` radix
//! (`cuteafd-core::prefix`), so a host hit is exactly a snapshot the device tier would have
//! chosen. Eviction is configurable: Banks uses prompts before turns, oldest access first;
//! LeastRecent (used by V4.1 and the generic engine) evicts leaves before reusable ancestors,
//! then takes the oldest store/lookup across banks. Neither order touches a pinned snapshot.
use crate::pool::{Class, HostRange, PoolExhausted, Slab, SlabPool};
use crate::SnapshotKind;
use crate::PAGE_BANKS;
use cuteafd_core::prefix::{ReuseRule, Retention};
use serde::Serialize;
use std::collections::{HashMap, HashSet};

/// Identity of a device page while it is allocated: the engine's page index in its compressor
/// pool and the generation that increments on every free, so a reused index is a new identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct DevicePageId {
    /// Compressor bank the page belongs to.
    pub compressor: u8,
    /// Page index within the compressor's pool.
    pub page: u32,
    /// Free generation; a reused index with a new generation is a new identity.
    pub generation: u32,
}

/// Cache-local snapshot id, unique for the life of the cache.
pub type Key = u64;

/// Which unpinned snapshot the host tier deletes first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub enum EvictionOrder {
    /// Legacy order: every prompt snapshot (oldest first) before any turn snapshot (`Retention` order).
    Banks,
    /// Leaves before reusable ancestors; then the smallest use count, whichever bank.
    /// A prompt snapshot shares its pages with its turn snapshot, so bank order deleted fresh
    /// prompts before stale turns and made retries prefill from cold. A conversation stores its
    /// prompt snapshot before its turn snapshot, so a stale pair still goes prompt first. The
    /// default, and the order V4.1 and the generic engine serve with.
    #[default]
    LeastRecent,
}

/// Tokens per chunk-hash chain entry. Basis: one ancestor test then costs `len / 4096` `u64`
/// compares (36 at the live 146k-token mean) plus at most one stride of token compares, and
/// 4,096 divides the 16,384-token device eviction chunk (`kv_reserve.config.chunk`), so chain
/// entries align with page groups.
pub(crate) const HASH_STRIDE: usize = 4096;

/// Chain seed: the hash of the empty prefix (entry 0 of every chain).
const CHAIN_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// The chunk-hash chain of `tokens`: entry `i` hashes entry `i - 1` and stride `i`, so equal
/// entries at `i` mean equal first `i * HASH_STRIDE` tokens (up to a 64-bit collision, which
/// can only misplace a snapshot between the leaf and ancestor classes, never lose bytes).
/// Entry 0 is the seed; a trailing partial stride is not hashed.
fn chunk_chain(tokens: &[u32]) -> Vec<u64> {
    let mut chain = Vec::with_capacity(tokens.len() / HASH_STRIDE + 1);
    let mut hash = CHAIN_SEED;
    chain.push(hash);
    for stride in tokens.chunks_exact(HASH_STRIDE) {
        for pair in stride.chunks_exact(2) {
            let word = u64::from(pair[0]) | (u64::from(pair[1]) << 32);
            hash = (hash.rotate_left(23) ^ word).wrapping_mul(0x9FB2_1C65_1E98_DF25);
        }
        hash ^= hash >> 31;
        hash = hash.wrapping_mul(0xD6E8_FEB8_6659_FD93);
        hash ^= hash >> 32;
        chain.push(hash);
    }
    chain
}

/// The `LeastRecent` ancestor relation kept at insert/remove, so choosing victims never compares
/// whole token paths. A snapshot is an ancestor while another resident path strictly extends
/// it; whether `a` is a strict prefix of `b` is decided by equal chain entries at
/// `a.len() / HASH_STRIDE` plus the final partial stride compared exactly.
#[derive(Default)]
struct AncestorIndex {
    /// Every indexed snapshot's chain (`len / HASH_STRIDE + 1` entries).
    chains: HashMap<Key, Vec<u64>>,
    /// `(k, chain[k])` with `k = len / HASH_STRIDE`: the snapshots whose last full stride is `k`.
    ends: HashMap<(usize, u64), Vec<Key>>,
    /// `(k, chain[k])` for every `k` in `1..=len / HASH_STRIDE`: the snapshots passing through
    /// that prefix. `k = 0` is every snapshot and is read from the store instead.
    through: HashMap<(usize, u64), Vec<Key>>,
    /// Resident paths that strictly extend each snapshot; positive = ancestor.
    extenders: HashMap<Key, u32>,
}

impl AncestorIndex {
    /// Indexed snapshots whose tokens are a strict prefix of `tokens` (whose chain is `chain`).
    fn strict_prefixes(&self, snapshots: &HashMap<Key, HostSnapshot>, tokens: &[u32],
        chain: &[u64]) -> Vec<Key> {
        let mut found = Vec::new();
        for (k, &hash) in chain.iter().enumerate() {
            let Some(bucket) = self.ends.get(&(k, hash)) else { continue };
            let from = k * HASH_STRIDE;
            found.extend(bucket.iter().copied().filter(|key| {
                let other = &snapshots[key].meta.tokens;
                other.len() < tokens.len() && tokens[from..].starts_with(&other[from..])
            }));
        }
        found
    }

    /// Indexed snapshots that strictly extend `tokens`.
    fn extensions(&self, snapshots: &HashMap<Key, HostSnapshot>, tokens: &[u32],
        chain: &[u64]) -> u32 {
        let k = chain.len() - 1;
        let from = k * HASH_STRIDE;
        let extends = |key: &Key| {
            let other = &snapshots[key].meta.tokens;
            other.len() > tokens.len() && other[from..tokens.len()] == tokens[from..]
        };
        if k == 0 {
            snapshots.keys().filter(|key| self.chains.contains_key(key) && extends(key)).count() as u32
        } else {
            self.through.get(&(k, chain[k])).map_or(0, |bucket| bucket.iter().filter(|key| extends(key)).count() as u32)
        }
    }

    /// Index `key`, already in `snapshots`.
    fn insert(&mut self, snapshots: &HashMap<Key, HostSnapshot>, key: Key) {
        let tokens = &snapshots[&key].meta.tokens;
        let chain = chunk_chain(tokens);
        for prefix in self.strict_prefixes(snapshots, tokens, &chain) {
            *self.extenders.entry(prefix).or_default() += 1;
        }
        let extended = self.extensions(snapshots, tokens, &chain);
        self.extenders.insert(key, extended);
        let k = chain.len() - 1;
        self.ends.entry((k, chain[k])).or_default().push(key);
        for (k, &hash) in chain.iter().enumerate().skip(1) {
            self.through.entry((k, hash)).or_default().push(key);
        }
        self.chains.insert(key, chain);
    }

    /// Unindex `snapshot`, already removed from `snapshots`.
    fn remove(&mut self, snapshots: &HashMap<Key, HostSnapshot>, snapshot: &HostSnapshot) {
        let Some(chain) = self.chains.remove(&snapshot.key) else { return };
        let unlist = |map: &mut HashMap<(usize, u64), Vec<Key>>, at: (usize, u64)| {
            if let Some(bucket) = map.get_mut(&at) {
                if let Some(i) = bucket.iter().position(|&k| k == snapshot.key) { bucket.swap_remove(i); }
                if bucket.is_empty() { map.remove(&at); }
            }
        };
        let k = chain.len() - 1;
        unlist(&mut self.ends, (k, chain[k]));
        for (k, &hash) in chain.iter().enumerate().skip(1) { unlist(&mut self.through, (k, hash)); }
        self.extenders.remove(&snapshot.key);
        for prefix in self.strict_prefixes(snapshots, &snapshot.meta.tokens, &chain) {
            if let Some(count) = self.extenders.get_mut(&prefix) { *count -= 1; }
        }
    }

    /// Whether `key` is an ancestor of another resident path.
    fn is_ancestor(&self, key: Key) -> bool {
        self.extenders.get(&key).is_some_and(|&count| count > 0)
    }
}

/// Index into the shared page table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct PageRef(
    /// Index into the shared page table; live exactly while the entry is present.
    pub u32,
);

/// What the engine tells the cache about a snapshot at store time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotMeta {
    /// Which retention bank the snapshot belongs to.
    pub kind: SnapshotKind,
    /// Key-space tokens (image spans already folded in by the engine).
    pub tokens: Vec<u32>,
    /// Tokens the snapshot covers; `tokens.len()` for a whole-prefix snapshot.
    pub end: u32,
    /// Whether the snapshot carries dSpark draft rings.
    pub has_draft: bool,
}

/// A resident host snapshot: its key, metadata, shared page references and its own slabs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostSnapshot {
    /// Cache-local id, unique for the life of the cache.
    pub key: Key,
    /// What the engine told the cache at store time.
    pub meta: SnapshotMeta,
    /// Per compressor, in logical order.
    pub pages: [Vec<PageRef>; PAGE_BANKS],
    /// The backbone tail arena slot.
    pub tail: Slab,
    /// The dSpark draft rings, when the snapshot has them and the layout enables the class.
    pub draft: Option<Slab>,
    /// The scores row, when the layout enables the class.
    pub scores: Option<Slab>,
    /// Virtual-clock time of the store, then of the last lookup hit.
    pub last_access_ns: u64,
    /// The store's use count at this snapshot's store or last lookup hit: unique among
    /// resident snapshots, so `LeastRecent` order is strict even when one poll commits
    /// several stores at the same clock reading.
    pub last_use: u64,
    /// Restores in flight; a pinned snapshot is never evicted.
    pub pins: u32,
}

/// The result of planning a store: slabs allocated for every part and for each page that is not
/// already shared, with the device identity each unshared page must be copied from. The device
/// identity map is filled by [`Snapshots::commit_store`], not here.
#[derive(Debug)]
pub struct StorePlan {
    /// The key the committed snapshot will have.
    pub key: Key,
    /// What the engine told the cache at store time.
    pub meta: SnapshotMeta,
    /// `(compressor, logical index, device identity, destination slab)` for pages to copy.
    pub copies: Vec<(u8, u32, DevicePageId, Slab)>,
    /// Per compressor, in logical order, the final page references (shared or newly allocated).
    pub pages: [Vec<PageRef>; PAGE_BANKS],
    /// The backbone tail arena slot.
    pub tail: Slab,
    /// The dSpark draft rings, when planned.
    pub draft: Option<Slab>,
    /// The scores row, when planned.
    pub scores: Option<Slab>,
}

/// A lookup hit: the engine's `(common, frontier)` semantics for the matched snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hit {
    /// The matched snapshot.
    pub key: Key,
    /// The matched snapshot's kind.
    pub kind: SnapshotKind,
    /// Tokens shared with the query.
    pub common: usize,
    /// The matched snapshot's frontier.
    pub frontier: usize,
}

/// One shared host page: its slab, how many snapshots reference it, and the live device pages that
/// hold its bytes: the one it was copied from and those it was restored into.
struct PageEntry {
    slab: Slab,
    refs: u32,
    devices: Vec<DevicePageId>,
}

/// The store of host snapshots. Invariants: a page slab is held exactly while its reference
/// count is positive; the device map holds an entry only for a page that is both alive on the
/// device and present in a host slab, and is filled at commit so an in-flight copy is never
/// shared; `bytes_used()` equals the pool's; eviction takes unpinned snapshots in the store's
/// `EvictionOrder`.
pub struct Snapshots {
    pool: SlabPool,
    retention: Retention<Key>,
    snapshots: HashMap<Key, HostSnapshot>,
    /// Shared page table; a slot is `None` while its index is on `free_pages`.
    pages: Vec<Option<PageEntry>>,
    free_pages: Vec<u32>,
    /// Device identity to the one host page that holds its bytes, while it is shareable.
    device_map: HashMap<DevicePageId, PageRef>,
    next_key: Key,
    order: EvictionOrder,
    /// Stores plus lookup hits so far: the clock `HostSnapshot::last_use` is stamped from.
    uses: u64,
    /// `LeastRecent`'s ancestor relation, kept at insert/remove.
    ancestors: AncestorIndex,
}

impl Snapshots {
    /// A store over `pool` with no snapshots, under V4.1's reuse rule and least-recent eviction.
    /// Invariant: every slab this store hands out comes from `pool`, so `bytes_used()` never
    /// exceeds the pool's quota.
    pub fn new(pool: SlabPool) -> Self {
        Self::with_rule(pool, ReuseRule::V41, EvictionOrder::LeastRecent)
    }

    /// A store whose lookups follow `rule` and whose eviction follows `order`.
    pub fn with_rule(pool: SlabPool, rule: ReuseRule, order: EvictionOrder) -> Self {
        Self {
            order,
            pool,
            retention: Retention::with_rule(usize::MAX, rule),
            snapshots: HashMap::new(),
            pages: Vec::new(),
            free_pages: Vec::new(),
            device_map: HashMap::new(),
            next_key: 0,
            uses: 0,
            ancestors: AncestorIndex::default(),
        }
    }

    /// Allocate slabs for `meta` and every page of `device_pages` not already shared. A class
    /// the layout disables (size zero) is never planned, so `scores` and `draft` come back
    /// `None`. On `PoolExhausted` nothing is held. A page whose identity is not yet mapped is
    /// copied into a fresh slab even if another in-flight plan is copying the same identity;
    /// [`commit_store`](Self::commit_store) releases the later duplicate in favour of a
    /// reference. Duplicate tokens for the same kind replace an unpinned older snapshot on commit
    /// (the newer frontier wins, as in the engine's radix); a pinned older snapshot blocks
    /// replacement until unpinned.
    pub fn plan_store(
        &mut self,
        meta: SnapshotMeta,
        device_pages: &[Vec<DevicePageId>; PAGE_BANKS],
    ) -> Result<StorePlan, PoolExhausted> {
        let tail = self.pool.take(Class::Tail)?;
        let scores = match self.take_optional(Class::Scores) {
            Ok(slab) => slab,
            Err(exhausted) => {
                self.pool.give_back(tail);
                return Err(exhausted);
            }
        };
        let draft = if meta.has_draft {
            match self.take_optional(Class::Draft) {
                Ok(slab) => slab,
                Err(exhausted) => {
                    self.release_slabs(tail, None, scores);
                    return Err(exhausted);
                }
            }
        } else {
            None
        };
        let mut pages: [Vec<PageRef>; PAGE_BANKS] = std::array::from_fn(|_| Vec::new());
        let mut copies = Vec::new();
        for (compressor, list) in device_pages.iter().enumerate() {
            for (index, &id) in list.iter().enumerate() {
                match self.device_map.get(&id).copied() {
                    Some(page) => {
                        self.add_page_ref(page);
                        pages[compressor].push(page);
                    }
                    None => match self.pool.take(crate::pool::Layout::page_class(compressor)) {
                        Ok(slab) => {
                            let page = self.insert_page(slab);
                            pages[compressor].push(page);
                            copies.push((compressor as u8, index as u32, id, slab));
                        }
                        Err(exhausted) => {
                            self.release_pages(&pages);
                            self.release_slabs(tail, draft, scores);
                            return Err(exhausted);
                        }
                    },
                }
            }
        }
        let key = self.next_key;
        self.next_key += 1;
        Ok(StorePlan {
            key,
            meta,
            copies,
            pages,
            tail,
            draft,
            scores,
        })
    }

    /// After every copy of `plan` completed: if a resident snapshot with the same kind and tokens
    /// is pinned, abort `plan`, leave the pinned snapshot intact, and return `None`. Otherwise
    /// fill the device map from the plan's copies, release any page whose identity another plan
    /// already mapped, replace any unpinned snapshot with the same kind and tokens, and make the
    /// new snapshot lookup-visible, returning `Some(key)`.
    pub fn commit_store(&mut self, plan: StorePlan, now_ns: u64) -> Option<Key> {
        let kind = plan.meta.kind;
        let replaced = self
            .retention
            .bank_mut(kind)
            .lookup(&plan.meta.tokens)
            .and_then(|(position, &old)| (position == plan.meta.tokens.len()).then_some(old));
        if let Some(old) = replaced {
            if let Some(snapshot) = self
                .snapshots
                .get(&old)
                .filter(|snapshot| snapshot.pins > 0)
            {
                tracing::warn!(
                    target: "cuteafd::hostcache",
                    key = old,
                    ?kind,
                    tokens = plan.meta.tokens.len(),
                    pins = snapshot.pins,
                    "refusing same-tokens commit replacement of pinned host snapshot"
                );
                self.abort_store(plan);
                return None;
            }
        }
        let StorePlan {
            key,
            meta,
            copies,
            mut pages,
            tail,
            draft,
            scores,
        } = plan;
        self.map_copied_pages(&copies, &mut pages);
        if let Some(old) = replaced {
            if let Some(snapshot) = self.snapshots.remove(&old) {
                if self.order == EvictionOrder::LeastRecent {
                    self.ancestors.remove(&self.snapshots, &snapshot);
                }
                self.release_snapshot(snapshot);
            }
        }
        self.retention.bank_mut(kind).insert(&meta.tokens, key);
        self.uses += 1;
        self.snapshots.insert(
            key,
            HostSnapshot {
                key,
                meta,
                pages,
                tail,
                draft,
                scores,
                last_access_ns: now_ns,
                last_use: self.uses,
                pins: 0,
            },
        );
        if self.order == EvictionOrder::LeastRecent {
            self.ancestors.insert(&self.snapshots, key);
        }
        Some(key)
    }

    /// A store that failed: release its slabs and drop its page references. Invariant: the plan
    /// is consumed and none of its slabs or references remain held.
    pub fn abort_store(&mut self, plan: StorePlan) {
        self.release_pages(&plan.pages);
        self.release_slabs(plan.tail, plan.draft, plan.scores);
    }

    /// The engine's reuse rule over host snapshots; refreshes the hit's access clock and use.
    /// Invariant: a hit is exactly a `Retention::lookup_reusable` hit over the resident
    /// snapshots.
    pub fn lookup(&mut self, tokens: &[u32], now_ns: u64) -> Option<Hit> {
        let (common, frontier, key) = {
            let (common, frontier, &key) = self.retention.lookup_reusable(tokens)?;
            (common, frontier, key)
        };
        let snapshot = self.snapshots.get_mut(&key)?;
        self.uses += 1;
        snapshot.last_access_ns = now_ns;
        snapshot.last_use = self.uses;
        Some(Hit {
            key,
            kind: snapshot.meta.kind,
            common,
            frontier,
        })
    }

    /// Refresh a verified engine-selected hit without selecting a different radix candidate.
    pub(crate) fn touch(&mut self, key: Key, now_ns: u64) -> bool {
        let Some(snapshot) = self.snapshots.get_mut(&key) else { return false; };
        self.uses += 1;
        snapshot.last_access_ns = now_ns;
        snapshot.last_use = self.uses;
        true
    }

    /// Read-only lookup; no access-clock, retention, or pin changes.
    pub fn peek(&self, tokens: &[u32]) -> Option<Hit> {
        let (common, frontier, &key) = self.retention.peek_reusable(tokens)?;
        let snapshot = self.snapshots.get(&key)?;
        Some(Hit { key, kind: snapshot.meta.kind, common, frontier })
    }

    /// The resident snapshot `key`, if any. Invariant: the returned snapshot's slabs and page
    /// references are held by this store.
    pub fn get(&self, key: Key) -> Option<&HostSnapshot> {
        self.snapshots.get(&key)
    }

    /// Add one pin to `key`. Invariant: a pinned snapshot is never evicted; an unknown key is a
    /// no-op (the engine may pin a snapshot that was already evicted).
    pub fn pin(&mut self, key: Key) {
        if let Some(snapshot) = self.snapshots.get_mut(&key) {
            snapshot.pins += 1;
        }
    }

    /// Drop one pin from `key`. Invariant: `key` is resident and pinned; an unknown key is a
    /// no-op and an unpinned snapshot is a logic error (debug-asserted).
    pub fn unpin(&mut self, key: Key) {
        let Some(snapshot) = self.snapshots.get_mut(&key) else {
            return;
        };
        debug_assert!(snapshot.pins > 0, "unpin of an unpinned snapshot");
        snapshot.pins -= 1;
    }

    /// A device page was freed: its identity can no longer be shared from the device. Invariant:
    /// the host page that held its bytes stays resident; only the shareable identity is dropped.
    /// The engine frees a device page only after its copy has completed or been aborted, so a
    /// pending plan's identity is never freed.
    pub fn device_page_freed(&mut self, id: DevicePageId) {
        if let Some(page) = self.device_map.remove(&id) {
            if let Some(entry) = self.live_page_mut(page) {
                entry.devices.retain(|&device| device != id);
            }
        }
    }

    /// Leaves first, then reusable ancestors (a path another resident path or the incoming store
    /// strictly extends); LRU within each class. The ancestor relation comes from the chain
    /// index, so the cost is one chain over the incoming tokens plus a sort of `(bool, u64)`
    /// keys, independent of how long the shared prefixes are.
    fn least_recent_candidates(&self, incoming: Option<&SnapshotMeta>) -> Vec<Key> {
        debug_assert_eq!(self.order, EvictionOrder::LeastRecent);
        let incoming: HashSet<Key> = incoming.map(|meta| {
            let chain = chunk_chain(&meta.tokens);
            self.ancestors.strict_prefixes(&self.snapshots, &meta.tokens, &chain).into_iter().collect()
        }).unwrap_or_default();
        let mut candidates: Vec<_> = self.snapshots.values().filter(|s| s.pins == 0)
            .map(|s| (self.ancestors.is_ancestor(s.key) || incoming.contains(&s.key), s.last_use, s.key))
            .collect();
        candidates.sort_unstable();
        candidates.into_iter().map(|(_, _, key)| key).collect()
    }

    /// Make room in one eviction-order pass, then let the caller plan exactly once.
    /// Slab occupancy, not snapshot footprints, accounts for shared pages and class fragmentation.
    pub(crate) fn make_room(&mut self, meta: &SnapshotMeta,
        device_pages: &[Vec<DevicePageId>; PAGE_BANKS], headroom: [u64; Class::ALL.len()]) -> (Vec<Key>, u64) {
        let layout = self.pool.layout();
        let mut demand = [0, 1, u64::from(meta.has_draft && layout.draft > 0),
            u64::from(layout.scores > 0), 0];
        let mut shared = HashMap::<PageRef, (usize, u64)>::new();
        for (bank, ids) in device_pages.iter().enumerate() {
            let class = crate::pool::Layout::page_class(bank).index();
            for id in ids {
                if let Some(&page) = self.device_map.get(id) {
                    shared.entry(page).or_insert((class, 0)).1 += 1;
                } else { demand[class] += 1; }
            }
        }
        if self.pool.can_take(demand) { return (Vec::new(), 0); }
        let mut candidates: Vec<_> = match self.order {
            EvictionOrder::LeastRecent => self.least_recent_candidates(Some(meta)),
            EvictionOrder::Banks => [SnapshotKind::Prompt, SnapshotKind::Turn].into_iter()
                .flat_map(|kind| self.retention.bank(kind).eviction_order().into_iter().copied())
                .filter(|key| self.snapshots.get(key).is_some_and(|s| s.pins == 0)).collect(),
        };
        let before = self.bytes_used();
        let mut target = self.pool.pressure_target(demand, headroom);
        let mut evicted = Vec::new();
        for key in candidates.drain(..) {
            let pages: Vec<_> = self.snapshots[&key].pages.iter().flatten()
                .filter(|page| shared.contains_key(page)).copied().collect();
            self.remove(key);
            for page in pages {
                if self.page_ref_count(page) == 0 {
                    // An incoming shared page must be copied if its final resident owner left.
                    if let Some((class, count)) = shared.remove(&page) { demand[class] += count; }
                    target = self.pool.pressure_target(demand, headroom);
                }
            }
            evicted.push(key);
            if self.pool.can_take(target) { break; }
        }
        (evicted, before - self.bytes_used())
    }

    /// Evict the next unpinned snapshot in this store's `EvictionOrder`; returns its key and the
    /// bytes freed, or `None` when only pinned snapshots remain. Invariant: a pinned snapshot is
    /// never evicted.
    pub fn evict_one(&mut self) -> Option<(Key, u64)> {
        if self.order == EvictionOrder::LeastRecent {
            let key = self.least_recent_candidates(None).into_iter().next()?;
            let before = self.pool.bytes_used();
            self.remove(key);
            return Some((key, before - self.pool.bytes_used()));
        }
        loop {
            let next = {
                let snapshots = &self.snapshots;
                self.retention.evict_one_where(&|key: &Key| {
                    snapshots.get(key).is_some_and(|snapshot| snapshot.pins > 0)
                })
            };
            let (_kind, key) = next?;
            let before = self.pool.bytes_used();
            if let Some(snapshot) = self.snapshots.remove(&key) {
                self.release_snapshot(snapshot);
                return Some((key, before - self.pool.bytes_used()));
            }
        }
    }

    /// Evict in this store's order until `bytes_used() <= quota`, skipping pinned snapshots;
    /// returns the evicted keys and the bytes freed. Invariant: a pinned snapshot is never
    /// evicted; stops early if only pinned snapshots remain.
    pub fn evict_to(&mut self, quota: u64) -> (Vec<Key>, u64) {
        let mut evicted = Vec::new();
        let mut freed = 0;
        while self.pool.bytes_used() > quota {
            let Some((key, bytes)) = self.evict_one() else {
                break;
            };
            evicted.push(key);
            freed += bytes;
        }
        (evicted, freed)
    }

    /// Remove `key` and release everything it holds; `false` when it was not resident.
    /// Invariant: a removed key is absent from the radix and its slabs are back in the pool.
    pub fn remove(&mut self, key: Key) -> bool {
        let Some(snapshot) = self.snapshots.remove(&key) else {
            return false;
        };
        self.retention
            .bank_mut(snapshot.meta.kind)
            .remove_exact(&snapshot.meta.tokens);
        if self.order == EvictionOrder::LeastRecent {
            self.ancestors.remove(&self.snapshots, &snapshot);
        }
        self.release_snapshot(snapshot);
        true
    }

    /// The number of resident snapshots.
    pub fn len(&self) -> usize {
        self.snapshots.len()
    }

    /// Whether no snapshot is resident.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Bytes currently held, exactly the pool's `bytes_used()`.
    pub fn bytes_used(&self) -> u64 {
        self.pool.bytes_used()
    }

    /// The pinned host range of a held slab; its length is the class size. Invariant: `slab` is
    /// held by this store (the pool debug-asserts it), so the range names live pinned memory.
    pub fn location(&self, slab: Slab) -> HostRange {
        self.pool.location(slab)
    }

    /// The pinned host range of a live shared page, or `None` when its index is free. Invariant:
    /// the range names the slab that holds the page's bytes.
    pub fn page_location(&self, page: PageRef) -> Option<HostRange> {
        self.pages
            .get(page.0 as usize)
            .and_then(Option::as_ref)
            .map(|entry| self.pool.location(entry.slab))
    }

    /// Record that device page `id` now holds the bytes of host page `page` (after a restore), so
    /// a later store of `id` shares `page` instead of copying it. Other device pages that hold
    /// `page` keep their identity: conversations behind one shared start are often restored
    /// together, each into its own device pages. Invariant: `page` is live; an identity names one
    /// host page, the newest.
    pub fn register_device_page(&mut self, id: DevicePageId, page: PageRef) {
        if self.live_page_mut(page).is_none() {
            debug_assert!(false, "registered a page that is not live");
            return;
        }
        if let Some(existing) = self.device_map.insert(id, page) {
            if existing == page { return; }
            if let Some(entry) = self.live_page_mut(existing) {
                entry.devices.retain(|&device| device != id);
            }
        }
        if let Some(entry) = self.live_page_mut(page) {
            entry.devices.push(id);
        }
    }

    /// The radix, for the suites that assert a host hit equals a `Retention` hit.
    pub fn retention(&self) -> &Retention<Key> {
        &self.retention
    }

    /// The reference count of a shared page; zero when the index is free. Test support.
    #[doc(hidden)]
    pub fn page_ref_count(&self, page: PageRef) -> u32 {
        self.pages
            .get(page.0 as usize)
            .and_then(|entry| entry.as_ref())
            .map_or(0, |entry| entry.refs)
    }

    /// The live device pages that share `page`, in the order they were registered. Test support.
    #[doc(hidden)]
    pub fn page_devices(&self, page: PageRef) -> &[DevicePageId] {
        self.pages
            .get(page.0 as usize)
            .and_then(|entry| entry.as_ref())
            .map_or(&[], |entry| &entry.devices)
    }

    /// The reference counts of every live shared page. Test support.
    #[doc(hidden)]
    pub fn page_ref_counts(&self) -> Vec<u32> {
        self.pages
            .iter()
            .flatten()
            .map(|entry| entry.refs)
            .collect()
    }

    /// The number of live shared pages. Test support.
    #[doc(hidden)]
    pub fn live_pages(&self) -> usize {
        self.pages.iter().filter(|entry| entry.is_some()).count()
    }

    /// The sum of every live page's reference count. Test support.
    #[doc(hidden)]
    pub fn page_ref_total(&self) -> u64 {
        self.pages
            .iter()
            .flatten()
            .map(|entry| u64::from(entry.refs))
            .sum()
    }

    /// Take a slab of `class` unless the layout disables it (size zero), in which case `None`.
    fn take_optional(&mut self, class: Class) -> Result<Option<Slab>, PoolExhausted> {
        if self.pool.layout().size(class) == 0 {
            return Ok(None);
        }
        self.pool.take(class).map(Some)
    }

    /// The live entry for `page`, if its index is live.
    fn live_page_mut(&mut self, page: PageRef) -> Option<&mut PageEntry> {
        self.pages.get_mut(page.0 as usize).and_then(Option::as_mut)
    }

    /// Add one reference to a live page; a missing entry is a broken internal invariant.
    fn add_page_ref(&mut self, page: PageRef) {
        match self.live_page_mut(page) {
            Some(entry) => entry.refs += 1,
            None => debug_assert!(false, "reference to a page that is not live"),
        }
    }

    /// Fill the device map from a plan's copies at commit. A page whose identity another plan
    /// already mapped is released and its reference replaced by the mapped page.
    fn map_copied_pages(
        &mut self,
        copies: &[(u8, u32, DevicePageId, Slab)],
        pages: &mut [Vec<PageRef>; PAGE_BANKS],
    ) {
        for &(compressor, index, id, _slab) in copies {
            let page = pages[compressor as usize][index as usize];
            match self.device_map.get(&id).copied() {
                Some(existing) if existing != page => {
                    self.release_page(page);
                    self.add_page_ref(existing);
                    pages[compressor as usize][index as usize] = existing;
                }
                Some(_) => {}
                None => {
                    self.device_map.insert(id, page);
                    match self.live_page_mut(page) {
                        Some(entry) => entry.devices.push(id),
                        None => debug_assert!(false, "copied page is not live"),
                    }
                }
            }
        }
    }

    /// Claim a free page index (or grow the table) and return it with one reference. The device
    /// identity is recorded by `commit_store`, not here.
    fn insert_page(&mut self, slab: Slab) -> PageRef {
        let index = match self.free_pages.pop() {
            Some(index) => index,
            None => {
                self.pages.push(None);
                (self.pages.len() - 1) as u32
            }
        };
        self.pages[index as usize] = Some(PageEntry {
            slab,
            refs: 1,
            devices: Vec::new(),
        });
        PageRef(index)
    }

    /// Drop one reference to `page`; release its slab and device-map entry at zero.
    fn release_page(&mut self, page: PageRef) {
        let index = page.0 as usize;
        let Some(entry) = self.pages[index].as_mut() else {
            debug_assert!(false, "released a page that is not live");
            return;
        };
        entry.refs -= 1;
        if entry.refs > 0 {
            return;
        }
        let Some(PageEntry { slab, devices, .. }) = self.pages[index].take() else { return };
        for id in devices {
            if self.device_map.get(&id) == Some(&page) {
                self.device_map.remove(&id);
            }
        }
        self.free_pages.push(page.0);
        self.pool.give_back(slab);
    }

    /// Drop one reference to every page in `pages`.
    fn release_pages(&mut self, pages: &[Vec<PageRef>; PAGE_BANKS]) {
        for list in pages {
            for &page in list {
                self.release_page(page);
            }
        }
    }

    /// Release a snapshot's parts and every page reference it holds.
    fn release_snapshot(&mut self, snapshot: HostSnapshot) {
        self.release_pages(&snapshot.pages);
        self.release_slabs(snapshot.tail, snapshot.draft, snapshot.scores);
    }

    /// Return the non-page slabs of a plan or snapshot to the pool.
    fn release_slabs(&mut self, tail: Slab, draft: Option<Slab>, scores: Option<Slab>) {
        if let Some(scores) = scores {
            self.pool.give_back(scores);
        }
        if let Some(draft) = draft {
            self.pool.give_back(draft);
        }
        self.pool.give_back(tail);
    }
}

#[cfg(test)]
impl Snapshots {
    /// The former `LeastRecent` order, kept as the oracle: sort every resident token
    /// path (and the incoming one) so each ancestor sits next to a descendant, then leaves
    /// before ancestors, least recent first. Cost grows with the shared-prefix length.
    fn least_recent_candidates_by_slices(&self, incoming: Option<&SnapshotMeta>) -> Vec<Key> {
        let mut paths: Vec<_> = self.snapshots.values()
            .map(|s| (s.meta.tokens.as_slice(), Some(s.key))).collect();
        if let Some(meta) = incoming { paths.push((meta.tokens.as_slice(), None)); }
        paths.sort_unstable_by(|a, b| a.0.cmp(b.0).then(a.1.cmp(&b.1)));
        let mut ancestors = HashSet::new();
        let mut start = 0;
        while start < paths.len() {
            let tokens = paths[start].0;
            let end = start + paths[start..].iter().take_while(|p| p.0 == tokens).count();
            if paths.get(end).is_some_and(|next| next.0.starts_with(tokens)) {
                ancestors.extend(paths[start..end].iter().filter_map(|p| p.1));
            }
            start = end;
        }
        let mut candidates: Vec<_> = self.snapshots.values().filter(|s| s.pins == 0).collect();
        candidates.sort_unstable_by_key(|s| (ancestors.contains(&s.key), s.last_use));
        candidates.into_iter().map(|s| s.key).collect()
    }

    /// Resident snapshots that carry a chunk-hash chain in the eviction index.
    fn chained_snapshots(&self) -> usize {
        self.snapshots.keys().filter(|key| self.ancestors.chains.contains_key(key)).count()
    }
}

/// Test support for the snapshot suites: builders for device pages, metadata and stores. Hidden
/// from the public docs; the unit tests and both integration suites share it.
#[doc(hidden)]
pub mod testing {
    use super::*;
    use crate::pool::testing::{layout, pool, FakePinned, CHUNK};
    use crate::pool::{Layout, SlabPool};

    /// A `Snapshots` over a fresh pool of `quota` bytes with the pool suites' layout.
    pub fn snapshots(quota: u64) -> Snapshots {
        Snapshots::new(pool(quota).0)
    }

    /// [`snapshots`] evicting in `order`.
    pub fn snapshots_ordered(quota: u64, order: EvictionOrder) -> Snapshots {
        Snapshots::with_rule(pool(quota).0, ReuseRule::V41, order)
    }

    /// A `Snapshots` over a fresh pool of `quota` bytes with `layout`, using a chunk large
    /// enough for the layout's largest class.
    pub fn snapshots_with_layout(quota: u64, layout: Layout) -> Snapshots {
        let chunk = layout
            .page
            .max(layout.tail)
            .max(layout.draft)
            .max(layout.scores)
            .max(1);
        let mut mem = FakePinned::new(usize::MAX);
        Snapshots::new(SlabPool::new(quota, chunk, layout, &mut mem).expect("snapshot test pool"))
    }

    /// A device page identity in compressor 0, generation 0.
    pub fn id(page: u32) -> DevicePageId {
        DevicePageId {
            compressor: 0,
            page,
            generation: 0,
        }
    }

    /// A snapshot meta of `kind` over `tokens`.
    pub fn meta(kind: SnapshotKind, tokens: &[u32], has_draft: bool) -> SnapshotMeta {
        SnapshotMeta {
            kind,
            tokens: tokens.to_vec(),
            end: tokens.len() as u32,
            has_draft,
        }
    }

    /// A page list with `ids` in compressor 0.
    pub fn pages(ids: &[DevicePageId]) -> [Vec<DevicePageId>; PAGE_BANKS] {
        let mut pages: [Vec<DevicePageId>; PAGE_BANKS] = std::array::from_fn(|_| Vec::new());
        pages[0].extend_from_slice(ids);
        pages
    }

    /// Build `count` resident turn snapshots of `tokens` tokens each sharing a `prefix`-token
    /// prefix. Pages are modelled at one per 100 tokens so the shared prefix is shared exactly.
    pub fn resident_snapshots(count: usize, tokens: usize, prefix: usize) -> (Snapshots, Vec<Key>) {
        let layout = layout();
        let unique_pages = (prefix / 100) + count * ((tokens - prefix) / 100);
        let bytes = unique_pages as u64 * layout.page as u64
            + count as u64 * (layout.tail + layout.scores) as u64;
        let mut store = snapshots(bytes + bytes / 2 + CHUNK as u64);
        let prefix_tokens: Vec<u32> = (0..prefix as u32).collect();
        let prefix_pages: Vec<DevicePageId> = (0..(prefix / 100) as u32)
            .map(|page| DevicePageId {
                compressor: 0,
                page,
                generation: 0,
            })
            .collect();
        let mut keys = Vec::with_capacity(count);
        for index in 0..count {
            let mut sequence = prefix_tokens.clone();
            sequence
                .extend((0..(tokens - prefix) as u32).map(|token| (index as u32) * 8192 + token));
            let mut pages: [Vec<DevicePageId>; PAGE_BANKS] = std::array::from_fn(|_| Vec::new());
            pages[0].extend_from_slice(&prefix_pages);
            pages[0].extend(
                (0..((tokens - prefix) / 100) as u32).map(|page| DevicePageId {
                    compressor: 0,
                    page: 1_000_000 + (index as u32) * 1000 + page,
                    generation: 0,
                }),
            );
            let meta = SnapshotMeta {
                kind: SnapshotKind::Turn,
                tokens: sequence,
                end: tokens as u32,
                has_draft: false,
            };
            let plan = store.plan_store(meta, &pages).expect("resident plan");
            keys.push(store.commit_store(plan, 0).expect("commit"));
        }
        (store, keys)
    }
}

#[cfg(test)]
mod tests {
    use super::testing::{id, meta, pages, snapshots, snapshots_with_layout};
    use super::*;
    use crate::pool::testing::CHUNK;
    use crate::pool::Layout;

    #[test]
    fn typed_draft_pages_share_abort_and_evict_under_the_same_host_quota() {
        let layout = Layout::family(64, 64, 0).with_draft_pages(128);
        let mut memory = crate::pool::testing::FakePinned::new(usize::MAX);
        let mut store = Snapshots::new(SlabPool::new(1024, 256, layout, &mut memory).unwrap());
        let mut device = pages(&[id(1)]);
        device[crate::DRAFT_PAGE_BANK] = vec![DevicePageId {
            compressor: crate::DRAFT_PAGE_BANK as u8, page: 1, generation: 0 }];
        let plan = store.plan_store(meta(SnapshotKind::Prompt, &[1], false), &device).unwrap();
        let first = store.commit_store(plan, 0).expect("commit");
        assert_eq!(store.bytes_used(), 64 + 64 + 128);
        let plan = store.plan_store(meta(SnapshotKind::Turn, &[1, 2], false), &device).unwrap();
        assert!(plan.copies.is_empty());
        assert_eq!(store.bytes_used(), 64 + 128 + 2 * 64);
        store.abort_store(plan);
        assert_eq!(store.bytes_used(), 256);
        let plan = store.plan_store(meta(SnapshotKind::Turn, &[1, 2], false), &device).unwrap();
        let second = store.commit_store(plan, 1).expect("commit");
        store.remove(first);
        assert_eq!(store.bytes_used(), 256);
        // Force pressure in both page classes and check that typed class fragmentation
        // cannot exceed the same fixed budget or evict a pinned snapshot.
        store.pin(second);
        for n in 2..12 {
            let mut next = pages(&[id(n)]);
            next[crate::DRAFT_PAGE_BANK] = vec![DevicePageId {
                compressor: crate::DRAFT_PAGE_BANK as u8, page: n, generation: 0 }];
            let metadata = meta(SnapshotKind::Turn, &[n], false);
            store.make_room(&metadata, &next, [0; 5]);
            if let Ok(plan) = store.plan_store(metadata, &next) {
                store.commit_store(plan, n as u64).expect("commit");
            }
            assert!(store.bytes_used() <= 1024);
            assert!(store.get(second).is_some());
        }
        store.unpin(second);
        store.evict_to(0);
        assert_eq!(store.bytes_used(), 0);
        assert_eq!(store.live_pages(), 0);
    }

    #[test]
    fn verified_touch_refreshes_lru_but_peek_does_not() {
        let pool = crate::pool::testing::pool(1 << 30).0;
        let mut store = Snapshots::with_rule(pool, ReuseRule::EXACT, EvictionOrder::LeastRecent);
        let a = store.plan_store(meta(SnapshotKind::Prompt, &[1, 2], false), &pages(&[id(1)])).unwrap();
        let a = store.commit_store(a, 1).expect("commit");
        let b = store.plan_store(meta(SnapshotKind::Prompt, &[3, 4], false), &pages(&[id(2)])).unwrap();
        let b = store.commit_store(b, 2).expect("commit");
        assert_eq!(store.peek(&[1, 2]).unwrap().key, a);
        assert_eq!(store.get(a).unwrap().last_access_ns, 1);
        assert_eq!(store.get(a).unwrap().last_use, 1);
        assert!(store.touch(a, 3));
        assert!(!store.touch(u64::MAX, 4));
        assert_eq!(store.evict_one().unwrap().0, b);
        assert_eq!(store.get(a).unwrap().last_access_ns, 3);
        assert_eq!(store.get(a).unwrap().last_use, 3);
    }

    #[test]
    fn least_recent_order_follows_uses_whatever_the_clock_reads() {
        let pool = crate::pool::testing::pool(1 << 30).0;
        let mut store = Snapshots::with_rule(pool, ReuseRule::EXACT, EvictionOrder::LeastRecent);
        let commit = |store: &mut Snapshots, kind, tokens: &[u32], page: u32, now| {
            let plan = store.plan_store(meta(kind, tokens, false), &pages(&[id(page)])).expect("plan");
            store.commit_store(plan, now).expect("commit")
        };
        // Stores and hits are ordered as they happen. Clock readings that tie (one poll
        // committing several stores) or run backwards order nothing.
        let old_turn = commit(&mut store, SnapshotKind::Turn, &[1, 2, 3], 1, 1);
        let fresh_prompt = commit(&mut store, SnapshotKind::Prompt, &[4, 5], 2, 9);
        let same_poll_turn = commit(&mut store, SnapshotKind::Turn, &[6, 7, 8], 3, 5);
        let same_poll_prompt = commit(&mut store, SnapshotKind::Prompt, &[9, 10], 4, 5);
        // Exact-frontier rule: a partial match is no hit, an exact ancestor is.
        assert!(store.lookup(&[1, 2, 9], 10).is_none());
        assert_eq!(store.lookup(&[4, 5, 6], 3).map(|hit| hit.key), Some(fresh_prompt));
        let uses: Vec<u64> = [old_turn, fresh_prompt, same_poll_turn, same_poll_prompt].iter()
            .map(|&key| store.get(key).unwrap().last_use).collect();
        assert_eq!(uses, [1, 5, 3, 4]);
        let order: Vec<Key> = std::iter::from_fn(|| store.evict_one().map(|(key, _)| key)).collect();
        // The per-poll clock tied the same-poll pair and evicted the prompt first; the use
        // count keeps their commit order.
        assert_eq!(order, vec![old_turn, same_poll_turn, same_poll_prompt, fresh_prompt]);
        assert!(store.is_empty() && store.retention().bank(SnapshotKind::Prompt).is_empty());
    }

    #[test]
    fn tight_quota_keeps_base_through_sixteen_way_fanout() {
        // Large positional marks dominate, as in Step; KV pages are shared.
        let mut store = snapshots_with_layout(8 * 1024, Layout::family(64, 1024, 0));
        let common = pages(&[id(0)]);
        let plan = store.plan_store(meta(SnapshotKind::Prompt, &[1, 2], false), &common).unwrap();
        let base = store.commit_store(plan, 0).expect("commit");
        let mut evicted = Vec::new();
        for branch in 0..16 {
            let tokens = [1, 2, 100 + branch];
            assert_eq!(store.peek(&tokens).unwrap().key, base);
            for kind in [SnapshotKind::Prompt, SnapshotKind::Turn] {
                let mut tokens = tokens.to_vec();
                if kind == SnapshotKind::Turn { tokens.push(200); }
                let metadata = meta(kind, &tokens, false);
                let device = pages(&[id(0), id(1 + branch)]);
                evicted.extend(store.make_room(&metadata, &device, [0; 5]).0);
                let plan = store.plan_store(metadata, &device).expect("leaf store fits after eviction");
                store.commit_store(plan, branch as u64).expect("commit");
                assert!(store.get(base).is_some(), "fanout branch {branch} lost common base");
                assert!(store.bytes_used() <= 8 * 1024);
            }
        }
        assert!(!evicted.is_empty());
        assert!(!evicted.contains(&base));
        assert_eq!(store.peek(&[1, 2, 999]).unwrap().key, base);
    }

    #[test]
    fn ancestor_priority_crosses_banks_and_skips_pins() {
        let mut store = snapshots(1 << 30);
        let mut keys = Vec::new();
        for (kind, tokens) in [(SnapshotKind::Prompt, vec![1, 2]),
            (SnapshotKind::Turn, vec![1, 2]), (SnapshotKind::Turn, vec![1, 2, 3])] {
            let plan = store.plan_store(meta(kind, &tokens, false), &pages(&[])).unwrap();
            keys.push(store.commit_store(plan, 0).expect("commit"));
        }
        assert_eq!(store.evict_one().unwrap().0, keys[2]);
        // With the descendant gone, the equal token paths are ordinary LRU peers.
        store.pin(keys[0]);
        assert_eq!(store.evict_one().unwrap().0, keys[1]);
        assert!(store.evict_one().is_none());
        store.unpin(keys[0]);
        assert_eq!(store.evict_one().unwrap().0, keys[0]);
    }

    #[test]
    fn incoming_descendant_protects_oldest_base_during_admission() {
        let mut store = snapshots_with_layout(4 * 1024, Layout::family(0, 1024, 0));
        let mut keys = Vec::new();
        for tokens in [vec![1, 2], vec![3], vec![4], vec![5]] {
            let plan = store.plan_store(meta(SnapshotKind::Prompt, &tokens, false), &pages(&[])).unwrap();
            keys.push(store.commit_store(plan, 0).expect("commit"));
        }
        let incoming = meta(SnapshotKind::Turn, &[1, 2, 3], false);
        let (evicted, _) = store.make_room(&incoming, &pages(&[]), [0; 5]);
        assert_eq!(evicted, vec![keys[1]]);
        assert!(store.get(keys[0]).is_some());
        assert!(store.plan_store(incoming, &pages(&[])).is_ok());
    }

    #[test]
    fn plan_allocates_one_slab_per_part_and_page() {
        let mut store = snapshots(1 << 30);
        let plan = store
            .plan_store(
                meta(SnapshotKind::Turn, &[1, 2, 3], true),
                &pages(&[id(1), id(2)]),
            )
            .expect("plan");
        assert_eq!(plan.copies.len(), 2);
        assert_eq!(plan.pages[0].len(), 2);
        assert!(plan.draft.is_some());
        assert!(plan.scores.is_some());
        let layout = crate::pool::testing::layout();
        let expected = (layout.tail + layout.scores + layout.draft + 2 * layout.page) as u64;
        assert_eq!(store.bytes_used(), expected);
        store.abort_store(plan);
        assert_eq!(store.bytes_used(), 0);
        assert_eq!(store.live_pages(), 0);
    }

    #[test]
    fn plan_exhaustion_releases_everything_it_allocated() {
        // Two chunks: the tail and scores classes take one each, leaving none for a page.
        let mut store = snapshots(2 * CHUNK as u64);
        let error = store
            .plan_store(meta(SnapshotKind::Turn, &[1], false), &pages(&[id(1)]))
            .expect_err("page class exhausted");
        assert_eq!(error.class, Class::Page);
        assert_eq!(store.bytes_used(), 0);
        assert_eq!(store.live_pages(), 0);
    }

    #[test]
    fn shared_pages_are_referenced_not_recopied() {
        let mut store = snapshots(1 << 30);
        let first = store
            .plan_store(
                meta(SnapshotKind::Turn, &[1, 2], false),
                &pages(&[id(1), id(2)]),
            )
            .expect("plan");
        assert_eq!(first.copies.len(), 2);
        let first_key = store.commit_store(first, 0).expect("commit");
        let second = store
            .plan_store(
                meta(SnapshotKind::Turn, &[1, 2, 3], false),
                &pages(&[id(1), id(2), id(3)]),
            )
            .expect("plan");
        assert_eq!(second.copies.len(), 1);
        assert_eq!(second.copies[0].2, id(3));
        let second_key = store.commit_store(second, 1).expect("commit");
        assert_eq!(store.live_pages(), 3);
        assert_eq!(store.page_ref_total(), 5);
        assert_eq!(
            store.page_ref_count(store.get(first_key).expect("first").pages[0][0]),
            2
        );
        assert!(store.remove(first_key));
        assert_eq!(store.live_pages(), 3);
        assert!(store.remove(second_key));
        assert_eq!(store.live_pages(), 0);
        assert_eq!(store.bytes_used(), 0);
    }

    #[test]
    fn freeing_a_device_page_forgets_the_share_but_keeps_the_host_page() {
        let mut store = snapshots(1 << 30);
        let first = store
            .plan_store(meta(SnapshotKind::Turn, &[1], false), &pages(&[id(1)]))
            .expect("plan");
        let first_key = store.commit_store(first, 0).expect("commit");
        let page = store.get(first_key).expect("first").pages[0][0];
        store.device_page_freed(id(1));
        assert!(store.page_devices(page).is_empty());
        assert_eq!(store.page_ref_count(page), 1);
        let second = store
            .plan_store(
                meta(SnapshotKind::Turn, &[1, 2], false),
                &pages(&[id(1), id(2)]),
            )
            .expect("plan");
        assert_eq!(second.copies.len(), 2);
        // The old host page persists; the freed identity is copied into a new one.
        assert_eq!(store.live_pages(), 3);
    }

    #[test]
    fn commit_replaces_a_snapshot_with_the_same_tokens_and_kind() {
        let mut store = snapshots(1 << 30);
        let first = store
            .plan_store(meta(SnapshotKind::Turn, &[7, 8], false), &pages(&[id(1)]))
            .expect("plan");
        let first_key = store.commit_store(first, 0).expect("commit");
        let second = store
            .plan_store(meta(SnapshotKind::Turn, &[7, 8], false), &pages(&[id(2)]))
            .expect("plan");
        let second_key = store.commit_store(second, 1).expect("commit");
        assert_eq!(store.len(), 1);
        assert!(store.get(first_key).is_none());
        assert!(store.get(second_key).is_some());
        assert_eq!(store.live_pages(), 1);
        let layout = crate::pool::testing::layout();
        assert_eq!(
            store.bytes_used(),
            (layout.tail + layout.scores + layout.page) as u64
        );
    }

    #[test]
    fn commit_refuses_to_replace_a_pinned_snapshot_with_the_same_tokens() {
        let mut store = snapshots(1 << 30);
        let layout = crate::pool::testing::layout();
        let single_bytes = (layout.tail + layout.scores + layout.page) as u64;
        let first = store
            .plan_store(meta(SnapshotKind::Turn, &[7, 8], false), &pages(&[id(1)]))
            .expect("plan");
        let first_key = store.commit_store(first, 0).expect("commit");
        store.pin(first_key);

        // Distinct page identity: refused, plan aborted cleanly, old pinned snapshot untouched.
        let second = store
            .plan_store(meta(SnapshotKind::Turn, &[7, 8], false), &pages(&[id(2)]))
            .expect("plan");
        let second_key = second.key;
        assert_eq!(store.commit_store(second, 1), None);
        assert_eq!(store.len(), 1);
        assert!(store.get(first_key).is_some_and(|s| s.pins == 1));
        assert!(store.get(second_key).is_none());
        assert_eq!(store.lookup(&[7, 8], 1).map(|h| h.key), Some(first_key));
        assert_eq!(store.live_pages(), 1);
        assert_eq!(store.bytes_used(), single_bytes);

        // Shared page identity: refused, extra ref dropped cleanly back to 1.
        let shared_page = store.get(first_key).expect("first").pages[0][0];
        let shared_plan = store
            .plan_store(meta(SnapshotKind::Turn, &[7, 8], false), &pages(&[id(1)]))
            .expect("plan");
        assert_eq!(store.page_ref_count(shared_page), 2);
        assert_eq!(store.commit_store(shared_plan, 2), None);
        assert_eq!(store.page_ref_count(shared_page), 1);
        assert_eq!(store.live_pages(), 1);
        assert_eq!(store.bytes_used(), single_bytes);

        // A different store bank (Prompt) with the same tokens commits independently.
        let prompt = store
            .plan_store(meta(SnapshotKind::Prompt, &[7, 8], false), &pages(&[id(3)]))
            .expect("plan");
        let prompt_key = store.commit_store(prompt, 3).expect("prompt commit");
        assert_eq!(store.len(), 2);
        assert_eq!(store.live_pages(), 2);

        // Once unpinned, a same-bank replacement succeeds and releases the old snapshot.
        store.unpin(first_key);
        let third = store
            .plan_store(meta(SnapshotKind::Turn, &[7, 8], false), &pages(&[id(4)]))
            .expect("plan");
        let third_key = store.commit_store(third, 4).expect("replacement commit");
        assert_ne!(third_key, first_key);
        assert!(store.get(first_key).is_none());
        assert!(store.get(third_key).is_some());
        assert!(store.get(prompt_key).is_some());
        assert_eq!(store.len(), 2);
        assert_eq!(store.live_pages(), 2);
        assert_eq!(store.bytes_used(), 2 * single_bytes);
    }

    #[test]
    fn least_recent_eviction_skips_pinned_snapshots() {
        let mut store = snapshots(1 << 30);
        let commit = |store: &mut Snapshots, kind, tokens: &[u32], page: u32| {
            let plan = store.plan_store(meta(kind, tokens, false), &pages(&[id(page)])).expect("plan");
            store.commit_store(plan, 0).expect("commit")
        };
        let oldest = commit(&mut store, SnapshotKind::Prompt, &[1], 1);
        let middle = commit(&mut store, SnapshotKind::Turn, &[2], 2);
        let newest = commit(&mut store, SnapshotKind::Prompt, &[3], 3);
        // A restore pins the least recently used snapshot: eviction passes over it, in order.
        store.pin(oldest);
        assert_eq!(store.evict_one().map(|(key, _)| key), Some(middle));
        // A pinned snapshot stays pinned through a lookup hit, which also makes it the newest.
        assert_eq!(store.lookup(&[1], 0).map(|hit| hit.key), Some(oldest));
        store.pin(newest);
        assert_eq!(store.evict_one(), None, "only pinned snapshots remain");
        assert_eq!(store.evict_to(0).0, Vec::<Key>::new());
        store.unpin(oldest);
        store.unpin(newest);
        // Unpinned again, they go by use: `newest` was stored before `oldest`'s hit.
        assert_eq!(store.evict_to(0).0, vec![newest, oldest]);
        assert!(store.is_empty());
    }

    #[test]
    fn eviction_skips_pinned_and_follows_bank_order() {
        let mut store = super::testing::snapshots_ordered(1 << 30, EvictionOrder::Banks);
        let prompt = store
            .plan_store(
                SnapshotMeta {
                    kind: SnapshotKind::Prompt,
                    ..meta(SnapshotKind::Turn, &[1], false)
                },
                &pages(&[id(1)]),
            )
            .expect("plan");
        let prompt_key = store.commit_store(prompt, 0).expect("commit");
        let turn = store
            .plan_store(meta(SnapshotKind::Turn, &[2], false), &pages(&[id(2)]))
            .expect("plan");
        let turn_key = store.commit_store(turn, 1).expect("commit");
        store.pin(turn_key);
        let (evicted, freed) = store.evict_to(0);
        assert_eq!(evicted, vec![prompt_key]);
        assert!(freed > 0);
        assert_eq!(store.len(), 1);
        assert!(store.get(turn_key).is_some());
        store.unpin(turn_key);
        let (evicted, _) = store.evict_to(0);
        assert_eq!(evicted, vec![turn_key]);
        assert!(store.is_empty());
        assert_eq!(store.bytes_used(), 0);
    }

    #[test]
    fn lookup_matches_the_retention_rule_and_refreshes_access() {
        let mut store = snapshots(1 << 30);
        let plan = store
            .plan_store(
                meta(SnapshotKind::Turn, &[1, 2, 3, 4], false),
                &pages(&[id(1)]),
            )
            .expect("plan");
        let key = store.commit_store(plan, 0).expect("commit");
        let hit = store.lookup(&[1, 2, 3, 4, 5], 42).expect("hit");
        assert_eq!(hit.key, key);
        assert_eq!(hit.kind, SnapshotKind::Turn);
        assert_eq!((hit.common, hit.frontier), (4, 4));
        assert_eq!(store.get(key).expect("snapshot").last_access_ns, 42);
        assert_eq!(store.get(key).expect("snapshot").last_use, 2);
        assert!(store.lookup(&[9], 43).is_none());
        assert_eq!(store.get(key).expect("snapshot").last_use, 2, "a miss is no use");
    }

    #[test]
    fn page_indices_are_reused_after_release() {
        let mut store = snapshots(1 << 30);
        let plan = store
            .plan_store(meta(SnapshotKind::Turn, &[1], false), &pages(&[id(1)]))
            .expect("plan");
        let key = store.commit_store(plan, 0).expect("commit");
        let page = store.get(key).expect("snapshot").pages[0][0];
        assert!(store.remove(key));
        let plan = store
            .plan_store(meta(SnapshotKind::Turn, &[2], false), &pages(&[id(2)]))
            .expect("plan");
        let key = store.commit_store(plan, 1).expect("commit");
        assert_eq!(store.get(key).expect("snapshot").pages[0][0], page);
    }

    #[test]
    fn commit_dedups_a_page_two_plans_copied() {
        let mut store = snapshots(1 << 30);
        let first = store
            .plan_store(meta(SnapshotKind::Turn, &[1], false), &pages(&[id(1)]))
            .expect("plan");
        let second = store
            .plan_store(meta(SnapshotKind::Turn, &[2], false), &pages(&[id(1)]))
            .expect("plan");
        // Neither plan shares: the identity is not mapped until commit.
        assert_eq!(first.copies.len(), 1);
        assert_eq!(second.copies.len(), 1);
        assert_eq!(store.live_pages(), 2);
        let first_key = store.commit_store(first, 0).expect("commit");
        let second_key = store.commit_store(second, 1).expect("commit");
        // The second commit released its duplicate and references the first's page.
        assert_eq!(store.live_pages(), 1);
        assert_eq!(store.page_ref_total(), 2);
        let page = store.get(first_key).expect("first").pages[0][0];
        assert_eq!(store.get(second_key).expect("second").pages[0][0], page);
        assert_eq!(store.page_ref_count(page), 2);
    }

    #[test]
    fn register_device_page_aliases_an_identity_to_the_newer_page() {
        let mut store = snapshots(1 << 30);
        let first = store
            .plan_store(meta(SnapshotKind::Turn, &[1], false), &pages(&[id(1)]))
            .expect("plan");
        let first_key = store.commit_store(first, 0).expect("commit");
        let second = store
            .plan_store(meta(SnapshotKind::Turn, &[2], false), &pages(&[id(2)]))
            .expect("plan");
        let second_key = store.commit_store(second, 1).expect("commit");
        let page_a = store.get(first_key).expect("first").pages[0][0];
        let page_b = store.get(second_key).expect("second").pages[0][0];
        assert_eq!(store.page_devices(page_a), [id(1)]);
        assert_eq!(store.page_devices(page_b), [id(2)]);

        // Restoring page B's bytes onto identity id(1): the newer mapping wins and the older
        // page loses its identity, while both reference counts stay exact.
        store.register_device_page(id(1), page_b);
        assert_eq!(store.page_devices(page_b), [id(2), id(1)]);
        assert!(store.page_devices(page_a).is_empty());
        assert_eq!(store.page_ref_count(page_a), 1);
        assert_eq!(store.page_ref_count(page_b), 1);

        // A store of id(1) now shares page B, not page A.
        let third = store
            .plan_store(meta(SnapshotKind::Turn, &[3], false), &pages(&[id(1)]))
            .expect("plan");
        assert!(third.copies.is_empty());
        assert_eq!(third.pages[0][0], page_b);
    }

    #[test]
    fn a_page_restored_twice_is_shared_by_both_device_pages() {
        let mut store = snapshots(1 << 30);
        let plan = store
            .plan_store(meta(SnapshotKind::Turn, &[1], false), &pages(&[id(1)]))
            .expect("plan");
        let key = store.commit_store(plan, 0).expect("commit");
        let page = store.get(key).expect("snapshot").pages[0][0];
        store.device_page_freed(id(1));
        for device in [id(2), id(3), id(3)] { store.register_device_page(device, page); }
        assert_eq!(store.page_devices(page), [id(2), id(3)]);
        // A store of either one shares the page, also after the other device page is gone.
        for (tokens, device) in [(2, id(2)), (3, id(3))] {
            let plan = store
                .plan_store(meta(SnapshotKind::Turn, &[tokens], false), &pages(&[device]))
                .expect("plan");
            assert!(plan.copies.is_empty());
            assert_eq!(plan.pages[0][0], page);
            store.abort_store(plan);
            store.device_page_freed(device);
        }
        assert!(store.page_devices(page).is_empty());
        // A freed host page leaves no identity behind.
        for device in [id(4), id(5)] { store.register_device_page(device, page); }
        assert!(store.remove(key));
        assert!(store.device_map.is_empty());
        assert_eq!((store.live_pages(), store.bytes_used()), (0, 0));
    }

    #[test]
    fn register_device_page_maps_an_unmapped_identity() {
        let mut store = snapshots(1 << 30);
        let plan = store
            .plan_store(meta(SnapshotKind::Turn, &[1], false), &pages(&[id(1)]))
            .expect("plan");
        let key = store.commit_store(plan, 0).expect("commit");
        let page = store.get(key).expect("snapshot").pages[0][0];
        store.device_page_freed(id(1));
        assert!(store.page_devices(page).is_empty());

        store.register_device_page(id(7), page);
        assert_eq!(store.page_devices(page), [id(7)]);
        assert_eq!(store.page_ref_count(page), 1);

        let second = store
            .plan_store(meta(SnapshotKind::Turn, &[2], false), &pages(&[id(7)]))
            .expect("plan");
        assert!(second.copies.is_empty());
        assert_eq!(second.pages[0][0], page);
    }

    #[test]
    fn zero_scores_layout_stores_without_a_scores_slab() {
        let layout = Layout::engine(0);
        let mut store = snapshots_with_layout(8 * layout.tail as u64, layout);
        let plan = store
            .plan_store(meta(SnapshotKind::Turn, &[1, 2], false), &pages(&[id(1)]))
            .expect("plan");
        assert!(plan.scores.is_none());
        let key = store.commit_store(plan, 0).expect("commit");
        assert!(store.get(key).expect("snapshot").scores.is_none());
        assert_eq!(store.bytes_used(), (layout.tail + layout.page) as u64);
    }

    #[test]
    fn pin_and_unpin_of_an_unknown_key_are_no_ops() {
        let mut store = snapshots(1 << 30);
        store.pin(7);
        store.unpin(7);
        assert!(store.is_empty());
        assert_eq!(store.bytes_used(), 0);
    }

    /// Pressure headroom in the draft-page class evicts until that class alone has the extra
    /// slabs free, beyond what the incoming snapshot needs.
    #[test]
    fn draft_page_headroom_frees_draft_page_slabs_beyond_the_incoming_snapshot() {
        let layout = Layout { page: 64, tail: 64, draft: 0, scores: 0, draft_page: 64 };
        let with_draft = |n: u32| {
            let mut device = pages(&[id(n)]);
            device[crate::DRAFT_PAGE_BANK] = vec![DevicePageId {
                compressor: crate::DRAFT_PAGE_BANK as u8, page: n, generation: 0 }];
            device
        };
        // Three chunks of four slabs: four snapshots fill the page, tail and draft-page classes.
        let build = || {
            let mut memory = crate::pool::testing::FakePinned::new(usize::MAX);
            let mut store = Snapshots::new(SlabPool::new(768, 256, layout, &mut memory).unwrap());
            for n in 0..4 {
                let plan = store.plan_store(meta(SnapshotKind::Turn, &[n], false), &with_draft(n)).unwrap();
                store.commit_store(plan, n as u64).expect("commit");
            }
            assert!(!store.pool.can_take([1, 1, 0, 0, 1]));
            store
        };
        let incoming = with_draft(100);
        let metadata = meta(SnapshotKind::Turn, &[100], false);
        let mut minimal = build();
        let (victims, _) = minimal.make_room(&metadata, &incoming, [0; 5]);
        assert_eq!(victims.len(), 1);
        assert!(minimal.pool.can_take([1, 1, 0, 0, 1]) && !minimal.pool.can_take([1, 1, 0, 0, 2]));
        let mut headroom = build();
        let (victims, _) = headroom.make_room(&metadata, &incoming, [0, 0, 0, 0, 3 * 64]);
        assert_eq!(victims.len(), 4);
        assert!(headroom.pool.can_take([1, 1, 0, 0, 4]));
    }

    #[test]
    fn pressure_batches_headroom_but_does_not_evict_on_a_following_store_that_fits() {
        let layout = Layout { page: 64, tail: 64, draft: 0, scores: 0, draft_page: 0 };
        let mut memory = crate::pool::testing::FakePinned::new(usize::MAX);
        let mut store = Snapshots::new(SlabPool::new(1024, 256, layout, &mut memory).unwrap());
        for n in 0..8 {
            let plan = store.plan_store(meta(SnapshotKind::Turn, &[n], false), &pages(&[id(n)])).unwrap();
            store.commit_store(plan, n as u64).expect("commit");
        }
        let incoming = pages(&[id(100)]);
        let (victims, _) = store.make_room(&meta(SnapshotKind::Turn, &[100], false), &incoming, [128, 128, 0, 0, 0]);
        assert_eq!(victims.len(), 3);
        assert!(store.pool.can_take([3, 3, 0, 0, 0]));
        let plan = store.plan_store(meta(SnapshotKind::Turn, &[100], false), &incoming).unwrap();
        store.commit_store(plan, 100).expect("commit");
        let next = pages(&[id(101)]);
        assert!(store.make_room(&meta(SnapshotKind::Turn, &[101], false), &next, [128, 128, 0, 0, 0]).0.is_empty());
        let plan = store.plan_store(meta(SnapshotKind::Turn, &[101], false), &next).unwrap();
        store.commit_store(plan, 101).expect("commit");
        assert!(store.bytes_used() <= 1024);
    }

    #[test]
    fn bulk_victims_match_retry_loop_on_randomized_shared_pinned_traces() {
        for order in [EvictionOrder::Banks, EvictionOrder::LeastRecent] {
            let build = || {
                let layout = Layout { page: 64, tail: 128, draft: 64, scores: 32, draft_page: 0 };
                let mut memory = crate::pool::testing::FakePinned::new(usize::MAX);
                Snapshots::with_rule(SlabPool::new(8192, 256, layout, &mut memory).unwrap(), ReuseRule::EXACT, order)
            };
            let (mut old, mut new) = (build(), build());
            let mut random = 93u64;
            for step in 0..2000 {
                random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
                let ids: Vec<_> = (0..(random >> 32) % 12).map(|i| id(((random >> 16) + i) as u32 % 31)).collect();
                let pages = pages(&ids);
                let meta = meta(if random & 1 == 0 { SnapshotKind::Prompt } else { SnapshotKind::Turn },
                    &[step, random as u32], random & 2 == 0);
                // Exercise independent bank clocks and pin exclusion between stores.
                if step % 5 == 0 {
                    let key = old.snapshots.keys().copied().min();
                    if let Some(key) = key {
                        old.pin(key); new.pin(key);
                        let tokens = old.snapshots[&key].meta.tokens.clone();
                        old.lookup(&tokens, step as u64); new.lookup(&tokens, step as u64);
                    }
                }
                let headroom = if step % 3 == 0 { [512, 128, 64, 32, 0] } else { [0; 5] };
                let (old_plan, expected) = retry_pressure(&mut old, &meta, &pages, headroom);
                let (actual, _) = new.make_room(&meta, &pages, headroom);
                let new_plan = new.plan_store(meta, &pages).ok();
                assert_eq!(actual, expected, "step {step} order {order:?}");
                assert_eq!(new_plan.is_some(), old_plan.is_some());
                if let (Some(a), Some(b)) = (old_plan, new_plan) {
                    // Failed plans used keys only on success, so these must stay in sync.
                    assert_eq!(old.commit_store(a, step as u64), new.commit_store(b, step as u64));
                }
                assert_eq!(old.bytes_used(), new.bytes_used());
                if step % 7 == 0 {
                    let mut keys: Vec<_> = old.snapshots.keys().copied().collect(); keys.sort_unstable();
                    if let Some(key) = keys.into_iter().find(|k| old.snapshots[k].pins > 0) {
                        old.unpin(key); new.unpin(key);
                    }
                }
            }
        }
    }

    // Reference: the former allocate/fail/evict-one loop, extended to the same
    // free-class target. Trial plans are rolled back without consuming a key.
    fn retry_pressure(store: &mut Snapshots, meta: &SnapshotMeta,
        pages: &[Vec<DevicePageId>; PAGE_BANKS], headroom: [u64; Class::ALL.len()]) -> (Option<StorePlan>, Vec<Key>) {
        let demand = |store: &Snapshots| {
            let layout = store.pool.layout();
            [pages[..crate::COMPRESSORS].iter().flatten().filter(|id| !store.device_map.contains_key(id)).count() as u64,
                1, u64::from(meta.has_draft && layout.draft > 0), u64::from(layout.scores > 0),
                pages[crate::DRAFT_PAGE_BANK].iter().filter(|id| !store.device_map.contains_key(id)).count() as u64]
        };
        let pressure = !store.pool.can_take(demand(store));
        let mut victims = Vec::new();
        loop {
            let incoming = demand(store);
            let ready = !pressure || store.pool.can_take(store.pool.pressure_target(incoming, headroom));
            if let Ok(plan) = store.plan_store(meta.clone(), pages) {
                if ready { return (Some(plan), victims); }
                store.abort_store(plan);
                store.next_key -= 1;
            }
            if let Some((key, _)) = store.evict_one() { victims.push(key); }
            else { return (store.plan_store(meta.clone(), pages).ok(), victims); }
        }
    }

    /// Metadata-only CPU measurement: real slab geometry/occupancy, no pinned payload or DMA.
    #[test]
    #[ignore = "CPU benchmark: run explicitly in release mode with --nocapture"]
    fn full_cache_store_cpu_benchmark() {
        use std::time::Instant;
        let chunk = 256u64 << 20;
        let layout = Layout::family(455680, 2720064, 0);
        let geometry = cuteafd_core::prefix::HostCacheGeometry { unit_rows: 512,
            page_bytes: layout.page as u64, mark_bytes: layout.tail as u64, draft_bytes: 0, draft_page_bytes: 0 };
        let [page, tail, draft, draft_page] = geometry.eviction_headroom_bytes(
            cuteafd_core::prefix::DEFAULT_HOST_CACHE_EVICT_TOKENS).unwrap();
        let headroom = [page, tail, draft, 0, draft_page];
        let budget = 32 << 30;
        let build = || {
            let mut memory = crate::pool::testing::FakePinned::new(usize::MAX);
            let pool = SlabPool::new(budget, chunk as usize, layout, &mut memory).unwrap();
            let mut store = Snapshots::with_rule(pool, ReuseRule::EXACT, EvictionOrder::LeastRecent);
            for n in 0..2000u32 {
                let unique = 31 + u32::from(n % 5 == 0);
                let mut ids: Vec<_> = (0..512 - unique).map(id).collect();
                ids.extend((0..unique).map(|p| id(1000 + n * 64 + p)));
                let mut tokens = vec![0; 256 * 1024]; tokens[0] = n;
                let plan = store.plan_store(SnapshotMeta { kind: SnapshotKind::Turn, tokens,
                    end: 256 * 1024, has_draft: false }, &pages(&ids)).unwrap();
                store.commit_store(plan, n as u64).expect("commit");
            }
            store
        };
        for (name, bulk, overage) in [("retry-minimum", false, [0; 5]),
            ("retry-headroom", false, headroom), ("bulk-headroom", true, headroom)] {
            let (mut elapsed, mut victims, mut evicting) = (0u128, 0, 0);
            let stores = 64u32;
            for sample in 0..5 {
                let mut store = build();
                assert_eq!(store.len(), 2000);
                for n in 0..stores {
                    // Shared prompt/turn-style pages plus ~31 fresh pages per store.
                    let unique = 31 + u32::from(n % 5 == 0);
                    let mut ids: Vec<_> = (0..512 - unique).map(id).collect();
                    ids.extend((0..unique).map(|p| id(1_000_000 + (sample * stores + n) * 64 + p)));
                    let incoming = pages(&ids);
                    let mut tokens = vec![0; 256 * 1024]; tokens[0] = 1_000_000 + sample * stores + n;
                    let meta = SnapshotMeta { kind: SnapshotKind::Turn, tokens, end: 256 * 1024, has_draft: false };
                    let start = Instant::now();
                    let (plan, count) = if bulk {
                        let (keys, _) = store.make_room(&meta, &incoming, overage);
                        (store.plan_store(meta, &incoming).unwrap(), keys.len())
                    } else {
                        let (plan, keys) = retry_pressure(&mut store, &meta, &incoming, overage);
                        (plan.unwrap(), keys.len())
                    };
                    victims += count;
                    evicting += usize::from(count > 0);
                    store.commit_store(plan, (2000 + n) as u64).expect("commit");
                    elapsed += start.elapsed().as_nanos();
                }
            }
            let total = 5 * stores as usize;
            println!("full-cache store arm={name} initial_snapshots=2000 prompt_tokens=262144 pool_tokens=2097152 concurrency=16 budget={budget} stores={total} mean_us={:.3} evicting_share={:.4} victims_per_evict={:.3}",
                elapsed as f64 / (total as f64 * 1000.0), evicting as f64 / total as f64,
                victims as f64 / evicting.max(1) as f64);
        }
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "unpin of an unpinned snapshot")]
    fn unpin_of_unpinned_snapshot_panics_in_debug() {
        let mut store = snapshots(1 << 30);
        let plan = store
            .plan_store(meta(SnapshotKind::Turn, &[1], false), &pages(&[id(1)]))
            .expect("plan");
        let key = store.commit_store(plan, 0).expect("commit");
        store.unpin(key);
    }

    /// Deterministic xorshift64*: the property suite's only source of randomness.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn below(&mut self, n: usize) -> usize {
            if n == 0 { 0 } else { (self.next() % n as u64) as usize }
        }
    }

    /// A measured serving shape: 3,184 resident snapshots (`resident_snapshots`), 146k tokens
    /// each on average (`prefix.hit_tokens / prefix.hits`), 80 lineages (`entries_prompt`)
    /// sharing a system prompt, a full pool. The slice sort paid 1.21-1.39 s per store there.
    /// Bar: 5 ms = 5 % of that run's decode round (101 ms = 57.39 s / 566 rounds).
    #[test]
    #[ignore = "CPU benchmark (~1.9 GiB fixture, 5 ms bar): run explicitly in release mode with --nocapture"]
    fn make_room_cost_is_independent_of_shared_prefix_length() {
        const SNAPSHOTS: usize = 3184;
        const LINEAGES: usize = 80;
        const MEAN_TOKENS: usize = 146_000;
        const STEP: usize = 300;
        const SYSTEM: usize = 2048;
        let layout = Layout::family(64, 64, 0);
        let mut store = super::testing::snapshots_with_layout(SNAPSHOTS as u64 * 64, layout);
        let no_pages = pages(&[]);
        let depth = SNAPSHOTS.div_ceil(LINEAGES);
        let longest = MEAN_TOKENS + depth * STEP;
        let lineage = |l: usize| -> Vec<u32> {
            (0..longest as u32).map(|i| if (i as usize) < SYSTEM { i }
                else { 1_000_000 + (l as u32) * 7919 + i }).collect()
        };
        let mut last_of = Vec::new();
        let mut stored = 0;
        for l in 0..LINEAGES {
            let base = lineage(l);
            let count = (SNAPSHOTS - stored).min(if l < SNAPSHOTS % LINEAGES || SNAPSHOTS % LINEAGES == 0
                { depth } else { depth - 1 });
            let mut last = None;
            for j in 0..count {
                let len = MEAN_TOKENS - (depth / 2) * STEP + j * STEP;
                let kind = if j % 2 == 0 { SnapshotKind::Prompt } else { SnapshotKind::Turn };
                let plan = store.plan_store(meta(kind, &base[..len], false), &no_pages)
                    .expect("the pool holds every live snapshot");
                last = store.commit_store(plan, stored as u64);
                stored += 1;
            }
            last_of.push(last.expect("every lineage has a snapshot"));
        }
        assert_eq!(store.len(), SNAPSHOTS);
        assert!(!store.pool.can_take([0, 1, 0, 0, 0]), "the pool is full");
        let mean = store.snapshots.values().map(|s| s.meta.tokens.len()).sum::<usize>() / SNAPSHOTS;
        assert!(mean.abs_diff(MEAN_TOKENS) < 1000, "mean resident length {mean}");
        // Lineage 0 continues: its longest snapshot becomes an ancestor, so the least-recent
        // leaf is lineage 1's longest.
        let incoming = meta(SnapshotKind::Turn, &lineage(0), false);
        let started = std::time::Instant::now();
        let (victims, _) = store.make_room(&incoming, &no_pages, [0; 5]);
        let elapsed = started.elapsed();
        println!("make_room snapshots={SNAPSHOTS} mean_tokens={mean} lineages={LINEAGES} elapsed_us={}",
            elapsed.as_micros());
        assert_eq!(victims, vec![last_of[1]], "one least-recent leaf makes room");
        assert!(elapsed <= std::time::Duration::from_millis(5),
            "make_room took {elapsed:?} over {SNAPSHOTS} snapshots of ~{MEAN_TOKENS} tokens (bar 5 ms)");
    }

    /// 200 random stores per seed with forks, shared prefixes across stride boundaries,
    /// equal-length siblings, duplicates across banks, prefixes stored after their
    /// descendants, lookups, pins and removals: the victim sequence equals the slice sort's.
    #[test]
    fn the_chain_order_is_the_slice_order() {
        const STRIDE: usize = 4096;
        const MAX_LEN: usize = 3 * STRIDE + 600;
        for seed in [0x5eed_u64, 0xC0FFEE] {
            let mut rng = Rng(seed);
            let mut store = snapshots(1 << 34);
            let no_pages = pages(&[]);
            let systems: Vec<Vec<u32>> = (0..3)
                .map(|_| (0..2 * STRIDE + 17).map(|_| rng.below(1000) as u32).collect()).collect();
            let mut history: Vec<Vec<u32>> = Vec::new();
            let mut pinned: Vec<Key> = Vec::new();
            let mut stores = 0;
            let mut step = 0u64;
            let cut_point = |rng: &mut Rng, len: usize| -> usize {
                if rng.below(2) == 0 {
                    let k = rng.below(len / STRIDE + 1) * STRIDE;
                    (k + rng.below(3)).saturating_sub(1).min(len)
                } else { rng.below(len + 1) }
            };
            let derive = |rng: &mut Rng, history: &[Vec<u32>]| -> Vec<u32> {
                let fresh = |rng: &mut Rng| {
                    let mut t = systems[rng.below(3)].clone();
                    t.truncate(rng.below(t.len() + 1));
                    let extra = rng.below(MAX_LEN - t.len());
                    t.extend((0..extra).map(|_| rng.below(1000) as u32));
                    t
                };
                if history.is_empty() { return fresh(rng); }
                let parent = &history[rng.below(history.len())];
                match rng.below(6) {
                    0 => fresh(rng),
                    1 | 2 => {
                        let mut t = parent[..cut_point(rng, parent.len())].to_vec();
                        let room = MAX_LEN.saturating_sub(t.len());
                        let extra = if rng.below(4) == 0 { rng.below(3) } else { rng.below(room + 1) };
                        t.extend((0..extra.min(room)).map(|_| rng.below(1000) as u32));
                        t
                    }
                    3 => {
                        let mut t = parent.clone();
                        if let Some(last) = t.last_mut() { *last = (*last + 1 + rng.below(5) as u32) % 1000; }
                        t
                    }
                    4 => parent[..cut_point(rng, parent.len())].to_vec(),
                    _ => parent.clone(),
                }
            };
            let check = |store: &Snapshots, rng: &mut Rng, history: &[Vec<u32>]| {
                assert_eq!(store.chained_snapshots(), store.len(),
                    "every resident snapshot carries a chunk-hash chain");
                assert_eq!(store.ancestors.chains.len(), store.len(),
                    "no orphan chains in ancestor index");
                assert_eq!(store.ancestors.extenders.len(), store.len(),
                    "no orphan extenders in ancestor index");
                assert_eq!(store.least_recent_candidates(None),
                    store.least_recent_candidates_by_slices(None), "victim order, no incoming");
                let incoming = meta(SnapshotKind::Turn, &derive(rng, history), false);
                assert_eq!(store.least_recent_candidates(Some(&incoming)),
                    store.least_recent_candidates_by_slices(Some(&incoming)),
                    "victim order with an incoming store of {} tokens", incoming.tokens.len());
            };
            while stores < 200 {
                step += 1;
                match rng.below(20) {
                    0..=10 => {
                        let tokens = derive(&mut rng, &history);
                        let kind = if rng.below(2) == 0 { SnapshotKind::Prompt } else { SnapshotKind::Turn };
                        let plan = store.plan_store(meta(kind, &tokens, false), &no_pages).expect("plan");
                        if store.commit_store(plan, step).is_some() {
                            history.push(tokens);
                            stores += 1;
                            if stores % 25 == 0 { check(&store, &mut rng, &history); }
                        }
                    }
                    11 | 12 if !history.is_empty() => {
                        let tokens = history[rng.below(history.len())].clone();
                        store.lookup(&tokens, step);
                    }
                    13 if !store.is_empty() => {
                        let keys: Vec<Key> = store.snapshots.keys().copied().collect();
                        let key = keys[rng.below(keys.len())];
                        store.pin(key);
                        pinned.push(key);
                    }
                    14 if !pinned.is_empty() => {
                        let key = pinned.swap_remove(rng.below(pinned.len()));
                        store.unpin(key);
                    }
                    15 | 16 => {
                        let expected = store.least_recent_candidates_by_slices(None).first().copied();
                        assert_eq!(store.evict_one().map(|(key, _)| key), expected, "evict_one victim");
                    }
                    17 if !store.is_empty() => {
                        let keys: Vec<Key> = store.snapshots.keys().copied().collect();
                        let key = keys[rng.below(keys.len())];
                        store.remove(key);
                        pinned.retain(|&k| k != key);
                    }
                    _ => {}
                }
            }
            check(&store, &mut rng, &history);
            for key in pinned.drain(..) { store.unpin(key); }
            while let Some(expected) = store.least_recent_candidates_by_slices(None).first().copied() {
                assert_eq!(store.evict_one().map(|(key, _)| key), Some(expected), "drain victim");
            }
            assert!(store.is_empty());
            assert!(store.ancestors.chains.is_empty(), "chains empty after drain");
            assert!(store.ancestors.ends.is_empty(), "ends empty after drain");
            assert!(store.ancestors.through.is_empty(), "through empty after drain");
            assert!(store.ancestors.extenders.is_empty(), "extenders empty after drain");
        }
    }

    /// Compact deterministic counterpart to `make_room_cost_is_independent_of_shared_prefix_length`:
    /// verifies multi-lineage leaf selection against the slice-sort oracle and asserts that
    /// `strict_prefixes` only probes `ends` buckets along the incoming lineage's hash chain.
    #[test]
    fn make_room_shared_lineages_evicts_leaf_with_bounded_bucket_probes() {
        const LINEAGES: usize = 8;
        const DEPTH: usize = 8;
        const SNAPSHOTS: usize = LINEAGES * DEPTH;
        const SYSTEM: usize = 2048;
        const BASE_LEN: usize = 2 * HASH_STRIDE + 128;
        const STEP: usize = 300;
        let layout = Layout::family(64, 64, 0);
        let mut store = super::testing::snapshots_with_layout(SNAPSHOTS as u64 * 64, layout);
        let no_pages = pages(&[]);
        let longest = BASE_LEN + DEPTH * STEP;
        let lineage = |l: usize| -> Vec<u32> {
            (0..longest as u32).map(|i| if (i as usize) < SYSTEM { i }
                else { 1_000_000 + (l as u32) * 7919 + i }).collect()
        };
        let mut last_of = Vec::new();
        let mut stored = 0u64;
        for l in 0..LINEAGES {
            let base = lineage(l);
            let mut last = None;
            for j in 0..DEPTH {
                let len = BASE_LEN + j * STEP;
                let kind = if j % 2 == 0 { SnapshotKind::Prompt } else { SnapshotKind::Turn };
                let plan = store.plan_store(meta(kind, &base[..len], false), &no_pages)
                    .expect("pool holds fixture");
                last = store.commit_store(plan, stored);
                stored += 1;
            }
            last_of.push(last.expect("non-empty lineage"));
        }
        assert_eq!(store.len(), SNAPSHOTS);
        assert!(!store.pool.can_take([0, 1, 0, 0, 0]), "pool is full");
        let incoming = meta(SnapshotKind::Turn, &lineage(0), false);
        let chain = chunk_chain(&incoming.tokens);
        // Only lineage 0's `DEPTH` snapshots sit in `ends` buckets along `incoming`'s chain;
        // none of the other 7 lineages' snapshots are probed during `make_room`.
        let probed: usize = chain.iter().enumerate()
            .filter_map(|(k, &hash)| store.ancestors.ends.get(&(k, hash)))
            .map(Vec::len)
            .sum();
        assert_eq!(probed, DEPTH, "only the extending lineage's buckets are probed");
        let expected = store.least_recent_candidates_by_slices(Some(&incoming));
        assert_eq!(store.least_recent_candidates(Some(&incoming)), expected);
        let (victims, _) = store.make_room(&incoming, &no_pages, [0; 5]);
        assert_eq!(victims, vec![last_of[1]], "lineage 0 leaf became ancestor; lineage 1 leaf evicted");
    }

    /// Boundary cases for `AncestorIndex`: empty store, single entry, all-pinned, empty token
    /// slice across `HASH_STRIDE`, and confirming `EvictionOrder::Banks` never populates it.
    #[test]
    fn ancestor_index_edge_cases_and_cleanup() {
        let no_pages = pages(&[]);
        // Empty store, single entry, all-pinned, and empty-token prefix across stride boundary.
        let mut store = snapshots(1 << 30);
        let ext_incoming = meta(SnapshotKind::Turn, &[1, 2, 3], false);
        assert!(store.least_recent_candidates(None).is_empty());
        assert!(store.least_recent_candidates(Some(&ext_incoming)).is_empty());
        assert!(store.evict_one().is_none());

        let p0 = store.plan_store(meta(SnapshotKind::Prompt, &[], false), &no_pages).unwrap();
        let k_empty = store.commit_store(p0, 1).expect("commit");
        assert_eq!(store.least_recent_candidates(None), vec![k_empty]);
        assert_eq!(store.least_recent_candidates(Some(&ext_incoming)), vec![k_empty]);
        store.pin(k_empty);
        assert!(store.least_recent_candidates(None).is_empty());
        assert!(store.evict_one().is_none());
        store.unpin(k_empty);

        let stride_tokens: Vec<u32> = (0..HASH_STRIDE as u32 + 5).collect();
        let p1 = store.plan_store(meta(SnapshotKind::Turn, &stride_tokens, false), &no_pages).unwrap();
        let k_long = store.commit_store(p1, 2).expect("commit");
        assert_eq!(store.least_recent_candidates(None), vec![k_long, k_empty]);
        assert_eq!(store.evict_one().map(|(k, _)| k), Some(k_long));
        assert_eq!(store.evict_one().map(|(k, _)| k), Some(k_empty));
        assert!(store.ancestors.chains.is_empty() && store.ancestors.ends.is_empty()
            && store.ancestors.through.is_empty() && store.ancestors.extenders.is_empty());

        // Banks eviction order skips AncestorIndex entirely (while resident and after drain).
        let mut banks = super::testing::snapshots_ordered(1 << 30, EvictionOrder::Banks);
        let bp = banks.plan_store(meta(SnapshotKind::Prompt, &stride_tokens[..HASH_STRIDE], false), &no_pages).unwrap();
        banks.commit_store(bp, 1).expect("commit");
        let bt = banks.plan_store(meta(SnapshotKind::Turn, &stride_tokens, false), &no_pages).unwrap();
        banks.commit_store(bt, 2).expect("commit");
        assert!(banks.ancestors.chains.is_empty() && banks.ancestors.ends.is_empty()
            && banks.ancestors.through.is_empty() && banks.ancestors.extenders.is_empty(),
            "Banks mode must not populate AncestorIndex");
        while banks.evict_one().is_some() {}
        assert!(banks.is_empty());
    }
}
