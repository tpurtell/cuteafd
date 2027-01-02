//! Process-wide ledger of every device, pinned-host and managed allocation made
//! through [`crate::NativeLibrary`].
//!
//! Every allocation constructor states a [`Tag`]: its [`MemoryKind`] and owner.
//! A thread-local scope stack adds context only (a sub-owner label, the
//! checkpoint tensor and resident format a weight reader is uploading); it
//! never decides the kind. Frees look the pointer up, so the ledger always
//! holds the live bytes. Memory the runtime takes without this library
//! (context, modules, cuBLAS, graph executables) is a measured residual: the
//! gap between the ledger and `cudaMemGetInfo`.

pub mod fault;
pub mod load_diagnostic;
pub mod physical_observation;

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock, Weak};

pub use cuteafd_core::memory_layout::{MemoryKind, Tag};

/// Which pool an allocation came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Space {
    Device,
    Pinned,
    Managed,
    /// Native malloc backing registered for RDMA, not CUDA-pinned storage.
    Host,
    /// GB10 display carveout lent by spark-attic: device memory outside
    /// `MemAvailable`, charged against the lendable size only (#2546).
    Carveout,
}

impl Space {
    pub fn label(self) -> &'static str {
        match self {
            Self::Device => "device",
            Self::Pinned => "pinned",
            Self::Managed => "managed",
            Self::Host => "host",
            Self::Carveout => "carveout",
        }
    }
}

#[derive(Default)]
struct Context {
    scopes: Vec<&'static str>,
    site: Option<&'static std::panic::Location<'static>>,
    /// The owner tag ([`owner`]): survives nested category scopes.
    owner: Option<&'static str>,
    tensor: Option<&'static str>,
    /// The full checkpoint name behind `tensor` (dual-format detection per tensor).
    name: Option<&'static str>,
    format: Option<&'static str>,
}

thread_local! {
    static CONTEXT: RefCell<Context> = RefCell::new(Context::default());
}

#[derive(Clone, Copy, Debug)]
struct Live {
    pinned_unchanged: Option<i32>,
    key: Key,
    bytes: usize,
    carveout_pad: usize,
    endpoint: Option<usize>,
    name: Option<&'static str>,
    site: &'static std::panic::Location<'static>,
    native_site: Option<&'static str>,
}

/// Aggregation key: pool, device (-1 for host memory), category, tensor stem
/// (layer indices replaced by `*`) and resident format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Key {
    pub space: Space,
    pub device: i32,
    /// What the allocation is, required at every constructor.
    pub tag: Tag,
    /// Innermost context scope; the tag's owner when no scope is open.
    pub scope: &'static str,
    /// The enclosing accounting [`owner`] guard, if any: what plan == runtime
    /// checks sum with [`Snapshot::by_owner`]. Distinct from `tag.owner` (the
    /// component that made the allocation): a tag never sets or replaces it, so
    /// removing a guard drops its bytes from those checks. Category scopes nested
    /// inside an owner (`sampler`, `workspace/fp8-linear`) relabel `scope` but keep it.
    pub owner: Option<&'static str>,
    pub tensor: Option<&'static str>,
    pub format: Option<&'static str>,
}

#[derive(Default)]
struct State {
    live: HashMap<usize, Live>,
    /// Entries detached before a fallible native release, keyed by pointer with
    /// a monotonic nonzero token so a late commit/rollback never touches a newer
    /// allocation or pending free at the same address. Strictly disjoint from
    /// `live`; their bytes stay counted in `totals`, `current`, `peak`, and
    /// `carveout_pad` until committed or observed recycled.
    pending_frees: HashMap<usize, (u64, Live)>,
    /// Overflow stack for threads with > `NATIVE_PENDING_SLOTS` simultaneously
    /// nested native frees, keyed by `(tid, ptr, token)` so native TLS tracking
    /// never needs a destructor-bearing heap container.
    pending_free_overflow: Vec<(u64, usize, u64)>,
    next_free_token: u64,
    /// Non-scale formats each full tensor name was uploaded in, per device.
    formats: BTreeMap<(i32, &'static str), Vec<&'static str>>,
    totals: BTreeMap<Key, (usize, usize)>,
    peak: BTreeMap<(Space, i32), usize>,
    current: BTreeMap<(Space, i32), usize>,
    audits: Vec<Weak<Mutex<AuditEvents>>>,
    /// Physical bytes a mapped backing reserves beyond any allocation request,
    /// by pool, device and owner. See [`record_unclaimed`].
    unclaimed: BTreeMap<(Space, i32), BTreeMap<MeasuredOwner, usize>>,
    /// Extra 2 MiB slice-rounding tail bytes inside live carveout-backed arenas
    /// (`range_bytes(arena) - arena`), per device. Already charged inside the
    /// live carveout/tail rows; tracked separately so worker workspace deltas
    /// attribute the pad to weights rather than execution workspace.
    carveout_pad: BTreeMap<i32, usize>,
    ready: bool,
    post_ready_bytes: usize,
    post_ready_sites: BTreeMap<&'static std::panic::Location<'static>, usize>,
    post_ready_native_sites: BTreeMap<&'static str, usize>,
}

impl State {
    /// Every physically held backing: live entries plus in-flight frees not yet
    /// committed or observed recycled. Disjoint by invariant.
    fn held_allocations(&self) -> impl Iterator<Item = (usize, &Live)> {
        self.live
            .iter()
            .map(|(&address, live)| (address, live))
            .chain(self.pending_frees.iter().map(|(&address, (_, live))| (address, live)))
    }

    fn held_count(&self) -> usize {
        self.live.len() + self.pending_frees.len()
    }
}

/// An actual native allocation, before aggregation removes pointer identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocationRecord {
    pub address: usize,
    pub key: Key,
    pub bytes: usize,
    /// Native endpoint owning an RDMA ring; never the backing address.
    pub endpoint: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocationEvent {
    Allocated(AllocationRecord),
    Freed(AllocationRecord),
    /// Ownership metadata changed without a new physical allocation.
    Enriched(AllocationRecord),
    /// The allocator reused an address whose release bypassed this ledger.
    /// This is not evidence of a free at the time the reuse was observed.
    UnobservedRelease(AllocationRecord),
}

#[derive(Default)]
struct AuditEvents {
    events: Vec<AllocationEvent>,
}

/// Caller-owned, startup-only history. Dropping this handle stops recording;
/// the process ledger retains only a weak subscription, never the history.
pub struct AllocationAudit {
    initial: Vec<AllocationRecord>,
    events: Arc<Mutex<AuditEvents>>,
}

#[derive(Debug)]
pub struct AllocationHistory {
    pub initial: Vec<AllocationRecord>,
    pub events: Vec<AllocationEvent>,
    pub final_allocations: Vec<AllocationRecord>,
}

impl AllocationAudit {
    pub fn begin() -> Self {
        let events = Arc::new(Mutex::new(AuditEvents::default()));
        let mut state = state().lock().unwrap_or_else(|e| e.into_inner());
        let initial = live_allocations(&state);
        state.audits.retain(|audit| audit.strong_count() != 0);
        state.audits.push(Arc::downgrade(&events));
        Self { initial, events }
    }

    /// Position in the ordered stream at an existing startup boundary. This
    /// neither synchronizes CUDA nor changes the lifetime of any allocation.
    pub fn checkpoint(&self) -> usize {
        self.events.lock().unwrap_or_else(|e| e.into_inner()).events.len()
    }

    /// Sample exact live backing and its event position under the same ledger
    /// lock, so a worker allocation cannot fall between those observations.
    pub fn checkpoint_allocations(&self) -> (usize, Vec<AllocationRecord>) {
        let state = state().lock().unwrap_or_else(|e| e.into_inner());
        let position = self.events.lock().unwrap_or_else(|e| e.into_inner()).events.len();
        (position, live_allocations(&state))
    }

    /// Close the subscription under the allocator's lock before taking history.
    pub fn finish(self) -> AllocationHistory {
        let mut state = state().lock().unwrap_or_else(|e| e.into_inner());
        state.audits.retain(|audit| !audit.ptr_eq(&Arc::downgrade(&self.events))
            && audit.strong_count() != 0);
        let events = std::mem::take(&mut self.events.lock().unwrap_or_else(|e| e.into_inner()).events);
        AllocationHistory { initial: self.initial, events, final_allocations: live_allocations(&state) }
    }
}

fn live_allocations(state: &State) -> Vec<AllocationRecord> {
    let mut allocations = state.held_allocations().map(|(address, live)| AllocationRecord {
        address, key: live.key, bytes: live.bytes, endpoint: live.endpoint,
    }).collect::<Vec<_>>();
    allocations.sort_unstable_by_key(|record| (record.key.space, record.key.device, record.address));
    allocations
}

/// Pointer-level snapshot of all currently tracked native owners.
pub fn allocations() -> Vec<AllocationRecord> {
    live_allocations(&state().lock().unwrap_or_else(|e| e.into_inner()))
}


fn audit_event(state: &mut State, event: AllocationEvent) {
    state.audits.retain(|audit| {
        let Some(audit) = audit.upgrade() else { return false };
        audit.lock().unwrap_or_else(|e| e.into_inner()).events.push(event);
        true
    });
}

fn state() -> &'static Mutex<State> {
    static STATE: OnceLock<Mutex<State>> = OnceLock::new();
    STATE.get_or_init(Default::default)
}

/// Interns a label so it can live in the ledger for the life of the process.
/// The label set is small (categories, tensor stems, formats).
pub fn intern(label: &str) -> &'static str {
    static LABELS: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
    let mut labels = LABELS.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&existing) = labels.get(label) {
        return existing;
    }
    let leaked: &'static str = Box::leak(label.to_owned().into_boxed_str());
    labels.insert(leaked);
    leaked
}

/// `model.layers.12.mlp.experts.7.w1` -> `model.layers.*.mlp.experts.*.w1`.
pub fn tensor_stem(name: &str) -> String {
    name.split('.')
        .map(|part| if !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()) { "*" } else { part })
        .collect::<Vec<_>>()
        .join(".")
}

/// Scope guard: allocations on this thread are labelled `label` until it drops.
/// Nested scopes replace the label (the innermost wins) and restore it after.
#[must_use = "the scope ends when the guard drops"]
pub struct Scope {
    depth: usize,
    tensor: Option<&'static str>,
    format: Option<&'static str>,
}

pub fn scope(label: &'static str) -> Scope {
    CONTEXT.with(|context| {
        let mut context = context.borrow_mut();
        context.scopes.push(label);
        context.name = None;
        Scope { depth: context.scopes.len(), tensor: context.tensor.take(), format: context.format.take() }
    })
}

/// [`scope`] with a runtime label (interned).
pub fn scope_owned(label: &str) -> Scope {
    scope(intern(label))
}

impl Drop for Scope {
    fn drop(&mut self) {
        CONTEXT.with(|context| {
            let mut context = context.borrow_mut();
            context.scopes.truncate(self.depth.saturating_sub(1));
            context.tensor = self.tensor;
            context.name = None;
            context.format = self.format;
        });
    }
}

/// Owner guard: allocations on this thread carry `label` as their owner until
/// it drops, whatever category scopes nest inside it (the innermost owner wins
/// and the previous one is restored). Plan == runtime checks sum by owner.
#[must_use = "the owner tag ends when the guard drops"]
pub struct Owner(Option<&'static str>);

pub fn owner(label: &str) -> Owner {
    let label = intern(label);
    CONTEXT.with(|context| Owner(context.borrow_mut().owner.replace(label)))
}

impl Drop for Owner {
    fn drop(&mut self) {
        CONTEXT.with(|context| context.borrow_mut().owner = self.0);
    }
}

/// Names the checkpoint tensor the next allocations on this thread hold.
/// Cleared by the enclosing [`scope`] when it ends.
pub fn tensor(name: &str) {
    let stem = intern(&tensor_stem(name));
    let full = intern(name);
    CONTEXT.with(|context| {
        let mut context = context.borrow_mut();
        context.tensor = Some(stem);
        context.name = Some(full);
    });
}

/// Names the work itself when it is not a checkpoint tensor (a decode graph's
/// shape key, a scratch region): a failure or live row on this thread reports
/// it as `tensor` without a `tensor_stem`, so it never joins the weights table.
#[must_use = "the subject ends when the guard drops"]
pub struct Subject(Option<&'static str>);

pub fn subject(label: &str) -> Subject {
    let label = intern(label);
    CONTEXT.with(|context| Subject(context.borrow_mut().name.replace(label)))
}

impl Drop for Subject {
    fn drop(&mut self) {
        CONTEXT.with(|context| context.borrow_mut().name = self.0);
    }
}

/// Format guard: allocations on this thread are tagged with this resident
/// format (`bf16`, `fp8`, `fp8-scale`, ...) until it drops.
#[must_use = "the format tag ends when the guard drops"]
pub struct Format(Option<&'static str>);

pub fn format(label: &'static str) -> Format {
    CONTEXT.with(|context| Format(context.borrow_mut().format.replace(label)))
}

impl Drop for Format {
    fn drop(&mut self) {
        CONTEXT.with(|context| context.borrow_mut().format = self.0);
    }
}

/// Preserve an owning wrapper's caller through device-selection closures.
#[must_use]
pub struct AllocationSite(Option<&'static std::panic::Location<'static>>);

pub fn allocation_site(site: &'static std::panic::Location<'static>) -> AllocationSite {
    AllocationSite(CONTEXT.with(|context| context.borrow_mut().site.replace(site)))
}

impl Drop for AllocationSite {
    fn drop(&mut self) {
        CONTEXT.with(|context| context.borrow_mut().site = self.0);
    }
}

fn current_key(space: Space, device: i32, tag: Tag) -> (Key, Option<&'static str>) {
    CONTEXT.with(|context| {
        let context = context.borrow();
        (Key {
            space,
            device,
            tag,
            scope: context.scopes.last().copied().unwrap_or(tag.owner),
            owner: context.owner,
            tensor: context.tensor,
            format: context.format,
        }, context.name)
    })
}

/// A tag whose owner is built at runtime (`kv/step5-pages`, a per-rank name):
/// the owner is interned for the life of the process.
pub fn tag(kind: MemoryKind, owner: &str) -> Tag {
    Tag::new(kind, intern(owner))
}

/// The two tags a native media runtime (vision, audio, PCM tower) receives at
/// create: its immutable weight arena and its scratch arena. After create,
/// Rust reads the runtime's backings and records each with [`record_tagged`]
/// under these tags, then detaches them before destroy and commits each one
/// native reports freed (restoring any backing whose free failed).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaTags {
    pub weights: Tag,
    pub workspace: Tag,
}

impl MediaTags {
    /// `tower` names the encoder (`muse/vision`, `mimo/audio`, ...).
    pub fn new(tower: &str) -> Self {
        Self { weights: tag(MemoryKind::Weights, tower), workspace: tag(MemoryKind::Workspace, tower) }
    }
}

/// Records native backing this library did not allocate itself (a media
/// runtime's weights and scratch, read back after create) under its tag.
/// Retire it with [`record_released`] **before** releasing the backing when
/// release is infallible, or via [`begin_free`] before a fallible release.
#[track_caller]
pub fn record_tagged(space: Space, device: i32, ptr: usize, bytes: usize, tag: Tag) {
    record_backing(space, device, ptr, bytes, 0, None, None, tag);
}

/// Retires backing recorded by [`record_tagged`] before its backing is freed
/// so a concurrent allocation reusing `ptr` cannot lose its ledger entry.
pub fn record_released(ptr: usize) {
    record_free(ptr);
}

/// The measured, driver-side source of physical bytes that no allocation
/// request describes. Closed on purpose: the graph arena observer subtracts
/// every recorded owner from its untracked residual, so a free-form label could
/// hide real graph growth. A new variant needs its own measurement at the site
/// that owns the cost, a name that identifies that site, and a test pinning
/// both.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MeasuredOwner {
    /// Device page tables a mapped pinned host pool reserves in each context it
    /// is registered with, measured before/after the pool maps its chunks.
    /// `chunks` names the pool size that was measured.
    PinnedHostMapping { chunks: usize },
    /// Physical device bytes sampled across strict outbound DMA registration.
    ExpertWritebackRegistration,
}

/// Every source allowed to publish an unclaimed row. Closed and explicit: the
/// graph arena observer subtracts every recorded owner from its untracked
/// residual, so an unvetted source would let arbitrary bytes hide real graph
/// growth. Add a source only with a measured driver-side cost at a named
/// construction site.
pub const MEASURED_SOURCES: &[&str] = &["pinned host mapping", "expert writeback registration"];

fn measured_source_allowed(source: &str) -> bool {
    MEASURED_SOURCES.contains(&source)
}

impl MeasuredOwner {
    /// The vetted source this owner publishes under.
    pub fn source(self) -> &'static str {
        match self {
            Self::PinnedHostMapping { .. } => "pinned host mapping",
            Self::ExpertWritebackRegistration => "expert writeback registration",
        }
    }

    /// The owner's name in snapshots and `/v1/stats`; interned so repeated
    /// snapshots compare cheaply.
    pub fn label(self) -> &'static str {
        match self {
            Self::ExpertWritebackRegistration => self.source(),
            Self::PinnedHostMapping { chunks } =>
                intern(&format!("{}: {chunks} chunks", self.source())),
        }
    }
}

/// Records physical bytes a backing reserves beyond any allocation request, so
/// they have a named owner instead of reading as unattributed growth. Mapped
/// pinned host memory is the case today: registering a host chunk maps it into
/// every device context, and each context's page tables grow by the mapped size
/// divided by the driver's ratio (SM120: 512). No allocation request describes
/// that memory, so it can neither enter `totals` nor carry the request rounding
/// of [`Snapshot::granularity`]; callers measure it once, with a before/after
/// physical sample at the construction site that owns the mapping. Zero bytes
/// is not a measurement and records nothing. The graph arena observer subtracts
/// the live total from its untracked residual, so a measured owner created
/// after the observer's seed never funds the graph level or its reserve.
///
/// Accumulator: a repeated call for the same owner adds to its live bytes. An
/// owner whose source is not in [`MEASURED_SOURCES`] is refused, so this
/// registry cannot become a catch-all for bytes no site measured.
pub fn record_unclaimed(space: Space, device: i32, owner: MeasuredOwner, bytes: usize) {
    if bytes == 0 {
        return;
    }
    if !measured_source_allowed(owner.source()) {
        return;
    }
    let mut state = state().lock().unwrap_or_else(|e| e.into_inner());
    let owners = state.unclaimed.entry((space, device)).or_default();
    let total = owners.entry(owner).or_default();
    *total = total.saturating_add(bytes);
}

/// Retires a [`record_unclaimed`] owner when its mapping is torn down.
pub fn release_unclaimed(space: Space, device: i32, owner: MeasuredOwner) {
    release_unclaimed_bytes(space, device, owner, usize::MAX);
}

/// Release just one mapping when several live mappings share a measured owner.
pub fn release_unclaimed_bytes(space: Space, device: i32, owner: MeasuredOwner, bytes: usize) {
    let mut state = state().lock().unwrap_or_else(|e| e.into_inner());
    let Some(owners) = state.unclaimed.get_mut(&(space, device)) else { return };
    if let Some(total) = owners.get_mut(&owner) {
        if *total > bytes {
            *total -= bytes;
            return;
        }
    }
    owners.remove(&owner);
    if owners.is_empty() {
        state.unclaimed.remove(&(space, device));
    }
}

pub(crate) fn mark_pinned_unchanged(ptr: usize, device: i32) {
    if let Some(live) = state().lock().unwrap_or_else(|e| e.into_inner()).live.get_mut(&ptr) {
        live.pinned_unchanged = Some(device);
    }
}

/// Count registrations only when every retained pinned backing had identical
/// physical samples across registration on this device. Unmeasured backings,
/// including native allocations, keep the full forecast in reconciliation.
pub fn unchanged_pinned_registrations(device: i32) -> Option<usize> {
    let state = state().lock().unwrap_or_else(|e| e.into_inner());
    let mut count = 0;
    for (_, live) in state.held_allocations().filter(|(_, live)| live.key.space == Space::Pinned) {
        if live.pinned_unchanged != Some(device) { return None; }
        count += 1;
    }
    (count > 0).then_some(count)
}

#[track_caller]
pub(crate) fn record_alloc(space: Space, device: i32, ptr: usize, bytes: usize, tag: Tag) {
    record_backing(space, device, ptr, bytes, 0, None, None, tag);
}

#[track_caller]
pub(crate) fn record_carveout_alloc(device: i32, ptr: usize, bytes: usize, pad_bytes: usize, tag: Tag) {
    record_backing(Space::Carveout, device, ptr, bytes, pad_bytes, None, None, tag);
}

#[track_caller]
pub(crate) fn record_endpoint_alloc(space: Space, ptr: usize, bytes: usize, endpoint: usize, tag: Tag) {
    record_backing(space, -1, ptr, bytes, 0, Some(endpoint), None, tag);
}

/// A backing native allocated internally and reported through its event
/// callback, with the tag native allocated it under.
#[track_caller]
pub(crate) fn record_native_alloc(space: Space, device: i32, ptr: usize, bytes: usize, site: &str, tag: Tag) {
    record_backing(space, device, ptr, bytes, 0, None, Some(intern(site)), tag);
}

#[track_caller]
fn record_backing(space: Space, device: i32, ptr: usize, bytes: usize, carveout_pad: usize,
    endpoint: Option<usize>, native_site: Option<&'static str>, tag: Tag) {
    if ptr == 0 || bytes == 0 {
        return;
    }
    let (key, name) = current_key(space, device, tag);
    let caller = std::panic::Location::caller();
    let site = CONTEXT.with(|context| context.borrow().site).unwrap_or(caller);
    let mut state = state().lock().unwrap_or_else(|e| e.into_inner());
    if endpoint.is_some() { if let Some(existing) = state.live.get(&ptr).copied() {
        if existing.endpoint.is_none() && existing.bytes == bytes && existing.key.space == space {
            // Adopt the authoritative transport label, retaining physical lifetime,
            // native site and cumulative growth rather than inventing a reuse.
            release(&mut state, existing);
            let total = state.totals.entry(key).or_default();
            total.0 += bytes; total.1 += 1;
            *state.current.entry((space, device)).or_default() += bytes;
            state.live.insert(ptr, Live { key, endpoint, ..existing });
            audit_event(&mut state, AllocationEvent::Enriched(AllocationRecord { address: ptr, key, bytes, endpoint }));
            return;
        }
    } }
    if let Some((_, pending)) = state.pending_frees.remove(&ptr) {
        // The allocator already recycled `ptr`, proving the in-flight free has
        // released `pending`. Subtract its bytes and emit `Freed` now so totals,
        // peak, and audit streams preserve causal order (`Freed(old)` before
        // `Allocated(new)`), and retire that token.
        release(&mut state, pending);
        audit_event(&mut state, AllocationEvent::Freed(AllocationRecord {
            address: ptr, key: pending.key, bytes: pending.bytes, endpoint: pending.endpoint,
        }));
    }
    if let (Some(name), Some(format)) = (name, key.format) {
        if !format.ends_with("scale") {
            let formats = state.formats.entry((device, name)).or_default();
            if !formats.contains(&format) {
                formats.push(format);
            }
        }
    }
    let total = state.totals.entry(key).or_default();
    total.0 += bytes;
    total.1 += 1;
    let current = state.current.entry((space, device)).or_default();
    *current += bytes;
    let now = *current;
    let peak = state.peak.entry((space, device)).or_default();
    *peak = (*peak).max(now);
    if carveout_pad > 0 {
        *state.carveout_pad.entry(device).or_default() += carveout_pad;
    }
    if let Some(previous) = state.live.insert(ptr, Live { key, bytes, carveout_pad, endpoint, name, site, native_site, pinned_unchanged: None }) {
        // A pointer reused without a recorded free (freed outside the library).
        release(&mut state, previous);
        audit_event(&mut state, AllocationEvent::UnobservedRelease(AllocationRecord {
            address: ptr, key: previous.key, bytes: previous.bytes, endpoint: previous.endpoint,
        }));
    }
    audit_event(&mut state, AllocationEvent::Allocated(AllocationRecord { address: ptr, key, bytes, endpoint }));
    let growth = state.ready && matches!(space, Space::Device | Space::Pinned | Space::Managed);
    let new_site = growth && match native_site {
        Some(site) => !state.post_ready_native_sites.contains_key(site),
        None => !state.post_ready_sites.contains_key(site),
    };
    if growth {
        state.post_ready_bytes = state.post_ready_bytes.saturating_add(bytes);
        match native_site {
            Some(site) => *state.post_ready_native_sites.entry(site).or_default() += bytes,
            None => *state.post_ready_sites.entry(site).or_default() += bytes,
        }
    }
    let post_ready_bytes = state.post_ready_bytes;
    drop(state);
    if new_site {
        tracing::info!(target: "cuteafd::memory", %site, bytes, post_ready_bytes,
            native_site, scope = key.scope, "post-ready growth");
    }
}

fn release(state: &mut State, live: Live) {
    if let Some(total) = state.totals.get_mut(&live.key) {
        total.0 = total.0.saturating_sub(live.bytes);
        total.1 = total.1.saturating_sub(1);
        if total.1 == 0 {
            state.totals.remove(&live.key);
        }
    }
    if let Some(current) = state.current.get_mut(&(live.key.space, live.key.device)) {
        *current = current.saturating_sub(live.bytes);
    }
    if live.carveout_pad > 0 {
        if let Some(pad) = state.carveout_pad.get_mut(&live.key.device) {
            *pad = pad.saturating_sub(live.carveout_pad);
            if *pad == 0 {
                state.carveout_pad.remove(&live.key.device);
            }
        }
    }
}

fn next_free_token(state: &mut State) -> u64 {
    state.next_free_token = state.next_free_token.wrapping_add(1);
    if state.next_free_token == 0 {
        state.next_free_token = 1;
    }
    state.next_free_token
}

fn detach_live_entry(state: &mut State, ptr: usize) -> Option<(u64, Tag)> {
    let live = state.live.remove(&ptr)?;
    let tag = live.key.tag;
    let token = next_free_token(state);
    if let Some((_, displaced)) = state.pending_frees.insert(ptr, (token, live)) {
        debug_assert!(false, "live and pending_frees must stay disjoint");
        release(state, displaced);
    }
    Some((token, tag))
}

fn commit_pending_entry(state: &mut State, ptr: usize, token: u64) {
    if state.pending_frees.get(&ptr).is_some_and(|&(t, _)| t == token) {
        let (_, live) = state.pending_frees.remove(&ptr).expect("pending free verified under lock");
        release(state, live);
        audit_event(state, AllocationEvent::Freed(AllocationRecord {
            address: ptr, key: live.key, bytes: live.bytes, endpoint: live.endpoint,
        }));
    }
}

fn restore_pending_entry(state: &mut State, ptr: usize, token: u64) {
    if state.pending_frees.get(&ptr).is_some_and(|&(t, _)| t == token) {
        let (_, live) = state.pending_frees.remove(&ptr).expect("pending free verified under lock");
        debug_assert!(!state.live.contains_key(&ptr), "live and pending_frees must stay disjoint");
        if !state.live.contains_key(&ptr) {
            state.live.insert(ptr, live);
        } else {
            release(state, live);
        }
    }
}

/// Ledger entries detached before a fallible native release (`cudaFree`,
/// `cudaFreeHost`, `munmap`, endpoint or media teardown).
///
/// Detaching before the underlying release ensures a parallel allocation that
/// receives the recycled address keeps its ledger entry, while keeping the
/// entry's bytes counted in totals, peak, and snapshots until [`Self::commit`]
/// or observed address reuse. Call [`Self::commit`] once the release succeeds,
/// or [`Self::restore`] (also automatic on [`Drop`]) if the release fails.
#[must_use = "commit on release success or restore on release failure"]
pub(crate) struct PendingFree {
    entries: Vec<(usize, u64)>,
    tag: Option<Tag>,
}

impl PendingFree {
    pub(crate) fn empty() -> Self {
        Self { entries: Vec::new(), tag: None }
    }

    pub(crate) fn tag(&self) -> Option<Tag> {
        self.tag
    }

    /// Finalizes the release after the underlying free succeeded.
    pub(crate) fn commit(mut self) {
        let entries = std::mem::take(&mut self.entries);
        if entries.is_empty() {
            return;
        }
        let mut state = state().lock().unwrap_or_else(|e| e.into_inner());
        for (ptr, token) in entries {
            commit_pending_entry(&mut state, ptr, token);
        }
    }

    /// Restores entries after the underlying free failed, without overwriting
    /// any newer live allocation at the same address.
    pub(crate) fn restore(mut self) {
        self.restore_in_place();
    }

    fn restore_in_place(&mut self) {
        let entries = std::mem::take(&mut self.entries);
        if entries.is_empty() {
            return;
        }
        let mut state = state().lock().unwrap_or_else(|e| e.into_inner());
        for (ptr, token) in entries {
            restore_pending_entry(&mut state, ptr, token);
        }
    }
}

impl Drop for PendingFree {
    fn drop(&mut self) {
        self.restore_in_place();
    }
}

/// Detach `ptr` from the live ledger before calling the underlying native free.
pub(crate) fn begin_free(ptr: usize) -> PendingFree {
    if ptr == 0 {
        return PendingFree::empty();
    }
    let mut state = state().lock().unwrap_or_else(|e| e.into_inner());
    let Some((token, tag)) = detach_live_entry(&mut state, ptr) else {
        return PendingFree::empty();
    };
    PendingFree { entries: vec![(ptr, token)], tag: Some(tag) }
}

fn begin_free_token(ptr: usize) -> Option<(usize, u64)> {
    if ptr == 0 {
        return None;
    }
    let mut state = state().lock().unwrap_or_else(|e| e.into_inner());
    detach_live_entry(&mut state, ptr).map(|(token, _)| (ptr, token))
}

fn commit_free_token(ptr: usize, token: u64) {
    let mut state = state().lock().unwrap_or_else(|e| e.into_inner());
    commit_pending_entry(&mut state, ptr, token);
}

fn restore_free_token(ptr: usize, token: u64) {
    let mut state = state().lock().unwrap_or_else(|e| e.into_inner());
    restore_pending_entry(&mut state, ptr, token);
}

fn push_native_pending_overflow(tid: u64, ptr: usize, token: u64) {
    let mut state = state().lock().unwrap_or_else(|e| e.into_inner());
    state.pending_free_overflow.push((tid, ptr, token));
}

fn pop_native_pending_overflow(tid: u64, address: usize) -> Option<(usize, u64)> {
    let mut state = state().lock().unwrap_or_else(|e| e.into_inner());
    let idx = state.pending_free_overflow.iter()
        .rposition(|&(entry_tid, ptr, _)| entry_tid == tid && ptr == address)?;
    let (_, ptr, token) = state.pending_free_overflow.remove(idx);
    Some((ptr, token))
}

/// Detach all backing owned by `endpoint` before calling its native destroy.
pub(crate) fn begin_endpoint_free(endpoint: usize) -> PendingFree {
    if endpoint == 0 {
        return PendingFree::empty();
    }
    let mut state = state().lock().unwrap_or_else(|e| e.into_inner());
    let mut addresses = state.live.iter().filter(|(_, live)| live.endpoint == Some(endpoint))
        .map(|(&address, _)| address).collect::<Vec<_>>();
    if addresses.is_empty() {
        return PendingFree::empty();
    }
    addresses.sort_unstable();
    let mut entries = Vec::with_capacity(addresses.len());
    let mut tag = None;
    for address in addresses {
        let (token, entry_tag) = detach_live_entry(&mut state, address)
            .expect("endpoint backing retained under lock");
        tag.get_or_insert(entry_tag);
        entries.push((address, token));
    }
    PendingFree { entries, tag }
}

/// Read-only source locations keyed by live physical backing address.
pub fn allocation_sites() -> BTreeMap<usize, &'static std::panic::Location<'static>> {
    let state = state().lock().unwrap_or_else(|e| e.into_inner());
    state.held_allocations().map(|(address, live)| (address, live.site)).collect()
}

/// The tag a live backing was recorded with (`None`: not live).
pub fn tag_of(ptr: usize) -> Option<Tag> {
    state().lock().unwrap_or_else(|e| e.into_inner()).live.get(&ptr).map(|live| live.key.tag)
}

/// Read one live-byte counter without cloning the allocation ledger.
pub fn current_bytes(space: Space, device: i32) -> usize {
    state().lock().unwrap_or_else(|e| e.into_inner()).current.get(&(space, device)).copied().unwrap_or(0)
}

/// Live measured-owner bytes ([`record_unclaimed`]) without cloning the ledger.
pub fn unclaimed_bytes(space: Space, device: i32) -> usize {
    state().lock().unwrap_or_else(|e| e.into_inner()).unclaimed.get(&(space, device))
        .map_or(0, |owners| owners.values().sum())
}

pub(crate) fn record_free(ptr: usize) {
    if ptr == 0 {
        return;
    }
    let mut state = state().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(live) = state.live.remove(&ptr) {
        release(&mut state, live);
        audit_event(&mut state, AllocationEvent::Freed(AllocationRecord {
            address: ptr, key: live.key, bytes: live.bytes, endpoint: live.endpoint,
        }));
    }
}

/// Retire all backing of an endpoint immediately (test helper; production
/// callers use [`begin_endpoint_free`] before native destroy).
#[cfg(test)]
pub(crate) fn record_endpoint_free(endpoint: usize) {
    begin_endpoint_free(endpoint).commit();
}

/// One aggregated ledger row.
#[derive(Clone, Debug)]
pub struct Row {
    pub key: Key,
    pub bytes: usize,
    pub allocations: usize,
}

/// Backing a direct device allocation reserves beyond its requested bytes.
///
/// SM120, driver/runtime 13020, LAZY: requests above one MiB round
/// independently to the 2 MiB granule; smaller requests share driver blocks,
/// so the group carries one rounding (never one per request). Qualified on
/// raptor's SM120 cards (#1511); other pools report zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Granularity {
    /// Rounding beyond the requests, already included in measured bytes used.
    pub tail: usize,
    /// Live requests above one MiB, each with its own backing.
    pub large_requests: usize,
    /// Live request bytes at or below one MiB, sharing driver blocks.
    pub small_bytes: usize,
}

const GRANULARITY_PAGE: usize = 2 << 20;
const GRANULARITY_SMALL: usize = 1 << 20;

impl Granularity {
    /// The shared small-request group's single rounding to the ledger's
    /// device granule. Exposed so diagnostics split the already counted tail
    /// without independently inventing a page size or a per-request charge.
    pub fn pooled_small_tail(self) -> usize {
        round_to_granule(self.small_bytes) - self.small_bytes
    }
}

fn round_to_granule(bytes: usize) -> usize {
    bytes.div_ceil(GRANULARITY_PAGE) * GRANULARITY_PAGE
}

/// Live bytes by key, plus the peak per pool and device since start.
#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    pub rows: Vec<Row>,
    /// Full tensor names uploaded in more than one non-scale format, per device.
    pub duals: Vec<(i32, &'static str, Vec<&'static str>)>,
    pub peak: BTreeMap<(Space, i32), usize>,
    /// Per device pool: the live allocations' own rounding (zero off SM120).
    pub granularity: BTreeMap<(Space, i32), Granularity>,
    /// Measured physical owners no allocation row claims, by pool and device.
    pub unclaimed: BTreeMap<(Space, i32), BTreeMap<MeasuredOwner, usize>>,
    /// Slice-rounding pad bytes already included inside live carveout-backed arenas.
    pub carveout_pad: BTreeMap<i32, usize>,
}

impl Snapshot {
    /// Devices holding any tracked device or managed allocation.
    pub fn devices(&self) -> Vec<i32> {
        let mut devices: Vec<i32> = self.rows.iter().filter(|r| r.key.space != Space::Pinned && r.key.device >= 0)
            .map(|r| r.key.device).collect();
        devices.extend(self.unclaimed.keys()
            .filter(|(space, device)| *space != Space::Pinned && *device >= 0)
            .map(|(_, device)| *device));
        devices.sort_unstable();
        devices.dedup();
        devices
    }

    /// Physical bytes measured for owners no allocation row claims (see
    /// [`record_unclaimed`]).
    pub fn unclaimed(&self, space: Space, device: i32) -> usize {
        self.unclaimed.get(&(space, device)).map_or(0,
            |owners| owners.values().copied().sum())
    }

    /// Unclaimed physical bytes by owner name for one pool and device.
    pub fn by_unclaimed(&self, space: Space, device: i32) -> BTreeMap<&'static str, usize> {
        self.unclaimed.get(&(space, device)).map_or_else(BTreeMap::new,
            |owners| owners.iter().map(|(&owner, &bytes)| (owner.label(), bytes)).collect())
    }

    pub fn total(&self, space: Space, device: i32) -> usize {
        self.rows.iter().filter(|r| r.key.space == space && r.key.device == device).map(|r| r.bytes).sum()
    }

    /// Rounding pad bytes (`range_bytes(arena) - arena`) inside live carveout-backed
    /// arenas on `device`.
    pub fn carveout_pad(&self, device: i32) -> usize {
        self.carveout_pad.get(&device).copied().unwrap_or(0)
    }

    /// Bytes by category for one pool and device.
    pub fn by_scope(&self, space: Space, device: i32) -> BTreeMap<&'static str, usize> {
        let mut out = BTreeMap::new();
        for row in self.rows.iter().filter(|r| r.key.space == space && r.key.device == device) {
            *out.entry(row.key.scope).or_default() += row.bytes;
        }
        out
    }

    /// Bytes by kind. The census's untagged counter is always zero: a live
    /// backing cannot enter the ledger without a tag.
    pub fn by_kind(&self, space: Space, device: i32) -> (BTreeMap<MemoryKind, usize>, usize) {
        let mut kinds = BTreeMap::new();
        for row in self.rows.iter().filter(|r| r.key.space == space && r.key.device == device) {
            *kinds.entry(row.key.tag.kind).or_default() += row.bytes;
        }
        (kinds, 0)
    }

    /// Bytes by accounting [`owner`] guard for one pool and device.
    pub fn by_owner(&self, space: Space, device: i32) -> BTreeMap<&'static str, usize> {
        let mut out = BTreeMap::new();
        for row in self.rows.iter().filter(|r| r.key.space == space && r.key.device == device) {
            if let Some(owner) = row.key.owner {
                *out.entry(owner).or_default() += row.bytes;
            }
        }
        out
    }

    /// Tensors uploaded to one device in more than one format (scale
    /// companions excluded): the dual-residency check, by full tensor name.
    pub fn dual_formats(&self) -> Vec<(i32, &'static str, Vec<&'static str>)> {
        self.duals.clone()
    }
}

pub fn snapshot() -> Snapshot {
    let state = state().lock().unwrap_or_else(|e| e.into_inner());
    let mut granularity: BTreeMap<(Space, i32), Granularity> = BTreeMap::new();
    for (_, live) in state.held_allocations() {
        // Only discrete device memory carries the SM120 2 MiB granule; managed
        // pools and pinned/host backings are owned by their own rules.
        if live.key.space != Space::Device { continue; }
        let entry = granularity.entry((live.key.space, live.key.device)).or_default();
        if live.bytes > GRANULARITY_SMALL {
            entry.large_requests += 1;
            entry.tail += round_to_granule(live.bytes) - live.bytes;
        } else {
            entry.small_bytes += live.bytes;
        }
    }
    for entry in granularity.values_mut() {
        entry.tail += entry.pooled_small_tail();
    }
    Snapshot {
        rows: state.totals.iter().map(|(&key, &(bytes, allocations))| Row { key, bytes, allocations }).collect(),
        duals: state.formats.iter().filter(|(_, f)| f.len() > 1)
            .map(|(&(device, name), formats)| (device, name, formats.clone())).collect(),
        peak: state.peak.clone(),
        granularity,
        unclaimed: state.unclaimed.clone(),
        carveout_pad: state.carveout_pad.clone(),
    }
}

/// Allocation state captured before a native error unwinds owning buffers.
#[derive(Debug)]
pub struct FailureSnapshot {
    pub ledger: Snapshot,
    pub device_memory: BTreeMap<i32, (usize, usize)>,
    pub report: Option<Arc<fault::FailureReport>>,
    source: anyhow::Error,
}

impl std::fmt::Display for FailureSnapshot {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.source, formatter)
    }
}

impl std::error::Error for FailureSnapshot {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> { Some(self.source.as_ref()) }
}

impl FailureSnapshot {
    pub fn new(source: anyhow::Error, ledger: Snapshot,
        device_memory: BTreeMap<i32, (usize, usize)>) -> Self {
        Self { ledger, device_memory, source, report: None }
    }

    fn into_error(self) -> anyhow::Error {
        // Keep evidence in the source chain for typed startup wrappers, and
        // expose the native tag through anyhow's direct context downcasts too.
        let native = self.source.downcast_ref::<crate::NativeStatusError>().cloned();
        let error = anyhow::Error::new(self);
        match native {
            Some(native) => error.context(native),
            None => error,
        }
    }
}

pub(crate) fn capture_failure(error: anyhow::Error) -> anyhow::Error {
    if error.chain().any(|cause| cause.is::<FailureSnapshot>()) {
        fault::clear_failure();
        return error;
    }
    let report = fault::take_failure().or_else(|| {
        crate::is_gpu_memory_refusal(&error).then(fault::fallback).flatten()
    });
    let ledger = snapshot();
    // A native callback has already sampled before cleanup. Do not replace it
    // with post-cleanup telemetry or change the failing thread's device.
    let device_memory = if report.is_none() {
        ledger.devices().into_iter().filter_map(|device| fault::device_memory(device).map(|value| (device, value))).collect()
    } else { BTreeMap::new() };
    let mut failure = FailureSnapshot::new(error, ledger, device_memory);
    failure.report = report;
    failure.into_error()
}

fn loaded_cuda_runtime() -> Option<&'static libloading::os::unix::Library> {
    use libloading::os::unix::Library;
    static RUNTIME: OnceLock<Library> = OnceLock::new();
    match RUNTIME.get() {
        Some(runtime) => Some(runtime),
        None => {
            let found = ["libcudart.so.13", "libcudart.so.12"].iter().find_map(|soname| {
                // SAFETY: RTLD_NOLOAD only binds a runtime that is already loaded.
                unsafe { Library::open(Some(*soname), 2 | 0x4).ok() }
            })?;
            Some(RUNTIME.get_or_init(|| found))
        }
    }
}

fn cuda_pool_snapshot(mut query: impl FnMut(i32) -> Option<u64>) -> Option<serde_json::Value> {
    // CUDA 12/13 cudaMemPoolAttr IDs; report a failed query as unknown, not zero.
    Some(serde_json::json!({
        "reserved_current_bytes": query(5)?,
        "reserved_high_bytes": query(6)?,
        "used_current_bytes": query(7)?,
        "used_high_bytes": query(8)?,
    }))
}

/// Current-device physical memory and CUDA pool telemetry. No device allocation,
/// synchronization, device switch or runtime loading; unsupported pool queries
/// remain null, never zero. Call only at idle or a bounded diagnostic boundary.
pub fn current_cuda_memory_snapshot() -> Option<serde_json::Value> {
    use libloading::os::unix::Symbol;
    type GetDevice = unsafe extern "C" fn(*mut i32) -> i32;
    type MemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> i32;
    type GetPool = unsafe extern "C" fn(*mut *mut std::ffi::c_void, i32) -> i32;
    type PoolAttribute = unsafe extern "C" fn(*mut std::ffi::c_void, i32, *mut std::ffi::c_void) -> i32;
    let runtime = loaded_cuda_runtime()?;
    // SAFETY: signatures and attribute IDs match CUDA 12/13's runtime API.
    // Pointers name local outputs; queries do not mutate stream or pool state.
    unsafe {
        let device_fn: Symbol<GetDevice> = runtime.get(b"cudaGetDevice").ok()?;
        let info: Symbol<MemGetInfo> = runtime.get(b"cudaMemGetInfo").ok()?;
        let (mut device, mut free, mut total) = (0i32, 0usize, 0usize);
        if device_fn(&mut device) != 0 || info(&mut free, &mut total) != 0 { return None; }
        let mut pool_data = serde_json::Value::Null;
        if let (Ok(get_pool), Ok(attribute)) = (runtime.get::<GetPool>(b"cudaDeviceGetMemPool"),
            runtime.get::<PoolAttribute>(b"cudaMemPoolGetAttribute")) {
            let mut pool = std::ptr::null_mut();
            if get_pool(&mut pool, device) == 0 && !pool.is_null() {
                pool_data = cuda_pool_snapshot(|id| {
                    let mut value = 0u64;
                    (attribute(pool, id, (&mut value as *mut u64).cast()) == 0).then_some(value)
                }).unwrap_or(serde_json::Value::Null);
            }
        }
        Some(serde_json::json!({"device": device, "physical_free_bytes": free,
            "physical_total_bytes": total, "cuda_current_pool": pool_data,
            "scope": "raw cudaMemGetInfo under-reports reclaimable page cache on GB10; use host MemAvailable for allocatable headroom; current process/device CUDA runtime queries; no synchronization or pool trimming; CUDA pool bytes are physical telemetry, not additional tracked allocations"}))
    }
}

/// Scratch allocated by this crate's tests. Strictly `cfg(test)`: no feature
/// exposes it, so no serving build can borrow it instead of stating a kind.
/// Each consuming crate declares its own test-only constant.
#[cfg(test)]
pub(crate) const TEST: Tag = Tag::new(MemoryKind::Workspace, "test/scratch");

/// Hold for the whole test, including allocation cleanup: audits observe all
/// threads' events, not just the allocations owned by the current test.
#[cfg(test)]
pub(crate) fn test_guard() -> std::sync::MutexGuard<'static, ()> {
    static TEST_LOCK: Mutex<()> = Mutex::new(());
    TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_registration_witness_requires_complete_live_device_coverage() {
        let _ledger = test_guard();
        let ptr = 0x7982_0000_0000usize;
        let device = 99102;
        assert_eq!(unchanged_pinned_registrations(device), None);
        record_alloc(Space::Pinned, -1, ptr, 64, TEST);
        assert_eq!(unchanged_pinned_registrations(device), None);
        mark_pinned_unchanged(ptr, device);
        assert_eq!(unchanged_pinned_registrations(device), Some(1));
        assert_eq!(unchanged_pinned_registrations(device + 1), None);
        record_alloc(Space::Pinned, -1, ptr + 128, 64, TEST);
        assert_eq!(unchanged_pinned_registrations(device), None);
        record_released(ptr + 128);
        assert_eq!(unchanged_pinned_registrations(device), Some(1));
        record_released(ptr);
        record_alloc(Space::Pinned, -1, ptr, 64, TEST);
        assert_eq!(unchanged_pinned_registrations(device), None);
        record_released(ptr);
    }

    #[test]
    fn current_bytes_tracks_replacement_free_and_device_space_independently() {
        let _ledger = test_guard();
        let base = 0x7981_0000_0000usize;
        let device = 99101;
        assert_eq!(current_bytes(Space::Device, device), 0);
        record_alloc(Space::Device, device, base, 512, TEST);
        record_alloc(Space::Device, device, base + 1, 256, TEST);
        record_alloc(Space::Device, device + 1, base + 2, 128, TEST);
        record_alloc(Space::Host, device, base + 3, 64, TEST);
        assert_eq!(current_bytes(Space::Device, device), 768);
        assert_eq!(current_bytes(Space::Device, device + 1), 128);
        assert_eq!(current_bytes(Space::Host, device), 64);
        record_alloc(Space::Device, device, base, 1024, TEST);
        assert_eq!(current_bytes(Space::Device, device), 1280);
        assert_eq!(current_bytes(Space::Device, device), snapshot().total(Space::Device, device));
        record_free(base);
        assert_eq!(current_bytes(Space::Device, device), 256);
        for address in base + 1..=base + 3 { record_free(address); }
        assert_eq!(current_bytes(Space::Device, device), 0);
        assert_eq!(current_bytes(Space::Device, device + 1), 0);
        assert_eq!(current_bytes(Space::Host, device), 0);
    }

    #[test]
    fn measured_unclaimed_owners_are_named_and_retired_without_a_request() {
        let _ledger = test_guard();
        let owner = MeasuredOwner::PinnedHostMapping { chunks: 2 };
        assert_eq!(owner.label(), "pinned host mapping: 2 chunks");
        record_unclaimed(Space::Device, 32, owner, 524_288);
        record_unclaimed(Space::Device, 32, owner, 524_288);
        let other = MeasuredOwner::PinnedHostMapping { chunks: 1 };
        record_unclaimed(Space::Device, 32, other, 1_048_576);
        record_unclaimed(Space::Device, 33, owner, 262_144);
        let seed = snapshot();
        assert_eq!(seed.unclaimed(Space::Device, 32), 2_097_152);
        assert_eq!(seed.by_unclaimed(Space::Device, 32)[owner.label()], 1_048_576);
        assert_eq!(seed.by_unclaimed(Space::Device, 32)[other.label()], 1_048_576);
        assert_eq!(seed.unclaimed(Space::Device, 33), 262_144);
        // Unclaimed bytes carry no allocation row or request rounding, but the
        // device still appears wherever owners are published.
        assert_eq!(seed.total(Space::Device, 32), 0);
        assert!(seed.granularity.get(&(Space::Device, 32)).is_none());
        assert!(seed.devices().contains(&32));
        assert!(seed.devices().contains(&33));
        release_unclaimed(Space::Device, 32, other);
        assert_eq!(snapshot().unclaimed(Space::Device, 32), 1_048_576);
        release_unclaimed(Space::Device, 32, owner);
        release_unclaimed(Space::Device, 33, owner);
        assert_eq!(snapshot().unclaimed(Space::Device, 32), 0);
        assert!(snapshot().by_unclaimed(Space::Device, 32).is_empty());
        assert_eq!(snapshot().unclaimed(Space::Device, 33), 0);
    }

    #[test]
    fn release_unclaimed_bytes_is_local_and_clamps_at_zero() {
        let _ledger = test_guard();
        let owner = MeasuredOwner::ExpertWritebackRegistration;
        let other = MeasuredOwner::PinnedHostMapping { chunks: 1 };
        record_unclaimed(Space::Device, 34, owner, 8);
        release_unclaimed_bytes(Space::Device, 34, owner, 0);
        release_unclaimed_bytes(Space::Device, 35, owner, 9);
        release_unclaimed_bytes(Space::Device, 34, other, 9);
        assert_eq!(unclaimed_bytes(Space::Device, 34), 8);
        record_unclaimed(Space::Device, 34, other, 1);
        release_unclaimed_bytes(Space::Device, 34, owner, 9);
        assert_eq!(unclaimed_bytes(Space::Device, 34), 1);
        release_unclaimed(Space::Device, 34, other);
        assert!(snapshot().by_unclaimed(Space::Device, 34).is_empty());
    }

    #[test]
    fn an_unmeasured_unclaimed_entry_is_rejected() {
        let _ledger = test_guard();
        // Zero bytes is not a measurement: a caller that sampled nothing (or a
        // sample that came out backwards) must not create an owner, because the
        // graph observer would subtract it from its residual.
        record_unclaimed(Space::Device, 34, MeasuredOwner::PinnedHostMapping { chunks: 3 }, 0);
        let snapshot = snapshot();
        assert_eq!(snapshot.unclaimed(Space::Device, 34), 0);
        assert!(snapshot.by_unclaimed(Space::Device, 34).is_empty());
        assert!(!snapshot.devices().contains(&34));
    }

    #[test]
    fn an_unrecognized_measured_source_is_rejected() {
        let _ledger = test_guard();
        // The enum makes an unknown source unrepresentable at the call site;
        // the allowlist is the runtime backstop a future variant must pass, so
        // `unclaimed` never becomes a catch-all for arbitrary labels.
        let owner = MeasuredOwner::PinnedHostMapping { chunks: 2 };
        assert_eq!(owner.source(), "pinned host mapping");
        assert!(measured_source_allowed(owner.source()));
        assert_eq!(MEASURED_SOURCES, &["pinned host mapping", "expert writeback registration"]);
        assert_eq!(MeasuredOwner::ExpertWritebackRegistration.label(), "expert writeback registration");
        for source in ["third-party cache", "graph arena", "pinned", "pinned host mapping "] {
            assert!(!measured_source_allowed(source), "{source}");
        }
    }

    #[test]
    fn native_failure_retains_owners_before_unwind() {
        let _ledger = test_guard();
        let address = 0x7600_0000_0000usize;
        let _scope = scope("workspace/failure-fixture");
        record_alloc(Space::Device, 31, address, 512, TEST);
        let error = capture_failure(anyhow::anyhow!("native fixture error"));
        record_free(address);
        let saved = error.downcast_ref::<FailureSnapshot>().unwrap();
        assert_eq!(saved.ledger.by_scope(Space::Device, 31)["workspace/failure-fixture"], 512);
        assert_eq!(snapshot().total(Space::Device, 31), 0);
        assert!(format!("{error:#}").contains("native fixture error"));
    }

    #[test]
    fn failure_evidence_preserves_direct_typed_downcasts() {
        let _ledger = test_guard();
        let source = anyhow::Error::new(crate::NativeStatusError {
            context: "snapshot fixture".into(), status: 98, detail: "native detail".into(),
        }).context("startup context");
        let error = capture_failure(source).context("family initialization");
        let native = error.downcast_ref::<crate::NativeStatusError>().unwrap();
        assert_eq!(native.status, 98);
        assert_eq!(native.detail, "native detail");
        assert!(error.downcast_ref::<FailureSnapshot>().is_some());
        assert!(error.chain().any(|cause| cause.is::<FailureSnapshot>()));
        let original = error.chain().find_map(|cause| cause.downcast_ref::<crate::NativeStatusError>()).unwrap();
        assert_eq!(native, original);
        assert!(!std::ptr::eq(native, original));
        assert_eq!(native.to_string(), original.to_string());
        assert!(format!("{error:#}").contains("startup context"));
    }

    #[test]
    fn endpoint_enrichment_preserves_native_site_growth_and_allocation_history() {
        let _guard = test_guard();
        let address = 0x7990_0000_0000;
        let audit = AllocationAudit::begin();
        record_native_alloc(Space::Host, -1, address, 64, "native-ring.cc:99", TEST);
        let growth = state().lock().unwrap().post_ready_bytes;
        {
            let _scope = scope("transport/rdma-rings");
            record_endpoint_alloc(Space::Host, address, 64, 123, Tag::transport("transport/rdma-rings"));
        }
        {
            let state = state().lock().unwrap();
            assert_eq!(state.post_ready_bytes, growth);
            let live = state.live.get(&address).unwrap();
            assert_eq!(live.native_site, Some("native-ring.cc:99"));
            assert_eq!(live.key.scope, "transport/rdma-rings");
        }
        record_endpoint_free(123);
        let history = audit.finish();
        assert_eq!(history.events.iter().filter(|e| matches!(e, AllocationEvent::Allocated(r) if r.address == address)).count(), 1);
        assert!(history.events.iter().any(|e| matches!(e, AllocationEvent::Enriched(r) if r.address == address)));
        assert!(!history.events.iter().any(|e| matches!(e, AllocationEvent::UnobservedRelease(r) if r.address == address)));
    }

    #[test]
    fn tags_name_the_kind_independently_of_scope() {
        let _ledger = test_guard();
        let base = 0x7800_0000_0000usize;
        let kv = tag(MemoryKind::Kv, &format!("test/kv-{}", 3));
        {
            // Context scopes refine the label but never the kind.
            let _scope = scope("weights/misleading-context");
            record_alloc(Space::Device, 41, base, 4096, kv);
        }
        record_alloc(Space::Device, 41, base + 1, 512, Tag::new(MemoryKind::Workspace, "test/lane"));
        record_tagged(Space::Device, 41, base + 3, 256, Tag::new(MemoryKind::Weights, "test/media"));
        let snap = snapshot();
        let (kinds, untagged) = snap.by_kind(Space::Device, 41);
        assert_eq!(kinds.into_iter().collect::<Vec<_>>(),
            [(MemoryKind::Weights, 256), (MemoryKind::Kv, 4096), (MemoryKind::Workspace, 512)]);
        assert_eq!(untagged, 0);
        let row = snap.rows.iter().find(|r| r.key.device == 41 && r.key.tag == kv).unwrap();
        assert_eq!((row.key.scope, row.key.tag.owner), ("weights/misleading-context", "test/kv-3"));
        let lane = snap.rows.iter().find(|r| r.key.device == 41 && r.bytes == 512).unwrap();
        assert_eq!(lane.key.scope, "test/lane", "an unscoped tagged allocation is labelled by its owner");
        for ptr in base..base + 3 { record_free(ptr); }
        record_released(base + 3);
        assert_eq!(snapshot().total(Space::Device, 41), 0);
    }

    /// Accounting owners come only from `owner()` guards; a tag's component
    /// owner never fills or overrides them, so by_owner sums stay exactly the
    /// guarded allocations.
    #[test]
    fn tag_owner_is_not_an_accounting_owner() {
        let _ledger = test_guard();
        let base = 0x7900_0000_0000usize;
        record_alloc(Space::Device, 42, base, 64, Tag::workspace("test/component"));
        {
            let _owner = owner("test/accounting");
            record_alloc(Space::Device, 42, base + 1, 128, Tag::workspace("test/component"));
        }
        let snap = snapshot();
        assert_eq!(snap.by_owner(Space::Device, 42).into_iter().collect::<Vec<_>>(), [("test/accounting", 128)]);
        let rows = snap.rows.iter().filter(|r| r.key.device == 42).collect::<Vec<_>>();
        assert!(rows.iter().all(|r| r.key.tag.owner == "test/component"));
        assert_eq!(rows.iter().filter(|r| r.key.owner.is_none()).map(|r| r.bytes).sum::<usize>(), 64);
        record_free(base);
        record_free(base + 1);
    }

    #[test]
    fn startup_history_preserves_transients_reuse_and_initial_owners() {
        let _ledger = test_guard();
        let base = 0x7300_0000_0000usize;
        record_alloc(Space::Pinned, -1, base, 64, TEST);
        let audit = AllocationAudit::begin();
        let position = audit.checkpoint();
        let (sample_position, live) = audit.checkpoint_allocations();
        assert_eq!(sample_position, position);
        assert!(live.iter().any(|r| r.address == base && r.bytes == 64));
        record_alloc(Space::Device, 17, base + 1, 128, TEST);
        record_free(base + 1);
        record_alloc(Space::Device, 17, base + 1, 256, TEST);
        record_alloc(Space::Device, 17, base + 1, 512, TEST);
        record_free(base + 1);
        let history = audit.finish();
        assert!(history.initial.iter().any(|r| r.address == base && r.bytes == 64));
        assert!(history.final_allocations.iter().any(|r| r.address == base && r.bytes == 64));
        assert!(!history.final_allocations.iter().any(|r| r.address == base + 1));
        let events = history.events[position..].iter().filter(|event| match event {
            AllocationEvent::Allocated(r) | AllocationEvent::Freed(r)
                | AllocationEvent::Enriched(r) | AllocationEvent::UnobservedRelease(r) => r.address == base + 1,
        }).copied().collect::<Vec<_>>();
        let record = |bytes| AllocationRecord { address: base + 1, bytes, endpoint: None,
            key: Key { space: Space::Device, device: 17, tag: TEST, scope: TEST.owner,
                owner: None, tensor: None, format: None } };
        assert_eq!(events, [AllocationEvent::Allocated(record(128)),
            AllocationEvent::Freed(record(128)), AllocationEvent::Allocated(record(256)),
            AllocationEvent::UnobservedRelease(record(256)),
            AllocationEvent::Allocated(record(512)), AllocationEvent::Freed(record(512))]);
        record_free(base);
    }

    #[test]
    fn dropped_audit_does_not_retain_steady_state_history() {
        let _ledger = test_guard();
        let audit = AllocationAudit::begin();
        let events = Arc::downgrade(&audit.events);
        drop(audit);
        assert!(events.upgrade().is_none());
        let base = 0x7400_0000_0000usize;
        record_alloc(Space::Managed, 18, base, 32, TEST);
        let live = allocations();
        assert!(live.iter().any(|r| r.address == base && r.key.space == Space::Managed
            && r.key.device == 18 && r.bytes == 32));
        record_free(base);
        assert!(!allocations().iter().any(|r| r.address == base));
    }

    #[test]
    fn scopes_tensors_and_frees_balance() {
        let _ledger = test_guard();
        let base = 0x7000_0000_0000usize;
        {
            let _weights = scope("test/weights");
            tensor("model.layers.3.self_attn.o_proj.weight");
            {
                let _fp8 = format("fp8");
                record_alloc(Space::Device, 9, base, 1000, TEST);
                let _scale = format("fp8-scale");
                record_alloc(Space::Device, 9, base + 1, 10, TEST);
            }
            let _bf16 = format("bf16");
            record_alloc(Space::Device, 9, base + 2, 2000, TEST);
        }
        record_alloc(Space::Device, 9, base + 3, 5, TEST);
        let snap = snapshot();
        let scopes = snap.by_scope(Space::Device, 9);
        assert_eq!(scopes["test/weights"], 3010);
        assert_eq!(scopes[TEST.owner], 5);
        let dual = snap.dual_formats();
        assert_eq!(dual, vec![(9, "model.layers.3.self_attn.o_proj.weight", vec!["fp8", "bf16"])]);
        for ptr in base..base + 4 {
            record_free(ptr);
        }
        assert_eq!(snapshot().total(Space::Device, 9), 0);
        assert_eq!(snapshot().peak[&(Space::Device, 9)], 3015);
    }

    /// Graph capture and instantiate allocate driver storage this ledger never
    /// sees: a subject names that work in a failure dump without pretending it
    /// is a checkpoint tensor (no stem, so it never joins the weights table).
    #[test]
    fn subject_names_non_tensor_work_without_a_weights_stem() {
        let _ledger = test_guard();
        {
            let _scope = scope("test/graph");
            let _subject = subject("decode graph rank=0 segment=1 rows=64");
            let (key, name) = current_key(Space::Device, 12, TEST);
            assert_eq!(name, Some("decode graph rank=0 segment=1 rows=64"));
            assert_eq!(key.tensor, None);
            assert_eq!(key.scope, "test/graph");
        }
        assert_eq!(CONTEXT.with(|context| context.borrow().name), None);
    }

    /// A category scope nested inside an owner relabels the category but keeps
    /// the owner, so plan == runtime sums every allocation a component makes.
    #[test]
    fn owners_survive_nested_category_scopes() {
        let _ledger = test_guard();
        let base = 0x7100_0000_0000usize;
        {
            let _owner = owner("test/lanes/head");
            let _outer = scope("test/lanes/head");
            record_alloc(Space::Device, 11, base, 100, TEST);
            {
                let _inner = scope("test/sampler");
                record_alloc(Space::Device, 11, base + 1, 20, TEST);
            }
        }
        record_alloc(Space::Device, 11, base + 2, 3, TEST);
        let snap = snapshot();
        assert_eq!(snap.by_owner(Space::Device, 11).into_iter().collect::<Vec<_>>(), vec![("test/lanes/head", 120)]);
        assert_eq!(snap.by_scope(Space::Device, 11)["test/sampler"], 20);
        for ptr in base..base + 3 {
            record_free(ptr);
        }
    }

    #[test]
    fn cuda_pool_queries_preserve_current_high_and_real_zero() {
        let mut ids = Vec::new();
        let pool = cuda_pool_snapshot(|id| {
            ids.push(id);
            Some([4096, 8192, 0, 2048][(id - 5) as usize])
        }).unwrap();
        assert_eq!(ids, [5, 6, 7, 8]);
        assert_eq!(pool["reserved_current_bytes"], 4096);
        assert_eq!(pool["reserved_high_bytes"], 8192);
        assert_eq!(pool["used_current_bytes"], 0);
        assert_eq!(pool["used_high_bytes"], 2048);
    }

    #[test]
    fn cuda_pool_failed_attribute_is_unknown_not_zero() {
        for failed in 5..=8 {
            assert!(cuda_pool_snapshot(|id| (id != failed).then_some(0)).is_none());
        }
        assert!(cuda_pool_snapshot(|_| None).is_none());
    }

    #[test]
    fn stems_replace_indices() {
        assert_eq!(tensor_stem("model.layers.12.mlp.experts.7.w1"), "model.layers.*.mlp.experts.*.w1");
    }

    #[test]
    fn pending_free_preserves_recycled_address_and_causal_audit_order() {
        let _ledger = test_guard();
        let addr = 0x7b00_0000_1000usize;
        let device = 99201;
        let tag_a = Tag::workspace("test/free-race-a");
        let tag_b = Tag::weights("test/free-race-b");
        let audit = AllocationAudit::begin();
        {
            let _owner = owner("test/owner-a");
            record_alloc(Space::Device, device, addr, 512, tag_a);
        }
        assert_eq!(current_bytes(Space::Device, device), 512);
        let pending_a = begin_free(addr);
        assert_eq!(pending_a.tag(), Some(tag_a));
        // While the free is in flight, the backing stays counted in totals, peak,
        // and pointer-level views, even though it is detached from `state.live`.
        assert_eq!(current_bytes(Space::Device, device), 512);
        assert_eq!(snapshot().total(Space::Device, device), 512);
        assert_eq!(snapshot().peak[&(Space::Device, device)], 512);
        assert!(allocations().iter().any(|r| r.address == addr && r.bytes == 512 && r.key.tag == tag_a));
        assert_eq!(tag_of(addr), None);

        // Simulate a parallel thread receiving the recycled address while the
        // first thread's native free is still returning. Same-address recycling
        // releases the old 512 B before charging the new 1024 B, so peak is 1024.
        {
            let _owner = owner("test/owner-b");
            record_alloc(Space::Device, device, addr, 1024, tag_b);
        }
        assert_eq!(current_bytes(Space::Device, device), 1024);
        assert_eq!(snapshot().peak[&(Space::Device, device)], 1024);
        assert_eq!(tag_of(addr), Some(tag_b));

        // Even if B itself starts freeing `addr` before A finishes committing,
        // A's stale token must neither touch B's pending free nor emit a duplicate.
        let pending_b = begin_free(addr);
        pending_a.commit();
        pending_b.restore();
        assert_eq!(current_bytes(Space::Device, device), 1024);
        assert_eq!(tag_of(addr), Some(tag_b));
        assert_eq!(snapshot().by_owner(Space::Device, device)["test/owner-b"], 1024);

        begin_free(addr).commit();
        assert_eq!(current_bytes(Space::Device, device), 0);

        let history = audit.finish();
        let events = history.events.into_iter().filter(|event| match event {
            AllocationEvent::Allocated(r)
            | AllocationEvent::Freed(r)
            | AllocationEvent::Enriched(r)
            | AllocationEvent::UnobservedRelease(r) => r.address == addr,
        }).collect::<Vec<_>>();
        assert!(!events.iter().any(|e| matches!(e, AllocationEvent::UnobservedRelease(_))));
        let summary = events.iter().map(|e| match e {
            AllocationEvent::Allocated(r) => ("alloc", r.bytes, r.key.tag),
            AllocationEvent::Freed(r) => ("free", r.bytes, r.key.tag),
            AllocationEvent::Enriched(r) => ("enrich", r.bytes, r.key.tag),
            AllocationEvent::UnobservedRelease(r) => ("unobserved", r.bytes, r.key.tag),
        }).collect::<Vec<_>>();
        assert_eq!(
            summary,
            vec![
                ("alloc", 512, tag_a),
                ("free", 512, tag_a),
                ("alloc", 1024, tag_b),
                ("free", 1024, tag_b),
            ]
        );
    }

    #[test]
    fn pending_free_restore_and_drop_recover_entry_without_audit_noise() {
        let _ledger = test_guard();
        let addr = 0x7b00_0000_2000usize;
        let device = 99202;
        let tag_a = Tag::new(MemoryKind::Experts, "test/carveout-rollback");
        let tag_b = Tag::workspace("test/partial-recycle");
        let audit = AllocationAudit::begin();
        record_carveout_alloc(device, addr, 4096, 1024, tag_a);
        assert_eq!(current_bytes(Space::Carveout, device), 4096);
        assert_eq!(snapshot().carveout_pad(device), 1024);

        // While in flight, totals and carveout pad stay counted until commit or
        // observed reuse; explicit restore re-attaches the live entry with zero Freed events.
        let pending = begin_free(addr);
        assert_eq!(current_bytes(Space::Carveout, device), 4096);
        assert_eq!(snapshot().carveout_pad(device), 1024);
        assert_eq!(tag_of(addr), None);
        pending.restore();
        assert_eq!(current_bytes(Space::Carveout, device), 4096);
        assert_eq!(snapshot().carveout_pad(device), 1024);
        assert_eq!(tag_of(addr), Some(tag_a));

        // Implicit drop without commit keeps totals counted in flight and restores cleanly.
        {
            let _dropped_pending = begin_free(addr);
            assert_eq!(current_bytes(Space::Carveout, device), 4096);
            assert_eq!(snapshot().carveout_pad(device), 1024);
            assert_eq!(tag_of(addr), None);
        }
        assert_eq!(current_bytes(Space::Carveout, device), 4096);
        assert_eq!(snapshot().carveout_pad(device), 1024);
        assert_eq!(tag_of(addr), Some(tag_a));

        // If `addr` is recycled while pending, reuse releases the old carveout bytes
        // and pad immediately, and stale restore must NOT clobber the new entry.
        let stale_pending = begin_free(addr);
        assert_eq!(current_bytes(Space::Carveout, device), 4096);
        assert_eq!(snapshot().carveout_pad(device), 1024);
        record_alloc(Space::Device, device, addr, 2048, tag_b);
        assert_eq!(current_bytes(Space::Carveout, device), 0);
        assert_eq!(snapshot().carveout_pad(device), 0);
        stale_pending.restore();
        assert_eq!(current_bytes(Space::Carveout, device), 0);
        assert_eq!(snapshot().carveout_pad(device), 0);
        assert_eq!(current_bytes(Space::Device, device), 2048);
        assert_eq!(tag_of(addr), Some(tag_b));

        begin_free(addr).commit();
        assert_eq!(current_bytes(Space::Device, device), 0);

        // Verify carveout_pad also stays counted in flight and drops on commit().
        let addr_commit = addr + 0x1000;
        record_carveout_alloc(device, addr_commit, 8192, 512, tag_a);
        let pending_commit = begin_free(addr_commit);
        assert_eq!(current_bytes(Space::Carveout, device), 8192);
        assert_eq!(snapshot().carveout_pad(device), 512);
        pending_commit.commit();
        assert_eq!(current_bytes(Space::Carveout, device), 0);
        assert_eq!(snapshot().carveout_pad(device), 0);

        let history = audit.finish();
        let events = history.events.into_iter().filter(|event| match event {
            AllocationEvent::Allocated(r)
            | AllocationEvent::Freed(r)
            | AllocationEvent::Enriched(r)
            | AllocationEvent::UnobservedRelease(r) => r.address == addr,
        }).collect::<Vec<_>>();
        let summary = events.iter().map(|e| match e {
            AllocationEvent::Allocated(r) => ("alloc", r.bytes),
            AllocationEvent::Freed(r) => ("free", r.bytes),
            AllocationEvent::Enriched(r) => ("enrich", r.bytes),
            AllocationEvent::UnobservedRelease(r) => ("unobserved", r.bytes),
        }).collect::<Vec<_>>();
        assert_eq!(summary, vec![("alloc", 4096), ("free", 4096), ("alloc", 2048), ("free", 2048)]);
    }

    #[test]
    fn concurrent_overlapping_addresses_preserve_exact_ledger_totals() {
        let _ledger = test_guard();
        let device = 99203;
        let base = 0x7b00_1000_0000usize;
        const SLOTS: usize = 16;
        const THREADS: usize = 8;
        const ITERS: usize = 400;
        let slots: Vec<Mutex<bool>> = (0..SLOTS).map(|_| Mutex::new(false)).collect();
        let audit = AllocationAudit::begin();
        std::thread::scope(|scope| {
            for tid in 0..THREADS {
                let slots = &slots;
                scope.spawn(move || {
                    let mut cursor = tid * 3;
                    for iter in 0..ITERS {
                        // Acquire a free slot from the simulated allocator pool.
                        let slot_idx = loop {
                            let idx = cursor % SLOTS;
                            cursor = cursor.wrapping_add(1);
                            let mut busy = slots[idx].lock().unwrap();
                            if !*busy {
                                *busy = true;
                                break idx;
                            }
                            drop(busy);
                            std::thread::yield_now();
                        };
                        let addr = base + slot_idx * 4096;
                        let bytes = 64 + ((tid * 31 + iter * 17) % 1024);
                        record_alloc(Space::Device, device, addr, bytes, TEST);

                        // Periodically exercise failed-free rollback while still holding the slot.
                        if iter % 5 == 0 {
                            let failed = begin_free(addr);
                            std::thread::yield_now();
                            failed.restore();
                            assert_eq!(tag_of(addr), Some(TEST));
                        }

                        // Real free order: detach BEFORE releasing the address to other threads,
                        // yield so another thread can immediately recycle `addr`, then commit.
                        let pending = begin_free(addr);
                        *slots[slot_idx].lock().unwrap() = false;
                        std::thread::yield_now();
                        pending.commit();
                    }
                });
            }
        });
        assert_eq!(current_bytes(Space::Device, device), 0);
        assert_eq!(snapshot().total(Space::Device, device), 0);
        assert!(allocations().iter().all(|r| r.key.device != device));
        let history = audit.finish();
        let mut alloc_count = 0usize;
        let mut free_count = 0usize;
        let mut alloc_bytes = 0usize;
        let mut free_bytes = 0usize;
        for event in history.events {
            match event {
                AllocationEvent::Allocated(r) if r.key.device == device => {
                    alloc_count += 1;
                    alloc_bytes += r.bytes;
                }
                AllocationEvent::Freed(r) if r.key.device == device => {
                    free_count += 1;
                    free_bytes += r.bytes;
                }
                AllocationEvent::UnobservedRelease(r) if r.key.device == device => {
                    panic!("unexpected unobserved release under concurrent recycling: {r:?}");
                }
                _ => {}
            }
        }
        assert_eq!(alloc_count, THREADS * ITERS);
        assert_eq!(free_count, THREADS * ITERS);
        assert_eq!(alloc_bytes, free_bytes);
    }

    #[test]
    fn pending_free_keeps_in_flight_bytes_in_totals_peak_and_granularity() {
        let _ledger = test_guard();
        let (a, b, device) = (0x7c00_0000_1000usize, 0x7c00_0000_2000usize, 99301);
        let large = 3 << 20;
        let small = 512 << 10;
        record_alloc(Space::Device, device, a, large, TEST);
        let pending = begin_free(a); // underlying free has not returned yet
        record_alloc(Space::Device, device, b, small, TEST);

        let snap = snapshot();
        assert_eq!(current_bytes(Space::Device, device), large + small);
        assert_eq!(snap.total(Space::Device, device), large + small);
        assert_eq!(snap.peak[&(Space::Device, device)], large + small);
        assert_eq!(snap.granularity[&(Space::Device, device)].large_requests, 1);
        assert_eq!(snap.granularity[&(Space::Device, device)].small_bytes, small);

        // Failed free restores live membership without changing totals or peak.
        pending.restore();
        assert_eq!(current_bytes(Space::Device, device), large + small);
        assert_eq!(snapshot().peak[&(Space::Device, device)], large + small);
        assert_eq!(tag_of(a), Some(TEST));

        // Committing the free drops current/totals/granularity while preserving peak.
        begin_free(a).commit();
        let after = snapshot();
        assert_eq!(current_bytes(Space::Device, device), small);
        assert_eq!(after.total(Space::Device, device), small);
        assert_eq!(after.peak[&(Space::Device, device)], large + small);
        assert_eq!(after.granularity[&(Space::Device, device)].large_requests, 0);

        begin_free(b).commit();
        assert_eq!(current_bytes(Space::Device, device), 0);
    }

    #[test]
    fn audit_replay_stays_consistent_while_free_is_in_flight() {
        let _ledger = test_guard();
        let (a, endpoint_addr, device, endpoint) = (
            0x7c00_0000_3000usize,
            0x7c00_0000_4000usize,
            99302,
            0x7c00_0000_9999usize,
        );
        let audit = AllocationAudit::begin();
        record_alloc(Space::Device, device, a, 1000, TEST);
        record_endpoint_alloc(Space::Host, endpoint_addr, 768, endpoint, Tag::transport("test/in-flight-ep"));

        let pending = begin_free(a);
        let pending_ep = begin_endpoint_free(endpoint);
        let (position, records) = audit.checkpoint_allocations();
        let late = AllocationAudit::begin();
        assert!(allocation_sites().contains_key(&a));
        assert!(allocation_sites().contains_key(&endpoint_addr));
        assert_eq!(current_bytes(Space::Device, device), 1000);
        assert!(records.iter().any(|r| r.address == endpoint_addr && r.bytes == 768));

        pending.commit();
        pending_ep.commit();
        assert_eq!(current_bytes(Space::Device, device), 0);
        assert!(!allocations().iter().any(|r| r.address == a || r.address == endpoint_addr));

        let here = |r: &AllocationRecord| r.key.device == device;
        let freed = |events: &[AllocationEvent]| events.iter()
            .filter(|e| matches!(e, AllocationEvent::Freed(r) if here(r))).count();
        let live = records.iter().filter(|r| here(r)).count();
        let late = late.finish();
        let history = audit.finish();

        assert_eq!(live, 1 - freed(&history.events[..position]));
        assert_eq!(late.initial.iter().filter(|r| here(r)).count(), freed(&late.events));
        assert_eq!(freed(&late.events), 1);
        assert!(late.final_allocations.iter().all(|r| !here(r)));
        assert!(history.final_allocations.iter().all(|r| !here(r)));
        assert_eq!(
            late.initial.iter().filter(|r| r.address == endpoint_addr).count(),
            late.events.iter().filter(|e| matches!(e, AllocationEvent::Freed(r) if r.address == endpoint_addr)).count()
        );
    }
}
