//! Exact-key graph storage. Persistent-buffer executables may be evicted without
//! draining; owners of per-graph storage require explicit drained retirement.
use std::collections::HashMap;
use std::hash::Hash;

/// The bank a miss was reported by: its site, its physical device and the
/// cycle its work is attributed to. `site` and `device` identify the graph
/// that is missing; `cycle` is only attribution, because one bank switches
/// cycles at whole-pass boundaries (a V4.1 target pass serves prefill, decode
/// and verify passes through the same banks and keys).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MissSite {
    pub site: &'static str,
    pub device: i32,
    pub cycle: super::device::Cycle,
}

/// One distinct graph that ran eagerly, with every reported execution of it.
/// Kept process-wide rather than per bank so /v1/stats reports
/// it without threading a bank handle through the scheduler.
///
/// A variant is the bank's own graph identity (`device::Identity`) projected to
/// stable values: family, the bank's site and device, and `shape`, the owner's
/// text for the bank key (V4.1 owners report the key's rows, which are the
/// bucket under `--decode-graph-buckets`, never the live count). The process
/// local bank and key ids are left out, so lanes that miss the same key on one
/// device share a variant. Runs are split by the cycle that missed: a key that
/// misses in a decode and a verify pass of one bank is one missing graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingVariant {
    pub family: &'static str,
    pub site: Option<&'static str>,
    pub device: Option<i32>,
    pub shape: String,
    /// Runs per attributed cycle, in first-seen order; empty without a bank.
    pub cycles: Vec<(super::device::Cycle, u64)>,
    pub runs: u64,
}

static MISSING: std::sync::Mutex<Vec<MissingVariant>> = std::sync::Mutex::new(Vec::new());

/// Counts one eager execution of `shape` and reports whether it is the first,
/// which is the only occurrence that warns. Every caller goes through
/// `note_eager`, so reported misses are recorded and warned about in one place.
fn note_missing(family: &'static str, shape: &str, site: Option<MissSite>) -> bool {
    let mut missing = MISSING.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let (name, device) = (site.map(|site| site.site), site.map(|site| site.device));
    let entry = missing.iter_mut().find(|entry| entry.family == family && entry.site == name
        && entry.device == device && entry.shape == shape);
    let first = entry.is_none();
    let entry = match entry {
        Some(entry) => entry,
        None => {
            missing.push(MissingVariant { family, site: name, device, shape: shape.to_owned(),
                cycles: Vec::new(), runs: 0 });
            missing.last_mut().expect("pushed variant")
        }
    };
    entry.runs += 1;
    if let Some(cycle) = site.map(|site| site.cycle) {
        match entry.cycles.iter_mut().find(|(seen, _)| *seen == cycle) {
            Some((_, runs)) => *runs += 1,
            None => entry.cycles.push((cycle, 1)),
        }
    }
    first
}

/// Every distinct startup-set miss, in first-seen order (its /v1/stats form).
pub fn missing_variants() -> Vec<MissingVariant> {
    MISSING.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).clone()
}

/// Counts one eager execution of a shape the device cache could not retain.
/// The context is built only on its first miss; family owners share this
/// diagnostic entry point and /v1/stats inventory.
pub fn note_eager(family: &'static str, shape: &str, context: impl FnOnce() -> String) -> bool {
    note_eager_in(family, shape, None, context)
}

/// `note_eager` for a bank-owned miss: `site` is the reporting bank's
/// `GraphBank::miss_site`, so the variant carries the bank's identity.
pub fn note_eager_in(family: &'static str, shape: &str, site: Option<MissSite>,
    context: impl FnOnce() -> String) -> bool {
    // `GRAPH_PREWARM=off` defers rank-local startup shapes; they are not misses.
    if super::sites::deferring() { return false; }
    if !note_missing(family, shape, site) { return false; }
    // Built outside the macro so the description is produced even when the
    // current subscriber filters this target out.
    let context = context();
    tracing::warn!(target: "cuteafd::graph_capture", family = family, key = %shape,
        site = ?site.map(|site| site.site), device = ?site.map(|site| site.device),
        cycle = ?site.map(|site| site.cycle), context = %context,
        "graph cache selected eager; consider adding this shape to prewarm");
    true
}

struct Entry<E> {
    exec: E,
    cached: Option<(u64, bool)>,
    pinned_slot: Option<usize>,
    token: Option<std::sync::Arc<super::device::HitToken>>,
}

impl<E> Entry<E> {
    fn valid(&self) -> bool { self.token.as_ref().is_none_or(|token| token.valid()) }
}

struct DeviceBinding {
    cache: super::device::SharedCache,
    bank: u64,
    site: super::device::Site,
    pinned_hits: u64,
    pinned_counts: Vec<(u64, u64)>,
    touched: Vec<usize>,
    launches: std::sync::Arc<super::device::BankLaunches>,
    clocks: std::sync::Arc<[super::device::EpochClock; 2]>,
    lane: usize,
}

impl DeviceBinding {
    fn flush(&mut self, cache: &mut super::device::DeviceCache) {
        if std::mem::take(&mut self.pinned_hits) > 0 {
            cache.sample_clock();
            for slot in self.touched.drain(..) {
                let (id, count) = &mut self.pinned_counts[slot];
                cache.batched_hits(*id, self.site.cycle, std::mem::take(count));
            }
        }
        cache.fold_bank_launches(&self.launches);
    }
}

pub struct CaptureTicket {
    cache: super::device::SharedCache,
    id: u64,
    pinned: bool,
    committed: bool,
    updated: bool,
    spans_devices: bool,
}

fn capture_failed(cache: &super::device::SharedCache, id: u64, error: &anyhow::Error) -> bool {
    let mut cache = cache.lock().unwrap_or_else(|p| p.into_inner());
    let small = error
        .chain()
        .find_map(|cause| cause.downcast_ref::<cuteafd_ffi::SmallGraphCapture>());
    let refused = cuteafd_ffi::is_gpu_memory_refusal(error);
    let source_warning = cache.source_capture_failed(id, small.map(|small| small.nodes), refused);
    if let Some(small) = small {
        cache.capture_too_small(id, small.nodes);
        false
    } else if refused {
        cache.capture_oom(id) || source_warning
    } else {
        cache.cancel_capture(id);
        true
    }
}

impl CaptureTicket {
    pub fn id(&self) -> u64 { self.id }
    pub fn updated(&self) -> bool { self.updated }
    /// The site records work on both GPUs, so its capture joins a stream of each.
    pub(super) fn spans_devices(&self) -> bool { self.spans_devices }

    pub(super) fn require_active(&self) -> anyhow::Result<()> {
        anyhow::ensure!(!self.committed, "graph capture ticket already settled");
        Ok(())
    }

    /// Finish an uninstantiated capture, preferring an atomic cold-donor update.
    /// A rejected source returns the ordinary eager sentinel used by capture sites.
    pub fn complete_source(&mut self, library: &cuteafd_ffi::NativeLibrary,
        source: cuteafd_ffi::GraphSource<'_>, stream: *mut std::ffi::c_void)
        -> anyhow::Result<(*mut std::ffi::c_void, usize, usize, bool, Option<String>)> {
        let inspection_error = source.inspection_error.clone();
        let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
        if cache.updating(self.id) {
            cache.register_native(self.id, 0, source.signature.clone());
            if let Some(exec) = cache.finish_update(self.id,
                |exec| source.update(exec).map(|result| result.accepted()),
                |exec| source.transfer(exec),
                |exec| { if let Err(error) = library.cuda_graph_exec_invalidate(exec) {
                    tracing::error!(%error, "invalidating rejected donor");
                } }) {
                self.updated = true;
                // Upload outside the device cache mutex on the launch stream so
                // the first launch after refresh is a normal async enqueue,
                // matching the instantiate path below.
                drop(cache);
                // SAFETY: `exec` is exclusively owned by this ticket and `stream`
                // is the caller's launch stream.
                // SAFETY: as above; startup then waits for this upload on `stream`.
                if let Err(error) = unsafe { library.cuda_graph_upload(exec as *mut _, stream)
                    .and_then(|()| super::sites::settle_startup_upload(library, stream, exec as *mut _)) } {
                    // SAFETY: `exec` has never been committed or launched; destroy
                    // it so the transferred executable does not leak while
                    // capture_result/Drop removes this ticket's cache metadata.
                    let _ = unsafe { library.cuda_graph_exec_destroy(exec as *mut _) };
                    return Err(error);
                }
                return Ok((exec as *mut _, source.nodes, source.width, source.spans_devices, inspection_error));
            }
            match cache.fallback_update(self.id) {
                super::device::Miss::Capture(id) => self.id = id,
                super::device::Miss::Eager => {
                    self.committed = true;
                    return Err(cuteafd_ffi::GraphCacheEager.into());
                }
            }
        }
        // Native inspection cannot see peer pointers in kernel arguments.
        let peer = if self.spans_devices || source.spans_devices { cache.startup_peer() } else { None };
        // Instantiation/upload and budget sampling may block. Telemetry and
        // physical observers must not wait on CUDA while holding this mutex.
        drop(cache);
        let peer = peer.and_then(|id| super::device::PeerUpload::begin(library, id));
        // Time inside instantiation (instantiate and upload), counted whether or not it
        // succeeds: published top-level as `graph_instantiate_ns`. The counter is shared
        // code beside the bank, because every graph-using family captures through it.
        let instantiate_started = std::time::Instant::now();
        let exec = source.instantiate(stream);
        crate::shared::decode_graph::stats::GLOBAL
            .record_graph_instantiate(instantiate_started.elapsed().as_nanos() as u64);
        let exec = exec?;
        // SAFETY: `stream` is the caller's capturing stream on this device.
        if let Err(error) = unsafe { super::sites::settle_startup_upload(library, stream, exec) } {
            // SAFETY: never committed or launched.
            let _ = unsafe { library.cuda_graph_exec_destroy(exec) };
            return Err(error);
        }
        if let Some(peer) = peer { peer.finish(library); }
        self.cache.lock().unwrap_or_else(|p| p.into_inner())
            .register_native(self.id, exec as usize, source.signature.clone());
        Ok((exec, source.nodes, source.width, source.spans_devices, inspection_error))
    }

    /// Keep native results and error precedence; settle failure before Drop can
    /// discard an OOM ghost. `committed` also prevents reporting twice.
    pub fn capture_result<T>(&mut self, result: anyhow::Result<T>) -> anyhow::Result<T> {
        if let Err(error) = &result {
            if self.settle_failed(error) { tracing::warn!(%error, "graph capture unavailable"); }
        }
        result
    }

    /// Returns whether to log the failure: not twice, and once per key for refused memory.
    fn settle_failed(&mut self, error: &anyhow::Error) -> bool {
        if std::mem::replace(&mut self.committed, true) { return false; }
        if !self.updated { return capture_failed(&self.cache, self.id, error); }
        let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
        if cuteafd_ffi::is_gpu_memory_refusal(error) { return cache.updated_oom(self.id); }
        cache.remove_drained(&[self.id]);
        true
    }
}

impl Drop for CaptureTicket {
    fn drop(&mut self) {
        if !self.committed {
            let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
            if self.updated { cache.remove_drained(&[self.id]); }
            else { cache.cancel_capture(self.id); }
        }
    }
}

/// E owns the capture's GraphOwner (including its resource pins). The bank is
/// independent of the native executable type, allowing CPU-only policy tests.
pub struct GraphBank<K, E> {
    entries: HashMap<K, Entry<E>>,
    cache_keys: HashMap<K, super::device::Identity>,
    next_cache_key: u64,
    cache_key_generation: u64,
    cache_keys_dirty: bool,
    family: &'static str,
    retired: Vec<E>,
    device: Option<DeviceBinding>,
}

impl<K: Hash + Eq + Clone + std::fmt::Debug, E> GraphBank<K, E> {
    pub fn new() -> Self { Self::with_family("shared") }

    pub fn with_family(family: &'static str) -> Self {
        Self { entries: HashMap::new(), cache_keys: HashMap::new(), next_cache_key: 0,
            cache_key_generation: 0, cache_keys_dirty: false, family,
            retired: Vec::new(), device: None }
    }

    pub fn attach_device(&mut self, library: &cuteafd_ffi::NativeLibrary, device: i32, reserve: u64, site: super::device::Site) -> anyhow::Result<()> {
        anyhow::ensure!(self.entries.is_empty() && self.device.is_none(), "graph bank already attached or populated");
        let cache = super::device::device_cache(library, device, reserve, site.basis)?;
        let (bank, launches, clocks, lane) = {
            let mut controller = cache.lock().unwrap_or_else(|p| p.into_inner());
            let bank = controller.bank();
            let launches = controller.register_bank_launches(bank, site.name, site.cycle);
            let (clocks, lane) = controller.bank_clock(bank);
            (bank, launches, clocks, lane)
        };
        self.device = Some(DeviceBinding { cache, bank, site, pinned_hits: 0, pinned_counts: Vec::new(), touched: Vec::new(), launches, clocks, lane });
        Ok(())
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn attach_device_for_test(&mut self, device: i32, reserve: u64,
        site: super::device::Site) -> anyhow::Result<()> {
        anyhow::ensure!(device < 0, "policy fixtures require a synthetic device");
        anyhow::ensure!(self.entries.is_empty() && self.device.is_none(), "graph bank already attached or populated");
        let cache = super::device::device_cache_sampled(device, reserve, site.basis, || Ok((0, 0, 0, 0, 0)))?;
        let (bank, launches, clocks, lane) = {
            let mut controller = cache.lock().unwrap_or_else(|p| p.into_inner());
            let bank = controller.bank();
            let launches = controller.register_bank_launches(bank, site.name, site.cycle);
            let (clocks, lane) = controller.bank_clock(bank);
            (bank, launches, clocks, lane)
        };
        self.device = Some(DeviceBinding { cache, bank, site, pinned_hits: 0, pinned_counts: Vec::new(), touched: Vec::new(), launches, clocks, lane });
        Ok(())
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(super) fn small_nodes_for_test(&self, key: &K) -> Option<u64> {
        let binding = self.device.as_ref()?;
        let identity = self.cache_keys.get(key)?;
        let cache = binding.cache.lock().unwrap_or_else(|p| p.into_inner());
        cache.small_nodes_for_test(identity)
    }

    /// The attached device cache's snapshot; shared with every bank on it.
    #[cfg(any(test, feature = "test-support"))]
    pub fn device_snapshot_for_test(&self) -> Option<super::device::Snapshot> {
        self.device.as_ref().map(|binding| super::device::snapshot_of(&binding.cache))
    }

    pub fn launch_tally(&self) -> Option<&super::device::BankLaunches> {
        self.device.as_ref().map(|binding| binding.launches.as_ref())
    }

    pub fn record_launch(&self) {
        if let Some(tally) = self.launch_tally() { tally.record(); }
    }

    /// Change attribution at a whole-cycle boundary, retaining the pinned-hit
    /// fast path and flushing its previous cycle before switching.
    pub fn cache_cycle(&mut self, cycle: super::device::Cycle) {
        if let Some(binding) = &mut self.device {
            if binding.site.cycle == cycle { return }
            if binding.pinned_hits > 0 || binding.launches.has_pending() {
                let shared = binding.cache.clone();
                let mut cache = shared.lock().unwrap_or_else(|p| p.into_inner());
                cache.sample_clock();
                binding.flush(&mut cache);
            }
            binding.site.cycle = cycle;
            binding.launches.set_cycle(cycle);
        }
    }

    pub fn cached_launch(&mut self, key: &K) -> Option<&E> {
        let entry = self.entries.get_mut(key)?;
        if !entry.valid() { return None }
        if let (Some(binding), Some(_)) = (&mut self.device, entry.cached) {
            if let Some(token) = &entry.token {
                token.hit(binding.clocks[binding.lane].index.load(std::sync::atomic::Ordering::Relaxed));
            }
            binding.pinned_hits += 1;
            let slot = entry.pinned_slot.expect("cache hit slot");
            let count = &mut binding.pinned_counts[slot].1;
            if *count == 0 { binding.touched.push(slot); }
            *count += 1;
        }
        Some(&entry.exec)
    }

    pub fn cache_miss(&mut self, key: &K, pinned: bool, node_estimate: Option<super::device::Estimate>) -> super::device::Miss {
        if self.entries.contains_key(key) && !self.valid_entry(key) { self.entries.remove(key); }
        let Some(binding) = &self.device else { return super::device::Miss::Eager };
        // `GRAPH_PREWARM=off`: a rank-local startup shape leaves no record and
        // captures on its first serving miss. Spanning sites still prewarm.
        if super::sites::defers(binding.site.spans_devices) { return super::device::Miss::Eager; }
        let identity = if let Some(identity) = self.cache_keys.get(key) { identity.clone() } else {
            self.next_cache_key = self.next_cache_key.checked_add(1).expect("graph key identity exhausted");
            let identity = super::device::Identity { bank: binding.bank, site: binding.site.name,
                key: self.next_cache_key, shape: format!("{key:?}").into() };
            self.cache_keys.insert(key.clone(), identity.clone());
            self.cache_keys_dirty = true;
            identity
        };
        let mut cache = binding.cache.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(id) = cache.update_ticket(identity.clone(), binding.site, node_estimate.clone(), pinned) {
            return super::device::Miss::Capture(id);
        }
        cache.miss(identity, binding.site, node_estimate, pinned)
    }

    fn cache_insert(&mut self, key: K, exec: E, id: u64, pinned: bool) {
        let pinned_slot = self.device.as_mut().map(|binding| {
            let slot = binding.pinned_counts.len();
            binding.pinned_counts.push((id, 0));
            // Reserve on insertion, not the first hit of a new cycle.
            if binding.touched.capacity() < binding.pinned_counts.len() {
                binding.touched.reserve(binding.pinned_counts.len() - binding.touched.len());
            }
            slot
        });
        let token = self.device.as_ref().map(|binding|
            binding.cache.lock().unwrap_or_else(|p| p.into_inner()).hit_token(id));
        self.entries.insert(key, Entry { exec, cached: Some((id, pinned)), pinned_slot, token });
    }

    pub(super) fn retain_during_prewarm(&self) -> Option<super::device::WarmBank> {
        let binding = self.device.as_ref()?;
        super::device::WarmBank::enter(&binding.cache, binding.bank)
    }

    pub fn cache_attached(&self) -> bool { self.device.is_some() }

    /// This bank's site, device and currently attributed cycle, if attached:
    /// the identity a missing variant it reports is recorded under.
    pub fn miss_site(&self) -> Option<MissSite> {
        self.device.as_ref().map(|binding| MissSite { site: binding.site.name,
            device: binding.launches.device(), cycle: binding.site.cycle })
    }

    /// Whether the attached device cache has reached its device-wide hard stop
    /// (`charged >= reserve`, measurement failed, or zero soft limit).
    pub fn cache_hard_stopped(&self) -> bool {
        self.device.as_ref().is_some_and(|binding| {
            binding.cache.lock().unwrap_or_else(|p| p.into_inner()).hard_stopped()
        })
    }

    /// Cumulative measured physical graph-pool bytes settled on the attached device cache.
    pub fn cache_charged(&self) -> u64 {
        self.device.as_ref().map_or(0, |binding| {
            binding.cache.lock().unwrap_or_else(|p| p.into_inner()).charged_bytes()
        })
    }

    /// Counts one eager run of work the owner keeps outside every graph by
    /// design (no lookup, no miss), so the device's eager runs include it.
    pub fn cache_eager(&mut self) {
        if let Some(binding) = &self.device {
            binding.cache.lock().unwrap_or_else(|p| p.into_inner()).eager_by_design(binding.site, binding.bank);
        }
    }

    /// A capture reservation independent of the bank borrow. Dropping it on any
    /// failed path cancels the ticket, without synchronizing a peer segment.
    pub fn cache_ticket(&mut self, key: &K, pinned: bool, estimate: Option<super::device::Estimate>) -> Option<CaptureTicket> {
        let super::device::Miss::Capture(id) = self.cache_miss(key, pinned, estimate) else { return None };
        let binding = self.device.as_ref()?;
        Some(CaptureTicket { cache: binding.cache.clone(), id, pinned, committed: false, updated: false,
            spans_devices: binding.site.spans_devices })
    }

    /// Returns whether the device cache retained the capture. A capture it
    /// could not measure stays owned here, uncached, until drained teardown.
    pub fn cache_commit(&mut self, key: K, exec: E, mut ticket: CaptureTicket,
        nodes: u64, width: usize, spans_devices: bool) -> bool {
        let binding = self.device.as_ref().expect("graph capture requires an attached device cache");
        assert!(std::sync::Arc::ptr_eq(&binding.cache, &ticket.cache), "graph ticket belongs to a different device cache");
        assert!(!ticket.committed, "graph capture ticket already settled");
        if !ticket.updated { self.cache_topology(ticket.id, nodes, width, spans_devices); }
        self.cache_insert(key.clone(), exec, ticket.id, ticket.pinned);
        ticket.committed = true;
        let retained = ticket.updated || ticket.cache.lock().unwrap_or_else(|p| p.into_inner()).completed_capture(ticket.id);
        if !retained {
            // The caller may already hold the raw executable for its first
            // launch. Retain its owner until ordinary drained bank teardown.
            if let Some(entry) = self.entries.get_mut(&key) { entry.cached = None; entry.token = None; }
        }
        retained
    }

    /// Cancel a failed capture, backing off allocation failures by exact key.
    /// Returns whether the caller should emit the failure warning.
    #[cfg(test)]
    fn cache_capture_failed(&mut self, id: u64, error: &anyhow::Error) -> bool {
        let Some(binding) = &self.device else { return true };
        capture_failed(&binding.cache, id, error)
    }

    /// Consume a failed reservation without cancelling its retained OOM ghost.
    pub fn cache_ticket_failed(&mut self, mut ticket: CaptureTicket, error: &anyhow::Error) -> bool {
        ticket.settle_failed(error)
    }

    pub fn cache_cancel(&mut self, id: u64) {
        if let Some(binding) = &self.device { binding.cache.lock().unwrap_or_else(|p| p.into_inner()).cancel_capture(id); }
    }

    fn cache_topology(&mut self, id: u64, nodes: u64, width: usize, spans_devices: bool) {
        if let Some(binding) = &self.device {
            binding.cache.lock().unwrap_or_else(|p| p.into_inner()).captured_topology(id, nodes, width, spans_devices);
        }
    }

    /// Explicit teardown only, after the caller drains all consumers.
    pub fn cache_clear_drained(&mut self) {
        if let Some(binding) = &self.device {
            let ids: Vec<_> = self.entries.values().filter_map(|entry| entry.cached.map(|(id, _)| id)).collect();
            binding.cache.lock().unwrap_or_else(|p| p.into_inner()).retire_native(&ids);
        }
        self.entries.clear();
        self.cache_keys.clear();
        self.retired.clear();
        if let Some(binding) = &mut self.device {
            let shared = binding.cache.clone();
            let mut cache = shared.lock().unwrap_or_else(|p| p.into_inner());
            binding.flush(&mut cache);
            binding.pinned_counts.clear();
            let lane = cache.bank_lane(binding.bank);
            cache.remove_bank(binding.bank);
            cache.assign_bank_lane(binding.bank, lane);
            cache.reattach_bank_launches(binding.bank, std::sync::Arc::clone(&binding.launches));
        }
    }

    /// Selective explicit invalidation after all consumers have drained.
    pub fn cache_remove_drained(&mut self, matches: impl Fn(&K) -> bool) {
        let keys: Vec<_> = self.entries.keys().filter(|key| matches(key)).cloned().collect();
        let ids: Vec<_> = keys.iter().filter_map(|key| self.entries.get(key)?.cached.map(|(id, _)| id)).collect();
        if let Some(binding) = &self.device {
            binding.cache.lock().unwrap_or_else(|p| p.into_inner()).retire_native(&ids);
        }
        for key in keys { self.entries.remove(&key); }
        if let Some(binding) = &self.device {
            binding.cache.lock().unwrap_or_else(|p| p.into_inner()).remove_drained(&ids);
        }
    }

    pub fn cache_tick(&mut self) {
        if let Some(binding) = &mut self.device {
            let shared = binding.cache.clone();
            let mut cache = shared.lock().unwrap_or_else(|p| p.into_inner());
            binding.flush(&mut cache);
            let changed = self.cache_keys_dirty || self.cache_key_generation != cache.identity_generation();
            if changed || binding.pinned_counts.len() > self.entries.len() {
                self.entries.retain(|_, entry| entry.valid());
                binding.pinned_counts.clear();
                for entry in self.entries.values_mut() {
                    if let Some((id, _)) = entry.cached {
                        entry.pinned_slot = Some(binding.pinned_counts.len());
                        binding.pinned_counts.push((id, 0));
                    }
                }
            }
            if changed {
                self.cache_keys.retain(|_, identity| cache.retains_identity(identity));
                self.cache_keys_dirty = false;
                self.cache_key_generation = cache.identity_generation();
            }
            cache.boundary();
        }
    }

    pub fn cache_lane_owner(&mut self, lane: usize) {
        if let Some(binding) = &mut self.device {
            binding.cache.lock().unwrap_or_else(|p| p.into_inner()).assign_bank_lane(binding.bank, lane);
            binding.launches.set_lane(lane);
            binding.lane = lane;
        }
    }

    pub fn cache_needs_boundary(&self) -> bool {
        self.device.as_ref().is_some_and(|binding| binding.cache.lock().unwrap_or_else(|p| p.into_inner()).needs_boundary())
    }

    pub fn cache_measured(&mut self, bytes: u64) {
        if let Some(binding) = &mut self.device {
            let shared = binding.cache.clone();
            let mut cache = shared.lock().unwrap_or_else(|p| p.into_inner());
            binding.flush(&mut cache);
            cache.measured_capture(bytes);
        }
    }

    /// Destroy victims without waiting for an idle lane. cudaGraphExecDestroy
    /// itself is asynchronous-safe; only captured allocation lifetime matters.
    /// # Safety
    /// Dropping E must not release captured allocations. Their persistent backing
    /// storage remains owned by the pipeline, which already orders buffer reuse.
    pub unsafe fn cache_evict_persistent(&mut self) {
        let Some(binding) = &mut self.device else { return };
        let victims: Vec<_> = {
            let mut cache = binding.cache.lock().unwrap_or_else(|p| p.into_inner());
            if !cache.has_pending_victims() { return }
            cache.refresh_cycles();
            self.entries.iter().filter_map(|(key, entry)| entry.cached
                .filter(|(id, _)| cache.persistent_victim_ready(*id)).map(|(id, _)| (key.clone(), id))).collect()
        };
        binding.cache.lock().unwrap_or_else(|p| p.into_inner()).retire_native(
            &victims.iter().map(|(_, id)| *id).collect::<Vec<_>>());
        for (key, _) in &victims { self.entries.remove(key); }
        if !victims.is_empty() {
            binding.cache.lock().unwrap_or_else(|p| p.into_inner()).destroyed(
                &victims.iter().map(|(_, id)| *id).collect::<Vec<_>>(),
                super::device::ReleaseMeasurement { released: 0 });
        }
    }

    /// The caller drains ALL device consumers at a cycle boundary first. The
    /// callback samples after destruction; failed drains retain every owner.
    pub fn cache_drain(&mut self, drain: impl FnOnce() -> anyhow::Result<()>,
        measure: impl FnOnce() -> anyhow::Result<super::device::ReleaseMeasurement>) -> anyhow::Result<()> {
        let Some(binding) = &mut self.device else { return Ok(()) };
        let victims: Vec<_> = {
            let shared = binding.cache.clone();
            let mut cache = shared.lock().unwrap_or_else(|p| p.into_inner());
            binding.flush(&mut cache);
            self.entries.iter().filter_map(|(key, entry)| entry.cached
                .filter(|(id, _)| cache.pending(*id)).map(|(id, _)| (key.clone(), id))).collect()
        };
        if !victims.is_empty() {
            drain()?;
            binding.cache.lock().unwrap_or_else(|p| p.into_inner()).retire_native(
                &victims.iter().map(|(_, id)| *id).collect::<Vec<_>>());
            for (key, _) in &victims { if let Some(entry) = self.entries.remove(key) { self.retired.push(entry.exec); } }
            // drain_retired's ordering, with the already completed drain proof.
            self.retired.clear();
            let measurement = measure()?;
            binding.cache.lock().unwrap_or_else(|p| p.into_inner()).destroyed(
                &victims.iter().map(|(_, id)| *id).collect::<Vec<_>>(), measurement);
        }
        let mut cache = binding.cache.lock().unwrap_or_else(|p| p.into_inner());
        cache.serial_boundary();
        if self.cache_keys_dirty || self.cache_key_generation != cache.identity_generation() {
            self.cache_keys.retain(|_, identity| cache.retains_identity(identity));
            self.cache_keys_dirty = false;
            self.cache_key_generation = cache.identity_generation();
        }
        cache.boundary();
        Ok(())
    }

    pub fn census_capture_key(&self, bank: &str, rank: i32, lane: Option<usize>, key: &K,
        exec: *mut std::ffi::c_void) {
        super::census::capture_key(self.family, bank, self as *const Self as usize, rank, lane, key, exec);
    }

    pub fn census_capture_device_key(&self, bank: &str, device: i32, key: &K,
        exec: *mut std::ffi::c_void) {
        super::census::capture_device_key(self.family, bank, self as *const Self as usize,
            device, None, key, exec);
    }

    fn valid_entry(&self, key: &K) -> bool {
        self.entries.get(key).is_some_and(Entry::valid)
    }
    pub fn get(&self, key: &K) -> Option<&E> {
        let entry = self.entries.get(key)?;
        entry.valid().then_some(&entry.exec)
    }
    pub fn len(&self) -> usize { self.entries.len() }
    pub fn contains(&self, key: &K) -> bool { self.valid_entry(key) }
    pub fn keys(&self) -> Vec<K> { self.entries.keys().cloned().collect() }
    pub fn count(&self, matches: impl Fn(&K) -> bool) -> usize {
        self.entries.keys().filter(|key| matches(key)).count()
    }
}

impl<K: Hash + Eq + Clone + std::fmt::Debug, P> GraphBank<K, super::GraphOwner<'_, P>> {
    /// Asynchronously pre-uploads a resident graph for `key` on `stream`.
    /// Native skips the driver call if the handle is already uploaded on `stream`.
    ///
    /// # Safety
    /// `stream` is a live CUDA stream (or null for stream 0) on this bank's device.
    #[allow(dead_code)]
    pub unsafe fn prefetch_upload(&self, library: &cuteafd_ffi::NativeLibrary,
        key: &K, stream: *mut std::ffi::c_void) -> anyhow::Result<bool> {
        let Some(owner) = self.get(key) else { return Ok(false); };
        // SAFETY: `owner.raw` is a live resident handle owned by this bank.
        unsafe { library.cuda_graph_upload(owner.raw, stream)?; }
        Ok(true)
    }
}

impl<K, E> Drop for GraphBank<K, E> {
    fn drop(&mut self) {
        if let Some(binding) = &mut self.device {
            let shared = binding.cache.clone();
            let mut cache = shared.lock().unwrap_or_else(|p| p.into_inner());
            binding.flush(&mut cache);
            binding.pinned_counts.clear();
            cache.remove_bank(binding.bank);
        }

    }
}

#[cfg(test)]
mod missing_variant_tests {
    use super::*;
    use super::super::device::Cycle;

    fn site(site: &'static str, device: i32, cycle: Cycle) -> Option<MissSite> {
        Some(MissSite { site, device, cycle })
    }

    #[test]
    fn prefill_and_verify_misses_of_one_shape_are_separate_variants() {
        // A prefill-slot bank and a verify-pass bank that miss the same shape
        // are two missing graphs: their sites (or devices) differ.
        let family = "missing-variant-cycle-test";
        let shape = "backbone_shared rows=62 layer=0";
        assert!(note_eager_in(family, shape, site("prefill-slot", -1, Cycle::Prefill), String::new));
        assert!(note_eager_in(family, shape, site("verify-pass", -1, Cycle::Verify), String::new),
            "a verify bank miss merged into the prefill bank variant of the same shape");
        assert!(note_eager_in(family, shape, site("verify-pass", -2, Cycle::Verify), String::new),
            "a miss on another device merged into this device's variant");
        assert!(!note_eager_in(family, shape, site("verify-pass", -1, Cycle::Verify), String::new));
        let ours: Vec<_> = missing_variants().into_iter().filter(|variant| variant.family == family)
            .map(|variant| (variant.site, variant.device, variant.cycles, variant.runs)).collect();
        assert_eq!(ours, vec![(Some("prefill-slot"), Some(-1), vec![(Cycle::Prefill, 1)], 1),
            (Some("verify-pass"), Some(-1), vec![(Cycle::Verify, 2)], 2),
            (Some("verify-pass"), Some(-2), vec![(Cycle::Verify, 1)], 1)]);
    }

    #[test]
    fn one_bank_key_missing_in_several_cycles_is_one_variant() {
        // One bank switches cycles at pass boundaries but keeps its keys: the
        // same key missing in a decode and a verify pass is one missing graph,
        // with its runs attributed per cycle.
        let family = "missing-variant-one-bank-test";
        let shape = "backbone_shared rows=4 layer=0";
        assert!(note_eager_in(family, shape, site("target", -1, Cycle::Decode), String::new));
        assert!(!note_eager_in(family, shape, site("target", -1, Cycle::Verify), String::new),
            "a cycle switch split one missing graph into two variants");
        assert!(!note_eager_in(family, shape, site("target", -1, Cycle::Decode), String::new));
        let ours: Vec<_> = missing_variants().into_iter().filter(|variant| variant.family == family)
            .map(|variant| (variant.cycles, variant.runs)).collect();
        assert_eq!(ours, vec![(vec![(Cycle::Decode, 2), (Cycle::Verify, 1)], 3)]);
    }

    #[test]
    fn a_bank_reports_its_attributed_cycle() -> anyhow::Result<()> {
        use super::super::device::{Basis, Preference, Site};
        let mut bank = GraphBank::<u32, ()>::with_family("deepseek_v41");
        assert_eq!(bank.miss_site(), None);
        bank.attach_device_for_test(-88551, 64 << 20, Site { name: "missing-variant-cycle", cycle: Cycle::Prefill,
            preference: Preference::Adaptive, bootstrap: 2 << 20, basis: Basis::Bytes, spans_devices: false })?;
        assert_eq!(bank.miss_site(), site("missing-variant-cycle", -88551, Cycle::Prefill));
        bank.cache_cycle(Cycle::Verify);
        assert_eq!(bank.miss_site(), site("missing-variant-cycle", -88551, Cycle::Verify));
        Ok(())
    }
}

#[cfg(test)]
mod device_tests {
    use super::*;
    use super::super::device::{Cycle, Miss, Preference, ReleaseMeasurement, Site};
    fn site() -> Site { Site { name: "bank-test", cycle: Cycle::Decode, preference: Preference::Capture, bootstrap: 10, basis: super::super::device::Basis::Bytes, spans_devices: false } }

    /// `GPU_GRAPH_RESERVE=0` runs decode eagerly (#2586): a bank attached to a
    /// zero reserve never issues a capture ticket, so callers such as GLM
    /// Flash's `replay_on` run every segment eagerly and capture nothing.
    #[test]
    fn zero_reserve_never_issues_a_capture_ticket() -> anyhow::Result<()> {
        let mut bank: GraphBank<u32, u32> = GraphBank::new();
        bank.attach_device_for_test(-164_420, 0, site())?;
        for step in 0..4 {
            for key in 0..8 {
                assert!(matches!(bank.cache_miss(&key, false, None), Miss::Eager), "step {step} key {key}");
                assert!(bank.cache_ticket(&key, false, None).is_none(), "step {step} key {key}");
                assert!(bank.cached_launch(&key).is_none());
            }
            bank.cache_tick();
        }
        let row = super::super::device::snapshots().into_iter().find(|row| row.device == -164_420).unwrap();
        assert_eq!((row.reserve, row.charged, row.hard_stopped), (0, 0, true));
        Ok(())
    }
    /// Work an owner keeps outside every graph by design is counted as an
    /// eager run of the bank's site and current cycle, with no miss and no
    /// record; an unattached bank counts nothing.
    #[test]
    fn by_design_eager_runs_count_without_a_miss() -> anyhow::Result<()> {
        let mut bank: GraphBank<u32, u32> = GraphBank::new();
        bank.cache_eager();
        bank.attach_device_for_test(-164_421, 64 << 20, site())?;
        bank.cache_eager();
        bank.cache_cycle(Cycle::Verify);
        bank.cache_eager();
        bank.cache_eager();
        let row = super::super::device::snapshots().into_iter().find(|row| row.device == -164_421).unwrap();
        for (cycle, runs) in [(Cycle::Decode, 1), (Cycle::Verify, 2)] {
            let counters = row.cycles[&cycle];
            assert_eq!((counters.eager_runs, counters.eager_other, counters.misses), (runs, runs, 0), "{cycle:?}");
            let site = row.update_sites["bank-test"][&cycle];
            assert_eq!((site.eager_runs, site.eager_other, site.misses), (runs, runs, 0), "{cycle:?}");
        }
        Ok(())
    }
    #[test]
    fn cross_bank_native_update_invalidates_old_key_and_survives_donor_drop() -> anyhow::Result<()> {
        use super::super::GraphOwner;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory_usage(&library, 0, 128 << 20, 0)?;
        let mut donor = GraphBank::new();
        let mut receiver = GraphBank::new();
        // Synthetic cache isolates the global device registry from fixture GPU0.
        for bank in [&mut donor, &mut receiver] {
            bank.attach_device_for_test(-164_405, 100, site())?;
        }
        donor.cache_lane_owner(1);
        receiver.cache_lane_owner(0);
        let mut ticket = donor.cache_ticket(&1, false, None).unwrap();
        // SAFETY: no fixture device work or captured allocations.
        let source = unsafe { library.cuda_graph_capture_source(std::ptr::null_mut())? };
        let (raw, nodes, width, spans, _) = ticket.complete_source(&library, source, std::ptr::null_mut())?;
        // SAFETY: fixture graph never uses device allocations.
        let owner = unsafe { GraphOwner::new(&library, 0, raw, ())? };
        donor.cache_commit(1, owner, ticket, nodes as u64, width, spans);
        donor.cache_measured(10);
        let cache = donor.device.as_ref().unwrap().cache.clone();
        cache.lock().unwrap().advance_for_update_fixture(1, 2);
        cache.lock().unwrap().set_soft_limit_for_fixture(10);
        let mut ticket = receiver.cache_ticket(&2, false, None).expect("soft-cap source update admitted");
        // SAFETY: source-only fixture records no work.
        let source = unsafe { library.cuda_graph_capture_source(std::ptr::null_mut())? };
        let (new, nodes, width, spans, _) = ticket.complete_source(&library, source, std::ptr::null_mut())?;
        assert_ne!(new, raw);
        // SAFETY: receiver owns the transferred generation.
        let owner = unsafe { GraphOwner::new(&library, 0, new, ())? };
        receiver.cache_commit(2, owner, ticket, nodes as u64, width, spans);
        assert!(donor.cached_launch(&1).is_none());
        assert!(donor.get(&1).is_none());
        assert!(!donor.contains(&1));
        assert!(receiver.cached_launch(&2).is_some());
        drop(donor);
        // SAFETY: new owner remains live after the old bank's generation retires.
        unsafe { library.cuda_graph_launch(new, std::ptr::null_mut())?; }
        let snapshot = super::super::device::snapshots().into_iter().find(|row| row.device == -164_405).unwrap();
        assert_eq!(snapshot.charged, 10);
        assert_eq!(snapshot.live_bytes, 10);
        assert_eq!(snapshot.cycles[&Cycle::Decode].updates_soft, 1);
        drop(receiver);
        Ok(())
    }

    /// A launch's graphs never outlive its banks: the same signature reuses a live bank's cold
    /// graph, but never a dropped bank's, even while another bank keeps the device cache alive.
    ///
    /// This uses the C stand-in, so it covers only the Rust cache and error handling. It doesn't show
    /// real CUDA capture, update, instantiation, upload, stream order, handle rejection, cleanup or
    /// memory use, and it doesn't replace any GPU test.
    ///
    /// The live cases check `bank_lane` and `cold_age`. In the dropped cases, `remove_bank` hides both
    /// of them. If it leaves the record behind, the last case reuses that graph, through all three.
    #[test]
    fn a_dropped_bank_leaves_no_donor_for_the_same_signature() -> anyhow::Result<()> {
        use super::super::GraphOwner;
        use anyhow::Context as _;
        use std::mem::ManuallyDrop;
        // The fixture frees a graph when its owner drops and, unlike the native side, never
        // rejects a stale handle. This test never frees its few graphs (the process leaks them, and each
        // test loads its own fixture), so a donor left behind by a bug fails an assertion instead
        // of reading freed memory. The next test checks cleanup, where nothing can reuse the graph.
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory_usage(&library, 0, 128 << 20, 0)?;
        // Written by hand: each lane's cycles before and after the donor's capture on lane 1, and whether
        // it's reused. A graph is cold once its own lane is more than one cycle past its last use.
        #[rustfmt::skip]
        const CASES: [(i32, &str, bool, [usize; 2], [usize; 2], bool); 6] = [
            (-264_501, "live, its own lane is cold", false, [0, 0], [0, 2], true),
            (-264_502, "live, only the other lane is cold", false, [0, 0], [2, 0], false),
            (-264_503, "live, used one cycle ago", false, [0, 3], [0, 1], false),
            (-264_504, "live, both lanes are cold", false, [0, 0], [2, 2], true),
            (-264_505, "dropped, its own lane is cold", true, [0, 0], [0, 2], false),
            (-264_506, "dropped, both lanes are cold", true, [0, 0], [2, 2], false),
        ];
        for (device, case, dropped, before, after, reused) in CASES {
            let first_event = fixture.events()?.len();
            let mut donor = GraphBank::new();
            let mut receiver = GraphBank::new();
            for bank in [&mut donor, &mut receiver] { bank.attach_device_for_test(device, 100, site())?; }
            donor.cache_lane_owner(1);
            receiver.cache_lane_owner(0);
            let cache = receiver.device.as_ref().unwrap().cache.clone();
            let advance = |cycles: [usize; 2]| for (lane, cycles) in cycles.into_iter().enumerate() {
                cache.lock().unwrap().advance_for_update_fixture(lane, cycles);
            };
            advance(before);
            let mut ticket = donor.cache_ticket(&1, false, None).unwrap();
            // SAFETY: no fixture device work or captured allocations.
            let source = unsafe { library.cuda_graph_capture_source(std::ptr::null_mut())? };
            assert!(!source.signature.is_empty(), "an empty signature can never transfer");
            let signature = source.signature.clone();
            let (raw, nodes, width, spans, _) = ticket.complete_source(&library, source, std::ptr::null_mut())?;
            // SAFETY: fixture graph never uses device allocations.
            let owner = ManuallyDrop::new(unsafe { GraphOwner::new(&library, 0, raw, ())? });
            donor.cache_commit(1, owner, ticket, nodes as u64, width, spans);
            donor.cache_measured(10);
            advance(after);
            // Dropping a bank never lowers the charge, so every case is at the limit and looks for a donor.
            cache.lock().unwrap().set_soft_limit_for_fixture(10);
            let donor = if dropped { drop(donor); None } else { Some(donor) };
            // With no donor, the receiver still gets a ticket for a new graph, so every case must have one.
            let mut ticket = receiver.cache_ticket(&2, false, None).with_context(|| format!("{case}: no ticket"))?;
            // SAFETY: source-only fixture records no work.
            let source = unsafe { library.cuda_graph_capture_source(std::ptr::null_mut())? };
            assert_eq!(source.signature, signature, "{case}: the receiver must offer the same signature");
            let (new, nodes, width, spans, _) = ticket.complete_source(&library, source, std::ptr::null_mut())
                .with_context(|| format!("{case}: the receiver's graph failed"))?;
            let updated = ticket.updated;
            // SAFETY: the receiver owns this new or transferred graph.
            let owner = ManuallyDrop::new(unsafe { GraphOwner::new(&library, 0, new, ())? });
            receiver.cache_commit(2, owner, ticket, nodes as u64, width, spans);
            assert_eq!(updated, reused, "{case}: reused a donor's graph");
            // Instantiate and upload the donor's graph, then update and upload it, or make and upload a new one.
            // The transfer has no event of its own.
            assert_eq!(&fixture.events()?[first_event..], if reused { "GuUu" } else { "GuGu" }, "{case}");
            let snapshot = super::super::device::snapshots().into_iter().find(|row| row.device == device).unwrap();
            assert!(snapshot.charged >= 10, "{case}: below the soft limit, no donor is looked for");
            let counters = &snapshot.cycles[&Cycle::Decode];
            // The native side may reject a stale handle, so even offering one counts as a failure here.
            assert_eq!((counters.updates_soft, counters.no_cold_donor_soft, counters.update_failures),
                (u64::from(reused), u64::from(!reused), 0), "{case}: updates, no donor found, failed updates");
            drop((donor, receiver));
        }
        Ok(())
    }

    /// The owner's drop destroys its graph exactly once, after its bank is gone. Only this bank used the
    /// cache, and its ticket is settled, so nothing can use the graph, whatever `remove_bank` leaves
    /// behind. The stand-in writes one `g` for each destroy call, so this never reads a freed graph. It
    /// doesn't show real CUDA cleanup or memory use.
    #[test]
    fn a_graph_is_destroyed_once_after_its_bank_and_last_owner_are_dropped() -> anyhow::Result<()> {
        use super::super::GraphOwner;
        use std::rc::Rc;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory_usage(&library, 0, 128 << 20, 0)?;
        let mut bank = GraphBank::new();
        bank.attach_device_for_test(-264_511, 100, site())?;
        let cache = std::sync::Arc::downgrade(&bank.device.as_ref().unwrap().cache);
        let mut ticket = bank.cache_ticket(&1, false, None).unwrap();
        // SAFETY: no fixture device work or captured allocations.
        let source = unsafe { library.cuda_graph_capture_source(std::ptr::null_mut())? };
        let (raw, nodes, width, spans, _) = ticket.complete_source(&library, source, std::ptr::null_mut())?;
        // SAFETY: fixture graph never uses device allocations.
        let owner = Rc::new(unsafe { GraphOwner::new(&library, 0, raw, ())? });
        bank.cache_commit(1, Rc::clone(&owner), ticket, nodes as u64, width, spans);
        assert_eq!((Rc::strong_count(&owner), fixture.events()?), (2, "Gu".to_owned()), "in the bank");
        drop(bank);
        assert_eq!((Rc::strong_count(&owner), fixture.events()?), (1, "Gu".to_owned()), "after the bank's drop");
        assert!(cache.upgrade().is_none(), "nothing else has this device's cache");
        drop(owner);
        assert_eq!(fixture.events()?, "Gug", "destroyed once");
        Ok(())
    }

    /// The stand-in refuses to instantiate a new graph. The exact error must reach the caller, and settling
    /// it must leave no reservation. The same key can then capture again. This doesn't cover an update,
    /// transfer or upload error, or any real CUDA error.
    #[test]
    fn a_new_graph_error_reaches_the_caller_and_leaves_no_reservation() -> anyhow::Result<()> {
        use super::super::GraphOwner;
        use std::mem::ManuallyDrop;
        const DEVICE: i32 = -264_512;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory_usage(&library, 0, 128 << 20, 0)?;
        let reserved = || {
            let row = super::super::device::snapshots().into_iter().find(|row| row.device == DEVICE).unwrap();
            (row.pending_capture, row.pools.live_execs)
        };
        let mut bank = GraphBank::new();
        bank.attach_device_for_test(DEVICE, 100, site())?;
        let mut ticket = bank.cache_ticket(&1, false, None).unwrap();
        assert_eq!(reserved(), (10, 1), "the ticket's reservation");
        // SAFETY: no fixture device work or captured allocations.
        let source = unsafe { library.cuda_graph_capture_source(std::ptr::null_mut())? };
        // 5 isn't the allocation-failure status, which has its own recovery.
        fixture.configure_capture(&library, 5)?;
        let failed = ticket.complete_source(&library, source, std::ptr::null_mut());
        let error = ticket.capture_result(failed).err().expect("the failed graph was accepted");
        fixture.configure_capture(&library, 0)?;
        assert_eq!(error.downcast_ref(), Some(&cuteafd_ffi::NativeStatusError {
            context: "cuda_graph_source_instantiate".into(), status: 5, detail: "injected CPU fixture failure".into() }),
            "the exact error: {error:#}");
        assert!(!ticket.updated);
        drop(ticket);
        assert_eq!((reserved(), fixture.events()?), ((0, 0), String::new()), "after the error");
        let mut ticket = bank.cache_ticket(&1, false, None).expect("the same key can capture again");
        // SAFETY: no fixture device work or captured allocations.
        let source = unsafe { library.cuda_graph_capture_source(std::ptr::null_mut())? };
        let (raw, nodes, width, spans, _) = ticket.complete_source(&library, source, std::ptr::null_mut())?;
        // SAFETY: fixture graph never uses device allocations. Never freed, as in the donor test.
        let owner = ManuallyDrop::new(unsafe { GraphOwner::new(&library, 0, raw, ())? });
        bank.cache_commit(1, owner, ticket, nodes as u64, width, spans);
        assert!(bank.cached_launch(&1).is_some());
        assert_eq!(fixture.events()?, "Gu", "one new graph, then its upload");
        Ok(())
    }

    #[test]
    fn source_capture_and_donor_update_upload_on_stream_before_launch() -> anyhow::Result<()> {
        use super::super::GraphOwner;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory_usage(&library, 0, 128 << 20, 0)?;
        let mut donor = GraphBank::new();
        let mut receiver = GraphBank::new();
        for bank in [&mut donor, &mut receiver] {
            bank.attach_device_for_test(-164_408, 100, site())?;
        }
        donor.cache_lane_owner(1);
        receiver.cache_lane_owner(0);
        let stream_a = 0x1000usize as *mut std::ffi::c_void;
        let stream_b = 0x2000usize as *mut std::ffi::c_void;

        // 1. Fresh capture/instantiate uploads on stream_a before launch.
        let mut ticket = donor.cache_ticket(&1, false, None).unwrap();
        // SAFETY: CPU fixture records no device work or captured allocations.
        let source = unsafe { library.cuda_graph_capture_source(stream_a)? };
        let (raw, nodes, width, spans, _) = ticket.complete_source(&library, source, stream_a)?;
        assert_eq!(fixture.events()?, "Gu", "fresh instantiate must upload before launch");
        // SAFETY: fixture graph has no device operands.
        let owner = unsafe { GraphOwner::new(&library, 0, raw, ())? };
        donor.cache_commit(1, owner, ticket, nodes as u64, width, spans);
        donor.cache_measured(10);
        // SAFETY: fixture submits no device work.
        unsafe { library.cuda_graph_launch(raw, stream_a)?; }
        assert_eq!(fixture.events()?, "GuL");

        // 2. Donor update uploads on stream_b inside complete_source, before launch.
        let cache = donor.device.as_ref().unwrap().cache.clone();
        cache.lock().unwrap().advance_for_update_fixture(1, 2);
        cache.lock().unwrap().set_soft_limit_for_fixture(10);
        let mut ticket = receiver.cache_ticket(&2, false, None).expect("soft-cap update admitted");
        // SAFETY: CPU fixture records no device work.
        let source = unsafe { library.cuda_graph_capture_source(stream_b)? };
        let (new, nodes, width, spans, _) = ticket.complete_source(&library, source, stream_b)?;
        assert_eq!(fixture.events()?, "GuLUu",
            "donor update must issue cudaGraphUpload on launch stream before first launch");
        // SAFETY: stale donor handle must reject upload; receiver commits and launches.
        unsafe { assert!(library.cuda_graph_upload(raw, stream_b).is_err()); }
        let owner = unsafe { GraphOwner::new(&library, 0, new, ())? };
        receiver.cache_commit(2, owner, ticket, nodes as u64, width, spans);
        // SAFETY: prefetch on same stream is idempotent; prefetch on a new stream uploads ahead of launch.
        unsafe {
            assert!(receiver.prefetch_upload(&library, &2, stream_b)?);
            assert_eq!(fixture.events()?, "GuLUu", "redundant prefetch on same stream must be a no-op");
            library.cuda_graph_launch(new, stream_b)?;
            assert_eq!(fixture.events()?, "GuLUuL");
            assert!(receiver.prefetch_upload(&library, &2, stream_a)?);
            assert_eq!(fixture.events()?, "GuLUuLu", "prefetch on another stream uploads ahead of launch");
            library.cuda_graph_launch(new, stream_a)?;
            assert_eq!(fixture.events()?, "GuLUuLuL");
        }
        drop(donor);
        drop(receiver);
        Ok(())
    }

    const CAPTURE_STREAM: *mut std::ffi::c_void = 0x3000usize as *mut std::ffi::c_void;

    fn gpu_out_of_memory() -> anyhow::Error { cuteafd_ffi::cuda_status_to_result("recorded launch", 2).unwrap_err() }

    /// #894: refused GPU memory, wherever it strikes, leaves no capture, no executable and a key
    /// that cools down; the caller is told to run without a graph.
    #[test]
    fn refused_memory_declines_the_capture_and_cools_the_key_down() -> anyhow::Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let budget = || anyhow::Error::from(cuteafd_core::serving_capacity::CapacityError::GpuBudgetExceeded {
            device: 0, required: 3, budget: 2, shortfall: 1 });
        type Recorded = Option<fn() -> anyhow::Error>;
        let recorded: [(i32, Recorded, bool); 5] = [
            (13, None, false), // begin
            (0, Some(gpu_out_of_memory), false), // recording, with a graph of what preceded it
            (cuteafd_ffi::CUTEAFD_STATUS_ALLOCATION_FAILED, None, false), // end
            (15, None, false), // instantiate
            (0, None, true), // the coordinator's budget
        ];
        for (case, (status, failure, over_budget)) in recorded.into_iter().enumerate() {
            let device = -164_430 - case as i32;
            let mut bank = GraphBank::<u32, u32>::new();
            bank.attach_device_for_test(device, 100, site())?;
            let mut ticket = bank.cache_ticket(&1, false, None).expect("a new key captures");
            fixture.configure_capture(&library, status)?;
            let mut recordings = 0;
            // SAFETY: the CPU fixture records no device work.
            let captured = unsafe { super::super::capture(&library, CAPTURE_STREAM, &mut ticket, || {
                recordings += 1;
                if over_budget { return Err(budget()); }
                failure.map_or(Ok(()), |failure| Err(failure()))
            }) };
            fixture.configure_capture(&library, 0)?;
            assert!(captured?.is_none(), "case {case}");
            drop(ticket);
            assert_eq!(recordings, i32::from(status != 13), "case {case}");
            assert_eq!(fixture.events()?, "", "case {case}: no executable");
            bank.cache_measured(0);
            for _ in 0..256 { assert!(bank.cache_ticket(&1, false, None).is_none(), "case {case}: cooldown"); }
            assert!(bank.cache_ticket(&1, false, None).is_some(), "case {case}: the cooldown expires");
        }
        Ok(())
    }

    /// Errors that are no memory refusal, and streams that may still be recording, stay errors.
    #[test]
    fn a_capture_is_declined_only_when_the_segment_can_run_once() -> anyhow::Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let peer = Site { spans_devices: true, ..site() };
        for (case, (site, status, record, message)) in [
            (site(), 5, None, "status 5"),
            (site(), 0, Some(anyhow::anyhow!("CUDA out of memory")), "CUDA out of memory"),
            (site(), 0, Some(cuteafd_ffi::cuda_status_to_result("launch", 4).unwrap_err()), "CUDA status 4"),
            (site(), 16, None, "still records"),
            (site(), 16, Some(gpu_out_of_memory()), "still records"),
            // The peer's stream may not have left a capture whose end failed.
            (peer, cuteafd_ffi::CUTEAFD_STATUS_ALLOCATION_FAILED, None, "status 4"),
        ].into_iter().enumerate() {
            let mut bank = GraphBank::<u32, u32>::new();
            bank.attach_device_for_test(-164_440 - case as i32, 100, site)?;
            let mut ticket = bank.cache_ticket(&1, false, None).expect("a new key captures");
            fixture.configure_capture(&library, status)?;
            // SAFETY: the CPU fixture records no device work.
            let captured = unsafe { super::super::capture(&library, CAPTURE_STREAM, &mut ticket,
                || record.map_or(Ok(()), Err)) };
            fixture.configure_capture(&library, 0)?;
            let error = captured.expect_err("the segment must not run eagerly");
            assert!(format!("{error:#}").contains(message), "case {case}: {error:#}");
            assert_eq!(fixture.events()?, "", "case {case}: no executable");
        }
        // A spanning capture that did end has released both streams.
        let mut bank = GraphBank::<u32, u32>::new();
        bank.attach_device_for_test(-164_449, 100, peer)?;
        let mut ticket = bank.cache_ticket(&1, false, None).expect("a new key captures");
        // SAFETY: the CPU fixture records no device work.
        let captured = unsafe { super::super::capture(&library, CAPTURE_STREAM, &mut ticket, || Err(gpu_out_of_memory())) };
        assert!(captured?.is_none());
        Ok(())
    }

    /// An untagged recording error must not hide that the device failed too.
    #[test]
    fn a_failed_end_keeps_its_native_status_beside_the_recording_error() -> anyhow::Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let mut bank = GraphBank::<u32, u32>::new();
        bank.attach_device_for_test(-164_450, 100, site())?;
        let mut ticket = bank.cache_ticket(&1, false, None).expect("a new key captures");
        fixture.configure_capture(&library, 5)?;
        // SAFETY: the CPU fixture records no device work.
        let error = unsafe { super::super::capture(&library, CAPTURE_STREAM, &mut ticket, || Err(anyhow::anyhow!("bad extent"))) }
            .unwrap_err();
        let native = error.chain().find_map(|cause| cause.downcast_ref::<cuteafd_ffi::NativeStatusError>());
        assert_eq!(native.map(|native| native.status), Some(5));
        assert!(format!("{error:#}").contains("bad extent"));
        Ok(())
    }

    /// When recording and the end both fail, one error decides the result and the cooldown alike.
    #[test]
    fn one_error_decides_the_result_and_the_cooldown() -> anyhow::Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let budget = || anyhow::Error::from(cuteafd_core::serving_capacity::CapacityError::GpuBudgetExceeded {
            device: 0, required: 3, budget: 2, shortfall: 1 });
        for (case, (recorded, end, refused)) in [
            // The budget refused memory first, whatever the end says.
            (budget(), 5, true),
            (budget(), cuteafd_ffi::CUTEAFD_STATUS_ALLOCATION_FAILED, true),
            // The recording failed for another reason, so it would fail again without a graph.
            (anyhow::anyhow!("bad extent"), cuteafd_ffi::CUTEAFD_STATUS_ALLOCATION_FAILED, false),
        ].into_iter().enumerate() {
            let mut bank = GraphBank::<u32, u32>::new();
            bank.attach_device_for_test(-164_470 - case as i32, 100, site())?;
            let mut ticket = bank.cache_ticket(&1, false, None).expect("a new key captures");
            fixture.configure_capture(&library, end)?;
            // SAFETY: the CPU fixture records no device work.
            let captured = unsafe { super::super::capture(&library, CAPTURE_STREAM, &mut ticket, || Err(recorded)) };
            fixture.configure_capture(&library, 0)?;
            drop(ticket);
            bank.cache_measured(0);
            if refused {
                assert!(captured?.is_none(), "case {case}");
                for _ in 0..256 { assert!(bank.cache_ticket(&1, false, None).is_none(), "case {case}: cooldown"); }
            } else {
                let error = captured.expect_err("the recording's error must not be hidden");
                assert!(!cuteafd_ffi::is_gpu_memory_refusal(&error), "case {case}: {error:#}");
                let text = format!("{error:#}");
                assert!(text.contains("bad extent") && text.contains("status 4"), "case {case}: {text}");
            }
            assert!(bank.cache_ticket(&1, false, None).is_some(), "case {case}: captured again");
        }
        Ok(())
    }

    /// #894: reusing an old executable for the key counts as a capture too. Memory refused while
    /// recording, or by the upload of the re-keyed executable, cools the new key down.
    #[test]
    fn refused_memory_while_reusing_an_executable_cools_the_key_down() -> anyhow::Result<()> {
        use super::super::GraphOwner;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        for (case, status) in [cuteafd_ffi::CUTEAFD_STATUS_ALLOCATION_FAILED, 15].into_iter().enumerate() {
            let device = -164_460 - case as i32;
            let mut donor = GraphBank::new();
            let mut receiver = GraphBank::<u32, GraphOwner<'_, ()>>::new();
            for bank in [&mut donor, &mut receiver] { bank.attach_device_for_test(device, 100, site())?; }
            donor.cache_lane_owner(1);
            receiver.cache_lane_owner(0);
            let mut ticket = donor.cache_ticket(&1, false, None).unwrap();
            // SAFETY: the CPU fixture records no device work and its graph has no operands.
            unsafe {
                let (raw, nodes, width, spans, _) = super::super::capture(&library, CAPTURE_STREAM, &mut ticket, || Ok(()))?
                    .expect("memory for the first graph");
                donor.cache_commit(1, GraphOwner::new(&library, 0, raw, ())?, ticket, nodes as u64, width, spans);
            }
            donor.cache_measured(10);
            let cache = donor.device.as_ref().unwrap().cache.clone();
            cache.lock().unwrap().advance_for_update_fixture(1, 2);
            cache.lock().unwrap().set_soft_limit_for_fixture(10);

            let mut ticket = receiver.cache_ticket(&2, false, None).expect("soft-cap update admitted");
            fixture.configure_capture(&library, status)?;
            // SAFETY: as above.
            let captured = unsafe { super::super::capture(&library, CAPTURE_STREAM, &mut ticket, || Ok(())) };
            fixture.configure_capture(&library, 0)?;
            assert!(captured?.is_none(), "case {case}");
            assert_eq!(ticket.updated(), status == 15, "case {case}: the upload fails after the donor changed hands");
            drop(ticket);
            receiver.cache_measured(0);
            for _ in 0..256 { assert!(receiver.cache_ticket(&2, false, None).is_none(), "case {case}: cooldown"); }
            assert!(receiver.cache_ticket(&2, false, None).is_some(), "case {case}: the cooldown expires");
            let snapshot = super::super::device::snapshots().into_iter().find(|row| row.device == device).unwrap();
            assert_eq!(snapshot.pools.live_execs, u64::from(status != 15), "case {case}");
        }
        Ok(())
    }

    #[test]
    fn startup_prewarm_waits_for_each_upload_before_the_next_capture() -> anyhow::Result<()> {
        use super::super::GraphOwner;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory_usage(&library, 0, 128 << 20, 0)?;
        let mut bank = GraphBank::new();
        bank.attach_device_for_test(-164_409, 100, site())?;
        fn capture<'l>(library: &'l cuteafd_ffi::NativeLibrary, bank: &mut GraphBank<u32, GraphOwner<'l, ()>>,
            key: u32) -> anyhow::Result<()> {
            let stream = 0x3000usize as *mut std::ffi::c_void;
            let mut ticket = bank.cache_ticket(&key, false, None).expect("a new key captures");
            // SAFETY: CPU fixture records no device work or captured allocations.
            let source = unsafe { library.cuda_graph_capture_source(stream)? };
            let (raw, nodes, width, spans, _) = ticket.complete_source(library, source, stream)?;
            // SAFETY: fixture graph has no device operands.
            let owner = unsafe { GraphOwner::new(library, 0, raw, ())? };
            bank.cache_commit(key, owner, ticket, nodes as u64, width, spans);
            bank.cache_measured(10);
            Ok(())
        }
        // Serving: the upload stays asynchronous ahead of the first launch.
        capture(&library, &mut bank, 1)?;
        assert_eq!(fixture.events()?, "Gu");
        // Startup prewarm: the stream is idle again (S) before the next capture
        // can rebind it, for every prewarm capture.
        {
            let _startup = super::super::sites::startup(true).expect("spanning startup always prewarms");
            capture(&library, &mut bank, 2)?;
            capture(&library, &mut bank, 3)?;
        }
        assert_eq!(fixture.events()?, "GuGuSGuS", "each startup upload completes before the next capture");
        capture(&library, &mut bank, 4)?;
        assert_eq!(fixture.events()?, "GuGuSGuSGu", "leaving startup restores asynchronous upload");
        drop(bank);
        Ok(())
    }

    #[test]
    fn donor_update_upload_failure_destroys_exec_and_cleans_cache() -> anyhow::Result<()> {
        use super::super::GraphOwner;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory_usage(&library, 0, 128 << 20, 0)?;
        let mut donor = GraphBank::new();
        let mut receiver = GraphBank::new();
        for bank in [&mut donor, &mut receiver] {
            bank.attach_device_for_test(-164_410, 100, site())?;
        }
        donor.cache_lane_owner(1);
        receiver.cache_lane_owner(0);
        let mut ticket = donor.cache_ticket(&1, false, None).unwrap();
        // SAFETY: CPU fixture records no device work.
        let source = unsafe { library.cuda_graph_capture_source(std::ptr::null_mut())? };
        let (raw, nodes, width, spans, _) = ticket.complete_source(&library, source, std::ptr::null_mut())?;
        // SAFETY: fixture graph has no device operands.
        let owner = unsafe { GraphOwner::new(&library, 0, raw, ())? };
        donor.cache_commit(1, owner, ticket, nodes as u64, width, spans);
        donor.cache_measured(10);
        let cache = donor.device.as_ref().unwrap().cache.clone();
        cache.lock().unwrap().advance_for_update_fixture(1, 2);
        cache.lock().unwrap().set_soft_limit_for_fixture(10);

        let mut ticket = receiver.cache_ticket(&2, false, None).expect("soft-cap update admitted");
        // SAFETY: CPU fixture records no device work.
        let source = unsafe { library.cuda_graph_capture_source(std::ptr::null_mut())? };
        fixture.configure_capture(&library, 12)?;
        let completed = ticket.complete_source(&library, source, std::ptr::null_mut());
        assert!(ticket.capture_result(completed).is_err());
        fixture.configure_capture(&library, 0)?;
        assert_eq!(fixture.events()?, "GuUg",
            "failed upload after donor transfer must destroy the transferred executable");
        let snapshot = super::super::device::snapshots().into_iter().find(|row| row.device == -164_410).unwrap();
        assert_eq!(snapshot.pools.live_execs, 0, "failed upload must remove transferred cache entry");
        drop(donor);
        drop(receiver);
        Ok(())
    }

    #[test]
    fn failed_inspection_survives_source_completion_for_family_retention_policy() -> anyhow::Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_capture(&library, 11)?;
        let mut bank: GraphBank<u32, ()> = GraphBank::new();
        bank.attach_device_for_test(-164_406, 100, site())?;
        let mut ticket = bank.cache_ticket(&1, false, None).unwrap();
        // SAFETY: CPU fixture owns no CUDA work or operands.
        let source = unsafe { library.cuda_graph_capture_source(std::ptr::null_mut())? };
        assert_eq!(source.inspection_error.as_deref(), Some("injected CPU fixture failure"));
        fixture.configure_capture(&library, 0)?;
        let (raw, _, width, _, inspected) = ticket.complete_source(&library, source, std::ptr::null_mut())?;
        assert_eq!(width, 0);
        assert_eq!(inspected.as_deref(), Some("injected CPU fixture failure"));
        // SAFETY: fresh fixture executable has never launched.
        unsafe { library.cuda_graph_exec_destroy(raw)?; }
        Ok(())
    }

    #[test]
    fn failed_commit_measurement_retains_owner_and_charges_until_drained_teardown() -> anyhow::Result<()> {
        use std::{cell::Cell, rc::Rc};
        struct Exec(Rc<Cell<usize>>);
        impl Drop for Exec { fn drop(&mut self) { self.0.set(self.0.get() + 1); } }
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory_usage(&library, 4, 64 << 20, 0)?;
        let mut bank = GraphBank::new();
        bank.attach_device(&library, 4, 32 << 20, site())?;
        let ticket = bank.cache_ticket(&1, false, None).unwrap();
        let drops = Rc::new(Cell::new(0));
        fixture.configure_memory(&library, 4, 0)?;
        bank.cache_commit(1, Exec(drops.clone()), ticket, 7, 1, false);
        assert_eq!(drops.get(), 0, "raw first launch may still use the retained executable");
        assert!(bank.cached_launch(&1).is_some());
        assert!(bank.cache_needs_boundary(), "fallback credit awaits a recoverable physical sample");
        let snapshot = super::super::device::snapshots().into_iter().find(|row| row.device == 4).unwrap();
        assert_eq!(snapshot.charged, 10, "retained owner is conservatively charged");
        assert!(snapshot.hard_stopped);
        assert!(bank.cache_ticket(&2, false, None).is_none());
        bank.cache_clear_drained();
        assert_eq!(drops.get(), 1);
        Ok(())
    }

    #[test]
    fn device_eviction_destroys_only_after_successful_drain() {
        use std::{cell::Cell, rc::Rc};
        struct Exec(Rc<Cell<usize>>);
        impl Drop for Exec { fn drop(&mut self) { self.0.set(self.0.get() + 1); } }
        let drops = Rc::new(Cell::new(0));
        let mut bank = GraphBank::new();
        bank.attach_device_for_test(-301, 20, site()).unwrap();
        let Miss::Capture(id) = bank.cache_miss(&1, false, None) else { panic!() };
        bank.cache_insert(1, Exec(drops.clone()), id, false);
        bank.cache_measured(10);
        let cache = bank.device.as_ref().unwrap().cache.clone();
        cache.lock().unwrap().serial_boundary();
        cache.lock().unwrap().serial_boundary();
        assert_eq!(cache.lock().unwrap().mark_victim(false), Some(id));
        assert!(bank.cache_drain(|| anyhow::bail!("not drained"), || unreachable!()).is_err());
        assert_eq!(drops.get(), 0);
        bank.cache_drain(|| { assert_eq!(drops.get(), 0); Ok(()) }, || {
            assert_eq!(drops.get(), 1); Ok(ReleaseMeasurement { released: 0 })
        }).unwrap();
    }

    #[test]
    fn persistent_eviction_without_victims_preserves_pending_capture() {
        let mut bank = GraphBank::new();
        bank.attach_device_for_test(-319, 64 << 20, site()).unwrap();
        let ticket = bank.cache_ticket(&1, false, None).unwrap();
        bank.cache_commit(1, 42, ticket, 1, 1, false);
        let cache = bank.device.as_ref().unwrap().cache.clone();
        assert!(cache.lock().unwrap().needs_boundary());
        assert!(!cache.lock().unwrap().has_pending_victims());
        // SAFETY: integers own no captured allocations or queued native work.
        unsafe { bank.cache_evict_persistent(); }
        assert_eq!(bank.len(), 1);
        assert!(cache.lock().unwrap().needs_boundary());
        bank.cache_measured(10);
        // SAFETY: the same allocation-free fixture remains live.
        unsafe { bank.cache_evict_persistent(); }
        assert_eq!(bank.cached_launch(&1), Some(&42));
    }

    /// Per-launch host cost of lane stream accounting (`note_lane_launch`), the
    /// only work `decode_graph::launch` added for every family.
    #[test]
    #[ignore = "CPU launch accounting microbenchmark; run explicitly with --nocapture"]
    fn lane_launch_accounting_nanoseconds() -> anyhow::Result<()> {
        use super::super::device;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 9, 1 << 30)?;
        library.cuda_set_device(9)?;
        fixture.immediate_copies(&library)?;
        let mut bank: GraphBank<usize, usize> = GraphBank::new();
        bank.attach_device(&library, 9, 64 << 20, site())?;
        let tally = std::sync::Arc::clone(&bank.device.as_ref().unwrap().launches);
        let stream = 0x40usize as *mut std::ffi::c_void;
        let n = 10_000_000u32;
        let time = |label: &str| {
            let started = std::time::Instant::now();
            for _ in 0..n { device::note_lane_launch(std::hint::black_box(&tally), std::hint::black_box(stream)); }
            println!("{label}: {:.2} ns/launch", started.elapsed().as_nanos() as f64 / f64::from(n));
        };
        time("no cycle open (families without lane/event cycles)");
        let mut cycles = device::LaneCycles::register(&library, 0, 1, |visit| visit(9, "bank-test", false, &mut bank))?;
        unsafe { cycles.begin(|_| Ok(())) }?;
        time("lane cycle open, stream already recorded (V4.1 steady state)");
        cycles.complete()?;
        Ok(())
    }

    /// V4.1 lane cycles complete by events recorded on exactly the streams
    /// their banks launched on; launches route by bank lane, not "current" lane.
    #[test]
    fn lane_cycles_prove_completion_by_events_on_launched_streams() -> anyhow::Result<()> {
        use super::super::device;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 8, 1 << 30)?;
        library.cuda_set_device(8)?;
        fixture.immediate_copies(&library)?;
        let mut banks: [GraphBank<usize, usize>; 2] = [GraphBank::new(), GraphBank::new()];
        for bank in &mut banks { bank.attach_device(&library, 8, 64 << 20, site())?; }
        let [first, second] = &mut banks;
        let mut lane0 = device::LaneCycles::register(&library, 0, 2, |visit| visit(8, "bank-test", false, first))?;
        let mut lane1 = device::LaneCycles::register(&library, 1, 2, |visit| visit(8, "bank-test", false, second))?;
        let clocks = banks[0].device.as_ref().unwrap().clocks.clone();
        let completed = |lane: usize| clocks[lane].completed.load(std::sync::atomic::Ordering::Acquire);
        let index = |lane: usize| clocks[lane].index.load(std::sync::atomic::Ordering::Acquire);
        let (s0, s1) = (0x10usize as *mut std::ffi::c_void, 0x20usize as *mut std::ffi::c_void);
        let launches = |lane: usize| std::sync::Arc::clone(&banks[lane].device.as_ref().unwrap().launches);
        let (t0, t1) = (launches(0), launches(1));

        // Interleaved lanes on one thread: each launch lands in its own lane's scope.
        unsafe { lane0.begin(|_| Ok(())) }?;
        unsafe { lane1.begin(|_| Ok(())) }?;
        device::note_lane_launch(&t1, s1);
        device::note_lane_launch(&t0, s0);
        device::note_lane_launch(&t0, s0);
        let before = fixture.events()?.matches('R').count();
        lane0.complete()?;
        assert_eq!(fixture.events()?.matches('R').count(), before + 1, "lane 0 records one event: one stream");
        assert_eq!(completed(0), 0, "completion is credited only by a later poll, never at complete()");
        lane1.complete()?;
        assert_eq!(fixture.events()?.matches('R').count(), before + 2);
        // The next begin polls the (immediately complete) events and credits.
        unsafe { lane0.begin(|_| Ok(())) }?;
        assert_eq!(completed(0), index(0) - 1, "credit reaches exactly the proven cycle");
        assert_eq!(completed(1), 0, "lane 1 is credited only by its own events");
        lane0.complete()?;
        unsafe { lane1.begin(|_| Ok(())) }?;
        assert_eq!(completed(1), index(1) - 1);

        // Abandon records and credits nothing.
        device::note_lane_launch(&t1, s1);
        let before = fixture.events()?.matches('R').count();
        lane1.abandon();
        assert_eq!(fixture.events()?.matches('R').count(), before);
        unsafe { lane1.begin(|_| Ok(())) }?;
        assert!(completed(1) < index(1) - 1, "an abandoned cycle is never credited by events");
        lane1.complete()?;
        // Proofs live on the shared clocks: a new instance for the next lane
        // set credits the previous instance's last cycle.
        unsafe { lane1.begin(|_| Ok(())) }?;
        device::note_lane_launch(&t1, s1);
        lane1.complete()?;
        let proven = index(1);
        drop(lane1);
        let mut lane1 = device::LaneCycles::register(&library, 1, 2, |visit| visit(8, "bank-test", false, &mut banks[1]))?;
        unsafe { lane1.begin(|_| Ok(())) }?;
        assert_eq!(completed(1), proven, "the dropped instance's last proof is credited by its successor");
        lane1.complete()?;

        // A serial prefill scope proves its launches on lane 0's clocks.
        let prefill = device::PrefillScope::open(&library, |visit| visit(8, "bank-test", false, &mut banks[0]))?;
        device::note_lane_launch(&t0, s0);
        prefill.close()?;
        let proven = index(0);
        unsafe { lane0.begin(|_| Ok(())) }?;
        assert!(completed(0) >= proven, "prefill graphs are credited by their own events");
        lane0.complete()?;

        // A launch from another thread (a lane moved off its executor) is
        // counted on the shared clock but recorded in no scope here: the cycle
        // is refused, never credited.
        unsafe { lane0.begin(|_| Ok(())) }?;
        let t0_moved = std::sync::Arc::clone(&t0);
        std::thread::spawn(move || device::note_lane_launch(&t0_moved, 0x30usize as *mut std::ffi::c_void)).join().unwrap();
        let refused = lane0.complete();
        assert!(refused.is_err(), "launches with no recorded stream must refuse credit: {refused:?}");
        drop((lane0, lane1));
        Ok(())
    }

    #[test]
    fn cycle_handle_hit_only_round_never_visits_or_locks_banks_and_survives_reuse() -> anyhow::Result<()> {
        use super::super::device;
        let mut bank = GraphBank::<usize, usize>::new();
        bank.attach_device_for_test(-395, 64 << 20, site())?;
        let mut cycles = device::LaneCycles::register_policy(0, 1,
            |visit| visit(-395, "bank-test", false, &mut bank))?;
        let cache = bank.device.as_ref().unwrap().cache.clone();
        // Keeping the controller locked makes a mutex on the boundary deadlock;
        // the visitor must not run and must not allocate/rebuild an inventory.
        let guard = cache.lock().unwrap();
        for _ in 0..4 {
            // SAFETY: no queued work, fixture contains no captured allocations.
            unsafe { cycles.begin(|_| panic!("hit-only cycle visited banks")) }?;
            cycles.complete()?;
        }
        drop(guard);
        for round in 0..3 {
            let ticket = bank.cache_ticket(&round, false, None).unwrap();
            bank.cache_commit(round, round, ticket, 10, 1, false);
            bank.cache_measured(if round == 0 { 10 } else { 0 });
            bank.cache_clear_drained();
            // SAFETY: explicit drained reuse of the same registered bank.
            unsafe { cycles.begin(|_| panic!("reused bank lost its lane handle")) }?;
            cycles.complete()?;
        }
        assert_eq!(device::snapshots().into_iter().find(|row| row.device == -395).unwrap().charged, 10);
        Ok(())
    }

    #[test]
    fn cycle_k1_pending_owner_retires_at_its_serial_boundary() -> anyhow::Result<()> {
        use super::super::device;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        // The DSO memory table is per-library inode; the Rust graph registry
        // is process-global. Ordinal 5 is unused by other graph-cache fixtures.
        fixture.configure_memory_usage(&library, 5, 128 << 20, 0)?;
        let mut bank = GraphBank::<usize, usize>::new();
        bank.attach_device(&library, 5, 64 << 20, site())?;
        let ticket = bank.cache_ticket(&1, false, None).unwrap();
        bank.cache_commit(1, 1, ticket, 10, 1, false);
        bank.cache_measured(10);
        let cache = bank.device.as_ref().unwrap().cache.clone();
        cache.lock().unwrap().serial_boundary();
        cache.lock().unwrap().serial_boundary();
        cache.lock().unwrap().mark_victim(false).unwrap();
        // SAFETY: fixture integers own no captured allocations or native work.
        unsafe { device::observe_completed(&library,
            |visit| visit(5, "bank-test", false, &mut bank)) }?;
        assert_eq!(bank.len(), 0, "the serial boundary must not strand pending owners");
        assert!(!cache.lock().unwrap().has_pending_victims());
        Ok(())
    }

    #[test]
    fn cycle_owner_only_destroys_at_next_start_and_peer_retains_credit() -> anyhow::Result<()> {
        use super::super::{CacheAttached, device};
        use std::{cell::Cell, rc::Rc};
        struct Exec(Rc<Cell<usize>>);
        impl Drop for Exec { fn drop(&mut self) { self.0.set(self.0.get() + 1); } }
        let drops = [Rc::new(Cell::new(0)), Rc::new(Cell::new(0))];
        let mut banks = [GraphBank::new(), GraphBank::new()];
        for lane in 0..2 {
            banks[lane].attach_device_for_test(-394, 64 << 20, site())?;
            banks[lane].cache_lane_owner(lane);
            let ticket = banks[lane].cache_ticket(&1, false, None).unwrap();
            banks[lane].cache_commit(1, Exec(drops[lane].clone()), ticket, 10, 1, false);
            banks[lane].cache_measured(10);
        }
        let cache = banks[0].device.as_ref().unwrap().cache.clone();
        // Age both idle owners past K before starting the retirement test.
        cache.lock().unwrap().serial_boundary();
        cache.lock().unwrap().serial_boundary();
        // SAFETY: fixture owners contain counters, not captured allocations.
        for lane in 0..2 { unsafe { device::lane_cycle(lane, true,
            |visit| visit(-394, "bank-test", false, &mut banks[lane])) }?; }
        let victim = cache.lock().unwrap().mark_victim(false).unwrap();
        let owner = banks.iter().position(|bank| bank.entries.values()
            .any(|entry| entry.cached.is_some_and(|(id, _)| id == victim))).unwrap();
        let peer = 1 - owner;
        // SAFETY: completed peer, allocation-free fixture.
        unsafe {
            device::lane_cycle(peer, false, |visit| visit(-394, "bank-test", false, &mut banks[peer]))?;
            device::lane_cycle(peer, true, |visit| visit(-394, "bank-test", false, &mut banks[peer]))?;
        }
        assert_eq!(drops[owner].get(), 0, "a peer cycle must not touch the owner's bank");
        // Even a mistaken all-bank visitor cannot destroy an in-flight owner.
        unsafe { banks[owner].evict_persistent(); }
        assert_eq!(drops[owner].get(), 0);
        unsafe {
            device::lane_cycle(owner, false, |visit| visit(-394, "bank-test", false, &mut banks[owner]))?;
            device::lane_cycle(owner, true, |visit| visit(-394, "bank-test", false, &mut banks[owner]))?;
        }
        assert_eq!(drops[owner].get(), 1);
        assert_eq!(drops[peer].get(), 0);
        assert_eq!(device::snapshots().into_iter().find(|row| row.device == -394).unwrap().charged, 20);
        for lane in 0..2 {
            unsafe { device::lane_cycle(lane, false, |visit| visit(-394, "bank-test", false, &mut banks[lane]))?; }
        }
        Ok(())
    }

    #[test]
    fn persistent_victims_release_capacity_without_a_drain_or_idle_lane() {
        use std::{cell::Cell, rc::Rc};
        struct Exec(Rc<Cell<usize>>);
        impl Drop for Exec { fn drop(&mut self) { self.0.set(self.0.get() + 1); } }
        let drops = Rc::new(Cell::new(0));
        let mut bank = GraphBank::new();
        bank.attach_device_for_test(-318, 64 << 20, site()).unwrap();
        let ticket = bank.cache_ticket(&1, false, None).unwrap();
        bank.cache_commit(1, Exec(drops.clone()), ticket, 1, 1, false);
        bank.cache_measured(10);
        for key in 2..20 {
            let cache = bank.device.as_ref().unwrap().cache.clone();
            cache.lock().unwrap().serial_boundary();
            cache.lock().unwrap().serial_boundary();
            assert!(cache.lock().unwrap().mark_victim(false).is_some());
            // SAFETY: fixture executables own no captured buffers or native work.
            unsafe { bank.cache_evict_persistent(); }
            assert_eq!(drops.get(), key - 1);
            let ticket = bank.cache_ticket(&key, false, None).expect("victim capacity reusable without idle");
            bank.cache_commit(key, Exec(drops.clone()), ticket, 1, 1, false);
            bank.cache_measured(0);
            assert_eq!(bank.len(), 1, "rotating identities must not accumulate resident execs");
        }
        assert_eq!(super::super::device::snapshots().into_iter().find(|row| row.device == -318).unwrap().charged, 10);
    }

    #[test]
    fn hit_lookup_does_not_acquire_the_device_mutex() {
        let mut bank = GraphBank::new();
        bank.attach_device_for_test(-39020, 1 << 20, site()).unwrap();
        let ticket = bank.cache_ticket(&7, false, None).unwrap();
        bank.cache_commit(7, 7, ticket, 8, 1, false);
        let shared = bank.device.as_ref().unwrap().cache.clone();
        let guard = shared.lock().unwrap();
        assert_eq!(bank.get(&7), Some(&7));
        assert!(bank.contains(&7));
        assert_eq!(bank.cached_launch(&7), Some(&7));
        drop(guard);
    }

    #[test]
    fn unflushed_hit_protects_a_graph_from_cold_donation() {
        let mut bank = GraphBank::new();
        bank.attach_device_for_test(-39021, 1 << 20, site()).unwrap();
        let ticket = bank.cache_ticket(&7, false, None).unwrap();
        let id = ticket.id;
        bank.cache_commit(7, 7, ticket, 8, 1, false);
        let shared = bank.device.as_ref().unwrap().cache.clone();
        {
            let mut cache = shared.lock().unwrap();
            cache.register_native(id, 123, vec![3, 1]);
            cache.advance_for_update_fixture(0, 5);
            cache.set_soft_limit_for_fixture(0);
        }
        assert_eq!(bank.cached_launch(&7), Some(&7));
        // No cycle switch or counter fold occurred; the published use stamp is
        // already enough to reject retirement under pressure.
        assert!(shared.lock().unwrap().mark_victim(false).is_none());
    }

    #[test]
    fn cached_graph_hits_follow_the_current_cycle_including_pinned_fast_path() {
        let mut bank = GraphBank::new();
        bank.attach_device_for_test(-303, 100, site()).unwrap();
        for (key, pinned) in [(1, true), (2, false)] {
            let Miss::Capture(id) = bank.cache_miss(&key, pinned, None) else { panic!() };
            bank.cache_insert(key, key, id, pinned);
            bank.cache_measured(10);
        }
        bank.cache_cycle(Cycle::Verify);
        assert_eq!(bank.cached_launch(&1), Some(&1));
        assert_eq!(bank.cached_launch(&2), Some(&2));
        bank.cache_cycle(Cycle::Decode);
        let cache = bank.device.as_ref().unwrap().cache.clone();
        assert_eq!(cache.lock().unwrap().cycle_hits(Cycle::Verify), 2);
        assert_eq!(cache.lock().unwrap().cycle_hits(Cycle::Decode), 0);
        bank.cached_launch(&1);
        bank.cache_tick();
        let rows = super::super::device::snapshots();
        let snapshot = rows.iter().find(|row| row.device == -303).unwrap();
        let json = serde_json::to_value(snapshot).unwrap();
        let pinned = json["top_hits"].as_array().unwrap().iter().find(|row| row["pinned"] == true).unwrap();
        assert_eq!(pinned["hits"], 2);
        assert_eq!(pinned["cycles"]["verify"], 1);
        assert_eq!(pinned["cycles"]["decode"], 2); // Initial capture miss plus replay.
        assert!(pinned["last_hit_ms"].is_u64());
        assert_eq!(pinned["hit_histogram"]["counts"].as_array().unwrap().iter().map(|n| n.as_u64().unwrap()).sum::<u64>(), 2);
    }

    #[test]
    fn miss_keys_use_typed_equality_and_do_not_reformat_repeated_misses() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static FORMATS: AtomicUsize = AtomicUsize::new(0);
        #[derive(Clone, PartialEq, Eq)]
        struct Key(u32);
        impl std::hash::Hash for Key {
            fn hash<H: std::hash::Hasher>(&self, state: &mut H) { 0u32.hash(state); }
        }
        impl std::fmt::Debug for Key {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                FORMATS.fetch_add(1, Ordering::Relaxed);
                f.write_str("identical display")
            }
        }
        let mut bank: GraphBank<Key, u32> = GraphBank::new();
        bank.attach_device_for_test(-304, 100, Site { preference: Preference::Eager, ..site() }).unwrap();
        assert!(matches!(bank.cache_miss(&Key(1), false, None), Miss::Eager));
        assert!(matches!(bank.cache_miss(&Key(2), false, None), Miss::Eager));
        let first = bank.cache_keys[&Key(1)].clone();
        let second = bank.cache_keys[&Key(2)].clone();
        assert_ne!(first, second, "hash collisions and identical Debug text must not alias");
        assert!(matches!(bank.cache_miss(&Key(1), false, None), Miss::Eager));
        assert_eq!(first, bank.cache_keys[&Key(1)]);
        bank.cache_tick();
        assert_eq!(bank.cache_keys.len(), 2, "retained ghosts keep exact typed identities");
        assert_eq!(FORMATS.load(Ordering::Relaxed), 2);
        assert_eq!(bank.cache_keys.len(), 2);
        bank.cache_clear_drained();
        assert!(bank.cache_keys.is_empty());
    }

    #[test]
    fn allocation_failure_backoff_keeps_exact_keys_and_uses_typed_native_status() {
        #[derive(Clone, PartialEq, Eq, Hash)]
        struct Key(u32);
        impl std::fmt::Debug for Key {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("same display") }
        }
        let mut bank: GraphBank<Key, u32> = GraphBank::new();
        bank.attach_device_for_test(-320, 1000, Site { spans_devices: true, ..site() }).unwrap();
        let oom = anyhow::Error::new(cuteafd_ffi::NativeStatusError {
            context: "end capture".into(), status: cuteafd_ffi::CUTEAFD_STATUS_ALLOCATION_FAILED,
            detail: "opaque diagnostic".into(),
        }).context("peer graph capture");
        let Miss::Capture(id) = bank.cache_miss(&Key(1), false, None) else { panic!() };
        assert!(bank.cache_capture_failed(id, &oom));
        bank.cache_measured(10);
        bank.cache_tick();
        assert_eq!(bank.cache_keys.len(), 1, "OOM ghosts retain the typed identity across boundaries");
        for _ in 0..256 {
            assert!(matches!(bank.cache_miss(&Key(1), false, None), Miss::Eager));
        }
        let Miss::Capture(other) = bank.cache_miss(&Key(2), false, None) else { panic!() };
        assert_ne!(other, id, "identical display text must not share backoff");
        bank.cache_cancel(other);
        let Miss::Capture(retry) = bank.cache_miss(&Key(1), false, None) else { panic!() };
        assert_eq!(retry, id);
        assert!(!bank.cache_capture_failed(retry, &oom), "only one warning per retained key");
        bank.cache_measured(0);
        bank.cache_clear_drained();
        // Neither a different native status nor matching text is an allocation failure.
        for error in [anyhow::Error::new(cuteafd_ffi::NativeStatusError {
            context: "end capture".into(), status: cuteafd_ffi::CUTEAFD_STATUS_CUDA_UNAVAILABLE,
            detail: "cudaGraphInstantiate out of memory".into(),
        }), anyhow::anyhow!("cudaGraphInstantiate out of memory")] {
            let Miss::Capture(id) = bank.cache_miss(&Key(1), false, None) else { panic!() };
            assert!(bank.cache_capture_failed(id, &error));
            bank.cache_measured(0);
            bank.cache_tick();
            assert!(bank.cache_keys.is_empty(), "non-OOM cancellation does not retain a cooldown ghost");
        }
    }

    #[test]
    fn raii_allocation_failure_retains_ghost_but_other_errors_cancel() {
        let mut bank: GraphBank<u32, u32> = GraphBank::new();
        bank.attach_device_for_test(-321, 1000, Site { spans_devices: true, ..site() }).unwrap();
        let oom = anyhow::Error::new(cuteafd_ffi::NativeStatusError {
            context: "end capture".into(), status: cuteafd_ffi::CUTEAFD_STATUS_ALLOCATION_FAILED,
            detail: "opaque diagnostic".into(),
        }).context("peer graph capture");
        let ticket = bank.cache_ticket(&1, false, None).unwrap();
        assert!(bank.cache_ticket_failed(ticket, &oom));
        bank.cache_tick();
        assert_eq!(bank.cache_keys.len(), 1);
        for _ in 0..256 { assert!(bank.cache_ticket(&1, false, None).is_none()); }
        let ticket = bank.cache_ticket(&1, false, None).expect("cooldown expires");
        assert!(!bank.cache_ticket_failed(ticket, &oom), "retained key warns once");
        let ticket = bank.cache_ticket(&2, false, None).unwrap();
        assert!(bank.cache_ticket_failed(ticket, &anyhow::anyhow!("ordinary capture failure")));
        bank.cache_tick();
        assert!(!bank.cache_keys.contains_key(&2));
        assert!(bank.cache_ticket(&2, false, None).is_some(), "non-OOM has no cooldown");
    }

    /// #1878: once serving, a site spanning both GPUs never captures (its first
    /// instantiation would wait on the other GPU's spinning peer wait); the miss
    /// runs eagerly and stays a remembered key. Single-GPU sites still capture,
    /// and before readiness (startup prewarm) spanning sites capture as before.
    #[test]
    fn serving_never_captures_a_cross_device_graph() {
        use super::super::device::seal_cross_device_capture_on_this_thread as seal;
        seal(false);
        let mut prewarm: GraphBank<u32, u32> = GraphBank::new();
        prewarm.attach_device_for_test(-401, 1000, Site { spans_devices: true, ..site() }).unwrap();
        let ticket = prewarm.cache_ticket(&1, false, None).expect("startup prewarm captures cross-device graphs");
        drop(prewarm.cache_ticket_failed(ticket, &anyhow::anyhow!("fixture")));
        seal(true);
        let mut spanning: GraphBank<u32, u32> = GraphBank::new();
        spanning.attach_device_for_test(-402, 1000, Site { spans_devices: true, ..site() }).unwrap();
        for _ in 0..8 {
            assert!(spanning.cache_ticket(&7, true, None).is_none(), "serving must not capture across devices");
            spanning.cache_measured(0);
            spanning.cache_tick();
        }
        let traced = super::super::device::snapshots().into_iter().find(|row| row.device == -402).unwrap();
        assert_eq!(traced.charged, 0, "an eager cross-device miss reserves nothing");
        let mut local: GraphBank<u32, u32> = GraphBank::new();
        local.attach_device_for_test(-403, 1000, site()).unwrap();
        assert!(local.cache_ticket(&7, false, None).is_some(), "single-GPU sites still capture while serving");
        seal(false);
    }

    #[test]
    fn small_capture_remains_eager_across_boundaries_and_ghost_pressure() {
        for nodes in 0..=2 {
            let mut bank: GraphBank<u32, u32> = GraphBank::new();
            bank.attach_device_for_test(-330 - nodes as i32, 1000,
                Site { spans_devices: true, ..site() }).unwrap();
            let mut ticket = bank.cache_ticket(&1, true, None).unwrap();
            let small = anyhow::Error::new(cuteafd_ffi::SmallGraphCapture { nodes });
            assert!(ticket.capture_result::<()>(Err(small)).is_err());
            drop(ticket);
            bank.cache_measured(10);
            bank.cache_tick();
            let charged = super::super::device::snapshots().into_iter().find(|row| row.device == -330 - nodes as i32).unwrap().charged;
            for key in 2..100 {
                let ticket = bank.cache_ticket(&key, false, None);
                drop(ticket);
                bank.cache_measured(0);
                bank.cache_tick();
                assert!(bank.cache_ticket(&1, true, None).is_none());
            }
            assert_eq!(bank.small_nodes_for_test(&1), Some(nodes as u64));
            assert_eq!(bank.small_nodes_for_test(&2), None);
            assert_eq!(bank.cache_keys.len(), 1);
            assert_eq!(super::super::device::snapshots().into_iter().find(|row| row.device == -330 - nodes as i32).unwrap().charged, charged);
        }
    }

    #[test]
    fn successful_begin_then_oom_end_reports_ticket_once() {
        let mut bank: GraphBank<u32, u32> = GraphBank::new();
        bank.attach_device_for_test(-322, 1000, Site { spans_devices: true, ..site() }).unwrap();
        let mut ticket = bank.cache_ticket(&1, false, None).unwrap();
        ticket.capture_result(Ok(())).unwrap();
        assert!(!ticket.committed, "successful begin does not settle admission");
        let oom = anyhow::Error::new(cuteafd_ffi::NativeStatusError {
            context: "end capture".into(), status: cuteafd_ffi::CUTEAFD_STATUS_ALLOCATION_FAILED,
            detail: "opaque diagnostic".into(),
        });
        assert!(ticket.capture_result::<()>(Err(oom)).is_err());
        assert_eq!(bank.small_nodes_for_test(&1), None);
        assert!(ticket.committed, "failed end settles before Drop");
        assert!(bank.cache_ticket(&1, false, None).is_none());
        // A second report must neither cancel the ghost nor reset its timer.
        assert!(ticket.capture_result::<()>(Err(anyhow::anyhow!("later cleanup error"))).is_err());
        assert!(!bank.cache_ticket_failed(ticket, &anyhow::anyhow!("duplicate report")));
        bank.cache_tick();
        for _ in 1..256 { assert!(bank.cache_ticket(&1, false, None).is_none()); }
        assert!(bank.cache_ticket(&1, false, None).is_some());
        let mut ticket = bank.cache_ticket(&2, false, None).unwrap();
        assert!(ticket.capture_result::<()>(Err(anyhow::anyhow!("not OOM"))).is_err());
        drop(ticket);
        bank.cache_tick();
        assert!(!bank.cache_keys.contains_key(&2));
    }

    #[test]
    fn transient_interned_keys_are_pruned_at_boundary() {
        let mut bank: GraphBank<u32, u32> = GraphBank::new();
        bank.attach_device_for_test(-305, 0, site()).unwrap();
        assert!(matches!(bank.cache_miss(&1, false, None), Miss::Eager));
        assert_eq!(bank.cache_keys.len(), 1);
        bank.cache_tick();
        assert!(bank.cache_keys.is_empty());
    }

    #[test]
    fn launch_time_segments_launched_matches_full_scan_oracle_over_n_cycles() -> anyhow::Result<()> {
        use super::super::GraphOwner;
        use std::collections::BTreeMap;

        // Test-only oracle implementing the old per-exec native counter + full-scan bank_cycle algorithm.
        struct RefExec {
            bank: usize,
            site: &'static str,
            launch_cycle: Cycle,
            counted: u64,
        }
        #[derive(Default)]
        struct FullScanOracle {
            native_launches: HashMap<usize, u64>,
            live: HashMap<usize, RefExec>,
            cycles: HashMap<Cycle, u64>,
            sites: BTreeMap<&'static str, HashMap<Cycle, u64>>,
        }
        impl FullScanOracle {
            fn register(&mut self, bank: usize, site: &'static str, cycle: Cycle, exec: usize) {
                self.native_launches.insert(exec, 0);
                self.live.insert(exec, RefExec { bank, site, launch_cycle: cycle, counted: 0 });
            }
            fn launched(&mut self, exec: usize) {
                *self.native_launches.entry(exec).or_default() += 1;
            }
            fn sample(&self, exec: usize) -> u64 {
                self.native_launches.get(&exec).copied().unwrap_or(0)
            }
            fn flip(&mut self, bank: usize, next: Cycle) {
                for (&exec, entry) in &mut self.live {
                    if entry.bank != bank || entry.launch_cycle == next { continue }
                    let total = self.native_launches.get(&exec).copied().unwrap_or(0);
                    let delta = total.saturating_sub(entry.counted);
                    if delta > 0 {
                        *self.cycles.entry(entry.launch_cycle).or_default() += delta;
                        *self.sites.entry(entry.site).or_default().entry(entry.launch_cycle).or_default() += delta;
                        entry.counted = total;
                    }
                    entry.launch_cycle = next;
                }
            }
            fn retire(&mut self, exec: usize) {
                if let Some(entry) = self.live.remove(&exec) {
                    let delta = self.sample(exec).saturating_sub(entry.counted);
                    if delta > 0 {
                        *self.cycles.entry(entry.launch_cycle).or_default() += delta;
                        *self.sites.entry(entry.site).or_default().entry(entry.launch_cycle).or_default() += delta;
                    }
                }
            }
            fn snapshot(&self) -> (HashMap<Cycle, u64>, BTreeMap<&'static str, HashMap<Cycle, u64>>) {
                let mut cycles = self.cycles.clone();
                let mut sites = self.sites.clone();
                for (&exec, entry) in &self.live {
                    let delta = self.sample(exec).saturating_sub(entry.counted);
                    if delta > 0 {
                        *cycles.entry(entry.launch_cycle).or_default() += delta;
                        *sites.entry(entry.site).or_default().entry(entry.launch_cycle).or_default() += delta;
                    }
                }
                (cycles, sites)
            }
        }

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.quiet_events(&library, true)?;
        fixture.configure_memory_usage(&library, 0, 256 << 20, 0)?;
        let device = -164_501;

        let mut bank_a: GraphBank<u32, GraphOwner<'_, ()>> = GraphBank::new();
        let mut bank_b: GraphBank<u32, GraphOwner<'_, ()>> = GraphBank::new();
        bank_a.attach_device_for_test(device, 1 << 30, Site { name: "site-a", ..site() })?;
        bank_b.attach_device_for_test(device, 1 << 30, Site { name: "site-b", ..site() })?;
        let mut oracle = FullScanOracle::default();

        let assert_parity = |oracle: &FullScanOracle, label: &str| {
            let (ref_cycles, ref_sites) = oracle.snapshot();
            let snap = super::super::device::snapshots().into_iter()
                .find(|row| row.device == device).expect("device snapshot");
            for cycle in [Cycle::Decode, Cycle::Verify, Cycle::Prefill, Cycle::Wave, Cycle::Other] {
                let got = snap.cycles.get(&cycle).map_or(0, |c| c.segments_launched);
                let want = ref_cycles.get(&cycle).copied().unwrap_or(0);
                assert_eq!(got, want, "{label}: cycle {cycle:?} segments_launched mismatch");
                for site_name in ["site-a", "site-b"] {
                    let got_site = snap.update_sites.get(site_name)
                        .and_then(|m| m.get(&cycle)).map_or(0, |c| c.segments_launched);
                    let want_site = ref_sites.get(site_name)
                        .and_then(|m| m.get(&cycle)).copied().unwrap_or(0);
                    assert_eq!(got_site, want_site, "{label}: site {site_name} cycle {cycle:?} mismatch");
                }
            }
        };

        fn capture_and_launch<'a>(
            library: &'a cuteafd_ffi::NativeLibrary,
            bank: &mut GraphBank<u32, GraphOwner<'a, ()>>,
            bank_idx: usize,
            site_name: &'static str,
            cycle: Cycle,
            key: u32,
            launches: usize,
            oracle: &mut FullScanOracle,
        ) -> anyhow::Result<usize> {
            let mut ticket = bank.cache_ticket(&key, false, None).expect("ticket");
            // SAFETY: CPU fixture records no device work.
            let source = unsafe { library.cuda_graph_capture_source(std::ptr::null_mut())? };
            let (raw, nodes, width, spans, _) = ticket.complete_source(library, source, std::ptr::null_mut())?;
            // SAFETY: fixture graph owns no device allocations.
            let owner = unsafe { GraphOwner::new(library, 0, raw, ())? };
            bank.cache_commit(key, owner, ticket, nodes as u64, width, spans);
            bank.cache_measured(10);
            oracle.register(bank_idx, site_name, cycle, raw as usize);
            for _ in 0..launches {
                // SAFETY: fixture submits no device work.
                unsafe { super::super::launch(library, raw, std::ptr::null_mut(), bank.launch_tally())?; }
                oracle.launched(raw as usize);
            }
            Ok(raw as usize)
        }

        // Populate both banks with initial captures and immediate first-launch counts.
        let mut cycle_a = Cycle::Decode;
        let mut cycle_b = Cycle::Decode;
        for key in 0..12u32 {
            capture_and_launch(&library, &mut bank_a, 0, "site-a", cycle_a, key, usize::from(key % 3 != 0), &mut oracle)?;
        }
        for key in 0..6u32 {
            capture_and_launch(&library, &mut bank_b, 1, "site-b", cycle_b, key, 1, &mut oracle)?;
        }
        // Unflushed mid-cycle snapshot must already match the oracle.
        assert_parity(&oracle, "after initial captures (unflushed)");

        // Run 40 cycles mixing flips, replays, mid-cycle ticks, idle cycles, new captures, and retirements.
        let schedule = [Cycle::Verify, Cycle::Decode, Cycle::Verify, Cycle::Prefill, Cycle::Decode, Cycle::Other];
        let mut next_key = 100u32;
        for step in 0..40usize {
            let next_a = schedule[step % schedule.len()];
            bank_a.cache_cycle(next_a);
            oracle.flip(0, next_a);
            cycle_a = next_a;

            // Leave every 5th cycle idle on bank_a to exercise zero-launch flips.
            if step % 5 != 0 {
                let replays = 1 + (step % 4);
                for k in 0..replays {
                    let key = ((step * 3 + k) % 12) as u32;
                    if let Some(raw) = bank_a.cached_launch(&key).map(|owner| owner.raw) {
                        for _ in 0..(1 + (k % 2)) {
                            // SAFETY: fixture submits no device work.
                            unsafe { super::super::launch(&library, raw, std::ptr::null_mut(), bank_a.launch_tally())?; }
                            oracle.launched(raw as usize);
                        }
                    }
                }
            }
            // Check unflushed snapshot BEFORE cache_tick to prove launch_counts folds pending tallies.
            assert_parity(&oracle, &format!("step {step} before tick"));

            // Flush via cache_tick mid-cycle on odd steps.
            if step % 2 == 1 {
                bank_a.cache_tick();
            }

            // Flip bank_b on a different cadence to prove bank isolation.
            if step % 3 == 0 {
                let next_b = if cycle_b == Cycle::Decode { Cycle::Verify } else { Cycle::Decode };
                bank_b.cache_cycle(next_b);
                oracle.flip(1, next_b);
                cycle_b = next_b;
                let key = (step % 6) as u32;
                if let Some(raw) = bank_b.cached_launch(&key).map(|owner| owner.raw) {
                    // SAFETY: fixture submits no device work.
                    unsafe {
                        if super::super::census::dispatch(&library, std::ptr::null_mut(), c"layer_row", 1,
                            Some(raw), || Ok(()))? {
                            bank_b.record_launch();
                            oracle.launched(raw as usize);
                        }
                    }
                }
            }

            // Capture a new graph and launch it immediately, then retire an older one later.
            if step % 7 == 2 {
                let key = next_key;
                next_key += 1;
                let exec = capture_and_launch(&library, &mut bank_a, 0, "site-a", cycle_a, key, 2, &mut oracle)?;
                if step > 10 {
                    bank_a.cache_remove_drained(|&k| k == key);
                    oracle.retire(exec);
                }
            }

            assert_parity(&oracle, &format!("step {step}"));
        }

        // Exercise a donor transfer on bank_a followed by launch and cycle flip.
        let cache = bank_a.device.as_ref().unwrap().cache.clone();
        let live_before: HashMap<u32, usize> = bank_a.keys().into_iter()
            .filter_map(|k| bank_a.get(&k).map(|o| (k, o.raw as usize))).collect();
        cache.lock().unwrap().advance_for_update_fixture(0, 5);
        let charged = super::super::device::snapshots().into_iter()
            .find(|row| row.device == device).unwrap().charged;
        cache.lock().unwrap().set_soft_limit_for_fixture(charged);
        let donor_key = next_key + 50;
        let mut ticket = bank_a.cache_ticket(&donor_key, false, None).expect("soft update ticket");
        // SAFETY: CPU fixture records no device work.
        let source = unsafe { library.cuda_graph_capture_source(std::ptr::null_mut())? };
        let (new_raw, nodes, width, spans, _) = ticket.complete_source(&library, source, std::ptr::null_mut())?;
        for (&k, &old_exec) in &live_before {
            if bank_a.get(&k).is_none() {
                oracle.retire(old_exec);
            }
        }
        // SAFETY: fixture graph owns no device allocations.
        let owner = unsafe { GraphOwner::new(&library, 0, new_raw, ())? };
        bank_a.cache_commit(donor_key, owner, ticket, nodes as u64, width, spans);
        oracle.register(0, "site-a", cycle_a, new_raw as usize);
        // SAFETY: fixture submits no device work.
        unsafe { super::super::launch(&library, new_raw, std::ptr::null_mut(), bank_a.launch_tally())?; }
        oracle.launched(new_raw as usize);
        assert_parity(&oracle, "after donor transfer before flip");
        let final_cycle = if cycle_a == Cycle::Decode { Cycle::Verify } else { Cycle::Decode };
        bank_a.cache_cycle(final_cycle);
        oracle.flip(0, final_cycle);
        assert_parity(&oracle, "after donor transfer and flip");

        // Exercise clear_drained + reuse to verify bank_launches reattaches cleanly.
        for (_, exec) in live_before { oracle.retire(exec); }
        oracle.retire(new_raw as usize);
        bank_a.cache_clear_drained();
        capture_and_launch(&library, &mut bank_a, 0, "site-a", final_cycle, 999, 3, &mut oracle)?;
        assert_parity(&oracle, "after clear_drained and reuse");

        drop(bank_a);
        drop(bank_b);
        Ok(())
    }

    #[test]
    #[ignore = "CPU microbenchmark; run explicitly with --nocapture"]
    fn cache_replay_nanoseconds() {
        use std::{hint::black_box, time::Instant};
        let mut bank = GraphBank::new();
        bank.attach_device_for_test(-302, 1 << 20, site()).unwrap();
        for key in [1, 2] {
            let Miss::Capture(id) = bank.cache_miss(&key, key == 1, None) else { panic!() };
            bank.cache_insert(key, key, id, key == 1); bank.cache_measured(10);
        }
        let iterations = 1_000_000;
        let started = Instant::now();
        for _ in 0..iterations { black_box(bank.get(black_box(&1))); }
        println!("plain: {:.1} ns/replay", started.elapsed().as_nanos() as f64 / iterations as f64);
        for (label, key) in [("pinned", 1), ("arc", 2), ("miss", 3)] {
            let started = Instant::now();
            for _ in 0..iterations {
                if key == 3 { black_box(bank.cache_miss(&key, false, Some(super::super::device::Estimate { bytes: u64::MAX, nodes: None, node_rate: 1, graph_rate: 0, parallel_width: 1 }))); }
                else { black_box(bank.cached_launch(black_box(&key))); }
            }
            println!("{label}: {:.1} ns/replay", started.elapsed().as_nanos() as f64 / iterations as f64);
        }
    }

    #[test]
    fn capture_failed_detects_native_status_oom_wrapped_in_dense_trellis_program_error() {
        let mut bank = GraphBank::<u64, u64>::new();
        bank.attach_device_for_test(-3887, 1 << 20, site()).unwrap();
        let Miss::Capture(id) = bank.cache_miss(&1, false, None) else {
            panic!("expected capture miss");
        };
        let cache = bank.device.as_ref().expect("attached device binding").cache.clone();
        // Raw CUDA status 2 (cudaErrorMemoryAllocation) maps through `cuda_status_to_result`
        // to `CUTEAFD_STATUS_ALLOCATION_FAILED`.
        let oom = cuteafd_ffi::cuda_status_to_result("v41_q_a_k5 launch", 2).unwrap_err();
        let wrapped = anyhow::Error::new(cuteafd_ffi::dense_trellis::DenseTrellisError::Program(oom))
            .context("capturing V4.1 trellis attention query");
        assert!(capture_failed(&cache, id, &wrapped), "first OOM must report warning");
        bank.cache_measured(0);
        // OOM backoff turns the immediate retry into Miss::Eager (whereas cancel_capture would retry Miss::Capture).
        assert!(
            matches!(bank.cache_miss(&1, false, None), Miss::Eager),
            "capture_failed must classify wrapped CUDA status 2 OOM via error chain into OOM cooldown"
        );
        // Contrast: raw CUDA statuses 4 and 9 (which collide numerically with CuteafdStatus
        // ALLOCATION_FAILED and CAPTURE_REQUIRES_PREPARE) map to INTERNAL_ERROR via
        // `cuda_status_to_result` and must cancel capture without entering OOM cooldown.
        for (key, raw_cuda) in [(2u64, 4), (3u64, 9)] {
            let Miss::Capture(cid) = bank.cache_miss(&key, false, None) else {
                panic!("expected capture miss for key {key}");
            };
            let non_oom = anyhow::Error::new(cuteafd_ffi::dense_trellis::DenseTrellisError::Program(
                cuteafd_ffi::cuda_status_to_result("v41_q_a_k5 launch", raw_cuda).unwrap_err(),
            ))
            .context("capturing V4.1 trellis attention query");
            assert!(capture_failed(&cache, cid, &non_oom));
            assert!(
                matches!(bank.cache_miss(&key, false, None), Miss::Capture(_)),
                "raw CUDA status {raw_cuda} must not misclassify as OOM cooldown"
            );
        }
    }
}

impl<K: Hash + Eq + Clone + std::fmt::Debug, E> super::CacheAttached for GraphBank<K, E> {
    fn attach(&mut self, library: &cuteafd_ffi::NativeLibrary, device: i32, reserve: u64, site: super::device::Site) -> anyhow::Result<()> {
        self.attach_device(library, device, reserve, site)
    }
    fn cycle(&mut self, cycle: super::device::Cycle) { self.cache_cycle(cycle); }
    fn needs_boundary(&self) -> bool { self.cache_needs_boundary() }
    fn measured(&mut self, bytes: u64) { self.cache_measured(bytes); }
    fn tick(&mut self) { self.cache_tick(); }
    fn lane_owner(&mut self, lane: usize) { self.cache_lane_owner(lane); }
    unsafe fn evict_persistent(&mut self) {
        // SAFETY: forwarded persistent-storage contract from the visitor.
        unsafe { self.cache_evict_persistent(); }
    }
    fn drain(&mut self, drain: &mut dyn FnMut() -> anyhow::Result<()>,
        measure: &mut dyn FnMut() -> anyhow::Result<super::device::ReleaseMeasurement>) -> anyhow::Result<()> {
        self.cache_drain(drain, measure)
    }
}

#[cfg(test)]
mod perf_tests;

#[cfg(test)]
mod perf_mixed_tests;

#[cfg(test)]
mod signature_gpu_tests;
