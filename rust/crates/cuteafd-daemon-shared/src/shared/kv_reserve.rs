//! KV reservation by decode chunks for every serve loop (issue #951): the launch options and
//! the per-round glue over [`cuteafd_engine::reserve`].
//!
//! A scheduler keeps its decoding requests in two lists: `active` (in the next round) and
//! `stalled` (waiting for pages; they keep their slot and pages). Before each round it calls
//! [`Reserve::round`], which plans top-ups for both lists together, grows what was granted
//! through the family's [`PrefixCache::extend`], moves requests between the lists, and returns
//! those that end early with `length` for the scheduler to finish and release. A stalled request
//! never enters a round, so graph shapes are those of a smaller round: no capture.
use anyhow::Result;
use cuteafd_engine::prefix::{PrefixCache, PrefixFamily};
use cuteafd_engine::reserve::{Demand, KvReserve, Ledger, Lease, ReserveConfig, ReserveStats, Room};
use cuteafd_hostcache::copy::CopyEngine;

/// The reservation options, the same in every family.
#[derive(Debug, Clone, Copy, clap::Args)]
pub struct ReserveArgs {
    /// Most output tokens a request may ask for (and the default when it omits max_tokens),
    /// further bounded by the context left after its prompt; 0 or less: no cap but the context.
    #[arg(long, env = "CUTEAFD_MAX_OUTPUT_TOKENS",
        default_value_t = cuteafd_api::openai::DEFAULT_MAX_OUTPUT_TOKENS, allow_negative_numbers = true)]
    pub max_output_tokens: i64,
    /// KV tokens a request reserves past its prompt at admission and adds each time decode
    /// reaches its reservation (rounded down to a page; a remaining tail under half a chunk
    /// is reserved whole).
    #[arg(long, env = "CUTEAFD_KV_DECODE_RESERVE_CHUNK", default_value_t = cuteafd_engine::reserve::DEFAULT_CHUNK)]
    pub kv_decode_reserve_chunk: usize,
    /// Output tokens the drain rule guarantees each request under KV pressure. 0: its whole
    /// remaining maximum output (requests stall, never end early). Nonzero (below the maximum
    /// output): the request kept running may end with `length` at this many tokens.
    #[arg(long, env = "CUTEAFD_KV_RESERVE_DRAIN_BUFFER", default_value_t = 0)]
    pub kv_reserve_drain_buffer: usize,
    /// A request that would stall after producing at least this many tokens ends with
    /// `length` instead (-1: off; at most the drain buffer; a nonzero drain buffer applies
    /// itself when this is off).
    #[arg(long, env = "CUTEAFD_KV_EARLY_TERMINATION_MIN_OUTPUT_TOKENS", default_value_t = -1,
        allow_negative_numbers = true)]
    pub kv_early_termination_min_output_tokens: i64,
}

impl Default for ReserveArgs {
    fn default() -> Self {
        Self { max_output_tokens: cuteafd_api::openai::DEFAULT_MAX_OUTPUT_TOKENS,
            kv_decode_reserve_chunk: cuteafd_engine::reserve::DEFAULT_CHUNK, kv_reserve_drain_buffer: 0,
            kv_early_termination_min_output_tokens: -1 }
    }
}

impl ReserveArgs {
    /// The served limits for a context extent.
    pub fn limits(&self, context: usize) -> Result<cuteafd_api::openai::NativeLimits> {
        cuteafd_api::openai::NativeLimits::new(u32::try_from(context)?, self.max_output_tokens)
    }

    /// The policy options against the effective maximum output for `context`; refuses (at
    /// startup) a drain buffer at or above it or below an explicit early-termination value.
    pub fn config(&self, context: usize) -> Result<ReserveConfig> {
        let max_output = self.limits(context)?.output() as usize;
        Ok(ReserveConfig::new(self.kv_decode_reserve_chunk, self.kv_reserve_drain_buffer,
            self.kv_early_termination_min_output_tokens, max_output)?)
    }
}

/// Draft rows a request may verify past its next token within its reserved rows (`len` rows
/// committed, `pages` pages of `page_rows` reserved): the next token's row and its drafts.
pub fn reserved_drafts(len: usize, pages: usize, page_rows: usize) -> usize {
    (pages * page_rows).saturating_sub(len + 1)
}

/// What a decoding request exposes to the reservation.
pub trait Reserving {
    type Placement;
    fn lease(&self) -> &Lease;
    /// Rows already in its KV.
    fn committed(&self) -> usize;
    /// Output tokens produced.
    fn produced(&self) -> usize;
    fn placement(&self) -> &Self::Placement;
    fn placement_mut(&mut self) -> &mut Self::Placement;
    /// The client went away (a stalled request never reaches the round that would notice).
    fn closed(&self) -> bool;
}

/// A prefilling request: it holds its admission reservation (and its drafter's credit) and is
/// not a top-up candidate.
pub struct Holding<'p> {
    pub lease: Lease,
    pub pages: &'p [u32],
    pub draft: Option<cuteafd_engine::reserve::DraftDemand>,
}

pub struct Reserve {
    policy: KvReserve,
}

/// One serve loop's round over the shared policy ([`KvReserve::round`]): decoding requests are
/// `active` (running) then `stalled`, holders (prefilling) follow; an ended request is handed to
/// `end`, which finishes it with `length` and releases its pages before anything is granted.
struct Glue<'c, 'f, 'h, 'p, E: CopyEngine, M: Clone + Default, F: PrefixFamily<M>, A: Reserving<Placement = F::Placement>,
    End: FnMut(&mut PrefixCache<E, M>, A)> {
    cache: &'c mut PrefixCache<E, M>,
    family: &'f F,
    decoding: Vec<(A, bool)>,
    holding: &'h [Holding<'p>],
    end: End,
    error: Option<anyhow::Error>,
}

impl<E: CopyEngine, M: Clone + Default, F: PrefixFamily<M>, A: Reserving<Placement = F::Placement>,
    End: FnMut(&mut PrefixCache<E, M>, A)> Ledger for Glue<'_, '_, '_, '_, E, M, F, A, End> {
    fn room(&self) -> Room { self.cache.room(self.family) }
    fn settled(&self) -> bool { self.cache.settled() }
    fn aborted(&self) -> bool { self.error.is_some() }
    fn demands(&self) -> (Vec<Demand<'_>>, Vec<bool>) {
        let decoding = self.decoding.iter().map(|(a, _)| {
            let pages = self.family.pages(a.placement());
            Demand { lease: *a.lease(), held: pages.len(), pages, committed: a.committed(), produced: a.produced(),
                decoding: true, draft: self.family.draft_demand(a.placement()) }
        });
        let holding = self.holding.iter().map(|h| Demand { lease: h.lease, held: h.pages.len(), pages: h.pages,
            committed: h.lease.prompt(), produced: 0, decoding: false, draft: h.draft });
        (decoding.chain(holding).collect(), self.decoding.iter().map(|(_, stalled)| *stalled).collect())
    }
    fn end(&mut self, index: usize) {
        let (request, _) = self.decoding.remove(index);
        (self.end)(self.cache, request);
    }
    fn grow(&mut self, index: usize, pages: usize) -> bool {
        let rows = pages * self.cache.pool().page_rows();
        match self.cache.extend(self.family, self.decoding[index].0.placement_mut(), rows) {
            Ok(grown) => grown,
            Err(error) => { self.error.get_or_insert(error.into()); false }
        }
    }
    fn set_stalled(&mut self, index: usize, stalled: bool) { self.decoding[index].1 = stalled; }
}

impl Reserve {
    pub fn new(config: ReserveConfig, page_rows: usize) -> Self {
        tracing::info!(chunk = config.chunk(), drain_buffer = ?config.drain_buffer(),
            early_termination = ?config.termination_threshold(), page_rows, "KV decode reservation");
        Self { policy: KvReserve::new(config, page_rows) }
    }

    pub fn policy(&self) -> &KvReserve { &self.policy }
    pub fn policy_mut(&mut self) -> &mut KvReserve { &mut self.policy }
    pub fn stats(&self) -> ReserveStats { self.policy.stats() }

    /// Reap stalled requests whose client has already departed, releasing their pages via `end`
    /// so subsequent growth estimates and rounds see those freed pages immediately.
    pub fn reap_closed_stalled<E: CopyEngine, M: Clone + Default, A: Reserving>(
        cache: &mut PrefixCache<E, M>,
        stalled: &mut Vec<A>,
        mut end: impl FnMut(&mut PrefixCache<E, M>, A),
    ) {
        let mut index = 0;
        while index < stalled.len() {
            if stalled[index].closed() {
                end(cache, stalled.remove(index));
            } else {
                index += 1;
            }
        }
    }

    /// Read-only per-half estimate (`[even_or_uniform, odd]`) of target pages that `active` and
    /// live (non-closed) `stalled` decoding requests would request in [`Self::round`], used by
    /// `#1521` KV tiering to vault inactive snapshots before `PrefixCache::extend` drops them.
    pub fn pending_growth_halves<E: CopyEngine, M: Clone + Default, F: PrefixFamily<M>, A: Reserving<Placement = F::Placement>>(
        &self,
        cache: &PrefixCache<E, M>,
        family: &F,
        active: &[A],
        stalled: &[A],
        holding: &[Holding<'_>],
    ) -> [usize; 2] {
        let live_stalled: Vec<&A> = stalled.iter().filter(|a| !a.closed()).collect();
        if active.is_empty() && live_stalled.is_empty() {
            return [0, 0];
        }
        let decoding_count = active.len() + live_stalled.len();
        let decoding = active.iter().chain(live_stalled.into_iter()).map(|a| {
            let pages = family.pages(a.placement());
            Demand {
                lease: *a.lease(),
                held: pages.len(),
                pages,
                committed: a.committed(),
                produced: a.produced(),
                decoding: true,
                draft: family.draft_demand(a.placement()),
            }
        });
        let holders = holding.iter().map(|h| Demand {
            lease: h.lease,
            held: h.pages.len(),
            pages: h.pages,
            committed: h.lease.prompt(),
            produced: 0,
            decoding: false,
            draft: h.draft,
        });
        let demands: Vec<Demand<'_>> = decoding.chain(holders).collect();
        self.policy
            .pending_top_up_halves(cache.room(family), &demands, decoding_count)
    }

    /// Total target pages across both halves from [`Self::pending_growth_halves`].
    pub fn pending_growth_pages<E: CopyEngine, M: Clone + Default, F: PrefixFamily<M>, A: Reserving<Placement = F::Placement>>(
        &self,
        cache: &PrefixCache<E, M>,
        family: &F,
        active: &[A],
        stalled: &[A],
        holding: &[Holding<'_>],
    ) -> usize {
        let h = self.pending_growth_halves(cache, family, active, stalled, holding);
        h[0].saturating_add(h[1])
    }

    /// The `/v1/stats` entry: lifetime counters and the stalled gauge.
    pub fn snapshot(&self, stalled: usize) -> serde_json::Value {
        let mut value = serde_json::to_value(self.stats()).unwrap_or_default();
        value["stalled"] = stalled.into();
        value["config"] = serde_json::to_value(self.policy.config()).unwrap_or_default();
        value
    }

    /// Rows past which a request's KV may not grow: the context, what the pool can hold at all,
    /// and what the drafter's page pool can hold with its headroom (a lifetime the pools cannot
    /// hold ends with `length` there).
    pub fn limit<E: CopyEngine, M: Clone + Default, F: PrefixFamily<M>>(cache: &PrefixCache<E, M>, family: &F,
        context: usize) -> usize {
        let target = context.min(cache.pool().capacity() * cache.pool().page_rows());
        family.draft_lifetime_rows().map_or(target, |rows| target.min(rows))
    }

    /// The lease of a request: `output` tokens at most, rounds of `step` rows, within `limit`
    /// rows (the context extent).
    pub fn lease(&self, prompt: usize, output: usize, step: usize, limit: usize)
        -> Result<Lease, cuteafd_engine::reserve::NoRoom> {
        self.policy.lease(prompt, output, step, limit)
    }

    /// Rows to admit a request with, or `None` while it waits behind the drain rule. `origin`
    /// is where its drafter's live context starts (its expected restore point, else 0).
    #[allow(clippy::too_many_arguments)]
    pub fn admit<E: CopyEngine, M: Clone + Default, F: PrefixFamily<M>, A: Reserving<Placement = F::Placement>>(
        &mut self, cache: &PrefixCache<E, M>, family: &F, active: &[A], stalled: &[A], holding: &[Holding<'_>],
        lease: &Lease) -> Option<usize> {
        let decoding = active.iter().chain(stalled).map(|a| {
            let pages = family.pages(a.placement());
            Demand { lease: *a.lease(), held: pages.len(), pages, committed: a.committed(), produced: a.produced(),
                decoding: true, draft: family.draft_demand(a.placement()) }
        });
        let holders = holding.iter().map(|h| Demand { lease: h.lease, held: h.pages.len(), pages: h.pages,
            committed: h.lease.prompt(), produced: 0, decoding: false, draft: h.draft });
        let demands: Vec<Demand<'_>> = decoding.chain(holders).collect();
        let pages = self.policy.admit(cache.room(family), &demands, lease, family.draft_admission(0),
            !stalled.is_empty())?;
        Some(self.policy.admission_rows(lease).min(pages * self.policy.page_rows()))
    }

    /// The longest prompt the idle pool admits instead of the refused `lease` (`output` tokens
    /// at most, within `limit` rows): what a client can shorten its prompt to.
    pub fn largest_prompt<E: CopyEngine, M: Clone + Default, F: PrefixFamily<M>>(&self, cache: &PrefixCache<E, M>,
        family: &F, lease: &Lease, output: usize, limit: usize) -> usize {
        self.policy.largest_prompt(cache.room(family), lease, output, limit, family.draft_admission(0))
    }

    /// Plan and apply this round's reservations. On return `active` holds the requests that
    /// run (grown as needed) and `stalled` those that wait. A request that ends now (early
    /// termination, the deadlock break) or a stalled one whose client left is handed to `end`,
    /// which must finish it (`length`, unless closed) and release its pages at once: the round
    /// grants from the pool as it stands after those releases.
    pub fn round<E: CopyEngine, M: Clone + Default, F: PrefixFamily<M>, A: Reserving<Placement = F::Placement>>(
        &mut self, cache: &mut PrefixCache<E, M>, family: &F, active: &mut Vec<A>, stalled: &mut Vec<A>,
        holding: &[Holding<'_>], mut end: impl FnMut(&mut PrefixCache<E, M>, A)) -> Result<()> {
        Self::reap_closed_stalled(cache, stalled, &mut end);
        if active.is_empty() && stalled.is_empty() { return Ok(()); }
        let decoding = active.drain(..).map(|a| (a, false)).chain(stalled.drain(..).map(|a| (a, true))).collect();
        let mut glue = Glue { cache, family, decoding, holding, end: &mut end, error: None };
        self.policy.round(&mut glue);
        let Glue { decoding, error, .. } = glue;
        for (request, is_stalled) in decoding {
            if is_stalled { stalled.push(request) } else { active.push(request) }
        }
        error.map_or(Ok(()), Err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use cuteafd_engine::prefix::{BoxError, FamilyLayout, MarkSlot, MarkStore, PageOwners, PrefixConfig, ReuseRule,
        TailCopy};
    use cuteafd_hostcache::copy::{DeviceRange, StubCopyEngine};

    const ROWS: usize = 64;

    /// A paged family whose kernels read the placement's page list each round (GLM, MiMo).
    struct Paged { pages: usize, fail_extend: bool }
    struct Placed { pages: Vec<u32> }
    impl PrefixFamily for Paged {
        type Placement = Placed;
        fn layout(&self) -> FamilyLayout {
            FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages, page_rows: ROWS, pages: self.pages, page_bytes: 64, mark_bytes: 0, draft_bytes: 0,
                rule: ReuseRule::EXACT, mark_store: MarkStore::Arena, page_owners: PageOwners::Uniform, draft_page_bytes: 0 }
        }
        fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
            cuteafd_engine::prefix::FamilyKvTierSpec::test_only("test_kv_reserve_paged", ROWS, false, false, false)
        }
        fn pages<'p>(&self, placement: &'p Placed) -> &'p [u32] { &placement.pages }
        fn extend_pages(&self, placement: &mut Placed, pages: &[u32]) -> Result<(), BoxError> {
            if self.fail_extend { return Err("terminal extension failure".into()); }
            placement.pages.extend_from_slice(pages);
            Ok(())
        }
        fn commit_point(&self, _: &Placed) -> usize { 0 }
        fn capture(&self, _: MarkSlot, _: &Placed, _: usize) -> Result<(), BoxError> { Ok(()) }
        fn restore(&self, _: Option<MarkSlot>, _: &mut Placed, _: usize) -> Result<(), BoxError> { Ok(()) }
        fn copy_rows(&self, _: TailCopy) -> Result<(), BoxError> { Ok(()) }
        fn drain(&self) -> Result<(), BoxError> { Ok(()) }
        fn page_segments(&self, _: u32) -> Vec<DeviceRange> { Vec::new() }
        fn mark_segments(&self, _: MarkSlot) -> Vec<DeviceRange> { Vec::new() }
    }

    struct Request { lease: Lease, placement: Placed, len: usize, produced: usize, closed: bool }
    impl Reserving for Request {
        type Placement = Placed;
        fn lease(&self) -> &Lease { &self.lease }
        fn committed(&self) -> usize { self.len }
        fn produced(&self) -> usize { self.produced }
        fn placement(&self) -> &Placed { &self.placement }
        fn placement_mut(&mut self) -> &mut Placed { &mut self.placement }
        fn closed(&self) -> bool { self.closed }
    }

    fn setup(pages: usize, chunk: usize, buffer: usize, early: i64) -> (Paged, PrefixCache<StubCopyEngine>, Reserve) {
        let family = Paged { pages, fail_extend: false };
        let cache = PrefixCache::new(family.layout(), PrefixConfig { entries: 0, mark_slots: 0, keep_logits: false,
            min_tokens: 64 }, None).unwrap();
        let config = ReserveConfig::new(chunk, buffer, early, 1 << 20).unwrap();
        (family, cache, Reserve::new(config, ROWS))
    }

    fn admit(reserve: &mut Reserve, cache: &mut PrefixCache<StubCopyEngine>, family: &Paged, active: &[Request],
        stalled: &[Request], prompt: usize, output: usize) -> Option<Request> {
        let lease = reserve.lease(prompt, output, 4, Reserve::limit(cache, family, 1 << 20)).unwrap();
        let rows = reserve.admit(cache, family, active, stalled, &[], &lease)?;
        let placement = cache.admit_cold(family, prompt, rows, |pages| Placed { pages }).unwrap().placement;
        Some(Request { lease, placement, len: prompt, produced: 1, closed: false })
    }

    /// Decode `tokens` rows for every running request (one row per round, as without drafts).
    fn decode(active: &mut [Request], rows: usize) {
        for request in active { request.len += rows; request.produced += rows; }
    }

    #[test]
    fn admission_reserves_prompt_plus_a_chunk_and_the_tail_rule_takes_the_whole_lifetime() {
        let (family, mut cache, mut reserve) = setup(1024, 1024, 0, -1);
        // 100 + 1024 rows = 1124, rounded down to 1088: 17 pages.
        let long = admit(&mut reserve, &mut cache, &family, &[], &[], 100, 100_000).unwrap();
        assert_eq!(long.placement.pages.len(), 17);
        // 100 + 1200 + 4 = 1304 rows: 1088 would leave 216 < 512, so the whole lifetime (21 pages).
        let tail = admit(&mut reserve, &mut cache, &family, &[long], &[], 100, 1200).unwrap();
        assert_eq!(tail.placement.pages.len(), 21);
    }

    #[test]
    fn terminal_extension_error_does_not_retire_or_stall_decoders() {
        let (mut family, mut cache, mut reserve) = setup(64, 640, 0, -1);
        let mut active = Vec::new();
        let mut stalled = Vec::new();
        for _ in 0..2 {
            let request = admit(&mut reserve, &mut cache, &family, &active, &stalled, 64, 1400).unwrap();
            active.push(request);
        }
        decode(&mut active, 640 - 3);
        family.fail_extend = true;
        let error = reserve.round(&mut cache, &family, &mut active, &mut stalled, &[], |_, _|
            panic!("terminal extension error treated as a deadlock")).unwrap_err();
        assert!(format!("{error:#}").contains("terminal extension failure"));
        assert_eq!((active.len(), stalled.len()), (2, 0));
        assert_eq!(reserve.stats().refused_grants, 0);
    }

    #[test]
    fn decode_tops_up_by_a_chunk_then_stalls_and_resumes_when_pages_return() -> Result<()> {
        // 48 pages: three requests of 23-page lifetimes cannot all run to the end at once.
        let (family, mut cache, mut reserve) = setup(48, 640, 0, -1);
        let mut active = Vec::new();
        let mut stalled: Vec<Request> = Vec::new();
        for _ in 0..3 {
            let request = admit(&mut reserve, &mut cache, &family, &active, &stalled, 64, 1400).unwrap();
            active.push(request);
        }
        assert_eq!(active.iter().map(|r| r.placement.pages.len()).collect::<Vec<_>>(), [11, 11, 11]);
        let mut rounds = 0;
        let mut saw_stall = false;
        while !(active.is_empty() && stalled.is_empty()) {
            rounds += 1;
            assert!(rounds < 10_000);
            let mut ended = 0;
            reserve.round(&mut cache, &family, &mut active, &mut stalled, &[], |cache, request| {
                cache.release(&family, &request.placement.pages).unwrap();
                ended += 1;
            })?;
            assert_eq!(ended, 0, "nothing ends early by default");
            saw_stall |= !stalled.is_empty();
            for request in &active {
                assert!(request.len + 4 <= request.placement.pages.len() * ROWS || request.len + 4 > request.lease.lifetime());
            }
            decode(&mut active, 4);
            let (done, running): (Vec<_>, Vec<_>) = active.drain(..).partition(|r| r.len >= r.lease.end());
            active = running;
            for request in done { cache.release(&family, &request.placement.pages)?; }
            let held: usize = active.iter().chain(&stalled).map(|r| r.placement.pages.len()).sum();
            assert!(held <= 48);
        }
        assert!(saw_stall, "a request waits for another to finish");
        assert!(reserve.stats().top_ups > 0 && reserve.stats().stalls > 0);
        assert_eq!(reserve.stats().deadlock_breaks, 0);
        assert_eq!(cache.pool().free(), 48);
        Ok(())
    }

    #[test]
    fn early_termination_ends_a_request_that_would_stall_and_cancelled_stalls_are_released() -> Result<()> {
        let (family, mut cache, mut reserve) = setup(48, 256, 0, 200);
        let mut active = Vec::new();
        let mut stalled: Vec<Request> = Vec::new();
        for _ in 0..3 {
            let request = admit(&mut reserve, &mut cache, &family, &active, &stalled, 64, 1400).unwrap();
            active.push(request);
        }
        let mut ended = 0;
        for _ in 0..2000 {
            reserve.round(&mut cache, &family, &mut active, &mut stalled, &[], |cache, request| {
                assert!(request.produced >= 200, "only past the threshold");
                cache.release(&family, &request.placement.pages).unwrap();
                ended += 1;
            })?;
            decode(&mut active, 4);
            let (done, running): (Vec<_>, Vec<_>) = active.drain(..).partition(|r| r.len >= r.lease.end());
            active = running;
            for request in done { cache.release(&family, &request.placement.pages)?; }
            if active.is_empty() && stalled.is_empty() { break; }
        }
        assert!(ended > 0 && reserve.stats().early_terminations as usize == ended);
        // A stalled request whose client left is released, not resumed.
        let (family, mut cache, mut reserve) = setup(24, 256, 0, -1);
        let mut stalled = vec![admit(&mut reserve, &mut cache, &family, &[], &[], 64, 100).unwrap()];
        stalled[0].closed = true;
        let mut cancelled = 0;
        reserve.round(&mut cache, &family, &mut Vec::new(), &mut stalled, &[], |cache, request| {
            cache.release(&family, &request.placement.pages).unwrap();
            cancelled += 1;
        })?;
        assert_eq!((cancelled, stalled.len()), (1, 0));
        Ok(())
    }

    /// The maximum in an overflow answer is accepted when the client shortens its prompt to it, and
    /// one token more is not: for text and media, with a pool above and below the context.
    #[test]
    fn a_refused_prompt_names_the_longest_one_the_server_accepts() {
        use crate::shared::vision::muse_media::{Binding, Kind, Layout, Markers};
        use cuteafd_api::openai::NativeFailure;
        let markers = [Markers { kind: Kind::Image, placeholder: 7, start: 8, end: 9 }];
        let binding = Binding { markers: &markers, layout: Layout::Spark { video: None } };
        let key = cuteafd_core::ImageKey([1; 32]).into();
        let context = 1024;
        for (pages, accepted) in [(64, context - 1), (8, 8 * ROWS - 1)] {
            let (family, cache, mut reserve) = setup(pages, 256, 0, -1);
            let limit = Reserve::limit(&cache, &family, context);
            // What a scheduler does with a rendered prompt, up to its KV reservation.
            let mut serve = |tokens: &[u32], images: &[(Kind, usize, cuteafd_core::MediaKey)]| {
                let prompt = binding.expand(tokens, images, 32, context)
                    .map_err(|error| NativeFailure::bad_request(error).within(limit))?.0.len();
                if prompt == 0 || prompt >= context {
                    return Err(NativeFailure::prompt_outside(prompt, context).within(limit));
                }
                let lease = reserve.lease(prompt, 100, 4, limit).map_err(|error|
                    NativeFailure::prompt_too_long(error.prompt, error.limit - 1, error.to_string()))?;
                assert!(reserve.admit(&cache, &family, &[] as &[Request], &[], &[], &lease).is_some());
                Ok(())
            };
            for tokens in [accepted + 1, context, context + 1, context + 50] {
                let image = [(Kind::Image, tokens - 4, key)];
                for refused in [serve(&vec![1; tokens], &[]), serve(&[1, 7, 2], &image)] {
                    let Err(NativeFailure::PromptTooLong(long)) = refused else { panic!("{tokens} tokens: {refused:?}") };
                    assert_eq!((long.tokens, long.maximum), (tokens, accepted));
                }
            }
            serve(&vec![1; accepted], &[]).unwrap();
            serve(&[1, 7, 2], &[(Kind::Image, accepted - 4, key)]).unwrap();
        }
    }

    /// The same maximum where the pool has less room than the lease allows.
    #[test]
    fn a_prompt_the_pool_refuses_gets_the_longest_one_it_admits() {
        let (family, mut cache, mut reserve) = setup(16, 256, 0, -1);
        let limit = Reserve::limit(&cache, &family, 1 << 20);
        cache.admit_cold(&family, 64, 5 * ROWS, |pages| Placed { pages }).unwrap();
        let lease = |reserve: &Reserve, prompt| reserve.lease(prompt, 100, 4, limit).unwrap();
        let admitted = |reserve: &mut Reserve, prompt| {
            let lease = lease(reserve, prompt);
            reserve.admit(&cache, &family, &[] as &[Request], &[], &[], &lease).is_some()
        };
        assert!(!admitted(&mut reserve, limit - 1));
        let maximum = reserve.largest_prompt(&cache, &family, &lease(&reserve, limit - 1), 100, limit);
        assert!(maximum > 0 && admitted(&mut reserve, maximum) && !admitted(&mut reserve, maximum + 1), "{maximum}");
    }

    #[test]
    fn every_serve_loop_reserves_by_chunks_and_stalls_instead_of_truncating() {
        for (family, source) in [
            ("Qwen scheduler (Qwen, Kimi, Step-5, GLM Flash, MiMo, V4)", include_str!("qwen/scheduler.rs").to_owned()),
            ("GLM", crate::shared::source_paths::read_family_source("glm5", "serve.rs")),
        ] {
            assert!(source.contains("reserve.admit(") && source.contains("reserve.round("), "{family}");
            assert!(source.contains("let mut stalled"), "{family} keeps stalled requests apart");
            assert!(!source.contains("cache.grow("), "{family} grows only through the shared reservation");
            assert!(!source.contains("KV growth exhausted"), "{family} never truncates a reservation");
        }
        let v41 = crate::shared::source_paths::read_family_source("deepseek_v41", "v41_native_serve/scheduler.rs");
        assert!(v41.contains("reserve.admit(") && v41.contains("reserve_round(") && !v41.contains("shrink_output"));
        let lanes = crate::shared::source_paths::read_family_source("deepseek_v41", "v41_native_serve/scheduler/independent.rs");
        let production = lanes.split("#[cfg(test)]").next().unwrap();
        assert!(production.contains("control.run(lease, active, wake,") && production.contains("if short { return Ok(RoundOutcome::Drain); }"));
        let (_, decide) = include_str!("qwen/scheduler/slot_decode.rs").split_once("pub fn decide(").unwrap();
        assert!(decide.split("\n    }").next().unwrap().contains("!member.stalled()"));
    }

    #[test]
    fn admission_waits_behind_a_stalled_request() {
        let (family, mut cache, mut reserve) = setup(1024, 1024, 0, -1);
        let stalled = vec![admit(&mut reserve, &mut cache, &family, &[], &[], 64, 100).unwrap()];
        assert!(admit(&mut reserve, &mut cache, &family, &[], &stalled, 64, 100).is_none());
        assert!(admit(&mut reserve, &mut cache, &family, &stalled, &[], 64, 100).is_some());
    }

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        reserve: ReserveArgs,
    }

    #[test]
    fn options_default_to_128k_output_16k_chunks_and_no_early_end() -> Result<()> {
        let cli = Cli::try_parse_from(["serve"])?;
        assert_eq!(cli.reserve.max_output_tokens, 131_072);
        assert_eq!(cli.reserve.kv_decode_reserve_chunk, 16_384);
        assert_eq!(cli.reserve.kv_reserve_drain_buffer, 0);
        assert_eq!(cli.reserve.kv_early_termination_min_output_tokens, -1);
        let config = cli.reserve.config(1 << 20)?;
        assert_eq!((config.drain_buffer(), config.termination_threshold()), (None, None));
        assert_eq!(cli.reserve.limits(1 << 20)?.output(), 131_072);
        // ≤ 0: the context is the only cap.
        let cli = Cli::try_parse_from(["serve", "--max-output-tokens", "-1"])?;
        assert_eq!(cli.reserve.limits(1 << 20)?.output(), 1 << 20);
        let cli = Cli::try_parse_from(["serve", "--max-output-tokens", "0"])?;
        assert_eq!(cli.reserve.limits(4096)?.output(), 4096);
        Ok(())
    }

    #[test]
    fn startup_refuses_a_drain_buffer_below_an_explicit_early_termination_value() -> Result<()> {
        let cli = Cli::try_parse_from(["serve", "--kv-reserve-drain-buffer", "4096",
            "--kv-early-termination-min-output-tokens", "8192"])?;
        let error = cli.reserve.config(1 << 20).unwrap_err().to_string();
        assert!(error.contains("--kv-reserve-drain-buffer 4096 is below --kv-early-termination-min-output-tokens 8192"), "{error}");
        let cli = Cli::try_parse_from(["serve", "--kv-reserve-drain-buffer", "131072"])?;
        assert!(cli.reserve.config(1 << 20).unwrap_err().to_string().contains("below the effective maximum output"));
        // With max output uncapped the full context bounds the buffer.
        let cli = Cli::try_parse_from(["serve", "--max-output-tokens", "0", "--kv-reserve-drain-buffer", "131072"])?;
        assert_eq!(cli.reserve.config(1 << 20)?.drain_buffer(), Some(131_072));
        let cli = Cli::try_parse_from(["serve", "--kv-reserve-drain-buffer", "8192"])?;
        assert_eq!(cli.reserve.config(1 << 20)?.termination_threshold(), Some(8192));
        Ok(())
    }

    /// Review #5381 N2: closed stalled requests must NOT add phantom growth to
    /// `pending_growth_halves`, and `reap_closed_stalled` releases their pages immediately.
    #[test]
    fn pending_growth_halves_skips_closed_stalled_requests() {
        let (family, mut cache, mut reserve) = setup(10, 64, 0, -1);
        let mut req = admit(&mut reserve, &mut cache, &family, &[], &[], 64, 256).unwrap();
        // Advance len right to the held boundary so it would need a top-up if alive.
        req.len = req.placement.pages.len() * ROWS;
        req.closed = true;
        let mut stalled = vec![req];
        assert_eq!(
            reserve.pending_growth_halves(&cache, &family, &[], &stalled, &[]),
            [0, 0],
            "closed stalled request must not produce phantom growth"
        );
        let free_before = cache.pool().free();
        Reserve::reap_closed_stalled(&mut cache, &mut stalled, |cache, r| {
            cache.release(&family, &r.placement.pages).unwrap();
        });
        assert!(stalled.is_empty());
        assert!(cache.pool().free() > free_before);
    }
}
