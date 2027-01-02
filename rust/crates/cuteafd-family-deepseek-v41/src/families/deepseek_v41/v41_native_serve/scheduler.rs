use super::speculative::{DraftChain, ProposeChain};
use super::*;
use crate::families::deepseek_v41::v41_target_pass::VerificationTarget;
use crate::families::deepseek_v41::v41_target_head::TargetSamplingRowRequest;
mod independent;
mod expert_round;
use expert_round::ExpertRound;
pub(super) mod map_lossless;
mod admission;
mod queue;
use crate::shared::qwen::scheduler::{slot_admission, slot_decode::{self, Wake}, slot_prefill};
#[cfg(test)]
pub(super) mod round_failure;
#[cfg(not(test))]
mod round_failure;
#[cfg(test)]
mod paging_tests;
pub(super) mod stall;
pub mod layout;
use layout::ServingTarget;
use super::scores::{ScoreRows, VOCAB};
use crate::families::deepseek_v41::v41_backbone_cache::{CacheLease, UNIT_TOKENS};
use cuteafd_engine::reserve::{Demand, KvReserve, Ledger, Lease, Room};
use crate::families::deepseek_v41::v41_requests::RequestBatch;
use super::prefix::{draft_id, keyed, ImageKeys, V41Cache as PrefixCache, SnapshotKind};
use super::console;
use crate::shared::loop_abort::LoopAbort;
use crate::shared::qwen::scheduler::{plan_verification, settle_verification, CommitPlan, SelectedMember, VerifiedMember,
    Prompt, RoundSamplingPath, VerifyBackend, VerifyExecution, VerifyMember};
use crate::shared::serve::lanes;
use crate::shared::token_io::{RowSelect, SelectBatch, TracedSelectBatch};

#[cfg(test)]
pub fn exercise_distributed_decode<'t, 'd, 'a: 'd>(lib: &'a NativeLibrary,
    runtime: &tokio::runtime::Runtime, snapshot: &std::path::Path,
    first: &mut crate::families::deepseek_v41::v41_target_pass::DistributedTargetPass<'t, 'a>,
    second: &mut crate::families::deepseek_v41::v41_target_pass::DistributedTargetPass<'t, 'a>,
    requests: &mut Requests<'a>,
    transports: [&mut crate::shared::memory::device::DeviceOwner<'a, NativeTp4Wave<'a>>; 2],
    lease: CacheLease, id: u64, tokens: &[u32], anchor: u32,
    draft: &mut DraftRuntime<'d, 'a, crate::families::deepseek_v41::v41_experts::dspark::DistributedDsparkChain<'d, 'a>>,
) -> Result<()> {
    let (events, mut output) = mpsc::unbounded_channel();
    let (_submit, receive) = mpsc::channel(1);
    let mut prefixes = PrefixCache::disabled();
    let image_keys = super::prefix::media_keys(tokens, &[])?;
    let mut request = Active { constraint: None, ticket: console::Ticket::new(id, 0, None), lease,
        job: NativeRequest { ignore_eos: false, min_tokens: 0, prefill_timing: None, image_groups: Vec::new(), prefix_cache_source: Default::default(), finish_detail: Default::default(), literal_spans: Vec::new(), prompt: String::new(), constraint: None, images: Vec::new(), media: Vec::new(), audio: Vec::new(), max_tokens: 4, sampling: Default::default(), stop_token_ids: Vec::new(), events, usage: None, probe: None },
        decoder: cuteafd_loader_io::streaming_token_decoder(snapshot, false)?, anchor,
        generated: 0, buffered: 0, finished: false, cacheable: false, failed: false,
        tokens: tokens.to_vec(), image_keys, next_after_commit: None,
        reserve: KvReserve::new(cuteafd_engine::reserve::ReserveConfig::new(16_384, 0, -1, 4).unwrap(), UNIT_TOKENS)
            .lease(tokens.len(), 4, 1, usize::MAX).unwrap(), stalled: false,
        loop_abort: crate::shared::loop_abort::LoopAbortConfig::default().guard(Default::default(), id) };
    request.emit(&[anchor])?;
    ensure!(!request.finished, "fixture requires a nonterminal continuation anchor");
    let mut active = [Some(request), None];
    let [first_transport, second_transport] = transports;
    type Pass<'w, 'a> = crate::families::deepseek_v41::v41_target_pass::DistributedTargetPass<'w, 'a>;
    Pass::begin_request(first_transport)?;
    Pass::begin_request(second_transport)?;
    Pass::decode_round(lib, runtime, first, Some(&mut *second), requests, first_transport, Some(&mut *second_transport),
        &mut active, &[vec![0], vec![]], Some(draft), &mut prefixes, &receive, Wake::default())?;
    ensure!(active.iter().all(Option::is_none), "distributed serving round did not retire its request");
    ensure!(requests.cache().request_id(lease).is_err(), "retired target lease remains live");
    let mut finished = 0;
    while let Ok(chunk) = output.try_recv() {
        match chunk {
            Ok(InferenceChunk::Finish { .. }) => finished += 1,
            Err(error) => anyhow::bail!("distributed serving output failed: {error:?}"),
            _ => (),
        }
    }
    ensure!(finished == 1, "distributed serving did not emit exactly one finish");
    // Reusing the same ID verifies that retirement released the draft owner too.
    draft.admit(id)?;
    draft.release(id)?;
    Pass::reset_connections(first_transport)?;
    Pass::reset_connections(second_transport)?;
    Ok(())
}

pub(super) struct Active<'a> {
    constraint: Option<crate::shared::constraints::State<'a>>,
    /// The request's id and decode lane, and its console/usage lifecycle.
    ticket: console::Ticket,
    lease: CacheLease,
    job: NativeRequest,
    decoder: cuteafd_loader_io::StreamingTokenDecoder,
    anchor: u32,
    generated: usize,
    buffered: usize,
    finished: bool,
    cacheable: bool,
    /// The engine reported an error to a still-connected client (console only).
    failed: bool,
    tokens: Vec<u32>,
    image_keys: ImageKeys,
    next_after_commit: Option<RetainedScores>,
    /// Its KV reservation's bounds (issue #951).
    reserve: Lease,
    /// Waiting for a reservation top-up: kept out of rounds, holding its slot and units.
    stalled: bool,
    /// Loop abort: the per-request guard, built at admission from the live knobs.
    loop_abort: LoopAbort,
}
impl slot_decode::CommittedMember for Active<'_> {
    type Chunks = [Option<InferenceChunk>; 3];
    fn request(&self) -> &NativeRequest { &self.job }
    fn generated(&self) -> usize { self.generated }
    fn advance(&mut self, token: u32) -> Result<Self::Chunks> { self.emit_one(token) }
    fn finish_error(&mut self, failed: bool) {
        self.failed = failed;
        self.finished = true;
    }
}

impl Active<'_> {
    fn id(&self) -> u64 { self.ticket.id() }
    fn lane(&self) -> usize { self.ticket.lane() }

    // Admission moves images out of the job. The keyed spans survive prefix
    // restores and identify barriers that raw Engram hints cannot represent.
    fn can_prefetch_engram(&self) -> bool {
        !self.finished && !self.job.events.is_closed() && self.image_keys.spans().is_empty()
    }

    /// Retire the console/usage ticket: failed when the engine reported an
    /// error to a connected client, else finished or cancelled.
    fn console_retire(&mut self) {
        if self.failed { self.ticket.fail(self.generated) } else { self.ticket.done(self.generated) }
    }
    fn emit_one(&mut self, token: u32) -> Result<[Option<InferenceChunk>; 3]> {
        ensure!(!self.job.events.is_closed(), "client disconnected");
        if let Some(constraint) = &mut self.constraint { constraint.accept(token)?; }
        crate::shared::probe::token(&self.job.probe, token);
        self.anchor = token;
        self.tokens.push(token);
        let generated_before = self.generated;
        self.generated += 1;
        let policy = self.job.stop_policy();
        let is_eos = token == 1;
        let suppressed = policy.eos_stop_suppressed(generated_before);
        // A grammar that accepted its stop token ends the request unless stop is
        // suppressed, in which case drop the finished grammar and continue unconstrained.
        let grammar_terminated = self.constraint.as_ref().is_some_and(|c| c.terminated());
        if grammar_terminated && suppressed {
            self.constraint = None;
        }
        if suppressed && (is_eos || grammar_terminated) {
            self.job.finish_detail.note_suppressed_stop(generated_before);
        }
        let stop = !suppressed && (is_eos || grammar_terminated);
        let looped = self.loop_abort.push_with_policy(token, generated_before, policy);
        self.buffered += 1;
        let mut chunks = [None, None, None];
        let mut count = 0;
        let mut push = |chunk| { chunks[count] = Some(chunk); count += 1; };
        if !is_eos && !grammar_terminated {
            if let Some(content) = self.decoder.step(token)? {
                push(InferenceChunk::Text { content, content_tokens: self.buffered });
                self.buffered = 0;
            }
        }
        if stop || self.generated == self.job.max_tokens || looped {
            if let Some(content) = self.decoder.finish()? {
                push(InferenceChunk::Text { content, content_tokens: self.buffered });
                self.buffered = 0;
            }
            if self.buffered > 0 {
                push(InferenceChunk::Text { content: String::new(), content_tokens: self.buffered });
                self.buffered = 0;
            }
            push(InferenceChunk::Finish { finish_reason: if stop { InferenceFinishReason::Stop }
                else { InferenceFinishReason::Length } });
            self.finished = true;
            self.ticket.finishing();
            // A cold benchmark probe leaves nothing behind, and a loop abort must
            // not retain the looping turn.
            self.cacheable = !looped && !crate::shared::probe::cold(&self.job.probe);
        }
        Ok(chunks)
    }
    /// End now with `finish` (early termination under KV pressure): flush, finish, retire.
    fn end(&mut self, finish: InferenceFinishReason) -> Result<()> {
        if !self.job.events.is_closed() {
            if let Some(content) = self.decoder.finish()? {
                let _ = self.job.events.send(Ok(InferenceChunk::Text { content, content_tokens: self.buffered }));
                self.buffered = 0;
            }
            if self.buffered > 0 {
                let _ = self.job.events.send(Ok(InferenceChunk::Text { content: String::new(), content_tokens: self.buffered }));
                self.buffered = 0;
            }
            let _ = self.job.events.send(Ok(InferenceChunk::Finish { finish_reason: finish }));
        }
        self.finished = true;
        self.ticket.finishing();
        self.cacheable = !crate::shared::probe::cold(&self.job.probe);
        Ok(())
    }
    fn emit(&mut self, tokens: &[u32]) -> Result<()> {
        for &token in tokens {
            for chunk in self.emit_one(token)?.into_iter().flatten() { self.job.events.send(Ok(chunk))?; }
            if self.finished { break; }
        }
        Ok(())
    }
}

fn retire_request<'a, C: DraftChain<'a>>(mut request: Active<'a>, requests: &mut Requests<'a>,
    prefixes: &mut PrefixCache<'a>, mut draft: Option<&mut DraftRuntime<'_, 'a, C>>) -> Result<()> {
    request.console_retire();
    let state = if !request.failed && requests.cache().request_id(request.lease).is_ok() {
        requests.record_state(request.lease, &request.job.probe, "turn")
    } else { Ok(()) };
    // Chunk-4b: retention is consulted **before** the retained frontier is
    // required. With the turn bank disabled `retain` early-returns, so requiring
    // `next_after_commit` first would turn a cache-disabled deployment into a
    // spurious "finished request has no retained logits" warning -- and the
    // scheduler correctly skipped that transfer.
    if request.cacheable && prefixes.turn_bank_enabled()
        && requests.cache().request_id(request.lease).is_ok() {
        prefixes.capture_session(request.job.usage.as_ref().map(|u| u.session_id().to_owned()));
        let id = draft_id(&draft, request.id());
        let retained = request.next_after_commit.as_ref().context("finished request has no retained logits")
            .and_then(|next| prefixes.retain(requests, draft.as_deref_mut(), SnapshotKind::Turn,
                &keyed(&request.image_keys, &request.tokens), request.image_keys.spans(), next, request.lease, id));
        if let Err(error) = retained {
            if error.is::<lanes::UnprovenDrain>() { return Err(error); }
            tracing::warn!(%error, "completed request prefix was not retained");
        }
    }
    // Release both owners even if one cleanup reports an error.
    let target = requests.release_if_present(request.lease);
    let speculative = draft.map(|draft| draft.release(request.id())).transpose();
    if let Some(probe) = request.job.probe.as_ref().filter(|probe| probe.spec.record_state) {
        if let Err(error) = &state { probe.fail(format!("state diagnostic: {error:#}")); }
        probe.finish_state();
    }
    let retired = target.and(speculative.map(|_| ())).and(state);
    requests.mark_retired(retired.is_ok() && request.finished && !request.failed);
    retired
}

/// Applies a typed live Spark `remote-arena/kv` attach outcome against `admitted` (mirroring
/// `resolve_live_spark_engram_outcome` for `ENGRAM_PLACEMENT=auto`):
///
/// - `Attached`: emits any deferred `[UNQUALIFIED_WORK]` warning, publishes
///   `host-cache-placement = spark`, and returns the Spark `(config, engine)`.
/// - `DeclinedAndReleased`:
///   - under `HOST_CACHE_PLACEMENT=auto`: disables the host tier cleanly (`None`,
///     `host-cache-placement = off`), keeping the full host-off GPU prefix mark slots reserved at
///     admission, warning and republishing `ResolvedSettings`.
///   - under explicit `HOST_CACHE_PLACEMENT=spark`: fails startup closed.
/// - `Fatal`: ALWAYS fails startup closed under both `auto` and `spark` (never swallows an
///   uncleaned or unproven Spark commit).
pub(super) fn resolve_live_spark_host_tier<'a, B, E>(
    admitted: &mut super::admission::Admitted,
    spark_config: cuteafd_hostcache::config::Config,
    outcome: crate::shared::prefix::SparkKvAttachOutcome<'a, B>,
    wrap_remote: impl FnOnce(crate::shared::prefix::remote_copy::RemoteArenaCopyEngine<'a, B>) -> E,
) -> Result<Option<(cuteafd_hostcache::config::Config, E)>>
where
    B: cuteafd_transport::remote_arena::RemoteArenaBackend + 'static,
{
    use crate::shared::prefix::SparkKvAttachOutcome;
    use cuteafd_core::remote_arena::HostCachePlacementMode;

    match outcome {
        SparkKvAttachOutcome::Attached(remote) => {
            if let Some(warning) = &admitted.host.host_cache_unqualified_warning {
                warning.emit();
            }
            super::admission::publish_host_cache_placement(&admitted.host_cache_decision);
            Ok(Some((spark_config, wrap_remote(remote))))
        }
        SparkKvAttachOutcome::DeclinedAndReleased { reason } => {
            match admitted.host.host_cache_placement {
                HostCachePlacementMode::Auto => {
                    admitted.apply_host_cache_auto_fallback(&reason)?;
                    tracing::warn!(
                        %reason,
                        quota_bytes = admitted.host.host_budget.quota,
                        host_headroom_bytes = admitted.host_ledger.headroom_bytes,
                        prefix_mark_slots = admitted.prefix_mark_slots,
                        "HOST_CACHE_PLACEMENT=auto disabled host tier (retaining full host-off GPU prefix snapshots)"
                    );
                    super::admission::publish_host_cache_placement(&admitted.host_cache_decision);
                    Ok(None)
                }
                HostCachePlacementMode::Spark => {
                    anyhow::bail!(
                        "HOST_CACHE_PLACEMENT=spark refused during live Spark KV attach: {reason}"
                    )
                }
                HostCachePlacementMode::Local => {
                    anyhow::bail!(
                        "unexpected Spark KV attach decline under HOST_CACHE_PLACEMENT=local: {reason}"
                    )
                }
            }
        }
        SparkKvAttachOutcome::Fatal(err) => Err(err),
    }
}

/// Computes and validates the `PrefixConfig` against the allocated mark arena slots and the
/// admitted `HOST_CACHE_PLACEMENT` decision (preserving full host-off GPU mark slots after an
/// `auto -> Spark -> Off` live fallback).
pub(super) fn prefix_config_for(
    args: &crate::cli::NativeServeArgs,
    admitted: &super::admission::Admitted,
    arena_slots: usize,
) -> Result<cuteafd_engine::prefix::PrefixConfig> {
    let prefix = &args.prefix;
    let mark_slots = super::prefix::Arenas::slots_for_decision(args, &admitted.host_cache_decision);
    ensure!(
        mark_slots == arena_slots && mark_slots == admitted.prefix_mark_slots,
        "V4.1 mark arena holds {arena_slots} slots, admitted {} slots, decision mark rule {mark_slots}",
        admitted.prefix_mark_slots,
    );
    Ok(cuteafd_engine::prefix::PrefixConfig {
        entries: prefix.prefix_cache_entries,
        mark_slots,
        keep_logits: true,
        min_tokens: prefix.prefix_cache_min_tokens,
    })
}

/// Allocate the optional pinned pool (or Spark RemoteArena KV tier when
/// `HOST_CACHE_PLACEMENT=spark`) before signalling HTTP readiness. A bad
/// cache configuration or allocation failure must fail startup, not leave a
/// healthy-looking front door whose worker has already exited.
///
/// Every registered source-cache plane (`requests.cache().source_buffer_owners()`) and mark arena
/// (`arenas.owners()`) is passed as a strong `Rc<Allocation<'a>>` so both `CudaCopyEngine` and
/// `RemoteArenaCopyEngine` retain backing ownership through normal drop and quarantine them on
/// unproven DMA drain or failed QP teardown even if `requests` unwinds and drops first.
pub(super) fn prepare_prefix_cache<'a>(
    lib: &'a std::sync::Arc<NativeLibrary>,
    args: &crate::cli::NativeServeArgs,
    requests: &Requests<'a>,
    arenas: super::prefix::Arenas<'a>,
    draft: bool,
    admitted: &mut super::admission::Admitted,
    staged: super::admission::StagedPrefix<'a>,
    shared_remote_ctx: Option<std::sync::Arc<cuteafd_transport::remote_arena::NativeArenaContext>>,
) -> Result<PrefixCache<'a>> {
    let prefix = &args.prefix;
    let units = requests.cache().unit_capacity();
    let layout = super::prefix::layout(units, draft);
    let entries = prefix.prefix_cache_entries;
    let spark_kv = admitted.spark_host_cache_active();
    // Under `HOST_CACHE_PLACEMENT=spark`, size `HostCache` to the exact committed Spark cluster
    // `remote-arena/kv` capacity (floored to whole uniform 2 MiB stripe sets); otherwise adopt
    // the coordinator pinned host quota admitted jointly with all other host owners.
    let bytes = if spark_kv {
        let grant = admitted
            .spark_kv_grant
            .context("HOST_CACHE_PLACEMENT=spark missing admitted remote-arena/kv grant")?;
        (grant.bytes as u64)
            .checked_mul(args.peers.len() as u64)
            .context("Spark KV cluster byte capacity overflow")?
    } else {
        admitted.host.prefix_bytes
    };
    let enabled = prefix.host_cache_bytes.enabled() && entries > 0 && bytes > 0;
    ensure!(staged.snapshots.is_none(), "snapshot streams were not transferred to the V4.1 cache");
    ensure!(staged.slabs.is_none() || enabled && !spark_kv, "staged V4.1 prefix tier changed after admission");
    let host = if enabled {
        // Fail closed under `local`/`auto` if `HOST_CACHE_PLACEMENT=spark` is set without an active Spark KV grant.
        let mut config = prefix.host_config_for_placement(
            layout,
            args.max_context_tokens as usize,
            bytes,
            spark_kv,
        )?;
        if prefix.host_cache_evict_tokens > 0 { config.eviction_headroom[3] = super::scores::VOCAB as u64 * 4; }
        config.validate()?;
        let geometry = cuteafd_core::prefix::HostCacheGeometry { unit_rows: layout.page_rows as u64,
            page_bytes: layout.page_bytes as u64, mark_bytes: layout.mark_bytes as u64,
            draft_bytes: layout.draft_bytes as u64, draft_page_bytes: 0 };
        let conversations_50k = geometry.conversations(bytes, 50_000, config.chunk_bytes);
        tracing::info!(mark_bytes = layout.mark_bytes, host_bytes = bytes, conversations_50k,
            conversations_max_context = geometry.conversations(bytes, args.max_context_tokens as u64, config.chunk_bytes),
            placement = %admitted.host_cache_decision.resolved,
            "host prefix capacity");
        if conversations_50k < args.concurrency as u64 + 4 {
            tracing::warn!(conversations_50k, desired = args.concurrency + 4,
                "host prefix quota holds fewer 50K conversations than concurrency plus four");
        }
        let mut owners = requests.cache().source_buffer_owners();
        owners.extend(arenas.owners());
        let built = if spark_kv {
            let grant = admitted
                .spark_kv_grant
                .context("HOST_CACHE_PLACEMENT=spark missing remote-arena/kv grant")?;
            let gpu_ids: Vec<i32> = owners.iter().map(|o| o.buffer.device_id).collect();
            let spark_spec = crate::shared::prefix::SparkKvTierSpec {
                library: std::sync::Arc::clone(lib),
                peers: args.peers.clone(),
                per_rank_arena_bytes: grant.bytes,
                gpu_ids,
                shared_ctx: shared_remote_ctx,
                timeout: cuteafd_transport::remote_arena::DEFAULT_REMOTE_ARENA_CONTROL_TIMEOUT,
            };
            // SAFETY: EVERY registered V4.1 source-cache plane and mark arena is passed as a
            // strong `Rc<Allocation<'a>>` in `owners`, kept live through normal drop and any
            // unproven-drain/QP-teardown quarantine.
            let outcome = unsafe {
                crate::shared::prefix::HostTier::build_spark_outcome(
                    lib.as_ref(),
                    owners,
                    Vec::new(),
                    spark_spec,
                )
            };
            resolve_live_spark_host_tier(
                admitted,
                config,
                outcome,
                crate::shared::prefix::HostCopyEngine::Remote,
            )?
        } else {
            // All registered buffers have strong owners. Retain those owners
            // through teardown, whether the copy queues were staged or not.
            use crate::shared::prefix::HostCopyEngine;
            let mut engine = match staged.copies {
                Some(streams) => HostCopyEngine::Cuda(streams.register(owners)?),
                None => HostCopyEngine::registered_owned(lib, owners)?,
            };
            if let Some(slabs) = staged.slabs {
                ensure!(slabs.matches(config.chunk_bytes as usize, (config.bytes / config.chunk_bytes) as usize),
                    "V4.1 prefix geometry changed after admission");
                engine.adopt(slabs)?;
            }
            Some((config, engine))
        };
        if let Some((config, engine)) = built {
            tracing::info!(
                target: "cuteafd::host_cache",
                config = ?config,
                remote_arena = engine.is_remote(),
                placement = %admitted.host_cache_decision.resolved,
                "host snapshot cache enabled"
            );
            Some((config, engine))
        } else {
            None
        }
    } else { None };
    let config = prefix_config_for(args, admitted, arenas.slots())?;
    let prefixes = PrefixCache::new(arenas, config, host, layout)?;
    admitted.publish_capacity(prefixes.host_config().map_or(0, |config| config.bytes));
    Ok(prefixes)
}

/// The per-second `stats` payload for the serving worker.
///
/// `target_sampling` (and therefore every `frontier_*` counter) is published
/// **unconditionally**. Before the chunk-4b review it was nested under
/// `if let Some(metrics) = prefixes.host_metrics()`, so the retention-gate
/// counters vanished in exactly the cache-disabled deployment the gate targets
/// and the phase-3 campaign could not measure the saving there (review FIX 1).
/// `host_cache`/`host_cache_config` are `null` without a cache, which preserves
/// the previous key shape when one is bound.
fn serving_stats<C: cuteafd_engine::media::EncoderClient>(prefixes: &PrefixCache<'_>,
    kv_waiter: &cuteafd_engine::prefix::DeferredAdmission<admission::Prepared>,
    media: &admission::Media<C>, prefilling: usize, reserve: &KvReserve, stalled: usize, decoding: usize)
    -> serde_json::Value {
    // Deliberately exports the cache's whole effective `Config` under
    // `host_cache_config` (packet HC-9), not just `store_pace_ns`: fleet
    // operators tune several of these knobs, and one key keeps the export
    // forward-compatible as new knobs land.
    let stats = serde_json::json!({
        "host_cache": prefixes.host_metrics(),
        "host_cache_config": prefixes.host_config(),
        // The engine's prefix counters: hits by kind, hit tokens, host promotions (host-tier
        // restores), captures, evictions and page/mark occupancy.
        "prefix": prefixes.serving_stats(),
        "target_sampling": sampling_stats::snapshot(),
        "draft_policy": super::speculative::policy_snapshot(),
        "admission": kv_waiter.stats(),
        "kv_reserve": {"stats": reserve.stats(), "stalled": stalled, "config": reserve.config()},
        "media": media.stats(),
        "totals": console::totals::snapshot(),
        // The decode share: prompts waiting to prefill, and encoder prefetch waves a
        // prompt's call cancelled because another prompt's call came next.
        "prefill_queue": {"prefilling": prefilling, "prefetch_waves_cancelled":
            super::prefill_target::PREFETCH_WAVES_CANCELLED.load(std::sync::atomic::Ordering::Relaxed)},
        // Full expert-link resets (all three lanes) since startup; a client that
        // leaves never adds one (#2475).
        "link_resets": round_failure::resets(),
        // Live requests decoding at this publish (`graph_capture_stats` reads this
        // into `phases.active_decode`, alongside the shared `phases`, `exchange` and
        // `graph_instantiate_ns` groups).
        "active": decoding,
    });
    stats
}

/// The drain rule's view of every leased request: decoding ones (stalled or not) from their
/// slots, then `holders` (waiting on encodes or packed into the admission wave) at their
/// prompt. Also the slots of the decoding ones, in the same order.
fn reserve_demands<'r>(reserve: &KvReserve, requests: &'r Requests<'_>, active: &[Option<Active<'_>>],
    holders: &[(CacheLease, &Prompt)], verify_rows: usize, limit: usize)
    -> Result<(Vec<Demand<'r>>, Vec<usize>)> {
    let mut demands = Vec::new();
    let mut slots = Vec::new();
    for (slot, request) in active.iter().enumerate() {
        let Some(request) = request.as_ref().filter(|r| !r.finished) else { continue };
        let pages = requests.units(request.lease)?;
        demands.push(Demand { lease: request.reserve, held: pages.len(), pages,
            committed: requests.cache().committed_end(request.lease)? as usize, produced: request.generated,
            decoding: true, draft: None });
        slots.push(slot);
    }
    for &(lease, prepared) in holders {
        let pages = requests.units(lease)?;
        let Ok(reserved) = reserve.lease(prepared.tokens.len(), prepared.job.max_tokens, verify_rows, limit) else { continue };
        demands.push(Demand { lease: reserved, held: pages.len(), pages, committed: prepared.tokens.len(), produced: 0,
            decoding: false, draft: None });
    }
    Ok((demands, slots))
}

/// V4.1's round over the shared policy: units live in `Requests`, decoding requests in their
/// slots. An ended request finishes with `length` and is retired at once (its units return
/// before anything is granted); no lane round is in flight.
struct V41Ledger<'s, 'a, 'd, 'w, 'p, C: DraftChain<'a>> {
    /// Lease arithmetic for the holders (no counters: the driving policy keeps those).
    reserve: KvReserve,
    requests: &'s mut Requests<'a>,
    active: &'s mut [Option<Active<'a>>],
    holders: &'s [(CacheLease, &'p Prompt)],
    prefixes: &'s mut PrefixCache<'a>,
    draft: Option<&'d mut DraftRuntime<'w, 'a, C>>,
    verify_rows: usize,
    limit: usize,
    error: Option<anyhow::Error>,
}

impl<'a, C: DraftChain<'a>> V41Ledger<'_, 'a, '_, '_, '_, C> {
    fn slots(&self) -> Vec<usize> {
        (0..self.active.len()).filter(|&slot| self.active[slot].as_ref().is_some_and(|r| !r.finished)).collect()
    }
    fn fail(&mut self, error: anyhow::Error) { self.error.get_or_insert(error); }
}

impl<'a, C: DraftChain<'a>> Ledger for V41Ledger<'_, 'a, '_, '_, '_, C> {
    fn aborted(&self) -> bool { self.error.is_some() }
    fn room(&self) -> Room { self.prefixes.room() }
    fn settled(&self) -> bool { self.prefixes.settled() }
    fn demands(&self) -> (Vec<Demand<'_>>, Vec<bool>) {
        match reserve_demands(&self.reserve, self.requests, self.active, self.holders, self.verify_rows, self.limit) {
            Ok((demands, slots)) => {
                let stalled = slots.iter().map(|&slot| self.active[slot].as_ref().unwrap().stalled).collect();
                (demands, stalled)
            }
            Err(_) => (Vec::new(), Vec::new()),
        }
    }
    fn end(&mut self, index: usize) {
        if self.aborted() { return; }
        let slot = self.slots()[index];
        let mut request = self.active[slot].take().unwrap();
        request.stalled = false;
        let ended = request.end(InferenceFinishReason::Length)
            .and_then(|()| retire_request(request, self.requests, self.prefixes, self.draft.as_deref_mut()));
        if let Err(error) = ended { self.fail(error); return; }
        // Return the units to the pool now (the cache releases a retired request's units).
        if let Err(error) = self.prefixes.tick(self.requests, self.draft.as_deref_mut()) { self.fail(error); }
    }
    fn grow(&mut self, index: usize, pages: usize) -> bool {
        if self.aborted() { return false; }
        let slot = self.slots()[index];
        let lease = self.active[slot].as_ref().unwrap().lease;
        match self.prefixes.extend(self.requests, self.draft.as_deref_mut(), lease, pages * UNIT_TOKENS) {
            Ok(grown) => grown,
            Err(error) => { self.fail(error); false }
        }
    }
    fn set_stalled(&mut self, index: usize, stalled: bool) {
        let slot = self.slots()[index];
        self.active[slot].as_mut().unwrap().stalled = stalled;
    }
}

/// Plan this boundary's reservation top-ups: grow granted requests' units, stall refused ones
/// (they keep their slot and units and skip rounds), end the ones past the early-termination
/// threshold with `length`. Runs only at a drained boundary: no lane round is in flight.
#[allow(clippy::too_many_arguments)]
fn reserve_round<'a, C: DraftChain<'a>>(reserve: &mut KvReserve, requests: &mut Requests<'a>,
    active: &mut [Option<Active<'a>>], holders: &[(CacheLease, &Prompt)], prefixes: &mut PrefixCache<'a>,
    mut draft: Option<&mut DraftRuntime<'_, 'a, C>>, verify_rows: usize, limit: usize) -> Result<()> {
    // A stalled request whose client left retires now (its units and draft slot return).
    for entry in active.iter_mut() {
        if entry.as_ref().is_some_and(|r| r.stalled && r.job.events.is_closed()) {
            let mut request = entry.take().unwrap();
            request.stalled = false;
            retire_request(request, requests, prefixes, draft.as_deref_mut())?;
        }
    }
    // Every retirement so far (this boundary's and the ones above) is free before planning.
    prefixes.reclaim(requests, draft.as_deref_mut())?;
    let mut ledger = V41Ledger { reserve: KvReserve::new(reserve.config(), UNIT_TOKENS), requests, active, holders,
        prefixes, draft, verify_rows, limit, error: None };
    reserve.round(&mut ledger);
    ledger.error.map_or(Ok(()), Err)
}

/// DeepSeek V4.1 chat-template message-start control tokens (verified against official V4.1
/// tokenizers: `<｜System｜>` = 128799, `<｜User｜>` = 128803, `<｜Assistant｜>` = 128804,
/// `<｜latest_reminder｜>` = 128828).
pub(super) const V41_MESSAGE_STARTS: [&str; 4] = [
    "<｜System｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<｜latest_reminder｜>",
];

/// Load V4.1 message-start and user-header token IDs from `snapshot`.
/// `shared_by_default` stays `false` until hardware qualification (`#1389`).
pub(super) fn load_message_starts(
    snapshot: &std::path::Path,
) -> Result<crate::shared::prefix::MessageStarts> {
    crate::shared::prefix::MessageStarts::load(
        snapshot,
        &V41_MESSAGE_STARTS,
        Some(crate::shared::prefix::DEEPSEEK_USER),
        false,
    )
}

/// One planned prefill segment ending at an exclusive token frontier `<= prompt_mark`.
/// Intermediate segments (`end < prompt_mark`) stop in `CachePhase::Full`, optionally capture
/// a `SnapshotKind::Prompt` snapshot (`After::default()`), and transition to the next segment
/// via `continue_encoder` (`>= 128` remaining tokens) or `CachePhase::Full` continuation (`< 128`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct V41Segment {
    pub end: usize,
    pub capture: bool,
}

/// Plan V4.1 prefill segments for `prompt[..prefill_end]` starting from committed source
/// frontier `committed_end` (with restored replay/exact prefix length `cached <= committed_end`).
///
/// With `PREFIX_POINT_BOUNDARIES=0` (or unset, since `shared_by_default` is `false`) and
/// `prefix_point_gap == 0`, returns a single segment `[V41Segment { end: prefill_end, .. }]`
/// so prefill chunking, packing, and snapshot capture are unchanged.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_segments(
    prefix: &crate::shared::prefix::PrefixArgs,
    starts: &crate::shared::prefix::MessageStarts,
    prompt: &Prompt,
    prefill_end: usize,
    committed_end: usize,
    cached: usize,
    chunk_rows: usize,
    cache_enabled: bool,
    minimum: Option<usize>,
) -> Vec<V41Segment> {
    let final_capture = retain_prompt(prompt, cached, prefill_end, minimum);
    if committed_end >= prefill_end
        || super::scoring_frontier(&prompt.job.probe, prompt.tokens.len()).is_some()
        || prompt.job.probe.as_ref().is_some_and(|p| !p.spec.cold_steps.is_empty())
    {
        return vec![V41Segment { end: prefill_end, capture: final_capture }];
    }
    let tokens = &prompt.tokens[..prefill_end];
    let media = prompt.keys.spans();
    let cold_probe = crate::shared::probe::cold(&prompt.job.probe);
    let mut intermediate: Vec<usize> = if cache_enabled {
        let plan = prefix.plan(
            starts,
            tokens,
            committed_end,
            |_| chunk_rows.max(1),
            Some(0),
            media,
        );
        plan.points
            .into_iter()
            .map(|(_, point)| point)
            .filter(|&point| point > committed_end && point < prefill_end)
            .collect()
    } else {
        prefix
            .shared_start(tokens, starts)
            .filter(|&at| {
                prefix.prefix_points_per_request > 0
                    && at
                        >= prefix
                            .prefix_cache_min_tokens
                            .max(cuteafd_engine::prefix::SHARED_START_MIN_TOKENS)
                    && at > committed_end
                    && at < prefill_end
                    && cuteafd_engine::media::round_frontier(at, media) == at
            })
            .into_iter()
            .collect()
    };
    intermediate.sort_unstable();
    intermediate.dedup();
    let mut segments: Vec<V41Segment> = intermediate
        .into_iter()
        .map(|end| V41Segment {
            end,
            capture: cache_enabled && !cold_probe,
        })
        .collect();
    segments.push(V41Segment {
        end: prefill_end,
        capture: final_capture,
    });
    segments
}

type PackedAdmission = (Prompt, u64, CacheLease, usize,
    Option<(usize, Option<RetainedScores>)>, (Instant, Instant), Vec<V41Segment>);

fn native_coordinator_exact_cap(manifest: &serde_json::Value) -> Result<usize> {
    use crate::shared::prefill_packing::{validate_program_inventory, ProgramRows::*};
    // The projection catalogue is NativePrograms' V41_FP8_AOT manifest, not
    // generic PROGRAMS.json. Native ABI operations also have explicit roles.
    let inventory = [
        ("engram", PackedRows), ("ffn_up", PackedRows), ("ffn_down", PackedRows),
        ("main", PackedRows), ("q_a", PackedRows), ("q_b", PackedRows),
        ("kv", PackedRows), ("o_b", PackedRows), ("o_a", PackedRows),
        ("index_q", PackedRows), ("q_b_tp2", PackedRows), ("o_b_tp2", PackedRows),
        ("ffn_tp2_up", PackedRows), ("ffn_tp2_down", PackedRows),
        ("hc_project", PackedRows), ("hc_lagged", PackedRows),
        ("embedding", PackedRows), ("router", PackedRows), ("expert_input_quantizer", PackedRows),
        ("attention_ops", PackedRows), ("engram_gate", PackedRows),
        ("vocabulary_head", PackedRows), ("target_taps", PackedRows),
        ("sparse_attention", SequenceLocal), ("index_scores", SequenceLocal),
        ("index_topk", SequenceLocal), ("candidate_blocks", SequenceLocal),
        ("compressor", SequenceLocal), ("compressed_kv", SequenceLocal), ("window_kv", SequenceLocal),
    ];
    let native_ops = ["embedding", "router", "expert_input_quantizer", "attention_ops", "engram_gate",
        "vocabulary_head", "target_taps", "sparse_attention", "index_scores", "index_topk",
        "candidate_blocks", "compressor", "compressed_kv", "window_kv"];
    let mut required = manifest["projections"].as_array().context("missing native projection catalogue")?
        .iter().map(|p| p["name"].as_str().context("missing native projection name"))
        .collect::<Result<Vec<_>>>()?;
    for name in ["hc_project", "hc_lagged"] {
        ensure!(manifest[name].is_object(), "missing native program {name}");
        required.push(name);
    }
    required.extend(native_ops);
    validate_program_inventory(required, &inventory)?;
    // No native ABI route attestation exists for ANY of these owners yet.
    // Manifest scratch/capacity recipes are not arithmetic-route guarantees.
    Ok(NATIVE_COORDINATOR_EXACT_CAP)
}

const NATIVE_EXPERT_EXACT_CAP: usize = 0;
const NATIVE_COORDINATOR_EXACT_CAP: usize = 0;

fn packing_limits(mode: crate::shared::prefill_packing::PackingMode, rows: usize,
    max_context: usize, taps: Option<usize>, coordinator_cap: usize) -> crate::shared::prefill_packing::Limits {
    // Native V4.1 owners expose traffic groups, not arithmetic-route attestation.
    // Until that ABI is attested, exact packs must fail closed to singletons.
    crate::shared::prefill_packing::Limits {
        rows: if mode == crate::shared::prefill_packing::PackingMode::Exact { rows.min(coordinator_cap).min(NATIVE_EXPERT_EXACT_CAP) } else { rows },
        chunk_rows: rows, max_context, taps,
    }
}

fn packing_probe_allowed(probe: &crate::shared::probe::ProbeRef) -> bool {
    crate::shared::probe::scoring(probe).is_none()
        && probe.as_ref().is_none_or(|p| {
            p.spec.cold_steps.is_empty() && p.spec.record_rows == 0 && !p.spec.record_first
        })
}

fn packing_group_fits(chunks: &[(usize, usize)], limits: &crate::shared::prefill_packing::Limits,
    concurrency: usize) -> bool {
    (1..=cuteafd_core::V41_MAX_REQUESTS).contains(&concurrency)
        && chunks.len() <= concurrency && crate::shared::prefill_packing::plan(chunks, limits).is_ok()
}

fn pending_prefix_hit(prompt: &[u32], earlier: &[u32]) -> bool {
    !earlier.is_empty() && prompt.starts_with(earlier)
}

#[derive(Clone, Copy)]
struct PrefixDonor<'a> {
    prompt: &'a Prompt,
    /// Remaining planned segments (`None` falls back to whole `prompt_mark` when `retain_prompt` holds).
    segments: Option<&'a [V41Segment]>,
}

impl<'a> From<&'a Prompt> for PrefixDonor<'a> {
    fn from(prompt: &'a Prompt) -> Self {
        Self { prompt, segments: None }
    }
}

impl<'a> From<(&'a Prompt, &'a [V41Segment])> for PrefixDonor<'a> {
    fn from((prompt, segments): (&'a Prompt, &'a [V41Segment])) -> Self {
        Self { prompt, segments: Some(segments) }
    }
}

/// Defer text only behind another text prompt that will publish a snapshot covering a prefix
/// of `prepared` deeper than `existing_resume`.
/// The shared prompt retains span identities after encode jobs are dropped.
fn prefix_deferred_with_resume<'a, D: Into<PrefixDonor<'a>>>(
    prepared: &Prompt,
    earlier: impl Iterator<Item = D>,
    existing_resume: usize,
    minimum: Option<usize>,
) -> bool {
    if minimum.is_none()
        || !prepared.keys.spans().is_empty()
        || crate::shared::probe::cold(&prepared.job.probe)
    {
        return false;
    }
    let target = &prepared.tokens[..prompt_mark(prepared, minimum)];
    earlier.into_iter().any(|donor| {
        let donor = donor.into();
        if !donor.prompt.keys.spans().is_empty() {
            return false;
        }
        if let Some(segments) = donor.segments {
            segments.iter().any(|seg| {
                seg.capture
                    && seg.end > existing_resume
                    && seg.end <= donor.prompt.tokens.len()
                    && pending_prefix_hit(target, &donor.prompt.tokens[..seg.end])
            })
        } else {
            let end = prompt_mark(donor.prompt, minimum);
            end > existing_resume
                && retain_prompt(donor.prompt, 0, end, minimum)
                && pending_prefix_hit(target, &donor.prompt.tokens[..end])
        }
    })
}

/// Defer text only behind another text prompt that will publish a snapshot.
/// The shared prompt retains span identities after encode jobs are dropped.
fn prefix_deferred<'a, D: Into<PrefixDonor<'a>>>(
    prepared: &Prompt,
    earlier: impl Iterator<Item = D>,
    minimum: Option<usize>,
) -> bool {
    prefix_deferred_with_resume(prepared, earlier, 0, minimum)
}

/// Every `prefix_waiters` entry is blocked on an in-flight donor. Waking the
/// lanes for them spins `independent::run` at round 0 with no work done: lane 0
/// stops with `StopReason::Admission` before executing a decode step, `serve`
/// re-runs admission, pops the waiter, sees the donor still in `prefills`,
/// pushes it back and re-enters the round — tens of thousands of times until
/// the donor's decode debt drains.
fn prefix_waiters_blocked<'a, D: Copy + Into<PrefixDonor<'a>>>(
    waiters: &std::collections::VecDeque<admission::Prepared>,
    donors: &[D],
    minimum: Option<usize>,
) -> bool {
    !waiters.is_empty()
        && waiters
            .iter()
            .all(|waiter| prefix_deferred(&waiter.request, donors.iter().copied(), minimum))
}

/// The `Wake`'s host-side pending flag: an image backlog with a free encoder
/// slot, or a `prefix_waiter` that is admissible now. A waiter blocked on a
/// donor still in `prefills` is NOT pending: it must not stop lane 0 at round 0.
fn host_pending<'a, D: Copy + Into<PrefixDonor<'a>>>(
    media_full: bool,
    media_backlog: bool,
    waiters: &std::collections::VecDeque<admission::Prepared>,
    donors: &[D],
    minimum: Option<usize>,
) -> bool {
    (!media_full && media_backlog)
        || (!waiters.is_empty() && !prefix_waiters_blocked(waiters, donors, minimum))
}

fn prompt_minimum(prefixes: &PrefixCache<'_>) -> Option<usize> {
    let cache = prefixes.engine();
    cache.enabled().then(|| cache.min_tokens().max(1))
}

/// Admission, CED replay, packing and capture must agree on the committed
/// frontier. Keep the full prompt for reservations, usage and generation.
fn prompt_mark(prompt: &Prompt, minimum: Option<usize>) -> usize {
    let len = prompt.tokens.len();
    if minimum.is_none_or(|min| len <= min) || crate::shared::probe::cold(&prompt.job.probe)
        || prompt.job.probe.as_ref().is_some_and(|p| p.spec.prompt_ids.is_some() || !p.spec.cold_steps.is_empty()) {
        return len;
    }
    prompt.job.prefix_cache_source.prompt_mark(len)
}

fn retain_prompt(prompt: &Prompt, cached: usize, end: usize, minimum: Option<usize>) -> bool {
    cached < end && minimum.is_some_and(|min| end >= min)
        && !crate::shared::probe::cold(&prompt.job.probe)
}

/// Only cold, whole-unit text prompts pack in this phase. Prefix continuations,
/// media and scoring retain their ordinary prefill transaction.
/// A pack candidate carries its prompt, lease and whether it restored a prefix.
type PackMember<'p> = (&'p Prompt, CacheLease, bool);

#[allow(clippy::too_many_arguments)]
fn prefill_packed_admissions<'w, 'a, P: ServingTarget<'w, 'a>>(
    lib: &'a NativeLibrary, runtime: &tokio::runtime::Runtime, requests: &mut Requests<'a>,
    prefill: &mut super::prefill_target::PrefillSlots<'a, P>, admitted: &[PackMember<'_>],
    args: &crate::cli::NativeServeArgs, mut draft: Option<&mut DraftRuntime<'w, 'a, P::Chain>>,
    prefixes: &mut PrefixCache<'a>,
    turn: Option<&crate::shared::gpu_turn::SchedulerMedia<'_>>,
) -> Result<std::collections::BTreeMap<usize, Result<RetainedScores>>> {
    use crate::shared::prefill_packing;
    let mut out = std::collections::BTreeMap::new();
    let limits = packing_limits(args.prefill_packing, args.prefill_batch_tokens as usize,
        args.max_context_tokens as usize, draft.as_ref().map(|d| d.prefill_tap_capacity()), NATIVE_COORDINATOR_EXACT_CAP);
    let eligible: Vec<_> = admitted.iter().enumerate().filter_map(|(i, &(prepared, lease, hit))| {
        (!hit && prepared.keys.spans().is_empty() && !prepared.tokens.is_empty()
            && prepared.tokens.len() <= limits.chunk_rows
            && packing_probe_allowed(&prepared.job.probe)
            && !prepared.job.events.is_closed()
            && requests.cache().committed_end(lease).ok() == Some(0)).then_some(i)
    }).collect();
    let minimum = prompt_minimum(prefixes);
    let chunks: Vec<_> = eligible.iter().map(|&i| (0, prompt_mark(admitted[i].0, minimum))).collect();
    for range in prefill_packing::groups(eligible.len(), |range|
        packing_group_fits(&chunks[range], &limits, prefill.prompt_suffixes.len())) {
        if range.len() == 1 { continue; }
        if let Some(turn) = turn { turn.offer(|| Ok(()))?; }
        let indices = &eligible[range.clone()];
        stall::tick();
        let segments = prefill_packing::plan(&chunks[range], &limits)?;
        let members: Vec<_> = indices.iter().map(|&i| {
            let (prompt, lease, _) = admitted[i];
            (lease, &prompt.tokens[..prompt_mark(prompt, minimum)])
        }).collect();
        let result = (|| -> Result<Vec<RetainedScores>> {
            prefill_hold(&mut || prefixes.prefill_hold());
            for (_, transport) in &mut prefill.slots { P::begin_request(transport)?; }
            for &(lease, tokens) in &members { requests.begin_encoder(lease, tokens.len() as u64)?; }
            let mut suffix = P::new_packed_suffix(&prefill.packed_suffix, &segments)?;
            let mut link = P::take_link(&mut prefill.slots[0].1)?;
            // SAFETY: all member leases and slot/suffix storage remain exclusive until drained.
            let encoded = runtime.block_on(unsafe { P::packed_encoder_unit(prefill.slots.iter_mut()
                .map(|(pass, transport)| (pass, transport)).collect(), &mut link, requests, &members, &mut suffix) });
            P::restore_link(&mut prefill.slots[0].1, link)?;
            encoded?;
            stall::tick();
            let work = members.iter().map(|&(lease, tokens)| {
                let start = requests.begin_decoder_replay(lease)?;
                Ok(crate::families::deepseek_v41::v41_backbone_cache::CacheWork { lease,
                    tokens: (tokens.len() as u64 - start) as u32, kind: ExpertV2SourceKind::Prefill })
            }).collect::<Result<Vec<_>>>()?;
            let accepted: Vec<_> = work.iter().map(|w| w.tokens).collect();
            let mut end = 0;
            let selected: Vec<_> = accepted.iter().map(|&rows| { end += rows as usize; end - 1 }).collect();
            let mut batch = requests.prepare_replay(&work)?;
            let (pass, transport) = prefill.slot0();
            let replay = (|| -> Result<Vec<RetainedScores>> {
                // SAFETY: packed suffix is the exact concatenation of each lease's replay rows.
                let bytes = runtime.block_on(unsafe { pass.prefill_logits(lib, requests, &mut batch,
                    transport, &selected, Some(&suffix)) })?;
                ensure!(bytes.len() == members.len() * scores::ROW_BYTES, "packed head extent differs");
                let scores = bytes.chunks_exact(scores::ROW_BYTES).map(|row|
                    RetainedScores::new(VOCAB, row.to_vec())).collect::<Result<Vec<_>>>()?;
                runtime.block_on(pass.commit_step(requests, &mut batch, draft.as_deref_mut(), &accepted, Step::Prefill))?;
                stall::tick();
                Ok(scores)
            })();
            finish_pass(lib, replay, || pass.discard(&mut batch))
        })();
        if record_packed_group(lib, indices, result, &mut out)?.is_break() {
            // Leave later groups untouched until recover_packed resets the links.
            break;
        }
        report_packed(admitted, indices, &out, minimum);
    }
    Ok(out)
}

/// Ends a pass outside the lanes' rounds: a failed one is discarded and keeps its error. After an unproven drain nothing is
/// discarded, and a discard that fails is one: its restart is what shows that the pass's device work is complete.
pub(super) fn finish_pass<T>(lib: &NativeLibrary, pass: Result<T>, discard: impl FnOnce() -> Result<()>) -> Result<T> {
    let result = lanes::check_drain(lib, pass).map_err(|error|
        finish_decode_pass(Err(error), discard).expect_err("cleanup preserves the pass's error"));
    lanes::check_drain(lib, result)
}

fn record_packed_group(lib: &NativeLibrary, indices: &[usize], result: Result<Vec<RetainedScores>>,
    out: &mut std::collections::BTreeMap<usize, Result<RetainedScores>>) -> Result<std::ops::ControlFlow<()>> {
    use crate::shared::prefill_packing;
    // Check encoder and replay failures before member_outcomes erases typed errors.
    let completion = match lanes::check_drain(lib, result) {
        Err(error) if error.is::<lanes::UnprovenDrain>() => return Err(error),
        Err(error) => Err(error),
        Ok(scores) => {
            let mut scores = scores.into_iter();
            prefill_packing::finish_members(indices.len(), |_| scores.next()
                .context("missing packed member scores"), &mut |member, scores| {
                    // A member whose client left keeps its scores too: its own chunk
                    // answers it (slot_prefill::chunk) after the pass drained.
                    out.insert(indices[member], Ok(scores));
                    Ok(Ok(()))
                })
        }
    };
    let mut next = std::ops::ControlFlow::Continue(());
    for (&i, result) in indices.iter().zip(prefill_packing::member_outcomes(indices.len(), completion)) {
        if let Err(error) = result {
            out.insert(i, Err(error));
            next = std::ops::ControlFlow::Break(());
        }
    }
    Ok(next)
}

/// Reports a packed pass of the prompts `indices` to the probe of each it left scores for: one
/// prefill step, with the rows of them all.
fn report_packed(admitted: &[PackMember<'_>], indices: &[usize],
    out: &std::collections::BTreeMap<usize, Result<RetainedScores>>, minimum: Option<usize>) {
    let step_rows = indices.iter().map(|&i| prompt_mark(admitted[i].0, minimum)).sum();
    for i in indices.iter().filter(|&i| matches!(out.get(i), Some(Ok(_)))) {
        crate::shared::probe::prefill_step(&admitted[*i].0.job.probe, step_rows);
    }
}

/// Hardware-only contract check using the serving packer and ordinary singleton prefill.
#[cfg(test)]
pub fn exercise_packed_prefill<'w, 'a: 'w>(
    lib: &'a NativeLibrary, runtime: &tokio::runtime::Runtime, requests: &mut Requests<'a>,
    prefill: &mut super::prefill_target::PrefillSlots<'a,
        crate::families::deepseek_v41::v41_target_pass::DistributedTargetPass<'w, 'a>>,
    args: &crate::cli::NativeServeArgs, samples: &[(&cuteafd_bench::reference::Window, usize)],
    mut draft: Option<&mut DraftRuntime<'w, 'a,
        crate::families::deepseek_v41::v41_experts::dspark::DistributedDsparkChain<'w, 'a>>>,
) -> Result<Vec<(cuteafd_api::openai::probe::ProbeRow, cuteafd_api::openai::probe::ProbeRow)>> {
    type P<'w, 'a> = crate::families::deepseek_v41::v41_target_pass::DistributedTargetPass<'w, 'a>;
    ensure!(samples.iter().all(|(_, position)| *position > 128),
        "packed hardware check must exercise nonzero CED replay starts");
    let prompts: Vec<_> = samples.iter().map(|(window, position)| &window.tokens[..*position]).collect();
    let mut prefixes = PrefixCache::disabled();
    let mut receivers = Vec::new();
    let mut admitted = Vec::new();
    for (slot, &tokens) in prompts.iter().enumerate() {
        let id = 96000 + slot as u64;
        let lease = requests.admit(slot, id)?;
        if let Some(draft) = draft.as_deref_mut() { draft.admit(id)?; }
        let (job, receive) = crate::shared::qwen::scheduler::testing::native_request("", 1);
        receivers.push(receive);
        let (request, _, _) = admission::prepare(job, tokens.to_vec(), Default::default())?;
        admitted.push((request, id, lease, slot));
    }
    let members: Vec<PackMember<'_>> = admitted.iter().map(|(prepared, _, lease, ..)| (prepared, *lease, false)).collect();
    let mut packed = prefill_packed_admissions::<P>(lib, runtime, requests, prefill,
        &members, args, draft.as_deref_mut(), &mut prefixes, None)?;
    drop(members);
    ensure!(packed.len() == prompts.len(), "hardware check did not actually pack every prompt");
    for (_, id, lease, _) in &admitted {
        requests.release_if_present(*lease)?;
        if let Some(draft) = draft.as_deref_mut() { draft.release(*id)?; }
    }
    let mut agree = 0;
    let mut kl_sum = 0.0;
    let mut reference_rows = Vec::new();
    for (member, (prepared, id, _, slot)) in admitted.into_iter().enumerate() {
        let lease = requests.admit(slot, id)?;
        if let Some(draft) = draft.as_deref_mut() { draft.admit(id)?; }
        let alone = super::prefill(lib, runtime, requests, prefill, None, lease, &prepared.tokens,
            super::PrefillShape::from_args(args), &prepared.job, draft.as_deref_mut(), &mut || Ok(()), None)?;
        let packed = packed.remove(&member).context("missing packed hardware result")??;
        let (a, b) = (alone.logits()?, packed.logits()?);
        ensure!(a.iter().chain(&b).all(|x| x.is_finite()), "nonfinite packed comparison");
        let (window, position) = samples[member];
        let wanted = window.want().remove(&position).context("missing published reference position")?;
        reference_rows.push((cuteafd_api::openai::probe::summarize(position, &b, 1, &wanted),
            cuteafd_api::openai::probe::summarize(position, &a, 1, &wanted)));
        let log_probs = |values: &[f32]| {
            let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let norm = values.iter().map(|&v| (v as f64 - max).exp()).sum::<f64>().ln() + max;
            values.iter().map(|&v| v as f64 - norm).collect::<Vec<_>>()
        };
        let (a, b) = (log_probs(&a), log_probs(&b));
        let kl = a.iter().zip(&b).map(|(&a, &b)| a.exp() * (a - b)).sum::<f64>();
        let same = alone.select(None)? == packed.select(None)?;
        eprintln!("V4.1 packed/singleton informational member={member} window={} rows={} KL={kl:.8} top1={same}", window.id, prepared.tokens.len());
        kl_sum += kl;
        agree += usize::from(same);
        requests.release_if_present(lease)?;
        if let Some(draft) = draft.as_deref_mut() { draft.release(id)?; }
    }
    let top1 = agree as f64 / prompts.len() as f64;
    eprintln!("V4.1 packed/singleton informational {} prompts: mean KL={:.8} top1={top1:.6}", prompts.len(), kl_sum / prompts.len() as f64);
    Ok(reference_rows)
}


/// An admitted prompt waiting in the decode-share queue: everything its
/// admission produced, kept until it joins the running requests.
pub(super) struct Waiting<'a> {
    prepared: Prompt,
    id: u64,
    lease: CacheLease,
    /// Prompt rows its restored prefix covered, and that prefix's retained
    /// logits (a whole-prompt hit selects from them without a call).
    cached: usize,
    hit_scores: Option<RetainedScores>,
    ticket: console::Ticket,
    constraint: Option<crate::shared::constraints::State<'a>>,
    decoder: cuteafd_loader_io::StreamingTokenDecoder,
    /// Scores at the packed frontier. A generation marker may still follow.
    packed: Option<Result<RetainedScores>>,
    /// Its KV reservation's bounds; it joins the running requests with them.
    reserve: Lease,
    /// Planned prefill segments (`segments.last()` ends at `prompt_mark`).
    segments: Vec<V41Segment>,
    /// Next uncompleted segment index in `segments`.
    segment_index: usize,
}
impl Waiting<'_> {
    fn as_donor(&self) -> PrefixDonor<'_> {
        PrefixDonor {
            prompt: &self.prepared,
            segments: Some(&self.segments[self.segment_index..]),
        }
    }
}
type QueuedPrompt<'a, S> = slot_prefill::Queued<Waiting<'a>, super::prefill_target::V41Prefill<S>>;

/// The serve loop's side of a round chunk (`slot_prefill::Host`): every borrow the
/// previous admission wave held while prefilling.
struct Round<'r, 'w, 'a, P: ServingTarget<'w, 'a>> {
    lib: &'a NativeLibrary,
    args: &'r crate::cli::NativeServeArgs,
    runtime: &'r tokio::runtime::Runtime,
    first: &'r mut P,
    first_transport: &'r mut P::Transport,
    /// The second decode lane's link, absent with one resolved lane.
    second_transport: Option<&'r mut P::Transport>,
    requests: &'r mut Requests<'a>,
    prefill: &'r mut super::prefill_target::PrefillSlots<'a, P>,
    draft: Option<&'r mut DraftRuntime<'w, 'a, P::Chain>>,
    prefixes: &'r mut PrefixCache<'a>,
    times: &'r mut super::prefill_target::V41PrefillTimes,
    active: &'r mut [Option<Active<'a>>],
    fatal_admission: &'r mut Option<mpsc::UnboundedSender<Result<InferenceChunk, cuteafd_api::openai::NativeFailure>>>,
    /// `--decode-share 0`: whole prompts (`run_to_end`), never interleaved.
    whole: bool,
    /// Shared paired-RTX turn offered between prefill chunks/units.
    turn: &'r crate::shared::gpu_turn::SchedulerMedia<'r>,
}

impl<'w, 'a, P: ServingTarget<'w, 'a>> Round<'_, 'w, 'a, P> {
    /// Release a leaving prompt's KV lease and draft slot; a release error is
    /// logged, never fatal (RV3-5).
    fn release(&mut self, lease: CacheLease, id: u64) {
        round_failure::release_admission(&mut *self.requests, self.draft.as_deref_mut(), lease, id);
    }

    /// Capture an intermediate segment's snapshot (`CachePhase::Full` boundary) and prepare
    /// the request for the following segment (`continue_encoder` + draft reset when the next
    /// segment covers a full 128-row decoder window, else `CachePhase::Full` continuation).
    fn finish_intermediate_segment(
        &mut self,
        waiting: &mut Waiting<'a>,
        seg: V41Segment,
        next_end: usize,
    ) -> Result<()> {
        if seg.capture {
            let Prompt { job, keys: image_keys, .. } = &waiting.prepared;
            self.prefixes.capture_session(job.usage.as_ref().map(|u| u.session_id().to_owned()));
            let draft_request = draft_id(&self.draft, waiting.id);
            if let Err(error) = self.prefixes.retain_point(
                self.requests,
                self.draft.as_deref_mut(),
                &image_keys.tokens()[..seg.end],
                image_keys.spans(),
                waiting.lease,
                draft_request,
            ) {
                if error.is::<lanes::UnprovenDrain>() {
                    return Err(error);
                }
                tracing::warn!(
                    point = seg.end,
                    %error,
                    "intermediate prompt prefix point was not retained"
                );
            }
        }
        waiting.segment_index += 1;
        if next_end - seg.end >= 128 {
            self.requests.continue_encoder(waiting.lease, next_end as u64)?;
            if let Some(draft) = self.draft.as_deref_mut() {
                draft.reset_for_encoder(waiting.id)?;
            }
        }
        Ok(())
    }
}

impl<'w, 'a, P: ServingTarget<'w, 'a>> slot_prefill::Host<Waiting<'a>, super::prefill_target::V41Prefill<P::Suffix>>
    for Round<'_, 'w, 'a, P> {
    type Output = RetainedScores;
    fn run(&mut self, waiting: &mut Waiting<'a>, cursor: &mut super::prefill_target::V41Prefill<P::Suffix>, tail: bool)
        -> Result<Option<RetainedScores>> {
        if tail {
            let end = waiting.prepared.tokens.len();
            let (job, prompt, lease) = (&waiting.prepared.job, &waiting.prepared.tokens[..end], waiting.lease);
            for (_, transport) in self.prefill.slots.iter_mut() { P::begin_request(transport)?; }
            let prefixes = &mut *self.prefixes;
            let mut hold = || prefixes.prefill_hold();
            if self.whole || job.probe.as_ref().is_some_and(|probe| !probe.spec.cold_steps.is_empty()) {
                ensure!(cursor.at_start(), "a whole prefill resumed mid-prompt");
                return super::prefill(self.lib, self.runtime, self.requests, &mut *self.prefill,
                    Some((&mut *self.first, &mut *self.first_transport)), lease, prompt,
                    super::PrefillShape::from_args(self.args), job, self.draft.as_deref_mut(), &mut hold,
                    Some(self.turn)).map(Some);
            }
            let shape = super::PrefillShape::from_args(self.args);
            let mut step = super::prefill_target::V41PrefillStep { lib: self.lib, runtime: self.runtime,
                requests: &mut *self.requests, lease, tokens: prompt, chunk_rows: shape.rows, waves: shape.waves,
                prefill: &mut *self.prefill, job, draft: self.draft.as_deref_mut(), hold: &mut hold,
                times: &mut *self.times, interleaved: true, last_inline_replay: None, turn: Some(self.turn) };
            return queue::advance(&mut step, cursor, false);
        }
        // `slot_prefill::chunk` already answered a stored packed result and a client
        // that left; this prompt's next call runs now.
        let first_call = cursor.at_start() && waiting.segment_index == 0;
        let score_end = prompt_mark(&waiting.prepared, prompt_minimum(self.prefixes));
        // A scoring probe scores before anything else (it never packs) and
        // always ends its request (`ScoringDone`).
        if let Some(from) = super::scoring_frontier(&waiting.prepared.job.probe, score_end).filter(|_| first_call) {
            for (_, transport) in self.prefill.slots.iter_mut() { P::begin_request(transport)?; }
            let prefixes = &mut *self.prefixes;
            super::score(self.lib, self.runtime, self.requests, (&mut *self.first, &mut *self.first_transport),
                &mut *self.prefill, waiting.lease, &waiting.prepared.tokens[..score_end], from,
                waiting.hit_scores.take(), super::PrefillShape::from_args(self.args), &waiting.prepared.job,
                self.draft.as_deref_mut(), &mut || prefixes.prefill_hold(), Some(self.turn))?;
        }
        let seg = waiting.segments[waiting.segment_index];
        for (_, transport) in self.prefill.slots.iter_mut() { P::begin_request(transport)?; }
        if waiting.cached == seg.end && waiting.segment_index + 1 == waiting.segments.len() {
            return waiting.hit_scores.take().context("exact prefix has no logits").map(Some);
        }
        // Cold-step probes keep their whole decode-shaped replay in one chunk.
        let whole_mode = self.whole
            || waiting.prepared.job.probe.as_ref().is_some_and(|probe| !probe.spec.cold_steps.is_empty());
        if whole_mode {
            ensure!(cursor.at_start(), "a whole prefill resumed mid-prompt");
            loop {
                let seg = waiting.segments[waiting.segment_index];
                let scores = {
                    let prefixes = &mut *self.prefixes;
                    let mut hold = || prefixes.prefill_hold();
                    super::prefill(
                        self.lib, self.runtime, self.requests, &mut *self.prefill,
                        Some((&mut *self.first, &mut *self.first_transport)), waiting.lease,
                        &waiting.prepared.tokens[..seg.end],
                        super::PrefillShape::from_args(self.args), &waiting.prepared.job,
                        self.draft.as_deref_mut(), &mut hold, Some(self.turn),
                    )?
                };
                if waiting.segment_index + 1 == waiting.segments.len() {
                    return Ok(Some(scores));
                }
                let next_end = waiting.segments[waiting.segment_index + 1].end;
                self.finish_intermediate_segment(waiting, seg, next_end)?;
                ensure!(!waiting.prepared.job.events.is_closed(), super::ClientGone);
                for (_, transport) in self.prefill.slots.iter_mut() { P::begin_request(transport)?; }
            }
        }
        let shape = super::PrefillShape::from_args(self.args);
        let outcome = {
            let prefixes = &mut *self.prefixes;
            let mut hold = || prefixes.prefill_hold();
            let mut step = super::prefill_target::V41PrefillStep {
                lib: self.lib, runtime: self.runtime,
                requests: &mut *self.requests, lease: waiting.lease,
                tokens: &waiting.prepared.tokens[..seg.end], chunk_rows: shape.rows, waves: shape.waves,
                prefill: &mut *self.prefill, job: &waiting.prepared.job, draft: self.draft.as_deref_mut(),
                hold: &mut hold, times: &mut *self.times, interleaved: true,
                last_inline_replay: None, turn: Some(self.turn),
            };
            queue::advance(&mut step, cursor, false)?
        };
        let Some(scores) = outcome else { return Ok(None); };
        if waiting.segment_index + 1 == waiting.segments.len() {
            return Ok(Some(scores));
        }
        let next_end = waiting.segments[waiting.segment_index + 1].end;
        *cursor = super::prefill_target::V41Prefill::new();
        self.finish_intermediate_segment(waiting, seg, next_end)?;
        Ok(None)
    }

    fn finish_prefill(&mut self, waiting: &mut Waiting<'a>, scores: &RetainedScores) -> Result<slot_prefill::AfterMark> {
        let minimum = prompt_minimum(self.prefixes);
        let end = prompt_mark(&waiting.prepared, minimum);
        let Prompt { job, tokens: prompt, keys: image_keys } = &waiting.prepared;
        let (cached, id, lease) = (waiting.cached, waiting.id, waiting.lease);
        if retain_prompt(&waiting.prepared, cached, end, minimum) {
            self.prefixes.capture_session(job.usage.as_ref().map(|u| u.session_id().to_owned()));
            let draft_request = draft_id(&self.draft, id);
            if let Err(error) = self.prefixes.retain(self.requests, self.draft.as_deref_mut(), SnapshotKind::Prompt,
                &image_keys.tokens()[..end], image_keys.spans(), scores, lease, draft_request) {
                if error.is::<lanes::UnprovenDrain>() { return Err(error); }
                tracing::warn!(%error, "prompt prefix was not retained");
            }
        }
        if end == prompt.len() { return Ok(slot_prefill::AfterMark::Admit); }
        // Retry and cold paths both run the final control token from the same
        // committed state. Only its scores may be sampled or reported.
        Ok(slot_prefill::AfterMark::Continue)
    }

    fn admit(&mut self, slot: usize, waiting: Waiting<'a>, scores: RetainedScores) -> Result<()> {
        let Waiting { prepared, id, lease, cached, ticket, mut constraint, decoder, reserve, segments, segment_index, .. } = waiting;
        let Prompt { job, tokens: prompt, .. } = &prepared;
        let events = job.events.clone();
        let result = (|| -> Result<(u32, Option<RetainedScores>)> {
            self.requests.record_state(lease, &job.probe, "prompt")?;
            if crate::shared::probe::wants_first(&job.probe) {
                crate::shared::probe::host_row(&job.probe, prompt.len(), &scores.logits()?);
            }
            tracing::debug!(request_id=id, prompt_tokens=prompt.len(), cached_tokens=cached, "native prefix admission");
            let grammar_mask = constraint.as_mut().map(|state| state.mask()).transpose()?.flatten();
            let mask = job.stop_policy().apply_logit_mask_cow(grammar_mask, VOCAB, &[1], 0);
            // The first generated token is emitted-token index 0.
            Ok((scores.sample(mask.as_deref(), job.sampling, 0)?, Some(scores)))
        })();
        let (anchor, next_after_commit) = match result {
            Ok(value) => value,
            Err(error) => {
                let reset = round_failure::needs_reset(&error);
                slot_prefill::Host::<_, super::prefill_target::V41Prefill<P::Suffix>>::fail(self,
                    Waiting { prepared, id, lease,
                        cached, hit_scores: None, ticket, constraint, decoder, packed: None, reserve,
                        segments, segment_index }, error)?;
                return if reset { self.reset_links() } else { Ok(()) };
            }
        };
        let Prompt { job, tokens: prompt, keys: image_keys } = prepared;
        // The lane it was announced on at admission (queued prompts count in `loads`).
        let lane = ticket.lane();
        let loop_abort = self.args.loop_abort.config().guard(job.finish_detail.clone(), id);
        let mut request = Active { constraint, ticket, lease, job, decoder, anchor, generated: 0, buffered: 0,
            finished: false, cacheable: false, failed: false, tokens: prompt, image_keys, next_after_commit,
            reserve, stalled: false, loop_abort };
        request.ticket.first(request.anchor);
        if let Err(error) = request.emit(&[request.anchor]) {
            request.failed = !request.job.events.is_closed();
            let _ = events.send(Err(format!("{error:#}").into()));
            request.finished = true;
        }
        self.active[slot] = Some(request);
        Ok(())
    }

    fn fail(&mut self, waiting: Waiting<'a>, error: anyhow::Error) -> Result<()> {
        let Waiting { prepared, id, lease, mut ticket, .. } = waiting;
        let events = &prepared.job.events;
        if error.is::<lanes::UnprovenDrain>() || self.lib.is_quarantined_after_failed_drain() {
            *self.fatal_admission = Some(events.clone());
            return Err(error);
        }
        if error.downcast_ref::<super::ScoringDone>().is_some() {
            ticket.finishing();
            ticket.done(0);
            self.release(lease, id);
            return Ok(());
        }
        // Other completed requests retain their caches.
        let failure = error.downcast_ref::<cuteafd_api::openai::NativeFailure>()
            .cloned().unwrap_or_else(|| format!("{error:#}").into());
        let _ = events.send(Err(failure));
        if events.is_closed() { ticket.cancel() } else { ticket.fail(0) }
        tracing::warn!(%error, "native request admission failed");
        self.release(lease, id);
        Ok(())
    }

    fn reset_links(&mut self) -> Result<()> {
        round_failure::count_reset();
        P::reset_connections(self.first_transport)?;
        if let Some(second) = self.second_transport.as_deref_mut() { P::reset_connections(second)?; }
        for (_, transport) in self.prefill.slots.iter_mut() { P::reset_connections(transport)?; }
        Ok(())
    }

    fn check_client(&self, waiting: &Waiting<'a>) -> Result<()> {
        ensure!(!waiting.prepared.job.events.is_closed(), super::ClientGone);
        Ok(())
    }
    fn needs_reset(&self, error: &anyhow::Error) -> bool { round_failure::needs_reset(error) }
    fn progress(&self) { stall::tick(); }
    fn check_drain<R>(&self, result: Result<R>) -> Result<R> { lanes::check_drain(self.lib, result) }

    fn take_stored(&mut self, waiting: &mut Waiting<'a>) -> Option<Result<RetainedScores>> { waiting.packed.take() }

    fn mark_recovered(&mut self, waiting: &mut Waiting<'a>) -> bool {
        round_failure::mark_recovered(&mut waiting.packed)
    }

    fn rest(&self) -> super::prefill_target::V41Prefill<P::Suffix> { super::prefill_target::V41Prefill::new() }
}

/// Before a round's first chunk: pack the queued cold whole-unit text
/// prompts no call has touched yet, as the admission wave did (share 0: the
/// queue then holds exactly that wave). Members keep their scores until
/// their own chunk completes them; the round recovers a failed group's links
/// before any chunk runs (`slot_prefill::recover_packed`).
#[allow(clippy::too_many_arguments)]
fn pack_waiting<'w, 'a, P: ServingTarget<'w, 'a>>(lib: &'a NativeLibrary, runtime: &tokio::runtime::Runtime,
    requests: &mut Requests<'a>, prefill: &mut super::prefill_target::PrefillSlots<'a, P>,
    waiting: &mut crate::shared::prefill_share::PrefillQueue<QueuedPrompt<'a, P::Suffix>>,
    args: &crate::cli::NativeServeArgs, draft: Option<&mut DraftRuntime<'w, 'a, P::Chain>>,
    prefixes: &mut PrefixCache<'a>, whole: bool,
    turn: &crate::shared::gpu_turn::SchedulerMedia<'_>) -> Result<()> {
    // The untouched single-segment prompts, in queue order (with share 0, the admission wave).
    // Prompts with intermediate snapshot cuts (`segments.len() > 1`) skip whole-prompt packing
    // so they stop and capture cleanly at each planned boundary.
    let fresh = |entry: &QueuedPrompt<'a, P::Suffix>| entry.cursor.at_start()
        && entry.request().is_some_and(|w| w.packed.is_none() && w.segment_index == 0 && w.segments.len() == 1);
    let members: Vec<PackMember<'_>> = waiting.iter().filter(|entry| fresh(entry)).map(|entry| {
        let w = entry.request().expect("queued prompts hold their request");
        (&w.prepared, w.lease, w.cached > 0)
    }).collect();
    if members.len() < 2 { return Ok(()); }
    if !whole {
        // Prompts mid-prefill may hold encoder prefetch waves in the pinned staging.
        let cancelled = requests.cancel_foreign_prefetch(members[0].1);
        super::prefill_target::PREFETCH_WAVES_CANCELLED.fetch_add(cancelled as u64, std::sync::atomic::Ordering::Relaxed);
    }
    let mut packed = prefill_packed_admissions::<P>(lib, runtime, requests, prefill, &members, args, draft, prefixes, Some(turn))?;
    drop(members);
    for (member, entry) in waiting.iter_mut().filter(|entry| fresh(entry)).enumerate() {
        if let Some(scores) = packed.remove(&member) {
            entry.request.as_mut().expect("queued prompts hold their request").packed = Some(scores);
        }
    }
    Ok(())
}

fn prepare_round<'w, 'a, P: ServingTarget<'w, 'a>>(round: &mut Round<'_, 'w, 'a, P>,
    waiting: &mut crate::shared::prefill_share::PrefillQueue<QueuedPrompt<'a, P::Suffix>>) -> Result<()> {
    pack_waiting::<P>(round.lib, round.runtime, round.requests, round.prefill, waiting,
        round.args, round.draft.as_deref_mut(), round.prefixes, round.whole, round.turn)
}

fn finish_startup<P>(decode_share: &crate::shared::prefill_share::DecodeShareArgs,
    ready: impl FnOnce() -> Result<()>) -> Result<crate::shared::prefill_share::PrefillQueue<P>> {
    let prefills = decode_share.queue::<P>()?;
    ready()?;
    Ok(prefills)
}

/// Serve until the request channel closes: admitted prompts wait in the decode-share
/// queue (`--decode-share`) and prefill in rounds between decode rounds.
#[allow(clippy::too_many_arguments)]
pub(super) fn serve<'w, 'a, P: ServingTarget<'w, 'a>>(lib: &'a NativeLibrary, args: &crate::cli::NativeServeArgs,
    runtime: &tokio::runtime::Runtime, receive: &mut mpsc::Receiver<NativeRequest>,
    first: &mut P, mut second: Option<&mut P>,
    requests: &mut Requests<'a>, first_transport: &mut P::Transport,
    mut second_transport: Option<&mut P::Transport>, prefill_slots: &mut super::prefill_target::PrefillSlots<'a, P>,
    mut draft: Option<&mut DraftRuntime<'w, 'a, P::Chain>>,
    vision: &mut crate::families::deepseek_v41::v41_vision_encoder::Encoder,
    stats: std::sync::Arc<std::sync::Mutex<serde_json::Value>>,
    mut prefixes: PrefixCache<'a>,
    ready: impl FnOnce() -> Result<()>,
) -> Result<()> {
    if args.prefill_packing == crate::shared::prefill_packing::PackingMode::Exact {
        let manifest = cuteafd_loader_deepseek::placement::families::deepseek_v41::owners::native_manifest(
            &args.native_lib, "V41_FP8_AOT.json")?;
        ensure!(native_coordinator_exact_cap(&manifest)? == NATIVE_COORDINATOR_EXACT_CAP,
            "native coordinator exact cap differs from validated inventory");
    }
    let lanes = args.resolved_decode_lanes();
    ensure!(second.is_some() == (lanes > 1) && second_transport.is_some() == (lanes > 1),
        "V4.1 serve owners differ from the {lanes} resolved decode lane(s)");
    P::enable_online_decode_share(first_transport)?;
    let _capture_session = crate::shared::decode_graph::CaptureWatch::session();
    let _stall_watch = stall::spawn();
    let mut active: Vec<Option<Active<'a>>> = (0..args.concurrency).map(|_| None).collect();
    let mut compiler = crate::shared::constraints::Compiler::new(lib, args.snapshot.join("tokenizer.json"), VOCAB);
    let message_starts = load_message_starts(&args.snapshot)?;
    let mut id = 0u64;
    let mut closed = false;
    let minimum = prompt_minimum(&prefixes);
    let mut prefix_waiters = std::collections::VecDeque::<admission::Prepared>::new();
    // A prepared request whose lifetime budget does not fit beside the running
    // ones waits here, holding no lease, until a request retires.
    let mut kv_waiter = cuteafd_engine::prefix::DeferredAdmission::<admission::Prepared>::default();
    // Admitted (leased, restored) requests whose images the restored frontier
    // still needs wait here for their encodes; decode keeps running.
    let mut media = admission::Media::new(&mut *vision, args.concurrency as usize)?;
    let mut stats_published = Instant::now();
    let limits = args.prefix.reserve.limits(args.max_context_tokens as usize)?;
    // KV reservation by decode chunks (issue #951): admission, top-ups and stalls.
    let mut reserve = KvReserve::new(args.prefix.reserve.config(args.max_context_tokens as usize)?, UNIT_TOKENS);
    let verify_rows = draft.as_ref().map_or(1, |d| d.max_verify_rows());
    let limit = (args.max_context_tokens as usize).min(prefixes.engine().pool().capacity() * UNIT_TOKENS);
    crate::shared::prefill_packing::log_mode(args.prefill_packing,
        if args.prefill_packing == crate::shared::prefill_packing::PackingMode::Exact { 0 }
        else { args.prefill_batch_tokens as usize });
    let whole = args.decode_share.decode_share == 0.0;
    let mut times = super::prefill_target::V41PrefillTimes::default();
    // Keep pending owners outside the fallible loop so every fatal exit can drain them.
    let mut admitted = std::collections::VecDeque::<PackedAdmission>::new();
    let mut fatal_admission = None;
    let mut media_ready = std::collections::VecDeque::new();
    // Validate the final startup owner before publishing a healthy front door.
    let gpu_turn = crate::shared::gpu_turn::process_paired_turn();
    let turn = crate::shared::gpu_turn::SchedulerMedia::new(gpu_turn.as_deref())?;
    let offer = || turn.offer(|| Ok(()));
    let mut prefills = finish_startup::<QueuedPrompt<'a, P::Suffix>>(&args.decode_share, ready)?;
    let result = crate::shared::api::run_scheduler(|| {
    loop {
        lanes::check_drain(lib, Ok(()))?;
        let has_live_active = active
            .iter()
            .flatten()
            .any(|r| !r.finished && !r.job.events.is_closed());
        let has_runnable_decode = active
            .iter()
            .flatten()
            .any(|r| !r.finished && !r.stalled && !r.job.events.is_closed());
        if !has_runnable_decode && !prefills.due(has_live_active) {
            offer()?;
        }
        unsafe { // SAFETY: V4.1 graph owners borrow persistent engine storage only.
            crate::shared::decode_graph::device::observe_completed(lib, |f| {
            first.visit_graph_banks(f)?;
            if let Some(second) = second.as_deref_mut() { second.visit_graph_banks(f)?; }
            for (slot, _) in &mut prefill_slots.slots { slot.visit_graph_banks(f)?; }
            if let Some(draft) = draft.as_deref_mut() { draft.visit_graph_banks(f)?; }
            Ok(())
        }) }?;
        if let Some(reason) = cuteafd_transport::health::failure_reason() {
            anyhow::bail!("expert wire unavailable until restart: {reason}");
        }
        prefixes.tick(requests, draft.as_deref_mut())?;
        media_ready.extend(media.poll(requests, draft.as_deref_mut()));
        if stats_published.elapsed() >= std::time::Duration::from_secs(1) {
            stats_published = Instant::now();
            if let Ok(mut slot) = stats.lock() {
                // Requests finished in the last round are retired just below: not decoding.
                *slot = serving_stats(&prefixes, &kv_waiter, &media, prefills.len(), &reserve,
                    active.iter().flatten().filter(|r| r.stalled).count(),
                    active.iter().flatten().filter(|r| !(r.finished || r.job.events.is_closed())).count());
            }
        }
        if let Some(live) = console::live().filter(|live| live.gauges_due()) {
            live.push(console_gauges(&active, requests, &prefixes, receive.len(), Some(!kv_waiter.is_empty())));
        }
        // This point is reached only after both complete stacks have drained and
        // committed. No cache owner is migrated or retired inside a layer stack.
        stall::mark(stall::Phase::Retire, active.iter().flatten().count());
        {
            let mut releaser = round_failure::RetireAdapter { requests: &mut *requests,
                prefixes: &mut prefixes, draft: draft.as_deref_mut() };
            let report = round_failure::retire_done(&mut active, &mut releaser)?;
            // Both retire paths still retire closed requests: the predicate now
            // lives in `round_failure::RoundMember::is_done`, so nothing done may
            // remain after the pass.
            debug_assert!(active.iter().flatten().all(|r| !(r.finished || r.job.events.is_closed())),
                "retire_done left a done request in the round");
            if report.errors > 0 {
                tracing::error!(retired = report.retired, errors = report.errors,
                    "retired requests with release errors; the serve loop continues");
            }
        }
        // Independent lanes mark retirement before joining. A single busy lane
        // marks it in retire_done above and may now block until the next request.
        requests.reconcile_completed();
        // Their units are free for admission and the reservation round only once reclaimed.
        prefixes.reclaim(requests, draft.as_deref_mut())?;
        // Queued prompts keep the lane they were announced on and decode there.
        let mut loads = admission_loads(&mut active, lanes,
            prefills.iter().filter_map(|queued| queued.request()).map(|waiting| waiting.ticket.lane()),
            |entry| entry.as_ref().map(Active::lane),
            |entry, lane| entry.as_mut().unwrap().ticket.set_lane(lane));
        // Admit available work at a completed boundary (both lanes drained):
        // admitted prompts join the decode-share queue holding their slots.
        let mut wave = slot_admission::Wave::new(&mut prefix_waiters, receive.len());
        let mut held_slots = std::collections::BTreeSet::new();
        stall::mark(stall::Phase::Admission, active.iter().flatten().count() + media.len() + media_ready.len());
        loop {
            // A terminal target/drafter drain can fail during admission itself. Do not
            // reuse any fixed slot before the outer serving loop observes the failure.
            if let Some(reason) = cuteafd_transport::health::failure_reason() {
                anyhow::bail!("admission unavailable until restart: {reason}");
            }
            let busy_slots = active.iter().flatten().count() + media.len() + media_ready.len() + held_slots.len()
                + prefills.len();
            stall::mark(stall::Phase::Admission, busy_slots + 1);
            let free_slot = if media_ready.is_empty() {
                (0..active.len()).find(|&slot| active[slot].is_none() && !media.holds(slot)
                    && !held_slots.contains(&slot)
                    && !prefills.iter().any(|queued| queued.slot == slot))
            } else { None };
            let Some(next) = wave.next(&mut media_ready, free_slot,
                || kv_waiter.poll(0, requests.release_epoch(), busy_slots > 0,
                    |prepared| prepared.request.job.events.is_closed()),
                (!media.full()).then_some(&mut media.backlog)) else { break };
            let (prepared, id, lease, slot, hit, restore, segments) = match next {
            slot_admission::Next::Resume(leased) => {
                tracing::info!(request_id=leased.id, encoder_ms=leased.started.elapsed().as_secs_f64()*1000.0,
                    "native asynchronous vision preparation");
                leased.into_admitted()
            }
            slot_admission::Next::Open { slot, prepared } => {
            let prepared = match prepared {
                Some(prepared) => prepared,
                None => {
                let job = if busy_slots == 0 && !closed {
                    stall::mark(stall::Phase::Idle, 0);
                    // Going idle: publish final occupancy so the console does not show stale lanes.
                    if let Some(live) = console::live() {
                        live.push(console_gauges(&active, requests, &prefixes, receive.len(), Some(false)));
                    }
                    // The throttled stats publish above can be up to 1 s stale and
                    // the loop is about to block with nothing admitted, so publish
                    // the final serving stats too: otherwise `/v1/stats` keeps a
                    // non-zero `prefill_queue.prefilling` while the queue is empty.
                    // `prefills.len()` is 0 here (it counts in `busy_slots`).
                    if let Ok(mut slot) = stats.lock() {
                        // `active` is empty here (it counts in `busy_slots`), so the
                        // published `phases.active_decode` is 0 across the wait.
                        *slot = serving_stats(&prefixes, &kv_waiter, &media, prefills.len(), &reserve,
                            active.iter().flatten().filter(|r| r.stalled).count(), active.iter().flatten().count());
                        stats_published = Instant::now();
                    }
                    // Idle is exactly this wait: nothing admitted, nothing queued.
                    let received = crate::shared::phase_stats::GLOBAL.time_idle_wait(|| {
                        if turn.is_active() {
                            turn.receive(runtime, receive)
                        } else {
                            Ok(receive.blocking_recv())
                        }
                    })?;
                    match received {
                        Some(job) => {
                            stall::mark(stall::Phase::Admission, 1);
                            crate::shared::decode_graph::census::idle();
                            job
                        }
                        None => { closed = true; break; }
                    }
                } else {
                    match receive.try_recv() {
                        Ok(job) => job,
                        Err(mpsc::error::TryRecvError::Empty) => break,
                        Err(mpsc::error::TryRecvError::Disconnected) => { closed = true; break; }
                    }
                };
                if job.events.is_closed() { continue; }
                let events = job.events.clone();
                let Some(prepared) = crate::shared::api::admission_result(&events,
                    admission::Prepared::new(job, &args.snapshot, limits).map_err(|error|
                        cuteafd_api::openai::NativeFailure::from_admission_error(error).within(limit).into())) else { continue; };
                prepared
                }
            };
            if prepared.request.job.events.is_closed() { continue; }
            // An earlier member (this wave or still prefilling) will publish a
            // prompt snapshot (shared start, boundary, or prompt end) deeper than
            // what is already cached. Defer before leasing, while unrelated queued
            // prompts still pack.
            let target_end = prompt_mark(&prepared.request, minimum);
            let existing_resume = if prefixes.engine().enabled() {
                prefixes.engine().peek_media(
                    &prepared.request.keys.tokens()[..target_end],
                    prepared.request.keys.spans(),
                    true,
                )
            } else {
                0
            };
            if prefix_deferred_with_resume(
                &prepared.request,
                admitted
                    .iter()
                    .map(|(earlier, _, _, _, _, _, segments)| {
                        PrefixDonor::from((earlier, segments.as_slice()))
                    })
                    .chain(prefills.iter().filter_map(|queued| queued.request()).map(Waiting::as_donor)),
                existing_resume,
                minimum,
            ) {
                wave.defer(prepared);
                continue;
            }
            if !prepared.request.keys.spans().is_empty() && media.full() {
                // Encoder waiters are full: wait host-side, holding no lease.
                if media.backlog.len() < (args.concurrency as usize).max(8) {
                    media.backlog.push_back(prepared);
                } else {
                    let _ = prepared.request.job.events.send(Err(cuteafd_api::openai::NativeFailure::Unavailable(
                        "image admission queue full".into())));
                }
                continue;
            }
            // The drain rule over every leased request (decoding, waiting on encodes, packed
            // into this wave) decides whether a new reservation is safe now.
            let Ok(new_lease) = reserve.lease(prepared.request.tokens.len(), prepared.request.job.max_tokens, verify_rows, limit) else {
                let _ = prepared.request.job.events.send(Err(cuteafd_api::openai::NativeFailure::prompt_too_long(prepared.request.tokens.len(), limit.saturating_sub(1),
                    "prompt leaves no room for output in the GPU KV pool; shorten the prompt or increase the pool")));
                continue;
            };
            // Units of requests released inside this admission wave count as free too.
            prefixes.reclaim(requests, draft.as_deref_mut())?;
            let rows = {
                // Prompts queued for prefill hold their leases too.
                let holders: Vec<_> = media.leased().map(|l| (l.lease, &l.prepared))
                    .chain(admitted.iter().map(|(prepared, _, lease, ..)| (*lease, prepared)))
                    .chain(prefills.iter().filter_map(|queued| queued.request()).map(|w| (w.lease, &w.prepared)))
                    .collect();
                let (demands, _) = reserve_demands(&reserve, requests, &active, &holders, verify_rows, limit)?;
                let any_stalled = active.iter().flatten().any(|r| r.stalled);
                match reserve.admit(prefixes.room(), &demands, &new_lease, None, any_stalled) {
                    Some(pages) => reserve.admission_rows(&new_lease).min(pages * UNIT_TOKENS),
                    None if busy_slots > 0 || !admitted.is_empty() => {
                        tracing::debug!(busy_slots, "waiting for the KV drain rule");
                        if let Err(prepared) = kv_waiter.defer_until_release(prepared, true, requests.release_epoch()) {
                            let _ = prepared.request.job.events.send(Err(cuteafd_api::openai::NativeFailure::Unavailable(
                                "KV admission queue full".into())));
                        }
                        break;
                    }
                    None => {
                        let maximum = reserve.largest_prompt(prefixes.room(), &new_lease, prepared.request.job.max_tokens, limit, None);
                        let _ = prepared.request.job.events.send(Err(cuteafd_api::openai::NativeFailure::prompt_too_long(new_lease.prompt(), maximum,
                            "prompt leaves no room for output in the GPU KV pool; shorten the prompt or increase the pool")));
                        continue;
                    }
                }
            };
            let lease = match (|| -> Result<_> {
                id = id.checked_add(1).context("request ID exhausted")?;
                requests.admit(slot, id)
            })() {
                Ok(lease) => lease,
                Err(error) => {
                    let _ = prepared.request.job.events.send(Err(format!("{error:#}").into()));
                    return Err(error);
                }
            };
            let events = prepared.request.job.events.clone();
            let admitted = (|| -> Result<_> {
                let Prompt { job, tokens: prompt, keys } = &prepared.request;
                if let Some(draft) = draft.as_deref_mut() { draft.admit(id)?; }
                let restore_started = Instant::now();
                // Units for the prompt and one decode chunk (the shared reservation rule) are
                // allocated here and the best snapshot restored into them.
                let cold = super::prefill_cold(&job.probe);
                let draft_id = draft_id(&draft, id);
                // Teacher forcing pre-fills only through the first scored row. The
                // remainder needs capacity, but must not extend the CED restore target.
                let scoring = super::scoring_frontier(&job.probe, prompt.len());
                let prefill_end = scoring.unwrap_or_else(|| prompt_mark(&prepared.request, minimum));
                let cache_enabled = prefixes.engine().enabled();
                let chunk_rows = args.prefill_batch_tokens as usize;
                let first_target = |restored_end: usize| {
                    plan_segments(
                        &args.prefix,
                        &message_starts,
                        &prepared.request,
                        prefill_end,
                        restored_end,
                        restored_end,
                        chunk_rows,
                        cache_enabled,
                        minimum,
                    )[0]
                    .end
                };
                let restored = prefixes.admit_with_target(
                    requests,
                    draft.as_deref_mut(),
                    lease,
                    draft_id,
                    &prepared.request,
                    prefill_end,
                    rows,
                    cold,
                    Some(&first_target),
                )?;
                let committed_end = requests.cache().committed_end(lease)? as usize;
                let segments = plan_segments(
                    &args.prefix,
                    &message_starts,
                    &prepared.request,
                    prefill_end,
                    committed_end,
                    restored.cached,
                    chunk_rows,
                    cache_enabled,
                    minimum,
                );
                job.prefix_cache_source.set(restored.cached, restored.source.as_ref().is_some_and(|source| source.host));
                if let (Some(probe), Some(source)) = (&job.probe, &restored.source) {
                    probe.provenance(serde_json::json!({"prefix_restore": source}));
                    if probe.spec.record_state && requests.cache().stage(lease)? == crate::families::deepseek_v41::v41_backbone_cache::CacheStage::Full {
                        requests.record_state(lease, &job.probe, "restore")?;
                    }
                }
                let hit = (restored.cached > 0).then_some((restored.cached, restored.scores));
                let restore = (restore_started, Instant::now());
                let resume = if keys.spans().is_empty() { prompt.len() } else {
                    let source_end = requests.cache().history_end(lease)? as usize;
                    // Encode only when a span from the restored frontier on lacks features.
                    if requests.images(lease)?.needed(source_end, prompt.len())?.is_empty() { prompt.len() } else { source_end }
                };
                Ok((hit, restore, resume, segments))
            })();
            let (hit, restore, resume, segments) = match lanes::check_drain(lib, admitted) {
                Ok(value) => value,
                Err(error) if error.is::<crate::shared::serve::lanes::UnprovenDrain>() => {
                    // Keep the binding and its lease pinned. Notify after both
                    // RemoteArena owners complete terminal shutdown.
                    fatal_admission = Some(events);
                    return Err(error);
                }
                Err(error) => {
                    round_failure::release_admission(&mut *requests, draft.as_deref_mut(), lease, id);
                    if error.downcast_ref::<crate::families::deepseek_v41::v41_compressor::SourcePoolExhausted>().is_some() {
                        if busy_slots > 0 {
                            tracing::debug!(request_id=id, busy_slots, "waiting for request KV token budget");
                            if let Err(prepared) = kv_waiter.defer_until_release(prepared, true, requests.release_epoch()) {
                                let _ = prepared.request.job.events.send(Err(cuteafd_api::openai::NativeFailure::Unavailable(
                                    "KV admission queue full".into())));
                            }
                            break;
                        }
                        let _ = events.send(Err(cuteafd_api::openai::NativeFailure::BadRequest(
                            "prompt leaves no room for output in the GPU KV pool; shorten the prompt or increase the pool".into())));
                    } else {
                        let failure = error.downcast_ref::<cuteafd_api::openai::NativeFailure>()
                            .cloned().unwrap_or_else(|| format!("{error:#}").into());
                        let _ = events.send(Err(failure));
                    }
                    continue;
                }
            };
            let admission::Prepared { request: prepared, media: request_media, jobs } = prepared;
            // Prefix restore provenance belongs to this admission, not the last
            // request restored while draining the queued packed members.
            if let (Some(usage), Some(session)) = (&prepared.job.usage,
                prefixes.restored_session().filter(|_| hit.is_some())) {
                usage.session(session.to_owned(), "prefix");
            }
            if resume < prepared.tokens.len() {
                // Encode what the restored frontier still needs; the lease waits.
                let leased = admission::Leased { prepared, id, lease, slot, hit, restore, resume,
                    segments, started: Instant::now() };
                if let Err((leased, error)) = media.enqueue(leased, request_media, jobs) {
                    leased.fail(error, requests, draft.as_deref_mut());
                }
                continue;
            }
            (prepared, id, lease, slot, hit, restore, segments)
            }
            };
            held_slots.insert(slot);
            // Its rows depend only on its tokens and restored frontier, both known
            // now: fetch them while it waits behind earlier members, packed or not.
            let first_end = segments[0].end;
            start_admission_lookahead(requests, lease, &prepared.tokens[..first_end], args);
            admitted.push_back((prepared, id, lease, slot, hit, restore, segments));
        }
        stall::mark(stall::Phase::Admission, active.iter().flatten().count() + admitted.len());
        while let Some((prepared, id, lease, slot, hit, restore, segments)) = admitted.pop_front() {
            let lane = cuteafd_loader_plan::plan::decode_lanes::assign(loads, lanes);
            let events = prepared.job.events.clone();
            let Prompt { job, tokens: prompt, keys } = prepared;
            let mut ticket = console::Ticket::new(id, lane as u8, job.usage.clone());
            let (cached, hit_scores) = hit.map_or((0, None), |(end, scores)| (end, scores));
            let image_count = keys.spans().len();
            let ready = (|| -> Result<_> {
                crate::shared::serve::RequestFailure::check_lane(id, loads[lane],
                    lane_capacity(active.len(), usize::from(lanes)))?;
                let constraint = job.constraint.as_ref().map(|spec| compiler.matcher(spec)).transpose()
                    .map_err(cuteafd_api::openai::NativeFailure::from_admission_error)?;
                // Nothing dispatched yet: the failure branch below only releases.
                ensure!(!job.events.is_closed(), ClientGone);
                let decoder = cuteafd_loader_io::streaming_token_decoder(&args.snapshot, false)?;
                job.events.send(Ok(InferenceChunk::Ready {
                    system_fingerprint: Some(if draft.is_some() { "cuteafd-native-fp4-kv-dspark" }
                        else { "cuteafd-native-fp4-kv" }.into()),
                    prompt_usage: PromptUsage { prompt_tokens: prompt.len(), prompt_cache_hit_tokens: cached },
                }))?;
                crate::shared::probe::admitted(&job.probe, "deepseek_v41", &prompt, cached);
                ticket.announce(prompt.len(), cached, job.max_tokens, constraint.is_some(), image_count, restore);
                let reserve = reserve.lease(prompt.len(), job.max_tokens, verify_rows, limit)?;
                Ok((constraint, decoder, reserve))
            })();
            match ready {
                Ok((constraint, decoder, reserve)) => { loads[lane] += 1; prefills.push(slot_prefill::Queued { slot,
                    cursor: super::prefill_target::V41Prefill::new(),
                    queued_at: Instant::now(), started: false,
                    request: Some(Waiting { prepared: Prompt { job, tokens: prompt, keys }, id, lease,
                        cached, hit_scores, ticket, constraint, decoder,
                        packed: None, reserve, segments, segment_index: 0 }) }) }
                Err(error) => {
                    let failure = error.downcast_ref::<crate::shared::serve::RequestFailure>()
                        .map(crate::shared::serve::RequestFailure::retry)
                        .unwrap_or_else(|| cuteafd_api::openai::NativeFailure::from_admission_error(error));
                    let _ = events.send(Err(failure));
                    if events.is_closed() { ticket.cancel() } else { ticket.fail(0) }
                    tracing::warn!(request_id=id, "native request admission failed");
                    round_failure::release_admission(&mut *requests, draft.as_deref_mut(), lease, id);
                }
            }
        }
        // A prefill round at a completed boundary (both decode lanes drained):
        // one call of each waiting prompt, or every prompt whole with share 0.
        if prefills.due(active.iter().any(Option::is_some)) {
            stall::mark(stall::Phase::Admission, active.iter().flatten().count() + prefills.len());
            let mut round = Round { lib, args, runtime, first: &mut *first, first_transport: &mut *first_transport,
                second_transport: second_transport.as_deref_mut(), requests: &mut *requests, prefill: &mut *prefill_slots,
                draft: draft.as_deref_mut(), prefixes: &mut prefixes, times: &mut times, active: &mut active, whole,
                turn: &turn, fatal_admission: &mut fatal_admission };
            // The packed pass runs inside the round's timed window: its time is owed too,
            // while each unit's own `turn.offer()` wait for a co-resident sidecar is excluded.
            slot_prefill::round(&mut prefills, &turn, &mut round, prepare_round::<P>)?;
            prefills.settle(active.iter().any(Option::is_some));
        }
        if active.iter().all(Option::is_none) {
            // Prompts still prefilling (share > 0) keep the engine busy.
            if prefills.is_empty() {
                stall::mark(stall::Phase::Idle, 0);
                crate::shared::decode_graph::census::idle();
                crate::shared::decode_graph::CaptureWatch::flush();
            }
            if closed && media.is_empty() && kv_waiter.is_empty() && prefix_waiters.is_empty() && prefills.is_empty() { break; }
            if media.len() > 0 { std::thread::sleep(Duration::from_millis(1)); }
            continue;
        }
        // Reservation top-ups at this drained boundary; stalled requests sit this round out.
        {
            // Prompts waiting on encodes or queued for prefill hold their leases.
            let holders: Vec<_> = media.leased().map(|l| (l.lease, &l.prepared))
                .chain(prefills.iter().filter_map(|queued| queued.request()).map(|w| (w.lease, &w.prepared)))
                .collect();
            reserve_round(&mut reserve, requests, &mut active, &holders, &mut prefixes, draft.as_deref_mut(),
                verify_rows, limit)?;
        }
        let members: [Vec<usize>; 2] = std::array::from_fn(|lane| active.iter().enumerate()
            .filter_map(|(slot, request)| request.as_ref().filter(|r| r.lane() == lane && !r.finished && !r.stalled
                && !r.job.events.is_closed()).map(|_| slot)).collect());
        if members.iter().all(Vec::is_empty) {
            // Every decoding request waits for units: a retirement or snapshot capture frees them.
            if active.iter().flatten().any(|r| r.stalled) { std::thread::sleep(Duration::from_millis(1)); }
            continue;
        }
        let capacity: Vec<_> = members.iter().flatten().map(|&slot| {
            let r = active[slot].as_ref().unwrap();
            (r.lease, (r.job.max_tokens - r.generated).min(verify_rows) as u32)
        }).collect();
        // The plan above reserved every member's next round: this only validates the bindings.
        let room = requests.cache().check_append_capacity(&capacity);
        if let Err(error) = &room {
            if let Some(pressure) = error.downcast_ref::<crate::families::deepseek_v41::v41_compressor::SourcePoolExhausted>() {
                let slot = *members.iter().flatten().nth(pressure.work_index)
                    .context("pool pressure references an invalid append participant")?;
                let request = active[slot].as_mut().unwrap();
                let failure = crate::shared::serve::RequestFailure::new(request.id(), error);
                round_failure::fail_request(&mut active, &failure);
                // No layer stack started. The next completed-boundary cleanup
                // releases only this owner's pages, then retries remaining work.
                continue;
            }
        }
        // Offer any waiting co-resident GPU turn BEFORE starting census,
        // decode-share, or decode elapsed timers so turn-wait time is never
        // counted as decode work or decode-share debt.
        offer()?;
        let census_started = crate::shared::decode_graph::census::enabled().then(|| {
            tracing::info!(target: "cuteafd::graph_capture", arm=crate::shared::decode_graph::census::arm(),
                requests=members.iter().map(Vec::len).sum::<usize>(), "graph census decode step begin");
            Instant::now()
        });
        // Prompts wait with decode time owed: the lanes stop at the first completed
        // boundary past it (share 0 never gets here with prompts waiting).
        let cycle = (!whole && !prefills.is_empty()).then(Instant::now);
        stall::mark(stall::Phase::Decode, active.iter().flatten().count() + prefills.len());
        let decode_started = cycle.unwrap_or_else(Instant::now);
        let result = room.and_then(|_| P::decode_round(lib, runtime, first, second.as_deref_mut(),
            requests, first_transport, second_transport.as_deref_mut(), &mut active, &members,
            draft.as_deref_mut(), &mut prefixes, receive,
            Wake { media_pending: media.len() > 0,
                media_slots: media.len() + prefills.len(),
                host_pending: {
                    let donors: Vec<PrefixDonor<'_>> = prefills.iter().filter_map(|queued| queued.request())
                        .map(Waiting::as_donor).collect();
                    host_pending(media.full(), !media.backlog.is_empty(), &prefix_waiters, &donors, minimum)
                },
                retry: kv_waiter.pending().map(|prepared| (&prepared.request.job, requests.release_epoch())),
                prefill_due: cycle.map(|started| started + Duration::from_secs_f64(prefills.decode_seconds())),
                gpu_turn: turn.raw() }));
        // The call's wall time, whether prompts were waiting to prefill behind it, and
        // its member rows.
        let decode_elapsed = decode_started.elapsed();
        crate::shared::phase_stats::GLOBAL.record_decode_call(decode_elapsed.as_nanos() as u64, cycle.is_some(),
            members.iter().map(Vec::len).sum::<usize>() as u64);
        if let Some(started) = cycle { prefills.stepped(decode_elapsed.as_secs_f64()); let _ = started; }
        if let Some(started) = census_started {
            tracing::info!(target: "cuteafd::graph_capture", arm=crate::shared::decode_graph::census::arm(),
                host_ns=started.elapsed().as_nanos() as u64, success=result.is_ok(), "graph census decode step end");
        }
        if let Err(error) = result {
            tracing::error!(error=%format!("{error:#}"), "native decode round failed");
            stall::mark(stall::Phase::Failed, active.iter().flatten().count());
            // RV3-4: answer and mark the members before a reset `?` can leave `serve`.
            if lib.is_quarantined_after_failed_drain() { return Err(error); }
            round_failure::handle(&mut active, error, || {
                round_failure::count_reset();
                P::reset_connections(first_transport)?;
                if let Some(second) = second_transport.as_deref_mut() { P::reset_connections(second)?; }
                for (_, transport) in prefill_slots.slots.iter_mut() { P::reset_connections(transport)?; }
                Ok(())
            })?;
        }
    }
    Ok(())
    });
    // When the scheduler exits due to a terminal failure (e.g. a coupled MoE+Engram Spark died
    // before any Engram/KV RDMA op saw the peer disconnect), run `#408` `fail_and_drain` across
    // every active RemoteArena engine BEFORE draining/waking client requests so pending RDMA ops
    // abort cleanly and `"RemoteArena terminal failure drain complete"` (`drain_ms=...`) is
    // strictly emitted before clients observe terminal completion.
    let mut result = lanes::check_drain(lib, result);
    let quarantine = lib.is_quarantined_after_failed_drain();
    let terminal_reason = match &result {
        Err(error) => Some(cuteafd_transport::health::failure_reason().unwrap_or_else(|| {
            let reason = format!("scheduler stopped: {error:#}");
            cuteafd_transport::health::record_failure(reason.clone());
            reason
        })),
        Ok(()) => cuteafd_transport::health::failure_reason(),
    };
    if let Some(reason) = terminal_reason.as_deref() {
        requests.fail_and_drain_remote_arenas(reason);
        prefixes.fail_and_drain_remote_arena(reason);
    }
    // A fatal target/transport error must not orphan encoder tickets or cache owners.
    let message = match &result { Ok(()) => "serve loop stopped".to_owned(),
        Err(error) => format!("serve loop stopped: {error:#}") };
    if let Some(events) = fatal_admission { let _ = events.send(Err(message.clone().into())); }
    if quarantine {
        // No more device operations or captures on these request/draft banks.
        round_failure::fail_round(&mut active, &anyhow::anyhow!("{message}"));
        for member in active.iter_mut().flatten() { member.console_retire(); }
    } else {
        let mut releaser = round_failure::RetireAdapter { requests: &mut *requests,
            prefixes: &mut prefixes, draft: draft.as_deref_mut() };
        match round_failure::drain_on_exit(&mut active, &mut releaser, &message) {
            Ok(report) if report.retired + report.errors > 0 => {
                tracing::warn!(retired = report.retired, errors = report.errors, "serve loop stopped; drained active members");
            }
            Ok(_) => {}
            Err(error) => {
                result = lanes::check_drain(lib, lanes::after_cleanup(result, Err(error)));
                for member in active.iter_mut().flatten() { member.console_retire(); }
            }
        }
    }
    admitted.extend(media_ready.drain(..).map(admission::Leased::into_admitted));
    let mut release = |lease, id| {
        if !lib.is_quarantined_after_failed_drain() { round_failure::release_admission(requests, draft.as_deref_mut(), lease, id); }
    };
    round_failure::drain_admissions(&mut admitted, &message, &mut release);
    media.stop(&mut release);
    // Queued prompts (decode share) hold leases too: answer and release them.
    for mut waiting in prefills.drain().filter_map(|queued| queued.request) {
        let _ = waiting.prepared.job.events.send(Err(message.clone().into()));
        waiting.ticket.fail(0);
        release(waiting.lease, waiting.id);
    }
    result
}

/// Process-wide device-terminal instrumentation.
///
/// Chunk 4a's fallback rule is "visible, never silent". The per-row fallback is
/// also logged at `WARN` on the `cuteafd::sampling` target, but a log line is
/// easy to miss and impossible to alert on, so every device round and every
/// fallback row is counted here and exported through the existing per-second
/// `stats` JSON under `target_sampling` (the `serve` loop is the only publisher).
///
/// Counters are monotonic since process start and are read with `Relaxed`
/// ordering: they are diagnostics, not a synchronization device.
pub(super) mod sampling_stats {
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Target-sampling round and fallback counters. Serving uses [`GLOBAL`];
    /// unit tests can construct an isolated instance so parallel tests never
    /// race process-global atomics.
    pub(super) struct SamplingStats {
        /// Sampled rounds routed into the device terminal rather than the CPU path.
        device_rounds: AtomicU64,
        /// Rounds that took the whole-round CPU logits path (every row
        /// unservable such as `top_k >= 257`, `probe_rows_wanted` recording
        /// raw decode rows, or a layout without the sampled terminal). Compact
        /// all-greedy rounds run device checked argmax without downloading
        /// logits and are not counted here.
        cpu_rounds: AtomicU64,
        /// Rows the device selected.
        device_rows: AtomicU64,
        /// Rows the host routed to the CPU sampler before the launch.
        planned_fallback_rows: AtomicU64,
        /// Rows the device launched but reported a non-OK, non-request-fault status
        /// for (`INTERNAL`), and which the host re-sampled on the CPU.
        refused_fallback_rows: AtomicU64,
        /// Finishing frontier rows whose full row was downloaded from the device
        /// because retention needed it (prefix caching enabled and the row was not
        /// already on the host).
        frontier_download_rows: AtomicU64,
        /// Finishing frontier rows the retention gate **skipped**: prefix caching is
        /// disabled and no frontier will be stored, or the finishing client has
        /// disconnected. Each skipped row is one `ROW_BYTES` full-row transfer the
        /// pre-chunk-4b code issued unconditionally (design §10.4).
        frontier_gated_rows: AtomicU64,
        /// Bytes `frontier_gated_rows` would have cost. This is the **gate**
        /// removal only (serial and independent lane both paid it before 4b).
        frontier_gated_bytes: AtomicU64,
        /// Finishing frontier rows retained in place from bytes the round had already
        /// downloaded (a fallback row). On the **serial** lane the pre-4b code never
        /// transferred these (`retain_from_device` short-circuited on packed bytes);
        /// on the **independent** lane it did (`download_logits` downloaded every
        /// entry of `frontier_downloads`), so only the independent-lane rows are a
        /// byte saving. The two cases are therefore counted separately.
        frontier_packed_rows: AtomicU64,
        /// Independent-lane packed-frontier transfers removed. Kept apart from
        /// `frontier_gated_bytes` so no number is presented as the total saving
        /// (chunk-4b review FIX 2).
        frontier_packed_saved_bytes: AtomicU64,
    }

    pub(super) static GLOBAL: SamplingStats = SamplingStats::new();

    impl SamplingStats {
        pub(super) const fn new() -> Self {
            const ZERO: AtomicU64 = AtomicU64::new(0);
            Self {
                device_rounds: ZERO,
                cpu_rounds: ZERO,
                device_rows: ZERO,
                planned_fallback_rows: ZERO,
                refused_fallback_rows: ZERO,
                frontier_download_rows: ZERO,
                frontier_gated_rows: ZERO,
                frontier_gated_bytes: ZERO,
                frontier_packed_rows: ZERO,
                frontier_packed_saved_bytes: ZERO,
            }
        }

        pub(super) fn record_frontier_download(&self, rows: usize) {
            self.frontier_download_rows.fetch_add(rows as u64, Ordering::Relaxed);
        }

        /// Record `rows` frontiers the gate skipped, and the bytes they would have cost.
        pub(super) fn record_frontier_gated(&self, rows: usize, row_bytes: usize) {
            self.frontier_gated_rows.fetch_add(rows as u64, Ordering::Relaxed);
            self.frontier_gated_bytes
                .fetch_add(rows as u64 * row_bytes as u64, Ordering::Relaxed);
        }

        /// Record `rows` packed frontier retentions. `transferred_before` is true only
        /// on the independent lane, which downloaded every frontier row before 4b.
        pub(super) fn record_frontier_packed(&self, rows: usize, row_bytes: usize, transferred_before: bool) {
            self.frontier_packed_rows.fetch_add(rows as u64, Ordering::Relaxed);
            if transferred_before {
                self.frontier_packed_saved_bytes
                    .fetch_add(rows as u64 * row_bytes as u64, Ordering::Relaxed);
            }
        }

        pub(super) fn record_round(&self, device_round: bool, device_rows: usize, planned: usize) {
            if device_round {
                self.device_rounds.fetch_add(1, Ordering::Relaxed);
            } else {
                self.cpu_rounds.fetch_add(1, Ordering::Relaxed);
            }
            self.device_rows.fetch_add(device_rows as u64, Ordering::Relaxed);
            self.planned_fallback_rows.fetch_add(planned as u64, Ordering::Relaxed);
        }

        /// Account for a round that did not enter the device sampling terminal.
        ///
        /// `CompactGreedy` runs device checked argmax (`execute_greedy` /
        /// `execute_shared_greedy`) and downloads only ids + scores — never full
        /// logits and never host sampling — so it must not increment
        /// `cpu_fallback_rounds` (and because it bypasses `SamplingPlan`, it is
        /// outside `device_rounds` as well). Only `CpuFallback` downloads full
        /// logits for CPU selection and increments `cpu_fallback_rounds`.
        pub(super) fn record_logits_path(&self, path: super::RoundSamplingPath) {
            debug_assert_ne!(path, super::RoundSamplingPath::DeviceSampled);
            if path == super::RoundSamplingPath::CpuFallback {
                self.record_round(false, 0, 0);
            }
        }

        pub(super) fn record_refused(&self, rows: usize) {
            self.refused_fallback_rows.fetch_add(rows as u64, Ordering::Relaxed);
        }

        /// The exported snapshot: the device-terminal counters under the stats
        /// JSON's `target_sampling` key. A fallback is therefore visible to an
        /// operator, not only in the `WARN` log line.
        pub(super) fn snapshot(&self) -> serde_json::Value {
            let get = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
            serde_json::json!({
                "device_rounds": get(&self.device_rounds),
                "cpu_fallback_rounds": get(&self.cpu_rounds),
                "device_rows": get(&self.device_rows),
                "planned_fallback_rows": get(&self.planned_fallback_rows),
                "refused_fallback_rows": get(&self.refused_fallback_rows),
                "frontier_download_rows": get(&self.frontier_download_rows),
                "frontier_gated_rows": get(&self.frontier_gated_rows),
                "frontier_gated_bytes": get(&self.frontier_gated_bytes),
                "frontier_packed_rows": get(&self.frontier_packed_rows),
                "frontier_packed_saved_bytes": get(&self.frontier_packed_saved_bytes),
            })
        }
    }

    pub(super) fn record_frontier_download(rows: usize) {
        GLOBAL.record_frontier_download(rows);
    }

    pub(super) fn record_frontier_gated(rows: usize, row_bytes: usize) {
        GLOBAL.record_frontier_gated(rows, row_bytes);
    }

    pub(super) fn record_frontier_packed(rows: usize, row_bytes: usize, transferred_before: bool) {
        GLOBAL.record_frontier_packed(rows, row_bytes, transferred_before);
    }

    pub(super) fn record_round(device_round: bool, device_rows: usize, planned: usize) {
        GLOBAL.record_round(device_round, device_rows, planned);
    }

    pub(super) fn record_logits_path(path: super::RoundSamplingPath) {
        GLOBAL.record_logits_path(path);
    }

    pub(super) fn record_refused(rows: usize) {
        GLOBAL.record_refused(rows);
    }

    pub(super) fn snapshot() -> serde_json::Value {
        GLOBAL.snapshot()
    }
}

/// Which kernel route one row of a sampled round takes.
///
/// Chunk 4a is the first chunk that serves stochastic rows on the device, so a
/// round is no longer homogeneous. Every row is classified **independently** by
/// its own parameters, exactly the way the device kernels classify themselves
/// (`sampling_gpu.cu`: K1's greedy branch, `k2_applicable`, the K3/K4
/// eligibility block, and K5's ordered-row class), and the classification is the
/// routing table of design §4.6:
///
/// | host route | condition | kernels |
/// | --- | --- | --- |
/// | [`SamplingRoute::DeviceGreedy`] | greedy (`temperature < 1e-5` or `top_k == 1`) | K1 |
/// | [`SamplingRoute::DeviceFastPath`] | `top_k == 0 && top_p >= 1.0` | K1 → K2 |
/// | [`SamplingRoute::DeviceOrdered`] | `top_k in 1..=256` (ordered path), or `top_k == 0 && top_p < 1.0` (K5 case 3) | K1 → K3 → K4 → K5 |
/// | [`SamplingRoute::CpuFallback`] | the device cannot serve this row (below) | CPU sampler on the downloaded row |
///
/// The all-greedy, unconstrained, untraced round (without probe rows) never
/// reaches the router: [`RoundSamplingPath::CompactGreedy`] selects the compact
/// greedy lane (`cuda_logits_argmax_checked_f32_async` + two small D2H copies)
/// without building a `SamplingPlan` at all, so there is no plan-level route
/// for it.
///
/// `DeviceOrdered` deliberately does **not** distinguish `top_k < survivor_count`
/// from `top_k >= survivor_count`: K3/K4 are a per-row no-op in the second case
/// and K5 then treats the retained set as every survivor (its cases 2 and 3), so
/// the kernel contract already covers it. What the host must exclude is a
/// `top_k` above K5's `kBlock` retained-table limit (256), which is
/// [`SamplingRoute::CpuFallback`] and is a **loud, counted** fallback rather than
/// a silent wrong token (design §20 item 6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplingRoute {
    DeviceGreedy,
    DeviceFastPath,
    DeviceOrdered,
    CpuFallback,
}

impl SamplingRoute {
    /// Whether the row is selected by a device kernel. A `CpuFallback` row is
    /// not; every other route is.
    pub fn device_served(self) -> bool {
        !matches!(self, SamplingRoute::CpuFallback)
    }
    /// Whether the row needs the K3/K4 → K5 ordered tail.
    fn is_ordered(self) -> bool {
        matches!(self, SamplingRoute::DeviceOrdered)
    }
}

/// The host-side capability gate for one row, pure over the request parameters
/// and the row's K1 inputs.
///
/// This must mirror the device's own eligibility exactly; where it cannot (the
/// survivor count is a device reduction), it chooses the *conservative* side and
/// the row falls back to the CPU sampler, which is always correct and is counted
/// (see [`SAMPLING_FALLBACK_ROWS`]).
///
/// Fallback cases, and why each is a fallback rather than an error:
///
/// 1. **`top_k >= 257`.** K5's inclusive-prefix table is one `__shared__` f32
///    per rank and holds at most `kBlock == 256`; a wider retained list is
///    `INTERNAL` by contract (design §20 item 6). The CPU sampler serves it
///    exactly.
/// 2. **A parameter outside the validator's accepted range** (`temperature` not
///    finite or outside `[0, 2]`, `top_p` not finite or outside `(0, 1]`,
///    `min_p` not finite or outside `[0, 1]`, or an inconsistent `ln_min_p`).
///    The FFI validator rejects the **whole batch** for such a row, so it must
///    not reach the launch at all. The CPU sampler reports the same
///    `InvalidParameter` error the CPU path reports today.
/// 3. **`min_p > 1.0`.** With `min_p > 1` K1's survivor count is zero on every
///    row, which K1 reports as `INTERNAL` by contract; the CPU sampler's filter
///    chain keeps the best token alive (`target_sampling.rs:23-25`) and samples
///    it. Routing it to the device would turn a servable request into an error.
///
/// Everything else is servable. In particular a constrained (masked) stochastic
/// row is servable: the mask is applied by K1/K2/K5 first, exactly as the CPU
/// `select_verification_sampled` applies it.
fn sampling_route(params: cuteafd_core::TargetSamplingParams) -> SamplingRoute {
    if params.is_greedy() {
        return SamplingRoute::DeviceGreedy;
    }
    let top_k = params.top_k().map_or(0u32, |k| k as u32);
    let temperature = params.temperature();
    let top_p = params.top_p();
    let min_p = params.min_p();
    let finite_range = temperature.is_finite()
        && (0.0..=2.0).contains(&temperature)
        && top_p.is_finite()
        && top_p > 0.0
        && top_p <= 1.0
        && min_p.is_finite()
        && (0.0..=1.0).contains(&min_p);
    if !finite_range {
        return SamplingRoute::CpuFallback;
    }
    if min_p > 1.0 {
        // `min_p` is validated to `<= 1.0` by `TargetSamplingParams::new`; a
        // raw value above it would zero the survivor set.
        return SamplingRoute::CpuFallback;
    }
    // `ln_min_p` is always the host `f32::ln` the validator recomputes: the
    // plan builds both from the same `min_p` with `target_sampling_row`, so
    // there is no separate check to make here.
    if top_k > 0 {
        if top_k > crate::families::deepseek_v41::v41_target_head::SAMPLING_MAX_RETAINED {
            return SamplingRoute::CpuFallback;
        }
        return SamplingRoute::DeviceOrdered;
    }
    if top_p < 1.0 {
        // K5 case 3: no retained list, the nucleus is drawn from every survivor.
        return SamplingRoute::DeviceOrdered;
    }
    SamplingRoute::DeviceFastPath
}

/// Per-row parameters and routing for one sampled round.
pub struct SamplingPlan {
    /// The device-facing parameter blocks, in batch-row order.
    pub rows: Vec<TargetSamplingRowRequest>,
    pub greedy: Vec<bool>,
    /// Per row, the route the row takes. Parallel to `rows`.
    pub route: Vec<SamplingRoute>,
    /// Per row, the row's grammar mask (or `None`). Parallel to `rows`, and the
    /// source of both the mask arena and the CPU fallback re-sample's mask.
    pub mask: Vec<Option<Vec<u32>>>,
    /// Per row, the **request's** sampling parameters, so a fallback row is
    /// re-sampled with the request's own values rather than the device-facing
    /// substitution.
    pub params: Vec<cuteafd_core::TargetSamplingParams>,
    /// Per row, the **absolute emitted-token index** the row's draw is keyed on,
    /// exactly as the CPU path keys it. Kept per row so a fallback draw cannot
    /// depend on the member layout.
    pub position: Vec<u64>,
}

impl SamplingPlan {
    /// Whether the row was a pre-launch fallback (the device was never asked to
    /// serve it). A post-launch device error is handled by the caller, which
    /// adds the row to the fallback set it passes to [`SamplingRound::fallback_rows`].
    pub fn planned_fallback(&self, row: usize) -> bool {
        !self.route[row].device_served()
    }
    /// How many rows the host routed to the CPU sampler before the launch.
    #[cfg(test)]
    pub fn planned_fallback_count(&self) -> usize {
        self.route.iter().filter(|route| !route.device_served()).count()
    }
    /// Whether any row needs the K3/K4 -> K5 ordered tail (the same predicate
    /// the wave launch takes).
    #[cfg(test)]
    pub fn routes_need_ordered_tail(&self) -> bool {
        self.route.iter().any(|route| route.is_ordered())
    }
    /// Whether the round has at least one device-servable row, i.e. whether
    /// launching the device terminal can select anything at all.
    #[cfg(test)]
    pub fn routes_need_device_terminal(&self) -> bool {
        self.route.iter().any(|route| route.device_served())
    }
}

/// Kernel tests supply their own masks without a live grammar.
#[cfg(test)]
#[derive(Clone)]
pub struct SamplingMember {
    pub params: cuteafd_core::TargetSamplingParams,
    pub base_position: u64,
    pub row_masks: Vec<Option<Vec<u32>>>,
}

#[cfg(test)]
pub fn build_target_sampling_plan(members: &[SamplingMember], inputs: &[Vec<u32>]) -> Result<SamplingPlan> {
    ensure!(members.len() == inputs.len(), "sampling member count differs");
    let mut batch = SelectBatch::default();
    for (meta, input) in members.iter().zip(inputs) {
        ensure!(meta.row_masks.len() == input.len(), "sampling row masks differ from the member's rows");
        batch.rows.extend(meta.row_masks.iter().enumerate().map(|(index, mask)| RowSelect {
            sampling: meta.params, position: meta.base_position + index as u64, mask: mask.clone(), logprob: false,
        }));
    }
    sampling_plan(batch)
}

/// Build the per-row parameter blocks and routes for one round.
///
/// `position(offset + index)` is the row's absolute emitted-token index, so a
/// row's draw and its greedy decision never depend on the batch layout. The
/// seed and position of a row are request-local by construction: they come from
/// the owning request's `TargetSamplingParams` and its own `generated` counter,
/// never from the row's place in the batch or from a peer.
///
/// `mask_row` is simply the row's ordinal: the mask arena is `rows x
/// ceil(vocab/32)` and indexed by row, with `NO_MASK` rows carrying the
/// `0xFFFFFFFF` sentinel. Keeping the two a single flat mapping means no
/// ordinal remapping can silently pair a row with another row's grammar; it also
/// satisfies K5's mandatory identity `output_row == block_row`, which
/// `TargetSamplingWave::upload` re-asserts.
///
/// A row that must fall back (`sampling_route` → `CpuFallback`) is given a
/// **device-neutral** parameter block: an unconstrained greedy row. That keeps
/// the whole batch acceptable to the FFI validator (which rejects the batch, not
/// the row, for an out-of-range parameter or an unmaterializable `top_k`) and
/// makes every downstream stage a per-row no-op for it, so the device can never
/// publish a token that the host then has to remember to ignore. The CPU
/// re-sample reads the *planned* parameters, which are kept separately, not
/// these.
fn sampling_plan(batch: SelectBatch) -> Result<SamplingPlan> {
    let mut plan = SamplingPlan {
        rows: Vec::new(), greedy: Vec::new(), route: Vec::new(), mask: Vec::new(),
        params: Vec::new(), position: Vec::new(),
    };
    for RowSelect { sampling: params, position, mask, logprob } in batch.rows {
        ensure!(!logprob, "V4.1 sampling does not return log probabilities");
        let greedy = params.is_greedy();
        let output_row = u32::try_from(plan.rows.len()).context("sampled row index overflow")?;
        let route = sampling_route(params);
        // Greedy checks the entire row before masking. Stochastic selection
        // ignores masked non-finites just like the CPU sampler.
        let mut flags = if greedy {
            cuteafd_ffi::CUTEAFD_V41_SAMPLER_FLAG_STRICT_FINITE | cuteafd_ffi::CUTEAFD_V41_SAMPLER_FLAG_GREEDY
        } else { 0 };
        let mask_row = if mask.is_some() {
            output_row
        } else {
            flags |= cuteafd_ffi::CUTEAFD_V41_SAMPLER_FLAG_NO_MASK;
            cuteafd_ffi::CUTEAFD_V41_SAMPLER_NO_MASK_ROW
        };
        let row = if route.device_served() {
            target_sampling_row(params, position, mask_row, flags, output_row)
        } else {
            fallback_sampling_row(position, output_row)
        };
        plan.rows.push(TargetSamplingRowRequest { row, greedy });
        plan.greedy.push(greedy);
        plan.route.push(route);
        plan.mask.push(mask);
        plan.params.push(params);
        plan.position.push(position);
    }
    Ok(plan)
}

/// The device-facing block for a row the device cannot serve.
///
/// It is a valid **unconstrained greedy** row: the FFI validator's range checks
/// pass, K1's argmax branch runs (writing an id the host ignores), and every
/// later stage is a per-row no-op (`k2_applicable` is false for a greedy row,
/// the K3/K4 eligibility block requires non-greedy, and K5's ordered row class
/// requires non-greedy). The seed/position are kept so the block stays a
/// faithful record of which row it is.
fn fallback_sampling_row(position: u64, output_row: u32) -> cuteafd_ffi::CuteafdV41SamplerRow {
    cuteafd_ffi::CuteafdV41SamplerRow {
        seed: 0,
        position,
        temperature: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        top_k: 0,
        mask_row: cuteafd_ffi::CUTEAFD_V41_SAMPLER_NO_MASK_ROW,
        flags: cuteafd_ffi::CUTEAFD_V41_SAMPLER_FLAG_GREEDY
            | cuteafd_ffi::CUTEAFD_V41_SAMPLER_FLAG_STRICT_FINITE
            | cuteafd_ffi::CUTEAFD_V41_SAMPLER_FLAG_NO_MASK,
        output_row,
        ln_min_p: f32::NEG_INFINITY,
        ..cuteafd_ffi::CuteafdV41SamplerRow::default()
    }
}

/// Resolve one row's parameter block from the request's sampling parameters.
///
/// The host does every disabled-encoding resolution here, so the kernel's
/// branch is a plain test (design §5.1):
/// * `top_k = None` -> `0` (disabled); `Some(k)` passes through, including
///   `k > vocab`, which the kernel treats as a no-op;
/// * `min_p = 0` -> `ln_min_p = -inf`, so the device's single add produces
///   `-inf` and the survivor predicate keeps the whole allowed row;
/// * otherwise `ln_min_p` is the **same** Rust `f32::ln` the CPU sampler
///   evaluates, so the threshold comparison is bit-identical (design §6.3a).
fn target_sampling_row(params: cuteafd_core::TargetSamplingParams, position: u64,
    mask_row: u32, flags: u32, output_row: u32,
) -> cuteafd_ffi::CuteafdV41SamplerRow {
    cuteafd_ffi::CuteafdV41SamplerRow {
        seed: params.seed(),
        position,
        temperature: params.temperature(),
        top_p: params.top_p(),
        min_p: params.min_p(),
        top_k: params.top_k().map_or(0, |k| k as u32),
        mask_row,
        flags,
        output_row,
        ln_min_p: if params.min_p() > 0.0 { params.min_p().ln() } else { f32::NEG_INFINITY },
        ..cuteafd_ffi::CuteafdV41SamplerRow::default()
    }
}

#[cfg(test)]
pub fn build_sampling_masks(row_masks: &[Vec<Option<Vec<u32>>>], arena: &mut [u32]) -> Result<()> {
    stage_masks(row_masks.iter().flatten().map(Option::as_deref), arena)
}

/// Preserve the global row ordinal even for unmasked and host fallback rows.
/// Their slots stay zeroed. The wave clears padding bits before upload.
fn stage_masks<'a>(masks: impl Iterator<Item = Option<&'a [u32]>>, arena: &mut [u32]) -> Result<()> {
    let words = VOCAB.div_ceil(32);
    let mut slots = arena.chunks_exact_mut(words);
    for mask in masks {
        let slot = slots.next().context("grammar mask arena is too small")?;
        if let Some(mask) = mask {
            ensure!(mask.len() == words, "grammar mask extent differs");
            slot.copy_from_slice(mask);
        }
    }
    Ok(())
}

/// Gate the device-selected terminal on both the round shape and the layout's
/// capability.
///
/// A layout whose [`VerificationTarget::supports_sampled_terminal`] is false
/// (chunk 1: `DistributedTargetPass`) keeps the CPU path even for an all-greedy
/// round, because routing it into the terminal would fail the whole lane on
/// `execute_shared_sampled`'s default "no device-selected sampling terminal".
/// That is the **round-level** fallback and it is deliberately not per row: the
/// terminal is absent for the whole layout, so there is no per-row device
/// substitute to fall back *to*.
fn use_sampled_terminal(supports_terminal: bool, routable: bool) -> bool {
    supports_terminal && routable
}

/// Whether this round can use the device terminal at all.
///
/// Chunk 4a: the terminal is used whenever the layout provides it and the round
/// has at least one row, because a stochastic row is now servable (K1 → K2, or
/// K1 → K3 → K4 → K5) and an unservable row is a counted per-row fallback inside
/// the device round rather than a reason to move the whole round to the CPU.
/// This is deliberately *not* "every row is servable": moving the whole round to
/// the CPU because one row has `top_k = 300` would force every greedy and
/// stochastic peer in the round to download full logits, which contract
/// §7.1.15 forbids.
/// Whether a benchmark probe in this round wants decode rows recorded: the
/// round then takes the whole-round CPU path, which downloads every row.
pub(super) fn probe_rows_wanted<'a>(active: &[Option<Active<'a>>], members: &[usize]) -> bool {
    members.iter().any(|&slot| active[slot].as_ref().is_some_and(|request|
        request.job.probe.as_ref().is_some_and(|p| request.generated < p.spec.record_rows)))
}

/// Which terminal execution path a decode round takes.
///
/// Shared by both `single_lane_round` and `independent::lane` so the single-lane
/// and dual-lane schedulers cannot drift on execution or `sampling_stats`
/// accounting:
///
/// - [`RoundSamplingPath::CompactGreedy`]: all-greedy, unconstrained, untraced,
///   no probe rows. Runs `cuda_logits_argmax_checked_f32_async` on the device
///   and downloads only ids + scores (`8 B/row`). Never downloads full logits
///   and never samples on the host, so it is **not** a CPU fallback.
/// - [`RoundSamplingPath::DeviceSampled`]: layout supports the sampled terminal
///   and at least one row is device-servable (and no probe rows requested).
///   Builds a [`SamplingRound`], runs the device sampler, and records
///   `device_rounds` plus per-row planned/refused fallback counts.
/// - [`RoundSamplingPath::CpuFallback`]: every other non-compact shape (every
///   row unservable such as `top_k >= 257`, `probe_rows_wanted` requiring raw
///   decode logits, or a layout without the sampled terminal). Downloads full
///   logits for CPU selection and increments `cpu_fallback_rounds`.
pub(super) fn classify_round_sampling(
    supports_sampled_terminal: bool,
    logit_trace: bool,
    probe_rows: bool,
    members: impl IntoIterator<Item = (bool, cuteafd_core::TargetSamplingParams)>,
) -> RoundSamplingPath {
    let mut any_member = false;
    let mut all_unconstrained_greedy = true;
    let mut any_device_servable = false;
    for (constrained, params) in members {
        any_member = true;
        if constrained || !params.is_greedy() {
            all_unconstrained_greedy = false;
        }
        if sampling_route(params).device_served() {
            any_device_servable = true;
        }
    }
    if !logit_trace && !probe_rows && any_member && all_unconstrained_greedy {
        RoundSamplingPath::CompactGreedy
    } else if use_sampled_terminal(
        supports_sampled_terminal,
        !probe_rows && any_member && any_device_servable,
    ) {
        RoundSamplingPath::DeviceSampled
    } else {
        RoundSamplingPath::CpuFallback
    }
}

/// Classify a decode lane round from the live `active` slots.
pub(super) fn round_sampling_path<'a>(
    supports_sampled_terminal: bool,
    active: &[Option<Active<'a>>],
    members: &[usize],
    logit_trace: bool,
) -> RoundSamplingPath {
    classify_round_sampling(
        supports_sampled_terminal,
        logit_trace,
        probe_rows_wanted(active, members),
        members.iter().filter_map(|&slot| {
            active[slot].as_ref().map(|request| {
                let masked = request.constraint.is_some()
                    || request.job.stop_policy().eos_logit_masked(request.generated);
                (masked, request.job.sampling)
            })
        }),
    )
}

/// Everything one sampled round needs, built once per lane round.
pub struct SamplingRound {
    pub plan: SamplingPlan,
    pub arena: Vec<u32>,
    /// Rows whose full logits must be downloaded for the CPU-side trace. The
    /// `cuteafd::logit_trace` target logs `top_two`, which only the raw row
    /// provides, so a traced round downloads every row exactly as the
    /// pre-device path did (design §8.5/R15).
    pub trace_rows: Vec<usize>,
}

impl SamplingRound {
    /// Whether any row needs the K3/K4 → K5 ordered tail (design §20 items 1, 2).
    fn ordered_rows(&self) -> bool {
        self.plan.route.iter().any(|route| route.is_ordered())
    }
    /// Rows that have to be downloaded and re-sampled on the CPU, ascending.
    ///
    /// This is the union of the pre-launch fallback set and the post-launch
    /// device errors the caller discovered; the caller passes the latter in.
    pub fn fallback_rows(&self, extra: &[usize]) -> Vec<usize> {
        let mut rows: Vec<usize> = (0..self.plan.rows.len())
            .filter(|&row| self.plan.planned_fallback(row))
            .chain(extra.iter().copied())
            .collect();
        rows.sort_unstable();
        rows.dedup();
        rows
    }
}

/// Both terminal paths draw at the emitted-token index and mask EOS 1.
/// Keep mask failures request-local so the drained lane can retry siblings.
fn push_verify_rows(batch: &mut TracedSelectBatch, request: &Active<'_>, input: &[u32]) -> Result<()> {
    let base = batch.batch.rows.len();
    batch.push_sequence_with_stop(request.job.sampling, request.constraint.as_ref(), input,
        request.generated as u64, VOCAB, &[1], request.generated, request.job.stop_policy())
        .map_err(|error| crate::shared::serve::RequestFailure::new(request.id(), error))?;
    let rows = &batch.batch.rows[base..];
    if rows.len() != input.len() || rows.iter().filter_map(|r| r.mask.as_ref()).any(|m| m.len() != VOCAB.div_ceil(32)) {
        return Err(crate::shared::serve::RequestFailure::new(request.id(), "sampling member mask extent differs").into());
    }
    Ok(())
}

fn build_sampling_round<'a>(active: &[Option<Active<'a>>], members: &[usize],
    inputs: &[Vec<u32>], trace: bool, want_forced_trace: bool,
) -> Result<(SamplingRound, Vec<bool>, Vec<Vec<Option<u32>>>)> {
    ensure!(members.len() == inputs.len(), "sampling member count differs");
    let mut batch = TracedSelectBatch::new(want_forced_trace);
    for (&slot, input) in members.iter().zip(inputs) {
        push_verify_rows(&mut batch, active[slot].as_ref().unwrap(), input)?;
    }
    let (batch, all_masks_none, forced_tokens) = batch.into_parts();
    let plan = sampling_plan(batch)?;
    let rows = plan.rows.len();
    let mut arena = vec![0u32; rows * VOCAB.div_ceil(32)];
    // Keep fallback masks in the plan for host selection only.
    stage_masks(plan.mask.iter().enumerate().map(|(row, mask)| {
        if plan.planned_fallback(row) { None } else { mask.as_deref() }
    }), &mut arena)?;
    let trace_rows = if trace { (0..rows).collect() } else { Vec::new() };
    Ok((SamplingRound { plan, arena, trace_rows }, all_masks_none, forced_tokens))
}

/// Resolve the CPU-sampled token of every row the device could not serve.
///
/// This is the fallback half of chunk 4a's "fallback, never silent" rule, and it
/// runs **after** the device launch (the pre-launch fallback rows are known
/// before it; the device-error rows are known only from `SampledTargetRows`).
/// `next` must already carry the full logits of every row in `rows`; the caller
/// downloads them.
///
/// The values are the plan's own, not the device-facing substitution: the mask
/// is the row's prepared grammar mask and the parameters are the request's, at
/// the row's absolute position. That is exactly what the CPU path computes in
/// `sample_target_rows` / `State::select_verification_sampled`, so the fallback
/// is the CPU value rather than a look-alike.
///
/// **The result is stored into `next.best[row]`** (`ScoreRows::store_sampled`).
/// That matters for a row the device refused *after* the launch: its plan route
/// is still `device_served()`, so the commit path consumes `next.best[row]`
/// directly, and a kernel that reported `INTERNAL` left that slot at the
/// caller's sentinel. Computing the fallback without storing it would commit the
/// stale device slot — a silent wrong token. Storing it also means the commit
/// path never needs to recompute a fallback row, so no row is sampled twice.
pub fn resolve_fallback_rows(next: &mut ScoreRows, round: &SamplingRound,
    rows: &[usize],
) -> Result<()> {
    for &row in rows {
        let mask = round.plan.mask[row].as_deref();
        let params = round.plan.params[row];
        let position = round.plan.position[row];
        next.store_sampled(row, mask, params, position)?;
    }
    Ok(())
}

/// Run the device-selected terminal and assemble the selection batch.
///
/// Chunk 4a: this is entered for any round with at least one device-servable
/// row, so a row's parameters decide its kernels. The rows the device cannot
/// serve are excluded from the plan's device-facing blocks *before* the launch
/// and re-sampled on the CPU from their downloaded rows afterwards; every other
/// row downloads nothing beyond the small ids/scores/status vectors. A traced
/// round still downloads every row (`SamplingRound::trace_rows`) because
/// `cuteafd::logit_trace` logs `top_two`.
///
/// A **device** row whose status is not OK is itself a fallback (the device
/// refused a row the host believed servable), not a lane error: it is added to
/// the fallback set, counted, and re-sampled on the CPU. The two statuses that
/// are genuinely the request's fault and must stay hard errors —
/// `EMPTY_CANDIDATES` (contract §7.1.13) and `NONFINITE_LOGIT` — are propagated
/// by `check_status` exactly as the CPU path propagates them, because the CPU
/// re-sample would fail identically.
async fn execute_sampled_rows<'a>(pass: &mut TargetPass<'_, 'a>,
    requests: &Requests<'a>, batch: &mut RequestBatch, transport: &mut NativeTp4Wave<'a>,
    round: &SamplingRound,
) -> Result<ScoreRows> {
    let selected: Vec<_> = (0..batch.cache()?.positions().len()).collect();
    unsafe {
        pass.execute_sampled(requests, batch, transport, 0, &selected, &round.plan.rows,
            Some(&round.arena), VOCAB.div_ceil(32), round.ordered_rows()).await?;
    }
    let sampled = pass.sampled_rows()?;
    ensure!(sampled.rows() == round.plan.rows.len(), "sampled row count differs from the plan");
    let (device_rows, refused) = admit_device_rows(round, &sampled)?;
    sampled.check_status(&device_rows)?;
    let fallback = round.fallback_rows(&refused);
    let download: Vec<usize> = fallback.iter().copied().chain(round.trace_rows.iter().copied())
        .collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    let next = if download.is_empty() {
        ScoreRows::from_sampled(VOCAB, &sampled, &round.plan.greedy)?
    } else {
        let bytes = pass.download_sampled_rows(&sampled, &download).await?;
        let mut next = sampled.with_full_logits(VOCAB, &download, bytes)?;
        resolve_fallback_rows(&mut next, round, &fallback)?;
        next
    };
    sampling_stats::record_refused(refused.len());
    sampling_stats::record_round(true, device_rows.len(),
        (0..round.plan.rows.len()).filter(|&row| round.plan.planned_fallback(row)).count());
    Ok(next)
}

/// Independent-lane twin of [`execute_sampled_rows`]: the lane already holds
/// the shared request bank behind a `RefCell`, so it uses the cooperative
/// terminal and only downloads the rows the CPU still needs.
async fn execute_shared_sampled_rows<'a, P: VerificationTarget<'a> + ?Sized>(
    pass: &mut P, requests: &std::cell::RefCell<&mut Requests<'a>>,
    batch: &mut RequestBatch, transport: &mut P::Transport, round: &SamplingRound,
) -> Result<ScoreRows> {
    let selected: Vec<_> = (0..batch.cache()?.positions().len()).collect();
    unsafe {
        pass.execute_shared_sampled(requests, batch, transport, 0, &selected, &round.plan.rows,
            Some(&round.arena), VOCAB.div_ceil(32), round.ordered_rows()).await?;
    }
    let sampled = pass.sampled_rows()?;
    ensure!(sampled.rows() == round.plan.rows.len(), "sampled row count differs from the plan");
    let (device_rows, refused) = admit_device_rows(round, &sampled)?;
    sampled.check_status(&device_rows)?;
    let fallback = round.fallback_rows(&refused);
    let download: Vec<usize> = fallback.iter().copied().chain(round.trace_rows.iter().copied())
        .collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    let next = if download.is_empty() {
        ScoreRows::from_sampled(VOCAB, &sampled, &round.plan.greedy)?
    } else {
        let bytes = pass.download_sampled_rows(&sampled, &download).await?;
        let mut next = sampled.with_full_logits(VOCAB, &download, bytes)?;
        resolve_fallback_rows(&mut next, round, &fallback)?;
        next
    };
    sampling_stats::record_refused(refused.len());
    sampling_stats::record_round(true, device_rows.len(),
        (0..round.plan.rows.len()).filter(|&row| round.plan.planned_fallback(row)).count());
    Ok(next)
}

/// Admit the device rows of one launch and record the ones the device refused.
///
/// Returns `(rows to status-check, rows the device refused)`.
///
/// The first is the plan's device rows whose status is `OK` plus the two
/// request-fault statuses; the second is every other device row, which the
/// caller folds into its fallback set and counts, so an INTERNAL from K1, K3/K4
/// or K5 becomes a correct CPU token and a visible fallback rather than a silent
/// bad token.
///
/// A `CpuFallback` row is skipped entirely: its device-facing block is a
/// device-neutral greedy row by construction, so its status says nothing about
/// the request.
pub fn admit_device_rows(round: &SamplingRound,
    sampled: &crate::families::deepseek_v41::v41_target_head::SampledTargetRows,
) -> Result<(Vec<usize>, Vec<usize>)> {
    let mut admitted = Vec::new();
    let mut refused = Vec::new();
    for row in 0..sampled.rows() {
        if !round.plan.route[row].device_served() {
            continue;
        }
        match sampled.status[row] {
            cuteafd_ffi::CUTEAFD_V41_SAMPLER_STATUS_OK => admitted.push(row),
            cuteafd_ffi::CUTEAFD_V41_SAMPLER_STATUS_EMPTY_CANDIDATES
            | cuteafd_ffi::CUTEAFD_V41_SAMPLER_STATUS_NONFINITE_LOGIT => {
                // The request's fault, not a capability miss: the CPU re-sample
                // fails identically, so let `check_status` render the CPU's own
                // message (design D1).
                admitted.push(row);
            }
            status => {
                // INTERNAL, or any future code: the device could not serve a row
                // the host believed servable. Fall back loudly and count it.
                tracing::warn!(target: "cuteafd::sampling", row, status,
                    "device sampler row fell back to the CPU sampler");
                refused.push(row);
            }
        }
    }
    Ok((admitted, refused))
}

type PreparedSampling = (SamplingRound, Vec<bool>, Vec<Vec<Option<u32>>>);

struct SerialVerify<'r, 'w, 'a> {
    pass: &'r mut TargetPass<'w, 'a>,
    requests: &'r Requests<'a>,
    batch: &'r mut RequestBatch,
    transport: &'r mut NativeTp4Wave<'a>,
}

impl VerifyExecution for SerialVerify<'_, '_, '_> {
    type Sampling = PreparedSampling;
    type Scores = ScoreRows;

    async fn greedy(self) -> Result<ScoreRows> {
        let selected: Vec<_> = (0..self.batch.cache()?.positions().len()).collect();
        // SAFETY: this lane owns the reserved batch and pass through commit or discard.
        let greedy = unsafe { self.pass.execute_greedy(self.requests, self.batch, self.transport, 0, &selected).await? };
        ScoreRows::from_greedy(VOCAB, greedy)
    }

    async fn sampled(self, sampling: &PreparedSampling) -> Result<ScoreRows> {
        execute_sampled_rows(self.pass, self.requests, self.batch, self.transport, &sampling.0).await
    }

    async fn full_logits(self) -> Result<ScoreRows> {
        let selected: Vec<_> = (0..self.batch.cache()?.positions().len()).collect();
        // SAFETY: the reserved batch stays live through the stream-ordered readback.
        let logits = unsafe { self.pass.execute_decode(self.requests, self.batch, self.transport, 0, &selected).await? };
        let mut bytes = vec![0; logits.logits.bytes];
        logits.stream.copy_d2h(&mut bytes, logits.logits)?;
        ScoreRows::new(VOCAB, bytes)
    }
}

/// Lane loads at a drained admission boundary: rebalance the active cohort
/// with the queued prompts (`queued`, the lane each is pinned to) already
/// counted. Counting them after balancing could move a member into a lane its
/// queued prompts then fill past `lane_capacity`; admission passes
/// `check_lane`, but the lane guard sheds the excess member mid-stream with
/// "decode lane request capacity exhausted" (found by JigglypAI, #2661).
fn admission_loads<T>(active: &mut [T], lanes: u8, queued: impl IntoIterator<Item = usize>,
    lane: impl Fn(&T) -> Option<usize>, set_lane: impl Fn(&mut T, usize)) -> [usize; 2] {
    let mut reserved = [0usize; 2];
    for index in queued { reserved[index] += 1; }
    crate::shared::serve::lanes::rebalance(active, lanes, reserved, lane, set_lane)
}

/// Members one decode lane holds: the request slots split across `lanes`
/// lanes, capped by the per-lane member limit (64 total).
pub(super) fn lane_capacity(slots: usize, lanes: usize) -> usize {
    slots.div_ceil(lanes.max(1)).min(cuteafd_core::v41_lane_members(lanes.max(1)))
}

fn prepare_decode_lane<'a>(requests: &mut Requests<'a>, active: &[Option<Active<'a>>],
    members: &[usize], inputs: &[Vec<u32>], speculative: bool) -> Result<RequestBatch> {
    validate_proposals(active, members, inputs)?;
    let work: Vec<_> = members.iter().zip(inputs).map(|(&slot, tokens)| RequestTokens {
        lease: active[slot].as_ref().unwrap().lease, tokens, image_mask: None,
        kind: if speculative { ExpertV2SourceKind::MtpVerify } else { ExpertV2SourceKind::Decode },
    }).collect();
    requests.prepare(&work)
}

/// Start a newly admitted request's Engram look-ahead with the units it will
/// prefill in: one unit when the prompt fits a unit (packed or single), else
/// the encoder's stream cut. Advisory: a failure leaves rows to load on demand.
fn start_admission_lookahead(requests: &mut Requests<'_>, lease: CacheLease, prompt: &[u32],
    args: &crate::cli::NativeServeArgs) {
    let shape = super::PrefillShape::from_args(args);
    let replay_end = requests.cache().committed_end(lease).map_or(0, |end| end as usize);
    let result = requests.start_lookahead(lease, prompt, |start| {
        if start >= replay_end && prompt.len() - start <= shape.rows {
            Ok(cuteafd_loader_io::TableUnitPlan::new(vec![prompt.len() as u64], 1))
        } else { super::prefill_target::prompt_units(start, replay_end, prompt.len(), shape.rows, shape.waves) }
    });
    if let Err(error) = result { tracing::warn!(%error, "Engram look-ahead not started; rows load on demand"); }
}

/// The first hint crosses the dSpark pass. Only a settled speculative
/// batch may replace it in the shared planner.
fn prefetch_anchors<'a>(backend: &impl VerifyBackend<'a>, active: &[Option<Active<'_>>], members: &[usize]) {
    crate::shared::qwen::scheduler::prefetch_anchors(backend, members.iter().filter_map(|&slot| {
        let request = active[slot].as_ref()?;
        if !request.can_prefetch_engram() { return None; }
        Some((request.tokens.as_slice(), &request.anchor))
    }));
}

fn validate_proposals(active: &[Option<Active<'_>>], members: &[usize], inputs: &[Vec<u32>]) -> Result<()> {
    // Aggregate vector cardinality is a scheduler fault; an individual empty
    // proposal is attributable before any target batch is prepared.
    ensure!(members.len() == inputs.len(), "decode proposals differ from member count");
    for (&slot, input) in members.iter().zip(inputs) {
        if input.is_empty() {
            return Err(crate::shared::serve::RequestFailure::new(active[slot].as_ref().unwrap().id(),
                "decode proposal has no anchor row").into());
        }
    }
    Ok(())
}

/// Capture each member's grammar kind, reasoning phase, and remaining capacity BEFORE target emissions advance state.
pub(super) fn capture_round_meta(
    active: &[Option<Active<'_>>],
    members: &[usize],
) -> Vec<crate::shared::constraints::RoundMemberMeta> {
    members
        .iter()
        .map(|&slot| match active[slot].as_ref() {
            Some(r) => crate::shared::constraints::RoundMemberMeta::capture(
                r.constraint.as_ref(),
                r.job.max_tokens.saturating_sub(r.generated),
            ),
            None => crate::shared::constraints::RoundMemberMeta::default(),
        })
        .collect()
}

/// Native verification runs exactly the settled rows on either layout.
/// The callback borrows the lane's request bank only for synchronous hints.
pub(super) struct V41Verify<F>(F);

impl<F: Fn(&[(&[u32], &[u32])])> V41Verify<F> {
    pub(super) fn new(prefetch: F) -> Self { Self(prefetch) }
}

impl<F: Fn(&[(&[u32], &[u32])])> VerifyBackend<'_> for V41Verify<F> {
    fn on_draft_tokens(&self, members: &[(&[u32], &[u32])]) { (self.0)(members); }
}

fn verify_members<'r, 'a: 'r>(active: &'r [Option<Active<'a>>], members: &'r [usize])
    -> impl ExactSizeIterator<Item = VerifyMember<'r, 'a>> + Clone {
    members.iter().map(move |&slot| {
        let request = active[slot].as_ref().unwrap();
        VerifyMember {
            id: request.id(), anchor: request.anchor, history: &request.tokens, head: None,
            greedy: request.job.sampling.is_greedy() && !crate::shared::probe::no_speculation(&request.job.probe),
            constraint: request.constraint.as_ref(), draft_cap: usize::MAX,
            prefetch: request.can_prefetch_engram(),
        }
    })
}

pub(super) fn shape_inputs<'a, C: DraftChain<'a>>(
    draft: Option<&mut DraftRuntime<'_, 'a, C>>,
    active: &[Option<Active<'_>>], members: &[usize], inputs: &mut [Vec<u32>],
    backend: impl VerifyBackend<'a>,
) -> Result<crate::shared::draft::history::ShapedRound> {
    validate_proposals(active, members, inputs)?;
    // dSpark returns anchored proposals. The shared scheduler settles
    // drafts alone, then restores each anchor before issuing any hints.
    for (&slot, input) in members.iter().zip(inputs.iter_mut()) {
        let request = active[slot].as_ref().unwrap();
        if input.remove(0) != request.anchor {
            return Err(crate::shared::serve::RequestFailure::new(request.id(), "decode proposal anchor differs").into());
        }
        if crate::shared::probe::no_speculation(&request.job.probe) { input.clear(); }
    }
    let lane = verify_members(active, members);
    match draft {
        Some(draft) => draft.shape(backend, lane, inputs),
        None => Ok(plan_verification(backend, None, members.len(), None, lane, inputs)?.0),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn record_v41_constrained_round(
    lane: usize,
    active: &[Option<Active<'_>>],
    members: &[usize],
    inputs: &[Vec<u32>],
    emissions: &[Vec<u32>],
    shaped: &crate::shared::draft::history::ShapedRound,
    round_meta: &[crate::shared::constraints::RoundMemberMeta],
    raw_all_masks_none: &[bool],
    raw_forced: &[Vec<Option<u32>>],
) {
    let trace = crate::shared::draft::history::replay_trace();
    let mut trace_members = trace.map(|_| Vec::with_capacity(members.len()));
    for (i, (&slot, input)) in members.iter().zip(inputs).enumerate() {
        let Some(request) = active[slot].as_ref() else { continue };
        let emitted = emissions.get(i).map_or(&[][..], Vec::as_slice);
        let verified_draft_len = input.len().saturating_sub(1);
        let accepted_drafts = emitted.len().saturating_sub(1).min(verified_draft_len);
        let forced_unaccepted = if trace.is_some() {
            crate::shared::constraints::count_forced_unaccepted_tokens(
                raw_forced.get(i).map_or(&[], Vec::as_slice),
                shaped.pre_truncation.get(i).map_or(&[], Vec::as_slice),
                emitted,
            )
        } else {
            0
        };
        let all_masks_none = raw_all_masks_none.get(i).copied().unwrap_or(true);
        let truncation = shaped.truncations.get(i).copied()
            .unwrap_or_else(|| crate::shared::constraints::TruncationReport::unchanged(verified_draft_len));
        let source = shaped.truncated_sources.get(i).copied().unwrap_or_default();
        crate::shared::constraints::record_round_stats(
            round_meta[i].grammar_kind != crate::shared::constraints::GrammarKind::None,
            truncation.reason,
            all_masks_none,
            forced_unaccepted,
        );
        if let Some(members_out) = trace_members.as_mut() {
            members_out.push(crate::shared::constraints::ConstrainedMemberTrace {
                id: request.id(),
                grammar_kind: round_meta[i].grammar_kind,
                stop_ids: vec![1],
                min_tokens: request.job.min_tokens,
                ignore_eos: request.job.ignore_eos,
                remaining_capacity: round_meta[i].remaining_capacity,
                in_reasoning: round_meta[i].in_reasoning,
                phase: round_meta[i].phase,
                raw_draft_len: shaped.raw_draft_len.get(i).copied().unwrap_or(0),
                verified_draft_len,
                accepted_drafts,
                truncation_reason: truncation.reason,
                grammar_truncated_at: truncation.truncated_at,
                grammar_truncated_source: source,
                all_masks_none,
                forced_unaccepted_tokens: forced_unaccepted,
            });
        }
    }
    if let (Some(trace), Some(members_out)) = (trace, trace_members) {
        crate::shared::constraints::emit_round_trace(trace, "deepseek_v41", lane, members_out);
    }
}

/// A failed abort leaves commit writes outstanding. In that case even
/// resetting capture or discarding private proposals would reuse live state.
fn finish_decode_pass(operation: Result<()>, cleanup: impl FnOnce() -> Result<()>) -> Result<()> {
    if operation.as_ref().is_err_and(|error| error.is::<lanes::UnprovenDrain>()) {
        return operation;
    }
    lanes::after_cleanup(operation, cleanup())
}

fn single_lane_round<'w, 'a, C: ProposeChain<'a>>(lib: &'a NativeLibrary, runtime: &tokio::runtime::Runtime,
    lane: usize, pass: &mut TargetPass<'w, 'a>, requests: &mut Requests<'a>,
    experts: &mut ExpertRound<'_, 'a, TargetPass<'w, 'a>>, active: &mut [Option<Active<'a>>],
    members: &[usize], mut draft: Option<&mut DraftRuntime<'_, 'a, C>>, retain_enabled: bool,
) -> Result<()> {
    let _capture_watch = crate::shared::decode_graph::CaptureWatch::round();
    let started = Instant::now();
    ensure!(!members.is_empty() && members.len() <= cuteafd_core::V41_MAX_REQUESTS, "invalid single decode lane");
    let speculative = draft.is_some();
    let capture = draft.as_deref().map(DraftRuntime::capture).unwrap_or_default();
    let round_meta = capture_round_meta(active, members);
    // Speculative rows vary every round: keep each decode shape's graphs,
    // whether or not this policy captures routes.
    let seeds = members.iter().map(|&slot| {
        let r = active[slot].as_ref().unwrap();
        Ok((r.id(), r.anchor, requests.cache().committed_end(r.lease)?, r.job.max_tokens-r.generated))
    }).collect::<Result<Vec<_>>>()?;
    let draft_start = Instant::now();
    // The anchors' rows are known since the last commit: fetch them across the draft phase.
    let lane_rows = draft.as_deref().map_or(members.len(), DraftRuntime::lane_rows);
    let backend = V41Verify::new(|batch| requests.prefetch_decode(lane, lane_rows, batch));
    prefetch_anchors(&backend, active, members);
    let mut inputs = if let Some(draft) = draft.as_deref_mut() {
        match draft.propose(lane, &seeds) {
            Ok(inputs) => inputs,
            // W64-1: a failed proposal verifies the anchors only while the draft
            // is still live; a terminal draft fails the round.
            Err(error) => draft.anchor_fallback(lane, &seeds, &error)?,
        }
    } else { seeds.iter().map(|r| vec![r.1]).collect() };
    let shaped = shape_inputs(draft.as_deref_mut(), active, members, &mut inputs, backend)?;
    let proposal = console::Proposal::capture_pre_truncation(&shaped.pre_truncation, console::live());
    let draft_us = draft_start.elapsed().as_micros() as u64;
    let prepare_start = Instant::now();
    // Chunk-4a scope: every decode round takes one of three paths decided once
    // by `round_sampling_path` (shared with `independent::lane`):
    // - `CompactGreedy`: all-greedy, unconstrained, untraced, no probe rows ->
    //   device checked argmax (`execute_greedy`), no full logits download, not
    //   a CPU fallback;
    // - `DeviceSampled`: at least one device-servable row -> device sampler
    //   terminal (`execute_sampled_rows`), with per-row CPU fallback for any
    //   unservable/refused row (and full-row downloads when traced);
    // - `CpuFallback`: every row unservable or `probe_rows_wanted` -> full
    //   logits download + host selection (`cpu_fallback_rounds`).
    let logit_trace = tracing::enabled!(target: "cuteafd::logit_trace", tracing::Level::DEBUG);
    let want_forced_trace = crate::shared::draft::history::replay_trace().is_some();
    let path = round_sampling_path(
        <TargetPass<'_, '_> as VerificationTarget<'_>>::SUPPORTS_SAMPLED_TERMINAL,
        active,
        members,
        logit_trace,
    );
    let terminal = path.prepare(|| build_sampling_round(active, members, &inputs, logit_trace, want_forced_trace))?;
    let mut batch = Some(prepare_decode_lane(requests, active, members, &inputs, speculative)?);
    let prepare_us = prepare_start.elapsed().as_micros() as u64;
    let prepared_us = started.elapsed().as_micros() as u64;
    let transport = experts.pass_transport()?;
    let result = (|| -> Result<()> {
        let batch_id = batch.as_ref().unwrap().cache()?.identity();
        if path != RoundSamplingPath::DeviceSampled { sampling_stats::record_logits_path(path); }
        pass.set_capture(capture);
        let next = runtime.block_on(terminal.execute(SerialVerify {
            pass, requests, batch: batch.as_mut().unwrap(), transport,
        }));
        let next = lanes::check_drain(lib, next);
        if !lib.is_quarantined_after_failed_drain() { pass.set_route_capture(false); }
        let (next, sampling_round) = next?;
        let round = sampling_round.map(|(round, ..)| round);
        let verify_us = started.elapsed().as_micros() as u64 - prepared_us;
        tracing::debug!(target: "cuteafd::cost_model", batch=batch_id, lane,
            requests=members.len(), rows=inputs.iter().map(Vec::len).sum::<usize>(),
            prepared_us, verify_us, "verification round cost");
        let (accepted, emitted, emissions, accepted_inputs, cpu_masks, cpu_forced) = commit_lane(lib, lane,
            pass, requests, active, members, &inputs, &mut batch, &next, draft.as_deref_mut(),
            if round.is_some() { 0 } else { verify_us }, round, retain_enabled,
            round.is_none() && want_forced_trace)?;
        let (raw_all_masks_none, raw_forced) = sampling_round
            .map(|(_, masks, forced)| (masks, forced)).unwrap_or((&cpu_masks, &cpu_forced));
        let live = console::live();
        let mut emissions = emissions;
        slot_decode::emit_committed(&std::cell::RefCell::new(&mut *active), members, &mut emissions);
        let tally = console::Tally::new(proposal, &inputs, &accepted_inputs, &emissions, live);
        tally.usage(members.iter().map(|&slot| active[slot].as_ref().and_then(|r| r.job.usage.as_ref())));
        let layer_us = pass.captured_layer_us();
        observe_lane_round(draft.as_deref_mut(), active, members, &inputs, &accepted_inputs, &emissions,
            || lane_timing(lane, started, draft_us, verify_us, &seeds));
        record_v41_constrained_round(lane, active, members, &inputs, &emissions, &shaped, &round_meta,
            raw_all_masks_none, raw_forced);
        if let Some(live) = live {
            live.push(console_round(tally, lane, false, started, draft_us, prepare_us, verify_us,
                &layer_us, pass.captured_ffn_split(), active, members, &inputs, round));
        }
        tracing::debug!(target: "cuteafd::timing", speculative,
            requests=members.len(), lane0=if lane == 0 { members.len() } else { 0 },
            lane1=if lane == 1 { members.len() } else { 0 },
            proposed=inputs.iter().map(|r| r.len()-1).sum::<usize>(), accepted, emitted,
            draft_us, prepare_us, verify_us,
            total_us=started.elapsed().as_micros() as u64, "native scheduler round");
        Ok(())
    })();
    // Both sampled and logits commits relinquish the batch on success. A
    // request-local rejection still leaves a Ready pass to discard.
    let result = lanes::check_drain(lib, result);
    lanes::check_drain(lib, finish_decode_pass(result, || {
        batch.as_mut().map_or(Ok(()), |batch| pass.discard(batch))
    }))
}

/// Sample one unconstrained stochastic request's verification rows.
///
/// `offset` is the request's anchor row in the flattened batch and
/// `base_position` is its absolute emitted-token index. Draws are keyed on
/// `base_position + index`, never on the batch row, so a member's position in a
/// multi-request round and any rejected draft rows cannot shift its stream.
fn sample_target_rows(
    next: &ScoreRows,
    offset: usize,
    input: &[u32],
    params: cuteafd_core::TargetSamplingParams,
    base_position: u64,
) -> Result<Vec<u32>> {
    (0..input.len())
        .map(|index| next.sample(offset + index, None, params, base_position + index as u64))
        .collect()
}

/// How a finishing row's retained frontier is obtained.
///
/// A device-sampled **stochastic** row's `next.best[row]` is a *draw*, not an
/// argmax, so the retention cross-check in
/// [`ScoreRows::retain_downloaded_with`] must not run for it: it validates a
/// greedy selection and would raise a spurious "GPU and retained CPU greedy
/// selection differ". The recorded id is the value the verification already
/// consumed, so the retained token is that id with the downloaded row for a
/// later grammar to re-select from. Every other row keeps the cross-check.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FrontierRetain {
    Checked,
    RecordedSample,
}

/// How a finishing row's retained frontier is obtained.
///
/// Retention is the **only** consumer of a finishing row's full logits, so the
/// frontier transfer must be scheduled against the retention decision, not
/// against "this round did not download the whole batch" (design §10.4). Chunk
/// 4b additionally distinguishes a row that already carries its own packed
/// logits — a fallback row the CPU re-sampled, whose row was downloaded inside
/// the round — from a row that genuinely needs a transfer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FrontierDownload {
    /// The whole batch already holds its logits (the CPU path or a traced
    /// round): retain in place exactly as before.
    WholeBatch,
    /// This row's own logits are already on the host (a fallback row): retain in
    /// place; no second transfer.
    PackedRow,
    /// Retention is enabled and the row is not on the host: issue the one-row D2H.
    Device,
    /// No retention will consume this row: no transfer, and no retained frontier.
    Skip,
}

/// The retention gate for one finishing frontier row.
///
/// `retain_enabled` is [`PrefixCache::turn_bank_enabled`]: with prefix caching
/// disabled (`prefix_cache_entries == 0`) the finishing request's snapshot is
/// dropped by `retain`/`queue_retain` early-return, so its frontier row is never
/// read. Before chunk 4b that row was still downloaded (`finishing &&
/// !next.has_full_logits()`), a `517,120 B` D2H per finishing request that bought
/// nothing. `row_has_logits` is the **row's** packed state, not the batch's: a
/// finishing fallback row was downloaded so the CPU could re-sample it, and
/// re-downloading it on the independent lane was wasted.
///
/// `events_open` mirrors the one case in which `finishing` does not become
/// `cacheable`: `Active::emit_one` refuses a closed client before it can set the
/// flag, so a disconnected request must not pay a retention transfer either.
pub fn frontier_download(whole_batch_has_logits: bool, row_has_logits: bool,
    retain_enabled: bool, finishing: bool, events_open: bool,
) -> FrontierDownload {
    if !finishing || !events_open {
        return FrontierDownload::Skip;
    }
    if whole_batch_has_logits {
        return FrontierDownload::WholeBatch;
    }
    if row_has_logits {
        return FrontierDownload::PackedRow;
    }
    if retain_enabled {
        FrontierDownload::Device
    } else {
        FrontierDownload::Skip
    }
}

/// Retain a frontier row whose bytes are already packed into `next`, applying
/// the same [`FrontierRetain`] rule as the downloaded path.
///
/// A packed row in a **device** round is a fallback row the CPU re-sampled, so
/// its `best` is a draw (stochastic) or the masked CPU argmax (greedy) and the
/// cross-check is meaningful. This is the no-transfer twin of
/// [`resolve_frontier`], used by both the serial and the independent lane so the
/// two cannot drift. (`WholeBatch` keeps its own `next.retain` path: a fully
/// downloaded batch is CPU-selected, where the stored `best` is the unmasked
/// argmax and the mask cross-check would be spurious.)
pub fn retain_packed_frontier(next: &ScoreRows, row: usize, retain: FrontierRetain,
    mask: Option<&[u32]>,
) -> Result<RetainedScores> {
    match retain {
        FrontierRetain::Checked => next.retain_packed(row, mask),
        FrontierRetain::RecordedSample => next.retain(row),
    }
}

/// Which retention a finishing frontier row takes.
///
/// **In a device round, `best[row]` of a non-greedy row is always a draw**,
/// whichever producer selected it: K2 for a fast-path row, K5 for an ordered
/// row, or the CPU re-sample for a fallback row (planned, or refused after the
/// launch). It is therefore classified on the parameters alone — keying on
/// `route[frontier].device_served()` is wrong, because a planned-fallback row is
/// **not** device-served while its stored `best` is a draw, so the cross-check
/// would compare an argmax against a draw and fail the whole lane with "GPU and
/// retained CPU greedy selection differ".
///
/// A greedy row's `best` is an argmax whichever path produced it, so it keeps
/// [`FrontierRetain::Checked`] — including a greedy fallback row, whose stored
/// value is the argmax the CPU side computed. Outside a device round the
/// classifier is not reached: a whole-CPU round has every row's logits, so
/// `next.has_full_logits()` takes the trusting `retain` path instead.
pub fn frontier_retain(round: Option<&SamplingRound>,
    params: cuteafd_core::TargetSamplingParams,
) -> FrontierRetain {
    if round.is_some() && !params.is_greedy() {
        FrontierRetain::RecordedSample
    } else {
        FrontierRetain::Checked
    }
}

struct CommitDecision {
    plan: CommitPlan,
    next_after_commit: Vec<Option<RetainedScores>>,
    /// Finishing frontier rows that need the one-row device D2H: retention is
    /// enabled and the row is not already on the host.
    frontier_downloads: Vec<(usize, usize, Option<Vec<u32>>, FrontierRetain)>,
    /// Finishing frontier rows whose bytes are already packed into `next`
    /// (fallback rows in a device round): retained without a transfer.
    frontier_packed: Vec<(usize, usize, Option<Vec<u32>>, FrontierRetain)>,
    /// Per member (on CPU/compact rounds): whether all raw grammar masks were `None`.
    raw_all_masks_none: Vec<bool>,
    /// Per member (on CPU/compact rounds with trace active): `single_allowed_token` per row.
    raw_forced_tokens: Vec<Vec<Option<u32>>>,
}
/// The per-row target selection of a round.
///
/// `DeviceSelected` means K1 produced the id for every row (masked or not), so
/// the commit path must **consume** those ids: re-deriving them from logits
/// would need the full rows the device path deliberately did not download.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SampleSource {
    DeviceSelected,
    CpuRecomputed,
}

/// The selected token for one request's rows.
///
/// For `DeviceSelected` the ids are exactly `next.best[offset..offset+len]`,
/// which is the slice K1 filled: the device applies the grammar mask itself, so
/// a constrained row consumes its masked id instead of re-running the masked
/// argmax (which would fail, because no logits were downloaded).
fn selected_target_rows(next: &ScoreRows, offset: usize, len: usize,
    source: SampleSource,
) -> Result<std::borrow::Cow<'_, [u32]>> {
    use std::borrow::Cow;
    ensure!(
        offset + len <= next.best.len(),
        "target selection rows are outside the batch"
    );
    Ok(match source {
        SampleSource::DeviceSelected => Cow::Borrowed(&next.best[offset..offset + len]),
        SampleSource::CpuRecomputed => Cow::Owned(next.best[offset..offset + len].to_vec()),
    })
}

/// Chunk-4a's per-row twin of [`select_target_row`].
///
/// A mixed round has no single source: a row the device served is consumed from
/// `next.best`, while a row the device could not serve carries its full logits
/// and is re-sampled from the request's own parameters. `round` decides that per
/// row (`planned_fallback(row)`), and `None` means the whole round was
/// CPU-selected. The closure is consulted only when the row has no stored
/// selection at all, so the device-selection property stays testable.
#[allow(clippy::too_many_arguments)]
pub fn select_routed<'a, F>(next: &'a ScoreRows, round: Option<&SamplingRound>,
    offset: usize, row: usize, len: usize, recompute: F,
) -> Result<std::borrow::Cow<'a, [u32]>>
where
    F: FnOnce() -> Result<Vec<u32>>,
{
    let stored = match round {
        // A row whose selection is already stored is consumed as-is, whichever
        // producer stored it: a device row's `best[row]` came from the kernels,
        // and a fallback row's was written by `ScoreRows::store_sampled` after
        // the launch. Keying on "does this row carry its logits" rather than on
        // the plan route is what makes a row the device **refused after the
        // launch** commit the stored CPU token instead of the stale device slot
        // (a failed kernel writes no id), and it means a fallback row is never
        // sampled a second time by the closure below.
        Some(round) => round.plan.route[row].device_served() || next.has_row_logits(row),
        // No round: the whole batch was CPU-produced, so every row is stored and
        // the closure is dead. Kept for the existing chunk-1 tests, which call
        // `select_routed` with `None` to assert the device path cannot reach the
        // closure.
        None => false,
    };
    let source = if stored { SampleSource::DeviceSelected } else { SampleSource::CpuRecomputed };
    select_target_row(next, offset, len, source, recompute)
}

/// One request's target selection.
///
/// `recompute` is the CPU selection (masked argmax, target sample, or cached
/// id). It is consulted **only** for [`SampleSource::CpuRecomputed`]; a
/// device-selected round must never call it, because that path needs full
/// logits the device path deliberately did not download. Keeping the two
/// separate is what makes that property testable rather than incidental.
fn select_target_row<F>(next: &ScoreRows, offset: usize, len: usize, source: SampleSource,
    recompute: F,
) -> Result<std::borrow::Cow<'_, [u32]>>
where
    F: FnOnce() -> Result<Vec<u32>>,
{
    match source {
        SampleSource::DeviceSelected => selected_target_rows(next, offset, len, source),
        SampleSource::CpuRecomputed => Ok(std::borrow::Cow::Owned(recompute()?)),
    }
}

/// A matched EOS or length-limited draft can itself be a committed KV input.
/// Its prediction is beyond the last emitted token and belongs only to the
/// retained frontier. Probe rows correspond one-for-one to emitted tokens.
fn record_verification_rows(probe: &cuteafd_api::openai::probe::Probe,
    decision: &cuteafd_core::GreedyVerification, generated: usize, position: usize,
    next: &ScoreRows, offset: usize,
) -> Result<()> {
    record_verification_rows_len(probe, decision.emitted.len(), generated, position, next, offset)
}

fn record_verification_rows_len(probe: &cuteafd_api::openai::probe::Probe,
    emitted_len: usize, generated: usize, position: usize,
    next: &ScoreRows, offset: usize,
) -> Result<()> {
    let remaining = probe.spec.record_rows.saturating_sub(generated);
    for j in 0..emitted_len.min(remaining) {
        if !next.has_row_logits(offset + j) {
            break;
        }
        probe.row(position + j, &next.retain(offset + j)?.logits()?);
    }
    Ok(())
}

/// Per-member selection and verification inside [`prepare_commit_lane`].
/// Separated so CPU tests can drive the exact production selection + stop-policy
/// verification path with drafts ON vs drafts OFF.
#[cfg(test)]
fn verify_commit_member<'r>(
    request: &Active<'_>,
    input: &[u32],
    next: &'r ScoreRows,
    offset: usize,
    round: Option<&'r SamplingRound>,
) -> Result<(std::borrow::Cow<'r, [u32]>, cuteafd_core::GreedyVerification)> {
    let (selected, decision, _, _) = verify_commit_member_traced(request, input, next, offset, round, false)?;
    Ok((selected, decision))
}

#[cfg(test)]
fn verify_commit_member_traced<'r>(
    request: &Active<'_>,
    input: &[u32],
    next: &'r ScoreRows,
    offset: usize,
    round: Option<&'r SamplingRound>,
    want_forced_trace: bool,
) -> Result<(std::borrow::Cow<'r, [u32]>, cuteafd_core::GreedyVerification, bool, Vec<Option<u32>>)> {
    let (member, all_none, forced) = select_commit_member(request, input, next, offset, round, want_forced_trace)?;
    let decision = member.verify(input, Some(1), VOCAB)?;
    Ok((member.tokens, decision, all_none, forced))
}

fn select_commit_member<'r>(
    request: &Active<'_>,
    input: &[u32],
    next: &'r ScoreRows,
    offset: usize,
    round: Option<&'r SamplingRound>,
    want_forced_trace: bool,
) -> Result<(SelectedMember<'r>, bool, Vec<Option<u32>>)> {
    let mut all_masks_none = true;
    let mut forced_tokens = Vec::new();
    let selected = select_routed(next, round, offset, offset, input.len(), || {
        let mut batch = TracedSelectBatch::new(want_forced_trace);
        push_verify_rows(&mut batch, request, input)?;
        let (batch, raw_none, mut raw_forced) = batch.into_parts();
        all_masks_none = raw_none[0];
        forced_tokens = raw_forced.pop().unwrap_or_default();
        if request.job.sampling.is_greedy() && batch.rows.iter().all(|row| row.mask.is_none()) {
            return Ok(next.best[offset..offset + input.len()].to_vec());
        }
        batch.rows.iter().enumerate().map(|(index, row)| {
            if row.sampling.is_greedy() {
                next.select(offset + index, row.mask.as_deref())
            } else {
                next.sample(offset + index, row.mask.as_deref(), row.sampling, row.position)
            }
        }).collect()
    })?;
    Ok((SelectedMember { tokens: selected, generated: request.generated, max_tokens: request.job.max_tokens,
        policy: request.job.stop_policy() }, all_masks_none, forced_tokens))
}

#[allow(clippy::too_many_arguments)]
fn prepare_commit_lane<'a, C: DraftChain<'a>>(lane: usize,
    requests: Option<&Requests<'a>>, active: &[Option<Active<'a>>], members: &[usize], inputs: &[Vec<u32>],
    next: &ScoreRows, draft: Option<&DraftRuntime<'_, 'a, C>>, verify_us: u64,
    round: Option<&SamplingRound>, retain_enabled: bool, want_forced_trace: bool,
) -> Result<CommitDecision> {
    ensure!(members.len() == inputs.len(), "verification member count differs");
    let mut next_after_commit = Vec::new();
    let mut frontier_downloads = Vec::new();
    let mut frontier_packed = Vec::new();
    let mut pending_probes = Vec::new();
    let mut raw_all_masks_none = Vec::with_capacity(members.len());
    let mut raw_forced_tokens = if want_forced_trace {
        Vec::with_capacity(members.len())
    } else {
        Vec::new()
    };
    let plan = settle_verification(inputs, next.best.len(), Some(1), VOCAB, |member, offset| {
        let request = active[members[member]].as_ref().unwrap();
        let (selected, all_none, forced) =
            select_commit_member(request, &inputs[member], next, offset, round, want_forced_trace)?;
        raw_all_masks_none.push(all_none);
        if want_forced_trace { raw_forced_tokens.push(forced); }
        Ok(selected)
    }, |VerifiedMember { member, offset, frontier, selected, decision }| {
        let slot = members[member];
        let input = &inputs[member];
        let request = active[slot].as_ref().unwrap();
        let params = request.job.sampling;
        let policy = request.job.stop_policy();
        if tracing::enabled!(target: "cuteafd::logit_trace", tracing::Level::DEBUG) {
            let top_two = (offset..offset + input.len())
                .map(|row| next.top_two(row)).collect::<Result<Vec<_>>>()?;
            let context_tokens = requests
                .map(|r| r.cache().committed_end(request.lease))
                .transpose()?
                .unwrap_or(0);
            tracing::debug!(target: "cuteafd::logit_trace",
                request_id=request.id(), lane, generated=request.generated,
                context_tokens,
                input=?input, selected=?selected, top_two=?top_two,
                accepted_inputs=decision.accepted_inputs,
                emitted=?decision.emitted,
                constrained=request.constraint.is_some(),
                "native verification logits");
        }
        if let Some(confidence) = draft
            .and_then(|draft| draft.confidence_trace(request.id())) {
            // Agreement after the first mismatch is conditional on a
            // rejected history and must not be treated as acceptance.
            let matched = input.iter().skip(1).zip(selected.iter())
                .take_while(|(proposal, target)| proposal == target).count();
            let context_tokens = requests
                .map(|r| r.cache().committed_end(request.lease))
                .transpose()?
                .unwrap_or(0);
            tracing::debug!(target: "cuteafd::draft_policy",
                request_id=request.id(), lane, generated=request.generated,
                context_tokens,
                verifier_rows=input.len(), lane_rows=inputs.iter().map(Vec::len).sum::<usize>(),
                constrained=request.constraint.is_some(), raw_confidence=?confidence,
                matched_prefix=matched, accepted_inputs=decision.accepted_inputs,
                eos=decision.eos, length_limit=decision.length_limit,
                verify_us,
                "native draft policy observation");
        }
        if request.job.probe.is_some() {
            pending_probes.push((slot, decision.emitted.len(), offset));
        }
        let finishing = decision.eos || decision.length_limit;
        // Chunk-4b retention gate. Retention is the only reader of a finishing
        // frontier row, so the one-row D2H is scheduled only when a snapshot will
        // actually store it. `whole_batch_has_logits` (a CPU round or a traced
        // round) keeps the pre-existing in-place retain exactly; a fallback row
        // whose bytes were already downloaded is retained from its own packed
        // slice; and a device row in a cache-disabled deployment is skipped
        // entirely instead of paying a 517,120 B transfer per finishing request.
        let action = frontier_download(next.has_full_logits(),
            next.has_row_logits(frontier), retain_enabled, finishing,
            !request.job.events.is_closed());
        match action {
            FrontierDownload::Skip => {
                if finishing && !next.has_full_logits() && !next.has_row_logits(frontier) {
                    // The pre-chunk-4b code downloaded this row here; count the
                    // transfer the gate removed.
                    sampling_stats::record_frontier_gated(1, crate::families::deepseek_v41::v41_native_serve::scores::ROW_BYTES);
                }
                next_after_commit.push(None);
            }
            FrontierDownload::WholeBatch => next_after_commit.push(Some(next.retain(frontier)?)),
            FrontierDownload::PackedRow | FrontierDownload::Device => {
                // Reuse the already-prepared per-row mask cached in `SamplingRound`
                // (grammar + stop policy) instead of re-traversing the grammar matcher;
                // preserve the clean CPU fallback when no `SamplingRound` exists.
                let mask = match round.and_then(|r| r.plan.mask.get(frontier)) {
                    Some(cached) => cached.clone(),
                    None => {
                        let row_in_round = frontier - offset;
                        let raw = match request.constraint.as_ref() {
                            Some(state) => state
                                .prepare_verification_mask_row(input, row_in_round)
                                .map_err(|error| crate::shared::serve::RequestFailure::new(request.id(), error))?,
                            None => None,
                        };
                        policy.apply_logit_mask(raw, VOCAB, &[1], request.generated + row_in_round)
                    }
                };
                // A non-greedy frontier in a device round is a *draw* from
                // whichever producer selected it, so its retention must not run
                // the greedy argmax cross-check; a greedy row keeps it. See
                // `frontier_retain` for why the route is deliberately not part of
                // the decision.
                let retain = frontier_retain(round, params);
                if action == FrontierDownload::Device {
                    sampling_stats::record_frontier_download(1);
                    frontier_downloads.push((member, frontier, mask, retain));
                } else {
                    frontier_packed.push((member, frontier, mask, retain));
                }
                next_after_commit.push(None);
            }
        }
        Ok(())
    })?;
    // Record probe rows only after every member has passed verification and
    // frontier-mask preparation, so a later member's `RequestFailure` retry
    // never records earlier members' probe rows twice.
    for (slot, emitted_len, row_offset) in pending_probes {
        let request = active[slot].as_ref().unwrap();
        if let Some(probe) = &request.job.probe {
            record_verification_rows_len(probe, emitted_len, request.generated, request.tokens.len(), next, row_offset)?;
        }
    }
    Ok(CommitDecision { plan, next_after_commit,
        frontier_downloads, frontier_packed, raw_all_masks_none, raw_forced_tokens })
}
fn publish_commit_lane<'a>(active: &mut [Option<Active<'a>>],
    members: &[usize], owned_batch: &mut Option<RequestBatch>, decision: CommitDecision,
) -> Result<(u32, usize, Vec<Vec<u32>>, Vec<u32>, Vec<bool>, Vec<Vec<Option<u32>>>)> {
    let CommitDecision { plan, next_after_commit, frontier_downloads, frontier_packed, raw_all_masks_none, raw_forced_tokens } = decision;
    ensure!(frontier_downloads.is_empty(), "retained frontier downloads are incomplete");
    ensure!(frontier_packed.is_empty(), "retained packed frontier is incomplete");
    *owned_batch = None;
    for (&slot, next_token) in members.iter().zip(next_after_commit) {
        active[slot].as_mut().unwrap().next_after_commit = next_token;
    }
    Ok((plan.accepted_drafts, plan.emitted, plan.emissions, plan.accepted, raw_all_masks_none, raw_forced_tokens))
}
/// Feed a completed lane round's routes, layer timings and acceptance to the
/// length policy. `started` is the round's draft start.
#[allow(clippy::too_many_arguments)]
/// Whether each member decoded under an active grammar mask this round.
fn masked_members(round: Option<&SamplingRound>, active: &[Option<Active<'_>>], members: &[usize],
    inputs: &[Vec<u32>]) -> Vec<bool> {
    let mut masked = vec![false; members.len()];
    let mut row = 0;
    for (index, (&slot, input)) in members.iter().zip(inputs).enumerate() {
        masked[index] = match round {
            Some(round) => round.plan.mask.get(row..row + input.len())
                .is_some_and(|rows| rows.iter().any(Option::is_some)),
            None => active[slot].as_ref().is_some_and(|r| r.constraint.is_some()),
        };
        row += input.len();
    }
    masked
}

/// The console event for a completed lane round (only built while a viewer is connected).
#[allow(clippy::too_many_arguments)]
pub(super) fn console_round(tally: console::Tally, lane: usize, shared: bool, started: Instant,
    draft_us: u64, prepare_us: u64, verify_us: u64, layer_us: &[Option<f64>],
    ffn: crate::families::deepseek_v41::v41_backbone_lane::FfnSplit, active: &[Option<Active<'_>>], members: &[usize],
    inputs: &[Vec<u32>], round: Option<&SamplingRound>) -> console::Event {
    let masked = masked_members(round, active, members, inputs);
    tally.round(lane, shared, started, draft_us, prepare_us, verify_us, layer_us, ffn,
        members.iter().zip(masked).map(|(&slot, masked)| {
            let request = active[slot].as_ref().expect("round member remains active until retirement");
            (request.id(), masked, request.finished)
        }))
}

/// Occupancy gauges for the live console, read from host-side bookkeeping only.
pub(super) fn console_gauges(active: &[Option<Active<'_>>], requests: &Requests<'_>,
    prefixes: &PrefixCache<'_>, queued: usize, pending: Option<bool>) -> console::Event {
    let mut lanes = [0u8; 2];
    for request in active.iter().flatten() { lanes[request.lane().min(1)] += 1; }
    // The engine's gauges: one page is a 512-token unit across all four sources.
    let _ = requests;
    let mut gauges = console::Gauges::prefix_cache(prefixes.engine(), 0, 0, queued);
    gauges.lanes = lanes.to_vec();
    gauges.prefilling = None;
    gauges.pending = pending;
    console::Event::Gauges(gauges)
}

/// A lane round's trace times from the values its console round already
/// carries; `seeds` are (id, anchor, committed end, remaining) in lane order.
pub(super) fn lane_timing(lane: usize, started: Instant, draft_us: u64, verify_us: u64,
    seeds: &[(u64, u32, u64, usize)]) -> crate::shared::draft::history::RoundTiming {
    crate::shared::draft::history::RoundTiming { lane, round_us: started.elapsed().as_micros() as u64, draft_us,
        verify_us, context: seeds.iter().map(|seed| seed.2 as usize).collect() }
}

/// Feed a completed lane round's acceptance to the draft policy. A request
/// that finished on a token its next draft also proposed (or on its last
/// verified row) was not judged there: its round is censored, not a miss.
fn observe_lane_round<'a, C: DraftChain<'a>>(draft: Option<&mut DraftRuntime<'_, 'a, C>>,
    active: &[Option<Active<'a>>], members: &[usize], inputs: &[Vec<u32>], accepted: &[u32], emissions: &[Vec<u32>],
    timing: impl FnOnce() -> crate::shared::draft::history::RoundTiming,
) {
    let Some(draft) = draft else { return };
    let requests: Vec<_> = members.iter().zip(inputs).zip(accepted).zip(emissions)
        .filter_map(|(((&slot, input), &count), emitted)|
            active[slot].as_ref().map(|r| super::speculative::LaneRequest { id: r.id(), rows: input.len(),
                accepted: count, censored: crate::shared::draft::history::finish_censored(r.finished, count as usize,
                    input, emitted.last().copied()) })).collect();
    if requests.len() != members.len() { return; }
    draft.observe_round(&requests, Some(timing()));
}
/// Resolve one finishing row's retained frontier from its downloaded bytes.
///
/// This is the single place that decides between the two retention shapes, so
/// the single-lane and independent-lane paths cannot drift:
///
/// * [`FrontierRetain::Checked`] — the recorded id is a greedy selection, so it
///   is validated against the row's own grammar mask by
///   [`ScoreRows::retain_downloaded_with`] (the chunk-1 property: a device/CPU
///   greedy disagreement is an error, not a silent token).
/// * [`FrontierRetain::RecordedSample`] — the recorded id is a stochastic draw
///   produced by the same path, so the row is retained as-is
///   ([`ScoreRows::retain`]); running the argmax cross-check would be checking
///   a draw for being an argmax.
pub fn resolve_frontier(retain: FrontierRetain, next: &ScoreRows, row: usize,
    bytes: &[u8],
    mask: Option<&[u32]>,
) -> Result<RetainedScores> {
    match retain {
        FrontierRetain::Checked => next.retain_downloaded_with(row, bytes, mask),
        FrontierRetain::RecordedSample => next.retain_from_bytes(row, bytes),
    }
}

#[allow(clippy::too_many_arguments)]
fn commit_lane<'w, 'a, C: ProposeChain<'a>>(lib: &'a NativeLibrary, lane: usize,
    pass: &mut TargetPass<'w, 'a>, requests: &mut Requests<'a>,
    active: &mut [Option<Active<'a>>], members: &[usize], inputs: &[Vec<u32>],
    owned_batch: &mut Option<RequestBatch>, next: &ScoreRows,
    mut draft: Option<&mut DraftRuntime<'_, 'a, C>>, verify_us: u64,
    round: Option<&SamplingRound>, retain_enabled: bool, want_forced_trace: bool,
) -> Result<(u32, usize, Vec<Vec<u32>>, Vec<u32>, Vec<bool>, Vec<Vec<Option<u32>>>)> {
    let Some(batch) = owned_batch else {
        return Ok((0, 0, Vec::new(), Vec::new(), Vec::new(), Vec::new()));
    };
    let mut decision = prepare_commit_lane(lane, Some(requests), active, members, inputs,
        next, draft.as_deref(), verify_us, round, retain_enabled, want_forced_trace)?;
    // A frontier row whose bytes are already packed (a fallback row the CPU
    // re-sampled) is retained in place: no second transfer.
    let packed: Vec<(usize, usize, Option<Vec<u32>>, FrontierRetain)> =
        std::mem::take(&mut decision.frontier_packed);
    // Serial lane: the pre-4b code reached these rows through
    // `retain_from_device`, which short-circuits on packed bytes, so no transfer
    // is saved here -- only the independent lane's `download_logits` paid one.
    sampling_stats::record_frontier_packed(packed.len(),
        crate::families::deepseek_v41::v41_native_serve::scores::ROW_BYTES, false);
    for (member, row, mask, retain) in packed {
        decision.next_after_commit[member] =
            Some(retain_packed_frontier(next, row, retain, mask.as_deref())?);
    }
    // Each remaining finishing frontier row is downloaded by itself through the
    // head's existing per-row D2H path (the same one the greedy device path used
    // in chunk 1), because a finishing row is rare and it is the only route that
    // reuses the batch's own logits view without a second head pass.
    let frontier: Vec<(usize, usize, Option<Vec<u32>>, FrontierRetain)> =
        std::mem::take(&mut decision.frontier_downloads);
    for (member, row, mask, retain) in frontier {
        let output = pass.output(batch)?;
        decision.next_after_commit[member] = Some(match retain {
            FrontierRetain::Checked =>
                next.retain_from_device(output.logits, output.stream, row, mask.as_deref())?,
            FrontierRetain::RecordedSample =>
                next.retain_recorded_from_device(output.logits, output.stream, row)?,
        });
    }
    if let Some(draft) = draft.as_deref_mut() { draft.commit_batch(pass, requests, batch, &decision.plan.accepted, Step::Decode)?; }
    else { pass.commit(requests, batch, &decision.plan.accepted)?; }
    publish_commit_lane(active, members, owned_batch, decision)
}

#[cfg(test)]
mod sampling_tests {
    use super::*;
    use crate::families::deepseek_v41::v41_native_serve::scores::{ROW_BYTES, VOCAB};

    #[test]
    fn packed_failure_stops_before_another_group_or_link_reuse() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let lib = fixture.load()?;
        let mut out = std::collections::BTreeMap::new();
        let mut discards = 0;
        for indices in [[1, 3], [4, 6]] {
            let replay = finish_pass(&lib, Err(anyhow::anyhow!("rejected")), || {
                discards += 1;
                Ok(())
            });
            if record_packed_group(&lib, &indices, replay, &mut out)?.is_break() { break; }
        }
        assert_eq!(discards, 1);
        assert_eq!(out.keys().copied().collect::<Vec<_>>(), [1, 3]);
        assert!(out.values().all(|result| result.is_err()));
        assert!(!lib.is_quarantined_after_failed_drain());

        let replay = finish_pass(&lib, Err(anyhow::anyhow!("commit rejected")), ||
            anyhow::bail!("discard failed"));
        let fatal = record_packed_group(&lib, &[4, 6], replay, &mut out).unwrap_err();
        assert!(fatal.is::<lanes::UnprovenDrain>());
        assert!(format!("{fatal:#}").contains("discard failed"));
        assert!(lib.is_quarantined_after_failed_drain());
        assert_eq!(out.len(), 2);
        let latched = finish_pass::<()>(&lib, Err(anyhow::anyhow!("replay failed")),
            || panic!("discard after unproven drain")).unwrap_err();
        assert!(latched.is::<lanes::UnprovenDrain>());
        Ok(())
    }

    #[test]
    fn single_lane_discard_failure_requires_quarantine() {
        use crate::shared::serve::RequestFailure;
        let rejected = || Err(RequestFailure::new(12, "commit rejected").into());
        let mut discarded = false;
        let retry = finish_decode_pass(rejected(), || { discarded = true; Ok(()) }).unwrap_err();
        assert!(discarded && retry.is::<RequestFailure>() && !retry.is::<lanes::UnprovenDrain>());
        let failed = finish_decode_pass(rejected(), || anyhow::bail!("discard failed")).unwrap_err();
        assert!(failed.is::<lanes::UnprovenDrain>() && failed.is::<RequestFailure>());
        assert!(format!("{failed:#}").contains("discard failed"));
        let fatal = finish_decode_pass(Err(failed), || panic!("discard after failed abort")).unwrap_err();
        assert!(fatal.is::<lanes::UnprovenDrain>());
    }

    /// 29 active on lane 0, 31 on lane 1 and 3 prompts queued on lane 0. Balancing
    /// before counting the queued prompts gave [30, 30] + 3 = [33, 30], one past
    /// the 32-member lane, and the lane guard shed a live stream (#2661).
    #[test]
    fn admission_loads_count_queued_prompts_before_rebalancing() {
        let mut active: Vec<Option<usize>> = std::iter::repeat_n(Some(0), 29)
            .chain(std::iter::repeat_n(Some(1), 31)).chain(std::iter::repeat_n(None, 4)).collect();
        let capacity = lane_capacity(active.len(), 2);
        assert_eq!(capacity, 32);
        let loads = admission_loads(&mut active, 2, [0, 0, 0], |entry| *entry, |entry, lane| *entry = Some(lane));
        assert_eq!(loads, [32, 31]);
        assert!(loads.iter().all(|&load| load <= capacity), "{loads:?} exceeds {capacity}");
        assert_eq!(active.iter().flatten().filter(|&&lane| lane == 0).count(), 29, "no member moved");
        // Lane 0 heavy only through queued prompts: active members move off it.
        let mut active: Vec<Option<usize>> = std::iter::repeat_n(Some(0), 20)
            .chain(std::iter::repeat_n(Some(1), 10)).collect();
        assert_eq!(admission_loads(&mut active, 2, [0; 12], |entry| *entry, |entry, lane| *entry = Some(lane)), [21, 21]);
        // One lane: everything lands on lane zero.
        let mut active = vec![Some(1), None, Some(0)];
        assert_eq!(admission_loads(&mut active, 1, [0], |entry| *entry, |entry, lane| *entry = Some(lane)), [3, 0]);
        assert_eq!(active, [Some(0), None, Some(0)]);
    }

    #[test]
    fn startup_queue_validation_precedes_readiness() {
        use crate::shared::prefill_share::DecodeShareArgs;
        let ready_count = std::cell::Cell::new(0);
        let ready = || { ready_count.set(ready_count.get() + 1); Ok(()) };
        let error = finish_startup::<()>(&DecodeShareArgs { decode_share: 1.0 }, ready).err().unwrap();
        assert!(error.to_string().contains("--decode-share must be in [0, 1)"));
        assert_eq!(ready_count.get(), 0, "failed startup must not publish Ready");
        let queue = finish_startup::<()>(&DecodeShareArgs { decode_share: 0.2 }, ready).unwrap();
        assert!(queue.is_empty());
        assert_eq!(ready_count.get(), 1, "successful startup publishes Ready exactly once");
    }

    #[test]
    fn packing_group_matches_boot_sized_suffix_arena_through_c64() {
        use cuteafd_loader_deepseek::placement::families::deepseek_v41::owners::packed_suffix_rows;
        for concurrency in [16, 33, 64] {
            let limits = packing_limits(crate::shared::prefill_packing::PackingMode::Unrestricted,
                4096, 1048576, None, NATIVE_COORDINATOR_EXACT_CAP);
            let chunks = vec![(0, 32); concurrency + 1];
            assert!(packing_group_fits(&chunks[..concurrency], &limits, concurrency));
            assert!(!packing_group_fits(&chunks, &limits, concurrency));
            let groups = crate::shared::prefill_packing::groups(chunks.len(), |range|
                packing_group_fits(&chunks[range], &limits, concurrency));
            assert_eq!(groups, [0..concurrency, concurrency..concurrency + 1]);
            for range in groups {
                let rows: usize = chunks[range.clone()].iter().map(|(_, rows)| rows.min(&128)).sum();
                assert!(range.len() <= concurrency);
                assert!(rows <= packed_suffix_rows(limits.chunk_rows as u64, concurrency as u64) as usize);
            }
            let long = vec![(0, 129); concurrency];
            for range in crate::shared::prefill_packing::groups(long.len(), |range|
                packing_group_fits(&long[range], &limits, concurrency)) {
                let rows = range.len() * 128;
                assert!(rows <= packed_suffix_rows(limits.chunk_rows as u64, concurrency as u64) as usize);
            }
        }
        let limits = packing_limits(crate::shared::prefill_packing::PackingMode::Unrestricted,
            4096, 1048576, None, NATIVE_COORDINATOR_EXACT_CAP);
        assert!(!packing_group_fits(&[(0, 1)], &limits, 65));
        assert!(!packing_group_fits(&[(0, 1)], &limits, 0));
    }

    /// The serve loop's decode-share contract, at its source (#953):
    /// - prefill rounds run only between `decode_round` calls (both lanes
    ///   joined at completed boundaries), so a call never shares the slots or
    ///   the prefill link with a lane round;
    /// - share 0 is static: whole prompts, no clocks, no debt, no deadline;
    /// - images reach the queue only from `media.poll` (features installed);
    ///   a request whose frontier still needs encodes parks at the encoder;
    /// - queued prompts hold their slots against admission and idling.
    #[test]
    fn serve_runs_rounds_between_drained_decode_rounds_and_share_zero_is_static() {
        let source = include_str!("scheduler.rs");
        let serve = &source[source.find("pub(super) fn serve<'w, 'a, P: ServingTarget<'w, 'a>>").unwrap()..];
        let serve = &serve[..serve.find("\n/// Process-wide device-terminal instrumentation.").unwrap()];
        let round = serve.find("if prefills.due(").unwrap();
        let decode = serve.find("P::decode_round(").unwrap();
        assert!(round < decode, "a round runs at the boundary before the decode round");
        assert_eq!(serve.matches("P::decode_round(").count(), 1);
        assert_eq!(serve.matches("slot_prefill::round(&mut prefills, &turn, &mut round, prepare_round::<P>)").count(), 1);
        let code = source.split("#[cfg(test)]\nmod sampling_tests").next().unwrap();
        assert_eq!(code.matches("pack_waiting::<P>(").count(), 1);
        let adapter = code.split_once("impl<'w, 'a, P: ServingTarget<'w, 'a>> slot_prefill::Host").unwrap().1
            .split_once("
}").unwrap().0;
        for hook in [
            "ensure!(!waiting.prepared.job.events.is_closed(), super::ClientGone);",
            "fn needs_reset(&self, error: &anyhow::Error) -> bool { round_failure::needs_reset(error) }",
            "fn progress(&self) { stall::tick(); }",
            "fn check_drain<R>(&self, result: Result<R>) -> Result<R> { lanes::check_drain(self.lib, result) }",
        ] {
            assert!(adapter.contains(hook), "missing native prefill hook {hook}");
        }
        // A prompt deferred behind a pending snapshot wakes the lanes (#976 review A2),
        // but only once it is admissible: a waiter blocked on a donor still in
        // `prefills` must not stop lane 0 at round 0.
        assert!(serve.contains("host_pending(media.full(), !media.backlog.is_empty(), &prefix_waiters, &donors, minimum)"));
        assert!(!serve.contains("|| !prefix_waiters.is_empty(),"),
            "a blocked prefix waiter must not set host_pending: lane 0 stops at round 0 with \
             StopReason::Admission and spins");
        // Queued prompts decode on the lane they were announced on (review A4).
        assert!(serve.contains("prefills.iter().filter_map(|queued| queued.request()).map(|waiting| waiting.ticket.lane()),"));
        assert!(serve.contains("Ok((constraint, decoder, reserve)) => { loads[lane] += 1; prefills.push("));
        assert!(serve[round..decode].contains("prefills.settle("));
        let admit = &source[source.find("    fn admit(&mut self, slot: usize, waiting: Waiting<'a>").unwrap()..];
        let admit = &admit[..admit.find("\n    }\n").unwrap()];
        assert!(admit.contains("let lane = ticket.lane();") && !admit.contains("assign("), "{admit}");
        // Share 0: no clock, no debt, no deadline.
        assert!(serve.contains("let whole = args.decode_share.decode_share == 0.0;"));
        assert!(serve.contains("let cycle = (!whole && !prefills.is_empty()).then(Instant::now);"));
        assert!(serve.contains("prefill_due: cycle.map("));
        assert!(serve.contains("if let Some(started) = cycle { prefills.stepped("));
        assert_eq!(serve.matches("prefills.stepped(").count(), 1);
        // The previous whole-prompt prefill is the share-0 chunk.
        let host = &source[source.find("    fn run(&mut self, waiting: &mut Waiting<'a>").unwrap()..];
        let host = &host[..host.find("\n    }\n").unwrap()];
        assert!(host.contains("if self.whole ||") && host.contains("super::prefill(self.lib"), "{host}");
        assert!(host.contains("queue::advance(&mut step, cursor, false)"));
        // Images: queued only once installed; the encoder path never pushes.
        let media = serve.find("if resume < prepared.tokens.len() {").unwrap();
        let parked = &serve[media..media + serve[media..].find("continue;").unwrap()];
        assert!(parked.contains("media.enqueue(leased, request_media, jobs)") && !parked.contains("prefills.push"), "{parked}");
        assert!(serve.contains("leased.into_admitted()"));
        // Queued prompts hold their slots and keep the engine busy.
        assert!(serve.contains("!prefills.iter().any(|queued| queued.slot == slot)"));
        assert!(serve.contains("+ prefills.len();"));
        assert!(serve.contains("media_slots: media.len() + prefills.len(),"));
        assert!(serve.contains("&& prefills.is_empty() { break; }"));
    }

    /// `/v1/stats` is refreshed by a throttled (1 s) publish in the serve loop.
    /// When the last prompt finishes less than 1 s after that publish, the loop
    /// blocks in `receive.blocking_recv()` with nothing admitted and the stats
    /// keep the old non-zero `prefill_queue.prefilling` until the next request
    /// arrives. Going idle must publish the serving stats, as it already pushes
    /// the console gauges.
    #[test]
    fn going_idle_publishes_the_serving_stats() {
        let source = include_str!("scheduler.rs");
        let code = source.split("#[cfg(test)]\nmod sampling_tests").next().unwrap();
        let start = code.find("// Going idle: publish final occupancy").expect("the idle site");
        let idle = &code[start..start + code[start..].find("receive.blocking_recv()").expect("the idle wait")];
        assert!(idle.contains("stats.lock()") && idle.contains("serving_stats("),
            "going idle must publish the serving stats (prefill_queue.prefilling stays stale otherwise): {idle}");
        // Finding 1 & 2 + Review #4844 contracts: decode-round offer() runs before
        // cycle/decode_started/census_started, and prefill rounds pass turn.prefill_excluded()
        // without outer pre-round or per-chunk wrapper offers (each prefill unit offers once).
        let serve = &code[code.find("pub(super) fn serve<'w, 'a, P: ServingTarget<'w, 'a>>").unwrap()..];
        let decode_block = &serve[serve.find("let room = requests.cache().check_append_capacity").unwrap()..
            serve.find("P::decode_round(").unwrap()];
        let decode_offer = decode_block.find("offer()?;").expect("decode round offers turn");
        let census_at = decode_block.find("let census_started =").expect("census_started");
        let cycle_at = decode_block.find("let cycle =").expect("cycle");
        let decode_started_at = decode_block.find("let decode_started =").expect("decode_started");
        assert!(decode_offer < census_at && decode_offer < cycle_at && decode_offer < decode_started_at,
            "decode offer() must precede census_started, cycle, and decode_started");
        let prefill_block = &serve[serve.find("if prefills.due(").unwrap()..
            serve.find("prefills.settle(").unwrap()];
        assert!(prefill_block.contains("slot_prefill::round(&mut prefills, &turn,"));
        assert!(
            !prefill_block.contains("offer()?;") && !prefill_block.contains("round.offer()"),
            "prefill round must not add redundant outer offers on top of unit-level offers: {prefill_block}"
        );
    }

    /// Every V4.1 lane round hands the draft trace the same times its console
    /// round carries, and the committed ends of its seeds as context.
    #[test]
    fn lane_rounds_trace_their_console_times_and_context() {
        let source = include_str!("scheduler.rs");
        let code = source.split("#[cfg(test)]\nmod sampling_tests").next().unwrap();
        // Both serial verification paths feed one commit, trace and console tail.
        let single = code.split_once("fn single_lane_round<").unwrap().1
            .split_once("\n}\n").unwrap().0;
        let measured = single.find("let verify_us = started.elapsed().as_micros() as u64 - prepared_us;").unwrap();
        assert!(single.find("terminal.execute(SerialVerify").unwrap() < measured);
        let tail = &single[measured..];
        assert_eq!(tail.matches("|| lane_timing(lane, started, draft_us, verify_us, &seeds)").count(), 1);
        assert!(tail.contains("console_round(tally, lane, false, started, draft_us, prepare_us, verify_us,"));
        let lanes = include_str!("scheduler/independent.rs");
        assert!(lanes.contains("|| lane_timing(lane, started, draft_us, verify_us, &drafting)"));
        let timing = lane_timing(1, Instant::now(), 1500, 7000, &[(4, 11, 8192, 64), (5, 12, 131072, 64)]);
        assert_eq!((timing.lane, timing.draft_us, timing.verify_us, timing.context), (1, 1500, 7000, vec![8192, 131072]));
    }

    /// The lanes stop at their first completed boundary past the debt: an independent
    /// lane's single boundary decision (`LaneControl::decide`) takes the prefill deadline.
    #[test]
    fn independent_lanes_stop_at_the_prefill_deadline() {
        let lanes = include_str!("scheduler/independent.rs").split("#[cfg(test)]").next().unwrap();
        assert!(lanes.contains("control.run(lease, active, wake,"));
        // A past deadline after one round stops the lane; `prefill_due` itself needs a round.
        let past = Wake { prefill_due: Some(Instant::now()), ..Default::default() };
        assert!(!past.prefill_due(0) && past.prefill_due(1));
    }

    #[test]
    fn packing_preserves_cold_replay_and_pending_prefixes() {
        use cuteafd_api::openai::probe::{Probe, ProbeColdStep, ProbeSpec};
        assert!(packing_probe_allowed(&None));
        assert!(packing_probe_allowed(&Some(Probe::new(ProbeSpec { cold: true, ..Default::default() }))));
        let replay = Probe::new(ProbeSpec { cold: true,
            cold_steps: vec![ProbeColdStep { end: 4, decode: false }], ..Default::default() });
        assert!(!packing_probe_allowed(&Some(replay)));
        let lossless = Probe::new(ProbeSpec { cold: true, record_rows: 128, top_k: 2, ..Default::default() });
        assert!(!packing_probe_allowed(&Some(lossless)));
        let first_row = Probe::new(ProbeSpec { cold: true, record_first: true, ..Default::default() });
        assert!(!packing_probe_allowed(&Some(first_row)));
        assert!(pending_prefix_hit(&[1, 2, 3], &[1, 2]));
        assert!(pending_prefix_hit(&[1, 2], &[1, 2]));
        assert!(!pending_prefix_hit(&[1, 3], &[1, 2]));
        assert!(!pending_prefix_hit(&[1], &[1, 2]));
        assert!(!pending_prefix_hit(&[1], &[]));
    }

    fn prepared(prompt: &[u32]) -> admission::Prepared {
        let (job, _output) = crate::shared::qwen::scheduler::testing::native_request("", 1);
        let (request, media, jobs) = admission::prepare(job, prompt.to_vec(), Default::default()).unwrap();
        admission::Prepared { request, media, jobs }
    }

    #[test]
    fn thinking_prompt_mark_honors_capture_limits_probes_retries_and_pending_donors() {
        use cuteafd_api::openai::{PrefixCacheSource, probe::{Probe, ProbeColdStep, ProbeSpec}};
        let mut ids = (0..64).collect::<Vec<u32>>();
        ids.push(128_821);
        let mut donor = prepared(&ids).request;
        donor.job.prefix_cache_source = PrefixCacheSource::before_last_token();
        assert_eq!(prompt_mark(&donor, None), 65);
        assert_eq!(prompt_mark(&donor, Some(66)), 65);
        assert_eq!(prompt_mark(&donor, Some(65)), 65);
        let end = prompt_mark(&donor, Some(64));
        assert_eq!(end, 64);
        assert!(retain_prompt(&donor, 0, end, Some(64)));
        assert!(!retain_prompt(&donor, end, end, Some(64)), "exact retry must not recapture the mark");
        ids[64] = 128_822;
        ids.push(7);
        let waiters = std::collections::VecDeque::from([prepared(&ids)]);
        assert!(prefix_waiters_blocked(&waiters, &[&donor], Some(64)));
        assert!(!host_pending(false, false, &waiters, &[&donor], Some(64)));
        assert!(!prefix_waiters_blocked(&waiters, &[&donor], Some(65)));
        assert!(!prefix_waiters_blocked(&waiters, &[&donor], None));
        for spec in [
            ProbeSpec { cold: true, ..Default::default() },
            ProbeSpec { prompt_ids: Some(donor.tokens.clone()), ..Default::default() },
            ProbeSpec { score_from: Some(4), ..Default::default() },
            ProbeSpec { cold_steps: vec![ProbeColdStep { end: 65, decode: false }], ..Default::default() },
        ] {
            donor.job.probe = Some(Probe::new(spec));
            assert_eq!(prompt_mark(&donor, Some(64)), 65);
        }
    }

    /// Every prompt a packed pass finished reports one step with the rows of them all; one the
    /// pass failed, or did not hold, reports none.
    #[test]
    fn a_packed_pass_is_one_reported_step_of_all_its_rows() {
        use cuteafd_api::openai::probe::{Probe, ProbeSpec};
        let probes = [(); 4].map(|()| Probe::new(ProbeSpec::default()));
        let prompts = [300, 5_000, 200, 70].iter().zip(&probes).map(|(&rows, probe)| {
            let mut prompt = prepared(&vec![1; rows]).request;
            if rows == 300 { prompt.job.prefix_cache_source = cuteafd_api::openai::PrefixCacheSource::before_last_token(); }
            prompt.job.probe = Some(probe.clone());
            prompt
        }).collect::<Vec<_>>();
        let admitted = prompts.iter().enumerate()
            .map(|(slot, prompt)| (prompt, CacheLease::unbound_for_test(slot), false)).collect::<Vec<_>>();
        let scores = || RetainedScores::new(1, vec![0; 4]).unwrap();
        let out = [(0, Ok(scores())), (2, Ok(scores())), (3, Err(anyhow::anyhow!("no scores")))].into_iter().collect();
        report_packed(&admitted, &[0, 2, 3], &out, Some(64));
        assert_eq!(probes.map(|probe| probe.record().prefill_steps), [vec![569], vec![], vec![569], vec![]]);
        let packer = include_str!("scheduler.rs").split_once("\nfn report_packed(").unwrap().0;
        assert!(packer.contains("report_packed(admitted, indices, &out, minimum);"));
    }

    /// A `prefix_waiter` blocked on a donor still in `prefills` is not
    /// admissible, so it must not set `host_pending`: `Wake::ready` would return
    /// `true` at `round_id == 0` and lane 0 would stop with
    /// `StopReason::Admission` without executing a decode step, spinning until
    /// the donor's decode debt drains.
    #[test]
    fn prefix_waiters_blocked_on_in_flight_donor_do_not_trigger_round_zero_admission_spin() {
        let waiters = std::collections::VecDeque::from([prepared(&[1, 2, 3, 4])]);
        let donor = prepared(&[1, 2]);
        let donors = [&donor.request];
        assert!(prefix_waiters_blocked(&waiters, &donors, Some(1)), "the donor is still prefilling");
        assert!(!host_pending(false, false, &waiters, &donors, Some(1)),
            "a blocked waiter is not host_pending: no round-0 Admission spin");
        let wake = Wake { host_pending: false, ..Default::default() };
        assert!(!wake.ready(1, 16, false, 0), "no work done: lane 0 must decode");
    }

    /// The companion: the moment the donor publishes its snapshot (it leaves
    /// `prefills`), the waiter IS admissible and wakes the lanes at the next
    /// boundary (#976 review A2 liveness).
    #[test]
    fn a_blocked_prefix_waiter_wakes_once_its_donor_publishes() {
        let waiters = std::collections::VecDeque::from([prepared(&[1, 2, 3, 4])]);
        let donor = prepared(&[1, 2]);
        assert!(prefix_waiters_blocked(&waiters, &[&donor.request], Some(1)));
        // The donor left `prefills`: the waiter is admissible and wakes the lanes.
        let none: [&Prompt; 0] = [];
        assert!(!prefix_waiters_blocked(&waiters, &none, Some(1)));
        assert!(host_pending(false, false, &waiters, &none, Some(1)));
        assert!(Wake { host_pending: true, ..Default::default() }.ready(1, 16, false, 0));
    }

    /// An unrelated donor does not block a waiter, and the media backlog wakeup
    /// is unchanged.
    #[test]
    fn an_unrelated_donor_does_not_block_a_waiter_and_media_backlog_still_wakes() {
        let waiters = std::collections::VecDeque::from([prepared(&[9, 9, 9])]);
        let donor = prepared(&[1, 2]);
        let none: [&Prompt; 0] = [];
        assert!(!prefix_waiters_blocked(&waiters, &[&donor.request], Some(1)), "no shared prefix: admissible");
        assert!(host_pending(false, false, &waiters, &[&donor.request], Some(1)));
        let empty = std::collections::VecDeque::new();
        assert!(host_pending(false, true, &empty, &none, Some(1)), "an image backlog still wakes the lanes");
        assert!(!host_pending(true, true, &empty, &none, Some(1)), "a full encoder does not");
        assert!(!host_pending(false, false, &empty, &none, Some(1)));
    }

    #[test]
    fn a_queued_image_donor_does_not_block_a_waiter() {
        let waiters = std::collections::VecDeque::from([prepared(&[1, 2, 3, 4])]);
        let mut donor = prepared(&[1, 2]).request;
        assert!(prefix_waiters_blocked(&waiters, &[&donor], Some(1)));
        let span = cuteafd_core::MediaSpan { start: 1, len: 1, key: cuteafd_core::ImageKey([1; 32]).into() };
        donor.keys = ImageKeys::new(&donor.tokens, VOCAB as u32, &[span]).unwrap();
        assert!(!prefix_waiters_blocked(&waiters, &[&donor], Some(1)), "an image donor publishes no text snapshot");
        assert!(host_pending(false, false, &waiters, &[&donor], Some(1)));
        assert!(!prefix_deferred(&waiters[0].request, [&donor].into_iter(), Some(1)));
    }

    #[test]
    fn packed_prefill_caps_taps_and_unknown_exact_routes_without_rechunking() -> Result<()> {
        use crate::shared::prefill_packing::{groups, plan, PackingMode};
        let chunks = [(0, 29), (0, 40), (0, 129), (0, 7)];
        let split = |mode, taps| {
            let limits = packing_limits(mode, 256, 1048576, taps, NATIVE_COORDINATOR_EXACT_CAP);
            groups(chunks.len(), |range| plan(&chunks[range], &limits).is_ok())
        };
        assert_eq!(split(PackingMode::Unrestricted, None), [0..4]);
        assert_eq!(split(PackingMode::Unrestricted, Some(128)), [0..2, 2..3, 3..4]);
        assert_eq!(split(PackingMode::Exact, None), [0..1, 1..2, 2..3, 3..4]);
        assert_eq!(split(PackingMode::Exact, Some(4096)), [0..1, 1..2, 2..3, 3..4]);
        let (send, receive) = mpsc::unbounded_channel::<usize>();
        drop(receive);
        let mut completed = Vec::new();
        let outcomes = crate::shared::prefill_packing::finish_members(3, Ok, &mut |member, row| {
            completed.push(row);
            Ok(if member == 1 && send.is_closed() { Err(anyhow::anyhow!("cancelled")) } else { Ok(()) })
        })?;
        assert_eq!(completed, [0, 1, 2]);
        assert!(outcomes[0].is_ok() && outcomes[1].is_err() && outcomes[2].is_ok());
        Ok(())
    }

    #[test]
    fn native_exact_inventory_fails_closed_for_small_member_and_wide_partner() -> Result<()> {
        use crate::shared::prefill_packing::{groups, plan, PackingMode};
        let names = ["engram", "ffn_up", "ffn_down", "main", "q_a", "q_b", "kv", "o_b", "o_a",
            "index_q", "q_b_tp2", "o_b_tp2", "ffn_tp2_up", "ffn_tp2_down"];
        let mut manifest = serde_json::json!({"projections": names.map(|name| serde_json::json!({"name":name})),
            "hc_project": {}, "hc_lagged": {}});
        let cap = native_coordinator_exact_cap(&manifest)?;
        assert_eq!(cap, 0);
        let chunks = [(0, 64), (0, 129)];
        let limits = packing_limits(PackingMode::Exact, 256, 1048576, None, cap);
        assert_eq!(groups(2, |range| plan(&chunks[range], &limits).is_ok()), [0..1, 1..2]);
        manifest["projections"].as_array_mut().unwrap().push(serde_json::json!({"name":"new_projection"}));
        assert!(native_coordinator_exact_cap(&manifest).is_err());
        manifest["projections"].as_array_mut().unwrap().pop();
        manifest["projections"].as_array_mut().unwrap().remove(0);
        assert!(native_coordinator_exact_cap(&manifest).is_err());
        Ok(())
    }

    /// Position-sensitive logits so different absolute indices and rows differ.
    fn rows(count: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(count * ROW_BYTES);
        for row in 0..count {
            for token in 0..VOCAB {
                let value = (((row * 31 + token * 7) % 23) as f32) * 0.25;
                bytes.extend_from_slice(&value.to_ne_bytes());
            }
        }
        bytes
    }

    #[test]
    fn verification_probe_records_only_emitted_predictions() -> Result<()> {
        use cuteafd_api::openai::probe::{Probe, ProbeSpec};
        let batch = ScoreRows::new(VOCAB, rows(4))?;
        // A second lane member starts at batch offset 1. Match the final
        // draft at EOS or the length limit, or finish with a correction/bonus.
        for (last, target, remaining, committed, emitted) in [
            (1, 1, 44, 3, 2), (7, 7, 2, 3, 2), (7, 1, 44, 2, 2), (7, 7, 44, 3, 3),
        ] {
            let decision = cuteafd_core::verify_dspark_greedy(&[10699, 32, last], &[32, target, 1], 1, remaining).unwrap();
            assert_eq!(decision.accepted_inputs, committed);
            assert_eq!(decision.emitted.len(), emitted);
            for limit in [84, 85, 128] {
                let probe = Probe::new(ProbeSpec { record_rows: limit, ..Default::default() });
                record_verification_rows(&probe, &decision, 84, 1567, &batch, 1)?;
                let record = probe.record();
                assert_eq!(record.rows.len(), emitted.min(limit - 84));
                for (j, row) in record.rows.iter().enumerate() {
                    assert_eq!(row.position, 1567 + j);
                    assert_eq!(row.hash, cuteafd_api::openai::probe::summarize(
                        row.position, &batch.retain(1 + j)?.logits()?, 1, &[]).hash);
                }
            }
        }
        Ok(())
    }

    /// Two members in one round: the anchor row offsets differ from the
    /// generated indices, and every draw must follow the absolute emitted
    /// position rather than the batch row.
    #[test]
    fn sample_target_rows_keys_draws_on_absolute_position() {
        let batch = ScoreRows::new(VOCAB, rows(5)).unwrap();
        let params =
            cuteafd_core::TargetSamplingParams::new(0.9, 0.97, Some(8), 0.02, 4242).unwrap();
        assert!(!params.is_greedy());

        // Member A: anchor at batch row 0, generated index 0.
        let a = sample_target_rows(&batch, 0, &[0, 0], params, 0).unwrap();
        // Member B: anchor at batch row 2, generated index 100.
        let b = sample_target_rows(&batch, 2, &[0, 0, 0], params, 100).unwrap();
        assert_eq!(a.len(), 2);
        assert_eq!(b.len(), 3);
        assert_eq!(a[0], batch.sample(0, None, params, 0).unwrap());
        assert_eq!(a[1], batch.sample(1, None, params, 1).unwrap());
        assert_eq!(b[0], batch.sample(2, None, params, 100).unwrap());
        assert_eq!(b[1], batch.sample(3, None, params, 101).unwrap());
        assert_eq!(b[2], batch.sample(4, None, params, 102).unwrap());

        // Sensitivity: keying member B on the row index (the classic wiring
        // bug) must be distinguishable from keying it on the emitted index.
        let row_keyed: Vec<u32> = (0..3)
            .map(|index| batch.sample(2 + index, None, params, (2 + index) as u64).unwrap())
            .collect();
        assert_ne!(b, row_keyed, "offset-keyed draws must not match emitted-index draws");
    }

    /// P0-A seam: a device-selected round consumes K1's ids for **every** row,
    /// constrained or not, and never reaches the CPU recompute. Re-deriving a
    /// masked row needs logits the device path deliberately did not download, so
    /// this is what keeps a constrained greedy round from failing at commit.
    #[test]
    fn device_selected_rows_consume_ids_without_downloading_logits() {
        // Six greedy rows: rows 1 and 4 are constrained, the rest are not.
        let greedy = vec![true; 6];
        let ids: Vec<u32> = vec![5, 3, 7, 1, 4, 2];
        let scores: Vec<f32> = vec![1.0; 6];
        let logits = cuteafd_ffi::CuteafdDeviceBuffer {
            ptr: std::ptr::null_mut(),
            bytes: 0,
            ..Default::default()
        };
        let sampled = crate::families::deepseek_v41::v41_target_head::SampledTargetRows {
            ids: ids.clone(),
            scores,
            status: vec![0u32; 6],
            status_detail: vec![0u32; 6],
            logits,
        };
        let next = ScoreRows::from_sampled(VOCAB, &sampled, &greedy).unwrap();

        // The device path returns exactly K1's ids and must not invoke the CPU
        // selection, whose failure is the "requires full logits" error below.
        let selected = select_target_row(&next, 0, 6, SampleSource::DeviceSelected, || {
            Err(anyhow::anyhow!("the device path must not recompute a row"))
        })
        .unwrap();
        assert_eq!(&selected[..], &ids[..]);
        // Borrowed, not copied: the ids already live in the batch.
        assert!(matches!(selected, std::borrow::Cow::Borrowed(_)));

        // A batch built from device ids has no row bytes, so the CPU recompute
        // the pre-fix commit code used is exactly what fails here.
        let err = next.select(1, Some(&[0xFFFF_FFFFu32])).unwrap_err();
        assert!(err.to_string().contains("requires full logits"), "unexpected error: {err}");

        // The same seam still serves the CPU path when it is the source.
        let cpu = select_target_row(&next, 0, 6, SampleSource::CpuRecomputed, || Ok(vec![42; 6]))
            .unwrap();
        assert_eq!(&cpu[..], &[42u32; 6]);

        // Sensitivity: the CPU closure must not be called for a device round.
        let mut called = false;
        let _ = select_target_row(&next, 0, 1, SampleSource::DeviceSelected, || {
            called = true;
            Ok(vec![0])
        });
        assert!(!called, "device-selected rows must not consult the CPU recompute");
    }

    /// The chunk-4a routing table: one row per kernel class, asserted by the
    /// production router rather than by prose. Each expected route names the
    /// kernels the row takes (design §4.6 and the kernel eligibility blocks in
    /// `sampling_gpu.cu`).
    #[test]
    fn the_per_row_router_selects_the_documented_kernel_class() {
        use cuteafd_core::TargetSamplingParams;
        // The four required stochastic profiles, plus greedy, top_k == 1 and
        // the unservable band.
        let cases: Vec<(&str, TargetSamplingParams, SamplingRoute)> = vec![
            ("greedy (no temperature)", TargetSamplingParams::greedy(), SamplingRoute::DeviceGreedy),
            ("top_k == 1 is greedy", TargetSamplingParams::new(0.9, 1.0, Some(1), 0.0, 1).unwrap(),
                SamplingRoute::DeviceGreedy),
            ("temperature only", TargetSamplingParams::new(0.7, 1.0, None, 0.0, 1).unwrap(),
                SamplingRoute::DeviceFastPath),
            ("temperature 0.2 + top_p 0.95",
                TargetSamplingParams::new(0.2, 0.95, None, 0.0, 1).unwrap(),
                SamplingRoute::DeviceOrdered),
            ("temperature 0.7 + top_p 0.9",
                TargetSamplingParams::new(0.7, 0.9, None, 0.0, 1).unwrap(),
                SamplingRoute::DeviceOrdered),
            ("temperature 0.7 + min_p 0.05",
                TargetSamplingParams::new(0.7, 1.0, None, 0.05, 1).unwrap(),
                SamplingRoute::DeviceFastPath),
            ("temperature 0.7 + top_k 40",
                TargetSamplingParams::new(0.7, 1.0, Some(40), 0.0, 1).unwrap(),
                SamplingRoute::DeviceOrdered),
            ("top_k at K5's kBlock limit",
                TargetSamplingParams::new(0.7, 1.0, Some(256), 0.0, 1).unwrap(),
                SamplingRoute::DeviceOrdered),
            ("top_k above K5's retained table",
                TargetSamplingParams::new(0.7, 1.0, Some(300), 0.0, 1).unwrap(),
                SamplingRoute::CpuFallback),
            ("top_k above the retained table with top_p < 1",
                TargetSamplingParams::new(0.7, 0.9, Some(300), 0.0, 1).unwrap(),
                SamplingRoute::CpuFallback),
        ];
        for (name, params, expected) in &cases {
            assert_eq!(sampling_route(*params), *expected, "{name}");
        }
        // A row the router calls device-served must be one the FFI validator
        // would accept, because the whole batch is rejected otherwise: every
        // device route moves `top_k` into the retained-table range and leaves the
        // ranges alone.
        for (name, params, route) in &cases {
            if !route.device_served() {
                continue;
            }
            let top_k = params.top_k().map_or(0, |k| k as u32);
            assert!(top_k <= crate::families::deepseek_v41::v41_target_head::SAMPLING_MAX_RETAINED,
                "{name} must not exceed K5's retained table");
            assert!(params.temperature().is_finite() && params.temperature() <= 2.0, "{name}");
            assert!(params.top_p().is_finite() && params.top_p() > 0.0 && params.top_p() <= 1.0,
                "{name}");
            assert!(params.min_p().is_finite() && params.min_p() <= 1.0, "{name}");
        }
    }

    /// A mixed round is routed per **row**, not per round: greedy, fast-path,
    /// ordered and fallback rows coexist, and the plan's device-facing blocks
    /// carry each row's own parameters.
    #[test]
    fn a_mixed_round_routes_every_row_by_its_own_parameters() {
        use cuteafd_core::TargetSamplingParams;
        let greedy = TargetSamplingParams::greedy().with_seed(1);
        let fast = TargetSamplingParams::new(0.7, 1.0, None, 0.05, 2).unwrap();
        let ordered = TargetSamplingParams::new(0.7, 1.0, Some(40), 0.0, 3).unwrap();
        let fallback = TargetSamplingParams::new(0.7, 1.0, Some(300), 0.0, 4).unwrap();
        let mut mask = vec![0u32; VOCAB.div_ceil(32)];
        mask[0] = 0b1111;
        let members = vec![
            SamplingMember { params: greedy, base_position: 100, row_masks: vec![None, None] },
            SamplingMember { params: fast, base_position: 0, row_masks: vec![None] },
            SamplingMember { params: ordered, base_position: 7, row_masks: vec![None, None, None] },
            SamplingMember { params: fallback, base_position: 50, row_masks: vec![None] },
        ];
        let inputs = vec![vec![0, 0], vec![0], vec![0, 0, 0], vec![0]];
        let plan = build_target_sampling_plan(&members, &inputs).unwrap();
        assert_eq!(plan.route, vec![
            SamplingRoute::DeviceGreedy, SamplingRoute::DeviceGreedy,
            SamplingRoute::DeviceFastPath,
            SamplingRoute::DeviceOrdered, SamplingRoute::DeviceOrdered, SamplingRoute::DeviceOrdered,
            SamplingRoute::CpuFallback,
        ]);
        // Per-row parameters travel with their own row, at their own absolute
        // position, and a fallback row's device-facing block is device-neutral.
        let positions: Vec<u64> = plan.rows.iter().map(|r| r.row.position).collect();
        assert_eq!(positions, vec![100, 101, 0, 7, 8, 9, 50]);
        assert_eq!(plan.rows[4].row.top_k, 40);
        assert_eq!(plan.rows[4].row.temperature, 0.7);
        assert_eq!(plan.rows[6].row.top_k, 0, "a fallback row's device block is a no-op");
        assert_eq!(plan.rows[6].row.temperature, 0.0);
        assert_eq!(plan.rows[6].row.mask_row, cuteafd_ffi::CUTEAFD_V41_SAMPLER_NO_MASK_ROW);
        assert_ne!(plan.rows[6].row.flags & cuteafd_ffi::CUTEAFD_V41_SAMPLER_FLAG_GREEDY, 0,
            "the fallback block is a greedy no-op");
        // The request's own values survive in the plan for the CPU re-sample.
        assert_eq!(plan.params[6].top_k(), Some(300));
        assert_eq!(plan.position[6], 50);
        // The route decides the device requirement, and the fallback row's
        // route is the only one that is not device-served.
        assert_eq!(plan.route.iter().filter(|route| route.device_served()).count(), 6);
        assert!(plan.routes_need_ordered_tail());
    }

    /// A round where every row is unservable stays on the CPU path; a round with
    /// one servable row uses the device terminal and falls back only the
    /// unservable row. This is the per-row policy, stated as a property.
    #[test]
    fn a_single_unservable_row_falls_back_per_row_not_per_round() {
        use cuteafd_core::TargetSamplingParams;
        let unservable = TargetSamplingParams::new(0.7, 1.0, Some(300), 0.0, 1).unwrap();
        let servable = TargetSamplingParams::new(0.7, 0.9, None, 0.0, 2).unwrap();
        let members = |params: cuteafd_core::TargetSamplingParams| SamplingMember {
            params, base_position: 0, row_masks: vec![None],
        };
        let all = build_target_sampling_plan(&[members(unservable)], &[vec![0]]).unwrap();
        assert!(!all.routes_need_device_terminal(),
            "an all-fallback round must keep the CPU path");
        let mixed = build_target_sampling_plan(
            &[members(unservable), members(servable)], &[vec![0], vec![0]]).unwrap();
        assert!(mixed.routes_need_device_terminal(),
            "one servable row is enough to use the device terminal");
        assert_eq!(mixed.planned_fallback_count(), 1);
    }

    /// The fallback row is re-sampled with the request's own parameters and the
    /// row's own mask and absolute position -- not with the device-facing
    /// substitution, and not at a batch-relative position.
    #[test]
    fn a_fallback_row_is_re_sampled_from_its_own_values() {
        use cuteafd_core::TargetSamplingParams;
        let params = TargetSamplingParams::new(0.7, 1.0, Some(300), 0.0, 4242).unwrap();
        let member = SamplingMember { params, base_position: 900, row_masks: vec![None] };
        let plan = build_target_sampling_plan(&[member], &[vec![0]]).unwrap();
        assert!(plan.planned_fallback(0));
        assert_eq!(plan.params[0].top_k(), Some(300));
        assert_eq!(plan.params[0].seed(), 4242);
        assert_eq!(plan.position[0], 900);
        assert_eq!(plan.mask[0], None);

        // The CPU value the fallback must reproduce, over a real logit row.
        let mut logits = vec![-6.0f32; VOCAB];
        logits[5] = 4.0;
        logits[17] = 3.5;
        let expected = params.select_token(&logits, None, 900).unwrap() as u32;
        let batch = ScoreRows::new(VOCAB, logits.iter().flat_map(|value| value.to_ne_bytes()).collect())
            .unwrap();
        assert_eq!(batch.sample(0, None, plan.params[0], plan.position[0]).unwrap(), expected);
        // The position decides the draw: the seeded uniform at the row's own
        // absolute position must differ from the batch-relative one, which is
        // the wiring this pins.
        assert_ne!(params.random_uniform(900).to_bits(), params.random_uniform(0).to_bits(),
            "the fallback draw must be keyed on the row's absolute position");
        assert_eq!(batch.sample(0, None, plan.params[0], 0).unwrap(),
            params.select_token(&logits, None, 0).unwrap() as u32,
            "a batch-relative draw is a different value");
    }

    /// The fallback counters are exported, monotonic and cumulative, so an
    /// operator can see a fallback that no log line happened to catch.
    #[test]
    fn fallback_instrumentation_is_exported() {
        let before = sampling_stats::snapshot();
        sampling_stats::record_round(true, 3, 1);
        sampling_stats::record_refused(2);
        let after = sampling_stats::snapshot();
        let field = |value: &serde_json::Value, name: &str| value[name].as_u64().unwrap();
        assert_eq!(field(&after, "device_rounds"), field(&before, "device_rounds") + 1);
        assert_eq!(field(&after, "device_rows"), field(&before, "device_rows") + 3);
        assert_eq!(field(&after, "planned_fallback_rows"),
            field(&before, "planned_fallback_rows") + 1);
        assert_eq!(field(&after, "refused_fallback_rows"),
            field(&before, "refused_fallback_rows") + 2);
        assert_eq!(field(&after, "cpu_fallback_rounds"), field(&before, "cpu_fallback_rounds"));
    }

    /// Compact all-greedy rounds execute device checked argmax (`execute_greedy`
    /// / `execute_shared_greedy`) without downloading full logits, so they must
    /// never increment `cpu_fallback_rounds`. Actual whole-round CPU fallbacks
    /// (all rows unservable, probe row capture, or layouts lacking the sampled
    /// terminal for non-compact rounds) must still increment `cpu_fallback_rounds`.
    #[test]
    fn compact_greedy_rounds_are_not_counted_as_cpu_fallbacks() {
        use cuteafd_core::TargetSamplingParams as P;
        let field = |value: &serde_json::Value, name: &str| value[name].as_u64().unwrap();
        let greedy = P::greedy();
        let fast = P::new(0.7, 1.0, None, 0.05, 2).unwrap();
        let ordered = P::new(0.7, 0.9, Some(40), 0.0, 3).unwrap();
        let unservable = P::new(0.7, 1.0, Some(300), 0.0, 4).unwrap();

        // Compact rounds: all-greedy, unconstrained, untraced, no probe rows —
        // regardless of whether the layout has the sampled terminal.
        for supports_terminal in [true, false] {
            assert_eq!(
                classify_round_sampling(supports_terminal, false, false, [(false, greedy)]),
                RoundSamplingPath::CompactGreedy
            );
            assert_eq!(
                classify_round_sampling(
                    supports_terminal,
                    false,
                    false,
                    [(false, greedy), (false, P::new(0.9, 1.0, Some(1), 0.0, 9).unwrap())],
                ),
                RoundSamplingPath::CompactGreedy
            );
        }

        // Non-compact device-servable shapes use the device sampled terminal.
        for members in [
            vec![(true, greedy)],
            vec![(false, fast)],
            vec![(false, ordered)],
            vec![(true, ordered)],
            vec![(false, greedy), (false, unservable)],
            vec![(false, fast), (false, unservable)],
        ] {
            assert_eq!(
                classify_round_sampling(true, false, false, members.clone()),
                RoundSamplingPath::DeviceSampled
            );
            // Without a sampled terminal, non-compact shapes fall back to CPU.
            assert_eq!(
                classify_round_sampling(false, false, false, members),
                RoundSamplingPath::CpuFallback
            );
        }
        // Traced greedy leaves compact so `top_two` can be logged, taking the
        // device terminal when available and CPU fallback otherwise.
        assert_eq!(
            classify_round_sampling(true, true, false, [(false, greedy)]),
            RoundSamplingPath::DeviceSampled
        );
        assert_eq!(
            classify_round_sampling(false, true, false, [(false, greedy)]),
            RoundSamplingPath::CpuFallback
        );

        // Actual whole-round CPU fallback shapes:
        let cpu_cases: Vec<(&str, RoundSamplingPath)> = vec![
            (
                "all-unservable stochastic (top_k > 256)",
                classify_round_sampling(true, false, false, [(false, unservable)]),
            ),
            (
                "multiple constrained unservable members",
                classify_round_sampling(true, false, false, [(true, unservable), (false, unservable)]),
            ),
            (
                "traced all-unservable round",
                classify_round_sampling(true, true, false, [(false, unservable)]),
            ),
            (
                "probe rows wanted even for unconstrained greedy",
                classify_round_sampling(true, false, true, [(false, greedy)]),
            ),
            (
                "no sampled terminal for constrained greedy",
                classify_round_sampling(false, false, false, [(true, greedy)]),
            ),
            (
                "no sampled terminal for stochastic",
                classify_round_sampling(false, false, false, [(false, fast)]),
            ),
            (
                "empty member set never claims compact",
                classify_round_sampling(true, false, false, std::iter::empty()),
            ),
        ];

        // Use an isolated `SamplingStats` instance so asserting both the
        // no-op compact half and the incrementing CPU-fallback half can never
        // race process-global tests running in parallel.
        let stats = sampling_stats::SamplingStats::new();
        for _ in 0..5 {
            stats.record_logits_path(RoundSamplingPath::CompactGreedy);
        }
        let after_compact = stats.snapshot();
        assert_eq!(field(&after_compact, "cpu_fallback_rounds"), 0,
            "compact greedy rounds must not increment cpu_fallback_rounds");
        assert_eq!(field(&after_compact, "device_rounds"), 0,
            "compact greedy bypasses SamplingPlan and does not increment device_rounds");
        assert_eq!(field(&after_compact, "device_rows"), 0);
        assert_eq!(field(&after_compact, "planned_fallback_rows"), 0);
        assert_eq!(field(&after_compact, "refused_fallback_rows"), 0);

        for (index, (label, path)) in cpu_cases.iter().enumerate() {
            assert_eq!(*path, RoundSamplingPath::CpuFallback, "{label}");
            stats.record_logits_path(*path);
            let snap = stats.snapshot();
            assert_eq!(
                field(&snap, "cpu_fallback_rounds"),
                (index + 1) as u64,
                "{label} must increment cpu_fallback_rounds"
            );
            assert_eq!(field(&snap, "device_rounds"), 0, "{label}");
            assert_eq!(field(&snap, "device_rows"), 0, "{label}");
        }

        // Also verify the process-global forwarding path is a strict no-op for
        // `CompactGreedy` (safe in parallel because it does not mutate GLOBAL).
        let global_before = sampling_stats::snapshot();
        sampling_stats::record_logits_path(RoundSamplingPath::CompactGreedy);
        let global_after = sampling_stats::snapshot();
        assert_eq!(
            field(&global_after, "cpu_fallback_rounds"),
            field(&global_before, "cpu_fallback_rounds"),
            "global record_logits_path(CompactGreedy) must leave cpu_fallback_rounds unchanged"
        );
    }

    /// `round_sampling_path` wires `Active` constraints, sampling parameters,
    /// and `probe_rows_wanted` transitions into `classify_round_sampling`.
    #[test]
    fn round_sampling_path_reads_live_active_probes_and_sampling() {
        use cuteafd_api::openai::probe::{Probe, ProbeSpec};
        use cuteafd_core::TargetSamplingParams as P;
        let dir = tempfile::tempdir().unwrap();
        let vocab: serde_json::Map<String, serde_json::Value> =
            [("a", 0u32), ("b", 1)].into_iter().map(|(k, v)| (k.to_string(), v.into())).collect();
        let tok = serde_json::json!({"version":"1.0","truncation":null,"padding":null,
            "added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,
            "decoder":null,"model":{"type":"WordLevel","vocab":vocab,"unk_token":"a"}});
        std::fs::write(dir.path().join("tokenizer.json"), tok.to_string()).unwrap();

        let make_active = |id: u64, sampling: P, probe: Option<std::sync::Arc<Probe>>, generated: usize| {
            let (events, _rx) = mpsc::unbounded_channel();
            let job = NativeRequest { ignore_eos: false, min_tokens: 0, prefill_timing: None,
                image_groups: Vec::new(), prefix_cache_source: Default::default(),
                finish_detail: Default::default(), literal_spans: Vec::new(), prompt: String::new(),
                constraint: None, images: Vec::new(), media: Vec::new(), audio: Vec::new(),
                max_tokens: 16, sampling, stop_token_ids: Vec::new(), events, usage: None, probe,
            };
            let loop_abort = crate::shared::loop_abort::LoopAbortConfig::default()
                .guard(job.finish_detail.clone(), id);
            Active {
                constraint: None,
                ticket: console::Ticket::new(id, 0, None),
                lease: CacheLease::unbound_for_test(id as usize),
                job,
                decoder: cuteafd_loader_io::streaming_token_decoder(dir.path(), false).unwrap(),
                anchor: 0, generated, buffered: 0, finished: false, cacheable: false, failed: false,
                tokens: Vec::new(), image_keys: super::super::prefix::media_keys(&[], &[]).unwrap(),
                next_after_commit: None,
                reserve: KvReserve::new(
                    cuteafd_engine::reserve::ReserveConfig::new(16_384, 0, -1, 4).unwrap(),
                    UNIT_TOKENS,
                ).lease(1, 4, 1, usize::MAX).unwrap(),
                stalled: false,
                loop_abort,
            }
        };

        let greedy = P::greedy();
        let servable = P::new(0.7, 1.0, None, 0.0, 1).unwrap();
        let unservable = P::new(0.7, 1.0, Some(300), 0.0, 2).unwrap();
        let probe = Some(Probe::new(ProbeSpec { record_rows: 2, ..Default::default() }));

        let mut active: [Option<Active<'static>>; 4] = [
            Some(make_active(1, greedy, None, 0)),
            Some(make_active(2, greedy, probe, 0)),
            Some(make_active(3, servable, None, 0)),
            Some(make_active(4, unservable, None, 0)),
        ];
        // Pure unconstrained greedy -> CompactGreedy.
        assert_eq!(round_sampling_path(true, &active, &[0], false), RoundSamplingPath::CompactGreedy);
        // Greedy with active probe recording rows (generated 0 < record_rows 2) -> CpuFallback.
        assert_eq!(round_sampling_path(true, &active, &[1], false), RoundSamplingPath::CpuFallback);
        assert_eq!(round_sampling_path(true, &active, &[0, 1], false), RoundSamplingPath::CpuFallback);
        // Once probe finishes recording (generated == record_rows), returns to CompactGreedy.
        active[1].as_mut().unwrap().generated = 2;
        assert_eq!(round_sampling_path(true, &active, &[1], false), RoundSamplingPath::CompactGreedy);
        // Servable stochastic -> DeviceSampled; all-unservable -> CpuFallback; mixed -> DeviceSampled.
        assert_eq!(round_sampling_path(true, &active, &[2], false), RoundSamplingPath::DeviceSampled);
        assert_eq!(round_sampling_path(true, &active, &[3], false), RoundSamplingPath::CpuFallback);
        assert_eq!(round_sampling_path(true, &active, &[0, 3], false), RoundSamplingPath::DeviceSampled);
    }

    /// Inside a device-sampled round, `INTERNAL` status becomes a counted
    /// `refused_fallback_rows` fallback while `NONFINITE_LOGIT` / `EMPTY_CANDIDATES`
    /// stay hard errors rather than silent refusals or `cpu_fallback_rounds`.
    #[test]
    fn device_round_accounting_tracks_refused_and_rejects_nonfinite_status() {
        use cuteafd_core::TargetSamplingParams as P;
        let field = |value: &serde_json::Value, name: &str| value[name].as_u64().unwrap();
        let members = vec![
            SamplingMember { params: P::greedy(), base_position: 0, row_masks: vec![None] },
            SamplingMember {
                params: P::new(0.7, 0.9, Some(40), 0.0, 5).unwrap(),
                base_position: 10,
                row_masks: vec![None],
            },
            SamplingMember {
                params: P::new(0.7, 1.0, Some(300), 0.0, 6).unwrap(),
                base_position: 20,
                row_masks: vec![None],
            },
        ];
        let inputs = vec![vec![0], vec![0], vec![0]];
        let plan = build_target_sampling_plan(&members, &inputs).unwrap();
        let round = SamplingRound { plan, arena: Vec::new(), trace_rows: Vec::new() };
        let logits = cuteafd_ffi::CuteafdDeviceBuffer {
            ptr: std::ptr::null_mut(),
            bytes: 0,
            ..Default::default()
        };

        // Row 0 OK, Row 1 INTERNAL (refused -> CPU re-sample), Row 2 planned fallback.
        let sampled_refused = crate::families::deepseek_v41::v41_target_head::SampledTargetRows {
            ids: vec![11, 22, 33],
            scores: vec![1.0, 1.0, 1.0],
            status: vec![
                cuteafd_ffi::CUTEAFD_V41_SAMPLER_STATUS_OK,
                cuteafd_ffi::CUTEAFD_V41_SAMPLER_STATUS_INTERNAL,
                cuteafd_ffi::CUTEAFD_V41_SAMPLER_STATUS_OK,
            ],
            status_detail: vec![0; 3],
            logits,
        };
        let (device_rows, refused) = admit_device_rows(&round, &sampled_refused).unwrap();
        assert_eq!(device_rows, vec![0]);
        assert_eq!(refused, vec![1]);
        sampled_refused.check_status(&device_rows).unwrap();
        assert_eq!(round.fallback_rows(&refused), vec![1, 2]);

        let stats = sampling_stats::SamplingStats::new();
        let planned = (0..round.plan.rows.len()).filter(|&r| round.plan.planned_fallback(r)).count();
        stats.record_refused(refused.len());
        stats.record_round(true, device_rows.len(), planned);
        let snap = stats.snapshot();
        assert_eq!(field(&snap, "device_rounds"), 1);
        assert_eq!(field(&snap, "cpu_fallback_rounds"), 0);
        assert_eq!(field(&snap, "device_rows"), 1);
        assert_eq!(field(&snap, "planned_fallback_rows"), 1);
        assert_eq!(field(&snap, "refused_fallback_rows"), 1);

        // Non-finite logit status stays a hard request fault, never a refusal.
        let sampled_nonfinite = crate::families::deepseek_v41::v41_target_head::SampledTargetRows {
            ids: vec![11, 22, 33],
            scores: vec![f32::NAN, 1.0, 1.0],
            status: vec![
                cuteafd_ffi::CUTEAFD_V41_SAMPLER_STATUS_NONFINITE_LOGIT,
                cuteafd_ffi::CUTEAFD_V41_SAMPLER_STATUS_OK,
                cuteafd_ffi::CUTEAFD_V41_SAMPLER_STATUS_OK,
            ],
            status_detail: vec![0; 3],
            logits,
        };
        let (device_rows, refused) = admit_device_rows(&round, &sampled_nonfinite).unwrap();
        assert_eq!(device_rows, vec![0, 1]);
        assert!(refused.is_empty(), "non-finite status is a hard error, not a device refusal");
        assert!(sampled_nonfinite.check_status(&device_rows).is_err());
    }

    #[test]
    fn single_lane_and_independent_share_round_sampling_accounting() {
        let serial = include_str!("scheduler.rs").split_once("\nfn single_lane_round<").unwrap().1
            .split_once("\n}").unwrap().0;
        assert!(serial.contains("sampling_stats::record_logits_path(path)"));
        let independent = include_str!("scheduler/independent.rs").split_once("VerifyExecution for IndependentVerify").unwrap().1
            .split_once("\n}").unwrap().0;
        let (compact, fallback) = independent.split_once("async fn full_logits(").unwrap();
        assert!(compact.contains("execute_shared_greedy("));
        assert!(!compact.contains("record_logits_path") && !compact.contains("record_round"));
        assert!(fallback.contains("sampling_stats::record_logits_path(RoundSamplingPath::CpuFallback)"));
    }

    #[test]
    fn both_decode_loops_prefetch_anchors_and_settled_rows_before_verification() {
        let serial = include_str!("scheduler.rs").split_once("\nfn single_lane_round<").unwrap().1;
        let independent = include_str!("scheduler/independent.rs").split_once("\nasync fn lane<").unwrap().1;
        for (source, bank, proposal, target) in [
            (serial, "requests", "draft.propose(", "SerialVerify"),
            (independent, "requests.borrow()", "draft.poll_propose(", "IndependentVerify"),
        ] {
            let end = if target == "SerialVerify" { "fn sample_target_rows(" } else { "async fn retire<" };
            let body = source.split_once(end).unwrap().0;
            let hint = format!("let backend = V41Verify::new(|batch| {bank}.prefetch_decode(lane, lane_rows, batch))");
            let execute = format!("terminal.execute({target}");
            let mut rest = body;
            for call in [hint.as_str(), "prefetch_anchors(&backend,", proposal, "shape_inputs(",
                "&mut inputs, backend)?", "round_sampling_path(", "path.prepare(", execute.as_str()] {
                rest = rest.split_once(call).unwrap_or_else(|| panic!("{target} missing {call}")).1;
            }
            assert!(!body.contains("sampling_stats::record_round(false"));
        }
    }

    /// Chunk-4b retention gate: a finishing frontier is downloaded **only** when
    /// a snapshot will consume it, and a row already packed into the batch is
    /// never transferred twice.
    ///
    /// The table is the exact policy `prepare_commit_lane` applies; each row is a
    /// reachable production shape (whole-CPU round, cache-disabled device round,
    /// cache-enabled device round, fallback row with packed bytes, disconnected
    /// finishing client).
    #[test]
    fn frontier_transfer_is_gated_on_retention_and_per_row_logits() {
        // (whole_batch, row_packed, retain_enabled, finishing, events_open)
        let cases: [((bool, bool, bool, bool, bool), FrontierDownload); 8] = [
            // Whole-CPU or fully traced round: retain in place, no transfer.
            ((true, true, false, true, true), FrontierDownload::WholeBatch),
            ((true, true, true, true, true), FrontierDownload::WholeBatch),
            // Device round, cache enabled, ordinary finishing row: one-row D2H.
            ((false, false, true, true, true), FrontierDownload::Device),
            // Device round, cache **disabled**: the pre-4b unconditional transfer
            // is gone; `retain` would have early-returned.
            ((false, false, false, true, true), FrontierDownload::Skip),
            // A fallback row already packed by the round's own download: reused,
            // never transferred a second time (the independent lane's old waste).
            ((false, true, true, true, true), FrontierDownload::PackedRow),
            ((false, true, false, true, true), FrontierDownload::PackedRow),
            // Not finishing: nothing to retain.
            ((false, false, true, false, true), FrontierDownload::Skip),
            // A finishing client that has disconnected never becomes cacheable
            // (`Active::emit_one` refuses before it can set the flag).
            ((false, false, true, true, false), FrontierDownload::Skip),
        ];
        for ((whole, packed, enabled, finishing, open), expected) in cases {
            assert_eq!(frontier_download(whole, packed, enabled, finishing, open), expected,
                "whole={whole} packed={packed} enabled={enabled} finishing={finishing} open={open}");
        }
    }

    /// The turn-bank capability answers exactly what `retain`/`queue_retain` use (a
    /// zero-entry cache retains nothing), so it disables the frontier transfer and a
    /// configured one keeps it.
    #[test]
    fn turn_bank_enabled_mirrors_the_retention_limit() {
        assert!(!PrefixCache::disabled().turn_bank_enabled(), "limit 0 disables retention");
        for entries in [1, 32] { assert!(PrefixCache::configured(entries).turn_bank_enabled()); }
    }

    /// The bytes the gate removes are exported, so the saving is observable and
    /// not just a code-path claim. The gate removal and the independent lane's
    /// packed-row removal are counted separately (review FIX 2).
    ///
    /// Fragility note (delta review): `sampling_stats` counters are process-global
    /// and this test uses before/after deltas, so it is deterministic only while
    /// no other test running in parallel touches the frontier counters. Today no
    /// CPU test calls `prepare_commit_lane`/`record_frontier_*`, so it is safe; a
    /// future parallel test that does would make it flaky.
    #[test]
    fn frontier_gate_instrumentation_is_exported_in_bytes() {
        let before = sampling_stats::snapshot();
        sampling_stats::record_frontier_gated(2, ROW_BYTES);
        sampling_stats::record_frontier_download(1);
        // Serial: a reuse only. Independent: the same row was a real transfer.
        sampling_stats::record_frontier_packed(1, ROW_BYTES, false);
        sampling_stats::record_frontier_packed(3, ROW_BYTES, true);
        let after = sampling_stats::snapshot();
        let field = |value: &serde_json::Value, name: &str| value[name].as_u64().unwrap();
        assert_eq!(field(&after, "frontier_gated_rows"),
            field(&before, "frontier_gated_rows") + 2);
        assert_eq!(field(&after, "frontier_gated_bytes"),
            field(&before, "frontier_gated_bytes") + 2 * ROW_BYTES as u64);
        assert_eq!(field(&after, "frontier_download_rows"),
            field(&before, "frontier_download_rows") + 1);
        assert_eq!(field(&after, "frontier_packed_rows"),
            field(&before, "frontier_packed_rows") + 4);
        assert_eq!(field(&after, "frontier_packed_saved_bytes"),
            field(&before, "frontier_packed_saved_bytes") + 3 * ROW_BYTES as u64,
            "only the independent lane's packed rows were transfers before 4b");
    }

    /// Review FIX 1: `target_sampling` must be published even with **no** host
    /// cache, because the frontier counters exist for exactly that deployment.
    ///
    /// Scope caveat (delta review): this pins the payload built **inside**
    /// [`serving_stats`], for both a disabled and a configured bank. It does not
    /// run the `serve` loop, so it cannot prove the call site at
    /// `scheduler.rs:206` will never be re-gated; that would need a running
    /// worker.
    #[test]
    fn serving_stats_publish_sampling_counters_without_a_host_cache() {
        const COUNTERS: [&str; 10] = ["device_rounds", "cpu_fallback_rounds", "device_rows",
            "planned_fallback_rows", "refused_fallback_rows", "frontier_download_rows",
            "frontier_gated_rows", "frontier_gated_bytes", "frontier_packed_rows",
            "frontier_packed_saved_bytes"];
        // A zero-entry cache has no host cache and a disabled turn bank.
        let disabled = PrefixCache::disabled();
        assert!(disabled.host_metrics().is_none());
        assert!(!disabled.turn_bank_enabled());
        let waiter = cuteafd_engine::prefix::DeferredAdmission::default();
        let mut encoder = cuteafd_engine::media::FakeEncoder::default();
        let media = admission::Media::new(&mut encoder, 4).unwrap();
        let reserve = KvReserve::new(cuteafd_engine::reserve::ReserveConfig::new(16_384, 0, -1, 131_072).unwrap(), UNIT_TOKENS);
        let snapshot = serving_stats(&disabled, &waiter, &media, 2, &reserve, 2, 0);
        assert!(snapshot["admission"]["deferred"].is_u64(), "missing admission deferred in {snapshot}");
        for key in ["top_ups", "stalls", "early_terminations", "deadlock_breaks", "admission_waits"] {
            assert!(snapshot["kv_reserve"]["stats"][key].is_u64(), "missing kv_reserve {key} in {snapshot}");
        }
        assert_eq!(snapshot["kv_reserve"]["stalled"], 2);
        for key in ["encodes", "submit_waits", "submit_timeouts", "encode_timeouts"] {
            assert!(snapshot["media"][key].is_u64(), "missing media {key} in {snapshot}");
        }
        assert_eq!(snapshot["prefill_queue"]["prefilling"], 2);
        assert!(snapshot["prefill_queue"]["prefetch_waves_cancelled"].is_u64(), "{snapshot}");
        assert!(snapshot["host_cache"].is_null(), "{snapshot}");
        assert!(snapshot["host_cache_config"].is_null(), "{snapshot}");
        for key in COUNTERS {
            assert!(snapshot["target_sampling"][key].is_u64(), "missing {key} in {snapshot}");
        }
        // A configured bank keeps the **full** key set (the host keys stay null
        // here, because this fixture has no host cache attached either).
        let configured = serving_stats(&PrefixCache::configured(8), &waiter, &media, 0, &reserve, 0, 0);
        assert!(configured["prefix"]["promotions"].is_u64(), "{configured}");
        assert!(configured["host_cache"].is_null(), "{configured}");
        assert!(configured["host_cache_config"].is_null(), "{configured}");
        for key in COUNTERS {
            assert!(configured["target_sampling"][key].is_u64(),
                "missing {key} in {configured}");
        }
    }

    /// A packed frontier is retained under the same Checked/RecordedSample rule
    /// as a downloaded one, so the independent lane's no-transfer path cannot
    /// drift from `resolve_frontier`.
    #[test]
    fn packed_frontier_retention_matches_the_downloaded_rule() {
        let logits: Vec<f32> = (0..VOCAB).map(|token| if token == 5 { 4.0 } else { -1.0 }).collect();
        let bytes: Vec<u8> = logits.iter().flat_map(|value| value.to_ne_bytes()).collect();
        let batch = ScoreRows::new(VOCAB, bytes).unwrap();
        // Greedy (Checked): the cross-check passes and the id is the argmax.
        let checked = retain_packed_frontier(&batch, 0, FrontierRetain::Checked, None).unwrap();
        assert_eq!(checked.select(None).unwrap(), 5);
        // A packed row whose stored draw is not the argmax must be retained
        // as-is under RecordedSample, and rejected under Checked.
        let mut drawn = ScoreRows::new(VOCAB,
            logits.iter().flat_map(|value| value.to_ne_bytes()).collect()).unwrap();
        drawn.best[0] = 7;
        assert_eq!(retain_packed_frontier(&drawn, 0, FrontierRetain::RecordedSample, None)
            .unwrap().select(None).unwrap(), 7);
        assert!(retain_packed_frontier(&drawn, 0, FrontierRetain::Checked, None).is_err(),
            "the Checked rule must still reject a draw");
    }

    /// A layout without the sampled terminal keeps the CPU path. Routing it into
    /// the terminal would fail the whole lane on `execute_shared_sampled`'s
    /// default bail, which is the regression the capability gate fixes; the gate
    /// is what decides the route. Chunk 4a keeps this as the one **round-level**
    /// fallback, because a missing terminal has no per-row device substitute.
    #[test]
    fn layouts_without_the_sampled_terminal_keep_the_cpu_path() {
        // Chunk 1's two layouts, as a property of the type.
        assert!(
            <crate::families::deepseek_v41::v41_target_pass::TargetPass<'static, 'static> as
                crate::families::deepseek_v41::v41_target_pass::VerificationTarget<'static>>::SUPPORTS_SAMPLED_TERMINAL,
            "TargetPass implements the sampled terminal"
        );
        // v14: the distributed layout assembles both vocabulary halves on the
        // head GPU and runs the same sampler.
        assert!(
            <crate::families::deepseek_v41::v41_target_pass::DistributedTargetPass<'static, 'static> as
                crate::families::deepseek_v41::v41_target_pass::VerificationTarget<'static>>::SUPPORTS_SAMPLED_TERMINAL,
            "the distributed layout implements the sampled terminal"
        );
        // The gate is capability AND "some row is device-servable". A
        // stochastic round is no longer a reason to move the whole round to the
        // CPU -- only a round with no device-servable row is.
        assert!(use_sampled_terminal(true, true));
        assert!(!use_sampled_terminal(false, true), "no terminal -> CPU fallback");
        assert!(!use_sampled_terminal(true, false), "no device row -> CPU path");
        assert!(!use_sampled_terminal(false, false));
    }

    /// DEFECT-3 seam: `needs_mask` is per **row**, so a row whose grammar
    /// allows every token must be marked `NO_MASK` and get a zeroed arena row.
    /// An early masked row followed by an unmasked one (and the reverse) is the
    /// sequence that a reused mask buffer corrupts.
    #[test]
    fn per_row_needs_mask_marks_unmasked_rows_and_leaves_their_arena_zero() {
        use cuteafd_core::TargetSamplingParams;
        let words = VOCAB.div_ceil(32);
        let pattern = |tag: u32| {
            let mut mask = vec![0u32; words];
            mask[0] = tag;
            mask[words - 1] = tag ^ 0xFFFF_FFFF;
            mask
        };
        // Member 0: row 0 masked, rows 1-2 masked, row 3 needs no mask.
        // Member 1: row 0 needs no mask, row 1 masked.
        let row_masks: Vec<Vec<Option<Vec<u32>>>> = vec![
            vec![Some(pattern(0xA1)), Some(pattern(0xA2)), Some(pattern(0xA3)), None],
            vec![None, Some(pattern(0xB1))],
        ];
        let members: Vec<SamplingMember> = row_masks
            .iter()
            .map(|masks| SamplingMember {
                params: TargetSamplingParams::greedy(),
                base_position: 0,
                row_masks: masks.clone(),
            })
            .collect();
        let inputs: Vec<Vec<u32>> = vec![vec![0, 1, 2, 3], vec![4, 5]];
        let plan = build_target_sampling_plan(&members, &inputs).unwrap();
        // `NO_MASK` is decided per row, not per member.
        let no_mask: Vec<bool> = plan
            .rows
            .iter()
            .map(|request| {
                request.row.flags & cuteafd_ffi::CUTEAFD_V41_SAMPLER_FLAG_NO_MASK != 0
            })
            .collect();
        assert_eq!(no_mask, vec![false, false, false, true, true, false]);
        for (row, request) in plan.rows.iter().enumerate() {
            if no_mask[row] {
                assert_eq!(request.row.mask_row, cuteafd_ffi::CUTEAFD_V41_SAMPLER_NO_MASK_ROW);
            } else {
                assert_eq!(request.row.mask_row as usize, row);
            }
        }
        // The arena carries exactly the masked rows at their own ordinals, and a
        // zeroed row for every `None`, so no row can inherit a neighbour's bits.
        let mut arena = vec![0u32; 6 * words];
        build_sampling_masks(&row_masks, &mut arena).unwrap();
        for (row, expected) in [(0usize, 0xA1u32), (1, 0xA2), (2, 0xA3), (5, 0xB1)] {
            assert_eq!(arena[row * words], expected, "arena row {row}");
            assert_eq!(arena[row * words + words - 1], expected ^ 0xFFFF_FFFF, "arena row {row}");
        }
        for row in [3usize, 4] {
            assert!(
                arena[row * words..(row + 1) * words].iter().all(|word| *word == 0),
                "unmasked arena row {row} must stay zeroed"
            );
        }
    }

    /// P0-B seam: the mask arena is `rows x words`, indexed by row ordinal, so a
    /// round that mixes unconstrained and constrained members lands each mask on
    /// its own row. Packing only the constrained rows (the pre-fix staging)
    /// shifts every mask after the first unconstrained member.
    #[test]
    fn mask_arena_is_indexed_by_row_ordinal_for_mixed_rounds() {
        let words = VOCAB.div_ceil(32);
        // Two unconstrained members, then a constrained one, then two more
        // unconstrained ones, then a constrained one.
        let row_masks: Vec<Vec<Option<Vec<u32>>>> = vec![
            vec![None, None],
            vec![None],
            vec![Some(pattern(20)), Some(pattern(21)), Some(pattern(22))],
            vec![None],
            vec![None, None],
            vec![Some(pattern(50))],
        ];
        let mut arena = vec![0u32; 10 * words];
        build_sampling_masks(&row_masks, &mut arena).unwrap();
        // `pattern(tag)` puts `0xAA00 + tag` in word 0 and `0xBB00 + tag` in word 1.
        // Global row ordinals: member 2 starts at row 3, member 5 at row 9.
        for (ordinal, tag) in [(3usize, 20u32), (4, 21), (5, 22), (9, 50)] {
            assert_eq!(arena[ordinal * words], 0xAA00 + tag, "mask row {ordinal}");
            assert_eq!(arena[ordinal * words + 1], 0xBB00 + tag, "mask row {ordinal}");
        }
        // Sensitivity: packing only the constrained rows would place the fourth
        // constrained row (tag 50) at ordinal 3, so a shifted arena cannot pass.
        assert_eq!(arena[3 * words], 0xAA00 + 20, "mask row 3 must be member 2's first row");
        assert_ne!(arena[3 * words], 0xAA00 + 50, "ordinal packing must not be contiguous");
        // Every unconstrained ordinal is zeroed and therefore never read.
        for ordinal in [0usize, 1, 2, 6, 7, 8] {
            assert!(arena[ordinal * words..(ordinal + 1) * words].iter().all(|word| *word == 0),
                "NO_MASK row {ordinal} must stay zeroed");
        }
    }

    /// A two-word mask pattern that is recognisable per row.
    fn pattern(tag: u32) -> Vec<u32> {
        let mut mask = vec![0u32; VOCAB.div_ceil(32)];
        mask[0] = 0xAA00 + tag;
        mask[1] = 0xBB00 + tag;
        mask
    }

    /// P3: the plan is per row — absolute position, row-ordinal `mask_row`, the
    /// `NO_MASK` sentinel, and `STRICT_FINITE` on greedy/constrained rows only.
    #[test]
    fn plan_flags_and_positions_are_per_row_and_self_consistent() {
        use cuteafd_core::TargetSamplingParams;
        let greedy = TargetSamplingParams::greedy();
        let stochastic = TargetSamplingParams::new(0.7, 0.9, Some(40), 0.05, 11).unwrap();
        let members = vec![
            SamplingMember { params: stochastic, base_position: 100, row_masks: vec![None; 3] },
            SamplingMember {
                params: greedy,
                base_position: 7,
                row_masks: vec![Some(pattern(1)), Some(pattern(2))],
            },
        ];
        let inputs = vec![vec![0, 1, 2], vec![3, 4]];
        let plan = build_target_sampling_plan(&members, &inputs).unwrap();
        assert_eq!(plan.rows.len(), 5);
        assert_eq!(plan.greedy, vec![false, false, false, true, true]);
        // Positions are absolute per member and never reset by the batch layout.
        assert_eq!(plan.rows.iter().map(|r| r.row.position).collect::<Vec<_>>(),
            vec![100, 101, 102, 7, 8]);
        // Row ordinals are the mask row for constrained rows, the sentinel else.
        assert_eq!(plan.rows.iter().map(|r| r.row.mask_row).collect::<Vec<_>>(),
            vec![
                cuteafd_ffi::CUTEAFD_V41_SAMPLER_NO_MASK_ROW,
                cuteafd_ffi::CUTEAFD_V41_SAMPLER_NO_MASK_ROW,
                cuteafd_ffi::CUTEAFD_V41_SAMPLER_NO_MASK_ROW,
                3,
                4,
            ]);
        assert_eq!(plan.rows.iter().map(|r| r.row.output_row).collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 4]);
        // The unconstrained stochastic rows carry NO_MASK and stay permissive;
        // the constrained greedy rows carry STRICT_FINITE and GREEDY. No row has
        // both NO_MASK and a real mask row.
        for (index, request) in plan.rows.iter().enumerate() {
            let flags = request.row.flags;
            let no_mask = flags & cuteafd_ffi::CUTEAFD_V41_SAMPLER_FLAG_NO_MASK != 0;
            let strict = flags & cuteafd_ffi::CUTEAFD_V41_SAMPLER_FLAG_STRICT_FINITE != 0;
            assert_eq!(no_mask, index < 3, "row {index} NO_MASK");
            assert_eq!(strict, index >= 3, "row {index} STRICT_FINITE");
        }
    }

    /// Chunk 5b R2 / F1: a masked **stochastic** row is permissive. The CPU
    /// arbiter checks finiteness only after the `allowed()` skip
    /// (`target_sampling.rs:430-436`), so the device plan must not set
    /// `STRICT_FINITE` for it. Greedy rows stay strict whether masked or not.
    /// This pins the permissive rule so it cannot silently flip back.
    #[test]
    fn masked_stochastic_rows_stay_permissive_and_greedy_rows_stay_strict() {
        use cuteafd_core::TargetSamplingParams;
        let stochastic = TargetSamplingParams::new(0.7, 0.9, None, 0.0, 3).unwrap();
        let greedy = TargetSamplingParams::greedy();
        let members = vec![
            // stochastic: masked, masked, unmasked
            SamplingMember {
                params: stochastic,
                base_position: 0,
                row_masks: vec![Some(pattern(7)), Some(pattern(8)), None],
            },
            // greedy: masked, unmasked
            SamplingMember {
                params: greedy,
                base_position: 10,
                row_masks: vec![Some(pattern(9)), None],
            },
        ];
        let inputs = vec![vec![0, 1, 2], vec![3, 4]];
        let plan = build_target_sampling_plan(&members, &inputs).unwrap();
        for (index, request) in plan.rows.iter().enumerate() {
            let strict = request.row.flags & cuteafd_ffi::CUTEAFD_V41_SAMPLER_FLAG_STRICT_FINITE != 0;
            let masked = request.row.mask_row != cuteafd_ffi::CUTEAFD_V41_SAMPLER_NO_MASK_ROW;
            match index {
                0 | 1 => {
                    assert!(masked, "row {index} must be masked");
                    assert!(!strict, "masked stochastic row {index} must be permissive");
                }
                2 => assert!(!strict, "unmasked stochastic row 2 must be permissive"),
                3 | 4 => assert!(strict, "greedy row {index} must stay strict"),
                _ => unreachable!(),
            }
        }
    }

    /// Host side of the device ABI: disabled encodings are resolved here, and
    /// `ln_min_p` is the exact host threshold the kernel adds.
    #[test]
    fn target_sampling_row_resolves_disabled_encodings_and_min_p_threshold() {
        use cuteafd_core::TargetSamplingParams;
        let greedy = TargetSamplingParams::greedy().with_seed(7);
        let row = target_sampling_row(
            greedy,
            0,
            cuteafd_ffi::CUTEAFD_V41_SAMPLER_NO_MASK_ROW,
            cuteafd_ffi::CUTEAFD_V41_SAMPLER_FLAG_NO_MASK,
            0,
        );
        assert_eq!(row.temperature, 0.0);
        assert_eq!(row.top_p, 1.0);
        assert_eq!(row.top_k, 0, "None must be encoded as the disabled zero");
        assert_eq!(row.min_p, 0.0);
        assert_eq!(row.seed, 7);
        assert_eq!(row.ln_min_p.to_bits(), f32::NEG_INFINITY.to_bits());

        let filtered = TargetSamplingParams::new(0.7, 0.9, Some(40), 0.05, 4242).unwrap();
        let row = target_sampling_row(
            filtered,
            100,
            0,
            cuteafd_ffi::CUTEAFD_V41_SAMPLER_FLAG_STRICT_FINITE,
            3,
        );
        assert_eq!(row.position, 100);
        assert_eq!(row.temperature, 0.7);
        assert_eq!(row.top_p, 0.9);
        assert_eq!(row.top_k, 40);
        assert_eq!(row.output_row, 3);
        // The device never calls logf, so this must be the host f32::ln bits.
        assert_eq!(row.ln_min_p.to_bits(), 0.05f32.ln().to_bits());
    }
}

#[cfg(test)]
mod loop_abort_tests {
    use super::*;

    /// A reversible byte tokenizer (ids 0..=255), so `emit_one` can detokenise
    /// synthetic id streams without a model snapshot.
    fn byte_tokenizer() -> tempfile::TempDir {
        let mut extra = 256u32;
        let mut vocab = serde_json::Map::new();
        for byte in 0..=255u32 {
            let character = if (33..=126).contains(&byte) || (161..=172).contains(&byte) || byte >= 174 {
                char::from_u32(byte).unwrap()
            } else {
                let character = char::from_u32(extra).unwrap();
                extra += 1;
                character
            };
            vocab.insert(character.to_string(), serde_json::json!(byte));
        }
        let dir = tempfile::tempdir().unwrap();
        let value = serde_json::json!({"version":"1.0","truncation":null,"padding":null,
            "added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,
            "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
            "model":{"type":"WordLevel","vocab":vocab,"unk_token":"?"}});
        std::fs::write(dir.path().join("tokenizer.json"), value.to_string()).unwrap();
        dir
    }

    fn active(dir: &tempfile::TempDir, max_tokens: usize, config: crate::shared::loop_abort::LoopAbortConfig)
        -> (Active<'static>, mpsc::UnboundedReceiver<Result<InferenceChunk, cuteafd_api::openai::NativeFailure>>) {
        active_with_stop(dir, max_tokens, false, 0, config)
    }

    fn active_with_stop(dir: &tempfile::TempDir, max_tokens: usize, ignore_eos: bool, min_tokens: usize,
        config: crate::shared::loop_abort::LoopAbortConfig,
    ) -> (Active<'static>, mpsc::UnboundedReceiver<Result<InferenceChunk, cuteafd_api::openai::NativeFailure>>) {
        let (events, receive) = mpsc::unbounded_channel();
        let job = NativeRequest { ignore_eos, min_tokens, prefill_timing: None, image_groups: Vec::new(), prefix_cache_source: Default::default(), finish_detail: Default::default(),
            literal_spans: Vec::new(), prompt: String::new(), constraint: None, images: Vec::new(),
            media: Vec::new(), audio: Vec::new(), max_tokens, sampling: Default::default(),
            stop_token_ids: Vec::new(), events, usage: None, probe: None };
        let loop_abort = config.guard(job.finish_detail.clone(), 1);
        let request = Active {
            constraint: None,
            ticket: console::Ticket::new(1, 0, None),
            lease: CacheLease::unbound_for_test(0),
            job,
            decoder: cuteafd_loader_io::streaming_token_decoder(dir.path(), false).unwrap(),
            anchor: 0, generated: 0, buffered: 0, finished: false, cacheable: false, failed: false,
            tokens: Vec::new(), image_keys: super::super::prefix::media_keys(&[], &[]).unwrap(),
            next_after_commit: None,
            reserve: KvReserve::new(cuteafd_engine::reserve::ReserveConfig::new(16_384, 0, -1, 4).unwrap(), UNIT_TOKENS)
                .lease(1, 4, 1, usize::MAX).unwrap(), stalled: false,
            loop_abort,
        };
        (request, receive)
    }

    /// A 200-id block with no internal repetition (ids 2..=201; 1 is EOS).
    fn block() -> Vec<u32> { (2..202).collect() }

    fn feed(request: &mut Active<'_>, tokens: &[u32]) -> Vec<InferenceChunk> {
        let mut chunks = Vec::new();
        for &token in tokens {
            for chunk in request.emit_one(token).unwrap().into_iter().flatten() { chunks.push(chunk); }
            if request.finished { break; }
        }
        chunks
    }

    fn shipped() -> crate::shared::loop_abort::LoopAbortConfig {
        crate::shared::loop_abort::LoopAbortConfig::default()
    }

    fn disabled() -> crate::shared::loop_abort::LoopAbortConfig {
        crate::shared::loop_abort::LoopAbortConfig { run: 0, copies: 8, fast_span: 0, fast_copies: 8 }
    }

    #[test]
    fn committed_emission_isolates_disconnect_and_trims_only_the_finished_tail() {
        let dir = byte_tokenizer();
        let (mut stop, mut output) = active(&dir, 3, disabled());
        stop.emit(&[65]).unwrap();
        let (closed, gone) = active(&dir, 8, disabled());
        drop(gone);
        let (live, _stream) = active(&dir, 8, disabled());
        let mut slots = [Some(live), None, Some(closed), Some(stop)];
        let mut emissions = [vec![66, 67, 68], vec![69], vec![70, 71]];
        slot_decode::emit_committed(&std::cell::RefCell::new(&mut slots[..]), &[3, 2, 0], &mut emissions);
        assert_eq!(emissions, [vec![66, 67], vec![], vec![70, 71]]);
        let stopped = slots[3].as_ref().unwrap();
        assert_eq!(stopped.tokens, [65, 66, 67]);
        assert!(stopped.finished && !stopped.failed);
        assert_eq!(std::iter::from_fn(|| output.try_recv().ok())
            .filter(|event| matches!(event, Ok(InferenceChunk::Finish { .. }))).count(), 1);
        let disconnected = slots[2].as_ref().unwrap();
        assert!(disconnected.finished && !disconnected.failed && disconnected.tokens.is_empty());
        let continuing = slots[0].as_ref().unwrap();
        assert!(!continuing.finished && !continuing.failed);
        assert_eq!(continuing.tokens, [70, 71]);
    }

    #[test]
    fn loop_abort_finishes_with_length_and_sets_detail() {
        let dir = byte_tokenizer();
        let (mut request, _receive) = active(&dir, 100_000, shipped());
        let block = block();
        let mut stream = Vec::new();
        for _ in 0..9 { stream.extend_from_slice(&block); }
        let chunks = feed(&mut request, &stream);
        assert!(request.finished, "the guard must finish the reply");
        assert!(request.generated < block.len() * 9, "aborted before the ninth copy");
        assert_eq!(request.job.finish_detail.name(), Some("repetition"));
        assert!(!request.cacheable, "a loop abort must not retain the turn");
        match chunks.last().expect("a finish chunk") {
            InferenceChunk::Finish { finish_reason } =>
                assert_eq!(*finish_reason, InferenceFinishReason::Length),
            other => panic!("last chunk is not Finish: {other:?}"),
        }
    }

    #[test]
    fn loop_abort_off_runs_to_max_tokens() {
        let dir = byte_tokenizer();
        let (mut request, _receive) = active(&dir, 500, disabled());
        let block = block();
        let mut stream = Vec::new();
        for _ in 0..9 { stream.extend_from_slice(&block); }
        let chunks = feed(&mut request, &stream);
        assert!(request.finished);
        assert_eq!(request.generated, 500, "a disabled guard runs to max_tokens");
        assert_eq!(request.job.finish_detail.name(), None);
        assert!(request.cacheable, "a normal finish retains the turn");
        match chunks.last().expect("a finish chunk") {
            InferenceChunk::Finish { finish_reason } =>
                assert_eq!(*finish_reason, InferenceFinishReason::Length),
            other => panic!("last chunk is not Finish: {other:?}"),
        }
    }

    #[test]
    fn eos_before_abort_is_a_plain_stop() {
        let dir = byte_tokenizer();
        let (mut request, _receive) = active(&dir, 100_000, shipped());
        let chunks = feed(&mut request, &[1]);
        assert!(request.finished);
        assert_eq!(request.generated, 1);
        assert_eq!(request.job.finish_detail.name(), None);
        match chunks.last().expect("a finish chunk") {
            InferenceChunk::Finish { finish_reason } =>
                assert_eq!(*finish_reason, InferenceFinishReason::Stop),
            other => panic!("last chunk is not Finish: {other:?}"),
        }
    }

    #[test]
    fn ignore_eos_and_min_tokens_govern_v41_emission_and_sampling_routing() {
        let dir = byte_tokenizer();

        // 1. min_tokens=3 suppresses EOS at 0-based indices 0, 1, 2 and permits EOS at index 3.
        let (mut request, _receive) = active_with_stop(&dir, 100, false, 3, shipped());
        let chunks = feed(&mut request, &[1, 65, 1, 1, 66]);
        assert!(request.finished);
        assert_eq!(request.generated, 4);
        assert!(matches!(chunks.last(), Some(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop })));

        // 2. min_tokens == max_tokens finishes with Length even if EOS arrives on the final token.
        let (mut request, _receive) = active_with_stop(&dir, 3, false, 3, shipped());
        let chunks = feed(&mut request, &[65, 66, 1]);
        assert!(request.finished);
        assert_eq!(request.generated, 3);
        assert!(matches!(chunks.last(), Some(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length })));

        // 3. ignore_eos=true runs past EOS to max_tokens with finish_reason Length and counts all tokens.
        let (mut request, _receive) = active_with_stop(&dir, 4, true, 0, shipped());
        let chunks = feed(&mut request, &[1, 65, 1, 1, 66]);
        assert!(request.finished);
        assert_eq!(request.generated, 4);
        let counted: usize = chunks.iter().map(|c| match c {
            InferenceChunk::Text { content_tokens, .. } => *content_tokens,
            _ => 0,
        }).sum();
        assert_eq!(counted, 4);
        assert!(matches!(chunks.last(), Some(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length })));

        // 4. round_sampling_path routes greedy+min_tokens through DeviceSampled while masked,
        //    then back to CompactGreedy once generated >= min_tokens; ignore_eos alone stays CompactGreedy.
        let (mut min_req, _rx1) = active_with_stop(&dir, 16, false, 3, shipped());
        min_req.generated = 1;
        let active_slots: [Option<Active<'static>>; 1] = [Some(min_req)];
        assert_eq!(round_sampling_path(true, &active_slots, &[0], false), RoundSamplingPath::DeviceSampled);
        assert_eq!(round_sampling_path(false, &active_slots, &[0], false), RoundSamplingPath::CpuFallback);
        // Build a sampling round crossing min_tokens=3: rows 0, 1 masked (indices 1, 2); row 2 unmasked (index 3).
        let (mut fallback, _rx_fallback) = active_with_stop(&dir, 16, false, 9, shipped());
        fallback.generated = 7;
        fallback.job.sampling = cuteafd_core::TargetSamplingParams::new(0.8, 0.9, Some(300), 0.05, 42).unwrap();
        let [greedy] = active_slots;
        let mixed = [greedy, Some(fallback)];
        let terminal = round_sampling_path(true, &mixed, &[0, 1], false).prepare(|| {
            build_sampling_round(&mixed, &[0, 1], &[vec![65, 66, 67], vec![79, 80]], false, true)
        }).unwrap();
        use crate::shared::qwen::scheduler::VerifyTerminal;
        let VerifyTerminal::Sampled((round, raw_none, forced)) = terminal else {
            panic!("mixed round lost its sampled terminal");
        };
        for path in [RoundSamplingPath::CompactGreedy, RoundSamplingPath::CpuFallback] {
            let prepared = path.prepare::<()>(|| panic!("unexpected mask preparation")).unwrap();
            assert!(matches!((path, prepared),
                (RoundSamplingPath::CompactGreedy, VerifyTerminal::Greedy) |
                (RoundSamplingPath::CpuFallback, VerifyTerminal::FullLogits)));
        }
        assert_eq!(raw_none, [true, true], "stop masks are not grammar constraints");
        assert_eq!(forced, [vec![None; 3], vec![None; 2]]);
        assert_eq!(round.plan.position, [1, 2, 3, 7, 8]);
        let words = VOCAB.div_ceil(32);
        assert_eq!(&round.arena[..words], round.plan.mask[0].as_deref().unwrap());
        for row in 3..5 {
            assert!(round.plan.planned_fallback(row));
            assert_eq!(round.plan.params[row].seed(), 42);
            assert_eq!(round.plan.mask[row].as_ref().unwrap()[0] & (1 << 1), 0);
            assert!(round.arena[row * words..(row + 1) * words].iter().all(|&w| w == 0));
        }
        assert!(round.plan.mask[0].is_some());
        assert!(round.plan.mask[1].is_some());
        assert!(round.plan.mask[2].is_none());
        assert_eq!(round.plan.mask[0].as_ref().unwrap()[0] & (1 << 1), 0, "EOS token 1 must be cleared");

        let (mut past_min, _rx2) = active_with_stop(&dir, 16, false, 3, shipped());
        past_min.generated = 3;
        let past_slots: [Option<Active<'static>>; 1] = [Some(past_min)];
        assert_eq!(round_sampling_path(true, &past_slots, &[0], false), RoundSamplingPath::CompactGreedy);

        let (ignore_only, _rx3) = active_with_stop(&dir, 16, true, 0, shipped());
        let ignore_slots: [Option<Active<'static>>; 1] = [Some(ignore_only)];
        assert_eq!(round_sampling_path(true, &ignore_slots, &[0], false), RoundSamplingPath::CompactGreedy);
    }

    /// Drives the exact V4.1 `prepare_commit_lane` verification + `Active::emit`
    /// loop across multiple rounds with drafts ON vs drafts OFF:
    /// - `min_tokens` boundary inside a multi-token speculative verify window;
    /// - EOS inside an accepted draft under `ignore_eos = true`;
    /// - active grammar terminating under `ignore_eos = true` and `< min_tokens`;
    /// - shipped loop guard suppressed under `ignore_eos = true` and `< min_tokens`.
    #[test]
    fn v41_verify_commit_member_drafts_on_vs_off_and_grammar_and_loop_guard() {
        let dir = byte_tokenizer();

        // Build full-VOCAB ScoreRows where each row's top token is `top`, second-best
        // is `runner_up`, and all other logits are -10.0.
        let make_scores = |rows: &[(u32, u32)]| -> ScoreRows {
            let mut bytes = Vec::with_capacity(rows.len() * VOCAB * 4);
            for &(top, runner_up) in rows {
                for id in 0..VOCAB as u32 {
                    let v: f32 = if id == top {
                        10.0
                    } else if id == runner_up {
                        5.0
                    } else {
                        -10.0
                    };
                    bytes.extend_from_slice(&v.to_ne_bytes());
                }
            }
            ScoreRows::new(VOCAB, bytes).unwrap()
        };

        // Run a deterministic target schedule through `verify_commit_member` + `Active::emit`,
        // comparing drafts ON (`draft_width = 3`) vs drafts OFF (`draft_width = 0`).
        let run_schedule = |ignore_eos: bool,
                            min_tokens: usize,
                            max_tokens: usize,
                            schedule: &[(u32, u32)],
                            drafts_seq: &[u32],
                            grammar_seq: Option<Vec<u32>>,
                            draft_width: usize|
         -> (Vec<u32>, InferenceFinishReason, bool) {
            let (mut req, mut rx) = active_with_stop(&dir, max_tokens, ignore_eos, min_tokens, shipped());
            if let Some(seq) = grammar_seq {
                req.constraint = Some(crate::shared::constraints::State::scripted_for_test(VOCAB, vec![1], seq));
            }
            // Emit initial anchor (token 0 = 65) as prefill does, respecting constraint if any.
            let first = 65u32;
            req.emit(&[first]).unwrap();
            let mut emitted_all = vec![first];
            while !req.finished {
                let start = req.generated;
                let mut input = vec![req.anchor];
                for k in 0..draft_width {
                    if let Some(&d) = drafts_seq.get(start + k) {
                        input.push(d);
                    }
                }
                if let Some(constraint) = &req.constraint {
                    constraint.truncate_proposal(&mut input).unwrap();
                }
                let row_specs: Vec<(u32, u32)> = (0..input.len())
                    .map(|j| schedule[(start + j).min(schedule.len() - 1)])
                    .collect();
                let scores = make_scores(&row_specs);
                let (_selected, decision) = verify_commit_member(&req, &input, &scores, 0, None).unwrap();
                assert!(!decision.emitted.is_empty());
                req.emit(&decision.emitted).unwrap();
                emitted_all.extend_from_slice(&decision.emitted);
            }
            let mut reason = None;
            while let Ok(ev) = rx.try_recv() {
                if let InferenceChunk::Finish { finish_reason } = ev.unwrap() {
                    reason = Some(finish_reason);
                }
            }
            (emitted_all, reason.unwrap(), req.constraint.is_some())
        };

        // 1. min_tokens=3 boundary INSIDE a 4-row speculative verify window (indices 1, 2, 3, 4):
        //    target prefers EOS=1 at every step (runner-up 66, 67, 68, 69).
        //    Index 0 was 65; indices 1 and 2 (< 3) mask EOS -> select 66, 67;
        //    index 3 (== 3) unmasks EOS -> selects 1 and STOPS before index 4!
        let schedule = [
            (65, 70), // idx 0 (prefill)
            (1, 66),  // idx 1 (< 3 -> masked -> 66)
            (1, 67),  // idx 2 (< 3 -> masked -> 67)
            (1, 68),  // idx 3 (>= 3 -> unmasked -> 1 STOP!)
            (69, 70), // idx 4 (never reached)
        ];
        // Drafter proposes exact post-mask tokens [66, 67, 1], so all 3 drafts match inside 1 window!
        let drafts = [65, 66, 67, 1, 69];
        let (off_toks, off_fin, _) = run_schedule(false, 3, 10, &schedule, &drafts, None, 0);
        let (on_toks, on_fin, _) = run_schedule(false, 3, 10, &schedule, &drafts, None, 3);
        assert_eq!(off_toks, vec![65, 66, 67, 1]);
        assert_eq!(on_toks, off_toks, "V4.1 drafts ON vs OFF must match across min_tokens window");
        assert_eq!(off_fin, InferenceFinishReason::Stop);
        assert_eq!(on_fin, off_fin);

        // 2. ignore_eos=true with EOS=1 inside an accepted draft:
        //    schedule emits [1, 66, 1, 67, 68], drafts match [1, 66, 1] -> accepted straight through!
        let ignore_sched = [(65, 70), (1, 66), (66, 70), (1, 67), (67, 70), (68, 70)];
        let ignore_drafts = [65, 1, 66, 1, 67, 68];
        let (off_toks, off_fin, _) = run_schedule(true, 0, 6, &ignore_sched, &ignore_drafts, None, 0);
        let (on_toks, on_fin, _) = run_schedule(true, 0, 6, &ignore_sched, &ignore_drafts, None, 3);
        assert_eq!(off_toks, vec![65, 1, 66, 1, 67, 68]);
        assert_eq!(on_toks, off_toks, "V4.1 ignore_eos with EOS in accepted draft must match drafts OFF");
        assert_eq!(off_fin, InferenceFinishReason::Length);
        assert_eq!(on_fin, off_fin);

        // 3. Active grammar terminating under ignore_eos=true: grammar requires [65, 66] then stop 1;
        //    upon accepting 1 at index 2, constraint is dropped and decoding continues unconstrained.
        let gram_sched = [(65, 70), (66, 70), (1, 70), (67, 70), (68, 70), (69, 70)];
        let gram_drafts = [65, 66, 1, 67, 68, 69];
        let (off_toks, off_fin, off_rem) =
            run_schedule(true, 0, 6, &gram_sched, &gram_drafts, Some(vec![65, 66]), 0);
        let (on_toks, on_fin, on_rem) =
            run_schedule(true, 0, 6, &gram_sched, &gram_drafts, Some(vec![65, 66]), 3);
        assert!(!off_rem && !on_rem, "V4.1 must drop finished grammar when ignore_eos=true");
        assert_eq!(off_toks, vec![65, 66, 1, 67, 68, 69]);
        assert_eq!(on_toks, off_toks);
        assert_eq!(off_fin, InferenceFinishReason::Length);
        assert_eq!(on_fin, off_fin);

        // 4. Active grammar terminating below min_tokens=5 (ignore_eos=false):
        //    index 0=65, index 1=66, index 2=1 (grammar terminates -> dropped because 2 < 5!),
        //    index 3 (1 masked -> 71), index 4 (1 masked -> 72), index 5 (1 unmasked -> STOP!).
        let gram_min_sched = [(65, 70), (66, 70), (1, 70), (1, 71), (1, 72), (1, 73)];
        let gram_min_drafts = [65, 66, 1, 71, 72, 1];
        let (off_toks, off_fin, off_rem) =
            run_schedule(false, 5, 10, &gram_min_sched, &gram_min_drafts, Some(vec![65, 66]), 0);
        let (on_toks, on_fin, on_rem) =
            run_schedule(false, 5, 10, &gram_min_sched, &gram_min_drafts, Some(vec![65, 66]), 3);
        assert!(!off_rem && !on_rem, "V4.1 must drop finished grammar below min_tokens");
        assert_eq!(off_toks, vec![65, 66, 1, 71, 72, 1]);
        assert_eq!(on_toks, off_toks);
        assert_eq!(off_fin, InferenceFinishReason::Stop);
        assert_eq!(on_fin, off_fin);

        // 5. Loop guard disabled under ignore_eos=true and below min_tokens, active under default.
        let (mut ign_req, _rx1) = active_with_stop(&dir, 2_000, true, 0, shipped());
        let repeat = vec![65u32; 2_000];
        let chunks = feed(&mut ign_req, &repeat);
        assert!(ign_req.finished);
        assert_eq!(ign_req.generated, 2_000, "ignore_eos must reach max_tokens without loop abort");
        assert_eq!(ign_req.job.finish_detail.name(), None);
        assert!(matches!(chunks.last(), Some(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length })));

        let (mut min_req, _rx2) = active_with_stop(&dir, 2_000, false, 2_000, shipped());
        let chunks = feed(&mut min_req, &repeat);
        assert!(min_req.finished);
        assert_eq!(min_req.generated, 2_000, "min_tokens must suppress loop abort below min_tokens");
        assert_eq!(min_req.job.finish_detail.name(), None);
        assert!(matches!(chunks.last(), Some(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length })));

        let (mut def_req, _rx3) = active_with_stop(&dir, 2_000, false, 0, shipped());
        let _ = feed(&mut def_req, &repeat);
        assert!(def_req.finished);
        assert!(def_req.generated < 2_000, "default policy must still loop-abort");
        assert_eq!(def_req.job.finish_detail.name(), Some("repetition"));

        // 6. Client disconnect while emitting only ignored EOS tokens is detected immediately.
        let (mut disc_req, disc_rx) = active_with_stop(&dir, 131_072, true, 0, shipped());
        disc_req.emit(&[1]).unwrap();
        assert_eq!(disc_req.job.finish_detail.first_suppressed_stop(), Some(0));
        assert!(!disc_req.finished);
        drop(disc_rx);
        let err = disc_req
            .emit(&[1])
            .expect_err("V4.1 must detect disconnected client on ignored EOS");
        assert!(err.to_string().contains("client disconnected"), "unexpected error: {err:#}");
        assert_eq!(disc_req.generated, 1);
    }

    /// Full §6.1 Phase 1 bitwise `spec == decode` constrained matrix on DeepSeek V4.1:
    /// - greedy (`T = 0`) AND stochastic (`T = 0.8, top_p = 0.9, top_k = 40, min_p = 0.05`, fixed seed)
    /// - accept-0, partial-accept, full-accept + bonus, k = 0 collapse
    /// - `min_tokens` / `ignore_eos` + stop-only masks
    /// - mixed constrained/unconstrained C4 batch under tight `DECODE_ROWS` budget
    /// - finishing-frontier cached mask reuse (`round.plan.mask[frontier]`)
    /// - pre-truncation `console::Proposal` capture & post-truncation verification inputs.
    #[test]
    fn v41_constrained_spec_matches_decode_bitwise_greedy_sampled_mixed_c4_and_frontier_reuse() {
        let dir = byte_tokenizer();
        let sampled = cuteafd_core::TargetSamplingParams::new(0.8, 0.9, Some(40), 0.05, 1289).unwrap();

        // Deterministic per-(slot, step) logits over VOCAB so greedy AND stochastic
        // sampling produce distinct non-trivial distributions at every step.
        let make_logits_row = |slot: usize, step: usize| -> Vec<f32> {
            let mut row = vec![-12.0f32; VOCAB];
            let base = 64 + ((slot * 7 + step * 3) % 16);
            row[base] = 6.0;
            row[base + 1] = 5.4;
            row[base + 2] = 4.8;
            row[1] = if step % 4 == 2 { 6.5 } else { 2.0 }; // EOS competes periodically
            for k in 0..8usize {
                row[64 + k] = row[64 + k].max(3.0 + ((slot + step + k) % 5) as f32 * 0.25);
            }
            row
        };
        let make_scores = |rows: &[Vec<f32>]| -> ScoreRows {
            let mut bytes = Vec::with_capacity(rows.len() * VOCAB * 4);
            for row in rows {
                for &v in row {
                    bytes.extend_from_slice(&v.to_ne_bytes());
                }
            }
            ScoreRows::new(VOCAB, bytes).unwrap()
        };

        let run_c4 = |sampling: cuteafd_core::TargetSamplingParams,
                      drafts_on: bool|
         -> Vec<(Vec<u32>, InferenceFinishReason, bool)> {
            // C4 mixed batch:
            // slot 0: constrained (reasoning close 66 -> strict [67, 68, 69], stop=1), normal stop
            // slot 1: constrained stop-only under ignore_eos=true + min_tokens=5 (grammar [65, 66] -> stop 1 dropped -> unconstrained!)
            // slot 2: unconstrained with min_tokens=4
            // slot 3: unconstrained normal stop
            let mut active: Vec<Option<Active<'static>>> = Vec::new();
            let mut rxs = Vec::new();
            for slot in 0..4usize {
                let (ignore_eos, min_tokens, max_tokens) = match slot {
                    0 => (false, 0, 12),
                    1 => (true, 5, 10),
                    2 => (false, 4, 10),
                    _ => (false, 0, 10),
                };
                let (mut req, rx) = active_with_stop(&dir, max_tokens, ignore_eos, min_tokens, shipped());
                req.job.sampling = sampling;
                req.ticket = console::Ticket::new(slot as u64 + 1, 0, None);
                match slot {
                    0 => {
                        req.constraint = Some(
                            crate::shared::constraints::State::scripted_for_test(VOCAB, vec![1], vec![65, 66, 67, 68, 69])
                                .with_reasoning_close_for_test(66),
                        );
                    }
                    1 => {
                        req.constraint = Some(crate::shared::constraints::State::scripted_for_test(
                            VOCAB,
                            vec![1],
                            vec![65, 66],
                        ));
                    }
                    _ => {}
                }
                // Prefill anchor = 65
                req.emit(&[65]).unwrap();
                active.push(Some(req));
                rxs.push(rx);
            }

            let mut policy = drafts_on.then(|| {
                crate::shared::draft::history::Policy::new(
                    crate::shared::draft::length::DraftLength::default(),
                    4,
                    cuteafd_core::HeadScore::None,
                )
            });
            let mut saw_frontier_reuse = false;
            let mut saw_k0_collapse = false;
            let mut saw_partial_or_full_accept = false;

            for round_idx in 0..32usize {
                let members: Vec<usize> = (0..4)
                    .filter(|&s| !active[s].as_ref().unwrap().finished)
                    .collect();
                if members.is_empty() {
                    break;
                }
                // Deterministic drafts covering accept-0, partial-accept, full-accept+bonus, and k=0 collapse!
                let mut inputs: Vec<Vec<u32>> = members
                    .iter()
                    .map(|&slot| {
                        if !drafts_on {
                            return Vec::new();
                        }
                        let req = active[slot].as_ref().unwrap();
                        let g = req.generated;
                        match (slot, round_idx % 3) {
                            // Deliberate k=0 collapse on slot 0 round 0 (proposes illegal token 79 first).
                            (0, 0) => vec![79, 66, 67, 68],
                            // Partial / full legal drafts on slot 0 subsequent rounds.
                            (0, _) => vec![66, 67, 68, 69][g.saturating_sub(1).min(4)..].to_vec(),
                            // Slot 1 proposes legal + stop token to exercise stop pre-exclusion.
                            (1, _) if req.constraint.is_some() => vec![66, 1, 70, 71],
                            // Unconstrained siblings propose plausible tokens (some match, some miss).
                            _ => (0..4).map(|k| 64 + ((slot * 7 + (g + k) * 3) % 16) as u32).collect(),
                        }
                    })
                    .collect();

                if let Some(policy) = policy.as_mut() {
                    let plan_reqs: Vec<(u64, usize)> = members
                        .iter()
                        .map(|&s| {
                            let r = active[s].as_ref().unwrap();
                            (r.id(), (r.job.max_tokens - r.generated).saturating_sub(1))
                        })
                        .collect();
                    let _depths = policy.plan(&plan_reqs, 10); // tight DECODE_ROWS = 10 across C4!
                }
                let hinted = std::cell::RefCell::new(Vec::new());
                let backend = V41Verify::new(|batch| {
                    *hinted.borrow_mut() = batch.iter().map(|(_, rows)| rows.to_vec()).collect::<Vec<_>>();
                });
                let (shaped, spec) = plan_verification(backend, policy.as_mut(), 10, None,
                    verify_members(&active, &members), &mut inputs).unwrap();
                assert!(inputs.iter().map(Vec::len).sum::<usize>() <= 10);
                if spec { assert_eq!(hinted.into_inner(), inputs); }
                else { assert!(hinted.into_inner().is_empty()); }

                // Verify pre-truncation console Proposal preserves raw draft counts even after trim.
                if drafts_on && round_idx == 0 {
                    assert!(shaped.raw_draft_len[0] > 0 && inputs[0].len() == 1, "slot 0 round 0 must k=0 collapse");
                    saw_k0_collapse = true;
                    let pre_prop = console::Proposal::capture_pre_truncation(&shaped.pre_truncation, None);
                    let post_tally = console::Tally::new(
                        pre_prop,
                        &inputs,
                        &vec![1u32; members.len()],
                        &vec![vec![66]; members.len()],
                        None,
                    );
                    let _ = post_tally;
                }

                // Build SamplingRound (same production mask builder) and verify cached frontier mask reuse.
                let (sampling_round, raw_none, raw_forced) =
                    build_sampling_round(&active, &members, &inputs, false, true).unwrap();

                let mut score_rows = Vec::new();
                for (&slot, input) in members.iter().zip(&inputs) {
                    let g = active[slot].as_ref().unwrap().generated;
                    for j in 0..input.len() {
                        score_rows.push(make_logits_row(slot, g + j));
                    }
                }
                let scores = make_scores(&score_rows);

                let mut offset = 0usize;
                let mut outcomes = Vec::new();
                for (m_idx, (&slot, input)) in members.iter().zip(&inputs).enumerate() {
                    let req = active[slot].as_ref().unwrap();
                    let (_selected, decision, all_none, forced) =
                        verify_commit_member_traced(req, input, &scores, offset, None, true).unwrap();
                    assert_eq!(raw_none[m_idx], all_none);
                    assert_eq!(raw_forced[m_idx], forced);
                    for j in 0..input.len() {
                        let row = &sampling_round.plan.rows[offset + j].row;
                        assert_eq!(row.position, (req.generated + j) as u64);
                        assert_eq!(row.seed, req.job.sampling.seed());
                    }
                    // Verify finishing-frontier mask cached in SamplingRound equals prepare_verification_mask_row!
                    let frontier = offset + decision.accepted_inputs as usize - 1;
                    let row_in_round = frontier - offset;
                    if let Some(state) = req.constraint.as_ref() {
                        let expected_raw = state.prepare_verification_mask_row(input, row_in_round).unwrap();
                        let expected = req.job.stop_policy().apply_logit_mask(
                            expected_raw,
                            VOCAB,
                            &[1],
                            req.generated + row_in_round,
                        );
                        assert_eq!(
                            sampling_round.plan.mask[frontier], expected,
                            "V4.1 cached frontier mask must equal prepare_verification_mask_row + StopPolicy"
                        );
                        saw_frontier_reuse = true;
                    }
                    if drafts_on && decision.accepted_inputs > 1 {
                        saw_partial_or_full_accept = true;
                    }
                    let req_mut = active[slot].as_mut().unwrap();
                    req_mut.emit(&decision.emitted).unwrap();
                    let censored = crate::shared::draft::history::finish_censored(
                        req_mut.finished,
                        decision.accepted_inputs as usize,
                        input,
                        decision.emitted.last().copied(),
                    );
                    outcomes.push(crate::shared::draft::history::outcome(
                        req_mut.id(),
                        input.len(),
                        decision.accepted_inputs as usize,
                        censored,
                    ));
                    let _ = m_idx;
                    offset += input.len();
                }
                if let Some(policy) = policy.as_mut() {
                    policy.observe_timed(&outcomes, None);
                    for &slot in &members {
                        let r = active[slot].as_ref().unwrap();
                        if r.finished {
                            policy.release(r.id());
                        }
                    }
                }
            }
            if drafts_on {
                assert!(saw_frontier_reuse && saw_k0_collapse && saw_partial_or_full_accept);
            }
            (0..4)
                .map(|slot| {
                    let req = active[slot].as_ref().unwrap();
                    let mut reason = None;
                    while let Ok(ev) = rxs[slot].try_recv() {
                        if let InferenceChunk::Finish { finish_reason } = ev.unwrap() {
                            reason = Some(finish_reason);
                        }
                    }
                    (req.tokens.clone(), reason.unwrap(), req.constraint.is_some())
                })
                .collect()
        };

        for (label, sampling) in [("greedy", cuteafd_core::TargetSamplingParams::greedy()), ("sampled", sampled)] {
            let off = run_c4(sampling, false);
            let on = run_c4(sampling, true);
            assert_eq!(on, off, "V4.1 C4 mixed constrained batch {label}: drafts ON != drafts OFF");
            assert_eq!(on[0].0, vec![65, 66, 67, 68, 69, 1], "{label} slot 0 strict grammar");
            assert_eq!(on[0].1, InferenceFinishReason::Stop);
            assert_eq!(&on[1].0[..3], &[65, 66, 1], "{label} slot 1 stop-only drop under ignore_eos+min_tokens");
            assert_eq!(on[1].0.len(), 10);
            assert_eq!(on[1].1, InferenceFinishReason::Length);
            assert!(!on[1].2, "slot 1 finished grammar must be dropped");
        }
    }

    #[test]
    fn mixed_decode_hints_skip_only_image_members_without_changing_verification() -> Result<()> {
        use cuteafd_loader_io::{V41Image, V41_IMAGE_TOKEN_ID as IMAGE};
        type Chain<'a> = crate::families::deepseek_v41::v41_experts::dspark::DsparkChain<'a, 'a>;
        let dir = byte_tokenizer();
        let (mut vision, _vision_rx) = active(&dir, 8, shipped());
        let (mut text, _text_rx) = active(&dir, 8, shipped());
        vision.job.images.push(V41Image::from_rgb(1, 1, &[1, 2, 3])?);
        let (prompt, _, _) = admission::prepare(vision.job, vec![42, IMAGE], Default::default())?;
        vision.job = prompt.job;
        vision.tokens = prompt.tokens;
        vision.image_keys = prompt.keys;
        vision.emit(&[65])?;
        // The same raw ID outside an image span is text.
        text.tokens = vec![IMAGE];
        text.emit(&[71])?;
        let slots = [Some(text), Some(vision)];
        let members = [1, 0];
        let issued = std::cell::RefCell::new(Vec::new());
        let backend = || V41Verify::new(|batch| {
            issued.borrow_mut().push(batch.iter().map(|(prefix, rows)| (prefix.to_vec(), rows.to_vec())).collect::<Vec<_>>());
        });
        prefetch_anchors(&backend(), &slots, &members);
        let mut inputs = [vec![65, 66], vec![71]];
        shape_inputs::<Chain<'_>>(None, &slots, &members, &mut inputs, backend())?;
        assert_eq!(inputs, [vec![65, 66], vec![71]]);
        inputs[1].push(72);
        shape_inputs::<Chain<'_>>(None, &slots, &members, &mut inputs, backend())?;
        assert_eq!(inputs, [vec![65, 66], vec![71, 72]]);
        prefetch_anchors(&backend(), &slots, &[1]);
        assert_eq!(issued.into_inner(), [
            vec![(vec![IMAGE], vec![71])],
            vec![(vec![IMAGE], vec![71, 72])],
        ]);
        Ok(())
    }

    #[test]
    fn decode_hints_follow_grammar_cancellation_and_slot_reuse() {
        let dir = byte_tokenizer();
        let (mut a, _rx_a) = active(&dir, 8, shipped());
        let (mut b, rx_b) = active(&dir, 8, shipped());
        a.constraint = Some(crate::shared::constraints::State::scripted_for_test(VOCAB, vec![1], vec![65, 66]));
        a.tokens = vec![7, 8, 9];
        a.emit(&[65]).unwrap();
        b.emit(&[68]).unwrap();
        let mut slots = [Some(a), Some(b)];
        let members = [1, 0];
        let mut inputs = [vec![68], vec![65, 66, 70]];
        let issued = std::cell::RefCell::new(Vec::new());
        let backend = || V41Verify::new(|batch| {
            issued.borrow_mut().push(batch.iter().map(|(prefix, rows)| (prefix.to_vec(), rows.to_vec())).collect::<Vec<_>>());
        });
        prefetch_anchors(&backend(), &slots, &members);
        type Chain<'a> = crate::families::deepseek_v41::v41_experts::dspark::DsparkChain<'a, 'a>;
        let shaped = shape_inputs::<Chain<'_>>(None, &slots, &members, &mut inputs, backend()).unwrap();
        assert_eq!(shaped.pre_truncation[1], [66, 70]);
        assert_eq!(inputs[1], [65, 66]);
        drop(rx_b);
        shape_inputs::<Chain<'_>>(None, &slots, &members, &mut inputs, backend()).unwrap();
        let (mut c, _rx_c) = active(&dir, 8, shipped());
        c.emit(&[77, 78]).unwrap();
        slots[1] = Some(c);
        slots[0].as_mut().unwrap().finished = true;
        prefetch_anchors(&backend(), &slots, &members);
        assert_eq!(issued.into_inner(), [
            vec![(vec![], vec![68]), (vec![7, 8, 9], vec![65])],
            vec![(vec![], vec![68]), (vec![7, 8, 9], vec![65, 66])],
            vec![(vec![7, 8, 9], vec![65, 66])],
            vec![(vec![77], vec![78])],
        ]);
    }

    #[test]
    fn v41_cpu_fallback_mask_failure_isolates_single_request_without_link_reset() {
        let dir = byte_tokenizer();
        let make_scores = |rows: &[Vec<f32>]| -> ScoreRows {
            let mut bytes = Vec::with_capacity(rows.len() * VOCAB * 4);
            for row in rows {
                for &v in row {
                    bytes.extend_from_slice(&v.to_ne_bytes());
                }
            }
            ScoreRows::new(VOCAB, bytes).unwrap()
        };

        let broken_constraint = crate::shared::constraints::State::scripted_for_test(VOCAB, vec![1], vec![65, 66]);
        let healthy_constraint = crate::shared::constraints::State::scripted_for_test(VOCAB, vec![1], vec![65, 66]);

        let (mut req1, mut rx1) = active_with_stop(&dir, 8, false, 0, shipped());
        req1.ticket = console::Ticket::new(101, 0, None);
        req1.constraint = Some(broken_constraint);
        req1.emit(&[65]).unwrap();
        req1.constraint.as_ref().unwrap().inject_persistent_mask_fault_for_test();

        let (mut req2, mut rx2) = active_with_stop(&dir, 8, false, 0, shipped());
        req2.ticket = console::Ticket::new(202, 0, None);
        req2.constraint = Some(healthy_constraint);
        req2.emit(&[65]).unwrap();

        let req1_id = req1.id();
        let mut active: Vec<Option<Active<'static>>> = vec![Some(req1), Some(req2)];

        // The pre-launch terminal must preserve attribution even after a
        // healthy sibling's rows have been added to the shared batch.
        let err = build_sampling_round(&active, &[1, 0], &[vec![65], vec![65]], false, true)
            .err().expect("invalid grammar reached sampled launch");
        assert_eq!(err.downcast_ref::<crate::shared::serve::RequestFailure>().unwrap().id, req1_id);

        // Build scores for a 2-request CPU-fallback round (round = None).
        let make_row = |top: usize| -> Vec<f32> {
            let mut logits = vec![-10.0f32; VOCAB];
            logits[top] = 6.0;
            logits[(top + 1) % VOCAB] = 5.0;
            logits
        };
        let scores = make_scores(&[make_row(66), make_row(66)]);

        // Request 1 fails on the CPU-fallback mask path (`round = None`) and MUST surface
        // as `RequestFailure(req1_id)` so `round_failure::handle` isolates only request 1
        // and never triggers an expert link reset.
        let err = verify_commit_member_traced(
            active[0].as_ref().unwrap(),
            &[65],
            &scores,
            0,
            None,
            false,
        )
        .unwrap_err();
        let failure = err
            .downcast_ref::<crate::shared::serve::RequestFailure>()
            .expect("V4.1 CPU fallback mask failure must wrap in RequestFailure");
        assert_eq!(failure.id, req1_id);

        use round_failure::handle as handle_round_failure;
        let mut resets = 0usize;
        handle_round_failure(&mut active, err, || {
            resets += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(resets, 0, "per-request CPU fallback mask failure must NOT reset expert links");
        assert!(active[0].as_ref().unwrap().failed, "broken request 1 must be marked failed");
        assert!(active[0].as_ref().unwrap().finished, "broken request 1 must be marked finished");
        let mut rx1_saw_err = false;
        while let Ok(ev) = rx1.try_recv() {
            if ev.is_err() {
                rx1_saw_err = true;
            }
        }
        assert!(rx1_saw_err, "broken request 1 client must receive Err");
        assert!(!active[1].as_ref().unwrap().failed, "healthy sibling request 2 must NOT be failed");
        assert!(!active[1].as_ref().unwrap().finished, "healthy sibling request 2 must remain active");

        // Also confirm the frontier-row CPU-fallback mask path wraps errors in `RequestFailure`.
        let sched_src = include_str!("scheduler.rs");
        let commit_fn = sched_src.split_once("\nfn prepare_commit_lane<").unwrap().1
            .split_once("\nfn publish_commit_lane<").unwrap().0;
        let frontier_mask_section = commit_fn.split_once("prepare_verification_mask_row(input, row_in_round)").unwrap().1;
        assert!(
            frontier_mask_section.trim_start().starts_with(".map_err(|error| crate::shared::serve::RequestFailure::new(request.id(), error))?"),
            "V4.1 CPU fallback frontier mask must wrap errors in RequestFailure"
        );

        // Request 2 continues on subsequent CPU-fallback rounds and finishes cleanly!
        for step in 0..4 {
            if active[1].as_ref().unwrap().finished {
                break;
            }
            let row = make_row(66 + step);
            let scores = make_scores(&[row]);
            let anchor = active[1].as_ref().unwrap().anchor;
            let (_selected, decision, _, _) = verify_commit_member_traced(
                active[1].as_ref().unwrap(),
                &[anchor],
                &scores,
                0,
                None,
                false,
            )
            .unwrap();
            active[1].as_mut().unwrap().emit(&decision.emitted).unwrap();
        }
        let req2_final = active[1].as_ref().unwrap();
        assert!(req2_final.finished && !req2_final.failed, "sibling request 2 must finish cleanly");
        assert_eq!(req2_final.tokens, vec![65, 66, 1]);
        let mut req2_reason = None;
        while let Ok(ev) = rx2.try_recv() {
            if let InferenceChunk::Finish { finish_reason } = ev.expect("sibling must see zero errors") {
                req2_reason = Some(finish_reason);
            }
        }
        assert_eq!(req2_reason, Some(InferenceFinishReason::Stop));
    }

    fn make_scores(rows: &[Vec<f32>]) -> ScoreRows {
        let mut bytes = Vec::with_capacity(rows.len() * VOCAB * 4);
        for row in rows {
            for &v in row {
                bytes.extend_from_slice(&v.to_ne_bytes());
            }
        }
        ScoreRows::new(VOCAB, bytes).unwrap()
    }
    fn make_row(top: usize) -> Vec<f32> {
        let mut logits = vec![-10.0f32; VOCAB];
        logits[top] = 6.0;
        logits[(top + 1) % VOCAB] = 5.0;
        logits
    }

    #[test]
    fn v41_settlement_keeps_exact_rows_and_frontiers_in_lane_order() -> Result<()> {
        let dir = byte_tokenizer();
        let (mut stop, _stop_rx) = active(&dir, 8, shipped());
        let (mut miss, _miss_rx) = active(&dir, 8, shipped());
        let (mut bonus, _bonus_rx) = active_with_stop(&dir, 8, true, 0, shipped());
        stop.emit(&[65])?;
        miss.emit(&[68])?;
        bonus.emit(&[71])?;
        let mut slots = [Some(miss), Some(bonus), Some(stop)];
        let members = [2, 0, 1];
        let inputs = [vec![65, 66, 1], vec![68, 69, 70], vec![71, 1]];
        // EOS is a matched input in both outer members. Only the first stops.
        // The middle member rejects both draft rows after its correction.
        let scores = make_scores(&[66, 1, 67, 72, 73, 74, 1, 75].map(make_row));
        let prepare = |scores: &ScoreRows| prepare_commit_lane(0, None, &slots, &members, &inputs, scores,
            None::<&DraftRuntime<'_, 'static>>, 0, None, true, true);
        let short = ScoreRows::from_greedy(VOCAB, vec![(66, 1.0)])?;
        assert!(prepare(&short).is_err());
        let decision = prepare(&scores)?;
        assert!(slots.iter().flatten().all(|r| r.next_after_commit.is_none() && r.generated == 1));
        let (accepted, emitted, emissions, kept, masks, forced) =
            publish_commit_lane(&mut slots, &members, &mut None, decision)?;
        assert_eq!((accepted, emitted), (3, 5));
        assert_eq!(kept, [3, 1, 2]);
        assert_eq!(emissions, [vec![66, 1], vec![72], vec![1, 75]]);
        assert_eq!(masks, [true; 3]);
        assert_eq!(forced.iter().map(Vec::len).collect::<Vec<_>>(), [3, 3, 2]);
        assert_eq!(slots[2].as_ref().unwrap().next_after_commit.as_ref().unwrap().select(None)?, 67);
        assert!(slots[..2].iter().flatten().all(|r| r.next_after_commit.is_none()));
        Ok(())
    }

    #[test]
    fn v41_prepare_commit_lane_records_probe_rows_once_after_member_failure_retry() {
        use cuteafd_api::openai::probe::{Probe, ProbeSpec};
        let dir = byte_tokenizer();
        let probe0 = Probe::new(ProbeSpec { record_rows: 4, ..Default::default() });
        let (mut req0, _rx0) = active_with_stop(&dir, 8, false, 0, shipped());
        req0.ticket = console::Ticket::new(301, 0, None);
        req0.job.probe = Some(probe0.clone());
        req0.constraint = Some(crate::shared::constraints::State::scripted_for_test(VOCAB, vec![1], vec![65, 66]));
        req0.emit(&[65]).unwrap();

        let (mut req1, mut rx1) = active_with_stop(&dir, 8, false, 0, shipped());
        req1.ticket = console::Ticket::new(302, 0, None);
        req1.constraint = Some(crate::shared::constraints::State::scripted_for_test(VOCAB, vec![1], vec![65, 66]));
        req1.emit(&[65]).unwrap();
        req1.constraint.as_ref().unwrap().inject_persistent_mask_fault_for_test();

        let req1_id = req1.id();
        let expected_pos = req0.tokens.len();
        let mut active: Vec<Option<Active<'static>>> = vec![Some(req0), Some(req1)];

        // Round attempt 1: member 0 passes, member 1 fails with `RequestFailure`.
        // Probe rows for member 0 MUST NOT be recorded before member 1 succeeds.
        let scores_both = make_scores(&[make_row(66), make_row(66)]);
        let err = prepare_commit_lane(
            0,
            None,
            &active,
            &[0, 1],
            &[vec![65], vec![65]],
            &scores_both,
            None::<&DraftRuntime<'_, 'static>>,
            0,
            None,
            false,
            false,
        )
        .err()
        .expect("later member failure must abort prepare_commit_lane");
        let failure = err
            .downcast_ref::<crate::shared::serve::RequestFailure>()
            .expect("must return RequestFailure for member 1");
        assert_eq!(failure.id, req1_id);
        assert_eq!(
            probe0.record().rows.len(),
            0,
            "failed round must NOT record earlier member's probe rows"
        );

        // Isolate member 1 and retry the round with surviving member 0 alone.
        use round_failure::handle as handle_round_failure;
        let mut resets = 0usize;
        handle_round_failure(&mut active, err, || {
            resets += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(resets, 0);
        let mut rx1_saw_err = false;
        while let Ok(ev) = rx1.try_recv() {
            if ev.is_err() {
                rx1_saw_err = true;
            }
        }
        assert!(rx1_saw_err, "isolated member 1 must receive Err");

        let row0 = make_row(66);
        let scores_retry = make_scores(&[row0.clone()]);
        let decision = prepare_commit_lane(
            0,
            None,
            &active,
            &[0],
            &[vec![65]],
            &scores_retry,
            None::<&DraftRuntime<'_, 'static>>,
            0,
            None,
            false,
            false,
        )
        .unwrap();
        assert_eq!(decision.plan.emissions, vec![vec![66]]);
        let recorded = probe0.record();
        assert_eq!(
            recorded.rows.len(),
            1,
            "retried round must record surviving member's probe row exactly once"
        );
        assert_eq!(recorded.rows[0].position, expected_pos);
        assert_eq!(
            recorded.rows[0].hash,
            cuteafd_api::openai::probe::summarize(expected_pos, &row0, 1, &[]).hash
        );
    }
}

#[cfg(test)]
mod telemetry_tests {
    /// `active_decode` is read from each publish's live `active` count by
    /// `graph_capture_stats`, so the idle publish (an empty running set) reports 0
    /// whatever an earlier publish reported: nothing is stored that could stay set
    /// across the idle wait.
    #[test]
    fn active_decode_is_the_running_set_at_each_publish() {
        use super::*;
        let waiter = cuteafd_engine::prefix::DeferredAdmission::default();
        let mut encoder = cuteafd_engine::media::FakeEncoder::default();
        let media = admission::Media::new(&mut encoder, 4).unwrap();
        let reserve = KvReserve::new(cuteafd_engine::reserve::ReserveConfig::new(16_384, 0, -1, 131_072).unwrap(), UNIT_TOKENS);
        let prefixes = PrefixCache::disabled();
        let mut busy = serving_stats(&prefixes, &waiter, &media, 0, &reserve, 0, 3);
        crate::shared::probe::graph_capture_stats(&mut busy);
        assert_eq!(busy["phases"]["active_decode"], 3);
        let mut idle = serving_stats(&prefixes, &waiter, &media, 0, &reserve, 0, 0);
        crate::shared::probe::graph_capture_stats(&mut idle);
        assert_eq!(idle["phases"]["active_decode"], 0, "the idle publish must not keep the busy count");
        assert!(idle["graph_instantiate_ns"].is_u64());
        // The exchange group is published beside it, per rank.
        assert_eq!(idle["exchange"]["expert_prefill_units"]["units_total"].as_array().unwrap().len(),
            cuteafd_core::MAX_SPARK_WORLD);
    }
}

#[cfg(test)]
mod prefix_point_boundaries_tests {
    use super::*;
    use clap::Parser;
    use cuteafd_api::openai::probe::{Probe, ProbeColdStep, ProbeSpec};
    use cuteafd_engine::prefix::SHARED_START_MIN_TOKENS;

    const SYNTH_SYSTEM: u32 = 4;
    const SYNTH_USER: u32 = 5;
    const SYNTH_ASSISTANT: u32 = 6;
    const SYNTH_LATEST_REMINDER: u32 = 7;
    const SYNTH_THINK: u32 = 8;
    const SYNTH_THINK_END: u32 = 9;

    const V41_SYSTEM: u32 = 128_799;
    const V41_USER: u32 = 128_803;
    const V41_ASSISTANT: u32 = 128_804;
    const V41_LATEST_REMINDER: u32 = 128_828;

    fn v41_tokenizer_dir() -> Result<tempfile::TempDir> {
        let dir = tempfile::tempdir()?;
        let added = |id: u32, content: &str| {
            serde_json::json!({
                "id": id,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            })
        };
        let tokenizer = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                added(0, "<｜begin▁of▁sentence｜>"),
                added(1, "<｜end▁of▁sentence｜>"),
                added(SYNTH_SYSTEM, "<｜System｜>"),
                added(SYNTH_USER, "<｜User｜>"),
                added(SYNTH_ASSISTANT, "<｜Assistant｜>"),
                added(SYNTH_LATEST_REMINDER, "<｜latest_reminder｜>"),
                added(SYNTH_THINK, "<think>"),
                added(SYNTH_THINK_END, "</think>"),
            ],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<｜begin▁of▁sentence｜>": 0,
                    "<｜end▁of▁sentence｜>": 1,
                    "<unk>": 2,
                    "x": 3
                },
                "unk_token": "<unk>",
            }
        });
        std::fs::write(dir.path().join("tokenizer.json"), tokenizer.to_string())?;
        Ok(dir)
    }

    fn parse_serve_native(extra: &[&str]) -> std::result::Result<crate::cli::NativeServeArgs, clap::Error> {
        #[derive(Parser)]
        struct Wrap {
            #[command(flatten)]
            args: crate::cli::NativeServeArgs,
        }
        let mut argv = vec!["serve-native", "--snapshot", "/unused", "--native-lib", "/unused.so"];
        argv.extend_from_slice(extra);
        Wrap::try_parse_from(argv).map(|w| w.args)
    }

    fn prompt_with(tokens: Vec<u32>, spans: &[cuteafd_core::MediaSpan]) -> Prompt {
        let (job, _rx) = crate::shared::qwen::scheduler::testing::native_request("", 16);
        let keys = ImageKeys::new(&tokens, VOCAB as u32, spans).unwrap();
        Prompt { job, tokens, keys }
    }

    #[test]
    fn cli_defaults_off_accepts_auto_and_counts_and_rejects_invalid_values() -> Result<()> {
        let default_args = parse_serve_native(&[])?;
        assert_eq!(default_args.prefix.prefix_point_boundaries, None);
        assert_eq!(default_args.prefix.prefix_point_gap, 0);

        let dir = v41_tokenizer_dir()?;
        let starts = load_message_starts(dir.path())?;
        let mut tokens = vec![3u32; 2048];
        tokens[0] = 0;
        tokens[1] = SYNTH_SYSTEM;
        tokens[1200] = SYNTH_USER;
        tokens[2046] = SYNTH_ASSISTANT;
        // Default (unset) keeps shared_start OFF until hardware measurement (#1389).
        assert_eq!(default_args.prefix.shared_start(&tokens, &starts), None);

        let off = parse_serve_native(&["--prefix-point-boundaries", "0"])?;
        assert_eq!(
            off.prefix.prefix_point_boundaries,
            Some(crate::shared::prefix::PointBoundaries::Last(0))
        );
        assert_eq!(off.prefix.shared_start(&tokens, &starts), None);

        let auto = parse_serve_native(&["--prefix-point-boundaries", "auto"])?;
        assert_eq!(
            auto.prefix.prefix_point_boundaries,
            Some(crate::shared::prefix::PointBoundaries::Auto)
        );
        assert_eq!(auto.prefix.shared_start(&tokens, &starts), Some(1200));

        for (raw, expected_n) in [("1", 1usize), ("2", 2usize)] {
            let explicit = parse_serve_native(&["--prefix-point-boundaries", raw])?;
            assert_eq!(
                explicit.prefix.prefix_point_boundaries,
                Some(crate::shared::prefix::PointBoundaries::Last(expected_n))
            );
            assert_eq!(explicit.prefix.shared_start(&tokens, &starts), Some(1200));
            assert_eq!(explicit.prefix.points().boundaries, expected_n);
        }

        for invalid in ["on", "off", "-1", "", "foo"] {
            assert!(
                parse_serve_native(&["--prefix-point-boundaries", invalid]).is_err(),
                "invalid value {invalid:?} must fail closed"
            );
        }
        Ok(())
    }

    #[test]
    fn message_starts_resolve_verified_v41_control_tokens() -> Result<()> {
        let dir = v41_tokenizer_dir()?;
        assert_eq!(
            crate::shared::prefix::marker_ids(dir.path(), &V41_MESSAGE_STARTS)?,
            vec![SYNTH_SYSTEM, SYNTH_USER, SYNTH_ASSISTANT, SYNTH_LATEST_REMINDER]
        );
        assert_eq!(
            crate::shared::prefix::header_ids(dir.path(), crate::shared::prefix::DEEPSEEK_USER)?,
            vec![SYNTH_USER]
        );
        // When the real cached V4.1 checkpoint is available, verify against its exact tokenizer.json too.
        if let Some(home) = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME") {
            let snaps = std::path::Path::new(&home)
                .join("hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots");
            if let Ok(mut entries) = std::fs::read_dir(&snaps) {
                if let Some(Ok(entry)) = entries.next() {
                    let snapshot = entry.path();
                    assert_eq!(
                        crate::shared::prefix::marker_ids(&snapshot, &V41_MESSAGE_STARTS)?,
                        vec![V41_SYSTEM, V41_USER, V41_ASSISTANT, V41_LATEST_REMINDER]
                    );
                    assert_eq!(
                        crate::shared::prefix::header_ids(&snapshot, crate::shared::prefix::DEEPSEEK_USER)?,
                        vec![V41_USER]
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn plan_segments_off_is_unchanged_and_auto_or_explicit_cuts_at_v41_boundaries() -> Result<()> {
        let dir = v41_tokenizer_dir()?;
        let starts = load_message_starts(dir.path())?;
        // Multi-turn V4.1 prompt: system (0..1500), first user (1500..2200),
        // assistant (2200..2600), mid-conversation system/reminder (2600..2800),
        // second user (2800..3098), generation prompt `<｜Assistant｜><think>` (3098..3100).
        let mut tokens = vec![3u32; 3100];
        tokens[0] = 0;
        tokens[1] = SYNTH_SYSTEM;
        tokens[1500] = SYNTH_USER;
        tokens[2200] = SYNTH_ASSISTANT;
        tokens[2600] = SYNTH_LATEST_REMINDER;
        tokens[2800] = SYNTH_USER;
        tokens[3098] = SYNTH_ASSISTANT;
        tokens[3099] = SYNTH_THINK;
        let prompt = prompt_with(tokens.clone(), &[]);

        // Default (unset) and explicit 0 produce a single unsegmented prefill.
        for extra in [&[][..], &["--prefix-point-boundaries", "0"][..]] {
            let args = parse_serve_native(extra)?;
            let segs = plan_segments(&args.prefix, &starts, &prompt, 3100, 0, 0, 2752, true, Some(64));
            assert_eq!(segs, vec![V41Segment { end: 3100, capture: true }], "{extra:?}");
        }

        // `auto` adds only the shared start before the first `<｜User｜>` (>= 1024).
        let auto = parse_serve_native(&["--prefix-point-boundaries", "auto"])?;
        assert_eq!(
            plan_segments(&auto.prefix, &starts, &prompt, 3100, 0, 0, 2752, true, Some(64)),
            vec![
                V41Segment { end: 1500, capture: true },
                V41Segment { end: 3100, capture: true },
            ]
        );
        // Once restored at or past shared_start, no redundant cut is planned.
        assert_eq!(
            plan_segments(&auto.prefix, &starts, &prompt, 3100, 1500, 1500, 2752, true, Some(64)),
            vec![V41Segment { end: 3100, capture: true }]
        );
        // Short system prompt (< SHARED_START_MIN_TOKENS) keeps a single segment.
        let mut short_sys = vec![3u32; 2000];
        short_sys[1] = SYNTH_SYSTEM;
        short_sys[SHARED_START_MIN_TOKENS - 1] = SYNTH_USER;
        let short_prompt = prompt_with(short_sys, &[]);
        assert_eq!(
            plan_segments(&auto.prefix, &starts, &short_prompt, 2000, 0, 0, 2752, true, Some(64)),
            vec![V41Segment { end: 2000, capture: true }]
        );

        // Explicit `1` and `2` keep shared_start plus the last N V4.1 message boundaries.
        let one = parse_serve_native(&["--prefix-point-boundaries", "1"])?;
        assert_eq!(
            plan_segments(&one.prefix, &starts, &prompt, 3100, 0, 0, 2752, true, Some(64)),
            vec![
                V41Segment { end: 1500, capture: true },
                V41Segment { end: 3098, capture: true },
                V41Segment { end: 3100, capture: true },
            ]
        );
        let two = parse_serve_native(&["--prefix-point-boundaries", "2"])?;
        assert_eq!(
            plan_segments(&two.prefix, &starts, &prompt, 3100, 0, 0, 2752, true, Some(64)),
            vec![
                V41Segment { end: 1500, capture: true },
                V41Segment { end: 2800, capture: true },
                V41Segment { end: 3098, capture: true },
                V41Segment { end: 3100, capture: true },
            ]
        );

        // V4.1 unstable-tail (`prompt_mark == len - 1`, before final `<think>`): all intermediate
        // points stay strictly `< prefill_end` (`3099`).
        assert_eq!(
            plan_segments(&one.prefix, &starts, &prompt, 3099, 0, 0, 2752, true, Some(64)),
            vec![
                V41Segment { end: 1500, capture: true },
                V41Segment { end: 3098, capture: true },
                V41Segment { end: 3099, capture: true },
            ]
        );

        // Cold probe keeps the exact same segment cuts with capture=false for byte-exact parity.
        let mut cold_prompt = prompt_with(tokens.clone(), &[]);
        cold_prompt.job.probe = Some(Probe::new(ProbeSpec { cold: true, ..Default::default() }));
        assert_eq!(
            plan_segments(&auto.prefix, &starts, &cold_prompt, 3100, 0, 0, 2752, true, Some(64)),
            vec![
                V41Segment { end: 1500, capture: false },
                V41Segment { end: 3100, capture: false },
            ]
        );
        // Cache disabled keeps the shared-start cut with capture=false.
        assert_eq!(
            plan_segments(&auto.prefix, &starts, &prompt, 3100, 0, 0, 2752, false, None),
            vec![
                V41Segment { end: 1500, capture: false },
                V41Segment { end: 3100, capture: false },
            ]
        );

        // V4.1 SWA bounded partial replay (`committed_end = source_end > cached = replay_start`):
        // never places a cut <= source_end (which would split EncoderReplay), preserves later
        // cuts > source_end, and keeps final capture when cached < prefill_end (even when
        // source_end == prefill_end).
        assert_eq!(
            plan_segments(&two.prefix, &starts, &prompt, 3100, 1600, 1472, 2752, true, Some(64)),
            vec![
                V41Segment { end: 2800, capture: true },
                V41Segment { end: 3098, capture: true },
                V41Segment { end: 3100, capture: true },
            ]
        );
        assert_eq!(
            plan_segments(&auto.prefix, &starts, &prompt, 3100, 3100, 2972, 2752, true, Some(64)),
            vec![V41Segment { end: 3100, capture: true }]
        );

        // Never cuts inside an image span.
        let image = cuteafd_core::MediaSpan {
            start: 1450,
            len: 100,
            key: cuteafd_core::ImageKey([9; 32]).into(),
        };
        let image_prompt = prompt_with(tokens.clone(), &[image]);
        assert_eq!(
            plan_segments(&auto.prefix, &starts, &image_prompt, 3100, 0, 0, 2752, true, Some(64)),
            vec![V41Segment { end: 3100, capture: true }]
        );

        // Scoring and cold_steps probes stay unsegmented (scoring probes are also cold).
        let mut scoring_prompt = prompt_with(tokens.clone(), &[]);
        scoring_prompt.job.probe = Some(Probe::new(ProbeSpec { score_from: Some(2000), ..Default::default() }));
        assert_eq!(
            plan_segments(&auto.prefix, &starts, &scoring_prompt, 2000, 0, 0, 2752, true, Some(64)),
            vec![V41Segment { end: 2000, capture: false }]
        );
        let mut cold_steps_prompt = prompt_with(tokens, &[]);
        cold_steps_prompt.job.probe = Some(Probe::new(ProbeSpec {
            cold_steps: vec![ProbeColdStep { end: 3100, decode: false }],
            ..Default::default()
        }));
        assert_eq!(
            plan_segments(&auto.prefix, &starts, &cold_steps_prompt, 3100, 0, 0, 2752, true, Some(64)),
            vec![V41Segment { end: 3100, capture: true }]
        );
        Ok(())
    }

    #[test]
    fn shared_start_follower_defers_until_intermediate_capture_and_wakes_immediately() {
        let mut donor_tokens = vec![3u32; 2200];
        donor_tokens[1500] = SYNTH_USER;
        donor_tokens[1501] = 42;
        let mut follower_tokens = vec![3u32; 2300];
        follower_tokens[1500] = SYNTH_USER;
        follower_tokens[1501] = 99; // Different user message after shared system prompt.

        let donor = prompt_with(donor_tokens, &[]);
        let follower = admission::Prepared {
            request: prompt_with(follower_tokens, &[]),
            media: cuteafd_engine::media::RequestMedia::new(Vec::new(), 1, 2300).unwrap(),
            jobs: Vec::new(),
        };
        let waiters = std::collections::VecDeque::from([follower]);

        // With PREFIX_POINT_BOUNDARIES=0 (only final prompt segment), distinct user prompt does not defer.
        let off_segments = [V41Segment { end: 2200, capture: true }];
        assert!(!prefix_deferred(
            &waiters[0].request,
            [PrefixDonor::from((&donor, &off_segments[..]))].into_iter(),
            Some(64),
        ));

        // With PREFIX_POINT_BOUNDARIES=auto (shared_start=1500 pending in segment 0): follower defers
        // and host_pending stays false so decode lanes do not spin at round 0.
        let auto_segments = [
            V41Segment { end: 1500, capture: true },
            V41Segment { end: 2200, capture: true },
        ];
        let donor_seg0 = [PrefixDonor::from((&donor, &auto_segments[..]))];
        assert!(prefix_waiters_blocked(&waiters, &donor_seg0, Some(64)));
        assert!(!host_pending(false, false, &waiters, &donor_seg0, Some(64)));

        // If the follower already has a cached prefix >= 1500, it never defers behind segment 0.
        assert!(!prefix_deferred_with_resume(
            &waiters[0].request,
            donor_seg0.iter().copied(),
            1500,
            Some(64),
        ));

        // The moment the donor captures segment 0 and advances segment_index to 1, the follower
        // wakes immediately even while the donor is still prefilling segment 1.
        let donor_seg1 = [PrefixDonor::from((&donor, &auto_segments[1..]))];
        assert!(!prefix_waiters_blocked(&waiters, &donor_seg1, Some(64)));
        assert!(host_pending(false, false, &waiters, &donor_seg1, Some(64)));

        // A cold-probe donor (`capture: false`) never blocks followers.
        let cold_segments = [
            V41Segment { end: 1500, capture: false },
            V41Segment { end: 2200, capture: false },
        ];
        let cold_donor = [PrefixDonor::from((&donor, &cold_segments[..]))];
        assert!(!prefix_waiters_blocked(&waiters, &cold_donor, Some(64)));
    }
}
