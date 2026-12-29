//! GLM 5.3 / Mistral Large 4 adapter for the shared request scheduler (`shared::qwen::scheduler::Backend`).
//!
//! The shared scheduler owns request admission, batching, prefix-cache orchestration,
//! KV chunk reservation, token selection, `xgrammar` constrained decoding, history-copy
//! speculation policy, and `/v1/stats` publication. This adapter retains GLM/ML4's
//! execution, MLA/ContextSplit/layers/heads KV placement, optional BMS open-page staging
//! and commit sealing, DFlash2 / bundled `mtp_dspark` drafter integration, and Mistral
//! Large 4 Pixtral vision feature injection.
use super::{
    engine::{GlmEngine, GlmPlacement, DECODE_ROWS, PAGE_ROWS},
    ml4_media,
    prefix::GlmPrefix,
};
use crate::shared::{
    draft::state::DraftState,
    prefill_packing::{self, Limits, MemberOutcome},
    prefix::{HostCopyEngine, PrefixArgs, Toggle},
    probe,
    qwen::scheduler::{self, DraftSeq, DraftTiming, PrefillSeq, Prompt, Verified},
    serve::GLM_MESSAGE_STARTS,
    spark_intake::SparkLink,
    speculation::dflash::{ContextRow, DraftSeq as DflashSeq, TAP_ROWS},
    token_io::{DeviceLogits, SelectBatch, TokenSelector},
};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::{NativeFailure, NativeRequest};
use cuteafd_engine::{
    media::{EmbeddingCache, EncodeJob, MediaError, RequestMedia},
    prefix::{PrefixCache, PrefixConfig, PrefixFamily, RefPagePool},
};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_io::media::MistralSpanExpander;
use cuteafd_loader_placement::placement::planner::Receipt;
use std::{
    cell::{Cell, Ref, RefCell},
    collections::BTreeSet,
    path::Path,
    rc::Rc,
};

/// The serving decode path the idle-server `verify_timing` probe drives.
struct TimingTarget<'r, 'e, 'l, 'a> {
    engine: &'r GlmEngine<'e>,
    transport: Option<&'r mut SparkLink<'l>>,
    runtime: &'r tokio::runtime::Runtime,
    selector: &'r mut TokenSelector<'a>,
    logits: Option<DeviceLogits>,
}

impl probe::verify_timing::VerifyTarget for TimingTarget<'_, '_, '_, '_> {
    type Placement = GlmPlacement;
    fn prefill(&mut self, placement: &mut GlmPlacement, tokens: &[u32]) -> Result<()> {
        let experts = self.transport.as_deref_mut().map(|t| (t, self.runtime));
        self.engine.prefill_device(placement, tokens, experts, 1)?.context("verify timing needs every layer")?;
        Ok(())
    }
    fn verify(
        &mut self,
        step: &mut [(&mut GlmPlacement, usize)],
        tokens: &[u32],
        forced: Option<usize>,
    ) -> Result<probe::verify_timing::Buckets> {
        let experts = self.transport.as_deref_mut().map(|t| (t, self.runtime));
        let (logits, buckets) = self.engine.verify_timing_device(step, tokens, experts, forced)?;
        self.logits = Some(logits.context("verify timing needs every layer")?);
        Ok(buckets)
    }
    fn select(&mut self, batch: &SelectBatch) -> Result<usize> {
        Ok(self.selector.select(self.logits.as_ref().context("selection before a verify")?, batch)?.len())
    }
    fn synchronize(&mut self) -> Result<()> {
        self.engine.synchronize()
    }
    fn len(placement: &GlmPlacement) -> usize {
        placement.len
    }
    fn reset(placement: &mut GlmPlacement, len: usize) {
        placement.len = len;
    }
    fn replay_ready(&self) -> bool {
        self.engine.production_replay_ready()
    }
}

/// Validates that appending `rows` tokens at `placement.len` stays within `max_context`
/// and `placement.pages`, and targets only private non-aliased COW pages (`refs == 1`).
fn check_writable(placement: &GlmPlacement, rows: usize, max_context: usize, pool: &RefPagePool) -> Result<()> {
    let end = placement.len.checked_add(rows).context("GLM append extent overflow")?;
    ensure!(
        rows > 0 && end <= max_context && end.div_ceil(PAGE_ROWS) <= placement.pages.len(),
        "GLM append of {rows} rows at {} exceeds reserved pages",
        placement.len
    );
    for page in placement.len / PAGE_ROWS..end.div_ceil(PAGE_ROWS) {
        let id = placement.pages[page];
        ensure!(
            (id as usize) < pool.capacity() && pool.refs(id) == 1,
            "GLM append requires private non-aliased COW page {id}"
        );
    }
    Ok(())
}

/// Independent drafter ring-slot pool decoupled from scheduler state slots
/// (`0..max_sequences`), matching legacy `free_slots.pop()` and GLM Flash's ring pool
/// so an explicit `--draft-context-slots < max_sequences` never starves a request
/// assigned a high state slot when rings are idle.
pub(super) struct DraftSlotPool {
    free: Vec<usize>,
    by_state_slot: Vec<Option<usize>>,
    quarantined: Vec<usize>,
}

impl DraftSlotPool {
    pub(super) fn new(drafter_slots: Option<usize>, max_sequences: usize) -> Self {
        let free = drafter_slots.map_or_else(Vec::new, |slots| (0..slots).rev().collect());
        Self { free, by_state_slot: vec![None; max_sequences], quarantined: Vec::new() }
    }

    /// Acquires any idle drafter ring slot for `state_slot` (`None` when no drafter is
    /// loaded or every ring is currently occupied). If `state_slot` still holds a ring
    /// from an earlier placement whose draft context was never discarded, quarantines
    /// that stale ring permanently instead of returning it to `free` so un-discarded
    /// GPU draft context can never leak into a new request.
    pub(super) fn acquire(&mut self, state_slot: usize) -> Option<usize> {
        let entry = self.by_state_slot.get_mut(state_slot)?;
        if let Some(stale) = entry.take() {
            // The previous owner's device draft context was never discarded; do not reissue it.
            if !self.quarantined.contains(&stale) {
                self.quarantined.push(stale);
            }
            tracing::warn!(
                state_slot,
                ring = stale,
                quarantined = self.quarantined.len(),
                "quarantining stale GLM drafter ring still bound on acquire"
            );
        }
        let ring = self.free.pop();
        *entry = ring;
        ring
    }

    /// Returns `ring` to the free pool if it is still owned by `state_slot`.
    /// Idempotent across repeated cancel/discard calls.
    pub(super) fn release(&mut self, state_slot: usize, ring: usize) -> bool {
        let Some(entry) = self.by_state_slot.get_mut(state_slot) else {
            return false;
        };
        if *entry != Some(ring) {
            return false;
        }
        *entry = None;
        if self.quarantined.contains(&ring) {
            return false;
        }
        self.free.push(ring);
        true
    }

    /// Permanently detaches `ring` from `state_slot` without returning it to `free`
    /// (used when `discard_context` or rollback drain fails and the GPU ring is quarantined).
    /// Idempotent across repeated discard + rollback quarantine calls.
    pub(super) fn quarantine(&mut self, state_slot: usize, ring: usize) -> bool {
        let Some(entry) = self.by_state_slot.get_mut(state_slot) else {
            return false;
        };
        if *entry != Some(ring) {
            return false;
        }
        *entry = None;
        if !self.quarantined.contains(&ring) {
            self.quarantined.push(ring);
        }
        true
    }

    #[cfg(test)]
    pub(super) fn free_len(&self) -> usize {
        self.free.len()
    }

    #[cfg(test)]
    pub(super) fn quarantined(&self) -> &[usize] {
        &self.quarantined
    }

    #[cfg(test)]
    pub(super) fn bound(&self, state_slot: usize) -> Option<usize> {
        self.by_state_slot.get(state_slot).copied().flatten()
    }
}

/// Runs batched neural drafting for `sequences` via `run_batch`.
///
/// Matches legacy `glm5/serve.rs`: drafts only accelerate decoding, so a recoverable
/// drafter/head error logs `"DFlash2 draft failed"` and leaves that batch's proposals
/// empty instead of terminating the worker. Fatal device / peer-bridge death still fails
/// closed through `require_live`.
fn draft_batches(
    sequences: &mut [DraftSeq<'_, GlmPlacement, DraftState>],
    max_batch: usize,
    timing: &mut DraftTiming,
    mut run_batch: impl FnMut(&[DflashSeq]) -> Result<Vec<crate::shared::speculation::dflash::Draft>>,
    mut require_live: impl FnMut() -> Result<()>,
) -> Result<Vec<Vec<u32>>> {
    ensure!(max_batch > 0, "GLM drafter batch size must be positive");
    let started = std::time::Instant::now();
    let mut wanted = Vec::new();
    for (n, seq) in sequences.iter_mut().enumerate() {
        seq.seq.confidence.clear();
        if seq.depth == 0 {
            continue;
        }
        let Some(slot) = seq.placement.draft_slot else { continue };
        ensure!(seq.seq.ready, "GLM drafts for slot {slot} without a context");
        wanted.push((
            n,
            DflashSeq {
                slot,
                anchor: seq.seq.anchor.context("GLM draft without an anchor token")?,
                position: seq.placement.len,
                valid_from: seq.seq.valid_from,
            },
        ));
    }
    let mut out = vec![Vec::new(); sequences.len()];
    for batch in wanted.chunks(max_batch) {
        let batch_seqs: Vec<DflashSeq> = batch.iter().map(|&(_, s)| s).collect();
        let drafts = match run_batch(&batch_seqs) {
            Ok(drafts) => drafts,
            // Drafts only speed decoding up; verify the next tokens alone on a recoverable error.
            Err(error) => {
                require_live()?;
                tracing::warn!("DFlash2 draft failed: {error:#}");
                continue;
            }
        };
        ensure!(
            drafts.len() == batch.len(),
            "GLM drafter returned {} drafts for {} sequences",
            drafts.len(),
            batch.len()
        );
        for (&(n, _), mut draft) in batch.iter().zip(drafts) {
            let depth = sequences[n].depth;
            draft.tokens.truncate(depth);
            draft.confidence.truncate(depth);
            sequences[n].seq.confidence = draft.confidence;
            out[n] = draft.tokens;
        }
        timing.steps += 1;
    }
    timing.seconds += started.elapsed().as_secs_f64();
    Ok(out)
}

/// Production GLM commit step called by [`GlmBackend::accept`]:
/// 1. Validates `keep <= seq.rows.len()` and sets `placement.len = seq.start + keep`
///    (`keep = 0` reverts provisional verify rows when nothing was kept).
/// 2. On BMS pages, seals completed pages AFTER `placement.len` advances and BEFORE any
///    drafter context update, next step, turn snapshot, or release.
/// 3. Emits drafter `ContextRow` updates and extends `DraftState` strictly for members
///    with `seq.neural_kept()` and an admitted `placement.draft_slot`.
fn accept_verified(
    verified: &mut [Verified<'_, GlmPlacement, DraftState, ()>],
    bms_pages: bool,
    mut seal_committed: impl FnMut(&[(&GlmPlacement, usize)]) -> Result<()>,
    mut update_drafter: impl FnMut(&[ContextRow]) -> Result<()>,
) -> Result<()> {
    for seq in verified.iter_mut() {
        let keep = seq.kept.map_or(0, |(rows, _)| rows);
        ensure!(keep <= seq.rows.len(), "GLM accepted {keep} rows of {}", seq.rows.len());
        seq.placement.len = seq.start + keep;
    }
    // Over BMS pages, seal completed pages on the engine stream after accept and BEFORE
    // the drafter update, next step, turn snapshot, or release.
    if bms_pages {
        let commits: Vec<(&GlmPlacement, usize)> = verified
            .iter()
            .filter(|seq| seq.kept.is_some())
            .map(|seq| (&*seq.placement, seq.start))
            .collect();
        if !commits.is_empty() {
            seal_committed(&commits)?;
        }
    }
    let mut context = Vec::new();
    for seq in verified.iter_mut() {
        if let (Some((keep, next)), Some(slot)) = (seq.neural_kept(), seq.placement.draft_slot) {
            context.extend((0..keep).map(|row| ContextRow {
                tap_row: seq.first_row + row,
                slot,
                position: seq.start + row,
            }));
            seq.seq.extend(seq.start, Some(next));
        }
    }
    if !context.is_empty() {
        update_drafter(&context)?;
    }
    Ok(())
}

/// Maps a scheduler state slot to its BMS open-page staging slot when BMS pages are
/// active (`None` on non-BMS records). Fails closed if the slot exceeds `DECODE_ROWS`.
fn bms_slot_for(bms_pages: bool, state_slot: usize) -> Result<Option<usize>> {
    if !bms_pages {
        return Ok(None);
    }
    ensure!(
        state_slot < DECODE_ROWS,
        "GLM BMS staging slot {state_slot} outside admitted 0..{DECODE_ROWS}"
    );
    Ok(Some(state_slot))
}

/// Computes singleton prefill drafter tap updates for `chunk_len` rows starting at `start`.
fn compute_tap_updates(slot: usize, start: usize, chunk_len: usize) -> Vec<ContextRow> {
    let n = chunk_len.min(TAP_ROWS);
    let first = start + chunk_len - n;
    (0..n).map(|r| ContextRow { tap_row: r, slot, position: first + r }).collect()
}

/// Computes packed prefill drafter tap updates across `segments`, skipping non-neural
/// members and members without an admitted drafter slot.
fn compute_packed_tap_updates(segments: &[prefill_packing::Segment], slots: &[Option<usize>]) -> Vec<ContextRow> {
    let mut updates = Vec::new();
    for (segment, &slot) in segments.iter().zip(slots) {
        let Some(slot) = slot else { continue };
        if segment.tap_rows == 0 { continue; }
        let first = segment.start + segment.rows - segment.tap_rows;
        updates.extend((0..segment.tap_rows).map(|r| ContextRow {
            tap_row: segment.tap_offset + r,
            slot,
            position: first + r,
        }));
    }
    updates
}

/// Synchronizes `DraftState` with a restored prefix frontier.
/// - Window-ring / pooled MLA drafters (`mla_frontier == Some((origin, end))`) verify
///   `end == frontier`, resume warm from `origin`, and mark `ready = end > origin` (so a
///   warm whole-prompt mark drafts immediately on step 1).
/// - Unpaged GQA DFlash2 rings (`mla_frontier == None`) start cold at `frontier`.
fn restore_draft_state(draft: &mut DraftState, frontier: usize, mla_frontier: Option<(usize, usize)>) -> Result<()> {
    match mla_frontier {
        Some((origin, end)) => {
            ensure!(end == frontier, "GLM draft restored frontier {end} differs from target {frontier}");
            draft.valid_from = origin;
            draft.ready = end > origin;
        }
        None => {
            draft.valid_from = frontier;
            draft.ready = false;
        }
    }
    Ok(())
}

/// RAII guard that drains `GlmEngine::profile[0..2]` deltas into `GlmBackend::profile[0..2]`
/// even when a step returns an error partway through.
struct ProfileSync<'b, 'e, 't, 'l, 'a>(&'b GlmBackend<'e, 't, 'l, 'a>);

impl Drop for ProfileSync<'_, '_, '_, '_, '_> {
    fn drop(&mut self) {
        self.0.sync_profile();
    }
}

pub struct GlmBackend<'e, 't, 'l, 'a> {
    engine: &'e GlmEngine<'a>,
    opened: &'e super::Opened,
    transport: RefCell<Option<&'t mut SparkLink<'l>>>,
    runtime: &'t tokio::runtime::Runtime,
    max_sequences: usize,
    is_mistral: bool,
    expander: Option<MistralSpanExpander>,
    profile: RefCell<[f64; 2]>,
    request_media: RefCell<Vec<Option<RequestMedia>>>,
    request_ids: RefCell<Vec<u64>>,
    draft_slots: Rc<RefCell<DraftSlotPool>>,
    next_request_id: Cell<u64>,
    prefix_census_receipts: RefCell<Vec<Receipt>>,
    selector_census_receipts: RefCell<Vec<Receipt>>,
}

impl<'e, 't, 'l, 'a> GlmBackend<'e, 't, 'l, 'a> {
    pub fn new(
        engine: &'e GlmEngine<'a>,
        opened: &'e super::Opened,
        transport: Option<&'t mut SparkLink<'l>>,
        runtime: &'t tokio::runtime::Runtime,
        max_sequences: usize,
        is_mistral: bool,
        expander: Option<MistralSpanExpander>,
    ) -> Result<Self> {
        ensure!(
            max_sequences > 0 && max_sequences <= engine.verify_rows,
            "GLM max_sequences {max_sequences} outside admitted 1..={}",
            engine.verify_rows
        );
        ensure!(
            !engine.bms_pages() || max_sequences <= DECODE_ROWS,
            "GLM BMS pages serve at most {DECODE_ROWS} sequences at once, not {max_sequences}"
        );
        Ok(Self {
            engine,
            opened,
            transport: RefCell::new(transport),
            runtime,
            max_sequences,
            is_mistral,
            expander,
            profile: RefCell::new([0.0; 2]),
            request_media: RefCell::new((0..max_sequences).map(|_| None).collect()),
            request_ids: RefCell::new(vec![0; max_sequences]),
            draft_slots: Rc::new(RefCell::new(DraftSlotPool::new(
                engine.drafter.as_ref().map(|d| d.slots),
                max_sequences,
            ))),
            next_request_id: Cell::new(0),
            prefix_census_receipts: RefCell::new(Vec::new()),
            selector_census_receipts: RefCell::new(Vec::new()),
        })
    }

    /// Assembles the startup allocation census from receipts captured in `prefix_cache`
    /// and `selector_ready`, plus all live engine and transport owners.
    pub fn allocation_census(&self) -> Result<crate::shared::memory::receipts::Census> {
        self.engine.allocation_census_from_receipts(
            self.prefix_census_receipts.borrow().clone(),
            self.selector_census_receipts.borrow().clone(),
            self.transport.borrow().as_deref(),
        )
    }

    fn sync_profile(&self) {
        let mut engine = self.engine.profile.borrow_mut();
        let mut backend = self.profile.borrow_mut();
        backend[0] += engine[0];
        backend[1] += engine[1];
        engine[0] = 0.0;
        engine[1] = 0.0;
    }

    fn check_append(&self, placement: &GlmPlacement, tokens: &[u32], pool: &RefPagePool) -> Result<()> {
        let slot = usize::try_from(placement.state_slot).context("GLM negative state slot")?;
        ensure!(
            slot < self.max_sequences
                && !tokens.is_empty()
                && tokens.iter().all(|&token| (token as usize) < self.engine.cfg.vocab_size),
            "GLM append token or state slot out of range"
        );
        check_writable(placement, tokens.len(), self.engine.max_context, pool)
    }

    fn media_for(&self, placement: &GlmPlacement) -> Result<Ref<'_, RequestMedia>> {
        let slot = usize::try_from(placement.state_slot).context("GLM negative state slot")?;
        Ref::filter_map(self.request_media.borrow(), |store| store.get(slot).and_then(Option::as_ref))
            .map_err(|_| anyhow::anyhow!("GLM request media not bound for state slot {slot}"))
    }

    fn request_id(&self, placement: &GlmPlacement) -> u64 {
        usize::try_from(placement.state_slot)
            .ok()
            .and_then(|slot| self.request_ids.borrow().get(slot).copied())
            .unwrap_or(0)
    }
}

impl<'e, 't, 'l, 'a> scheduler::Backend<'a> for GlmBackend<'e, 't, 'l, 'a> {
    type Placement = GlmPlacement;
    type Draft = DraftState;
    type History = ();
    type Coordinates = ();
    type Encoder = ml4_media::Encoder;
    type Meta = ();
    type Prefix = GlmPrefix<'e, 'a>;

    fn geometry(&self) -> scheduler::Geometry {
        scheduler::Geometry {
            family: "glm5",
            vocab_size: self.engine.cfg.vocab_size,
            max_context: self.engine.max_context,
            slots: self.max_sequences,
            prefill_rows: self.engine.prefill_capacity(),
            decode_rows: self.engine.verify_rows,
        }
    }

    fn message_starts(&self) -> &[&str] {
        &GLM_MESSAGE_STARTS
    }

    fn user_header(&self) -> Option<(&str, &str)> {
        // Mistral Large 4 runs on this engine with its own chat template; only GLM 5.3 uses GLM_USER.
        (!self.is_mistral).then_some(crate::shared::prefix::GLM_USER)
    }

    fn shared_start_by_default(&self) -> bool { true }

    fn system_fingerprint(&self) -> Option<String> {
        Some(self.opened.view.fingerprint().to_owned())
    }

    fn media_failure(&self, error: MediaError) -> NativeFailure {
        ml4_media::failure(error)
    }

    fn supports_verify_timing(&self) -> bool {
        true
    }

    fn run_verify_timing(
        &self,
        family: &GlmPrefix<'e, 'a>,
        cache: &mut PrefixCache<HostCopyEngine<'a>, ()>,
        selector: &mut TokenSelector<'a>,
        _free_slots: &mut Vec<i32>,
        tokens: &[u32],
        timing: &cuteafd_api::openai::probe::verify_timing::VerifyTiming,
    ) -> Result<cuteafd_api::openai::probe::verify_timing::VerifyTimingRecord> {
        let mut placements: Vec<GlmPlacement> = Vec::new();
        let result = (|| -> Result<cuteafd_api::openai::probe::verify_timing::VerifyTimingRecord> {
            let capacity = timing.context + timing.max_rows() + 1;
            ensure!(capacity < self.engine.max_context, "verify timing rows exceed the context");
            let mut transport = self.transport.borrow_mut();
            ensure!(
                transport.is_some() || self.engine.skip_routed() || self.engine.has_local(),
                "verify timing needs the routed experts"
            );
            for _ in 0..timing.sequences() {
                let need = cache.pool().need_for(0..cache.pool().pages_for(capacity));
                ensure!(
                    cache.pool().fits(need),
                    "verify timing scratch pages do not fit the free pool without eviction"
                );
                // Over BMS pages each scratch sequence stages its rows in a slot of its own
                // (returned with its pages below).
                let bms_slot = self.engine.take_bms_slot()?;
                let admitted = match cache.admit_cold(family, capacity, capacity, |pages| GlmPlacement {
                    pages,
                    len: 0,
                    state_slot: bms_slot.map_or(0, |s| s as i32),
                    draft_slot: None,
                    bms_slot,
                    media_spans: Vec::new(),
                }) {
                    Ok(admitted) => admitted,
                    Err(error) => {
                        self.engine.give_bms_slot(bms_slot);
                        anyhow::bail!("{error:#}");
                    }
                };
                placements.push(admitted.placement);
            }
            let mut target = TimingTarget {
                engine: self.engine,
                transport: transport.as_deref_mut(),
                runtime: self.runtime,
                selector,
                logits: None,
            };
            probe::verify_timing::run(&mut target, Some(&self.opened.library), "glm5", timing, tokens, &mut placements)
        })();
        // Drained before release: the scratch pages' last readers are complete.
        let drained = self.engine.synchronize();
        if drained.is_ok() {
            for placement in &placements {
                if let Err(error) = cache.release(family, &placement.pages) {
                    tracing::error!(%error, "releasing a GLM verify-timing sequence's pages");
                }
                family.release_bms_slot(placement.bms_slot);
            }
        } else {
            tracing::error!("GLM verify-timing synchronize failed; scratch pages and BMS slots quarantined");
        }
        result.and_then(|record| drained.map(|()| record))
    }

    fn library(&self) -> &'a NativeLibrary {
        self.engine.library
    }

    fn profile(&self) -> &RefCell<[f64; 2]> {
        &self.profile
    }

    fn selector_ready(&self, selector: &mut TokenSelector<'a>) -> Result<()> {
        if crate::shared::inventory::startup_probe_enabled() {
            let receipts = self.engine.collect_selector_census_receipts(selector)?;
            *self.selector_census_receipts.borrow_mut() = receipts;
        }
        Ok(())
    }

    fn prefix_cache(&self, args: &PrefixArgs, _lanes: usize) -> Result<(Self::Prefix, PrefixCache<HostCopyEngine<'a>>)> {
        let entries = args.prefix_cache_entries;
        let family = GlmPrefix::new(self.engine, args.prefix_partial == Toggle::On, self.engine.prefix_mark_slots)?
            .with_draft_slots(Rc::clone(&self.draft_slots));
        // The host tier routes every page/mark through registered `Regions` on its owning GPU
        // (1 or 2 GPUs). A heads split keeps replicated pages on both GPUs and stays device-resident.
        let host = if self.engine.ranks() > 1 && !self.engine.context_kv() && !self.engine.layers_kv() {
            if args.host_cache_bytes.enabled() && args.prefix_cache_entries > 0 {
                tracing::warn!("GLM heads split: the prefix cache's host tier is off (device-resident snapshots only)");
            }
            None
        } else {
            // SAFETY of the registration: `self.engine` (and its pools) outlives the cache,
            // which `scheduler::schedule` drops via `SchedulerGpuOwners` before returning.
            self.engine
                .admitted_host_config
                .clone()
                .map(|config| HostCopyEngine::registered(self.engine.library, &family.buffers()).map(|copy| (config, copy)))
                .transpose()?
        };
        let host_bytes = host.as_ref().map_or(0, |(config, _)| config.bytes);
        let layout = family.layout();
        // Arena slots only when snapshots carry a mark (the count admission charged).
        let mark_slots = if layout.mark_bytes > 0 { self.engine.prefix_mark_slots } else { 0 };
        let config = PrefixConfig { entries, mark_slots, keep_logits: true, min_tokens: args.prefix_cache_min_tokens };
        let cache = PrefixCache::new(layout, config, host)?;
        tracing::info!(
            entries,
            page_bytes = layout.page_bytes,
            pages = layout.pages,
            host_bytes,
            rule = ?layout.reuse(),
            points = ?args.points(),
            "GLM prefix cache"
        );
        cuteafd_bench::context::set_kv(
            (layout.pages * layout.page_rows) as u64,
            self.engine.max_pool_tokens_no_onboard,
            layout.pages as u64,
            &family.record_format().to_string(),
            host_bytes,
        );
        if crate::shared::inventory::startup_probe_enabled() {
            let receipts = self.engine.collect_prefix_census_receipts(&family, &cache)?;
            *self.prefix_census_receipts.borrow_mut() = receipts;
        }
        Ok((family, cache))
    }

    fn prepare(&self, job: NativeRequest, tokens: Vec<u32>) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
        let (prompt, media, jobs) = ml4_media::prepare(
            job,
            tokens,
            self.expander.as_ref(),
            self.engine.cfg.vocab_size,
            self.engine.cfg.hidden,
            self.engine.max_context,
        )?;
        Ok((Prompt { job: prompt.job, tokens: prompt.tokens, keys: prompt.keys }, media, jobs))
    }

    fn probe_features(&self, prompt: &Prompt, media: &mut RequestMedia, cache: &mut EmbeddingCache, snapshot: &Path) -> Result<()> {
        ml4_media::probe_features_job(&prompt.job, media, cache, snapshot, self.expander.as_ref())
    }

    fn coordinates(&self, tokens: &[u32], _job: &NativeRequest, media: &RequestMedia) -> Result<()> {
        ensure!(
            media.prompt_len() == tokens.len(),
            "GLM media prompt length {} differs from {} tokens",
            media.prompt_len(),
            tokens.len()
        );
        Ok(())
    }

    fn placement(&self, units: Vec<u32>, slot: i32) -> GlmPlacement {
        let index = usize::try_from(slot).expect("scheduler state slot must be non-negative");
        let draft_slot = self.draft_slots.borrow_mut().acquire(index);
        let bms_slot = bms_slot_for(self.engine.bms_pages(), index).expect("admitted BMS staging slot");
        GlmPlacement { pages: units, len: 0, state_slot: slot, draft_slot, bms_slot, media_spans: Vec::new() }
    }

    fn bind_request(&self, placement: &mut GlmPlacement, _: (), media: RequestMedia, tokens: &[u32], resume: usize) -> Result<()> {
        ensure!(
            resume <= tokens.len() && placement.len == resume,
            "GLM restored request frontier {resume} differs from placement {}",
            placement.len
        );
        let slot = usize::try_from(placement.state_slot).context("GLM negative state slot")?;
        ensure!(slot < self.max_sequences, "GLM state slot {slot} outside 0..{}", self.max_sequences);
        if let Some(bms_slot) = placement.bms_slot {
            ensure!(bms_slot < DECODE_ROWS, "GLM BMS staging slot {bms_slot} outside 0..{DECODE_ROWS}");
        }
        placement.media_spans = media.spans().to_vec();
        self.request_media.borrow_mut()[slot] = Some(media);
        let id = self.next_request_id.get() + 1;
        self.next_request_id.set(id);
        self.request_ids.borrow_mut()[slot] = id;
        Ok(())
    }

    fn history(&self, _placement: &GlmPlacement) {}

    fn restore_draft(&self, placement: &GlmPlacement, frontier: usize, _tokens: &[u32], draft: &mut DraftState) -> Result<()> {
        let mla_frontier = match (self.engine.drafter.as_ref(), placement.draft_slot) {
            (Some(drafter), Some(slot)) if drafter.mla_windows_only() || drafter.mla_draft_page_bytes() > 0 => {
                Some(drafter.mla_frontier(slot)?)
            }
            _ => None,
        };
        restore_draft_state(draft, frontier, mla_frontier)
    }

    fn require_live(&self) -> Result<()> {
        self.engine.require_live()
    }

    fn prefill_device(&self, placement: &mut GlmPlacement, tokens: &[u32], logit_rows: usize, pool: &RefPagePool) -> Result<Option<DeviceLogits>> {
        ensure!(logit_rows <= 1, "GLM prefill_device retains at most one head row; scoring streams tiles");
        if tokens.is_empty() {
            return Ok(None);
        }
        self.check_append(placement, tokens, pool)?;
        cuteafd_transport::route_log::step(|| vec![(self.request_id(placement), tokens.len() as u32)]);
        let media = self.media_for(placement)?;
        let _sync = ProfileSync(self);
        let mut transport = self.transport.borrow_mut();
        let experts = transport.as_deref_mut().map(|link| (link, self.runtime));
        self.engine.prefill_media_device(placement, tokens, experts, logit_rows, Some(&media))
    }

    fn streamed_prefill_scoring(&self) -> bool { true }

    fn prefill_scoring(
        &self,
        placement: &mut GlmPlacement,
        tokens: &[u32],
        logit_rows: usize,
        position: usize,
        probe: &probe::ProbeRef,
        pool: &RefPagePool,
    ) -> Result<Option<probe::ScoreLogits>> {
        if logit_rows <= 1 {
            return Ok(self.prefill_device(placement, tokens, logit_rows, pool)?.map(probe::ScoreLogits::Device));
        }
        let from = tokens.len().checked_sub(logit_rows).context("GLM scored suffix exceeds submitted tokens")?;
        if from > 0 {
            self.prefill_device(placement, &tokens[..from], 0, pool)?;
        }
        let scored = &tokens[from..];
        self.check_append(placement, scored, pool)?;
        cuteafd_transport::route_log::step(|| vec![(self.request_id(placement), scored.len() as u32)]);
        let media = self.media_for(placement)?;
        let _sync = ProfileSync(self);
        let mut transport = self.transport.borrow_mut();
        let experts = transport.as_deref_mut().map(|link| (link, self.runtime));
        self.engine.prefill_streamed_scoring(placement, scored, experts, &media, probe::ScoringRows { consumer: probe, position })
    }

    /// BMS pages never pack: each BMS request prefills alone through `prefill_bms`.
    /// Each packed segment uploads its own `local_tables.page_table` in stream order into
    /// `w.page_table` (`attention_unit`), so there is no combined cross-segment page-table
    /// budget (`packed_table_budget` / `packed_table_entries` remain `None` / `[0; 2]`).
    fn packed_limits(&self) -> Option<Limits> {
        (!self.engine.bms_pages()).then(|| self.engine.packed_limits())
    }

    fn prefill_packed(
        &self,
        sequences: &mut [PrefillSeq<'_, GlmPlacement, DraftState>],
        pool: &RefPagePool,
        on_logits: &mut dyn FnMut(usize, DeviceLogits) -> MemberOutcome,
    ) -> Result<Vec<Result<()>>> {
        ensure!(!sequences.is_empty(), "GLM packed submission is empty");
        ensure!(!self.engine.bms_pages(), "GLM BMS pages never pack prefill");
        let mut seen_slots = BTreeSet::new();
        for seq in sequences.iter() {
            ensure!(seq.placement.len == seq.start, "GLM packed member frontier differs from start");
            ensure!(seq.placement.media_spans.is_empty(), "GLM packed prefill does not accept media prompts");
            ensure!(seen_slots.insert(seq.placement.state_slot), "GLM packed members alias state slot {}", seq.placement.state_slot);
            self.check_append(seq.placement, seq.tokens, pool)?;
        }
        cuteafd_transport::route_log::step(|| {
            sequences.iter().map(|s| (self.request_id(s.placement), s.tokens.len() as u32)).collect()
        });
        let needs_head: Vec<bool> = sequences.iter().map(|seq| seq.next.is_none()).collect();
        let (segments, outcomes) = {
            let _sync = ProfileSync(self);
            let mut raw: Vec<(&mut GlmPlacement, &[u32])> = sequences.iter_mut().map(|seq| (&mut *seq.placement, seq.tokens)).collect();
            self.engine.prefill_packed_selected(&mut raw, &mut |i| needs_head[i], on_logits)?
        };
        if let Some(drafter) = &self.engine.drafter {
            let slots: Vec<Option<usize>> = sequences.iter().map(|s| s.neural.then_some(s.placement.draft_slot).flatten()).collect();
            let updates = compute_packed_tap_updates(&segments, &slots);
            if !updates.is_empty() {
                drafter.update(&updates)?;
            }
            for (seq, segment) in sequences.iter_mut().zip(&segments) {
                if seq.neural && segment.tap_rows > 0 && seq.placement.draft_slot.is_some() {
                    seq.draft.extend(segment.start, seq.next);
                }
            }
        }
        Ok(outcomes)
    }

    fn verify_device(&self, sequences: &mut [(&mut GlmPlacement, &[u32])], _speculative: bool, pool: &RefPagePool) -> Result<Option<DeviceLogits>> {
        ensure!(!sequences.is_empty(), "GLM decode step is empty");
        let mut seen_slots = BTreeSet::new();
        for (placement, tokens) in sequences.iter() {
            self.check_append(placement, tokens, pool)?;
            ensure!(seen_slots.insert(placement.state_slot), "GLM decode aliases state slot {}", placement.state_slot);
        }
        cuteafd_transport::route_log::step(|| {
            sequences.iter().map(|(p, t)| (self.request_id(p), t.len() as u32)).collect()
        });
        let tokens: Vec<u32> = sequences.iter().flat_map(|(_, t)| t.iter().copied()).collect();
        let mut rows: Vec<(&mut GlmPlacement, usize)> = sequences.iter_mut().map(|(p, t)| (&mut **p, t.len())).collect();
        let _sync = ProfileSync(self);
        let mut transport = self.transport.borrow_mut();
        let experts = transport.as_deref_mut().map(|link| (link, self.runtime));
        self.engine.verify_device(&mut rows, &tokens, experts)
    }

    fn score_device(&self, sequences: &mut [(&mut GlmPlacement, &[u32])], pool: &RefPagePool) -> Result<Option<DeviceLogits>> {
        ensure!(!sequences.is_empty(), "GLM scoring step is empty");
        let mut seen_slots = BTreeSet::new();
        let mut starts = Vec::with_capacity(sequences.len());
        for (placement, tokens) in sequences.iter() {
            self.check_append(placement, tokens, pool)?;
            ensure!(seen_slots.insert(placement.state_slot), "GLM scoring aliases state slot {}", placement.state_slot);
            starts.push(placement.len);
        }
        let _sync = ProfileSync(self);
        let mut transport = self.transport.borrow_mut();
        let experts = transport.as_deref_mut().map(|link| (link, self.runtime));
        let logits = self.engine.without_graphs(|| {
            if sequences.len() == 1 {
                let (placement, tokens) = &mut sequences[0];
                let media = self.media_for(placement)?;
                self.engine.verify_scoring_media(placement, tokens, experts, &media)
            } else {
                ensure!(
                    sequences.iter().all(|(p, _)| p.media_spans.is_empty()),
                    "GLM multi-sequence scoring does not accept media prompts"
                );
                let tokens: Vec<u32> = sequences.iter().flat_map(|(_, t)| t.iter().copied()).collect();
                let mut rows: Vec<(&mut GlmPlacement, usize)> = sequences.iter_mut().map(|(p, t)| (&mut **p, t.len())).collect();
                self.engine.verify_device(&mut rows, &tokens, experts)
            }
        })?;
        if self.engine.bms_pages() {
            let commits: Vec<(&GlmPlacement, usize)> = sequences.iter().zip(&starts).map(|((p, _), &start)| (&**p, start)).collect();
            self.engine.seal_committed(&commits)?;
        }
        Ok(logits)
    }

    fn verify_bucket_rows(&self, rows: usize, _speculative: bool) -> usize {
        self.engine.verify_explore_bucket(rows, 1, 1)
    }

    fn verify_explore_bucket(&self, rows: usize) -> Option<usize> {
        self.engine.decode_buckets_active().then(|| self.engine.verify_explore_bucket(rows, 1, 1))
    }

    fn verify_attention_trace(&self, contexts: &[Vec<usize>], rows: usize) -> crate::shared::speculation_trace::Deferred {
        let contexts = contexts.to_vec();
        let kind = if self.engine.cfg.variant.ml4().is_some() { "ml4_sparse_mla" } else { "glm5_sparse_mla" };
        let split = if self.engine.context_kv() {
            "context"
        } else if self.engine.layers_kv() {
            "layers"
        } else if self.engine.ranks() > 1 {
            "heads"
        } else {
            "whole"
        };
        crate::shared::speculation_trace::Deferred::new(move || {
            serde_json::json!({"kind": kind, "split": split, "rows": rows, "contexts": contexts})
        })
    }

    fn prefill_draft(&self, placement: &GlmPlacement, start: usize, chunk: &[u32], next: Option<u32>, draft: &mut DraftState) -> Result<()> {
        let Some((drafter, slot)) = self.engine.drafter.as_ref().zip(placement.draft_slot) else {
            return Ok(());
        };
        ensure!(!chunk.is_empty() && placement.len == start + chunk.len(), "GLM draft prefill frontier differs from target");
        let updates = compute_tap_updates(slot, start, chunk.len());
        if !updates.is_empty() {
            drafter.update(&updates)?;
        }
        draft.extend(start, next);
        Ok(())
    }

    fn draft(
        &self,
        sequences: &mut [DraftSeq<'_, GlmPlacement, DraftState>],
        timing: &mut DraftTiming,
        _: &mut TokenSelector<'_>,
    ) -> Result<Vec<Vec<u32>>> {
        let Some(drafter) = &self.engine.drafter else {
            return Ok(vec![Vec::new(); sequences.len()]);
        };
        draft_batches(
            sequences,
            drafter.max_batch_sequences(),
            timing,
            |batch_seqs| {
                self.engine
                    .draft_target_head()
                    .and_then(|head| drafter.draft_device(batch_seqs, &self.engine.embedding, head))
            },
            || self.engine.require_live(),
        )
    }

    fn draft_head_kind(&self) -> cuteafd_core::HeadScore {
        self.engine.drafter.as_ref().map_or(cuteafd_core::HeadScore::None, |d| d.score_source())
    }

    fn configure_draft_scores(&self, traced: bool, scored: bool) {
        if let Some(drafter) = &self.engine.drafter {
            drafter.set_selector_readback(traced, scored);
        }
    }

    fn draft_head<'d>(&self, draft: &'d DraftState) -> Option<&'d [f32]> {
        (!draft.confidence.is_empty()).then_some(draft.confidence.as_slice())
    }

    fn accept(&self, verified: &mut [Verified<'_, GlmPlacement, DraftState, ()>], _speculative: bool) -> Result<()> {
        accept_verified(
            verified,
            self.engine.bms_pages(),
            |commits| self.engine.seal_committed(commits),
            |context| {
                self.engine
                    .drafter
                    .as_ref()
                    .context("GLM accept without drafter")?
                    .update(context)
            },
        )
    }

    fn cancel(&self, placement: &GlmPlacement) -> Result<()> {
        let state_slot = usize::try_from(placement.state_slot).ok();
        if let Some(slot) = state_slot {
            if let Some(entry) = self.request_media.borrow_mut().get_mut(slot) {
                *entry = None;
            }
            if let Some(id) = self.request_ids.borrow_mut().get_mut(slot) {
                *id = 0;
            }
        }
        if let Some(ring) = placement.draft_slot {
            if let Some(drafter) = self
                .engine
                .drafter
                .as_ref()
                .filter(|d| d.mla_windows_only() || d.mla_draft_page_bytes() > 0)
            {
                if let Err(error) = drafter.discard_context(ring) {
                    drafter.quarantine_mla_pages(ring);
                    if let Some(slot) = state_slot {
                        self.draft_slots.borrow_mut().quarantine(slot, ring);
                    }
                    return Err(error);
                }
            }
            if let Some(slot) = state_slot {
                self.draft_slots.borrow_mut().release(slot, ring);
            }
        }
        Ok(())
    }

    fn bms_pages(&self) -> bool {
        self.engine.bms_pages()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::qwen::scheduler::{DraftState as _, Placement as _};

    #[test]
    fn placement_trait_exposes_pages_length_slot_and_media_spans() {
        let span = cuteafd_core::MediaSpan { key: cuteafd_core::MediaKey::Image(cuteafd_core::ImageKey([9; 32])), start: 4, len: 12 };
        let mut p = GlmPlacement {
            pages: vec![3, 7, 11],
            len: 64,
            state_slot: 5,
            draft_slot: Some(5),
            bms_slot: Some(5),
            media_spans: vec![span.clone()],
        };
        assert_eq!(p.len(), 64);
        assert_eq!(p.units(), &[3, 7, 11]);
        assert_eq!(scheduler::Placement::slot(&p), 5);
        assert_eq!(p.slot(64).unwrap(), 7 * PAGE_ROWS as i64);
        assert_eq!(p.spans(), &[span]);
        p.set_len(96);
        assert_eq!((p.len, p.len()), (96, 96));
    }

    #[test]
    fn check_writable_rejects_shared_cow_pages_and_accepts_private_appends() -> Result<()> {
        let mut pool = RefPagePool::new(8, PAGE_ROWS);
        let shared = pool.alloc(2).unwrap();
        let forked = pool.fork(&shared, 64, 2).unwrap();
        // Page 0 is shared (`refs == 2`), page 1 is private (`refs == 1`).
        assert_eq!(pool.refs(forked.pages[0]), 2);
        assert_eq!(pool.refs(forked.pages[1]), 1);
        let at_boundary = GlmPlacement {
            pages: forked.pages.clone(),
            len: 64,
            state_slot: 0,
            draft_slot: None,
            bms_slot: None,
            media_spans: Vec::new(),
        };
        check_writable(&at_boundary, 16, 128, &pool)?;
        assert!(check_writable(&at_boundary, 0, 128, &pool).is_err(), "zero rows refused");
        assert!(check_writable(&at_boundary, 65, 128, &pool).is_err(), "past max_context refused");
        let into_shared = GlmPlacement { len: 32, ..at_boundary.clone() };
        assert!(check_writable(&into_shared, 16, 128, &pool).is_err(), "writing shared COW page refused");
        let past_pages = GlmPlacement { pages: vec![forked.pages[1]], len: 60, ..at_boundary };
        assert!(check_writable(&past_pages, 8, 128, &pool).is_err(), "past reserved pages refused");
        Ok(())
    }

    #[test]
    fn slot_mapping_handles_bms_bounds_and_independent_draft_ring_pool() -> Result<()> {
        assert_eq!(bms_slot_for(false, 0)?, None);
        assert_eq!(bms_slot_for(false, DECODE_ROWS + 10)?, None);
        assert_eq!(bms_slot_for(true, 0)?, Some(0));
        assert_eq!(bms_slot_for(true, DECODE_ROWS - 1)?, Some(DECODE_ROWS - 1));
        assert!(bms_slot_for(true, DECODE_ROWS).is_err(), "BMS slot past DECODE_ROWS fails closed");

        // No drafter loaded -> never issues a ring slot.
        let mut no_drafter = DraftSlotPool::new(None, 8);
        assert_eq!(no_drafter.acquire(0), None);
        assert_eq!(no_drafter.acquire(7), None);

        // Explicit `--draft-context-slots < max_sequences` (2 rings, 8 scheduler state slots):
        // a lone request assigned a high state slot (`state_slot >= draft_context_slots`) must
        // still acquire an idle ring slot!
        let mut pool = DraftSlotPool::new(Some(2), 8);
        assert_eq!(pool.free_len(), 2);
        let ring_high = pool.acquire(7);
        assert_eq!(ring_high, Some(0), "state_slot=7 >= 2 acquires idle ring 0");
        assert_eq!(pool.free_len(), 1);

        // Second concurrent request on another high state slot takes the remaining idle ring.
        let ring_mid = pool.acquire(5);
        assert_eq!(ring_mid, Some(1));
        assert_eq!(pool.free_len(), 0);

        // Third concurrent request gracefully gets None (ring miss, decodes undrafted).
        assert_eq!(pool.acquire(0), None);
        assert_eq!(pool.free_len(), 0);

        // Releasing state_slot=7 returns ring 0 (and a second release is an idempotent no-op).
        assert!(pool.release(7, 0));
        assert!(!pool.release(7, 0), "double release must not duplicate a ring");
        assert_eq!(pool.free_len(), 1);

        // After a burst, a new lone request on high state_slot=6 acquires the returned ring.
        assert_eq!(pool.acquire(6), Some(0));
        assert_eq!(pool.free_len(), 0);

        // Quarantining a failed discard_context detaches the ring permanently without returning it.
        assert!(pool.quarantine(6, 0));
        assert!(!pool.quarantine(6, 0), "second quarantine must be an idempotent no-op");
        assert!(!pool.release(6, 0), "quarantined ring must never be returned by later release");
        assert_eq!(pool.free_len(), 0);
        assert_eq!(pool.bound(6), None);
        assert_eq!(pool.quarantined(), &[0]);

        // The healthy ring held by state_slot=5 still releases and can serve state_slot=4.
        assert!(pool.release(5, 1));
        assert_eq!(pool.free_len(), 1);
        assert_eq!(pool.acquire(4), Some(1));
        assert!(pool.release(4, 1));
        assert_eq!(pool.free_len(), 1);
        Ok(())
    }

    #[test]
    fn acquire_with_stale_bound_ring_quarantines_without_recycling() {
        // Two rings, 8 scheduler state slots.
        let mut pool = DraftSlotPool::new(Some(2), 8);
        assert_eq!(pool.acquire(6), Some(0));
        assert_eq!(pool.free_len(), 1);
        assert_eq!(pool.bound(6), Some(0));

        // Re-acquiring state_slot=6 while ring 0 is still bound (e.g. earlier placement was
        // abandoned without a successful discard_context) must quarantine ring 0 instead of
        // pushing it to `free`, and issue the remaining healthy ring 1.
        assert_eq!(pool.acquire(6), Some(1));
        assert_eq!(pool.quarantined(), &[0]);
        assert_eq!(pool.free_len(), 0);
        assert_eq!(pool.bound(6), Some(1));
        assert!(!pool.release(6, 0), "quarantined stale ring 0 must never be returned to free");

        // Re-acquiring state_slot=6 again when `free` is empty must quarantine ring 1 and
        // return `None` rather than reissuing either stale ring.
        assert_eq!(pool.acquire(6), None);
        assert_eq!(pool.quarantined(), &[0, 1]);
        assert_eq!(pool.free_len(), 0);
        assert_eq!(pool.bound(6), None);

        // Neither quarantined ring can be issued to another state slot or released back to `free`.
        assert_eq!(pool.acquire(0), None);
        assert!(!pool.release(6, 1));
        assert_eq!(pool.free_len(), 0);
        assert_eq!(pool.quarantined(), &[0, 1]);
    }

    #[test]
    fn draft_batches_recovers_with_warning_on_drafter_error_and_fails_closed_on_dead_device() -> Result<()> {
        use crate::shared::speculation::dflash::Draft;
        use std::sync::{Arc, Mutex};

        struct CaptureWarnings(Arc<Mutex<Vec<String>>>);
        impl tracing::Subscriber for CaptureWarnings {
            fn enabled(&self, meta: &tracing::Metadata<'_>) -> bool {
                *meta.level() <= tracing::Level::WARN
            }
            fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }
            fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
            fn event(&self, event: &tracing::Event<'_>) {
                struct Msg(String);
                impl tracing::field::Visit for Msg {
                    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                        if field.name() == "message" {
                            self.0 = format!("{value:?}");
                        }
                    }
                    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                        if field.name() == "message" {
                            self.0 = value.to_owned();
                        }
                    }
                }
                let mut msg = Msg(String::new());
                event.record(&mut msg);
                self.0.lock().unwrap().push(msg.0);
            }
            fn enter(&self, _: &tracing::span::Id) {}
            fn exit(&self, _: &tracing::span::Id) {}
        }

        let make_placement = |state_slot: i32, draft_slot: Option<usize>| GlmPlacement {
            pages: vec![state_slot as u32],
            len: 16,
            state_slot,
            draft_slot,
            bms_slot: None,
            media_spans: Vec::new(),
        };
        let make_draft = |anchor: u32| DraftState {
            anchor: Some(anchor),
            ready: true,
            valid_from: 0,
            confidence: vec![0.9],
        };

        // Case 1: batch 0 fails with a recoverable error while device is live, batch 1 succeeds,
        // and slot 2 has no ring slot (ring miss).
        let p0 = make_placement(0, Some(0));
        let p1 = make_placement(1, Some(1));
        let p2 = make_placement(2, None);
        let (mut d0, mut d1, mut d2) = (make_draft(10), make_draft(20), make_draft(30));
        let mut seqs = vec![
            DraftSeq { placement: &p0, seq: &mut d0, depth: 3 },
            DraftSeq { placement: &p1, seq: &mut d1, depth: 2 },
            DraftSeq { placement: &p2, seq: &mut d2, depth: 3 },
        ];
        let mut timing = DraftTiming::default();
        let warnings = Arc::new(Mutex::new(Vec::new()));
        let mut call = 0usize;
        let out = tracing::subscriber::with_default(CaptureWarnings(Arc::clone(&warnings)), || {
            draft_batches(
                &mut seqs,
                1,
                &mut timing,
                |batch| {
                    call += 1;
                    if call == 1 {
                        anyhow::bail!("transient draft head scratch fault");
                    }
                    assert_eq!(batch.len(), 1);
                    Ok(vec![Draft {
                        tokens: vec![41, 42, 43],
                        features: Vec::new(),
                        confidence: vec![0.8, 0.7, 0.6],
                    }])
                },
                || Ok(()),
            )
        })?;
        assert_eq!(out, vec![Vec::<u32>::new(), vec![41, 42], Vec::<u32>::new()]);
        assert_eq!(timing.steps, 1, "only the succeeded batch counts as a draft step");
        assert!(d0.confidence.is_empty(), "failed batch clears stale confidence");
        assert_eq!(d1.confidence, vec![0.8, 0.7]);
        assert!(d2.confidence.is_empty(), "ring-miss sequence leaves empty proposals");
        let logged = warnings.lock().unwrap();
        assert!(
            logged.iter().any(|m| m.contains("DFlash2 draft failed: transient draft head scratch fault")),
            "expected DFlash2 draft failed warning, saw: {logged:?}"
        );

        // Case 2: drafter error combined with fatal device/peer death propagates Err via require_live.
        let mut d0 = make_draft(10);
        let mut seqs = vec![DraftSeq { placement: &p0, seq: &mut d0, depth: 2 }];
        let mut timing = DraftTiming::default();
        let fatal = draft_batches(
            &mut seqs,
            1,
            &mut timing,
            |_| anyhow::bail!("remote bridge aborted"),
            || anyhow::bail!("peer bridge closed"),
        );
        assert!(
            fatal.is_err_and(|e| e.to_string().contains("peer bridge closed")),
            "fatal require_live must propagate instead of silently continuing"
        );
        Ok(())
    }

    #[test]
    fn accept_verified_advances_len_seals_bms_before_drafter_and_masks_non_neural_and_unkept() -> Result<()> {
        let mut p_neural = GlmPlacement { pages: vec![0, 1], len: 68, state_slot: 0, draft_slot: Some(3), bms_slot: Some(0), media_spans: Vec::new() };
        let mut p_probe = GlmPlacement { pages: vec![2], len: 14, state_slot: 1, draft_slot: Some(1), bms_slot: Some(1), media_spans: Vec::new() };
        let mut p_no_ring = GlmPlacement { pages: vec![3], len: 22, state_slot: 2, draft_slot: None, bms_slot: Some(2), media_spans: Vec::new() };
        let mut p_unkept = GlmPlacement { pages: vec![4], len: 35, state_slot: 3, draft_slot: Some(2), bms_slot: Some(3), media_spans: Vec::new() };
        let (mut d_neural, mut d_probe, mut d_no_ring, mut d_unkept) =
            (DraftState::default(), DraftState::default(), DraftState::default(), DraftState::default());
        d_neural.valid_from = 62;
        d_probe.valid_from = 10;
        d_no_ring.valid_from = 20;
        d_unkept.valid_from = 30;
        let rows_a = [101u32, 102, 103, 104];
        let rows_b = [201u32, 202];
        let rows_c = [301u32, 302];
        let rows_d = [401u32, 402, 403];

        let mut verified = vec![
            Verified { placement: &mut p_neural, seq: &mut d_neural, start: 62, history: (), rows: &rows_a, first_row: 0, kept: Some((3, 900)), finished: false, neural: true },
            Verified { placement: &mut p_probe, seq: &mut d_probe, start: 10, history: (), rows: &rows_b, first_row: 4, kept: Some((2, 901)), finished: false, neural: false },
            Verified { placement: &mut p_no_ring, seq: &mut d_no_ring, start: 20, history: (), rows: &rows_c, first_row: 6, kept: Some((1, 902)), finished: false, neural: true },
            Verified { placement: &mut p_unkept, seq: &mut d_unkept, start: 30, history: (), rows: &rows_d, first_row: 8, kept: None, finished: true, neural: true },
        ];

        let order: RefCell<Vec<&'static str>> = RefCell::new(Vec::new());
        let mut sealed_snapshot: Vec<(i32, usize, usize)> = Vec::new();
        let mut context_rows: Vec<ContextRow> = Vec::new();

        accept_verified(
            &mut verified,
            true,
            |commits| {
                order.borrow_mut().push("bms_seal");
                for &(placement, start) in commits {
                    sealed_snapshot.push((placement.state_slot, start, placement.len));
                }
                Ok(())
            },
            |rows| {
                order.borrow_mut().push("drafter_update");
                context_rows.extend_from_slice(rows);
                Ok(())
            },
        )?;

        assert_eq!(*order.borrow(), vec!["bms_seal", "drafter_update"], "BMS seal must precede drafter update");
        // BMS seal receives ONLY kept members, and sees their post-accept `placement.len`.
        assert_eq!(sealed_snapshot, vec![(0, 62, 65), (1, 10, 12), (2, 20, 21)]);
        // Unkept (poisoned/cancelled) member reverts its provisional verify length back to `start`.
        assert_eq!((p_neural.len, p_probe.len, p_no_ring.len, p_unkept.len), (65, 12, 21, 30));
        // Only the kept neural member with an admitted ring slot emits ContextRows and extends DraftState.
        assert_eq!(context_rows, vec![
            ContextRow { tap_row: 0, slot: 3, position: 62 },
            ContextRow { tap_row: 1, slot: 3, position: 63 },
            ContextRow { tap_row: 2, slot: 3, position: 64 },
        ]);
        assert_eq!((d_neural.ready, d_neural.anchor, d_neural.valid_from), (true, Some(900), 62));
        assert_eq!((d_probe.ready, d_probe.anchor), (false, None));
        assert_eq!((d_no_ring.ready, d_no_ring.anchor), (false, None));
        assert_eq!((d_unkept.ready, d_unkept.anchor), (false, None));

        // Non-BMS mode never invokes seal_committed.
        let mut p = GlmPlacement { pages: vec![0], len: 5, state_slot: 0, draft_slot: None, bms_slot: None, media_spans: Vec::new() };
        let mut d = DraftState::default();
        let mut v = vec![Verified { placement: &mut p, seq: &mut d, start: 5, history: (), rows: &[1], first_row: 0, kept: Some((1, 2)), finished: false, neural: false }];
        accept_verified(&mut v, false, |_| panic!("non-BMS must not call seal_committed"), |_| panic!("no neural rows"))?;
        assert_eq!(p.len, 6);

        // Over-accepted row count fails closed.
        let mut v_bad = vec![Verified { placement: &mut p, seq: &mut d, start: 6, history: (), rows: &[1], first_row: 0, kept: Some((2, 3)), finished: false, neural: false }];
        assert!(accept_verified(&mut v_bad, false, |_| Ok(()), |_| Ok(())).is_err());
        Ok(())
    }

    #[test]
    fn restore_draft_state_preserves_warm_mla_marks_and_cold_dflash2_frontiers() -> Result<()> {
        // Warm whole-prompt mtp_dspark mark (origin=0, end=512): ready immediately for step-1 drafting.
        let mut warm = DraftState::default();
        restore_draft_state(&mut warm, 512, Some((0, 512)))?;
        assert_eq!((warm.valid_from, warm.ready, warm.pending_rows()), (0, true, 0));
        warm.close(42);
        assert_eq!(warm.pending_rows(), 1);
        // Extending after a warm partial hit keeps valid_from = 0.
        let mut partial_warm = DraftState::default();
        restore_draft_state(&mut partial_warm, 256, Some((0, 256)))?;
        partial_warm.extend(256, Some(99));
        assert_eq!((partial_warm.valid_from, partial_warm.ready, partial_warm.pending_rows()), (0, true, 1));
        // Cold mtp_dspark restore (no mark, origin=256, end=256): starts cold at 256.
        let mut cold_mla = DraftState::default();
        restore_draft_state(&mut cold_mla, 256, Some((256, 256)))?;
        assert_eq!((cold_mla.valid_from, cold_mla.ready), (256, false));
        // Mismatched MLA drafter frontier fails closed.
        assert!(restore_draft_state(&mut cold_mla, 256, Some((0, 128))).is_err());
        // DFlash2 unpaged ring restore starts cold at frontier and becomes ready on first extend.
        let mut dflash = DraftState::default();
        restore_draft_state(&mut dflash, 300, None)?;
        dflash.close(7);
        assert_eq!((dflash.valid_from, dflash.ready, dflash.pending_rows()), (300, false, 0));
        dflash.extend(300, Some(8));
        assert_eq!((dflash.valid_from, dflash.ready, dflash.pending_rows()), (300, true, 1));
        Ok(())
    }

    #[test]
    fn tap_updates_cover_singleton_clamping_and_packed_non_neural_skipping() -> Result<()> {
        // Singleton chunk longer than TAP_ROWS taps only the trailing TAP_ROWS positions.
        let long = compute_tap_updates(3, 100, TAP_ROWS + 50);
        assert_eq!(long.len(), TAP_ROWS);
        assert_eq!(long.first().copied(), Some(ContextRow { tap_row: 0, slot: 3, position: 150 }));
        assert_eq!(long.last().copied(), Some(ContextRow { tap_row: TAP_ROWS - 1, slot: 3, position: 150 + TAP_ROWS - 1 }));
        // Packed segments skip None slots while preserving tap offsets for neural members.
        let limits = Limits { rows: 128, chunk_rows: 128, max_context: 1024, taps: Some(TAP_ROWS) };
        let segments = prefill_packing::plan(&[(63, 2), (0, 5), (257, 1)], &limits)?;
        let updates = compute_packed_tap_updates(&segments, &[Some(4), None, Some(2)]);
        assert_eq!(updates, vec![
            ContextRow { tap_row: 0, slot: 4, position: 63 },
            ContextRow { tap_row: 1, slot: 4, position: 64 },
            ContextRow { tap_row: 7, slot: 2, position: 257 },
        ]);
        Ok(())
    }

    #[test]
    fn backend_source_contracts_preserve_bms_seal_order_eager_scoring_and_score_source() {
        let backend = include_str!("backend.rs").split("\n#[cfg(test)]").next().unwrap();
        // `accept_verified` sets `placement.len = seq.start + keep`, seals BMS commits, then updates drafter.
        let helper = backend.split_once("fn accept_verified(").unwrap().1.split_once("fn bms_slot_for(").unwrap().0;
        let len_at = helper.find("seq.placement.len = seq.start + keep").unwrap();
        let seal_at = helper.find("seal_committed(&commits)?").unwrap();
        let draft_at = helper.find("update_drafter(&context)?").unwrap();
        assert!(len_at < seal_at && seal_at < draft_at);
        // `GlmBackend::accept` delegates to `accept_verified` with `seal_committed` and `drafter.update`.
        let accept = backend.split_once("fn accept(").unwrap().1.split_once("fn cancel(").unwrap().0;
        assert!(accept.contains("accept_verified("));
        assert!(accept.contains("self.engine.seal_committed(commits)"));
        assert!(accept.contains(".update(context)"));
        // `GlmBackend::draft` delegates to `draft_batches` with `draft_target_head`, `draft_device`, and `require_live`.
        let draft = backend.split_once("fn draft(").unwrap().1.split_once("fn draft_head_kind(").unwrap().0;
        assert!(draft.contains("draft_batches("));
        assert!(draft.contains(".draft_target_head()"));
        assert!(draft.contains("drafter.draft_device(batch_seqs"));
        assert!(draft.contains("self.engine.require_live()"));
        // `GlmBackend::placement` and `cancel` allocate/release/quarantine independent drafter rings.
        let placement = backend.split_once("fn placement(").unwrap().1.split_once("fn bind_request(").unwrap().0;
        assert!(placement.contains("self.draft_slots.borrow_mut().acquire(index)"));
        let cancel = backend.split_once("fn cancel(").unwrap().1.split_once("fn bms_pages(").unwrap().0;
        assert!(cancel.contains("drafter.quarantine_mla_pages(ring)"));
        assert!(cancel.contains("self.draft_slots.borrow_mut().quarantine(slot, ring)"));
        assert!(cancel.contains("self.draft_slots.borrow_mut().release(slot, ring)"));
        // Teacher-forced `score_device` runs eagerly via `without_graphs` and seals BMS commits.
        let score = backend.split_once("fn score_device(").unwrap().1.split_once("fn verify_bucket_rows(").unwrap().0;
        assert!(score.contains("self.engine.without_graphs("));
        assert!(score.contains("self.engine.verify_scoring_media("));
        assert!(score.contains("self.engine.seal_committed(&commits)?"));
        // Score source delegates directly to the drafter's declared source.
        assert!(backend.contains("d.score_source())"));
        // BMS pages disable packed prefill and expose `bms_pages`.
        assert!(backend.contains("(!self.engine.bms_pages()).then(|| self.engine.packed_limits())"));
        // First-request reconciliation stays owned by the shared scheduler.
        assert!(!backend.contains("reconcile::capture(\"first_request\")"));
        // Finalized #1590 hooks + ML4 client-facing encoder error sanitization are wired.
        assert!(backend.contains("fn system_fingerprint(&self) -> Option<String>"));
        assert!(backend.contains("self.opened.view.fingerprint().to_owned()"));
        assert!(backend.contains("fn supports_verify_timing(&self) -> bool"));
        assert!(backend.contains("fn run_verify_timing("));
        assert!(backend.contains("self.engine.verify_timing_device("));
        assert!(backend.contains("self.engine.synchronize()"));
        assert!(backend.contains("fn media_failure(&self, error: MediaError) -> NativeFailure"));
        assert!(backend.contains("ml4_media::failure(error)"));
        // Encoder::Off implements scheduler::Encoder directly with no GpuTurn attachment.
        let enc = ml4_media::Encoder::Off;
        assert!(!enc.available() && enc.gpu_turn().is_none() && enc.health_handle().is_none());
        // Vision encoder errors are sanitized before reaching the HTTP client (no internal details leaked).
        assert!(matches!(
            ml4_media::failure(MediaError::Encoder("internal socket / CUDA detail".into())),
            NativeFailure::Unavailable(ref msg) if msg == "vision encoder unavailable"
        ));
        assert!(matches!(ml4_media::failure(MediaError::QueueFull), NativeFailure::Unavailable(_)));
        assert!(matches!(ml4_media::failure(MediaError::Features), NativeFailure::BadRequest(_)));
    }

    #[test]
    fn check_writable_supports_parity_context_split_pools() -> Result<()> {
        // ContextSplit uses a parity pool (page `i` on GPU `i & 1`).
        let mut pool = RefPagePool::parity(8, PAGE_ROWS, 0);
        let shared = pool.alloc(3).unwrap();
        let forked = pool.fork(&shared, 128, 3).unwrap();
        assert_eq!((pool.refs(forked.pages[0]), pool.refs(forked.pages[1]), pool.refs(forked.pages[2])), (2, 2, 1));
        let placement = GlmPlacement {
            pages: forked.pages,
            len: 128,
            state_slot: 1,
            draft_slot: Some(1),
            bms_slot: None,
            media_spans: Vec::new(),
        };
        check_writable(&placement, 64, 256, &pool)?;
        let into_parity_shared = GlmPlacement { len: 64, ..placement };
        assert!(check_writable(&into_parity_shared, 1, 256, &pool).is_err());
        Ok(())
    }

    #[test]
    fn prefix_message_starts_and_boundaries_differentiate_glm_and_ml4() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut vocab = serde_json::Map::new();
        for id in 0..10u32 {
            vocab.insert(format!("t{id}"), serde_json::json!(id));
        }
        let added = |id: u32, content: &str| serde_json::json!({
            "id": id, "content": content, "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": false, "special": true
        });
        std::fs::write(
            dir.path().join("tokenizer.json"),
            serde_json::json!({
                "version": "1.0",
                "added_tokens": [
                    added(10, "<|system|>"),
                    added(11, "<|user|>"),
                    added(12, "<|assistant|>"),
                    added(13, "<|observation|>"),
                ],
                "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "t0" }
            })
            .to_string(),
        )?;
        // GLM 5.3 sets `user_header = Some(GLM_USER)` and `shared_start_by_default = true`.
        let glm_starts = crate::shared::prefix::MessageStarts::load(
            dir.path(),
            &GLM_MESSAGE_STARTS,
            Some(crate::shared::prefix::GLM_USER),
            true,
        )?;
        // Mistral Large 4 passes `user_header = None` (its own instruct chat template).
        let ml4_starts = crate::shared::prefix::MessageStarts::load(
            dir.path(),
            &GLM_MESSAGE_STARTS,
            None,
            true,
        )?;
        let mut prompt = vec![10u32, 1, 2, 3];
        prompt.resize(cuteafd_engine::prefix::SHARED_START_MIN_TOKENS, 4);
        prompt.push(11); // <|user|>
        prompt.extend_from_slice(&[5, 6, 7]);
        #[derive(clap::Parser)]
        struct PrefixCli { #[command(flatten)] prefix: PrefixArgs }
        let prefix_args = <PrefixCli as clap::Parser>::try_parse_from(["test"])?.prefix;
        assert_eq!(prefix_args.shared_start(&prompt, &glm_starts), Some(cuteafd_engine::prefix::SHARED_START_MIN_TOKENS));
        assert_eq!(prefix_args.shared_start(&prompt, &ml4_starts), None);
        Ok(())
    }

    #[test]
    fn glm5_shared_scheduler_spec_and_decode_are_bitwise_identical_through_production_helpers() -> Result<()> {
        use crate::shared::{
            draft::length::DraftLength,
            loop_abort::LoopAbortConfig,
            memory::{device::{Allocation, Device, Stream}, Tag},
            prefill_share::DecodeShareArgs,
            speculation::dflash::Draft,
            token_io::SelectPlacement,
        };
        use cuteafd_api::openai::{InferenceChunk, InferenceFinishReason};
        use cuteafd_engine::{
            media::{EmbeddingCache, MediaAdmission, MediaKeys},
            prefix::{BoxError, FamilyLayout, MarkSlot, MarkStore, PageOwners, ReuseRule, TailCopy},
        };
        use cuteafd_ffi::{native_library_lifetime_fixture::Fixture, CuteafdDeviceBuffer};
        use cuteafd_hostcache::copy::DeviceRange;
        use std::sync::Mutex;
        use tokio::sync::mpsc;

        const VOCAB: usize = 256;
        const SLOTS: usize = 4;
        const DRAFT_RING_SLOTS: usize = 2; // < SLOTS to exercise independent ring pool + ring misses
        const DECODE_CAP: usize = 24;
        const EOS: u32 = b'z' as u32;

        // Byte-level tokenizer so every ASCII letter token in `a..=p` maps 1:1 to a decoded byte.
        let dir = tempfile::tempdir()?;
        let mut extra = 256u32;
        let mut vocab = serde_json::Map::new();
        for byte in 0..=255u32 {
            let ch = if (33..=126).contains(&byte) || (161..=172).contains(&byte) || byte >= 174 {
                char::from_u32(byte).unwrap()
            } else {
                let c = char::from_u32(extra).unwrap();
                extra += 1;
                c
            };
            vocab.insert(ch.to_string(), serde_json::json!(byte));
        }
        std::fs::write(
            dir.path().join("tokenizer.json"),
            serde_json::json!({
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": [],
                "normalizer": null,
                "pre_tokenizer": null,
                "post_processor": null,
                "decoder": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false },
                "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "?" }
            })
            .to_string(),
        )?;

        struct TestPrefix {
            draft_slots: Rc<RefCell<DraftSlotPool>>,
        }
        impl PrefixFamily for TestPrefix {
            type Placement = GlmPlacement;
            fn layout(&self) -> FamilyLayout {
                FamilyLayout {
                    open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages,
                    page_rows: PAGE_ROWS,
                    pages: 32,
                    page_bytes: 64,
                    mark_bytes: 0,
                    draft_bytes: 0,
                    rule: ReuseRule::EXACT,
                    mark_store: MarkStore::Arena,
                    page_owners: PageOwners::Uniform,
                    draft_page_bytes: 0,
                }
            }
            fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
                cuteafd_engine::prefix::FamilyKvTierSpec::test_only("glm5_test", PAGE_ROWS, false, false, false)
            }
            fn pages<'p>(&self, placement: &'p GlmPlacement) -> &'p [u32] { &placement.pages }
            fn extend_pages(&self, placement: &mut GlmPlacement, pages: &[u32]) -> Result<(), BoxError> {
                placement.pages.extend_from_slice(pages);
                Ok(())
            }
            fn commit_point(&self, placement: &GlmPlacement) -> usize { placement.len }
            fn capture(&self, _: MarkSlot, _: &GlmPlacement, _: usize) -> Result<(), BoxError> { Ok(()) }
            fn restore(&self, _: Option<MarkSlot>, placement: &mut GlmPlacement, len: usize) -> Result<(), BoxError> {
                placement.len = len;
                Ok(())
            }
            fn discard(&self, placement: &mut GlmPlacement) -> Result<(), BoxError> {
                if let (Ok(slot), Some(ring)) = (usize::try_from(placement.state_slot), placement.draft_slot.take()) {
                    self.draft_slots.borrow_mut().release(slot, ring);
                }
                Ok(())
            }
            fn copy_rows(&self, _: TailCopy) -> Result<(), BoxError> { Ok(()) }
            fn drain(&self) -> Result<(), BoxError> { Ok(()) }
            fn page_segments(&self, _: u32) -> Vec<DeviceRange> { Vec::new() }
            fn mark_segments(&self, _: MarkSlot) -> Vec<DeviceRange> { Vec::new() }
        }

        // Deterministic per-(prompt-tag, position) logits over printable ASCII `a..=p` (`97..=112`)
        // plus targeted `EOS` (`z`) positions to exercise normal stop, `ignore_eos`, `min_tokens`
        // suppression, and `max_tokens` length finish independently of batch/slot layout.
        fn row_logits(tag: usize, pos: usize) -> Vec<f32> {
            let mut logits = vec![-20.0f32; VOCAB];
            let base = b'a' as usize;
            let force_eos = (tag == b'a' as usize && pos == 5)
                || (tag == b'b' as usize && pos == 3)
                || (tag == b'c' as usize && (pos == 2 || pos == 7));
            if force_eos {
                logits[EOS as usize] = 12.0;
                logits[base] = 5.0;
                return logits;
            }
            let top = (tag * 5 + pos * 3) % 16;
            logits[base + top] = 6.0;
            logits[base + ((top + 1) % 16)] = 5.3;
            logits[base + ((top + 2) % 16)] = 4.7;
            for k in 0..16 {
                logits[base + k] = logits[base + k].max(2.0 + ((tag + pos + k) % 5) as f32 * 0.2);
            }
            logits
        }

        struct TestGlmBackend<'a> {
            library: &'a NativeLibrary,
            head: CuteafdDeviceBuffer,
            stream: *mut std::ffi::c_void,
            profile: RefCell<[f64; 2]>,
            draft_slots: Rc<RefCell<DraftSlotPool>>,
            slot_tags: RefCell<[usize; SLOTS]>,
            ring_to_tag: RefCell<[usize; DRAFT_RING_SLOTS]>,
            draft_calls: Cell<usize>,
            injected_fault: Cell<bool>,
            accept_calls: Cell<usize>,
            bms_seals: Cell<usize>,
            context_updates: RefCell<Vec<ContextRow>>,
        }

        impl<'a> TestGlmBackend<'a> {
            fn write_logits(&self, rows: &[Vec<f32>]) -> Result<Option<DeviceLogits>> {
                let bytes: Vec<u8> = rows.iter().flat_map(|r| r.iter().copied()).flat_map(f32::to_le_bytes).collect();
                self.library.copy_h2d(self.head, &bytes)?;
                Ok(Some(DeviceLogits {
                    ptr: self.head.ptr,
                    rows: rows.len(),
                    vocab: VOCAB,
                    stride: VOCAB,
                    stream: self.stream,
                    greedy: None,
                }))
            }
        }

        impl<'a> scheduler::Backend<'a> for TestGlmBackend<'a> {
            type Placement = GlmPlacement;
            type Draft = DraftState;
            type History = ();
            type Coordinates = ();
            type Encoder = ml4_media::Encoder;
            type Meta = ();
            type Prefix = TestPrefix;

            fn geometry(&self) -> scheduler::Geometry {
                scheduler::Geometry {
                    family: "glm5",
                    vocab_size: VOCAB,
                    max_context: 256,
                    slots: SLOTS,
                    prefill_rows: 64,
                    decode_rows: DECODE_CAP,
                }
            }
            fn media_failure(&self, error: MediaError) -> NativeFailure {
                ml4_media::failure(error)
            }
            fn library(&self) -> &'a NativeLibrary { self.library }
            fn profile(&self) -> &RefCell<[f64; 2]> { &self.profile }
            fn prefix_cache(&self, args: &PrefixArgs, _: usize) -> Result<(TestPrefix, PrefixCache<HostCopyEngine<'a>, ()>)> {
                let family = TestPrefix { draft_slots: Rc::clone(&self.draft_slots) };
                let cache = PrefixCache::new(
                    family.layout(),
                    PrefixConfig { entries: args.prefix_cache_entries, mark_slots: 0, keep_logits: true, min_tokens: 1 },
                    None,
                )?;
                Ok((family, cache))
            }
            fn prepare(&self, job: NativeRequest, tokens: Vec<u32>) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
                let keys = MediaKeys::new(&tokens, VOCAB as u32, &[])?;
                let media = RequestMedia::new(Vec::new(), 16, tokens.len())?;
                Ok((Prompt { job, tokens, keys }, media, Vec::new()))
            }
            fn probe_features(&self, _: &Prompt, _: &mut RequestMedia, _: &mut EmbeddingCache, _: &Path) -> Result<()> { Ok(()) }
            fn coordinates(&self, _: &[u32], _: &NativeRequest, _: &RequestMedia) -> Result<()> { Ok(()) }
            fn placement(&self, units: Vec<u32>, slot: i32) -> GlmPlacement {
                let index = usize::try_from(slot).unwrap();
                let draft_slot = self.draft_slots.borrow_mut().acquire(index);
                GlmPlacement { pages: units, len: 0, state_slot: slot, draft_slot, bms_slot: Some(index), media_spans: Vec::new() }
            }
            fn bind_request(&self, placement: &mut GlmPlacement, _: (), _: RequestMedia, tokens: &[u32], _: usize) -> Result<()> {
                let slot = usize::try_from(placement.state_slot)?;
                let tag = tokens.first().copied().unwrap_or(0) as usize;
                self.slot_tags.borrow_mut()[slot] = tag;
                if let Some(ring) = placement.draft_slot {
                    self.ring_to_tag.borrow_mut()[ring] = tag;
                }
                Ok(())
            }
            fn history(&self, _: &GlmPlacement) {}
            fn restore_draft(&self, _: &GlmPlacement, frontier: usize, _: &[u32], draft: &mut DraftState) -> Result<()> {
                restore_draft_state(draft, frontier, None)
            }
            fn require_live(&self) -> Result<()> { Ok(()) }
            fn prefill_device(&self, placement: &mut GlmPlacement, tokens: &[u32], logit_rows: usize, pool: &RefPagePool) -> Result<Option<DeviceLogits>> {
                if tokens.is_empty() {
                    return Ok(None);
                }
                check_writable(placement, tokens.len(), 256, pool)?;
                placement.len += tokens.len();
                if logit_rows == 0 {
                    return Ok(None);
                }
                let tag = self.slot_tags.borrow()[placement.state_slot as usize];
                self.write_logits(&[row_logits(tag, placement.len)])
            }
            fn verify_device(&self, sequences: &mut [(&mut GlmPlacement, &[u32])], _: bool, pool: &RefPagePool) -> Result<Option<DeviceLogits>> {
                let mut rows = Vec::new();
                for (placement, tokens) in sequences.iter_mut() {
                    check_writable(placement, tokens.len(), 256, pool)?;
                    let tag = self.slot_tags.borrow()[placement.state_slot as usize];
                    for j in 0..tokens.len() {
                        rows.push(row_logits(tag, placement.len + j + 1));
                    }
                    // Provisionally advance `placement.len` just like real `GlmEngine::verify_device`;
                    // `accept_verified` must roll back unaccepted provisional rows to `start + keep`.
                    placement.len += tokens.len();
                }
                self.write_logits(&rows)
            }
            fn score_device(&self, sequences: &mut [(&mut GlmPlacement, &[u32])], pool: &RefPagePool) -> Result<Option<DeviceLogits>> {
                self.verify_device(sequences, false, pool)
            }
            fn verify_bucket_rows(&self, rows: usize, _: bool) -> usize { rows }
            fn verify_attention_trace(&self, _: &[Vec<usize>], _: usize) -> crate::shared::speculation_trace::Deferred {
                crate::shared::speculation_trace::Deferred::new(|| serde_json::Value::Null)
            }
            fn prefill_draft(&self, placement: &GlmPlacement, start: usize, chunk: &[u32], next: Option<u32>, draft: &mut DraftState) -> Result<()> {
                let Some(slot) = placement.draft_slot else { return Ok(()) };
                let updates = compute_tap_updates(slot, start, chunk.len());
                self.context_updates.borrow_mut().extend(updates);
                draft.extend(start, next);
                Ok(())
            }
            fn draft(&self, sequences: &mut [DraftSeq<'_, GlmPlacement, DraftState>], timing: &mut DraftTiming, _: &mut TokenSelector<'_>) -> Result<Vec<Vec<u32>>> {
                draft_batches(
                    sequences,
                    2,
                    timing,
                    |batch| {
                        let call = self.draft_calls.get() + 1;
                        self.draft_calls.set(call);
                        // Inject one recoverable drafter failure mid-run to prove the scheduler
                        // continues gracefully without terminating the worker or breaking `spec == decode`.
                        if call == 2 {
                            self.injected_fault.set(true);
                            anyhow::bail!("simulated mid-run DFlash2 error");
                        }
                        Ok(batch
                            .iter()
                            .map(|seq| {
                                let tag = self.ring_to_tag.borrow()[seq.slot];
                                // Mix accurate and inaccurate proposals so partial acceptance, full
                                // acceptance, and rejection all run through `accept_verified`.
                                let tokens = (0..4usize)
                                    .map(|k| {
                                        if (call + k) % 3 == 0 {
                                            b'a' as u32 + ((tag * 5 + (seq.position + k + 1) * 3) % 16) as u32
                                        } else {
                                            b'a' as u32 + ((tag + seq.position + k) % 16) as u32
                                        }
                                    })
                                    .collect();
                                Draft { tokens, features: Vec::new(), confidence: vec![3.0, 2.5, -1.0, -3.0] }
                            })
                            .collect())
                    },
                    || self.require_live(),
                )
            }
            fn draft_head_kind(&self) -> cuteafd_core::HeadScore { cuteafd_core::HeadScore::Logit }
            fn draft_head<'d>(&self, draft: &'d DraftState) -> Option<&'d [f32]> {
                (!draft.confidence.is_empty()).then_some(draft.confidence.as_slice())
            }
            fn accept(&self, verified: &mut [Verified<'_, GlmPlacement, DraftState, ()>], _: bool) -> Result<()> {
                self.accept_calls.set(self.accept_calls.get() + 1);
                let sealed_before_draft = Cell::new(false);
                accept_verified(
                    verified,
                    true,
                    |commits| {
                        // Every commit observed by BMS seal must already have its accepted length.
                        for &(placement, start) in commits {
                            ensure!(placement.len > start, "BMS seal saw unadvanced placement.len");
                        }
                        sealed_before_draft.set(true);
                        self.bms_seals.set(self.bms_seals.get() + 1);
                        Ok(())
                    },
                    |rows| {
                        ensure!(sealed_before_draft.get(), "drafter update ran before BMS seal");
                        self.context_updates.borrow_mut().extend_from_slice(rows);
                        Ok(())
                    },
                )
            }
            fn cancel(&self, placement: &GlmPlacement) -> Result<()> {
                if let (Ok(slot), Some(ring)) = (usize::try_from(placement.state_slot), placement.draft_slot) {
                    self.draft_slots.borrow_mut().release(slot, ring);
                }
                Ok(())
            }
            fn bms_pages(&self) -> bool { true }
        }

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, DECODE_CAP * VOCAB * 4, Tag::workspace("test/glm5-sched-head"))?;

        let sampled = cuteafd_core::TargetSamplingParams::new(0.8, 0.9, Some(40), 0.05, 1289)?;

        let run_schedule = |sampling: cuteafd_core::TargetSamplingParams, drafts_on: bool| -> Result<Vec<(String, InferenceFinishReason)>> {
            let backend = TestGlmBackend {
                library: &library,
                head: head.buffer,
                stream: stream.raw,
                profile: RefCell::new([0.0; 2]),
                draft_slots: Rc::new(RefCell::new(DraftSlotPool::new(drafts_on.then_some(DRAFT_RING_SLOTS), SLOTS))),
                slot_tags: RefCell::new([0; SLOTS]),
                ring_to_tag: RefCell::new([0; DRAFT_RING_SLOTS]),
                draft_calls: Cell::new(0),
                injected_fault: Cell::new(false),
                accept_calls: Cell::new(0),
                bms_seals: Cell::new(0),
                context_updates: RefCell::new(Vec::new()),
            };
            let (tx, mut rx) = mpsc::channel(8);
            // 5 requests over 4 slots (`DRAFT_RING_SLOTS = 2 < SLOTS = 4`):
            // - `"a"`: normal EOS stop at pos 5
            // - `"b"`: ignore_eos=true + min_tokens=4 (ignores EOS at pos 3, runs to max_tokens)
            // - `"c"`: min_tokens=3 (suppresses early EOS at pos 2, stops at pos 7)
            // - `"d"`, `"e"`: length-limited siblings; the 5th request reuses a freed high slot
            //   (`state_slot >= DRAFT_RING_SLOTS`) once a ring frees up.
            let specs: [(&str, usize, bool, usize, Vec<u32>); 5] = [
                ("a", 12, false, 0, vec![EOS]),
                ("b", 10, true, 4, vec![EOS]),
                ("c", 10, false, 3, vec![EOS]),
                ("d", 8, false, 0, vec![EOS]),
                ("e", 6, false, 0, vec![EOS]),
            ];
            let mut receivers = Vec::with_capacity(specs.len());
            for (prompt, max_tokens, ignore_eos, min_tokens, stop_token_ids) in specs {
                let (events, rx_ev) = mpsc::unbounded_channel();
                tx.try_send(NativeRequest {
                    ignore_eos,
                    min_tokens,
                    prefill_timing: None,
                    image_groups: Vec::new(),
                    prefix_cache_source: Default::default(),
                    finish_detail: Default::default(),
                    literal_spans: Vec::new(),
                    prompt: prompt.to_owned(),
                    constraint: None,
                    images: Vec::new(),
                    media: Vec::new(),
                    audio: Vec::new(),
                    max_tokens,
                    sampling,
                    stop_token_ids,
                    events,
                    usage: None,
                    probe: None,
                })?;
                receivers.push(rx_ev);
            }
            drop(tx);

            let stats = Mutex::new(serde_json::Value::Null);
            let mut media = MediaAdmission::new(EmbeddingCache::new(0), ml4_media::Encoder::Off, SLOTS);
            scheduler::schedule(
                &backend,
                dir.path(),
                &mut rx,
                &stats,
                SLOTS,
                if drafts_on { scheduler::Drafts::Neural { depth: 4 } } else { scheduler::Drafts::None },
                DraftLength::default(),
                vec![EOS],
                DecodeShareArgs { decode_share: 0.2 },
                &PrefixArgs::sidecar_device_only(SLOTS),
                LoopAbortConfig::default(),
                SelectPlacement::Host,
                &mut media,
                None,
                None,
                || Ok(()),
            )?;

            assert!(backend.accept_calls.get() > 0, "production accept_verified must run on decode rounds");
            assert!(backend.bms_seals.get() > 0, "BMS seal must run on committed rounds");
            if drafts_on {
                assert!(backend.draft_calls.get() >= 2, "production draft_batches must run across rounds");
                assert!(backend.injected_fault.get(), "injected recoverable drafter fault must be exercised");
                assert!(!backend.context_updates.borrow().is_empty(), "drafter ContextRows must be emitted");
                assert_eq!(
                    backend.draft_slots.borrow().free_len(),
                    DRAFT_RING_SLOTS,
                    "all acquired drafter ring slots must be returned on cancel"
                );
            } else {
                assert_eq!(backend.draft_slots.borrow().free_len(), 0);
            }

            let mut results = Vec::with_capacity(receivers.len());
            for mut rx_ev in receivers {
                let mut text = String::new();
                let mut finish = None;
                while let Ok(item) = rx_ev.try_recv() {
                    match item? {
                        InferenceChunk::Ready { .. } => {}
                        InferenceChunk::Text { content, .. } => text.push_str(&content),
                        InferenceChunk::Token { .. } => {}
                        InferenceChunk::Finish { finish_reason } => finish = Some(finish_reason),
                    }
                }
                results.push((text, finish.expect("every request must finish cleanly")));
            }
            Ok(results)
        };

        for (label, sampling) in [("greedy", cuteafd_core::TargetSamplingParams::greedy()), ("sampled", sampled)] {
            let off = run_schedule(sampling, false)?;
            let on = run_schedule(sampling, true)?;
            assert_eq!(on, off, "glm5 C4 mixed batch {label} via real scheduler::schedule: drafts ON != drafts OFF");
            assert!(on.iter().all(|(text, _)| text.len() >= 3), "every request generated multiple tokens: {on:?}");
            if sampling.is_greedy() {
                assert_eq!(on[0].1, InferenceFinishReason::Stop, "normal EOS request stops");
                assert_eq!(on[1].1, InferenceFinishReason::Length, "ignore_eos runs to max_tokens");
                assert_eq!(on[1].0.len(), 10, "ignore_eos emits all max_tokens");
                assert_eq!(on[2].1, InferenceFinishReason::Stop, "min_tokens suppresses early EOS then stops at later EOS");
                assert!(on[2].0.len() >= 3, "min_tokens respected before EOS stop");
            }
        }
        Ok(())
    }
}
