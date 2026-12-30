//! MiMo V2 (Flash and V2.6 Pro) adapter for the shared `qwen::scheduler`.
//!
//! MiMo keeps no recurrent target state: full layers write paged records (K1 or
//! BMS) and SWA layers write a 256-slot ring that outlives the 128-token window
//! by more than a verify step's rows, so rejected verify drafts simply rewind
//! `placement.len` during `accept`.
//!
//! Speculation supports both the DFlash2 block drafter (with shared
//! `--prefix-draft` warm K/V ring marks via `RingSpan` metadata) and native MTP
//! stages (MiMo V2 Flash), with strict bitwise `spec == decode` invariance.
use super::dflash::{ContextRow, DraftSeq, TAP_ROWS};
use super::engine::{MimoEngine, MimoPlacement};
use super::mtp::MtpSeq;
use super::prefix::MimoPrefix;
use crate::shared::bms_seal::{BmsPageSealer, BmsSeal, SealSite, FROM_STAGING};
use crate::shared::prefix::{HostCopyEngine, PrefixArgs, Toggle};
use crate::shared::qwen::scheduler::{self, Backend};
use crate::shared::speculation::dflash::RingSpan;
use crate::shared::token_io::{DeviceLogits, TokenSelector};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::NativeRequest;
use cuteafd_engine::media::{EmbeddingCache, EncodeJob, RequestMedia};
use cuteafd_engine::prefix::{PrefixCache, PrefixConfig, PrefixFamily, RefPagePool};
use cuteafd_ffi::NativeLibrary;
use std::cell::RefCell;
use std::path::Path;
use std::time::Instant;

pub(super) type MimoCache<'a> = PrefixCache<HostCopyEngine<'a>, RingSpan>;

impl scheduler::Placement for MimoPlacement {
    fn len(&self) -> usize { self.len }
    fn set_len(&mut self, len: usize) { self.len = len; }
    fn units(&self) -> &[u32] { &self.pages }
    fn slot(&self) -> i32 { self.ring }
    fn spans(&self) -> &[cuteafd_core::MediaSpan] {
        self.media.as_ref().map_or(&[], RequestMedia::spans)
    }
}

/// Per-sequence drafter continuation shared across DFlash2 and native MTP.
#[derive(Debug, Default)]
pub(super) struct MimoDraftState {
    /// Next anchor token (the last emitted token, sitting at `placement.len`).
    anchor: Option<u32>,
    /// DFlash context ring slot owned by this request (`None` when drafting is
    /// disabled, e.g., `no_speculation` probe or slot exhaustion).
    ring_slot: Option<usize>,
    /// First position whose DFlash context ring holds valid rows for this request.
    valid_from: usize,
    /// Per-token policy scores from the latest DFlash draft round.
    confidence: Vec<f32>,
    /// Native MTP token history `0..=placement.len` (prompt + generated + anchor).
    mtp_tokens: Vec<u32>,
    /// Whether `media.ready` allows native MTP drafting at the current frontier.
    mtp_ready: bool,
    /// True when serving with native MTP stages instead of DFlash2.
    mtp_mode: bool,
}

impl MimoDraftState {
    /// On a whole-prompt hit with an assigned but empty ring, MiMo can
    /// draft from the anchor alone. Without a slot it stays target-only.
    fn restore_dflash(&mut self, ring_slot: Option<usize>, valid_from: usize) {
        self.ring_slot = ring_slot;
        self.valid_from = valid_from;
        self.mtp_mode = false;
        self.mtp_ready = false;
        self.mtp_tokens.clear();
        self.confidence.clear();
    }

    fn restore_mtp(&mut self, restored_tokens: &[u32]) {
        self.ring_slot = None;
        self.mtp_mode = true;
        self.mtp_tokens.clear();
        self.mtp_tokens.extend_from_slice(restored_tokens);
        self.confidence.clear();
    }

    fn append_mtp_prefill(&mut self, start: usize, chunk: &[u32]) -> Result<()> {
        ensure!(
            self.mtp_tokens.len() == start,
            "MiMo MTP prefill start {start} differs from tracked history {}",
            self.mtp_tokens.len()
        );
        self.mtp_tokens.extend_from_slice(chunk);
        Ok(())
    }

    fn commit_mtp_verified(&mut self, start: usize, rows: &[u32], committed: usize, next_token: u32) -> Result<()> {
        ensure!(
            (1..=rows.len()).contains(&committed),
            "MiMo MTP accepted {committed} rows outside 1..={}",
            rows.len()
        );
        ensure!(
            self.mtp_tokens.len() == start + 1 && self.mtp_tokens.last().copied() == rows.first().copied(),
            "MiMo MTP history disagrees with verified anchor at {start}"
        );
        self.mtp_tokens.extend_from_slice(&rows[1..committed]);
        self.mtp_tokens.push(next_token);
        self.anchor = Some(next_token);
        Ok(())
    }
}

impl scheduler::DraftState for MimoDraftState {
    fn pending_rows(&self) -> usize {
        if self.anchor.is_none() {
            return 0;
        }
        if self.mtp_mode {
            if !self.mtp_ready {
                return 0;
            }
        } else if self.ring_slot.is_none() {
            return 0;
        }
        1
    }

    fn close(&mut self, token: u32) {
        self.anchor = Some(token);
        if self.mtp_mode {
            self.mtp_tokens.push(token);
        }
    }

    fn restored(&mut self, frontier: usize) {
        self.valid_from = frontier;
    }
}

pub(super) fn draft_score_source(dflash2: bool) -> cuteafd_core::HeadScore {
    if dflash2 { cuteafd_core::HeadScore::CandidateProbability } else { cuteafd_core::HeadScore::None }
}

fn mtp_media_ready(engine: &MimoEngine<'_>, placement: &MimoPlacement, history_len: usize) -> bool {
    let Some(mtp) = &engine.mtp else { return false };
    let start = placement.len.saturating_sub(engine.cfg.window + mtp.stages.len());
    placement.media.as_ref().is_none_or(|media| media.ready(start, history_len))
}

fn update_mtp_ready(engine: &MimoEngine<'_>, placement: &MimoPlacement, draft: &mut MimoDraftState) {
    let history_len = draft.mtp_tokens.len().max(placement.len + 1);
    let ready = mtp_media_ready(engine, placement, history_len);
    if !ready {
        // Restored media lives in target KV state, not host embeddings.
        engine.mtp_reset(placement.ring as usize, placement.len);
    }
    draft.mtp_ready = ready;
}

/// The prefix cache over `engine` (always present: with zero entries it is the page allocator).
pub(super) fn prefix_cache<'e, 'a>(engine: &'e MimoEngine<'a>, args: &PrefixArgs, concurrency: usize)
    -> Result<(MimoPrefix<'e, 'a>, MimoCache<'a>)> {
    let rows = 64;
    let args = args.with_scoring(rows, rows, engine.cfg.vocab_size)?;
    prefix_cache_with(engine, &args, concurrency, None, |layout| args.host_config(layout, engine.max_context, concurrency))
}

fn prefix_cache_with<'e, 'a>(engine: &'e MimoEngine<'a>, args: &PrefixArgs, concurrency: usize,
    host_active: Option<bool>,
    host_config: impl FnOnce(cuteafd_engine::prefix::FamilyLayout)
        -> Result<Option<cuteafd_hostcache::config::Config>>)
    -> Result<(MimoPrefix<'e, 'a>, MimoCache<'a>)> {
    let entries = args.prefix_cache_entries;
    let host_total = if host_active.is_none() {
        crate::shared::prefix::budget::host_memory().map_or(u64::MAX, |m| m.total)
    } else { 0 };
    let family = MimoPrefix::new(engine, |mark| {
        let active = host_active.unwrap_or_else(|| args.host_tier_active(
            cuteafd_core::prefix::HostCacheGeometry {
                unit_rows: 64,
                page_bytes: 1,
                mark_bytes: mark as u64,
                draft_bytes: 0,
                draft_page_bytes: 0,
            },
            host_total,
        ));
        args.mark_rule_with_host(concurrency, active).slots(mark)
    },
        args.prefix_partial == Toggle::On, args.keeps_draft())?;
    let layout = family.layout();
    // Serving consumes the quota resolved before loading; diagnostics may
    // resolve it here. Register all pools/mark arenas on their actual GPUs.
    let rows = 64;
    let scoring = args.with_scoring(rows, rows, engine.cfg.vocab_size)?;
    let host = host_config(layout)?.map(|config| {
        // Preflight resolved the quota before loading. Re-admit with all pinned
        // engine and transport owners now resident, without charging them twice.
        crate::shared::prefix::budget::admit(config.bytes, scoring.scoring_host_bytes,
            args.host_cache_headroom_bytes)?;
        HostCopyEngine::registered_owned(engine.library, family.host_owners()).map(|copy| (config, copy))
    }).transpose()?;
    let host_bytes = host.as_ref().map_or(0, |(config, _)| config.bytes);
    let config = PrefixConfig { entries: args.table_entries(&layout, family.slots()), mark_slots: family.slots(), keep_logits: true,
        min_tokens: args.prefix_cache_min_tokens };
    let cache = PrefixCache::new(layout, config, host)?;
    tracing::info!(entries, mark_slots = family.slots(), mark_bytes = family.mark_bytes(), page_bytes = layout.page_bytes,
        pages = layout.pages, host_bytes, rule = ?layout.rule, points = ?args.points(),
        reach = family.capture_reach(), "MiMo prefix cache");
    cuteafd_bench::context::set_kv((layout.pages * layout.page_rows) as u64, engine.max_pool_tokens_no_onboard, layout.pages as u64,
        &cuteafd_engine::prefix::PrefixFamily::record_format(&family).to_string(), host_bytes);
    Ok((family, cache))
}

/// Validate a scheduler BMS commit before entering device submission: only
/// `SealSite::Commit`, staging-backed (`FROM_STAGING`), and at most one page
/// per distinct admitted ring slot.
fn validate_bms_commit(site: SealSite, seals: &[BmsSeal], rings: usize) -> Result<()> {
    ensure!(site == SealSite::Commit, "MiMo prefill seals its own BMS pages");
    let mut slots = std::collections::BTreeSet::new();
    ensure!(
        seals.iter().all(|seal| {
            seal.start == FROM_STAGING
                && usize::try_from(seal.slot).is_ok_and(|slot| slot < rings)
                && slots.insert(seal.slot)
        }),
        "MiMo BMS commit exceeds admitted staging slots"
    );
    Ok(())
}

pub(super) struct MimoBackend<'e, 'a> {
    engine: &'e MimoEngine<'a>,
    config: &'e serde_json::Value,
    host_config: RefCell<Option<Option<cuteafd_hostcache::config::Config>>>,
    /// Free DFlash drafter ring slots (empty when serving without a DFlash drafter).
    free_draft_slots: RefCell<Vec<usize>>,
    /// Prepared DFlash context ring slot indexed by SWA ring (`0..engine.rings`).
    ring_to_context: RefCell<Vec<Option<usize>>>,
}

impl<'e, 'a> MimoBackend<'e, 'a> {
    pub(super) fn new(
        engine: &'e MimoEngine<'a>,
        config: &'e serde_json::Value,
        host_config: Option<cuteafd_hostcache::config::Config>,
    ) -> Self {
        let free_draft_slots = engine
            .drafter
            .as_ref()
            .map_or_else(Vec::new, |d| (0..d.slots).rev().collect());
        Self {
            engine,
            config,
            host_config: RefCell::new(Some(host_config)),
            free_draft_slots: RefCell::new(free_draft_slots),
            ring_to_context: RefCell::new(vec![None; engine.rings]),
        }
    }

    fn release_draft_slot(&self, ring: i32) {
        if let Some(slot) = usize::try_from(ring)
            .ok()
            .and_then(|idx| self.ring_to_context.borrow_mut().get_mut(idx).and_then(Option::take))
        {
            self.free_draft_slots.borrow_mut().push(slot);
        }
    }
}

impl BmsPageSealer for MimoBackend<'_, '_> {
    fn seal(&self, site: SealSite, seals: &[BmsSeal]) -> Result<()> {
        validate_bms_commit(site, seals, self.engine.rings)?;
        let bms = self.engine.bms.as_ref().context("MiMo BMS commit without BMS storage")?;
        let plan = bms.plan_commit(seals)?;
        self.engine.submit(|| {
            let prepared = bms.issue(plan)?;
            prepared.seal_commit()?;
            prepared.finish()
        })
    }
}

impl<'e, 'a> Backend<'a> for MimoBackend<'e, 'a> {
    type Placement = MimoPlacement;
    type Draft = MimoDraftState;
    type History = ();
    type Coordinates = ();
    type Encoder = crate::shared::qwen::Encoder;
    type Meta = RingSpan;
    type Prefix = MimoPrefix<'e, 'a>;

    fn geometry(&self) -> scheduler::Geometry {
        scheduler::Geometry {
            family: "mimo_v2",
            vocab_size: self.engine.cfg.vocab_size,
            max_context: self.engine.max_context,
            slots: self.engine.rings,
            prefill_rows: self.engine.prefill_capacity(),
            decode_rows: self.engine.decode_budget(),
        }
    }

    fn user_header(&self) -> Option<(&str, &str)> {
        Some(crate::shared::prefix::CHATML_USER)
    }

    fn shared_start_by_default(&self) -> bool { true }

    fn library(&self) -> &'a NativeLibrary { self.engine.library }

    fn profile(&self) -> &RefCell<[f64; 2]> { &self.engine.profile }

    fn prefix_cache(&self, args: &PrefixArgs, lanes: usize)
        -> Result<(MimoPrefix<'e, 'a>, MimoCache<'a>)> {
        let host_config = self.host_config.borrow_mut().take()
            .context("MiMo prefix_cache initialized more than once")?;
        let host_active = Some(host_config.is_some());
        prefix_cache_with(self.engine, args, lanes, host_active, |_| Ok(host_config))
    }

    fn prepare(&self, job: NativeRequest, tokens: Vec<u32>)
        -> Result<(scheduler::Prompt, RequestMedia, Vec<EncodeJob>)> {
        super::media::prepare(
            job,
            tokens,
            self.config,
            self.engine.cfg.vocab_size,
            self.engine.cfg.hidden,
            self.engine.max_context,
        )
    }

    fn media_failure(&self, error: cuteafd_engine::media::MediaError) -> cuteafd_api::openai::NativeFailure {
        super::media::failure(error)
    }

    fn probe_features(
        &self,
        prompt: &scheduler::Prompt,
        media: &mut RequestMedia,
        cache: &mut EmbeddingCache,
        snapshot: &Path,
    ) -> Result<()> {
        super::media::probe_features(prompt, media, cache, snapshot)
    }

    fn coordinates(&self, _tokens: &[u32], _job: &NativeRequest, _media: &RequestMedia) -> Result<()> {
        Ok(())
    }

    fn prepare_admit(&self, ring: i32, neural: bool) -> Result<()> {
        let idx = usize::try_from(ring)
            .ok()
            .filter(|&i| i < self.engine.rings)
            .with_context(|| format!("MiMo ring slot {ring} out of range {}", self.engine.rings))?;
        self.release_draft_slot(ring);
        let context = if neural {
            if let Some(drafter) = &self.engine.drafter {
                let slot = self.free_draft_slots.borrow_mut().pop();
                if let Some(slot) = slot {
                    drafter.reset_context(slot);
                }
                slot
            } else {
                None
            }
        } else {
            None
        };
        self.ring_to_context.borrow_mut()[idx] = context;
        Ok(())
    }

    fn abort_admit(&self, ring: i32) {
        self.release_draft_slot(ring);
    }

    fn placement(&self, pages: Vec<u32>, ring: i32) -> MimoPlacement {
        let context = usize::try_from(ring)
            .ok()
            .and_then(|idx| self.ring_to_context.borrow().get(idx).copied().flatten());
        // Keep fallback `admit_cold` clean if a prior `restore_with` failed mid-way.
        if let (Some(drafter), Some(slot)) = (&self.engine.drafter, context) {
            drafter.reset_context(slot);
        }
        MimoPlacement { pages, ring, context, len: 0, media: None }
    }

    fn bind_request(
        &self,
        placement: &mut MimoPlacement,
        _coordinates: (),
        media: RequestMedia,
        tokens: &[u32],
        resume: usize,
    ) -> Result<()> {
        ensure!(
            resume <= tokens.len() && placement.len == resume,
            "MiMo request resumes at {resume}, placement is at {}",
            placement.len
        );
        placement.media = Some(media);
        self.engine.mtp_reset(placement.ring as usize, resume);
        Ok(())
    }

    fn history(&self, _placement: &MimoPlacement) {}

    fn restore_draft(
        &self,
        placement: &MimoPlacement,
        frontier: usize,
        tokens: &[u32],
        draft: &mut MimoDraftState,
    ) -> Result<()> {
        if let Some(drafter) = &self.engine.drafter {
            let valid_from = placement
                .context
                .and_then(|slot| drafter.context_span(slot, frontier))
                .map_or(frontier, |(first, _)| first);
            draft.restore_dflash(placement.context, valid_from);
        } else if self.engine.mtp.is_some() {
            self.engine.mtp_reset(placement.ring as usize, frontier);
            draft.restore_mtp(&tokens[..frontier]);
            update_mtp_ready(self.engine, placement, draft);
        }
        Ok(())
    }

    fn require_live(&self) -> Result<()> { self.engine.require_live() }

    fn prefill_device(
        &self,
        placement: &mut MimoPlacement,
        tokens: &[u32],
        logit_rows: usize,
        _pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        cuteafd_transport::route_log::step(|| vec![(placement.ring as u64 + 1, tokens.len() as u32)]);
        let media = placement.media.clone();
        self.engine.prefill_media_device(placement, tokens, logit_rows > 1, None, None, media.as_ref())
    }

    fn streamed_prefill_scoring(&self) -> bool { true }

    fn prefill_scoring(
        &self,
        placement: &mut MimoPlacement,
        tokens: &[u32],
        logit_rows: usize,
        position: usize,
        probe: &crate::shared::probe::ProbeRef,
        _pool: &RefPagePool,
    ) -> Result<Option<crate::shared::probe::ScoreLogits>> {
        let media = placement.media.clone();
        if logit_rows > 1 {
            let media = media.as_ref().context("MiMo scoring request media absent")?;
            self.engine.prefill_streamed_scoring(
                placement,
                tokens,
                media,
                crate::shared::probe::ScoringRows { consumer: probe, position },
            )
        } else {
            Ok(self.engine
                .prefill_media_device(placement, tokens, false, None, None, media.as_ref())?
                .map(crate::shared::probe::ScoreLogits::Device))
        }
    }

    fn packed_limits(&self) -> Option<crate::shared::prefill_packing::Limits> {
        Some(self.engine.packed_limits())
    }

    fn prefill_packed(
        &self,
        sequences: &mut [scheduler::PrefillSeq<'_, MimoPlacement, MimoDraftState>],
        _pool: &RefPagePool,
        on_logits: &mut dyn FnMut(usize, DeviceLogits) -> crate::shared::prefill_packing::MemberOutcome,
    ) -> Result<Vec<Result<()>>> {
        cuteafd_transport::route_log::step(|| {
            sequences.iter().map(|s| (s.placement.ring as u64 + 1, s.tokens.len() as u32)).collect()
        });
        let mut pairs: Vec<(&mut MimoPlacement, &[u32])> = sequences
            .iter_mut()
            .map(|seq| (&mut *seq.placement, seq.tokens))
            .collect();
        let (segments, outcomes) = self.engine.prefill_packed(&mut pairs, on_logits)?;
        drop(pairs);
        // `prefill_packed` guards its own issue and logit callbacks; its CPU
        // preflight can refuse without closing the engine. Guard subsequent
        // drafter updates separately, after the packed prefill has succeeded.
        if let Some(drafter) = &self.engine.drafter {
            self.engine.submit(|| {
                for (seq, seg) in sequences.iter().zip(&segments) {
                    if let Some(slot) = seq.placement.context.filter(|_| seq.neural && seg.tap_rows > 0) {
                        let rows: Vec<ContextRow> = (0..seg.tap_rows)
                            .map(|r| ContextRow {
                                tap_row: seg.tap_offset + r,
                                slot,
                                position: seg.start + seg.rows - seg.tap_rows + r,
                            })
                            .collect();
                        drafter.update(&rows)?;
                    }
                }
                Ok(())
            })?;
            for seq in sequences.iter_mut() {
                if let Some(slot) = seq.placement.context.filter(|_| seq.neural) {
                    seq.draft.valid_from = drafter
                        .context_span(slot, seq.placement.len)
                        .map_or(seq.placement.len, |(first, _)| first);
                }
            }
        } else if self.engine.mtp.is_some() {
            for seq in sequences.iter_mut() {
                if seq.neural && seq.draft.mtp_mode {
                    seq.draft.append_mtp_prefill(seq.start, seq.tokens)?;
                    self.engine.mtp_reset(seq.placement.ring as usize, seq.placement.len);
                    update_mtp_ready(self.engine, seq.placement, seq.draft);
                }
            }
        }
        Ok(outcomes)
    }

    fn verify_device(
        &self,
        sequences: &mut [(&mut MimoPlacement, &[u32])],
        _speculative: bool,
        _pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        cuteafd_transport::route_log::step(|| {
            sequences.iter().map(|(p, t)| (p.ring as u64 + 1, t.len() as u32)).collect()
        });
        let tokens: Vec<u32> = sequences.iter().flat_map(|(_, t)| t.iter().copied()).collect();
        let mut rows: Vec<(&mut MimoPlacement, usize)> = sequences
            .iter_mut()
            .map(|(p, t)| (&mut **p, t.len()))
            .collect();
        self.engine.verify_device(&mut rows, &tokens, None)
    }

    fn score_device(
        &self,
        sequences: &mut [(&mut MimoPlacement, &[u32])],
        _pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        ensure!(sequences.len() == 1, "MiMo decode scoring expects a single sequence");
        let (placement, tokens) = &mut sequences[0];
        let media = placement.media.clone();
        self.engine.verify_media_device(&mut [(&mut **placement, tokens.len())], tokens, None, media.as_ref())
    }

    fn verify_bucket_rows(&self, rows: usize, _speculative: bool) -> usize {
        self.engine.graph_rows(rows)
    }

    fn verify_attention_trace(&self, contexts: &[Vec<usize>], rows: usize)
        -> crate::shared::speculation_trace::Deferred {
        let contexts = contexts.to_vec();
        crate::shared::speculation_trace::Deferred::new(move || {
            serde_json::json!({"kind": "mimo_gqa_swa128_full", "rows": rows, "contexts": contexts})
        })
    }

    fn prefill_draft(
        &self,
        placement: &MimoPlacement,
        start: usize,
        chunk: &[u32],
        _next: Option<u32>,
        draft: &mut MimoDraftState,
    ) -> Result<()> {
        if let Some(drafter) = &self.engine.drafter {
            if let Some(slot) = placement.context {
                let count = chunk.len();
                let n = count.min(TAP_ROWS);
                let rows: Vec<ContextRow> = (0..n)
                    .map(|r| ContextRow { tap_row: r, slot, position: start + count - n + r })
                    .collect();
                self.engine.submit(|| drafter.update(&rows))?;
                draft.valid_from = drafter
                    .context_span(slot, placement.len)
                    .map_or(placement.len, |(first, _)| first);
            }
        } else if self.engine.mtp.is_some() && draft.mtp_mode {
            draft.append_mtp_prefill(start, chunk)?;
            self.engine.mtp_reset(placement.ring as usize, placement.len);
            update_mtp_ready(self.engine, placement, draft);
        }
        Ok(())
    }

    fn draft(
        &self,
        sequences: &mut [scheduler::DraftSeq<'_, MimoPlacement, MimoDraftState>],
        timing: &mut scheduler::DraftTiming,
        _selector: &mut TokenSelector<'_>,
    ) -> Result<Vec<Vec<u32>>> {
        for seq in sequences.iter_mut() {
            seq.seq.confidence.clear();
        }
        let mut out = vec![Vec::new(); sequences.len()];
        if let Some(drafter) = &self.engine.drafter {
            let selected: Vec<(usize, DraftSeq, usize)> = sequences
                .iter()
                .enumerate()
                .filter_map(|(index, seq)| {
                    (seq.depth > 0).then_some(())?;
                    let slot = seq.placement.context?;
                    Some((index, seq, slot))
                })
                .map(|(index, seq, slot)| {
                    Ok((
                        index,
                        DraftSeq {
                            slot,
                            anchor: seq.seq.anchor.context("MiMo DFlash anchor absent")?,
                            position: seq.placement.len,
                            valid_from: seq.seq.valid_from,
                        },
                        seq.depth,
                    ))
                })
                .collect::<Result<_>>()?;
            if selected.is_empty() {
                return Ok(out);
            }
            let started = Instant::now();
            for batch in selected.chunks(drafter.max_batch_sequences().max(1)) {
                let batch_seqs: Vec<DraftSeq> = batch.iter().map(|(_, s, _)| *s).collect();
                match self.engine.submit(|| {
                    drafter.draft(&batch_seqs, &self.engine.embedding, self.engine.head())
                }) {
                    Ok(drafts) => {
                        ensure!(
                            drafts.len() == batch.len(),
                            "MiMo DFlash returned {} proposals for {} sequences",
                            drafts.len(),
                            batch.len()
                        );
                        for (&(index, _, depth), mut draft) in batch.iter().zip(drafts) {
                            let take = depth.min(draft.tokens.len());
                            draft.tokens.truncate(take);
                            if !draft.confidence.is_empty() {
                                draft.confidence.truncate(take);
                            }
                            sequences[index].seq.confidence = draft.confidence;
                            out[index] = draft.tokens;
                        }
                        timing.steps += 1;
                    }
                    Err(error) => {
                        timing.seconds += started.elapsed().as_secs_f64();
                        tracing::warn!("DFlash draft failed: {error:#}");
                        if self.engine.is_terminal() {
                            return Err(error);
                        }
                        return Ok(out);
                    }
                }
            }
            timing.seconds += started.elapsed().as_secs_f64();
        } else if let Some(mtp) = &self.engine.mtp {
            let mut indices = Vec::new();
            for (index, seq) in sequences.iter_mut().enumerate() {
                if seq.depth == 0 || !seq.seq.mtp_mode {
                    continue;
                }
                if !mtp_media_ready(self.engine, seq.placement, seq.seq.mtp_tokens.len()) {
                    self.engine.mtp_reset(seq.placement.ring as usize, seq.placement.len);
                    seq.seq.mtp_ready = false;
                    continue;
                }
                indices.push(index);
            }
            if indices.is_empty() {
                return Ok(out);
            }
            let seqs: Vec<MtpSeq<'_>> = indices
                .iter()
                .map(|&i| {
                    let s = &sequences[i];
                    MtpSeq {
                        ring: s.placement.ring as usize,
                        len: s.placement.len,
                        tokens: &s.seq.mtp_tokens,
                        media: s.placement.media.as_ref(),
                    }
                })
                .collect();
            let stages = mtp.stages.len();
            let started = Instant::now();
            let drafts = self.engine.mtp_draft(&seqs, stages);
            timing.seconds += started.elapsed().as_secs_f64();
            match drafts {
                Ok(drafts) => {
                    timing.steps += 1;
                    ensure!(
                        drafts.len() == indices.len(),
                        "MiMo MTP returned {} proposals for {} sequences",
                        drafts.len(),
                        indices.len()
                    );
                    for (i, mut tokens) in indices.into_iter().zip(drafts) {
                        let take = sequences[i].depth.min(tokens.len());
                        tokens.truncate(take);
                        out[i] = tokens;
                    }
                }
                Err(error) => {
                    tracing::warn!("MTP draft failed: {error:#}");
                    if self.engine.is_terminal() {
                        return Err(error);
                    }
                }
            }
        }
        Ok(out)
    }

    fn draft_head_kind(&self) -> cuteafd_core::HeadScore {
        draft_score_source(self.engine.drafter.is_some())
    }

    fn configure_draft_scores(&self, traced: bool, scored: bool) {
        if let Some(drafter) = &self.engine.drafter {
            drafter.set_selector_readback(traced, scored);
        }
    }

    fn draft_head<'d>(&self, draft: &'d MimoDraftState) -> Option<&'d [f32]> {
        (self.engine.drafter.is_some() && !draft.confidence.is_empty())
            .then_some(draft.confidence.as_slice())
    }

    fn accept(
        &self,
        verified: &mut [scheduler::Verified<'_, MimoPlacement, MimoDraftState, ()>],
        _speculative: bool,
    ) -> Result<()> {
        for seq in verified.iter() {
            let keep = seq.kept.map_or(0, |(rows, _)| rows);
            ensure!(
                keep <= seq.rows.len(),
                "MiMo accepted {keep} rows of {}",
                seq.rows.len()
            );
        }
        for seq in verified.iter_mut() {
            seq.placement.len = seq.start + seq.kept.map_or(0, |(rows, _)| rows);
        }
        if let Some(drafter) = &self.engine.drafter {
            let mut context = Vec::new();
            for seq in verified.iter_mut() {
                // Shared scheduler populates `kept` for surviving sequences AND for finished
                // retained turns (`!finished || request.turn.is_some()`), so committing every
                // `neural_kept()` row leaves a retained turn's last verified rows in the
                // drafter's ring before `SnapshotKind::Turn` captures it (#1546).
                if let Some((committed, next_token)) = seq.neural_kept() {
                    if let Some(slot) = seq.placement.context {
                        context.extend((0..committed).map(|r| ContextRow {
                            tap_row: seq.first_row + r,
                            slot,
                            position: seq.start + r,
                        }));
                    }
                    seq.seq.anchor = Some(next_token);
                }
            }
            if !context.is_empty() {
                self.engine.submit(|| drafter.update(&context))?;
            }
        } else if self.engine.mtp.is_some() {
            for seq in verified.iter_mut() {
                if seq.seq.mtp_mode {
                    if let Some((committed, next_token)) = seq.neural_kept() {
                        seq.seq.commit_mtp_verified(seq.start, seq.rows, committed, next_token)?;
                        update_mtp_ready(self.engine, seq.placement, seq.seq);
                    }
                }
            }
        }
        Ok(())
    }

    fn cancel(&self, placement: &MimoPlacement) -> Result<()> {
        // Fail closed BEFORE releasing the DFlash ring slot when queued compute
        // storage is retained after a failed drain, so the ring slot is quarantined
        // alongside the KV pages and SWA ring.
        ensure!(
            !self.engine.retain_queued_storage(),
            "MiMo engine storage retained after failed compute drain"
        );
        self.release_draft_slot(placement.ring);
        Ok(())
    }

    fn guard_step_consumer<T>(&self, body: impl FnOnce() -> Result<T>) -> Result<T>
    where
        Self: Sized,
    {
        self.engine.submit(body)
    }

    fn bms_sealer(&self) -> Option<&dyn BmsPageSealer> {
        self.engine.bms_pages().then_some(self)
    }

    fn shutdown_elastic_vmm(
        &self,
        cache: &mut MimoCache<'a>,
        family: &MimoPrefix<'e, 'a>,
    ) -> Result<()> {
        super::serving_owners::retire_serving_queues(self.engine, cache, family)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::qwen::scheduler::DraftState as _;
    use std::rc::Rc;

    #[test]
    fn mimo_dflash2_and_mtp_declare_distinct_score_sources() {
        assert_eq!(draft_score_source(true), cuteafd_core::HeadScore::CandidateProbability);
        assert_eq!(draft_score_source(false), cuteafd_core::HeadScore::None);
    }

    #[test]
    fn dflash_draft_state_tracks_cold_warm_ring_slot_and_anchor_readiness() {
        let mut state = MimoDraftState::default();
        assert_eq!(state.pending_rows(), 0);
        // Without a DFlash ring slot (`no_speculation` or slot exhaustion), anchor never enables drafting.
        state.restore_dflash(None, 128);
        state.close(42);
        assert_eq!(state.pending_rows(), 0);

        // Cold restore with a ring slot starts drafting once the first anchor closes.
        let mut cold = MimoDraftState::default();
        cold.restore_dflash(Some(1), 128);
        assert_eq!((cold.ring_slot, cold.valid_from, cold.pending_rows()), (Some(1), 128, 0));
        cold.close(42);
        assert_eq!((cold.anchor, cold.pending_rows()), (Some(42), 1));

        // Warm prefix floor < resume preserves the restored context origin for step-0 drafting.
        let mut warm = MimoDraftState::default();
        warm.restore_dflash(Some(0), 64);
        warm.close(99);
        assert_eq!((warm.ring_slot, warm.valid_from, warm.anchor, warm.pending_rows()), (Some(0), 64, Some(99), 1));
    }

    #[test]
    fn mtp_draft_state_tracks_history_accept_rewinds_and_restored_media_readiness() -> Result<()> {
        let mut state = MimoDraftState::default();
        state.restore_mtp(&[10, 11, 12]);
        state.mtp_ready = false;
        state.append_mtp_prefill(3, &[13, 14])?;
        assert_eq!(state.mtp_tokens, [10, 11, 12, 13, 14]);
        state.close(15);
        assert_eq!(state.mtp_tokens, [10, 11, 12, 13, 14, 15]);
        // Unready restored media gates drafting (`pending_rows == 0`) until cleared.
        assert_eq!(state.pending_rows(), 0);
        state.mtp_ready = true;
        assert_eq!(state.pending_rows(), 1);

        // Verify round: anchor 15 + 3 drafts [16, 17, 18]; 2 drafts accepted, next token 99.
        state.commit_mtp_verified(5, &[15, 16, 17, 18], 3, 99)?;
        assert_eq!(state.mtp_tokens, [10, 11, 12, 13, 14, 15, 16, 17, 99]);
        assert_eq!(state.anchor, Some(99));

        // 0 drafts accepted: anchor 99 + [100, 101]; committed = 1, next token 200.
        state.commit_mtp_verified(8, &[99, 100, 101], 1, 200)?;
        assert_eq!(state.mtp_tokens, [10, 11, 12, 13, 14, 15, 16, 17, 99, 200]);
        assert_eq!(state.anchor, Some(200));

        // Mismatched anchor or start fails closed.
        assert!(state.commit_mtp_verified(9, &[999, 1], 1, 201).is_err());
        assert!(state.commit_mtp_verified(7, &[200, 1], 1, 201).is_err());
        assert!(state.append_mtp_prefill(0, &[1]).is_err());
        Ok(())
    }

    #[test]
    fn prefix_draft_ring_lifecycle_is_preserved_on_shared_scheduler() {
        let adapter = include_str!("scheduler.rs").split("\n#[cfg(test)]").next().unwrap();
        let serve = include_str!("serve.rs").split("\n#[cfg(test)]").next().unwrap();
        // Shared PREFIX_DRAFT resolution and RingSpan cache contract (#1546).
        assert!(serve.contains("set_resolved(\"prefix-draft\""), "serve.rs must publish prefix-draft resolution");
        assert!(serve.contains("args.prefix.keeps_draft()"), "serve.rs must resolve prefix-draft via keeps_draft()");
        assert!(!serve.contains("mimo_prefix_draft"), "deleted --mimo-prefix-draft shim must not return");
        assert!(adapter.contains("type Meta = RingSpan;"), "MimoBackend must carry RingSpan snapshot metadata");
        assert!(adapter.contains("MimoPrefix::new("), "MimoBackend must construct MimoPrefix via #1546 new()");
        assert!(adapter.contains("args.keeps_draft()"), "MimoBackend must pass args.keeps_draft() into MimoPrefix");
        // Pre-admission ring slot preparation, restore-fallback reset, abort cleanup, and quarantine ordering.
        assert!(adapter.contains("fn prepare_admit(&self, ring: i32, neural: bool)"));
        assert!(adapter.contains("fn abort_admit(&self, ring: i32)"));
        assert!(adapter.contains("drafter.reset_context(slot)"));
        assert!(adapter.contains("drafter.context_span(slot, frontier)"));
        // Retained finished turns must commit their last verified rows into the drafter ring before Turn capture.
        let accept = adapter.split_once("fn accept(").unwrap().1.split_once("\n    fn cancel(").unwrap().0;
        assert!(accept.contains("seq.neural_kept()"), "accept must commit all neural_kept() rows including retained turns");
        assert!(accept.contains("seq.placement.context"), "accept must address the sequence's DFlash context slot");
        assert!(!accept.contains("if seq.finished"), "accept must NOT skip finished retained turns");
        // Failed compute drain must quarantine the DFlash context slot before releasing it.
        let cancel = adapter.split_once("fn cancel(").unwrap().1.split_once("\n    fn guard_step_consumer").unwrap().0;
        assert!(
            cancel.find("retain_queued_storage()").unwrap() < cancel.find("self.release_draft_slot(").unwrap(),
            "cancel must fail closed on retained storage before releasing the DFlash ring slot"
        );
    }

    #[test]
    fn bms_commit_validation_rejects_bad_sites_duplicate_or_oob_slots() -> Result<()> {
        use crate::shared::bms_seal::commit_seals;
        let mut seals = commit_seals(0, &[40, 41], 64, 63, 64)?;
        seals.extend(commit_seals(3, &[42, 43], 64, 127, 128)?);
        validate_bms_commit(SealSite::Commit, &seals, 4)?;
        assert!(validate_bms_commit(SealSite::PrefillBefore { layer: 0 }, &seals, 4).is_err());
        assert!(validate_bms_commit(SealSite::PrefillAfter { layer: 0 }, &seals, 4).is_err());
        for bad in [
            BmsSeal { slot: 0, ..seals[1] },
            BmsSeal { slot: 4, ..seals[1] },
            BmsSeal { slot: -1, ..seals[1] },
            BmsSeal { start: 0, ..seals[1] },
        ] {
            assert!(validate_bms_commit(SealSite::Commit, &[seals[0], bad], 4).is_err());
        }
        Ok(())
    }

    #[test]
    fn mimo_v2_delegates_to_shared_qwen_scheduler_without_legacy_serve_loop() {
        let serve = include_str!("serve.rs").split("\n#[cfg(test)]").next().unwrap();
        assert!(
            serve.contains("crate::shared::qwen::scheduler::schedule("),
            "serve.rs must delegate to shared::qwen::scheduler::schedule"
        );
        assert!(
            serve.contains("crate::shared::gpu_turn::primary_process_gpu_turn("),
            "serve.rs must wire primary_process_gpu_turn into shared scheduler"
        );
        assert!(
            serve.contains("crate::shared::serve::forward_initialization("),
            "serve.rs must preserve typed startup initialization forwarding"
        );
        for forbidden in ["fn serve_loop(", "async fn decode_round(", "fn prefill_group(", "fn prefill_one(", "fn publish("] {
            assert!(!serve.contains(forbidden), "legacy serve_loop helper `{forbidden}` must be deleted");
        }

        let adapter = include_str!("scheduler.rs").split("\n#[cfg(test)]").next().unwrap();
        for required in [
            "Some(crate::shared::prefix::CHATML_USER)",
            "fn shared_start_by_default(&self) -> bool { true }",
            "fn streamed_prefill_scoring(&self) -> bool { true }",
            "fn bms_sealer(&self) -> Option<&dyn BmsPageSealer>",
            "super::serving_owners::retire_serving_queues(self.engine, cache, family)",
            "decode_rows: self.engine.decode_budget()",
            "fn guard_step_consumer<T>(",
            "self.engine.submit(body)",
            "fn media_failure(&self, error: cuteafd_engine::media::MediaError)",
            "super::media::failure(error)",
        ] {
            assert!(adapter.contains(required), "MimoBackend missing `{required}`");
        }
    }

    #[test]
    fn post_verify_selection_failure_drains_or_quarantines_mimo_before_recycling() -> Result<()> {
        use super::super::engine::{MimoDecodeCapacity, MimoEngine, StepFailure};
        use super::super::head::MimoHead;
        use super::super::weights::MimoWeights;
        use crate::shared::memory::device::{Device, Stream};
        use crate::shared::memory::DeviceAllocation;
        use crate::shared::token_io::{
            DeviceLogits, EmbedPlacement, EmbedSource, RowSelect, SelectBatch, SelectPlacement,
            TokenEmbedding, TokenSelector,
        };
        use cuteafd_api::openai::NativeFailure;
        use cuteafd_engine::media::MediaError;
        use cuteafd_loader_mimo_v2::families::mimo_v2::{MimoKvFormats, MimoPrefillOutput, MimoV2Config};

        for fail_compute_drain in [false, true] {
            let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
            let library = fixture.load()?;
            fixture.configure_memory(&library, 0, 1 << 30)?;
            library.cuda_set_device(0)?;
            fixture.peer_ordering_model(&library)?;
            let programs = library.programs()?;
            let stream = Rc::new(Stream::new(Device { library: &library, id: 0 })?);
            let mut cfg = MimoV2Config::from_hf(&cuteafd_loader_placement::plan::testing::mimo_flash_config())?;
            cfg.layers = 0;
            cfg.attention.clear();
            cfg.dense.clear();
            cfg.vocab_size = 1;
            let dir = tempfile::tempdir()?;
            let embedding_path = dir.path().join("embedding.bin");
            std::fs::write(&embedding_path, vec![0u8; cfg.hidden * 2])?;
            let (embedding, ()) = TokenEmbedding::load(
                &library,
                EmbedSource {
                    path: embedding_path,
                    offset: 0,
                    vocab: 1,
                    hidden: cfg.hidden,
                    snapshot: None,
                    tensor_name: "test.mimo-sched.embedding".into(),
                },
                EmbedPlacement::Host,
                || Ok(()),
            )?;
            let weights = MimoWeights {
                layers: vec![],
                norm: DeviceAllocation::new(&library, 256, crate::shared::memory::TEST)?,
                head: MimoHead::Bf16(DeviceAllocation::new(&library, 256, crate::shared::memory::TEST)?),
                output_fp8: false,
            };
            let head_buf = weights.head.allocations()[0].buffer;
            let engine = MimoEngine::new(
                &library,
                &programs,
                cfg,
                weights,
                Rc::clone(&stream),
                64,
                64,
                16384,
                2,
                2,
                embedding,
                MimoKvFormats::default(),
                MimoPrefillOutput::AllRows,
                MimoDecodeCapacity::M64,
            )?;
            let config = serde_json::json!({});
            let backend = MimoBackend::new(&engine, &config, None);

            // Verify Finding 1 through the real Backend::media_failure hook too.
            assert!(matches!(
                backend.media_failure(MediaError::Encoder("socket died".into())),
                NativeFailure::Unavailable(msg) if msg == "vision encoder unavailable"
            ));

            // Exercise ring-slot quarantine contract on prepare/abort/cancel even without a full GPU drafter.
            backend.free_draft_slots.borrow_mut().extend([1usize, 0]);
            backend.ring_to_context.borrow_mut()[0] = Some(0);
            backend.abort_admit(0);
            assert_eq!(*backend.free_draft_slots.borrow(), [1, 0, 0]);
            backend.free_draft_slots.borrow_mut().clear();
            backend.free_draft_slots.borrow_mut().push(1);
            backend.ring_to_context.borrow_mut()[0] = Some(0);

            let family = MimoPrefix::terminal_fixture(&engine)?;
            let mut cache = MimoCache::new(
                family.layout(),
                PrefixConfig { entries: 1, mark_slots: 1, keep_logits: false, min_tokens: 1 },
                None,
            )?;
            let mut free_slots = vec![1i32];
            let placement = cache
                .admit_cold(&family, 4, 64, |pages| backend.placement(pages, 0))?
                .placement;
            assert_eq!(placement.context, Some(0));
            let page = placement.pages[0];
            assert_eq!(cache.pool().refs(page), 1);

            // Selector has capacity 1 while batch demands 2 rows, so `selector.select` fails
            // inside `guard_step_consumer` just after `verify_device` returned logits.
            let mut selector = TokenSelector::new(&library, SelectPlacement::Host, 1, 1)?;
            let logits = DeviceLogits {
                ptr: head_buf.ptr.cast_const(),
                rows: 2,
                vocab: 1,
                stride: 1,
                stream: stream.raw,
                greedy: None,
            };
            let mut batch = SelectBatch::default();
            for pos in 0..2u64 {
                batch.rows.push(RowSelect {
                    sampling: cuteafd_core::TargetSamplingParams::default(),
                    position: pos,
                    mask: None,
                    logprob: false,
                });
            }

            if fail_compute_drain {
                fixture.peer_stream_fault(&library, stream.raw)?;
            }
            let syncs_before = fixture.peer_syncs(&library)?.len();
            let err = backend
                .guard_step_consumer(|| selector.select(&logits, &batch))
                .expect_err("selection capacity fault must fail inside guard_step_consumer");
            assert!(
                StepFailure::is_terminal(&err),
                "post-verify selection failure must escalate to StepFailure::Terminal: {err:#}"
            );
            assert!(engine.is_terminal(), "engine must close terminally on post-verify selection failure");
            assert!(backend.require_live().is_err(), "terminal engine must refuse further steps");

            let syncs_after = fixture.peer_syncs(&library)?;
            if !fail_compute_drain {
                assert!(
                    syncs_after[syncs_before..].contains(&(stream.raw as usize)),
                    "compute stream must be synchronized during terminal drain before recycling: {syncs_after:?}"
                );
                assert!(!engine.retain_queued_storage());
                backend.cancel(&placement)?;
                family.drain().map_err(|e| anyhow::anyhow!("{e}"))?;
                cache.release(&family, &placement.pages)?;
                free_slots.push(placement.ring);
                assert_eq!(cache.pool().refs(page), 0);
                assert_eq!(free_slots, [1, 0]);
                assert_eq!(*backend.free_draft_slots.borrow(), [1, 0], "drained cancel must return drafter slot");
            } else {
                assert!(engine.retain_queued_storage(), "failed compute drain must latch Retained storage");
                assert!(
                    backend.cancel(&placement).is_err(),
                    "cancel must fail closed so release_failed quarantines pages and ring"
                );
                assert!(
                    family.drain().is_err(),
                    "prefix drain must fail closed while compute storage is retained"
                );
                // Quarantined: page refcount stays 1, ring 0 stays quarantined, and drafter slot 0 stays quarantined!
                assert_eq!(cache.pool().refs(page), 1);
                assert_eq!(free_slots, [1]);
                assert_eq!(*backend.free_draft_slots.borrow(), [1], "failed compute drain must quarantine drafter slot too");
                fixture.peer_stream_fault(&library, std::ptr::null_mut())?;
            }
        }
        Ok(())
    }

    #[test]
    fn post_prefill_constraint_and_take_failures_drain_or_quarantine_mimo_before_recycling() -> Result<()> {
        use super::super::engine::{MimoDecodeCapacity, MimoEngine, StepFailure};
        use super::super::head::MimoHead;
        use super::super::weights::MimoWeights;
        use crate::shared::constraints::State as ConstraintState;
        use crate::shared::memory::device::{Device, Stream};
        use crate::shared::memory::DeviceAllocation;
        use crate::shared::token_io::{
            DeviceLogits, EmbedPlacement, EmbedSource, SelectBatch, SelectPlacement,
            TokenEmbedding, TokenSelector,
        };
        use cuteafd_loader_mimo_v2::families::mimo_v2::{MimoKvFormats, MimoPrefillOutput, MimoV2Config};

        #[derive(Clone, Copy, Debug)]
        enum PostPrefillFault {
            ConstraintMask,
            TakeSamplingNonFinite,
            TakeGrammarAccept,
        }

        for fault in [
            PostPrefillFault::ConstraintMask,
            PostPrefillFault::TakeSamplingNonFinite,
            PostPrefillFault::TakeGrammarAccept,
        ] {
            for fail_compute_drain in [false, true] {
                let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
                let library = fixture.load()?;
                fixture.configure_memory(&library, 0, 1 << 30)?;
                library.cuda_set_device(0)?;
                fixture.peer_ordering_model(&library)?;
                let programs = library.programs()?;
                let stream = Rc::new(Stream::new(Device { library: &library, id: 0 })?);
                let mut cfg = MimoV2Config::from_hf(&cuteafd_loader_placement::plan::testing::mimo_flash_config())?;
                cfg.layers = 0;
                cfg.attention.clear();
                cfg.dense.clear();
                cfg.vocab_size = 1;
                let dir = tempfile::tempdir()?;
                let embedding_path = dir.path().join("embedding.bin");
                std::fs::write(&embedding_path, vec![0u8; cfg.hidden * 2])?;
                let (embedding, ()) = TokenEmbedding::load(
                    &library,
                    EmbedSource {
                        path: embedding_path,
                        offset: 0,
                        vocab: 1,
                        hidden: cfg.hidden,
                        snapshot: None,
                        tensor_name: "test.mimo-prefill-guard.embedding".into(),
                    },
                    EmbedPlacement::Host,
                    || Ok(()),
                )?;
                let weights = MimoWeights {
                    layers: vec![],
                    norm: DeviceAllocation::new(&library, 256, crate::shared::memory::TEST)?,
                    head: MimoHead::Bf16(DeviceAllocation::new(&library, 256, crate::shared::memory::TEST)?),
                    output_fp8: false,
                };
                let head_buf = weights.head.allocations()[0].buffer;
                let logit_word = match fault {
                    PostPrefillFault::TakeSamplingNonFinite => f32::NAN,
                    PostPrefillFault::ConstraintMask | PostPrefillFault::TakeGrammarAccept => 1.0f32,
                };
                library.copy_h2d(head_buf, &logit_word.to_le_bytes())?;
                let engine = MimoEngine::new(
                    &library,
                    &programs,
                    cfg,
                    weights,
                    Rc::clone(&stream),
                    64,
                    64,
                    16384,
                    2,
                    2,
                    embedding,
                    MimoKvFormats::default(),
                    MimoPrefillOutput::AllRows,
                    MimoDecodeCapacity::M64,
                )?;
                let config = serde_json::json!({});
                let backend = MimoBackend::new(&engine, &config, None);

                let family = MimoPrefix::terminal_fixture(&engine)?;
                let mut cache = MimoCache::new(
                    family.layout(),
                    PrefixConfig { entries: 1, mark_slots: 1, keep_logits: false, min_tokens: 1 },
                    None,
                )?;
                let mut free_slots = vec![1i32];
                let placement = cache
                    .admit_cold(&family, 4, 64, |pages| backend.placement(pages, 0))?
                    .placement;
                let page = placement.pages[0];
                assert_eq!(cache.pool().refs(page), 1);

                let mut selector = TokenSelector::new(&library, SelectPlacement::Host, 1, 1)?;
                let logits = DeviceLogits {
                    ptr: head_buf.ptr.cast_const(),
                    rows: 1,
                    vocab: 1,
                    stride: 1,
                    stream: stream.raw,
                    greedy: None,
                };
                let mut constraint = match fault {
                    PostPrefillFault::ConstraintMask => Some(ConstraintState::failing_mask_for_test(1, vec![])),
                    PostPrefillFault::TakeGrammarAccept => Some(ConstraintState::rejecting_accept_for_test(1, vec![])),
                    PostPrefillFault::TakeSamplingNonFinite => None,
                };
                let expected_cause = match fault {
                    PostPrefillFault::ConstraintMask => "scripted matcher fill_bitmask after stop accepted",
                    PostPrefillFault::TakeSamplingNonFinite => "sampling: NonFinite",
                    PostPrefillFault::TakeGrammarAccept => "emitted token violates request grammar",
                };

                // For `ConstraintMask`, `push_next_with_stop` fails before `selector.select`.
                // For the two `take` faults, `SelectPlacement::Host` synchronizes `stream`
                // inside `logits.to_host()`, so arm the compute-drain fault only after
                // `selector.select` returns — right before `take` fails and unwinds into
                // `MimoEngine::submit`'s terminal drain.
                if fail_compute_drain && matches!(fault, PostPrefillFault::ConstraintMask) {
                    fixture.peer_stream_fault(&library, stream.raw)?;
                }
                let mut syncs_before_drain = fixture.peer_syncs(&library)?.len();
                let mut select_returned = false;
                let err = backend
                    .guard_step_consumer(|| {
                        let mut batch = SelectBatch::default();
                        batch.push_next_with_stop(
                            cuteafd_core::TargetSamplingParams::default(),
                            constraint.as_mut(),
                            4,
                            1,
                            &[],
                            cuteafd_core::StopPolicy::default(),
                        )?;
                        let selected = selector.select(&logits, &batch)?;
                        select_returned = true;
                        syncs_before_drain = fixture.peer_syncs(&library)?.len();
                        if fail_compute_drain {
                            fixture.peer_stream_fault(&library, stream.raw)?;
                        }
                        let token = selected[0]
                            .as_ref()
                            .map_err(|e| anyhow::anyhow!("sampling: {e:?}"))?
                            .token;
                        if let Some(state) = constraint.as_mut() {
                            state.accept(token)?;
                        }
                        Ok(token)
                    })
                    .expect_err("post-prefill consumer fault must fail inside guard_step_consumer");
                assert_eq!(
                    select_returned,
                    !matches!(fault, PostPrefillFault::ConstraintMask),
                    "{fault:?} (fail_compute_drain={fail_compute_drain}): unexpected selector.select reachability: {err:#}"
                );
                let Some(StepFailure::Terminal { cause, drain }) = err.downcast_ref::<StepFailure>() else {
                    panic!(
                        "{fault:?} (fail_compute_drain={fail_compute_drain}): post-prefill failure must escalate to StepFailure::Terminal: {err:#}"
                    );
                };
                assert!(
                    format!("{cause:#}").contains(expected_cause),
                    "{fault:?} (fail_compute_drain={fail_compute_drain}): expected consumer cause `{expected_cause}`, got `{cause:#}`"
                );
                assert!(engine.is_terminal(), "{fault:?}: engine must close terminally");
                assert!(backend.require_live().is_err(), "{fault:?}: terminal engine must refuse further steps");

                let syncs_after = fixture.peer_syncs(&library)?;
                if !fail_compute_drain {
                    assert!(
                        drain.contains("queued streams drained"),
                        "{fault:?}: clean terminal drain must report drained streams, got `{drain}`"
                    );
                    assert!(
                        syncs_after[syncs_before_drain..].contains(&(stream.raw as usize)),
                        "{fault:?}: compute stream must synchronize during terminal drain before recycling: {syncs_after:?}"
                    );
                    assert!(!engine.retain_queued_storage());
                    backend.cancel(&placement)?;
                    family.drain().map_err(|e| anyhow::anyhow!("{e}"))?;
                    cache.release(&family, &placement.pages)?;
                    free_slots.push(placement.ring);
                    assert_eq!(cache.pool().refs(page), 0);
                    assert_eq!(free_slots, [1, 0]);
                } else {
                    assert!(
                        drain.contains("queued owners retained"),
                        "{fault:?}: failed compute drain must report retained owners, got `{drain}`"
                    );
                    assert!(engine.retain_queued_storage(), "{fault:?}: failed compute drain must latch Retained storage");
                    assert!(
                        backend.cancel(&placement).is_err(),
                        "{fault:?}: cancel must fail closed so release_failed quarantines pages and ring"
                    );
                    assert!(
                        family.drain().is_err(),
                        "{fault:?}: prefix drain must fail closed while compute storage is retained"
                    );
                    assert_eq!(cache.pool().refs(page), 1);
                    assert_eq!(free_slots, [1]);
                    fixture.peer_stream_fault(&library, std::ptr::null_mut())?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn mimo_v2_shared_scheduler_spec_matches_decode_bitwise_c4_greedy_and_sampled() -> Result<()> {
        let _health_guard =
            crate::shared::api::scope_engine_health(crate::shared::api::EngineHealth::new());
        use crate::shared::draft::length::DraftLength;
        use crate::shared::memory::device::{Allocation, Device, Stream};
        use crate::shared::prefill_share::DecodeShareArgs;
        use crate::shared::prefix::{HostCopyEngine, PrefixArgs};
        use crate::shared::qwen::scheduler::{
            self, Backend, DraftSeq, DraftState, DraftTiming, Drafts, Geometry,
            Prompt, Verified,
        };
        use crate::shared::token_io::{DeviceLogits, SelectPlacement, TokenSelector};
        use cuteafd_api::openai::{InferenceChunk, InferenceFinishReason, NativeRequest};
        use cuteafd_engine::media::{EncodeJob, EmbeddingCache, MediaAdmission, MediaKeys, RequestMedia};
        use cuteafd_engine::prefix::{
            BoxError, FamilyKvTierSpec, FamilyLayout, MarkSlot, MarkStore, PageOwners, PrefixCache,
            PrefixConfig, PrefixFamily, RefPagePool, ReuseRule, TailCopy,
        };
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_hostcache::copy::DeviceRange;
        use std::cell::Cell;
        use std::sync::Mutex;

        const VOCAB: usize = 16;
        const EOS: u32 = 15;
        let sampled = cuteafd_core::TargetSamplingParams::new(0.8, 0.9, Some(40), 0.05, 1289).unwrap();

        let make_tokenizer = || -> Result<tempfile::TempDir> {
            let mut vocab = serde_json::Map::new();
            for i in 0..VOCAB {
                vocab.insert(format!("t{i}"), serde_json::json!(i));
            }
            let dir = tempfile::tempdir()?;
            let tok = serde_json::json!({
                "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
                "normalizer": null, "pre_tokenizer": {"type": "WhitespaceSplit"}, "post_processor": null,
                "decoder": null,
                "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "t0"}
            });
            std::fs::write(dir.path().join("tokenizer.json"), tok.to_string())?;
            Ok(dir)
        };

        // Deterministic per-(slot, pos) logits; slot 0 hits EOS at step 4, slot 1 hits EOS early at step 1
        // (suppressed by ignore_eos=true), slot 2 hits EOS at step 1 (suppressed by min_tokens=3) and step 5 (stops!).
        let row_logits = |slot: usize, pos: usize| -> Vec<f32> {
            let mut logits = vec![-10.0f32; VOCAB];
            let step = pos.saturating_sub(4);
            let forced_eos = (slot == 0 && step == 4)
                || (slot == 1 && step == 1)
                || (slot == 2 && (step == 1 || step == 5));
            if forced_eos {
                logits[EOS as usize] = 12.0;
                return logits;
            }
            let top = (slot * 5 + pos * 3) % (VOCAB - 1);
            logits[top] = 6.0;
            logits[(top + 1) % (VOCAB - 1)] = 5.3;
            logits[(top + 2) % (VOCAB - 1)] = 4.7;
            for t in 0..(VOCAB - 1) {
                logits[t] = logits[t].max(2.0 + ((slot + pos + t) % 5) as f32 * 0.2);
            }
            logits
        };

        #[derive(Default)]
        struct DummyPrefix;
        impl PrefixFamily for DummyPrefix {
            type Placement = MimoPlacement;
            fn layout(&self) -> FamilyLayout {
                FamilyLayout {
                    open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages,
                    page_rows: 16,
                    pages: 16,
                    page_bytes: 64,
                    mark_bytes: 0,
                    draft_bytes: 0,
                    rule: ReuseRule::EXACT,
                    mark_store: MarkStore::Arena,
                    page_owners: PageOwners::Uniform,
                    draft_page_bytes: 0,
                }
            }
            fn kv_tier_spec(&self) -> FamilyKvTierSpec {
                FamilyKvTierSpec::test_only("mimo_c4_test", 16, false, false, false)
            }
            fn pages<'p>(&self, p: &'p MimoPlacement) -> &'p [u32] { &p.pages }
            fn commit_point(&self, p: &MimoPlacement) -> usize { p.len }
            fn capture(&self, _: MarkSlot, _: &MimoPlacement, _: usize) -> std::result::Result<(), BoxError> { Ok(()) }
            fn restore(&self, _: Option<MarkSlot>, _: &mut MimoPlacement, _: usize) -> std::result::Result<(), BoxError> { Ok(()) }
            fn copy_rows(&self, _: TailCopy) -> std::result::Result<(), BoxError> { Ok(()) }
            fn drain(&self) -> std::result::Result<(), BoxError> { Ok(()) }
            fn page_segments(&self, _: u32) -> Vec<DeviceRange> { Vec::new() }
            fn mark_segments(&self, _: MarkSlot) -> Vec<DeviceRange> { Vec::new() }
        }

        struct ScriptedMimoBackend<'a> {
            library: &'a cuteafd_ffi::NativeLibrary,
            head: cuteafd_ffi::CuteafdDeviceBuffer,
            stream: *mut std::ffi::c_void,
            profile: RefCell<[f64; 2]>,
            row_logits: fn(usize, usize) -> Vec<f32>,
            draft_rounds: Cell<usize>,
            multirow_commits: Cell<usize>,
        }

        impl<'a> ScriptedMimoBackend<'a> {
            fn upload_rows(&self, rows: &[Vec<f32>]) -> Result<DeviceLogits> {
                let bytes: Vec<u8> = rows.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
                self.library.copy_h2d(self.head, &bytes)?;
                Ok(DeviceLogits {
                    ptr: self.head.ptr.cast_const(),
                    rows: rows.len(),
                    vocab: VOCAB,
                    stride: VOCAB,
                    stream: self.stream,
                    greedy: None,
                })
            }
        }

        impl<'a> Backend<'a> for ScriptedMimoBackend<'a> {
            type Placement = MimoPlacement;
            type Draft = MimoDraftState;
            type History = ();
            type Coordinates = ();
            type Encoder = crate::shared::qwen::Encoder;
            type Meta = ();
            type Prefix = DummyPrefix;

            fn geometry(&self) -> Geometry {
                Geometry {
                    family: "mimo_v2",
                    vocab_size: VOCAB,
                    max_context: 64,
                    slots: 4,
                    prefill_rows: 16,
                    decode_rows: 16,
                }
            }
            fn library(&self) -> &'a cuteafd_ffi::NativeLibrary { self.library }
            fn profile(&self) -> &RefCell<[f64; 2]> { &self.profile }
            fn prefix_cache(&self, _: &PrefixArgs, _: usize) -> Result<(DummyPrefix, PrefixCache<HostCopyEngine<'a>>)> {
                let family = DummyPrefix;
                let cache = PrefixCache::new(
                    family.layout(),
                    PrefixConfig { entries: 0, mark_slots: 0, keep_logits: false, min_tokens: 0 },
                    None,
                )?;
                Ok((family, cache))
            }
            fn prepare(&self, job: NativeRequest, tokens: Vec<u32>) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
                let media = RequestMedia::new(Vec::new(), 16, tokens.len())?;
                let keys = MediaKeys::new(&tokens, VOCAB as u32, &[])?;
                Ok((Prompt { job, tokens, keys }, media, Vec::new()))
            }
            fn probe_features(&self, _: &Prompt, _: &mut RequestMedia, _: &mut EmbeddingCache, _: &Path) -> Result<()> { Ok(()) }
            fn coordinates(&self, _: &[u32], _: &NativeRequest, _: &RequestMedia) -> Result<()> { Ok(()) }
            fn placement(&self, pages: Vec<u32>, slot: i32) -> MimoPlacement {
                MimoPlacement { pages, ring: slot, context: None, len: 0, media: None }
            }
            fn bind_request(&self, _: &mut MimoPlacement, _: (), _: RequestMedia, _: &[u32], _: usize) -> Result<()> { Ok(()) }
            fn history(&self, _: &MimoPlacement) {}
            fn restore_draft(&self, _: &MimoPlacement, frontier: usize, tokens: &[u32], draft: &mut MimoDraftState) -> Result<()> {
                draft.mtp_mode = true;
                draft.restore_mtp(&tokens[..frontier]);
                draft.restored(frontier);
                Ok(())
            }
            fn require_live(&self) -> Result<()> { Ok(()) }
            fn prefill_device(&self, p: &mut MimoPlacement, tokens: &[u32], logit_rows: usize, _: &RefPagePool) -> Result<Option<DeviceLogits>> {
                p.len += tokens.len();
                Ok(if logit_rows > 0 {
                    Some(self.upload_rows(&[(self.row_logits)(p.ring as usize, p.len)])?)
                } else {
                    None
                })
            }
            fn verify_device(&self, seqs: &mut [(&mut MimoPlacement, &[u32])], _: bool, _: &RefPagePool) -> Result<Option<DeviceLogits>> {
                let mut rows_out = Vec::new();
                for (p, tokens) in seqs.iter_mut() {
                    let start = p.len;
                    for j in 0..tokens.len() {
                        rows_out.push((self.row_logits)(p.ring as usize, start + j + 1));
                    }
                    p.len += tokens.len();
                }
                Ok(Some(self.upload_rows(&rows_out)?))
            }
            fn score_device(&self, _: &mut [(&mut MimoPlacement, &[u32])], _: &RefPagePool) -> Result<Option<DeviceLogits>> { unreachable!() }
            fn verify_bucket_rows(&self, rows: usize, _: bool) -> usize { rows }
            fn verify_attention_trace(&self, _: &[Vec<usize>], _: usize) -> crate::shared::speculation_trace::Deferred {
                crate::shared::speculation_trace::Deferred::new(|| serde_json::Value::Null)
            }
            fn prefill_draft(&self, _: &MimoPlacement, start: usize, chunk: &[u32], _: Option<u32>, draft: &mut MimoDraftState) -> Result<()> {
                draft.append_mtp_prefill(start, chunk)?;
                draft.mtp_ready = true;
                Ok(())
            }
            fn draft(&self, seqs: &mut [DraftSeq<'_, MimoPlacement, MimoDraftState>], timing: &mut DraftTiming, _: &mut TokenSelector<'_>) -> Result<Vec<Vec<u32>>> {
                self.draft_rounds.set(self.draft_rounds.get() + 1);
                timing.steps += 1;
                Ok(seqs.iter().map(|s| {
                    let slot = s.placement.ring as usize;
                    let pos = s.placement.len;
                    assert!(s.seq.mtp_ready && s.seq.pending_rows() > 0);
                    (0..s.depth)
                        .map(|k| ((slot * 5 + (pos + k + 1) * 3) % (VOCAB - 1)) as u32)
                        .collect()
                }).collect())
            }
            fn draft_head_kind(&self) -> cuteafd_core::HeadScore { draft_score_source(false) }
            fn accept(&self, verified: &mut [Verified<'_, MimoPlacement, MimoDraftState, ()>], _: bool) -> Result<()> {
                for v in verified.iter_mut() {
                    if let Some((kept, next)) = v.kept {
                        v.placement.len = v.start + kept;
                        if v.neural && v.seq.mtp_mode {
                            // Drive production `MimoDraftState::commit_mtp_verified` on every accepted speculative step.
                            v.seq.commit_mtp_verified(v.start, v.rows, kept, next)?;
                            if kept > 1 {
                                self.multirow_commits.set(self.multirow_commits.get() + 1);
                            }
                        }
                    }
                }
                Ok(())
            }
            fn cancel(&self, _: &MimoPlacement) -> Result<()> { Ok(()) }
        }

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let head = Allocation::new(device, 32 * VOCAB * 4, crate::shared::memory::TEST)?;
        let snapshot = make_tokenizer()?;

        let run_c4 = |sampling: cuteafd_core::TargetSamplingParams, drafts_on: bool|
         -> Result<Vec<(Vec<u32>, usize, InferenceFinishReason)>> {
            let backend = ScriptedMimoBackend {
                library: &library,
                head: head.buffer,
                stream: stream.raw,
                profile: RefCell::new([0.0; 2]),
                row_logits,
                draft_rounds: Cell::new(0),
                multirow_commits: Cell::new(0),
            };
            // Note: free_slots pops from back (0..4 rev -> 0, 1, 2, 3 in admission order).
            let specs = [
                (12usize, false, 0usize, vec![EOS]),
                (10, true, 4, vec![EOS]),
                (10, false, 3, vec![EOS]),
                (10, false, 0, vec![EOS]),
            ];
            let (tx, mut rx) = tokio::sync::mpsc::channel(8);
            let mut receivers = Vec::new();
            for (max_tokens, ignore_eos, min_tokens, stop_token_ids) in specs {
                let (events, out_rx) = tokio::sync::mpsc::unbounded_channel();
                tx.try_send(NativeRequest {
                    prompt: "t2 t2 t2 t2".into(),
                    max_tokens,
                    sampling,
                    stop_token_ids,
                    ignore_eos,
                    min_tokens,
                    prefill_timing: None,
                    image_groups: Vec::new(),
                    prefix_cache_source: Default::default(),
                    finish_detail: Default::default(),
                    literal_spans: Vec::new(),
                    constraint: None,
                    images: Vec::new(),
                    media: Vec::new(),
                    audio: Vec::new(),
                    events,
                    usage: None,
                    probe: None,
                })?;
                receivers.push(out_rx);
            }
            drop(tx);

            let stats = Mutex::new(serde_json::Value::Null);
            let mut media = MediaAdmission::new(EmbeddingCache::new(0), crate::shared::qwen::Encoder::Off, 4);
            let mut length = DraftLength::default();
            if drafts_on {
                length.draft_length = Some(4);
            }
            let drafts_mode = if drafts_on { Drafts::Neural { depth: 4 } } else { Drafts::None };
            let prefix = PrefixArgs::sidecar_device_only(0);
            scheduler::schedule(
                &backend,
                snapshot.path(),
                &mut rx,
                &stats,
                4,
                drafts_mode,
                length,
                vec![EOS],
                DecodeShareArgs { decode_share: 0.2 },
                &prefix,
                crate::shared::loop_abort::LoopAbortConfig::default(),
                SelectPlacement::Host,
                &mut media,
                None,
                None,
                || Ok(()),
            )?;
            if drafts_on {
                assert!(backend.draft_rounds.get() > 0, "speculative run must invoke Backend::draft");
                assert!(backend.multirow_commits.get() > 0, "MTP must commit at least one drafted row beyond the anchor");
            }

            let mut results = Vec::with_capacity(4);
            for mut out_rx in receivers {
                let mut reason = None;
                let mut text = String::new();
                let mut counted_tokens = 0usize;
                while let Ok(chunk) = out_rx.try_recv() {
                    match chunk? {
                        InferenceChunk::Text { content, content_tokens } => {
                            text.push_str(&content);
                            counted_tokens += content_tokens;
                        }
                        InferenceChunk::Finish { finish_reason } => reason = Some(finish_reason),
                        _ => {}
                    }
                }
                let tokens: Vec<u32> = text
                    .split_whitespace()
                    .map(|s| s.strip_prefix('t').unwrap_or(s).parse::<u32>().unwrap())
                    .collect();
                assert!(!tokens.is_empty(), "every request must emit at least one visible token");
                results.push((tokens, counted_tokens, reason.expect("request must finish")));
            }
            Ok(results)
        };

        for (label, sampling) in [("greedy", cuteafd_core::TargetSamplingParams::greedy()), ("sampled", sampled)] {
            let off = run_c4(sampling, false)?;
            let on = run_c4(sampling, true)?;
            assert_eq!(on, off, "mimo_v2 C4 shared scheduler {label}: drafts ON != drafts OFF");
            // Slot 0 stopped cleanly on EOS at step 4 (4 visible non-EOS tokens + 1 silent stop token = 5).
            assert_eq!(on[0].2, InferenceFinishReason::Stop, "{label} slot 0 stop");
            assert_eq!(on[0].0.len(), 4, "{label} slot 0 emitted 4 visible tokens before EOS");
            assert_eq!(on[0].1, 5, "{label} slot 0 counted 4 visible + 1 stop token");
            assert!(!on[0].0.contains(&EOS));
            // Slot 1 masked out EOS at step 1 under ignore_eos=true via `push_sequence_isolated_with_stop`
            // and continued to max_tokens=10 with 10 non-EOS tokens.
            assert_eq!(on[1].2, InferenceFinishReason::Length, "{label} slot 1 ignore_eos -> Length");
            assert_eq!(on[1].0.len(), 10, "{label} slot 1 masked EOS and emitted 10 non-EOS tokens");
            assert_eq!(on[1].1, 10, "{label} slot 1 counted all 10 generated tokens");
            assert!(!on[1].0.contains(&EOS));
            // Slot 2 masked out early EOS at step 1 under min_tokens=3 and stopped at step 5 EOS
            // (5 visible non-EOS tokens + 1 silent stop token = 6).
            assert_eq!(on[2].2, InferenceFinishReason::Stop, "{label} slot 2 min_tokens -> Stop");
            assert_eq!(on[2].0.len(), 5, "{label} slot 2 masked early EOS and emitted 5 tokens before stop");
            assert_eq!(on[2].1, 6, "{label} slot 2 counted 5 visible + 1 stop token");
            assert!(!on[2].0.contains(&EOS));
            // Slot 3 ran to max_tokens=10 with no EOS.
            assert_eq!(on[3].2, InferenceFinishReason::Length, "{label} slot 3 Length");
            assert_eq!(on[3].0.len(), 10);
            assert_eq!(on[3].1, 10);
        }
        Ok(())
    }
}
