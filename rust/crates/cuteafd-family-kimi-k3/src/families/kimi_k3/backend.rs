//! Text-only target and opt-in native MLA adapter to the shared scheduler.
use super::{engine::Engine, prefix::{KimiPrefix, Placement}};
use crate::shared::{prefix::{HostCopyEngine, PrefixArgs, Toggle},
    qwen::scheduler::{self, Backend}, token_io::DeviceLogits};
use anyhow::{ensure, Result};
use cuteafd_api::openai::NativeRequest;
use cuteafd_engine::{media::{EncodeJob, EmbeddingCache, RequestMedia},
    prefix::{PrefixCache, PrefixConfig, PrefixFamily, RefPagePool}};
use std::{cell::{Cell, RefCell}, path::Path};

#[derive(Debug, Default)]
pub struct DraftState {
    anchor: Option<u32>,
    ready: bool,
    valid_from: usize,
    confidence: Vec<f32>,
}
impl scheduler::DraftState for DraftState {
    fn pending_rows(&self) -> usize { usize::from(self.ready && self.anchor.is_some()) }
    fn close(&mut self, token: u32) { self.anchor = Some(token); }
}

pub struct KimiBackend<'e, 'a> {
    media_enabled: bool,
    engine: &'e Engine<'a>,
    profile: RefCell<[f64; 2]>,
    geometry: scheduler::Geometry,
    steady_census: Cell<bool>,
    origins: RefCell<Vec<usize>>,
}

impl<'e, 'a> KimiBackend<'e, 'a> {
    pub fn with_media_enabled(mut self,enabled:bool)->Self {self.media_enabled=enabled;self}
    pub fn new(engine: &'e Engine<'a>) -> Result<Self> {
        Ok(Self { media_enabled:false,engine, profile: RefCell::new([0.0; 2]), geometry: engine.geometry()?,
            steady_census: Cell::new(false), origins: RefCell::new(vec![0; engine.geometry()?.slots]) })
    }
}

impl<'e, 'a> Backend<'a> for KimiBackend<'e, 'a> {
    type Placement = Placement;
    type Draft = DraftState;
    type History = ();
    type Coordinates = ();
    type Encoder = crate::shared::qwen::Encoder;
    type Meta = super::prefix::SnapshotMeta;
    type Prefix = KimiPrefix<'a>;

    fn geometry(&self) -> scheduler::Geometry {
        scheduler::Geometry { family: "kimi_k3", vocab_size: self.geometry.vocab_size,
            max_context: self.geometry.max_context, slots: self.geometry.slots,
            prefill_rows: self.geometry.prefill_rows, decode_rows: self.geometry.decode_rows }
    }
    fn message_starts(&self) -> &[&str] { &["<|open|>"] }
    fn user_header(&self) -> Option<(&str, &str)> { Some(crate::shared::prefix::KIMI_USER) }
    fn shared_start_by_default(&self) -> bool { true }
    fn library(&self) -> &'a cuteafd_ffi::NativeLibrary { self.engine.library() }
    fn profile(&self) -> &RefCell<[f64; 2]> { &self.profile }
    fn prefix_cache(&self, args: &PrefixArgs, _lanes: usize) -> Result<(Self::Prefix, PrefixCache<HostCopyEngine<'a>, Self::Meta>)> {
        ensure!(args.prefix_partial == Toggle::Off, "Kimi restores exact KDA/MLA snapshots only");
        let score_rows = self.geometry.decode_rows;
        let args = args.with_scoring(score_rows, self.geometry.prefill_rows, self.geometry.vocab_size)?;
        let family = self.engine.prefix_family()?;
        let layout = family.layout();
        let host = self.engine.host_prefix.clone().map(|config|
            HostCopyEngine::registered_retained(self.library(), family.snapshot_owners(), family.snapshot_retained()).map(|copy| (config, copy)))
            .transpose()?;
        let host_bytes = host.as_ref().map_or(0, |(config, _)| config.bytes);
        let config = PrefixConfig { entries: args.table_entries(&layout, family.slots()), mark_slots: family.slots(),
            keep_logits: true, min_tokens: args.prefix_cache_min_tokens };
        let cache = PrefixCache::new(layout, config, host)?;
        cuteafd_bench::context::set_kv((layout.pages * layout.page_rows) as u64, self.engine.max_pool_tokens_no_onboard, layout.pages as u64,
            &family.record_format().to_string(), host_bytes);
        Ok((family, cache))
    }
    fn prepare(&self, job: NativeRequest, tokens: Vec<u32>) -> Result<(scheduler::Prompt, RequestMedia, Vec<EncodeJob>)> {
        let snapshot=self.engine.target_view().snapshot();
        if job.media.is_empty() || job.probe.as_ref().is_some_and(|p|!p.spec.media.is_empty()) {
            return crate::shared::probe::still::prepare(job,tokens,self.geometry.vocab_size as u32,7168,self.geometry.max_context,snapshot,cuteafd_loader_io::media::ImageFamily::Kimi);
        }
        ensure!(self.media_enabled,"vision is disabled");
        let tokenizer=cuteafd_loader_io::cached_tokenizer(snapshot)?;
        let ids=tokenizer.added_token_ids(&["<|media_pad|>","<|media_end|>"]);
        ensure!(ids.len()==2,"Kimi image markers absent");
        let mut job=job;let mut groups=std::mem::take(&mut job.image_groups);
        ensure!(groups.len()==job.media.len(),"Kimi source groups absent");
        for group in &mut groups {
            let [w,h]=group.source;
            let prefix=tokenizer.encode_ids(&format!("<|media_begin|>image {w}x{h}<|media_content|>"))?;
            group.fragments=vec![cuteafd_loader_io::media::ImageFragment::Tokens(prefix),
                cuteafd_loader_io::media::ImageFragment::Features {image:0,placeholder:ids[0]},
                cuteafd_loader_io::media::ImageFragment::Tokens(vec![ids[1]])];
        }
        crate::shared::vision::still::Binding::prepare(job,tokens,self.geometry.vocab_size as u32,7168,
            self.geometry.max_context,ids[0],groups)
    }
    fn probe_features(&self, prompt: &scheduler::Prompt, media: &mut RequestMedia,
        cache: &mut EmbeddingCache, snapshot: &Path) -> Result<()> {
        if prompt.job.probe.as_ref().is_some_and(|p|p.spec.feature_scoring()) {
            crate::shared::probe::still::features(prompt, media, cache, snapshot, cuteafd_loader_io::media::ImageFamily::Kimi)?;
        }
        Ok(())
    }
    fn coordinates(&self, tokens: &[u32], job: &NativeRequest, media: &RequestMedia) -> Result<()> {
        if self.media_enabled && job.probe.as_ref().is_none_or(|p|p.spec.media.is_empty()) {
            ensure!(media.prompt_len()==tokens.len(),"Kimi image prompt extent");return Ok(());
        }
        let spans = crate::shared::probe::still::spans(job, tokens, self.geometry.vocab_size as u32,
            self.geometry.max_context, self.engine.target_view().snapshot(), cuteafd_loader_io::media::ImageFamily::Kimi)?;
        ensure!(spans == media.spans(), "Kimi probe media coordinates differ");
        Ok(())
    }
    fn placement(&self, units: Vec<u32>, slot: i32) -> Placement {
        Placement { media_spans: Vec::new(), units, slot: slot as usize, len: 0, state_len: 0 }
    }
    fn bind_request(&self, placement: &mut Placement, _coordinates: (), media: RequestMedia,
        _tokens: &[u32], resume: usize) -> Result<()> {
        self.engine.probe_media.borrow_mut().remove(&placement.slot);
        placement.media_spans=media.spans().to_vec();
        if !media.spans().is_empty() { self.engine.probe_media.borrow_mut().insert(placement.slot, media); }
        if let Some(draft) = self.engine.native_draft() {
            let (origin, end) = draft.frontier(placement.slot)?;
            ensure!(end == resume, "Kimi draft binding differs from prefix admission");
            self.origins.borrow_mut()[placement.slot] = origin;
        }
        Ok(())
    }
    fn history(&self, _placement: &Placement) {}
    fn restore_draft(&self, placement: &Placement, frontier: usize, _tokens: &[u32], seq: &mut DraftState) -> Result<()> {
        let draft = self.engine.native_draft().ok_or_else(|| anyhow::anyhow!("Kimi drafter was not admitted"))?;
        let (origin, end) = draft.frontier(placement.slot)?;
        ensure!(end == frontier, "Kimi draft restored frontier differs from target");
        seq.ready = end > origin;
        seq.valid_from = origin;
        Ok(())
    }
    fn needs_snapshot_filter(&self, neural: bool) -> bool { neural }
    fn snapshot_compatible(&self, saved: &Self::Meta, frontier: usize, neural: bool) -> bool {
        !neural || saved.draft == Some((0, frontier))
    }

    fn require_live(&self) -> Result<()> { self.engine.require_live() }
    fn log_table_stats(&self, _phase: &str) {}
    fn prefill_device(&self, placement: &mut Placement, tokens: &[u32], logit_rows: usize,
        pool: &RefPagePool) -> Result<Option<DeviceLogits>> {
        self.engine.step_device(cuteafd_ffi::expert_usage::UsagePhase::Prefill, &mut [(placement, tokens)], pool, logit_rows.max(1), true)
            .map(|logits| (logit_rows > 0).then_some(logits))
    }
    fn streamed_prefill_scoring(&self) -> bool { true }
    fn prefill_scoring(&self, placement: &mut Placement, tokens: &[u32], logit_rows: usize,
        position: usize, probe: &crate::shared::probe::ProbeRef, pool: &RefPagePool)
        -> Result<Option<crate::shared::probe::ScoreLogits>> {
        if logit_rows <= 1 {
            return Ok(self.prefill_device(placement, tokens, logit_rows, pool)?
                .map(crate::shared::probe::ScoreLogits::Device));
        }
        let rows = crate::shared::probe::ScoringRows { consumer: probe, position };
        self.engine.prefill_scoring(placement, tokens, logit_rows, pool, &mut |offset, logits| {
            rows.record(self.library(), offset, &logits)
        })?;
        Ok(Some(crate::shared::probe::ScoreLogits::Recorded))
    }
    fn packed_limits(&self) -> Option<crate::shared::prefill_packing::Limits> {
        // Paired prefill still owns one sequence across its metadata banks.
        if self.bms_pages() { return None; }
        self.engine.packed_limits().ok()
    }
    fn prefill_packed(&self, sequences: &mut [scheduler::PrefillSeq<'_, Placement, DraftState>],
        pool: &RefPagePool, on_logits: &mut dyn FnMut(usize, DeviceLogits)
            -> crate::shared::prefill_packing::MemberOutcome) -> Result<Vec<Result<()>>> {
        let segments = crate::shared::prefill_packing::plan(&sequences.iter()
            .map(|s| (s.start, s.tokens.len())).collect::<Vec<_>>(), &self.engine.packed_limits()?)?;
        let mut target = Vec::with_capacity(sequences.len());
        let mut drafts = Vec::with_capacity(sequences.len());
        for sequence in sequences {
            ensure!(sequence.placement.len == sequence.start, "Kimi packed member frontier differs");
            let slot = sequence.placement.slot;
            drafts.push((slot, sequence.next, sequence.neural, &mut *sequence.draft));
            target.push((&mut *sequence.placement, sequence.tokens));
        }
        self.engine.prefill_packed(&mut target, pool, &mut |i, logits| {
            let (slot, next, neural, state) = &mut drafts[i];
            if *neural {
                let draft = self.engine.native_draft().ok_or_else(|| anyhow::anyhow!("Kimi drafter not admitted"))?;
                let segment = segments[i];
                let rows = (0..segment.tap_rows).map(|offset| crate::shared::speculation::dflash::ContextRow {
                    tap_row: segment.tap_offset + offset, slot: *slot, position: segment.start + offset,
                }).collect::<Vec<_>>();
                draft.update(&rows)?;
                state.ready = true;
                state.valid_from = self.origins.borrow()[*slot];
                state.anchor = *next;
            }
            on_logits(i, logits)
        })
    }
    // Clamp each proposal at its own page end. Acceptance seals on the
    // owning rank streams, so there is no scheduler-wide sealer.
    fn bms_pages(&self) -> bool { self.engine.bms_pages() }

    fn verify_device(&self, sequences: &mut [(&mut Placement, &[u32])], speculative: bool,
        pool: &RefPagePool) -> Result<Option<DeviceLogits>> {
        let replay = !self.bms_pages();
        if speculative { return self.engine.verify_device(sequences, pool, replay).map(Some); }
        let rows = sequences.iter().map(|(_, tokens)| tokens.len()).sum();
        self.engine.step_device(cuteafd_ffi::expert_usage::UsagePhase::Decode, sequences, pool, rows, replay).map(Some)
    }
    fn score_device(&self, sequences: &mut [(&mut Placement, &[u32])], pool: &RefPagePool)
        -> Result<Option<DeviceLogits>> {
        let rows = sequences.iter().map(|(_, tokens)| tokens.len()).sum();
        // A plain live step with replay off (#838).
        self.engine.step_device(cuteafd_ffi::expert_usage::UsagePhase::Decode, sequences, pool, rows, false).map(Some)
    }
    fn verify_bucket_rows(&self, rows: usize, _speculative: bool) -> usize { rows }
    fn verify_attention_trace(&self, contexts: &[Vec<usize>], rows: usize) -> crate::shared::speculation_trace::Deferred {
        let contexts = contexts.to_vec();
        crate::shared::speculation_trace::Deferred::new(move || serde_json::json!({"kind":"kimi_owned_mla_tp2_kda", "rows":rows, "contexts":contexts}))
    }
    fn prefill_draft(&self, placement: &Placement, start: usize, chunk: &[u32], next: Option<u32>,
        seq: &mut DraftState) -> Result<()> {
        let draft = self.engine.native_draft().ok_or_else(|| anyhow::anyhow!("Kimi drafter was not admitted"))?;
        ensure!(!chunk.is_empty() && placement.state_len == start + chunk.len(),
            "Kimi draft prefill differs from committed target frontier");
        let rows = (0..chunk.len()).map(|tap_row| crate::shared::speculation::dflash::ContextRow {
            tap_row, slot: placement.slot, position: start + tap_row }).collect::<Vec<_>>();
        draft.update(&rows)?;
        seq.ready = true;
        seq.valid_from = self.origins.borrow()[placement.slot];
        seq.anchor = next;
        Ok(())
    }
    fn draft(&self, sequences: &mut [scheduler::DraftSeq<'_, Placement, DraftState>], timing: &mut scheduler::DraftTiming, _selector: &mut crate::shared::token_io::TokenSelector<'_>)
        -> Result<Vec<Vec<u32>>> {
        let draft = self.engine.native_draft().ok_or_else(|| anyhow::anyhow!("Kimi drafter was not admitted"))?;
        let started = std::time::Instant::now();
        let mut output = vec![Vec::new(); sequences.len()];
        for sequence in sequences.iter_mut() { sequence.seq.confidence.clear(); }
        let selected = sequences.iter().enumerate().filter(|(_, seq)| seq.depth > 0)
            .map(|(index, seq)| {
                ensure!(seq.seq.ready && seq.depth <= draft.drafts(), "Kimi draft continuation is cold or too wide");
                Ok((index, crate::shared::speculation::dflash::DraftSeq { slot: seq.placement.slot,
                    anchor: seq.seq.anchor.ok_or_else(|| anyhow::anyhow!("Kimi draft anchor absent"))?,
                    position: seq.placement.len, valid_from: seq.seq.valid_from }))
            }).collect::<Result<Vec<_>>>()?;
        for batch in selected.chunks(draft.max_batch_sequences()) {
            let rows = batch.iter().map(|(_, seq)| *seq).collect::<Vec<_>>();
            let proposals = draft.propose(&rows)?;
            ensure!(proposals.len() == batch.len(), "Kimi draft output count differs from batch");
            for ((index, _), proposal) in batch.iter().zip(proposals) {
                sequences[*index].seq.confidence = proposal.confidence;
                output[*index] = proposal.tokens.into_iter().take(sequences[*index].depth).collect();
            }
            timing.steps += 1;
        }
        timing.seconds += started.elapsed().as_secs_f64();
        Ok(output)
    }
    fn draft_head_kind(&self) -> cuteafd_core::HeadScore {
        self.engine.native_draft().map_or(cuteafd_core::HeadScore::None, |d| d.common().score_source())
    }
    fn configure_draft_scores(&self, traced: bool, scored: bool) {
        if let Some(d) = self.engine.native_draft() { d.common().configure_scores(traced, scored); }
    }
    fn draft_head<'d>(&self, draft: &'d DraftState) -> Option<&'d [f32]> { Some(&draft.confidence) }
    fn accept(&self, verified: &mut [scheduler::Verified<'_, Placement, DraftState, ()>], speculative: bool)
        -> Result<()> {
        if speculative {
            self.engine.accept_provisional(verified)?;
        } else {
            for sequence in verified.iter() {
                ensure!(sequence.placement.state_len == sequence.start + sequence.rows.len(),
                    "Kimi non-speculative state did not commit all input rows");
            }
        }
        if verified.iter().any(|sequence| sequence.neural) {
            let drafter = self.engine.native_draft().ok_or_else(|| anyhow::anyhow!("Kimi drafter was not admitted"))?;
            let mut context = Vec::new();
            for sequence in verified.iter_mut() {
                let Some((keep, after)) = sequence.neural_kept() else { continue; };
                ensure!(keep > 0 && keep <= sequence.rows.len()
                    && sequence.placement.state_len == sequence.start + keep,
                    "Kimi draft accept differs from exact committed target state");
                if !sequence.seq.ready {
                    // Admission already bound cold(P) and reserved this request's growth.
                    // Do not reset again: that would release its upfront live credits.
                    let (origin, end) = drafter.frontier(sequence.placement.slot)?;
                    ensure!(origin == sequence.start && end == sequence.start,
                        "Kimi cold draft continuation differs from admitted frontier");
                    sequence.seq.valid_from = origin;
                }
                context.extend((0..keep).map(|offset| crate::shared::speculation::dflash::ContextRow {
                    tap_row: sequence.first_row + offset, slot: sequence.placement.slot,
                    position: sequence.start + offset }));
                sequence.seq.ready = true;
                sequence.seq.anchor = Some(after);
            }
            drafter.update(&context)?;
        }
        // Shared token selection completed the producing stream before accept.
        // Record one steady census, never a per-step sampler or a compute drain.
        if !self.steady_census.replace(true) {
            let devices = self.engine.devices();
            crate::shared::inventory::RuntimeInventory::measure(self.library(), &devices,
                crate::shared::inventory::InventoryPhase::PostLoad, |_| Ok(()))?
                .record("kimi_k3-serving-steady", &[]);
        }
        Ok(())
    }
    fn cancel(&self, placement: &Placement) -> Result<()> {
        self.engine.cancel_provisional(placement)?;
        self.engine.probe_media.borrow_mut().remove(&placement.slot);
        if let Some(draft) = self.engine.native_draft() { draft.discard(placement.slot)?; }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::qwen::scheduler::DraftState as _;
    use anyhow::Context;

    /// #838: scored decode steps differ from a plain live step only in the replay flag.
    #[test]
    fn decode_scoring_is_a_plain_decode_step_without_replay() {
        let source = include_str!("backend.rs").split_once("mod tests {").unwrap().0;
        let body = |name: &str, next: &str| source.split_once(name).unwrap().1.split_once(next).unwrap().0;
        let score = body("    fn score_device(", "    fn verify_bucket_rows(");
        let live = body("    fn verify_device(", "    fn score_device(");
        let step = "step_device(cuteafd_ffi::expert_usage::UsagePhase::Decode, sequences, pool, rows, ";
        assert!(score.contains(&format!("{step}false)")) && live.contains(&format!("{step}replay)")));
        assert!(live.contains("let replay = !self.bms_pages();"));
        assert!(!score.contains("Prefill"));
        assert!(body("    fn prefill_device(", "    fn streamed_prefill_scoring(").contains("UsagePhase::Prefill"));
    }

    struct LiveMember {
        logits: Vec<Vec<f32>>,
        state: String,
        draft: crate::shared::speculation::dflash::MlaReadback,
    }

    fn live_arm(backend: &KimiBackend<'_, '_>, pool: &mut RefPagePool, prompts: &[Vec<u32>],
        packed: bool, cancelled: bool) -> Result<Vec<LiveMember>> {
        use cuteafd_engine::prefix::PrefixFamily;
        let family = backend.engine.prefix_family()?;
        let starts = [0, 3, 7];
        let mut placements = prompts.iter().enumerate().map(|(slot, prompt)| {
            let mut placement = Placement { media_spans: Vec::new(), units: pool.alloc((prompt.len() + 1).div_ceil(64))?,
                slot, len: 0, state_len: 0 };
            family.bind(&mut placement).map_err(|error| anyhow::anyhow!(error.to_string()))?;
            family.admit_draft_pages(&mut placement, prompt.len() + 1)
                .map_err(|error| anyhow::anyhow!(error.to_string()))?;
            Ok(placement)
        }).collect::<Result<Vec<_>>>()?;
        let mut states = (0..prompts.len()).map(|_| DraftState::default()).collect::<Vec<_>>();
        for i in 0..prompts.len() {
            if starts[i] > 0 {
                backend.prefill_device(&mut placements[i], &prompts[i][..starts[i]], 1, pool)?;
                backend.prefill_draft(&placements[i], 0, &prompts[i][..starts[i]], Some(prompts[i][starts[i]]), &mut states[i])?;
            }
        }
        let mut logits = vec![Vec::new(); prompts.len()];
        if packed {
            let mut members = placements.iter_mut().zip(&mut states).enumerate().map(|(i, (placement, draft))|
                scheduler::PrefillSeq { placement, tokens: &prompts[i][starts[i]..], start: starts[i],
                    next: Some(42), draft, neural: true }).collect::<Vec<_>>();
            let outcomes = backend.prefill_packed(&mut members, pool, &mut |i, row| {
                logits[i].push(row.row_host(backend.library(), 0)?);
                Ok(if cancelled && i == 1 { Err(anyhow::anyhow!("test client cancelled")) } else { Ok(()) })
            })?;
            for (i, result) in outcomes.into_iter().enumerate() {
                ensure!(result.is_err() == (cancelled && i == 1), "Kimi packed cancellation escaped member {i}");
            }
        } else {
            for i in 0..prompts.len() {
                let chunk = &prompts[i][starts[i]..];
                let row = backend.prefill_device(&mut placements[i], chunk, 1, pool)?.context("Kimi native head")?;
                logits[i].push(row.row_host(backend.library(), 0)?);
                backend.prefill_draft(&placements[i], starts[i], chunk, Some(42), &mut states[i])?;
            }
        }
        // Identical teacher-forced continuation exposes corrupted recurrent/KV history.
        for i in 0..prompts.len() {
            let start = placements[i].len;
            let row = backend.prefill_device(&mut placements[i], &[42], 1, pool)?.context("Kimi continuation head")?;
            logits[i].push(row.row_host(backend.library(), 0)?);
            backend.prefill_draft(&placements[i], start, &[42], Some(43), &mut states[i])?;
        }
        let draft = backend.engine.native_draft().context("native packing gate requires DFlash2")?;
        draft.drain()?;
        let mut output = Vec::new();
        for (i, placement) in placements.iter_mut().enumerate() {
            ensure!(states[i].ready && states[i].anchor == Some(43)
                && draft.frontier(i)? == (0, placement.len), "Kimi packed draft member frontier {i}");
            output.push(LiveMember { logits: std::mem::take(&mut logits[i]),
                state: family.live_digest(placement)?, draft: draft.readback(i, 0)? });
            family.discard(placement).map_err(|error| anyhow::anyhow!(error.to_string()))?;
            pool.release(&placement.units);
        }
        Ok(output)
    }

    fn live_prefix_restores(backend: &KimiBackend<'_, '_>, source: &[u32]) -> Result<()> {
        use cuteafd_engine::prefix::{After, SnapshotKind};
        use cuteafd_hostcache::{config::Config, copy::{CopyEngine, Stream as CopyStream}};
        let family = backend.engine.prefix_family()?;
        let layout = family.layout();
        let draft = backend.engine.native_draft().context("live prefix gate requires DFlash2")?;
        let tokens = (0..131).map(|i| source[i % source.len()]).collect::<Vec<_>>();
        let build = |slot| move |units| Placement { media_spans: Vec::new(), units, slot, len: 0, state_len: 0 };
        let chunk = layout.mark_bytes.max(layout.page_bytes) as u64;
        let copy = HostCopyEngine::registered_retained(backend.library(), family.snapshot_owners(), family.snapshot_retained())?;
        let mut cache = PrefixCache::new(layout, PrefixConfig {
            entries: 4, mark_slots: family.slots(), keep_logits: true, min_tokens: 1,
        }, Some((Config { bytes: chunk * 12, chunk_bytes: chunk, min_tokens: 1,
            ..Default::default() }, copy)))?;
        let cold = cache.admit(&family, &tokens[..130], tokens.len(), false, build(0))?;
        ensure!(cold.resume == 0 && cold.source.is_none(), "Kimi prefix gate did not start cold");
        let mut original = cold.placement;
        let mut state = DraftState::default();
        let mut snapshots = Vec::new();
        for (end, kind) in [(65, SnapshotKind::Prompt), (130, SnapshotKind::Turn)] {
            let start = original.len;
            let logits = backend.prefill_device(&mut original, &tokens[start..end], 1, cache.pool())?
                .context("Kimi snapshot logits missing")?.row_host(backend.library(), 0)?;
            backend.prefill_draft(&original, start, &tokens[start..end], Some(tokens[end]), &mut state)?;
            let expected = family.live_digest(&original)?;
            let expected_draft = draft.readback(0, 0)?;
            ensure!(cache.capture(&family, kind, &tokens[..end], &original, After::from_logits(&logits, true))?,
                "Kimi live {kind:?} snapshot was not retained");
            cache.host_engine_mut().context("Kimi host tier missing")?.synchronize(CopyStream::Store)?;
            cache.tick();
            let next = backend.prefill_device(&mut original, &tokens[end..end + 1], 1, cache.pool())?
                .context("Kimi cold continuation logits missing")?.row_host(backend.library(), 0)?;
            backend.prefill_draft(&original, end, &tokens[end..end + 1], Some(43), &mut state)?;
            let next_state = family.live_digest(&original)?;
            let next_draft = draft.readback(0, 0)?;
            snapshots.push((end, kind, expected, expected_draft, next, next_state, next_draft));
        }
        family.discard(&mut original).map_err(|error| anyhow::anyhow!(error.to_string()))?;
        cache.release(&family, &original.units)?;
        cache.clear(&family)?;

        for (end, kind, expected, expected_draft, next, next_state, next_draft) in snapshots {
            let hit = cache.admit(&family, &tokens[..end + 1], end + 1, false, build(1))?;
            ensure!(hit.resume == end && hit.source.as_ref().is_some_and(|hit| hit.host && hit.kind == kind),
                "Kimi live {kind:?} did not restore the deepest exact host frontier {end}");
            let mut restored = hit.placement;
            ensure!(family.live_digest(&restored)? == expected && draft.readback(1, 0)? == expected_draft,
                "Kimi live {kind:?} target/draft restored bytes differ at {end}");
            let actual = backend.prefill_device(&mut restored, &tokens[end..end + 1], 1, cache.pool())?
                .context("Kimi restored continuation logits missing")?.row_host(backend.library(), 0)?;
            let mut restored_state = DraftState::default();
            backend.prefill_draft(&restored, end, &tokens[end..end + 1], Some(43), &mut restored_state)?;
            ensure!(actual == next && family.live_digest(&restored)? == next_state && draft.readback(1, 0)? == next_draft,
                "Kimi live {kind:?} append differs from cold state/logits at {end}");
            // A second restore after appending must still see the immutable partial tail.
            let again = cache.admit(&family, &tokens[..end], end + 1, false, build(2))?;
            ensure!(again.resume == end && family.live_digest(&again.placement)? == expected
                && draft.readback(2, 0)? == expected_draft, "Kimi live {kind:?} append mutated retained snapshot");
            let mut again = again.placement;
            family.discard(&mut again).map_err(|error| anyhow::anyhow!(error.to_string()))?;
            cache.release(&family, &again.units)?;
            family.discard(&mut restored).map_err(|error| anyhow::anyhow!(error.to_string()))?;
            cache.release(&family, &restored.units)?;
            cache.clear(&family)?;
            family.drain().map_err(|error| anyhow::anyhow!(error.to_string()))?;
            println!("Kimi live exact prefix PASS: kind={kind:?} rows={end} host=true target+draft+append bytes identical");
        }
        Ok(())
    }

    fn live_logits_score(reference: &[Vec<f32>], actual: &[Vec<f32>]) -> Result<(f64, f64)> {
        ensure!(!reference.is_empty() && reference.len() == actual.len(), "Kimi packed score rows");
        let (mut kl, mut matches) = (0.0, 0usize);
        for (reference, actual) in reference.iter().zip(actual) {
            ensure!(!reference.is_empty() && reference.len() == actual.len()
                && reference.iter().chain(actual).all(|v| v.is_finite()), "Kimi packed logits invalid");
            let log_probs = |row: &[f32]| {
                let peak = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let norm = row.iter().map(|v| (f64::from(*v) - peak).exp()).sum::<f64>().ln() + peak;
                row.iter().map(|v| f64::from(*v) - norm).collect::<Vec<_>>()
            };
            let p = log_probs(reference);
            let q = log_probs(actual);
            kl += p.iter().zip(q).map(|(p, q)| p.exp() * (p - q)).sum::<f64>();
            let top = |row: &[f32]| row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            matches += usize::from(top(reference) == top(actual));
        }
        Ok((kl / reference.len() as f64, matches as f64 / reference.len() as f64))
    }

    fn live_golden_packed(backend: &KimiBackend<'_, '_>, pool: &mut RefPagePool) -> Result<()> {
        use cuteafd_api::openai::probe::{Probe, ProbeSpec};
        use cuteafd_bench::fidelity_dataset;
        use cuteafd_engine::prefix::PrefixFamily;
        use sha2::{Digest, Sha256};
        let root = std::path::PathBuf::from(std::env::var("CUTEAFD_KIMI_PACK_GATE_GOLDEN")?);
        let bytes = std::fs::read(root.join("manifest.json"))?;
        ensure!(format!("{:x}", Sha256::digest(&bytes)) == fidelity_dataset::KIMI_K3_MANIFEST_SHA256,
            "Kimi packing golden manifest differs from immutable publication");
        let manifest: serde_json::Value = serde_json::from_slice(&bytes)?;
        ensure!(manifest["config"] == fidelity_dataset::KIMI_K3_CONFIG && manifest["vocab"] == 163840,
            "Kimi packing golden identity differs");
        let reference = fidelity_dataset::load(&root, &manifest)?;
        let windows = ["d00", "d01", "e00"].into_iter().map(|id| {
            let mut window = reference.windows.iter().find(|w| w.id == id)
                .with_context(|| format!("Kimi packing golden lacks {id}"))?.clone();
            window.positions.retain(|p| window.roles.get(p.pos).is_some_and(|role| role == "gen"));
            ensure!(window.positions.len() == 512 && window.media.is_empty()
                && window.positions.windows(2).all(|pair| pair[1].pos == pair[0].pos + 1),
                "Kimi packing golden needs 512 contiguous genuine generated rows per member");
            Ok(window)
        }).collect::<Result<Vec<_>>>()?;
        let family = backend.engine.prefix_family()?;
        let mut arms = Vec::new();
        for packed in [false, true] {
            let mut placements = windows.iter().enumerate().map(|(slot, window)| {
                let end = window.positions.last().context("Kimi packing golden empty")?.pos;
                let mut placement = Placement { media_spans: Vec::new(), units: pool.alloc(end.div_ceil(64))?, slot, len: 0, state_len: 0 };
                family.bind(&mut placement).map_err(|e| anyhow::anyhow!(e.to_string()))?;
                family.admit_draft_pages(&mut placement, end).map_err(|e| anyhow::anyhow!(e.to_string()))?;
                Ok(placement)
            }).collect::<Result<Vec<_>>>()?;
            let mut states = (0..windows.len()).map(|_| DraftState::default()).collect::<Vec<_>>();
            let probes = windows.iter().map(|window| {
                let probe = Probe::new(ProbeSpec { score_positions: Some(window.positions.iter().map(|p| p.pos).collect()),
                    want: window.want(), ..Default::default() });
                probe.admitted("kimi_k3", &window.tokens, 0);
                probe
            }).collect::<Vec<_>>();
            for (i, first_rows) in [29, 33, 35].into_iter().enumerate() {
                let end = windows[i].positions[0].pos.checked_sub(first_rows).context("Kimi golden prefix too short")?;
                while placements[i].len < end {
                    let start = placements[i].len;
                    let next = (start + backend.engine.packed_limits()?.chunk_rows).min(end);
                    let chunk = &windows[i].tokens[start..next];
                    backend.prefill_device(&mut placements[i], chunk, 1, pool)?;
                    backend.prefill_draft(&placements[i], start, chunk, Some(windows[i].tokens[next]), &mut states[i])?;
                }
            }
            // Score all 512 genuine rows per member. Identical 32-row chunks
            // retain short-member routing while giving the pooled bar resolution.
            for scored_end in std::iter::once(1).chain((33..512).step_by(32)).chain(std::iter::once(512)) {
                let mut sequences = placements.iter_mut().zip(&mut states).enumerate().map(|(i, (placement, draft))| {
                    let end = windows[i].positions[scored_end - 1].pos;
                    let start = placement.len;
                    scheduler::PrefillSeq { placement, tokens: &windows[i].tokens[start..end], start,
                        next: Some(windows[i].tokens[end]), draft, neural: true }
                }).collect::<Vec<_>>();
                ensure!(sequences.iter().map(|s| s.tokens.len()).sum::<usize>() > 64,
                    "Kimi golden pack must cross the total-row arithmetic boundary");
                if packed {
                    let segments = crate::shared::prefill_packing::plan(&sequences.iter()
                        .map(|s| (s.start, s.tokens.len())).collect::<Vec<_>>(), &backend.engine.packed_limits()?)?;
                    let starts = sequences.iter().map(|s| s.start).collect::<Vec<_>>();
                    let mut target = sequences.iter_mut().map(|s| (&mut *s.placement, s.tokens)).collect::<Vec<_>>();
                    let outcomes = backend.engine.prefill_packed_all_rows(&mut target, pool, &mut |i, offset, rows| {
                        for row in 0..rows.rows {
                            let position = starts[i] + offset + row + 1;
                            if windows[i].positions.binary_search_by_key(&position, |p| p.pos).is_ok() {
                                probes[i].row(position, &rows.row_host(backend.library(), row)?);
                            }
                        }
                        Ok(Ok(()))
                    })?;
                    for outcome in outcomes { outcome?; }
                    for (i, sequence) in sequences.iter_mut().enumerate() {
                        let segment = segments[i];
                        let rows = (0..segment.tap_rows).map(|offset| crate::shared::speculation::dflash::ContextRow {
                            tap_row: segment.tap_offset + offset, slot: sequence.placement.slot,
                            position: segment.start + offset }).collect::<Vec<_>>();
                        backend.engine.native_draft().context("Kimi golden drafter")?.update(&rows)?;
                        sequence.draft.ready = true;
                        sequence.draft.valid_from = backend.origins.borrow()[sequence.placement.slot];
                        sequence.draft.anchor = sequence.next;
                    }
                } else {
                    for (i, sequence) in sequences.iter_mut().enumerate() {
                        let count = sequence.tokens.len();
                        let rows = backend.prefill_device(sequence.placement, sequence.tokens, count, pool)?
                            .context("Kimi original-golden singleton head")?;
                        let first = sequence.start + sequence.tokens.len() - count + 1;
                        for row in 0..count {
                            let position = first + row;
                            if windows[i].positions.binary_search_by_key(&position, |p| p.pos).is_ok() {
                                probes[i].row(position, &rows.row_host(backend.library(), row)?);
                            }
                        }
                        backend.prefill_draft(sequence.placement, sequence.start, sequence.tokens,
                            sequence.next, sequence.draft)?;
                    }
                }
            }
            let mut scores = Vec::new();
            for (i, window) in windows.iter().enumerate() {
                let score = window.score(&probes[i].record().rows);
                println!("Kimi original golden packed={packed} member {i} {}: rows={} missing={} nonfinite={} KL={:.8} top1={:.4}",
                    window.id, score.positions, score.missing, score.non_finite, score.kl, score.top1);
                ensure!(score.positions == window.positions.len() && score.missing == 0 && score.non_finite == 0,
                    "Kimi original-golden member {i} coverage differs");
                scores.push(score);
                family.drain().map_err(|e| anyhow::anyhow!(e.to_string()))?;
                family.discard(&mut placements[i]).map_err(|e| anyhow::anyhow!(e.to_string()))?;
                pool.release(&placements[i].units);
            }
            arms.push(scores);
        }
        for (i, (alone, packed)) in arms[0].iter().zip(&arms[1]).enumerate() {
            let delta_kl = packed.kl - alone.kl;
            let delta_top1 = packed.top1 - alone.top1;
            println!("Kimi member {i} packing drift (informational): delta_KL={delta_kl:.8} delta_top1={delta_top1:.4}");
        }
        let pooled = arms.iter().map(|scores| cuteafd_bench::reference::Fidelity::from_records(scores.iter()
            .flat_map(|score| score.records.iter().cloned()).collect())).collect::<Vec<_>>();
        let delta_kl = pooled[1].kl - pooled[0].kl;
        let delta_top1 = pooled[1].top1 - pooled[0].top1;
        println!("Kimi packed pooled original golden: rows={} KL={:.8} top1={:.4} delta_KL={delta_kl:.8} delta_top1={delta_top1:.4}",
            pooled[1].positions, pooled[1].kl, pooled[1].top1);
        ensure!(delta_kl <= 0.005 && delta_top1 >= -0.01,
            "Kimi packed pooled fidelity regresses against matched singleton controls");
        Ok(())
    }

    #[test]
    #[ignore = "requires one RTX GPU and sealed CUTEAFD_NATIVE_LIB/CUTEAFD_PROGRAM_MANIFEST"]
    fn live_router_row_total_discriminator() -> Result<()> {
        use crate::shared::memory::device::{Allocation, Device, Stream};
        // SAFETY: explicit sealed library; allocations and stream drop before it.
        let library = unsafe { cuteafd_ffi::NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let device = Device { library: &library, id: 0 };
        library.cuda_set_device(0)?;
        let manifest = std::path::PathBuf::from(std::env::var("CUTEAFD_PROGRAM_MANIFEST")?);
        let programs = library.programs()?.with_manifest(&manifest)?;
        let program = programs.program("kimik3_router_scores", &["x", "w", "logits"])?;
        let input = Allocation::new(device, 128 * 7168 * 2, crate::shared::memory::TEST)?;
        let weights = Allocation::new(device, 896 * 7168 * 2, crate::shared::memory::TEST)?;
        let output = Allocation::new(device, 128 * 896 * 4, crate::shared::memory::TEST)?;
        let stream = Stream::new(device)?;
        let mut seed = 0x517cc1b727220a95u64;
        let mut bf16 = |elements: usize| -> Vec<u8> {
            (0..elements).flat_map(|_| {
                seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
                let value = ((seed >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * 0.125;
                ((value.to_bits() >> 16) as u16).to_ne_bytes()
            }).collect()
        };
        library.copy_h2d(input.buffer, &bf16(128 * 7168))?;
        library.copy_h2d(weights.buffer, &bf16(896 * 7168))?;
        let mut arms = Vec::new();
        for rows in [19, 64, 96] {
            // SAFETY: sealed program pointer/scalar contract, retained disjoint
            // dense planes sized for 128 rows; drain precedes readback and reuse.
            unsafe { program.launch(&[input.buffer.ptr, weights.buffer.ptr, output.buffer.ptr],
                &[cuteafd_ffi::programs::Scalar::I32(rows)], stream.raw)?; }
            stream.drain()?;
            let mut bytes = vec![0; 128 * 896 * 4];
            library.copy_d2h_quiescent(&mut bytes, output.buffer)?;
            arms.push(bytes[..19 * 896 * 4].to_vec());
        }
        for (i, rows) in [64, 96].into_iter().enumerate() {
            let mut changed = 0;
            let mut max_diff = 0.0f32;
            for (a, b) in arms[0].chunks_exact(4).zip(arms[i + 1].chunks_exact(4)) {
                let a = f32::from_ne_bytes(a.try_into()?);
                let b = f32::from_ne_bytes(b.try_into()?);
                ensure!(a.is_finite() && b.is_finite(), "Kimi router discriminator nonfinite logits");
                changed += usize::from(a.to_bits() != b.to_bits());
                max_diff = max_diff.max((a - b).abs());
            }
            println!("Kimi router-only same first19 rows: total19 vs total{rows} changed_logits={changed}/{} max_abs_diff={max_diff:.10} byte_identical={}",
                19 * 896, arms[0] == arms[i + 1]);
        }

        // Gate the production path independently of the raw program above.
        // Compare every active row (including the second group) to a singleton.
        let router = cuteafd_ffi::KimiRouter::load(&programs)?;
        let bias = Allocation::new(device, 896 * 4, crate::shared::memory::TEST)?;
        library.copy_h2d(bias.buffer, &bf16(896).chunks_exact(2)
            .flat_map(|b| ((u16::from_ne_bytes([b[0], b[1]]) as u32) << 16).to_ne_bytes())
            .collect::<Vec<_>>())?;
        let ids = Allocation::new(device, 128 * 16 * 4, crate::shared::memory::TEST)?;
        let scores = Allocation::new(device, 128 * 16 * 4, crate::shared::memory::TEST)?;
        let run = |width: usize, singletons: bool| -> Result<Vec<Vec<u8>>> {
            let planes = [(output.buffer, 896 * 4), (ids.buffer, 16 * 4), (scores.buffer, 16 * 4)];
            for (plane, stride) in planes {
                library.copy_h2d(plane, &vec![0xff; 128 * stride])?;
            }
            let count = if singletons { 1 } else { width };
            for start in (0..width).step_by(count) {
                let slice = |b: cuteafd_ffi::CuteafdDeviceBuffer, stride: usize| cuteafd_ffi::CuteafdDeviceBuffer {
                    ptr: b.ptr.wrapping_byte_add(start * stride), bytes: count * stride, ..b
                };
                router.launch(cuteafd_ffi::expert_usage::UsagePhase::Decode, count, slice(input.buffer, 7168 * 2), weights.buffer, bias.buffer,
                    slice(output.buffer, 896 * 4), cuteafd_ffi::KimiRoutes {
                        ids: slice(ids.buffer, 16 * 4), weights: slice(scores.buffer, 16 * 4),
                    }, stream.raw)?;
            }
            stream.drain()?;
            planes.into_iter().map(|(plane, stride)| {
                let mut bytes = vec![0; 128 * stride];
                library.copy_d2h_quiescent(&mut bytes, plane)?;
                ensure!(bytes[width * stride..].iter().all(|&x| x == 0xff), "router wrote past row {width}");
                bytes.truncate(width * stride);
                Ok(bytes)
            }).collect()
        };
        let scalar = run(128, true)?;
        for width in [1, 19, 63, 64, 65, 96, 127, 128] {
            for ((name, expected), got) in ["sigmoid", "ids", "weights"].into_iter()
                .zip(&scalar).zip(run(width, false)?) {
                ensure!(got == expected[..got.len()], "router {name} changed at width {width}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires two RTX GPUs, six live Spark workers, DFlash2, CUTEAFD_KIMI_PACK_GATE_ARGS JSON serve-kimi argv, CUTEAFD_KIMI_PACK_GATE_TOKENS JSON token IDs and CUTEAFD_KIMI_PACK_GATE_GOLDEN immutable reference directory"]
    fn live_packed_prefill_matches_singletons_with_private_dflash() -> Result<()> {
        use anyhow::Context;
        use clap::Parser;
        use cuteafd_engine::prefix::PrefixFamily;
        use std::sync::Arc;
        let argv: Vec<String> = serde_json::from_str(&std::env::var("CUTEAFD_KIMI_PACK_GATE_ARGS")?)?;
        let crate::cli::Commands::ServeKimi(args) = crate::cli::Cli::try_parse_from(argv)?.command else {
            anyhow::bail!("packing gate needs serve-kimi arguments");
        };
        ensure!((1..=8).contains(&args.peers.len()) && args.max_sequences >= 3, "Kimi native packing gate needs 1..8 peers and three slots");
        let source: Vec<u32> = serde_json::from_str(&std::env::var("CUTEAFD_KIMI_PACK_GATE_TOKENS")?)?;
        ensure!(!source.is_empty(), "Kimi packing gate token panel empty");
        cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::KIMI_K3)
            .map_err(|_| anyhow::anyhow!("native packing gate requires isolated process"))?;
        let view = args.attention.selected_view.clone().map(Ok)
            .unwrap_or_else(|| args.attention.select(&args.snapshot))?;
        args.attention.validate_view(&view)?;
        let checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(cuteafd_loader_kimi_k3::FAMILIES, &view, false, false)?;
        super::super::startup::preflight(&checkpoint, &args.manifest, &args.native_lib)?;
        // SAFETY: explicit installed native library; every borrower drops before it.
        let library = Arc::new(unsafe { cuteafd_ffi::NativeLibrary::load(&args.native_lib)? });
        let programs = library.programs()?.with_manifest(&args.manifest)?;
        let cfg = cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiK3Config::from_hf(&checkpoint.config)?;
        let prefill = args.prefill()?;
        let peer = args.split_device.context("two-GPU packing gate requires --split-device")?;
        let loaded = super::super::startup::load(&library, &programs, &checkpoint, &cfg, &cfg,
            super::super::startup::Options { token_select: args.token_io.token_select, media: None, role: super::super::startup::Role::Serve, expert_usage: false, expert_usage_reader: Default::default(), cache_format: args.kv_cache, devices: [args.device, peer],
                attention: cuteafd_loader_placement::placement::attention::parse(&args.attention_placement).map_err(anyhow::Error::msg)?,
                native_lib: &args.native_lib, manifest: &args.manifest, peers: args.peers.clone(), rtx_expert_layers: args.rtx_expert_layers,
                rows: usize::try_from(prefill.span_rows)?,
                waves: usize::try_from(prefill.waves)?, prefill_rows: Some(usize::try_from(prefill.unit_rows)?),
                context: cuteafd_loader_placement::placement::planner::Context::resolve(args.max_context.unwrap_or(cuteafd_loader_kimi_k3::families::kimi_k3::COMPILED_CONTEXT) as u64, args.max_context.map(|n| n as u64)), slots: usize::from(args.max_sequences), marks: crate::families::kimi_k3::startup::Marks::Fixed(1),
                max_context: args.max_context.unwrap_or(cuteafd_loader_kimi_k3::families::kimi_k3::COMPILED_CONTEXT),
                pool_tokens: args.pool_tokens, graphs: true, decode_graphs: args.decode_graphs, decode_graph_buckets: args.decode_graph_buckets, ffn_mode: cuteafd_ffi::KimiFfnMode::default(),
                hosted_layers: None, draft: Some(super::super::draft::Options {
                    snapshot: args.draft.clone().context("native packing gate requires --draft")?,
                    fp8: args.draft_fp8, tp2_dflash: args.tp2_dflash, cache_format: args.kv_cache, context_window: args.draft_length.draft_context_window, draft_kv_cache: args.draft_kv_cache }), verify_rows: 0, decode_rows: 64, prefix: Some(&args.prefix),
                prove_serve_admission: false })?;
        let engine = &loaded.engine;
        let backend = KimiBackend::new(engine)?;
        library.cuda_set_device(peer)?;
        let mut pool = super::super::prefix::diagnostic_pool(engine.prefix_family()?.layout());
        if std::env::var("CUTEAFD_KIMI_PACK_GATE_ROUTE64").as_deref() == Ok("1") {
            // live_arm prefills private prefixes of 0/3/7 rows, leaving 64
            // total packed rows; both arms therefore stay on the skinny route.
            let prompts = [19, 24, 31].iter().enumerate().map(|(i, &len)|
                (0..len).map(|j| source[(i * 97 + j) % source.len()]).collect::<Vec<_>>()).collect::<Vec<_>>();
            engine.configure_packing(crate::shared::prefill_packing::PackingMode::Unrestricted)?;
            let alone = live_arm(&backend, &mut pool, &prompts, false, false)?;
            let packed = live_arm(&backend, &mut pool, &prompts, true, false)?;
            for i in 0..prompts.len() {
                println!("Kimi route64 discriminator member {i}: packed_rows=64 logits_bytes_equal={} target_bytes_equal={} draft_bytes_equal={}",
                    alone[i].logits == packed[i].logits, alone[i].state == packed[i].state,
                    alone[i].draft == packed[i].draft);
            }
            for i in 0..prompts.len() {
                ensure!(alone[i].logits == packed[i].logits && alone[i].state == packed[i].state
                    && alone[i].draft == packed[i].draft,
                    "Kimi route64 singleton/packed bytes differ for member {i}");
            }
            return Ok(());
        }
        let prompts = [29, 68, 134].iter().enumerate().map(|(i, &len)|
            (0..len).map(|j| source[(i * 97 + j) % source.len()]).collect::<Vec<_>>()).collect::<Vec<_>>();
        engine.configure_packing(crate::shared::prefill_packing::PackingMode::Exact)?;
        let alone = live_arm(&backend, &mut pool, &prompts, false, false)?;
        let exact = live_arm(&backend, &mut pool, &prompts, false, false)?;
        for i in 0..prompts.len() {
            ensure!(alone[i].logits == exact[i].logits && alone[i].state == exact[i].state
                && alone[i].draft == exact[i].draft, "Kimi exact singleton golden differs for member {i}");
        }
        engine.configure_packing(crate::shared::prefill_packing::PackingMode::Unrestricted)?;
        let packed = live_arm(&backend, &mut pool, &prompts, true, false)?;
        let cancelled = live_arm(&backend, &mut pool, &prompts, true, true)?;
        let mut changed = prompts.clone();
        for (i, token) in changed[1].iter_mut().enumerate() { *token = source[(i + 11) % source.len()]; }
        let partner = live_arm(&backend, &mut pool, &changed, true, false)?;
        for i in 0..prompts.len() {
            let (kl, top1) = live_logits_score(&alone[i].logits, &packed[i].logits)?;
            println!("Kimi packed-vs-singleton member {i} (informational): KL={kl:.8} top1={top1:.4} target_bytes_equal={} draft_bytes_equal={}",
                alone[i].state == packed[i].state, alone[i].draft == packed[i].draft);
            ensure!(packed[i].logits == cancelled[i].logits && packed[i].state == cancelled[i].state
                && packed[i].draft == cancelled[i].draft, "Kimi cancellation changed member {i}");
            if i != 1 {
                let (kl, top1) = live_logits_score(&packed[i].logits, &partner[i].logits)?;
                println!("Kimi changed partner member {i} (informational): KL={kl:.8} top1={top1:.4} target_bytes_equal={} draft_bytes_equal={}",
                    packed[i].state == partner[i].state, packed[i].draft == partner[i].draft);
            }
        }
        live_golden_packed(&backend, &mut pool)?;
        drop(pool);
        live_prefix_restores(&backend, &source)
    }

    #[test]
    fn whole_prompt_hit_waits_for_first_target_row_before_drafting() {
        let mut seq = DraftState::default();
        assert_eq!(seq.pending_rows(), 0);
        seq.close(42);
        assert_eq!(seq.pending_rows(), 0, "a cached anchor cannot expose stale drafter context");
        seq.ready = true;
        seq.valid_from = 8192;
        assert_eq!(seq.pending_rows(), 1);
        assert_eq!(seq.anchor, Some(42));
        assert_eq!(seq.valid_from, 8192);
        seq.close(43);
        assert_eq!(seq.anchor, Some(43));
        assert_eq!(seq.valid_from, 8192, "closing a round cannot move the cold storage origin");
    }

    #[test]
    fn probe_records_kimi_prefill_units_for_multi_unit_seed_and_short_continuation() -> Result<()> {
        use crate::shared::prefill_pipeline::{FfnRoute, PrefillHooks, Unit, prefill_units, run_prefill_units};
        use crate::shared::qwen::scheduler::observe_prefill;
        use cuteafd_api::openai::probe::{Probe, ProbeSpec};

        struct NoopHooks;
        impl PrefillHooks for NoopHooks {
            type Ticket = ();
            fn route(&self, _: usize) -> FfnRoute { FfnRoute::Spark }
            fn begin_unit(&mut self, _: &Unit) -> Result<()> { Ok(()) }
            fn attention(&mut self, _: usize, _: &Unit) -> Result<()> { Ok(()) }
            fn local_ffn(&mut self, _: usize, _: &Unit) -> Result<()> { Ok(()) }
            fn send_experts(&mut self, _: usize, _: &Unit) -> Result<()> { Ok(()) }
            fn land_experts(&mut self, _: usize, _: &Unit, _: ()) -> Result<()> { Ok(()) }
            fn end_unit(&mut self, _: &Unit) -> Result<()> { Ok(()) }
            fn commit_unit(&mut self, _: &Unit) -> Result<()> { Ok(()) }
        }

        // Seed prompt runs multi-unit `run_prefill_units` (> decode_rows).
        let seed = Some(Probe::new(ProbeSpec { record_rows: 1, ..ProbeSpec::default() }));
        let ((), seed_units) = observe_prefill(|| {
            let units = prefill_units(3 * 2752, 2752, 3, 256)?
                .into_iter().enumerate().map(|(index, rows)| Unit {
                    index, sequence: 0, segments: Vec::new(), rows, layers: 0..2, slot: index % 3, barrier: false,
                }).collect::<Vec<_>>();
            run_prefill_units(&mut NoopHooks, &units, 3)
        })?;
        crate::shared::probe::prefill_units(&seed, seed_units);
        assert_eq!(seed.as_ref().unwrap().record().last_prefill_units, Some(3));

        // 64-token continuation runs Kimi's single-pass path (<= decode_rows) without `run_prefill_units`.
        let warm = Some(Probe::new(ProbeSpec { record_rows: 1, ..ProbeSpec::default() }));
        let ((), warm_units) = observe_prefill(|| Ok(()))?;
        crate::shared::probe::prefill_units(&warm, warm_units);
        assert_eq!(warm.as_ref().unwrap().record().last_prefill_units, Some(1));
        Ok(())
    }
}
