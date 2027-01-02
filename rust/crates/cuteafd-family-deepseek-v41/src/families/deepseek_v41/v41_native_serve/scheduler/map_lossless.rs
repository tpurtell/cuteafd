//! Compare dSpark with plain decode on the expert map of each round.
//! Only the first of a prompt's three sequences owns a drafter. The other
//! two start from that same prefill and have private target state thereafter.
use super::super::prefill_target::{PrefillSlots, PrefillTarget};
use super::*;
use crate::families::deepseek_v41::{v41_backbone_cache::BackboneMark, v41_target_pass::DistributedTargetPass, v41_golden::MapCheck};
use crate::shared::{
    experts::cache::{OnlineCacheTelemetry, Ruled},
    golden_identity::{
        map_lossless::{self, map_lossless, Drafting, Kept},
        Part, Report, Route, Rows, Runner, Tier,
    },
    memory::{device::Allocation, Tag},
};
use cuteafd_api::openai::probe::{Probe, ProbeSpec};
use std::cell::RefCell;
use crate::families::deepseek_v41::{v41_requests::RequestImages, v41_vision_encoder::Encoder};
use cuteafd_engine::media::{EmbeddingCache, MediaAdmission, MediaPoll, MediaWaiter, RequestMedia};

/// Encode once through the mounted vision owner. Each cold prefill gets the same
/// native features, and its serial forks need only the retained span barriers.
fn encode_image(vision: &mut Encoder, tokens: &[u32], span: cuteafd_loader_io::V41ImageSpan) -> Result<RequestMedia> {
    let keys = super::super::prefix::media_keys(tokens, std::slice::from_ref(&span))?;
    let job = Encoder::image_job(span.image);
    let media = RequestMedia::new(keys.spans().to_vec(), job.hidden_width, tokens.len())?;
    let mut queue = MediaAdmission::new(EmbeddingCache::new(job.tokens * job.hidden_width * 2), vision, 1);
    queue.enqueue(MediaWaiter::new((), media, vec![job], 0)?).map_err(|(_, error)| error)?;
    loop {
        match queue.poll(|_| false) {
            MediaPoll::Ready(ready) => return Ok(ready.into_parts().1),
            MediaPoll::Failed(_, error) => return Err(error.into()),
            MediaPoll::Pending => std::thread::sleep(std::time::Duration::from_millis(1)),
            MediaPoll::Empty => anyhow::bail!("map image disappeared during encoding"),
        }
    }
}

/// What a decode lane does in serving, which drafts and commits at once on one card (`one_card_round`) and by polling on two
/// (`independent::run`).
pub(in super::super) trait ServedLane<'a, C: DraftChain<'a>>: PrefillTarget<'a> {
    fn propose(runtime: &tokio::runtime::Runtime, draft: &mut DraftRuntime<'_, 'a, C>, seeds: &[(u64, u32, u64, usize)]) -> Result<Vec<Vec<u32>>>;
    async fn greedy(&mut self, requests: &mut Requests<'a>, batch: &mut RequestBatch, transport: &mut Self::Transport) -> Result<ScoreRows>;
    fn keep(&mut self, runtime: &tokio::runtime::Runtime, draft: Option<&mut DraftRuntime<'_, 'a, C>>, requests: &mut Requests<'a>,
        batch: &mut RequestBatch, kept: &[u32]) -> Result<()>;
}

impl<'a, C: ProposeChain<'a>> ServedLane<'a, C> for TargetPass<'_, 'a> {
    fn propose(_: &tokio::runtime::Runtime, draft: &mut DraftRuntime<'_, 'a, C>, seeds: &[(u64, u32, u64, usize)]) -> Result<Vec<Vec<u32>>> {
        draft.propose(0, seeds)
    }
    async fn greedy(&mut self, requests: &mut Requests<'a>, batch: &mut RequestBatch, transport: &mut Self::Transport) -> Result<ScoreRows> {
        SerialVerify { pass: self, requests, batch, transport }.greedy().await
    }
    fn keep(&mut self, _: &tokio::runtime::Runtime, draft: Option<&mut DraftRuntime<'_, 'a, C>>, requests: &mut Requests<'a>,
        batch: &mut RequestBatch, kept: &[u32]) -> Result<()> {
        match draft {
            Some(draft) => draft.commit_batch(self, requests, batch, kept, Step::Decode),
            None => self.commit(requests, batch, kept),
        }
    }
}

impl<'a, C: DraftChain<'a>> ServedLane<'a, C> for DistributedTargetPass<'_, 'a> {
    fn propose(runtime: &tokio::runtime::Runtime, draft: &mut DraftRuntime<'_, 'a, C>, seeds: &[(u64, u32, u64, usize)]) -> Result<Vec<Vec<u32>>> {
        runtime.block_on(async {
            loop {
                if let Some((rows, _)) = draft.poll_propose(0, seeds)? { return Ok(rows); }
                tokio::task::yield_now().await;
            }
        })
    }
    async fn greedy(&mut self, requests: &mut Requests<'a>, batch: &mut RequestBatch, transport: &mut Self::Transport) -> Result<ScoreRows> {
        let selected = (0..batch.cache()?.positions().len()).collect::<Vec<_>>();
        // SAFETY: the check owns the pass, the transport and the batch until it commits or discards them.
        ScoreRows::from_greedy(VOCAB, unsafe { self.execute_shared_greedy(&RefCell::new(requests), batch, transport, 0, &selected).await? })
    }
    fn keep(&mut self, runtime: &tokio::runtime::Runtime, draft: Option<&mut DraftRuntime<'_, 'a, C>>, requests: &mut Requests<'a>,
        batch: &mut RequestBatch, kept: &[u32]) -> Result<()> {
        runtime.block_on(lanes::commit(&mut independent::Commit { lane: 0, pass: self, requests: &RefCell::new(requests), draft: &RefCell::new(draft),
            batch, accepted: kept }))
    }
}

/// Experts of a layer lie in halves on both cards, but the card that owns the layer splits its waves. So the swaps of one card's
/// layers say nothing about those of the other's.
fn swaps_of_each_card(report: &mut Report, owners: &[i32], before: &OnlineCacheTelemetry, after: &OnlineCacheTelemetry) {
    let cards = owners.iter().copied().collect::<std::collections::BTreeSet<_>>();
    if cards.len() < 2 { return; }
    let (mut found, mut missing) = (Vec::new(), Vec::new());
    for card in cards {
        let swaps = owners.iter().enumerate().filter(|(_, owner)| **owner == card)
            .map(|(layer, _)| after.layer_swaps.of(layer) - before.layer_swaps.of(layer)).filter(|swaps| *swaps > 0).collect::<Vec<_>>();
        found.push(format!("{} swaps in {} layers of GPU {card}", swaps.iter().sum::<u32>(), swaps.len()));
        if swaps.is_empty() { missing.push(format!("no swap was committed in a layer of GPU {card}")); }
    }
    report.push(format!("experts were swapped in layers of every card: {}", found.join(", ")), true, missing);
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn run<'a, P: ServedLane<'a, C>, C: DraftChain<'a>>(
    check: MapCheck,
    vision: &mut Encoder,
    shape: PrefillShape,
    lib: &'a NativeLibrary,
    runtime: &tokio::runtime::Runtime,
    pass: &mut P,
    requests: &mut Requests<'a>,
    transport: &mut P::Transport,
    slots: &mut PrefillSlots<'a, P>,
    draft: &mut DraftRuntime<'_, 'a, C>,
    mut prefixes: PrefixCache<'a>,
) -> Result<()> {
    let _session = crate::shared::decode_graph::CaptureWatch::session();
    let mut report = Report::new("v41-golden");
    let owners = (0..40).map(|layer| Ok(requests.cache().attention_device(layer)?.id)).collect::<Result<Vec<_>>>()?;
    let before = P::experts(transport).partial_telemetry().context("--map-lossless: no online expert cache was admitted")?;
    let media = check.image.map(|span| encode_image(vision, &check.prompts[0], span));
    let mut runner = Mounted {
        image: None,
        mixed_rounds: 0,
        lib,
        runtime,
        pass,
        requests,
        slots,
        shape,
        draft,
        prefixes: &mut prefixes,
        experts: ExpertRound::idle(transport),
        pending: None,
        prefilled: None,
        id: 0,
    };
    let result = (|| {
        if let Some(media) = media { runner.image = Some((&check.prompts[0], media?)); }
        map_lossless(&mut runner, &check.prompts, check.rows, check.prompts.len(), &mut report)
    })();
    if runner.image.is_some() {
        let rounds = runner.mixed_rounds;
        let failures = if rounds > 0 { vec![] } else { vec!["no image draft with both text hint submissions".into()] };
        report.push(format!("mixed image drafts with text-only anchor and draft prefetch: {rounds} rounds"), true, failures);
    }
    drop(runner);
    if let (Ok(()), Some(after)) = (&result, P::experts(transport).partial_telemetry()) { swaps_of_each_card(&mut report, &owners, &before, &after); }
    let mut result = lanes::check_drain(lib, result);
    if !lib.is_quarantined_after_failed_drain() {
        result = lanes::check_drain(lib, lanes::after_cleanup(result, P::experts(transport).drain_online_repack_shutdown()));
    }
    if let Some(reason) = cuteafd_transport::health::failure_reason() {
        result = result.and(Err(anyhow::anyhow!(reason)));
    }
    if let Err(error) = &result {
        let reason = format!("V4.1 map check stopped: {error:#}");
        requests.fail_and_drain_remote_arenas(&reason);
        prefixes.fail_and_drain_remote_arena(&reason);
        report.push("completed every map comparison", true, vec![reason]);
    }
    if let Some(directory) = check.output {
        let written =
            std::fs::create_dir_all(&directory).map_err(anyhow::Error::from).and_then(|()| report.write(&directory.join("result.json")));
        result = result.and(written);
    }
    result?;
    report.verdict()
}

struct Sequence {
    lease: CacheLease,
    id: u64,
    capacity: usize,
    drafting: bool,
}

struct Mounted<'r, 'd, 'a, P: PrefillTarget<'a>, C> {
    image: Option<(&'r [u32], RequestMedia)>,
    mixed_rounds: usize,
    lib: &'a NativeLibrary,
    runtime: &'r tokio::runtime::Runtime,
    pass: &'r mut P,
    requests: &'r mut Requests<'a>,
    slots: &'r mut PrefillSlots<'a, P>,
    shape: PrefillShape,
    draft: &'r mut DraftRuntime<'d, 'a, C>,
    prefixes: &'r mut PrefixCache<'a>,
    experts: ExpertRound<'r, 'a, P>,
    // A successful verify owns this batch until the driver settles the kept prefixes.
    pending: Option<RequestBatch>,
    prefilled: Option<(CacheLease, RetainedScores)>,
    id: u64,
}

impl<'a, P: ServedLane<'a, C>, C: DraftChain<'a>> Mounted<'_, '_, 'a, P, C> {
    // Cold prefill can vary with Spark reduction order. Copy the live source
    // rows, SWA rings, carry and Engram lookback into the two fresh leases.
    // These are private pages even for whole units, independent of retention.
    fn fork(&mut self, from: CacheLease, to: CacheLease, len: usize) -> Result<()> {
        let mark = Allocation::new(self.requests.cache().attention_device(0)?, BackboneMark::BYTES, Tag::prefix("v41/prefix-marks"))?;
        let saved = self.requests.capture_mark(from, mark.buffer)?;
        ensure!(saved.backbone.end == len as u64, "map check prefill length changed");
        let source = self.requests.units(from)?;
        let units = self.requests.units(to)?.to_vec();
        let cache = self.requests.cache();
        let count = len.div_ceil(UNIT_TOKENS);
        ensure!(source.len() >= count && units.len() >= count, "incomplete V4.1 fork allocation");
        let copied = (0..count).try_for_each(|i| cache.copy_unit_rows(source[i], units[i], (len - i * UNIT_TOKENS).min(UNIT_TOKENS)));
        lanes::after_cleanup(copied, cache.prefix_drain())?;
        // With `--tp2-attention` each card has a copy of every page.
        cache.publish_units(&units[..count])?;
        let pages = cache.unit_pages(&units);
        let rows = cache.source_rows(len);
        self.requests.bind_units(to, units, pages.each_ref().map(Vec::as_slice), rows)?;
        self.requests.restore_mark(to, &saved, mark.buffer, None)
    }

    // Use the serving greedy terminal (including its chained pass). Read
    // every row back before commit and check the device's choice against it.
    fn execute(&mut self, inputs: &mut [(&mut Sequence, &[u32])], kind: ExpertV2SourceKind) -> Result<Rows> {
        ensure!(self.pending.is_none(), "unsettled V4.1 map check batch");
        let work = inputs.iter().map(|(s, tokens)| RequestTokens { lease: s.lease, tokens, image_mask: None, kind }).collect::<Vec<_>>();
        let mut batch = self.requests.prepare(&work)?;
        let transport = lanes::check_drain(self.lib, self.experts.pass_transport())?;
        let result = self.runtime.block_on(async {
            let greedy = self.pass.greedy(self.requests, &mut batch, transport).await?;
            ensure!(greedy.rows() == work.iter().map(|r| r.tokens.len()).sum::<usize>(), "incomplete V4.1 greedy output");
            let selected = (0..greedy.rows()).collect::<Vec<_>>();
            let bytes = self.pass.download_logits(&batch, &selected).await?;
            ensure!(bytes.len() == scores::ROW_BYTES * selected.len(), "incomplete V4.1 logit readback");
            bytes
                .chunks_exact(scores::ROW_BYTES)
                .enumerate()
                .map(|(row, bytes)| greedy.retain_downloaded(row, bytes)?.logits())
                .collect::<Result<Rows>>()
        });
        let rows = finish_pass(self.lib, result, || self.pass.discard(&mut batch))?;
        self.pending = Some(batch);
        Ok(rows)
    }

    fn commit(&mut self, keep: &[u32], drafting: bool) -> Result<()> {
        let mut batch = self.pending.take().context("missing V4.1 map check batch")?;
        let draft = drafting.then_some(&mut *self.draft);
        let result = self.pass.keep(self.runtime, draft, self.requests, &mut batch, keep);
        finish_pass(self.lib, result, || self.pass.discard(&mut batch))
    }
}

impl<'a, P: ServedLane<'a, C>, C: DraftChain<'a>> Runner for Mounted<'_, '_, 'a, P, C> {
    type Sequence = Sequence;

    fn open(&mut self, slot: usize, capacity: usize) -> Result<Sequence> {
        self.id += 1;
        let lease = self.requests.admit(slot, self.id)?;
        Ok(Sequence { lease, id: self.id, capacity, drafting: false })
    }

    fn step(&mut self, inputs: &mut [(&mut Sequence, &[u32])], route: Route) -> Result<Rows> {
        ensure!(
            route == Route::Served && inputs.len() == 1 && inputs[0].1.len() == 1 && !inputs[0].0.drafting,
            "expected a single plain decode row"
        );
        let rows = self.execute(inputs, ExpertV2SourceKind::Decode)?;
        self.commit(&[1], false)?;
        Ok(rows)
    }

    fn state(&mut self, s: &Sequence) -> Result<Vec<Part>> {
        let probe = Probe::new(ProbeSpec { record_state: true, ..Default::default() });
        self.requests.record_state(s.lease, &Some(probe.clone()), "committed")?;
        let state = probe.record().states.pop().context("missing V4.1 target state")?;
        if s.drafting {
            ensure!(self.draft.committed_end(s.id)? == state.end as u64, "dSpark and target frontiers differ");
        }
        Ok(vec![Part { name: format!("target and Engram at {}", state.end), sha256: state.sha256 }])
    }

    fn close(&mut self, s: Sequence) -> Result<()> {
        // No owner is reusable after a failed drain.
        lanes::check_drain(self.lib, Ok(()))?;
        let target = self.requests.release_if_present(s.lease);
        let draft = if s.drafting { self.draft.release(s.id) } else { Ok(()) };
        target.and(draft)?;
        self.prefixes.reclaim(self.requests, Some(self.draft))
    }

    fn replayed(&self) -> u64 {
        use crate::shared::decode_graph::device::{snapshots, Cycle};
        snapshots()
            .iter()
            .map(|s| {
                s.cycles
                    .iter()
                    .filter(|(cycle, _)| matches!(cycle, Cycle::Decode | Cycle::Verify))
                    .map(|(_, count)| count.segments_launched)
                    .sum::<u64>()
            })
            .sum()
    }

    fn prefill(&mut self, _: &mut Sequence, _: &[u32], _: usize, _: usize) -> Result<Rows> {
        anyhow::bail!("--map-lossless uses prefill_drafting")
    }
    fn retain_on(&mut self, _: Tier) -> Result<()> {
        anyhow::bail!("--map-lossless uses private forks")
    }
    fn retain(&mut self, _: &Sequence, _: &[u32], _: &[f32]) -> Result<()> {
        anyhow::bail!("--map-lossless uses private forks")
    }
    fn restore(&mut self, _: usize, _: &[u32], _: usize) -> Result<(Sequence, usize, Option<Vec<f32>>)> {
        anyhow::bail!("--map-lossless uses private forks")
    }
}

impl<'a, P: ServedLane<'a, C>, C: DraftChain<'a>> Drafting for Mounted<'_, '_, 'a, P, C> {
    // Prompt and emitted tokens, including the current anchor as in Active::tokens.
    type Draft = Vec<u32>;

    fn prefill_drafting(&mut self, s: &mut Sequence, history: &mut Vec<u32>, prompt: &[u32]) -> Result<Vec<f32>> {
        ensure!(self.prefixes.extend(self.requests, Some(self.draft), s.lease, s.capacity)?, "insufficient KV units for --map-lossless");
        if let Some((_, media)) = self.image.as_ref().filter(|(tokens, _)| *tokens == prompt) {
            self.requests.attach_images(s.lease, RequestImages::from_media(media.spans())?)?;
            if self.prefilled.is_none() {
                let features = media.span_features(0).context("missing encoded map image")?;
                self.requests.install_image_features(s.lease, 0, features.to_vec())?;
            }
        }
        if let Some((from, scores)) = self.prefilled.clone() {
            self.fork(from, s.lease, prompt.len())?;
            return scores.logits();
        }
        self.draft.admit(s.id)?;
        s.drafting = true;
        for (_, transport) in &mut self.slots.slots {
            P::experts(transport).begin_request();
        }
        let (events, _receive) = mpsc::unbounded_channel();
        let job = NativeRequest {
            ignore_eos: false,
            min_tokens: 0,
            prefill_timing: None,
            image_groups: Vec::new(),
            prefix_cache_source: Default::default(),
            finish_detail: Default::default(),
            literal_spans: Vec::new(),
            prompt: String::new(),
            constraint: None,
            images: Vec::new(),
            media: Vec::new(),
            audio: Vec::new(),
            max_tokens: s.capacity - prompt.len(),
            sampling: cuteafd_core::TargetSamplingParams::greedy(),
            stop_token_ids: Vec::new(),
            events,
            usage: None,
            probe: None,
        };
        let scores = prefill(
            self.lib,
            self.runtime,
            self.requests,
            self.slots,
            None,
            s.lease,
            prompt,
            self.shape,
            &job,
            Some(self.draft),
            &mut || self.prefixes.prefill_hold(),
            None,
        );
        let scores = lanes::check_drain(self.lib, scores)?;
        history.extend_from_slice(prompt);
        history.push(scores.select(None)?);
        self.prefilled = Some((s.lease, scores.clone()));
        scores.logits()
    }

    fn draft_room(&self, _: &Sequence) -> Result<usize> {
        Ok(self.draft.max_verify_rows() - 1)
    }

    fn draft(&mut self, asks: &mut [(&Sequence, &mut Vec<u32>, usize)]) -> Result<Vec<Vec<u32>>> {
        let seeds = asks
            .iter()
            .map(|(s, history, depth)| {
                let end = self.requests.cache().committed_end(s.lease)?;
                ensure!(s.drafting && history.len() == end as usize + 1, "invalid dSpark history");
                Ok((s.id, history[end as usize], end, depth + 1))
            })
            .collect::<Result<Vec<_>>>()?;
        let lane_rows = self.draft.lane_rows();
        let text = asks.iter().map(|(s, ..)| Ok(self.requests.images(s.lease)?.is_empty())).collect::<Result<Vec<_>>>()?;
        let submissions = RefCell::new(Vec::new());
        let backend = V41Verify::new(|batch| {
            if self.image.is_none() {
                self.requests.prefetch_decode(0, lane_rows, batch);
                return;
            }
            // Verify the callback's actual histories, including their order, before issuing unmasked hints.
            let expected = asks.iter().zip(&text).filter(|(_, text)| **text).map(|((_, h, _), _)| &h[..h.len()-1]);
            let valid = expected.eq(batch.iter().map(|(history, _)| *history));
            submissions.borrow_mut().push(if valid {
                self.requests.submit_decode_hints(0, lane_rows, batch)
            } else { Err(anyhow::anyhow!("wrong text histories in V4.1 map hints")) });
        });
        crate::shared::qwen::scheduler::prefetch_anchors(
            &backend,
            asks.iter().zip(&seeds).zip(&text).filter_map(|(((_, history, _), (_, anchor, _, _)), &eligible)|
                eligible.then_some((history.as_slice(), anchor))),
        );
        let mut rows = lanes::check_drain(self.lib, P::propose(self.runtime, self.draft, &seeds))?;
        ensure!(rows.len() == seeds.len(), "dSpark proposal count changed");
        let members = asks.iter().zip(&seeds).zip(&text).map(|(((s, history, depth), &(_, anchor, _, _)), &prefetch)| VerifyMember {
            id: s.id,
            anchor,
            history: history.as_slice(),
            head: None,
            greedy: true,
            constraint: None,
            draft_cap: *depth,
            prefetch,
        });
        for (input, &(_, anchor, _, _)) in rows.iter_mut().zip(&seeds) {
            ensure!(input.first() == Some(&anchor), "dSpark changed the anchor");
            input.remove(0);
        }
        self.draft.shape(backend, members, &mut rows)?;
        if self.image.is_some() {
            let submitted = submissions.into_inner().into_iter().collect::<Result<Vec<_>>>()?;
            let anchors = text.iter().filter(|&&t| t).count();
            if rows.iter().zip(&text).any(|(r, &t)| !t && r.len() > 1)
                && matches!(submitted.as_slice(), [a, b] if anchors > 0 && *a == anchors && *b > anchors) {
                self.mixed_rounds += 1;
            }
        }
        // The shared driver prepends its own anchor.
        for (input, &(_, anchor, _, _)) in rows.iter_mut().zip(&seeds) {
            ensure!(input.first() == Some(&anchor), "verification plan changed the anchor");
            input.remove(0);
        }
        Ok(rows)
    }

    fn verify(&mut self, inputs: &mut [(&mut Sequence, &[u32])]) -> Result<Rows> {
        // The check's own way to tell the rule for the decode share: the serial steps must not train it. The server's is `decoding`.
        self.experts.map_verify(inputs.len())?;
        self.execute(inputs, ExpertV2SourceKind::MtpVerify)
    }

    fn commit_kept(&mut self, kept: &mut [Kept<'_, Sequence, Vec<u32>>]) -> Result<()> {
        let counts = kept.iter().map(|k| k.keep as u32).collect::<Vec<_>>();
        self.commit(&counts, true)?;
        let mut outcomes = Vec::with_capacity(kept.len());
        for k in kept {
            k.draft.extend_from_slice(&k.rows[1..k.keep]);
            k.draft.push(k.next);
            outcomes.push(speculative::LaneRequest { id: k.sequence.id, rows: k.rows.len(), accepted: k.keep as u32, censored: false });
        }
        self.draft.observe_round(&outcomes, None);
        Ok(())
    }

    fn hold_map(&mut self, hold: bool) -> Result<()> {
        if hold {
            self.experts.pin();
            return Ok(());
        }
        self.prefilled = None;
        // Even a driver error between verification and acceptance must
        // discard that pass before unpinning the map or releasing a lease.
        let cleanup = if let Some(mut batch) = self.pending.take() {
            finish_pass(self.lib, Err(anyhow::anyhow!("uncommitted verify batch")), || self.pass.discard(&mut batch))
        } else {
            Ok(())
        };
        self.experts.release();
        cleanup
    }

    fn ask_share(&mut self, turn: usize) -> Result<()> {
        map_lossless::ask_share(self.experts.online()?, turn)
    }

    fn take_share(&mut self) -> Result<OnlineCacheTelemetry> {
        lanes::check_drain(self.lib, self.experts.online()?.take_decode_sets())
    }

    fn rule(&mut self, start: bool) -> Result<Ruled> {
        map_lossless::rule(self.experts.online()?, start)
    }

    fn swaps(&mut self, commit: bool) -> Result<OnlineCacheTelemetry> {
        lanes::check_drain(self.lib, self.experts.swaps(commit))
    }
}

#[cfg(test)]
use super::super::{
    expert_paging_pass_tests::{on_pass_with, PassRig, With, ROWS},
    speculative::anchor_fallback_tests::FailingChain,
};

#[cfg(test)]
fn test_runner<'r, 'w, 'a>(
    rig: &'r mut PassRig<'w, 'a>,
    slots: &'r mut PrefillSlots<'a, TargetPass<'w, 'a>>,
) -> Mounted<'r, 'w, 'a, TargetPass<'w, 'a>, FailingChain> {
    Mounted {
        image: None,
        mixed_rounds: 0,
        lib: rig.library,
        runtime: &rig.runtime,
        pass: &mut rig.pass,
        requests: &mut rig.requests,
        slots,
        shape: PrefillShape { rows: ROWS, waves: 1 },
        draft: rig.draft.as_mut().unwrap(),
        prefixes: &mut rig.prefixes,
        experts: ExpertRound::idle(&mut rig.lane.wave),
        pending: None,
        prefilled: None,
        id: 0,
    }
}

#[cfg(test)]
#[test]
fn map_lossless_compares_kept_rows_across_swaps_but_refuses_simulated_coverage() -> Result<()> {
    on_pass_with(With::Drafter, |rig| {
        let mut slots = super::paging_tests::prefill_slots(rig)?;
        let mut runner = test_runner(rig, &mut slots);
        let before = runner.swaps(false)?;
        let releases = runner.requests.release_epoch();
        let prompts = [vec![0, 1, 2, 3, 4], (0..9).collect()];
        let mut report = Report::new("v41-golden");
        map_lossless(&mut runner, &prompts, 24, 1, &mut report)?;
        let [short, long, single, grouped, asked_short, asked_long, asked, ruled_short, ruled_long, ruled] = report.checks.as_slice() else {
            panic!("expected six comparisons and four coverage checks: {:#?}", report.checks);
        };
        for (check, prompt) in [short, long, asked_short, asked_long].into_iter().zip(prompts.iter().cycle()) {
            assert!(check.gated && check.pass, "{check:?}");
            assert!(check.name.contains(&format!("prompts of {} tokens: 24 kept rows", prompt.len())), "{check:?}");
        }
        // Under the rule a prompt runs again until the rule has decided, and here up to the limit if it then changes a set.
        for (check, prompt) in [ruled_short, ruled_long].into_iter().zip(&prompts) {
            assert!(check.gated && check.pass && check.name.contains(&format!("prompts of {} tokens: ", prompt.len())), "{check:?}");
        }
        // The fixture keeps two drafts and rejects the third. The last round has room for only two drafts.
        assert!(single.name.contains("48 kept rows") && single.name.contains("32 of 74 drafts accepted"), "{single:?}");
        let after = runner.swaps(false)?;
        assert!(after.swaps_committed > before.swaps_committed && after.current_epoch > before.current_epoch);
        assert!(after.pinned_rounds_started > before.pinned_rounds_started);
        assert_eq!(after.active_map_pins, 0);
        assert_eq!(after.pinned_rounds_started, after.pinned_rounds_released);
        // Three copies of every prompt in three parts, and in every further pass under the rule.
        let released = runner.requests.release_epoch() - releases;
        assert!(released >= 9 * prompts.len() as u64 && released % 3 == 0, "{released} released");
        assert!(runner.pending.is_none());

        // The simulated experts always return the same logits. Four slots fit only one triple of requests.
        assert!(single.detail.ends_with("a changed map never changed a bit"), "{single:?}");
        assert_eq!(grouped.detail, "no grouped run: nothing grouped was checked");
        // The router asks for the same six experts all the time. Once they lie on the card nothing is left to swap, so which of the
        // runs have swaps, and what the rule finds to do, depends on the time. What follows does not.
        assert!(after.decode_shares_committed > before.decode_shares_committed, "the card's part never changed: {asked:?}");
        assert!(!asked.detail.contains("the share never changed alone"), "the card's part changed only with the swaps: {asked:?}");
        assert!(asked.detail.ends_with("the share alone never changed a bit"), "{asked:?}");
        assert!(runner.ask_share(0).is_err(), "the rule did not take over the card's part");
        assert!(crate::shared::experts::cache::route_observer::CACHE_STATS.decode_share().is_some(), "the rule never decided");
        // Its sets changed no bit, or it changed none: a fault only if the swaps are missing too. None of this is a pass.
        let why = if ruled.not_shown { "" } else if ruled.detail.contains("no swap was committed") && ruled.name.contains(" 0 sets changed by the rule") { "the rule changed no set" } else { "the share alone never changed a bit" };
        assert!(!ruled.pass && ruled.gated && ruled.detail.ends_with(why), "{ruled:?}");
        let failed = [single, grouped, asked].into_iter().chain((!ruled.not_shown).then_some(ruled)).map(|check| check.name.as_str());
        assert_eq!(report.failed(), failed.collect::<Vec<_>>());
        assert!(report.verdict().is_err());
        Ok(())
    })
}

#[cfg(test)]
#[test]
fn the_rule_decides_for_the_requests_of_the_verify_step() -> Result<()> {
    on_pass_with(With::Drafter, |rig| {
        let mut slots = super::paging_tests::prefill_slots(rig)?;
        let mut runner = test_runner(rig, &mut slots);
        let before = runner.swaps(false)?;
        runner.rule(true)?;
        assert_eq!(runner.swaps(true)?.decode_shares_committed, before.decode_shares_committed + 1, "the check's first sets are not all residents");
        // A round of the shared check over two requests; its controls have no room in the fixture's four slots.
        let prompts = [vec![0, 1, 2, 3, 4], (0..9).collect::<Vec<u32>>()];
        let (mut verified, mut serial) = (Vec::new(), Vec::new());
        for (n, prompt) in prompts.iter().enumerate() {
            runner.hold_map(true)?;
            for (slot, started) in [(n, &mut verified), (n + 2, &mut serial)] {
                let (mut s, mut history) = (runner.open(slot, prompt.len() + 8)?, Vec::new());
                let next = map_lossless::most_likely(&runner.prefill_drafting(&mut s, &mut history, prompt)?)?;
                started.push((s, history, next));
            }
            runner.hold_map(false)?;
        }
        runner.hold_map(true)?;
        let drafts = runner.draft(&mut verified.iter_mut().map(|(s, history, _)| (&*s, history, 3)).collect::<Vec<_>>())?;
        let inputs = verified.iter().zip(drafts).map(|((.., next), draft)| [vec![*next], draft].concat()).collect::<Vec<_>>();
        let rows = runner.verify(&mut verified.iter_mut().zip(&inputs).map(|((s, ..), rows)| (s, rows.as_slice())).collect::<Vec<_>>())?;
        let first = [0, inputs[0].len()];
        let mut kept = Vec::new();
        for (((sequence, draft, _), rows_in), at) in verified.iter_mut().zip(&inputs).zip(first) {
            kept.push(Kept { sequence, draft, rows: rows_in, keep: 1, next: map_lossless::most_likely(&rows[at])? });
        }
        runner.commit_kept(&mut kept)?;
        for (((s, ..), rows_in), at) in serial.iter_mut().zip(&inputs).zip(first) {
            assert_eq!(runner.step(&mut [(s, &rows_in[..1])], Route::Served)?[0], rows[at]);
        }
        runner.hold_map(false)?;
        runner.take_share()?;
        for (s, ..) in verified.into_iter().chain(serial) { runner.close(s)?; }
        drop(runner);
        assert_eq!(rig.lane.wave.take_requests_seen(), [2], "the rule decided for other steps than the verify step of two requests");
        Ok(())
    })
}

#[cfg(test)]
#[test]
fn map_lossless_serial_failure_discards_and_releases_the_whole_group() -> Result<()> {
    use crate::families::deepseek_v41::v41_target_pass::test_faults;

    on_pass_with(With::Drafter, |rig| {
        let mut slots = super::paging_tests::prefill_slots(rig)?;
        let initial = rig.requests.release_epoch();
        let mut runner = test_runner(rig, &mut slots);
        // Encoder, decoder replay, verify, then the first serial decode fails.
        test_faults::plan(&[("pass", 3)]);
        let error = map_lossless(&mut runner, &[vec![0, 1, 2, 3, 4]], 8, 1, &mut Report::new("v41-golden")).unwrap_err();
        assert_eq!(format!("{error:#}"), "injected pass failure");
        assert!(runner.pending.is_none());
        assert_eq!(runner.requests.release_epoch(), initial + 3);
        runner.draft.admit(1)?;
        runner.draft.release(1)?;
        let after = runner.swaps(false)?;
        // One pin for prefill, one for both verify and the failed replay.
        assert_eq!((after.active_map_pins, after.pinned_rounds_started, after.pinned_rounds_released), (0, 2, 2));
        drop(runner);
        // Pump, pass start and pass end see the same pinned map both times.
        assert_eq!(rig.lane.wave.take_pins_seen(), [(1, 0); 6]);
        Ok(())
    })
}
