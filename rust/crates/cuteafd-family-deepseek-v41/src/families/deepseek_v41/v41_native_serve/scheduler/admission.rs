//! Token-budget admission is checked at a completed stack boundary.
use super::*;
use cuteafd_engine::media::{EmbeddingCache, EncodeJob, EncoderClient, MediaAdmission, MediaError, MediaPoll, MediaWaiter,
    RequestMedia};

/// Host work still eligible for deferral. Only the Prompt survives admission.
pub(super) struct Prepared {
    pub request: Prompt,
    pub media: RequestMedia,
    pub jobs: Vec<EncodeJob>,
}

impl Prepared {
    pub fn new(job: NativeRequest, snapshot: &std::path::Path, limits: cuteafd_api::openai::NativeLimits)
        -> Result<Self> {
        let tokens = crate::shared::probe::prompt_ids(&job.probe, || {
            Ok(cuteafd_loader_io::encode_tokenizer_prompt(snapshot, &job.prompt, &job.literal_spans)?)
        }).map_err(cuteafd_api::openai::NativeFailure::from_admission_error)?;
        let (request, media, jobs) = prepare(job, tokens, limits)?;
        Ok(Self { request, media, jobs })
    }
}

/// The shared Backend::prepare contract. Expand native placeholders before
/// budgeting, then keep the same span order for cache keys and encode jobs.
pub(super) fn prepare(mut job: NativeRequest, tokens: Vec<u32>, limits: cuteafd_api::openai::NativeLimits)
    -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
    use crate::families::deepseek_v41::v41_vision_encoder::Encoder;
    use cuteafd_api::openai::NativeFailure;
    ensure!(job.media.is_empty() && job.image_groups.is_empty() && job.audio.is_empty(),
        NativeFailure::BadRequest("V4.1 accepts only native image payloads".into()));
    let (tokens, images) = if job.images.is_empty() {
        (tokens, Vec::new())
    } else {
        let expanded = cuteafd_loader_io::V41VisionPrompt::expand(
            &tokens, std::mem::take(&mut job.images), limits.context() as usize,
        ).map_err(NativeFailure::bad_request)?;
        (expanded.tokens, expanded.images)
    };
    if let Some(from) = super::super::scoring_frontier(&job.probe, tokens.len()) {
        ensure!(images.iter().all(|span| span.start + span.image.grid().tokens() <= from),
            NativeFailure::BadRequest("image spans must precede V4.1 teacher-forced scoring".into()));
    }
    job.max_tokens = limits.output_for_prompt(tokens.len(), job.max_tokens).map_err(NativeFailure::bad_request)?;
    if job.stop_token_ids.is_empty() { job.stop_token_ids.push(1); }
    let keys = super::super::prefix::media_keys(&tokens, &images).map_err(NativeFailure::bad_request)?;
    let media = RequestMedia::new(keys.spans().to_vec(), IMAGE_ROW_BYTES / 2, tokens.len())?;
    let jobs = images.into_iter().map(|span| Encoder::image_job(span.image)).collect();
    Ok((Prompt { job, tokens, keys }, media, jobs))
}

/// An admitted request (lease, restored prefix, draft slot) waiting for the
/// encodes its restored frontier still needs. Decode keeps running meanwhile.
pub(super) struct Leased {
    pub prepared: Prompt,
    pub id: u64,
    pub lease: CacheLease,
    pub slot: usize,
    pub hit: Option<(usize, Option<RetainedScores>)>,
    pub restore: (Instant, Instant),
    /// The frontier the restored prefix reached; images from here on are encoded.
    pub resume: usize,
    pub started: Instant,
}
impl Leased {
    pub fn into_admitted(self) -> PackedAdmission {
        (self.prepared, self.id, self.lease, self.slot, self.hit, self.restore)
    }
    /// Release the lease and draft slot without answering the client.
    pub fn release<'a, C: DraftChain<'a>>(&self, requests: &mut Requests<'a>,
        draft: Option<&mut DraftRuntime<'_, 'a, C>>) {
        round_failure::release_admission(requests, draft, self.lease, self.id);
    }
    /// Answer the client with `error` (unavailable unless typed) and release.
    pub fn fail<'a, C: DraftChain<'a>>(self, error: anyhow::Error, requests: &mut Requests<'a>,
        draft: Option<&mut DraftRuntime<'_, 'a, C>>) {
        let failure = error.downcast_ref::<cuteafd_api::openai::NativeFailure>().cloned()
            .unwrap_or_else(|| cuteafd_api::openai::NativeFailure::Unavailable(format!("{error:#}")));
        let _ = self.prepared.job.events.send(Err(failure));
        self.release(requests, draft)
    }
}

/// The engine's media admission over V4.1's encoder, keyed by request slot: a
/// leased request stays in this table (its lease must be released whatever the
/// engine does with the waiter), the engine waiter carries only the slot.
pub(super) struct Media<C: EncoderClient> {
    admission: MediaAdmission<usize, C>,
    leased: Vec<Option<Leased>>,
    /// Image requests over the waiter limit, prepared host-side, no lease.
    pub backlog: std::collections::VecDeque<Prepared>,
    limit: usize,
    /// Requests that waited for encodes while holding a KV lease.
    leased_waits: u64,
}

/// Feature bytes per image row: 5120 BF16 values.
const IMAGE_ROW_BYTES: usize = 5120 * 2;

impl<C: EncoderClient> Media<C> {
    /// V4.1 keeps up to `CUTEAFD_V41_IMAGE_ADMISSIONS` (1..4, default 2, never
    /// every slot) leased requests waiting on encodes; the host cache holds
    /// features across requests that share an image.
    pub fn new(encoder: C, slots: usize) -> Result<Self> {
        let limit = image_admission_limit(slots)?;
        // Room for every waiter's largest prompt pinned at once, else a share of host RAM.
        let pinned = limit * cuteafd_loader_io::V41_MAX_IMAGES * 1024 * IMAGE_ROW_BYTES;
        let budget = EmbeddingCache::default_budget(crate::shared::prefix::budget::host_total()? as usize).max(pinned);
        let mut admission = MediaAdmission::new(EmbeddingCache::new(budget), encoder, limit);
        admission.set_encode_limits(cuteafd_loader_io::V41_MAX_IMAGES, usize::MAX);
        Ok(Self { admission, leased: (0..slots).map(|_| None).collect(), backlog: Default::default(), limit,
            leased_waits: 0 })
    }
    /// Leased requests waiting on encodes.
    pub fn len(&self) -> usize { self.leased.iter().flatten().count() }
    pub fn is_empty(&self) -> bool { self.len() == 0 && self.backlog.is_empty() }
    pub fn full(&self) -> bool { self.len() >= self.limit }
    pub fn holds(&self, slot: usize) -> bool { self.leased.get(slot).is_some_and(Option::is_some) }
    pub fn leased(&self) -> impl Iterator<Item = &Leased> { self.leased.iter().flatten() }
    /// Park a request at the encoder: `resume` is the frontier its restored
    /// prefix reached (V4.1 restores before encoding, so the engine's resume is
    /// exact and never reconciles).
    pub fn enqueue(&mut self, leased: Leased, media: RequestMedia, jobs: Vec<EncodeJob>)
        -> std::result::Result<(), (Leased, anyhow::Error)> {
        let slot = leased.slot;
        let waiter = MediaWaiter::new(slot, media, jobs, leased.resume);
        let waiter = match waiter { Ok(waiter) => waiter, Err(error) => return Err((leased, error.into())) };
        if let Err((_, error)) = self.admission.enqueue(waiter) { return Err((leased, media_failure(error))); }
        self.leased_waits += 1;
        self.leased[slot] = Some(leased);
        Ok(())
    }
    /// Retire waiters whose client left, then collect the requests whose
    /// features are all installed. A failed encode answers its client.
    pub fn poll<'a, D: DraftChain<'a>>(&mut self, requests: &mut Requests<'a>,
        mut draft: Option<&mut DraftRuntime<'_, 'a, D>>) -> Vec<Leased> {
        for slot in 0..self.leased.len() {
            if self.leased[slot].as_ref().is_some_and(|leased| leased.prepared.job.events.is_closed()) {
                self.leased[slot].take().unwrap().release(requests, draft.as_deref_mut());
            }
        }
        let mut ready = Vec::new();
        loop {
            let leased = &self.leased;
            match self.admission.poll(|&slot| leased[slot].is_none()) {
                MediaPoll::Ready(waiter) => {
                    // V4.1 restores before it encodes, so the waiter's resume is exact.
                    debug_assert!(waiter.retries() == 0 && !waiter.cold(), "V4.1 media waiter reconciled");
                    let (slot, media) = waiter.into_parts();
                    let Some(request) = self.leased[slot].take() else {
                        tracing::error!(slot, "media waiter without a request");
                        continue;
                    };
                    match install(requests, &request, &media) {
                        Ok(()) => ready.push(request),
                        Err(error) => request.fail(error, requests, draft.as_deref_mut()),
                    }
                }
                MediaPoll::Failed(slot, error) => {
                    if let Some(request) = self.leased[slot].take() {
                        request.fail(media_failure(error), requests, draft.as_deref_mut());
                    }
                }
                MediaPoll::Pending | MediaPoll::Empty => break,
            }
        }
        ready
    }
    /// Answer every waiter and release its owners (the scheduler stopped).
    pub fn stop(&mut self, mut release: impl FnMut(CacheLease, u64)) {
        let unavailable = || cuteafd_api::openai::NativeFailure::Unavailable("vision admission stopped".into());
        for request in self.leased.iter_mut().filter_map(Option::take) {
            let _ = request.prepared.job.events.send(Err(unavailable()));
            release(request.lease, request.id);
        }
        for prepared in self.backlog.drain(..) { let _ = prepared.request.job.events.send(Err(unavailable())); }
        let _ = self.admission.poll(|_| true);
    }
    pub fn stats(&self) -> serde_json::Value {
        let mut stats = serde_json::to_value(self.admission.stats(0, 0)).unwrap_or_default();
        stats["leased_media_waits"] = self.leased_waits.into();
        stats["backlog"] = self.backlog.len().into();
        stats
    }
}

/// Leased requests that may wait on encodes at once: `CUTEAFD_V41_IMAGE_ADMISSIONS`
/// (1..4, default 2), always leaving a slot for text.
fn image_admission_limit(concurrency: usize) -> Result<usize> {
    let limit = std::env::var("CUTEAFD_V41_IMAGE_ADMISSIONS")
        .ok()
        .map(|value| value.parse::<usize>())
        .transpose()
        .context("image admission limit")?
        .unwrap_or(2);
    bounded_image_admissions(concurrency, limit)
}

fn bounded_image_admissions(concurrency: usize, limit: usize) -> Result<usize> {
    ensure!((1..=4).contains(&limit), "CUTEAFD_V41_IMAGE_ADMISSIONS must be 1..4");
    Ok(limit.min(concurrency.saturating_sub(1).max(1)))
}

/// Copy each span's encoded rows into the request's V4.1 image table.
fn install(requests: &mut Requests<'_>, request: &Leased, media: &RequestMedia) -> Result<()> {
    let (lease, prepared) = (request.lease, &request.prepared);
    ensure!(media.spans() == prepared.keys.spans(), "encoded spans differ from restored request");
    for index in requests.images(lease)?.needed(request.resume, prepared.tokens.len())? {
        let rows = media.span_features(index).context("encoded span missing")?;
        ensure!(rows.len() == media.spans()[index].len * IMAGE_ROW_BYTES,
            cuteafd_api::openai::NativeFailure::Unavailable("invalid V4.1 feature reply".into()));
        requests.install_image_features(lease, index, rows.to_vec())?;
    }
    Ok(())
}

/// The client-facing failure for a media error: unavailable for encoder
/// faults, timeouts and saturation, a bad request for malformed input.
pub(super) fn media_failure(error: MediaError) -> anyhow::Error {
    use cuteafd_api::openai::NativeFailure;
    anyhow::anyhow!(match error {
        MediaError::Encoder(_) | MediaError::QueueFull | MediaError::CacheFull { .. } =>
            NativeFailure::Unavailable(format!("vision encoding failed: {error}")),
        error => NativeFailure::BadRequest(error.to_string()),
    })
}

/// Stop independent lanes for admission only when it can make progress. In
/// particular, a full KV pool plus a nonempty HTTP queue must not repeatedly
/// drain both lanes before they have executed another token.
#[derive(Clone, Copy, Default)]
pub(super) struct Wake<'p> {
    pub media_pending: bool,
    pub media_slots: usize,
    /// Admissible work waits host-side: image requests for an encoder waiter
    /// slot, or prompts deferred behind another's pending prompt snapshot.
    pub host_pending: bool,
    /// The deferred request and the release epoch it waits past.
    pub retry: Option<(&'p NativeRequest, u64)>,
    /// Prompts wait in the decode-share queue: the lanes owe decode time until
    /// this instant, then stop at their next completed boundary for a prefill
    /// round. None with share 0 (no prompt waits across a decode round).
    pub prefill_due: Option<Instant>,
    /// Shared paired-RTX GPU turn when a co-resident in-process sidecar is active.
    pub gpu_turn: Option<&'p crate::shared::gpu_turn::GpuTurn>,
}
impl Wake<'_> {
    pub fn poll_media(self, completed_rounds: u64) -> bool {
        self.media_pending && completed_rounds > 0
    }
    /// Yield at a completed lane boundary when a co-resident sidecar waits on the paired GPU turn.
    pub fn gpu_turn_waiting(self, completed_rounds: u64) -> bool {
        completed_rounds > 0
            && self.gpu_turn.is_some_and(crate::shared::gpu_turn::GpuTurn::has_waiters)
    }
    /// A completed lane round passed the decode share's debt (one round at least).
    pub fn prefill_due(self, completed_rounds: u64) -> bool {
        completed_rounds > 0 && self.prefill_due.is_some_and(|due| Instant::now() >= due)
    }
    /// `epoch` is the current release epoch: a deferred request retries once
    /// it moved (a request retired) or its client left.
    pub fn ready(self, active: usize, slots: usize, queued: bool, epoch: u64) -> bool {
        match self.retry {
            Some((job, _)) if job.events.is_closed() => true,
            Some((_, blocked)) => active + self.media_slots < slots && epoch != blocked,
            None => active + self.media_slots < slots && (queued || self.host_pending),
        }
    }
}

pub(super) fn remaining_budget(
    tokens: usize,
    remaining_output: usize,
    committed: u64,
) -> Result<u32> {
    let end = tokens
        .checked_add(remaining_output)
        .context("request token budget overflow")?;
    let append = (end as u64)
        .checked_sub(committed)
        .context("cache exceeds request token budget")?;
    Ok(append
        .try_into()
        .context("request token budget exceeds u32")?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_ids(tokens: Vec<u32>) -> NativeRequest {
        use cuteafd_api::openai::probe::{Probe, ProbeSpec};
        let (mut job, _) = request();
        job.probe = Some(Probe::new(ProbeSpec { prompt_ids: Some(tokens), ..Default::default() }));
        job
    }

    // Exercise the same request-local handoff/continue boundary as the scheduler,
    // without constructing CUDA state. A rejected request must not hide its successor.
    fn reject_then_admit(bad: NativeRequest, limits: cuteafd_api::openai::NativeLimits)
        -> cuteafd_api::openai::NativeFailure {
        let (events, mut output) = mpsc::unbounded_channel();
        let jobs = [bad, with_ids(vec![1])];
        let mut admitted = 0;
        for mut job in jobs {
            job.events = events.clone();
            let Some(prepared) = crate::shared::api::admission_result(&events,
                Prepared::new(job, std::path::Path::new("/unused-probe-snapshot"), limits)) else { continue; };
            assert_eq!(prepared.request.tokens, [1]);
            admitted += 1;
        }
        assert_eq!(admitted, 1, "admission must continue after rejecting a client request");
        let failure = output.try_recv().unwrap().unwrap_err();
        assert!(output.try_recv().is_err(), "reject only the bad request");
        failure
    }

    fn assert_too_long(failure: cuteafd_api::openai::NativeFailure, tokens: usize, maximum: usize) {
        let cuteafd_api::openai::NativeFailure::PromptTooLong(long) = failure else { panic!("{failure:?}") };
        assert_eq!((long.tokens, long.maximum), (tokens, maximum));
        // A pool smaller than the context lowers it further.
        assert_eq!(long.within(maximum - 1).maximum, maximum - 2);
    }

    #[test]
    fn oversized_prompt_is_reported_as_a_bad_request() {
        let limits = cuteafd_api::openai::NativeLimits::new(8, 4).unwrap();
        for tokens in [8, 9] {
            assert_too_long(reject_then_admit(with_ids(vec![1; tokens]), limits), tokens, 7);
        }
        assert!(Prepared::new(with_ids(vec![1; 7]), std::path::Path::new("/unused-probe-snapshot"), limits).is_ok());
    }

    #[test]
    fn malformed_image_prompt_is_a_bad_request_and_next_request_survives() {
        let mut job = with_ids(vec![1]); // No placeholder for the supplied image.
        job.images.push(cuteafd_loader_io::V41Image::from_rgb(1, 1, &[0, 0, 0]).unwrap());
        let failure = reject_then_admit(job, cuteafd_api::openai::NativeLimits::new(1024, 4).unwrap());
        assert!(matches!(failure, cuteafd_api::openai::NativeFailure::BadRequest(_)), "{failure:?}");
    }

    #[test]
    fn foreign_prepared_images_are_rejected_with_or_without_native_payloads() -> Result<()> {
        use cuteafd_loader_io::media::{DecodedPixels, EncoderId, ImageFamily, ProcessorConfig, RgbImage};
        let group = ProcessorConfig::for_family(ImageFamily::Qwen).prepare_group(
            DecodedPixels::Rgb(RgbImage { width: 1, height: 1, data: vec![1, 2, 3] }), EncoderId([7; 32]))?;
        for mixed in [false, true] {
            let mut job = with_ids(vec![cuteafd_loader_io::V41_IMAGE_TOKEN_ID]);
            if mixed { job.images.push(cuteafd_loader_io::V41Image::from_rgb(1, 1, &[1, 2, 3])?); }
            job.media = group.images.clone();
            let failure = reject_then_admit(job, Default::default());
            assert!(matches!(failure, cuteafd_api::openai::NativeFailure::BadRequest(_)));
        }
        Ok(())
    }

    #[test]
    fn native_images_keep_job_order_and_replay_barriers_after_expansion() -> Result<()> {
        use crate::families::deepseek_v41::v41_requests::RequestImages;
        use cuteafd_loader_io::{V41Image, V41_IMAGE_TOKEN_ID as IMAGE};
        let (mut job, _rx) = request();
        job.images = vec![V41Image::from_rgb(1, 1, &[1, 2, 3])?, V41Image::from_rgb(1, 1, &[4, 5, 6])?];
        let ids: Vec<_> = job.images.iter().map(|image| *image.identity()).collect();
        let first_patches = job.images[0].patches().as_ptr();
        let mut tokens = vec![42, IMAGE, 7, IMAGE];
        tokens.extend(43..180);
        let (prompt, media, jobs) = prepare(job, tokens, Default::default())?;
        assert!(prompt.job.images.is_empty());
        assert_eq!(prompt.job.stop_token_ids, [1]);
        assert_eq!(media.spans(), prompt.keys.spans());
        assert_eq!(media.spans().len(), 2);
        assert_eq!(jobs.len(), 2);
        assert_eq!(jobs[0].image_input()?.1.as_ptr(), first_patches);
        for (i, span) in media.spans().iter().enumerate() {
            assert_eq!(span.key.bytes(), &ids[i]);
            assert_eq!((jobs[i].key, jobs[i].tokens), (span.key, span.len));
            let range = span.start..span.checked_end().unwrap();
            assert!(prompt.tokens[range.clone()].iter().all(|&t| t == IMAGE));
            assert!(prompt.keys.tokens()[range].iter().all(|&t| t >= 0x8000_0000));
        }
        // Bounded replay must reconstruct the three preceding Engram rows
        // from image barriers and text, independent of encoder residency.
        let resume = media.spans()[1].start;
        let common = media.spans()[1].checked_end().unwrap() + 130;
        let replay = super::super::super::prefix::plan(cuteafd_engine::prefix::RestoreCandidate {
            common, snapshot_end: common + 1, target_end: prompt.tokens.len(), resume: common - 128,
            media: media.spans(), saved_media: media.spans(),
        });
        assert_eq!(replay.resume(), common - 128);
        let images = RequestImages::from_media(media.spans())?;
        assert_eq!(images.mask((resume - 3) as u64, 3)?, Some(vec![true, true, false]));
        assert_eq!(images.mask((replay.resume() - 3) as u64, 3)?, Some(vec![true, false, false]));
        assert_eq!(images.needed(resume, prompt.tokens.len())?, vec![1]);
        assert_eq!(images.needed(replay.resume(), prompt.tokens.len())?, Vec::<usize>::new());
        Ok(())
    }

    #[test]
    fn text_admission_preserves_control_ids_and_explicit_stops() -> Result<()> {
        let (mut job, _rx) = request();
        job.stop_token_ids = vec![3, 7];
        let (prompt, media, jobs) = prepare(job, vec![1, cuteafd_loader_io::V41_IMAGE_TOKEN_ID], Default::default())?;
        assert!(media.spans().is_empty() && jobs.is_empty());
        assert_eq!(prompt.keys.tokens(), prompt.tokens);
        assert_eq!(prompt.job.stop_token_ids, [3, 7]);
        Ok(())
    }

    #[test]
    fn expanded_image_over_context_is_a_bad_request_and_next_request_survives() {
        let image = || cuteafd_loader_io::V41Image::from_rgb(1, 1, &[0, 0, 0]).unwrap();
        let rows = image().grid().tokens();
        let job = || {
            let mut job = with_ids(vec![cuteafd_loader_io::V41_IMAGE_TOKEN_ID]);
            job.images.push(image());
            job
        };
        // One token too many fails in expansion, a full context at the output check: the same maximum.
        for context in [rows - 1, rows] {
            let limits = cuteafd_api::openai::NativeLimits::new(context as u32, 4).unwrap();
            assert_too_long(reject_then_admit(job(), limits), rows, context - 1);
        }
        let limits = cuteafd_api::openai::NativeLimits::new(rows as u32 + 1, 4).unwrap();
        assert!(Prepared::new(job(), std::path::Path::new("/unused-probe-snapshot"), limits).is_ok());
    }

    #[test]
    fn tokenizer_text_failure_is_request_local_but_load_and_span_faults_are_server_errors() -> Result<()> {
        use cuteafd_api::openai::NativeFailure;
        let dir = tempfile::tempdir()?;
        // Deliberately omit the WordLevel unknown token: only out-of-vocabulary text fails.
        std::fs::write(dir.path().join("tokenizer.json"), r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"ok":0},"unk_token":"[UNK]"}}"#)?;
        let (events, mut output) = mpsc::unbounded_channel();
        let limits = cuteafd_api::openai::NativeLimits::new(8, 4)?;
        let mut admitted = 0;
        for text in ["missing", "ok"] {
            let (mut job, _) = request();
            job.prompt = text.into();
            if crate::shared::api::admission_result(&events, Prepared::new(job, dir.path(), limits)).is_some() {
                admitted += 1;
            }
        }
        assert_eq!(admitted, 1);
        assert!(matches!(output.try_recv()?, Err(NativeFailure::BadRequest(_))));
        let (mut job, _) = request();
        job.prompt = "ok".into();
        job.literal_spans = vec![0..3]; // Spans are generated by the server's template shim.
        let error = Prepared::new(job, dir.path(), limits).err().unwrap();
        assert!(matches!(NativeFailure::from_admission_error(error), NativeFailure::Worker(_)));
        let (job, _) = request();
        let error = Prepared::new(job, &dir.path().join("missing"), limits).err().unwrap();
        assert!(matches!(NativeFailure::from_admission_error(error), NativeFailure::Worker(_)));
        Ok(())
    }

    #[test]
    fn media_wake_waits_for_committed_round_and_text_fast_loop_is_unchanged() {
        let media = Wake { media_pending:true, ..Default::default() };
        assert!(!media.poll_media(0));
        assert!(media.poll_media(1));
        let full = Wake { media_pending:true, media_slots:2, ..Default::default() };
        assert!(!full.ready(14, 16, true, 0));
        assert!(full.ready(13, 16, true, 0));
        assert!(!Wake::default().ready(16, 16, true, 0));
        let backlog = Wake { host_pending:true, ..Default::default() };
        assert!(backlog.ready(1, 16, false, 0));
        assert!(!backlog.ready(16, 16, false, 0));
        assert!(!Wake::default().poll_media(1));
        assert!(!Wake::default().poll_media(u64::MAX));
    }
    /// Waiting prompts stop the lanes once the owed decode time has passed,
    /// after one completed round at least; nothing waits: no stop.
    #[test]
    fn owed_decode_time_stops_lanes_after_a_completed_round() {
        let past = Wake { prefill_due: Some(Instant::now()), ..Default::default() };
        assert!(!past.prefill_due(0), "one round at least");
        assert!(past.prefill_due(1));
        let future = Wake { prefill_due: Some(Instant::now() + Duration::from_secs(60)), ..Default::default() };
        assert!(!future.prefill_due(5));
        assert!(!Wake::default().prefill_due(u64::MAX), "share 0 never stops for prefill");
    }
    /// A prompt deferred behind another's pending prompt snapshot (a prefix
    /// waiter) wakes the lanes like a host-side image backlog: with nothing
    /// else to do it would wait a whole active generation (#976 review A2).
    #[test]
    fn a_prefix_waiter_wakes_the_lanes_at_a_free_slot() {
        let waiter = Wake { host_pending: true, ..Default::default() };
        assert!(waiter.ready(1, 16, false, 0), "an empty HTTP queue still admits the waiter");
        assert!(!waiter.ready(16, 16, false, 0), "no slot: keep decoding");
        assert!(!Wake::default().ready(1, 16, false, 0));
    }
    #[test]
    fn parked_image_limit_preserves_a_text_slot() -> Result<()> {
        assert_eq!(bounded_image_admissions(16, 2)?, 2);
        assert_eq!(bounded_image_admissions(2, 4)?, 1);
        assert_eq!(bounded_image_admissions(1, 2)?, 1);
        assert!(bounded_image_admissions(16, 0).is_err());
        assert!(bounded_image_admissions(16, 5).is_err());
        Ok(())
    }
    fn request() -> (NativeRequest, mpsc::UnboundedReceiver<std::result::Result<InferenceChunk, cuteafd_api::openai::NativeFailure>>) {
        crate::shared::qwen::scheduler::testing::native_request("", 1)
    }
    #[test]
    fn blocked_admission_does_not_join_lanes_until_a_request_retires() {
        let (job, _output) = request();
        let blocked = Wake { retry: Some((&job, 7)), ..Wake::default() };
        // No retirement since the request was deferred: lanes keep decoding.
        assert!(!blocked.ready(2, 16, true, 7));
        assert!(!blocked.ready(2, 16, false, 7));
        // A request retired: stop for admission even with an empty channel.
        assert!(blocked.ready(1, 16, false, 8));
        assert!(!Wake::default().ready(16, 16, true, 0));
        assert!(!Wake::default().ready(2, 16, false, 0));
        assert!(Wake::default().ready(2, 16, true, 0));
    }
    #[test]
    fn cancelled_pending_request_wakes_admission_without_waiting_for_retirement() {
        let (job, output) = request();
        let wake = Wake { retry: Some((&job, 3)), ..Wake::default() };
        assert!(!wake.ready(2, 16, true, 3));
        drop(output);
        assert!(wake.ready(2, 16, true, 3));
    }
    #[test]
    fn budget_includes_uncommitted_anchor_and_entire_output_allowance() -> Result<()> {
        assert_eq!(remaining_budget(100, 20, 0)?, 120);
        assert_eq!(remaining_budget(101, 19, 100)?, 20);
        assert_eq!(remaining_budget(108, 12, 107)?, 13);
        assert_eq!(remaining_budget(120, 0, 120)?, 0);
        assert!(remaining_budget(120, 0, 121).is_err());
        assert!(remaining_budget(usize::MAX, 1, 0).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB and CUDA"]
    fn native_output_budget_detects_pressure_before_prefill() -> Result<()> {
        use crate::families::deepseek_v41::v41_backbone_cache::BackboneCache;
        let lib = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let mut cache =
            BackboneCache::new(&lib, 2, [2; 4], BackboneCache::device_bytes(2, [2; 4])?)?;
        let first = cache.begin_request(0, 1)?;
        let second = cache.begin_request(1, 2)?;
        // Both 256-token prompts fit, but their 256-token output allowances do
        // not. The old prompt-only admission would discover this during decode.
        cache.check_append_capacity(&[(first, 256), (second, 256)])?;
        let budget = remaining_budget(256, 256, 0)?;
        let error = cache
            .check_append_capacity(&[(first, budget), (second, budget)])
            .unwrap_err();
        assert!(error
            .downcast_ref::<crate::families::deepseek_v41::v41_compressor::SourcePoolExhausted>()
            .is_some());
        // A failed check must return its temporary reservations. Either request
        // can run alone, and the other can be retried after its peer retires.
        cache.check_append_capacity(&[(first, budget)])?;
        cache.release(&[first])?;
        cache.check_append_capacity(&[(second, budget)])?;
        cache.release(&[second])?;
        Ok(())
    }
}
