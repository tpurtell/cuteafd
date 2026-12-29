use super::{
    round_frontier, stats::Latencies, EmbeddingCache, EmbeddingLease, EncodeJob, EncoderClient,
    EncoderTicket, MediaKey, MediaError, MediaStats, RequestMedia,
};
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::time::{Duration, Instant};

/// A waiter contains host descriptors only, never a placement, pages, or a state-slot lease.
#[derive(Debug)]
pub struct MediaWaiter<T> {
    pub job: T,
    pub media: RequestMedia,
    prepared: HashMap<MediaKey, EncodeJob>,
    resume: usize,
    retries: u8,
    cold: bool,
    submit_waited: bool,
    last_turn: u64,
    pins: Vec<EmbeddingLease>,
    error: Option<MediaError>,
    encode_ms: f64,
    encoded: bool,
}
impl<T> MediaWaiter<T> {
    pub fn new(
        job: T,
        media: RequestMedia,
        prepared: Vec<EncodeJob>,
        peek_resume: usize,
    ) -> Result<Self, MediaError> {
        if peek_resume > media.prompt_len() {
            return Err(MediaError::Spans);
        }
        let mut inputs = HashMap::new();
        for image in prepared {
            image.validate()?;
            if inputs.get(&image.key).is_some_and(|old| old != &image) {
                return Err(MediaError::Spans);
            }
            inputs.entry(image.key).or_insert(image);
        }
        for span in media.spans() {
            let image = inputs
                .get(&span.key)
                .ok_or(MediaError::NotReady(span.key))?;
            if image.tokens != span.len || image.feature_bytes()? != span.len * media.row_bytes() {
                return Err(MediaError::Features);
            }
        }
        let resume = round_frontier(peek_resume, media.spans());
        Ok(Self {
            job,
            media,
            prepared: inputs,
            resume,
            retries: 0,
            cold: false,
            submit_waited: false,
            last_turn: 0,
            pins: Vec::new(),
            error: None,
            encode_ms: 0.0,
            encoded: false,
        })
    }
    /// Convert a text-only waiter (no media spans and no encode jobs) directly
    /// into [`MediaReady`] without touching the bounded [`MediaAdmission`] queue.
    /// Waiters with any media span or encode job are returned unchanged so
    /// embedding-cache lookup, prefix-skip accounting, and queue backpressure
    /// stay intact.
    pub fn into_ready(self) -> Result<MediaReady<T>, Self> {
        if self.media.spans().is_empty()
            && self.prepared.is_empty()
            && self.pins.is_empty()
            && self.error.is_none()
        {
            Ok(MediaReady { waiter: self })
        } else {
            Err(self)
        }
    }
    fn missing(&self) -> impl Iterator<Item = MediaKey> + '_ {
        self.media
            .needed(self.resume, self.media.prompt_len())
            .filter(|s| !self.media.has_features(s.key))
            .map(|s| s.key)
    }
}
/// The scheduler may attempt normal prefix admission only after this is returned.
#[derive(Debug)]
pub struct MediaReady<T> {
    waiter: MediaWaiter<T>,
}
impl<T> MediaReady<T> {
    /// Native work awaited by this request, not queue or LM latency.
    pub fn encoding(&self) -> (bool, f64) {
        (self.waiter.encoded, self.waiter.encode_ms)
    }
    pub fn job(&self) -> &T {
        &self.waiter.job
    }
    pub fn media(&self) -> &RequestMedia {
        &self.waiter.media
    }
    pub fn resume(&self) -> usize {
        self.waiter.resume
    }
    pub fn cold(&self) -> bool {
        self.waiter.cold
    }
    pub fn retries(&self) -> u8 {
        self.waiter.retries
    }
    pub fn into_parts(self) -> (T, RequestMedia) {
        (self.waiter.job, self.waiter.media)
    }

    /// Admission rechecks the prefix after encoding. If it lost rows, release the attempted
    /// placement/KV/state slot BEFORE re-enqueueing the returned waiter. At most two such
    /// retries; the third materializes the whole prompt and requires cache-bypassing admission.
    pub fn reconcile(mut self, actual_resume: usize) -> Result<Self, MediaWaiter<T>> {
        let actual = round_frontier(
            actual_resume.min(self.waiter.media.prompt_len()),
            self.waiter.media.spans(),
        );
        if self
            .waiter
            .media
            .ready(actual, self.waiter.media.prompt_len())
        {
            self.waiter.resume = actual;
            return Ok(self);
        }
        self.waiter.retries = self.waiter.retries.saturating_add(1);
        self.waiter.cold |= self.waiter.retries > 2;
        self.waiter.resume = if self.waiter.cold { 0 } else { actual };
        Err(self.waiter)
    }
}

#[derive(Debug)]
pub enum MediaPoll<T> {
    Empty,
    Pending,
    Ready(MediaReady<T>),
    Failed(T, MediaError),
}
struct Flight {
    ticket: Option<EncoderTicket>,
    temporal: bool,
    queued_at: Instant,
    submitted_at: Option<Instant>,
    _pin: EmbeddingLease,
}

/// A bounded media_pending queue and one in-flight encode per modality-tagged MediaKey, shared across requests.
/// poll is nonblocking and ready requests may pass a slower encoder job (decode stays runnable).
/// Encoder queue saturation keeps reservations pinned and retries submission in pending order.
pub struct MediaAdmission<T, C: EncoderClient> {
    pub cache: EmbeddingCache,
    encoder: C,
    pending: VecDeque<MediaWaiter<T>>,
    flights: HashMap<MediaKey, Flight>,
    capacity: usize,
    max_images: usize,
    temporal_limit: Option<usize>,
    temporal_job: fn(&EncodeJob) -> bool,
    max_tokens: usize,
    encodes: u64,
    submit_timeout: Duration,
    encode_timeout: Duration,
    encode_timeouts: u64,
    submit_waits: u64,
    submit_timeouts: u64,
    skipped: u64,
    latencies: Latencies,
}
impl<T, C: EncoderClient> MediaAdmission<T, C> {
    pub fn new(cache: EmbeddingCache, encoder: C, capacity: usize) -> Self {
        Self {
            cache,
            encoder,
            pending: VecDeque::new(),
            flights: HashMap::new(),
            capacity,
            max_images: 16,
            temporal_limit: None,
            temporal_job: |job| matches!(job.image_input(), Ok(([2, _, _], _))),
            max_tokens: 32768,
            encodes: 0,
            submit_timeout: Duration::from_secs(60),
            encode_timeout: Duration::from_secs(60),
            encode_timeouts: 0,
            submit_waits: 0,
            submit_timeouts: 0,
            skipped: 0,
            latencies: Latencies::default(),
        }
    }
    pub fn set_encode_timeout(&mut self, timeout: Duration) {
        self.encode_timeout = timeout;
    }
    pub fn set_submit_timeout(&mut self, timeout: Duration) {
        self.submit_timeout = timeout;
    }
    pub fn set_encode_limits(&mut self, images: usize, tokens: usize) {
        self.max_images = images;
        self.max_tokens = tokens;
    }
    /// Temporal grids share one encoder turn per pair. Independent still
    /// requests retain their own (usually smaller) input count limit.
    pub fn set_temporal_limit(&mut self, pairs: usize) {
        self.temporal_limit = Some(pairs);
    }

    /// Some paired-frame towers consume two RGB planes for a single T=1
    /// model grid. Keep that wire geometry intact while sharing queue fairness.
    pub fn set_temporal_layout(&mut self, pairs: usize, is_pair: fn(&EncodeJob) -> bool) {
        self.set_temporal_limit(pairs);
        self.temporal_job = is_pair;
    }

    pub fn encoder(&self) -> &C {
        &self.encoder
    }
    pub fn encoder_mut(&mut self) -> &mut C {
        &mut self.encoder
    }
    pub fn len(&self) -> usize {
        self.pending.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }
    /// Drain all queued waiters, cancelling any in-flight encoder tickets and
    /// pruning reservations.
    pub fn drain_pending(&mut self) -> Vec<T> {
        let jobs = self.pending.drain(..).map(|waiter| waiter.job).collect();
        self.cancel_unused();
        self.cache.prune_reservations();
        jobs
    }
    pub fn enqueue(
        &mut self,
        mut waiter: MediaWaiter<T>,
    ) -> Result<(), (MediaWaiter<T>, MediaError)> {
        if self.pending.len() >= self.capacity {
            return Err((waiter, MediaError::QueueFull));
        }
        match self.prepare(&mut waiter) {
            Ok(()) => {
                if waiter.retries == 0 {
                    self.skipped += waiter
                        .media
                        .spans()
                        .iter()
                        .filter(|s| s.checked_end().unwrap() <= waiter.resume)
                        .count() as u64;
                }
                self.pending.push_back(waiter);
                Ok(())
            }
            Err(error) => {
                waiter.pins.clear();
                self.cancel_unused();
                self.cache.prune_reservations();
                Err((waiter, error))
            }
        }
    }
    fn prepare(&mut self, waiter: &mut MediaWaiter<T>) -> Result<(), MediaError> {
        let keys: BTreeSet<_> = waiter.media.spans().iter().map(|s| s.key).collect();
        for key in keys {
            // Touch even images fully restored by the prefix. Pin while this request exists.
            if !waiter.media.has_features(key) {
                if let Some(lease) = self.cache.get(key) {
                    waiter.media.attach(lease)?;
                }
            }
        }
        let missing: BTreeSet<_> = waiter.missing().collect();
        let new: Vec<_> = missing
            .iter()
            .filter(|key| !self.flights.contains_key(key))
            .copied()
            .collect();
        let tokens = new
            .iter()
            .try_fold(0usize, |n, key| n.checked_add(waiter.prepared[key].tokens))
            .ok_or(MediaError::Features)?;
        let pairs = self.temporal_limit.map_or(0, |_| new.iter()
            .filter(|key| (self.temporal_job)(&waiter.prepared[key])).count());
        // Mixed requests must independently fit both limits. Never let a
        // temporal group lift the ordinary still-image allowance.
        let (images, max_images) = match self.temporal_limit {
            Some(limit) if pairs > limit || pairs == new.len() => (pairs, limit),
            _ => (new.len() - pairs, self.max_images),
        };
        if images > max_images || tokens > self.max_tokens {
            return Err(MediaError::EncodeLimit {
                images,
                tokens,
                max_images,
                max_tokens: self.max_tokens,
            });
        }
        // Admit every output reservation before submitting any allocation-producing work.
        for key in &missing {
            let bytes = waiter.prepared[key].feature_bytes()?;
            waiter.pins.push(self.cache.reserve(*key, bytes)?);
        }
        let queued = self.flights.values().any(|flight| flight.ticket.is_none());
        for &key in &new {
            let pin = self
                .cache
                .reserve(key, waiter.prepared[&key].feature_bytes()?)?;
            let temporal = self.temporal_limit.is_some()
                && (self.temporal_job)(&waiter.prepared[&key]);
            self.flights.insert(key, Flight { temporal, ticket: None, queued_at: Instant::now(), submitted_at: None, _pin: pin });
        }
        // A newcomer goes just ahead of the most recent turn. A stream
        // of new arrivals cannot indefinitely displace older waiters.
        waiter.last_turn = self.encodes.saturating_sub(1);
        if queued {
            self.mark_submit_wait(waiter);
            return Ok(());
        }
        for key in new {
            match self.encoder.submit(waiter.prepared[&key].clone()) {
                Ok(ticket) => {
                    let flight = self.flights.get_mut(&key).unwrap();
                    flight.ticket = Some(ticket);
                    flight.submitted_at = Some(Instant::now());
                    self.encodes += 1;
                    waiter.last_turn = self.encodes;
                }
                Err(MediaError::QueueFull) => {
                    self.mark_submit_wait(waiter);
                    break;
                }
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }
    fn mark_submit_wait(&mut self, waiter: &mut MediaWaiter<T>) {
        let blocked = waiter
            .missing()
            .any(|key| self.flights.get(&key).is_some_and(|flight| flight.ticket.is_none()));
        if blocked && !waiter.submit_waited {
            waiter.submit_waited = true;
            self.submit_waits += 1;
        }
    }
    fn expire_submissions(&mut self) {
        for waiter in &mut self.pending {
            if waiter.error.is_some() { continue; }
            let unsubmitted: Vec<_> = waiter
                .missing()
                .filter_map(|key| self.flights.get(&key))
                .filter(|flight| flight.ticket.is_none()).collect();
            if unsubmitted.is_empty() { continue; }
            if !waiter.submit_waited {
                waiter.submit_waited = true;
                self.submit_waits += 1;
            }
            if unsubmitted.iter().any(|flight| flight.queued_at.elapsed() >= self.submit_timeout) {
                waiter.error = Some(MediaError::QueueFull);
                self.submit_timeouts += 1;
            }
        }
    }
    fn submit_pending(&mut self, progressed: &mut [bool; 2]) {
        // Prefer the least recently served request. A busy clip lane
        // must not stop another request from using the still queue.
        let fair = self.temporal_limit.is_some();
        let order = fair.then(|| {
            let mut order: Vec<_> = (0..self.pending.len()).collect();
            order.sort_by_key(|&i| self.pending[i].last_turn);
            order
        });
        for i in 0..self.pending.len() {
            let waiter = &mut self.pending[order.as_ref().map_or(i, |indices| indices[i])];
            if waiter.error.is_some() { continue; }
            let keys: BTreeSet<_> = waiter.missing().collect();
            for key in keys {
                let Some(flight) = self.flights.get_mut(&key).filter(|f| f.ticket.is_none()) else { continue };
                match self.encoder.submit(waiter.prepared[&key].clone()) {
                    Ok(ticket) => {
                        flight.ticket = Some(ticket);
                        flight.submitted_at = Some(Instant::now());
                        self.encodes += 1;
                        progressed[usize::from(flight.temporal)] = true;
                        waiter.last_turn = self.encodes;
                        if fair { break; }
                    }
                    Err(MediaError::QueueFull) if fair => break,
                    Err(MediaError::QueueFull) => return,
                    Err(error) => { waiter.error = Some(error); break; }
                }
            }
        }
    }
    /// Keep a temporal encoder moving even when no LM slot can be
    /// assigned. Ready results stay pinned until normal admission.
    pub fn progress_temporal(&mut self, cancelled: impl FnMut(&T) -> bool) {
        if self.temporal_limit.is_some() && !self.pending.is_empty() {
            self.advance(cancelled);
        }
    }

    fn advance(&mut self, mut cancelled: impl FnMut(&T) -> bool) {
        let mut progressed = [false; 2];
        self.pending.retain(|w| !cancelled(&w.job));
        self.cancel_unused();
        let keys: Vec<_> = self.flights.keys().copied().collect();
        for key in keys {
            let Some(ticket) = self.flights[&key].ticket else { continue };
            let result = match self.encoder.poll(ticket) {
                Some(result) => result,
                None if self.flights[&key].submitted_at
                    .is_some_and(|submitted| submitted.elapsed() >= self.encode_timeout) => {
                    self.encoder.cancel(ticket);
                    self.encode_timeouts += 1;
                    Err(MediaError::Encoder("encode timed out".into()))
                }
                None => continue,
            };
            let flight = self.flights.remove(&key).unwrap();
            let result = result.and_then(|output| {
                if output.key != key {
                    return Err(MediaError::Features);
                }
                let lease = self.cache.complete(key, output.features)?;
                self.latencies.record(output.elapsed_ms);
                progressed[usize::from(flight.temporal)] = true;
                Ok((lease, output.elapsed_ms))
            });
            for waiter in &mut self.pending {
                if waiter.error.is_some() { continue; }
                if !waiter.missing().any(|k| k == key) {
                    continue;
                }
                match &result {
                    Ok((lease, elapsed_ms)) => {
                        waiter.encoded = true;
                        waiter.encode_ms += elapsed_ms;
                        if let Err(error) = waiter.media.attach(lease.clone()) {
                            waiter.error = Some(error);
                        }
                    }
                    Err(error) => waiter.error = Some(error.clone()),
                }
            }
        }
        self.submit_pending(&mut progressed);
        // Bound inactivity, rather than the cumulative time of up to
        // 256 successful pair encodes. Submitted jobs keep their own
        // absolute timeout, even as other jobs make progress.
        if self.temporal_limit.is_some() && progressed.contains(&true) {
            let now = Instant::now();
            for flight in self.flights.values_mut().filter(|f| f.ticket.is_none()) {
                // A stream of stills cannot mask a stuck clip queue, or vice versa.
                if progressed[usize::from(flight.temporal)] {
                    flight.queued_at = now;
                }
            }
        }
        self.expire_submissions();
    }

    /// Call once per serve-loop step. Cancelled requests do not hold up later ones.
    pub fn poll(&mut self, cancelled: impl FnMut(&T) -> bool) -> MediaPoll<T> {
        self.advance(cancelled);
        let ready = self
            .pending
            .iter()
            .position(|w| w.error.is_some() || w.media.ready(w.resume, w.media.prompt_len()));
        let Some(index) = ready else {
            self.cache.prune_reservations();
            return if self.pending.is_empty() {
                MediaPoll::Empty
            } else {
                MediaPoll::Pending
            };
        };
        let result = {
            let mut waiter = self.pending.remove(index).unwrap();
            waiter.pins.clear(); // ready features now hold their own leases
            if let Some(error) = waiter.error.take() {
                MediaPoll::Failed(waiter.job, error)
            } else {
                MediaPoll::Ready(MediaReady { waiter })
            }
        };
        self.cancel_unused();
        self.cache.prune_reservations();
        result
    }
    fn cancel_unused(&mut self) {
        if self.flights.is_empty() { return; }
        // With hundreds of pairs avoid re-walking every span per flight.
        let needed = self.temporal_limit.map(|_| self.pending.iter()
            .filter(|w| w.error.is_none()).flat_map(MediaWaiter::missing).collect::<BTreeSet<_>>());
        let unused: Vec<_> = self
            .flights
            .keys()
            .filter(|&&key| {
                if let Some(keys) = &needed { return !keys.contains(&key); }
                !self.pending.iter().any(|w| {
                    w.error.is_none() && w.missing().any(|k| k == key)
                })
            })
            .copied()
            .collect();
        for key in unused {
            if let Some(flight) = self.flights.remove(&key) {
                if let Some(ticket) = flight.ticket { self.encoder.cancel(ticket); }
            }
        }
    }
    pub fn stats(&self, media_key_collisions: u64, memo_hits: u64) -> MediaStats {
        let (encode_ms_p50, encode_ms_p99) = self.latencies.percentiles();
        MediaStats {
            encodes: self.encodes,
            submit_waits: self.submit_waits,
            submit_timeouts: self.submit_timeouts,
            encode_timeouts: self.encode_timeouts,
            encode_ms_p50,
            encode_ms_p99,
            cache_hits: self.cache.hits(),
            cache_bytes: self.cache.bytes(),
            memo_hits,
            prefix_skipped_images: self.skipped,
            media_key_collisions,
            pending: self.pending.len(),
        }
    }
}
impl<T, C: EncoderClient> Drop for MediaAdmission<T, C> {
    fn drop(&mut self) {
        for flight in self.flights.values() {
            if let Some(ticket) = flight.ticket { self.encoder.cancel(ticket); }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::{FakeEncoder, ImageKey, MediaSpan};
    use std::sync::Arc;
    fn waiter(id: usize, keys: &[u8], resume: usize) -> MediaWaiter<usize> {
        let spans = keys
            .iter()
            .enumerate()
            .map(|(i, &k)| MediaSpan {
                start: i * 2,
                len: 2,
                key: ImageKey([k; 32]).into(),
            })
            .collect();
        let media = RequestMedia::new(spans, 2, keys.len() * 2).unwrap();
        let jobs = keys
            .iter()
            .map(|&k| EncodeJob::image(ImageKey([k; 32]), [1, 2, 2], Arc::from([k; 12]), 2, 2))
            .collect();
        MediaWaiter::new(id, media, jobs, resume).unwrap()
    }
    fn ready<T>(poll: MediaPoll<T>) -> MediaReady<T> {
        match poll {
            MediaPoll::Ready(ready) => ready,
            _ => panic!("not ready"),
        }
    }
    struct SaturatedEncoder {
        inner: FakeEncoder,
        full_submits: usize,
        fail_submit: bool,
        order: Vec<MediaKey>,
        cancellations: Arc<std::sync::atomic::AtomicUsize>,
    }
    impl SaturatedEncoder {
        fn new(full_submits: usize) -> Self {
            Self { inner: FakeEncoder::default(), full_submits, fail_submit: false,
                order: Vec::new(), cancellations: Arc::default() }
        }
    }
    impl EncoderClient for SaturatedEncoder {
        fn submit(&mut self, job: EncodeJob) -> Result<EncoderTicket, MediaError> {
            if self.full_submits > 0 {
                self.full_submits -= 1;
                return Err(MediaError::QueueFull);
            }
            if self.fail_submit { return Err(MediaError::Encoder("submit failed".into())); }
            if self.inner.pending() >= 1 { return Err(MediaError::QueueFull); }
            self.order.push(job.key);
            self.inner.submit(job)
        }
        fn poll(&mut self, ticket: EncoderTicket) -> Option<Result<super::super::EncodeOutput, MediaError>> {
            self.inner.poll(ticket)
        }
        fn cancel(&mut self, ticket: EncoderTicket) {
            self.cancellations.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.cancel(ticket);
        }
    }

    fn clip(id: usize, keys: &[u8], resume: usize) -> MediaWaiter<usize> {
        let mut request = waiter(id, keys, resume);
        for job in request.prepared.values_mut() {
            let super::super::EncodeInput::Image { grid, .. } = &mut job.input else { unreachable!() };
            grid[0] = 2;
        }
        request
    }

    #[test]
    fn mixed_temporal_and_still_inputs_have_independent_limits() {
        // Use the same T=1 grid for both classes, as in the GLM wire format.
        // Mark the first two fixture keys as temporal inputs.
        let mut queue = MediaAdmission::new(EmbeddingCache::new(4096), FakeEncoder::default(), 4);
        queue.set_encode_limits(1, 6);
        queue.set_temporal_layout(2, |job| job.key.bytes()[0] < 2);
        assert!(matches!(queue.enqueue(waiter(1, &[0, 2, 3], 0)),
            Err((_, MediaError::EncodeLimit { images: 2, max_images: 1, .. }))));
        queue.set_temporal_limit(1);
        assert!(matches!(queue.enqueue(waiter(2, &[0, 1, 2], 0)),
            Err((_, MediaError::EncodeLimit { images: 2, max_images: 1, .. }))));
        queue.set_temporal_limit(2);
        queue.set_encode_limits(1, 5);
        assert!(matches!(queue.enqueue(waiter(3, &[0, 1, 2], 0)),
            Err((_, MediaError::EncodeLimit { tokens: 6, max_tokens: 5, .. }))));
        assert_eq!(queue.encoder().submitted, 0);
        queue.set_encode_limits(1, 6);
        queue.enqueue(waiter(4, &[0, 1, 2], 0)).unwrap();
        assert_eq!(queue.encoder().submitted, 3);
    }

    #[test]
    fn long_clip_makes_progress_with_full_lm_slots_and_other_waiters() {
        let mut queue = MediaAdmission::new(EmbeddingCache::new(4096), SaturatedEncoder::new(0), 4);
        queue.set_temporal_limit(256);
        let keys = (0..=255u8).collect::<Vec<_>>();
        assert!(matches!(queue.enqueue(waiter(0, &keys, 0)), Err((_, MediaError::EncodeLimit { .. }))));
        queue.enqueue(clip(1, &keys[..254], 0)).unwrap();
        queue.enqueue(clip(2, &[254], 0)).unwrap();
        queue.enqueue(waiter(3, &[255], 0)).unwrap();
        queue.enqueue(clip(4, &[253], 2)).unwrap();
        // No free LM slots. A pair has completed since each previous
        // scheduler visit, despite the aggregate queue age exceeding 60s.
        for _ in 0..256 {
            for flight in queue.flights.values_mut().filter(|flight| flight.temporal) {
                flight.queued_at = Instant::now() - Duration::from_secs(61);
            }
            queue.progress_temporal(|_| false);
        }
        assert_eq!(queue.encoder().order.len(), 256);
        assert_eq!(&queue.encoder().order[..3], &[ImageKey([0;32]).into(), ImageKey([254;32]).into(), ImageKey([255;32]).into()]);
        assert_eq!(queue.stats(0,0).submit_timeouts, 0);
        for id in 1..=4 {
            assert_eq!(*ready(queue.poll(|_| false)).job(), id);
        }
    }

    #[test]
    fn stalled_clip_times_out_and_restored_request_passes_it() {
        let mut queue = MediaAdmission::new(EmbeddingCache::new(128), SaturatedEncoder::new(usize::MAX), 2);
        queue.set_temporal_limit(256);
        queue.enqueue(clip(1, &[1,2,3], 0)).unwrap();
        queue.enqueue(clip(2, &[3], 2)).unwrap();
        assert_eq!(*ready(queue.poll(|_| false)).job(), 2);
        for flight in queue.flights.values_mut() {
            flight.queued_at = Instant::now() - Duration::from_secs(61);
        }
        queue.progress_temporal(|_| false);
        assert!(matches!(queue.poll(|_| false), MediaPoll::Failed(1, MediaError::QueueFull)));
        assert_eq!(queue.stats(0,0).submit_timeouts, 1);
    }

    #[test]
    fn queue_full_retries_four_images_in_pending_order_without_failing() {
        let mut queue = MediaAdmission::new(EmbeddingCache::new(40), SaturatedEncoder::new(3), 3);
        queue.enqueue(waiter(1, &[1, 2, 3, 4], 0)).unwrap();
        queue.enqueue(waiter(2, &[5], 0)).unwrap();
        queue.enqueue(waiter(3, &[2], 0)).unwrap();
        assert_eq!(queue.cache.bytes(), 40, "unsubmitted outputs stay reserved");
        assert_eq!(queue.encoder().inner.submitted, 0);
        let mut completed = Vec::new();
        for _ in 0..16 {
            match queue.poll(|_| false) {
                MediaPoll::Ready(ready) => {
                    assert!(ready.media().ready(0, ready.media().prompt_len()));
                    completed.push(*ready.job());
                }
                MediaPoll::Failed(_, error) => panic!("saturation must wait: {error}"),
                MediaPoll::Empty => break,
                MediaPoll::Pending => (),
            }
        }
        completed.sort_unstable();
        assert_eq!(completed, [1, 2, 3]);
        assert_eq!(queue.encoder().order, (1..=5).map(|key| ImageKey([key; 32]).into()).collect::<Vec<_>>());
        assert_eq!(queue.stats(0, 0).encodes, 5);
        assert_eq!(queue.stats(0, 0).submit_waits, 3);
        assert_eq!(queue.stats(0, 0).submit_timeouts, 0);
    }

    #[test]
    fn borrowed_encoder_client_delegates_submission_polling_and_cancellation() {
        let mut encoder = FakeEncoder::default();
        {
            let mut queue = MediaAdmission::new(EmbeddingCache::new(8), &mut encoder, 1);
            queue.enqueue(waiter(1, &[1], 0)).unwrap();
            drop(ready(queue.poll(|_| false)));
            queue.enqueue(waiter(2, &[2], 0)).unwrap();
        }
        assert_eq!((encoder.submitted, encoder.cancelled, encoder.pending()), (2, 1, 0));
    }

    #[test]
    fn aged_completed_encode_is_accepted_before_timeout() {
        let mut queue = MediaAdmission::new(EmbeddingCache::new(8), FakeEncoder::default(), 1);
        queue.enqueue(waiter(1, &[1], 0)).unwrap();
        for flight in queue.flights.values_mut() {
            flight.submitted_at = Some(Instant::now() - Duration::from_secs(61));
        }
        assert_eq!(*ready(queue.poll(|_| false)).job(), 1);
        assert_eq!(queue.encoder().cancelled, 0);
        assert_eq!(queue.stats(0, 0).encode_timeouts, 0);
    }

    #[test]
    fn encode_timeout_cancels_shared_ticket_and_preserves_first_error() {
        let mut encoder = FakeEncoder::default();
        encoder.delay_polls = usize::MAX;
        let mut queue = MediaAdmission::new(EmbeddingCache::new(8), encoder, 3);
        queue.set_encode_timeout(Duration::from_secs(60));
        for id in 1..=3 { queue.enqueue(waiter(id, &[1], 0)).unwrap(); }
        queue.pending[0].error = Some(MediaError::Encoder("first error".into()));
        for flight in queue.flights.values_mut() {
            flight.submitted_at = Some(Instant::now() - Duration::from_secs(61));
        }
        for (id, message) in [(1, "first error"), (2, "encode timed out"), (3, "encode timed out")] {
            match queue.poll(|_| false) {
                MediaPoll::Failed(job, MediaError::Encoder(error)) => assert_eq!((job, error.as_str()), (id, message)),
                other => panic!("expected encoder timeout, got {other:?}"),
            }
        }
        assert_eq!(queue.encoder().cancelled, 1);
        assert_eq!(queue.stats(0, 0).encode_timeouts, 1);
        assert_eq!(queue.cache.bytes(), 0);
        assert!(matches!(queue.poll(|_| false), MediaPoll::Empty));
        assert_eq!(queue.encoder().cancelled, 1);
    }

    #[test]
    fn delayed_poll_retries_submission_before_expiring_the_waiter() {
        let mut queue = MediaAdmission::new(EmbeddingCache::new(8), SaturatedEncoder::new(1), 1);
        queue.enqueue(waiter(1, &[1], 0)).unwrap();
        for flight in queue.flights.values_mut() {
            flight.queued_at = Instant::now() - Duration::from_secs(61);
        }
        assert!(matches!(queue.poll(|_| false), MediaPoll::Pending));
        assert_eq!(queue.encoder().inner.submitted, 1);
        assert_eq!(queue.stats(0, 0).submit_timeouts, 0);
        assert_eq!(*ready(queue.poll(|_| false)).job(), 1);
        assert_eq!(queue.stats(0, 0).submit_waits, 1);
    }

    #[test]
    fn unsubmitted_waiter_times_out_once_and_cancellation_wins() {
        let mut queue = MediaAdmission::new(EmbeddingCache::new(32), SaturatedEncoder::new(usize::MAX), 2);
        queue.set_submit_timeout(Duration::from_secs(60));
        queue.enqueue(waiter(1, &[1, 2, 3, 4], 0)).unwrap();
        assert!(matches!(queue.poll(|_| false), MediaPoll::Pending));
        for flight in queue.flights.values_mut() {
            flight.queued_at = Instant::now() - Duration::from_secs(61);
        }
        assert!(matches!(queue.poll(|_| false), MediaPoll::Failed(1, MediaError::QueueFull)));
        assert_eq!(queue.cache.bytes(), 0);
        assert_eq!(queue.stats(0, 0).submit_waits, 1);
        assert_eq!(queue.stats(0, 0).submit_timeouts, 1);
        assert!(matches!(queue.poll(|_| false), MediaPoll::Empty));
        assert_eq!(queue.stats(0, 0).submit_timeouts, 1);
        queue.enqueue(waiter(2, &[1], 0)).unwrap();
        queue.set_submit_timeout(Duration::ZERO);
        assert!(matches!(queue.poll(|_| true), MediaPoll::Empty));
        assert_eq!(queue.stats(0, 0).submit_timeouts, 1);
        assert_eq!(queue.cache.bytes(), 0);
    }

    #[test]
    fn unsubmitted_keys_cancel_and_drop_without_encoder_cancellation() {
        let mut queue = MediaAdmission::new(EmbeddingCache::new(32), SaturatedEncoder::new(1), 1);
        queue.enqueue(waiter(1, &[1, 2, 3, 4], 0)).unwrap();
        assert!(matches!(queue.poll(|_| true), MediaPoll::Empty));
        assert_eq!(queue.cache.bytes(), 0);
        assert_eq!(queue.encoder().inner.submitted, 0);
        let cancellations = Arc::clone(&queue.encoder().cancellations);
        queue.encoder_mut().full_submits = 1;
        queue.enqueue(waiter(2, &[1, 2, 3, 4], 0)).unwrap();
        drop(queue);
        assert_eq!(cancellations.load(std::sync::atomic::Ordering::Relaxed), 0);
        let mut queue = MediaAdmission::new(EmbeddingCache::new(32), SaturatedEncoder::new(0), 1);
        queue.enqueue(waiter(3, &[1, 2, 3, 4], 0)).unwrap();
        let cancellations = Arc::clone(&queue.encoder().cancellations);
        drop(queue);
        assert_eq!(cancellations.load(std::sync::atomic::Ordering::Relaxed), 1);
    }

    #[test]
    fn retry_submit_errors_other_than_queue_full_fail_and_release_reservations() {
        let mut queue = MediaAdmission::new(EmbeddingCache::new(32), SaturatedEncoder::new(1), 1);
        queue.enqueue(waiter(1, &[1, 2, 3, 4], 0)).unwrap();
        queue.encoder_mut().fail_submit = true;
        assert!(matches!(queue.poll(|_| false), MediaPoll::Failed(1, MediaError::Encoder(_))));
        assert_eq!(queue.cache.bytes(), 0);
        assert_eq!(queue.encoder().inner.submitted, 0);
        assert!(queue.flights.is_empty());
        assert!(matches!(queue.enqueue(waiter(2, &[1], 0)), Err((_, MediaError::Encoder(_)))));
        assert_eq!(queue.cache.bytes(), 0);
    }

    #[test]
    fn audio_cache_dedupes_content_without_aliasing_images_and_reencodes_exactly() {
        use crate::media::{AudioKey, MediaKeys, verify_media};
        let audio_key = AudioKey([1; 32]);
        let span = MediaSpan { start: 0, len: 2, key: audio_key.into() };
        let pcm: Arc<[f32]> = vec![0.0; 4800].into();
        let make = |id, resume| MediaWaiter::new(id, RequestMedia::new(vec![span], 2, 2).unwrap(),
            vec![EncodeJob::audio(audio_key, pcm.clone(), 2, 2)], resume).unwrap();
        let mut queue = MediaAdmission::new(EmbeddingCache::new(8), FakeEncoder::default(), 3);
        queue.enqueue(make(1, 0)).unwrap();
        queue.enqueue(make(2, 0)).unwrap();
        let first = ready(queue.poll(|_| false));
        let second = ready(queue.poll(|_| false));
        assert_eq!(queue.encoder().submitted, 1);
        assert_eq!(first.encoding(), (true, 1.0));
        assert_eq!(second.encoding(), (true, 1.0), "coalesced waiter also needed native work");
        assert!(queue.cache.contains(audio_key));
        assert!(!queue.cache.contains(ImageKey(audio_key.0)));
        let mut a = crate::media::MediaChunk::default(); first.media().write_chunk(0, 2, &mut a).unwrap();
        let native = [3, 3];
        let image = MediaSpan { key: ImageKey(audio_key.0).into(), ..span };
        assert_ne!(MediaKeys::new(&native, 10, &[span]).unwrap().tokens(), MediaKeys::new(&native, 10, &[image]).unwrap().tokens());
        assert!(!verify_media(2, &[span], &[image]));
        drop(first); drop(second);
        let pin = queue.cache.reserve(ImageKey([2; 32]), 8).unwrap();
        assert!(!queue.cache.contains(audio_key)); drop(pin); queue.cache.prune_reservations();
        queue.enqueue(make(3, 2)).unwrap();
        let restored = ready(queue.poll(|_| false));
        assert_eq!(queue.encoder().submitted, 1, "prefix restore needs no embeddings");
        assert_eq!(restored.encoding(), (false, 0.0));
        let retry = restored.reconcile(0).unwrap_err(); queue.enqueue(retry).unwrap();
        let reencoded = ready(queue.poll(|_| false));
        let mut b = crate::media::MediaChunk::default(); reencoded.media().write_chunk(0, 2, &mut b).unwrap();
        assert_eq!(a.features, b.features);
        assert_eq!(queue.encoder().submitted, 2);
        assert_eq!(reencoded.encoding(), (true, 1.0));
    }

    #[test]
    fn dedupe_cancel_and_no_head_of_line_blocking() {
        let mut encoder = FakeEncoder::default();
        encoder.delay_polls = 1;
        let mut queue = MediaAdmission::new(EmbeddingCache::new(64), encoder, 4);
        queue.enqueue(waiter(1, &[1], 0)).unwrap();
        queue.enqueue(waiter(2, &[1], 0)).unwrap();
        queue.enqueue(waiter(3, &[], 0)).unwrap();
        assert_eq!(queue.encoder().submitted, 1);
        assert_eq!(*ready(queue.poll(|id| *id == 1)).job(), 3);
        assert_eq!(*ready(queue.poll(|_| false)).job(), 2);
        assert_eq!(queue.encoder().cancelled, 0);
        assert_eq!(queue.stats(0, 2).memo_hits, 2);
        queue.enqueue(waiter(4, &[2], 0)).unwrap();
        assert!(matches!(queue.poll(|_| true), MediaPoll::Empty));
        assert_eq!(queue.encoder().cancelled, 1);
        assert_eq!(queue.cache.bytes(), 8);
    }
    #[test]
    fn repeated_images_share_one_encode_and_hold_their_pin_until_request_release() {
        let mut queue = MediaAdmission::new(EmbeddingCache::new(8), FakeEncoder::default(), 2);
        queue.enqueue(waiter(1, &[1, 1], 0)).unwrap();
        let request = ready(queue.poll(|_| false));
        assert_eq!(queue.encoder().submitted, 1);
        let mut chunk = crate::media::MediaChunk::default();
        request.media().write_chunk(0, 4, &mut chunk).unwrap();
        assert_eq!(chunk.indices, [0, 1, 2, 3]);
        assert_eq!(chunk.features[..8], chunk.features[8..]);
        assert!(queue.cache.reserve(ImageKey([2; 32]), 8).is_err());
        drop(request);
        assert!(queue.cache.reserve(ImageKey([2; 32]), 8).is_ok());
    }

    #[test]
    fn prefix_skip_touches_cache_and_only_new_images_encode() {
        let mut queue = MediaAdmission::new(EmbeddingCache::new(64), FakeEncoder::default(), 4);
        queue.enqueue(waiter(1, &[1], 0)).unwrap();
        drop(ready(queue.poll(|_| false)));
        queue.enqueue(waiter(2, &[1, 2], 2)).unwrap();
        let r = ready(queue.poll(|_| false));
        assert!(r.media().has_features(ImageKey([1; 32])));
        assert_eq!(queue.encoder().submitted, 2);
        assert_eq!(queue.stats(0, 0).prefix_skipped_images, 1);
        assert_eq!(queue.stats(0, 0).cache_hits, 1);
        assert_eq!(queue.stats(0, 0).encode_ms_p50, 1.0);
    }
    #[test]
    fn peek_eviction_races_retry_twice_then_force_cold() {
        let mut queue = MediaAdmission::new(EmbeddingCache::new(64), FakeEncoder::default(), 4);
        queue.enqueue(waiter(1, &[1, 2, 3, 4], 8)).unwrap();
        for actual in [6, 4, 2] {
            let r = ready(queue.poll(|_| false));
            let retry = r.reconcile(actual).unwrap_err();
            queue.enqueue(retry).unwrap();
        }
        let r = ready(queue.poll(|_| false));
        assert!(r.cold());
        assert_eq!(r.resume(), 0);
        assert_eq!(r.retries(), 3);
        assert!(r.media().ready(0, 8));
        assert_eq!(queue.encoder().submitted, 4);
        assert!(r.reconcile(0).is_ok());
    }
    #[test]
    fn encoder_failure_releases_pins_and_limits_admit_before_submit() {
        let mut encoder = FakeEncoder::default();
        encoder.fail_next = true;
        let mut queue = MediaAdmission::new(EmbeddingCache::new(8), encoder, 4);
        queue.enqueue(waiter(1, &[1], 0)).unwrap();
        assert!(matches!(
            queue.poll(|_| false),
            MediaPoll::Failed(1, MediaError::Encoder(_))
        ));
        assert_eq!(queue.cache.bytes(), 0);
        assert!(queue.enqueue(waiter(2, &[2, 3], 0)).is_err());
        assert_eq!(queue.encoder().submitted, 1);
        assert_eq!(queue.cache.bytes(), 0);
        queue.set_encode_limits(0, 0);
        assert!(matches!(
            queue.enqueue(waiter(3, &[3], 0)),
            Err((_, MediaError::EncodeLimit { .. }))
        ));
    }

    #[test]
    fn zero_capacity_encodes_without_retention_and_reencodes_subsequent_requests() {
        let mut queue = MediaAdmission::new(EmbeddingCache::new(0), FakeEncoder::default(), 4);
        queue.enqueue(waiter(1, &[1], 0)).unwrap();
        let first = ready(queue.poll(|_| false));
        assert_eq!(first.encoding(), (true, 1.0));
        let mut a = crate::media::MediaChunk::default();
        first.media().write_chunk(0, 2, &mut a).unwrap();
        let weak1 = Arc::downgrade(first.media().span_features(0).unwrap());
        let stats = queue.stats(0, 0);
        assert_eq!((stats.encodes, stats.cache_hits, stats.cache_bytes, stats.memo_hits), (1, 0, 0, 0));
        assert!(!queue.cache.contains(ImageKey([1; 32])));
        assert_eq!(queue.cache.ephemeral_len(), 0);
        drop(first);
        assert!(weak1.upgrade().is_none(), "dropping ready request must release unretained features");

        // Second request with identical image re-encodes with zero cache hits and identical bytes.
        queue.enqueue(waiter(2, &[1], 0)).unwrap();
        let second = ready(queue.poll(|_| false));
        let mut b = crate::media::MediaChunk::default();
        second.media().write_chunk(0, 2, &mut b).unwrap();
        assert_eq!(a.features, b.features);
        let stats = queue.stats(0, 0);
        assert_eq!((stats.encodes, stats.cache_hits, stats.cache_bytes, stats.memo_hits), (2, 0, 0, 0));

        // Even while `second` is still alive, a third request re-encodes independently.
        let weak2 = Arc::downgrade(second.media().span_features(0).unwrap());
        queue.enqueue(waiter(3, &[1], 0)).unwrap();
        let third = ready(queue.poll(|_| false));
        let weak3 = Arc::downgrade(third.media().span_features(0).unwrap());
        assert!(!Arc::ptr_eq(second.media().span_features(0).unwrap(), third.media().span_features(0).unwrap()));
        let stats = queue.stats(0, 0);
        assert_eq!((stats.encodes, stats.cache_hits, stats.cache_bytes, stats.memo_hits), (3, 0, 0, 0));
        drop(second);
        assert!(weak2.upgrade().is_none() && weak3.upgrade().is_some());
        drop(third);
        assert!(weak3.upgrade().is_none());
        assert_eq!((queue.cache.bytes(), queue.cache.len(), queue.cache.ephemeral_len()), (0, 0, 0));
    }

    #[test]
    fn zero_capacity_multi_image_repeated_and_concurrent_dedupe() {
        use crate::media::AudioKey;
        let mut queue = MediaAdmission::new(EmbeddingCache::new(0), FakeEncoder::default(), 4);
        queue.enqueue(waiter(1, &[1, 2, 1], 0)).unwrap();
        let req = ready(queue.poll(|_| false));
        assert_eq!(queue.encoder().submitted, 2);
        assert!(Arc::ptr_eq(req.media().span_features(0).unwrap(), req.media().span_features(2).unwrap()));
        let mut chunk = crate::media::MediaChunk::default();
        req.media().write_chunk(0, 6, &mut chunk).unwrap();
        assert_eq!(chunk.indices, [0, 1, 2, 3, 4, 5]);
        assert_eq!(&chunk.features[..8], &chunk.features[16..24]);
        let w1 = Arc::downgrade(req.media().span_features(0).unwrap());
        let w2 = Arc::downgrade(req.media().span_features(1).unwrap());
        drop(req);
        assert!(w1.upgrade().is_none() && w2.upgrade().is_none());
        assert_eq!((queue.stats(0, 0).encodes, queue.stats(0, 0).cache_hits, queue.stats(0, 0).cache_bytes), (2, 0, 0));

        // Concurrent waiters for the same in-flight image coalesce, then release cleanly on drop.
        queue.encoder_mut().delay_polls = 1;
        queue.enqueue(waiter(2, &[3], 0)).unwrap();
        queue.enqueue(waiter(3, &[3], 0)).unwrap();
        assert_eq!(queue.encoder().submitted, 3);
        assert!(matches!(queue.poll(|_| false), MediaPoll::Pending));
        let r2 = ready(queue.poll(|_| false));
        let r3 = ready(queue.poll(|_| false));
        assert!(Arc::ptr_eq(r2.media().span_features(0).unwrap(), r3.media().span_features(0).unwrap()));
        let w3 = Arc::downgrade(r2.media().span_features(0).unwrap());
        drop(r2);
        assert!(w3.upgrade().is_some());
        drop(r3);
        assert!(w3.upgrade().is_none());
        queue.encoder_mut().delay_polls = 0;
        queue.enqueue(waiter(4, &[3], 0)).unwrap();
        drop(ready(queue.poll(|_| false)));
        assert_eq!((queue.stats(0, 0).encodes, queue.stats(0, 0).cache_hits, queue.stats(0, 0).cache_bytes), (4, 0, 0));

        // Audio encodes and re-encodes cleanly at capacity 0 without retention.
        let audio_key = AudioKey([9; 32]);
        let span = MediaSpan { start: 0, len: 2, key: audio_key.into() };
        let pcm: Arc<[f32]> = vec![0.0; 4800].into();
        for id in 5..=6 {
            let w = MediaWaiter::new(id, RequestMedia::new(vec![span], 2, 2).unwrap(),
                vec![EncodeJob::audio(audio_key, pcm.clone(), 2, 2)], 0).unwrap();
            queue.enqueue(w).unwrap();
            let r = ready(queue.poll(|_| false));
            assert!(r.media().ready(0, 2));
        }
        assert_eq!((queue.stats(0, 0).encodes, queue.stats(0, 0).cache_hits, queue.stats(0, 0).cache_bytes), (6, 0, 0));
        assert_eq!(queue.cache.ephemeral_len(), 0);
    }

    #[test]
    fn zero_capacity_cancel_errors_timeout_saturation_and_positive_quota_enforcement() {
        // Cancel while in flight leaves zero reservations.
        let mut encoder = FakeEncoder::default();
        encoder.delay_polls = 2;
        let mut queue = MediaAdmission::new(EmbeddingCache::new(0), encoder, 2);
        queue.enqueue(waiter(1, &[1, 2], 0)).unwrap();
        assert!(matches!(queue.poll(|_| true), MediaPoll::Empty));
        assert_eq!(queue.encoder().cancelled, 2);
        assert_eq!((queue.cache.bytes(), queue.cache.ephemeral_len(), queue.flights.len()), (0, 0, 0));

        // Poll error releases reservations.
        queue.encoder_mut().delay_polls = 0;
        queue.encoder_mut().fail_next = true;
        queue.enqueue(waiter(2, &[1], 0)).unwrap();
        assert!(matches!(queue.poll(|_| false), MediaPoll::Failed(2, MediaError::Encoder(_))));
        assert_eq!((queue.cache.bytes(), queue.cache.ephemeral_len(), queue.flights.len()), (0, 0, 0));

        // Encode timeout cancels ticket and releases reservations.
        queue.encoder_mut().delay_polls = usize::MAX;
        queue.enqueue(waiter(3, &[1], 0)).unwrap();
        for flight in queue.flights.values_mut() {
            flight.submitted_at = Some(Instant::now() - Duration::from_secs(61));
        }
        assert!(matches!(queue.poll(|_| false), MediaPoll::Failed(3, MediaError::Encoder(_))));
        assert_eq!(queue.stats(0, 0).encode_timeouts, 1);
        assert_eq!((queue.cache.bytes(), queue.cache.ephemeral_len(), queue.flights.len()), (0, 0, 0));

        // Mid-submit failure cancels earlier submitted tickets and releases all reservations.
        struct FailSecond { inner: FakeEncoder, count: usize }
        impl EncoderClient for FailSecond {
            fn submit(&mut self, job: EncodeJob) -> Result<EncoderTicket, MediaError> {
                self.count += 1;
                if self.count == 2 { return Err(MediaError::Encoder("second failed".into())); }
                self.inner.submit(job)
            }
            fn poll(&mut self, t: EncoderTicket) -> Option<Result<super::super::EncodeOutput, MediaError>> { self.inner.poll(t) }
            fn cancel(&mut self, t: EncoderTicket) { self.inner.cancel(t) }
        }
        let mut mid = MediaAdmission::new(EmbeddingCache::new(0), FailSecond { inner: FakeEncoder::default(), count: 0 }, 2);
        assert!(matches!(mid.enqueue(waiter(1, &[1, 2], 0)), Err((_, MediaError::Encoder(_)))));
        assert_eq!(mid.encoder().inner.cancelled, 1);
        assert_eq!((mid.cache.bytes(), mid.cache.ephemeral_len(), mid.flights.len()), (0, 0, 0));

        // Saturation retries cleanly at capacity 0 and submit timeout cleans up.
        let mut sat = MediaAdmission::new(EmbeddingCache::new(0), SaturatedEncoder::new(2), 2);
        sat.enqueue(waiter(1, &[1, 2, 3], 0)).unwrap();
        let mut done = false;
        for _ in 0..16 {
            match sat.poll(|_| false) {
                MediaPoll::Ready(r) => { assert!(r.media().ready(0, 6)); done = true; break; }
                MediaPoll::Pending => (),
                other => panic!("unexpected {other:?}"),
            }
        }
        assert!(done);
        assert_eq!((sat.stats(0, 0).encodes, sat.stats(0, 0).cache_bytes, sat.cache.ephemeral_len()), (3, 0, 0));
        sat.encoder_mut().full_submits = usize::MAX;
        sat.enqueue(waiter(2, &[4, 5], 0)).unwrap();
        for flight in sat.flights.values_mut() {
            flight.queued_at = Instant::now() - Duration::from_secs(61);
        }
        assert!(matches!(sat.poll(|_| false), MediaPoll::Failed(2, MediaError::QueueFull)));
        assert_eq!((sat.cache.bytes(), sat.cache.ephemeral_len(), sat.flights.len()), (0, 0, 0));

        // Queue capacity and encode limits remain enforced at capacity 0.
        let mut limited = MediaAdmission::new(EmbeddingCache::new(0), FakeEncoder::default(), 1);
        limited.set_encode_limits(1, 2);
        assert!(matches!(limited.enqueue(waiter(1, &[1, 2], 0)), Err((_, MediaError::EncodeLimit { .. }))));
        limited.enqueue(waiter(2, &[1], 0)).unwrap();
        assert!(matches!(limited.enqueue(waiter(3, &[2], 0)), Err((_, MediaError::QueueFull))));

        // Positive capacity still fails closed with ImageTooLarge (G7 quota enforcement).
        let mut bounded = MediaAdmission::new(EmbeddingCache::new(4), FakeEncoder::default(), 2);
        assert_eq!(
            bounded.enqueue(waiter(1, &[1], 0)).unwrap_err().1,
            MediaError::ImageTooLarge { needed: 8, capacity: 4 }
        );
        assert_eq!(bounded.encoder().submitted, 0);
    }

    #[test]
    fn zero_capacity_overlapping_reencode_does_not_fail_or_double_count_attached_waiter() {
        struct StagedEncoder {
            inner: FakeEncoder,
            key1_submits: usize,
        }
        impl EncoderClient for StagedEncoder {
            fn submit(&mut self, job: EncodeJob) -> Result<EncoderTicket, MediaError> {
                if job.key == ImageKey([1; 32]).into() {
                    self.key1_submits += 1;
                    self.inner.delay_polls = 0;
                    self.inner.fail_next = self.key1_submits == 2;
                } else {
                    self.inner.delay_polls = 2;
                    self.inner.fail_next = false;
                }
                self.inner.submit(job)
            }
            fn poll(&mut self, t: EncoderTicket) -> Option<Result<super::super::EncodeOutput, MediaError>> { self.inner.poll(t) }
            fn cancel(&mut self, t: EncoderTicket) { self.inner.cancel(t) }
        }
        let mut queue = MediaAdmission::new(
            EmbeddingCache::new(0),
            StagedEncoder { inner: FakeEncoder::default(), key1_submits: 0 },
            4,
        );
        queue.enqueue(waiter(1, &[1, 2], 0)).unwrap();
        // Poll 1: key 1 completes and attaches to waiter 1; key 2 is still in flight.
        assert!(matches!(queue.poll(|_| false), MediaPoll::Pending));
        // Waiter 2 arrives needing key 1 while waiter 1 still waits on key 2; key 1's second encode fails.
        queue.enqueue(waiter(2, &[1], 0)).unwrap();
        assert!(matches!(queue.poll(|_| false), MediaPoll::Failed(2, MediaError::Encoder(_))));
        // Key 2 completes on the next poll; waiter 1 must succeed with exact encode_ms (1 + 1 = 2.0).
        let r1 = ready(queue.poll(|_| false));
        assert_eq!(*r1.job(), 1);
        assert_eq!(r1.encoding(), (true, 2.0));
        assert!(r1.media().ready(0, 4));
        assert_eq!((queue.cache.bytes(), queue.cache.hits(), queue.cache.ephemeral_len()), (0, 0, 0));
    }

    #[test]
    fn zero_capacity_prefix_skip_and_reconcile_retries() {
        let mut queue = MediaAdmission::new(EmbeddingCache::new(0), FakeEncoder::default(), 4);
        queue.enqueue(waiter(1, &[1, 2, 3, 4], 8)).unwrap();
        let initial = ready(queue.poll(|_| false));
        assert_eq!(initial.encoding(), (false, 0.0));
        assert_eq!((queue.stats(0, 0).encodes, queue.stats(0, 0).prefix_skipped_images, queue.stats(0, 0).cache_hits), (0, 4, 0));
        let mut current = initial;
        for actual in [6, 4, 2] {
            let retry = current.reconcile(actual).unwrap_err();
            queue.enqueue(retry).unwrap();
            current = ready(queue.poll(|_| false));
        }
        assert!(current.cold() && current.resume() == 0 && current.retries() == 3);
        assert!(current.media().ready(0, 8));
        assert_eq!((queue.stats(0, 0).encodes, queue.stats(0, 0).cache_hits, queue.stats(0, 0).cache_bytes), (4, 0, 0));
        assert_eq!(queue.cache.ephemeral_len(), 0);
    }

    #[test]
    fn zero_capacity_ephemeral_cap_bounds_inflight_and_active_leases() {
        // Single image exceeding ephemeral_cap fails closed with ImageTooLarge and submits nothing.
        let mut tiny = MediaAdmission::new(
            EmbeddingCache::new(0).with_ephemeral_limit(4),
            FakeEncoder::default(),
            4,
        );
        assert_eq!(
            tiny.enqueue(waiter(1, &[1], 0)).unwrap_err().1,
            MediaError::ImageTooLarge { needed: 8, capacity: 4 }
        );
        assert_eq!((tiny.encoder().submitted, tiny.cache.bytes(), tiny.cache.ephemeral_bytes()), (0, 0, 0));

        // Multi-image request exceeding ephemeral_cap fails with CacheFull and rolls back earlier reservations.
        let mut rollback = MediaAdmission::new(
            EmbeddingCache::new(0).with_ephemeral_limit(12),
            FakeEncoder::default(),
            4,
        );
        assert_eq!(
            rollback.enqueue(waiter(1, &[1, 2], 0)).unwrap_err().1,
            MediaError::CacheFull { needed: 8, free: 4, capacity: 12 }
        );
        assert_eq!(
            (rollback.encoder().submitted, rollback.cache.bytes(), rollback.cache.ephemeral_bytes(), rollback.cache.ephemeral_len()),
            (0, 0, 0, 0)
        );

        // Concurrent same-key dedupe does not double-count, while distinct keys / active leases enforce CacheFull.
        let mut encoder = FakeEncoder::default();
        encoder.delay_polls = 1;
        let mut queue = MediaAdmission::new(
            EmbeddingCache::new(0).with_ephemeral_limit(8),
            encoder,
            4,
        );
        queue.enqueue(waiter(1, &[1], 0)).unwrap();
        queue.enqueue(waiter(2, &[1], 0)).unwrap();
        assert_eq!((queue.encoder().submitted, queue.cache.bytes(), queue.cache.ephemeral_bytes(), queue.cache.ephemeral_len()), (1, 0, 8, 1));
        assert_eq!(
            queue.enqueue(waiter(3, &[2], 0)).unwrap_err().1,
            MediaError::CacheFull { needed: 8, free: 0, capacity: 8 }
        );

        assert!(matches!(queue.poll(|_| false), MediaPoll::Pending));
        let r1 = ready(queue.poll(|_| false));
        let r2 = ready(queue.poll(|_| false));
        let weak1 = Arc::downgrade(r1.media().span_features(0).unwrap());
        assert_eq!(
            (queue.stats(0, 0).cache_bytes, queue.stats(0, 0).cache_hits, queue.cache.ephemeral_bytes(), queue.cache.ephemeral_lease_len()),
            (0, 0, 8, 1)
        );

        // Both active leases and the last surviving lease keep the 8-byte cap saturated.
        assert_eq!(
            queue.enqueue(waiter(3, &[2], 0)).unwrap_err().1,
            MediaError::CacheFull { needed: 8, free: 0, capacity: 8 }
        );
        drop(r1);
        assert!(weak1.upgrade().is_some());
        assert_eq!(
            queue.enqueue(waiter(3, &[2], 0)).unwrap_err().1,
            MediaError::CacheFull { needed: 8, free: 0, capacity: 8 }
        );

        // Dropping the final active lease immediately releases the Arc<[u8]> and frees the ephemeral budget.
        drop(r2);
        assert!(weak1.upgrade().is_none(), "dropping final lease must release unretained features");
        queue.encoder_mut().delay_polls = 0;
        queue.enqueue(waiter(3, &[2], 0)).unwrap();
        let r3 = ready(queue.poll(|_| false));
        assert!(r3.media().ready(0, 2));
        let weak3 = Arc::downgrade(r3.media().span_features(0).unwrap());
        drop(r3);
        assert!(weak3.upgrade().is_none());
        assert!(matches!(queue.poll(|_| false), MediaPoll::Empty));
        assert_eq!(
            (queue.stats(0, 0).cache_bytes, queue.stats(0, 0).cache_hits, queue.cache.ephemeral_bytes(), queue.cache.ephemeral_len(), queue.cache.ephemeral_lease_len()),
            (0, 0, 0, 0, 0)
        );

        // Partial completion followed by a sibling image error immediately reclaims the completed lease on poll().
        struct FirstOkSecondFail { inner: FakeEncoder }
        impl EncoderClient for FirstOkSecondFail {
            fn submit(&mut self, job: EncodeJob) -> Result<EncoderTicket, MediaError> {
                if job.key == ImageKey([1; 32]).into() {
                    self.inner.delay_polls = 0;
                    self.inner.fail_next = false;
                } else {
                    self.inner.delay_polls = 1;
                    self.inner.fail_next = true;
                }
                self.inner.submit(job)
            }
            fn poll(&mut self, t: EncoderTicket) -> Option<Result<super::super::EncodeOutput, MediaError>> { self.inner.poll(t) }
            fn cancel(&mut self, t: EncoderTicket) { self.inner.cancel(t) }
        }
        let mut partial = MediaAdmission::new(
            EmbeddingCache::new(0).with_ephemeral_limit(16),
            FirstOkSecondFail { inner: FakeEncoder::default() },
            4,
        );
        partial.enqueue(waiter(1, &[1, 2], 0)).unwrap();
        assert!(matches!(partial.poll(|_| false), MediaPoll::Pending));
        assert_eq!((partial.cache.ephemeral_len(), partial.cache.ephemeral_lease_len(), partial.cache.ephemeral_bytes()), (1, 1, 16));
        assert!(matches!(partial.poll(|_| false), MediaPoll::Failed(1, MediaError::Encoder(_))));
        assert_eq!(
            (partial.cache.bytes(), partial.cache.ephemeral_bytes(), partial.cache.ephemeral_len(), partial.cache.ephemeral_lease_len()),
            (0, 0, 0, 0)
        );
    }

    #[test]
    fn drain_pending_cancels_in_flight_tickets_and_prunes_reservations() {
        let mut encoder = FakeEncoder::default();
        encoder.delay_polls = 10;
        let mut queue = MediaAdmission::new(EmbeddingCache::new(64), encoder, 4);
        queue.enqueue(waiter(1, &[1, 2], 0)).unwrap();
        queue.enqueue(waiter(2, &[3], 0)).unwrap();
        assert_eq!(queue.len(), 2);
        assert!(queue.cache.bytes() > 0);
        let drained = queue.drain_pending();
        assert_eq!(drained, vec![1, 2]);
        assert!(queue.is_empty());
        assert_eq!(queue.flights.len(), 0);
        assert_eq!(queue.cache.bytes(), 0);
        assert_eq!(queue.encoder().cancelled, 3);
    }

    #[test]
    fn plain_text_waiter_converts_directly_to_ready_while_media_waiters_require_queue() {
        // Plain-text waiter (zero spans, zero encode jobs) converts directly without touching a queue.
        let text = MediaWaiter::new(42usize, RequestMedia::new(Vec::new(), 2, 6).unwrap(), Vec::new(), 0).unwrap();
        let ready_text = text.into_ready().expect("plain-text waiter must convert directly to MediaReady");
        assert_eq!(*ready_text.job(), 42);
        assert_eq!(ready_text.encoding(), (false, 0.0));
        assert!(!ready_text.cold());
        assert_eq!(ready_text.retries(), 0);
        assert_eq!(ready_text.resume(), 0);
        let ready_text = ready_text.reconcile(4).expect("plain-text reconcile never needs re-encoding");
        assert_eq!(ready_text.resume(), 4);
        let (job, media) = ready_text.into_parts();
        assert_eq!(job, 42);
        assert!(media.spans().is_empty());

        // Media waiter with uncached span MUST fail into_ready() and stay intact for enqueue.
        let media_waiter = waiter(1, &[1], 0);
        let media_waiter = media_waiter
            .into_ready()
            .expect_err("media waiter must not bypass MediaAdmission");

        // Even a prefix-skipped media waiter (resume >= span end) MUST stay on MediaAdmission so
        // cache touches, skip accounting, and reconcile retries remain intact.
        let skipped = waiter(2, &[2], 2);
        let skipped = skipped
            .into_ready()
            .expect_err("prefix-skipped media waiter must still pass through MediaAdmission");

        // Even a pre-attached media waiter MUST stay on MediaAdmission.
        let mut cache = EmbeddingCache::new(64);
        let key = ImageKey([3; 32]);
        let pin = cache.reserve(key, 8).unwrap();
        let lease = cache.complete(key, Arc::from([0u8; 8])).unwrap();
        drop(pin);
        let mut attached_media = RequestMedia::new(
            vec![MediaSpan { start: 0, len: 2, key: key.into() }],
            2,
            2,
        )
        .unwrap();
        attached_media.attach(lease).unwrap();
        let attached = MediaWaiter::new(
            3usize,
            attached_media,
            vec![EncodeJob::image(key, [1, 2, 2], Arc::from([3u8; 12]), 2, 2)],
            0,
        )
        .unwrap();
        let _attached = attached
            .into_ready()
            .expect_err("media waiter with spans must still pass through MediaAdmission");

        // Full 16-deep queue rejects a 17th media waiter with QueueFull while plain-text bypasses cleanly.
        let mut encoder = FakeEncoder::default();
        encoder.delay_polls = usize::MAX;
        let mut queue = MediaAdmission::new(EmbeddingCache::new(1024), encoder, 16);
        queue.enqueue(media_waiter).unwrap();
        queue.enqueue(skipped).unwrap();
        for id in 3..=16usize {
            queue.enqueue(waiter(id, &[id as u8 + 10], 0)).unwrap();
        }
        assert_eq!(queue.len(), 16);
        assert!(matches!(
            queue.enqueue(waiter(17, &[99], 0)),
            Err((_, MediaError::QueueFull))
        ));
        let plain = MediaWaiter::new(99usize, RequestMedia::new(Vec::new(), 2, 4).unwrap(), Vec::new(), 0).unwrap();
        assert_eq!(*plain.into_ready().unwrap().job(), 99);
        assert_eq!(queue.len(), 16);
    }
}
