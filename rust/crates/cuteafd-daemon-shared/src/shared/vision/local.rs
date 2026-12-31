//! Local adapter: the scheduler queues host descriptors, the resident owner
//! encodes one image at a time. The small CUDA-owner queue is never a history limit.
use super::{glm54::Glm54Images, normalization_lut, EncodeJob, EncoderService, EncoderTicket};
use cuteafd_engine::media::{self, EncodeInput, EncodeOutput, EncoderClient, MediaError};
use cuteafd_loader_io::media::ProcessorConfig;
use std::{collections::VecDeque, sync::Arc};

struct Pending {
    id: media::EncoderTicket,
    job: media::EncodeJob,
}
struct Running {
    pending: Pending,
    ticket: EncoderTicket,
    reply: Option<super::Result<Vec<u16>>>,
}
/// A batched owner turn: every member's ticket completes from one reply.
struct RunningBatch {
    members: Vec<(Pending, usize)>,
    ticket: EncoderTicket,
    done: Option<Result<Vec<u16>, MediaError>>,
    elapsed_ms: f64,
}
pub struct LocalEncoder {
    pub(super) service: EncoderService,
    lut: Arc<[f32; 768]>,
    width: usize,
    limits: cuteafd_core::media::ImageEncodeLimits,
    patch_size: usize,
    glm54: bool,
    pub(crate) video_burst: bool,
    queue: VecDeque<Pending>,
    running: Option<Running>,
    batch: Option<RunningBatch>,
    next: u64,
}
impl LocalEncoder {
    pub fn new(
        service: EncoderService,
        config: &ProcessorConfig,
        width: usize,
        max_tokens: usize,
    ) -> Self {
        let limits = cuteafd_core::media::ImageEncodeLimits {
            max_patches: u32::try_from(max_tokens.saturating_mul(config.merge.pow(2) as usize))
                .unwrap_or(u32::MAX),
            // Row-marker towers (Mistral, Hy4 newline rows) emit their whole LM span.
            max_output_rows: u32::try_from(if config.token_geometry().row_markers > 0 {
                config.max_image_tokens.max(max_tokens)
            } else { max_tokens }).unwrap_or(u32::MAX),
            max_canvas_pixels: (max_tokens as u64)
                .saturating_mul(u64::from(config.merge.pow(2)))
                .saturating_mul(u64::from(config.patch.pow(2))),
            geometry: config.token_geometry(),
        };
        Self::with_limits(service, config, width, limits)
    }
    /// Towers with a padded/source canvas declare its physical limit explicitly.
    pub fn with_limits(
        service: EncoderService,
        config: &ProcessorConfig,
        width: usize,
        limits: cuteafd_core::media::ImageEncodeLimits,
    ) -> Self {
        Self {
            service,
            lut: normalization_lut(config),
            width,
            limits,
            patch_size: config.patch as usize,
            glm54: config.family == cuteafd_loader_io::media::ImageFamily::Glm54,
            video_burst: false,
            queue: VecDeque::new(),
            running: None,
            batch: None,
            next: 0,
        }
    }
    pub fn enable_video_burst(&mut self) {
        self.video_burst = self.glm54;
    }
    pub(crate) fn needs_dispatch(&self) -> bool {
        self.running.is_none() && !self.queue.is_empty()
    }
    /// Park only on a running pair. Admission still collects the reply by
    /// ticket, so cancellation, failures and cache ownership follow poll().
    pub(crate) fn wait_pair(&mut self, deadline: std::time::Instant) -> bool {
        let Some(running) = self.running.as_mut() else { return false };
        if !self.video_burst || !Glm54Images::is_pair(&running.pending.job) || running.reply.is_some() {
            return false;
        }
        let Some(remaining) = deadline.checked_duration_since(std::time::Instant::now()) else { return false };
        if remaining.is_zero() { return false; }
        running.reply = match running.ticket.result.recv_timeout(remaining) {
            Ok(reply) => Some(reply),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => return false,
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => Some(Err(super::VisionError::Unavailable)),
        };
        true
    }
    pub fn gpu_turn(&self) -> Option<Arc<crate::shared::gpu_turn::GpuTurn>> {
        self.service.gpu_turn()
    }
    pub fn healthy(&self) -> bool {
        self.service.healthy()
    }
    pub fn health_handle(&self) -> Arc<std::sync::atomic::AtomicBool> {
        self.service.health_handle()
    }
    fn validate(&self, job: &media::EncodeJob) -> Result<(), MediaError> {
        job.validate()?;
        if job.hidden_width != self.width {
            return Err(MediaError::Features);
        }
        let EncodeInput::Image {
            grid: [t, h, w],
            rgb8,
            ..
        } = &job.input
        else {
            return if matches!(&job.input, EncodeInput::Audio { geometry, .. } if Some(*geometry) == self.service.audio_geometry())
                && self.service.audio_ledger.is_some()
            {
                Ok(())
            } else {
                Err(MediaError::Encoder("audio encoder not loaded".into()))
            };
        };
        let (t, h, w) = (*t, *h, *w);
        let pixels = job.pixels(self.patch_size as u32)?;
        self.limits
            .validate([t, h, w], pixels, job.tokens as u64, rgb8.len() as u64)
            .map_err(|_| MediaError::Features)?;
        job.feature_bytes()?;
        Ok(())
    }
}
impl LocalEncoder {
    /// Batch-capable towers take every queued still (up to eight) in one owner
    /// turn: one upload, one varlen attention per block, one download.
    fn poll_batch(&mut self, id: media::EncoderTicket) -> Option<Result<EncodeOutput, MediaError>> {
        if self.batch.is_none() && self.running.is_none() {
            let mut members = Vec::new();
            let mut jobs = Vec::new();
            while members.len() < cuteafd_ffi::vision::NativeVision::MAX_BATCH {
                let Some(pending) = self.queue.pop_front() else { break };
                let EncodeInput::Image { grid, rgb8, .. } = &pending.job.input else {
                    self.queue.push_front(pending);
                    break;
                };
                let rows = pending.job.tokens * self.width;
                jobs.push(EncodeJob { rgb: rgb8.clone(), grid: [grid[1] as usize, grid[2] as usize], pixels: None,
                    lut: self.lut.clone(), output: vec![0; rows] });
                members.push((pending, rows));
            }
            if members.is_empty() { return None; }
            match self.service.submit_batch(jobs) {
                Ok(ticket) => self.batch = Some(RunningBatch { members, ticket, done: None, elapsed_ms: 0.0 }),
                Err(error) => {
                    let backpressure = matches!(error, super::VisionError::QueueFull);
                    for (pending, _) in members.into_iter().rev() { self.queue.push_front(pending); }
                    if backpressure { return None; }
                    if self.queue.front()?.id == id {
                        self.queue.pop_front();
                        return Some(Err(MediaError::Encoder(error.to_string())));
                    }
                    return None;
                }
            }
        }
        let batch = self.batch.as_mut()?;
        if batch.done.is_none() {
            batch.done = match batch.ticket.poll() {
                Ok(None) => return None,
                Ok(Some(output)) => Some(Ok(output)),
                Err(error) => Some(Err(MediaError::Encoder(error.to_string()))),
            };
            batch.elapsed_ms = batch.ticket.encode_ms();
        }
        let index = batch.members.iter().position(|(pending, _)| pending.id == id)?;
        let offset: usize = batch.members[..index].iter().map(|(_, rows)| rows).sum();
        let (pending, rows) = batch.members.remove(index);
        let result = match batch.done.as_ref().expect("completed batch") {
            Ok(output) => Ok(EncodeOutput { key: pending.job.key,
                features: output[offset..offset + rows].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>().into(),
                elapsed_ms: batch.elapsed_ms }),
            Err(error) => Err(error.clone()),
        };
        // Keep the packed reply aligned for the members still to collect.
        if let Some(Ok(output)) = batch.done.as_mut() { output.drain(offset..offset + rows); }
        if batch.members.is_empty() { self.batch = None; }
        Some(result)
    }
}
impl EncoderClient for LocalEncoder {
    fn submit(&mut self, job: media::EncodeJob) -> Result<media::EncoderTicket, MediaError> {
        self.validate(&job)?;
        // A single waiting pair can sit first or just behind the oldest still.
        // Neither stream needs the other to drain. Remaining pairs stay in
        // MediaAdmission without an encode timer until this pair starts.
        let pair = self.glm54 && Glm54Images::is_pair(&job);
        if pair && self.queue.iter().take(2).any(|p| Glm54Images::is_pair(&p.job)) {
            return Err(MediaError::QueueFull);
        }
        let id = media::EncoderTicket(self.next);
        self.next = self.next.checked_add(1).ok_or(MediaError::QueueFull)?;
        let index = if pair { self.queue.len().min(1) } else { self.queue.len() };
        self.queue.insert(index, Pending { id, job });
        Ok(id)
    }
    fn poll(&mut self, id: media::EncoderTicket) -> Option<Result<EncodeOutput, MediaError>> {
        if self.service.supports_batch() && self.queue.iter().chain(self.batch.iter().flat_map(|b| b.members.iter().map(|(p, _)| p)))
            .all(|pending| matches!(pending.job.input, EncodeInput::Image { .. })) {
            return self.poll_batch(id);
        }
        if self.running.is_none() {
            let pending = self.queue.pop_front()?;
            let output = vec![0; pending.job.tokens * self.width];
            let submitted = match &pending.job.input {
                EncodeInput::Image { grid, rgb8, .. } => self.service.submit(EncodeJob {
                    rgb: rgb8.clone(),
                    grid: [grid[1] as usize, grid[2] as usize],
                    pixels: Some(
                        pending
                            .job
                            .pixels(self.patch_size as u32)
                            .expect("validated image geometry"),
                    ),
                    lut: self.lut.clone(),
                    output,
                }),
                EncodeInput::Audio { pcm, .. } => {
                    self.service.submit_audio(super::audio::AudioEncodeJob {
                        pcm: pcm.clone(),
                        fp32_scratch: if self.service.audio_geometry().is_some_and(|g| g.is_mimo())
                        {
                            vec![0.0; output.len()]
                        } else {
                            Vec::new()
                        },
                        output,
                    })
                }
            };
            match submitted {
                Ok(ticket) => self.running = Some(Running { pending, ticket, reply: None }),
                Err(super::VisionError::QueueFull) => {
                    // Cancelled work still drains on the owner. Backpressure is not a failed encode.
                    self.queue.push_front(pending);
                    return None;
                }
                Err(error) => {
                    // Keep errors keyed: MediaAdmission may poll tickets in any order.
                    self.queue.push_front(pending);
                    if self.queue.front()?.id == id {
                        self.queue.pop_front();
                        return Some(Err(MediaError::Encoder(error.to_string())));
                    }
                    return None;
                }
            }
        }
        let running = self.running.as_mut()?;
        if running.pending.id != id {
            return None;
        }
        let result = match running.reply.take().map_or_else(|| running.ticket.poll(), |reply| reply.map(Some)) {
            Ok(None) => return None,
            Ok(Some(output)) => Ok(output),
            Err(error) => Err(MediaError::Encoder(error.to_string())),
        };
        let running = self.running.take().unwrap();
        Some(result.map(|output| {
            EncodeOutput {
                key: running.pending.job.key,
                features: output
                    .into_iter()
                    .flat_map(u16::to_le_bytes)
                    .collect::<Vec<_>>()
                    .into(),
                elapsed_ms: running.ticket.encode_ms(),
            }
        }))
    }
    fn cancel(&mut self, id: media::EncoderTicket) {
        self.queue.retain(|pending| pending.id != id);
        if let Some(batch) = self.batch.as_mut() {
            // A batched owner turn cannot cancel one member; the others still
            // collect their rows, and the dropped member's slice is discarded.
            if let Some(index) = batch.members.iter().position(|(pending, _)| pending.id == id) {
                if let Some(Ok(output)) = batch.done.as_mut() {
                    let offset: usize = batch.members[..index].iter().map(|(_, rows)| rows).sum();
                    output.drain(offset..offset + batch.members[index].1);
                }
                batch.members.remove(index);
                if batch.members.is_empty() { self.batch = None; }
            }
        }
        if self
            .running
            .as_ref()
            .is_some_and(|running| running.pending.id == id)
        {
            // Dropping the ticket cancels, but the owner retains queued/running storage until drain.
            self.running.take();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::ImageKey;
    use std::sync::{atomic::Ordering, mpsc};
    use std::time::Instant;

    fn glm54_test_encoder() -> (LocalEncoder, mpsc::Receiver<super::super::Work>) {
        use cuteafd_loader_io::media::ImageFamily;
        let (queue, jobs) = mpsc::sync_channel::<super::super::Work>(1);
        // Let the test drive completion rather than racing the owner thread.
        let (started, turns) = mpsc::channel();
        let owner = std::thread::spawn(move || {
            for job in jobs {
                if started.send(job).is_err() { break; }
            }
        });
        let service = EncoderService { queue: Some(queue), owner: Some(super::super::push::OwnerThread::mock(owner)),
            ledger: Default::default(), audio_ledger: None, audio_geometry: None,
            healthy: Arc::new(true.into()), turn: None, batch: false };
        let config = ProcessorConfig::for_family(ImageFamily::Glm54);
        let local = LocalEncoder::new(service, &config, 1, 8000);
        (local, turns)
    }

    fn pair_job(key: u8) -> media::EncodeJob {
        let rgb = (0..28 * 56 * 3).map(|i| i as u8).collect();
        media::EncodeJob::image_with_pixels(ImageKey([key; 32]), [1, 2, 2], rgb,
            cuteafd_core::media::ImagePixels::full(28, 56), 1, 1)
    }

    #[test]
    fn glm54_wait_timeout_disconnect_and_cancel_cached_reply() {
        use std::time::Duration;
        let (mut local, turns) = glm54_test_encoder();
        let first = local.submit(pair_job(1)).unwrap();
        assert!(local.poll(first).is_none());
        let work = turns.recv_timeout(Duration::from_secs(5)).unwrap();
        local.enable_video_burst();
        assert!(!local.wait_pair(Instant::now() + Duration::from_millis(5)));
        assert!(local.poll(first).is_none());
        drop(work);
        assert!(local.wait_pair(Instant::now() + Duration::from_secs(5)));
        assert!(matches!(local.poll(first), Some(Err(MediaError::Encoder(_)))));

        let second = local.submit(pair_job(2)).unwrap();
        assert!(local.poll(second).is_none());
        let work = turns.recv_timeout(Duration::from_secs(5)).unwrap();
        let super::super::EncoderJob::Vision(job) = work.job else { panic!("expected image") };
        work.reply.send(Ok(job.output)).unwrap();
        assert!(local.wait_pair(Instant::now() + Duration::from_secs(5)));
        local.cancel(second);
        assert!(work.cancelled.load(Ordering::Acquire));
        assert!(local.running.is_none() && local.poll(second).is_none());
    }

    #[test]
    fn glm54_scheduler_redispatches_at_deadline_in_either_ticket_order() {
        use crate::shared::qwen::{Encoder, scheduler::progress_video};
        use cuteafd_engine::media::{EmbeddingCache, MediaAdmission, MediaSpan, MediaWaiter};
        use std::time::Duration;
        let (mut local, turns) = glm54_test_encoder();
        local.enable_video_burst();
        let mut media = MediaAdmission::new(EmbeddingCache::new(4096), Encoder::Local(local), 1);
        media.set_temporal_layout(1024, Glm54Images::is_pair);
        let jobs: Vec<_> = (0..32).map(pair_job).collect();
        let spans = jobs.iter().enumerate().map(|(start, job)| MediaSpan { start, len: 1, key: job.key }).collect();
        let request = media::RequestMedia::new(spans, 1, jobs.len()).unwrap();
        media.enqueue(MediaWaiter::new((), request, jobs, 0).unwrap()).unwrap();
        // Initially only a queued ticket exists. This deterministically models
        // the state left by visiting the next ticket before the completed one.
        progress_video(&mut media, |_| false, Instant::now());
        for i in 0..32 {
            let Encoder::Local(local) = media.encoder() else { unreachable!() };
            assert_eq!(local.running.as_ref().unwrap().pending.id.0, i);
            let work = turns.recv_timeout(Duration::from_secs(5)).unwrap();
            let super::super::EncoderJob::Vision(job) = work.job else { panic!("expected image") };
            work.reply.send(Ok(job.output)).unwrap();
            if i == 31 {
                // Exercise blocking collection with the last reply ready.
                progress_video(&mut media, |_| false, Instant::now() + Duration::from_secs(5));
            } else {
                media.progress_temporal(|_| false);
                progress_video(&mut media, |_| false, Instant::now());
            }
        }
        assert!(matches!(media.poll(|_| false), media::MediaPoll::Ready(_)));
    }

    #[test]
    fn glm54_pairs_and_stills_take_turns_under_continuous_still_load() {
        use cuteafd_core::media::ImagePixels;
        let (mut local, turns) = glm54_test_encoder();
        let image = |key: u8, height| {
            let rgb = (0..28 * height * 3).map(|i| i as u8).collect();
            media::EncodeJob::image_with_pixels(ImageKey([key; 32]), [1, 2, 2], rgb,
                ImagePixels::full(28, height), 1, 1)
        };
        let mut oldest = local.submit(image(0, 28)).unwrap();
        let cancelled = local.submit(image(99, 56)).unwrap();
        local.cancel(cancelled);
        for i in 1..=8 {
            // Keep a still waiting even after the oldest gets its turn.
            let next = local.submit(image(i, 28)).unwrap();
            let pair = local.submit(image(i + 10, 56)).unwrap();
            assert!(matches!(local.submit(image(i + 11, 56)), Err(MediaError::QueueFull)));
            for (id, key) in [(oldest, i - 1), (pair, i + 10)] {
                assert!(local.poll(id).is_none());
                let work = turns.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
                let super::super::EncoderJob::Vision(job) = work.job else { panic!("expected image") };
                work.reply.send(Ok(job.output)).unwrap();
                // Default polling leaves even a ready pair for the normal ticket path.
                assert!(!local.wait_pair(Instant::now() + std::time::Duration::from_secs(5)));
                assert_eq!(local.poll(id).unwrap().unwrap().key, ImageKey([key; 32]).into());
            }
            oldest = next;
        }
    }

    #[test]
    fn glm54_long_clip_backpressures_before_starting_pair_timers_and_yields_to_a_still() {
        use cuteafd_core::media::ImagePixels;
        use cuteafd_engine::media::{EmbeddingCache, MediaAdmission, MediaPoll, MediaSpan, MediaWaiter};
        const PAIRS: usize = 320;
        let (mut local, turns) = glm54_test_encoder();
        local.enable_video_burst();
        let mut admission = MediaAdmission::new(EmbeddingCache::new(4096), local, 2);
        admission.set_temporal_layout(1024, Glm54Images::is_pair);
        let request = |clip: bool| {
            let count = if clip { PAIRS } else { 1 };
            let height = if clip { 56 } else { 28 };
            let rgb: Arc<[u8]> = (0..28 * height * 3).map(|i| i as u8).collect();
            let jobs: Vec<_> = (0..count).map(|i| {
                let mut key = [0; 32];
                key[..8].copy_from_slice(&(i as u64).to_le_bytes());
                key[8] = clip as u8;
                media::EncodeJob::image_with_pixels(ImageKey(key), [1, 2, 2], rgb.clone(),
                    ImagePixels::full(28, height), 1, 1)
            }).collect();
            let spans = jobs.iter().enumerate().map(|(start, job)| MediaSpan { start, len: 1, key: job.key }).collect();
            MediaWaiter::new(clip, media::RequestMedia::new(spans, 1, count).unwrap(), jobs, 0).unwrap()
        };
        admission.enqueue(request(true)).unwrap();
        // Only accepted tickets receive submitted_at, not the full 320-pair clip.
        assert_eq!(admission.stats(0, 0).encodes, 1);
        let mut completed = Vec::new();
        for turn in 0..=PAIRS {
            if turn == 1 { admission.enqueue(request(false)).unwrap(); }
            // Hold one real LocalEncoder owner turn across scheduler steps.
            // No sleeping or timing-sensitive assertions.
            for _ in 0..3 { admission.progress_temporal(|_| false); }
            let owner = turns.recv_timeout(std::time::Duration::from_secs(5))
                .unwrap_or_else(|e| panic!("owner turn {turn}: {e}"));
            let super::super::EncoderJob::Vision(job) = owner.job else { panic!("expected a vision job") };
            let local = admission.encoder();
            assert!(local.running.is_some());
            assert!(local.queue.iter().filter(|p| Glm54Images::is_pair(&p.job)).count() <= 1);
            assert!(local.next <= turn as u64 + 3, "at most running + queued pair + still");
            // 320 x 260 ms of reported encoder time exceeds the single-ticket timeout.
            owner.encode_ns.store(260_000_000, Ordering::Release);
            owner.reply.send(Ok(job.output)).unwrap();
            let deadline = Instant::now() + std::time::Duration::from_secs(5);
            let local = admission.encoder_mut();
            let input = &local.running.as_ref().unwrap().pending.job;
            let pair = Glm54Images::is_pair(input);
            assert!(!local.wait_pair(Instant::now()), "expired budgets never collect a reply");
            assert_eq!(local.wait_pair(deadline), pair);
            assert!(!local.wait_pair(deadline), "each reply advances the scheduler once");
            match admission.poll(|_| false) {
                MediaPoll::Ready(ready) => completed.push((*ready.job(), turn)),
                MediaPoll::Pending => {}
                _ => panic!("unexpected admission outcome at turn {turn}"),
            }
        }
        assert_eq!(completed.len(), 2);
        assert!(!completed[0].0 && completed[0].1 <= 3, "still completion {completed:?}");
        assert_eq!(completed[1], (true, PAIRS));
        let stats = admission.stats(0, 0);
        assert!(stats.submit_waits > 0);
        assert_eq!((stats.submit_timeouts, stats.encode_timeouts), (0, 0));
    }

    #[test]
    fn kimi_canvas_boundary_is_identical_on_local_and_remote_admission() {
        use cuteafd_core::media::{ImageEncodeLimits, ImagePixels, ImageTokenGeometry};
        let limits = ImageEncodeLimits {
            max_patches: 65536,
            max_output_rows: 16384,
            max_canvas_pixels: 65536 * 14 * 14,
            geometry: ImageTokenGeometry::MERGED,
        };
        let (_send, _jobs) = mpsc::sync_channel::<super::super::Work>(2);
        let service = EncoderService {
            queue: Some(_send),
            owner: None,
            ledger: Default::default(),
            audio_ledger: None,
            audio_geometry: None,
            healthy: Arc::new(std::sync::atomic::AtomicBool::new(true)),
            turn: None, batch: false,
        };
        let config = ProcessorConfig::for_family(cuteafd_loader_io::media::ImageFamily::Qwen);
        let encoder = LocalEncoder::with_limits(service, &config, 1, limits);
        let handshake = super::super::remote::EncoderHandshake {
            encoder_id: cuteafd_loader_io::media::EncoderId([1; 32]),
            max_patches: limits.max_patches,
            max_output_rows: limits.max_output_rows,
            max_canvas_pixels: limits.max_canvas_pixels,
            output_width: 1,
            patch_size: 14,
            merge_size: 2,
            row_markers: 0,
            plan_hash: [2; 32],
        };
        assert_eq!(handshake.image_limits(), limits);
        let pixels = ImagePixels {
            source: [8192, 4096],
            canvas: [3584, 3584],
            content: [0, 0, 3583, 3584],
        };
        let bytes = (limits.max_canvas_pixels * 3) as usize;
        let job = media::EncodeJob::image_with_pixels(
            ImageKey([1; 32]),
            [1, 256, 256],
            vec![0; bytes].into(),
            pixels,
            16384,
            1,
        );
        assert!(encoder.validate(&job).is_ok());
        assert!(handshake
            .image_limits()
            .validate([1, 256, 256], pixels, 16384, bytes as u64)
            .is_ok());
        let mut over = pixels;
        over.canvas = [1, limits.max_canvas_pixels as u32 + 1];
        over.content = [0, 0, 1, over.canvas[1]];
        let over_job = media::EncodeJob::image_with_pixels(
            ImageKey([1; 32]),
            [1, 256, 256],
            vec![0; bytes + 3].into(),
            over,
            16384,
            1,
        );
        assert!(matches!(
            encoder.validate(&over_job),
            Err(MediaError::Features)
        ));
        assert!(handshake
            .image_limits()
            .validate([1, 256, 256], over, 16384, (bytes + 3) as u64)
            .is_err());
    }
    #[test]
    fn pcm_audio_uses_shared_owner_without_fp32_scratch() {
        use cuteafd_core::media::AudioTokenGeometry;
        let geometry = AudioTokenGeometry::PcmPatches {
            samples_per_token: 1920,
        };
        let (queue, jobs) = mpsc::sync_channel::<super::super::Work>(2);
        let owner = std::thread::spawn(move || {
            while let Ok(work) = jobs.recv() {
                let super::super::EncoderJob::Audio(mut job) = work.job else {
                    panic!("expected PCM job");
                };
                assert!(job.fp32_scratch.is_empty());
                assert_eq!(job.output.len(), job.pcm.len().div_ceil(1920) * 8192);
                job.output.fill(0x3f80);
                work.encode_ns.store(1_250_000, Ordering::Release);
                let _ = work.reply.send(Ok(job.output));
            }
        });
        let service = EncoderService {
            queue: Some(queue),
            owner: Some(super::super::push::OwnerThread::mock(owner)),
            ledger: Default::default(),
            audio_ledger: Some(Default::default()),
            audio_geometry: Some(geometry),
            healthy: Arc::new(std::sync::atomic::AtomicBool::new(true)),
            turn: None, batch: false,
        };
        let config = ProcessorConfig::for_family(cuteafd_loader_io::media::ImageFamily::Mimo);
        let mut encoder = LocalEncoder::new(service, &config, 8192, 256);
        let wrong =
            media::EncodeJob::audio(media::AudioKey([0; 32]), vec![0.0; 1921].into(), 1, 8192);
        assert!(encoder.submit(wrong).is_err());
        let job = media::EncodeJob::audio_with_geometry(
            media::AudioKey([1; 32]),
            vec![0.0; 1921].into(),
            2,
            8192,
            geometry,
        );
        let id = encoder.submit(job).unwrap();
        let deadline = Instant::now() + std::time::Duration::from_secs(30);
        loop {
            if let Some(output) = encoder.poll(id) {
                let output = output.unwrap();
                assert_eq!(
                    output.elapsed_ms, 1.25,
                    "must use native owner timing, not poll latency"
                );
                assert_eq!(output.features.len(), 2 * 8192 * 2);
                assert!(output.features.chunks_exact(2).all(|v| v == [0x80, 0x3f]));
                break;
            }
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
    }

    #[test]
    fn batch_capable_tower_encodes_queued_images_in_one_owner_turn() {
        use cuteafd_loader_io::media::ImageFamily;
        let (queue, jobs) = mpsc::sync_channel::<super::super::Work>(2);
        let turns = Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = turns.clone();
        let owner = std::thread::spawn(move || {
            while let Ok(work) = jobs.recv() {
                let super::super::EncoderJob::VisionBatch(batch) = work.job else { panic!("expected a batch") };
                seen.lock().unwrap().push(batch.len());
                let mut output = Vec::new();
                for (i, job) in batch.into_iter().enumerate() { output.extend(vec![i as u16 + 1; job.output.len()]); }
                work.encode_ns.store(2_000_000, Ordering::Release);
                let _ = work.reply.send(Ok(output));
            }
        });
        let service = EncoderService { queue: Some(queue), owner: Some(super::super::push::OwnerThread::mock(owner)),
            ledger: Default::default(), audio_ledger: None, audio_geometry: None,
            healthy: Arc::new(std::sync::atomic::AtomicBool::new(true)), turn: None, batch: true };
        let config = ProcessorConfig::for_family(ImageFamily::Hy4Flash);
        let mut encoder = LocalEncoder::new(service, &config, 2, 4096);
        // 2x2 patches -> 1 x (1 + 1) rows; 4x2 -> 2 x 2 rows (newline rows included).
        let job = |key: u8, h: u32, w: u32| media::EncodeJob::image(ImageKey([key; 32]), [1, h, w],
            vec![0; (h * w * 256 * 3) as usize].into(), (h as usize / 2) * (w as usize / 2 + 1), 2);
        let ids = [encoder.submit(job(1, 2, 2)).unwrap(), encoder.submit(job(2, 4, 2)).unwrap(),
            encoder.submit(job(3, 2, 2)).unwrap()];
        let deadline = Instant::now() + std::time::Duration::from_secs(30);
        let mut outputs = vec![None; 3];
        // Collect out of order: the packed reply must still split per member.
        for &i in [2usize, 0, 1].iter().cycle() {
            if outputs.iter().all(Option::is_some) { break; }
            if outputs[i].is_none() { outputs[i] = encoder.poll(ids[i]).map(|r| r.unwrap()); }
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        for (i, rows) in [2usize, 4, 2].into_iter().enumerate() {
            let output = outputs[i].take().unwrap();
            assert_eq!(output.features.len(), rows * 2 * 2);
            assert!(output.features.chunks_exact(2).all(|v| u16::from_le_bytes([v[0], v[1]]) == i as u16 + 1));
            assert_eq!(output.elapsed_ms, 2.0);
        }
        assert_eq!(*turns.lock().unwrap(), [3]);
    }

    #[test]
    fn rgb_extent_uses_the_processor_patch_size() {
        use cuteafd_loader_io::media::ImageFamily;
        for family in [ImageFamily::Mimo, ImageFamily::Qwen, ImageFamily::GlmFlash] {
            let (queue, _jobs) = mpsc::sync_channel::<super::super::Work>(2);
            let service = EncoderService {
                queue: Some(queue),
                owner: None,
                ledger: Default::default(),
                audio_ledger: None,
                audio_geometry: None,
                healthy: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            turn: None, batch: false,
            };
            let config = ProcessorConfig::for_family(family);
            let encoder = LocalEncoder::new(service, &config, 2, 256);
            let bytes = (config.patch * config.patch * 3 * 4) as usize;
            let mut job =
                media::EncodeJob::image(ImageKey([0; 32]), [1, 2, 2], vec![0; bytes].into(), 1, 2);
            assert!(encoder.validate(&job).is_ok());
            let wrong_patch = if config.patch == 14 { 16 } else { 14 };
            job.input = EncodeInput::Image {
                grid: [1, 2, 2],
                rgb8: vec![0; wrong_patch * wrong_patch * 3 * 4].into(),
                pixels: None,
            };
            assert!(matches!(encoder.validate(&job), Err(MediaError::Features)));
        }
    }

    #[test]
    fn local_health_rejects_cached_or_probe_admission_after_owner_exit() {
        let (queue, _jobs) = mpsc::sync_channel::<super::super::Work>(2);
        let health = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let owner_health = health.clone();
        let owner = std::thread::spawn(move || {
            let _health = super::super::OwnerHealth(owner_health);
        });
        owner.join().unwrap();
        let service = EncoderService {
            queue: Some(queue),
            owner: None,
            ledger: Default::default(),
            audio_ledger: None,
            audio_geometry: None,
            healthy: health,
            turn: None, batch: false,
        };
        let config = ProcessorConfig::for_family(cuteafd_loader_io::media::ImageFamily::Qwen);
        let encoder = LocalEncoder::new(service, &config, 2, 256);
        assert!(!encoder.healthy());
        assert!(!encoder.health_handle().load(Ordering::Acquire));
    }
    #[test]
    fn cancelled_owner_queue_is_backpressure_not_an_encode_failure() {
        let (queue, jobs) = mpsc::sync_channel::<super::super::Work>(2);
        let (gate, wait) = mpsc::sync_channel(0);
        let owner = std::thread::spawn(move || {
            wait.recv().unwrap();
            while let Ok(work) = jobs.recv() {
                if work.cancelled.load(Ordering::Acquire) {
                    continue;
                }
                let super::super::EncoderJob::Vision(mut job) = work.job else {
                    panic!("expected vision job")
                };
                job.output.fill(0x3f80);
                let _ = work.reply.send(Ok(job.output));
            }
        });
        let service = EncoderService {
            queue: Some(queue),
            owner: Some(super::super::push::OwnerThread::mock(owner)),
            ledger: Default::default(),
            audio_ledger: None,
            audio_geometry: None,
            healthy: Arc::new(std::sync::atomic::AtomicBool::new(true)),
            turn: None, batch: false,
        };
        let config = ProcessorConfig::for_family(cuteafd_loader_io::media::ImageFamily::Mimo);
        let mut encoder = LocalEncoder::new(service, &config, 2, 256);
        for n in 0..2 {
            let id = encoder
                .submit(media::EncodeJob::image(
                    ImageKey([n; 32]),
                    [1, 2, 2],
                    vec![0; 3072].into(),
                    1,
                    2,
                ))
                .unwrap();
            assert!(encoder.poll(id).is_none());
            encoder.cancel(id);
        }
        let id = encoder
            .submit(media::EncodeJob::image(
                ImageKey([2; 32]),
                [1, 2, 2],
                vec![0; 3072].into(),
                1,
                2,
            ))
            .unwrap();
        assert!(encoder.poll(id).is_none());
        assert_eq!(encoder.queue.len(), 1);
        gate.send(()).unwrap();
        let deadline = Instant::now() + std::time::Duration::from_secs(30);
        loop {
            if let Some(output) = encoder.poll(id) {
                assert_eq!(&*output.unwrap().features, &[0x80, 0x3f, 0x80, 0x3f]);
                break;
            }
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
    }

    #[test]
    fn long_history_is_queued_and_cancelled_without_owner_queue_overflow() {
        let (queue, jobs) = mpsc::sync_channel::<super::super::Work>(2);
        let owner = std::thread::spawn(move || {
            while let Ok(work) = jobs.recv() {
                if work.cancelled.load(Ordering::Acquire) {
                    continue;
                }
                let super::super::EncoderJob::Vision(mut job) = work.job else {
                    panic!("expected vision job")
                };
                job.output.fill(u16::from_le_bytes([job.rgb[0], 0x3f]));
                let _ = work.reply.send(Ok(job.output));
            }
        });
        let service = EncoderService {
            queue: Some(queue),
            owner: Some(super::super::push::OwnerThread::mock(owner)),
            ledger: Default::default(),
            audio_ledger: None,
            audio_geometry: None,
            healthy: Arc::new(std::sync::atomic::AtomicBool::new(true)),
            turn: None, batch: false,
        };
        let config = ProcessorConfig::for_family(cuteafd_loader_io::media::ImageFamily::Mimo);
        let mut encoder = LocalEncoder::new(service, &config, 2, 256);
        let mut ids = (0..64u8)
            .map(|i| {
                encoder
                    .submit(media::EncodeJob::image(
                        ImageKey([i; 32]),
                        [1, 2, 2],
                        vec![i; 3072].into(),
                        1,
                        2,
                    ))
                    .unwrap()
            })
            .collect::<Vec<_>>();
        encoder.cancel(ids.remove(20));
        let deadline = Instant::now() + std::time::Duration::from_secs(30);
        let mut completed = 0;
        while !ids.is_empty() {
            assert!(Instant::now() < deadline);
            ids.retain(|&id| {
                if let Some(output) = encoder.poll(id) {
                    let output = output.unwrap();
                    assert_eq!(
                        &*output.features,
                        &[output.key.bytes()[0], 0x3f, output.key.bytes()[0], 0x3f]
                    );
                    completed += 1;
                    false
                } else {
                    true
                }
            });
            std::thread::yield_now();
        }
        assert_eq!(completed, 63);
    }
}
