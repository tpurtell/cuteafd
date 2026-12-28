//! Private static RTX experiment. Keep encoder and prefill serialized on the
//! existing owner. Only greedy rows with full, disjoint KV reservations overlap.
use super::*;
use cuteafd_ffi::qwen3_asr::QWEN3_ASR_DEC_MAX_DECODE_ROWS as MAX_ROWS;

pub(super) trait BatchDecoder {
    fn step(
        &mut self,
        ids: &[u32],
        positions: &[i32],
        tables: &[i32],
        next: &mut [u32],
    ) -> Result<(), Qwen3AsrError>;
}

impl BatchDecoder for NativeQwen3AsrDecoder {
    fn step(
        &mut self,
        ids: &[u32],
        positions: &[i32],
        tables: &[i32],
        next: &mut [u32],
    ) -> Result<(), Qwen3AsrError> {
        self.decode_batch(ids, positions, tables, next, None)
    }
}

struct Row {
    pages: Vec<i32>,
    plan: AsrPromptPlan,
    stages: AsrStages,
    prep: Duration,
    samples: usize,
    duration_seconds: f64,
    forced_lang: Option<String>,
    generated: Vec<u32>,
    next: u32,
    steps: usize,
    decode: Duration,
    longest_step: Duration,
}

enum Admission {
    Active(Row),
    Silent(TranscriptionOutput, usize),
    Serial,
}

fn prepare<A: AsrAudioOps, D: AsrDecoderOps<A>>(
    job: &mut AsrJob,
    audio: &mut A,
    decoder: &mut D,
    tokenizer: &LoadedTokenizer,
    pool: usize,
    max_new: usize,
    free: &mut Vec<i32>,
) -> Result<Admission, AsrRunError> {
    if job.req.temperature != 0.0 {
        return Ok(Admission::Serial);
    }
    let (pcm, prep) = job.take_upload(pool)?;
    let samples = pcm.len();
    if samples > ASR_MAX_CLIP_SAMPLES {
        job.decoded = Some((pcm, prep));
        return Ok(Admission::Serial);
    }
    let req = &job.req;
    let cancelled = || job.reply.is_closed();
    match prepare_asr_pcm_utterance(
        tokenizer,
        pool,
        max_new,
        &pcm,
        req.language.as_deref(),
        req.prompt.as_deref(),
        &cancelled,
    )? {
        PreparedAsrUtterance::Silent(out) => Ok(Admission::Silent(out, samples)),
        PreparedAsrUtterance::Ready {
            pcm_16k,
            duration_seconds,
            forced_lang,
            plan,
        } => {
            // Compute the cap against the *entire* pool, exactly as in C1.
            // Lack of space postpones a request, never shortens its output.
            let needed = (plan.token_ids.len() + plan.effective_max_new_tokens)
                .div_ceil(QWEN3_ASR_DEC_PAGE_SIZE);
            let Some(offset) = free.len().checked_sub(needed) else {
                job.decoded = Some((pcm, prep));
                return Ok(Admission::Serial);
            };
            let (stages, next) = AsrStages::prefill(
                audio,
                decoder,
                &pcm_16k,
                &plan,
                &free[offset..],
                None,
                None,
                &cancelled,
            )?;
            Ok(Admission::Active(Row {
                pages: free.split_off(offset),
                plan,
                stages,
                prep,
                samples,
                duration_seconds,
                forced_lang,
                generated: Vec::new(),
                next,
                steps: 0,
                decode: Duration::ZERO,
                longest_step: Duration::ZERO,
            }))
        }
    }
}

fn publish(
    work: &mut AsrWork<'_>,
    index: usize,
    samples: usize,
    out: TranscriptionOutput,
) -> Result<(), AsrRunError> {
    work.jobs[index].req.stream.publish_chunk(&out.text);
    let mut pending = PendingTranscript {
        samples: 0,
        outputs: Vec::new(),
        partial: &work.counters.partial,
    };
    pending.push(samples, out);
    work.complete(index, Ok(pending.finish()))
}

/// Return false when the head needs the ordinary serial path. Never wait to fill
/// the batch. At most one new prefill can delay an already-running decode step.
pub(super) fn run<A: AsrAudioOps, D: AsrDecoderOps<A> + BatchDecoder>(
    work: &mut AsrWork<'_>,
    audio: &mut A,
    decoder: &mut D,
    tokenizer: &LoadedTokenizer,
    cfg: &Qwen3AsrCheckpointConfig,
    pages: &[i32],
    max_new: usize,
) -> Result<bool, AsrRunError> {
    let pool = pages.len() * QWEN3_ASR_DEC_PAGE_SIZE;
    if pool <= max_new.saturating_mul(2) || work.jobs[0].req.temperature != 0.0 {
        return Ok(false);
    }
    let mut rows: Vec<Row> = Vec::with_capacity(MAX_ROWS);
    let mut free = pages.to_vec();
    let mut tables = Vec::with_capacity(MAX_ROWS * pages.len());
    let mut widths = [0usize; MAX_ROWS];
    loop {
        // One channel receive after a step gives us at most one candidate.
        // While deferred is occupied the channel stays untouched.
        if rows.len() != work.jobs.len() {
            let index = rows.len();
            assert_eq!(work.jobs.len(), index + 1);
            assert!(work.deferred.is_none());
            match prepare(
                &mut work.jobs[index],
                audio,
                decoder,
                tokenizer,
                pool,
                max_new,
                &mut free,
            ) {
                Ok(Admission::Active(row)) => rows.push(row),
                Ok(Admission::Silent(out, n)) => publish(work, index, n, out)?,
                Ok(Admission::Serial) if index == 0 => return Ok(false),
                Ok(Admission::Serial) => work.deferred = Some(work.jobs.remove(index)),
                Err(err) => work.complete(index, Err(err))?,
            }
        }

        // Retire EOS, length and disconnected rows independently before every
        // native launch, including after a potentially long sibling prefill.
        for i in (0..rows.len()).rev() {
            let cancelled = work.jobs[i].reply.is_closed();
            let row = &mut rows[i];
            let eos = cfg.eos_token_ids.contains(&row.next);
            if !cancelled && !eos {
                row.generated.push(row.next);
                if row.generated.len() < row.plan.effective_max_new_tokens {
                    continue;
                }
            }
            let row = rows.remove(i);
            free.extend(row.pages);
            if cancelled {
                work.complete(i, Err(AsrRunError::Cancelled(CancelPhase::MidDecode)))?;
                continue;
            }
            match row.stages.finish(
                tokenizer,
                &row.plan,
                row.forced_lang,
                row.duration_seconds,
                &row.generated,
                eos,
                (row.plan.token_ids.len() + row.steps) as i32,
                false,
                row.prep,
                row.decode,
                row.steps,
                row.longest_step,
            ) {
                Ok((out, _)) => publish(work, i, row.samples, out)?,
                Err(err) => work.complete(i, Err(err))?,
            }
        }
        let n = rows.len();
        assert_eq!(work.jobs.len(), n);
        if n == 0 {
            if widths.iter().any(|&calls| calls != 0) {
                tracing::info!(?widths, "Qwen3-ASR decode calls by batch width 1 through 4");
            }
            return Ok(true);
        }
        let stride = rows.iter().map(|r| r.pages.len()).max().unwrap();
        tables.clear();
        let mut ids = [0; MAX_ROWS];
        let mut positions = [0; MAX_ROWS];
        let mut next = [0; MAX_ROWS];
        for (i, row) in rows.iter().enumerate() {
            ids[i] = row.next;
            positions[i] = (row.plan.token_ids.len() + row.steps) as i32;
            tables.extend_from_slice(&row.pages);
            tables.resize((i + 1) * stride, -1);
        }
        // Native returns one status for the whole launch and stream drain, with
        // no per-row indication of valid KV or tokens. Fail every submitted row
        // on error. Recoverable uses the serial retryable 503 and leaves deferred
        // and queued jobs intact. Only sticky CUDA faults quarantine the owner.
        let start = Instant::now();
        decoder
            .step(&ids[..n], &positions[..n], &tables, &mut next[..n])
            .map_err(|err| classify_native_error("decoder batch", err))?;
        let elapsed = start.elapsed();
        widths[n - 1] += 1;
        for (row, token) in rows.iter_mut().zip(next) {
            row.next = token;
            row.steps += 1;
            row.decode += elapsed;
            row.longest_step = row.longest_step.max(elapsed);
        }
        // Publish any terminal row before spending time on a new sibling's prefill.
        let terminal = rows.iter().zip(&work.jobs).any(|(r, job)| {
            job.reply.is_closed()
                || cfg.eos_token_ids.contains(&r.next)
                || r.generated.len() + 1 >= r.plan.effective_max_new_tokens
        });
        if !terminal
            && n < MAX_ROWS
            && work.deferred.is_none()
            && free.len() * QWEN3_ASR_DEC_PAGE_SIZE > max_new
        {
            if let Ok(job) = work.rx.try_recv() {
                if !job.reply.is_closed() {
                    work.jobs.push(job);
                }
            }
        }
    }
}
