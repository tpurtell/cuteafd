//! Two real GPUs (#1231): a prefill right after a prefix restore must not depend on when the restore's copies run, and
//! the fence over both GPUs must not make them wait for each other.
use super::*;
use super::super::cache::{Hy4Placement, Hy4Prefix};
use crate::shared::prefix::CudaCopyEngine;
use cuteafd_engine::prefix::{After, PrefixCache, PrefixConfig, PrefixFamily, SnapshotKind};
use cuteafd_ffi::test_support::CudaStreamGate;
use std::{sync::atomic::Ordering, time::{Duration, Instant}};

/// The pool's pages, and its state slots and marks.
pub(super) const PAGES: usize = 1024;
pub(super) const SLOTS: (usize, usize) = (REQUESTS, 40);
const REQUESTS: usize = 16;
/// Restore, prefill and capture rounds of the load, and the rows each adds.
const ROUNDS: usize = 6;
const STEP: usize = 9;
/// How long the held restore's copies wait; the prefill's first launches take far less.
const HOLD: Duration = Duration::from_secs(2);
/// Restores whose copies run as in serving, to count whether one is ever late by itself.
const FREE: usize = 8;
/// Restores timed for the fence's cost.
const TIMED: usize = 200;

type Cache<'a> = PrefixCache<CudaCopyEngine<'a>>;

enum Copies { Held, Finished, Free }

fn drain(engine: &Hy4Engine<'_>, family: &Hy4Prefix<'_>) -> Result<()> {
    // SAFETY: both copy streams live as long as the engine's caches.
    (0..2).try_for_each(|rank| unsafe { engine.library().cuda_stream_synchronize(family.copy_stream(rank)) })
}

/// An empty cache whose every page holds another text, so an early read finds that text and never the right rows of an
/// earlier restore. No comparison releases a page; only the timed restores after one do.
fn filled_cache<'a>(engine: &mut Hy4Engine<'a>, family: &Hy4Prefix<'a>, tokens: &[u32], unit_rows: usize) -> Result<Cache<'a>> {
    let mut cache = Cache::new(family.layout(),
        PrefixConfig { entries: SLOTS.1, mark_slots: engine.mark_slots(), keep_logits: true, min_tokens: 1 }, None)?;
    let (pages, pad) = (family.layout().pages, engine.cfg.engram_pad_id);
    let other: Vec<u32> = tokens.iter().rev().copied().cycle().take(pages * 64).collect();
    let mut filled = cache.admit_cold(family, other.len(), other.len(), |units| Hy4Placement::new(units, 0, pad))?.placement;
    ensure!(filled.units.len() == pages, "the other text fills {} of {pages} pages", filled.units.len());
    resume_prefill(engine, &mut filled, &other, unit_rows, true)?;
    cache.release(family, &filled.units)?;
    Ok(cache)
}

pub(super) fn check(engine: &mut Hy4Engine<'_>, tokens: &[u32], points: &[usize], rows: usize, unit_rows: usize) -> Result<()> {
    let late = held(engine, tokens, points, rows, unit_rows)?;
    let (serial, queued) = (load(engine, tokens, unit_rows, false)?, load(engine, tokens, unit_rows, true)?);
    let mut differ = Vec::new();
    for (request, (serial, queued)) in serial.iter().zip(&queued).enumerate() {
        if target_diff(serial, queued)?.0 != 0 { differ.push(request); }
    }
    println!("load: {REQUESTS} requests x {ROUNDS} restores queued back to back: {} requests differ {differ:?}", differ.len());
    ensure!(late.is_empty() && differ.is_empty(),
        "a prefill read restored rows before they were copied: restore points {late:?}, requests under load {differ:?}");
    Ok(())
}

/// Per restore point: prefill once and capture; then restore and prefill `rows` more tokens with the copy stream of the
/// tail page's GPU held, with the copies finished first (the reference), and with them left alone. All last-row logits
/// must be the same bits. The points where they are not.
fn held(engine: &mut Hy4Engine<'_>, tokens: &[u32], points: &[usize], rows: usize, unit_rows: usize) -> Result<Vec<usize>> {
    let library = engine.library();
    let family = engine.prefix()?;
    let mut cache = filled_cache(engine, &family, tokens, unit_rows)?;
    let (pad, vocab) = (engine.cfg.engram_pad_id, engine.cfg.vocab_size);
    let mut late = Vec::new();
    for &at in points {
        ensure!(at % 64 != 0 && at + rows <= tokens.len(), "a restore point inside a page, {rows} rows before the end");
        let (owner, cap) = ((at / 64) % 2, at + rows);
        let mut source = cache.admit_cold(&family, at, cap, |units| Hy4Placement::new(units, 0, pad))?.placement;
        let logits = resume_prefill(engine, &mut source, &tokens[..at], unit_rows, true)?;
        ensure!(cache.capture(&family, SnapshotKind::Prompt, &tokens[..at], &source, After::from_logits(&logits, true))?,
            "capture at {at} skipped");
        let mut restore = |engine: &mut Hy4Engine<'_>, copies: Copies| -> Result<(Vec<f32>, Duration)> {
            drain(engine, &family)?;
            let gate = matches!(copies, Copies::Held).then(|| -> Result<_> {
                // SAFETY: the stream outlives the gate, and the thread below releases it whatever this thread waits for.
                let gate = unsafe { CudaStreamGate::new(library, family.copy_stream(owner))? };
                let release = gate.release_handle();
                let thread = std::thread::spawn(move || { std::thread::sleep(HOLD); release.store(true, Ordering::Release); });
                Ok((gate, thread))
            }).transpose()?;
            let started = Instant::now();
            let admitted = cache.admit(&family, &tokens[..at + rows], cap, false, |units| Hy4Placement::new(units, 1, pad))?;
            ensure!(admitted.resume == at, "restored {} of {at} rows", admitted.resume);
            let mut placement = admitted.placement;
            placement.set_engram_tail_from_prefix(&tokens[..at], pad);
            if matches!(copies, Copies::Finished) { drain(engine, &family)?; }
            let logits = resume_prefill(engine, &mut placement, &tokens[at..at + rows], unit_rows, true)?;
            let took = started.elapsed();
            if let Some((gate, thread)) = gate {
                drop(gate);
                thread.join().map_err(|_| anyhow::anyhow!("the gate's release thread panicked"))?;
            }
            check_target_logits(&logits, 1, vocab)?;
            Ok((logits, took))
        };
        let (held, took) = restore(engine, Copies::Held)?;
        ensure!(took >= HOLD, "the held copies did not delay the prefill ({took:?})");
        let (finished, _) = restore(engine, Copies::Finished)?;
        let mut different = 0;
        for _ in 0..FREE {
            different += usize::from(target_diff(&finished, &restore(engine, Copies::Free)?.0)?.0 != 0);
        }
        let (values, max_abs) = target_diff(&finished, &held)?;
        println!("held restore: {at} rows + {rows}, tail page on GPU {owner}: {values}/{vocab} logits differ (max {max_abs:.4e}); \
            undelayed restores that differ: {different}/{FREE}");
        if values + different > 0 { late.push(at); }

        let (mut queue, mut copied) = (Vec::with_capacity(TIMED), Vec::with_capacity(TIMED));
        for _ in 0..TIMED {
            drain(engine, &family)?;
            let started = Instant::now();
            let admitted = cache.admit(&family, &tokens[..at + rows], cap, false, |units| Hy4Placement::new(units, 1, pad))?;
            queue.push(started.elapsed());
            drain(engine, &family)?;
            copied.push(started.elapsed());
            cache.release(&family, &admitted.placement.units)?;
        }
        let median = |times: &mut Vec<Duration>| { times.sort(); times[TIMED / 2].as_secs_f64() * 1e6 };
        println!("restore cost: {at} rows, idle GPUs, median of {TIMED}: {:.1} us to queue, {:.1} us until copied",
            median(&mut queue), median(&mut copied));
    }
    Ok(late)
}

/// [`REQUESTS`] conversations take turns: restore, prefill [`STEP`] rows, capture. `queued` leaves everything on the
/// streams, so restores and captures of all of them overlap; otherwise each copy finishes before the next step. The last
/// round's logits per request.
fn load(engine: &mut Hy4Engine<'_>, tokens: &[u32], unit_rows: usize, queued: bool) -> Result<Vec<Vec<f32>>> {
    let family = engine.prefix()?;
    let mut cache = filled_cache(engine, &family, tokens, unit_rows)?;
    let pad = engine.cfg.engram_pad_id;
    // Prompts of 65 to 260 rows: tail pages on both GPUs, and none a prefix of another.
    let prompts: Vec<Vec<u32>> = (0..REQUESTS).map(|request| tokens.iter().copied().cycle().skip(61 * request)
        .take(65 + 13 * request + ROUNDS * STEP).collect()).collect();
    let mut logits = vec![Vec::new(); REQUESTS];
    let started = Instant::now();
    for round in 0..=ROUNDS {
        for (request, prompt) in prompts.iter().enumerate() {
            let end = prompt.len() - (ROUNDS - round) * STEP;
            let (mut placement, start) = if round == 0 {
                (cache.admit_cold(&family, end, end, |units| Hy4Placement::new(units, request, pad))?.placement, 0)
            } else {
                let admitted = cache.admit(&family, &prompt[..end], end, false, |units| Hy4Placement::new(units, request, pad))?;
                ensure!(admitted.resume == end - STEP, "request {request} restored {} of {} rows", admitted.resume, end - STEP);
                let mut placement = admitted.placement;
                placement.set_engram_tail_from_prefix(&prompt[..end - STEP], pad);
                (placement, end - STEP)
            };
            if !queued { drain(engine, &family)?; }
            logits[request] = resume_prefill(engine, &mut placement, &prompt[start..end], unit_rows, round == ROUNDS)?;
            ensure!(cache.capture(&family, SnapshotKind::Prompt, &prompt[..end], &placement, After::default())?,
                "request {request} capture at {end} skipped");
            if !queued { drain(engine, &family)?; }
        }
    }
    println!("load: queued={queued}: {:.0} ms", started.elapsed().as_secs_f64() * 1e3);
    Ok(logits)
}

/// `CUTEAFD_TEST_SNAPSHOT` and `CUTEAFD_TEST_GOLDEN` name the checkpoint and the published fidelity set (its token windows).
/// Routed experts are skipped: the race is in the attention history, and the test then needs no Sparks. GPUs that wait for
/// each other end the test with a peer wait's timeout.
#[tokio::test]
#[ignore = "two RTX GPUs, a sealed native library and an installed Hy4-flash checkpoint"]
async fn a_prefill_after_a_restore_does_not_depend_on_when_its_copies_run() -> Result<()> {
    use clap::Parser;
    let env = |key: &str| std::env::var(key).with_context(|| format!("this test needs {key}"));
    let argv = ["cuteafd", "hy4f-golden", "--snapshot", &env("CUTEAFD_TEST_SNAPSHOT")?, "--golden", &env("CUTEAFD_TEST_GOLDEN")?,
        "--manifest", &env("CUTEAFD_PROGRAM_MANIFEST")?, "--device", "0", "--split-device", "1", "--attention-placement", "context",
        "--skip-routed-experts", "--resume-at", "100,164,1000", "--resume-rows", "8"].map(str::to_owned);
    let crate::cli::Commands::Hy4fGolden(mut args) = crate::cli::Cli::try_parse_from(argv)?.command else {
        anyhow::bail!("not hy4f-golden")
    };
    args.hold_restore_copies = true;
    run_golden(args).await
}
