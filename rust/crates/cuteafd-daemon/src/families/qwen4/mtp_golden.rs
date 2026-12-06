//! Compare emitted target tokens and logits under native MTP against scalar greedy decode.
//! Flash Next also has an optional teacher-forced draft-layer oracle.
use super::engine::{Allocator, MtpGroup, MtpOut, MtpRow, MtpSource, MtpTokens, Qwen4Engine, Qwen4Placement, DECODE_ROWS};
use super::speculate::{self, DraftSeq, DraftTiming, MtpSeq, Verified};
use super::{bf16s, similarity, GoldenArgs, Opened, Qwen4Architecture};
use crate::shared::memory::{DeviceAllocation, Tag};
use anyhow::{ensure, Context, Result};
use std::time::Instant;

// Private #267 vendor FP8 run and its independently sealed, generated-only target rows.
pub(super) const MOE_SNAPSHOT: &str = "7e689cc8aa1658cac9c3186dacd502852f312385";
pub(super) const MOE_REFERENCE_SHA256: &str = "05114366eb3ab5685b503cf64f8db503989f4b1ed5e49ffbbe5ea8e9550e29d2";

fn sealed_bytes(path: &std::path::Path, digest: &str) -> Result<Vec<u8>> {
    use sha2::{Digest, Sha256};
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    ensure!(format!("{:x}", Sha256::digest(&bytes)) == digest, "sealed Qwen4 MoE digest differs for {}", path.display());
    Ok(bytes)
}

pub(super) fn moe_target(root: &std::path::Path, snapshot: &std::path::Path) -> Result<cuteafd_bench::reference::Reference> {
    ensure!(snapshot.file_name().and_then(|s| s.to_str()) == Some(MOE_SNAPSHOT), "expected official Qwen4 MoE FP8 pilot snapshot");
    sealed_bytes(&snapshot.join("config.json"), "fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f")?;
    let reference: cuteafd_bench::reference::Reference = serde_json::from_slice(&sealed_bytes(
        &root.join("reference.json"), MOE_REFERENCE_SHA256)?)?;
    reference.validate()?;
    let window = reference.windows.first().context("missing Qwen4 MoE pilot window")?;
    ensure!(window.positions.len() == 32 && window.positions.iter().all(|p| window.roles[p.pos] == "gen"),
        "expected the official generated target positions");
    Ok(reference)
}

pub(super) fn moe_rows(root: &std::path::Path, windows: &[cuteafd_bench::reference::Window])
    -> Result<cuteafd_bench::fidelity_rows::RowsManifest> {
    let rows = serde_json::from_slice(&sealed_bytes(&root.join("rows/rows.json"),
        "0eff5358bd7d1c3d6523fbb7b50513ba5bdb37e9ee5addc6485c39767929f861")?)?;
    cuteafd_bench::fidelity_rows::coverage(&rows, windows)?;
    Ok(rows)
}

fn argmax(logits: &[f32]) -> u32 {
    logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0))).map_or(0, |(i, _)| i as u32)
}

fn words(path: &std::path::Path) -> Result<Vec<u32>> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    ensure!(bytes.len() % 4 == 0, "partial word in {}", path.display());
    Ok(bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect())
}

/// Validate the actual device/stream pair before using the diagnostic's host-facing buffers.
fn owner_stream<'e, 'lib>(engine: &'e Qwen4Engine<'lib>, device: i32)
    -> Result<&'e crate::shared::memory::device::Stream<'lib>> {
    let stream = engine.stream_for_device(device)?;
    ensure!(engine.owner_streams().first() == Some(&(device, stream.raw)) && engine.stream == stream.raw,
        "Qwen MTP diagnostic must run on the physical device and stream of rank 0");
    // SAFETY: the borrowed engine keeps the selected physical owner's stream alive.
    let stream_device = unsafe { engine.library.cuda_stream_device(stream.raw)? };
    ensure!(stream_device == device && engine.library.cuda_get_device()? == device,
        "Qwen MTP diagnostic active CUDA device differs from rank 0");
    Ok(stream)
}

fn download_target(engine: &Qwen4Engine<'_>, head: Option<crate::shared::token_io::DeviceLogits>,
    device: i32) -> Result<Vec<f32>> {
    let head = head.context("target diagnostic requires every target layer")?;
    let owner = owner_stream(engine, device)?;
    ensure!(head.stream == owner.raw, "target logits stream differs from rank 0 before download");
    // DeviceLogits downloads using the physical device returned for its producing stream.
    head.to_host(engine.library)
}

fn emitted_row(logits: &[f32], vocab: usize) -> Result<(u32, u64)> {
    ensure!(vocab > 0 && logits.len() == vocab && logits.iter().all(|x| x.is_finite()),
        "incomplete or non-finite Qwen target logit row");
    let bytes: Vec<_> = logits.iter().flat_map(|value| value.to_le_bytes()).collect();
    Ok((argmax(logits), cuteafd_api::openai::probe::fnv1a(&bytes)))
}

fn nll(logits: &[f32], target: u32) -> f64 {
    let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|&l| (l as f64 - top).exp()).sum();
    top + sum.ln() - logits[target as usize] as f64
}

/// The MTP layer on the golden target streams (teacher forced, decode-shaped
/// steps of 64 rows) against the torch reference in `dir`.
pub(super) fn mtp_oracle(args: &GoldenArgs, opened: &Opened, engine: &Qwen4Engine<'_>, dir: &std::path::Path)
    -> Result<()> {
    let cfg = &opened.cfg;
    ensure!(cfg.architecture == Qwen4Architecture::FlashNext,
        "independent Qwen4 MoE draft oracle unavailable; use the target reference and native MTP LosslessSet");
    let owner = owner_stream(engine, args.engine.device)?;
    let (h, vocab) = (cfg.hidden, cfg.vocab_size);
    let tokens = words(&args.golden.join("tokens.bin"))?;
    let t = tokens.len();
    ensure!(t >= 3 && tokens.iter().all(|&id| (id as usize) < vocab), "invalid MTP teacher-forcing tokens");
    let n = t - 1;
    let last = cfg.layers - 1;
    let streams = std::fs::read(args.golden.join(format!("layer{last:02}.bin")))?;
    let row = cfg.hc_count * h * 2;
    ensure!(streams.len() == t * row, "golden layer {last} streams do not match the tokens");
    let source = DeviceAllocation::new(&opened.library, streams.len(), Tag::staging("qwen4/golden-streams"))?;
    ensure!(source.buffer.device_id == owner.device.id, "MTP oracle source allocation belongs to another device");
    let _drain_source = owner.cancellation_guard("Qwen MTP diagnostic source");
    opened.library.copy_h2d(source.buffer, &streams)?;
    let ref_streams = std::fs::read(dir.join("mtp_streams.bin"))?;
    let ref_argmax = words(&dir.join("mtp_argmax.bin"))?;
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("meta.json"))?)?;
    let logit_rows: Vec<usize> = meta["logit_rows"].as_array().context("logit_rows")?.iter()
        .map(|r| r.as_u64().map(|r| r as usize).context("row")).collect::<Result<_>>()?;
    let ref_logits: Vec<_> = words(&dir.join("mtp_logits.bin"))?.into_iter().map(f32::from_bits).collect();
    ensure!(!logit_rows.is_empty() && logit_rows.windows(2).all(|pair| pair[0] < pair[1])
        && logit_rows.last().is_some_and(|&p| p < n) && ref_logits.len() == logit_rows.len() * vocab,
        "invalid MTP reference logit rows");
    ensure!(ref_argmax.len() == n && ref_streams.len() == n * row, "reference rows do not match the golden");
    let mut allocator = Allocator::new(engine.pages, engine.slots, cfg);
    let placement = allocator.admit(t)?;
    engine.start(&placement)?;
    let (mut agree, mut ours_ok, mut ref_ok, mut scored, mut ours_nll, mut row_cos) = (0, 0, 0, 0, 0f64, Vec::new());
    let mut logit_cos = Vec::new();
    let started = Instant::now();
    for first in (0..n).step_by(DECODE_ROWS) {
        let end = (first + DECODE_ROWS).min(n);
        let rows: Vec<MtpRow> = (first..end)
            .map(|p| MtpRow { position: p, token: tokens[p + 1], source: p as i32 }).collect();
        let next: Vec<u32> = rows.iter().map(|r| r.token).collect();
        let heads: Vec<usize> = (0..rows.len()).collect();
        let (best, logits) = engine.mtp_step(true, &[MtpGroup { placement: &placement, rows }],
            MtpSource::Buffer(source.buffer.ptr), &heads, MtpTokens::Host(&next), MtpOut::Download { logits: true })?;
        let logits = logits.context("logits")?;
        let ours = bf16s(&engine.mtp_output(end - first)?);
        let theirs = bf16s(&ref_streams[first * row..end * row]);
        ensure!(ours.len() == theirs.len() && best.len() == end - first && logits.len() == (end - first) * vocab,
            "incomplete MTP oracle output at row {first}");
        for (a, b) in ours.chunks_exact(cfg.hc_count * h).zip(theirs.chunks_exact(cfg.hc_count * h)) {
            row_cos.push(similarity(a, b).0);
        }
        for (i, p) in (first..end).enumerate() {
            let (token, _) = best[i];
            let l = &logits[i * vocab..(i + 1) * vocab];
            ensure!(token == argmax(l), "GPU and host argmax differ at row {p}");
            agree += usize::from(token == ref_argmax[p]);
            if p + 2 < t {
                scored += 1;
                ours_ok += usize::from(token == tokens[p + 2]);
                ref_ok += usize::from(ref_argmax[p] == tokens[p + 2]);
                ours_nll += nll(l, tokens[p + 2]);
            }
            if let Some(k) = logit_rows.iter().position(|&r| r == p) {
                logit_cos.push(similarity(l, &ref_logits[k * vocab..(k + 1) * vocab]).0);
            }
        }
    }
    let seconds = started.elapsed().as_secs_f64();
    row_cos.sort_by(f64::total_cmp);
    logit_cos.sort_by(f64::total_cmp);
    println!("MTP oracle: {n} rows in {} steps ({seconds:.2} s) | output streams cosine median {:.6} p1 {:.6} worst \
        {:.6} | logits cosine ({} rows) median {:.6} worst {:.6} | greedy draft agreement with the reference {:.2}% \
        | accuracy on x(t+2): engine {:.2}% reference {:.2}% | mean NLL engine {:.4} reference {:.4}",
        n.div_ceil(DECODE_ROWS), row_cos[row_cos.len() / 2], row_cos[row_cos.len() / 100], row_cos[0],
        logit_cos.len(), logit_cos[logit_cos.len() / 2], logit_cos[0], 100.0 * agree as f64 / n as f64,
        100.0 * ours_ok as f64 / scored as f64, 100.0 * ref_ok as f64 / scored as f64, ours_nll / scored as f64,
        meta["mean_nll"].as_f64().unwrap_or(f64::NAN));
    engine.drain_state()?;
    allocator.release(placement);
    Ok(())
}

/// Prefills `prompt` (with the MTP's canonical rows when `mtp`); returns the
/// last row's logits.
fn prefill(engine: &Qwen4Engine<'_>, placement: &mut Qwen4Placement, prompt: &[u32], mtp: Option<&mut MtpSeq>, device: i32)
    -> Result<Vec<f32>> {
    let mut logits = None;
    let mut mtp = mtp;
    let mut done = 0;
    for chunk in prompt.chunks(engine.prefill_rows) {
        let start = placement.len;
        let head = engine.prefill_device(placement, chunk, None, None, 1)?;
        logits = Some(download_target(engine, head, device)?);
        done += chunk.len();
        if let Some(seq) = mtp.as_deref_mut() {
            speculate::prefill_chunk(engine, placement, start, chunk, prompt.get(done).copied(), seq)?;
        }
    }
    logits.context("prefill needs every layer")
}

/// Greedy decoding of `count` tokens after the golden prompt, plain and with
/// MTP speculation at depth `depth` (`spec` verify, commit, MTP canonical
/// rows). Compare the selected token and raw F32 row hash at each emitted
/// position before measuring verify-step and MTP-step costs.
pub(super) fn spec_decode(args: &GoldenArgs, opened: &Opened, engine: &Qwen4Engine<'_>, count: usize, depth: usize,
    pilot: Option<&cuteafd_bench::reference::Reference>)
    -> Result<()> {
    let cfg = &opened.cfg;
    let vocab = cfg.vocab_size;
    ensure!(count >= 3 && (1..DECODE_ROWS).contains(&depth) && engine.weights.mtp.is_some(),
        "spec-decode requires at least three tokens and a loaded native MTP layer at a positive supported depth");
    let owner = owner_stream(engine, args.engine.device)?;
    let mut prompt = if cfg.architecture == Qwen4Architecture::Moe {
        let pilot = pilot.and_then(|r| r.windows.first()).context("missing sealed Qwen4 MoE target pilot")?;
        ensure!(args.prefill.is_none(), "Qwen4 MoE spec-decode uses the sealed official pilot prompt");
        pilot.tokens[..pilot.score_from].to_vec()
    } else {
        words(&args.golden.join("tokens.bin"))?
    };
    if let Some(p) = args.prefill {
        prompt.truncate(p);
    }
    let mut allocator = Allocator::new(engine.pages, engine.slots, cfg);
    ensure!(!prompt.is_empty() && prompt.iter().all(|&id| (id as usize) < vocab), "invalid spec-decode prompt");
    // Plain greedy.
    let mut placement = allocator.admit(prompt.len() + count + DECODE_ROWS)?;
    let first = emitted_row(&prefill(engine, &mut placement, &prompt, None, args.engine.device)?, vocab)?;
    let mut next = first.0;
    let mut plain = vec![first];
    let started = Instant::now();
    while plain.len() < count {
        let head = engine.verify_device(&mut [(&mut placement, &[next][..])], false)?;
        let logits = download_target(engine, head, args.engine.device)?;
        let row = emitted_row(&logits, vocab)?;
        next = row.0;
        plain.push(row);
    }
    let plain_s = started.elapsed().as_secs_f64();
    engine.drain_state()?;
    allocator.release(placement);
    // MTP speculation.
    let mut placement = allocator.admit(prompt.len() + count + DECODE_ROWS)?;
    let mut seq = MtpSeq::default();
    let row = emitted_row(&prefill(engine, &mut placement, &prompt, Some(&mut seq), args.engine.device)?, vocab)?;
    ensure!(row == plain[0], "spec-decode differs at emitted row 0: spec {row:?}, plain {:?}", plain[0]);
    next = row.0;
    seq.close(next);
    let mut out = vec![next];
    let (mut cycles, mut proposed, mut accepted) = (0usize, 0usize, 0usize);
    let mut by_position = vec![(0usize, 0usize); depth.max(1)];
    let mut timing = DraftTiming::default();
    let (mut verify_s, mut commit_s) = (0f64, 0f64);
    let started = Instant::now();
    while out.len() < count {
        let room = (count - out.len()).min(DECODE_ROWS - 1);
        let want = depth.min(room.saturating_sub(1));
        let drafts = speculate::draft(engine,
            &mut [DraftSeq { placement: &placement, seq: &mut seq, depth: want }], &mut timing)?.remove(0);
        let rows: Vec<u32> = std::iter::once(next).chain(drafts.iter().copied()).collect();
        let (start, history) = (placement.len, placement.history.clone());
        let timer = Instant::now();
        let spec = rows.len() > 1;
        let head = engine.verify_device(&mut [(&mut placement, &rows[..])], spec)?;
        let logits = download_target(engine, head, args.engine.device)?;
        verify_s += timer.elapsed().as_secs_f64();
        ensure!(logits.len() == rows.len() * vocab, "incomplete speculative verify output");
        let mut kept = 0;
        let mut after = 0;
        for j in 0..rows.len() {
            let row = emitted_row(&logits[j * vocab..(j + 1) * vocab], vocab)?;
            let at = out.len();
            ensure!(at < plain.len(), "spec-decode emitted past plain count {count}");
            ensure!(row == plain[at], "spec-decode differs at emitted row {at}: spec {row:?}, plain {:?}", plain[at]);
            let token = row.0;
            kept = j + 1;
            after = token;
            out.push(token);
            if j < drafts.len() {
                by_position[j].0 += 1;
                by_position[j].1 += usize::from(token == drafts[j]);
            }
            if drafts.get(j) != Some(&token) || out.len() >= count {
                break;
            }
        }
        cycles += 1;
        proposed += drafts.len();
        accepted += kept - 1;
        let timer = Instant::now();
        speculate::accept(engine, &mut [Verified { placement: &mut placement, seq: &mut seq, start, history,
            rows: &rows, first_row: 0, kept: Some((kept, after)), finished: false, neural: true }], spec)?;
        owner.drain()?;
        commit_s += timer.elapsed().as_secs_f64();
        next = after;
    }
    let mtp_s = started.elapsed().as_secs_f64();
    ensure!(out.len() == count && plain.len() == count && proposed > 0,
        "spec-decode did not cover all emitted rows with an active draft");
    println!("spec decode: {count} identical greedy tokens and full target logit row hashes, MTP depth {depth}");
    println!("  plain {:.1} tok/s ({:.2} ms/token) | MTP {:.1} tok/s over {cycles} cycles: {:.2} tokens/cycle, \
        accepted {accepted} of {proposed} drafts ({:.1}%) | per position: {}", count as f64 / plain_s,
        1e3 * plain_s / count as f64, count as f64 / mtp_s, count as f64 / cycles as f64,
        100.0 * accepted as f64 / proposed.max(1) as f64,
        by_position.iter().enumerate().filter(|(_, (n, _))| *n > 0)
            .map(|(j, (n, a))| format!("d{}: {:.1}%", j + 1, 100.0 * *a as f64 / *n as f64))
            .collect::<Vec<_>>().join(" "));
    println!("  per cycle: MTP steps {:.2} ms ({:.2} steps), verify {:.2} ms, commit+stash {:.2} ms",
        1e3 * timing.seconds / cycles as f64, timing.steps as f64 / cycles as f64, 1e3 * verify_s / cycles as f64,
        1e3 * commit_s / cycles as f64);
    // Step costs by rows (speculative verifies leave the state as it was).
    let pos = placement.len;
    let sample: Vec<u32> = out.iter().copied().cycle().take(DECODE_ROWS).collect();
    let mut line = String::from("  verify step (spec) ms by rows:");
    for rows in (1..=33).chain([40, 48, 56, 64]) {
        let tokens = &sample[..rows];
        let mut times = Vec::new();
        for _ in 0..7 {
            let mut p = placement.clone();
            let timer = Instant::now();
            let head = engine.verify_device(&mut [(&mut p, tokens)], true)?;
            download_target(engine, head, args.engine.device)?;
            times.push(timer.elapsed().as_secs_f64());
        }
        times.sort_by(f64::total_cmp);
        line += &format!(" {rows}:{:.2}", 1e3 * times[times.len() / 2]);
    }
    println!("{line}");
    let mut line = String::from("  MTP step ms by rows (with head):");
    for rows in [1usize, 2, 4, 8] {
        let group = MtpGroup { placement: &placement, rows: (0..rows)
            .map(|i| MtpRow { position: pos + i, token: sample[i], source: 0 }).collect() };
        let heads: Vec<usize> = (0..rows).collect();
        let mut times = Vec::new();
        for _ in 0..7 {
            let timer = Instant::now();
            engine.mtp_step(true, std::slice::from_ref(&group), MtpSource::Pending, &heads,
                MtpTokens::Host(&sample[..rows]), MtpOut::Download { logits: false })?;
            times.push(timer.elapsed().as_secs_f64());
        }
        times.sort_by(f64::total_cmp);
        line += &format!(" {rows}:{:.2}", 1e3 * times[times.len() / 2]);
    }
    println!("{line}");
    let mut times = Vec::new();
    for _ in 0..7 {
        let timer = Instant::now();
        engine.commit(&[(placement.slot, 0, 4)])?;
        owner.drain()?;
        times.push(timer.elapsed().as_secs_f64());
    }
    times.sort_by(f64::total_cmp);
    println!("  commit (4 rows, one sequence) {:.3} ms", 1e3 * times[3]);
    engine.drain_state()?;
    allocator.release(placement);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emitted_hash_includes_nonwinning_logit_bits() -> Result<()> {
        let values = [1.0, 1.0, -0.0];
        let (token, hash) = emitted_row(&values, 3)?;
        assert_eq!(token, 0);
        assert_eq!(format!("{hash:016x}"), cuteafd_api::openai::probe::summarize(0, &values, 0, &[]).hash);
        assert_ne!((token, hash), emitted_row(&[1.0, 1.0, 0.0], 3)?);
        assert!(emitted_row(&values[..2], 3).is_err());
        assert!(emitted_row(&[1.0, f32::NAN], 2).is_err());
        Ok(())
    }
}
