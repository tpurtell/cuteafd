//! Hardware qualification on checkpoint token IDs, including the production COW tail and retained marks.
pub(super) mod rings;
mod sweep;

use super::{
    batch::{Placement as Address, Tables},
    bms::PreparedStep,
    engine::Engine,
    prefix::{Placement, Prefix},
};
use crate::shared::{
    bms_seal::{call_units, commit_seals},
    decode_graph::device::{self, Cycle},
    prefill_pipeline::UnitSegment,
};
use anyhow::{ensure, Result};
use cuteafd_core::KV_BMS_SEAL_ROWS;
use cuteafd_engine::prefix::{MarkSlot, PrefixFamily, RefPagePool};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use sha2::{Digest, Sha256};
use std::ops::Range;

/// Split a probe continuation starting at `start` of length `len` into
/// single-forward pieces so every piece writes launch rows `0..piece.len()`
/// cleanly without overwriting an unread piece's activations and, on BMS pages,
/// never straddles a 64-token page boundary before sealing.
fn probe_steps(
    bms: bool,
    verify: bool,
    start: usize,
    len: usize,
    step: usize,
    unit_rows: usize,
) -> Result<Vec<Range<usize>>> {
    ensure!(step > 0 && unit_rows > 0, "LFM3 probe step must be nonzero");
    let mut pieces = Vec::new();
    if verify {
        let mut offset = 0;
        while offset < len {
            let pos = start + offset;
            let mut take = (len - offset).min(step);
            if bms {
                let room_in_page = KV_BMS_SEAL_ROWS - (pos % KV_BMS_SEAL_ROWS);
                take = take.min(room_in_page);
            }
            pieces.push(offset..offset + take);
            offset += take;
        }
        return Ok(pieces);
    }
    let mut offset = 0;
    while offset < len {
        let chunk_len = (len - offset).min(step);
        for u in call_units(bms, start + offset, chunk_len, unit_rows, 1, 1)? {
            pieces.push(offset + u.rows.start..offset + u.rows.end);
        }
        offset += chunk_len;
    }
    Ok(pieces)
}

/// Single-forward prefill spans covering `0..context` in chunks of `chunk`,
/// honoring BMS open-page boundaries so each span's activations stay resident
/// until its logits are read.
pub(super) fn prefill_steps(
    bms: bool,
    context: usize,
    chunk: usize,
    unit_rows: usize,
) -> Result<Vec<Range<usize>>> {
    probe_steps(bms, false, 0, context, chunk, unit_rows)
}

pub(super) fn append(engine: &Engine<'_>, p: &mut Placement, tokens: &[u32]) -> Result<()> {
    if !engine.bms() {
        let (unit, tables, end) = build_unit(engine, p, tokens, false)?;
        engine.forward(&tables, tokens, std::slice::from_ref(&unit))?;
        p.len = end;
        return Ok(());
    }
    let unit_rows = engine.ranks[0].work.capacity;
    let call_end = p.len + tokens.len();
    for u in call_units(true, p.len, tokens.len(), unit_rows, 1, 1)? {
        let slice = &tokens[u.rows.start..u.rows.end];
        append_prefill_piece(engine, p, slice, call_end)?;
    }
    Ok(())
}

fn append_prefill_piece(
    engine: &Engine<'_>,
    p: &mut Placement,
    slice: &[u32],
    call_end: usize,
) -> Result<()> {
    let (unit, tables, end) = build_unit(engine, p, slice, false)?;
    if engine.bms() {
        let prepared = PreparedStep::prefill(
            &tables,
            std::slice::from_ref(&unit),
            |_| {
                Ok(Address {
                    pages: &p.pages,
                    slot: p.slot,
                })
            },
            |_| Ok(call_end),
        )?;
        engine.forward_bms_prefill(&prepared, slice, std::slice::from_ref(&unit))?;
    } else {
        engine.forward(&tables, slice, std::slice::from_ref(&unit))?;
    }
    p.len = end;
    Ok(())
}

/// Run a single same-page decode piece (when BMS is active), commit any
/// completed page seal immediately, and return every row's logits before any
/// subsequent forward can overwrite launch row 0.
fn forward_decode_piece_and_collect(
    engine: &Engine<'_>,
    p: &mut Placement,
    slice: &[u32],
) -> Result<Vec<Vec<u8>>> {
    let before = p.len;
    if engine.bms() {
        ensure!(
            !slice.is_empty()
                && before / KV_BMS_SEAL_ROWS == (before + slice.len() - 1) / KV_BMS_SEAL_ROWS,
            "LFM3 BMS probe decode piece must stay within one 64-token page"
        );
    }
    let (unit, tables, end) = build_unit(engine, p, slice, true)?;
    engine.forward(&tables, slice, std::slice::from_ref(&unit))?;
    p.len = end;
    if engine.bms() {
        let seals = commit_seals(i32::try_from(p.slot)?, &p.pages, KV_BMS_SEAL_ROWS, before, end)?;
        if !seals.is_empty() {
            engine.seal_commit(&seals)?;
        }
    }
    let mut logits = Vec::with_capacity(slice.len());
    for i in 0..slice.len() {
        logits.push(bytes(engine, 0, engine.head(i..i + 1, slice.len())?)?);
    }
    Ok(logits)
}

/// Drive a single probe step (decode verify or prefill) on a sequence of
/// single-forward pieces, collecting each piece's logits and committing any
/// full-page seal before launching the next piece.
#[cfg(test)]
fn execute_probe_pieces<F, R, S, L>(
    bms: bool,
    verify: bool,
    start: usize,
    tokens: &[u32],
    step: usize,
    unit_rows: usize,
    mut forward_piece: F,
    mut read_row_logit: R,
    mut seal_piece: S,
) -> Result<Vec<L>>
where
    F: FnMut(usize, &[u32]) -> Result<()>,
    R: FnMut(usize, usize) -> Result<L>,
    S: FnMut(usize, usize) -> Result<()>,
{
    let pieces = probe_steps(bms, verify, start, tokens.len(), step, unit_rows)?;
    let mut collected = Vec::with_capacity(tokens.len());
    for range in pieces {
        let before = start + range.start;
        let after = start + range.end;
        let slice = &tokens[range];
        if bms && verify {
            ensure!(
                before / KV_BMS_SEAL_ROWS == (after - 1) / KV_BMS_SEAL_ROWS,
                "BMS verify piece straddled page boundary"
            );
        }
        forward_piece(before, slice)?;
        if bms && verify && after % KV_BMS_SEAL_ROWS == 0 {
            seal_piece(before, after)?;
        }
        for i in 0..slice.len() {
            collected.push(read_row_logit(i, slice.len())?);
        }
    }
    Ok(collected)
}

fn build_unit(
    engine: &Engine<'_>,
    p: &Placement,
    tokens: &[u32],
    decode: bool,
) -> Result<(UnitSegment, Tables, usize)> {
    let r = &engine.ranks[0];
    let end = p.len + tokens.len();
    let unit = UnitSegment {
        sequence: 0,
        rows: 0..tokens.len(),
        tokens: p.len..end,
        prompt_end: false,
        snapshot: false,
        head: false,
    };
    let mut tables = Tables::new(
        std::slice::from_ref(&unit),
        tokens.len(),
        r.work.context,
        r.cache.layout.ring,
        r.cache.layout.pages,
        r.cache.layout.slots,
        |_| {
            Ok(Address {
                pages: &p.pages,
                slot: p.slot,
            })
        },
    )?;
    tables.decode = decode;
    if decode {
        tables.decode_stride(r.cache.layout.pages, r.work.context)?;
    }
    Ok((unit, tables, end))
}
fn bytes(engine: &Engine<'_>, rank: usize, buf: Buffer) -> Result<Vec<u8>> {
    let stream = &engine.ranks[rank].stream;
    let mut host = vec![0; buf.bytes];
    // SAFETY: the destination exactly covers this retained view, the issuing stream joins its last writer.
    stream
        .device
        .run(|| unsafe { stream.device.library.copy_d2h(&mut host, buf, stream.raw) })?;
    Ok(host)
}

pub(super) fn check(
    engine: &Engine<'_>,
    prefix: &Prefix<'_>,
    tokens: &[u32],
    frontier: usize,
    chunk: usize,
    check_graphs: bool,
    sweep_widths: bool,
) -> Result<serde_json::Value> {
    ensure!(
        frontier > 0 && frontier < tokens.len() && chunk > 0,
        "prefix check needs a nonempty prefix and continuation"
    );
    let seq_pages = tokens.len().div_ceil(64);
    let mut pool = RefPagePool::new(engine.ranks[0].cache.layout.pages, 64);
    let mut source = Placement {
        pages: pool.alloc_for(0..seq_pages)?,
        slot: 0,
        len: 0,
    };
    prefix
        .bind(&mut source)
        .map_err(anyhow::Error::from_boxed)?;
    for input in tokens[..frontier].chunks(chunk) {
        append(engine, &mut source, input)?;
    }
    prefix
        .capture(MarkSlot(0), &source, frontier)
        .map_err(anyhow::Error::from_boxed)?;
    let fork = pool.fork(&source.pages, frontier, seq_pages)?;
    let copied = fork
        .copy
        .map(|copy| {
            let n = copy.rows;
            prefix.copy_rows(copy).map_err(anyhow::Error::from_boxed)?;
            Ok::<_, anyhow::Error>(n)
        })
        .transpose()?
        .unwrap_or(0);
    let mut restored = Placement {
        pages: fork.pages,
        slot: 1,
        len: 0,
    };
    prefix
        .bind(&mut restored)
        .map_err(anyhow::Error::from_boxed)?;
    prefix
        .restore(Some(MarkSlot(0)), &mut restored, frontier)
        .map_err(anyhow::Error::from_boxed)?;
    let compare_marks = |left: &Placement, right: &Placement| {
        prefix
            .capture(MarkSlot(0), left, left.len)
            .map_err(anyhow::Error::from_boxed)?;
        prefix
            .capture(MarkSlot(1), right, right.len)
            .map_err(anyhow::Error::from_boxed)?;
        let mut hash = Sha256::new();
        for (i, r) in engine.ranks.iter().enumerate() {
            let a = bytes(engine, i, r.cache.mark(0)?)?;
            let b = bytes(engine, i, r.cache.mark(1)?)?;
            ensure!(
                a == b,
                "LFM3 restored mark differs at rank {i}, frontier {}",
                left.len
            );
            hash.update(a);
        }
        Ok::<_, anyhow::Error>(format!("{:x}", hash.finalize()))
    };
    let before = compare_marks(&source, &restored)?;
    let bms = engine.bms();
    let head_rows = engine.ranks[0].work.head_rows;
    let unit_rows = engine.ranks[0].work.capacity;
    let verify = check_graphs || head_rows > 1;
    let step = if verify { head_rows } else { chunk };
    let target_len = if bms && verify && frontier % KV_BMS_SEAL_ROWS != 0 {
        let lead = KV_BMS_SEAL_ROWS - (frontier % KV_BMS_SEAL_ROWS);
        64.max(lead + head_rows)
    } else {
        64.max(head_rows)
    };
    let continuation = &tokens[frontier..tokens.len().min(frontier + target_len)];
    let pieces = probe_steps(bms, verify, frontier, continuation.len(), step, unit_rows)?;
    let mut digest = Sha256::new();
    if verify {
        ensure!(
            continuation.len() >= head_rows.max(if check_graphs { 4 } else { 1 })
                && pieces.iter().map(|r| r.len()).max().unwrap_or(0) >= head_rows,
            "LFM3 qualification needs a full real-token verify batch"
        );
    }
    // Exclude startup captures and launches from the real-token gate.
    let warm = (check_graphs && sweep_widths).then(device::snapshots);
    let mut swept_rows = 0;
    let mut max_verified_rows = 0;
    for range in pieces {
        let input = &continuation[range];
        if verify {
            // For wide qualification compare the entire verify step against
            // singleton forwards, not just singleton vocabulary projections.
            let direct = if head_rows > 64 {
                let mut rows = Vec::with_capacity(input.len());
                for token in input {
                    rows.extend(forward_decode_piece_and_collect(engine, &mut source, std::slice::from_ref(token))?);
                }
                rows
            } else {
                forward_decode_piece_and_collect(engine, &mut source, input)?
            };
            let before = restored.len;
            if bms {
                ensure!(
                    before / KV_BMS_SEAL_ROWS
                        == (before + input.len() - 1) / KV_BMS_SEAL_ROWS,
                    "LFM3 BMS restored verify piece must stay within one 64-token page"
                );
            }
            let (unit, tables, end) = build_unit(engine, &restored, input, true)?;
            let logits = engine.verify_and_head(
                &tables,
                input,
                std::slice::from_ref(&unit),
                0..input.len(),
                input.len(),
                check_graphs.then_some(Cycle::Decode),
                "decode",
                1,
                input.len(),
                false,
            )?;
            restored.len = end;
            if bms {
                let seals = commit_seals(
                    i32::try_from(restored.slot)?,
                    &restored.pages,
                    KV_BMS_SEAL_ROWS,
                    before,
                    end,
                )?;
                if !seals.is_empty() {
                    engine.seal_commit(&seals)?;
                }
            }
            let resumed = bytes(engine, 0, logits)?;
            // A real multi-row verify/head must reproduce every singleton
            // vocabulary row from the same restored continuation, not just
            // the first row or the top token.
            ensure!(
                resumed.len() == input.len() * 128000 * 4,
                "LFM3 verify logit extent differs from the continuation"
            );
            for (i, (actual, expected)) in
                resumed.chunks_exact(128000 * 4).zip(&direct).enumerate()
            {
                ensure!(
                    actual == expected.as_slice(),
                    "LFM3 prefix continuation differs at predictor {}",
                    source.len - input.len() + i
                );
                digest.update(expected);
            }
            if sweep_widths {
                ensure!(input.len() == 128 && direct.len() == 128 && !bms,
                    "width sweep requires one non-BMS M128 continuation");
                swept_rows = sweep::check(engine, prefix, &mut pool, &source, input, &direct)?;
            }
            max_verified_rows = max_verified_rows.max(input.len());
        } else {
            let source_end = source.len + input.len();
            append_prefill_piece(engine, &mut source, input, source_end)?;
            let mut direct = Vec::with_capacity(input.len());
            for i in 0..input.len() {
                direct.push(bytes(engine, 0, engine.head(i..i + 1, input.len())?)?);
            }
            let restored_end = restored.len + input.len();
            append_prefill_piece(engine, &mut restored, input, restored_end)?;
            for (i, expected) in direct.iter().enumerate() {
                let resumed = bytes(engine, 0, engine.head(i..i + 1, input.len())?)?;
                ensure!(
                    &resumed == expected,
                    "LFM3 prefix continuation differs at predictor {}",
                    source.len - input.len() + i
                );
                digest.update(expected);
            }
        }
    }
    if verify {
        ensure!(max_verified_rows == head_rows, "LFM3 did not exercise the admitted verify rows");
    }
    let mut graph_counts = Vec::new();
    if check_graphs {
        let stats = device::snapshots();
        for rank in &engine.ranks {
            let gpu = rank.stream.device.id;
            let counts = stats
                .iter()
                .find(|s| s.device == gpu)
                .and_then(|s| s.cycles.get(&Cycle::Decode));
            let Some(counts) = counts else {
                anyhow::bail!("missing LFM3 decode graph telemetry for device {gpu}")
            };
            let mut counts = *counts;
            if let Some(warm) = &warm {
                let before = warm.iter().find(|s| s.device == gpu)
                    .and_then(|s| s.cycles.get(&Cycle::Decode))
                    .ok_or_else(|| anyhow::anyhow!("missing prewarm telemetry for device {gpu}"))?;
                // Each width runs exactly one whole-step graph per rank for
                // verify and one for decode, including the outer M128 verify.
                let steps = 2 * head_rows as u64;
                ensure!(
                    counts.hits == before.hits + steps
                        && counts.segments_launched == before.segments_launched + steps
                        && counts.captures == before.captures,
                    "LFM3 expected {steps} prewarmed replays on device {gpu}: before={before:?}, after={counts:?}"
                );
                counts.hits -= before.hits;
                counts.segments_launched -= before.segments_launched;
                counts.captures -= before.captures;
            }
            ensure!(
                counts.hits > 0 && counts.segments_launched > 0,
                "no decode graph replay on device {gpu}: {counts:?}"
            );
            graph_counts.push(serde_json::json!({"device":gpu,"hits":counts.hits,"captures":counts.captures,"launches":counts.segments_launched}));
        }
    }
    let after = compare_marks(&source, &restored)?;
    prefix.drain().map_err(anyhow::Error::from_boxed)?;
    Ok(
        serde_json::json!({"frontier":frontier,"tail_copied_rows":copied,"continued_rows":continuation.len(),"max_verified_rows":max_verified_rows,
        "swept_rows_per_mode":swept_rows,"decode_graphs":graph_counts,"mark_sha256":before,"continued_mark_sha256":after,"logits_sha256":format!("{:x}",digest.finalize())}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bms_probe_verify_clamps_unaligned_frontier_and_collects_logits_before_next_forward(
    ) -> Result<()> {
        // Unaligned frontier 63 with 4 verify rows per step must split [63..64]
        // (finishing and sealing page 0) before [64..68] starts on page 1.
        let pieces = probe_steps(true, true, 63, 9, 4, 4096)?;
        assert_eq!(pieces, vec![0..1, 1..5, 5..9]);
        for r in &pieces {
            assert_eq!(
                (63 + r.start) / KV_BMS_SEAL_ROWS,
                (63 + r.end - 1) / KV_BMS_SEAL_ROWS,
                "every BMS verify piece must stay in one 64-token page: {r:?}"
            );
        }

        // Simulate a shared activation buffer written from launch row 0 on every
        // forward: reading logits per piece before the next forward must return
        // exact token-aligned logits with zero overwritten or stale rows, and
        // commit page 0's seal before page 1's forward runs.
        let tokens = [100u32, 101, 102, 103];
        let resident_activations = std::cell::RefCell::new(Vec::<u32>::new());
        let events = std::cell::RefCell::new(Vec::<String>::new());
        let logits = execute_probe_pieces(
            true,
            true,
            63,
            &tokens,
            4,
            4096,
            |pos, slice| {
                let mut buf = resident_activations.borrow_mut();
                buf.clear();
                buf.extend_from_slice(slice);
                events.borrow_mut().push(format!("fwd:{pos}..{}", pos + slice.len()));
                Ok(())
            },
            |row, live| {
                let buf = resident_activations.borrow();
                ensure!(live == buf.len(), "live width mismatch");
                let v = buf[row];
                events.borrow_mut().push(format!("read:{row}={v}"));
                Ok(v)
            },
            |before, after| {
                events.borrow_mut().push(format!("seal:{before}..{after}"));
                Ok(())
            },
        )?;
        assert_eq!(logits, vec![100, 101, 102, 103]);
        assert_eq!(
            events.into_inner(),
            vec![
                "fwd:63..64",
                "seal:63..64",
                "read:0=100",
                "fwd:64..67",
                "read:0=101",
                "read:1=102",
                "read:2=103",
            ]
        );
        Ok(())
    }

    #[test]
    fn bms_probe_prefill_splits_unaligned_chunks_into_single_forwards() -> Result<()> {
        // Non-verify prefill at unaligned frontier 63 with chunk=4 splits into
        // single-forward pieces [63..64], [64..67], [67..71].
        let pieces = probe_steps(true, false, 63, 8, 4, 4096)?;
        assert_eq!(pieces, vec![0..1, 1..4, 4..8]);
        // Non-BMS preserves raw step chunking.
        assert_eq!(probe_steps(false, true, 63, 9, 4, 4096)?, vec![0..4, 4..8, 8..9]);
        // Unaligned golden prefill_steps (chunk=50 over 110 tokens):
        // 0..50 (aligned), then 50..100 splits at 64 into 50..64 + 64..100, then 100..110.
        assert_eq!(
            prefill_steps(true, 110, 50, 4096)?,
            vec![0..50, 50..64, 64..100, 100..110]
        );
        Ok(())
    }
}
