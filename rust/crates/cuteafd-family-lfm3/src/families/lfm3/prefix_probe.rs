//! Hardware qualification on checkpoint token IDs, including the production COW tail and retained marks.
use super::{
    batch::{Placement as Address, Tables},
    bms::PreparedStep,
    engine::Engine,
    prefix::{Placement, Prefix},
};
use crate::shared::{
    bms_seal::{append_pieces, call_units, commit_seals},
    decode_graph::device::{self, Cycle},
    prefill_pipeline::UnitSegment,
};
use anyhow::{ensure, Result};
use cuteafd_engine::prefix::{MarkSlot, PrefixFamily, RefPagePool};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use sha2::{Digest, Sha256};

pub(super) fn append(engine: &Engine<'_>, p: &mut Placement, tokens: &[u32]) -> Result<()> {
    append_with_decode(engine, p, tokens, false)
}

fn append_with_decode(
    engine: &Engine<'_>,
    p: &mut Placement,
    tokens: &[u32],
    decode: bool,
) -> Result<()> {
    if !engine.bms() {
        let (unit, tables, end) = build_unit(engine, p, tokens, decode)?;
        engine.forward(&tables, tokens, std::slice::from_ref(&unit))?;
        p.len = end;
        return Ok(());
    }
    if decode {
        let start = p.len;
        for piece in append_pieces(start..start + tokens.len(), true) {
            let slice = &tokens[piece.start - start..piece.end - start];
            let (unit, tables, end) = build_unit(engine, p, slice, true)?;
            engine.forward(&tables, slice, std::slice::from_ref(&unit))?;
            p.len = end;
            let seals = commit_seals(i32::try_from(p.slot)?, &p.pages, 64, piece.start, end)?;
            if !seals.is_empty() {
                engine.seal_commit(&seals)?;
            }
        }
        return Ok(());
    }
    let unit_rows = engine.ranks[0].work.capacity;
    let call_end = p.len + tokens.len();
    for u in call_units(true, p.len, tokens.len(), unit_rows, 1, 1)? {
        let slice = &tokens[u.rows.start..u.rows.end];
        let (unit, tables, end) = build_unit(engine, p, slice, false)?;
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
        p.len = end;
    }
    Ok(())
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
    let continuation = &tokens[frontier..tokens.len().min(frontier + 64)];
    let mut digest = Sha256::new();
    let head_rows = engine.ranks[0].work.head_rows;
    let verify = check_graphs || head_rows > 1;
    let step = if verify { head_rows } else { chunk };
    if verify {
        ensure!(
            continuation.len() >= head_rows.max(if check_graphs { 4 } else { 1 }),
            "LFM3 qualification needs a full real-token verify batch"
        );
    }
    let mut max_verified_rows = 0;
    for input in continuation.chunks(step) {
        append_with_decode(engine, &mut source, input, verify)?;
        let mut direct = Vec::with_capacity(input.len());
        for i in 0..input.len() {
            direct.push(bytes(engine, 0, engine.head(i..i + 1, input.len())?)?);
        }
        if verify {
            let (unit, tables, end) = build_unit(engine, &restored, input, true)?;
            let before = restored.len;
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
            )?;
            restored.len = end;
            if engine.bms() {
                let seals = commit_seals(i32::try_from(restored.slot)?, &restored.pages, 64, before, end)?;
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
            for (i, (actual, expected)) in resumed.chunks_exact(128000 * 4).zip(&direct).enumerate() {
                ensure!(
                    actual == expected.as_slice(),
                    "LFM3 prefix continuation differs at predictor {}",
                    source.len - input.len() + i
                );
                digest.update(expected);
            }
            max_verified_rows = max_verified_rows.max(input.len());
        } else {
            append(engine, &mut restored, input)?;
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
        "decode_graphs":graph_counts,"mark_sha256":before,"continued_mark_sha256":after,"logits_sha256":format!("{:x}",digest.finalize())}),
    )
}
