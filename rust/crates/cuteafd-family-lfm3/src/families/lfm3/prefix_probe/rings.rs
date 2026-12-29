//! The DFlash2 drafter's rings of a request that goes on from a prefix mark, on a card and real token IDs: they are those
//! the mark was made of, byte for byte, and propose the same tokens.
use super::super::{draft, engine::Engine, prefix::{Placement, Prefix}};
use crate::shared::speculation::dflash::{restore_into_zeros, DraftSeq};
use anyhow::{ensure, Context, Result};
use cuteafd_engine::prefix::{MarkSlot, PrefixFamily};
use cuteafd_loader_plan::draft_physical::RING;

fn drafts(engine: &Engine<'_>, p: &Placement, valid_from: usize, anchor: u32) -> Result<Vec<u32>> {
    let spec = engine.ranks[0].spec.as_ref().context("no drafter")?;
    let sequence = DraftSeq { slot: p.slot, anchor, position: p.len, valid_from };
    let mut blocks = engine.execute(|| spec.draft(&[sequence], &[spec.block() - 1], engine.ranks[0].weights.embed.buffer))?;
    ensure!(blocks.len() == 1, "{} drafts for one sequence", blocks.len());
    Ok(blocks.remove(0).tokens)
}

/// Prefills `tokens[..frontier]` with the drafter reading along, marks it while the drafter's last pass may still run, and
/// goes on from the mark in the other slot: from the card, and after the mark went to main memory and back.
pub fn check(engine: &Engine<'_>, prefix: &Prefix<'_>, tokens: &[u32], frontier: usize, chunk: usize) -> Result<serde_json::Value> {
    let spec = engine.ranks[0].spec.as_ref().context("the ring check needs --draft")?;
    let mark_rings = engine.ranks[0].cache.layout.mark_rings;
    ensure!(frontier > 0 && frontier < tokens.len() && frontier < spec.positions && chunk > 0 && mark_rings > 0,
        "the ring check needs marks with rings, a prefix and one token after it");
    let pages = u32::try_from(frontier.div_ceil(64))?;
    let boxed = anyhow::Error::from_boxed;
    let mut source = Placement { pages: (0..pages).collect(), slot: 0, len: 0 };
    prefix.bind(&mut source).map_err(boxed)?;
    for input in tokens[..frontier].chunks(chunk) {
        let start = source.len;
        engine.tapped(|| draft::prefill_tap(input.len(), 0..input.len()).into_iter().collect(),
            || super::append(engine, &mut source, input))?;
        engine.execute(|| spec.update(&draft::prefill_context(source.slot, start, input.len(), spec.positions)))?;
    }
    prefix.capture(MarkSlot(0), &source, frontier).map_err(boxed)?;
    let span = prefix.ring_span(&source, frontier)?;
    let wrote = (span, prefix.copies.read(&spec.drafter.gqa_window_planes(source.slot)?)?);
    let (first, _) = span.with_context(|| format!("the drafter's rings are not those of row {frontier}"))?;
    let anchor = tokens[frontier];
    let proposed = drafts(engine, &source, first, anchor)?;

    // The target's pages are shared: only rings and convolutions are compared here.
    let mut other = Placement { pages: source.pages.clone(), slot: 1, len: 0 };
    let planes = spec.drafter.gqa_window_planes(other.slot)?;
    let mark = engine.ranks[0].cache.mark(0)?;
    for from in ["card", "main memory"] {
        if from == "main memory" {
            let saved = prefix.copies.read(&[mark])?;
            // SAFETY: the mark has no reader: the restore before this was drained by the read of its rings.
            unsafe { prefix.copies.zero(&[mark])? };
            prefix.copies.drain()?;
            engine.ranks[0].stream.device.run(|| engine.ranks[0].stream.device.library.copy_h2d(mark, &saved))?;
        }
        prefix.bind(&mut other).map_err(boxed)?;
        ensure!(prefix.ring_span(&other, frontier)?.is_none(), "a new request has the rings of the one before it");
        let slot = other.slot;
        restore_into_zeros(&prefix.copies, frontier, RING, &wrote, &planes,
            || prefix.restore_mark(Some(MarkSlot(0)), span, &mut other, frontier),
            || spec.drafter.context_span(slot, frontier)).with_context(|| format!("restore from {from}"))?;
        let again = drafts(engine, &other, first, anchor)?;
        ensure!(again == proposed, "restored from {from} the drafter proposes {again:?}, not {proposed:?}");
    }
    let accepted = proposed.iter().zip(&tokens[frontier + 1..]).take_while(|(ours, text)| ours == text).count();
    // Not a check of its own: what an empty context, the state without rings in the mark, would have proposed.
    let cold = drafts(engine, &other, frontier, anchor)?;
    Ok(serde_json::json!({"frontier": frontier, "ring_rows": frontier - first, "ring_bytes": mark_rings,
        "mark_bytes": mark.bytes, "drafts": proposed, "drafts_as_in_the_text": accepted, "cold_drafts": cold}))
}
