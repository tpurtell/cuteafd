//! A drafter-only restore, independent of the target prefix cache. The source is a real prefill's
//! tap output in slot zero. Move it to a cleared slot, invalidate the old slot, then require the
//! served draft to replay with exactly the eager result. No extra device ring or mark is allocated.
use super::{DraftCheck, DraftState, Mounted, Placement, BATCH};
use crate::shared::{
    golden_identity::{Cases, Report, Runner},
    prefix::PrefixCopies,
    qwen::scheduler::{Backend as _, DraftSeq, DraftTiming},
    speculation::dflash::{restore_into_zeros, RingSpan, RING},
    token_io::{SelectPlacement, TokenSelector},
};
use anyhow::{ensure, Context, Result};

// A direct call, both intermediate graph bounds, and a wrapped window.
pub(super) const LENGTHS: [usize; BATCH] = [128, 384, 1024, RING + 17];

type Member = (Placement, DraftState);
type Ring = (RingSpan, Vec<u8>);

struct Output {
    tokens: Vec<Vec<u32>>,
    confidence: Vec<u32>,
    rows: Vec<(&'static str, Vec<u8>)>,
}

impl Output {
    /// Identical bad data on the two routes must fail before the bitwise comparison.
    fn validate(&self, vocab: usize) -> Result<()> {
        fn floats(name: &str, values: impl Iterator<Item = f32>) -> Result<()> {
            let mut nonzero = false;
            for (i, value) in values.enumerate() {
                ensure!(value.is_finite(), "non-finite draft {name} at {i}");
                nonzero |= value != 0.0;
            }
            ensure!(nonzero, "empty or all-zero draft {name}");
            Ok(())
        }
        ensure!(self.tokens.iter().flatten().all(|&id| (id as usize) < vocab), "draft token outside vocabulary");
        floats("confidence", self.confidence.iter().copied().map(f32::from_bits))?;
        ensure!(self.rows.iter().map(|(name, _)| *name).eq(["hidden", "logits", "candidates", "scores", "features", "tokens"]),
            "incomplete draft readback");
        for &(name, ref bytes) in &self.rows {
            if name == "hidden" {
                let (words, tail) = bytes.as_chunks::<2>();
                ensure!(tail.is_empty(), "truncated draft hidden row");
                floats(name, words.iter().map(|&word| f32::from_bits(u32::from(u16::from_le_bytes(word)) << 16)))?;
                continue;
            }
            let (words, tail) = bytes.as_chunks::<4>();
            ensure!(tail.is_empty(), "truncated draft {name} row");
            let values = words.iter().copied().map(u32::from_le_bytes);
            if matches!(name, "candidates" | "tokens") {
                ensure!(values.clone().any(|id| id != 0), "empty or all-zero draft {name}");
                ensure!(values.clone().all(|id| (id as usize) < vocab), "draft {name} outside vocabulary");
                if name == "tokens" {
                    ensure!(values.eq(self.tokens.iter().flatten().copied()), "device and landed draft tokens differ");
                }
            } else {
                floats(name, values.map(f32::from_bits))?;
            }
        }
        Ok(())
    }

    fn compare(&self, actual: &Self) -> Result<()> {
        ensure!(self.tokens == actual.tokens, "draft tokens differ");
        ensure!(self.confidence == actual.confidence, "draft confidence bits differ");
        ensure!(self.rows.len() == actual.rows.len(), "draft output counts differ");
        for ((name, expected), (other, got)) in self.rows.iter().zip(&actual.rows) {
            ensure!(name == other, "draft output names differ");
            ensure!(expected.len() == got.len(), "draft {name} lengths differ");
            if let Some(i) = expected.iter().zip(got).position(|(a, b)| a != b) {
                anyhow::bail!("draft {name} differ at byte {i}");
            }
        }
        Ok(())
    }
}

impl Mounted<'_, '_> {
    fn draft_step(&self, copies: &PrefixCopies<'_>, selector: &mut TokenSelector<'_>, batch: &mut [Member]) -> Result<Output> {
        let depth = self.backend.drafter()?.common.cfg.drafts();
        // Clear every active output before each route, including the first graph launch.
        let outputs = self.backend.drafter()?.common.gqa_graph_outputs(batch.len())?;
        // SAFETY: disjoint scratch outputs on the fenced drafter stream, fixed through teardown.
        unsafe { copies.zero(&outputs.map(|(_, view)| view))? };
        let mut seqs = batch.iter_mut().map(|(placement, seq)| DraftSeq { placement, seq, depth }).collect::<Vec<_>>();
        let mut timing = DraftTiming::default();
        let tokens = self.backend.draft(&mut seqs, &mut timing, selector)?;
        ensure!(timing.steps == 1 && tokens.len() == batch.len() && tokens.iter().all(|t| t.len() == depth)
            && batch.iter().all(|(_, state)| state.confidence.len() == depth), "expected one complete, scored DFlash2 batch");
        let confidence = batch.iter().flat_map(|(_, state)| state.confidence.iter().map(|v| v.to_bits())).collect();
        let rows = outputs.into_iter().map(|(name, view)| Ok((name, copies.read(&[view])?))).collect::<Result<_>>()?;
        let output = Output { tokens, confidence, rows };
        output.validate(self.backend.geometry().vocab_size)?;
        Ok(output)
    }

    fn draft_counts(&self) -> Result<[usize; 3]> {
        Ok(self.backend.drafter()?.graphs.as_ref().context("no glm54.draft bank")?.bank.ran.get())
    }

    fn ring(&self, copies: &PrefixCopies<'_>, placement: &Placement) -> Result<Ring> {
        let drafter = self.backend.drafter()?;
        let d = &drafter.common;
        Ok((d.context_span(placement.slot, placement.len)?, copies.read(&d.gqa_window_planes(placement.slot)?)?))
    }

    fn restore_ring(&self, copies: &PrefixCopies<'_>, member: &mut Member, to: usize, wrote: &Ring) -> Result<()> {
        let (placement, state) = member;
        let (slot, at) = (placement.slot, placement.len);
        let drafter = self.backend.drafter()?;
        let d = &drafter.common;
        let source = d.gqa_window_planes(slot)?;
        let target = d.gqa_window_planes(to)?;
        ensure!(slot != to && source.len() == target.len(), "expected distinct GQA ring slots");
        let moves = target.iter().copied().zip(source.iter().copied()).map(|(dst, src)| (0, dst, src)).collect::<Vec<_>>();
        d.reset_context(to, 0)?;
        restore_into_zeros(copies, at, RING, wrote, &target, || d.restore_context(to, wrote.0, || {
            // SAFETY: distinct slots of the same full GQA rank, live through the fenced readback.
            unsafe { copies.copy_d2d(&moves) }
        }), || d.context_span(to, at))?;
        // A replay using a stale slot table must not find a second good copy.
        d.reset_context(slot, 0)?;
        // SAFETY: the source planes remain live through the fenced readback.
        unsafe { copies.zero(&source)? };
        ensure!(copies.read(&source)?.iter().all(|&b| b == 0), "source ring was not cleared");
        placement.slot = to;
        state.valid_from = d.context_span(to, at)?.context("no restored DFlash2 context")?.0;
        Ok(())
    }
}

pub(super) fn check(mounted: &mut Mounted<'_, '_>, cases: &Cases, check: DraftCheck, select: SelectPlacement, report: &mut Report) -> Result<()> {
    let backend = mounted.backend;
    let (readers, home) = {
        let drafter = backend.drafter()?;
        ensure!(drafter.graphs.is_some(), "--check-draft-graphs requires an active glm54.draft bank");
        (drafter.common.context_readers()?, usize::from(drafter.common.is_remote()))
    };
    ensure!(readers.len() == 1, "expected one whole DFlash2 rank");
    let copies = PrefixCopies::new(backend.library(), vec![readers])?;
    let geometry = backend.geometry();
    let mut selector = TokenSelector::new(backend.library(), select, geometry.vocab_size, geometry.decode_rows)?;
    backend.selector_ready(&mut selector)?;
    let _scores = backend.trace_draft_scores()?;
    let mut members = Vec::new();
    let mut rings = Vec::new();
    let widths = check.widths();
    for width in 1..=*widths.end() {
        let i = width - 1;
        // Move the anchor back one token per group in each source prompt. Every group
        // fits the original prompts and the fourth ring stays wrapped throughout.
        let offset = i / BATCH;
        let at = LENGTHS[i % BATCH] - offset;
        let name = format!("DFlash2 home {home} C{width} at {at}, restored ring, graph replay, candidates, logits, scores and confidence");
        let result = (|| -> Result<()> {
            let tokens = &cases.prompts[i % BATCH];
            let anchor = *tokens.get(at).context("missing anchor for the DFlash2 ring check")?;
            let mut placement = mounted.open(0, at)?;
            let mut state = DraftState::default();
            {
                let draft = backend.drafter()?;
                draft.common.reset_context(0, 0)?;
                // SAFETY: initialize the unused tail too. These disjoint planes live through the check.
                unsafe { copies.zero(&draft.common.gqa_window_planes(0)?)? };
            }
            for chunk in tokens[..at].chunks(geometry.prefill_rows) {
                let start = placement.len;
                backend.prefill_device(&mut placement, chunk, 0, mounted.cache()?.0.pool())?;
                backend.prefill_draft(&placement, start, chunk, Some(anchor), &mut state)?;
            }
            // Only the draft address (slot and position) survives. No target pages are restored.
            let address = Placement { slot: placement.slot, len: placement.len, ..Default::default() };
            mounted.close(placement)?;
            members.push((address, state));

            rings.push(mounted.ring(&copies, &members[i].0)?);
            // Seed the initial slots without running narrower draft steps in wide mode.
            if !widths.contains(&width) {
                return mounted.restore_ring(&copies, &mut members[i], width, &rings[i]);
            }
            let before = mounted.draft_counts()?;
            let eager = backend.eagerly(|| mounted.draft_step(&copies, &mut selector, &mut members))?;
            ensure!(mounted.draft_counts()? == before, "eager draft used the graph bank");
            eager.compare(&mounted.draft_step(&copies, &mut selector, &mut members)?)?;
            mounted.restore_ring(&copies, &mut members[i], width, &rings[i])?;
            let [hits, records, fallbacks] = mounted.draft_counts()?;
            let replay = mounted.draft_step(&copies, &mut selector, &mut members)?;
            ensure!(mounted.draft_counts()? == [hits + 1, records, fallbacks], "restored draft did not replay");
            for ((placement, _), wrote) in members.iter().zip(&rings) {
                ensure!(mounted.ring(&copies, placement)? == *wrote, "replay changed ring slot {}", placement.slot);
            }
            eager.compare(&replay)
        })();
        if widths.contains(&width) {
            report.push(&name, true, result.as_ref().err().map(|err| format!("{err:#}")).into_iter().collect());
        }
        result.context(name)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::golden_identity::some_tokens;

    const VOCAB: usize = 100_001;

    // Two words per field suffice to mutate one while the other remains valid and nonzero.
    fn sample() -> Output {
        let tokens = some_tokens(2);
        let words = |words: &[u32]| words.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
        let confidence = vec![0.0f32.to_bits(), 0.5f32.to_bits()];
        let rows = vec![
            ("hidden", vec![0, 0, 0x80, 0x3f]), ("logits", words(&confidence)),
            ("candidates", words(&tokens)), ("scores", words(&confidence)),
            ("features", words(&confidence)), ("tokens", words(&tokens)),
        ];
        Output { tokens: vec![tokens], confidence, rows }
    }

    #[test]
    fn comparisons_preserve_every_bit() -> Result<()> {
        let expected = sample();
        expected.validate(VOCAB)?;
        expected.compare(&sample())?;
        for i in 0..expected.rows.len() {
            let mut changed = sample();
            changed.rows[i].1[0] ^= 1;
            assert!(expected.compare(&changed).is_err());
        }
        let mut changed = sample();
        changed.confidence[1] += 1; // one ULP
        changed.validate(VOCAB)?;
        assert!(expected.compare(&changed).is_err());
        let mut changed = sample();
        changed.rows[1].1[..4].copy_from_slice(&(-0.0f32).to_le_bytes());
        changed.validate(VOCAB)?;
        assert!(expected.compare(&changed).is_err());
        let mut changed = sample();
        changed.tokens[0][0] += 1;
        assert!(expected.compare(&changed).is_err());
        assert!(changed.validate(VOCAB).is_err());
        Ok(())
    }

    #[test]
    fn identical_invalid_readbacks_are_rejected() {
        for i in 0..sample().rows.len() {
            let mut output = sample();
            output.rows[i].1.fill(0);
            assert!(output.validate(VOCAB).is_err(), "zero {}", output.rows[i].0);
            for value in [f32::NAN, f32::NEG_INFINITY] {
                let mut output = sample();
                let (name, bytes) = &mut output.rows[i];
                match *name {
                    "hidden" => bytes[..2].copy_from_slice(&value.to_le_bytes()[2..]),
                    "candidates" | "tokens" => bytes[..4].copy_from_slice(&(VOCAB as u32).to_le_bytes()),
                    _ => bytes[..4].copy_from_slice(&value.to_le_bytes()),
                }
                assert!(output.validate(VOCAB).is_err(), "invalid {}", output.rows[i].0);
            }
        }
        for value in [0.0f32, f32::NAN, f32::INFINITY] {
            let mut output = sample();
            output.confidence[1] = value.to_bits();
            assert!(output.validate(VOCAB).is_err());
        }
        let mut output = sample();
        output.tokens[0][0] = VOCAB as u32;
        output.rows[5].1[..4].copy_from_slice(&(VOCAB as u32).to_le_bytes());
        assert!(output.validate(VOCAB).is_err());
    }
}
