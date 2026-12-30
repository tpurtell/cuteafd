//! A drafter-only restore, independent of the target prefix cache. The source is a real prefill's
//! tap output in slot zero. Move it to a cleared slot, invalidate the old slot, then require the
//! served draft to replay with exactly the eager result. No extra device ring or mark is allocated.
use super::{DraftState, Mounted, Placement, BATCH};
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
        let mut seqs = batch.iter_mut().map(|(placement, seq)| DraftSeq { placement, seq, depth }).collect::<Vec<_>>();
        let mut timing = DraftTiming::default();
        let tokens = self.backend.draft(&mut seqs, &mut timing, selector)?;
        ensure!(timing.steps == 1 && tokens.len() == batch.len() && tokens.iter().all(|t| t.len() == depth)
            && batch.iter().all(|(_, state)| state.confidence.len() == depth), "expected one complete, scored DFlash2 batch");
        let confidence = batch.iter().flat_map(|(_, state)| state.confidence.iter().map(|v| v.to_bits())).collect();
        let outputs = self.backend.drafter()?.common.gqa_graph_outputs(batch.len())?;
        let rows = outputs.into_iter().map(|(name, view)| Ok((name, copies.read(&[view])?))).collect::<Result<_>>()?;
        Ok(Output { tokens, confidence, rows })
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

pub(super) fn check(mounted: &mut Mounted<'_, '_>, cases: &Cases, select: SelectPlacement, report: &mut Report) -> Result<()> {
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
    backend.configure_draft_scores(true, true);
    let mut members = Vec::new();
    let mut rings = Vec::new();
    for (i, at) in LENGTHS.into_iter().enumerate() {
        let width = i + 1;
        let name = format!("DFlash2 home {home} C{width} at {at}, restored ring, graph replay, candidates, logits, scores and confidence");
        let result = (|| -> Result<()> {
            let tokens = &cases.prompts[i];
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
            let before = mounted.draft_counts()?;
            let eager = backend.eagerly(|| mounted.draft_step(&copies, &mut selector, &mut members))?;
            ensure!(mounted.draft_counts()? == before, "eager draft used the graph bank");
            eager.compare(&mounted.draft_step(&copies, &mut selector, &mut members)?)?;
            mounted.restore_ring(&copies, &mut members[i], width, &rings[i])?;
            // Reusing the last step's hidden rows could otherwise pass without executing the body.
            let outputs = backend.drafter()?.common.gqa_graph_outputs(width)?.map(|(_, view)| view);
            // SAFETY: these are disjoint scratch outputs on the same fenced stream, live until teardown.
            unsafe { copies.zero(&outputs)? };
            let [hits, records, fallbacks] = mounted.draft_counts()?;
            let replay = mounted.draft_step(&copies, &mut selector, &mut members)?;
            ensure!(mounted.draft_counts()? == [hits + 1, records, fallbacks], "restored draft did not replay");
            for ((placement, _), wrote) in members.iter().zip(&rings) {
                ensure!(mounted.ring(&copies, placement)? == *wrote, "replay changed ring slot {}", placement.slot);
            }
            eager.compare(&replay)
        })();
        report.push(&name, true, result.as_ref().err().map(|err| format!("{err:#}")).into_iter().collect());
        result.context(name)?;
    }
    Ok(())
}
