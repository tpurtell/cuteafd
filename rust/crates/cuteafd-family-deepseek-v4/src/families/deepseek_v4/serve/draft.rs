//! dSpark continuation and proposal generation for the shared scheduler.
use super::draft_rooms;
use super::super::engine::{DraftRequest, Engine};
use super::super::pool::Placement;
use crate::shared::qwen::scheduler::{DraftSeq, DraftState, DraftTiming, Drafts, Verified};
use anyhow::{ensure, Context, Result};
use std::cell::Cell;
use std::time::Instant;

/// Main steps write the dSpark rings, and full prefix hits restore them.
/// In either case the scheduler closes the prompt with its first sampled token.
#[derive(Default)]
pub(super) struct Anchor(Option<u32>);

impl DraftState for Anchor {
    fn pending_rows(&self) -> usize { usize::from(self.0.is_some()) }

    fn close(&mut self, token: u32) { self.0 = Some(token); }
}

/// The scheduler already rewound each placement to its accepted length.
/// The correction or bonus token is the input at that position.
pub(super) fn accept<H>(verified: &mut [Verified<'_, Placement, Anchor, H>]) {
    for member in verified {
        member.seq.0 = member.neural_kept().map(|(_, token)| token);
    }
}

pub(super) fn mode(engine: &Engine<'_>) -> Drafts {
    let depth = engine.draft_block();
    if depth > 0 && !engine.skip_routed { Drafts::Neural { depth } } else { Drafts::None }
}

/// Rotate workspace grants across calls, independent of periodic timing resets.
#[derive(Default)]
pub(super) struct Drafter {
    round: Cell<usize>,
}

impl Drafter {
    pub(super) fn propose(&self, engine: &Engine<'_>, sequences: &[DraftSeq<'_, Placement, Anchor>],
        timing: &mut DraftTiming) -> Result<Vec<Vec<u32>>> {
        let round = self.round.get();
        self.round.set(round.wrapping_add(1));
        if let Some(empty) = inactive_proposals(sequences) { return Ok(empty); }
        let mut drafts = vec![Vec::new(); sequences.len()];

        let depths = sequences.iter().map(|s| s.depth).collect();
        let starts: Vec<_> = sequences.iter().map(|s| s.placement.len).collect();
        let (block, rooms) = draft_rooms(depths, &starts, engine.draft_block(),
            engine.max_context, engine.verify_rows, round);
        let mut requests = Vec::new();
        let mut inputs = Vec::new();
        for (member, &room) in sequences.iter().zip(&rooms) {
            if room == 0 { continue; }
            let token = member.seq.0.context("dSpark grant without a live anchor")?;
            requests.push(DraftRequest { placement: member.placement, token });
            inputs.push(token);
            inputs.extend(std::iter::repeat_n(engine.cfg.dspark_noise_token_id as u32, block - 1));
        }
        if requests.is_empty() { return Ok(drafts); }

        let started = Instant::now();
        let proposed = engine.draft_width(&requests, &inputs, block)?;
        timing.seconds += started.elapsed().as_secs_f64();
        timing.steps += 1;
        ensure!(proposed.len() == requests.len(), "dSpark proposal count differs from participating requests");
        let participants = drafts.iter_mut().zip(rooms).filter(|(_, room)| *room > 0);
        for ((dest, room), mut proposal) in participants.zip(proposed) {
            ensure!(proposal.len() == block, "dSpark proposal width differs from installed block");
            proposal.truncate(room);
            *dest = proposal;
        }
        Ok(drafts)
    }
}

// At C17 and above even an all-anchor batch can cross the shared scheduler's
// pending-row threshold. There is no draft pass to time in that case.
fn inactive_proposals(sequences: &[DraftSeq<'_, Placement, Anchor>]) -> Option<Vec<Vec<u32>>> {
    sequences.iter().all(|s| s.depth == 0).then(|| vec![Vec::new(); sequences.len()])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_hit_can_draft_and_rejection_keeps_the_correction_without_advancing_again() {
        let mut placement = Placement::new(0, vec![0]);
        placement.len = 128;
        let mut seq = Anchor::default();
        seq.restored(128);
        seq.close(11);
        assert_eq!(seq.pending_rows(), 1);
        assert_eq!(seq.0, Some(11));
        placement.len = 129;
        accept(&mut [Verified {
            placement: &mut placement, seq: &mut seq, start: 128, history: (),
            rows: &[11, 12, 13], first_row: 0, kept: Some((1, 14)), finished: false, neural: true,
        }]);
        assert_eq!(placement.len, 129);
        assert_eq!(seq.0, Some(14));
    }

    #[test]
    fn all_zero_grants_preserve_one_empty_proposal_per_member() {
        for count in [17, 64] {
            let placements: Vec<_> = (0..count).map(|slot| Placement::new(slot, vec![])).collect();
            let mut anchors: Vec<_> = (0..count).map(|_| Anchor(Some(11))).collect();
            let mut members: Vec<_> = placements.iter().zip(&mut anchors)
                .map(|(placement, seq)| DraftSeq { placement, seq, depth: 0 }).collect();
            assert_eq!(inactive_proposals(&members).unwrap(), vec![Vec::<u32>::new(); count]);
            members[1].depth = 1;
            assert!(inactive_proposals(&members).is_none());
        }
    }
}
