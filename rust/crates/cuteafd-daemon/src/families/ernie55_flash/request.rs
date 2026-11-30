//! Ordinary request inputs and causal frontier ownership for the model's
//! shared-scheduler adapters. The shared scheduler still owns admission, page
//! COW, request retirement, token selection and the prefill unit order.
use super::cache::{HcaBatch, Placement};
use crate::shared::{prefill_pipeline::Unit, qwen::scheduler::Verified};
use anyhow::{Context, Result, ensure};
use cuteafd_engine::prefix::RefPagePool;
use cuteafd_loader::families::ernie55_flash::kv::HCA_SOURCE_PAGE;
use std::{collections::BTreeSet, ops::Range};

#[derive(Clone, Copy)]
pub(crate) struct BatchLimits {
    pub rows: usize,
    pub context: usize,
    pub slots: usize,
    pub vocab: usize,
    pub layers: usize,
}

impl BatchLimits {
    fn check(&self, placements: &[Placement], tokens: &[&[u32]], pool: &RefPagePool) -> Result<()> {
        ensure!(
            self.rows > 0
                && self.context > 0
                && self.slots > 0
                && self.layers > 0
                && pool.page_rows() == HCA_SOURCE_PAGE
                && !pool.is_parity(),
            "ERNIE request geometry"
        );
        ensure!(
            !placements.is_empty() && placements.len() == tokens.len(),
            "ERNIE request member count"
        );
        let mut slots = BTreeSet::new();
        for (p, tokens) in placements.iter().zip(tokens) {
            ensure!(
                p.slot < self.slots && slots.insert(p.slot) && p.len == p.state_len && !p.pending,
                "ERNIE requires distinct committed request state slots"
            );
            ensure!(
                !tokens.is_empty() && tokens.iter().all(|&token| (token as usize) < self.vocab),
                "ERNIE request token extent"
            );
            let end = p
                .len
                .checked_add(tokens.len())
                .context("ERNIE request extent")?;
            ensure!(
                end <= self.context && end.div_ceil(HCA_SOURCE_PAGE) <= p.units.len(),
                "ERNIE request exceeds admitted context/pages"
            );
        }
        Ok(())
    }

    fn table_stride(self) -> usize {
        self.context.div_ceil(HCA_SOURCE_PAGE)
    }
}

/// Requested logits from a contiguous range of this unit's residual rows.
/// Packed callbacks consume each member before reusing the head workspace.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct HeadRows {
    pub sequence: usize,
    pub rows: Range<usize>,
}

pub(crate) struct UnitInput {
    pub tokens: Vec<u32>,
    pub batch: HcaBatch,
    pub heads: Vec<HeadRows>,
}

/// One immutable request snapshot for the time that writes are staged. A
/// successful submission advances BOTH frontiers; `len` alone is not proof
/// that the pending compressor planes and rings have reached that position.
#[derive(Clone)]
struct Frontier {
    initial: Placement,
    end: usize,
}

impl Frontier {
    fn check(&self, p: &Placement, expected_len: usize) -> Result<()> {
        ensure!(
            p.slot == self.initial.slot
                && p.units == self.initial.units
                && p.state_len == self.initial.state_len
                && p.len == expected_len
                && p.pending,
            "ERNIE placement changed during target submission"
        );
        Ok(())
    }
}

#[derive(Clone)]
struct MemberSpan {
    sequence: usize,
    rows: Range<usize>,
    tokens: Range<usize>,
}

/// Host metadata retained by the eventual complete `PrefillHooks` owner.
/// `begin_unit` takes its input from this immutable plan; `commit_unit`
/// acknowledges scheduled completion, and the submission owner publishes
/// only after the entire stage chain and stream drain succeed. On error the
/// caller must drain and retire all placements in the submission (not retry
/// with the old logical frontier against partly appended pending state).
pub(crate) struct PrefillSubmission<'p> {
    placements: Vec<Placement>,
    frontiers: Vec<Frontier>,
    initial: Vec<usize>,
    sources: Vec<&'p [u32]>,
    units: Vec<Unit>,
    members: Vec<Vec<MemberSpan>>,
    heads: Vec<Vec<Range<usize>>>,
    pool: &'p RefPagePool,
    limits: BatchLimits,
    completed: usize,
}

impl<'p> PrefillSubmission<'p> {
    /// Singleton `Unit.rows` are relative to its submitted token span;
    /// packed `UnitSegment.tokens` are absolute positions (shared HCA ABI).
    /// `logit_rows` requests the terminal rows of each source slice. The
    /// actual head is never manufactured here: it is a model stage output.
    pub fn new(
        placements: &mut [&mut Placement],
        sources: &[&'p [u32]],
        logit_rows: &[usize],
        units: &[Unit],
        waves: usize,
        limits: BatchLimits,
        pool: &'p RefPagePool,
    ) -> Result<Self> {
        let snapshots = placements.iter().map(|p| (**p).clone()).collect::<Vec<_>>();
        limits.check(&snapshots, sources, pool)?;
        ensure!(
            waves > 0
                && !units.is_empty()
                && logit_rows.len() == sources.len()
                && logit_rows
                    .iter()
                    .zip(sources)
                    .all(|(&n, tokens)| n <= tokens.len()),
            "ERNIE prefill head/unit geometry"
        );
        let frontiers = snapshots
            .iter()
            .zip(sources)
            .map(|(p, tokens)| Frontier {
                initial: p.clone(),
                end: p.len + tokens.len(),
            })
            .collect::<Vec<_>>();
        let initial = snapshots.iter().map(|p| p.len).collect::<Vec<_>>();
        let mut planned = initial.clone();
        let mut members = Vec::new();
        let mut heads = Vec::new();
        for (index, unit) in units.iter().enumerate() {
            ensure!(
                unit.index == index
                    && unit.slot < waves
                    && !unit.rows.is_empty()
                    && unit.rows.len() <= limits.rows
                    && unit.layers == (0..limits.layers),
                "ERNIE ordinary prefill unit geometry"
            );
            let spans = if unit.segments.is_empty() {
                let base = *initial
                    .get(unit.sequence)
                    .context("ERNIE singleton sequence")?;
                vec![MemberSpan {
                    sequence: unit.sequence,
                    rows: 0..unit.rows.len(),
                    tokens: base
                        .checked_add(unit.rows.start)
                        .context("ERNIE singleton origin")?
                        ..base
                            .checked_add(unit.rows.end)
                            .context("ERNIE singleton extent")?,
                }]
            } else {
                unit.segments
                    .iter()
                    .map(|s| MemberSpan {
                        sequence: s.sequence,
                        rows: s.rows.clone(),
                        tokens: s.tokens.clone(),
                    })
                    .collect()
            };
            let mut seen = BTreeSet::new();
            let mut offset = 0;
            let mut unit_heads = Vec::new();
            for (member_index, span) in spans.iter().enumerate() {
                let frontier = frontiers
                    .get(span.sequence)
                    .context("ERNIE prefill sequence")?;
                ensure!(
                    seen.insert(span.sequence)
                        && !span.rows.is_empty()
                        && span.rows.start == offset
                        && span.rows.len() == span.tokens.len()
                        && planned[span.sequence] == span.tokens.start
                        && span.tokens.end <= frontier.end,
                    "ERNIE unit members do not cover ordinary causal spans"
                );
                offset = span.rows.end;
                planned[span.sequence] = span.tokens.end;
                let first_head = (frontier.end - logit_rows[span.sequence]).max(span.tokens.start);
                let first = first_head.min(span.tokens.end);
                let head = span.rows.start + first - span.tokens.start..span.rows.end;
                if !unit.segments.is_empty() {
                    ensure!(
                        unit.segments[member_index].head == !head.is_empty(),
                        "ERNIE packed head intent differs"
                    );
                }
                unit_heads.push(head);
            }
            ensure!(offset == unit.rows.len(), "ERNIE prefill unit rows differ");
            members.push(spans);
            heads.push(unit_heads);
        }
        ensure!(
            planned.iter().zip(&frontiers).all(|(&end, f)| end == f.end),
            "ERNIE prefill submission misses source rows"
        );
        for p in placements {
            p.pending = true;
        }
        Ok(Self {
            placements: snapshots,
            frontiers,
            initial,
            sources: sources.to_vec(),
            units: units.to_vec(),
            members,
            heads,
            pool,
            limits,
            completed: 0,
        })
    }

    pub fn unit_input(&self, unit: &Unit) -> Result<UnitInput> {
        ensure!(
            self.units.get(unit.index) == Some(unit),
            "ERNIE prefill unit differs from submission plan"
        );
        let mut tokens = Vec::with_capacity(unit.rows.len());
        let mut heads = Vec::new();
        for (span, head) in self.members[unit.index].iter().zip(&self.heads[unit.index]) {
            let base = self.initial[span.sequence];
            tokens.extend_from_slice(
                &self.sources[span.sequence][span.tokens.start - base..span.tokens.end - base],
            );
            if !head.is_empty() {
                heads.push(HeadRows {
                    sequence: span.sequence,
                    rows: head.clone(),
                });
            }
        }
        let batch = HcaBatch::for_unit(
            unit,
            &self.placements,
            &self.initial,
            self.limits.slots,
            self.limits.table_stride(),
            self.pool,
        )?;
        Ok(UnitInput {
            tokens,
            batch,
            heads,
        })
    }

    pub fn complete_unit(&mut self, unit: &Unit) -> Result<()> {
        ensure!(
            unit.index == self.completed && self.units.get(unit.index) == Some(unit),
            "ERNIE prefill commit order differs from submission plan"
        );
        self.completed += 1;
        Ok(())
    }

    pub fn publish(
        self,
        placements: &mut [&mut Placement],
        drain: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        ensure!(
            self.completed == self.units.len() && placements.len() == self.frontiers.len(),
            "ERNIE prefill publication requires all completed units"
        );
        for (f, p) in self.frontiers.iter().zip(placements.iter()) {
            f.check(p, f.initial.len)?;
        }
        drain()?;
        for (f, p) in self.frontiers.iter().zip(placements.iter_mut()) {
            p.len = f.end;
            p.state_len = f.end;
            p.pending = false;
        }
        Ok(())
    }
}

/// Ordinary append metadata for either one-row-per-request decode or
/// teacher-forced scoring. Speculative rollback needs an additional saved
/// pending-state owner; it is deliberately not represented by this type.
pub(crate) struct DecodeAppend {
    pub input: UnitInput,
    verify: bool,
    frontiers: Vec<Frontier>,
    tokens: Vec<Vec<u32>>,
}

impl DecodeAppend {
    pub fn new_verify(
        sequences: &mut [(&mut Placement, &[u32])],
        limits: BatchLimits,
        pool: &RefPagePool,
    ) -> Result<Self> {
        ensure!(
            sequences.iter().all(|(_, t)| t.len() == 1),
            "ERNIE speculative pending-state rollback is not bound"
        );
        Self::new(sequences, limits, pool, true)
    }
    pub fn new_score(
        sequences: &mut [(&mut Placement, &[u32])],
        limits: BatchLimits,
        pool: &RefPagePool,
    ) -> Result<Self> {
        Self::new(sequences, limits, pool, false)
    }
    fn new(
        sequences: &mut [(&mut Placement, &[u32])],
        limits: BatchLimits,
        pool: &RefPagePool,
        verify: bool,
    ) -> Result<Self> {
        let placements = sequences
            .iter()
            .map(|(p, _)| (**p).clone())
            .collect::<Vec<_>>();
        let sources = sequences
            .iter()
            .map(|(_, tokens)| *tokens)
            .collect::<Vec<_>>();
        limits.check(&placements, &sources, pool)?;
        let rows = sources.iter().map(|s| s.len()).sum::<usize>();
        ensure!(rows <= limits.rows, "ERNIE decode row capacity");
        let batch = HcaBatch::for_decode(sequences, pool, limits.slots, limits.table_stride())?;
        let mut offset = 0;
        let heads = sources
            .iter()
            .enumerate()
            .map(|(sequence, s)| {
                let start = offset;
                offset += s.len();
                HeadRows {
                    sequence,
                    rows: start..offset,
                }
            })
            .collect();
        let input = UnitInput {
            tokens: sources.iter().flat_map(|s| s.iter().copied()).collect(),
            batch,
            heads,
        };
        let frontiers = placements
            .into_iter()
            .zip(&sources)
            .map(|(initial, s)| Frontier {
                end: initial.len + s.len(),
                initial,
            })
            .collect();
        let tokens = sources.iter().map(|s| s.to_vec()).collect();
        for (p, _) in sequences {
            p.pending = true;
        }
        Ok(Self {
            input,
            verify,
            frontiers,
            tokens,
        })
    }

    /// Teacher-forced scoring commits the entire submitted span.
    pub fn publish_score(
        self,
        sequences: &mut [(&mut Placement, &[u32])],
        drain: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        ensure!(
            !self.verify && sequences.len() == self.frontiers.len(),
            "ERNIE score publication inventory"
        );
        for ((f, sent), (p, tokens)) in self
            .frontiers
            .iter()
            .zip(&self.tokens)
            .zip(sequences.iter())
        {
            f.check(p, f.initial.len)?;
            ensure!(
                sent.as_slice() == *tokens,
                "ERNIE score publication tokens differ"
            );
        }
        drain()?;
        for (f, (p, _)) in self.frontiers.iter().zip(sequences.iter_mut()) {
            p.len = f.end;
            p.state_len = f.end;
            p.pending = false;
        }
        Ok(())
    }

    /// Check ordinary verify before dispatch. No speculative substitute: the
    /// final state cannot represent a shortened proposal without rollback.
    pub fn require_ordinary_verify(&self) -> Result<()> {
        ensure!(
            self.verify && self.tokens.iter().all(|t| t.len() == 1),
            "ERNIE speculative pending-state rollback is not bound"
        );
        Ok(())
    }

    /// Retain this unique receipt in the live model owner between verify and
    /// `Backend::accept`. The forward chain has completed, but the scheduler
    /// must still select/accept its row before the model frontier advances.
    pub fn finish_verify(
        self,
        drain: impl FnOnce() -> Result<()>,
    ) -> Result<PendingOrdinaryDecode> {
        self.require_ordinary_verify()?;
        drain()?;
        Ok(PendingOrdinaryDecode {
            frontiers: self.frontiers,
            tokens: self.tokens,
        })
    }
}

/// Must be consumed by ordinary accept or dropped with retirement of the
/// corresponding requests. An unaccepted step cannot capture a prefix mark.
pub(crate) struct PendingOrdinaryDecode {
    frontiers: Vec<Frontier>,
    tokens: Vec<Vec<u32>>,
}

impl PendingOrdinaryDecode {
    pub fn accept<D, H>(self, verified: &mut [Verified<'_, Placement, D, H>]) -> Result<()> {
        ensure!(
            verified.len() == self.frontiers.len(),
            "ERNIE ordinary accept inventory"
        );
        for (index, ((f, sent), v)) in self
            .frontiers
            .iter()
            .zip(&self.tokens)
            .zip(verified.iter())
            .enumerate()
        {
            ensure!(
                v.start == f.initial.len && v.first_row == index && v.rows == sent.as_slice(),
                "ERNIE ordinary accept receipt differs"
            );
            match v.kept {
                Some((1, _)) => f.check(v.placement, f.end)?,
                None => {
                    ensure!(v.finished, "ERNIE cannot abandon a live ordinary append");
                    ensure!(
                        v.placement.len == f.initial.len || v.placement.len == f.end,
                        "ERNIE retired ordinary frontier differs"
                    );
                    f.check(v.placement, v.placement.len)?;
                }
                Some(_) => anyhow::bail!("ERNIE ordinary accept must retain the one submitted row"),
            }
        }
        for (f, v) in self.frontiers.iter().zip(verified.iter_mut()) {
            if v.kept.is_some() {
                v.placement.state_len = f.end;
                v.placement.pending = false;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::prefill_pipeline::UnitSegment;

    fn limits() -> BatchLimits {
        BatchLimits {
            rows: 64,
            context: 512,
            slots: 4,
            vocab: 201216,
            layers: 43,
        }
    }

    #[test]
    fn packed_prefill_resumes_pending_frontiers_and_selects_member_heads() -> Result<()> {
        let mut pool = RefPagePool::new(8, HCA_SOURCE_PAGE);
        let mut placements = [
            Placement {
                units: pool.alloc(2)?,
                slot: 1,
                len: 127,
                state_len: 127,
                pending: false,
            },
            Placement {
                units: pool.alloc(1)?,
                slot: 3,
                len: 10,
                state_len: 10,
                pending: false,
            },
        ];
        let tokens = [&[11u32, 12, 13][..], &[21u32, 22][..]];
        let units = [
            Unit {
                index: 0,
                sequence: 0,
                segments: vec![
                    UnitSegment {
                        sequence: 0,
                        rows: 0..2,
                        tokens: 127..129,
                        prompt_end: false,
                        snapshot: false,
                        head: false,
                    },
                    UnitSegment {
                        sequence: 1,
                        rows: 2..4,
                        tokens: 10..12,
                        prompt_end: true,
                        snapshot: true,
                        head: true,
                    },
                ],
                rows: 0..4,
                layers: 0..43,
                slot: 0,
                barrier: false,
            },
            Unit {
                index: 1,
                sequence: 0,
                segments: vec![],
                rows: 2..3,
                layers: 0..43,
                slot: 1,
                barrier: false,
            },
        ];
        let [a, b] = &mut placements;
        let mut submission =
            PrefillSubmission::new(&mut [a, b], &tokens, &[1, 1], &units, 2, limits(), &pool)?;
        assert!(placements.iter().all(|p| p.pending));
        let first = submission.unit_input(&units[0])?;
        assert_eq!(first.tokens, [11, 12, 21, 22]);
        assert_eq!(first.batch.positions, [127, 128, 10, 11]);
        assert_eq!(
            first.heads,
            [HeadRows {
                sequence: 1,
                rows: 3..4
            }]
        );
        assert_eq!(first.batch.compressor[0][1], 1);
        assert_eq!(first.batch.compressor[2][1], 3);
        submission.complete_unit(&units[0])?;
        let second = submission.unit_input(&units[1])?;
        assert_eq!(second.tokens, [13]);
        assert_eq!(second.batch.positions, [129]);
        assert_eq!(
            second.heads,
            [HeadRows {
                sequence: 0,
                rows: 0..1
            }]
        );
        submission.complete_unit(&units[1])?;
        assert_eq!((placements[0].len, placements[0].state_len), (127, 127));
        assert_eq!((placements[1].len, placements[1].state_len), (10, 10));
        let [a, b] = &mut placements;
        let mut drained = false;
        submission.publish(&mut [a, b], || {
            drained = true;
            Ok(())
        })?;
        assert!(drained);
        assert!(placements.iter().all(|p| !p.pending));
        assert_eq!((placements[0].len, placements[0].state_len), (130, 130));
        assert_eq!((placements[1].len, placements[1].state_len), (12, 12));
        Ok(())
    }

    #[test]
    fn ordinary_accept_publishes_state_after_scheduler_selects_a_row() -> Result<()> {
        let mut pool = RefPagePool::new(8, HCA_SOURCE_PAGE);
        let mut a = Placement {
            units: pool.alloc(2)?,
            slot: 0,
            len: 255,
            state_len: 255,
            pending: false,
        };
        let mut b = Placement {
            units: pool.alloc(1)?,
            slot: 1,
            len: 127,
            state_len: 127,
            pending: false,
        };
        let append =
            DecodeAppend::new_verify(&mut [(&mut a, &[31]), (&mut b, &[32])], limits(), &pool)?;
        assert_eq!(append.input.tokens, [31, 32]);
        assert_eq!(append.input.batch.positions, [255, 127]);
        assert_eq!(
            append.input.heads,
            [
                HeadRows {
                    sequence: 0,
                    rows: 0..1
                },
                HeadRows {
                    sequence: 1,
                    rows: 1..2
                }
            ]
        );
        assert!(a.pending && b.pending);
        append.require_ordinary_verify()?;
        let pending = append.finish_verify(|| Ok(()))?;
        assert_eq!(
            (a.len, a.state_len, b.len, b.state_len),
            (255, 255, 127, 127)
        );
        a.len += 1;
        b.len += 1;
        let (mut da, mut db) = ((), ());
        pending.accept(&mut [
            Verified {
                placement: &mut a,
                seq: &mut da,
                start: 255,
                history: (),
                rows: &[31],
                first_row: 0,
                kept: Some((1, 41)),
                finished: false,
                neural: false,
            },
            Verified {
                placement: &mut b,
                seq: &mut db,
                start: 127,
                history: (),
                rows: &[32],
                first_row: 1,
                kept: Some((1, 42)),
                finished: true,
                neural: false,
            },
        ])?;
        assert_eq!(
            (a.len, a.state_len, b.len, b.state_len),
            (256, 256, 128, 128)
        );
        Ok(())
    }

    #[test]
    fn teacher_forced_append_commits_every_row_after_completion() -> Result<()> {
        let mut pool = RefPagePool::new(8, HCA_SOURCE_PAGE);
        let mut placement = Placement {
            units: pool.alloc(2)?,
            slot: 0,
            len: 254,
            state_len: 254,
            pending: false,
        };
        let tokens = &[31, 32, 33];
        let append = DecodeAppend::new_score(&mut [(&mut placement, tokens)], limits(), &pool)?;
        assert_eq!(append.input.batch.positions, [254, 255, 256]);
        assert_eq!(
            append.input.heads,
            [HeadRows {
                sequence: 0,
                rows: 0..3
            }]
        );
        assert_eq!((placement.len, placement.state_len), (254, 254));
        assert!(placement.pending);
        append.publish_score(&mut [(&mut placement, tokens)], || Ok(()))?;
        assert_eq!((placement.len, placement.state_len), (257, 257));
        assert!(!placement.pending);
        Ok(())
    }
}
