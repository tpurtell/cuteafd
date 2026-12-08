//! Packed prefill on the resident pair's admitted ordinary slots.
use super::{PairExecutor, PairSubmission, PrefillSubmission, UnitInput, member_logits};
use crate::families::ernie55_flash::cache::Placement;
use crate::shared::{
    prefill_pipeline::{FfnRoute, PrefillHooks, Unit, run_prefill_units},
    token_io::DeviceLogits,
};
use anyhow::{Context, Result, ensure};
use cuteafd_engine::prefix::RefPagePool;

impl PairExecutor<'_, '_> {
    /// Queue member reads on each supplied view's producing stream. A
    /// recoverable consumer failure must not abort the producer or its peers.
    pub unsafe fn prefill_members(
        &mut self,
        placements: &mut [&mut Placement],
        sources: &[&[u32]],
        logit_rows: &[usize],
        units: &[Unit],
        pool: &RefPagePool,
        consume: &mut dyn FnMut(usize, DeviceLogits) -> crate::shared::prefill_packing::MemberOutcome,
    ) -> Result<Vec<Result<()>>> {
        let mut outcomes = MemberResults::new(placements.len());
        unsafe { self.prefill_resident(placements, sources, logit_rows, units, pool, &mut |heads| {
            for &(member, head) in heads {
                if head.rows != 0 { outcomes.consume(member, || consume(member, head)); }
            }
            Ok(())
        })?; }
        let mut results = outcomes.finish()?;
        // #492 WIP tripwire: publish drained both rank streams.
        let trips = self.trip_take()?;
        if !trips.is_empty() {
            let report = trips.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ");
            let members = placements.iter().zip(sources).map(|(p, s)| format!("slot {} len {} chunk {}", p.slot, p.len, s.len()))
                .collect::<Vec<_>>().join(", ");
            tracing::error!(target: "cuteafd::nan_trip", trips = %report, members = %members, units = units.len(),
                "ERNIE NaN tripwire: first non-finite residual in this prefill submission");
            for result in &mut results { *result = Err(anyhow::anyhow!("ERNIE NaN tripwire: {report}")); }
        }
        Ok(results)
    }

    pub unsafe fn prefill_direct(
        &mut self, placement: &mut Placement, tokens: &[u32], rows: usize,
        units: &[Unit], pool: &RefPagePool,
    ) -> Result<Option<DeviceLogits>> {
        ensure!(rows <= 1, "ERNIE direct prefill retains at most one head row");
        let mut result = None;
        let outcomes = unsafe { self.prefill_members(&mut [placement], &[tokens], &[rows],
            units, pool, &mut |_, head| { result = Some(head); Ok(Ok(())) })? };
        for outcome in outcomes { outcome?; }
        Ok(result)
    }

    /// # Safety
    /// Visible pages have been initialized and COWed, and all live cache state
    /// matches the submitted frontiers. The callback completes all users of
    /// the borrowed logits before returning. Retire placements on failure.
    pub unsafe fn prefill_resident(
        &mut self,
        placements: &mut [&mut Placement],
        sources: &[&[u32]],
        logit_rows: &[usize],
        units: &[Unit],
        pool: &RefPagePool,
        consume: &mut dyn FnMut(&[(usize, DeviceLogits)]) -> Result<()>,
    ) -> Result<()> {
        self.require_live()?;
        ensure!(self.pending.is_none() && self.speculative.is_none(), "ERNIE prefill during pending verify");
        self.trip_init()?;
        // The admitted ordinary slots, with or without the drafter: its taps are slot-owned.
        let waves = self.ranks[0].ordinary.len();
        let mut submission = PrefillSubmission::new(
            placements,
            sources,
            logit_rows,
            units,
            waves,
            self.ranks[0].batch_limits(),
            pool,
        )?;
        let mut guard = PairSubmission {
            owner: self,
            complete: false,
        };
        {
            let mut hooks = PairPrefill {
                pair: guard.owner,
                submission: &mut submission,
                consume,
                slots: (0..waves).map(|_| None).collect(),
            };
            run_prefill_units(&mut hooks, units, waves)?;
        }
        // The one required completion point of a submission: both rank
        // streams and every ordered draft commit, before any frontier moves.
        submission.publish(placements, || {
            for rank in &guard.owner.ranks { rank.drain_settled()?; }
            guard.owner.require_live()
        })?;
        guard.complete = true;
        Ok(())
    }
}

pub(super) struct MemberResults {
    members: Vec<Result<()>>,
    outer: Option<anyhow::Error>,
}

impl MemberResults {
    pub(super) fn new(count: usize) -> Self {
        Self { members: (0..count).map(|_| Ok(())).collect(), outer: None }
    }

    pub(super) fn consume(&mut self, member: usize,
        callback: impl FnOnce() -> crate::shared::prefill_packing::MemberOutcome) {
        if self.outer.is_none() && self.members[member].is_ok() {
            match callback() {
                Ok(outcome) => self.members[member] = outcome,
                Err(error) => self.outer = Some(error),
            }
        }
    }

    pub(super) fn finish(self) -> Result<Vec<Result<()>>> {
        match self.outer {
            Some(error) => Err(error),
            None => Ok(self.members),
        }
    }
}

#[test]
fn packed_callbacks_preserve_member_failure_and_stop_after_outer_failure() -> Result<()> {
    let mut members = MemberResults::new(2);
    members.consume(0, || Ok(Err(anyhow::anyhow!("client left"))));
    members.consume(0, || panic!("failed member called twice"));
    members.consume(1, || Ok(Ok(())));
    let results = members.finish()?;
    assert_eq!(results[0].as_ref().unwrap_err().to_string(), "client left");
    assert!(results[1].is_ok());

    let mut members = MemberResults::new(2);
    members.consume(0, || anyhow::bail!("selection failed"));
    members.consume(1, || panic!("consumer called after outer failure"));
    assert_eq!(members.finish().unwrap_err().to_string(), "selection failed");
    Ok(())
}

struct PairPrefill<'r, 'w, 'a, 'p> {
    pair: &'r mut PairExecutor<'w, 'a>,
    submission: &'r mut PrefillSubmission<'p>,
    consume: &'r mut dyn FnMut(&[(usize, DeviceLogits)]) -> Result<()>,
    slots: Vec<Option<ActiveInput>>,
}

struct ActiveInput {
    index: usize,
    input: UnitInput,
    ended: bool,
}

fn active_input<'a>(slots: &'a [Option<ActiveInput>], unit: &Unit) -> Result<&'a UnitInput> {
    let active = slots.get(unit.slot).and_then(Option::as_ref)
        .context("ERNIE pair prefill has no active unit")?;
    ensure!(unit.index == active.index && !active.ended, "ERNIE pair prefill slot ownership");
    Ok(&active.input)
}

impl PrefillHooks for PairPrefill<'_, '_, '_, '_> {
    type Ticket = crate::shared::spark_waves::WaveTicket;

    fn route(&self, layer: usize) -> FfnRoute {
        if self.pair.remote_layer(layer) { FfnRoute::Spark } else { FfnRoute::Local }
    }

    fn begin_unit(&mut self, unit: &Unit) -> Result<()> {
        let slot = self.slots.get_mut(unit.slot).context("ERNIE pair prefill slot")?;
        ensure!(slot.is_none(), "ERNIE pair prefill slot in use");
        let input = self.submission.unit_input(unit)?;
        for rank in &self.pair.ranks { rank.draft_begin(unit.slot, input.tokens.len(), false)?; }
        self.pair.begin_resident(unit.slot, &input)?;
        *slot = Some(ActiveInput { index: unit.index, input, ended: false });
        Ok(())
    }

    fn attention(&mut self, layer: usize, unit: &Unit) -> Result<()> {
        let input = active_input(&self.slots, unit)?;
        // SAFETY: prefill_resident retains both ranks and requires initialized
        // cache records. The shared scheduler orders every predecessor.
        unsafe {
            self.pair.attention_resident(unit.slot, input, layer)?;
            self.pair.trip_check(unit.slot, input.tokens.len(), layer, crate::families::ernie55_flash::nan_trip::Stage::PrefillAttention)?;
            if layer == 40 {
                // The section still holds this unit's positions on each rank stream.
                for rank in &self.pair.ranks { rank.tap_positions(unit.slot, 0, input.tokens.len())?; }
            }
        }
        Ok(())
    }

    fn local_ffn(&mut self, layer: usize, unit: &Unit) -> Result<()> {
        let rows = active_input(&self.slots, unit)?.tokens.len();
        // SAFETY: both resident halves and the pair are exclusively borrowed.
        unsafe {
            self.pair.ffn_resident(unit.slot, rows, layer, super::super::StepPhase::Prefill)?;
            self.pair.trip_check(unit.slot, rows, layer, crate::families::ernie55_flash::nan_trip::Stage::PrefillFfn)?;
            if self.pair.ranks[0].draft.is_some() && (40..=42).contains(&layer) {
                for rank in &self.pair.ranks { rank.tap_residual(unit.slot, layer, rank.slot(unit.slot)?.buffer("residual")?, 0, rows)?; }
            }
        }
        Ok(())
    }

    fn send_experts(&mut self, layer: usize, unit: &Unit) -> Result<Self::Ticket> {
        let input = active_input(&self.slots, unit)?;
        // SAFETY: the shared schedule retains the paired ordinary slots
        // and every consumer until land, or pair terminal cleanup.
        unsafe { self.pair.send_remote(unit.slot, input, layer, cuteafd_transport::ExpertV2SourceKind::Prefill) }
    }

    fn land_experts(&mut self, layer: usize, unit: &Unit, ticket: Self::Ticket) -> Result<()> {
        let rows = active_input(&self.slots, unit)?.tokens.len();
        unsafe {
            self.pair.land_remote(unit.slot, layer, rows, ticket, super::super::StepPhase::Prefill)?;
            self.pair.trip_check(unit.slot, rows, layer, crate::families::ernie55_flash::nan_trip::Stage::PrefillFfn)?;
            if self.pair.ranks[0].draft.is_some() && (40..=42).contains(&layer) {
                for rank in &self.pair.ranks { rank.tap_residual(unit.slot, layer, rank.slot(unit.slot)?.buffer("residual")?, 0, rows)?; }
            }
        }
        Ok(())
    }

    fn end_unit(&mut self, unit: &Unit) -> Result<()> {
        let active = self.slots.get_mut(unit.slot).and_then(Option::as_mut)
            .context("ERNIE pair prefill ended a free slot")?;
        ensure!(active.index == unit.index && !active.ended, "ERNIE pair prefill end order");
        active.ended = true;
        Ok(())
    }

    fn commit_unit(&mut self, unit: &Unit) -> Result<()> {
        let slot = self.slots.get_mut(unit.slot).context("ERNIE pair prefill slot")?;
        let active = slot.as_ref().context("ERNIE pair prefill committed a free slot")?;
        ensure!(active.index == unit.index && active.ended, "ERNIE pair prefill commit order");
        // End and Commit can be separated by other units. Retain this slot's
        // residual until its commit, then finish and consume the shared head
        // before another unit can replace its logits. In unit order the draft
        // rings are queued first on each rank stream; nothing here drains.
        self.pair.commit_full_draft(unit.slot, &active.input.batch)?;
        let logits = self.pair.finish_resident(unit.slot, &active.input)?;
        (self.consume)(&member_logits(&active.input.heads, logits))?;
        self.submission.complete_unit(unit)?;
        *slot = None;
        Ok(())
    }
}
