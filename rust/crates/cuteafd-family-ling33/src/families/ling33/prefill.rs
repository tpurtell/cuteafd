//! Prefill: cuts a call into units, and runs them through the shared executor with the parts of the launch list.
use super::{layers::Schedule, tables::Span};
pub use crate::shared::bms_seal::scored_calls;
use crate::shared::bms_seal::units_behind_open_page;
use crate::shared::prefill_pipeline::{retained_logits_units, run_prefill_units, FfnRoute, PrefillHooks, Unit, UnitSegment};
use anyhow::{ensure, Context, Result};
use std::ops::Range;

/// Fewest rows of a unit, as for Ling-3.2.
pub(super) const MIN_ROWS: usize = 256;

/// Queues launches for the units of a call.
pub trait Runner {
    /// A unit in flight with its tables.
    type Frame;
    /// Whether the experts of a layer answer later, so that other units run meanwhile.
    fn route(&self, layer: usize) -> FfnRoute;
    /// Uploads the tables of a unit over `spans` into its slot, which no unit in flight uses. `ends`: where the call ends for
    /// each of them.
    fn begin(&mut self, unit: &Unit, spans: &[Span<'_>], ends: &[usize]) -> Result<Self::Frame>;
    fn run(&mut self, unit: &Unit, frame: &mut Self::Frame, ops: Range<usize>) -> Result<()>;
    /// All launches of the unit are queued. Units end in order.
    fn finish(&mut self, unit: &Unit, frame: Self::Frame) -> Result<()>;
}

/// The sizes a deployment has fixed.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Rows of a unit.
    pub rows: usize,
    /// Units in flight.
    pub waves: usize,
    /// Rows of vocabulary logits that are kept at a time.
    pub logit_rows: usize,
}

/// The units of a call: several of one sequence, or one that holds all of several sequences. Never several units of
/// different sequences: only units of one sequence are certain to go through every layer in order, and a layer's
/// recurrent state and open block are those of the unit before.
///
/// A unit of `n` sequences launches the KDA core and the three index programs `n` times a layer instead of once:
/// `(63 + 9 * 3) * (n - 1)` launches more than a unit of one sequence.
///
/// `bms`: with BMS records, a unit that begins inside a page ends with it at the latest.
pub fn units(spans: &[Span<'_>], limits: &Limits, logit_rows: usize, layers: usize, bms: bool) -> Result<Vec<Unit>> {
    if let [span] = spans {
        let rows = units_behind_open_page(bms, span.start, span.rows, |rows|
            retained_logits_units(rows, limits.rows, limits.waves, MIN_ROWS, logit_rows, limits.logit_rows))?;
        return Ok(rows.into_iter().enumerate().map(|(index, rows)| Unit { index, sequence: 0, segments: Vec::new(), rows, layers: 0..layers,
            slot: index % limits.waves, barrier: false }).collect());
    }
    let rows = spans.iter().map(|span| span.rows).sum::<usize>();
    ensure!(!spans.is_empty() && rows <= limits.rows, "Ling-3.3 packs {} prompts with {rows} rows into a unit of {}", spans.len(), limits.rows);
    let mut first = 0;
    let segments = spans.iter().enumerate().map(|(sequence, span)| {
        let rows = first..first + span.rows;
        first = rows.end;
        UnitSegment { sequence, rows, tokens: span.start..span.start + span.rows, prompt_end: false, snapshot: false, head: true }
    }).collect();
    Ok(vec![Unit { segments, ..Unit::single(0..rows, layers) }])
}

struct Hooks<'r, 'p, R: Runner> {
    runner: &'r mut R,
    schedule: &'r Schedule,
    spans: &'r [Span<'p>],
    /// By flight slot.
    frames: Vec<Option<R::Frame>>,
}

impl<R: Runner> Hooks<'_, '_, R> {
    fn run(&mut self, unit: &Unit, ops: Range<usize>) -> Result<()> {
        let frame = self.frames[unit.slot].as_mut().context("Ling-3.3 prefill unit is not in flight")?;
        self.runner.run(unit, frame, ops)
    }
}

/// The part of `span` that lies in a unit over its rows `rows`.
fn part<'p>(span: &Span<'p>, rows: Range<usize>) -> Span<'p> {
    Span { start: span.start + rows.start, rows: rows.len(), positions: &span.positions[3 * rows.start..3 * rows.end], ..*span }
}

impl<R: Runner> PrefillHooks for Hooks<'_, '_, R> {
    type Ticket = ();

    fn route(&self, layer: usize) -> FfnRoute {
        if self.schedule.layers[layer].routed { self.runner.route(layer) } else { FfnRoute::Local }
    }

    fn begin_unit(&mut self, unit: &Unit) -> Result<()> {
        ensure!(self.frames[unit.slot].is_none(), "Ling-3.3 prefill slot {} is still in flight", unit.slot);
        // A unit of a longer sequence holds a part of its rows, a packed unit all rows of every sequence.
        let rows = |span: &Span<'_>| if unit.segments.is_empty() { unit.rows.clone() } else { 0..span.rows };
        let spans = self.spans.iter().map(|span| part(span, rows(span))).collect::<Vec<_>>();
        let ends = self.spans.iter().map(|span| span.start + span.rows).collect::<Vec<_>>();
        self.frames[unit.slot] = Some(self.runner.begin(unit, &spans, &ends)?);
        self.run(unit, self.schedule.entry.clone())
    }

    /// Everything before the experts: a dense layer ends here.
    fn attention(&mut self, layer: usize, unit: &Unit) -> Result<()> { self.run(unit, self.schedule.layers[layer].front.clone()) }

    fn local_ffn(&mut self, layer: usize, unit: &Unit) -> Result<()> {
        let layer = &self.schedule.layers[layer];
        if layer.routed { self.run(unit, layer.front.end..layer.land.end)?; }
        Ok(())
    }

    /// The request to the Sparks, and the shared expert while they work.
    fn send_experts(&mut self, layer: usize, unit: &Unit) -> Result<()> {
        let layer = &self.schedule.layers[layer];
        self.run(unit, layer.front.end..layer.shared.end)
    }

    fn land_experts(&mut self, layer: usize, unit: &Unit, (): ()) -> Result<()> {
        self.run(unit, self.schedule.layers[layer].land.clone())
    }

    fn end_unit(&mut self, unit: &Unit) -> Result<()> { self.run(unit, self.schedule.exit.clone()) }

    fn commit_unit(&mut self, unit: &Unit) -> Result<()> {
        let frame = self.frames[unit.slot].take().context("Ling-3.3 prefill unit is not in flight")?;
        self.runner.finish(unit, frame)
    }
}

/// Queues all launches for the rows of `spans`, which are final. The last
/// `logit_rows` rows of a single sequence stay in one unit; of several, each gets the logits of its last row.
///
/// After an error the sequences cannot go on: later units may have changed states that their next row reads. Their
/// slots are released once the stream has drained; no other sequence is touched.
pub fn run<R: Runner>(runner: &mut R, schedule: &Schedule, spans: &[Span<'_>], limits: &Limits, logit_rows: usize) -> Result<()> {
    let units = units(spans, limits, logit_rows, schedule.layers.len(), schedule.bms())?;
    for (n, span) in spans.iter().enumerate() {
        ensure!(spans[..n].iter().all(|other| other.slot != span.slot), "Ling-3.3 slot {} is twice in a prefill call", span.slot);
    }
    let frames = (0..limits.waves).map(|_| None).collect();
    run_prefill_units(&mut Hooks { runner, schedule, spans, frames }, &units, limits.waves)?;
    Ok(())
}

#[cfg(test)]
#[path = "prefill_tests.rs"]
mod tests;
