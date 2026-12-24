//! Prefill: cuts a call into units, and runs them through the shared executor with the parts of the launch list.
use super::{schedule::Schedule, tables::Span, window::WindowPool};
use crate::shared::prefill_pipeline::{retained_logits_units, run_prefill_units, FfnRoute, PrefillHooks, Unit, UnitSegment};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_glm54::families::glm54::window::PAGE_ROWS;
use std::ops::Range;

/// Fewest rows of a unit, as for GLM-5.3.
pub(super) const MIN_ROWS: usize = 256;

/// Queues launches for the units of a call.
pub trait Runner {
    /// A unit in flight with its tables.
    type Frame;
    /// Whether the experts of a logical layer answer later, so that other units run meanwhile.
    fn route(&self, logical: usize) -> FfnRoute;
    /// Uploads the tables of a unit over `spans` into its slot, which no unit in flight uses. `ends`: where the call ends for
    /// each of them.
    fn begin(&mut self, unit: &Unit, window: &WindowPool, spans: &[Span<'_>], ends: &[usize]) -> Result<Self::Frame>;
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
/// different sequences: a later unit may write window pages that an earlier one has given up, and only units of one
/// sequence are certain to go through every layer in order. `seals`: with BMS records, a unit that begins inside a page ends
/// with it at the latest.
pub fn units(spans: &[Span<'_>], limits: &Limits, logit_rows: usize, layers: usize, seals: bool) -> Result<Vec<Unit>> {
    if let [span] = spans {
        let open = span.start % PAGE_ROWS;
        let lead = if seals && open > 0 && open + span.rows > PAGE_ROWS { PAGE_ROWS - open } else { 0 };
        let rest = retained_logits_units(span.rows - lead, limits.rows, limits.waves, MIN_ROWS, logit_rows, limits.logit_rows)?;
        return Ok((lead > 0).then_some(0..lead).into_iter().chain(rest.into_iter().map(|rows| lead + rows.start..lead + rows.end))
            .enumerate().map(|(index, rows)| Unit { index, sequence: 0, segments: Vec::new(), rows, layers: 0..layers,
                slot: index % limits.waves, barrier: false }).collect());
    }
    let rows = spans.iter().map(|span| span.rows).sum::<usize>();
    ensure!(!spans.is_empty() && rows <= limits.rows, "GLM-5.4 packs {} prompts with {rows} rows into a unit of {}", spans.len(), limits.rows);
    let mut first = 0;
    let segments = spans.iter().enumerate().map(|(sequence, span)| {
        let rows = first..first + span.rows;
        first = rows.end;
        UnitSegment { sequence, rows, tokens: span.start..span.start + span.rows, prompt_end: false, snapshot: false, head: true }
    }).collect();
    Ok(vec![Unit { segments, ..Unit::single(0..rows, layers) }])
}

/// The calls that give the logits of all `rows` rows from `start` on: a call keeps those of its last unit, up to `logit_rows`.
/// With BMS records (`seals`) one that begins inside a page ends with it at the latest, as its first unit does.
pub fn scored_calls(start: usize, rows: usize, logit_rows: usize, seals: bool) -> impl Iterator<Item = Range<usize>> {
    let mut at = 0;
    std::iter::from_fn(move || (at < rows).then(|| {
        let open = (start + at) % PAGE_ROWS;
        let most = if seals && open > 0 { logit_rows.min(PAGE_ROWS - open) } else { logit_rows };
        let call = at..rows.min(at + most);
        at = call.end;
        call
    }))
}

struct Hooks<'r, 'p, R: Runner> {
    runner: &'r mut R,
    schedule: &'r Schedule,
    window: &'r mut WindowPool,
    spans: &'r [Span<'p>],
    /// By flight slot.
    frames: Vec<Option<R::Frame>>,
}

impl<R: Runner> Hooks<'_, '_, R> {
    fn run(&mut self, unit: &Unit, ops: Range<usize>) -> Result<()> {
        let frame = self.frames[unit.slot].as_mut().context("GLM-5.4 prefill unit is not in flight")?;
        self.runner.run(unit, frame, ops)
    }
}

impl<R: Runner> PrefillHooks for Hooks<'_, '_, R> {
    type Ticket = ();

    fn route(&self, layer: usize) -> FfnRoute {
        if self.schedule.layers[layer].routed { self.runner.route(layer) } else { FfnRoute::Local }
    }

    fn begin_unit(&mut self, unit: &Unit) -> Result<()> {
        // A unit of a longer sequence holds a part of its rows, a packed unit all rows of every sequence.
        let part = |span: &Span<'_>| match unit.segments.is_empty() { true => unit.rows.clone(), false => 0..span.rows };
        let mut spans = Vec::new();
        for span in self.spans {
            let rows = part(span);
            self.window.reserve(span.slot, span.start + rows.start, rows.len())?;
            spans.push(Span { start: span.start + rows.start, rows: rows.len(), ..*span });
        }
        let ends = self.spans.iter().map(|span| span.start + span.rows).collect::<Vec<_>>();
        ensure!(self.frames[unit.slot].is_none(), "GLM-5.4 prefill slot {} is still in flight", unit.slot);
        self.frames[unit.slot] = Some(self.runner.begin(unit, self.window, &spans, &ends)?);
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
        let frame = self.frames[unit.slot].take().context("GLM-5.4 prefill unit is not in flight")?;
        self.runner.finish(unit, frame)
    }
}

/// Queues all launches for the rows of `spans`, and commits their window pages. The last `logit_rows` rows of a
/// single sequence stay in one unit; of several, each gets the logits of its last row.
///
/// After an error the sequences cannot go on: later units may have taken pages that their next row reads. Their
/// slots are released once the stream has drained; no other sequence is touched.
pub fn run<R: Runner>(runner: &mut R, schedule: &Schedule, window: &mut WindowPool, spans: &[Span<'_>], limits: &Limits, logit_rows: usize) -> Result<()> {
    let units = units(spans, limits, logit_rows, schedule.layers.len(), schedule.seals())?;
    for (n, span) in spans.iter().enumerate() {
        ensure!(spans[..n].iter().all(|other| other.slot != span.slot), "GLM-5.4 slot {} is twice in a prefill call", span.slot);
    }
    let frames = (0..limits.waves).map(|_| None).collect();
    run_prefill_units(&mut Hooks { runner, schedule, window, spans, frames }, &units, limits.waves)?;
    for span in spans { window.commit(span.slot, span.start + span.rows)?; }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_io::media::rope::RopePositions;

    const LIMITS: Limits = Limits { rows: 2752, waves: 3, logit_rows: 256 };

    fn spans(rope: &RopePositions, rows: &[usize]) -> Vec<usize> {
        let spans = rows.iter().enumerate().map(|(slot, &rows)| Span { slot, pages: &[], start: 64, rows, rope }).collect::<Vec<_>>();
        units(&spans, &LIMITS, 1, 106, false).map_or(Vec::new(), |units| units.iter().map(|unit| unit.rows.len()).collect())
    }

    #[test]
    fn a_long_prompt_has_several_units_and_short_ones_share_one() {
        let rope = RopePositions::default();
        assert_eq!(spans(&rope, &[6000]), [2752, 2752, 496]);
        assert_eq!(spans(&rope, &[700]), [700]);
        assert_eq!(spans(&rope, &[700, 30, 1]), [731]);
        // Two prompts that do not fit into one unit are no call.
        assert!(spans(&rope, &[2700, 53]).is_empty() && spans(&rope, &[]).is_empty());
    }

    /// All rows once and in order; with BMS records none of the calls leaves the page in which it began, unless it begins with one.
    /// So each can keep the logits of all its rows.
    #[test]
    fn a_scored_call_ends_where_its_first_unit_does() {
        assert_eq!(scored_calls(63, 2, 64, true).collect::<Vec<_>>(), [0..1, 1..2]);
        assert_eq!(scored_calls(63, 2, 64, false).collect::<Vec<_>>(), [0..2]);
        assert_eq!(scored_calls(100, 100, 40, true).collect::<Vec<_>>(), [0..28, 28..68, 68..92, 92..100]);
        let (rope, limits) = (RopePositions::default(), Limits { rows: 256, waves: 1, logit_rows: 40 });
        for (start, rows) in (0..130).flat_map(|start| [1, 2, 39, 40, 41, 64, 200].map(|rows| (start, rows))) {
            let mut at = 0;
            for call in scored_calls(start, rows, limits.logit_rows, true) {
                assert_eq!(call.start, at);
                let span = Span { slot: 0, pages: &[], start: start + at, rows: call.len(), rope: &rope };
                let units = units(&[span], &limits, call.len(), 1, true).unwrap();
                assert_eq!(units.iter().map(|unit| unit.rows.clone()).collect::<Vec<_>>(), [0..call.len()]);
                at = call.end;
            }
            assert_eq!(at, rows);
        }
    }

    #[test]
    fn scored_rows_stay_in_one_unit() {
        let rope = RopePositions::default();
        let of = |rows, logit_rows| units(&[Span { slot: 0, pages: &[], start: 0, rows, rope: &rope }], &LIMITS, logit_rows, 106, false);
        assert_eq!(of(2752 + 100, 100).unwrap().len(), 2);
        assert!(of(2752 + 100, 101).is_err());
        assert_eq!(of(2752, 256).unwrap().last().unwrap().rows.end, 2752);
        assert!(of(2752, 257).is_err());
    }
}
