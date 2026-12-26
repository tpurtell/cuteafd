use super::*;
use crate::families::ling33::tables::text_positions;
use cuteafd_loader_ling33::families::ling33::{testing::official_config, Ling33Config};

const LIMITS: Limits = Limits { rows: 2752, waves: 3, logit_rows: 256 };

fn rows_of(rows: &[usize]) -> Vec<usize> {
    let spans = rows.iter().enumerate().map(|(slot, &rows)| Span { slot, pages: &[], index_pages: &[], start: 64, rows, positions: &[] }).collect::<Vec<_>>();
    units(&spans, &LIMITS, 1, 72).map_or(Vec::new(), |units| units.iter().map(|unit| unit.rows.len()).collect())
}

#[test]
fn a_long_prompt_has_several_units_and_short_ones_share_one() {
    assert_eq!(rows_of(&[6000]), [2752, 2752, 496]);
    assert_eq!(rows_of(&[700, 30, 1]), [731]);
    assert!(rows_of(&[2700, 53]).is_empty() && rows_of(&[]).is_empty());
    assert_eq!(scored_calls(100, 40).collect::<Vec<_>>(), [0..40, 40..80, 80..100]);
}

/// Records what the executor asks for.
#[derive(Default)]
struct Log {
    /// Of every unit: first row, rows, first position on the T axis, and the index pages its sequence had.
    begun: Vec<(usize, usize, i64, usize)>,
    ops: Vec<(usize, Range<usize>)>,
    finished: Vec<usize>,
}

impl Runner for Log {
    type Frame = usize;
    fn route(&self, _: usize) -> FfnRoute { FfnRoute::Spark }
    fn begin(&mut self, unit: &Unit, pool: &IndexPool, spans: &[Span<'_>]) -> Result<usize> {
        let span = &spans[0];
        assert_eq!(span.index_pages, pool.pages(span.slot)?);
        self.begun.push((span.start, span.rows, span.positions[0], span.index_pages.len()));
        Ok(unit.index)
    }
    fn run(&mut self, unit: &Unit, frame: &mut usize, ops: Range<usize>) -> Result<()> {
        assert_eq!(*frame, unit.index);
        self.ops.push((unit.index, ops));
        Ok(())
    }
    fn finish(&mut self, unit: &Unit, _: usize) -> Result<()> {
        self.finished.push(unit.index);
        Ok(())
    }
}

/// Every unit gets its own rows and positions and the index pages of all blocks it completes, every launch of the list runs once
/// for each unit, and within a layer the units keep their order: a layer's states are those the unit before has left.
#[test]
fn units_of_one_sequence_run_every_launch_in_order() {
    let cfg = Ling33Config::from_hf(&official_config()).unwrap();
    let schedule = Schedule::new(&cfg, 1, &[]);
    let mut pool = IndexPool::new(2, 64).unwrap();
    pool.reserve(1, 0, 100).unwrap();
    pool.commit(1, 100).unwrap();
    let (pages, positions) = ((0..200).collect::<Vec<u32>>(), text_positions(100, 6000));
    let span = Span { slot: 1, pages: &pages, index_pages: &[], start: 100, rows: 6000, positions: &positions };
    let mut log = Log::default();
    run(&mut log, &schedule, &mut pool, &[span], &LIMITS, 1).unwrap();
    assert_eq!(log.begun, [(100, 2752, 100, 12), (2852, 2752, 2852, 22), (5604, 496, 5604, 24)]);
    assert_eq!((pool.len(1).unwrap(), pool.pages(1).unwrap().len(), log.finished.clone()), (6100, 24, vec![0, 1, 2]));
    for unit in 0..3 {
        let mut done = vec![0; schedule.ops.len()];
        for (_, ops) in log.ops.iter().filter(|(of, _)| *of == unit) { for at in ops.clone() { done[at] += 1; } }
        assert!(done.iter().all(|&times| times == 1), "unit {unit}");
    }
    for layer in &schedule.layers {
        let order = log.ops.iter().filter(|(_, ops)| ops.contains(&layer.front.start)).map(|&(unit, _)| unit).collect::<Vec<_>>();
        assert_eq!(order, [0, 1, 2], "layer {}", layer.layer);
    }
}
