//! Native predictor sections share the target's graph bank, streams, and completion
//! clock. Only the fixed-address part of wave zero can be captured. Token uploads,
//! image injection, expert dispatch, feedback copies and peer joins stay ordered
//! on those streams around the sections.
use super::*;
use crate::families::glm54::{graphs::{local_sections, Pass, Section}, prewarm::{native_plan, record, strides, NativeEntry}};
use crate::shared::decode_graph::{device::Cycle, sections::warm_with_retry};

pub(super) struct Step {
    ops: Vec<Op>,
    sections: Vec<Section>,
}

impl Step {
    pub(super) fn new(pass: Pass, ops: Vec<Op>) -> Self {
        Self { sections: local_sections(pass, &ops), ops }
    }

    fn section<'a>(&self, engine: &Engine<'a>, native: &Native<'a>, frame: &Frame, rank: usize, section: &Section) -> Result<()> {
        let gpu = &engine.gpus[rank];
        gpu.stream.device.run(|| self.ops[section.ops.clone()].iter().filter(|op| rank == 0 || !op.lead_only())
            .try_for_each(|op| native.banks[rank].local(engine, gpu, frame, op)))
    }

    pub(super) fn run<'a>(&self, engine: &Engine<'a>, native: &Native<'a>, frame: &Frame, cycle: Cycle,
        mut head: impl FnMut() -> Result<()>) -> Result<()> {
        let mut eager = |range: Range<usize>| -> Result<()> {
            for op in &self.ops[range] {
                for (gpu, bank) in engine.gpus.iter().zip(&native.banks) {
                    if gpu.rank.gpu != 0 && op.lead_only() { continue; }
                    gpu.stream.device.run(|| match op {
                        Op::LandExperts { logical, physical } =>
                            bank.land(gpu, engine.call(gpu, frame, *logical, *physical)?, engine.cfg.hidden),
                        Op::Join { join, output } => engine.join(gpu, frame, *join, *output, &bank.core, |_| true),
                        Op::Head => head(),
                        _ => bank.local(engine, gpu, frame, op),
                    })?;
                }
            }
            Ok(())
        };
        let Some(graphs) = engine.graphs.as_ref().filter(|g| !g.paused.get()) else { return eager(0..self.ops.len()) };
        graphs.count_as(cycle);
        let result = graphs.cycle(|| {
            let mut at = 0;
            for section in &self.sections {
                eager(at..section.ops.start)?;
                for (rank, gpu) in engine.gpus.iter().enumerate() {
                    graphs.run(rank, &gpu.stream, section, &frame.tables[rank].whole(),
                        || self.section(engine, native, frame, rank, section))?;
                }
                at = section.ops.end;
            }
            eager(at..self.ops.len())
        });
        graphs.count_as(Cycle::Decode);
        result
    }
}

/// The token-only policy settles the verify budget before drafting. A member
/// reaching step k costs an anchor plus at least k+1 drafts. A committed update
/// can fill the entire workspace, even in a single request's prefill.
fn shapes(layout: &Layout, ranks: usize, slots: usize, depth: usize) -> Vec<(Pass, usize, usize)> {
    let capacity = layout.decode_rows;
    let mut shapes = Vec::new();
    for rows in effective_zero_waste_row_buckets(capacity) {
        shapes.push((Pass::Update, rows, 0));
        let reachable = |cost| {
            let live = slots.min(capacity / cost);
            live > 0 && rows <= zero_waste_row_bucket(live, capacity)
        };
        if depth >= 2 && reachable(3) { shapes.push((Pass::Reuse, rows, 0)); }
        if depth == 0 || !reachable(2) { continue; }
        // Only the first step selects indices.
        shapes.extend(strides(layout, ranks).map(|columns| (Pass::First, rows, columns)));
    }
    shapes
}

/// Each slot contributes at most one anchor plus its draft chain.
fn verify_bucket(capacity: usize, slots: usize, depth: usize) -> usize {
    let rows = slots.saturating_mul(depth.saturating_add(1)).min(capacity);
    zero_waste_row_bucket(rows, capacity)
}

/// Finish verify and predictor retries at each width before moving to the
/// next. Reuse and Update never read the page table.
fn record_steps(target: Vec<(usize, usize)>, native: Vec<(Pass, usize, usize)>, verify_bucket: Option<usize>,
    mut verify: impl FnMut(usize, usize) -> Result<bool>, mut predict: impl FnMut((Pass, usize, usize)) -> Result<bool>) -> Result<()> {
    let mut batch = |target, native| {
        record(target, &mut verify)?;
        warm_with_retry(native, &mut predict, |(pass, rows, columns)|
            tracing::warn!(?pass, rows, columns, "GLM-5.4 native MTP graph prewarm incomplete after retry"))
    };
    let Some(limit) = verify_bucket else { return batch(target, native) };
    // Retain all minimum-stride shapes, including wide packed work. At longer
    // strides, warm reachable verification batches before spending the shared
    // soft limit on wider target batches. Still attempt every planned shape.
    let baseline = target.first().map(|&(_, columns)| columns);
    let (target, deferred): (Vec<_>, Vec<_>) = target.into_iter()
        .partition(|&(rows, columns)| Some(columns) == baseline || rows <= limit);
    for (i, group) in target.chunk_by(|a, b| a.1 == b.1).enumerate() {
        let steps = native.iter().copied().filter(|&(_, _, columns)| columns == group[0].1 || (i == 0 && columns == 0)).collect();
        batch(group.to_vec(), steps)?;
    }
    record(deferred, verify)
}

impl<'a> Native<'a> {
    pub(in super::super) fn warm(&self, engine: &Engine<'a>, graphs: &Graphs<'a>, target: Vec<(usize, usize)>,
        entries: Option<Vec<NativeEntry>>, bootstrap: bool, verify: impl FnMut(usize, usize) -> Result<bool>) -> Result<()> {
        let plan = native_plan(shapes(&engine.layout, engine.gpus.len(), self.slots, self.depth), entries);
        let limit = bootstrap.then(|| verify_bucket(engine.layout.decode_rows, self.slots, self.depth));
        record_steps(target, plan, limit, verify, |(pass, rows, columns)| {
            let step = match pass {
                Pass::First => &self.first,
                Pass::Reuse => &self.next,
                Pass::Update => &self.update,
                Pass::Target => bail!("unexpected target step in native MTP prewarm"),
            };
            let frame = engine.warm_frame(rows, columns);
            let mut complete = true;
            graphs.warm_cycle(|| {
                for section in &step.sections {
                    for (rank, gpu) in engine.gpus.iter().enumerate() {
                        complete &= graphs.warm(rank, &gpu.stream, section, &frame.tables[rank].whole(),
                            || step.section(engine, self, &frame, rank, section))?;
                    }
                }
                Ok(())
            })?;
            Ok(complete)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_glm54::families::glm54::testing;

    #[test]
    fn native_mtp_prewarm_retries_short_shapes_before_long_strides() -> Result<()> {
        let target = vec![(1, 64), (4, 64), (1, 128), (4, 128)];
        let native = vec![(Pass::First, 1, 64), (Pass::First, 1, 128), (Pass::Update, 4, 0), (Pass::Reuse, 4, 0)];
        for bootstrap in [true, false] {
            let visits = std::cell::RefCell::new(Vec::new());
            let visit = |key| {
                visits.borrow_mut().push(key);
                Ok(!matches!(key, (Pass::Target | Pass::First, 1, 64)))
            };
            record_steps(target.clone(), native.clone(), bootstrap.then_some(4), |r, c| visit((Pass::Target, r, c)), visit)?;
            let verify: Vec<_> = target.iter().map(|&(r, c)| (Pass::Target, r, c)).collect();
            let expected = if bootstrap {
                vec![verify[0], verify[1], verify[0], native[0], native[2], native[3], native[0], verify[2], verify[3], native[1]]
            } else {
                [verify.as_slice(), &[verify[0]], &native, &[native[0]]].concat()
            };
            assert_eq!(visits.into_inner(), expected);
        }
        Ok(())
    }

    #[test]
    fn native_mtp_prioritizes_verify_across_strides_after_the_full_baseline() -> Result<()> {
        let target = vec![(4, 64), (32, 64), (4, 128), (32, 128), (4, 256), (32, 256)];
        let native = vec![(Pass::First, 1, 128), (Pass::First, 1, 256)];
        let visits = std::cell::RefCell::new(Vec::new());
        let visit = |key| { visits.borrow_mut().push(key); Ok(true) };
        assert_eq!(verify_bucket(64, 4, 3), 16);
        assert_eq!(verify_bucket(64, 3, 3), 16);
        assert_eq!(verify_bucket(7, 4, 3), 7);
        record_steps(target, native, Some(verify_bucket(64, 4, 3)), |r, c| visit((Pass::Target, r, c)), visit)?;
        use Pass::{First, Target};
        assert_eq!(visits.into_inner(), [
            (Target, 4, 64), (Target, 32, 64),
            (Target, 4, 128), (First, 1, 128), (Target, 4, 256), (First, 1, 256),
            (Target, 32, 128), (Target, 32, 256),
        ]);
        Ok(())
    }

    #[test]
    fn native_mtp_bootstrap_attempts_each_planned_shape_once() -> Result<()> {
        use crate::families::glm54::prewarm::plan;
        use std::collections::HashSet;

        let layout = Layout { history_pages: 271, context: 257 * PAGE_ROWS, topk: 2048, decode_rows: 64 };
        let (slots, depth) = (4, 3);
        let limit = verify_bucket(layout.decode_rows, slots, depth);
        for (ranks, placement) in [(1, (2, 9)), (2, (4, 11))] {
            let (target, entries, bootstrap) = plan(&layout, ranks, Some(placement), true)?;
            assert!(bootstrap);
            let native = native_plan(shapes(&layout, ranks, slots, depth), entries);
            let clipped = 257usize.div_ceil(ranks);
            assert!(target.contains(&(layout.decode_rows, clipped)));
            assert!(native.contains(&(Pass::First, slots, clipped)));

            let mut verify = target.iter().copied().collect::<HashSet<_>>();
            let mut predict = native.iter().copied().collect::<HashSet<_>>();
            assert_eq!(verify.len(), target.len());
            assert_eq!(predict.len(), native.len());
            record_steps(target, native, Some(limit), |rows, columns| {
                assert!(verify.remove(&(rows, columns)), "TP{ranks} unexpected target {rows}x{columns}");
                Ok(true)
            }, |key| {
                assert!(predict.remove(&key), "TP{ranks} unexpected predictor {key:?}");
                Ok(true)
            })?;
            assert!(verify.is_empty(), "TP{ranks} skipped targets {verify:?}");
            assert!(predict.is_empty(), "TP{ranks} skipped predictors {predict:?}");
        }
        Ok(())
    }

    #[test]
    fn native_mtp_prewarms_the_legal_shapes_including_clipped_strides() {
        for ranks in [1, 2] {
            for (capacity, slots, depth) in [(7, 7, 1), (64, 5, 4), (64, 64, 0), (128, 64, 2)] {
                let layout = Layout { history_pages: 271, context: 257 * PAGE_ROWS, topk: 2048, decode_rows: capacity };
                let plan = shapes(&layout, ranks, slots, depth);
                let mut wanted = std::collections::HashSet::new();
                for live in 1..=capacity {
                    let rows = zero_waste_row_bucket(live, capacity);
                    wanted.insert((Pass::Update, rows, 0));
                    if live > slots { continue; }
                    for drafted in 1..=depth {
                        if live * (drafted + 1) > capacity { continue; }
                        if drafted == 1 {
                            for pages in 1..=257 {
                                wanted.insert((Pass::First, rows, StepTables::stride(&layout, ranks, pages)));
                            }
                        } else {
                            wanted.insert((Pass::Reuse, rows, 0));
                        }
                    }
                }
                assert_eq!(plan.len(), wanted.len());
                assert!(plan.iter().all(|key| wanted.contains(key)));
            }
        }
    }

    #[test]
    fn native_mtp_sections_capture_the_indexer_once_and_never_a_join() -> Result<()> {
        let cfg = GlmLoopConfig::from_hf(&testing::config())?;
        for pair in [false, true] {
            let first = Schedule::mtp_step(&cfg, pair, false);
            let update = update_ops(&first)?;
            for (pass, ops) in [(Pass::First, first), (Pass::Reuse, Schedule::mtp_step(&cfg, pair, true)), (Pass::Update, update)] {
                let step = Step::new(pass, ops);
                let mut captured = Vec::new();
                for section in &step.sections {
                    let held = &step.ops[section.ops.clone()];
                    assert!(held.len() > 2 && held.iter().all(|op| !op.joins()));
                    captured.extend(held);
                }
                let has = |kernel| captured.iter().any(|op| matches!(op, Op::Program { kernel: k, .. } if *k == kernel));
                assert!(has(Kernel::RankPack));
                assert_eq!(has(Kernel::IndexPost), pass != Pass::Reuse);
                assert_eq!(has(if pair { Kernel::ScoredTopk } else { Kernel::IndexTopk }), pass == Pass::First);
                assert_eq!(step.sections.iter().any(|section| section.reads_table), pass == Pass::First);
                assert_eq!(has(Kernel::RouterScores), pass != Pass::Update);
                assert_eq!(has(Kernel::SwigluShared), pass != Pass::Update);
            }
        }
        Ok(())
    }
}
