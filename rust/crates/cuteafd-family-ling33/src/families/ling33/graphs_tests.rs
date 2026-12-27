//! Decode steps as graphs on the CPU fixture: what is launched, when a graph is recorded, and what is made at the start.
use super::*;
use crate::shared::decode_graph::{self, sections::testing::{Launched as Run, Trace, GRAPHS}};
use cuteafd_loader_placement::placement::graph_reserve::{self, Resolved};

const GIB: u64 = 1 << 30;

/// One GPU and two with every expert on them, and one GPU whose layer 2 has its experts on Sparks.
const LAUNCHES: [(usize, &[usize]); 3] = [(1, &[]), (2, &[]), (1, &[2])];

fn setup(gpus: usize, sparks: &'static [usize]) -> Setup { Setup { gpus, waves: 1, plan: |_, planned| planned, marks: MARKS, sparks, kv: cuteafd_core::MlaKvLayout::Fp8 } }

fn reserves(gpus: usize) -> Result<Vec<Resolved>> { Ok((0..gpus).map(|gpu| graph_reserve::current_envelope_bytes(gpu, GIB)).collect::<Result<_, _>>()?) }

fn record_graphs(rig: &mut Rig<'_>) -> Result<()> {
    let gpus = rig.gpus();
    rig.backend.record_graphs(&reserves(gpus)?)
}

impl Rig<'_> {
    /// The same launch with its decode steps as graphs. The caller holds [`GRAPHS`].
    pub(in crate::families::ling33) fn with_graphs(mut self) -> Result<Self> {
        record_graphs(&mut self)?;
        Ok(self)
    }
}

/// What every one of `steps` launches, one after the other in a new sequence: its rows, and whether they may be rejected. All
/// of them are accepted.
fn arm(rig: &mut Rig<'_>, trace: &mut Trace<'_, '_>, steps: &[(usize, bool)]) -> Result<Vec<Run>> {
    let mut request = rig.request(0, steps.iter().map(|step| step.0).sum())?;
    let done = steps.iter().map(|&(rows, spec)| {
        let (start, tokens) = (request.len, text(rows));
        trace.of(|| {
            rig.step(&mut request, &tokens, spec)?;
            rig.accept(&mut request, start, &tokens, Some(rows), false, spec)?;
            rig.backend.engine.drain()
        }).with_context(|| format!("{rows} rows from {start}"))
    }).collect();
    done
}

/// The steps of the start are no request's: the count of queued steps begins with the first request, with graphs and without.
#[test]
fn the_steps_of_the_start_are_not_counted() -> Result<()> {
    let _one = GRAPHS.lock().unwrap_or_else(|error| error.into_inner());
    for graphs in [false, true] {
        on_cards(setup(1, &[]), |mut rig| {
            if graphs { record_graphs(&mut rig)?; }
            rig.backend.engine.at_start(|| rig.backend.first_step())?;
            ensure!(rig.backend.engine.take_issued() == (0, 0.0), "graphs {graphs}: the start is counted");
            let mut request = rig.request(0, 8)?;
            for _ in 0..2 { rig.step(&mut request, &text(4), false)?; }
            rig.backend.engine.drain()?;
            let (steps, seconds) = rig.backend.engine.take_issued();
            ensure!(steps == 2 && seconds > 0.0 && rig.backend.engine.take_issued() == (0, 0.0), "graphs {graphs}: {steps} steps in {seconds} s");
            Ok(())
        })?;
    }
    Ok(())
}

/// With graphs a step launches what it launches without: the same programs with the same operands in the same order, whichever
/// step a graph was recorded in and however long the sequence is by then. A graph is recorded once for a bucket, and once more
/// where its launches are told that rows may be rejected. One that forgets that is noticed.
#[test]
fn graphs_launch_what_eager_steps_do() -> Result<()> {
    let _one = GRAPHS.lock().unwrap_or_else(|error| error.into_inner());
    let _lazy = decode_graph::testing::prewarm_off_on_this_thread();
    for (gpus, sparks) in LAUNCHES {
        on_cards(setup(gpus, sparks), |mut rig| {
            let (fixture, library) = rig.fixture();
            fixture.trace_program_launches(library)?;
            fixture.configure_capture_nodes(library, 3)?;
            let mut trace = Trace::new(fixture, library);
            // Buckets of 1, 8 and 64 rows, then one of 4 whose rows may be rejected and the same with final rows. From its 257th
            // token on the sequence has a second index page, and its tables another width. An even number of steps: two
            // GPUs take turns with their receive buffers.
            let steps = [(1, false), (5, false), (7, false), (1, false), (64, false), (60, false), (3, true), (4, true), (2, false), (64, false),
                (64, false), (1, false), (8, false), (4, true)];
            let eager = arm(&mut rig, &mut trace, &steps)?;
            ensure!(eager.iter().all(|(launches, recorded)| *recorded == 0 && launches[..gpus].iter().all(|launches| !launches.is_empty())));
            record_graphs(&mut rig)?;
            let graphs = arm(&mut rig, &mut trace, &steps)?;
            let recorded = graphs.iter().map(|(_, recorded)| *recorded).collect::<Vec<_>>();
            println!("{gpus} GPUs, experts of {sparks:?} on Sparks, graphs recorded by step: {recorded:?}");
            for (n, (graph, eager)) in graphs.iter().zip(&eager).enumerate() { ensure!(graph.0 == eager.0, "{gpus} GPUs: step {n} launches something else"); }
            let all = recorded[0];
            ensure!(all > 0 && recorded[..6] == [all, all, 0, 0, all, 0], "{recorded:?}");
            // Only some sections have a launch that is told of rows that may be rejected.
            ensure!(recorded[6] == all && recorded[7] == 0 && (1..all).contains(&recorded[8]) && recorded[9..].iter().all(|&n| n == 0), "{recorded:?}");
            let held = rig.backend.engine.graphs.as_ref().context("no graphs")?;
            ensure!(held.held().iter().sum::<usize>() == recorded.iter().sum::<usize>() && held.ran.get()[2] == 0, "{:?} {:?}", held.held(), held.ran);

            held.clear();
            held.forget_spec.set(true);
            let wrong = arm(&mut rig, &mut trace, &steps)?;
            let faults = wrong.iter().zip(&eager).enumerate().filter(|(_, (wrong, eager))| wrong.0 != eager.0).map(|(n, _)| n).collect::<Vec<_>>();
            ensure!(faults == [8], "steps {faults:?} notice a graph of rows that may be rejected");
            Ok(())
        }).with_context(|| format!("{gpus} GPUs, experts of {sparks:?} on Sparks"))?;
    }
    Ok(())
}

/// Before the graphs are made a first step runs without any, so that no program's first launch falls into the measured growth
/// of the graphs. Making them runs nothing more. They are all that steps of any bucket and sequences of any length need; those
/// for rows that may be rejected are made on request.
#[test]
fn graphs_can_be_made_in_advance() -> Result<()> {
    let _one = GRAPHS.lock().unwrap_or_else(|error| error.into_inner());
    for (gpus, sparks) in LAUNCHES {
        on_cards(setup(gpus, sparks), |mut rig| {
            let (fixture, library) = rig.fixture();
            fixture.trace_program_launches(library)?;
            fixture.configure_capture_nodes(library, 3)?;
            let mut trace = Trace::new(fixture, library);
            let (launched, made) = trace.of(|| record_graphs(&mut rig))?;
            // A step that ran after the graphs were made would have run them.
            ensure!(launched[..gpus].iter().all(|launched| !launched.is_empty()) && fixture.graph_launches(library)?.is_empty(),
                "the first step did not run on every GPU, or ran graphs");
            let held = |rig: &Rig<'_>| Ok::<_, anyhow::Error>(rig.backend.engine.graphs.as_ref().context("no graphs")?.held());
            let first = held(&rig)?;
            // Seven buckets of every section with more than two launches.
            let sections = rig.backend.engine.graphs.as_ref().context("no graphs")?.sections.len();
            ensure!(first.iter().all(|&held| held > 0 && held % 7 == 0 && held <= 7 * sections) && first.iter().sum::<usize>() == made,
                "{first:?} graphs of {sections} sections, {made} made");
            let runs = arm(&mut rig, &mut trace, &[(1, false), (3, false), (8, false), (16, false), (17, false), (48, false), (64, false), (64, false), (64, false), (64, false)])?;
            ensure!(runs.iter().all(|(_, recorded)| *recorded == 0) && held(&rig)? == first, "{first:?}");
            ensure!(!fixture.graph_launches(library)?.is_empty(), "no graph ran");
            let ran = rig.backend.engine.graphs.as_ref().context("no graphs")?.ran.get();
            ensure!(ran[0] > 0 && ran[1..] == [0, 0], "{ran:?}");

            trace.of(|| rig.backend.engine.warm_buckets(true))?;
            let second = held(&rig)?;
            ensure!(second.iter().zip(&first).all(|(second, first)| second > first && second < &(2 * first)), "{second:?} after {first:?}");
            let runs = arm(&mut rig, &mut trace, &[(4, true), (40, true)])?;
            ensure!(runs.iter().all(|(_, recorded)| *recorded == 0) && held(&rig)? == second, "{second:?}");
            Ok(())
        }).with_context(|| format!("{gpus} GPUs, experts of {sparks:?} on Sparks"))?;
    }
    Ok(())
}

/// A list that changes after its graphs were cut is refused, and so is a second set of graphs.
#[test]
fn graphs_keep_to_the_list_they_were_cut_from() -> Result<()> {
    let _one = GRAPHS.lock().unwrap_or_else(|error| error.into_inner());
    on_fixture(1, |mut rig| {
        record_graphs(&mut rig)?;
        ensure!(record_graphs(&mut rig).is_err(), "graphs were made twice");
        rig.backend.tap_every_layer(Box::new(NoTaps));
        let mut request = rig.request(0, 8)?;
        let error = rig.step(&mut request, &[5], false).err().context("a step ran graphs of another list")?;
        ensure!(format!("{error:#}").contains("DECODE_GRAPHS=off"), "{error:#}");
        Ok(())
    })
}
